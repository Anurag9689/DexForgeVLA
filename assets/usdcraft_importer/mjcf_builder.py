"""
MuJoCo MJCF + <flexcomp> Compiler and Catalog Serializer for USDCraft Assets.

Generates self-contained per-asset MuJoCo directories with:
  - Decimated textured/colored visual `.obj`s + `.png` albedo maps
  - `CoACD` convex hull collision decompositions (`rigid` / `articulated`)
  - Native `<flexcomp>` soft-body (`dim=3`), cloth (`dim=2`), and rod/cable (`dim=1`) models
  - Standalone `model.xml` + reusable XML snippet JSON (`snippet.json`) for scene injection
"""
from __future__ import annotations

import json
import math
import os
import shutil
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import coacd
except ImportError:
    coacd = None  # Optional: only needed when compiling new raw USD meshes offline
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from assets.usdcraft_importer.graspability_gate import GraspabilityReport
from assets.usdcraft_importer.usd_parser import ParsedAssetIR, ParsedJoint, ParsedLink, ParsedMaterial, ParsedMeshPart


@dataclass
class CatalogEntry:
    asset_id: str
    category: str
    title: str
    prompt: str
    physics_type: str              # "rigid", "articulated", "flex_soft", "flex_cloth", "flex_rod"
    source_repo: str
    asset_dir: str                 # directory containing model.xml & snippet.json (relative to repo or abs)
    model_xml: str                 # path to standalone model.xml
    snippet_json: str              # path to snippet.json
    thumb_path: Optional[str]
    scale_factor: float
    mass_kg: float
    friction_slide: float
    obb_half: Tuple[float, float, float]
    effective_grasp_width_m: float
    best_grasp_part: str
    joint_count: int = 0
    flex_count: int = 0
    is_deformable: bool = False

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "CatalogEntry":
        return cls(
            asset_id=str(d["asset_id"]),
            category=str(d.get("category", d["asset_id"])),
            title=str(d.get("title", "")),
            prompt=str(d.get("prompt", "")),
            physics_type=str(d.get("physics_type", "rigid")),
            source_repo=str(d.get("source_repo", "local")),
            asset_dir=str(d["asset_dir"]),
            model_xml=str(d["model_xml"]),
            snippet_json=str(d["snippet_json"]),
            thumb_path=d.get("thumb_path"),
            scale_factor=float(d.get("scale_factor", 1.0)),
            mass_kg=float(d.get("mass_kg", 0.12)),
            friction_slide=float(d.get("friction_slide", 0.75)),
            obb_half=tuple(float(x) for x in d.get("obb_half", (0.04, 0.04, 0.04))),  # type: ignore[arg-type]
            effective_grasp_width_m=float(d.get("effective_grasp_width_m", 0.06)),
            best_grasp_part=str(d.get("best_grasp_part", "whole")),
            joint_count=int(d.get("joint_count", 0)),
            flex_count=int(d.get("flex_count", 0)),
            is_deformable=bool(d.get("is_deformable", False)),
        )


def _resolve_catalog_path(val: Optional[str], cat_dir: str, fallback_rel: Optional[str] = None) -> Optional[str]:
    if not val:
        return None
    s = str(val)
    if not os.path.isabs(s):
        return os.path.abspath(os.path.join(cat_dir, s))
    if os.path.exists(s):
        return s
    if fallback_rel:
        cand = os.path.abspath(os.path.join(cat_dir, fallback_rel))
        if os.path.exists(cand):
            return cand
    return s


def load_usdcraft_catalog(catalog_path: str = "assets/usdcraft_mujoco/catalog.json") -> List[CatalogEntry]:
    if not catalog_path or not os.path.isfile(catalog_path):
        return []
    cat_dir = os.path.dirname(os.path.abspath(catalog_path))
    try:
        with open(catalog_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        items = payload.get("assets", []) if isinstance(payload, dict) else list(payload)
        entries: List[CatalogEntry] = []
        for x in items:
            if not isinstance(x, dict) or not x.get("asset_id"):
                continue
            aid = str(x["asset_id"])
            entry = CatalogEntry.from_dict(x)
            entry.asset_dir = _resolve_catalog_path(entry.asset_dir, cat_dir, aid) or os.path.join(cat_dir, aid)
            entry.model_xml = _resolve_catalog_path(entry.model_xml, cat_dir, os.path.join(aid, "model.xml")) or os.path.join(entry.asset_dir, "model.xml")
            entry.snippet_json = _resolve_catalog_path(entry.snippet_json, cat_dir, os.path.join(aid, "snippet.json")) or os.path.join(entry.asset_dir, "snippet.json")
            entry.thumb_path = _resolve_catalog_path(entry.thumb_path, cat_dir, os.path.join(aid, "thumb.png"))
            entries.append(entry)
        return entries
    except Exception:
        return []


def _rel_to_catalog_dir(path: Optional[str], cat_dir: str) -> Optional[str]:
    if not path:
        return None
    ap = os.path.abspath(str(path))
    try:
        if os.path.commonpath([cat_dir, ap]) == cat_dir:
            return os.path.relpath(ap, cat_dir).replace(os.sep, "/")
    except ValueError:
        pass
    return str(path)


def save_usdcraft_catalog(entries: Sequence[CatalogEntry], catalog_path: str = "assets/usdcraft_mujoco/catalog.json") -> str:
    abs_cat = os.path.abspath(catalog_path)
    cat_dir = os.path.dirname(abs_cat)
    os.makedirs(cat_dir, exist_ok=True)
    tmp = f"{abs_cat}.tmp"
    serialized: List[Dict[str, object]] = []
    for e in sorted(entries, key=lambda r: r.asset_id):
        d = e.to_dict()
        d["asset_dir"] = _rel_to_catalog_dir(e.asset_dir, cat_dir) or e.asset_id
        d["model_xml"] = _rel_to_catalog_dir(e.model_xml, cat_dir) or f"{e.asset_id}/model.xml"
        d["snippet_json"] = _rel_to_catalog_dir(e.snippet_json, cat_dir) or f"{e.asset_id}/snippet.json"
        d["thumb_path"] = _rel_to_catalog_dir(e.thumb_path, cat_dir)
        serialized.append(d)
    payload = {
        "schema": "usdcraft_mujoco_catalog_v1",
        "count": len(entries),
        "assets": serialized,
    }
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, abs_cat)
    return catalog_path


def _wxyz_to_mat(q: Tuple[float, float, float, float]) -> np.ndarray:
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _mat_to_wxyz(R: np.ndarray) -> Tuple[float, float, float, float]:
    q = Rotation.from_matrix(R).as_quat()
    return (float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def _decimate_trimesh(tm: trimesh.Trimesh, max_tris: int = 8000) -> trimesh.Trimesh:
    if len(tm.faces) <= max_tris:
        return tm
    try:
        import open3d as o3d

        om = o3d.geometry.TriangleMesh()
        om.vertices = o3d.utility.Vector3dVector(np.asarray(tm.vertices, dtype=np.float64))
        om.triangles = o3d.utility.Vector3iVector(np.asarray(tm.faces, dtype=np.int32))
        om_s = om.simplify_quadric_decimation(target_number_of_triangles=int(max_tris))
        v = np.asarray(om_s.vertices, dtype=np.float64)
        f = np.asarray(om_s.triangles, dtype=np.int32)
        if len(v) >= 4 and len(f) >= 4:
            return trimesh.Trimesh(vertices=v, faces=f, process=False)
    except Exception:
        pass
    stride = max(1, len(tm.faces) // max_tris)
    return trimesh.Trimesh(vertices=tm.vertices, faces=tm.faces[::stride], process=False)


def _write_obj(
    out_obj: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: Optional[np.ndarray] = None,
    uv_faces: Optional[np.ndarray] = None,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_obj)), exist_ok=True)
    with open(out_obj, "w", encoding="utf-8") as f:
        f.write("# Generated by assets.usdcraft_importer.mjcf_builder\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        has_uv = (uvs is not None and uv_faces is not None and len(uvs) > 0 and len(uv_faces) == len(faces))
        if has_uv:
            for uv in uvs:
                f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
            for fi, tf in enumerate(faces):
                utf = uv_faces[fi]
                f.write(
                    f"f {int(tf[0])+1}/{int(utf[0])+1} {int(tf[1])+1}/{int(utf[1])+1} {int(tf[2])+1}/{int(utf[2])+1}\n"
                )
        else:
            for tf in faces:
                f.write(f"f {int(tf[0])+1} {int(tf[1])+1} {int(tf[2])+1}\n")


def _decompose_coacd(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_hulls: int = 12,
    threshold: float = 0.05,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Decomposes a collision mesh into convex hulls using CoACD with convex-hull fallback."""
    tm_col = _decimate_trimesh(trimesh.Trimesh(vertices=vertices, faces=faces, process=False), max_tris=2500)
    v = np.asarray(tm_col.vertices, dtype=np.float64)
    f = np.asarray(tm_col.faces, dtype=np.int32)
    if len(v) >= 4 and len(f) >= 4:
        try:
            coacd.set_log_level("error")
            cm = coacd.Mesh(vertices=v, indices=f)
            hulls = coacd.run_coacd(
                cm,
                threshold=float(threshold),
                max_convex_hull=int(max_hulls),
                preprocess_mode="auto",
                preprocess_resolution=35,
                mcts_nodes=12,
                mcts_iterations=80,
                seed=0,
            )
            valid = [(np.asarray(hv, dtype=np.float64), np.asarray(hf, dtype=np.int32)) for hv, hf in hulls if len(hv) >= 4 and len(hf) >= 4]
            if valid:
                return valid[: int(max_hulls)]
        except Exception:
            pass
    # Safe convex hull fallback
    try:
        tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
        ch = tm.convex_hull
        if len(ch.vertices) >= 4 and len(ch.faces) >= 4:
            return [(np.asarray(ch.vertices, dtype=np.float64), np.asarray(ch.faces, dtype=np.int32))]
    except Exception:
        pass
    return []


def _format_vec(vals: Sequence[float], prec: int = 5) -> str:
    return " ".join(f"{float(v):.{prec}f}" for v in vals)


def _compute_world_bounds_and_shift(ir: ParsedAssetIR) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns `(center_xy_zmin_shift, aabb_min_shifted, aabb_max_shifted)`."""
    all_w: List[np.ndarray] = []
    for lk in ir.links:
        R = _wxyz_to_mat(lk.world_quat)
        t = np.asarray(lk.world_pos, dtype=np.float64)
        for mp in lk.meshes:
            if len(mp.vertices) > 0:
                all_w.append(mp.vertices @ R.T + t[None, :])
    stacked = np.vstack(all_w)
    bmin = stacked.min(axis=0)
    bmax = stacked.max(axis=0)
    cx = 0.5 * float(bmin[0] + bmax[0])
    cy = 0.5 * float(bmin[1] + bmax[1])
    z_shift = -float(bmin[2]) + 0.001  # bottom sits cleanly at +1mm in body canonical frame
    shift = np.array([-cx, -cy, z_shift], dtype=np.float64)
    return shift, bmin + shift, bmax + shift


def _safe_name(raw: str) -> str:
    out = "".join(c if (c.isalnum() or c == "_") else "_" for c in str(raw)).strip("_")
    return out or "item"


def build_mjcf_asset(
    ir: ParsedAssetIR,
    grasp_rep: GraspabilityReport,
    out_root: str = "assets/usdcraft_mujoco",
    target_body_name: str = "target_item",
) -> CatalogEntry:
    """
    Compiles a grasp-gated `ParsedAssetIR` into `out_root/<asset_id>/model.xml` and `snippet.json`
    covering `rigid`, `articulated`, `flex_soft`, `flex_cloth`, and `flex_rod`.
    """
    asset_dir = os.path.abspath(os.path.join(out_root, ir.asset_id))
    meshes_dir = os.path.join(asset_dir, "meshes")
    tex_dir = os.path.join(asset_dir, "textures")
    os.makedirs(meshes_dir, exist_ok=True)
    os.makedirs(tex_dir, exist_ok=True)

    shift, bmin_s, bmax_s = _compute_world_bounds_and_shift(ir)
    obb_half = tuple(float(max(0.003, 0.5 * (bmax_s[k] - bmin_s[k]))) for k in range(3))
    prefix = f"uc_{_safe_name(ir.asset_id)}"

    asset_elems: List[str] = []
    seen_mats: Dict[str, str] = {}
    seen_tex: Dict[str, str] = {}
    mean_mu = float(np.clip(np.mean([lk.friction_slide for lk in ir.links]) if ir.links else 0.78, 0.25, 1.4))

    def _register_material(mat: ParsedMaterial, m_idx: int) -> str:
        key = f"{mat.name}|{mat.texture_path}|{tuple(round(x,3) for x in mat.diffuse_rgba)}"
        if key in seen_mats:
            return seen_mats[key]
        m_xml_name = f"{prefix}_mat_{len(seen_mats)}_{m_idx}"
        spec = max(0.05, 0.75 * (1.0 - mat.roughness))
        shin = max(0.05, 0.65 * (1.0 - mat.roughness))
        tex_attr = ""
        if mat.texture_path and os.path.isfile(mat.texture_path):
            t_key = os.path.abspath(mat.texture_path)
            if t_key not in seen_tex:
                dst_fn = _safe_name(f"tex_{len(seen_tex)}_{os.path.splitext(os.path.basename(mat.texture_path))[0]}") + ".png"
                dst_p = os.path.join(tex_dir, dst_fn)
                shutil.copy2(mat.texture_path, dst_p)
                tex_xml_name = f"{prefix}_tex_{len(seen_tex)}"
                asset_elems.append(f'<texture name="{tex_xml_name}" type="2d" file="textures/{dst_fn}"/>')
                seen_tex[t_key] = tex_xml_name
            tex_attr = f' texture="{seen_tex[t_key]}"'
        rgba_str = _format_vec(mat.diffuse_rgba, 3)
        asset_elems.append(
            f'<material name="{m_xml_name}"{tex_attr} rgba="{rgba_str}" specular="{spec:.2f}" shininess="{shin:.2f}"/>'
        )
        seen_mats[key] = m_xml_name
        return m_xml_name

    # Pick dominant material for deformable flexcomp rendering
    rep_mat = ParsedMaterial(name="flex_mat")
    for lk in ir.links:
        if lk.meshes:
            rep_mat = lk.meshes[0].material
            break

    ptype = ir.physics_type
    body_xml = ""
    joint_count = 0
    flex_count = 0

    if ptype in ("flex_soft", "flex_cloth", "flex_rod"):
        flex_count = 1
        flex_mat_name = _register_material(rep_mat, 0)
        all_w = np.vstack([
            mp.vertices @ _wxyz_to_mat(lk.world_quat).T + np.asarray(lk.world_pos)[None, :] + shift[None, :]
            for lk in ir.links
            for mp in lk.meshes
            if len(mp.vertices) > 0
        ])
        span = np.maximum(bmax_s - bmin_s, np.array([0.008, 0.008, 0.008]))
        mass_f = float(np.clip(ir.total_mass, 0.015, 0.45))

        if ptype == "flex_soft":
            nu = float(np.clip(ir.poissons_ratio, 0.25, 0.35))
            dp = float(np.clip(ir.elasticity_damping, 0.08, 0.14))
            nx = 4 if span[0] >= 1.35 * max(span[1], span[2]) else 3
            ny = 4 if span[1] >= 1.35 * max(span[0], span[2]) else 3
            nz = 4 if span[2] >= 1.35 * max(span[0], span[1]) else 3
            n_v = nx * ny * nz
            mass_f = float(np.clip(max(mass_f, n_v * 0.0020), 0.055, 0.45))
            e_cap = 2500.0 * (mass_f / max(n_v * 0.0020, 1e-4))
            E = float(np.clip(ir.youngs_modulus, 1600.0, min(4200.0, e_cap)))
            sx, sy, sz = span[0] / (nx - 1), span[1] / (ny - 1), span[2] / (nz - 1)
            rad = float(min(0.004, 0.40 * min(sx, sy, sz)))
            zc = 0.5 * float(span[2]) + rad + 0.003
            body_xml = f"""<body name="{target_body_name}" pos="0 0 {zc:.5f}">
  <flexcomp name="{prefix}_flex" type="box" count="{nx} {ny} {nz}" spacing="{sx:.5f} {sy:.5f} {sz:.5f}" radius="{rad:.5f}" dim="3" mass="{mass_f:.4f}" material="{flex_mat_name}">
    <contact condim="3" selfcollide="none" friction="{min(mean_mu, 1.1):.2f} 0.01 0.0005" solref="0.018 1.4" solimp="0.90 0.96 0.002"/>
    <edge damping="{dp:.3f}"/>
    <elasticity young="{E:.1f}" poisson="{nu:.3f}"/>
  </flexcomp>
</body>"""

        elif ptype == "flex_cloth":
            nu = float(np.clip(ir.poissons_ratio, 0.22, 0.35))
            dp = float(np.clip(ir.elasticity_damping, 0.05, 0.12))
            # Map two largest OBB spans onto X and Y flat on tabletop
            s_sorted = np.sort(span)
            lx = float(max(0.08, s_sorted[2]))
            ly = float(max(0.06, s_sorted[1]))
            nx, ny = 7, 7
            n_v = nx * ny
            mass_f = float(np.clip(max(mass_f, n_v * 0.0014), 0.055, 0.45))
            e_cap = 4500.0 * (mass_f / max(n_v * 0.0014, 1e-4))
            E = float(np.clip(ir.youngs_modulus, 1200.0, min(5500.0, e_cap)))
            sx, sy = lx / (nx - 1), ly / (ny - 1)
            rad = float(min(0.003, 0.40 * min(sx, sy)))
            sz = float(max(0.008, 2.6 * rad))
            z0 = float(rad + 0.003)
            body_xml = f"""<body name="{target_body_name}" pos="0 0 {z0:.5f}">
  <flexcomp name="{prefix}_flex" type="grid" count="{nx} {ny} 1" spacing="{sx:.5f} {sy:.5f} {sz:.5f}" radius="{rad:.5f}" dim="2" mass="{mass_f:.4f}" material="{flex_mat_name}">
    <contact condim="3" selfcollide="none" friction="{mean_mu:.2f} 0.01 0.0005" solref="0.015 1.2" solimp="0.90 0.96 0.002"/>
    <edge damping="{dp:.3f}"/>
    <elasticity young="{E:.1f}" poisson="{nu:.3f}"/>
  </flexcomp>
</body>"""

        else:  # flex_rod (1D cable / cord / strap)
            pts_src = all_w
            # If articulated cord link centers exist, trace their centers cleanly
            rod_centers = [
                np.asarray(lk.world_pos, dtype=np.float64) + shift
                for lk in ir.links
                if "segment" in lk.name.lower() or "cord" in lk.name.lower() or "node" in lk.name.lower()
            ]
            if len(rod_centers) >= 4:
                spine = np.vstack(rod_centers)
                spine[:, 2] = np.maximum(spine[:, 2], 0.008)
            else:
                # Sample evenly spaced spine along principal axis
                c_p = pts_src - pts_src.mean(axis=0, keepdims=True)
                _, evecs = np.linalg.eigh((c_p.T @ c_p) / max(len(c_p), 1))
                u_long = evecs[:, 2]
                t_proj = c_p @ u_long
                lo, hi = float(t_proj.min()), float(t_proj.max())
                n_nodes = max(6, min(14, int(round((hi - lo) / 0.022)) + 1))
                bins = np.linspace(lo, hi, n_nodes + 1)
                spine_pts = []
                mean_p = pts_src.mean(axis=0)
                for bi in range(n_nodes):
                    mask = (t_proj >= bins[bi]) & (t_proj <= bins[bi + 1] + 1e-9)
                    if np.any(mask):
                        p_b = pts_src[mask].mean(axis=0)
                    else:
                        p_b = mean_p + (0.5 * (bins[bi] + bins[bi + 1])) * u_long
                    spine_pts.append(p_b)
                spine = np.asarray(spine_pts, dtype=np.float64)
            # Re-center XY & place bottom radius above table
            diffs = np.linalg.norm(np.diff(spine, axis=0), axis=1)
            min_seg = float(np.min(diffs)) if len(diffs) > 0 else 0.02
            if min_seg < 0.010:
                spine = np.column_stack([
                    np.linspace(-0.5 * max(span[0], 0.14), 0.5 * max(span[0], 0.14), len(spine)),
                    np.zeros(len(spine)),
                    np.full(len(spine), 0.008),
                ])
                min_seg = float(np.min(np.linalg.norm(np.diff(spine, axis=0), axis=1)))
            rad = float(np.clip(0.5 * min(grasp_rep.effective_grasp_width_m, 0.016), 0.003, 0.38 * min_seg))
            spine[:, 0] -= float(np.mean(spine[:, 0]))
            spine[:, 1] -= float(np.mean(spine[:, 1]))
            spine[:, 2] = spine[:, 2] - float(np.min(spine[:, 2])) + rad + 0.002
            pts_str = " ".join(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" for p in spine)
            elems_str = " ".join(f"{i} {i+1}" for i in range(len(spine) - 1))
            body_xml = f"""<body name="{target_body_name}" pos="0 0 0">
  <flexcomp name="{prefix}_flex" type="direct" dim="1" radius="{rad:.5f}" mass="{mass_f:.4f}" material="{flex_mat_name}" point="{pts_str}" element="{elems_str}">
    <contact condim="3" selfcollide="none" friction="{mean_mu:.2f} 0.01 0.0005" solref="0.012 1" solimp="0.92 0.98 0.001"/>
    <edge stiffness="25" damping="0.05"/>
  </flexcomp>
</body>"""

    else:
        # RIGID or ARTICULATED (all meshes -> visual .obj + CoACD convex collision hulls)
        links_map: Dict[str, ParsedLink] = {lk.name: lk for lk in ir.links}
        if ptype == "rigid" or not ir.joints or len(ir.links) == 1:
            # Collapse into a single clean rigid free-joint body (`target_body_name`)
            vis_geoms_xml: List[str] = []
            col_geoms_xml: List[str] = []
            all_col_verts: List[np.ndarray] = []
            all_col_faces: List[np.ndarray] = []
            v_off = 0
            part_counter = 0

            for lk in ir.links:
                R_l = _wxyz_to_mat(lk.world_quat)
                t_l = np.asarray(lk.world_pos, dtype=np.float64) + shift
                for mp in lk.meshes:
                    if len(mp.vertices) == 0 or len(mp.faces) == 0:
                        continue
                    v_shifted = mp.vertices @ R_l.T + t_l[None, :]
                    tm = trimesh.Trimesh(vertices=v_shifted, faces=mp.faces, process=False)
                    keep_uv = (mp.uvs is not None and mp.uv_faces is not None and len(tm.faces) <= 8000)
                    if not keep_uv:
                        tm = _decimate_trimesh(tm, max_tris=8000)
                    v_out = np.asarray(tm.vertices, dtype=np.float64)
                    f_out = np.asarray(tm.faces, dtype=np.int32)

                    vis_name = f"vis_{part_counter}.obj"
                    vis_fn = os.path.join(meshes_dir, vis_name)
                    _write_obj(
                        vis_fn,
                        v_out,
                        f_out,
                        uvs=mp.uvs if keep_uv else None,
                        uv_faces=mp.uv_faces if keep_uv else None,
                    )
                    m_mesh_name = f"{prefix}_vis_{part_counter}"
                    asset_elems.append(f'<mesh name="{m_mesh_name}" file="meshes/{vis_name}"/>')
                    mat_name = _register_material(mp.material, part_counter)
                    vis_geoms_xml.append(
                        f'<geom name="{target_body_name}_vis_{part_counter}" type="mesh" mesh="{m_mesh_name}" '
                        f'material="{mat_name}" contype="0" conaffinity="0" mass="0"/>'
                    )
                    all_col_verts.append(v_out)
                    all_col_faces.append(f_out + v_off)
                    v_off += len(v_out)
                    part_counter += 1

            combined_v = np.vstack(all_col_verts)
            combined_f = np.vstack(all_col_faces)
            hulls = _decompose_coacd(combined_v, combined_f, max_hulls=16, threshold=0.05)
            if not hulls:
                # Box fallback
                c_b = 0.5 * (bmin_s + bmax_s)
                hs_b = 0.5 * np.maximum(bmax_s - bmin_s, 0.008)
                col_geoms_xml.append(
                    f'<geom name="{target_body_name}_col_0" type="box" pos="{_format_vec(c_b,4)}" size="{_format_vec(hs_b,4)}" '
                    f'mass="{float(ir.total_mass):.4f}" friction="{mean_mu:.2f} 0.005 0.0005" condim="4" rgba="0.5 0.5 0.5 0"/>'
                )
            else:
                hull_mass = max(0.002, float(ir.total_mass) / len(hulls))
                for hi, (hv, hf) in enumerate(hulls):
                    col_name = f"col_{hi}.obj"
                    col_fn = os.path.join(meshes_dir, col_name)
                    _write_obj(col_fn, hv, hf)
                    c_mesh_name = f"{prefix}_col_{hi}"
                    asset_elems.append(f'<mesh name="{c_mesh_name}" file="meshes/{col_name}"/>')
                    col_geoms_xml.append(
                        f'<geom name="{target_body_name}_col_{hi}" type="mesh" mesh="{c_mesh_name}" '
                        f'mass="{hull_mass:.5f}" friction="{mean_mu:.2f} 0.005 0.0005" condim="4" '
                        f'solimp="0.9 0.95 0.001" solref="0.01 1" group="3" rgba="0.6 0.6 0.6 0"/>'
                    )

            inner = "\n  ".join([f'<freejoint name="{prefix}_free"/>'] + vis_geoms_xml + col_geoms_xml)
            body_xml = f'<body name="{target_body_name}" pos="0 0 0">\n  {inner}\n</body>'

        else:
            # ARTICULATED: Spanning-tree kinematic chain starting from root link
            parent_counts: Dict[str, int] = {lk.name: 0 for lk in ir.links}
            adj: Dict[str, List[Tuple[str, ParsedJoint, bool]]] = {lk.name: [] for lk in ir.links}
            for j in ir.joints:
                parent_counts[j.child_link] = parent_counts.get(j.child_link, 0) + 1
                adj.setdefault(j.parent_link, []).append((j.child_link, j, False))
                adj.setdefault(j.child_link, []).append((j.parent_link, j, True))

            root_cand = sorted(
                ir.links,
                key=lambda lk: (parent_counts.get(lk.name, 0), -float(lk.mass)),
            )[0].name

            children_map: Dict[str, List[Tuple[str, ParsedJoint, bool]]] = {lk.name: [] for lk in ir.links}
            visited = {root_cand}
            q_bfs = deque([root_cand])
            while q_bfs:
                cur = q_bfs.popleft()
                for nxt, j, reversed_edge in adj.get(cur, []):
                    if nxt in visited:
                        continue
                    visited.add(nxt)
                    children_map[cur].append((nxt, j, reversed_edge))
                    q_bfs.append(nxt)

            # Collect visual + CoACD geoms in each link's local frame (root includes canonical shift)
            link_mesh_idx = 0

            def _emit_body(lname: str, is_root: bool, via_joint: Optional[ParsedJoint], rev: bool, parent_w_pos: np.ndarray, parent_w_R: np.ndarray, indent: int) -> str:
                nonlocal link_mesh_idx, joint_count
                lk = links_map[lname]
                lk_R_w = _wxyz_to_mat(lk.world_quat)
                lk_pos_w = np.asarray(lk.world_pos, dtype=np.float64) + shift
                lines: List[str] = []
                pad = "  " * indent

                if is_root:
                    lines.append(f'{pad}<body name="{target_body_name}" pos="{_format_vec(lk_pos_w, 5)}" quat="{_format_vec(lk.world_quat, 5)}">')
                    lines.append(f'{pad}  <freejoint name="{prefix}_free"/>')
                else:
                    p_rel = parent_w_R.T @ (lk_pos_w - parent_w_pos)
                    R_rel = parent_w_R.T @ lk_R_w
                    q_rel = _mat_to_wxyz(R_rel)
                    bname = f"{target_body_name}_{_safe_name(lname)}"
                    lines.append(f'{pad}<body name="{bname}" pos="{_format_vec(p_rel, 5)}" quat="{_format_vec(q_rel, 5)}">')
                    if via_joint is not None and via_joint.joint_type in ("hinge", "slide"):
                        # Express joint pos and axis in child link's local frame
                        q_j_frame = _wxyz_to_mat(via_joint.quat0 if rev else via_joint.quat1)
                        j_pos_local = via_joint.pos0 if rev else via_joint.pos1
                        ax_local = q_j_frame @ np.asarray(via_joint.axis, dtype=np.float64)
                        ax_norm = float(np.linalg.norm(ax_local))
                        if ax_norm < 1e-8:
                            ax_local = np.array([0.0, 0.0, 1.0])
                        else:
                            ax_local = ax_local / ax_norm
                        j_xml_name = f"{prefix}_j_{joint_count}_{_safe_name(via_joint.name)}"
                        lo, hi = via_joint.lower_limit, via_joint.upper_limit
                        lines.append(
                            f'{pad}  <joint name="{j_xml_name}" type="{via_joint.joint_type}" '
                            f'pos="{_format_vec(j_pos_local, 5)}" axis="{_format_vec(ax_local, 5)}" '
                            f'range="{lo:.4f} {hi:.4f}" damping="{max(0.03, via_joint.damping):.3f}" armature="0.002"/>'
                        )
                        joint_count += 1

                # Visual & Collision geoms in link local coordinates
                l_col_v: List[np.ndarray] = []
                l_col_f: List[np.ndarray] = []
                lv_off = 0
                for mp in lk.meshes:
                    if len(mp.vertices) == 0 or len(mp.faces) == 0:
                        continue
                    tm = trimesh.Trimesh(vertices=mp.vertices, faces=mp.faces, process=False)
                    keep_uv = (mp.uvs is not None and mp.uv_faces is not None and len(tm.faces) <= 5000)
                    if not keep_uv:
                        tm = _decimate_trimesh(tm, max_tris=5000)
                    vo = np.asarray(tm.vertices, dtype=np.float64)
                    fo = np.asarray(tm.faces, dtype=np.int32)
                    v_rel = f"vis_{_safe_name(lname)}_{link_mesh_idx}.obj"
                    v_path = os.path.join(meshes_dir, v_rel)
                    _write_obj(v_path, vo, fo, uvs=mp.uvs if keep_uv else None, uv_faces=mp.uv_faces if keep_uv else None)
                    mn = f"{prefix}_vis_{link_mesh_idx}"
                    asset_elems.append(f'<mesh name="{mn}" file="meshes/{v_rel}"/>')
                    matn = _register_material(mp.material, link_mesh_idx)
                    lines.append(
                        f'{pad}  <geom name="{target_body_name}_{_safe_name(lname)}_v_{link_mesh_idx}" type="mesh" '
                        f'mesh="{mn}" material="{matn}" contype="0" conaffinity="0" mass="0"/>'
                    )
                    l_col_v.append(vo)
                    l_col_f.append(fo + lv_off)
                    lv_off += len(vo)
                    link_mesh_idx += 1

                if l_col_v:
                    hulls = _decompose_coacd(np.vstack(l_col_v), np.vstack(l_col_f), max_hulls=8, threshold=0.06)
                    if hulls:
                        hm = max(0.002, float(lk.mass) / len(hulls))
                        for hi, (hv, hf) in enumerate(hulls):
                            c_rel = f"col_{_safe_name(lname)}_{hi}.obj"
                            cfn = os.path.join(meshes_dir, c_rel)
                            _write_obj(cfn, hv, hf)
                            cmn = f"{prefix}_col_{_safe_name(lname)}_{link_mesh_idx}_{hi}"
                            asset_elems.append(f'<mesh name="{cmn}" file="meshes/{c_rel}"/>')
                            lines.append(
                                f'{pad}  <geom name="{target_body_name}_{_safe_name(lname)}_c_{hi}" type="mesh" '
                                f'mesh="{cmn}" mass="{hm:.5f}" friction="{mean_mu:.2f} 0.005 0.0005" '
                                f'condim="4" group="3" rgba="0.6 0.6 0.6 0"/>'
                            )
                    else:
                        cv = np.vstack(l_col_v)
                        c_b = 0.5 * (cv.min(0) + cv.max(0))
                        hs_b = 0.5 * np.maximum(cv.max(0) - cv.min(0), 0.005)
                        lines.append(
                            f'{pad}  <geom name="{target_body_name}_{_safe_name(lname)}_c_0" type="box" '
                            f'pos="{_format_vec(c_b,4)}" size="{_format_vec(hs_b,4)}" mass="{float(lk.mass):.5f}" '
                            f'friction="{mean_mu:.2f} 0.005 0.0005" condim="4" rgba="0.6 0.6 0.6 0"/>'
                        )

                for ch_name, ch_j, ch_rev in children_map.get(lname, []):
                    lines.append(_emit_body(ch_name, False, ch_j, ch_rev, lk_pos_w, lk_R_w, indent + 1))

                # Also attach any disconnected unvisited links directly to root so nothing gets dropped
                if is_root:
                    for extra_lk in ir.links:
                        if extra_lk.name not in visited:
                            visited.add(extra_lk.name)
                            lines.append(_emit_body(extra_lk.name, False, None, False, lk_pos_w, lk_R_w, indent + 1))

                lines.append(f'{pad}</body>')
                return "\n".join(lines)

            body_xml = _emit_body(root_cand, True, None, False, np.zeros(3), np.eye(3), 0)

    # Save standalone testable model.xml AND snippet.json
    asset_xml = "\n".join(asset_elems)
    model_xml_str = f"""<mujoco model="{prefix}">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>
    {asset_xml}
  </asset>
  <worldbody>
    <light pos="0.3 -0.3 1.5" dir="-0.2 0.2 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="table_plane" type="plane" size="2 2 0.1" pos="0 0 0" friction="1.1 0.01 0.001" contype="1" conaffinity="1" rgba="0.32 0.36 0.40 1"/>
{body_xml}
  </worldbody>
</mujoco>
"""
    model_xml_path = os.path.join(asset_dir, "model.xml")
    with open(model_xml_path, "w", encoding="utf-8") as f:
        f.write(model_xml_str)

    # Verify XML syntax eagerly
    ET.fromstring(model_xml_str)

    snippet_path = os.path.join(asset_dir, "snippet.json")
    actual_mass = float(mass_f if ptype in ("flex_soft", "flex_cloth", "flex_rod") else grasp_rep.mass_kg)
    snippet_payload = {
        "asset_id": ir.asset_id,
        "category": ir.category,
        "title": ir.title,
        "prompt": ir.prompt,
        "physics_type": ptype,
        "target_body_name": target_body_name,
        "flex_name": f"{prefix}_flex" if flex_count > 0 else "",
        "is_deformable": ptype in ("flex_soft", "flex_cloth", "flex_rod"),
        "asset_xml": asset_xml,
        "body_xml": body_xml,
        "obb_half": list(obb_half),
        "mass_kg": actual_mass,
        "friction_slide": mean_mu,
    }
    with open(snippet_path, "w", encoding="utf-8") as f:
        json.dump(snippet_payload, f, indent=2)

    return CatalogEntry(
        asset_id=ir.asset_id,
        category=ir.category,
        title=ir.title,
        prompt=ir.prompt,
        physics_type=ptype,
        source_repo=ir.source_repo,
        asset_dir=asset_dir,
        model_xml=model_xml_path,
        snippet_json=snippet_path,
        thumb_path=None,
        scale_factor=float(grasp_rep.scale_factor),
        mass_kg=actual_mass,
        friction_slide=mean_mu,
        obb_half=obb_half,
        effective_grasp_width_m=float(grasp_rep.effective_grasp_width_m),
        best_grasp_part=grasp_rep.best_grasp_part,
        joint_count=joint_count,
        flex_count=flex_count,
        is_deformable=ptype in ("flex_soft", "flex_cloth", "flex_rod"),
    )
