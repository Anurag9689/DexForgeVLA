"""
Pure-Python OpenUSD (`pxr`), URDF, and OBJ Parser for USDCraft v1 & v2 Assets.

Extracts link meshes, linear->sRGB PBR diffuse colors/textures, inertial mass/friction,
revolute/prismatic joint kinematics, and deformable soft/cloth/rod parameters into
`ParsedAssetIR` without Omniverse or Isaac Sim dependencies.
"""
from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class ParsedMaterial:
    name: str
    diffuse_rgba: Tuple[float, float, float, float] = (0.72, 0.72, 0.72, 1.0)
    metallic: float = 0.0
    roughness: float = 0.65
    texture_path: Optional[str] = None


@dataclass
class ParsedMeshPart:
    name: str
    vertices: np.ndarray          # (V, 3) float64 in link-local meters (Z-up)
    faces: np.ndarray             # (F, 3) int32
    uvs: Optional[np.ndarray] = None       # (V_uv, 2) float64
    uv_faces: Optional[np.ndarray] = None  # (F, 3) int32
    material: ParsedMaterial = field(default_factory=lambda: ParsedMaterial(name="default"))
    link_name: str = "root"
    is_visual: bool = True


@dataclass
class ParsedJoint:
    name: str
    joint_type: str               # "hinge", "slide", "fixed"
    parent_link: str
    child_link: str
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    pos0: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat0: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z
    pos1: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat1: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    lower_limit: float = -1.5708
    upper_limit: float = 1.5708
    damping: float = 0.05
    stiffness: float = 0.0


@dataclass
class ParsedLink:
    name: str
    mass: float = 0.12
    friction_slide: float = 0.75
    meshes: List[ParsedMeshPart] = field(default_factory=list)
    world_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    world_quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z
    is_deformable: bool = False
    deformable_kind: str = ""  # "", "volume", "surface", "rod"


@dataclass
class ParsedAssetIR:
    asset_id: str
    category: str
    title: str
    prompt: str
    source_repo: str
    source_path: str
    physics_type: str  # "rigid", "articulated", "flex_soft", "flex_cloth", "flex_rod"
    links: List[ParsedLink]
    joints: List[ParsedJoint] = field(default_factory=list)
    youngs_modulus: float = 6000.0
    poissons_ratio: float = 0.35
    elasticity_damping: float = 0.05
    total_mass: float = 0.12
    is_anchored: bool = False


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (np.maximum(c, 1e-12) ** (1.0 / 2.4)) - 0.055)


def _triangulate_faces(counts: np.ndarray, indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fan-triangulates polygon face arrays, returning `(tri_indices (F,3), tri_corner_indices (F,3))`."""
    tris: List[Tuple[int, int, int]] = []
    corner_tris: List[Tuple[int, int, int]] = []
    cur = 0
    for c in counts:
        ci = int(c)
        if ci == 3:
            tris.append((int(indices[cur]), int(indices[cur + 1]), int(indices[cur + 2])))
            corner_tris.append((cur, cur + 1, cur + 2))
        elif ci > 3:
            i0 = int(indices[cur])
            for k in range(1, ci - 1):
                tris.append((i0, int(indices[cur + k]), int(indices[cur + k + 1])))
                corner_tris.append((cur, cur + k, cur + k + 1))
        cur += ci
    if not tris:
        return np.zeros((0, 3), dtype=np.int32), np.zeros((0, 3), dtype=np.int32)
    return np.asarray(tris, dtype=np.int32), np.asarray(corner_tris, dtype=np.int32)


def _rot_mat_to_wxyz(mat3: np.ndarray) -> Tuple[float, float, float, float]:
    u, _, vt = np.linalg.svd(mat3)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    q_xyzw = Rotation.from_matrix(r).as_quat()
    return (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))


def _usd_quat_to_wxyz(q) -> Tuple[float, float, float, float]:
    if q is None:
        return (1.0, 0.0, 0.0, 0.0)
    im = q.GetImaginary()
    return (float(q.GetReal()), float(im[0]), float(im[1]), float(im[2]))


def _extract_material_from_prim(prim, stage_dir: str, mat_cache: Dict[str, ParsedMaterial]) -> ParsedMaterial:
    from pxr import UsdShade

    bound_mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not bound_mat or not bound_mat.GetPrim().IsValid():
        for child in prim.GetChildren():
            if child.GetTypeName() == "GeomSubset":
                bound_mat, _ = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()
                if bound_mat and bound_mat.GetPrim().IsValid():
                    break
    if not bound_mat or not bound_mat.GetPrim().IsValid():
        return ParsedMaterial(name="default")

    mpath = str(bound_mat.GetPath())
    if mpath in mat_cache:
        return mat_cache[mpath]

    mat_name = bound_mat.GetPrim().GetName() or "mat"
    rgba = [0.72, 0.72, 0.72, 1.0]
    metallic = 0.0
    roughness = 0.65
    tex_path: Optional[str] = None

    for ch in bound_mat.GetPrim().GetChildren():
        if ch.GetTypeName() != "Shader":
            continue
        shader = UsdShade.Shader(ch)
        sid = shader.GetIdAttr().Get() if shader.GetIdAttr() else ""
        if sid == "UsdPreviewSurface" or ch.GetName() == "PreviewSurface":
            dc_attr = ch.GetAttribute("inputs:diffuseColor")
            if dc_attr and dc_attr.HasValue():
                val = dc_attr.Get()
                srgb = _linear_to_srgb(np.array([val[0], val[1], val[2]], dtype=np.float64))
                rgba[0], rgba[1], rgba[2] = float(srgb[0]), float(srgb[1]), float(srgb[2])
            op_attr = ch.GetAttribute("inputs:opacity")
            if op_attr and op_attr.HasValue():
                rgba[3] = float(np.clip(op_attr.Get(), 0.25, 1.0))
            m_attr = ch.GetAttribute("inputs:metallic")
            if m_attr and m_attr.HasValue():
                metallic = float(np.clip(m_attr.Get(), 0.0, 1.0))
            r_attr = ch.GetAttribute("inputs:roughness")
            if r_attr and r_attr.HasValue():
                roughness = float(np.clip(r_attr.Get(), 0.05, 1.0))
        elif sid == "UsdUVTexture" or "BaseColor" in ch.GetName() or "Diffuse" in ch.GetName():
            f_attr = ch.GetAttribute("inputs:file")
            if f_attr and f_attr.HasValue():
                ap = f_attr.Get()
                raw_rel = getattr(ap, "path", None) or str(ap).strip("@")
                cand = os.path.normpath(os.path.join(stage_dir, raw_rel))
                if os.path.isfile(cand):
                    tex_path = cand
                else:
                    # Also search textures/<basename> relative to stage_dir
                    alt = os.path.join(stage_dir, "textures", os.path.basename(raw_rel))
                    if os.path.isfile(alt):
                        tex_path = alt

    if tex_path is not None and max(rgba[:3]) < 0.85:
        # Avoid darkening albedo textures when Shader also kept a tint
        rgba[0], rgba[1], rgba[2] = 1.0, 1.0, 1.0

    parsed = ParsedMaterial(
        name=mat_name,
        diffuse_rgba=(rgba[0], rgba[1], rgba[2], rgba[3]),
        metallic=metallic,
        roughness=roughness,
        texture_path=tex_path,
    )
    mat_cache[mpath] = parsed
    return parsed


def _classify_physics_type(
    meta: Dict[str, object],
    has_volume_deform: bool,
    has_surface_deform: bool,
    has_rod_hint: bool,
    moving_joint_count: int,
    link_names: List[str],
    category: str,
    title: str,
) -> str:
    explicit = str(meta.get("force_physics_type", "")).strip().lower()
    if explicit in ("rigid", "articulated", "flex_soft", "flex_cloth", "flex_rod"):
        return explicit

    text = f"{category} {title}".lower()
    mechs = set()
    realized = meta.get("realized") if isinstance(meta.get("realized"), dict) else {}
    if isinstance(realized, dict) and isinstance(realized.get("mechanisms"), list):
        mechs = {str(x).upper() for x in realized["mechanisms"]}

    rod_words = ("cable", "cord", "rope", "strap", "hose", "lanyard", "leash", "ribbon", "shoelace", "belt", "wire", "yarn", "string")
    is_pure_rod = (has_rod_hint or ("ROD" in mechs and "SURFACE" not in mechs)) and any(w in text for w in rod_words)
    if is_pure_rod or (has_rod_hint and "SURFACE" not in mechs and not has_volume_deform and any("cord" in n or "rope" in n or "cable" in n for n in link_names)):
        return "flex_rod"
    if "VOLUME" in mechs or has_volume_deform:
        if "RIGID" not in mechs or any(w in text for w in ("sponge", "foam", "plush", "pillow", "cushion", "squishy", "toy", "gummy", "stress", "eraser", "bread")):
            return "flex_soft"
    if "SURFACE" in mechs or has_surface_deform:
        return "flex_cloth"
    if moving_joint_count >= 1:
        return "articulated"
    return "rigid"


def _parse_usd(
    usd_path: str,
    meta: Dict[str, object],
    asset_id: str,
    source_repo: str,
    source_path: str,
) -> ParsedAssetIR:
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")
    stage_dir = os.path.dirname(os.path.abspath(usd_path))
    up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Z").upper()
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    xc = UsdGeom.XformCache()

    # Rotate +90 deg about X if USD stage is Y-up so resulting geometry is MuJoCo Z-up
    R_up = (
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        if up_axis == "Y"
        else np.eye(3, dtype=np.float64)
    )

    # Read deformable PhysicsMaterials for stiffness/damping/friction hints
    youngs = 6000.0
    poisson = 0.35
    el_damp = 0.05
    global_mu = 0.78
    for pr in stage.Traverse():
        if pr.GetTypeName() == "Material" and "PhysicsMaterials" in str(pr.GetPath()):
            ya = pr.GetAttribute("omniphysics:youngsModulus")
            if ya and ya.HasValue():
                youngs = float(ya.Get())
            pa = pr.GetAttribute("omniphysics:poissonsRatio")
            if pa and pa.HasValue():
                poisson = float(pa.Get())
            da = pr.GetAttribute("physxDeformableMaterial:elasticityDamping")
            if da and da.HasValue():
                el_damp = float(da.Get())
            fa = pr.GetAttribute("omniphysics:staticFriction")
            if fa and fa.HasValue():
                global_mu = float(np.clip(fa.Get(), 0.25, 1.5))

    # Locate Link prims under /Asset/Links, or fall back to Rigid/Mesh top-level bodies
    links_scope = stage.GetPrimAtPath("/Asset/Links")
    if links_scope and links_scope.IsValid():
        link_prims = [c for c in links_scope.GetChildren() if c.IsValid()]
    else:
        link_prims = [
            pr for pr in stage.Traverse()
            if pr.IsA(UsdGeom.Xform)
            and (pr.HasAPI(UsdPhysics.RigidBodyAPI) or pr.GetAttribute("omniphysics:mass").IsValid())
        ]
        if not link_prims:
            # Wrap entire stage under a single synthetic root link
            root_prim = stage.GetDefaultPrim() or stage.GetPseudoRoot()
            link_prims = [root_prim]

    mat_cache: Dict[str, ParsedMaterial] = {}
    parsed_links: List[ParsedLink] = []
    link_by_path: Dict[str, str] = {}
    has_volume_deform = False
    has_surface_deform = False

    for idx, lprim in enumerate(link_prims):
        lname = lprim.GetName() or f"link_{idx}"
        if lname in ("PseudoRoot", "/"):
            lname = "root"
        link_by_path[str(lprim.GetPath())] = lname

        # Link mass & friction
        mass_attr = lprim.GetAttribute("physics:mass")
        if not (mass_attr and mass_attr.HasValue()):
            mass_attr = lprim.GetAttribute("omniphysics:mass")
        lmass = float(mass_attr.Get()) if (mass_attr and mass_attr.HasValue()) else 0.12
        if lmass <= 1e-6:
            lmass = 0.08

        # Link transform (convert row-vector GfMatrix4d -> local->world)
        M_link = xc.GetLocalToWorldTransform(lprim) if lprim.GetPath() != "/" else None
        if M_link is not None:
            t_l = np.array(M_link.ExtractTranslation(), dtype=np.float64) * mpu
            R_l = np.array(M_link.ExtractRotationMatrix(), dtype=np.float64).T  # column vectors
            t_l_z = R_up @ t_l
            R_l_z = R_up @ R_l
            world_pos = (float(t_l_z[0]), float(t_l_z[1]), float(t_l_z[2]))
            world_quat = _rot_mat_to_wxyz(R_l_z)
            M_link_inv = M_link.GetInverse()
        else:
            world_pos = (0.0, 0.0, 0.0)
            world_quat = (1.0, 0.0, 0.0, 0.0)
            M_link_inv = None

        # Detect link deformability
        is_def = False
        def_kind = ""
        for desc in Usd.PrimRange(lprim):
            if desc.GetTypeName() == "TetMesh":
                is_def = True
                def_kind = "volume"
                has_volume_deform = True
            elif desc.GetAttribute("omniphysics:restBendAnglesDefault").HasValue():
                is_def = True
                if not def_kind:
                    def_kind = "surface"
                has_surface_deform = True

        # Extract meshes belonging to this link: prefer Visuals/Visual, fallback to simulation/all meshes
        all_meshes: List[Tuple[object, bool, bool]] = []
        for desc in Usd.PrimRange(lprim):
            if not desc.IsA(UsdGeom.Mesh):
                continue
            pstr = str(desc.GetPath())
            in_col = ("/Collisions" in pstr) or ("/Collision" in pstr)
            in_vis = ("/Visuals" in pstr) or ("/Visual" in pstr)
            purpose_attr = UsdGeom.Imageable(desc).GetPurposeAttr()
            purpose = str(purpose_attr.Get()) if (purpose_attr and purpose_attr.HasValue()) else "default"
            if in_col:
                continue
            if purpose == "guide" and not in_vis:
                # Guide simulation cloth mesh is fallback only
                all_meshes.append((desc, False, False))
            else:
                all_meshes.append((desc, True, True))

        # Prefer primary visual meshes if present
        vis_entries = [e for e in all_meshes if e[1]]
        chosen = vis_entries if vis_entries else all_meshes

        mesh_parts: List[ParsedMeshPart] = []
        for m_i, (mprim, _, _) in enumerate(chosen):
            umesh = UsdGeom.Mesh(mprim)
            pts_val = umesh.GetPointsAttr().Get()
            if not pts_val:
                dp_attr = mprim.GetAttribute("deformablePose:default:omniphysics:points")
                pts_val = dp_attr.Get() if (dp_attr and dp_attr.HasValue()) else None
            cnt_val = umesh.GetFaceVertexCountsAttr().Get()
            idx_val = umesh.GetFaceVertexIndicesAttr().Get()
            if not pts_val or not cnt_val or not idx_val:
                continue

            pts_np = np.asarray(pts_val, dtype=np.float64).reshape(-1, 3)
            M_mesh = xc.GetLocalToWorldTransform(mprim)
            if M_link_inv is not None:
                M_rel = M_mesh * M_link_inv
                R_rel = np.array(M_rel.ExtractRotationMatrix(), dtype=np.float64)  # row-vector mult v @ R_rel
                t_rel = np.array(M_rel.ExtractTranslation(), dtype=np.float64)
                pts_local = (pts_np @ R_rel + t_rel[None, :]) * mpu
            else:
                R_w = np.array(M_mesh.ExtractRotationMatrix(), dtype=np.float64)
                t_w = np.array(M_mesh.ExtractTranslation(), dtype=np.float64)
                pts_local = (pts_np @ R_w + t_w[None, :]) * mpu
            if up_axis == "Y":
                pts_local = pts_local @ R_up.T

            tris, corner_tris = _triangulate_faces(
                np.asarray(cnt_val, dtype=np.int32),
                np.asarray(idx_val, dtype=np.int32),
            )
            if len(tris) == 0:
                continue

            # Optional UVs
            uvs_out: Optional[np.ndarray] = None
            uv_faces_out: Optional[np.ndarray] = None
            pv = UsdGeom.PrimvarsAPI(mprim).GetPrimvar("st")
            if pv and pv.HasValue():
                uv_raw = np.asarray(pv.Get(), dtype=np.float64).reshape(-1, 2)
                interp = str(pv.GetInterpolation() or "vertex")
                pv_idx = pv.GetIndices()
                if pv_idx is not None and len(pv_idx) > 0:
                    uv_idx_arr = np.asarray(pv_idx, dtype=np.int32)
                    if interp == "faceVarying" and len(uv_idx_arr) > int(np.max(corner_tris)):
                        uvs_out = uv_raw
                        uv_faces_out = uv_idx_arr[corner_tris]
                    elif len(uv_idx_arr) == len(pts_local):
                        uvs_out = uv_raw
                        uv_faces_out = uv_idx_arr[tris]
                else:
                    if interp == "faceVarying" and len(uv_raw) > int(np.max(corner_tris)):
                        uvs_out = uv_raw
                        uv_faces_out = corner_tris
                    elif len(uv_raw) == len(pts_local):
                        uvs_out = uv_raw
                        uv_faces_out = tris

            mat = _extract_material_from_prim(mprim, stage_dir, mat_cache)
            pname = f"{lname}_{mprim.GetName()}_{m_i}"
            mesh_parts.append(
                ParsedMeshPart(
                    name=pname,
                    vertices=pts_local,
                    faces=tris,
                    uvs=uvs_out,
                    uv_faces=uv_faces_out,
                    material=mat,
                    link_name=lname,
                    is_visual=True,
                )
            )

        if mesh_parts:
            parsed_links.append(
                ParsedLink(
                    name=lname,
                    mass=lmass,
                    friction_slide=global_mu,
                    meshes=mesh_parts,
                    world_pos=world_pos,
                    world_quat=world_quat,
                    is_deformable=is_def,
                    deformable_kind=def_kind,
                )
            )

    # Extract joints under /Asset/Joints (or anywhere in stage)
    parsed_joints: List[ParsedJoint] = []
    valid_link_names = {lk.name for lk in parsed_links}
    for pr in stage.Traverse():
        if not pr.IsA(UsdPhysics.Joint):
            continue
        tname = pr.GetTypeName()
        if tname == "PhysicsRevoluteJoint":
            jtype = "hinge"
        elif tname == "PhysicsPrismaticJoint":
            jtype = "slide"
        elif tname == "PhysicsFixedJoint":
            jtype = "fixed"
        else:
            # Generic PhysicsJoint (spherical/D6 bend joint on cord chains) -> hinge
            jtype = "hinge"

        pj = UsdPhysics.Joint(pr)
        b0 = pj.GetBody0Rel().GetTargets()
        b1 = pj.GetBody1Rel().GetTargets()
        if not b0 or not b1:
            continue
        p_name = link_by_path.get(str(b0[0]), str(b0[0]).split("/")[-1])
        c_name = link_by_path.get(str(b1[0]), str(b1[0]).split("/")[-1])
        if p_name not in valid_link_names or c_name not in valid_link_names or p_name == c_name:
            continue

        ax_attr = pr.GetAttribute("physics:axis")
        ax_str = str(ax_attr.Get() if (ax_attr and ax_attr.HasValue()) else "Z").upper()
        axis_map = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
        ax_vec = R_up @ np.asarray(axis_map.get(ax_str, (0.0, 0.0, 1.0)), dtype=np.float64)

        p0_attr = pj.GetLocalPos0Attr()
        p1_attr = pj.GetLocalPos1Attr()
        r0_attr = pj.GetLocalRot0Attr()
        r1_attr = pj.GetLocalRot1Attr()
        p0 = np.asarray(p0_attr.Get(), dtype=np.float64) * mpu if (p0_attr and p0_attr.HasValue()) else np.zeros(3)
        p1 = np.asarray(p1_attr.Get(), dtype=np.float64) * mpu if (p1_attr and p1_attr.HasValue()) else np.zeros(3)
        if up_axis == "Y":
            p0 = R_up @ p0
            p1 = R_up @ p1
        q0 = _usd_quat_to_wxyz(r0_attr.Get() if (r0_attr and r0_attr.HasValue()) else None)
        q1 = _usd_quat_to_wxyz(r1_attr.Get() if (r1_attr and r1_attr.HasValue()) else None)

        lo_a = pr.GetAttribute("physics:lowerLimit")
        hi_a = pr.GetAttribute("physics:upperLimit")
        lo = float(lo_a.Get()) if (lo_a and lo_a.HasValue() and np.isfinite(lo_a.Get())) else (-90.0 if jtype == "hinge" else -0.05)
        hi = float(hi_a.Get()) if (hi_a and hi_a.HasValue() and np.isfinite(hi_a.Get())) else (90.0 if jtype == "hinge" else 0.05)
        if jtype == "hinge":
            lo = math.radians(max(-180.0, min(180.0, lo)))
            hi = math.radians(max(-180.0, min(180.0, hi)))
            if hi <= lo + 1e-4:
                lo, hi = -1.5708, 1.5708
        else:
            lo = float(lo) * mpu
            hi = float(hi) * mpu
            if hi <= lo + 1e-4:
                lo, hi = -0.06, 0.06

        parsed_joints.append(
            ParsedJoint(
                name=pr.GetName(),
                joint_type=jtype,
                parent_link=p_name,
                child_link=c_name,
                axis=(float(ax_vec[0]), float(ax_vec[1]), float(ax_vec[2])),
                pos0=(float(p0[0]), float(p0[1]), float(p0[2])),
                quat0=q0,
                pos1=(float(p1[0]), float(p1[1]), float(p1[2])),
                quat1=q1,
                lower_limit=lo,
                upper_limit=hi,
                damping=0.05,
                stiffness=0.0,
            )
        )

    moving_j = sum(1 for j in parsed_joints if j.joint_type in ("hinge", "slide"))
    category = str(meta.get("category", asset_id))
    title = str(meta.get("title", category))
    prompt = str(meta.get("prompt", title))
    has_rod_hint = bool(meta.get("rod") in (True, "true", "True", "1"))
    phys_type = _classify_physics_type(
        meta=meta,
        has_volume_deform=has_volume_deform,
        has_surface_deform=has_surface_deform,
        has_rod_hint=has_rod_hint,
        moving_joint_count=moving_j,
        link_names=[lk.name for lk in parsed_links],
        category=category,
        title=title,
    )
    tot_m = float(sum(lk.mass for lk in parsed_links)) if parsed_links else 0.12

    return ParsedAssetIR(
        asset_id=asset_id,
        category=category,
        title=title,
        prompt=prompt,
        source_repo=source_repo,
        source_path=source_path,
        physics_type=phys_type,
        links=parsed_links,
        joints=parsed_joints,
        youngs_modulus=youngs,
        poissons_ratio=float(np.clip(poisson, 0.15, 0.45)),
        elasticity_damping=float(np.clip(el_damp, 0.01, 0.25)),
        total_mass=tot_m,
    )


def _parse_obj_or_urdf(
    input_path: str,
    meta: Dict[str, object],
    asset_id: str,
    source_repo: str,
    source_path: str,
) -> ParsedAssetIR:
    import trimesh

    ext = os.path.splitext(input_path)[1].lower()
    category = str(meta.get("category", asset_id))
    title = str(meta.get("title", category))
    prompt = str(meta.get("prompt", title))
    forced = str(meta.get("force_physics_type", "")).strip().lower()

    if ext == ".urdf":
        urdf_dir = os.path.dirname(os.path.abspath(input_path))
        root = ET.parse(input_path).getroot()
        links: List[ParsedLink] = []
        joints: List[ParsedJoint] = []
        for lel in root.findall("link"):
            lname = lel.get("name", "link")
            iner = lel.find("inertial/mass")
            lmass = float(iner.get("value", "0.1")) if iner is not None else 0.1
            parts: List[ParsedMeshPart] = []
            for vi, vel in enumerate(lel.findall("visual")):
                geom = vel.find("geometry")
                if geom is None:
                    continue
                mel = geom.find("mesh")
                bel = geom.find("box")
                cel = geom.find("cylinder")
                sel = geom.find("sphere")
                tm = None
                if mel is not None and mel.get("filename"):
                    mpath = os.path.join(urdf_dir, mel.get("filename").replace("package://", ""))
                    if os.path.isfile(mpath):
                        tm = trimesh.load(mpath, force="mesh")
                        if mel.get("scale"):
                            sc = np.array([float(x) for x in mel.get("scale").split()[:3]], dtype=np.float64)
                            tm.vertices *= sc[None, :]
                elif bel is not None:
                    sz = [float(x) for x in bel.get("size", "0.05 0.05 0.05").split()[:3]]
                    tm = trimesh.creation.box(extents=sz)
                elif cel is not None:
                    tm = trimesh.creation.cylinder(radius=float(cel.get("radius", "0.03")), height=float(cel.get("length", "0.10")))
                elif sel is not None:
                    tm = trimesh.creation.icosphere(radius=float(sel.get("radius", "0.04")))
                if tm is not None and len(tm.vertices) > 0:
                    org = vel.find("origin")
                    if org is not None:
                        xyz = np.array([float(x) for x in org.get("xyz", "0 0 0").split()[:3]])
                        rpy = [float(x) for x in org.get("rpy", "0 0 0").split()[:3]]
                        R_v = Rotation.from_euler("xyz", rpy, degrees=False).as_matrix()
                        verts = np.asarray(tm.vertices, dtype=np.float64) @ R_v.T + xyz[None, :]
                    else:
                        verts = np.asarray(tm.vertices, dtype=np.float64)
                    parts.append(
                        ParsedMeshPart(
                            name=f"{lname}_v{vi}",
                            vertices=verts,
                            faces=np.asarray(tm.faces, dtype=np.int32),
                            link_name=lname,
                        )
                    )
            if parts:
                links.append(ParsedLink(name=lname, mass=lmass, meshes=parts))
        for jel in root.findall("joint"):
            jt_raw = jel.get("type", "fixed")
            jtype = "hinge" if jt_raw in ("revolute", "continuous") else ("slide" if jt_raw == "prismatic" else "fixed")
            par = jel.find("parent")
            chd = jel.find("child")
            if par is None or chd is None:
                continue
            org = jel.find("origin")
            xyz = tuple(float(x) for x in org.get("xyz", "0 0 0").split()[:3]) if org is not None else (0.0, 0.0, 0.0)
            rpy = [float(x) for x in org.get("rpy", "0 0 0").split()[:3]] if org is not None else [0.0, 0.0, 0.0]
            q_wxyz = _rot_mat_to_wxyz(Rotation.from_euler("xyz", rpy, degrees=False).as_matrix())
            ax_el = jel.find("axis")
            ax = tuple(float(x) for x in ax_el.get("xyz", "0 0 1").split()[:3]) if ax_el is not None else (0.0, 0.0, 1.0)
            lim = jel.find("limit")
            lo = float(lim.get("lower", "-1.57")) if lim is not None else -1.57
            hi = float(lim.get("upper", "1.57")) if lim is not None else 1.57
            joints.append(
                ParsedJoint(
                    name=jel.get("name", f"j_{len(joints)}"),
                    joint_type=jtype,
                    parent_link=par.get("link", ""),
                    child_link=chd.get("link", ""),
                    axis=ax,
                    pos0=xyz,
                    quat0=q_wxyz,
                    lower_limit=lo,
                    upper_limit=hi,
                )
            )
        moving_j = sum(1 for j in joints if j.joint_type in ("hinge", "slide"))
        ptype = forced if forced in ("rigid", "articulated", "flex_soft", "flex_cloth", "flex_rod") else ("articulated" if moving_j > 0 else "rigid")
        return ParsedAssetIR(
            asset_id=asset_id,
            category=category,
            title=title,
            prompt=prompt,
            source_repo=source_repo,
            source_path=source_path,
            physics_type=ptype,
            links=links,
            joints=joints,
            total_mass=float(sum(l.mass for l in links)) or 0.12,
        )

    tm = trimesh.load(input_path, force="mesh")
    part = ParsedMeshPart(
        name=f"{asset_id}_geom",
        vertices=np.asarray(tm.vertices, dtype=np.float64),
        faces=np.asarray(tm.faces, dtype=np.int32),
        link_name="root",
    )
    ptype = forced if forced in ("rigid", "articulated", "flex_soft", "flex_cloth", "flex_rod") else "rigid"
    return ParsedAssetIR(
        asset_id=asset_id,
        category=category,
        title=title,
        prompt=prompt,
        source_repo=source_repo,
        source_path=source_path,
        physics_type=ptype,
        links=[ParsedLink(name="root", mass=0.12, meshes=[part])],
        total_mass=0.12,
    )


def parse_asset(
    asset_dir_or_file: str,
    meta_override: Optional[Dict[str, object]] = None,
    source_repo: str = "local",
) -> ParsedAssetIR:
    """
    Parses an asset directory (containing `meta.json` + `.usdc`/`.usd`/`.urdf`/`.obj`)
    or a single asset file directly into a canonical `ParsedAssetIR`.
    """
    meta: Dict[str, object] = {}
    entry_file: Optional[str] = None
    src_path = os.path.abspath(asset_dir_or_file)

    if os.path.isdir(src_path):
        meta_p = os.path.join(src_path, "meta.json")
        if os.path.isfile(meta_p):
            with open(meta_p, "r", encoding="utf-8") as f:
                meta = json.load(f)
        if meta_override:
            meta.update(meta_override)
        # Prefer physx entry in meta.json
        assets_blk = meta.get("assets", {}) if isinstance(meta.get("assets"), dict) else {}
        physx_blk = assets_blk.get("physx", {}) if isinstance(assets_blk.get("physx"), dict) else {}
        if physx_blk.get("entry"):
            cand = os.path.join(src_path, str(physx_blk["entry"]))
            if os.path.isfile(cand):
                entry_file = cand
        if entry_file is None:
            for root_d, _, files in os.walk(src_path):
                for fn in sorted(files):
                    if fn.endswith((".usdc", ".usd", ".usda", ".urdf", ".obj")):
                        entry_file = os.path.join(root_d, fn)
                        break
                if entry_file is not None:
                    break
        asset_id = str(meta.get("object_id") or os.path.basename(src_path))
    else:
        entry_file = src_path
        parent_meta = os.path.join(os.path.dirname(os.path.dirname(src_path)), "meta.json")
        if os.path.isfile(parent_meta):
            with open(parent_meta, "r", encoding="utf-8") as f:
                meta = json.load(f)
        if meta_override:
            meta.update(meta_override)
        asset_id = str(meta.get("object_id") or os.path.splitext(os.path.basename(src_path))[0])

    if entry_file is None or not os.path.isfile(entry_file):
        raise FileNotFoundError(f"No .usdc/.usd/.urdf/.obj file found in '{asset_dir_or_file}'")

    # Sanitize asset_id for XML safety
    safe_id = "".join(c if (c.isalnum() or c == "_") else "_" for c in asset_id).strip("_") or "asset"
    ext = os.path.splitext(entry_file)[1].lower()
    if ext in (".usdc", ".usd", ".usda"):
        return _parse_usd(entry_file, meta=meta, asset_id=safe_id, source_repo=source_repo, source_path=src_path)
    return _parse_obj_or_urdf(entry_file, meta=meta, asset_id=safe_id, source_repo=source_repo, source_path=src_path)
