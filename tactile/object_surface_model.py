"""
Universal MuJoCo Object Surface, Sub-Part, and Physics Introspection Model.

Inspects ANY MuJoCo body at runtime (primitives, multi-part composites such as
dumbbells / mugs / bottles / T-tools, or arbitrary triangle meshes such as
`soda_can` and `chips_packet`) directly from `MjModel` + `MjData`:
  - Extracts true world Center of Mass (CoM), mass, AABB, support base radius,
    and per-geom friction (`mu_slide`, `mu_torsion`).
  - Decomposes the body into graspable sub-parts with 3D world orientation,
    principal axes, aperture widths, lengths, and tabletop clearance.
  - Samples a dense area-weighted oriented surface point cloud `(p_k, n_k, mu_k)`.
  - Provides fast vectorized signed-distance & outward-normal queries (`sdf_and_normal`).
  - Discovers general surface-driven antipodal contact pairs for unseen shapes.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import mujoco
import numpy as np
from scipy.spatial import ConvexHull, cKDTree


@dataclass
class SubPartInfo:
    """Geometric and physical summary of one collision geom belonging to a body."""

    geom_id: int
    geom_name: str
    geom_type: int
    center_world: np.ndarray        # (3,) geom origin (or mesh centroid) in world frame
    rot_world: np.ndarray           # (3, 3) column vectors = local or PCA axes in world frame
    principal_axis: np.ndarray      # (3,) unit vector along longest axis in world frame
    extents: np.ndarray             # (3,) half-sizes along rot_world columns
    grasp_width: float              # Narrowest/median cross-section diameter (m)
    grasp_length: float             # Length along principal_axis (m)
    mu_slide: float                 # Sliding friction coefficient
    mu_torsion: float               # Torsional friction coefficient
    dist_to_com: float              # Distance from part center to body CoM (m)
    z_min: float                    # Lowest world Z on this sub-part (m)
    z_max: float                    # Highest world Z on this sub-part (m)
    table_clearance: float          # Clearance above table_z (m)
    is_slender_handle: bool         # True if slender bar/handle/shaft suitable for wrap
    is_root_body: bool = True       # True if geom belongs directly to root target body (vs articulated child)


def _normalize(v: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > 1e-9:
        return v / n
    if fallback is not None:
        return fallback.copy()
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _sample_box_surface(half: np.ndarray, n_pts: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = float(half[0]), float(half[1]), float(half[2])
    areas = np.array([hy * hz, hy * hz, hx * hz, hx * hz, hx * hy, hx * hy], dtype=np.float64)
    probs = areas / np.maximum(np.sum(areas), 1e-12)
    faces = rng.choice(6, size=n_pts, p=probs)
    u = rng.uniform(-1.0, 1.0, size=n_pts)
    v = rng.uniform(-1.0, 1.0, size=n_pts)
    pts = np.zeros((n_pts, 3), dtype=np.float64)
    nrm = np.zeros((n_pts, 3), dtype=np.float64)

    for f_id, (axis, sign, a1, a2) in enumerate([
        (0, +1.0, 1, 2), (0, -1.0, 1, 2),
        (1, +1.0, 0, 2), (1, -1.0, 0, 2),
        (2, +1.0, 0, 1), (2, -1.0, 0, 1),
    ]):
        m = faces == f_id
        if not np.any(m):
            continue
        pts[m, axis] = sign * half[axis]
        pts[m, a1] = u[m] * half[a1]
        pts[m, a2] = v[m] * half[a2]
        nrm[m, axis] = sign
    return pts, nrm


def _sample_cylinder_surface(r: float, hz: float, n_pts: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    a_side = 2.0 * math.pi * r * (2.0 * hz)
    a_cap = math.pi * (r ** 2)
    probs = np.array([a_side, a_cap, a_cap], dtype=np.float64)
    probs /= np.maximum(np.sum(probs), 1e-12)
    zones = rng.choice(3, size=n_pts, p=probs)
    pts = np.zeros((n_pts, 3), dtype=np.float64)
    nrm = np.zeros((n_pts, 3), dtype=np.float64)

    m0 = zones == 0
    if np.any(m0):
        c = int(np.sum(m0))
        th = rng.uniform(0.0, 2.0 * math.pi, size=c)
        z = rng.uniform(-hz, hz, size=c)
        pts[m0, 0] = r * np.cos(th)
        pts[m0, 1] = r * np.sin(th)
        pts[m0, 2] = z
        nrm[m0, 0] = np.cos(th)
        nrm[m0, 1] = np.sin(th)

    for z_id, sign in ((1, +1.0), (2, -1.0)):
        mz = zones == z_id
        if np.any(mz):
            c = int(np.sum(mz))
            th = rng.uniform(0.0, 2.0 * math.pi, size=c)
            rr = r * np.sqrt(rng.uniform(0.0, 1.0, size=c))
            pts[mz, 0] = rr * np.cos(th)
            pts[mz, 1] = rr * np.sin(th)
            pts[mz, 2] = sign * hz
            nrm[mz, 2] = sign
    return pts, nrm


def _sample_sphere_surface(r: float, n_pts: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    dirs = rng.normal(0.0, 1.0, size=(n_pts, 3))
    norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
    nrm = dirs / norms
    pts = r * nrm
    return pts, nrm


def _sample_capsule_surface(r: float, hz: float, n_pts: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    a_side = 2.0 * math.pi * r * (2.0 * hz)
    a_hemi = 2.0 * math.pi * (r ** 2)
    probs = np.array([a_side, a_hemi, a_hemi], dtype=np.float64)
    probs /= np.maximum(np.sum(probs), 1e-12)
    zones = rng.choice(3, size=n_pts, p=probs)
    pts = np.zeros((n_pts, 3), dtype=np.float64)
    nrm = np.zeros((n_pts, 3), dtype=np.float64)

    m0 = zones == 0
    if np.any(m0):
        c = int(np.sum(m0))
        th = rng.uniform(0.0, 2.0 * math.pi, size=c)
        pts[m0, 0] = r * np.cos(th)
        pts[m0, 1] = r * np.sin(th)
        pts[m0, 2] = rng.uniform(-hz, hz, size=c)
        nrm[m0, 0] = np.cos(th)
        nrm[m0, 1] = np.sin(th)

    for z_id, sign in ((1, +1.0), (2, -1.0)):
        mz = zones == z_id
        if np.any(mz):
            c = int(np.sum(mz))
            _, d = _sample_sphere_surface(1.0, c, rng)
            d[:, 2] = sign * np.abs(d[:, 2])
            pts[mz] = r * d + np.array([0.0, 0.0, sign * hz])
            nrm[mz] = d
    return pts, nrm


def _sample_mesh_surface(
    verts_world: np.ndarray, faces: np.ndarray, n_pts: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    v0 = verts_world[faces[:, 0]]
    v1 = verts_world[faces[:, 1]]
    v2 = verts_world[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    valid = dbl_area > 1e-10
    if not np.any(valid):
        c = verts_world.mean(axis=0)
        pts = np.repeat(c[None, :], n_pts, axis=0)
        nrm = np.tile([0.0, 0.0, 1.0], (n_pts, 1))
        return pts, nrm

    v0, v1, v2 = v0[valid], v1[valid], v2[valid]
    tri_nrm = cross[valid] / dbl_area[valid, None]
    probs = dbl_area[valid] / np.sum(dbl_area[valid])
    tri_idx = rng.choice(len(v0), size=n_pts, p=probs)

    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_pts))[:, None]
    r2 = rng.uniform(0.0, 1.0, size=n_pts)[:, None]
    pts = (1.0 - r1) * v0[tri_idx] + r1 * (1.0 - r2) * v1[tri_idx] + r1 * r2 * v2[tri_idx]
    nrm = tri_nrm[tri_idx]
    return pts, nrm


class ObjectPhysicsModel:
    """
    Unified geometric & physical representation of any MuJoCo body for
    physics-driven graspability, wrench closure, pushing, and placement.
    """

    def __init__(
        self,
        body_id: int,
        body_name: str,
        mass: float,
        com_world: np.ndarray,
        sub_parts: List[SubPartInfo],
        surface_pts: np.ndarray,
        surface_normals: np.ndarray,
        surface_mu: np.ndarray,
        surface_part_idx: np.ndarray,
        table_z: float,
        mesh_trees: Dict[int, cKDTree],
        is_deformable: bool = False,
        flex_ids: Optional[List[int]] = None,
    ):
        self.body_id = int(body_id)
        self.body_name = str(body_name)
        self.mass = max(float(mass), 0.01)
        self.com_world = np.asarray(com_world, dtype=np.float64)
        self.sub_parts = sub_parts
        self.surface_pts = surface_pts
        self.surface_normals = surface_normals
        self.surface_mu = surface_mu
        self.surface_part_idx = surface_part_idx
        self.table_z = float(table_z)
        self._mesh_trees = mesh_trees
        self.is_deformable = bool(is_deformable)
        self.flex_ids: List[int] = list(flex_ids or [])

        self.aabb_min = np.min(surface_pts, axis=0)
        self.aabb_max = np.max(surface_pts, axis=0)
        rel = surface_pts - self.com_world[None, :]
        self.char_radius = max(0.020, float(np.sqrt(np.mean(np.sum(rel * rel, axis=1)))))

        # Estimate base support radius for anti-tipping checks
        base_mask = surface_pts[:, 2] <= (self.aabb_min[2] + 0.012)
        if np.any(base_mask):
            d_base = np.linalg.norm(surface_pts[base_mask, :2] - self.com_world[None, :2], axis=1)
            self.support_radius = max(0.012, float(np.percentile(d_base, 85)))
        else:
            self.support_radius = max(0.012, float(0.5 * min(self.aabb_max[0] - self.aabb_min[0], self.aabb_max[1] - self.aabb_min[1])))

    @classmethod
    def from_mujoco(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        body_name: str,
        table_z: float = 0.0125,
        num_surface_points: int = 512,
        rng_seed: int = 0,
        root_only: bool = False,
    ) -> "ObjectPhysicsModel":
        """Constructs ObjectPhysicsModel directly from MuJoCo MjModel & settled MjData."""
        rng = np.random.default_rng(rng_seed)
        bid = int(model.body(body_name).id)

        # Collect body and all descendant bodies
        body_ids = {bid}
        changed = True
        while changed:
            changed = False
            for b in range(model.nbody):
                if b not in body_ids and int(model.body_parentid[b]) in body_ids:
                    body_ids.add(b)
                    changed = True

        # Total mass & world CoM across subtree
        total_mass = 0.0
        weighted_com = np.zeros(3, dtype=np.float64)
        for b in body_ids:
            bm = float(model.body_mass[b])
            if bm > 0.0:
                total_mass += bm
                weighted_com += bm * data.xipos[b]
        com_world = (weighted_com / total_mass) if total_mass > 1e-6 else data.xipos[bid].copy()
        if total_mass <= 1e-6:
            total_mass = max(0.05, float(model.body_mass[bid]))

        # Find collision geoms belonging to body subtree
        geom_ids = [
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in body_ids
            and (int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0)
        ]
        if not geom_ids:
            geom_ids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in body_ids]
        if root_only and geom_ids:
            root_geoms = [g for g in geom_ids if int(model.geom_bodyid[g]) == bid]
            if root_geoms:
                geom_ids = root_geoms

        # Check native MuJoCo <flexcomp> deformable bodies attached to `body_name` / `body_ids`
        matched_flex: List[int] = []
        if int(model.nflex) > 0:
            for fi in range(int(model.nflex)):
                va = int(model.flex_vertadr[fi])
                vn = int(model.flex_vertnum[fi])
                if vn <= 0:
                    continue
                vbs = model.flex_vertbodyid[va : va + vn]
                fnm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, fi) or f"flex_{fi}"
                if any(int(vb) in body_ids or int(model.body_parentid[int(vb)]) in body_ids for vb in vbs) or (
                    not geom_ids and fnm.startswith(body_name)
                ):
                    matched_flex.append(fi)
            if not geom_ids and not matched_flex and int(model.nflex) == 1 and int(model.flex_vertnum[0]) > 0:
                matched_flex = [0]

        if not geom_ids and matched_flex:
            flex_sub_parts: List[SubPartInfo] = []
            f_pts_list: List[np.ndarray] = []
            f_nrm_list: List[np.ndarray] = []
            f_mu_list: List[np.ndarray] = []
            f_pidx_list: List[np.ndarray] = []
            f_trees: Dict[int, cKDTree] = {}
            tot_flex_m = 0.0
            w_com = np.zeros(3, dtype=np.float64)

            all_v_coords: List[np.ndarray] = []
            for fi in matched_flex:
                va = int(model.flex_vertadr[fi])
                vn = int(model.flex_vertnum[fi])
                verts = data.flexvert_xpos[va : va + vn].copy().astype(np.float64)
                all_v_coords.append(verts)
                vbs = model.flex_vertbodyid[va : va + vn]
                for vi_k, vb in enumerate(vbs):
                    bm = max(1e-4, float(model.body_mass[int(vb)]))
                    tot_flex_m += bm
                    w_com += bm * verts[vi_k]
            f_com = (w_com / max(tot_flex_m, 1e-6)) if all_v_coords else com_world

            for pidx, fi in enumerate(matched_flex):
                fnm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, fi) or f"{body_name}_flex_{fi}"
                fdim = int(model.flex_dim[fi])
                frad = max(0.0025, float(model.flex_radius[fi]))
                va = int(model.flex_vertadr[fi])
                vn = int(model.flex_vertnum[fi])
                verts = data.flexvert_xpos[va : va + vn].copy().astype(np.float64)
                fmu = max(0.20, float(model.flex_friction[fi, 0]))
                ftor = max(0.0005, float(model.flex_friction[fi, 1]))
                ea = int(model.flex_elemadr[fi])
                en = int(model.flex_elemnum[fi])
                pts_arr = np.zeros((0, 3), dtype=np.float64)
                nrm_arr = np.zeros((0, 3), dtype=np.float64)

                if fdim == 1 and en > 0:
                    ed = int(model.flex_elemdataadr[fi])
                    edges = model.flex_elem[ed : ed + 2 * en].reshape(en, 2)
                    seg_pts, seg_nrms = [], []
                    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
                    for e0, e1 in edges:
                        p0, p1 = verts[int(e0)], verts[int(e1)]
                        tvec = _normalize(p1 - p0, np.array([1.0, 0.0, 0.0]))
                        ref = np.array([0.0, 0.0, 1.0]) if abs(tvec[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                        b1 = _normalize(np.cross(ref, tvec))
                        b2 = np.cross(tvec, b1)
                        for s_frac in (0.15, 0.50, 0.85):
                            c_s = (1.0 - s_frac) * p0 + s_frac * p1
                            for ang in angles:
                                nr = math.cos(ang) * b1 + math.sin(ang) * b2
                                seg_pts.append(c_s + frad * nr)
                                seg_nrms.append(nr)
                    pts_arr = np.asarray(seg_pts, dtype=np.float64)
                    nrm_arr = np.asarray(seg_nrms, dtype=np.float64)
                elif fdim == 2 and en > 0:
                    ed = int(model.flex_elemdataadr[fi])
                    tris = model.flex_elem[ed : ed + 3 * en].reshape(en, 3)
                    s_pts, s_nrms = [], []
                    # Flip reference along dominant plane normal toward +Z consistently
                    e1_v = verts[tris[:, 1]] - verts[tris[:, 0]]
                    e2_v = verts[tris[:, 2]] - verts[tris[:, 0]]
                    raw_n = np.cross(e1_v, e2_v)
                    mean_n = _normalize(np.mean(raw_n, axis=0), np.array([0.0, 0.0, 1.0]))
                    if mean_n[2] < 0.0:
                        mean_n = -mean_n
                    for ti_k, tri in enumerate(tris):
                        v0, v1, v2 = verts[int(tri[0])], verts[int(tri[1])], verts[int(tri[2])]
                        tn = _normalize(raw_n[ti_k], mean_n)
                        if float(np.dot(tn, mean_n)) < 0.0:
                            tn = -tn
                        for uv in ((0.33, 0.33, 0.34), (0.60, 0.20, 0.20), (0.20, 0.60, 0.20)):
                            q_p = uv[0] * v0 + uv[1] * v1 + uv[2] * v2
                            s_pts.append(q_p + frad * tn)
                            s_nrms.append(tn)
                            s_pts.append(q_p - frad * tn)
                            s_nrms.append(-tn)
                    pts_arr = np.asarray(s_pts, dtype=np.float64)
                    nrm_arr = np.asarray(s_nrms, dtype=np.float64)
                else:
                    try:
                        hull = ConvexHull(verts)
                        s_pts, s_nrms = [], []
                        for sim in hull.simplices:
                            v0, v1, v2 = verts[int(sim[0])], verts[int(sim[1])], verts[int(sim[2])]
                            ctr_t = (v0 + v1 + v2) / 3.0
                            tn = _normalize(np.cross(v1 - v0, v2 - v0))
                            if float(np.dot(tn, ctr_t - f_com)) < 0.0:
                                tn = -tn
                            for uv in ((0.33, 0.33, 0.34), (0.7, 0.15, 0.15), (0.15, 0.7, 0.15), (0.15, 0.15, 0.7)):
                                qp = uv[0] * v0 + uv[1] * v1 + uv[2] * v2 + frad * tn
                                s_pts.append(qp)
                                s_nrms.append(tn)
                        pts_arr = np.asarray(s_pts, dtype=np.float64)
                        nrm_arr = np.asarray(s_nrms, dtype=np.float64)
                    except Exception:
                        pts_arr = verts.copy()
                        nrm_arr = np.asarray([_normalize(v - f_com) for v in verts], dtype=np.float64)

                # PCA OBB for flex subpart
                cw = np.mean(verts, axis=0)
                centered_f = pts_arr - cw[None, :]
                evals_f, evecs_f = np.linalg.eigh((centered_f.T @ centered_f) / max(len(centered_f), 1))
                ord_f = np.argsort(evals_f)
                rot_f = evecs_f[:, ord_f]
                if np.linalg.det(rot_f) < 0:
                    rot_f[:, 0] = -rot_f[:, 0]
                proj_f = centered_f @ rot_f
                ext_f = 0.5 * (proj_f.max(axis=0) - proj_f.min(axis=0))
                gw = 2.0 * float(ext_f[0])
                gl = 2.0 * float(ext_f[2])
                fake_gid = -1 - int(fi)
                f_trees[fake_gid] = cKDTree(pts_arr)
                flex_sub_parts.append(
                    SubPartInfo(
                        geom_id=fake_gid,
                        geom_name=fnm,
                        geom_type=int(mujoco.mjtGeom.mjGEOM_MESH),
                        center_world=cw,
                        rot_world=rot_f,
                        principal_axis=_normalize(rot_f[:, 2]),
                        extents=ext_f,
                        grasp_width=gw,
                        grasp_length=gl,
                        mu_slide=fmu,
                        mu_torsion=ftor,
                        dist_to_com=float(np.linalg.norm(cw - f_com)),
                        z_min=float(np.min(pts_arr[:, 2])),
                        z_max=float(np.max(pts_arr[:, 2])),
                        table_clearance=max(0.0, float(np.min(pts_arr[:, 2])) - table_z),
                        is_slender_handle=bool(gw <= 0.032 and gl >= 1.65 * max(gw, 1e-4)),
                    )
                )
                f_pts_list.append(pts_arr)
                f_nrm_list.append(nrm_arr)
                f_mu_list.append(np.full(len(pts_arr), fmu, dtype=np.float64))
                f_pidx_list.append(np.full(len(pts_arr), pidx, dtype=np.int32))

            return cls(
                body_id=bid,
                body_name=body_name,
                mass=max(tot_flex_m, 0.01),
                com_world=f_com,
                sub_parts=flex_sub_parts,
                surface_pts=np.vstack(f_pts_list),
                surface_normals=np.vstack(f_nrm_list),
                surface_mu=np.concatenate(f_mu_list),
                surface_part_idx=np.concatenate(f_pidx_list),
                table_z=table_z,
                mesh_trees=f_trees,
                is_deformable=True,
                flex_ids=matched_flex,
            )

        if not geom_ids:
            raise ValueError(f"Body '{body_name}' has no geoms in MuJoCo model.")

        # Allocate sampling points proportionally to surface area (capped total on dense multi-hull assets)
        area_weights: List[float] = []
        for gid in geom_ids:
            gtype = int(model.geom_type[gid])
            gsize = model.geom_size[gid]
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                hx, hy, hz = max(1e-4, float(gsize[0])), max(1e-4, float(gsize[1])), max(1e-4, float(gsize[2]))
                aw = hx * hy + hy * hz + hz * hx
            elif gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
                r, hz = max(1e-4, float(gsize[0])), max(1e-4, float(gsize[1]))
                aw = r * (r + hz)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                r = max(1e-4, float(gsize[0]))
                aw = r * r
            elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                a, b, c = max(1e-4, float(gsize[0])), max(1e-4, float(gsize[1])), max(1e-4, float(gsize[2]))
                aw = a * b + b * c + c * a
            else:
                mid = int(model.geom_dataid[gid])
                if mid >= 0 and int(model.mesh_vertnum[mid]) > 0:
                    vadr = int(model.mesh_vertadr[mid])
                    vnum = int(model.mesh_vertnum[mid])
                    vm = model.mesh_vert[vadr : vadr + vnum].reshape(-1, 3)
                    sp = np.maximum(vm.max(axis=0) - vm.min(axis=0), 1e-4)
                    aw = float(sp[0] * sp[1] + sp[1] * sp[2] + sp[2] * sp[0])
                else:
                    aw = 1e-4
            area_weights.append(max(1e-6, float(aw)))

        n_geoms = len(geom_ids)
        if n_geoms <= 3:
            geom_npts = [
                max(256 if int(model.geom_type[gid]) not in (
                    int(mujoco.mjtGeom.mjGEOM_BOX),
                    int(mujoco.mjtGeom.mjGEOM_CYLINDER),
                    int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                    int(mujoco.mjtGeom.mjGEOM_SPHERE),
                    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
                ) else 48, int(num_surface_points) // max(1, n_geoms))
                for gid in geom_ids
            ]
        else:
            budget = min(960, max(int(num_surface_points), 512))
            min_per = 12 if n_geoms > 12 else 28
            tot_aw = max(sum(area_weights), 1e-9)
            geom_npts = [max(min_per, int(round(budget * aw / tot_aw))) for aw in area_weights]

        sub_parts: List[SubPartInfo] = []
        all_pts: List[np.ndarray] = []
        all_nrm: List[np.ndarray] = []
        all_mu: List[np.ndarray] = []
        all_pidx: List[np.ndarray] = []
        mesh_trees: Dict[int, cKDTree] = {}

        for pidx, gid in enumerate(geom_ids):
            pts_g = int(geom_npts[pidx])
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"{body_name}_geom_{gid}"
            gtype = int(model.geom_type[gid])
            gsize = model.geom_size[gid].copy()
            gpos = data.geom_xpos[gid].copy()
            grot = data.geom_xmat[gid].reshape(3, 3).copy()
            mu_slide = max(0.05, float(model.geom_friction[gid, 0]))
            mu_tor = max(0.0005, float(model.geom_friction[gid, 1]))

            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                extents = gsize[:3].copy()
                p_loc, n_loc = _sample_box_surface(extents, pts_g, rng)
                p_w = p_loc @ grot.T + gpos
                n_w = n_loc @ grot.T
                eff_rot = grot
                s_ext = np.sort(extents)
                grasp_width = 2.0 * float(s_ext[0])
                grasp_length = 2.0 * float(s_ext[2])
                p_axis = grot[:, int(np.argmax(extents))]
                center_w = gpos
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                r, hz = float(gsize[0]), float(gsize[1])
                extents = np.array([r, r, hz], dtype=np.float64)
                p_loc, n_loc = _sample_cylinder_surface(r, hz, pts_g, rng)
                p_w = p_loc @ grot.T + gpos
                n_w = n_loc @ grot.T
                eff_rot = grot
                grasp_width = 2.0 * r
                grasp_length = 2.0 * hz
                p_axis = grot[:, 2]
                center_w = gpos
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                r, hz = float(gsize[0]), float(gsize[1])
                extents = np.array([r, r, hz + r], dtype=np.float64)
                p_loc, n_loc = _sample_capsule_surface(r, hz, pts_g, rng)
                p_w = p_loc @ grot.T + gpos
                n_w = n_loc @ grot.T
                eff_rot = grot
                grasp_width = 2.0 * r
                grasp_length = 2.0 * (hz + r)
                p_axis = grot[:, 2]
                center_w = gpos
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                r = float(gsize[0])
                extents = np.array([r, r, r], dtype=np.float64)
                p_loc, n_loc = _sample_sphere_surface(r, pts_g, rng)
                p_w = p_loc + gpos
                n_w = n_loc
                eff_rot = np.eye(3, dtype=np.float64)
                grasp_width = 2.0 * r
                grasp_length = 2.0 * r
                p_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                center_w = gpos
            elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                extents = np.maximum(gsize[:3].copy(), 1e-4)
                _, dirs = _sample_sphere_surface(1.0, pts_g, rng)
                p_loc = dirs * extents[None, :]
                n_loc = dirs / extents[None, :]
                n_loc /= np.maximum(np.linalg.norm(n_loc, axis=1, keepdims=True), 1e-9)
                p_w = p_loc @ grot.T + gpos
                n_w = n_loc @ grot.T
                eff_rot = grot
                s_ext = np.sort(extents)
                grasp_width = 2.0 * float(s_ext[0])
                grasp_length = 2.0 * float(s_ext[2])
                p_axis = grot[:, int(np.argmax(extents))]
                center_w = gpos
            else:
                # Triangle mesh (or fallback): transform vertices to world frame & run PCA OBB
                mid = int(model.geom_dataid[gid])
                vadr = int(model.mesh_vertadr[mid])
                vnum = int(model.mesh_vertnum[mid])
                fadr = int(model.mesh_faceadr[mid])
                fnum = int(model.mesh_facenum[mid])
                v_loc = model.mesh_vert[vadr : vadr + vnum].reshape(-1, 3).astype(np.float64)
                f_loc = model.mesh_face[fadr : fadr + fnum].reshape(-1, 3)
                v_w = v_loc @ grot.T + gpos
                p_w, n_w = _sample_mesh_surface(v_w, f_loc, pts_g, rng)

                center_w = 0.5 * (v_w.min(axis=0) + v_w.max(axis=0))
                centered = v_w - v_w.mean(axis=0, keepdims=True)
                cov = (centered.T @ centered) / max(len(centered), 1)
                evals, evecs = np.linalg.eigh(cov)
                order = np.argsort(evals)  # ascending: [shortest, mid, longest]
                eff_rot = evecs[:, order]
                if np.linalg.det(eff_rot) < 0:
                    eff_rot[:, 0] = -eff_rot[:, 0]
                proj = (v_w - center_w[None, :]) @ eff_rot
                extents = 0.5 * (proj.max(axis=0) - proj.min(axis=0))
                grasp_width = 2.0 * float(extents[0])
                grasp_length = 2.0 * float(extents[2])
                p_axis = _normalize(eff_rot[:, 2])
                mesh_trees[gid] = cKDTree(p_w)

            z_min = float(np.min(p_w[:, 2]))
            z_max = float(np.max(p_w[:, 2]))
            dist_to_com = float(np.linalg.norm(center_w - com_world))
            clearance = max(0.0, z_min - table_z)
            is_slender = bool(grasp_width <= 0.032 and grasp_length >= 1.65 * max(grasp_width, 1e-4))

            sub_parts.append(
                SubPartInfo(
                    geom_id=gid,
                    geom_name=gname,
                    geom_type=gtype,
                    center_world=center_w,
                    rot_world=eff_rot,
                    principal_axis=_normalize(p_axis),
                    extents=extents,
                    grasp_width=grasp_width,
                    grasp_length=grasp_length,
                    mu_slide=mu_slide,
                    mu_torsion=mu_tor,
                    dist_to_com=dist_to_com,
                    z_min=z_min,
                    z_max=z_max,
                    table_clearance=clearance,
                    is_slender_handle=is_slender,
                    is_root_body=(int(model.geom_bodyid[gid]) == int(bid)),
                )
            )
            all_pts.append(p_w)
            all_nrm.append(n_w / np.maximum(np.linalg.norm(n_w, axis=1, keepdims=True), 1e-9))
            all_mu.append(np.full(len(p_w), mu_slide, dtype=np.float64))
            all_pidx.append(np.full(len(p_w), pidx, dtype=np.int32))

        return cls(
            body_id=bid,
            body_name=body_name,
            mass=total_mass,
            com_world=com_world,
            sub_parts=sub_parts,
            surface_pts=np.vstack(all_pts),
            surface_normals=np.vstack(all_nrm),
            surface_mu=np.concatenate(all_mu),
            surface_part_idx=np.concatenate(all_pidx),
            table_z=table_z,
            mesh_trees=mesh_trees,
        )

    def _part_sdf_and_normal(self, pidx: int, part: SubPartInfo, query_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        q = np.atleast_2d(np.asarray(query_pts, dtype=np.float64))
        n = len(q)

        if part.geom_id in self._mesh_trees:
            mask = self.surface_part_idx == pidx
            pts_m = self.surface_pts[mask]
            nrm_m = self.surface_normals[mask]
            _, nn_idx = self._mesh_trees[part.geom_id].query(q)
            diff = q - pts_m[nn_idx]
            n_out = nrm_m[nn_idx]
            sdf = np.sum(diff * n_out, axis=1)
            return sdf, n_out

        # Transform query points into part local frame
        q_loc = (q - part.center_world[None, :]) @ part.rot_world

        if part.geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            r = float(part.extents[0])
            dist = np.linalg.norm(q_loc, axis=1)
            sdf = dist - r
            n_loc = q_loc / np.maximum(dist[:, None], 1e-9)
            n_loc[dist <= 1e-9] = np.array([0.0, 0.0, 1.0])
            return sdf, n_loc @ part.rot_world.T

        if part.geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
            b = part.extents
            d = np.abs(q_loc) - b[None, :]
            out = np.maximum(d, 0.0)
            out_norm = np.linalg.norm(out, axis=1)
            in_dist = np.minimum(np.max(d, axis=1), 0.0)
            sdf = out_norm + in_dist

            n_loc = np.zeros_like(q_loc)
            ext_mask = out_norm > 1e-9
            if np.any(ext_mask):
                n_loc[ext_mask] = (out[ext_mask] / out_norm[ext_mask, None]) * np.sign(q_loc[ext_mask])
            if np.any(~ext_mask):
                idx_max = np.argmax(d[~ext_mask], axis=1)
                rows = np.where(~ext_mask)[0]
                for r_i, ax in zip(rows, idx_max):
                    n_loc[r_i, ax] = 1.0 if q_loc[r_i, ax] >= 0.0 else -1.0
            return sdf, n_loc @ part.rot_world.T

        if part.geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r = float(part.extents[0])
            hz = float(part.extents[2])
            rho = np.linalg.norm(q_loc[:, :2], axis=1)
            d_rad = rho - r
            d_z = np.abs(q_loc[:, 2]) - hz
            out_r = np.maximum(d_rad, 0.0)
            out_z = np.maximum(d_z, 0.0)
            out_len = np.hypot(out_r, out_z)
            in_dist = np.minimum(np.maximum(d_rad, d_z), 0.0)
            sdf = out_len + in_dist

            n_loc = np.zeros_like(q_loc)
            rad_dir = q_loc[:, :2] / np.maximum(rho[:, None], 1e-9)
            rad_dir[rho <= 1e-9] = np.array([1.0, 0.0])
            # Decide dominant normal direction cleanly
            on_cap = (d_z >= d_rad) & (out_r <= 1e-7) | (out_z > out_r)
            if np.any(out_len > 1e-9):
                m = out_len > 1e-9
                n_loc[m, :2] = rad_dir[m] * (out_r[m] / out_len[m])[:, None]
                n_loc[m, 2] = np.sign(q_loc[m, 2]) * (out_z[m] / out_len[m])
            if np.any(out_len <= 1e-9):
                m_in = out_len <= 1e-9
                cap_in = m_in & on_cap
                side_in = m_in & ~on_cap
                n_loc[cap_in, 2] = np.where(q_loc[cap_in, 2] >= 0.0, 1.0, -1.0)
                n_loc[side_in, :2] = rad_dir[side_in]
            return sdf, n_loc @ part.rot_world.T

        if part.geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r = float(part.extents[0])
            hz = max(0.0, float(part.extents[2]) - r)
            z_clamped = np.clip(q_loc[:, 2], -hz, hz)
            spine = np.column_stack([np.zeros(n), np.zeros(n), z_clamped])
            diff = q_loc - spine
            dist = np.linalg.norm(diff, axis=1)
            sdf = dist - r
            n_loc = diff / np.maximum(dist[:, None], 1e-9)
            n_loc[dist <= 1e-9] = np.array([1.0, 0.0, 0.0])
            return sdf, n_loc @ part.rot_world.T

        # Ellipsoid smooth radial approximation
        e = np.maximum(part.extents, 1e-4)
        scaled = q_loc / e[None, :]
        snorm = np.linalg.norm(scaled, axis=1)
        grad = q_loc / (e[None, :] ** 2)
        gnorm = np.maximum(np.linalg.norm(grad, axis=1), 1e-9)
        sdf = (snorm - 1.0) * snorm / np.maximum(np.linalg.norm(scaled / e[None, :], axis=1), 1e-9)
        return sdf, (grad / gnorm[:, None]) @ part.rot_world.T

    def sdf_and_normal(self, query_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Vectorized exact signed distance, outward unit normal, and surface friction
        for arbitrary world points `(N, 3)` against the union of all sub-parts.

        Returns:
            sdf: (N,) negative inside object, 0 on surface, positive outside
            normals: (N, 3) outward unit normal in world frame
            mus: (N,) sliding friction of the closest sub-part
        """
        q = np.atleast_2d(np.asarray(query_pts, dtype=np.float64))
        n = len(q)
        best_sdf = np.full(n, 1e6, dtype=np.float64)
        best_nrm = np.zeros((n, 3), dtype=np.float64)
        best_mu = np.full(n, self.sub_parts[0].mu_slide, dtype=np.float64)

        for pidx, part in enumerate(self.sub_parts):
            sdf_p, nrm_p = self._part_sdf_and_normal(pidx, part, q)
            better = sdf_p < best_sdf
            if np.any(better):
                best_sdf[better] = sdf_p[better]
                best_nrm[better] = nrm_p[better]
                best_mu[better] = part.mu_slide
        return best_sdf, best_nrm, best_mu

    def sample_antipodal_pairs(
        self,
        min_width: float = 0.008,
        max_width: float = 0.088,
        max_pairs: int = 36,
    ) -> List[Dict[str, object]]:
        """
        Discovers geometry-agnostic antipodal contact pairs across the surface cloud
        (handles unseen meshes and composite intersections naturally).
        """
        pts = self.surface_pts
        nrms = self.surface_normals
        mus = self.surface_mu
        valid_z = pts[:, 2] >= (self.table_z + 0.006)
        idx_pool = np.where(valid_z)[0]
        if len(idx_pool) < 4:
            idx_pool = np.arange(len(pts))
        if len(idx_pool) > 180:
            step = max(1, len(idx_pool) // 180)
            idx_pool = idx_pool[::step][:180]

        sub_p = pts[idx_pool]
        sub_n = nrms[idx_pool]
        sub_m = mus[idx_pool]
        sub_pi = self.surface_part_idx[idx_pool]

        diff = sub_p[None, :, :] - sub_p[:, None, :]  # (K, K, 3): vec A -> B
        dist = np.linalg.norm(diff, axis=2)
        dot_n = sub_n @ sub_n.T  # want < -0.60 (opposite outward normals)

        valid_mask = (dist >= min_width) & (dist <= max_width) & (dot_n <= -0.60)
        ia, ib = np.where(np.triu(valid_mask, k=1))
        if len(ia) == 0:
            return []

        ab = diff[ia, ib] / np.maximum(dist[ia, ib, None], 1e-9)
        # Friction cone alignment with line-of-centers
        align_a = -np.sum(ab * sub_n[ia], axis=1)  # ab vs inward normal at A (-n_a)
        align_b = np.sum(ab * sub_n[ib], axis=1)   # -ab vs inward normal at B (-n_b)
        min_align = np.minimum(align_a, align_b)
        good = min_align >= 0.78
        if not np.any(good):
            good = min_align >= 0.60
        if not np.any(good):
            return []

        ia, ib = ia[good], ib[good]
        min_align = min_align[good]
        widths = dist[ia, ib]
        midpoints = 0.5 * (sub_p[ia] + sub_p[ib])
        com_dists = np.linalg.norm(midpoints - self.com_world[None, :], axis=1) / self.char_radius
        clearance = np.clip((midpoints[:, 2] - self.table_z) / 0.04, 0.0, 1.0)
        width_pref = 1.0 - np.abs(widths - 0.048) / 0.055
        scores = 1.4 * min_align - 0.9 * com_dists + 0.5 * clearance + 0.4 * width_pref

        top_order = np.argsort(scores)[::-1][:max_pairs]
        pairs = []
        for idx in top_order:
            k_a, k_b = int(ia[idx]), int(ib[idx])
            pairs.append(
                {
                    "p_a": sub_p[k_a],
                    "p_b": sub_p[k_b],
                    "n_a": sub_n[k_a],
                    "n_b": sub_n[k_b],
                    "axis": _normalize(sub_p[k_b] - sub_p[k_a]),
                    "midpoint": midpoints[idx],
                    "width": float(widths[idx]),
                    "mu": float(min(sub_m[k_a], sub_m[k_b])),
                    "part_name": self.sub_parts[int(sub_pi[k_a])].geom_name,
                    "score": float(scores[idx]),
                }
            )
        return pairs
