"""
Batched Differentiable GPU Target-Object & Environment/Clutter Signed Distance Field
(PyTorch CUDA) matching MuJoCo `ObjectPhysicsModel`, workbench, bin, robot stand,
and arbitrary dynamic clutter objects.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple
import math
import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from tactile.object_surface_model import ObjectPhysicsModel, _normalize
from teleop import (
    BIN_FLOOR_Z,
    BIN_X_RANGE,
    BIN_Y_RANGE,
    WORKBENCH_X_MAX,
    WORKBENCH_X_MIN,
    WORKBENCH_Y_MAX,
    WORKBENCH_Y_MIN,
)


@dataclass
class _GPUGeomPart:
    geom_type: int
    center: torch.Tensor       # (3,)
    rot: torch.Tensor          # (3, 3) local -> world
    extents: torch.Tensor      # (3,)
    mu: float
    mesh_pts: Optional[torch.Tensor] = None   # (M, 3)
    mesh_nrm: Optional[torch.Tensor] = None   # (M, 3)
    mesh_bmin: Optional[torch.Tensor] = None  # (3,)
    mesh_bmax: Optional[torch.Tensor] = None  # (3,)

    def __post_init__(self) -> None:
        if self.mesh_pts is not None and self.mesh_pts.shape[0] > 0:
            if self.mesh_bmin is None:
                self.mesh_bmin = self.mesh_pts.amin(dim=0)
            if self.mesh_bmax is None:
                self.mesh_bmax = self.mesh_pts.amax(dim=0)


def _eval_part_sdf(part: _GPUGeomPart, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Smoothly differentiable signed distance + outward unit normal for `(B, N, 3)` query points.
    Uses epsilon-safe norms so `torch.where` never introduces NaN gradients across inactive branches.
    """
    B, N, _ = q.shape
    gt = part.geom_type

    if part.mesh_pts is not None and part.mesh_nrm is not None and part.mesh_pts.shape[0] > 0:
        pts_m = part.mesh_pts  # (M, 3)
        nrm_m = part.mesh_nrm  # (M, 3)
        q_flat = q.reshape(-1, 3)  # (BN, 3)
        d_mat = torch.cdist(q_flat, pts_m)  # (BN, M)
        k = min(4, pts_m.shape[0])
        top_d, top_i = torch.topk(d_mat, k=k, dim=-1, largest=False)
        w = torch.softmax(-top_d / 0.004, dim=-1)  # (BN, k)
        near_p = torch.sum(w.unsqueeze(-1) * pts_m[top_i], dim=-2)
        near_n = F.normalize(torch.sum(w.unsqueeze(-1) * nrm_m[top_i], dim=-2), dim=-1, eps=1e-8)
        plane_sdf = torch.sum((q_flat - near_p) * near_n, dim=-1)

        # Back-facing mesh normals outside the AABB give huge negative plane distances;
        # guard exterior queries with positive Euclidean distance and outward radial normals.
        bmin = part.mesh_bmin if part.mesh_bmin is not None else pts_m.amin(dim=0)
        bmax = part.mesh_bmax if part.mesh_bmax is not None else pts_m.amax(dim=0)
        out_box = torch.any((q_flat < (bmin - 0.004)) | (q_flat > (bmax + 0.004)), dim=-1)
        use_ext = out_box | ((top_d[:, 0] > 0.025) & (plane_sdf >= -0.005))
        delta = q_flat - near_p
        euclid = torch.sqrt(torch.sum(delta * delta, dim=-1) + 1e-12)
        ext_nrm = delta / euclid.unsqueeze(-1)

        sdf = torch.where(use_ext, euclid, plane_sdf)
        nrm = torch.where(use_ext.unsqueeze(-1), ext_nrm, near_n)
        return sdf.view(B, N), nrm.view(B, N, 3)

    q_loc = torch.einsum("bni,ij->bnj", q - part.center.view(1, 1, 3), part.rot)

    if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = part.extents[0]
        dist = torch.sqrt(torch.sum(q_loc * q_loc, dim=-1) + 1e-12)
        sdf = dist - r
        n_loc = q_loc / dist.unsqueeze(-1)
        n_out = torch.einsum("bnj,ij->bni", n_loc, part.rot)
        return sdf, n_out

    if gt == int(mujoco.mjtGeom.mjGEOM_BOX):
        b = part.extents.view(1, 1, 3)
        d = torch.abs(q_loc) - b
        out = torch.clamp(d, min=0.0)
        out_sq = torch.sum(out * out, dim=-1)
        out_norm = torch.sqrt(out_sq + 1e-12)
        in_dist = torch.clamp(torch.max(d, dim=-1).values, max=0.0)
        sdf = torch.sqrt(out_sq + 1e-12) * (out_sq > 1e-12).to(q.dtype) + in_dist

        # Smooth hybrid normal (exact outside, smooth dominant-face softmax inside)
        sgn = torch.where(q_loc >= 0.0, 1.0, -1.0)
        n_ext = (out / out_norm.unsqueeze(-1)) * sgn
        face_w = torch.softmax(d / 0.003, dim=-1)
        n_int = F.normalize(face_w * sgn, dim=-1, eps=1e-8)
        is_ext = (out_sq > 1e-10).unsqueeze(-1)
        n_loc = torch.where(is_ext, n_ext, n_int)
        n_out = torch.einsum("bnj,ij->bni", n_loc, part.rot)
        return sdf, n_out

    if gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        r = part.extents[0]
        hz = part.extents[2]
        rho = torch.sqrt(torch.sum(q_loc[..., :2] * q_loc[..., :2], dim=-1) + 1e-12)
        d_rad = rho - r
        d_z = torch.abs(q_loc[..., 2]) - hz
        out_r = torch.clamp(d_rad, min=0.0)
        out_z = torch.clamp(d_z, min=0.0)
        out_sq = out_r * out_r + out_z * out_z
        out_len = torch.sqrt(out_sq + 1e-12)
        in_dist = torch.clamp(torch.maximum(d_rad, d_z), max=0.0)
        sdf = out_len * (out_sq > 1e-12).to(q.dtype) + in_dist

        rad_dir = q_loc[..., :2] / rho.unsqueeze(-1)
        sgn_z = torch.where(q_loc[..., 2] >= 0.0, 1.0, -1.0)
        n_ext_xy = rad_dir * (out_r / out_len).unsqueeze(-1)
        n_ext_z = sgn_z * (out_z / out_len)
        n_ext = torch.cat([n_ext_xy, n_ext_z.unsqueeze(-1)], dim=-1)

        cap_w = torch.sigmoid((d_z - d_rad) / 0.002).unsqueeze(-1)
        n_cap = torch.cat([torch.zeros_like(rad_dir), sgn_z.unsqueeze(-1)], dim=-1)
        n_side = torch.cat([rad_dir, torch.zeros_like(sgn_z).unsqueeze(-1)], dim=-1)
        n_int = F.normalize(cap_w * n_cap + (1.0 - cap_w) * n_side, dim=-1, eps=1e-8)

        n_loc = torch.where((out_sq > 1e-10).unsqueeze(-1), n_ext, n_int)
        n_out = torch.einsum("bnj,ij->bni", n_loc, part.rot)
        return sdf, n_out

    if gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        r = part.extents[0]
        hz = torch.clamp(part.extents[2] - r, min=0.0)
        z_cl = torch.clamp(q_loc[..., 2], min=-hz, max=hz)
        diff = q_loc - torch.stack([torch.zeros_like(z_cl), torch.zeros_like(z_cl), z_cl], dim=-1)
        dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-12)
        sdf = dist - r
        n_loc = diff / dist.unsqueeze(-1)
        n_out = torch.einsum("bnj,ij->bni", n_loc, part.rot)
        return sdf, n_out

    # Ellipsoid fallback
    e = torch.clamp(part.extents, min=1e-4).view(1, 1, 3)
    scaled = q_loc / e
    snorm = torch.sqrt(torch.sum(scaled * scaled, dim=-1) + 1e-12)
    grad = q_loc / (e * e)
    gnorm = torch.sqrt(torch.sum(grad * grad, dim=-1) + 1e-12)
    den = torch.sqrt(torch.sum((scaled / e) ** 2, dim=-1) + 1e-12)
    sdf = (snorm - 1.0) * snorm / den
    n_loc = grad / gnorm.unsqueeze(-1)
    n_out = torch.einsum("bnj,ij->bni", n_loc, part.rot)
    return sdf, n_out


def _eval_env_box_sdf_only(center: torch.Tensor, rot: torch.Tensor, half: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    q_loc = torch.einsum("bni,ij->bnj", q - center.view(1, 1, 3), rot)
    d = torch.abs(q_loc) - half.view(1, 1, 3)
    out = torch.clamp(d, min=0.0)
    out_norm = torch.sqrt(torch.sum(out * out, dim=-1) + 1e-12) * (torch.sum(out * out, dim=-1) > 1e-12).to(q.dtype)
    in_dist = torch.clamp(torch.max(d, dim=-1).values, max=0.0)
    return out_norm + in_dist


def _eval_part_sdf_only_np(
    part_np: Tuple[
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
    ],
    q_np: np.ndarray,
) -> np.ndarray:
    """Vectorized float32 NumPy single-pose signed distance for `(N, 3)` points (mirrors `_eval_part_sdf`)."""
    gt, center, rot, extents, mesh_pts, mesh_nrm, mesh_bmin, mesh_bmax = part_np
    if mesh_pts is not None and mesh_nrm is not None and mesh_pts.shape[0] > 0:
        diff_m = q_np[:, None, :] - mesh_pts[None, :, :]
        d_mat = np.sqrt(np.sum(diff_m * diff_m, axis=-1) + np.float32(1e-12))
        k = min(4, int(mesh_pts.shape[0]))
        top_i_raw = np.argpartition(d_mat, k - 1, axis=1)[:, :k]
        row_idx = np.arange(q_np.shape[0])[:, None]
        top_d_raw = d_mat[row_idx, top_i_raw]
        order = np.argsort(top_d_raw, axis=1)
        top_i = top_i_raw[row_idx, order]
        top_d = top_d_raw[row_idx, order]
        shifted = -top_d / np.float32(0.004)
        shifted = shifted - np.max(shifted, axis=-1, keepdims=True)
        w = np.exp(shifted)
        w = w / np.sum(w, axis=-1, keepdims=True)
        near_p = np.sum(w[:, :, None] * mesh_pts[top_i], axis=1)
        near_n_raw = np.sum(w[:, :, None] * mesh_nrm[top_i], axis=1)
        near_n = near_n_raw / np.maximum(np.linalg.norm(near_n_raw, axis=-1, keepdims=True), np.float32(1e-8))
        plane_sdf = np.sum((q_np - near_p) * near_n, axis=-1)
        bmin = mesh_bmin if mesh_bmin is not None else np.min(mesh_pts, axis=0)
        bmax = mesh_bmax if mesh_bmax is not None else np.max(mesh_pts, axis=0)
        out_box = np.any((q_np < (bmin - np.float32(0.004))) | (q_np > (bmax + np.float32(0.004))), axis=-1)
        use_ext = out_box | ((top_d[:, 0] > np.float32(0.025)) & (plane_sdf >= np.float32(-0.005)))
        delta = q_np - near_p
        euclid = np.sqrt(np.sum(delta * delta, axis=-1) + np.float32(1e-12))
        return np.where(use_ext, euclid, plane_sdf).astype(np.float32)

    q_loc = (q_np - center[None, :]) @ rot

    if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return (np.sqrt(np.sum(q_loc * q_loc, axis=-1) + np.float32(1e-12)) - extents[0]).astype(np.float32)

    if gt == int(mujoco.mjtGeom.mjGEOM_BOX):
        d = np.abs(q_loc) - extents[None, :]
        out = np.maximum(d, np.float32(0.0))
        out_sq = np.sum(out * out, axis=-1)
        in_dist = np.minimum(np.max(d, axis=-1), np.float32(0.0))
        return (np.sqrt(out_sq + np.float32(1e-12)) * (out_sq > np.float32(1e-12)).astype(np.float32) + in_dist).astype(np.float32)

    if gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        r = extents[0]
        hz = extents[2]
        rho = np.sqrt(np.sum(q_loc[:, :2] * q_loc[:, :2], axis=-1) + np.float32(1e-12))
        d_rad = rho - r
        d_z = np.abs(q_loc[:, 2]) - hz
        out_r = np.maximum(d_rad, np.float32(0.0))
        out_z = np.maximum(d_z, np.float32(0.0))
        out_sq = out_r * out_r + out_z * out_z
        in_dist = np.minimum(np.maximum(d_rad, d_z), np.float32(0.0))
        return (np.sqrt(out_sq + np.float32(1e-12)) * (out_sq > np.float32(1e-12)).astype(np.float32) + in_dist).astype(np.float32)

    if gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        r = extents[0]
        hz = np.float32(max(0.0, float(extents[2] - r)))
        z_cl = np.clip(q_loc[:, 2], -hz, hz)
        dx = q_loc[:, 0]
        dy = q_loc[:, 1]
        dz = q_loc[:, 2] - z_cl
        return (np.sqrt(dx * dx + dy * dy + dz * dz + np.float32(1e-12)) - r).astype(np.float32)

    # Ellipsoid fallback
    e = np.maximum(extents, np.float32(1e-4))[None, :]
    scaled = q_loc / e
    snorm = np.sqrt(np.sum(scaled * scaled, axis=-1) + np.float32(1e-12))
    den = np.sqrt(np.sum((scaled / e) ** 2, axis=-1) + np.float32(1e-12))
    return ((snorm - np.float32(1.0)) * snorm / den).astype(np.float32)


class GPUSceneSDF:
    """
    Batched PyTorch CUDA signed distance representation of:
      1. Target object (union of primitives / composites / oriented mesh cloud),
      2. Static workspace environment (tabletop, bin walls/floor, robot stand),
      3. Dynamic movable clutter bodies on the table.
    """

    def __init__(
        self,
        obj_parts: List[_GPUGeomPart],
        env_boxes: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        clutter_parts: List[_GPUGeomPart],
        table_z: float,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        self.obj_parts = obj_parts
        self.env_boxes = env_boxes
        self.clutter_parts = clutter_parts
        self.table_z = float(table_z)
        self.device = device
        self.dtype = dtype
        self.obj_mu_vec: Optional[torch.Tensor] = (
            torch.tensor([p.mu for p in obj_parts], dtype=dtype, device=device) if obj_parts else None
        )
        if env_boxes:
            self.env_box_ctr: Optional[torch.Tensor] = torch.stack([b[0] for b in env_boxes], dim=0)
            self.env_box_rot: Optional[torch.Tensor] = torch.stack([b[1] for b in env_boxes], dim=0)
            self.env_box_half: Optional[torch.Tensor] = torch.stack([b[2] for b in env_boxes], dim=0)
        else:
            self.env_box_ctr = None
            self.env_box_rot = None
            self.env_box_half = None
        self._np_cache: Optional[Tuple[List[Any], List[Any], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = None

    @classmethod
    def from_mujoco(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        obj_model: ObjectPhysicsModel,
        robot_body_ids: Set[int],
        table_z: float = 0.0125,
        device: Optional[torch.device] = None,
    ) -> "GPUSceneSDF":
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32

        # 1. Target object sub-parts
        obj_parts: List[_GPUGeomPart] = []
        for pidx, sp in enumerate(obj_model.sub_parts):
            m_pts_t: Optional[torch.Tensor] = None
            m_nrm_t: Optional[torch.Tensor] = None
            if sp.geom_id in obj_model._mesh_trees:
                mask = obj_model.surface_part_idx == pidx
                m_pts_t = torch.tensor(obj_model.surface_pts[mask], dtype=dtype, device=device)
                m_nrm_t = torch.tensor(obj_model.surface_normals[mask], dtype=dtype, device=device)
            obj_parts.append(
                _GPUGeomPart(
                    geom_type=int(sp.geom_type),
                    center=torch.tensor(sp.center_world, dtype=dtype, device=device),
                    rot=torch.tensor(sp.rot_world, dtype=dtype, device=device),
                    extents=torch.tensor(sp.extents, dtype=dtype, device=device),
                    mu=float(sp.mu_slide),
                    mesh_pts=m_pts_t,
                    mesh_nrm=m_nrm_t,
                )
            )

        # 2. Static environment boxes (bin walls/floor, robot stand) — tabletop plane evaluated analytically
        env_boxes: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        env_box_prefixes = ("bin_", "base_plate", "vertical_post", "arm_base_block")
        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if not any(gname.startswith(p) for p in env_box_prefixes):
                continue
            if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                continue
            env_boxes.append(
                (
                    torch.tensor(data.geom_xpos[gid], dtype=dtype, device=device),
                    torch.tensor(data.geom_xmat[gid].reshape(3, 3), dtype=dtype, device=device),
                    torch.tensor(model.geom_size[gid][:3], dtype=dtype, device=device),
                )
            )

        # 3. Movable clutter bodies (all free-joint bodies except target & robot)
        clutter_parts: List[_GPUGeomPart] = []
        free_type = int(mujoco.mjtJoint.mjJNT_FREE)
        target_bid = int(obj_model.body_id)
        for bid in range(1, model.nbody):
            if bid == target_bid or bid in robot_body_ids:
                continue
            jadr = int(model.body_jntadr[bid])
            if jadr < 0 or int(model.jnt_type[jadr]) != free_type:
                continue
            # Skip parked inactive clutter slots placed well below tabletop
            if float(data.xpos[bid, 2]) < -1.0:
                continue
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"clutter_{bid}"
            try:
                c_om = ObjectPhysicsModel.from_mujoco(model, data, bname, table_z=table_z, num_surface_points=192)
            except Exception:
                continue
            for c_pidx, sp in enumerate(c_om.sub_parts):
                m_pts_t = None
                m_nrm_t = None
                if sp.geom_id in c_om._mesh_trees:
                    cmask = c_om.surface_part_idx == c_pidx
                    m_pts_t = torch.tensor(c_om.surface_pts[cmask], dtype=dtype, device=device)
                    m_nrm_t = torch.tensor(c_om.surface_normals[cmask], dtype=dtype, device=device)
                clutter_parts.append(
                    _GPUGeomPart(
                        geom_type=int(sp.geom_type),
                        center=torch.tensor(sp.center_world, dtype=dtype, device=device),
                        rot=torch.tensor(sp.rot_world, dtype=dtype, device=device),
                        extents=torch.tensor(sp.extents, dtype=dtype, device=device),
                        mu=float(sp.mu_slide),
                        mesh_pts=m_pts_t,
                        mesh_nrm=m_nrm_t,
                    )
                )

        return cls(
            obj_parts=obj_parts,
            env_boxes=env_boxes,
            clutter_parts=clutter_parts,
            table_z=table_z,
            device=device,
            dtype=dtype,
        )

    def object_sdf(self, pts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """pts: (B, N, 3) -> (sdf [B,N], normal_out [B,N,3], mu [B,N])."""
        B, N, _ = pts.shape
        if len(self.obj_parts) == 1:
            p = self.obj_parts[0]
            sdf, nrm = _eval_part_sdf(p, pts)
            mu = torch.full((B, N), p.mu, dtype=self.dtype, device=self.device)
            return sdf, nrm, mu

        sdfs = []
        nrms = []
        for p in self.obj_parts:
            s_p, n_p = _eval_part_sdf(p, pts)
            sdfs.append(s_p)
            nrms.append(n_p)
        sdf_stack = torch.stack(sdfs, dim=-1)      # (B, N, P)
        nrm_stack = torch.stack(nrms, dim=-2)      # (B, N, P, 3)

        best_idx = torch.argmin(sdf_stack, dim=-1)  # (B, N)
        best_sdf = torch.gather(sdf_stack, -1, best_idx.unsqueeze(-1)).squeeze(-1)
        idx_exp = best_idx.unsqueeze(-1).unsqueeze(-1).expand(B, N, 1, 3)
        best_nrm = torch.gather(nrm_stack, -2, idx_exp).squeeze(-2)
        mu_vec = self.obj_mu_vec if self.obj_mu_vec is not None else torch.tensor(
            [p.mu for p in self.obj_parts], dtype=self.dtype, device=self.device
        )
        best_mu = mu_vec[best_idx]
        return best_sdf, best_nrm, best_mu

    def env_sdf(self, pts: torch.Tensor) -> torch.Tensor:
        """Signed clearance to workbench tabletop, acrylic bin, robot stand, and movable clutter."""
        x = pts[..., 0]
        y = pts[..., 1]
        z = pts[..., 2]
        in_bin = (x >= BIN_X_RANGE[0]) & (x <= BIN_X_RANGE[1]) & (y >= BIN_Y_RANGE[0]) & (y <= BIN_Y_RANGE[1])
        on_table = (
            (x >= WORKBENCH_X_MIN)
            & (x <= WORKBENCH_X_MAX)
            & (y >= WORKBENCH_Y_MIN)
            & (y <= WORKBENCH_Y_MAX)
        )
        support_z = torch.where(in_bin, float(BIN_FLOOR_Z), torch.where(on_table, self.table_z, -0.75))
        min_d = z - support_z

        if self.env_box_ctr is not None:
            diff = pts.unsqueeze(2) - self.env_box_ctr.view(1, 1, -1, 3)
            q_loc = torch.einsum("bnei,eij->bnej", diff, self.env_box_rot)
            d = torch.abs(q_loc) - self.env_box_half.view(1, 1, -1, 3)
            out = torch.clamp(d, min=0.0)
            out_sq = torch.sum(out * out, dim=-1)
            out_norm = torch.sqrt(out_sq + 1e-12) * (out_sq > 1e-12).to(pts.dtype)
            in_dist = torch.clamp(torch.max(d, dim=-1).values, max=0.0)
            box_d = torch.min(out_norm + in_dist, dim=-1).values
            min_d = torch.minimum(min_d, box_d)

        for cp in self.clutter_parts:
            c_sdf, _ = _eval_part_sdf(cp, pts)
            min_d = torch.minimum(min_d, c_sdf)
        return min_d

    def full_scene_sdf(self, pts: torch.Tensor) -> torch.Tensor:
        """Signed clearance to ALL physical bodies (target + clutter + tabletop + bin + stand)."""
        obj_d, _, _ = self.object_sdf(pts)
        return torch.minimum(obj_d, self.env_sdf(pts))

    def _ensure_np_cache(self):
        if self._np_cache is not None:
            return self._np_cache

        def _convert_parts(parts: List[_GPUGeomPart]):
            out = []
            for p in parts:
                has_mesh = p.mesh_pts is not None and p.mesh_nrm is not None and p.mesh_pts.shape[0] > 0
                m_pts = p.mesh_pts.detach().cpu().numpy().astype(np.float32) if has_mesh else None
                m_nrm = p.mesh_nrm.detach().cpu().numpy().astype(np.float32) if has_mesh else None
                bmin = (
                    (p.mesh_bmin.detach().cpu().numpy().astype(np.float32) if p.mesh_bmin is not None else np.min(m_pts, axis=0))
                    if m_pts is not None
                    else None
                )
                bmax = (
                    (p.mesh_bmax.detach().cpu().numpy().astype(np.float32) if p.mesh_bmax is not None else np.max(m_pts, axis=0))
                    if m_pts is not None
                    else None
                )
                out.append((
                    int(p.geom_type),
                    p.center.detach().cpu().numpy().astype(np.float32),
                    p.rot.detach().cpu().numpy().astype(np.float32),
                    p.extents.detach().cpu().numpy().astype(np.float32),
                    m_pts,
                    m_nrm,
                    bmin,
                    bmax,
                ))
            return out

        obj_np = _convert_parts(self.obj_parts)
        clut_np = _convert_parts(self.clutter_parts)
        if self.env_box_ctr is not None and self.env_box_rot is not None and self.env_box_half is not None:
            box_ctr = self.env_box_ctr.detach().cpu().numpy().astype(np.float32)
            box_rot = self.env_box_rot.detach().cpu().numpy().astype(np.float32)
            box_half = self.env_box_half.detach().cpu().numpy().astype(np.float32)
        else:
            box_ctr = None
            box_rot = None
            box_half = None
        self._np_cache = (obj_np, clut_np, box_ctr, box_rot, box_half)
        return self._np_cache

    def object_sdf_np(self, pts_np: np.ndarray) -> np.ndarray:
        """Pure-NumPy signed distance to target object parts for `(N, 3)` query points."""
        q = np.asarray(pts_np, dtype=np.float32)
        if q.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        obj_np, _, _, _, _ = self._ensure_np_cache()
        if not obj_np:
            return np.full((q.shape[0],), 10.0, dtype=np.float32)
        min_d = _eval_part_sdf_only_np(obj_np[0], q)
        for p_np in obj_np[1:]:
            min_d = np.minimum(min_d, _eval_part_sdf_only_np(p_np, q))
        return min_d

    def clutter_sdf_np(self, pts_np: np.ndarray) -> np.ndarray:
        """Pure-NumPy signed distance to active movable clutter parts for `(N, 3)` query points."""
        q = np.asarray(pts_np, dtype=np.float32)
        if q.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        _, clut_np, _, _, _ = self._ensure_np_cache()
        if not clut_np:
            return np.full((q.shape[0],), 10.0, dtype=np.float32)
        min_d = _eval_part_sdf_only_np(clut_np[0], q)
        for p_np in clut_np[1:]:
            min_d = np.minimum(min_d, _eval_part_sdf_only_np(p_np, q))
        return min_d

    def env_sdf_np(self, pts_np: np.ndarray) -> np.ndarray:
        """Pure-NumPy signed clearance to workbench tabletop, bin, robot stand, and movable clutter."""
        q = np.asarray(pts_np, dtype=np.float32)
        if q.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        _, clut_np, box_ctr, box_rot, box_half = self._ensure_np_cache()
        x = q[:, 0]
        y = q[:, 1]
        z = q[:, 2]
        in_bin = (x >= BIN_X_RANGE[0]) & (x <= BIN_X_RANGE[1]) & (y >= BIN_Y_RANGE[0]) & (y <= BIN_Y_RANGE[1])
        on_table = (
            (x >= WORKBENCH_X_MIN)
            & (x <= WORKBENCH_X_MAX)
            & (y >= WORKBENCH_Y_MIN)
            & (y <= WORKBENCH_Y_MAX)
        )
        support_z = np.where(in_bin, np.float32(BIN_FLOOR_Z), np.where(on_table, np.float32(self.table_z), np.float32(-0.75)))
        min_d = (z - support_z).astype(np.float32)
        if box_ctr is not None and box_rot is not None and box_half is not None:
            diff = q[:, None, :] - box_ctr[None, :, :]
            q_loc = np.einsum("nei,eij->nej", diff, box_rot)
            d = np.abs(q_loc) - box_half[None, :, :]
            out = np.maximum(d, np.float32(0.0))
            out_sq = np.sum(out * out, axis=-1)
            out_norm = np.sqrt(out_sq + np.float32(1e-12)) * (out_sq > np.float32(1e-12)).astype(np.float32)
            in_dist = np.minimum(np.max(d, axis=-1), np.float32(0.0))
            box_d = np.min(out_norm + in_dist, axis=-1)
            min_d = np.minimum(min_d, box_d)
        if clut_np:
            min_d = np.minimum(min_d, self.clutter_sdf_np(q))
        return min_d.astype(np.float32)

    def full_scene_sdf_np(self, pts_np: np.ndarray) -> np.ndarray:
        """Pure-NumPy signed clearance to ALL physical bodies (target + clutter + tabletop + bin + stand)."""
        return np.minimum(self.object_sdf_np(pts_np), self.env_sdf_np(pts_np))
