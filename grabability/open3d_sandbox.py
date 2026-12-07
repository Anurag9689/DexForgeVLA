"""
Interactive Open3D Skeleton-Hand & Vector-Field Grabability Sandbox.

Features:
  - Lab tabletop at `z = 0.0125 m` with translucent/solid target object mesh
  - Exact articulated Shadow Hand skeleton (color-coded joint spheres + bone cylinders
    + 25 inner-hand outward closing field vectors)
  - Dynamic object outward vector field arrows (Cyan when open -> shrink & turn Green
    where neutralized head-on by the hand)
  - Live inward pinch force arrows + Net Unbalanced Force arrow at object CoM + green GRABBED halo
  - Interactive Open3D GUI (`o3d.visualization.gui`) to compare 3 vector fields,
    3 closing solvers, finger presets, Virtual Lift + Shake animation, and 1-click MuJoCo verify
  - Headless `--self-test` benchmark & PNG snapshot export (`--gui-smoke-test` for GUI test)
"""

import argparse
import logging
import math
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
import torch

from diagnostics.verbose_logger import init_logging, log_anomaly, log_event, log_exception

from grabability.energy_and_closure import (
    GrababilityMetrics,
    GrababilityWeights,
    evaluate_grabability_metrics,
    verify_grasp_in_mujoco,
)
from grabability.solvers import (
    SolveFrame,
    SolveResult,
    ensure_frame_metrics,
    solve_field_gradient,
    solve_multi_seed_rank,
    solve_virtual_force,
    step_once_incremental,
)
from grabability.vector_fields import (
    FIELD_TYPES,
    FINGER_PRESETS,
    OBJECT_ORIENTATIONS,
    SUPPORTED_OBJECTS,
    TABLE_Z,
    GrabableObject,
    ShadowSkeletonHand,
    build_field_sample_points,
    build_grabable_object,
    eval_object_vector_field,
)

# Per-digit joint & bone palette: Palm(silver), TH(gold), FF(blue), MF(purple), RF(teal), LF(coral)
DIGIT_COLORS: Dict[int, np.ndarray] = {
    -1: np.array([0.82, 0.84, 0.88], dtype=np.float64),
    0: np.array([0.96, 0.72, 0.16], dtype=np.float64),
    1: np.array([0.22, 0.56, 0.96], dtype=np.float64),
    2: np.array([0.66, 0.36, 0.92], dtype=np.float64),
    3: np.array([0.14, 0.78, 0.72], dtype=np.float64),
    4: np.array([0.95, 0.38, 0.52], dtype=np.float64),
}


def _rotation_from_z(dirs: np.ndarray) -> np.ndarray:
    """Builds `(N, 3, 3)` right-handed rotation matrices whose +Z column aligns with `dirs`."""
    N = len(dirs)
    norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
    z = dirs / np.maximum(norms, 1e-9)
    ref = np.where(np.abs(z[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    x = np.cross(ref, z)
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)  # (N, 3, 3)


class _BatchGeometryTemplates:
    """Precomputed unit primitive templates for <1 ms batched Open3D TriangleMesh assembly."""

    def __init__(self) -> None:
        sph = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=10)
        self.sph_v = np.asarray(sph.vertices, dtype=np.float64)
        self.sph_t = np.asarray(sph.triangles, dtype=np.int32)

        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=1.0, height=1.0, resolution=10, split=1)
        cyl.translate([0.0, 0.0, 0.5])  # z in [0, 1]
        self.cyl_v = np.asarray(cyl.vertices, dtype=np.float64)
        self.cyl_t = np.asarray(cyl.triangles, dtype=np.int32)

        shaft = o3d.geometry.TriangleMesh.create_cylinder(radius=0.075, height=0.72, resolution=10, split=1)
        shaft.translate([0.0, 0.0, 0.36])
        cone = o3d.geometry.TriangleMesh.create_cone(radius=0.175, height=0.28, resolution=10, split=1)
        cone.translate([0.0, 0.0, 0.72])
        arr = shaft + cone  # origin 0 -> tip +Z=1
        self.arr_v = np.asarray(arr.vertices, dtype=np.float64)
        self.arr_t = np.asarray(arr.triangles, dtype=np.int32)

        tor = o3d.geometry.TriangleMesh.create_torus(torus_radius=1.0, tube_radius=0.08, radial_resolution=28, tubular_resolution=10)
        self.tor_v = np.asarray(tor.vertices, dtype=np.float64)
        self.tor_t = np.asarray(tor.triangles, dtype=np.int32)

    @staticmethod
    def _assemble_mesh(verts: np.ndarray, tris: np.ndarray, colors: np.ndarray) -> o3d.geometry.TriangleMesh:
        m = o3d.geometry.TriangleMesh()
        m.vertices = o3d.utility.Vector3dVector(verts.reshape(-1, 3))
        m.triangles = o3d.utility.Vector3iVector(tris.reshape(-1, 3))
        m.vertex_colors = o3d.utility.Vector3dVector(colors.reshape(-1, 3))
        m.compute_vertex_normals()
        return m

    def build_spheres(self, centers: np.ndarray, radii: np.ndarray, rgb: np.ndarray) -> o3d.geometry.TriangleMesh:
        if len(centers) == 0:
            return o3d.geometry.TriangleMesh()
        N, V = len(centers), len(self.sph_v)
        verts = self.sph_v[None, :, :] * radii[:, None, None] + centers[:, None, :]
        offs = (np.arange(N, dtype=np.int32) * V)[:, None, None]
        tris = self.sph_t[None, :, :] + offs
        cols = np.broadcast_to(rgb[:, None, :], (N, V, 3))
        return self._assemble_mesh(verts, tris, cols)

    def build_segments(
        self, starts: np.ndarray, ends: np.ndarray, radii: np.ndarray, rgb: np.ndarray
    ) -> o3d.geometry.TriangleMesh:
        if len(starts) == 0:
            return o3d.geometry.TriangleMesh()
        diff = ends - starts
        lengths = np.linalg.norm(diff, axis=-1)
        valid = lengths > 1e-6
        if not np.any(valid):
            return o3d.geometry.TriangleMesh()
        starts, diff, lengths, radii, rgb = (
            starts[valid], diff[valid], lengths[valid], radii[valid], rgb[valid]
        )
        N, V = len(starts), len(self.cyl_v)
        R = _rotation_from_z(diff)
        scaled = self.cyl_v[None, :, :] * np.stack([radii, radii, lengths], axis=-1)[:, None, :]
        verts = np.einsum("nij,nvj->nvi", R, scaled) + starts[:, None, :]
        offs = (np.arange(N, dtype=np.int32) * V)[:, None, None]
        tris = self.cyl_t[None, :, :] + offs
        cols = np.broadcast_to(rgb[:, None, :], (N, V, 3))
        return self._assemble_mesh(verts, tris, cols)

    def build_arrows(
        self,
        origins: np.ndarray,
        vecs: np.ndarray,
        rgb: np.ndarray,
        length_scale: float = 1.0,
        radius_mult: float = 1.0,
        min_len: float = 0.001,
    ) -> o3d.geometry.TriangleMesh:
        if len(origins) == 0:
            return o3d.geometry.TriangleMesh()
        scaled_v = vecs * float(length_scale)
        lens = np.linalg.norm(scaled_v, axis=-1)
        keep = lens >= float(min_len)
        if not np.any(keep):
            return o3d.geometry.TriangleMesh()
        origins, scaled_v, lens, rgb = origins[keep], scaled_v[keep], lens[keep], rgb[keep]
        N, V = len(origins), len(self.arr_v)
        R = _rotation_from_z(scaled_v)
        rad_len = np.clip(lens * float(radius_mult), 0.008, 0.050)
        scale = np.stack([rad_len, rad_len, lens], axis=-1)[:, None, :]
        verts = np.einsum("nij,nvj->nvi", R, self.arr_v[None, :, :] * scale) + origins[:, None, :]
        offs = (np.arange(N, dtype=np.int32) * V)[:, None, None]
        tris = self.arr_t[None, :, :] + offs
        cols = np.broadcast_to(rgb[:, None, :], (N, V, 3))
        return self._assemble_mesh(verts, tris, cols)

    def build_halo(
        self,
        center: np.ndarray,
        radius: float,
        rgb: np.ndarray,
        axis: Optional[np.ndarray] = None,
    ) -> o3d.geometry.TriangleMesh:
        v = self.tor_v * float(radius)
        if axis is not None and float(np.linalg.norm(axis)) > 1e-6:
            R = _rotation_from_z(np.asarray(axis, dtype=np.float64).reshape(1, 3))[0]
            v = v @ R.T
        verts = v + center[None, :]
        cols = np.broadcast_to(rgb[None, :], (len(self.tor_v), 3))
        return self._assemble_mesh(verts, self.tor_t, cols)


def build_table_grid(center_xy: Tuple[float, float], z: float = TABLE_Z) -> Tuple[o3d.geometry.TriangleMesh, o3d.geometry.LineSet]:
    """Creates a stationary 1.0 m workbench slab mesh + crisp 5 cm laboratory grid lines."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    slab = o3d.geometry.TriangleMesh.create_box(1.00, 1.00, 0.008)
    slab.translate([cx - 0.50, cy - 0.50, z - 0.0085])
    slab.paint_uniform_color([0.16, 0.18, 0.21])
    slab.compute_vertex_normals()

    pts: List[List[float]] = []
    lines: List[List[int]] = []
    vals = np.linspace(-0.50, 0.50, 21)
    idx = 0
    for v in vals:
        pts.append([cx - 0.50, cy + float(v), z + 0.0002])
        pts.append([cx + 0.50, cy + float(v), z + 0.0002])
        lines.append([idx, idx + 1])
        idx += 2
        pts.append([cx + float(v), cy - 0.50, z + 0.0002])
        pts.append([cx + float(v), cy + 0.50, z + 0.0002])
        lines.append([idx, idx + 1])
        idx += 2
    grid = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64)),
        lines=o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32)),
    )
    grid.colors = o3d.utility.Vector3dVector(np.full((len(lines), 3), [0.34, 0.39, 0.46], dtype=np.float64))
    return slab, grid


class ZUpTurntableCamera:
    """Horizon-locked Z-up turntable orbit/pan/zoom camera that keeps the floor level."""

    def __init__(self, min_z: float = TABLE_Z - 0.01) -> None:
        self.min_z = float(min_z)
        self.target = np.array([0.24, 0.0, 0.04], dtype=np.float32)
        self.azimuth: float = -0.72
        self.elevation: float = 0.58
        self.distance: float = 0.28

    def reset(self, target_xyz: np.ndarray, distance: float = 0.28) -> None:
        self.target = np.asarray(target_xyz, dtype=np.float32).reshape(3).copy()
        self.azimuth = -0.72
        self.elevation = 0.58
        self.distance = float(np.clip(distance, 0.06, 1.40))

    def orbit(self, dx: float, dy: float) -> None:
        self.azimuth -= float(dx) * 0.0075
        self.elevation = float(np.clip(self.elevation + float(dy) * 0.0065, 0.05, 1.48))

    def pan(self, dx: float, dy: float) -> None:
        right, cam_up = self.screen_axes()
        scale = self.distance * 0.0018
        self.target = self.target + ((-float(dx) * right) + (float(dy) * cam_up)) * scale
        self.target[2] = max(self.min_z, float(self.target[2]))

    def zoom(self, wheel_dy: float) -> None:
        self.distance = float(np.clip(self.distance * (0.90 ** float(wheel_dy)), 0.06, 1.40))

    def screen_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        c_az, s_az = math.cos(self.azimuth), math.sin(self.azimuth)
        c_el, s_el = math.cos(self.elevation), math.sin(self.elevation)
        right = np.array([-s_az, c_az, 0.0], dtype=np.float32)
        cam_up = np.array([-s_el * c_az, -s_el * s_az, c_el], dtype=np.float32)
        return right, cam_up

    def eye(self) -> np.ndarray:
        c_el, s_el = math.cos(self.elevation), math.sin(self.elevation)
        c_az, s_az = math.cos(self.azimuth), math.sin(self.azimuth)
        offset = self.distance * np.array([c_el * c_az, c_el * s_az, s_el], dtype=np.float32)
        return (self.target + offset).astype(np.float32)


def build_scene_meshes(
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    palm_pos: np.ndarray,
    palm_rot: np.ndarray,
    q_hand: np.ndarray,
    metrics: GrababilityMetrics,
    field_type: str,
    decay_lambda: float,
    preset_name: str,
    surf_q: torch.Tensor,
    shell_q: torch.Tensor,
    tpl: _BatchGeometryTemplates,
    lift_offset_z: float = 0.0,
    drop_offset_z: float = 0.0,
) -> Dict[str, o3d.geometry.Geometry]:
    """Builds all visualization meshes (object, skeleton hand, fields, forces) for one pose."""
    geoms: Dict[str, o3d.geometry.Geometry] = {}

    # 1. Target object mesh (optionally shifted by virtual lift or drop animation offset)
    obj_shift = np.array([0.0, 0.0, float(lift_offset_z + drop_offset_z)], dtype=np.float64)
    obj_m = o3d.geometry.TriangleMesh()
    obj_m.vertices = o3d.utility.Vector3dVector(obj.mesh_verts + obj_shift[None, :])
    obj_m.triangles = o3d.utility.Vector3iVector(obj.mesh_tris)
    obj_m.paint_uniform_color(obj.mesh_color)
    obj_m.compute_vertex_normals()
    geoms["object"] = obj_m

    hand_shift = np.array([0.0, 0.0, float(lift_offset_z)], dtype=np.float64)

    with torch.no_grad():
        p_t = torch.tensor(palm_pos, dtype=skel_hand.dtype, device=skel_hand.device).view(1, 3)
        R_t = torch.tensor(palm_rot, dtype=skel_hand.dtype, device=skel_hand.device).view(1, 3, 3)
        q_t = torch.tensor(q_hand, dtype=skel_hand.dtype, device=skel_hand.device).view(1, 18)
        st = skel_hand.forward_skeleton(p_t, R_t, q_t)
        jpos = st.joint_pos[0].detach().cpu().numpy().astype(np.float64) + hand_shift[None, :]
        apos = st.anchor_pos[0].detach().cpu().numpy().astype(np.float64) + hand_shift[None, :]
        anrm = st.anchor_nrm[0].detach().cpu().numpy().astype(np.float64)
        hsph = st.hand_spheres[0].detach().cpu().numpy().astype(np.float64)
        hsph[:, :3] += hand_shift[None, :]

        v_surf, _, _ = eval_object_vector_field(surf_q, obj, field_type=field_type, decay_lambda=decay_lambda)
        surf_pts_np = surf_q[0].detach().cpu().numpy().astype(np.float64) + obj_shift[None, :]
        v_surf_np = v_surf[0].detach().cpu().numpy().astype(np.float64)

        v_shell, _, _ = eval_object_vector_field(shell_q, obj, field_type=field_type, decay_lambda=decay_lambda)
        sh_pts_np = shell_q[0].detach().cpu().numpy().astype(np.float64) + obj_shift[None, :]
        v_sh_np = v_shell[0].detach().cpu().numpy().astype(np.float64)

    # 2. Skeleton Hand: joint spheres + bone cylinders
    n_j = len(jpos)
    j_rad = np.full(n_j, 0.0050, dtype=np.float64)
    j_rad[0] = 0.0110  # larger palm root sphere
    j_cols = np.array([DIGIT_COLORS[d] for d in skel_hand.joint_digit_ids], dtype=np.float64)
    sph_mesh = tpl.build_spheres(jpos, j_rad, j_cols)

    starts = np.array([jpos[p] for (p, _, _) in skel_hand.bone_edges], dtype=np.float64)
    ends = np.array([jpos[c] for (_, c, _) in skel_hand.bone_edges], dtype=np.float64)
    b_cols = np.array([DIGIT_COLORS[d] * 0.85 for (_, _, d) in skel_hand.bone_edges], dtype=np.float64)
    b_rads = np.full(len(starts), 0.0032, dtype=np.float64)
    bone_mesh = tpl.build_segments(starts, ends, b_rads, b_cols)
    geoms["skeleton"] = sph_mesh + bone_mesh

    # 3. Collision sphere envelope (optional wireframe-like translucent/toggle layer)
    col_cols = np.full((len(hsph), 3), [0.85, 0.85, 0.90], dtype=np.float64)
    geoms["collision_spheres"] = tpl.build_spheres(hsph[:, :3], hsph[:, 3], col_cols)

    # 4. Inner-hand outward closing field arrows (25): Orange -> Green when canceling -> Red if inside object
    pad_w = FINGER_PRESETS[preset_name].pad_weights
    act_mask = np.array([w > 0.02 for w in pad_w], dtype=bool)
    cancel_vals = metrics.per_pad_cancel
    pen_vals = metrics.per_pad_pen_mm
    hand_arr_cols = np.zeros((25, 3), dtype=np.float64)
    hand_arr_lens = np.full(25, 0.020, dtype=np.float64)
    for i in range(25):
        c = float(cancel_vals[i])
        if pen_vals[i] > 3.5:
            hand_arr_cols[i] = np.array([0.96, 0.20, 0.20])
        else:
            # Blend Amber/Orange [0.98, 0.58, 0.12] -> Lime Green [0.16, 0.95, 0.36]
            hand_arr_cols[i] = (1.0 - c) * np.array([0.98, 0.58, 0.12]) + c * np.array([0.16, 0.95, 0.36])
        if not act_mask[i]:
            hand_arr_cols[i] = np.array([0.45, 0.45, 0.50])
            hand_arr_lens[i] = 0.011
        else:
            hand_arr_lens[i] = 0.014 + 0.010 * (1.0 - 0.55 * c)
    geoms["hand_arrows"] = tpl.build_arrows(
        apos,
        anrm * hand_arr_lens[:, None],
        hand_arr_cols,
        length_scale=1.0,
        radius_mult=1.1,
        min_len=0.005,
    )

    # 5. Object surface field arrows: Cyan -> shrink & turn Emerald Green where canceled
    obj_pts_all = obj.surface_pts.detach().cpu().numpy().astype(np.float64)
    # Match subsampled surface points to nearest object point cancellation values via fast squared distance
    d2 = np.sum((surf_pts_np[:, None, :] - obj_shift[None, None, :] - obj_pts_all[None, :, :]) ** 2, axis=-1)
    nn = np.argmin(d2, axis=1)
    c_surf = metrics.per_obj_pt_cancel[nn]  # [0, 1]
    obj_cols = (1.0 - c_surf[:, None]) * np.array([[0.10, 0.88, 0.98]]) + c_surf[:, None] * np.array([[0.22, 0.96, 0.35]])
    shrink = 1.0 - 0.62 * c_surf[:, None]
    geoms["obj_arrows"] = tpl.build_arrows(
        surf_pts_np,
        v_surf_np * shrink,
        obj_cols,
        length_scale=0.024,
        radius_mult=1.0,
        min_len=0.003,
    )

    sh_cols = np.full((len(sh_pts_np), 3), [0.35, 0.65, 0.95], dtype=np.float64)
    geoms["shell_arrows"] = tpl.build_arrows(
        sh_pts_np,
        v_sh_np,
        sh_cols,
        length_scale=0.020,
        radius_mult=0.95,
        min_len=0.003,
    )

    # 6. Pinch forces + Net unbalanced force arrow at object CoM + Green GRABBED Halo
    com_now = obj.com_world.detach().cpu().numpy().astype(np.float64) + obj_shift
    pinch_idx = np.where(metrics.per_pad_engage >= 0.18)[0]
    p_mesh = o3d.geometry.TriangleMesh()
    if len(pinch_idx) > 0:
        p_orig = apos[pinch_idx] - 0.022 * anrm[pinch_idx]
        p_vec = 0.022 * anrm[pinch_idx] * metrics.per_pad_engage[pinch_idx][:, None]
        p_rgb = np.full((len(pinch_idx), 3), [0.95, 0.25, 0.85], dtype=np.float64)
        p_mesh += tpl.build_arrows(p_orig, p_vec, p_rgb, length_scale=1.35, radius_mult=1.4, min_len=0.004)

    f_net = metrics.net_force_vec.astype(np.float64)
    f_net_norm = float(np.linalg.norm(f_net))
    if f_net_norm > 0.08:
        net_rgb = np.array([[0.18, 0.94, 0.40]] if metrics.is_grabbed else [[0.98, 0.18, 0.18]], dtype=np.float64)
        p_mesh += tpl.build_arrows(
            com_now[None, :],
            (f_net / f_net_norm)[None, :] * min(0.060, 0.022 + 0.025 * f_net_norm),
            net_rgb,
            length_scale=1.0,
            radius_mult=1.45,
            min_len=0.004,
        )
    if metrics.is_grabbed:
        halo_rgb = np.array([0.10, 0.98, 0.68], dtype=np.float64) if metrics.is_closed_loop else np.array([0.15, 0.95, 0.42], dtype=np.float64)
        p_mesh += tpl.build_halo(com_now, max(0.018, obj.char_radius * 0.9), halo_rgb, axis=metrics.wrap_axis)
    else:
        p_mesh += tpl.build_halo(
            com_now, max(0.014, obj.char_radius * 0.7), np.array([0.96, 0.22, 0.22], dtype=np.float64), axis=metrics.wrap_axis
        )
    geoms["closure"] = p_mesh

    return geoms


def _configure_scene_lighting(scene_obj: object) -> None:
    """Applies bright studio lighting and sun direction to an Open3DScene."""
    from open3d.visualization import rendering

    scene_obj.set_background([0.09, 0.11, 0.14, 1.0])
    try:
        scene_obj.set_lighting(
            rendering.Open3DScene.LightingProfile.SOFT_SHADOWS,
            np.array([0.45, 0.35, -0.82], dtype=np.float32),
        )
    except Exception:
        pass
    try:
        scene_obj.scene.enable_sun_light(True)
        scene_obj.scene.set_sun_light([0.45, 0.35, -0.82], [1.0, 0.98, 0.95], 85000.0)
        scene_obj.scene.enable_indirect_light(True)
        scene_obj.scene.set_indirect_light_intensity(35000.0)
    except Exception:
        pass


class Open3DGrababilityApp:
    """Modern interactive Open3D GUI application for vector-field grasping experiments."""

    def __init__(self, gui_smoke_test: bool = False) -> None:
        from open3d.visualization import gui, rendering

        self._gui = gui
        self._rendering = rendering
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tpl = _BatchGeometryTemplates()

        self.object_name = "pen"
        self.orientation = "default"
        self.field_type = "table_pinch"
        self.solver_name = "multi_seed_rank"
        self.preset_name = "pinch_2_th_ff"
        self.decay_lambda = 0.025
        self.mesh_opacity = 0.72
        self.oppose_weight = 5.0
        self.spiral_loop_weight = 2.8

        self.show_skeleton = True
        self.show_hand_arrows = True
        self.show_obj_arrows = True
        self.show_shell_arrows = False
        self.show_closure = True
        self.show_collision = False
        self.show_grid = True

        self.obj: GrabableObject = build_grabable_object(
            self.object_name, device=self.device, orientation=self.orientation
        )
        self.skel_hand: ShadowSkeletonHand = ShadowSkeletonHand(self.obj.model, device=self.device)
        self.surf_q, self.shell_q = build_field_sample_points(self.obj)

        self.candidates: List[SolveResult] = []
        self.cand_idx: int = 0
        self.frame_idx: int = 0
        self.playing: bool = False
        self._solving: bool = False
        self._updating_frame_slider: bool = False
        self.lift_anim_t: float = 0.0
        self.lift_anim_active: bool = False
        self.mujoco_status_msg: str = "MuJoCo Check: Not run yet"

        self.cur_palm_pos, self.cur_palm_rot, self.cur_q_hand = self._default_open_pose()
        self.cur_metrics = self._eval_current(run_lift_test=True)

        gui.Application.instance.initialize()
        self.win = gui.Application.instance.create_window("DexGraspVLA Vector-Field Grabability Lab (Open3D)", 1480, 900)
        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.win.renderer)
        _configure_scene_lighting(self.scene_widget.scene)
        self.cam = ZUpTurntableCamera(min_z=TABLE_Z - 0.01)
        self._drag_mode: Optional[str] = None
        self._drag_last_xy: Tuple[int, int] = (0, 0)
        self.scene_widget.set_on_mouse(self._on_scene_mouse)
        self.scene_widget.set_on_key(self._on_scene_key)
        self.win.add_child(self.scene_widget)

        self._build_panel()
        self.win.set_on_layout(self._on_layout)
        self._running = True
        self.win.set_on_close(self._on_close)

        self._refresh_table()
        self._reset_camera()
        self._redraw_geometry()
        self._update_metrics_labels()
        self._sync_frame_slider()

        self._anim_thread = threading.Thread(target=self._animation_loop, daemon=True)
        self._anim_thread.start()

        if gui_smoke_test:
            threading.Thread(target=self._smoke_test_routine, daemon=True).start()

    def _smoke_test_routine(self) -> None:
        time.sleep(0.35)
        self._gui.Application.instance.post_to_main_thread(self.win, self._on_solve)
        # Wait up to 8s for background solve thread to complete cleanly
        t_wait = 0.0
        while self._solving and t_wait < 8.0:
            time.sleep(0.05)
            t_wait += 0.05
        time.sleep(0.15)
        self._gui.Application.instance.post_to_main_thread(self.win, self._on_prev_step)
        time.sleep(0.15)
        self._gui.Application.instance.post_to_main_thread(self.win, self._on_next_step)
        time.sleep(0.15)
        self._gui.Application.instance.post_to_main_thread(self.win, self.win.close)

    def _default_open_pose(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p, R, q = self.skel_hand.build_initial_seed_poses(self.obj, preset_name=self.preset_name, n_seeds=1)
        return (
            p[0].detach().cpu().numpy().astype(np.float64),
            R[0].detach().cpu().numpy().astype(np.float64),
            q[0].detach().cpu().numpy().astype(np.float64),
        )

    def _eval_current(self, run_lift_test: bool = True) -> GrababilityMetrics:
        with torch.no_grad():
            p_t = torch.tensor(self.cur_palm_pos, dtype=self.skel_hand.dtype, device=self.device).view(1, 3)
            R_t = torch.tensor(self.cur_palm_rot, dtype=self.skel_hand.dtype, device=self.device).view(1, 3, 3)
            q_t = torch.tensor(self.cur_q_hand, dtype=self.skel_hand.dtype, device=self.device).view(1, 18)
            st = self.skel_hand.forward_skeleton(p_t, R_t, q_t)
        return evaluate_grabability_metrics(
            st, self.obj, self.skel_hand, field_type=self.field_type, decay_lambda=self.decay_lambda,
            preset_name=self.preset_name, batch_idx=0, run_lift_test=run_lift_test,
        )

    def _build_panel(self) -> None:
        gui = self._gui
        em = self.win.theme.font_size
        self.panel = gui.ScrollableVert(0.4 * em, gui.Margins(0.6 * em, 0.6 * em, 0.6 * em, 0.6 * em))

        def _hdr(txt: str) -> gui.Label:
            lbl = gui.Label(txt)
            lbl.text_color = gui.Color(0.45, 0.85, 0.98)
            return lbl

        self.panel.add_child(_hdr("1. SCENE & VECTOR FIELD"))
        self.cb_obj = gui.Combobox()
        for name in SUPPORTED_OBJECTS:
            self.cb_obj.add_item(name)
        self.cb_obj.selected_text = self.object_name
        self.cb_obj.set_on_selection_changed(self._on_object_changed)
        self.panel.add_child(self._labeled("Object", self.cb_obj))

        self.cb_orient = gui.Combobox()
        for ori in OBJECT_ORIENTATIONS:
            self.cb_orient.add_item(ori)
        self.cb_orient.selected_text = self.orientation
        self.cb_orient.set_on_selection_changed(self._on_orient_changed)
        self.panel.add_child(self._labeled("Orientation", self.cb_orient))

        self.cb_field = gui.Combobox()
        for f in FIELD_TYPES:
            self.cb_field.add_item(f)
        self.cb_field.selected_text = self.field_type
        self.cb_field.set_on_selection_changed(self._on_field_changed)
        self.panel.add_child(self._labeled("Field Type", self.cb_field))

        self.sl_range = gui.Slider(gui.Slider.DOUBLE)
        self.sl_range.set_limits(0.010, 0.050)
        self.sl_range.double_value = self.decay_lambda
        self.sl_range.set_on_value_changed(self._on_range_changed)
        self.panel.add_child(self._labeled("Field Range (m)", self.sl_range))

        self.sl_opacity = gui.Slider(gui.Slider.DOUBLE)
        self.sl_opacity.set_limits(0.15, 1.0)
        self.sl_opacity.double_value = self.mesh_opacity
        self.sl_opacity.set_on_value_changed(self._on_opacity_changed)
        self.panel.add_child(self._labeled("Object Opacity", self.sl_opacity))

        self.panel.add_child(_hdr("2. CLOSING ALGORITHM & HAND"))
        self.cb_solver = gui.Combobox()
        for s in ("multi_seed_rank", "field_gradient", "virtual_force"):
            self.cb_solver.add_item(s)
        self.cb_solver.selected_text = self.solver_name
        self.cb_solver.set_on_selection_changed(self._on_solver_changed)
        self.panel.add_child(self._labeled("Algorithm", self.cb_solver))

        self.cb_preset = gui.Combobox()
        for p in FINGER_PRESETS.keys():
            self.cb_preset.add_item(p)
        self.cb_preset.selected_text = self.preset_name
        self.cb_preset.set_on_selection_changed(self._on_preset_changed)
        self.panel.add_child(self._labeled("Fingers", self.cb_preset))

        self.sl_opp = gui.Slider(gui.Slider.DOUBLE)
        self.sl_opp.set_limits(0.5, 10.0)
        self.sl_opp.double_value = self.oppose_weight
        self.sl_opp.set_on_value_changed(self._on_oppose_changed)
        self.panel.add_child(self._labeled("Oppose Weight", self.sl_opp))

        self.sl_loop = gui.Slider(gui.Slider.DOUBLE)
        self.sl_loop.set_limits(0.0, 6.0)
        self.sl_loop.double_value = self.spiral_loop_weight
        self.sl_loop.set_on_value_changed(self._on_loop_changed)
        self.panel.add_child(self._labeled("Loop Wrap Wt", self.sl_loop))

        row1 = gui.Horiz(0.4 * em)
        btn_solve = gui.Button("Solve")
        btn_solve.set_on_clicked(self._on_solve)
        btn_play = gui.Button("Play / Pause")
        btn_play.set_on_clicked(self._on_play_pause)
        btn_reset = gui.Button("Reset Hand")
        btn_reset.set_on_clicked(self._on_reset)
        row1.add_child(btn_solve)
        row1.add_child(btn_play)
        row1.add_child(btn_reset)
        self.panel.add_child(row1)

        row2 = gui.Horiz(0.4 * em)
        btn_prev_step = gui.Button("< Prev Step")
        btn_prev_step.set_on_clicked(self._on_prev_step)
        btn_next_step = gui.Button("Next Step >")
        btn_next_step.set_on_clicked(self._on_next_step)
        row2.add_child(btn_prev_step)
        row2.add_child(btn_next_step)
        self.panel.add_child(row2)

        self.sl_frame = gui.Slider(gui.Slider.INT)
        self.sl_frame.set_limits(1, 2)
        self.sl_frame.int_value = 1
        self.sl_frame.set_on_value_changed(self._on_frame_slider)
        self.panel.add_child(self._labeled("Frame", self.sl_frame))

        row3 = gui.Horiz(0.4 * em)
        btn_prev = gui.Button("Prev Rank")
        btn_prev.set_on_clicked(self._on_prev_cand)
        btn_next = gui.Button("Next Rank")
        btn_next.set_on_clicked(self._on_next_cand)
        row3.add_child(btn_prev)
        row3.add_child(btn_next)
        self.panel.add_child(row3)

        row4 = gui.Horiz(0.4 * em)
        btn_vlift = gui.Button("Virtual Lift Test")
        btn_vlift.set_on_clicked(self._on_virtual_lift)
        btn_mj = gui.Button("MuJoCo Check")
        btn_mj.set_on_clicked(self._on_mujoco_check)
        row4.add_child(btn_vlift)
        row4.add_child(btn_mj)
        self.panel.add_child(row4)

        btn_cam = gui.Button("Reset Camera (R)")
        btn_cam.set_on_clicked(self._reset_camera)
        self.panel.add_child(btn_cam)
        lbl_hint = gui.Label("LMB Orbit | RMB Pan | Scroll Zoom | Arrows Step | Space Play")
        lbl_hint.text_color = gui.Color(0.68, 0.74, 0.82)
        self.panel.add_child(lbl_hint)

        self.panel.add_child(_hdr("3. VISUAL LAYERS"))
        for attr, title in (
            ("show_skeleton", "Skeleton Spheres & Bones"),
            ("show_hand_arrows", "Inner-Hand Field Arrows"),
            ("show_obj_arrows", "Object Surface Field Arrows"),
            ("show_shell_arrows", "Object 3D Outer Shell Field"),
            ("show_closure", "Pinch & Net Force at CoM"),
            ("show_collision", "Hand Collision Spheres"),
            ("show_grid", "Tabletop Lab Grid"),
        ):
            chk = gui.Checkbox(title)
            chk.checked = getattr(self, attr)
            chk.set_on_checked(lambda v, a=attr: self._on_toggle(a, v))
            self.panel.add_child(chk)

        self.panel.add_child(_hdr("4. LIVE GRABABILITY METRICS"))
        self.lbl_status = gui.Label("")
        self.lbl_details = gui.Label("")
        self.lbl_mujoco = gui.Label(self.mujoco_status_msg)
        self.panel.add_child(self.lbl_status)
        self.panel.add_child(self.lbl_details)
        self.panel.add_child(self.lbl_mujoco)
        self.win.add_child(self.panel)

    def _labeled(self, name: str, widget: object) -> object:
        h = self._gui.Horiz(4)
        lbl = self._gui.Label(name)
        h.add_child(lbl)
        h.add_child(widget)
        return h

    def _on_layout(self, ctx: object) -> None:
        r = self.win.content_rect
        pw = min(360, max(280, int(r.width * 0.25)))
        self.scene_widget.frame = self._gui.Rect(r.x, r.y, r.width - pw, r.height)
        self.panel.frame = self._gui.Rect(r.get_right() - pw, r.y, pw, r.height)

    def _on_close(self) -> bool:
        self._running = False
        return True

    def _refresh_table(self) -> None:
        sc = self.scene_widget.scene
        for gname in ("table_slab", "table_grid"):
            if sc.has_geometry(gname):
                sc.remove_geometry(gname)
        slab, grid = build_table_grid((0.24, 0.0), TABLE_Z)
        mat_s = self._rendering.MaterialRecord()
        mat_s.shader = "defaultLit"
        mat_g = self._rendering.MaterialRecord()
        mat_g.shader = "unlitLine"
        mat_g.line_width = 1.2
        if self.show_grid:
            sc.add_geometry("table_slab", slab, mat_s)
            sc.add_geometry("table_grid", grid, mat_g)

    def _reset_camera(self) -> None:
        com = self.obj.com_world.detach().cpu().numpy().astype(np.float32)
        target = np.array([com[0], com[1], max(TABLE_Z + 0.03, float(com[2]) + 0.02)], dtype=np.float32)
        dist = max(0.24, min(0.45, float(self.obj.char_radius) * 5.2 + 0.12))
        self.cam.reset(target, distance=dist)
        b = o3d.geometry.AxisAlignedBoundingBox(target - 0.50, target + 0.50)
        self.scene_widget.setup_camera(45.0, b, self.cam.target)
        self._apply_camera()

    def _apply_camera(self) -> None:
        eye = self.cam.eye()
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self.scene_widget.look_at(self.cam.target, eye, up)
        self.scene_widget.force_redraw()

    def _on_scene_mouse(self, event: object) -> object:
        gui = self._gui
        etype = event.type
        if etype == gui.MouseEvent.Type.BUTTON_DOWN:
            self._drag_last_xy = (int(event.x), int(event.y))
            is_shift = event.is_modifier_down(gui.KeyModifier.SHIFT) or event.is_modifier_down(gui.KeyModifier.CTRL)
            if event.is_button_down(gui.MouseButton.RIGHT) or event.is_button_down(gui.MouseButton.MIDDLE) or is_shift:
                self._drag_mode = "pan"
            elif event.is_button_down(gui.MouseButton.LEFT):
                self._drag_mode = "orbit"
            else:
                self._drag_mode = None
            return gui.Widget.EventCallbackResult.CONSUMED

        if etype == gui.MouseEvent.Type.DRAG:
            dx = int(event.x) - self._drag_last_xy[0]
            dy = int(event.y) - self._drag_last_xy[1]
            self._drag_last_xy = (int(event.x), int(event.y))
            if self._drag_mode == "orbit":
                self.cam.orbit(dx, dy)
                self._apply_camera()
            elif self._drag_mode == "pan":
                self.cam.pan(dx, dy)
                self._apply_camera()
            return gui.Widget.EventCallbackResult.CONSUMED

        if etype == gui.MouseEvent.Type.BUTTON_UP:
            self._drag_mode = None
            return gui.Widget.EventCallbackResult.CONSUMED

        if etype == gui.MouseEvent.Type.WHEEL:
            self.cam.zoom(float(event.wheel_dy))
            self._apply_camera()
            return gui.Widget.EventCallbackResult.CONSUMED

        return gui.Widget.EventCallbackResult.IGNORED

    def _on_scene_key(self, event: object) -> object:
        gui = self._gui
        if event.type != gui.KeyEvent.Type.DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        if event.key == gui.KeyName.R:
            self._reset_camera()
            return gui.Widget.EventCallbackResult.CONSUMED
        if event.key == gui.KeyName.LEFT:
            self._on_prev_step()
            return gui.Widget.EventCallbackResult.CONSUMED
        if event.key == gui.KeyName.RIGHT:
            self._on_next_step()
            return gui.Widget.EventCallbackResult.CONSUMED
        if event.key == gui.KeyName.SPACE:
            self._on_play_pause()
            return gui.Widget.EventCallbackResult.CONSUMED
        return gui.Widget.EventCallbackResult.IGNORED

    def _redraw_geometry(self) -> None:
        sc = self.scene_widget.scene
        lift_z, drop_z = 0.0, 0.0
        if self.lift_anim_active:
            lift_z = 0.09 * self.lift_anim_t
            if not self.cur_metrics.is_grabbed:
                # Visually illustrate slip-out drop back toward tabletop!
                drop_z = -max(0.0, lift_z - 0.015)

        meshes = build_scene_meshes(
            self.obj,
            self.skel_hand,
            self.cur_palm_pos,
            self.cur_palm_rot,
            self.cur_q_hand,
            self.cur_metrics,
            self.field_type,
            self.decay_lambda,
            self.preset_name,
            self.surf_q,
            self.shell_q,
            self.tpl,
            lift_offset_z=lift_z,
            drop_offset_z=drop_z,
        )

        layer_vis = {
            "object": True,
            "skeleton": self.show_skeleton,
            "hand_arrows": self.show_hand_arrows,
            "obj_arrows": self.show_obj_arrows,
            "shell_arrows": self.show_shell_arrows,
            "closure": self.show_closure,
            "collision_spheres": self.show_collision,
        }
        for name, geom in meshes.items():
            if sc.has_geometry(name):
                sc.remove_geometry(name)
            if not layer_vis.get(name, True):
                continue
            if len(np.asarray(geom.triangles)) == 0:
                continue
            mat = self._rendering.MaterialRecord()
            if name == "object" and self.mesh_opacity < 0.99:
                mat.shader = "defaultLitTransparency"
                mat.base_color = [1.0, 1.0, 1.0, float(self.mesh_opacity)]
            elif name == "collision_spheres":
                mat.shader = "defaultLitTransparency"
                mat.base_color = [0.85, 0.85, 0.92, 0.25]
            else:
                mat.shader = "defaultLit"
            sc.add_geometry(name, geom, mat)

    def _update_metrics_labels(self) -> None:
        m = self.cur_metrics
        cand_info = f"Cand #{self.cand_idx + 1}/{len(self.candidates)}" if self.candidates else "Open Hand"
        frame_info = f"F{self.frame_idx + 1}/{len(self.candidates[self.cand_idx].frames)}" if self.candidates else "F1"
        if m.is_grabbed:
            loop_tag = " (CLOSED LOOP)" if m.is_closed_loop else ""
            self.lbl_status.text = f"GRABBED{loop_tag} [{m.grab_score_pct:.0f}%] | {cand_info} {frame_info}"
            self.lbl_status.text_color = self._gui.Color(0.25, 0.96, 0.45)
        else:
            self.lbl_status.text = f"NOT GRABBED [{m.grab_score_pct:.0f}%] | {cand_info} {frame_info}"
            self.lbl_status.text_color = self._gui.Color(0.98, 0.38, 0.35)

        dig_str = "+".join(m.active_digits) if m.active_digits else "None"
        wrap_tag = "Closed Loop" if m.is_closed_loop else "Open/Partial"
        self.lbl_details.text = (
            f"Field Canceled : {m.field_canceled_pct:.0f}%\n"
            f"Opposition Ang : {m.opposition_angle_deg:.1f} deg | Wrap Arc: {m.wrap_angle_deg:.0f} deg ({wrap_tag})\n"
            f"Force Balance  : {m.force_balance_ratio:.2f} | Torque: {m.torque_balance_ratio:.2f}\n"
            f"Active Digits  : {dig_str}\n"
            f"Max Pen        : {m.max_penetration_mm:.1f} mm | Table: {m.min_table_clear_mm:+.1f} mm\n"
            f"Virtual Lift   : {'PASS' if m.virtual_lift_pass else 'FAIL'} ({m.virtual_lift_reason})"
        )
        self.lbl_mujoco.text = self.mujoco_status_msg

    def _rebuild_object(self) -> None:
        self.playing = False
        self.lift_anim_active = False
        self.obj = build_grabable_object(
            self.object_name, device=self.device, orientation=self.orientation
        )
        self.skel_hand = ShadowSkeletonHand(self.obj.model, device=self.device)
        self.surf_q, self.shell_q = build_field_sample_points(self.obj)
        self.candidates = []
        self.cand_idx = 0
        self.frame_idx = 0
        self.cur_palm_pos, self.cur_palm_rot, self.cur_q_hand = self._default_open_pose()
        self.cur_metrics = self._eval_current(run_lift_test=True)
        self.mujoco_status_msg = "MuJoCo Check: Not run yet"
        self._refresh_table()
        self._reset_camera()
        self._redraw_geometry()
        self._update_metrics_labels()
        self._sync_frame_slider()

    def _on_object_changed(self, text: str, idx: int) -> None:
        self.object_name = text
        if text == "pen":
            self.preset_name = "pinch_2_th_ff"
        elif text in ("sphere_small", "box_small"):
            self.preset_name = "tripod_3_th_ff_mf"
        else:
            self.preset_name = "envelop_spiral_wrap"
        self.cb_preset.selected_text = self.preset_name
        self._rebuild_object()

    def _on_orient_changed(self, text: str, idx: int) -> None:
        self.orientation = text
        self._rebuild_object()

    def _on_field_changed(self, text: str, idx: int) -> None:
        self.field_type = text
        self.cur_metrics = self._eval_current(run_lift_test=True)
        self._redraw_geometry()
        self._update_metrics_labels()

    def _on_range_changed(self, val: float) -> None:
        self.decay_lambda = float(val)
        self.cur_metrics = self._eval_current(run_lift_test=True)
        self._redraw_geometry()
        self._update_metrics_labels()

    def _on_opacity_changed(self, val: float) -> None:
        self.mesh_opacity = float(val)
        self._redraw_geometry()

    def _on_solver_changed(self, text: str, idx: int) -> None:
        self.solver_name = text

    def _on_preset_changed(self, text: str, idx: int) -> None:
        self.preset_name = text
        self.candidates = []
        self.cand_idx = 0
        self.frame_idx = 0
        self.cur_palm_pos, self.cur_palm_rot, self.cur_q_hand = self._default_open_pose()
        self.cur_metrics = self._eval_current(run_lift_test=True)
        self._redraw_geometry()
        self._update_metrics_labels()
        self._sync_frame_slider()

    def _on_oppose_changed(self, val: float) -> None:
        self.oppose_weight = float(val)

    def _on_loop_changed(self, val: float) -> None:
        self.spiral_loop_weight = float(val)

    def _current_weights(self) -> GrababilityWeights:
        return GrababilityWeights(
            w_oppose_force=float(self.oppose_weight),
            w_spiral_loop=float(self.spiral_loop_weight),
        )

    def _on_toggle(self, attr: str, val: bool) -> None:
        setattr(self, attr, bool(val))
        if attr == "show_grid":
            self._refresh_table()
        self._redraw_geometry()

    def _sync_frame_slider(self) -> None:
        self._updating_frame_slider = True
        try:
            n_f = len(self.candidates[self.cand_idx].frames) if self.candidates else 1
            self.sl_frame.set_limits(1, max(2, n_f))
            self.sl_frame.int_value = int(max(1, min(max(2, n_f), self.frame_idx + 1)))
        finally:
            self._updating_frame_slider = False

    def _on_frame_slider(self, val: float) -> None:
        if self._updating_frame_slider or (not self.candidates):
            return
        self.playing = False
        self.lift_anim_active = False
        n_f = len(self.candidates[self.cand_idx].frames)
        self.frame_idx = int(max(0, min(n_f - 1, int(round(val)) - 1)))
        self._apply_candidate_frame()

    def _on_solve(self) -> None:
        if self._solving:
            return
        self.playing = False
        self.lift_anim_active = False
        self._solving = True
        self.lbl_status.text = f"Solving ({self.solver_name})... UI stays active"
        self.lbl_status.text_color = self._gui.Color(0.96, 0.78, 0.25)

        obj_ref = self.obj
        skel_ref = self.skel_hand
        field_t = self.field_type
        lam = self.decay_lambda
        preset = self.preset_name
        solver = self.solver_name
        w = self._current_weights()

        def _worker() -> None:
            try:
                if solver == "multi_seed_rank":
                    cands = solve_multi_seed_rank(
                        obj_ref, skel_ref, field_type=field_t,
                        decay_lambda=lam, preset_name=preset, weights=w,
                    )
                elif solver == "virtual_force":
                    cands = [
                        solve_virtual_force(
                            obj_ref, skel_ref, field_type=field_t,
                            decay_lambda=lam, preset_name=preset, weights=w,
                        )
                    ]
                else:
                    cands = [
                        solve_field_gradient(
                            obj_ref, skel_ref, field_type=field_t,
                            decay_lambda=lam, preset_name=preset, weights=w,
                        )
                    ]
            except Exception as exc:
                cands = []
                err_msg = str(exc)
                log_exception("open3d.sandbox", "OPEN3D_SOLVE_FAILED", exc, solver=solver, field=field_t, preset=preset, level=logging.ERROR)
            else:
                err_msg = ""

            def _finish() -> None:
                self._solving = False
                if not self._running or (self.obj is not obj_ref):
                    return
                if not cands:
                    self.lbl_status.text = f"Solve error: {err_msg}"
                    self.lbl_status.text_color = self._gui.Color(0.98, 0.28, 0.28)
                    return
                self.candidates = cands
                self.cand_idx = 0
                self.frame_idx = max(0, len(cands[0].frames) - 1)
                self.playing = False
                self._apply_candidate_frame()

            self._gui.Application.instance.post_to_main_thread(self.win, _finish)

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_candidate_frame(self) -> None:
        if not self.candidates:
            return
        cand = self.candidates[self.cand_idx]
        self.frame_idx = int(max(0, min(len(cand.frames) - 1, self.frame_idx)))
        fr = cand.frames[self.frame_idx]
        m = ensure_frame_metrics(
            fr,
            self.obj,
            self.skel_hand,
            field_type=self.field_type,
            decay_lambda=self.decay_lambda,
            preset_name=self.preset_name,
            run_lift_test=(self.frame_idx == len(cand.frames) - 1),
        )
        self.cur_palm_pos = fr.palm_pos
        self.cur_palm_rot = fr.palm_rot
        self.cur_q_hand = fr.q_hand
        self.cur_metrics = m
        self._redraw_geometry()
        self._update_metrics_labels()
        self._sync_frame_slider()

    def _on_play_pause(self) -> None:
        if self._solving or (not self.candidates):
            return
        self.lift_anim_active = False
        n_f = len(self.candidates[self.cand_idx].frames)
        if self.playing:
            self.playing = False
            return
        if self.frame_idx >= n_f - 1:
            self.frame_idx = 0
            self._apply_candidate_frame()
        self.playing = True

    def _on_prev_step(self) -> None:
        if self._solving or (not self.candidates):
            return
        self.playing = False
        self.lift_anim_active = False
        if self.frame_idx > 0:
            self.frame_idx -= 1
            self._apply_candidate_frame()

    def _on_next_step(self) -> None:
        if self._solving:
            return
        self.playing = False
        self.lift_anim_active = False
        if self.candidates:
            cand = self.candidates[self.cand_idx]
            if self.frame_idx < len(cand.frames) - 1:
                self.frame_idx += 1
                self._apply_candidate_frame()
                return
            # At final frame cleanly stop unless trajectory has not been full-solved yet (live step mode)
            if not cand.solver_name.startswith("live_step"):
                return
        else:
            # Start live incremental stepping directly from the current open hand pose!
            fr0 = SolveFrame(
                palm_pos=self.cur_palm_pos.copy(),
                palm_rot=self.cur_palm_rot.copy(),
                q_hand=self.cur_q_hand.copy(),
                metrics=self.cur_metrics,
            )
            self.candidates = [
                SolveResult(
                    frames=[fr0],
                    final_metrics=self.cur_metrics,
                    solver_name="live_step",
                    elapsed_ms=0.0,
                )
            ]
            self.cand_idx = 0
            self.frame_idx = 0

        w = self._current_weights()
        cand = self.candidates[self.cand_idx]
        cur_fr = cand.frames[-1]
        next_fr = step_once_incremental(
            self.obj,
            self.skel_hand,
            cur_fr.palm_pos,
            cur_fr.palm_rot,
            cur_fr.q_hand,
            field_type=self.field_type,
            decay_lambda=self.decay_lambda,
            preset_name=self.preset_name,
            solver_name=self.solver_name,
            weights=w,
            n_substeps=4,
        )
        cand.frames.append(next_fr)
        cand.final_metrics = next_fr.metrics or cand.final_metrics
        self.frame_idx = len(cand.frames) - 1
        self._apply_candidate_frame()

    def _on_reset(self) -> None:
        self.playing = False
        self.lift_anim_active = False
        self.candidates = []
        self.cand_idx = 0
        self.frame_idx = 0
        self.cur_palm_pos, self.cur_palm_rot, self.cur_q_hand = self._default_open_pose()
        self.cur_metrics = self._eval_current(run_lift_test=True)
        self._redraw_geometry()
        self._update_metrics_labels()
        self._sync_frame_slider()

    def _on_prev_cand(self) -> None:
        if len(self.candidates) > 1:
            self.playing = False
            self.cand_idx = (self.cand_idx - 1) % len(self.candidates)
            self.frame_idx = len(self.candidates[self.cand_idx].frames) - 1
            self._apply_candidate_frame()

    def _on_next_cand(self) -> None:
        if len(self.candidates) > 1:
            self.playing = False
            self.cand_idx = (self.cand_idx + 1) % len(self.candidates)
            self.frame_idx = len(self.candidates[self.cand_idx].frames) - 1
            self._apply_candidate_frame()

    def _on_virtual_lift(self) -> None:
        self.playing = False
        self.cur_metrics = self._eval_current(run_lift_test=True)
        self.lift_anim_t = 0.0
        self.lift_anim_active = True
        self._update_metrics_labels()

    def _on_mujoco_check(self) -> None:
        self.mujoco_status_msg = "MuJoCo Check: Running..."
        self._update_metrics_labels()
        p_c, R_c, q_c = self.cur_palm_pos.copy(), self.cur_palm_rot.copy(), self.cur_q_hand.copy()

        def _worker() -> None:
            res = verify_grasp_in_mujoco(self.obj, self.skel_hand, p_c, R_c, q_c)
            self.mujoco_status_msg = str(res["msg"])
            self._gui.Application.instance.post_to_main_thread(self.win, self._update_metrics_labels)

        threading.Thread(target=_worker, daemon=True).start()

    def _animation_loop(self) -> None:
        while self._running:
            time.sleep(0.10)
            if self.playing and self.candidates:
                def _tick_play() -> None:
                    if not self.candidates:
                        return
                    n_f = len(self.candidates[self.cand_idx].frames)
                    if self.frame_idx < n_f - 1:
                        self.frame_idx += 1
                        self._apply_candidate_frame()
                    else:
                        self.playing = False

                self._gui.Application.instance.post_to_main_thread(self.win, _tick_play)
            elif self.lift_anim_active:
                def _tick_lift() -> None:
                    self.lift_anim_t = min(1.0, self.lift_anim_t + 0.08)
                    self._redraw_geometry()
                    if self.lift_anim_t >= 1.0:
                        self.lift_anim_active = False

                self._gui.Application.instance.post_to_main_thread(self.win, _tick_lift)

    def run(self) -> None:
        self._gui.Application.instance.run()


def _save_snapshot_png(
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    res: SolveResult,
    field_type: str,
    preset_name: str,
    out_path: str,
) -> str:
    """Renders a verification PNG via Open3D OffscreenRenderer (or headless Plot3D fallback)."""
    surf_q, shell_q = build_field_sample_points(obj)
    tpl = _BatchGeometryTemplates()
    fr = res.frames[-1]
    m_fr = ensure_frame_metrics(fr, obj, skel_hand, field_type=field_type, preset_name=preset_name, run_lift_test=True)
    meshes = build_scene_meshes(
        obj, skel_hand, fr.palm_pos, fr.palm_rot, fr.q_hand, m_fr,
        field_type, 0.025, preset_name, surf_q, shell_q, tpl,
    )
    com = obj.com_world.detach().cpu().numpy().astype(np.float64)
    try:
        from open3d.visualization import rendering

        ren = rendering.OffscreenRenderer(1024, 768)
        _configure_scene_lighting(ren.scene)
        slab, grid = build_table_grid((com[0], com[1]), TABLE_Z)
        mat_s = rendering.MaterialRecord()
        mat_s.shader = "defaultLit"
        mat_g = rendering.MaterialRecord()
        mat_g.shader = "unlitLine"
        mat_g.line_width = 1.2
        ren.scene.add_geometry("table_slab", slab, mat_s)
        ren.scene.add_geometry("table_grid", grid, mat_g)
        for name in ("object", "skeleton", "hand_arrows", "obj_arrows", "closure"):
            geom = meshes.get(name)
            if geom is None or len(np.asarray(geom.triangles)) == 0:
                continue
            mat = rendering.MaterialRecord()
            if name == "object":
                mat.shader = "defaultLitTransparency"
                mat.base_color = [1.0, 1.0, 1.0, 0.72]
            else:
                mat.shader = "defaultLit"
            ren.scene.add_geometry(name, geom, mat)
        center = (com + np.array([0.0, 0.0, 0.025])).astype(np.float32)
        eye = (center + np.array([0.16, -0.15, 0.14], dtype=np.float32)).astype(np.float32)
        ren.setup_camera(45.0, center, eye, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        _ = ren.render_to_image()
        img = ren.render_to_image()
        arr = np.asarray(img)
        if int(arr.max()) == 0:
            raise RuntimeError("OffscreenRenderer returned empty black buffer")
        o3d.io.write_image(out_path, img)
        return "open3d_offscreen"
    except Exception as exc:
        log_exception(
            "open3d.render",
            "OPEN3D_OFFSCREEN_MATPLOTLIB_FALLBACK",
            exc,
            message="Open3D OffscreenRenderer unavailable; using Matplotlib 3D fallback",
            level=logging.WARNING,
            out_path=out_path,
        )
        # Clean headless fallback if EGL offscreen isn't available without display
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig = plt.figure(figsize=(8, 6), facecolor="#141920")
        ax = fig.add_subplot(111, projection="3d", facecolor="#141920")
        for gname, alpha, lw in (("object", 0.45, 0.15), ("skeleton", 0.92, 0.1), ("hand_arrows", 0.9, 0.1), ("obj_arrows", 0.85, 0.1), ("closure", 0.95, 0.1)):
            gm = meshes.get(gname)
            if gm is None or len(np.asarray(gm.triangles)) == 0:
                continue
            vs = np.asarray(gm.vertices)
            ts = np.asarray(gm.triangles)
            cs = np.asarray(gm.vertex_colors)
            fc = np.mean(cs[ts], axis=1)
            step = max(1, len(ts) // 2500)
            poly = Poly3DCollection(vs[ts[::step]], facecolors=fc[::step], alpha=alpha, linewidths=lw)
            ax.add_collection3d(poly)
        ax.set_xlim(com[0] - 0.12, com[0] + 0.12)
        ax.set_ylim(com[1] - 0.12, com[1] + 0.12)
        ax.set_zlim(TABLE_Z - 0.01, TABLE_Z + 0.16)
        m = fr.metrics
        ax.set_title(
            f"{obj.object_name} | {field_type} | {res.solver_name} | {'GRABBED' if m.is_grabbed else 'OPEN'} {m.grab_score_pct:.0f}%",
            color="white",
        )
        plt.tight_layout()
        plt.savefig(out_path, dpi=140)
        plt.close(fig)
        return "matplotlib_fallback"


def run_self_test(save_dir: Optional[str] = None) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 88)
    print(f"Open3D Grabability Engine Self-Test (device={device}, o3d={o3d.__version__})")
    print("=" * 88)

    test_cases = [
        ("soda_can", "default", "envelop_spiral_wrap", "soda_side"),
        ("bottle", "default", "envelop_spiral_wrap", "bottle_side"),
        ("cylinder_medium", "lying_horizontal", "envelop_spiral_wrap", "cyl_horiz"),
        ("pen", "default", "pinch_2_th_ff", "pen"),
        ("sphere_small", "default", "tripod_3_th_ff_mf", "sphere_small"),
        ("mug", "default", "envelop_spiral_wrap", "mug"),
    ]
    out_dir = save_dir or os.path.join(
        "/home/anurag/.gemini/antigravity-cli/brain/670ed93b-6228-4d34-85d5-0043aad3b027"
    )
    os.makedirs(out_dir, exist_ok=True)

    header = f"{'Case':<16} {'Field':<12} {'Solver':<15} {'Score':>6} {'Grab':>4} {'OppDeg':>7} {'WrapDeg':>8} {'Bal':>5} {'Pen_mm':>6} {'MJ_Lift':>10} {'ms':>7}"
    print(header)
    print("-" * len(header))

    saved_renders: Dict[str, str] = {}
    for obj_name, orient, preset, tag in test_cases:
        obj = build_grabable_object(obj_name, device=device, orientation=orient)
        skel_hand = ShadowSkeletonHand(obj.model, device=device)
        for field_type in FIELD_TYPES:
            for solver_key in ("multi_seed_rank", "field_gradient", "virtual_force"):
                if solver_key == "multi_seed_rank":
                    res = solve_multi_seed_rank(obj, skel_hand, field_type=field_type, preset_name=preset, top_k=1)[0]
                elif solver_key == "field_gradient":
                    res = solve_field_gradient(obj, skel_hand, field_type=field_type, preset_name=preset)
                else:
                    res = solve_virtual_force(obj, skel_hand, field_type=field_type, preset_name=preset)

                m = res.final_metrics
                mj_str = "skip"
                if field_type == "table_pinch" and solver_key == "multi_seed_rank":
                    fr = res.frames[-1]
                    mj = verify_grasp_in_mujoco(obj, skel_hand, fr.palm_pos, fr.palm_rot, fr.q_hand)
                    mj_str = f"{mj['lift_cm']:+.1f}cm({'OK' if mj['ok'] else 'NO'})"
                    if not mj["ok"]:
                        log_anomaly(
                            "open3d.selftest",
                            "OPEN3D_MUJOCO_VERIFY_FAILED",
                            f"Open3D self-test MuJoCo verification failed on '{obj_name}' ({tag}): lift={mj['lift_cm']:+.1f}cm",
                            severity="WARNING",
                            object_name=obj_name,
                            tag=tag,
                            mj=mj,
                        )

                print(
                    f"{tag:<16} {field_type:<12} {solver_key:<15} "
                    f"{m.grab_score_pct:5.1f}% {'YES' if m.is_grabbed else 'NO':>4} "
                    f"{m.opposition_angle_deg:6.1f}d {m.wrap_angle_deg:7.1f}d {m.force_balance_ratio:5.2f} "
                    f"{m.max_penetration_mm:6.2f} {mj_str:>10} {res.elapsed_ms:7.1f}"
                )

                if field_type == "table_pinch" and solver_key == "multi_seed_rank" and tag in ("soda_side", "cyl_horiz", "pen"):
                    png_p = os.path.join(out_dir, f"open3d_grabability_{tag}.png")
                    backend = _save_snapshot_png(obj, skel_hand, res, field_type, preset, png_p)
                    saved_renders[tag] = f"{png_p} ({backend})"

    print("\nSaved verification renders:")
    for k, v in saved_renders.items():
        print(f"  {k}: {v}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Open3D Skeleton-Hand & Vector-Field Grabability Sandbox")
    parser.add_argument("--self-test", action="store_true", help="Run headless benchmark across objects/fields/solvers and save renders")
    parser.add_argument("--gui-smoke-test", action="store_true", help="Open Open3D GUI window briefly, solve once, and exit")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory for --self-test PNG renders")
    parser.add_argument("--log-level", type=str, default=None, help="Console log level (DEBUG, INFO, WARNING)")
    args = parser.parse_args()

    init_logging(
        app_name="open3d_selftest" if args.self_test else "open3d_sandbox",
        console_level=args.log_level,
    )
    if args.self_test:
        run_self_test(save_dir=args.save_dir)
    else:
        app = Open3DGrababilityApp(gui_smoke_test=args.gui_smoke_test)
        app.run()


if __name__ == "__main__":
    main()
