"""
Pure-MuJoCo 3D Vector-Field, Inner-Hand Field, Force & Closed-Loop Wrap Halo Overlays.

Converts live `GrabableObject`, `SkeletonState`, and `GrababilityMetrics` into
lightweight MuJoCo `MjvScene` primitive specs (`mjGEOM_ARROW`, `mjGEOM_SPHERE`,
`mjGEOM_CAPSULE`) injected during offscreen `mjr_render` with zero Open3D dependency.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional

import mujoco
import numpy as np
import torch

from grabability.energy_and_closure import GrababilityMetrics, _tangent_basis
from grabability.vector_fields import (
    FINGER_PRESETS,
    GrabableObject,
    ShadowSkeletonHand,
    SkeletonState,
    eval_object_vector_field,
)

# Digit color coding matching `grabability/open3d_sandbox.py`
# Key -1 = palm, 0 = thumb, 1 = index, 2 = middle, 3 = ring, 4 = little
DIGIT_COLORS: Dict[int, np.ndarray] = {
    -1: np.array([0.65, 0.68, 0.74], dtype=np.float32),
    0: np.array([0.95, 0.25, 0.28], dtype=np.float32),
    1: np.array([0.20, 0.58, 0.98], dtype=np.float32),
    2: np.array([0.18, 0.85, 0.45], dtype=np.float32),
    3: np.array([0.98, 0.75, 0.15], dtype=np.float32),
    4: np.array([0.72, 0.35, 0.96], dtype=np.float32),
}

_ZERO3 = np.zeros(3, dtype=np.float64)
_EYE9 = np.eye(3, dtype=np.float64).reshape(-1)


@dataclass(frozen=True)
class OverlayArrow:
    start: np.ndarray
    end: np.ndarray
    radius: float
    rgba: np.ndarray


@dataclass(frozen=True)
class OverlaySphere:
    pos: np.ndarray
    radius: float
    rgba: np.ndarray


@dataclass(frozen=True)
class OverlayCapsule:
    start: np.ndarray
    end: np.ndarray
    radius: float
    rgba: np.ndarray


@dataclass
class GrababilityOverlayScene:
    arrows: List[OverlayArrow]
    spheres: List[OverlaySphere]
    capsules: List[OverlayCapsule]


def build_grabability_overlay_scene(
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    skel_state: SkeletonState,
    metrics: GrababilityMetrics,
    surf_q: torch.Tensor,
    shell_q: torch.Tensor,
    field_type: str = "table_pinch",
    decay_lambda: float = 0.025,
    preset_name: str = "envelop_spiral_wrap",
    show_obj_arrows: bool = True,
    show_shell_arrows: bool = False,
    show_hand_arrows: bool = True,
    show_closure: bool = True,
    show_skeleton: bool = False,
    show_collision: bool = False,
) -> GrababilityOverlayScene:
    """Builds MuJoCo 3D primitive lists for all active Open3D-parity visualization layers."""
    arrows: List[OverlayArrow] = []
    spheres: List[OverlaySphere] = []
    capsules: List[OverlayCapsule] = []

    with torch.no_grad():
        jpos = skel_state.joint_pos[0].detach().cpu().numpy().astype(np.float64)
        apos = skel_state.anchor_pos[0].detach().cpu().numpy().astype(np.float64)
        anrm = skel_state.anchor_nrm[0].detach().cpu().numpy().astype(np.float64)
        hsph = skel_state.hand_spheres[0].detach().cpu().numpy().astype(np.float64)

        surf_pts_np = np.zeros((0, 3), dtype=np.float64)
        v_surf_np = np.zeros((0, 3), dtype=np.float64)
        if show_obj_arrows and surf_q.shape[1] > 0:
            v_surf, _, _ = eval_object_vector_field(surf_q, obj, field_type=field_type, decay_lambda=decay_lambda)
            surf_pts_np = surf_q[0].detach().cpu().numpy().astype(np.float64)
            v_surf_np = v_surf[0].detach().cpu().numpy().astype(np.float64)

        sh_pts_np = np.zeros((0, 3), dtype=np.float64)
        v_sh_np = np.zeros((0, 3), dtype=np.float64)
        if show_shell_arrows and shell_q.shape[1] > 0:
            v_shell, _, _ = eval_object_vector_field(shell_q, obj, field_type=field_type, decay_lambda=decay_lambda)
            sh_pts_np = shell_q[0].detach().cpu().numpy().astype(np.float64)
            v_sh_np = v_shell[0].detach().cpu().numpy().astype(np.float64)

    # 1. Object surface field arrows: Cyan -> shrink & turn Emerald Green where canceled
    if show_obj_arrows and len(surf_pts_np) > 0:
        obj_pts_all = obj.surface_pts.detach().cpu().numpy().astype(np.float64)
        d2 = np.sum((surf_pts_np[:, None, :] - obj_pts_all[None, :, :]) ** 2, axis=-1)
        nn = np.argmin(d2, axis=1)
        c_surf = metrics.per_obj_pt_cancel[nn]
        c_cyan = np.array([0.10, 0.88, 0.98], dtype=np.float32)
        c_green = np.array([0.22, 0.96, 0.35], dtype=np.float32)
        for i in range(len(surf_pts_np)):
            cv = float(c_surf[i])
            vec = v_surf_np[i] * (0.024 * (1.0 - 0.62 * cv))
            if float(np.linalg.norm(vec)) < 0.003:
                continue
            rgb = (1.0 - cv) * c_cyan + cv * c_green
            arrows.append(
                OverlayArrow(
                    start=surf_pts_np[i],
                    end=surf_pts_np[i] + vec,
                    radius=0.0012,
                    rgba=np.array([rgb[0], rgb[1], rgb[2], 0.90], dtype=np.float32),
                )
            )

    # 2. 3D Outer Shell Field Arrows
    if show_shell_arrows and len(sh_pts_np) > 0:
        sh_rgba = np.array([0.35, 0.65, 0.95, 0.72], dtype=np.float32)
        for i in range(len(sh_pts_np)):
            vec = v_sh_np[i] * 0.020
            if float(np.linalg.norm(vec)) < 0.003:
                continue
            arrows.append(OverlayArrow(start=sh_pts_np[i], end=sh_pts_np[i] + vec, radius=0.0010, rgba=sh_rgba))

    # 3. Inner-Hand Closing Field Arrows (25): Amber -> Lime Green, Red if penetrating
    if show_hand_arrows:
        pad_w = FINGER_PRESETS[preset_name].pad_weights
        cancel_vals = metrics.per_pad_cancel
        pen_vals = metrics.per_pad_pen_mm
        c_amber = np.array([0.98, 0.58, 0.12], dtype=np.float32)
        c_lime = np.array([0.16, 0.95, 0.36], dtype=np.float32)
        for i in range(25):
            active = float(pad_w[i]) > 0.02
            cv = float(cancel_vals[i])
            if float(pen_vals[i]) > 3.5:
                rgb = np.array([0.96, 0.20, 0.20], dtype=np.float32)
            else:
                rgb = (1.0 - cv) * c_amber + cv * c_lime
            if not active:
                rgb = np.array([0.45, 0.45, 0.50], dtype=np.float32)
                length = 0.011
            else:
                length = 0.014 + 0.010 * (1.0 - 0.55 * cv)
            vec = anrm[i] * length
            if float(np.linalg.norm(vec)) < 0.004:
                continue
            arrows.append(
                OverlayArrow(
                    start=apos[i],
                    end=apos[i] + vec,
                    radius=0.0015,
                    rgba=np.array([rgb[0], rgb[1], rgb[2], 0.92 if active else 0.55], dtype=np.float32),
                )
            )

    # 4. Pinch Inward Forces + Net Force at CoM + Closed-Loop Wrap Halo
    if show_closure:
        com_now = obj.com_world.detach().cpu().numpy().astype(np.float64)
        pinch_idx = np.where(metrics.per_pad_engage >= 0.18)[0]
        p_rgba = np.array([0.95, 0.25, 0.85, 0.95], dtype=np.float32)
        for pi in pinch_idx:
            eng = float(metrics.per_pad_engage[pi])
            p_orig = apos[pi] - 0.022 * anrm[pi]
            p_vec = (0.022 * 1.35 * eng) * anrm[pi]
            if float(np.linalg.norm(p_vec)) >= 0.004:
                arrows.append(OverlayArrow(start=p_orig, end=p_orig + p_vec, radius=0.0020, rgba=p_rgba))

        f_net = metrics.net_force_vec.astype(np.float64)
        f_net_norm = float(np.linalg.norm(f_net))
        if f_net_norm > 0.08:
            net_rgba = np.array([0.18, 0.94, 0.40, 0.96] if metrics.is_grabbed else [0.98, 0.18, 0.18, 0.96], dtype=np.float32)
            net_len = min(0.060, 0.022 + 0.025 * f_net_norm)
            arrows.append(
                OverlayArrow(
                    start=com_now,
                    end=com_now + (f_net / f_net_norm) * net_len,
                    radius=0.0026,
                    rgba=net_rgba,
                )
            )

        t1, t2 = _tangent_basis(metrics.wrap_axis.astype(np.float64))
        surf_pts_c = obj.surface_pts.detach().cpu().numpy().astype(np.float64) - com_now[None, :]
        if len(surf_pts_c) > 0:
            r1 = surf_pts_c @ t1
            r2 = surf_pts_c @ t2
            cross_rad = float(np.percentile(np.sqrt(r1 * r1 + r2 * r2), 92))
        else:
            cross_rad = float(obj.char_radius)

        if metrics.is_grabbed:
            halo_rad = max(0.018, cross_rad + 0.008)
            halo_rgba = np.array(
                [0.10, 0.98, 0.68, 0.92] if metrics.is_closed_loop else [0.15, 0.95, 0.42, 0.88],
                dtype=np.float32,
            )
        else:
            halo_rad = max(0.016, cross_rad + 0.004)
            halo_rgba = np.array([0.96, 0.22, 0.22, 0.80], dtype=np.float32)

        n_seg = 28
        ring_pts = np.array(
            [
                com_now + halo_rad * (math.cos(2.0 * math.pi * k / n_seg) * t1 + math.sin(2.0 * math.pi * k / n_seg) * t2)
                for k in range(n_seg)
            ],
            dtype=np.float64,
        )
        for k in range(n_seg):
            capsules.append(
                OverlayCapsule(start=ring_pts[k], end=ring_pts[(k + 1) % n_seg], radius=0.0018, rgba=halo_rgba)
            )

    # 5. Skeleton Hand Joint Spheres & Bones
    if show_skeleton:
        for ji, jp in enumerate(jpos):
            dig = skel_hand.joint_digit_ids[ji]
            dc = DIGIT_COLORS.get(dig, DIGIT_COLORS[-1])
            rad = 0.010 if ji == 0 else 0.0050
            spheres.append(
                OverlaySphere(pos=jp, radius=rad, rgba=np.array([dc[0], dc[1], dc[2], 0.94], dtype=np.float32))
            )
        for p_idx, c_idx, dig in skel_hand.bone_edges:
            dc = DIGIT_COLORS.get(dig, DIGIT_COLORS[-1]) * 0.85
            capsules.append(
                OverlayCapsule(
                    start=jpos[p_idx],
                    end=jpos[c_idx],
                    radius=0.0028,
                    rgba=np.array([dc[0], dc[1], dc[2], 0.92], dtype=np.float32),
                )
            )

    # 6. Hand Collision Spheres
    if show_collision:
        col_rgba = np.array([0.28, 0.82, 0.96, 0.30], dtype=np.float32)
        for sp in hsph:
            spheres.append(OverlaySphere(pos=sp[:3], radius=float(sp[3]), rgba=col_rgba))

    return GrababilityOverlayScene(arrows=arrows, spheres=spheres, capsules=capsules)


def inject_overlays_into_mjv_scene(
    scn: mujoco.MjvScene,
    overlay: Optional[GrababilityOverlayScene],
) -> int:
    """Appends decorative 3D vector-field / halo / skeleton primitives into a MuJoCo `MjvScene`."""
    if overlay is None:
        return 0
    added = 0
    arrow_t = int(mujoco.mjtGeom.mjGEOM_ARROW)
    capsule_t = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    sphere_t = int(mujoco.mjtGeom.mjGEOM_SPHERE)
    max_g = int(scn.maxgeom) - 4

    for arr in overlay.arrows:
        if int(scn.ngeom) >= max_g:
            return added
        diff = arr.end - arr.start
        if float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]) < 1e-10:
            continue
        g = scn.geoms[int(scn.ngeom)]
        mujoco.mjv_initGeom(g, arrow_t, _ZERO3, _ZERO3, _EYE9, arr.rgba)
        mujoco.mjv_connector(g, arrow_t, float(arr.radius), np.asarray(arr.start, dtype=np.float64), np.asarray(arr.end, dtype=np.float64))
        scn.ngeom += 1
        added += 1

    for cap in overlay.capsules:
        if int(scn.ngeom) >= max_g:
            return added
        diff = cap.end - cap.start
        if float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]) < 1e-10:
            continue
        g = scn.geoms[int(scn.ngeom)]
        mujoco.mjv_initGeom(g, capsule_t, _ZERO3, _ZERO3, _EYE9, cap.rgba)
        mujoco.mjv_connector(g, capsule_t, float(cap.radius), np.asarray(cap.start, dtype=np.float64), np.asarray(cap.end, dtype=np.float64))
        scn.ngeom += 1
        added += 1

    for sph in overlay.spheres:
        if int(scn.ngeom) >= max_g:
            return added
        r = max(1e-4, float(sph.radius))
        g = scn.geoms[int(scn.ngeom)]
        mujoco.mjv_initGeom(
            g,
            sphere_t,
            np.array([r, r, r], dtype=np.float64),
            np.asarray(sph.pos, dtype=np.float64),
            _EYE9,
            sph.rgba,
        )
        scn.ngeom += 1
        added += 1

    return added
