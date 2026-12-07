"""
Active 3-DOF Head Camera Gaze Controller & Camera Projection Utilities.

Coordinates the intrinsic Z (pan) -> Y (tilt) -> X (roll) gimbal on the robot stand
so the 1280x720 HD head camera actively keeps the robotic hand centered while
maintaining full arm and target-object context in frame.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

from teleop import (
    HEAD_CAM_ACT_LOWER,
    HEAD_CAM_ACT_UPPER,
    HEAD_CAM_JOINT_NAMES,
    HEAD_CAM_NEUTRAL_PITCH_DOWN_RAD,
    HEAD_CAM_RESOLUTION,
)


def _get_body_id(model: mujoco.MjModel, name: str) -> int:
    try:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
    except Exception:
        return -1


def _get_site_id(model: mujoco.MjModel, name: str) -> int:
    try:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name))
    except Exception:
        return -1


def _get_cam_id(model: mujoco.MjModel, cam_name: str = "head_camera") -> int:
    try:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name))
    except Exception:
        return -1


def get_hand_focus_world(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Returns the 3D world position of the hand grasp focus (`grasp_site` or `rh_palm`)."""
    sid = _get_site_id(model, "grasp_site")
    if sid >= 0:
        return data.site_xpos[sid].astype(np.float64).copy()
    bid = _get_body_id(model, "rh_palm")
    if bid >= 0:
        return data.xpos[bid].astype(np.float64).copy()
    wrist_bid = _get_body_id(model, "link7")
    if wrist_bid >= 0:
        return data.xpos[wrist_bid].astype(np.float64).copy()
    return np.array([0.25, 0.0, 0.25], dtype=np.float64)


def compute_hand_focus_point(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_obj_pos: Optional[np.ndarray] = None,
    carrying: bool = False,
    blend_far: float = 0.85,
    transition_dist: float = 0.15,
) -> Tuple[np.ndarray, float]:
    """
    Computes the stabilized 3D gaze target blending hand and object:
      - `blend_far` (default 85%) Hand + `(1 - blend_far)` (15%) Object during approach
      - Smooth C1 ramp to 100% Hand at `||p_hand - p_obj|| <= transition_dist` (0.15 m) or while carrying.
    Returns `(focus_world_3d, hand_weight)`.
    """
    p_hand = get_hand_focus_world(model, data)
    if target_obj_pos is None or carrying:
        return p_hand, 1.0

    p_obj = np.asarray(target_obj_pos, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(p_obj)):
        return p_hand, 1.0

    dist = float(np.linalg.norm(p_hand - p_obj))
    d_near = max(1e-3, float(transition_dist))
    d_far = 2.0 * d_near
    if dist <= d_near:
        w_hand = 1.0
    elif dist >= d_far:
        w_hand = float(blend_far)
    else:
        t = (dist - d_near) / (d_far - d_near)
        smooth = 3.0 * (t * t) - 2.0 * (t * t * t)
        w_hand = 1.0 - (1.0 - float(blend_far)) * smooth

    focus = w_hand * p_hand + (1.0 - w_hand) * p_obj
    return focus, float(w_hand)


def compute_look_at_angles(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_world: np.ndarray,
    base_pitch_down_rad: float = HEAD_CAM_NEUTRAL_PITCH_DOWN_RAD,
    roll_rad: float = 0.0,
) -> np.ndarray:
    """
    Solves closed-form gimbal targets [pan_z, tilt_y, roll_x] (rad) that center
    `target_world` in `head_camera`, with a one-step optical-center parallax refinement.
    """
    target = np.asarray(target_world, dtype=np.float64).reshape(3)

    mod_bid = _get_body_id(model, "head_camera_module")
    tilt_bid = _get_body_id(model, "head_tilt_body")
    mount_bid = _get_body_id(model, "head_camera_mount")
    cam_id = _get_cam_id(model, "head_camera")

    if mod_bid >= 0:
        r_mod = data.xmat[mod_bid].reshape(3, 3).copy()
        p_pivot = data.xpos[tilt_bid].copy() if tilt_bid >= 0 else data.xpos[mod_bid].copy()
    else:
        r_mod = np.eye(3, dtype=np.float64)
        p_pivot = data.cam_xpos[cam_id].copy() if cam_id >= 0 else np.array([-0.145, 0.0, 0.892], dtype=np.float64)

    # Local offset from tilt pivot to camera mount origin (usually ~cm scale)
    local_cam_offset = np.zeros(3, dtype=np.float64)
    if mount_bid >= 0 and tilt_bid >= 0 and cam_id >= 0:
        # Express current cam offset in current head_tilt_body frame to remove optical parallax
        r_tilt = data.xmat[tilt_bid].reshape(3, 3)
        local_cam_offset = r_tilt.T @ (data.cam_xpos[cam_id] - data.xpos[tilt_bid])

    d_mod = r_mod.T @ (target - p_pivot)
    norm_d = float(np.linalg.norm(d_mod))
    if norm_d < 1e-4:
        return np.array([0.0, 0.0, float(roll_rad)], dtype=np.float32)

    pan = float(math.atan2(d_mod[1], d_mod[0])) if math.hypot(d_mod[0], d_mod[1]) > 1e-5 else 0.0
    phi = float(math.atan2(-d_mod[2], math.hypot(d_mod[0], d_mod[1])))
    tilt = phi - float(base_pitch_down_rad)

    # Parallax refinement if camera optical origin has a small offset from the tilt pivot
    if float(np.linalg.norm(local_cam_offset)) > 1e-5:
        for _ in range(2):
            pan_c = float(np.clip(pan, HEAD_CAM_ACT_LOWER[0], HEAD_CAM_ACT_UPPER[0]))
            tilt_c = float(np.clip(tilt, HEAD_CAM_ACT_LOWER[1], HEAD_CAM_ACT_UPPER[1]))
            cp, sp = math.cos(pan_c), math.sin(pan_c)
            ct, st = math.cos(tilt_c), math.sin(tilt_c)
            rz = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]], dtype=np.float64)
            cam_rel = (rz @ ry) @ local_cam_offset
            v = d_mod - cam_rel
            vn = float(np.linalg.norm(v))
            if vn < 1e-4:
                break
            if math.hypot(v[0], v[1]) > 1e-5:
                pan = float(math.atan2(v[1], v[0]))
            phi = float(math.atan2(-v[2], math.hypot(v[0], v[1])))
            tilt = phi - float(base_pitch_down_rad)

    cmd = np.array([pan, tilt, float(roll_rad)], dtype=np.float64)
    cmd = np.clip(cmd, HEAD_CAM_ACT_LOWER, HEAD_CAM_ACT_UPPER)
    return cmd.astype(np.float32)


def project_world_point_to_head_uv(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    point_world: np.ndarray,
    cam_name: str = "head_camera",
) -> Tuple[float, float, float, bool]:
    """
    Projects a 3D world point onto `cam_name` image plane.
    Returns `(u_norm, v_norm, depth_m, visible)` where `(u_norm, v_norm)` are in `[0, 1]`
    from top-left `(0, 0)` to bottom-right `(1, 1)`.
    """
    cam_id = _get_cam_id(model, cam_name)
    if cam_id < 0:
        return 0.5, 0.5, 0.0, False

    pt = np.asarray(point_world, dtype=np.float64).reshape(3)
    cam_pos = data.cam_xpos[cam_id].astype(np.float64)
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3).astype(np.float64)
    # In MuJoCo, cam_rot columns are: right (+x), up (+y), back (-z_forward)
    p_cam = cam_rot.T @ (pt - cam_pos)
    depth = float(-p_cam[2])
    if depth <= 1e-4 or not np.isfinite(depth):
        return 0.5, 0.5, depth if np.isfinite(depth) else 0.0, False

    res = model.cam_resolution[cam_id]
    width = float(res[0]) if int(res[0]) > 0 else float(HEAD_CAM_RESOLUTION[0])
    height = float(res[1]) if int(res[1]) > 0 else float(HEAD_CAM_RESOLUTION[1])
    fovy_deg = float(model.cam_fovy[cam_id])
    half_tan_y = math.tan(0.5 * math.radians(max(1.0, min(175.0, fovy_deg))))
    fy = (0.5 * height) / half_tan_y
    fx = fy  # MuJoCo square pixels

    u_px = 0.5 * width + fx * (float(p_cam[0]) / depth)
    v_px = 0.5 * height - fy * (float(p_cam[1]) / depth)
    u_norm = float(u_px / width)
    v_norm = float(v_px / height)
    visible = bool(0.0 <= u_norm <= 1.0 and 0.0 <= v_norm <= 1.0)
    return u_norm, v_norm, depth, visible


def compute_arm_framing_diagnostics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_obj_pos: Optional[np.ndarray] = None,
    carrying: bool = False,
    cam_name: str = "head_camera",
) -> Dict[str, object]:
    """
    Computes live gaze & full-arm framing metrics for UI telemetry and dataset logging.
    """
    focus_world, w_hand = compute_hand_focus_point(
        model, data, target_obj_pos=target_obj_pos, carrying=carrying
    )
    hand_world = get_hand_focus_world(model, data)
    hu, hv, hd, hvis = project_world_point_to_head_uv(model, data, hand_world, cam_name=cam_name)
    fu, fv, fd, fvis = project_world_point_to_head_uv(model, data, focus_world, cam_name=cam_name)

    if target_obj_pos is not None:
        ou, ov, od, ovis = project_world_point_to_head_uv(
            model, data, np.asarray(target_obj_pos, dtype=np.float64), cam_name=cam_name
        )
    else:
        ou, ov, od, ovis = 0.5, 0.5, 0.0, False

    key_bodies = ("link3", "link4", "link5", "link6", "link7", "rh_palm", "rh_ffdistal", "rh_thdistal")
    vis_count = 0
    total_count = 0
    for bname in key_bodies:
        bid = _get_body_id(model, bname)
        if bid >= 0:
            total_count += 1
            _, _, _, bvis = project_world_point_to_head_uv(model, data, data.xpos[bid], cam_name=cam_name)
            if bvis:
                vis_count += 1
    arm_vis_frac = float(vis_count / max(1, total_count))

    hand_err = float(math.hypot(hu - 0.5, hv - 0.5))
    focus_err = float(math.hypot(fu - 0.5, fv - 0.5))
    edge_margin = float(min(hu, 1.0 - hu, hv, 1.0 - hv)) if hvis else -1.0

    return {
        "hand_uv": (hu, hv),
        "hand_depth_m": hd,
        "hand_visible": hvis,
        "hand_center_err": hand_err,
        "obj_uv": (ou, ov),
        "obj_depth_m": od,
        "obj_visible": ovis,
        "focus_uv": (fu, fv),
        "focus_center_err": focus_err,
        "focus_hand_weight": w_hand,
        "arm_visible_fraction": arm_vis_frac,
        "arm_links_visible": vis_count,
        "arm_links_total": total_count,
        "edge_margin": edge_margin,
    }


class ActiveHeadCameraController:
    """
    Smoothed, rate-limited active gaze controller for the 3-DOF head gimbal.
    Tracks `[pan_z, tilt_y, roll_x]` with deadband hysteresis, EMA smoothing,
    and per-axis angular velocity clamping.
    """

    def __init__(
        self,
        deadband_deg: float = 1.5,
        max_vel_rad_s: Tuple[float, float, float] = (1.8, 1.2, 0.6),
        ema_alpha: float = 0.45,
        blend_far: float = 0.85,
        transition_dist: float = 0.15,
        default_dt: float = 0.04,
    ) -> None:
        self.deadband_rad = math.radians(float(deadband_deg))
        self.max_vel_rad_s = np.asarray(max_vel_rad_s, dtype=np.float64).reshape(3)
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.blend_far = float(blend_far)
        self.transition_dist = float(transition_dist)
        self.default_dt = float(max(1e-3, default_dt))

        self.enabled: bool = True
        self.manual_target = np.zeros(3, dtype=np.float64)
        self._filtered_target = np.zeros(3, dtype=np.float64)
        self._last_cmd = np.zeros(3, dtype=np.float64)
        self._initialized = False

    def reset(self, q_init: Optional[np.ndarray] = None) -> None:
        if q_init is None:
            q0 = np.zeros(3, dtype=np.float64)
        else:
            q0 = np.clip(np.asarray(q_init, dtype=np.float64).reshape(3), HEAD_CAM_ACT_LOWER, HEAD_CAM_ACT_UPPER)
        self.manual_target = q0.copy()
        self._filtered_target = q0.copy()
        self._last_cmd = q0.copy()
        self._initialized = True

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def set_manual_target(self, target_3d: np.ndarray) -> np.ndarray:
        self.manual_target = np.clip(
            np.asarray(target_3d, dtype=np.float64).reshape(3),
            HEAD_CAM_ACT_LOWER,
            HEAD_CAM_ACT_UPPER,
        )
        return self.manual_target.astype(np.float32)

    @staticmethod
    def _read_current_head_q(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        q = np.zeros(3, dtype=np.float64)
        for i, jname in enumerate(HEAD_CAM_JOINT_NAMES):
            try:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jid >= 0:
                    q[i] = float(data.qpos[int(model.jnt_qposadr[jid])])
            except Exception:
                pass
        return q

    def sample_perturbed_initial_gaze(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """
        Samples a realistic off-center initial head pose within gimbal limits so
        policies learn active re-centering rather than relying on a fixed gaze prior.
        """
        gen = rng if rng is not None else np.random.default_rng()
        pan = float(gen.uniform(-0.35, 0.35))
        tilt = float(gen.uniform(-0.25, 0.18))
        roll = float(gen.uniform(-0.08, 0.08))
        q0 = np.clip(np.array([pan, tilt, roll], dtype=np.float64), HEAD_CAM_ACT_LOWER, HEAD_CAM_ACT_UPPER)
        return q0.astype(np.float32)

    def compute_action(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        target_obj_pos: Optional[np.ndarray] = None,
        carrying: bool = False,
        dt: Optional[float] = None,
    ) -> np.ndarray:
        """Computes the smoothed, rate-limited `[pan_z, tilt_y, roll_x]` setpoint (rad)."""
        step_dt = float(dt) if dt is not None and dt > 0.0 else self.default_dt
        curr_q = self._read_current_head_q(model, data)

        if not self._initialized:
            self._filtered_target = curr_q.copy()
            self._last_cmd = curr_q.copy()
            self._initialized = True

        if self.enabled:
            focus, _ = compute_hand_focus_point(
                model,
                data,
                target_obj_pos=target_obj_pos,
                carrying=carrying,
                blend_far=self.blend_far,
                transition_dist=self.transition_dist,
            )
            raw_target = compute_look_at_angles(
                model,
                data,
                focus,
                base_pitch_down_rad=HEAD_CAM_NEUTRAL_PITCH_DOWN_RAD,
                roll_rad=float(self.manual_target[2]),
            ).astype(np.float64)

            # Deadband hysteresis relative to current filtered setpoint prevents micro-hunting
            for ax in range(3):
                if abs(raw_target[ax] - self._filtered_target[ax]) < self.deadband_rad:
                    raw_target[ax] = self._filtered_target[ax]

            self._filtered_target = (1.0 - self.ema_alpha) * self._filtered_target + self.ema_alpha * raw_target
            desired = self._filtered_target
        else:
            self._filtered_target = (1.0 - self.ema_alpha) * self._filtered_target + self.ema_alpha * self.manual_target
            desired = self._filtered_target

        max_delta = self.max_vel_rad_s * step_dt
        delta = np.clip(desired - self._last_cmd, -max_delta, max_delta)
        cmd = np.clip(self._last_cmd + delta, HEAD_CAM_ACT_LOWER, HEAD_CAM_ACT_UPPER)
        self._last_cmd = cmd.copy()
        return cmd.astype(np.float32)
