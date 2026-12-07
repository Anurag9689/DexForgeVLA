"""
Kinematic Retargeting & Control Mapping for Franka Emika Panda + Shadow Dexterous Hand.

Includes:
- WorkspaceMapper: Overhead / Front SO(3) camera alignment, relative-delta clutching,
  3D workspace safety bounding, Z-trim control, and switchable topdown_yaw / full_6dof modes.
- ShadowHandRetargeter: Anatomical 3D vector-angle mapping from MediaPipe world landmarks
  to all 18 Shadow Hand actuators (plus synchronous 6D synergy vector extraction).
- TeleopIKSolver: Continuous warm-started 60 Hz Damped Least-Squares IK with nullspace
  posture regularization, adaptive singularity damping, and joint velocity slew clamping.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from teleop import TeleopConfig
from teleop.filters import (
    JointActuationConditioner,
    OneEuroFilter,
    RotationOneEuroFilter,
    RotationRunningAverageFilter,
    RunningAverageFilter,
    SpikeGuard3D,
)
from teleop.hand_tracker import TrackedHandPose, extract_palm_frame


# Proper SO(3) rotations (det = +1) mapping Camera optical frame -> MuJoCo World frame
R_WC_OVERHEAD = np.array([
    [0.0, -1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
], dtype=np.float64)

R_WC_FRONT = np.array([
    [0.0, 0.0, -1.0],
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
], dtype=np.float64)

# Level top-down Shadow Hand palm orientation in World coordinates:
# +X_palm -> +Y_world (radial left), +Y_palm -> +Z_world (dorsal up -> palm face DOWN), +Z_palm -> +X_world (fingers forward)
R_PALM_TOPDOWN_BASE = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)

# Franka reference postures matching compatibility.py / procedural_grasp_planner.py
FRANKA_HOME = np.array([0.029, 0.617, 0.232, -1.69, 2.67, 3.28, -0.464], dtype=np.float64)
FRANKA_REF_CENTER = np.array([0.029, 1.38, 0.058, -1.56, 2.67, 2.24, -1.22], dtype=np.float64)

# Exact actuator ctrlrange bounds from franka_shadow_scene.xml lines 33-67
SHADOW_CTRL_LOWER = np.array([
    -1.0472, 0.0, -0.20944, -0.698132, -0.261799,  # THJ5..1
    -0.349066, -0.261799, 0.0,                     # FFJ4, FFJ3, FFJ0
    -0.349066, -0.261799, 0.0,                     # MFJ4, MFJ3, MFJ0
    -0.349066, -0.261799, 0.0,                     # RFJ4, RFJ3, RFJ0
    0.0, -0.349066, -0.261799, 0.0,                # LFJ5, LFJ4, LFJ3, LFJ0
], dtype=np.float64)

SHADOW_CTRL_UPPER = np.array([
    1.0472, 1.22173, 0.20944, 0.698132, 1.5708,
    0.349066, 1.5708, 3.1415,
    0.349066, 1.5708, 3.1415,
    0.349066, 1.5708, 3.1415,
    0.785398, 0.349066, 1.5708, 3.1415,
], dtype=np.float64)


_HAND_DIRECT_JOINT_MAP = [
    (0, "rh_THJ5"), (1, "rh_THJ4"), (2, "rh_THJ3"), (3, "rh_THJ2"), (4, "rh_THJ1"),
    (5, "rh_FFJ4"), (6, "rh_FFJ3"),
    (8, "rh_MFJ4"), (9, "rh_MFJ3"),
    (11, "rh_RFJ4"), (12, "rh_RFJ3"),
    (14, "rh_LFJ5"), (15, "rh_LFJ4"), (16, "rh_LFJ3"),
]
_HAND_TENDON_JOINT_MAP = [
    (7, "rh_FFJ2", "rh_FFJ1"),
    (10, "rh_MFJ2", "rh_MFJ1"),
    (13, "rh_RFJ2", "rh_RFJ1"),
    (17, "rh_LFJ2", "rh_LFJ1"),
]


def apply_hand_18d_to_qpos(model: mujoco.MjModel, data: mujoco.MjData, hand_18d: np.ndarray) -> None:
    """Initializes MuJoCo hand qpos consistently from 18D Shadow Hand actuator targets."""
    h = np.clip(np.asarray(hand_18d, dtype=np.float64).reshape(18), SHADOW_CTRL_LOWER, SHADOW_CTRL_UPPER)
    for idx, jname in _HAND_DIRECT_JOINT_MAP:
        jid = model.joint(jname).id
        data.qpos[model.jnt_qposadr[jid]] = float(h[idx])
    for idx, j1, j2 in _HAND_TENDON_JOINT_MAP:
        half = 0.5 * float(h[idx])
        for jname in (j1, j2):
            jid = model.joint(jname).id
            data.qpos[model.jnt_qposadr[jid]] = half


def extract_hand_18d_from_qpos(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Reads the exact 18D Shadow Hand actuator state from live MuJoCo `data.qpos`."""
    h = np.zeros(18, dtype=np.float64)
    for idx, jname in _HAND_DIRECT_JOINT_MAP:
        jid = model.joint(jname).id
        h[idx] = float(data.qpos[model.jnt_qposadr[jid]])
    for idx, j1, j2 in _HAND_TENDON_JOINT_MAP:
        j1_id = model.joint(j1).id
        j2_id = model.joint(j2).id
        h[idx] = float(data.qpos[model.jnt_qposadr[j1_id]] + data.qpos[model.jnt_qposadr[j2_id]])
    return np.clip(h, SHADOW_CTRL_LOWER, SHADOW_CTRL_UPPER)


def _rot_z(theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _vec_angle(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-8 or nv < 1e-8:
        return 0.0
    cos_a = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return math.acos(cos_a)


def project_topdown_orientation(rot_mat: np.ndarray) -> np.ndarray:
    """Projects an arbitrary world palm rotation onto pure Z-yaw around R_PALM_TOPDOWN_BASE."""
    rel = rot_mat @ R_PALM_TOPDOWN_BASE.T
    yaw = math.atan2(rel[1, 0] - rel[0, 1], rel[0, 0] + rel[1, 1])
    return _rot_z(yaw) @ R_PALM_TOPDOWN_BASE


@dataclass
class WorkspaceTarget:
    """Output of WorkspaceMapper consumed by TeleopIKSolver."""

    pos_world: np.ndarray       # (3,) target grasp_site world position (m)
    rot_world: np.ndarray       # (3, 3) target rh_palm world rotation SO(3)
    engaged: bool               # True when actively tracking user hand
    clutch_reason: str          # "ACTIVE", "WAIT_HAND", "CALIBRATING", "MANUAL_PAUSE", "LEFT_CLUTCH", "HAND_LOST"
    z_trim_m: float
    yaw_offset_deg: float
    calib_remaining_s: float = 0.0
    calib_progress: float = 1.0


class WorkspaceMapper:
    """
    Maps camera-space 3D palm pose -> safety-bounded MuJoCo world end-effector pose
    using relative deltas, spike/tremor protection, running-average + One-Euro smoothing,
    startup countdown settle calibration, and seamless clutching.
    """

    def __init__(self, cfg: TeleopConfig, init_pos: np.ndarray, init_rot: np.ndarray):
        self.cfg = cfg
        init_pos_arr = np.asarray(init_pos, dtype=np.float64).reshape(3)
        self.ws_min = np.minimum(np.asarray(cfg.workspace_min, dtype=np.float64), init_pos_arr)
        self.ws_min[2] = max(self.ws_min[2], float(cfg.workspace_min[2]))
        self.ws_max = np.maximum(np.asarray(cfg.workspace_max, dtype=np.float64), init_pos_arr)

        self.spike_guard = SpikeGuard3D(
            max_speed_mps=cfg.max_hand_speed_mps,
            deadband_m=cfg.deadband_mm / 1000.0,
            outlier_jump_m=cfg.outlier_jump_m,
        )
        self.pos_avg_filter = RunningAverageFilter(window_size=cfg.smooth_window)
        self.pos_cam_filter = OneEuroFilter(
            min_cutoff=np.array([cfg.pos_xy_min_cutoff, cfg.pos_xy_min_cutoff, cfg.pos_z_min_cutoff]),
            beta=np.array([cfg.pos_xy_beta, cfg.pos_xy_beta, cfg.pos_z_beta]),
            d_cutoff=cfg.d_cutoff,
        )
        self.rot_avg_filter = RotationRunningAverageFilter(window_size=cfg.smooth_window)
        self.rot_cam_filter = RotationOneEuroFilter(
            min_cutoff=cfg.rot_min_cutoff,
            beta=cfg.rot_beta,
            d_cutoff=cfg.d_cutoff,
        )
        self._last_raw_rot_cam: Optional[np.ndarray] = None
        self._last_raw_rot_t: Optional[float] = None

        self.manual_paused: bool = False
        self.z_trim_m: float = float(cfg.calibrated_z_offset_m)
        self._anchor_z_trim_m: float = self.z_trim_m

        self._was_engaged: bool = False
        self._need_reanchor: bool = True

        self._anchor_user_pos_w = np.zeros(3, dtype=np.float64)
        self._anchor_user_rot_w = np.eye(3, dtype=np.float64)
        self._anchor_robot_pos = np.clip(init_pos_arr, self.ws_min, self.ws_max)
        self._anchor_robot_rot = self._normalize_init_rot(init_rot)

        self.current_pos = self._anchor_robot_pos.copy()
        self.current_rot = self._anchor_robot_rot.copy()
        self._last_filtered_user_cam: Optional[np.ndarray] = None

        # Calibration countdown & settle state machine
        self._calib_delay_s: float = max(0.0, float(cfg.calib_delay_s))
        self._calib_state: str = "WAIT_HAND" if self._calib_delay_s > 0.0 else "ACTIVE"
        self._calib_start_s: Optional[float] = None
        self._calib_last_seen_s: Optional[float] = None
        self._calib_pos_samples: List[np.ndarray] = []
        self._calib_rot_samples: List[np.ndarray] = []
        self._hand_lost_since_s: Optional[float] = None

    def _normalize_init_rot(self, rot: np.ndarray) -> np.ndarray:
        # Preserve exact initial wrist orientation (including custom resting tilt) so sync has zero snap.
        return np.asarray(rot, dtype=np.float64).reshape(3, 3).copy()

    def get_world_cam_matrix(self) -> np.ndarray:
        return R_WC_FRONT if self.cfg.camera_preset == "front" else R_WC_OVERHEAD

    def _reset_cam_filters(self) -> None:
        self.spike_guard.reset()
        self.pos_avg_filter.reset()
        self.pos_cam_filter.reset()
        self.rot_avg_filter.reset()
        self.rot_cam_filter.reset()
        self._last_raw_rot_cam = None
        self._last_raw_rot_t = None

    def _seed_cam_filters(self, pos_cam: np.ndarray, rot_cam: np.ndarray, t_s: float) -> None:
        p = np.asarray(pos_cam, dtype=np.float64).copy()
        r = np.asarray(rot_cam, dtype=np.float64).reshape(3, 3).copy()
        self.spike_guard.seed(p, t_s)
        self.pos_avg_filter.seed(p)
        self.pos_cam_filter.seed(p, t_s)
        self.rot_avg_filter.seed(r)
        self.rot_cam_filter.seed(r, t_s)
        self._last_raw_rot_cam = r.copy()
        self._last_raw_rot_t = float(t_s)

    def start_calibration(self, delay_s: Optional[float] = None) -> None:
        """Arms the pre-sync settle countdown timer after detecting primary hand."""
        if delay_s is not None:
            self._calib_delay_s = max(0.0, float(delay_s))
        self._calib_state = "WAIT_HAND" if self._calib_delay_s > 0.0 else "ACTIVE"
        self._calib_start_s = None
        self._calib_last_seen_s = None
        self._calib_pos_samples.clear()
        self._calib_rot_samples.clear()
        self._hand_lost_since_s = None
        self._was_engaged = False
        self._need_reanchor = True
        self._reset_cam_filters()

    def reset_hold(self, robot_pos: np.ndarray, robot_rot: np.ndarray, clear_trim: bool = False) -> None:
        r_pos = np.asarray(robot_pos, dtype=np.float64).reshape(3)
        self.ws_min = np.minimum(np.asarray(self.cfg.workspace_min, dtype=np.float64), r_pos)
        self.ws_min[2] = max(self.ws_min[2], float(self.cfg.workspace_min[2]))
        self.ws_max = np.maximum(np.asarray(self.cfg.workspace_max, dtype=np.float64), r_pos)
        self.current_pos = np.clip(r_pos, self.ws_min, self.ws_max)
        self.current_rot = self._normalize_init_rot(robot_rot)
        self._anchor_robot_pos = self.current_pos.copy()
        self._anchor_robot_rot = self.current_rot.copy()
        if clear_trim:
            self.z_trim_m = 0.0
        self._anchor_z_trim_m = self.z_trim_m
        self.start_calibration()

    def toggle_pause(self) -> bool:
        self.manual_paused = not self.manual_paused
        if not self.manual_paused:
            self._need_reanchor = True
        return self.manual_paused

    def toggle_preset(self) -> str:
        self.cfg.camera_preset = "front" if self.cfg.camera_preset == "overhead" else "overhead"
        self._reset_cam_filters()
        self._need_reanchor = True
        return self.cfg.camera_preset

    def toggle_orientation_mode(self) -> str:
        self.cfg.orientation_mode = (
            "full_6dof" if self.cfg.orientation_mode == "topdown_yaw" else "topdown_yaw"
        )
        if self.cfg.orientation_mode == "topdown_yaw":
            self.current_rot = project_topdown_orientation(self.current_rot)
        self._need_reanchor = True
        return self.cfg.orientation_mode

    def adjust_z_trim(self, delta_m: float) -> float:
        self.z_trim_m = float(np.clip(self.z_trim_m + delta_m, -0.15, 0.15))
        return self.z_trim_m

    def calibrate_neutral(self, primary_hand: Optional[TrackedHandPose]) -> bool:
        """Immediately zeros user neutral hand position & rotation around current robot target."""
        if primary_hand is None:
            return False
        t_obs = float(primary_hand.timestamp_s)
        self._seed_cam_filters(primary_hand.palm_pos_cam_m, primary_hand.palm_rot_cam, t_obs)
        p_cam = primary_hand.palm_pos_cam_m.copy()
        r_cam = primary_hand.palm_rot_cam.copy()
        r_wc = self.get_world_cam_matrix()
        self._anchor_user_pos_w = r_wc @ p_cam
        self._anchor_user_rot_w = r_wc @ r_cam
        self._anchor_robot_pos = self.current_pos.copy()
        self._anchor_robot_rot = self._normalize_init_rot(self.current_rot)
        self._anchor_z_trim_m = self.z_trim_m
        self.cfg.calibrated_neutral_depth_m = float(p_cam[2])
        self.cfg.calibrated_z_offset_m = float(self.z_trim_m)
        self._calib_state = "ACTIVE"
        self._calib_pos_samples.clear()
        self._calib_rot_samples.clear()
        self._hand_lost_since_s = None
        self._need_reanchor = False
        self._was_engaged = True
        return True

    def _is_left_hand_clutch_active(
        self,
        clutch_hand: Optional[TrackedHandPose],
        image_size: Tuple[int, int] = (640, 480),
    ) -> bool:
        if not self.cfg.enable_left_hand_clutch or clutch_hand is None:
            return False
        # Border guard: ignore fingers gripping a phone near image perimeter
        w = max(1, int(image_size[0]))
        h = max(1, int(image_size[1]))
        cx, cy = clutch_hand.palm_center_px
        if cx < 0.08 * w or cx > 0.92 * w or cy < 0.08 * h or cy > 0.92 * h:
            return False
        # Clutch engages (freezes robot) when secondary hand pinches tightly OR closes fist
        return clutch_hand.pinch_distance_m < 0.035 or clutch_hand.avg_curl_norm > 0.68

    def _guard_rotation_jump(self, r_curr: np.ndarray, t_s: float) -> np.ndarray:
        r_mat = np.asarray(r_curr, dtype=np.float64).reshape(3, 3)
        if self._last_raw_rot_cam is None or self._last_raw_rot_t is None:
            self._last_raw_rot_cam = r_mat.copy()
            self._last_raw_rot_t = float(t_s)
            return r_mat
        dt = max(float(t_s) - self._last_raw_rot_t, 1e-4)
        self._last_raw_rot_t = float(t_s)
        delta_rv = Rotation.from_matrix(r_mat @ self._last_raw_rot_cam.T).as_rotvec()
        ang = float(np.linalg.norm(delta_rv))
        max_step = self.cfg.max_rot_speed_rad_s * dt
        if ang > max_step and ang > 1e-8:
            delta_rv = delta_rv * (max_step / ang)
            r_mat = Rotation.from_rotvec(delta_rv).as_matrix() @ self._last_raw_rot_cam
        self._last_raw_rot_cam = r_mat.copy()
        return r_mat

    def update(
        self,
        primary_hand: Optional[TrackedHandPose],
        clutch_hand: Optional[TrackedHandPose],
        now_s: float,
        image_size: Tuple[int, int] = (640, 480),
    ) -> WorkspaceTarget:
        if self.manual_paused:
            self._was_engaged = False
            self._need_reanchor = True
            return WorkspaceTarget(
                pos_world=self.current_pos.copy(),
                rot_world=self.current_rot.copy(),
                engaged=False,
                clutch_reason="MANUAL_PAUSE",
                z_trim_m=self.z_trim_m,
                yaw_offset_deg=0.0,
            )

        if self._is_left_hand_clutch_active(clutch_hand, image_size=image_size):
            self._was_engaged = False
            self._need_reanchor = True
            return WorkspaceTarget(
                pos_world=self.current_pos.copy(),
                rot_world=self.current_rot.copy(),
                engaged=False,
                clutch_reason="LEFT_CLUTCH",
                z_trim_m=self.z_trim_m,
                yaw_offset_deg=0.0,
            )

        hand_valid = (
            primary_hand is not None
            and (now_s - primary_hand.timestamp_s) <= self.cfg.staleness_timeout_s
        )

        # --- Calibration settle timer (before locking robot <-> hand) ---
        if self._calib_state in ("WAIT_HAND", "CALIBRATING"):
            delay = self._calib_delay_s
            if not hand_valid:
                if (
                    self._calib_state == "CALIBRATING"
                    and self._calib_last_seen_s is not None
                    and self._calib_start_s is not None
                    and (now_s - self._calib_last_seen_s) <= 0.45
                ):
                    elapsed = max(0.0, self._calib_last_seen_s - self._calib_start_s)
                    remain = max(0.0, delay - elapsed)
                    prog = float(np.clip(elapsed / max(delay, 1e-6), 0.0, 1.0))
                    return WorkspaceTarget(
                        pos_world=self.current_pos.copy(),
                        rot_world=self.current_rot.copy(),
                        engaged=False,
                        clutch_reason="CALIBRATING",
                        z_trim_m=self.z_trim_m,
                        yaw_offset_deg=0.0,
                        calib_remaining_s=remain,
                        calib_progress=prog,
                    )
                self._calib_state = "WAIT_HAND"
                self._calib_start_s = None
                self._calib_last_seen_s = None
                self._calib_pos_samples.clear()
                self._calib_rot_samples.clear()
                return WorkspaceTarget(
                    pos_world=self.current_pos.copy(),
                    rot_world=self.current_rot.copy(),
                    engaged=False,
                    clutch_reason="WAIT_HAND",
                    z_trim_m=self.z_trim_m,
                    yaw_offset_deg=0.0,
                    calib_remaining_s=delay,
                    calib_progress=0.0,
                )

            if self._calib_state == "WAIT_HAND":
                self._calib_state = "CALIBRATING"
                self._calib_start_s = float(now_s)
                self._calib_pos_samples.clear()
                self._calib_rot_samples.clear()

            assert self._calib_start_s is not None
            self._calib_last_seen_s = float(now_s)
            elapsed = max(0.0, float(now_s) - self._calib_start_s)
            avg_start = max(0.0, delay - max(0.05, float(self.cfg.calib_avg_window_s)))
            if elapsed >= avg_start:
                self._calib_pos_samples.append(primary_hand.palm_pos_cam_m.copy())
                self._calib_rot_samples.append(primary_hand.palm_rot_cam.copy())

            if elapsed < delay:
                remain = delay - elapsed
                prog = float(np.clip(elapsed / max(delay, 1e-6), 0.0, 1.0))
                return WorkspaceTarget(
                    pos_world=self.current_pos.copy(),
                    rot_world=self.current_rot.copy(),
                    engaged=False,
                    clutch_reason="CALIBRATING",
                    z_trim_m=self.z_trim_m,
                    yaw_offset_deg=0.0,
                    calib_remaining_s=remain,
                    calib_progress=prog,
                )

            # Countdown finished: average settled frames and lock anchor with ZERO jump
            if not self._calib_pos_samples:
                self._calib_pos_samples.append(primary_hand.palm_pos_cam_m.copy())
                self._calib_rot_samples.append(primary_hand.palm_rot_cam.copy())

            p_settle = np.mean(np.stack(self._calib_pos_samples, axis=0), axis=0)
            r_settle = RotationRunningAverageFilter.project_so3(
                np.mean(np.stack(self._calib_rot_samples, axis=0), axis=0)
            )
            t_filt = float(primary_hand.timestamp_s)
            self._seed_cam_filters(p_settle, r_settle, t_filt)
            r_wc = self.get_world_cam_matrix()
            self._anchor_user_pos_w = r_wc @ p_settle
            self._anchor_user_rot_w = r_wc @ r_settle
            self._anchor_robot_pos = self.current_pos.copy()
            self._anchor_robot_rot = self._normalize_init_rot(self.current_rot)
            self._anchor_z_trim_m = self.z_trim_m
            self.cfg.calibrated_neutral_depth_m = float(p_settle[2])
            self.cfg.calibrated_z_offset_m = float(self.z_trim_m)
            self._calib_pos_samples.clear()
            self._calib_rot_samples.clear()
            self._calib_state = "ACTIVE"
            self._was_engaged = True
            self._need_reanchor = False
            self._hand_lost_since_s = None
            self._last_filtered_user_cam = p_settle.copy()
            return WorkspaceTarget(
                pos_world=self.current_pos.copy(),
                rot_world=self.current_rot.copy(),
                engaged=True,
                clutch_reason="ACTIVE",
                z_trim_m=self.z_trim_m,
                yaw_offset_deg=0.0,
                calib_remaining_s=0.0,
                calib_progress=1.0,
            )

        # --- Active state: handle brief or prolonged hand loss ---
        if not hand_valid:
            if self._hand_lost_since_s is None:
                self._hand_lost_since_s = float(now_s)
            self._was_engaged = False
            self._need_reanchor = True
            if (
                self._calib_delay_s > 0.0
                and self.cfg.reentry_calib_threshold_s > 0.0
                and (now_s - self._hand_lost_since_s) >= self.cfg.reentry_calib_threshold_s
            ):
                self.start_calibration()
                return WorkspaceTarget(
                    pos_world=self.current_pos.copy(),
                    rot_world=self.current_rot.copy(),
                    engaged=False,
                    clutch_reason="WAIT_HAND",
                    z_trim_m=self.z_trim_m,
                    yaw_offset_deg=0.0,
                    calib_remaining_s=self._calib_delay_s,
                    calib_progress=0.0,
                )
            return WorkspaceTarget(
                pos_world=self.current_pos.copy(),
                rot_world=self.current_rot.copy(),
                engaged=False,
                clutch_reason="HAND_LOST",
                z_trim_m=self.z_trim_m,
                yaw_offset_deg=0.0,
            )

        self._hand_lost_since_s = None
        t_filt = float(primary_hand.timestamp_s)

        if not self._was_engaged or self._need_reanchor:
            # Flush stale pre-clutch filter history so resumed tracking starts cleanly with zero lag/jump
            self._seed_cam_filters(primary_hand.palm_pos_cam_m, primary_hand.palm_rot_cam, t_filt)
            p_cam_filt = primary_hand.palm_pos_cam_m.copy()
            r_cam_filt = primary_hand.palm_rot_cam.copy()
            r_wc = self.get_world_cam_matrix()
            p_user_w = r_wc @ p_cam_filt
            r_user_w = r_wc @ r_cam_filt
            self._anchor_user_pos_w = p_user_w.copy()
            self._anchor_user_rot_w = r_user_w.copy()
            self._anchor_robot_pos = self.current_pos.copy()
            self._anchor_z_trim_m = self.z_trim_m
            self._anchor_robot_rot = self._normalize_init_rot(self.current_rot)
            self._was_engaged = True
            self._need_reanchor = False
        else:
            # Noise & spike protection -> running average -> anisotropic One-Euro filter
            p_guarded = self.spike_guard.filter(primary_hand.palm_pos_cam_m, t_filt)
            p_avg = self.pos_avg_filter.filter(p_guarded)
            p_cam_filt = self.pos_cam_filter.filter(p_avg, t_filt)

            r_guarded = self._guard_rotation_jump(primary_hand.palm_rot_cam, t_filt)
            r_avg = self.rot_avg_filter.filter(r_guarded)
            r_cam_filt = self.rot_cam_filter.filter(r_avg, t_filt)

            r_wc = self.get_world_cam_matrix()
            p_user_w = r_wc @ p_cam_filt
            r_user_w = r_wc @ r_cam_filt

        self._last_filtered_user_cam = p_cam_filt.copy()

        # Relative world translation with camera-axis-appropriate scaling
        dp_user = p_user_w - self._anchor_user_pos_w
        if self.cfg.camera_preset == "front":
            # In front mode, X_world is monocular depth and Y/Z are image plane
            scale_vec = np.array([self.cfg.gain_z, self.cfg.gain_xy, self.cfg.gain_xy], dtype=np.float64)
        else:
            # In overhead mode, XY_world is image plane and Z_world is monocular depth
            scale_vec = np.array([self.cfg.gain_xy, self.cfg.gain_xy, self.cfg.gain_z], dtype=np.float64)

        tgt_pos = self._anchor_robot_pos + scale_vec * dp_user
        tgt_pos[2] += (self.z_trim_m - self._anchor_z_trim_m)
        tgt_pos = np.clip(tgt_pos, self.ws_min, self.ws_max)

        # Relative world orientation
        r_rel = r_user_w @ self._anchor_user_rot_w.T
        yaw_deg = 0.0
        if self.cfg.orientation_mode == "topdown_yaw":
            # Exact SO(3)->SO(2) Procrustes projection around World Z
            raw_yaw = math.atan2(r_rel[1, 0] - r_rel[0, 1], r_rel[0, 0] + r_rel[1, 1])
            lim = math.radians(self.cfg.yaw_limit_deg)
            clamped_yaw = float(np.clip(raw_yaw * self.cfg.yaw_scale, -lim, lim))
            yaw_deg = math.degrees(clamped_yaw)
            tgt_rot = _rot_z(clamped_yaw) @ self._anchor_robot_rot
        else:
            rotvec = Rotation.from_matrix(r_rel).as_rotvec()
            scaled_rv = np.array([
                rotvec[0] * self.cfg.tilt_scale,
                rotvec[1] * self.cfg.tilt_scale,
                rotvec[2] * self.cfg.yaw_scale,
            ], dtype=np.float64)
            tgt_rot = Rotation.from_rotvec(scaled_rv).as_matrix() @ self._anchor_robot_rot

        self.current_pos = tgt_pos
        self.current_rot = tgt_rot
        return WorkspaceTarget(
            pos_world=tgt_pos.copy(),
            rot_world=tgt_rot.copy(),
            engaged=True,
            clutch_reason="ACTIVE",
            z_trim_m=self.z_trim_m,
            yaw_offset_deg=yaw_deg,
            calib_remaining_s=0.0,
            calib_progress=1.0,
        )


class ShadowHandRetargeter:
    """
    Anatomical 3D bone-angle retargeter mapping MediaPipe `hand_world_landmarks` (21x3)
    to 18-DoF Shadow Dexterous Hand actuators and 6-DoF synergy vectors.
    """

    # Finger landmark index tuples: (mcp, pip, dip, tip) and natural resting radial fan angle (rad)
    FINGER_SPECS = [
        ("FF", (5, 6, 7, 8), +0.10, -1.0, 5),     # FFJ4 axis 0 -1 0 -> negate lateral angle
        ("MF", (9, 10, 11, 12), 0.00, -1.0, 8),   # MFJ4 axis 0 -1 0
        ("RF", (13, 14, 15, 16), -0.07, +1.0, 11),# RFJ4 axis 0 +1 0
        ("LF", (17, 18, 19, 20), -0.18, +1.0, 15),# LFJ4 axis 0 +1 0
    ]

    def __init__(self, cfg: TeleopConfig):
        self.cfg = cfg
        self.avg_18d = RunningAverageFilter(window_size=cfg.smooth_window)
        self.filter_18d = OneEuroFilter(
            min_cutoff=cfg.hand_min_cutoff,
            beta=cfg.hand_beta,
            d_cutoff=cfg.d_cutoff,
        )
        hand_alpha = cfg.actuation_factor if cfg.hand_actuation_factor is None else cfg.hand_actuation_factor
        self.conditioner = JointActuationConditioner(
            actuation_factor=hand_alpha,
            window_size=cfg.joint_avg_window,
            max_joint_vel=cfg.max_finger_vel,
        )
        self._last_now_s: Optional[float] = None
        self.last_18d = np.zeros(18, dtype=np.float64)
        self.last_6d = np.zeros(6, dtype=np.float64)

    def set_actuation_factor(self, value: float) -> float:
        return self.conditioner.set_actuation_factor(value)

    def reset(self, hold_zero: bool = False, init_18d: Optional[np.ndarray] = None) -> None:
        self.avg_18d.reset()
        self.filter_18d.reset()
        self._last_now_s = None
        if init_18d is not None:
            seed = np.clip(np.asarray(init_18d, dtype=np.float64).reshape(18), SHADOW_CTRL_LOWER, SHADOW_CTRL_UPPER)
            self.last_18d = seed.copy()
            self.last_6d = self.map_18d_to_6d(seed)
            self.conditioner.reset(seed)
        else:
            self.last_18d.fill(0.0)
            self.last_6d.fill(0.0)
            if hold_zero:
                self.conditioner.reset(np.zeros(18, dtype=np.float64))
            else:
                self.conditioner.reset(None)

    @staticmethod
    def map_18d_to_6d(hand_18d: np.ndarray) -> np.ndarray:
        """Exact match to MuJoCoInterface._map18d_to_6d."""
        return np.array([
            hand_18d[0],   # rh_A_THJ5
            hand_18d[6],   # rh_A_FFJ3
            hand_18d[9],   # rh_A_MFJ3
            hand_18d[12],  # rh_A_RFJ3
            hand_18d[16],  # rh_A_LFJ3
            hand_18d[7],   # rh_A_FFJ0
        ], dtype=np.float64)

    def retarget(
        self,
        pose: Optional[TrackedHandPose],
        now_s: float,
        engaged: bool = True,
        dt: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not engaged or pose is None or (now_s - pose.timestamp_s) > self.cfg.staleness_timeout_s:
            self._last_now_s = float(now_s)
            return self.last_18d.copy(), self.last_6d.copy()

        if dt is None:
            if self._last_now_s is None:
                step_dt = 1.0 / max(self.cfg.control_hz, 1.0)
            else:
                step_dt = float(np.clip(float(now_s) - self._last_now_s, 1e-3, 0.05))
        else:
            step_dt = float(np.clip(dt, 1e-3, 0.05))
        self._last_now_s = float(now_s)

        w = pose.world_landmarks_m
        r_cam_palm = extract_palm_frame(w, handedness=pose.handedness)
        # Express all landmarks in local Shadow Hand rh_palm coordinates:
        # +X radial/thumb, +Y dorsal (-Y palm face), +Z distal fingers
        p_local = (w - w[0]) @ r_cam_palm

        raw_18d = np.zeros(18, dtype=np.float64)

        # --- 1. Four fingers (FF, MF, RF, LF) ---
        for name, (i_mcp, i_pip, i_dip, i_tip), rest_splay, j4_sign, idx_j4 in self.FINGER_SPECS:
            v_mc = p_local[i_mcp]
            v_prox = p_local[i_pip] - p_local[i_mcp]
            v_mid = p_local[i_dip] - p_local[i_pip]
            v_dist = p_local[i_tip] - p_local[i_dip]

            mcp_flex = _vec_angle(v_mc, v_prox)
            pip_flex = _vec_angle(v_prox, v_mid)
            dip_flex = _vec_angle(v_mid, v_dist)

            # Compensate natural flat-hand extension bias (~0.12 rad)
            mcp_cmd = float(np.clip((mcp_flex - 0.12) * 1.15, -0.20, 1.57))
            tendon_cmd = float(np.clip((pip_flex + dip_flex - 0.18) * 1.15, 0.0, 3.14))

            # Lateral splay damped out as finger curls past 60 deg to eliminate atan2 noise
            splay_weight = float(np.clip(math.cos(mcp_flex), 0.0, 1.0))
            lat_angle = math.atan2(v_prox[0], max(1e-3, v_prox[2]))
            j4_cmd = float(j4_sign * (lat_angle - rest_splay) * self.cfg.splay_gain * splay_weight)

            if name == "LF":
                # Index 14 is LFJ5 (metacarpal cupping), 15=LFJ4, 16=LFJ3, 17=LFJ0
                raw_18d[15] = j4_cmd
                raw_18d[16] = mcp_cmd
                raw_18d[17] = tendon_cmd
            else:
                raw_18d[idx_j4] = j4_cmd
                raw_18d[idx_j4 + 1] = mcp_cmd
                raw_18d[idx_j4 + 2] = tendon_cmd

        # --- 2. Thumb (THJ5..THJ1) ---
        v_th_mc = p_local[2] - p_local[1]
        v_th_prox = p_local[3] - p_local[2]
        v_th_dist = p_local[4] - p_local[3]
        v_th_span = p_local[3] - p_local[1]
        norm_span = max(float(np.linalg.norm(v_th_span)), 1e-5)
        u_th_span = v_th_span / norm_span

        # Opposition ratio: how much the thumb crosses into palm-facing -Y space vs open +X
        # Natural relaxed flat human thumb dips slightly (~0.15) palmward; opposing raises -Y > 0.65
        opp_ratio = float(np.clip((-u_th_span[1] - 0.16) / 0.54, 0.0, 1.0))
        thj5 = -0.75 * (1.0 - opp_ratio) + 0.72 * opp_ratio

        # Radial abduction angle away from index metacarpal
        v_idx_mc = p_local[5]
        rad_abd = _vec_angle(v_th_mc, v_idx_mc)
        thj4 = float(np.clip(0.30 + 0.75 * opp_ratio + 0.45 * max(0.0, rad_abd - 0.35), 0.0, 1.22))

        th_mcp_bend = _vec_angle(v_th_mc, v_th_prox)
        th_ip_bend = _vec_angle(v_th_prox, v_th_dist)
        thj3 = float(np.clip(0.18 * opp_ratio, -0.20, 0.20))
        thj2 = float(np.clip((th_mcp_bend - 0.12) * 1.1, -0.69, 0.69))
        thj1 = float(np.clip((th_ip_bend - 0.10) * 1.2, -0.26, 1.57))

        raw_18d[0:5] = [thj5, thj4, thj3, thj2, thj1]

        # Palmar cupping LFJ5 couples gently with pinky flexion & thumb opposition
        raw_18d[14] = float(np.clip(0.25 * opp_ratio + 0.15 * max(0.0, raw_18d[16]), 0.0, 0.78))

        # --- 3. Optional gentle precision-pinch assist ---
        if self.cfg.enable_pinch_assist and pose.pinch_distance_m < 0.045:
            pinch_w = float(np.clip((0.045 - pose.pinch_distance_m) / 0.025, 0.0, 1.0))
            raw_18d[0] = (1.0 - pinch_w) * raw_18d[0] + pinch_w * max(raw_18d[0], 0.52)
            raw_18d[1] = (1.0 - pinch_w) * raw_18d[1] + pinch_w * max(raw_18d[1], 0.98)
            raw_18d[4] = (1.0 - pinch_w) * raw_18d[4] + pinch_w * max(raw_18d[4], 0.48)
            raw_18d[6] = (1.0 - pinch_w) * raw_18d[6] + pinch_w * max(raw_18d[6], 0.72)
            raw_18d[7] = (1.0 - pinch_w) * raw_18d[7] + pinch_w * max(raw_18d[7], 1.15)

        raw_18d = np.clip(raw_18d, SHADOW_CTRL_LOWER, SHADOW_CTRL_UPPER)
        avg_18d = self.avg_18d.filter(raw_18d)
        filt_18d = self.filter_18d.filter(avg_18d, float(pose.timestamp_s))
        cmd_18d = self.conditioner.apply(filt_18d, step_dt)
        cmd_18d = np.clip(cmd_18d, SHADOW_CTRL_LOWER, SHADOW_CTRL_UPPER)

        self.last_18d = cmd_18d
        self.last_6d = self.map_18d_to_6d(cmd_18d)
        return self.last_18d.copy(), self.last_6d.copy()


class TeleopIKSolver:
    """
    Continuous warm-started 60 Hz 6-DoF Damped Least-Squares IK controller for the
    7-DoF Franka Panda arm targeting `grasp_site` position and `rh_palm` orientation.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        cfg: TeleopConfig,
        init_qpos: Optional[np.ndarray] = None,
        nullspace_ref: Optional[np.ndarray] = None,
    ):
        self.model = model
        self.cfg = cfg
        self.grasp_site_id = self.model.site("grasp_site").id
        self.palm_body_id = self.model.body("rh_palm").id

        self.arm_joint_ids = np.array([self.model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])
        self.arm_lower = self.model.jnt_range[:7, 0].copy()
        self.arm_upper = self.model.jnt_range[:7, 1].copy()

        self._ik_data = mujoco.MjData(self.model)
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self._eye6 = np.eye(6, dtype=np.float64)
        self._eye7 = np.eye(7, dtype=np.float64)

        self.q_cmd = (
            FRANKA_HOME.copy()
            if init_qpos is None
            else np.clip(np.asarray(init_qpos, dtype=np.float64), self.arm_lower, self.arm_upper)
        )
        self.nullspace_ref = (
            FRANKA_REF_CENTER.copy()
            if nullspace_ref is None
            else np.clip(np.asarray(nullspace_ref, dtype=np.float64), self.arm_lower, self.arm_upper)
        )
        self.joint_conditioner = JointActuationConditioner(
            actuation_factor=cfg.actuation_factor,
            window_size=cfg.joint_avg_window,
            max_joint_vel=cfg.max_joint_vel,
            init_value=self.q_cmd,
        )

        self.last_pos_err_m = 0.0
        self.last_rot_err_rad = 0.0

    def set_actuation_factor(self, value: float) -> float:
        return self.joint_conditioner.set_actuation_factor(value)

    def set_nullspace_ref(self, ref_qpos_7d: np.ndarray) -> None:
        self.nullspace_ref = np.clip(np.asarray(ref_qpos_7d, dtype=np.float64), self.arm_lower, self.arm_upper)

    def reset(self, qpos_7d: np.ndarray, nullspace_ref: Optional[np.ndarray] = None) -> None:
        self.q_cmd = np.clip(np.asarray(qpos_7d, dtype=np.float64), self.arm_lower, self.arm_upper)
        if nullspace_ref is not None:
            self.set_nullspace_ref(nullspace_ref)
        self.joint_conditioner.reset(self.q_cmd)
        self.last_pos_err_m = 0.0
        self.last_rot_err_rad = 0.0

    def get_ee_pose(self, qpos_7d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self._ik_data.qpos[self.arm_joint_ids] = np.asarray(qpos_7d, dtype=np.float64)
        mujoco.mj_forward(self.model, self._ik_data)
        pos = self._ik_data.site_xpos[self.grasp_site_id].copy()
        rot = self._ik_data.xmat[self.palm_body_id].reshape(3, 3).copy()
        return pos, rot

    def solve_static_pose(
        self,
        goal_pos: np.ndarray,
        goal_rot: np.ndarray,
        seed_q: Optional[np.ndarray] = None,
        max_iters: int = 160,
    ) -> np.ndarray:
        """Offline/startup IK helper (used e.g. to compute level ready hover pose cleanly)."""
        q = (FRANKA_REF_CENTER.copy() if seed_q is None else seed_q.copy()).astype(np.float64)
        self._ik_data.qpos[self.arm_joint_ids] = q

        for _ in range(max_iters):
            mujoco.mj_forward(self.model, self._ik_data)
            err_p = goal_pos - self._ik_data.site_xpos[self.grasp_site_id]
            curr_mat = self._ik_data.xmat[self.palm_body_id].reshape(3, 3)
            err_r = 0.5 * (
                np.cross(curr_mat[:, 0], goal_rot[:, 0])
                + np.cross(curr_mat[:, 1], goal_rot[:, 1])
                + np.cross(curr_mat[:, 2], goal_rot[:, 2])
            )
            if np.linalg.norm(err_p) < 1e-3 and np.linalg.norm(err_r) < 1e-2:
                break

            mujoco.mj_jacSite(self.model, self._ik_data, self._jacp, self._jacr, self.grasp_site_id)
            rw = self.cfg.ik_rot_weight
            J = np.vstack([self._jacp[:, :7], rw * self._jacr[:, :7]])
            err = np.concatenate([err_p, rw * err_r])

            dq_null = 0.08 * (FRANKA_REF_CENTER - self._ik_data.qpos[self.arm_joint_ids])
            JJT = J @ J.T + 1e-2 * self._eye6
            dq = J.T @ np.linalg.solve(JJT, err) + (self._eye7 - J.T @ np.linalg.solve(JJT, J)) @ dq_null
            q = np.clip(self._ik_data.qpos[self.arm_joint_ids] + 0.5 * dq, self.arm_lower, self.arm_upper)
            self._ik_data.qpos[self.arm_joint_ids] = q

        return q.copy()

    def step(
        self,
        goal_pos: np.ndarray,
        goal_rot: np.ndarray,
        measured_qpos: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Executes incremental warm-started DLS IK + singularity damping + slew clamp."""
        # Prevent virtual IK drift if physical obstacle blocks arm (> 0.35 rad divergence)
        if float(np.linalg.norm(measured_qpos - self.q_cmd)) > 0.35:
            self.q_cmd = 0.90 * self.q_cmd + 0.10 * np.asarray(measured_qpos, dtype=np.float64)

        q = self.q_cmd.copy()
        self._ik_data.qpos[self.arm_joint_ids] = q

        rw = self.cfg.ik_rot_weight
        err_p = np.zeros(3, dtype=np.float64)
        err_r = np.zeros(3, dtype=np.float64)

        for _ in range(self.cfg.ik_iterations):
            mujoco.mj_forward(self.model, self._ik_data)
            err_p = goal_pos - self._ik_data.site_xpos[self.grasp_site_id]
            curr_mat = self._ik_data.xmat[self.palm_body_id].reshape(3, 3)
            err_r = 0.5 * (
                np.cross(curr_mat[:, 0], goal_rot[:, 0])
                + np.cross(curr_mat[:, 1], goal_rot[:, 1])
                + np.cross(curr_mat[:, 2], goal_rot[:, 2])
            )
            if np.linalg.norm(err_p) < 8e-4 and np.linalg.norm(err_r) < 5e-3:
                break

            mujoco.mj_jacSite(self.model, self._ik_data, self._jacp, self._jacr, self.grasp_site_id)
            J = np.vstack([self._jacp[:, :7], rw * self._jacr[:, :7]])
            err = np.concatenate([err_p, rw * err_r])

            # Manipulability-adaptive damping near kinematic singularities
            s_vals = np.linalg.svd(J, compute_uv=False)
            s_min = float(s_vals[-1])
            s_thresh = 0.08
            damp_sq = 1e-2
            if s_min < s_thresh:
                ratio = (s_thresh - s_min) / s_thresh
                damp_sq += 0.18 * (ratio * ratio)

            # Nullspace posture pull + joint limit avoidance buffer (inner 5% margin)
            q_curr = self._ik_data.qpos[self.arm_joint_ids]
            span = self.arm_upper - self.arm_lower
            margin = 0.05 * span
            lim_push = np.zeros(7, dtype=np.float64)
            low_dist = (self.arm_lower + margin) - q_curr
            high_dist = q_curr - (self.arm_upper - margin)
            lim_push[low_dist > 0] += 0.5 * low_dist[low_dist > 0]
            lim_push[high_dist > 0] -= 0.5 * high_dist[high_dist > 0]

            dq_null = 0.08 * (self.nullspace_ref - q_curr) + lim_push

            JJT = J @ J.T + damp_sq * self._eye6
            J_pinv = J.T @ np.linalg.inv(JJT)
            dq = J_pinv @ err + (self._eye7 - J_pinv @ J) @ dq_null

            q = np.clip(q_curr + 0.55 * dq, self.arm_lower, self.arm_upper)
            self._ik_data.qpos[self.arm_joint_ids] = q

        self.last_pos_err_m = float(np.linalg.norm(err_p))
        self.last_rot_err_rad = float(np.linalg.norm(err_r))

        safe_q = self.joint_conditioner.apply(q, dt)
        safe_q = np.clip(safe_q, self.arm_lower, self.arm_upper)
        self.q_cmd = safe_q.copy()
        return safe_q
