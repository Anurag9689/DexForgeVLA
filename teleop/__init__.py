"""
DexGraspVLA Real-Time Vision Teleoperation Package.

Provides low-latency MediaPipe hand tracking, monocular 3D palm PnP depth recovery,
anisotropic One-Euro filtering, workspace clutching/calibration, singularity-safe
60 Hz DLS IK for the Franka Emika Panda, 18-DoF Shadow Dexterous Hand retargeting,
and ConvertDatasetToZarr-compatible HDF5 episode recording.
"""

from dataclasses import dataclass, field, asdict
from typing import Tuple, Optional, Sequence
import json
import os
import re
import numpy as np
import yaml

# Exact actuator ctrlrange bounds matching franka_shadow_scene.xml
FRANKA_ACT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
FRANKA_ACT_UPPER = np.array([ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973], dtype=np.float64)

SHADOW_ACT_LOWER = np.array([
    -1.0472, 0.0, -0.20944, -0.698132, -0.261799,
    -0.349066, -0.261799, 0.0,
    -0.349066, -0.261799, 0.0,
    -0.349066, -0.261799, 0.0,
    0.0, -0.349066, -0.261799, 0.0,
], dtype=np.float64)

SHADOW_ACT_UPPER = np.array([
    1.0472, 1.22173, 0.20944, 0.698132, 1.5708,
    0.349066, 1.5708, 3.1415,
    0.349066, 1.5708, 3.1415,
    0.349066, 1.5708, 3.1415,
    0.785398, 0.349066, 1.5708, 3.1415,
], dtype=np.float64)

ARM_ACTUATOR_LABELS = [
    ("actuator1", "Shoulder Pan (yaw)"),
    ("actuator2", "Shoulder Lift (pitch)"),
    ("actuator3", "Upper-Arm Roll"),
    ("actuator4", "Elbow Flex (negative bends)"),
    ("actuator5", "Forearm Roll"),
    ("actuator6", "Wrist Pitch"),
    ("actuator7", "Wrist Flange Roll"),
]

# Active 3-DOF Head Camera Gimbal (Z-Pan -> Y-Tilt -> X-Roll) matching franka_shadow_scene.xml
HEAD_CAM_JOINT_NAMES = ("head_pan_z", "head_tilt_y", "head_roll_x")
HEAD_CAM_ACTUATOR_NAMES = ("head_A_pan_z", "head_A_tilt_y", "head_A_roll_x")
HEAD_CAM_ACT_LOWER = np.array([-1.4835, -0.9599, -0.2618], dtype=np.float64)
HEAD_CAM_ACT_UPPER = np.array([ 1.4835,  0.3491,  0.2618], dtype=np.float64)
HEAD_CAM_NEUTRAL_PITCH_DOWN_RAD = 1.175864
HEAD_CAM_RESOLUTION = (1280, 720)
WRIST_CAM_RESOLUTION = (640, 480)

# Expanded Workbench (1.40m x 1.60m), Recessed Bin, Franka Spawn Envelope & Shadow Hand Grasp Limits
WORKBENCH_X_MIN = -0.50
WORKBENCH_X_MAX = 0.90
WORKBENCH_Y_MIN = -0.80
WORKBENCH_Y_MAX = 0.80
WORKBENCH_TABLE_Z = 0.0125
BIN_X_RANGE = (-0.25, 0.00)
BIN_Y_RANGE = (-0.25, 0.25)
BIN_FLOOR_Z = -0.060
FRANKA_REACH_SPAWN_X = (0.08, 0.50)
FRANKA_REACH_SPAWN_Y = (-0.42, 0.36)
SHADOW_HAND_MAX_GRASP_WIDTH_M = 0.088
SHADOW_HAND_MAX_PART_WIDTH_M = 0.072


@dataclass
class TeleopConfig:
    """Configuration parameters for vision-based teleoperation."""

    # Video input & tracking
    camera_source: str = "http://192.168.1.43:8080/video"
    model_path: str = "models/hand_landmarker.task"
    primary_hand: str = "Right"          # "Right" or "Left"
    clutch_hand: str = "Left"            # Secondary hand for optional pinch/fist clutch
    inference_width: int = 640
    camera_fov_deg: float = 62.0         # Estimated horizontal FOV for solvePnP intrinsics
    mirror_display: bool = False         # Mirrors HUD webcam display only (never MediaPipe input)
    staleness_timeout_s: float = 0.18    # Freeze robot gently if hand temporarily occluded

    # Coordinate mapping & orientation modes
    camera_preset: str = "overhead"      # "overhead" or "front"
    orientation_mode: str = "topdown_yaw"  # "topdown_yaw" or "full_6dof"
    gain_xy: float = 1.50                # Desk motion -> tabletop reach multiplier
    gain_z: float = 1.25                 # PnP vertical height multiplier
    yaw_scale: float = 1.0               # Wrist yaw sensitivity
    tilt_scale: float = 0.70             # Roll/Pitch sensitivity in full_6dof mode
    yaw_limit_deg: float = 105.0         # Max yaw deviation in topdown_yaw mode

    # Startup / re-entry calibration settle timer
    calib_delay_s: float = 3.0           # Seconds after right-hand detection before robot syncs
    calib_avg_window_s: float = 0.6      # Final settle averaging window before sync
    reentry_calib_threshold_s: float = 2.0  # Re-trigger settle timer if hand lost > threshold (0=off)

    # Smooth actuation & noise / spike protection
    actuation_factor: float = 0.35       # Master blend [0.02..1.0] from targets -> robot joint actuation
    hand_actuation_factor: Optional[float] = None  # Optional override for Shadow Hand fingers
    smooth_window: int = 5               # Running-average window (frames) on raw detected hand pose/angles
    joint_avg_window: int = 4            # Running-average window (ticks) on target joint states
    deadband_mm: float = 2.5             # Spatial tremor deadband in mm
    max_hand_speed_mps: float = 0.45     # Clamp sudden camera-space hand jumps (m/s)
    outlier_jump_m: float = 0.14         # Single-frame outlier teleport threshold (m)
    max_rot_speed_rad_s: float = 4.5     # Clamp sudden orientation flip spikes (rad/s)
    max_joint_vel: float = 1.8           # Max arm joint actuation velocity (rad/s)
    max_finger_vel: float = 3.5          # Max finger actuation velocity (rad/s)

    # Safety workspace bounds (meters, around workbench_base4 + drop bin)
    workspace_min: Tuple[float, float, float] = (-0.28, -0.36, 0.025)
    workspace_max: Tuple[float, float, float] = (0.46, 0.36, 0.50)

    # Anisotropic One-Euro filter tuning
    pos_xy_min_cutoff: float = 1.4
    pos_xy_beta: float = 0.04
    pos_z_min_cutoff: float = 0.7
    pos_z_beta: float = 0.02
    rot_min_cutoff: float = 1.2
    rot_beta: float = 0.025
    hand_min_cutoff: float = 1.8
    hand_beta: float = 0.05
    d_cutoff: float = 1.0

    # Hand retargeting
    splay_gain: float = 0.6
    enable_pinch_assist: bool = True
    enable_left_hand_clutch: bool = True

    # IK & MuJoCo simulation stepping
    control_hz: float = 60.0
    substeps_per_tick: int = 8           # 8 * 0.002s = 16ms (~62.5 Hz sim time)
    ik_iterations: int = 10
    ik_max_joint_vel: float = 1.8        # Kept for backwards compat; mirrors max_joint_vel
    ik_rot_weight: float = 0.45

    # Recording & calibration / initial actuator persistence
    record_dir: str = "data/teleop_dataset"
    record_hz: int = 20
    record_depth: bool = True
    chunk_horizon: int = 16
    calibration_path: str = "config/teleop_calibration.yaml"
    init_pose_path: str = "config/teleop_init_pose.yaml"
    preserve_init_arm_posture: bool = True

    # Saved calibration offsets (populated by [C] calibration)
    calibrated_z_offset_m: float = 0.0
    calibrated_neutral_depth_m: Optional[float] = None

    def save_calibration(self, path: Optional[str] = None) -> str:
        target = path or self.calibration_path
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        payload = {
            "camera_preset": self.camera_preset,
            "orientation_mode": self.orientation_mode,
            "gain_xy": float(self.gain_xy),
            "gain_z": float(self.gain_z),
            "calibrated_z_offset_m": float(self.calibrated_z_offset_m),
            "calibrated_neutral_depth_m": (
                None if self.calibrated_neutral_depth_m is None else float(self.calibrated_neutral_depth_m)
            ),
        }
        with open(target, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False)
        return target

    def load_calibration(self, path: Optional[str] = None) -> bool:
        target = path or self.calibration_path
        if not target or not os.path.exists(target):
            return False
        with open(target, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if "camera_preset" in data:
            self.camera_preset = str(data["camera_preset"])
        if "orientation_mode" in data:
            self.orientation_mode = str(data["orientation_mode"])
        if "gain_xy" in data:
            self.gain_xy = float(data["gain_xy"])
        if "gain_z" in data:
            self.gain_z = float(data["gain_z"])
        if "calibrated_z_offset_m" in data:
            self.calibrated_z_offset_m = float(data["calibrated_z_offset_m"])
        if "calibrated_neutral_depth_m" in data and data["calibrated_neutral_depth_m"] is not None:
            self.calibrated_neutral_depth_m = float(data["calibrated_neutral_depth_m"])
        return True

    def to_dict(self) -> dict:
        return asdict(self)


def _split_and_clamp_actuators(
    arm_vals: Sequence[float],
    hand_vals: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    arm = np.asarray(arm_vals, dtype=np.float64).reshape(-1)
    if arm.shape != (7,):
        raise ValueError(f"Expected 7 arm actuator values, got shape {arm.shape}.")
    if not np.all(np.isfinite(arm)):
        raise ValueError("Arm actuator values must be finite numbers.")
    arm_clamped = np.clip(arm, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
    if not np.allclose(arm, arm_clamped, atol=1e-6):
        print(f"[InitPose] Notice: clamped arm actuators to XML bounds -> {np.round(arm_clamped, 4).tolist()}")

    if hand_vals is None:
        hand_clamped = np.zeros(18, dtype=np.float64)
    else:
        hand = np.asarray(hand_vals, dtype=np.float64).reshape(-1)
        if hand.shape != (18,):
            raise ValueError(f"Expected 18 hand actuator values, got shape {hand.shape}.")
        if not np.all(np.isfinite(hand)):
            raise ValueError("Hand actuator values must be finite numbers.")
        hand_clamped = np.clip(hand, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
        if not np.allclose(hand, hand_clamped, atol=1e-6):
            print("[InitPose] Notice: clamped one or more hand actuators to XML bounds.")
    return arm_clamped, hand_clamped


def parse_actuator_array_text(text: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parses a 7-element (arm) or 25-element (arm+hand) numeric array from text / YAML / JSON."""
    cleaned_lines = [line.split("#", 1)[0] for line in str(text).splitlines()]
    cleaned = "\n".join(cleaned_lines).strip()
    if not cleaned:
        raise ValueError("Empty actuator array text.")
    tokens = [tok for tok in re.split(r"[\s,;:\[\]\(\)]+", cleaned) if tok]
    vals = np.array([float(t) for t in tokens], dtype=np.float64)
    if vals.size == 7:
        return _split_and_clamp_actuators(vals, None)
    if vals.size == 25:
        return _split_and_clamp_actuators(vals[:7], vals[7:])
    raise ValueError(f"Expected 7 (arm) or 25 (arm+hand) numbers, parsed {vals.size}.")


def load_initial_actuators(
    path: str,
    ignore_enabled_flag: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray, bool]]:
    """
    Loads custom initial joint actuator targets from YAML, JSON, .npy, or .txt.

    Supports:
      - Dict YAML/JSON: `arm_actuators` (7), optional `hand_actuators` (18),
        or flat `actuators` / `ctrl` (7 or 25), plus `enabled` and `preserve_arm_posture`.
      - Flat list / .npy / .txt of 7 (arm) or 25 (7 arm + 18 hand) numbers.

    Returns `(arm_7d, hand_18d, preserve_arm_posture)` or `None` if disabled/missing.
    """
    if not path or not os.path.exists(path):
        return None

    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.asarray(np.load(path), dtype=np.float64).reshape(-1)
        if arr.size == 7:
            arm, hand = _split_and_clamp_actuators(arr, None)
            return arm, hand, True
        if arr.size == 25:
            arm, hand = _split_and_clamp_actuators(arr[:7], arr[7:])
            return arm, hand, True
        raise ValueError(f"{path}: expected 7 or 25 elements in .npy array, got {arr.size}.")

    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    data = None
    if ext == ".json":
        data = json.loads(raw_text)
    elif ext in (".yaml", ".yml"):
        data = yaml.safe_load(raw_text)
    else:
        try:
            data = yaml.safe_load(raw_text)
        except Exception:
            data = None

    if isinstance(data, list):
        vals = np.asarray(data, dtype=np.float64).reshape(-1)
        if vals.size == 7:
            arm, hand = _split_and_clamp_actuators(vals, None)
            return arm, hand, True
        if vals.size == 25:
            arm, hand = _split_and_clamp_actuators(vals[:7], vals[7:])
            return arm, hand, True
        raise ValueError(f"{path}: expected 7 or 25 elements in list, got {vals.size}.")

    if isinstance(data, dict):
        if not ignore_enabled_flag and data.get("enabled") is False:
            return None
        preserve = bool(data.get("preserve_arm_posture", True))
        if "actuators" in data or "ctrl" in data:
            flat = np.asarray(data.get("actuators", data.get("ctrl")), dtype=np.float64).reshape(-1)
            if flat.size == 25:
                arm, hand = _split_and_clamp_actuators(flat[:7], flat[7:])
                return arm, hand, preserve
            if flat.size == 7:
                hand_opt = data.get("hand_actuators", data.get("hand"))
                arm, hand = _split_and_clamp_actuators(flat, hand_opt)
                return arm, hand, preserve
            raise ValueError(f"{path}: 'actuators'/'ctrl' must have 7 or 25 values, got {flat.size}.")
        arm_raw = data.get("arm_actuators", data.get("arm"))
        if arm_raw is None:
            raise ValueError(f"{path}: missing 'arm_actuators' or 'actuators' key.")
        hand_raw = data.get("hand_actuators", data.get("hand"))
        arm, hand = _split_and_clamp_actuators(arm_raw, hand_raw)
        return arm, hand, preserve

    arm, hand = parse_actuator_array_text(raw_text)
    return arm, hand, True


def save_initial_actuators(
    path: str,
    arm_7d: Sequence[float],
    hand_18d: Optional[Sequence[float]] = None,
    preserve_arm_posture: bool = True,
    enabled: bool = True,
) -> str:
    """Writes human-readable, annotated initial actuator values to YAML (or JSON)."""
    arm, hand = _split_and_clamp_actuators(arm_7d, hand_18d)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        payload = {
            "enabled": bool(enabled),
            "preserve_arm_posture": bool(preserve_arm_posture),
            "arm_actuators": [round(float(v), 5) for v in arm],
            "hand_actuators": [round(float(v), 5) for v in hand],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path

    lines = [
        "# Initial Joint Actuator Configuration for DexGraspVLA Vision Teleoperation",
        "# Edit `arm_actuators` (or run `python teleop_control.py --tune_pose` or press [P] in teleop)",
        "# to match your seated right-arm configuration before countdown sync locks in.",
        "",
        f"enabled: {'true' if enabled else 'false'}",
        f"preserve_arm_posture: {'true' if preserve_arm_posture else 'false'}  # Keep IK elbow/shoulder close to this arm posture",
        "",
        "# 7 Franka Panda Arm Actuators (radians) matching franka_shadow_scene.xml:",
        "arm_actuators:",
    ]
    for i, ((act_name, desc), val) in enumerate(zip(ARM_ACTUATOR_LABELS, arm)):
        lo, hi = FRANKA_ACT_LOWER[i], FRANKA_ACT_UPPER[i]
        lines.append(f"  - {float(val):+.4f}   # {act_name}: {desc} [{lo:+.4f}, {hi:+.4f}]")
    lines.extend([
        "",
        "# 18 Shadow Dexterous Hand Actuators (optional; default 0.0 = open hand):",
        "# Order: THJ5..1 (5), FFJ4,FFJ3,FFJ0 (3), MFJ4,MFJ3,MFJ0 (3), RFJ4,RFJ3,RFJ0 (3), LFJ5,LFJ4,LFJ3,LFJ0 (4)",
        "hand_actuators: [" + ", ".join(f"{float(v):.4f}" for v in hand) + "]",
        "",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


from teleop.filters import (
    JointActuationConditioner,
    OneEuroFilter,
    RotationOneEuroFilter,
    RotationRunningAverageFilter,
    RunningAverageFilter,
    SlewRateLimiter,
    SpikeGuard3D,
)
from teleop.hand_tracker import (
    CameraStream,
    PalmPnPEstimator,
    TrackedHandPose,
    TrackedHandsPacket,
    HandTrackerWorker,
    SyntheticHandSource,
    extract_palm_frame,
)
from teleop.retargeting import (
    WorkspaceMapper,
    WorkspaceTarget,
    ShadowHandRetargeter,
    TeleopIKSolver,
)
from teleop.recorder import TeleopDatasetRecorder

__all__ = [
    "TeleopConfig",
    "FRANKA_ACT_LOWER",
    "FRANKA_ACT_UPPER",
    "SHADOW_ACT_LOWER",
    "SHADOW_ACT_UPPER",
    "ARM_ACTUATOR_LABELS",
    "HEAD_CAM_JOINT_NAMES",
    "HEAD_CAM_ACTUATOR_NAMES",
    "HEAD_CAM_ACT_LOWER",
    "HEAD_CAM_ACT_UPPER",
    "HEAD_CAM_NEUTRAL_PITCH_DOWN_RAD",
    "HEAD_CAM_RESOLUTION",
    "WRIST_CAM_RESOLUTION",
    "parse_actuator_array_text",
    "load_initial_actuators",
    "save_initial_actuators",
    "OneEuroFilter",
    "RotationOneEuroFilter",
    "SlewRateLimiter",
    "RunningAverageFilter",
    "RotationRunningAverageFilter",
    "SpikeGuard3D",
    "JointActuationConditioner",
    "CameraStream",
    "PalmPnPEstimator",
    "TrackedHandPose",
    "TrackedHandsPacket",
    "HandTrackerWorker",
    "SyntheticHandSource",
    "extract_palm_frame",
    "WorkspaceMapper",
    "WorkspaceTarget",
    "ShadowHandRetargeter",
    "TeleopIKSolver",
    "TeleopDatasetRecorder",
]
