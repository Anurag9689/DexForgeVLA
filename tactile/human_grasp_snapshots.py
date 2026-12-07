"""
Canonical Human-Like Grasp Snapshot Schema, Eigengrasp Synergies, Webcam Retargeting
Bridge, Fast SDF Surface Micro-Snap, and JSON Library (`assets/human_grasp_snapshots/`).

Enables:
  1. Interactive human-like skeleton hand snapshot authoring (via 6 eigengrasp sliders +
     6-DoF relative wrist pose OR live webcam 21-keypoint MediaPipe skeleton freeze).
  2. Analytical SE(3) + OBB shape-normalized transfer of human grasps across unseen
     USDCraft / procedural objects, rigid or deformable (`<flexcomp>`).
  3. Zero-shot snapshot-prior seeding inside `PhysicsGraspSynthesizer`.
  4. DemoGen trajectory multiplication into 28-DoF `TinyTactVLA v2` HDF5 episodes.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from tactile.gpu_object_sdf import GPUSceneSDF
from tactile.gpu_robot_kinematics import ANCHOR_DIGIT_IDX_NP, DIGIT_NAMES, GPURobotKinematics
from tactile.object_surface_model import ObjectPhysicsModel, _normalize
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER, TeleopConfig
from teleop.hand_tracker import TrackedHandPose
from teleop.retargeting import ShadowHandRetargeter


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SNAPSHOT_DIR = os.environ.get("DEXFORGEVLA_SNAPSHOT_DIR") or os.path.join(
    _REPO_ROOT, "assets", "human_grasp_snapshots"
)

ARCHETYPE_NAMES: Tuple[str, ...] = (
    "precision_pinch",
    "tripod_pinch",
    "power_wrap",
    "lateral_key",
    "cloth_edge_pinch",
    "handle_hook",
)

FRANKA_JOINT_LABELS: Tuple[str, ...] = (
    "J1 Pan",
    "J2 Lift",
    "J3 ArmRoll",
    "J4 Elbow",
    "J5 ForeRoll",
    "J6 WristPit",
    "J7 Flange",
)

SHADOW_JOINT_LABELS_BY_DIGIT: Dict[str, List[Tuple[int, str]]] = {
    "TH": [(0, "THJ5 Opp"), (1, "THJ4 Abd"), (2, "THJ3 Hub"), (3, "THJ2 MCP"), (4, "THJ1 Tip")],
    "FF": [(5, "FFJ4 Splay"), (6, "FFJ3 MCP"), (7, "FFJ0 Curl")],
    "MF": [(8, "MFJ4 Splay"), (9, "MFJ3 MCP"), (10, "MFJ0 Curl")],
    "RF": [(11, "RFJ4 Splay"), (12, "RFJ3 MCP"), (13, "RFJ0 Curl")],
    "LF": [(14, "LFJ5 Cup"), (15, "LFJ4 Splay"), (16, "LFJ3 MCP"), (17, "LFJ0 Curl")],
}

_FRANKA_HOME_DEFAULT = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)

# Canonical top-down Shadow `rh_palm` orientation:
#   +X_palm = [0, 1, 0] (radial/thumb toward +Y_world)
#   +Y_palm = [0, 0, 1] (dorsal up => -Y_palm palmar face points -Z down onto table/object)
#   +Z_palm = [1, 0, 0] (fingers point +X away from robot base)
R_PALM_TOP_DOWN = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)

_SYNERGY_DEFAULTS: Dict[str, float] = {
    "aperture": 0.45,
    "pinch_flex": 0.78,
    "power_curl": 0.15,
    "thumb_opp": 0.85,
    "finger_spread": 0.0,
    "scoop_tilt": 0.0,
}

# Digit actuator mapping for per-digit surface contact line search
_DIGIT_FLEX_SLICE: Dict[int, Tuple[int, ...]] = {
    0: (0, 1, 3, 4),      # TH: opposition + MCP/IP flexion
    1: (6, 7),            # FF: MCP + PIP/DIP tendon
    2: (9, 10),           # MF: MCP + PIP/DIP tendon
    3: (12, 13),          # RF: MCP + PIP/DIP tendon
    4: (14, 16, 17),      # LF: cup + MCP + PIP/DIP tendon
}

ARCHETYPE_PRESETS: Dict[str, Dict[str, object]] = {
    "precision_pinch": {
        "name": "Precision Pinch (TH+FF+MF)",
        "description": "Thumb-index-middle precision fingertip pinch from above.",
        "rel_xyz_ui": [-0.098, -0.012, 0.088],
        "rel_rpy_deg_ui": [0.0, 22.0, 0.0],
        "local_anchor_palm": [0.012, -0.042, 0.126],
        "synergies": {
            "aperture": 0.45,
            "pinch_flex": 0.78,
            "power_curl": 0.15,
            "thumb_opp": 0.85,
            "finger_spread": 0.0,
            "scoop_tilt": 0.10,
        },
        "active_digits": ["TH", "FF", "MF"],
        "engagement_level": "3f_tripod",
        "physics_type": "rigid",
        "obb_half": [0.035, 0.035, 0.030],
    },
    "tripod_pinch": {
        "name": "Tripod Pinch (Pens / Rods / Utensils)",
        "description": "Balanced 3-digit tripod opposing across slender axes.",
        "rel_xyz_ui": [-0.095, -0.012, 0.088],
        "rel_rpy_deg_ui": [0.0, 24.0, 0.0],
        "local_anchor_palm": [0.012, -0.042, 0.124],
        "synergies": {
            "aperture": 0.45,
            "pinch_flex": 0.85,
            "power_curl": 0.25,
            "thumb_opp": 0.90,
            "finger_spread": -0.08,
            "scoop_tilt": 0.35,
        },
        "active_digits": ["TH", "FF", "MF"],
        "engagement_level": "3f_tripod",
        "physics_type": "rigid",
        "obb_half": [0.075, 0.015, 0.012],
    },
    "power_wrap": {
        "name": "Power Wrap (5-Finger Enveloping)",
        "description": "Palmar + 5-digit enveloping cylinder/box wrap.",
        "rel_xyz_ui": [-0.068, -0.004, 0.068],
        "rel_rpy_deg_ui": [0.0, 22.0, 0.0],
        "local_anchor_palm": [0.004, -0.036, 0.090],
        "synergies": {
            "aperture": 0.55,
            "pinch_flex": 0.35,
            "power_curl": 0.88,
            "thumb_opp": 0.82,
            "finger_spread": 0.05,
            "scoop_tilt": 0.0,
        },
        "active_digits": ["TH", "FF", "MF", "RF", "LF"],
        "engagement_level": "palm_power",
        "physics_type": "rigid",
        "obb_half": [0.035, 0.035, 0.055],
    },
    "lateral_key": {
        "name": "Lateral Key Pinch (Flat / Thin Edge)",
        "description": "Side thumb-against-curled-index pinch for thin flat items.",
        "rel_xyz_ui": [-0.088, -0.008, 0.086],
        "rel_rpy_deg_ui": [-16.0, 22.0, 0.0],
        "local_anchor_palm": [0.008, -0.040, 0.118],
        "synergies": {
            "aperture": 0.42,
            "pinch_flex": 0.65,
            "power_curl": 0.55,
            "thumb_opp": 0.50,
            "finger_spread": -0.15,
            "scoop_tilt": 0.45,
        },
        "active_digits": ["TH", "FF", "MF"],
        "engagement_level": "3f_tripod",
        "physics_type": "rigid",
        "obb_half": [0.070, 0.025, 0.010],
    },
    "cloth_edge_pinch": {
        "name": "Cloth Edge-Pinch & Gather",
        "description": "Low-profile scoop pinch gathering cloth folds off tabletop.",
        "rel_xyz_ui": [-0.092, -0.010, 0.092],
        "rel_rpy_deg_ui": [0.0, 28.0, 0.0],
        "local_anchor_palm": [0.010, -0.042, 0.122],
        "synergies": {
            "aperture": 0.40,
            "pinch_flex": 0.92,
            "power_curl": 0.30,
            "thumb_opp": 0.92,
            "finger_spread": -0.10,
            "scoop_tilt": 0.75,
        },
        "active_digits": ["TH", "FF", "MF"],
        "engagement_level": "3f_tripod",
        "physics_type": "flex_cloth",
        "obb_half": [0.065, 0.055, 0.008],
    },
    "handle_hook": {
        "name": "Handle Hook & Thumb Lock",
        "description": "Curled 4-finger hook + thumb lock for handles and cups.",
        "rel_xyz_ui": [-0.070, -0.004, 0.072],
        "rel_rpy_deg_ui": [0.0, 26.0, 0.0],
        "local_anchor_palm": [0.004, -0.036, 0.094],
        "synergies": {
            "aperture": 0.55,
            "pinch_flex": 0.40,
            "power_curl": 0.92,
            "thumb_opp": 0.72,
            "finger_spread": 0.0,
            "scoop_tilt": 0.0,
        },
        "active_digits": ["TH", "FF", "MF", "RF", "LF"],
        "engagement_level": "palm_power",
        "physics_type": "articulated",
        "obb_half": [0.055, 0.045, 0.065],
    },
}


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Converts a 3x3 SO(3) rotation matrix to normalized MuJoCo `[w, x, y, z]` quaternion."""
    mat = np.asarray(R, dtype=np.float64).reshape(3, 3)
    xyzw = Rotation.from_matrix(mat).as_quat()
    wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    if wxyz[0] < 0.0:
        wxyz = -wxyz
    return wxyz / max(float(np.linalg.norm(wxyz)), 1e-12)


def quat_wxyz_to_rotmat(q_wxyz: Sequence[float]) -> np.ndarray:
    """Converts a MuJoCo `[w, x, y, z]` quaternion into a 3x3 SO(3) rotation matrix."""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    q = q / n
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix().astype(np.float64)


def rel_rpy_deg_to_palm_rot_obj(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Maps object-local wrist RPY offsets (deg) around top-down `R_PALM_TOP_DOWN` into SO(3)."""
    r_delta = Rotation.from_euler(
        "xyz", [float(roll_deg), float(pitch_deg), float(yaw_deg)], degrees=True
    ).as_matrix()
    return (r_delta @ R_PALM_TOP_DOWN).astype(np.float64)


def palm_rot_obj_to_rel_rpy_deg(R_palm_obj: np.ndarray) -> np.ndarray:
    """Exact inverse of `rel_rpy_deg_to_palm_rot_obj`: recovers `(roll, pitch, yaw)` deg from SO(3)."""
    mat = np.asarray(R_palm_obj, dtype=np.float64).reshape(3, 3)
    r_delta = mat @ R_PALM_TOP_DOWN.T
    return Rotation.from_matrix(r_delta).as_euler("xyz", degrees=True).astype(np.float64)


def make_preshape_from_grasp(q_hand_grasp_18d: np.ndarray, aperture: float = 0.45) -> np.ndarray:
    """Widens any 18-DoF Shadow Hand grasp posture into a collision-free pre-grasp preshape."""
    qg = np.clip(np.asarray(q_hand_grasp_18d, dtype=np.float64).reshape(18), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
    ap = float(np.clip(aperture, 0.05, 1.0))
    qp = qg.copy()

    # Open thumb abduction + proximal flexion so thumb clears object before closing
    qp[0] = qg[0] - (0.35 + 1.05 * ap)
    qp[1] = max(0.28, qg[1] - 0.35 * ap)
    qp[2] = 0.12 * qg[2]
    qp[3] = min(qg[3], 0.32 * (1.0 - 0.6 * ap))
    qp[4] = max(0.0, qg[4] * (1.0 - 0.85 * ap))

    # Open 4 finger proximal & coupled middle/distal flexions proportionally to aperture
    open_scale = float(np.clip(1.0 - 0.92 * ap, 0.02, 0.90))
    for j3_idx, j0_idx in ((6, 7), (9, 10), (12, 13), (16, 17)):
        qp[j3_idx] = max(-0.08, qg[j3_idx] * open_scale - 0.14 * ap)
        qp[j0_idx] = max(0.0, qg[j0_idx] * (open_scale * 0.85))
    qp[14] = qg[14] * max(0.15, 1.0 - 0.70 * ap)
    return np.clip(qp, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)


class HumanEigengraspModel:
    """
    6-DoF biomechanical human synergy parameterization over the 18-DoF Shadow Dexterous Hand:
      - `aperture`     : [0..1] pre-shape opening margin relative to final grasp
      - `pinch_flex`   : [0..1] precision opposition (TH + FF + MF flexion)
      - `power_curl`   : [0..1] full 5-digit enveloping wrap curl
      - `thumb_opp`    : [0..1] thumb opposition & palmar rotation
      - `finger_spread`: [-1..1] abduction/splay across FF/MF/RF/LF
      - `scoop_tilt`   : [0..1] tabletop-safe distal-curled pinch + ring/pinky tuck
    """

    SYNERGY_KEYS: Tuple[str, ...] = tuple(_SYNERGY_DEFAULTS.keys())

    @classmethod
    def default_synergies(cls, archetype: str = "precision_pinch") -> Dict[str, float]:
        preset = ARCHETYPE_PRESETS.get(str(archetype).strip().lower(), ARCHETYPE_PRESETS["precision_pinch"])
        raw = dict(_SYNERGY_DEFAULTS)
        raw.update(dict(preset["synergies"]))
        return {k: float(raw[k]) for k in cls.SYNERGY_KEYS}

    @classmethod
    def synergies_to_hand_18d(cls, synergies: Optional[Dict[str, float]]) -> Tuple[np.ndarray, np.ndarray]:
        """Converts 6 human eigengrasp scalars into `(q_hand_pre_18d, q_hand_grasp_18d)`."""
        s = dict(_SYNERGY_DEFAULTS)
        if synergies:
            for k in cls.SYNERGY_KEYS:
                if k in synergies:
                    s[k] = float(synergies[k])

        ap = float(np.clip(s["aperture"], 0.0, 1.0))
        pinch = float(np.clip(s["pinch_flex"], 0.0, 1.0))
        power = float(np.clip(s["power_curl"], 0.0, 1.0))
        th_opp = float(np.clip(s["thumb_opp"], 0.0, 1.0))
        spread = float(np.clip(s["finger_spread"], -1.0, 1.0))
        scoop = float(np.clip(s["scoop_tilt"], 0.0, 1.0))

        qg = np.zeros(18, dtype=np.float64)

        # Thumb chain: THJ5(0), THJ4(1), THJ3(2), THJ2(3), THJ1(4)
        qg[0] = -0.82 + 1.64 * th_opp
        qg[1] = 0.38 + 0.72 * th_opp + 0.14 * power
        qg[2] = 0.18 * th_opp + 0.04 * pinch
        qg[3] = 0.05 + 0.36 * pinch + 0.28 * power + 0.12 * scoop
        qg[4] = 0.05 + 0.72 * pinch + 0.42 * power + 0.22 * scoop

        # Index (FF) & Middle (MF) respond to both pinch and power curl
        ff_mcp = 0.10 + 0.85 * pinch + 0.55 * power - 0.18 * scoop
        ff_tdn = 0.15 + 1.35 * pinch + 1.20 * power + 0.65 * scoop
        mf_mcp = 0.08 + 0.72 * pinch + 0.65 * power - 0.15 * scoop
        mf_tdn = 0.12 + 1.15 * pinch + 1.25 * power + 0.55 * scoop

        # Ring (RF) & Little (LF) lead on power grasps and tuck away cleanly on scoop pinches
        rf_mcp = 0.05 + 0.18 * pinch + 1.15 * power - 0.20 * scoop * (1.0 - power)
        rf_tdn = 0.08 + 0.32 * pinch + 2.05 * power + 0.80 * scoop * (1.0 - power)
        lf_cup = 0.22 * power + 0.12 * th_opp
        lf_mcp = 0.04 + 0.15 * pinch + 1.18 * power - 0.20 * scoop * (1.0 - power)
        lf_tdn = 0.08 + 0.28 * pinch + 2.10 * power + 0.85 * scoop * (1.0 - power)

        # Spread abduction (Shadow convention: negative moves index toward thumb radial +X)
        qg[5] = -0.22 * spread
        qg[6] = ff_mcp
        qg[7] = ff_tdn

        qg[8] = -0.06 * spread
        qg[9] = mf_mcp
        qg[10] = mf_tdn

        qg[11] = +0.10 * spread
        qg[12] = rf_mcp
        qg[13] = rf_tdn

        qg[14] = lf_cup
        qg[15] = +0.24 * spread
        qg[16] = lf_mcp
        qg[17] = lf_tdn

        qg = np.clip(qg, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
        qp = make_preshape_from_grasp(qg, aperture=ap)
        return qp, qg


def retarget_tracked_hand_to_snapshot_joints(
    pose: TrackedHandPose,
    aperture: float = 0.45,
    retargeter: Optional[ShadowHandRetargeter] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Converts a frozen MediaPipe 21-keypoint `TrackedHandPose` into `(q_hand_pre_18d, q_hand_grasp_18d)`
    by reusing `teleop.retargeting.ShadowHandRetargeter` in local `rh_palm` frame.
    """
    if retargeter is None:
        cfg = TeleopConfig(
            smooth_window=1,
            joint_avg_window=1,
            max_finger_vel=120.0,
            actuation_factor=1.0,
            hand_actuation_factor=1.0,
        )
        rt = ShadowHandRetargeter(cfg)
    else:
        rt = retargeter

    now_s = float(getattr(pose, "timestamp_s", 0.0) or 0.0)
    cmd_18d, _ = rt.retarget(pose, now_s=now_s, engaged=True, dt=0.05)
    qg = np.clip(np.asarray(cmd_18d, dtype=np.float64).reshape(18), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
    qp = make_preshape_from_grasp(qg, aperture=float(aperture))
    diag = {
        "pinch_distance_m": float(getattr(pose, "pinch_distance_m", 0.0)),
        "avg_curl_norm": float(getattr(pose, "avg_curl_norm", 0.0)),
        "pnp_reproj_err_px": float(getattr(pose, "pnp_reproj_err_px", 0.0)),
    }
    return qp, qg, diag


def get_object_canonical_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Returns `(pos_w, rot_w, is_deformable)` for `body_name`, averaging live flex vertices
    when `body_name` hosts a `<flexcomp>` (`body_jntadr < 0`).
    """
    bid = int(model.body(body_name).id)
    rot_w = data.xmat[bid].reshape(3, 3).copy().astype(np.float64)
    if int(model.body_jntadr[bid]) < 0 and int(model.nflex) > 0:
        for fi in range(int(model.nflex)):
            va = int(model.flex_vertadr[fi])
            vn = int(model.flex_vertnum[fi])
            if vn <= 0:
                continue
            vbs = model.flex_vertbodyid[va : va + vn]
            if any(int(model.body_parentid[int(vb)]) == bid for vb in vbs) or int(model.nflex) == 1:
                pos_w = np.mean(data.flexvert_xpos[va : va + vn], axis=0).astype(np.float64)
                return pos_w, rot_w, True
    pos_w = data.xpos[bid].copy().astype(np.float64)
    return pos_w, rot_w, False


def get_object_obb_frame(obj_model: ObjectPhysicsModel) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes a canonical table-up SE(3) Oriented Bounding Box frame `(center_w, R_obb, obb_half)`
    for cross-object archetype grasp transfer.
    """
    pts = obj_model.surface_pts
    com_w = np.asarray(obj_model.com_world, dtype=np.float64).reshape(3)
    if pts is not None and len(pts) >= 6:
        xy = np.asarray(pts[:, :2], dtype=np.float64)
        cxy = xy - np.mean(xy, axis=0, keepdims=True)
        eigvals, eigvecs = np.linalg.eigh(cxy.T @ cxy)
        x2 = eigvecs[:, int(np.argmax(eigvals))]
        x_ax = _normalize(np.array([x2[0], x2[1], 0.0], dtype=np.float64), fallback=np.array([1.0, 0.0, 0.0]))
    else:
        ext = obj_model.aabb_max - obj_model.aabb_min
        x_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64) if ext[0] >= ext[1] else np.array([0.0, 1.0, 0.0])

    # Canonicalize XY sign so major axis points consistently into +X/+Y half-plane
    if (x_ax[0] < -1e-4) or (abs(x_ax[0]) <= 1e-4 and x_ax[1] < 0.0):
        x_ax = -x_ax
    z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    y_ax = _normalize(np.cross(z_ax, x_ax), fallback=np.array([0.0, 1.0, 0.0]))
    R_obb = np.column_stack([x_ax, y_ax, z_ax]).astype(np.float64)

    if pts is not None and len(pts) >= 3:
        local = (pts - com_w[None, :]) @ R_obb
        half = 0.5 * (np.max(local, axis=0) - np.min(local, axis=0))
    else:
        half = 0.5 * (obj_model.aabb_max - obj_model.aabb_min)
    half = np.maximum(np.asarray(half, dtype=np.float64), 0.004)
    return com_w, R_obb, half


@dataclass
class HumanGraspKeyframe:
    """Single full 25-DoF + SE(3) keyframe along a human-demonstrated manipulation trajectory."""

    kf_index: int = 0
    label: str = "Waypoint"
    role: str = "waypoint"
    palm_pos_obj: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.09])
    palm_quat_obj: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 0.5])
    palm_pos_obb: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.09])
    palm_quat_obb: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 0.5])
    q_arm_7d: List[float] = field(default_factory=lambda: _FRANKA_HOME_DEFAULT.tolist())
    q_hand_18d: List[float] = field(default_factory=lambda: [0.0] * 18)
    rel_xyz_ui: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.09])
    rel_rpy_deg_ui: List[float] = field(default_factory=lambda: [0.0, 18.0, 0.0])
    duration_steps: int = 14

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "HumanGraspKeyframe":
        known = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in dict(data).items() if k in known}
        return cls(**filtered)


@dataclass
class HumanGraspSnapshot:
    """Persistent, object-relative canonical human grasp snapshot + N-keyframe demonstration."""

    snapshot_id: str
    name: str
    asset_id: str = ""
    shape_label: str = ""
    category: str = "general"
    physics_type: str = "rigid"
    grasp_archetype: str = "precision_pinch"
    palm_pos_obj: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.09])
    palm_quat_obj: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 0.5])
    palm_pos_obb: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.09])
    palm_quat_obb: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 0.5])
    approach_dir_obj: List[float] = field(default_factory=lambda: [0.0, 0.0, -1.0])
    obb_half: List[float] = field(default_factory=lambda: [0.035, 0.035, 0.030])
    q_hand_pre_18d: List[float] = field(default_factory=lambda: [0.0] * 18)
    q_hand_grasp_18d: List[float] = field(default_factory=lambda: [0.0] * 18)
    synergies: Dict[str, float] = field(default_factory=lambda: dict(_SYNERGY_DEFAULTS))
    rel_xyz_ui: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.09])
    rel_rpy_deg_ui: List[float] = field(default_factory=lambda: [0.0, 18.0, 0.0])
    active_digits: List[str] = field(default_factory=lambda: ["TH", "FF", "MF"])
    engagement_level: str = "3f_tripod"
    source: str = "studio_slider"
    verified: bool = False
    verify_lift_cm: float = 0.0
    verify_opp_deg: float = 0.0
    tags: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    schema_version: str = "2.0"
    keyframes: List[Dict[str, object]] = field(default_factory=list)
    grasp_keyframe_idx: int = 0
    grasp_region_obb_norm: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    approach_dir_obb: List[float] = field(default_factory=lambda: [0.0, 0.0, -1.0])
    local_part_shape: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "HumanGraspSnapshot":
        known = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in dict(data).items() if k in known}
        return cls(**filtered)


def build_auto_n_keyframes(
    base_palm_pos_obj: Sequence[float],
    base_palm_rot_obj: np.ndarray,
    base_palm_pos_obb: Sequence[float],
    base_palm_rot_obb: np.ndarray,
    base_rel_xyz_ui: Sequence[float],
    base_rel_rpy_deg_ui: Sequence[float],
    q_arm_grasp_7d: Sequence[float],
    q_hand_pre_18d: Sequence[float],
    q_hand_grasp_18d: Sequence[float],
    n_keyframes: int = 5,
    approach_vec_obj: Optional[np.ndarray] = None,
    approach_vec_obb: Optional[np.ndarray] = None,
) -> Tuple[List[HumanGraspKeyframe], int]:
    """
    Synthesizes N coherent keyframes (`Approach -> Pre-Grasp -> ★ Ideal Grasp -> Squeeze -> Lift`)
    around the user's middle `★ Ideal Grasp` state (`mid = N // 2`).
    """
    n_k = max(3, min(9, int(n_keyframes)))
    mid = n_k // 2
    p_obj = np.asarray(base_palm_pos_obj, dtype=np.float64).reshape(3)
    R_obj = np.asarray(base_palm_rot_obj, dtype=np.float64).reshape(3, 3)
    q_obj = rotmat_to_quat_wxyz(R_obj).tolist()
    p_obb = np.asarray(base_palm_pos_obb, dtype=np.float64).reshape(3)
    R_obb = np.asarray(base_palm_rot_obb, dtype=np.float64).reshape(3, 3)
    q_obb = rotmat_to_quat_wxyz(R_obb).tolist()
    r_ui = np.asarray(base_rel_xyz_ui, dtype=np.float64).reshape(3)
    rpy_ui = np.asarray(base_rel_rpy_deg_ui, dtype=np.float64).reshape(3)
    qa_g = np.clip(np.asarray(q_arm_grasp_7d, dtype=np.float64).reshape(7), FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
    qh_pre = np.clip(np.asarray(q_hand_pre_18d, dtype=np.float64).reshape(18), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
    qh_g = np.clip(np.asarray(q_hand_grasp_18d, dtype=np.float64).reshape(18), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

    app_obj = _normalize(
        np.asarray(approach_vec_obj, dtype=np.float64).reshape(3) if approach_vec_obj is not None else -R_obj[:, 1],
        fallback=np.array([0.0, 0.0, -1.0]),
    )
    app_obb = _normalize(
        np.asarray(approach_vec_obb, dtype=np.float64).reshape(3) if approach_vec_obb is not None else -R_obb[:, 1],
        fallback=np.array([0.0, 0.0, -1.0]),
    )
    backoff_obj = _normalize(-app_obj + np.array([0.0, 0.0, 0.55], dtype=np.float64))
    backoff_obb = _normalize(-app_obb + np.array([0.0, 0.0, 0.55], dtype=np.float64))
    up_obb = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Slight squeeze tighten for post-grasp tension keyframe
    qh_sq = qh_g.copy()
    for j in (4, 7, 10, 13, 17):
        qh_sq[j] += 0.08
    qh_sq = np.clip(qh_sq, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

    out: List[HumanGraspKeyframe] = []
    for i in range(n_k):
        if i < mid:
            # Interpolate approach distance 0.13m (outermost) down to 0.045m right before mid
            t = 0.0 if mid <= 1 else float(i) / float(mid - 1)
            dist = 0.130 * (1.0 - t) + 0.048 * t
            role = "approach" if i < mid - 1 else "pre_grasp"
            label = "Approach" if i == 0 else ("Pre-Grasp" if i == mid - 1 else f"Approach {i}")
            hand_q = qh_pre if i < mid - 1 else (0.85 * qh_pre + 0.15 * qh_g)
            arm_q = 0.35 * _FRANKA_HOME_DEFAULT + 0.65 * qa_g if i == 0 else 0.12 * _FRANKA_HOME_DEFAULT + 0.88 * qa_g
            out.append(
                HumanGraspKeyframe(
                    kf_index=i,
                    label=label,
                    role=role,
                    palm_pos_obj=(p_obj + dist * backoff_obj).tolist(),
                    palm_quat_obj=q_obj,
                    palm_pos_obb=(p_obb + dist * backoff_obb).tolist(),
                    palm_quat_obb=q_obb,
                    q_arm_7d=arm_q.tolist(),
                    q_hand_18d=hand_q.tolist(),
                    rel_xyz_ui=(r_ui + dist * backoff_obj).tolist(),
                    rel_rpy_deg_ui=rpy_ui.tolist(),
                    duration_steps=16 if i == 0 else 12,
                )
            )
        elif i == mid:
            out.append(
                HumanGraspKeyframe(
                    kf_index=i,
                    label="Ideal Grasp",
                    role="grasp",
                    palm_pos_obj=p_obj.tolist(),
                    palm_quat_obj=q_obj,
                    palm_pos_obb=p_obb.tolist(),
                    palm_quat_obb=q_obb,
                    q_arm_7d=qa_g.tolist(),
                    q_hand_18d=qh_g.tolist(),
                    rel_xyz_ui=r_ui.tolist(),
                    rel_rpy_deg_ui=rpy_ui.tolist(),
                    duration_steps=16,
                )
            )
        else:
            n_post = (n_k - 1) - mid
            frac = 1.0 if n_post <= 1 else float(i - mid) / float(n_post)
            is_squeeze = (n_post >= 2 and i == mid + 1)
            dz = 0.025 if is_squeeze else (0.030 + 0.140 * frac)
            role = "squeeze" if is_squeeze else "lift"
            label = "Squeeze" if is_squeeze else ("Lift" if i == n_k - 1 else f"Lift {i - mid}")
            arm_q = 0.72 * qa_g + 0.28 * _FRANKA_HOME_DEFAULT if not is_squeeze else qa_g.copy()
            # Keep lift vertical direction coherent in both OBB and object frames (mostly world +Z)
            lift_off_obj = (R_obj.T @ R_obb @ (dz * up_obb)) if np.allclose(R_obb[:, 2], [0, 0, 1], atol=0.1) else dz * backoff_obj
            out.append(
                HumanGraspKeyframe(
                    kf_index=i,
                    label=label,
                    role=role,
                    palm_pos_obj=(p_obj + lift_off_obj).tolist(),
                    palm_quat_obj=q_obj,
                    palm_pos_obb=(p_obb + dz * up_obb).tolist(),
                    palm_quat_obb=q_obb,
                    q_arm_7d=arm_q.tolist(),
                    q_hand_18d=qh_sq.tolist(),
                    rel_xyz_ui=(r_ui + lift_off_obj).tolist(),
                    rel_rpy_deg_ui=rpy_ui.tolist(),
                    duration_steps=10 if is_squeeze else 18,
                )
            )
    return out, mid


def resolve_snapshot_keyframes(snap: HumanGraspSnapshot) -> Tuple[List[HumanGraspKeyframe], int]:
    """Returns `(keyframes, grasp_keyframe_idx)`, synthesizing a 3-KF arc if `snap` is v1.0 single-pose."""
    if snap.keyframes:
        kfs = [HumanGraspKeyframe.from_dict(k) for k in snap.keyframes]
        for idx, kf in enumerate(kfs):
            kf.kf_index = idx
        g_idx = int(snap.grasp_keyframe_idx)
        if not (0 <= g_idx < len(kfs)):
            grasp_matches = [i for i, kf in enumerate(kfs) if str(kf.role).lower() == "grasp"]
            g_idx = grasp_matches[0] if grasp_matches else (len(kfs) // 2)
        return kfs, g_idx

    R_obj = quat_wxyz_to_rotmat(snap.palm_quat_obj)
    R_obb = quat_wxyz_to_rotmat(snap.palm_quat_obb)
    return build_auto_n_keyframes(
        base_palm_pos_obj=snap.palm_pos_obj,
        base_palm_rot_obj=R_obj,
        base_palm_pos_obb=snap.palm_pos_obb,
        base_palm_rot_obb=R_obb,
        base_rel_xyz_ui=snap.rel_xyz_ui,
        base_rel_rpy_deg_ui=snap.rel_rpy_deg_ui,
        q_arm_grasp_7d=_FRANKA_HOME_DEFAULT,
        q_hand_pre_18d=snap.q_hand_pre_18d,
        q_hand_grasp_18d=snap.q_hand_grasp_18d,
        n_keyframes=3,
        approach_vec_obj=np.asarray(snap.approach_dir_obj, dtype=np.float64),
        approach_vec_obb=np.asarray(snap.approach_dir_obb, dtype=np.float64),
    )


def snapshot_to_world_poses(
    snap: HumanGraspSnapshot,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    obj_model: Optional[ObjectPhysicsModel],
    table_z: float,
    exact_match: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Transforms an object-relative `HumanGraspSnapshot` into candidate world-frame
    `(palm_pos_w, palm_rot_w, standoff_vec_w)` tuples ready for surface snapping & IK.
    """
    variants: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if exact_match:
        obj_pos, obj_rot, _ = get_object_canonical_frame(model, data, body_name)
        p_loc = np.asarray(snap.palm_pos_obj, dtype=np.float64).reshape(3)
        R_loc = quat_wxyz_to_rotmat(snap.palm_quat_obj)
        a_loc = _normalize(np.asarray(snap.approach_dir_obj, dtype=np.float64).reshape(3), fallback=-R_loc[:, 1])

        palm_pos_w = obj_pos + obj_rot @ p_loc
        palm_rot_w = obj_rot @ R_loc
        app_w = _normalize(obj_rot @ a_loc, fallback=-palm_rot_w[:, 1])
    else:
        if obj_model is None:
            obj_model = ObjectPhysicsModel.from_mujoco(model, data, body_name, table_z=table_z)
        obb_ctr, R_obb, tgt_half = get_object_obb_frame(obj_model)
        snap_half = np.maximum(np.asarray(snap.obb_half, dtype=np.float64).reshape(3), 0.006)
        scale = np.clip(tgt_half / snap_half, 0.55, 2.0)

        p_obb = np.asarray(snap.palm_pos_obb, dtype=np.float64).reshape(3) * scale
        R_obb_loc = quat_wxyz_to_rotmat(snap.palm_quat_obb)

        palm_pos_w = obb_ctr + R_obb @ p_obb
        palm_rot_w = R_obb @ R_obb_loc
        app_w = _normalize(-palm_rot_w[:, 1], fallback=np.array([0.0, 0.0, -1.0]))

    palm_pos_w[2] = max(float(palm_pos_w[2]), float(table_z) + 0.028)

    def _standoff_for(rot_w: np.ndarray, appr: np.ndarray) -> np.ndarray:
        if float(rot_w[2, 1]) > 0.35:
            return np.array([0.0, 0.0, 0.085], dtype=np.float64)
        st = -0.085 * appr
        st[2] = max(float(st[2]), 0.055)
        return st

    variants.append((palm_pos_w, palm_rot_w, _standoff_for(palm_rot_w, app_w)))

    # 180-deg yaw symmetry around live object center lets Franka IK pick an ergonomic wrist branch
    anchor_ctr = obj_pos if exact_match else obb_ctr
    rz_180 = np.diag([-1.0, -1.0, 1.0])
    rel_w = palm_pos_w - anchor_ctr
    palm_pos_alt = anchor_ctr + rz_180 @ rel_w
    palm_pos_alt[2] = max(float(palm_pos_alt[2]), float(table_z) + 0.028)
    palm_rot_alt = rz_180 @ palm_rot_w
    app_alt = _normalize(rz_180 @ app_w, fallback=-palm_rot_alt[:, 1])
    variants.append((palm_pos_alt, palm_rot_alt, _standoff_for(palm_rot_alt, app_alt)))
    return variants


def snap_hand_to_object_surface(
    palm_pos_w: np.ndarray,
    palm_rot_w: np.ndarray,
    q_hand_grasp_18d: np.ndarray,
    robot_kin: GPURobotKinematics,
    scene_sdf: GPUSceneSDF,
    table_z: float,
    active_digits: Sequence[str] = ("TH", "FF", "MF", "RF", "LF"),
    engagement_level: str = "precision",
    aperture: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Fast analytical + SDF surface micro-snap (`< 25 ms`, PyTorch `no_grad` + `object_sdf_np`):
      1. Shifts `palm_pos_w` along the palm normal to eliminate deep palm penetration and clear tabletop.
      2. Sweeps each active digit across 11 curl steps in one batched FK evaluation to kiss the real
         object SDF surface (`-1 mm` inward touch, capped to `-6 mm` max penetration and table-safe).
      3. Adds gentle squeeze overshoot (`+0.12 rad`) and returns widened `q_hand_pre_18d`.
    """
    p_w = np.asarray(palm_pos_w, dtype=np.float64).reshape(3).copy()
    R_w = np.asarray(palm_rot_w, dtype=np.float64).reshape(3, 3).copy()
    qg_in = np.clip(np.asarray(q_hand_grasp_18d, dtype=np.float64).reshape(18), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
    q_open = make_preshape_from_grasp(qg_in, aperture=max(0.55, float(aperture)))

    dev = robot_kin.device
    dt = robot_kin.dtype
    R_t = torch.tensor(R_w, device=dev, dtype=dt).view(1, 3, 3)

    # Phase A: Pull floating fingertips toward object surface, then prevent palm penetration
    palm_shift_m = 0.0
    act_mask = {str(d).upper() for d in (active_digits or DIGIT_NAMES)}
    act_tip_idxs = [i for i, dn in enumerate(DIGIT_NAMES) if dn in act_mask] + [
        20 + i for i, dn in enumerate(DIGIT_NAMES) if dn in act_mask
    ]
    if not act_tip_idxs:
        act_tip_idxs = [0, 1, 2, 20, 21, 22]

    with torch.no_grad():
        p_t0 = torch.tensor(p_w, device=dev, dtype=dt).view(1, 3)
        q_t0 = torch.tensor(qg_in, device=dev, dtype=dt).view(1, 18)
        st0 = robot_kin.forward_hand_from_palm(p_t0, R_t, q_t0)
        ap0 = st0.anchor_pos[0].detach().cpu().numpy()

        # Pull toward nearest object surface if active fingertips are > 8 mm away
        tip_pts0 = ap0[act_tip_idxs]
        tip_sdfs0 = scene_sdf.object_sdf_np(tip_pts0)
        best_ti = int(np.argmin(tip_sdfs0))
        min_tip_s = float(tip_sdfs0[best_ti])
        if min_tip_s > 0.008:
            ref_pt = tip_pts0[best_ti]
            eps = 0.003
            probe = np.array([
                ref_pt + [eps, 0, 0], ref_pt - [eps, 0, 0],
                ref_pt + [0, eps, 0], ref_pt - [0, eps, 0],
                ref_pt + [0, 0, eps], ref_pt - [0, 0, eps],
            ], dtype=np.float32)
            sp = scene_sdf.object_sdf_np(probe)
            grad = np.array([sp[0] - sp[1], sp[2] - sp[3], sp[4] - sp[5]], dtype=np.float64) / (2.0 * eps)
            gnorm = float(np.linalg.norm(grad))
            if gnorm > 1e-4:
                step_mag = min(0.045, max(0.0, min_tip_s - 0.002))
                delta_pull = -step_mag * (grad / gnorm)
                p_w = p_w + delta_pull
                palm_shift_m += float(np.linalg.norm(delta_pull))

        # Prevent palm-pad deep penetration along +Y_palm (dorsal)
        st_p = robot_kin.forward_hand_from_palm(
            torch.tensor(p_w, device=dev, dtype=dt).view(1, 3), R_t, q_t0
        )
        palm_pts = st_p.anchor_pos[0, 15:20].detach().cpu().numpy()
        palm_sdfs = scene_sdf.object_sdf_np(palm_pts)
        cur_palm_sdf = float(np.min(palm_sdfs)) if len(palm_sdfs) > 0 else 0.02
        palm_floor = 0.002 if engagement_level == "palm_power" else 0.012
        if cur_palm_sdf < palm_floor:
            delta_out = min(0.045, palm_floor - cur_palm_sdf)
            p_w = p_w + delta_out * R_w[:, 1]
            palm_shift_m += delta_out

        # Lift slightly if lowest hand collision sphere clips tabletop
        st_chk = robot_kin.forward_hand_from_palm(
            torch.tensor(p_w, device=dev, dtype=dt).view(1, 3), R_t, q_t0
        )
        sph = st_chk.hand_spheres[0].detach().cpu().numpy()
        min_z = float(np.min(sph[:, 2] - sph[:, 3]))
        if min_z < float(table_z) + 0.004:
            dz_fix = (float(table_z) + 0.004) - min_z
            p_w[2] += dz_fix
            palm_shift_m += dz_fix
        p_w[2] = max(float(p_w[2]), float(table_z) + 0.028)

    # Phase B: Per-digit 11-step SDF line search in ONE batched FK call per digit
    q_contact = qg_in.copy()
    n_samples = 11
    ts = np.linspace(0.0, 1.0, n_samples)

    q_full_max = np.array([
        0.78, 1.15, 0.18, 0.58, 1.25,
        qg_in[5], 1.35, 2.65,
        qg_in[8], 1.35, 2.65,
        qg_in[11], 1.35, 2.65,
        0.35, qg_in[15], 1.35, 2.65,
    ], dtype=np.float64)
    q_full_max = np.clip(np.maximum(q_full_max, qg_in), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

    tip_sdfs: List[float] = []
    min_tip_z = 1.0
    p_batch_t = torch.tensor(p_w, device=dev, dtype=dt).view(1, 3).expand(n_samples, 3)
    R_batch_t = R_t.expand(n_samples, 3, 3)

    with torch.no_grad():
        for d_idx, d_name in enumerate(DIGIT_NAMES):
            if d_name not in act_mask:
                continue
            js = _DIGIT_FLEX_SLICE[d_idx]
            q_batch = np.tile(q_contact, (n_samples, 1))
            for k_i, t in enumerate(ts):
                for j in js:
                    q_batch[k_i, j] = (1.0 - t) * q_open[j] + t * q_full_max[j]
            st_b = robot_kin.forward_hand_from_palm(
                p_batch_t, R_batch_t, torch.tensor(q_batch, device=dev, dtype=dt)
            )
            a_idxs = np.where(ANCHOR_DIGIT_IDX_NP == d_idx)[0]
            # Focus on distal + apex pads ([d_idx] and [20 + d_idx]) for crisp fingertip contact
            dist_idxs = [i for i in a_idxs if (i == d_idx or i == 20 + d_idx or i == 5 + d_idx)]
            if not dist_idxs:
                dist_idxs = list(a_idxs)
            pts_all = st_b.anchor_pos[:, dist_idxs, :].reshape(-1, 3).detach().cpu().numpy()
            sdfs_all = scene_sdf.object_sdf_np(pts_all).reshape(n_samples, len(dist_idxs))
            zs_all = pts_all[:, 2].reshape(n_samples, len(dist_idxs))

            # Pick sample whose minimum anchor SDF touches ~ -1mm without deep penetration or table hit
            best_k = -1
            best_cost = 1e9
            best_sdf = 1.0
            for k_i in range(n_samples):
                s_row = sdfs_all[k_i]
                z_min_k = float(np.min(zs_all[k_i]))
                if z_min_k < float(table_z) + 0.0025:
                    continue
                s_min_k = float(np.min(s_row))
                if s_min_k < -0.007:
                    continue
                cost = abs(s_min_k - (-0.001)) + (0.04 if s_min_k > 0.008 else 0.0)
                if cost < best_cost:
                    best_cost = cost
                    best_k = k_i
                    best_sdf = s_min_k
            if best_k < 0:
                best_k = int(np.argmin(np.abs(np.min(sdfs_all, axis=1))))
                best_sdf = float(np.min(sdfs_all[best_k]))
            for j in js:
                q_contact[j] = q_batch[best_k, j]
            tip_sdfs.append(best_sdf)
            min_tip_z = min(min_tip_z, float(np.min(zs_all[best_k])))

    # Phase C: Slight squeeze overshoot (+0.12 rad) on active digits for real force closure
    q_grasp = q_contact.copy()
    for d_idx, d_name in enumerate(DIGIT_NAMES):
        if d_name not in act_mask:
            continue
        for j in _DIGIT_FLEX_SLICE[d_idx]:
            if j in (4, 7, 10, 13, 17):
                q_grasp[j] += 0.14
            elif j in (0, 6, 9, 12, 16):
                q_grasp[j] += 0.08
    q_grasp = np.clip(q_grasp, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
    q_pre = make_preshape_from_grasp(q_grasp, aperture=float(aperture))

    # Ensure open pre-shape fingers also clear tabletop (>= 8 mm) before closing
    with torch.no_grad():
        st_pre = robot_kin.forward_hand_from_palm(
            torch.tensor(p_w, device=dev, dtype=dt).view(1, 3),
            R_t,
            torch.tensor(q_pre, device=dev, dtype=dt).view(1, 18),
        )
        sph_pre = st_pre.hand_spheres[0].detach().cpu().numpy()
        min_z_pre = float(np.min(sph_pre[:, 2] - sph_pre[:, 3]))
        if min_z_pre < float(table_z) + 0.008:
            dz_pre = min(0.025, (float(table_z) + 0.008) - min_z_pre)
            p_w[2] += dz_pre
            palm_shift_m += dz_pre
            min_tip_z += dz_pre

    diag = {
        "palm_shift_mm": round(float(palm_shift_m) * 1000.0, 2),
        "min_tip_sdf_mm": round(float(min(tip_sdfs) * 1000.0), 2) if tip_sdfs else 0.0,
        "mean_tip_sdf_mm": round(float(np.mean(tip_sdfs) * 1000.0), 2) if tip_sdfs else 0.0,
        "n_tips_in_contact": int(sum(1 for s in tip_sdfs if s <= 0.005)),
        "table_clear_mm": round((min_tip_z - float(table_z)) * 1000.0, 2) if min_tip_z < 0.99 else 25.0,
    }
    return p_w, R_w, q_pre, q_grasp, diag


def _norm_key(s: str) -> str:
    txt = str(s or "").strip().lower()
    if txt.startswith("usdcraft:"):
        txt = txt[len("usdcraft:"):]
    txt = txt.split(" (", 1)[0].strip()
    return re.sub(r"[^a-z0-9_]+", "_", txt).strip("_")


class SnapshotLibrary:
    """Thread/process-safe JSON repository for `HumanGraspSnapshot` assets."""

    @staticmethod
    def ensure_dir(directory: str = DEFAULT_SNAPSHOT_DIR) -> str:
        os.makedirs(directory, exist_ok=True)
        return directory

    @staticmethod
    def save_snapshot(snap: HumanGraspSnapshot, directory: str = DEFAULT_SNAPSHOT_DIR) -> str:
        SnapshotLibrary.ensure_dir(directory)
        sid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(snap.snapshot_id).strip()) or "snapshot"
        snap.snapshot_id = sid
        out_path = os.path.join(directory, f"{sid}.json")
        tmp_path = f"{out_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(snap.to_dict(), fh, indent=2)
        os.replace(tmp_path, out_path)
        return out_path

    @staticmethod
    def load_snapshot(path_or_id: str, directory: str = DEFAULT_SNAPSHOT_DIR) -> HumanGraspSnapshot:
        if os.path.isfile(path_or_id):
            target = path_or_id
        else:
            cand = os.path.join(directory, f"{path_or_id}.json")
            target = cand if os.path.isfile(cand) else os.path.join(directory, path_or_id)
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return HumanGraspSnapshot.from_dict(data)

    @staticmethod
    def delete_snapshot(snapshot_id: str, directory: str = DEFAULT_SNAPSHOT_DIR) -> bool:
        target = os.path.join(directory, f"{snapshot_id}.json")
        if os.path.isfile(target):
            os.remove(target)
            return True
        return False

    @staticmethod
    def list_snapshots(directory: str = DEFAULT_SNAPSHOT_DIR) -> List[HumanGraspSnapshot]:
        if not os.path.isdir(directory):
            return []
        snaps: List[HumanGraspSnapshot] = []
        for fname in sorted(os.listdir(directory)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(directory, fname)
            try:
                snaps.append(SnapshotLibrary.load_snapshot(fpath, directory=directory))
            except Exception:
                continue
        snaps.sort(
            key=lambda s: (
                1 if s.source != "archetype_seed" else 0,
                1 if s.verified else 0,
                float(s.verify_lift_cm),
                s.name,
            ),
            reverse=True,
        )
        return snaps

    @staticmethod
    def match_snapshots_for_object(
        asset_id: str = "",
        shape_label: str = "",
        physics_type: str = "rigid",
        obb_half: Optional[Sequence[float]] = None,
        directory: str = DEFAULT_SNAPSHOT_DIR,
        max_results: int = 6,
        include_archetype_seeds: bool = True,
    ) -> List[Tuple[HumanGraspSnapshot, float, bool]]:
        """
        Ranks snapshots for a target object by `(asset_id, shape_label, physics_type, OBB shape)`.
        Returns `[(snapshot, score, exact_match), ...]`.
        """
        snaps = SnapshotLibrary.list_snapshots(directory=directory)
        aid_n = _norm_key(asset_id)
        lbl_n = _norm_key(shape_label)
        phys_n = str(physics_type or "rigid").strip().lower()
        tgt_half = np.sort(np.asarray(obb_half if obb_half is not None else [0.035, 0.035, 0.035], dtype=np.float64))

        ranked: List[Tuple[HumanGraspSnapshot, float, bool]] = []
        for s in snaps:
            if (not include_archetype_seeds) and s.source == "archetype_seed":
                continue
            s_aid = _norm_key(s.asset_id)
            s_lbl = _norm_key(s.shape_label)
            exact_asset = bool(aid_n and s_aid and aid_n == s_aid)
            exact_label = bool(lbl_n and s_lbl and lbl_n == s_lbl)
            exact_match = bool(exact_asset or exact_label)

            score = 0.0
            if exact_asset:
                score += 10.0
            elif exact_label:
                score += 6.0

            s_phys = str(s.physics_type or "rigid").strip().lower()
            if s_phys == phys_n or s_phys == "any":
                score += 2.5
            elif (s_phys == "flex_cloth" and phys_n != "flex_cloth") or (phys_n == "flex_cloth" and s_phys != "flex_cloth"):
                score -= 3.0

            s_half = np.sort(np.asarray(s.obb_half or [0.035, 0.035, 0.035], dtype=np.float64))
            diff = float(np.linalg.norm(tgt_half - s_half))
            score += 2.5 * math.exp(-diff / 0.055)
            if s.verified:
                score += 1.5
            if s.source != "archetype_seed":
                score += 1.0

            ranked.append((s, float(score), exact_match))

        ranked.sort(key=lambda item: (1 if item[2] else 0, item[1]), reverse=True)
        return ranked[: max(1, int(max_results))]


def build_snapshot_from_archetype(archetype: str) -> HumanGraspSnapshot:
    """Builds a canonical starter `HumanGraspSnapshot` for `archetype`."""
    key = str(archetype).strip().lower()
    if key not in ARCHETYPE_PRESETS:
        key = "precision_pinch"
    cfg = ARCHETYPE_PRESETS[key]
    syns = {k: float(v) for k, v in dict(cfg["synergies"]).items()}
    qp, qg = HumanEigengraspModel.synergies_to_hand_18d(syns)
    rel_xyz = np.asarray(cfg["rel_xyz_ui"], dtype=np.float64)
    rel_rpy = np.asarray(cfg["rel_rpy_deg_ui"], dtype=np.float64)
    R_obj = rel_rpy_deg_to_palm_rot_obj(rel_rpy[0], rel_rpy[1], rel_rpy[2])
    q_wxyz = rotmat_to_quat_wxyz(R_obj)
    app = _normalize(-R_obj[:, 1], fallback=np.array([0.0, 0.0, -1.0]))
    return HumanGraspSnapshot(
        snapshot_id=f"archetype_{key}",
        name=str(cfg["name"]),
        asset_id="",
        shape_label="",
        category=key,
        physics_type=str(cfg["physics_type"]),
        grasp_archetype=key,
        palm_pos_obj=rel_xyz.tolist(),
        palm_quat_obj=q_wxyz.tolist(),
        palm_pos_obb=rel_xyz.tolist(),
        palm_quat_obb=q_wxyz.tolist(),
        approach_dir_obj=app.tolist(),
        obb_half=list(cfg["obb_half"]),
        q_hand_pre_18d=qp.tolist(),
        q_hand_grasp_18d=qg.tolist(),
        synergies=syns,
        rel_xyz_ui=rel_xyz.tolist(),
        rel_rpy_deg_ui=rel_rpy.tolist(),
        active_digits=list(cfg["active_digits"]),
        engagement_level=str(cfg["engagement_level"]),
        source="archetype_seed",
        verified=False,
        tags=["archetype", key],
    )


def ensure_starter_archetypes(directory: str = DEFAULT_SNAPSHOT_DIR) -> List[str]:
    """Creates missing starter archetype JSON files inside `directory` without overwriting user edits."""
    SnapshotLibrary.ensure_dir(directory)
    created: List[str] = []
    for arch in ARCHETYPE_NAMES:
        sid = f"archetype_{arch}"
        fpath = os.path.join(directory, f"{sid}.json")
        if not os.path.isfile(fpath):
            snap = build_snapshot_from_archetype(arch)
            SnapshotLibrary.save_snapshot(snap, directory=directory)
            created.append(fpath)
    return created
