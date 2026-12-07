"""
Canonical observation, action, and rollout schemas for the DexGraspVLA Policy API Kit.

Designed with minimal dependencies (Python stdlib + NumPy, optional Pillow for PNG/JPEG
wire compression) so external VLA models running in completely separate Python/CUDA/JAX
environments can communicate seamlessly with DexGraspVLA Studio over HTTP/JSON or in-process.
"""
from __future__ import annotations

import base64
import io
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

ActionMode = Literal[
    "absolute_28d",  # [7 arm, 18 Shadow Hand, 3 head gimbal] absolute actuator targets (rad)
    "delta_28d",     # [7 arm, 18 Shadow Hand, 3 head gimbal] delta added to current qpos_28d
    "absolute_25d",  # [7 arm, 18 Shadow Hand] absolute targets; head gimbal auto-tracked if enabled
    "delta_25d",     # [7 arm, 18 Shadow Hand] delta added to current qpos_25d
    "absolute_13d",  # [7 arm, 6 hand synergy] compatible with upstream DexGraspVLA controller
    "delta_13d",     # [7 arm, 6 hand synergy] delta added to current 13D state
]

VALID_ACTION_MODES: Tuple[str, ...] = (
    "absolute_28d",
    "delta_28d",
    "absolute_25d",
    "delta_25d",
    "absolute_13d",
    "delta_13d",
)

EXPECTED_ACTION_DIM: Dict[str, int] = {
    "absolute_28d": 28,
    "delta_28d": 28,
    "absolute_25d": 25,
    "delta_25d": 25,
    "absolute_13d": 13,
    "delta_13d": 13,
}

API_SCHEMA_VERSION = "1.0.0"


def _encode_array_zlib(arr: np.ndarray) -> Dict[str, Any]:
    a = np.ascontiguousarray(arr)
    raw = zlib.compress(a.tobytes(), level=1)
    return {
        "encoding": "zlib_raw",
        "dtype": str(a.dtype),
        "shape": list(a.shape),
        "data_b64": base64.b64encode(raw).decode("ascii"),
    }


def _decode_array_zlib(blob: Dict[str, Any]) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(blob["data_b64"].encode("ascii")))
    arr = np.frombuffer(raw, dtype=np.dtype(blob["dtype"])).reshape(tuple(blob["shape"]))
    return arr.copy()


def encode_rgb_image(img: Optional[np.ndarray], fmt: str = "jpeg", jpeg_quality: int = 88) -> Optional[Dict[str, Any]]:
    """Encodes an (H, W, 3) uint8 RGB array for compact JSON transport."""
    if img is None:
        return None
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    fmt_l = str(fmt).lower()
    if fmt_l in ("jpeg", "jpg", "png"):
        try:
            from PIL import Image

            buf = io.BytesIO()
            pil_img = Image.fromarray(arr, mode="RGB")
            if fmt_l == "png":
                pil_img.save(buf, format="PNG", compress_level=1)
                enc = "png"
            else:
                pil_img.save(buf, format="JPEG", quality=int(np.clip(jpeg_quality, 30, 98)))
                enc = "jpeg"
            return {
                "encoding": enc,
                "shape": list(arr.shape),
                "data_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            }
        except Exception:
            pass
    return _encode_array_zlib(arr)


def decode_rgb_image(blob: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    """Decodes an RGB image blob produced by `encode_rgb_image`."""
    if blob is None:
        return None
    enc = str(blob.get("encoding", "")).lower()
    if enc in ("jpeg", "jpg", "png"):
        from PIL import Image

        raw = base64.b64decode(blob["data_b64"].encode("ascii"))
        with Image.open(io.BytesIO(raw)) as pil_img:
            return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    if enc == "zlib_raw":
        return _decode_array_zlib(blob).astype(np.uint8)
    raise ValueError(f"Unsupported image encoding: {enc!r}")


def encode_float_array(arr: Optional[np.ndarray], compress: bool = False) -> Any:
    if arr is None:
        return None
    a = np.asarray(arr, dtype=np.float32)
    if compress or a.size > 512:
        return _encode_array_zlib(a)
    return a.tolist()


def decode_float_array(val: Any) -> Optional[np.ndarray]:
    if val is None:
        return None
    if isinstance(val, dict) and val.get("encoding") == "zlib_raw":
        return _decode_array_zlib(val).astype(np.float32)
    return np.asarray(val, dtype=np.float32)


@dataclass
class ObservationPacket:
    """
    Standardized multi-modal observation sent from DexGraspVLA Studio to any VLA policy.

    Joint / Actuator Order:
      - `qpos_28d[0:7]`   : Franka Emika Panda 7-DoF arm joints (rad)
      - `qpos_28d[7:25]`  : Shadow Dexterous Hand 18-DoF actuators (rad)
      - `qpos_28d[25:28]` : Active 3-DOF Head Gimbal `[pan_z, tilt_y, roll_x]` (rad)

    Tactile Format:
      - `tactile_fingertips_5d` : `(5,)` normal forces `[thumb, index, middle, ring, little]` (N)
      - `tactile_zones_28x7`    : `(28, 7)` `[rel_x, rel_y, rel_z, f_n, f_sx, f_sy, slip]`
      - `wrist_ft_6d`           : `(6,)` gravity-free external wrench `[fx, fy, fz, tx, ty, tz]`
      - `arm_torques_7d`        : `(7,)` Franka joint torques (N*m)
    """

    step: int = 0
    timestamp_s: float = 0.0
    instruction: str = "pick up the object"

    # Visual streams (RGB uint8, metric depth float32 meters)
    head_rgb: Optional[np.ndarray] = None
    wrist_rgb: Optional[np.ndarray] = None
    head_depth: Optional[np.ndarray] = None
    wrist_depth: Optional[np.ndarray] = None

    # Proprioception
    qpos_28d: np.ndarray = field(default_factory=lambda: np.zeros(28, dtype=np.float32))
    qvel_28d: np.ndarray = field(default_factory=lambda: np.zeros(28, dtype=np.float32))

    # Tactile & Whole-Arm Self-Awareness
    tactile_fingertips_5d: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.float32))
    tactile_zones_28x7: Optional[np.ndarray] = None
    wrist_ft_6d: Optional[np.ndarray] = None
    arm_torques_7d: Optional[np.ndarray] = None
    self_collision: Dict[str, Any] = field(default_factory=dict)

    # Optional Scene Ground-Truth Hints (useful for oracle/benchmarking; omit in pure-RGB VLAs)
    target_object_name: str = ""
    target_pos_3d: Optional[np.ndarray] = None
    target_quat_4d: Optional[np.ndarray] = None

    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def qpos_25d(self) -> np.ndarray:
        return np.asarray(self.qpos_28d, dtype=np.float32)[:25]

    @property
    def head_qpos_3d(self) -> np.ndarray:
        return np.asarray(self.qpos_28d, dtype=np.float32)[25:28]

    def to_json_dict(
        self,
        image_format: str = "jpeg",
        jpeg_quality: int = 88,
        include_depth: bool = False,
        include_tactile_zones: bool = True,
    ) -> Dict[str, Any]:
        return {
            "schema_version": API_SCHEMA_VERSION,
            "step": int(self.step),
            "timestamp_s": float(self.timestamp_s),
            "instruction": str(self.instruction),
            "head_rgb": encode_rgb_image(self.head_rgb, fmt=image_format, jpeg_quality=jpeg_quality),
            "wrist_rgb": encode_rgb_image(self.wrist_rgb, fmt=image_format, jpeg_quality=jpeg_quality),
            "head_depth": encode_float_array(self.head_depth, compress=True) if include_depth else None,
            "wrist_depth": encode_float_array(self.wrist_depth, compress=True) if include_depth else None,
            "qpos_28d": encode_float_array(self.qpos_28d),
            "qvel_28d": encode_float_array(self.qvel_28d),
            "tactile_fingertips_5d": encode_float_array(self.tactile_fingertips_5d),
            "tactile_zones_28x7": encode_float_array(self.tactile_zones_28x7) if include_tactile_zones else None,
            "wrist_ft_6d": encode_float_array(self.wrist_ft_6d),
            "arm_torques_7d": encode_float_array(self.arm_torques_7d),
            "self_collision": dict(self.self_collision),
            "target_object_name": str(self.target_object_name),
            "target_pos_3d": encode_float_array(self.target_pos_3d),
            "target_quat_4d": encode_float_array(self.target_quat_4d),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_json_dict(cls, payload: Dict[str, Any]) -> "ObservationPacket":
        qpos = decode_float_array(payload.get("qpos_28d"))
        qvel = decode_float_array(payload.get("qvel_28d"))
        tips = decode_float_array(payload.get("tactile_fingertips_5d"))
        return cls(
            step=int(payload.get("step", 0)),
            timestamp_s=float(payload.get("timestamp_s", 0.0)),
            instruction=str(payload.get("instruction", "")),
            head_rgb=decode_rgb_image(payload.get("head_rgb")),
            wrist_rgb=decode_rgb_image(payload.get("wrist_rgb")),
            head_depth=decode_float_array(payload.get("head_depth")),
            wrist_depth=decode_float_array(payload.get("wrist_depth")),
            qpos_28d=qpos if qpos is not None else np.zeros(28, dtype=np.float32),
            qvel_28d=qvel if qvel is not None else np.zeros(28, dtype=np.float32),
            tactile_fingertips_5d=tips if tips is not None else np.zeros(5, dtype=np.float32),
            tactile_zones_28x7=decode_float_array(payload.get("tactile_zones_28x7")),
            wrist_ft_6d=decode_float_array(payload.get("wrist_ft_6d")),
            arm_torques_7d=decode_float_array(payload.get("arm_torques_7d")),
            self_collision=dict(payload.get("self_collision") or {}),
            target_object_name=str(payload.get("target_object_name", "")),
            target_pos_3d=decode_float_array(payload.get("target_pos_3d")),
            target_quat_4d=decode_float_array(payload.get("target_quat_4d")),
            extra=dict(payload.get("extra") or {}),
        )


@dataclass
class ActionChunk:
    """
    Action chunk returned by a VLA policy (`(K, D)` float32, where `K >= 1` horizon steps).

    A 1D `(D,)` action array is automatically promoted to `(1, D)`.
    """

    actions: np.ndarray
    mode: ActionMode = "absolute_28d"
    control_hz: float = 20.0
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in VALID_ACTION_MODES:
            raise ValueError(f"Invalid action mode {self.mode!r}; expected one of {VALID_ACTION_MODES}")
        arr = np.asarray(self.actions, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise ValueError(f"Expected actions shape (K, D) with K>=1, got {arr.shape}")
        expected_dim = EXPECTED_ACTION_DIM[self.mode]
        if arr.shape[1] != expected_dim:
            raise ValueError(
                f"Action mode {self.mode!r} requires dim={expected_dim}, got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("ActionChunk contains NaN or Inf values")
        self.actions = arr
        self.control_hz = float(max(1.0, self.control_hz))
        self.done = bool(self.done)

    @property
    def horizon(self) -> int:
        return int(self.actions.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": API_SCHEMA_VERSION,
            "actions": self.actions.tolist(),
            "mode": str(self.mode),
            "control_hz": float(self.control_hz),
            "done": bool(self.done),
            "info": dict(self.info),
        }

    @classmethod
    def from_json_dict(cls, payload: Dict[str, Any]) -> "ActionChunk":
        return cls(
            actions=np.asarray(payload["actions"], dtype=np.float32),
            mode=payload.get("mode", "absolute_28d"),
            control_hz=float(payload.get("control_hz", 20.0)),
            done=bool(payload.get("done", False)),
            info=dict(payload.get("info") or {}),
        )


@dataclass
class RolloutResult:
    """Structured telemetry returned after evaluating a VLA policy in DexGraspVLA Studio."""

    success: bool
    lift_cm: float
    peak_lift_cm: float
    steps: int
    self_collisions: int
    shield_triggers: int
    max_contact_force_n: float
    elapsed_s: float
    mean_policy_ms: float
    termination_reason: str
    policy_name: str = ""
    instruction: str = ""
    target_object: str = ""
    video_path: Optional[str] = None
    trajectory_qpos: List[List[float]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "success": bool(self.success),
            "lift_cm": round(float(self.lift_cm), 2),
            "peak_lift_cm": round(float(self.peak_lift_cm), 2),
            "steps": int(self.steps),
            "self_collisions": int(self.self_collisions),
            "shield_triggers": int(self.shield_triggers),
            "max_contact_force_n": round(float(self.max_contact_force_n), 2),
            "elapsed_s": round(float(self.elapsed_s), 3),
            "mean_policy_ms": round(float(self.mean_policy_ms), 2),
            "termination_reason": str(self.termination_reason),
            "policy_name": str(self.policy_name),
            "instruction": str(self.instruction),
            "target_object": str(self.target_object),
            "video_path": self.video_path,
        }
