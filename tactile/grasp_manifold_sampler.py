"""
Seeded Grasp-Manifold Sampler & Physics-Adaptive Engagement Ladder.

Replaces fixed whole-hand closure presets with a seeded continuous manifold over:
  - 10 finger-subset & palm-engagement modes across 3 physics levels:
      L1 (2f_pinch):      pinch_2f_th_ff, pinch_2f_th_mf, pinch_2f_th_rf, lateral_2f_key
      L2 (3f_tripod / 4-5f): tripod_3f_th_ff_mf, tripod_3f_th_mf_rf, precision_4f, fingertip_5f_cage
      L3 (palm_power):    power_palm_wrap, hook_4f_palm
  - 3 unused-finger posture variations:
      relaxed_extended (default — gently extended with slight natural arch + table clearance),
      splayed_high     (extended/lifted high for tight low-tabletop patches),
      tucked_curled    (gently curled inward when clutter limits lateral room).
  - Diverse surface patches, antipodal pairs, approach hemispheres, and palm rolls driven by `grasp_seed`.

Zero ML, zero object-name rules — decisions depend strictly on local geometry,
tabletop clearance, mass, friction, and CoM torque lever.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import mujoco
import numpy as np

from tactile.gpu_robot_kinematics import DIGIT_NAMES
from tactile.object_surface_model import ObjectPhysicsModel, _normalize
from teleop import SHADOW_ACT_LOWER, SHADOW_ACT_UPPER


@dataclass(frozen=True)
class GraspModeSpec:
    mode_id: str
    engagement_level: str          # "2f_pinch" | "3f_tripod" | "4f_5f_precision" | "palm_power"
    active_digits: Tuple[int, ...] # Subset of {0=TH, 1=FF, 2=MF, 3=RF, 4=LF}
    active_anchors: Tuple[int, ...]# Indices into GPURobotKinematics 25 palmar anchors
    uses_palm: bool
    max_width_m: float
    min_width_m: float
    est_force_cap_N: float
    parsimony_rank: int            # 1=minimal 2F .. 4=full palm power


GRASP_MODE_SPECS: Dict[str, GraspModeSpec] = {
    "pinch_2f_th_ff": GraspModeSpec(
        mode_id="pinch_2f_th_ff",
        engagement_level="2f_pinch",
        active_digits=(0, 1),
        active_anchors=(20, 21),
        uses_palm=False,
        min_width_m=0.004,
        max_width_m=0.048,
        est_force_cap_N=14.0,
        parsimony_rank=1,
    ),
    "pinch_2f_th_mf": GraspModeSpec(
        mode_id="pinch_2f_th_mf",
        engagement_level="2f_pinch",
        active_digits=(0, 2),
        active_anchors=(20, 22),
        uses_palm=False,
        min_width_m=0.004,
        max_width_m=0.048,
        est_force_cap_N=13.5,
        parsimony_rank=1,
    ),
    "pinch_2f_th_rf": GraspModeSpec(
        mode_id="pinch_2f_th_rf",
        engagement_level="2f_pinch",
        active_digits=(0, 3),
        active_anchors=(20, 23),
        uses_palm=False,
        min_width_m=0.004,
        max_width_m=0.045,
        est_force_cap_N=12.5,
        parsimony_rank=1,
    ),
    "lateral_2f_key": GraspModeSpec(
        mode_id="lateral_2f_key",
        engagement_level="2f_pinch",
        active_digits=(0, 1),
        active_anchors=(20, 6),
        uses_palm=False,
        min_width_m=0.004,
        max_width_m=0.036,
        est_force_cap_N=13.0,
        parsimony_rank=1,
    ),
    "tripod_3f_th_ff_mf": GraspModeSpec(
        mode_id="tripod_3f_th_ff_mf",
        engagement_level="3f_tripod",
        active_digits=(0, 1, 2),
        active_anchors=(20, 21, 22),
        uses_palm=False,
        min_width_m=0.006,
        max_width_m=0.065,
        est_force_cap_N=22.0,
        parsimony_rank=2,
    ),
    "tripod_3f_th_mf_rf": GraspModeSpec(
        mode_id="tripod_3f_th_mf_rf",
        engagement_level="3f_tripod",
        active_digits=(0, 2, 3),
        active_anchors=(20, 22, 23),
        uses_palm=False,
        min_width_m=0.006,
        max_width_m=0.065,
        est_force_cap_N=21.0,
        parsimony_rank=2,
    ),
    "precision_4f": GraspModeSpec(
        mode_id="precision_4f",
        engagement_level="4f_5f_precision",
        active_digits=(0, 1, 2, 3),
        active_anchors=(20, 21, 22, 23),
        uses_palm=False,
        min_width_m=0.010,
        max_width_m=0.082,
        est_force_cap_N=30.0,
        parsimony_rank=3,
    ),
    "fingertip_5f_cage": GraspModeSpec(
        mode_id="fingertip_5f_cage",
        engagement_level="4f_5f_precision",
        active_digits=(0, 1, 2, 3, 4),
        active_anchors=(20, 21, 22, 23, 24),
        uses_palm=False,
        min_width_m=0.015,
        max_width_m=0.092,
        est_force_cap_N=38.0,
        parsimony_rank=3,
    ),
    "power_palm_wrap": GraspModeSpec(
        mode_id="power_palm_wrap",
        engagement_level="palm_power",
        active_digits=(0, 1, 2, 3, 4),
        active_anchors=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17),
        uses_palm=True,
        min_width_m=0.014,
        max_width_m=0.105,
        est_force_cap_N=65.0,
        parsimony_rank=4,
    ),
    "hook_4f_palm": GraspModeSpec(
        mode_id="hook_4f_palm",
        engagement_level="palm_power",
        active_digits=(1, 2, 3, 4),
        active_anchors=(1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14),
        uses_palm=True,
        min_width_m=0.010,
        max_width_m=0.095,
        est_force_cap_N=52.0,
        parsimony_rank=4,
    ),
}

# Unused-digit posture presets in 18D Shadow Hand actuator space
UNUSED_POSTURE_CHOICES = ["relaxed_extended", "all_variations", "splayed_high", "tucked_curled"]
GRIP_STYLE_CHOICES = ["auto", "diverse", "2f_pinch", "3f_tripod", "4f_5f_precision", "palm_power"]

_UNUSED_FINGER_PRESETS_18D: Dict[str, np.ndarray] = {
    # Gently extended with slight natural arch so unused digits look natural & clear tabletop
    "relaxed_extended": np.array([
        -0.85, 0.35, 0.0, 0.15, 0.10,   # TH open/clear if unused
        0.0, 0.16, 0.32,                # FF slightly curved
        0.0, 0.18, 0.36,                # MF slightly curved
        0.0, 0.20, 0.38,                # RF slightly curved
        0.0, 0.0, 0.22, 0.40,           # LF slightly curved
    ], dtype=np.float64),
    # High lifted extension for low tabletop pinches
    "splayed_high": np.array([
        -0.95, 0.20, -0.05, 0.0, 0.0,
        -0.14, -0.10, 0.12,
        0.0, -0.12, 0.12,
        -0.08, -0.10, 0.14,
        0.0, -0.15, -0.08, 0.14,
    ], dtype=np.float64),
    # Compact curl for cluttered / confined gaps
    "tucked_curled": np.array([
        -0.65, 0.55, 0.0, 0.30, 0.35,
        0.0, 0.95, 1.45,
        0.0, 0.98, 1.50,
        0.0, 1.00, 1.55,
        0.05, 0.0, 1.00, 1.55,
    ], dtype=np.float64),
}

# Active pinch/wrap starting joint seeds in 18D (pre-optimization warm start per mode)
_ACTIVE_BASE_HAND_18D: Dict[str, np.ndarray] = {
    "pinch_2f_th_ff": np.array([
        0.50, 1.05, 0.05, 0.0, 0.0,
        -0.04, 0.60, 1.40,
        0.0, 0.18, 0.36,
        0.0, 0.20, 0.38,
        0.0, 0.0, 0.22, 0.40,
    ], dtype=np.float64),
    "pinch_2f_th_mf": np.array([
        0.65, 1.22, 0.05, 0.0, -0.20,
        0.0, 0.16, 0.32,
        0.0, 0.68, 1.50,
        0.0, 0.20, 0.38,
        0.0, 0.0, 0.22, 0.40,
    ], dtype=np.float64),
    "pinch_2f_th_rf": np.array([
        0.68, 1.22, 0.05, 0.0, -0.10,
        0.0, 0.16, 0.32,
        0.0, 0.18, 0.36,
        0.02, 0.60, 1.50,
        0.0, 0.0, 0.22, 0.40,
    ], dtype=np.float64),
    "lateral_2f_key": np.array([
        0.65, 0.96, 0.14, 0.25, 0.45,
        -0.10, 0.72, 1.05,
        0.0, 0.18, 0.36,
        0.0, 0.20, 0.38,
        0.0, 0.0, 0.22, 0.40,
    ], dtype=np.float64),
    "tripod_3f_th_ff_mf": np.array([
        0.50, 1.14, 0.05, 0.0, 0.0,
        -0.04, 0.65, 1.40,
        0.02, 0.65, 1.40,
        0.0, 0.20, 0.38,
        0.0, 0.0, 0.22, 0.40,
    ], dtype=np.float64),
    "tripod_3f_th_mf_rf": np.array([
        0.65, 1.18, 0.05, 0.0, -0.10,
        0.0, 0.16, 0.32,
        -0.02, 0.65, 1.45,
        0.02, 0.65, 1.45,
        0.0, 0.0, 0.22, 0.40,
    ], dtype=np.float64),
    "precision_4f": np.array([
        0.52, 1.05, 0.12, 0.32, 0.52,
        -0.06, 0.58, 0.88,
        0.0, 0.58, 0.88,
        0.04, 0.58, 0.88,
        0.0, 0.0, 0.22, 0.40,
    ], dtype=np.float64),
    "fingertip_5f_cage": np.array([
        0.55, 1.06, 0.12, 0.34, 0.54,
        -0.06, 0.55, 0.85,
        0.0, 0.55, 0.85,
        0.04, 0.55, 0.85,
        0.10, 0.06, 0.58, 0.88,
    ], dtype=np.float64),
    "power_palm_wrap": np.array([
        0.65, 1.12, 0.14, 0.45, 0.72,
        0.0, 0.82, 1.45,
        0.0, 0.82, 1.45,
        0.0, 0.82, 1.45,
        0.12, 0.0, 0.85, 1.48,
    ], dtype=np.float64),
    "hook_4f_palm": np.array([
        -0.85, 0.35, 0.0, 0.15, 0.10,
        0.0, 0.85, 1.50,
        0.0, 0.85, 1.50,
        0.0, 0.85, 1.50,
        0.10, 0.0, 0.88, 1.52,
    ], dtype=np.float64),
}

# Mode-specific grasp center offset in `rh_palm` local coordinates (tuned to real Shadow Hand cavity)
_MODE_LOCAL_CAVITY: Dict[str, np.ndarray] = {
    "pinch_2f_th_ff": np.array([0.0341, -0.0778, 0.1083], dtype=np.float64),
    "pinch_2f_th_mf": np.array([0.0136, -0.0786, 0.1039], dtype=np.float64),
    "pinch_2f_th_rf": np.array([0.0012, -0.0759, 0.1064], dtype=np.float64),
    "lateral_2f_key": np.array([0.024, -0.042, 0.128], dtype=np.float64),
    "tripod_3f_th_ff_mf": np.array([0.0246, -0.0801, 0.1053], dtype=np.float64),
    "tripod_3f_th_mf_rf": np.array([0.0089, -0.0777, 0.1075], dtype=np.float64),
    "precision_4f": np.array([0.012, -0.050, 0.135], dtype=np.float64),
    "fingertip_5f_cage": np.array([0.008, -0.048, 0.128], dtype=np.float64),
    "power_palm_wrap": np.array([0.006, -0.038, 0.094], dtype=np.float64),
    "hook_4f_palm": np.array([0.004, -0.042, 0.114], dtype=np.float64),
}


def build_palm_rot_from_approach(approach_dir: np.ndarray, knuckle_axis_hint: np.ndarray) -> np.ndarray:
    """
    Constructs palm SO(3) matrix matching `GPURobotKinematics` / `PhysicsGraspSynthesizer`:
      - `-Y_palm` points along `approach_dir` (palmar face points into object, dorsal `+Y_palm` away)
      - `+X_palm` aligns closely with `knuckle_axis_hint`
      - `+Z_palm = +X_palm x +Y_palm` points toward extended fingertips
    """
    a_hat = _normalize(np.asarray(approach_dir, dtype=np.float64))
    y_palm = -a_hat
    b = np.asarray(knuckle_axis_hint, dtype=np.float64)
    b_proj = b - float(np.dot(b, y_palm)) * y_palm
    if float(np.linalg.norm(b_proj)) < 1e-4:
        fb = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(y_palm[2]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        b_proj = fb - float(np.dot(fb, y_palm)) * y_palm
    x_palm = _normalize(b_proj)
    z_palm = _normalize(np.cross(x_palm, y_palm))
    x_palm = _normalize(np.cross(y_palm, z_palm))
    return np.column_stack([x_palm, y_palm, z_palm])


@dataclass
class SeededGraspBatch:
    palm_pos: np.ndarray              # (B, 3)
    palm_rot: np.ndarray              # (B, 3, 3)
    q_hand_init: np.ndarray           # (B, 18)
    unused_target_q: np.ndarray       # (B, 18)
    active_anchor_mask: np.ndarray    # (B, 25) bool
    active_digit_mask: np.ndarray     # (B, 5) bool
    uses_palm: np.ndarray             # (B,) bool
    mode_ids: List[str]
    engagement_levels: List[str]
    unused_styles: List[str]
    part_names: List[str]
    target_pts: np.ndarray            # (B, 3)
    local_widths: np.ndarray          # (B,)
    parsimony_ranks: np.ndarray       # (B,) int


def compose_initial_hand_pose(mode_id: str, unused_style: str) -> Tuple[np.ndarray, np.ndarray]:
    """Combines active-digit starting posture with the requested unused-finger variation."""
    spec = GRASP_MODE_SPECS[mode_id]
    base_act = _ACTIVE_BASE_HAND_18D[mode_id].copy()
    unused_full = _UNUSED_FINGER_PRESETS_18D.get(unused_style, _UNUSED_FINGER_PRESETS_18D["relaxed_extended"]).copy()
    q_init = unused_full.copy()
    from tactile.gpu_robot_kinematics import DIGIT_ACT_GROUPS
    for d_idx in spec.active_digits:
        for sl in DIGIT_ACT_GROUPS[d_idx]:
            q_init[sl] = base_act[sl]
    return q_init, unused_full


def _mode_suitability_weight(
    spec: GraspModeSpec,
    mass: float,
    mu_eff: float,
    local_width: float,
    local_len: float,
    lever_m: float,
    table_height: float,
    grip_style: str,
    is_compact_round: bool = False,
    exact_mode_id: Optional[str] = None,
) -> float:
    """Computes pure physics-driven mode weight at a candidate object patch."""
    if exact_mode_id is not None:
        return 1.0 if spec.mode_id == exact_mode_id else 0.0

    if grip_style in ("2f_pinch", "3f_tripod", "4f_5f_precision", "palm_power"):
        if spec.engagement_level != grip_style:
            return 0.0

    # Check aperture bounds with gentle soft margin
    if local_width > spec.max_width_m + 0.012 or local_width < spec.min_width_m - 0.002:
        return 0.0

    req_force_N = max(0.2, mass) * 11.8 / max(mu_eff, 0.15)
    lever_factor = 1.0 + 1.5 * max(0.0, lever_m - 0.015) / 0.04
    eff_demand_N = req_force_N * lever_factor
    force_ratio = eff_demand_N / max(spec.est_force_cap_N, 1.0)
    if force_ratio > 1.35:
        return 0.0

    if grip_style == "diverse":
        # Explore all feasible subsets evenly
        return 1.0 if force_ratio <= 1.0 else 0.35

    # `auto` physics-adapted escalation driven by actual force demand & span (not raw mu on tiny items)
    is_small_span = (local_width <= 0.038) and (local_len <= 0.046)
    is_thin_light = (local_width <= 0.036) and (mass <= 0.10) and (eff_demand_N <= 9.0)
    is_medium_or_heavy = (mass >= 0.14) or (local_width > 0.040) or (eff_demand_N > 10.5)

    w = 1.0
    if is_thin_light and not is_medium_or_heavy:
        if is_compact_round:
            if mu_eff < 0.85:
                if spec.engagement_level == "3f_tripod":
                    w = 4.2
                elif spec.engagement_level == "4f_5f_precision":
                    w = 1.2
                elif spec.engagement_level == "2f_pinch":
                    w = 0.0
                else:
                    w = 0.25
            else:
                if spec.engagement_level == "3f_tripod":
                    w = 3.8
                elif spec.engagement_level == "2f_pinch":
                    w = 1.8
                elif spec.engagement_level == "4f_5f_precision":
                    w = 0.55
                else:
                    w = 0.25
        else:
            if spec.engagement_level == "2f_pinch":
                w = 3.2
            elif spec.engagement_level == "3f_tripod":
                w = 2.6
            elif spec.engagement_level == "4f_5f_precision":
                w = 0.65
            else:
                w = 0.50 if table_height >= 0.014 else 0.15
    elif is_medium_or_heavy:
        if spec.engagement_level == "palm_power":
            w = 3.5
        elif spec.engagement_level == "4f_5f_precision":
            w = 2.0
        elif spec.engagement_level == "3f_tripod":
            w = 0.8 if force_ratio < 0.85 else 0.15
        else:
            w = 0.0
    else:
        if spec.engagement_level == "3f_tripod":
            w = 2.4
        elif spec.engagement_level == "4f_5f_precision":
            w = 2.0
        elif spec.engagement_level == "palm_power":
            w = 1.8
        else:
            w = 1.2

    # Span vs active finger count (~22 mm per finger along patch length)
    if grip_style == "auto":
        if (not spec.uses_palm) and local_len < 0.044 and len(spec.active_digits) == 4:
            w *= 0.22
        if (not spec.uses_palm) and local_len < 0.056 and len(spec.active_digits) >= 5:
            w *= 0.15
        if is_small_span and spec.uses_palm and not is_medium_or_heavy:
            w *= 0.25
    elif (not spec.uses_palm) and local_len < 0.025 and len(spec.active_digits) >= 4:
        w *= 0.45
    if (spec.mode_id == "power_palm_wrap") and local_width >= 0.045:
        w *= 1.35
    return max(0.0, float(w))


def sample_seeded_grasp_batch(
    obj_model: ObjectPhysicsModel,
    table_z: float = 0.0125,
    grasp_seed: int = 0,
    batch_size: int = 64,
    grip_style: str = "auto",
    unused_posture: str = "relaxed_extended",
    topology_filter: Optional[str] = None,
    clutter_obstacles: Optional[List[Tuple[np.ndarray, float]]] = None,
    exact_mode_id: Optional[str] = None,
) -> SeededGraspBatch:
    """
    Generates `batch_size` diverse, collision-aware seeded initial poses across
    `(surface_patch, finger_subset, unused_finger_style, approach_dir, palm_roll)`.
    """
    rng = np.random.default_rng(int(grasp_seed) & 0xFFFFFFFF)
    style_norm = (grip_style or "auto").strip().lower()
    unused_norm = (unused_posture or "relaxed_extended").strip().lower()
    topo_norm = (topology_filter or "auto").strip().lower()
    obstacles = clutter_obstacles or []

    # Map explicit legacy topology filters gently when requested
    if style_norm == "auto" and topo_norm == "precision_pinch":
        style_norm = "2f_pinch"
    elif style_norm == "auto" and topo_norm in ("top_envelop_wrap", "side_barrel_wrap", "com_top_wrap", "ref_top_wrap"):
        style_norm = "palm_power"

    rob_base_xy = np.array([-0.305, -0.20], dtype=np.float64)
    obj_to_rob_xy = _normalize(rob_base_xy - obj_model.com_world[:2], fallback=np.array([-1.0, 0.0]))
    rob_to_obj_xy = -obj_to_rob_xy

    # Collect surface patches from BOTH sub-parts AND antipodal surface pairs
    patches: List[Dict[str, object]] = []
    sorted_parts = sorted(obj_model.sub_parts, key=lambda p: (p.dist_to_com, -float(p.is_slender_handle)))
    for sp in sorted_parts:
        if sp.grasp_width > 0.105:
            continue
        u = sp.principal_axis.copy()
        if u[2] < 0.0:
            u = -u
        # Offset along principal axis proportionally to grasp_seed variation
        offsets = [0.0]
        if sp.grasp_length > 0.045:
            max_off = min(0.030, 0.25 * sp.grasp_length)
            offsets.extend([-max_off, max_off])
        for off in offsets:
            pt = sp.center_world + off * u
            # Estimate pinch axis perpendicular to longest axis
            if abs(float(u[2])) < 0.55:
                p_ax = _normalize(np.cross(u, np.array([0.0, 0.0, 1.0])))
            else:
                axes_xy = [sp.rot_world[:, 0], sp.rot_world[:, 1]]
                p_ax = _normalize(axes_xy[int(np.argmin(sp.extents[:2]))])
            h_above = max(0.005, float(sp.z_max - table_z))
            is_c_round = bool(
                sp.geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE)
                or (float(np.max(sp.extents)) / max(float(np.min(sp.extents)), 1e-4) < 1.25 and sp.grasp_width <= 0.045)
            )
            patches.append({
                "pt": pt,
                "part_name": sp.geom_name,
                "width": float(sp.grasp_width),
                "length": float(sp.grasp_length),
                "axis_long": u,
                "axis_pinch": p_ax,
                "mu": float(sp.mu_slide),
                "h_above": h_above,
                "is_horizontal": abs(float(u[2])) < 0.55,
                "is_compact_round": is_c_round,
            })

    root_round = bool(sorted_parts[0].geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE))
    for ap in obj_model.sample_antipodal_pairs(min_width=0.005, max_width=0.098, max_pairs=28):
        mid = np.asarray(ap["midpoint"], dtype=np.float64)
        ax = _normalize(np.asarray(ap["axis"], dtype=np.float64))
        b_perp = _normalize(np.cross(np.array([0.0, 0.0, 1.0]), ax), fallback=rob_to_obj_xy)
        patches.append({
            "pt": mid,
            "part_name": str(ap.get("part_name", sorted_parts[0].geom_name)),
            "width": float(ap["width"]),
            "length": max(0.025, float(sorted_parts[0].grasp_length)),
            "axis_long": b_perp,
            "axis_pinch": ax,
            "mu": float(ap.get("mu", sorted_parts[0].mu_slide)),
            "h_above": max(0.008, float(mid[2] - table_z) * 2.0),
            "is_horizontal": abs(float(sorted_parts[0].principal_axis[2])) < 0.55,
            "is_compact_round": root_round,
        })

    if not patches:
        patches.append({
            "pt": obj_model.com_world.copy(),
            "part_name": obj_model.sub_parts[0].geom_name,
            "width": min(0.075, obj_model.char_radius * 1.4),
            "length": max(0.035, obj_model.char_radius * 1.6),
            "axis_long": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "axis_pinch": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "mu": float(np.mean(obj_model.surface_mu)),
            "h_above": max(0.010, float(obj_model.aabb_max[2] - table_z)),
            "is_horizontal": True,
            "is_compact_round": root_round,
        })

    mode_keys = list(GRASP_MODE_SPECS.keys())
    unused_pool = ["relaxed_extended", "splayed_high", "tucked_curled"]

    palm_pos_l: List[np.ndarray] = []
    palm_rot_l: List[np.ndarray] = []
    q_hand_l: List[np.ndarray] = []
    unused_q_l: List[np.ndarray] = []
    anc_mask_l: List[np.ndarray] = []
    dig_mask_l: List[np.ndarray] = []
    uses_palm_l: List[bool] = []
    mode_id_l: List[str] = []
    eng_l: List[str] = []
    u_style_l: List[str] = []
    part_l: List[str] = []
    tgt_l: List[np.ndarray] = []
    wid_l: List[float] = []
    prank_l: List[int] = []

    B = max(16, int(batch_size))
    patch_scores = np.array(
        [math.exp(-float(np.linalg.norm(p["pt"] - obj_model.com_world)) / max(obj_model.char_radius, 0.025)) for p in patches],
        dtype=np.float64,
    )
    patch_probs = patch_scores / max(float(np.sum(patch_scores)), 1e-9)
    is_seed0 = (int(grasp_seed) == 0)
    seed_mode_order = rng.permutation(len(mode_keys))
    mode_counts: Dict[str, int] = {}

    for b_i in range(B):
        # First 4 slots ensure structured baseline coverage on seed 0 and seeded variation on seed > 0
        if is_seed0 and b_i < min(6, B // 4):
            p_idx = 0
        elif (not is_seed0) and b_i < 4:
            p_idx = int(rng.integers(0, min(len(patches), 3)))
        else:
            p_idx = int(rng.choice(len(patches), p=patch_probs))
        patch = patches[p_idx]
        pt = np.asarray(patch["pt"], dtype=np.float64).copy()
        w_loc = float(patch["width"])
        l_loc = float(patch["length"])
        u_long = np.asarray(patch["axis_long"], dtype=np.float64)
        u_pinch = np.asarray(patch["axis_pinch"], dtype=np.float64)
        if (not is_seed0) and b_i < 4 and len(patches) == 1:
            pt = pt + float(rng.uniform(-0.18, 0.18)) * min(l_loc, 0.08) * u_long
        h_loc = float(patch["h_above"])
        mu_loc = math.sqrt(max(float(patch["mu"]), 0.05) * 1.6)
        lever = float(np.linalg.norm(np.cross(pt - obj_model.com_world, np.array([0.0, 0.0, 1.0]))))

        weights = np.array(
            [
                _mode_suitability_weight(
                    GRASP_MODE_SPECS[mk],
                    obj_model.mass,
                    mu_loc,
                    w_loc,
                    l_loc,
                    lever,
                    h_loc,
                    style_norm,
                    is_compact_round=bool(patch.get("is_compact_round", False)),
                    exact_mode_id=exact_mode_id,
                )
                for mk in mode_keys
            ],
            dtype=np.float64,
        )
        if float(np.sum(weights)) <= 1e-9:
            # Fallback to power_palm_wrap / fingertip_5f_cage if nothing scored > 0
            weights = np.array(
                [1.0 if (style_norm == "auto" or GRASP_MODE_SPECS[mk].engagement_level == style_norm or mk == "power_palm_wrap") else 0.0 for mk in mode_keys],
                dtype=np.float64,
            )
            weights /= max(float(np.sum(weights)), 1e-9)
        else:
            weights /= float(np.sum(weights))

        # Cycle first slots over distinct feasible modes (canonical order on seed 0, permuted on seed > 0)
        if exact_mode_id is not None and exact_mode_id in GRASP_MODE_SPECS:
            mk = exact_mode_id
        elif is_seed0 and b_i == 0:
            mk = mode_keys[int(np.argmax(weights))]
        elif b_i < 4 and style_norm in ("auto", "diverse"):
            non_zero = [
                i for i in (range(len(mode_keys)) if is_seed0 else seed_mode_order.tolist())
                if weights[i] > 0.02
            ]
            mk = mode_keys[non_zero[b_i % len(non_zero)]] if non_zero else mode_keys[int(np.argmax(weights))]
        else:
            mk = mode_keys[int(rng.choice(len(mode_keys), p=weights))]

        m_cnt = mode_counts.get(mk, 0)
        mode_counts[mk] = m_cnt + 1
        spec = GRASP_MODE_SPECS[mk]
        if unused_norm == "all_variations":
            u_style = unused_pool[b_i % len(unused_pool)] if b_i < 6 else unused_pool[int(rng.integers(0, len(unused_pool)))]
        elif unused_norm in _UNUSED_FINGER_PRESETS_18D:
            u_style = unused_norm
        else:
            u_style = "relaxed_extended"

        # Choose knuckle axis & approach direction (keeping +Y_palm dorsal/wrist_cam UP & back toward robot base!)
        do_side = False
        if not spec.uses_palm:
            # For fingertip pinches & tripods, opposition aligns across object width while
            # alternating k_rot sign and azimuth-aligned fallback guarantees IK reachability on all object poses.
            az_knuckle_xy = np.array([-rob_to_obj_xy[1], rob_to_obj_xy[0], 0.0], dtype=np.float64)
            if b_i >= 4 and (b_i % 3 == 2):
                base_yaw = float(rng.uniform(-0.55, 0.55))
                k_h = _normalize(az_knuckle_xy, fallback=np.array([0.0, 1.0, 0.0], dtype=np.float64))
            else:
                if b_i >= 4:
                    base_yaw = float(rng.uniform(-0.45, 0.45)) if h_loc < 0.030 else float(rng.uniform(-0.65, 0.65))
                elif not is_seed0:
                    base_yaw = float(rng.uniform(-0.20, 0.20)) if h_loc < 0.030 else float(rng.uniform(-0.35, 0.35))
                else:
                    base_yaw = 0.0
                k_hint = _normalize(u_long if bool(patch["is_horizontal"]) else np.cross(np.array([0.0, 0.0, 1.0]), u_pinch))
                k_h = _normalize(
                    np.array([k_hint[0], k_hint[1], 0.0], dtype=np.float64),
                    fallback=az_knuckle_xy,
                )
            # Rotate k_h slightly with base_yaw
            c_y, s_y = math.cos(base_yaw), math.sin(base_yaw)
            k_rot = np.array([c_y * k_h[0] - s_y * k_h[1], s_y * k_h[0] + c_y * k_h[1], 0.0], dtype=np.float64)
            z_h = _normalize(np.cross(k_rot, np.array([0.0, 0.0, 1.0])))
            if float(np.dot(z_h[:2], rob_to_obj_xy)) < 0.0:
                k_rot = -k_rot
                z_h = -z_h
            if (b_i + int(grasp_seed)) % 2 == 1:
                k_rot = -k_rot
                z_h = -z_h
            # Low lying thin objects get controlled dorsal tilt matching level pinch seeds
            if h_loc < 0.030:
                tilt = 0.30 if b_i < 4 else float(rng.uniform(0.22, 0.40))
                roll_ang = float(rng.uniform(-0.08, 0.08)) if b_i >= 4 else 0.0
            else:
                tilt = 0.38 if b_i < 4 else float(rng.uniform(0.24, 0.58))
                roll_ang = float(rng.uniform(-0.22, 0.22)) if b_i >= 4 else 0.0
            a_dir = _normalize(-tilt * z_h + np.array([0.0, 0.0, -1.0]))
            # Small roll perturbation so fingers dip naturally into pinch gap
            R_p = build_palm_rot_from_approach(a_dir, k_rot)
            if abs(roll_ang) > 1e-4:
                cr, sr = math.cos(roll_ang), math.sin(roll_ang)
                R_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
                R_p = R_p @ R_roll
        else:
            # Power palm wrap or hook: allow angled/side approaches only on non-horizontal objects >= 3.5 cm tall
            can_side = (not bool(patch["is_horizontal"])) and (h_loc >= 0.035)
            if mk == "hook_4f_palm":
                do_side = can_side and ((b_i % 2 == 1) or rng.random() < 0.55)
            else:
                do_side = can_side and ((b_i % 3 == 1) or rng.random() < 0.45)
            if do_side:
                ang = math.atan2(rob_to_obj_xy[1], rob_to_obj_xy[0]) + (float(rng.uniform(-0.70, 0.70)) if b_i >= 4 else 0.0)
                elev = float(rng.uniform(-0.65, -0.28)) if mk == "hook_4f_palm" else float(rng.uniform(-0.68, -0.30))
                a_dir = _normalize(np.array([math.cos(ang), math.sin(ang), elev]))
                R_p = build_palm_rot_from_approach(a_dir, np.array([0.0, 0.0, 1.0]))
            else:
                az_knuckle_xy = np.array([-rob_to_obj_xy[1], rob_to_obj_xy[0], 0.0], dtype=np.float64)
                if b_i >= 4 and (b_i % 3 == 2):
                    k_base = _normalize(az_knuckle_xy, fallback=np.array([0.0, 1.0, 0.0], dtype=np.float64))
                else:
                    k_base = _normalize(np.array([u_long[0], u_long[1], 0.0]), fallback=az_knuckle_xy)
                if b_i >= 4:
                    yaw_j = float(rng.uniform(-0.55, 0.55))
                elif not is_seed0:
                    yaw_j = float(rng.uniform(-0.35, 0.35))
                else:
                    yaw_j = 0.0
                c_y, s_y = math.cos(yaw_j), math.sin(yaw_j)
                k_rot = np.array([c_y * k_base[0] - s_y * k_base[1], s_y * k_base[0] + c_y * k_base[1], 0.0])
                z_h = _normalize(np.cross(k_rot, np.array([0.0, 0.0, 1.0])))
                dot_z = float(np.dot(z_h[:2], rob_to_obj_xy))
                if dot_z < 0.0:
                    k_rot = -k_rot
                    z_h = -z_h
                if abs(dot_z) < 0.85 and (m_cnt + int(grasp_seed)) % 2 == 1:
                    k_rot = -k_rot
                    z_h = -z_h
                if (spec.uses_palm and h_loc < 0.042):
                    tilt = 0.42 if b_i < 4 else float(rng.uniform(0.32, 0.62))
                else:
                    tilt = float(rng.uniform(0.28, 0.55)) if b_i >= 4 else 0.34
                a_dir = _normalize(-tilt * z_h + np.array([0.0, 0.0, -1.0]))
                R_p = build_palm_rot_from_approach(a_dir, k_rot)

        tgt_pt = pt.copy()
        if not spec.uses_palm:
            if h_loc < 0.028:
                lo_z = table_z + min(0.0055, 0.45 * h_loc)
                hi_z = max(lo_z, table_z + 0.52 * h_loc)
                tgt_pt[2] = float(np.clip(tgt_pt[2], lo_z, hi_z))
            else:
                tgt_pt[2] = max(float(tgt_pt[2]), table_z + 0.005)
        elif h_loc < 0.042:
            tgt_pt[2] = max(float(tgt_pt[2]), table_z + 0.012)
        else:
            tgt_pt[2] = max(float(tgt_pt[2]), table_z + 0.022)
        if (not bool(patch["is_horizontal"])) and h_loc >= 0.080 and w_loc <= 0.040 and (not (spec.uses_palm and do_side)):
            tgt_pt[2] = max(float(tgt_pt[2]), table_z + max(0.065, h_loc - 0.030))
        local_cav = _MODE_LOCAL_CAVITY[mk].copy()
        if mk == "power_palm_wrap":
            local_cav[2] += min(0.016, 0.35 * max(0.0, w_loc - 0.020))
        p_pos = tgt_pt - R_p @ local_cav
        # Ensure palm starts above safe tabletop height & clear of nearby clutter
        if not spec.uses_palm:
            min_palm_z = table_z + 0.042
        elif h_loc < 0.042:
            min_palm_z = table_z + 0.030
        else:
            min_palm_z = table_z + 0.038
        if p_pos[2] < min_palm_z:
            p_pos[2] = min_palm_z
        for obs_p, obs_r in obstacles:
            dxy = p_pos[:2] - obs_p[:2]
            dn = float(np.linalg.norm(dxy))
            if dn < (obs_r + 0.035) and p_pos[2] < (obs_p[2] + 0.09):
                p_pos[:2] += (dxy / max(dn, 1e-4)) * ((obs_r + 0.040) - dn)

        q_h, u_h = compose_initial_hand_pose(mk, u_style)
        if b_i >= 4:
            jitter = rng.normal(0.0, 0.06, size=18)
            for d_i in range(5):
                if d_i not in spec.active_digits:
                    from tactile.gpu_robot_kinematics import DIGIT_ACT_GROUPS
                    for sl in DIGIT_ACT_GROUPS[d_i]:
                        jitter[sl] = 0.0
            q_h = np.clip(q_h + jitter, -1.0, 2.5)

        a_mask = np.zeros(25, dtype=bool)
        a_mask[list(spec.active_anchors)] = True
        d_mask = np.zeros(5, dtype=bool)
        d_mask[list(spec.active_digits)] = True

        palm_pos_l.append(p_pos)
        palm_rot_l.append(R_p)
        q_hand_l.append(q_h)
        unused_q_l.append(u_h)
        anc_mask_l.append(a_mask)
        dig_mask_l.append(d_mask)
        uses_palm_l.append(spec.uses_palm)
        mode_id_l.append(mk)
        eng_l.append(spec.engagement_level)
        u_style_l.append(u_style)
        part_l.append(str(patch["part_name"]))
        tgt_l.append(tgt_pt)
        wid_l.append(w_loc)
        prank_l.append(spec.parsimony_rank)

    return SeededGraspBatch(
        palm_pos=np.stack(palm_pos_l).astype(np.float32),
        palm_rot=np.stack(palm_rot_l).astype(np.float32),
        q_hand_init=np.stack(q_hand_l).astype(np.float32),
        unused_target_q=np.stack(unused_q_l).astype(np.float32),
        active_anchor_mask=np.stack(anc_mask_l),
        active_digit_mask=np.stack(dig_mask_l),
        uses_palm=np.array(uses_palm_l, dtype=bool),
        mode_ids=mode_id_l,
        engagement_levels=eng_l,
        unused_styles=u_style_l,
        part_names=part_l,
        target_pts=np.stack(tgt_l).astype(np.float64),
        local_widths=np.array(wid_l, dtype=np.float64),
        parsimony_ranks=np.array(prank_l, dtype=np.int32),
    )


def format_finger_label(active_digits: Tuple[str, ...], uses_palm: bool) -> str:
    base = "+".join(active_digits) if active_digits else "None"
    return f"{base}+Palm" if uses_palm else base
