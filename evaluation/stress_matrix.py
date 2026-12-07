"""
Deterministic Full-Matrix Test Specification (117,504 Tests) & Strict Verdicts.

Enumerates the full Cartesian product of:
  17 objects (all GUI procedural + mesh objects)
  x 144 physical configurations per object (3 mass x 3 friction x 4 poses x 4 clutter)
  x 48 hand/skill interactions per configuration:
      - 30 Pick: 10 exact finger-subset modes x 3 unused-finger postures
      -  4 Place: auto grasp + 4 GUI place presets (left bin, table left/center/right)
      - 12 Push: 4 angles (0, 90, 180, 270 deg) x 3 (distance, posture) recipes
      -  2 Multi-Regrasp: slip_drop_regrasp + push_drift_regrasp

Total = 17 * 144 * 48 = 117,504 deterministic scenarios.
"""

from dataclasses import dataclass
import hashlib
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


STRESS_OBJECTS: Tuple[str, ...] = (
    "dumbbell",
    "pen (thin lying)",
    "mug",
    "bottle",
    "t_tool",
    "box_small",
    "box_medium",
    "box_flat",
    "cylinder_slender",
    "cylinder_can",
    "cylinder_disk",
    "sphere_small",
    "sphere_medium",
    "sphere_large",
    "capsule",
    "soda_can (mesh)",
    "chips_packet (mesh)",
)

OBJECT_SLUG_MAP: Dict[str, str] = {
    "dumbbell": "dumbbell",
    "pen (thin lying)": "pen",
    "mug": "mug",
    "bottle": "bottle",
    "t_tool": "t_tool",
    "box_small": "box_small",
    "box_medium": "box_medium",
    "box_flat": "box_flat",
    "cylinder_slender": "cylinder_slender",
    "cylinder_can": "cylinder_can",
    "cylinder_disk": "cylinder_disk",
    "sphere_small": "sphere_small",
    "sphere_medium": "sphere_medium",
    "sphere_large": "sphere_large",
    "capsule": "capsule",
    "soda_can (mesh)": "soda_can",
    "chips_packet (mesh)": "chips_packet",
}
SLUG_TO_OBJECT: Dict[str, str] = {v: k for k, v in OBJECT_SLUG_MAP.items()}

MASS_REGIMES: Tuple[Tuple[str, float], ...] = (
    ("light", 0.50),
    ("nominal", 1.00),
    ("heavy", 2.20),
)

FRICTION_REGIMES: Tuple[Tuple[str, float], ...] = (
    ("slippery", 0.30),
    ("nominal", 0.80),
    ("grippy", 1.35),
)

# (pose_label, roll_deg, pitch_deg, yaw_deg, spawn_x, spawn_y)
POSE_REGIMES: Tuple[Tuple[str, float, float, float, float, float], ...] = (
    ("upright", 0.0, 0.0, 0.0, 0.23, 0.00),
    ("lying_x", 90.0, 0.0, 35.0, 0.24, -0.04),
    ("lying_y", 0.0, 90.0, -40.0, 0.22, 0.05),
    ("tilted", 35.0, 25.0, 60.0, 0.25, -0.02),
)

CLUTTER_REGIMES: Tuple[int, ...] = (0, 1, 2, 3)

EXACT_FINGER_MODES: Tuple[str, ...] = (
    "pinch_2f_th_ff",
    "pinch_2f_th_mf",
    "pinch_2f_th_rf",
    "lateral_2f_key",
    "tripod_3f_th_ff_mf",
    "tripod_3f_th_mf_rf",
    "precision_4f",
    "fingertip_5f_cage",
    "power_palm_wrap",
    "hook_4f_palm",
)

UNUSED_POSTURES: Tuple[str, ...] = (
    "relaxed_extended",
    "splayed_high",
    "tucked_curled",
)

PLACE_TARGETS: Tuple[Tuple[str, Tuple[float, float, float]], ...] = (
    ("left_bin", (-0.125, 0.00, -0.050)),
    ("table_left", (0.20, -0.14, 0.013)),
    ("table_center", (0.23, 0.00, 0.013)),
    ("table_right", (0.20, 0.14, 0.013)),
)

PUSH_ANGLES_DEG: Tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
PUSH_RECIPES: Tuple[Tuple[float, str], ...] = (
    (0.08, "auto"),
    (0.10, "flat_ridge"),
    (0.10, "cupped_cradle"),
)

REGRASP_MODES: Tuple[str, ...] = (
    "slip_drop_regrasp",
    "push_drift_regrasp",
)


@dataclass(frozen=True)
class InteractionSpec:
    inter_idx: int
    family: str  # "pick" | "place" | "push" | "regrasp"
    label: str
    exact_mode_id: Optional[str] = None
    unused_posture: str = "relaxed_extended"
    place_label: Optional[str] = None
    place_xyz: Optional[Tuple[float, float, float]] = None
    push_angle_deg: float = 0.0
    push_distance_m: float = 0.0
    push_posture: str = "auto"
    regrasp_mode: Optional[str] = None


def _build_interactions() -> Tuple[InteractionSpec, ...]:
    specs: List[InteractionSpec] = []
    idx = 0
    for mode_id in EXACT_FINGER_MODES:
        for posture in UNUSED_POSTURES:
            specs.append(
                InteractionSpec(
                    inter_idx=idx,
                    family="pick",
                    label=f"pick/{mode_id}/{posture}",
                    exact_mode_id=mode_id,
                    unused_posture=posture,
                )
            )
            idx += 1
    for p_lbl, p_xyz in PLACE_TARGETS:
        specs.append(
            InteractionSpec(
                inter_idx=idx,
                family="place",
                label=f"place/{p_lbl}",
                place_label=p_lbl,
                place_xyz=p_xyz,
            )
        )
        idx += 1
    for ang in PUSH_ANGLES_DEG:
        for dist_m, post_m in PUSH_RECIPES:
            specs.append(
                InteractionSpec(
                    inter_idx=idx,
                    family="push",
                    label=f"push/{int(ang)}deg/{int(round(dist_m * 100))}cm/{post_m}",
                    push_angle_deg=ang,
                    push_distance_m=dist_m,
                    push_posture=post_m,
                )
            )
            idx += 1
    for rm in REGRASP_MODES:
        specs.append(
            InteractionSpec(
                inter_idx=idx,
                family="regrasp",
                label=f"regrasp/{rm}",
                regrasp_mode=rm,
            )
        )
        idx += 1
    return tuple(specs)


INTERACTIONS: Tuple[InteractionSpec, ...] = _build_interactions()
PHYS_CONFIGS_PER_OBJECT: int = len(MASS_REGIMES) * len(FRICTION_REGIMES) * len(POSE_REGIMES) * len(CLUTTER_REGIMES)
INTERACTIONS_PER_CONFIG: int = len(INTERACTIONS)
TESTS_PER_OBJECT: int = PHYS_CONFIGS_PER_OBJECT * INTERACTIONS_PER_CONFIG
TOTAL_STRESS_TESTS: int = len(STRESS_OBJECTS) * TESTS_PER_OBJECT

assert PHYS_CONFIGS_PER_OBJECT == 144
assert INTERACTIONS_PER_CONFIG == 48
assert TESTS_PER_OBJECT == 6912
assert TOTAL_STRESS_TESTS == 117504


@dataclass(frozen=True)
class StressCase:
    """Single deterministic test case from the 117,504-case GUI matrix."""

    test_id: str
    global_idx: int
    obj_idx: int
    object_name: str
    object_slug: str
    phys_idx: int
    inter_idx: int
    mass_label: str
    mass_scale: float
    friction_label: str
    friction_mu: float
    pose_label: str
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    spawn_xy: Tuple[float, float]
    clutter_count: int
    interaction: InteractionSpec

    @property
    def family(self) -> str:
        return self.interaction.family

    @property
    def push_distance_m(self) -> float:
        return self.interaction.push_distance_m


def _build_case(obj_idx: int, phys_idx: int, inter_idx: int) -> StressCase:
    object_name = STRESS_OBJECTS[obj_idx]
    slug = OBJECT_SLUG_MAP[object_name]

    rem = phys_idx
    clutter_i = rem % len(CLUTTER_REGIMES)
    rem //= len(CLUTTER_REGIMES)
    pose_i = rem % len(POSE_REGIMES)
    rem //= len(POSE_REGIMES)
    fric_i = rem % len(FRICTION_REGIMES)
    rem //= len(FRICTION_REGIMES)
    mass_i = rem % len(MASS_REGIMES)

    mass_lbl, mass_scale = MASS_REGIMES[mass_i]
    fric_lbl, fric_mu = FRICTION_REGIMES[fric_i]
    pose_lbl, roll_d, pitch_d, yaw_d, sx, sy = POSE_REGIMES[pose_i]
    clutter_n = CLUTTER_REGIMES[clutter_i]
    inter = INTERACTIONS[inter_idx]

    global_idx = obj_idx * TESTS_PER_OBJECT + phys_idx * INTERACTIONS_PER_CONFIG + inter_idx
    test_id = f"{slug}__p{phys_idx:03d}__i{inter_idx:02d}"
    return StressCase(
        test_id=test_id,
        global_idx=global_idx,
        obj_idx=obj_idx,
        object_name=object_name,
        object_slug=slug,
        phys_idx=phys_idx,
        inter_idx=inter_idx,
        mass_label=mass_lbl,
        mass_scale=mass_scale,
        friction_label=fric_lbl,
        friction_mu=fric_mu,
        pose_label=pose_lbl,
        roll_deg=roll_d,
        pitch_deg=pitch_d,
        yaw_deg=yaw_d,
        spawn_xy=(sx, sy),
        clutter_count=clutter_n,
        interaction=inter,
    )


def case_from_test_id(test_id: str) -> StressCase:
    """Reconstructs exact `StressCase` from `<object_slug>__p<phys:03d>__i<inter:02d>`."""
    parts = test_id.strip().split("__")
    if len(parts) != 3 or not parts[1].startswith("p") or not parts[2].startswith("i"):
        raise ValueError(f"Invalid stress test_id format: {test_id!r}")
    slug = parts[0]
    if slug not in SLUG_TO_OBJECT:
        raise ValueError(f"Unknown object slug {slug!r} in test_id {test_id!r}")
    obj_name = SLUG_TO_OBJECT[slug]
    obj_idx = STRESS_OBJECTS.index(obj_name)
    phys_idx = int(parts[1][1:])
    inter_idx = int(parts[2][1:])
    if not (0 <= phys_idx < PHYS_CONFIGS_PER_OBJECT and 0 <= inter_idx < INTERACTIONS_PER_CONFIG):
        raise ValueError(f"Out-of-range indices in test_id {test_id!r}")
    return _build_case(obj_idx, phys_idx, inter_idx)


def iter_object_cases(object_name: str, max_cases: Optional[int] = None) -> List[StressCase]:
    """
    Returns ordered `StressCase` list for `object_name`.
    When `max_cases` is supplied (< 6912), stratifies deterministically across all
    4 interaction families (`pick`, `place`, `push`, `regrasp`) and physical regimes
    so local dry-runs exercise every capability evenly.
    """
    if object_name not in OBJECT_SLUG_MAP:
        raise ValueError(f"Unknown stress object: {object_name!r}")
    obj_idx = STRESS_OBJECTS.index(object_name)
    if max_cases is None or max_cases >= TESTS_PER_OBJECT:
        return [
            _build_case(obj_idx, p_i, i_i)
            for p_i in range(PHYS_CONFIGS_PER_OBJECT)
            for i_i in range(INTERACTIONS_PER_CONFIG)
        ]

    target_n = max(1, int(max_cases))
    # Deterministic physics indices spread evenly across 144 configs
    if target_n >= INTERACTIONS_PER_CONFIG:
        n_phys = max(1, target_n // INTERACTIONS_PER_CONFIG)
        phys_ids = [int(round(i * (PHYS_CONFIGS_PER_OBJECT - 1) / max(1, n_phys - 1))) for i in range(n_phys)]
        # Deduplicate preserving order
        seen = set()
        phys_uniq = []
        for p in phys_ids:
            if p not in seen:
                seen.add(p)
                phys_uniq.append(p)
        p_cur = 0
        while len(phys_uniq) < n_phys:
            if p_cur not in seen:
                seen.add(p_cur)
                phys_uniq.append(p_cur)
            p_cur += 1
        out: List[StressCase] = []
        for p_i in phys_uniq:
            for i_i in range(INTERACTIONS_PER_CONFIG):
                out.append(_build_case(obj_idx, p_i, i_i))
                if len(out) >= target_n:
                    return out
        # Fill any remainder from next unused phys_idx
        while p_cur < PHYS_CONFIGS_PER_OBJECT and len(out) < target_n:
            if p_cur not in seen:
                for i_i in range(INTERACTIONS_PER_CONFIG):
                    out.append(_build_case(obj_idx, p_cur, i_i))
                    if len(out) >= target_n:
                        return out
            p_cur += 1
        return out

    # Sub-48 budget: pick balanced interactions across all 4 families & diverse phys_idx
    pick_ids = [i for i, it in enumerate(INTERACTIONS) if it.family == "pick"]
    place_ids = [i for i, it in enumerate(INTERACTIONS) if it.family == "place"]
    push_ids = [i for i, it in enumerate(INTERACTIONS) if it.family == "push"]
    regrasp_ids = [i for i, it in enumerate(INTERACTIONS) if it.family == "regrasp"]
    pools = [pick_ids, place_ids, push_ids, regrasp_ids]
    out_small: List[StressCase] = []
    cursors = [0, 0, 0, 0]
    k = 0
    while len(out_small) < target_n:
        pool = pools[k % 4]
        i_i = pool[cursors[k % 4] % len(pool)]
        cursors[k % 4] += max(1, len(pool) // max(1, target_n // 4))
        p_i = (k * 17) % PHYS_CONFIGS_PER_OBJECT
        out_small.append(_build_case(obj_idx, p_i, i_i))
        k += 1
    return out_small


def deterministic_clutter_seed(object_slug: str, phys_idx: int) -> int:
    digest = hashlib.blake2b(f"{object_slug}:{phys_idx}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def evaluate_strict_verdict(case: StressCase, metrics: Dict[str, Any]) -> Tuple[bool, List[str], str]:
    """
    Applies the strict pass/fail verdict gates approved for the 117,504-test sweep.

    Returns:
        (passed, reasons_list, primary_failure_tag)
    """
    reasons: List[str] = []
    has_nan = bool(metrics.get("has_nan", False))
    if has_nan:
        reasons.append("SIM_NAN")

    if int(metrics.get("danger_sc_count", 0)) > 0:
        reasons.append("SELF_COLLISION")
    if float(metrics.get("min_wrist_cam_clear_m", -1.0)) < 0.014:
        reasons.append("CAM_COLLISION")
    if float(metrics.get("min_arm_clear_m", -1.0)) < 0.008:
        reasons.append("ARM_COLLISION")
    if case.clutter_count > 0 and float(metrics.get("max_clutter_disp_m", 0.0)) > 0.020:
        reasons.append("CLUTTER_KNOCK")

    fam = case.family
    if fam == "pick":
        if not bool(metrics.get("plan_success", False)):
            reasons.append("PLAN_NO_CAND")
        elif float(metrics.get("ik_pos_err_m", 0.0)) > 0.025 or float(metrics.get("ik_rot_err_rad", 0.0)) > 0.32:
            reasons.append("IK_UNREACHABLE")
        if float(metrics.get("final_lift_m", -1.0)) < 0.080:
            reasons.append("LIFT_TOO_LOW")
        if float(metrics.get("hold_drop_m", 0.0)) > 0.010:
            reasons.append("SLIP_HOLD_DROP")
        if float(metrics.get("pre_knock_disp_m", 0.0)) > 0.012:
            reasons.append("PRE_KNOCK")
        if float(metrics.get("max_arm_skin_N", 0.0)) > 18.0:
            reasons.append("ARM_SKIN_OVERFORCE")

    elif fam == "place":
        if not bool(metrics.get("plan_success", False)):
            reasons.append("PLAN_NO_CAND")
        if float(metrics.get("pick_peak_lift_m", -1.0)) < 0.080:
            reasons.append("LIFT_TOO_LOW")
        if float(metrics.get("place_xy_err_m", 9.9)) > 0.040:
            reasons.append("PLACE_XY_MISS")
        if float(metrics.get("final_speed_mps", 9.9)) > 0.020 or float(metrics.get("final_z_m", -9.9)) < -0.065:
            reasons.append("PLACE_UNSETTLED")

    elif fam == "push":
        if not bool(metrics.get("plan_success", False)):
            reasons.append("PUSH_PLAN_FAIL")
        req_fwd = 0.65 * float(case.push_distance_m)
        if float(metrics.get("push_fwd_disp_m", -1.0)) < req_fwd:
            reasons.append("PUSH_SHORT")
        if float(metrics.get("push_lat_drift_m", 9.9)) > 0.030:
            reasons.append("PUSH_DRIFT")
        if bool(metrics.get("is_upright_tippable", False)) and float(metrics.get("max_tilt_deg", 0.0)) > 15.0:
            reasons.append("PUSH_TIP")

    elif fam == "regrasp":
        if float(metrics.get("pose_detect_err_m", 9.9)) > 0.002:
            reasons.append("POSE_DETECT_ERR")
        if int(metrics.get("attempts_used", 99)) > 3:
            reasons.append("REGRASP_EXHAUSTED")
        if float(metrics.get("final_lift_m", -1.0)) < 0.080:
            reasons.append("LIFT_TOO_LOW")
        if float(metrics.get("hold_drop_m", 0.0)) > 0.010:
            reasons.append("SLIP_HOLD_DROP")
        if float(metrics.get("max_arm_skin_N", 0.0)) > 18.0:
            reasons.append("ARM_SKIN_OVERFORCE")

    else:
        reasons.append(f"UNKNOWN_FAMILY:{fam}")

    passed = len(reasons) == 0
    primary = "PASS" if passed else reasons[0]
    return passed, reasons, primary
