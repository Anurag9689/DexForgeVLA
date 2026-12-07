"""
Chunked GPU Parallel `mujoco_warp` Rollout Environment for EGGROLL Evolution.

Supports all 17 stress objects across Pick, Place, and Push skills, using a fixed
chunk width (`W=8` locally on 4 GiB RTX 3050, scalable to `W=64..256` on Cloud L4/A100),
Common-Random-Number mirror pairs, optional LRU GPU slot residency, and CPU scenario
disk caching for fast Spot VM recovery.
"""

from dataclasses import dataclass
import gc
import hashlib
import logging
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

from diagnostics.verbose_logger import log_anomaly, log_event, log_exception
from evolution.eggroll import EggrollPerturbationCache, prepare_perturbation_cache
from evolution.fitness import (
    PickEpisodeMetrics,
    PlaceEpisodeMetrics,
    PushEpisodeMetrics,
    compute_pick_fitness,
    compute_place_fitness_from_metrics,
    compute_push_fitness_from_metrics,
)
from evolution.physics_audit import (
    apply_shake_wrench_gpu,
    audit_contact_opposition_cpu,
    audit_contact_opposition_gpu,
    build_hand_geom_digit_map,
    build_shake_wrench_schedule,
)
from evolution.replay_pool import HardCaseRecord
from evolution.tactile_engine import (
    BOOKMARK_PHASE_TO_SLOT,
    PhaseTactileNeuralEngine,
    SensorLayout,
    apply_reflex_and_wiggle,
    build_sensor_obs_148d_gpu,
)
from grabability.vector_fields import DEFAULT_XML_PATH, TABLE_Z, build_grabable_object
from tactile.physics_grasp_synthesizer import PhysicsGraspSynthesizer
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER
from teleop.retargeting import apply_hand_18d_to_qpos


SCENARIO_CACHE_VERSION: int = 3
_SCENARIO_CACHE_HASH_RELPATHS: Tuple[str, ...] = (
    "franka_shadow_scene.xml",
    "tactile/physics_grasp_synthesizer.py",
    "tactile/wrench_space.py",
    "tactile/gpu_mjwarp_verifier.py",
    "grabability/vector_fields.py",
    "grabability/energy_and_closure.py",
    "evolution/warp_es_env.py",
)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def compute_scenario_cache_fingerprint(
    repo_root: Optional[str] = None,
    extra_paths: Sequence[str] = (),
) -> str:
    """Computes a SHA-256 fingerprint across scene XML, planner/grabability, and Warp env sources."""
    base_dir = repo_root or _REPO_ROOT
    h = hashlib.sha256()
    for rel in list(_SCENARIO_CACHE_HASH_RELPATHS) + [str(p) for p in extra_paths]:
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        abs_p = rel if os.path.isabs(rel) else os.path.join(base_dir, rel)
        try:
            with open(abs_p, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
        except OSError:
            h.update(b"<missing>")
        h.update(b"\0")
    return h.hexdigest()[:16]


def _quat_mul_wxyz(q1: Sequence[float], q2: Sequence[float]) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_z_wxyz(yaw_rad: float) -> np.ndarray:
    h = 0.5 * float(yaw_rad)
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float64)


def _cosine_schedule(q0: np.ndarray, q1: np.ndarray, n_ticks: int) -> np.ndarray:
    """Returns `(n_ticks, D)` cosine-eased trajectory excluding t=0 and ending at q1."""
    n = max(1, int(n_ticks))
    t = np.linspace(1.0 / n, 1.0, n, dtype=np.float32)[:, None]
    w = 0.5 * (1.0 - np.cos(math.pi * t))
    return (1.0 - w) * q0[None, :] + w * q1[None, :]


def _is_rot_symmetric_object(object_name: str) -> bool:
    return (
        ("sphere" in object_name)
        or ("cylinder" in object_name)
        or object_name in ("bottle", "soda_can")
    )


def _assemble_phase_schedule(
    seg_specs: Sequence[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...], torch.Tensor, Tuple[Optional[int], ...]]:
    """Builds `(base_targets_t, phase_ids_t, phase_ids_py, phase_prog_t, bookmark_slots)`."""
    arm_segs: List[np.ndarray] = []
    hand_segs: List[np.ndarray] = []
    pid_segs: List[np.ndarray] = []
    prog_segs: List[np.ndarray] = []
    bm_slots: List[Optional[int]] = []

    for ph_id, n_tk, a0, a1, h0, h1 in seg_specs:
        n = int(n_tk)
        arm_segs.append(_cosine_schedule(np.asarray(a0, dtype=np.float32), np.asarray(a1, dtype=np.float32), n))
        hand_segs.append(_cosine_schedule(np.asarray(h0, dtype=np.float32), np.asarray(h1, dtype=np.float32), n))
        pid_segs.append(np.full(n, int(ph_id), dtype=np.int64))
        prog_segs.append(np.linspace(1.0 / n, 1.0, n, dtype=np.float32))
        for k in range(n):
            if k == n - 1 and int(ph_id) in BOOKMARK_PHASE_TO_SLOT:
                bm_slots.append(BOOKMARK_PHASE_TO_SLOT[int(ph_id)])
            else:
                bm_slots.append(None)

    base_25_np = np.concatenate(
        [np.concatenate(arm_segs, axis=0), np.concatenate(hand_segs, axis=0)],
        axis=1,
    )
    pid_all = np.concatenate(pid_segs)
    return (
        torch.tensor(base_25_np, dtype=torch.float32, device=device),
        torch.tensor(pid_all, dtype=torch.int64, device=device),
        tuple(int(x) for x in pid_all),
        torch.tensor(np.concatenate(prog_segs), dtype=torch.float32, device=device),
        tuple(bm_slots),
    )


@dataclass
class BaseGraspScenario:
    """Pre-planned nominal mechanical Pick trajectory & settled MuJoCo start state."""

    object_name: str
    scenario_id: int
    nominal_yaw_deg: float
    pre_qpos: np.ndarray
    obj_init_pos: np.ndarray
    obj_nominal_quat_wxyz: np.ndarray
    target_bid: int
    target_qpos_adr: int
    base_body_mass: np.ndarray
    base_body_inertia: np.ndarray
    base_geom_friction: np.ndarray
    target_geom_ids: np.ndarray
    q_arm_pre: np.ndarray
    q_arm_grasp: np.ndarray
    q_arm_lift: np.ndarray
    q_hand_pre: np.ndarray
    q_hand_probe: np.ndarray
    q_hand_grasp: np.ndarray
    base_targets_t: torch.Tensor
    phase_ids_t: torch.Tensor
    phase_ids_py: Tuple[int, ...]
    phase_prog_t: torch.Tensor
    bookmark_slots: Tuple[Optional[int], ...]


@dataclass
class BasePlaceScenario:
    """Pre-planned nominal mechanical Place trajectory starting from a held object."""

    object_name: str
    scenario_id: int
    place_label: str
    held_qpos: np.ndarray
    q_arm_start: np.ndarray
    q_hand_hold: np.ndarray
    target_xyz: np.ndarray
    expected_rest_z: float
    init_obj_axis_z: np.ndarray
    is_rot_symmetric: bool
    base_targets_t: torch.Tensor
    phase_ids_t: torch.Tensor
    phase_ids_py: Tuple[int, ...]
    phase_prog_t: torch.Tensor
    bookmark_slots: Tuple[Optional[int], ...]
    transit_end_tick: int = 15
    lower_end_tick: int = 33
    release_start_tick: int = 34
    is_horiz_rod: bool = False
    horiz_axis_body: Optional[np.ndarray] = None
    rest_z_sign: float = 1.0

    def __post_init__(self) -> None:
        if self.horiz_axis_body is None:
            self.horiz_axis_body = np.zeros(3, dtype=np.float32)
        else:
            self.horiz_axis_body = np.asarray(self.horiz_axis_body, dtype=np.float32).reshape(3)


@dataclass
class BasePushScenario:
    """Pre-planned nominal mechanical Push trajectory starting on settled tabletop."""

    object_name: str
    scenario_id: int
    push_angle_deg: float
    pre_qpos: np.ndarray
    obj_init_pos: np.ndarray
    obj_nominal_quat_wxyz: np.ndarray
    push_dir_xy: np.ndarray
    target_dist_m: float
    init_obj_axis_z: np.ndarray
    is_tippable: bool
    q_arm_pre: np.ndarray
    q_hand_push: np.ndarray
    base_targets_t: torch.Tensor
    phase_ids_t: torch.Tensor
    phase_ids_py: Tuple[int, ...]
    phase_prog_t: torch.Tensor
    bookmark_slots: Tuple[Optional[int], ...]


@dataclass
class JitteredTrial:
    """One concrete scene randomization around a nominal scenario."""

    object_name: str
    scenario_id: int
    dx_m: float = 0.0
    dy_m: float = 0.0
    dyaw_rad: float = 0.0
    mass_scale: float = 1.0
    slide_fric_scale: float = 1.0
    hard_case_id: Optional[str] = None
    tag: str = ""
    skill: str = "pick"
    dz_place_m: float = 0.0


class WarpObjectSlot:
    """Compiled `mujoco_warp` physics instance + Pick/Place/Push plans for one object class."""

    PHASE_DURATIONS: Tuple[Tuple[int, int], ...] = (
        (1, 8),   # Phase 1: descend
        (2, 10),  # Phase 2: contact_probe (Feel & Wiggle ON)
        (3, 12),  # Phase 3: close_settle (Lock & Calm)
        (4, 12),  # Phase 4: lift
        (5, 12),  # Phase 5: hold_disturb (8 shake ticks + 4 settle ticks)
    )
    PLACE_TOTAL_TICKS: int = 70
    PUSH_TOTAL_TICKS: int = 56
    PLACE_TARGETS_SPEC: Tuple[Tuple[str, Tuple[float, float, float]], ...] = (
        ("table_left", (0.20, -0.14, 0.013)),
        ("table_right", (0.20, 0.14, 0.013)),
        ("left_bin", (-0.125, 0.00, -0.050)),
    )
    PUSH_ANGLES_SPEC: Tuple[float, ...] = (90.0, 270.0, 0.0)

    def __init__(
        self,
        object_name: str,
        chunk_worlds: int = 8,
        seed: int = 42,
        scenario_yaws_deg: Optional[Sequence[float]] = None,
        device: torch.device | str = "cuda",
        sim_dt: float = 0.003,
        substeps_per_tick: int = 8,
        skills: Sequence[str] = ("pick",),
        lazy_warp: bool = False,
        scenario_cache_dir: Optional[str] = None,
    ):
        self.object_name = str(object_name)
        self.chunk_worlds = max(2, int(chunk_worlds))
        self.seed = int(seed)
        self.device = torch.device(device)
        self.sim_dt = float(sim_dt)
        self.substeps_per_tick = int(substeps_per_tick)
        self.total_ticks = sum(n for _, n in self.PHASE_DURATIONS)
        norm_skills = tuple(dict.fromkeys(str(s).strip().lower() for s in skills if str(s).strip()))
        self.skills: Tuple[str, ...] = norm_skills or ("pick",)
        self.scenario_cache_dir = scenario_cache_dir

        self._grab_obj = build_grabable_object(
            object_name,
            seed=self.seed,
            device=self.device,
            extract_mesh=False,
        )
        self.model = self._grab_obj.model
        self.target_bid = int(self._grab_obj.target_bid)
        self.layout = SensorLayout.from_model(self.model)

        g2b_np, g2d_np = build_hand_geom_digit_map(self.model)
        self.geom_to_body_t = torch.tensor(g2b_np, dtype=torch.int32, device=self.device)
        self.geom_to_digit_t = torch.tensor(g2d_np, dtype=torch.int32, device=self.device)
        self.arm_skin_adrs_t = torch.tensor(
            np.maximum(self.layout.touch_adrs_28[20:27], 0),
            dtype=torch.long,
            device=self.device,
        )

        self.target_geom_ids = np.array(
            [g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) == self.target_bid],
            dtype=np.int32,
        )
        tj = int(self.model.body_jntadr[self.target_bid])
        self.target_qpos_adr = int(self.model.jnt_qposadr[tj])
        self.arm_qidx = np.array(
            [int(self.model.jnt_qposadr[int(self.model.joint(f"joint{i}").id)]) for i in range(1, 8)],
            dtype=np.int32,
        )
        self.hand_qidx = np.array(
            [int(self.model.jnt_qposadr[j]) for j in range(self.model.njnt) if (self.model.joint(j).name or "").startswith("rh_")],
            dtype=np.int32,
        )

        if scenario_yaws_deg is None:
            unique_yaws = (0.0,) if _is_rot_symmetric_object(self.object_name) else (0.0, 25.0, -25.0)
        else:
            unique_yaws = (0.0,) if _is_rot_symmetric_object(self.object_name) else tuple(float(y) for y in scenario_yaws_deg)

        self.scenarios: List[BaseGraspScenario] = []
        self.place_scenarios: List[BasePlaceScenario] = []
        self.push_scenarios: List[BasePushScenario] = []

        cache_path = self._cache_file_path() if scenario_cache_dir else ""
        loaded_from_cache = bool(cache_path and self._try_load_scenarios_from_cache(cache_path))
        if not loaded_from_cache:
            self._synthesize_all_scenarios(unique_yaws)
            if cache_path:
                self._save_scenarios_to_cache(cache_path)

        if not self.scenarios:
            raise RuntimeError(f"WarpObjectSlot could not synthesize any nominal Pick scenario for {object_name!r}")

        self._base_mass_t = torch.tensor(np.asarray(self.model.body_mass, dtype=np.float32), device=self.device)
        self._base_inertia_t = torch.tensor(np.asarray(self.model.body_inertia, dtype=np.float32), device=self.device)
        self._base_fric_t = torch.tensor(np.asarray(self.model.geom_friction, dtype=np.float32), device=self.device)
        self._t_geom_idx_t = torch.tensor(self.target_geom_ids, dtype=torch.long, device=self.device)

        self._wp = None
        self._mjw = None
        self.m_warp = None
        self.d_warp = None
        self._wp_stream = None
        self._torch_stream = None
        self._step_graph = None

        if not lazy_warp:
            self.ensure_warp_compiled()

    def _cache_file_path(self) -> str:
        assert self.scenario_cache_dir is not None
        code_sha = compute_scenario_cache_fingerprint()
        skills_tag = "_".join(sorted(self.skills))
        return os.path.join(
            self.scenario_cache_dir,
            f"{self.object_name}_s{self.seed}_{skills_tag}_v{SCENARIO_CACHE_VERSION}_{code_sha}.pt",
        )

    def _try_load_scenarios_from_cache(self, path: str) -> bool:
        if not os.path.isfile(path):
            return False
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if int(payload.get("version", 0)) != SCENARIO_CACHE_VERSION:
                return False
            if str(payload.get("code_sha", "")) != compute_scenario_cache_fingerprint():
                return False
            self.scenarios = [self._hydrate_pick_scenario(d) for d in payload.get("pick", [])]
            self.place_scenarios = [self._hydrate_place_scenario(d) for d in payload.get("place", [])]
            self.push_scenarios = [self._hydrate_push_scenario(d) for d in payload.get("push", [])]
            return bool(self.scenarios)
        except Exception as exc:
            log_exception(
                "evolution.warp_es",
                "WARP_ES_SCENARIO_CACHE_LOAD_FAILED",
                exc,
                message=f"Ignoring stale/corrupt scenario cache at {path}; regenerating",
                level=logging.WARNING,
                object_name=self.object_name,
            )
            self.scenarios.clear()
            self.place_scenarios.clear()
            self.push_scenarios.clear()
            return False

    def _save_scenarios_to_cache(self, path: str) -> None:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            payload = {
                "version": SCENARIO_CACHE_VERSION,
                "code_sha": compute_scenario_cache_fingerprint(),
                "object_name": self.object_name,
                "pick": [self._dehydrate_pick_scenario(s) for s in self.scenarios],
                "place": [self._dehydrate_place_scenario(s) for s in self.place_scenarios],
                "push": [self._dehydrate_push_scenario(s) for s in self.push_scenarios],
            }
            tmp = f"{path}.{os.getpid()}.tmp"
            torch.save(payload, tmp)
            os.replace(tmp, path)
        except Exception as exc:
            log_exception(
                "evolution.warp_es",
                "WARP_ES_SCENARIO_CACHE_SAVE_FAILED",
                exc,
                message=f"Could not write scenario cache {path}",
                level=logging.WARNING,
                object_name=self.object_name,
            )

    def _dehydrate_pick_scenario(self, s: BaseGraspScenario) -> Dict[str, Any]:
        return {
            "object_name": s.object_name,
            "scenario_id": s.scenario_id,
            "nominal_yaw_deg": s.nominal_yaw_deg,
            "pre_qpos": s.pre_qpos,
            "obj_init_pos": s.obj_init_pos,
            "obj_nominal_quat_wxyz": s.obj_nominal_quat_wxyz,
            "q_arm_pre": s.q_arm_pre,
            "q_arm_grasp": s.q_arm_grasp,
            "q_arm_lift": s.q_arm_lift,
            "q_hand_pre": s.q_hand_pre,
            "q_hand_probe": s.q_hand_probe,
            "q_hand_grasp": s.q_hand_grasp,
        }

    def _hydrate_pick_scenario(self, d: Dict[str, Any]) -> BaseGraspScenario:
        qa_pre = np.asarray(d["q_arm_pre"], dtype=np.float32).reshape(7)
        qa_grp = np.asarray(d["q_arm_grasp"], dtype=np.float32).reshape(7)
        qa_lft = np.asarray(d["q_arm_lift"], dtype=np.float32).reshape(7)
        qh_pre = np.asarray(d["q_hand_pre"], dtype=np.float32).reshape(18)
        qh_prb = np.asarray(d["q_hand_probe"], dtype=np.float32).reshape(18)
        qh_grp = np.asarray(d["q_hand_grasp"], dtype=np.float32).reshape(18)
        seg_specs = [
            (1, 8, qa_pre, qa_grp, qh_pre, qh_pre),
            (2, 10, qa_grp, qa_grp, qh_pre, qh_prb),
            (3, 12, qa_grp, qa_grp, qh_prb, qh_grp),
            (4, 12, qa_grp, qa_lft, qh_grp, qh_grp),
            (5, 12, qa_lft, qa_lft, qh_grp, qh_grp),
        ]
        bt, pt, p_py, pr, bm = _assemble_phase_schedule(seg_specs, self.device)
        return BaseGraspScenario(
            object_name=str(d["object_name"]),
            scenario_id=int(d["scenario_id"]),
            nominal_yaw_deg=float(d["nominal_yaw_deg"]),
            pre_qpos=np.asarray(d["pre_qpos"], dtype=np.float32),
            obj_init_pos=np.asarray(d["obj_init_pos"], dtype=np.float32),
            obj_nominal_quat_wxyz=np.asarray(d["obj_nominal_quat_wxyz"], dtype=np.float64),
            target_bid=self.target_bid,
            target_qpos_adr=self.target_qpos_adr,
            base_body_mass=np.asarray(self.model.body_mass, dtype=np.float32).copy(),
            base_body_inertia=np.asarray(self.model.body_inertia, dtype=np.float32).copy(),
            base_geom_friction=np.asarray(self.model.geom_friction, dtype=np.float32).copy(),
            target_geom_ids=self.target_geom_ids.copy(),
            q_arm_pre=qa_pre,
            q_arm_grasp=qa_grp,
            q_arm_lift=qa_lft,
            q_hand_pre=qh_pre,
            q_hand_probe=qh_prb,
            q_hand_grasp=qh_grp,
            base_targets_t=bt,
            phase_ids_t=pt,
            phase_ids_py=p_py,
            phase_prog_t=pr,
            bookmark_slots=bm,
        )

    def _dehydrate_place_scenario(self, s: BasePlaceScenario) -> Dict[str, Any]:
        return {
            "object_name": s.object_name,
            "scenario_id": s.scenario_id,
            "place_label": s.place_label,
            "held_qpos": s.held_qpos,
            "q_arm_start": s.q_arm_start,
            "q_hand_hold": s.q_hand_hold,
            "target_xyz": s.target_xyz,
            "expected_rest_z": s.expected_rest_z,
            "init_obj_axis_z": s.init_obj_axis_z,
            "is_rot_symmetric": s.is_rot_symmetric,
            "is_horiz_rod": s.is_horiz_rod,
            "horiz_axis_body": s.horiz_axis_body,
            "rest_z_sign": s.rest_z_sign,
            "transit_end_tick": s.transit_end_tick,
            "lower_end_tick": s.lower_end_tick,
            "release_start_tick": s.release_start_tick,
            "base_targets_cpu": s.base_targets_t.detach().cpu(),
            "phase_ids_cpu": s.phase_ids_t.detach().cpu(),
            "phase_prog_cpu": s.phase_prog_t.detach().cpu(),
            "bookmark_slots": list(s.bookmark_slots),
        }

    def _hydrate_place_scenario(self, d: Dict[str, Any]) -> BasePlaceScenario:
        p_t = d["phase_ids_cpu"].to(device=self.device, dtype=torch.int64)
        return BasePlaceScenario(
            object_name=str(d["object_name"]),
            scenario_id=int(d["scenario_id"]),
            place_label=str(d["place_label"]),
            held_qpos=np.asarray(d["held_qpos"], dtype=np.float32),
            q_arm_start=np.asarray(d["q_arm_start"], dtype=np.float32),
            q_hand_hold=np.asarray(d["q_hand_hold"], dtype=np.float32),
            target_xyz=np.asarray(d["target_xyz"], dtype=np.float32),
            expected_rest_z=float(d["expected_rest_z"]),
            init_obj_axis_z=np.asarray(d["init_obj_axis_z"], dtype=np.float32),
            is_rot_symmetric=bool(d["is_rot_symmetric"]),
            base_targets_t=d["base_targets_cpu"].to(device=self.device, dtype=torch.float32),
            phase_ids_t=p_t,
            phase_ids_py=tuple(int(x) for x in d["phase_ids_cpu"].tolist()),
            phase_prog_t=d["phase_prog_cpu"].to(device=self.device, dtype=torch.float32),
            bookmark_slots=tuple(d["bookmark_slots"]),
            transit_end_tick=int(d.get("transit_end_tick", 15)),
            lower_end_tick=int(d.get("lower_end_tick", 33)),
            release_start_tick=int(d.get("release_start_tick", 34)),
            is_horiz_rod=bool(d.get("is_horiz_rod", False)),
            horiz_axis_body=np.asarray(d.get("horiz_axis_body", np.zeros(3, dtype=np.float32)), dtype=np.float32),
            rest_z_sign=float(d.get("rest_z_sign", 1.0)),
        )

    def _dehydrate_push_scenario(self, s: BasePushScenario) -> Dict[str, Any]:
        return {
            "object_name": s.object_name,
            "scenario_id": s.scenario_id,
            "push_angle_deg": s.push_angle_deg,
            "pre_qpos": s.pre_qpos,
            "obj_init_pos": s.obj_init_pos,
            "obj_nominal_quat_wxyz": s.obj_nominal_quat_wxyz,
            "push_dir_xy": s.push_dir_xy,
            "target_dist_m": s.target_dist_m,
            "init_obj_axis_z": s.init_obj_axis_z,
            "is_tippable": s.is_tippable,
            "q_arm_pre": s.q_arm_pre,
            "q_hand_push": s.q_hand_push,
            "base_targets_cpu": s.base_targets_t.detach().cpu(),
            "phase_ids_cpu": s.phase_ids_t.detach().cpu(),
            "phase_prog_cpu": s.phase_prog_t.detach().cpu(),
            "bookmark_slots": list(s.bookmark_slots),
        }

    def _hydrate_push_scenario(self, d: Dict[str, Any]) -> BasePushScenario:
        p_t = d["phase_ids_cpu"].to(device=self.device, dtype=torch.int64)
        return BasePushScenario(
            object_name=str(d["object_name"]),
            scenario_id=int(d["scenario_id"]),
            push_angle_deg=float(d["push_angle_deg"]),
            pre_qpos=np.asarray(d["pre_qpos"], dtype=np.float32),
            obj_init_pos=np.asarray(d["obj_init_pos"], dtype=np.float32),
            obj_nominal_quat_wxyz=np.asarray(d["obj_nominal_quat_wxyz"], dtype=np.float64),
            push_dir_xy=np.asarray(d["push_dir_xy"], dtype=np.float32),
            target_dist_m=float(d["target_dist_m"]),
            init_obj_axis_z=np.asarray(d["init_obj_axis_z"], dtype=np.float32),
            is_tippable=bool(d["is_tippable"]),
            q_arm_pre=np.asarray(d["q_arm_pre"], dtype=np.float32),
            q_hand_push=np.asarray(d["q_hand_push"], dtype=np.float32),
            base_targets_t=d["base_targets_cpu"].to(device=self.device, dtype=torch.float32),
            phase_ids_t=p_t,
            phase_ids_py=tuple(int(x) for x in d["phase_ids_cpu"].tolist()),
            phase_prog_t=d["phase_prog_cpu"].to(device=self.device, dtype=torch.float32),
            bookmark_slots=tuple(d["bookmark_slots"]),
        )

    def _synthesize_all_scenarios(self, unique_yaws: Sequence[float]) -> None:
        synth = PhysicsGraspSynthesizer(self.model, table_z=TABLE_Z, eager_warp=False)
        d_work = mujoco.MjData(self.model)
        base_pos = self._grab_obj.data.qpos[self.target_qpos_adr : self.target_qpos_adr + 3].copy()
        base_quat = self._grab_obj.data.qpos[self.target_qpos_adr + 3 : self.target_qpos_adr + 7].copy()

        pick_candidates_for_place: List[Tuple[mujoco.MjData, Any]] = []

        for sc_idx, yaw_deg in enumerate(unique_yaws):
            d_work.qpos[:] = self._grab_obj.data.qpos[:]
            d_work.qvel[:] = 0.0
            d_work.ctrl[:] = self._grab_obj.data.ctrl[:]
            q_rot = _quat_mul_wxyz(_quat_z_wxyz(math.radians(yaw_deg)), base_quat)
            d_work.qpos[self.target_qpos_adr : self.target_qpos_adr + 3] = base_pos
            d_work.qpos[self.target_qpos_adr + 3 : self.target_qpos_adr + 7] = q_rot
            for _ in range(80):
                mujoco.mj_step(self.model, d_work)
            d_work.qvel[:] = 0.0
            mujoco.mj_forward(self.model, d_work)

            cands = synth.plan_pick_candidates(
                d_work,
                self._grab_obj.target_body_name,
                verify_in_sim=True,
                top_k_verify=4,
                grasp_engine="vector_field",
                vf_field_type="table_pinch",
                vf_solver="multi_seed_rank",
                vf_preset="auto",
            )
            if (not cands) or (not any(bool(getattr(c, "sim_verified", False)) for c in cands)):
                fb_cands = synth.plan_pick_candidates(
                    d_work,
                    self._grab_obj.target_body_name,
                    verify_in_sim=True,
                    top_k_verify=4,
                    grasp_engine="manifold",
                )
                if fb_cands:
                    if not cands or any(bool(getattr(c, "sim_verified", False)) for c in fb_cands):
                        cands = fb_cands

            if not cands:
                continue

            plan = cands[0]
            self.scenarios.append(self._build_scenario_from_plan(sc_idx, yaw_deg, d_work, plan))
            if sc_idx == 0:
                for cand in cands[:3]:
                    d_snap = mujoco.MjData(self.model)
                    d_snap.qpos[:] = d_work.qpos[:]
                    d_snap.qvel[:] = 0.0
                    d_snap.ctrl[:] = d_work.ctrl[:]
                    mujoco.mj_forward(self.model, d_snap)
                    pick_candidates_for_place.append((d_snap, cand))

                if "push" in self.skills:
                    self.push_scenarios = self._build_push_scenarios(synth, d_work)
            else:
                for cand in cands[:2]:
                    d_snap = mujoco.MjData(self.model)
                    d_snap.qpos[:] = d_work.qpos[:]
                    d_snap.qvel[:] = 0.0
                    d_snap.ctrl[:] = d_work.ctrl[:]
                    mujoco.mj_forward(self.model, d_snap)
                    pick_candidates_for_place.append((d_snap, cand))

        if "place" in self.skills and pick_candidates_for_place:
            self.place_scenarios = self._build_place_scenarios(synth, pick_candidates_for_place)

    def _classify_resting_geometry(self) -> Dict[str, Any]:
        """Inspects resting geom types & aspect ratio for Place/Push orientation and tipping guards."""
        rest_xmat = self._grab_obj.data.xmat[self.target_bid].reshape(3, 3)
        rest_z_sign = 1.0 if float(rest_xmat[2, 2]) >= 0.0 else -1.0
        ext = np.asarray(self._grab_obj.aabb_max - self._grab_obj.aabb_min, dtype=np.float64)
        p_ax_w = np.asarray(self._grab_obj.principal_axis, dtype=np.float64).reshape(3)
        p_ax_n = float(np.linalg.norm(p_ax_w))
        p_ax_w = (p_ax_w / p_ax_n) if p_ax_n > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        xy_sorted = sorted([float(ext[0]), float(ext[1])])
        is_horiz_rod = bool(
            (abs(float(p_ax_w[2])) < 0.25)
            and (xy_sorted[1] / max(float(ext[2]), 1e-4) >= 2.2)
            and (xy_sorted[1] / max(xy_sorted[0], 1e-4) >= 2.0)
        )
        horiz_axis_body = (
            (rest_xmat.T @ p_ax_w).astype(np.float32)
            if is_horiz_rod
            else np.zeros(3, dtype=np.float32)
        )
        g_types = [int(self.model.geom_type[gid]) for gid in self.target_geom_ids]
        is_round_capsule = bool(len(g_types) == 1 and g_types[0] == int(mujoco.mjtGeom.mjGEOM_CAPSULE))
        is_round_only = bool(
            len(g_types) > 0
            and all(gt in (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE)) for gt in g_types)
        )
        capsule_radius = float(self.model.geom_size[self.target_geom_ids[0], 0]) if is_round_capsule else 0.0
        return {
            "rest_z_sign": rest_z_sign,
            "is_horiz_rod": is_horiz_rod,
            "horiz_axis_body": horiz_axis_body,
            "is_round_capsule": is_round_capsule,
            "is_round_only": is_round_only,
            "capsule_radius": capsule_radius,
        }

    def _build_place_scenarios(
        self,
        synth: PhysicsGraspSynthesizer,
        candidates: Sequence[Tuple[mujoco.MjData, Any]],
    ) -> List[BasePlaceScenario]:
        orig_dt = float(self.model.opt.timestep)
        self.model.opt.timestep = self.sim_dt
        _, g2d_np = build_hand_geom_digit_map(self.model)
        d_held_best: Optional[mujoco.MjData] = None
        best_plan: Any = None
        rest_com_h = float(self._grab_obj.data.xpos[self.target_bid, 2] - TABLE_Z)

        try:
            for d_init, cand in candidates:
                d_sim = mujoco.MjData(self.model)
                d_sim.qpos[:] = d_init.qpos[:]
                qa_pre = np.asarray(cand.q_arm_pre, dtype=np.float32).reshape(7)
                qa_grp = np.asarray(cand.q_arm_grasp, dtype=np.float32).reshape(7)
                qa_lft = np.asarray(cand.q_arm_lift, dtype=np.float32).reshape(7)
                qh_pre = np.asarray(cand.q_hand_pre, dtype=np.float32).reshape(18)
                qh_grp = np.asarray(cand.q_hand_grasp, dtype=np.float32).reshape(18)
                qh_prb = (0.55 * qh_pre + 0.45 * qh_grp).astype(np.float32)

                d_sim.qpos[self.arm_qidx] = qa_pre.astype(np.float64)
                if len(self.hand_qidx) > 0:
                    d_sim.qpos[self.hand_qidx] = 0.0
                    apply_hand_18d_to_qpos(self.model, d_sim, qh_pre.astype(np.float64))
                d_sim.qvel[:] = 0.0
                d_sim.ctrl[self.layout.act_ids_25] = np.concatenate([qa_pre, qh_pre])
                mujoco.mj_forward(self.model, d_sim)

                z0 = float(d_sim.xpos[self.target_bid, 2])
                pre_segs = [
                    (8, qa_pre, qa_grp, qh_pre, qh_pre),
                    (10, qa_grp, qa_grp, qh_pre, qh_prb),
                    (12, qa_grp, qa_grp, qh_prb, qh_grp),
                    (12, qa_grp, qa_lft, qh_grp, qh_grp),
                    (4, qa_lft, qa_lft, qh_grp, qh_grp),
                ]
                for n_tk, a0, a1, h0, h1 in pre_segs:
                    a_traj = _cosine_schedule(a0, a1, n_tk)
                    h_traj = _cosine_schedule(h0, h1, n_tk)
                    for k in range(n_tk):
                        d_sim.ctrl[self.layout.act_ids_25[:7]] = a_traj[k]
                        d_sim.ctrl[self.layout.act_ids_25[7:]] = h_traj[k]
                        for _ in range(self.substeps_per_tick):
                            mujoco.mj_step(self.model, d_sim)

                z_now = float(d_sim.xpos[self.target_bid, 2])
                audit = audit_contact_opposition_cpu(self.model, d_sim, self.target_bid, geom_to_digit=g2d_np)
                if z_now >= max(TABLE_Z + 0.055, z0 + 0.045) and audit.total_contact_force_N >= 0.15:
                    d_sim.qvel[:] = 0.0
                    mujoco.mj_forward(self.model, d_sim)
                    d_held_best = d_sim
                    best_plan = cand
                    rest_com_h = max(0.005, z0 - TABLE_Z)
                    break
        finally:
            self.model.opt.timestep = orig_dt

        if d_held_best is None or best_plan is None:
            log_anomaly(
                "evolution.warp_es",
                "WARP_ES_NO_PLACE_SCENARIO",
                f"No CPU held pick succeeded for '{self.object_name}'; skipping Place skill for this object",
                severity="WARNING",
                object_name=self.object_name,
            )
            return []

        q_arm_start = np.asarray(best_plan.q_arm_lift, dtype=np.float32).reshape(7)
        q_hand_hold = np.asarray(best_plan.q_hand_grasp, dtype=np.float32).reshape(18)
        q_hand_pre_rel = np.asarray(best_plan.q_hand_pre, dtype=np.float64).reshape(18)
        init_axis_z = d_held_best.xmat[self.target_bid].reshape(3, 3)[:, 2].astype(np.float32).copy()
        is_sym = _is_rot_symmetric_object(self.object_name)

        geom_info = self._classify_resting_geometry()
        rest_z_sign = float(geom_info["rest_z_sign"])
        is_horiz_rod = bool(geom_info["is_horiz_rod"])
        horiz_axis_body = np.asarray(geom_info["horiz_axis_body"], dtype=np.float32)
        if bool(geom_info["is_round_capsule"]):
            # Rounded-end single capsules roll flat onto their barrel at rest after tabletop release
            is_horiz_rod = True
            horiz_axis_body = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            rest_com_h = max(0.005, float(geom_info["capsule_radius"]))

        built: List[BasePlaceScenario] = []
        fallback_entry = None
        for p_lbl, p_xyz in self.PLACE_TARGETS_SPEC:
            tgt = np.asarray(p_xyz, dtype=np.float64)
            pl = synth.plan_place(
                d_held_best,
                self._grab_obj.target_body_name,
                tgt,
                q_hand_hold,
                release_q_hand=q_hand_pre_rel,
            )
            entry = (p_lbl, tgt, pl)
            if pl.success:
                built.append(
                    self._make_place_scenario(
                        scenario_id=len(built),
                        place_label=p_lbl,
                        d_held=d_held_best,
                        q_arm_start=q_arm_start,
                        target_xyz=tgt,
                        rest_com_h=rest_com_h,
                        init_axis_z=init_axis_z,
                        is_sym=is_sym,
                        pl_plan=pl,
                        is_horiz_rod=is_horiz_rod,
                        horiz_axis_body=horiz_axis_body,
                        rest_z_sign=rest_z_sign,
                    )
                )
            elif fallback_entry is None:
                fallback_entry = entry

        if not built:
            tgt_c = np.array([0.23, 0.00, 0.013], dtype=np.float64)
            pl_c = synth.plan_place(
                d_held_best,
                self._grab_obj.target_body_name,
                tgt_c,
                q_hand_hold,
                release_q_hand=q_hand_pre_rel,
            )
            if pl_c.success or fallback_entry is None:
                use_lbl, use_tgt, use_pl = "table_center", tgt_c, pl_c
            else:
                use_lbl, use_tgt, use_pl = fallback_entry
            built.append(
                self._make_place_scenario(
                    scenario_id=0,
                    place_label=use_lbl,
                    d_held=d_held_best,
                    q_arm_start=q_arm_start,
                    target_xyz=use_tgt,
                    rest_com_h=rest_com_h,
                    init_axis_z=init_axis_z,
                    is_sym=is_sym,
                    pl_plan=use_pl,
                    is_horiz_rod=is_horiz_rod,
                    horiz_axis_body=horiz_axis_body,
                    rest_z_sign=rest_z_sign,
                )
            )
        return built

    def _make_place_scenario(
        self,
        scenario_id: int,
        place_label: str,
        d_held: mujoco.MjData,
        q_arm_start: np.ndarray,
        target_xyz: np.ndarray,
        rest_com_h: float,
        init_axis_z: np.ndarray,
        is_sym: bool,
        pl_plan: Any,
        is_horiz_rod: bool = False,
        horiz_axis_body: Optional[np.ndarray] = None,
        rest_z_sign: float = 1.0,
    ) -> BasePlaceScenario:
        q_hold = np.asarray(pl_plan.q_hand_hold, dtype=np.float32).reshape(18)
        q_rel = np.asarray(pl_plan.q_hand_release, dtype=np.float32).reshape(18)
        qa_abv = np.asarray(pl_plan.q_arm_above, dtype=np.float32).reshape(7)
        qa_plc = np.asarray(pl_plan.q_arm_place, dtype=np.float32).reshape(7)
        qa_ret = np.asarray(pl_plan.q_arm_retreat, dtype=np.float32).reshape(7)
        dq_tr = float(np.linalg.norm(qa_abv - q_arm_start))
        arch_s = float(np.clip((dq_tr - 0.35) / 0.65, 0.0, 1.0))
        seg_specs = [
            (6, 24, q_arm_start, qa_abv, q_hold, q_hold),
            (7, 14, qa_abv, qa_plc, q_hold, q_hold),
            (7, 4, qa_plc, qa_plc, q_hold, q_hold),
            (8, 10, qa_plc, qa_plc, q_hold, q_rel),
            (8, 12, qa_plc, qa_ret, q_rel, q_rel),
            (8, 6, qa_ret, qa_ret, q_rel, q_rel),
        ]
        bt, pt, p_py, pr, bm = _assemble_phase_schedule(seg_specs, self.device)
        q_mid = np.clip(
            0.5 * (q_arm_start + qa_abv)
            + 2.0 * arch_s * np.array([0.0, -0.14, 0.0, 0.10, 0.0, 0.0, 0.0], dtype=np.float32),
            FRANKA_ACT_LOWER.astype(np.float32),
            FRANKA_ACT_UPPER.astype(np.float32),
        )
        t_tr = np.linspace(1.0 / 24.0, 1.0, 24, dtype=np.float32)
        u_tr = 0.5 * (1.0 - np.cos(math.pi * t_tr))
        q_bez = np.clip(
            ((1.0 - u_tr)[:, None] ** 2) * q_arm_start[None, :]
            + (2.0 * u_tr * (1.0 - u_tr))[:, None] * q_mid[None, :]
            + (u_tr[:, None] ** 2) * qa_abv[None, :],
            FRANKA_ACT_LOWER.astype(np.float32),
            FRANKA_ACT_UPPER.astype(np.float32),
        )
        bt[:24, :7] = torch.tensor(q_bez, dtype=torch.float32, device=self.device)
        return BasePlaceScenario(
            object_name=self.object_name,
            scenario_id=int(scenario_id),
            place_label=str(place_label),
            held_qpos=d_held.qpos.astype(np.float32).copy(),
            q_arm_start=q_arm_start.copy(),
            q_hand_hold=q_hold,
            target_xyz=target_xyz.astype(np.float32).copy(),
            expected_rest_z=float(target_xyz[2]) + max(0.005, float(rest_com_h)),
            init_obj_axis_z=init_axis_z.copy(),
            is_rot_symmetric=bool(is_sym),
            base_targets_t=bt,
            phase_ids_t=pt,
            phase_ids_py=p_py,
            phase_prog_t=pr,
            bookmark_slots=bm,
            transit_end_tick=23,
            lower_end_tick=41,
            release_start_tick=42,
            is_horiz_rod=bool(is_horiz_rod),
            horiz_axis_body=horiz_axis_body,
            rest_z_sign=float(rest_z_sign),
        )

    def _build_push_scenarios(
        self,
        synth: PhysicsGraspSynthesizer,
        settled_data: mujoco.MjData,
    ) -> List[BasePushScenario]:
        built: List[BasePushScenario] = []
        best_fallback: Optional[Tuple[float, Any]] = None
        obj_h = float(self._grab_obj.aabb_max[2] - TABLE_Z)
        geom_info = self._classify_resting_geometry()
        is_tippable = bool(
            (obj_h > 0.042)
            and (not bool(geom_info["is_round_only"]))
            and (not bool(geom_info["is_horiz_rod"]))
        )
        init_axis_z = settled_data.xmat[self.target_bid].reshape(3, 3)[:, 2].astype(np.float32).copy()

        for ang_deg in self.PUSH_ANGLES_SPEC:
            rad = math.radians(float(ang_deg))
            d_xy = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
            pp = synth.plan_push(
                settled_data,
                self._grab_obj.target_body_name,
                push_dir_xy=d_xy,
                push_distance=0.09,
                posture_override="auto",
            )
            if pp.success:
                built.append(
                    self._make_push_scenario(
                        scenario_id=len(built),
                        push_angle_deg=ang_deg,
                        settled_data=settled_data,
                        d_xy=d_xy,
                        init_axis_z=init_axis_z,
                        is_tippable=is_tippable,
                        pp=pp,
                    )
                )
            elif pp.push_quality.feasible and best_fallback is None:
                best_fallback = (ang_deg, (d_xy, pp))

        if not built and best_fallback is not None:
            ang_deg, (d_xy, pp) = best_fallback
            built.append(
                self._make_push_scenario(
                    scenario_id=0,
                    push_angle_deg=ang_deg,
                    settled_data=settled_data,
                    d_xy=d_xy,
                    init_axis_z=init_axis_z,
                    is_tippable=is_tippable,
                    pp=pp,
                )
            )
        elif not built:
            log_anomaly(
                "evolution.warp_es",
                "WARP_ES_NO_PUSH_SCENARIO",
                f"No feasible push plan found for '{self.object_name}'; skipping Push skill for this object",
                severity="WARNING",
                object_name=self.object_name,
            )
        return built

    def _make_push_scenario(
        self,
        scenario_id: int,
        push_angle_deg: float,
        settled_data: mujoco.MjData,
        d_xy: np.ndarray,
        init_axis_z: np.ndarray,
        is_tippable: bool,
        pp: Any,
    ) -> BasePushScenario:
        d_pre = mujoco.MjData(self.model)
        d_pre.qpos[:] = settled_data.qpos[:]
        qa_pre = np.asarray(pp.q_arm_pre, dtype=np.float32).reshape(7)
        qa_con = np.asarray(pp.q_arm_contact, dtype=np.float32).reshape(7)
        qa_mid = qa_con.copy() if pp.q_arm_push_mid is None else np.asarray(pp.q_arm_push_mid, dtype=np.float32).reshape(7)
        qa_end = np.asarray(pp.q_arm_push_end, dtype=np.float32).reshape(7)
        qa_ret = qa_end.copy() if pp.q_arm_retract is None else np.asarray(pp.q_arm_retract, dtype=np.float32).reshape(7)
        qh_push = np.asarray(pp.q_hand_push, dtype=np.float32).reshape(18)

        d_pre.qpos[self.arm_qidx] = qa_pre.astype(np.float64)
        if len(self.hand_qidx) > 0:
            d_pre.qpos[self.hand_qidx] = 0.0
            apply_hand_18d_to_qpos(self.model, d_pre, qh_push.astype(np.float64))
        mujoco.mj_forward(self.model, d_pre)

        seg_specs = [
            (0, 10, qa_pre, qa_con, qh_push, qh_push),
            (9, 16, qa_con, qa_mid, qh_push, qh_push),
            (9, 16, qa_mid, qa_end, qh_push, qh_push),
            (0, 4, qa_end, qa_end, qh_push, qh_push),
            (0, 6, qa_end, qa_ret, qh_push, qh_push),
            (0, 4, qa_ret, qa_ret, qh_push, qh_push),
        ]
        bt, pt, p_py, pr, bm = _assemble_phase_schedule(seg_specs, self.device)
        return BasePushScenario(
            object_name=self.object_name,
            scenario_id=int(scenario_id),
            push_angle_deg=float(push_angle_deg),
            pre_qpos=d_pre.qpos.astype(np.float32).copy(),
            obj_init_pos=settled_data.xpos[self.target_bid].astype(np.float32).copy(),
            obj_nominal_quat_wxyz=d_pre.qpos[self.target_qpos_adr + 3 : self.target_qpos_adr + 7].astype(np.float64).copy(),
            push_dir_xy=d_xy.astype(np.float32).copy(),
            target_dist_m=0.09,
            init_obj_axis_z=init_axis_z.copy(),
            is_tippable=bool(is_tippable),
            q_arm_pre=qa_pre,
            q_hand_push=qh_push,
            base_targets_t=bt,
            phase_ids_t=pt,
            phase_ids_py=p_py,
            phase_prog_t=pr,
            bookmark_slots=bm,
        )

    def ensure_warp_compiled(self) -> None:
        if self.d_warp is not None and self.m_warp is not None:
            return
        import warp as wp
        import mujoco_warp as mjw

        wp.config.quiet = True
        wp.config.verbose = False
        wp.init()
        self._wp = wp
        self._mjw = mjw

        orig_dt = float(self.model.opt.timestep)
        self.model.opt.timestep = self.sim_dt
        try:
            self.m_warp = mjw.put_model(self.model)
            naconmax = max(512, 96 * self.chunk_worlds)
            njmax = max(512, 256 * self.chunk_worlds)
            self.d_warp = mjw.make_data(
                self.model,
                nworld=self.chunk_worlds,
                naconmax=naconmax,
                njmax=njmax,
            )
        finally:
            self.model.opt.timestep = orig_dt

        mjw.forward(self.m_warp, self.d_warp)
        mjw.step(self.m_warp, self.d_warp)
        wp.synchronize()

        self._wp_stream = wp.get_stream()
        self._torch_stream = wp.stream_to_torch(self._wp_stream)
        self._step_graph = None
        try:
            with wp.ScopedCapture() as cap:
                for _ in range(self.substeps_per_tick):
                    mjw.step(self.m_warp, self.d_warp)
            self._step_graph = cap.graph
        except Exception as exc:
            self._step_graph = None
            log_exception(
                "evolution.warp_es",
                "WARP_ES_GRAPH_CAPTURE_FAILED",
                exc,
                message=f"Warp ES CUDA graph capture failed for '{self.object_name}'; using eager stepping",
                level=logging.WARNING,
                object_name=self.object_name,
            )
        log_event(
            "evolution.warp_es",
            "warp_slot_ready",
            f"WarpObjectSlot('{self.object_name}') ready: pick={len(self.scenarios)} place={len(self.place_scenarios)} push={len(self.push_scenarios)}, W={self.chunk_worlds}, cuda_graph={self._step_graph is not None}",
            level=logging.DEBUG,
            object_name=self.object_name,
            n_pick=len(self.scenarios),
            n_place=len(self.place_scenarios),
            n_push=len(self.push_scenarios),
            chunk_worlds=self.chunk_worlds,
            cuda_graph=bool(self._step_graph is not None),
        )

    def release_warp(self) -> None:
        self._step_graph = None
        self.d_warp = None
        self.m_warp = None
        self._wp_stream = None
        self._torch_stream = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def has_skill(self, skill: str) -> bool:
        sk = (skill or "pick").strip().lower()
        if sk == "pick":
            return len(self.scenarios) > 0
        if sk == "place":
            return len(self.place_scenarios) > 0
        if sk == "push":
            return len(self.push_scenarios) > 0
        return False

    def _build_scenario_from_plan(
        self,
        scenario_id: int,
        nominal_yaw_deg: float,
        settled_data: mujoco.MjData,
        plan: Any,
    ) -> BaseGraspScenario:
        d_pre = mujoco.MjData(self.model)
        d_pre.qpos[:] = settled_data.qpos[:]
        qa_pre = np.asarray(plan.q_arm_pre, dtype=np.float32).reshape(7)
        qa_grp = np.asarray(plan.q_arm_grasp, dtype=np.float32).reshape(7)
        qa_lft = np.asarray(plan.q_arm_lift, dtype=np.float32).reshape(7)
        qh_pre = np.asarray(plan.q_hand_pre, dtype=np.float32).reshape(18)
        qh_grp = np.asarray(plan.q_hand_grasp, dtype=np.float32).reshape(18)
        qh_probe = (0.55 * qh_pre + 0.45 * qh_grp).astype(np.float32)

        d_pre.qpos[self.arm_qidx] = qa_pre.astype(np.float64)
        if len(self.hand_qidx) > 0:
            d_pre.qpos[self.hand_qidx] = 0.0
            apply_hand_18d_to_qpos(self.model, d_pre, qh_pre.astype(np.float64))
        mujoco.mj_forward(self.model, d_pre)

        seg_specs = [
            (1, 8, qa_pre, qa_grp, qh_pre, qh_pre),
            (2, 10, qa_grp, qa_grp, qh_pre, qh_probe),
            (3, 12, qa_grp, qa_grp, qh_probe, qh_grp),
            (4, 12, qa_grp, qa_lft, qh_grp, qh_grp),
            (5, 12, qa_lft, qa_lft, qh_grp, qh_grp),
        ]
        bt, pt, p_py, pr, bm = _assemble_phase_schedule(seg_specs, self.device)
        return BaseGraspScenario(
            object_name=self.object_name,
            scenario_id=int(scenario_id),
            nominal_yaw_deg=float(nominal_yaw_deg),
            pre_qpos=d_pre.qpos.astype(np.float32).copy(),
            obj_init_pos=settled_data.xpos[self.target_bid].astype(np.float32).copy(),
            obj_nominal_quat_wxyz=d_pre.qpos[self.target_qpos_adr + 3 : self.target_qpos_adr + 7].astype(np.float64).copy(),
            target_bid=self.target_bid,
            target_qpos_adr=self.target_qpos_adr,
            base_body_mass=np.asarray(self.model.body_mass, dtype=np.float32).copy(),
            base_body_inertia=np.asarray(self.model.body_inertia, dtype=np.float32).copy(),
            base_geom_friction=np.asarray(self.model.geom_friction, dtype=np.float32).copy(),
            target_geom_ids=self.target_geom_ids.copy(),
            q_arm_pre=qa_pre,
            q_arm_grasp=qa_grp,
            q_arm_lift=qa_lft,
            q_hand_pre=qh_pre,
            q_hand_probe=qh_probe,
            q_hand_grasp=qh_grp,
            base_targets_t=bt,
            phase_ids_t=pt,
            phase_ids_py=p_py,
            phase_prog_t=pr,
            bookmark_slots=bm,
        )

    def _apply_trial_dynamics(self, pad_trials: Sequence[JitteredTrial]) -> None:
        wp = self._wp
        W = self.chunk_worlds
        m_mass = self._base_mass_t.clone()
        m_inert = self._base_inertia_t.clone()
        m_fric = self._base_fric_t.clone()
        wp_mass = wp.to_torch(self.m_warp.body_mass)
        wp_inert = wp.to_torch(self.m_warp.body_inertia)
        wp_fric = wp.to_torch(self.m_warp.geom_friction)

        if int(wp_mass.shape[0]) >= W:
            for w_i, tr in enumerate(pad_trials):
                wp_mass[w_i].copy_(m_mass)
                wp_mass[w_i, self.target_bid] = m_mass[self.target_bid] * float(tr.mass_scale)
                wp_inert[w_i].copy_(m_inert)
                wp_inert[w_i, self.target_bid] = m_inert[self.target_bid] * float(tr.mass_scale)
                wp_fric[w_i].copy_(m_fric)
                wp_fric[w_i, self._t_geom_idx_t, 0] = (
                    m_fric[self._t_geom_idx_t, 0] * float(tr.slide_fric_scale)
                ).clamp(0.25, 1.40)
                wp_fric[w_i, self._t_geom_idx_t, 1] = m_fric[self._t_geom_idx_t, 1].clamp(max=0.006)
                wp_fric[w_i, self._t_geom_idx_t, 2] = m_fric[self._t_geom_idx_t, 2].clamp(max=0.0005)
        else:
            tr0 = pad_trials[0]
            wp_mass[0].copy_(m_mass)
            wp_mass[0, self.target_bid] = m_mass[self.target_bid] * float(tr0.mass_scale)
            wp_inert[0].copy_(m_inert)
            wp_inert[0, self.target_bid] = m_inert[self.target_bid] * float(tr0.mass_scale)
            wp_fric[0].copy_(m_fric)
            wp_fric[0, self._t_geom_idx_t, 0] = (
                m_fric[self._t_geom_idx_t, 0] * float(tr0.slide_fric_scale)
            ).clamp(0.25, 1.40)
            wp_fric[0, self._t_geom_idx_t, 1] = m_fric[self._t_geom_idx_t, 1].clamp(max=0.006)
            wp_fric[0, self._t_geom_idx_t, 2] = m_fric[self._t_geom_idx_t, 2].clamp(max=0.0005)

    def _reset_warp_state(
        self,
        qpos_batch: np.ndarray,
        ctrl_batch: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wp = self._wp
        mjw = self._mjw
        dev = self.device

        if hasattr(mjw, "reset_data"):
            with wp.ScopedStream(self._wp_stream):
                mjw.reset_data(self.m_warp, self.d_warp)
            wp.synchronize()

        qpos_t = wp.to_torch(self.d_warp.qpos)
        qvel_t = wp.to_torch(self.d_warp.qvel)
        ctrl_t = wp.to_torch(self.d_warp.ctrl)
        xpos_t = wp.to_torch(self.d_warp.xpos)
        xmat_t = wp.to_torch(self.d_warp.xmat)
        sd_t = wp.to_torch(self.d_warp.sensordata)

        wp.to_torch(self.d_warp.qacc_warmstart).zero_()
        wp.to_torch(self.d_warp.xfrc_applied).zero_()
        qpos_t.copy_(torch.tensor(qpos_batch, dtype=torch.float32, device=dev))
        qvel_t.zero_()
        ctrl_t.copy_(torch.tensor(ctrl_batch, dtype=torch.float32, device=dev))
        torch.cuda.current_stream(dev).synchronize()

        with wp.ScopedStream(self._wp_stream):
            mjw.forward(self.m_warp, self.d_warp)
        wp.synchronize()
        return qpos_t, qvel_t, ctrl_t, xpos_t, xmat_t, sd_t

    def _step_physics_tick(self) -> None:
        if self._step_graph is not None:
            self._wp.capture_launch(self._step_graph)
        else:
            for _ in range(self.substeps_per_tick):
                self._mjw.step(self.m_warp, self.d_warp)

    def _brain_step_tick(
        self,
        brain: Optional[PhaseTactileNeuralEngine],
        brain_state: Any,
        pert_cache: Optional[EggrollPerturbationCache],
        use_brain: bool,
        base_w: torch.Tensor,
        pid_w: torch.Tensor,
        prog_w: torch.Tensor,
        wiggle_rad_w: torch.Tensor,
        prev_touch_log: torch.Tensor,
        prev_nudge_25: torch.Tensor,
        nudge_jerk_sum: torch.Tensor,
        bm_slot: Optional[int],
        t_lay: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        W = self.chunk_worlds
        dev = self.device
        if use_brain and brain is not None and brain_state is not None:
            obs_148, prev_touch_log = build_sensor_obs_148d_gpu(
                self.d_warp,
                self.layout,
                prev_touch_log,
                base_w,
                prog_w,
                wiggle_rad_w,
                n_worlds=W,
                device=dev,
            )
            cur_pos_25 = self._wp.to_torch(self.d_warp.actuator_length)[:, t_lay["act_ids_25"]]
            raw_28, brain_state = brain.step(obs_148, pid_w, brain_state, pert_cache=pert_cache)
            raw_28 = torch.nan_to_num(raw_28, nan=0.0, posinf=0.0, neginf=0.0)
            cmd_25, next_nudge, _dials, _w25 = apply_reflex_and_wiggle(
                raw_28,
                base_w,
                cur_pos_25,
                prev_nudge_25,
                pid_w,
                wiggle_rad_w,
                self.layout,
            )
            cmd_25 = torch.where(torch.isfinite(cmd_25), cmd_25, base_w)
            next_nudge = torch.nan_to_num(next_nudge, nan=0.0, posinf=0.0, neginf=0.0)
            nudge_jerk_sum = nudge_jerk_sum + (next_nudge - prev_nudge_25).pow(2).mean(dim=-1)
            prev_nudge_25 = next_nudge
            raw_dials_mean = torch.sigmoid(raw_28[:, 25:28]).mean(dim=-1)
            if bm_slot is not None:
                brain_state = brain.save_phase_bookmark(brain_state, slot_idx=bm_slot)
        else:
            cmd_25 = base_w
            raw_dials_mean = torch.zeros(W, dtype=torch.float32, device=dev)
        return cmd_25, brain_state, prev_touch_log, prev_nudge_25, nudge_jerk_sum, raw_dials_mean

    def rollout_chunk(
        self,
        trials: Sequence[JitteredTrial],
        brain: Optional[PhaseTactileNeuralEngine],
        pert_cache: Optional[EggrollPerturbationCache] = None,
        use_brain: bool = True,
        wiggle_hz: float = 8.0,
    ) -> PickEpisodeMetrics:
        """Executes a Pick rollout chunk of `K_act = len(trials) <= chunk_worlds`."""
        self.ensure_warp_compiled()
        K_act = len(trials)
        if K_act == 0 or K_act > self.chunk_worlds:
            raise ValueError(f"Chunk length K_act={K_act} out of bounds [1, {self.chunk_worlds}]")

        wp = self._wp
        W = self.chunk_worlds
        dev = self.device
        t_lay = self.layout.torch_tensors(device=dev, dtype=torch.float32)

        pad_trials = [trials[i] if i < K_act else trials[0] for i in range(W)]
        sc0 = self.scenarios[pad_trials[0].scenario_id % len(self.scenarios)]

        qpos_batch = np.zeros((W, self.model.nq), dtype=np.float32)
        ctrl_batch = np.zeros((W, self.model.nu), dtype=np.float32)
        obj_init_batch = np.zeros((W, 3), dtype=np.float32)
        base_seq_list: List[torch.Tensor] = []

        for w_i, tr in enumerate(pad_trials):
            sc = self.scenarios[tr.scenario_id % len(self.scenarios)]
            qp = sc.pre_qpos.copy()
            qp[sc.target_qpos_adr] += float(tr.dx_m)
            qp[sc.target_qpos_adr + 1] += float(tr.dy_m)
            if abs(float(tr.dyaw_rad)) > 1e-6:
                q_new = _quat_mul_wxyz(_quat_z_wxyz(tr.dyaw_rad), sc.obj_nominal_quat_wxyz)
                qp[sc.target_qpos_adr + 3 : sc.target_qpos_adr + 7] = q_new.astype(np.float32)
            qpos_batch[w_i] = qp
            obj_init_batch[w_i] = sc.obj_init_pos + np.array([tr.dx_m, tr.dy_m, 0.0], dtype=np.float32)
            ctrl_batch[w_i, self.layout.act_ids_25] = np.concatenate([sc.q_arm_pre, sc.q_hand_pre])
            base_seq_list.append(sc.base_targets_t.to(device=dev))

        base_seq_tw = torch.stack(base_seq_list, dim=1)
        phase_ids_t = sc0.phase_ids_t.to(device=dev)
        phase_prog_t = sc0.phase_prog_t.to(device=dev)
        bm_slots = sc0.bookmark_slots

        shake_sched_list = [
            build_shake_wrench_schedule(
                obj_mass=float(self.model.body_mass[self.target_bid]) * float(tr.mass_scale),
                n_shake_ticks=8,
                n_settle_ticks=4,
                force_mult=1.2,
            )
            for tr in pad_trials
        ]
        shake_w_t = torch.tensor(np.stack(shake_sched_list, axis=1), dtype=torch.float32, device=dev)

        self._apply_trial_dynamics(pad_trials)
        qpos_t, _qvel_t, ctrl_t, xpos_t, _xmat_t, sd_t = self._reset_warp_state(qpos_batch, ctrl_batch)

        dt_tick = self.sim_dt * float(self.substeps_per_tick)
        obj_init_t = torch.tensor(obj_init_batch, dtype=torch.float32, device=dev)

        prev_touch_log = torch.zeros((W, 28), dtype=torch.float32, device=dev)
        prev_nudge_25 = torch.zeros((W, 25), dtype=torch.float32, device=dev)
        brain_state = brain.init_state(W, device=dev, dtype=torch.float32) if (use_brain and brain is not None) else None

        pre_knock_disp = torch.zeros(W, dtype=torch.float32, device=dev)
        probe_digits_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        probe_opp_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        probe_bal_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        probe_2s_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        close_2s_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        close_opp_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        close_bal_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        lift_2s_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        lift_height = torch.zeros(W, dtype=torch.float32, device=dev)
        hold_2s_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        hold_final_lift = torch.zeros(W, dtype=torch.float32, device=dev)
        hold_end_2s = torch.zeros(W, dtype=torch.bool, device=dev)
        peak_hand_f = torch.zeros(W, dtype=torch.float32, device=dev)
        peak_arm_f = torch.zeros(W, dtype=torch.float32, device=dev)
        wiggle_quiet_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        nudge_jerk_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        any_nan = torch.zeros(W, dtype=torch.bool, device=dev)

        wiggle_rad_seq_t = torch.arange(self.total_ticks, dtype=torch.float32, device=dev) * (
            2.0 * math.pi * float(wiggle_hz) * dt_tick
        )
        phase_ids_py = sc0.phase_ids_py
        n_probe, n_close, n_lift, n_hold = 10.0, 12.0, 12.0, 12.0

        with torch.no_grad(), torch.cuda.stream(self._torch_stream), wp.ScopedStream(self._wp_stream):
            for tick in range(self.total_ticks):
                pid_scalar = phase_ids_py[tick]
                pid_w = phase_ids_t[tick : tick + 1].expand(W)
                prog_w = phase_prog_t[tick : tick + 1].expand(W)
                wiggle_rad_w = wiggle_rad_seq_t[tick : tick + 1].expand(W)
                base_w = base_seq_tw[tick]

                cmd_25, brain_state, prev_touch_log, prev_nudge_25, nudge_jerk_sum, raw_dials_mean = self._brain_step_tick(
                    brain=brain,
                    brain_state=brain_state,
                    pert_cache=pert_cache,
                    use_brain=use_brain,
                    base_w=base_w,
                    pid_w=pid_w,
                    prog_w=prog_w,
                    wiggle_rad_w=wiggle_rad_w,
                    prev_touch_log=prev_touch_log,
                    prev_nudge_25=prev_nudge_25,
                    nudge_jerk_sum=nudge_jerk_sum,
                    bm_slot=bm_slots[tick],
                    t_lay=t_lay,
                )
                ctrl_t[:, t_lay["act_ids_25"]] = cmd_25

                if pid_scalar == 5:
                    shake_tick = tick - (self.total_ticks - 12)
                    apply_shake_wrench_gpu(self.d_warp, self.target_bid, shake_w_t[shake_tick])
                else:
                    wp.to_torch(self.d_warp.xfrc_applied)[:, self.target_bid, :6].zero_()

                self._step_physics_tick()

                any_nan = (
                    any_nan
                    | (~torch.isfinite(qpos_t).all(dim=-1))
                    | (~torch.isfinite(xpos_t[:, self.target_bid]).all(dim=-1))
                )

                audit = audit_contact_opposition_gpu(
                    self.d_warp,
                    self.target_bid,
                    self.geom_to_body_t,
                    self.geom_to_digit_t,
                    n_worlds=W,
                    graph_safe=True,
                )
                max_dig_f = torch.amax(audit.per_digit_forces_6d, dim=-1)
                peak_hand_f = torch.maximum(peak_hand_f, max_dig_f)
                arm_skin_f = torch.amax(sd_t[:, self.arm_skin_adrs_t], dim=-1)
                peak_arm_f = torch.maximum(peak_arm_f, arm_skin_f)

                opp_norm = torch.clamp((audit.opposition_angle_deg - 60.0) / 100.0, 0.0, 1.0)
                two_s_f = audit.is_two_sided.to(torch.float32)

                if pid_scalar == 1 and tick == 7:
                    pre_knock_disp = torch.linalg.norm(xpos_t[:, self.target_bid, :2] - obj_init_t[:, :2], dim=-1)
                elif pid_scalar == 2:
                    probe_digits_sum = probe_digits_sum + torch.clamp(audit.n_active_digits.to(torch.float32) / 3.0, 0.0, 1.0)
                    probe_opp_sum = probe_opp_sum + opp_norm
                    probe_bal_sum = probe_bal_sum + audit.force_balance_ratio
                    probe_2s_sum = probe_2s_sum + two_s_f
                elif pid_scalar == 3:
                    close_2s_sum = close_2s_sum + two_s_f
                    close_opp_sum = close_opp_sum + opp_norm
                    close_bal_sum = close_bal_sum + audit.force_balance_ratio
                    if tick >= 24:
                        wiggle_quiet_sum = wiggle_quiet_sum + raw_dials_mean * two_s_f
                elif pid_scalar == 4:
                    lift_2s_sum = lift_2s_sum + two_s_f
                    if tick == 41:
                        lift_height = xpos_t[:, self.target_bid, 2] - obj_init_t[:, 2]
                elif pid_scalar == 5:
                    hold_2s_sum = hold_2s_sum + two_s_f
                    if tick == self.total_ticks - 1:
                        hold_final_lift = xpos_t[:, self.target_bid, 2] - obj_init_t[:, 2]
                        hold_end_2s = audit.is_two_sided.clone()

        wp.synchronize()
        wp.to_torch(self.d_warp.xfrc_applied).zero_()

        return PickEpisodeMetrics(
            pre_knock_disp_m=pre_knock_disp[:K_act],
            contact_probe_touch_digits=probe_digits_sum[:K_act] / n_probe,
            contact_probe_opp_score=probe_opp_sum[:K_act] / n_probe,
            contact_probe_balance=probe_bal_sum[:K_act] / n_probe,
            contact_probe_two_sided_frac=probe_2s_sum[:K_act] / n_probe,
            close_two_sided_frac=close_2s_sum[:K_act] / n_close,
            close_opp_score=close_opp_sum[:K_act] / n_close,
            close_balance=close_bal_sum[:K_act] / n_close,
            lift_height_m=lift_height[:K_act],
            lift_two_sided_frac=lift_2s_sum[:K_act] / n_lift,
            hold_final_lift_m=hold_final_lift[:K_act],
            hold_two_sided_frac=hold_2s_sum[:K_act] / n_hold,
            hold_end_two_sided=hold_end_2s[:K_act],
            peak_hand_force_N=peak_hand_f[:K_act],
            peak_arm_skin_N=peak_arm_f[:K_act],
            wiggle_quiet_penalty=wiggle_quiet_sum[:K_act] / 6.0,
            nudge_jerk_penalty=nudge_jerk_sum[:K_act] / float(self.total_ticks),
            any_nan=any_nan[:K_act],
        )

    def rollout_place_chunk(
        self,
        trials: Sequence[JitteredTrial],
        brain: Optional[PhaseTactileNeuralEngine],
        pert_cache: Optional[EggrollPerturbationCache] = None,
        use_brain: bool = True,
        wiggle_hz: float = 8.0,
    ) -> PlaceEpisodeMetrics:
        """Executes a Place rollout chunk (Phases 6..8) starting from held object states."""
        self.ensure_warp_compiled()
        if not self.place_scenarios:
            raise RuntimeError(f"WarpObjectSlot('{self.object_name}') has no Place scenarios")
        K_act = len(trials)
        if K_act == 0 or K_act > self.chunk_worlds:
            raise ValueError(f"Chunk length K_act={K_act} out of bounds [1, {self.chunk_worlds}]")

        wp = self._wp
        W = self.chunk_worlds
        dev = self.device
        t_lay = self.layout.torch_tensors(device=dev, dtype=torch.float32)

        pad_trials = [trials[i] if i < K_act else trials[0] for i in range(W)]
        sc0 = self.place_scenarios[pad_trials[0].scenario_id % len(self.place_scenarios)]
        total_ticks = int(sc0.base_targets_t.shape[0])

        qpos_batch = np.zeros((W, self.model.nq), dtype=np.float32)
        ctrl_batch = np.zeros((W, self.model.nu), dtype=np.float32)
        tgt_xyz_batch = np.zeros((W, 3), dtype=np.float32)
        exp_rest_z_batch = np.zeros(W, dtype=np.float32)
        axis_z_batch = np.zeros((W, 3), dtype=np.float32)
        is_sym_batch = np.zeros(W, dtype=np.bool_)
        is_horiz_rod_batch = np.zeros(W, dtype=np.bool_)
        horiz_axis_batch = np.zeros((W, 3), dtype=np.float32)
        rest_z_sign_batch = np.ones(W, dtype=np.float32)
        base_seq_list: List[torch.Tensor] = []

        for w_i, tr in enumerate(pad_trials):
            sc = self.place_scenarios[tr.scenario_id % len(self.place_scenarios)]
            qpos_batch[w_i] = sc.held_qpos.copy()
            ctrl_batch[w_i, self.layout.act_ids_25] = np.concatenate([sc.q_arm_start, sc.q_hand_hold])
            tgt_xyz_batch[w_i] = sc.target_xyz.copy()
            exp_rest_z_batch[w_i] = float(sc.expected_rest_z)
            axis_z_batch[w_i] = sc.init_obj_axis_z.copy()
            is_sym_batch[w_i] = bool(sc.is_rot_symmetric)
            is_horiz_rod_batch[w_i] = bool(sc.is_horiz_rod)
            horiz_axis_batch[w_i] = np.asarray(sc.horiz_axis_body, dtype=np.float32).reshape(3)
            rest_z_sign_batch[w_i] = float(sc.rest_z_sign)

            bt_w = sc.base_targets_t.to(device=dev).clone()
            dz_m = float(getattr(tr, "dz_place_m", 0.0))
            if abs(dz_m) > 1e-6:
                s_idx = int(sc.transit_end_tick) + 1
                e_idx = int(sc.lower_end_tick) + 11
                bt_w[s_idx:e_idx, 1] = torch.clamp(
                    bt_w[s_idx:e_idx, 1] - 2.0 * dz_m,
                    t_lay["act_lower_25"][1],
                    t_lay["act_upper_25"][1],
                )
                bt_w[s_idx:e_idx, 3] = torch.clamp(
                    bt_w[s_idx:e_idx, 3] + 2.5 * dz_m,
                    t_lay["act_lower_25"][3],
                    t_lay["act_upper_25"][3],
                )
            base_seq_list.append(bt_w)

        base_seq_tw = torch.stack(base_seq_list, dim=1)
        phase_ids_t = sc0.phase_ids_t.to(device=dev)
        phase_prog_t = sc0.phase_prog_t.to(device=dev)
        bm_slots = sc0.bookmark_slots
        phase_ids_py = sc0.phase_ids_py

        tgt_xyz_t = torch.tensor(tgt_xyz_batch, dtype=torch.float32, device=dev)
        exp_rest_z_t = torch.tensor(exp_rest_z_batch, dtype=torch.float32, device=dev)
        init_axis_t = torch.tensor(axis_z_batch, dtype=torch.float32, device=dev)
        is_sym_t = torch.tensor(is_sym_batch, dtype=torch.bool, device=dev)
        is_horiz_rod_t = torch.tensor(is_horiz_rod_batch, dtype=torch.bool, device=dev)
        horiz_axis_body_t = torch.tensor(horiz_axis_batch, dtype=torch.float32, device=dev)
        rest_z_sign_t = torch.tensor(rest_z_sign_batch, dtype=torch.float32, device=dev)

        self._apply_trial_dynamics(pad_trials)
        qpos_t, _qvel_t, ctrl_t, xpos_t, xmat_t, sd_t = self._reset_warp_state(qpos_batch, ctrl_batch)

        prev_touch_log = torch.zeros((W, 28), dtype=torch.float32, device=dev)
        prev_nudge_25 = torch.zeros((W, 25), dtype=torch.float32, device=dev)
        brain_state = brain.init_state(W, device=dev, dtype=torch.float32) if (use_brain and brain is not None) else None

        wf_adr = int(self.layout.wrist_force_adr)
        wf_valid = wf_adr >= 0 and (wf_adr + 3) <= int(sd_t.shape[1])

        transit_held_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        max_lower_wrist_f = torch.zeros(W, dtype=torch.float32, device=dev)
        z_err_lower = torch.full((W,), 0.25, dtype=torch.float32, device=dev)
        release_start_xy = torch.zeros((W, 2), dtype=torch.float32, device=dev)
        peak_hand_f = torch.zeros(W, dtype=torch.float32, device=dev)
        peak_arm_f = torch.zeros(W, dtype=torch.float32, device=dev)
        nudge_jerk_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        any_nan = torch.zeros(W, dtype=torch.bool, device=dev)

        dt_tick = self.sim_dt * float(self.substeps_per_tick)
        wiggle_rad_seq_t = torch.arange(total_ticks, dtype=torch.float32, device=dev) * (
            2.0 * math.pi * float(wiggle_hz) * dt_tick
        )
        n_transit = float(sc0.transit_end_tick + 1)

        with torch.no_grad(), torch.cuda.stream(self._torch_stream), wp.ScopedStream(self._wp_stream):
            # 2 warm-settle ticks at initial held posture so contact forces stabilize cleanly before Phase 6
            for _ in range(2):
                self._step_physics_tick()

            for tick in range(total_ticks):
                pid_scalar = phase_ids_py[tick]
                pid_w = phase_ids_t[tick : tick + 1].expand(W)
                prog_w = phase_prog_t[tick : tick + 1].expand(W)
                wiggle_rad_w = wiggle_rad_seq_t[tick : tick + 1].expand(W)
                base_w = base_seq_tw[tick]

                cmd_25, brain_state, prev_touch_log, prev_nudge_25, nudge_jerk_sum, _ = self._brain_step_tick(
                    brain=brain,
                    brain_state=brain_state,
                    pert_cache=pert_cache,
                    use_brain=use_brain,
                    base_w=base_w,
                    pid_w=pid_w,
                    prog_w=prog_w,
                    wiggle_rad_w=wiggle_rad_w,
                    prev_touch_log=prev_touch_log,
                    prev_nudge_25=prev_nudge_25,
                    nudge_jerk_sum=nudge_jerk_sum,
                    bm_slot=bm_slots[tick],
                    t_lay=t_lay,
                )
                ctrl_t[:, t_lay["act_ids_25"]] = cmd_25
                self._step_physics_tick()

                any_nan = (
                    any_nan
                    | (~torch.isfinite(qpos_t).all(dim=-1))
                    | (~torch.isfinite(xpos_t[:, self.target_bid]).all(dim=-1))
                )

                audit = audit_contact_opposition_gpu(
                    self.d_warp,
                    self.target_bid,
                    self.geom_to_body_t,
                    self.geom_to_digit_t,
                    n_worlds=W,
                    graph_safe=True,
                )
                max_dig_f = torch.amax(audit.per_digit_forces_6d, dim=-1)
                peak_hand_f = torch.maximum(peak_hand_f, max_dig_f)
                arm_skin_f = torch.amax(sd_t[:, self.arm_skin_adrs_t], dim=-1)
                peak_arm_f = torch.maximum(peak_arm_f, arm_skin_f)

                if pid_scalar == 6:
                    held_now = (xpos_t[:, self.target_bid, 2] > (tgt_xyz_t[:, 2] + 0.045)) & (
                        audit.total_contact_force_N >= 0.15
                    )
                    transit_held_sum = transit_held_sum + held_now.to(torch.float32)
                elif pid_scalar == 7:
                    if wf_valid:
                        wf_mag = torch.linalg.norm(sd_t[:W, wf_adr : wf_adr + 3], dim=-1)
                        max_lower_wrist_f = torch.maximum(max_lower_wrist_f, wf_mag)
                    if tick == int(sc0.lower_end_tick):
                        z_err_lower = torch.abs(xpos_t[:, self.target_bid, 2] - exp_rest_z_t)
                        release_start_xy = xpos_t[:, self.target_bid, :2].clone()

            final_pos = xpos_t[:, self.target_bid].clone()
            xmat_b = xmat_t[:, self.target_bid].view(W, 3, 3)
            # Standing objects: compare body +Z axis against world +Z (yaw-invariant across table_left/right)
            z_cos_world = torch.clamp(xmat_b[:, 2, 2] * rest_z_sign_t, 0.0, 1.0)
            # Horizontal rod/barbell objects: check principal axis stays horizontal (invariant to yaw & barrel roll)
            p_world_z = (xmat_b[:, 2, :] * horiz_axis_body_t).sum(dim=-1)
            horiz_flat_cos = torch.sqrt(torch.clamp(1.0 - p_world_z * p_world_z, 0.0, 1.0))
            z_cos = torch.where(is_horiz_rod_t, horiz_flat_cos, z_cos_world)
            upright_cos = torch.where(is_sym_t, torch.ones(W, dtype=torch.float32, device=dev), z_cos)

        wp.synchronize()

        transit_held_frac = transit_held_sum[:K_act] / max(1.0, n_transit)
        soft_touchdown_score = (
            torch.clamp(1.0 - torch.relu(max_lower_wrist_f[:K_act] - 15.0) / 25.0, 0.0, 1.0)
            * torch.clamp(1.0 - z_err_lower[:K_act] / 0.04, 0.0, 1.0)
        )
        final_xy_err_m = torch.linalg.norm(final_pos[:K_act, :2] - tgt_xyz_t[:K_act, :2], dim=-1)
        rebound_disp_m = torch.linalg.norm(final_pos[:K_act, :2] - release_start_xy[:K_act], dim=-1)

        return PlaceEpisodeMetrics(
            transit_held_frac=transit_held_frac,
            soft_touchdown_score=soft_touchdown_score,
            final_xy_err_m=final_xy_err_m,
            upright_cos=upright_cos[:K_act],
            rebound_disp_m=rebound_disp_m,
            peak_hand_force_N=peak_hand_f[:K_act],
            peak_arm_skin_N=peak_arm_f[:K_act],
            nudge_jerk_penalty=nudge_jerk_sum[:K_act] / float(total_ticks),
            any_nan=any_nan[:K_act],
        )

    def rollout_push_chunk(
        self,
        trials: Sequence[JitteredTrial],
        brain: Optional[PhaseTactileNeuralEngine],
        pert_cache: Optional[EggrollPerturbationCache] = None,
        use_brain: bool = True,
        wiggle_hz: float = 8.0,
    ) -> PushEpisodeMetrics:
        """Executes a Push rollout chunk (Phase 9) across `K_act = len(trials) <= chunk_worlds`."""
        self.ensure_warp_compiled()
        if not self.push_scenarios:
            raise RuntimeError(f"WarpObjectSlot('{self.object_name}') has no Push scenarios")
        K_act = len(trials)
        if K_act == 0 or K_act > self.chunk_worlds:
            raise ValueError(f"Chunk length K_act={K_act} out of bounds [1, {self.chunk_worlds}]")

        wp = self._wp
        W = self.chunk_worlds
        dev = self.device
        t_lay = self.layout.torch_tensors(device=dev, dtype=torch.float32)

        pad_trials = [trials[i] if i < K_act else trials[0] for i in range(W)]
        sc0 = self.push_scenarios[pad_trials[0].scenario_id % len(self.push_scenarios)]
        total_ticks = int(sc0.base_targets_t.shape[0])

        qpos_batch = np.zeros((W, self.model.nq), dtype=np.float32)
        ctrl_batch = np.zeros((W, self.model.nu), dtype=np.float32)
        obj_init_batch = np.zeros((W, 3), dtype=np.float32)
        dir_xy_batch = np.zeros((W, 2), dtype=np.float32)
        tgt_dist_batch = np.zeros(W, dtype=np.float32)
        axis_z_batch = np.zeros((W, 3), dtype=np.float32)
        is_tippable_batch = np.zeros(W, dtype=np.bool_)
        base_seq_list: List[torch.Tensor] = []

        for w_i, tr in enumerate(pad_trials):
            sc = self.push_scenarios[tr.scenario_id % len(self.push_scenarios)]
            qp = sc.pre_qpos.copy()
            qp[self.target_qpos_adr] += float(tr.dx_m)
            qp[self.target_qpos_adr + 1] += float(tr.dy_m)
            if abs(float(tr.dyaw_rad)) > 1e-6:
                q_new = _quat_mul_wxyz(_quat_z_wxyz(tr.dyaw_rad), sc.obj_nominal_quat_wxyz)
                qp[self.target_qpos_adr + 3 : self.target_qpos_adr + 7] = q_new.astype(np.float32)
            qpos_batch[w_i] = qp
            obj_init_batch[w_i] = sc.obj_init_pos + np.array([tr.dx_m, tr.dy_m, 0.0], dtype=np.float32)
            ctrl_batch[w_i, self.layout.act_ids_25] = np.concatenate([sc.q_arm_pre, sc.q_hand_push])
            dir_xy_batch[w_i] = sc.push_dir_xy.copy()
            tgt_dist_batch[w_i] = float(sc.target_dist_m)
            axis_z_batch[w_i] = sc.init_obj_axis_z.copy()
            is_tippable_batch[w_i] = bool(sc.is_tippable)
            base_seq_list.append(sc.base_targets_t.to(device=dev))

        base_seq_tw = torch.stack(base_seq_list, dim=1)
        phase_ids_t = sc0.phase_ids_t.to(device=dev)
        phase_prog_t = sc0.phase_prog_t.to(device=dev)
        bm_slots = sc0.bookmark_slots
        phase_ids_py = sc0.phase_ids_py

        obj_init_t = torch.tensor(obj_init_batch, dtype=torch.float32, device=dev)
        dir_xy_t = torch.tensor(dir_xy_batch, dtype=torch.float32, device=dev)
        perp_xy_t = torch.stack([-dir_xy_t[:, 1], dir_xy_t[:, 0]], dim=-1)
        tgt_dist_t = torch.tensor(tgt_dist_batch, dtype=torch.float32, device=dev)
        init_axis_t = torch.tensor(axis_z_batch, dtype=torch.float32, device=dev)
        is_tippable_t = torch.tensor(is_tippable_batch, dtype=torch.bool, device=dev)

        self._apply_trial_dynamics(pad_trials)
        qpos_t, _qvel_t, ctrl_t, xpos_t, xmat_t, sd_t = self._reset_warp_state(qpos_batch, ctrl_batch)

        prev_touch_log = torch.zeros((W, 28), dtype=torch.float32, device=dev)
        prev_nudge_25 = torch.zeros((W, 25), dtype=torch.float32, device=dev)
        brain_state = brain.init_state(W, device=dev, dtype=torch.float32) if (use_brain and brain is not None) else None

        push_contact_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        peak_hand_f = torch.zeros(W, dtype=torch.float32, device=dev)
        peak_arm_f = torch.zeros(W, dtype=torch.float32, device=dev)
        nudge_jerk_sum = torch.zeros(W, dtype=torch.float32, device=dev)
        any_nan = torch.zeros(W, dtype=torch.bool, device=dev)

        dt_tick = self.sim_dt * float(self.substeps_per_tick)
        wiggle_rad_seq_t = torch.arange(total_ticks, dtype=torch.float32, device=dev) * (
            2.0 * math.pi * float(wiggle_hz) * dt_tick
        )
        n_push_ticks = max(1.0, float(sum(1 for p in phase_ids_py if p == 9)))

        with torch.no_grad(), torch.cuda.stream(self._torch_stream), wp.ScopedStream(self._wp_stream):
            for tick in range(total_ticks):
                pid_scalar = phase_ids_py[tick]
                pid_w = phase_ids_t[tick : tick + 1].expand(W)
                prog_w = phase_prog_t[tick : tick + 1].expand(W)
                wiggle_rad_w = wiggle_rad_seq_t[tick : tick + 1].expand(W)
                base_w = base_seq_tw[tick]

                cmd_25, brain_state, prev_touch_log, prev_nudge_25, nudge_jerk_sum, _ = self._brain_step_tick(
                    brain=brain,
                    brain_state=brain_state,
                    pert_cache=pert_cache,
                    use_brain=use_brain,
                    base_w=base_w,
                    pid_w=pid_w,
                    prog_w=prog_w,
                    wiggle_rad_w=wiggle_rad_w,
                    prev_touch_log=prev_touch_log,
                    prev_nudge_25=prev_nudge_25,
                    nudge_jerk_sum=nudge_jerk_sum,
                    bm_slot=bm_slots[tick],
                    t_lay=t_lay,
                )
                ctrl_t[:, t_lay["act_ids_25"]] = cmd_25
                self._step_physics_tick()

                any_nan = (
                    any_nan
                    | (~torch.isfinite(qpos_t).all(dim=-1))
                    | (~torch.isfinite(xpos_t[:, self.target_bid]).all(dim=-1))
                )

                audit = audit_contact_opposition_gpu(
                    self.d_warp,
                    self.target_bid,
                    self.geom_to_body_t,
                    self.geom_to_digit_t,
                    n_worlds=W,
                    graph_safe=True,
                )
                max_dig_f = torch.amax(audit.per_digit_forces_6d, dim=-1)
                peak_hand_f = torch.maximum(peak_hand_f, max_dig_f)
                arm_skin_f = torch.amax(sd_t[:, self.arm_skin_adrs_t], dim=-1)
                peak_arm_f = torch.maximum(peak_arm_f, arm_skin_f)

                if pid_scalar == 9:
                    push_contact_sum = push_contact_sum + (audit.total_contact_force_N >= 0.15).to(torch.float32)

            delta_xy = xpos_t[:, self.target_bid, :2] - obj_init_t[:, :2]
            forward_disp_m = (delta_xy * dir_xy_t).sum(dim=-1)
            lateral_drift_m = torch.abs((delta_xy * perp_xy_t).sum(dim=-1))
            xmat_b = xmat_t[:, self.target_bid].view(W, 3, 3)
            z_cos = torch.clamp((xmat_b[:, :, 2] * init_axis_t).sum(dim=-1), 0.0, 1.0)
            tilt_cos = torch.where(is_tippable_t, z_cos, torch.ones(W, dtype=torch.float32, device=dev))

        wp.synchronize()

        return PushEpisodeMetrics(
            forward_disp_m=forward_disp_m[:K_act],
            target_dist_m=tgt_dist_t[:K_act],
            lateral_drift_m=lateral_drift_m[:K_act],
            tilt_cos=tilt_cos[:K_act],
            contact_frac=push_contact_sum[:K_act] / n_push_ticks,
            peak_hand_force_N=peak_hand_f[:K_act],
            peak_arm_skin_N=peak_arm_f[:K_act],
            nudge_jerk_penalty=nudge_jerk_sum[:K_act] / float(total_ticks),
            any_nan=any_nan[:K_act],
        )

    def close(self) -> None:
        self.release_warp()


class WarpEvolutionEnv:
    """
    Multi-object, multi-skill GPU evolution orchestrator running identical math across
    arbitrary `chunk_worlds` (`W=8` locally on RTX 3050, `W=64..256` on cloud GPUs).
    """

    def __init__(
        self,
        object_names: Sequence[str] = ("pen", "sphere_small", "cylinder_slender"),
        chunk_worlds: int = 8,
        seed: int = 42,
        device: torch.device | str = "cuda",
        skills: Sequence[str] = ("pick",),
        skill_weights: Optional[Sequence[float]] = None,
        max_gpu_slots: int = 0,
        scenario_cache_dir: Optional[str] = None,
    ):
        self.device = torch.device(device)
        self.chunk_worlds = max(2, int(chunk_worlds))
        self.object_names = tuple(object_names)
        norm_skills = tuple(dict.fromkeys(str(s).strip().lower() for s in skills if str(s).strip()))
        self.skills: Tuple[str, ...] = norm_skills or ("pick",)
        self.skill_weights = self._resolve_skill_weights(self.skills, skill_weights)

        self.max_gpu_slots = self._resolve_max_gpu_slots(max_gpu_slots, len(self.object_names), self.chunk_worlds)
        lazy_warp = len(self.object_names) > self.max_gpu_slots
        self._gpu_lru: List[str] = []

        self.slots: Dict[str, WarpObjectSlot] = {}
        for idx, name in enumerate(self.object_names):
            slot = WarpObjectSlot(
                object_name=name,
                chunk_worlds=self.chunk_worlds,
                seed=int(seed) + idx * 17,
                device=self.device,
                skills=self.skills,
                lazy_warp=lazy_warp,
                scenario_cache_dir=scenario_cache_dir or None,
            )
            self.slots[name] = slot
            if not lazy_warp:
                self._gpu_lru.append(name)

        self._obj_deck: List[str] = []
        self._obj_cursor: int = 0

    def _resolve_skill_weights(
        self,
        skills: Sequence[str],
        weights: Optional[Sequence[float]],
    ) -> np.ndarray:
        if weights and len(weights) == len(skills):
            arr = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
            s = float(arr.sum())
            if s > 1e-9:
                return arr / s
        default_map = {"pick": 0.55, "place": 0.25, "push": 0.20}
        arr = np.array([default_map.get(sk, 1.0) for sk in skills], dtype=np.float64)
        return arr / float(max(arr.sum(), 1e-9))

    def _resolve_max_gpu_slots(self, requested: int, n_objs: int, chunk_worlds: int) -> int:
        if int(requested) > 0:
            return max(1, int(requested))
        vram_gib = 8.0
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
                vram_gib = float(torch.cuda.get_device_properties(dev_idx).total_memory) / float(1024 ** 3)
            except Exception:
                vram_gib = 8.0
        if vram_gib < 8.0:
            return min(max(1, n_objs), 2)
        if vram_gib >= 20.0:
            if chunk_worlds <= 64:
                return max(1, n_objs)
            return min(max(1, n_objs), 8)
        return min(max(1, n_objs), 4)

    def _acquire_slot(self, object_name: str) -> WarpObjectSlot:
        slot = self.slots[object_name]
        if object_name in self._gpu_lru:
            self._gpu_lru.remove(object_name)
            self._gpu_lru.append(object_name)
            slot.ensure_warp_compiled()
            return slot

        while len(self._gpu_lru) >= self.max_gpu_slots:
            evict_name = self._gpu_lru.pop(0)
            evict_slot = self.slots.get(evict_name)
            if evict_slot is not None:
                evict_slot.release_warp()

        slot.ensure_warp_compiled()
        self._gpu_lru.append(object_name)
        return slot

    def _next_deck_object(self, rng: np.random.Generator) -> str:
        if self._obj_cursor >= len(self._obj_deck):
            self._obj_deck = [self.object_names[int(i)] for i in rng.permutation(len(self.object_names))]
            self._obj_cursor = 0
        name = self._obj_deck[self._obj_cursor]
        self._obj_cursor += 1
        return name

    def _pick_skill_for_slot(self, slot: WarpObjectSlot, rng: np.random.Generator) -> str:
        avail_idx = [i for i, sk in enumerate(self.skills) if slot.has_skill(sk)]
        if not avail_idx:
            return "pick"
        if len(avail_idx) == 1:
            return self.skills[avail_idx[0]]
        w = self.skill_weights[avail_idx]
        w_sum = float(w.sum())
        probs = w / w_sum if w_sum > 1e-9 else np.full(len(avail_idx), 1.0 / len(avail_idx))
        chosen = int(rng.choice(avail_idx, p=probs))
        return self.skills[chosen]

    def build_trial_from_hard_case(self, rec: HardCaseRecord) -> Optional[JitteredTrial]:
        slot = self.slots.get(rec.object_name)
        if slot is None:
            return None
        skill = (rec.skill or "pick").strip().lower()
        if not slot.has_skill(skill):
            skill = "pick"
        if skill == "pick":
            n_sc = max(1, len(slot.scenarios))
        elif skill == "place":
            n_sc = max(1, len(slot.place_scenarios))
        else:
            n_sc = max(1, len(slot.push_scenarios))

        jx = float(rec.aim_jitter_xy_m[0]) if len(rec.aim_jitter_xy_m) >= 1 else 0.0
        jy = float(rec.aim_jitter_xy_m[1]) if len(rec.aim_jitter_xy_m) >= 2 else 0.0
        base_m = max(float(slot.model.body_mass[slot.target_bid]), 1e-4)
        base_f = max(float(slot.model.geom_friction[slot.target_geom_ids[0], 0]), 1e-4) if len(slot.target_geom_ids) else 0.9
        rec_f = float(rec.friction_3d[0]) if rec.friction_3d else base_f
        return JitteredTrial(
            object_name=rec.object_name,
            scenario_id=abs(int(rec.seed)) % n_sc,
            dx_m=float(np.clip(jx, -0.015, 0.015)),
            dy_m=float(np.clip(jy, -0.015, 0.015)),
            dyaw_rad=math.radians(float(np.clip(rec.aim_jitter_yaw_deg, -18.0, 18.0))),
            mass_scale=float(np.clip(float(rec.mass) / base_m, 0.65, 1.50)),
            slide_fric_scale=float(np.clip(rec_f / base_f, 0.60, 1.40)),
            hard_case_id=rec.case_id,
            tag=f"hard:{rec.failure_reason}",
            skill=skill,
        )

    def sample_training_trials(
        self,
        n_groups: int,
        rng: np.random.Generator,
        jitter_xy_mm: float = 7.0,
        jitter_yaw_deg: float = 7.0,
        hard_cases: Optional[Sequence[HardCaseRecord]] = None,
        hard_frac: float = 0.25,
        balanced_objects: bool = True,
    ) -> List[JitteredTrial]:
        trials: List[JitteredTrial] = []
        hc_list = list(hard_cases) if hard_cases else []
        hc_idx = 0
        for _g in range(int(n_groups)):
            if hc_list and hc_idx < len(hc_list) and rng.random() < float(hard_frac):
                tr_hc = self.build_trial_from_hard_case(hc_list[hc_idx])
                hc_idx += 1
                if tr_hc is not None:
                    trials.append(tr_hc)
                    continue

            obj_name = (
                self._next_deck_object(rng)
                if balanced_objects
                else self.object_names[int(rng.integers(0, len(self.object_names)))]
            )
            slot = self.slots[obj_name]
            skill = self._pick_skill_for_slot(slot, rng)

            if skill == "place":
                sc_id = int(rng.integers(0, len(slot.place_scenarios)))
                dz_p = 0.0 if rng.random() < 0.20 else float(rng.uniform(-0.008, 0.008))
                trials.append(
                    JitteredTrial(
                        object_name=obj_name,
                        scenario_id=sc_id,
                        mass_scale=float(rng.uniform(0.80, 1.25)),
                        slide_fric_scale=float(rng.uniform(0.75, 1.15)),
                        tag=f"place_dz({dz_p*1000:+.1f})",
                        skill="place",
                        dz_place_m=dz_p,
                    )
                )
            elif skill == "push":
                sc_id = int(rng.integers(0, len(slot.push_scenarios)))
                jxy = float(jitter_xy_mm) * 0.001
                dx = float(rng.uniform(-jxy, jxy))
                dy = float(rng.uniform(-jxy, jxy))
                dyaw = math.radians(float(rng.uniform(-jitter_yaw_deg, jitter_yaw_deg)))
                trials.append(
                    JitteredTrial(
                        object_name=obj_name,
                        scenario_id=sc_id,
                        dx_m=dx,
                        dy_m=dy,
                        dyaw_rad=dyaw,
                        mass_scale=float(rng.uniform(0.80, 1.25)),
                        slide_fric_scale=float(rng.uniform(0.75, 1.20)),
                        tag=f"push_j({dx*1000:+.1f},{dy*1000:+.1f})",
                        skill="push",
                    )
                )
            else:
                sc_id = int(rng.integers(0, len(slot.scenarios)))
                jxy = float(jitter_xy_mm) * 0.001
                if rng.random() < 0.20:
                    dx = float(rng.uniform(-0.002, 0.002))
                    dy = float(rng.uniform(-0.002, 0.002))
                    dyaw = math.radians(float(rng.uniform(-2.0, 2.0)))
                else:
                    dx = float(rng.uniform(-jxy, jxy))
                    dy = float(rng.uniform(-jxy, jxy))
                    dyaw = math.radians(float(rng.uniform(-jitter_yaw_deg, jitter_yaw_deg)))
                trials.append(
                    JitteredTrial(
                        object_name=obj_name,
                        scenario_id=sc_id,
                        dx_m=dx,
                        dy_m=dy,
                        dyaw_rad=dyaw,
                        mass_scale=float(rng.uniform(0.85, 1.20)),
                        slide_fric_scale=float(rng.uniform(0.85, 1.15)),
                        tag=f"gen_j({dx*1000:+.1f},{dy*1000:+.1f})",
                        skill="pick",
                    )
                )
        return trials

    def build_validation_suite(
        self,
        trials_per_object: int = 5,
        jitter_xy_mm: float = 8.0,
        jitter_yaw_deg: float = 8.0,
        seed: int = 2026,
        place_trials_per_object: int = 2,
        push_trials_per_object: int = 2,
    ) -> List[JitteredTrial]:
        rng = np.random.default_rng(int(seed))
        jxy = float(jitter_xy_mm) * 0.001
        suite: List[JitteredTrial] = []
        regimes = ((1.0, 1.0), (1.20, 0.72))

        for obj_name in self.object_names:
            slot = self.slots[obj_name]
            if "pick" in self.skills and slot.scenarios:
                for i in range(int(trials_per_object)):
                    sc_id = i % len(slot.scenarios)
                    if i == 0:
                        dx, dy, dyaw, ms, fs = 0.0, 0.0, 0.0, 1.0, 1.0
                    else:
                        dx = float(rng.uniform(-jxy, jxy))
                        dy = float(rng.uniform(-jxy, jxy))
                        dyaw = math.radians(float(rng.uniform(-jitter_yaw_deg, jitter_yaw_deg)))
                        ms, fs = regimes[i % len(regimes)]
                    suite.append(
                        JitteredTrial(
                            object_name=obj_name,
                            scenario_id=sc_id,
                            dx_m=dx,
                            dy_m=dy,
                            dyaw_rad=dyaw,
                            mass_scale=ms,
                            slide_fric_scale=fs,
                            tag=f"val_pick_{i}",
                            skill="pick",
                        )
                    )

            if "place" in self.skills and slot.place_scenarios and int(place_trials_per_object) > 0:
                for i in range(int(place_trials_per_object)):
                    sc_id = i % len(slot.place_scenarios)
                    ms, fs = regimes[i % len(regimes)]
                    dz = 0.0 if i == 0 else float(rng.uniform(-0.007, 0.007))
                    suite.append(
                        JitteredTrial(
                            object_name=obj_name,
                            scenario_id=sc_id,
                            mass_scale=ms,
                            slide_fric_scale=fs,
                            tag=f"val_place_{i}",
                            skill="place",
                            dz_place_m=dz,
                        )
                    )

            if "push" in self.skills and slot.push_scenarios and int(push_trials_per_object) > 0:
                for i in range(int(push_trials_per_object)):
                    sc_id = i % len(slot.push_scenarios)
                    ms, fs = regimes[i % len(regimes)]
                    dx = 0.0 if i == 0 else float(rng.uniform(-0.5 * jxy, 0.5 * jxy))
                    dy = 0.0 if i == 0 else float(rng.uniform(-0.5 * jxy, 0.5 * jxy))
                    suite.append(
                        JitteredTrial(
                            object_name=obj_name,
                            scenario_id=sc_id,
                            dx_m=dx,
                            dy_m=dy,
                            mass_scale=ms,
                            slide_fric_scale=fs,
                            tag=f"val_push_{i}",
                            skill="push",
                        )
                    )
        return suite

    def evaluate_population(
        self,
        brain: PhaseTactileNeuralEngine,
        trials_by_group: Sequence[JitteredTrial],
        pair_seeds: Sequence[int],
        sigma: float,
    ) -> Dict[str, Any]:
        """
        Evaluates `K = len(pair_seeds)` antithetic `+/-` mirror pairs evenly split across
        `G = len(trials_by_group)` scene groups using Common Random Numbers.
        """
        K = len(pair_seeds)
        G = len(trials_by_group)
        if K == 0 or G == 0 or (K % G != 0):
            raise ValueError(f"K={K} pairs must divide evenly across G={G} trials_by_group")
        pairs_per_group = K // G

        fit_plus = torch.empty(K, dtype=torch.float32, device=self.device)
        fit_minus = torch.empty(K, dtype=torch.float32, device=self.device)
        group_ids = torch.empty(K, dtype=torch.int64, device=self.device)
        all_passed: List[torch.Tensor] = []
        all_fakes: List[torch.Tensor] = []
        all_lifts: List[torch.Tensor] = []
        all_opps: List[torch.Tensor] = []
        skill_scores: Dict[str, List[torch.Tensor]] = {}
        skill_pass: Dict[str, List[torch.Tensor]] = {}
        skill_fakes: Dict[str, int] = {}

        max_pairs_per_chunk = max(1, self.chunk_worlds // 2)

        for g_idx, trial in enumerate(trials_by_group):
            slot = self._acquire_slot(trial.object_name)
            sk = trial.skill if slot.has_skill(trial.skill) else "pick"
            p_start = g_idx * pairs_per_group
            p_end = p_start + pairs_per_group
            group_ids[p_start:p_end] = g_idx

            for c_start in range(p_start, p_end, max_pairs_per_chunk):
                c_end = min(p_end, c_start + max_pairs_per_chunk)
                sub_seeds = list(pair_seeds[c_start:c_end])
                m = len(sub_seeds)
                chunk_seeds: List[int] = []
                chunk_signs: List[float] = []
                for s in sub_seeds:
                    chunk_seeds.extend([s, s])
                    chunk_signs.extend([1.0, -1.0])
                while len(chunk_seeds) < self.chunk_worlds:
                    chunk_seeds.append(sub_seeds[-1])
                    chunk_signs.append(0.0)

                pert_cache = prepare_perturbation_cache(
                    brain,
                    seeds=chunk_seeds,
                    signs=chunk_signs,
                    sigma=float(sigma),
                    device=self.device,
                    dtype=torch.float32,
                )
                n_w = 2 * m
                if sk == "place":
                    metrics = slot.rollout_place_chunk([trial] * n_w, brain=brain, pert_cache=pert_cache, use_brain=True)
                    fres = compute_place_fitness_from_metrics(metrics)
                    tot_fit = fres["total_fitness"]
                    passed = fres["passed_place"]
                    fakes = torch.zeros(n_w, dtype=torch.bool, device=self.device)
                    lifts = torch.zeros(n_w, dtype=torch.float32, device=self.device)
                    opps = torch.zeros(n_w, dtype=torch.float32, device=self.device)
                    any_nan = metrics.any_nan
                elif sk == "push":
                    metrics = slot.rollout_push_chunk([trial] * n_w, brain=brain, pert_cache=pert_cache, use_brain=True)
                    fres = compute_push_fitness_from_metrics(metrics)
                    tot_fit = fres["total_fitness"]
                    passed = fres["passed_push"]
                    fakes = torch.zeros(n_w, dtype=torch.bool, device=self.device)
                    lifts = torch.zeros(n_w, dtype=torch.float32, device=self.device)
                    opps = torch.zeros(n_w, dtype=torch.float32, device=self.device)
                    any_nan = metrics.any_nan
                else:
                    metrics = slot.rollout_chunk([trial] * n_w, brain=brain, pert_cache=pert_cache, use_brain=True)
                    fres = compute_pick_fitness(metrics)
                    tot_fit = fres.total_fitness
                    passed = fres.passed_pick_shake
                    fakes = fres.fake_single_finger_lift
                    lifts = metrics.hold_final_lift_m
                    opps = metrics.close_opp_score * 100.0 + 60.0
                    any_nan = metrics.any_nan

                if bool(any_nan.any().item()):
                    log_anomaly(
                        "evolution.warp_es",
                        "WARP_ES_NONFINITE_ROLLOUT",
                        f"Detected non-finite qpos in {sk} rollout chunk for '{trial.object_name}'",
                        severity="WARNING",
                        object_name=trial.object_name,
                        skill=sk,
                        n_nan=int(any_nan.sum().item()),
                    )

                fit_plus[c_start:c_end] = tot_fit[0::2]
                fit_minus[c_start:c_end] = tot_fit[1::2]
                all_passed.append(passed)
                all_fakes.append(fakes)
                all_lifts.append(lifts)
                all_opps.append(opps)
                skill_scores.setdefault(sk, []).append(tot_fit.detach())
                skill_pass.setdefault(sk, []).append(passed.detach())
                skill_fakes[sk] = skill_fakes.get(sk, 0) + int(fakes.sum().item())

        passed_t = torch.cat(all_passed, dim=0)
        fakes_t = torch.cat(all_fakes, dim=0)
        lifts_t = torch.cat(all_lifts, dim=0)
        opps_t = torch.cat(all_opps, dim=0)
        all_fit_t = torch.cat([fit_plus, fit_minus], dim=0)

        per_skill = {}
        for sk_name, sc_list in skill_scores.items():
            sc_cat = torch.cat(sc_list, dim=0)
            ps_cat = torch.cat(skill_pass[sk_name], dim=0)
            per_skill[sk_name] = {
                "n": int(sc_cat.numel()),
                "pass_rate": float(ps_cat.float().mean().item()),
                "mean_fitness": float(sc_cat.mean().item()),
                "fake_lifts": int(skill_fakes.get(sk_name, 0)),
            }

        pick_mask_n = len(skill_scores.get("pick", []))
        return {
            "fitness_plus": fit_plus,
            "fitness_minus": fit_minus,
            "group_ids": group_ids,
            "mean_fitness": float(all_fit_t.mean().item()),
            "pass_rate": float(passed_t.float().mean().item()),
            "fake_lifts": int(fakes_t.sum().item()),
            "mean_lift_cm": float(lifts_t.mean().item() * 100.0) if pick_mask_n else 0.0,
            "mean_opp_deg": float(opps_t.mean().item()) if pick_mask_n else 0.0,
            "per_skill": per_skill,
        }

    def evaluate_suite(
        self,
        brain: Optional[PhaseTactileNeuralEngine],
        eval_trials: Sequence[JitteredTrial],
        use_brain: bool = True,
    ) -> Dict[str, Any]:
        """Evaluates unperturbed `brain` (or open-loop) over `eval_trials` using batched chunks."""
        n_total = len(eval_trials)
        per_trial: List[Optional[Dict[str, Any]]] = [None] * n_total

        # Group by (object_name, skill, rounded mass_scale, rounded slide_fric_scale)
        buckets: Dict[Tuple[str, str, float, float], List[Tuple[int, JitteredTrial]]] = {}
        for idx, tr in enumerate(eval_trials):
            key = (
                tr.object_name,
                (tr.skill or "pick").strip().lower(),
                round(float(tr.mass_scale), 3),
                round(float(tr.slide_fric_scale), 3),
            )
            buckets.setdefault(key, []).append((idx, tr))

        for (obj_name, sk_req, _ms, _fs), items in buckets.items():
            slot = self._acquire_slot(obj_name)
            sk = sk_req if slot.has_skill(sk_req) else "pick"
            for start in range(0, len(items), self.chunk_worlds):
                batch_pairs = items[start : start + self.chunk_worlds]
                batch_trials = [p[1] for p in batch_pairs]
                if sk == "place":
                    metrics = slot.rollout_place_chunk(batch_trials, brain=brain, pert_cache=None, use_brain=use_brain)
                    fres = compute_place_fitness_from_metrics(metrics)
                    for k_i, (orig_idx, tr) in enumerate(batch_pairs):
                        any_nan_i = bool(metrics.any_nan[k_i].item())
                        rec = {
                            "object": tr.object_name,
                            "skill": "place",
                            "tag": tr.tag,
                            "fitness": _safe_finite_float(float(fres["total_fitness"][k_i].item()), default=-10.0),
                            "passed": False if any_nan_i else bool(fres["passed_place"][k_i].item()),
                            "fake_lift": False,
                            "any_nan": any_nan_i,
                            "hold_lift_cm": 0.0,
                            "close_opp_deg": 0.0,
                            "hard_case_id": tr.hard_case_id,
                        }
                        per_trial[orig_idx] = rec
                elif sk == "push":
                    metrics = slot.rollout_push_chunk(batch_trials, brain=brain, pert_cache=None, use_brain=use_brain)
                    fres = compute_push_fitness_from_metrics(metrics)
                    for k_i, (orig_idx, tr) in enumerate(batch_pairs):
                        any_nan_i = bool(metrics.any_nan[k_i].item())
                        rec = {
                            "object": tr.object_name,
                            "skill": "push",
                            "tag": tr.tag,
                            "fitness": _safe_finite_float(float(fres["total_fitness"][k_i].item()), default=-10.0),
                            "passed": False if any_nan_i else bool(fres["passed_push"][k_i].item()),
                            "fake_lift": False,
                            "any_nan": any_nan_i,
                            "hold_lift_cm": 0.0,
                            "close_opp_deg": 0.0,
                            "hard_case_id": tr.hard_case_id,
                        }
                        per_trial[orig_idx] = rec
                else:
                    metrics = slot.rollout_chunk(batch_trials, brain=brain, pert_cache=None, use_brain=use_brain)
                    fres = compute_pick_fitness(metrics)
                    for k_i, (orig_idx, tr) in enumerate(batch_pairs):
                        raw_lift_cm = float(metrics.hold_final_lift_m[k_i].item() * 100.0)
                        raw_opp_deg = float(metrics.close_opp_score[k_i].item() * 100.0 + 60.0)
                        any_nan_i = (
                            bool(metrics.any_nan[k_i].item())
                            or (not math.isfinite(raw_lift_cm))
                            or (not math.isfinite(raw_opp_deg))
                        )
                        rec = {
                            "object": tr.object_name,
                            "skill": "pick",
                            "tag": tr.tag,
                            "fitness": _safe_finite_float(float(fres.total_fitness[k_i].item()), default=-10.0),
                            "passed": False if any_nan_i else bool(fres.passed_pick_shake[k_i].item()),
                            "fake_lift": False if any_nan_i else bool(fres.fake_single_finger_lift[k_i].item()),
                            "any_nan": any_nan_i,
                            "hold_lift_cm": 0.0 if any_nan_i else raw_lift_cm,
                            "close_opp_deg": 0.0 if any_nan_i else raw_opp_deg,
                            "hard_case_id": tr.hard_case_id,
                        }
                        per_trial[orig_idx] = rec

        ordered_trials: List[Dict[str, Any]] = [r for r in per_trial if r is not None]
        return _summarize_eval_trials(ordered_trials)

    def close(self) -> None:
        for slot in self.slots.values():
            slot.close()
        self.slots.clear()
        self._gpu_lru.clear()


def _safe_finite_float(val: float, default: float = 0.0) -> float:
    """Returns `float(val)` when finite, otherwise `float(default)`."""
    fval = float(val)
    return fval if math.isfinite(fval) else float(default)


def _finite_mean(vals: Sequence[float], default: float = 0.0) -> float:
    """Computes arithmetic mean over finite entries only, avoiding NaN propagation."""
    finite = [float(v) for v in vals if math.isfinite(float(v))]
    return float(sum(finite) / float(len(finite))) if finite else float(default)


def _summarize_eval_trials(ordered_trials: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates `evaluate_suite` per-trial records with NaN-safe summary statistics."""
    per_obj: Dict[str, List[Dict[str, Any]]] = {}
    per_sk: Dict[str, List[Dict[str, Any]]] = {}
    sanitized_trials: List[Dict[str, Any]] = []

    for rec in ordered_trials:
        row = dict(rec)
        row_nan = bool(row.get("any_nan", False)) or (not math.isfinite(float(row.get("fitness", 0.0))))
        row["any_nan"] = row_nan
        row["fitness"] = _safe_finite_float(float(row.get("fitness", -10.0)), default=-10.0)
        row["hold_lift_cm"] = (
            0.0 if row_nan else _safe_finite_float(float(row.get("hold_lift_cm", 0.0)), default=0.0)
        )
        row["close_opp_deg"] = (
            0.0 if row_nan else _safe_finite_float(float(row.get("close_opp_deg", 0.0)), default=0.0)
        )
        if row_nan:
            row["passed"] = False
            row["fake_lift"] = False
        sanitized_trials.append(row)
        per_obj.setdefault(str(row["object"]), []).append(row)
        per_sk.setdefault(str(row["skill"]), []).append(row)

    per_object_summary: Dict[str, Any] = {}
    for obj_name, recs in per_obj.items():
        pick_recs = [r for r in recs if r["skill"] == "pick"]
        per_object_summary[obj_name] = {
            "n": len(recs),
            "pass_rate": float(np.mean([1.0 if r["passed"] else 0.0 for r in recs])),
            "mean_fitness": _finite_mean([r["fitness"] for r in recs], default=-10.0),
            "fake_lifts": int(sum(1 for r in recs if r["fake_lift"])),
            "nan_trials": int(sum(1 for r in recs if r["any_nan"])),
            "mean_lift_cm": _finite_mean([r["hold_lift_cm"] for r in pick_recs], default=0.0) if pick_recs else 0.0,
        }

    per_skill_summary: Dict[str, Any] = {}
    for sk_name, recs in per_sk.items():
        per_skill_summary[sk_name] = {
            "n": len(recs),
            "pass_rate": float(np.mean([1.0 if r["passed"] else 0.0 for r in recs])),
            "mean_fitness": _finite_mean([r["fitness"] for r in recs], default=-10.0),
            "fake_lifts": int(sum(1 for r in recs if r["fake_lift"])),
            "nan_trials": int(sum(1 for r in recs if r["any_nan"])),
        }

    pick_all = per_sk.get("pick", [])
    return {
        "n": len(sanitized_trials),
        "pass_rate": (
            float(np.mean([1.0 if r["passed"] else 0.0 for r in sanitized_trials])) if sanitized_trials else 0.0
        ),
        "mean_fitness": _finite_mean([r["fitness"] for r in sanitized_trials], default=0.0) if sanitized_trials else 0.0,
        "fake_lifts": int(sum(1 for r in sanitized_trials if r["fake_lift"])),
        "nan_trials": int(sum(1 for r in sanitized_trials if r["any_nan"])),
        "mean_lift_cm": _finite_mean([r["hold_lift_cm"] for r in pick_all], default=0.0) if pick_all else 0.0,
        "mean_opp_deg": _finite_mean([r["close_opp_deg"] for r in pick_all], default=0.0) if pick_all else 0.0,
        "per_object": per_object_summary,
        "per_skill": per_skill_summary,
        "trials": sanitized_trials,
    }
