#!/usr/bin/env python3
"""
Option-3 GPU-Batched MuJoCo-Warp 117,504-Test Stress-Testing & Telemetry Engine.

Executes the deterministic Cartesian matrix (`evaluation/stress_matrix.py`) across
all 17 GUI procedural & mesh objects, 144 physics/pose/clutter regimes, and 48
manipulation interactions per config:
  - 30 Pick (10 exact finger-subset modes x 3 unused-finger postures)
  -  4 Place (auto pick + 4 GUI placement targets)
  - 12 Push (4 angles x 3 anti-tipping recipes/postures)
  -  2 Multi-Regrasp (slip_drop_regrasp + push_drift_regrasp with live replanning)

Writes streaming heavy moment-by-moment compressed JSONL shards + summary CSV +
failure taxonomy digest + atomic checkpoint (`evaluation/stress_logger.py`), plus
multi-process CPU MuJoCo + TactileSafetyShield parity spot-checks.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import datetime
import glob
import json
import math
import multiprocessing
import os
import queue
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from evaluation.stress_logger import (
    StressLogger,
    find_chunk_file,
    load_verified_chunk,
    merge_worker_runs,
    write_verified_chunk,
)
from evaluation.stress_matrix import (
    INTERACTIONS,
    OBJECT_SLUG_MAP,
    STRESS_OBJECTS,
    StressCase,
    case_from_test_id,
    deterministic_clutter_seed,
    evaluate_strict_verdict,
    iter_object_cases,
)
from physics_grasp_gui import PhysicsGraspStudio
from tactile.gpu_batched_ik import GPUBatchedArmIK
from tactile.gpu_object_sdf import GPUSceneSDF, _GPUGeomPart, _eval_part_sdf
from tactile.grasp_manifold_sampler import (
    GRASP_MODE_SPECS,
    SeededGraspBatch,
    sample_seeded_grasp_batch,
)
from tactile.object_surface_model import ObjectPhysicsModel
from tactile.physics_grasp_synthesizer import (
    _HAND_OPEN_WRAP,
    DIGIT_NAMES,
    GraspPlan,
    PhysicsGraspSynthesizer,
    PlacePlan,
    PushPlan,
)
from tactile.tactile_sensor_suite import TACTILE_ZONE_SPECS, TactileSafetyShield, TactileSensorSuite
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER
from teleop.retargeting import apply_hand_18d_to_qpos
from training.procedural_grasp_planner import ProceduralGraspPlanner
from training.procedural_objects import ProceduralObjectGenerator
from training.procedural_scene_injector import ProceduralSceneInjector


FRANKA_HOME = ProceduralGraspPlanner.FRANKA_HOME


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_XML_PATH = os.path.join(REPO_ROOT, "franka_shadow_scene.xml")
TABLE_Z = 0.0125
SIM_TIMESTEP = 0.003
SUBSTEPS_PER_TICK = 8  # 24 ms per logical tick

HAND_ACT_NAMES: Tuple[str, ...] = (
    "rh_A_THJ5", "rh_A_THJ4", "rh_A_THJ3", "rh_A_THJ2", "rh_A_THJ1",
    "rh_A_FFJ4", "rh_A_FFJ3", "rh_A_FFJ0",
    "rh_A_MFJ4", "rh_A_MFJ3", "rh_A_MFJ0",
    "rh_A_RFJ4", "rh_A_RFJ3", "rh_A_RFJ0",
    "rh_A_LFJ5", "rh_A_LFJ4", "rh_A_LFJ3", "rh_A_LFJ0",
)

# Canonical tick counts per phase (matches 24 ms/tick dynamics)
PICK_PHASES: Tuple[Tuple[str, int], ...] = (
    ("approach", 10),
    ("descend", 8),
    ("preshape_pause", 2),
    ("close", 8),
    ("lift", 10),
    ("hold", 6),
)
PLACE_PHASES: Tuple[Tuple[str, int], ...] = (
    ("transit_above", 10),
    ("lower_place", 10),
    ("release", 6),
    ("retreat", 8),
    ("settle", 10),
)
PUSH_PHASES: Tuple[Tuple[str, int], ...] = (
    ("push_approach", 9),
    ("push_contact", 7),
    ("push_stroke", 14),
    ("push_retract", 9),
)


def _quat_mul_batch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    return q1


def _rotmat_to_rpy_deg_torch(R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extracts intrinsic XYZ Euler (roll, pitch, yaw) in degrees from `(..., 3, 3)`."""
    sy = torch.clamp(R[..., 0, 2], -0.999999, 0.999999)
    pitch = torch.asin(sy)
    roll = torch.atan2(-R[..., 1, 2], R[..., 2, 2])
    yaw = torch.atan2(-R[..., 0, 1], R[..., 0, 0])
    rad2deg = 180.0 / math.pi
    return roll * rad2deg, pitch * rad2deg, yaw * rad2deg


def _rotmat_to_rpy_deg_np(R: np.ndarray) -> Tuple[float, float, float]:
    sy = float(np.clip(R[0, 2], -0.999999, 0.999999))
    pitch = math.degrees(math.asin(sy))
    roll = math.degrees(math.atan2(-R[1, 2], R[2, 2]))
    yaw = math.degrees(math.atan2(-R[0, 1], R[0, 0]))
    return roll, pitch, yaw


@dataclass
class CanonicalScene:
    """Reusable single-model container for one of the 17 stress-test objects + 3 clutter slots."""

    object_name: str
    object_slug: str
    model: mujoco.MjModel
    target_body_name: str
    target_bid: int
    target_qpos_adr: int
    target_dof_adr: int
    target_subtree_bids: np.ndarray
    target_subtree_gids: np.ndarray
    baseline_body_mass: np.ndarray
    baseline_body_inertia: np.ndarray
    baseline_geom_friction: np.ndarray
    clutter_names: Tuple[str, ...]
    clutter_bids: np.ndarray
    clutter_qpos_adrs: np.ndarray
    clutter_dof_adrs: np.ndarray
    arm_joint_qpos_idx: np.ndarray
    arm_joint_dof_idx: np.ndarray
    arm_act_ids: np.ndarray
    hand_qpos_idx: np.ndarray
    hand_dof_idx: np.ndarray
    hand_act_ids: np.ndarray


def _subtree_bodies_and_geoms(model: mujoco.MjModel, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
    bids = {int(body_id)}
    changed = True
    while changed:
        changed = False
        for b in range(model.nbody):
            if b not in bids and int(model.body_parentid[b]) in bids:
                bids.add(b)
                changed = True
    gids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bids]
    return np.array(sorted(bids), dtype=np.int32), np.array(sorted(gids), dtype=np.int32)


def build_object_canonical_scene(object_name: str, base_xml_path: str = BASE_XML_PATH) -> CanonicalScene:
    """Builds a fixed-topology MuJoCo model with 1 target + 3 reusable clutter bodies."""
    if object_name not in OBJECT_SLUG_MAP:
        raise ValueError(f"Unknown object name {object_name!r}")
    slug = OBJECT_SLUG_MAP[object_name]

    with open(base_xml_path, "r", encoding="utf-8") as f:
        base_xml = f.read()

    if object_name.startswith("soda_can"):
        target_body_name = "soda_can"
        root = ET.fromstring(base_xml)
        wb = root.find("worldbody")
        for b in list(wb.findall("body")):
            if b.get("name", "") in ("cereal_box", "juice_pack", "chips_packet"):
                wb.remove(b)
        raw_xml = ET.tostring(root, encoding="unicode")
    elif object_name.startswith("chips_packet"):
        target_body_name = "chips_packet"
        root = ET.fromstring(base_xml)
        wb = root.find("worldbody")
        for b in list(wb.findall("body")):
            if b.get("name", "") in ("cereal_box", "juice_pack", "soda_can"):
                wb.remove(b)
        raw_xml = ET.tostring(root, encoding="unicode")
    else:
        gen = ProceduralObjectGenerator(rng_seed=42, wide_physics=True)
        target_obj = PhysicsGraspStudio._build_procedural_object(gen, object_name, name="target_item")
        inj = ProceduralSceneInjector(base_xml_path=base_xml_path, obj_gen=gen, rng_seed=42)
        raw_xml, target_obj, _, _ = inj.build_scene(target_object=target_obj, num_clutter=0, distinct_clutter=True)
        target_body_name = target_obj.name

    # Always inject 3 reusable clutter slots parked below floor by default so nq/nv/nbody stays constant
    root = ET.fromstring(raw_xml)
    wb = root.find("worldbody")
    c_gen = ProceduralObjectGenerator(rng_seed=1001, wide_physics=True)
    clutter_names: List[str] = []
    for idx in range(3):
        c_name = f"clutter_item_{idx + 1}"
        c_obj = c_gen.sample_random_object(c_name)
        c_el = ET.fromstring(c_obj.xml_string.strip())
        c_el.set("pos", f"{2.0 + 0.5 * idx:.2f} 2.00 -5.00")
        wb.append(c_el)
        clutter_names.append(c_name)

    final_xml = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(final_xml)

    target_bid = int(model.body(target_body_name).id)
    tj = int(model.body_jntadr[target_bid])
    target_qpos_adr = int(model.jnt_qposadr[tj])
    target_dof_adr = int(model.jnt_dofadr[tj])
    t_sub_b, t_sub_g = _subtree_bodies_and_geoms(model, target_bid)

    c_bids = np.array([int(model.body(cn).id) for cn in clutter_names], dtype=np.int32)
    c_qadrs = np.array([int(model.jnt_qposadr[int(model.body_jntadr[b])]) for b in c_bids], dtype=np.int32)
    c_dadrs = np.array([int(model.jnt_dofadr[int(model.body_jntadr[b])]) for b in c_bids], dtype=np.int32)

    arm_q = np.array([int(model.jnt_qposadr[int(model.joint(f"joint{i}").id)]) for i in range(1, 8)], dtype=np.int32)
    arm_d = np.array([int(model.jnt_dofadr[int(model.joint(f"joint{i}").id)]) for i in range(1, 8)], dtype=np.int32)
    arm_a = np.array([int(model.actuator(f"actuator{i}").id) for i in range(1, 8)], dtype=np.int32)
    h_q = np.array(
        [int(model.jnt_qposadr[j]) for j in range(model.njnt) if (model.joint(j).name or "").startswith("rh_")],
        dtype=np.int32,
    )
    h_d = np.array(
        [int(model.jnt_dofadr[j]) for j in range(model.njnt) if (model.joint(j).name or "").startswith("rh_")],
        dtype=np.int32,
    )
    h_a = np.array([int(model.actuator(n).id) for n in HAND_ACT_NAMES], dtype=np.int32)

    return CanonicalScene(
        object_name=object_name,
        object_slug=slug,
        model=model,
        target_body_name=target_body_name,
        target_bid=target_bid,
        target_qpos_adr=target_qpos_adr,
        target_dof_adr=target_dof_adr,
        target_subtree_bids=t_sub_b,
        target_subtree_gids=t_sub_g,
        baseline_body_mass=model.body_mass.copy(),
        baseline_body_inertia=model.body_inertia.copy(),
        baseline_geom_friction=model.geom_friction.copy(),
        clutter_names=tuple(clutter_names),
        clutter_bids=c_bids,
        clutter_qpos_adrs=c_qadrs,
        clutter_dof_adrs=c_dadrs,
        arm_joint_qpos_idx=arm_q,
        arm_joint_dof_idx=arm_d,
        arm_act_ids=arm_a,
        hand_qpos_idx=h_q,
        hand_dof_idx=h_d,
        hand_act_ids=h_a,
    )


def _snap_body_to_table(model: mujoco.MjModel, data: mujoco.MjData, body_name: str, qpos_adr: int, dof_adr: int) -> None:
    mujoco.mj_forward(model, data)
    om = ObjectPhysicsModel.from_mujoco(model, data, body_name, table_z=TABLE_Z, num_surface_points=256)
    dz = (TABLE_Z + 0.001) - float(om.aabb_min[2])
    data.qpos[qpos_adr + 2] = float(data.qpos[qpos_adr + 2]) + dz
    data.qvel[dof_adr : dof_adr + 6] = 0.0
    mujoco.mj_forward(model, data)


def setup_physical_scene(
    scene: CanonicalScene,
    data: mujoco.MjData,
    mass_scale: float,
    friction_mu: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    spawn_xy: Tuple[float, float],
    clutter_count: int,
    clutter_seed: int,
    settle: bool = True,
) -> Dict[str, Any]:
    """
    Configures target physics relative to baseline (`mj_setConst`), places target &
    active clutter deterministically, parks unused clutter at z=-5.0, and settles.
    """
    model = scene.model
    model.body_mass[:] = scene.baseline_body_mass
    model.body_inertia[:] = scene.baseline_body_inertia
    model.geom_friction[:] = scene.baseline_geom_friction

    ms = max(0.05, float(mass_scale))
    mu = max(0.05, float(friction_mu))
    for b in scene.target_subtree_bids:
        model.body_mass[int(b)] *= ms
        model.body_inertia[int(b)] *= ms
    for g in scene.target_subtree_gids:
        model.geom_friction[int(g), 0] = mu
    mujoco.mj_setConst(model, data)

    # Reset robot to FRANKA_HOME
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
    else:
        data.qpos[:] = 0.0
    data.qpos[scene.arm_joint_qpos_idx] = FRANKA_HOME
    if len(scene.hand_qpos_idx) > 0:
        data.qpos[scene.hand_qpos_idx] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[scene.arm_act_ids] = FRANKA_HOME
    data.ctrl[scene.hand_act_ids] = 0.0

    # Place target body with exact orientation snapped to tabletop
    q_xyzw = Rotation.from_euler("xyz", [roll_deg, pitch_deg, yaw_deg], degrees=True).as_quat()
    mj_quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    tq = scene.target_qpos_adr
    td = scene.target_dof_adr
    data.qpos[tq : tq + 3] = [float(spawn_xy[0]), float(spawn_xy[1]), 0.25]
    data.qpos[tq + 3 : tq + 7] = mj_quat
    _snap_body_to_table(model, data, scene.target_body_name, tq, td)

    # Deterministic non-overlapping clutter placement; inactive slots parked below world
    rng = np.random.default_rng(int(clutter_seed))
    placed_xy: List[np.ndarray] = [np.array(spawn_xy, dtype=np.float64)]
    active_c = max(0, min(3, int(clutter_count)))
    parked_positions = [np.array([2.0 + 0.5 * k, 2.0, -5.0], dtype=np.float64) for k in range(3)]

    for ci in range(3):
        cq = int(scene.clutter_qpos_adrs[ci])
        cd = int(scene.clutter_dof_adrs[ci])
        cname = scene.clutter_names[ci]
        if ci < active_c:
            chosen = None
            for _ in range(80):
                cand_x = float(rng.uniform(0.16, 0.30))
                cand_y = float(rng.uniform(-0.18, 0.18))
                xy = np.array([cand_x, cand_y], dtype=np.float64)
                d_tgt = float(np.linalg.norm(xy - placed_xy[0]))
                d_oth = min((float(np.linalg.norm(xy - p)) for p in placed_xy[1:]), default=9.9)
                if d_tgt >= 0.115 and d_oth >= 0.090:
                    chosen = xy
                    break
            if chosen is None:
                fallback_y = (0.16 if ci % 2 == 0 else -0.16) if spawn_xy[1] < 0.05 else (-0.16 if ci % 2 == 0 else 0.16)
                chosen = np.array([0.27 - 0.03 * ci, np.clip(fallback_y, -0.18, 0.18)], dtype=np.float64)
            placed_xy.append(chosen)
            cyaw = float(rng.uniform(0.0, 360.0))
            cq_xyzw = Rotation.from_euler("z", cyaw, degrees=True).as_quat()
            data.qpos[cq : cq + 3] = [float(chosen[0]), float(chosen[1]), 0.22]
            data.qpos[cq + 3 : cq + 7] = [cq_xyzw[3], cq_xyzw[0], cq_xyzw[1], cq_xyzw[2]]
            _snap_body_to_table(model, data, cname, cq, cd)
        else:
            data.qpos[cq : cq + 3] = parked_positions[ci]
            data.qpos[cq + 3 : cq + 7] = [1.0, 0.0, 0.0, 0.0]
            data.qvel[cd : cd + 6] = 0.0

    mujoco.mj_forward(model, data)

    if settle:
        active_dofs = [td] + [int(scene.clutter_dof_adrs[ci]) for ci in range(active_c)]
        for st in range(360):
            data.ctrl[scene.arm_act_ids] = FRANKA_HOME
            data.ctrl[scene.hand_act_ids] = 0.0
            for ci in range(active_c, 3):
                cq = int(scene.clutter_qpos_adrs[ci])
                cd = int(scene.clutter_dof_adrs[ci])
                data.qpos[cq : cq + 3] = parked_positions[ci]
                data.qpos[cq + 3 : cq + 7] = [1.0, 0.0, 0.0, 0.0]
                data.qvel[cd : cd + 6] = 0.0
            mujoco.mj_step(model, data)
            if st % 25 == 0:
                data.qvel[scene.arm_joint_dof_idx] = 0.0
                if len(scene.hand_dof_idx) > 0:
                    data.qvel[scene.hand_dof_idx] = 0.0
            if st >= 28 and st % 8 == 0:
                max_lin = max(float(np.linalg.norm(data.qvel[d : d + 3])) for d in active_dofs)
                max_ang = max(float(np.linalg.norm(data.qvel[d + 3 : d + 6])) for d in active_dofs)
                if max_lin < 0.003 and max_ang < 0.03:
                    break

    # Final clean re-pin & zero velocity
    data.qpos[scene.arm_joint_qpos_idx] = FRANKA_HOME
    if len(scene.hand_qpos_idx) > 0:
        data.qpos[scene.hand_qpos_idx] = 0.0
    for ci in range(active_c, 3):
        cq = int(scene.clutter_qpos_adrs[ci])
        data.qpos[cq : cq + 3] = parked_positions[ci]
        data.qpos[cq + 3 : cq + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    actual_mass = float(sum(model.body_mass[int(b)] for b in scene.target_subtree_bids))
    init_pos = data.xpos[scene.target_bid].copy()
    init_rot = data.xmat[scene.target_bid].reshape(3, 3).copy()
    clutter_init = data.xpos[scene.clutter_bids].copy()
    r_d, p_d, y_d = _rotmat_to_rpy_deg_np(init_rot)

    return {
        "mass_kg": actual_mass,
        "friction_mu": mu,
        "qpos": data.qpos.copy(),
        "body_mass": model.body_mass.copy().astype(np.float32),
        "body_inertia": model.body_inertia.copy().astype(np.float32),
        "body_invweight0": model.body_invweight0.copy().astype(np.float32),
        "body_subtreemass": model.body_subtreemass.copy().astype(np.float32),
        "geom_friction": model.geom_friction.copy().astype(np.float32),
        "dof_invweight0": model.dof_invweight0.copy().astype(np.float32),
        "init_pos": init_pos,
        "init_rot": init_rot,
        "init_rpy_deg": [round(r_d, 2), round(p_d, 2), round(y_d, 2)],
        "clutter_init": clutter_init,
        "clutter_active": [ci < active_c for ci in range(3)],
    }


def _concat_seeded_batches(batches: Sequence[SeededGraspBatch]) -> Optional[SeededGraspBatch]:
    non_empty = [b for b in batches if b is not None and len(b.mode_ids) > 0]
    if not non_empty:
        return None
    if len(non_empty) == 1:
        return non_empty[0]
    return SeededGraspBatch(
        palm_pos=np.concatenate([b.palm_pos for b in non_empty], axis=0),
        palm_rot=np.concatenate([b.palm_rot for b in non_empty], axis=0),
        q_hand_init=np.concatenate([b.q_hand_init for b in non_empty], axis=0),
        unused_target_q=np.concatenate([b.unused_target_q for b in non_empty], axis=0),
        active_anchor_mask=np.concatenate([b.active_anchor_mask for b in non_empty], axis=0),
        active_digit_mask=np.concatenate([b.active_digit_mask for b in non_empty], axis=0),
        uses_palm=np.concatenate([b.uses_palm for b in non_empty], axis=0),
        mode_ids=[m for b in non_empty for m in b.mode_ids],
        engagement_levels=[e for b in non_empty for e in b.engagement_levels],
        unused_styles=[u for b in non_empty for u in b.unused_styles],
        part_names=[p for b in non_empty for p in b.part_names],
        target_pts=np.concatenate([b.target_pts for b in non_empty], axis=0),
        local_widths=np.concatenate([b.local_widths for b in non_empty], axis=0),
        parsimony_ranks=np.concatenate([b.parsimony_ranks for b in non_empty], axis=0),
    )


def _cand_summary_dict(plan: Optional[GraspPlan], extra: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if plan is None:
        return None
    out = {
        "topology": str(plan.topology),
        "finger_subset": str(plan.finger_subset),
        "engagement_level": str(plan.engagement_level),
        "unused_posture": str(plan.unused_posture),
        "part_name": str(plan.part_name),
        "q1": round(float(plan.wrench_quality.q1_score), 4),
        "grav_margin": round(float(plan.wrench_quality.gravity_margin), 4),
        "com_torque_ratio": round(float(plan.wrench_quality.com_torque_ratio), 4),
        "min_normal_N": round(float(plan.wrench_quality.min_total_normal_force_N), 2)
        if np.isfinite(plan.wrench_quality.min_total_normal_force_N)
        else -1.0,
        "coverage_zones": int(plan.coverage_zones),
        "grip_force_scale": round(float(plan.grip_force_scale), 3),
        "min_cam_mm": round(float(plan.min_wrist_cam_clearance_m) * 1000.0, 2),
        "score": round(float(plan.total_score), 4),
        "success": bool(plan.success),
    }
    if extra:
        out.update(extra)
    return out


class ConfigPlanBundle:
    """All planned picks, pushes, auto pick, and optimizer diagnostics for one `phys_idx`."""

    def __init__(self) -> None:
        self.pick_plans: Dict[Tuple[str, str], Optional[GraspPlan]] = {}
        self.pick_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.auto_pick_plan: Optional[GraspPlan] = None
        self.auto_pick_meta: Dict[str, Any] = {}
        self.push_plans: Dict[Tuple[float, str], Optional[PushPlan]] = {}
        self.push_meta: Dict[Tuple[float, str], Dict[str, Any]] = {}
        self.planning_ms_total: float = 0.0
        self.opt_diag: Dict[str, Any] = {}
        self.is_upright_tippable: bool = False


def _is_upright_tippable(obj_model: ObjectPhysicsModel, pose_label: str, table_z: float = TABLE_Z) -> bool:
    """Returns True for tall upright non-spherical objects that can topple when pushed."""
    is_pure_sphere = (
        len(obj_model.sub_parts) == 1
        and int(obj_model.sub_parts[0].geom_type) == int(mujoco.mjtGeom.mjGEOM_SPHERE)
    )
    obj_h = float(obj_model.aabb_max[2] - table_z)
    return bool(
        (not is_pure_sphere)
        and pose_label == "upright"
        and obj_h > 0.045
        and obj_h > 1.8 * max(obj_model.support_radius, 0.008)
    )


def _verify_pick_entries_warp(
    entries: Sequence[Dict[str, Any]],
    synth: PhysicsGraspSynthesizer,
    live_data: mujoco.MjData,
    body_name: str,
    scene_sdf: GPUSceneSDF,
    obj_init_pos: np.ndarray,
) -> None:
    """Runs GPU/CPU Warp trajectory verification on pick candidates and updates `sim_verified`."""
    if not entries:
        return
    payloads = [
        {
            "q_arm_pre": e["plan"].q_arm_pre,
            "q_arm_grasp": e["plan"].q_arm_grasp,
            "q_arm_lift": e["plan"].q_arm_lift,
            "q_hand_pre": e["plan"].q_hand_pre,
            "q_hand_grasp": e["plan"].q_hand_grasp,
        }
        for e in entries
    ]
    v_res = synth.warp_verifier.verify_batch(
        live_data,
        body_name,
        payloads,
        scene_sdf,
        obj_init_pos,
        scratch_data=synth._scratch,
    )
    for e_v, vr in zip(entries, v_res):
        e_v["plan"].sim_verified = bool(vr.sim_verified)
        e_v["v_arm"] = float(vr.min_arm_clear_m)
        e_v["v_cam"] = float(vr.min_wrist_cam_clear_m)
        e_v["v_lift"] = float(vr.lift_m)
        e_v["v_checked"] = True


def _verified_pick_sort_key(e: Dict[str, Any]) -> Tuple[Any, ...]:
    """Ranks pick candidates by Warp verification, clean clearances, gravity feasibility, lift, and score."""
    p = e["plan"]
    if p is None:
        return (0, 0, 0, -1.0, -1.0, e["score"])
    if p.sim_verified:
        return (1, 1, 1 if p.wrench_quality.gravity_feasible else 0, 1.0, 1.0, e["score"])
    v_arm = float(e.get("v_arm", 1.0))
    v_cam = float(e.get("v_cam", 1.0))
    clean_clr = 1 if (v_arm >= 0.011 and v_cam >= 0.015) else 0
    clr_floor = min(v_arm, 0.011) + min(v_cam, 0.015)
    lift_bonus = float(e.get("v_lift", 0.0)) if clean_clr else -1.0
    return (0, clean_clr, 1 if p.wrench_quality.gravity_feasible else 0, round(clr_floor, 4), lift_bonus, e["score"])


def _plan_pick_pairs_batched(
    scene: CanonicalScene,
    synth: PhysicsGraspSynthesizer,
    batched_ik: GPUBatchedArmIK,
    obj_model: ObjectPhysicsModel,
    scene_sdf: GPUSceneSDF,
    obstacles: List[Tuple[np.ndarray, float]],
    pick_pairs: Sequence[Tuple[str, str]],
    inner_threads: Optional[int] = None,
    live_data: Optional[mujoco.MjData] = None,
) -> Tuple[
    Dict[Tuple[str, str], Optional[GraspPlan]],
    Dict[Tuple[str, str], Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Any],
    int,
]:
    """
    Plans a batch of `(exact_mode_id, unused_posture)` Pick pairs via GPU/CPU manifold sampling,
    differentiable optimization, batched IK, 6-pose SDF audit, MuJoCo scratch filtering, and LP wrench eval.
    """
    t0 = time.perf_counter()
    mean_mu_obj = max(0.08, float(np.mean(obj_model.surface_mu)))
    obj_height = float(obj_model.aabb_max[2] - TABLE_Z)
    pick_plans: Dict[Tuple[str, str], Optional[GraspPlan]] = {}
    pick_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _sample_pair(pair: Tuple[str, str]) -> Optional[SeededGraspBatch]:
        return sample_seeded_grasp_batch(
            obj_model=obj_model,
            table_z=TABLE_Z,
            grasp_seed=0,
            batch_size=8,
            grip_style="auto",
            unused_posture=pair[1],
            clutter_obstacles=obstacles,
            exact_mode_id=pair[0],
        )

    use_threads = min(8, os.cpu_count() or 4) if inner_threads is None else max(1, int(inner_threads))
    if use_threads <= 1:
        seed_batches = [sb for sb in (_sample_pair(p) for p in pick_pairs) if sb is not None and len(sb.mode_ids) > 0]
    else:
        with ThreadPoolExecutor(max_workers=use_threads) as tpool:
            seed_batches = [sb for sb in tpool.map(_sample_pair, pick_pairs) if sb is not None and len(sb.mode_ids) > 0]

    combined = _concat_seeded_batches(seed_batches)
    all_opt_cands = []
    opt_diag: Dict[str, Any] = {}
    if combined is not None and len(combined.mode_ids) > 0:
        B_tot = len(combined.mode_ids)
        all_opt_cands, opt_diag = synth.gpu_optimizer.optimize(
            combined, obj_model, scene_sdf, n_iters=20, max_keep=B_tot, return_diagnostics=True
        )

    # Bucket optimized candidates per (mode_id, unused_posture): keep top 6 for palm modes, 4 for fingertip modes
    by_pair: Dict[Tuple[str, str], List[Any]] = {k: [] for k in pick_pairs}
    for c in sorted(all_opt_cands, key=lambda x: float(x.gpu_energy)):
        key = (str(c.mode_id), str(c.unused_style))
        pair_cap = 6 if key[0] in ("power_palm_wrap", "hook_4f_palm") else 4
        if key in by_pair and len(by_pair[key]) < pair_cap:
            by_pair[key].append(c)

    # Targeted fallback ONLY for pairs that came back empty from combined pass
    for key in pick_pairs:
        if not by_pair[key]:
            pair_cap = 6 if key[0] in ("power_palm_wrap", "hook_4f_palm") else 4
            sb_fb = sample_seeded_grasp_batch(
                obj_model=obj_model,
                table_z=TABLE_Z,
                grasp_seed=0,
                batch_size=24,
                grip_style="auto",
                unused_posture=key[1],
                clutter_obstacles=obstacles,
                exact_mode_id=key[0],
            )
            if sb_fb is not None and len(sb_fb.mode_ids) > 0:
                fb_cands = synth.gpu_optimizer.optimize(sb_fb, obj_model, scene_sdf, n_iters=20, max_keep=pair_cap)
                by_pair[key].extend(fb_cands[:pair_cap])

    flat_cands: List[Any] = []
    flat_keys: List[Tuple[str, str]] = []
    for key in pick_pairs:
        for c in by_pair[key]:
            flat_cands.append(c)
            flat_keys.append(key)

    evaluated_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {k: [] for k in pick_pairs}
    relaxed_auto_pool: List[Dict[str, Any]] = []

    if flat_cands:
        N = len(flat_cands)
        dev = batched_ik.device
        dtype = batched_ik.dtype
        p_pos_t = torch.tensor(np.stack([c.palm_pos for c in flat_cands]), dtype=dtype, device=dev)
        p_rot_t = torch.tensor(np.stack([c.palm_rot for c in flat_cands]), dtype=dtype, device=dev)
        st_vecs = []
        for c in flat_cands:
            if (not c.uses_palm) and obj_height < 0.04:
                st_vec = np.array([0.0, 0.0, 0.070], dtype=np.float64)
            elif c.palm_rot[2, 1] > 0.35:
                stand_z = max(0.11, float(obj_model.aabb_max[2] - c.target_pt[2]) + 0.065)
                st_vec = np.array([0.0, 0.0, stand_z], dtype=np.float64)
            else:
                a_dir = -c.palm_rot[:, 1]
                st_vec = -0.10 * np.array([a_dir[0], a_dir[1], 0.0], dtype=np.float64) + np.array([0.0, 0.0, 0.06])
            st_vecs.append(st_vec)
        st_t = torch.tensor(np.stack(st_vecs), dtype=dtype, device=dev)

        # Query raw grasp IK first, then run pre/lift IK ONLY on grasp-reachable survivors
        q_g_t, pe_g_t, re_g_t, _ = batched_ik.solve_pose_batch(
            p_pos_t, p_rot_t, seed_qs=None, max_iters=45, pos_tol=0.005, rot_tol=0.08, cpu_fallback=True
        )
        ok_g = (pe_g_t <= 0.025) & (re_g_t <= 0.32)

        q_p_t = q_g_t.clone()
        q_l_t = torch.clamp(
            0.60 * q_g_t + 0.40 * batched_ik.home_q.unsqueeze(0),
            batched_ik.arm_lower.unsqueeze(0),
            batched_ik.arm_upper.unsqueeze(0),
        )
        ok_p = torch.zeros(N, dtype=torch.bool, device=dev)
        surv_idx = torch.nonzero(ok_g, as_tuple=False).squeeze(-1)
        if int(surv_idx.numel()) > 0:
            qp_sub, pep_sub, rep_sub, _ = batched_ik.solve_pose_batch(
                p_pos_t[surv_idx] + st_t[surv_idx],
                p_rot_t[surv_idx],
                seed_qs=q_g_t[surv_idx],
                max_iters=40,
                pos_tol=0.006,
                rot_tol=0.10,
                cpu_fallback=True,
            )
            q_p_t[surv_idx] = qp_sub
            ok_p[surv_idx] = (pep_sub <= 0.035) & (rep_sub <= 0.36)

            lift_off = torch.tensor([0.0, 0.0, 0.17], dtype=dtype, device=dev).view(1, 3)
            ql_sub, pel_sub, _, _ = batched_ik.solve_pose_batch(
                p_pos_t[surv_idx] + lift_off,
                p_rot_t[surv_idx],
                seed_qs=q_g_t[surv_idx],
                max_iters=35,
                pos_tol=0.015,
                rot_tol=0.35,
                cpu_fallback=False,
            )
            retry_mask = pel_sub > 0.045
            if bool(torch.any(retry_mask)):
                lift_off_13 = torch.tensor([0.0, 0.0, 0.13], dtype=dtype, device=dev).view(1, 3)
                r_idx = surv_idx[retry_mask]
                ql_r, pel_r, _, _ = batched_ik.solve_pose_batch(
                    p_pos_t[r_idx] + lift_off_13,
                    p_rot_t[r_idx],
                    seed_qs=q_g_t[r_idx],
                    max_iters=35,
                    pos_tol=0.015,
                    rot_tol=0.35,
                    cpu_fallback=False,
                )
                use_r = pel_r < pel_sub[retry_mask]
                if bool(torch.any(use_r)):
                    ql_sub[retry_mask] = torch.where(use_r.unsqueeze(-1), ql_r, ql_sub[retry_mask])
                    pel_sub[retry_mask] = torch.where(use_r, pel_r, pel_sub[retry_mask])
            q_l_t[surv_idx] = torch.where((pel_sub <= 0.045).unsqueeze(-1), ql_sub, q_l_t[surv_idx])

        with torch.no_grad():
            arch_bias = torch.tensor([0.0, -0.16, 0.0, 0.12, 0.0, 0.0, 0.0], dtype=dtype, device=dev).view(1, 7)
            q_arch_t = torch.clamp(
                0.5 * (batched_ik.home_q.unsqueeze(0) + q_p_t) + arch_bias,
                batched_ik.arm_lower.unsqueeze(0),
                batched_ik.arm_upper.unsqueeze(0),
            )
            q_mid_dg = 0.5 * (q_p_t + q_g_t)
            q_mid_gl = 0.5 * (q_g_t + q_l_t)
            _, _, arm_sp, cam_sp, _, _ = batched_ik.kin.forward_arm(
                torch.cat([q_g_t, q_p_t, q_l_t, q_arch_t, q_mid_dg, q_mid_gl], dim=0)
            )
            n_cam = cam_sp.shape[1]
            ac_sp = torch.cat([cam_sp, arm_sp], dim=1)
            ac_c = scene_sdf.full_scene_sdf(ac_sp[..., :3]) - ac_sp[..., 3]
            cam_vals = torch.min(ac_c[:, :n_cam], dim=-1).values.view(6, N)
            arm_vals = torch.min(ac_c[:, n_cam:], dim=-1).values.view(6, N)
            min_cam_t = torch.min(cam_vals, dim=0).values
            min_arm_t = torch.min(arm_vals, dim=0).values

        q_g_np = q_g_t.cpu().numpy()
        q_p_np = q_p_t.cpu().numpy()
        q_l_np = q_l_t.cpu().numpy()
        pe_g_np = pe_g_t.cpu().numpy()
        re_g_np = re_g_t.cpu().numpy()
        ok_ik_np = (ok_g & ok_p).cpu().numpy()
        min_cam_np = min_cam_t.cpu().numpy()
        min_arm_np = min_arm_t.cpu().numpy()

        has_clutter = bool(scene_sdf.clutter_parts)

        def _severe_palm_or_table_col() -> bool:
            robot_ids = synth.hand_body_ids | synth.arm_body_ids
            for c_idx in range(synth._scratch.ncon):
                con = synth._scratch.contact[c_idx]
                g1, g2 = int(con.geom1), int(con.geom2)
                b1, b2 = int(scene.model.geom_bodyid[g1]), int(scene.model.geom_bodyid[g2])
                rb = b1 if (b1 in robot_ids and g2 in synth.env_table_geom_ids) else (
                    b2 if (b2 in robot_ids and g1 in synth.env_table_geom_ids) else -1
                )
                if rb >= 0:
                    if float(-con.dist) > 0.0025 or rb == synth.palm_body_id or rb in synth.arm_body_ids:
                        return True
            return False

        # Pass A: batched preshape followed by scratch MuJoCo collision filtering (main thread)
        ik_passed_items: List[Tuple[int, Tuple[str, str], Any]] = []
        ik_pass_per_key: Dict[Tuple[str, str], int] = {}
        for i, cand in enumerate(flat_cands):
            key = flat_keys[i]
            if ik_pass_per_key.get(key, 0) >= (6 if key[0] in ("power_palm_wrap", "hook_4f_palm") else 4):
                continue
            min_arm_req = 0.024 if cand.uses_palm else 0.014
            ik_ok = bool(ok_ik_np[i]) and (min_cam_np[i] >= 0.020) and (min_arm_np[i] >= min_arm_req)
            if not ik_ok:
                evaluated_by_pair[key].append(
                    {
                        "plan": None,
                        "score": -9.0 - float(pe_g_np[i]),
                        "ik_ok": False,
                        "pe_g": float(pe_g_np[i]),
                        "re_g": float(re_g_np[i]),
                        "min_cam": float(min_cam_np[i]),
                        "min_arm": float(min_arm_np[i]),
                    }
                )
                continue
            ik_passed_items.append((i, key, cand))
            ik_pass_per_key[key] = ik_pass_per_key.get(key, 0) + 1

        preshape_items = [
            {
                "palm_pos": cand.palm_pos,
                "palm_rot": cand.palm_rot,
                "q_hand_contact": cand.q_hand_contact,
                "active_anchor_mask": cand.active_anchor_mask,
                "active_digit_mask": cand.active_digit_mask,
                "unused_target_q": cand.unused_target_q,
                "local_width": cand.local_width,
                "standoff_vec": st_vecs[i],
            }
            for i, _, cand in ik_passed_items
        ]
        q_h_pres = (
            synth.motion_planner.compute_procedural_preshape_batch(preshape_items, scene_sdf)
            if preshape_items
            else []
        )

        col_survivors: List[Tuple[int, Tuple[str, str], Any, np.ndarray]] = []
        surv_per_key: Dict[Tuple[str, str], int] = {}
        for (i, key, cand), q_h_pre in zip(ik_passed_items, q_h_pres):
            if surv_per_key.get(key, 0) >= (4 if key[0] in ("power_palm_wrap", "hook_4f_palm") else 2):
                continue
            synth._set_scratch_pose(q_g_np[i], q_h_pre, full_forward=True)
            t_col_g, s_col_g = synth._has_env_or_self_collision(obj_model.body_id)
            hc_g = synth._hand_clutter_clearance(scene_sdf) if has_clutter else 1.0
            if t_col_g:
                if cand.uses_palm and obj_height < 0.038:
                    t_block_g = _severe_palm_or_table_col()
                else:
                    t_block_g = bool(cand.uses_palm or obj_height >= 0.022)
            else:
                t_block_g = False

            synth._set_scratch_pose(q_p_np[i], q_h_pre, full_forward=True)
            t_col_p, s_col_p = synth._has_env_or_self_collision(obj_model.body_id)
            hc_p = synth._hand_clutter_clearance(scene_sdf) if has_clutter else 1.0

            if s_col_g or t_col_p or s_col_p or t_block_g or hc_g < 0.004 or hc_p < 0.004:
                evaluated_by_pair[key].append(
                    {
                        "plan": None,
                        "score": -5.0,
                        "ik_ok": False,
                        "pe_g": float(pe_g_np[i]),
                        "re_g": float(re_g_np[i]),
                        "min_cam": float(min_cam_np[i]),
                        "min_arm": float(min_arm_np[i]),
                    }
                )
                continue
            col_survivors.append((i, key, cand, q_h_pre))
            surv_per_key[key] = surv_per_key.get(key, 0) + 1

        # Pass B: stateless HiGHS LP wrench evaluations in parallel threads
        if col_survivors:
            def _eval_lp(item: Tuple[int, Tuple[str, str], Any, np.ndarray]):
                c_item = item[2]
                return synth.wrench_analyzer.evaluate_grasp(
                    contact_pts=c_item.act_pts,
                    contact_normals_in=c_item.act_n_in,
                    contact_mus=c_item.act_mus,
                    mass=obj_model.mass,
                    com_world=obj_model.com_world,
                    char_radius=obj_model.char_radius,
                    compute_q1=True,
                )

            if use_threads <= 1:
                wqs = [_eval_lp(item) for item in col_survivors]
            else:
                with ThreadPoolExecutor(max_workers=use_threads) as tpool:
                    wqs = list(tpool.map(_eval_lp, col_survivors))

            for (i, key, cand, q_h_pre), wq in zip(col_survivors, wqs):
                q_h_grasp, force_scale = synth.motion_planner.compute_jacobian_force_squeeze(
                    synth._scratch,
                    cand.q_hand_contact,
                    cand.act_zone_indices,
                    cand.act_n_in,
                    wq.per_contact_normal_N,
                    cand.active_digit_mask,
                    cand.uses_palm,
                    mean_mu_obj,
                    obj_model.mass,
                    override_scale=None,
                    palm_pos=cand.palm_pos,
                    palm_rot=cand.palm_rot,
                    act_anchor_indices=cand.act_anchor_indices,
                    act_anchor_sdfs=cand.act_anchor_sdfs,
                )
                c_mean = np.mean(cand.act_pts, axis=0)
                nearest_sp = min(obj_model.sub_parts, key=lambda sp: float(np.linalg.norm(sp.center_world - c_mean)))
                com_dist_norm = float(np.linalg.norm(c_mean - obj_model.com_world)) / max(obj_model.char_radius, 0.025)
                is_c_round = bool(
                    nearest_sp.geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE)
                    or (
                        float(np.max(nearest_sp.extents)) / max(float(np.min(nearest_sp.extents)), 1e-4) < 1.25
                        and cand.local_width <= 0.045
                    )
                )
                n_act_d = max(1, int(np.sum(cand.active_digit_mask)))
                req_zones = max(2.0, float(n_act_d) * (1.5 if cand.uses_palm else 1.0))
                cov_zones = int(len(cand.act_zone_indices))
                zone_frac = min(1.0, cov_zones / req_zones)
                has_thumb = bool(cand.active_digit_mask[0])
                cov_score = float(
                    np.clip(
                        0.60 * zone_frac + 0.25 * (1.0 if (has_thumb or cand.uses_palm) else 0.5) + (0.15 if cand.uses_palm else 0.10),
                        0.0,
                        1.0,
                    )
                )
                torque_ok = bool(wq.gravity_feasible and (wq.min_total_normal_force_N <= 22.0 * max(1, len(cand.act_pts))))
                kin_comfort = float(np.clip(1.0 - (float(pe_g_np[i]) / 0.025) - 0.5 * (float(re_g_np[i]) / 0.32), 0.0, 1.0))
                clear_score = float(np.clip(min(float(min_cam_np[i]) / 0.04, float(min_arm_np[i]) / 0.03), 0.2, 1.0))
                com_bal = float(np.clip(1.0 - wq.com_torque_ratio, 0.0, 1.0))
                prior_b = 0.04 if nearest_sp.is_slender_handle else 0.0
                score = synth._score_grasp_candidate(
                    wq=wq,
                    cov_score=cov_score,
                    torque_ok=torque_ok,
                    com_bal=com_bal,
                    clear_score=clear_score,
                    kin_comfort=kin_comfort,
                    prior_bonus=prior_b,
                    engagement_level=cand.engagement_level,
                    local_width=cand.local_width,
                    obj_model=obj_model,
                    mean_mu_obj=mean_mu_obj,
                    style_norm="auto",
                    com_dist_norm=com_dist_norm,
                    local_len=float(nearest_sp.grasp_length),
                    is_compact_round=is_c_round,
                    has_thumb=has_thumb,
                )
                j4_slew = abs(float(q_p_np[i, 4] - FRANKA_HOME[4]))
                if j4_slew > 2.6:
                    score -= 0.22 * (j4_slew - 2.6)
                act_digits = tuple(DIGIT_NAMES[d] for d in range(5) if cand.active_digit_mask[d])
                plan = GraspPlan(
                    success=True,
                    topology=str(cand.mode_id),
                    part_name=str(nearest_sp.geom_name),
                    q_arm_pre=q_p_np[i].copy(),
                    q_arm_grasp=q_g_np[i].copy(),
                    q_arm_lift=q_l_np[i].copy(),
                    q_hand_pre=q_h_pre,
                    q_hand_grasp=q_h_grasp,
                    grip_force_scale=float(force_scale),
                    palm_pos=cand.palm_pos.copy(),
                    palm_rot=cand.palm_rot.copy(),
                    wrench_quality=wq,
                    coverage_zones=cov_zones,
                    coverage_score=cov_score,
                    torque_feasible=torque_ok,
                    total_score=float(score),
                    sim_verified=False,
                    candidates_evaluated=len(flat_cands),
                    planning_ms=0.0,
                    target_grasp_point=c_mean.copy(),
                    grasp_seed=0,
                    finger_subset=str(cand.mode_id),
                    active_digits=act_digits,
                    engagement_level=str(cand.engagement_level),
                    unused_posture=str(cand.unused_style),
                    arm_transit_waypoints=None,
                    min_wrist_cam_clearance_m=float(min_cam_np[i]),
                )
                entry = {
                    "plan": plan,
                    "score": float(score),
                    "ik_ok": True,
                    "pe_g": float(pe_g_np[i]),
                    "re_g": float(re_g_np[i]),
                    "min_cam": float(min_cam_np[i]),
                    "min_arm": float(min_arm_np[i]),
                }
                evaluated_by_pair[key].append(entry)
                if key[1] == "relaxed_extended":
                    relaxed_auto_pool.append(entry)

    # Select best per (mode_id, unused_posture) + compute per-pair selection diagnostics
    per_cand_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    items_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    valid_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    pooled_verify: List[Dict[str, Any]] = []
    verified_keys: set = set()
    for key in pick_pairs:
        items = sorted(
            evaluated_by_pair[key],
            key=lambda e: (
                1 if e["plan"] is not None else 0,
                1 if (e["plan"] is not None and e["plan"].wrench_quality.gravity_feasible) else 0,
                1 if (e["plan"] is not None and e["plan"].wrench_quality.force_closure) else 0,
                e["score"],
            ),
            reverse=True,
        )
        items_by_key[key] = items
        valid_items = [e for e in items if e["plan"] is not None]
        valid_by_key[key] = valid_items
        if live_data is not None and valid_items:
            if key[0] in ("power_palm_wrap", "hook_4f_palm"):
                pooled_verify.extend(valid_items[:4])
                verified_keys.add(key)
            elif len(valid_items) > 1 and (valid_items[0]["min_arm"] < 0.025 or valid_items[0]["min_cam"] < 0.028):
                pooled_verify.extend(valid_items[:2])
                verified_keys.add(key)

    if live_data is not None and pooled_verify:
        obj_init_pos = live_data.xpos[obj_model.body_id].copy()
        _verify_pick_entries_warp(
            pooled_verify,
            synth,
            live_data,
            scene.target_body_name,
            scene_sdf,
            obj_init_pos,
        )
        for key in verified_keys:
            valid_by_key[key] = sorted(valid_by_key[key], key=_verified_pick_sort_key, reverse=True)

    for key in pick_pairs:
        items = items_by_key[key]
        valid_items = valid_by_key[key]
        best_e = valid_items[0] if valid_items else None
        if (
            best_e is not None
            and best_e.get("v_checked", False)
            and (not best_e["plan"].sim_verified)
            and float(best_e.get("v_arm", 1.0)) < 0.008
        ):
            best_e = None
        if best_e is not None:
            best_p = best_e["plan"]
            best_p.planning_ms = per_cand_elapsed_ms
            pick_plans[key] = best_p
            top5 = [_cand_summary_dict(e["plan"]) for e in valid_items[:5]]
            pick_meta[key] = {
                "plan_success": True,
                "ik_pos_err_m": best_e["pe_g"],
                "ik_rot_err_rad": best_e["re_g"],
                "candidates_screened": len(items),
                "ik_passed": len(valid_items),
                "chosen_plan": _cand_summary_dict(best_p),
                "top_candidates": top5,
                "optimizer_diag": opt_diag,
            }
        else:
            pick_plans[key] = None
            worst_pe = float(items[0]["pe_g"]) if items else 0.99
            worst_re = float(items[0]["re_g"]) if items else 3.14
            pick_meta[key] = {
                "plan_success": False,
                "ik_pos_err_m": worst_pe,
                "ik_rot_err_rad": worst_re,
                "candidates_screened": len(items),
                "ik_passed": 0,
                "chosen_plan": None,
                "top_candidates": [],
                "optimizer_diag": opt_diag,
            }

    return pick_plans, pick_meta, relaxed_auto_pool, opt_diag, len(flat_cands)


def _select_auto_pick_from_pool(
    relaxed_auto_pool: List[Dict[str, Any]],
    synth: PhysicsGraspSynthesizer,
    live_data: mujoco.MjData,
    body_name: str,
    n_screened: int,
    opt_diag: Dict[str, Any],
    scene_sdf: Optional[GPUSceneSDF] = None,
) -> Tuple[Optional[GraspPlan], Dict[str, Any]]:
    """Selects highest-ranked gravity-feasible relaxed_extended plan or falls back to `synth.plan_pick`."""
    if relaxed_auto_pool:
        relaxed_auto_pool.sort(
            key=lambda e: (
                1 if e["plan"].wrench_quality.gravity_feasible else 0,
                e["score"],
            ),
            reverse=True,
        )
    if relaxed_auto_pool and relaxed_auto_pool[0]["plan"].wrench_quality.gravity_feasible:
        if scene_sdf is not None:
            chosen_v: List[Dict[str, Any]] = []
            seen_modes: set = set()
            for e in relaxed_auto_pool:
                if not e["plan"].wrench_quality.gravity_feasible:
                    continue
                m_id = str(e["plan"].finger_subset)
                if m_id not in seen_modes:
                    seen_modes.add(m_id)
                    chosen_v.append(e)
                    if len(chosen_v) >= 10:
                        break
            if len(chosen_v) < 10:
                for e in relaxed_auto_pool:
                    m_id = str(e["plan"].finger_subset)
                    if m_id not in seen_modes:
                        seen_modes.add(m_id)
                        chosen_v.append(e)
                        if len(chosen_v) >= 10:
                            break
            if len(chosen_v) < 10:
                chosen_ids = {id(x) for x in chosen_v}
                for e in relaxed_auto_pool:
                    if id(e) not in chosen_ids and e["plan"].wrench_quality.gravity_feasible:
                        chosen_v.append(e)
                        chosen_ids.add(id(e))
                        if len(chosen_v) >= 10:
                            break
            to_verify_auto = [e for e in chosen_v if not e.get("v_checked", False)]
            if to_verify_auto:
                obj_init_pos = live_data.xpos[int(synth.model.body(body_name).id)].copy()
                _verify_pick_entries_warp(
                    to_verify_auto,
                    synth,
                    live_data,
                    body_name,
                    scene_sdf,
                    obj_init_pos,
                )
            relaxed_auto_pool.sort(key=_verified_pick_sort_key, reverse=True)
            if not relaxed_auto_pool[0]["plan"].sim_verified:
                fb_auto = synth.plan_pick(
                    live_data, body_name, verify_in_sim=True, top_k_verify=6, grasp_seed=0, grip_style="auto"
                )
                if fb_auto.success and fb_auto.sim_verified:
                    return fb_auto, {
                        "plan_success": True,
                        "ik_pos_err_m": 0.0,
                        "ik_rot_err_rad": 0.0,
                        "candidates_screened": int(fb_auto.candidates_evaluated),
                        "ik_passed": 1,
                        "chosen_plan": _cand_summary_dict(fb_auto),
                        "top_candidates": [_cand_summary_dict(fb_auto)],
                        "optimizer_diag": opt_diag,
                    }
        auto_p = relaxed_auto_pool[0]["plan"]
        return auto_p, {
            "plan_success": True,
            "ik_pos_err_m": relaxed_auto_pool[0]["pe_g"],
            "ik_rot_err_rad": relaxed_auto_pool[0]["re_g"],
            "candidates_screened": n_screened,
            "ik_passed": len(relaxed_auto_pool),
            "chosen_plan": _cand_summary_dict(auto_p),
            "top_candidates": [_cand_summary_dict(e["plan"]) for e in relaxed_auto_pool[:5]],
            "optimizer_diag": opt_diag,
        }
    fb_auto = synth.plan_pick(live_data, body_name, verify_in_sim=False, grasp_seed=0, grip_style="auto")
    if fb_auto.success:
        return fb_auto, {
            "plan_success": True,
            "ik_pos_err_m": 0.0,
            "ik_rot_err_rad": 0.0,
            "candidates_screened": int(fb_auto.candidates_evaluated),
            "ik_passed": 1,
            "chosen_plan": _cand_summary_dict(fb_auto),
            "top_candidates": [_cand_summary_dict(fb_auto)],
            "optimizer_diag": opt_diag,
        }
    return None, {
        "plan_success": False,
        "ik_pos_err_m": 0.99,
        "ik_rot_err_rad": 3.14,
        "candidates_screened": int(fb_auto.candidates_evaluated),
        "ik_passed": 0,
        "chosen_plan": None,
        "top_candidates": [],
        "optimizer_diag": opt_diag,
    }


def plan_config_all_interactions(
    scene: CanonicalScene,
    synth: PhysicsGraspSynthesizer,
    batched_ik: GPUBatchedArmIK,
    snap_data: mujoco.MjData,
    phys_snap: Dict[str, Any],
    pose_label: str,
    inner_threads: Optional[int] = None,
) -> ConfigPlanBundle:
    """
    Plans all 30 Pick interactions in ONE batched GPU optimization + batched CUDA IK call,
    plus `auto` best Pick and the 12 Push plans for one physical scene config.
    """
    t0 = time.perf_counter()
    bundle = ConfigPlanBundle()
    synth._copy_sim_to_scratch(snap_data)
    obj_model = ObjectPhysicsModel.from_mujoco(scene.model, synth._scratch, scene.target_body_name, table_z=TABLE_Z)
    scene_sdf = GPUSceneSDF.from_mujoco(
        scene.model, synth._scratch, obj_model, synth.robot_body_ids, table_z=TABLE_Z, device=synth.gpu_device
    )
    obstacles = synth._get_other_object_obstructions(synth._scratch, obj_model.body_id)
    bundle.is_upright_tippable = _is_upright_tippable(obj_model, pose_label, table_z=TABLE_Z)

    # 1. Sample & plan all 30 (exact_mode_id, unused_posture) Pick slices in one batched pipeline
    pick_pairs = [(m, u) for m in GRASP_MODE_SPECS.keys() for u in ("relaxed_extended", "splayed_high", "tucked_curled")]
    pick_plans, pick_meta, relaxed_auto_pool, opt_diag, n_screened = _plan_pick_pairs_batched(
        scene=scene,
        synth=synth,
        batched_ik=batched_ik,
        obj_model=obj_model,
        scene_sdf=scene_sdf,
        obstacles=obstacles,
        pick_pairs=pick_pairs,
        inner_threads=inner_threads,
        live_data=snap_data,
    )
    bundle.opt_diag = opt_diag
    bundle.pick_plans = pick_plans
    bundle.pick_meta = pick_meta

    # Select auto best Pick (fallback to full synth.plan_pick if relaxed_extended lacked gravity-feasible plan)
    auto_plan, auto_meta = _select_auto_pick_from_pool(
        relaxed_auto_pool,
        synth,
        snap_data,
        scene.target_body_name,
        n_screened,
        opt_diag,
        scene_sdf=scene_sdf,
    )
    bundle.auto_pick_plan = auto_plan
    bundle.auto_pick_meta = auto_meta

    # 2. Plan all 12 Push interactions (4 angles x 3 recipes)
    synth._copy_sim_to_scratch(snap_data)
    push_keys_seen = set()
    for inter in INTERACTIONS:
        if inter.family != "push":
            continue
        pk = (float(inter.push_angle_deg), str(inter.push_posture), float(inter.push_distance_m))
        if pk in push_keys_seen:
            continue
        push_keys_seen.add(pk)
        rad = math.radians(inter.push_angle_deg)
        d_xy = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
        p_plan = synth.plan_push(
            snap_data,
            scene.target_body_name,
            d_xy,
            push_distance=float(inter.push_distance_m),
            posture_override=None if inter.push_posture == "auto" else inter.push_posture,
            obj_model=obj_model,
            scene_sdf=scene_sdf,
        )
        bundle.push_plans[pk] = p_plan
        bundle.push_meta[pk] = {
            "plan_success": bool(p_plan.success),
            "posture_type": str(p_plan.posture_type),
            "push_quality": {
                "feasible": bool(p_plan.push_quality.feasible),
                "com_colinearity": round(float(p_plan.push_quality.com_colinearity), 3),
                "cone_margin": round(float(p_plan.push_quality.friction_cone_margin), 3),
                "anti_tip_margin": round(float(p_plan.push_quality.anti_tip_margin), 3),
                "score": round(float(p_plan.push_quality.score), 3),
            },
        }

    bundle.planning_ms_total = (time.perf_counter() - t0) * 1000.0
    return bundle


def _make_traj_row(
    arm_ids: np.ndarray,
    hnd_ids: np.ndarray,
    nu: int,
    phases: Sequence[Tuple[str, Sequence[Tuple[np.ndarray, np.ndarray]]]],
) -> Tuple[np.ndarray, List[Tuple[str, int, int]]]:
    """
    Flattens `(phase_name, [(arm_0, arm_1, hnd_0, hnd_1, n_ticks)])` into `(T, nu)` float32 ctrl array
    plus phase slices `[(phase_name, start_tick, end_tick)]`.
    """
    rows: List[np.ndarray] = []
    phase_spans: List[Tuple[str, int, int]] = []
    cur_t = 0
    for ph_name, seg in phases:
        a0, a1, h0, h1, n_t = seg
        st = cur_t
        for ti in range(n_t):
            alpha = float(ti + 1) / float(n_t)
            r = np.zeros(nu, dtype=np.float32)
            r[arm_ids] = ((1.0 - alpha) * a0 + alpha * a1).astype(np.float32)
            r[hnd_ids] = ((1.0 - alpha) * h0 + alpha * h1).astype(np.float32)
            rows.append(r)
            cur_t += 1
        phase_spans.append((ph_name, st, cur_t - 1))
    return np.stack(rows, axis=0), phase_spans


_STRESS_PHASE_TO_PID: Dict[str, int] = {
    "approach": 0,
    "descend": 1,
    "contact_probe": 2,
    "preshape_pause": 2,
    "close": 3,
    "close_hold": 3,
    "lift": 4,
    "hold": 5,
    "transit_above": 6,
    "lower_place": 7,
    "place_pause": 7,
    "release": 8,
    "retreat": 8,
    "settle": 8,
    "push_approach": 0,
    "push_contact": 9,
    "push_stroke": 9,
    "push_retract": 9,
}
_STRESS_BOOKMARK_PHASE_TO_SLOT: Dict[int, int] = {1: 0, 2: 1, 4: 2, 6: 3}


def _build_neural_phase_schedule(
    phase_spans_list: Sequence[List[Tuple[str, int, int]]],
    T_max: int,
    W: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[int]]]:
    """Precomputes per-tick `(T_max, W)` canonical phase IDs, phase progress, and bookmark triggers."""
    pid_grid = np.zeros((T_max, W), dtype=np.int64)
    prog_grid = np.ones((T_max, W), dtype=np.float32)
    bm_mask_grid = np.zeros((T_max, 4, W), dtype=bool)
    if T_max <= 0 or not phase_spans_list:
        return pid_grid, prog_grid, bm_mask_grid, [[] for _ in range(max(0, T_max))]

    n_src = len(phase_spans_list)
    for w_i in range(W):
        spans = phase_spans_list[min(w_i, n_src - 1)]
        merged: List[Tuple[int, int, int]] = []
        for ph_n, s_t, e_t in spans:
            pid = _STRESS_PHASE_TO_PID.get(str(ph_n).strip().lower(), 0)
            lo = max(0, int(s_t))
            hi = min(T_max - 1, int(e_t))
            if hi < lo:
                continue
            if merged and merged[-1][0] == pid and lo <= merged[-1][2] + 1:
                merged[-1] = (pid, merged[-1][1], max(merged[-1][2], hi))
            else:
                merged.append((pid, lo, hi))
        last_pid = merged[-1][0] if merged else 0
        last_tick = -1
        for pid, lo, hi in merged:
            span_len = float(max(1, hi - lo + 1))
            for t_idx in range(lo, hi + 1):
                pid_grid[t_idx, w_i] = pid
                prog_grid[t_idx, w_i] = float(t_idx - lo + 1) / span_len
            last_tick = max(last_tick, hi)
            slot = _STRESS_BOOKMARK_PHASE_TO_SLOT.get(pid)
            if slot is not None:
                bm_mask_grid[hi, slot, w_i] = True
        if 0 <= last_tick < T_max - 1:
            pid_grid[last_tick + 1 :, w_i] = last_pid
            prog_grid[last_tick + 1 :, w_i] = 1.0

    bm_active_slots: List[List[int]] = [
        [s for s in range(4) if bool(np.any(bm_mask_grid[t_idx, s]))]
        for t_idx in range(T_max)
    ]
    return pid_grid, prog_grid, bm_mask_grid, bm_active_slots


def _slice_and_pad_brain_ctx(
    ctx: Dict[str, Any],
    indices: Sequence[int],
    target_W: int,
    device: torch.device | str,
) -> Dict[str, Any]:
    """Slices carried brain tensors at `indices`, pads to `target_W`, and moves onto `device`."""
    from evolution.tactile_engine import TactileEngineState

    if not indices:
        raise ValueError("Cannot slice carried brain context with empty indices")
    idx_pad = [int(indices[i]) if i < len(indices) else int(indices[-1]) for i in range(int(target_W))]
    idx_t = torch.tensor(idx_pad, dtype=torch.long)
    st = ctx["brain_state"]
    dev = torch.device(device)
    return {
        "brain_state": TactileEngineState(
            h_mingru=st.h_mingru[idx_t.to(st.h_mingru.device)].detach().clone().to(dev),
            k_ring=st.k_ring[idx_t.to(st.k_ring.device)].detach().clone().to(dev),
            v_ring=st.v_ring[idx_t.to(st.v_ring.device)].detach().clone().to(dev),
            ring_valid=st.ring_valid[idx_t.to(st.ring_valid.device)].detach().clone().to(dev),
            k_bm=st.k_bm[idx_t.to(st.k_bm.device)].detach().clone().to(dev),
            v_bm=st.v_bm[idx_t.to(st.v_bm.device)].detach().clone().to(dev),
            bm_valid=st.bm_valid[idx_t.to(st.bm_valid.device)].detach().clone().to(dev),
            step_idx=st.step_idx.detach().clone().to(dev),
        ),
        "prev_touch_log": ctx["prev_touch_log"][idx_t.to(ctx["prev_touch_log"].device)].detach().clone().to(dev),
        "prev_nudge_25": ctx["prev_nudge_25"][idx_t.to(ctx["prev_nudge_25"].device)].detach().clone().to(dev),
        "tick_offset": int(ctx.get("tick_offset", 0)),
    }


def _pack_brain_ctx_cpu(
    brain_state: Any,
    prev_touch_log: torch.Tensor,
    prev_nudge_25: torch.Tensor,
    tick_offset: int,
    k_act: int,
) -> Dict[str, Any]:
    """Detaches the first `k_act` worlds of recurrent state onto CPU for inter-stage carryover."""
    from evolution.tactile_engine import TactileEngineState

    return {
        "brain_state": TactileEngineState(
            h_mingru=brain_state.h_mingru[:k_act].detach().clone().cpu(),
            k_ring=brain_state.k_ring[:k_act].detach().clone().cpu(),
            v_ring=brain_state.v_ring[:k_act].detach().clone().cpu(),
            ring_valid=brain_state.ring_valid[:k_act].detach().clone().cpu(),
            k_bm=brain_state.k_bm[:k_act].detach().clone().cpu(),
            v_bm=brain_state.v_bm[:k_act].detach().clone().cpu(),
            bm_valid=brain_state.bm_valid[:k_act].detach().clone().cpu(),
            step_idx=brain_state.step_idx.detach().clone().cpu(),
        ),
        "prev_touch_log": prev_touch_log[:k_act].detach().clone().cpu(),
        "prev_nudge_25": prev_nudge_25[:k_act].detach().clone().cpu(),
        "tick_offset": int(tick_offset),
    }


def build_pick_ctrl(
    scene: CanonicalScene,
    plan: Optional[GraspPlan],
    with_contact_probe: bool = False,
) -> Tuple[np.ndarray, List[Tuple[str, int, int]]]:
    h_zero = np.zeros(18, dtype=np.float64)
    if plan is None or not plan.success:
        q_arm = np.broadcast_to(FRANKA_HOME, (60, 7)).copy()
        ctrl = np.zeros((60, scene.model.nu), dtype=np.float32)
        ctrl[:, scene.arm_act_ids] = q_arm.astype(np.float32)
        return ctrl, [
            ("approach", 0, 11),
            ("descend", 12, 21),
            ("preshape_pause", 22, 23),
            ("close", 24, 35),
            ("close_hold", 36, 39),
            ("lift", 40, 53),
            ("hold", 54, 59),
        ]
    dq_h = float(np.linalg.norm(plan.q_arm_pre - FRANKA_HOME))
    n_half = int(np.clip(round(6 + 2.0 * max(0.0, dq_h - 1.8)), 6, 12))
    n_set = 3 if dq_h > 2.2 else 1
    q_arch = np.clip(
        0.5 * (FRANKA_HOME + plan.q_arm_pre) + np.array([0.0, -0.16, 0.0, 0.12, 0.0, 0.0, 0.0], dtype=np.float64),
        FRANKA_ACT_LOWER,
        FRANKA_ACT_UPPER,
    )
    segs: List[Tuple[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]] = [
        ("approach", (FRANKA_HOME, q_arch, h_zero, 0.5 * plan.q_hand_pre, n_half)),
        ("approach", (q_arch, plan.q_arm_pre, 0.5 * plan.q_hand_pre, plan.q_hand_pre, n_half)),
        ("approach", (plan.q_arm_pre, plan.q_arm_pre, plan.q_hand_pre, plan.q_hand_pre, n_set)),
        ("descend", (plan.q_arm_pre, plan.q_arm_grasp, plan.q_hand_pre, plan.q_hand_pre, 10)),
    ]
    if with_contact_probe:
        q_hand_probe = 0.55 * plan.q_hand_pre + 0.45 * plan.q_hand_grasp
        segs.extend([
            ("contact_probe", (plan.q_arm_grasp, plan.q_arm_grasp, plan.q_hand_pre, q_hand_probe, 8)),
            ("close", (plan.q_arm_grasp, plan.q_arm_grasp, q_hand_probe, plan.q_hand_grasp, 12)),
        ])
    else:
        segs.extend([
            ("preshape_pause", (plan.q_arm_grasp, plan.q_arm_grasp, plan.q_hand_pre, plan.q_hand_pre, 2)),
            ("close", (plan.q_arm_grasp, plan.q_arm_grasp, plan.q_hand_pre, plan.q_hand_grasp, 12)),
        ])
    segs.extend([
        ("close_hold", (plan.q_arm_grasp, plan.q_arm_grasp, plan.q_hand_grasp, plan.q_hand_grasp, 4)),
        ("lift", (plan.q_arm_grasp, plan.q_arm_lift, plan.q_hand_grasp, plan.q_hand_grasp, 14)),
        ("hold", (plan.q_arm_lift, plan.q_arm_lift, plan.q_hand_grasp, plan.q_hand_grasp, 6)),
    ])
    return _make_traj_row(scene.arm_act_ids, scene.hand_act_ids, scene.model.nu, segs)


def build_place_stage_b_ctrl(scene: CanonicalScene, start_arm: np.ndarray, pplan: PlacePlan) -> Tuple[np.ndarray, List[Tuple[str, int, int]]]:
    if pplan is None or not pplan.success:
        q_h = pplan.q_hand_hold if pplan is not None else np.zeros(18, dtype=np.float64)
        segs_fail = [
            ("transit_above", (start_arm, start_arm, q_h, q_h, 18)),
            ("lower_place", (start_arm, start_arm, q_h, q_h, 16)),
            ("place_pause", (start_arm, start_arm, q_h, q_h, 6)),
            ("release", (start_arm, start_arm, q_h, q_h, 14)),
            ("retreat", (start_arm, start_arm, q_h, q_h, 12)),
            ("settle", (start_arm, start_arm, q_h, q_h, 16)),
        ]
        return _make_traj_row(scene.arm_act_ids, scene.hand_act_ids, scene.model.nu, segs_fail)
    dq_tr = float(np.linalg.norm(pplan.q_arm_above - start_arm))
    arch_s = float(np.clip((dq_tr - 0.35) / 0.65, 0.0, 1.0))
    q_arch_p = np.clip(
        0.5 * (start_arm + pplan.q_arm_above) + arch_s * np.array([0.0, -0.14, 0.0, 0.10, 0.0, 0.0, 0.0], dtype=np.float64),
        FRANKA_ACT_LOWER,
        FRANKA_ACT_UPPER,
    )
    q_hand_mid = 0.55 * pplan.q_hand_hold + 0.45 * pplan.q_hand_release
    q_arm_lift_rel = 0.72 * pplan.q_arm_place + 0.28 * pplan.q_arm_retreat
    segs = [
        ("transit_above", (start_arm, q_arch_p, pplan.q_hand_hold, pplan.q_hand_hold, 9)),
        ("transit_above", (q_arch_p, pplan.q_arm_above, pplan.q_hand_hold, pplan.q_hand_hold, 9)),
        ("lower_place", (pplan.q_arm_above, pplan.q_arm_place, pplan.q_hand_hold, pplan.q_hand_hold, 16)),
        ("place_pause", (pplan.q_arm_place, pplan.q_arm_place, pplan.q_hand_hold, pplan.q_hand_hold, 6)),
        ("release", (pplan.q_arm_place, pplan.q_arm_place, pplan.q_hand_hold, q_hand_mid, 6)),
        ("release", (pplan.q_arm_place, q_arm_lift_rel, q_hand_mid, pplan.q_hand_release, 8)),
        ("retreat", (q_arm_lift_rel, pplan.q_arm_retreat, pplan.q_hand_release, pplan.q_hand_release, 12)),
        ("settle", (pplan.q_arm_retreat, pplan.q_arm_retreat, pplan.q_hand_release, pplan.q_hand_release, 16)),
    ]
    return _make_traj_row(scene.arm_act_ids, scene.hand_act_ids, scene.model.nu, segs)


def build_push_ctrl(scene: CanonicalScene, push_plan: Optional[PushPlan]) -> Tuple[np.ndarray, List[Tuple[str, int, int]]]:
    h_zero = np.zeros(18, dtype=np.float64)
    if push_plan is None or not push_plan.success:
        ctrl = np.zeros((39, scene.model.nu), dtype=np.float32)
        ctrl[:, scene.arm_act_ids] = FRANKA_HOME.astype(np.float32)
        return ctrl, [
            ("push_approach", 0, 8),
            ("push_contact", 9, 15),
            ("push_stroke", 16, 29),
            ("push_retract", 30, 38),
        ]
    if not getattr(push_plan, "anti_tip_slow", False):
        segs = [
            ("push_approach", (FRANKA_HOME, push_plan.q_arm_pre, h_zero, push_plan.q_hand_push, 9)),
            ("push_contact", (push_plan.q_arm_pre, push_plan.q_arm_contact, push_plan.q_hand_push, push_plan.q_hand_push, 7)),
            ("push_stroke", (push_plan.q_arm_contact, push_plan.q_arm_push_end, push_plan.q_hand_push, push_plan.q_hand_push, 14)),
            ("push_retract", (push_plan.q_arm_push_end, push_plan.q_arm_pre, push_plan.q_hand_push, push_plan.q_hand_push, 9)),
        ]
        return _make_traj_row(scene.arm_act_ids, scene.hand_act_ids, scene.model.nu, segs)
    q_lb = getattr(push_plan, "q_arm_low_back", None)
    q_mid = (
        push_plan.q_arm_push_mid
        if push_plan.q_arm_push_mid is not None
        else 0.5 * (push_plan.q_arm_contact + push_plan.q_arm_push_end)
    )
    q_rb = getattr(push_plan, "q_arm_retreat_back", None)
    if q_rb is None:
        q_rb = q_mid
    q_ru = push_plan.q_arm_retract if push_plan.q_arm_retract is not None else push_plan.q_arm_pre
    segs_slow: List[Tuple[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]] = [
        ("push_approach", (FRANKA_HOME, push_plan.q_arm_pre, h_zero, push_plan.q_hand_push, 10)),
    ]
    if q_lb is not None:
        segs_slow.append(("push_contact", (push_plan.q_arm_pre, q_lb, push_plan.q_hand_push, push_plan.q_hand_push, 10)))
        segs_slow.append(("push_contact", (q_lb, push_plan.q_arm_contact, push_plan.q_hand_push, push_plan.q_hand_push, 10)))
    else:
        segs_slow.append(("push_contact", (push_plan.q_arm_pre, push_plan.q_arm_contact, push_plan.q_hand_push, push_plan.q_hand_push, 12)))
    segs_slow.extend([
        ("push_stroke", (push_plan.q_arm_contact, q_mid, push_plan.q_hand_push, push_plan.q_hand_push, 20)),
        ("push_stroke", (q_mid, push_plan.q_arm_push_end, push_plan.q_hand_push, push_plan.q_hand_push, 20)),
        ("push_stroke", (push_plan.q_arm_push_end, push_plan.q_arm_push_end, push_plan.q_hand_push, push_plan.q_hand_push, 4)),
        ("push_retract", (push_plan.q_arm_push_end, q_rb, push_plan.q_hand_push, push_plan.q_hand_push, 7)),
        ("push_retract", (q_rb, q_ru, push_plan.q_hand_push, push_plan.q_hand_push, 8)),
    ])
    return _make_traj_row(scene.arm_act_ids, scene.hand_act_ids, scene.model.nu, segs_slow)


def _build_local_object_sdf(
    scene: CanonicalScene,
    synth: PhysicsGraspSynthesizer,
    device: torch.device,
) -> Tuple[GPUSceneSDF, GPUSceneSDF, List[List[_GPUGeomPart]]]:
    """
    Extracts target object SDF parts in target-body local coordinates (invariant to world pose),
    static workspace `env_sdf`, and clutter sub-parts in each clutter body's local frame.
    """
    m = scene.model
    d0 = mujoco.MjData(m)
    setup_physical_scene(scene, d0, 1.0, 0.8, 0.0, 0.0, 0.0, (0.23, 0.0), clutter_count=3, clutter_seed=42, settle=False)
    om = ObjectPhysicsModel.from_mujoco(m, d0, scene.target_body_name, table_z=TABLE_Z)
    sdf_world = GPUSceneSDF.from_mujoco(m, d0, om, synth.robot_body_ids, table_z=TABLE_Z, device=device)

    p_b = torch.tensor(d0.xpos[scene.target_bid], dtype=torch.float32, device=device)
    R_b = torch.tensor(d0.xmat[scene.target_bid].reshape(3, 3), dtype=torch.float32, device=device)
    local_parts: List[_GPUGeomPart] = []
    for sp in sdf_world.obj_parts:
        c_loc = R_b.T @ (sp.center - p_b)
        r_loc = R_b.T @ sp.rot
        m_pts = (sp.mesh_pts - p_b.unsqueeze(0)) @ R_b if sp.mesh_pts is not None else None
        m_nrm = (sp.mesh_nrm @ R_b) if sp.mesh_nrm is not None else None
        local_parts.append(
            _GPUGeomPart(
                geom_type=sp.geom_type,
                center=c_loc,
                rot=r_loc,
                extents=sp.extents,
                mu=sp.mu,
                mesh_pts=m_pts,
                mesh_nrm=m_nrm,
            )
        )
    local_obj_sdf = GPUSceneSDF(
        obj_parts=local_parts, env_boxes=[], clutter_parts=[], table_z=TABLE_Z, device=device, dtype=torch.float32
    )
    static_env_sdf = GPUSceneSDF(
        obj_parts=[], env_boxes=sdf_world.env_boxes, clutter_parts=[], table_z=TABLE_Z, device=device, dtype=torch.float32
    )

    clutter_local_parts: List[List[_GPUGeomPart]] = []
    for ci, cname in enumerate(scene.clutter_names):
        cbid = int(scene.clutter_bids[ci])
        c_om = ObjectPhysicsModel.from_mujoco(m, d0, cname, table_z=TABLE_Z, num_surface_points=192)
        cp_b = torch.tensor(d0.xpos[cbid], dtype=torch.float32, device=device)
        cR_b = torch.tensor(d0.xmat[cbid].reshape(3, 3), dtype=torch.float32, device=device)
        c_sdf_w = GPUSceneSDF.from_mujoco(m, d0, c_om, synth.robot_body_ids, table_z=TABLE_Z, device=device)
        parts_c: List[_GPUGeomPart] = []
        for sp in c_sdf_w.obj_parts:
            parts_c.append(
                _GPUGeomPart(
                    geom_type=sp.geom_type,
                    center=cR_b.T @ (sp.center - cp_b),
                    rot=cR_b.T @ sp.rot,
                    extents=sp.extents,
                    mu=sp.mu,
                    mesh_pts=((sp.mesh_pts - cp_b.unsqueeze(0)) @ cR_b) if sp.mesh_pts is not None else None,
                    mesh_nrm=(sp.mesh_nrm @ cR_b) if sp.mesh_nrm is not None else None,
                )
            )
        clutter_local_parts.append(parts_c)
    return local_obj_sdf, static_env_sdf, clutter_local_parts


def _build_danger_geom_lut(model: mujoco.MjModel, device: torch.device) -> torch.Tensor:
    """Boolean `(ngeom, ngeom)` lookup matching `TactileSensorSuite` dangerous self-collision rules."""
    hand_bids = set()
    arm_bids = set()
    stand_bids = set()
    for bid in range(model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith("rh_"):
            hand_bids.add(bid)
        elif bname.startswith("link") or bname in ("attachment", "arm_mount", "wrist_camera_mount"):
            arm_bids.add(bid)
        elif bname in ("robot_stand", "head_camera_module", "head_pan_body", "head_tilt_body", "head_camera_mount", "camera_roll_fix"):
            stand_bids.add(bid)

    ngeom = model.ngeom
    lut = np.zeros((ngeom, ngeom), dtype=bool)
    for g1 in range(ngeom):
        b1 = int(model.geom_bodyid[g1])
        b1_h = b1 in hand_bids
        b1_a = b1 in arm_bids
        b1_s = b1 in stand_bids
        if not (b1_h or b1_a or b1_s):
            continue
        for g2 in range(g1 + 1, ngeom):
            b2 = int(model.geom_bodyid[g2])
            if b1 == b2 or int(model.body_parentid[b1]) == b2 or int(model.body_parentid[b2]) == b1:
                continue
            b2_h = b2 in hand_bids
            b2_a = b2 in arm_bids
            b2_s = b2 in stand_bids
            danger = (
                (b1_h and (b2_a or b2_s))
                or (b2_h and (b1_a or b1_s))
                or (b1_a and (b2_a or b2_s))
                or (b2_a and (b1_a or b1_s))
            )
            if danger:
                lut[g1, g2] = True
                lut[g2, g1] = True
    return torch.tensor(lut, dtype=torch.bool, device=device)


class WarpBatchExecutor:
    """
    GPU-batched `mujoco_warp` rollout engine supporting W independent worlds with
    distinct per-world mass/inertia/friction arrays and full per-tick SDF telemetry.
    """

    def __init__(
        self,
        scene: CanonicalScene,
        synth: PhysicsGraspSynthesizer,
        num_worlds: int = 8,
        eggroll_ckpt: Optional[str] = None,
    ):
        import warp as wp
        import mujoco_warp as mjw

        self.scene = scene
        self.synth = synth
        self.model = scene.model
        self.kin = synth.robot_kin
        self.device = synth.gpu_device
        self.W = max(2, int(num_worlds))
        self.wp = wp
        self.mjw = mjw
        self.eggroll_ckpt: Optional[str] = os.path.abspath(eggroll_ckpt) if eggroll_ckpt else None
        if self.eggroll_ckpt is not None and (not os.path.isfile(self.eggroll_ckpt)):
            raise FileNotFoundError(f"EGGROLL checkpoint not found: {self.eggroll_ckpt}")

        wp.config.quiet = True
        wp.config.verbose = False
        wp.init()

        orig_dt = float(self.model.opt.timestep)
        self.model.opt.timestep = SIM_TIMESTEP
        try:
            self.m_w = mjw.put_model(self.model)
            # Expand all 6 mj_setConst per-config arrays from (1, ...) to (W, ...) BEFORE make_data & graph capture
            for fname in ("body_mass", "body_inertia", "body_invweight0", "body_subtreemass", "geom_friction", "dof_invweight0"):
                orig = getattr(self.m_w, fname)
                t0 = wp.to_torch(orig)
                rep = [self.W] + [1] * (t0.ndim - 1)
                expanded = t0.repeat(*rep).contiguous()
                setattr(self, f"_hold_{fname}", expanded)
                setattr(self.m_w, fname, wp.from_torch(expanded, dtype=orig.dtype))

            self.naconmax = max(512, 96 * self.W)
            self.njmax = max(512, 256 * self.W)
            self.d_w = mjw.make_data(self.model, nworld=self.W, naconmax=self.naconmax, njmax=self.njmax)
        finally:
            self.model.opt.timestep = orig_dt

        mjw.forward(self.m_w, self.d_w)
        mjw.step(self.m_w, self.d_w)
        wp.synchronize()

        self.wp_stream = wp.get_stream()
        self.torch_stream = wp.stream_to_torch(self.wp_stream)
        self._step_graph = None
        try:
            with wp.ScopedCapture() as cap:
                for _ in range(SUBSTEPS_PER_TICK):
                    mjw.step(self.m_w, self.d_w)
            self._step_graph = cap.graph
        except Exception:
            self._step_graph = None

        # Precompute GPU buffers for fast telemetry
        self.local_obj_sdf, self.static_env_sdf, self.clutter_local_parts = _build_local_object_sdf(
            scene, synth, self.device
        )
        self.danger_lut = _build_danger_geom_lut(self.model, self.device)
        self.arm_col_mj_bids = torch.tensor(
            [self.kin._arm_chain_mj[int(i)] for i in self.kin.arm_col_bidx.tolist()],
            dtype=torch.long,
            device=self.device,
        )

        arm_s_adrs = []
        for sname, _, _, _ in TACTILE_ZONE_SPECS[20:27]:
            try:
                arm_s_adrs.append(int(self.model.sensor_adr[int(self.model.sensor(sname).id)]))
            except Exception:
                pass
        hand_s_adrs = []
        for sname, _, _, _ in TACTILE_ZONE_SPECS[0:20]:
            try:
                hand_s_adrs.append(int(self.model.sensor_adr[int(self.model.sensor(sname).id)]))
            except Exception:
                pass
        self.arm_sens_t = torch.tensor(arm_s_adrs, dtype=torch.long, device=self.device) if arm_s_adrs else None
        self.hand_sens_t = torch.tensor(hand_s_adrs, dtype=torch.long, device=self.device) if hand_s_adrs else None

        # Live Torch views into Warp model/data buffers
        self.mw_body_mass_t = wp.to_torch(self.m_w.body_mass)
        self.mw_body_inertia_t = wp.to_torch(self.m_w.body_inertia)
        self.mw_body_invw0_t = wp.to_torch(self.m_w.body_invweight0)
        self.mw_body_subtreemass_t = wp.to_torch(self.m_w.body_subtreemass)
        self.mw_geom_fric_t = wp.to_torch(self.m_w.geom_friction)
        self.mw_dof_invw0_t = wp.to_torch(self.m_w.dof_invweight0)
        self.clutter_bids_t = torch.tensor(scene.clutter_bids, dtype=torch.long, device=self.device)

        self.qpos_t = wp.to_torch(self.d_w.qpos)
        self.qvel_t = wp.to_torch(self.d_w.qvel)
        self.qacc_warm_t = wp.to_torch(self.d_w.qacc_warmstart)
        self.ctrl_t = wp.to_torch(self.d_w.ctrl)
        self.xpos_t = wp.to_torch(self.d_w.xpos)
        self.xmat_t = wp.to_torch(self.d_w.xmat)
        self.sens_t = wp.to_torch(self.d_w.sensordata)
        self.nacon_t = wp.to_torch(self.d_w.nacon)
        self.c_world_t = wp.to_torch(self.d_w.contact.worldid)
        self.c_geom_t = wp.to_torch(self.d_w.contact.geom)
        self.c_dist_t = wp.to_torch(self.d_w.contact.dist)

        n_con_cap = int(self.c_world_t.shape[0])
        self._con_arange = torch.arange(n_con_cap, dtype=torch.int32, device=self.device)
        self._zero_long_con = torch.zeros(n_con_cap, dtype=torch.long, device=self.device)

        if self.eggroll_ckpt is not None:
            from evolution.tactile_engine import PhaseTactileNeuralEngine, SensorLayout

            brain, meta = PhaseTactileNeuralEngine.load_checkpoint(self.eggroll_ckpt, device=self.device)
            brain.eval()
            self.eggroll_brain = brain
            self.eggroll_meta = dict(meta) if isinstance(meta, dict) else {}
            self.sensor_layout = SensorLayout.from_model(self.model)
            self.alen_t = wp.to_torch(self.d_w.actuator_length)
        else:
            self.eggroll_brain = None
            self.eggroll_meta = {}
            self.sensor_layout = None
            self.alen_t = None

    def close(self) -> None:
        self._step_graph = None
        self.eggroll_brain = None
        self.alen_t = None
        self.d_w = None
        self.m_w = None

    def _apply_world_batch_state(
        self,
        phys_snaps: Sequence[Dict[str, Any]],
        qpos_overrides: Optional[Sequence[np.ndarray]] = None,
        qvel_overrides: Optional[Sequence[np.ndarray]] = None,
        ctrl_init: Optional[np.ndarray] = None,
    ) -> int:
        K = min(self.W, len(phys_snaps))
        bm = np.stack([phys_snaps[min(i, K - 1)]["body_mass"] for i in range(self.W)], axis=0)
        bi = np.stack([phys_snaps[min(i, K - 1)]["body_inertia"] for i in range(self.W)], axis=0)
        bw = np.stack([phys_snaps[min(i, K - 1)]["body_invweight0"] for i in range(self.W)], axis=0)
        bsm = np.stack([phys_snaps[min(i, K - 1)]["body_subtreemass"] for i in range(self.W)], axis=0)
        gf = np.stack([phys_snaps[min(i, K - 1)]["geom_friction"] for i in range(self.W)], axis=0)
        dw0 = np.stack([phys_snaps[min(i, K - 1)]["dof_invweight0"] for i in range(self.W)], axis=0)

        self.mw_body_mass_t.copy_(torch.from_numpy(bm).to(self.device))
        self.mw_body_inertia_t.copy_(torch.from_numpy(bi).to(self.device))
        self.mw_body_invw0_t.copy_(torch.from_numpy(bw).to(self.device))
        self.mw_body_subtreemass_t.copy_(torch.from_numpy(bsm).to(self.device))
        self.mw_geom_fric_t.copy_(torch.from_numpy(gf).to(self.device))
        self.mw_dof_invw0_t.copy_(torch.from_numpy(dw0).to(self.device))

        if qpos_overrides is not None:
            qp = np.stack([qpos_overrides[min(i, K - 1)] for i in range(self.W)], axis=0).astype(np.float32)
        else:
            qp = np.stack([phys_snaps[min(i, K - 1)]["qpos"] for i in range(self.W)], axis=0).astype(np.float32)
        if qvel_overrides is not None:
            qv = np.stack([qvel_overrides[min(i, K - 1)] for i in range(self.W)], axis=0).astype(np.float32)
        else:
            qv = np.zeros((self.W, self.model.nv), dtype=np.float32)

        self.qpos_t.copy_(torch.from_numpy(qp).to(self.device))
        self.qvel_t.copy_(torch.from_numpy(qv).to(self.device))
        self.qacc_warm_t.zero_()
        if ctrl_init is not None:
            self.ctrl_t.copy_(torch.from_numpy(ctrl_init).to(self.device))
        else:
            c0 = np.zeros((self.W, self.model.nu), dtype=np.float32)
            c0[:, self.scene.arm_act_ids] = FRANKA_HOME.astype(np.float32)
            self.ctrl_t.copy_(torch.from_numpy(c0).to(self.device))

        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        self.mjw.forward(self.m_w, self.d_w)
        self.wp.synchronize()
        return K

    def _compute_tick_telemetry_gpu(
        self,
        K: int,
        clut_active_t: torch.Tensor,
        clut_init_t: torch.Tensor,
        active_clutter_indices: Sequence[int],
        z_axes_0_t: torch.Tensor,
        t_bid: int,
        t_dadr: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-sync GPU computation of per-tick 6-DoF, rigid-rotated SDF clearances, tilt, tactile, and SC."""
        with torch.no_grad():
            nan_b = (~torch.isfinite(self.qpos_t[:K]).all(dim=-1)) | (~torch.isfinite(self.xpos_t[:K, t_bid]).all(dim=-1))

            p_obj = self.xpos_t[:K, t_bid].to(torch.float32)
            R_obj = self.xmat_t[:K, t_bid].view(K, 3, 3).to(torch.float32)
            roll_d, pitch_d, yaw_d = _rotmat_to_rpy_deg_torch(R_obj)
            z_now = R_obj[:, :, 2]
            z_now_unit = z_now / torch.linalg.norm(z_now, dim=-1, keepdim=True).clamp(min=1e-9)
            tilt_deg = torch.rad2deg(
                torch.acos(torch.clamp(torch.sum(z_axes_0_t * z_now_unit, dim=-1), -0.999999, 0.999999))
            )
            spd = torch.linalg.norm(self.qvel_t[:K, t_dadr : t_dadr + 3].to(torch.float32), dim=-1)

            # Wrist camera & arm spheres in world frame
            wc_p = self.xpos_t[:K, self.kin.wrist_cam_body_id].to(torch.float32)
            wc_R = self.xmat_t[:K, self.kin.wrist_cam_body_id].view(K, 3, 3).to(torch.float32)
            cam_pts = wc_p.unsqueeze(1) + torch.einsum("kij,sj->ksi", wc_R, self.kin.wrist_cam_spheres_local)

            ap = self.xpos_t[:K, self.arm_col_mj_bids].to(torch.float32)
            aR = self.xmat_t[:K, self.arm_col_mj_bids].view(K, -1, 3, 3).to(torch.float32)
            arm_pts = ap + torch.einsum("ksij,sj->ksi", aR, self.kin.arm_col_local)

            n_cam = cam_pts.shape[1]
            all_pts = torch.cat([cam_pts, arm_pts], dim=1)  # (K, n_cam + n_arm, 3)
            all_rad = torch.cat([self.kin.wrist_cam_spheres_rad, self.kin.arm_col_rad], dim=0).view(1, -1)

            # Static env + rigid-body exact local object SDF
            env_d = self.static_env_sdf.env_sdf(all_pts)
            q_obj_loc = torch.einsum("kji,knj->kni", R_obj, all_pts - p_obj.unsqueeze(1))
            obj_d, _, _ = self.local_obj_sdf.object_sdf(q_obj_loc)
            min_clr = torch.minimum(env_d, obj_d)

            # Active moving clutter SDF (masked for inactive z=-5 slots, zero host sync)
            for ci in active_clutter_indices:
                cparts = self.clutter_local_parts[ci]
                act_c = clut_active_t[:, ci]
                cbid = int(self.scene.clutter_bids[ci])
                cp = self.xpos_t[:K, cbid].to(torch.float32)
                cR = self.xmat_t[:K, cbid].view(K, 3, 3).to(torch.float32)
                q_c_loc = torch.einsum("kji,knj->kni", cR, all_pts - cp.unsqueeze(1))
                c_d_min = torch.full_like(env_d, 10.0)
                for cpart in cparts:
                    cd_i, _ = _eval_part_sdf(cpart, q_c_loc)
                    c_d_min = torch.minimum(c_d_min, cd_i)
                c_d_min = torch.where(act_c.view(K, 1), c_d_min, torch.full_like(c_d_min, 10.0))
                min_clr = torch.minimum(min_clr, c_d_min)

            signed_clr = min_clr - all_rad
            cam_mm = torch.min(signed_clr[:, :n_cam], dim=-1).values * 1000.0
            arm_mm = torch.min(signed_clr[:, n_cam:], dim=-1).values * 1000.0

            # Tactile forces & clutter displacement
            skin_N = (
                torch.max(self.sens_t[:K, self.arm_sens_t].to(torch.float32), dim=-1).values
                if self.arm_sens_t is not None
                else torch.zeros(K, dtype=torch.float32, device=self.device)
            )
            hand_N = (
                torch.sum(self.sens_t[:K, self.hand_sens_t].to(torch.float32), dim=-1)
                if self.hand_sens_t is not None
                else torch.zeros(K, dtype=torch.float32, device=self.device)
            )

            if len(self.scene.clutter_bids) > 0:
                c_now = self.xpos_t[:K, self.clutter_bids_t].to(torch.float32)
                c_disp = torch.linalg.norm(c_now - clut_init_t, dim=-1) * clut_active_t.to(torch.float32)
                clut_mm = torch.max(c_disp, dim=-1).values * 1000.0
            else:
                clut_mm = torch.zeros(K, dtype=torch.float32, device=self.device)

            # Dangerous self-collision check via d_w.contact LUT (zero host sync)
            n_con_t = self.nacon_t[0]
            valid_c = (
                (self._con_arange < n_con_t)
                & (self.c_world_t >= 0)
                & (self.c_world_t < K)
                & (self.c_dist_t < 0.001)
            )
            cw_safe = torch.where(valid_c, self.c_world_t.long().clamp(0, max(0, K - 1)), self._zero_long_con)
            max_g = self.model.ngeom - 1
            g0 = torch.where(valid_c, self.c_geom_t[:, 0].long().clamp(0, max_g), self._zero_long_con)
            g1 = torch.where(valid_c, self.c_geom_t[:, 1].long().clamp(0, max_g), self._zero_long_con)
            is_d = (valid_c & self.danger_lut[g0, g1]).to(torch.int32)
            sc_vec = torch.zeros(K, dtype=torch.int32, device=self.device)
            sc_vec.scatter_add_(0, cw_safe, is_d)
            sc_flag = (sc_vec > 0).to(torch.float32)

            row_14 = torch.stack(
                [
                    p_obj[:, 0],
                    p_obj[:, 1],
                    p_obj[:, 2],
                    roll_d,
                    pitch_d,
                    yaw_d,
                    spd,
                    cam_mm,
                    arm_mm,
                    skin_N,
                    clut_mm,
                    hand_N,
                    sc_flag,
                    tilt_deg,
                ],
                dim=-1,
            )
            return row_14, nan_b

    def rollout_trajectory_batch(
        self,
        phys_snaps: Sequence[Dict[str, Any]],
        ctrl_seqs: Sequence[np.ndarray],
        phase_spans_list: Sequence[List[Tuple[str, int, int]]],
        qpos_overrides: Optional[Sequence[np.ndarray]] = None,
        qvel_overrides: Optional[Sequence[np.ndarray]] = None,
        obj_init_pos_override: Optional[Sequence[np.ndarray]] = None,
        obj_init_rot_override: Optional[Sequence[np.ndarray]] = None,
        initial_brain_ctx: Optional[Dict[str, Any]] = None,
        return_brain_ctx: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes a batch of up to `W` rollouts simultaneously on GPU via `mujoco_warp`.
        Zero GPU->CPU syncs occur inside the rollout loop; a single bulk download
        transfers `(T_max, K, 14)` telemetry + end `qpos`/`qvel`.
        """
        K = min(self.W, len(phys_snaps))
        T_max = max(seq.shape[0] for seq in ctrl_seqs)
        c_init = np.zeros((self.W, self.model.nu), dtype=np.float32)
        c_tensor_host = np.zeros((T_max, self.W, self.model.nu), dtype=np.float32)
        for i in range(self.W):
            src = ctrl_seqs[min(i, K - 1)]
            c_init[i] = src[0]
            c_tensor_host[: src.shape[0], i] = src
            if src.shape[0] < T_max:
                c_tensor_host[src.shape[0] :, i] = src[-1]

        self._apply_world_batch_state(phys_snaps, qpos_overrides=qpos_overrides, qvel_overrides=qvel_overrides, ctrl_init=c_init)
        ctrl_seq_dev = torch.from_numpy(c_tensor_host).to(self.device)

        clut_active_t = torch.tensor(
            [phys_snaps[min(i, K - 1)]["clutter_active"] for i in range(K)], dtype=torch.bool, device=self.device
        )
        clut_init_t = torch.tensor(
            np.stack([phys_snaps[min(i, K - 1)]["clutter_init"] for i in range(K)]), dtype=torch.float32, device=self.device
        )
        active_clutter_indices = [
            ci
            for ci in range(len(self.clutter_local_parts))
            if any(bool(phys_snaps[i]["clutter_active"][ci]) for i in range(K))
        ]

        init_pos_list = [
            (obj_init_pos_override[i] if obj_init_pos_override is not None else phys_snaps[i]["init_pos"])
            for i in range(K)
        ]
        init_rot_list = [
            (obj_init_rot_override[i] if obj_init_rot_override is not None else phys_snaps[i]["init_rot"])
            for i in range(K)
        ]

        # Resolve per-world phase names & summary masks before GPU loop
        phase_names: List[List[str]] = []
        descend_end_ticks: List[int] = []
        lift_phase_mask = np.zeros((T_max, K), dtype=bool)
        hold_phase_mask = np.zeros((T_max, K), dtype=bool)
        for i in range(K):
            names_i = [""] * T_max
            d_end = -1
            for ph_n, s_t, e_t in phase_spans_list[i]:
                lo = max(0, int(s_t))
                hi = min(T_max, int(e_t) + 1)
                for t_idx in range(lo, hi):
                    names_i[t_idx] = ph_n
                if hi > lo:
                    if ph_n in ("lift", "hold", "transit_above", "lower_place"):
                        lift_phase_mask[lo:hi, i] = True
                    if ph_n == "hold":
                        hold_phase_mask[lo:hi, i] = True
                if ph_n == "descend":
                    d_end = int(e_t)
            phase_names.append(names_i)
            descend_end_ticks.append(d_end)

        z_axes_0 = [r[:, 2] / max(float(np.linalg.norm(r[:, 2])), 1e-9) for r in init_rot_list]
        z_axes_0_t = torch.tensor(np.stack(z_axes_0), dtype=torch.float32, device=self.device)
        tel_buf = torch.empty((T_max, K, 14), dtype=torch.float32, device=self.device)
        nan_mask_t = torch.zeros(K, dtype=torch.bool, device=self.device)

        if self.device.type == "cuda":
            self.torch_stream.wait_stream(torch.cuda.current_stream(self.device))
            stream_ctx = torch.cuda.stream(self.torch_stream)
        else:
            stream_ctx = contextlib.nullcontext()

        bookmarks_carried_in = 0
        bookmarks_valid_out = 0
        end_brain_ctx: Optional[Dict[str, Any]] = None

        if self.eggroll_brain is not None and self.sensor_layout is not None and self.alen_t is not None:
            from evolution.tactile_engine import apply_reflex_and_wiggle, build_sensor_obs_148d_gpu

            pid_grid, prog_grid, bm_mask_grid, bm_active_slots = _build_neural_phase_schedule(
                phase_spans_list, T_max, self.W
            )
            pid_grid_t = torch.from_numpy(pid_grid).to(device=self.device, dtype=torch.int64)
            prog_grid_t = torch.from_numpy(prog_grid).to(device=self.device, dtype=torch.float32)
            bm_mask_grid_t = torch.from_numpy(bm_mask_grid).to(device=self.device, dtype=torch.bool)
            if initial_brain_ctx is not None:
                carried = _slice_and_pad_brain_ctx(initial_brain_ctx, list(range(K)), self.W, self.device)
                brain_state = carried["brain_state"]
                prev_touch_log = carried["prev_touch_log"]
                prev_nudge_25 = carried["prev_nudge_25"]
                tick_offset = int(carried["tick_offset"])
                bookmarks_carried_in = int(brain_state.bm_valid[0].sum().item())
            else:
                brain_state = self.eggroll_brain.init_state(self.W, device=self.device, dtype=torch.float32)
                prev_touch_log = torch.zeros((self.W, 28), dtype=torch.float32, device=self.device)
                prev_nudge_25 = torch.zeros((self.W, 25), dtype=torch.float32, device=self.device)
                tick_offset = 0

            t_lay = self.sensor_layout.torch_tensors(device=self.device, dtype=torch.float32)
            dt_tick = SIM_TIMESTEP * float(SUBSTEPS_PER_TICK)
            act_ids_25_t = t_lay["act_ids_25"]

            with stream_ctx, self.wp.ScopedStream(self.wp_stream), torch.no_grad():
                for t_i in range(T_max):
                    base_25 = ctrl_seq_dev[t_i, :, act_ids_25_t]
                    cur_pos_25 = self.alen_t[: self.W, act_ids_25_t].to(torch.float32)
                    wig_val = 2.0 * math.pi * 8.0 * float(tick_offset + t_i) * dt_tick
                    wig_w = torch.full((self.W,), wig_val, dtype=torch.float32, device=self.device)
                    obs_148, prev_touch_log = build_sensor_obs_148d_gpu(
                        self.d_w,
                        self.sensor_layout,
                        prev_touch_log,
                        base_25,
                        prog_grid_t[t_i],
                        wig_w,
                        n_worlds=self.W,
                        device=self.device,
                    )
                    raw_28, brain_state = self.eggroll_brain.step(obs_148, pid_grid_t[t_i], brain_state)
                    safe_cmd_25, prev_nudge_25, _, _ = apply_reflex_and_wiggle(
                        raw_28,
                        base_25,
                        cur_pos_25,
                        prev_nudge_25,
                        pid_grid_t[t_i],
                        wig_w,
                        self.sensor_layout,
                    )
                    for s_slot in bm_active_slots[t_i]:
                        brain_state = self.eggroll_brain.save_phase_bookmark(
                            brain_state, slot_idx=s_slot, mask=bm_mask_grid_t[t_i, s_slot]
                        )
                    self.ctrl_t.copy_(ctrl_seq_dev[t_i], non_blocking=True)
                    self.ctrl_t[:, act_ids_25_t] = safe_cmd_25
                    if self._step_graph is not None:
                        self.wp.capture_launch(self._step_graph, stream=self.wp_stream)
                    else:
                        for _ in range(SUBSTEPS_PER_TICK):
                            self.mjw.step(self.m_w, self.d_w)

                    row_14, nan_b = self._compute_tick_telemetry_gpu(
                        K,
                        clut_active_t,
                        clut_init_t,
                        active_clutter_indices,
                        z_axes_0_t,
                        self.scene.target_bid,
                        self.scene.target_dof_adr,
                    )
                    tel_buf[t_i] = row_14
                    nan_mask_t |= nan_b
        else:
            with stream_ctx:
                for t_i in range(T_max):
                    self.ctrl_t.copy_(ctrl_seq_dev[t_i], non_blocking=True)
                    if self._step_graph is not None:
                        self.wp.capture_launch(self._step_graph, stream=self.wp_stream)
                    else:
                        for _ in range(SUBSTEPS_PER_TICK):
                            self.mjw.step(self.m_w, self.d_w)

                    row_14, nan_b = self._compute_tick_telemetry_gpu(
                        K,
                        clut_active_t,
                        clut_init_t,
                        active_clutter_indices,
                        z_axes_0_t,
                        self.scene.target_bid,
                        self.scene.target_dof_adr,
                    )
                    tel_buf[t_i] = row_14
                    nan_mask_t |= nan_b

        if self.device.type == "cuda":
            self.torch_stream.synchronize()
            torch.cuda.current_stream(self.device).wait_stream(self.torch_stream)
        else:
            self.wp.synchronize()

        if self.eggroll_brain is not None:
            bookmarks_valid_out = int(brain_state.bm_valid[0].sum().item())
            if return_brain_ctx:
                end_brain_ctx = _pack_brain_ctx_cpu(
                    brain_state, prev_touch_log, prev_nudge_25, tick_offset + T_max, K
                )

        tel_np = tel_buf.cpu().numpy() if T_max > 0 else np.zeros((0, K, 14), dtype=np.float32)
        nan_mask = nan_mask_t.cpu().numpy()
        end_qpos = self.qpos_t[:K].cpu().numpy()
        end_qvel = self.qvel_t[:K].cpu().numpy()

        init_pos_arr = np.stack(init_pos_list, axis=0).astype(np.float64)
        if T_max > 0:
            tel64 = tel_np.astype(np.float64)
            min_cam_mm = np.min(tel64[:, :, 7], axis=0)
            min_arm_mm = np.min(tel64[:, :, 8], axis=0)
            max_skin_N = np.max(tel64[:, :, 9], axis=0)
            max_clut_mm = np.max(tel64[:, :, 10], axis=0)
            danger_sc_cnt = np.sum(tel_np[:, :, 12] > 0.5, axis=0).astype(np.int64)
            max_tilt_deg = np.max(tel64[:, :, 13], axis=0)
            final_pos = tel64[-1, :, 0:3].copy()
            final_speed = tel64[-1, :, 6].copy()
            lift_all = tel64[:, :, 2] - init_pos_arr[:, 2][None, :]
            pick_peak_lift = np.max(np.where(lift_phase_mask, lift_all, -9.9), axis=0)
            hold_peak_z = np.max(np.where(hold_phase_mask, tel64[:, :, 2], -9.9), axis=0)
            pre_knock_disp = np.zeros(K, dtype=np.float64)
            for i in range(K):
                d_end = descend_end_ticks[i]
                if 0 <= d_end < T_max:
                    pre_knock_disp[i] = float(np.linalg.norm(tel64[d_end, i, :2] - init_pos_arr[i, :2]))
        else:
            min_cam_mm = np.full(K, 999.0, dtype=np.float64)
            min_arm_mm = np.full(K, 999.0, dtype=np.float64)
            max_skin_N = np.zeros(K, dtype=np.float64)
            max_clut_mm = np.zeros(K, dtype=np.float64)
            danger_sc_cnt = np.zeros(K, dtype=np.int64)
            max_tilt_deg = np.zeros(K, dtype=np.float64)
            final_pos = init_pos_arr.copy()
            final_speed = np.zeros(K, dtype=np.float64)
            pick_peak_lift = np.full(K, -9.9, dtype=np.float64)
            hold_peak_z = np.full(K, -9.9, dtype=np.float64)
            pre_knock_disp = np.zeros(K, dtype=np.float64)

        final_lift = np.array([float(final_pos[i, 2] - init_pos_arr[i, 2]) for i in range(K)], dtype=np.float64)
        hold_drop = np.array(
            [max(0.0, float(hold_peak_z[i] - final_pos[i, 2])) if hold_peak_z[i] > -5.0 else 0.0 for i in range(K)],
            dtype=np.float64,
        )

        ticks_per_world: List[List[List[Any]]] = []
        if T_max > 0:
            tel_by_world = tel_np.transpose(1, 0, 2).tolist()
            for i in range(K):
                ph_i = phase_names[i]
                ticks_per_world.append(
                    [
                        [
                            t_i,
                            ph_i[t_i],
                            round(row[0], 4),
                            round(row[1], 4),
                            round(row[2], 4),
                            round(row[3], 1),
                            round(row[4], 1),
                            round(row[5], 1),
                            round(row[6], 3),
                            round(row[7], 1),
                            round(row[8], 1),
                            round(row[9], 1),
                            round(row[10], 1),
                            round(row[11], 1),
                            int(row[12] > 0.5),
                        ]
                        for t_i, row in enumerate(tel_by_world[i])
                    ]
                )
        else:
            ticks_per_world = [[] for _ in range(K)]

        return {
            "ticks": ticks_per_world,
            "end_qpos": end_qpos,
            "end_qvel": end_qvel,
            "has_nan": nan_mask,
            "final_lift_m": final_lift,
            "pick_peak_lift_m": np.where(pick_peak_lift > -5.0, pick_peak_lift, final_lift),
            "hold_drop_m": hold_drop,
            "pre_knock_disp_m": pre_knock_disp,
            "final_pos": final_pos,
            "final_speed_mps": final_speed,
            "max_tilt_deg": max_tilt_deg,
            "min_wrist_cam_clear_m": min_cam_mm / 1000.0,
            "min_arm_clear_m": min_arm_mm / 1000.0,
            "max_arm_skin_N": max_skin_N,
            "max_clutter_disp_m": max_clut_mm / 1000.0,
            "danger_sc_count": danger_sc_cnt,
            "bookmarks_carried_in": int(bookmarks_carried_in),
            "bookmarks_valid_out": int(bookmarks_valid_out),
            "end_brain_ctx": end_brain_ctx,
        }


def _extract_metrics_from_rollout(
    case: StressCase,
    phys_snap: Dict[str, Any],
    sel_meta: Dict[str, Any],
    roll: Dict[str, Any],
    idx_in_batch: int,
    is_upright_tippable: bool = False,
    attempts_used: int = 1,
    pose_detect_err_m: float = 0.0,
    push_fwd_disp_m: float = 0.0,
    push_lat_drift_m: float = 0.0,
    place_xy_err_m: float = 0.0,
) -> Dict[str, Any]:
    i = idx_in_batch
    return {
        "has_nan": bool(roll["has_nan"][i]),
        "plan_success": bool(sel_meta.get("plan_success", False)),
        "ik_pos_err_m": float(sel_meta.get("ik_pos_err_m", 0.0)),
        "ik_rot_err_rad": float(sel_meta.get("ik_rot_err_rad", 0.0)),
        "final_lift_m": float(roll["final_lift_m"][i]),
        "pick_peak_lift_m": float(roll["pick_peak_lift_m"][i]),
        "hold_drop_m": float(roll["hold_drop_m"][i]),
        "pre_knock_disp_m": float(roll["pre_knock_disp_m"][i]),
        "place_xy_err_m": float(place_xy_err_m),
        "final_speed_mps": float(roll["final_speed_mps"][i]),
        "final_z_m": float(roll["final_pos"][i][2]),
        "push_fwd_disp_m": float(push_fwd_disp_m),
        "push_lat_drift_m": float(push_lat_drift_m),
        "is_upright_tippable": bool(is_upright_tippable),
        "max_tilt_deg": float(roll["max_tilt_deg"][i]),
        "min_wrist_cam_clear_m": float(roll["min_wrist_cam_clear_m"][i]),
        "min_arm_clear_m": float(roll["min_arm_clear_m"][i]),
        "max_arm_skin_N": float(roll["max_arm_skin_N"][i]),
        "max_clutter_disp_m": float(roll["max_clutter_disp_m"][i]),
        "danger_sc_count": int(roll["danger_sc_count"][i]),
        "attempts_used": int(attempts_used),
        "pose_detect_err_m": float(pose_detect_err_m),
    }


def _perturb_object_in_state(
    scene: CanonicalScene,
    qpos_base: np.ndarray,
    mass_scale: float,
    friction_mu: float,
    dx: float,
    dy: float,
    dyaw_deg: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically shifts/rotates target object on tabletop and settles onto support."""
    m = scene.model
    d = mujoco.MjData(m)
    # Ensure exact mass/friction match
    d.qpos[:] = qpos_base[:]
    d.qpos[scene.arm_joint_qpos_idx] = FRANKA_HOME
    if len(scene.hand_qpos_idx) > 0:
        d.qpos[scene.hand_qpos_idx] = 0.0
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    tq = scene.target_qpos_adr
    td = scene.target_dof_adr
    nx = float(np.clip(d.qpos[tq] + dx, 0.14, 0.32))
    ny = float(np.clip(d.qpos[tq + 1] + dy, -0.20, 0.20))
    mq = d.qpos[tq + 3 : tq + 7]
    r_cur = Rotation.from_quat([mq[1], mq[2], mq[3], mq[0]])
    r_new = Rotation.from_euler("z", dyaw_deg, degrees=True) * r_cur
    nq_xyzw = r_new.as_quat()
    d.qpos[tq : tq + 3] = [nx, ny, 0.24]
    d.qpos[tq + 3 : tq + 7] = [nq_xyzw[3], nq_xyzw[0], nq_xyzw[1], nq_xyzw[2]]
    _snap_body_to_table(m, d, scene.target_body_name, tq, td)

    for _ in range(45):
        d.ctrl[scene.arm_act_ids] = FRANKA_HOME
        d.ctrl[scene.hand_act_ids] = 0.0
        mujoco.mj_step(m, d)
    d.qpos[scene.arm_joint_qpos_idx] = FRANKA_HOME
    if len(scene.hand_qpos_idx) > 0:
        d.qpos[scene.hand_qpos_idx] = 0.0
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    return d.qpos.copy(), d.xpos[scene.target_bid].copy(), d.xmat[scene.target_bid].reshape(3, 3).copy(), d.xpos[scene.clutter_bids].copy()


# ---------------------------------------------------------------------------
# Pure-CPU MuJoCo + TactileSensorSuite + TactileSafetyShield Parity Checker
# ---------------------------------------------------------------------------
_CPU_SCENE_CACHE: Dict[
    str, Tuple[CanonicalScene, PhysicsGraspSynthesizer, TactileSensorSuite, mujoco.MjData, Tuple[GPUSceneSDF, GPUSceneSDF, List[List[_GPUGeomPart]]], GPUBatchedArmIK]
] = {}
_CPU_BRAIN_CACHE: Dict[str, Tuple[Any, Dict[str, Any]]] = {}


def _init_cpu_worker() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("MUJOCO_GL", "egl")


def _get_cpu_brain(eggroll_ckpt: Optional[str]) -> Tuple[Any, Dict[str, Any]]:
    """Loads and caches `PhaseTactileNeuralEngine` on CPU when `eggroll_ckpt` is set."""
    if not eggroll_ckpt:
        return None, {}
    ckpt_abs = os.path.abspath(eggroll_ckpt)
    if ckpt_abs not in _CPU_BRAIN_CACHE:
        if not os.path.isfile(ckpt_abs):
            raise FileNotFoundError(f"EGGROLL checkpoint not found: {ckpt_abs}")
        from evolution.tactile_engine import PhaseTactileNeuralEngine

        brain, meta = PhaseTactileNeuralEngine.load_checkpoint(ckpt_abs, device="cpu")
        brain.eval()
        _CPU_BRAIN_CACHE[ckpt_abs] = (brain, dict(meta) if isinstance(meta, dict) else {})
    return _CPU_BRAIN_CACHE[ckpt_abs]


def _get_cpu_worker_ctx(
    object_name: str,
) -> Tuple[CanonicalScene, PhysicsGraspSynthesizer, TactileSensorSuite, mujoco.MjData, Tuple[GPUSceneSDF, GPUSceneSDF, List[List[_GPUGeomPart]]], GPUBatchedArmIK]:
    if object_name not in _CPU_SCENE_CACHE:
        _CPU_SCENE_CACHE.clear()
        # Force CPU torch inside parity worker so multi-process pool uses zero GPU VRAM
        orig_is_avail = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        try:
            sc = build_object_canonical_scene(object_name)
            sy = PhysicsGraspSynthesizer(sc.model, table_z=TABLE_Z)
            ts = TactileSensorSuite(sc.model)
            md = mujoco.MjData(sc.model)
            sdf_bundle = _build_local_object_sdf(sc, sy, torch.device("cpu"))
            bi = GPUBatchedArmIK(sy.robot_kin, cpu_planner=sy.planner)
        finally:
            torch.cuda.is_available = orig_is_avail
        _CPU_SCENE_CACHE[object_name] = (sc, sy, ts, md, sdf_bundle, bi)
    return _CPU_SCENE_CACHE[object_name]


def _run_cpu_rollout(
    scene: CanonicalScene,
    synth: PhysicsGraspSynthesizer,
    suite: TactileSensorSuite,
    data: mujoco.MjData,
    phys_snap: Dict[str, Any],
    ctrl_seq: np.ndarray,
    phase_spans: List[Tuple[str, int, int]],
    scene_sdf: GPUSceneSDF,
    qpos_override: Optional[np.ndarray] = None,
    init_pos_override: Optional[np.ndarray] = None,
    init_rot_override: Optional[np.ndarray] = None,
    sdf_bundle: Optional[Tuple[GPUSceneSDF, GPUSceneSDF, List[List[_GPUGeomPart]]]] = None,
    eggroll_brain: Any = None,
    sensor_layout: Any = None,
    initial_brain_ctx: Optional[Dict[str, Any]] = None,
    return_brain_ctx: bool = False,
) -> Dict[str, Any]:
    shield = TactileSafetyShield(self_force_limit_N=2.0, arm_env_force_limit_N=22.0, max_step_arm_rad=0.80)
    orig_dt = float(scene.model.opt.timestep)
    scene.model.opt.timestep = SIM_TIMESTEP
    try:
        data.qpos[:] = phys_snap["qpos"] if qpos_override is None else qpos_override
        data.qvel[:] = 0.0
        data.ctrl[:] = ctrl_seq[0]
        mujoco.mj_forward(scene.model, data)

        q0_arm = data.qpos[scene.arm_joint_qpos_idx]
        q0_25 = np.concatenate([q0_arm, np.zeros(18, dtype=np.float64)])
        shield.reset(q0_25)

        p_init = (phys_snap["init_pos"] if init_pos_override is None else init_pos_override).copy()
        R_init = (phys_snap["init_rot"] if init_rot_override is None else init_rot_override).copy()
        z_ax0 = R_init[:, 2] / max(float(np.linalg.norm(R_init[:, 2])), 1e-9)
        clut_act = np.array(phys_snap["clutter_active"], dtype=bool)
        clut_0 = phys_snap["clutter_init"].copy()

        # Reuse precomputed local object/static-env/clutter SDFs so phys_snap mass/friction are preserved
        local_obj_sdf, static_env_sdf, clutter_local_parts = (
            sdf_bundle if sdf_bundle is not None else _build_local_object_sdf(scene, synth, torch.device("cpu"))
        )

        descend_end = -1
        T = ctrl_seq.shape[0]
        names_t = [""] * T
        for ph_n, s_t, e_t in phase_spans:
            for ti in range(s_t, min(T, e_t + 1)):
                names_t[ti] = ph_n
            if ph_n == "descend":
                descend_end = e_t

        brain_active = (eggroll_brain is not None) and (sensor_layout is not None)
        if brain_active:
            from evolution.tactile_engine import apply_reflex_and_wiggle, build_sensor_obs_148d_cpu

            pid_grid, prog_grid, bm_mask_grid, bm_active_slots = _build_neural_phase_schedule([phase_spans], T, 1)
            if initial_brain_ctx is not None:
                carried = _slice_and_pad_brain_ctx(initial_brain_ctx, [0], 1, "cpu")
                brain_state = carried["brain_state"]
                prev_touch_log = carried["prev_touch_log"]
                prev_nudge_25 = carried["prev_nudge_25"]
                tick_offset = int(carried["tick_offset"])
            else:
                brain_state = eggroll_brain.init_state(1, device="cpu", dtype=torch.float32)
                prev_touch_log = torch.zeros((1, 28), dtype=torch.float32, device="cpu")
                prev_nudge_25 = torch.zeros((1, 25), dtype=torch.float32, device="cpu")
                tick_offset = 0
            dt_tick = SIM_TIMESTEP * float(SUBSTEPS_PER_TICK)
        else:
            brain_state = None
            prev_touch_log = None
            prev_nudge_25 = None
            tick_offset = 0
            pid_grid = np.zeros((0, 1), dtype=np.int64)
            prog_grid = np.zeros((0, 1), dtype=np.float32)
            bm_mask_grid = np.zeros((0, 4, 1), dtype=bool)
            bm_active_slots = []
            dt_tick = SIM_TIMESTEP * float(SUBSTEPS_PER_TICK)

        min_cam = 1.0
        min_arm = 1.0
        max_skin = 0.0
        max_clut = 0.0
        sc_cnt = 0
        max_tilt = 0.0
        pre_knock = 0.0
        peak_lift = -9.9
        hold_peak_z = -9.9
        has_nan = False

        kin = synth.robot_kin
        for t_i in range(T):
            ph_i = names_t[t_i]
            cmd_25 = np.concatenate([ctrl_seq[t_i, scene.arm_act_ids], ctrl_seq[t_i, scene.hand_act_ids]]).astype(np.float64)
            if brain_active:
                base_t = torch.tensor(cmd_25, dtype=torch.float32, device="cpu").unsqueeze(0)
                cur_pos_np = np.asarray(data.actuator_length[sensor_layout.act_ids_25], dtype=np.float32)
                cur_t = torch.from_numpy(cur_pos_np).unsqueeze(0)
                wig_rad = 2.0 * math.pi * 8.0 * float(tick_offset + t_i) * dt_tick
                pid_t = torch.tensor([int(pid_grid[t_i, 0])], dtype=torch.int64, device="cpu")
                wig_t = torch.tensor([wig_rad], dtype=torch.float32, device="cpu")
                with torch.no_grad():
                    obs_148, prev_touch_log = build_sensor_obs_148d_cpu(
                        data,
                        sensor_layout,
                        prev_touch_log,
                        base_t,
                        phase_progress=float(prog_grid[t_i, 0]),
                        wiggle_phase_rad=float(wig_rad),
                        device="cpu",
                    )
                    raw_28, brain_state = eggroll_brain.step(obs_148, pid_t, brain_state)
                    safe_cmd_t, prev_nudge_25, _, _ = apply_reflex_and_wiggle(
                        raw_28,
                        base_t,
                        cur_t,
                        prev_nudge_25,
                        pid_t,
                        wig_t,
                        sensor_layout,
                    )
                    for s_slot in bm_active_slots[t_i]:
                        if bool(bm_mask_grid[t_i, s_slot, 0]):
                            brain_state = eggroll_brain.save_phase_bookmark(brain_state, slot_idx=s_slot)
                cmd_25 = safe_cmd_t[0].numpy().astype(np.float64)
            obs_pre = suite.read(data)
            cur_h18 = cmd_25[7:]
            cur_25 = np.concatenate([data.qpos[scene.arm_joint_qpos_idx], cur_h18])
            safe_25, _, _ = shield.filter_action(cmd_25, cur_25, obs_pre)
            data.ctrl[scene.arm_act_ids] = safe_25[:7]
            data.ctrl[scene.hand_act_ids] = cmd_25[7:]
            for _ in range(SUBSTEPS_PER_TICK):
                mujoco.mj_step(scene.model, data)

            if not np.all(np.isfinite(data.qpos)):
                has_nan = True
                break

            obs = suite.read(data)
            if bool(obs.self_collision.get("has_dangerous_self_collision", False)):
                sc_cnt += 1
            max_skin = max(max_skin, float(np.max(obs.zones[20:27, 3])))

            p_now = data.xpos[scene.target_bid].copy()
            R_now = data.xmat[scene.target_bid].reshape(3, 3).copy()
            lift_now = float(p_now[2] - p_init[2])
            if ph_i in ("lift", "hold", "transit_above", "lower_place"):
                peak_lift = max(peak_lift, lift_now)
            if ph_i == "hold":
                hold_peak_z = max(hold_peak_z, float(p_now[2]))
            if t_i == descend_end:
                pre_knock = float(np.linalg.norm(p_now[:2] - p_init[:2]))

            zn = R_now[:, 2] / max(float(np.linalg.norm(R_now[:, 2])), 1e-9)
            tilt = math.degrees(math.acos(float(np.clip(np.dot(z_ax0, zn), -1.0, 1.0))))
            max_tilt = max(max_tilt, tilt)

            if np.any(clut_act):
                c_now = data.xpos[scene.clutter_bids][clut_act]
                c_d = np.linalg.norm(c_now - clut_0[clut_act], axis=-1)
                max_clut = max(max_clut, float(np.max(c_d)))

            # Live cam & arm clearance on moved target object + static env
            with torch.no_grad():
                wc_p = data.xpos[kin.wrist_cam_body_id]
                wc_R = data.xmat[kin.wrist_cam_body_id].reshape(3, 3)
                wc_pts = torch.from_numpy((wc_p[None, :] + kin.wrist_cam_spheres_local_np @ wc_R.T).astype(np.float32)).unsqueeze(0)
                sp = data.site_xpos[kin._arm_skin_sids_np]
                sz = data.site_xmat[kin._arm_skin_sids_np].reshape(-1, 3, 3)[:, :, 2]
                offs = sz * (0.65 * kin._arm_skin_hl_np[:, None])
                arm_pts = torch.from_numpy(np.stack([sp - offs, sp, sp + offs], axis=1).reshape(-1, 3).astype(np.float32)).unsqueeze(0)

                all_pts = torch.cat([wc_pts, arm_pts], dim=1)
                p_t = torch.tensor(p_now, dtype=torch.float32).view(1, 1, 3)
                R_t = torch.tensor(R_now, dtype=torch.float32).view(1, 3, 3)
                q_loc = torch.einsum("kji,knj->kni", R_t, all_pts - p_t)
                obj_d, _, _ = local_obj_sdf.object_sdf(q_loc)
                env_d = static_env_sdf.env_sdf(all_pts)
                min_clr = torch.minimum(obj_d, env_d)
                for ci, cparts in enumerate(clutter_local_parts):
                    if not bool(clut_act[ci]):
                        continue
                    cbid = int(scene.clutter_bids[ci])
                    cp_t = torch.tensor(data.xpos[cbid], dtype=torch.float32).view(1, 1, 3)
                    cR_t = torch.tensor(data.xmat[cbid].reshape(3, 3), dtype=torch.float32).view(1, 3, 3)
                    qc_loc = torch.einsum("kji,knj->kni", cR_t, all_pts - cp_t)
                    for cpart in cparts:
                        cd_i, _ = _eval_part_sdf(cpart, qc_loc)
                        min_clr = torch.minimum(min_clr, cd_i)
                n_c = wc_pts.shape[1]
                rad = torch.cat([kin.wrist_cam_spheres_rad.cpu(), kin._arm_skin_rad_t.cpu()], dim=0).view(1, -1)
                clr = min_clr - rad
                min_cam = min(min_cam, float(torch.min(clr[:, :n_c]).item()))
                min_arm = min(min_arm, float(torch.min(clr[:, n_c:]).item()))

        f_pos = data.xpos[scene.target_bid].copy()
        td = scene.target_dof_adr
        f_spd = float(np.linalg.norm(data.qvel[td : td + 3]))
        final_lift = float(f_pos[2] - p_init[2])
        hold_drop = max(0.0, float(hold_peak_z - f_pos[2])) if hold_peak_z > -5.0 else 0.0
        end_brain_ctx = (
            _pack_brain_ctx_cpu(brain_state, prev_touch_log, prev_nudge_25, tick_offset + T, 1)
            if (return_brain_ctx and brain_active and brain_state is not None)
            else None
        )
        return {
            "has_nan": has_nan,
            "final_lift_m": final_lift,
            "pick_peak_lift_m": peak_lift if peak_lift > -5.0 else final_lift,
            "hold_drop_m": hold_drop,
            "pre_knock_disp_m": pre_knock,
            "final_pos": f_pos,
            "final_speed_mps": f_spd,
            "max_tilt_deg": max_tilt,
            "min_wrist_cam_clear_m": min_cam,
            "min_arm_clear_m": min_arm,
            "max_arm_skin_N": max_skin,
            "max_clutter_disp_m": max_clut,
            "danger_sc_count": sc_cnt,
            "end_qpos": data.qpos.copy(),
            "end_qvel": data.qvel.copy(),
            "end_brain_ctx": end_brain_ctx,
        }
    finally:
        scene.model.opt.timestep = orig_dt


def _run_cpu_parity_case_entry(item: Tuple[str, Optional[str]]) -> Dict[str, Any]:
    return run_cpu_parity_case(item[0], eggroll_ckpt=item[1])


def run_cpu_parity_case(test_id: str, eggroll_ckpt: Optional[str] = None) -> Dict[str, Any]:
    """Runs an exact independent CPU MuJoCo + TactileSensorSuite + TactileSafetyShield check for one test_id."""
    case = case_from_test_id(test_id)
    scene, synth, suite, data, sdf_bundle, batched_ik = _get_cpu_worker_ctx(case.object_name)
    eggroll_brain, _ = _get_cpu_brain(eggroll_ckpt)
    use_probe = eggroll_brain is not None
    if use_probe:
        from evolution.tactile_engine import SensorLayout

        s_layout = SensorLayout.from_model(scene.model)
    else:
        s_layout = None
    c_seed = deterministic_clutter_seed(case.object_slug, case.phys_idx)
    snap = setup_physical_scene(
        scene,
        data,
        case.mass_scale,
        case.friction_mu,
        case.roll_deg,
        case.pitch_deg,
        case.yaw_deg,
        case.spawn_xy,
        case.clutter_count,
        c_seed,
        settle=True,
    )
    synth._copy_sim_to_scratch(data)
    om = ObjectPhysicsModel.from_mujoco(scene.model, synth._scratch, scene.target_body_name, table_z=TABLE_Z)
    sdf = GPUSceneSDF.from_mujoco(scene.model, synth._scratch, om, synth.robot_body_ids, table_z=TABLE_Z, device=torch.device("cpu"))
    obstacles = synth._get_other_object_obstructions(synth._scratch, om.body_id)

    inter = case.interaction
    if case.family == "pick":
        pk = (str(inter.exact_mode_id), str(inter.unused_posture))
        pick_plans, pick_meta, _, _, _ = _plan_pick_pairs_batched(
            scene=scene,
            synth=synth,
            batched_ik=batched_ik,
            obj_model=om,
            scene_sdf=sdf,
            obstacles=obstacles,
            pick_pairs=[pk],
            inner_threads=1,
            live_data=data,
        )
        pplan = pick_plans.get(pk)
        sel_meta = pick_meta.get(pk, {"plan_success": False, "ik_pos_err_m": 0.99, "ik_rot_err_rad": 3.14})
        ctrl, spans = build_pick_ctrl(scene, pplan, with_contact_probe=use_probe)
        roll = _run_cpu_rollout(
            scene,
            synth,
            suite,
            data,
            snap,
            ctrl,
            spans,
            sdf,
            sdf_bundle=sdf_bundle,
            eggroll_brain=eggroll_brain,
            sensor_layout=s_layout,
        )
        metrics = _extract_metrics_from_rollout(
            case,
            snap,
            sel_meta,
            {k: [v] for k, v in roll.items()},
            0,
        )
    elif case.family == "place":
        relaxed_pairs = [(m, "relaxed_extended") for m in GRASP_MODE_SPECS.keys()]
        _, _, relaxed_auto_pool, opt_diag, n_screened = _plan_pick_pairs_batched(
            scene=scene,
            synth=synth,
            batched_ik=batched_ik,
            obj_model=om,
            scene_sdf=sdf,
            obstacles=obstacles,
            pick_pairs=relaxed_pairs,
            inner_threads=1,
            live_data=data,
        )
        p_auto, _ = _select_auto_pick_from_pool(
            relaxed_auto_pool,
            synth,
            data,
            scene.target_body_name,
            n_screened,
            opt_diag,
            scene_sdf=sdf,
        )
        ctrl_a, spans_a = build_pick_ctrl(
            scene, p_auto if (p_auto is not None and p_auto.success) else None, with_contact_probe=use_probe
        )
        roll_a = _run_cpu_rollout(
            scene,
            synth,
            suite,
            data,
            snap,
            ctrl_a,
            spans_a,
            sdf,
            sdf_bundle=sdf_bundle,
            eggroll_brain=eggroll_brain,
            sensor_layout=s_layout,
            return_brain_ctx=use_probe,
        )
        plan_ok = bool(p_auto is not None and p_auto.success and roll_a["pick_peak_lift_m"] >= 0.055 and roll_a["final_lift_m"] >= 0.045)
        if plan_ok:
            assert p_auto is not None
            data.qpos[:] = roll_a["end_qpos"]
            data.qvel[:] = roll_a["end_qvel"]
            mujoco.mj_forward(scene.model, data)
            pl_plan = synth.plan_place(
                data,
                scene.target_body_name,
                np.array(inter.place_xyz),
                p_auto.q_hand_grasp,
                release_q_hand=p_auto.q_hand_pre,
            )
            start_arm = roll_a["end_qpos"][scene.arm_joint_qpos_idx]
            ctrl_b, spans_b = build_place_stage_b_ctrl(scene, start_arm, pl_plan)
            roll_b = _run_cpu_rollout(
                scene,
                synth,
                suite,
                data,
                snap,
                ctrl_b,
                spans_b,
                sdf,
                qpos_override=roll_a["end_qpos"],
                sdf_bundle=sdf_bundle,
                eggroll_brain=eggroll_brain,
                sensor_layout=s_layout,
                initial_brain_ctx=roll_a.get("end_brain_ctx"),
            )
            xy_err = float(np.linalg.norm(roll_b["final_pos"][:2] - np.array(inter.place_xyz[:2])))
            metrics = _extract_metrics_from_rollout(
                case,
                snap,
                {"plan_success": bool(pl_plan.success)},
                {k: [v] for k, v in roll_b.items()},
                0,
                place_xy_err_m=xy_err,
            )
            metrics["pick_peak_lift_m"] = float(roll_a["pick_peak_lift_m"])
            metrics["min_wrist_cam_clear_m"] = min(float(roll_a["min_wrist_cam_clear_m"]), float(roll_b["min_wrist_cam_clear_m"]))
            metrics["min_arm_clear_m"] = min(float(roll_a["min_arm_clear_m"]), float(roll_b["min_arm_clear_m"]))
            metrics["max_arm_skin_N"] = max(float(roll_a["max_arm_skin_N"]), float(roll_b["max_arm_skin_N"]))
            metrics["max_clutter_disp_m"] = max(float(roll_a["max_clutter_disp_m"]), float(roll_b["max_clutter_disp_m"]))
            metrics["danger_sc_count"] = int(roll_a["danger_sc_count"] + roll_b["danger_sc_count"])
            metrics["has_nan"] = bool(roll_a["has_nan"] or roll_b["has_nan"])
        else:
            metrics = _extract_metrics_from_rollout(
                case, snap, {"plan_success": False}, {k: [v] for k, v in roll_a.items()}, 0, place_xy_err_m=9.9
            )
    elif case.family == "push":
        rad = math.radians(inter.push_angle_deg)
        d_xy = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
        is_up_tip = _is_upright_tippable(om, case.pose_label, table_z=TABLE_Z)
        pp = synth.plan_push(
            data,
            scene.target_body_name,
            d_xy,
            push_distance=float(inter.push_distance_m),
            posture_override=None if inter.push_posture == "auto" else inter.push_posture,
            obj_model=om,
            scene_sdf=sdf,
        )
        ctrl, spans = build_push_ctrl(scene, pp)
        roll = _run_cpu_rollout(
            scene,
            synth,
            suite,
            data,
            snap,
            ctrl,
            spans,
            sdf,
            sdf_bundle=sdf_bundle,
            eggroll_brain=eggroll_brain,
            sensor_layout=s_layout,
        )
        disp_xy = roll["final_pos"][:2] - snap["init_pos"][:2]
        fwd = float(np.dot(disp_xy, d_xy))
        lat = float(abs(disp_xy[0] * d_xy[1] - disp_xy[1] * d_xy[0]))
        metrics = _extract_metrics_from_rollout(
            case,
            snap,
            {"plan_success": bool(pp.success)},
            {k: [v] for k, v in roll.items()},
            0,
            is_upright_tippable=is_up_tip,
            push_fwd_disp_m=fwd,
            push_lat_drift_m=lat,
        )
    else:  # regrasp
        relaxed_pairs = [(m, "relaxed_extended") for m in GRASP_MODE_SPECS.keys()]
        _, _, relaxed_auto_pool, opt_diag, n_screened = _plan_pick_pairs_batched(
            scene=scene,
            synth=synth,
            batched_ik=batched_ik,
            obj_model=om,
            scene_sdf=sdf,
            obstacles=obstacles,
            pick_pairs=relaxed_pairs,
            inner_threads=1,
        )
        p0_full, _ = _select_auto_pick_from_pool(
            relaxed_auto_pool, synth, data, scene.target_body_name, n_screened, opt_diag
        )
        p0 = p0_full if (p0_full is not None and p0_full.success) else None
        q_cur = snap["qpos"]
        ip_cur = snap["init_pos"]
        ir_cur = snap["init_rot"]
        att_used = 1
        if inter.regrasp_mode == "push_drift_regrasp":
            q_cur, ip_cur, ir_cur, _ = _perturb_object_in_state(scene, snap["qpos"], case.mass_scale, case.friction_mu, 0.032, 0.040, 22.0)
        ctrl0, spans0 = build_pick_ctrl(scene, p0, with_contact_probe=use_probe)
        roll = _run_cpu_rollout(
            scene,
            synth,
            suite,
            data,
            snap,
            ctrl0,
            spans0,
            sdf,
            qpos_override=q_cur,
            init_pos_override=ip_cur,
            init_rot_override=ir_cur,
            sdf_bundle=sdf_bundle,
            eggroll_brain=eggroll_brain,
            sensor_layout=s_layout,
        )
        pose_err = 0.0
        for style_try in ("auto", "palm_power"):
            need_re = (
                (inter.regrasp_mode == "slip_drop_regrasp" and att_used == 1)
                or roll["final_lift_m"] < 0.080
                or roll["hold_drop_m"] > 0.010
                or roll["danger_sc_count"] > 0
            )
            if not need_re or att_used >= 3:
                break
            att_used += 1
            q_cur, ip_cur, ir_cur, _ = _perturb_object_in_state(
                scene, snap["qpos"], case.mass_scale, case.friction_mu, 0.042 if style_try == "auto" else 0.015, -0.025, 16.0
            )
            data.qpos[:] = q_cur
            data.qvel[:] = 0.0
            mujoco.mj_forward(scene.model, data)
            om_live = ObjectPhysicsModel.from_mujoco(scene.model, data, scene.target_body_name, table_z=TABLE_Z)
            pose_err = float(np.linalg.norm(om_live.com_world - data.xipos[scene.target_bid]))
            p_re = synth.plan_pick(data, scene.target_body_name, verify_in_sim=True, top_k_verify=4, grasp_seed=0, grip_style=style_try)
            ctrl_r, spans_r = build_pick_ctrl(scene, p_re if p_re.success else None, with_contact_probe=use_probe)
            roll = _run_cpu_rollout(
                scene,
                synth,
                suite,
                data,
                snap,
                ctrl_r,
                spans_r,
                sdf,
                qpos_override=q_cur,
                init_pos_override=ip_cur,
                init_rot_override=ir_cur,
                sdf_bundle=sdf_bundle,
                eggroll_brain=eggroll_brain,
                sensor_layout=s_layout,
            )
        metrics = _extract_metrics_from_rollout(
            case, snap, {"plan_success": True}, {k: [v] for k, v in roll.items()}, 0, attempts_used=att_used, pose_detect_err_m=pose_err
        )

    passed, reasons, primary = evaluate_strict_verdict(case, metrics)
    return {
        "test_id": test_id,
        "cpu_passed": bool(passed),
        "cpu_primary": primary,
        "cpu_reasons": reasons,
        "cpu_final_lift_m": float(metrics["final_lift_m"]),
        "cpu_min_cam_mm": float(metrics["min_wrist_cam_clear_m"]) * 1000.0,
        "cpu_sc_count": int(metrics["danger_sc_count"]),
    }


def _record_config_dict(
    c: StressCase,
    snap: Dict[str, Any],
    eggroll_ckpt: Optional[str] = None,
) -> Dict[str, Any]:
    """Formats standardized config provenance metadata for stress shard records."""
    cfg = {
        "object": c.object_name,
        "object_slug": c.object_slug,
        "phys_idx": c.phys_idx,
        "inter_idx": c.inter_idx,
        "mass_label": c.mass_label,
        "mass_scale": c.mass_scale,
        "mass_kg": snap["mass_kg"],
        "friction_label": c.friction_label,
        "friction_mu": c.friction_mu,
        "pose_label": c.pose_label,
        "rpy_deg": [c.roll_deg, c.pitch_deg, c.yaw_deg],
        "spawn_xy": list(c.spawn_xy),
        "clutter_count": c.clutter_count,
        "interaction": c.interaction.label,
    }
    if eggroll_ckpt:
        cfg["eggroll_ckpt"] = os.path.basename(eggroll_ckpt)
    return cfg


class GPUStressHarness:
    """Orchestrates the full GPU-batched 117,504-case sweep with heavy telemetry & CPU parity."""

    def __init__(
        self,
        num_worlds: int = 8,
        out_dir: str = os.path.join(REPO_ROOT, "evaluation", "stress_runs", "default"),
        gcs_uri: Optional[str] = None,
        resume: bool = True,
        shard_only_gcs: bool = False,
        inner_threads: Optional[int] = None,
        worker_tag: str = "",
        chunks_dir: Optional[str] = None,
        chunk_configs: int = 24,
        eggroll_ckpt: Optional[str] = None,
    ):
        self.num_worlds = max(2, int(num_worlds))
        self.out_dir = os.path.abspath(out_dir)
        self.resume = bool(resume)
        self.inner_threads = inner_threads
        self.worker_tag = str(worker_tag)
        self.chunks_dir = os.path.abspath(chunks_dir) if chunks_dir else os.path.join(self.out_dir, "chunks")
        self.chunk_configs = max(1, int(chunk_configs))
        self.eggroll_ckpt: Optional[str] = os.path.abspath(eggroll_ckpt) if eggroll_ckpt else None
        if self.eggroll_ckpt is not None and (not os.path.isfile(self.eggroll_ckpt)):
            raise FileNotFoundError(f"EGGROLL checkpoint not found: {self.eggroll_ckpt}")
        self.logger = StressLogger(self.out_dir, gcs_uri=gcs_uri, resume=resume, shard_only_gcs=shard_only_gcs)

    def _run_family_batches(
        self,
        executor: WarpBatchExecutor,
        cases: Sequence[StressCase],
        phys_snaps: Dict[int, Dict[str, Any]],
        plans: Dict[int, ConfigPlanBundle],
        ctrl_seqs: Sequence[np.ndarray],
        phase_spans_list: Sequence[List[Tuple[str, int, int]]],
        records_out: Dict[str, Dict[str, Any]],
    ) -> None:
        """Executes standard single-stage Pick or Push batches of width `executor.W`."""
        W = executor.W
        scene = executor.scene
        for st in range(0, len(cases), W):
            chunk = cases[st : st + W]
            snaps = [phys_snaps[c.phys_idx] for c in chunk]
            ctrls = ctrl_seqs[st : st + W]
            spans = phase_spans_list[st : st + W]
            roll = executor.rollout_trajectory_batch(snaps, ctrls, spans)

            for bi, c in enumerate(chunk):
                inter = c.interaction
                pb = plans[c.phys_idx]
                snap = phys_snaps[c.phys_idx]
                if c.family == "pick":
                    sel_meta = pb.pick_meta[(str(inter.exact_mode_id), str(inter.unused_posture))]
                    metrics = _extract_metrics_from_rollout(c, snap, sel_meta, roll, bi)
                else:  # push
                    pk = (float(inter.push_angle_deg), str(inter.push_posture), float(inter.push_distance_m))
                    sel_meta = pb.push_meta[pk]
                    rad = math.radians(inter.push_angle_deg)
                    d_xy = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
                    disp_xy = roll["final_pos"][bi, :2] - snap["init_pos"][:2]
                    fwd = float(np.dot(disp_xy, d_xy))
                    lat = float(abs(disp_xy[0] * d_xy[1] - disp_xy[1] * d_xy[0]))
                    metrics = _extract_metrics_from_rollout(
                        c,
                        snap,
                        sel_meta,
                        roll,
                        bi,
                        is_upright_tippable=pb.is_upright_tippable,
                        push_fwd_disp_m=fwd,
                        push_lat_drift_m=lat,
                    )

                passed, reasons, primary = evaluate_strict_verdict(c, metrics)
                records_out[c.test_id] = {
                    "test_id": c.test_id,
                    "global_idx": c.global_idx,
                    "config": _record_config_dict(c, snap, eggroll_ckpt=getattr(self, "eggroll_ckpt", None)),
                    "initial_state": {
                        "settled_pos": [round(float(x), 4) for x in snap["init_pos"]],
                        "settled_rpy_deg": snap["init_rpy_deg"],
                        "clutter_active": snap["clutter_active"],
                    },
                    "selection": {**sel_meta, "planning_ms": round(pb.planning_ms_total, 2)},
                    "execution": [
                        {
                            "attempt_idx": 0,
                            "replanned": False,
                            "detected_live_pose": {
                                "pos": [round(float(x), 4) for x in snap["init_pos"]],
                                "rpy_deg": snap["init_rpy_deg"],
                            },
                            "ticks": roll["ticks"][bi],
                        }
                    ],
                    "metrics": metrics,
                    "verdict": {"passed": passed, "primary_failure": primary, "reasons": reasons},
                }

    def _run_place_cases(
        self,
        executor: WarpBatchExecutor,
        synth: PhysicsGraspSynthesizer,
        cases: Sequence[StressCase],
        phys_snaps: Dict[int, Dict[str, Any]],
        plans: Dict[int, ConfigPlanBundle],
        records_out: Dict[str, Dict[str, Any]],
    ) -> None:
        W = executor.W
        scene = executor.scene
        scratch = mujoco.MjData(scene.model)
        use_probe = bool(getattr(self, "eggroll_ckpt", None))
        for st in range(0, len(cases), W):
            chunk = cases[st : st + W]
            snaps = [phys_snaps[c.phys_idx] for c in chunk]
            ctrls_a = []
            spans_a = []
            for c in chunk:
                ca, sa = build_pick_ctrl(scene, plans[c.phys_idx].auto_pick_plan, with_contact_probe=use_probe)
                ctrls_a.append(ca)
                spans_a.append(sa)
            roll_a = executor.rollout_trajectory_batch(snaps, ctrls_a, spans_a, return_brain_ctx=use_probe)

            # Plan gentle Place from live lifted Warp end-state per world
            stage_b_indices: List[int] = []
            stage_b_qpos: List[np.ndarray] = []
            stage_b_qvel: List[np.ndarray] = []
            stage_b_ctrls: List[np.ndarray] = []
            stage_b_spans: List[List[Tuple[str, int, int]]] = []
            place_plans: Dict[int, Optional[PlacePlan]] = {}

            for bi, c in enumerate(chunk):
                pb = plans[c.phys_idx]
                auto_p = pb.auto_pick_plan
                if (
                    auto_p is not None
                    and auto_p.success
                    and float(roll_a["pick_peak_lift_m"][bi]) >= 0.055
                    and float(roll_a["final_lift_m"][bi]) >= 0.045
                ):
                    # Apply exact phys_idx model constants before plan_place
                    scene.model.body_mass[:] = phys_snaps[c.phys_idx]["body_mass"]
                    scene.model.body_inertia[:] = phys_snaps[c.phys_idx]["body_inertia"]
                    scene.model.geom_friction[:] = phys_snaps[c.phys_idx]["geom_friction"]
                    mujoco.mj_setConst(scene.model, scratch)
                    scratch.qpos[:] = roll_a["end_qpos"][bi]
                    scratch.qvel[:] = roll_a["end_qvel"][bi]
                    mujoco.mj_forward(scene.model, scratch)
                    pp = synth.plan_place(
                        scratch,
                        scene.target_body_name,
                        np.array(c.interaction.place_xyz, dtype=np.float64),
                        auto_p.q_hand_grasp,
                        release_q_hand=auto_p.q_hand_pre,
                    )
                    place_plans[bi] = pp
                    start_arm = roll_a["end_qpos"][bi][scene.arm_joint_qpos_idx]
                    cb, sb = build_place_stage_b_ctrl(scene, start_arm, pp)
                    stage_b_indices.append(bi)
                    stage_b_qpos.append(roll_a["end_qpos"][bi])
                    stage_b_qvel.append(roll_a["end_qvel"][bi])
                    stage_b_ctrls.append(cb)
                    stage_b_spans.append(sb)
                else:
                    place_plans[bi] = None

            roll_b = None
            b_lookup: Dict[int, int] = {bi: idx for idx, bi in enumerate(stage_b_indices)}
            if stage_b_indices:
                snaps_b = [snaps[bi] for bi in stage_b_indices]
                stage_b_ctx = (
                    _slice_and_pad_brain_ctx(
                        roll_a["end_brain_ctx"], stage_b_indices, len(stage_b_indices), executor.device
                    )
                    if (use_probe and roll_a.get("end_brain_ctx") is not None)
                    else None
                )
                roll_b = executor.rollout_trajectory_batch(
                    snaps_b,
                    stage_b_ctrls,
                    stage_b_spans,
                    qpos_overrides=stage_b_qpos,
                    qvel_overrides=stage_b_qvel,
                    initial_brain_ctx=stage_b_ctx,
                )

            for bi, c in enumerate(chunk):
                pb = plans[c.phys_idx]
                snap = phys_snaps[c.phys_idx]
                pp = place_plans[bi]
                if bi in b_lookup and roll_b is not None:
                    rj = b_lookup[bi]
                    xy_err = float(np.linalg.norm(roll_b["final_pos"][rj, :2] - np.array(c.interaction.place_xyz[:2])))
                    metrics = _extract_metrics_from_rollout(
                        c, snap, {"plan_success": bool(pp and pp.success)}, roll_b, rj, place_xy_err_m=xy_err
                    )
                    metrics["pick_peak_lift_m"] = float(roll_a["pick_peak_lift_m"][bi])
                    metrics["min_wrist_cam_clear_m"] = min(
                        float(roll_a["min_wrist_cam_clear_m"][bi]), float(roll_b["min_wrist_cam_clear_m"][rj])
                    )
                    metrics["min_arm_clear_m"] = min(float(roll_a["min_arm_clear_m"][bi]), float(roll_b["min_arm_clear_m"][rj]))
                    metrics["max_arm_skin_N"] = max(float(roll_a["max_arm_skin_N"][bi]), float(roll_b["max_arm_skin_N"][rj]))
                    metrics["max_clutter_disp_m"] = max(
                        float(roll_a["max_clutter_disp_m"][bi]), float(roll_b["max_clutter_disp_m"][rj])
                    )
                    metrics["danger_sc_count"] = int(roll_a["danger_sc_count"][bi] + roll_b["danger_sc_count"][rj])
                    metrics["has_nan"] = bool(roll_a["has_nan"][bi] or roll_b["has_nan"][rj])
                    ticks_all = roll_a["ticks"][bi] + roll_b["ticks"][rj]
                else:
                    metrics = _extract_metrics_from_rollout(
                        c, snap, {"plan_success": bool(pb.auto_pick_plan and pb.auto_pick_plan.success)}, roll_a, bi, place_xy_err_m=9.9
                    )
                    ticks_all = roll_a["ticks"][bi]

                passed, reasons, primary = evaluate_strict_verdict(c, metrics)
                records_out[c.test_id] = {
                    "test_id": c.test_id,
                    "global_idx": c.global_idx,
                    "config": _record_config_dict(c, snap, eggroll_ckpt=getattr(self, "eggroll_ckpt", None)),
                    "initial_state": {
                        "settled_pos": [round(float(x), 4) for x in snap["init_pos"]],
                        "settled_rpy_deg": snap["init_rpy_deg"],
                        "clutter_active": snap["clutter_active"],
                    },
                    "selection": {
                        **pb.auto_pick_meta,
                        "place_target_xyz": list(c.interaction.place_xyz or ()),
                        "place_plan_success": bool(pp and pp.success),
                        "planning_ms": round(pb.planning_ms_total, 2),
                    },
                    "execution": [{"attempt_idx": 0, "replanned": False, "detected_live_pose": None, "ticks": ticks_all}],
                    "metrics": metrics,
                    "verdict": {"passed": passed, "primary_failure": primary, "reasons": reasons},
                }

    def _run_regrasp_cases(
        self,
        executor: WarpBatchExecutor,
        synth: PhysicsGraspSynthesizer,
        cases: Sequence[StressCase],
        phys_snaps: Dict[int, Dict[str, Any]],
        plans: Dict[int, ConfigPlanBundle],
        records_out: Dict[str, Dict[str, Any]],
    ) -> None:
        """Executes Multi-Regrasp (up to 3 attempts) with live perturbation, pose detection & replanning."""
        W = executor.W
        scene = executor.scene
        scratch = mujoco.MjData(scene.model)
        use_probe = bool(getattr(self, "eggroll_ckpt", None))
        for st in range(0, len(cases), W):
            chunk = cases[st : st + W]
            snaps0 = [phys_snaps[c.phys_idx] for c in chunk]

            # Attempt 0 setup
            att_logs: List[List[Dict[str, Any]]] = [[] for _ in chunk]
            ctrls0, spans0, qpos0, ip0, ir0 = [], [], [], [], []
            for bi, c in enumerate(chunk):
                snap = snaps0[bi]
                p0 = plans[c.phys_idx].auto_pick_plan
                ca, sa = build_pick_ctrl(scene, p0, with_contact_probe=use_probe)
                ctrls0.append(ca)
                spans0.append(sa)
                if c.interaction.regrasp_mode == "push_drift_regrasp":
                    # Unexpected lateral + yaw shift AFTER initial planning -> Attempt 0 uses stale plan
                    scene.model.body_mass[:] = snap["body_mass"]
                    scene.model.body_inertia[:] = snap["body_inertia"]
                    scene.model.geom_friction[:] = snap["geom_friction"]
                    mujoco.mj_setConst(scene.model, scratch)
                    qp, ip, ir, _ = _perturb_object_in_state(scene, snap["qpos"], c.mass_scale, c.friction_mu, 0.032, 0.040, 22.0)
                    qpos0.append(qp)
                    ip0.append(ip)
                    ir0.append(ir)
                else:
                    qpos0.append(snap["qpos"])
                    ip0.append(snap["init_pos"])
                    ir0.append(snap["init_rot"])

            roll = executor.rollout_trajectory_batch(
                snaps0, ctrls0, spans0, qpos_overrides=qpos0, obj_init_pos_override=ip0, obj_init_rot_override=ir0
            )
            best_metrics: List[Dict[str, Any]] = []
            att_used = [1] * len(chunk)
            pose_errs = [0.0] * len(chunk)
            for bi, c in enumerate(chunk):
                att_logs[bi].append(
                    {
                        "attempt_idx": 0,
                        "replanned": False,
                        "detected_live_pose": {"pos": [round(float(x), 4) for x in ip0[bi]]},
                        "ticks": roll["ticks"][bi],
                    }
                )
                best_metrics.append(
                    _extract_metrics_from_rollout(
                        c, snaps0[bi], plans[c.phys_idx].auto_pick_meta, roll, bi, attempts_used=1, pose_detect_err_m=0.0
                    )
                )

            # Attempt 1 (`auto` live replan) and Attempt 2 (`palm_power` escalation if needed)
            for att_idx, style_try in ((1, "auto"), (2, "palm_power")):
                need_idx: List[int] = []
                for bi, c in enumerate(chunk):
                    if att_idx == 1 and c.interaction.regrasp_mode == "slip_drop_regrasp":
                        need_idx.append(bi)
                    elif (
                        best_metrics[bi]["final_lift_m"] < 0.080
                        or best_metrics[bi]["hold_drop_m"] > 0.010
                        or best_metrics[bi]["danger_sc_count"] > 0
                    ):
                        need_idx.append(bi)
                if not need_idx:
                    break

                snaps_r, qpos_r, ip_r, ir_r, ctrls_r, spans_r = [], [], [], [], [], []
                sel_metas_r = []
                for bi in need_idx:
                    c = chunk[bi]
                    snap = snaps0[bi]
                    scene.model.body_mass[:] = snap["body_mass"]
                    scene.model.body_inertia[:] = snap["body_inertia"]
                    scene.model.geom_friction[:] = snap["geom_friction"]
                    mujoco.mj_setConst(scene.model, scratch)
                    dx = 0.042 if att_idx == 1 else 0.018
                    dy = -0.025 if att_idx == 1 else 0.020
                    qp, ip, ir, _ = _perturb_object_in_state(scene, snap["qpos"], c.mass_scale, c.friction_mu, dx, dy, 16.0)
                    scratch.qpos[:] = qp
                    scratch.qvel[:] = 0.0
                    mujoco.mj_forward(scene.model, scratch)
                    om_live = ObjectPhysicsModel.from_mujoco(scene.model, scratch, scene.target_body_name, table_z=TABLE_Z)
                    p_err = float(np.linalg.norm(om_live.com_world - scratch.xipos[scene.target_bid]))
                    pose_errs[bi] = p_err
                    p_re = synth.plan_pick(scratch, scene.target_body_name, verify_in_sim=True, top_k_verify=4, grasp_seed=0, grip_style=style_try)
                    cr, sr = build_pick_ctrl(scene, p_re if p_re.success else None, with_contact_probe=use_probe)
                    snaps_r.append(snap)
                    qpos_r.append(qp)
                    ip_r.append(ip)
                    ir_r.append(ir)
                    ctrls_r.append(cr)
                    spans_r.append(sr)
                    sel_metas_r.append({"plan_success": bool(p_re.success), "chosen_plan": _cand_summary_dict(p_re)})
                    att_used[bi] = att_idx + 1

                roll_r = executor.rollout_trajectory_batch(
                    snaps_r, ctrls_r, spans_r, qpos_overrides=qpos_r, obj_init_pos_override=ip_r, obj_init_rot_override=ir_r
                )
                for rj, bi in enumerate(need_idx):
                    c = chunk[bi]
                    att_logs[bi].append(
                        {
                            "attempt_idx": att_idx,
                            "replanned": True,
                            "detected_live_pose": {"pos": [round(float(x), 4) for x in ip_r[rj]], "style": style_try},
                            "ticks": roll_r["ticks"][rj],
                        }
                    )
                    best_metrics[bi] = _extract_metrics_from_rollout(
                        c,
                        snaps0[bi],
                        sel_metas_r[rj],
                        roll_r,
                        rj,
                        attempts_used=att_used[bi],
                        pose_detect_err_m=pose_errs[bi],
                    )

            for bi, c in enumerate(chunk):
                snap = snaps0[bi]
                m_final = best_metrics[bi]
                passed, reasons, primary = evaluate_strict_verdict(c, m_final)
                records_out[c.test_id] = {
                    "test_id": c.test_id,
                    "global_idx": c.global_idx,
                    "config": _record_config_dict(c, snap, eggroll_ckpt=getattr(self, "eggroll_ckpt", None)),
                    "initial_state": {
                        "settled_pos": [round(float(x), 4) for x in snap["init_pos"]],
                        "settled_rpy_deg": snap["init_rpy_deg"],
                        "clutter_active": snap["clutter_active"],
                    },
                    "selection": {**plans[c.phys_idx].auto_pick_meta, "planning_ms": round(plans[c.phys_idx].planning_ms_total, 2)},
                    "execution": att_logs[bi],
                    "metrics": m_final,
                    "verdict": {"passed": passed, "primary_failure": primary, "reasons": reasons},
                }

    def run_objects(
        self,
        objects: Sequence[str],
        max_per_object: Optional[int] = None,
        cpu_verify_failures: int = 0,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        completed_set = set(self.logger.completed_objects)
        tag = f"[{self.worker_tag}] " if self.worker_tag else ""

        for obj_name in objects:
            slug = OBJECT_SLUG_MAP[obj_name]
            if slug in completed_set:
                print(f"[StressHarness] {tag}Skipping already completed object shard: {slug}")
                continue

            t_obj = time.perf_counter()
            cases = iter_object_cases(obj_name, max_cases=max_per_object)
            if not cases:
                continue

            phys_ids = sorted({c.phys_idx for c in cases})
            first_case_per_phys: Dict[int, StressCase] = {}
            for c in cases:
                first_case_per_phys.setdefault(c.phys_idx, c)
            phys_chunks = [phys_ids[i : i + self.chunk_configs] for i in range(0, len(phys_ids), self.chunk_configs)]

            if not self.resume:
                for stale_p in glob.glob(os.path.join(self.chunks_dir, f"{slug}__c*.jsonl.*")):
                    os.remove(stale_p)

            scene: Optional[CanonicalScene] = None
            synth: Optional[PhysicsGraspSynthesizer] = None
            batched_ik: Optional[GPUBatchedArmIK] = None
            executor: Optional[WarpBatchExecutor] = None
            snap_data: Optional[mujoco.MjData] = None

            try:
                for chunk_idx, chunk_phys in enumerate(phys_chunks):
                    chunk_phys_set = set(chunk_phys)
                    chunk_cases = [c for c in cases if c.phys_idx in chunk_phys_set]
                    expected_ids = [c.test_id for c in chunk_cases]

                    if self.resume:
                        cached = load_verified_chunk(self.chunks_dir, slug, chunk_idx, expected_ids)
                        if cached is not None:
                            print(
                                f"[StressHarness] {tag}{slug:18s} chunk {chunk_idx + 1}/{len(phys_chunks)} RESUMED ({len(expected_ids)} tests)",
                                flush=True,
                            )
                            del cached
                            continue

                    if scene is None:
                        scene = build_object_canonical_scene(obj_name)
                        synth = PhysicsGraspSynthesizer(scene.model, table_z=TABLE_Z)
                        batched_ik = GPUBatchedArmIK(synth.robot_kin, cpu_planner=synth.planner)
                        executor = WarpBatchExecutor(
                            scene, synth, num_worlds=self.num_worlds, eggroll_ckpt=self.eggroll_ckpt
                        )
                        snap_data = mujoco.MjData(scene.model)

                    assert synth is not None and batched_ik is not None and executor is not None and snap_data is not None
                    t_chunk = time.perf_counter()
                    phys_snaps: Dict[int, Dict[str, Any]] = {}
                    plans: Dict[int, ConfigPlanBundle] = {}
                    for idx_in_c, p_i in enumerate(chunk_phys, start=1):
                        rep = first_case_per_phys[p_i]
                        c_seed = deterministic_clutter_seed(slug, p_i)
                        phys_snaps[p_i] = setup_physical_scene(
                            scene,
                            snap_data,
                            rep.mass_scale,
                            rep.friction_mu,
                            rep.roll_deg,
                            rep.pitch_deg,
                            rep.yaw_deg,
                            rep.spawn_xy,
                            rep.clutter_count,
                            c_seed,
                            settle=True,
                        )
                        plans[p_i] = plan_config_all_interactions(
                            scene, synth, batched_ik, snap_data, phys_snaps[p_i], rep.pose_label, inner_threads=self.inner_threads
                        )
                        done_p = chunk_idx * self.chunk_configs + idx_in_c
                        if done_p % 24 == 0 or done_p == len(phys_ids):
                            print(
                                f"[StressHarness] {tag}{slug:18s} planned {done_p}/{len(phys_ids)} configs ({100.0 * done_p / len(phys_ids):.0f}%) in {time.perf_counter() - t_obj:.1f}s",
                                flush=True,
                            )

                    pick_cases = [c for c in chunk_cases if c.family == "pick"]
                    push_cases = [c for c in chunk_cases if c.family == "push"]
                    place_cases = [c for c in chunk_cases if c.family == "place"]
                    regrasp_cases = [c for c in chunk_cases if c.family == "regrasp"]

                    chunk_records: Dict[str, Dict[str, Any]] = {}
                    if pick_cases:
                        c_seq, sp_list = [], []
                        use_probe = bool(self.eggroll_ckpt)
                        for c in pick_cases:
                            p = plans[c.phys_idx].pick_plans[(str(c.interaction.exact_mode_id), str(c.interaction.unused_posture))]
                            cq, sq = build_pick_ctrl(scene, p, with_contact_probe=use_probe)
                            c_seq.append(cq)
                            sp_list.append(sq)
                        self._run_family_batches(executor, pick_cases, phys_snaps, plans, c_seq, sp_list, chunk_records)

                    if push_cases:
                        c_seq, sp_list = [], []
                        for c in push_cases:
                            pk = (float(c.interaction.push_angle_deg), str(c.interaction.push_posture), float(c.interaction.push_distance_m))
                            cq, sq = build_push_ctrl(scene, plans[c.phys_idx].push_plans[pk])
                            c_seq.append(cq)
                            sp_list.append(sq)
                        self._run_family_batches(executor, push_cases, phys_snaps, plans, c_seq, sp_list, chunk_records)

                    if place_cases:
                        self._run_place_cases(executor, synth, place_cases, phys_snaps, plans, chunk_records)

                    if regrasp_cases:
                        self._run_regrasp_cases(executor, synth, regrasp_cases, phys_snaps, plans, chunk_records)

                    chunk_pass = sum(1 for c in chunk_cases if chunk_records[c.test_id]["verdict"]["passed"])
                    write_verified_chunk(
                        self.chunks_dir,
                        slug,
                        chunk_idx,
                        [chunk_records[c.test_id] for c in chunk_cases],
                        prefer_zstd=self.logger.prefer_zstd,
                        gcs_uri=self.logger.gcs_uri,
                    )
                    dt_chunk = time.perf_counter() - t_chunk
                    print(
                        f"[StressHarness] {tag}{slug:18s} chunk {chunk_idx + 1}/{len(phys_chunks)} SAVED ({len(chunk_cases)} tests, {chunk_pass}/{len(chunk_cases)} PASS) in {dt_chunk:.1f}s",
                        flush=True,
                    )
                    del phys_snaps, plans, chunk_records
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # Assemble verified chunks & stream shard strictly in canonical case order
                obj_records: Dict[str, Dict[str, Any]] = {}
                for chunk_idx, chunk_phys in enumerate(phys_chunks):
                    chunk_phys_set = set(chunk_phys)
                    expected_ids = [c.test_id for c in cases if c.phys_idx in chunk_phys_set]
                    loaded = load_verified_chunk(self.chunks_dir, slug, chunk_idx, expected_ids)
                    if loaded is None:
                        raise RuntimeError(f"Verified chunk {chunk_idx} missing or corrupt for {slug}")
                    obj_records.update(loaded)

                self.logger.start_object(slug)
                n_pass_obj = 0
                for c in cases:
                    rec = obj_records[c.test_id]
                    if rec["verdict"]["passed"]:
                        n_pass_obj += 1
                    self.logger.log_test(c, rec)
                self.logger.finish_object(slug)
                del obj_records

                for ci in range(len(phys_chunks)):
                    cp_f = find_chunk_file(self.chunks_dir, slug, ci)
                    if cp_f and os.path.exists(cp_f):
                        os.remove(cp_f)

                dt_obj = time.perf_counter() - t_obj
                print(
                    f"[StressHarness] {tag}{slug:18s}: {n_pass_obj:4d}/{len(cases):4d} PASS ({100.0 * n_pass_obj / len(cases):5.1f}%) in {dt_obj:5.1f}s",
                    flush=True,
                )
            finally:
                if executor is not None:
                    executor.close()
                if synth is not None:
                    synth.close()

        digest = self.logger.close()

        # 4. Post-sweep CPU MuJoCo + TactileSafetyShield parity spot-check
        if int(cpu_verify_failures) > 0:
            self._run_cpu_parity_spotcheck(int(cpu_verify_failures))

        dt_tot = time.perf_counter() - t_start
        print(f"[StressHarness] Sweep finished in {dt_tot:.1f}s -> {self.out_dir}")
        return digest

    def _run_cpu_parity_spotcheck(self, n_sample: int) -> Dict[str, Any]:
        return _run_cpu_parity_spotcheck_dir(
            self.out_dir, n_sample, gcs_uri=self.logger.gcs_uri, eggroll_ckpt=self.eggroll_ckpt
        )


def _run_cpu_parity_spotcheck_dir(
    out_dir: str,
    n_sample: int,
    gcs_uri: Optional[str] = None,
    eggroll_ckpt: Optional[str] = None,
) -> Dict[str, Any]:
    import csv
    import gzip
    from evaluation.stress_logger import _upload_file_to_gcs

    out_abs = os.path.abspath(out_dir)
    summary_csv = os.path.join(out_abs, "summary.csv.gz")
    if not os.path.exists(summary_csv):
        return {"num_verified": 0}
    fails, passes = [], []
    with gzip.open(summary_csv, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            is_p = str(row.get("passed", "0")) in ("1", "True", "true")
            if is_p:
                passes.append(row)
            else:
                fails.append(row)

    n_fail_q = min(len(fails), max(1, int(round(0.70 * n_sample))))
    n_pass_q = min(len(passes), max(0, n_sample - n_fail_q))
    step_f = max(1, len(fails) // max(1, n_fail_q))
    step_p = max(1, len(passes) // max(1, n_pass_q))
    chosen_rows = fails[::step_f][:n_fail_q] + passes[::step_p][:n_pass_q]
    if len(chosen_rows) < n_sample:
        seen = {r["test_id"] for r in chosen_rows}
        for r in fails + passes:
            if r["test_id"] not in seen:
                chosen_rows.append(r)
                seen.add(r["test_id"])
                if len(chosen_rows) >= n_sample:
                    break

    if not chosen_rows:
        return {"num_verified": 0}

    test_ids = sorted(r["test_id"] for r in chosen_rows)
    gpu_by_id = {r["test_id"]: r for r in chosen_rows}
    ram_workers = 4
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as mf:
            for ln in mf:
                if ln.startswith("MemAvailable:"):
                    avail_gb = float(ln.split()[1]) / (1024.0 * 1024.0)
                    ram_workers = max(1, int(avail_gb // 2.2))
                    break
    except Exception:
        pass
    max_w = max(1, min(len(test_ids), min(6, os.cpu_count() or 4), ram_workers))
    print(f"[CPU Parity] Verifying {len(test_ids)} cases across {max_w} CPU workers...", flush=True)
    with ProcessPoolExecutor(
        max_workers=max_w,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_cpu_worker,
    ) as pool:
        cpu_results = list(pool.map(_run_cpu_parity_case_entry, [(tid, eggroll_ckpt) for tid in test_ids]))

    agree = 0
    lift_diffs, cam_diffs = [], []
    items = []
    for cr in cpu_results:
        gr = gpu_by_id[cr["test_id"]]
        g_pass = str(gr["passed"]) in ("1", "True", "true")
        g_lift = float(gr.get("final_lift_m", 0.0))
        g_cam = float(gr.get("min_wrist_cam_clear_mm", 0.0))
        if g_pass == cr["cpu_passed"]:
            agree += 1
        lift_diffs.append(abs(g_lift - cr["cpu_final_lift_m"]) * 1000.0)
        cam_diffs.append(abs(g_cam - cr["cpu_min_cam_mm"]))
        items.append(
            {
                "test_id": cr["test_id"],
                "gpu_passed": g_pass,
                "gpu_primary": gr.get("primary_failure"),
                "cpu_passed": cr["cpu_passed"],
                "cpu_primary": cr["cpu_primary"],
                "gpu_lift_m": g_lift,
                "cpu_lift_m": round(cr["cpu_final_lift_m"], 5),
                "gpu_cam_mm": g_cam,
                "cpu_cam_mm": round(cr["cpu_min_cam_mm"], 2),
            }
        )

    report = {
        "num_verified": len(items),
        "verdict_agreement_rate": round(agree / max(1, len(items)), 4),
        "mean_abs_lift_diff_mm": round(float(np.mean(lift_diffs)), 2),
        "mean_abs_cam_diff_mm": round(float(np.mean(cam_diffs)), 2),
        "cases": items,
    }
    if eggroll_ckpt:
        report["eggroll_ckpt"] = os.path.basename(eggroll_ckpt)
    out_p = os.path.join(out_abs, "cpu_parity_report.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if gcs_uri:
        _upload_file_to_gcs(gcs_uri, out_p, "cpu_parity_report.json")
    print(
        f"[CPU Parity] Verified {report['num_verified']} cases | Agreement={100.0 * report['verdict_agreement_rate']:.1f}% | "
        f"Mean lift delta={report['mean_abs_lift_diff_mm']:.2f}mm | Mean cam delta={report['mean_abs_cam_diff_mm']:.2f}mm"
    )
    return report


HEAVY_FIRST_OBJECTS: Tuple[str, ...] = (
    "soda_can (mesh)",
    "chips_packet (mesh)",
    "dumbbell",
    "mug",
    "t_tool",
    "bottle",
)


def _object_worker_main(
    worker_idx: int,
    task_queue: Any,
    err_queue: Any,
    num_worlds: int,
    worker_dir: str,
    chunks_dir: str,
    chunk_configs: int,
    gcs_uri: Optional[str],
    max_per_object: Optional[int],
    resume: bool,
    eggroll_ckpt: Optional[str] = None,
) -> None:
    """Spawned worker process executing full object shards on its CUDA stream / MPS client."""
    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_k] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    try:
        while True:
            try:
                obj_name = task_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if obj_name is None:
                break
            harness = GPUStressHarness(
                num_worlds=num_worlds,
                out_dir=worker_dir,
                gcs_uri=gcs_uri,
                resume=resume,
                shard_only_gcs=True,
                inner_threads=1,
                worker_tag=f"w{worker_idx}",
                chunks_dir=chunks_dir,
                chunk_configs=chunk_configs,
                eggroll_ckpt=eggroll_ckpt,
            )
            harness.run_objects([str(obj_name)], max_per_object=max_per_object, cpu_verify_failures=0)
    except BaseException as exc:
        import traceback

        err_queue.put((worker_idx, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
        raise


def run_multi_worker_sweep(
    objects: Sequence[str],
    num_worlds: int,
    workers: int,
    out_dir: str,
    gcs_uri: Optional[str] = None,
    resume: bool = True,
    max_per_object: Optional[int] = None,
    cpu_verify_failures: int = 0,
    chunk_configs: int = 24,
    eggroll_ckpt: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs multiple parallel spawned GPU+CPU workers pulling objects dynamically
    heaviest-first from a shared queue, then merges shards atomically into `out_dir`.
    """
    import shutil

    t_start = time.perf_counter()
    out_abs = os.path.abspath(out_dir)
    os.makedirs(out_abs, exist_ok=True)
    workers_root = os.path.join(out_abs, "_workers")
    chunks_dir = os.path.join(out_abs, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    if resume and os.path.isdir(workers_root):
        prev_wdirs = sorted(glob.glob(os.path.join(workers_root, "w*")))
        if prev_wdirs:
            merge_worker_runs(out_abs, prev_wdirs, gcs_uri=gcs_uri, cleanup_workers=True)
    elif not resume:
        if os.path.isdir(workers_root):
            shutil.rmtree(workers_root, ignore_errors=True)
        if os.path.isdir(chunks_dir):
            shutil.rmtree(chunks_dir, ignore_errors=True)
            os.makedirs(chunks_dir, exist_ok=True)
        for reset_f in ("checkpoint.json", "failure_digest.json", "summary.csv.gz"):
            rp = os.path.join(out_abs, reset_f)
            if os.path.exists(rp):
                os.remove(rp)

    completed_slugs = set()
    cp_main = os.path.join(out_abs, "checkpoint.json")
    if resume and os.path.exists(cp_main):
        try:
            with open(cp_main, "r", encoding="utf-8") as f:
                completed_slugs = set(json.load(f).get("completed_objects", []))
        except Exception:
            completed_slugs = set()

    heavy_order = {name: i for i, name in enumerate(HEAVY_FIRST_OBJECTS)}
    ordered_objs = sorted(list(objects), key=lambda n: (heavy_order.get(n, len(HEAVY_FIRST_OBJECTS)), objects.index(n)))
    pending_objs = [o for o in ordered_objs if OBJECT_SLUG_MAP[o] not in completed_slugs]

    if pending_objs:
        n_workers = min(max(1, int(workers)), len(pending_objs))
        ctx = multiprocessing.get_context("spawn")
        task_queue = ctx.Queue()
        err_queue = ctx.Queue()
        for obj_name in pending_objs:
            task_queue.put(obj_name)
        for _ in range(n_workers):
            task_queue.put(None)

        os.makedirs(workers_root, exist_ok=True)
        worker_dirs = [os.path.join(workers_root, f"w{wi}") for wi in range(n_workers)]
        print(
            f"[StressHarness] Launching {n_workers} parallel workers (W={num_worlds}/worker, chunk={chunk_configs}) over {len(pending_objs)} pending objects: {[OBJECT_SLUG_MAP[o] for o in pending_objs]}",
            flush=True,
        )
        procs = []
        for wi in range(n_workers):
            p = ctx.Process(
                target=_object_worker_main,
                args=(
                    wi,
                    task_queue,
                    err_queue,
                    int(num_worlds),
                    worker_dirs[wi],
                    chunks_dir,
                    int(chunk_configs),
                    gcs_uri,
                    max_per_object,
                    True,
                    eggroll_ckpt,
                ),
            )
            p.start()
            procs.append(p)

        while True:
            if not err_queue.empty() or any(p.exitcode not in (None, 0) for p in procs):
                break
            if not any(p.is_alive() for p in procs):
                break
            time.sleep(2.0)

        bad_now = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode not in (None, 0)]
        if not err_queue.empty() or bad_now:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join(timeout=5.0)
        else:
            for p in procs:
                p.join()

        errors = []
        while not err_queue.empty():
            errors.append(err_queue.get())
        bad_codes = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode != 0]
        if errors or bad_codes:
            err_msg = "; ".join(f"w{wi}: {tb}" for wi, tb in errors) or f"exit codes {bad_codes}"
            raise RuntimeError(f"Multi-worker stress sweep failed (worker dirs preserved for resume): {err_msg}")

        digest = merge_worker_runs(out_abs, worker_dirs, gcs_uri=gcs_uri, cleanup_workers=True)
        try:
            if os.path.isdir(chunks_dir) and not os.listdir(chunks_dir):
                os.rmdir(chunks_dir)
        except OSError:
            pass
    else:
        digest = merge_worker_runs(out_abs, [], gcs_uri=gcs_uri, cleanup_workers=False)

    if int(cpu_verify_failures) > 0:
        _run_cpu_parity_spotcheck_dir(
            out_abs, int(cpu_verify_failures), gcs_uri=gcs_uri, eggroll_ckpt=eggroll_ckpt
        )

    dt_tot = time.perf_counter() - t_start
    print(f"[StressHarness] Multi-worker sweep finished in {dt_tot:.1f}s -> {out_abs}")
    return digest


def run_vram_probe() -> Dict[str, Any]:
    """Measures actual CUDA Warp VRAM across `W in (4, 8, 16)` (and `32` if possible) and projects A100 capacity."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for --vram-probe")
    scene = build_object_canonical_scene("dumbbell")
    synth = PhysicsGraspSynthesizer(scene.model, table_z=TABLE_Z)
    snap_data = mujoco.MjData(scene.model)
    snap = setup_physical_scene(scene, snap_data, 1.0, 0.8, 0.0, 0.0, 0.0, (0.23, 0.0), 1, 42, settle=True)
    probe_ws = [4, 8, 16]
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if total_vram_gb >= 6.5:
        probe_ws.append(32)

    measurements: List[Tuple[int, float]] = []
    try:
        for w in probe_ws:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                ex = WarpBatchExecutor(scene, synth, num_worlds=w)
                c = np.zeros((10, scene.model.nu), dtype=np.float32)
                c[:, scene.arm_act_ids] = FRANKA_HOME.astype(np.float32)
                spans = [("approach", 0, 9)]
                ex.rollout_trajectory_batch([snap] * w, [c] * w, [spans] * w)
                torch.cuda.synchronize()
                free_b, tot_b = torch.cuda.mem_get_info()
                used_mb = (tot_b - free_b) / (1024**2)
                measurements.append((w, round(used_mb, 1)))
                ex.close()
                del ex
            except Exception as exc:
                print(f"[VRAM Probe] W={w} stopped ({exc})")
                break
    finally:
        synth.close()

    xs = np.array([m[0] for m in measurements], dtype=np.float64)
    ys = np.array([m[1] for m in measurements], dtype=np.float64)
    if len(xs) >= 2:
        slope, intercept = np.polyfit(xs, ys, 1)
    else:
        slope, intercept = (ys[0] / max(1.0, xs[0]), 400.0) if len(xs) else (14.0, 500.0)
    proj_256 = float(intercept + slope * 256)
    proj_512 = float(intercept + slope * 512)
    print(f"[VRAM Probe] Device: {torch.cuda.get_device_name(0)} ({total_vram_gb:.1f} GB)")
    print(f"[VRAM Probe] Measured (W, MB): {measurements}")
    print(f"[VRAM Probe] Linear fit: base={intercept:.1f} MB + {slope:.2f} MB/world")
    print(f"[VRAM Probe] A100 80GB Projection: W=256 -> {proj_256 / 1024.0:.2f} GB, W=512 -> {proj_512 / 1024.0:.2f} GB")
    return {
        "device": torch.cuda.get_device_name(0),
        "measurements": measurements,
        "base_mb": round(float(intercept), 1),
        "mb_per_world": round(float(slope), 2),
        "projected_256_gb": round(proj_256 / 1024.0, 2),
        "projected_512_gb": round(proj_512 / 1024.0, 2),
    }


def _resolve_objects(arg: str) -> List[str]:
    if arg.strip().lower() == "all":
        return list(STRESS_OBJECTS)
    slug_map = {v: k for k, v in OBJECT_SLUG_MAP.items()}
    out: List[str] = []
    for tok in arg.split(","):
        t = tok.strip()
        if not t:
            continue
        if t in OBJECT_SLUG_MAP:
            out.append(t)
        elif t in slug_map:
            out.append(slug_map[t])
        else:
            raise ValueError(f"Unknown object selector {t!r}. Valid slugs: {list(slug_map.keys())}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Option-3 GPU MuJoCo-Warp Stress Sweep Harness (117,504 Cases)")
    parser.add_argument("--objects", type=str, default="all", help="'all' or comma-separated object names/slugs")
    parser.add_argument("--worlds", type=int, default=8, help="Parallel MuJoCo-Warp worlds per worker (e.g. 8 local, 256 A100)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes pulling object shards dynamically")
    parser.add_argument("--chunk-configs", type=int, default=24, help="Physical configs per intra-object checkpoint chunk")
    parser.add_argument("--max-per-object", type=int, default=None, help="Stratified cap per object (None = full 6,912)")
    parser.add_argument("--out-dir", type=str, default=os.path.join(REPO_ROOT, "evaluation", "stress_runs", "default"))
    parser.add_argument("--gcs-uri", type=str, default=None, help="Optional gs:// bucket prefix for per-shard sync")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.json skipping completed objects")
    parser.add_argument("--cpu-verify-failures", type=int, default=0, help="Post-sweep CPU MuJoCo parity sample count")
    parser.add_argument("--repro-test-id", type=str, default=None, help="Run GPU + CPU single-test repro by test_id")
    parser.add_argument("--vram-probe", action="store_true", help="Measure CUDA VRAM scaling and project A100 80GB fit")
    parser.add_argument("--eggroll-ckpt", type=str, default=None, help="Optional PhaseTactileNeuralEngine checkpoint path")
    args = parser.parse_args()

    if args.vram_probe:
        run_vram_probe()
        return

    eggroll_ckpt: Optional[str] = os.path.abspath(args.eggroll_ckpt) if args.eggroll_ckpt else None
    if eggroll_ckpt is not None:
        if not os.path.isfile(eggroll_ckpt):
            raise FileNotFoundError(f"EGGROLL checkpoint not found: {eggroll_ckpt}")
        print(f"[StressHarness] EGGROLL Neural Reflex ENABLED: {eggroll_ckpt}", flush=True)

    if args.repro_test_id:
        c = case_from_test_id(args.repro_test_id)
        cpu_res = run_cpu_parity_case(args.repro_test_id, eggroll_ckpt=eggroll_ckpt)
        sc = build_object_canonical_scene(c.object_name)
        sy = PhysicsGraspSynthesizer(sc.model, table_z=TABLE_Z)
        bi = GPUBatchedArmIK(sy.robot_kin, cpu_planner=sy.planner)
        ex = WarpBatchExecutor(sc, sy, num_worlds=2, eggroll_ckpt=eggroll_ckpt)
        md = mujoco.MjData(sc.model)
        try:
            snap = setup_physical_scene(
                sc, md, c.mass_scale, c.friction_mu, c.roll_deg, c.pitch_deg, c.yaw_deg, c.spawn_xy, c.clutter_count,
                deterministic_clutter_seed(c.object_slug, c.phys_idx), settle=True
            )
            pb = plan_config_all_interactions(sc, sy, bi, md, snap, c.pose_label)
            recs: Dict[str, Dict[str, Any]] = {}
            h_tmp = GPUStressHarness.__new__(GPUStressHarness)
            h_tmp.eggroll_ckpt = eggroll_ckpt
            if c.family == "pick":
                cq, sq = build_pick_ctrl(
                    sc,
                    pb.pick_plans[(str(c.interaction.exact_mode_id), str(c.interaction.unused_posture))],
                    with_contact_probe=bool(eggroll_ckpt),
                )
                h_tmp._run_family_batches(ex, [c], {c.phys_idx: snap}, {c.phys_idx: pb}, [cq], [sq], recs)
            elif c.family == "push":
                pk = (float(c.interaction.push_angle_deg), str(c.interaction.push_posture), float(c.interaction.push_distance_m))
                cq, sq = build_push_ctrl(sc, pb.push_plans[pk])
                h_tmp._run_family_batches(ex, [c], {c.phys_idx: snap}, {c.phys_idx: pb}, [cq], [sq], recs)
            elif c.family == "place":
                h_tmp._run_place_cases(ex, sy, [c], {c.phys_idx: snap}, {c.phys_idx: pb}, recs)
            else:
                h_tmp._run_regrasp_cases(ex, sy, [c], {c.phys_idx: snap}, {c.phys_idx: pb}, recs)
            print(json.dumps({"gpu": recs[c.test_id]["verdict"], "gpu_metrics": recs[c.test_id]["metrics"], "cpu": cpu_res}, indent=2))
        finally:
            ex.close()
            sy.close()
        return

    objs = _resolve_objects(args.objects)
    if int(args.workers) > 1:
        run_multi_worker_sweep(
            objects=objs,
            num_worlds=args.worlds,
            workers=int(args.workers),
            out_dir=args.out_dir,
            gcs_uri=args.gcs_uri,
            resume=args.resume,
            max_per_object=args.max_per_object,
            cpu_verify_failures=args.cpu_verify_failures,
            chunk_configs=int(args.chunk_configs),
            eggroll_ckpt=eggroll_ckpt,
        )
    else:
        harness = GPUStressHarness(
            num_worlds=args.worlds,
            out_dir=args.out_dir,
            gcs_uri=args.gcs_uri,
            resume=args.resume,
            chunk_configs=int(args.chunk_configs),
            eggroll_ckpt=eggroll_ckpt,
        )
        harness.run_objects(objs, max_per_object=args.max_per_object, cpu_verify_failures=args.cpu_verify_failures)


if __name__ == "__main__":
    main()
