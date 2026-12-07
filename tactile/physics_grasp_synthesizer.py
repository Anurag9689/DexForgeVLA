"""
General Physics-Driven Graspability, Wrench-Space & Manipulation Synthesizer
for Franka Emika Panda + 18-DoF Shadow Dexterous Hand.

Zero ML, zero object-name hardcoding:
  - Inspects ANY MuJoCo body (primitives, composites, meshes) via `ObjectPhysicsModel`.
  - Generates multi-topology candidate grasps aligned with real 3D sub-part axes &
    antipodal surface pairs (Bar/Handle Wrap, Side Barrel Wrap, Top Enveloping Cage,
    and Tabletop-Safe Precision Pinch).
  - Performs contact-adaptive Shadow Hand finger closing in scratch `MjData` to measure
    true 20-zone surface coverage, collision clearance, and actuator torque feasibility.
  - Scores every candidate with exact 6-DoF HiGHS LP gravity equilibrium, Q1 disturbance
    resistance, Coulomb friction cones, and CoM moment-arm minimization.
  - Optionally runs fast Top-K micro-sim lift verification in scratch `MjData`.
  - Also synthesizes gentle physics-grounded placement (`plan_place`) and Lynch & Mason
    limit-surface CoM-aligned anti-tipping pushes (`plan_push`).
"""

from dataclasses import dataclass
import logging
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple
import mujoco
import numpy as np
import torch

from diagnostics.verbose_logger import log_anomaly, log_event, log_exception
from tactile.gpu_batched_ik import GPUBatchedArmIK
from tactile.gpu_diff_grasp_optimizer import GPUDiffGraspOptimizer
from tactile.gpu_mjwarp_verifier import GPUMuJoCoWarpVerifier
from tactile.gpu_object_sdf import GPUSceneSDF, _eval_part_sdf
from tactile.gpu_robot_kinematics import ANCHOR_DIGIT_IDX_NP, DIGIT_NAMES, GPURobotKinematics, rot6d_to_mat
from tactile.grasp_manifold_sampler import sample_seeded_grasp_batch
from tactile.human_grasp_snapshots import (
    DEFAULT_SNAPSHOT_DIR,
    SnapshotLibrary,
    get_object_obb_frame,
    snap_hand_to_object_surface,
    snapshot_to_world_poses,
)
from tactile.keyframe_imitation_learner import KeyframeImitationLearner
from tactile.object_surface_model import ObjectPhysicsModel, SubPartInfo, _normalize
from tactile.procedural_motion_planner import ProceduralMotionPlanner
from tactile.tactile_sensor_suite import TACTILE_ZONE_SPECS, TactileSensorSuite
from tactile.wrench_space import GRAVITY_MPS2, PushQuality, WrenchQuality, WrenchSpaceAnalyzer
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER
from teleop.retargeting import apply_hand_18d_to_qpos
from training.procedural_grasp_planner import ProceduralGraspPlanner


# Hand anatomical actuator slices in 18D Shadow Hand action space
_FINGER_ACT_GROUPS = [
    [0, 1, 2, 3, 4],     # 0: Thumb
    [5, 6, 7],           # 1: Index (FF)
    [8, 9, 10],          # 2: Middle (MF)
    [11, 12, 13],        # 3: Ring (RF)
    [14, 15, 16, 17],    # 4: Little (LF)
]

# Tactile zone indices per digit (distal, middle, proximal) matching TACTILE_ZONE_SPECS[0..19]
_DIGIT_TACTILE_ZONES = [
    [0, 5, 10],   # Thumb
    [1, 6, 11],   # Index
    [2, 7, 12],   # Middle
    [3, 8, 13],   # Ring
    [4, 9, 14],   # Little
]

# Open preshape & full enveloping wrap targets in 18D
_HAND_OPEN_WRAP = np.array([
    -0.85, 0.42, 0.15, 0.42, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
], dtype=np.float64)

_HAND_FULL_WRAP = np.array([
    0.75, 1.20, 0.16, 0.65, 1.25,
    0.0, 1.30, 2.55,
    0.0, 1.30, 2.55,
    0.0, 1.30, 2.55,
    0.15, 0.0, 1.30, 2.55,
], dtype=np.float64)

_HAND_OPEN_PINCH = np.array([
    -0.65, 0.65, 0.15, 0.35, 0.0,
    -0.08, 0.15, 0.15,
    0.0, 0.15, 0.15,
    0.0, 0.05, 0.05,
    0.0, 0.0, 0.05, 0.05,
], dtype=np.float64)

_HAND_FULL_PINCH = np.array([
    0.82, 1.05, 0.18, 0.48, 0.95,
    -0.05, 0.95, 1.95,
    0.0, 0.95, 1.95,
    0.0, 0.35, 0.70,
    0.0, 0.0, 0.25, 0.50,
], dtype=np.float64)

# Push postures: flat finger ridge (boxes/planar) vs 3-finger cupped cradle (cylinders/spheres)
_HAND_PUSH_FLAT = np.array([
    -0.90, 0.25, 0.0, 0.0, 0.0,
    0.0, 0.22, 0.10,
    0.0, 0.22, 0.10,
    0.0, 0.22, 0.10,
    0.0, 0.0, 0.22, 0.10,
], dtype=np.float64)

_HAND_PUSH_TALL_FLAT = np.array([
    -0.95, 0.15, 0.0, -0.25, -0.15,
    0.0, 0.30, 0.36,
    0.0, 0.30, 0.36,
    0.0, 0.30, 0.36,
    0.0, 0.0, 0.30, 0.36,
], dtype=np.float64)

# Rigid curled-knuckle PIP bar for tall upright anti-tipping pushes (zero finger flex, zero table scrape)
_HAND_PUSH_FIST_FLAT = np.array([
    -0.85, 0.25, 0.0, -0.20, -0.10,
    0.0, 1.35, 2.20,
    0.0, 1.35, 2.20,
    0.0, 1.35, 2.20,
    0.0, 0.0, 1.35, 2.20,
], dtype=np.float64)

_HAND_PUSH_FIST_CUPPED = np.array([
    -0.85, 0.25, 0.0, -0.20, -0.10,
    -0.08, 1.32, 2.14,
    0.0, 1.36, 2.22,
    0.06, 1.36, 2.22,
    0.0, 0.08, 1.32, 2.14,
], dtype=np.float64)

_HAND_PUSH_CUPPED = np.array([
    0.35, 0.45, 0.10, 0.15, 0.15,
    -0.12, 0.48, 0.55,
    0.0, 0.35, 0.40,
    0.08, 0.48, 0.55,
    0.20, 0.12, 0.45, 0.50,
], dtype=np.float64)

_HAND_PLACE_RELEASE = np.array([
    -0.55, 0.45, -0.05, 0.05, 0.0,
    -0.10, -0.06, 0.05,
    0.0, -0.08, 0.05,
    0.06, -0.06, 0.05,
    0.0, 0.08, -0.05, 0.05,
], dtype=np.float64)


def build_palm_rotation(approach_dir: np.ndarray, knuckle_axis_hint: np.ndarray) -> np.ndarray:
    """
    Constructs a valid SO(3) rotation matrix (columns = +X_palm, +Y_palm, +Z_palm) for `rh_palm`:
      - `-Y_palm` points along `approach_dir` (palmar face points INTO object).
      - `+X_palm` aligns as closely as possible with `knuckle_axis_hint` (fingers curl around this axis).
      - `+Z_palm = +X_palm x +Y_palm` points toward extended fingertips.
    """
    a_hat = _normalize(np.asarray(approach_dir, dtype=np.float64))
    y_palm = -a_hat

    b = np.asarray(knuckle_axis_hint, dtype=np.float64)
    b_proj = b - float(np.dot(b, y_palm)) * y_palm
    if float(np.linalg.norm(b_proj)) < 1e-4:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(y_palm[2]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        b_proj = fallback - float(np.dot(fallback, y_palm)) * y_palm
    x_palm = _normalize(b_proj)
    z_palm = _normalize(np.cross(x_palm, y_palm))
    x_palm = _normalize(np.cross(y_palm, z_palm))
    return np.column_stack([x_palm, y_palm, z_palm])


def _rodrigues_align(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimum-angle SO(3) rotation matrix aligning unit vector `v_from` to `v_to`."""
    a = _normalize(np.asarray(v_from, dtype=np.float64))
    b = _normalize(np.asarray(v_to, dtype=np.float64))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-7:
        return np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    if s < 1e-7:
        perp = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(a[0]) < 0.85
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        axis = _normalize(np.cross(a, perp))
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s))


def _rot_about_axis(axis: np.ndarray, ang_rad: float) -> np.ndarray:
    """SO(3) Rodrigues rotation matrix around `axis` by `ang_rad` radians."""
    a = _normalize(np.asarray(axis, dtype=np.float64))
    c, s = math.cos(float(ang_rad)), math.sin(float(ang_rad))
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * k + (1.0 - c) * (k @ k)


def _roll_palm_up(r_base: np.ndarray, b_ax: np.ndarray) -> float:
    """Closed-form roll around horizontal unit axis `b_ax` bringing `+Y_palm` closest to world +Z."""
    y0 = r_base[:, 1]
    yp = y0 - float(np.dot(y0, b_ax)) * b_ax
    if float(np.linalg.norm(yp)) < 1e-4:
        return 0.0
    yp = _normalize(yp)
    zh = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return math.atan2(float(np.dot(np.cross(yp, zh), b_ax)), float(np.dot(yp, zh)))


@dataclass
class GraspPlan:
    """Complete physics-synthesized 25-DoF pick-and-lift plan."""

    success: bool
    topology: str
    part_name: str
    q_arm_pre: np.ndarray
    q_arm_grasp: np.ndarray
    q_arm_lift: np.ndarray
    q_hand_pre: np.ndarray
    q_hand_grasp: np.ndarray
    grip_force_scale: float
    palm_pos: np.ndarray
    palm_rot: np.ndarray
    wrench_quality: WrenchQuality
    coverage_zones: int
    coverage_score: float
    torque_feasible: bool
    total_score: float
    sim_verified: bool
    candidates_evaluated: int
    planning_ms: float
    target_grasp_point: np.ndarray
    grasp_seed: int = 0
    finger_subset: str = "power_palm_wrap"
    active_digits: Tuple[str, ...] = ("TH", "FF", "MF", "RF", "LF")
    engagement_level: str = "palm_power"
    unused_posture: str = "relaxed_extended"
    arm_transit_waypoints: Optional[np.ndarray] = None
    min_wrist_cam_clearance_m: float = 0.05
    grabability_result: Optional[object] = None
    grabability_metrics: Optional[object] = None
    wrap_angle_deg: float = 0.0
    opposition_angle_deg: float = 0.0
    is_closed_loop: bool = False
    field_canceled_pct: float = 0.0
    vf_field_type: str = ""
    vf_solver_name: str = ""
    vf_preset_name: str = ""
    keyframe_arm_waypoints: Optional[List[np.ndarray]] = None
    keyframe_hand_waypoints: Optional[List[np.ndarray]] = None
    keyframe_roles: Optional[List[str]] = None
    grasp_keyframe_idx: int = -1
    taught_insight_note: str = ""


@dataclass
class PlacePlan:
    """Physics-grounded gentle object placement plan."""

    success: bool
    q_arm_above: np.ndarray
    q_arm_place: np.ndarray
    q_arm_retreat: np.ndarray
    q_hand_hold: np.ndarray
    q_hand_release: np.ndarray
    object_bottom_offset_z: float


@dataclass
class PushPlan:
    """Lynch & Mason limit-surface & anti-tipping push plan."""

    success: bool
    q_arm_pre: np.ndarray
    q_arm_contact: np.ndarray
    q_arm_push_end: np.ndarray
    q_hand_push: np.ndarray
    push_contact_world: np.ndarray
    push_dir_xy: np.ndarray
    push_quality: PushQuality
    posture_type: str
    q_arm_retract: Optional[np.ndarray] = None
    q_arm_push_mid: Optional[np.ndarray] = None
    q_arm_low_back: Optional[np.ndarray] = None
    q_arm_retreat_back: Optional[np.ndarray] = None
    anti_tip_slow: bool = False


class PhysicsGraspSynthesizer:
    """
    Purely analytical + physics-verified manipulation synthesizer using the
    exact Franka Emika Panda + 18-DoF Shadow Dexterous Hand in MuJoCo.
    """

    _TORCH_WARMED: bool = False

    def __init__(self, model: mujoco.MjModel, table_z: float = 0.0125, eager_warp: bool = True):
        self.model = model
        self.table_z = float(table_z)
        self._scratch = mujoco.MjData(model)
        self.planner = ProceduralGraspPlanner(model)
        self.wrench_analyzer = WrenchSpaceAnalyzer(num_cone_sides=8, include_torsional=True)
        self.tactile_suite = TactileSensorSuite(model)

        self.palm_body_id = int(model.body("rh_palm").id)
        self.arm_joint_ids = np.array([model.joint(f"joint{i}").id for i in range(1, 8)], dtype=np.int32)
        self.arm_act_ids = np.array([model.actuator(f"actuator{i}").id for i in range(1, 8)], dtype=np.int32)

        hand_act_names = [
            "rh_A_THJ5", "rh_A_THJ4", "rh_A_THJ3", "rh_A_THJ2", "rh_A_THJ1",
            "rh_A_FFJ4", "rh_A_FFJ3", "rh_A_FFJ0",
            "rh_A_MFJ4", "rh_A_MFJ3", "rh_A_MFJ0",
            "rh_A_RFJ4", "rh_A_RFJ3", "rh_A_RFJ0",
            "rh_A_LFJ5", "rh_A_LFJ4", "rh_A_LFJ3", "rh_A_LFJ0",
        ]
        self.hand_act_ids = np.array([model.actuator(n).id for n in hand_act_names], dtype=np.int32)
        self.hand_qpos_idx = np.array(
            [int(model.jnt_qposadr[j]) for j in range(model.njnt) if model.joint(j).name.startswith("rh_")],
            dtype=np.int32,
        )
        self.hand_dof_idx = np.array(
            [int(model.jnt_dofadr[j]) for j in range(model.njnt) if model.joint(j).name.startswith("rh_")],
            dtype=np.int32,
        )
        self.hand_site_ids = self.tactile_suite.zone_site_ids[:20].copy()

        # Precompute static environment geom IDs (workbench & stand/bin) vs robot hand/arm geoms
        self.hand_body_ids = set(self.tactile_suite.hand_body_ids)
        self.arm_body_ids = set(self.tactile_suite.arm_body_ids)
        self.robot_body_ids = self.hand_body_ids | self.arm_body_ids | set(self.tactile_suite.stand_and_cam_body_ids)
        self.robot_geom_ids = {
            g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in (self.hand_body_ids | self.arm_body_ids)
        }
        self.hand_geom_ids = {
            g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in self.hand_body_ids
        }
        self.env_table_geom_ids = set()
        for g in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if gname.startswith("workbench") or gname.startswith("bin_") or gname == "floor":
                self.env_table_geom_ids.add(g)

        self._jacp = np.zeros((3, model.nv), dtype=np.float64)

        self.gpu_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.robot_kin = GPURobotKinematics(model, device=self.gpu_device)
        self.gpu_optimizer = GPUDiffGraspOptimizer(self.robot_kin)
        self.motion_planner = ProceduralMotionPlanner(model, self.robot_kin)
        self.warp_verifier = GPUMuJoCoWarpVerifier(model, self.robot_kin, self.tactile_suite, max_worlds=8)
        from grabability.vector_fields import ShadowSkeletonHand

        self.skel_hand = ShadowSkeletonHand(self.model, device=self.gpu_device, kin=self.robot_kin)
        self.vf_arm_ik = GPUBatchedArmIK(self.robot_kin, cpu_planner=self.planner)
        self.skel_hand._arm_ik = self.vf_arm_ik
        if eager_warp:
            self.warp_verifier._ensure_warp()
            if self.gpu_device.type == "cuda" and (not PhysicsGraspSynthesizer._TORCH_WARMED):
                try:
                    self._warmup_cuda_torch()
                except Exception as exc:
                    log_exception("planner.init", "CUDA_TORCH_WARMUP_FAILED", exc, level=logging.WARNING)
                PhysicsGraspSynthesizer._TORCH_WARMED = True

    def _warmup_cuda_torch(self) -> None:
        """Compile/warm PyTorch CUDA FK, eigh, cdist, topk, cross, bmm, einsum, and fused Adam once per process."""
        dev = self.gpu_device
        dt = self.robot_kin.dtype
        q_a = torch.zeros((4, 7), device=dev, dtype=dt, requires_grad=True)
        p_pos = torch.zeros((4, 3), device=dev, dtype=dt, requires_grad=True)
        p_rot = torch.eye(3, device=dev, dtype=dt).unsqueeze(0).expand(4, 3, 3).contiguous()
        q_h = torch.zeros((4, 18), device=dev, dtype=dt, requires_grad=True)
        opt = torch.optim.Adam([q_a, p_pos, q_h], lr=0.01, fused=True)
        pts = torch.rand((4, 32, 3), device=dev, dtype=dt)
        sym = torch.eye(6, device=dev, dtype=dt).unsqueeze(0).expand(4, 6, 6).contiguous()
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            arm_link_pos = self.robot_kin.forward_arm(q_a)[0]
            st = self.robot_kin.forward_hand_from_palm(p_pos, p_rot, q_h)
            dmat = torch.cdist(st.anchor_pos, pts)
            topd, _ = torch.topk(dmat, k=4, dim=-1, largest=False)
            eig = torch.linalg.eigh(sym)[0]
            crs = torch.cross(st.anchor_pos, st.anchor_nrm, dim=-1)
            gram = torch.bmm(crs, crs.transpose(1, 2))
            ein = torch.einsum("bij,bkj->bik", st.anchor_pos, st.anchor_nrm)
            loss = (
                (arm_link_pos.sum() * 0.0)
                + torch.relu(st.anchor_pos).square().sum()
                + topd.square().sum()
                + (eig.sum() + gram.sum() + ein.sum()) * 0.0
            )
            loss.backward()
            opt.step()
        p32 = torch.zeros((32, 3), device=dev, dtype=dt, requires_grad=True)
        r32 = (
            torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(32, 6)
            .clone()
            .detach()
            .requires_grad_(True)
        )
        u32 = torch.zeros((32, 18), device=dev, dtype=dt, requires_grad=True)
        lr_t = torch.tensor(0.01, device=dev, dtype=dt)
        opt32 = torch.optim.Adam([{"params": [p32, r32, u32], "lr": lr_t}], fused=True, capturable=True)
        cap_s = torch.cuda.Stream(device=dev)
        cap_s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(cap_s):
            opt32.zero_grad(set_to_none=False)
            R32 = rot6d_to_mat(r32)
            st32 = self.robot_kin.forward_hand_from_palm(p32, R32, self.robot_kin.u_to_q_hand(u32))
            (st32.anchor_pos.square().sum() + st32.hand_spheres.square().sum()).backward()
            opt32.step()
        torch.cuda.current_stream(dev).wait_stream(cap_s)
        g_warm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_warm):
            opt32.zero_grad(set_to_none=False)
            R32 = rot6d_to_mat(r32)
            st32 = self.robot_kin.forward_hand_from_palm(p32, R32, self.robot_kin.u_to_q_hand(u32))
            (st32.anchor_pos.square().sum() + st32.hand_spheres.square().sum()).backward()
            opt32.step()
        g_warm.replay()
        torch.cuda.synchronize(dev)

    def close(self) -> None:
        if getattr(self, "warp_verifier", None) is not None:
            self.warp_verifier.close()

    def _copy_sim_to_scratch(self, data: mujoco.MjData) -> None:
        self._scratch.qpos[:] = data.qpos[:]
        self._scratch.qvel[:] = data.qvel[:]
        self._scratch.ctrl[:] = data.ctrl[:]
        mujoco.mj_forward(self.model, self._scratch)

    def _set_scratch_pose(self, arm_7d: np.ndarray, hand_18d: np.ndarray, full_forward: bool = True) -> None:
        self._scratch.qpos[self.arm_joint_ids] = np.clip(arm_7d, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
        if len(self.hand_qpos_idx) > 0:
            self._scratch.qpos[self.hand_qpos_idx] = 0.0
            apply_hand_18d_to_qpos(self.model, self._scratch, hand_18d)
        if full_forward:
            mujoco.mj_forward(self.model, self._scratch)
        else:
            mujoco.mj_kinematics(self.model, self._scratch)

    def _get_other_object_obstructions(self, live_data: mujoco.MjData, target_body_id: int) -> List[Tuple[np.ndarray, float]]:
        """Collects (center_xyz, approx_radius) of other movable bodies on the table."""
        obstacles = []
        for bid in range(1, self.model.nbody):
            if bid == target_body_id or bid in self.robot_body_ids:
                continue
            # Check if movable free/joint body near table
            if int(self.model.body_jntnum[bid]) <= 0:
                continue
            pos = live_data.xpos[bid].copy()
            r = 0.045
            for g in range(self.model.ngeom):
                if int(self.model.geom_bodyid[g]) == bid:
                    r = max(r, float(self.model.geom_rbound[g]))
            obstacles.append((pos, r))
        return obstacles

    @staticmethod
    def _matches_topology_filter(topology: str, norm_filter: str) -> bool:
        if not norm_filter or norm_filter in ("auto", "all"):
            return True
        if norm_filter == "bar_top_wrap":
            return topology in ("bar_top_wrap", "bar_angled_wrap", "bar_top_wrap_flip") or topology.startswith("bar_")
        return topology == norm_filter or topology.startswith(norm_filter)

    def _generate_grasp_candidates(
        self,
        obj_model: ObjectPhysicsModel,
        obstacles: List[Tuple[np.ndarray, float]],
        allow_heavy_pinch: bool = False,
        topology_filter: Optional[str] = None,
    ) -> List[Dict[str, object]]:
        """
        Generates a focused, physically meaningful set of oriented Shadow Hand
        approach candidates from BOTH sub-part axes AND antipodal surface pairs.
        """
        candidates: List[Dict[str, object]] = []
        rob_base_xy = np.array([-0.305, -0.20], dtype=np.float64)
        obj_to_rob_xy = _normalize(rob_base_xy - obj_model.com_world[:2], fallback=np.array([-1.0, 0.0]))
        rob_to_obj_xy = -obj_to_rob_xy

        def _forearm_up_frame(b_hint: np.ndarray, back_tilt: float = 0.30) -> Tuple[np.ndarray, np.ndarray]:
            b_h = _normalize(
                np.array([b_hint[0], b_hint[1], 0.0], dtype=np.float64),
                fallback=np.array([-rob_to_obj_xy[1], rob_to_obj_xy[0], 0.0], dtype=np.float64),
            )
            z_h = _normalize(np.cross(b_h, np.array([0.0, 0.0, 1.0], dtype=np.float64)))
            if float(np.dot(z_h[:2], rob_to_obj_xy)) < 0.0:
                b_h = -b_h
                z_h = -z_h
            a_dir = _normalize(-float(back_tilt) * z_h + np.array([0.0, 0.0, -1.0], dtype=np.float64))
            return build_palm_rotation(a_dir, b_h), a_dir

        # Sort parts closest to CoM first so balanced central handles/bodies are always included
        sorted_parts = sorted(obj_model.sub_parts, key=lambda p: (p.dist_to_com, -float(p.is_slender_handle)))

        for part in sorted_parts:
            if part.grasp_width > 0.095:
                continue
            u = part.principal_axis
            if u[2] < 0.0:
                u = -u
            u_horiz = abs(float(u[2])) < 0.55

            target_pt = part.center_world.copy()
            # Ensure palm cavity stays cleanly above tabletop even for thin flat objects
            min_safe_z = self.table_z + 0.022 if (part.z_max - self.table_z) < 0.04 else (self.table_z + 0.026)
            target_pt[2] = max(float(target_pt[2]), min_safe_z)

            # 1. Bar / Horizontal Axis Wrap (dumbbell bar, lying cylinder, capsule, T-shaft)
            if u_horiz or part.is_slender_handle:
                R_bar1, a_bar1 = _forearm_up_frame(u, back_tilt=0.30)
                R_bar2, a_bar2 = _forearm_up_frame(u, back_tilt=0.48)
                approaches = [
                    ("bar_top_wrap", R_bar1, a_bar1, 0.18 if part.dist_to_com < 0.025 else 0.06),
                    ("bar_angled_wrap", R_bar2, a_bar2, 0.14 if part.dist_to_com < 0.025 else 0.04),
                ]
                u_h = _normalize(np.array([u[0], u[1], 0.0], dtype=np.float64), fallback=np.array([0.0, 1.0, 0.0], dtype=np.float64))
                perp_u = np.cross(u_h, np.array([0.0, 0.0, 1.0], dtype=np.float64))
                dot_perp = float(np.dot(perp_u[:2], rob_to_obj_xy))
                if abs(dot_perp) < 0.55:
                    b_primary = u_h if dot_perp >= 0.0 else -u_h
                    b_opp = -b_primary
                    z_opp = _normalize(np.cross(b_opp, np.array([0.0, 0.0, 1.0], dtype=np.float64)))
                    a_opp = _normalize(-0.45 * z_opp + np.array([0.0, 0.0, -1.0], dtype=np.float64))
                    approaches.append(
                        ("bar_top_wrap_flip", build_palm_rotation(a_opp, b_opp), a_opp, 0.12 if part.dist_to_com < 0.025 else 0.03)
                    )
                stand_z = max(0.12, float(obj_model.aabb_max[2] - target_pt[2]) + 0.07)
                local_cav = np.array([0.004, -0.034, 0.086], dtype=np.float64)
                for topo, R_p, a_dir, bonus in approaches:
                    palm_pos = target_pt - R_p @ local_cav
                    candidates.append({
                        "topology": topo,
                        "part_name": part.geom_name,
                        "target_pt": target_pt,
                        "palm_pos": palm_pos,
                        "palm_rot": R_p,
                        "standoff": np.array([0.0, 0.0, stand_z], dtype=np.float64) - 0.04 * a_dir,
                        "mode": "wrap",
                        "prior_bonus": bonus,
                    })

            # 2. Upright / Tall Side Barrel Wrap (bottles, mugs, upright cans, tall boxes)
            if (not u_horiz) and (part.z_max - self.table_z >= 0.055):
                base_ang = math.atan2(rob_to_obj_xy[1], rob_to_obj_xy[0])
                for deg_off, elev in [(0.0, -0.18), (-35.0, -0.18), (35.0, -0.18), (0.0, -0.45)]:
                    ang = base_ang + math.radians(deg_off)
                    a_dir = _normalize(np.array([math.cos(ang), math.sin(ang), elev]))
                    R_p = build_palm_rotation(a_dir, np.array([0.0, 0.0, 1.0]))
                    local_cav = np.array([0.004, -0.036, 0.090], dtype=np.float64)
                    side_target = target_pt.copy()
                    side_target[2] = max(obj_model.com_world[2], self.table_z + 0.038)
                    palm_pos = side_target - R_p @ local_cav
                    candidates.append({
                        "topology": "side_barrel_wrap",
                        "part_name": part.geom_name,
                        "target_pt": side_target,
                        "palm_pos": palm_pos,
                        "palm_rot": R_p,
                        "standoff": -0.12 * np.array([math.cos(ang), math.sin(ang), 0.0]) + np.array([0.0, 0.0, 0.05]),
                        "mode": "wrap",
                        "prior_bonus": 0.08 if deg_off == 0.0 else 0.04,
                    })

            # 3. Top Enveloping Wrap (boxes, spheres, upright cylinders/mugs/meshes)
            for yaw_off in (0.0, 35.0, -35.0, 70.0):
                b_ang = math.atan2(rob_to_obj_xy[1], rob_to_obj_xy[0]) + math.pi * 0.5 + math.radians(yaw_off)
                b_hint = np.array([math.cos(b_ang), math.sin(b_ang), 0.0], dtype=np.float64)
                R_p, _ = _forearm_up_frame(b_hint, back_tilt=0.30)
                local_cav = np.array([0.004, -0.036, 0.090], dtype=np.float64)
                top_pt = part.center_world.copy()
                top_pt[2] = max(part.center_world[2], self.table_z + 0.025)
                stand_z = max(0.12, float(obj_model.aabb_max[2] - top_pt[2]) + 0.08)
                candidates.append({
                    "topology": "top_envelop_wrap",
                    "part_name": part.geom_name,
                    "target_pt": top_pt,
                    "palm_pos": top_pt - R_p @ local_cav,
                    "palm_rot": R_p,
                    "standoff": np.array([0.0, 0.0, stand_z], dtype=np.float64),
                    "mode": "wrap",
                    "prior_bonus": 0.02 if part.dist_to_com < 0.025 else 0.0,
                })

            # 4. Precision / Edge Pinch (restricted to lightweight, thin/small items unless overridden)
            if (allow_heavy_pinch or obj_model.mass <= 0.14) and (
                allow_heavy_pinch or (part.z_max - self.table_z <= 0.045) or (part.grasp_width <= 0.025)
            ):
                pinch_axis = part.rot_world[:, int(np.argmin(part.extents[:2] if abs(u[2]) > 0.7 else part.extents))]
                if abs(float(pinch_axis[2])) > 0.8:
                    axes_xy = [part.rot_world[:, 0], part.rot_world[:, 1]]
                    horiz_ext = [part.extents[0], part.extents[1]]
                    pinch_axis = axes_xy[int(np.argmin(horiz_ext))]
                b_hint = _normalize(np.cross(np.array([0.0, 0.0, 1.0]), pinch_axis))
                R_p, _ = _forearm_up_frame(b_hint, back_tilt=0.38)
                local_pinch = np.array([0.014, -0.044, 0.132], dtype=np.float64)
                pinch_pt = part.center_world.copy()
                pinch_pt[2] = max(pinch_pt[2], self.table_z + 0.016)
                candidates.append({
                    "topology": "precision_pinch",
                    "part_name": part.geom_name,
                    "target_pt": pinch_pt,
                    "palm_pos": pinch_pt - R_p @ local_pinch,
                    "palm_rot": R_p,
                    "standoff": np.array([0.0, 0.0, 0.12]),
                    "mode": "pinch",
                    "prior_bonus": 0.05 if (part.z_max - self.table_z <= 0.032) else 0.0,
                })

        # Proven CoM top-wrap + reference-orientation candidates (ensure reachability even in far corners)
        b_com = np.array([-rob_to_obj_xy[1], rob_to_obj_xy[0], 0.0], dtype=np.float64)
        R_com, _ = _forearm_up_frame(b_com, back_tilt=0.32)
        com_pt = obj_model.com_world.copy()
        com_pt[2] = max(float(obj_model.aabb_max[2]) - 0.018, self.table_z + 0.028)
        com_stand_z = max(0.17, float(obj_model.aabb_max[2] - com_pt[2]) + 0.15)
        com_standoff = np.array([0.0, 0.0, com_stand_z], dtype=np.float64)
        candidates.append({
            "topology": "com_top_wrap",
            "part_name": sorted_parts[0].geom_name,
            "target_pt": com_pt,
            "palm_pos": com_pt - R_com @ np.array([0.004, -0.036, 0.090]),
            "palm_rot": R_com,
            "standoff": com_standoff.copy(),
            "mode": "wrap",
            "prior_bonus": 0.03,
        })
        R_ref = self.planner.ref_palm_mat.copy()
        candidates.append({
            "topology": "ref_top_wrap",
            "part_name": sorted_parts[0].geom_name,
            "target_pt": com_pt,
            "palm_pos": com_pt - R_ref @ np.array([0.004, -0.036, 0.090]),
            "palm_rot": R_ref,
            "standoff": com_standoff.copy(),
            "mode": "wrap",
            "prior_bonus": 0.05,
        })

        # 5. Surface-Driven Antipodal Pair Candidates (essential for arbitrary triangle meshes & composites)
        for pair in obj_model.sample_antipodal_pairs(max_pairs=8):
            mid = pair["midpoint"]
            ax = pair["axis"]
            if mid[2] < self.table_z + 0.014:
                continue
            # Approach orthogonal to antipodal axis with forearm raised clear of tabletop
            b_hint = _normalize(np.cross(np.array([0.0, 0.0, 1.0]), ax))
            R_p, _ = _forearm_up_frame(b_hint, back_tilt=0.30)
            local_cav = np.array([0.005, -0.036, 0.108], dtype=np.float64) if pair["width"] > 0.032 else np.array([0.014, -0.046, 0.140], dtype=np.float64)
            candidates.append({
                "topology": "antipodal_surface",
                "part_name": str(pair.get("part_name", "surface_pair")),
                "target_pt": mid,
                "palm_pos": mid - R_p @ local_cav,
                "palm_rot": R_p,
                "standoff": np.array([0.0, 0.0, 0.12]),
                "mode": "wrap" if pair["width"] > 0.032 else "pinch",
                "prior_bonus": 0.04,
            })

        # Fast geometric collision & CoM-proximity filtering to keep <= 18 strongest candidates
        filtered = []
        for c in candidates:
            ppos = c["palm_pos"]
            if ppos[2] < self.table_z + 0.022:
                continue
            blocked = False
            for obs_pos, obs_r in obstacles:
                if float(np.linalg.norm(ppos[:2] - obs_pos[:2])) < (obs_r + 0.030) and ppos[2] < (obs_pos[2] + 0.08):
                    blocked = True
                    break
            if blocked:
                continue
            com_dist = float(np.linalg.norm(c["target_pt"] - obj_model.com_world)) / obj_model.char_radius
            c["_pre_rank"] = c["prior_bonus"] - 0.55 * com_dist
            filtered.append(c)

        norm_filter = (topology_filter or "").strip().lower()
        if norm_filter and norm_filter not in ("auto", "all"):
            topo_filtered = [c for c in filtered if self._matches_topology_filter(str(c["topology"]), norm_filter)]
            if topo_filtered:
                filtered = topo_filtered

        filtered.sort(key=lambda x: x["_pre_rank"], reverse=True)
        selected = []
        seen_keys = set()
        for c in filtered:
            if c["topology"] in ("ref_top_wrap", "com_top_wrap"):
                selected.append(c)
                seen_keys.add((c["topology"], c["part_name"]))
        for c in filtered:
            if any(c is s for s in selected):
                continue
            key = (c["topology"], c["part_name"])
            if key not in seen_keys or len(selected) < 12:
                selected.append(c)
                seen_keys.add(key)
            if len(selected) >= 14:
                break
        return selected

    def _has_env_or_self_collision(self, target_body_id: int) -> Tuple[bool, bool]:
        """Checks (has_table_collision, has_dangerous_self_collision) across hand + arm on `self._scratch`."""
        table_col = False
        sc = self.tactile_suite.read(self._scratch).self_collision
        danger_sc = bool(sc.get("has_dangerous_self_collision", False))
        robot_check_ids = self.hand_body_ids | self.arm_body_ids
        for c_idx in range(self._scratch.ncon):
            con = self._scratch.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 < 0 or g2 < 0:
                continue
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            if (b1 in robot_check_ids and g2 in self.env_table_geom_ids) or (
                b2 in robot_check_ids and g1 in self.env_table_geom_ids
            ):
                if float(-con.dist) > 0.001:
                    table_col = True
                    break
        return table_col, danger_sc

    def _hand_clutter_clearance(self, scene_sdf: GPUSceneSDF) -> float:
        """Minimum signed clearance (m) between hand collision spheres on `_scratch` and active clutter."""
        if not scene_sdf.clutter_parts or len(self.robot_kin._hand_col_mj_bids_np) == 0:
            return 1.0
        bp = self._scratch.xpos[self.robot_kin._hand_col_mj_bids_np]
        br = self._scratch.xmat[self.robot_kin._hand_col_mj_bids_np].reshape(-1, 3, 3)
        h_pts_np = (bp + np.einsum("kij,kj->ki", br, self.robot_kin._hand_col_local_np)).astype(np.float32)
        if hasattr(scene_sdf, "clutter_sdf_np"):
            return float(np.min(scene_sdf.clutter_sdf_np(h_pts_np) - self.robot_kin._hand_col_rad_np))
        with torch.no_grad():
            h_t = torch.from_numpy(h_pts_np).to(self.robot_kin.device).unsqueeze(0)
            min_c = torch.full((1, h_t.shape[1]), 10.0, dtype=self.robot_kin.dtype, device=self.robot_kin.device)
            for cp in scene_sdf.clutter_parts:
                c_sdf, _ = _eval_part_sdf(cp, h_t)
                min_c = torch.minimum(min_c, c_sdf)
            return float(torch.min(min_c.squeeze(0) - self.robot_kin.hand_col_rad).item())

    def _contact_adaptive_close(
        self,
        q_arm_grasp: np.ndarray,
        obj_model: ObjectPhysicsModel,
        mode: str = "wrap",
        num_steps: int = 7,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Incrementally closes all 5 Shadow Hand digits in scratch `MjData`, halting each
        digit when its distal/middle tactile sites contact `obj_model` (`sdf <= 0.0025 m`
        once `frac >= 0.45`; tabletop clearance is verified separately by
        `_has_env_or_self_collision` and `_verify_candidate_in_micro_sim`).

        Returns:
            q_hand_pre, q_hand_contact, active_pts, active_normals_in, active_mus, active_site_ids
        """
        q_open = (_HAND_OPEN_PINCH if mode == "pinch" else _HAND_OPEN_WRAP).copy()
        q_target = (_HAND_FULL_PINCH if mode == "pinch" else _HAND_FULL_WRAP).copy()
        q_cur = q_open.copy()
        digit_locked = [False] * 5

        for step_i in range(1, num_steps + 1):
            frac = step_i / float(num_steps)
            for d_idx, act_slice in enumerate(_FINGER_ACT_GROUPS):
                if not digit_locked[d_idx]:
                    q_cur[act_slice] = (1.0 - frac) * q_open[act_slice] + frac * q_target[act_slice]

            self._set_scratch_pose(q_arm_grasp, q_cur, full_forward=False)
            site_pts = self._scratch.site_xpos[self.hand_site_ids].copy()
            sdfs, _, _ = obj_model.sdf_and_normal(site_pts)

            for d_idx, z_indices in enumerate(_DIGIT_TACTILE_ZONES):
                if digit_locked[d_idx]:
                    continue
                # Check ONLY distal + middle pads (`z_indices[:2]`) after partial closure (`frac >= 0.45`)
                # so neither proximal contact nor the mid-curl fingertip sweep arc freezes fingers open.
                d_sdfs = sdfs[z_indices[:2]]
                if frac >= 0.45 and float(np.min(d_sdfs)) <= 0.0025:
                    digit_locked[d_idx] = True

        # Final forward pass to inspect all 20 hand tactile sites against object surface
        self._set_scratch_pose(q_arm_grasp, q_cur, full_forward=True)
        site_pts = self._scratch.site_xpos[self.hand_site_ids].copy()
        sdfs, n_outs, obj_mus = obj_model.sdf_and_normal(site_pts)

        active_mask = sdfs <= 0.012
        active_indices = np.where(active_mask)[0]
        if len(active_indices) == 0:
            # Fallback to 2 closest zones if slightly shy of contact threshold
            active_indices = np.argsort(sdfs)[:2]

        # Project contact points slightly onto object surface & orient normal inward
        act_pts = site_pts[active_indices] - sdfs[active_indices, None] * n_outs[active_indices]
        act_n_in = -n_outs[active_indices]
        # Geometric mean of object friction & Shadow Hand rubber pad friction (conservative slip safety)
        pad_mus = np.where(active_indices < 15, 1.6, 1.0)
        act_mus = np.sqrt(np.maximum(obj_mus[active_indices], 0.05) * pad_mus)
        act_sids = self.hand_site_ids[active_indices]

        return q_open, q_cur, act_pts, act_n_in, act_mus, active_indices, act_sids

    def _compute_coverage_and_torques(
        self,
        active_indices: np.ndarray,
        act_pts: np.ndarray,
        act_sids: np.ndarray,
        act_n_in: np.ndarray,
        wq: WrenchQuality,
        com_world: np.ndarray,
    ) -> Tuple[float, bool]:
        """Measures 20-zone surface coverage score + Shadow Hand motor torque feasibility."""
        if len(active_indices) == 0:
            return 0.0, False

        zone_frac = min(1.0, len(active_indices) / 8.0)
        digits_hit = set()
        for zi in active_indices:
            if zi < 15:
                digits_hit.add(int(zi) % 5)
        digit_frac = len(digits_hit) / 5.0
        has_thumb = 0 in digits_hit
        num_fingers = len(digits_hit - {0})
        opp_bonus = 1.0 if (has_thumb and num_fingers >= 2) else (0.5 if (has_thumb and num_fingers >= 1) else 0.0)
        palm_hit = 1.0 if np.any(active_indices >= 15) else 0.0

        # Spatial spread of contact centroid relative to CoM
        cov_score = float(np.clip(0.35 * zone_frac + 0.30 * digit_frac + 0.25 * opp_bonus + 0.10 * palm_hit, 0.0, 1.0))

        # Check joint torque limits via Jacobian transpose: tau_q = sum J_hand_i^T * f_i
        torque_ok = True
        if wq.gravity_feasible and len(wq.per_contact_normal_N) == len(act_sids) and len(self.hand_dof_idx) > 0:
            tau_accum = np.zeros(len(self.hand_dof_idx), dtype=np.float64)
            for idx_c, sid in enumerate(act_sids):
                mujoco.mj_jacSite(self.model, self._scratch, self._jacp, None, int(sid))
                f_vec = wq.per_contact_normal_N[idx_c] * act_n_in[idx_c]
                tau_accum += self._jacp[:, self.hand_dof_idx].T @ f_vec
            # Shadow Hand position actuators carry 30-40 N force caps (~2.8 N*m effective joint torque)
            if float(np.max(np.abs(tau_accum))) > 3.2:
                torque_ok = False

        return cov_score, torque_ok

    def _calibrate_grip_overshoot(
        self,
        q_hand_contact: np.ndarray,
        mode: str,
        wq: WrenchQuality,
        mean_mu_obj: float,
        mass: float,
        override_scale: Optional[float] = None,
    ) -> Tuple[np.ndarray, float]:
        """Scales finger curl overshoot past contact proportional to required LP force & slipperiness."""
        q_target = _HAND_FULL_PINCH if mode == "pinch" else _HAND_FULL_WRAP
        if override_scale is not None:
            scale = float(np.clip(override_scale, 0.05, 1.0))
        else:
            base_scale = 0.50 + 0.18 * (1.0 - min(1.0, mean_mu_obj / 1.2)) + 0.25 * min(1.0, mass / 0.35)
            if wq.gravity_feasible and np.isfinite(wq.min_total_normal_force_N):
                base_scale = max(base_scale, min(0.92, 0.48 + 0.045 * wq.min_total_normal_force_N))
            scale = float(np.clip(base_scale, 0.45, 0.95))
        q_grasp = q_hand_contact + scale * np.maximum(q_target - q_hand_contact, 0.0)
        q_grasp = np.clip(q_grasp, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
        return q_grasp, scale

    def _verify_candidate_in_micro_sim(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        q_arm_pre: np.ndarray,
        q_arm_grasp: np.ndarray,
        q_arm_lift: np.ndarray,
        q_hand_pre: np.ndarray,
        q_hand_grasp: np.ndarray,
        obj_init_z: float,
    ) -> Tuple[bool, float]:
        """
        Tests top-ranked candidate physically inside private scratch `MjData`
        across descent, closure, lift, and hold while enforcing continuous self-collision
        and arm-skin force parity with `TactileSafetyShield`.
        """
        self._copy_sim_to_scratch(live_data)
        self._set_scratch_pose(q_arm_pre, q_hand_pre, full_forward=True)
        self._scratch.qvel[self.arm_joint_ids] = 0.0
        self._scratch.qvel[self.hand_dof_idx] = 0.0
        self._scratch.ctrl[self.arm_act_ids] = q_arm_pre
        self._scratch.ctrl[self.hand_act_ids] = q_hand_pre
        mujoco.mj_forward(self.model, self._scratch)

        any_danger_sc = False
        max_arm_skin_N = 0.0

        def _sample_safety() -> bool:
            nonlocal any_danger_sc, max_arm_skin_N
            obs = self.tactile_suite.read(self._scratch)
            if obs.self_collision.get("has_dangerous_self_collision", False):
                any_danger_sc = True
            max_arm_skin_N = max(max_arm_skin_N, float(np.max(obs.zones[20:27, 3])))
            return bool(any_danger_sc or (max_arm_skin_N > 25.0))

        if _sample_safety():
            return False, 0.0

        # Phase 0: Smooth descent q_arm_pre -> q_arm_grasp
        for i in range(10):
            a = (i + 1) / 10.0
            self._scratch.ctrl[self.arm_act_ids] = (1.0 - a) * q_arm_pre + a * q_arm_grasp
            self._scratch.ctrl[self.hand_act_ids] = q_hand_pre
            for _ in range(8):
                mujoco.mj_step(self.model, self._scratch)
            if _sample_safety():
                return False, 0.0

        # Phase 1: Close hand gently onto object
        for i in range(12):
            a = (i + 1) / 12.0
            self._scratch.ctrl[self.arm_act_ids] = q_arm_grasp
            self._scratch.ctrl[self.hand_act_ids] = (1.0 - a) * q_hand_pre + a * q_hand_grasp
            for _ in range(8):
                mujoco.mj_step(self.model, self._scratch)
            if _sample_safety():
                return False, 0.0

        # Phase 2: Lift smoothly & hold
        bid = int(self.model.body(body_name).id)
        for i in range(14):
            a = (i + 1) / 14.0
            self._scratch.ctrl[self.arm_act_ids] = (1.0 - a) * q_arm_grasp + a * q_arm_lift
            self._scratch.ctrl[self.hand_act_ids] = q_hand_grasp
            for _ in range(8):
                mujoco.mj_step(self.model, self._scratch)
            if _sample_safety():
                return False, 0.0

        for i in range(5):
            self._scratch.ctrl[self.arm_act_ids] = q_arm_lift
            self._scratch.ctrl[self.hand_act_ids] = q_hand_grasp
            for _ in range(8):
                mujoco.mj_step(self.model, self._scratch)
            if _sample_safety():
                return False, 0.0

        _sample_safety()
        final_z = float(self._scratch.xpos[bid, 2])
        lift_m = final_z - obj_init_z
        ok = (lift_m >= 0.070) and (not any_danger_sc) and (max_arm_skin_N <= 25.0)
        return ok, lift_m

    def _score_grasp_candidate(
        self,
        wq: WrenchQuality,
        cov_score: float,
        torque_ok: bool,
        com_bal: float,
        clear_score: float,
        kin_comfort: float,
        prior_bonus: float,
        engagement_level: str,
        local_width: float,
        obj_model: ObjectPhysicsModel,
        mean_mu_obj: float,
        style_norm: str,
        com_dist_norm: float = 0.0,
        local_len: float = 0.06,
        is_compact_round: bool = False,
        has_thumb: bool = True,
    ) -> float:
        """Scores a grasp candidate using pure 6-DoF wrench mechanics + physics parsimony."""
        if wq.gravity_feasible and torque_ok:
            score = (
                0.24 * wq.q1_score
                + 0.24 * wq.gravity_margin
                + 0.20 * cov_score
                + 0.20 * com_bal
                + 0.07 * clear_score
                + 0.05 * kin_comfort
                + float(prior_bonus)
                - 0.12 * float(com_dist_norm)
            )
            if float(wq.com_torque_ratio) > 0.38:
                score -= 0.30 * (float(wq.com_torque_ratio) - 0.38)
            if style_norm == "auto":
                if not has_thumb:
                    score -= 0.22
                obj_h = float(obj_model.aabb_max[2] - self.table_z)
                eff_f_need = obj_model.mass * 11.8 / max(mean_mu_obj, 0.15)
                is_thin_light = (local_width <= 0.036) and (obj_model.mass <= 0.10) and (eff_f_need <= 9.0)
                is_heavy_wide_slippery = (obj_model.mass >= 0.14) or (local_width >= 0.040) or (eff_f_need > 9.5)
                if is_thin_light and not is_heavy_wide_slippery:
                    if is_compact_round and local_width <= 0.034:
                        if engagement_level == "2f_pinch":
                            score += 0.18
                        elif engagement_level == "4f_5f_precision":
                            score += 0.14
                        elif engagement_level == "3f_tripod":
                            score += 0.06
                        elif engagement_level == "palm_power":
                            score -= 0.18
                    elif is_compact_round:
                        if engagement_level == "3f_tripod":
                            score += 0.16
                        elif engagement_level == "2f_pinch":
                            score += 0.12
                        elif engagement_level == "4f_5f_precision":
                            score += 0.08
                        elif engagement_level == "palm_power":
                            score -= 0.18
                    elif obj_h > 0.042:
                        if engagement_level == "3f_tripod":
                            score += 0.18
                        elif engagement_level == "4f_5f_precision":
                            score += 0.10
                        elif engagement_level == "2f_pinch":
                            score += 0.06
                        elif engagement_level == "palm_power":
                            score -= 0.18
                    else:
                        if engagement_level == "2f_pinch":
                            score += 0.16
                        elif engagement_level == "3f_tripod":
                            score += 0.12
                        elif engagement_level == "4f_5f_precision":
                            score += 0.03
                        elif engagement_level == "palm_power":
                            score -= 0.18
                elif is_heavy_wide_slippery:
                    if local_width < 0.036:
                        if engagement_level == "palm_power":
                            if has_thumb and float(wq.com_torque_ratio) <= 0.42:
                                score += 0.18
                        elif engagement_level == "4f_5f_precision":
                            score += 0.10
                        elif engagement_level == "3f_tripod":
                            score -= 0.12 if float(wq.com_torque_ratio) > 0.25 else 0.04
                        elif engagement_level == "2f_pinch":
                            score -= 0.25
                    else:
                        if engagement_level == "4f_5f_precision":
                            score += 0.16
                        elif engagement_level == "palm_power":
                            if has_thumb and float(wq.com_torque_ratio) <= 0.42:
                                score += 0.16 if eff_f_need > 22.0 else 0.10
                        elif engagement_level == "3f_tripod":
                            score -= 0.12 if float(wq.com_torque_ratio) > 0.25 else 0.04
                        elif engagement_level == "2f_pinch":
                            score -= 0.25
                if engagement_level == "4f_5f_precision" and (not is_compact_round) and float(local_len) < 0.044:
                    score -= 0.14
        else:
            score = -1.0 + 0.35 * cov_score + 0.30 * com_bal + 0.20 * clear_score
        return float(score)

    def _solve_safe_lift_ik(
        self,
        palm_pos: np.ndarray,
        palm_rot: np.ndarray,
        q_grasp: np.ndarray,
        q_h_grasp: np.ndarray,
        obj_body_id: int,
        scene_sdf: GPUSceneSDF,
        preferred_dz: float = 0.17,
    ) -> Optional[np.ndarray]:
        """Solves a collision-free lift IK pose that avoids arm/stand self-collision and wrist-cam hits."""
        cands: List[np.ndarray] = []
        for dz, seeds in (
            (float(preferred_dz), [q_grasp]),
            (0.14, [q_grasp]),
            (float(preferred_dz), [self.planner.FRANKA_HOME]),
        ):
            q_l, _, _, lp_err, _ = self.planner.solve_oriented_grasp_ik(
                palm_pos + np.array([0.0, 0.0, dz], dtype=np.float64),
                palm_rot,
                standoff_vec=np.zeros(3),
                seed_qs=seeds,
                pos_tol=0.015,
                rot_tol=0.35,
                max_iters=35,
            )
            if lp_err <= 0.045:
                cands.append(q_l)
        cands.append(
            np.clip(0.60 * q_grasp + 0.40 * self.planner.FRANKA_HOME, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
        )
        for q_cand in cands:
            self._set_scratch_pose(q_cand, q_h_grasp, full_forward=True)
            _, s_col = self._has_env_or_self_collision(obj_body_id)
            clrs = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
            if (not s_col) and (clrs["min_wrist_cam_clear_m"] >= 0.016) and (clrs["min_arm_clear_m"] >= 0.010):
                return q_cand
        return None

    @staticmethod
    def _build_vf_hand_pre_and_grasp(
        q_open_seed: np.ndarray,
        q_contact: np.ndarray,
        active_digits: Tuple[int, ...],
        unused_posture: str,
        force_scale: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Builds pre-grasp aperture & scaled squeeze-close 18-DoF Shadow Hand postures."""
        j3_by_digit: Dict[int, int] = {1: 6, 2: 9, 3: 12, 4: 16}
        j0_by_digit: Dict[int, int] = {1: 7, 2: 10, 3: 13, 4: 17}
        qh_arr = np.asarray(q_contact, dtype=np.float64).copy()
        q_open = np.asarray(q_open_seed, dtype=np.float64).copy()
        pre_delta = np.zeros(18, dtype=np.float64)
        squeeze_delta = np.zeros(18, dtype=np.float64)
        s_mult = 0.45 + 0.85 * float(force_scale)

        if 0 in active_digits:
            pre_delta[1] = -0.12
            if qh_arr[3] > 0.02:
                pre_delta[3] = -0.18
            if qh_arr[4] > 0.02:
                pre_delta[4] = -0.18
            squeeze_delta[0] = 0.16 * s_mult
            squeeze_delta[1] = 0.24 * s_mult
            squeeze_delta[3] = 0.30 * s_mult
            squeeze_delta[4] = 0.36 * s_mult

        for d in active_digits:
            if d not in j3_by_digit:
                continue
            j3, j0 = j3_by_digit[d], j0_by_digit[d]
            if qh_arr[j3] > 0.02:
                pre_delta[j3] = -0.22
            if qh_arr[j0] > 0.05:
                pre_delta[j0] = -0.35
            squeeze_delta[j3] = 0.38 * s_mult
            squeeze_delta[j0] = 0.72 * s_mult

        q_pre_h = 0.20 * q_open + 0.80 * (qh_arr + pre_delta)
        q_close_h = qh_arr + squeeze_delta

        curled = (unused_posture or "relaxed_extended").strip().lower() == "curled_tucked"
        for q_vec in (q_pre_h, q_close_h):
            if 2 not in active_digits:
                q_vec[8:11] = np.array([0.0, 1.35, 2.20] if curled else [-0.10, -0.22, 0.0], dtype=np.float64)
            if 3 not in active_digits:
                q_vec[11:14] = np.array([0.0, 1.35, 2.20] if curled else [-0.10, -0.22, 0.0], dtype=np.float64)
            if 4 not in active_digits:
                q_vec[14:18] = np.array([0.0, 0.0, 1.35, 2.20] if curled else [0.0, -0.15, -0.22, 0.0], dtype=np.float64)

        return (
            np.clip(q_pre_h, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER),
            np.clip(q_close_h, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER),
        )

    @staticmethod
    def _measure_horizontal_rod_geometry(
        obj_model: ObjectPhysicsModel,
        table_z: float,
    ) -> Tuple[bool, np.ndarray, float, float]:
        """Pure-geometry detector for ultra-thin horizontal slender rods resting on the tabletop."""
        obj_h = float(obj_model.aabb_max[2] - float(table_z))
        ext = np.sort(obj_model.aabb_max - obj_model.aabb_min)
        p_xy = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        l_along = float(ext[2])
        w_perp = float(ext[1])

        pts = obj_model.surface_pts
        if pts is not None and len(pts) >= 6:
            pts_xy = np.asarray(pts[:, :2], dtype=np.float64)
            centered = pts_xy - np.mean(pts_xy, axis=0, keepdims=True)
            cov = centered.T @ centered
            eigvals, eigvecs = np.linalg.eigh(cov)
            ax2 = eigvecs[:, int(np.argmax(eigvals))]
            ax_len = float(np.linalg.norm(ax2))
            if ax_len > 1e-6:
                ax2 = ax2 / ax_len
                perp2 = np.array([-ax2[1], ax2[0]], dtype=np.float64)
                proj_along = pts_xy @ ax2
                proj_perp = pts_xy @ perp2
                l_along = float(np.max(proj_along) - np.min(proj_along))
                w_perp = float(np.max(proj_perp) - np.min(proj_perp))
                p_xy = np.array([ax2[0], ax2[1], 0.0], dtype=np.float64)

        is_thin_rod = bool(
            (obj_h < 0.020)
            and (w_perp <= 0.024)
            and (l_along >= 2.2 * max(w_perp, obj_h, 1e-4))
        )
        return is_thin_rod, p_xy, l_along, w_perp

    def _evaluate_pinch_pose_variants(
        self,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        pose_specs: List[Tuple[np.ndarray, np.ndarray]],
        q_open: np.ndarray,
        close_variants: Sequence[Tuple[str, np.ndarray, Tuple[str, ...], str, np.ndarray, float]],
        standoff_vec: np.ndarray,
        mean_mu_obj: float,
        unused_norm: str,
        topology_name: str,
        preferred_lift_dz: float = 0.17,
        base_score: float = 0.78,
        max_candidates: int = 12,
    ) -> List[Dict[str, object]]:
        """Shared batch IK + clearance + skeleton wrench evaluator for tabletop pinch/sheet primitives."""
        if not pose_specs:
            return []
        has_clutter = bool(scene_sdf.clutter_parts)
        p_batch = np.stack([ps[0] for ps in pose_specs], axis=0)
        R_batch = np.stack([ps[1] for ps in pose_specs], axis=0)
        with torch.no_grad():
            gpu_qs_t, _, _, _ = self.vf_arm_ik.solve_pose_batch(
                p_batch,
                R_batch,
                max_iters=36,
                pos_tol=0.008,
                rot_tol=0.14,
                cpu_fallback=False,
            )
            gpu_qs = gpu_qs_t.detach().cpu().numpy().astype(np.float64)

        max_poses = max(6, (max_candidates + 1) // 2)
        q_close_lift = close_variants[0][1]
        pose_cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        for idx, (p_palm, R_palm) in enumerate(pose_specs):
            seed_list = [gpu_qs[idx], self.planner.FRANKA_HOME] if gpu_qs is not None else [self.planner.FRANKA_HOME]
            qg, qp, _, pe, re = self.planner.solve_oriented_grasp_ik(
                p_palm,
                R_palm,
                standoff_vec=standoff_vec,
                seed_qs=seed_list,
                pos_tol=0.005,
                rot_tol=0.10,
                max_iters=50,
            )
            if pe > 0.015 or re > 0.25:
                continue
            ql = self._solve_safe_lift_ik(
                p_palm,
                R_palm,
                qg,
                q_close_lift,
                obj_model.body_id,
                scene_sdf,
                preferred_dz=preferred_lift_dz,
            )
            if ql is None:
                continue

            self._set_scratch_pose(qp, q_open, full_forward=True)
            tc_p, sc_p = self._has_env_or_self_collision(obj_model.body_id)
            clrs_p = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
            if tc_p or sc_p or clrs_p["min_wrist_cam_clear_m"] < 0.015 or clrs_p["min_arm_clear_m"] < 0.008:
                continue
            if has_clutter and self._hand_clutter_clearance(scene_sdf) < 0.004:
                continue

            self._set_scratch_pose(qg, q_open, full_forward=True)
            _, sc_g = self._has_env_or_self_collision(obj_model.body_id)
            clrs_g = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
            if sc_g or clrs_g["min_wrist_cam_clear_m"] < 0.015 or clrs_g["min_arm_clear_m"] < 0.008:
                continue
            if has_clutter and self._hand_clutter_clearance(scene_sdf) < 0.004:
                continue

            min_cam = float(min(clrs_g["min_wrist_cam_clear_m"], clrs_p["min_wrist_cam_clear_m"]))
            pose_cache.append((p_palm, R_palm, qp, qg, ql, min_cam, float(pe)))
            if len(pose_cache) >= max_poses:
                break

        evals: List[Dict[str, object]] = []
        for q_lbl, qc_v, act_digits, subset_nm, act_idx, f_scale in close_variants:
            act_mus = np.full(len(act_idx), max(mean_mu_obj, 0.25), dtype=np.float64)
            eng_lvl = "3f_tripod" if len(act_digits) == 3 else "4f_5f_precision"
            for p_palm, R_palm, qp, qg, ql, min_cam, pe in pose_cache:
                if len(evals) >= max_candidates:
                    break
                with torch.no_grad():
                    st_c = self.skel_hand.forward_skeleton(
                        torch.tensor(p_palm, dtype=self.skel_hand.dtype, device=self.gpu_device).view(1, 3),
                        torch.tensor(R_palm, dtype=self.skel_hand.dtype, device=self.gpu_device).view(1, 3, 3),
                        torch.tensor(qc_v, dtype=self.skel_hand.dtype, device=self.gpu_device).view(1, 18),
                    )
                    ap_np = st_c.anchor_pos[0].detach().cpu().numpy().astype(np.float64)
                    an_np = st_c.anchor_nrm[0].detach().cpu().numpy().astype(np.float64)
                act_pts = ap_np[act_idx]
                act_n_in = an_np[act_idx]
                wq = self.wrench_analyzer.evaluate_grasp(
                    contact_pts=act_pts,
                    contact_normals_in=act_n_in,
                    contact_mus=act_mus,
                    mass=obj_model.mass,
                    com_world=obj_model.com_world,
                    char_radius=obj_model.char_radius,
                    compute_q1=True,
                )
                c_mean = np.mean(act_pts, axis=0)
                nearest_sp = min(obj_model.sub_parts, key=lambda sp: float(np.linalg.norm(sp.center_world - c_mean)))
                score = float(base_score) + 0.16 * float(wq.q1_score) - 2.0 * pe + (0.04 if q_lbl == close_variants[0][0] else 0.0)
                evals.append({
                    "topology": topology_name,
                    "part_name": nearest_sp.geom_name,
                    "target_pt": c_mean,
                    "palm_pos": p_palm.copy(),
                    "palm_rot": R_palm.copy(),
                    "q_pre": qp.copy(),
                    "q_grasp": qg.copy(),
                    "q_lift": ql.copy(),
                    "q_h_pre": q_open.copy(),
                    "q_h_grasp": qc_v.copy(),
                    "force_scale": float(f_scale),
                    "wq": wq,
                    "cov_zones": len(act_idx),
                    "cov_score": 0.78,
                    "torque_ok": bool(wq.gravity_feasible),
                    "score": float(score),
                    "sim_verified": False,
                    "two_sided_hold": False,
                    "hold_opp_angle_deg": 0.0,
                    "finger_subset": subset_nm,
                    "active_digits": act_digits,
                    "engagement_level": eng_lvl,
                    "unused_posture": unused_norm,
                    "min_cam_clear": min_cam,
                    "arm_transit_waypoints": None,
                })
        return evals

    def _plan_thin_rod_tripod_candidates(
        self,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        body_name: str,
        p_ax_xy: np.ndarray,
        mean_mu_obj: float,
        unused_norm: str,
        max_candidates: int = 12,
    ) -> List[Dict[str, object]]:
        """
        Generates 36-deg wrist-up TH+FF+MF tripod pinch candidates compensated
        for `rh_thdistal` vs `rh_ffdistal`/`rh_mfdistal` length & thickness (+4.5 mm height / lateral offset)
        with tabletop floor protection on ultra-thin (`< 10 mm`) utensils/cables.
        """
        _ = unused_norm  # RF/LF stay tucked at 36° wrist-up pitch to keep unused digits clear of the tabletop
        pitch_rad = math.radians(36.0)
        mid_loc = np.array([0.022, -0.0475, 0.1235], dtype=np.float64)
        q_open = np.clip(
            np.array(
                [1.019, 0.946, 0.089, 0.019, -0.195, 0.0, -0.055, 2.262, 0.0, -0.021, 2.355, 0.0, 1.450, 1.600, 0.001, 0.0, 1.450, 1.600],
                dtype=np.float64,
            ),
            SHADOW_ACT_LOWER,
            SHADOW_ACT_UPPER,
        )
        q_close_std = np.clip(
            np.array(
                [1.025, 0.940, 0.001, 0.168, -0.117, 0.0, 0.237, 2.275, 0.0, 0.290, 2.338, 0.0, 1.450, 1.600, 0.001, 0.0, 1.450, 1.600],
                dtype=np.float64,
            ),
            SHADOW_ACT_LOWER,
            SHADOW_ACT_UPPER,
        )
        q_close_p25 = np.clip(
            np.array(
                [1.0835, 0.889, 0.050, 0.2725, -0.35175, 0.0, 0.341, 2.2935, 0.0, 0.4025, 2.346, 0.0, 1.450, 1.600, 0.001, 0.0, 1.450, 1.600],
                dtype=np.float64,
            ),
            SHADOW_ACT_LOWER,
            SHADOW_ACT_UPPER,
        )
        q_close_tight = np.clip(
            np.array(
                [1.120, 0.920, 0.080, 0.330, -0.380, 0.0, 0.420, 2.380, 0.0, 0.480, 2.420, 0.0, 1.450, 1.600, 0.001, 0.0, 1.450, 1.600],
                dtype=np.float64,
            ),
            SHADOW_ACT_LOWER,
            SHADOW_ACT_UPPER,
        )

        obj_h = float(obj_model.aabb_max[2] - float(self.table_z))
        is_ultra_flat = obj_h < 0.010
        act_idx = np.array([20, 21, 22], dtype=np.int64)
        close_variants = (
            [
                ("tight", q_close_tight, ("TH", "FF", "MF"), "tripod_3_th_ff_mf", act_idx, 0.95),
                ("p25", q_close_p25, ("TH", "FF", "MF"), "tripod_3_th_ff_mf", act_idx, 0.90),
            ]
            if is_ultra_flat
            else [
                ("p25", q_close_p25, ("TH", "FF", "MF"), "tripod_3_th_ff_mf", act_idx, 0.90),
                ("std", q_close_std, ("TH", "FF", "MF"), "tripod_3_th_ff_mf", act_idx, 0.75),
            ]
        )
        offsets = (
            [(2.0, 0.0), (4.0, 0.0), (2.0, -3.0), (1.0, 0.0), (3.0, 0.0), (1.0, 3.0)]
            if is_ultra_flat
            else [(-1.0, -3.0), (1.0, -3.0), (1.0, 0.0), (3.0, 0.0), (-1.0, 0.0), (1.0, 3.0)]
        )
        p_ax = _normalize(np.array([p_ax_xy[0], p_ax_xy[1], 0.0], dtype=np.float64))
        com = obj_model.com_world.copy()
        z_min_floor = float(self.table_z) + 0.0055

        up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pose_specs: List[Tuple[np.ndarray, np.ndarray]] = []
        for yaw_off_deg in (0.0, 15.0, -15.0):
            yr = math.radians(yaw_off_deg)
            cy, sy_ = math.cos(yr), math.sin(yr)
            ax_rot = _normalize(np.array([cy * p_ax[0] - sy_ * p_ax[1], sy_ * p_ax[0] + cy * p_ax[1], 0.0], dtype=np.float64))
            for sgn in (1.0, -1.0):
                x_p = sgn * ax_rot
                z_h = _normalize(np.cross(x_p, up_world))
                z_p = math.cos(pitch_rad) * z_h - math.sin(pitch_rad) * up_world
                y_p = math.sin(pitch_rad) * z_h + math.cos(pitch_rad) * up_world
                R_palm = np.column_stack([x_p, y_p, z_p])
                for dz_mm, dlat_mm in offsets:
                    tgt_z = float(com[2]) + dz_mm * 0.001
                    if is_ultra_flat:
                        tgt_z = max(tgt_z, z_min_floor)
                    tgt = np.array([float(com[0]), float(com[1]), tgt_z], dtype=np.float64) + (dlat_mm * 0.001) * z_h
                    p_palm = tgt - R_palm @ mid_loc
                    pose_specs.append((p_palm, R_palm))

        evals = self._evaluate_pinch_pose_variants(
            obj_model=obj_model,
            scene_sdf=scene_sdf,
            pose_specs=pose_specs,
            q_open=q_open,
            close_variants=close_variants,
            standoff_vec=np.array([0.0, 0.0, 0.035], dtype=np.float64),
            mean_mu_obj=mean_mu_obj,
            unused_norm=unused_norm,
            topology_name="thin_rod_tripod",
            preferred_lift_dz=0.17,
            base_score=0.78,
            max_candidates=max_candidates,
        )
        log_event(
            "planner.pick",
            "thin_rod_tripod_generated",
            f"Generated {len(evals)} coplanar tripod candidates for thin horizontal rod '{body_name}' (mu={mean_mu_obj:.2f})",
            level=logging.DEBUG,
            body_name=body_name,
            n_eval=len(evals),
        )
        return evals

    def _plan_flat_sheet_pinch_candidates(
        self,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        body_name: str,
        mean_mu_obj: float,
        unused_norm: str,
        max_candidates: int = 12,
    ) -> List[Dict[str, object]]:
        """
        Generates wide-open -> tight-pinch-gather tabletop candidates for flat
        deformable `<flexcomp>` cloth sheets, caps, and wide thin objects.
        """
        _ = unused_norm
        pitch_rad = math.radians(36.0)
        mid_loc = np.array([0.022, -0.0475, 0.1235], dtype=np.float64)
        q_open_wide = np.clip(
            np.array(
                [0.920, 0.850, 0.050, 0.010, -0.220, 0.0, -0.220, 1.950, 0.0, -0.220, 2.020, 0.0, 0.0, -0.220, 2.020, 0.0, 1.450, 1.600],
                dtype=np.float64,
            ),
            SHADOW_ACT_LOWER,
            SHADOW_ACT_UPPER,
        )
        q_close_tight = np.clip(
            np.array(
                [1.120, 0.920, 0.080, 0.330, -0.380, 0.0, 0.420, 2.380, 0.0, 0.480, 2.420, 0.0, 1.450, 1.600, 0.001, 0.0, 1.450, 1.600],
                dtype=np.float64,
            ),
            SHADOW_ACT_LOWER,
            SHADOW_ACT_UPPER,
        )
        q_close_4f = np.clip(
            np.array(
                [1.120, 0.920, 0.080, 0.330, -0.380, 0.0, 0.420, 2.380, 0.0, 0.480, 2.420, 0.0, 0.450, 2.380, 0.0, 0.0, 1.450, 1.600],
                dtype=np.float64,
            ),
            SHADOW_ACT_LOWER,
            SHADOW_ACT_UPPER,
        )

        pts = obj_model.surface_pts
        com = obj_model.com_world.copy()
        ax_xy = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        span_along = float(obj_model.aabb_max[0] - obj_model.aabb_min[0])
        if pts is not None and len(pts) >= 6:
            pts_xy = np.asarray(pts[:, :2], dtype=np.float64)
            centered = pts_xy - np.mean(pts_xy, axis=0, keepdims=True)
            eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
            v_long = eigvecs[:, int(np.argmax(eigvals))]
            vn = float(np.linalg.norm(v_long))
            if vn > 1e-6:
                v_long = v_long / vn
                ax_xy = np.array([v_long[0], v_long[1], 0.0], dtype=np.float64)
                proj = pts_xy @ v_long
                span_along = float(np.max(proj) - np.min(proj))

        step_off = float(min(0.055, 0.30 * max(span_along, 0.04)))
        anchors = [
            np.array([com[0], com[1], 0.0], dtype=np.float64),
            np.array([com[0], com[1], 0.0], dtype=np.float64) + step_off * ax_xy,
            np.array([com[0], com[1], 0.0], dtype=np.float64) - step_off * ax_xy,
        ]
        up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pose_specs: List[Tuple[np.ndarray, np.ndarray]] = []
        for anc in anchors:
            for sgn in (1.0, -1.0):
                x_p = sgn * ax_xy
                z_h = _normalize(np.cross(x_p, up_world))
                z_p = math.cos(pitch_rad) * z_h - math.sin(pitch_rad) * up_world
                y_p = math.sin(pitch_rad) * z_h + math.cos(pitch_rad) * up_world
                R_palm = np.column_stack([x_p, y_p, z_p])
                for z_tgt in (float(self.table_z) + 0.0065, float(self.table_z) + 0.0090):
                    tgt = np.array([float(anc[0]), float(anc[1]), z_tgt], dtype=np.float64)
                    p_palm = tgt - R_palm @ mid_loc
                    pose_specs.append((p_palm, R_palm))

        close_variants = [
            ("tight3", q_close_tight, ("TH", "FF", "MF"), "tripod_3_th_ff_mf", np.array([20, 21, 22], dtype=np.int64), 0.95),
            ("wide4", q_close_4f, ("TH", "FF", "MF", "RF"), "sheet_pinch_4f", np.array([20, 21, 22, 23], dtype=np.int64), 0.95),
        ]
        evals = self._evaluate_pinch_pose_variants(
            obj_model=obj_model,
            scene_sdf=scene_sdf,
            pose_specs=pose_specs,
            q_open=q_open_wide,
            close_variants=close_variants,
            standoff_vec=np.array([0.0, 0.0, 0.045], dtype=np.float64),
            mean_mu_obj=mean_mu_obj,
            unused_norm=unused_norm,
            topology_name="flat_sheet_pinch",
            preferred_lift_dz=0.20,
            base_score=0.76,
            max_candidates=max_candidates,
        )
        log_event(
            "planner.pick",
            "flat_sheet_pinch_generated",
            f"Generated {len(evals)} wide-gather pinch candidates for flat/cloth '{body_name}' (mu={mean_mu_obj:.2f})",
            level=logging.DEBUG,
            body_name=body_name,
            n_eval=len(evals),
        )
        return evals

    def _plan_vector_field_candidates(
        self,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        body_name: str,
        style_norm: str,
        unused_norm: str,
        norm_filter: str,
        mean_mu_obj: float,
        obj_height: float,
        grip_force_override: Optional[float],
        grasp_seed: int,
        vf_field_type: str,
        vf_solver: str,
        vf_preset: str,
        vf_decay_lambda: float,
        vf_oppose_weight: float,
        vf_spiral_loop_weight: float,
        return_all: bool,
    ) -> Tuple[List[Dict[str, object]], int]:
        """Runs the Opposing Vector-Field Grabability solver & converts winners to 25-DoF plans."""
        from grabability.energy_and_closure import GrababilityWeights
        from grabability.solvers import (
            SolveResult,
            solve_field_gradient,
            solve_multi_seed_rank,
            solve_virtual_force,
        )
        from grabability.vector_fields import (
            FINGER_PRESETS,
            build_grabable_object_from_mujoco,
            resolve_auto_finger_preset,
        )

        g_obj = build_grabable_object_from_mujoco(
            self.model,
            self._scratch,
            body_name,
            obj_physics=obj_model,
            scene_sdf=scene_sdf,
            robot_body_ids=self.robot_body_ids,
            table_z=self.table_z,
            device=self.gpu_device,
            extract_mesh=False,
        )

        if vf_preset in FINGER_PRESETS:
            resolved_preset = vf_preset
        elif norm_filter == "precision_pinch":
            resolved_preset = "pinch_2_th_ff"
        elif norm_filter in ("side_barrel_wrap", "top_envelop_wrap", "bar_top_wrap"):
            resolved_preset = "envelop_spiral_wrap"
        else:
            resolved_preset = resolve_auto_finger_preset(g_obj, grip_style=style_norm, table_z=self.table_z)

        preset_cfg = FINGER_PRESETS[resolved_preset]
        weights = GrababilityWeights(
            w_oppose_force=float(vf_oppose_weight),
            w_spiral_loop=float(vf_spiral_loop_weight),
            w_wrist_cam=1800.0,
        )

        solver_key = (vf_solver or "multi_seed_rank").strip().lower()
        if solver_key == "field_gradient":
            solve_results: List[SolveResult] = [
                solve_field_gradient(
                    g_obj,
                    self.skel_hand,
                    field_type=vf_field_type,
                    decay_lambda=float(vf_decay_lambda),
                    preset_name=resolved_preset,
                    n_steps=70,
                    weights=weights,
                    grasp_seed=int(grasp_seed),
                )
            ]
            n_screened = 12
        elif solver_key == "virtual_force":
            solve_results = [
                solve_virtual_force(
                    g_obj,
                    self.skel_hand,
                    field_type=vf_field_type,
                    decay_lambda=float(vf_decay_lambda),
                    preset_name=resolved_preset,
                    n_steps=80,
                    weights=weights,
                    grasp_seed=int(grasp_seed),
                )
            ]
            n_screened = 12
        else:
            solve_results = solve_multi_seed_rank(
                g_obj,
                self.skel_hand,
                field_type=vf_field_type,
                decay_lambda=float(vf_decay_lambda),
                preset_name=resolved_preset,
                n_seeds=32,
                n_steps=56,
                top_k=10 if return_all else 6,
                weights=weights,
                grasp_seed=int(grasp_seed),
                check_wrist_cam=True,
            )
            n_screened = 32

        if not solve_results:
            return [], n_screened

        # Reuse GPU warm-start IK solved inside `solve_multi_seed_rank` when available
        if all(getattr(sr, "arm_q", None) is not None for sr in solve_results):
            gpu_qs = np.stack([sr.arm_q for sr in solve_results], axis=0).astype(np.float64)
        else:
            p_batch = torch.tensor(
                np.stack([sr.frames[-1].palm_pos for sr in solve_results]),
                dtype=torch.float32,
                device=self.gpu_device,
            )
            R_batch = torch.tensor(
                np.stack([sr.frames[-1].palm_rot for sr in solve_results]),
                dtype=torch.float32,
                device=self.gpu_device,
            )
            with torch.no_grad():
                gpu_qs_t, _, _, _ = self.vf_arm_ik.solve_pose_batch(
                    p_batch, R_batch, max_iters=36, pos_tol=0.008, rot_tol=0.14, cpu_fallback=False
                )
                gpu_qs = gpu_qs_t.detach().cpu().numpy().astype(np.float64)

        has_clutter = bool(scene_sdf.clutter_parts)
        act_digits = tuple(DIGIT_NAMES[d] for d in preset_cfg.active_digits)
        if resolved_preset in ("envelop_spiral_wrap", "power_5_palm"):
            engagement_level = "palm_power"
        elif resolved_preset == "pinch_2_th_ff":
            engagement_level = "2f_pinch"
        elif resolved_preset == "tripod_3_th_ff_mf":
            engagement_level = "3f_tripod"
        else:
            engagement_level = "4f_5f_precision"

        eval_results: List[Dict[str, object]] = []
        vf_rej: Dict[str, int] = {
            "ik_err": 0,
            "grasp_self_col": 0,
            "grasp_table_col": 0,
            "grasp_cam_clr": 0,
            "grasp_arm_clr": 0,
            "grasp_clut_clr": 0,
            "pre_self_col": 0,
            "pre_table_col": 0,
            "pre_cam_clr": 0,
            "pre_arm_clr": 0,
            "pre_clut_clr": 0,
            "lift_ik_fail": 0,
        }
        max_eval = 8 if return_all else 6
        for sr_idx, sr in enumerate(solve_results):
            if len(eval_results) >= max_eval:
                break
            fin = sr.frames[-1]
            m = sr.final_metrics
            palm_pos = fin.palm_pos.copy()
            palm_rot = fin.palm_rot.copy()
            q_contact = fin.q_hand.copy()
            q_open_seed = sr.frames[0].q_hand.copy()

            if grip_force_override is not None:
                force_scale = float(np.clip(grip_force_override, 0.05, 1.0))
            else:
                force_scale = float(
                    np.clip(
                        0.58
                        + 0.24 * (1.0 - min(1.0, mean_mu_obj / 1.2))
                        + 0.22 * min(1.0, obj_model.mass / 0.35),
                        0.52,
                        0.96,
                    )
                )

            q_h_pre, q_h_grasp = self._build_vf_hand_pre_and_grasp(
                q_open_seed, q_contact, preset_cfg.active_digits, unused_norm, force_scale
            )

            is_side_hold = abs(float(palm_rot[2, 1])) < 0.48
            if is_side_hold:
                out_xy = _normalize(np.array([palm_rot[0, 1], palm_rot[1, 1], 0.0], dtype=np.float64), fallback=np.array([-1.0, 0.0, 0.0]))
                standoff_opts = [
                    0.095 * out_xy + np.array([0.0, 0.0, 0.035], dtype=np.float64),
                    0.075 * out_xy + np.array([0.0, 0.0, 0.055], dtype=np.float64),
                ]
            else:
                z_st = 0.075 if obj_height < 0.04 else max(0.088, float(obj_model.aabb_max[2] - obj_model.com_world[2]) + 0.060)
                standoff_opts = [
                    0.030 * palm_rot[:, 1] + np.array([0.0, 0.0, z_st], dtype=np.float64),
                    np.array([0.0, 0.0, z_st], dtype=np.float64),
                ]

            best_ik = None
            gpu_seed = gpu_qs[sr_idx]
            for standoff in standoff_opts:
                qg_a, qp_a, _, pe_a, re_a = self.planner.solve_oriented_grasp_ik(
                    palm_pos,
                    palm_rot,
                    standoff_vec=standoff,
                    seed_qs=[gpu_seed],
                    pos_tol=0.005,
                    rot_tol=0.10,
                    max_iters=45,
                )
                if pe_a > 0.015 or re_a > 0.22:
                    qg_b, qp_b, _, pe_b, re_b = self.planner.solve_oriented_grasp_ik(
                        palm_pos,
                        palm_rot,
                        standoff_vec=standoff,
                        seed_qs=None,
                        pos_tol=0.005,
                        rot_tol=0.10,
                        max_iters=45,
                    )
                    if (pe_b + 0.05 * re_b) < (pe_a + 0.05 * re_a):
                        qg_a, qp_a, pe_a, re_a = qg_b, qp_b, pe_b, re_b
                if pe_a > 0.028 or re_a > 0.40:
                    vf_rej["ik_err"] += 1
                    continue

                self._set_scratch_pose(qg_a, q_h_pre, full_forward=True)
                tc_g, sc_g = self._has_env_or_self_collision(obj_model.body_id)
                clrs_g = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
                allow_tip_graze = (not preset_cfg.uses_palm) and (obj_height < 0.022)
                bad_tc_g = bool(tc_g and (not allow_tip_graze))
                if sc_g or bad_tc_g or clrs_g["min_wrist_cam_clear_m"] < 0.012 or clrs_g["min_arm_clear_m"] < 0.008:
                    if sc_g:
                        vf_rej["grasp_self_col"] += 1
                    if bad_tc_g:
                        vf_rej["grasp_table_col"] += 1
                    if clrs_g["min_wrist_cam_clear_m"] < 0.012:
                        vf_rej["grasp_cam_clr"] += 1
                    if clrs_g["min_arm_clear_m"] < 0.008:
                        vf_rej["grasp_arm_clr"] += 1
                    continue
                if has_clutter and self._hand_clutter_clearance(scene_sdf) < 0.004:
                    vf_rej["grasp_clut_clr"] += 1
                    continue

                self._set_scratch_pose(qp_a, q_h_pre, full_forward=True)
                tc_p, sc_p = self._has_env_or_self_collision(obj_model.body_id)
                clrs_p = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
                if sc_p or tc_p or clrs_p["min_wrist_cam_clear_m"] < 0.012 or clrs_p["min_arm_clear_m"] < 0.008:
                    if sc_p:
                        vf_rej["pre_self_col"] += 1
                    if tc_p:
                        vf_rej["pre_table_col"] += 1
                    if clrs_p["min_wrist_cam_clear_m"] < 0.012:
                        vf_rej["pre_cam_clr"] += 1
                    if clrs_p["min_arm_clear_m"] < 0.008:
                        vf_rej["pre_arm_clr"] += 1
                    continue
                if has_clutter and self._hand_clutter_clearance(scene_sdf) < 0.004:
                    vf_rej["pre_clut_clr"] += 1
                    continue

                best_ik = (qg_a, qp_a, pe_a, re_a, clrs_g, clrs_p)
                break

            if best_ik is None:
                continue
            q_grasp, q_pre, p_err, r_err, clrs_g, clrs_p = best_ik

            q_lift = self._solve_safe_lift_ik(
                palm_pos, palm_rot, q_grasp, q_h_grasp, obj_model.body_id, scene_sdf
            )
            if q_lift is None:
                vf_rej["lift_ik_fail"] += 1
                continue

            # Evaluate 6-DoF WrenchQuality + sub-part attribution on active VF pads
            with torch.no_grad():
                st_c = self.skel_hand.forward_skeleton(
                    torch.tensor(palm_pos, dtype=self.skel_hand.dtype, device=self.gpu_device).view(1, 3),
                    torch.tensor(palm_rot, dtype=self.skel_hand.dtype, device=self.gpu_device).view(1, 3, 3),
                    torch.tensor(q_contact, dtype=self.skel_hand.dtype, device=self.gpu_device).view(1, 18),
                )
                ap_np = st_c.anchor_pos[0].detach().cpu().numpy().astype(np.float64)
                an_np = st_c.anchor_nrm[0].detach().cpu().numpy().astype(np.float64)

            c_eng = np.asarray(m.per_pad_engage, dtype=np.float64)
            act_idx = np.where(c_eng >= 0.12)[0]
            if len(act_idx) < 2:
                act_idx = np.argsort(c_eng)[-4:]
            act_pts = ap_np[act_idx]
            act_n_in = an_np[act_idx]
            act_mus = np.full(len(act_idx), max(mean_mu_obj, 0.25), dtype=np.float64)
            wq = self.wrench_analyzer.evaluate_grasp(
                contact_pts=act_pts,
                contact_normals_in=act_n_in,
                contact_mus=act_mus,
                mass=obj_model.mass,
                com_world=obj_model.com_world,
                char_radius=obj_model.char_radius,
                compute_q1=True,
            )

            c_mean = np.mean(act_pts, axis=0)
            nearest_sp = min(obj_model.sub_parts, key=lambda sp: float(np.linalg.norm(sp.center_world - c_mean)))
            part_name = nearest_sp.geom_name

            if m.is_closed_loop and is_side_hold:
                topo_name = "vf_side_wrap"
            elif m.is_closed_loop:
                topo_name = "vf_spiral_wrap"
            elif resolved_preset == "pinch_2_th_ff":
                topo_name = "vf_precision_pinch"
            elif resolved_preset == "tripod_3_th_ff_mf":
                topo_name = "vf_tripod"
            else:
                topo_name = "vf_field_grasp"

            kin_comfort = float(np.clip(1.0 - (p_err / 0.028) - 0.45 * (r_err / 0.40), 0.0, 1.0))
            cov_zones = int(min(20, max(len(act_idx), int(round(len(m.active_digits) * 2.5)))))
            cov_score = float(np.clip(len(m.active_digits) / 5.0 * 0.65 + 0.35 * min(1.0, m.wrap_angle_deg / 220.0), 0.0, 1.0))
            torque_ok = bool(m.virtual_lift_pass or wq.gravity_feasible)
            vf_score = (
                0.72 * (float(m.grab_score_pct) / 100.0)
                + 0.16 * float(wq.q1_score)
                + 0.12 * float(m.is_closed_loop)
                + 0.08 * kin_comfort
                + (0.06 if m.virtual_lift_pass else -0.08)
            )
            j4_slew = abs(float(q_pre[4] - self.planner.FRANKA_HOME[4]))
            if j4_slew > 2.6:
                vf_score -= 0.18 * (j4_slew - 2.6)

            min_cam_c = float(min(clrs_g["min_wrist_cam_clear_m"], clrs_p["min_wrist_cam_clear_m"]))
            eval_results.append({
                "topology": topo_name,
                "part_name": part_name,
                "target_pt": c_mean,
                "palm_pos": palm_pos,
                "palm_rot": palm_rot,
                "q_pre": q_pre,
                "q_grasp": q_grasp,
                "q_lift": q_lift,
                "q_h_pre": q_h_pre,
                "q_h_grasp": q_h_grasp,
                "force_scale": force_scale,
                "wq": wq,
                "cov_zones": cov_zones,
                "cov_score": cov_score,
                "torque_ok": torque_ok,
                "score": float(vf_score),
                "sim_verified": False,
                "finger_subset": f"{topo_name} ({resolved_preset})",
                "active_digits": act_digits,
                "engagement_level": engagement_level,
                "unused_posture": unused_norm,
                "min_cam_clear": min_cam_c,
                "arm_transit_waypoints": None,
                "grabability_result": sr,
                "grabability_metrics": m,
                "wrap_angle_deg": float(m.wrap_angle_deg),
                "opposition_angle_deg": float(m.opposition_angle_deg),
                "is_closed_loop": bool(m.is_closed_loop),
                "field_canceled_pct": float(m.field_canceled_pct),
                "vf_field_type": str(vf_field_type),
                "vf_solver_name": str(solver_key),
                "vf_preset_name": str(resolved_preset),
            })

        nz_rej = {k: v for k, v in vf_rej.items() if v > 0}
        log_event(
            "planner.vf",
            "vf_candidates_filtered",
            f"VF planner produced {len(eval_results)} feasible candidates from {len(solve_results)} seeds on '{body_name}' (preset={resolved_preset}, solver={solver_key})",
            level=logging.DEBUG,
            body_name=body_name,
            preset=resolved_preset,
            solver=solver_key,
            n_eval=len(eval_results),
            rejections=nz_rej,
        )
        if not eval_results:
            log_anomaly(
                "planner.vf",
                "VF_ZERO_FEASIBLE_CANDIDATES",
                f"VF planner yielded 0 kinematically feasible candidates for '{body_name}' (rejections={nz_rej})",
                severity="WARNING",
                hint="All VF seeds failed IK or clearance/collision gates; manifold/legacy fallback will attempt recovery.",
                body_name=body_name,
                preset=resolved_preset,
                solver=solver_key,
                rejections=nz_rej,
            )
        return eval_results, n_screened

    def _evaluate_snapshot_world_pose(
        self,
        live_data: mujoco.MjData,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        palm_pos_w: np.ndarray,
        palm_rot_w: np.ndarray,
        q_hand_pre: np.ndarray,
        q_hand_grasp: np.ndarray,
        standoff_vec_w: Optional[np.ndarray],
        topology: str,
        finger_subset: str,
        active_digits: Sequence[str],
        engagement_level: str,
        mean_mu_obj: float,
        grip_force_override: Optional[float] = None,
        allow_soft_cam_clear: bool = False,
        score_bonus: float = 0.0,
    ) -> Tuple[Optional[Dict[str, object]], Dict[str, object]]:
        """
        Evaluates a world-frame snapshot grasp pose through Franka IK, clearance gates,
        safe lift IK, and 6-DoF WrenchSpace analysis.
        """
        if standoff_vec_w is None:
            if float(palm_rot_w[2, 1]) > 0.35:
                st = np.array([0.0, 0.0, 0.085], dtype=np.float64)
            else:
                st = -0.085 * (-palm_rot_w[:, 1])
                st[2] = max(float(st[2]), 0.055)
        else:
            st = np.asarray(standoff_vec_w, dtype=np.float64).reshape(3)

        qg, qp, _, p_err, r_err = self.planner.solve_oriented_grasp_ik(
            palm_pos_w,
            palm_rot_w,
            standoff_vec=st,
            pos_tol=0.005,
            rot_tol=0.10,
            max_iters=45,
        )
        diag: Dict[str, object] = {
            "ik_ok": bool(p_err <= 0.030 and r_err <= 0.42),
            "p_err_mm": round(float(p_err) * 1000.0, 2),
            "r_err_deg": round(float(math.degrees(r_err)), 1),
            "self_col": False,
            "table_col": False,
            "cam_clear_mm": 0.0,
            "arm_clear_mm": 0.0,
            "lift_ik_ok": False,
            "fail_reason": "",
        }
        if not diag["ik_ok"]:
            diag["fail_reason"] = "ik_err"
            return None, diag

        cam_min_req = 0.008 if allow_soft_cam_clear else 0.012
        obj_height = float(obj_model.aabb_max[2] - self.table_z)
        allow_tip_graze = (engagement_level != "palm_power") and (obj_height < 0.024)

        self._set_scratch_pose(qg, q_hand_pre, full_forward=True)
        tc_g, sc_g = self._has_env_or_self_collision(obj_model.body_id)
        clrs_g = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
        self._set_scratch_pose(qp, q_hand_pre, full_forward=True)
        tc_p, sc_p = self._has_env_or_self_collision(obj_model.body_id)
        clrs_p = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)

        min_cam = float(min(clrs_g["min_wrist_cam_clear_m"], clrs_p["min_wrist_cam_clear_m"]))
        min_arm = float(min(clrs_g["min_arm_clear_m"], clrs_p["min_arm_clear_m"]))
        diag["self_col"] = bool(sc_g or sc_p)
        diag["table_col"] = bool((tc_g and not allow_tip_graze) or tc_p)
        diag["cam_clear_mm"] = round(min_cam * 1000.0, 1)
        diag["arm_clear_mm"] = round(min_arm * 1000.0, 1)

        if allow_soft_cam_clear and (not diag["self_col"]) and (
            diag["table_col"] or min_cam < cam_min_req or min_arm < 0.007
        ):
            fixed = self._try_vertical_micro_lift_ik(
                palm_pos_w=palm_pos_w,
                palm_rot_w=palm_rot_w,
                standoff_w=st,
                qg_seed=qg,
                q_hand_pre=q_hand_pre,
                obj_body_id=obj_model.body_id,
                scene_sdf=scene_sdf,
                allow_tip_graze=allow_tip_graze,
                cam_min_req=cam_min_req,
                check_pre=True,
                pos_tol_max=0.030,
                rot_tol_max=0.42,
            )
            if fixed is not None:
                palm_pos_w, qg, qp, p_err, r_err, min_cam, min_arm, _ = fixed
                diag["self_col"] = False
                diag["table_col"] = False
                diag["p_err_mm"] = round(float(p_err) * 1000.0, 2)
                diag["r_err_deg"] = round(float(math.degrees(r_err)), 1)
                diag["cam_clear_mm"] = round(min_cam * 1000.0, 1)
                diag["arm_clear_mm"] = round(min_arm * 1000.0, 1)

        if diag["self_col"] or diag["table_col"] or min_cam < cam_min_req or min_arm < 0.007:
            diag["fail_reason"] = self._classify_clearance_failure(
                bool(diag["self_col"]), bool(diag["table_col"]), min_cam, cam_min_req, min_arm
            )
            return None, diag

        qg_h = np.asarray(q_hand_grasp, dtype=np.float64).reshape(18).copy()
        qp_h = np.asarray(q_hand_pre, dtype=np.float64).reshape(18).copy()
        if grip_force_override is not None:
            f_scale = float(np.clip(grip_force_override, 0.05, 1.0))
        else:
            f_scale = 0.72
        qg_h = np.clip(qp_h + (0.65 + 0.55 * f_scale) * (qg_h - qp_h), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

        q_lift = self._solve_safe_lift_ik(
            palm_pos_w, palm_rot_w, qg, qg_h, obj_model.body_id, scene_sdf
        )
        if q_lift is None:
            diag["fail_reason"] = "lift_ik"
            return None, diag
        diag["lift_ik_ok"] = True
        r_eval = self._score_and_pack_snapshot_eval(
            obj_model=obj_model,
            scene_sdf=scene_sdf,
            palm_pos_w=palm_pos_w,
            palm_rot_w=palm_rot_w,
            qp=qp,
            qg=qg,
            q_lift=q_lift,
            qp_h=qp_h,
            qg_h=qg_h,
            f_scale=f_scale,
            min_cam=min_cam,
            p_err=p_err,
            r_err=r_err,
            topology=topology,
            finger_subset=finger_subset,
            active_digits=active_digits,
            engagement_level=engagement_level,
            mean_mu_obj=mean_mu_obj,
            score_bonus=score_bonus,
        )
        return r_eval, diag

    def _score_and_pack_snapshot_eval(
        self,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        palm_pos_w: np.ndarray,
        palm_rot_w: np.ndarray,
        qp: np.ndarray,
        qg: np.ndarray,
        q_lift: np.ndarray,
        qp_h: np.ndarray,
        qg_h: np.ndarray,
        f_scale: float,
        min_cam: float,
        p_err: float,
        r_err: float,
        topology: str,
        finger_subset: str,
        active_digits: Sequence[str],
        engagement_level: str,
        mean_mu_obj: float,
        score_bonus: float = 0.0,
        keyframe_arm_waypoints: Optional[List[np.ndarray]] = None,
        keyframe_hand_waypoints: Optional[List[np.ndarray]] = None,
        keyframe_roles: Optional[List[str]] = None,
        grasp_keyframe_idx: int = -1,
        taught_insight_note: str = "",
    ) -> Dict[str, object]:
        """Measures palmar anchor contacts, evaluates 6-DoF WrenchQuality & packs an eval dict."""
        with torch.no_grad():
            st_c = self.robot_kin.forward_hand_from_palm(
                torch.tensor(palm_pos_w, dtype=self.robot_kin.dtype, device=self.gpu_device).view(1, 3),
                torch.tensor(palm_rot_w, dtype=self.robot_kin.dtype, device=self.gpu_device).view(1, 3, 3),
                torch.tensor(qg_h, dtype=self.robot_kin.dtype, device=self.gpu_device).view(1, 18),
            )
            ap_np = st_c.anchor_pos[0].detach().cpu().numpy().astype(np.float64)
            an_np = st_c.anchor_nrm[0].detach().cpu().numpy().astype(np.float64)

        sdfs = scene_sdf.object_sdf_np(ap_np)
        act_set = {str(d).upper() for d in active_digits}
        act_idxs = [
            i for i in range(len(ap_np))
            if float(sdfs[i]) <= 0.015 and (
                ANCHOR_DIGIT_IDX_NP[i] < 0 or DIGIT_NAMES[int(ANCHOR_DIGIT_IDX_NP[i])] in act_set
            )
        ]
        if len(act_idxs) < 2:
            act_idxs = [int(i) for i in np.argsort(sdfs)[:4]]
        act_pts = ap_np[act_idxs]
        act_n_in = an_np[act_idxs]
        act_mus = np.full(len(act_idxs), max(mean_mu_obj, 0.25), dtype=np.float64)
        wq = self.wrench_analyzer.evaluate_grasp(
            contact_pts=act_pts,
            contact_normals_in=act_n_in,
            contact_mus=act_mus,
            mass=obj_model.mass,
            com_world=obj_model.com_world,
            char_radius=obj_model.char_radius,
            compute_q1=True,
        )

        c_mean = np.mean(act_pts, axis=0)
        nearest_sp = min(obj_model.sub_parts, key=lambda sp: float(np.linalg.norm(sp.center_world - c_mean)))
        cov_zones = int(min(20, max(len(act_idxs), len(act_set) * 2)))
        cov_score = float(np.clip(len(act_set) / 5.0 * 0.70 + 0.30 * min(1.0, len(act_idxs) / 6.0), 0.0, 1.0))
        kin_comfort = float(np.clip(1.0 - (p_err / 0.030) - 0.45 * (r_err / 0.42), 0.0, 1.0))
        clear_score = float(np.clip(min_cam / 0.04, 0.2, 1.0))
        com_bal = float(np.clip(1.0 - wq.com_torque_ratio, 0.0, 1.0))
        score = self._score_grasp_candidate(
            wq=wq,
            cov_score=cov_score,
            torque_ok=bool(wq.gravity_feasible),
            com_bal=com_bal,
            clear_score=clear_score,
            kin_comfort=kin_comfort,
            prior_bonus=float(score_bonus),
            engagement_level=str(engagement_level),
            local_width=float(obj_model.char_radius * 1.4),
            obj_model=obj_model,
            mean_mu_obj=mean_mu_obj,
            style_norm="auto",
        )
        return {
            "topology": str(topology),
            "part_name": str(nearest_sp.geom_name),
            "target_pt": c_mean,
            "palm_pos": np.asarray(palm_pos_w, dtype=np.float64).copy(),
            "palm_rot": np.asarray(palm_rot_w, dtype=np.float64).copy(),
            "q_pre": qp,
            "q_grasp": qg,
            "q_lift": q_lift,
            "q_h_pre": qp_h,
            "q_h_grasp": qg_h,
            "force_scale": f_scale,
            "wq": wq,
            "cov_zones": cov_zones,
            "cov_score": cov_score,
            "torque_ok": bool(wq.gravity_feasible),
            "score": float(score),
            "sim_verified": False,
            "finger_subset": str(finger_subset),
            "active_digits": tuple(active_digits),
            "engagement_level": str(engagement_level),
            "unused_posture": "relaxed_extended",
            "min_cam_clear": min_cam,
            "arm_transit_waypoints": None,
            "keyframe_arm_waypoints": keyframe_arm_waypoints,
            "keyframe_hand_waypoints": keyframe_hand_waypoints,
            "keyframe_roles": keyframe_roles,
            "grasp_keyframe_idx": int(grasp_keyframe_idx),
            "taught_insight_note": str(taught_insight_note),
        }

    def _finalize_snapshot_plan(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        r_eval: Dict[str, object],
        diag: Dict[str, object],
        verify_in_sim: bool,
        t0: float,
    ) -> Tuple[GraspPlan, Dict[str, object]]:
        """Plans collision-free transit spline, optionally verifies in Warp, and returns `GraspPlan`."""
        wpts, _, min_cam_tr, _ = self.motion_planner.plan_collision_free_arm_trajectory(
            self.planner.FRANKA_HOME,
            r_eval["q_pre"],
            r_eval["q_grasp"],
            r_eval["q_lift"],
            r_eval["q_h_pre"],
            scene_sdf,
            n_transit_knots=9,
        )
        r_eval["arm_transit_waypoints"] = wpts
        r_eval["min_cam_clear"] = float(min(r_eval["min_cam_clear"], min_cam_tr))

        if verify_in_sim:
            obj_init_pos = live_data.xpos[obj_model.body_id].copy()
            v_res = self.warp_verifier.verify_batch(
                live_data,
                body_name,
                [{
                    "q_arm_pre": r_eval["q_pre"],
                    "q_arm_grasp": r_eval["q_grasp"],
                    "q_arm_lift": r_eval["q_lift"],
                    "q_hand_pre": r_eval["q_h_pre"],
                    "q_hand_grasp": r_eval["q_h_grasp"],
                }],
                scene_sdf,
                obj_init_pos,
                scratch_data=self._scratch,
            )[0]
            r_eval["sim_verified"] = bool(v_res.sim_verified)
            r_eval["two_sided_hold"] = bool(v_res.two_sided_hold)
            r_eval["hold_opp_angle_deg"] = float(v_res.hold_opp_angle_deg)
            diag["sim_verified"] = bool(v_res.sim_verified)
            diag["two_sided_hold"] = bool(v_res.two_sided_hold)
            diag["hold_opp_angle_deg"] = round(float(v_res.hold_opp_angle_deg), 1)
        else:
            diag["sim_verified"] = False
            diag["two_sided_hold"] = False
            diag["hold_opp_angle_deg"] = 0.0

        plan = GraspPlan(
            success=True,
            topology=str(r_eval["topology"]),
            part_name=str(r_eval["part_name"]),
            q_arm_pre=r_eval["q_pre"],
            q_arm_grasp=r_eval["q_grasp"],
            q_arm_lift=r_eval["q_lift"],
            q_hand_pre=r_eval["q_h_pre"],
            q_hand_grasp=r_eval["q_h_grasp"],
            grip_force_scale=float(r_eval["force_scale"]),
            palm_pos=r_eval["palm_pos"],
            palm_rot=r_eval["palm_rot"],
            wrench_quality=r_eval["wq"],
            coverage_zones=int(r_eval["cov_zones"]),
            coverage_score=float(r_eval["cov_score"]),
            torque_feasible=bool(r_eval["torque_ok"]),
            total_score=float(r_eval["score"]),
            sim_verified=bool(r_eval["sim_verified"]),
            candidates_evaluated=1,
            planning_ms=(time.perf_counter() - t0) * 1000.0,
            target_grasp_point=r_eval["target_pt"].copy(),
            grasp_seed=0,
            finger_subset=str(r_eval["finger_subset"]),
            active_digits=tuple(r_eval["active_digits"]),
            engagement_level=str(r_eval["engagement_level"]),
            unused_posture="relaxed_extended",
            arm_transit_waypoints=r_eval["arm_transit_waypoints"],
            min_wrist_cam_clearance_m=float(r_eval["min_cam_clear"]),
            keyframe_arm_waypoints=r_eval.get("keyframe_arm_waypoints"),
            keyframe_hand_waypoints=r_eval.get("keyframe_hand_waypoints"),
            keyframe_roles=r_eval.get("keyframe_roles"),
            grasp_keyframe_idx=int(r_eval.get("grasp_keyframe_idx", -1)),
            taught_insight_note=str(r_eval.get("taught_insight_note", "")),
        )
        return plan, diag

    @staticmethod
    def _classify_clearance_failure(
        self_col: bool, table_col: bool, min_cam: float, cam_min_req: float, min_arm: float
    ) -> str:
        if self_col:
            return "self_col"
        if table_col:
            return "table_col"
        if min_cam < cam_min_req:
            return "cam_clear"
        if min_arm < 0.007:
            return "arm_clear"
        return ""

    def _try_vertical_micro_lift_ik(
        self,
        palm_pos_w: np.ndarray,
        palm_rot_w: np.ndarray,
        standoff_w: np.ndarray,
        qg_seed: np.ndarray,
        q_hand_pre: np.ndarray,
        obj_body_id: int,
        scene_sdf: GPUSceneSDF,
        allow_tip_graze: bool,
        cam_min_req: float,
        check_pre: bool = False,
        pos_tol_max: float = 0.032,
        rot_tol_max: float = 0.45,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float]]:
        """Tries small vertical micro-lifts (+8/16/24 mm) to clear table/camera/arm grazing."""
        for dz_fix in (0.008, 0.016, 0.024):
            p_try = np.asarray(palm_pos_w, dtype=np.float64).reshape(3) + np.array([0.0, 0.0, dz_fix], dtype=np.float64)
            q_t, qp_t, _, pe_t, re_t = self.planner.solve_oriented_grasp_ik(
                p_try,
                palm_rot_w,
                standoff_vec=standoff_w,
                seed_qs=[qg_seed],
                pos_tol=0.005,
                rot_tol=0.10,
                max_iters=36,
            )
            if pe_t > pos_tol_max or re_t > rot_tol_max:
                continue
            self._set_scratch_pose(q_t, q_hand_pre, full_forward=True)
            tc_t, sc_t = self._has_env_or_self_collision(obj_body_id)
            cl_t = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
            cam_t = float(cl_t["min_wrist_cam_clear_m"])
            arm_t = float(cl_t["min_arm_clear_m"])
            bad_tc = bool(tc_t and not allow_tip_graze)
            bad_sc = bool(sc_t)
            if check_pre:
                self._set_scratch_pose(qp_t, q_hand_pre, full_forward=True)
                tc_p, sc_p = self._has_env_or_self_collision(obj_body_id)
                cl_p = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
                bad_tc = bad_tc or bool(tc_p)
                bad_sc = bad_sc or bool(sc_p)
                cam_t = min(cam_t, float(cl_p["min_wrist_cam_clear_m"]))
                arm_t = min(arm_t, float(cl_p["min_arm_clear_m"]))
            if (not bad_sc) and (not bad_tc) and cam_t >= cam_min_req and arm_t >= 0.007:
                return p_try, q_t, qp_t, float(pe_t), float(re_t), cam_t, arm_t, float(dz_fix)
        return None

    def _evaluate_keyframe_trajectory(
        self,
        live_data: mujoco.MjData,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        traj: Dict[str, object],
        topology: str,
        finger_subset: str,
        mean_mu_obj: float,
        grip_force_override: Optional[float] = None,
        allow_soft_cam_clear: bool = False,
        score_bonus: float = 0.0,
    ) -> Tuple[Optional[Dict[str, object]], Dict[str, object]]:
        """Solves chained 7-DoF IK across an N-keyframe world trajectory centered at `grasp_idx`."""
        wpts = [dict(wp) for wp in (traj.get("waypoints") or [])]
        n_kf = len(wpts)
        g_idx = int(traj.get("grasp_idx", n_kf // 2))
        if n_kf < 2 or not (0 <= g_idx < n_kf):
            return None, {"ik_ok": False, "p_err_mm": 999.0, "r_err_deg": 99.0, "arm_clear_mm": 0.0, "fail_reason": "ik_err"}

        wp_mid = wpts[g_idx]
        p_mid = np.asarray(wp_mid["palm_pos_w"], dtype=np.float64).reshape(3)
        R_mid = np.asarray(wp_mid["palm_rot_w"], dtype=np.float64).reshape(3, 3)
        mid_seed = wp_mid.get("q_arm_seed_7d")
        seeds_mid = [np.asarray(mid_seed, dtype=np.float64).reshape(7), self.planner.FRANKA_HOME] if mid_seed is not None else None

        qg, _, _, p_err, r_err = self.planner.solve_oriented_grasp_ik(
            p_mid,
            R_mid,
            standoff_vec=np.zeros(3),
            seed_qs=seeds_mid,
            pos_tol=0.005,
            rot_tol=0.10,
            max_iters=45,
        )
        diag: Dict[str, object] = {
            "ik_ok": bool(p_err <= 0.032 and r_err <= 0.45),
            "p_err_mm": round(float(p_err) * 1000.0, 2),
            "r_err_deg": round(float(math.degrees(r_err)), 1),
            "self_col": False,
            "table_col": False,
            "cam_clear_mm": 0.0,
            "arm_clear_mm": 0.0,
            "lift_ik_ok": False,
            "fail_reason": "",
        }
        if not diag["ik_ok"]:
            diag["fail_reason"] = "ik_err"
            return None, diag

        active_digits = tuple(traj.get("active_digits") or DIGIT_NAMES)
        engagement_level = str(traj.get("engagement_level") or "precision")
        cam_min_req = 0.008 if allow_soft_cam_clear else 0.012
        obj_height = float(obj_model.aabb_max[2] - self.table_z)
        allow_tip_graze = (engagement_level != "palm_power") and (obj_height < 0.024)

        qp_h = np.asarray(wpts[max(0, g_idx - 1)]["q_hand_18d"], dtype=np.float64).reshape(18).copy()
        qg_raw = np.asarray(wp_mid["q_hand_18d"], dtype=np.float64).reshape(18).copy()
        f_scale = float(np.clip(grip_force_override, 0.05, 1.0)) if grip_force_override is not None else 0.72
        qg_h = np.clip(qp_h + (0.65 + 0.55 * f_scale) * (qg_raw - qp_h), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

        self._set_scratch_pose(qg, qp_h, full_forward=True)
        tc_g, sc_g = self._has_env_or_self_collision(obj_model.body_id)
        clrs_g = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
        min_cam = float(clrs_g["min_wrist_cam_clear_m"])
        min_arm = float(clrs_g["min_arm_clear_m"])
        diag["self_col"] = bool(sc_g)
        diag["table_col"] = bool(tc_g and not allow_tip_graze)
        diag["cam_clear_mm"] = round(min_cam * 1000.0, 1)
        diag["arm_clear_mm"] = round(min_arm * 1000.0, 1)

        if allow_soft_cam_clear and (not diag["self_col"]) and (
            diag["table_col"] or min_cam < cam_min_req or min_arm < 0.007
        ):
            fixed = self._try_vertical_micro_lift_ik(
                palm_pos_w=p_mid,
                palm_rot_w=R_mid,
                standoff_w=np.zeros(3),
                qg_seed=qg,
                q_hand_pre=qp_h,
                obj_body_id=obj_model.body_id,
                scene_sdf=scene_sdf,
                allow_tip_graze=allow_tip_graze,
                cam_min_req=cam_min_req,
                check_pre=False,
                pos_tol_max=0.032,
                rot_tol_max=0.45,
            )
            if fixed is not None:
                p_mid, qg, _, p_err, r_err, min_cam, min_arm, dz_fix = fixed
                diag["self_col"] = False
                diag["table_col"] = False
                diag["p_err_mm"] = round(float(p_err) * 1000.0, 2)
                diag["r_err_deg"] = round(float(math.degrees(r_err)), 1)
                diag["cam_clear_mm"] = round(min_cam * 1000.0, 1)
                diag["arm_clear_mm"] = round(min_arm * 1000.0, 1)
                dz_vec = np.array([0.0, 0.0, dz_fix], dtype=np.float64)
                for wp in wpts:
                    wp["palm_pos_w"] = np.asarray(wp["palm_pos_w"], dtype=np.float64).reshape(3) + dz_vec

        if diag["self_col"] or diag["table_col"] or min_cam < cam_min_req or min_arm < 0.007:
            diag["fail_reason"] = self._classify_clearance_failure(
                bool(diag["self_col"]), bool(diag["table_col"]), min_cam, cam_min_req, min_arm
            )
            return None, diag

        kf_arms: List[Optional[np.ndarray]] = [None] * n_kf
        kf_hands: List[np.ndarray] = [
            np.asarray(wp["q_hand_18d"], dtype=np.float64).reshape(18).copy() for wp in wpts
        ]
        kf_roles: List[str] = [str(wp.get("role", "waypoint")) for wp in wpts]
        kf_arms[g_idx] = qg.copy()
        kf_hands[g_idx] = qg_h.copy()

        # Solve pre-grasp keyframes backward from grasp_idx with smooth neighbor seeding
        prev_q = qg
        for i_k in range(g_idx - 1, -1, -1):
            wp = wpts[i_k]
            pw = np.asarray(wp["palm_pos_w"], dtype=np.float64).reshape(3)
            Rw = np.asarray(wp["palm_rot_w"], dtype=np.float64).reshape(3, 3)
            s_i = wp.get("q_arm_seed_7d")
            s_list = [prev_q]
            if s_i is not None:
                s_list.insert(0, np.asarray(s_i, dtype=np.float64).reshape(7))
            q_i, _, _, pe_i, re_i = self.planner.solve_oriented_grasp_ik(
                pw, Rw, standoff_vec=np.zeros(3), seed_qs=s_list, pos_tol=0.010, rot_tol=0.22, max_iters=35
            )
            ok_i = pe_i <= 0.038 and re_i <= 0.45
            if ok_i:
                self._set_scratch_pose(q_i, kf_hands[i_k], full_forward=True)
                tc_i, sc_i = self._has_env_or_self_collision(obj_model.body_id)
                clrs_i = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
                min_cam = min(min_cam, float(clrs_i["min_wrist_cam_clear_m"]))
                ok_i = (not sc_i) and (not tc_i) and clrs_i["min_wrist_cam_clear_m"] >= cam_min_req
            if not ok_i:
                frac_back = float(g_idx - i_k) / float(max(1, g_idx))
                stand = -0.095 * frac_back * (-R_mid[:, 1]) + np.array([0.0, 0.0, 0.075 * frac_back])
                _, q_fb, _, pe_fb, _ = self.planner.solve_oriented_grasp_ik(
                    p_mid, R_mid, standoff_vec=stand, seed_qs=[prev_q], pos_tol=0.010, rot_tol=0.22, max_iters=35
                )
                q_i = q_fb if pe_fb <= 0.04 else (0.15 * self.planner.FRANKA_HOME + 0.85 * prev_q)
            kf_arms[i_k] = q_i
            prev_q = q_i

        # Solve post-grasp keyframes forward from grasp_idx with smooth neighbor seeding
        q_lift_safe = self._solve_safe_lift_ik(p_mid, R_mid, qg, qg_h, obj_model.body_id, scene_sdf)
        if q_lift_safe is None:
            diag["fail_reason"] = "lift_ik"
            return None, diag
        diag["lift_ik_ok"] = True
        prev_q = qg
        for i_k in range(g_idx + 1, n_kf):
            wp = wpts[i_k]
            pw = np.asarray(wp["palm_pos_w"], dtype=np.float64).reshape(3)
            Rw = np.asarray(wp["palm_rot_w"], dtype=np.float64).reshape(3, 3)
            s_i = wp.get("q_arm_seed_7d")
            s_list = [prev_q, q_lift_safe]
            if s_i is not None:
                s_list.insert(0, np.asarray(s_i, dtype=np.float64).reshape(7))
            q_i, _, _, pe_i, re_i = self.planner.solve_oriented_grasp_ik(
                pw, Rw, standoff_vec=np.zeros(3), seed_qs=s_list, pos_tol=0.012, rot_tol=0.30, max_iters=35
            )
            ok_i = pe_i <= 0.042 and re_i <= 0.50
            if ok_i:
                self._set_scratch_pose(q_i, kf_hands[i_k], full_forward=True)
                _, sc_i = self._has_env_or_self_collision(obj_model.body_id)
                clrs_i = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
                ok_i = (not sc_i) and clrs_i["min_wrist_cam_clear_m"] >= cam_min_req and clrs_i["min_arm_clear_m"] >= 0.008
            if not ok_i:
                frac = float(i_k - g_idx) / float(max(1, n_kf - 1 - g_idx))
                q_i = (1.0 - frac) * qg + frac * q_lift_safe
            kf_arms[i_k] = q_i
            prev_q = q_i

        final_arms = [np.asarray(q, dtype=np.float64).reshape(7) for q in kf_arms]
        r_eval = self._score_and_pack_snapshot_eval(
            obj_model=obj_model,
            scene_sdf=scene_sdf,
            palm_pos_w=p_mid,
            palm_rot_w=R_mid,
            qp=final_arms[0],
            qg=qg,
            q_lift=final_arms[-1],
            qp_h=qp_h,
            qg_h=qg_h,
            f_scale=f_scale,
            min_cam=min_cam,
            p_err=p_err,
            r_err=r_err,
            topology=topology,
            finger_subset=finger_subset,
            active_digits=active_digits,
            engagement_level=engagement_level,
            mean_mu_obj=mean_mu_obj,
            score_bonus=score_bonus,
            keyframe_arm_waypoints=final_arms,
            keyframe_hand_waypoints=kf_hands,
            keyframe_roles=kf_roles,
            grasp_keyframe_idx=g_idx,
            taught_insight_note=str(traj.get("note", "")),
        )
        return r_eval, diag

    def build_plan_from_keyframes(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        keyframes: Sequence[Dict[str, object]],
        grasp_idx: int,
        topology: str = "human_snapshot:keyframes",
        active_digits: Sequence[str] = ("TH", "FF", "MF", "RF", "LF"),
        engagement_level: str = "precision",
        verify_in_sim: bool = True,
        taught_note: str = "",
    ) -> Tuple[Optional[GraspPlan], Dict[str, object]]:
        """Converts world-frame keyframe dicts directly into an executable `GraspPlan`."""
        t0 = time.perf_counter()
        self._copy_sim_to_scratch(live_data)
        obj_model = ObjectPhysicsModel.from_mujoco(self.model, self._scratch, body_name, table_z=self.table_z)
        scene_sdf = GPUSceneSDF.from_mujoco(
            self.model, self._scratch, obj_model, self.robot_body_ids, table_z=self.table_z, device=self.gpu_device
        )
        mean_mu_obj = float(np.mean(obj_model.surface_mu))
        traj = {
            "waypoints": list(keyframes),
            "grasp_idx": int(grasp_idx),
            "active_digits": tuple(active_digits),
            "engagement_level": str(engagement_level),
            "note": taught_note,
        }
        r_eval, diag = self._evaluate_keyframe_trajectory(
            live_data=live_data,
            obj_model=obj_model,
            scene_sdf=scene_sdf,
            traj=traj,
            topology=topology,
            finger_subset=topology,
            mean_mu_obj=mean_mu_obj,
            allow_soft_cam_clear=True,
            score_bonus=0.14,
        )
        if r_eval is None:
            diag["sim_verified"] = False
            diag["two_sided_hold"] = False
            diag["hold_opp_angle_deg"] = 0.0
            return None, diag
        return self._finalize_snapshot_plan(live_data, body_name, obj_model, scene_sdf, r_eval, diag, verify_in_sim, t0)

    def build_plan_from_snapshot(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        palm_pos_w: np.ndarray,
        palm_rot_w: np.ndarray,
        q_hand_pre: np.ndarray,
        q_hand_grasp: np.ndarray,
        standoff_vec_w: Optional[np.ndarray] = None,
        topology: str = "human_snapshot",
        active_digits: Sequence[str] = ("TH", "FF", "MF", "RF", "LF"),
        engagement_level: str = "precision",
        verify_in_sim: bool = True,
    ) -> Tuple[Optional[GraspPlan], Dict[str, object]]:
        """
        Builds a collision-checked, executable 25-DoF `GraspPlan` directly from a posed
        human snapshot (`(palm_pos_w, palm_rot_w, q_hand_pre, q_hand_grasp)`).
        """
        t0 = time.perf_counter()
        self._copy_sim_to_scratch(live_data)
        obj_model = ObjectPhysicsModel.from_mujoco(self.model, self._scratch, body_name, table_z=self.table_z)
        scene_sdf = GPUSceneSDF.from_mujoco(
            self.model, self._scratch, obj_model, self.robot_body_ids, table_z=self.table_z, device=self.gpu_device
        )
        mean_mu_obj = float(np.mean(obj_model.surface_mu))
        r_eval, diag = self._evaluate_snapshot_world_pose(
            live_data=live_data,
            obj_model=obj_model,
            scene_sdf=scene_sdf,
            palm_pos_w=palm_pos_w,
            palm_rot_w=palm_rot_w,
            q_hand_pre=q_hand_pre,
            q_hand_grasp=q_hand_grasp,
            standoff_vec_w=standoff_vec_w,
            topology=topology,
            finger_subset=topology,
            active_digits=active_digits,
            engagement_level=engagement_level,
            mean_mu_obj=mean_mu_obj,
            allow_soft_cam_clear=True,
            score_bonus=0.12,
        )
        if r_eval is None:
            diag["sim_verified"] = False
            diag["two_sided_hold"] = False
            diag["hold_opp_angle_deg"] = 0.0
            return None, diag
        return self._finalize_snapshot_plan(live_data, body_name, obj_model, scene_sdf, r_eval, diag, verify_in_sim, t0)

    def _plan_human_snapshot_candidates(
        self,
        live_data: mujoco.MjData,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        body_name: str,
        asset_id: str,
        shape_label: str,
        physics_type: str,
        mean_mu_obj: float,
        grip_force_override: Optional[float] = None,
        snapshot_dir: Optional[str] = None,
        include_archetype_seeds: bool = False,
        improv_level: float = 0.35,
        grasp_seed: int = 0,
        max_candidates: int = 6,
    ) -> Tuple[List[Dict[str, object]], int, Dict[str, float]]:
        """
        Infers grasp-region affordance insights from user-taught keyframes (both seen objects
        and totally unseen objects) and generates faithful + improvisational N-keyframe candidates.
        """
        sdir = snapshot_dir or DEFAULT_SNAPSHOT_DIR
        priors = KeyframeImitationLearner.infer_taught_affordances_for_object(
            obj_model=obj_model,
            asset_id=asset_id,
            shape_label=shape_label,
            physics_type=physics_type,
            table_z=self.table_z,
            snapshot_dir=sdir,
            max_priors=max_candidates,
            include_archetype_seeds=bool(include_archetype_seeds),
        )
        part_bonuses = KeyframeImitationLearner.compute_taught_part_bonus_map(priors)
        if not priors:
            return [], 0, part_bonuses

        out: List[Dict[str, object]] = []
        n_screened = 0
        for p_idx, prior in enumerate(priors):
            snap = prior.snapshot
            if (not include_archetype_seeds) and snap.source == "archetype_seed" and (not prior.exact_match):
                continue
            trajs = KeyframeImitationLearner.generate_improvisational_keyframe_trajectories(
                prior=prior,
                model=self.model,
                live_data=live_data,
                body_name=body_name,
                obj_model=obj_model,
                scene_sdf=scene_sdf,
                robot_kin=self.robot_kin,
                table_z=self.table_z,
                improv_level=float(improv_level),
                n_variants=3 if (snap.source != "archetype_seed" or prior.exact_match) else 1,
                seed=int(grasp_seed) + p_idx * 13,
            )
            base_bonus = 0.22 if prior.exact_match else (0.16 if snap.verified else 0.10)
            for tr in trajs:
                n_screened += 1
                topo = (
                    f"human_improv:{snap.grasp_archetype}"
                    if float(tr["improv_used"]) > 0.01
                    else f"human_snapshot:{snap.grasp_archetype}"
                )
                r_eval, _ = self._evaluate_keyframe_trajectory(
                    live_data=live_data,
                    obj_model=obj_model,
                    scene_sdf=scene_sdf,
                    traj=tr,
                    topology=topo,
                    finger_subset=f"human:{snap.grasp_archetype}",
                    mean_mu_obj=mean_mu_obj,
                    grip_force_override=grip_force_override,
                    score_bonus=base_bonus,
                )
                if r_eval is not None:
                    out.append(r_eval)
                    if len(out) >= max_candidates:
                        break
            if len(out) >= max_candidates:
                break

        log_event(
            "planner.snapshot",
            "human_snapshot_candidates",
            f"Imitation learner produced {len(out)}/{n_screened} feasible keyframe candidates for '{body_name}' (priors={len(priors)}, improv={improv_level:.2f})",
            level=logging.DEBUG,
            body_name=body_name,
            n_priors=len(priors),
            n_eval=len(out),
        )
        return out, n_screened, part_bonuses

    def _plan_pick_impl(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        verify_in_sim: bool = True,
        top_k_verify: int = 5,
        topology_filter: Optional[str] = None,
        grip_force_override: Optional[float] = None,
        return_all: bool = False,
        grasp_seed: int = 0,
        grip_style: str = "auto",
        unused_posture: str = "relaxed_extended",
        exact_mode_id: Optional[str] = None,
        grasp_engine: str = "vector_field",
        vf_field_type: str = "table_pinch",
        vf_solver: str = "multi_seed_rank",
        vf_preset: str = "auto",
        vf_decay_lambda: float = 0.025,
        vf_oppose_weight: float = 5.0,
        vf_spiral_loop_weight: float = 2.8,
        asset_id: str = "",
        shape_label: str = "",
        physics_type: str = "rigid",
        use_human_snapshots: bool = True,
        snapshot_dir: Optional[str] = None,
        improv_level: float = 0.35,
    ) -> List[GraspPlan]:
        """Shared implementation for single-best `plan_pick` and ranked multi-candidate `plan_pick_candidates`."""
        t0 = time.perf_counter()
        self._copy_sim_to_scratch(live_data)
        obj_model = ObjectPhysicsModel.from_mujoco(self.model, self._scratch, body_name, table_z=self.table_z)
        obstacles = self._get_other_object_obstructions(self._scratch, obj_model.body_id)
        scene_sdf = GPUSceneSDF.from_mujoco(
            self.model,
            self._scratch,
            obj_model,
            self.robot_body_ids,
            table_z=self.table_z,
            device=self.gpu_device,
        )

        style_norm = (grip_style or "auto").strip().lower()
        unused_norm = (unused_posture or "relaxed_extended").strip().lower()
        norm_filter = (topology_filter or "").strip().lower()
        engine_norm = (grasp_engine or "vector_field").strip().lower()
        mean_mu_obj = float(np.mean(obj_model.surface_mu))
        obj_min_dim = float(np.min(obj_model.aabb_max - obj_model.aabb_min))
        obj_height = float(obj_model.aabb_max[2] - self.table_z)

        eval_results: List[Dict[str, object]] = []
        n_screened = 0
        vf_supported_filter = norm_filter in ("", "auto", "all", "precision_pinch", "side_barrel_wrap", "top_envelop_wrap", "bar_top_wrap")
        use_vf = (engine_norm == "vector_field") and (exact_mode_id is None) and vf_supported_filter

        if use_vf:
            vf_evals, vf_screened = self._plan_vector_field_candidates(
                obj_model=obj_model,
                scene_sdf=scene_sdf,
                body_name=body_name,
                style_norm=style_norm,
                unused_norm=unused_norm,
                norm_filter=norm_filter,
                mean_mu_obj=mean_mu_obj,
                obj_height=obj_height,
                grip_force_override=grip_force_override,
                grasp_seed=int(grasp_seed),
                vf_field_type=vf_field_type,
                vf_solver=vf_solver,
                vf_preset=vf_preset,
                vf_decay_lambda=vf_decay_lambda,
                vf_oppose_weight=vf_oppose_weight,
                vf_spiral_loop_weight=vf_spiral_loop_weight,
                return_all=return_all,
            )
            eval_results.extend(vf_evals)
            n_screened += vf_screened

        taught_part_bonus_map: Dict[str, float] = {}
        if use_human_snapshots and exact_mode_id is None and norm_filter in ("", "auto", "all"):
            snap_evals, snap_screened, taught_part_bonus_map = self._plan_human_snapshot_candidates(
                live_data=live_data,
                obj_model=obj_model,
                scene_sdf=scene_sdf,
                body_name=body_name,
                asset_id=asset_id,
                shape_label=shape_label or body_name,
                physics_type=physics_type,
                mean_mu_obj=mean_mu_obj,
                grip_force_override=grip_force_override,
                snapshot_dir=snapshot_dir,
                include_archetype_seeds=False,
                improv_level=improv_level,
                grasp_seed=int(grasp_seed),
                max_candidates=5,
            )
            eval_results.extend(snap_evals)
            n_screened += snap_screened

        need_manifold_fallback = (not use_vf) or (not eval_results)
        max_gpu_eval = 8 if return_all else 6
        if need_manifold_fallback:
            # 1. Seeded GPU Grasp-Manifold Sampling + Differentiable CUDA Optimization
            batch = sample_seeded_grasp_batch(
                obj_model,
                table_z=self.table_z,
                grasp_seed=int(grasp_seed),
                batch_size=32,
                grip_style=style_norm,
                unused_posture=unused_norm,
                topology_filter=norm_filter or None,
                clutter_obstacles=obstacles,
                exact_mode_id=exact_mode_id,
            )
            gpu_cands = self.gpu_optimizer.optimize(
                batch,
                obj_model,
                scene_sdf,
                n_iters=22,
                max_keep=10,
            )
            n_screened += len(gpu_cands)
        else:
            gpu_cands = []

        def _evaluate_gpu_candidates(
            cands: List,
            out_list: Optional[List[Dict[str, object]]] = None,
            max_eval: int = max_gpu_eval,
        ) -> None:
            target_list = eval_results if out_list is None else out_list
            ik_entries = []
            gpu_rej: Dict[str, int] = {
                "ik_err": 0,
                "grasp_col": 0,
                "grasp_clr": 0,
                "pre_col": 0,
                "pre_clr": 0,
                "transit_col": 0,
                "lift_ik_fail": 0,
            }
            for cand in cands:
                if len(ik_entries) >= max_eval + 2:
                    break
                if (not cand.uses_palm) and obj_height < 0.04:
                    standoff = np.array([0.0, 0.0, 0.070], dtype=np.float64)
                elif cand.palm_rot[2, 1] > 0.35:
                    stand_z = max(0.11, float(obj_model.aabb_max[2] - cand.target_pt[2]) + 0.065)
                    standoff = np.array([0.0, 0.0, stand_z], dtype=np.float64)
                else:
                    a_dir = -cand.palm_rot[:, 1]
                    standoff = -0.10 * np.array([a_dir[0], a_dir[1], 0.0], dtype=np.float64) + np.array([0.0, 0.0, 0.06])

                q_grasp, q_pre, _, p_err, r_err = self.planner.solve_oriented_grasp_ik(
                    cand.palm_pos,
                    cand.palm_rot,
                    standoff_vec=standoff,
                    pos_tol=0.005,
                    rot_tol=0.08,
                    max_iters=40,
                )
                if p_err > 0.025 or r_err > 0.32:
                    gpu_rej["ik_err"] += 1
                    continue
                ik_entries.append((cand, q_grasp, q_pre, standoff, p_err, r_err))

            if not ik_entries:
                log_event(
                    "planner.manifold",
                    "manifold_ik_empty",
                    f"Manifold IK rejected all {len(cands)} GPU candidates for '{body_name}'",
                    level=logging.DEBUG,
                    rejections=gpu_rej,
                )
                return

            preshape_items = [
                {
                    "palm_pos": e[0].palm_pos,
                    "palm_rot": e[0].palm_rot,
                    "q_hand_contact": e[0].q_hand_contact,
                    "active_anchor_mask": e[0].active_anchor_mask,
                    "active_digit_mask": e[0].active_digit_mask,
                    "unused_target_q": e[0].unused_target_q,
                    "local_width": e[0].local_width,
                    "standoff_vec": e[3],
                }
                for e in ik_entries
            ]
            q_h_pres = self.motion_planner.compute_procedural_preshape_batch(preshape_items, scene_sdf)

            before_cnt = len(target_list)
            for (cand, q_grasp, q_pre, _, p_err, r_err), q_h_pre in zip(ik_entries, q_h_pres):
                if len(target_list) >= max_eval:
                    break

                # Enforce strict wrist-camera & arm clearance + non-collision at BOTH q_grasp and q_pre
                self._set_scratch_pose(q_grasp, q_h_pre, full_forward=True)
                t_col_g, s_col_g = self._has_env_or_self_collision(obj_model.body_id)
                clrs_g = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
                if s_col_g or ((cand.uses_palm or obj_height >= 0.022) and t_col_g):
                    gpu_rej["grasp_col"] += 1
                    continue
                if clrs_g["min_wrist_cam_clear_m"] < 0.016 or clrs_g["min_arm_clear_m"] < 0.010:
                    gpu_rej["grasp_clr"] += 1
                    continue

                self._set_scratch_pose(q_pre, q_h_pre, full_forward=True)
                t_col_p, s_col_p = self._has_env_or_self_collision(obj_model.body_id)
                clrs_p = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
                if t_col_p or s_col_p:
                    gpu_rej["pre_col"] += 1
                    continue
                if clrs_p["min_wrist_cam_clear_m"] < 0.016 or clrs_p["min_arm_clear_m"] < 0.010:
                    gpu_rej["pre_clr"] += 1
                    continue
                q_tr_mid = 0.5 * (self.planner.FRANKA_HOME + q_pre)
                self._set_scratch_pose(q_tr_mid, q_h_pre, full_forward=True)
                t_col_m, s_col_m = self._has_env_or_self_collision(obj_model.body_id)
                if t_col_m or s_col_m:
                    gpu_rej["transit_col"] += 1
                    continue

                wq = self.wrench_analyzer.evaluate_grasp(
                    contact_pts=cand.act_pts,
                    contact_normals_in=cand.act_n_in,
                    contact_mus=cand.act_mus,
                    mass=obj_model.mass,
                    com_world=obj_model.com_world,
                    char_radius=obj_model.char_radius,
                    compute_q1=True,
                )
                q_h_grasp, force_scale = self.motion_planner.compute_jacobian_force_squeeze(
                    self._scratch,
                    cand.q_hand_contact,
                    cand.act_zone_indices,
                    cand.act_n_in,
                    wq.per_contact_normal_N,
                    cand.active_digit_mask,
                    cand.uses_palm,
                    mean_mu_obj,
                    obj_model.mass,
                    override_scale=grip_force_override,
                    palm_pos=cand.palm_pos,
                    palm_rot=cand.palm_rot,
                    act_anchor_indices=cand.act_anchor_indices,
                    act_anchor_sdfs=cand.act_anchor_sdfs,
                )

                q_lift = self._solve_safe_lift_ik(
                    cand.palm_pos, cand.palm_rot, q_grasp, q_h_grasp, obj_model.body_id, scene_sdf
                )
                if q_lift is None:
                    gpu_rej["lift_ik_fail"] += 1
                    continue

                # Ground-truth sub-part attribution nearest optimized contact centroid
                c_mean = np.mean(cand.act_pts, axis=0)
                nearest_sp = min(obj_model.sub_parts, key=lambda sp: float(np.linalg.norm(sp.center_world - c_mean)))
                part_name = nearest_sp.geom_name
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
                cov_score = float(np.clip(0.60 * zone_frac + 0.25 * (1.0 if (has_thumb or cand.uses_palm) else 0.5) + (0.15 if cand.uses_palm else 0.10), 0.0, 1.0))
                torque_ok = bool(wq.gravity_feasible and (wq.min_total_normal_force_N <= 22.0 * max(1, len(cand.act_pts))))
                kin_comfort = float(np.clip(1.0 - (p_err / 0.025) - 0.5 * (r_err / 0.32), 0.0, 1.0))
                clear_score = float(np.clip(min(clrs_g["min_wrist_cam_clear_m"], clrs_p["min_wrist_cam_clear_m"]) / 0.04, 0.2, 1.0))
                com_bal = float(np.clip(1.0 - wq.com_torque_ratio, 0.0, 1.0))
                is_articulated = any(not getattr(sp, "is_root_body", True) for sp in obj_model.sub_parts)
                prior_b = 0.04 if nearest_sp.is_slender_handle else 0.0
                if is_articulated and obj_model.mass >= 0.20:
                    prior_b += 0.12 if getattr(nearest_sp, "is_root_body", True) else -0.14

                score = self._score_grasp_candidate(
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
                    style_norm=style_norm,
                    com_dist_norm=com_dist_norm,
                    local_len=float(nearest_sp.grasp_length),
                    is_compact_round=is_c_round,
                    has_thumb=has_thumb,
                )
                act_digits = tuple(DIGIT_NAMES[d] for d in range(5) if cand.active_digit_mask[d])
                min_cam_c = float(min(clrs_g["min_wrist_cam_clear_m"], clrs_p["min_wrist_cam_clear_m"], cand.min_wrist_cam_clear_m))
                j4_slew = abs(float(q_pre[4] - self.planner.FRANKA_HOME[4]))
                if j4_slew > 2.6:
                    score -= 0.22 * (j4_slew - 2.6)
                target_list.append({
                    "topology": cand.mode_id,
                    "part_name": part_name,
                    "target_pt": c_mean,
                    "palm_pos": cand.palm_pos.copy(),
                    "palm_rot": cand.palm_rot.copy(),
                    "q_pre": q_pre,
                    "q_grasp": q_grasp,
                    "q_lift": q_lift,
                    "q_h_pre": q_h_pre,
                    "q_h_grasp": q_h_grasp,
                    "force_scale": force_scale,
                    "wq": wq,
                    "cov_zones": cov_zones,
                    "cov_score": cov_score,
                    "torque_ok": torque_ok,
                    "score": score,
                    "sim_verified": False,
                    "finger_subset": cand.mode_id,
                    "active_digits": act_digits,
                    "engagement_level": cand.engagement_level,
                    "unused_posture": cand.unused_style,
                    "min_cam_clear": min_cam_c,
                    "arm_transit_waypoints": None,
                })
            nz_gpu_rej = {k: v for k, v in gpu_rej.items() if v > 0}
            log_event(
                "planner.manifold",
                "manifold_candidates_filtered",
                f"Manifold evaluator kept {len(target_list) - before_cnt}/{len(ik_entries)} IK candidates on '{body_name}'",
                level=logging.DEBUG,
                body_name=body_name,
                kept=len(target_list) - before_cnt,
                rejections=nz_gpu_rej,
            )

        if gpu_cands:
            _evaluate_gpu_candidates(gpu_cands)

        def _append_legacy_safety_candidates(max_legacy: int = 3) -> None:
            nonlocal n_screened
            legacy_cands = self._generate_grasp_candidates(
                obj_model,
                obstacles,
                allow_heavy_pinch=False,
                topology_filter=norm_filter or None,
            )
            n_screened += len(legacy_cands[:max_legacy])
            for cand in legacy_cands[:max_legacy]:
                q_grasp, q_pre, _, p_err, r_err = self.planner.solve_oriented_grasp_ik(
                    cand["palm_pos"],
                    cand["palm_rot"],
                    standoff_vec=cand["standoff"],
                    pos_tol=0.005,
                    rot_tol=0.08,
                    max_iters=40,
                )
                if p_err > 0.025 or r_err > 0.32:
                    continue

                self._set_scratch_pose(q_grasp, _HAND_OPEN_WRAP, full_forward=True)
                t_col_g, s_col_g = self._has_env_or_self_collision(obj_model.body_id)
                clrs_g = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
                if t_col_g or s_col_g or clrs_g["min_wrist_cam_clear_m"] < 0.016 or clrs_g["min_arm_clear_m"] < 0.010:
                    continue

                self._set_scratch_pose(q_pre, _HAND_OPEN_WRAP, full_forward=True)
                t_col_p, s_col_p = self._has_env_or_self_collision(obj_model.body_id)
                clrs_p = self.robot_kin.check_clearances_from_mjdata(self._scratch, scene_sdf, include_hand_env=False)
                if t_col_p or s_col_p or clrs_p["min_wrist_cam_clear_m"] < 0.016 or clrs_p["min_arm_clear_m"] < 0.010:
                    continue

                q_h_pre, q_h_contact, act_pts, act_n_in, act_mus, act_idx, act_sids = self._contact_adaptive_close(
                    q_grasp, obj_model, mode=cand["mode"]
                )
                wq = self.wrench_analyzer.evaluate_grasp(
                    contact_pts=act_pts,
                    contact_normals_in=act_n_in,
                    contact_mus=act_mus,
                    mass=obj_model.mass,
                    com_world=obj_model.com_world,
                    char_radius=obj_model.char_radius,
                    compute_q1=True,
                )
                cov_score, torque_ok = self._compute_coverage_and_torques(
                    act_idx, act_pts, act_sids, act_n_in, wq, obj_model.com_world
                )
                q_h_grasp, force_scale = self._calibrate_grip_overshoot(
                    q_h_contact,
                    cand["mode"],
                    wq,
                    mean_mu_obj,
                    obj_model.mass,
                    override_scale=grip_force_override,
                )
                q_lift = self._solve_safe_lift_ik(
                    cand["palm_pos"], cand["palm_rot"], q_grasp, q_h_grasp, obj_model.body_id, scene_sdf
                )
                if q_lift is None:
                    continue

                kin_comfort = float(np.clip(1.0 - (p_err / 0.025) - 0.5 * (r_err / 0.32), 0.0, 1.0))
                clear_score = float(np.clip((cand["palm_pos"][2] - self.table_z) / 0.08, 0.2, 1.0))
                com_bal = float(np.clip(1.0 - wq.com_torque_ratio, 0.0, 1.0))
                score = self._score_grasp_candidate(
                    wq=wq,
                    cov_score=cov_score,
                    torque_ok=torque_ok,
                    com_bal=com_bal,
                    clear_score=clear_score,
                    kin_comfort=kin_comfort,
                    prior_bonus=float(cand["prior_bonus"]),
                    engagement_level="palm_power",
                    local_width=float(obj_model.char_radius * 1.4),
                    obj_model=obj_model,
                    mean_mu_obj=mean_mu_obj,
                    style_norm=style_norm,
                )
                min_cam_c = float(min(clrs_g["min_wrist_cam_clear_m"], clrs_p["min_wrist_cam_clear_m"]))
                eval_results.append({
                    "topology": str(cand["topology"]),
                    "part_name": str(cand["part_name"]),
                    "target_pt": cand["target_pt"].copy(),
                    "palm_pos": cand["palm_pos"].copy(),
                    "palm_rot": cand["palm_rot"].copy(),
                    "q_pre": q_pre,
                    "q_grasp": q_grasp,
                    "q_lift": q_lift,
                    "q_h_pre": q_h_pre,
                    "q_h_grasp": q_h_grasp,
                    "force_scale": force_scale,
                    "wq": wq,
                    "cov_zones": int(len(act_idx)),
                    "cov_score": cov_score,
                    "torque_ok": torque_ok,
                    "score": score,
                    "sim_verified": False,
                    "finger_subset": str(cand["topology"]),
                    "active_digits": ("TH", "FF", "MF", "RF", "LF"),
                    "engagement_level": "palm_power",
                    "unused_posture": "relaxed_extended",
                    "min_cam_clear": min_cam_c,
                    "arm_transit_waypoints": None,
                })

        # 2. Hybrid Analytical Safety Net for heavy/wide/legacy-filtered default power grasps
        legacy_wrap_filters = ("bar_top_wrap", "side_barrel_wrap", "top_envelop_wrap", "com_top_wrap", "ref_top_wrap", "antipodal_surface")
        n_gpu_grav = sum(1 for r in eval_results if r["wq"].gravity_feasible)
        use_legacy_safety = (
            exact_mode_id is None
            and style_norm in ("auto", "palm_power")
            and int(grasp_seed) == 0
            and unused_norm == "relaxed_extended"
            and (
                (need_manifold_fallback and obj_model.mass > 0.06 and obj_min_dim > 0.016 and n_gpu_grav < 3)
                or (norm_filter in legacy_wrap_filters and not use_vf)
                or len(eval_results) < (1 if use_vf else 2)
            )
        )
        if use_legacy_safety:
            _append_legacy_safety_candidates(max_legacy=3)

        obj_init_pos = live_data.xpos[obj_model.body_id].copy()

        def _verify_eval_list(items: List[Dict[str, object]], max_verify_count: Optional[int] = None) -> None:
            if not (verify_in_sim and top_k_verify > 0 and items):
                return
            if max_verify_count is not None:
                n_ver = min(int(max_verify_count), len(items))
            else:
                max_cap = self.warp_verifier.max_worlds if int(top_k_verify) <= self.warp_verifier.max_worlds else 8
                n_ver = min(max(int(top_k_verify), self.warp_verifier.max_worlds), max_cap, len(items))
            ver_indices: List[int] = []
            seen_modes = set()
            for i_e in range(min(3, n_ver)):
                r = items[i_e]
                ver_indices.append(i_e)
                seen_modes.add((r["engagement_level"], r["finger_subset"], r["part_name"]))
            for i_e, r in enumerate(items):
                if len(ver_indices) >= n_ver:
                    break
                if i_e in ver_indices:
                    continue
                key = (r["engagement_level"], r["finger_subset"], r["part_name"])
                if key not in seen_modes:
                    ver_indices.append(i_e)
                    seen_modes.add(key)
            for i_e in range(len(items)):
                if len(ver_indices) >= n_ver:
                    break
                if i_e not in ver_indices:
                    ver_indices.append(i_e)

            payloads = [
                {
                    "q_arm_pre": items[i_e]["q_pre"],
                    "q_arm_grasp": items[i_e]["q_grasp"],
                    "q_arm_lift": items[i_e]["q_lift"],
                    "q_hand_pre": items[i_e]["q_h_pre"],
                    "q_hand_grasp": items[i_e]["q_h_grasp"],
                }
                for i_e in ver_indices
            ]
            v_results = self.warp_verifier.verify_batch(
                live_data,
                body_name,
                payloads,
                scene_sdf,
                obj_init_pos,
                scratch_data=self._scratch,
            )
            for i_e, vr in zip(ver_indices, v_results):
                items[i_e]["sim_verified"] = bool(vr.sim_verified)
                items[i_e]["two_sided_hold"] = bool(vr.two_sided_hold)
                items[i_e]["hold_opp_angle_deg"] = float(vr.hold_opp_angle_deg)
                items[i_e]["min_cam_clear"] = float(min(items[i_e]["min_cam_clear"], vr.min_wrist_cam_clear_m))

        if eval_results:
            if taught_part_bonus_map:
                for r_tb in eval_results:
                    if not r_tb.get("_part_bonus_applied"):
                        pb = float(taught_part_bonus_map.get(str(r_tb.get("part_name", "")), 0.0))
                        if pb > 0.0:
                            r_tb["score"] = float(r_tb["score"]) + pb
                        r_tb["_part_bonus_applied"] = True
            eval_results.sort(key=lambda r: (int(r["wq"].gravity_feasible or (r.get("grabability_metrics") is not None and r["grabability_metrics"].is_grabbed)), r["score"]), reverse=True)
            _verify_eval_list(eval_results)

        is_thin_rod, p_ax_xy, _, _ = self._measure_horizontal_rod_geometry(obj_model, self.table_z)
        needs_thin_fallback = (
            (not eval_results)
            or (
                verify_in_sim
                and top_k_verify > 0
                and (not any(r["sim_verified"] and r.get("two_sided_hold", False) for r in eval_results))
            )
        )
        if (
            is_thin_rod
            and (obj_model.mass <= 0.08 or (needs_thin_fallback and obj_model.mass <= 0.48))
            and exact_mode_id is None
            and style_norm in ("auto", "3f_tripod", "4f_5f_precision", "2f_pinch")
            and needs_thin_fallback
        ):
            thin_evals = self._plan_thin_rod_tripod_candidates(
                obj_model=obj_model,
                scene_sdf=scene_sdf,
                body_name=body_name,
                p_ax_xy=p_ax_xy,
                mean_mu_obj=mean_mu_obj,
                unused_norm=unused_norm,
                max_candidates=12,
            )
            if thin_evals:
                n_screened += len(thin_evals)
                if verify_in_sim and top_k_verify > 0:
                    _verify_eval_list(thin_evals, max_verify_count=len(thin_evals))
                eval_results.extend(thin_evals)

        if (
            (getattr(obj_model, "is_deformable", False) or obj_height <= 0.025)
            and exact_mode_id is None
            and style_norm in ("auto", "3f_tripod", "4f_5f_precision", "2f_pinch")
            and (
                (not eval_results)
                or (
                    verify_in_sim
                    and top_k_verify > 0
                    and (not any(r["sim_verified"] and r.get("two_sided_hold", False) for r in eval_results))
                )
            )
        ):
            sheet_evals = self._plan_flat_sheet_pinch_candidates(
                obj_model=obj_model,
                scene_sdf=scene_sdf,
                body_name=body_name,
                mean_mu_obj=mean_mu_obj,
                unused_norm=unused_norm,
                max_candidates=12,
            )
            if sheet_evals:
                n_screened += len(sheet_evals)
                if verify_in_sim and top_k_verify > 0:
                    _verify_eval_list(sheet_evals, max_verify_count=len(sheet_evals))
                eval_results.extend(sheet_evals)

        # If Vector-Field ran with Micro-Sim ON and none verified with 2-sided hold, run legacy safety + manifold fallback once
        if use_vf and verify_in_sim and top_k_verify > 0 and (not any(r["sim_verified"] and r.get("two_sided_hold", False) for r in eval_results)):
            log_anomaly(
                "planner.pick",
                "VF_TO_MANIFOLD_FALLBACK",
                f"VF candidates had 0 sim-verified plans on '{body_name}'; invoking manifold/legacy fallback",
                severity="WARNING",
                body_name=body_name,
                n_vf=len(eval_results),
            )
            if style_norm in ("auto", "palm_power") and int(grasp_seed) == 0 and unused_norm == "relaxed_extended":
                _append_legacy_safety_candidates(max_legacy=3)
            fb_batch = sample_seeded_grasp_batch(
                obj_model,
                table_z=self.table_z,
                grasp_seed=int(grasp_seed),
                batch_size=32,
                grip_style=style_norm,
                unused_posture=unused_norm,
                topology_filter=norm_filter or None,
                clutter_obstacles=obstacles,
                exact_mode_id=exact_mode_id,
            )
            fb_cands = self.gpu_optimizer.optimize(fb_batch, obj_model, scene_sdf, n_iters=22, max_keep=10)
            n_screened += len(fb_cands)
            fb_evals: List[Dict[str, object]] = []
            _evaluate_gpu_candidates(fb_cands, out_list=fb_evals, max_eval=max_gpu_eval)
            eval_results.extend(fb_evals)
            if eval_results:
                eval_results.sort(key=lambda r: (int(r["wq"].gravity_feasible), r["score"]), reverse=True)
                _verify_eval_list(eval_results)

        if (
            use_vf
            and verify_in_sim
            and top_k_verify > 0
            and (not any(r["sim_verified"] and r.get("two_sided_hold", False) for r in eval_results))
        ):
            alt_vf_evals, alt_vf_screened = self._plan_vector_field_candidates(
                obj_model=obj_model,
                scene_sdf=scene_sdf,
                body_name=body_name,
                style_norm=style_norm,
                unused_norm=unused_norm,
                norm_filter=norm_filter,
                mean_mu_obj=mean_mu_obj,
                obj_height=obj_height,
                grip_force_override=grip_force_override,
                grasp_seed=int(grasp_seed) + 1,
                vf_field_type=vf_field_type,
                vf_solver=vf_solver,
                vf_preset=vf_preset,
                vf_decay_lambda=vf_decay_lambda,
                vf_oppose_weight=vf_oppose_weight,
                vf_spiral_loop_weight=vf_spiral_loop_weight,
                return_all=False,
            )
            if alt_vf_evals:
                n_screened += alt_vf_screened
                alt_vf_evals.sort(
                    key=lambda r: (
                        int(
                            r["wq"].gravity_feasible
                            or (r.get("grabability_metrics") is not None and r["grabability_metrics"].is_grabbed)
                        ),
                        r["score"],
                    ),
                    reverse=True,
                )
                _verify_eval_list(alt_vf_evals)
                eval_results.extend(alt_vf_evals)

        if (
            use_human_snapshots
            and exact_mode_id is None
            and (
                (not eval_results)
                or (
                    verify_in_sim
                    and top_k_verify > 0
                    and (not any(r["sim_verified"] and r.get("two_sided_hold", False) for r in eval_results))
                )
            )
        ):
            arch_evals, arch_screened, arch_bonuses = self._plan_human_snapshot_candidates(
                live_data=live_data,
                obj_model=obj_model,
                scene_sdf=scene_sdf,
                body_name=body_name,
                asset_id=asset_id,
                shape_label=shape_label or body_name,
                physics_type=physics_type,
                mean_mu_obj=mean_mu_obj,
                grip_force_override=grip_force_override,
                snapshot_dir=snapshot_dir,
                include_archetype_seeds=True,
                improv_level=improv_level,
                grasp_seed=int(grasp_seed),
                max_candidates=4,
            )
            for k_b, v_b in arch_bonuses.items():
                taught_part_bonus_map.setdefault(k_b, v_b)
            if arch_evals:
                n_screened += arch_screened
                if verify_in_sim and top_k_verify > 0:
                    _verify_eval_list(arch_evals, max_verify_count=len(arch_evals))
                eval_results.extend(arch_evals)

        needs_auto_palm_retry = (
            style_norm == "auto"
            and exact_mode_id is None
            and (
                (not eval_results)
                or (verify_in_sim and top_k_verify > 0 and not any(r["sim_verified"] for r in eval_results))
            )
            and (obj_model.mass >= 0.12 or mean_mu_obj <= 0.45 or obj_min_dim >= 0.042)
        )
        if needs_auto_palm_retry:
            log_anomaly(
                "planner.pick",
                "AUTO_PALM_RETRY_INVOKED",
                f"Retrying palm_power grasp synthesis for '{body_name}' (m={obj_model.mass:.2f}kg, mu={mean_mu_obj:.2f}, min_dim={obj_min_dim:.3f}m)",
                severity="WARNING",
                body_name=body_name,
                mass_kg=round(obj_model.mass, 3),
                mu=round(mean_mu_obj, 3),
            )
            auto_palm_batch = sample_seeded_grasp_batch(
                obj_model,
                table_z=self.table_z,
                grasp_seed=int(grasp_seed),
                batch_size=32,
                grip_style="palm_power",
                unused_posture=unused_norm,
                topology_filter=norm_filter or None,
                clutter_obstacles=obstacles,
                exact_mode_id=None,
            )
            auto_palm_cands = self.gpu_optimizer.optimize(
                auto_palm_batch,
                obj_model,
                scene_sdf,
                n_iters=20 if not return_all else 22,
                max_keep=14,
            )
            auto_palm_cands.sort(key=lambda c: 0 if c.mode_id == "power_palm_wrap" else 1)
            n_screened += len(auto_palm_cands)
            auto_palm_evals: List[Dict[str, object]] = []
            _evaluate_gpu_candidates(auto_palm_cands, out_list=auto_palm_evals, max_eval=max_gpu_eval)
            if auto_palm_evals:
                auto_palm_evals.sort(key=lambda r: (int(r["wq"].gravity_feasible), r["score"]), reverse=True)
                _verify_eval_list(auto_palm_evals)
                if (not eval_results) or any(r["sim_verified"] for r in auto_palm_evals):
                    eval_results.extend(auto_palm_evals)

        has_articulated_children = any(not getattr(sp, "is_root_body", True) for sp in obj_model.sub_parts)
        needs_root_only_retry = (
            has_articulated_children
            and obj_model.mass >= 0.15
            and exact_mode_id is None
            and verify_in_sim
            and top_k_verify > 0
            and (not any(r["sim_verified"] and r.get("two_sided_hold", False) for r in eval_results))
        )
        if needs_root_only_retry:
            root_obj = ObjectPhysicsModel.from_mujoco(
                self.model,
                self._scratch,
                body_name,
                table_z=self.table_z,
                num_surface_points=512,
                root_only=True,
            )
            root_batch = sample_seeded_grasp_batch(
                root_obj,
                table_z=self.table_z,
                grasp_seed=int(grasp_seed),
                batch_size=32,
                grip_style="palm_power" if obj_model.mass >= 0.25 else style_norm,
                unused_posture=unused_norm,
                topology_filter=norm_filter or None,
                clutter_obstacles=obstacles,
                exact_mode_id=None,
            )
            root_cands = self.gpu_optimizer.optimize(
                root_batch,
                root_obj,
                scene_sdf,
                n_iters=22,
                max_keep=12,
            )
            n_screened += len(root_cands)
            root_evals: List[Dict[str, object]] = []
            _evaluate_gpu_candidates(root_cands, out_list=root_evals, max_eval=max_gpu_eval)
            if root_evals:
                root_evals.sort(key=lambda r: (int(r["wq"].gravity_feasible), r["score"]), reverse=True)
                _verify_eval_list(root_evals, max_verify_count=len(root_evals))
                eval_results.extend(root_evals)

        needs_palm_cage_retry = (
            style_norm == "palm_power"
            and exact_mode_id is None
            and (
                (not eval_results)
                or (verify_in_sim and top_k_verify > 0 and not any(r["sim_verified"] for r in eval_results))
                or ((not verify_in_sim or top_k_verify <= 0) and not any(r["wq"].gravity_feasible for r in eval_results))
            )
        )
        if needs_palm_cage_retry:
            log_anomaly(
                "planner.pick",
                "PALM_CAGE_RETRY_INVOKED",
                f"palm_power lacked verified candidates on '{body_name}'; retrying 4f_5f_precision",
                severity="WARNING",
                body_name=body_name,
            )
            retry_batch = sample_seeded_grasp_batch(
                obj_model,
                table_z=self.table_z,
                grasp_seed=int(grasp_seed),
                batch_size=32,
                grip_style="4f_5f_precision",
                unused_posture=unused_norm,
                topology_filter=norm_filter or None,
                clutter_obstacles=obstacles,
                exact_mode_id=None,
            )
            retry_cands = self.gpu_optimizer.optimize(
                retry_batch,
                obj_model,
                scene_sdf,
                n_iters=20 if not return_all else 22,
                max_keep=10,
            )
            n_screened += len(retry_cands)
            retry_evals: List[Dict[str, object]] = []
            _evaluate_gpu_candidates(retry_cands, out_list=retry_evals, max_eval=max_gpu_eval)
            if retry_evals:
                retry_evals.sort(key=lambda r: (int(r["wq"].gravity_feasible), r["score"]), reverse=True)
                _verify_eval_list(retry_evals)
                eval_results.extend(retry_evals)

        needs_palm_tripod_retry = (
            style_norm == "palm_power"
            and exact_mode_id is None
            and (
                (not eval_results)
                or (verify_in_sim and top_k_verify > 0 and not any(r["sim_verified"] for r in eval_results))
                or ((not verify_in_sim or top_k_verify <= 0) and not any(r["wq"].gravity_feasible for r in eval_results))
            )
        )
        if needs_palm_tripod_retry:
            log_anomaly(
                "planner.pick",
                "PALM_TRIPOD_RETRY_INVOKED",
                f"palm_power retrying 3f_tripod on '{body_name}'",
                severity="WARNING",
                body_name=body_name,
            )
            retry3_batch = sample_seeded_grasp_batch(
                obj_model,
                table_z=self.table_z,
                grasp_seed=int(grasp_seed),
                batch_size=32,
                grip_style="3f_tripod",
                unused_posture=unused_norm,
                topology_filter=norm_filter or None,
                clutter_obstacles=obstacles,
                exact_mode_id=None,
            )
            retry3_cands = self.gpu_optimizer.optimize(
                retry3_batch,
                obj_model,
                scene_sdf,
                n_iters=20 if not return_all else 22,
                max_keep=10,
            )
            n_screened += len(retry3_cands)
            retry3_evals: List[Dict[str, object]] = []
            _evaluate_gpu_candidates(retry3_cands, out_list=retry3_evals, max_eval=max_gpu_eval)
            if retry3_evals:
                retry3_evals.sort(key=lambda r: (int(r["wq"].gravity_feasible), r["score"]), reverse=True)
                _verify_eval_list(retry3_evals)
                eval_results.extend(retry3_evals)

        if not eval_results:
            log_anomaly(
                "planner.pick",
                "FALLBACK_TOP_RESORT",
                f"All grasp synthesis stages failed for '{body_name}'; resorting to unverified fallback_top IK!",
                severity="ERROR",
                hint="Inspect object pose/clutter/limits; no kinematically collision-free grasp candidate succeeded.",
                body_name=body_name,
                mass_kg=round(obj_model.mass, 3),
                mu=round(mean_mu_obj, 3),
                engine=engine_norm,
                style=style_norm,
                seed=int(grasp_seed),
                n_screened=n_screened,
            )
            qg, qp = self.planner.solve_grasp_ik(obj_model.com_world, z_offset=0.095)
            ql = np.clip(0.55 * qp + 0.45 * self.planner.FRANKA_HOME, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
            dummy_wq = WrenchQuality(False, False, float("inf"), 0.0, 0.0, 1.0, np.zeros(0), 100.0)
            return [GraspPlan(
                success=False,
                topology="fallback_top",
                part_name=obj_model.sub_parts[0].geom_name,
                q_arm_pre=qp,
                q_arm_grasp=qg,
                q_arm_lift=ql,
                q_hand_pre=_HAND_OPEN_WRAP.copy(),
                q_hand_grasp=self.planner.HAND_GRASP_WRAP_18D.copy(),
                grip_force_scale=0.35,
                palm_pos=obj_model.com_world + np.array([0.0, 0.0, 0.10]),
                palm_rot=np.eye(3),
                wrench_quality=dummy_wq,
                coverage_zones=0,
                coverage_score=0.0,
                torque_feasible=False,
                total_score=-2.0,
                sim_verified=False,
                candidates_evaluated=n_screened,
                planning_ms=(time.perf_counter() - t0) * 1000.0,
                target_grasp_point=obj_model.com_world.copy(),
                grasp_seed=int(grasp_seed),
                finger_subset="fallback_top",
                active_digits=("TH", "FF", "MF", "RF", "LF"),
                engagement_level="palm_power",
                unused_posture=unused_norm,
                min_wrist_cam_clearance_m=0.03,
            )]

        if taught_part_bonus_map:
            for r_tb in eval_results:
                if not r_tb.get("_part_bonus_applied"):
                    pb = float(taught_part_bonus_map.get(str(r_tb.get("part_name", "")), 0.0))
                    if pb > 0.0:
                        r_tb["score"] = float(r_tb["score"]) + pb
                    r_tb["_part_bonus_applied"] = True

        eval_results.sort(
            key=lambda r: (
                int(r["sim_verified"] and r.get("two_sided_hold", False) and r.get("hold_opp_angle_deg", 0.0) >= 128.0),
                int(r["sim_verified"] and r.get("two_sided_hold", False) and r.get("hold_opp_angle_deg", 120.0) >= 120.0),
                int(r["sim_verified"] and r.get("two_sided_hold", False)),
                int(r["sim_verified"]),
                int(r["wq"].gravity_feasible or (r.get("grabability_metrics") is not None and r["grabability_metrics"].is_grabbed)),
                r["score"] + (0.002 * min(float(r.get("hold_opp_angle_deg", 0.0)), 160.0) if r["sim_verified"] and r.get("two_sided_hold", False) else 0.0),
            ),
            reverse=True,
        )

        # 4. Synthesize collision-free 7-DoF arm + wrist-camera transit spline for top plans
        n_spline = min(len(eval_results), 3 if return_all else 1)
        for i_s in range(n_spline):
            r = eval_results[i_s]
            wpts, _, min_cam_tr, _ = self.motion_planner.plan_collision_free_arm_trajectory(
                self.planner.FRANKA_HOME,
                r["q_pre"],
                r["q_grasp"],
                r["q_lift"],
                r["q_h_pre"],
                scene_sdf,
                n_transit_knots=9,
            )
            r["arm_transit_waypoints"] = wpts
            r["min_cam_clear"] = float(min(r["min_cam_clear"], min_cam_tr))

        planning_ms = (time.perf_counter() - t0) * 1000.0
        n_verified = sum(1 for r in eval_results if r["sim_verified"])
        n_grav_ok = sum(1 for r in eval_results if r["wq"].gravity_feasible)
        top_preview = [
            {
                "idx": i,
                "topo": str(r["topology"]),
                "part": str(r["part_name"]),
                "q1": round(float(r["wq"].q1_score), 3),
                "sim": bool(r["sim_verified"]),
                "score": round(float(r["score"]), 3),
                "cam_mm": round(float(r["min_cam_clear"]) * 1000.0, 1),
            }
            for i, r in enumerate(eval_results[:3])
        ]
        log_event(
            "planner.pick",
            "planning_summary",
            (
                f"Planned {len(eval_results)} candidates for '{body_name}' (engine={engine_norm}, m={obj_model.mass:.2f}kg, mu={mean_mu_obj:.2f}) "
                f"in {planning_ms:.0f} ms | verified={n_verified}/{len(eval_results)} grav_ok={n_grav_ok}"
            ),
            level=logging.INFO,
            body_name=body_name,
            mass_kg=round(obj_model.mass, 3),
            mu=round(mean_mu_obj, 3),
            engine=engine_norm,
            style=style_norm,
            seed=int(grasp_seed),
            n_screened=n_screened,
            n_candidates=len(eval_results),
            n_verified=n_verified,
            planning_ms=round(planning_ms, 1),
            top3=top_preview,
        )
        if verify_in_sim and int(top_k_verify) > 0 and n_verified == 0:
            log_anomaly(
                "planner.pick",
                "NO_SIM_VERIFIED_GRASP",
                f"0/{len(eval_results)} ranked grasp plans passed Micro-Sim verification for '{body_name}'!",
                severity="WARNING",
                hint="Picked best fallback heuristic plan; execution may slip unless seed/pose/grip is adjusted.",
                body_name=body_name,
                top3=top_preview,
            )

        def _make_plan(r_eval: Dict[str, object]) -> GraspPlan:
            return GraspPlan(
                success=bool(
                    r_eval["wq"].gravity_feasible
                    or r_eval["sim_verified"]
                    or (r_eval.get("grabability_metrics") is not None and r_eval["grabability_metrics"].is_grabbed)
                ),
                topology=str(r_eval["topology"]),
                part_name=str(r_eval["part_name"]),
                q_arm_pre=r_eval["q_pre"],
                q_arm_grasp=r_eval["q_grasp"],
                q_arm_lift=r_eval["q_lift"],
                q_hand_pre=r_eval["q_h_pre"],
                q_hand_grasp=r_eval["q_h_grasp"],
                grip_force_scale=float(r_eval["force_scale"]),
                palm_pos=r_eval["palm_pos"],
                palm_rot=r_eval["palm_rot"],
                wrench_quality=r_eval["wq"],
                coverage_zones=int(r_eval["cov_zones"]),
                coverage_score=float(r_eval["cov_score"]),
                torque_feasible=bool(r_eval["torque_ok"]),
                total_score=float(r_eval["score"]),
                sim_verified=bool(r_eval["sim_verified"]),
                candidates_evaluated=n_screened,
                planning_ms=planning_ms,
                target_grasp_point=r_eval["target_pt"].copy(),
                grasp_seed=int(grasp_seed),
                finger_subset=str(r_eval["finger_subset"]),
                active_digits=tuple(r_eval["active_digits"]),
                engagement_level=str(r_eval["engagement_level"]),
                unused_posture=str(r_eval["unused_posture"]),
                arm_transit_waypoints=r_eval["arm_transit_waypoints"],
                min_wrist_cam_clearance_m=float(r_eval["min_cam_clear"]),
                grabability_result=r_eval.get("grabability_result"),
                grabability_metrics=r_eval.get("grabability_metrics"),
                wrap_angle_deg=float(r_eval.get("wrap_angle_deg", 0.0)),
                opposition_angle_deg=float(r_eval.get("opposition_angle_deg", 0.0)),
                is_closed_loop=bool(r_eval.get("is_closed_loop", False)),
                field_canceled_pct=float(r_eval.get("field_canceled_pct", 0.0)),
                vf_field_type=str(r_eval.get("vf_field_type", "")),
                vf_solver_name=str(r_eval.get("vf_solver_name", "")),
                vf_preset_name=str(r_eval.get("vf_preset_name", "")),
                keyframe_arm_waypoints=r_eval.get("keyframe_arm_waypoints"),
                keyframe_hand_waypoints=r_eval.get("keyframe_hand_waypoints"),
                keyframe_roles=r_eval.get("keyframe_roles"),
                grasp_keyframe_idx=int(r_eval.get("grasp_keyframe_idx", -1)),
                taught_insight_note=str(r_eval.get("taught_insight_note", "")),
            )

        selected = eval_results if return_all else eval_results[:1]
        return [_make_plan(r) for r in selected]

    def plan_pick(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        verify_in_sim: bool = True,
        top_k_verify: int = 5,
        grasp_seed: int = 0,
        grip_style: str = "auto",
        unused_posture: str = "relaxed_extended",
        grasp_engine: str = "vector_field",
        vf_field_type: str = "table_pinch",
        vf_solver: str = "multi_seed_rank",
        vf_preset: str = "auto",
        vf_decay_lambda: float = 0.025,
        vf_oppose_weight: float = 5.0,
        vf_spiral_loop_weight: float = 2.8,
        asset_id: str = "",
        shape_label: str = "",
        physics_type: str = "rigid",
        use_human_snapshots: bool = True,
        snapshot_dir: Optional[str] = None,
        improv_level: float = 0.35,
    ) -> GraspPlan:
        """
        Synthesizes the highest-scoring, physics-verified 25-DoF pick-and-lift plan
        for any MuJoCo body from its live geometry, CoM, mass, friction, and pose.
        """
        return self._plan_pick_impl(
            live_data=live_data,
            body_name=body_name,
            verify_in_sim=verify_in_sim,
            top_k_verify=top_k_verify,
            return_all=False,
            grasp_seed=grasp_seed,
            grip_style=grip_style,
            unused_posture=unused_posture,
            grasp_engine=grasp_engine,
            vf_field_type=vf_field_type,
            vf_solver=vf_solver,
            vf_preset=vf_preset,
            vf_decay_lambda=vf_decay_lambda,
            vf_oppose_weight=vf_oppose_weight,
            vf_spiral_loop_weight=vf_spiral_loop_weight,
            asset_id=asset_id,
            shape_label=shape_label,
            physics_type=physics_type,
            use_human_snapshots=use_human_snapshots,
            snapshot_dir=snapshot_dir,
            improv_level=improv_level,
        )[0]

    def plan_pick_candidates(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        verify_in_sim: bool = True,
        top_k_verify: int = 5,
        topology_filter: Optional[str] = None,
        grip_force_override: Optional[float] = None,
        grasp_seed: int = 0,
        grip_style: str = "auto",
        unused_posture: str = "relaxed_extended",
        exact_mode_id: Optional[str] = None,
        grasp_engine: str = "vector_field",
        vf_field_type: str = "table_pinch",
        vf_solver: str = "multi_seed_rank",
        vf_preset: str = "auto",
        vf_decay_lambda: float = 0.025,
        vf_oppose_weight: float = 5.0,
        vf_spiral_loop_weight: float = 2.8,
        asset_id: str = "",
        shape_label: str = "",
        physics_type: str = "rigid",
        use_human_snapshots: bool = True,
        snapshot_dir: Optional[str] = None,
        improv_level: float = 0.35,
    ) -> List[GraspPlan]:
        """Returns all ranked `GraspPlan` options with optional engine, style, seed, posture & grip override."""
        return self._plan_pick_impl(
            live_data=live_data,
            body_name=body_name,
            verify_in_sim=verify_in_sim,
            top_k_verify=top_k_verify,
            topology_filter=topology_filter,
            grip_force_override=grip_force_override,
            return_all=True,
            grasp_seed=grasp_seed,
            grip_style=grip_style,
            unused_posture=unused_posture,
            exact_mode_id=exact_mode_id,
            grasp_engine=grasp_engine,
            vf_field_type=vf_field_type,
            vf_solver=vf_solver,
            vf_preset=vf_preset,
            vf_decay_lambda=vf_decay_lambda,
            vf_oppose_weight=vf_oppose_weight,
            vf_spiral_loop_weight=vf_spiral_loop_weight,
            asset_id=asset_id,
            shape_label=shape_label,
            physics_type=physics_type,
            use_human_snapshots=use_human_snapshots,
            snapshot_dir=snapshot_dir,
            improv_level=improv_level,
        )

    def plan_place(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        target_surface_xyz: np.ndarray,
        hold_q_hand: np.ndarray,
        release_q_hand: Optional[np.ndarray] = None,
        approach_clearance: float = 0.11,
    ) -> PlacePlan:
        """
        Plans a CoM-compensated gentle placement trajectory using the held object's live
        in-hand geometry in palm coordinates, without hardcoded left-bin fallbacks.
        """
        self._copy_sim_to_scratch(live_data)
        obj_model = ObjectPhysicsModel.from_mujoco(self.model, self._scratch, body_name, table_z=self.table_z)
        scene_sdf = GPUSceneSDF.from_mujoco(
            self.model, self._scratch, obj_model, self.robot_body_ids, table_z=self.table_z, device=self.gpu_device
        )
        palm_now = self._scratch.xpos[self.palm_body_id].copy()
        palm_rot = self._scratch.xmat[self.palm_body_id].reshape(3, 3).copy()
        bottom_offset_z = max(0.006, float(palm_now[2] - obj_model.aabb_min[2]))

        target_xyz = np.asarray(target_surface_xyz, dtype=np.float64).reshape(3)
        obj_com_in_palm = palm_rot.T @ (obj_model.com_world - palm_now)
        if len(obj_model.surface_pts) > 0:
            surf_in_palm = (obj_model.surface_pts - palm_now[None, :]) @ palm_rot
        else:
            bmin, bmax = obj_model.aabb_min, obj_model.aabb_max
            corners_w = np.array(
                [[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])],
                dtype=np.float64,
            )
            surf_in_palm = (corners_w - palm_now[None, :]) @ palm_rot

        is_bin = bool(target_xyz[2] < (self.table_z - 0.025))
        q_rel = (_HAND_PLACE_RELEASE if release_q_hand is None else np.asarray(release_q_hand, dtype=np.float64)).copy()

        rob_base = np.array([-0.305, -0.20], dtype=np.float64)
        az_now = math.atan2(float(palm_now[1]) - rob_base[1], float(palm_now[0]) - rob_base[0])
        az_tgt = math.atan2(float(target_xyz[1]) - rob_base[1], float(target_xyz[0]) - rob_base[0])
        d_az = az_tgt - az_now
        c_dz, s_dz = math.cos(d_az), math.sin(d_az)
        R_yaw = np.array([[c_dz, -s_dz, 0.0], [s_dz, c_dz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_yaw_aligned = R_yaw @ palm_rot

        def _rot_z(ang_rad: float) -> np.ndarray:
            ca, sa = math.cos(ang_rad), math.sin(ang_rad)
            return np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        dist_xy = float(np.hypot(target_xyz[0] - obj_model.com_world[0], target_xyz[1] - obj_model.com_world[1]))
        pts_3d = obj_model.surface_pts
        if len(pts_3d) >= 3:
            cent = pts_3d - np.mean(pts_3d, axis=0)
            eigvals, eigvecs = np.linalg.eigh(cent.T @ cent)
            p_held_w = _normalize(eigvecs[:, 2], fallback=np.array([0.0, 0.0, 1.0], dtype=np.float64))
            eig_ratio = float(eigvals[2]) / max(float(eigvals[1]), 1e-8)
        else:
            p_held_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            eig_ratio = 1.0
        is_round_capsule = (len(obj_model.sub_parts) == 1) and (
            obj_model.sub_parts[0].geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        )
        z_body_w = _normalize(
            self._scratch.xmat[obj_model.body_id].reshape(3, 3)[:, 2],
            fallback=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )
        if z_body_w[2] < 0.0:
            z_body_w = -z_body_w
        p_in_palm = palm_rot.T @ p_held_w
        z_body_in_palm = palm_rot.T @ z_body_w
        need_lay = bool((not is_bin) and is_round_capsule and abs(float(p_held_w[2])) > 0.55)
        need_level = bool((not is_bin) and (not need_lay) and (eig_ratio >= 3.0) and (0.18 < abs(float(p_held_w[2])) < 0.85))
        need_plumb = bool(
            (not is_bin)
            and (not is_round_capsule)
            and (eig_ratio >= 2.5)
            and (0.85 <= abs(float(p_held_w[2])) < 0.992)
            and (obj_model.support_radius < 0.030)
        )
        if (not is_bin) and (need_plumb or need_lay):
            q_rel = _HAND_PLACE_RELEASE.copy()
        p_flat_xy = math.sqrt(max(0.0, 1.0 - float(p_held_w[2]) ** 2))
        cand_rots: List[np.ndarray] = []
        if need_lay:
            rob_xy_hint = _normalize(target_xyz[:2] - rob_base, fallback=np.array([1.0, 0.0], dtype=np.float64))
            b_lay = np.array([-rob_xy_hint[1], rob_xy_hint[0], 0.0], dtype=np.float64)
            for b_ax in (b_lay, -b_lay):
                r_base = _rodrigues_align(p_held_w, b_ax) @ palm_rot
                phi_up = _roll_palm_up(r_base, b_ax)
                for frac in (0.0, 0.5, 1.0):
                    r_rl = _rot_about_axis(b_ax, frac * phi_up) @ r_base
                    for yd in (0.0, -math.degrees(d_az), 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 180.0):
                        cand_rots.append(_rot_z(d_az + math.radians(yd)) @ r_rl)
        elif need_level:
            p_flat = _normalize(np.array([float(p_held_w[0]), float(p_held_w[1]), 0.0], dtype=np.float64))
            r_lvl_palm = _rodrigues_align(p_held_w, p_flat) @ palm_rot
            if p_flat_xy >= 0.80:
                cand_rots.extend([R_yaw_aligned, palm_rot.copy()])
            cand_rots.extend([R_yaw @ r_lvl_palm, r_lvl_palm])
            for yd in (20.0, -20.0, 40.0, -40.0):
                cand_rots.append(_rot_z(d_az + math.radians(yd)) @ r_lvl_palm)
        elif need_plumb:
            r_plumb = _rodrigues_align(z_body_w, np.array([0.0, 0.0, 1.0], dtype=np.float64)) @ palm_rot
            cand_rots.extend(
                [
                    r_plumb,
                    R_yaw @ r_plumb,
                    _rot_z(math.radians(18.0)) @ r_plumb,
                    _rot_z(math.radians(-18.0)) @ r_plumb,
                    _rot_z(d_az + math.radians(18.0)) @ r_plumb,
                    _rot_z(d_az - math.radians(18.0)) @ r_plumb,
                ]
            )
        if (not need_lay) and not (need_level and p_flat_xy >= 0.80):
            cand_rots.extend([palm_rot.copy(), R_yaw_aligned] if dist_xy < 0.14 else [R_yaw_aligned, palm_rot.copy()])
        for yaw_off_deg in (20.0, -20.0, 40.0, -40.0, 65.0, -65.0):
            cand_rots.append(_rot_z(d_az + math.radians(yaw_off_deg)) @ palm_rot)
        rob_to_tgt_xy = _normalize(target_xyz[:2] - rob_base, fallback=np.array([1.0, 0.0], dtype=np.float64))
        b_base = np.array([-rob_to_tgt_xy[1], rob_to_tgt_xy[0], 0.0], dtype=np.float64)
        has_clutter = bool(scene_sdf.clutter_parts)
        yaw_offs = (0.0, 30.0, -30.0, 60.0, -60.0) if (is_bin or has_clutter) else (0.0, 30.0, -30.0)
        for yaw_off_deg in yaw_offs:
            cy, sy = math.cos(math.radians(yaw_off_deg)), math.sin(math.radians(yaw_off_deg))
            b_h = _normalize(np.array([cy * b_base[0] - sy * b_base[1], sy * b_base[0] + cy * b_base[1], 0.0]))
            z_h = _normalize(np.cross(b_h, np.array([0.0, 0.0, 1.0], dtype=np.float64)))
            if float(np.dot(z_h[:2], rob_to_tgt_xy)) < 0.0:
                b_h = -b_h
                z_h = -z_h
            for back_tilt in (0.30, 0.45):
                a_dir = _normalize(-float(back_tilt) * z_h + np.array([0.0, 0.0, -1.0], dtype=np.float64))
                cand_rots.append(build_palm_rotation(a_dir, b_h))

        q_arm_curr = self._scratch.qpos[self.arm_joint_ids].copy()
        j0_lo, j0_hi = float(self.planner.arm_lower[0]), float(self.planner.arm_upper[0])
        d_az_wrapped = math.atan2(math.sin(d_az), math.cos(d_az))
        seed_same_branch = q_arm_curr.copy()
        seed_same_branch[0] = float(np.clip(q_arm_curr[0] + d_az_wrapped, j0_lo, j0_hi))
        az_seed = np.array([np.clip(az_tgt - 0.15, j0_lo, j0_hi), 1.38, 0.058, -1.56, 2.67, 2.24, -1.22], dtype=np.float64)
        az_seed_alt = np.array([np.clip(az_tgt, j0_lo, j0_hi), 1.15, 0.15, -1.85, 1.45, 1.85, -0.85], dtype=np.float64)
        if is_bin:
            seed_qs = [
                self.planner.FRANKA_BIN.copy(),
                seed_same_branch,
                q_arm_curr,
                az_seed,
                az_seed_alt,
                self.planner.FRANKA_HOME.copy(),
            ]
        else:
            seed_qs = (
                [q_arm_curr, seed_same_branch, az_seed, az_seed_alt, self.planner.FRANKA_HOME.copy()]
                if dist_xy < 0.14
                else [seed_same_branch, q_arm_curr, az_seed, az_seed_alt, self.planner.FRANKA_HOME.copy()]
            )
            if math.hypot(float(target_xyz[0]) + 0.125, float(target_xyz[1])) < 0.10:
                seed_qs.append(self.planner.FRANKA_BIN.copy())

        hold_arr = np.asarray(hold_q_hand, dtype=np.float64).copy()
        place_ok = False
        q_place = az_seed.copy()
        q_above = np.clip(0.55 * q_place + 0.45 * self.planner.FRANKA_HOME, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
        best_cand_rot = palm_rot.copy()
        best_rank_key = (0, 0, 0, -1e9)
        z_margins = (
            (0.008, 0.024, 0.055)
            if is_bin
            else ((-0.002, 0.000, 0.004, 0.010) if need_plumb else (0.002, 0.006, 0.014))
        )
        cam_req_p = 0.005 if need_plumb else 0.019
        min_he_req = 0.000 if is_bin else 0.002

        clr_list = []
        for c_val in (float(approach_clearance), float(approach_clearance) + 0.03, 0.08):
            if c_val not in clr_list:
                clr_list.append(c_val)

        smooth_done = False
        for cand_rot in cand_rots:
            if need_lay or need_level:
                p_cw = cand_rot @ p_in_palm
                orient_ok = bool(math.sqrt(max(0.0, 1.0 - float(p_cw[2]) ** 2)) >= (0.75 if need_level else 0.94))
            elif need_plumb:
                z_cw = cand_rot @ z_body_in_palm
                orient_ok = bool(abs(float(z_cw[2])) >= 0.990)
            else:
                orient_ok = True
            com_off_w = cand_rot @ obj_com_in_palm
            rot_bot_z = max(0.006, float(-np.min((surf_in_palm @ cand_rot.T)[:, 2])))
            for z_marg in z_margins:
                z_done = False
                place_palm_pos = np.array(
                    [target_xyz[0] - com_off_w[0], target_xyz[1] - com_off_w[1], target_xyz[2] + float(z_marg) + rot_bot_z],
                    dtype=np.float64,
                )
                for clr_try in clr_list:
                    standoff = np.array([0.0, 0.0, clr_try], dtype=np.float64)
                    qp_t, qa_t, _, p_err, _ = self.planner.solve_oriented_grasp_ik(
                        place_palm_pos,
                        cand_rot,
                        standoff_vec=standoff,
                        seed_qs=seed_qs,
                        max_iters=120,
                    )
                    self._set_scratch_pose(qp_t, hold_arr, full_forward=True)
                    _, s_col_p = self._has_env_or_self_collision(obj_model.body_id)
                    clrs_p = self.robot_kin.check_clearances_from_mjdata(
                        self._scratch, scene_sdf, include_hand_env=True, env_only=True
                    )
                    hc_p = self._hand_clutter_clearance(scene_sdf) if has_clutter else 1.0

                    self._set_scratch_pose(qp_t, q_rel, full_forward=True)
                    _, s_col_rel = self._has_env_or_self_collision(obj_model.body_id)

                    self._set_scratch_pose(qa_t, hold_arr, full_forward=True)
                    _, s_col_a = self._has_env_or_self_collision(obj_model.body_id)
                    clrs_a = self.robot_kin.check_clearances_from_mjdata(
                        self._scratch, scene_sdf, include_hand_env=False, env_only=True
                    )
                    hc_a = self._hand_clutter_clearance(scene_sdf) if has_clutter else 1.0

                    clr_ok = (
                        clrs_p["min_wrist_cam_clear_m"] >= cam_req_p
                        and clrs_p["min_arm_clear_m"] >= 0.012
                        and clrs_p["min_hand_env_clear_m"] >= min_he_req
                        and clrs_a["min_wrist_cam_clear_m"] >= 0.019
                        and clrs_a["min_arm_clear_m"] >= 0.012
                        and hc_p >= 0.006
                        and hc_a >= 0.006
                    )
                    dq_tr = float(np.linalg.norm(qa_t - q_arm_curr))
                    arch_s = float(np.clip((dq_tr - 0.35) / 0.65, 0.0, 1.0))
                    q_arch_np = np.clip(
                        0.5 * (q_arm_curr + qa_t) + arch_s * np.array([0.0, -0.14, 0.0, 0.10, 0.0, 0.0, 0.0], dtype=np.float64),
                        FRANKA_ACT_LOWER,
                        FRANKA_ACT_UPPER,
                    )
                    with torch.no_grad():
                        q_tr_t = torch.tensor(
                            np.stack(
                                [
                                    0.5 * (q_arm_curr + q_arch_np),
                                    q_arch_np,
                                    0.5 * (q_arch_np + qa_t),
                                    0.5 * (qa_t + qp_t),
                                    0.25 * qa_t + 0.75 * qp_t,
                                ],
                                axis=0,
                            ),
                            dtype=self.robot_kin.dtype,
                            device=self.gpu_device,
                        )
                        tr_palm_pos, _, tr_arm_sp, tr_cam_sp, _, _ = self.robot_kin.forward_arm(q_tr_t)
                        tr_env_cam = scene_sdf.env_sdf(tr_cam_sp[..., :3]) - tr_cam_sp[..., 3]
                        tr_env_arm = scene_sdf.env_sdf(tr_arm_sp[..., :3]) - tr_arm_sp[..., 3]
                        min_tr_palm_z = float(torch.min(tr_palm_pos[:3, 2]).item())
                        min_tr_cam = float(torch.min(tr_env_cam).item())
                        min_tr_arm = float(torch.min(tr_env_arm).item())
                    above_palm_z = float(place_palm_pos[2] + clr_try)
                    tr_cam_req = 0.005 if need_plumb else 0.017
                    tr_ok = (
                        (min_tr_palm_z >= max(self.table_z + rot_bot_z + 0.035, min(float(palm_now[2]), above_palm_z) - 0.08))
                        and (min_tr_cam >= tr_cam_req)
                        and (min_tr_arm >= 0.009)
                    )
                    dq_jump = float(np.linalg.norm(qa_t - q_arm_curr))
                    non_base_jump = float(np.max(np.abs((qa_t - q_arm_curr)[1:])))
                    desc_jump = float(np.linalg.norm(qa_t - qp_t))
                    no_sc = (not s_col_p) and (not s_col_a) and (not s_col_rel)
                    valid_now = bool((p_err <= 0.025) and no_sc and clr_ok and tr_ok)
                    cand_score = (
                        (12.0 if valid_now else 0.0)
                        + (8.0 if clr_ok else -8.0)
                        + (4.0 if tr_ok else -6.0)
                        + (5.0 if no_sc else -10.0)
                        - 25.0 * float(p_err)
                        - 0.45 * dq_jump
                        - 1.40 * non_base_jump
                        - 0.50 * desc_jump
                    )
                    rank_key = (1 if (valid_now and orient_ok) else 0, 1 if valid_now else 0, 1 if no_sc else 0, cand_score)
                    if rank_key > best_rank_key:
                        best_rank_key = rank_key
                        q_place, q_above = qp_t, qa_t
                        best_cand_rot = cand_rot.copy()
                        bottom_offset_z = rot_bot_z
                        place_ok = place_ok or valid_now
                    if valid_now and orient_ok and non_base_jump < (1.2 if (need_lay or need_level) else 0.85) and desc_jump < 1.0:
                        smooth_done = True
                        break
                    if valid_now and orient_ok and (need_lay or need_plumb):
                        z_done = True
                        break
                if smooth_done or z_done:
                    break
            if smooth_done:
                break

        q_retreat = q_above.copy()
        if (not is_bin) and place_ok and float(best_cand_rot[2, 1]) < 0.55 and (not need_plumb):
            self._set_scratch_pose(q_place, q_rel, full_forward=True)
            p_plm_r = self._scratch.xpos[self.palm_body_id].copy()
            out_xy = p_plm_r[:2] - target_xyz[:2]
            if float(np.linalg.norm(out_xy)) < 0.02:
                out_xy = best_cand_rot[:2, 1]
            horiz_out = _normalize(np.array([float(out_xy[0]), float(out_xy[1]), 0.0], dtype=np.float64))
            for d_back in (0.095, 0.075):
                p_ret_t = p_plm_r + float(d_back) * horiz_out + np.array([0.0, 0.0, 0.015], dtype=np.float64)
                qr_t, _, _, perr_r, _ = self.planner.solve_oriented_grasp_ik(
                    p_ret_t,
                    best_cand_rot,
                    standoff_vec=np.zeros(3),
                    seed_qs=[q_place],
                    rot_tol=0.28,
                    max_iters=60,
                )
                if perr_r <= 0.035:
                    self._set_scratch_pose(qr_t, q_rel, full_forward=True)
                    _, sc_r = self._has_env_or_self_collision(obj_model.body_id)
                    clrs_r = self.robot_kin.check_clearances_from_mjdata(
                        self._scratch, scene_sdf, include_hand_env=True, env_only=True
                    )
                    if (
                        (not sc_r)
                        and clrs_r["min_wrist_cam_clear_m"] >= 0.017
                        and clrs_r["min_arm_clear_m"] >= 0.010
                        and clrs_r["min_hand_env_clear_m"] >= 0.002
                    ):
                        q_retreat = qr_t
                        break
        if not place_ok:
            log_anomaly(
                "planner.place",
                "PLACE_PLAN_INFEASIBLE",
                f"plan_place failed clearance/IK/self-collision constraints for '{body_name}' -> [{target_xyz[0]:.3f}, {target_xyz[1]:.3f}, {target_xyz[2]:.3f}]",
                severity="WARNING",
                hint="Inspect placement clearance/table margin or approach height.",
                body_name=body_name,
                target_xyz=target_xyz.tolist(),
                best_rank_key=[
                    int(best_rank_key[0]),
                    int(best_rank_key[1]),
                    int(best_rank_key[2]),
                    round(float(best_rank_key[3]), 3),
                ],
            )
        else:
            log_event(
                "planner.place",
                "place_plan_ready",
                f"Planned gentle place for '{body_name}' -> [{target_xyz[0]:.3f}, {target_xyz[1]:.3f}, {target_xyz[2]:.3f}] (offset={bottom_offset_z*100:.1f}cm)",
                level=logging.DEBUG,
                body_name=body_name,
                target_xyz=target_xyz.tolist(),
            )

        return PlacePlan(
            success=place_ok,
            q_arm_above=q_above,
            q_arm_place=q_place,
            q_arm_retreat=q_retreat,
            q_hand_hold=hold_arr,
            q_hand_release=q_rel,
            object_bottom_offset_z=bottom_offset_z,
        )

    def _verify_push_trajectory(
        self,
        waypoints: Sequence[np.ndarray],
        q_hand: np.ndarray,
        target_body_id: int,
        scene_sdf: GPUSceneSDF,
        has_clutter: bool,
        min_hand_env_m: float,
        hand_env_indices: Tuple[int, ...] = (1, 2, 3),
        min_arm_m: float = 0.010,
        min_cam_m: float = 0.020,
    ) -> bool:
        """Verifies zero table/self-collision and clearances along Push waypoints."""
        for idx, q_arm in enumerate(waypoints):
            self._set_scratch_pose(q_arm, q_hand, full_forward=True)
            tc, sc = self._has_env_or_self_collision(target_body_id)
            if tc or sc:
                return False
            check_he = idx in hand_env_indices
            if idx < len(waypoints) - 1 or check_he:
                clrs = self.robot_kin.check_clearances_from_mjdata(
                    self._scratch, scene_sdf, include_hand_env=check_he, env_only=True
                )
                if idx < len(waypoints) - 1 and (
                    clrs["min_wrist_cam_clear_m"] < min_cam_m or clrs["min_arm_clear_m"] < min_arm_m
                ):
                    return False
                if check_he and clrs["min_hand_env_clear_m"] < min_hand_env_m:
                    return False
                if has_clutter and idx < len(waypoints) - 1 and self._hand_clutter_clearance(scene_sdf) < 0.006:
                    return False
        return True

    def plan_push(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        push_dir_xy: np.ndarray,
        push_distance: float = 0.09,
        posture_override: Optional[str] = None,
        obj_model: Optional[ObjectPhysicsModel] = None,
        scene_sdf: Optional[GPUSceneSDF] = None,
    ) -> PushPlan:
        """
        Plans a non-prehensile push aligned with the object's CoM and anti-tipping
        height limit (`WrenchSpaceAnalyzer.evaluate_push`), selecting cupped 3-finger
        contact for curved surfaces or flat ridge contact for planar faces.
        """
        self._copy_sim_to_scratch(live_data)
        if obj_model is None:
            obj_model = ObjectPhysicsModel.from_mujoco(self.model, self._scratch, body_name, table_z=self.table_z)
        if scene_sdf is None:
            scene_sdf = GPUSceneSDF.from_mujoco(
                self.model, self._scratch, obj_model, self.robot_body_ids, table_z=self.table_z, device=self.gpu_device
            )
        d_xy = np.asarray(push_dir_xy, dtype=np.float64).reshape(2)
        d_xy = d_xy / max(float(np.linalg.norm(d_xy)), 1e-9)
        d_3d = np.array([d_xy[0], d_xy[1], 0.0], dtype=np.float64)

        pts = obj_model.surface_pts
        n_ins = -obj_model.surface_normals
        mus = obj_model.surface_mu

        # Score candidate surface points on trailing face
        best_pt = obj_model.com_world - 0.03 * d_3d
        best_pq = PushQuality(False, 0.0, 0.0, 0.0, -1.0, obj_model.com_world[2])
        best_part_idx = 0

        for idx in range(0, len(pts), max(1, len(pts) // 360)):
            mu_eff = float(math.sqrt(max(mus[idx], 0.05) * 1.4))
            pq = self.wrench_analyzer.evaluate_push(
                push_pt=pts[idx],
                push_normal_in=n_ins[idx],
                push_dir_xy=d_xy,
                mu_eff=mu_eff,
                mass=obj_model.mass,
                com_world=obj_model.com_world,
                table_z=self.table_z,
                support_radius=obj_model.support_radius,
                table_mu=1.2,
            )
            if pq.score > best_pq.score:
                best_pq = pq
                best_pt = pts[idx].copy()
                best_part_idx = int(obj_model.surface_part_idx[idx])

        # Decide cupped vs flat push posture from local sub-part geometry (unless overridden by user)
        part = obj_model.sub_parts[best_part_idx]
        is_curved = part.geom_type in (
            int(mujoco.mjtGeom.mjGEOM_CYLINDER),
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
        )
        ovr = (posture_override or "").strip().lower()
        if ovr in ("cupped_cradle", "flat_ridge"):
            posture_type = ovr
        else:
            posture_type = "cupped_cradle" if is_curved else "flat_ridge"

        obj_h = float(obj_model.aabb_max[2] - self.table_z)
        mean_mu = float(np.mean(mus)) if len(mus) > 0 else 0.6
        tip_budget = float(best_pq.tip_height_limit - self.table_z)
        is_heavy_mid = (0.052 <= obj_h < 0.060) and (obj_model.mass * mean_mu >= 0.22)
        is_tall = (obj_h >= 0.060) or is_heavy_mid
        is_round_capsule = (len(obj_model.sub_parts) == 1) and (
            obj_model.sub_parts[0].geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        )
        ext_xy = obj_model.aabb_max[:2] - obj_model.aabb_min[:2]
        max_xy = float(max(ext_xy[0], ext_xy[1]))
        is_slender_tall = bool(is_tall and (not is_round_capsule) and (max_xy < 0.032))
        is_mid = (0.045 < obj_h < 0.060) and (not is_heavy_mid)
        is_compact_med = 0.028 <= obj_h <= 0.045
        is_low_small = 0.016 <= obj_h < 0.028
        is_ultra_thin = obj_h < 0.016
        is_rod_geom, p_ax_rod, rod_l_along, rod_w_perp = self._measure_horizontal_rod_geometry(obj_model, self.table_z)
        is_elongated_horiz = bool(rod_l_along >= 2.0 * max(rod_w_perp, obj_h, 1e-4))
        is_thin_rod = bool(is_ultra_thin and is_rod_geom)
        is_cross_rod = bool(is_thin_rod and abs(float(np.dot(p_ax_rod[:2], d_xy))) < 0.65)
        if (ovr not in ("cupped_cradle", "flat_ridge")) and is_mid and is_elongated_horiz:
            posture_type = "flat_ridge"
        anti_tip_slow = not is_compact_med

        if is_tall and (not is_slender_tall):
            q_hand_push = (_HAND_PUSH_FIST_CUPPED if posture_type == "cupped_cradle" else _HAND_PUSH_FIST_FLAT).copy()
            self._set_scratch_pose(self.planner.FRANKA_HOME, q_hand_push, full_forward=False)
            p_plm = self._scratch.xpos[self.palm_body_id].copy()
            R_plm = self._scratch.xmat[self.palm_body_id].reshape(3, 3).copy()
            tip_locs = [
                R_plm.T @ (self._scratch.xpos[int(self.model.body(bname).id)] - p_plm)
                + np.array([0.0, -0.009, 0.011], dtype=np.float64)
                for bname in ("rh_ffmiddle", "rh_mfmiddle", "rh_rfmiddle")
            ]
            local_push_tip = np.mean(tip_locs, axis=0)
        else:
            if is_cross_rod:
                posture_type = "scoop_curled"
                q_hand_push = np.array(
                    [-0.85, 0.25, 0.0, -0.20, -0.10, 0.0, 0.10, 0.45, 0.0, 0.10, 0.45, 0.0, 0.10, 0.45, 0.0, 0.0, 1.10, 1.35],
                    dtype=np.float64,
                )
            elif is_thin_rod:
                posture_type = "trailing_blade"
                q_hand_push = np.array(
                    [0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 0.02, 0.02, 0.0, 0.02, 0.02, 0.0, 0.02, 0.02, 0.0, 0.0, 0.90, 1.30],
                    dtype=np.float64,
                )
            elif is_ultra_thin:
                q_hand_push = _HAND_PUSH_FLAT.copy()
            elif is_low_small:
                if posture_type == "cupped_cradle":
                    q_hand_push = np.array(
                        [-0.85, 0.25, 0.0, 0.0, 0.0, -0.22, 0.30, 0.35, 0.0, 0.02, 0.04, 0.22, 0.30, 0.35, 0.0, 0.0, 0.30, 0.35],
                        dtype=np.float64,
                    )
                else:
                    q_hand_push = np.array(
                        [-0.85, 0.25, 0.0, 0.0, 0.0, 0.0, 0.05, 0.05, 0.0, 0.05, 0.05, 0.0, 0.05, 0.05, 0.0, 0.0, 0.05, 0.05],
                        dtype=np.float64,
                    )
            elif is_slender_tall:
                posture_type = "cupped_cradle"
                q_hand_push = _HAND_PUSH_CUPPED.copy()
            else:
                q_hand_push = (_HAND_PUSH_CUPPED if posture_type == "cupped_cradle" else _HAND_PUSH_FLAT).copy()
            # Exact FK distal-apex offsets in `rh_palm` coords for selected `q_hand_push`
            self._set_scratch_pose(self.planner.FRANKA_HOME, q_hand_push, full_forward=False)
            p_plm = self._scratch.xpos[self.palm_body_id].copy()
            R_plm = self._scratch.xmat[self.palm_body_id].reshape(3, 3).copy()
            if is_compact_med:
                tip_zone_ids = (1, 2, 3) if (posture_type == "flat_ridge" or obj_h < 0.040) else (0, 1, 2, 3, 4)
            else:
                tip_zone_ids = (1, 2, 3)
            tip_z_ext = (
                0.028
                if is_cross_rod
                else (0.032 if (is_thin_rod or is_slender_tall) else (0.031 if is_low_small else 0.030))
            )
            tip_locs = []
            for z in tip_zone_ids:
                sid = int(self.hand_site_ids[z])
                bid_d = int(self.model.site_bodyid[sid])
                p_apex_w = self._scratch.xpos[bid_d] + self._scratch.xmat[bid_d].reshape(3, 3) @ np.array([0.0, -0.005, tip_z_ext], dtype=np.float64)
                tip_locs.append(R_plm.T @ (p_apex_w - p_plm))
            local_push_tip = np.mean(tip_locs, axis=0)

        # Point palmar pads (-Y_palm) into +d_xy while keeping lowest digit apex safely above table_z
        perp_d = np.array([-d_xy[1], d_xy[0]], dtype=np.float64)
        rel_xy = pts[:, :2] - obj_model.com_world[:2]
        fwd_proj = rel_xy @ d_xy
        lat_proj = np.abs(rel_xy @ perp_d)
        cmask = lat_proj <= max(0.018, 0.65 * obj_model.support_radius)
        trail_corridor = float(np.min(fwd_proj[cmask])) if np.any(cmask) else float(np.min(fwd_proj))
        if is_tall or is_thin_rod:
            contact_xy = obj_model.com_world[:2] + trail_corridor * d_xy
        else:
            best_proj = float(np.dot(best_pt[:2] - obj_model.com_world[:2], d_xy))
            if best_proj > trail_corridor + 0.015:
                contact_xy = obj_model.com_world[:2] + (trail_corridor + 0.005) * d_xy
            else:
                lat_off = 0.0 if (is_curved or is_low_small) else float(np.clip(np.dot(best_pt[:2] - obj_model.com_world[:2], perp_d), -0.004, 0.004))
                contact_xy = obj_model.com_world[:2] + best_proj * d_xy + lat_off * perp_d

        b_hint = np.array([d_xy[1], -d_xy[0], 0.0], dtype=np.float64)
        eff_dist = float(push_distance)
        has_clutter = bool(scene_sdf.clutter_parts)

        if not best_pq.feasible:
            log_anomaly(
                "planner.push",
                "PUSH_PLAN_INFEASIBLE",
                f"plan_push found no feasible trailing surface push for '{body_name}' along dir_xy={d_xy.round(2).tolist()} (score={best_pq.score:.2f})",
                severity="WARNING",
                body_name=body_name,
                dir_xy=d_xy.tolist(),
                best_score=round(float(best_pq.score), 3),
                tip_limit_m=round(float(best_pq.tip_height_limit), 4),
            )
            q_fb = np.clip(
                0.5 * (FRANKA_ACT_LOWER + FRANKA_ACT_UPPER),
                FRANKA_ACT_LOWER,
                FRANKA_ACT_UPPER,
            )
            return PushPlan(
                success=False,
                q_arm_pre=q_fb,
                q_arm_contact=q_fb.copy(),
                q_arm_push_end=q_fb.copy(),
                q_hand_push=q_hand_push,
                push_contact_world=best_pt.copy(),
                push_dir_xy=d_xy,
                push_quality=best_pq,
                posture_type=posture_type,
                q_arm_retract=q_fb.copy(),
                q_arm_push_mid=q_fb.copy(),
                q_arm_low_back=None,
                q_arm_retreat_back=None,
                anti_tip_slow=anti_tip_slow,
            )

        if is_cross_rod:
            q_hand_roll = np.array(
                [-0.85, 0.25, 0.0, 0.0, 0.0, 0.0, 0.05, 0.05, 0.0, 0.05, 0.05, 0.0, 0.05, 0.05, 0.0, 0.0, 0.05, 0.05],
                dtype=np.float64,
            )
            self._set_scratch_pose(self.planner.FRANKA_HOME, q_hand_roll, full_forward=False)
            p_plm_r = self._scratch.xpos[self.palm_body_id].copy()
            R_plm_r = self._scratch.xmat[self.palm_body_id].reshape(3, 3).copy()
            pad_locs_by_z = {
                pz: np.mean(
                    [
                        R_plm_r.T
                        @ (
                            (
                                self._scratch.xpos[int(self.model.body(bn).id)]
                                + self._scratch.xmat[int(self.model.body(bn).id)].reshape(3, 3)
                                @ np.array([0.0, -0.008, pz], dtype=np.float64)
                            )
                            - p_plm_r
                        )
                        for bn in ("rh_ffdistal", "rh_mfdistal", "rh_rfdistal")
                    ],
                    axis=0,
                )
                for pz in (0.025, 0.028)
            }
            zh_cands = [(0.92, -0.38), (0.92, 0.38), (0.85, -0.52), (0.85, 0.52), (1.0, 0.0)]
            for zh_xy in zh_cands:
                zh = _normalize(np.array([zh_xy[0], zh_xy[1], 0.0], dtype=np.float64))
                dot_zd = float(zh[0] * d_xy[0] + zh[1] * d_xy[1])
                if dot_zd < 0.0:
                    tilt_xy, pad_z, cam_req = 0.55, 0.028, 0.020
                    start_offs = (-0.020, -0.010, 0.0)
                    strokes = (0.130, 0.145, 0.115)
                else:
                    tilt_xy, pad_z, cam_req = 0.45, 0.025, 0.010
                    start_offs = (-0.010, -0.020, 0.0)
                    strokes = (0.145, 0.130, 0.115)
                pad_loc = pad_locs_by_z[pad_z]
                tilt_z = -math.sqrt(max(0.0, 1.0 - tilt_xy * tilt_xy))
                R_roll = build_palm_rotation(
                    _normalize(-tilt_xy * zh + np.array([0.0, 0.0, tilt_z], dtype=np.float64)),
                    np.array([-zh[1], zh[0], 0.0], dtype=np.float64),
                )
                for press in (-0.005, -0.004, -0.0065):
                    for start_off in start_offs:
                        for stroke in strokes:
                            p_con = (
                                np.array(
                                    [obj_model.com_world[0], obj_model.com_world[1], float(obj_model.aabb_max[2]) + press],
                                    dtype=np.float64,
                                )
                                + start_off * d_3d
                                - R_roll @ pad_loc
                            )
                            p_end = p_con + stroke * d_3d
                            qc, qpr, _, p1, _ = self.planner.solve_oriented_grasp_ik(
                                p_con,
                                R_roll,
                                standoff_vec=np.array([0.0, 0.0, 0.06], dtype=np.float64),
                                rot_tol=0.20,
                                max_iters=90,
                            )
                            if p1 >= 0.020 or float(np.max(np.abs(qc - qpr))) > 1.25:
                                continue
                            qe, _, _, p2, _ = self.planner.solve_oriented_grasp_ik(
                                p_end,
                                R_roll,
                                standoff_vec=np.zeros(3),
                                seed_qs=[qc],
                                rot_tol=0.20,
                                max_iters=80,
                            )
                            if p2 >= 0.025 or float(np.max(np.abs(qe - qc))) > 1.35:
                                continue
                            qm, _, _, pm, _ = self.planner.solve_oriented_grasp_ik(
                                0.5 * (p_con + p_end),
                                R_roll,
                                standoff_vec=np.zeros(3),
                                seed_qs=[0.5 * (qc + qe)],
                                rot_tol=0.20,
                                max_iters=50,
                            )
                            if pm >= 0.030:
                                continue
                            qret, _, _, _, _ = self.planner.solve_oriented_grasp_ik(
                                p_end + np.array([0.0, 0.0, 0.08], dtype=np.float64),
                                R_roll,
                                standoff_vec=np.zeros(3),
                                seed_qs=[qe],
                                rot_tol=0.25,
                                max_iters=60,
                            )
                            if self._verify_push_trajectory(
                                (qpr, qc, qm, qe, qret),
                                q_hand_roll,
                                obj_model.body_id,
                                scene_sdf,
                                has_clutter,
                                min_hand_env_m=0.001,
                                min_cam_m=cam_req,
                            ):
                                return PushPlan(
                                    success=True,
                                    q_arm_pre=qpr,
                                    q_arm_contact=qc,
                                    q_arm_push_end=qe,
                                    q_hand_push=q_hand_roll,
                                    push_contact_world=np.array(
                                        [obj_model.com_world[0], obj_model.com_world[1], float(obj_model.aabb_max[2])],
                                        dtype=np.float64,
                                    ),
                                    push_dir_xy=d_xy,
                                    push_quality=best_pq,
                                    posture_type="flat_roll",
                                    q_arm_retract=qret,
                                    q_arm_push_mid=qm,
                                    q_arm_low_back=None,
                                    q_arm_retreat_back=None,
                                    anti_tip_slow=True,
                                )

        if is_slender_tall:
            q_hand_corral = np.array(
                [0.45, 1.15, 0.12, 0.55, 0.60, 0.0, 0.72, 1.15, 0.0, 0.72, 1.15, 0.0, 0.72, 1.15, 0.0, 0.0, 0.72, 1.15],
                dtype=np.float64,
            )
            self._set_scratch_pose(self.planner.FRANKA_HOME, q_hand_corral, full_forward=False)
            p_plm_k = self._scratch.xpos[self.palm_body_id].copy()
            R_plm_k = self._scratch.xmat[self.palm_body_id].reshape(3, 3).copy()
            th_p = R_plm_k.T @ (self._scratch.xpos[int(self.model.body("rh_thdistal").id)] - p_plm_k)
            mf_p = R_plm_k.T @ (self._scratch.xpos[int(self.model.body("rh_mfproximal").id)] - p_plm_k)
            mf_d = R_plm_k.T @ (self._scratch.xpos[int(self.model.body("rh_mfdistal").id)] - p_plm_k)
            cage_ctr = np.array(
                [0.5 * (th_p[0] + mf_p[0]), 0.5 * (th_p[1] + mf_p[1]) - 0.010, 0.5 * (mf_p[2] + mf_d[2]) - 0.010],
                dtype=np.float64,
            )
            a_cands_raw = [
                _normalize(d_3d + np.array([0.75, 0.0, 0.0], dtype=np.float64)),
                np.array([1.0, 0.0, 0.0], dtype=np.float64),
                np.array([0.707, -0.707, 0.0], dtype=np.float64),
                np.array([0.707, 0.707, 0.0], dtype=np.float64),
                d_3d.copy(),
            ]
            a_cands = [a for a in a_cands_raw if float(np.dot(a[:2], d_xy)) >= 0.45] + [
                a for a in a_cands_raw if float(np.dot(a[:2], d_xy)) < 0.45
            ]
            stand_z = min(0.115, obj_h + 0.015)
            for a_cor in a_cands:
                R_cor = build_palm_rotation(a_cor, np.array([0.0, 0.0, -1.0], dtype=np.float64))
                p_con = (
                    np.array(
                        [obj_model.com_world[0], obj_model.com_world[1], self.table_z + min(0.062, 0.55 * obj_h)],
                        dtype=np.float64,
                    )
                    - R_cor @ cage_ctr
                )
                for stroke in (0.112, 0.102, 0.095):
                    p_end = p_con + stroke * d_3d
                    qc, qpr, _, p1, _ = self.planner.solve_oriented_grasp_ik(
                        p_con,
                        R_cor,
                        standoff_vec=np.array([0.0, 0.0, stand_z], dtype=np.float64),
                        rot_tol=0.22,
                        max_iters=100,
                    )
                    if p1 >= 0.020 or float(np.max(np.abs(qc - qpr))) > 1.25:
                        continue
                    qe, _, _, p2, _ = self.planner.solve_oriented_grasp_ik(
                        p_end,
                        R_cor,
                        standoff_vec=np.zeros(3),
                        seed_qs=[qc],
                        rot_tol=0.22,
                        max_iters=80,
                    )
                    if p2 >= 0.020 or float(np.max(np.abs(qe - qc))) > 1.25:
                        continue
                    qm, _, _, pm, _ = self.planner.solve_oriented_grasp_ik(
                        0.5 * (p_con + p_end),
                        R_cor,
                        standoff_vec=np.zeros(3),
                        seed_qs=[0.5 * (qc + qe)],
                        rot_tol=0.22,
                        max_iters=50,
                    )
                    if pm >= 0.025:
                        continue
                    qret, _, _, _, _ = self.planner.solve_oriented_grasp_ik(
                        p_end + np.array([0.0, 0.0, stand_z], dtype=np.float64),
                        R_cor,
                        standoff_vec=np.zeros(3),
                        seed_qs=[qe],
                        rot_tol=0.25,
                        max_iters=60,
                    )
                    if self._verify_push_trajectory(
                        (qpr, qc, qm, qe, qret),
                        q_hand_corral,
                        obj_model.body_id,
                        scene_sdf,
                        has_clutter,
                        min_hand_env_m=0.008,
                        min_cam_m=0.015,
                    ):
                        return PushPlan(
                            success=True,
                            q_arm_pre=qpr,
                            q_arm_contact=qc,
                            q_arm_push_end=qe,
                            q_hand_push=q_hand_corral,
                            push_contact_world=np.array(
                                [obj_model.com_world[0], obj_model.com_world[1], self.table_z + 0.055],
                                dtype=np.float64,
                            ),
                            push_dir_xy=d_xy,
                            push_quality=best_pq,
                            posture_type="loose_corral",
                            q_arm_retract=qret,
                            q_arm_push_mid=qm,
                            q_arm_low_back=None,
                            q_arm_retreat_back=None,
                            anti_tip_slow=True,
                        )

        best_push = None
        best_rank = -1e9
        found_valid = False
        if is_slender_tall:
            ez_schedule: Tuple[float, ...] = (-0.06, -0.16, 0.0, -0.26)
            pre_gap = 0.008
            ft_candidates: Tuple[float, ...] = (0.018, 0.010, 0.004)
            z_bumps: Tuple[float, ...] = (0.0, 0.0025, 0.0050, 0.0080)
            min_henv_req = 0.0020
            arm_req_c = 0.012
            arm_req_me = 0.010
            rot_tol_c = 0.18
            rot_tol_e = 0.16
        elif is_tall:
            ez_schedule = (0.0, 0.12, -0.10, 0.22, -0.22, 0.32, 0.42, -0.38)
            pre_gap = 0.008
            if is_heavy_mid:
                ft_candidates = (0.058, 0.045, 0.032, 0.018, 0.006)
            else:
                ft_candidates = (0.012, 0.006, 0.0) if mean_mu < 0.5 else (0.018, 0.012, 0.006)
            z_bumps = (0.0, 0.003, 0.006, 0.009, 0.012, 0.015)
            min_henv_req = 0.0060
            arm_req_c = 0.014
            arm_req_me = 0.012
            rot_tol_c = 0.18
            rot_tol_e = 0.16
        elif is_mid:
            ez_schedule = (-0.06, -0.16, -0.32, 0.06, -0.48)
            pre_gap = 0.008
            ft_candidates = (0.038, 0.028, 0.016, 0.006)
            z_bumps = (0.0, 0.005, 0.010)
            min_henv_req = 0.0025
            arm_req_c = 0.012
            arm_req_me = 0.010
            rot_tol_c = 0.25
            rot_tol_e = 0.25
        elif is_cross_rod:
            ez_schedule = (-0.08, 0.0, -0.18, 0.08, -0.26)
            pre_gap = 0.012
            ft_candidates = (0.045, 0.035, 0.025, 0.015)
            z_bumps = (0.0, 0.0010, 0.0020)
            min_henv_req = 0.0004
            arm_req_c = 0.010
            arm_req_me = 0.010
            rot_tol_c = 0.14
            rot_tol_e = 0.14
        elif is_thin_rod:
            ez_schedule = (-0.12, -0.22, -0.05, -0.32)
            pre_gap = 0.034
            ft_candidates = (0.065, 0.055, 0.042)
            z_bumps = (0.0, 0.0012, 0.0024)
            min_henv_req = 0.0004
            arm_req_c = 0.010
            arm_req_me = 0.010
            rot_tol_c = 0.18
            rot_tol_e = 0.18
        elif is_ultra_thin:
            ez_schedule = (-0.42, -0.28, -0.56, -0.12, -0.70)
            pre_gap = 0.004
            if mean_mu >= 0.9:
                ft_candidates = (0.080, 0.066, 0.052, 0.036)
            elif mean_mu >= 0.6:
                ft_candidates = (0.075, 0.060, 0.045, 0.028)
            else:
                ft_candidates = (0.048, 0.036, 0.022)
            z_bumps = (0.0, 0.004, 0.008)
            min_henv_req = 0.0015
            arm_req_c = 0.010
            arm_req_me = 0.010
            rot_tol_c = 0.25
            rot_tol_e = 0.25
        elif is_low_small:
            ez_schedule = (
                (-0.05, 0.04, -0.14, 0.12, -0.22)
                if posture_type == "cupped_cradle"
                else (0.08, 0.12, 0.04, -0.05, -0.14)
            )
            pre_gap = 0.004
            ft_candidates = (
                (0.111, 0.096, 0.084, 0.070, 0.056)
                if (posture_type == "cupped_cradle" and mean_mu >= 0.6)
                else (0.076, 0.064, 0.050)
            )
            z_bumps = (0.0, 0.0020, 0.0045)
            min_henv_req = 0.0010
            arm_req_c = 0.010
            arm_req_me = 0.010
            rot_tol_c = 0.25
            rot_tol_e = 0.25
        else:
            # Non-tippable compact medium height (0.028 <= obj_h <= 0.045)
            ez_schedule = (-0.12, -0.32, -0.52, -0.72, 0.05)
            pre_gap = 0.010
            ft_candidates = (0.032, 0.022, 0.012)
            z_bumps = (0.0, 0.005, 0.010)
            min_henv_req = 0.0018
            arm_req_c = 0.010
            arm_req_me = 0.010
            rot_tol_c = 0.08
            rot_tol_e = 0.08

        is_tippable_tall = is_tall or ((tip_budget < 0.036) and (obj_h > 0.045))
        qc_iters = 110 if is_tippable_tall else 85
        qe_iters = 85 if is_tippable_tall else 65
        qefb_iters = 110 if is_tippable_tall else 75

        for ez_idx, ez in enumerate(ez_schedule):
            a_dir = _normalize(np.array([d_xy[0], d_xy[1], ez], dtype=np.float64))
            if is_tall:
                yaw_list: Tuple[float, ...] = (0.0, 18.0, -18.0) if ez_idx < 5 else (0.0,)
            elif is_cross_rod:
                yaw_list = (0.0, 18.0, -18.0, 32.0, -32.0)
            elif is_thin_rod:
                yaw_list = (0.0, 18.0, -18.0)
            else:
                yaw_list = (0.0, 22.0, -22.0) if ez_idx < 4 else (0.0,)
            for yaw_deg in yaw_list:
                if abs(yaw_deg) < 1e-6:
                    b_cur = b_hint
                else:
                    y_rad = math.radians(yaw_deg)
                    cy, sy = math.cos(y_rad), math.sin(y_rad)
                    b_cur = cy * b_hint + sy * np.cross(a_dir, b_hint) + (1.0 - cy) * float(np.dot(a_dir, b_hint)) * a_dir
                R_p = build_palm_rotation(a_dir, b_cur)
                rots = [R_p @ tl for tl in tip_locs]
                if is_slender_tall:
                    extra_z = max(0.0, float(np.mean([r[2] for r in rots]) - np.min([r[2] for r in rots])))
                    base_pz = self.table_z + 0.0060
                    stand_back = 0.038
                elif is_tall:
                    extra_z = 0.0
                    base_pz = self.table_z + 0.010
                    stand_back = 0.040
                elif is_mid:
                    extra_z = max(0.0, float(np.mean([r[2] for r in rots]) - np.min([r[2] for r in rots])))
                    base_pz = self.table_z + 0.014
                    stand_back = 0.042
                elif is_cross_rod:
                    extra_z = max(0.0, float(np.mean([r[2] for r in rots]) - np.min([r[2] for r in rots])))
                    base_pz = self.table_z + 0.0065
                    stand_back = 0.015
                elif is_thin_rod:
                    extra_z = max(0.0, float(np.mean([r[2] for r in rots]) - np.min([r[2] for r in rots])))
                    base_pz = self.table_z + 0.0042
                    stand_back = 0.010
                elif is_ultra_thin:
                    extra_z = 0.0
                    base_pz = self.table_z + 0.004
                    stand_back = 0.030
                elif is_low_small:
                    extra_z = max(0.0, float(np.mean([r[2] for r in rots]) - np.min([r[2] for r in rots])))
                    base_pz = self.table_z + (0.0015 if posture_type == "cupped_cradle" else 0.0045)
                    stand_back = 0.032
                else:
                    extra_z = 0.0 if obj_h < 0.040 else max(0.0, float(np.mean([r[2] for r in rots]) - np.min([r[2] for r in rots])))
                    min_pz = self.table_z + max(0.004, min(0.008, 0.25 * obj_h))
                    max_apex_z = max(min_pz, min(best_pq.tip_height_limit - 0.004, self.table_z + 0.45 * obj_h))
                    base_pz = float(np.clip(best_pt[2], min_pz, max_apex_z))
                    stand_back = 0.055

                for z_bump in z_bumps:
                    push_z_cur = base_pz + z_bump + extra_z
                    contact_pt_cur = np.array([contact_xy[0], contact_xy[1], push_z_cur], dtype=np.float64)
                    if is_tall:
                        standoff_z = max(0.11, float(obj_model.aabb_max[2] - push_z_cur) + 0.05)
                    elif is_cross_rod:
                        standoff_z = 0.030
                    elif is_thin_rod:
                        standoff_z = 0.018
                    else:
                        standoff_z = max(0.095, float(obj_model.aabb_max[2] - push_z_cur) + 0.048)
                    standoff_cur = -stand_back * d_3d + np.array([0.0, 0.0, standoff_z], dtype=np.float64)

                    palm_contact_pos = contact_pt_cur - pre_gap * d_3d - R_p @ local_push_tip
                    qc, qpr, _, p1_c, _ = self.planner.solve_oriented_grasp_ik(
                        palm_contact_pos,
                        R_p,
                        standoff_vec=standoff_cur,
                        seed_qs=None,
                        rot_tol=rot_tol_c,
                        max_iters=qc_iters,
                    )
                    pre_jump_ok = float(np.max(np.abs(qpr - qc))) <= 1.15
                    pre_cols = []
                    pre_cam_ok = True
                    pre_arm_ok = True
                    pre_clut_ok = True
                    pre_henv_ok = True
                    tip_z_c = 0.0
                    palm_z_c = 0.0
                    for chk_idx, q_chk in enumerate((qpr, qc)):
                        self._set_scratch_pose(q_chk, q_hand_push, full_forward=True)
                        pre_cols.append(self._has_env_or_self_collision(obj_model.body_id))
                        clrs = self.robot_kin.check_clearances_from_mjdata(
                            self._scratch, scene_sdf, include_hand_env=(chk_idx == 1), env_only=False
                        )
                        if clrs["min_wrist_cam_clear_m"] < 0.020:
                            pre_cam_ok = False
                        if clrs["min_arm_clear_m"] < arm_req_c:
                            pre_arm_ok = False
                        if chk_idx == 1:
                            palm_z_c = float(self._scratch.xpos[self.palm_body_id, 2])
                            if is_thin_rod:
                                p_plm_c = self._scratch.xpos[self.palm_body_id]
                                R_plm_c = self._scratch.xmat[self.palm_body_id].reshape(3, 3)
                                tip_z_c = min(float((p_plm_c + R_plm_c @ tl)[2]) for tl in tip_locs)
                                henv_floor = -0.0042 if is_cross_rod else -0.0030
                                if clrs["min_hand_env_clear_m"] < henv_floor or tip_z_c < self.table_z + 0.0005:
                                    pre_henv_ok = False
                            elif clrs["min_hand_env_clear_m"] < min_henv_req:
                                pre_henv_ok = False
                        if has_clutter and self._hand_clutter_clearance(scene_sdf) < 0.006:
                            pre_clut_ok = False

                    if is_thin_rod:
                        any_table_jam = bool(pre_cols[0][0] or (not pre_henv_ok))
                    else:
                        any_table_jam = any(tc for tc, _ in pre_cols) or (not pre_henv_ok)
                    if any_table_jam and (z_bump < z_bumps[-1]):
                        continue
                    if best_push is not None and (
                        p1_c >= (0.018 if is_thin_rod else (0.022 if is_tall else 0.030))
                        or (not pre_jump_ok)
                        or (not pre_cam_ok)
                        or (not pre_arm_ok)
                        or (not pre_clut_ok)
                        or any_table_jam
                        or any(sc for _, sc in pre_cols)
                    ):
                        continue

                    for ft in ft_candidates:
                        palm_end_pos = contact_pt_cur + (eff_dist + ft) * d_3d - R_p @ local_push_tip
                        palm_mid_pos = 0.5 * (palm_contact_pos + palm_end_pos)
                        if is_thin_rod or is_tall or is_low_small:
                            # Chained midpoint IK keeps horizontal stroke flat across tabletop
                            qm, _, _, pm_c, _ = self.planner.solve_oriented_grasp_ik(
                                palm_mid_pos,
                                R_p,
                                standoff_vec=np.zeros(3),
                                seed_qs=[qc],
                                rot_tol=rot_tol_e,
                                max_iters=60 if is_tall else 50,
                            )
                            qe, _, _, p2_c, _ = self.planner.solve_oriented_grasp_ik(
                                palm_end_pos,
                                R_p,
                                standoff_vec=np.zeros(3),
                                seed_qs=[qm],
                                rot_tol=rot_tol_e,
                                max_iters=qe_iters,
                            )
                        else:
                            qe, _, _, p2_c, _ = self.planner.solve_oriented_grasp_ik(
                                palm_end_pos,
                                R_p,
                                standoff_vec=np.zeros(3),
                                seed_qs=[qc],
                                rot_tol=rot_tol_e,
                                max_iters=qe_iters,
                            )
                            if p2_c >= 0.040 or float(np.max(np.abs(qe - qc))) > 1.25:
                                qm_ch, _, _, _, _ = self.planner.solve_oriented_grasp_ik(
                                    palm_mid_pos,
                                    R_p,
                                    standoff_vec=np.zeros(3),
                                    seed_qs=[qc],
                                    rot_tol=rot_tol_e,
                                    max_iters=45,
                                )
                                qe_ch, _, _, p2_ch, _ = self.planner.solve_oriented_grasp_ik(
                                    palm_end_pos,
                                    R_p,
                                    standoff_vec=np.zeros(3),
                                    seed_qs=[qm_ch],
                                    rot_tol=rot_tol_e,
                                    max_iters=qe_iters,
                                )
                                if float(np.max(np.abs(qe_ch - qc))) <= 1.25 and (
                                    float(np.max(np.abs(qe - qc))) > 1.25 or p2_ch < p2_c
                                ):
                                    qe, p2_c = qe_ch, p2_ch
                                if p2_c >= 0.040:
                                    qe_fb, _, _, p2_fb, _ = self.planner.solve_oriented_grasp_ik(
                                        palm_end_pos,
                                        R_p,
                                        standoff_vec=np.zeros(3),
                                        seed_qs=None,
                                        rot_tol=rot_tol_e,
                                        max_iters=qefb_iters,
                                    )
                                    if float(np.max(np.abs(qe_fb - qc))) <= 1.25 and p2_fb < p2_c:
                                        qe, p2_c = qe_fb, p2_fb

                            qm, _, _, pm_c, _ = self.planner.solve_oriented_grasp_ik(
                                palm_mid_pos,
                                R_p,
                                standoff_vec=np.zeros(3),
                                seed_qs=[0.5 * (qc + qe)],
                                rot_tol=rot_tol_e,
                                max_iters=35,
                            )
                            if pm_c > 0.035:
                                qm = 0.5 * (qc + qe)

                        stroke_jump_ok = (float(np.max(np.abs(qe - qc))) <= (1.45 if is_low_small else 1.25)) and pre_jump_ok

                        self._set_scratch_pose(qm, q_hand_push, full_forward=True)
                        mid_col = self._has_env_or_self_collision(obj_model.body_id)
                        palm_z_m = float(self._scratch.xpos[self.palm_body_id, 2])
                        clrs_m = self.robot_kin.check_clearances_from_mjdata(
                            self._scratch, scene_sdf, include_hand_env=True, env_only=(not is_compact_med)
                        )
                        clut_m = (self._hand_clutter_clearance(scene_sdf) >= 0.006) if has_clutter else True
                        tip_z_m = min(
                            float((self._scratch.xpos[self.palm_body_id] + self._scratch.xmat[self.palm_body_id].reshape(3, 3) @ tl)[2])
                            for tl in tip_locs
                        )

                        self._set_scratch_pose(qe, q_hand_push, full_forward=True)
                        end_col = self._has_env_or_self_collision(obj_model.body_id)
                        palm_z_e = float(self._scratch.xpos[self.palm_body_id, 2])
                        clrs_e = self.robot_kin.check_clearances_from_mjdata(
                            self._scratch, scene_sdf, include_hand_env=True, env_only=(not is_compact_med)
                        )
                        clut_e = (self._hand_clutter_clearance(scene_sdf) >= 0.006) if has_clutter else True
                        tip_z_e = min(
                            float((self._scratch.xpos[self.palm_body_id] + self._scratch.xmat[self.palm_body_id].reshape(3, 3) @ tl)[2])
                            for tl in tip_locs
                        )

                        cols = pre_cols + [mid_col, end_col]
                        cam_ok = (
                            pre_cam_ok
                            and (clrs_m["min_wrist_cam_clear_m"] >= 0.020)
                            and (clrs_e["min_wrist_cam_clear_m"] >= 0.020)
                        )
                        arm_ok = (
                            pre_arm_ok
                            and (clrs_m["min_arm_clear_m"] >= arm_req_me)
                            and (clrs_e["min_arm_clear_m"] >= arm_req_me)
                        )
                        clut_ok = pre_clut_ok and clut_m and clut_e
                        no_sc = all(not sc for _, sc in cols)
                        if is_thin_rod:
                            q_q1 = 0.5 * (qc + qm)
                            q_q3 = 0.5 * (qm + qe)
                            q_pts = [tip_z_c, tip_z_m, tip_z_e]
                            for q_sub in (q_q1, q_q3):
                                self._set_scratch_pose(q_sub, q_hand_push, full_forward=False)
                                p_s = self._scratch.xpos[self.palm_body_id]
                                r_s = self._scratch.xmat[self.palm_body_id].reshape(3, 3)
                                q_pts.append(min(float((p_s + r_s @ tl)[2]) for tl in tip_locs))
                            min_tip_stroke = min(q_pts)
                            max_tip_stroke = max(q_pts)
                            tip_z_cap = 0.0110 if is_cross_rod else 0.0095
                            henv_floor = -0.0042 if is_cross_rod else -0.0030
                            tip_z_ok = (
                                (min_tip_stroke >= self.table_z + 0.0005)
                                and (max_tip_stroke <= self.table_z + tip_z_cap)
                                and ((max_tip_stroke - min_tip_stroke) <= 0.0055)
                            )
                            hand_env_ok = bool(
                                pre_henv_ok
                                and tip_z_ok
                                and (clrs_m["min_hand_env_clear_m"] >= henv_floor)
                                and (clrs_e["min_hand_env_clear_m"] >= henv_floor)
                            )
                            no_tc = bool((not pre_cols[0][0]) and tip_z_ok)
                            ik_ok = (p1_c < 0.018) and (p2_c < 0.018) and (pm_c < 0.020) and stroke_jump_ok
                        else:
                            hand_env_ok = (
                                pre_henv_ok
                                and (clrs_m["min_hand_env_clear_m"] >= min_henv_req)
                                and (clrs_e["min_hand_env_clear_m"] >= min_henv_req)
                            )
                            no_tc = all(not tc for tc, _ in cols)
                            tip_fly_ok = (
                                (max(tip_z_m, tip_z_e) <= self.table_z + (0.014 if is_low_small else 0.015))
                                if (is_ultra_thin or is_low_small)
                                else True
                            )
                            if is_tall:
                                dz_palm = max(palm_z_c, palm_z_m, palm_z_e) - min(palm_z_c, palm_z_m, palm_z_e)
                                ik_ok = (
                                    (p1_c < 0.022)
                                    and (pm_c < 0.022)
                                    and (p2_c < 0.022)
                                    and (dz_palm <= (0.012 if is_slender_tall else 0.014))
                                    and stroke_jump_ok
                                )
                            else:
                                p2_cap = 0.024 if (is_ultra_thin or is_low_small) else 0.040
                                ik_ok = (p1_c < 0.030) and (p2_c < p2_cap) and tip_fly_ok and stroke_jump_ok
                        if (not no_tc) or (not hand_env_ok):
                            any_table_jam = True
                        valid_now = bool(no_sc and no_tc and hand_env_ok and ik_ok and cam_ok and arm_ok and clut_ok)
                        rank = (
                            (20.0 if no_sc else 0.0)
                            + (20.0 if no_tc else -30.0)
                            + (15.0 if hand_env_ok else -25.0)
                            + (15.0 if (cam_ok and arm_ok) else -20.0)
                            + (10.0 if clut_ok else -25.0)
                            + (10.0 if ik_ok else -20.0 * float(p1_c + p2_c))
                            + (-25.0 if not stroke_jump_ok else 0.0)
                            + (2.0 * (ft / max(ft_candidates[0], 1e-4)) if valid_now else 0.0)
                        )
                        if rank > best_rank:
                            best_rank = rank
                            best_push = (
                                qpr, qc, qm, qe, p1_c, p2_c, no_sc, no_tc, cam_ok, arm_ok, stroke_jump_ok,
                                contact_pt_cur.copy(), palm_contact_pos.copy(), palm_end_pos.copy(), R_p.copy(),
                            )
                        if valid_now:
                            found_valid = True
                            break
                    if found_valid or not any_table_jam:
                        break
                if found_valid:
                    break
            if found_valid:
                break

        (
            q_pre, q_contact, q_mid, q_end, p1, p2, no_sc, no_tc, cam_ok, arm_ok, stroke_jump_ok,
            contact_pt, palm_contact_best, palm_end_best, R_end_best,
        ) = best_push

        q_low_back: Optional[np.ndarray] = None
        q_ret_back: Optional[np.ndarray] = None
        if anti_tip_slow:
            qlb_t, _, _, plb, _ = self.planner.solve_oriented_grasp_ik(
                palm_contact_best - 0.036 * d_3d,
                R_end_best,
                standoff_vec=np.zeros(3),
                seed_qs=[q_contact],
                rot_tol=rot_tol_c,
                max_iters=45,
            )
            if plb < 0.030:
                self._set_scratch_pose(qlb_t, q_hand_push, full_forward=True)
                tc_lb, sc_lb = self._has_env_or_self_collision(obj_model.body_id)
                clrs_lb = self.robot_kin.check_clearances_from_mjdata(
                    self._scratch, scene_sdf, include_hand_env=True, env_only=False
                )
                clut_lb = (self._hand_clutter_clearance(scene_sdf) >= 0.006) if has_clutter else True
                if (
                    (not tc_lb)
                    and (not sc_lb)
                    and clrs_lb["min_wrist_cam_clear_m"] >= 0.020
                    and clrs_lb["min_arm_clear_m"] >= 0.012
                    and clrs_lb["min_hand_env_clear_m"] >= min_henv_req
                    and clut_lb
                ):
                    q_low_back = qlb_t

            if is_low_small or is_thin_rod:
                q_ret_back = None
                q_ret, _, _, p_ret, _ = self.planner.solve_oriented_grasp_ik(
                    palm_end_best + np.array([0.0, 0.0, 0.11], dtype=np.float64),
                    R_end_best,
                    standoff_vec=np.zeros(3),
                    seed_qs=[q_end],
                    rot_tol=0.28,
                    max_iters=50,
                )
                if p_ret > 0.045:
                    q_ret = np.clip(
                        q_end + np.array([0.0, -0.20, 0.0, 0.16, 0.0, 0.0, 0.0], dtype=np.float64),
                        FRANKA_ACT_LOWER,
                        FRANKA_ACT_UPPER,
                    )
            else:
                qrb_t, _, _, prb, _ = self.planner.solve_oriented_grasp_ik(
                    palm_end_best - 0.042 * d_3d,
                    R_end_best,
                    standoff_vec=np.zeros(3),
                    seed_qs=[q_end],
                    rot_tol=0.22,
                    max_iters=40,
                )
                q_ret_back = qrb_t if prb <= 0.035 else q_mid.copy()
                q_ret, _, _, p_ret, _ = self.planner.solve_oriented_grasp_ik(
                    palm_end_best - 0.042 * d_3d + np.array([0.0, 0.0, 0.11], dtype=np.float64),
                    R_end_best,
                    standoff_vec=np.zeros(3),
                    seed_qs=[q_ret_back],
                    rot_tol=0.28,
                    max_iters=45,
                )
                if p_ret > 0.045:
                    q_ret = np.clip(
                        q_ret_back + np.array([0.0, -0.20, 0.0, 0.16, 0.0, 0.0, 0.0], dtype=np.float64),
                        FRANKA_ACT_LOWER,
                        FRANKA_ACT_UPPER,
                    )
        else:
            q_ret, _, _, p_ret, _ = self.planner.solve_oriented_grasp_ik(
                palm_end_best + np.array([0.0, 0.0, 0.11], dtype=np.float64) - 0.035 * d_3d,
                R_end_best,
                standoff_vec=np.zeros(3),
                seed_qs=[q_end],
                max_iters=60,
            )
            if p_ret > 0.045:
                q_ret = np.clip(
                    q_end + np.array([0.0, -0.20, 0.0, 0.16, 0.0, 0.0, 0.0], dtype=np.float64),
                    FRANKA_ACT_LOWER,
                    FRANKA_ACT_UPPER,
                )

        push_ok = bool(best_pq.feasible and p1 < 0.030 and p2 < 0.040 and stroke_jump_ok and no_sc and no_tc and cam_ok and arm_ok)
        if not push_ok:
            log_anomaly(
                "planner.push",
                "PUSH_PLAN_DEGRADED",
                f"plan_push for '{body_name}' failed constraint(s): best_pq={best_pq.feasible}, p1={p1:.3f}, p2={p2:.3f}, jump_ok={stroke_jump_ok}, no_sc={no_sc}, no_tc={no_tc}, cam_ok={cam_ok}, arm_ok={arm_ok}",
                severity="WARNING",
                hint="Inspect push direction, table/self-collision clearance, or posture mode.",
                body_name=body_name,
                posture=posture_type,
                p1=round(float(p1), 4),
                p2=round(float(p2), 4),
                stroke_jump_ok=bool(stroke_jump_ok),
                no_sc=bool(no_sc),
                no_tc=bool(no_tc),
                cam_ok=bool(cam_ok),
                arm_ok=bool(arm_ok),
            )
        else:
            log_event(
                "planner.push",
                "push_plan_ready",
                f"Planned {posture_type} push for '{body_name}' (dir_xy={d_xy.round(2).tolist()}, com_align={best_pq.com_colinearity:.2f})",
                level=logging.DEBUG,
                body_name=body_name,
                posture=posture_type,
                com_align=round(float(best_pq.com_colinearity), 3),
            )

        return PushPlan(
            success=push_ok,
            q_arm_pre=q_pre,
            q_arm_contact=q_contact,
            q_arm_push_end=q_end,
            q_hand_push=q_hand_push,
            push_contact_world=contact_pt,
            push_dir_xy=d_xy,
            push_quality=best_pq,
            posture_type=posture_type,
            q_arm_retract=q_ret,
            q_arm_push_mid=q_mid,
            q_arm_low_back=q_low_back,
            q_arm_retreat_back=q_ret_back,
            anti_tip_slow=anti_tip_slow,
        )
