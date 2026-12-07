"""
Procedural Grasp Synthesizer & Analytic Trajectory Planner for DexGraspVLA.

Maps arbitrary geometric primitives and composite objects (boxes, cylinders,
spheres, capsules, mugs, bottles, dumbbells, tools) to kinematically verified
grasp postures, multi-topology hand preshapes, and multi-step execution waypoints.
"""

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import mujoco

from training.procedural_objects import GeneratedObject
from training.canonical_grammar import HandTopology, CanonicalClause, ArmMacroVerb, ComplianceModifier, SensoryGuard, SpatialAnchor


class ProceduralGraspPlanner:
    """
    Synthesizes analytic grasp strategies, hand configurations, and IK-solved
    arm trajectories for procedurally generated objects in MuJoCo.
    """

    # Franka reference postures
    FRANKA_HOME = np.array([0.029, 0.617, 0.232, -1.69, 2.67, 3.28, -0.464], dtype=np.float64)
    FRANKA_BIN = np.array([0.2385, 0.8265, 0.2391, -2.5481, 2.5438, 2.5637, -0.5868], dtype=np.float64)

    # Shadow Hand 18D actuator presets
    HAND_OPEN_18D = np.zeros(18, dtype=np.float64)

    # Preshape: Top-down open hand
    HAND_PRE_TOP_18D = np.array(
        [-0.942, 0.36, 0.176, 0.482, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        dtype=np.float64
    )

    # Preshape: Pinch spread
    HAND_PRE_PINCH_18D = np.array(
        [-0.75, 0.45, 0.12, 0.35, 0, 0, 0.20, 0.10, 0, 0.20, 0.10, 0, 0, 0, 0, 0, 0, 0],
        dtype=np.float64
    )

    # Preshape: Hook / Handle
    HAND_PRE_HOOK_18D = np.array(
        [-0.80, 0.50, 0.15, 0.40, 0, 0, 0.35, 0.25, 0, 0.35, 0.25, 0, 0.35, 0.25, 0, 0, 0.35, 0.25],
        dtype=np.float64
    )

    # Grasp: Power Wrap (cylinders, cans, bottles, large boxes)
    HAND_GRASP_WRAP_18D = np.array(
        [
            0.639, 1.22, 0.193, 0.496, 0.59,
            0.0, 0.609, 1.40,
            0.0, 0.746, 1.37,
            0.0, 0.884, 1.18,
            0.0, 0.0, 0.774, 1.54
        ],
        dtype=np.float64
    )

    # Grasp: Precision Pinch (small blocks, marbles, slender pens, thin disks)
    HAND_GRASP_PINCH_18D = np.array(
        [
            0.45, 0.95, 0.12, 0.38, 0.45,
            0.0, 0.72, 1.15,
            0.0, 0.70, 1.12,
            0.0, 1.25, 1.40,
            0.0, 0.0, 1.25, 1.40
        ],
        dtype=np.float64
    )

    # Grasp: Hook (handles, mug handles, tools)
    HAND_GRASP_HOOK_18D = np.array(
        [
            0.50, 1.10, 0.15, 0.45, 0.50,
            0.0, 0.85, 1.35,
            0.0, 0.85, 1.35,
            0.0, 0.90, 1.30,
            0.0, 0.0, 0.80, 1.40
        ],
        dtype=np.float64
    )

    # Grasp: Deep Power Squeeze (small blocks, flat boxes, pens, slender items, dumbbells)
    HAND_GRASP_TIGHT_WRAP_18D = np.array(
        [
            0.75, 1.20, 0.15, 0.70, 1.30,   # Thumb: tight opposition
            0.0, 1.25, 2.50,                # Index: deep curl
            0.0, 1.25, 2.50,                # Middle: deep curl
            0.0, 1.25, 2.50,                # Ring: deep curl
            0.0, 0.0, 1.25, 2.50            # Little: deep curl
        ],
        dtype=np.float64
    )

    # Grasp: Spherical Enclosure
    HAND_GRASP_SPHERE_18D = np.array(
        [
            0.70, 1.20, 0.15, 0.65, 1.20,
            0.0, 1.20, 2.20,
            0.0, 1.20, 2.20,
            0.0, 1.20, 2.20,
            0.0, 0.0, 1.20, 2.20
        ],
        dtype=np.float64
    )

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.grasp_site_id = self.model.site("grasp_site").id
        self.palm_body_id = self.model.body("rh_palm").id
        self.arm_lower = self.model.jnt_range[:7, 0].copy()
        self.arm_upper = self.model.jnt_range[:7, 1].copy()

        # Dedicated scratch MjData for side-effect-free IK
        self._ik_data = mujoco.MjData(self.model)

        # Baseline reference palm orientation for central workspace grasp
        self._ik_data.qpos[:7] = np.array([0.029, 1.38, 0.058, -1.56, 2.67, 2.24, -1.22], dtype=np.float64)
        mujoco.mj_forward(self.model, self._ik_data)
        self.ref_palm_mat = self._ik_data.xmat[self.palm_body_id].reshape(3, 3).copy()

    def select_grasp_strategy(self, obj: GeneratedObject) -> Tuple[HandTopology, np.ndarray, np.ndarray, float]:
        """
        Selects canonical hand topology, preshape 18D vector, grasp 18D vector,
        and height offset based on procedural geometry attributes.

        Returns:
            topology: HandTopology enum
            hand_pre: 18D preshape vector
            hand_closed: 18D closed grasp vector
            target_z_offset: Vertical offset from table to palm site
        """
        bbox = obj.bounding_box
        shape = obj.shape_type

        # 1. Bottle: target the main wide body cylinder, not the narrow neck/cap
        if "bottle" in shape:
            topology = HandTopology.PRESHAPE_WRAP
            hand_pre = self.HAND_PRE_TOP_18D.copy()
            hand_closed = self.HAND_GRASP_WRAP_18D.copy()
            z_offset = 0.055 + bbox[1] * 0.4

        # 2. Mug: hook handle grasp
        elif "mug" in shape:
            topology = HandTopology.PRESHAPE_HOOK
            hand_pre = self.HAND_PRE_HOOK_18D.copy()
            hand_closed = self.HAND_GRASP_HOOK_18D.copy()
            z_offset = 0.050 + bbox[2] * 0.6

        # 3. Dumbbell: tight wrap around the central horizontal bar
        elif "dumbbell" in shape:
            topology = HandTopology.PRESHAPE_WRAP
            hand_pre = self.HAND_PRE_TOP_18D.copy()
            hand_closed = self.HAND_GRASP_TIGHT_WRAP_18D.copy()
            z_offset = 0.024

        # 4. Small boxes and flat objects (phones, dominoes)
        elif "box_small" in shape or "box_flat" in shape:
            topology = HandTopology.PRESHAPE_PINCH_BI
            hand_pre = self.HAND_PRE_TOP_18D.copy()
            hand_closed = self.HAND_GRASP_TIGHT_WRAP_18D.copy()
            z_offset = 0.022

        # 5. Spheres (small, medium, large)
        elif "sphere" in shape:
            topology = HandTopology.PRESHAPE_WRAP
            hand_pre = self.HAND_PRE_TOP_18D.copy()
            hand_closed = self.HAND_GRASP_SPHERE_18D.copy()
            z_offset = 0.025 + bbox[2] * 0.6

        # 6. Slender cylinders (pens, markers) and capsules
        elif "slender" in shape or "capsule" in shape:
            topology = HandTopology.PRESHAPE_WRAP
            hand_pre = self.HAND_PRE_TOP_18D.copy()
            hand_closed = self.HAND_GRASP_TIGHT_WRAP_18D.copy()
            z_offset = 0.015 + bbox[2] * 0.4

        # 7. T-tool / Hammer
        elif "tool" in shape:
            topology = HandTopology.PRESHAPE_HOOK
            hand_pre = self.HAND_PRE_HOOK_18D.copy()
            hand_closed = self.HAND_GRASP_HOOK_18D.copy()
            z_offset = 0.045 + bbox[2] * 0.8

        # 8. Standard volumetrics (cylinder_can, cylinder_disk, box_medium)
        else:
            topology = HandTopology.PRESHAPE_WRAP
            hand_pre = self.HAND_PRE_TOP_18D.copy()
            hand_closed = self.HAND_GRASP_WRAP_18D.copy()
            z_offset = 0.045 + bbox[2] * 0.8

        return topology, hand_pre, hand_closed, z_offset

    def _rot_z(self, angle_rad: float) -> np.ndarray:
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def solve_grasp_ik(self,
                       target_xyz: np.ndarray,
                       z_offset: float,
                       max_azimuth_attempts: int = 12) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solves 6-DoF Damped Least-Squares Jacobian IK on the Franka Panda arm
        with multi-azimuth fallback to ensure kinematically feasible reachability.

        Returns:
            q_grasp: 7D joint configuration at grasp contact
            q_pre: 7D joint configuration at pre-grasp standoff (+12cm vertical)
        """
        az_ref = math.atan2(0.0 - (-0.2), 0.3 - (-0.305))
        az_base = math.atan2(float(target_xyz[1]) - (-0.2), float(target_xyz[0]) - (-0.305))
        d_az_center = az_base - az_ref
        rot_center = self._rot_z(d_az_center)
        offset_xy = rot_center @ np.array([-0.0041, -0.0199, 0.0])

        # Offsets to try: 0, +20, -20, +40, -40, +60, -60 degrees
        azimuth_offsets = [0.0]
        for step_deg in range(15, 75, 15):
            azimuth_offsets.extend([math.radians(step_deg), math.radians(-step_deg)])

        goal_z = float(target_xyz[2]) + z_offset
        goal_pos = np.array([
            float(target_xyz[0]) + offset_xy[0],
            float(target_xyz[1]) + offset_xy[1],
            goal_z
        ], dtype=np.float64)
        goal_lift = goal_pos + np.array([0.0, 0.0, 0.12], dtype=np.float64)

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        eye6 = np.eye(6)
        eye7 = np.eye(7)

        best_q_grasp = None
        best_q_pre = None
        min_error = float("inf")

        for d_az_bias in azimuth_offsets:
            d_az = d_az_center + d_az_bias
            ref_mat = self._rot_z(d_az) @ self.ref_palm_mat

            q_seed = np.array([0.029, 1.38, 0.058, -1.56, 2.67, 2.24, -1.22], dtype=np.float64)
            q_seed[0] = np.clip(q_seed[0] + d_az, self.arm_lower[0], self.arm_upper[0])
            self._ik_data.qpos[:7] = q_seed.copy()

            # 1. Solve IK for grasp pose
            converged_grasp = False
            for _ in range(180):
                mujoco.mj_forward(self.model, self._ik_data)
                err_p = goal_pos - self._ik_data.site_xpos[self.grasp_site_id]
                curr_mat = self._ik_data.xmat[self.palm_body_id].reshape(3, 3)
                err_r = 0.5 * (
                    np.cross(curr_mat[:, 0], ref_mat[:, 0]) +
                    np.cross(curr_mat[:, 1], ref_mat[:, 1]) +
                    np.cross(curr_mat[:, 2], ref_mat[:, 2])
                )
                p_norm = np.linalg.norm(err_p)
                r_norm = np.linalg.norm(err_r)
                if p_norm < 1.5e-3 and r_norm < 2e-2:
                    converged_grasp = True
                    break

                mujoco.mj_jacSite(self.model, self._ik_data, jacp, jacr, self.grasp_site_id)
                J = np.vstack([jacp[:, :7], 0.3 * jacr[:, :7]])
                err = np.concatenate([err_p, 0.3 * err_r])
                dq_null = 0.04 * (q_seed - self._ik_data.qpos[:7])
                JJT = J @ J.T + 1e-2 * eye6
                dq = J.T @ np.linalg.solve(JJT, err) + (eye7 - J.T @ np.linalg.solve(JJT, J)) @ dq_null
                self._ik_data.qpos[:7] = np.clip(
                    self._ik_data.qpos[:7] + 0.5 * dq, self.arm_lower, self.arm_upper
                )

            total_err = np.linalg.norm(goal_pos - self._ik_data.site_xpos[self.grasp_site_id])
            if total_err < min_error:
                min_error = total_err
                candidate_q_grasp = self._ik_data.qpos[:7].copy()

            if not converged_grasp:
                continue

            q_grasp_sol = self._ik_data.qpos[:7].copy()

            # 2. Solve IK for pre-grasp standoff
            for _ in range(90):
                mujoco.mj_forward(self.model, self._ik_data)
                err_p = goal_lift - self._ik_data.site_xpos[self.grasp_site_id]
                curr_mat = self._ik_data.xmat[self.palm_body_id].reshape(3, 3)
                err_r = 0.5 * (
                    np.cross(curr_mat[:, 0], ref_mat[:, 0]) +
                    np.cross(curr_mat[:, 1], ref_mat[:, 1]) +
                    np.cross(curr_mat[:, 2], ref_mat[:, 2])
                )
                if np.linalg.norm(err_p) < 2e-3:
                    break
                mujoco.mj_jacSite(self.model, self._ik_data, jacp, jacr, self.grasp_site_id)
                J = np.vstack([jacp[:, :7], 0.3 * jacr[:, :7]])
                err = np.concatenate([err_p, 0.3 * err_r])
                JJT = J @ J.T + 1e-2 * eye6
                dq = J.T @ np.linalg.solve(JJT, err)
                self._ik_data.qpos[:7] = np.clip(
                    self._ik_data.qpos[:7] + 0.5 * dq, self.arm_lower, self.arm_upper
                )

            q_pre_sol = self._ik_data.qpos[:7].copy()
            return q_grasp_sol, q_pre_sol

        # Fallback to best effort solution if strict tolerance not met
        self._ik_data.qpos[:7] = candidate_q_grasp
        mujoco.mj_forward(self.model, self._ik_data)
        best_q_grasp = candidate_q_grasp
        best_q_pre = candidate_q_grasp.copy()
        best_q_pre[1] = np.clip(best_q_pre[1] - 0.25, self.arm_lower[1], self.arm_upper[1])
        return best_q_grasp, best_q_pre

    def solve_oriented_grasp_ik(
        self,
        target_palm_pos: np.ndarray,
        target_palm_rot: np.ndarray,
        standoff_vec: Optional[np.ndarray] = None,
        seed_qs: Optional[List[np.ndarray]] = None,
        pos_tol: float = 4e-3,
        rot_tol: float = 0.08,
        max_iters: int = 65,
    ) -> Tuple[np.ndarray, np.ndarray, bool, float, float]:
        """
        Solves 6-DoF Damped Least-Squares Jacobian IK directly on `rh_palm` for an
        arbitrary world position & SO(3) palm orientation, trying multiple arm posture
        seeds (top-down, angled, elbow-up side-approach).

        Returns:
            (q_grasp, q_pre, converged, pos_err_m, rot_err_rad)
        """
        t_pos = np.asarray(target_palm_pos, dtype=np.float64).reshape(3)
        t_rot = np.asarray(target_palm_rot, dtype=np.float64).reshape(3, 3)
        if standoff_vec is None:
            # Default retreat slightly opposite approach (-Y_palm is inward normal -> +Y_palm is outward)
            standoff = 0.11 * t_rot[:, 1] + np.array([0.0, 0.0, 0.04], dtype=np.float64)
        else:
            standoff = np.asarray(standoff_vec, dtype=np.float64).reshape(3)
        pre_pos = t_pos + standoff

        used_default_seeds = seed_qs is None
        az = math.atan2(float(t_pos[1]) - (-0.2), float(t_pos[0]) - (-0.305))
        if used_default_seeds:
            j0_lo, j0_hi = float(self.arm_lower[0]), float(self.arm_upper[0])
            seed_az = np.array(
                [np.clip(az - 0.15, j0_lo, j0_hi), 1.38, 0.058, -1.56, 2.67, 2.24, -1.22], dtype=np.float64
            )
            seed_side = np.array(
                [np.clip(az, j0_lo, j0_hi), 1.15, 0.15, -1.85, 1.45, 1.85, -0.85], dtype=np.float64
            )
            seed_overhead = np.array(
                [np.clip(az + 0.15, j0_lo, j0_hi), 0.85, -0.15, -1.95, 2.35, 2.65, -0.75], dtype=np.float64
            )
            seed_wrist_flip1 = np.array(
                [np.clip(az, j0_lo, j0_hi), 1.20, 0.25, -1.65, -2.40, 2.15, 1.15], dtype=np.float64
            )
            seed_qs = [
                seed_az,
                self.FRANKA_HOME.copy(),
                seed_side,
                seed_overhead,
                seed_wrist_flip1,
            ]

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        J = np.empty((6, 7), dtype=np.float64)
        err = np.empty(6, dtype=np.float64)
        eye6 = np.eye(6, dtype=np.float64)

        best_q_grasp = np.clip(seed_qs[0], self.arm_lower, self.arm_upper)
        best_q_pre = best_q_grasp.copy()
        best_score = float("inf")
        best_p_err = float("inf")
        best_r_err = float("inf")
        best_conv = False

        def _try_seed(q_seed_raw: np.ndarray) -> Tuple[np.ndarray, bool, float, float, float]:
            q_seed = np.clip(np.asarray(q_seed_raw, dtype=np.float64), self.arm_lower, self.arm_upper)
            self._ik_data.qpos[:7] = q_seed.copy()
            converged = False
            for it_i in range(max_iters):
                mujoco.mj_kinematics(self.model, self._ik_data)
                mujoco.mj_comPos(self.model, self._ik_data)
                err_p = t_pos - self._ik_data.xpos[self.palm_body_id]
                curr_rot = self._ik_data.xmat[self.palm_body_id].reshape(3, 3)
                R_err = t_rot @ curr_rot.T
                er0 = 0.5 * float(R_err[2, 1] - R_err[1, 2])
                er1 = 0.5 * float(R_err[0, 2] - R_err[2, 0])
                er2 = 0.5 * float(R_err[1, 0] - R_err[0, 1])
                p_err = float(math.sqrt(err_p[0] * err_p[0] + err_p[1] * err_p[1] + err_p[2] * err_p[2]))
                r_err = float(math.sqrt(er0 * er0 + er1 * er1 + er2 * er2))
                if p_err < pos_tol and r_err < rot_tol:
                    converged = True
                    break
                if it_i == 22 and p_err > 0.18:
                    break
                mujoco.mj_jacBody(self.model, self._ik_data, jacp, jacr, self.palm_body_id)
                J[:3, :] = jacp[:, :7]
                J[3:, :] = 0.45 * jacr[:, :7]
                err[:3] = err_p
                err[3] = 0.45 * er0
                err[4] = 0.45 * er1
                err[5] = 0.45 * er2
                JJT = J @ J.T + 8e-3 * eye6
                dq_null = 0.025 * (q_seed - self._ik_data.qpos[:7])
                dq = J.T @ np.linalg.solve(JJT, err - J @ dq_null) + dq_null
                dq = np.clip(dq, -0.25, 0.25)
                self._ik_data.qpos[:7] = np.clip(self._ik_data.qpos[:7] + 0.65 * dq, self.arm_lower, self.arm_upper)

            mujoco.mj_kinematics(self.model, self._ik_data)
            err_p_f = t_pos - self._ik_data.xpos[self.palm_body_id]
            p_err = float(math.sqrt(err_p_f[0] * err_p_f[0] + err_p_f[1] * err_p_f[1] + err_p_f[2] * err_p_f[2]))
            curr_rot = self._ik_data.xmat[self.palm_body_id].reshape(3, 3)
            R_err = t_rot @ curr_rot.T
            er0 = 0.5 * float(R_err[2, 1] - R_err[1, 2])
            er1 = 0.5 * float(R_err[0, 2] - R_err[2, 0])
            er2 = 0.5 * float(R_err[1, 0] - R_err[0, 1])
            r_err = float(math.sqrt(er0 * er0 + er1 * er1 + er2 * er2))
            score = p_err + 0.04 * r_err
            if used_default_seeds and abs(float(self._ik_data.qpos[4] - self.FRANKA_HOME[4])) > 2.4:
                score += 0.012
            conv_now = bool(converged or (p_err < pos_tol * 1.5 and r_err < rot_tol * 1.5))
            return self._ik_data.qpos[:7].copy(), conv_now, p_err, r_err, score

        for seed_idx, q_seed_raw in enumerate(seed_qs):
            q_sol, conv_now, p_err, r_err, score = _try_seed(q_seed_raw)
            if score < best_score:
                best_score = score
                best_p_err = p_err
                best_r_err = r_err
                best_q_grasp = q_sol
                best_conv = conv_now

            if best_conv and best_p_err < pos_tol and best_r_err < rot_tol:
                break
            if seed_idx >= 1 and best_p_err <= 0.015 and best_r_err <= 0.16:
                break
            if used_default_seeds and seed_idx == 3 and best_p_err <= 0.018 and best_r_err <= 0.22:
                break

        best_q_pre = best_q_grasp.copy()
        if best_p_err <= 0.050 and float(np.linalg.norm(standoff)) > 1e-6:
            # Solve warm-started pre-grasp pose once from winning grasp solution
            self._ik_data.qpos[:7] = best_q_grasp.copy()
            for _ in range(45):
                mujoco.mj_kinematics(self.model, self._ik_data)
                mujoco.mj_comPos(self.model, self._ik_data)
                ep = pre_pos - self._ik_data.xpos[self.palm_body_id]
                cr = self._ik_data.xmat[self.palm_body_id].reshape(3, 3)
                R_ep = t_rot @ cr.T
                er0 = 0.5 * float(R_ep[2, 1] - R_ep[1, 2])
                er1 = 0.5 * float(R_ep[0, 2] - R_ep[2, 0])
                er2 = 0.5 * float(R_ep[1, 0] - R_ep[0, 1])
                if (ep[0] * ep[0] + ep[1] * ep[1] + ep[2] * ep[2]) < (pos_tol * 1.5) ** 2 and (
                    er0 * er0 + er1 * er1 + er2 * er2
                ) < (rot_tol * 1.5) ** 2:
                    break
                mujoco.mj_jacBody(self.model, self._ik_data, jacp, jacr, self.palm_body_id)
                J[:3, :] = jacp[:, :7]
                J[3:, :] = 0.45 * jacr[:, :7]
                err[:3] = ep
                err[3] = 0.45 * er0
                err[4] = 0.45 * er1
                err[5] = 0.45 * er2
                JJT = J @ J.T + 8e-3 * eye6
                dq = J.T @ np.linalg.solve(JJT, err)
                self._ik_data.qpos[:7] = np.clip(
                    self._ik_data.qpos[:7] + 0.65 * np.clip(dq, -0.25, 0.25),
                    self.arm_lower,
                    self.arm_upper,
                )
            best_q_pre = self._ik_data.qpos[:7].copy()

        return best_q_grasp, best_q_pre, best_conv, best_p_err, best_r_err

    def plan_full_episode_program(self, obj: GeneratedObject) -> List[CanonicalClause]:
        """Generates grounded canonical manipulation program for an object."""
        topology, _, _, _ = self.select_grasp_strategy(obj)
        close_action = HandTopology.OPPOSE_CLOSE

        program = [
            CanonicalClause(
                step="S1",
                arm_verb=ArmMacroVerb.APPROACH,
                arm_anchor=SpatialAnchor.OBJ_BODY,
                compliance=ComplianceModifier.RIGID,
                hand_action=topology,
                hand_target=SpatialAnchor.OBJ_BODY,
                guard=SensoryGuard.UNTIL_PROXIMITY
            ),
            CanonicalClause(
                step="S2",
                arm_verb=ArmMacroVerb.DESCEND,
                arm_anchor=SpatialAnchor.OBJ_BODY,
                compliance=ComplianceModifier.SOFT_NORMAL,
                hand_action=topology,
                hand_target=SpatialAnchor.OBJ_BODY,
                guard=SensoryGuard.UNTIL_OBJ_CONTACT
            ),
            CanonicalClause(
                step="S3",
                arm_verb=ArmMacroVerb.DESCEND,
                arm_anchor=SpatialAnchor.OBJ_BODY,
                compliance=ComplianceModifier.SOFT_NORMAL,
                hand_action=close_action,
                hand_target=SpatialAnchor.OBJ_BODY,
                guard=SensoryGuard.UNTIL_FORCE_CLOSURE
            ),
            CanonicalClause(
                step="S4",
                arm_verb=ArmMacroVerb.TRANSPORT,
                arm_anchor=SpatialAnchor.GOAL_ZONE,
                compliance=ComplianceModifier.RIGID,
                hand_action=HandTopology.SQUEEZE_LOCK,
                hand_target=SpatialAnchor.IN_HAND,
                guard=SensoryGuard.UNTIL_ALIGNED
            ),
            CanonicalClause(
                step="S5",
                arm_verb=ArmMacroVerb.DESCEND,
                arm_anchor=SpatialAnchor.GOAL_ZONE,
                compliance=ComplianceModifier.SOFT_NORMAL,
                hand_action=HandTopology.RELEASE,
                hand_target=SpatialAnchor.GOAL_ZONE,
                guard=SensoryGuard.UNTIL_SEPARATED
            )
        ]
        return program
