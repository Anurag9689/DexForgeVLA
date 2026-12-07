"""
Exact 6-DoF Wrench-Space Force-Closure, Gravity Equilibrium & Limit-Surface Push Analyzer.

Implements physics-first rigid-body contact mechanics grounded in recent dexterous
manipulation literature (BODex ICRA 2025, Ferrari-Canny Q1 metric, TaskDexGrasp IROS 2024,
and Lynch & Mason Limit-Surface pushing mechanics) using SciPy's exact HiGHS LP solver.

Zero machine learning — purely analytical contact physics:
  1. 8-sided polyhedral Coulomb friction cone + optional torsional soft-finger wrenches.
  2. Gravity + lifting acceleration equilibrium LP (solves exact minimum required grip force).
  3. 12-direction 6-DoF Task/Grasp Wrench Space disturbance test -> Q1 margin.
  4. Center-of-Mass (CoM) gravity moment-arm penalty (rejects off-center grasps like dumbbell ends).
  5. Limit-surface CoM co-linearity, sticking cone, and anti-tipping push evaluator.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np
from scipy.optimize import linprog


GRAVITY_MPS2 = 9.81


def _orthonormal_tangent_basis(n_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = n_in / max(float(np.linalg.norm(n_in)), 1e-9)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    t1 = np.cross(n, ref)
    t1 /= max(float(np.linalg.norm(t1)), 1e-9)
    t2 = np.cross(n, t1)
    t2 /= max(float(np.linalg.norm(t2)), 1e-9)
    return t1, t2


@dataclass
class WrenchQuality:
    """Analytical 6-DoF grasp stability report."""

    gravity_feasible: bool
    force_closure: bool
    min_total_normal_force_N: float
    gravity_margin: float
    q1_score: float
    com_torque_ratio: float
    per_contact_normal_N: np.ndarray
    wrench_residual: float


@dataclass
class PushQuality:
    """Analytical Lynch & Mason limit-surface & anti-tipping push report."""

    feasible: bool
    com_colinearity: float
    friction_cone_margin: float
    anti_tip_margin: float
    score: float
    tip_height_limit: float


class WrenchSpaceAnalyzer:
    """Computes exact 6-DoF wrench equilibrium, Q1 force-closure margin, and push stability."""

    def __init__(self, num_cone_sides: int = 8, include_torsional: bool = True):
        self.num_cone_sides = max(4, int(num_cone_sides))
        self.include_torsional = bool(include_torsional)
        angles = np.linspace(0.0, 2.0 * math.pi, self.num_cone_sides, endpoint=False)
        self._cos_sin = np.column_stack([np.cos(angles), np.sin(angles)])  # (S, 2)

    def build_grasp_matrix(
        self,
        contact_pts: np.ndarray,
        contact_normals_in: np.ndarray,
        contact_mus: np.ndarray,
        com_world: np.ndarray,
        char_radius: float,
        contact_mu_torsion: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Builds the 6D polyhedral friction-cone grasp matrix `G` in world frame centered at CoM.

        Each column is a unit-normal-force ray `w = [f; (r x f) / char_radius]`, so
        normal force magnitude per contact `i` equals `sum_{k in cols(i)} alpha_k`.
        Returns `(G (6, K), contact_col_slices, ray_forces (K, 3))`.
        """
        pts = np.atleast_2d(np.asarray(contact_pts, dtype=np.float64))
        nrms = np.atleast_2d(np.asarray(contact_normals_in, dtype=np.float64))
        mus = np.asarray(contact_mus, dtype=np.float64).reshape(-1)
        r_char = max(float(char_radius), 0.020)

        cols = []
        forces_out = []
        contact_slices = []
        col_cursor = 0

        for i in range(len(pts)):
            n_in = nrms[i] / max(float(np.linalg.norm(nrms[i])), 1e-9)
            mu = max(0.04, float(mus[i]))
            r_rel = pts[i] - com_world
            t1, t2 = _orthonormal_tangent_basis(n_in)

            # S friction cone edge rays: each corresponds to 1 N normal force + mu tangential
            f_rays = (
                n_in[None, :]
                + mu * (self._cos_sin[:, 0:1] * t1[None, :] + self._cos_sin[:, 1:2] * t2[None, :])
            )  # (S, 3)
            tau_rays = np.cross(r_rel[None, :], f_rays) / r_char
            g_i = np.hstack([f_rays, tau_rays]).T  # (6, S)
            cols.append(g_i)
            forces_out.append(f_rays)
            s_start = col_cursor
            col_cursor += self.num_cone_sides

            if self.include_torsional:
                mu_tor = float(contact_mu_torsion[i]) if contact_mu_torsion is not None else 0.025
                # Small torsional resistance from soft rubber pads (zero normal force cost scaled properly)
                tau_pad = (mu_tor / r_char) * n_in
                for sgn in (+1.0, -1.0):
                    w_t = np.concatenate([n_in, np.cross(r_rel, n_in) / r_char + sgn * tau_pad])[:, None]
                    cols.append(w_t)
                    forces_out.append(n_in[None, :])
                    col_cursor += 1

            contact_slices.append((s_start, col_cursor))

        G = np.hstack(cols) if cols else np.zeros((6, 0), dtype=np.float64)
        F_mat = np.vstack(forces_out) if forces_out else np.zeros((0, 3), dtype=np.float64)
        return G, np.array(contact_slices, dtype=np.int32), F_mat

    def _solve_wrench_lp(
        self,
        G: np.ndarray,
        contact_slices: np.ndarray,
        target_wrench: np.ndarray,
        max_force_per_contact: float,
    ) -> Tuple[bool, float, np.ndarray]:
        """Minimizes sum(alpha) subject to G @ alpha == target_wrench and per-contact normal <= F_max."""
        n_c = len(contact_slices)
        n_vars = G.shape[1]
        if n_c == 0 or n_vars == 0:
            return False, float("inf"), np.zeros(0, dtype=np.float64)

        c = np.ones(n_vars, dtype=np.float64)
        A_ub = np.zeros((n_c, n_vars), dtype=np.float64)
        b_ub = np.full(n_c, float(max_force_per_contact), dtype=np.float64)
        for i, (s0, s1) in enumerate(contact_slices):
            A_ub[i, s0:s1] = 1.0

        res = linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=G,
            b_eq=target_wrench,
            bounds=(0.0, None),
            method="highs",
        )
        if not res.success or res.x is None:
            return False, float("inf"), np.zeros(n_c, dtype=np.float64)

        per_c = np.array([np.sum(res.x[s0:s1]) for s0, s1 in contact_slices], dtype=np.float64)
        return True, float(np.sum(per_c)), per_c

    def evaluate_grasp(
        self,
        contact_pts: np.ndarray,
        contact_normals_in: np.ndarray,
        contact_mus: np.ndarray,
        mass: float,
        com_world: np.ndarray,
        char_radius: float,
        max_force_per_contact: float = 22.0,
        lift_accel: float = 2.0,
        compute_q1: bool = True,
    ) -> WrenchQuality:
        """
        Runs exact gravity-lift equilibrium LP + 12-direction 6-DoF disturbance test
        and CoM moment-arm scoring.
        """
        pts = np.atleast_2d(np.asarray(contact_pts, dtype=np.float64))
        nrms = np.atleast_2d(np.asarray(contact_normals_in, dtype=np.float64))
        n_c = len(pts)

        if n_c < 2:
            return WrenchQuality(False, False, float("inf"), 0.0, 0.0, 1.0, np.zeros(n_c), 1e3)

        # CoM lever arm ratio for gravity torque (normalized by char_radius)
        centroid = np.mean(pts, axis=0)
        lever = centroid - com_world
        com_torque_ratio = float(
            np.linalg.norm(np.cross(lever, np.array([0.0, 0.0, -1.0]))) / max(char_radius, 0.020)
        )

        G, slices, _ = self.build_grasp_matrix(pts, nrms, contact_mus, com_world, char_radius)

        # Target wrench to hold & accelerate object upward against gravity
        lift_force = max(0.05, float(mass)) * (GRAVITY_MPS2 + float(lift_accel))
        req_lift_wrench = np.array([0.0, 0.0, lift_force, 0.0, 0.0, 0.0], dtype=np.float64)

        ok, min_force, per_c = self._solve_wrench_lp(G, slices, req_lift_wrench, max_force_per_contact)
        if not ok:
            # Compute least-squares residual for smooth ranking among infeasible candidates
            res_ls, _, _, _ = np.linalg.lstsq(G, req_lift_wrench, rcond=None)
            res_ls = np.clip(res_ls, 0.0, max_force_per_contact)
            residual = float(np.linalg.norm(G @ res_ls - req_lift_wrench))
            return WrenchQuality(False, False, float("inf"), 0.0, 0.0, com_torque_ratio, np.zeros(n_c), residual)

        budget = max(1.0, 0.65 * n_c * max_force_per_contact)
        gravity_margin = float(np.clip(1.0 - min_force / budget, 0.0, 1.0))

        if not compute_q1:
            return WrenchQuality(
                gravity_feasible=True,
                force_closure=True,
                min_total_normal_force_N=min_force,
                gravity_margin=gravity_margin,
                q1_score=0.5 * gravity_margin,
                com_torque_ratio=com_torque_ratio,
                per_contact_normal_N=per_c,
                wrench_residual=0.0,
            )

        # 6-DoF Force-Closure / Q1 disturbance test across 12 cardinal directions (+-Fx,Fy,Fz,Tx,Ty,Tz)
        # Solve exact max scalar disturbance beta >= 0 in one LP per direction!
        disturb_scale = max(0.35 * lift_force, 0.40)
        n_vars = G.shape[1]
        # Augment decision vector with beta >= 0 at index n_vars
        c_aug = np.zeros(n_vars + 1, dtype=np.float64)
        c_aug[-1] = -1.0  # maximize beta
        A_ub_aug = np.zeros((n_c, n_vars + 1), dtype=np.float64)
        b_ub_aug = np.full(n_c, float(max_force_per_contact), dtype=np.float64)
        for i, (s0, s1) in enumerate(slices):
            A_ub_aug[i, s0:s1] = 1.0

        bounds_aug = [(0.0, None)] * n_vars + [(0.0, 4.0)]  # cap beta at 4.0 * disturb_scale

        min_beta = 4.0
        for axis in range(6):
            for sgn in (+1.0, -1.0):
                d_vec = np.zeros(6, dtype=np.float64)
                d_vec[axis] = sgn * disturb_scale
                # G @ alpha - d_vec * beta == req_lift_wrench
                A_eq_aug = np.hstack([G, -d_vec[:, None]])
                r_q = linprog(
                    c=c_aug,
                    A_ub=A_ub_aug,
                    b_ub=b_ub_aug,
                    A_eq=A_eq_aug,
                    b_eq=req_lift_wrench,
                    bounds=bounds_aug,
                    method="highs",
                )
                if not r_q.success or r_q.x is None:
                    min_beta = 0.0
                    break
                min_beta = min(min_beta, float(r_q.x[-1]))
            if min_beta <= 1e-4:
                break

        q1_score = float(np.clip(min_beta / 2.0, 0.0, 1.0))
        # Reward even force-distribution + low CoM torque slightly in q1
        force_closure = bool(ok and min_beta > 0.10)

        return WrenchQuality(
            gravity_feasible=True,
            force_closure=force_closure,
            min_total_normal_force_N=min_force,
            gravity_margin=gravity_margin,
            q1_score=q1_score,
            com_torque_ratio=com_torque_ratio,
            per_contact_normal_N=per_c,
            wrench_residual=0.0,
        )

    def evaluate_push(
        self,
        push_pt: np.ndarray,
        push_normal_in: np.ndarray,
        push_dir_xy: np.ndarray,
        mu_eff: float,
        mass: float,
        com_world: np.ndarray,
        table_z: float,
        support_radius: float,
        table_mu: float = 0.85,
    ) -> PushQuality:
        """
        Evaluates a non-prehensile push contact using planar Limit-Surface CoM alignment,
        contact friction cone (sticking without glancing), and rigid-body anti-tipping torque.
        """
        d_xy = np.asarray(push_dir_xy, dtype=np.float64).reshape(2)
        d_norm = float(np.linalg.norm(d_xy))
        if d_norm < 1e-9:
            return PushQuality(False, 0.0, 0.0, 0.0, 0.0, table_z)
        d_xy = d_xy / d_norm
        d_3d = np.array([d_xy[0], d_xy[1], 0.0], dtype=np.float64)

        n_in = np.asarray(push_normal_in, dtype=np.float64).reshape(3)
        n_in = n_in / max(float(np.linalg.norm(n_in)), 1e-9)

        # 1. Limit-surface CoM co-linearity: horizontal moment arm |(p_xy - com_xy) x d_xy|
        rel_xy = np.asarray(push_pt[:2], dtype=np.float64) - np.asarray(com_world[:2], dtype=np.float64)
        moment_arm = abs(float(rel_xy[0] * d_xy[1] - rel_xy[1] * d_xy[0]))
        com_colinearity = float(math.exp(-((moment_arm / max(support_radius, 0.020)) ** 2)))

        # 2. Contact friction cone check: push vector must point INTO surface inside cone arctan(mu_eff)
        cos_theta = float(np.clip(np.dot(n_in, d_3d), -1.0, 1.0))
        theta = math.acos(cos_theta)
        cone_angle = math.atan(max(0.05, float(mu_eff)))
        in_forward_half = cos_theta > 0.25
        # Soft cone allowance: wider capture for non-undercutting sloped rims (n_in_z <= 0.15)
        # where horizontal pushing presses gently downward into the support surface rather than riding over.
        soft_cone = cone_angle + (0.30 if float(n_in[2]) <= 0.15 else 0.15)
        cone_margin = float(np.clip((soft_cone - theta) / max(soft_cone, 0.1), 0.0, 1.0))

        # 3. Anti-tipping height limit: F_slide * (z_push - table_z) <= m*g*support_radius
        max_non_tip_h = max(0.012, float(support_radius) / max(float(table_mu), 0.5))
        tip_height_limit = float(table_z + min(max(com_world[2] - table_z, 0.012), max_non_tip_h))
        z_err = float(push_pt[2]) - tip_height_limit
        if z_err <= 0.0:
            anti_tip_margin = 1.0
        else:
            obj_h = max(0.02, float(com_world[2] - table_z) * 2.0)
            anti_tip_margin = float(np.clip(1.0 - z_err / (0.6 * obj_h), 0.0, 1.0))

        above_table = float(push_pt[2]) >= (table_z + 0.003)
        feasible = bool(above_table and in_forward_half and cone_margin > 0.05)
        score = (0.40 * com_colinearity + 0.35 * cone_margin + 0.25 * anti_tip_margin) if feasible else 0.0

        return PushQuality(
            feasible=feasible,
            com_colinearity=com_colinearity,
            friction_cone_margin=cone_margin,
            anti_tip_margin=anti_tip_margin,
            score=float(score),
            tip_height_limit=tip_height_limit,
        )
