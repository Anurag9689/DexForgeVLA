"""
Batched PyTorch CUDA Analytical Damped-Least-Squares 7-DoF Franka Arm IK.

Replaces sequential CPU `mj_jacBody` loops when evaluating dozens of grasp modes
per scene with a single vectorized GPU pass using exact kinematic trees from
`GPURobotKinematics`, falling back to CPU `ProceduralGraspPlanner` only on rare
unconverged boundary cases.
"""

from typing import Dict, Optional, Tuple
import mujoco
import numpy as np
import torch

from tactile.gpu_object_sdf import GPUSceneSDF
from tactile.gpu_robot_kinematics import GPURobotKinematics, _axis_angle_to_rotmat_torch
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER


_FRANKA_HOME_NP = np.array([0.029, 0.617, 0.232, -1.69, 2.67, 3.28, -0.464], dtype=np.float32)


class GPUBatchedArmIK:
    """Vectorized PyTorch CUDA 6-DoF `rh_palm` inverse kinematics solver."""

    def __init__(
        self,
        robot_kin: GPURobotKinematics,
        cpu_planner: Optional[object] = None,
    ):
        self.kin = robot_kin
        self.cpu_planner = cpu_planner
        self.device = robot_kin.device
        self.dtype = robot_kin.dtype

        self.arm_lower = robot_kin.arm_lower
        self.arm_upper = robot_kin.arm_upper
        self.home_q = torch.tensor(_FRANKA_HOME_NP, dtype=self.dtype, device=self.device)
        self.seed_center = torch.tensor(
            [0.029, 1.38, 0.058, -1.56, 2.67, 2.24, -1.22], dtype=self.dtype, device=self.device
        )
        self.eye6 = torch.eye(6, dtype=self.dtype, device=self.device)
        # Precompute static joint-pivot offset flags so FK/Jacobian avoids per-iteration GPU->CPU syncs
        self._body_has_jpos: Dict[int, bool] = {
            bid: bool(float(torch.max(torch.abs(t_pos))) > 1e-8)
            for bid, t_pos in self.kin._body_jnt_pos_t.items()
        }

    def _forward_arm_with_jacobian(
        self, q_arm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluates batched Franka FK along with the exact 6x7 geometric Jacobian at `rh_palm`,
        plus arm skin and D435i wrist-camera collision spheres.
        """
        B = q_arm.shape[0]
        n_ab = len(self.kin._arm_chain_mj)
        pos_list = [torch.empty(0)] * n_ab
        rot_list = [torch.empty(0)] * n_ab
        mj_to_idx = {bid: i for i, bid in enumerate(self.kin._arm_chain_mj)}

        eye3 = torch.eye(3, dtype=self.dtype, device=self.device).unsqueeze(0).expand(B, 3, 3)
        zero3 = torch.zeros((B, 3), dtype=self.dtype, device=self.device)

        jnt_pivots = [zero3] * 7
        jnt_axes = [zero3] * 7

        for idx, bid in enumerate(self.kin._arm_chain_mj):
            pid_mj = int(self.kin.model.body_parentid[bid])
            if pid_mj == 0:
                p_p, R_p = zero3, eye3
            else:
                p_idx = mj_to_idx[pid_mj]
                p_p, R_p = pos_list[p_idx], rot_list[p_idx]

            b_pos = self.kin._body_pos_t[bid]
            b_rot = self.kin._body_rot_t[bid]
            slot = self.kin._arm_jnt_slot.get(bid, -1)
            if slot >= 0:
                ang = q_arm[:, slot]
                ax_loc = self.kin._body_jnt_axis_t[bid]
                R_pre = torch.einsum("bij,jk->bik", R_p, b_rot)
                z_w = torch.einsum("bij,j->bi", R_pre, ax_loc)
                jpos = self.kin._body_jnt_pos_t[bid]
                if self._body_has_jpos.get(bid, False):
                    p_piv = p_p + torch.einsum("bij,j->bi", R_p, b_pos) + torch.einsum("bij,j->bi", R_pre, jpos)
                    R_j = _axis_angle_to_rotmat_torch(ax_loc, ang)
                    p_rel = b_pos + b_rot @ (jpos - torch.einsum("bij,j->bi", R_j, jpos))
                else:
                    p_piv = p_p + torch.einsum("bij,j->bi", R_p, b_pos)
                    R_j = _axis_angle_to_rotmat_torch(ax_loc, ang)
                    p_rel = b_pos.unsqueeze(0).expand(B, 3)

                jnt_pivots[slot] = p_piv
                jnt_axes[slot] = z_w
                pos_list[idx] = p_p + torch.einsum("bij,bj->bi", R_p, p_rel)
                rot_list[idx] = torch.einsum("bij,bjk->bik", R_pre, R_j)
            else:
                pos_list[idx] = p_p + torch.einsum("bij,j->bi", R_p, b_pos)
                rot_list[idx] = torch.einsum("bij,jk->bik", R_p, b_rot)

        a_pos = torch.stack(pos_list, dim=1)
        a_rot = torch.stack(rot_list, dim=1)

        att_idx = mj_to_idx[self.kin.attachment_body_id]
        cam_idx = mj_to_idx[self.kin.wrist_cam_body_id]

        b_p = self.kin._body_pos_t[self.kin.palm_body_id]
        b_r = self.kin._body_rot_t[self.kin.palm_body_id]
        palm_pos = a_pos[:, att_idx] + torch.einsum("bij,j->bi", a_rot[:, att_idx], b_p)
        palm_rot = torch.einsum("bij,jk->bik", a_rot[:, att_idx], b_r)

        piv_t = torch.stack(jnt_pivots, dim=1)  # (B, 7, 3)
        ax_t = torch.stack(jnt_axes, dim=1)     # (B, 7, 3)
        rel_p = palm_pos.unsqueeze(1) - piv_t   # (B, 7, 3)
        J_p = torch.cross(ax_t, rel_p, dim=-1).transpose(1, 2)  # (B, 3, 7)
        J_r = ax_t.transpose(1, 2)                              # (B, 3, 7)

        as_R = a_rot[:, self.kin.arm_col_bidx]
        as_p = a_pos[:, self.kin.arm_col_bidx]
        as_w = as_p + torch.einsum("bkij,kj->bki", as_R, self.kin.arm_col_local)
        as_r = self.kin.arm_col_rad.view(1, -1, 1).expand(B, -1, 1)
        arm_spheres = torch.cat([as_w, as_r], dim=-1)

        wc_pos = a_pos[:, cam_idx]
        wc_rot = a_rot[:, cam_idx]
        cs_w = wc_pos.unsqueeze(1) + torch.einsum("bij,kj->bki", wc_rot, self.kin.wrist_cam_spheres_local)
        cs_r = self.kin.wrist_cam_spheres_rad.view(1, -1, 1).expand(B, -1, 1)
        wrist_cam_spheres = torch.cat([cs_w, cs_r], dim=-1)

        return palm_pos, palm_rot, J_p, J_r, arm_spheres, wrist_cam_spheres

    def _run_dls_loop(
        self,
        t_pos: torch.Tensor,
        t_rot: torch.Tensor,
        q_seed: torch.Tensor,
        max_iters: int,
        pos_tol: float,
        rot_tol: float,
        damping: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs vectorized DLS iterations for `(N, 3)` targets initialized at `q_seed (N, 7)`."""
        N = t_pos.shape[0]
        q_seed_c = torch.clamp(q_seed, self.arm_lower.unsqueeze(0), self.arm_upper.unsqueeze(0))
        q_cur = q_seed_c.clone()
        damp_eye = float(damping) * self.eye6.unsqueeze(0)
        rot_w = 0.45

        with torch.no_grad():
            for it_i in range(max(1, int(max_iters))):
                p_cur, r_cur, J_p, J_r, _, _ = self._forward_arm_with_jacobian(q_cur)
                err_p = t_pos - p_cur
                R_err = torch.bmm(t_rot, r_cur.transpose(1, 2))
                er = 0.5 * torch.stack(
                    [
                        R_err[:, 2, 1] - R_err[:, 1, 2],
                        R_err[:, 0, 2] - R_err[:, 2, 0],
                        R_err[:, 1, 0] - R_err[:, 0, 1],
                    ],
                    dim=-1,
                )
                p_err = torch.linalg.norm(err_p, dim=-1)
                r_err = torch.linalg.norm(er, dim=-1)
                active = (p_err >= pos_tol) | (r_err >= rot_tol)
                if it_i >= 25:
                    active = active & (p_err <= 0.14)
                if it_i >= 15 and (it_i % 5 == 0) and (not bool(torch.any(active))):
                    break

                J = torch.cat([J_p, rot_w * J_r], dim=1)               # (N, 6, 7)
                err_v = torch.cat([err_p, rot_w * er], dim=-1)         # (N, 6)
                dq_null = 0.025 * (q_seed_c - q_cur)                   # (N, 7)
                rhs = err_v - torch.bmm(J, dq_null.unsqueeze(-1)).squeeze(-1)
                JJT = torch.bmm(J, J.transpose(1, 2)) + damp_eye       # (N, 6, 6)
                w = torch.linalg.solve(JJT, rhs.unsqueeze(-1))         # (N, 6, 1)
                dq = torch.bmm(J.transpose(1, 2), w).squeeze(-1) + dq_null
                dq = torch.clamp(dq, -0.25, 0.25)
                q_next = torch.clamp(q_cur + 0.65 * dq, self.arm_lower.unsqueeze(0), self.arm_upper.unsqueeze(0))
                q_cur = torch.where(active.unsqueeze(-1), q_next, q_cur)

            p_f, r_f, _, _, _, _ = self._forward_arm_with_jacobian(q_cur)
            p_err_f = torch.linalg.norm(t_pos - p_f, dim=-1)
            R_err_f = torch.bmm(t_rot, r_f.transpose(1, 2))
            er_f = 0.5 * torch.stack(
                [
                    R_err_f[:, 2, 1] - R_err_f[:, 1, 2],
                    R_err_f[:, 0, 2] - R_err_f[:, 2, 0],
                    R_err_f[:, 1, 0] - R_err_f[:, 0, 1],
                ],
                dim=-1,
            )
            r_err_f = torch.linalg.norm(er_f, dim=-1)
        return q_cur, p_err_f, r_err_f

    def _build_primary_seeds(self, t_pos: torch.Tensor) -> torch.Tensor:
        """Constructs `(B, 8, 7)` azimuth-aligned primary arm seeds covering wrist-flip branches."""
        B = t_pos.shape[0]
        az = torch.atan2(t_pos[:, 1] - (-0.2), t_pos[:, 0] - (-0.305))
        lo0, hi0 = self.arm_lower[0], self.arm_upper[0]

        s_az = self.seed_center.unsqueeze(0).expand(B, 7).clone()
        s_az[:, 0] = torch.clamp(az - 0.15, lo0, hi0)

        s_side = torch.tensor(
            [0.0, 1.15, 0.15, -1.85, 1.45, 1.85, -0.85], dtype=self.dtype, device=self.device
        ).unsqueeze(0).expand(B, 7).clone()
        s_side[:, 0] = torch.clamp(az, lo0, hi0)

        s_home = self.home_q.unsqueeze(0).expand(B, 7)

        s_overhead = torch.tensor(
            [0.0, 0.85, -0.15, -1.95, 2.35, 2.65, -0.75], dtype=self.dtype, device=self.device
        ).unsqueeze(0).expand(B, 7).clone()
        s_overhead[:, 0] = torch.clamp(az + 0.15, lo0, hi0)

        s_side_alt = torch.tensor(
            [0.0, 1.05, -0.35, -1.75, -1.45, 1.95, 0.85], dtype=self.dtype, device=self.device
        ).unsqueeze(0).expand(B, 7).clone()
        s_side_alt[:, 0] = torch.clamp(az - 0.35, lo0, hi0)

        s_low_reach = torch.tensor(
            [0.0, 1.48, 0.10, -1.35, 2.60, 2.05, -1.35], dtype=self.dtype, device=self.device
        ).unsqueeze(0).expand(B, 7).clone()
        s_low_reach[:, 0] = torch.clamp(az, lo0, hi0)

        s_wrist_flip1 = torch.tensor(
            [0.0, 1.20, 0.25, -1.65, -2.40, 2.15, 1.15], dtype=self.dtype, device=self.device
        ).unsqueeze(0).expand(B, 7).clone()
        s_wrist_flip1[:, 0] = torch.clamp(az, lo0, hi0)

        s_wrist_flip2 = torch.tensor(
            [0.0, 1.05, 0.45, -1.80, -1.80, 2.55, 0.45], dtype=self.dtype, device=self.device
        ).unsqueeze(0).expand(B, 7).clone()
        s_wrist_flip2[:, 0] = torch.clamp(az + 0.25, lo0, hi0)

        return torch.stack(
            [s_az, s_side, s_home, s_overhead, s_side_alt, s_low_reach, s_wrist_flip1, s_wrist_flip2], dim=1
        )

    def _solve_multi_seed(
        self,
        t_pos: torch.Tensor,
        t_rot: torch.Tensor,
        max_iters: int,
        pos_tol: float,
        rot_tol: float,
        damping: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = t_pos.shape[0]
        seeds_6 = self._build_primary_seeds(t_pos)
        n_seeds = seeds_6.shape[1]
        q_flat, pe_flat, re_flat = self._run_dls_loop(
            t_pos.unsqueeze(1).expand(B, n_seeds, 3).reshape(B * n_seeds, 3),
            t_rot.unsqueeze(1).expand(B, n_seeds, 3, 3).reshape(B * n_seeds, 3, 3),
            seeds_6.reshape(B * n_seeds, 7),
            max_iters=max_iters,
            pos_tol=pos_tol,
            rot_tol=rot_tol,
            damping=damping,
        )
        q_s = q_flat.view(B, n_seeds, 7)
        pe_s = pe_flat.view(B, n_seeds)
        re_s = re_flat.view(B, n_seeds)
        best_idx = torch.argmin(pe_s + 0.04 * re_s, dim=1)
        b_ar = torch.arange(B, device=self.device)
        return q_s[b_ar, best_idx].clone(), pe_s[b_ar, best_idx].clone(), re_s[b_ar, best_idx].clone()

    def solve_pose_batch(
        self,
        target_pos: torch.Tensor,
        target_rot: torch.Tensor,
        seed_qs: Optional[torch.Tensor] = None,
        max_iters: int = 40,
        pos_tol: float = 4e-3,
        rot_tol: float = 0.08,
        damping: float = 8e-3,
        cpu_fallback: bool = True,
        cpu_fallback_pos_cap: float = 0.08,
        cpu_fallback_rot_cap: float = 0.65,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Solves batched 6-DoF IK for `B` target palm poses using 6 canonical primary
        seeds on CUDA, or warm-starts from `seed_qs (B, 7)` with a GPU multi-seed rescue pass.

        Returns:
            (q_sol [B,7], pos_err [B], rot_err [B], converged [B]) on `self.device`.
        """
        t_pos = torch.as_tensor(target_pos, dtype=self.dtype, device=self.device).reshape(-1, 3)
        t_rot = torch.as_tensor(target_rot, dtype=self.dtype, device=self.device).reshape(-1, 3, 3)
        B = t_pos.shape[0]
        if B == 0:
            empty_q = torch.zeros((0, 7), dtype=self.dtype, device=self.device)
            empty_s = torch.zeros((0,), dtype=self.dtype, device=self.device)
            return empty_q, empty_s, empty_s, torch.zeros((0,), dtype=torch.bool, device=self.device)

        if seed_qs is None:
            q_sol, p_err, r_err = self._solve_multi_seed(
                t_pos, t_rot, max_iters=max_iters, pos_tol=pos_tol, rot_tol=rot_tol, damping=damping
            )
        else:
            s_in = torch.as_tensor(seed_qs, dtype=self.dtype, device=self.device).reshape(B, 7)
            q_sol, p_err, r_err = self._run_dls_loop(
                t_pos, t_rot, s_in, max_iters=max_iters, pos_tol=pos_tol, rot_tol=rot_tol, damping=damping
            )
            fail_idx = torch.nonzero((p_err > 0.025) | (r_err > 0.32), as_tuple=False).squeeze(-1)
            if int(fail_idx.numel()) > 0:
                q_r, pe_r, re_r = self._solve_multi_seed(
                    t_pos[fail_idx], t_rot[fail_idx], max_iters=max_iters, pos_tol=pos_tol, rot_tol=rot_tol, damping=damping
                )
                better = (pe_r + 0.04 * re_r) < (p_err[fail_idx] + 0.04 * r_err[fail_idx])
                if bool(torch.any(better)):
                    b_loc = fail_idx[better]
                    q_sol[b_loc] = q_r[better]
                    p_err[b_loc] = pe_r[better]
                    r_err[b_loc] = re_r[better]

        conv = (p_err < pos_tol * 1.5) & (r_err < rot_tol * 1.5)

        if cpu_fallback and self.cpu_planner is not None:
            need_cpu = torch.nonzero(
                ((p_err > 0.025) | (r_err > 0.32))
                & (p_err <= float(cpu_fallback_pos_cap))
                & (r_err <= float(cpu_fallback_rot_cap)),
                as_tuple=False,
            ).squeeze(-1)
            if int(need_cpu.numel()) > 0:
                tp_np = t_pos[need_cpu].detach().cpu().numpy().astype(np.float64)
                tr_np = t_rot[need_cpu].detach().cpu().numpy().astype(np.float64)
                sq_np = (
                    None
                    if seed_qs is None
                    else torch.as_tensor(seed_qs, dtype=self.dtype, device=self.device)
                    .reshape(B, 7)[need_cpu]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                for k_loc, b_i in enumerate(need_cpu.tolist()):
                    qc_cpu, _, c_cpu, pe_cpu, re_cpu = self.cpu_planner.solve_oriented_grasp_ik(
                        tp_np[k_loc],
                        tr_np[k_loc],
                        standoff_vec=np.zeros(3),
                        seed_qs=None if sq_np is None else [sq_np[k_loc]],
                        pos_tol=pos_tol,
                        rot_tol=rot_tol,
                        max_iters=max(60, int(max_iters)),
                    )
                    if (pe_cpu + 0.04 * re_cpu) < float(p_err[b_i].item() + 0.04 * r_err[b_i].item()):
                        q_sol[b_i] = torch.tensor(qc_cpu, dtype=self.dtype, device=self.device)
                        p_err[b_i] = float(pe_cpu)
                        r_err[b_i] = float(re_cpu)
                        conv[b_i] = bool(c_cpu)

        return q_sol, p_err, r_err, conv

    def solve_grasp_pre_lift_batch(
        self,
        palm_pos: torch.Tensor,
        palm_rot: torch.Tensor,
        standoff_vecs: torch.Tensor,
        lift_dz: float = 0.17,
        scene_sdf: Optional[GPUSceneSDF] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Solves `q_grasp`, warm-started `q_pre = palm_pos + standoff_vecs`, and
        warm-started `q_lift = palm_pos + [0, 0, lift_dz]` in batched CUDA, and
        audits wrist-cam / arm SDF clearances against `scene_sdf` when provided.

        Returns:
            (q_grasp [B,7], q_pre [B,7], q_lift [B,7], valid_mask [B], min_cam_clear [B], min_arm_clear [B])
        """
        t_pos = torch.as_tensor(palm_pos, dtype=self.dtype, device=self.device).reshape(-1, 3)
        t_rot = torch.as_tensor(palm_rot, dtype=self.dtype, device=self.device).reshape(-1, 3, 3)
        st_v = torch.as_tensor(standoff_vecs, dtype=self.dtype, device=self.device).reshape(-1, 3)
        B = t_pos.shape[0]
        if B == 0:
            eq = torch.zeros((0, 7), dtype=self.dtype, device=self.device)
            eb = torch.zeros((0,), dtype=torch.bool, device=self.device)
            ef = torch.zeros((0,), dtype=self.dtype, device=self.device)
            return eq, eq, eq, eb, ef, ef

        q_grasp, pe_g, re_g, _ = self.solve_pose_batch(
            t_pos, t_rot, seed_qs=None, max_iters=45, pos_tol=0.005, rot_tol=0.08, cpu_fallback=True
        )
        ok_g = (pe_g <= 0.025) & (re_g <= 0.32)

        q_pre, pe_p, re_p, _ = self.solve_pose_batch(
            t_pos + st_v, t_rot, seed_qs=q_grasp, max_iters=40, pos_tol=0.006, rot_tol=0.10, cpu_fallback=True
        )
        ok_p = (pe_p <= 0.035) & (re_p <= 0.36)

        lift_off = torch.tensor([0.0, 0.0, float(lift_dz)], dtype=self.dtype, device=self.device).view(1, 3)
        q_lift, pe_l, _, _ = self.solve_pose_batch(
            t_pos + lift_off, t_rot, seed_qs=q_grasp, max_iters=35, pos_tol=0.015, rot_tol=0.35, cpu_fallback=True
        )
        ok_l = pe_l <= 0.045
        fallback_lift = torch.clamp(
            0.60 * q_grasp + 0.40 * self.home_q.unsqueeze(0),
            self.arm_lower.unsqueeze(0),
            self.arm_upper.unsqueeze(0),
        )
        q_lift = torch.where(ok_l.unsqueeze(-1), q_lift, fallback_lift)

        min_cam = torch.full((B,), 0.25, dtype=self.dtype, device=self.device)
        min_arm = torch.full((B,), 0.25, dtype=self.dtype, device=self.device)
        if scene_sdf is not None:
            with torch.no_grad():
                q_all = torch.cat([q_grasp, q_pre, q_lift], dim=0)
                _, _, arm_sp, cam_sp, _, _ = self.kin.forward_arm(q_all)
                n_cam = cam_sp.shape[1]
                ac_sp = torch.cat([cam_sp, arm_sp], dim=1)
                ac_c = scene_sdf.full_scene_sdf(ac_sp[..., :3]) - ac_sp[..., 3]
                cam_vals = torch.min(ac_c[:, :n_cam], dim=-1).values.view(3, B)
                arm_vals = torch.min(ac_c[:, n_cam:], dim=-1).values.view(3, B)
                min_cam = torch.min(cam_vals, dim=0).values
                min_arm = torch.min(arm_vals, dim=0).values

        clr_ok = (min_cam >= 0.016) & (min_arm >= 0.010)
        valid_mask = ok_g & ok_p & clr_ok
        return q_grasp, q_pre, q_lift, valid_mask, min_cam, min_arm
