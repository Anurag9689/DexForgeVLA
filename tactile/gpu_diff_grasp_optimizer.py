"""
Batched GPU Differentiable Dexterous Grasp Optimizer (PyTorch CUDA).

Jointly optimizes `B = 64..128` seeded grasp hypotheses `(palm_pos, palm_rot_6d, q_hand_18d)`
in parallel using automatic differentiation against:
  - Active-contact object SDF & palmar rubber pad normal alignment,
  - Differentiable Force Closure (DFC) + antipodal opposition + Coulomb gravity lift margin,
  - Center-of-Mass horizontal gravity lever minimization,
  - Exact non-penetration of hand bones/palm against target, tabletop, bin, and clutter,
  - Heavy collision barrier around `wrist_camera_mount` (D435i mesh) & `link7`,
  - Inter-finger non-adjacent self-collision barrier,
  - Unused-finger posture & tabletop-clearance regularization (`relaxed_extended` default),
  - Diversity Non-Maximum Suppression across `(finger_subset, SE(3), unused_style)`.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from tactile.gpu_object_sdf import GPUSceneSDF
from tactile.gpu_robot_kinematics import DIGIT_ACT_GROUPS, GPURobotKinematics, mat_to_rot6d, rot6d_to_mat
from tactile.grasp_manifold_sampler import SeededGraspBatch
from tactile.object_surface_model import ObjectPhysicsModel


@dataclass
class OptimizedGraspCandidate:
    palm_pos: np.ndarray            # (3,) float64
    palm_rot: np.ndarray            # (3, 3) float64
    q_hand_contact: np.ndarray      # (18,) float64
    unused_target_q: np.ndarray     # (18,) float64
    active_anchor_mask: np.ndarray  # (25,) bool
    active_digit_mask: np.ndarray   # (5,) bool
    uses_palm: bool
    mode_id: str
    engagement_level: str
    unused_style: str
    part_name: str
    target_pt: np.ndarray           # (3,)
    local_width: float
    parsimony_rank: int
    gpu_energy: float
    min_wrist_cam_clear_m: float
    min_l7_clear_m: float
    min_env_clear_m: float
    act_pts: np.ndarray             # (K, 3) contact points on object surface
    act_n_in: np.ndarray            # (K, 3) inward object normals
    act_mus: np.ndarray             # (K,) effective contact friction
    act_zone_indices: np.ndarray    # (K,) indices in 0..19 canonical tactile zones
    act_anchor_indices: np.ndarray  # (K,) exact indices in 0..24 kinematic anchors
    act_anchor_sdfs: Optional[np.ndarray] = None  # (K,) exact signed distances at active anchors


class GPUDiffGraspOptimizer:
    """Vectorized PyTorch CUDA optimizer for diverse multi-finger & palm-power grasps."""

    def __init__(self, robot_kin: GPURobotKinematics):
        self.kin = robot_kin
        self.device = robot_kin.device
        self.dtype = robot_kin.dtype

        # Build (5, 25) digit -> anchor membership mask for fast per-digit min contact loss
        self._anchor_digit_np = robot_kin.anchor_digit_idx.cpu().numpy().astype(np.int32)
        dig_anc = np.zeros((5, 25), dtype=bool)
        for d in range(5):
            dig_anc[d] = (self._anchor_digit_np == d)
        self.digit_anchor_mat = torch.tensor(dig_anc, dtype=self.dtype, device=self.device)

        # Build (5, 18) digit -> actuator mask
        dig_act = np.zeros((5, 18), dtype=np.float32)
        for d, grp in enumerate(DIGIT_ACT_GROUPS):
            for idx in grp:
                dig_act[d, idx] = 1.0
        self.digit_act_mat = torch.tensor(dig_act, dtype=self.dtype, device=self.device)

    def optimize(
        self,
        batch: SeededGraspBatch,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        n_iters: int = 26,
        max_keep: int = 16,
        return_diagnostics: bool = False,
    ):
        """Runs parallel Adam optimization over `batch` and returns diversity-NMS top candidates."""
        B = len(batch.mode_ids)
        dev = self.device
        dt = self.dtype

        t_palm_init = torch.tensor(batch.palm_pos, dtype=dt, device=dev)
        R_init = torch.tensor(batch.palm_rot, dtype=dt, device=dev)
        r6d_init = mat_to_rot6d(R_init)
        q_h_init = torch.tensor(batch.q_hand_init, dtype=dt, device=dev)
        u_hand_init = self.kin.q_hand_to_u(q_h_init)

        unused_target_q = torch.tensor(batch.unused_target_q, dtype=dt, device=dev)
        anc_mask = torch.tensor(batch.active_anchor_mask, dtype=dt, device=dev)       # (B, 25)
        dig_mask = torch.tensor(batch.active_digit_mask, dtype=dt, device=dev)        # (B, 5)
        uses_palm = torch.tensor(batch.uses_palm, dtype=torch.bool, device=dev)       # (B,)

        # Active actuator mask (B, 18) vs unused actuator mask (B, 18)
        act_dof_mask = (dig_mask @ self.digit_act_mat).clamp(0.0, 1.0)
        unused_dof_mask = 1.0 - act_dof_mask

        # Hoist constant collision & reduction masks outside CUDA-Graph capture
        sp_dig = self.kin.hand_col_digit  # (K_h,) in {-1, 0..4}
        sp_dig_clamped = sp_dig.clamp(min=0)
        sp_is_digit = (sp_dig >= 0).unsqueeze(0).expand(B, -1)
        sp_dig_active = torch.gather(dig_mask > 0.5, 1, sp_dig_clamped.unsqueeze(0).expand(B, -1))
        sp_is_unused = sp_is_digit & (~sp_dig_active)
        sp_is_active_distal = sp_dig_active & self.kin.hand_col_is_distal.unsqueeze(0).expand(B, -1)
        sp_is_palm_or_knuckle = (sp_dig < 0).unsqueeze(0).expand(B, -1)

        sp_act_dist_f = sp_is_active_distal.to(dt)
        sp_act_non_dist_f = (sp_dig_active & (~sp_is_active_distal)).to(dt)
        sp_unused_or_palm_f = (~sp_dig_active).to(dt)
        sp_solid_f = (sp_is_palm_or_knuckle | (sp_dig_active & (~sp_is_active_distal))).to(dt)
        sp_unused_f = sp_is_unused.to(dt)
        dig_anc_active_mask = (self.digit_anchor_mat.unsqueeze(0) > 0.5) & (anc_mask.unsqueeze(1) > 0.5)
        big_one_t = torch.ones((B, 5, 25), dtype=dt, device=dev)
        inv_anc_sum = 1.0 / torch.sum(anc_mask, dim=1).clamp(min=1.0)
        inv_dig_sum = 1.0 / torch.sum(dig_mask, dim=1).clamp(min=1.0)
        inv_unused_sum = 1.0 / torch.sum(unused_dof_mask, dim=1).clamp(min=1.0)
        pa = self.kin.hand_self_pair_a
        pb = self.kin.hand_self_pair_b
        h_rad_const = self.kin.hand_col_rad
        req_ab = (h_rad_const[pa] + h_rad_const[pb] + self.kin.hand_self_margin).unsqueeze(0)

        com_t = torch.tensor(obj_model.com_world, dtype=dt, device=dev).view(1, 3)
        r_char = max(float(obj_model.char_radius), 0.025)
        loc_w_t = torch.tensor(batch.local_widths, dtype=dt, device=dev).clamp(0.015, 0.080).view(B, 1, 1)
        obj_h = float(obj_model.aabb_max[2] - scene_sdf.table_z)
        low_palm_t = uses_palm & (obj_h < 0.042)
        other_env_margin = torch.where(
            low_palm_t,
            torch.tensor(0.010, dtype=dt, device=dev),
            torch.tensor(0.014, dtype=dt, device=dev),
        ).unsqueeze(1)
        l7_margin = torch.where(
            uses_palm,
            torch.tensor(0.028, dtype=dt, device=dev),
            torch.tensor(0.015, dtype=dt, device=dev),
        ).unsqueeze(1)

        t_palm = t_palm_init.clone().detach().requires_grad_(True)
        r_6d = r6d_init.clone().detach().requires_grad_(True)
        u_hand = u_hand_init.clone().detach().requires_grad_(True)

        lr_p = torch.tensor(0.010, dtype=dt, device=dev)
        lr_r = torch.tensor(0.055, dtype=dt, device=dev)
        lr_u = torch.tensor(0.14, dtype=dt, device=dev)
        opt = torch.optim.Adam(
            [
                {"params": [t_palm], "lr": lr_p},
                {"params": [r_6d], "lr": lr_r},
                {"params": [u_hand], "lr": lr_u},
            ],
            fused=(dev.type == "cuda"),
            capturable=(dev.type == "cuda"),
        )
        dig_only_np = np.ones((1, 25), dtype=np.float32)
        dig_only_np[0, 15:20] = 0.0
        digit_only_mask = torch.tensor(dig_only_np, dtype=dt, device=dev)

        def _evaluate_terms() -> Tuple[torch.Tensor, Dict[str, torch.Tensor], object, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
            R_p = rot6d_to_mat(r_6d)
            q_raw = self.kin.u_to_q_hand(u_hand)
            # Mix optimized joints on active DOFs + constrained posture on unused DOFs
            q_h = act_dof_mask * q_raw + unused_dof_mask * (0.25 * q_raw + 0.75 * unused_target_q)

            state = self.kin.forward_hand_from_palm(t_palm, R_p, q_h)

            h_pts = state.hand_spheres[..., :3]
            h_rad = state.hand_spheres[..., 3]
            cam_pts = state.wrist_cam_spheres[..., :3]
            cam_rad = state.wrist_cam_spheres[..., 3]
            l7_pts = state.arm_spheres[..., :3]
            l7_rad = state.arm_spheres[..., 3]

            n_anc = state.anchor_pos.shape[1]
            n_h = h_pts.shape[1]
            n_c = cam_pts.shape[1]

            # Batch all SDF queries into 2 calls per step to minimize CUDA Python dispatch overhead
            all_pts = torch.cat([state.anchor_pos, h_pts, cam_pts, l7_pts], dim=1)
            all_obj_sdf, all_obj_nrm, all_obj_mu = scene_sdf.object_sdf(all_pts)
            all_env_sdf = scene_sdf.env_sdf(all_pts[:, n_anc:])

            s_h = n_anc
            e_h = s_h + n_h
            s_c = e_h
            e_c = s_c + n_c

            a_sdf = all_obj_sdf[:, :n_anc]
            a_n_out = all_obj_nrm[:, :n_anc]
            a_mu = all_obj_mu[:, :n_anc]
            h_obj_sdf = all_obj_sdf[:, s_h:e_h]
            cam_obj_sdf = all_obj_sdf[:, s_c:e_c]
            l7_obj_sdf = all_obj_sdf[:, e_c:]

            h_env_sdf = all_env_sdf[:, :n_h]
            cam_env_sdf = all_env_sdf[:, n_h : n_h + n_c]
            l7_env_sdf = all_env_sdf[:, n_h + n_c :]

            # 1. Object SDF at all 25 palmar contact anchors (strong linear + quadratic pull!)
            pen_anchor = F.relu(-0.0010 - a_sdf)
            gap_anchor = F.relu(a_sdf)
            anc_err = 0.16 * gap_anchor + 10.0 * (gap_anchor * gap_anchor) + 8.0 * (pen_anchor * pen_anchor)
            l_contact_all = torch.sum(anc_err * anc_mask, dim=1) * inv_anc_sum

            # Digit-level guarantee: each active digit's closest active anchor touches object tightly
            per_dig_sdfs = torch.where(dig_anc_active_mask, a_sdf.unsqueeze(1), big_one_t)
            best_dig_sdf = torch.min(per_dig_sdfs, dim=-1).values  # (B, 5)
            dg_gap = F.relu(best_dig_sdf)
            dg_pen = F.relu(-0.0015 - best_dig_sdf)
            dig_err = 0.26 * dg_gap + 12.0 * (dg_gap * dg_gap) + 8.0 * (dg_pen * dg_pen)
            l_digit_touch = torch.sum(dig_err * dig_mask, dim=1) * inv_dig_sum
            l_contact = 0.45 * l_contact_all + 1.6 * l_digit_touch

            # 2. Pad normal alignment (pad outward normal aligns opposite object outward normal)
            n_in = -a_n_out
            n_dot = torch.sum(state.anchor_nrm * n_in, dim=-1)  # want +1
            l_normal = torch.sum((1.0 - n_dot) * anc_mask, dim=1) * inv_anc_sum

            # 3. Differentiable Force Closure (DFC, zero cusolver sync!) + CoM torque balance
            w_c = anc_mask * torch.exp(-torch.clamp(a_sdf, min=0.0) / 0.009)
            w_sum = torch.sum(w_c, dim=1, keepdim=True).clamp(min=1e-5)
            w_norm = w_c / w_sum

            centroid = torch.sum(w_norm.unsqueeze(-1) * state.anchor_pos, dim=1)  # (B, 3)
            net_f = torch.sum(w_norm.unsqueeze(-1) * n_in, dim=1)
            l_antipodal = torch.sum(net_f * net_f, dim=-1)

            # Moment equilibrium around contact centroid normalized by local width (eliminates scissor couple)
            r_cent = (state.anchor_pos - centroid.unsqueeze(1)) / loc_w_t
            tau_cent = torch.sum(w_norm.unsqueeze(-1) * torch.cross(r_cent, n_in, dim=-1), dim=1)
            l_moment = torch.sum(tau_cent * tau_cent, dim=-1)

            # CoM horizontal lever arm (minimizes gravity pitch torque)
            lever_com = (centroid - com_t) / r_char
            lever_xy_sq = lever_com[:, 0] ** 2 + lever_com[:, 1] ** 2 + 0.15 * lever_com[:, 2] ** 2
            l_com = lever_xy_sq

            # Fast sync-free wrench spread via Gram matrix pairwise opposition (zero linalg.inv)
            r_com_rel = (state.anchor_pos - com_t.unsqueeze(1)) / r_char
            taus = torch.cross(r_com_rel, n_in, dim=-1)
            G_mat = torch.cat([n_in, 0.7 * taus], dim=-1)  # (B, 25, 6)
            G_norm = G_mat / torch.sqrt(torch.sum(G_mat * G_mat, dim=-1, keepdim=True) + 1e-8)
            gram = torch.bmm(G_norm, G_norm.transpose(1, 2))  # (B, 25, 25)
            W_pair = w_norm.unsqueeze(2) * w_norm.unsqueeze(1)
            l_wrench_spread = 0.45 * torch.sum(W_pair * (torch.clamp(gram + 0.15, min=0.0) ** 2), dim=(1, 2))

            # Gravity lift capability on digit contacts + prevent downward-crushing fingertip normals
            mu_eff = torch.sqrt((a_mu * 1.6).clamp(min=0.05))
            n_z = n_in[..., 2]
            n_horiz = torch.sqrt((1.0 - n_z * n_z).clamp(min=1e-5))
            w_dig = w_c * digit_only_mask
            w_dig_norm = w_dig / torch.sum(w_dig, dim=1, keepdim=True).clamp(min=1e-5)
            lift_cap = torch.sum(w_dig_norm * (n_z + mu_eff * n_horiz), dim=1)
            l_downward = torch.sum(w_dig_norm * (F.relu(-0.32 - n_z) ** 2), dim=1)
            l_grav = F.relu(0.45 - lift_cap) ** 2

            l_dfc = 3.0 * l_antipodal + 2.0 * l_moment + l_wrench_spread + 1.4 * l_grav + 1.4 * l_downward

            # 4. Hand body vs target object penetration (zero bone/palm penetration!)
            h_obj_clear = h_obj_sdf - h_rad

            pen_distal = F.relu(-0.0015 - h_obj_clear)
            pen_solid = F.relu(0.0015 - h_obj_clear)
            keep_off_unused = F.relu(0.016 - h_obj_clear)
            l_obj_pen = (
                torch.mean((pen_distal ** 2) * sp_act_dist_f, dim=1) * 4.0
                + torch.mean((pen_solid ** 2) * sp_solid_f, dim=1) * 8.0
                + torch.mean((keep_off_unused ** 2) * sp_unused_f, dim=1) * 4.0
            )

            # 5. Hand vs environment (tabletop, bin, clutter): 3-tier linear + quadratic barrier
            #    so active distal tips clear >= 1-2 mm, active proximal/middle >= 8 mm, unused/palm >= 14 mm
            h_env_clear = h_env_sdf - h_rad
            env_viol_tip = F.relu((0.0010 if obj_h < 0.025 else 0.0020) - h_env_clear)
            env_viol_act_mid = F.relu(0.008 - h_env_clear)
            env_viol_other = F.relu(other_env_margin - h_env_clear)
            l_env = (
                torch.sum((0.06 * env_viol_tip + 14.0 * (env_viol_tip ** 2)) * sp_act_dist_f, dim=1)
                + torch.sum((0.06 * env_viol_act_mid + 14.0 * (env_viol_act_mid ** 2)) * sp_act_non_dist_f, dim=1)
                + torch.sum((0.06 * env_viol_other + 14.0 * (env_viol_other ** 2)) * sp_unused_or_palm_f, dim=1)
            )

            # 6. HEAVY linear + quadratic barrier on Wrist Camera (D435i mesh) & link7 vs full scene
            cam_clear = torch.minimum(cam_obj_sdf, cam_env_sdf) - cam_rad  # (B, 4)
            cam_v = F.relu(0.024 - cam_clear)
            l_cam = torch.sum(0.06 * cam_v + 16.0 * (cam_v ** 2), dim=1)

            l7_clear = torch.minimum(l7_obj_sdf, l7_env_sdf) - l7_rad
            l7_v = F.relu(l7_margin - l7_clear)
            l_l7 = torch.sum(0.025 * l7_v + 16.0 * (l7_v ** 2), dim=1)

            # 7. Inter-finger / palm self-collision barrier (1 mm between distal tips, 3 mm elsewhere)
            d_ab = torch.sqrt(torch.sum((h_pts[:, pa] - h_pts[:, pb]) ** 2, dim=-1) + 1e-10)
            l_self = torch.sum(F.relu(req_ab - d_ab) ** 2, dim=1)

            # 8. Unused-digit joint posture regularization (relaxed_extended / splayed_high / tucked_curled)
            l_unused_q = torch.sum(((q_h - unused_target_q) ** 2) * unused_dof_mask, dim=1) * inv_unused_sum

            # 9. Reachable Franka workspace hinge & dorsal-up camera sanity
            l_ws = (
                F.relu(0.03 - t_palm[:, 0]) ** 2
                + F.relu(t_palm[:, 0] - 0.48) ** 2
                + F.relu(-0.34 - t_palm[:, 1]) ** 2
                + F.relu(t_palm[:, 1] - 0.34) ** 2
                + F.relu(scene_sdf.table_z + 0.018 - t_palm[:, 2]) ** 2
                + 0.25 * F.relu(-0.20 - R_p[:, 2, 1]) ** 2
            )

            energy_vec = (
                380.0 * l_contact
                + 0.30 * l_normal
                + 1.6 * l_dfc
                + 1.0 * l_com
                + 2600.0 * l_obj_pen
                + 2400.0 * l_env
                + 3200.0 * l_cam
                + 2000.0 * l_l7
                + 1600.0 * l_self
                + 0.35 * l_unused_q
                + 30.0 * l_ws
            )
            min_cam_c = torch.min(cam_clear, dim=1).values
            min_l7_c = torch.min(l7_clear, dim=1).values
            min_env_c = torch.min(h_env_clear, dim=1).values
            return energy_vec, {
                "l_contact": l_contact,
                "l_dfc": l_dfc,
                "l_com": l_com,
                "l_cam": l_cam,
                "l_self": l_self,
            }, state, a_sdf, a_n_out, a_mu, (min_cam_c, min_l7_c, min_env_c), q_h, R_p

        total_it = max(1, int(n_iters))
        eta_min = 3e-4

        def _step_once() -> None:
            opt.zero_grad(set_to_none=False)
            energy_vec = _evaluate_terms()[0]
            torch.sum(energy_vec).backward()
            for p_var in (t_palm, r_6d, u_hand):
                if p_var.grad is not None:
                    p_var.grad.clamp_(-5.0, 5.0)
            opt.step()

        def _set_cos_lr(step_idx: int) -> None:
            fac = 0.5 * (1.0 + math.cos(math.pi * float(step_idx) / float(total_it)))
            lr_p.fill_(eta_min + (0.010 - eta_min) * fac)
            lr_r.fill_(eta_min + (0.055 - eta_min) * fac)
            lr_u.fill_(eta_min + (0.14 - eta_min) * fac)

        done_iters = 0
        captured = False
        if dev.type == "cuda" and total_it >= 2:
            try:
                cap_stream = torch.cuda.Stream(device=dev)
                cap_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(cap_stream):
                    _set_cos_lr(0)
                    _step_once()
                    done_iters = 1
                torch.cuda.current_stream(dev).wait_stream(cap_stream)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _step_once()
                captured = True
                for it in range(1, total_it):
                    _set_cos_lr(it)
                    g.replay()
            except Exception:
                captured = False

        if not captured:
            for it in range(done_iters, total_it):
                _set_cos_lr(it)
                _step_once()

        # Final deterministic evaluation
        with torch.no_grad():
            energy_vec, _, state, a_sdf, a_n_out, a_mu, clears, q_h_final, R_p_final = _evaluate_terms()
            min_cam_c, min_l7_c, min_env_c = clears

            t_np = t_palm.cpu().numpy().astype(np.float64)
            R_np = R_p_final.cpu().numpy().astype(np.float64)
            q_np = q_h_final.cpu().numpy().astype(np.float64)
            e_np = energy_vec.cpu().numpy().astype(np.float64)
            a_pts_np = state.anchor_pos.cpu().numpy().astype(np.float64)
            a_sdf_np = a_sdf.cpu().numpy().astype(np.float64)
            a_nrm_np = a_n_out.cpu().numpy().astype(np.float64)
            a_mu_np = a_mu.cpu().numpy().astype(np.float64)
            cam_c_np = min_cam_c.cpu().numpy().astype(np.float64)
            l7_c_np = min_l7_c.cpu().numpy().astype(np.float64)
            env_c_np = min_env_c.cpu().numpy().astype(np.float64)

        # Rank valid candidates cleanly while preventing high-anchor engagement levels from being starved
        order = np.argsort(e_np)
        valid_all: List[OptimizedGraspCandidate] = []
        diag: Dict[str, int] = {
            "total_batch": B,
            "rejected_cam": 0,
            "rejected_l7": 0,
            "rejected_env": 0,
            "rejected_nms": 0,
            "rejected_hits": 0,
            "kept": 0,
        }
        keep_lim = max(1, int(max_keep))
        for idx in order:
            cam_c = float(cam_c_np[idx])
            l7_c = float(l7_c_np[idx])
            env_c = float(env_c_np[idx])
            l7_req = 0.024 if bool(batch.uses_palm[idx]) else 0.013
            if cam_c < 0.018 or l7_c < l7_req or env_c < -0.0025:
                if cam_c < 0.018:
                    diag["rejected_cam"] += 1
                elif l7_c < l7_req:
                    diag["rejected_l7"] += 1
                else:
                    diag["rejected_env"] += 1
                continue

            # Diversity NMS within the same finger_subset + unused_style
            pp = t_np[idx]
            Rp = R_np[idx]
            mk = batch.mode_ids[idx]
            ust = batch.unused_styles[idx]
            dup = False
            for s in valid_all:
                if s.mode_id == mk and s.unused_style == ust:
                    dp = float(np.linalg.norm(pp - s.palm_pos))
                    tr = float(np.trace(Rp @ s.palm_rot.T))
                    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
                    if dp < 0.020 and ang_deg < 18.0:
                        dup = True
                        break
            if dup:
                diag["rejected_nms"] += 1
                continue

            # Require genuine close contact on at least 2 distinct active digits (zero fake projection!)
            mask_b = batch.active_anchor_mask[idx]
            cand_sdfs = a_sdf_np[idx]
            hits = np.where(mask_b & (cand_sdfs <= 0.008))[0]
            hit_digits = {int(self._anchor_digit_np[h]) for h in hits if int(self._anchor_digit_np[h]) >= 0}
            if len(hits) < 2 or len(hit_digits) < 2:
                diag["rejected_hits"] += 1
                continue

            act_pts = a_pts_np[idx, hits] - cand_sdfs[hits, None] * a_nrm_np[idx, hits]
            act_n_in = -a_nrm_np[idx, hits]
            # Map anchor indices 20..24 -> canonical tactile zone indices 0..4 for Jacobian/tactile compatibility
            act_zones = np.where(hits >= 20, hits - 20, hits).astype(np.int64)
            pad_mus = np.where(act_zones < 15, 1.6, 1.0)
            act_mus = np.sqrt(np.maximum(a_mu_np[idx, hits], 0.05) * pad_mus)

            valid_all.append(
                OptimizedGraspCandidate(
                    palm_pos=pp,
                    palm_rot=Rp,
                    q_hand_contact=q_np[idx],
                    unused_target_q=batch.unused_target_q[idx].astype(np.float64),
                    active_anchor_mask=mask_b.copy(),
                    active_digit_mask=batch.active_digit_mask[idx].copy(),
                    uses_palm=bool(batch.uses_palm[idx]),
                    mode_id=mk,
                    engagement_level=batch.engagement_levels[idx],
                    unused_style=ust,
                    part_name=batch.part_names[idx],
                    target_pt=batch.target_pts[idx].copy(),
                    local_width=float(batch.local_widths[idx]),
                    parsimony_rank=int(batch.parsimony_ranks[idx]),
                    gpu_energy=float(e_np[idx]),
                    min_wrist_cam_clear_m=cam_c,
                    min_l7_clear_m=l7_c,
                    min_env_clear_m=float(env_c_np[idx]),
                    act_pts=act_pts,
                    act_n_in=act_n_in,
                    act_mus=act_mus,
                    act_zone_indices=act_zones,
                    act_anchor_indices=hits.astype(np.int64),
                    act_anchor_sdfs=cand_sdfs[hits].astype(np.float64),
                )
            )

        selected: List[OptimizedGraspCandidate] = []
        used_idx = set()
        seen_modes = set()
        # Guarantee top thumb-opposed palm wrap (if present) + top candidate per distinct grasp mode
        for i_c, cand in enumerate(valid_all):
            if len(selected) >= keep_lim:
                break
            if cand.mode_id == "power_palm_wrap" and cand.mode_id not in seen_modes:
                selected.append(cand)
                used_idx.add(i_c)
                seen_modes.add(cand.mode_id)
        for i_c, cand in enumerate(valid_all):
            if len(selected) >= keep_lim:
                break
            if i_c not in used_idx and cand.mode_id not in seen_modes:
                selected.append(cand)
                used_idx.add(i_c)
                seen_modes.add(cand.mode_id)
        for i_c, cand in enumerate(valid_all):
            if len(selected) >= keep_lim:
                break
            if i_c not in used_idx:
                selected.append(cand)
                used_idx.add(i_c)

        diag["kept"] = len(selected)
        if return_diagnostics:
            return selected, diag
        return selected
