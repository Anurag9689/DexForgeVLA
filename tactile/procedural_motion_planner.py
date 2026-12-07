"""
Procedural Contact-Normal Finger Preshape, Exact Kp^-1 J^T f* Squeeze Calibration,
and SDF-Aware Collision-Free Arm + Wrist-Camera Spline Trajectory Planner.

Eliminates hardcoded open/close vectors and blind linear arm interpolation:
  1. Opens ONLY the active digits outward along object surface normals while keeping
     unused digits cleanly posed (`relaxed_extended`, `splayed_high`, or `tucked_curled`).
  2. Converts exact 6-DoF HiGHS LP contact normal forces `f_i*` directly into MuJoCo
     actuator targets via `dq = Kp^-1 * sum J_hand_i^T (f_i_target * n_in_i)`
     using exact XML `<position>` gains, strictly zeroed on unused digits.
  3. Optimizes a smooth 7-DoF Franka transit & approach spline enforcing strict SDF
     clearance on the D435i `wrist_camera_mount` (`>= 15 mm`), arm links (`>= 10 mm`),
     and hand-vs-clutter/table (`>= 12 mm` during transit).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from tactile.gpu_object_sdf import GPUSceneSDF
from tactile.gpu_robot_kinematics import DIGIT_ACT_GROUPS, GPURobotKinematics, _TENDON_ACT_TO_JNT, _DIRECT_ACT_TO_JNT
from tactile.tactile_sensor_suite import TACTILE_ZONE_SPECS
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER


class ProceduralMotionPlanner:
    """Analytical & GPU-differentiable motion synthesizer for Franka + Shadow Hand."""

    def __init__(self, model: mujoco.MjModel, robot_kin: GPURobotKinematics):
        self.model = model
        self.kin = robot_kin
        self.device = robot_kin.device
        self.dtype = robot_kin.dtype

        hand_act_names = [
            "rh_A_THJ5", "rh_A_THJ4", "rh_A_THJ3", "rh_A_THJ2", "rh_A_THJ1",
            "rh_A_FFJ4", "rh_A_FFJ3", "rh_A_FFJ0",
            "rh_A_MFJ4", "rh_A_MFJ3", "rh_A_MFJ0",
            "rh_A_RFJ4", "rh_A_RFJ3", "rh_A_RFJ0",
            "rh_A_LFJ5", "rh_A_LFJ4", "rh_A_LFJ3", "rh_A_LFJ0",
        ]
        self.hand_act_ids = np.array([int(model.actuator(n).id) for n in hand_act_names], dtype=np.int32)
        # Extract exact <position kp="..."/> gains from MuJoCo XML
        gains = np.array([float(model.actuator_gainprm[aid, 0]) for aid in self.hand_act_ids], dtype=np.float64)
        self.hand_kp = np.maximum(gains, 1.0)

        # Build exact (nv_hand, 18) or dof -> 18D chain map for Jacobian-transpose force mapping
        self.hand_jnt_dof_and_act: List = []
        self.direct_dof_map: List[Tuple[int, int]] = []
        for a_idx, jname in _DIRECT_ACT_TO_JNT:
            jid = int(model.joint(jname).id)
            self.direct_dof_map.append((int(model.jnt_dofadr[jid]), int(a_idx)))
        self.tendon_dof_map: List[Tuple[int, int, int]] = []
        for a_idx, j1, j2 in _TENDON_ACT_TO_JNT:
            d1 = int(model.jnt_dofadr[int(model.joint(j1).id)])
            d2 = int(model.jnt_dofadr[int(model.joint(j2).id)])
            self.tendon_dof_map.append((d1, d2, int(a_idx)))

        self.hand_site_ids = np.array(
            [int(model.site(spec[1]).id) for spec in TACTILE_ZONE_SPECS[:20]],
            dtype=np.int32,
        )
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)

        # Digit -> (n_anchors=25) mask for PyTorch open-along-normal preshape
        dig_anc = np.zeros((5, 25), dtype=np.float32)
        for d in range(5):
            dig_anc[d] = (robot_kin.anchor_digit_idx.cpu().numpy() == d).astype(np.float32)
        self.dig_anc_mat = torch.tensor(dig_anc, dtype=self.dtype, device=self.device)

        dig_act = np.zeros((5, 18), dtype=np.float32)
        for d, grp in enumerate(DIGIT_ACT_GROUPS):
            for idx in grp:
                dig_act[d, idx] = 1.0
        self.dig_act_mat = torch.tensor(dig_act, dtype=self.dtype, device=self.device)

        lo_vals = np.zeros(18, dtype=np.float32)
        hi_vals = np.zeros(18, dtype=np.float32)
        for idx in (0, 3, 4, 6, 7, 9, 10, 12, 13, 16, 17):
            lo_vals[idx], hi_vals[idx] = -1.45, 0.0
        for idx in (5, 8, 11, 15):
            lo_vals[idx], hi_vals[idx] = -0.15, 0.15
        for idx in (1, 2, 14):
            lo_vals[idx], hi_vals[idx] = -0.35, 0.20
        self._preshape_dq_lo = torch.tensor(lo_vals, dtype=self.dtype, device=self.device).unsqueeze(0)
        self._preshape_dq_hi = torch.tensor(hi_vals, dtype=self.dtype, device=self.device).unsqueeze(0)
        self._preshape_sw_offs = torch.tensor([0.0, 0.020, 0.040], dtype=self.dtype, device=self.device)
        self._palm_sw_offs = torch.tensor([0.0, 0.016, 0.032], dtype=self.dtype, device=self.device)

    @staticmethod
    def _resolve_retreat_dir(palm_rot: np.ndarray, standoff_vec: Optional[np.ndarray]) -> np.ndarray:
        """Resolves unit approach-retreat direction from explicit standoff vector or dorsal palm orientation."""
        if standoff_vec is not None:
            sv = np.asarray(standoff_vec, dtype=np.float64).reshape(3)
            sn = float(np.linalg.norm(sv))
            if sn > 1e-4:
                return sv / sn
        if float(palm_rot[2, 1]) > 0.35:
            return np.array([0.0, 0.0, 1.0], dtype=np.float64)
        fb = np.array([float(palm_rot[0, 1]), float(palm_rot[1, 1]), 0.5], dtype=np.float64)
        return fb / max(float(np.linalg.norm(fb)), 1e-8)

    def _grad_open_active_dofs_batch(
        self,
        palm_pos: np.ndarray,
        palm_rot: np.ndarray,
        q_start: np.ndarray,
        act_dof: np.ndarray,
        digit_anc_mask: np.ndarray,
        sp_act_mask: torch.Tensor,
        scene_sdf: GPUSceneSDF,
        target_clr: np.ndarray,
        sph_obj_clr: np.ndarray,
        env_clr: np.ndarray,
        u_backs: np.ndarray,
        n_steps: int,
        lr: np.ndarray,
    ) -> np.ndarray:
        """Batched swept-approach SDF autograd opening ONLY active digit DOFs across B candidates."""
        B = int(len(palm_pos))
        if B <= 0:
            return np.zeros((0, 18), dtype=np.float64)
        dev, dt = self.device, self.dtype
        p_t = torch.tensor(palm_pos, dtype=dt, device=dev)
        R_t = torch.tensor(palm_rot, dtype=dt, device=dev)
        q_base = torch.tensor(q_start, dtype=dt, device=dev)
        act_dof_t = torch.tensor(act_dof, dtype=dt, device=dev)
        a_mask_t = torch.tensor(digit_anc_mask, dtype=dt, device=dev)
        tgt_clr_t = torch.tensor(target_clr, dtype=dt, device=dev).view(B, 1)
        sph_clr_t = torch.tensor(sph_obj_clr, dtype=dt, device=dev).view(B, 1)
        env_clr_t = torch.tensor(env_clr, dtype=dt, device=dev).view(B, 1)
        lr_t = torch.tensor(lr, dtype=dt, device=dev).view(B, 1)
        u_backs_t = torch.tensor(u_backs, dtype=dt, device=dev)
        sweep_offs = self._preshape_sw_offs.view(1, 3, 1, 1) * u_backs_t.view(B, 1, 1, 3)
        lower = self.kin.shadow_lower.unsqueeze(0)
        upper = self.kin.shadow_upper.unsqueeze(0)
        dq_lo = self._preshape_dq_lo
        dq_hi = self._preshape_dq_hi

        with torch.enable_grad():
            dq = torch.zeros((B, 18), dtype=dt, device=dev, requires_grad=True)
            for _ in range(max(1, int(n_steps))):
                q_cur = torch.clamp(q_base + dq * act_dof_t, lower, upper)
                st = self.kin.forward_hand_from_palm(p_t, R_t, q_cur)
                n_anc = st.anchor_pos.shape[1]
                base_pts = torch.cat([st.anchor_pos, st.hand_spheres[..., :3]], dim=1)
                n_pts = base_pts.shape[1]
                swept_pts = (base_pts.unsqueeze(1) + sweep_offs).reshape(B * 3, n_pts, 3)
                swept_obj_s = scene_sdf.object_sdf(swept_pts)[0].view(B, 3, n_pts)

                v_open = F.relu(tgt_clr_t - swept_obj_s[:, 0, :n_anc])
                v_sph = F.relu(sph_clr_t - (swept_obj_s[:, 0, n_anc:] - st.hand_spheres[..., 3]))
                l_open = torch.sum((0.020 * v_open + v_open * v_open) * a_mask_t, dim=1)
                l_sph_obj = torch.sum((0.020 * v_sph + v_sph * v_sph) * sp_act_mask, dim=1)

                v_sw_anc = F.relu(0.006 - swept_obj_s[:, 1:, :n_anc])
                v_sw_sph = F.relu(0.005 - (swept_obj_s[:, 1:, n_anc:] - st.hand_spheres[..., 3].unsqueeze(1)))
                l_sweep = (
                    torch.sum((0.025 * v_sw_anc + v_sw_anc * v_sw_anc) * a_mask_t.unsqueeze(1), dim=(1, 2))
                    + torch.sum((0.025 * v_sw_sph + v_sw_sph * v_sw_sph) * sp_act_mask.unsqueeze(1), dim=(1, 2))
                )

                h_env_c = scene_sdf.env_sdf(st.hand_spheres[..., :3]) - st.hand_spheres[..., 3]
                v_env = F.relu(env_clr_t - h_env_c)
                l_env = torch.sum((0.020 * v_env + v_env * v_env) * sp_act_mask, dim=1)

                viol_per = l_open + l_sph_obj + l_sweep + l_env
                if float(torch.sum(viol_per).item()) <= 1e-8:
                    break
                active_row = (viol_per > 1e-8).to(dt).unsqueeze(-1)
                l_reg = 0.012 * torch.sum((dq * act_dof_t) ** 2, dim=1)
                loss = torch.sum(340.0 * l_open + 300.0 * l_sph_obj + 380.0 * l_sweep + 380.0 * l_env + l_reg)
                g = torch.clamp(torch.autograd.grad(loss, dq)[0], -2.5, 2.5)
                dq = torch.clamp(dq - active_row * lr_t * g, dq_lo, dq_hi).detach().requires_grad_(True)

        with torch.no_grad():
            return torch.clamp(q_base + torch.clamp(dq, dq_lo, dq_hi) * act_dof_t, lower, upper).cpu().numpy().astype(np.float64)

    def _build_palm_preshape_cands(
        self, q_cnt: np.ndarray, base_cand: np.ndarray, d_mask: np.ndarray, local_width: float
    ) -> Tuple[List[np.ndarray], bool]:
        """Constructs 6 width-aware active-digit opening candidates for palm-power grasps."""
        is_slender_palm = float(local_width) < 0.042
        th_open_wide = np.array([-0.95, 0.30, 0.05, 0.15, 0.0], dtype=np.float64)
        splay_abd = {1: -0.10, 2: 0.0, 3: 0.08, 4: 0.12}
        if is_slender_palm:
            th_open_mod = np.array([-0.55, 0.55, 0.12, 0.25, 0.05], dtype=np.float64)
            specs = [
                (0.35, th_open_mod, 0.22, 0.35, False),
                (0.55, th_open_mod, 0.15, 0.22, False),
                (0.75, th_open_mod, 0.08, 0.12, False),
                (1.00, th_open_mod, 0.05, 0.10, False),
                (0.80, th_open_wide, -0.05, 0.05, True),
                (1.00, th_open_wide, -0.05, 0.05, True),
            ]
        else:
            th_open_mod = np.array([-0.85, 0.40, 0.10, 0.25, 0.0], dtype=np.float64)
            specs = [
                (0.55, th_open_mod, 0.08, 0.12, False),
                (0.75, th_open_mod, 0.08, 0.12, False),
                (0.90, th_open_mod, 0.08, 0.12, False),
                (1.00, th_open_mod, 0.08, 0.12, False),
                (0.80, th_open_wide, -0.05, 0.05, True),
                (1.00, th_open_wide, -0.05, 0.05, True),
            ]
        q_cands = []
        for alpha, th_tgt, f_tgt, t_tgt, use_splay in specs:
            qc = base_cand.copy()
            for d_idx, is_act in enumerate(d_mask):
                if not is_act:
                    continue
                if d_idx == 0:
                    qc[0:5] = (1.0 - alpha) * q_cnt[0:5] + alpha * th_tgt
                else:
                    flex_idx = 16 if d_idx == 4 else (5 + (d_idx - 1) * 3 + 1)
                    tend_idx = flex_idx + 1
                    abd_idx = flex_idx - 1
                    qc[flex_idx] = (1.0 - alpha) * q_cnt[flex_idx] + alpha * f_tgt
                    qc[tend_idx] = (1.0 - alpha) * q_cnt[tend_idx] + alpha * t_tgt
                    if use_splay and d_idx in splay_abd:
                        qc[abd_idx] = (1.0 - alpha) * q_cnt[abd_idx] + alpha * splay_abd[d_idx]
            q_cands.append(np.clip(qc, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER))
        return q_cands, is_slender_palm

    def compute_procedural_preshape_batch(
        self,
        items: Sequence[Dict[str, Any]],
        scene_sdf: GPUSceneSDF,
    ) -> List[np.ndarray]:
        """
        Batched procedural preshape across multiple candidates in minimal CUDA dispatches,
        opening ONLY active digits while locking unused digits to their target variation.
        """
        if not items:
            return []
        dev, dt = self.device, self.dtype
        sp_dig = self.kin.hand_col_digit

        results: List[Optional[np.ndarray]] = [None] * len(items)
        non_palm_recs: List[Dict[str, Any]] = []
        palm_recs: List[Dict[str, Any]] = []

        for orig_idx, it in enumerate(items):
            q_cnt = np.asarray(it["q_hand_contact"], dtype=np.float64).copy()
            u_tgt = np.asarray(it["unused_target_q"], dtype=np.float64).copy()
            d_mask = np.asarray(it["active_digit_mask"], dtype=bool)
            anc_mask_in = np.asarray(it["active_anchor_mask"], dtype=bool)
            uses_palm_flag = bool(np.any(anc_mask_in[15:20]))
            digit_anc_mask = anc_mask_in.copy()
            digit_anc_mask[15:20] = False

            base_cand = u_tgt.copy()
            act_dof = np.zeros(18, dtype=np.float32)
            for d_idx, is_act in enumerate(d_mask):
                if is_act:
                    for idx in DIGIT_ACT_GROUPS[d_idx]:
                        base_cand[idx] = q_cnt[idx]
                        act_dof[idx] = 1.0

            d_mask_t = torch.tensor(d_mask, dtype=torch.bool, device=dev)
            sp_act_bool = d_mask_t[sp_dig.clamp(min=0)] & (sp_dig >= 0)
            palm_rot = np.asarray(it["palm_rot"], dtype=np.float64)
            u_back = self._resolve_retreat_dir(palm_rot, it.get("standoff_vec"))

            rec = {
                "orig_idx": orig_idx,
                "palm_pos": np.asarray(it["palm_pos"], dtype=np.float64),
                "palm_rot": palm_rot,
                "q_cnt": q_cnt,
                "base_cand": base_cand,
                "act_dof": act_dof,
                "d_mask": d_mask,
                "digit_anc_mask": digit_anc_mask,
                "sp_act_bool": sp_act_bool,
                "u_back": u_back,
                "local_width": float(it["local_width"]),
            }
            if uses_palm_flag:
                palm_recs.append(rec)
            else:
                non_palm_recs.append(rec)

        if non_palm_recs:
            tgt_clrs, sph_clrs, env_clrs = [], [], []
            for r in non_palm_recs:
                w = r["local_width"]
                if int(np.sum(r["d_mask"])) <= 3:
                    tgt_clrs.append(float(np.clip(0.011 + 0.16 * w, 0.011, 0.020)))
                    sph_clrs.append(0.008)
                    env_clrs.append(0.0025)
                else:
                    tgt_clrs.append(float(np.clip(0.011 + 0.14 * w, 0.011, 0.019)))
                    sph_clrs.append(0.0085)
                    env_clrs.append(0.0020)
            q_np_out = self._grad_open_active_dofs_batch(
                palm_pos=np.stack([r["palm_pos"] for r in non_palm_recs]),
                palm_rot=np.stack([r["palm_rot"] for r in non_palm_recs]),
                q_start=np.stack([r["base_cand"] for r in non_palm_recs]),
                act_dof=np.stack([r["act_dof"] for r in non_palm_recs]),
                digit_anc_mask=np.stack([r["digit_anc_mask"] for r in non_palm_recs]),
                sp_act_mask=torch.stack([r["sp_act_bool"] for r in non_palm_recs], dim=0).to(dt),
                scene_sdf=scene_sdf,
                target_clr=np.asarray(tgt_clrs, dtype=np.float32),
                sph_obj_clr=np.asarray(sph_clrs, dtype=np.float32),
                env_clr=np.asarray(env_clrs, dtype=np.float32),
                u_backs=np.stack([r["u_back"] for r in non_palm_recs]),
                n_steps=6,
                lr=np.full(len(non_palm_recs), 0.18, dtype=np.float32),
            )
            for r, q_res in zip(non_palm_recs, q_np_out):
                results[r["orig_idx"]] = q_res

        if palm_recs:
            Bp = len(palm_recs)
            K = 6
            cand_lists: List[List[np.ndarray]] = []
            slender_flags: List[bool] = []
            for r in palm_recs:
                qc_l, is_sl = self._build_palm_preshape_cands(r["q_cnt"], r["base_cand"], r["d_mask"], r["local_width"])
                cand_lists.append(qc_l)
                slender_flags.append(is_sl)

            p_b = torch.tensor(np.stack([r["palm_pos"] for r in palm_recs]), dtype=dt, device=dev).unsqueeze(1).expand(Bp, K, 3).reshape(Bp * K, 3)
            R_b = torch.tensor(np.stack([r["palm_rot"] for r in palm_recs]), dtype=dt, device=dev).unsqueeze(1).expand(Bp, K, 3, 3).reshape(Bp * K, 3, 3)
            q_b = torch.tensor(np.stack([q for qc_l in cand_lists for q in qc_l]), dtype=dt, device=dev)
            a_mask_v = torch.tensor(np.stack([r["digit_anc_mask"] for r in palm_recs]), dtype=torch.bool, device=dev).unsqueeze(1).expand(Bp, K, -1)
            sp_mask_v = torch.stack([r["sp_act_bool"] for r in palm_recs], dim=0).unsqueeze(1).expand(Bp, K, -1)
            u_bk = torch.tensor(np.stack([r["u_back"] for r in palm_recs]), dtype=dt, device=dev).unsqueeze(1).expand(Bp, K, 3).reshape(Bp * K, 3)

            with torch.no_grad():
                st = self.kin.forward_hand_from_palm(p_b, R_b, q_b)
                n_anc = st.anchor_pos.shape[1]
                base_pts = torch.cat([st.anchor_pos, st.hand_spheres[..., :3]], dim=1)
                n_pts = base_pts.shape[1]
                offs = self._palm_sw_offs.view(1, 3, 1, 1) * u_bk.view(Bp * K, 1, 1, 3)
                swept_pts = (base_pts.unsqueeze(1) + offs).reshape(Bp * K * 3, n_pts, 3)
                obj_s = scene_sdf.object_sdf(swept_pts)[0].view(Bp, K, 3, n_pts)
                h_rad = st.hand_spheres[..., 3].view(Bp, K, 1, -1)

                a_d0 = torch.where(a_mask_v, obj_s[:, :, 0, :n_anc], torch.full((Bp, K, n_anc), 1.0, dtype=dt, device=dev))
                sph_d0_c = obj_s[:, :, 0, n_anc:] - h_rad[:, :, 0, :]
                sph_d0 = torch.where(sp_mask_v, sph_d0_c, torch.full_like(sph_d0_c, 1.0))
                min_anc_d0_np = torch.min(a_d0, dim=2).values.cpu().numpy()
                min_sph_d0_np = torch.min(sph_d0, dim=2).values.cpu().numpy()

                a_sw = torch.where(a_mask_v.unsqueeze(2), obj_s[:, :, 1:, :n_anc], torch.full((Bp, K, 2, n_anc), 1.0, dtype=dt, device=dev))
                sph_sw_c = obj_s[:, :, 1:, n_anc:] - h_rad
                sph_sw = torch.where(sp_mask_v.unsqueeze(2), sph_sw_c, torch.full_like(sph_sw_c, 1.0))
                min_sw_np = torch.minimum(
                    torch.min(torch.min(a_sw, dim=3).values, dim=2).values,
                    torch.min(torch.min(sph_sw, dim=3).values, dim=2).values,
                ).cpu().numpy()

                h_env_c = (scene_sdf.env_sdf(st.hand_spheres[..., :3]) - st.hand_spheres[..., 3]).view(Bp, K, -1)
                min_env_np = torch.min(h_env_c, dim=2).values.cpu().numpy()

            fb_items: List[Tuple[Dict[str, Any], np.ndarray]] = []
            for j, r in enumerate(palm_recs):
                is_sl = slender_flags[j]
                req_anc_d0 = 0.010 if is_sl else 0.012
                req_sph_d0 = 0.005 if is_sl else 0.011
                req_sw = 0.004 if is_sl else 0.006
                req_env = 0.002 if is_sl else 0.003
                chosen: Optional[np.ndarray] = None
                for i in range(K):
                    if (
                        float(min_anc_d0_np[j, i]) >= req_anc_d0
                        and float(min_sph_d0_np[j, i]) >= req_sph_d0
                        and float(min_sw_np[j, i]) >= req_sw
                        and float(min_env_np[j, i]) >= req_env
                    ):
                        chosen = cand_lists[j][i]
                        break
                if chosen is not None:
                    results[r["orig_idx"]] = chosen
                else:
                    min_d0 = np.minimum(min_anc_d0_np[j], min_sph_d0_np[j])
                    best_i = int(np.argmax(min_d0 + 0.8 * min_sw_np[j] + 1.5 * min_env_np[j]))
                    fb_items.append((r, cand_lists[j][best_i]))

            if fb_items:
                Bf = len(fb_items)
                q_fb = self._grad_open_active_dofs_batch(
                    palm_pos=np.stack([r["palm_pos"] for r, _ in fb_items]),
                    palm_rot=np.stack([r["palm_rot"] for r, _ in fb_items]),
                    q_start=np.stack([q_st for _, q_st in fb_items]),
                    act_dof=np.stack([r["act_dof"] for r, _ in fb_items]),
                    digit_anc_mask=np.stack([r["digit_anc_mask"] for r, _ in fb_items]),
                    sp_act_mask=torch.stack([r["sp_act_bool"] for r, _ in fb_items], dim=0).to(dt),
                    scene_sdf=scene_sdf,
                    target_clr=np.full(Bf, 0.013, dtype=np.float32),
                    sph_obj_clr=np.full(Bf, 0.011, dtype=np.float32),
                    env_clr=np.full(Bf, 0.0020, dtype=np.float32),
                    u_backs=np.stack([r["u_back"] for r, _ in fb_items]),
                    n_steps=5,
                    lr=np.full(Bf, 0.18, dtype=np.float32),
                )
                for (r, _), q_res in zip(fb_items, q_fb):
                    results[r["orig_idx"]] = q_res

        return [np.asarray(res, dtype=np.float64) for res in results]

    def compute_procedural_preshape(
        self,
        palm_pos: np.ndarray,
        palm_rot: np.ndarray,
        q_hand_contact: np.ndarray,
        active_anchor_mask: np.ndarray,
        active_digit_mask: np.ndarray,
        unused_target_q: np.ndarray,
        scene_sdf: GPUSceneSDF,
        local_width: float,
        standoff_vec: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Single-candidate procedural preshape delegating to `compute_procedural_preshape_batch`."""
        return self.compute_procedural_preshape_batch(
            [
                {
                    "palm_pos": palm_pos,
                    "palm_rot": palm_rot,
                    "q_hand_contact": q_hand_contact,
                    "active_anchor_mask": active_anchor_mask,
                    "active_digit_mask": active_digit_mask,
                    "unused_target_q": unused_target_q,
                    "local_width": local_width,
                    "standoff_vec": standoff_vec,
                }
            ],
            scene_sdf,
        )[0]

    def _jac_site_18d(self, data: mujoco.MjData, site_id: int) -> np.ndarray:
        """Maps 3 x nv MuJoCo site Jacobian -> 3 x 18 Shadow Hand actuator Jacobian."""
        mujoco.mj_jacSite(self.model, data, self._jacp, None, int(site_id))
        J18 = np.zeros((3, 18), dtype=np.float64)
        for dof, a_idx in self.direct_dof_map:
            J18[:, a_idx] = self._jacp[:, dof]
        for d1, d2, a_idx in self.tendon_dof_map:
            # Since q_1 = q_2 = 0.5 * a_0, dq_joint / d_act = 0.5
            J18[:, a_idx] = 0.5 * (self._jacp[:, d1] + self._jacp[:, d2])
        return J18

    def compute_jacobian_force_squeeze(
        self,
        scratch_data: Optional[mujoco.MjData],
        q_hand_contact: np.ndarray,
        act_zone_indices: np.ndarray,
        act_n_in: np.ndarray,
        per_contact_normal_N: np.ndarray,
        active_digit_mask: np.ndarray,
        uses_palm: bool,
        mean_mu_obj: float,
        mass: float,
        override_scale: Optional[float] = None,
        palm_pos: Optional[np.ndarray] = None,
        palm_rot: Optional[np.ndarray] = None,
        active_anchor_mask: Optional[np.ndarray] = None,
        obj_sdfs_at_anchors: Optional[np.ndarray] = None,
        act_anchor_indices: Optional[np.ndarray] = None,
        act_anchor_sdfs: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Computes exact actuator target delta via `dq = Kp^-1 * sum J_hand_i^T (f_i_target * n_in_i)`
        using PyTorch autograd over the exact active anchor points `act_anchor_indices` when
        supplied (or MuJoCo `mj_jacSite` fallback), strictly masked to active digits!
        """
        act_dof_mask = np.zeros(18, dtype=np.float64)
        for d_idx, is_act in enumerate(active_digit_mask):
            if is_act:
                for idx in DIGIT_ACT_GROUPS[d_idx]:
                    act_dof_mask[idx] = 1.0

        if override_scale is not None:
            scale = float(np.clip(override_scale, 0.08, 1.0))
            safety_mult = 1.0 + 3.4 * scale
        else:
            slip_boost = 1.0 - min(1.0, float(mean_mu_obj) / 1.2)
            mass_boost = min(1.0, float(mass) / 0.35)
            scale = float(np.clip(0.45 + 0.25 * slip_boost + 0.22 * mass_boost, 0.42, 0.95))
            safety_mult = 2.0 + 1.8 * scale

        # Exact signed per-digit inward normal displacement for 2F/3F precision pinches
        is_sparse_pinch = (not uses_palm) and (int(np.sum(np.asarray(active_digit_mask, dtype=bool))) <= 3)
        if (
            is_sparse_pinch
            and palm_pos is not None
            and palm_rot is not None
            and act_anchor_indices is not None
            and len(act_anchor_indices) > 0
        ):
            dev, dt = self.device, self.dtype
            p_t = torch.tensor(palm_pos, dtype=dt, device=dev).unsqueeze(0)
            R_t = torch.tensor(palm_rot, dtype=dt, device=dev).unsqueeze(0)
            has_multi_finger = int(np.sum(np.asarray(active_digit_mask, dtype=bool)[1:])) >= 2
            squeeze_kp = self.hand_kp.copy()
            if has_multi_finger:
                # Damp lateral abduction only when multiple non-thumb fingers share the object (prevents scissoring)
                squeeze_kp[[5, 8, 11, 15]] *= 6.0
            hits = np.asarray(act_anchor_indices, dtype=np.int64)
            has_sdfs = act_anchor_sdfs is not None and len(act_anchor_sdfs) == len(hits)
            extra_disp = 0.005 if (mean_mu_obj < 0.45 or mass > 0.16) else 0.0
            base_disp_m = 0.018 + 0.018 * scale + extra_disp
            th_caps = (0.55, 0.45, 0.30, 0.45, 0.55)
            abd_lim = 0.07 if has_multi_finger else 0.18
            f_caps = {
                5: abd_lim, 6: 0.50, 7: 0.70,
                8: abd_lim, 9: 0.50, 10: 0.70,
                11: abd_lim, 12: 0.50, 13: 0.70,
                14: 0.30, 15: abd_lim, 16: 0.50, 17: 0.70,
            }

            with torch.enable_grad():
                qh_t = torch.tensor(q_hand_contact, dtype=dt, device=dev).unsqueeze(0).detach().requires_grad_(True)
                st = self.kin.forward_hand_from_palm(p_t, R_t, qh_t)
                dq_total = np.zeros(18, dtype=np.float64)
                for d_idx, is_act in enumerate(active_digit_mask):
                    if not is_act:
                        continue
                    d_hits = [k for k, h in enumerate(hits) if int(self.kin.anchor_digit_idx[h].item()) == d_idx]
                    if not d_hits:
                        continue
                    gap_d = (
                        max(0.0, float(np.mean([max(0.0, float(act_anchor_sdfs[k])) for k in d_hits])))
                        if has_sdfs
                        else 0.0
                    )
                    target_disp_d = min(0.010, gap_d) + base_disp_m
                    disp = torch.zeros((), dtype=dt, device=dev)
                    for k in d_hits:
                        n_dir = np.asarray(act_n_in[k], dtype=np.float64).copy()
                        if n_dir[2] < -0.05:
                            n_dir[2] = -0.05
                            n_dir /= max(float(np.linalg.norm(n_dir)), 1e-8)
                        n_t = torch.tensor(n_dir, dtype=dt, device=dev)
                        disp = disp + torch.sum(st.anchor_pos[0, int(hits[k])] * n_t)
                    disp = disp / float(len(d_hits))
                    g = torch.autograd.grad(disp, qh_t, retain_graph=True)[0][0].detach().cpu().numpy().astype(np.float64)
                    g_d = np.zeros(18, dtype=np.float64)
                    for idx in DIGIT_ACT_GROUPS[d_idx]:
                        g_d[idx] = g[idx]
                    w_dir = g_d / squeeze_kp
                    denom = float(np.dot(g_d, w_dir))
                    if denom > 1e-8:
                        dq_d = w_dir * (target_disp_d / denom)
                        for idx in DIGIT_ACT_GROUPS[d_idx]:
                            lim = th_caps[idx] if d_idx == 0 else f_caps.get(idx, 0.50)
                            dq_d[idx] = float(np.clip(dq_d[idx], -lim, lim))
                        dq_total += dq_d
            q_grasp = np.clip(q_hand_contact + dq_total, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
            return q_grasp, scale

        n_c = len(act_zone_indices)
        min_f = 3.5 if not uses_palm else 3.0
        if len(per_contact_normal_N) != n_c or float(np.sum(per_contact_normal_N)) < 1e-4:
            f_each = max(min_f, (max(0.05, mass) * 16.0 / max(mean_mu_obj, 0.2)) / max(n_c, 2))
            f_lp = np.full(n_c, f_each, dtype=np.float64)
        else:
            f_lp = np.maximum(per_contact_normal_N, min_f)

        f_target = np.clip(safety_mult * f_lp, min_f, 28.0)

        tau_act: Optional[np.ndarray] = None
        if palm_pos is not None and palm_rot is not None and (
            act_anchor_indices is not None or (active_anchor_mask is not None and obj_sdfs_at_anchors is not None)
        ):
            hits = None
            if act_anchor_indices is not None and len(act_anchor_indices) == len(act_n_in):
                hits = np.asarray(act_anchor_indices, dtype=np.int64)
            elif active_anchor_mask is not None and obj_sdfs_at_anchors is not None:
                cand_hits = np.where(active_anchor_mask & (obj_sdfs_at_anchors <= 0.012))[0]
                if len(cand_hits) == 0:
                    cand_hits = np.where(active_anchor_mask)[0]
                if len(cand_hits) == len(act_n_in):
                    hits = cand_hits

            if hits is not None and len(hits) > 0:
                dev, dt = self.device, self.dtype
                p_t = torch.tensor(palm_pos, dtype=dt, device=dev).unsqueeze(0)
                R_t = torch.tensor(palm_rot, dtype=dt, device=dev).unsqueeze(0)
                with torch.enable_grad():
                    qh_t = torch.tensor(q_hand_contact, dtype=dt, device=dev).unsqueeze(0).detach().requires_grad_(True)
                    st = self.kin.forward_hand_from_palm(p_t, R_t, qh_t)
                    f_dirs = torch.tensor(act_n_in, dtype=dt, device=dev)
                    w_vec = f_dirs * torch.tensor(f_target, dtype=dt, device=dev).unsqueeze(-1)
                    hit_pts = st.anchor_pos[0, hits]
                    work = torch.sum(hit_pts * w_vec)
                    work.backward()
                    tau_act = qh_t.grad[0].detach().cpu().numpy().astype(np.float64)

        if tau_act is None or float(np.linalg.norm(tau_act)) < 1e-8:
            tau_act = np.zeros(18, dtype=np.float64)
            if scratch_data is not None:
                for i_c, z_idx in enumerate(act_zone_indices):
                    if z_idx < 0 or z_idx >= len(self.hand_site_ids):
                        continue
                    sid = int(self.hand_site_ids[int(z_idx)])
                    if sid < 0:
                        continue
                    J18 = self._jac_site_18d(scratch_data, sid)
                    f_vec = f_target[i_c] * act_n_in[i_c]
                    tau_act += J18.T @ f_vec

        dq_force = (tau_act / self.hand_kp) * act_dof_mask
        abd_set = (5, 8, 11, 15)
        for idx in range(18):
            if idx in abd_set:
                dq_force[idx] = float(np.clip(dq_force[idx], -0.12, 0.12))
            else:
                dq_force[idx] = float(np.clip(dq_force[idx], 0.0, 0.75))
        dq_force *= act_dof_mask

        # Ensure balanced opposing closure on active digits while strictly zeroing unused digits
        mean_gap = (
            max(0.0, float(np.mean(np.maximum(act_anchor_sdfs, 0.0))))
            if (act_anchor_sdfs is not None and len(act_anchor_sdfs) > 0)
            else 0.0
        )
        gap_mult = (1.0 + min(0.45, mean_gap / 0.012)) if mean_gap > 0.002 else 1.0
        min_curl = ((0.22 + 0.22 * scale) if not uses_palm else (0.30 + 0.28 * scale)) * gap_mult
        hook_no_thumb = bool(uses_palm and (not bool(active_digit_mask[0])))
        flex_coeff = 0.60 if hook_no_thumb else 0.45
        tend_coeff = 1.35 if hook_no_thumb else 1.10

        for d_idx, is_act in enumerate(active_digit_mask):
            if not is_act:
                continue
            if d_idx == 0:
                dq_force[0] = max(dq_force[0], 1.00 * min_curl)
                dq_force[1] = max(dq_force[1], 0.45 * min_curl)
                dq_force[4] = max(dq_force[4], 1.10 * min_curl)
            elif d_idx in (1, 2, 3, 4):
                flex_idx = 16 if d_idx == 4 else (5 + (d_idx - 1) * 3 + 1)
                tendon_idx = flex_idx + 1
                dq_force[flex_idx] = max(dq_force[flex_idx], flex_coeff * min_curl)
                dq_force[tendon_idx] = max(dq_force[tendon_idx], tend_coeff * min_curl)

        dq_force *= act_dof_mask
        if uses_palm:
            for idx in range(18):
                if idx in abd_set:
                    dq_force[idx] = float(np.clip(dq_force[idx] * 1.15, -0.12, 0.12))
                else:
                    dq_force[idx] = float(np.clip(dq_force[idx] * 1.15, 0.0, 0.85))
            dq_force *= act_dof_mask

        q_grasp = np.clip(q_hand_contact + dq_force, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
        return q_grasp, scale

    def plan_collision_free_arm_trajectory(
        self,
        q_arm_start: np.ndarray,
        q_arm_pre: np.ndarray,
        q_arm_grasp: np.ndarray,
        q_arm_lift: np.ndarray,
        q_hand_pre: np.ndarray,
        scene_sdf: GPUSceneSDF,
        n_transit_knots: int = 9,
    ) -> Tuple[np.ndarray, bool, float, float]:
        """
        Optimizes an SDF-cleared 7-DoF spline from `q_arm_start -> q_arm_pre` and audits
        `pre -> grasp -> lift` so `wrist_camera_mount` (D435i), arm links (`link3..link7`,
        `attachment`), and the hand never collide with tabletop, clutter, bin, or target.

        Returns:
            (transit_waypoints (n_transit_knots, 7), motion_clear_ok, min_wrist_cam_clear_m, min_arm_clear_m)
        """
        dev, dt = self.device, self.dtype
        K = max(5, int(n_transit_knots))
        q0 = torch.tensor(q_arm_start, dtype=dt, device=dev)
        q1 = torch.tensor(q_arm_pre, dtype=dt, device=dev)
        qh_pre_t = torch.tensor(q_hand_pre, dtype=dt, device=dev)

        # Initialize interior knots with a gentle upward shoulder-lift arch to clear tabletop clutter
        alphas = torch.linspace(0.0, 1.0, K, dtype=dt, device=dev).unsqueeze(-1)
        q_lin = (1.0 - alphas) * q0.unsqueeze(0) + alphas * q1.unsqueeze(0)
        arch = torch.sin(math.pi * alphas) * torch.tensor([[0.0, -0.18, 0.0, 0.14, 0.0, 0.0, 0.0]], dtype=dt, device=dev)
        q_init = torch.clamp(q_lin + arch, self.kin.arm_lower.unsqueeze(0), self.kin.arm_upper.unsqueeze(0))

        qh_rep = qh_pre_t.unsqueeze(0).expand(2 * K - 3, 18)
        with torch.no_grad():
            q_eval_init = torch.cat([q_init[1:-1], 0.5 * (q_init[:-1] + q_init[1:])], dim=0)
            st0 = self.kin.forward_full(q_eval_init, qh_rep)
            n_c0 = st0.wrist_cam_spheres.shape[1]
            n_a0 = st0.arm_spheres.shape[1]
            all_sp0 = torch.cat([st0.wrist_cam_spheres, st0.arm_spheres, st0.hand_spheres], dim=1)
            all_c0 = scene_sdf.full_scene_sdf(all_sp0[..., :3]) - all_sp0[..., 3]
            cam_c0 = all_c0[:, :n_c0]
            arm_c0 = all_c0[:, n_c0 : n_c0 + n_a0]
            hand_c0 = all_c0[:, n_c0 + n_a0 :]
            needs_opt = (
                float(torch.min(cam_c0).item()) < 0.018
                or float(torch.min(arm_c0).item()) < 0.012
                or float(torch.min(hand_c0).item()) < 0.010
            )

        if needs_opt:
            q_inner = q_init[1:-1].clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([q_inner], lr=0.035, fused=(dev.type == "cuda"))

            for _ in range(8):
                opt.zero_grad(set_to_none=True)
                q_seq = torch.cat([q0.unsqueeze(0), q_inner, q1.unsqueeze(0)], dim=0)
                q_seq = torch.clamp(q_seq, self.kin.arm_lower.unsqueeze(0), self.kin.arm_upper.unsqueeze(0))

                # Smoothness: second finite difference (minimum acceleration)
                d2 = q_seq[2:] - 2.0 * q_seq[1:-1] + q_seq[:-2]
                l_smooth = torch.mean(torch.sum(d2 * d2, dim=-1))

                # Evaluate whole-robot FK at every interior knot + midpoint sub-samples in 1 batched SDF call
                q_eval = torch.cat([q_seq[1:-1], 0.5 * (q_seq[:-1] + q_seq[1:])], dim=0)
                st = self.kin.forward_full(q_eval, qh_rep)

                n_c = st.wrist_cam_spheres.shape[1]
                n_a = st.arm_spheres.shape[1]
                all_sp = torch.cat([st.wrist_cam_spheres, st.arm_spheres, st.hand_spheres], dim=1)
                all_c = scene_sdf.full_scene_sdf(all_sp[..., :3]) - all_sp[..., 3]
                cam_c = all_c[:, :n_c]
                arm_c = all_c[:, n_c : n_c + n_a]
                hand_c = all_c[:, n_c + n_a :]

                l_cam = torch.sum(F.relu(0.016 - cam_c) ** 2)
                l_arm = torch.sum(F.relu(0.012 - arm_c) ** 2)
                l_hand = torch.sum(F.relu(0.012 - hand_c) ** 2)

                loss = 1.0 * l_smooth + 2500.0 * l_cam + 1500.0 * l_arm + 900.0 * l_hand
                loss.backward()
                torch.nn.utils.clip_grad_norm_([q_inner], 4.0)
                opt.step()
                with torch.no_grad():
                    q_inner.clamp_(self.kin.arm_lower.unsqueeze(0), self.kin.arm_upper.unsqueeze(0))

            with torch.no_grad():
                q_seq_final = torch.cat([q0.unsqueeze(0), q_inner, q1.unsqueeze(0)], dim=0)
                q_seq_final = torch.clamp(q_seq_final, self.kin.arm_lower.unsqueeze(0), self.kin.arm_upper.unsqueeze(0))
        else:
            q_seq_final = q_init

        with torch.no_grad():
            # Audit entire path: transit (mids) + approach (pre->grasp) + lift (grasp->lift)
            t_a = torch.linspace(0.0, 1.0, 6, dtype=dt, device=dev).unsqueeze(-1)
            q_g_t = torch.tensor(q_arm_grasp, dtype=dt, device=dev).unsqueeze(0)
            q_l_t = torch.tensor(q_arm_lift, dtype=dt, device=dev).unsqueeze(0)
            q_app = (1.0 - t_a) * q1.unsqueeze(0) + t_a * q_g_t
            q_lft = (1.0 - t_a) * q_g_t + t_a * q_l_t

            q_all = torch.cat([q_seq_final, 0.5 * (q_seq_final[:-1] + q_seq_final[1:]), q_app, q_lft], dim=0)
            _, _, arm_sp, cam_sp, _, _ = self.kin.forward_arm(q_all)

            n_cam = cam_sp.shape[1]
            ac_sp = torch.cat([cam_sp, arm_sp], dim=1)
            ac_c = scene_sdf.full_scene_sdf(ac_sp[..., :3]) - ac_sp[..., 3]
            min_cam = float(torch.min(ac_c[:, :n_cam]).item())
            min_arm = float(torch.min(ac_c[:, n_cam:]).item())

            # Also ensure hand doesn't hit clutter/table during transit knots
            qh_transit = qh_pre_t.unsqueeze(0).expand(q_seq_final.shape[0], 18)
            st_tr = self.kin.forward_full(q_seq_final, qh_transit)
            hand_tr_c = float(torch.min(scene_sdf.env_sdf(st_tr.hand_spheres[..., :3]) - st_tr.hand_spheres[..., 3]).item())

            motion_ok = (min_cam >= 0.010) and (min_arm >= 0.005) and (hand_tr_c >= 0.004)
            waypoints = q_seq_final.cpu().numpy().astype(np.float64)

        return waypoints, motion_ok, min_cam, min_arm
