"""
Grabability Energy, Opposing-Side Closure Metrics, Virtual Lift/Shake Physics,
and Optional 1-Click Real MuJoCo Verification.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
from scipy.optimize import linprog
import torch

from grabability.vector_fields import (
    FINGER_PRESETS,
    TABLE_Z,
    GrabableObject,
    ShadowSkeletonHand,
    SkeletonState,
    eval_object_vector_field,
)
from tactile.gpu_batched_ik import GPUBatchedArmIK
from tactile.gpu_robot_kinematics import ANCHOR_DIGIT_IDX_NP, DIGIT_NAMES
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER
from teleop.retargeting import apply_hand_18d_to_qpos
from training.procedural_grasp_planner import ProceduralGraspPlanner


@dataclass
class GrababilityWeights:
    w_cancel: float = 3.2
    w_oppose_force: float = 5.5
    w_oppose_torque: float = 1.6
    w_digit_engage: float = 5.0
    w_dist_pull: float = 16.0
    w_spiral_loop: float = 2.8
    w_middle_com: float = 1.4
    w_penetration: float = 1800.0
    w_table: float = 1800.0
    w_self_col: float = 1200.0
    w_joint_reg: float = 0.06
    w_wrist_cam: float = 0.0


@dataclass
class GrababilityMetrics:
    grab_score_pct: float
    is_grabbed: bool
    field_canceled_pct: float
    opposition_angle_deg: float
    wrap_angle_deg: float
    is_closed_loop: bool
    wrap_axis: np.ndarray              # (3,) unit axis around which hand wraps
    force_balance_ratio: float
    torque_balance_ratio: float
    total_squeeze: float
    active_digits: List[str]
    max_penetration_mm: float
    min_table_clear_mm: float
    net_force_vec: np.ndarray          # (3,)
    net_torque_vec: np.ndarray         # (3,)
    per_pad_cancel: np.ndarray         # (25,) [0, 1]
    per_pad_engage: np.ndarray         # (25,) [0, 1]
    per_pad_pen_mm: np.ndarray         # (25,) >= 0
    per_obj_pt_cancel: np.ndarray      # (M,) [0, 1] for object field visualization
    virtual_lift_pass: bool
    virtual_lift_margin: float
    virtual_lift_reason: str


def compute_grabability_energy(
    skel_state: SkeletonState,
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    field_type: str = "table_pinch",
    decay_lambda: float = 0.025,
    preset_name: str = "all_5_precision",
    weights: Optional[GrababilityWeights] = None,
    q_rest: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Differentiable Grabability energy over a batch `B` of hand poses:
      - Head-on vector field cancellation: ||u_i + V_obj(h_i)||^2
      - Opposing inward force & twist balance: ||sum f_i||^2 / S^2 + ||sum r_i x f_i||^2 / (r S)^2
      - Minimum two-side engagement (thumb + at least one opposing digit)
      - Hard physical wall barriers (object penetration, tabletop, self-collision)
    """
    w = weights or GrababilityWeights()
    pad_w = skel_hand.get_pad_weights(preset_name).view(1, 25)
    pad_w_sum = pad_w.sum().clamp(min=1e-4)

    sph_pos = skel_state.hand_spheres[..., :3]
    sph_rad = skel_state.hand_spheres[..., 3]
    use_wcam = bool(
        float(w.w_wrist_cam) > 0.0
        and skel_state.wrist_cam_spheres is not None
        and skel_state.arm_spheres is not None
    )
    n_pad = int(skel_state.anchor_pos.shape[1])
    n_sph = int(sph_pos.shape[1])
    if use_wcam:
        cl_pts = torch.cat([skel_state.wrist_cam_spheres[..., :3], skel_state.arm_spheres[..., :3]], dim=1)
        all_pts = torch.cat([skel_state.anchor_pos, sph_pos, cl_pts], dim=1)
    else:
        cl_pts = None
        all_pts = torch.cat([skel_state.anchor_pos, sph_pos], dim=1)

    all_sdf, all_nrm, _ = obj.scene_sdf.object_sdf(all_pts)
    sdf_pad_in = all_sdf[:, :n_pad]
    nrm_pad_in = all_nrm[:, :n_pad]
    sdf_sph = all_sdf[:, n_pad : n_pad + n_sph]

    vec_obj, sdf_pad, nrm_pad = eval_object_vector_field(
        skel_state.anchor_pos,
        obj,
        field_type=field_type,
        decay_lambda=decay_lambda,
        precomputed_sdf=(sdf_pad_in, nrm_pad_in),
    )

    # 1. Head-on cancellation of object outward vector field
    mismatch_sq = torch.sum((skel_state.anchor_nrm + vec_obj).pow(2), dim=-1)  # (B, 25)
    e_cancel = torch.sum(pad_w * mismatch_sq, dim=-1) / pad_w_sum

    # Smooth linear + quadratic distance pull so fingers glide cleanly inward onto surface
    d_pos = torch.clamp(sdf_pad, min=0.0)
    e_dist_pull = torch.sum(pad_w * (0.22 * d_pos + 6.0 * d_pos.pow(2)), dim=-1) / pad_w_sum

    # 2. Smooth differentiable contact engagement & opposing force/torque balance
    prox_opt = torch.exp(-d_pos.pow(2) / (2.0 * (0.018 ** 2)))
    align_opt = torch.relu(-torch.sum(skel_state.anchor_nrm * nrm_pad, dim=-1))
    c_opt = pad_w * prox_opt * align_opt  # (B, 25)
    f_pad = c_opt.unsqueeze(-1) * skel_state.anchor_nrm  # (B, 25, 3)

    S = torch.sum(c_opt, dim=-1)  # (B,)
    F_net = torch.sum(f_pad, dim=1)  # (B, 3)
    e_oppose_force = torch.sum(F_net * F_net, dim=-1) / (S * S + 0.06)

    r_lever = skel_state.anchor_pos - obj.com_world.view(1, 1, 3)
    tau_net = torch.sum(torch.cross(r_lever, f_pad, dim=-1), dim=1)
    e_oppose_torque = torch.sum(tau_net * tau_net, dim=-1) / ((obj.char_radius * S).pow(2) + 1e-4)

    # Encourage both thumb side (digit == 0) AND opposing side (digit != 0) to make solid contact
    d_idx = skel_hand._anchor_digit_t
    th_mask = (d_idx == 0) & (pad_w.squeeze(0) > 0.05)
    opp_mask = (d_idx != 0) & (pad_w.squeeze(0) > 0.05)
    c_th = torch.max(c_opt[:, th_mask], dim=-1).values if bool(th_mask.any()) else torch.zeros_like(S)
    c_opp = torch.max(c_opt[:, opp_mask], dim=-1).values if bool(opp_mask.any()) else torch.zeros_like(S)
    e_digit_engage = torch.relu(0.80 - c_th).pow(2) + torch.relu(0.80 - c_opp).pow(2)

    # 3. Solid Wall Barriers (linear + quadratic meter-scale barriers so millimeter violations push out strongly!)
    pen_sph = torch.relu(sph_rad - sdf_sph - 0.0005)
    pen_pad = torch.relu(-0.0012 - sdf_pad)
    e_penetration = torch.sum(0.04 * pen_sph + pen_sph.pow(2), dim=-1) + 0.35 * torch.sum(pad_w * pen_pad.pow(2), dim=-1)

    table_pen = torch.relu((TABLE_Z + 0.001 + sph_rad) - sph_pos[..., 2])
    wrist_pt_z = skel_state.palm_pos[:, 2] - 0.105 * skel_state.palm_rot[:, 2, 2]
    wrist_table_pen = torch.relu((TABLE_Z + 0.042) - wrist_pt_z)
    e_table = torch.sum(0.05 * table_pen + table_pen.pow(2), dim=-1) + (
        0.06 * wrist_table_pen + 1.5 * wrist_table_pen.pow(2)
    )
    if use_wcam and cl_pts is not None:
        cl_obj_sdf = all_sdf[:, n_pad + n_sph :]
        cl_env_sdf = obj.scene_sdf.env_sdf(cl_pts)
        n_cam = skel_state.wrist_cam_spheres.shape[1]
        cam_clear = torch.minimum(cl_obj_sdf[:, :n_cam], cl_env_sdf[:, :n_cam]) - skel_state.wrist_cam_spheres[..., 3]
        l7_clear = torch.minimum(cl_obj_sdf[:, n_cam:], cl_env_sdf[:, n_cam:]) - skel_state.arm_spheres[..., 3]
        cam_v = torch.relu(0.020 - cam_clear)
        l7_v = torch.relu(0.012 - l7_clear)
        e_wrist_cam = (
            torch.sum(0.04 * cam_v + 1.8 * cam_v.pow(2), dim=-1)
            + torch.sum(0.03 * l7_v + 1.2 * l7_v.pow(2), dim=-1)
        )
    else:
        e_wrist_cam = torch.zeros_like(S)

    pair_a = skel_hand.kin.hand_self_pair_a
    pair_b = skel_hand.kin.hand_self_pair_b
    pair_m = skel_hand.kin.hand_self_margin
    if len(pair_a) > 0:
        pa = sph_pos[:, pair_a]
        pb = sph_pos[:, pair_b]
        ra = sph_rad[:, pair_a]
        rb = sph_rad[:, pair_b]
        d_ab = torch.sqrt(torch.sum((pa - pb).pow(2), dim=-1) + 1e-10)
        sc_pen = torch.relu(pair_m.unsqueeze(0) + ra + rb - d_ab)
        e_self_col = torch.sum(sc_pen.pow(2), dim=-1)
    else:
        e_self_col = torch.zeros_like(S)

    # Anti-downward-crushing cue + vertical/side-hold-friendly wrist orientation cue
    e_anti_down = torch.sum(c_opt * torch.relu(-0.22 - skel_state.anchor_nrm[..., 2]).pow(2), dim=-1) / (S + 0.05)
    e_wrist_dorsal = torch.relu(-0.35 - skel_state.palm_rot[:, 2, 1]).pow(2)

    preset = FINGER_PRESETS[preset_name]
    ext_np = np.sort(obj.aabb_max - obj.aabb_min)
    is_elongated = float(ext_np[2]) / max(float(ext_np[0]), 1e-4) >= 1.35
    is_tall_standing = (float(obj.aabb_max[2] - TABLE_Z) >= 0.095) and (abs(float(obj.principal_axis[2])) >= 0.50)

    wax_base = (
        obj.principal_axis_t
        if obj.principal_axis_t is not None
        else torch.tensor(obj.principal_axis, dtype=nrm_pad.dtype, device=nrm_pad.device)
    ).to(dtype=nrm_pad.dtype, device=nrm_pad.device).view(1, 1, 3)

    # Closed-loop spiral encirclement: fingertips curl around the object's cross-section toward thumb tip & palm-thumb base
    finger_tip_indices = [20 + d for d in preset.active_digits if d != 0]
    if finger_tip_indices:
        tips = skel_state.anchor_pos[:, finger_tip_indices]         # (B, K_f, 3)
        th_tip = skel_state.anchor_pos[:, 20].unsqueeze(1)          # (B, 1, 3)
        palm_base = skel_state.anchor_pos[:, 16].unsqueeze(1)       # (B, 1, 3) inner palm thumb heel
        v_th = tips - th_tip
        v_base = tips - palm_base
        if is_elongated:
            v_th_ring = v_th - torch.sum(v_th * wax_base, dim=-1, keepdim=True) * wax_base
            v_base_ring = v_base - torch.sum(v_base * wax_base, dim=-1, keepdim=True) * wax_base
            d_th = torch.relu(torch.sqrt(torch.sum(v_th_ring.pow(2), dim=-1) + 1e-10) - 0.018)
            d_base = torch.relu(torch.sqrt(torch.sum(v_base_ring.pow(2), dim=-1) + 1e-10) - 0.026)
        else:
            d_th = torch.relu(torch.sqrt(torch.sum(v_th.pow(2), dim=-1) + 1e-10) - 0.018)
            d_base = torch.relu(torch.sqrt(torch.sum(v_base.pow(2), dim=-1) + 1e-10) - 0.026)
        e_spiral_loop = torch.mean(0.55 * (0.20 * d_th + d_th.pow(2)) + 0.45 * (0.20 * d_base + d_base.pow(2)), dim=-1)
    else:
        e_spiral_loop = torch.zeros_like(S)
    eff_loop_w = w.w_spiral_loop if preset.spiral_loop_enabled else (0.10 * w.w_spiral_loop)

    # Middle-waist CoM centering: pulls side-wraps & middle-wraps toward object waist/center (avoiding extreme tips/rims)
    grip_centroid = torch.sum(c_opt.unsqueeze(-1) * skel_state.anchor_pos, dim=1) / (S.unsqueeze(-1) + 1e-4)
    com_err_sq = torch.sum((grip_centroid - obj.com_world.view(1, 3)).pow(2), dim=-1)
    e_middle_com = (com_err_sq / (max(obj.char_radius, 0.015) ** 2)) * (S / (S + 0.15))
    if preset.spiral_loop_enabled and is_tall_standing:
        e_wrist_dorsal = e_wrist_dorsal + 1.8 * skel_state.palm_rot[:, 2, 1].pow(2)

    e_axial_cap = torch.zeros_like(S)
    if preset.spiral_loop_enabled and is_elongated and (abs(float(obj.principal_axis[2])) < 0.50):
        e_axial_cap = torch.sum(c_opt * torch.sum(nrm_pad * wax_base, dim=-1).pow(2), dim=-1) / (S + 0.05)

    if q_rest is not None:
        e_joint_reg = torch.mean((skel_state.q_hand - q_rest.unsqueeze(0)).pow(2), dim=-1)
    else:
        e_joint_reg = torch.zeros_like(S)

    eff_mid_w = w.w_middle_com if (preset.spiral_loop_enabled or is_elongated) else (0.15 * w.w_middle_com)
    total = (
        w.w_cancel * e_cancel
        + w.w_dist_pull * e_dist_pull
        + w.w_oppose_force * e_oppose_force
        + w.w_oppose_torque * e_oppose_torque
        + w.w_digit_engage * e_digit_engage
        + eff_loop_w * e_spiral_loop
        + eff_mid_w * e_middle_com
        + 2.4 * e_axial_cap
        + 2.2 * e_anti_down
        + 0.35 * e_wrist_dorsal
        + w.w_penetration * e_penetration
        + w.w_table * e_table
        + w.w_wrist_cam * e_wrist_cam
        + w.w_self_col * e_self_col
        + w.w_joint_reg * e_joint_reg
    )

    return {
        "total": total,
        "cancel": e_cancel,
        "oppose_force": e_oppose_force,
        "oppose_torque": e_oppose_torque,
        "digit_engage": e_digit_engage,
        "spiral_loop": e_spiral_loop,
        "middle_com": e_middle_com,
        "penetration": e_penetration,
        "table": e_table,
        "self_col": e_self_col,
        "c_pad": c_opt,
        "f_pad": f_pad,
    }


def _tangent_basis(nrm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = nrm / max(float(np.linalg.norm(nrm)), 1e-9)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(n[0])) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    t1 = np.cross(n, ref)
    t1 /= max(float(np.linalg.norm(t1)), 1e-9)
    t2 = np.cross(n, t1)
    return t1, t2


def simulate_virtual_lift_and_shake(
    contact_pts: np.ndarray,
    contact_inward_nrms: np.ndarray,
    contact_weights: np.ndarray,
    obj_com: np.ndarray,
    obj_mass: float,
    mu_slide: float = 0.90,
    mu_torsion: float = 0.006,
    max_finger_force_N: float = 18.0,
) -> Tuple[bool, float, str]:
    """
    Tests whether active inward contacts can statically hold gravity + 6-directional shake
    accelerations under realistic low-torsion friction using an 8-ray friction pyramid LP.
    Returns `(passed, margin_ratio, reason)`.
    """
    K = int(len(contact_pts))
    if K < 2:
        return False, 0.0, "Fewer than 2 contacting pads"

    # Build 6 x (9*K) grasp matrix G mapping ray weights >= 0 + +/- twist to 6D object wrench
    # 8 boundary rays per contact: u_k + mu_slide * d_{k,m}, plus +/- mu_torsion torque around u_k
    n_rays = 8
    cols: List[np.ndarray] = []
    # Cap sum of ray normal forces at each pad k: sum_{m=0..7} beta_{k,m} <= f_cap_k
    n_vars_per_k = n_rays + 2
    A_ub_rows = np.zeros((K, K * n_vars_per_k), dtype=np.float64)
    A_eq_torsion = np.zeros((K, K * n_vars_per_k), dtype=np.float64)

    effective_mu = max(0.25, float(mu_slide))
    for k in range(K):
        u = contact_inward_nrms[k] / max(float(np.linalg.norm(contact_inward_nrms[k])), 1e-9)
        r = contact_pts[k] - obj_com
        t1, t2 = _tangent_basis(u)
        base_col = k * n_vars_per_k
        for m in range(n_rays):
            ang = (2.0 * math.pi * m) / n_rays
            d_tan = math.cos(ang) * t1 + math.sin(ang) * t2
            f_ray = u + effective_mu * d_tan
            tau_ray = np.cross(r, f_ray)
            cols.append(np.concatenate([f_ray, tau_ray]))
            A_ub_rows[k, base_col + m] = 1.0
            A_eq_torsion[k, base_col + m] = -float(mu_torsion)
        # +/- torsional twist variables capped by mu_torsion * sum(normal forces)
        cols.append(np.concatenate([np.zeros(3), u]))
        cols.append(np.concatenate([np.zeros(3), -u]))
        A_eq_torsion[k, base_col + n_rays] = 1.0
        A_eq_torsion[k, base_col + n_rays + 1] = 1.0

    G = np.column_stack(cols)  # (6, K * 10)
    f_caps = np.clip(contact_weights, 0.15, 1.0) * float(max_finger_force_N)

    # Combine normal force cap + torsion cap into A_ub
    A_ub = np.vstack([A_ub_rows, A_eq_torsion])
    b_ub = np.concatenate([f_caps, np.zeros(K, dtype=np.float64)])
    c_obj = np.ones(K * n_vars_per_k, dtype=np.float64)

    mg = max(0.05, float(obj_mass)) * 9.81
    shake_mag = 0.75 * mg
    wrenches = [
        ("gravity", np.array([0.0, 0.0, mg, 0.0, 0.0, 0.0], dtype=np.float64)),
        ("shake_+X", np.array([-shake_mag, 0.0, mg, 0.0, 0.0, 0.0], dtype=np.float64)),
        ("shake_-X", np.array([+shake_mag, 0.0, mg, 0.0, 0.0, 0.0], dtype=np.float64)),
        ("shake_+Y", np.array([0.0, -shake_mag, mg, 0.0, 0.0, 0.0], dtype=np.float64)),
        ("shake_-Y", np.array([0.0, +shake_mag, mg, 0.0, 0.0, 0.0], dtype=np.float64)),
        ("shake_Z", np.array([0.0, 0.0, mg + shake_mag, 0.0, 0.0, 0.0], dtype=np.float64)),
    ]

    max_needed_effort = 0.0
    total_cap = float(np.sum(f_caps))
    for w_name, target_w in wrenches:
        res = linprog(c=c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=G, b_eq=target_w, bounds=(0.0, None), method="highs")
        if not res.success:
            return False, 0.0, f"Slipped under {w_name}"
        effort = float(np.sum(res.x)) / max(total_cap, 1e-6)
        max_needed_effort = max(max_needed_effort, effort)

    margin = max(0.0, 1.0 - max_needed_effort)
    return True, float(margin), "Holds gravity + 6-way shake cleanly"


def _compute_eval_arrays(
    ap: torch.Tensor,
    an: torch.Tensor,
    sp: torch.Tensor,
    palm_pos: torch.Tensor,
    palm_rot: torch.Tensor,
    obj: GrabableObject,
    field_type: str,
    decay_lambda: float,
) -> Dict[str, np.ndarray]:
    """Evaluates batched GPU geometry & field arrays in a single pass with one host transfer."""
    B = int(ap.shape[0])
    n_pad = int(ap.shape[1])
    with torch.no_grad():
        all_pts = torch.cat([ap, sp[..., :3]], dim=1)
        all_sdf, all_nrm, _ = obj.scene_sdf.object_sdf(all_pts)
        sdf_pad_in = all_sdf[:, :n_pad]
        nrm_pad_in = all_nrm[:, :n_pad]
        sdf_sph = all_sdf[:, n_pad:]

        vec_obj, sdf_pad, nrm_pad = eval_object_vector_field(
            ap,
            obj,
            field_type=field_type,
            decay_lambda=decay_lambda,
            precomputed_sdf=(sdf_pad_in, nrm_pad_in),
        )
        prox_touch = torch.exp(-(torch.clamp(sdf_pad, min=0.0).pow(2)) / (2.0 * (0.0070 ** 2)))
        align = torch.relu(-torch.sum(an * nrm_pad, dim=-1))
        mismatch = torch.linalg.norm(an + vec_obj, dim=-1)
        pad_cancel = (1.0 - 0.5 * mismatch).clamp(0.0, 1.0)
        pad_engage = prox_touch * align

        pen_sph_mm = torch.relu(sp[..., 3] - sdf_sph).amax(dim=-1) * 1000.0
        wrist_clear_mm = (palm_pos[:, 2] - 0.105 * palm_rot[:, 2, 2] - 0.038 - TABLE_Z) * 1000.0
        min_table_mm = torch.minimum((sp[..., 2] - sp[..., 3] - TABLE_Z).amin(dim=-1) * 1000.0, wrist_clear_mm)
        pen_pad_mm = torch.relu(-sdf_pad) * 1000.0

        d_mat = torch.cdist(ap.reshape(-1, 3), obj.surface_pts).view(B, n_pad, -1).transpose(1, 2)
        w_dist = torch.exp(-d_mat.pow(2) / (2.0 * (0.015 ** 2)))
        dir_align = torch.relu(-torch.einsum("mi,bni->bmn", obj.surface_nrm, an))
        obj_cancel = torch.amax(w_dist * dir_align, dim=-1).clamp(0.0, 1.0)

    return {
        "ap": ap.detach().cpu().numpy().astype(np.float64),
        "an": an.detach().cpu().numpy().astype(np.float64),
        "c": pad_engage.detach().cpu().numpy().astype(np.float64),
        "pad_cancel": pad_cancel.detach().cpu().numpy().astype(np.float32),
        "pen_pad_mm": pen_pad_mm.detach().cpu().numpy().astype(np.float32),
        "obj_cancel": obj_cancel.detach().cpu().numpy().astype(np.float32),
        "pen_sph_mm": pen_sph_mm.detach().cpu().numpy().astype(np.float64),
        "min_table_mm": min_table_mm.detach().cpu().numpy().astype(np.float64),
        "palm_rot": palm_rot.detach().cpu().numpy().astype(np.float64),
        "com": obj.com_world.detach().cpu().numpy().astype(np.float64),
    }


def _finalize_single_metrics(
    arrays: Dict[str, np.ndarray],
    idx: int,
    obj: GrabableObject,
    preset_name: str,
    run_lift_test: bool,
) -> GrababilityMetrics:
    ap_np = arrays["ap"][idx]
    an_np = arrays["an"][idx]
    c_np = arrays["c"][idx]
    pad_cancel_np = arrays["pad_cancel"][idx]
    pen_pad_mm = arrays["pen_pad_mm"][idx]
    obj_cancel_np = arrays["obj_cancel"][idx]
    pen_sph_mm = float(arrays["pen_sph_mm"][idx])
    min_table_mm = float(arrays["min_table_mm"][idx])
    palm_rot_i = arrays["palm_rot"][idx]
    com_np = arrays["com"]

    digit_forces: Dict[int, np.ndarray] = {}
    for i in range(25):
        if c_np[i] < 0.16:
            continue
        dig = int(ANCHOR_DIGIT_IDX_NP[i])
        key = 5 if dig < 0 else dig
        vec = c_np[i] * an_np[i]
        digit_forces[key] = digit_forces.get(key, np.zeros(3, dtype=np.float64)) + vec

    active_names: List[str] = []
    digit_units: List[np.ndarray] = []
    for key in sorted(digit_forces.keys()):
        active_names.append("PALM" if key == 5 else DIGIT_NAMES[key])
        fv = digit_forces[key]
        fn = float(np.linalg.norm(fv))
        if fn > 1e-6:
            digit_units.append(fv / fn)

    min_dot = 1.0
    if len(digit_units) >= 2:
        for i in range(len(digit_units)):
            for j in range(i + 1, len(digit_units)):
                min_dot = min(min_dot, float(np.dot(digit_units[i], digit_units[j])))
    opp_angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, min_dot)))) if len(digit_units) >= 2 else 0.0

    f_all = c_np[:, None] * an_np
    F_net = np.sum(f_all, axis=0)
    S = float(np.sum(c_np[c_np >= 0.12]))
    tau_net = np.sum(np.cross(ap_np - com_np[None, :], f_all), axis=0)

    f_bal = max(0.0, 1.0 - float(np.linalg.norm(F_net)) / max(S, 1e-6)) if S > 0.25 else 0.0
    t_bal = max(0.0, 1.0 - float(np.linalg.norm(tau_net)) / max(obj.char_radius * S, 1e-6)) if S > 0.25 else 0.0

    contact_idx = np.where(c_np >= 0.16)[0]
    if run_lift_test and len(active_names) >= 2 and len(contact_idx) >= 2:
        vl_pass, vl_margin, vl_reason = simulate_virtual_lift_and_shake(
            ap_np[contact_idx],
            an_np[contact_idx],
            c_np[contact_idx],
            com_np,
            obj.mass,
            mu_slide=obj.mu_slide,
            mu_torsion=0.006,
        )
    elif len(active_names) < 2:
        vl_pass, vl_margin, vl_reason = False, 0.0, "Needs opposing digits (1-sided contact fails)"
    else:
        vl_pass, vl_margin, vl_reason = False, 0.0, "Not run"

    field_canceled_pct = float(np.mean(obj_cancel_np >= 0.35) * 100.0)

    ext = np.sort(obj.aabb_max - obj.aabb_min)
    if float(ext[2]) / max(float(ext[0]), 1e-4) >= 1.35:
        wrap_ax = obj.principal_axis.copy()
    else:
        wrap_ax = palm_rot_i[:, 0].copy()
    wrap_ax /= max(float(np.linalg.norm(wrap_ax)), 1e-9)

    wrap_idx = np.where(c_np >= 0.14)[0]
    if len(wrap_idx) >= 2:
        t1_w, t2_w = _tangent_basis(wrap_ax)
        rel_w = ap_np[wrap_idx] - com_np[None, :]
        angles = np.sort(np.arctan2(rel_w @ t2_w, rel_w @ t1_w))
        diffs = np.diff(angles)
        wrap_gap = (2.0 * math.pi - float(angles[-1] - angles[0]))
        max_gap = max(float(np.max(diffs)), wrap_gap)
        wrap_angle_deg = float(max(0.0, 360.0 - math.degrees(max_gap)))
    else:
        wrap_angle_deg = 0.0
    is_closed_loop = bool(wrap_angle_deg >= 195.0 and len(active_names) >= 3)

    obj_h_m = float(obj.aabb_max[2] - TABLE_Z)
    if len(contact_idx) > 0:
        w_sum_c = max(float(np.sum(c_np[contact_idx])), 1e-6)
        c_cent = np.sum(ap_np[contact_idx] * c_np[contact_idx, None], axis=0) / w_sum_c
        com_dist = float(np.linalg.norm(c_cent - com_np))
        com_align = max(0.0, 1.0 - com_dist / max(obj.char_radius * 0.85, 0.018))
        z_waist_align = max(0.0, 1.0 - abs(float(c_cent[2] - com_np[2])) / max(0.28 * obj_h_m, 0.025))
    else:
        com_align = 0.0
        z_waist_align = 0.0

    side_bonus = 0.0
    preset_cfg = FINGER_PRESETS[preset_name]
    wrap_gate = max(0.0, min(1.0, (wrap_angle_deg - 155.0) / 55.0))
    if preset_cfg.spiral_loop_enabled:
        if wrap_angle_deg >= 185.0 and len(active_names) >= 2:
            side_bonus += 5.0
        if (obj_h_m >= 0.095) and (abs(float(obj.principal_axis[2])) >= 0.50):
            dorsal_z = abs(float(palm_rot_i[2, 1]))
            side_orient = max(0.0, 1.0 - dorsal_z / 0.85)
            side_bonus += 16.0 * side_orient * z_waist_align * wrap_gate - 18.0 * max(0.0, dorsal_z - 0.50)

    opp_norm = max(0.0, min(1.0, (opp_angle_deg - 90.0) / 90.0))
    digit_score = min(1.0, len(active_names) / 3.0)
    wrap_cov = max(0.0, min(1.0, (wrap_angle_deg - 150.0) / 130.0))
    wrap_bonus = 9.0 * wrap_cov * (0.25 + 0.75 * com_align) + 7.0 * com_align + side_bonus
    table_graze_pen = max(0.0, (5.0 - min_table_mm) * 1.2) if obj_h_m >= 0.030 else 0.0
    pen_penalty = max(0.0, (pen_sph_mm - 4.0) * 8.0) + max(0.0, (-3.5 - min_table_mm) * 10.0) + table_graze_pen
    raw_score = 100.0 * (
        0.28 * opp_norm
        + 0.25 * f_bal
        + 0.13 * t_bal
        + 0.12 * digit_score
        + 0.08 * (1.0 if vl_pass else 0.0)
    ) + wrap_bonus - pen_penalty
    grab_score_pct = float(max(0.0, min(100.0, raw_score)))

    force_ok = bool(
        (f_bal >= 0.50)
        or (run_lift_test and vl_pass and f_bal >= 0.22)
        or (is_closed_loop and f_bal >= 0.30)
    )
    is_grabbed = bool(
        len(active_names) >= 2
        and opp_angle_deg >= 118.0
        and force_ok
        and pen_sph_mm <= 4.8
        and min_table_mm >= -3.5
        and (vl_pass or not run_lift_test)
    )

    return GrababilityMetrics(
        grab_score_pct=grab_score_pct,
        is_grabbed=is_grabbed,
        field_canceled_pct=field_canceled_pct,
        opposition_angle_deg=opp_angle_deg,
        wrap_angle_deg=wrap_angle_deg,
        is_closed_loop=is_closed_loop,
        wrap_axis=wrap_ax.astype(np.float32),
        force_balance_ratio=f_bal,
        torque_balance_ratio=t_bal,
        total_squeeze=S,
        active_digits=active_names,
        max_penetration_mm=pen_sph_mm,
        min_table_clear_mm=min_table_mm,
        net_force_vec=F_net.astype(np.float32),
        net_torque_vec=tau_net.astype(np.float32),
        per_pad_cancel=pad_cancel_np.astype(np.float32),
        per_pad_engage=c_np.astype(np.float32),
        per_pad_pen_mm=pen_pad_mm.astype(np.float32),
        per_obj_pt_cancel=obj_cancel_np.astype(np.float32),
        virtual_lift_pass=vl_pass,
        virtual_lift_margin=vl_margin,
        virtual_lift_reason=vl_reason,
    )


def evaluate_grabability_metrics(
    skel_state: SkeletonState,
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    field_type: str = "table_pinch",
    decay_lambda: float = 0.025,
    preset_name: str = "all_5_precision",
    batch_idx: int = 0,
    run_lift_test: bool = True,
) -> GrababilityMetrics:
    """Computes full diagnostic Grabability metrics + per-arrow colors for a single pose."""
    arrays = _compute_eval_arrays(
        skel_state.anchor_pos[batch_idx : batch_idx + 1],
        skel_state.anchor_nrm[batch_idx : batch_idx + 1],
        skel_state.hand_spheres[batch_idx : batch_idx + 1],
        skel_state.palm_pos[batch_idx : batch_idx + 1],
        skel_state.palm_rot[batch_idx : batch_idx + 1],
        obj,
        field_type=field_type,
        decay_lambda=decay_lambda,
    )
    return _finalize_single_metrics(arrays, 0, obj, preset_name=preset_name, run_lift_test=run_lift_test)


def evaluate_grabability_metrics_with_selective_lift(
    skel_state: SkeletonState,
    obj: GrabableObject,
    phys_ok_arr: np.ndarray,
    top_k_lp: int = 12,
    field_type: str = "table_pinch",
    decay_lambda: float = 0.025,
    preset_name: str = "all_5_precision",
) -> List[Tuple[int, GrababilityMetrics]]:
    """
    Scores ALL `B` seeds on GPU geometry/wrap/opposition in one batched call (`run_lift_test=False`),
    then runs the full 6-way SciPy LP Virtual Lift test only on the top geometric finalists.
    """
    arrays = _compute_eval_arrays(
        skel_state.anchor_pos,
        skel_state.anchor_nrm,
        skel_state.hand_spheres,
        skel_state.palm_pos,
        skel_state.palm_rot,
        obj,
        field_type=field_type,
        decay_lambda=decay_lambda,
    )
    B = int(arrays["ap"].shape[0])
    pre_list = [
        (i, _finalize_single_metrics(arrays, i, obj, preset_name=preset_name, run_lift_test=False))
        for i in range(B)
    ]
    pre_list.sort(
        key=lambda kv: (
            1 if (kv[1].is_grabbed and bool(phys_ok_arr[kv[0]])) else 0,
            1 if kv[1].is_grabbed else 0,
            1 if bool(phys_ok_arr[kv[0]]) else 0,
            kv[1].grab_score_pct,
        ),
        reverse=True,
    )
    n_lp = min(B, max(1, int(top_k_lp)))
    finalists = [
        (idx, _finalize_single_metrics(arrays, idx, obj, preset_name=preset_name, run_lift_test=True))
        for idx, _ in pre_list[:n_lp]
    ]
    finalists.sort(
        key=lambda kv: (
            1 if (kv[1].is_grabbed and bool(phys_ok_arr[kv[0]])) else 0,
            1 if kv[1].is_grabbed else 0,
            1 if bool(phys_ok_arr[kv[0]]) else 0,
            kv[1].grab_score_pct,
        ),
        reverse=True,
    )
    return finalists


def verify_grasp_in_mujoco(
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    palm_pos_np: np.ndarray,
    palm_rot_np: np.ndarray,
    q_hand_np: np.ndarray,
    lift_m: float = 0.12,
) -> Dict[str, object]:
    """
    One-click real MuJoCo verification under realistic low-torsion fingertip friction
    (`1.15, 0.006, 0.0005`): solves Franka IK, closes fingers slightly for squeeze,
    lifts `+12 cm`, holds, and reports true physical lift + contact opposition.
    """
    model = obj.model
    orig_fric = model.geom_friction.copy()
    try:
        # Apply strict realistic low-torsion friction in memory for an honest check
        for gid in range(model.ngeom):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
            if bname.startswith("rh_") and bname.endswith("distal"):
                model.geom_friction[gid] = [1.15, 0.006, 0.0005]
            elif int(model.geom_bodyid[gid]) == obj.target_bid:
                model.geom_friction[gid, 1] = min(float(model.geom_friction[gid, 1]), 0.006)
                model.geom_friction[gid, 2] = min(float(model.geom_friction[gid, 2]), 0.0005)

        ik = GPUBatchedArmIK(skel_hand.kin, cpu_planner=ProceduralGraspPlanner(model))
        dev = skel_hand.device
        p_t = torch.tensor(palm_pos_np, dtype=torch.float32, device=dev).view(1, 3)
        R_t = torch.tensor(palm_rot_np, dtype=torch.float32, device=dev).view(1, 3, 3)
        q_g_t, pe_g, re_g, _ = ik.solve_pose_batch(p_t, R_t, max_iters=60, pos_tol=0.008, rot_tol=0.14, cpu_fallback=True)
        pe_val = float(pe_g[0].item())
        re_val = float(re_g[0].item())
        if pe_val > 0.030 or re_val > 0.45:
            return {
                "ok": False,
                "ik_ok": False,
                "lift_cm": 0.0,
                "opposed": False,
                "opp_angle_deg": 0.0,
                "msg": f"Arm IK cannot reach this wrist angle cleanly (pos_err={pe_val*100:.1f}cm, rot_err={re_val:.2f})",
            }

        p_lift_t = p_t + torch.tensor([[0.0, 0.0, float(lift_m)]], dtype=torch.float32, device=dev)
        q_l_t, pe_l, _, _ = ik.solve_pose_batch(p_lift_t, R_t, seed_qs=q_g_t, max_iters=45, pos_tol=0.015, rot_tol=0.35, cpu_fallback=True)
        q_arm_grasp = q_g_t[0].detach().cpu().numpy().astype(np.float64)
        q_arm_lift = q_l_t[0].detach().cpu().numpy().astype(np.float64)

        sim_data = mujoco.MjData(model)
        sim_data.qpos[:] = obj.data.qpos[:]
        arm_qidx = [int(model.jnt_qposadr[int(model.joint(f"joint{i}").id)]) for i in range(1, 8)]
        arm_act = [int(model.actuator(f"actuator{i}").id) for i in range(1, 8)]
        hand_act_names = [
            "rh_A_THJ5", "rh_A_THJ4", "rh_A_THJ3", "rh_A_THJ2", "rh_A_THJ1",
            "rh_A_FFJ4", "rh_A_FFJ3", "rh_A_FFJ0",
            "rh_A_MFJ4", "rh_A_MFJ3", "rh_A_MFJ0",
            "rh_A_RFJ4", "rh_A_RFJ3", "rh_A_RFJ0",
            "rh_A_LFJ5", "rh_A_LFJ4", "rh_A_LFJ3", "rh_A_LFJ0",
        ]
        hand_act = [int(model.actuator(n).id) for n in hand_act_names]
        hand_qidx = [int(model.jnt_qposadr[j]) for j in range(model.njnt) if (model.joint(j).name or "").startswith("rh_")]

        qh_arr = np.asarray(q_hand_np, dtype=np.float64).copy()
        flex_joints = (3, 4, 6, 7, 9, 10, 12, 13, 16, 17)
        pre_delta = np.zeros(18, dtype=np.float64)
        squeeze_delta = np.zeros(18, dtype=np.float64)
        for j in flex_joints:
            if qh_arr[j] > 0.02:
                pre_delta[j] = -0.18
                squeeze_delta[j] = 0.34
        # Active inward thumb opposition & flexion
        pre_delta[1] = -0.10
        squeeze_delta[0] = 0.14
        squeeze_delta[1] = 0.22
        squeeze_delta[3] = 0.26
        squeeze_delta[4] = 0.26
        q_pre_h = np.clip(qh_arr + pre_delta, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
        q_close_h = np.clip(qh_arr + squeeze_delta, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

        sim_data.qpos[arm_qidx] = q_arm_grasp
        sim_data.qpos[hand_qidx] = 0.0
        apply_hand_18d_to_qpos(model, sim_data, q_pre_h)
        sim_data.ctrl[arm_act] = q_arm_grasp
        sim_data.ctrl[hand_act] = q_pre_h
        sim_data.qvel[:] = 0.0
        mujoco.mj_forward(model, sim_data)

        obj_z0 = float(sim_data.xpos[obj.target_bid, 2])
        # Close phase
        for t in range(1, 25):
            al = t / 24.0
            qh = (1.0 - al) * q_pre_h + al * q_close_h
            sim_data.ctrl[arm_act] = q_arm_grasp
            sim_data.ctrl[hand_act] = qh
            for _ in range(8):
                mujoco.mj_step(model, sim_data)

        # Lift phase
        for t in range(1, 25):
            al = t / 24.0
            qa = (1.0 - al) * q_arm_grasp + al * q_arm_lift
            sim_data.ctrl[arm_act] = qa
            sim_data.ctrl[hand_act] = q_close_h
            for _ in range(8):
                mujoco.mj_step(model, sim_data)

        # Hold phase + contact opposition check
        digit_nrms: Dict[int, np.ndarray] = {}
        for _ in range(20):
            sim_data.ctrl[arm_act] = q_arm_lift
            sim_data.ctrl[hand_act] = q_close_h
            for _ in range(8):
                mujoco.mj_step(model, sim_data)

        obj_geoms = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == obj.target_bid}
        c_force = np.zeros(6, dtype=np.float64)
        for c_i in range(int(sim_data.ncon)):
            c = sim_data.contact[c_i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in obj_geoms) == (g2 in obj_geoms):
                continue
            hg = g2 if g1 in obj_geoms else g1
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[hg])) or ""
            if not bname.startswith("rh_"):
                continue
            mujoco.mj_contactForce(model, sim_data, c_i, c_force)
            fn_w = max(0.05, float(c_force[0]))
            dig = -1 if "metacarpal" in bname else ShadowSkeletonHand._digit_from_name(bname)
            key = 5 if dig < 0 else dig
            # frame[:3] points geom1 -> geom2; orient into object weighted by physical normal force
            nrm_into_obj = c.frame[:3].copy() if (g2 in obj_geoms) else -c.frame[:3].copy()
            digit_nrms[key] = digit_nrms.get(key, np.zeros(3)) + fn_w * nrm_into_obj

        opp_angle = 0.0
        if len(digit_nrms) >= 2:
            units = [v / max(float(np.linalg.norm(v)), 1e-9) for v in digit_nrms.values()]
            min_d = min(float(np.dot(units[a], units[b])) for a in range(len(units)) for b in range(a + 1, len(units)))
            opp_angle = math.degrees(math.acos(max(-1.0, min(1.0, min_d))))

        lift_cm = (float(sim_data.xpos[obj.target_bid, 2]) - obj_z0) * 100.0
        opposed = len(digit_nrms) >= 2 and opp_angle >= 115.0
        ok = lift_cm >= 6.0 and opposed
        return {
            "ok": ok,
            "ik_ok": True,
            "lift_cm": lift_cm,
            "opposed": opposed,
            "opp_angle_deg": opp_angle,
            "msg": f"MuJoCo {'PASS' if ok else 'FAIL'} | Lift {lift_cm:+.1f}cm | Digits={len(digit_nrms)} ({opp_angle:.0f} deg)",
        }
    finally:
        model.geom_friction[:] = orig_fric
