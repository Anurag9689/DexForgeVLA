"""
Three Interactive Closing Algorithms for Vector-Field Grabability Experimentation:
  1. `solve_field_gradient`: Adam steps minimizing field mismatch + opposing closure + barriers
  2. `solve_virtual_force`: physics-style damped joint torque closing (tau = J^T F)
  3. `solve_multi_seed_rank`: batched parallel wrap across 24 approach seeds, ranked Top-K
"""

from dataclasses import dataclass
import logging
import time
from typing import List, Optional, Tuple

import numpy as np
import torch

from diagnostics.verbose_logger import log_anomaly, log_event

from grabability.energy_and_closure import (
    GrababilityMetrics,
    GrababilityWeights,
    compute_grabability_energy,
    evaluate_grabability_metrics,
    evaluate_grabability_metrics_with_selective_lift,
)
from grabability.vector_fields import (
    TABLE_Z,
    GrabableObject,
    ShadowSkeletonHand,
)
from tactile.gpu_batched_ik import GPUBatchedArmIK
from tactile.gpu_robot_kinematics import mat_to_rot6d, rot6d_to_mat


@dataclass
class SolveFrame:
    palm_pos: np.ndarray          # (3,)
    palm_rot: np.ndarray          # (3, 3)
    q_hand: np.ndarray            # (18,)
    metrics: Optional[GrababilityMetrics] = None


@dataclass
class SolveResult:
    frames: List[SolveFrame]
    final_metrics: GrababilityMetrics
    solver_name: str
    elapsed_ms: float
    arm_q: Optional[np.ndarray] = None


def ensure_frame_metrics(
    frame: SolveFrame,
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    field_type: str = "table_pinch",
    decay_lambda: float = 0.025,
    preset_name: str = "all_5_precision",
    run_lift_test: bool = True,
) -> GrababilityMetrics:
    """Lazily evaluates and caches `GrababilityMetrics` for a `SolveFrame`."""
    if frame.metrics is not None:
        return frame.metrics
    with torch.no_grad():
        p_t = torch.tensor(frame.palm_pos, dtype=skel_hand.dtype, device=skel_hand.device).view(1, 3)
        R_t = torch.tensor(frame.palm_rot, dtype=skel_hand.dtype, device=skel_hand.device).view(1, 3, 3)
        q_t = torch.tensor(frame.q_hand, dtype=skel_hand.dtype, device=skel_hand.device).view(1, 18)
        st = skel_hand.forward_skeleton(p_t, R_t, q_t)
    frame.metrics = evaluate_grabability_metrics(
        st,
        obj,
        skel_hand,
        field_type=field_type,
        decay_lambda=decay_lambda,
        preset_name=preset_name,
        batch_idx=0,
        run_lift_test=run_lift_test,
    )
    return frame.metrics


def _raw_frame(palm_pos: torch.Tensor, palm_rot: torch.Tensor, q_hand: torch.Tensor, batch_idx: int = 0) -> SolveFrame:
    return SolveFrame(
        palm_pos=palm_pos[batch_idx].detach().cpu().numpy().astype(np.float64),
        palm_rot=palm_rot[batch_idx].detach().cpu().numpy().astype(np.float64),
        q_hand=q_hand[batch_idx].detach().cpu().numpy().astype(np.float64),
        metrics=None,
    )


def _snapshot_frame(
    palm_pos: torch.Tensor,
    palm_rot: torch.Tensor,
    q_hand: torch.Tensor,
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    field_type: str,
    decay_lambda: float,
    preset_name: str,
    batch_idx: int = 0,
    run_lift_test: bool = False,
) -> SolveFrame:
    with torch.no_grad():
        st = skel_hand.forward_skeleton(
            palm_pos[batch_idx : batch_idx + 1],
            palm_rot[batch_idx : batch_idx + 1],
            q_hand[batch_idx : batch_idx + 1],
        )
        m = evaluate_grabability_metrics(
            st, obj, skel_hand, field_type=field_type, decay_lambda=decay_lambda,
            preset_name=preset_name, batch_idx=0, run_lift_test=run_lift_test,
        )
        return SolveFrame(
            palm_pos=palm_pos[batch_idx].detach().cpu().numpy().astype(np.float64),
            palm_rot=palm_rot[batch_idx].detach().cpu().numpy().astype(np.float64),
            q_hand=q_hand[batch_idx].detach().cpu().numpy().astype(np.float64),
            metrics=m,
        )


def _best_initial_seed(
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    field_type: str,
    decay_lambda: float,
    preset_name: str,
    grasp_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quickly picks a clean facing open-hand starting pose above/beside the object."""
    p_all, R_all, q_all = skel_hand.build_initial_seed_poses(
        obj, preset_name=preset_name, n_seeds=12, grasp_seed=int(grasp_seed)
    )
    with torch.no_grad():
        st = skel_hand.forward_skeleton(p_all, R_all, q_all)
        ed = compute_grabability_energy(st, obj, skel_hand, field_type, decay_lambda, preset_name, q_rest=q_all[0])
        best_i = int(torch.argmin(ed["total"]).item())
    return p_all[best_i : best_i + 1].clone(), R_all[best_i : best_i + 1].clone(), q_all[best_i : best_i + 1].clone()


def _log_vf_solver_result(
    solver_name: str,
    m: GrababilityMetrics,
    elapsed_ms: float,
    field_type: str,
    preset_name: str,
    extra: Optional[dict] = None,
) -> None:
    """Emits structured solver trace and soft warnings for non-grabbed / high-penetration / failed virtual lift."""
    ctx = {
        "solver": solver_name,
        "field": field_type,
        "preset": preset_name,
        "score_pct": round(float(m.grab_score_pct), 1),
        "opp_deg": round(float(m.opposition_angle_deg), 1),
        "wrap_deg": round(float(m.wrap_angle_deg), 1),
        "pen_mm": round(float(m.max_penetration_mm), 2),
        "virt_lift_pass": bool(m.virtual_lift_pass),
        "virt_lift_reason": str(m.virtual_lift_reason),
        "elapsed_ms": round(float(elapsed_ms), 1),
    }
    if extra:
        ctx.update(extra)
    log_event(
        "grabability.solver",
        "vf_solve_complete",
        f"{solver_name}: score={m.grab_score_pct:.1f}% grabbed={m.is_grabbed} opp={m.opposition_angle_deg:.0f}deg wrap={m.wrap_angle_deg:.0f}deg pen={m.max_penetration_mm:.1f}mm ({elapsed_ms:.0f}ms)",
        level=logging.DEBUG,
        **ctx,
    )
    if not m.is_grabbed:
        log_anomaly(
            "grabability.solver",
            "VF_SOLVER_NOT_GRABBED",
            f"{solver_name} did not achieve 2-sided grab (score={m.grab_score_pct:.1f}%, opp={m.opposition_angle_deg:.0f}deg)",
            severity="WARNING",
            rate_limit_key=f"vf_nograb:{solver_name}",
            min_interval_s=1.0,
            **ctx,
        )
    elif float(m.max_penetration_mm) > 6.0:
        log_anomaly(
            "grabability.solver",
            "VF_HIGH_PENETRATION",
            f"{solver_name} high finger penetration {m.max_penetration_mm:.1f}mm (>6.0mm)",
            severity="WARNING",
            rate_limit_key=f"vf_pen:{solver_name}",
            min_interval_s=1.0,
            **ctx,
        )
    if not m.virtual_lift_pass and str(m.virtual_lift_reason) not in ("", "Not run"):
        log_anomaly(
            "grabability.solver",
            "VF_VIRTUAL_LIFT_FAILED",
            f"{solver_name} Virtual Lift LP failed: {m.virtual_lift_reason}",
            severity="WARNING",
            rate_limit_key=f"vf_vlift:{solver_name}",
            min_interval_s=1.0,
            **ctx,
        )


def _step_weights(base_w: GrababilityWeights, progress: float) -> GrababilityWeights:
    """Curriculum inside optimization: reach/wrap first, then tighten opposition & spiral loop."""
    ramp = 0.25 + 0.75 * min(1.0, max(0.0, progress))
    loop_ramp = 0.35 + 0.65 * min(1.0, max(0.0, progress))
    return GrababilityWeights(
        w_cancel=base_w.w_cancel,
        w_oppose_force=base_w.w_oppose_force * ramp,
        w_oppose_torque=base_w.w_oppose_torque * ramp,
        w_digit_engage=base_w.w_digit_engage,
        w_dist_pull=base_w.w_dist_pull * (1.2 - 0.5 * progress),
        w_spiral_loop=base_w.w_spiral_loop * loop_ramp,
        w_middle_com=base_w.w_middle_com,
        w_penetration=base_w.w_penetration,
        w_table=base_w.w_table,
        w_self_col=base_w.w_self_col,
        w_joint_reg=base_w.w_joint_reg,
        w_wrist_cam=base_w.w_wrist_cam,
    )


def _make_adam(param_groups: List[dict], is_cuda: bool) -> torch.optim.Optimizer:
    if is_cuda:
        try:
            return torch.optim.Adam(param_groups, fused=True)
        except Exception:
            pass
    return torch.optim.Adam(param_groups)


def solve_field_gradient(
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    field_type: str = "table_pinch",
    decay_lambda: float = 0.025,
    preset_name: str = "all_5_precision",
    init_pose: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    n_steps: int = 70,
    weights: Optional[GrababilityWeights] = None,
    grasp_seed: int = 0,
) -> SolveResult:
    """Algorithm 1: Adam gradient steps minimizing outward vector mismatch + opposing closure."""
    t0 = time.perf_counter()
    base_w = weights or GrababilityWeights()
    if init_pose is None:
        p0, R0, q0 = _best_initial_seed(
            obj, skel_hand, field_type, decay_lambda, preset_name, grasp_seed=int(grasp_seed)
        )
    else:
        p0, R0, q0 = init_pose
        p0 = p0.view(1, 3).clone()
        R0 = R0.view(1, 3, 3).clone()
        q0 = q0.view(1, 18).clone()

    p_var = p0.detach().clone().requires_grad_(True)
    r6_var = mat_to_rot6d(R0).detach().clone().requires_grad_(True)
    u_var = skel_hand.kin.q_hand_to_u(q0).detach().clone().requires_grad_(True)
    q_rest = skel_hand.make_open_hand_q(preset_name)

    opt = _make_adam(
        [
            {"params": [p_var], "lr": 0.0065},
            {"params": [r6_var], "lr": 0.025},
            {"params": [u_var], "lr": 0.12},
        ],
        is_cuda=bool(p_var.is_cuda),
    )

    frames: List[SolveFrame] = [_raw_frame(p0, R0, q0)]

    for step_i in range(n_steps):
        opt.zero_grad()
        R_cur = rot6d_to_mat(r6_var)
        q_cur = skel_hand.kin.u_to_q_hand(u_var)
        st = skel_hand.forward_skeleton(p_var, R_cur, q_cur, need_joints=False, need_wrist_cam=(float(base_w.w_wrist_cam) > 0.0))
        ed = compute_grabability_energy(
            st,
            obj,
            skel_hand,
            field_type=field_type,
            decay_lambda=decay_lambda,
            preset_name=preset_name,
            weights=_step_weights(base_w, step_i / max(1, n_steps - 1)),
            q_rest=q_rest,
        )
        loss = ed["total"].sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p_var, r6_var, u_var], max_norm=25.0)
        opt.step()

        is_last = step_i == (n_steps - 1)
        if (step_i % 2 == 0) or is_last:
            with torch.no_grad():
                R_s = rot6d_to_mat(r6_var)
                q_s = skel_hand.kin.u_to_q_hand(u_var)
                if is_last:
                    frames.append(
                        _snapshot_frame(
                            p_var, R_s, q_s, obj, skel_hand, field_type, decay_lambda, preset_name, run_lift_test=True
                        )
                    )
                else:
                    frames.append(_raw_frame(p_var, R_s, q_s))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    m_fin = ensure_frame_metrics(frames[-1], obj, skel_hand, field_type, decay_lambda, preset_name, run_lift_test=True)
    _log_vf_solver_result("field_gradient", m_fin, elapsed_ms, field_type, preset_name, {"object": obj.object_name})
    return SolveResult(
        frames=frames,
        final_metrics=m_fin,
        solver_name="field_gradient",
        elapsed_ms=elapsed_ms,
    )


def solve_virtual_force(
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    field_type: str = "table_pinch",
    decay_lambda: float = 0.025,
    preset_name: str = "all_5_precision",
    init_pose: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    n_steps: int = 85,
    weights: Optional[GrababilityWeights] = None,
    grasp_seed: int = 0,
) -> SolveResult:
    """
    Algorithm 2: Physics-style damped joint integration (`tau = J^T F_field`).
    Translates the vector-field pull + wall repulsion into smoothed velocities with damping.
    """
    t0 = time.perf_counter()
    base_w = weights or GrababilityWeights()
    if init_pose is None:
        p0, R0, q0 = _best_initial_seed(
            obj, skel_hand, field_type, decay_lambda, preset_name, grasp_seed=int(grasp_seed)
        )
    else:
        p0, R0, q0 = init_pose
        p0 = p0.view(1, 3).clone()
        R0 = R0.view(1, 3, 3).clone()
        q0 = q0.view(1, 18).clone()

    p_cur = p0.detach().clone()
    r6_cur = mat_to_rot6d(R0).detach().clone()
    u_cur = skel_hand.kin.q_hand_to_u(q0).detach().clone()
    q_rest = skel_hand.make_open_hand_q(preset_name)

    vp = torch.zeros_like(p_cur)
    vr = torch.zeros_like(r6_cur)
    vu = torch.zeros_like(u_cur)

    frames: List[SolveFrame] = [_raw_frame(p0, R0, q0)]

    damping = 0.68
    for step_i in range(n_steps):
        p_t = p_cur.detach().requires_grad_(True)
        r_t = r6_cur.detach().requires_grad_(True)
        u_t = u_cur.detach().requires_grad_(True)

        R_m = rot6d_to_mat(r_t)
        q_m = skel_hand.kin.u_to_q_hand(u_t)
        st = skel_hand.forward_skeleton(p_t, R_m, q_m, need_joints=False, need_wrist_cam=(float(base_w.w_wrist_cam) > 0.0))
        ed = compute_grabability_energy(
            st,
            obj,
            skel_hand,
            field_type=field_type,
            decay_lambda=decay_lambda,
            preset_name=preset_name,
            weights=_step_weights(base_w, step_i / max(1, n_steps - 1)),
            q_rest=q_rest,
        )
        loss = ed["total"].sum()
        gp, gr, gu = torch.autograd.grad(loss, [p_t, r_t, u_t])

        # Direction-preserving normalized compliant virtual forces with smooth settle
        fp = -gp / (torch.linalg.norm(gp, dim=-1, keepdim=True) + 0.5)
        fr = -gr / (torch.linalg.norm(gr, dim=-1, keepdim=True) + 0.5)
        fu = -gu / (torch.linalg.norm(gu, dim=-1, keepdim=True) + 0.5)
        s = 1.0 - 0.55 * (step_i / max(1, n_steps - 1))

        with torch.no_grad():
            vp = damping * vp + (1.0 - damping) * (0.0055 * s) * fp
            vr = damping * vr + (1.0 - damping) * (0.028 * s) * fr
            vu = damping * vu + (1.0 - damping) * (0.16 * s) * fu
            p_cur = p_cur + vp
            r6_cur = r6_cur + vr
            u_cur = (u_cur + vu).clamp(-7.5, 7.5)

        is_last = step_i == (n_steps - 1)
        if (step_i % 2 == 0) or is_last:
            with torch.no_grad():
                R_s = rot6d_to_mat(r6_cur)
                q_s = skel_hand.kin.u_to_q_hand(u_cur)
                if is_last:
                    frames.append(
                        _snapshot_frame(
                            p_cur, R_s, q_s, obj, skel_hand, field_type, decay_lambda, preset_name, run_lift_test=True
                        )
                    )
                else:
                    frames.append(_raw_frame(p_cur, R_s, q_s))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    m_fin = ensure_frame_metrics(frames[-1], obj, skel_hand, field_type, decay_lambda, preset_name, run_lift_test=True)
    _log_vf_solver_result("virtual_force", m_fin, elapsed_ms, field_type, preset_name, {"object": obj.object_name})
    return SolveResult(
        frames=frames,
        final_metrics=m_fin,
        solver_name="virtual_force",
        elapsed_ms=elapsed_ms,
    )


def solve_multi_seed_rank(
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    field_type: str = "table_pinch",
    decay_lambda: float = 0.025,
    preset_name: str = "envelop_spiral_wrap",
    n_seeds: int = 32,
    n_steps: int = 60,
    top_k: int = 8,
    weights: Optional[GrababilityWeights] = None,
    grasp_seed: int = 0,
    check_wrist_cam: bool = False,
) -> List[SolveResult]:
    """
    Algorithm 3: Optimizes `n_seeds` diverse starting poses in a single batched PyTorch pass,
    pre-scores all candidates on GPU, runs selective SciPy Virtual Lift on top finalists,
    and returns sorted Top-K trajectories + warm-started GPU `arm_q`.
    """
    t0 = time.perf_counter()
    base_w = weights or GrababilityWeights()
    p0, R0, q0 = skel_hand.build_initial_seed_poses(
        obj, preset_name=preset_name, n_seeds=n_seeds, grasp_seed=int(grasp_seed)
    )
    B = p0.shape[0]
    q_rest = skel_hand.make_open_hand_q(preset_name)

    p_var = p0.detach().clone().requires_grad_(True)
    r6_var = mat_to_rot6d(R0).detach().clone().requires_grad_(True)
    u_var = skel_hand.kin.q_hand_to_u(q0).detach().clone().requires_grad_(True)

    opt = _make_adam(
        [
            {"params": [p_var], "lr": 0.005},
            {"params": [r6_var], "lr": 0.020},
            {"params": [u_var], "lr": 0.100},
        ],
        is_cuda=bool(p_var.is_cuda),
    )

    hist_p_t: List[torch.Tensor] = [p0.detach().clone()]
    hist_R_t: List[torch.Tensor] = [R0.detach().clone()]
    hist_q_t: List[torch.Tensor] = [q0.detach().clone()]

    for step_i in range(n_steps):
        opt.zero_grad(set_to_none=True)
        R_cur = rot6d_to_mat(r6_var)
        q_cur = skel_hand.kin.u_to_q_hand(u_var)
        st = skel_hand.forward_skeleton(p_var, R_cur, q_cur, need_joints=False, need_wrist_cam=(float(base_w.w_wrist_cam) > 0.0))
        ed = compute_grabability_energy(
            st,
            obj,
            skel_hand,
            field_type=field_type,
            decay_lambda=decay_lambda,
            preset_name=preset_name,
            weights=_step_weights(base_w, step_i / max(1, n_steps - 1)),
            q_rest=q_rest,
        )
        loss = ed["total"].sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p_var, r6_var, u_var], max_norm=30.0)
        opt.step()

        is_last = step_i == (n_steps - 1)
        if (step_i % 2 == 0) or is_last:
            with torch.no_grad():
                hist_p_t.append(p_var.detach().clone())
                hist_R_t.append(rot6d_to_mat(r6_var).detach().clone())
                hist_q_t.append(skel_hand.kin.u_to_q_hand(u_var).detach().clone())

    hist_p_np = torch.stack(hist_p_t, dim=0).cpu().numpy().astype(np.float64)
    hist_R_np = torch.stack(hist_R_t, dim=0).cpu().numpy().astype(np.float64)
    hist_q_np = torch.stack(hist_q_t, dim=0).cpu().numpy().astype(np.float64)

    with torch.no_grad():
        R_fin = rot6d_to_mat(r6_var)
        q_fin = skel_hand.kin.u_to_q_hand(u_var)
        st_fin = skel_hand.forward_skeleton(p_var, R_fin, q_fin, need_joints=False, need_wrist_cam=bool(check_wrist_cam))

    arm_ik = getattr(skel_hand, "_arm_ik", None)
    if arm_ik is None:
        arm_ik = GPUBatchedArmIK(skel_hand.kin, cpu_planner=None)
        skel_hand._arm_ik = arm_ik
    with torch.no_grad():
        q_ik_t, pe_ik, re_ik, _ = arm_ik.solve_pose_batch(
            p_var.detach().float(),
            R_fin.detach().float(),
            max_iters=35,
            pos_tol=0.012,
            rot_tol=0.22,
            cpu_fallback=False,
        )
        q_ik_np = q_ik_t.detach().cpu().numpy().astype(np.float64)
        ik_ok_arr = ((pe_ik <= 0.022) & (re_ik <= 0.35)).detach().cpu().numpy()
        link7_z = p_var.detach()[:, 2] - 0.107 * R_fin.detach()[:, 2, 2]
        wrist_ok_arr = (link7_z >= (TABLE_Z + 0.052)).detach().cpu().numpy()
        if check_wrist_cam and st_fin.wrist_cam_spheres is not None and st_fin.arm_spheres is not None:
            cl_pts = torch.cat([st_fin.wrist_cam_spheres[..., :3], st_fin.arm_spheres[..., :3]], dim=1)
            cl_obj, _, _ = obj.scene_sdf.object_sdf(cl_pts)
            cl_env = obj.scene_sdf.env_sdf(cl_pts)
            n_cam = st_fin.wrist_cam_spheres.shape[1]
            min_cam_ok = (
                torch.min(torch.minimum(cl_obj[:, :n_cam], cl_env[:, :n_cam]) - st_fin.wrist_cam_spheres[..., 3], dim=-1).values
                >= 0.012
            ).detach().cpu().numpy()
            min_l7_ok = (
                torch.min(torch.minimum(cl_obj[:, n_cam:], cl_env[:, n_cam:]) - st_fin.arm_spheres[..., 3], dim=-1).values
                >= 0.008
            ).detach().cpu().numpy()
            wrist_ok_arr = wrist_ok_arr & min_cam_ok & min_l7_ok
        phys_ok_arr = ik_ok_arr & wrist_ok_arr

    cand_metrics = evaluate_grabability_metrics_with_selective_lift(
        st_fin,
        obj,
        phys_ok_arr=phys_ok_arr,
        top_k_lp=max(int(top_k) + 6, 12),
        field_type=field_type,
        decay_lambda=decay_lambda,
        preset_name=preset_name,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    results: List[SolveResult] = []
    n_hist = hist_p_np.shape[0]
    for rank_pos, (seed_idx, m_fin) in enumerate(cand_metrics[: max(1, int(top_k))]):
        frames: List[SolveFrame] = []
        for h_i in range(n_hist):
            frames.append(
                SolveFrame(
                    palm_pos=hist_p_np[h_i, seed_idx],
                    palm_rot=hist_R_np[h_i, seed_idx],
                    q_hand=hist_q_np[h_i, seed_idx],
                    metrics=m_fin if h_i == (n_hist - 1) else None,
                )
            )
        results.append(
            SolveResult(
                frames=frames,
                final_metrics=m_fin,
                solver_name=f"multi_seed_rank (#{rank_pos + 1})",
                elapsed_ms=elapsed_ms,
                arm_q=q_ik_np[seed_idx].copy(),
            )
        )
    if results:
        _log_vf_solver_result(
            "multi_seed_rank",
            results[0].final_metrics,
            elapsed_ms,
            field_type,
            preset_name,
            {"object": obj.object_name, "n_seeds": int(n_seeds), "phys_ok": int(np.sum(phys_ok_arr))},
        )
    else:
        log_anomaly(
            "grabability.solver",
            "VF_MULTI_SEED_EMPTY",
            f"multi_seed_rank returned 0 candidates for '{obj.object_name}'",
            severity="WARNING",
            field=field_type,
            preset=preset_name,
            n_seeds=int(n_seeds),
        )
    return results


def step_once_incremental(
    obj: GrabableObject,
    skel_hand: ShadowSkeletonHand,
    palm_pos: np.ndarray,
    palm_rot: np.ndarray,
    q_hand: np.ndarray,
    field_type: str = "table_pinch",
    decay_lambda: float = 0.025,
    preset_name: str = "all_5_precision",
    solver_name: str = "field_gradient",
    weights: Optional[GrababilityWeights] = None,
    n_substeps: int = 4,
) -> SolveFrame:
    """Runs `n_substeps` incremental closing updates from the current pose for instant frame stepping."""
    base_w = weights or GrababilityWeights()
    q_rest = skel_hand.make_open_hand_q(preset_name)
    p_cur = torch.tensor(palm_pos, dtype=skel_hand.dtype, device=skel_hand.device).view(1, 3)
    R_cur = torch.tensor(palm_rot, dtype=skel_hand.dtype, device=skel_hand.device).view(1, 3, 3)
    r6_cur = mat_to_rot6d(R_cur)
    q_t = torch.tensor(q_hand, dtype=skel_hand.dtype, device=skel_hand.device).view(1, 18)
    u_cur = skel_hand.kin.q_hand_to_u(q_t)

    if solver_name == "virtual_force":
        vp = torch.zeros_like(p_cur)
        vr = torch.zeros_like(r6_cur)
        vu = torch.zeros_like(u_cur)
        damping = 0.68
        for _ in range(max(1, int(n_substeps))):
            p_v = p_cur.detach().requires_grad_(True)
            r_v = r6_cur.detach().requires_grad_(True)
            u_v = u_cur.detach().requires_grad_(True)
            st = skel_hand.forward_skeleton(p_v, rot6d_to_mat(r_v), skel_hand.kin.u_to_q_hand(u_v))
            loss = compute_grabability_energy(
                st, obj, skel_hand, field_type=field_type, decay_lambda=decay_lambda,
                preset_name=preset_name, weights=base_w, q_rest=q_rest,
            )["total"].sum()
            gp, gr, gu = torch.autograd.grad(loss, [p_v, r_v, u_v])
            fp = -gp / (torch.linalg.norm(gp, dim=-1, keepdim=True) + 0.5)
            fr = -gr / (torch.linalg.norm(gr, dim=-1, keepdim=True) + 0.5)
            fu = -gu / (torch.linalg.norm(gu, dim=-1, keepdim=True) + 0.5)
            with torch.no_grad():
                vp = damping * vp + (1.0 - damping) * 0.0055 * fp
                vr = damping * vr + (1.0 - damping) * 0.028 * fr
                vu = damping * vu + (1.0 - damping) * 0.16 * fu
                p_cur = p_cur + vp
                r6_cur = r6_cur + vr
                u_cur = (u_cur + vu).clamp(-7.5, 7.5)
    else:
        p_v = p_cur.detach().clone().requires_grad_(True)
        r_v = r6_cur.detach().clone().requires_grad_(True)
        u_v = u_cur.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam(
            [
                {"params": [p_v], "lr": 0.0055},
                {"params": [r_v], "lr": 0.022},
                {"params": [u_v], "lr": 0.10},
            ]
        )
        for _ in range(max(1, int(n_substeps))):
            opt.zero_grad()
            st = skel_hand.forward_skeleton(p_v, rot6d_to_mat(r_v), skel_hand.kin.u_to_q_hand(u_v))
            loss = compute_grabability_energy(
                st, obj, skel_hand, field_type=field_type, decay_lambda=decay_lambda,
                preset_name=preset_name, weights=base_w, q_rest=q_rest,
            )["total"].sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_v, r_v, u_v], max_norm=25.0)
            opt.step()
        p_cur, r6_cur, u_cur = p_v.detach(), r_v.detach(), u_v.detach()

    with torch.no_grad():
        return _snapshot_frame(
            p_cur, rot6d_to_mat(r6_cur), skel_hand.kin.u_to_q_hand(u_cur),
            obj, skel_hand, field_type, decay_lambda, preset_name, run_lift_test=True,
        )
