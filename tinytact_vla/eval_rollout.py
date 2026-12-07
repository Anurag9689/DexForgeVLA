#!/usr/bin/env python3
"""
Local Verification, Diagnostics & Closed-Loop MuJoCo Rollout Runner for TinyTactVLA.

Validates:
  1. Stage 2 FSQ-LAM codebook utilization & per-level entropy (detects codebook collapse early)
  2. Stage 3 TinyTactVLA 25-DoF tracking MAE (pure RGB+Language vs Dual-Cam+Proprio)
  3. Auxiliary Tactile Distillation contact-detection accuracy from RGB pixels alone
  4. Real closed-loop MuJoCo 25-DoF rollout (headless, --viewer 3D window, or --save_video MP4)

Usage:
  python -m tinytact_vla.eval_rollout --policy_ckpt checkpoints/tinytact_policy_poc.pt --lam_ckpt checkpoints/tinytact_lam_poc.pt --diagnose
  python -m tinytact_vla.eval_rollout --policy_ckpt checkpoints/tinytact_policy_poc.pt --pure_rgb --rollout_steps 80 --save_video evaluation/tinytact_poc_rollout.mp4
  python -m tinytact_vla.eval_rollout --policy_ckpt checkpoints/tinytact_policy_poc.pt --viewer
"""

import os

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import argparse
import time
from typing import Dict, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from mujoco_interface import MuJoCoInterface
from tactile import TactileSafetyShield
from tactile.head_camera_controller import ActiveHeadCameraController
from teleop import HEAD_CAM_ACT_LOWER, HEAD_CAM_ACT_UPPER, load_initial_actuators
from tinytact_vla import MotionWeightedFSQ_LAM, PerceiverResampler, TinyTactVLA
from tinytact_vla.datasets import MuJoCoTactile25DDataset, SyntheticVideoClipDataset
from tinytact_vla.encoders import crop_center_fovea_numpy


def _prepare_policy_inputs(policy: TinyTactVLA, head_img: np.ndarray, wrist_img: np.ndarray, qpos_28d: np.ndarray, pure_rgb: bool, device: torch.device):
    cfg = policy.cfg
    h_hw = getattr(cfg, "head_global_size", (cfg.img_size, cfg.img_size))
    h_resized = cv2.resize(head_img, (int(h_hw[1]), int(h_hw[0])), interpolation=cv2.INTER_AREA)
    h_t = torch.from_numpy(h_resized.transpose(2, 0, 1)).float().div_(255.0).unsqueeze(0).to(device)
    fov_t = None
    if getattr(cfg, "use_head_fovea", False):
        fov_img = crop_center_fovea_numpy(
            head_img, crop_ratio=float(getattr(cfg, "fovea_crop_ratio", 0.5)), out_size=cfg.img_size
        )
        fov_t = torch.from_numpy(fov_img.transpose(2, 0, 1)).float().div_(255.0).unsqueeze(0).to(device)
    if pure_rgb:
        w_t, q_t, hq_t = None, None, None
    else:
        w_resized = cv2.resize(wrist_img, (cfg.img_size, cfg.img_size), interpolation=cv2.INTER_AREA)
        w_t = torch.from_numpy(w_resized.transpose(2, 0, 1)).float().div_(255.0).unsqueeze(0).to(device)
        q_dim = int(cfg.action_dim)
        q_vec = qpos_28d[:q_dim] if qpos_28d.shape[0] >= q_dim else np.pad(qpos_28d, (0, q_dim - qpos_28d.shape[0]))
        q_t = torch.from_numpy(q_vec.astype(np.float32)).unsqueeze(0).to(device)
        hq_t = torch.from_numpy(qpos_28d[25:28].astype(np.float32)).unsqueeze(0).to(device) if q_dim >= 28 else None
    return h_t, fov_t, w_t, q_t, hq_t


def _stitch_eval_video_frame(h_bgr: np.ndarray, w_bgr: np.ndarray, pred_gaze_uv=None) -> np.ndarray:
    h_out = h_bgr.copy()
    if pred_gaze_uv is not None:
        hh, hw = h_out.shape[:2]
        gx = int(np.clip(round(float(pred_gaze_uv[0]) * hw), 0, hw - 1))
        gy = int(np.clip(round(float(pred_gaze_uv[1]) * hh), 0, hh - 1))
        cv2.drawMarker(h_out, (gx, gy), (0, 220, 255), cv2.MARKER_CROSS, 24, 2)
    target_h = int(w_bgr.shape[0])
    if h_out.shape[0] != target_h:
        target_w = max(1, int(round(h_out.shape[1] * target_h / max(1, h_out.shape[0]))))
        h_out = cv2.resize(h_out, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return np.hstack([h_out, w_bgr])


@torch.no_grad()
def run_diagnostics(
    policy: TinyTactVLA,
    dataset: MuJoCoTactile25DDataset,
    lam_ckpt_path: Optional[str] = None,
    max_samples: int = 128,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    """Computes quantitative PoC health metrics: FSQ utilization, 25D MAE, and RGB-to-tactile contact F1."""
    policy.eval()
    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

    lam = None
    lam_perceiver = None
    if lam_ckpt_path and os.path.exists(lam_ckpt_path):
        lckpt = torch.load(lam_ckpt_path, map_location=device, weights_only=False)
        cfg = policy.cfg
        lam_perceiver = PerceiverResampler(
            in_dim=policy.vision_backbone.out_dim,
            d_model=cfg.d_model,
            num_latents=cfg.num_perceiver_tokens,
            num_layers=cfg.perceiver_layers,
            n_head=cfg.perceiver_heads,
            dropout=cfg.dropout,
        ).to(device).eval()
        lam_perceiver.load_state_dict(lckpt["perceiver"], strict=False)
        lam = MotionWeightedFSQ_LAM(
            d_model=cfg.d_model,
            num_tokens=cfg.num_perceiver_tokens,
            fsq_levels=cfg.fsq_levels,
            num_layers=cfg.lam_layers,
            n_head=cfg.lam_heads,
            action_dim=cfg.action_dim,
            num_tactile_zones=cfg.num_tactile_zones,
            tactile_feat_dim=cfg.tactile_zone_feat_dim,
        ).to(device).eval()
        lam.load_state_dict(lckpt["lam"], strict=False)

    all_codes = []
    mae_full_list = []
    mae_pure_rgb_list = []
    gt_dq_list = []
    pred_dq_list = []
    contact_tp = contact_fp = contact_fn = contact_tn = 0
    n_seen = 0

    for batch in loader:
        if n_seen >= max_samples:
            break
        rgb_prev = batch["rgb_prev"].to(device)
        rgb_curr = batch["rgb_curr"].to(device)
        rgb_next = batch["rgb_next"].to(device)
        wrist_rgb = batch["wrist_rgb"].to(device)
        fovea_rgb = batch["head_fovea_rgb"].to(device) if "head_fovea_rgb" in batch else None
        hq_curr = batch["head_qpos_3d"].to(device) if "head_qpos_3d" in batch else None
        hd_delta = batch["head_delta_3d"].to(device) if "head_delta_3d" in batch else None
        has_hd = batch["has_head_delta"].to(device) if "has_head_delta" in batch else None
        q_dim = int(policy.cfg.action_dim)
        q_curr = (batch["qpos_28d"] if (q_dim >= 28 and "qpos_28d" in batch) else batch["qpos_25d"]).to(device)
        gt_chunk = (batch["action_chunk_28d"] if (q_dim >= 28 and "action_chunk_28d" in batch) else batch["action_chunk_25d"]).to(device)
        tac_gt = batch["tactile_zones"].to(device)
        tasks = list(batch["task_text"])

        if lam is not None and lam_perceiver is not None:
            p_prev = policy.vision_backbone(rgb_prev)
            p_curr = policy.vision_backbone(rgb_curr)
            p_next = policy.vision_backbone(rgb_next)
            z_prev = lam_perceiver(p_prev)
            z_curr = lam_perceiver(p_curr)
            z_next = lam_perceiver(p_next)
            _, _, code_ids = lam.encode_latent_action(
                z_curr,
                z_next,
                z_prev=z_prev,
                p_curr_dino=p_curr,
                p_next_dino=p_next,
                p_prev_dino=p_prev,
                head_delta_3d=hd_delta,
                has_head_delta=has_hd,
            )
            all_codes.append(code_ids.cpu().numpy())

        # 1. Full RGB + Fovea + Wrist + Proprio prediction (NO tactile input!)
        pred_full = policy.predict_action_28d(
            rgb_curr, tasks, wrist_rgb=wrist_rgb, qpos_28d=q_curr, head_fovea_rgb=fovea_rgb, head_qpos_3d=hq_curr
        )
        mae_full_list.append((pred_full - gt_chunk).abs().mean().item())
        gt_dq_list.append((gt_chunk[:, 1:, :7] - gt_chunk[:, :-1, :7]).abs().mean().item())
        pred_dq_list.append((pred_full[:, 1:, :7] - pred_full[:, :-1, :7]).abs().mean().item())

        # 2. Pure Monocular RGB + Language prediction (NO wrist, NO proprio, NO tactile!)
        pred_pure = policy.predict_action_28d(rgb_curr, tasks, wrist_rgb=None, qpos_28d=None, head_fovea_rgb=fovea_rgb)
        mae_pure_rgb_list.append((pred_pure - gt_chunk).abs().mean().item())

        # 3. Auxiliary Tactile Contact Prediction from RGB pixels alone
        _, cls_h, _, _ = policy.encode_observations(
            head_rgb=rgb_curr, lang_input=tasks, wrist_rgb=wrist_rgb, qpos_25d=None, head_fovea_rgb=fovea_rgb, apply_proprio_dropout=False
        )
        aux_pred = policy.aux_tactile_head(cls_h)
        # Convert predicted log1p normal forces on hand zones 0..19 back to contact binary (> 0.15 N -> log1p(0.15) ~ 0.14)
        pred_contact = (aux_pred["tactile_zones"][:, :20, 3].max(dim=-1).values > 0.14).cpu().numpy()
        gt_contact = (tac_gt[:, :20, 3].max(dim=-1).values > 0.15).cpu().numpy()

        contact_tp += int(np.sum(pred_contact & gt_contact))
        contact_fp += int(np.sum(pred_contact & ~gt_contact))
        contact_fn += int(np.sum(~pred_contact & gt_contact))
        contact_tn += int(np.sum(~pred_contact & ~gt_contact))
        n_seen += rgb_curr.shape[0]

    # Also test FSQ code diversity on synthetic video clips if LAM is loaded
    synth_codes = []
    if lam is not None and lam_perceiver is not None:
        s_ds = SyntheticVideoClipDataset(num_samples=64, img_size=policy.cfg.img_size)
        for batch in DataLoader(s_ds, batch_size=16):
            p_p = policy.vision_backbone(batch["rgb_prev"].to(device))
            p_c = policy.vision_backbone(batch["rgb_curr"].to(device))
            p_n = policy.vision_backbone(batch["rgb_next"].to(device))
            z_p = lam_perceiver(p_p)
            z_c = lam_perceiver(p_c)
            z_n = lam_perceiver(p_n)
            _, _, cids = lam.encode_latent_action(z_c, z_n, z_prev=z_p, p_curr_dino=p_c, p_next_dino=p_n, p_prev_dino=p_p)
            synth_codes.append(cids.cpu().numpy())

    metrics = {
        "samples_evaluated": float(n_seen),
        "mae_25d_dualcam_proprio_rad": float(np.mean(mae_full_list)) if mae_full_list else 0.0,
        "mae_25d_pure_rgb_rad": float(np.mean(mae_pure_rgb_list)) if mae_pure_rgb_list else 0.0,
        "gt_arm_step_dq_rad": float(np.mean(gt_dq_list)) if gt_dq_list else 0.0,
        "pred_arm_step_dq_rad": float(np.mean(pred_dq_list)) if pred_dq_list else 0.0,
        "rgb_contact_acc": float((contact_tp + contact_tn) / max(1, contact_tp + contact_tn + contact_fp + contact_fn)),
        "rgb_contact_f1": float((2 * contact_tp) / max(1, 2 * contact_tp + contact_fp + contact_fn)),
        "mj_unique_fsq_codes": float(len(np.unique(np.concatenate(all_codes)))) if all_codes else 0.0,
        "video_unique_fsq_codes": float(len(np.unique(np.concatenate(synth_codes)))) if synth_codes else 0.0,
    }
    print("\n================ TinyTactVLA Local PoC Diagnostics ================")
    print(f"  Samples Evaluated              : {int(metrics['samples_evaluated'])}")
    print(f"  FSQ Unique Codes (MuJoCo)      : {int(metrics['mj_unique_fsq_codes'])} / 1000")
    print(f"  FSQ Unique Codes (Video Clips) : {int(metrics['video_unique_fsq_codes'])} / 1000")
    print(f"  25-DoF Action MAE (Dual+Prop)  : {metrics['mae_25d_dualcam_proprio_rad']:.4f} rad")
    print(f"  25-DoF Action MAE (Pure RGB)   : {metrics['mae_25d_pure_rgb_rad']:.4f} rad")
    print(
        f"  Chunk Smoothness |dq| (Arm)    : Pred={metrics['pred_arm_step_dq_rad']:.4f} rad "
        f"(GT={metrics['gt_arm_step_dq_rad']:.4f} rad)"
    )
    print(f"  RGB-Only Contact Detection Acc : {metrics['rgb_contact_acc']*100:.1f}% (F1={metrics['rgb_contact_f1']:.3f})")
    print("===================================================================\n")
    return metrics


@torch.no_grad()
def run_closed_loop_rollout(
    policy: TinyTactVLA,
    xml_path: str = "franka_shadow_scene.xml",
    task_text: str = "reach, grasp and lift the soda can",
    rollout_steps: int = 92,
    replan_horizon: int = 8,
    pure_rgb: bool = False,
    use_shield: bool = True,
    show_viewer: bool = False,
    save_video: Optional[str] = None,
    init_mode: str = "teleop",
    exec_mode: str = "chunk",
    eval_episodes: int = 1,
    eval_seed: int = 999,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    """Executes closed-loop 25-DoF receding-horizon rollout(s) in MuJoCo using ONLY RGB + Language (+ optional proprio)."""
    import mujoco
    import mujoco.viewer
    from tactile.grasp_demo_collector import reset_scene_for_grasp
    from training.procedural_grasp_planner import ProceduralGraspPlanner

    policy.eval()
    rng = np.random.default_rng(eval_seed)
    sim = MuJoCoInterface(xml_path=xml_path, soda_pos=[0.24, 0.0], chips_pos=[0.28, -0.18])
    planner = ProceduralGraspPlanner(sim.model) if init_mode == "grasp_home" else None
    loaded = load_initial_actuators("config/teleop_init_pose.yaml")
    init_arm = loaded[0] if loaded is not None else np.array([-0.5461, 1.4170, 0.7140, -2.1414, 2.7773, 1.4855, -2.0821])

    shield = TactileSafetyShield()
    head_ctrl = ActiveHeadCameraController()
    is_28d_policy = int(policy.cfg.action_dim) >= 28
    infer_latencies_ms = []
    video_frames = []
    ep_successes = 0
    ep_lifts_cm = []
    ep_peak_lifts_cm = []
    ep_disps_cm = []
    total_dangerous_self_cols = 0
    total_shield_triggers = 0
    total_contact_steps = 0
    global_max_hand_force = 0.0
    step_dq_arm_list = []

    viewer_ctx = None
    viewer = None
    try:
        if show_viewer:
            viewer_ctx = mujoco.viewer.launch_passive(sim.model, sim.data)
            viewer = viewer_ctx.__enter__()

        for ep_idx in range(max(1, int(eval_episodes))):
            if init_mode == "grasp_home" and planner is not None:
                # Sample held-out tabletop positions from the same reachable workspace (different RNG seed!)
                if eval_episodes == 1:
                    soda_xy = (0.235, 0.030)
                    chips_xy = (0.265, -0.195)
                else:
                    soda_xy = (
                        round(float(rng.uniform(0.195, 0.275)), 3),
                        round(float(rng.uniform(-0.07, 0.13)), 3),
                    )
                    chips_xy = (
                        round(float(rng.uniform(0.22, 0.30)), 3),
                        round(float(rng.uniform(-0.24, -0.16)), 3),
                    )
                reset_scene_for_grasp(sim, planner, soda_xy, chips_xy, arm_jitter=None)
            else:
                soda_xy = (0.24, 0.0)
                with sim.data_lock:
                    sim.data.qpos[sim.arm_joint_ids] = init_arm
                    sim.data.ctrl[sim.arm_actuator_ids] = init_arm
                    sim.data.ctrl[sim.hand_actuator_ids] = 0.0
                    sim.data.qvel[:] = 0.0
                    mujoco.mj_forward(sim.model, sim.data)
                    for _ in range(25):
                        mujoco.mj_step(sim.model, sim.data)

            q28_init, _ = sim.get_full_28d_state()
            q25_init = q28_init[:25]
            shield.reset(q25_init)
            head_ctrl.reset(q28_init[25:28])
            soda_init_pos = sim.get_body_pos("soda_can").copy()
            soda_peak_z = float(soda_init_pos[2])

            replan_every = max(1, int(replan_horizon)) if exec_mode == "chunk" else max(1, min(int(replan_horizon), 4))
            chunk_history = []  # List of (start_step, chunk_np)
            smoothed_cmd = q28_init.copy() if is_28d_policy else q25_init.copy()
            prev_cmd_arm = q25_init[:7].copy()
            ep_sc = 0
            ep_max_f = 0.0
            last_gaze_uv = None

            for step in range(rollout_steps):
                if viewer is not None and not viewer.is_running():
                    break

                head_img = sim.get_camera_image("head_camera", blocking=True)
                wrist_img = sim.get_camera_image("wrist_camera", blocking=True)
                q28, _ = sim.get_full_28d_state()
                q25 = q28[:25]
                tac_obs = sim.get_structured_tactile()

                if tac_obs.self_collision["has_dangerous_self_collision"]:
                    total_dangerous_self_cols += 1
                    ep_sc += 1
                if tac_obs.total_hand_normal_force > 0.15:
                    total_contact_steps += 1
                ep_max_f = max(ep_max_f, float(tac_obs.total_hand_normal_force))
                global_max_hand_force = max(global_max_hand_force, ep_max_f)

                if step % replan_every == 0 or not chunk_history:
                    h_t, fov_t, w_t, q_t, hq_t = _prepare_policy_inputs(policy, head_img, wrist_img, q28, pure_rgb, device)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    pred_chunk = policy.predict_action_28d(
                        h_t, [task_text], wrist_rgb=w_t, qpos_28d=q_t, head_fovea_rgb=fov_t, head_qpos_3d=hq_t
                    )
                    if getattr(policy, "aux_gaze_head", None) is not None:
                        _, cls_g, _, _ = policy.encode_observations(
                            h_t, [task_text], wrist_rgb=w_t, qpos_25d=q_t, head_fovea_rgb=fov_t, head_qpos_3d=hq_t, apply_proprio_dropout=False
                        )
                        gaze_pred = policy.aux_gaze_head(cls_g)
                        last_gaze_uv = gaze_pred["hand_uv"][0].detach().cpu().numpy()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    infer_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    chunk_history.append((step, pred_chunk[0].cpu().numpy()))
                    chunk_history = [(s0, ch) for (s0, ch) in chunk_history if step - s0 < len(ch)]

                # Exponentially weighted temporal ensemble across active overlapping chunks
                preds_now = []
                weights_now = []
                for s0, ch in chunk_history:
                    offset = step - s0
                    if 0 <= offset < len(ch):
                        preds_now.append(ch[offset])
                        weights_now.append(float(np.exp(-0.35 * offset)))
                if exec_mode == "chunk":
                    s0, ch = chunk_history[-1]
                    cmd_nd = ch[min(step - s0, len(ch) - 1)].copy()
                    smoothed_cmd = cmd_nd.copy()
                else:
                    w_arr = np.asarray(weights_now, dtype=np.float64)
                    w_arr /= np.sum(w_arr)
                    ens_cmd = np.sum([w * p for w, p in zip(w_arr, preds_now)], axis=0)
                    smoothed_cmd = 0.30 * smoothed_cmd + 0.70 * ens_cmd
                    cmd_nd = smoothed_cmd.copy()

                cmd_25d = cmd_nd[:25].copy()
                if use_shield:
                    cmd_25d, triggered, _ = shield.filter_action(cmd_25d, q25, tac_obs)
                    if triggered:
                        total_shield_triggers += 1

                if is_28d_policy and cmd_nd.shape[0] >= 28:
                    cmd_head = np.clip(cmd_nd[25:28], HEAD_CAM_ACT_LOWER, HEAD_CAM_ACT_UPPER)
                elif getattr(sim, "has_head_gimbal", False):
                    with sim.data_lock:
                        cmd_head = head_ctrl.compute_action(
                            sim.model, sim.data, target_obj_pos=sim.get_body_pos("soda_can"), carrying=False, dt=0.024
                        )
                else:
                    cmd_head = None

                step_dq_arm_list.append(float(np.mean(np.abs(cmd_25d[:7] - prev_cmd_arm))))
                prev_cmd_arm = cmd_25d[:7].copy()

                with sim.data_lock:
                    sim.apply_action(cmd_25d[:7], cmd_25d[7:], infer_enabled=True, head_action_3d=cmd_head)
                    for _ in range(12):
                        sim.step()

                soda_now = sim.get_body_pos("soda_can")
                soda_peak_z = max(soda_peak_z, float(soda_now[2]))
                lift_now_cm = (float(soda_now[2]) - float(soda_init_pos[2])) * 100.0

                if viewer is not None:
                    viewer.sync()
                    time.sleep(0.02)

                if save_video:
                    h_bgr = cv2.cvtColor(head_img, cv2.COLOR_RGB2BGR)
                    w_bgr = cv2.cvtColor(wrist_img, cv2.COLOR_RGB2BGR)
                    mode_lbl = "PURE RGB+LANG" if pure_rgb else "RGB+WRIST+PROPRIO (0 TACTILE)"
                    cv2.putText(
                        h_bgr,
                        f"Ep {ep_idx+1}/{eval_episodes} [{mode_lbl}] t={step}",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (40, 240, 120),
                        2,
                    )
                    lift_col = (50, 255, 100) if lift_now_cm >= 8.0 else (100, 230, 255)
                    lift_tag = " [LIFTED!]" if lift_now_cm >= 8.0 else ""
                    cv2.putText(
                        w_bgr,
                        f"Lift:{lift_now_cm:+.1f}cm{lift_tag}  HandF:{tac_obs.total_hand_normal_force:.1f}N  SC:{ep_sc}",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        lift_col,
                        2,
                    )
                    video_frames.append(_stitch_eval_video_frame(h_bgr, w_bgr, pred_gaze_uv=last_gaze_uv))

            soda_final = sim.get_body_pos("soda_can")
            soda_disp_cm = float(np.linalg.norm(soda_final - soda_init_pos)) * 100.0
            final_lift_cm = float(soda_final[2] - soda_init_pos[2]) * 100.0
            peak_lift_cm = float(soda_peak_z - soda_init_pos[2]) * 100.0
            ep_ok = (final_lift_cm >= 8.0 or peak_lift_cm >= 10.0) and ep_sc == 0
            if ep_ok:
                ep_successes += 1
            ep_lifts_cm.append(final_lift_cm)
            ep_peak_lifts_cm.append(peak_lift_cm)
            ep_disps_cm.append(soda_disp_cm)
            print(
                f"  [Eval Ep {ep_idx+1}/{eval_episodes}] soda={soda_xy} | "
                f"final_lift={final_lift_cm:+.1f}cm | peak_lift={peak_lift_cm:+.1f}cm | "
                f"maxF={ep_max_f:.1f}N | SC={ep_sc} | {'SUCCESS' if ep_ok else 'FAIL'}"
            )
    finally:
        if viewer_ctx is not None:
            viewer_ctx.__exit__(None, None, None)
        sim.close()

    if save_video and video_frames:
        os.makedirs(os.path.dirname(save_video) or ".", exist_ok=True)
        h, w = video_frames[0].shape[:2]
        writer = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
        for fr in video_frames:
            writer.write(fr)
        writer.release()
        print(f"[Rollout] Saved MP4 video -> {save_video}")

    n_eps = max(1, int(eval_episodes))
    stats = {
        "eval_episodes": float(n_eps),
        "grasp_success_rate": float(ep_successes / n_eps),
        "grasp_successes": float(ep_successes),
        "mean_final_lift_cm": float(np.mean(ep_lifts_cm)) if ep_lifts_cm else 0.0,
        "mean_peak_lift_cm": float(np.mean(ep_peak_lifts_cm)) if ep_peak_lifts_cm else 0.0,
        "mean_arm_step_dq_rad": float(np.mean(step_dq_arm_list)) if step_dq_arm_list else 0.0,
        "mean_infer_ms": float(np.mean(infer_latencies_ms)) if infer_latencies_ms else 0.0,
        "contact_steps": float(total_contact_steps),
        "max_hand_force_N": float(global_max_hand_force),
        "dangerous_self_collisions": float(total_dangerous_self_cols),
        "shield_triggers": float(total_shield_triggers),
        "soda_displacement_m": float(np.mean(ep_disps_cm) / 100.0) if ep_disps_cm else 0.0,
    }
    print("\n================ Closed-Loop MuJoCo Rollout Stats ================")
    print(f"  Mode                     : {'PURE RGB + LANGUAGE' if pure_rgb else 'RGB + WRIST + PROPRIO (ZERO TACTILE INPUT)'}")
    print(f"  Grasp & Lift Success     : {int(stats['grasp_successes'])}/{n_eps} ({stats['grasp_success_rate']*100:.1f}%)")
    print(f"  Mean Lift Height         : final={stats['mean_final_lift_cm']:+.1f} cm | peak={stats['mean_peak_lift_cm']:+.1f} cm")
    print(f"  Closed-Loop Smooth |dq|  : {stats['mean_arm_step_dq_rad']:.4f} rad/step (Arm)")
    print(f"  Mean Policy Latency      : {stats['mean_infer_ms']:.1f} ms / 16-step 25D chunk")
    print(f"  Hand Contact Steps       : {int(stats['contact_steps'])}/{rollout_steps * n_eps} (max {stats['max_hand_force_N']:.2f} N)")
    print(f"  Dangerous Self-Collisions: {int(stats['dangerous_self_collisions'])} (shield triggers: {int(stats['shield_triggers'])})")
    print("==================================================================\n")
    return stats


@torch.no_grad()
def run_multitask_procedural_eval(
    policy: TinyTactVLA,
    xml_path: str = "franka_shadow_scene.xml",
    eval_episodes: int = 12,
    rollout_steps: int = 96,
    replan_horizon: int = 8,
    pure_rgb: bool = True,
    use_shield: bool = True,
    save_video: Optional[str] = None,
    eval_seed: int = 2026,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    """Benchmarks TinyTactVLA across unseen procedural objects + clutter + 3 language skills."""
    from tactile.multitask_demo_collector import _human_readable_obj, _reset_arm_hand
    from training.procedural_grasp_planner import ProceduralGraspPlanner
    from training.procedural_objects import ProceduralObjectGenerator
    from training.procedural_scene_injector import ProceduralSceneInjector

    policy.eval()
    rng = np.random.default_rng(eval_seed)
    obj_gen = ProceduralObjectGenerator(rng_seed=eval_seed)
    injector = ProceduralSceneInjector(base_xml_path=xml_path, obj_gen=obj_gen, rng_seed=eval_seed)
    shield = TactileSafetyShield()
    head_ctrl = ActiveHeadCameraController()
    is_28d_policy = int(policy.cfg.action_dim) >= 28
    skills = ["pick_lift", "pick_place_bin", "push_slide"]

    video_frames = []
    successes = 0
    per_skill_ok = {s: 0 for s in skills}
    per_skill_tot = {s: 0 for s in skills}
    total_sc = 0
    latencies_ms = []

    for ep_idx in range(max(1, int(eval_episodes))):
        skill = skills[ep_idx % len(skills)]
        per_skill_tot[skill] += 1
        sim, target_obj, _, _ = injector.create_sim_interface(target_object=None, num_clutter=1, settle_steps=50)
        planner = ProceduralGraspPlanner(sim.model)
        obj_desc = _human_readable_obj(target_obj)
        if skill == "pick_lift":
            task_text = f"pick up and lift the {obj_desc}"
        elif skill == "pick_place_bin":
            task_text = f"pick up the {obj_desc} and place it in the bin"
        else:
            push_dir = "left" if ep_idx % 2 == 0 else "right"
            task_text = f"push the {obj_desc} to the {push_dir}"

        try:
            _, hand_pre_18d, _, _ = planner.select_grasp_strategy(target_obj)
            _reset_arm_hand(sim, planner.FRANKA_HOME.copy(), hand_pre_18d.copy())
            q28_init, _ = sim.get_full_28d_state()
            q25_init = q28_init[:25]
            shield.reset(q25_init)
            head_ctrl.reset(q28_init[25:28])
            obj_init_pos = sim.get_body_pos(target_obj.name).copy()
            obj_peak_z = float(obj_init_pos[2])

            ep_sc = 0
            ep_max_f = 0.0
            active_chunk = None
            chunk_start = 0
            last_gaze_uv = None

            for step in range(rollout_steps):
                head_img = sim.get_camera_image("head_camera", blocking=True)
                wrist_img = sim.get_camera_image("wrist_camera", blocking=True)
                q28, _ = sim.get_full_28d_state()
                q25 = q28[:25]
                tac_obs = sim.get_structured_tactile()
                if tac_obs.self_collision["has_dangerous_self_collision"]:
                    ep_sc += 1
                    total_sc += 1
                ep_max_f = max(ep_max_f, float(tac_obs.total_hand_normal_force))

                if active_chunk is None or (step - chunk_start) >= max(1, int(replan_horizon)):
                    h_t, fov_t, w_t, q_t, hq_t = _prepare_policy_inputs(policy, head_img, wrist_img, q28, pure_rgb, device)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    pred = policy.predict_action_28d(
                        h_t, [task_text], wrist_rgb=w_t, qpos_28d=q_t, head_fovea_rgb=fov_t, head_qpos_3d=hq_t
                    )
                    if getattr(policy, "aux_gaze_head", None) is not None:
                        _, cls_g, _, _ = policy.encode_observations(
                            h_t, [task_text], wrist_rgb=w_t, qpos_25d=q_t, head_fovea_rgb=fov_t, head_qpos_3d=hq_t, apply_proprio_dropout=False
                        )
                        last_gaze_uv = policy.aux_gaze_head(cls_g)["hand_uv"][0].detach().cpu().numpy()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    active_chunk = pred[0].cpu().numpy()
                    chunk_start = step

                cmd_nd = active_chunk[min(step - chunk_start, len(active_chunk) - 1)].copy()
                cmd_25d = cmd_nd[:25].copy()
                if use_shield:
                    cmd_25d, _, _ = shield.filter_action(cmd_25d, q25, tac_obs)

                if is_28d_policy and cmd_nd.shape[0] >= 28:
                    cmd_head = np.clip(cmd_nd[25:28], HEAD_CAM_ACT_LOWER, HEAD_CAM_ACT_UPPER)
                elif getattr(sim, "has_head_gimbal", False):
                    with sim.data_lock:
                        cmd_head = head_ctrl.compute_action(
                            sim.model, sim.data, target_obj_pos=sim.get_body_pos(target_obj.name), carrying=False, dt=0.024
                        )
                else:
                    cmd_head = None

                with sim.data_lock:
                    sim.apply_action(cmd_25d[:7], cmd_25d[7:], infer_enabled=True, head_action_3d=cmd_head)
                    for _ in range(12):
                        sim.step()

                obj_now = sim.get_body_pos(target_obj.name)
                obj_peak_z = max(obj_peak_z, float(obj_now[2]))

                if save_video:
                    h_bgr = cv2.cvtColor(head_img, cv2.COLOR_RGB2BGR)
                    w_bgr = cv2.cvtColor(wrist_img, cv2.COLOR_RGB2BGR)
                    mode_lbl = "PURE RGB" if pure_rgb else "DUAL+PROP"
                    cv2.putText(
                        h_bgr,
                        f"Ep {ep_idx+1}/{eval_episodes} [{mode_lbl}] {task_text[:44]}",
                        (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (40, 240, 120),
                        2,
                    )
                    lift_cm = (float(obj_now[2]) - float(obj_init_pos[2])) * 100.0
                    cv2.putText(
                        w_bgr,
                        f"Skill:{skill} Lift:{lift_cm:+.1f}cm F:{tac_obs.total_hand_normal_force:.1f}N SC:{ep_sc}",
                        (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (100, 230, 255),
                        2,
                    )
                    video_frames.append(_stitch_eval_video_frame(h_bgr, w_bgr, pred_gaze_uv=last_gaze_uv))

            obj_final = sim.get_body_pos(target_obj.name)
            lift_m = float(obj_final[2] - obj_init_pos[2])
            peak_m = float(obj_peak_z - obj_init_pos[2])
            xy_m = float(np.linalg.norm(obj_final[:2] - obj_init_pos[:2]))
            dx_bin = float(obj_final[0] - obj_init_pos[0])
            if skill == "pick_lift":
                ok = (lift_m >= 0.075 or peak_m >= 0.095) and ep_sc == 0
            elif skill == "pick_place_bin":
                ok = peak_m >= 0.075 and dx_bin <= -0.08 and ep_sc == 0
            else:
                ok = xy_m >= 0.055 and ep_sc == 0
            if ok:
                successes += 1
                per_skill_ok[skill] += 1
            print(
                f"  [MultiTask Ep {ep_idx+1:2d}/{eval_episodes}] {skill:14s} | '{task_text}' | "
                f"lift={lift_m*100:+.1f}cm peak={peak_m*100:+.1f}cm xy={xy_m*100:.1f}cm F={ep_max_f:.1f}N SC={ep_sc} | "
                f"{'SUCCESS' if ok else 'FAIL'}"
            )
        finally:
            sim.close()

    if save_video and video_frames:
        os.makedirs(os.path.dirname(save_video) or ".", exist_ok=True)
        h, w = video_frames[0].shape[:2]
        writer = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
        for fr in video_frames:
            writer.write(fr)
        writer.release()
        print(f"[MultiTaskEval] Saved MP4 video -> {save_video}")

    rate = successes / max(1, int(eval_episodes))
    print("\n============= Multi-Object Procedural Eval Summary =============")
    print(f"  Overall Success : {successes}/{eval_episodes} ({rate*100:.1f}%)")
    for s in skills:
        print(f"    - {s:14s}: {per_skill_ok[s]}/{per_skill_tot[s]}")
    print(f"  Mean Latency    : {float(np.mean(latencies_ms)) if latencies_ms else 0.0:.1f} ms")
    print(f"  Dangerous SC    : {total_sc}")
    print("================================================================\n")
    return {"success_rate": float(rate), "successes": float(successes), "dangerous_sc": float(total_sc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyTactVLA Local PoC Diagnostics & Closed-Loop Rollout")
    parser.add_argument("--policy_ckpt", type=str, required=True)
    parser.add_argument("--lam_ckpt", type=str, default=None)
    parser.add_argument("--data_dirs", type=str, nargs="+", default=["data/self_awareness_dataset"])
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--rollout_steps", type=int, default=92)
    parser.add_argument("--eval_episodes", type=int, default=1)
    parser.add_argument("--eval_seed", type=int, default=999)
    parser.add_argument("--init_mode", type=str, default="teleop", choices=["teleop", "grasp_home"])
    parser.add_argument("--exec_mode", type=str, default="chunk", choices=["chunk", "ensemble"])
    parser.add_argument("--eval_multitask", action="store_true", help="Run unseen procedural multi-object multi-skill eval")
    parser.add_argument("--pure_rgb", action="store_true", help="Drop wrist cam & proprioception (pure monocular RGB+Lang)")
    parser.add_argument("--no_shield", action="store_true", help="Disable TactileSafetyShield to test raw policy safety")
    parser.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo 3D viewer")
    parser.add_argument("--save_video", type=str, default=None)
    parser.add_argument("--task", type=str, default="reach, grasp and lift the soda can")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.policy_ckpt, map_location=dev, weights_only=False)
    policy = TinyTactVLA(ckpt["cfg"]).to(dev).eval()
    policy.load_state_dict(ckpt["policy"])

    if args.diagnose:
        ds = MuJoCoTactile25DDataset(
            args.data_dirs,
            img_size=policy.cfg.img_size,
            action_horizon=policy.cfg.action_horizon,
            head_global_size=getattr(policy.cfg, "head_global_size", (policy.cfg.img_size, policy.cfg.img_size)),
            fovea_crop_ratio=float(getattr(policy.cfg, "fovea_crop_ratio", 0.5)),
            action_dim=int(policy.cfg.action_dim),
        )
        run_diagnostics(policy, ds, lam_ckpt_path=args.lam_ckpt, device=dev)

    if args.eval_multitask:
        run_multitask_procedural_eval(
            policy=policy,
            eval_episodes=args.eval_episodes,
            rollout_steps=args.rollout_steps,
            pure_rgb=args.pure_rgb,
            use_shield=not args.no_shield,
            save_video=args.save_video,
            eval_seed=args.eval_seed,
            device=dev,
        )
    elif args.rollout_steps > 0:
        run_closed_loop_rollout(
            policy=policy,
            task_text=args.task,
            rollout_steps=args.rollout_steps,
            pure_rgb=args.pure_rgb,
            use_shield=not args.no_shield,
            show_viewer=args.viewer,
            save_video=args.save_video,
            init_mode=args.init_mode,
            exec_mode=args.exec_mode,
            eval_episodes=args.eval_episodes,
            eval_seed=args.eval_seed,
            device=dev,
        )


if __name__ == "__main__":
    main()
