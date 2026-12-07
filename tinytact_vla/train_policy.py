#!/usr/bin/env python3
"""
Stage 3 Trainer: 25-DoF Rectified Flow-Matching Student Policy + Privileged Tactile Distillation.

Loads the Stage 2 pretrained Perceiver + FSQ-LAM (frozen LAM generates latent action
prior targets on the fly) and trains the RGB + Language (+ optional Proprio) `TinyTactVLA`
student on 25-DoF MuJoCo episodes with full 28-zone tactile auxiliary supervision.

Usage:
  # Local RTX 3050 Proof-of-Concept:
  python -m tinytact_vla.train_policy --poc --mujoco_dirs data/self_awareness_dataset --steps 40
"""

import argparse
import copy
import os
import time
from typing import Optional

import torch
from torch.utils.data import DataLoader

from tinytact_vla import MotionWeightedFSQ_LAM, PerceiverResampler, TinyTactVLA, TinyTactVLAConfig
from tinytact_vla.datasets import MuJoCoTactile25DDataset


def train_policy(
    cfg: TinyTactVLAConfig,
    dataset: MuJoCoTactile25DDataset,
    steps: int = 100,
    batch_size: int = 8,
    lr: float = 2e-4,
    lam_ckpt_path: Optional[str] = None,
    resume_ckpt_path: Optional[str] = None,
    save_path: str = "checkpoints/tinytact_policy.pt",
    device: Optional[str] = None,
    num_workers: int = 0,
    save_every: int = 0,
) -> dict:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    policy = TinyTactVLA(cfg).to(dev)
    lam: Optional[MotionWeightedFSQ_LAM] = None
    lam_perceiver: Optional[PerceiverResampler] = None

    if lam_ckpt_path and os.path.exists(lam_ckpt_path):
        ckpt = torch.load(lam_ckpt_path, map_location=dev, weights_only=False)
        policy.perceiver.load_state_dict(ckpt["perceiver"], strict=False)
        # Keep a FROZEN copy of Stage 2 perceiver paired with frozen LAM so teacher FSQ codes never drift!
        lam_perceiver = copy.deepcopy(policy.perceiver).eval()
        for p in lam_perceiver.parameters():
            p.requires_grad = False
        lam = MotionWeightedFSQ_LAM(
            d_model=cfg.d_model,
            num_tokens=cfg.num_perceiver_tokens,
            fsq_levels=cfg.fsq_levels,
            num_layers=cfg.lam_layers,
            n_head=cfg.lam_heads,
            action_dim=cfg.action_dim,
            num_tactile_zones=cfg.num_tactile_zones,
            tactile_feat_dim=cfg.tactile_zone_feat_dim,
        ).to(dev)
        lam.load_state_dict(ckpt["lam"], strict=False)
        lam.eval()
        for p in lam.parameters():
            p.requires_grad = False
        print(f"[Policy] Loaded Stage 2 Perceiver + Frozen LAM Teacher from {lam_ckpt_path}")

    if resume_ckpt_path and os.path.exists(resume_ckpt_path):
        rckpt = torch.load(resume_ckpt_path, map_location=dev, weights_only=False)
        policy.load_state_dict(rckpt["policy"], strict=False)
        print(f"[Policy] Resumed student weights from {resume_ckpt_path}")

    pcounts = policy.count_parameters()
    print(f"[Policy] Trainable={pcounts['trainable']:,} | Frozen={pcounts['frozen']:,} | Device={dev}")

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(steps)), eta_min=lr * 0.05
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=max(0, int(num_workers)),
        pin_memory=(dev.type == "cuda"),
        drop_last=False,
    )

    history = {
        "loss": [],
        "flow_loss": [],
        "flow_head_loss": [],
        "prior_loss": [],
        "aux_tactile_loss": [],
        "aux_self_col_loss": [],
        "aux_gaze_loss": [],
    }
    t0 = time.monotonic()
    step = 0
    policy.train()

    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            rgb_prev = batch["rgb_prev"].to(dev, non_blocking=True)
            rgb_curr = batch["rgb_curr"].to(dev, non_blocking=True)
            rgb_next = batch["rgb_next"].to(dev, non_blocking=True)
            wrist_rgb = batch["wrist_rgb"].to(dev, non_blocking=True)
            head_fovea_rgb = batch["head_fovea_rgb"].to(dev, non_blocking=True) if "head_fovea_rgb" in batch else None
            q_curr = (batch["qpos_28d"] if (cfg.action_dim >= 28 and "qpos_28d" in batch) else batch["qpos_25d"]).to(dev, non_blocking=True)
            act_chunk = (batch["action_chunk_28d"] if (cfg.action_dim >= 28 and "action_chunk_28d" in batch) else batch["action_chunk_25d"]).to(dev, non_blocking=True)
            head_qpos_3d = batch["head_qpos_3d"].to(dev, non_blocking=True) if "head_qpos_3d" in batch else None
            head_delta_3d = batch["head_delta_3d"].to(dev, non_blocking=True) if "head_delta_3d" in batch else None
            has_hd = batch["has_head_delta"].to(dev, non_blocking=True) if "has_head_delta" in batch else None
            hand_uv = batch["hand_uv_norm"].to(dev, non_blocking=True) if "hand_uv_norm" in batch else None
            obj_uv = batch["obj_uv_norm"].to(dev, non_blocking=True) if "obj_uv_norm" in batch else None
            gaze_vis = batch["gaze_visibility"].to(dev, non_blocking=True) if "gaze_visibility" in batch else None
            has_gaze = batch["has_gaze_labels"].to(dev, non_blocking=True) if "has_gaze_labels" in batch else None
            tac_zones = batch["tactile_zones"].to(dev, non_blocking=True)
            ext_wrench = batch["hand_ext_wrench"].to(dev, non_blocking=True)
            arm_torques = batch["arm_torques"].to(dev, non_blocking=True)
            self_col = batch["self_collision"].to(dev, non_blocking=True)
            tasks = list(batch["task_text"])

            target_fsq_levels = None
            if lam is not None and lam_perceiver is not None:
                with torch.no_grad():
                    p_prev = policy.vision_backbone(rgb_prev)
                    p_curr = policy.vision_backbone(rgb_curr)
                    p_next = policy.vision_backbone(rgb_next)
                    z_prev = lam_perceiver(p_prev)
                    z_curr = lam_perceiver(p_curr)
                    z_next = lam_perceiver(p_next)
                    _, target_fsq_levels, _ = lam.encode_latent_action(
                        z_curr,
                        z_next,
                        z_prev=z_prev,
                        p_curr_dino=p_curr,
                        p_next_dino=p_next,
                        p_prev_dino=p_prev,
                        head_delta_3d=head_delta_3d,
                        has_head_delta=has_hd,
                    )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = policy.compute_loss(
                    head_rgb=rgb_curr,
                    lang_input=tasks,
                    wrist_rgb=wrist_rgb,
                    qpos_25d=q_curr,
                    action_chunk_25d=act_chunk,
                    target_fsq_levels=target_fsq_levels,
                    tactile_zones=tac_zones,
                    hand_ext_wrench=ext_wrench,
                    arm_torques=arm_torques,
                    self_collision=self_col,
                    head_fovea_rgb=head_fovea_rgb,
                    head_qpos_3d=head_qpos_3d,
                    hand_uv_norm=hand_uv,
                    obj_uv_norm=obj_uv,
                    gaze_visibility=gaze_vis,
                    has_gaze_labels=has_gaze,
                )
                loss = out["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            for k in history:
                history[k].append(float(out[k].item()) if k in out else 0.0)
            step += 1

            if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
                print(
                    f"[Policy] step {step:4d}/{steps} | loss={history['loss'][-1]:.4f} | "
                    f"flow={history['flow_loss'][-1]:.4f} | head={history['flow_head_loss'][-1]:.4f} | "
                    f"gaze={history['aux_gaze_loss'][-1]:.4f} | prior={history['prior_loss'][-1]:.4f} | "
                    f"aux_tac={history['aux_tactile_loss'][-1]:.4f} | aux_sc={history['aux_self_col_loss'][-1]:.4f}"
                )
            if save_path and save_every > 0 and step % save_every == 0 and step < steps:
                os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                torch.save(
                    {
                        "cfg": cfg,
                        "policy": policy.state_dict(),
                        "history": history,
                        "step": step,
                    },
                    save_path,
                )
                print(f"[Policy] Periodic checkpoint saved at step {step} -> {save_path}")

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save(
            {
                "cfg": cfg,
                "policy": policy.state_dict(),
                "history": history,
            },
            save_path,
        )
        print(f"[Policy] Saved checkpoint -> {save_path} ({time.monotonic() - t0:.1f}s)")

    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Train 25-DoF TinyTactVLA Student + Aux Tactile Distillation")
    parser.add_argument("--mujoco_dirs", type=str, nargs="+", default=["data/self_awareness_dataset", "data/teleop_dataset"])
    parser.add_argument("--lam_ckpt", type=str, default="checkpoints/tinytact_lam.pt")
    parser.add_argument("--resume_ckpt", type=str, default=None)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--save_path", type=str, default="checkpoints/tinytact_policy.pt")
    parser.add_argument("--poc", action="store_true")
    parser.add_argument("--no_pretrained_vision", action="store_true")
    parser.add_argument("--action_dim", type=int, default=28, choices=[25, 28])
    args = parser.parse_args()

    cfg = TinyTactVLAConfig(
        action_dim=args.action_dim,
        vision_pretrained=not args.no_pretrained_vision,
        language_backend="local_hash" if args.poc else "auto",
    )
    ds = MuJoCoTactile25DDataset(
        args.mujoco_dirs,
        img_size=cfg.img_size,
        action_horizon=cfg.action_horizon,
        head_global_size=cfg.head_global_size,
        fovea_crop_ratio=cfg.fovea_crop_ratio,
        action_dim=cfg.action_dim,
    )
    if len(ds) == 0:
        raise RuntimeError(
            f"No MuJoCo episodes found in {args.mujoco_dirs}. Run `python -m tactile.self_awareness_collector` first."
        )

    train_policy(
        cfg=cfg,
        dataset=ds,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        lam_ckpt_path=args.lam_ckpt,
        resume_ckpt_path=args.resume_ckpt,
        save_path=args.save_path,
        num_workers=args.num_workers,
        save_every=args.save_every,
    )


if __name__ == "__main__":
    main()
