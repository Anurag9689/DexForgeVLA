#!/usr/bin/env python3
"""
Stage 2 Trainer: Co-Trained FSQ Latent Action Model (Approach B) & V-JEPA World Model.

Trains the Perceiver Resampler + MotionWeightedFSQ_LAM jointly on:
  - 80% Online Human Videos (PyAV .mp4) / OXE / Synthetic PoC clips
  - 20% MuJoCo 25-DoF + 28-Zone Tactile Self-Awareness episodes

Usage:
  # Local RTX 3050 Proof-of-Concept (zero downloads):
  python -m tinytact_vla.train_lam --poc --steps 40 --save_path checkpoints/tinytact_lam_poc.pt

  # Colab A100 Full Pretraining:
  python -m tinytact_vla.train_lam --video_dir /content/videos --mujoco_dirs data/self_awareness_dataset --steps 5000 --batch_size 64
"""

import argparse
import copy
import os
import time
from typing import Optional

import torch
from torch.utils.data import DataLoader

from tinytact_vla import (
    FrozenDINOv2Small,
    MotionWeightedFSQ_LAM,
    PerceiverResampler,
    TinyTactVLAConfig,
)
from tinytact_vla.datasets import (
    CachedOXEVideoDataset,
    LocalVideoClipDataset,
    MixedCoTrainingDataset,
    MuJoCoTactile25DDataset,
    SyntheticVideoClipDataset,
)


@torch.no_grad()
def _update_ema(ema_module: torch.nn.Module, online_module: torch.nn.Module, decay: float) -> None:
    for p_ema, p_on in zip(ema_module.parameters(), online_module.parameters()):
        p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)


def train_lam(
    cfg: TinyTactVLAConfig,
    dataset,
    steps: int = 100,
    batch_size: int = 8,
    lr: float = 3e-4,
    save_path: str = "checkpoints/tinytact_lam.pt",
    device: Optional[str] = None,
    num_workers: int = 0,
    save_every: int = 0,
) -> dict:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    vision = FrozenDINOv2Small(
        model_name=cfg.vision_model_name,
        pretrained=cfg.vision_pretrained,
        img_size=cfg.img_size,
        use_bf16=use_bf16,
    ).to(dev)
    perceiver = PerceiverResampler(
        in_dim=vision.out_dim,
        d_model=cfg.d_model,
        num_latents=cfg.num_perceiver_tokens,
        num_layers=cfg.perceiver_layers,
        n_head=cfg.perceiver_heads,
        dropout=cfg.dropout,
    ).to(dev)
    ema_perceiver = copy.deepcopy(perceiver).eval()
    for p in ema_perceiver.parameters():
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
        motion_loss_alpha=cfg.motion_loss_alpha,
        dropout=cfg.dropout,
    ).to(dev)

    params = list(perceiver.parameters()) + list(lam.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=max(0, int(num_workers)),
        pin_memory=(dev.type == "cuda"),
        drop_last=False,
    )

    history = {"loss": [], "world_loss": [], "sa_loss": [], "unique_codes": []}
    t0 = time.monotonic()
    step = 0
    perceiver.train()
    lam.train()

    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            rgb_prev = batch["rgb_prev"].to(dev, non_blocking=True)
            rgb_curr = batch["rgb_curr"].to(dev, non_blocking=True)
            rgb_next = batch["rgb_next"].to(dev, non_blocking=True)
            q_curr = batch.get("qpos_28d", batch["qpos_25d"]).to(dev, non_blocking=True)
            q_next = batch["qpos_next_25d"].to(dev, non_blocking=True)
            head_delta = batch["head_delta_3d"].to(dev, non_blocking=True) if "head_delta_3d" in batch else None
            has_hd = batch["has_head_delta"].to(dev, non_blocking=True) if "has_head_delta" in batch else None
            tac_next = batch["tactile_next"].to(dev, non_blocking=True)
            sc_next = batch["self_collision_next"].to(dev, non_blocking=True)
            mj_mask = batch["is_mujoco"].to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                p_prev = vision(rgb_prev)
                p_curr = vision(rgb_curr)
                p_next = vision(rgb_next)

                z_prev = perceiver(p_prev)
                z_curr = perceiver(p_curr)
                z_next_online = perceiver(p_next)
                with torch.no_grad():
                    z_next_target = ema_perceiver(p_next)

                out = lam.compute_loss(
                    z_curr=z_curr,
                    z_next_online=z_next_online,
                    z_next_target=z_next_target,
                    z_prev=z_prev,
                    p_curr_dino=p_curr,
                    p_next_dino=p_next,
                    p_prev_dino=p_prev,
                    q_curr_25d=q_curr,
                    q_next_25d=q_next,
                    tactile_next=tac_next,
                    self_col_next=sc_next,
                    mujoco_mask=mj_mask,
                    head_delta_3d=head_delta,
                    has_head_delta=has_hd,
                )
                loss = out["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            _update_ema(ema_perceiver, perceiver, cfg.ema_decay)

            history["loss"].append(float(loss.item()))
            history["world_loss"].append(float(out["world_loss"].item()))
            history["sa_loss"].append(float(out["sa_loss"].item()))
            history["unique_codes"].append(int(out["unique_codes"].item()))

            step += 1
            if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
                print(
                    f"[LAM] step {step:4d}/{steps} | loss={history['loss'][-1]:.4f} | "
                    f"world={history['world_loss'][-1]:.4f} | sa={history['sa_loss'][-1]:.4f} | "
                    f"codes={history['unique_codes'][-1]}/{lam.fsq.codebook_size}"
                )
            if save_path and save_every > 0 and step % save_every == 0 and step < steps:
                os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                torch.save(
                    {
                        "cfg": cfg,
                        "perceiver": perceiver.state_dict(),
                        "ema_perceiver": ema_perceiver.state_dict(),
                        "lam": lam.state_dict(),
                        "history": history,
                        "step": step,
                    },
                    save_path,
                )
                print(f"[LAM] Periodic checkpoint saved at step {step} -> {save_path}")

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save(
            {
                "cfg": cfg,
                "perceiver": perceiver.state_dict(),
                "ema_perceiver": ema_perceiver.state_dict(),
                "lam": lam.state_dict(),
                "history": history,
            },
            save_path,
        )
        print(f"[LAM] Saved checkpoint -> {save_path} ({time.monotonic() - t0:.1f}s)")

    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Train FSQ-LAM + V-JEPA World Model")
    parser.add_argument("--video_dir", type=str, default=None, help="Directory of online human videos (.mp4)")
    parser.add_argument("--oxe_datasets", type=str, nargs="*", default=None, help="GCS OXE datasets (e.g. fractal20220817_data taco_play)")
    parser.add_argument("--oxe_max_clips", type=int, default=2500)
    parser.add_argument("--captions_json", type=str, default=None)
    parser.add_argument("--mujoco_dirs", type=str, nargs="*", default=["data/self_awareness_dataset"])
    parser.add_argument("--mujoco_ratio", type=float, default=0.20)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--save_path", type=str, default="checkpoints/tinytact_lam.pt")
    parser.add_argument("--poc", action="store_true", help="Fast local RTX 3050 Proof-of-Concept mode")
    parser.add_argument("--no_pretrained_vision", action="store_true")
    parser.add_argument("--action_dim", type=int, default=28, choices=[25, 28])
    args = parser.parse_args()

    cfg = TinyTactVLAConfig(
        action_dim=args.action_dim,
        vision_pretrained=not args.no_pretrained_vision,
        language_backend="local_hash" if args.poc else "auto",
    )

    vid_ds = None
    if args.oxe_datasets:
        try:
            oxe_ds = CachedOXEVideoDataset(
                dataset_names=args.oxe_datasets,
                img_size=cfg.img_size,
                max_clips=args.oxe_max_clips,
            )
            if len(oxe_ds) > 0:
                vid_ds = oxe_ds
        except Exception as e:
            print(f"[LAM] Warning: OXE streaming failed ({e}); checking --video_dir / synthetic fallback.")

    if vid_ds is None and args.video_dir and os.path.isdir(args.video_dir):
        local_ds = LocalVideoClipDataset(args.video_dir, img_size=cfg.img_size, captions_json=args.captions_json)
        if len(local_ds) > 0:
            vid_ds = local_ds

    if vid_ds is None:
        vid_ds = SyntheticVideoClipDataset(num_samples=max(64, args.batch_size * 8), img_size=cfg.img_size)

    mj_ds = MuJoCoTactile25DDataset(
        args.mujoco_dirs,
        img_size=cfg.img_size,
        head_global_size=cfg.head_global_size,
        fovea_crop_ratio=cfg.fovea_crop_ratio,
        action_dim=cfg.action_dim,
    )
    mixed_ds = MixedCoTrainingDataset(
        video_ds=vid_ds,
        mujoco_ds=mj_ds if len(mj_ds) > 0 else None,
        mujoco_ratio=args.mujoco_ratio,
        epoch_length=max(len(vid_ds), args.batch_size * 16),
        target_img_hw=cfg.head_global_size,
        action_dim=cfg.action_dim,
    )

    train_lam(
        cfg=cfg,
        dataset=mixed_ds,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        save_path=args.save_path,
        num_workers=args.num_workers,
        save_every=args.save_every,
    )


if __name__ == "__main__":
    main()
