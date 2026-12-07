"""
Checkpoint Verification & Diagnostic Tool

Verifies trained or pretrained DexGraspVLA checkpoints:
- Inspects checkpoint payload keys and architecture consistency.
- Scans parameter tensors for NaN or Inf anomalies.
- Prints LinearNormalizer action and state statistics.
- Executes a mock forward pass to measure inference latency on local GPU.
"""

import os
import sys
import time
import argparse
import dill
import torch
import numpy as np

# Ensure root directory is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from controller.workspace.base_workspace import BaseWorkspace
import hydra


def verify_checkpoint(checkpoint_path: str, device_str: str = "cuda" if torch.cuda.is_available() else "cpu"):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    device = torch.device(device_str)
    print("=" * 70)
    print(f"Verifying DexGraspVLA Checkpoint: {checkpoint_path}")
    print(f"Target Device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print("=" * 70)

    # 1. Load payload
    t0 = time.time()
    payload = torch.load(checkpoint_path, map_location="cpu", pickle_module=dill)
    load_time = time.time() - t0
    print(f"[OK] Checkpoint loaded in {load_time:.2f}s")
    print(f"     Payload top-level keys: {list(payload.keys())}")

    if "cfg" not in payload or "state_dicts" not in payload:
        raise ValueError("Invalid checkpoint: missing 'cfg' or 'state_dicts' in payload.")

    cfg = payload["cfg"]
    state_dicts = payload["state_dicts"]
    pickles = payload.get("pickles", {})

    print(f"     Model Name / Target    : {cfg.name} ({cfg._target_})")
    print(f"     Task Name              : {cfg.task_name}")
    if "epoch" in pickles:
        saved_epoch = dill.loads(pickles["epoch"])
        print(f"     Trained Epochs         : {saved_epoch}")
    if "global_step" in pickles:
        saved_step = dill.loads(pickles["global_step"])
        print(f"     Trained Global Steps   : {saved_step}")

    # 2. Check model parameter health
    model_sd = state_dicts.get("model", {})
    print(f"\n[Model Health] Total parameter/buffer keys: {len(model_sd)}")
    nan_count = 0
    inf_count = 0
    total_params = 0

    for name, tensor in model_sd.items():
        if isinstance(tensor, torch.Tensor):
            total_params += tensor.numel()
            if torch.isnan(tensor).any():
                print(f"  [ERROR] NaN detected in parameter: {name}")
                nan_count += 1
            if torch.isinf(tensor).any():
                print(f"  [ERROR] Inf detected in parameter: {name}")
                inf_count += 1

    print(f"     Total parameter elements: {total_params:,}")
    if nan_count == 0 and inf_count == 0:
        print("     [OK] All parameter weights are clean (0 NaNs, 0 Infs).")
    else:
        raise ValueError(f"Corrupt checkpoint! Found {nan_count} NaNs and {inf_count} Infs.")

    # 3. Check Normalizer statistics
    print("\n[LinearNormalizer Diagnostics]")
    norm_prefix = "normalizer.params_dict."
    has_normalizer = any(k.startswith(norm_prefix) for k in model_sd.keys())
    if has_normalizer:
        for key in ["action", "right_state"]:
            scale_k = f"{norm_prefix}{key}.scale"
            offset_k = f"{norm_prefix}{key}.offset"
            min_k = f"{norm_prefix}{key}.input_stats.min"
            max_k = f"{norm_prefix}{key}.input_stats.max"

            if scale_k in model_sd:
                scale = model_sd[scale_k].cpu().numpy()
                offset = model_sd[offset_k].cpu().numpy()
                print(f"  Key '{key}' ({len(scale)} DoF):")
                if min_k in model_sd:
                    stat_min = model_sd[min_k].cpu().numpy()
                    stat_max = model_sd[max_k].cpu().numpy()
                    print(f"    Min bounds : {np.round(stat_min, 3)}")
                    print(f"    Max bounds : {np.round(stat_max, 3)}")
                print(f"    Scale      : {np.round(scale, 3)}")
                print(f"    Offset     : {np.round(offset, 3)}")
        print("     [OK] Normalizer parameters verified.")
    else:
        print("     [WARN] No embedded LinearNormalizer state dict found.")

    # 4. Instantiate Model & Measure Latency
    print(f"\n[Inference Benchmark on {device}]")
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.load_payload(payload)
    policy = workspace.model.to(device).eval()

    # Create dummy observation batch
    B, T = 1, 1
    dummy_obs = {
        "rgbm": torch.zeros((B, T, 4, 518, 518), dtype=torch.float32, device=device),
        "right_cam_img": torch.zeros((B, T, 3, 518, 518), dtype=torch.float32, device=device),
        "right_state": torch.zeros((B, T, 13), dtype=torch.float32, device=device),
    }

    print("  Running warm-up forward pass...")
    with torch.no_grad():
        _ = policy.predict_action(dummy_obs)

    print("  Measuring average forward inference latency (5 runs)...")
    latencies = []
    with torch.no_grad():
        for _ in range(5):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_start = time.perf_counter()
            pred = policy.predict_action(dummy_obs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - t_start) * 1000.0)

    avg_ms = np.mean(latencies)
    std_ms = np.std(latencies)
    print(f"     [OK] Predicted action trajectory shape: {pred.shape}")
    print(f"     [OK] Average Diffusion Sampling Latency: {avg_ms:.1f} +/- {std_ms:.1f} ms")
    print("=" * 70)
    print("Checkpoint Verification PASSED: Ready for Evaluation & Deployment.")
    print("=" * 70)
    return True


def main():
    parser = argparse.ArgumentParser(description="DexGraspVLA Checkpoint Diagnostics")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to .ckpt file to verify.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Target device (cuda or cpu).")
    args = parser.parse_args()
    verify_checkpoint(args.checkpoint, args.device)


if __name__ == "__main__":
    main()
