"""
Cross-Attention Map Visualizer for DexGraspVLA Diffusion Policy

Extracts, normalizes, and overlays cross-attention heatmaps from the
Diffusion Transformer (DiT) onto Head and Wrist camera observation views.
Visualizes where the policy focuses its spatial attention during manipulation.
"""

import os
import sys
import pickle
import argparse
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# Ensure root directory is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def overlay_heatmap_on_image(
    image_rgb: np.ndarray,
    heatmap_2d: np.ndarray,
    alpha: float = 0.55,
    colormap: int = cv2.COLORMAP_JET
) -> np.ndarray:
    """
    Overlays a 2D scalar attention heatmap onto an RGB image.
    Args:
        image_rgb: (H, W, 3) uint8 RGB image.
        heatmap_2d: (H, W) float heatmap normalized to [0, 1].
        alpha: Blend ratio between image and heatmap.
        colormap: OpenCV colormap constant.
    Returns:
        blended: (H, W, 3) uint8 RGB image.
    """
    H, W = image_rgb.shape[:2]
    # Ensure float32 for OpenCV compatibility (OpenCV does not support float16)
    heatmap_2d = np.asarray(heatmap_2d, dtype=np.float32)
    image_rgb = np.asarray(image_rgb, dtype=np.uint8)

    # Ensure heatmap matches image spatial resolution
    if heatmap_2d.shape[:2] != (H, W):
        heatmap_resized = cv2.resize(heatmap_2d, (W, H), interpolation=cv2.INTER_CUBIC)
    else:
        heatmap_resized = heatmap_2d

    # Normalize to [0, 255] uint8
    norm_heatmap = np.clip(heatmap_resized, 0.0, 1.0)
    norm_heatmap = (norm_heatmap * 255.0).astype(np.uint8)

    # Apply colormap (produces BGR)
    colored_bgr = cv2.applyColorMap(norm_heatmap, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    # Alpha blending
    blended = cv2.addWeighted(image_rgb, 1.0 - alpha, colored_rgb, alpha, 0)
    return blended


def process_attention_weights(
    attn_array: np.ndarray,
    head_tokens: int = 1369,
    wrist_tokens: int = 1369,
    grid_size: Tuple[int, int] = (37, 37)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Separates 1D conditioning attention tokens into Head, Wrist, and Other tokens.
    Args:
        attn_array: (L,) 1D array of attention weights where L >= 2738.
    Returns:
        head_grid: (37, 37) float array normalized to [0, 1].
        wrist_grid: (37, 37) float array normalized to [0, 1].
        other_tokens: remainder tokens (state, time, language).
    """
    attn_array = np.asarray(attn_array, dtype=np.float32)
    h_tokens = attn_array[:head_tokens]
    w_tokens = attn_array[head_tokens:head_tokens + wrist_tokens]
    other = attn_array[head_tokens + wrist_tokens:]

    head_grid = h_tokens.reshape(grid_size).astype(np.float32)
    wrist_grid = w_tokens.reshape(grid_size).astype(np.float32)

    # Normalize individually to [0, 1]
    if head_grid.max() > head_grid.min():
        head_grid = (head_grid - head_grid.min()) / (head_grid.max() - head_grid.min())
    else:
        head_grid = np.zeros_like(head_grid)

    if wrist_grid.max() > wrist_grid.min():
        wrist_grid = (wrist_grid - wrist_grid.min()) / (wrist_grid.max() - wrist_grid.min())
    else:
        wrist_grid = np.zeros_like(wrist_grid)

    return head_grid, wrist_grid, other


def generate_attention_figure(
    head_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    head_heatmap: np.ndarray,
    wrist_heatmap: np.ndarray,
    output_path: str,
    title: str = "Diffusion Policy Cross-Attention Map",
    alpha: float = 0.50
) -> None:
    """
    Creates a 4-panel figure:
    [Head Camera RGB | Head Attention Overlay | Wrist Camera RGB | Wrist Attention Overlay]
    """
    head_overlay = overlay_heatmap_on_image(head_rgb, head_heatmap, alpha=alpha)
    wrist_overlay = overlay_heatmap_on_image(wrist_rgb, wrist_heatmap, alpha=alpha)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5), dpi=200)
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.96)

    # Panel 1: Head RGB
    axes[0].imshow(head_rgb)
    axes[0].set_title("Head Camera (Obs)", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    # Panel 2: Head Attention
    axes[1].imshow(head_overlay)
    axes[1].set_title("Head Spatial Attention", fontsize=12, fontweight="bold")
    axes[1].axis("off")

    # Panel 3: Wrist RGB
    axes[2].imshow(wrist_rgb)
    axes[2].set_title("Wrist Camera (D405)", fontsize=12, fontweight="bold")
    axes[2].axis("off")

    # Panel 4: Wrist Attention
    axes[3].imshow(wrist_overlay)
    axes[3].set_title("Wrist Spatial Attention", fontsize=12, fontweight="bold")
    axes[3].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close()


def visualize_from_pickle(
    pkl_path: str,
    output_dir: Optional[str] = None,
    sample_idx: int = 0,
    timestep_key: Optional[Union[int, float]] = None,
    block_idx: int = -1,
    alpha: float = 0.50
) -> List[str]:
    """
    Extracts attention weights from a saved policy attention pickle file
    and produces high-resolution overlays.
    """
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Pickle file not found: {pkl_path}")

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    timestep_attention_maps = data["attention_maps"]
    obs_dict = data["obs_dict"]

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(pkl_path) or ".", "attention_visualizations")
    os.makedirs(output_dir, exist_ok=True)

    # Format images: BGR to RGB
    # obs_dict['rgbm'] shape: (B, T, 4, H, W) or (B, 4, H, W)
    rgbm = obs_dict["rgbm"][sample_idx]
    if rgbm.ndim == 4:
        rgbm = rgbm[0]  # Take timestep 0
    # Channels 0..2 are BGR
    head_bgr = np.transpose(rgbm[:3], (1, 2, 0))
    head_rgb = head_bgr[..., ::-1]

    wrist_img = obs_dict["right_cam_img"][sample_idx]
    if wrist_img.ndim == 4:
        wrist_img = wrist_img[0]
    wrist_bgr = np.transpose(wrist_img[:3], (1, 2, 0))
    wrist_rgb = wrist_bgr[..., ::-1]

    # Select diffusion timestep
    timesteps = sorted(list(timestep_attention_maps.keys()))
    if timestep_key is None or timestep_key not in timestep_attention_maps:
        # Default to the final denoising timestep (clearest semantic attention)
        timestep_key = timesteps[-1]

    block_attentions = timestep_attention_maps[timestep_key]
    # Each item in block_attentions is (B, num_heads, L)
    selected_block = block_attentions[block_idx]  # Default to last layer
    # Average across all attention heads: (L,)
    mean_attn = np.mean(selected_block[sample_idx], axis=0)

    head_grid, wrist_grid, _ = process_attention_weights(mean_attn)

    out_png = os.path.join(output_dir, f"attention_sample{sample_idx}_t{timestep_key}_block{block_idx}.png")
    out_pdf = os.path.join(output_dir, f"attention_sample{sample_idx}_t{timestep_key}_block{block_idx}.pdf")

    generate_attention_figure(
        head_rgb=head_rgb,
        wrist_rgb=wrist_rgb,
        head_heatmap=head_grid,
        wrist_heatmap=wrist_grid,
        output_path=out_png,
        title=f"DexGraspVLA Cross-Attention (t={timestep_key}, Layer {block_idx})",
        alpha=alpha
    )
    generate_attention_figure(
        head_rgb=head_rgb,
        wrist_rgb=wrist_rgb,
        head_heatmap=head_grid,
        wrist_heatmap=wrist_grid,
        output_path=out_pdf,
        title=f"DexGraspVLA Cross-Attention (t={timestep_key}, Layer {block_idx})",
        alpha=alpha
    )

    print(f"[Attention Visualizer] Generated visual overlays:")
    print(f"  PNG: {out_png}")
    print(f"  PDF: {out_pdf}")
    return [out_png, out_pdf]


def visualize_from_checkpoint(
    checkpoint_path: str,
    output_dir: str = "evaluation/attention_visualizations",
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    alpha: float = 0.50
) -> List[str]:
    """
    Loads checkpoint, creates a representative procedural observation, runs forward pass
    with gen_attn_map=True, and visualizes the extracted spatial cross-attention.
    """
    import dill
    import hydra
    from controller.workspace.base_workspace import BaseWorkspace

    print(f"Loading checkpoint for attention visualization: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", pickle_module=dill)
    cfg = payload["cfg"]

    device = torch.device(device_str)
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.load_payload(payload)
    policy = workspace.model.to(device).eval()

    # Try to load real sample from procedural dataset or create realistic observation
    sample_pkl = os.path.join(output_dir, "temp_attn_sample.pkl")
    os.makedirs(output_dir, exist_ok=True)

    # Build dummy observation with colored target shape for visual demonstration
    B, T = 1, 1
    rgbm = torch.zeros((B, T, 4, 518, 518), dtype=torch.float32, device=device)
    # Put a synthetic object patch in center of head camera
    rgbm[0, 0, 0, 180:340, 200:360] = 0.8  # Reddish object
    rgbm[0, 0, 3, 180:340, 200:360] = 1.0  # Target mask

    wrist_rgb = torch.zeros((B, T, 3, 518, 518), dtype=torch.float32, device=device)
    wrist_rgb[0, 0, 1, 200:320, 220:340] = 0.7

    state = torch.zeros((B, T, 13), dtype=torch.float32, device=device)
    obs = {"rgbm": rgbm, "right_cam_img": wrist_rgb, "right_state": state}

    print("Running forward pass with attention extraction (gen_attn_map=True)...")
    with torch.no_grad():
        _ = policy.predict_action(obs, output_path=sample_pkl)

    # Visualize the generated pickle
    return visualize_from_pickle(
        pkl_path=sample_pkl,
        output_dir=output_dir,
        sample_idx=0,
        alpha=alpha
    )


def main():
    parser = argparse.ArgumentParser(description="DexGraspVLA Cross-Attention Visualizer")
    parser.add_argument("--attn_pkl", type=str, default=None,
                        help="Path to saved attention map pickle file.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint .ckpt to extract attention maps from.")
    parser.add_argument("--output_dir", type=str, default="evaluation/attention_visualizations",
                        help="Output directory to save attention plots.")
    parser.add_argument("--sample_idx", type=int, default=0,
                        help="Sample index to visualize.")
    parser.add_argument("--layer_idx", type=int, default=-1,
                        help="Transformer layer index to visualize (default: -1, last layer).")
    parser.add_argument("--alpha", type=float, default=0.50,
                        help="Heatmap alpha overlay blend ratio (default: 0.50).")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run inference on.")
    args = parser.parse_args()

    if args.attn_pkl:
        visualize_from_pickle(
            pkl_path=args.attn_pkl,
            output_dir=args.output_dir,
            sample_idx=args.sample_idx,
            block_idx=args.layer_idx,
            alpha=args.alpha
        )
    elif args.checkpoint:
        visualize_from_checkpoint(
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
            device_str=args.device,
            alpha=args.alpha
        )
    else:
        print("Please provide either --attn_pkl or --checkpoint. See --help.")


if __name__ == "__main__":
    main()
