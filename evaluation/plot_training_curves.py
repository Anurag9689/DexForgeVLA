"""
Training Curve & Metric Visualizer for DexGraspVLA

Parses `logs.json.txt` files generated during training and creates
publication-ready training curves:
1. Step-wise Training Loss (with rolling smoothed trendline)
2. Validation Loss vs. Epoch
3. Epoch-wise Train vs. Validation Loss Comparison
4. Learning Rate Schedule Progression
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_training_logs(log_path: str) -> Dict[str, list]:
    """Parses a logs.json.txt file line by line."""
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Log file not found: {log_path}")

    steps = []
    train_losses = []
    epochs = []
    lrs = []
    val_epochs = []
    val_losses = []
    val_steps = []

    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            step = entry.get("global_step")
            epoch = entry.get("epoch")
            t_loss = entry.get("train_loss")
            lr = entry.get("lr")
            v_loss = entry.get("val_loss")

            if t_loss is not None and step is not None:
                steps.append(step)
                train_losses.append(float(t_loss))
                epochs.append(epoch if epoch is not None else 0)
                if lr is not None:
                    lrs.append(float(lr))

            if v_loss is not None:
                val_losses.append(float(v_loss))
                val_epochs.append(epoch if epoch is not None else (len(val_losses) - 1))
                val_steps.append(step if step is not None else 0)

    return {
        "steps": np.array(steps),
        "train_losses": np.array(train_losses),
        "epochs": np.array(epochs),
        "lrs": np.array(lrs),
        "val_epochs": np.array(val_epochs),
        "val_losses": np.array(val_losses),
        "val_steps": np.array(val_steps),
    }


def compute_epoch_train_losses(epochs: np.ndarray, train_losses: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Computes mean training loss per epoch."""
    if len(epochs) == 0:
        return np.array([]), np.array([])
    unique_epochs = np.unique(epochs)
    epoch_means = []
    for ep in unique_epochs:
        mask = epochs == ep
        epoch_means.append(np.mean(train_losses[mask]))
    return unique_epochs, np.array(epoch_means)


def rolling_mean(arr: np.ndarray, window: int = 10) -> np.ndarray:
    """Computes moving average with edge padding."""
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    smoothed = np.convolve(arr, kernel, mode="same")
    return smoothed


def plot_training_curves(
    log_path: str,
    output_dir: Optional[str] = None,
    smooth_window: int = 10,
    title_suffix: str = "DexGraspVLA Policy Training"
) -> Tuple[str, str]:
    """
    Generates training curves from log_path and saves as PNG and PDF.
    Returns (png_path, pdf_path).
    """
    data = parse_training_logs(log_path)
    steps = data["steps"]
    train_losses = data["train_losses"]
    epochs = data["epochs"]
    lrs = data["lrs"]
    val_epochs = data["val_epochs"]
    val_losses = data["val_losses"]

    if len(train_losses) == 0:
        raise ValueError(f"No valid training loss entries found in {log_path}")

    if output_dir is None:
        output_dir = os.path.dirname(log_path) or "."
    os.makedirs(output_dir, exist_ok=True)

    unique_epochs, epoch_train_means = compute_epoch_train_losses(epochs, train_losses)
    smoothed_train = rolling_mean(train_losses, window=smooth_window)

    # Style configuration
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Training Metrics & Convergence - {title_suffix}", fontsize=16, fontweight="bold", y=0.98)

    # 1. Step-wise Training Loss
    ax1 = axes[0, 0]
    ax1.plot(steps, train_losses, color="#90CAF9", alpha=0.45, label="Batch Loss", linewidth=1.0)
    ax1.plot(steps, smoothed_train, color="#1565C0", label=f"Smoothed (w={smooth_window})", linewidth=2.0)
    ax1.set_title("Training Loss vs. Global Step", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Global Step", fontsize=11)
    ax1.set_ylabel("Diffusion MSE Loss", fontsize=11)
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # 2. Validation Loss vs Epoch
    ax2 = axes[0, 1]
    if len(val_losses) > 0:
        ax2.plot(val_epochs, val_losses, "o-", color="#D32F2F", linewidth=2.0, markersize=6, label="Val Loss")
        best_val_idx = np.argmin(val_losses)
        best_val = val_losses[best_val_idx]
        best_epoch = val_epochs[best_val_idx]
        ax2.scatter([best_epoch], [best_val], color="#B71C1C", s=120, zorder=5, label=f"Best: {best_val:.4f}")
        ax2.annotate(f"Min: {best_val:.4f}\n(Epoch {int(best_epoch)})",
                     xy=(best_epoch, best_val),
                     xytext=(best_epoch + 0.2, best_val + (np.ptp(val_losses) * 0.1 if len(val_losses) > 1 else 0.05)),
                     arrowprops=dict(facecolor="#B71C1C", shrink=0.08, width=1.5, headwidth=6),
                     fontweight="bold", fontsize=9)
        ax2.set_title("Validation Loss vs. Epoch", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Epoch", fontsize=11)
        ax2.set_ylabel("Validation Loss", fontsize=11)
        ax2.legend(loc="upper right", frameon=True)
    else:
        ax2.text(0.5, 0.5, "No Validation Data Available", ha="center", va="center", transform=ax2.transAxes, fontsize=12)
        ax2.set_title("Validation Loss (N/A)", fontsize=12)
    ax2.grid(True, linestyle="--", alpha=0.5)

    # 3. Epoch-wise Train vs. Validation Loss Comparison
    ax3 = axes[1, 0]
    if len(epoch_train_means) > 0:
        ax3.plot(unique_epochs, epoch_train_means, "s-", color="#1976D2", linewidth=2.0, markersize=5, label="Train Loss (Mean)")
    if len(val_losses) > 0:
        ax3.plot(val_epochs, val_losses, "o--", color="#D32F2F", linewidth=2.0, markersize=5, label="Val Loss")
    ax3.set_title("Epoch Train vs. Validation Loss", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Epoch", fontsize=11)
    ax3.set_ylabel("Loss", fontsize=11)
    ax3.legend(loc="upper right", frameon=True)
    ax3.grid(True, linestyle="--", alpha=0.5)

    # 4. Learning Rate Schedule
    ax4 = axes[1, 1]
    if len(lrs) > 0:
        ax4.plot(steps[:len(lrs)], lrs, color="#388E3C", linewidth=2.0, label="Learning Rate")
        ax4.set_title("Learning Rate Schedule", fontsize=12, fontweight="bold")
        ax4.set_xlabel("Global Step", fontsize=11)
        ax4.set_ylabel("Learning Rate", fontsize=11)
        ax4.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
        ax4.legend(loc="upper right", frameon=True)
    else:
        ax4.text(0.5, 0.5, "No LR Schedule Available", ha="center", va="center", transform=ax4.transAxes, fontsize=12)
        ax4.set_title("Learning Rate (N/A)", fontsize=12)
    ax4.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    png_path = os.path.join(output_dir, "training_curves.png")
    pdf_path = os.path.join(output_dir, "training_curves.pdf")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    # Print summary
    print("=" * 65)
    print(f"Training Curves Generated Successfully")
    print(f"  Source Log File    : {log_path}")
    print(f"  Total Steps Logged : {len(steps)}")
    print(f"  Initial Train Loss : {train_losses[0]:.4f}")
    print(f"  Final Train Loss   : {train_losses[-1]:.4f}")
    if len(val_losses) > 0:
        print(f"  Best Val Loss      : {np.min(val_losses):.4f} (Epoch {int(val_epochs[np.argmin(val_losses)])})")
    print(f"  PNG Saved to       : {png_path}")
    print(f"  PDF Saved to       : {pdf_path}")
    print("=" * 65)

    return png_path, pdf_path


def main():
    parser = argparse.ArgumentParser(description="DexGraspVLA Training Curves Plotter")
    parser.add_argument("--log_path", type=str, required=True,
                        help="Path to logs.json.txt")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save generated plots (default: log directory).")
    parser.add_argument("--smooth_window", type=int, default=10,
                        help="Rolling mean window size for loss smoothing (default: 10).")
    parser.add_argument("--title", type=str, default="DexGraspVLA Policy Training",
                        help="Plot title suffix.")
    args = parser.parse_args()

    plot_training_curves(
        log_path=args.log_path,
        output_dir=args.output_dir,
        smooth_window=args.smooth_window,
        title_suffix=args.title
    )


if __name__ == "__main__":
    main()
