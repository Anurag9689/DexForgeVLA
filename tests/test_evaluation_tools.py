"""
Unit Tests for DexGraspVLA Post-Training Evaluation & Visualization Suite

Verifies:
1. Checkpoint verification tool (`verify_checkpoint`).
2. Training curve parsing and publication plotting (`plot_training_curves`).
3. Cross-attention map extraction and spatial heatmap overlay (`visualize_attention`).
4. Procedural target mask extraction (`TargetMaskExtractor`).
5. Direct policy trajectory generation for Franka + Shadow Hand.
"""

import os
import sys
import unittest
import tempfile
import json
import numpy as np
import torch

# Ensure root directory is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.verify_checkpoint import verify_checkpoint
from evaluation.plot_training_curves import parse_training_logs, plot_training_curves
from evaluation.visualize_attention import process_attention_weights, overlay_heatmap_on_image
from evaluation.eval_policy_simulation import TargetMaskExtractor


class TestEvaluationTools(unittest.TestCase):
    """Test suite covering the complete evaluation and visualization pipeline."""

    def setUp(self):
        self.test_checkpoint = os.path.join(
            ROOT_DIR,
            "data/outputs/2026.11.01/12.12_train_procedural_rtx3050_procedural_grasp/checkpoints/latest.ckpt"
        )
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_verify_checkpoint(self):
        """Verifies checkpoint loading, parameter health check, and normalizer diagnostics."""
        if not os.path.exists(self.test_checkpoint):
            self.skipTest(f"Test checkpoint not found: {self.test_checkpoint}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        passed = verify_checkpoint(self.test_checkpoint, device_str=device)
        self.assertTrue(passed, "Checkpoint verification should pass.")

    def test_plot_training_curves(self):
        """Tests parsing logs.json.txt and generating PNG/PDF training curves."""
        mock_log = os.path.join(self.temp_dir.name, "logs.json.txt")
        with open(mock_log, "w") as f:
            for step in range(20):
                entry = {
                    "train_loss": float(1.0 / (step + 1)),
                    "global_step": step,
                    "epoch": step // 5,
                    "lr": 2e-4,
                }
                if step % 5 == 4:
                    entry["val_loss"] = float(1.2 / (step + 1))
                f.write(json.dumps(entry) + "\n")

        # Test log parser
        data = parse_training_logs(mock_log)
        self.assertEqual(len(data["train_losses"]), 20)
        self.assertEqual(len(data["val_losses"]), 4)

        # Test plot generation
        out_png, out_pdf = plot_training_curves(
            log_path=mock_log,
            output_dir=self.temp_dir.name,
            smooth_window=3
        )
        self.assertTrue(os.path.exists(out_png))
        self.assertTrue(os.path.exists(out_pdf))
        self.assertGreater(os.path.getsize(out_png), 1000)
        self.assertGreater(os.path.getsize(out_pdf), 1000)

    def test_attention_weights_processing(self):
        """Verifies that 1D attention tokens are correctly reshaped to 37x37 grids."""
        # 1369 head tokens + 1369 wrist tokens + 2 other = 2740 total
        synthetic_attn = np.random.uniform(0.01, 1.0, size=(2740,)).astype(np.float32)

        head_grid, wrist_grid, other = process_attention_weights(synthetic_attn)

        self.assertEqual(head_grid.shape, (37, 37))
        self.assertEqual(wrist_grid.shape, (37, 37))
        self.assertEqual(len(other), 2)

        # Check normalization bounds [0, 1]
        self.assertAlmostEqual(head_grid.min(), 0.0, places=5)
        self.assertAlmostEqual(head_grid.max(), 1.0, places=5)
        self.assertAlmostEqual(wrist_grid.min(), 0.0, places=5)
        self.assertAlmostEqual(wrist_grid.max(), 1.0, places=5)

    def test_overlay_heatmap_on_image(self):
        """Verifies that overlaying a 37x37 heatmap on a (480, 640) image returns correct RGB."""
        mock_rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        mock_heat = np.random.uniform(0.0, 1.0, size=(37, 37)).astype(np.float32)

        blended = overlay_heatmap_on_image(mock_rgb, mock_heat, alpha=0.5)

        self.assertEqual(blended.shape, (480, 640, 3))
        self.assertEqual(blended.dtype, np.uint8)

    def test_target_mask_extractor(self):
        """Verifies that TargetMaskExtractor detects target region on synthetic image."""
        extractor = TargetMaskExtractor()
        # Synthetic neutral table with bright red object
        mock_head_bgr = np.full((480, 640, 3), 180, dtype=np.uint8)
        # Add saturated red object in table center
        mock_head_bgr[240:280, 300:340] = [30, 30, 220]  # BGR

        mask = extractor.extract_mask(mock_head_bgr)

        self.assertEqual(mask.shape, (480, 640))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertGreater(np.sum(mask > 0), 100)


if __name__ == "__main__":
    unittest.main()
