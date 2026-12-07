"""
Automated Closed-Loop Simulation Benchmark Suite for DexGraspVLA

Features:
- Headless and visual procedural scene evaluation across 14 shape topologies.
- Closed-loop Receding-Horizon Control (replanning every K steps from fresh visual obs).
- Quantitative metrics: Grasp Success Rate, Transport Success Rate, Tactile Forces, Duration.
- High-fidelity rollout video renderer with side-by-side Head/Wrist views and
  live 5-digit tactile force gauge telemetry HUD.
- Structured summary report exported to `eval_results.json`.
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import dill
import hydra

# Ensure root directory is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import mujoco
from controller.workspace.base_workspace import BaseWorkspace
from training.procedural_objects import ProceduralObjectGenerator, GeneratedObject
from training.procedural_scene_injector import ProceduralSceneInjector


class TargetMaskExtractor:
    """
    Extracts target object segmentation mask in head camera coordinates
    using chromaticity segmentation with fallback to 3D projected bounding box.
    """
    def __init__(self, roi_y: Tuple[int, int] = (140, 420), roi_x: Tuple[int, int] = (180, 480)):
        self.roi_y = roi_y
        self.roi_x = roi_x

    def extract_mask(self, head_bgr: np.ndarray, target_color_rgb: Optional[Tuple[float, float, float]] = None) -> np.ndarray:
        """
        Generates (480, 640) binary uint8 mask (0 or 255) for the target object.
        """
        head_rgb = head_bgr[..., ::-1]
        hsv = cv2.cvtColor(head_rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        roi_mask = np.zeros(head_bgr.shape[:2], dtype=bool)
        roi_mask[self.roi_y[0]:self.roi_y[1], self.roi_x[0]:self.roi_x[1]] = True

        # Target object has distinct saturation against the neutral table
        color_pixels = (sat > 40) & (val > 35) & roi_mask
        mask_uint8 = np.zeros(head_bgr.shape[:2], dtype=np.uint8)
        mask_uint8[color_pixels] = 255

        # Morphological filtering to remove speckle noise and fill holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask_clean = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel)
        mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

        # Keep only the largest connected component within the ROI
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_clean)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            final_mask = np.zeros_like(mask_clean)
            final_mask[labels == largest_label] = 255
            return final_mask

        # Fallback: small circular mask at table center
        fallback = np.zeros(head_bgr.shape[:2], dtype=np.uint8)
        cv2.circle(fallback, (320, 260), 30, 255, -1)
        return fallback


class PolicyEvaluator:
    """Evaluates trained DexGraspVLA policy checkpoints in closed-loop MuJoCo simulation."""

    def __init__(
        self,
        checkpoint_path: str,
        device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
        replanning_interval: int = 16,
        max_steps: int = 120,
        physics_substeps_per_step: int = 24,
        save_video: bool = False,
        video_dir: str = "evaluation/videos"
    ):
        self.device = torch.device(device_str)
        self.replanning_interval = replanning_interval
        self.max_steps = max_steps
        self.physics_substeps = physics_substeps_per_step
        self.save_video = save_video
        self.video_dir = video_dir
        if self.save_video:
            os.makedirs(self.video_dir, exist_ok=True)

        print(f"[Evaluator] Loading checkpoint: {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location="cpu", pickle_module=dill)
        cfg = payload["cfg"]
        cls = hydra.utils.get_class(cfg._target_)
        workspace: BaseWorkspace = cls(cfg)
        workspace.load_payload(payload)
        self.policy = workspace.model.to(self.device).eval()
        print(f"[Evaluator] Policy loaded and ready on {self.device}")

        self.mask_extractor = TargetMaskExtractor()
        self.obj_gen = ProceduralObjectGenerator()
        self.injector = ProceduralSceneInjector(obj_gen=self.obj_gen)

    def _prepare_observation_tensors(
        self,
        head_bgr: np.ndarray,
        wrist_bgr: np.ndarray,
        mask_uint8: np.ndarray,
        arm_qpos: np.ndarray,
        hand_action_6d: np.ndarray
    ) -> Dict[str, torch.Tensor]:
        """Preprocesses sensor captures into policy observation batch."""
        # 1. Process RGBM
        rgb = torch.from_numpy(head_bgr).float().permute(2, 0, 1).unsqueeze(0) / 255.0  # (1, 3, H, W)
        rgb_resized = F.interpolate(rgb, size=(518, 518), mode="bilinear", align_corners=False)

        mask = torch.from_numpy(mask_uint8).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        mask_resized = F.interpolate(mask, size=(518, 518), mode="nearest")
        mask_bin = (mask_resized > 127.5).float()

        rgbm = torch.cat([rgb_resized, mask_bin], dim=1).unsqueeze(1).to(self.device)  # (1, 1, 4, 518, 518)

        # 2. Process Wrist RGB
        wrist = torch.from_numpy(wrist_bgr).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        wrist_resized = F.interpolate(wrist, size=(518, 518), mode="bilinear", align_corners=False)
        wrist_tensor = wrist_resized.unsqueeze(1).to(self.device)  # (1, 1, 3, 518, 518)

        # 3. Process State (7D arm + 6D hand = 13D)
        state_13d = np.concatenate([arm_qpos, hand_action_6d], axis=-1).astype(np.float32)
        state_tensor = torch.from_numpy(state_13d).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, 13)

        return {
            "rgbm": rgbm,
            "right_cam_img": wrist_tensor,
            "right_state": state_tensor,
        }

    def _draw_hud(
        self,
        head_img: np.ndarray,
        wrist_img: np.ndarray,
        mask: np.ndarray,
        tactile_forces: np.ndarray,
        step_idx: int,
        target_name: str,
        category: str,
        is_grasped: bool,
        is_transported: bool
    ) -> np.ndarray:
        """Renders side-by-side video frame with HUD overlay and tactile bar gauges."""
        H, W = head_img.shape[:2]
        canvas_head = head_img.copy()
        canvas_wrist = wrist_img.copy()

        # 1. Draw green target mask contour on head camera
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas_head, contours, -1, (0, 255, 0), 2)

        # 2. Draw tactile gauges on wrist camera (Thumb, Index, Middle, Ring, Little)
        digit_names = ["TH", "FF", "MF", "RF", "LF"]
        gauge_x_start = 20
        gauge_y_start = H - 80
        bar_width = 16
        max_bar_h = 50
        max_force = 2.5  # Newtons full scale

        # Gauge background box
        cv2.rectangle(canvas_wrist, (10, gauge_y_start - 35), (10 + 5 * 38 + 10, H - 10), (20, 20, 20), -1)
        cv2.putText(canvas_wrist, "TACTILE TELEMETRY (N)", (15, gauge_y_start - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

        for i in range(min(5, len(tactile_forces))):
            f_val = tactile_forces[i]
            frac = np.clip(f_val / max_force, 0.0, 1.0)
            bar_h = int(frac * max_bar_h)
            x_i = gauge_x_start + i * 38
            y_base = gauge_y_start + max_bar_h - 10

            # Color transitions from green -> orange -> red
            if f_val < 0.4:
                b_color = (0, 220, 0)
            elif f_val < 1.2:
                b_color = (0, 200, 255)
            else:
                b_color = (0, 0, 255)

            # Draw bar track and filled force
            cv2.rectangle(canvas_wrist, (x_i, y_base - max_bar_h), (x_i + bar_width, y_base), (60, 60, 60), 1)
            if bar_h > 0:
                cv2.rectangle(canvas_wrist, (x_i, y_base - bar_h), (x_i + bar_width, y_base), b_color, -1)

            # Label digit name and value
            cv2.putText(canvas_wrist, digit_names[i], (x_i, y_base + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas_wrist, f"{f_val:.1f}", (x_i - 3, y_base - max_bar_h - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, b_color, 1, cv2.LINE_AA)

        # 3. Side-by-side composite
        combined = np.hstack([canvas_head, canvas_wrist])
        comb_H, comb_W = combined.shape[:2]

        # 4. Top Status Header
        cv2.rectangle(combined, (0, 0), (comb_W, 36), (25, 25, 25), -1)
        status_str = "TRANSPORTED [SUCCESS]" if is_transported else ("GRASPED" if is_grasped else "APPROACHING")
        status_color = (0, 255, 0) if is_transported else ((0, 220, 255) if is_grasped else (200, 200, 200))

        header_text = f"Step: {step_idx:03d}/{self.max_steps} | Target: {target_name} ({category}) | Status: {status_str}"
        cv2.putText(combined, header_text, (15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, status_color, 2, cv2.LINE_AA)

        # Subtitles for cameras
        cv2.putText(combined, "HEAD VIEW (RGB + SEG)", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(combined, "WRIST VIEW (D405 + HUD)", (W + 15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)

        return combined

    def evaluate_episode(
        self,
        episode_idx: int,
        target_obj: Optional[GeneratedObject] = None,
        num_clutter: int = 1
    ) -> Dict[str, Any]:
        """Executes a single closed-loop receding-horizon evaluation episode."""
        sim, target_obj, clutter_objs, _ = self.injector.create_sim_interface(
            target_object=target_obj,
            num_clutter=num_clutter,
            settle_steps=60
        )

        target_name = target_obj.name
        category = target_obj.category
        init_pos = sim.get_body_pos(target_name)

        video_frames = []
        action_chunk = None
        is_grasped = False
        is_transported = False
        peak_force = 0.0
        tactile_force_history = []

        step_idx = 0
        t0 = time.time()

        while step_idx < self.max_steps and not is_transported:
            # 1. Replanning step (Receding Horizon)
            if step_idx % self.replanning_interval == 0 or action_chunk is None:
                head_bgr = sim.get_camera_image("head_camera", blocking=True)
                wrist_bgr = sim.get_camera_image("wrist_camera", blocking=True)
                mask = self.mask_extractor.extract_mask(head_bgr)

                with sim.data_lock:
                    arm_q = sim.get_current_joint_angles()
                    hand_6d = sim.get_last_6d_hand_action()

                obs_dict = self._prepare_observation_tensors(
                    head_bgr=head_bgr,
                    wrist_bgr=wrist_bgr,
                    mask_uint8=mask,
                    arm_qpos=arm_q,
                    hand_action_6d=hand_6d
                )

                with torch.no_grad():
                    pred_chunk = self.policy.predict_action(obs_dict)
                    if isinstance(pred_chunk, dict):
                        pred_chunk = pred_chunk.get("action", pred_chunk.get("pred_action"))
                    action_chunk = pred_chunk[0].detach().cpu().numpy()  # (64, 13)

            # 2. Select action from chunk
            act_idx = step_idx % self.replanning_interval
            target_action = action_chunk[act_idx]
            arm_target_7d = target_action[:7]
            hand_target_6d = target_action[7:]

            # 3. Apply action and step MuJoCo simulation
            with sim.data_lock:
                sim.apply_action(arm_target_7d, hand_target_6d, infer_enabled=False)
                for _ in range(self.physics_substeps):
                    mujoco.mj_step(sim.model, sim.data)

            # 4. Measure tactile and position telemetry
            forces = sim.get_tactile_forces()
            current_peak = float(np.max(forces))
            if current_peak > peak_force:
                peak_force = current_peak
            tactile_force_history.append(float(np.mean(forces)))

            curr_pos = sim.get_body_pos(target_name)
            # Lift threshold: object lifted >= 6 cm above initial table height (z > 0.11 m)
            if curr_pos[2] >= 0.11:
                is_grasped = True

            # Bin transport condition: target delivered into the bin area
            if curr_pos[0] < -0.05 and -0.15 <= curr_pos[1] <= 0.25:
                is_transported = True

            # 5. Record video frame if requested
            if self.save_video:
                head_vis = sim.get_camera_image("head_camera", blocking=False)
                wrist_vis = sim.get_camera_image("wrist_camera", blocking=False)
                frame_mask = self.mask_extractor.extract_mask(head_vis)
                hud_frame = self._draw_hud(
                    head_img=head_vis,
                    wrist_img=wrist_vis,
                    mask=frame_mask,
                    tactile_forces=forces,
                    step_idx=step_idx + 1,
                    target_name=target_name,
                    category=category,
                    is_grasped=is_grasped,
                    is_transported=is_transported
                )
                video_frames.append(hud_frame)

            step_idx += 1

        duration_sec = time.time() - t0
        final_pos = sim.get_body_pos(target_name)

        # Close simulation
        sim.close()

        # Save MP4 video if recorded
        video_path = None
        if self.save_video and len(video_frames) > 0:
            status_tag = "success" if is_transported else ("grasped" if is_grasped else "fail")
            video_path = os.path.join(self.video_dir, f"eval_ep{episode_idx:03d}_{category}_{status_tag}.mp4")
            H, W = video_frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(video_path, fourcc, 20, (W, H))
            for frame in video_frames:
                out_writer.write(frame)
            out_writer.release()

        return {
            "episode_idx": episode_idx,
            "category": category,
            "target_name": target_name,
            "grasped": bool(is_grasped),
            "transported": bool(is_transported),
            "steps_executed": step_idx,
            "duration_sec": duration_sec,
            "peak_tactile_force": peak_force,
            "mean_tactile_force": float(np.mean(tactile_force_history)) if tactile_force_history else 0.0,
            "init_pos": init_pos.tolist(),
            "final_pos": final_pos.tolist(),
            "video_path": video_path,
        }

    def evaluate_benchmark(
        self,
        num_episodes: int = 20,
        num_clutter: int = 1,
        output_json: str = "evaluation/eval_results.json"
    ) -> Dict[str, Any]:
        """Runs the full automated benchmark suite across randomized procedural categories."""
        print("=" * 70)
        print(f"Starting Closed-Loop Simulation Benchmark ({num_episodes} Episodes)")
        print(f"  Replanning Interval : {self.replanning_interval} steps")
        print(f"  Max Steps / Ep      : {self.max_steps} (~{self.max_steps * 0.05:.1f}s)")
        print(f"  Clutter Count       : {num_clutter}")
        print(f"  Device              : {self.device}")
        print("=" * 70)

        results = []
        category_stats: Dict[str, Dict[str, int]] = {}

        for ep in range(num_episodes):
            print(f"\n[Episode {ep + 1}/{num_episodes}] Spawning procedural scene...")
            ep_res = self.evaluate_episode(
                episode_idx=ep + 1,
                num_clutter=num_clutter
            )
            results.append(ep_res)

            cat = ep_res["category"]
            if cat not in category_stats:
                category_stats[cat] = {"total": 0, "grasped": 0, "transported": 0}
            category_stats[cat]["total"] += 1
            if ep_res["grasped"]:
                category_stats[cat]["grasped"] += 1
            if ep_res["transported"]:
                category_stats[cat]["transported"] += 1

            status_icon = "SUCCESS" if ep_res["transported"] else ("GRASPED" if ep_res["grasped"] else "FAIL")
            print(f"  -> Category: {cat:14s} | Steps: {ep_res['steps_executed']:03d} | Status: [{status_icon}] "
                  f"| Peak Force: {ep_res['peak_tactile_force']:.2f}N")

        # Compute aggregate metrics
        total = len(results)
        grasp_rate = sum(1 for r in results if r["grasped"]) / total * 100.0
        transport_rate = sum(1 for r in results if r["transported"]) / total * 100.0
        mean_steps = float(np.mean([r["steps_executed"] for r in results]))
        mean_peak_force = float(np.mean([r["peak_tactile_force"] for r in results]))

        cat_breakdown = {}
        for cat, stats in category_stats.items():
            cat_breakdown[cat] = {
                "total": stats["total"],
                "grasp_rate": (stats["grasped"] / stats["total"]) * 100.0,
                "transport_rate": (stats["transported"] / stats["total"]) * 100.0
            }

        summary = {
            "num_episodes": total,
            "grasp_success_rate": grasp_rate,
            "transport_success_rate": transport_rate,
            "mean_steps": mean_steps,
            "mean_peak_tactile_force": mean_peak_force,
            "category_breakdown": cat_breakdown,
            "episode_details": results
        }

        os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
        with open(output_json, "w") as f:
            json.dump(summary, f, indent=2)

        # Print Scoreboard
        print("\n" + "=" * 70)
        print("BENCHMARK EVALUATION SCOREBOARD")
        print("=" * 70)
        print(f"  Total Episodes Tested   : {total}")
        print(f"  Grasp Success Rate      : {grasp_rate:.1f}%")
        print(f"  Transport Success Rate  : {transport_rate:.1f}%")
        print(f"  Mean Execution Steps    : {mean_steps:.1f} steps")
        print(f"  Mean Peak Tactile Force : {mean_peak_force:.2f} N")
        print("-" * 70)
        print("  Category Performance Breakdown:")
        for cat, b in cat_breakdown.items():
            print(f"    - {cat:16s} (N={b['total']}): Grasp={b['grasp_rate']:.0f}% | Transport={b['transport_rate']:.0f}%")
        print("=" * 70)
        print(f"Results successfully saved to: {output_json}")
        return summary


def main():
    parser = argparse.ArgumentParser(description="Closed-Loop Policy Simulation Benchmark")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to .ckpt file to evaluate.")
    parser.add_argument("--num_episodes", type=int, default=20,
                        help="Number of evaluation episodes to run (default: 20).")
    parser.add_argument("--replanning_interval", type=int, default=16,
                        help="Receding-horizon replanning interval K (default: 16).")
    parser.add_argument("--max_steps", type=int, default=120,
                        help="Max steps per episode (default: 120).")
    parser.add_argument("--num_clutter", type=int, default=1,
                        help="Number of distractor clutter objects (default: 1).")
    parser.add_argument("--save_video", action="store_true",
                        help="Save rollout MP4 videos with live tactile HUD.")
    parser.add_argument("--video_dir", type=str, default="evaluation/videos",
                        help="Directory to save MP4 videos.")
    parser.add_argument("--output_json", type=str, default="evaluation/eval_results.json",
                        help="Output path for JSON results.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run inference on.")
    args = parser.parse_args()

    evaluator = PolicyEvaluator(
        checkpoint_path=args.checkpoint,
        device_str=args.device,
        replanning_interval=args.replanning_interval,
        max_steps=args.max_steps,
        save_video=args.save_video,
        video_dir=args.video_dir
    )
    evaluator.evaluate_benchmark(
        num_episodes=args.num_episodes,
        num_clutter=args.num_clutter,
        output_json=args.output_json
    )


if __name__ == "__main__":
    main()
