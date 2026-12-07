"""
Multi-Modal Procedural Dataset Converter (HDF5 -> Zarr)

Converts collected multi-modal procedural episodes into a compressed Zarr store
matching the format expected by DexGraspVLA's StreamingReplayBuffer and MaskImageDataset.

Pipeline per episode:
1. Filter for successful demonstrations (attrs['success'] == True).
2. Segment the target object in frame 0 using SAM 2 with adaptive visual point prompts.
3. Track target mask across all timesteps using Cutie (InferenceCore).
4. Convert MuJoCo RGB to BGR for ObsEncoder compatibility.
5. Pack 4-channel rgbm (BGR + binary target mask).
6. Pack 13D right_state (7D arm qpos + 6D hand action) and 13D action (7D arm target + 6D hand target).
7. Store auxiliary multi-modal channels: tactile forces (5D) and canonical embeddings (32D).
8. Append episode boundaries to meta/episode_ends.
"""

import os
import glob
import argparse
import time
from typing import List, Tuple, Optional
import h5py
import numpy as np
import zarr
from numcodecs import Blosc
import cv2
import torch
from torchvision.transforms.functional import to_tensor
import tqdm

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from hydra.core.global_hydra import GlobalHydra
from cutie.inference.inference_core import InferenceCore
from cutie.utils.get_default_model import get_default_model


class ProceduralDatasetConverter:
    def __init__(
        self,
        sam_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        sam_ckpt: str = "sam2_repo/checkpoints/sam2.1_hiera_large.pt",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = torch.device(device)
        print(f"[Converter] Initializing SAM 2 on {self.device}...")
        self.sam = build_sam2(sam_cfg, sam_ckpt, device=self.device)
        self.sam_predictor = SAM2ImagePredictor(self.sam)

        print(f"[Converter] Initializing Cutie tracker on {self.device}...")
        GlobalHydra.instance().clear()
        self.cutie = get_default_model().to(self.device).eval()
        self.processor = InferenceCore(self.cutie, cfg=self.cutie.cfg)
        print("[Converter] Models initialized successfully.")

    def find_initial_target_point(
        self,
        rgb: np.ndarray,
        target_color: str,
        roi_y: Tuple[int, int] = (140, 420),
        roi_x: Tuple[int, int] = (180, 480),
    ) -> np.ndarray:
        """
        Finds the initial target object seed point in pixel space based on
        chromaticity in the table region of interest.
        """
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        roi_mask = np.zeros_like(sat, dtype=bool)
        roi_mask[roi_y[0]:roi_y[1], roi_x[0]:roi_x[1]] = True

        # Colored object on neutral grey table
        color_pixels = (sat > 50) & (val > 40) & roi_mask
        ys, xs = np.where(color_pixels)

        if len(xs) > 20:
            return np.array([[float(np.median(xs)), float(np.median(ys))]])

        # Fallback: center of the workspace table
        return np.array([[320.0, 260.0]])

    def extract_episode_masks(self, head_rgb_frames: np.ndarray, target_color: str) -> np.ndarray:
        """
        Generates binary target object masks for all timesteps of an episode
        using SAM 2 (frame 0) + Cutie video tracking (frames 1..T-1).
        """
        num_frames = len(head_rgb_frames)
        masks = np.zeros((num_frames, 480, 640), dtype=np.uint8)

        # 1. Segment frame 0 with SAM 2
        frame0_rgb = head_rgb_frames[0]
        self.sam_predictor.set_image(frame0_rgb)
        prompt_point = self.find_initial_target_point(frame0_rgb, target_color)
        point_labels = np.array([1], dtype=np.int32)

        pred_masks, scores, _ = self.sam_predictor.predict(
            point_coords=prompt_point,
            point_labels=point_labels,
            multimask_output=True,
        )
        best_mask = pred_masks[np.argmax(scores)].astype(np.uint8)
        masks[0] = best_mask

        # 2. Track across frames 1..num_frames-1 with Cutie
        self.processor.clear_memory()
        with torch.no_grad():
            t0 = to_tensor(frame0_rgb).to(self.device).float()
            init_mask_t = torch.from_numpy(best_mask).to(self.device)
            # Register object id=1 in Cutie memory
            prob = self.processor.step(t0, init_mask_t, objects=[1])

            for t in range(1, num_frames):
                frame_t = head_rgb_frames[t]
                ti = to_tensor(frame_t).to(self.device).float()
                prob = self.processor.step(ti)
                mask_t = self.processor.output_prob_to_mask(prob)
                masks[t] = (mask_t.cpu().numpy() > 0).astype(np.uint8)

        self.processor.clear_memory()
        return masks

    def convert_dataset(
        self,
        input_dir: str,
        output_zarr_path: str,
        max_episodes: Optional[int] = None,
        include_failed: bool = False,
    ):
        """
        Reads HDF5 files from input_dir and saves processed data into output_zarr_path.
        """
        files = sorted(glob.glob(os.path.join(input_dir, "episode_*.h5")))
        if not files:
            raise FileNotFoundError(f"No episode_*.h5 files found in {input_dir}")

        print(f"[Converter] Found {len(files)} total episode files in {input_dir}.")

        # Collect successful episodes
        valid_files = []
        for fpath in files:
            with h5py.File(fpath, "r") as f:
                is_success = bool(f.attrs.get("success", False))
                if is_success or include_failed:
                    valid_files.append(fpath)

        if max_episodes is not None:
            valid_files = valid_files[:max_episodes]

        print(f"[Converter] Selected {len(valid_files)} demonstrations for conversion.")

        # Create Zarr store
        os.makedirs(output_zarr_path, exist_ok=True)
        store = zarr.open(output_zarr_path, mode="w")
        data_grp = store.create_group("data")
        meta_grp = store.create_group("meta")

        # Compression codecs
        img_compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)

        # Initialize extensible Zarr arrays
        rgbm_arr = data_grp.zeros(
            "rgbm",
            shape=(0, 480, 640, 4),
            chunks=(1, 480, 640, 4),
            dtype="uint8",
            compressor=img_compressor,
        )
        wrist_arr = data_grp.zeros(
            "right_cam_img",
            shape=(0, 480, 640, 3),
            chunks=(1, 480, 640, 3),
            dtype="uint8",
            compressor=img_compressor,
        )
        state_arr = data_grp.zeros(
            "right_state",
            shape=(0, 13),
            chunks=(100, 13),
            dtype="float32",
        )
        action_arr = data_grp.zeros(
            "action",
            shape=(0, 13),
            chunks=(100, 13),
            dtype="float32",
        )
        tactile_arr = data_grp.zeros(
            "tactile",
            shape=(0, 5),
            chunks=(100, 5),
            dtype="float32",
        )
        embedding_arr = data_grp.zeros(
            "canonical_embeddings",
            shape=(0, 32),
            chunks=(100, 32),
            dtype="float32",
        )

        episode_ends = []
        total_steps = 0

        pbar = tqdm.tqdm(valid_files, desc="Converting Episodes")
        for ep_idx, fpath in enumerate(pbar):
            with h5py.File(fpath, "r") as f:
                head_rgb = f["observations/head_rgb"][:]        # (T, 480, 640, 3)
                wrist_rgb = f["observations/wrist_rgb"][:]      # (T, 480, 640, 3)
                arm_qpos = f["observations/arm_qpos"][:]        # (T, 7)
                hand_action = f["observations/hand_action"][:]  # (T, 6)
                future_hand = f["actions/future_hand_targets"][:] # (T, 16, 6)
                tactile = f["observations/tactile_forces"][:]   # (T, 5)
                embeddings = f["language/canonical_embeddings"][:] # (T, 32)
                target_color = str(f.attrs.get("target_color", "crimson"))
                target_shape = str(f.attrs.get("target_shape", "object"))

            T = len(head_rgb)

            # 1. Segment target object across all T timesteps
            masks = self.extract_episode_masks(head_rgb, target_color)

            # 2. Convert RGB to BGR (ObsEncoder convention) and combine with mask
            head_bgr = head_rgb[..., ::-1]
            wrist_bgr = wrist_rgb[..., ::-1]

            rgbm = np.concatenate([head_bgr, masks[..., None]], axis=-1).astype(np.uint8)
            wrist_img = wrist_bgr.astype(np.uint8)

            # 3. Form 13D proprioceptive state: [arm_qpos (7D), hand_action (6D)]
            st_13d = np.concatenate([arm_qpos, hand_action], axis=-1).astype(np.float32)

            # 4. Form 13D target action: [target_arm_qpos (7D), target_hand (6D)]
            # Target arm is 1-step lookahead arm position; target hand is next commanded hand target
            target_arm = np.zeros_like(arm_qpos)
            target_arm[:-1] = arm_qpos[1:]
            target_arm[-1] = arm_qpos[-1]
            target_hand = future_hand[:, 0, :]  # (T, 6)
            act_13d = np.concatenate([target_arm, target_hand], axis=-1).astype(np.float32)

            # 5. Append to Zarr arrays
            rgbm_arr.append(rgbm)
            wrist_arr.append(wrist_img)
            state_arr.append(st_13d)
            action_arr.append(act_13d)
            tactile_arr.append(tactile.astype(np.float32))
            embedding_arr.append(embeddings.astype(np.float32))

            total_steps += T
            episode_ends.append(total_steps)

            pbar.set_postfix({
                "ep": ep_idx + 1,
                "shape": target_shape,
                "steps": total_steps,
            })

        # Save episode boundaries
        meta_grp.create_dataset("episode_ends", data=np.array(episode_ends, dtype=np.int64))

        print(f"\n[Converter] Successfully converted {len(valid_files)} episodes into Zarr format:")
        print(f"  Target Zarr Path : {output_zarr_path}")
        print(f"  Total Timesteps  : {total_steps}")
        print(f"  Episodes Processed: {len(episode_ends)}")
        print(f"  rgbm shape       : {rgbm_arr.shape}")
        print(f"  right_cam_img    : {wrist_arr.shape}")
        print(f"  action shape     : {action_arr.shape}")
        print(f"  right_state shape: {state_arr.shape}")
        print(f"  tactile shape    : {tactile_arr.shape}")
        print(f"  embeddings shape : {embedding_arr.shape}")


def main():
    parser = argparse.ArgumentParser(description="Convert procedural HDF5 dataset to Zarr store.")
    parser.add_argument("--input_dir", type=str, default="data/procedural_dataset",
                        help="Input directory containing episode_*.h5 files.")
    parser.add_argument("--output_dir", type=str, default="data/procedural_zarr",
                        help="Output directory for Zarr replay buffer.")
    parser.add_argument("--max_episodes", type=int, default=None,
                        help="Maximum number of episodes to process (for quick testing).")
    parser.add_argument("--include_failed", action="store_true",
                        help="Include failed episodes as negative examples.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device for SAM 2 and Cutie (cuda or cpu).")
    args = parser.parse_args()

    converter = ProceduralDatasetConverter(device=args.device)
    converter.convert_dataset(
        input_dir=args.input_dir,
        output_zarr_path=args.output_dir,
        max_episodes=args.max_episodes,
        include_failed=args.include_failed,
    )


if __name__ == "__main__":
    main()
