"""
CLI Runner for Multi-Modal Dataset Collection.

Usage:
    # Collect 5 procedural episodes with PromptDA depth refinement:
    python3 -m training.run_data_collection --num_episodes 5 --output_dir data/procedural_dataset

    # Inspect a saved episode:
    python3 -m training.run_data_collection --inspect data/procedural_dataset/episode_00000.h5
"""

import argparse
import time
import os
import h5py
import numpy as np

from training.dataset_generator import MultiModalDatasetGenerator


def inspect_episode(filepath: str):
    """Displays detailed summary statistics of a recorded demonstration episode."""
    if not os.path.exists(filepath):
        print(f"Error: File '{filepath}' does not exist.")
        return

    print(f"\n{'=' * 65}")
    print(f"Inspection Summary: {filepath}")
    print(f"{'=' * 65}")

    with h5py.File(filepath, "r") as f:
        print("Root Attributes (Metadata):")
        for k, v in f.attrs.items():
            print(f"  {k}: {v}")

        print("\nObservations Group:")
        if "observations" in f:
            for k in f["observations"]:
                dset = f["observations"][k]
                print(f"  {k:20s}: shape={dset.shape}, dtype={dset.dtype}")

        print("\nActions Group:")
        if "actions" in f:
            for k in f["actions"]:
                dset = f["actions"][k]
                print(f"  {k:20s}: shape={dset.shape}, dtype={dset.dtype}")

        print("\nLanguage Annotations:")
        if "language" in f:
            clauses = f["language/canonical_clauses"][:]
            print(f"  Total annotated timesteps: {len(clauses)}")
            print(f"  Initial clause: {clauses[0].decode('utf-8') if isinstance(clauses[0], bytes) else clauses[0]}")
            print(f"  Final clause:   {clauses[-1].decode('utf-8') if isinstance(clauses[-1], bytes) else clauses[-1]}")
            if "canonical_embeddings" in f["language"]:
                emb = f["language/canonical_embeddings"]
                print(f"  Conditioning vector shape: {emb.shape}")

        if "observations/tactile_forces" in f:
            tactile = f["observations/tactile_forces"][:]
            max_forces = np.max(tactile, axis=0)
            print(f"\nTactile Force Peak across Digits (N):")
            print(f"  [Thumb: {max_forces[0]:.2f}N, Index: {max_forces[1]:.2f}N, Middle: {max_forces[2]:.2f}N, Ring: {max_forces[3]:.2f}N, Little: {max_forces[4]:.2f}N]")

    print(f"{'=' * 65}\n")


def main():
    parser = argparse.ArgumentParser(description="Multi-Modal Dataset Collection for DexGraspVLA & DiT")
    parser.add_argument("--num_episodes", type=int, default=5, help="Number of complete demonstration episodes to collect")
    parser.add_argument("--output_dir", type=str, default="data/procedural_dataset", help="Output directory for HDF5 dataset")
    parser.add_argument("--depth_model", type=str, default="depth-anything/prompt-depth-anything-vits-transparent",
                        help="HuggingFace model ID for PromptDA depth completion")
    parser.add_argument("--record_hz", type=int, default=20, help="Downsampled observation recording rate in Hz")
    parser.add_argument("--num_clutter", type=int, default=1, help="Number of procedural clutter objects on table")
    parser.add_argument("--no_promptda", action="store_true", help="Disable neural depth refinement for faster test collection")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")
    parser.add_argument("--inspect", type=str, default=None, help="Inspect a recorded HDF5 episode file and exit")
    args = parser.parse_args()

    if args.inspect:
        inspect_episode(args.inspect)
        return

    print(f"\n=== Starting Multi-Modal Procedural Data Collection ({args.num_episodes} episodes) ===")
    print(f"Target Output Directory : {args.output_dir}")
    print(f"Depth Enhancement Model : {'Disabled' if args.no_promptda else args.depth_model}")
    print(f"Recording Frequency     : {args.record_hz} Hz")
    print(f"Clutter Density         : {args.num_clutter} items\n")

    generator = MultiModalDatasetGenerator(
        output_dir=args.output_dir,
        depth_model=args.depth_model,
        use_promptda=not args.no_promptda,
        rng_seed=args.seed
    )

    start_total_time = time.time()
    success_count = 0

    for idx in range(args.num_episodes):
        t0 = time.time()
        print(f"--- Collecting Episode [{idx + 1}/{args.num_episodes}] ---")
        episode_data = generator.collect_episode_trajectory(
            episode_idx=idx,
            num_clutter=args.num_clutter,
            record_frequency_hz=args.record_hz
        )

        filename = f"episode_{idx:05d}.h5"
        filepath = generator.save_episode_h5(episode_data, filename)
        elapsed = time.time() - t0

        meta = episode_data["metadata"]
        if meta["success"]:
            success_count += 1

        print(f"[{idx + 1}/{args.num_episodes}] Saved {filename} ({elapsed:.1f}s) | "
              f"Target: {meta['target_shape']} ({meta['target_color']}) | "
              f"Timesteps: {meta['total_timesteps']} | "
              f"Task Success: {meta['success']}")

    total_time = time.time() - start_total_time
    success_rate = (success_count / max(1, args.num_episodes)) * 100.0
    print(f"\n{'=' * 65}")
    print(f"Data Collection Complete:")
    print(f"  Episodes Collected : {args.num_episodes}")
    print(f"  Success Rate       : {success_rate:.1f}% ({success_count}/{args.num_episodes})")
    print(f"  Total Duration     : {total_time:.1f}s (Avg: {total_time / max(1, args.num_episodes):.1f}s/ep)")
    print(f"  Output Directory   : {args.output_dir}")
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    main()
