#!/usr/bin/env python3
"""
DemoGen / MimicGen Snapshot-to-VLA Trajectory Multiplier CLI.

Expands verified human grasp snapshots from `assets/human_grasp_snapshots/` across
randomized workbench poses, clutter configurations, and perturbed initial head gaze,
filtering only MuJoCo physics-verified rollouts into 28-DoF TinyTactVLA v2 HDF5 files.

Usage:
  /home/anurag/miniconda3/envs/dex/bin/python scripts/demogen_from_snapshots.py --snapshot-id my_snap --num-episodes 10
  /home/anurag/miniconda3/envs/dex/bin/python scripts/demogen_from_snapshots.py --all-verified --num-episodes 8
"""

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from physics_grasp_gui import PhysicsGraspStudio
from tactile.human_grasp_snapshots import DEFAULT_SNAPSHOT_DIR, SnapshotLibrary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Multiply human grasp snapshots into verified 28-DoF TinyTactVLA v2 HDF5 episodes"
    )
    parser.add_argument("--snapshot-id", type=str, default="", help="Single snapshot ID to expand")
    parser.add_argument(
        "--all-verified",
        action="store_true",
        help="Expand every verified user snapshot found in --snapshot-dir",
    )
    parser.add_argument("--snapshot-dir", type=str, default=DEFAULT_SNAPSHOT_DIR)
    parser.add_argument("--num-episodes", type=int, default=10, help="Verified episodes per snapshot")
    parser.add_argument("--out-dir", type=str, default="data/tinytact_v2_demogen")
    parser.add_argument("--clutter", type=int, default=1, help="Max random clutter items (0..N)")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument(
        "--improv-level",
        type=float,
        default=0.35,
        help="Controlled improvisation scale [0.0..1.0] around taught keyframes",
    )
    parser.add_argument(
        "--compact-workspace",
        action="store_true",
        help="Sample tighter center workbench XY instead of expanded Franka reach",
    )
    args = parser.parse_args(argv)

    if args.snapshot_id:
        snap_ids = [args.snapshot_id]
    elif args.all_verified:
        all_snaps = SnapshotLibrary.list_snapshots(directory=args.snapshot_dir)
        snap_ids = [s.snapshot_id for s in all_snaps if s.verified and s.source != "archetype_seed"]
        if not snap_ids:
            snap_ids = [s.snapshot_id for s in all_snaps if s.verified]
    else:
        parser.error("Provide either --snapshot-id <ID> or --all-verified")
        return 2

    if not snap_ids:
        print("No matching snapshots found to expand.", flush=True)
        return 0

    studio = PhysicsGraspStudio(show_viewer=False)
    reports = []
    try:
        for idx, sid in enumerate(snap_ids):
            print(f"[{idx + 1}/{len(snap_ids)}] Expanding snapshot '{sid}' -> {args.out_dir}", flush=True)
            rep = studio.generate_demogen_vla_episodes(
                snapshot_id=sid,
                num_episodes=int(args.num_episodes),
                out_dir=str(args.out_dir),
                num_clutter=int(args.clutter),
                expanded_workspace=not bool(args.compact_workspace),
                seed=int(args.seed) + idx * 97,
                snapshot_dir=str(args.snapshot_dir),
                improv_level=float(args.improv_level),
                progress_cb=lambda msg: print(f"  {msg}", flush=True),
            )
            reports.append(rep)
            print(f"  => {rep['status']}", flush=True)
    finally:
        studio.close()

    print(json.dumps({"snapshots_processed": len(reports), "reports": reports}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
