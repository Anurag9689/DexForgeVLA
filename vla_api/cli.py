"""
Command-line closed-loop VLA evaluator for DexGraspVLA Studio.

Examples:
  # 1. Smoke-test with built-in zero-delta HoldPosePolicy
  python -m vla_api.cli --policy hold --object soda_can --steps 20 --no-render

  # 2. Connect an external VLA running behind `vla_api.server`
  python -m vla_api.cli --policy http://127.0.0.1:8000 --object bottle --instruction "pick up the bottle" --steps 80

  # 3. Connect your custom Python VLA class directly
  python -m vla_api.cli --policy my_pkg.my_vla:MyVLA --object usdcraft:ds_R048_06 --save-video rollout.mp4
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

from vla_api.env_bridge import DexGraspEnvBridge, run_vla_rollout
from vla_api.policy import load_vla_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate any local or remote HTTP VLA policy in DexGraspVLA Studio")
    parser.add_argument(
        "--policy",
        type=str,
        default="hold",
        help="Registered name ('hold', 'tinytact'), 'module.path:ClassName', or 'http://host:port'",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path for local policy")
    parser.add_argument("--object", type=str, default="soda_can", help="Procedural shape or USDCraft asset ID")
    parser.add_argument("--instruction", type=str, default="pick up the object", help="Language task instruction")
    parser.add_argument("--seed", type=int, default=42, help="Scene spawn seed")
    parser.add_argument("--clutter", type=int, default=0, help="Number of clutter objects")
    parser.add_argument("--steps", type=int, default=60, help="Max control steps")
    parser.add_argument("--substeps", type=int, default=10, help="MuJoCo physics substeps per control step")
    parser.add_argument("--exec-horizon", type=int, default=None, help="Action chunk steps executed per predict()")
    parser.add_argument("--no-shield", action="store_true", help="Disable TactileSafetyShield")
    parser.add_argument("--no-auto-head", action="store_true", help="Disable auto active-gaze tracking for 13D/25D VLAs")
    parser.add_argument("--no-render", action="store_true", help="Disable offscreen camera rendering (faster state-only test)")
    parser.add_argument("--save-video", type=str, default=None, help="Optional MP4 path to record head camera")
    args = parser.parse_args()

    from physics_grasp_gui import PhysicsGraspStudio

    kwargs: Dict[str, Any] = {}
    if args.checkpoint:
        kwargs["checkpoint"] = args.checkpoint
    policy = load_vla_policy(args.policy, **kwargs)
    studio = PhysicsGraspStudio(show_viewer=False)
    try:
        studio.spawn_scene(shape_choice=args.object, seed=args.seed, num_clutter=args.clutter)
        bridge = DexGraspEnvBridge(
            studio=studio,
            use_safety_shield=not args.no_shield,
            auto_track_head=not args.no_auto_head,
            physics_substeps=args.substeps,
            render_cameras=not args.no_render,
        )
        result = run_vla_rollout(
            policy=policy,
            bridge=bridge,
            instruction=args.instruction,
            max_steps=args.steps,
            exec_horizon=args.exec_horizon,
            reset_robot=False,
            save_video_path=args.save_video,
        )
        print(json.dumps(result.summary_dict(), indent=2))
    finally:
        policy.close()
        studio.close()


if __name__ == "__main__":
    main()
