#!/usr/bin/env python3
"""
Verified 25-DoF Tactile-Guarded Grasp-and-Lift Demo Collector for TinyTactVLA.

Uses `ProceduralGraspPlanner` (Damped Least-Squares 6-DoF IK + Shadow Hand wrap
synergies) + `TactileSafetyShield` to collect clean, smooth, physically verified
25-DoF grasping & lifting episodes in `franka_shadow_scene.xml`.

Strict Quality Gate:
  An episode is ONLY saved if:
    1. The target object genuinely lifts and stays elevated (>= 8 cm above tabletop)
       through the end of the mid-air hold phase.
    2. Hand tactile sensors confirm physical grasp contact.
    3. Zero dangerous self-collisions (hand-to-arm / arm-to-arm) occur.

Saved HDF5 episodes match `MuJoCoTactile25DDataset` 1:1 (head+wrist 224x224 RGB,
25-DoF proprio & commanded actions, full 28-zone tactile suite, gravity-free wrench,
7D arm torques, and hierarchical self-collision flags).
"""

import os

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import argparse
import glob
import re
import time
from typing import Dict, Optional, Tuple

import cv2
import h5py
import mujoco
import numpy as np

from mujoco_interface import MuJoCoInterface
from tactile.tactile_sensor_suite import TactileSafetyShield
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER
from teleop.retargeting import apply_hand_18d_to_qpos
from training.procedural_grasp_planner import ProceduralGraspPlanner


def _cosine_interp(start: np.ndarray, end: np.ndarray, num_steps: int) -> np.ndarray:
    """Smooth minimum-jerk-like cosine-eased trajectory between start and end."""
    num_steps = max(2, int(num_steps))
    t = np.linspace(0.0, 1.0, num_steps, dtype=np.float64)
    alpha = 0.5 * (1.0 - np.cos(np.pi * t))
    return start[None, :] + alpha[:, None] * (end - start)[None, :]


def _find_next_episode_idx(output_dir: str) -> int:
    os.makedirs(output_dir, exist_ok=True)
    max_idx = 0
    for path in glob.glob(os.path.join(output_dir, "episode_*.h5")):
        m = re.search(r"episode_(\d+)\.h5$", os.path.basename(path))
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def reset_scene_for_grasp(
    sim: MuJoCoInterface,
    planner: ProceduralGraspPlanner,
    soda_xy: Tuple[float, float],
    chips_xy: Tuple[float, float],
    arm_jitter: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically resets robot to FRANKA_HOME + HAND_PRE_TOP_18D and settles tabletop objects."""
    start_arm = planner.FRANKA_HOME.copy()
    if arm_jitter is not None:
        start_arm = np.clip(start_arm + arm_jitter, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
    start_hand = planner.HAND_PRE_TOP_18D.copy()

    hand_qpos_idx = np.array(
        [int(sim.model.jnt_qposadr[j]) for j in range(sim.model.njnt) if sim.model.joint(j).name.startswith("rh_")],
        dtype=np.int32,
    )
    with sim.data_lock:
        sim.data.qpos[sim.arm_joint_ids] = start_arm
        if len(hand_qpos_idx) > 0:
            sim.data.qpos[hand_qpos_idx] = 0.0
            apply_hand_18d_to_qpos(sim.model, sim.data, start_hand)
        sim.data.qvel[:] = 0.0
        sim.data.ctrl[sim.arm_actuator_ids] = start_arm
        sim.data.ctrl[sim.hand_actuator_ids] = start_hand
        mujoco.mj_forward(sim.model, sim.data)

    sim.place_objects(soda_xy=list(soda_xy), chips_xy=list(chips_xy))
    with sim.data_lock:
        sim.data.qpos[sim.arm_joint_ids] = start_arm
        sim.data.ctrl[sim.arm_actuator_ids] = start_arm
        sim.data.ctrl[sim.hand_actuator_ids] = start_hand
        sim.data.qvel[sim.arm_joint_ids] = 0.0
        for _ in range(20):
            mujoco.mj_step(sim.model, sim.data)
    return start_arm, start_hand


def collect_verified_grasp_episode(
    sim: MuJoCoInterface,
    planner: ProceduralGraspPlanner,
    shield: TactileSafetyShield,
    soda_xy: Tuple[float, float],
    chips_xy: Tuple[float, float],
    rng: np.random.Generator,
    z_offset: float = 0.105,
    img_size: int = 224,
    substeps_per_tick: int = 12,
    use_tight_wrap: bool = False,
    noise_std: float = 0.0,
    task_text: str = "reach, grasp and lift the soda can",
) -> Dict[str, object]:
    """Executes one smooth 5-phase 25-DoF grasp-and-lift trajectory and records full observations."""
    arm_jitter = rng.normal(0.0, 0.012, size=7)
    start_arm, start_hand = reset_scene_for_grasp(sim, planner, soda_xy, chips_xy, arm_jitter=arm_jitter)

    init_q25, _ = sim.get_full_25d_state()
    shield.reset(init_q25)

    soda_init_pos = sim.get_body_pos("soda_can").copy()

    # Solve smooth 6-DoF IK for grasp contact + pre-grasp/lift standoff
    q_grasp, q_pre = planner.solve_grasp_ik(soda_init_pos, z_offset=z_offset)

    # Blend wrap target for firm cylinder retention without over-squeezing
    hand_open = planner.HAND_PRE_TOP_18D.copy()
    if use_tight_wrap:
        hand_close = np.clip(
            0.55 * planner.HAND_GRASP_WRAP_18D + 0.45 * planner.HAND_GRASP_TIGHT_WRAP_18D,
            SHADOW_ACT_LOWER,
            SHADOW_ACT_UPPER,
        )
    else:
        hand_close = np.clip(
            0.75 * planner.HAND_GRASP_WRAP_18D + 0.25 * planner.HAND_GRASP_TIGHT_WRAP_18D,
            SHADOW_ACT_LOWER,
            SHADOW_ACT_UPPER,
        )

    # 5-phase smooth trajectory (84 ticks total @ 12 substeps/tick = 2.02s sim time)
    # Lift smoothly above tabletop (`q_lift` blends standoff `q_pre` with high `FRANKA_HOME`)
    q_lift = np.clip(0.55 * q_pre + 0.45 * planner.FRANKA_HOME, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
    n_approach = 18
    n_descend = 16
    n_close = 16
    n_lift = 24
    n_hold = 10

    arm_traj = np.vstack([
        _cosine_interp(start_arm, q_pre, n_approach),
        _cosine_interp(q_pre, q_grasp, n_descend),
        np.tile(q_grasp, (n_close, 1)),
        _cosine_interp(q_grasp, q_lift, n_lift),
        np.tile(q_lift, (n_hold, 1)),
    ])
    hand_traj = np.vstack([
        np.tile(hand_open, (n_approach + n_descend, 1)),
        _cosine_interp(hand_open, hand_close, n_close),
        np.tile(hand_close, (n_lift + n_hold, 1)),
    ])
    total_steps = len(arm_traj)

    head_rgbs = []
    wrist_rgbs = []
    qpos_25s = []
    qvel_25s = []
    act_25s = []
    tac_zones = []
    wrist_fts = []
    ext_wrenches = []
    arm_torques = []
    self_cols = []

    shield_triggers = 0
    contact_steps = 0
    dangerous_self_cols = 0
    max_hand_force = 0.0
    soda_peak_z = float(soda_init_pos[2])
    ou_state = np.zeros(7, dtype=np.float64)

    for step in range(total_steps):
        h_img = sim.get_camera_image("head_camera", blocking=True)
        w_img = sim.get_camera_image("wrist_camera", blocking=True)
        if h_img.shape[0] != img_size or h_img.shape[1] != img_size:
            h_img = cv2.resize(h_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
            w_img = cv2.resize(w_img, (img_size, img_size), interpolation=cv2.INTER_AREA)

        q25, qv25 = sim.get_full_25d_state()
        tac_obs = sim.get_structured_tactile()
        if tac_obs.total_hand_normal_force > 0.15:
            contact_steps += 1
        max_hand_force = max(max_hand_force, float(tac_obs.total_hand_normal_force))
        if tac_obs.self_collision["has_dangerous_self_collision"]:
            dangerous_self_cols += 1

        raw_25d = np.concatenate([arm_traj[step], hand_traj[step]])
        safe_25d, triggered, _ = shield.filter_action(raw_25d, q25, tac_obs)
        if triggered:
            shield_triggers += 1

        head_rgbs.append(h_img)
        wrist_rgbs.append(w_img)
        qpos_25s.append(q25)
        qvel_25s.append(qv25)
        act_25s.append(safe_25d.astype(np.float32))
        tac_zones.append(tac_obs.zones)
        wrist_fts.append(tac_obs.wrist_ft_raw)
        ext_wrenches.append(tac_obs.hand_ext_wrench)
        arm_torques.append(tac_obs.arm_torques)
        self_cols.append(tac_obs.self_collision_flags_3d)

        exec_25d = safe_25d.copy()
        if noise_std > 0.0:
            # Slow Ornstein-Uhlenbeck perturbation on EXECUTED arm command only; recorded label stays clean,
            # so the policy learns to recover to the nominal trajectory from off-nominal states (DART-style).
            ou_state = 0.85 * ou_state + rng.normal(0.0, noise_std, size=7)
            if step >= n_approach + n_descend:  # no perturbation during final descend/grasp/lift
                ou_state *= 0.0
            exec_25d[:7] = np.clip(exec_25d[:7] + ou_state, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)

        with sim.data_lock:
            sim.apply_action(exec_25d[:7], exec_25d[7:], infer_enabled=True)
            for _ in range(substeps_per_tick):
                sim.step()

        soda_z_now = float(sim.get_body_pos("soda_can")[2])
        soda_peak_z = max(soda_peak_z, soda_z_now)

    soda_final_pos = sim.get_body_pos("soda_can").copy()
    lift_height_m = float(soda_final_pos[2] - soda_init_pos[2])
    peak_lift_m = float(soda_peak_z - soda_init_pos[2])

    success = (
        lift_height_m >= 0.10
        and soda_peak_z >= 0.12
        and dangerous_self_cols == 0
        and max_hand_force >= 0.3
    )

    return {
        "head_rgb": np.stack(head_rgbs, axis=0),
        "wrist_rgb": np.stack(wrist_rgbs, axis=0),
        "qpos_25d": np.stack(qpos_25s, axis=0),
        "qvel_25d": np.stack(qvel_25s, axis=0),
        "action_25d": np.stack(act_25s, axis=0),
        "tactile_zones": np.stack(tac_zones, axis=0),
        "wrist_ft_raw": np.stack(wrist_fts, axis=0),
        "hand_ext_wrench": np.stack(ext_wrenches, axis=0),
        "arm_torques": np.stack(arm_torques, axis=0),
        "self_collision": np.stack(self_cols, axis=0),
        "task_text": task_text,
        "episode_type": "verified_grasp_lift",
        "shield_triggers": int(shield_triggers),
        "contact_steps": int(contact_steps),
        "dangerous_self_collisions": int(dangerous_self_cols),
        "max_hand_force_N": float(max_hand_force),
        "soda_init_xy": np.asarray(soda_xy, dtype=np.float32),
        "soda_init_z": float(soda_init_pos[2]),
        "soda_peak_z": float(soda_peak_z),
        "soda_final_z": float(soda_final_pos[2]),
        "lift_height_m": float(lift_height_m),
        "peak_lift_m": float(peak_lift_m),
        "success": bool(success),
    }


def save_grasp_episode(ep_data: Dict[str, object], filepath: str) -> str:
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with h5py.File(filepath, "w") as f:
        obs_g = f.create_group("observations")
        act_g = f.create_group("actions")
        obs_g.create_dataset("head_rgb", data=ep_data["head_rgb"], compression="gzip", compression_opts=3)
        obs_g.create_dataset("wrist_rgb", data=ep_data["wrist_rgb"], compression="gzip", compression_opts=3)
        obs_g.create_dataset("qpos_25d", data=ep_data["qpos_25d"])
        obs_g.create_dataset("qvel_25d", data=ep_data["qvel_25d"])
        obs_g.create_dataset("tactile_zones", data=ep_data["tactile_zones"])
        obs_g.create_dataset("wrist_ft_raw", data=ep_data["wrist_ft_raw"])
        obs_g.create_dataset("hand_ext_wrench", data=ep_data["hand_ext_wrench"])
        obs_g.create_dataset("arm_torques", data=ep_data["arm_torques"])
        obs_g.create_dataset("self_collision", data=ep_data["self_collision"])
        act_g.create_dataset("action_25d", data=ep_data["action_25d"])

        f.attrs["task_text"] = str(ep_data["task_text"])
        f.attrs["episode_type"] = str(ep_data["episode_type"])
        f.attrs["shield_triggers"] = int(ep_data["shield_triggers"])
        f.attrs["contact_steps"] = int(ep_data["contact_steps"])
        f.attrs["max_hand_force_N"] = float(ep_data["max_hand_force_N"])
        f.attrs["soda_init_xy"] = ep_data["soda_init_xy"]
        f.attrs["lift_height_m"] = float(ep_data["lift_height_m"])
        f.attrs["soda_peak_z"] = float(ep_data["soda_peak_z"])
        f.attrs["soda_final_z"] = float(ep_data["soda_final_z"])
        f.attrs["total_timesteps"] = int(ep_data["qpos_25d"].shape[0])
        f.attrs["source"] = "grasp_demo_collector"
    return filepath


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect verified 25-DoF Grasp-and-Lift HDF5 Demos")
    parser.add_argument("--xml", type=str, default="franka_shadow_scene.xml")
    parser.add_argument("--output_dir", type=str, default="data/grasp_proof_dataset")
    parser.add_argument("--episodes", type=int, default=24, help="Number of verified successful episodes to save")
    parser.add_argument("--max_attempts", type=int, default=60)
    parser.add_argument("--z_offset", type=float, default=0.105)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--noise_std", type=float, default=0.02, help="OU perturbation std (rad) on every 2nd episode")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    sim = MuJoCoInterface(xml_path=args.xml, soda_pos=[0.24, 0.0], chips_pos=[0.28, -0.18])
    planner = ProceduralGraspPlanner(sim.model)
    shield = TactileSafetyShield()

    start_idx = _find_next_episode_idx(args.output_dir)
    saved = 0
    attempts = 0
    t0 = time.monotonic()

    try:
        while saved < args.episodes and attempts < args.max_attempts:
            attempts += 1
            soda_xy = (
                round(float(rng.uniform(0.19, 0.28)), 3),
                round(float(rng.uniform(-0.08, 0.14)), 3),
            )
            chips_xy = (
                round(float(rng.uniform(0.22, 0.30)), 3),
                round(float(rng.uniform(-0.24, -0.16)), 3),
            )
            ep = collect_verified_grasp_episode(
                sim=sim,
                planner=planner,
                shield=shield,
                soda_xy=soda_xy,
                chips_xy=chips_xy,
                rng=rng,
                z_offset=args.z_offset,
                img_size=args.img_size,
                use_tight_wrap=(attempts % 2 == 1),
                noise_std=(args.noise_std if attempts % 2 == 0 else 0.0),
            )
            status = "PASS" if ep["success"] else "SKIP"
            print(
                f"[GraspDemo] attempt {attempts:2d} [{status}] | soda={soda_xy} | "
                f"init_z={ep['soda_init_z']:.3f} peak_z={ep['soda_peak_z']:.3f} final_z={ep['soda_final_z']:.3f} "
                f"(lift={ep['lift_height_m']*100:+.1f}cm) | maxF={ep['max_hand_force_N']:.1f}N | "
                f"contact={ep['contact_steps']} | shield={ep['shield_triggers']} | sc={ep['dangerous_self_collisions']}"
            )
            if ep["success"]:
                fpath = os.path.join(args.output_dir, f"episode_{start_idx + saved:04d}.h5")
                save_grasp_episode(ep, fpath)
                saved += 1
    finally:
        sim.close()

    print(
        f"[GraspDemo] Saved {saved}/{args.episodes} verified grasp-and-lift episodes "
        f"({attempts} attempts, {time.monotonic() - t0:.1f}s) -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
