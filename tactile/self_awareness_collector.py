#!/usr/bin/env python3
"""
Autonomous Self-Supervised Embodiment & Tactile Exploration Collector.

Runs headless MuJoCo episodes combining smooth workspace reaches, wrist twists,
18-DoF finger synergies (open/pinch/wrap/splay), object-directed touches/pushes/wraps,
and boundary probing guarded by `TactileSafetyShield`.

Records 224x224 head+wrist RGB, full 25-DoF proprioception & actions, and the
28-zone canonical tactile suite into HDF5 episodes for:
  - Stage 1 local RTX 3050 PoC & self-awareness world-model verification
  - Stage 2 FSQ-LAM co-training (20% MuJoCo alignment mix)
  - Stage 3 25-DoF Flow Matching & Auxiliary Tactile Distillation
"""

import os

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import argparse
import glob
import math
import re
import time
from typing import Dict, List, Optional, Tuple

import cv2
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from mujoco_interface import MuJoCoInterface
from tactile.tactile_sensor_suite import TactileSafetyShield
from teleop import (
    FRANKA_ACT_LOWER,
    FRANKA_ACT_UPPER,
    SHADOW_ACT_LOWER,
    SHADOW_ACT_UPPER,
    TeleopConfig,
    TeleopIKSolver,
    load_initial_actuators,
)
from teleop.retargeting import R_PALM_TOPDOWN_BASE, apply_hand_18d_to_qpos


def _sample_hand_gesture_18d(rng: np.random.Generator, mode: str) -> np.ndarray:
    """Samples anatomically plausible 18-DoF Shadow Hand postures."""
    h = np.zeros(18, dtype=np.float64)
    if mode == "open":
        # Open hand with mild random splay
        for idx in (5, 8, 11, 15):
            h[idx] = float(rng.uniform(-0.18, 0.18))
        h[0] = float(rng.uniform(-0.5, 0.0))
        h[1] = float(rng.uniform(0.1, 0.5))
    elif mode == "pinch":
        s = float(rng.uniform(0.55, 1.0))
        h[0] = 0.65 * s
        h[1] = 0.95 * s
        h[2] = 0.15 * s
        h[3] = 0.35 * s
        h[4] = 0.65 * s
        h[6] = 0.85 * s
        h[7] = 1.45 * s
        # Keep middle/ring/little lightly curled
        for m_i, t_i in ((9, 10), (12, 13), (16, 17)):
            h[m_i] = 0.35 * s
            h[t_i] = 0.55 * s
    elif mode == "wrap":
        s = float(rng.uniform(0.65, 1.0))
        h[0] = 0.55 * s
        h[1] = 0.90 * s
        h[3] = 0.40 * s
        h[4] = 0.70 * s
        h[14] = 0.35 * s
        for m_i, t_i in ((6, 7), (9, 10), (12, 13), (16, 17)):
            h[m_i] = float(rng.uniform(0.75, 1.25)) * s
            h[t_i] = float(rng.uniform(1.30, 2.40)) * s
    else:  # random_smooth
        h = rng.uniform(SHADOW_ACT_LOWER * 0.5, SHADOW_ACT_UPPER * 0.7)
    return np.clip(h, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)


def _find_next_episode_idx(output_dir: str) -> int:
    os.makedirs(output_dir, exist_ok=True)
    max_idx = 0
    for path in glob.glob(os.path.join(output_dir, "episode_*.h5")):
        m = re.search(r"episode_(\d+)\.h5$", os.path.basename(path))
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def collect_self_awareness_episode(
    sim: MuJoCoInterface,
    ik_solver: TeleopIKSolver,
    shield: TactileSafetyShield,
    base_arm_7d: np.ndarray,
    rng: np.random.Generator,
    episode_type: str = "object_interact",
    num_steps: int = 80,
    img_size: int = 224,
    substeps_per_tick: int = 12,
    render_rgb: bool = True,
) -> Dict[str, object]:
    """Executes one autonomous 25-DoF exploration episode and returns buffered arrays."""
    sim.randomize_objects()

    # Reset arm near base posture with small jitter
    start_arm = np.clip(
        base_arm_7d + rng.normal(0.0, 0.08, size=7),
        FRANKA_ACT_LOWER,
        FRANKA_ACT_UPPER,
    )
    start_hand = _sample_hand_gesture_18d(rng, "open")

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
        for _ in range(25):
            mujoco.mj_step(sim.model, sim.data)

    ik_solver.reset(start_arm, nullspace_ref=base_arm_7d)
    init_q25, _ = sim.get_full_25d_state()
    shield.reset(init_q25)

    # Choose 3-4 waypoints based on exploration mode
    target_obj_name = str(rng.choice(["soda_can", "chips_packet"]))
    obj_pos = sim.get_body_pos(target_obj_name)

    waypoints_pos: List[np.ndarray] = []
    waypoints_rot: List[np.ndarray] = []
    waypoints_hand: List[np.ndarray] = []

    if episode_type == "object_interact":
        task_text = f"reach, touch, wrap and lift the {target_obj_name.replace('_', ' ')}"
        yaw0 = float(rng.uniform(-0.8, 0.8))
        r0 = Rotation.from_euler("z", yaw0).as_matrix() @ R_PALM_TOPDOWN_BASE
        grasp_mode = str(rng.choice(["wrap", "pinch"]))
        # 1. Hover above object
        waypoints_pos.append(np.array([obj_pos[0], obj_pos[1], obj_pos[2] + 0.16]))
        waypoints_rot.append(r0)
        waypoints_hand.append(_sample_hand_gesture_18d(rng, "open"))
        # 2. Descend onto object
        waypoints_pos.append(np.array([obj_pos[0], obj_pos[1], max(0.055, obj_pos[2] + 0.03)]))
        waypoints_rot.append(r0)
        waypoints_hand.append(_sample_hand_gesture_18d(rng, "open"))
        # 3. Close fingers around object
        waypoints_pos.append(np.array([obj_pos[0], obj_pos[1], max(0.055, obj_pos[2] + 0.025)]))
        waypoints_rot.append(r0)
        waypoints_hand.append(_sample_hand_gesture_18d(rng, grasp_mode))
        # 4. Lift / push sideways
        lift_xy = np.array([obj_pos[0] + rng.uniform(-0.08, 0.06), obj_pos[1] + rng.uniform(-0.08, 0.08)])
        waypoints_pos.append(np.array([lift_xy[0], lift_xy[1], obj_pos[2] + rng.uniform(0.10, 0.22)]))
        waypoints_rot.append(Rotation.from_euler("z", yaw0 + float(rng.uniform(-0.4, 0.4))).as_matrix() @ R_PALM_TOPDOWN_BASE)
        waypoints_hand.append(waypoints_hand[-1].copy())
    elif episode_type == "finger_dexterity":
        task_text = "move wrist and practice dexterous finger opening, pinching, and wrapping"
        for _ in range(4):
            wp = np.array([rng.uniform(0.08, 0.34), rng.uniform(-0.22, 0.22), rng.uniform(0.10, 0.34)])
            euler = rng.uniform([-0.45, -0.45, -1.0], [0.45, 0.45, 1.0])
            waypoints_pos.append(wp)
            waypoints_rot.append(Rotation.from_euler("xyz", euler).as_matrix() @ R_PALM_TOPDOWN_BASE)
            waypoints_hand.append(_sample_hand_gesture_18d(rng, str(rng.choice(["open", "pinch", "wrap", "random_smooth"]))))
    else:  # workspace_sweep
        task_text = "explore tabletop workspace smoothly with safe arm and hand motions"
        for _ in range(4):
            wp = np.array([rng.uniform(-0.12, 0.36), rng.uniform(-0.26, 0.26), rng.uniform(0.05, 0.36)])
            yaw = float(rng.uniform(-1.1, 1.1))
            waypoints_pos.append(wp)
            waypoints_rot.append(Rotation.from_euler("z", yaw).as_matrix() @ R_PALM_TOPDOWN_BASE)
            waypoints_hand.append(_sample_hand_gesture_18d(rng, str(rng.choice(["open", "wrap", "pinch"]))))

    head_rgbs: List[np.ndarray] = []
    wrist_rgbs: List[np.ndarray] = []
    qpos_25s: List[np.ndarray] = []
    qvel_25s: List[np.ndarray] = []
    act_25s: List[np.ndarray] = []
    tac_zones: List[np.ndarray] = []
    wrist_fts: List[np.ndarray] = []
    ext_wrenches: List[np.ndarray] = []
    arm_torques: List[np.ndarray] = []
    self_cols: List[np.ndarray] = []

    shield_triggers = 0
    contact_steps = 0
    n_seg = len(waypoints_pos)
    steps_per_seg = max(1, num_steps // n_seg)
    prev_pos, prev_rot = ik_solver.get_ee_pose(start_arm)
    prev_hand = start_hand.copy()
    dt = substeps_per_tick * float(sim.model.opt.timestep)

    for t in range(num_steps):
        seg = min(t // steps_per_seg, n_seg - 1)
        alpha = float((t % steps_per_seg + 1) / steps_per_seg)
        p_start = prev_pos if seg == 0 else waypoints_pos[seg - 1]
        r_start = prev_rot if seg == 0 else waypoints_rot[seg - 1]
        h_start = prev_hand if seg == 0 else waypoints_hand[seg - 1]

        goal_pos = (1.0 - alpha) * p_start + alpha * waypoints_pos[seg]
        r_rel = Rotation.from_matrix(r_start.T @ waypoints_rot[seg]).as_rotvec()
        goal_rot = r_start @ Rotation.from_rotvec(alpha * r_rel).as_matrix()
        goal_hand = (1.0 - alpha) * h_start + alpha * waypoints_hand[seg]

        # Capture current observation BEFORE applying action
        q25, qv25 = sim.get_full_25d_state()
        tac_obs = sim.get_structured_tactile()
        if tac_obs.total_hand_normal_force > 0.1 or tac_obs.total_arm_skin_force > 0.1:
            contact_steps += 1

        if render_rgb:
            h_img = sim.get_camera_image("head_camera", blocking=True)
            w_img = sim.get_camera_image("wrist_camera", blocking=True)
            h_img = cv2.resize(h_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
            w_img = cv2.resize(w_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
        else:
            h_img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
            w_img = np.zeros((img_size, img_size, 3), dtype=np.uint8)

        # Solve smooth 7D arm IK + combine with 18D hand -> filter through TactileSafetyShield
        with sim.data_lock:
            q_arm_meas = sim.get_current_joint_angles()
        cmd_arm = ik_solver.step(goal_pos, goal_rot, q_arm_meas, dt=dt)
        raw_25d = np.concatenate([cmd_arm, goal_hand])
        safe_25d, triggered, _ = shield.filter_action(raw_25d, q25, tac_obs)
        if triggered:
            shield_triggers += 1
            ik_solver.reset(safe_25d[:7])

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

        with sim.data_lock:
            sim.apply_action(safe_25d[:7], safe_25d[7:], infer_enabled=True)
            for _ in range(substeps_per_tick):
                sim.step()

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
        "episode_type": episode_type,
        "shield_triggers": int(shield_triggers),
        "contact_steps": int(contact_steps),
    }


def save_self_awareness_episode(ep_data: Dict[str, object], filepath: str) -> str:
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
        f.attrs["total_timesteps"] = int(ep_data["qpos_25d"].shape[0])
        f.attrs["source"] = "self_awareness_explorer"
    return filepath


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous MuJoCo 25D + 28-Zone Tactile Self-Awareness Collector")
    parser.add_argument("--xml", type=str, default="franka_shadow_scene.xml")
    parser.add_argument("--output_dir", type=str, default="data/self_awareness_dataset")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = TeleopConfig(actuation_factor=0.65, joint_avg_window=1, max_joint_vel=2.4)
    loaded = load_initial_actuators(cfg.init_pose_path)
    base_arm = loaded[0] if loaded is not None else np.array([-0.5461, 1.4170, 0.7140, -2.1414, 2.7773, 1.4855, -2.0821])

    sim = MuJoCoInterface(xml_path=args.xml, random_pos=True)
    ik_solver = TeleopIKSolver(sim.model, cfg, base_arm, nullspace_ref=base_arm)
    shield = TactileSafetyShield()

    ep_types = ["object_interact", "object_interact", "finger_dexterity", "workspace_sweep"]
    start_idx = _find_next_episode_idx(args.output_dir)
    t0 = time.monotonic()

    try:
        for i in range(args.episodes):
            ep_type = ep_types[i % len(ep_types)]
            ep_data = collect_self_awareness_episode(
                sim=sim,
                ik_solver=ik_solver,
                shield=shield,
                base_arm_7d=base_arm,
                rng=rng,
                episode_type=ep_type,
                num_steps=args.steps,
                img_size=args.img_size,
            )
            fpath = os.path.join(args.output_dir, f"episode_{start_idx + i:04d}.h5")
            save_self_awareness_episode(ep_data, fpath)
            print(
                f"[SelfExplore] Saved {os.path.basename(fpath)} | type={ep_type:16s} | "
                f"steps={args.steps} | contact_steps={ep_data['contact_steps']:2d} | "
                f"shield_triggers={ep_data['shield_triggers']:2d}"
            )
    finally:
        sim.close()

    print(f"[SelfExplore] Collected {args.episodes} episodes in {time.monotonic() - t0:.1f}s -> {args.output_dir}")


if __name__ == "__main__":
    main()
