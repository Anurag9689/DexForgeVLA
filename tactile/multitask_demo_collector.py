#!/usr/bin/env python3
"""
Multi-Object, Multi-Skill 25-DoF + 28-Zone Tactile Demo Collector for TinyTactVLA.

Uses `ProceduralSceneInjector` + `ProceduralGraspPlanner` + `TactileSafetyShield`
to collect verified 25-DoF manipulation episodes across 14 procedural object types
(cans, mugs, bottles, boxes, spheres, capsules, dumbbells, T-tools, etc.) with
1-2 distractor objects and 3 language-conditioned skills:
  1. `pick_lift`      : "pick up and lift the <color> <shape>"
  2. `pick_place_bin` : "pick up the <color> <shape> and place it in the bin"
  3. `push_slide`     : "push the <color> <shape> to the <left/right>"

Every saved HDF5 episode passes strict physical verification (sustained lift /
transport / push displacement + tactile contact + zero dangerous self-collisions)
and matches `MuJoCoTactile25DDataset` 1:1.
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

from tactile.grasp_demo_collector import _cosine_interp, _find_next_episode_idx
from tactile.head_camera_controller import ActiveHeadCameraController, compute_arm_framing_diagnostics
from tactile.tactile_sensor_suite import TactileSafetyShield
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER
from teleop.retargeting import apply_hand_18d_to_qpos
from training.procedural_grasp_planner import ProceduralGraspPlanner
from training.procedural_objects import GeneratedObject, ProceduralObjectGenerator
from training.procedural_scene_injector import ProceduralSceneInjector


def _human_readable_obj(obj: GeneratedObject) -> str:
    color = obj.color_name.replace("_", " ")
    shape = obj.shape_type.replace("_", " ")
    return f"{color} {shape}"


def _reset_arm_hand(
    sim,
    arm_7d: np.ndarray,
    hand_18d: np.ndarray,
) -> None:
    hand_qpos_idx = np.array(
        [int(sim.model.jnt_qposadr[j]) for j in range(sim.model.njnt) if sim.model.joint(j).name.startswith("rh_")],
        dtype=np.int32,
    )
    with sim.data_lock:
        sim.data.qpos[sim.arm_joint_ids] = arm_7d
        if len(hand_qpos_idx) > 0:
            sim.data.qpos[hand_qpos_idx] = 0.0
            apply_hand_18d_to_qpos(sim.model, sim.data, hand_18d)
        sim.data.qvel[sim.arm_joint_ids] = 0.0
        sim.data.ctrl[sim.arm_actuator_ids] = arm_7d
        sim.data.ctrl[sim.hand_actuator_ids] = hand_18d
        mujoco.mj_forward(sim.model, sim.data)
        for _ in range(15):
            mujoco.mj_step(sim.model, sim.data)


def collect_multitask_episode(
    injector: ProceduralSceneInjector,
    shield: TactileSafetyShield,
    rng: np.random.Generator,
    skill: str = "pick_lift",
    num_clutter: int = 1,
    img_size: int = 224,
    substeps_per_tick: int = 12,
    noise_std: float = 0.018,
) -> Dict[str, object]:
    """Spawns a fresh procedural scene and executes one verified 25-DoF multi-skill episode."""
    sim, target_obj, clutter_objs, _ = injector.create_sim_interface(
        target_object=None,
        num_clutter=num_clutter,
        settle_steps=50,
    )
    planner = ProceduralGraspPlanner(sim.model)
    obj_desc = _human_readable_obj(target_obj)

    try:
        _, hand_pre_18d, hand_closed_18d, z_offset = planner.select_grasp_strategy(target_obj)
        # Ensure minimum palm clearance so fingers never crush into the tabletop
        z_offset = max(float(z_offset), 0.055)

        start_arm = np.clip(
            planner.FRANKA_HOME + rng.normal(0.0, 0.012, size=7),
            FRANKA_ACT_LOWER,
            FRANKA_ACT_UPPER,
        )
        start_hand = hand_pre_18d.copy()
        _reset_arm_hand(sim, start_arm, start_hand)

        init_q25, _ = sim.get_full_25d_state()
        shield.reset(init_q25)
        obj_init_pos = sim.get_body_pos(target_obj.name).copy()

        hand_close = np.clip(
            0.70 * hand_closed_18d + 0.30 * planner.HAND_GRASP_TIGHT_WRAP_18D,
            SHADOW_ACT_LOWER,
            SHADOW_ACT_UPPER,
        )
        hand_open = planner.HAND_OPEN_18D.copy()

        if skill == "pick_lift":
            task_text = f"pick up and lift the {obj_desc}"
            q_grasp, q_pre = planner.solve_grasp_ik(obj_init_pos, z_offset=z_offset)
            q_lift = np.clip(0.55 * q_pre + 0.45 * planner.FRANKA_HOME, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
            n_app, n_desc, n_cls, n_lift, n_hold = 18, 16, 16, 22, 10
            arm_traj = np.vstack([
                _cosine_interp(start_arm, q_pre, n_app),
                _cosine_interp(q_pre, q_grasp, n_desc),
                np.tile(q_grasp, (n_cls, 1)),
                _cosine_interp(q_grasp, q_lift, n_lift),
                np.tile(q_lift, (n_hold, 1)),
            ])
            hand_traj = np.vstack([
                np.tile(hand_pre_18d, (n_app + n_desc, 1)),
                _cosine_interp(hand_pre_18d, hand_close, n_cls),
                np.tile(hand_close, (n_lift + n_hold, 1)),
            ])
            perturb_until = n_app + n_desc

        elif skill == "pick_place_bin":
            task_text = f"pick up the {obj_desc} and place it in the bin"
            q_grasp, q_pre = planner.solve_grasp_ik(obj_init_pos, z_offset=z_offset)
            q_lift = np.clip(0.55 * q_pre + 0.45 * planner.FRANKA_HOME, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
            q_bin = planner.FRANKA_BIN.copy()
            n_app, n_desc, n_cls, n_lift, n_bin, n_drop = 16, 14, 15, 16, 22, 12
            arm_traj = np.vstack([
                _cosine_interp(start_arm, q_pre, n_app),
                _cosine_interp(q_pre, q_grasp, n_desc),
                np.tile(q_grasp, (n_cls, 1)),
                _cosine_interp(q_grasp, q_lift, n_lift),
                _cosine_interp(q_lift, q_bin, n_bin),
                np.tile(q_bin, (n_drop, 1)),
            ])
            hand_traj = np.vstack([
                np.tile(hand_pre_18d, (n_app + n_desc, 1)),
                _cosine_interp(hand_pre_18d, hand_close, n_cls),
                np.tile(hand_close, (n_lift + n_bin, 1)),
                _cosine_interp(hand_close, hand_open, n_drop),
            ])
            perturb_until = n_app + n_desc

        elif skill == "push_slide":
            push_dir = str(rng.choice(["left", "right"]))
            dy = 0.09 if push_dir == "left" else -0.09
            task_text = f"push the {obj_desc} to the {push_dir}"
            # Start behind object along -dy, sweep through object to +dy
            start_push_xyz = obj_init_pos + np.array([0.0, -np.sign(dy) * 0.065, 0.0])
            end_push_xyz = obj_init_pos + np.array([0.0, dy * 1.15, 0.0])
            push_z_off = max(0.045, float(target_obj.bounding_box[2]) * 0.7 + 0.03)
            q_push_start, q_push_pre = planner.solve_grasp_ik(start_push_xyz, z_offset=push_z_off)
            q_push_end, _ = planner.solve_grasp_ik(end_push_xyz, z_offset=push_z_off)
            # Slightly curled stiff pushing hand
            hand_push = np.clip(
                0.35 * hand_pre_18d + 0.65 * planner.HAND_GRASP_WRAP_18D,
                SHADOW_ACT_LOWER,
                SHADOW_ACT_UPPER,
            )
            n_app, n_desc, n_push, n_hold = 18, 14, 28, 8
            arm_traj = np.vstack([
                _cosine_interp(start_arm, q_push_pre, n_app),
                _cosine_interp(q_push_pre, q_push_start, n_desc),
                _cosine_interp(q_push_start, q_push_end, n_push),
                np.tile(q_push_end, (n_hold, 1)),
            ])
            hand_traj = np.vstack([
                np.tile(hand_push, (n_app + n_desc + n_push + n_hold, 1)),
            ])
            perturb_until = n_app
        else:
            raise ValueError(f"Unknown skill '{skill}'")

        total_steps = len(arm_traj)
        head_ctrl = ActiveHeadCameraController()
        head_ctrl.reset()
        head_rgbs, wrist_rgbs = [], []
        qpos_25s, qvel_25s, act_25s = [], [], []
        qpos_28s, qvel_28s, act_28s, head_qs = [], [], [], []
        hand_uvs, obj_uvs, vis_flags = [], [], []
        tac_zones, wrist_fts, ext_wrenches, arm_torques, self_cols = [], [], [], [], []

        shield_triggers = 0
        contact_steps = 0
        dangerous_self_cols = 0
        max_hand_force = 0.0
        obj_peak_z = float(obj_init_pos[2])
        ou_state = np.zeros(7, dtype=np.float64)

        for step in range(total_steps):
            h_img = sim.get_camera_image("head_camera", blocking=True)
            w_img = sim.get_camera_image("wrist_camera", blocking=True)
            if h_img.shape[0] != img_size or h_img.shape[1] != img_size:
                h_img = cv2.resize(h_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
                w_img = cv2.resize(w_img, (img_size, img_size), interpolation=cv2.INTER_AREA)

            q28, qv28 = sim.get_full_28d_state()
            q25, qv25 = q28[:25], qv28[:25]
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

            carrying_now = bool(skill in ("pick_lift", "pick_place_bin") and step >= perturb_until)
            with sim.data_lock:
                obj_pos_step = sim.data.xpos[sim.model.body(target_obj.name).id].copy()
                head_cmd = head_ctrl.compute_action(
                    sim.model,
                    sim.data,
                    target_obj_pos=obj_pos_step,
                    carrying=carrying_now,
                    dt=float(substeps_per_tick) * float(sim.model.opt.timestep),
                )
                gdiag = compute_arm_framing_diagnostics(
                    sim.model, sim.data, target_obj_pos=obj_pos_step, carrying=carrying_now
                )

            head_rgbs.append(h_img)
            wrist_rgbs.append(w_img)
            qpos_25s.append(q25)
            qvel_25s.append(qv25)
            act_25s.append(safe_25d.astype(np.float32))
            qpos_28s.append(q28)
            qvel_28s.append(qv28)
            act_28s.append(np.concatenate([safe_25d.astype(np.float32), head_cmd.astype(np.float32)]))
            head_qs.append(q28[25:28])
            hand_uvs.append(np.asarray(gdiag["hand_uv"], dtype=np.float32))
            obj_uvs.append(np.asarray(gdiag["obj_uv"], dtype=np.float32))
            vis_flags.append(
                np.array([float(bool(gdiag["hand_visible"])), float(bool(gdiag["obj_visible"]))], dtype=np.float32)
            )
            tac_zones.append(tac_obs.zones)
            wrist_fts.append(tac_obs.wrist_ft_raw)
            ext_wrenches.append(tac_obs.hand_ext_wrench)
            arm_torques.append(tac_obs.arm_torques)
            self_cols.append(tac_obs.self_collision_flags_3d)

            exec_25d = safe_25d.copy()
            if noise_std > 0.0:
                ou_state = 0.85 * ou_state + rng.normal(0.0, noise_std, size=7)
                if step >= perturb_until:
                    ou_state *= 0.0
                exec_25d[:7] = np.clip(exec_25d[:7] + ou_state, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)

            with sim.data_lock:
                sim.apply_action(exec_25d[:7], exec_25d[7:], infer_enabled=True, head_action_3d=head_cmd)
                for _ in range(substeps_per_tick):
                    sim.step()

            obj_z_now = float(sim.get_body_pos(target_obj.name)[2])
            obj_peak_z = max(obj_peak_z, obj_z_now)

        obj_final_pos = sim.get_body_pos(target_obj.name).copy()
        lift_height_m = float(obj_final_pos[2] - obj_init_pos[2])
        peak_lift_m = float(obj_peak_z - obj_init_pos[2])
        xy_disp_m = float(np.linalg.norm(obj_final_pos[:2] - obj_init_pos[:2]))
        dx_to_bin = float(obj_final_pos[0] - obj_init_pos[0])  # bin is at x = -0.125 (< obj_x)

        if skill == "pick_lift":
            success = lift_height_m >= 0.075 and dangerous_self_cols == 0 and max_hand_force >= 0.25
        elif skill == "pick_place_bin":
            success = peak_lift_m >= 0.075 and dx_to_bin <= -0.08 and dangerous_self_cols == 0 and max_hand_force >= 0.25
        else:  # push_slide
            success = xy_disp_m >= 0.055 and dangerous_self_cols == 0 and max_hand_force >= 0.2

        return {
            "head_rgb": np.stack(head_rgbs, axis=0),
            "wrist_rgb": np.stack(wrist_rgbs, axis=0),
            "qpos_25d": np.stack(qpos_25s, axis=0),
            "qvel_25d": np.stack(qvel_25s, axis=0),
            "action_25d": np.stack(act_25s, axis=0),
            "qpos_28d": np.stack(qpos_28s, axis=0),
            "qvel_28d": np.stack(qvel_28s, axis=0),
            "action_28d": np.stack(act_28s, axis=0),
            "head_qpos_3d": np.stack(head_qs, axis=0),
            "hand_uv_norm": np.stack(hand_uvs, axis=0),
            "obj_uv_norm": np.stack(obj_uvs, axis=0),
            "gaze_visibility": np.stack(vis_flags, axis=0),
            "tactile_zones": np.stack(tac_zones, axis=0),
            "wrist_ft_raw": np.stack(wrist_fts, axis=0),
            "hand_ext_wrench": np.stack(ext_wrenches, axis=0),
            "arm_torques": np.stack(arm_torques, axis=0),
            "self_collision": np.stack(self_cols, axis=0),
            "task_text": task_text,
            "skill": skill,
            "shape_type": target_obj.shape_type,
            "color_name": target_obj.color_name,
            "shield_triggers": int(shield_triggers),
            "contact_steps": int(contact_steps),
            "dangerous_self_collisions": int(dangerous_self_cols),
            "max_hand_force_N": float(max_hand_force),
            "lift_height_m": float(lift_height_m),
            "peak_lift_m": float(peak_lift_m),
            "xy_disp_m": float(xy_disp_m),
            "success": bool(success),
        }
    finally:
        sim.close()


def save_multitask_episode(ep_data: Dict[str, object], filepath: str) -> str:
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
        if "qpos_28d" in ep_data:
            obs_g.create_dataset("qpos_28d", data=ep_data["qpos_28d"])
            obs_g.create_dataset("qvel_28d", data=ep_data["qvel_28d"])
            obs_g.create_dataset("head_qpos_3d", data=ep_data["head_qpos_3d"])
            obs_g.create_dataset("hand_uv_norm", data=ep_data["hand_uv_norm"])
            obs_g.create_dataset("obj_uv_norm", data=ep_data["obj_uv_norm"])
            obs_g.create_dataset("gaze_visibility", data=ep_data["gaze_visibility"])
            act_g.create_dataset("action_28d", data=ep_data["action_28d"])

        f.attrs["task_text"] = str(ep_data["task_text"])
        f.attrs["episode_type"] = str(ep_data["skill"])
        f.attrs["shape_type"] = str(ep_data["shape_type"])
        f.attrs["color_name"] = str(ep_data["color_name"])
        f.attrs["shield_triggers"] = int(ep_data["shield_triggers"])
        f.attrs["contact_steps"] = int(ep_data["contact_steps"])
        f.attrs["max_hand_force_N"] = float(ep_data["max_hand_force_N"])
        f.attrs["lift_height_m"] = float(ep_data["lift_height_m"])
        f.attrs["peak_lift_m"] = float(ep_data["peak_lift_m"])
        f.attrs["xy_disp_m"] = float(ep_data["xy_disp_m"])
        f.attrs["total_timesteps"] = int(ep_data["qpos_25d"].shape[0])
        f.attrs["source"] = "multitask_demo_collector"
    return filepath


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Multi-Object Multi-Skill 25-DoF Tactile Demos")
    parser.add_argument("--xml", type=str, default="franka_shadow_scene.xml")
    parser.add_argument("--output_dir", type=str, default="data/multitask_25d_dataset")
    parser.add_argument("--episodes", type=int, default=600, help="Verified successful episodes to save")
    parser.add_argument("--max_attempts", type=int, default=1400)
    parser.add_argument("--num_clutter", type=int, default=1)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--noise_std", type=float, default=0.018)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    obj_gen = ProceduralObjectGenerator(rng_seed=args.seed)
    injector = ProceduralSceneInjector(base_xml_path=args.xml, obj_gen=obj_gen, rng_seed=args.seed)
    shield = TactileSafetyShield()

    # Interleaved balanced skill schedule: 40% pick_lift, 40% pick_place_bin, 20% push_slide
    skill_cycle = [
        "pick_lift", "pick_place_bin", "push_slide", "pick_lift", "pick_place_bin"
    ]
    start_idx = _find_next_episode_idx(args.output_dir)
    saved = 0
    attempts = 0
    skill_counts = {"pick_lift": 0, "pick_place_bin": 0, "push_slide": 0}
    t0 = time.monotonic()

    while saved < args.episodes and attempts < args.max_attempts:
        attempts += 1
        skill = skill_cycle[(attempts - 1) % len(skill_cycle)]
        clutter_n = int(rng.integers(1, max(2, args.num_clutter + 1)))
        ep = collect_multitask_episode(
            injector=injector,
            shield=shield,
            rng=rng,
            skill=skill,
            num_clutter=clutter_n,
            img_size=args.img_size,
            noise_std=(args.noise_std if attempts % 2 == 0 else 0.0),
        )
        status = "PASS" if ep["success"] else "SKIP"
        if ep["success"]:
            fpath = os.path.join(args.output_dir, f"episode_{start_idx + saved:04d}.h5")
            save_multitask_episode(ep, fpath)
            saved += 1
            skill_counts[skill] += 1

        if attempts <= 10 or ep["success"] and (saved % 20 == 0 or saved == args.episodes):
            print(
                f"[MultiTask] att={attempts:4d} saved={saved:4d}/{args.episodes} [{status}] | "
                f"skill={skill:14s} | '{ep['task_text']}' | "
                f"lift={ep['lift_height_m']*100:+.1f}cm peak={ep['peak_lift_m']*100:+.1f}cm "
                f"xy={ep['xy_disp_m']*100:.1f}cm | F={ep['max_hand_force_N']:.1f}N sc={ep['dangerous_self_collisions']}"
            )

    print(
        f"[MultiTask] Done: {saved}/{args.episodes} verified episodes ({attempts} attempts, "
        f"{time.monotonic() - t0:.1f}s) | breakdown={skill_counts} -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
