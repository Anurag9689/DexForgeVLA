#!/usr/bin/env python3
"""
Local Physics-Driven Graspability, Placement & Pushing Benchmark & Visual Showcase.

Evaluates `PhysicsGraspSynthesizer` directly in MuJoCo across:
  - Dumbbells, mugs, bottles, T-tools, capsules, spheres, boxes, cylinders, AND `soda_can` mesh
  - Full 3D orientations (upright, lying sideways, 360 deg yaw)
  - Wide physics regimes (slippery mu=0.25..0.50 to grippy mu=1.4, weights 0.03..0.45 kg)
  - Multi-skill verification: Pick & Lift, Gentle Placement, and CoM-aligned Straight Push

Saves a side-by-side (`head_camera | wrist_camera`) MP4 showcase video with live
physics telemetry overlays (selected topology, part, Q1 force-closure score, CoM torque
ratio, tactile zones, friction mu, mass, and object lift/displacement).
"""

import os

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import argparse
import math
import time
from typing import Dict, List, Optional

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from tactile.physics_grasp_synthesizer import PhysicsGraspSynthesizer
from tactile.tactile_sensor_suite import TactileSafetyShield
from teleop.retargeting import apply_hand_18d_to_qpos
from training.procedural_objects import ProceduralObjectGenerator
from training.procedural_scene_injector import ProceduralSceneInjector


def _cosine_interp(start: np.ndarray, end: np.ndarray, n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, max(2, int(n)), dtype=np.float64)
    alpha = 0.5 * (1.0 - np.cos(math.pi * t))
    return start[None, :] + alpha[:, None] * (end - start)[None, :]


def run_benchmark(
    episodes: int = 16,
    randomize_3d_pose: bool = True,
    wide_physics: bool = True,
    num_clutter: int = 1,
    save_video: Optional[str] = "evaluation/physics_grasp_showcase.mp4",
    show_viewer: bool = False,
    seed: int = 2026,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    gen = ProceduralObjectGenerator(rng_seed=seed, wide_physics=wide_physics)
    inj = ProceduralSceneInjector(base_xml_path="franka_shadow_scene.xml", obj_gen=gen, rng_seed=seed)

    skills = ["pick_lift", "pick_lift", "pick_place_bin", "push_slide"]
    # Explicit showcase shapes so we guarantee seeing dumbbell, mug, bottle, cylinder, box, sphere, t_tool
    showcase_builders = [
        lambda: gen.generate_dumbbell("target_item"),
        lambda: gen.generate_cylinder("target_item", size_scale="can"),
        lambda: gen.generate_bottle("target_item"),
        lambda: gen.generate_mug("target_item"),
        lambda: gen.generate_box("target_item", size_scale="medium"),
        lambda: gen.generate_tool_tshape("target_item"),
        lambda: gen.generate_cylinder("target_item", size_scale="slender"),
        lambda: gen.generate_sphere("target_item", size_scale="medium"),
    ]

    video_frames = []
    success_count = 0
    pick_ok = pick_tot = 0
    place_ok = place_tot = 0
    push_ok = push_tot = 0
    total_sc = 0
    plan_ms_list = []

    for ep in range(episodes):
        skill = skills[ep % len(skills)]
        target_spec = showcase_builders[ep % len(showcase_builders)]() if ep < len(showcase_builders) * 2 else None
        sim, target_obj, _, _ = inj.create_sim_interface(
            target_object=target_spec,
            num_clutter=num_clutter,
            settle_steps=50,
            randomize_3d_pose=randomize_3d_pose,
            distinct_clutter=True,
        )
        synth = PhysicsGraspSynthesizer(sim.model)
        shield = TactileSafetyShield(
            self_force_limit_N=2.0,
            arm_env_force_limit_N=45.0,
            max_step_arm_rad=0.18,
        )
        viewer_ctx = None
        viewer = None

        try:
            if show_viewer:
                viewer_ctx = mujoco.viewer.launch_passive(sim.model, sim.data)
                viewer = viewer_ctx.__enter__()

            with sim.data_lock:
                bid = sim.model.body(target_obj.name).id
                start_arm = synth.planner.FRANKA_HOME.copy()
                sim.data.qpos[sim.arm_joint_ids] = start_arm
                sim.data.ctrl[sim.arm_actuator_ids] = start_arm
                sim.data.qvel[sim.arm_joint_ids] = 0.0
                mujoco.mj_forward(sim.model, sim.data)
                obj_init = sim.data.xpos[bid].copy()

            if skill in ("pick_lift", "pick_place_bin"):
                with sim.data_lock:
                    plan = synth.plan_pick(sim.data, target_obj.name, verify_in_sim=True, top_k_verify=5)
                    sim.data.ctrl[sim.hand_actuator_ids] = plan.q_hand_pre
                    if len(synth.hand_qpos_idx) > 0:
                        sim.data.qpos[synth.hand_qpos_idx] = 0.0
                        apply_hand_18d_to_qpos(sim.model, sim.data, plan.q_hand_pre)
                    mujoco.mj_forward(sim.model, sim.data)
                plan_ms_list.append(plan.planning_ms)
                header_tag = (
                    f"{plan.topology} | {plan.part_name.replace('target_item_', '')} | "
                    f"Q1={plan.wrench_quality.q1_score:.2f} cov={plan.coverage_zones}/20 V={int(plan.sim_verified)}"
                )
            else:
                push_dir = np.array([0.0, 1.0 if ep % 2 == 0 else -1.0], dtype=np.float64)
                with sim.data_lock:
                    pplan = synth.plan_push(sim.data, target_obj.name, push_dir_xy=push_dir, push_distance=0.10)
                    sim.data.ctrl[sim.hand_actuator_ids] = pplan.q_hand_push
                    if len(synth.hand_qpos_idx) > 0:
                        sim.data.qpos[synth.hand_qpos_idx] = 0.0
                        apply_hand_18d_to_qpos(sim.model, sim.data, pplan.q_hand_push)
                    mujoco.mj_forward(sim.model, sim.data)
                header_tag = f"PUSH({pplan.posture_type}) CoM={pplan.push_quality.com_colinearity:.2f} tip={pplan.push_quality.anti_tip_margin:.2f}"

            q25_init, _ = sim.get_full_25d_state()
            shield.reset(q25_init)
            peak_z = float(obj_init[2])
            ep_sc = 0
            ep_max_f = 0.0
            ep_shield_triggers = 0

            def _run_single_step(qa_1d: np.ndarray, qh_1d: np.ndarray) -> None:
                nonlocal peak_z, ep_sc, ep_max_f, ep_shield_triggers
                h_img = sim.get_camera_image("head_camera", blocking=bool(save_video))
                w_img = sim.get_camera_image("wrist_camera", blocking=bool(save_video))
                q25, _ = sim.get_full_25d_state()
                tac_obs = sim.get_structured_tactile()
                if tac_obs.self_collision["has_dangerous_self_collision"]:
                    ep_sc += 1
                ep_max_f = max(ep_max_f, tac_obs.total_hand_normal_force)
                safe_25d, triggered, _ = shield.filter_action(np.concatenate([qa_1d, qh_1d]), q25, tac_obs)
                if triggered:
                    ep_shield_triggers += 1
                with sim.data_lock:
                    sim.apply_action(safe_25d[:7], safe_25d[7:], infer_enabled=True)
                    for _ in range(10):
                        mujoco.mj_step(sim.model, sim.data)
                    obj_now = sim.data.xpos[bid].copy()
                peak_z = max(peak_z, float(obj_now[2]))
                if viewer is not None:
                    viewer.sync()
                if save_video:
                    hb = cv2.cvtColor(h_img, cv2.COLOR_RGB2BGR)
                    wb = cv2.cvtColor(w_img, cv2.COLOR_RGB2BGR)
                    lift_cm = (float(obj_now[2]) - float(obj_init[2])) * 100.0
                    cv2.putText(
                        hb,
                        f"Ep {ep+1}/{episodes} {target_obj.shape_type} m={target_obj.mass:.2f}kg mu={target_obj.friction[0]:.2f}",
                        (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (60, 240, 140),
                        2,
                    )
                    cv2.putText(
                        hb,
                        header_tag[:58],
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.46,
                        (235, 235, 235),
                        1,
                    )
                    cv2.putText(
                        wb,
                        f"Lift:{lift_cm:+.1f}cm  F:{tac_obs.total_hand_normal_force:.1f}N  SC:{ep_sc}",
                        (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (100, 230, 255),
                        2,
                    )
                    if hb.shape[0] != wb.shape[0]:
                        target_h = int(wb.shape[0])
                        target_w = max(1, int(round(hb.shape[1] * target_h / max(1, hb.shape[0]))))
                        hb = cv2.resize(hb, (target_w, target_h), interpolation=cv2.INTER_AREA)
                    video_frames.append(np.hstack([hb, wb]))

            def _step_and_record(qa_mat: np.ndarray, qh_mat: np.ndarray) -> None:
                for step_i in range(len(qa_mat)):
                    _run_single_step(qa_mat[step_i], qh_mat[step_i])

            def _settle_at(
                target_arm: np.ndarray,
                target_hand: np.ndarray,
                max_ticks: int = 16,
                tol_rad: float = 0.03,
            ) -> None:
                for _ in range(max_ticks):
                    q25_now, _ = sim.get_full_25d_state()
                    if float(np.max(np.abs(q25_now[:7] - target_arm))) <= tol_rad:
                        break
                    _run_single_step(target_arm, target_hand)

            if skill in ("pick_lift", "pick_place_bin"):
                n_trans = max(28, int(math.ceil(float(np.max(np.abs(plan.q_arm_pre - start_arm))) / 0.045)))
                _step_and_record(_cosine_interp(start_arm, plan.q_arm_pre, n_trans), np.tile(plan.q_hand_pre, (n_trans, 1)))
                _settle_at(plan.q_arm_pre, plan.q_hand_pre, max_ticks=16, tol_rad=0.03)
                _step_and_record(_cosine_interp(plan.q_arm_pre, plan.q_arm_grasp, 18), np.tile(plan.q_hand_pre, (18, 1)))
                _settle_at(plan.q_arm_grasp, plan.q_hand_pre, max_ticks=6, tol_rad=0.03)
                _step_and_record(np.tile(plan.q_arm_grasp, (16, 1)), _cosine_interp(plan.q_hand_pre, plan.q_hand_grasp, 16))
                _step_and_record(_cosine_interp(plan.q_arm_grasp, plan.q_arm_lift, 22), np.tile(plan.q_hand_grasp, (22, 1)))
                _step_and_record(np.tile(plan.q_arm_lift, (6, 1)), np.tile(plan.q_hand_grasp, (6, 1)))

                if skill == "pick_place_bin":
                    q_arm_now = sim.get_full_25d_state()[0][:7].astype(np.float64)
                    with sim.data_lock:
                        pl_plan = synth.plan_place(sim.data, target_obj.name, np.array([-0.125, 0.0, -0.05]), plan.q_hand_grasp)
                    _step_and_record(_cosine_interp(q_arm_now, pl_plan.q_arm_above, 20), np.tile(pl_plan.q_hand_hold, (20, 1)))
                    _step_and_record(_cosine_interp(pl_plan.q_arm_above, pl_plan.q_arm_place, 14), np.tile(pl_plan.q_hand_hold, (14, 1)))
                    _step_and_record(np.tile(pl_plan.q_arm_place, (8, 1)), _cosine_interp(pl_plan.q_hand_hold, pl_plan.q_hand_release, 8))
                    _step_and_record(_cosine_interp(pl_plan.q_arm_place, pl_plan.q_arm_retreat, 10), np.tile(pl_plan.q_hand_release, (10, 1)))
            else:
                n_trans = max(28, int(math.ceil(float(np.max(np.abs(pplan.q_arm_pre - start_arm))) / 0.045)))
                _step_and_record(_cosine_interp(start_arm, pplan.q_arm_pre, n_trans), np.tile(pplan.q_hand_push, (n_trans, 1)))
                _settle_at(pplan.q_arm_pre, pplan.q_hand_push, max_ticks=16, tol_rad=0.03)
                _step_and_record(_cosine_interp(pplan.q_arm_pre, pplan.q_arm_contact, 14), np.tile(pplan.q_hand_push, (14, 1)))
                _step_and_record(_cosine_interp(pplan.q_arm_contact, pplan.q_arm_push_end, 24), np.tile(pplan.q_hand_push, (24, 1)))
                _step_and_record(np.tile(pplan.q_arm_push_end, (6, 1)), np.tile(pplan.q_hand_push, (6, 1)))

            with sim.data_lock:
                obj_final = sim.data.xpos[bid].copy()
            lift_cm = float(obj_final[2] - obj_init[2]) * 100.0
            peak_cm = float(peak_z - obj_init[2]) * 100.0
            disp_cm = float(np.linalg.norm(obj_final[:2] - obj_init[:2])) * 100.0
            dx_bin = float(obj_final[0] - obj_init[0]) * 100.0

            if skill == "pick_lift":
                ok = peak_cm >= 7.5 and ep_sc == 0
                pick_tot += 1
                pick_ok += int(ok)
            elif skill == "pick_place_bin":
                ok = peak_cm >= 7.5 and dx_bin <= -8.0 and ep_sc == 0
                place_tot += 1
                place_ok += int(ok)
            else:
                ok = disp_cm >= 4.0 and ep_sc == 0
                push_tot += 1
                push_ok += int(ok)

            success_count += int(ok)
            total_sc += ep_sc
            print(
                f"  [PhysicsEval {ep+1:2d}/{episodes}] {skill:14s} | {target_obj.shape_type:15s} "
                f"m={target_obj.mass:.2f}kg mu={target_obj.friction[0]:.2f} | "
                f"{header_tag:54s} | peak={peak_cm:+.1f}cm disp={disp_cm:.1f}cm SC={ep_sc} sh={ep_shield_triggers} | {'PASS' if ok else 'FAIL'}"
            )
        finally:
            if viewer_ctx is not None:
                viewer_ctx.__exit__(None, None, None)
            sim.close()

    if save_video and video_frames:
        os.makedirs(os.path.dirname(save_video) or ".", exist_ok=True)
        h, w = video_frames[0].shape[:2]
        writer = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
        for fr in video_frames:
            writer.write(fr)
        writer.release()
        print(f"[PhysicsEval] Saved showcase video -> {save_video}")

    rate = success_count / max(1, episodes)
    mean_ms = float(np.mean(plan_ms_list)) if plan_ms_list else 0.0
    print("\n================ PhysicsGraspSynthesizer Local Benchmark ================")
    print(f"  Overall Success         : {success_count}/{episodes} ({rate*100:.1f}%)")
    print(f"    - Pick & Lift         : {pick_ok}/{pick_tot}")
    print(f"    - Pick & Gentle Place : {place_ok}/{place_tot}")
    print(f"    - CoM Anti-Tip Push   : {push_ok}/{push_tot}")
    print(f"  Mean Planning Time      : {mean_ms:.1f} ms / object")
    print(f"  Dangerous SelfCollisions: {total_sc}")
    print("=========================================================================\n")
    return {"success_rate": float(rate), "mean_plan_ms": mean_ms, "dangerous_sc": float(total_sc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark & Showcase PhysicsGraspSynthesizer")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--randomize_3d_pose", action="store_true")
    parser.add_argument("--wide_physics", action="store_true")
    parser.add_argument("--num_clutter", type=int, default=1)
    parser.add_argument("--save_video", type=str, default="evaluation/physics_grasp_showcase.mp4")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    run_benchmark(
        episodes=args.episodes,
        randomize_3d_pose=args.randomize_3d_pose,
        wide_physics=args.wide_physics,
        num_clutter=args.num_clutter,
        save_video=args.save_video,
        show_viewer=args.viewer,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
