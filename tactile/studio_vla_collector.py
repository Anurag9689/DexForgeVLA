"""
Gold-Standard 28-DoF Active-Head + HD Dual-Camera HDF5 Dataset Collector.

Drives PhysicsGraspStudio (Vector-Field Grabability + Micro-Sim + m4_l4_v5 Gen 220
neural tactile reflex + ActiveHeadCameraController) to collect verified 28-DoF
demonstrations with JPEG-95 1280x720 head & 640x480 wrist observations, full
28-zone tactile telemetry, and privileged gaze projection labels.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import h5py
import numpy as np

from physics_grasp_gui import (
    DEFAULT_EGGROLL_CKPT,
    DEFAULT_USDCRAFT_CATALOG,
    OBJECT_CHOICES,
    POSE_PRESETS,
    PhysicsGraspStudio,
    list_usdcraft_assets,
)
from teleop import FRANKA_REACH_SPAWN_X, FRANKA_REACH_SPAWN_Y


def _encode_jpeg_u8(rgb: np.ndarray, quality: int = 95) -> np.ndarray:
    bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed")
    return buf.reshape(-1).astype(np.uint8)


def _direction_word_from_deg(angle_deg: float) -> str:
    a = float(angle_deg) % 360.0
    if a < 45.0 or a >= 315.0:
        return "forward"
    if a < 135.0:
        return "to the left"
    if a < 225.0:
        return "backward"
    return "to the right"


def _find_next_episode_idx(output_dir: str) -> int:
    os.makedirs(output_dir, exist_ok=True)
    max_idx = -1
    for p in glob.glob(os.path.join(output_dir, "episode_*.h5")):
        m = re.search(r"episode_(\d+)\.h5$", os.path.basename(p))
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def _sample_object_choice(rng: np.random.Generator) -> str:
    pool = [c for c in OBJECT_CHOICES if c != "random"]
    return str(rng.choice(pool))


def _sample_object_and_meta(
    rng: np.random.Generator,
    object_pool: str = "procedural",
    usdcraft_entries: Optional[Sequence[object]] = None,
) -> Tuple[str, Optional[object]]:
    entries = list(usdcraft_entries) if usdcraft_entries else []
    use_uc = bool(entries) and (
        object_pool == "usdcraft" or (object_pool == "mixed" and float(rng.random()) < 0.50)
    )
    if use_uc:
        e = entries[int(rng.integers(0, len(entries)))]
        return f"usdcraft:{e.asset_id}", e
    pool = [c for c in OBJECT_CHOICES if c != "random"]
    return str(rng.choice(pool)), None


def make_vla_frame_recorder(studio: PhysicsGraspStudio, jpeg_quality: int = 95):
    """
    Creates `(record_cb, assemble_fn)` capturing 1280x720 head + 640x480 wrist JPEG
    observations and synchronized 28-DoF telemetry during any `PhysicsGraspStudio` rollout.
    """
    head_jpegs: List[np.ndarray] = []
    wrist_jpegs: List[np.ndarray] = []
    qpos_28s: List[np.ndarray] = []
    qvel_28s: List[np.ndarray] = []
    act_28s: List[np.ndarray] = []
    tac_zones: List[np.ndarray] = []
    wrist_fts: List[np.ndarray] = []
    ext_wrenches: List[np.ndarray] = []
    arm_torques: List[np.ndarray] = []
    self_cols: List[np.ndarray] = []
    hand_uvs: List[np.ndarray] = []
    obj_uvs: List[np.ndarray] = []
    vis_flags: List[np.ndarray] = []
    phases: List[str] = []

    def _record_cb(info: Dict[str, object]) -> None:
        data_ref = info["sim_data"]
        hd_rgb = studio.renderer.render(
            data_ref, cam="head_camera", width=1280, height=720, scene_option=studio.vis_option
        )
        wr_rgb = studio.renderer.render(
            data_ref, cam="wrist_camera", width=640, height=480, scene_option=studio.vis_option
        )
        head_jpegs.append(_encode_jpeg_u8(hd_rgb, quality=jpeg_quality))
        wrist_jpegs.append(_encode_jpeg_u8(wr_rgb, quality=jpeg_quality))

        q28 = np.asarray(info["qpos_28d"], dtype=np.float32)
        dq28 = np.asarray(info["qvel_28d"], dtype=np.float32)
        a28 = np.asarray(info["action_28d"], dtype=np.float32)
        obs = info["tactile_obs"]
        gdiag = info["gaze_diag"]

        qpos_28s.append(q28)
        qvel_28s.append(dq28)
        act_28s.append(a28)
        tac_zones.append(np.asarray(obs.zones, dtype=np.float32))
        wrist_fts.append(np.asarray(obs.wrist_ft_raw, dtype=np.float32))
        ext_wrenches.append(np.asarray(obs.hand_ext_wrench, dtype=np.float32))
        arm_torques.append(np.asarray(obs.arm_torques, dtype=np.float32))
        sc_vec = np.asarray(obs.self_collision_flags_3d, dtype=np.float32).reshape(-1)
        if sc_vec.shape[0] < 4:
            sc_pad = np.zeros(4, dtype=np.float32)
            sc_pad[: sc_vec.shape[0]] = sc_vec
            sc_vec = sc_pad
        else:
            sc_vec = sc_vec[:4]
        self_cols.append(sc_vec)
        hand_uvs.append(np.asarray(gdiag["hand_uv"], dtype=np.float32))
        obj_uvs.append(np.asarray(gdiag["obj_uv"], dtype=np.float32))
        vis_flags.append(
            np.array(
                [float(bool(gdiag["hand_visible"])), float(bool(gdiag["obj_visible"]))],
                dtype=np.float32,
            )
        )
        phases.append(str(info["phase_lbl"]))

    def _assemble() -> Dict[str, object]:
        q28_arr = np.stack(qpos_28s, axis=0) if qpos_28s else np.zeros((0, 28), dtype=np.float32)
        dq28_arr = np.stack(qvel_28s, axis=0) if qvel_28s else np.zeros((0, 28), dtype=np.float32)
        act28_arr = np.stack(act_28s, axis=0) if act_28s else np.zeros((0, 28), dtype=np.float32)
        return {
            "head_rgb_jpeg": head_jpegs,
            "wrist_rgb_jpeg": wrist_jpegs,
            "qpos_28d": q28_arr,
            "qvel_28d": dq28_arr,
            "head_qpos_3d": q28_arr[:, 25:28] if len(q28_arr) else np.zeros((0, 3), dtype=np.float32),
            "action_28d": act28_arr,
            "head_action_3d": act28_arr[:, 25:28] if len(act28_arr) else np.zeros((0, 3), dtype=np.float32),
            "tactile_zones": np.stack(tac_zones, axis=0) if tac_zones else np.zeros((0, 28, 7), dtype=np.float32),
            "wrist_ft_raw": np.stack(wrist_fts, axis=0) if wrist_fts else np.zeros((0, 6), dtype=np.float32),
            "hand_ext_wrench": np.stack(ext_wrenches, axis=0) if ext_wrenches else np.zeros((0, 6), dtype=np.float32),
            "arm_torques": np.stack(arm_torques, axis=0) if arm_torques else np.zeros((0, 7), dtype=np.float32),
            "self_collision": np.stack(self_cols, axis=0) if self_cols else np.zeros((0, 4), dtype=np.float32),
            "hand_uv_norm": np.stack(hand_uvs, axis=0) if hand_uvs else np.zeros((0, 2), dtype=np.float32),
            "obj_uv_norm": np.stack(obj_uvs, axis=0) if obj_uvs else np.zeros((0, 2), dtype=np.float32),
            "gaze_visibility": np.stack(vis_flags, axis=0) if vis_flags else np.zeros((0, 2), dtype=np.float32),
            "phases": phases,
        }

    return _record_cb, _assemble


def collect_studio_vla_episode(
    studio: Optional[PhysicsGraspStudio] = None,
    rng: Optional[np.random.Generator] = None,
    skill: str = "pick_lift",
    shape_choice: Optional[str] = None,
    seed: Optional[int] = None,
    num_clutter: int = 1,
    perturb_init_gaze_prob: float = 0.70,
    jpeg_quality: int = 95,
    enable_neural_reflex: bool = True,
    object_pool: str = "procedural",
    usdcraft_entries: Optional[Sequence[object]] = None,
    expanded_workspace: bool = False,
) -> Dict[str, object]:
    """
    Collects a single 28-DoF active-head episode through `PhysicsGraspStudio`.
    If `studio` is passed in, it is reused (recommended for batch runs).
    """
    gen = rng if rng is not None else np.random.default_rng()
    owns_studio = studio is None
    if owns_studio:
        studio = PhysicsGraspStudio(show_viewer=False)

    assert studio is not None
    try:
        if enable_neural_reflex and os.path.exists(DEFAULT_EGGROLL_CKPT):
            st = studio.get_neural_status()
            if not bool(st.get("enabled", False)):
                studio.set_neural_reflex_options(enabled=True, auto_log_hard_cases=False)

        picked_entry: Optional[object] = None
        if shape_choice is not None:
            choice = str(shape_choice)
            if choice.startswith("usdcraft:"):
                aid = choice[len("usdcraft:"):].split(" (", 1)[0].strip()
                pool = list(usdcraft_entries) if usdcraft_entries else list_usdcraft_assets(DEFAULT_USDCRAFT_CATALOG)
                for e in pool:
                    if getattr(e, "asset_id", None) == aid:
                        picked_entry = e
                        break
        else:
            choice, picked_entry = _sample_object_and_meta(
                gen, object_pool=object_pool, usdcraft_entries=usdcraft_entries
            )
        sc_seed = int(seed) if seed is not None else int(gen.integers(0, 100000))
        pose_pool = [p for p in POSE_PRESETS if p not in ("Custom RPY",)]
        pose_preset = str(gen.choice(pose_pool))
        if expanded_workspace:
            obj_x = float(gen.uniform(FRANKA_REACH_SPAWN_X[0], FRANKA_REACH_SPAWN_X[1]))
            obj_y = float(gen.uniform(FRANKA_REACH_SPAWN_Y[0], FRANKA_REACH_SPAWN_Y[1]))
        else:
            obj_x = float(gen.uniform(0.17, 0.29))
            obj_y = float(gen.uniform(-0.18, 0.18))
        yaw_deg = float(gen.uniform(-180.0, 180.0))

        studio.spawn_scene(
            shape_choice=choice,
            seed=sc_seed,
            num_clutter=int(num_clutter),
            override_physics=False,
            obj_x=obj_x,
            obj_y=obj_y,
            pose_preset=pose_preset,
            yaw_deg=yaw_deg,
        )

        # Sample initial head gaze: 70% perturbed off-center, 30% hand-centered
        perturbed_gaze = bool(gen.random() < float(perturb_init_gaze_prob))
        with studio.sim.data_lock:
            studio.head_controller.set_enabled(True)
            if perturbed_gaze and getattr(studio.sim, "has_head_gimbal", False):
                q0_head = studio.head_controller.sample_perturbed_initial_gaze(gen)
                studio._apply_head_cmd_unlocked(q0_head, immediate=True)
            else:
                studio._center_head_on_hand_unlocked(immediate=True)
            init_pose = studio._read_target_pose_unlocked()
            init_pos = np.asarray(init_pose["pos"], dtype=np.float64)

        _record_cb, _assemble_rec = make_vla_frame_recorder(studio, jpeg_quality=jpeg_quality)

        obj_desc = str(studio.target_shape_label).replace("_", " ")
        is_deform = bool(getattr(picked_entry, "is_deformable", False))
        min_lift_cm = 5.0 if is_deform else 7.5
        if skill == "pick_lift":
            task_text = f"pick up and lift the {obj_desc}"
            studio.analyze_grasps(
                topology_filter="auto",
                verify_in_sim=True,
                top_k_verify=5,
                grasp_seed=sc_seed,
                activate_preview=False,
            )
            res = studio.execute_pick(
                cand_choice="0",
                also_place=False,
                record_video=False,
                record_replay=False,
                log_hard_case=False,
                max_attempts=2,
                grasp_seed=sc_seed,
                preserve_head_gaze=True,
                frame_recorder_cb=_record_cb,
            )
            peak_cm = float(res.get("peak_cm", 0.0))
            lift_cm = float(res.get("lift_cm", 0.0))
            disp_cm = float(res.get("disp_cm", 0.0))
            sc = int(res.get("sc", 0))
            n_rec_frames = len(_assemble_rec()["phases"])
            success = bool(sc == 0 and peak_cm >= min_lift_cm and n_rec_frames >= 20)
        elif skill == "pick_place_bin":
            task_text = f"pick up the {obj_desc} and place it in the bin"
            studio.analyze_grasps(
                topology_filter="auto",
                verify_in_sim=True,
                top_k_verify=5,
                grasp_seed=sc_seed,
                activate_preview=False,
            )
            res = studio.execute_pick(
                cand_choice="0",
                also_place=True,
                place_x=-0.125,
                place_y=0.0,
                place_z=-0.05,
                place_clearance=0.11,
                record_video=False,
                record_replay=False,
                log_hard_case=False,
                max_attempts=2,
                grasp_seed=sc_seed,
                preserve_head_gaze=True,
                frame_recorder_cb=_record_cb,
            )
            with studio.sim.data_lock:
                fin_pose = studio._read_target_pose_unlocked()
            fin_pos = np.asarray(fin_pose["pos"], dtype=np.float64)
            bin_xy_err = float(math.hypot(fin_pos[0] - (-0.125), fin_pos[1] - 0.0))
            peak_cm = float(res.get("pick_peak_cm", res.get("peak_cm", 0.0)))
            lift_cm = float(res.get("pick_lift_cm", res.get("lift_cm", 0.0)))
            disp_cm = float(np.linalg.norm(fin_pos[:2] - init_pos[:2]) * 100.0)
            sc = int(res.get("sc", 0))
            n_rec_frames = len(_assemble_rec()["phases"])
            success = bool(sc == 0 and peak_cm >= min_lift_cm and bin_xy_err <= 0.16 and fin_pos[2] <= 0.08 and n_rec_frames >= 25)
        elif skill == "push_slide":
            ang_deg = float(gen.choice([0.0, 90.0, 180.0, 270.0]))
            dist_m = float(gen.uniform(0.08, 0.12))
            task_text = f"push the {obj_desc} {_direction_word_from_deg(ang_deg)}"
            res = studio.execute_push(
                angle_deg=ang_deg,
                distance_m=dist_m,
                posture_mode="auto",
                record_video=False,
                record_replay=False,
                log_hard_case=False,
                preserve_head_gaze=True,
                frame_recorder_cb=_record_cb,
            )
            peak_cm = float(res.get("peak_cm", 0.0))
            lift_cm = float(res.get("lift_cm", 0.0))
            disp_cm = float(res.get("disp_cm", 0.0))
            sc = int(res.get("sc", 0))
            n_rec_frames = len(_assemble_rec()["phases"])
            success = bool(sc == 0 and disp_cm >= 4.0 and n_rec_frames >= 20)
        else:
            raise ValueError(f"Unknown skill '{skill}'")

        rec_ep = _assemble_rec()
        rec_ep.update({
            "task_text": task_text,
            "skill": str(skill),
            "shape_type": str(choice),
            "shape_label": str(studio.target_shape_label),
            "seed": int(sc_seed),
            "perturbed_init_gaze": bool(perturbed_gaze),
            "neural_reflex": bool(res.get("neural_reflex_used", False)),
            "lift_cm": float(lift_cm),
            "peak_cm": float(peak_cm),
            "disp_cm": float(disp_cm),
            "sc": int(sc),
            "success": bool(success),
            "asset_id": str(getattr(picked_entry, "asset_id", choice)),
            "asset_source": "usdcraft" if choice.startswith("usdcraft:") else "procedural",
            "physics_type": str(getattr(picked_entry, "physics_type", "rigid")),
            "is_deformable": bool(is_deform),
        })
        return rec_ep
    finally:
        if owns_studio and studio is not None:
            studio.close()


def save_studio_vla_episode(ep_data: Dict[str, object], filepath: str) -> str:
    """Writes a collected 28-DoF episode to HDF5 with variable-length JPEG-95 image storage."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    vlen_u8 = h5py.vlen_dtype(np.dtype("uint8"))
    n_frames = int(ep_data["qpos_28d"].shape[0])

    with h5py.File(filepath, "w") as f:
        obs_g = f.create_group("observations")
        act_g = f.create_group("actions")

        h_ds = obs_g.create_dataset("head_rgb_jpeg", (n_frames,), dtype=vlen_u8)
        w_ds = obs_g.create_dataset("wrist_rgb_jpeg", (n_frames,), dtype=vlen_u8)
        for i in range(n_frames):
            h_ds[i] = ep_data["head_rgb_jpeg"][i]
            w_ds[i] = ep_data["wrist_rgb_jpeg"][i]

        obs_g.create_dataset("qpos_28d", data=ep_data["qpos_28d"])
        obs_g.create_dataset("qvel_28d", data=ep_data["qvel_28d"])
        obs_g.create_dataset("head_qpos_3d", data=ep_data["head_qpos_3d"])
        obs_g.create_dataset("tactile_zones", data=ep_data["tactile_zones"])
        obs_g.create_dataset("wrist_ft_raw", data=ep_data["wrist_ft_raw"])
        obs_g.create_dataset("hand_ext_wrench", data=ep_data["hand_ext_wrench"])
        obs_g.create_dataset("arm_torques", data=ep_data["arm_torques"])
        obs_g.create_dataset("self_collision", data=ep_data["self_collision"])
        obs_g.create_dataset("hand_uv_norm", data=ep_data["hand_uv_norm"])
        obs_g.create_dataset("obj_uv_norm", data=ep_data["obj_uv_norm"])
        obs_g.create_dataset("gaze_visibility", data=ep_data["gaze_visibility"])

        act_g.create_dataset("action_28d", data=ep_data["action_28d"])
        act_g.create_dataset("head_action_3d", data=ep_data["head_action_3d"])

        f.attrs["schema_version"] = "2.0_28d_hd_jpeg"
        f.attrs["task_text"] = str(ep_data["task_text"])
        f.attrs["episode_type"] = str(ep_data["skill"])
        f.attrs["shape_type"] = str(ep_data["shape_type"])
        f.attrs["shape_label"] = str(ep_data["shape_label"])
        f.attrs["seed"] = int(ep_data["seed"])
        f.attrs["head_resolution"] = np.array([1280, 720], dtype=np.int32)
        f.attrs["wrist_resolution"] = np.array([640, 480], dtype=np.int32)
        f.attrs["perturbed_init_gaze"] = bool(ep_data["perturbed_init_gaze"])
        f.attrs["neural_reflex"] = bool(ep_data["neural_reflex"])
        f.attrs["total_timesteps"] = int(n_frames)
        f.attrs["lift_cm"] = float(ep_data["lift_cm"])
        f.attrs["peak_cm"] = float(ep_data["peak_cm"])
        f.attrs["disp_cm"] = float(ep_data["disp_cm"])
        f.attrs["sc"] = int(ep_data["sc"])
        f.attrs["success"] = bool(ep_data["success"])
        f.attrs["asset_id"] = str(ep_data.get("asset_id", ep_data["shape_type"]))
        f.attrs["asset_source"] = str(ep_data.get("asset_source", "procedural"))
        f.attrs["physics_type"] = str(ep_data.get("physics_type", "rigid"))
        f.attrs["is_deformable"] = bool(ep_data.get("is_deformable", False))
        f.attrs["source"] = str(ep_data.get("source", "studio_vla_collector"))
        if ep_data.get("source_snapshot_id"):
            f.attrs["source_snapshot_id"] = str(ep_data["source_snapshot_id"])
    return filepath


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Collect 28-DoF Active-Head HD Demos via PhysicsGraspStudio")
    parser.add_argument("--output_dir", type=str, default="data/studio_vla_28d")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max_attempts", type=int, default=500)
    parser.add_argument("--num_clutter", type=int, default=1)
    parser.add_argument("--perturb_init_prob", type=float, default=0.70)
    parser.add_argument("--jpeg_quality", type=int, default=95)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skills", type=str, nargs="+", default=["pick_lift", "pick_place_bin", "push_slide"])
    parser.add_argument("--object_pool", type=str, default="procedural", choices=["procedural", "usdcraft", "mixed"])
    parser.add_argument("--usdcraft_catalog", type=str, default=DEFAULT_USDCRAFT_CATALOG)
    parser.add_argument("--physics_types", type=str, default="", help="Comma-separated USDCraft physics types filter")
    parser.add_argument("--expanded_workspace", action="store_true", help="Sample across expanded 1.40m x 1.60m reach")
    parser.add_argument("--workers", type=int, default=1, help="Parallel subprocess worker count")
    args = parser.parse_args(argv)

    n_workers = max(1, int(args.workers))
    if n_workers > 1:
        os.makedirs(args.output_dir, exist_ok=True)
        eps_per_w = int(math.ceil(float(args.episodes) / n_workers))
        att_per_w = int(math.ceil(float(args.max_attempts) / n_workers))
        procs: List[Tuple[int, str, subprocess.Popen]] = []
        base_abs = os.path.abspath(args.output_dir).rstrip(os.sep)
        for wi in range(n_workers):
            w_dir = f"{base_abs}_w{wi}"
            os.makedirs(w_dir, exist_ok=True)
            cmd = [
                sys.executable, "-m", "tactile.studio_vla_collector",
                "--output_dir", w_dir,
                "--episodes", str(eps_per_w),
                "--max_attempts", str(att_per_w),
                "--num_clutter", str(args.num_clutter),
                "--perturb_init_prob", str(args.perturb_init_prob),
                "--jpeg_quality", str(args.jpeg_quality),
                "--seed", str(int(args.seed) + wi * 1009),
                "--object_pool", str(args.object_pool),
                "--usdcraft_catalog", str(args.usdcraft_catalog),
                "--workers", "1",
                "--skills", *list(args.skills),
            ]
            if args.physics_types:
                cmd.extend(["--physics_types", str(args.physics_types)])
            if args.expanded_workspace:
                cmd.append("--expanded_workspace")
            procs.append((wi, w_dir, subprocess.Popen(cmd)))

        start_idx = _find_next_episode_idx(args.output_dir)
        merged = 0
        for wi, w_dir, p in procs:
            rc = p.wait()
            w_files = sorted(glob.glob(os.path.join(w_dir, "episode_*.h5")))
            for fpath in w_files:
                if merged < int(args.episodes):
                    shutil.move(fpath, os.path.join(args.output_dir, f"episode_{start_idx + merged:04d}.h5"))
                    merged += 1
            shutil.rmtree(w_dir, ignore_errors=True)
            print(f"[StudioVLA] Worker {wi} exit={rc} contributed={len(w_files)}")
        print(f"[StudioVLA] Merged {merged}/{args.episodes} episodes -> {args.output_dir}")
        return

    p_filter = [p.strip() for p in str(args.physics_types).split(",") if p.strip()] or None
    uc_entries = list_usdcraft_assets(args.usdcraft_catalog, physics_filter=p_filter) if args.object_pool in ("usdcraft", "mixed") else []

    rng = np.random.default_rng(args.seed)
    start_idx = _find_next_episode_idx(args.output_dir)
    studio = PhysicsGraspStudio(show_viewer=False)
    saved = 0
    attempts = 0
    skill_counts = {s: 0 for s in args.skills}
    t0 = time.monotonic()
    try:
        while saved < args.episodes and attempts < args.max_attempts:
            attempts += 1
            skill = args.skills[(attempts - 1) % len(args.skills)]
            clutter_n = int(rng.integers(0, max(1, int(args.num_clutter) + 1)))
            ep = collect_studio_vla_episode(
                studio=studio,
                rng=rng,
                skill=skill,
                num_clutter=clutter_n,
                perturb_init_gaze_prob=args.perturb_init_prob,
                jpeg_quality=args.jpeg_quality,
                object_pool=args.object_pool,
                usdcraft_entries=uc_entries,
                expanded_workspace=bool(args.expanded_workspace),
            )
            tag = "PASS" if ep["success"] else "SKIP"
            if ep["success"]:
                fpath = os.path.join(args.output_dir, f"episode_{start_idx + saved:04d}.h5")
                save_studio_vla_episode(ep, fpath)
                saved += 1
                skill_counts[skill] += 1
            print(
                f"[StudioVLA] att={attempts:4d} saved={saved:4d}/{args.episodes} [{tag}] | "
                f"skill={skill:14s} | '{ep['task_text']}' | T={len(ep['qpos_28d'])} "
                f"peak={ep['peak_cm']:+.1f}cm disp={ep['disp_cm']:.1f}cm sc={ep['sc']}"
            )
        print(
            f"[StudioVLA] Done: {saved}/{args.episodes} saved ({attempts} attempts, "
            f"{time.monotonic() - t0:.1f}s) | {skill_counts} -> {args.output_dir}"
        )
    finally:
        studio.close()


if __name__ == "__main__":
    main()
