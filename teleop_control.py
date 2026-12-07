#!/usr/bin/env python3
"""
DexGraspVLA Real-Time Vision Teleoperation & Demonstration Collector
===================================================================

Controls the 7-DoF Franka Emika Panda arm and 18-DoF Shadow Dexterous Hand
in MuJoCo in real time from MediaPipe hand tracking (IP smartphone camera,
USB webcam, or synthetic dry-run source), with built-in HDF5 episodic
demonstration recording compatible with `training/convert_dataset_to_zarr.py`.

Hotkeys (active in both OpenCV HUD and MuJoCo 3D Viewer):
  [Space]     Toggle Clutch (Pause / Resume tracking to reposition hand or tune sliders)
  [C]         Start countdown calibration settle & sync neutral pose (+ save YAML)
  [P]         Save current 7-arm + 18-hand actuator array from Control sliders to initial pose file
  [[] / []]   Decrease / Increase Actuation Factor (+/- 0.05) live
  [O]         Toggle Wrist Orientation (Top-Down+Yaw <-> Full 6-DoF)
  [M]         Toggle Camera Mounting Preset (Overhead <-> Front)
  [W] / [S]   Trim target vertical height +/- 1.5 cm
  [E]         Start / Stop HDF5 Episode Recording
  [Y] / [N]   Save stopped episode as Success / Failed
  [Backspace] Discard stopped episode
  [T]         Cycle active object metadata tag (soda_can / chips_packet)
  [R]         Reset robot to initial arm posture & reset/randomize objects
  [Q] / [Esc] Quit cleanly

Usage:
  python teleop_control.py
  python teleop_control.py --tune_pose
  python teleop_control.py --source http://192.168.1.43:8080/video --calib_delay 3.0 --actuation_factor 0.35
  python teleop_control.py --source 0 --preset front --mirror --no_left_hand_clutch
  python teleop_control.py --source synthetic --no_viewer --max_steps 120
"""

import os

# Use EGL for MuJoCo's background offscreen RendererThread BEFORE importing mujoco.
# Prevents GLX/X11 BadAccess and Wayland GLFW/Qt exit deadlocks.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import gc
import queue
import sys
import time
import traceback
from typing import Optional, Tuple

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from mujoco_interface import MuJoCoInterface
from teleop import (
    FRANKA_ACT_LOWER,
    FRANKA_ACT_UPPER,
    SHADOW_ACT_LOWER,
    SHADOW_ACT_UPPER,
    HandTrackerWorker,
    ShadowHandRetargeter,
    SyntheticHandSource,
    TeleopConfig,
    TeleopDatasetRecorder,
    TeleopIKSolver,
    WorkspaceMapper,
    WorkspaceTarget,
    load_initial_actuators,
    save_initial_actuators,
)
from teleop.retargeting import FRANKA_HOME, R_PALM_TOPDOWN_BASE, apply_hand_18d_to_qpos


OBJECT_META_PRESETS = [
    ("soda_can", "blue", "cylinder_can"),
    ("chips_packet", "orange", "box_medium"),
]


def _get_hand_qpos_qvel_indices(model: mujoco.MjModel) -> Tuple[np.ndarray, np.ndarray]:
    qpos_idx = []
    qvel_idx = []
    for jid in range(model.njnt):
        name = model.joint(jid).name
        if name.startswith("rh_"):
            qpos_idx.append(int(model.jnt_qposadr[jid]))
            qvel_idx.append(int(model.jnt_dofadr[jid]))
    return np.asarray(qpos_idx, dtype=np.int32), np.asarray(qvel_idx, dtype=np.int32)


def _get_arm_qvel_indices(model: mujoco.MjModel) -> np.ndarray:
    return np.asarray([int(model.joint(f"joint{i}").dofadr[0]) for i in range(1, 8)], dtype=np.int32)


def compute_ready_arm_qpos(model: mujoco.MjModel, cfg: TeleopConfig, start_home: bool = False) -> np.ndarray:
    """Computes ergonomic neutral hover posture above center of workbench_base4."""
    if start_home:
        return FRANKA_HOME.copy()
    ik = TeleopIKSolver(model, cfg, FRANKA_HOME.copy())
    return ik.solve_static_pose(
        goal_pos=np.array([0.25, 0.0, 0.25], dtype=np.float64),
        goal_rot=R_PALM_TOPDOWN_BASE.copy(),
    )


def resolve_initial_actuators(
    model: mujoco.MjModel,
    cfg: TeleopConfig,
    start_home: bool = False,
    init_pose_file: Optional[str] = None,
    init_arm_cli: Optional[Tuple[float, ...]] = None,
    preserve_posture_override: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    """
    Resolves initial (arm_7d, hand_18d, nullspace_ref_7d, description_str).
    Priority: --start_home > --init_arm > --init_pose / default file > computed ready hover.
    """
    if start_home:
        return FRANKA_HOME.copy(), np.zeros(18, dtype=np.float64), None, "FRANKA_HOME (--start_home)"

    if init_arm_cli is not None:
        arm_7d = np.clip(np.asarray(init_arm_cli, dtype=np.float64).reshape(7), FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
        hand_18d = np.zeros(18, dtype=np.float64)
        preserve = cfg.preserve_init_arm_posture if preserve_posture_override is None else preserve_posture_override
        ns_ref = arm_7d.copy() if preserve else None
        return arm_7d, hand_18d, ns_ref, f"--init_arm {np.round(arm_7d, 3).tolist()}"

    pose_path = init_pose_file or cfg.init_pose_path
    loaded = load_initial_actuators(pose_path, ignore_enabled_flag=(init_pose_file is not None))
    if loaded is not None:
        arm_7d, hand_18d, file_preserve = loaded
        preserve = file_preserve if preserve_posture_override is None else preserve_posture_override
        cfg.preserve_init_arm_posture = preserve
        ns_ref = arm_7d.copy() if preserve else None
        return arm_7d, hand_18d, ns_ref, f"file:{pose_path} (preserve_posture={preserve})"

    arm_7d = compute_ready_arm_qpos(model, cfg, start_home=False)
    return arm_7d, np.zeros(18, dtype=np.float64), None, "computed ready hover"


def reset_teleop_scene(
    sim: MuJoCoInterface,
    hand_qpos_idx: np.ndarray,
    hand_qvel_idx: np.ndarray,
    arm_qvel_idx: np.ndarray,
    ready_arm_q: np.ndarray,
    ik_solver: TeleopIKSolver,
    hand_retargeter: ShadowHandRetargeter,
    workspace_mapper: WorkspaceMapper,
    ready_hand_18d: Optional[np.ndarray] = None,
    nullspace_ref: Optional[np.ndarray] = None,
    randomize_objects: bool = False,
    soda_pos: Optional[Tuple[float, float]] = None,
    chips_pos: Optional[Tuple[float, float]] = None,
) -> None:
    """Resets Franka+Shadow joints/velocities without disturbing free objects unless requested."""
    if randomize_objects:
        sim.randomize_objects()
    elif soda_pos is not None or chips_pos is not None:
        sim.place_objects(soda_xy=soda_pos, chips_xy=chips_pos)

    init_hand = (
        np.zeros(18, dtype=np.float64)
        if ready_hand_18d is None
        else np.asarray(ready_hand_18d, dtype=np.float64).reshape(18)
    )

    with sim.data_lock:
        sim.data.qpos[sim.arm_joint_ids] = ready_arm_q
        sim.data.qvel[arm_qvel_idx] = 0.0
        if len(hand_qpos_idx) > 0:
            sim.data.qpos[hand_qpos_idx] = 0.0
            apply_hand_18d_to_qpos(sim.model, sim.data, init_hand)
            sim.data.qvel[hand_qvel_idx] = 0.0
        sim.data.ctrl[sim.arm_actuator_ids] = ready_arm_q
        sim.data.ctrl[sim.hand_actuator_ids] = init_hand
        sim.last_hand_action_6d = init_hand.copy()
        mujoco.mj_forward(sim.model, sim.data)
        for _ in range(30):
            mujoco.mj_step(sim.model, sim.data)

    ik_solver.reset(ready_arm_q, nullspace_ref=nullspace_ref)
    hand_retargeter.reset(hold_zero=True, init_18d=init_hand)
    ee_pos, ee_rot = ik_solver.get_ee_pose(ready_arm_q)
    workspace_mapper.reset_hold(ee_pos, ee_rot, clear_trim=False)


def render_hud(
    pkt,
    cfg: TeleopConfig,
    ws_target: WorkspaceTarget,
    ik_solver: TeleopIKSolver,
    hand_6d: np.ndarray,
    tactile_forces: np.ndarray,
    head_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    recorder: TeleopDatasetRecorder,
    target_meta: Tuple[str, str, str],
    loop_fps: float,
    status_toast: str,
) -> np.ndarray:
    """Composes a clean 1280x480 telemetry dashboard for live webcam + MuJoCo supervision."""
    cam_w, cam_h = 640, 480
    if pkt.frame_bgr is not None:
        cam_panel = cv2.resize(pkt.frame_bgr, (cam_w, cam_h), interpolation=cv2.INTER_AREA)
        if cfg.mirror_display:
            cam_panel = cv2.flip(cam_panel, 1)
    else:
        cam_panel = np.full((cam_h, cam_w, 3), 24, dtype=np.uint8)
        cv2.putText(
            cam_panel,
            "Waiting for camera frames...",
            (130, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (180, 180, 180),
            2,
        )

    # Top engagement banner on webcam panel
    reason_colors = {
        "ACTIVE": (35, 165, 45),
        "WAIT_HAND": (0, 145, 220),
        "CALIBRATING": (0, 185, 245),
        "MANUAL_PAUSE": (0, 155, 225),
        "LEFT_CLUTCH": (0, 195, 235),
        "HAND_LOST": (45, 55, 210),
    }
    banner_col = reason_colors.get(ws_target.clutch_reason, (80, 80, 80))
    cv2.rectangle(cam_panel, (0, 0), (cam_w, 42), (18, 20, 24), -1)
    cv2.rectangle(cam_panel, (8, 6), (225, 36), banner_col, -1)
    banner_txt = (
        f"SYNC {ws_target.calib_remaining_s:.1f}s"
        if ws_target.clutch_reason == "CALIBRATING"
        else ws_target.clutch_reason
    )
    cv2.putText(
        cam_panel,
        banner_txt,
        (18, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    depth_txt = (
        f"CamFPS:{pkt.fps:4.1f}  PnP Z:{pkt.primary_hand.palm_pos_cam_m[2]:.2f}m"
        if pkt.primary_hand is not None
        else f"CamFPS:{pkt.fps:4.1f}  No {cfg.primary_hand} Hand"
    )
    cv2.putText(cam_panel, depth_txt, (240, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 235, 240), 1)

    # Prominent countdown / hand settle overlay when calibrating or waiting
    if ws_target.clutch_reason in ("WAIT_HAND", "CALIBRATING"):
        box_y0 = cam_h - 104
        box_y1 = cam_h - 38
        cv2.rectangle(cam_panel, (24, box_y0), (cam_w - 24, box_y1), (18, 22, 28), -1)
        cv2.rectangle(cam_panel, (24, box_y0), (cam_w - 24, box_y1), banner_col, 2)
        if ws_target.clutch_reason == "WAIT_HAND":
            msg = f"PLACE {cfg.primary_hand.upper()} HAND IN VIEW TO START {cfg.calib_delay_s:.1f}s SYNC TIMER"
            cv2.putText(cam_panel, msg, (40, box_y0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 1)
        else:
            msg = f"HOLD HAND STEADY... SYNCING ROBOT IN {ws_target.calib_remaining_s:.1f}s"
            cv2.putText(cam_panel, msg, (44, box_y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 240, 255), 2)
            bar_x0, bar_x1 = 44, cam_w - 44
            bar_y0, bar_y1 = box_y0 + 38, box_y0 + 54
            cv2.rectangle(cam_panel, (bar_x0, bar_y0), (bar_x1, bar_y1), (55, 60, 70), -1)
            fill_x = int(bar_x0 + (bar_x1 - bar_x0) * float(np.clip(ws_target.calib_progress, 0.0, 1.0)))
            if fill_x > bar_x0:
                cv2.rectangle(cam_panel, (bar_x0, bar_y0), (fill_x, bar_y1), (40, 220, 120), -1)

    if status_toast:
        cv2.rectangle(cam_panel, (0, cam_h - 32), (cam_w, cam_h), (25, 28, 35), -1)
        cv2.putText(cam_panel, status_toast[:68], (10, cam_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 240, 255), 1)

    # Right side: Top half = Head + Wrist camera views (320x240 each = 640x240)
    head_thumb = cv2.resize(cv2.cvtColor(head_rgb, cv2.COLOR_RGB2BGR), (320, 240))
    wrist_thumb = cv2.resize(cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR), (320, 240))
    cv2.putText(head_thumb, "HEAD CAM", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 160), 2)
    cv2.putText(wrist_thumb, "WRIST CAM", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 160), 2)
    cams_row = np.hstack([head_thumb, wrist_thumb])

    # Bottom right = Telemetry + Tactile Gauges + Recording Status (640x240)
    tele_panel = np.full((240, 640, 3), 24, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    p = ws_target.pos_world
    cv2.putText(
        tele_panel,
        f"Preset[M]: {cfg.camera_preset.upper()}   Orient[O]: {cfg.orientation_mode.upper()}   SimHz: {loop_fps:4.1f}",
        (14, 24),
        font,
        0.50,
        (225, 230, 235),
        1,
    )
    cv2.putText(
        tele_panel,
        f"EE Target: [{p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}]m   Z[W/S]: {ws_target.z_trim_m*100:+.1f}cm   Yaw: {ws_target.yaw_offset_deg:+.1f}deg",
        (14, 48),
        font,
        0.46,
        (170, 220, 255),
        1,
    )
    act_f = ik_solver.joint_conditioner.actuation_factor
    cv2.putText(
        tele_panel,
        f"ActFactor[[/]]: {act_f:.2f}   AvgWin: {cfg.smooth_window}/{cfg.joint_avg_window}   Deadband: {cfg.deadband_mm:.1f}mm   MaxVel: {cfg.max_joint_vel:.1f}",
        (14, 70),
        font,
        0.44,
        (140, 245, 210),
        1,
    )
    cv2.putText(
        tele_panel,
        f"IK PosErr: {ik_solver.last_pos_err_m*1000:4.1f} mm   RotErr: {np.degrees(ik_solver.last_rot_err_rad):4.1f} deg   Target[T]: {target_meta[0]}",
        (14, 92),
        font,
        0.45,
        (190, 200, 210),
        1,
    )

    # 5-digit tactile bars
    cv2.putText(tele_panel, "Tactile Forces (N):", (14, 114), font, 0.45, (220, 220, 220), 1)
    digit_names = ["TH", "FF", "MF", "RF", "LF"]
    for idx, dname in enumerate(digit_names):
        fval = float(tactile_forces[idx]) if idx < len(tactile_forces) else 0.0
        x0 = 14 + idx * 124
        y0 = 122
        bar_w = 108
        fill_w = int(bar_w * min(fval / 5.0, 1.0))
        cv2.rectangle(tele_panel, (x0, y0), (x0 + bar_w, y0 + 18), (55, 60, 70), -1)
        bar_col = (40, 220, 90) if fval < 2.5 else (30, 180, 255)
        if fill_w > 0:
            cv2.rectangle(tele_panel, (x0, y0), (x0 + fill_w, y0 + 18), bar_col, -1)
        cv2.putText(tele_panel, f"{dname}:{fval:.2f}", (x0 + 4, y0 + 14), font, 0.42, (255, 255, 255), 1)

    # Synergy bar
    h_str = " ".join([f"{v:.2f}" for v in hand_6d])
    cv2.putText(tele_panel, f"6D Synergy: [{h_str}]", (14, 162), font, 0.45, (180, 235, 180), 1)

    # Recording banner
    if recorder.active:
        rec_col = (40, 40, 230)
        rec_txt = f"REC ACTIVE  ep_{recorder.episode_counter:04d}  frames={recorder.num_frames} ({recorder.num_frames/max(cfg.record_hz,1):.1f}s)  [E] Stop"
    elif recorder.awaiting_label:
        rec_col = (0, 150, 230)
        rec_txt = f"EPISODE READY ({recorder.num_frames}f): Press [Y] Success  [N] Fail  [Bksp] Discard"
    else:
        rec_col = (45, 55, 65)
        rec_txt = f"Dataset Ready (next: ep_{recorder.episode_counter:04d}.h5)   Press [E] to Start Recording"
    cv2.rectangle(tele_panel, (12, 174), (628, 206), rec_col, -1)
    cv2.putText(tele_panel, rec_txt, (20, 195), font, 0.46, (255, 255, 255), 1)

    cv2.putText(
        tele_panel,
        "Keys: [Space]Pause [C]Calib [P]SavePose [[/]]ActFact [O]6DoF [M]Preset [E]Rec [R]Reset [Q]Quit",
        (14, 228),
        font,
        0.37,
        (160, 170, 180),
        1,
    )

    right_col = np.vstack([cams_row, tele_panel])
    return np.hstack([cam_panel, right_col])


def main() -> None:
    parser = argparse.ArgumentParser(description="DexGraspVLA Real-Time Vision Teleoperation")
    parser.add_argument("--xml", type=str, default="franka_shadow_scene.xml", help="MuJoCo XML path")
    parser.add_argument(
        "--source",
        type=str,
        default="http://192.168.1.43:8080/video",
        help="Camera URL, USB webcam index (e.g. '0'), or 'synthetic' for dry-run tests",
    )
    parser.add_argument(
        "--tune_pose",
        action="store_true",
        help="Interactive actuator tuning mode: drag MuJoCo Viewer's built-in Control sliders and press [P] to save/print initial pose",
    )
    parser.add_argument("--preset", choices=["overhead", "front"], default=None, help="Camera frame preset")
    parser.add_argument(
        "--orientation",
        choices=["topdown_yaw", "full_6dof"],
        default=None,
        help="Wrist orientation mode",
    )
    parser.add_argument("--mirror", action="store_true", help="Mirror OpenCV webcam preview display horizontally")
    parser.add_argument("--hand", choices=["Right", "Left"], default="Right", help="Primary control hand")
    parser.add_argument("--start_home", action="store_true", help="Start at FRANKA_HOME instead of custom initial pose")
    parser.add_argument(
        "--init_pose",
        type=str,
        default=None,
        help="Path to initial actuator file (.yaml/.json/.npy/.txt; default config/teleop_init_pose.yaml)",
    )
    parser.add_argument(
        "--init_arm",
        type=float,
        nargs=7,
        default=None,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6", "J7"),
        help="Override initial 7 arm actuator values (radians) directly from CLI",
    )
    parser.add_argument(
        "--no_preserve_arm_posture",
        action="store_true",
        help="Do not pull IK nullspace elbow/shoulder posture toward initial arm actuators",
    )
    parser.add_argument("--no_viewer", action="store_true", help="Disable MuJoCo passive 3D viewer (OpenCV HUD only)")
    parser.add_argument("--no_display", action="store_true", help="Headless mode (disables both viewer and cv2 window)")
    parser.add_argument("--max_steps", type=int, default=0, help="Exit automatically after N control steps (0=infinite)")
    parser.add_argument("--record_dir", type=str, default="data/teleop_dataset", help="Directory for episode_*.h5 outputs")
    parser.add_argument("--no_record_depth", action="store_true", help="Disable depth capture to reduce disk/render load")
    parser.add_argument("--calibration", type=str, default="config/teleop_calibration.yaml", help="Calibration YAML path")
    parser.add_argument("--reset_cal", action="store_true", help="Ignore saved calibration YAML on startup")
    parser.add_argument("--soda_pos", type=float, nargs=2, default=None, help="Custom XY for soda_can")
    parser.add_argument("--chips_pos", type=float, nargs=2, default=None, help="Custom XY for chips_packet")
    parser.add_argument("--random_pos", action="store_true", help="Randomize tabletop objects on startup")

    # Calibration countdown, actuation blending, and noise protection CLI controls
    parser.add_argument(
        "--calib_delay",
        type=float,
        default=3.0,
        help="Seconds to settle & count down after right-hand detection before syncing robot (0=instant)",
    )
    parser.add_argument(
        "--calib_avg_window",
        type=float,
        default=0.6,
        help="Final settle averaging window (seconds) at the end of calibration countdown",
    )
    parser.add_argument(
        "--reentry_calib_delay",
        type=float,
        default=2.0,
        help="Re-arm settle countdown if right hand disappears longer than N seconds (0=disable)",
    )
    parser.add_argument(
        "--actuation_factor",
        type=float,
        default=0.35,
        help="Actuation blend factor in [0.02, 1.0] (lower=smoother/less noise, higher=snappier)",
    )
    parser.add_argument(
        "--hand_actuation_factor",
        type=float,
        default=None,
        help="Optional separate actuation factor for Shadow Hand fingers (defaults to --actuation_factor)",
    )
    parser.add_argument(
        "--smooth_window",
        type=int,
        default=5,
        help="Running-average window size (frames) on raw detected hand pose & finger angles",
    )
    parser.add_argument(
        "--joint_avg_window",
        type=int,
        default=4,
        help="Running-average window size (ticks) on target robot joints before actuation",
    )
    parser.add_argument(
        "--deadband_mm",
        type=float,
        default=2.5,
        help="Spatial tremor deadband (mm) below which small jitter is ignored",
    )
    parser.add_argument(
        "--max_hand_speed",
        type=float,
        default=0.45,
        help="Maximum allowed camera-space hand speed (m/s) to guard against sudden detection spikes",
    )
    parser.add_argument(
        "--max_joint_vel",
        type=float,
        default=1.8,
        help="Maximum arm joint velocity (rad/s) protecting against sudden movements",
    )
    parser.add_argument(
        "--max_finger_vel",
        type=float,
        default=3.5,
        help="Maximum finger joint velocity (rad/s) protecting against sudden glitches",
    )
    parser.add_argument("--gain_xy", type=float, default=None, help="Horizontal desk-to-workspace gain")
    parser.add_argument("--gain_z", type=float, default=None, help="Vertical depth-to-workspace gain")
    parser.add_argument(
        "--no_left_hand_clutch",
        action="store_true",
        help="Disable left-hand clutch (useful when left hand holds phone above head)",
    )
    args = parser.parse_args()

    if args.tune_pose:
        if args.source == parser.get_default("source"):
            args.source = "synthetic"

    cfg = TeleopConfig(
        camera_source=args.source,
        primary_hand=args.hand,
        clutch_hand="Left" if args.hand == "Right" else "Right",
        mirror_display=bool(args.mirror),
        record_dir=args.record_dir,
        record_depth=not args.no_record_depth,
        calibration_path=args.calibration,
        init_pose_path=args.init_pose or "config/teleop_init_pose.yaml",
        preserve_init_arm_posture=not args.no_preserve_arm_posture,
        calib_delay_s=max(0.0, float(args.calib_delay)),
        calib_avg_window_s=max(0.05, float(args.calib_avg_window)),
        reentry_calib_threshold_s=max(0.0, float(args.reentry_calib_delay)),
        actuation_factor=float(np.clip(args.actuation_factor, 0.02, 1.0)),
        hand_actuation_factor=(
            None if args.hand_actuation_factor is None else float(np.clip(args.hand_actuation_factor, 0.02, 1.0))
        ),
        smooth_window=max(1, int(args.smooth_window)),
        joint_avg_window=max(1, int(args.joint_avg_window)),
        deadband_mm=max(0.0, float(args.deadband_mm)),
        max_hand_speed_mps=max(0.05, float(args.max_hand_speed)),
        max_joint_vel=max(0.1, float(args.max_joint_vel)),
        ik_max_joint_vel=max(0.1, float(args.max_joint_vel)),
        max_finger_vel=max(0.2, float(args.max_finger_vel)),
        enable_left_hand_clutch=not args.no_left_hand_clutch,
    )
    if not args.reset_cal and cfg.load_calibration():
        print(f"[Teleop] Loaded calibration from {cfg.calibration_path} (preset={cfg.camera_preset}, orient={cfg.orientation_mode})")
    if args.preset is not None:
        cfg.camera_preset = args.preset
    if args.orientation is not None:
        cfg.orientation_mode = args.orientation
    if args.gain_xy is not None:
        cfg.gain_xy = float(args.gain_xy)
    if args.gain_z is not None:
        cfg.gain_z = float(args.gain_z)

    # Initialize simulation
    sim = MuJoCoInterface(
        xml_path=args.xml,
        soda_pos=args.soda_pos,
        chips_pos=args.chips_pos,
        random_pos=args.random_pos,
    )
    hand_qpos_idx, hand_qvel_idx = _get_hand_qpos_qvel_indices(sim.model)
    arm_qvel_idx = _get_arm_qvel_indices(sim.model)

    ready_arm_q, ready_hand_18d, nullspace_ref, init_desc = resolve_initial_actuators(
        sim.model,
        cfg,
        start_home=args.start_home,
        init_pose_file=args.init_pose,
        init_arm_cli=tuple(args.init_arm) if args.init_arm is not None else None,
        preserve_posture_override=(False if args.no_preserve_arm_posture else None),
    )
    ik_solver = TeleopIKSolver(sim.model, cfg, ready_arm_q, nullspace_ref=nullspace_ref)
    hand_retargeter = ShadowHandRetargeter(cfg)
    init_pos, init_rot = ik_solver.get_ee_pose(ready_arm_q)
    workspace_mapper = WorkspaceMapper(cfg, init_pos, init_rot)
    if args.tune_pose:
        workspace_mapper.paused = True

    reset_teleop_scene(
        sim=sim,
        hand_qpos_idx=hand_qpos_idx,
        hand_qvel_idx=hand_qvel_idx,
        arm_qvel_idx=arm_qvel_idx,
        ready_arm_q=ready_arm_q,
        ik_solver=ik_solver,
        hand_retargeter=hand_retargeter,
        workspace_mapper=workspace_mapper,
        ready_hand_18d=ready_hand_18d,
        nullspace_ref=nullspace_ref,
        randomize_objects=args.random_pos,
        soda_pos=args.soda_pos,
        chips_pos=args.chips_pos,
    )

    recorder = TeleopDatasetRecorder(
        output_dir=cfg.record_dir,
        chunk_horizon=cfg.chunk_horizon,
        record_depth=cfg.record_depth,
    )

    # Start hand tracker (synthetic or live MediaPipe)
    if args.source.lower() == "synthetic":
        tracker = SyntheticHandSource(width=640, height=480, fov_deg=cfg.camera_fov_deg)
    else:
        cam_arg = int(args.source) if args.source.isdigit() else args.source
        tracker = HandTrackerWorker(
            camera_source=cam_arg,
            model_path=cfg.model_path,
            primary_hand=cfg.primary_hand,
            clutch_hand=cfg.clutch_hand,
            inference_width=cfg.inference_width,
            fov_deg=cfg.camera_fov_deg,
        )
    tracker.start()

    key_queue: "queue.Queue[str]" = queue.Queue()

    def _glfw_key_callback(keycode: int) -> None:
        if keycode == ord(" "):
            key_queue.put("SPACE")
        elif keycode in (ord("c"), ord("C")):
            key_queue.put("CALIBRATE")
        elif keycode in (ord("p"), ord("P")):
            key_queue.put("SAVE_INIT_POSE")
        elif keycode == ord("["):
            key_queue.put("ACT_DOWN")
        elif keycode == ord("]"):
            key_queue.put("ACT_UP")
        elif keycode in (ord("o"), ord("O")):
            key_queue.put("ORIENT")
        elif keycode in (ord("m"), ord("M")):
            key_queue.put("PRESET")
        elif keycode in (ord("w"), ord("W")):
            key_queue.put("Z_UP")
        elif keycode in (ord("s"), ord("S")):
            key_queue.put("Z_DOWN")
        elif keycode in (ord("e"), ord("E")):
            key_queue.put("REC_TOGGLE")
        elif keycode in (ord("y"), ord("Y")):
            key_queue.put("SAVE_SUCCESS")
        elif keycode in (ord("n"), ord("N")):
            key_queue.put("SAVE_FAIL")
        elif keycode in (259, 8):
            key_queue.put("DISCARD")
        elif keycode in (ord("t"), ord("T")):
            key_queue.put("TARGET_CYCLE")
        elif keycode in (ord("r"), ord("R")):
            key_queue.put("RESET")
        elif keycode in (ord("q"), ord("Q"), 256, 27):
            key_queue.put("QUIT")

    hud_win = "DexGraspVLA Teleop HUD"
    if not args.no_display:
        cv2.namedWindow(hud_win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(hud_win, 1280, 480)

    target_idx = 0
    step_count = 0
    rec_every = max(1, int(round(cfg.control_hz / max(cfg.record_hz, 1))))
    frame_dt = 1.0 / cfg.control_hz
    if args.tune_pose:
        toast_msg = "Tuning mode: drag MuJoCo Control sliders, press [P] to save/print"
    else:
        toast_msg = (
            f"Place {cfg.primary_hand} hand in view ({cfg.calib_delay_s:.1f}s settle timer)"
            if cfg.calib_delay_s > 0.0
            else "Move hand in camera view to begin teleop ([C] to calibrate zero)"
        )
    toast_until = time.monotonic() + 5.0
    loop_fps = cfg.control_hz
    fps_counter = 0
    fps_t0 = time.monotonic()
    calib_save_pending = False
    prev_clutch_reason = "WAIT_HAND" if cfg.calib_delay_s > 0.0 else "ACTIVE"

    t_loop_start = time.monotonic()
    prev_tick_t0 = t_loop_start
    viewer_ctx = None
    try:
        if not args.no_viewer and not args.no_display:
            viewer_ctx = mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=_glfw_key_callback)
            viewer = viewer_ctx.__enter__()
        else:
            viewer = None

        print("\n============================================================")
        if args.tune_pose:
            print(" DexGraspVLA Native Actuator Tuning Mode (--tune_pose)")
            print("  1. Drag 'Control' sliders on the right panel in MuJoCo Viewer.")
            print(f"  2. Press [P] to print & save current actuators to: {cfg.init_pose_path}")
            print("  3. Press [Q] or [Esc] to exit.")
        else:
            print(" DexGraspVLA Vision Teleoperation Started")
            print(f"  InitPose   : {init_desc}")
            print(f"  Source     : {args.source}  | Preset: {cfg.camera_preset}  | Orient: {cfg.orientation_mode}")
            print(
                f"  Sync/Noise : calib_delay={cfg.calib_delay_s:.1f}s (avg={cfg.calib_avg_window_s:.2f}s) | "
                f"actuation_factor={cfg.actuation_factor:.2f}"
            )
            print(
                f"  Filters    : smooth_win={cfg.smooth_window} | joint_avg={cfg.joint_avg_window} | "
                f"deadband={cfg.deadband_mm:.1f}mm | max_hand_spd={cfg.max_hand_speed_mps:.2f}m/s | "
                f"max_jvel={cfg.max_joint_vel:.2f}rad/s"
            )
            print(f"  Dataset    : {cfg.record_dir}")
        print("============================================================\n")

        while True:
            if viewer is not None and not viewer.is_running():
                break
            if args.max_steps > 0 and step_count >= args.max_steps:
                break

            tick_t0 = time.monotonic()
            step_dt = float(np.clip(tick_t0 - prev_tick_t0, 0.005, 0.05))
            prev_tick_t0 = tick_t0
            pkt = tracker.get_latest()

            # Drain keyboard events
            quit_requested = False
            while not key_queue.empty():
                cmd = key_queue.get_nowait()
                if cmd == "QUIT":
                    quit_requested = True
                    break
                elif cmd == "SPACE":
                    paused = workspace_mapper.toggle_pause()
                    toast_msg = "Clutch PAUSED (reposition hand freely)" if paused else "Clutch ENGAGED (tracking live)"
                    toast_until = tick_t0 + 2.5
                elif cmd == "CALIBRATE":
                    if cfg.calib_delay_s > 0.0:
                        workspace_mapper.start_calibration()
                        calib_save_pending = True
                        toast_msg = f"Countdown armed ({cfg.calib_delay_s:.1f}s) - hold {cfg.primary_hand} hand steady"
                    else:
                        ok = workspace_mapper.calibrate_neutral(pkt.primary_hand)
                        if ok:
                            saved = cfg.save_calibration()
                            toast_msg = f"Calibrated neutral pose & saved {os.path.basename(saved)}"
                        else:
                            toast_msg = "Calibration skipped: primary hand not visible"
                    toast_until = tick_t0 + 3.0
                elif cmd in ("ACT_DOWN", "ACT_UP"):
                    delta_af = -0.05 if cmd == "ACT_DOWN" else 0.05
                    new_af = round(float(np.clip(ik_solver.joint_conditioner.actuation_factor + delta_af, 0.02, 1.0)), 2)
                    ik_solver.set_actuation_factor(new_af)
                    if args.hand_actuation_factor is None:
                        hand_retargeter.set_actuation_factor(new_af)
                    cfg.actuation_factor = new_af
                    toast_msg = f"Actuation Factor: {new_af:.2f}"
                    toast_until = tick_t0 + 2.0
                elif cmd == "ORIENT":
                    mode = workspace_mapper.toggle_orientation_mode()
                    toast_msg = f"Wrist Orientation -> {mode.upper()}"
                    toast_until = tick_t0 + 2.5
                elif cmd == "PRESET":
                    preset = workspace_mapper.toggle_preset()
                    toast_msg = f"Camera Preset -> {preset.upper()}"
                    toast_until = tick_t0 + 2.5
                elif cmd == "Z_UP":
                    zt = workspace_mapper.adjust_z_trim(+0.015)
                    toast_msg = f"Z Trim: {zt*100:+.1f} cm"
                    toast_until = tick_t0 + 1.5
                elif cmd == "Z_DOWN":
                    zt = workspace_mapper.adjust_z_trim(-0.015)
                    toast_msg = f"Z Trim: {zt*100:+.1f} cm"
                    toast_until = tick_t0 + 1.5
                elif cmd == "TARGET_CYCLE":
                    target_idx = (target_idx + 1) % len(OBJECT_META_PRESETS)
                    toast_msg = f"HDF5 Target Tag -> {OBJECT_META_PRESETS[target_idx][0]}"
                    toast_until = tick_t0 + 2.0
                elif cmd == "SAVE_INIT_POSE":
                    with sim.data_lock:
                        cur_arm_q = np.clip(sim.data.ctrl[sim.arm_actuator_ids].copy(), FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
                        cur_hand_18d = (
                            np.clip(sim.data.ctrl[sim.hand_actuator_ids].copy(), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
                            if len(sim.hand_actuator_ids) == 18
                            else hand_retargeter.last_18d.copy()
                        )
                    saved_pose_path = save_initial_actuators(
                        cfg.init_pose_path,
                        cur_arm_q,
                        cur_hand_18d,
                        preserve_arm_posture=cfg.preserve_init_arm_posture,
                        enabled=True,
                    )
                    ready_arm_q = cur_arm_q.copy()
                    ready_hand_18d = cur_hand_18d.copy()
                    if cfg.preserve_init_arm_posture:
                        nullspace_ref = ready_arm_q.copy()
                        ik_solver.set_nullspace_ref(nullspace_ref)
                    toast_msg = f"Saved initial pose -> {os.path.basename(saved_pose_path)}"
                    toast_until = tick_t0 + 4.0
                    print(f"\n============================================================")
                    print(f" [InitPose] Saved initial pose to: {saved_pose_path}")
                    print(f"============================================================")
                    try:
                        with open(saved_pose_path, "r", encoding="utf-8") as f:
                            print(f.read().strip())
                    except Exception:
                        print(f"arm_actuators: {np.round(ready_arm_q, 4).tolist()}")
                    print(f"============================================================\n")
                elif cmd == "RESET":
                    if recorder.active:
                        recorder.discard_episode()
                    calib_save_pending = False
                    reset_teleop_scene(
                        sim=sim,
                        hand_qpos_idx=hand_qpos_idx,
                        hand_qvel_idx=hand_qvel_idx,
                        arm_qvel_idx=arm_qvel_idx,
                        ready_arm_q=ready_arm_q,
                        ik_solver=ik_solver,
                        hand_retargeter=hand_retargeter,
                        workspace_mapper=workspace_mapper,
                        ready_hand_18d=ready_hand_18d,
                        nullspace_ref=nullspace_ref,
                        randomize_objects=args.random_pos,
                        soda_pos=args.soda_pos,
                        chips_pos=args.chips_pos,
                    )
                    toast_msg = (
                        f"Reset complete ({cfg.calib_delay_s:.1f}s settle timer armed)"
                        if cfg.calib_delay_s > 0.0
                        else "Scene & robot reset to initial pose"
                    )
                    toast_until = tick_t0 + 2.5
                elif cmd == "REC_TOGGLE":
                    if recorder.awaiting_label:
                        toast_msg = "Press [Y] Success, [N] Fail, or [Bksp] Discard current recording first"
                        toast_until = tick_t0 + 3.0
                    elif not recorder.active:
                        ep_id = recorder.start_episode()
                        toast_msg = f"Recording started -> episode_{ep_id:04d}.h5"
                        toast_until = tick_t0 + 2.5
                    else:
                        n_f = recorder.stop_for_labeling()
                        if n_f > 0:
                            # Auto bin check hint
                            obj_name = OBJECT_META_PRESETS[target_idx][0]
                            try:
                                opos = sim.get_body_pos(obj_name)
                                auto_ok = bool(opos[0] < -0.05 and -0.25 <= opos[1] <= 0.25)
                            except Exception:
                                auto_ok = False
                            hint = "AUTO-BIN HIT" if auto_ok else "NOT IN BIN"
                            toast_msg = f"Stopped ({n_f}f, {hint}): Press [Y] Success / [N] Fail / [Bksp] Discard"
                            print(f"[Recorder] Stopped recording ({n_f} frames, {hint}). Waiting for Y/N/Bksp...")
                        else:
                            toast_msg = "Stopped empty recording (0 frames)"
                        toast_until = tick_t0 + 10.0
                elif cmd in ("SAVE_SUCCESS", "SAVE_FAIL"):
                    if recorder.awaiting_label:
                        t_name, t_color, t_shape = OBJECT_META_PRESETS[target_idx]
                        is_ok = cmd == "SAVE_SUCCESS"
                        fpath = recorder.save_episode(
                            success=is_ok,
                            target_name=t_name,
                            target_color=t_color,
                            target_shape=t_shape,
                        )
                        toast_msg = f"Saved {'SUCCESS' if is_ok else 'FAILED'}: {os.path.basename(fpath)}"
                        print(f"[Recorder] Saved {fpath} (success={is_ok})")
                        toast_until = tick_t0 + 3.5
                elif cmd == "DISCARD":
                    if recorder.awaiting_label or recorder.active:
                        recorder.discard_episode()
                        toast_msg = "Episode discarded"
                        toast_until = tick_t0 + 2.0

            if quit_requested:
                break

            # 1. Map webcam hand -> 6-DoF World target + 18-DoF Shadow Hand target
            ws_target = workspace_mapper.update(
                pkt.primary_hand,
                pkt.clutch_hand,
                tick_t0,
                image_size=pkt.image_size,
            )
            if prev_clutch_reason == "CALIBRATING" and ws_target.clutch_reason == "ACTIVE":
                if calib_save_pending:
                    saved = cfg.save_calibration()
                    calib_save_pending = False
                    toast_msg = f"Synchronized & saved {os.path.basename(saved)}"
                else:
                    toast_msg = "Synchronized! Robot & hand locked in"
                toast_until = tick_t0 + 3.0
                print(f"[Teleop] {toast_msg}")
            prev_clutch_reason = ws_target.clutch_reason

            hand_18d, hand_6d = hand_retargeter.retarget(
                pkt.primary_hand,
                tick_t0,
                engaged=ws_target.engaged,
                dt=step_dt,
            )

            # 2. Compute smooth singularity-safe 7-DoF arm joint commands via warm-started DLS IK
            with sim.data_lock:
                measured_arm_q = sim.get_current_joint_angles()
                measured_arm_qd = sim.data.qvel[arm_qvel_idx].copy()

            if ws_target.engaged:
                cmd_arm_q = ik_solver.step(ws_target.pos_world, ws_target.rot_world, measured_arm_q, step_dt)
                with sim.data_lock:
                    sim.apply_action(cmd_arm_q, hand_18d, infer_enabled=True)
                    for _ in range(cfg.substeps_per_tick):
                        sim.step()
            elif ws_target.clutch_reason == "MANUAL_PAUSE" or args.tune_pose:
                # In manual pause or --tune_pose mode, do not overwrite sim.data.ctrl.
                # MuJoCo Viewer's built-in 'Control' sliders modify sim.data.ctrl directly.
                with sim.data_lock:
                    for _ in range(cfg.substeps_per_tick):
                        sim.step()
                    cur_ctrl_arm = np.clip(sim.data.ctrl[sim.arm_actuator_ids].copy(), FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
                    if len(sim.hand_actuator_ids) == 18:
                        cur_ctrl_hand = np.clip(sim.data.ctrl[sim.hand_actuator_ids].copy(), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
                    else:
                        cur_ctrl_hand = hand_18d.copy()
                ik_solver.reset(cur_ctrl_arm)
                cmd_arm_q = cur_ctrl_arm.copy()
                hand_18d = cur_ctrl_hand.copy()
                hand_retargeter.reset(hold_zero=False, init_18d=cur_ctrl_hand)
                ee_pos, ee_rot = ik_solver.get_ee_pose(cur_ctrl_arm)
                workspace_mapper.reset_hold(ee_pos, ee_rot, clear_trim=False)
            else:
                with sim.data_lock:
                    sim.apply_action(cmd_arm_q, hand_18d, infer_enabled=True)
                    for _ in range(cfg.substeps_per_tick):
                        sim.step()

            tactile_obs = sim.get_structured_tactile()
            tactile_forces = tactile_obs.fingertip_forces_5d

            # 4. Synchronous 20 Hz HDF5 recording tick
            if recorder.active and (step_count % rec_every == 0):
                rec_head_rgb = sim.get_camera_image("head_camera", blocking=True)
                rec_wrist_rgb = sim.get_camera_image("wrist_camera", blocking=True)
                rec_head_d = sim.get_camera_depth("head_camera", blocking=True, max_range=2.0) if cfg.record_depth else None
                rec_wrist_d = sim.get_camera_depth("wrist_camera", blocking=True, max_range=1.0) if cfg.record_depth else None
                ee_pos_actual, _ = ik_solver.get_ee_pose(measured_arm_q)
                qpos_25d, _ = sim.get_full_25d_state()
                recorder.record_step(
                    head_rgb=rec_head_rgb,
                    wrist_rgb=rec_wrist_rgb,
                    arm_qpos=measured_arm_q,
                    arm_qvel=measured_arm_qd,
                    cmd_arm_qpos=cmd_arm_q,
                    hand_6d=hand_6d,
                    hand_18d=hand_18d,
                    tactile_forces=tactile_forces,
                    ee_pos_world=ee_pos_actual,
                    head_depth=rec_head_d,
                    wrist_depth=rec_wrist_d,
                    qpos_25d=qpos_25d,
                    tactile_obs=tactile_obs,
                )

            if step_count % 2 == 0:
                if viewer is not None:
                    viewer.sync()

                if not args.no_display:
                    head_disp = sim.get_camera_image("head_camera", blocking=False)
                    wrist_disp = sim.get_camera_image("wrist_camera", blocking=False)
                    active_toast = toast_msg if tick_t0 < toast_until else ""
                    hud_img = render_hud(
                        pkt=pkt,
                        cfg=cfg,
                        ws_target=ws_target,
                        ik_solver=ik_solver,
                        hand_6d=hand_6d,
                        tactile_forces=tactile_forces,
                        head_rgb=head_disp,
                        wrist_rgb=wrist_disp,
                        recorder=recorder,
                        target_meta=OBJECT_META_PRESETS[target_idx],
                        loop_fps=loop_fps,
                        status_toast=active_toast,
                    )
                    cv2.imshow(hud_win, hud_img)
                    k = cv2.waitKey(1) & 0xFF
                    if k != 255:
                        _glfw_key_callback(k)

            step_count += 1
            fps_counter += 1
            now_fps = time.monotonic()
            if now_fps - fps_t0 >= 0.5:
                loop_fps = fps_counter / (now_fps - fps_t0)
                fps_counter = 0
                fps_t0 = now_fps

            elapsed = time.monotonic() - tick_t0
            if frame_dt - elapsed > 0:
                time.sleep(frame_dt - elapsed)

        # Cleanly close OpenCV BEFORE tearing down GLFW viewer context (Wayland safety)
        if not args.no_display:
            cv2.destroyAllWindows()
            cv2.waitKey(1)

    except KeyboardInterrupt:
        print("\n[Teleop] Interrupted by user.")
    except Exception:
        traceback.print_exc()
    finally:
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            except Exception:
                pass
        viewer = None
        if viewer_ctx is not None:
            try:
                viewer_ctx.__exit__(None, None, None)
            except Exception:
                pass
            viewer_ctx = None
        tracker.stop()
        sim.close()
        del ik_solver
        del sim
        gc.collect()
        total_wall = max(time.monotonic() - t_loop_start, 1e-6)
        if recorder.num_frames > 0:
            print(f"[Recorder] Notice: {recorder.num_frames} unsaved buffered frames were discarded on exit.")
        print(f"[Teleop] Clean shutdown complete ({step_count} steps in {total_wall:.2f}s = {step_count/total_wall:.1f} Hz).")
        sys.stdout.flush()
        sys.stderr.flush()


if __name__ == "__main__":
    main()
