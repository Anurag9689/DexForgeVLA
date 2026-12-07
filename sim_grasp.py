#!/usr/bin/env python3
"""
sim_grasp.py

Robust keyframe-based demo for Franka+Shadow MuJoCo scene.
Preserves three preset keyframe groups and exposes helpers:

- get_preset_traj(infer_id, sim_timestep, group_size=6)
- get_keyframe_single(infer_id)

Run:
    python3 sim_grasp.py --soda_pos 0.2 0.25
Press [Space] to start/pause the demo.
"""

import mujoco
import mujoco.viewer
import numpy as np
import time
import os
import argparse
import math
import sys

# -------------------------
# Preset keyframe groups
# -------------------------
# Group A: soda @ (0.2, 0.25)
PRESET_1 = {
    'pos' : [0.2, 0.25],
    'K1': np.array([
        0.029, 0.617, 0.232, -1.69, 2.67, 3.28, -0.464,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ], dtype=np.float64),
    'K2': np.array([
        0.521, 1.73, 0.319, -0.715, 2.67, 3.3, -1.13,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ], dtype=np.float64),
    'K3': np.array([
        0.521, 1.73, 0.319, -0.715, 2.67, 3.3, -1.13,
        0.45, 1.17, 0.119, 0.0489, 0.0223, 0.0663, 0.609, 1.05, 0.0419,
        0.48, 1.15, -0.0175, 0.545, 0.99, 0.408, -0.335, 0.581, 0.817
    ], dtype=np.float64),
    'K4': np.array([
        1.04, 0.74, -0.029, -2.49, 1.88, 2.79, -0.666,
        0.45, 1.17, 0.119, 0.0489, 0.0223, 0.0663, 0.609, 1.05, 0.0419,
        0.48, 1.15, -0.0175, 0.545, 0.99, 0.408, -0.335, 0.581, 0.817
    ], dtype=np.float64),
    'K5': np.array([   # throw
        1.04, 0.74, -0.029, -2.49, 1.88, 2.79, -0.666,
        0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0
    ], dtype=np.float64)
}

# Group B: soda @ (0.18, -0.18)
PRESET_2 = {
    'pos' : [0.18, -0.18],
    'K1': PRESET_1['K1'].copy(),  # reuse same home
    'K2': np.array([
        -0.782, 1.04, 0.319, -2.35, 2.61, 1.77, -0.0579,
        -1.05, 1.22, 0.193, 0.426, 0.371, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ], dtype=np.float64),
    'K3': np.array([
        -0.782, 1.04, 0.319, -2.35, 2.61, 1.77, -0.0579,
        0.639, 1.22, 0.193, 0.496, 0.59, 0, 0.609, 1.4, 0,
        0.746, 1.37, 0, 0.884, 1.18, 0, 0, 0.774, 1.54
    ], dtype=np.float64),
    'K4': np.array([
        0.0579, 1.04, 0.319, -2.35, 2.43, 2.6, -0.0579,
        0.639, 1.22, 0.193, 0.496, 0.59, 0, 0.609, 1.4, 0,
        0.746, 1.37, 0, 0.884, 1.18, 0, 0, 0.774, 1.54
    ], dtype=np.float64),
    'K5': np.array([
        0.0579, 1.04, 0.319, -2.35, 2.43, 2.6, -0.0579,
        0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0
    ], dtype=np.float64)
}

# Group C: chips @ (0.3, 0)
PRESET_3 = {
    'pos' : [0.3, 0],
    'K1': PRESET_1['K1'].copy(),
    'K2': np.array([
        0.029, 1.38, 0.0579, -1.56, 2.67, 2.24, -1.22,
        -0.942, 0.36, 0.176, 0.482, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ], dtype=np.float64),
    'K3': np.array([
        0.029, 1.38, 0.0579, -1.56, 2.67, 2.24, -1.22,
        0.639, 1.22, 0.193, 0.496, 0.59, 0, 0.609, 1.4, 0,
        0.746, 1.37, 0, 0.884, 1.18, 0, 0, 0.774, 1.54
    ], dtype=np.float64),
    'K4': np.array([
        0.232, 1.16, 0.174, -2.35, 2.67, 2.24, -1.22,
        -0.188, 0.715, 0.109, 0.468, 0, 0, 0, 2.14, 0,
        0, 3.08, 0, 0, 3.05, 0, 0, 0, 3.14
    ], dtype=np.float64),
    'K5': np.array([
        0.232, 1.16, 0.174, -2.35, 2.67, 2.24, -1.22,
        0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0
    ], dtype=np.float64)
}

PRESET_KEYFRAMES = {
    1: PRESET_1,
    2: PRESET_2,
    3: PRESET_3
}

PRESET_KEYFRAME_OBJECT_MAP = {
    'soda_can' : [1, 2],
    'chips_packet' : [3]
}


# --- Utility functions ---

def get_trajectory(start_pose, end_pose, duration_sec, sim_timestep):
    """
    Linearly interpolate between start_pose and end_pose.
    Handles trimming/padding as needed.
    """
    if sim_timestep <= 0:
        sim_timestep = 0.001
    num_steps = int(max(1, round(duration_sec / sim_timestep)))
    start = np.asarray(start_pose, dtype=np.float64)
    end = np.asarray(end_pose, dtype=np.float64)
    L = max(start.size, end.size)
    s = np.zeros(L, dtype=np.float64)
    e = np.zeros(L, dtype=np.float64)
    s[:start.size] = start
    e[:end.size] = end
    traj = np.linspace(s, e, num_steps, axis=0)
    return traj


def euler_to_quat(roll, pitch, yaw):
    """
    Convert roll, pitch, yaw (radians) using XYZ fixed-axis order
    to quaternion [w, x, y, z].
    """
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return [qw, qx, qy, qz]


def get_preset_traj(infer_id, sim_timestep, group_size=6, traj_duration_sec:float=0.1):
    """
    Return (arm_grouped (T,7), hand_grouped (T,6)) for the preset.
    arm_grouped are grouped 7-DoF arm targets sampled every group_size steps.
    hand_grouped returns None when no reliable 6-d vector can be extracted.
    """
    if infer_id not in PRESET_KEYFRAMES:
        raise KeyError(f"No preset for infer_id={infer_id}")

    preset = PRESET_KEYFRAMES[infer_id]
    K1, K2, K3, K4, K5 = preset['K1'], preset['K2'], preset['K3'], preset['K4'], preset['K5']

    traj1 = get_trajectory(K1, K2, duration_sec=traj_duration_sec, sim_timestep=sim_timestep)
    traj2 = get_trajectory(K2, K3, duration_sec=traj_duration_sec, sim_timestep=sim_timestep)
    traj3 = get_trajectory(K3, K4, duration_sec=traj_duration_sec, sim_timestep=sim_timestep)
    traj4 = get_trajectory(K4, K5, duration_sec=traj_duration_sec, sim_timestep=sim_timestep)
    traj5 = get_trajectory(K5, K1, duration_sec=traj_duration_sec, sim_timestep=sim_timestep)

    long_traj = np.vstack([traj1, traj2, traj3, traj4, traj5])
    print("get_preset_traj - long_traj: ", long_traj.shape)
    # arm_seq = long_traj[:, :7].copy()
    arm_hand_seq = long_traj.copy()


    # group sequence every group_size steps (pick first frame in each group)
    # grouped = []
    # idx = 0
    # L = len(arm_hand_seq)
    # while idx < L:
    #     grouped.append(arm_hand_seq[min(idx, L - 1)])
    #     idx += group_size
    # arm_hand_grouped = np.stack(grouped, axis=0)

    # try to extract a 6-d hand vector from K3 if present (K3[7:13])
    # hand6 = None
    # try:
    #     if K3.size >= 13:
    #         hand_val = K3[7:13].copy()
    #         hand_grouped = np.tile(hand_val[None, :], (arm_grouped.shape[0], 1))
    #         hand6 = hand_grouped
    # except Exception:
    #     hand6 = None

    return arm_hand_seq


def get_keyframe_single(infer_id):
    """Return the four keyframe arrays K1,K2,K3,K4 for debug/inspection."""
    if infer_id not in PRESET_KEYFRAMES:
        return None
    p = PRESET_KEYFRAMES[infer_id]
    return p['K1'], p['K2'], p['K3'], p['K4']


# --- Utility to set body xyz + quaternion via qpos address ---
def set_body_xyz_quat(model, model_data, body_name, x, y, z, quat):
    try:
        jidx = model.body(body_name).jntadr[0]
    except Exception as e:
        raise KeyError(f"Body '{body_name}' not found in model: {e}")
    qpos_adr = model.jnt_qposadr[jidx]
    model_data.qpos[qpos_adr: qpos_adr + 3] = [x, y, z]
    model_data.qpos[qpos_adr + 3: qpos_adr + 7] = quat
    return qpos_adr



# --- Main demo ---


def main():
    parser = argparse.ArgumentParser(description="Sim Grasp Demonstration Script")
    parser.add_argument(
        '--key',
        type=int,
        default=None,
        choices=list(PRESET_KEYFRAMES.keys()),
        help='Preset keyframe to run'
    )
    parser.add_argument(
        '--soda_pos',
        nargs=2,
        type=float,
        default=[0.2, 0.25],
        help='X and Y position for the soda can (e.g., 0.2 0.25)'
    )
    parser.add_argument(
        '--chips_pos',
        nargs=2,
        type=float,
        default=[0.3, 0.0],
        help='X and Y position for the chips packet (e.g., 0.3 0)'
    )
    parser.add_argument(
        '--obj_euler',
        nargs=3,
        type=float,
        default=[0.0, 1.57, 0.0],
        help='Object orientation Euler angles (radians) as "roll pitch yaw"'
    )
    parser.add_argument(
        '--xml',
        type=str,
        default='franka_shadow_scene.xml',
        help='Path to MuJoCo scene XML'
    )
    args = parser.parse_args()

    xml_path = args.xml
    if not os.path.exists(xml_path):
        print(f"Error: Cannot find model file '{xml_path}'")
        sys.exit(1)
    
    if args.key:
        if args.key in PRESET_KEYFRAME_OBJECT_MAP['soda_can']:
            args.soda_pos = PRESET_KEYFRAMES[args.key]['pos']
        if args.key in PRESET_KEYFRAME_OBJECT_MAP['chips_packet']:
            args.chips_pos = PRESET_KEYFRAMES[args.key]['pos']

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)


    # print(model.opt.gravity)      # should be [0. 0. -9.81]
    # print(model.opt.timestep)     # should be 0.002 if you applied the change
    # # name of the body in your MJCF
    # body_name = "soda_can"

    # try:
    #     # mj_name2id(args) expects bytes for the name in some versions
    #     try:
    #         body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name.encode())
    #     except Exception:
    #         body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    # except Exception as e:
    #     raise RuntimeError("mj_name2id failed: " + str(e))

    # print("body_id:", body_id)
    # print('mass:', model.body_mass[body_id])
    # print('inertia:', model.body_inertia[body_id])

    # --- Prepare keyframes trimmed/padded to model.nu ---
    def pad_or_trim(arr, L):
        a = np.zeros(L, dtype=np.float64)
        a[:min(len(arr), L)] = arr[:min(len(arr), L)]
        return a

    model_nu = model.nu
    # pick one preset to pad/trim (we'll not assume models identical across presets)
    # But ensure we have K1..K4 in model.nu length
    for pid in (1, 2, 3):
        p = PRESET_KEYFRAMES[pid]
        PRESET_KEYFRAMES[pid]['K1'] = pad_or_trim(p['K1'], model_nu)
        PRESET_KEYFRAMES[pid]['K2'] = pad_or_trim(p['K2'], model_nu)
        PRESET_KEYFRAMES[pid]['K3'] = pad_or_trim(p['K3'], model_nu)
        PRESET_KEYFRAMES[pid]['K4'] = pad_or_trim(p['K4'], model_nu)
        PRESET_KEYFRAMES[pid]['K5'] = pad_or_trim(p['K5'], model_nu)

    # --- Ensure robot starts at the preset HOME (K1) pose ---
    # Choose which preset K1 to use as initial home. For the standalone demo we use preset 1.
    # If you want to pick preset via CLI, you can add an args.preset and use that instead.
    selected_preset_id = args.key if args.key else 1  # change to 2 or 3 if you want another preset as default

    home_pose = PRESET_KEYFRAMES[selected_preset_id]['K1']  # length == model.nu after padding
    # write into qpos (only if qpos has enough length)
    if data.qpos.shape[0] >= home_pose.shape[0]:
        data.qpos[:home_pose.shape[0]] = home_pose
    else:
        # fallback: write as many as possible
        data.qpos[:data.qpos.shape[0]] = home_pose[:data.qpos.shape[0]]

    # also set controller targets (data.ctrl) to the home pose so the viewer shows the pose immediately
    if model.nu >= home_pose.shape[0]:
        data.ctrl[:home_pose.shape[0]] = home_pose
    else:
        # ctrl length == model.nu, so set the first min parts
        data.ctrl[:] = 0.0
        data.ctrl[:min(model.nu, home_pose.shape[0])] = home_pose[:min(model.nu, home_pose.shape[0])]

    # sync the forward kinematics so the visualizer shows the robot in K1
    mujoco.mj_forward(model, data)

    # set object poses
    quat_soda = euler_to_quat(*args.obj_euler)
    quat_chips = [1.0, 0.0, 0.0, 0.0]

    try:
        soda_qpos_adr = set_body_xyz_quat(model, data, "soda_can", args.soda_pos[0], args.soda_pos[1], 0.05, quat_soda)
        chips_qpos_adr = set_body_xyz_quat(model, data, "chips_packet", args.chips_pos[0], args.chips_pos[1], 0.05, quat_chips)
        print(f"Placed soda_can qpos adr {soda_qpos_adr}, chips_packet qpos adr {chips_qpos_adr}")
        print("soda qpos slice:", data.qpos[soda_qpos_adr: soda_qpos_adr + 7])
        print("chips qpos slice:", data.qpos[chips_qpos_adr: chips_qpos_adr + 7])
    except KeyError as e:
        print("Object placement failed:", e)
        sys.exit(1)

    # sync forward so the sim picks up new positions
    mujoco.mj_forward(model, data)

    # --- Build the default trajectory from PRESET_1 (if you want to run one directly) ---
    SIM_TIMESTEP = max(1e-6, model.opt.timestep)

    # default demonstration uses preset 1
    traj1 = get_trajectory(PRESET_KEYFRAMES[selected_preset_id]['K1'], PRESET_KEYFRAMES[selected_preset_id]['K2'], 1.0, SIM_TIMESTEP)
    traj2 = get_trajectory(PRESET_KEYFRAMES[selected_preset_id]['K2'], PRESET_KEYFRAMES[selected_preset_id]['K3'], 1.0, SIM_TIMESTEP)
    traj3 = get_trajectory(PRESET_KEYFRAMES[selected_preset_id]['K3'], PRESET_KEYFRAMES[selected_preset_id]['K4'], 1.0, SIM_TIMESTEP)
    traj4 = get_trajectory(PRESET_KEYFRAMES[selected_preset_id]['K4'], PRESET_KEYFRAMES[selected_preset_id]['K5'], 1.0, SIM_TIMESTEP)
    traj5 = get_trajectory(PRESET_KEYFRAMES[selected_preset_id]['K5'], PRESET_KEYFRAMES[selected_preset_id]['K1'], 1.0, SIM_TIMESTEP)
    moves = [
        ("Home -> Over Target", traj1, 1.0),
        ("Grasp", traj2, 1.0),
        ("Lift", traj3, 1.0),
        ("Throw object", traj4, 1.0),
        ("Go Home", traj5, 2.0)
    ]

    paused = [True]

    def key_callback(keycode):
        if keycode == 32:  # spacebar toggles play/pause
            paused[0] = not paused[0]
            if paused[0]:
                print("\n--- PAUSED ---")
            else:
                print("\n--- RESUMED ---")

    print("\n--- SIM GRASP SCRIPT ---")
    print(f"  Soda Can Position:  {args.soda_pos}")
    print(f"  Chips Packet Position: {args.chips_pos}")
    print("\n  Press [Space] to START / PAUSE the animation.")
    print("  When PAUSED, you can use the 'Control' panel to move joints.")
    print("  Press Ctrl+C in this terminal to quit.\n")

    current_move_index = 0
    current_step_index = 0
    wait_start_time = 0.0
    wait_duration = 0.0

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            step_start = time.time()

            if not paused[0] and wait_duration == 0.0:
                move_name, trajectory, post_wait = moves[current_move_index]
                pose = trajectory[current_step_index]
                # write to ctrl safely: if pose length != model.nu, clip/pad
                if pose.size >= model.nu:
                    data.ctrl[:] = pose[:model.nu]
                else:
                    c = np.zeros(model.nu, dtype=np.float64)
                    c[:pose.size] = pose
                    data.ctrl[:] = c

                current_step_index += 1
                if current_step_index >= len(trajectory):
                    print(f"Finished: {move_name}")
                    current_move_index = (current_move_index + 1) % len(moves)
                    current_step_index = 0
                    wait_duration = post_wait
                    wait_start_time = time.time()


            elif wait_duration > 0.0:
                if time.time() - wait_start_time > wait_duration:
                    wait_duration = 0.0
                    print(f"Starting: {moves[current_move_index][0]}")

            mujoco.mj_step(model, data)
            viewer.sync()

            time_until_next_step = SIM_TIMESTEP - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()
