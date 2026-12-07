"""
Unit & Integration Tests for DexGraspVLA Vision-Based Teleoperation (`teleop/`).
"""

import math
import os
import sys
import tempfile
import unittest

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import h5py
import json
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from mujoco_interface import MuJoCoInterface
from teleop import (
    FRANKA_ACT_LOWER,
    FRANKA_ACT_UPPER,
    SHADOW_ACT_LOWER,
    SHADOW_ACT_UPPER,
    JointActuationConditioner,
    OneEuroFilter,
    PalmPnPEstimator,
    RotationOneEuroFilter,
    RotationRunningAverageFilter,
    RunningAverageFilter,
    ShadowHandRetargeter,
    SpikeGuard3D,
    TeleopConfig,
    TeleopDatasetRecorder,
    TeleopIKSolver,
    TrackedHandPose,
    WorkspaceMapper,
    extract_palm_frame,
    load_initial_actuators,
    parse_actuator_array_text,
    save_initial_actuators,
)
from teleop.hand_tracker import make_synthetic_hand_landmarks
from teleop.retargeting import (
    FRANKA_HOME,
    R_PALM_TOPDOWN_BASE,
    R_WC_FRONT,
    R_WC_OVERHEAD,
    SHADOW_CTRL_LOWER,
    SHADOW_CTRL_UPPER,
    apply_hand_18d_to_qpos,
)
from teleop_control import (
    _get_arm_qvel_indices,
    _get_hand_qpos_qvel_indices,
    compute_ready_arm_qpos,
    reset_teleop_scene,
    resolve_initial_actuators,
)

HUMAN_RIGHT_ARM = np.array([-0.7035, 1.6428, 0.9482, -2.1078, 2.7773, 1.3065, -2.3816], dtype=np.float64)


def _make_pose_packet(
    offset_cam_m=np.zeros(3),
    curl_ratio=0.0,
    thumb_oppose=0.0,
    yaw_rad=0.0,
    pitch_rad=0.0,
    roll_rad=0.0,
    t_s=1.0,
    handedness="Right",
    pnp=None,
    palm_center_px=(320, 240),
) -> TrackedHandPose:
    if pnp is None:
        pnp = PalmPnPEstimator(fov_deg=62.0)
    px, world_m = make_synthetic_hand_landmarks(
        offset_cam_m=np.asarray(offset_cam_m, dtype=np.float64),
        curl_ratio=curl_ratio,
        thumb_oppose=thumb_oppose,
        yaw_rad=yaw_rad,
        pitch_rad=pitch_rad,
        roll_rad=roll_rad,
        width=640,
        height=480,
        fov_deg=62.0,
    )
    pos_cam, reproj = pnp.estimate_position(px, world_m, 640, 480)
    rot_cam = extract_palm_frame(world_m, handedness=handedness)
    pinch_dist = float(np.linalg.norm(world_m[4] - world_m[8]))
    return TrackedHandPose(
        handedness=handedness,
        timestamp_s=t_s,
        landmarks_px=px,
        world_landmarks_m=world_m,
        palm_pos_cam_m=pos_cam,
        palm_rot_cam=rot_cam,
        palm_center_px=palm_center_px,
        pinch_distance_m=pinch_dist,
        avg_curl_norm=curl_ratio,
        pnp_reproj_err_px=reproj,
    )


class TestTeleopSystem(unittest.TestCase):
    """Covers signal filtering, SO(3)/PnP geometry, clutching, 18-DoF retargeting, MuJoCo IK, and HDF5 export."""

    def test_one_euro_and_rotation_filters(self):
        rng = np.random.default_rng(42)
        f = OneEuroFilter(min_cutoff=np.array([1.0, 1.0, 0.6]), beta=np.array([0.04, 0.04, 0.02]))
        noisy_signal = rng.normal(0.0, 0.015, size=(120, 3))
        outputs = np.array([f.filter(noisy_signal[i], i / 30.0) for i in range(120)])
        # Skip initial warm-up frames and check significant jitter attenuation
        self.assertLess(np.std(outputs[15:, 0]), 0.30 * np.std(noisy_signal[15:, 0]))
        self.assertLess(np.std(outputs[15:, 2]), 0.25 * np.std(noisy_signal[15:, 2]))

        # SO(3) filter remains orthonormal with det = +1 and smoothly tracks 60 deg yaw
        rf = RotationOneEuroFilter(min_cutoff=1.2, beta=0.03)
        r_target = Rotation.from_euler("z", math.radians(60.0)).as_matrix()
        r_out = np.eye(3)
        for i in range(60):
            r_in = np.eye(3) if i < 10 else r_target
            r_out = rf.filter(r_in, i / 60.0)
            self.assertAlmostEqual(float(np.linalg.det(r_out)), 1.0, places=5)
        geodesic_err = float(np.linalg.norm(Rotation.from_matrix(r_out @ r_target.T).as_rotvec()))
        self.assertLess(geodesic_err, 0.12)

    def test_camera_transforms_and_pnp_tilt_invariance(self):
        # Verify SO(3) camera-to-world matrices have det=+1 and orthogonality
        for name, mat in [("overhead", R_WC_OVERHEAD), ("front", R_WC_FRONT), ("topdown", R_PALM_TOPDOWN_BASE)]:
            with self.subTest(matrix=name):
                self.assertAlmostEqual(float(np.linalg.det(mat)), 1.0, places=6)
                np.testing.assert_allclose(mat.T @ mat, np.eye(3), atol=1e-6)

        # Verify rigid palm PnP recovers true Z depth under +-35 deg wrist pitch
        pnp = PalmPnPEstimator(fov_deg=62.0)
        z_estimates = []
        for pitch_deg in (-35.0, -15.0, 0.0, 15.0, 35.0):
            pose = _make_pose_packet(
                offset_cam_m=np.array([0.04, -0.03, 0.05]),  # true z = 0.55 m
                pitch_rad=math.radians(pitch_deg),
                pnp=pnp,
            )
            z_estimates.append(float(pose.palm_pos_cam_m[2]))
            self.assertAlmostEqual(float(np.linalg.det(pose.palm_rot_cam)), 1.0, places=5)
            self.assertLess(pose.pnp_reproj_err_px, 1.0)

        for z_est in z_estimates:
            self.assertAlmostEqual(z_est, 0.55, delta=0.008)

    def test_clutch_continuity_and_safety_bounds(self):
        cfg = TeleopConfig(camera_preset="overhead", orientation_mode="topdown_yaw", calib_delay_s=0.0)
        init_pos = np.array([0.25, 0.0, 0.25])
        mapper = WorkspaceMapper(cfg, init_pos, R_PALM_TOPDOWN_BASE)
        pnp = PalmPnPEstimator()

        # 1. Engage tracking at t=1.0
        pose1 = _make_pose_packet(offset_cam_m=[0.0, 0.0, 0.0], t_s=1.0, pnp=pnp)
        out1 = mapper.update(pose1, None, now_s=1.0)
        self.assertTrue(out1.engaged)

        # Move hand toward object (+0.05m right cam -> -Y world, -0.05m top cam -> +X world)
        pose2 = _make_pose_packet(offset_cam_m=[0.05, -0.05, 0.0], t_s=1.05, pnp=pnp)
        out2 = mapper.update(pose2, None, now_s=1.05)
        self.assertGreater(out2.pos_world[0], out1.pos_world[0])
        self.assertLess(out2.pos_world[1], out1.pos_world[1])

        # 2. Activate left-hand clutch -> must freeze current pose while right hand teleports across cam
        left_fist = _make_pose_packet(curl_ratio=0.9, handedness="Left", t_s=1.10, pnp=pnp)
        pose_jump = _make_pose_packet(offset_cam_m=[-0.15, 0.12, 0.08], t_s=1.10, pnp=pnp)
        out_clutched = mapper.update(pose_jump, left_fist, now_s=1.10)
        self.assertFalse(out_clutched.engaged)
        self.assertEqual(out_clutched.clutch_reason, "LEFT_CLUTCH")
        np.testing.assert_allclose(out_clutched.pos_world, out2.pos_world, atol=1e-6)

        # 3. Release clutch at the new hand location -> ZERO jump on re-engage!
        out_resume = mapper.update(pose_jump, None, now_s=1.15)
        self.assertTrue(out_resume.engaged)
        np.testing.assert_allclose(out_resume.pos_world, out2.pos_world, atol=1e-4)

        # 4. Plunge far downward -> table collision Z clamp holds >= 0.025m
        pose_plunge = _make_pose_packet(offset_cam_m=[-0.15, 0.12, 0.45], t_s=1.20, pnp=pnp)
        out_low = mapper.update(pose_plunge, None, now_s=1.20)
        self.assertGreaterEqual(float(out_low.pos_world[2]), cfg.workspace_min[2] - 1e-9)

    def test_shadow_hand_retargeting_limits_and_synergy(self):
        cfg = TeleopConfig()
        retargeter = ShadowHandRetargeter(cfg)
        pnp = PalmPnPEstimator()

        # Flat open hand
        open_pose = _make_pose_packet(curl_ratio=0.0, thumb_oppose=0.0, t_s=1.0, pnp=pnp)
        h18_open, h6_open = retargeter.retarget(open_pose, now_s=1.0)
        self.assertEqual(h18_open.shape, (18,))
        self.assertEqual(h6_open.shape, (6,))
        self.assertTrue(np.all(h18_open >= SHADOW_CTRL_LOWER - 1e-6))
        self.assertTrue(np.all(h18_open <= SHADOW_CTRL_UPPER + 1e-6))

        # Power wrap closure
        retargeter.reset()
        wrap_pose = _make_pose_packet(curl_ratio=1.0, thumb_oppose=1.0, t_s=2.0, pnp=pnp)
        h18_wrap, h6_wrap = retargeter.retarget(wrap_pose, now_s=2.0)
        self.assertTrue(np.all(h18_wrap >= SHADOW_CTRL_LOWER - 1e-6))
        self.assertTrue(np.all(h18_wrap <= SHADOW_CTRL_UPPER + 1e-6))

        # Thumb opposition & finger flexion must increase strongly from open -> closed wrap
        self.assertGreater(h18_wrap[0], h18_open[0] + 0.5)   # THJ5 opposition
        self.assertGreater(h18_wrap[6], h18_open[6] + 0.7)   # FFJ3 MCP flexion
        self.assertGreater(h18_wrap[7], h18_open[7] + 1.2)   # FFJ0 PIP+DIP curl
        self.assertGreater(h6_wrap[5], h6_open[5] + 1.0)     # 6D curl synergy

    def test_mujoco_ik_and_hdf5_recorder_pipeline(self):
        xml_path = os.path.join(ROOT_DIR, "franka_shadow_scene.xml")
        sim = MuJoCoInterface(xml_path=xml_path)
        try:
            cfg = TeleopConfig(record_depth=True)
            ready_q = compute_ready_arm_qpos(sim.model, cfg, start_home=False)
            ik = TeleopIKSolver(sim.model, cfg, ready_q)
            retargeter = ShadowHandRetargeter(cfg)
            init_pos, init_rot = ik.get_ee_pose(ready_q)
            mapper = WorkspaceMapper(cfg, init_pos, init_rot)
            pnp = PalmPnPEstimator()

            # Converge to a shifted tabletop grasp pose using 60 Hz incremental IK steps
            goal_pos = np.array([0.22, 0.16, 0.14], dtype=np.float64)
            goal_rot = Rotation.from_euler("z", math.radians(25.0)).as_matrix() @ R_PALM_TOPDOWN_BASE

            with sim.data_lock:
                sim.data.qpos[sim.arm_joint_ids] = ready_q
                mujoco.mj_forward(sim.model, sim.data)

            dt = 1.0 / 60.0
            for step in range(45):
                with sim.data_lock:
                    q_meas = sim.get_current_joint_angles()
                q_cmd = ik.step(goal_pos, goal_rot, q_meas, dt)
                self.assertTrue(np.all(q_cmd >= ik.arm_lower - 1e-6))
                self.assertTrue(np.all(q_cmd <= ik.arm_upper + 1e-6))
                pose = _make_pose_packet(
                    offset_cam_m=[0.0, 0.0, 0.0],
                    curl_ratio=step / 45.0,
                    thumb_oppose=step / 45.0,
                    t_s=1.0 + step * dt,
                    pnp=pnp,
                )
                h18, _ = retargeter.retarget(pose, 1.0 + step * dt)
                with sim.data_lock:
                    sim.apply_action(q_cmd, h18, infer_enabled=True)
                    for _ in range(cfg.substeps_per_tick):
                        sim.step()

            ee_pos_final, _ = ik.get_ee_pose(ik.q_cmd)
            self.assertLess(float(np.linalg.norm(ee_pos_final - goal_pos)), 0.008)

            # Verify HDF5 Recorder compatibility with training/convert_dataset_to_zarr.py schema
            with tempfile.TemporaryDirectory() as tmpdir:
                rec = TeleopDatasetRecorder(output_dir=tmpdir, chunk_horizon=16, record_depth=True)
                ep_id = rec.start_episode()
                self.assertEqual(ep_id, 1)

                for i in range(25):
                    head_img = sim.get_camera_image("head_camera", blocking=True)
                    wrist_img = sim.get_camera_image("wrist_camera", blocking=True)
                    head_d = sim.get_camera_depth("head_camera", blocking=True)
                    wrist_d = sim.get_camera_depth("wrist_camera", blocking=True)
                    tactile = sim.get_tactile_forces()
                    with sim.data_lock:
                        aq = sim.get_current_joint_angles()
                        aqd = np.zeros(7, dtype=np.float32)
                    rec.record_step(
                        head_rgb=head_img,
                        wrist_rgb=wrist_img,
                        arm_qpos=aq,
                        arm_qvel=aqd,
                        cmd_arm_qpos=ik.q_cmd,
                        hand_6d=np.full(6, 0.04 * i, dtype=np.float32),
                        hand_18d=np.zeros(18, dtype=np.float32),
                        tactile_forces=tactile,
                        ee_pos_world=ee_pos_final,
                        head_depth=head_d,
                        wrist_depth=wrist_d,
                    )

                nf = rec.stop_for_labeling()
                self.assertEqual(nf, 25)
                h5_path = rec.save_episode(
                    success=True,
                    target_name="soda_can",
                    target_color="blue",
                    target_shape="cylinder_can",
                )
                self.assertTrue(os.path.exists(h5_path))

                with h5py.File(h5_path, "r") as f:
                    self.assertTrue(bool(f.attrs["success"]))
                    self.assertEqual(str(f.attrs["target_color"]), "blue")
                    self.assertEqual(f["observations/head_rgb"].shape, (25, 720, 1280, 3))
                    self.assertEqual(f["observations/wrist_rgb"].shape, (25, 480, 640, 3))
                    self.assertEqual(f["observations/arm_qpos"].shape, (25, 7))
                    self.assertEqual(f["observations/hand_action"].shape, (25, 6))
                    self.assertEqual(f["observations/tactile_forces"].shape, (25, 5))
                    self.assertEqual(f["actions/future_hand_targets"].shape, (25, 16, 6))
                    self.assertEqual(f["actions/future_arm_deltas"].shape, (25, 16, 7))
                    self.assertEqual(f["language/canonical_embeddings"].shape, (25, 32))
                    # Forward lookahead hand target at t=0 horizon=0 matches t=1 hand_action
                    np.testing.assert_allclose(
                        f["actions/future_hand_targets"][0, 0],
                        f["observations/hand_action"][1],
                        atol=1e-5,
                    )
        finally:
            sim.close()

    def test_calibration_countdown_timer_and_averaging(self):
        cfg = TeleopConfig(
            camera_preset="overhead",
            orientation_mode="topdown_yaw",
            calib_delay_s=3.0,
            calib_avg_window_s=0.6,
            reentry_calib_threshold_s=1.5,
            deadband_mm=0.0,
        )
        init_pos = np.array([0.25, 0.0, 0.25], dtype=np.float64)
        mapper = WorkspaceMapper(cfg, init_pos, R_PALM_TOPDOWN_BASE)
        pnp = PalmPnPEstimator()

        # 1. Before any right hand enters, state must stay WAIT_HAND and robot frozen
        w0 = mapper.update(None, None, now_s=0.5)
        self.assertFalse(w0.engaged)
        self.assertEqual(w0.clutch_reason, "WAIT_HAND")
        np.testing.assert_allclose(w0.pos_world, init_pos, atol=1e-7)

        # 2. Hand enters far off-center & moves during 0..1.5s setup, then settles around [0.08, -0.06, 0.03]
        rng = np.random.default_rng(7)
        for k in range(0, 30):
            t_k = 1.0 + k * 0.1  # 1.0s .. 3.9s (elapsed = 0.0s .. 2.9s < 3.0s)
            if t_k < 2.5:
                off = np.array([-0.10 + 0.08 * (k / 15.0), 0.08, -0.04])
            else:
                off = np.array([0.08, -0.06, 0.03]) + rng.normal(0.0, 0.002, size=3)
            pose_k = _make_pose_packet(offset_cam_m=off, t_s=t_k, pnp=pnp)
            wk = mapper.update(pose_k, None, now_s=t_k)
            self.assertFalse(wk.engaged)
            self.assertEqual(wk.clutch_reason, "CALIBRATING")
            self.assertGreater(wk.calib_remaining_s, 0.0)
            np.testing.assert_allclose(wk.pos_world, init_pos, atol=1e-7)

        # 3. At t=4.05s (elapsed = 3.05s >= 3.0s), timer completes and locks ZERO-JUMP at init_pos!
        pose_sync = _make_pose_packet(offset_cam_m=[0.08, -0.06, 0.03], t_s=4.05, pnp=pnp)
        w_sync = mapper.update(pose_sync, None, now_s=4.05)
        self.assertTrue(w_sync.engaged)
        self.assertEqual(w_sync.clutch_reason, "ACTIVE")
        self.assertAlmostEqual(w_sync.calib_remaining_s, 0.0, places=6)
        np.testing.assert_allclose(w_sync.pos_world, init_pos, atol=1e-4)

        # 4. Intentional displacement after lock moves robot cleanly relative to settled anchor
        pose_move = _make_pose_packet(offset_cam_m=[0.13, -0.11, 0.03], t_s=4.15, pnp=pnp)
        w_move = mapper.update(pose_move, None, now_s=4.15)
        self.assertGreater(w_move.pos_world[0], init_pos[0])
        self.assertLess(w_move.pos_world[1], init_pos[1])

        # 5. Prolonged hand absence (> reentry_calib_threshold_s) re-arms WAIT_HAND countdown
        w_lost1 = mapper.update(None, None, now_s=4.30)
        self.assertEqual(w_lost1.clutch_reason, "HAND_LOST")
        w_lost2 = mapper.update(None, None, now_s=6.00)
        self.assertEqual(w_lost2.clutch_reason, "WAIT_HAND")

    def test_spike_guard_running_average_and_actuation_factor(self):
        # 1. SpikeGuard3D: micro-tremor suppression & sudden teleport clamp
        sg = SpikeGuard3D(max_speed_mps=0.45, deadband_m=0.003, outlier_jump_m=0.14)
        base = np.array([0.0, 0.0, 0.50])
        sg.seed(base, t=1.0)
        # 1.5 mm tremor < 3.0 mm deadband -> frozen identically at base
        out_jitter = sg.filter(base + np.array([0.001, -0.001, 0.0005]), t=1.02)
        np.testing.assert_allclose(out_jitter, base, atol=1e-9)

        # Huge 30 cm single-frame glitch spike at dt=0.02s must be damped strictly (< 0.005 m)
        out_spike = sg.filter(base + np.array([0.30, 0.0, 0.0]), t=1.04)
        self.assertLess(float(np.linalg.norm(out_spike - base)), 0.005)

        # 2. RunningAverageFilter & RotationRunningAverageFilter
        raf = RunningAverageFilter(window_size=4)
        for v in ([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]):
            avg = raf.filter(np.array(v))
        np.testing.assert_allclose(avg, [2.0, 0.0, 0.0], atol=1e-7)

        r_raf = RotationRunningAverageFilter(window_size=5)
        r_a = Rotation.from_euler("z", math.radians(20.0)).as_matrix()
        r_b = Rotation.from_euler("z", math.radians(-20.0)).as_matrix()
        r_raf.filter(r_a)
        r_mean = r_raf.filter(r_b)
        self.assertAlmostEqual(float(np.linalg.det(r_mean)), 1.0, places=6)
        np.testing.assert_allclose(r_mean, np.eye(3), atol=1e-5)

        # 3. JointActuationConditioner: lower actuation_factor attenuates noise cleanly & enforces velocity limit
        rng = np.random.default_rng(99)
        noisy_q = rng.normal(0.0, 0.05, size=(120, 7))
        c_smooth = JointActuationConditioner(actuation_factor=0.15, window_size=5, max_joint_vel=10.0, init_value=np.zeros(7))
        c_snappy = JointActuationConditioner(actuation_factor=0.80, window_size=1, max_joint_vel=10.0, init_value=np.zeros(7))
        dt = 1.0 / 60.0
        out_smooth = np.array([c_smooth.apply(noisy_q[i], dt) for i in range(120)])
        out_snappy = np.array([c_snappy.apply(noisy_q[i], dt) for i in range(120)])
        self.assertLess(float(np.std(out_smooth[15:])), 0.50 * float(np.std(out_snappy[15:])))

        # Velocity step clamp verification on large jump
        c_step = JointActuationConditioner(actuation_factor=1.0, window_size=1, max_joint_vel=1.2, init_value=np.zeros(7))
        q_next = c_step.apply(np.full(7, 2.0), dt=0.02)
        np.testing.assert_allclose(q_next, np.full(7, 1.2 * 0.02), atol=1e-7)

    def test_left_hand_border_guard_for_phone_holder(self):
        cfg = TeleopConfig(calib_delay_s=0.0, enable_left_hand_clutch=True)
        init_pos = np.array([0.25, 0.0, 0.25])
        mapper = WorkspaceMapper(cfg, init_pos, R_PALM_TOPDOWN_BASE)
        pnp = PalmPnPEstimator()
        right_pose = _make_pose_packet(offset_cam_m=[0.0, 0.0, 0.0], t_s=1.0, pnp=pnp)

        # Left fist gripping phone at frame edge (x=15 px out of 640) must NOT freeze right-hand tracking
        left_edge = _make_pose_packet(curl_ratio=0.95, handedness="Left", t_s=1.0, pnp=pnp, palm_center_px=(15, 240))
        out_edge = mapper.update(right_pose, left_edge, now_s=1.0, image_size=(640, 480))
        self.assertTrue(out_edge.engaged)
        self.assertEqual(out_edge.clutch_reason, "ACTIVE")

        # Intentional left fist inside inner frame DOES engage LEFT_CLUTCH
        left_inner = _make_pose_packet(curl_ratio=0.95, handedness="Left", t_s=1.02, pnp=pnp, palm_center_px=(320, 240))
        out_inner = mapper.update(right_pose, left_inner, now_s=1.02, image_size=(640, 480))
        self.assertFalse(out_inner.engaged)
        self.assertEqual(out_inner.clutch_reason, "LEFT_CLUTCH")

    def test_initial_actuator_file_io_and_bounds(self):
        sample_arm = np.array([-0.7035, 1.6428, 0.9482, -2.1078, 2.7773, 1.3065, -2.3816], dtype=np.float64)
        sample_hand = np.zeros(18, dtype=np.float64)
        sample_hand[0] = 0.25
        sample_hand[7] = 1.10

        # 1. Text parser (7D + comments, 25D flat, invalid length)
        parsed7_a, parsed7_h = parse_actuator_array_text("[-0.70, 1.64, 0.95, -2.11, 2.78, 1.31, -2.38] # right arm")
        np.testing.assert_allclose(parsed7_a, [-0.70, 1.64, 0.95, -2.11, 2.78, 1.31, -2.38], atol=1e-6)
        np.testing.assert_allclose(parsed7_h, np.zeros(18), atol=1e-6)

        arr25_str = " ".join(str(v) for v in np.concatenate([sample_arm, sample_hand]))
        parsed25_a, parsed25_h = parse_actuator_array_text(arr25_str)
        np.testing.assert_allclose(parsed25_a, sample_arm, atol=1e-6)
        np.testing.assert_allclose(parsed25_h, sample_hand, atol=1e-6)

        with self.assertRaises(ValueError):
            parse_actuator_array_text("1.0, 2.0, 3.0")

        with tempfile.TemporaryDirectory() as tmpdir:
            # 2. YAML round-trip + enabled=false behavior
            yaml_path = os.path.join(tmpdir, "pose.yaml")
            save_initial_actuators(yaml_path, sample_arm, sample_hand, preserve_arm_posture=False, enabled=True)
            a_y, h_y, p_y = load_initial_actuators(yaml_path)
            np.testing.assert_allclose(a_y, sample_arm, atol=1e-4)
            np.testing.assert_allclose(h_y, sample_hand, atol=1e-4)
            self.assertFalse(p_y)

            disabled_path = os.path.join(tmpdir, "disabled.yaml")
            save_initial_actuators(disabled_path, sample_arm, sample_hand, preserve_arm_posture=True, enabled=False)
            self.assertIsNone(load_initial_actuators(disabled_path, ignore_enabled_flag=False))
            self.assertIsNotNone(load_initial_actuators(disabled_path, ignore_enabled_flag=True))

            # 3. JSON round-trip + XML clamping verification
            json_path = os.path.join(tmpdir, "pose.json")
            out_of_bounds_arm = np.array([5.0, -4.0, 0.0, +0.5, 0.0, -1.0, 4.0], dtype=np.float64)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({"arm_actuators": out_of_bounds_arm.tolist(), "hand_actuators": sample_hand.tolist()}, f)
            a_j, h_j, _ = load_initial_actuators(json_path)
            np.testing.assert_allclose(a_j, np.clip(out_of_bounds_arm, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER), atol=1e-6)
            np.testing.assert_allclose(h_j, sample_hand, atol=1e-6)

            # 4. .npy and .txt arrays (7D & 25D)
            npy_path = os.path.join(tmpdir, "pose.npy")
            np.save(npy_path, np.concatenate([sample_arm, sample_hand]))
            a_n, h_n, _ = load_initial_actuators(npy_path)
            np.testing.assert_allclose(a_n, sample_arm, atol=1e-6)
            np.testing.assert_allclose(h_n, sample_hand, atol=1e-6)

            txt_path = os.path.join(tmpdir, "pose.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(", ".join(f"{v:.5f}" for v in sample_arm))
            a_t, h_t, _ = load_initial_actuators(txt_path)
            np.testing.assert_allclose(a_t, sample_arm, atol=1e-5)
            np.testing.assert_allclose(h_t, np.zeros(18), atol=1e-6)

    def test_custom_init_arm_nullspace_and_tilted_wrist_no_snap(self):
        xml_path = os.path.join(ROOT_DIR, "franka_shadow_scene.xml")
        human_arm = HUMAN_RIGHT_ARM.copy()
        custom_hand = np.zeros(18, dtype=np.float64)
        custom_hand[0] = 0.20
        custom_hand[6] = 0.45
        custom_hand[7] = 0.75

        with tempfile.TemporaryDirectory() as tmpdir:
            pose_yaml = os.path.join(tmpdir, "custom_init.yaml")
            save_initial_actuators(pose_yaml, human_arm, custom_hand, preserve_arm_posture=True, enabled=True)

            sim = MuJoCoInterface(xml_path=xml_path)
            try:
                cfg = TeleopConfig(init_pose_path=pose_yaml, preserve_init_arm_posture=True, calib_delay_s=0.0)
                ready_arm_q, ready_hand_18d, ns_ref, desc = resolve_initial_actuators(sim.model, cfg)
                self.assertIn("custom_init.yaml", desc)
                np.testing.assert_allclose(ready_arm_q, human_arm, atol=1e-4)
                np.testing.assert_allclose(ready_hand_18d, custom_hand, atol=1e-4)
                np.testing.assert_allclose(ns_ref, ready_arm_q, atol=1e-6)

                ik = TeleopIKSolver(sim.model, cfg, ready_arm_q, nullspace_ref=ns_ref)
                hand_ret = ShadowHandRetargeter(cfg)
                init_pos, init_rot = ik.get_ee_pose(ready_arm_q)
                mapper = WorkspaceMapper(cfg, init_pos, init_rot)

                hand_qpos_idx, hand_qvel_idx = _get_hand_qpos_qvel_indices(sim.model)
                arm_qvel_idx = _get_arm_qvel_indices(sim.model)
                reset_teleop_scene(
                    sim=sim,
                    hand_qpos_idx=hand_qpos_idx,
                    hand_qvel_idx=hand_qvel_idx,
                    arm_qvel_idx=arm_qvel_idx,
                    ready_arm_q=ready_arm_q,
                    ik_solver=ik,
                    hand_retargeter=hand_ret,
                    workspace_mapper=mapper,
                    ready_hand_18d=ready_hand_18d,
                    nullspace_ref=ns_ref,
                )

                # Arm actuators & qpos hold custom human_right posture; tendon qpos splits 50/50
                with sim.data_lock:
                    np.testing.assert_allclose(sim.data.ctrl[sim.arm_actuator_ids], ready_arm_q, atol=1e-4)
                    np.testing.assert_allclose(sim.get_current_joint_angles(), ready_arm_q, atol=0.03)
                    ffj1_adr = int(sim.model.joint("rh_FFJ1").qposadr[0])
                    ffj2_adr = int(sim.model.joint("rh_FFJ2").qposadr[0])
                    self.assertAlmostEqual(
                        float(sim.data.qpos[ffj1_adr] + sim.data.qpos[ffj2_adr]),
                        float(ready_hand_18d[7]),
                        delta=0.12,
                    )

                # Even with a tilted initial wrist in topdown_yaw mode, engaging teleop must have ZERO snap
                pnp = PalmPnPEstimator()
                pose0 = _make_pose_packet(offset_cam_m=[0.02, -0.02, 0.01], t_s=1.0, pnp=pnp)
                ws0 = mapper.update(pose0, None, now_s=1.0)
                self.assertTrue(ws0.engaged)
                np.testing.assert_allclose(ws0.pos_world, init_pos, atol=1e-4)
                np.testing.assert_allclose(ws0.rot_world, init_rot, atol=1e-4)

                # Nullspace ref stays aligned to custom human_arm
                np.testing.assert_allclose(ik.nullspace_ref, ready_arm_q, atol=1e-6)
                with sim.data_lock:
                    q_meas = sim.get_current_joint_angles()
                q_next = ik.step(ws0.pos_world, ws0.rot_world, q_meas, 1.0 / 60.0)
                self.assertLess(float(np.linalg.norm(q_next - ready_arm_q)), 0.04)
            finally:
                sim.close()

    def test_tune_pose_slider_save_from_ctrl(self):
        xml_path = os.path.join(ROOT_DIR, "franka_shadow_scene.xml")
        sim = MuJoCoInterface(xml_path=xml_path)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                yaml_path = os.path.join(tmpdir, "tuned_pose.yaml")
                # Simulate user dragging MuJoCo Viewer's native Control sliders in pause/tune mode
                tuned_arm = np.array([-0.65, 1.50, 0.80, -2.00, 2.70, 1.40, -2.10], dtype=np.float64)
                tuned_hand = np.zeros(18, dtype=np.float64)
                tuned_hand[0] = 0.30
                tuned_hand[6] = 0.50

                with sim.data_lock:
                    sim.data.ctrl[sim.arm_actuator_ids] = tuned_arm
                    sim.data.ctrl[sim.hand_actuator_ids] = tuned_hand
                    for _ in range(10):
                        sim.step()

                # Pressing [P] reads directly from sim.data.ctrl
                with sim.data_lock:
                    cur_arm = np.clip(sim.data.ctrl[sim.arm_actuator_ids].copy(), FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
                    cur_hand = np.clip(sim.data.ctrl[sim.hand_actuator_ids].copy(), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

                saved_path = save_initial_actuators(yaml_path, cur_arm, cur_hand, preserve_arm_posture=True)
                self.assertTrue(os.path.exists(saved_path))
                a_loaded, h_loaded, p_loaded = load_initial_actuators(saved_path)
                np.testing.assert_allclose(a_loaded, tuned_arm, atol=1e-4)
                np.testing.assert_allclose(h_loaded, tuned_hand, atol=1e-4)
                self.assertTrue(p_loaded)
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
