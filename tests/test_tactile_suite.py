"""
Unit & Integration Tests for Phase 1: Whole-Arm & Dexterous Hand Tactile Suite,
Self-Collision Taxonomy, TactileSafetyShield, and Autonomous Self-Exploration Collector.
"""

import os
import sys
import tempfile
import unittest

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import h5py
import mujoco
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from mujoco_interface import MuJoCoInterface
from tactile import (
    NUM_TACTILE_ZONES,
    TactileObservation,
    TactileSafetyShield,
    TactileSensorSuite,
)
from tactile.self_awareness_collector import (
    collect_self_awareness_episode,
    save_self_awareness_episode,
)
from teleop import TeleopConfig, TeleopIKSolver
from teleop.retargeting import R_PALM_TOPDOWN_BASE


HOVER_ARM = np.array([-0.5461, 1.4170, 0.7140, -2.1414, 2.7773, 1.4855, -2.0821], dtype=np.float64)


class TestTactileSuite(unittest.TestCase):
    def setUp(self):
        self.xml_path = os.path.join(ROOT_DIR, "franka_shadow_scene.xml")

    def test_xml_28_zones_ft_torques_and_free_air_gravity_separation(self):
        sim = MuJoCoInterface(xml_path=self.xml_path)
        try:
            self.assertEqual(NUM_TACTILE_ZONES, 28)
            self.assertTrue(np.all(sim.tactile_suite.zone_sensor_adr >= 0))
            self.assertGreaterEqual(sim.tactile_suite.wrist_force_adr, 0)
            self.assertGreaterEqual(sim.tactile_suite.wrist_torque_adr, 0)
            self.assertTrue(all(a >= 0 for a in sim.tactile_suite.arm_torque_adrs))

            # Set hover posture in free air above table
            with sim.data_lock:
                sim.data.qpos[sim.arm_joint_ids] = HOVER_ARM
                sim.data.qvel[:] = 0.0
                sim.data.ctrl[sim.arm_actuator_ids] = HOVER_ARM
                sim.data.ctrl[sim.hand_actuator_ids] = 0.0
                mujoco.mj_forward(sim.model, sim.data)
                for _ in range(30):
                    mujoco.mj_step(sim.model, sim.data)

            obs = sim.get_structured_tactile()
            legacy_5d = sim.get_tactile_forces()
            q25, qv25 = sim.get_full_25d_state()

            self.assertEqual(obs.zones.shape, (28, 7))
            self.assertEqual(obs.wrist_ft_raw.shape, (6,))
            self.assertEqual(obs.hand_ext_wrench.shape, (6,))
            self.assertEqual(obs.arm_torques.shape, (7,))
            self.assertEqual(legacy_5d.shape, (5,))
            self.assertEqual(q25.shape, (25,))
            self.assertEqual(qv25.shape, (25,))

            # Free air: zero dangerous self-collisions and ~0 N gravity-free external wrench
            self.assertFalse(obs.self_collision["has_dangerous_self_collision"])
            self.assertLess(float(np.linalg.norm(obs.hand_ext_wrench[:3])), 1e-3)
            # Raw wrist_ft DOES include Shadow Hand's gravity weight (> 2.0 N)
            self.assertGreater(float(np.linalg.norm(obs.wrist_ft_raw[:3])), 2.0)
            # Arm torques are finite & non-zero holding the arm against gravity
            self.assertGreater(float(np.linalg.norm(obs.arm_torques)), 1.0)
        finally:
            sim.close()

    def test_object_contact_normal_shear_and_external_wrench(self):
        sim = MuJoCoInterface(xml_path=self.xml_path, soda_pos=[0.24, 0.0])
        try:
            cfg = TeleopConfig(actuation_factor=1.0, joint_avg_window=1, max_joint_vel=4.0)
            ik = TeleopIKSolver(sim.model, cfg, HOVER_ARM, nullspace_ref=HOVER_ARM)

            # Move palm directly down onto soda_can & close fingers
            soda_pos = sim.get_body_pos("soda_can")
            target_q = ik.solve_static_pose(
                goal_pos=np.array([soda_pos[0], soda_pos[1], soda_pos[2] + 0.015]),
                goal_rot=R_PALM_TOPDOWN_BASE,
                seed_q=HOVER_ARM,
            )
            wrap_hand = np.zeros(18, dtype=np.float64)
            wrap_hand[0] = 0.55
            wrap_hand[1] = 0.90
            for m_i, t_i in ((6, 7), (9, 10), (12, 13), (16, 17)):
                wrap_hand[m_i] = 1.0
                wrap_hand[t_i] = 1.8

            with sim.data_lock:
                sim.data.qpos[sim.arm_joint_ids] = target_q
                sim.data.ctrl[sim.arm_actuator_ids] = target_q
                sim.data.ctrl[sim.hand_actuator_ids] = wrap_hand
                mujoco.mj_forward(sim.model, sim.data)

            max_hand_fn = 0.0
            max_ext_wrench = 0.0
            for _ in range(80):
                with sim.data_lock:
                    sim.step()
                obs = sim.get_structured_tactile()
                max_hand_fn = max(max_hand_fn, obs.total_hand_normal_force)
                max_ext_wrench = max(max_ext_wrench, float(np.linalg.norm(obs.hand_ext_wrench[:3])))

            self.assertGreater(max_hand_fn, 0.2)
            self.assertGreater(max_ext_wrench, 0.1)
            self.assertTrue(np.all(obs.zones[:, 6] >= 0.0))
            self.assertTrue(np.all(obs.zones[:, 6] <= 1.0 + 1e-6))
        finally:
            sim.close()

    def test_self_collision_taxonomy_and_safety_shield(self):
        sim = MuJoCoInterface(xml_path=self.xml_path)
        try:
            # 1. Normal thumb-index pinch in free air must NOT flag dangerous hand_to_arm / arm_to_arm
            pinch_hand = np.zeros(18, dtype=np.float64)
            pinch_hand[0] = 0.72
            pinch_hand[1] = 1.05
            pinch_hand[4] = 0.70
            pinch_hand[6] = 1.05
            pinch_hand[7] = 1.85

            with sim.data_lock:
                sim.data.qpos[sim.arm_joint_ids] = HOVER_ARM
                sim.data.ctrl[sim.arm_actuator_ids] = HOVER_ARM
                sim.data.ctrl[sim.hand_actuator_ids] = pinch_hand
                mujoco.mj_forward(sim.model, sim.data)
                for _ in range(40):
                    mujoco.mj_step(sim.model, sim.data)

            obs_pinch = sim.get_structured_tactile()
            self.assertFalse(obs_pinch.self_collision["hand_to_arm_contact"])
            self.assertFalse(obs_pinch.self_collision["arm_to_arm_contact"])
            self.assertFalse(obs_pinch.self_collision["has_dangerous_self_collision"])

            # 2. Verify TactileSafetyShield passes safe actions and backs off on dangerous self-collision
            shield = TactileSafetyShield(self_force_limit_N=2.0, backoff_alpha=0.7)
            q_safe = np.concatenate([HOVER_ARM, np.zeros(18)])
            shield.reset(q_safe)

            target_ok = q_safe.copy()
            target_ok[0] += 0.05
            out_safe, trig_safe, reason_safe = shield.filter_action(target_ok, q_safe, obs_pinch)
            self.assertFalse(trig_safe)
            self.assertEqual(reason_safe, "SAFE")
            np.testing.assert_allclose(out_safe[:7], target_ok[:7], atol=1e-6)

            # Simulate dangerous hand_to_arm contact after arm moved away from anchor
            q_bad = q_safe.copy()
            q_bad[3] -= 0.20  # elbow bent too far
            danger_obs = TactileObservation(
                zones=np.zeros((28, 7), dtype=np.float32),
                fingertip_forces_5d=np.zeros(5, dtype=np.float32),
                wrist_ft_raw=np.zeros(6, dtype=np.float32),
                hand_ext_wrench=np.zeros(6, dtype=np.float32),
                arm_torques=np.zeros(7, dtype=np.float32),
                self_collision={
                    "hand_to_arm_contact": True,
                    "arm_to_arm_contact": False,
                    "finger_to_finger_contact": False,
                    "has_dangerous_self_collision": True,
                    "max_dangerous_self_force_N": 8.5,
                    "max_finger_self_force_N": 0.0,
                    "dangerous_pairs": [("rh_palm", "link4", 8.5)],
                },
            )
            out_back, trig_bad, reason_bad = shield.filter_action(q_bad, q_bad, danger_obs)
            self.assertTrue(trig_bad)
            self.assertEqual(reason_bad, "HAND_TO_ARM_SELF_COLLISION")
            # Backoff must move joint4 strictly closer to q_safe[3]
            self.assertLess(abs(out_back[3] - q_safe[3]), abs(q_bad[3] - q_safe[3]))
        finally:
            sim.close()

    def test_self_awareness_collector_and_hdf5_schema(self):
        sim = MuJoCoInterface(xml_path=self.xml_path, random_pos=True)
        try:
            cfg = TeleopConfig(actuation_factor=0.65, joint_avg_window=1)
            ik = TeleopIKSolver(sim.model, cfg, HOVER_ARM, nullspace_ref=HOVER_ARM)
            shield = TactileSafetyShield()
            rng = np.random.default_rng(123)

            ep = collect_self_awareness_episode(
                sim=sim,
                ik_solver=ik,
                shield=shield,
                base_arm_7d=HOVER_ARM,
                rng=rng,
                episode_type="object_interact",
                num_steps=16,
                img_size=224,
                render_rgb=True,
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                fpath = save_self_awareness_episode(ep, os.path.join(tmpdir, "episode_0001.h5"))
                with h5py.File(fpath, "r") as f:
                    self.assertEqual(f["observations/head_rgb"].shape, (16, 224, 224, 3))
                    self.assertEqual(f["observations/wrist_rgb"].shape, (16, 224, 224, 3))
                    self.assertEqual(f["observations/qpos_25d"].shape, (16, 25))
                    self.assertEqual(f["observations/tactile_zones"].shape, (16, 28, 7))
                    self.assertEqual(f["observations/wrist_ft_raw"].shape, (16, 6))
                    self.assertEqual(f["observations/hand_ext_wrench"].shape, (16, 6))
                    self.assertEqual(f["observations/arm_torques"].shape, (16, 7))
                    self.assertEqual(f["observations/self_collision"].shape, (16, 3))
                    self.assertEqual(f["actions/action_25d"].shape, (16, 25))
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
