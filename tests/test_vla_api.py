"""
Unit and live MuJoCo integration tests for the DexForgeVLA Policy API Kit (`vla_api`).
"""
import os
import unittest

import numpy as np

from vla_api import (
    ActionChunk,
    BaseVLAPolicy,
    CallableVLAPolicy,
    HoldPosePolicy,
    ObservationPacket,
    RemoteHTTPVLAPolicy,
    VLAPolicyServer,
    list_vla_policies,
    load_vla_policy,
)
from vla_api.example_custom_vla import ExampleReachAndCloseVLA


class TestVLAAPISchemaAndServer(unittest.TestCase):
    def test_observation_and_action_json_roundtrip(self):
        rng = np.random.default_rng(7)
        obs = ObservationPacket(
            step=12,
            timestamp_s=0.6,
            instruction="pick up the red mug",
            head_rgb=rng.integers(0, 255, size=(48, 64, 3), dtype=np.uint8),
            wrist_rgb=rng.integers(0, 255, size=(32, 40, 3), dtype=np.uint8),
            head_depth=rng.random((48, 64), dtype=np.float32),
            qpos_28d=rng.normal(size=28).astype(np.float32),
            qvel_28d=rng.normal(size=28).astype(np.float32),
            tactile_fingertips_5d=np.array([0.1, 0.5, 0.0, 0.2, 0.0], dtype=np.float32),
            tactile_zones_28x7=rng.normal(size=(28, 7)).astype(np.float32),
            wrist_ft_6d=rng.normal(size=6).astype(np.float32),
            arm_torques_7d=rng.normal(size=7).astype(np.float32),
            self_collision={"has_dangerous_self_collision": False},
            target_object_name="mug",
            target_pos_3d=np.array([0.3, 0.05, 0.08], dtype=np.float32),
            target_quat_4d=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )
        payload = obs.to_json_dict(image_format="png", include_depth=True)
        restored = ObservationPacket.from_json_dict(payload)
        self.assertEqual(restored.step, 12)
        self.assertEqual(restored.instruction, "pick up the red mug")
        self.assertEqual(restored.head_rgb.shape, (48, 64, 3))
        self.assertTrue(np.array_equal(restored.head_rgb, obs.head_rgb))
        self.assertTrue(np.allclose(restored.head_depth, obs.head_depth, atol=1e-6))
        self.assertTrue(np.allclose(restored.qpos_28d, obs.qpos_28d, atol=1e-6))
        self.assertTrue(np.allclose(restored.tactile_zones_28x7, obs.tactile_zones_28x7, atol=1e-6))

        chunk = ActionChunk(actions=np.zeros((4, 25), dtype=np.float32), mode="delta_25d", control_hz=20.0)
        restored_chunk = ActionChunk.from_json_dict(chunk.to_json_dict())
        self.assertEqual(restored_chunk.actions.shape, (4, 25))
        self.assertEqual(restored_chunk.mode, "delta_25d")

    def test_action_chunk_validation(self):
        # 1D vector auto-promotes to (1, D)
        c1 = ActionChunk(actions=np.zeros(13, dtype=np.float32), mode="absolute_13d")
        self.assertEqual(c1.actions.shape, (1, 13))
        # Mismatched dim raises ValueError
        with self.assertRaises(ValueError):
            ActionChunk(actions=np.zeros(25, dtype=np.float32), mode="absolute_28d")
        # NaN raises ValueError
        bad = np.zeros(28, dtype=np.float32)
        bad[0] = np.nan
        with self.assertRaises(ValueError):
            ActionChunk(actions=bad, mode="delta_28d")

    def test_http_server_and_remote_client_roundtrip(self):
        server = VLAPolicyServer(ExampleReachAndCloseVLA(), host="127.0.0.1", port=0).start(background=True)
        try:
            client = load_vla_policy(server.url)
            self.assertIsInstance(client, RemoteHTTPVLAPolicy)
            health = client.health()
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["policy"]["name"], "example_reach_close")

            client.reset("pick up the dumbbell", metadata={"seed": 7})
            obs = ObservationPacket(
                step=1,
                instruction="pick up the dumbbell",
                head_rgb=np.full((32, 32, 3), 120, dtype=np.uint8),
                wrist_rgb=np.full((32, 32, 3), 60, dtype=np.uint8),
                tactile_fingertips_5d=np.zeros(5, dtype=np.float32),
            )
            chunk = client.predict(obs)
            self.assertEqual(chunk.mode, "delta_25d")
            self.assertEqual(chunk.actions.shape, (1, 25))
            self.assertGreater(float(chunk.actions[0, 10]), 0.0)
            self.assertIn("server_latency_ms", chunk.info)
        finally:
            server.stop()

    def test_policy_registry_and_dotted_import(self):
        self.assertIn("hold", list_vla_policies())
        p1 = load_vla_policy("hold", chunk_size=3)
        self.assertIsInstance(p1, HoldPosePolicy)
        p2 = load_vla_policy("vla_api.example_custom_vla:ExampleReachAndCloseVLA")
        self.assertIsInstance(p2, BaseVLAPolicy)


class TestVLAAPIMuJoCoIntegration(unittest.TestCase):
    def test_live_bridge_all_action_modes_and_http_rollout(self):
        try:
            import mujoco  # noqa: F401
        except Exception:
            self.skipTest("MuJoCo not installed in this Python interpreter")

        os.environ.setdefault("MUJOCO_GL", "egl")
        from physics_grasp_gui import PhysicsGraspStudio
        from vla_api import DexGraspEnvBridge, run_vla_rollout

        studio = PhysicsGraspStudio(show_viewer=False)
        server = VLAPolicyServer(ExampleReachAndCloseVLA(), host="127.0.0.1", port=0).start(background=True)
        try:
            studio.spawn_scene(shape_choice="soda_can", seed=42, num_clutter=0)
            bridge = DexGraspEnvBridge(
                studio=studio,
                use_safety_shield=True,
                auto_track_head=True,
                physics_substeps=4,
                render_cameras=False,
            )

            # Verify all 6 action modes resolve cleanly into bounded 28-DoF targets
            obs = bridge.reset(instruction="test modes", reset_robot=True)
            self.assertEqual(obs.qpos_28d.shape, (28,))
            self.assertEqual(obs.tactile_zones_28x7.shape, (28, 7))
            for mode, dim in (
                ("absolute_28d", 28),
                ("delta_28d", 28),
                ("absolute_25d", 25),
                ("delta_25d", 25),
                ("absolute_13d", 13),
                ("delta_13d", 13),
            ):
                t28 = bridge.resolve_target_28d(np.zeros(dim, dtype=np.float32), mode=mode)
                self.assertEqual(t28.shape, (28,))
                self.assertTrue(np.all(np.isfinite(t28)))

            # Verify CallableVLAPolicy in-process rollout
            call_pol = CallableVLAPolicy(
                lambda o: np.zeros((2, 13), dtype=np.float32),
                mode="delta_13d",
                name="test_callable_13d",
            )
            res_local = run_vla_rollout(
                policy=call_pol,
                bridge=bridge,
                instruction="hold soda can",
                max_steps=4,
                reset_robot=True,
                record_trajectory=True,
            )
            self.assertEqual(res_local.steps, 4)
            self.assertEqual(len(res_local.trajectory_qpos), 5)

            # Verify RemoteHTTPVLAPolicy live closed-loop rollout over localhost
            remote_pol = RemoteHTTPVLAPolicy(server.url)
            res_remote = run_vla_rollout(
                policy=remote_pol,
                bridge=bridge,
                instruction="pick up the soda can",
                max_steps=4,
                reset_robot=True,
            )
            self.assertEqual(res_remote.steps, 4)
            self.assertGreaterEqual(res_remote.mean_policy_ms, 0.0)
        finally:
            server.stop()
            studio.close()


if __name__ == "__main__":
    unittest.main()
