"""
Unit Tests for DexGraspVLA Scene Pose & Camera Tuner (`scene_pose_tuner.py`).
"""

import os
import sys

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import unittest
import numpy as np
import tempfile
import mujoco

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scene_pose_tuner import ScenePoseManager, BODY_CAMERA_MAP


class TestScenePoseTuner(unittest.TestCase):
    """Test suite covering 6-DoF kinematic manipulation, rendering, and XML persistence."""

    def setUp(self):
        self.xml_path = os.path.join(ROOT_DIR, "franka_shadow_scene.xml")
        self.manager = ScenePoseManager(self.xml_path)

    def test_body_discovery(self):
        """Verifies all required priority bodies and cameras are correctly discovered."""
        self.assertIn("wrist_camera_mount", self.manager.all_bodies)
        self.assertIn("head_camera_mount", self.manager.all_bodies)
        self.assertIn("soda_can", self.manager.all_bodies)
        self.assertIn("chips_packet", self.manager.all_bodies)
        self.assertGreaterEqual(len(self.manager.all_bodies), 40)

    def test_get_body_info(self):
        """Verifies 6-DoF pose extraction and Euler conversion for wrist_camera_mount."""
        info = self.manager.get_body_info("wrist_camera_mount")
        self.assertEqual(info["name"], "wrist_camera_mount")
        self.assertEqual(info["parent"], "link7")
        self.assertEqual(len(info["pos"]), 3)
        self.assertEqual(len(info["rpy"]), 3)
        self.assertEqual(len(info["quat"]), 4)
        self.assertEqual(info["camera"], "wrist_camera")

    def test_set_body_pose(self):
        """Verifies forward kinematics update in memory when adjusting 6-DoF pose."""
        new_pos = np.array([-0.075, 0.080, 0.145])
        new_rpy = np.array([55.0, 25.0, 50.0])
        mj_quat = self.manager.set_body_pose("wrist_camera_mount", new_pos, new_rpy)

        # Check model body pos
        b_id = self.manager.model.body("wrist_camera_mount").id
        np.testing.assert_allclose(self.manager.model.body_pos[b_id], new_pos, atol=1e-5)
        np.testing.assert_allclose(self.manager.model.body_quat[b_id], mj_quat, atol=1e-5)

    def test_render_views(self):
        """Verifies offscreen multi-perspective renders are generated properly."""
        views = self.manager.render_views("wrist_camera_mount")
        self.assertIn("target_pov", views)
        self.assertIn("overview", views)
        self.assertIn("head_cam", views)
        self.assertEqual(views["target_pov"].shape, (480, 640, 3))
        self.assertEqual(views["overview"].shape, (480, 640, 3))

    def test_reset_body(self):
        """Verifies resetting to initial pose works cleanly."""
        orig_info = self.manager.get_body_info("wrist_camera_mount")
        orig_pos = orig_info["pos"].copy()

        # Modify
        self.manager.set_body_pose("wrist_camera_mount", np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))
        # Reset
        res = self.manager.reset_body("wrist_camera_mount")
        self.assertIsNotNone(res)
        restored_pos = res[0]
        np.testing.assert_allclose(restored_pos, orig_pos, atol=1e-5)

    def test_xml_tag_generation(self):
        """Verifies the regex XML tag generator produces valid MuJoCo XML tags."""
        pos = np.array([-0.07, 0.07, 0.14])
        quat = np.array([0.8525, 0.3184, 0.3184, 0.2654])
        tag = self.manager.generate_xml_snippet("wrist_camera_mount", pos, quat)
        self.assertTrue(tag.startswith('<body name="wrist_camera_mount"'))
        self.assertIn('pos="-0.0700 0.0700 0.1400"', tag)
        self.assertIn('quat="0.85250 0.31840 0.31840 0.26540"', tag)

    def test_overview_camera_controls(self):
        """Verifies 3D free orbit camera update, body focus, and multi-perspective rendering."""
        self.manager.update_overview_camera(azimuth=45.0, elevation=-30.0, distance=0.85)
        self.assertEqual(self.manager.overview_cam.azimuth, 45.0)
        self.assertEqual(self.manager.overview_cam.elevation, -30.0)
        self.assertEqual(self.manager.overview_cam.distance, 0.85)

        # Focus on wrist_camera_mount
        self.manager.update_overview_camera(focus_body="wrist_camera_mount")
        b_id = self.manager.model.body("wrist_camera_mount").id
        np.testing.assert_allclose(self.manager.overview_cam.lookat, self.manager.data.xpos[b_id], atol=1e-5)

        # Render with updated camera
        views = self.manager.render_views("wrist_camera_mount")
        self.assertEqual(views["overview"].shape, (480, 640, 3))


if __name__ == "__main__":
    unittest.main()
