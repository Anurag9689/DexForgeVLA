#!/usr/bin/env python3
"""
Local regression suite verifying Phase 1 fixes for small, compact, and flat
objects (`box_small`, `sphere_small`, `box_flat`, `cylinder_disk`, `pen`) across
adaptive `auto` selection, explicit styles (`2f_pinch`, `3f_tripod`, `palm_power`),
clutter, slippery physics, Pick+Place, Anti-Tip Push, and live-pose Multi-Regrasp.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest

import mujoco
import numpy as np

from physics_grasp_gui import PhysicsGraspStudio


class TestLocalSmallObjects(unittest.TestCase):
    def test_box_small_default_and_slippery(self):
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            # Default cluttered box_small: auto selects 2F/3F precision and lifts cleanly
            studio.spawn_scene(shape_choice="box_small", seed=42, num_clutter=1)
            an_auto = studio.analyze_grasps(
                verify_in_sim=True, top_k_verify=5, grasp_seed=0, grip_style="auto", unused_posture="relaxed_extended"
            )
            p_auto = an_auto["plans"][0]
            self.assertLessEqual(len(p_auto.active_digits), 3)
            self.assertGreaterEqual(p_auto.min_wrist_cam_clearance_m, 0.011)
            res_auto = studio.execute_pick("0", also_place=False, record_video=False, max_attempts=2)
            self.assertEqual(res_auto["sc"], 0)
            self.assertGreaterEqual(res_auto["peak_cm"], 8.0)

            for style in ("2f_pinch", "3f_tripod", "palm_power"):
                studio.spawn_scene(shape_choice="box_small", seed=42, num_clutter=1)
                an = studio.analyze_grasps(verify_in_sim=True, top_k_verify=5, grip_style=style)
                self.assertNotEqual(an["plans"][0].finger_subset, "fallback_top")
                pk = studio.execute_pick("0", also_place=False, record_video=False, max_attempts=2, grip_style=style)
                self.assertEqual(pk["sc"], 0, f"box_small {style} had self-collision")
                self.assertGreaterEqual(pk["peak_cm"], 8.0, f"box_small {style} peak={pk['peak_cm']}")

            # Slippery lightweight box_small (mu=0.30, m=0.05) stays on 2F/3F and succeeds
            studio.spawn_scene(
                shape_choice="box_small", seed=42, num_clutter=1, override_physics=True, mass_kg=0.05, friction_mu=0.30
            )
            an_slip = studio.analyze_grasps(verify_in_sim=True, top_k_verify=5, grip_style="auto")
            self.assertLessEqual(len(an_slip["plans"][0].active_digits), 3)
            pk_slip = studio.execute_pick("0", also_place=False, record_video=False, max_attempts=2, grip_style="auto")
            self.assertEqual(pk_slip["sc"], 0)
            self.assertGreaterEqual(pk_slip["peak_cm"], 8.0)
        finally:
            studio.close()

    def test_sphere_small_caging_and_palm_power(self):
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            for ovr, m, mu in ((False, 0.05, 0.8), (True, 0.05, 0.30)):
                studio.spawn_scene(
                    shape_choice="sphere_small",
                    seed=42,
                    num_clutter=1,
                    override_physics=ovr,
                    mass_kg=m,
                    friction_mu=mu,
                )
                an_auto = studio.analyze_grasps(verify_in_sim=True, top_k_verify=5, grip_style="auto")
                p = an_auto["plans"][0]
                self.assertEqual(p.engagement_level, "3f_tripod")
                pk = studio.execute_pick("0", also_place=False, record_video=False, max_attempts=2, grip_style="auto")
                self.assertEqual(pk["sc"], 0)
                self.assertGreaterEqual(pk["peak_cm"], 8.0)

            studio.spawn_scene(shape_choice="sphere_small", seed=42, num_clutter=1)
            an_palm = studio.analyze_grasps(verify_in_sim=True, top_k_verify=5, grip_style="palm_power")
            self.assertNotEqual(an_palm["plans"][0].finger_subset, "fallback_top")
            pk_palm = studio.execute_pick("0", also_place=False, record_video=False, max_attempts=2, grip_style="palm_power")
            self.assertEqual(pk_palm["sc"], 0)
            self.assertGreaterEqual(pk_palm["peak_cm"], 8.0)
        finally:
            studio.close()

    def test_box_flat_and_cylinder_disk_pick_place_and_push(self):
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            for shape in ("box_flat", "cylinder_disk"):
                studio.spawn_scene(shape_choice=shape, seed=42, num_clutter=1)
                an = studio.analyze_grasps(verify_in_sim=True, top_k_verify=5, grip_style="auto")
                self.assertGreaterEqual(an["plans"][0].min_wrist_cam_clearance_m, 0.011)
                pp_res = studio.execute_pick("0", also_place=True, record_video=False, max_attempts=2, grip_style="auto")
                self.assertEqual(pp_res["sc"], 0, f"{shape} Pick+Place SC!=0")
                self.assertGreaterEqual(pp_res.get("pick_peak_cm", 0.0), 8.0)
                self.assertGreaterEqual(pp_res["peak_cm"], 8.0)

                studio.spawn_scene(shape_choice=shape, seed=42, num_clutter=1)
                push_res = studio.execute_push(angle_deg=90.0, distance_m=0.10, posture_mode="auto", record_video=False)
                self.assertEqual(push_res["sc"], 0, f"{shape} Push had SC={push_res['sc']}")
                self.assertGreaterEqual(push_res["disp_cm"], 6.5, f"{shape} Push disp={push_res['disp_cm']}")
        finally:
            studio.close()

    def test_multi_regrasp_live_pose_recovery(self):
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            studio.spawn_scene(shape_choice="box_small", seed=42, num_clutter=0)
            studio.analyze_grasps(verify_in_sim=True, top_k_verify=5, grip_style="auto")

            # Simulate unintentional 5 cm lateral displacement before execution
            with studio.sim.data_lock:
                bid = int(studio.sim.model.body(studio.target_body_name).id)
                qadr = int(studio.sim.model.jnt_qposadr[studio.sim.model.body_jntadr[bid]])
                studio.sim.data.qpos[qadr + 1] += 0.05
                studio.sim.data.qvel[:] = 0.0
                for _ in range(30):
                    mujoco.mj_step(studio.sim.model, studio.sim.data)

            res = studio.execute_pick("0", also_place=False, record_video=False, max_attempts=3)
            self.assertTrue(res["replanned"])
            self.assertEqual(res["sc"], 0)
            self.assertGreaterEqual(res["peak_cm"], 8.0)
        finally:
            studio.close()


if __name__ == "__main__":
    unittest.main()
