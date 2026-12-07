"""
Unit & GUI Integration Tests for M3: Fast Lazy Startup, Neural Tactile Reflex,
Phase 2 Contact & Feel, Hard-Case Auto-Logger, Live 2-Sided HUD & Screenshot.
"""

import os
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evolution.replay_pool import HardCasePool
from grabability.vector_fields import ALL_17_STRESS_OBJECTS
from physics_grasp_gui import DEFAULT_EGGROLL_CKPT, PhysicsGraspStudio


class TestEggrollGuiM3(unittest.TestCase):
    def test_fast_startup_and_checkpoint_loading(self) -> None:
        self.assertTrue(
            os.path.isfile(DEFAULT_EGGROLL_CKPT),
            f"Expected trained checkpoint at {DEFAULT_EGGROLL_CKPT} from M2 run",
        )
        t0 = time.perf_counter()
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            init_st = studio.spawn_scene(shape_choice="sphere_small", seed=42, num_clutter=0)
            st = studio.reload_neural_checkpoint()
            dt = time.perf_counter() - t0
            self.assertIn("overview", init_st)
            self.assertLess(dt, 4.0, f"Startup took {dt:.2f}s (> 4.0s)")
            self.assertTrue(st["ckpt_exists"])
            self.assertTrue(st["loaded"])
            self.assertTrue(st["enabled"])
            self.assertEqual(set(st["trained_objects"]), set(ALL_17_STRESS_OBJECTS))
            self.assertEqual(set(st["trained_skills"]), {"pick", "place", "push"})
            self.assertTrue(studio._should_activate_neural_reflex_unlocked(None, skill="pick"))
            self.assertTrue(studio._should_activate_neural_reflex_unlocked(None, skill="push"))
            self.assertTrue(studio._should_activate_neural_reflex_unlocked(None, skill="place"))
            self.assertFalse(studio._should_activate_neural_reflex_unlocked(None, skill="pour"))
            studio._last_spawn_choice = "box_medium"
            self.assertTrue(studio._should_activate_neural_reflex_unlocked(None, skill="pick"))
            studio._last_spawn_choice = "untrained_widget"
            self.assertFalse(studio._should_activate_neural_reflex_unlocked(None, skill="pick"))
            self.assertTrue(studio._should_activate_neural_reflex_unlocked(True, skill="pick"))
            # Lazy Warp check: warp verifier must remain uninitialized on startup
            self.assertIsNone(studio.synth.warp_verifier._m_warp)
        finally:
            studio.close()

    def test_pick_with_neural_reflex_and_contact_probe_telemetry(self) -> None:
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            studio.spawn_scene(shape_choice="sphere_small", seed=42, num_clutter=0)
            studio.analyze_grasps(
                grasp_engine="vector_field",
                vf_field_type="table_pinch",
                vf_solver="multi_seed_rank",
                verify_in_sim=False,
            )

            frames_neural = []
            res_neural = studio.execute_pick(
                "0",
                also_place=False,
                record_video=False,
                on_frame=lambda tm: frames_neural.append(tm),
                use_neural_reflex=True,
                log_hard_case=False,
            )
            phases_neural = [str(f.get("phase", "")) for f in frames_neural]
            self.assertIn("Contact & Feel", phases_neural)
            self.assertTrue(res_neural["neural_reflex_used"])
            self.assertGreater(res_neural["peak_wiggle_pct"], 1.0)
            self.assertEqual(res_neural["sc"], 0)
            self.assertGreaterEqual(res_neural["lift_cm"], 7.0)
            self.assertTrue(res_neural["final_two_sided"])

            # Verify wiggle automatically quiets to 0% during Lift & Hold
            lift_wiggles = [
                float(f["wiggle_pct"])
                for f in frames_neural
                if str(f.get("phase", "")).lower() in ("lift", "hold")
            ]
            self.assertTrue(lift_wiggles)
            self.assertEqual(max(lift_wiggles), 0.0)

            # Verify clean toggle back to pure mechanical mode (no Contact & Feel segment)
            frames_mech = []
            res_mech = studio.execute_pick(
                "0",
                also_place=False,
                record_video=False,
                on_frame=lambda tm: frames_mech.append(tm),
                use_neural_reflex=False,
                log_hard_case=False,
            )
            phases_mech = [str(f.get("phase", "")) for f in frames_mech]
            self.assertNotIn("Contact & Feel", phases_mech)
            self.assertFalse(res_mech["neural_reflex_used"])
            self.assertEqual(res_mech["peak_wiggle_pct"], 0.0)
        finally:
            studio.close()

    def test_auto_log_hard_case_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            studio = PhysicsGraspStudio(show_viewer=False)
            try:
                studio.hard_cases_dir = tmpd
                studio.spawn_scene(shape_choice="pen (thin lying)", seed=7, num_clutter=0)
                studio.analyze_grasps(
                    grasp_engine="vector_field",
                    vf_field_type="table_pinch",
                    vf_solver="multi_seed_rank",
                    verify_in_sim=False,
                )
                # Shift target out of planned reach without triggering replan threshold,
                # forcing a clean drop/slip to verify HardCasePool logging.
                with studio.sim.data_lock:
                    bid = int(studio.sim.model.body(studio.target_body_name).id)
                    jadr = int(studio.sim.model.body_jntadr[bid])
                    qadr = int(studio.sim.model.jnt_qposadr[jadr])
                    studio.sim.data.qpos[qadr + 1] += 0.25  # +25 cm away so grasp misses cleanly
                    studio.sim.data.qpos[qadr + 2] += 0.0
                    import mujoco

                    mujoco.mj_forward(studio.sim.model, studio.sim.data)
                    studio._planned_obj_pos = studio.sim.data.xpos[bid].copy()
                    studio._planned_obj_quat = studio.sim.data.xquat[bid].copy()

                res = studio.execute_pick(
                    "0",
                    also_place=False,
                    record_video=False,
                    max_attempts=1,
                    use_neural_reflex=True,
                    log_hard_case=True,
                )
                self.assertLess(res["lift_cm"], 4.5)
                self.assertTrue(res["hard_case_logged"])
                self.assertTrue(os.path.isfile(res["hard_case_logged"]))
                self.assertLess(os.path.getsize(res["hard_case_logged"]), 5000)

                cases = HardCasePool(root_dir=tmpd).load_cases()
                self.assertEqual(len(cases), 1)
                self.assertEqual(cases[0].object_name, "pen")
                self.assertEqual(cases[0].failure_reason, "drop_or_slip")
            finally:
                studio.close()

    def test_pick_to_place_phase_bookmark_carryover(self) -> None:
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            studio.spawn_scene(shape_choice="sphere_small", seed=42, num_clutter=0)
            studio.analyze_grasps(
                grasp_engine="vector_field",
                vf_field_type="table_pinch",
                vf_solver="multi_seed_rank",
                verify_in_sim=False,
            )
            res_pick = studio.execute_pick(
                "0",
                also_place=False,
                record_video=False,
                use_neural_reflex=True,
                log_hard_case=False,
            )
            self.assertEqual(int(res_pick["bookmarks_valid_out"]), 3)
            self.assertIsNotNone(studio._held_brain_ctx)

            res_place = studio.execute_place_held(
                -0.125,
                0.0,
                -0.05,
                0.11,
                record_video=False,
                use_neural_reflex=True,
                log_hard_case=False,
            )
            self.assertTrue(res_place["neural_reflex_used"])
            self.assertEqual(int(res_place["bookmarks_carried_in"]), 3)
            self.assertEqual(int(res_place["bookmarks_valid_out"]), 4)
            self.assertIsNone(studio._held_brain_ctx)

            studio.spawn_scene(shape_choice="sphere_small", seed=42, num_clutter=0)
            studio.analyze_grasps(
                grasp_engine="vector_field",
                vf_field_type="table_pinch",
                vf_solver="multi_seed_rank",
                verify_in_sim=False,
            )
            res_pp = studio.execute_pick(
                "0",
                also_place=True,
                place_x=-0.125,
                place_y=0.0,
                place_z=-0.05,
                place_clearance=0.11,
                record_video=False,
                use_neural_reflex=True,
                log_hard_case=False,
            )
            self.assertTrue(res_pp["neural_reflex_used"])
            self.assertEqual(int(res_pp["bookmarks_carried_in"]), 3)
            self.assertEqual(int(res_pp["bookmarks_valid_out"]), 4)
            self.assertIsNone(studio._held_brain_ctx)
        finally:
            studio.close()

    def test_place_and_push_auto_log_hard_case_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            studio = PhysicsGraspStudio(show_viewer=False)
            try:
                studio.hard_cases_dir = tmpd
                studio.spawn_scene(shape_choice="sphere_small", seed=42, num_clutter=0)
                res_pl = studio.execute_place_held(
                    -0.125,
                    0.0,
                    -0.05,
                    0.11,
                    record_video=False,
                    use_neural_reflex=True,
                    log_hard_case=True,
                )
                self.assertTrue(res_pl["hard_case_logged"])
                self.assertTrue(os.path.isfile(res_pl["hard_case_logged"]))
                self.assertLess(os.path.getsize(res_pl["hard_case_logged"]), 5000)

                pl_cases = HardCasePool(root_dir=tmpd).load_cases(skill="place")
                self.assertEqual(len(pl_cases), 1)
                self.assertEqual(pl_cases[0].object_name, "sphere_small")
                self.assertEqual(pl_cases[0].failure_reason, "place_target_miss")

                studio.spawn_scene(
                    shape_choice="box_medium",
                    seed=19,
                    num_clutter=0,
                    override_physics=True,
                    mass_kg=2.5,
                    friction_mu=1.5,
                )
                res_ps = studio.execute_push(
                    angle_deg=90.0,
                    distance_m=0.005,
                    posture_mode="auto",
                    record_video=False,
                    use_neural_reflex=True,
                    log_hard_case=True,
                )
                self.assertLess(float(res_ps["disp_cm"]), 3.0)
                self.assertTrue(res_ps["hard_case_logged"])
                self.assertTrue(os.path.isfile(res_ps["hard_case_logged"]))
                self.assertLess(os.path.getsize(res_ps["hard_case_logged"]), 5000)

                ps_cases = HardCasePool(root_dir=tmpd).load_cases(skill="push")
                self.assertEqual(len(ps_cases), 1)
                self.assertEqual(ps_cases[0].object_name, "box_medium")
                self.assertEqual(ps_cases[0].failure_reason, "push_low_disp")

                res_ps_nolog = studio.execute_push(
                    angle_deg=90.0,
                    distance_m=0.005,
                    posture_mode="auto",
                    record_video=False,
                    use_neural_reflex=True,
                    log_hard_case=False,
                )
                self.assertEqual(res_ps_nolog["hard_case_logged"], "")
                self.assertEqual(len(HardCasePool(root_dir=tmpd).load_cases(skill="push")), 1)
            finally:
                studio.close()

    def test_desktop_window_m3_controls_hud_and_screenshot(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import PhysicsGraspDesktopWindow

        app = QApplication.instance() or QApplication([])
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            init_st = studio.spawn_scene(shape_choice="sphere_small", seed=42, num_clutter=0)
            win = PhysicsGraspDesktopWindow(studio, init_st, start_timers=False)
            win.resize(1540, 920)

            self.assertTrue(win.chk_neural_reflex.isChecked())
            self.assertTrue(win.chk_auto_hardcase.isChecked())

            # Toggle off and on via UI widgets
            win.chk_neural_reflex.setChecked(False)
            self.assertFalse(studio.neural_reflex_enabled)
            win.chk_neural_reflex.setChecked(True)
            self.assertTrue(studio.neural_reflex_enabled)

            win._on_telemetry({
                "phase": "Contact & Feel",
                "lift_cm": 0.4,
                "disp_cm": 0.2,
                "total_force_N": 6.8,
                "digit_forces_5": [3.2, 2.4, 1.2, 0.0, 0.0],
                "sc": 0,
                "sh": 0,
                "obj_pos": [0.24, 0.0, 0.03],
                "obj_rpy": [0.0, 0.0, 12.0],
                "is_two_sided": True,
                "opp_angle_deg": 162.0,
                "active_digits": "TH+FF+MF",
                "wiggle_pct": 42.0,
            })
            self.assertEqual(win.lbl_m_two_sided.text(), "YES (162°)")
            self.assertEqual(win.lbl_m_digits.text(), "TH+FF+MF")
            self.assertEqual(win.lbl_m_wiggle.text(), "42%")

            win.viewport.refresh_frame(studio.render_live_viewport(960, 640))
            app.processEvents()
            shot_path = (
                "/home/anurag/.gemini/antigravity-cli/brain/670ed93b-6228-4d34-85d5-0043aad3b027/"
                "eggroll_desktop_gui_m3.png"
            )
            self.assertTrue(win.grab().save(shot_path))
            self.assertTrue(os.path.isfile(shot_path))
            win.close()
        finally:
            studio.close()


if __name__ == "__main__":
    unittest.main()
