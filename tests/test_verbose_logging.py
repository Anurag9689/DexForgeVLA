"""
Verification tests for the Unified Verbose Diagnostic & Anomaly Logging system:
  - Dual `.log` + `.jsonl` session files, `latest.*` symlinks, schema & retention pruning
  - `log_anomaly` / `log_exception` traceback capture and rate limiting
  - `GraspFailureTracker` root-cause diagnosis & escalation to `REPEATED_GRAB_FAILURE`
  - End-to-end MuJoCo pick failure diagnostics & per-phase trace in `PhysicsGraspStudio`
  - Desktop GUI "Logs & Issues" tab filtering, live counters, and screenshot capture
"""

import json
import os
import sys
import tempfile
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import mujoco

from diagnostics import verbose_logger as vl
from diagnostics.verbose_logger import (
    GraspFailureTracker,
    init_logging,
    log_anomaly,
    log_event,
    log_exception,
)
from physics_grasp_gui import PhysicsGraspStudio


class TestVerboseLogging(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        if vl._MANAGER is not None and not vl._MANAGER._closed:
            vl._MANAGER.close()
        vl._MANAGER = None

    def tearDown(self) -> None:
        if vl._MANAGER is not None and not vl._MANAGER._closed:
            vl._MANAGER.close()
        vl._MANAGER = None
        self._tmpdir.cleanup()

    def test_session_files_symlinks_jsonl_rate_limit_and_retention(self) -> None:
        mgr = init_logging(
            app_name="unit_a",
            log_dir=self._tmpdir.name,
            console_level="WARNING",
            max_sessions=2,
            install_hooks=False,
            force_new_session=True,
        )
        self.assertTrue(os.path.isfile(mgr.log_path))
        self.assertTrue(os.path.isfile(mgr.jsonl_path))
        self.assertTrue(os.path.exists(mgr.latest_log_path))
        self.assertTrue(os.path.exists(mgr.latest_jsonl_path))

        log_event("unit.test", "hello", "Started unit session", alpha=1)
        log_anomaly(
            "unit.test",
            "TEST_WARN",
            "First warning",
            severity="WARNING",
            hint="Check parameter x",
            rate_limit_key="dup",
            min_interval_s=60.0,
        )
        # Suppressed by rate limiter
        suppressed = log_anomaly(
            "unit.test",
            "TEST_WARN",
            "Duplicate warning",
            severity="WARNING",
            rate_limit_key="dup",
            min_interval_s=60.0,
        )
        self.assertIsNone(suppressed)

        try:
            raise RuntimeError("boom traceback check")
        except RuntimeError as exc:
            log_exception("unit.test", "TEST_EXC", exc, extra_tag=99)

        mgr.close()

        lines_txt = mgr.log_path.read_text(encoding="utf-8")
        self.assertIn("Started unit session", lines_txt)
        self.assertIn("[TEST_WARN]", lines_txt)
        self.assertIn("Check parameter x", lines_txt)
        self.assertIn("boom traceback check", lines_txt)

        recs = [json.loads(ln) for ln in mgr.jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(recs), 4)
        codes = [r.get("anomaly_code") for r in recs]
        self.assertIn("TEST_WARN", codes)
        self.assertIn("TEST_EXC", codes)
        exc_rec = next(r for r in recs if r.get("anomaly_code") == "TEST_EXC")
        self.assertIn("RuntimeError: boom traceback check", exc_rec["traceback"])

        # Create 3 more sessions and confirm retention prunes old sessions down to max_sessions=2
        for i in range(3):
            m2 = init_logging(
                app_name=f"unit_rot_{i}",
                log_dir=self._tmpdir.name,
                console_level="WARNING",
                max_sessions=2,
                install_hooks=False,
                force_new_session=True,
            )
            log_event("unit.rot", "ping", f"session {i}")
            m2.close()

        sess_dir = os.path.join(self._tmpdir.name, "sessions")
        log_files = [f for f in os.listdir(sess_dir) if f.endswith(".log")]
        jsonl_files = [f for f in os.listdir(sess_dir) if f.endswith(".jsonl")]
        self.assertLessEqual(len(log_files), 2)
        self.assertLessEqual(len(jsonl_files), 2)

    def test_grasp_failure_tracker_escalation_and_causes(self) -> None:
        init_logging(app_name="tracker_test", log_dir=self._tmpdir.name, console_level="WARNING", install_hooks=False, force_new_session=True)
        tr = GraspFailureTracker()

        r1 = tr.record_pick_outcome(
            target_body="target_item",
            target_shape="blue dumbbell",
            success=False,
            peak_cm=5.2,
            lift_cm=0.1,
            sc=1,
            sh=2,
            max_force_N=3.2,
            final_two_sided=False,
            final_opp_deg=45.0,
            lift_two_sided_frac=0.0,
            attempts_run=1,
            mass_kg=0.35,
            friction_mu=0.22,
            obj_z=0.04,
            plan_topology="fallback_top",
            plan_success=False,
            plan_sim_verified=False,
            shield_reasons=["ARM_EXCESS_CONTACT_FORCE"],
            sc_pairs=[("rh_palm", "link6", 2.4)],
            max_arm_track_err=0.30,
            descend_probe_xy_drift_cm=2.1,
            phase_summaries=[{"phase": "Lift", "ticks": 22}],
        )
        self.assertEqual(r1["anomaly_code"], "GRASP_EXECUTION_FAILED")
        self.assertEqual(r1["consecutive_failures"], 1)
        codes1 = {d["code"] for d in r1["diagnoses"]}
        for expected in (
            "FALLBACK_TOP_PLAN_USED",
            "PLAN_NOT_SIM_VERIFIED",
            "LOW_FRICTION_SURFACE",
            "HEAVY_OBJECT_MARGIN",
            "NO_TWO_SIDED_CONTACT",
            "MID_LIFT_SLIP_OR_DROP",
            "PRE_GRASP_KNOCK_DISPLACEMENT",
            "SHIELD_BACKOFF_TRIGGERED",
            "DANGEROUS_SELF_COLLISION",
            "HIGH_JOINT_TRACKING_ERROR",
        ):
            self.assertIn(expected, codes1)

        r2 = tr.record_pick_outcome(
            target_body="target_item",
            target_shape="blue dumbbell",
            success=False,
            peak_cm=0.0,
            lift_cm=0.0,
            sc=0,
            sh=0,
            max_force_N=0.0,
            final_two_sided=False,
            final_opp_deg=0.0,
            lift_two_sided_frac=0.0,
            attempts_run=1,
            mass_kg=0.35,
            friction_mu=0.22,
            obj_z=0.04,
            plan_topology="vf_side_wrap",
            plan_success=True,
            plan_sim_verified=False,
        )
        self.assertEqual(r2["anomaly_code"], "REPEATED_GRAB_FAILURE")
        self.assertEqual(r2["consecutive_failures"], 2)
        self.assertIn("ZERO_CONTACT_MISS", {d["code"] for d in r2["diagnoses"]})

        ok = tr.record_pick_outcome(
            target_body="target_item",
            target_shape="blue dumbbell",
            success=True,
            peak_cm=15.0,
            lift_cm=15.0,
            sc=0,
            sh=0,
            max_force_N=12.0,
            final_two_sided=True,
            final_opp_deg=165.0,
            lift_two_sided_frac=1.0,
            attempts_run=1,
            mass_kg=0.35,
            friction_mu=0.22,
            obj_z=0.19,
        )
        self.assertFalse(ok["failed"])
        self.assertEqual(ok["consecutive_failures"], 0)

    def test_end_to_end_repeated_grab_failure_logged_in_studio(self) -> None:
        mgr = init_logging(
            app_name="studio_diag",
            log_dir=self._tmpdir.name,
            console_level="WARNING",
            install_hooks=False,
            force_new_session=True,
        )
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            studio.spawn_scene(shape_choice="pen (thin lying)", seed=7, num_clutter=0)
            studio.analyze_grasps(
                grasp_engine="vector_field",
                vf_field_type="table_pinch",
                vf_solver="multi_seed_rank",
                verify_in_sim=False,
            )

            def _shift_pen_away() -> None:
                with studio.sim.data_lock:
                    bid = int(studio.sim.model.body(studio.target_body_name).id)
                    jadr = int(studio.sim.model.body_jntadr[bid])
                    qadr = int(studio.sim.model.jnt_qposadr[jadr])
                    studio.sim.data.qpos[qadr + 1] += 0.25
                    mujoco.mj_forward(studio.sim.model, studio.sim.data)
                    studio._planned_obj_pos = studio.sim.data.xpos[bid].copy()
                    studio._planned_obj_quat = studio.sim.data.xquat[bid].copy()

            _shift_pen_away()
            res1 = studio.execute_pick(
                "0",
                also_place=False,
                record_video=False,
                max_attempts=1,
                use_neural_reflex=True,
                log_hard_case=False,
            )
            self.assertEqual(res1["diagnostics"]["anomaly_code"], "GRASP_EXECUTION_FAILED")
            self.assertEqual(res1["diagnostics"]["consecutive_failures"], 1)
            self.assertTrue(res1["phase_summaries"])

            # Execute a second time on the same spawned target -> escalates to REPEATED_GRAB_FAILURE
            studio._reset_robot_and_settle_unlocked()
            res2 = studio.execute_pick(
                "0",
                also_place=False,
                record_video=False,
                max_attempts=1,
                use_neural_reflex=True,
                log_hard_case=False,
            )
            self.assertEqual(res2["diagnostics"]["anomaly_code"], "REPEATED_GRAB_FAILURE")
            self.assertEqual(res2["diagnostics"]["consecutive_failures"], 2)
            self.assertIn("ZERO_CONTACT_MISS", {d["code"] for d in res2["diagnostics"]["diagnoses"]})

            jsonl_recs = [json.loads(ln) for ln in mgr.jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            events = [r.get("event") for r in jsonl_recs]
            codes = [r.get("anomaly_code") for r in jsonl_recs]
            self.assertIn("spawn_scene", events)
            self.assertIn("phase_summary", events)
            self.assertIn("GRASP_EXECUTION_FAILED", codes)
            self.assertIn("REPEATED_GRAB_FAILURE", codes)
        finally:
            studio.close()

    def test_desktop_logs_tab_rendering_filtering_and_screenshot(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import PhysicsGraspDesktopWindow

        init_logging(
            app_name="desktop_logs_ui",
            log_dir=self._tmpdir.name,
            console_level="WARNING",
            install_hooks=False,
            force_new_session=True,
        )
        app = QApplication.instance() or QApplication([])
        studio = PhysicsGraspStudio(show_viewer=False)
        win = None
        try:
            init_st = studio.spawn_scene(shape_choice="sphere_small", seed=42, num_clutter=0)
            win = PhysicsGraspDesktopWindow(studio, init_st, start_timers=False)
            win.resize(1540, 920)
            self.assertEqual(win.tabs.count(), 6)
            self.assertTrue(hasattr(win, "txt_logs"))

            log_anomaly(
                "test.ui",
                "TEST_GRASP_WARN",
                "Simulated slip anomaly during tactile probe",
                severity="WARNING",
                hint="Inspect finger contact balance",
            )
            win._refresh_log_panel()
            plain = win.txt_logs.toPlainText()
            self.assertIn("TEST_GRASP_WARN", plain)
            self.assertIn("Anom: 1", win.lbl_log_counts.text())
            self.assertIn("(1)", win.tabs.tabText(win._logs_tab_idx))

            win.cmb_log_filter.setCurrentText("ANOMALY+")
            app.processEvents()
            self.assertIn("TEST_GRASP_WARN", win.txt_logs.toPlainText())
            self.assertNotIn("spawn_scene", win.txt_logs.toPlainText())

            win.cmb_log_filter.setCurrentText("ALL")
            win.tabs.setCurrentIndex(win._logs_tab_idx)
            win.viewport.refresh_frame(studio.render_live_viewport(960, 640))
            app.processEvents()

            shot_path = (
                "/home/anurag/.gemini/antigravity-cli/brain/670ed93b-6228-4d34-85d5-0043aad3b027/"
                "diagnostics_gui_tab.png"
            )
            self.assertTrue(win.grab().save(shot_path))
            self.assertTrue(os.path.isfile(shot_path))
        finally:
            if win is not None:
                win.close()
                app.processEvents()
            studio.close()


if __name__ == "__main__":
    unittest.main()
