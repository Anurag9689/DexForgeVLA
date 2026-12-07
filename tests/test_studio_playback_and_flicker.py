#!/usr/bin/env python3
"""Regression tests for MuJoCo headlight flicker, direct-execute home start, slow-mo pacing, and 3D Execution Replay."""

import os
import threading
import unittest

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from physics_grasp_gui import PhysicsGraspStudio


ARTIFACT_DIR = "/home/anurag/.gemini/antigravity-cli/brain/670ed93b-6228-4d34-85d5-0043aad3b027"


class TestStudioPlaybackAndFlicker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.studio = PhysicsGraspStudio(show_viewer=False)
        cls.init_state = cls.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.studio.close()

    def test_headlight_lighting_no_flicker_across_cameras(self) -> None:
        self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
        ov0 = self.studio.render_live_viewport(960, 640)
        mean0 = float(ov0.mean())
        for _ in range(5):
            wr, hd = self.studio.render_pip_views()
            self.assertEqual(wr.shape, (240, 320, 3))
            self.assertEqual(hd.shape, (216, 384, 3))
            ov_i = self.studio.render_live_viewport(960, 640)
            max_diff = int(np.abs(ov_i.astype(np.int32) - ov0.astype(np.int32)).max())
            mean_diff = abs(float(ov_i.mean()) - mean0)
            self.assertLessEqual(max_diff, 2, f"Lighting flicker detected: max_diff={max_diff}")
            self.assertLess(mean_diff, 0.05, f"Mean brightness shifted: {mean_diff}")

    def test_direct_execute_starts_at_home_no_preview_jump_and_replay_scrubs(self) -> None:
        self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
        self.assertEqual(len(self.studio.ranked_plans), 0)

        seen_events = []
        home_q = self.studio.synth.planner.FRANKA_HOME.copy()

        def _on_frame(t: dict) -> None:
            if t.get("_refresh_only"):
                return
            arm_err = float(
                np.max(np.abs(self.studio.sim.data.qpos[self.studio.sim.arm_joint_ids] - home_q))
            )
            seen_events.append(
                {
                    "phase": str(t.get("phase", "")),
                    "preview_active": bool(self.studio.preview_active),
                    "arm_err": arm_err,
                }
            )

        res = self.studio.execute_pick(
            cand_choice="0",
            also_place=False,
            record_video=False,
            on_frame=_on_frame,
            log_hard_case=False,
        )
        TestStudioPlaybackAndFlicker._last_pick_res = res

        self.assertGreaterEqual(len(seen_events), 10)
        # Never flash scratch preview while executing or auto-replanning
        self.assertFalse(any(ev["preview_active"] for ev in seen_events))
        # First telemetry emission must be from Reset Home before Transit PreGrasp
        non_replan = [ev for ev in seen_events if "Replanning" not in ev["phase"]]
        self.assertEqual(non_replan[0]["phase"], "Reset Home")
        self.assertLess(non_replan[0]["arm_err"], 0.02)

        info = self.studio.get_exec_replay_info()
        self.assertTrue(info["available"])
        self.assertGreaterEqual(info["total_frames"], 40)

        # Replay frame 0 equals Reset Home and fractional scrubbing never mutates sim.data.qpos
        live_q_before = self.studio.sim.data.qpos.copy()
        r0 = self.studio.set_exec_replay_frame(0.0)
        self.assertTrue(r0["active"])
        replay_arm0 = self.studio._replay_data.qpos[self.studio.sim.arm_joint_ids]
        self.assertTrue(np.allclose(replay_arm0, home_q, atol=1e-3))

        r_mid = self.studio.set_exec_replay_frame(min(12.5, float(info["total_frames"] - 1)))
        self.assertTrue(self.studio.replay_active)
        self.assertFalse(self.studio.preview_active)
        self.assertAlmostEqual(r_mid["frame_pos"], min(12.5, float(info["total_frames"] - 1)), places=3)
        self.assertTrue(np.allclose(self.studio.sim.data.qpos, live_q_before, atol=1e-7))

        # Rendering while replay_active shows the replay state without errors
        img_rep = self.studio.render_live_viewport(640, 480)
        self.assertEqual(img_rep.shape, (480, 640, 3))
        self.assertGreater(int(img_rep.std()), 5)

        self.studio.exit_exec_replay()
        self.assertFalse(self.studio.replay_active)

    def test_pick_and_place_and_push_record_full_replay(self) -> None:
        self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=0)
        self.studio.execute_pick(cand_choice="0", also_place=True, record_video=False, log_hard_case=False)
        info_pp = self.studio.get_exec_replay_info()
        self.assertTrue(info_pp["available"])
        phases_pp = {str((f.get("telem") or {}).get("phase", "")) for f in self.studio._exec_replay_frames}
        self.assertIn("Reset Home", phases_pp)
        self.assertIn("Lift", phases_pp)
        self.assertIn("Carry to Target", phases_pp)
        self.assertIn("Retreat", phases_pp)

        self.studio.spawn_scene(shape_choice="box_medium", seed=99, num_clutter=0)
        push_res = self.studio.execute_push(
            angle_deg=90.0, distance_m=0.09, posture_mode="auto", record_video=False, log_hard_case=False
        )
        self.assertGreaterEqual(float(push_res["disp_cm"]), 3.0)
        info_push = self.studio.get_exec_replay_info()
        self.assertTrue(info_push["available"])
        phases_push = {str((f.get("telem") or {}).get("phase", "")) for f in self.studio._exec_replay_frames}
        self.assertIn("Reset Home", phases_push)
        self.assertIn("Push Along CoM (1/2)", phases_push)

    def test_substepped_slow_motion_emits_refreshes_and_cancels(self) -> None:
        self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=0)
        self.studio.analyze_grasps(verify_in_sim=False)
        cancel_ev = threading.Event()
        refresh_cnt = 0
        telem_cnt = 0

        def _cb(t: dict) -> None:
            nonlocal refresh_cnt, telem_cnt
            if t.get("_refresh_only"):
                refresh_cnt += 1
            else:
                telem_cnt += 1
            if refresh_cnt >= 6 and telem_cnt >= 2:
                cancel_ev.set()

        res = self.studio.execute_pick(
            cand_choice="0",
            record_video=False,
            on_frame=_cb,
            cancel_event=cancel_ev,
            step_delay_s=0.045,
            log_hard_case=False,
        )
        self.assertTrue(res["cancelled"])
        self.assertGreaterEqual(refresh_cnt, 6)

    def test_desktop_slow_speeds_and_replay_bar_ui_and_screenshot(self) -> None:
        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import EXEC_SPEED_CHOICES, PhysicsGraspDesktopWindow

        init_st = self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
        app = QApplication.instance() or QApplication([])
        win = PhysicsGraspDesktopWindow(self.studio, init_st, start_timers=False)
        win.resize(1580, 940)

        # Verify 10 slow-motion options between 0.05x and 0.50x inclusive
        expected_slow = [
            "0.05x", "0.10x", "0.15x", "0.20x", "0.25x",
            "0.30x", "0.35x", "0.40x", "0.45x", "0.50x",
        ]
        items = [win.cmb_speed.itemText(i) for i in range(win.cmb_speed.count())]
        self.assertEqual(items[:10], expected_slow)
        self.assertEqual(items, EXEC_SPEED_CHOICES)

        win.cmb_speed.setCurrentText("0.05x")
        self.assertAlmostEqual(win._step_delay_for_speed(), 0.40, places=3)
        win.cmb_speed.setCurrentText("0.50x")
        self.assertAlmostEqual(win._step_delay_for_speed(), 0.04, places=3)
        win.cmb_speed.setCurrentText("1x")
        self.assertAlmostEqual(win._step_delay_for_speed(), 0.02, places=3)
        win.cmb_speed.setCurrentText("Max")
        self.assertEqual(win._step_delay_for_speed(), 0.0)

        # Initially no recorded execution replay yet
        self.assertFalse(win.btn_replay_exec.isEnabled())
        self.assertFalse(win.replay_bar.isVisible())

        # Execute pick, then open replay bar and scrub partway through
        self.studio.execute_pick(cand_choice="0", also_place=False, record_video=False, log_hard_case=False)
        win._sync_exec_replay_ui()
        self.assertTrue(win.btn_replay_exec.isEnabled())

        win._on_replay_last_exec()
        win.btn_replay_play.setChecked(False)  # pause headless timer cleanly after entering Replay
        info = self.studio.get_exec_replay_info()
        win._step_exec_replay(min(36, max(1, info["total_frames"] // 2)))
        win.show()
        win.viewport.refresh_frame(self.studio.render_live_viewport(960, 640))
        app.processEvents()

        self.assertTrue(self.studio.replay_active)
        self.assertTrue(win.replay_bar.isVisible())
        self.assertIn("EXECUTION REPLAY", win.viewport._mode_text)

        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        shot_path = os.path.join(ARTIFACT_DIR, "desktop_exec_replay_bar.png")
        self.assertTrue(win.grab().save(shot_path))
        self.assertTrue(os.path.isfile(shot_path))

        # Exit replay cleanly via Esc / Exit handler
        win._stop_exec_replay(exit_mode=True)
        self.assertFalse(self.studio.replay_active)
        self.assertFalse(win.replay_bar.isVisible())
        win.close()


if __name__ == "__main__":
    unittest.main()
