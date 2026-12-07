#!/usr/bin/env python3
"""Tests for the 3-Era Evolution Showcase, Checkpoint Switcher, and Live 3D A/B Comparator."""

import os
import time
import unittest

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from physics_grasp_gui import (
    DEFAULT_EGGROLL_CKPT,
    PhysicsGraspStudio,
    canonical_to_object_choice,
    discover_neural_checkpoints,
    load_three_era_benchmarks,
    load_video_frames_rgb,
)


ARTIFACT_DIR = "/home/anurag/.gemini/antigravity-cli/brain/670ed93b-6228-4d34-85d5-0043aad3b027"


class TestABCompareDesktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.studio = PhysicsGraspStudio(show_viewer=False)
        cls.init_state = cls.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.studio.close()

    def test_discovery_benchmarks_and_video_loader(self) -> None:
        t0 = time.perf_counter()
        ckpts = discover_neural_checkpoints()
        dt = time.perf_counter() - t0
        self.assertLess(dt, 0.5)
        ids = [c["id"] for c in ckpts]
        self.assertIn("open_loop", ids)
        self.assertIn("m4_l4_v5_gen220", ids)
        self.assertTrue(ckpts[0]["is_open_loop"])

        self.assertEqual(canonical_to_object_choice("pen"), "pen (thin lying)")
        self.assertEqual(canonical_to_object_choice("soda_can"), "soda_can (mesh)")
        self.assertEqual(canonical_to_object_choice("chips_packet"), "chips_packet (mesh)")

        bm = load_three_era_benchmarks()
        self.assertTrue(bm["has_benchmarks"])
        self.assertEqual(len(bm["eras"]), 4)
        self.assertEqual(len(bm["skills"]), 4)
        self.assertEqual(len(bm["objects"]), 17)
        self.assertEqual(sum(1 for o in bm["objects"] if o["is_bottleneck"]), 8)
        self.assertGreaterEqual(len(bm["videos"]), 5)

        vid_path = bm["videos"][0]["path"]
        frames, fps = load_video_frames_rgb(vid_path, max_frames=30, target_width=320)
        self.assertGreaterEqual(len(frames), 5)
        self.assertGreater(fps, 1.0)
        self.assertEqual(frames[0].ndim, 3)
        self.assertEqual(frames[0].shape[2], 3)

    def test_snapshot_restore_and_live_ab_pick_and_push(self) -> None:
        # 1. Dumbbell Pick A/B (Open-Loop vs Active v5 Gen220)
        self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
        snap = self.studio.snapshot_scene_state()
        qpos_orig = snap["qpos"].copy()
        self.studio.sim.data.qpos[:] = 0.0
        self.studio.restore_scene_state(snap)
        self.assertTrue(np.allclose(self.studio.sim.data.qpos, qpos_orig, atol=1e-6))

        ab_pick = self.studio.run_ab_comparison(
            skill="pick",
            before_ckpt=None,
            after_ckpt=DEFAULT_EGGROLL_CKPT,
            before_label="Open-Loop",
            after_label="v5 Gen220",
            capture_replay_frames=True,
        )
        TestABCompareDesktop._last_ab_pick = ab_pick
        self.assertFalse(ab_pick["cancelled"])
        self.assertFalse(ab_pick["before"]["neural_reflex_used"])
        self.assertTrue(ab_pick["after"]["neural_reflex_used"])
        self.assertEqual(ab_pick["before"]["sc"], 0)
        self.assertEqual(ab_pick["after"]["sc"], 0)
        self.assertGreaterEqual(len(ab_pick["before"]["frames"]), 5)
        self.assertGreaterEqual(len(ab_pick["after"]["frames"]), 5)

        # Ensure initial snapshot & neural status were restored cleanly
        self.assertTrue(np.allclose(self.studio.sim.data.qpos, qpos_orig, atol=1e-5))
        self.assertTrue(self.studio.neural_reflex_enabled)

        # 2. Box Medium Push A/B
        self.studio.spawn_scene(shape_choice="box_medium", seed=99, num_clutter=0)
        ab_push = self.studio.run_ab_comparison(
            skill="push",
            before_ckpt=None,
            after_ckpt=DEFAULT_EGGROLL_CKPT,
            before_label="Open-Loop",
            after_label="v5 Gen220",
            angle_deg=90.0,
            distance_m=0.09,
            capture_replay_frames=True,
        )
        self.assertFalse(ab_push["cancelled"])
        self.assertGreaterEqual(ab_push["before"]["disp_cm"], 3.0)
        self.assertGreaterEqual(ab_push["after"]["disp_cm"], 3.0)
        self.assertEqual(ab_push["before"]["sc"], 0)
        self.assertEqual(ab_push["after"]["sc"], 0)

    def test_desktop_ui_checkpoint_switcher_ab_tab_and_dialogs(self) -> None:
        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import (
            PhysicsGraspDesktopWindow,
            SideBySideReplayDialog,
            VideoPreviewDialog,
        )

        # Reset back to clean dumbbell scene
        init_st = self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
        app = QApplication.instance() or QApplication([])
        win = PhysicsGraspDesktopWindow(self.studio, init_st, start_timers=False)
        win.resize(1580, 940)
        win.viewport.refresh_frame(self.studio.render_live_viewport(960, 640))

        # Check header brain pill & checkpoint switcher
        self.assertIn("ON", win.lbl_brain_pill.text())
        self.assertGreaterEqual(win.cmb_brain_ckpt.count(), 2)

        win.cmb_brain_ckpt.setCurrentIndex(0)  # Open-Loop
        app.processEvents()
        self.assertFalse(self.studio.neural_reflex_enabled)
        self.assertFalse(win.chk_neural_reflex.isChecked())
        self.assertIn("Open-Loop", win.lbl_brain_pill.text())

        win.cmb_brain_ckpt.setCurrentIndex(1)  # Promoted active v5 Gen220
        app.processEvents()
        self.assertTrue(self.studio.neural_reflex_enabled)
        self.assertTrue(win.chk_neural_reflex.isChecked())
        self.assertIn("ON", win.lbl_brain_pill.text())

        # Check Before vs After tab + 17-object filter + logs tab index preserved
        win.tabs.setCurrentIndex(win._ab_tab_idx)
        self.assertGreater(win._logs_tab_idx, win._ab_tab_idx)
        self.assertEqual(win.tbl_era_objs.rowCount(), 17)

        win.cmb_obj_filter.setCurrentText("Bottleneck 8 Objects")
        self.assertEqual(win.tbl_era_objs.rowCount(), 8)
        win.cmb_obj_filter.setCurrentText("Non-Bottleneck 9 Objects")
        self.assertEqual(win.tbl_era_objs.rowCount(), 9)
        win.cmb_obj_filter.setCurrentText("All 17 Objects")
        self.assertEqual(win.tbl_era_objs.rowCount(), 17)

        # Ensure we have an A/B result to populate UI + open side-by-side replay
        ab_res = getattr(TestABCompareDesktop, "_last_ab_pick", None)
        if ab_res is None:
            ab_res = self.studio.run_ab_comparison(
                skill="pick",
                before_ckpt=None,
                after_ckpt=DEFAULT_EGGROLL_CKPT,
                before_label="Open-Loop",
                after_label="v5 Gen220",
                capture_replay_frames=True,
            )
        win._apply_ab_result_ui(ab_res)
        self.assertTrue(win.btn_open_ab_replay.isEnabled())
        self.assertNotEqual(win.tbl_ab_metrics.item(0, 1).text(), "--")
        self.assertNotEqual(win.tbl_ab_metrics.item(0, 2).text(), "--")

        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        win.show()
        app.processEvents()
        tab_png = os.path.join(ARTIFACT_DIR, "desktop_ab_compare_tab.png")
        win.grab().save(tab_png)
        self.assertTrue(os.path.isfile(tab_png))

        dlg = SideBySideReplayDialog(ab_res, parent=win)
        dlg.show()
        if dlg._total > 1:
            dlg._show_frame(int(dlg._total * 0.72))
        app.processEvents()
        replay_png = os.path.join(ARTIFACT_DIR, "desktop_ab_replay_dialog.png")
        dlg.grab().save(replay_png)
        self.assertTrue(os.path.isfile(replay_png))
        dlg.close()

        v_data = win.cmb_era1_video.itemData(0)
        if isinstance(v_data, dict) and os.path.isfile(str(v_data.get("path", ""))):
            vdlg = VideoPreviewDialog(str(v_data["path"]), title=str(v_data["label"]), parent=win)
            self.assertGreaterEqual(len(vdlg._frames), 5)
            vdlg.close()

        win.close()


if __name__ == "__main__":
    unittest.main()
