#!/usr/bin/env python3
"""
End-to-End Verification Suite for Active 3-DOF 1280x720 Head Camera & TinyTactVLA v2 (28-DoF).
Also captures headless desktop screenshot -> `desktop_active_head_cam.png` in artifacts.
"""

import math
import os
import sys
import tempfile
import unittest

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import h5py
import mujoco
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from mujoco_interface import MuJoCoInterface
from tactile.head_camera_controller import (
    ActiveHeadCameraController,
    compute_arm_framing_diagnostics,
    compute_hand_focus_point,
    compute_look_at_angles,
    project_world_point_to_head_uv,
)
from teleop import HEAD_CAM_ACT_LOWER, HEAD_CAM_ACT_UPPER, HEAD_CAM_RESOLUTION
from tinytact_vla import (
    MotionWeightedFSQ_LAM,
    MuJoCoTactile28DDataset,
    TinyTactVLA,
    TinyTactVLAConfig,
)
from tinytact_vla.datasets import MixedCoTrainingDataset, SyntheticVideoClipDataset
from tinytact_vla.train_lam import train_lam

ARTIFACT_SCREENSHOT_PATH = (
    "/home/anurag/.gemini/antigravity-cli/brain/670ed93b-6228-4d34-85d5-0043aad3b027/desktop_active_head_cam.png"
)


class TestActiveHeadCameraAndVLA(unittest.TestCase):
    def test_01_xml_gimbal_kinematics_and_neutral_pose(self):
        xml_path = os.path.join(ROOT_DIR, "franka_shadow_scene.xml")
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
        self.assertEqual(int(model.nu), 28)
        cam_id = int(model.camera("head_camera").id)
        self.assertEqual(tuple(int(x) for x in model.cam_resolution[cam_id]), HEAD_CAM_RESOLUTION)

        pan_id = int(model.joint("head_pan_z").qposadr[0])
        tilt_id = int(model.joint("head_tilt_y").qposadr[0])
        roll_id = int(model.joint("head_roll_x").qposadr[0])

        # Neutral q_head=[0,0,0] optical axis
        data.qpos[pan_id] = 0.0
        data.qpos[tilt_id] = 0.0
        data.qpos[roll_id] = 0.0
        mujoco.mj_forward(model, data)
        cmat0 = data.cam_xmat[cam_id].reshape(3, 3).copy()
        fwd0 = -cmat0[:, 2]
        np.testing.assert_allclose(fwd0, np.array([0.3847, 0.0, -0.923]), atol=0.002)

        # Pan sweep keeps world horizon level (right_z == 0)
        for p in (-0.8, 0.5, 1.0):
            data.qpos[pan_id] = p
            mujoco.mj_forward(model, data)
            cmat_p = data.cam_xmat[cam_id].reshape(3, 3)
            self.assertAlmostEqual(float(cmat_p[2, 0]), 0.0, places=4)

        # Roll sweep keeps optical axis invariant
        data.qpos[pan_id] = 0.0
        data.qpos[roll_id] = 0.25
        mujoco.mj_forward(model, data)
        fwd_r = -data.cam_xmat[cam_id].reshape(3, 3)[:, 2]
        np.testing.assert_allclose(fwd_r, fwd0, atol=1e-4)

    def test_02_mujoco_interface_dual_res_rgb_depth_parity(self):
        sim = MuJoCoInterface(xml_path=os.path.join(ROOT_DIR, "franka_shadow_scene.xml"), enable_renderer=True)
        try:
            self.assertTrue(sim.has_head_gimbal)
            self.assertEqual(len(sim.all_actuator_ids_28d), 28)

            h_rgb = sim.get_camera_image("head_camera", blocking=True)
            w_rgb = sim.get_camera_image("wrist_camera", blocking=True)
            h_dep = sim.get_camera_depth("head_camera", blocking=True)
            w_dep = sim.get_camera_depth("wrist_camera", blocking=True)

            self.assertEqual(h_rgb.shape, (720, 1280, 3))
            self.assertEqual(h_dep.shape, (720, 1280))
            self.assertEqual(w_rgb.shape, (480, 640, 3))
            self.assertEqual(w_dep.shape, (480, 640))

            ref = mujoco.Renderer(sim.model, height=720, width=1280)
            ref.enable_depth_rendering()
            ref.update_scene(sim.data, camera="head_camera")
            ref_dep = ref.render()
            ref_dep[ref_dep > 2.0] = 0.0
            self.assertLess(float(np.max(np.abs(h_dep - ref_dep))), 1e-3)

            q28, dq28 = sim.get_full_28d_state()
            self.assertEqual(q28.shape, (28,))
            self.assertEqual(dq28.shape, (28,))

            sim.reset_to_home()
            hq, _ = sim.get_head_camera_state()
            np.testing.assert_allclose(hq, np.zeros(3), atol=1e-5)
        finally:
            sim.close()

    def test_03_active_head_camera_controller_and_blend(self):
        sim = MuJoCoInterface(xml_path=os.path.join(ROOT_DIR, "franka_shadow_scene.xml"), enable_renderer=False)
        try:
            # Verify look-at accuracy < 2.5% across workspace
            for tgt in ([0.25, 0.25, 0.08], [0.25, -0.25, 0.08], [0.20, 0.0, 0.50]):
                with sim.data_lock:
                    ang = compute_look_at_angles(sim.model, sim.data, tgt)
                    sim.set_head_camera_target(ang)
                for _ in range(400):
                    with sim.data_lock:
                        sim.step()
                with sim.data_lock:
                    u, v, _, vis = project_world_point_to_head_uv(sim.model, sim.data, tgt)
                self.assertTrue(vis)
                self.assertLess(float(math.hypot(u - 0.5, v - 0.5)), 0.025)

            # Verify 85% -> 100% distance blend
            with sim.data_lock:
                _, w_far = compute_hand_focus_point(sim.model, sim.data, np.array([1.5, 0.0, 0.0]), carrying=False)
                self.assertAlmostEqual(w_far, 0.85, places=3)
                _, w_carry = compute_hand_focus_point(sim.model, sim.data, np.array([1.5, 0.0, 0.0]), carrying=True)
                self.assertAlmostEqual(w_carry, 1.0, places=3)

            # Verify perturbed gaze re-acquisition by ActiveHeadCameraController
            ctrl = ActiveHeadCameraController()
            rng = np.random.default_rng(123)
            q_pert = ctrl.sample_perturbed_initial_gaze(rng)
            with sim.data_lock:
                sim.data.qpos[sim.head_joint_ids] = q_pert
                sim.data.ctrl[sim.head_actuator_ids] = q_pert
                mujoco.mj_forward(sim.model, sim.data)
            ctrl.reset(q_pert)

            for _ in range(60):
                with sim.data_lock:
                    cmd = ctrl.compute_action(sim.model, sim.data, target_obj_pos=[0.23, 0.05, 0.05], dt=0.04)
                    sim.set_head_camera_target(cmd)
                for _ in range(20):
                    with sim.data_lock:
                        sim.step()

            with sim.data_lock:
                diag = compute_arm_framing_diagnostics(sim.model, sim.data, target_obj_pos=[0.23, 0.05, 0.05])
            self.assertTrue(diag["hand_visible"])
            self.assertLess(float(diag["focus_center_err"]), 0.05)
            self.assertGreaterEqual(float(diag["arm_visible_fraction"]), 0.70)
        finally:
            sim.close()

    def test_04_studio_desktop_head_gimbal_controls_and_screenshot(self):
        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import PhysicsGraspDesktopWindow
        from physics_grasp_gui import PhysicsGraspStudio

        app = QApplication.instance() or QApplication([])
        studio = PhysicsGraspStudio(show_viewer=False)
        win = None
        try:
            init_state = studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
            win = PhysicsGraspDesktopWindow(studio, init_state, start_timers=False)
            win.resize(1580, 940)

            wr_pip, hd_pip = studio.render_pip_views()
            self.assertEqual(wr_pip.shape, (240, 320, 3))
            self.assertEqual(hd_pip.shape, (216, 384, 3))

            # Verify Head [6] preset & manual gimbal sliders
            win._set_camera_preset("head")
            self.assertEqual(studio.viewport_camera_mode, "head_camera")
            st_man = studio.set_head_gimbal_manual(20.0, -10.0, 5.0, immediate=True, disable_auto=True)
            self.assertFalse(st_man["auto_track"])
            self.assertAlmostEqual(float(st_man["qpos_deg"][0]), 20.0, delta=0.5)

            # Restore auto-track & center on hand, switch to Head [6], paint viewport + PiPs, capture screenshot
            st_ctr = studio.set_head_auto_track(True)
            self.assertTrue(st_ctr["auto_track"])
            self.assertTrue(st_ctr["hand_visible"])
            win._sync_head_camera_ui(st_ctr)

            w, h = win.viewport.desired_render_size()
            hd_main = studio.render_live_viewport(max(w, 960), max(h, 540))
            wr_p, hd_p = studio.render_pip_views()
            win.viewport.set_mode_badge("HEAD CAMERA (1280x720 3-DOF)", "#38bdf8")
            win.viewport.refresh_frame(hd_main)
            win._set_pip_pixmap(win.lbl_wrist_pip, wr_p)
            win._set_pip_pixmap(win.lbl_head_pip, hd_p)
            win.show()
            app.processEvents()
            win.repaint()
            app.processEvents()

            os.makedirs(os.path.dirname(ARTIFACT_SCREENSHOT_PATH), exist_ok=True)
            pix = win.grab()
            saved_ok = pix.save(ARTIFACT_SCREENSHOT_PATH, "PNG")
            self.assertTrue(saved_ok)
            self.assertGreater(os.path.getsize(ARTIFACT_SCREENSHOT_PATH), 10_000)

            win._set_camera_preset("isometric")
            self.assertEqual(studio.viewport_camera_mode, "free")
        finally:
            if win is not None:
                win.close()
                app.processEvents()
            studio.close()

    def test_05_collector_28d_jpeg_and_dataset_loader(self):
        from physics_grasp_gui import PhysicsGraspStudio
        from tactile.studio_vla_collector import collect_studio_vla_episode, save_studio_vla_episode

        studio = PhysicsGraspStudio(show_viewer=False)
        rng = np.random.default_rng(7)
        ep = None
        try:
            for i in range(4):
                cand = collect_studio_vla_episode(
                    studio=studio,
                    rng=rng,
                    skill="pick_lift",
                    shape_choice="dumbbell",
                    seed=100 + i,
                    num_clutter=0,
                    perturb_init_gaze_prob=1.0,
                )
                if cand["success"]:
                    ep = cand
                    break
        finally:
            studio.close()

        self.assertIsNotNone(ep)
        assert ep is not None
        self.assertTrue(ep["success"])

        with tempfile.TemporaryDirectory() as tmp:
            h5p = os.path.join(tmp, "episode_0000.h5")
            save_studio_vla_episode(ep, h5p)
            with h5py.File(h5p, "r") as f:
                self.assertEqual(str(f.attrs["schema_version"]), "2.0_28d_hd_jpeg")
                h_dec = cv2.imdecode(f["observations/head_rgb_jpeg"][0], cv2.IMREAD_COLOR)
                w_dec = cv2.imdecode(f["observations/wrist_rgb_jpeg"][0], cv2.IMREAD_COLOR)
                self.assertEqual(h_dec.shape, (720, 1280, 3))
                self.assertEqual(w_dec.shape, (480, 640, 3))

            ds = MuJoCoTactile28DDataset([tmp], lam_stride=3)
            self.assertGreater(len(ds), 0)
            s = ds[0]
            self.assertEqual(tuple(s["rgb_curr"].shape), (3, 224, 392))
            self.assertEqual(tuple(s["head_fovea_rgb"].shape), (3, 224, 224))
            self.assertEqual(tuple(s["wrist_rgb"].shape), (3, 224, 224))
            self.assertEqual(tuple(s["qpos_28d"].shape), (28,))
            self.assertEqual(tuple(s["action_chunk_28d"].shape), (16, 28))
            self.assertEqual(tuple(s["hand_uv_norm"].shape), (2,))
            self.assertEqual(tuple(s["obj_uv_norm"].shape), (2,))
            self.assertEqual(tuple(s["gaze_visibility"].shape), (2,))
            self.assertTrue(bool(s["has_gaze_labels"].item()))

            # Test LAM training on mixed synthetic + 28D dataset
            cfg = TinyTactVLAConfig(action_dim=28, vision_pretrained=False, language_backend="local_hash")
            mixed = MixedCoTrainingDataset(
                SyntheticVideoClipDataset(num_samples=8, img_size=224),
                mujoco_ds=ds,
                mujoco_ratio=0.5,
                epoch_length=8,
                target_img_hw=cfg.head_global_size,
                action_dim=28,
            )
            lam_hist = train_lam(cfg, mixed, steps=2, batch_size=2, lr=3e-4, save_path=os.path.join(tmp, "lam.pt"))
            self.assertEqual(len(lam_hist["loss"]), 2)
            self.assertTrue(all(np.isfinite(lam_hist["loss"])))

    def test_06_tinytact_vla_v2_28d_amp_and_vram_budget(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = TinyTactVLAConfig(action_dim=28, vision_pretrained=False, language_backend="local_hash")
        pol = TinyTactVLA(cfg).to(dev)
        pcounts = pol.count_parameters()
        self.assertLess(pcounts["trainable"], 45_000_000)

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        b = 8
        out = pol.compute_loss(
            head_rgb=torch.rand(b, 3, 224, 392, device=dev),
            lang_input=["pick up dumbbell"] * b,
            wrist_rgb=torch.rand(b, 3, 224, 224, device=dev),
            qpos_28d=torch.zeros(b, 28, device=dev),
            action_chunk_28d=torch.zeros(b, 16, 28, device=dev),
            head_fovea_rgb=torch.rand(b, 3, 224, 224, device=dev),
            hand_uv_norm=torch.full((b, 2), 0.5, device=dev),
            obj_uv_norm=torch.full((b, 2), 0.45, device=dev),
            gaze_visibility=torch.ones(b, 2, device=dev),
            has_gaze_labels=torch.ones(b, dtype=torch.bool, device=dev),
        )
        out["loss"].backward()
        if dev.type == "cuda":
            peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
            self.assertLess(peak_gb, 3.2)


if __name__ == "__main__":
    unittest.main()
