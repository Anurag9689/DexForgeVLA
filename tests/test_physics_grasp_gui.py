#!/usr/bin/env python3
"""
Automated headless verification for the interactive `PhysicsGraspStudio` GUI backend
and Gradio app builder (`physics_grasp_gui.py`).
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import unittest
from physics_grasp_gui import PhysicsGraspStudio, build_gradio_app
from tactile.object_surface_model import ObjectPhysicsModel


class TestPhysicsGraspGUI(unittest.TestCase):
    def test_studio_spawn_analyze_preview_and_execute_skills(self):
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            # 1. Spawn dumbbell + verify live physics/pose update + Gradio app construction
            init_state = studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
            self.assertEqual(init_state["overview"].shape, (480, 640, 3))
            self.assertEqual(init_state["wrist"].shape, (480, 640, 3))

            demo, css = build_gradio_app(studio, init_state)
            self.assertIsNotNone(demo)
            self.assertIn("gradio-container", css)

            upd = studio.update_object_live(
                obj_x=0.23,
                obj_y=0.01,
                pose_preset="Upright (0, 0, yaw)",
                roll_deg=0.0,
                pitch_deg=0.0,
                yaw_deg=30.0,
                override_physics=True,
                mass_kg=0.32,
                friction_mu=0.38,
            )
            self.assertAlmostEqual(upd["mass_kg"], 0.32, places=2)
            self.assertAlmostEqual(upd["friction_mu"], 0.38, places=2)
            om = ObjectPhysicsModel.from_mujoco(studio.sim.model, studio.sim.data, studio.target_body_name)
            self.assertAlmostEqual(om.mass, 0.32, places=2)

            # 2. Multi-candidate analysis (including precision_pinch override & 3D preview)
            an_pinch = studio.analyze_grasps(
                topology_filter="precision_pinch",
                verify_in_sim=False,
                top_k_verify=3,
                grip_override_enabled=True,
                grip_override_val=0.80,
            )
            self.assertGreaterEqual(len(an_pinch["plans"]), 1)
            self.assertAlmostEqual(an_pinch["plans"][0].grip_force_scale, 0.80, places=2)

            an_auto = studio.analyze_grasps(topology_filter="auto", verify_in_sim=True, top_k_verify=5)
            self.assertGreaterEqual(len(an_auto["plans"]), 1)
            ov_p, hd_p, wr_p, _ = studio.preview_grasp_candidate("0")
            self.assertEqual(ov_p.shape, (480, 640, 3))
            self.assertEqual(hd_p.shape, (480, 640, 3))
            self.assertEqual(wr_p.shape, (480, 640, 3))

            # 3. Execute Pick -> Place Held cleanly with H.264 video generation
            pick_res = studio.execute_pick("0", also_place=False)
            self.assertTrue(os.path.exists(pick_res["video"]))
            self.assertGreater(os.path.getsize(pick_res["video"]), 1000)
            self.assertEqual(pick_res["sc"], 0)
            self.assertGreaterEqual(pick_res["peak_cm"], 7.5)

            place_res = studio.execute_place_held(-0.125, 0.0, -0.05, 0.11)
            self.assertTrue(os.path.exists(place_res["video"]))
            self.assertEqual(place_res["sc"], 0)
            om_placed = ObjectPhysicsModel.from_mujoco(studio.sim.model, studio.sim.data, studio.target_body_name)
            bid_pl = int(studio.sim.model.body(studio.target_body_name).id)
            dadr_pl = int(studio.sim.model.jnt_dofadr[int(studio.sim.model.body_jntadr[bid_pl])])
            speed_pl = float(studio.sim.data.qvel[dadr_pl : dadr_pl + 3].dot(studio.sim.data.qvel[dadr_pl : dadr_pl + 3]) ** 0.5)
            self.assertLessEqual(float(om_placed.aabb_min[2]), -0.060 + 0.010)
            self.assertLess(speed_pl, 0.08)

            # 4. Mesh scene spawn + Anti-Tip Push with explicit flat_ridge posture override
            mesh_state = studio.spawn_scene(shape_choice="soda_can (mesh)", seed=10, num_clutter=0)
            self.assertEqual(studio.target_body_name, "soda_can")
            self.assertEqual(mesh_state["overview"].shape, (480, 640, 3))

            studio.spawn_scene(shape_choice="box_medium", seed=99, num_clutter=0)
            push_res = studio.execute_push(angle_deg=90.0, distance_m=0.09, posture_mode="flat_ridge")
            self.assertTrue(os.path.exists(push_res["video"]))
            self.assertEqual(push_res["sc"], 0)
            self.assertGreaterEqual(push_res["disp_cm"], 3.5)
        finally:
            studio.close()

    def test_no_objects_left_floating_in_air(self):
        import mujoco

        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            # 1. Mesh object (chips_packet) + clutter must both rest on tabletop at zero speed
            studio.spawn_scene(shape_choice="chips_packet (mesh)", seed=42, num_clutter=1)
            for bid, bname, _, dadr in studio._free_joint_bodies_unlocked():
                om = ObjectPhysicsModel.from_mujoco(studio.sim.model, studio.sim.data, bname, table_z=studio.table_z)
                lin_v = float(sum(float(v) ** 2 for v in studio.sim.data.qvel[dadr : dadr + 3]) ** 0.5)
                self.assertLessEqual(float(om.aabb_min[2]), studio.table_z + 0.004, f"{bname} floating: aabb_min[2]={om.aabb_min[2]}")
                self.assertLess(lin_v, 0.05, f"{bname} still moving: v={lin_v}")

            # 2. Tilted 3D drop settles cleanly onto tabletop with non-robot support contact
            studio.spawn_scene(shape_choice="box_medium", seed=42, num_clutter=0, pose_preset="Tilted (35, 25, yaw)")
            om_tilt = ObjectPhysicsModel.from_mujoco(studio.sim.model, studio.sim.data, studio.target_body_name, table_z=studio.table_z)
            bid_t = int(studio.sim.model.body(studio.target_body_name).id)
            dadr_t = int(studio.sim.model.jnt_dofadr[int(studio.sim.model.body_jntadr[bid_t])])
            lin_t = float(sum(float(v) ** 2 for v in studio.sim.data.qvel[dadr_t : dadr_t + 3]) ** 0.5)
            self.assertLessEqual(float(om_tilt.aabb_min[2]), studio.table_z + 0.004)
            self.assertLess(lin_t, 0.05)
            self.assertTrue(studio._body_has_contact_unlocked(bid_t, exclude_body_ids=studio.synth.robot_body_ids))

            # 3. Picking dumbbell high into the air then calling reset_robot_home drops & settles it on the table
            studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=0)
            pick_res = studio.execute_pick("0", also_place=False)
            self.assertGreaterEqual(pick_res["peak_cm"], 7.5)
            studio.reset_robot_home()
            om_drop = ObjectPhysicsModel.from_mujoco(studio.sim.model, studio.sim.data, studio.target_body_name, table_z=studio.table_z)
            bid_d = int(studio.sim.model.body(studio.target_body_name).id)
            dadr_d = int(studio.sim.model.jnt_dofadr[int(studio.sim.model.body_jntadr[bid_d])])
            lin_d = float(sum(float(v) ** 2 for v in studio.sim.data.qvel[dadr_d : dadr_d + 3]) ** 0.5)
            self.assertLessEqual(float(om_drop.aabb_min[2]), studio.table_z + 0.004)
            self.assertLess(lin_d, 0.05)
        finally:
            studio.close()

    def test_desktop_pyside6_studio_window_headless(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import mujoco
        import numpy as np
        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import PhysicsGraspDesktopWindow

        app = QApplication.instance() or QApplication([])
        studio = PhysicsGraspStudio(show_viewer=False)
        win = None
        try:
            init_state = studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
            win = PhysicsGraspDesktopWindow(studio, init_state, start_timers=False)
            win.resize(1440, 880)

            # 1. Verify HD viewport & PiP camera rendering
            hd = studio.render_live_viewport(960, 640)
            self.assertEqual(hd.shape, (640, 960, 3))
            self.assertGreater(float(hd.std()), 5.0)
            win.viewport.refresh_frame(hd)
            self.assertIsNotNone(win.viewport._qimage)
            self.assertGreaterEqual(win.viewport._qimage.width(), 480)
            self.assertGreaterEqual(win.viewport._qimage.height(), 320)

            wr_pip, hd_pip = studio.render_pip_views()
            self.assertEqual(wr_pip.shape, (240, 320, 3))
            self.assertEqual(hd_pip.shape, (216, 384, 3))

            # 2. Verify direct camera orbit / pan / zoom controls update MjvCamera
            az0 = float(studio.overview_cam.azimuth)
            el0 = float(studio.overview_cam.elevation)
            dist0 = float(studio.overview_cam.distance)
            look0 = studio.overview_cam.lookat.copy()

            studio.orbit_camera(40.0, -25.0, shift=False)
            studio.pan_camera(15.0, 10.0, shift=False)
            studio.zoom_camera(0.85)

            self.assertNotAlmostEqual(float(studio.overview_cam.azimuth), az0, places=2)
            self.assertNotAlmostEqual(float(studio.overview_cam.elevation), el0, places=2)
            self.assertLess(float(studio.overview_cam.distance), dist0)
            self.assertGreater(float(np.linalg.norm(studio.overview_cam.lookat - look0)), 1e-4)

            hd_moved = studio.render_live_viewport(960, 640)
            self.assertEqual(hd_moved.shape, (640, 960, 3))
            self.assertGreater(float(np.mean(np.abs(hd_moved.astype(np.float32) - hd.astype(np.float32)))), 0.5)

            # 3. Verify 3D MuJoCo visualization toggles (contacts, forces, CoM, X-ray, tactile sites)
            studio.set_vis_options(contacts=True, forces=True, com=True, transparent=True, tactile_sites=True)
            self.assertEqual(int(studio.vis_option.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTPOINT)]), 1)
            self.assertEqual(int(studio.vis_option.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTFORCE)]), 1)
            self.assertEqual(int(studio.vis_option.flags[int(mujoco.mjtVisFlag.mjVIS_COM)]), 1)
            self.assertEqual(int(studio.vis_option.flags[int(mujoco.mjtVisFlag.mjVIS_TRANSPARENT)]), 1)
            self.assertEqual(int(studio.vis_option.sitegroup[4]), 1)
            hd_vis = studio.render_live_viewport(960, 640)
            self.assertEqual(hd_vis.shape, (640, 960, 3))
            studio.set_vis_options(contacts=False, forces=False, com=False, transparent=False, tactile_sites=False)

            # 4. Populate ranked grasp candidates table -> verify preview mode toggle & exit_preview
            an = studio.analyze_grasps(topology_filter="auto", verify_in_sim=False, top_k_verify=3)
            self.assertTrue(studio.preview_active)
            win._populate_candidates_table(an)
            self.assertEqual(win.tbl_cands.rowCount(), len(an["plans"]))
            self.assertGreaterEqual(win.tbl_cands.rowCount(), 1)
            win._on_exit_preview()
            self.assertFalse(studio.preview_active)

            # 5. Regression guard: multiple viewport resizes + scene reload must not corrupt PiP FBOs
            for rw, rh in ((960, 640), (1120, 680), (1280, 720), (1392, 744)):
                hd_r = studio.render_live_viewport(rw, rh)
                self.assertEqual(hd_r.shape, (rh, rw, 3))
                wr_r, head_r = studio.render_pip_views()
                self.assertGreater(float(wr_r.std()), 5.0)
                self.assertGreater(float(head_r.std()), 5.0)
                self.assertLess(float(np.abs(np.diff(wr_r.astype(np.float32), axis=1)).mean()), 12.0)
                self.assertLess(float(np.abs(np.diff(head_r.astype(np.float32), axis=1)).mean()), 12.0)

            studio.spawn_scene(shape_choice="dumbbell", seed=43, num_clutter=1)
            hd_r2 = studio.render_live_viewport(1392, 744)
            self.assertEqual(hd_r2.shape, (744, 1392, 3))
            wr_r2, head_r2 = studio.render_pip_views()
            self.assertLess(float(np.abs(np.diff(wr_r2.astype(np.float32), axis=1)).mean()), 12.0)
            self.assertLess(float(np.abs(np.diff(head_r2.astype(np.float32), axis=1)).mean()), 12.0)

            # 6. Regression guard: no Py_None refcount underflow across 200 Qt repaint/pixmap updates
            import gc
            import sys

            gc.collect()
            r0 = sys.getrefcount(None)
            for _ in range(200):
                win.viewport.refresh_frame(hd_r2)
                win.viewport.repaint()
                win._set_pip_pixmap(win.lbl_wrist_pip, wr_r2)
                win._set_pip_pixmap(win.lbl_head_pip, head_r2)
                app.processEvents()
            gc.collect()
            r1 = sys.getrefcount(None)
            self.assertLessEqual(abs(r1 - r0), 5, f"Py_None refcount drifted by {r1 - r0}")
        finally:
            if win is not None:
                win.close()
                app.processEvents()
            studio.close()

    def test_realtime_pose_tracking_and_replan_after_displacement(self):
        import math
        import mujoco
        from scipy.spatial.transform import Rotation

        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            # 1. Plan on dumbbell at initial pose
            studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=0)
            studio.analyze_grasps(topology_filter="auto", verify_in_sim=True, top_k_verify=5)

            # 2. Directly displace & rotate dumbbell in MuJoCo qpos (bypassing analyze_grasps / update_object_live)
            with studio.sim.data_lock:
                bid = int(studio.sim.model.body(studio.target_body_name).id)
                jadr = int(studio.sim.model.body_jntadr[bid])
                qadr = int(studio.sim.model.jnt_qposadr[jadr])
                dadr = int(studio.sim.model.jnt_dofadr[jadr])
                q_xyzw = Rotation.from_euler("xyz", [0.0, 0.0, 105.0], degrees=True).as_quat()
                studio.sim.data.qpos[qadr : qadr + 3] = [0.21, 0.11, 0.08]
                studio.sim.data.qpos[qadr + 3 : qadr + 7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
                studio.sim.data.qvel[dadr : dadr + 6] = 0.0
                mujoco.mj_forward(studio.sim.model, studio.sim.data)
                studio._snap_free_body_to_surface_unlocked(studio.target_body_name, extra_clearance=0.001)
                studio._settle_all_free_bodies_unlocked(max_steps=200, min_steps=20, keep_robot_home=True)
                pos_err, rot_err = studio._pose_delta_from_plan_unlocked()

            live_pose = studio.get_live_target_pose()
            self.assertLess(abs(float(live_pose["x"]) - 0.21), 0.015)
            self.assertLess(abs(float(live_pose["y"]) - 0.11), 0.015)
            self.assertGreater(pos_err, 0.08)
            self.assertGreater(rot_err, 50.0)

            # 3. Execute pick directly without manual re-analyze -> auto-replans at live pose and lifts cleanly
            pick_res = studio.execute_pick("0", also_place=False)
            self.assertTrue(pick_res["replanned"])
            self.assertEqual(pick_res["sc"], 0)
            self.assertGreaterEqual(pick_res["peak_cm"], 7.5)

            # 4. Push box_medium (+Y ~8cm), then immediately pick -> auto-replans at post-push pose & lifts
            studio.spawn_scene(shape_choice="box_medium", seed=99, num_clutter=0)
            studio.analyze_grasps(topology_filter="auto", verify_in_sim=True, top_k_verify=3)
            push_res = studio.execute_push(angle_deg=90.0, distance_m=0.09, posture_mode="auto")
            self.assertGreaterEqual(push_res["disp_cm"], 3.5)

            pick_res2 = studio.execute_pick("0", also_place=False)
            self.assertTrue(pick_res2["replanned"])
            self.assertEqual(pick_res2["sc"], 0)
            self.assertGreaterEqual(pick_res2["peak_cm"], 7.5)
        finally:
            studio.close()

    def test_vector_field_engine_soda_can_side_hold_and_lying_cylinder(self):
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            # 1. Standing soda_can side-hold with Vector-Field engine + MuJoCo lift
            studio.spawn_scene(
                shape_choice="soda_can (mesh)",
                seed=42,
                num_clutter=0,
                pose_preset="Lying Sideways Y (0, 90, yaw)",
                yaw_deg=0.0,
            )
            om_soda = ObjectPhysicsModel.from_mujoco(studio.sim.model, studio.sim.data, studio.target_body_name, table_z=studio.table_z)
            self.assertGreater(float(om_soda.aabb_max[2] - studio.table_z), 0.085)

            an_soda = studio.analyze_grasps(
                grasp_engine="vector_field",
                vf_field_type="table_pinch",
                vf_solver="multi_seed_rank",
                vf_preset="envelop_spiral_wrap",
                verify_in_sim=True,
                top_k_verify=5,
            )
            self.assertGreaterEqual(len(an_soda["plans"]), 1)
            best_soda = an_soda["plans"][0]
            self.assertEqual(best_soda.vf_field_type, "table_pinch")
            self.assertIsNotNone(best_soda.grabability_metrics)
            self.assertGreaterEqual(best_soda.wrap_angle_deg, 120.0)

            pick_soda = studio.execute_pick("0", also_place=False, record_video=False)
            self.assertEqual(pick_soda["sc"], 0)
            self.assertGreaterEqual(pick_soda["peak_cm"], 7.0)

            # 2. Lying horizontal cylinder middle-shaft spiral wrap + MuJoCo lift
            studio.spawn_scene(
                shape_choice="cylinder_can",
                seed=42,
                num_clutter=0,
                pose_preset="Lying Sideways Y (0, 90, yaw)",
                yaw_deg=15.0,
            )
            om_cyl = ObjectPhysicsModel.from_mujoco(studio.sim.model, studio.sim.data, studio.target_body_name, table_z=studio.table_z)
            self.assertLess(float(om_cyl.aabb_max[2] - studio.table_z), 0.080)

            an_cyl = studio.analyze_grasps(
                grasp_engine="vector_field",
                vf_field_type="table_pinch",
                vf_solver="multi_seed_rank",
                vf_preset="auto",
                verify_in_sim=True,
                top_k_verify=5,
            )
            self.assertGreaterEqual(len(an_cyl["plans"]), 1)
            self.assertIsNotNone(an_cyl["plans"][0].grabability_metrics)
            pick_cyl = studio.execute_pick("0", also_place=False, record_video=False)
            self.assertEqual(pick_cyl["sc"], 0)
            self.assertGreaterEqual(pick_cyl["peak_cm"], 7.0)
        finally:
            studio.close()

    def test_vector_field_gui_controls_stepping_overlays_and_opacity(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import numpy as np
        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import PhysicsGraspDesktopWindow

        app = QApplication.instance() or QApplication([])
        studio = PhysicsGraspStudio(show_viewer=False)
        win = None
        try:
            init_state = studio.spawn_scene(shape_choice="cylinder_can", seed=42, num_clutter=0)
            win = PhysicsGraspDesktopWindow(studio, init_state, start_timers=False)
            win.resize(1520, 920)

            # 1. Verify VF option controls propagate to studio config
            win.cmb_vf_field.setCurrentText("blended_flux")
            win.cmb_vf_solver.setCurrentText("field_gradient")
            win.cmb_vf_preset.setCurrentText("envelop_spiral_wrap")
            win.sl_vf_lambda.set_value(0.034, emit=True)
            win.sl_vf_oppose.set_value(6.50, emit=True)
            win.sl_vf_loop.set_value(3.40, emit=True)
            self.assertEqual(studio.vf_cfg["vf_field_type"], "blended_flux")
            self.assertEqual(studio.vf_cfg["vf_solver"], "field_gradient")
            self.assertEqual(studio.vf_cfg["vf_preset"], "envelop_spiral_wrap")
            self.assertAlmostEqual(float(studio.vf_cfg["vf_decay_lambda"]), 0.034, places=3)
            self.assertAlmostEqual(float(studio.vf_cfg["vf_oppose_weight"]), 6.50, places=2)
            self.assertAlmostEqual(float(studio.vf_cfg["vf_spiral_loop_weight"]), 3.40, places=2)

            # Reset to clean multi_seed_rank + table_pinch for full solve & overlay test
            win.cmb_vf_field.setCurrentText("table_pinch")
            win.cmb_vf_solver.setCurrentText("multi_seed_rank")

            # 2. Step Next > BEFORE Analyze -> lazily seeds & takes incremental VF steps
            win._on_step_next()
            self.assertTrue(studio.preview_active)
            self.assertEqual(win.lbl_traj_frame.text(), "0/0")
            win._on_step_next()
            self.assertEqual(win.lbl_traj_frame.text(), "1/1")
            self.assertNotIn("VF Ready", win.lbl_vf_verdict.text())

            # 3. Full VF Analyze -> populates table, trajectory slider & 3D overlays
            an = studio.analyze_grasps(
                grasp_engine="vector_field",
                vf_field_type="table_pinch",
                vf_solver="multi_seed_rank",
                vf_preset="envelop_spiral_wrap",
                verify_in_sim=False,
            )
            win._populate_candidates_table(an)
            self.assertGreaterEqual(win.tbl_cands.rowCount(), 1)
            self.assertGreater(win.sl_traj_frame.maximum(), 1)
            self.assertIn("/", win.lbl_traj_frame.text())

            # Scrub backward, jump to frame 0, then trigger Virtual Lift Test
            max_idx = win.sl_traj_frame.maximum()
            win._on_step_prev()
            self.assertEqual(win.sl_traj_frame.value(), max_idx - 1)
            win._on_traj_slider_changed(0)
            self.assertEqual(win.sl_traj_frame.value(), 0)
            win._on_traj_slider_changed(max_idx)
            win._on_run_virtual_lift()
            self.assertNotIn("--", win.lbl_m_vf_score.text())

            # 4. Toggle all 6 VF 3D overlay flags OFF vs ON -> verify pixel difference in HD viewport
            for btn in (win.btn_vf_obj, win.btn_vf_shell, win.btn_vf_hand, win.btn_vf_halo, win.btn_vf_skel, win.btn_vf_col):
                btn.setChecked(False)
            img_off = studio.render_live_viewport(640, 480)
            for btn in (win.btn_vf_obj, win.btn_vf_shell, win.btn_vf_hand, win.btn_vf_halo, win.btn_vf_skel, win.btn_vf_col):
                btn.setChecked(True)
            img_on = studio.render_live_viewport(640, 480)
            delta_overlay = np.abs(img_on.astype(np.float32) - img_off.astype(np.float32))
            diff_overlay = float(np.mean(delta_overlay))
            max_overlay_diff = float(np.max(delta_overlay))
            self.assertGreater(diff_overlay, 0.25, f"VF 3D overlay toggles produced too little diff: {diff_overlay}")
            self.assertGreater(max_overlay_diff, 60.0, f"VF 3D overlay max pixel diff too small: {max_overlay_diff}")
            studio.focus_target_camera()
            for btn in (win.btn_vf_obj, win.btn_vf_shell, win.btn_vf_hand, win.btn_vf_halo, win.btn_vf_skel, win.btn_vf_col):
                btn.setChecked(False)
            img_off_focus = studio.render_live_viewport(640, 480)
            for btn in (win.btn_vf_obj, win.btn_vf_shell, win.btn_vf_hand, win.btn_vf_halo, win.btn_vf_skel, win.btn_vf_col):
                btn.setChecked(True)
            img_on_focus = studio.render_live_viewport(640, 480)
            diff_overlay_focused = float(np.mean(np.abs(img_on_focus.astype(np.float32) - img_off_focus.astype(np.float32))))
            self.assertGreater(
                diff_overlay_focused,
                1.0,
                f"Focused VF 3D overlay toggles produced too little diff: {diff_overlay_focused}",
            )

            # 5. Object opacity slider changes target alpha and rendered image
            win._on_exit_preview()
            for btn in (win.btn_vf_obj, win.btn_vf_shell, win.btn_vf_hand, win.btn_vf_halo, win.btn_vf_skel, win.btn_vf_col):
                btn.setChecked(False)
            studio.focus_target_camera()
            img_opaque = studio.render_live_viewport(640, 480)
            win.sl_obj_opacity.set_value(0.30, emit=True)
            self.assertAlmostEqual(float(studio.vf_cfg["obj_opacity"]), 0.30, places=2)
            img_alpha = studio.render_live_viewport(640, 480)
            abs_alpha = np.abs(img_alpha.astype(np.float32) - img_opaque.astype(np.float32))
            diff_alpha = float(np.mean(abs_alpha))
            max_alpha = float(np.max(abs_alpha))
            self.assertGreater(diff_alpha, 0.3, f"Object opacity change produced no visual change: {diff_alpha}")
            self.assertGreater(max_alpha, 20.0, f"Object opacity max diff too small: {max_alpha}")
            app.processEvents()
        finally:
            if win is not None:
                win.close()
                app.processEvents()
            studio.close()


if __name__ == "__main__":
    unittest.main()
