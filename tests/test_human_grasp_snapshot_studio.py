import os
import shutil
import tempfile
import threading
import time
import unittest

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import h5py
import numpy as np

from physics_grasp_desktop import PhysicsGraspDesktopWindow
from physics_grasp_gui import PhysicsGraspStudio
from PySide6.QtWidgets import QApplication
from tactile.human_grasp_snapshots import (
    ARCHETYPE_NAMES,
    DEFAULT_SNAPSHOT_DIR,
    HumanEigengraspModel,
    HumanGraspSnapshot,
    SnapshotLibrary,
    ensure_starter_archetypes,
    retarget_tracked_hand_to_snapshot_joints,
)
from tactile.keyframe_imitation_learner import KeyframeImitationLearner
from tactile.object_surface_model import ObjectPhysicsModel
from tactile.gpu_object_sdf import GPUSceneSDF
from teleop import SHADOW_ACT_LOWER, SHADOW_ACT_UPPER
from teleop.hand_tracker import SyntheticHandSource


SCREENSHOT_PATH = "/home/anurag/.gemini/antigravity-cli/brain/670ed93b-6228-4d34-85d5-0043aad3b027/desktop_snapshot_studio_1280x720.png"
KF_JOINTS_SCREENSHOT_PATH = "/home/anurag/.gemini/antigravity-cli/brain/670ed93b-6228-4d34-85d5-0043aad3b027/desktop_snap_keyframes_joints_1280x720.png"


class TestHumanEigengraspAndLibrary(unittest.TestCase):
    def test_eigengrasp_and_snapshot_library_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            created = ensure_starter_archetypes(tmp_dir)
            self.assertEqual(len(created), len(ARCHETYPE_NAMES))

            for arch in ARCHETYPE_NAMES:
                syns = HumanEigengraspModel.default_synergies(arch)
                qp, qg = HumanEigengraspModel.synergies_to_hand_18d(syns)
                self.assertEqual(qp.shape, (18,))
                self.assertEqual(qg.shape, (18,))
                self.assertTrue(np.all(qp >= SHADOW_ACT_LOWER - 1e-6))
                self.assertTrue(np.all(qp <= SHADOW_ACT_UPPER + 1e-6))
                self.assertTrue(np.all(qg >= SHADOW_ACT_LOWER - 1e-6))
                self.assertTrue(np.all(qg <= SHADOW_ACT_UPPER + 1e-6))
                # Pre-shape should be strictly more open than final flexion squeeze on FF/MF/TH
                self.assertLess(qp[6] + qp[7], qg[6] + qg[7] + 1e-4)

            custom = HumanGraspSnapshot(
                snapshot_id="custom_fork_test",
                name="Custom Fork Pinch",
                asset_id="usdcraft:ds_R082_04",
                shape_label="ds_R082_04 (rigid)",
                category="utensil",
                physics_type="rigid",
                grasp_archetype="tripod_pinch",
                obb_half=[0.08, 0.015, 0.005],
                q_hand_pre_18d=qp.tolist(),
                q_hand_grasp_18d=qg.tolist(),
                source="studio_slider",
                verified=True,
                verify_lift_cm=14.2,
            )
            saved_path = SnapshotLibrary.save_snapshot(custom, directory=tmp_dir)
            self.assertTrue(os.path.isfile(saved_path))
            loaded = SnapshotLibrary.load_snapshot("custom_fork_test", directory=tmp_dir)
            self.assertEqual(loaded.asset_id, "usdcraft:ds_R082_04")
            self.assertTrue(loaded.verified)

            matches = SnapshotLibrary.match_snapshots_for_object(
                asset_id="usdcraft:ds_R082_04",
                shape_label="ds_R082_04 (rigid)",
                physics_type="rigid",
                obb_half=[0.08, 0.015, 0.005],
                directory=tmp_dir,
                include_archetype_seeds=True,
            )
            self.assertGreater(len(matches), 0)
            top_snap, _, exact_flag = matches[0]
            self.assertEqual(top_snap.snapshot_id, "custom_fork_test")
            self.assertTrue(exact_flag)

            self.assertTrue(SnapshotLibrary.delete_snapshot("custom_fork_test", directory=tmp_dir))
            self.assertEqual(len(SnapshotLibrary.list_snapshots(tmp_dir)), len(ARCHETYPE_NAMES))


class TestHumanSnapshotStudioIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.studio = PhysicsGraspStudio(show_viewer=False)

    @classmethod
    def tearDownClass(cls):
        cls.studio.close()

    def test_synthetic_webcam_hand_freeze_and_surface_snap(self):
        self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=0)
        src = SyntheticHandSource()
        pkt = src.get_latest()
        self.assertIsNotNone(pkt.primary_hand)

        qp, qg, rt_diag = retarget_tracked_hand_to_snapshot_joints(pkt.primary_hand, aperture=0.45)
        self.assertEqual(qp.shape, (18,))
        self.assertEqual(qg.shape, (18,))
        self.assertIn("pinch_distance_m", rt_diag)

        fr_res = self.studio.freeze_webcam_hand_pose(
            pose=pkt.primary_hand,
            rel_xyz=[0.0, 0.0, 0.085],
            rel_rpy_deg=[0.0, 20.0, 0.0],
            aperture=0.45,
        )
        self.assertTrue(self.studio.preview_active)
        self.assertIn("preview_diag", fr_res)

        sn_res = self.studio.snap_human_snapshot_to_surface(
            rel_xyz=[0.0, 0.0, 0.085],
            rel_rpy_deg=[0.0, 20.0, 0.0],
            q_hand_grasp=fr_res["q_hand_grasp_18d"],
            aperture=0.45,
            active_digits=("TH", "FF", "MF", "RF", "LF"),
            engagement_level="palm_power",
        )
        self.assertGreaterEqual(int(sn_res["snap_diag"]["n_tips_in_contact"]), 1)
        self.assertGreater(float(sn_res["snap_diag"]["table_clear_mm"]), -1.0)

    def test_snapshot_test_pick_save_and_synthesizer_prior_seeding_and_demogen(self):
        tmp_snap_dir = tempfile.mkdtemp(prefix="snap_lib_")
        tmp_vla_dir = tempfile.mkdtemp(prefix="snap_demogen_")
        try:
            self.studio.spawn_scene(
                shape_choice="dumbbell",
                seed=42,
                num_clutter=0,
                obj_x=0.23,
                obj_y=0.0,
                yaw_deg=0.0,
            )
            st = self.studio.get_snapshot_state_for_archetype("power_wrap")
            sn = self.studio.snap_human_snapshot_to_surface(
                rel_xyz=st["rel_xyz"],
                rel_rpy_deg=st["rel_rpy_deg"],
                q_hand_grasp=st["q_hand_grasp_18d"],
                aperture=0.55,
                active_digits=st["active_digits"],
                engagement_level=st["engagement_level"],
            )
            save_res = self.studio.test_and_save_human_snapshot(
                name="Dumbbell Power Test",
                grasp_archetype="power_wrap",
                rel_xyz=sn["rel_xyz"],
                rel_rpy_deg=sn["rel_rpy_deg"],
                q_hand_pre=sn["q_hand_pre_18d"],
                q_hand_grasp=sn["q_hand_grasp_18d"],
                synergies=st["synergies"],
                active_digits=st["active_digits"],
                engagement_level=st["engagement_level"],
                source="studio_slider",
                run_physics_test=True,
                save=True,
                snapshot_dir=tmp_snap_dir,
            )
            snap_obj = save_res["snapshot"]
            self.assertTrue(os.path.isfile(save_res["filepath"]))
            self.assertIsNotNone(save_res["exec_res"])
            self.assertTrue(save_res["verified"], f"Expected snapshot pick verify to pass: {save_res['status']}")
            self.assertGreaterEqual(float(save_res["peak_cm"]), 6.0)

            # Layer 2 zero-shot snapshot-prior seeding at a new randomized pose
            self.studio.spawn_scene(
                shape_choice="dumbbell",
                seed=77,
                num_clutter=0,
                obj_x=0.26,
                obj_y=-0.07,
                yaw_deg=55.0,
            )
            with self.studio.sim.data_lock:
                self.studio._reset_robot_and_settle_unlocked()
            plans = self.studio.synth.plan_pick_candidates(
                self.studio.sim.data,
                self.studio.target_body_name,
                verify_in_sim=True,
                top_k_verify=5,
                asset_id="dumbbell",
                shape_label="dumbbell",
                physics_type="rigid",
                snapshot_dir=tmp_snap_dir,
            )
            self.assertTrue(
                any(str(p.topology).startswith(("human_snapshot:", "human_improv:", "human_keyframes:")) for p in plans),
                f"Expected human snapshot/improv candidate in {[p.topology for p in plans]}",
            )

            # Layer 3 DemoGen multiplier -> 28-DoF TinyTactVLA v2 HDF5 verification
            dg_res = self.studio.generate_demogen_vla_episodes(
                snapshot_id=snap_obj.snapshot_id,
                num_episodes=1,
                out_dir=tmp_vla_dir,
                num_clutter=0,
                expanded_workspace=False,
                seed=123,
                snapshot_dir=tmp_snap_dir,
            )
            self.assertEqual(int(dg_res["saved"]), 1, f"Expected 1 DemoGen episode: {dg_res}")
            h5_path = dg_res["files"][0]
            self.assertTrue(os.path.isfile(h5_path))
            with h5py.File(h5_path, "r") as f:
                self.assertEqual(f.attrs["schema_version"], "2.0_28d_hd_jpeg")
                self.assertEqual(f.attrs["source"], "demogen_human_snapshot")
                self.assertEqual(f.attrs["source_snapshot_id"], snap_obj.snapshot_id)
                q28 = f["observations/qpos_28d"]
                a28 = f["actions/action_28d"]
                self.assertEqual(q28.shape[1], 28)
                self.assertEqual(a28.shape, q28.shape)
                self.assertGreaterEqual(q28.shape[0], 20)
                hd_arr = cv2.imdecode(np.frombuffer(f["observations/head_rgb_jpeg"][0], dtype=np.uint8), cv2.IMREAD_COLOR)
                wr_arr = cv2.imdecode(np.frombuffer(f["observations/wrist_rgb_jpeg"][0], dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(hd_arr.shape, (720, 1280, 3))
                self.assertEqual(wr_arr.shape, (480, 640, 3))
        finally:
            shutil.rmtree(tmp_snap_dir, ignore_errors=True)
            shutil.rmtree(tmp_vla_dir, ignore_errors=True)

    def test_direct_25dof_joint_fk_ik_bidirectional_sync(self):
        self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=0)
        st = self.studio.get_snapshot_state_for_archetype("power_wrap")
        prev = self.studio.preview_human_snapshot(
            rel_xyz=st["rel_xyz"],
            rel_rpy_deg=st["rel_rpy_deg"],
            q_hand_pre=st["q_hand_pre_18d"],
            q_hand_grasp=st["q_hand_grasp_18d"],
            show_grasp_pose=True,
        )
        qa0 = np.asarray(prev["q_arm_7d"], dtype=np.float64)
        qg0 = np.asarray(prev["q_hand_grasp_18d"], dtype=np.float64)
        self.assertEqual(qa0.shape, (7,))
        self.assertEqual(qg0.shape, (18,))

        # Modify Arm J1 and Hand FFJ0 directly -> verify FK rel_xyz changes cleanly & bounds hold
        qa1 = qa0.copy()
        qa1[0] += 0.18
        qg1 = qg0.copy()
        qg1[7] = min(float(SHADOW_ACT_UPPER[7]), qg1[7] + 0.35)
        fk_res = self.studio.preview_joint_pose(qa1, qg1)
        self.assertNotAlmostEqual(float(fk_res["rel_xyz"][1]), float(st["rel_xyz"][1]), places=3)
        self.assertAlmostEqual(float(fk_res["q_arm_7d"][0]), float(qa1[0]), places=4)
        self.assertAlmostEqual(float(fk_res["q_hand_18d"][7]), float(qg1[7]), places=4)

    def test_n_keyframe_authoring_middle_ideal_grasp_and_execution(self):
        tmp_snap_dir = tempfile.mkdtemp(prefix="kf_snap_")
        try:
            self.studio.spawn_scene(
                shape_choice="dumbbell",
                seed=42,
                num_clutter=0,
                obj_x=0.23,
                obj_y=0.0,
                yaw_deg=0.0,
            )
            st = self.studio.get_snapshot_state_for_archetype("power_wrap")
            sn = self.studio.snap_human_snapshot_to_surface(
                rel_xyz=st["rel_xyz"],
                rel_rpy_deg=st["rel_rpy_deg"],
                q_hand_grasp=st["q_hand_grasp_18d"],
                aperture=0.55,
                active_digits=st["active_digits"],
                engagement_level=st["engagement_level"],
            )
            prev = sn["preview_diag"]
            kf_gen = self.studio.auto_generate_keyframes(
                rel_xyz=sn["rel_xyz"],
                rel_rpy_deg=sn["rel_rpy_deg"],
                q_arm_7d=prev["q_arm_7d"],
                q_hand_pre=sn["q_hand_pre_18d"],
                q_hand_grasp=sn["q_hand_grasp_18d"],
                n_keyframes=5,
            )
            self.assertEqual(len(kf_gen["keyframes"]), 5)
            self.assertEqual(int(kf_gen["grasp_keyframe_idx"]), 2)
            self.assertEqual(kf_gen["keyframes"][2]["role"], "grasp")

            res = self.studio.test_and_save_human_snapshot(
                name="Dumbbell 5-KF Ideal Wrap",
                grasp_archetype="power_wrap",
                rel_xyz=sn["rel_xyz"],
                rel_rpy_deg=sn["rel_rpy_deg"],
                q_hand_pre=sn["q_hand_pre_18d"],
                q_hand_grasp=sn["q_hand_grasp_18d"],
                synergies=st["synergies"],
                active_digits=st["active_digits"],
                engagement_level=st["engagement_level"],
                source="studio_keyframes",
                run_physics_test=True,
                save=True,
                snapshot_dir=tmp_snap_dir,
                keyframes=kf_gen["keyframes"],
                grasp_keyframe_idx=int(kf_gen["grasp_keyframe_idx"]),
                improv_level=0.0,
                q_arm_7d=prev["q_arm_7d"],
            )
            self.assertTrue(res["verified"], f"5-KF execution failed: {res['status']}")
            self.assertGreaterEqual(float(res["peak_cm"]), 6.0)
            self.assertEqual(int(res["exec_res"]["sc"]), 0)

            snap_loaded = SnapshotLibrary.load_snapshot(res["snapshot"].snapshot_id, directory=tmp_snap_dir)
            self.assertEqual(snap_loaded.schema_version, "2.0")
            self.assertEqual(len(snap_loaded.keyframes), 5)
            self.assertEqual(snap_loaded.grasp_keyframe_idx, 2)
            self.assertIn("grasp_width_m", snap_loaded.local_part_shape)
        finally:
            shutil.rmtree(tmp_snap_dir, ignore_errors=True)

    def test_improvisational_imitation_and_unseen_object_affordance_transfer(self):
        tmp_snap_dir = tempfile.mkdtemp(prefix="improv_unseen_")
        try:
            # 1. Teach a verified 5-KF grasp on Object A (dumbbell center bar)
            self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=0, obj_x=0.23, obj_y=0.0, yaw_deg=0.0)
            st = self.studio.get_snapshot_state_for_archetype("power_wrap")
            sn = self.studio.snap_human_snapshot_to_surface(
                rel_xyz=st["rel_xyz"],
                rel_rpy_deg=st["rel_rpy_deg"],
                q_hand_grasp=st["q_hand_grasp_18d"],
                aperture=0.55,
                active_digits=st["active_digits"],
                engagement_level=st["engagement_level"],
            )
            kf_gen = self.studio.auto_generate_keyframes(
                rel_xyz=sn["rel_xyz"],
                rel_rpy_deg=sn["rel_rpy_deg"],
                q_arm_7d=sn["preview_diag"]["q_arm_7d"],
                q_hand_pre=sn["q_hand_pre_18d"],
                q_hand_grasp=sn["q_hand_grasp_18d"],
                n_keyframes=5,
            )
            save_res = self.studio.test_and_save_human_snapshot(
                name="Dumbbell Bar Teaching",
                grasp_archetype="power_wrap",
                rel_xyz=sn["rel_xyz"],
                rel_rpy_deg=sn["rel_rpy_deg"],
                q_hand_pre=sn["q_hand_pre_18d"],
                q_hand_grasp=sn["q_hand_grasp_18d"],
                synergies=st["synergies"],
                active_digits=st["active_digits"],
                engagement_level=st["engagement_level"],
                source="studio_keyframes",
                run_physics_test=True,
                save=True,
                snapshot_dir=tmp_snap_dir,
                keyframes=kf_gen["keyframes"],
                grasp_keyframe_idx=int(kf_gen["grasp_keyframe_idx"]),
            )
            self.assertTrue(save_res["verified"])

            # 2. Spawn a completely unseen new Object B ("t_tool", never taught) with clutter
            self.studio.spawn_scene(shape_choice="t_tool", seed=55, num_clutter=1, obj_x=0.24, obj_y=0.02, yaw_deg=35.0)
            with self.studio.sim.data_lock:
                self.studio._reset_robot_and_settle_unlocked()
                obj_m = ObjectPhysicsModel.from_mujoco(
                    self.studio.sim.model, self.studio.sim.data, self.studio.target_body_name, table_z=self.studio.table_z
                )
                scene_sdf = GPUSceneSDF.from_mujoco(
                    self.studio.sim.model,
                    self.studio.sim.data,
                    obj_m,
                    self.studio.synth.robot_body_ids,
                    table_z=self.studio.table_z,
                    device=self.studio.synth.gpu_device,
                )

            priors = KeyframeImitationLearner.infer_taught_affordances_for_object(
                obj_model=obj_m,
                asset_id="t_tool",
                shape_label="t_tool",
                physics_type="rigid",
                table_z=self.studio.table_z,
                snapshot_dir=tmp_snap_dir,
                max_priors=3,
                include_archetype_seeds=False,
            )
            self.assertGreater(len(priors), 0, "Expected taught affordance insight transfer onto unseen t_tool")
            self.assertFalse(priors[0].exact_match)
            self.assertGreater(priors[0].similarity, 0.40)

            trajs = KeyframeImitationLearner.generate_improvisational_keyframe_trajectories(
                prior=priors[0],
                model=self.studio.sim.model,
                live_data=self.studio.sim.data,
                body_name=self.studio.target_body_name,
                obj_model=obj_m,
                scene_sdf=scene_sdf,
                robot_kin=self.studio.synth.robot_kin,
                table_z=self.studio.table_z,
                improv_level=0.45,
                n_variants=3,
                seed=7,
            )
            self.assertEqual(len(trajs), 3)
            self.assertEqual(float(trajs[0]["improv_used"]), 0.0)
            self.assertGreater(float(trajs[1]["improv_used"]), 0.1)
            p0 = trajs[0]["waypoints"][2]["palm_pos_w"]
            p1 = trajs[1]["waypoints"][2]["palm_pos_w"]
            self.assertGreater(float(np.linalg.norm(p0 - p1)), 1e-4, "Improvisation should vary grasp trajectory")

            plans = self.studio.synth.plan_pick_candidates(
                self.studio.sim.data,
                self.studio.target_body_name,
                verify_in_sim=True,
                top_k_verify=5,
                asset_id="t_tool",
                shape_label="t_tool",
                physics_type="rigid",
                snapshot_dir=tmp_snap_dir,
                improv_level=0.45,
            )
            self.assertTrue(
                any(str(p.topology).startswith(("human_snapshot:", "human_improv:")) for p in plans),
                f"Expected transferred imitation/improvised plan on unseen object in {[p.topology for p in plans]}",
            )
        finally:
            shutil.rmtree(tmp_snap_dir, ignore_errors=True)

    def test_desktop_snap_tab_layout_and_screenshot(self):
        init_state = self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
        win = PhysicsGraspDesktopWindow(self.studio, init_state, start_timers=False)
        try:
            win.resize(1280, 720)
            win.show()
            self.app.processEvents()

            self.assertEqual(win.tabs.count(), 6)
            self.assertGreater(win._logs_tab_idx, win._ab_tab_idx)
            self.assertGreater(win._ab_tab_idx, win._snap_tab_idx)

            spl = win.centralWidget().layout().itemAt(1).widget()
            left_panel = spl.widget(0).widget()
            self.assertLessEqual(left_panel.minimumSizeHint().width(), 340)
            self.assertLessEqual(win.minimumSizeHint().width(), 1120)

            # Switch to Snap tab, apply power_wrap, expand direct joints + generate 5 keyframes
            win.tabs.setCurrentIndex(win._snap_tab_idx)
            idx_pw = win.cmb_snap_archetype.findData("power_wrap")
            self.assertGreaterEqual(idx_pw, 0)
            win.cmb_snap_archetype.setCurrentIndex(idx_pw)
            win._on_snap_apply_archetype()
            win._on_snap_surface()
            win.btn_toggle_arm_joints.setChecked(True)
            win.btn_toggle_hand_joints.setChecked(True)
            win._on_kf_auto_generate()
            self.assertEqual(win.lst_keyframes.count(), 5)
            self.assertLessEqual(left_panel.minimumSizeHint().width(), 340)
            self.assertLessEqual(win.minimumSizeHint().width(), 1120)

            spl.widget(0).ensureWidgetVisible(win.btn_kf_play)
            self.app.processEvents()
            win._on_render_tick()
            self.app.processEvents()

            win.grab().save(SCREENSHOT_PATH)
            win.grab().save(KF_JOINTS_SCREENSHOT_PATH)
            self.assertTrue(os.path.isfile(SCREENSHOT_PATH))
            self.assertTrue(os.path.isfile(KF_JOINTS_SCREENSHOT_PATH))
        finally:
            win.close()
            self.app.processEvents()

    def test_cupcake_snapshot_clearance_fallback_and_speed_fn(self):
        cupcake_ids = [
            sid
            for sid in ("cupcake_pickup_09940", "cupcake_pickup_10865")
            if os.path.isfile(os.path.join(DEFAULT_SNAPSHOT_DIR, f"{sid}.json"))
        ]
        self.assertGreater(len(cupcake_ids), 0, "Expected saved cupcake snapshot JSONs")
        self.studio.spawn_scene(
            shape_choice="usdcraft:ds2_V0469_03",
            seed=42,
            num_clutter=1,
            obj_x=0.23,
            obj_y=-0.01,
            yaw_deg=20.0,
        )
        for sid in cupcake_ids:
            snap = SnapshotLibrary.load_snapshot(sid, DEFAULT_SNAPSHOT_DIR)
            for imp in (0.0, 0.35):
                res = self.studio.test_and_save_human_snapshot(
                    name=snap.name,
                    grasp_archetype=snap.grasp_archetype,
                    rel_xyz=snap.rel_xyz_ui,
                    rel_rpy_deg=snap.rel_rpy_deg_ui,
                    q_hand_pre=np.asarray(snap.q_hand_pre_18d),
                    q_hand_grasp=np.asarray(snap.q_hand_grasp_18d),
                    synergies=snap.synergies,
                    active_digits=snap.active_digits,
                    engagement_level=snap.engagement_level,
                    source=snap.source,
                    run_physics_test=False,
                    save=False,
                    keyframes=snap.keyframes,
                    grasp_keyframe_idx=snap.grasp_keyframe_idx,
                    improv_level=imp,
                )
                self.assertNotIn("Plan failed", str(res["status"]), f"{sid} imp={imp}: {res['status']}")
                self.assertTrue(bool(res["plan_diag"].get("ik_ok")))

        # Verify step_delay_fn is actively invoked during Test Pick execution
        snap0 = SnapshotLibrary.load_snapshot(cupcake_ids[-1], DEFAULT_SNAPSHOT_DIR)
        delay_calls = 0

        def _delay_probe() -> float:
            nonlocal delay_calls
            delay_calls += 1
            return 0.0

        exec_out = self.studio.test_and_save_human_snapshot(
            name=snap0.name,
            grasp_archetype=snap0.grasp_archetype,
            rel_xyz=snap0.rel_xyz_ui,
            rel_rpy_deg=snap0.rel_rpy_deg_ui,
            q_hand_pre=np.asarray(snap0.q_hand_pre_18d),
            q_hand_grasp=np.asarray(snap0.q_hand_grasp_18d),
            synergies=snap0.synergies,
            active_digits=snap0.active_digits,
            engagement_level=snap0.engagement_level,
            source=snap0.source,
            run_physics_test=True,
            save=False,
            keyframes=snap0.keyframes,
            grasp_keyframe_idx=snap0.grasp_keyframe_idx,
            improv_level=0.35,
            step_delay_fn=_delay_probe,
        )
        self.assertIsNotNone(exec_out["exec_res"])
        self.assertGreater(delay_calls, 10)

    def test_fast_preview_sdf_cache_nonblocking_render_and_desktop_test_pick(self):
        init_state = self.studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
        st = self.studio.get_snapshot_state_for_archetype("power_wrap")
        p1 = self.studio.preview_human_snapshot(
            rel_xyz=st["rel_xyz"],
            rel_rpy_deg=st["rel_rpy_deg"],
            q_hand_pre=st["q_hand_pre_18d"],
            q_hand_grasp=st["q_hand_grasp_18d"],
            active_digits=st["active_digits"],
            engagement_level=st["engagement_level"],
            fast_preview=True,
        )
        cache_id_1 = id(self.studio._preview_sdf_cache[2])
        self.assertIsNone(p1["hud"])
        p2 = self.studio.preview_joint_pose(
            q_arm_7d=p1["q_arm_7d"],
            q_hand_18d=st["q_hand_grasp_18d"],
            q_hand_pre=st["q_hand_pre_18d"],
            fast_preview=True,
        )
        cache_id_2 = id(self.studio._preview_sdf_cache[2])
        self.assertEqual(cache_id_1, cache_id_2)
        self.assertIsNone(p2["hud"])

        # Non-blocking render must return None immediately when _render_gate is held
        held = threading.Event()
        release = threading.Event()

        def _hold_gate():
            with self.studio._render_gate:
                held.set()
                release.wait(timeout=2.0)

        t_hold = threading.Thread(target=_hold_gate, daemon=True)
        t_hold.start()
        self.assertTrue(held.wait(timeout=1.0))
        try:
            t0 = time.perf_counter()
            skipped = self.studio.render_live_viewport(640, 480, non_blocking=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertIsNone(skipped)
            self.assertLess(dt_ms, 80.0)
        finally:
            release.set()
            t_hold.join(timeout=1.0)

        # Desktop Test Pick must respawn at configured pose, obey Speed dropdown, and finish without _sync_after_action crash
        win = PhysicsGraspDesktopWindow(self.studio, init_state, start_timers=False)
        try:
            win.resize(1280, 720)
            win.show()
            self.app.processEvents()
            idx_max = win.cmb_speed.findText("Max")
            if idx_max >= 0:
                win.cmb_speed.setCurrentIndex(idx_max)
            self.assertEqual(win._step_delay_for_speed(), 0.0)
            win.sl_x.set_value(0.245, emit=True)
            win.tabs.setCurrentIndex(win._snap_tab_idx)
            idx_pw = win.cmb_snap_archetype.findData("power_wrap")
            win.cmb_snap_archetype.setCurrentIndex(idx_pw)
            win._on_snap_apply_archetype()
            win._on_snap_surface()
            win._on_snap_test_pick()

            t_wait = time.perf_counter()
            while win._worker is not None and (time.perf_counter() - t_wait) < 40.0:
                self.app.processEvents()
                time.sleep(0.02)
            self.app.processEvents()
            self.assertIsNone(win._worker)
            self.assertAlmostEqual(win.sl_x.value(), 0.245, places=3)
            self.assertNotIn("Error:", win.lbl_status.text())
            self.assertTrue(
                ("VERIFIED" in win.lbl_snap_status.text()) or ("TESTED" in win.lbl_snap_status.text()),
                f"Unexpected Test Pick status: {win.lbl_snap_status.text()}",
            )
        finally:
            win.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
