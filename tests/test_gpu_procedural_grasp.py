#!/usr/bin/env python3
"""
End-to-end verification tests for the GPU MuJoCo-Warp + PyTorch CUDA
differentiable procedural grasp & motion engine and desktop seed/style controls.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest

import mujoco
import numpy as np
import torch

from physics_grasp_desktop import PhysicsGraspDesktopWindow
from physics_grasp_gui import OBJECT_CHOICES, PhysicsGraspStudio
from tactile.gpu_object_sdf import GPUSceneSDF
from tactile.gpu_robot_kinematics import DIGIT_ACT_GROUPS, DIGIT_NAMES
from tactile.object_surface_model import ObjectPhysicsModel
from teleop.retargeting import apply_hand_18d_to_qpos


class TestGPUProceduralGrasp(unittest.TestCase):
    def test_mjwarp_install_and_parallel_verifier(self):
        import mujoco_warp as mjw  # noqa: F401
        import warp as wp

        self.assertTrue(wp.is_cuda_available())
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=0)
            synth = studio.synth
            self.assertIsNotNone(synth.warp_verifier._step_graph)

            with studio.sim.data_lock:
                snap = mujoco.MjData(studio.sim.model)
                snap.qpos[:] = studio.sim.data.qpos[:]
                snap.qvel[:] = studio.sim.data.qvel[:]
                snap.ctrl[:] = studio.sim.data.ctrl[:]
                mujoco.mj_forward(studio.sim.model, snap)
                bid = int(studio.sim.model.body(studio.target_body_name).id)
                obj_init_pos = snap.xpos[bid].copy()

            plan = synth.plan_pick(snap, studio.target_body_name, verify_in_sim=True, top_k_verify=4)
            obj_model = ObjectPhysicsModel.from_mujoco(studio.sim.model, snap, studio.target_body_name, table_z=synth.table_z)
            scene_sdf = GPUSceneSDF.from_mujoco(
                studio.sim.model, snap, obj_model, synth.robot_body_ids, table_z=synth.table_z, device=synth.gpu_device
            )
            payload = [
                {
                    "q_arm_pre": plan.q_arm_pre,
                    "q_arm_grasp": plan.q_arm_grasp,
                    "q_arm_lift": plan.q_arm_lift,
                    "q_hand_pre": plan.q_hand_pre,
                    "q_hand_grasp": plan.q_hand_grasp,
                }
                for _ in range(2)
            ]
            vres = synth.warp_verifier.verify_batch(
                snap, studio.target_body_name, payload, scene_sdf, obj_init_pos, scratch_data=synth._scratch
            )
            self.assertEqual(len(vres), 2)
            self.assertTrue(all(r.used_gpu_warp for r in vres))
            self.assertTrue(any(r.sim_verified for r in vres))
        finally:
            studio.close()

    def test_gpu_fk_and_sdf_exactness(self):
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            studio.spawn_scene(shape_choice="soda_can (mesh)", seed=10, num_clutter=1)
            synth = studio.synth
            kin = synth.robot_kin
            d = mujoco.MjData(studio.sim.model)
            d.qpos[:] = studio.sim.data.qpos[:]

            q_arms = np.array(
                [
                    synth.planner.FRANKA_HOME,
                    synth.planner.FRANKA_HOME + np.array([0.15, 0.22, -0.10, -0.18, 0.08, 0.12, -0.15]),
                ],
                dtype=np.float64,
            )
            q_hands = np.array(
                [
                    np.zeros(18, dtype=np.float64),
                    np.full(18, 0.25, dtype=np.float64),
                ],
                dtype=np.float64,
            )
            st = kin.forward_full(
                torch.tensor(q_arms, dtype=kin.dtype, device=kin.device),
                torch.tensor(q_hands, dtype=kin.dtype, device=kin.device),
            )
            gpu_palm = st.palm_pos.cpu().numpy()
            gpu_wc = st.wrist_cam_pos.cpu().numpy()
            gpu_anc = st.anchor_pos.cpu().numpy()
            anc_bids = [kin._hand_chain_mj[int(b)] for b in kin.anchor_hand_bidx.cpu().numpy()]
            anc_loc = kin.anchor_local_pos.cpu().numpy()

            for i in range(2):
                d.qpos[synth.arm_joint_ids] = q_arms[i]
                d.qpos[synth.hand_qpos_idx] = 0.0
                apply_hand_18d_to_qpos(studio.sim.model, d, q_hands[i])
                mujoco.mj_forward(studio.sim.model, d)

                cpu_palm = d.xpos[synth.palm_body_id]
                cpu_wc = d.xpos[kin.wrist_cam_body_id]
                cpu_anc = np.array(
                    [d.xpos[anc_bids[a]] + d.xmat[anc_bids[a]].reshape(3, 3) @ anc_loc[a] for a in range(len(anc_bids))]
                )

                anc_tol = 0.002 if i == 0 else 0.003
                self.assertLess(float(np.linalg.norm(gpu_palm[i] - cpu_palm)), 0.002)
                self.assertLess(float(np.linalg.norm(gpu_wc[i] - cpu_wc)), 0.002)
                self.assertLess(float(np.max(np.linalg.norm(gpu_anc[i] - cpu_anc, axis=-1))), anc_tol)

            obj_model = ObjectPhysicsModel.from_mujoco(
                studio.sim.model, studio.sim.data, studio.target_body_name, table_z=synth.table_z
            )
            scene_sdf = GPUSceneSDF.from_mujoco(
                studio.sim.model, studio.sim.data, obj_model, synth.robot_body_ids, table_z=synth.table_z, device=synth.gpu_device
            )
            bid = int(studio.sim.model.body(studio.target_body_name).id)
            obj_c = studio.sim.data.xpos[bid].copy()
            far_pts = torch.tensor(
                np.array([[obj_c + [0.0, 0.0, 0.25], obj_c + [0.40, 0.0, 0.30], [0.22, 0.0, synth.table_z + 0.05]]], dtype=np.float32),
                dtype=kin.dtype,
                device=kin.device,
            )
            obj_d, obj_n, _ = scene_sdf.object_sdf(far_pts)
            env_d = scene_sdf.env_sdf(far_pts)
            self.assertGreater(float(obj_d[0, 0].item()), 0.12)
            self.assertGreater(float(obj_d[0, 1].item()), 0.25)
            self.assertAlmostEqual(float(env_d[0, 2].item()), 0.05, delta=0.008)
            self.assertTrue(torch.all(torch.isfinite(obj_n)))
        finally:
            studio.close()

    def test_thin_lying_pen_2f_and_3f_pickup(self):
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            studio.spawn_scene(shape_choice="pen (thin lying)", seed=7, num_clutter=0)
            an_auto = studio.analyze_grasps(
                verify_in_sim=True, top_k_verify=5, grasp_seed=0, grip_style="auto", unused_posture="relaxed_extended"
            )
            p_auto = an_auto["plans"][0]
            self.assertLessEqual(len(p_auto.active_digits), 3)
            self.assertIn(p_auto.engagement_level, ("2f_pinch", "3f_tripod"))
            self.assertTrue(p_auto.sim_verified)
            self.assertGreaterEqual(p_auto.min_wrist_cam_clearance_m, 0.011)

            an_2f = studio.analyze_grasps(
                verify_in_sim=True, top_k_verify=5, grasp_seed=0, grip_style="2f_pinch", unused_posture="relaxed_extended"
            )
            self.assertEqual(len(an_2f["plans"][0].active_digits), 2)
            self.assertTrue(an_2f["plans"][0].sim_verified)

            an_3f = studio.analyze_grasps(
                verify_in_sim=True, top_k_verify=5, grasp_seed=0, grip_style="3f_tripod", unused_posture="relaxed_extended"
            )
            self.assertEqual(len(an_3f["plans"][0].active_digits), 3)
            self.assertTrue(any(p.sim_verified for p in an_3f["plans"][:3]))

            pick_res = studio.execute_pick(
                "0", also_place=False, record_video=False, grip_style="auto", grasp_seed=0
            )
            self.assertEqual(pick_res["sc"], 0)
            self.assertGreaterEqual(pick_res["peak_cm"], 6.5)

            # Distinct unused-finger postures when holding active pinch digits open in pre-shape
            posture_q = {}
            for post in ("relaxed_extended", "splayed_high", "tucked_curled"):
                an_p = studio.analyze_grasps(
                    verify_in_sim=False, grasp_seed=0, grip_style="2f_pinch", unused_posture=post
                )
                pl = an_p["plans"][0]
                unused_idx = [
                    j for d_i, name in enumerate(DIGIT_NAMES) if name not in pl.active_digits
                    for j in DIGIT_ACT_GROUPS[d_i]
                ]
                posture_q[post] = pl.q_hand_pre[unused_idx]
            self.assertGreater(float(np.linalg.norm(posture_q["relaxed_extended"] - posture_q["splayed_high"])), 0.35)
            self.assertGreater(float(np.linalg.norm(posture_q["relaxed_extended"] - posture_q["tucked_curled"])), 0.45)
            self.assertGreater(float(np.linalg.norm(posture_q["splayed_high"] - posture_q["tucked_curled"])), 0.45)
        finally:
            studio.close()

    def test_adaptive_escalation_and_seeded_diversity(self):
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            # Thin light pen uses 2F/3F precision
            studio.spawn_scene(shape_choice="pen (thin lying)", seed=7, num_clutter=0)
            p_light = studio.analyze_grasps(verify_in_sim=False, grasp_seed=0, grip_style="auto")["plans"][0]
            self.assertLessEqual(len(p_light.active_digits), 3)

            # Heavy slippery wide cylinder escalates to 4-5F / palm power
            studio.spawn_scene(
                shape_choice="cylinder_can", seed=11, num_clutter=0, override_physics=True, mass_kg=0.45, friction_mu=0.35
            )
            p_heavy = studio.analyze_grasps(verify_in_sim=False, grasp_seed=0, grip_style="auto")["plans"][0]
            self.assertGreaterEqual(len(p_heavy.active_digits), 4)
            self.assertIn(p_heavy.engagement_level, ("4f_5f_precision", "palm_power"))

            # Determinism: same seed reproduces identical plan; different seeds diversify
            studio.spawn_scene(shape_choice="pen (thin lying)", seed=7, num_clutter=0)
            p_s2_a = studio.analyze_grasps(verify_in_sim=False, grasp_seed=2, grip_style="auto")["plans"][0]
            p_s2_b = studio.analyze_grasps(verify_in_sim=False, grasp_seed=2, grip_style="auto")["plans"][0]
            self.assertEqual(p_s2_a.finger_subset, p_s2_b.finger_subset)
            self.assertEqual(p_s2_a.part_name, p_s2_b.part_name)
            self.assertTrue(np.allclose(p_s2_a.palm_pos, p_s2_b.palm_pos, atol=5e-4))

            seen_subsets = set()
            palm_positions = []
            for sd in range(4):
                plans_sd = studio.analyze_grasps(verify_in_sim=False, grasp_seed=sd, grip_style="auto")["plans"]
                for pl in plans_sd[:4]:
                    seen_subsets.add(pl.finger_subset)
                palm_positions.append(plans_sd[0].palm_pos.copy())
            self.assertGreaterEqual(len(seen_subsets), 2)
            max_delta = max(
                float(np.linalg.norm(palm_positions[i] - palm_positions[0])) for i in range(1, len(palm_positions))
            )
            self.assertGreater(max_delta, 1e-4)
        finally:
            studio.close()

    def test_strict_wrist_camera_and_arm_zero_collision(self):
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=2)
            with studio.sim.data_lock:
                snap = mujoco.MjData(studio.sim.model)
                snap.qpos[:] = studio.sim.data.qpos[:]
                snap.qvel[:] = studio.sim.data.qvel[:]
                snap.ctrl[:] = studio.sim.data.ctrl[:]
                mujoco.mj_forward(studio.sim.model, snap)

            plan = studio.synth.plan_pick(snap, studio.target_body_name, verify_in_sim=True, top_k_verify=5)
            self.assertIsNotNone(plan.arm_transit_waypoints)
            self.assertGreaterEqual(len(plan.arm_transit_waypoints), 5)

            obj_model = ObjectPhysicsModel.from_mujoco(studio.sim.model, snap, studio.target_body_name, table_z=studio.table_z)
            scene_sdf = GPUSceneSDF.from_mujoco(
                studio.sim.model, snap, obj_model, studio.synth.robot_body_ids, table_z=studio.table_z, device=studio.synth.gpu_device
            )
            audit_qs = list(plan.arm_transit_waypoints) + [plan.q_arm_pre, plan.q_arm_grasp, plan.q_arm_lift]
            d_chk = mujoco.MjData(studio.sim.model)
            for idx_q, qa in enumerate(audit_qs):
                d_chk.qpos[:] = snap.qpos[:]
                d_chk.qpos[studio.synth.arm_joint_ids] = qa
                d_chk.qpos[studio.synth.hand_qpos_idx] = 0.0
                qh = plan.q_hand_grasp if idx_q >= len(audit_qs) - 2 else plan.q_hand_pre
                apply_hand_18d_to_qpos(studio.sim.model, d_chk, qh)
                mujoco.mj_forward(studio.sim.model, d_chk)
                clrs = studio.synth.robot_kin.check_clearances_from_mjdata(d_chk, scene_sdf, include_hand_env=False)
                self.assertGreaterEqual(clrs["min_wrist_cam_clear_m"], 0.011)
                self.assertGreaterEqual(clrs["min_arm_clear_m"], 0.006)

            res = studio.execute_pick("0", also_place=False, record_video=False)
            self.assertEqual(res["sc"], 0)
            self.assertGreaterEqual(res["peak_cm"], 7.0)
        finally:
            studio.close()

    def test_desktop_seed_controls_and_auto_increment_toggle(self):
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        studio = PhysicsGraspStudio(show_viewer=False)
        win = None
        try:
            self.assertIn("pen (thin lying)", OBJECT_CHOICES)
            init_state = studio.spawn_scene(shape_choice="pen (thin lying)", seed=7, num_clutter=0)
            win = PhysicsGraspDesktopWindow(studio, init_state, start_timers=False)

            self.assertGreaterEqual(win.cmb_shape.findText("pen (thin lying)"), 0)
            self.assertEqual(win.cmb_grip_style.currentText(), "auto")
            self.assertEqual(win.cmb_unused_posture.currentText(), "relaxed_extended")
            self.assertEqual(win.spn_grasp_seed.value(), 0)
            self.assertFalse(win.btn_auto_inc_seed.isChecked())
            self.assertIn("Analyze", win.btn_auto_inc_seed.text())
            self.assertIn("Execute", win.btn_auto_inc_seed.text())

            # Default Auto +1 OFF keeps seed constant on repeated analyzes and executes
            self.assertEqual(win.consume_seed_for_analyze(), 0)
            self.assertEqual(win.consume_seed_for_execute(), 0)
            self.assertEqual(win.spn_grasp_seed.value(), 0)

            # Manual +1 Seed advances by 1
            win._on_next_grasp_seed()
            self.assertEqual(win.spn_grasp_seed.value(), 1)

            # Toggling Auto +1 ON advances seed after both analyze and execute
            win.btn_auto_inc_seed.setChecked(True)
            used_seed = win.consume_seed_for_analyze()
            self.assertEqual(used_seed, 1)
            self.assertEqual(win.spn_grasp_seed.value(), 2)
            exec_seed = win.consume_seed_for_execute()
            self.assertEqual(exec_seed, 2)
            self.assertEqual(win.spn_grasp_seed.value(), 3)

            an = studio.analyze_grasps(
                verify_in_sim=False, grasp_seed=0, grip_style="auto", unused_posture="relaxed_extended"
            )
            win._populate_candidates_table(an)
            self.assertEqual(win.tbl_cands.columnCount(), 9)
            self.assertEqual(win.tbl_cands.rowCount(), len(an["plans"]))
            self.assertTrue(len(win.tbl_cands.item(0, 1).text()) > 0)
            self.assertTrue(len(win.tbl_cands.item(0, 2).text()) > 0)
            self.assertIn("mm", win.tbl_cands.item(0, 6).text())

            # Seed change with replan_on_seed_change=True replans even when object has zero drift
            self.assertEqual(studio.ranked_plans[0].grasp_seed, 0)
            pick_res = studio.execute_pick(
                cand_choice="0",
                also_place=False,
                record_video=False,
                grasp_seed=1,
                verify_in_sim=False,
                replan_on_seed_change=True,
                log_hard_case=False,
            )
            self.assertTrue(pick_res["replanned"])
            self.assertEqual(studio.ranked_plans[0].grasp_seed, 1)
        finally:
            if win is not None:
                win.close()
                app.processEvents()
            studio.close()


if __name__ == "__main__":
    unittest.main()
