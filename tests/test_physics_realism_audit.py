"""
Unit Tests for M0 Realistic Physics Friction & CPU/GPU Anti-Cheat Contact Audit.
"""

import os
import sys
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evolution.physics_audit import (
    DIGIT_NAMES,
    apply_shake_wrench_cpu,
    apply_shake_wrench_gpu,
    audit_contact_opposition_cpu,
    audit_contact_opposition_gpu,
    build_hand_geom_digit_map,
    build_shake_wrench_schedule,
)
from grabability.solvers import solve_field_gradient, solve_multi_seed_rank
from grabability.vector_fields import DEFAULT_XML_PATH, ShadowSkeletonHand, build_grabable_object
from teleop import SHADOW_ACT_LOWER, SHADOW_ACT_UPPER
from teleop.retargeting import apply_hand_18d_to_qpos
from training.procedural_grasp_planner import ProceduralGraspPlanner
from training.procedural_objects import ProceduralObjectGenerator


def _set_robot_pose(model: mujoco.MjModel, data: mujoco.MjData, arm_q: np.ndarray, hand_q18: np.ndarray) -> None:
    arm_qidx = [int(model.jnt_qposadr[int(model.joint(f"joint{i}").id)]) for i in range(1, 8)]
    hand_qidx = [int(model.jnt_qposadr[j]) for j in range(model.njnt) if (model.joint(j).name or "").startswith("rh_")]
    arm_act = [int(model.actuator(f"actuator{i}").id) for i in range(1, 8)]
    hand_act_names = [
        "rh_A_THJ5", "rh_A_THJ4", "rh_A_THJ3", "rh_A_THJ2", "rh_A_THJ1",
        "rh_A_FFJ4", "rh_A_FFJ3", "rh_A_FFJ0",
        "rh_A_MFJ4", "rh_A_MFJ3", "rh_A_MFJ0",
        "rh_A_RFJ4", "rh_A_RFJ3", "rh_A_RFJ0",
        "rh_A_LFJ5", "rh_A_LFJ4", "rh_A_LFJ3", "rh_A_LFJ0",
    ]
    hand_act = [int(model.actuator(n).id) for n in hand_act_names]
    data.qpos[arm_qidx] = arm_q
    data.qpos[hand_qidx] = 0.0
    apply_hand_18d_to_qpos(model, data, hand_q18)
    data.qvel[:] = 0.0
    data.ctrl[arm_act] = arm_q
    data.ctrl[hand_act] = hand_q18
    mujoco.mj_forward(model, data)


class TestPhysicsRealismAndAudit(unittest.TestCase):
    def test_realistic_friction_and_thumb_collision_mesh(self) -> None:
        tree = ET.parse(DEFAULT_XML_PATH)
        root = tree.getroot()
        thdistal = None
        for b in root.iter("body"):
            if b.get("name") == "rh_thdistal":
                thdistal = b
                break
        self.assertIsNotNone(thdistal)
        meshes = [g.get("mesh") for g in thdistal.findall("geom")]
        self.assertIn("th_distal_pst", meshes)
        self.assertNotIn("f_distal_pst", meshes)

        model = mujoco.MjModel.from_xml_path(DEFAULT_XML_PATH)
        th_gid = [
            g for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or "") == "rh_thdistal"
            and int(model.geom_contype[g]) > 0
        ][0]
        fr = model.geom_friction[th_gid]
        self.assertLessEqual(float(fr[0]), 1.15 + 1e-6)
        self.assertLessEqual(float(fr[1]), 0.006 + 1e-6)
        self.assertLessEqual(float(fr[2]), 0.0005 + 1e-6)

        gen = ProceduralObjectGenerator(rng_seed=7, wide_physics=True)
        pen = gen.generate_pen("pen_check")
        self.assertLessEqual(pen.friction[1], 0.004 + 1e-6)
        self.assertLessEqual(pen.friction[2], 0.0003 + 1e-6)
        for _ in range(10):
            _, samp_fr = gen.sample_physics(0.0001)
            self.assertLessEqual(samp_fr[1], 0.006 + 1e-6)
            self.assertLessEqual(samp_fr[2], 0.0005 + 1e-6)

    def test_single_finger_pen_lift_fails_audit_and_physics(self) -> None:
        obj = build_grabable_object("pen", seed=42, device=torch.device("cpu"))
        model = obj.model
        data = mujoco.MjData(model)
        data.qpos[:] = obj.data.qpos[:]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        planner = ProceduralGraspPlanner(model)
        pen_com = obj.com_world.cpu().numpy()
        topdown_rot = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        # Index extended downward onto pen; thumb and other digits tucked away
        hand_one_finger = np.array([
            -0.95, 0.15, 0.0, 0.0, 0.0,
            0.0, 0.70, 0.55,
            0.0, -0.25, 0.0,
            0.0, -0.25, 0.0,
            0.0, 0.0, -0.25, 0.0,
        ], dtype=np.float64)
        palm_above = pen_com + np.array([0.0, 0.06, 0.12], dtype=np.float64)
        arm_q_above, _, _, _, _ = planner.solve_oriented_grasp_ik(palm_above, topdown_rot)
        _set_robot_pose(model, data, arm_q_above, hand_one_finger)
        ff_site_id = int(model.site("rh_ff_tactile").id)
        ff_pos = data.site_xpos[ff_site_id].copy()
        palm_above = palm_above + np.array([pen_com[0] - ff_pos[0], pen_com[1] - ff_pos[1], 0.025], dtype=np.float64)
        arm_q_above, _, _, _, _ = planner.solve_oriented_grasp_ik(
            palm_above, topdown_rot, seed_qs=[arm_q_above, planner.FRANKA_HOME]
        )
        _set_robot_pose(model, data, arm_q_above, hand_one_finger)

        ff_pos2 = data.site_xpos[ff_site_id].copy()
        dz_press = float(pen_com[2] + 0.004 - ff_pos2[2])
        palm_press = palm_above + np.array([0.0, 0.0, dz_press - 0.003], dtype=np.float64)
        arm_q_press, _, _, _, _ = planner.solve_oriented_grasp_ik(
            palm_press, topdown_rot, seed_qs=[arm_q_above]
        )
        arm_act = [int(model.actuator(f"actuator{i}").id) for i in range(1, 8)]
        _, g2d = build_hand_geom_digit_map(model)

        init_pen_z = float(data.xpos[obj.target_bid, 2])
        # Press with single finger
        for k in range(80):
            alpha = min(1.0, (k + 1) / 40.0)
            data.ctrl[arm_act] = (1.0 - alpha) * arm_q_above + alpha * arm_q_press
            mujoco.mj_step(model, data)

        audit_press = audit_contact_opposition_cpu(model, data, obj.target_bid, g2d)
        self.assertFalse(audit_press.is_two_sided, f"1-finger press falsely marked 2-sided: {audit_press}")
        self.assertLessEqual(audit_press.n_active_digits, 1)

        # Lift straight up
        palm_lift = palm_press + np.array([0.0, 0.0, 0.12], dtype=np.float64)
        arm_q_lift, _, _, _, _ = planner.solve_oriented_grasp_ik(
            palm_lift, topdown_rot, seed_qs=[arm_q_press]
        )
        for k in range(120):
            alpha = min(1.0, (k + 1) / 60.0)
            data.ctrl[arm_act] = (1.0 - alpha) * arm_q_press + alpha * arm_q_lift
            mujoco.mj_step(model, data)

        audit_lift = audit_contact_opposition_cpu(model, data, obj.target_bid, g2d)
        lift_cm = (float(data.xpos[obj.target_bid, 2]) - init_pen_z) * 100.0
        self.assertFalse(audit_lift.is_two_sided)
        self.assertLess(lift_cm, 2.0, f"Single-finger friction cheat lifted pen by {lift_cm:.2f} cm!")

    def _run_two_sided_pinch_setup(
        self, object_name: str = "box_small", preset: str = "pinch_2_th_ff"
    ) -> tuple:
        """Builds an opposing two-sided squeeze state matching `verify_grasp_in_mujoco`."""
        obj = build_grabable_object(object_name, seed=42)
        skel = ShadowSkeletonHand(obj.model, device=obj.com_world.device)
        res = solve_multi_seed_rank(obj, skel, field_type="table_pinch", preset_name=preset, top_k=1)[0]
        fr = res.frames[-1]

        model = obj.model
        data = mujoco.MjData(model)
        data.qpos[:] = obj.data.qpos[:]
        planner = ProceduralGraspPlanner(model)
        arm_q, _, ok, _, _ = planner.solve_oriented_grasp_ik(fr.palm_pos, fr.palm_rot)
        self.assertTrue(ok)

        qh_arr = np.asarray(fr.q_hand, dtype=np.float64).copy()
        flex_joints = (3, 4, 6, 7, 9, 10, 12, 13, 16, 17)
        pre_delta = np.zeros(18, dtype=np.float64)
        squeeze_delta = np.zeros(18, dtype=np.float64)
        for j in flex_joints:
            if qh_arr[j] > 0.02:
                pre_delta[j] = -0.12
                squeeze_delta[j] = 0.34
        pre_delta[1] = -0.08
        squeeze_delta[0] = 0.14
        squeeze_delta[1] = 0.22
        squeeze_delta[3] = 0.26
        squeeze_delta[4] = 0.26
        q_pre_h = np.clip(qh_arr + pre_delta, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
        q_close_h = np.clip(qh_arr + squeeze_delta, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

        _set_robot_pose(model, data, arm_q, q_pre_h)

        hand_act_names = [
            "rh_A_THJ5", "rh_A_THJ4", "rh_A_THJ3", "rh_A_THJ2", "rh_A_THJ1",
            "rh_A_FFJ4", "rh_A_FFJ3", "rh_A_FFJ0",
            "rh_A_MFJ4", "rh_A_MFJ3", "rh_A_MFJ0",
            "rh_A_RFJ4", "rh_A_RFJ3", "rh_A_RFJ0",
            "rh_A_LFJ5", "rh_A_LFJ4", "rh_A_LFJ3", "rh_A_LFJ0",
        ]
        hand_act = [int(model.actuator(n).id) for n in hand_act_names]
        arm_act = [int(model.actuator(f"actuator{i}").id) for i in range(1, 8)]

        for t in range(1, 25):
            al = t / 24.0
            data.ctrl[arm_act] = arm_q
            data.ctrl[hand_act] = (1.0 - al) * q_pre_h + al * q_close_h
            for _ in range(8):
                mujoco.mj_step(model, data)

        return obj, model, data

    def test_two_sided_pinch_passes_opposition_audit(self) -> None:
        obj, model, data = self._run_two_sided_pinch_setup("box_small", "pinch_2_th_ff")
        _, g2d = build_hand_geom_digit_map(model)
        audit = audit_contact_opposition_cpu(model, data, obj.target_bid, g2d)
        self.assertTrue(audit.is_two_sided, f"Opposing pinch failed audit: {audit}")
        self.assertGreater(audit.total_contact_force_N, 0.5)
        self.assertGreaterEqual(audit.n_active_digits, 2)
        self.assertLessEqual(audit.min_normal_dot, -0.60)
        self.assertGreaterEqual(audit.opposition_angle_deg, 126.0)
        self.assertGreater(audit.force_balance_ratio, 0.15)

    def test_gpu_cpu_contact_audit_and_shake_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available for mujoco_warp test")
        import warp as wp
        import mujoco_warp as mjw

        obj, model, data_cpu = self._run_two_sided_pinch_setup("box_small", "pinch_2_th_ff")

        # Snapshot exact state into BOTH fresh CPU MjData and GPU mujoco_warp (W=2)
        data_cmp = mujoco.MjData(model)
        data_cmp.qpos[:] = data_cpu.qpos[:]
        data_cmp.qvel[:] = data_cpu.qvel[:]
        data_cmp.ctrl[:] = data_cpu.ctrl[:]
        mujoco.mj_forward(model, data_cmp)

        wp.config.quiet = True
        wp.init()
        W = 2
        mw = mjw.put_model(model)
        dw = mjw.make_data(model, nworld=W, naconmax=512, njmax=1024)
        for wid in range(W):
            wp.to_torch(dw.qpos)[wid].copy_(torch.tensor(data_cmp.qpos, dtype=torch.float32, device="cuda"))
            wp.to_torch(dw.qvel)[wid].copy_(torch.tensor(data_cmp.qvel, dtype=torch.float32, device="cuda"))
            wp.to_torch(dw.ctrl)[wid].copy_(torch.tensor(data_cmp.ctrl, dtype=torch.float32, device="cuda"))
        wp.to_torch(dw.xfrc_applied).zero_()
        mjw.forward(mw, dw)
        wp.synchronize()

        g2b_np, g2d_np = build_hand_geom_digit_map(model)
        g2b_t = torch.tensor(g2b_np, dtype=torch.int32, device="cuda")
        g2d_t = torch.tensor(g2d_np, dtype=torch.int32, device="cuda")

        # Verify pre-shake audit explicitly shows real non-zero 2-sided contact
        pre_cpu = audit_contact_opposition_cpu(model, data_cmp, obj.target_bid, g2d_np)
        self.assertTrue(pre_cpu.is_two_sided, f"Pre-shake pinch not 2-sided: {pre_cpu}")
        self.assertGreater(pre_cpu.total_contact_force_N, 0.5)

        # Run 6 identical steps WITH 3D shake wrench applied to target_bid
        sched = build_shake_wrench_schedule(obj_mass=obj.mass, n_shake_ticks=6, n_settle_ticks=2, force_mult=1.2)
        for tick in range(len(sched)):
            w6 = sched[tick]
            apply_shake_wrench_cpu(data_cmp, obj.target_bid, w6)
            apply_shake_wrench_gpu(dw, obj.target_bid, torch.tensor(w6, dtype=torch.float32, device="cuda"))
            mujoco.mj_step(model, data_cmp)
            mjw.step(mw, dw)
        wp.synchronize()

        cpu_audit = audit_contact_opposition_cpu(model, data_cmp, obj.target_bid, g2d_np)
        gpu_audit_nosync = audit_contact_opposition_gpu(
            dw, obj.target_bid, g2b_t, g2d_t, n_worlds=W, graph_safe=False
        )
        gpu_audit_safe = audit_contact_opposition_gpu(
            dw, obj.target_bid, g2b_t, g2d_t, n_worlds=W, graph_safe=True
        )
        wp.synchronize()

        self.assertTrue(cpu_audit.is_two_sided, f"Post-shake pinch lost 2-sided contact: {cpu_audit}")
        self.assertGreater(cpu_audit.total_contact_force_N, 0.5)
        self.assertEqual(cpu_audit.is_two_sided, bool(gpu_audit_nosync.is_two_sided[0].item()))
        self.assertEqual(cpu_audit.n_active_digits, int(gpu_audit_nosync.n_active_digits[0].item()))
        self.assertEqual(bool(gpu_audit_nosync.is_two_sided[0].item()), bool(gpu_audit_safe.is_two_sided[0].item()))
        gpu_min_dot = float(gpu_audit_nosync.min_normal_dot[0].item())
        self.assertLess(abs(cpu_audit.min_normal_dot - gpu_min_dot), 5e-3)
        self.assertLess(abs(gpu_min_dot - float(gpu_audit_safe.min_normal_dot[0].item())), 1e-6)

        gpu_f = gpu_audit_nosync.per_digit_forces_6d[0].detach().cpu().numpy()
        rel_f_err = float(np.max(np.abs(cpu_audit.per_digit_forces_6d - gpu_f))) / max(
            cpu_audit.total_contact_force_N, 1.0
        )
        self.assertLess(rel_f_err, 0.05, f"Per-digit force mismatch CPU={cpu_audit.per_digit_forces_6d} GPU={gpu_f}")

        pos_cpu = np.asarray(data_cmp.xpos[obj.target_bid], dtype=np.float32)
        pos_gpu = wp.to_torch(dw.xpos)[0, obj.target_bid].detach().cpu().numpy()
        self.assertLess(float(np.linalg.norm(pos_cpu - pos_gpu)), 2e-3)


if __name__ == "__main__":
    unittest.main()
