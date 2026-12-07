"""
Unit Tests for the Opposing Vector-Field Grabability Engine & Shadow Hand Skeleton.
"""

import os
import sys
import unittest

import mujoco
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from grabability.energy_and_closure import (
    simulate_virtual_lift_and_shake,
    verify_grasp_in_mujoco,
)
from grabability.open3d_sandbox import ZUpTurntableCamera
from grabability.solvers import (
    ensure_frame_metrics,
    solve_field_gradient,
    solve_multi_seed_rank,
    solve_virtual_force,
    step_once_incremental,
)
from grabability.vector_fields import (
    FIELD_TYPES,
    TABLE_Z,
    ShadowSkeletonHand,
    build_grabable_object,
    eval_object_vector_field,
)
from teleop.retargeting import apply_hand_18d_to_qpos


class TestGrababilityEngine(unittest.TestCase):
    def test_skeleton_kinematics_matches_mujoco(self) -> None:
        obj = build_grabable_object("box_small")
        skel = ShadowSkeletonHand(obj.model, device=obj.com_world.device)
        model = obj.model
        data = mujoco.MjData(model)

        arm_q = np.array([0.05, 0.45, 0.15, -1.65, 2.20, 2.60, -0.50], dtype=np.float64)
        q_hand = np.array([
            0.35, 0.55, 0.05, 0.25, 0.40,
            0.05, 0.45, 0.85,
            -0.02, 0.50, 0.90,
            0.00, 0.35, 0.70,
            0.10, -0.05, 0.30, 0.60,
        ], dtype=np.float64)
        arm_qidx = [int(model.jnt_qposadr[int(model.joint(f"joint{i}").id)]) for i in range(1, 8)]
        hand_qidx = [int(model.jnt_qposadr[j]) for j in range(model.njnt) if (model.joint(j).name or "").startswith("rh_")]
        data.qpos[arm_qidx] = arm_q
        data.qpos[hand_qidx] = 0.0
        apply_hand_18d_to_qpos(model, data, q_hand)
        mujoco.mj_kinematics(model, data)

        palm_bid = int(model.body("rh_palm").id)
        palm_pos_mj = data.xpos[palm_bid].copy()
        palm_rot_mj = data.xmat[palm_bid].reshape(3, 3).copy()

        p_t = torch.tensor(palm_pos_mj, dtype=skel.dtype, device=skel.device).view(1, 3)
        R_t = torch.tensor(palm_rot_mj, dtype=skel.dtype, device=skel.device).view(1, 3, 3)
        q_t = torch.tensor(q_hand, dtype=skel.dtype, device=skel.device).view(1, 18)

        with torch.no_grad():
            st = skel.forward_skeleton(p_t, R_t, q_t)
            jpos_np = st.joint_pos[0].detach().cpu().numpy()

        for idx, mj_bid in enumerate(skel._chain_body_order):
            err = float(np.linalg.norm(jpos_np[idx] - data.xpos[mj_bid]))
            self.assertLess(err, 1e-4, f"Skeleton body {skel.joint_names[idx]} error {err} >= 1e-4")

    def test_three_vector_fields_finite_and_table_aware(self) -> None:
        obj = build_grabable_object("pen")
        pts = obj.surface_pts[:64].clone()
        pts_far = pts + 0.015 * obj.surface_nrm[:64]
        pts_q = torch.cat([pts, pts_far], dim=0).unsqueeze(0).requires_grad_(True)

        for ftype in FIELD_TYPES:
            vec, sdf, _ = eval_object_vector_field(pts_q, obj, field_type=ftype, decay_lambda=0.025)
            self.assertTrue(torch.isfinite(vec).all(), f"Non-finite vector in {ftype}")
            self.assertTrue(torch.isfinite(sdf).all(), f"Non-finite sdf in {ftype}")
            g = torch.autograd.grad(vec.square().sum(), pts_q, retain_graph=False)[0]
            self.assertTrue(torch.isfinite(g).all(), f"Non-finite gradient in {ftype}")
            pts_q = pts_q.detach().clone().requires_grad_(True)

        # Check table_pinch attenuates downward tabletop-blocked points
        bot_pt = obj.com_world.clone()
        bot_pt[2] = TABLE_Z + 0.002
        top_pt = obj.com_world.clone()
        top_pt[2] = obj.aabb_max[2]
        pair_q = torch.stack([bot_pt, top_pt], dim=0).unsqueeze(0)
        v_tp, _, _ = eval_object_vector_field(pair_q, obj, field_type="table_pinch", decay_lambda=0.025)
        self.assertLess(float(torch.linalg.norm(v_tp[0, 0]).item()), float(torch.linalg.norm(v_tp[0, 1]).item()))

    def test_head_on_cancellation_minimum(self) -> None:
        obj = build_grabable_object("sphere_small")
        p_surf = obj.surface_pts[:10].unsqueeze(0)
        n_surf = obj.surface_nrm[:10].unsqueeze(0)

        v_surf, _, _ = eval_object_vector_field(p_surf, obj, field_type="decay_normal", decay_lambda=0.025)
        err_head_on = float(torch.sum((-n_surf + v_surf) ** 2, dim=-1).mean().item())
        err_wrong_side = float(torch.sum((+n_surf + v_surf) ** 2, dim=-1).mean().item())
        self.assertLess(err_head_on, 1e-4)
        self.assertAlmostEqual(err_wrong_side, 4.0, places=2)

    def test_one_sided_vs_two_sided_grab_verdict(self) -> None:
        com = np.array([0.24, 0.0, 0.020], dtype=np.float64)
        # 1. Fake 1-sided push from above (2 close points on TOP only)
        pts_one_side = np.array([[0.24, 0.0, 0.026], [0.25, 0.0, 0.026]], dtype=np.float64)
        nrm_one_side = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        ok_one, _, reason_one = simulate_virtual_lift_and_shake(
            pts_one_side, nrm_one_side, np.array([1.0, 1.0]), com, obj_mass=0.025, mu_slide=0.9, mu_torsion=0.006
        )
        self.assertFalse(ok_one, f"1-sided contact should FAIL virtual lift, got PASS ({reason_one})")

        # 2. Genuine opposing pinch across +/-Y sides of a pen
        pts_two_side = np.array([[0.24, -0.006, 0.020], [0.24, +0.006, 0.020]], dtype=np.float64)
        nrm_two_side = np.array([[0.0, +1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        ok_two, margin_two, reason_two = simulate_virtual_lift_and_shake(
            pts_two_side, nrm_two_side, np.array([1.0, 1.0]), com, obj_mass=0.025, mu_slide=0.9, mu_torsion=0.006
        )
        self.assertTrue(ok_two, f"2-sided opposing pinch should PASS virtual lift, got FAIL ({reason_two})")
        self.assertGreater(margin_two, 0.25)

    def test_solvers_produce_valid_opposing_grasps(self) -> None:
        for obj_name, preset in (("pen", "pinch_2_th_ff"), ("box_small", "all_5_precision")):
            obj = build_grabable_object(obj_name)
            skel = ShadowSkeletonHand(obj.model, device=obj.com_world.device)

            res_multi = solve_multi_seed_rank(obj, skel, field_type="table_pinch", preset_name=preset, top_k=2)[0]
            res_grad = solve_field_gradient(obj, skel, field_type="table_pinch", preset_name=preset)
            res_virt = solve_virtual_force(obj, skel, field_type="blended_flux", preset_name=preset)

            for res in (res_multi, res_grad, res_virt):
                m = res.final_metrics
                self.assertGreaterEqual(len(m.active_digits), 2, f"{obj_name}/{res.solver_name}: only {m.active_digits}")
                self.assertGreaterEqual(m.opposition_angle_deg, 115.0, f"{obj_name}/{res.solver_name}: opp {m.opposition_angle_deg}")
                self.assertLessEqual(m.max_penetration_mm, 5.5, f"{obj_name}/{res.solver_name}: pen {m.max_penetration_mm} mm")

            self.assertTrue(
                res_multi.final_metrics.is_grabbed,
                f"{obj_name} multi_seed_rank failed is_grabbed: "
                f"score={res_multi.final_metrics.grab_score_pct:.1f}, "
                f"reason={res_multi.final_metrics.virtual_lift_reason}",
            )

            fr = res_multi.frames[-1]
            mj = verify_grasp_in_mujoco(obj, skel, fr.palm_pos, fr.palm_rot, fr.q_hand)
            self.assertIn("lift_cm", mj)

    def test_z_up_turntable_camera_keeps_floor_horizon_locked(self) -> None:
        cam = ZUpTurntableCamera(min_z=TABLE_Z - 0.01)
        cam.reset(np.array([0.24, 0.0, 0.04], dtype=np.float32), distance=0.28)
        for dx, dy in ((420, -300), (-850, 900), (150, -500), (60, 40)):
            cam.orbit(dx, dy)
            right, cam_up = cam.screen_axes()
            self.assertEqual(float(right[2]), 0.0)
            self.assertGreater(float(cam_up[2]), 0.0)
            self.assertGreaterEqual(cam.elevation, 0.05)
            self.assertLessEqual(cam.elevation, 1.48)
            cam.pan(dx * 0.1, dy * 0.1)
            self.assertGreaterEqual(float(cam.target[2]), TABLE_Z - 0.01)
            cam.zoom(1.0)
            self.assertGreaterEqual(cam.distance, 0.06)

    def test_incremental_stepping_and_lazy_metrics(self) -> None:
        obj = build_grabable_object("pen")
        skel = ShadowSkeletonHand(obj.model, device=obj.com_world.device)
        p0, R0, q0 = skel.build_initial_seed_poses(obj, preset_name="pinch_2_th_ff", n_seeds=1)
        p_np = p0[0].detach().cpu().numpy().astype(np.float64)
        R_np = R0[0].detach().cpu().numpy().astype(np.float64)
        q_np = q0[0].detach().cpu().numpy().astype(np.float64)

        steps = []
        for _ in range(4):
            fr = step_once_incremental(
                obj, skel, p_np, R_np, q_np, field_type="table_pinch", preset_name="pinch_2_th_ff", n_substeps=4
            )
            steps.append(fr)
            p_np, R_np, q_np = fr.palm_pos, fr.palm_rot, fr.q_hand
        self.assertGreater(float(np.linalg.norm(steps[-1].q_hand - q0[0].detach().cpu().numpy())), 1e-3)
        self.assertIsNotNone(steps[-1].metrics)

        res = solve_multi_seed_rank(obj, skel, field_type="table_pinch", preset_name="pinch_2_th_ff", top_k=1)[0]
        self.assertIsNone(res.frames[0].metrics)
        m_mid = ensure_frame_metrics(res.frames[len(res.frames) // 2], obj, skel, "table_pinch", 0.025, "pinch_2_th_ff")
        self.assertIsNotNone(m_mid)
        self.assertIsNotNone(res.frames[-1].metrics)

    def test_standing_soda_can_side_hold_wrap(self) -> None:
        obj = build_grabable_object("soda_can", orientation="default")
        skel = ShadowSkeletonHand(obj.model, device=obj.com_world.device)
        res = solve_multi_seed_rank(
            obj, skel, field_type="table_pinch", preset_name="envelop_spiral_wrap", top_k=1
        )[0]
        m = res.final_metrics
        fr = res.frames[-1]
        # Vertical/side palm normal has small Z component vs top-down (~1.0)
        self.assertLess(abs(float(fr.palm_rot[2, 1])), 0.65, f"Expected side-hold, got dorsal_z={fr.palm_rot[2, 1]:.2f}")
        self.assertTrue(m.is_grabbed, f"Side-hold failed: score={m.grab_score_pct:.1f}, reason={m.virtual_lift_reason}")
        self.assertGreaterEqual(m.wrap_angle_deg, 180.0)
        mj = verify_grasp_in_mujoco(obj, skel, fr.palm_pos, fr.palm_rot, fr.q_hand)
        self.assertTrue(mj["ok"], f"Side-hold MuJoCo lift failed: {mj}")

    def test_lying_cylinder_middle_spiral_wrap(self) -> None:
        obj = build_grabable_object("cylinder_medium", orientation="lying_horizontal")
        skel = ShadowSkeletonHand(obj.model, device=obj.com_world.device)
        res = solve_multi_seed_rank(
            obj, skel, field_type="table_pinch", preset_name="envelop_spiral_wrap", top_k=1
        )[0]
        m = res.final_metrics
        fr = res.frames[-1]
        self.assertTrue(m.is_grabbed, f"Lying cyl wrap failed: score={m.grab_score_pct:.1f}, reason={m.virtual_lift_reason}")
        self.assertGreaterEqual(m.wrap_angle_deg, 180.0)
        # Check contact centroid is near middle along cylinder axis
        with torch.no_grad():
            st = skel.forward_skeleton(
                torch.tensor(fr.palm_pos, dtype=skel.dtype, device=skel.device).view(1, 3),
                torch.tensor(fr.palm_rot, dtype=skel.dtype, device=skel.device).view(1, 3, 3),
                torch.tensor(fr.q_hand, dtype=skel.dtype, device=skel.device).view(1, 18),
            )
            ap = st.anchor_pos[0].detach().cpu().numpy()
        idx = np.where(m.per_pad_engage >= 0.14)[0]
        cent = np.average(ap[idx], axis=0, weights=m.per_pad_engage[idx])
        ax_err = abs(float(np.dot(cent - obj.com_world.detach().cpu().numpy(), obj.principal_axis)))
        self.assertLessEqual(ax_err, 0.032, f"Not grabbing middle shaft: axial offset={ax_err*100:.1f} cm")
        mj = verify_grasp_in_mujoco(obj, skel, fr.palm_pos, fr.palm_rot, fr.q_hand)
        self.assertTrue(mj["ok"], f"Lying cylinder MuJoCo lift failed: {mj}")


if __name__ == "__main__":
    unittest.main()
