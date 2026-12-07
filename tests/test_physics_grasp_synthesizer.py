#!/usr/bin/env python3
"""
Unit & MuJoCo Physics Verification Suite for `ObjectPhysicsModel`, `WrenchSpaceAnalyzer`,
and `PhysicsGraspSynthesizer` (Pick & Lift, Gentle Place, Straight Anti-Tip Push).
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import math
import unittest
import mujoco
import numpy as np

from mujoco_interface import MuJoCoInterface
from tactile.object_surface_model import ObjectPhysicsModel
from tactile.physics_grasp_synthesizer import PhysicsGraspSynthesizer
from tactile.wrench_space import WrenchSpaceAnalyzer
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER
from teleop.retargeting import apply_hand_18d_to_qpos
from training.procedural_objects import ProceduralObjectGenerator
from training.procedural_scene_injector import ProceduralSceneInjector


def _cosine_interp(start: np.ndarray, end: np.ndarray, n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, max(2, int(n)), dtype=np.float64)
    alpha = 0.5 * (1.0 - np.cos(math.pi * t))
    return start[None, :] + alpha[:, None] * (end - start)[None, :]


def _execute_pick_in_sim(sim: MuJoCoInterface, synth: PhysicsGraspSynthesizer, body_name: str):
    start_arm = synth.planner.FRANKA_HOME.copy()
    with sim.data_lock:
        plan = synth.plan_pick(sim.data, body_name, verify_in_sim=True, top_k_verify=3)
        start_hand = plan.q_hand_pre.copy()
        h_idx = synth.hand_qpos_idx
        sim.data.qpos[sim.arm_joint_ids] = start_arm
        if len(h_idx) > 0:
            sim.data.qpos[h_idx] = 0.0
            apply_hand_18d_to_qpos(sim.model, sim.data, start_hand)
        sim.data.ctrl[sim.arm_actuator_ids] = start_arm
        sim.data.ctrl[sim.hand_actuator_ids] = start_hand
        sim.data.qvel[sim.arm_joint_ids] = 0.0
        mujoco.mj_forward(sim.model, sim.data)
        obj_init_pos = sim.data.xpos[sim.model.body(body_name).id].copy()

    arm_traj = np.vstack([
        _cosine_interp(start_arm, plan.q_arm_pre, 14),
        _cosine_interp(plan.q_arm_pre, plan.q_arm_grasp, 14),
        np.tile(plan.q_arm_grasp, (14, 1)),
        _cosine_interp(plan.q_arm_grasp, plan.q_arm_lift, 22),
        np.tile(plan.q_arm_lift, (10, 1)),
    ])
    hand_traj = np.vstack([
        np.tile(plan.q_hand_pre, (28, 1)),
        _cosine_interp(plan.q_hand_pre, plan.q_hand_grasp, 14),
        np.tile(plan.q_hand_grasp, (32, 1)),
    ])

    peak_z = float(obj_init_pos[2])
    with sim.data_lock:
        bid = sim.model.body(body_name).id
        for i in range(len(arm_traj)):
            sim.apply_action(arm_traj[i], hand_traj[i], infer_enabled=True)
            for _ in range(10):
                mujoco.mj_step(sim.model, sim.data)
            peak_z = max(peak_z, float(sim.data.xpos[bid, 2]))
        final_pos = sim.data.xpos[bid].copy()

    return plan, float(final_pos[2] - obj_init_pos[2]), float(peak_z - obj_init_pos[2])


class TestPhysicsGraspSynthesizer(unittest.TestCase):
    def test_object_surface_model_primitives_composites_and_meshes(self):
        # 1. Procedural dumbbell composite (bar + 2 spheres)
        gen = ProceduralObjectGenerator(rng_seed=42)
        inj = ProceduralSceneInjector(base_xml_path="franka_shadow_scene.xml", obj_gen=gen, rng_seed=42)
        db_obj = gen.generate_dumbbell("target_item")
        sim, target_obj, _, _ = inj.create_sim_interface(target_object=db_obj, num_clutter=0, settle_steps=40)
        try:
            with sim.data_lock:
                om = ObjectPhysicsModel.from_mujoco(sim.model, sim.data, target_obj.name)
            self.assertGreaterEqual(len(om.sub_parts), 3)
            bar_parts = [p for p in om.sub_parts if "bar" in p.geom_name]
            self.assertEqual(len(bar_parts), 1)
            self.assertTrue(bar_parts[0].is_slender_handle)
            self.assertLess(bar_parts[0].dist_to_com, 0.015)

            # Query CoM: inside central bar so SDF < 0
            sdfs, nrms, _ = om.sdf_and_normal(om.com_world[None, :])
            self.assertLess(float(sdfs[0]), 0.0)
            # Far outside query: positive distance
            far_pt = om.com_world + np.array([0.0, 0.0, 0.15])
            sdfs_far, _, _ = om.sdf_and_normal(far_pt[None, :])
            self.assertGreater(float(sdfs_far[0]), 0.10)
            pairs = om.sample_antipodal_pairs()
            self.assertGreater(len(pairs), 0)
        finally:
            sim.close()

        # 2. Default scene triangle meshes (soda_can & chips_packet)
        sim2 = MuJoCoInterface(xml_path="franka_shadow_scene.xml", soda_pos=[0.24, 0.0], chips_pos=[0.26, -0.18])
        try:
            with sim2.data_lock:
                om_can = ObjectPhysicsModel.from_mujoco(sim2.model, sim2.data, "soda_can")
                om_chips = ObjectPhysicsModel.from_mujoco(sim2.model, sim2.data, "chips_packet")
            self.assertGreater(len(om_can.surface_pts), 100)
            self.assertGreater(len(om_chips.surface_pts), 100)
            self.assertGreater(len(om_can.sample_antipodal_pairs()), 0)
            self.assertGreater(len(om_chips.sample_antipodal_pairs()), 0)
        finally:
            sim2.close()

    def test_wrench_space_gravity_friction_and_com_torque(self):
        wa = WrenchSpaceAnalyzer()
        com = np.array([0.24, 0.0, 0.06])
        # Balanced opposing grasp around CoM
        pts_bal = np.array([
            [0.24, 0.025, 0.06],
            [0.24, -0.025, 0.06],
            [0.255, -0.022, 0.055],
            [0.225, 0.022, 0.055],
        ])
        n_bal = np.array([
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-0.4, 0.9, 0.0],
            [0.4, -0.9, 0.0],
        ])
        wq_good = wa.evaluate_grasp(pts_bal, n_bal, np.full(4, 0.9), mass=0.12, com_world=com, char_radius=0.05)
        self.assertTrue(wq_good.gravity_feasible)
        self.assertTrue(wq_good.force_closure)
        self.assertGreater(wq_good.q1_score, 0.15)
        self.assertLess(wq_good.com_torque_ratio, 0.15)

        # Very low friction + only 2 purely horizontal contacts holding heavy object -> infeasible
        wq_slip = wa.evaluate_grasp(pts_bal[:2], n_bal[:2], np.array([0.05, 0.05]), mass=0.50, com_world=com, char_radius=0.05)
        self.assertFalse(wq_slip.force_closure)

        # Off-center grasp far from CoM has high CoM torque ratio
        pts_off = pts_bal + np.array([0.06, 0.0, 0.0])
        wq_off = wa.evaluate_grasp(pts_off, n_bal, np.full(4, 0.9), mass=0.12, com_world=com, char_radius=0.04)
        self.assertGreater(wq_off.com_torque_ratio, 1.0)

        # Push quality: CoM-aligned low push beats high off-center push
        pq_good = wa.evaluate_push(
            push_pt=np.array([0.21, 0.0, 0.035]),
            push_normal_in=np.array([1.0, 0.0, 0.0]),
            push_dir_xy=np.array([1.0, 0.0]),
            mu_eff=0.8,
            mass=0.12,
            com_world=com,
            table_z=0.0125,
            support_radius=0.035,
        )
        pq_high_off = wa.evaluate_push(
            push_pt=np.array([0.21, 0.030, 0.11]),
            push_normal_in=np.array([0.8, -0.6, 0.0]),
            push_dir_xy=np.array([1.0, 0.0]),
            mu_eff=0.8,
            mass=0.12,
            com_world=com,
            table_z=0.0125,
            support_radius=0.035,
        )
        self.assertTrue(pq_good.feasible)
        self.assertGreater(pq_good.score, pq_high_off.score + 0.25)

    def test_dumbbell_central_bar_across_orientations(self):
        gen = ProceduralObjectGenerator(rng_seed=77)
        db = gen.generate_dumbbell("target_item")
        # Build fixed scene and test across multiple orientations (yaw = 0, 45, 90, 135 deg)
        inj = ProceduralSceneInjector(base_xml_path="franka_shadow_scene.xml", obj_gen=gen, rng_seed=77)
        xml_str, target_obj, _, _ = inj.build_scene(
            target_object=db, num_clutter=0, workspace_x=(0.22, 0.25), workspace_y=(-0.02, 0.02)
        )
        sim = MuJoCoInterface(xml_string=xml_str)
        try:
            synth = PhysicsGraspSynthesizer(sim.model)
            bid = sim.model.body(target_obj.name).id
            qadr = int(sim.model.jnt_qposadr[sim.model.body_jntadr[bid]])

            for i, deg in enumerate((0.0, 45.0, 90.0, 135.0)):
                with sim.data_lock:
                    rad = math.radians(deg)
                    sim.data.qpos[qadr : qadr + 3] = [0.235, 0.01, 0.05]
                    sim.data.qpos[qadr + 3 : qadr + 7] = [math.cos(rad * 0.5), 0.0, 0.0, math.sin(rad * 0.5)]
                    sim.data.qvel[:] = 0.0
                    for _ in range(40):
                        mujoco.mj_step(sim.model, sim.data)

                if i < 2:
                    # Run full micro-sim + physical lift on 0 & 45 deg
                    plan, lift_m, peak_m = _execute_pick_in_sim(sim, synth, target_obj.name)
                    self.assertLess(plan.planning_ms, 2000.0)
                    self.assertIn("bar", plan.part_name)
                    self.assertLess(plan.wrench_quality.com_torque_ratio, 0.45)
                    self.assertGreater(peak_m, 0.08, f"Dumbbell yaw={deg} failed lift: {peak_m:.3f}m")
                else:
                    with sim.data_lock:
                        plan = synth.plan_pick(sim.data, target_obj.name, verify_in_sim=False)
                    self.assertLess(plan.planning_ms, 1500.0)
                    self.assertIn("bar", plan.part_name)
                    self.assertLess(plan.wrench_quality.com_torque_ratio, 0.45)
        finally:
            sim.close()

    def test_upright_vs_lying_cylinder_and_slippery_heavy(self):
        gen = ProceduralObjectGenerator(rng_seed=11)
        inj = ProceduralSceneInjector(base_xml_path="franka_shadow_scene.xml", obj_gen=gen, rng_seed=11)

        # Case A: Upright slippery heavy cylinder (mu=0.30, mass=0.30 kg)
        can = gen.generate_cylinder("target_item", size_scale="can")
        can.friction = (0.30, 0.008, 0.0005)
        can.mass = 0.30
        # Inject explicit mass & low friction into XML snippet
        import re
        can.xml_string = re.sub(r'mass="[0-9.]+"', 'mass="0.300"', can.xml_string)
        can.xml_string = re.sub(r'friction="[0-9. ]+"', 'friction="0.30 0.008 0.0005"', can.xml_string)

        sim1, tgt1, _, _ = inj.create_sim_interface(target_object=can, num_clutter=0, settle_steps=40)
        try:
            synth1 = PhysicsGraspSynthesizer(sim1.model)
            plan1, _, peak1 = _execute_pick_in_sim(sim1, synth1, tgt1.name)
            self.assertGreater(plan1.grip_force_scale, 0.25)
            self.assertGreaterEqual(plan1.coverage_zones, 3)
            self.assertGreater(peak1, 0.075, f"Slippery heavy cylinder failed lift: {peak1:.3f}m")
        finally:
            sim1.close()

        # Case B: Lying sideways cylinder (pitch=90 deg)
        cyl2 = gen.generate_cylinder("target_item", size_scale="can")
        sim2, tgt2, _, _ = inj.create_sim_interface(
            target_object=cyl2, num_clutter=0, settle_steps=40, randomize_3d_pose=True
        )
        try:
            # Force lying sideways pose
            bid = sim2.model.body(tgt2.name).id
            qadr = int(sim2.model.jnt_qposadr[sim2.model.body_jntadr[bid]])
            with sim2.data_lock:
                sim2.data.qpos[qadr : qadr + 3] = [0.23, 0.0, 0.05]
                sim2.data.qpos[qadr + 3 : qadr + 7] = [0.7071, 0.7071, 0.0, 0.0]
                sim2.data.qvel[:] = 0.0
                for _ in range(40):
                    mujoco.mj_step(sim2.model, sim2.data)
            synth2 = PhysicsGraspSynthesizer(sim2.model)
            plan2, _, peak2 = _execute_pick_in_sim(sim2, synth2, tgt2.name)
            self.assertTrue(plan2.success)
            self.assertGreater(peak2, 0.075, f"Sideways cylinder failed lift: {peak2:.3f}m")
        finally:
            sim2.close()

    def test_mesh_objects_soda_can(self):
        sim = MuJoCoInterface(xml_path="franka_shadow_scene.xml", soda_pos=[0.24, 0.01], chips_pos=[0.27, -0.20])
        try:
            synth = PhysicsGraspSynthesizer(sim.model)
            plan, lift_m, peak_m = _execute_pick_in_sim(sim, synth, "soda_can")
            self.assertTrue(plan.success)
            self.assertGreater(peak_m, 0.075, f"Mesh soda_can failed lift: {peak_m:.3f}m")
        finally:
            sim.close()

    def test_anti_tip_straight_push_and_gentle_place(self):
        gen = ProceduralObjectGenerator(rng_seed=99)
        inj = ProceduralSceneInjector(base_xml_path="franka_shadow_scene.xml", obj_gen=gen, rng_seed=99)
        box = gen.generate_box("target_item", size_scale="medium")
        sim, tgt, _, _ = inj.create_sim_interface(target_object=box, num_clutter=0, settle_steps=45)
        try:
            synth = PhysicsGraspSynthesizer(sim.model)
            bid = sim.model.body(tgt.name).id

            # 1. Test Push in +Y direction
            with sim.data_lock:
                start_xy = sim.data.xpos[bid, :2].copy()
                push_plan = synth.plan_push(sim.data, tgt.name, push_dir_xy=np.array([0.0, 1.0]), push_distance=0.09)
            self.assertTrue(push_plan.success)
            self.assertTrue(push_plan.push_quality.feasible)

            arm_traj = np.vstack([
                _cosine_interp(synth.planner.FRANKA_HOME, push_plan.q_arm_pre, 14),
                _cosine_interp(push_plan.q_arm_pre, push_plan.q_arm_contact, 12),
                _cosine_interp(push_plan.q_arm_contact, push_plan.q_arm_push_end, 22),
            ])
            with sim.data_lock:
                for q in arm_traj:
                    sim.apply_action(q, push_plan.q_hand_push, infer_enabled=True)
                    for _ in range(10):
                        mujoco.mj_step(sim.model, sim.data)
                for _ in range(20):
                    mujoco.mj_step(sim.model, sim.data)
                pos_after_push = sim.data.xpos[bid].copy()
                disp = float(np.linalg.norm(pos_after_push[:2] - start_xy))
            self.assertGreater(disp, 0.035, f"Push displacement too small: {disp:.3f}m")
            self.assertGreater(float(pos_after_push[2]), 0.036, "Box fell below table during push")

            # 2. Test Gentle Place onto bin area after picking up
            plan, _, peak_m = _execute_pick_in_sim(sim, synth, tgt.name)
            self.assertGreater(peak_m, 0.075)
            with sim.data_lock:
                place_plan = synth.plan_place(sim.data, tgt.name, np.array([-0.125, 0.05, -0.05]), plan.q_hand_grasp)
            self.assertTrue(place_plan.success)
            place_arm = np.vstack([
                _cosine_interp(plan.q_arm_lift, place_plan.q_arm_above, 18),
                _cosine_interp(place_plan.q_arm_above, place_plan.q_arm_place, 12),
                np.tile(place_plan.q_arm_place, (10, 1)),
                _cosine_interp(place_plan.q_arm_place, place_plan.q_arm_retreat, 12),
            ])
            place_hand = np.vstack([
                np.tile(place_plan.q_hand_hold, (30, 1)),
                _cosine_interp(place_plan.q_hand_hold, place_plan.q_hand_release, 10),
                np.tile(place_plan.q_hand_release, (12, 1)),
            ])
            with sim.data_lock:
                for qa, qh in zip(place_arm, place_hand):
                    sim.apply_action(qa, qh, infer_enabled=True)
                    for _ in range(10):
                        mujoco.mj_step(sim.model, sim.data)
                final_x = float(sim.data.xpos[bid, 0])
            self.assertLess(final_x, 0.05, f"Gentle place failed to transport object near bin: x={final_x:.3f}")
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
