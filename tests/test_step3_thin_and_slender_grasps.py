"""
Step 3 Regression Tests: Pure-Mechanical Fixes for Ultra-Thin Rods (`pen`) and
Slender/Narrow Standing Objects (`cylinder_slender`, `capsule`).

Verifies:
  1. Pure-geometry/mass `resolve_auto_finger_preset` selection without changing
     heavy/wide/flat object presets.
  2. `pen` (`seed=59` and `seed=42`) Pick (`sim_verified=True`, `two_sided_hold=True`,
     `>= 1` Place scenario generated) and Push (positive forward stroke, zero
     backwards `-12 cm` roll-over flick).
  3. Zero `fake_single_finger_lift` on `cylinder_slender` (`seed=178`) and
     `capsule` (`seed=280`) for both Open-Loop and active `m4_l4_v3` checkpoint.
  4. Zero `evolution` imports in `tactile/` and `grabability/`, and zero object-name
     hardcoding in `resolve_auto_finger_preset`, `PhysicsGraspSynthesizer`, and
     `GPUMuJoCoWarpVerifier`.
"""

import ast
import inspect
import os
import sys
import unittest

import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evolution.fitness import compute_pick_fitness
from evolution.tactile_engine import PhaseTactileNeuralEngine
from evolution.warp_es_env import JitteredTrial, WarpEvolutionEnv, WarpObjectSlot
from grabability.vector_fields import TABLE_Z, build_grabable_object, resolve_auto_finger_preset
from tactile.physics_grasp_synthesizer import PhysicsGraspSynthesizer


class TestStep3ThinAndSlenderGrasps(unittest.TestCase):
    def test_pure_geometry_auto_finger_presets(self) -> None:
        expected = [
            ("pen", 59, "tripod_3_th_ff_mf"),
            ("cylinder_slender", 178, "all_5_precision"),
            ("capsule", 280, "envelop_spiral_wrap"),
            ("box_flat", 161, "all_5_precision"),
            ("soda_can", 297, "envelop_spiral_wrap"),
            ("bottle", 93, "envelop_spiral_wrap"),
        ]
        dev = torch.device("cpu")
        for obj_name, seed, exp_preset in expected:
            g_obj = build_grabable_object(
                obj_name,
                seed=seed,
                device=dev,
                num_surface_points=120,
                extract_mesh=False,
            )
            got = resolve_auto_finger_preset(g_obj, grip_style="auto", table_z=TABLE_Z)
            self.assertEqual(
                got,
                exp_preset,
                msg=f"{obj_name} (seed={seed}) expected {exp_preset!r}, got {got!r}",
            )

    def test_pen_pick_place_and_push_physics(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for Warp Pick/Place/Push verification")

        dev = torch.device("cuda")
        for seed in (59, 42):
            g_obj = build_grabable_object(
                "pen",
                seed=seed,
                device=dev,
                num_surface_points=160,
                extract_mesh=False,
            )
            synth = PhysicsGraspSynthesizer(g_obj.model, table_z=TABLE_Z)
            try:
                plan = synth.plan_pick(
                    g_obj.data,
                    g_obj.target_body_name,
                    verify_in_sim=True,
                    top_k_verify=6,
                    grasp_seed=0,
                    grip_style="auto",
                )
                self.assertTrue(plan.sim_verified, msg=f"pen seed={seed} plan not sim_verified (topo={plan.topology})")
                v_res = synth.warp_verifier.verify_batch(
                    g_obj.data,
                    g_obj.target_body_name,
                    [
                        {
                            "q_arm_pre": plan.q_arm_pre,
                            "q_arm_grasp": plan.q_arm_grasp,
                            "q_arm_lift": plan.q_arm_lift,
                            "q_hand_pre": plan.q_hand_pre,
                            "q_hand_grasp": plan.q_hand_grasp,
                        }
                    ],
                    g_obj.scene_sdf,
                    g_obj.data.xpos[g_obj.target_bid].copy(),
                    scratch_data=synth._scratch,
                )
                self.assertTrue(v_res[0].sim_verified, msg=f"pen seed={seed} verify_batch failed: {v_res[0]}")
                self.assertTrue(v_res[0].two_sided_hold, msg=f"pen seed={seed} hold not 2-sided: {v_res[0]}")
                self.assertGreaterEqual(v_res[0].hold_opp_angle_deg, 115.0)
                self.assertGreaterEqual(v_res[0].lift_m, 0.10)
            finally:
                synth.close()

        slot = WarpObjectSlot(
            object_name="pen",
            chunk_worlds=8,
            seed=59,
            device=dev,
            skills=("pick", "place", "push"),
            lazy_warp=False,
            scenario_cache_dir=None,
        )
        try:
            self.assertGreaterEqual(len(slot.scenarios), 1)
            self.assertGreaterEqual(
                len(slot.place_scenarios),
                1,
                msg="pen (seed=59) should synthesize >= 1 Place scenario from verified Pick",
            )
            self.assertEqual(len(slot.push_scenarios), 3)

            pick_trials = [
                JitteredTrial(object_name="pen", scenario_id=s.scenario_id, skill="pick")
                for s in slot.scenarios
            ]
            pm = slot.rollout_chunk(pick_trials, brain=None, use_brain=False)
            pf = compute_pick_fitness(pm)
            self.assertTrue(bool(torch.all(~pf.fake_single_finger_lift[: len(pick_trials)]).item()))
            self.assertGreaterEqual(float(torch.max(pm.hold_final_lift_m[: len(pick_trials)]).item()), 0.10)
            self.assertTrue(bool(torch.all(pf.passed_pick_shake[: len(pick_trials)]).item()))
            self.assertTrue(bool(torch.all(pm.hold_end_two_sided[: len(pick_trials)]).item()))
            self.assertGreaterEqual(float(torch.min(pm.hold_two_sided_frac[: len(pick_trials)]).item()), 0.60)

            push_trials = [
                JitteredTrial(object_name="pen", scenario_id=s.scenario_id, skill="push")
                for s in slot.push_scenarios
            ]
            ps = slot.rollout_push_chunk(push_trials, brain=None, use_brain=False)
            disps = ps.forward_disp_m[: len(push_trials)].detach().cpu().numpy()
            self.assertGreater(
                float(np.mean(disps)),
                0.04,
                msg=f"pen seed=59 push mean disp too low: {disps.tolist()}",
            )
            self.assertGreaterEqual(
                float(np.min(disps)),
                0.005,
                msg=f"pen seed=59 had backwards/negative push flick: {disps.tolist()}",
            )
        finally:
            slot.close()

    def test_cylinder_slender_and_capsule_zero_fake_lifts(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for Warp Pick zero-fake-lift verification")

        dev = torch.device("cuda")
        ckpt_path = os.path.join(ROOT_DIR, "checkpoints", "eggroll_tactile_engine.pt")
        engine = None
        if os.path.isfile(ckpt_path):
            engine, _ = PhaseTactileNeuralEngine.load_checkpoint(ckpt_path, device=dev)
            engine.eval()

        for obj_name, seed in (("cylinder_slender", 178), ("capsule", 280)):
            g_obj = build_grabable_object(
                obj_name,
                seed=seed,
                device=dev,
                num_surface_points=160,
                extract_mesh=False,
            )
            synth = PhysicsGraspSynthesizer(g_obj.model, table_z=TABLE_Z)
            try:
                plan = synth.plan_pick(
                    g_obj.data,
                    g_obj.target_body_name,
                    verify_in_sim=True,
                    top_k_verify=6,
                    grasp_seed=0,
                    grip_style="auto",
                )
                self.assertTrue(plan.sim_verified, msg=f"{obj_name} seed={seed} not sim_verified")
                vr = synth.warp_verifier.verify_batch(
                    g_obj.data,
                    g_obj.target_body_name,
                    [
                        {
                            "q_arm_pre": plan.q_arm_pre,
                            "q_arm_grasp": plan.q_arm_grasp,
                            "q_arm_lift": plan.q_arm_lift,
                            "q_hand_pre": plan.q_hand_pre,
                            "q_hand_grasp": plan.q_hand_grasp,
                        }
                    ],
                    g_obj.scene_sdf,
                    g_obj.data.xpos[g_obj.target_bid].copy(),
                    scratch_data=synth._scratch,
                )[0]
                self.assertTrue(vr.two_sided_hold, msg=f"{obj_name} seed={seed} not 2-sided: {vr}")
                self.assertGreaterEqual(vr.hold_opp_angle_deg, 120.0)
            finally:
                synth.close()

            # Check WarpEvolutionEnv validation Pick suite matches slot seed cleanly with 0 fake lifts
            slot_offset = {"cylinder_slender": 8 * 17, "capsule": 14 * 17}[obj_name]
            env_seed = seed - slot_offset
            env = WarpEvolutionEnv(
                object_names=(obj_name,),
                chunk_worlds=8,
                seed=env_seed,
                device="cuda",
                skills=("pick",),
                scenario_cache_dir=None,
            )
            try:
                suite = env.build_validation_suite(trials_per_object=4)
                res_ol = env.evaluate_suite(None, suite, use_brain=False)
                self.assertEqual(
                    int(res_ol["fake_lifts"]),
                    0,
                    msg=f"{obj_name} Open-Loop had fake_lifts={res_ol['fake_lifts']}: {res_ol}",
                )
                if engine is not None:
                    res_cl = env.evaluate_suite(engine, suite, use_brain=True)
                    self.assertEqual(
                        int(res_cl["fake_lifts"]),
                        0,
                        msg=f"{obj_name} active ckpt had fake_lifts={res_cl['fake_lifts']}: {res_cl}",
                    )
            finally:
                env.close()

    def test_pure_mechanical_boundary_no_evolution_or_object_names(self) -> None:
        # 1. Assert zero `evolution` imports anywhere in `tactile/` or `grabability/`
        for pkg in ("tactile", "grabability"):
            pkg_dir = os.path.join(ROOT_DIR, pkg)
            for root, _, files in os.walk(pkg_dir):
                for fname in files:
                    if not fname.endswith(".py"):
                        continue
                    fpath = os.path.join(root, fname)
                    with open(fpath, "r", encoding="utf-8") as f:
                        tree = ast.parse(f.read(), filename=fpath)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                self.assertFalse(
                                    alias.name == "evolution" or alias.name.startswith("evolution."),
                                    msg=f"Forbidden import {alias.name!r} in {fpath}",
                                )
                        elif isinstance(node, ast.ImportFrom):
                            mod = node.module or ""
                            self.assertFalse(
                                mod == "evolution" or mod.startswith("evolution."),
                                msg=f"Forbidden import-from {mod!r} in {fpath}",
                            )

        # 2. Assert zero object-name string literals in resolve_auto_finger_preset & planner/verifier
        forbidden_names = {
            "pen",
            "capsule",
            "cylinder_slender",
            "cylinder_can",
            "cylinder_disk",
            "soda_can",
            "box_flat",
            "dumbbell",
            "chips_packet",
            "t_tool",
        }
        preset_src = inspect.getsource(resolve_auto_finger_preset)
        preset_tree = ast.parse(preset_src)
        for node in ast.walk(preset_tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertNotIn(
                    node.value,
                    forbidden_names,
                    msg=f"Object name literal {node.value!r} found in resolve_auto_finger_preset",
                )

        for rel_p in ("tactile/physics_grasp_synthesizer.py", "tactile/gpu_mjwarp_verifier.py"):
            fpath = os.path.join(ROOT_DIR, rel_p)
            with open(fpath, "r", encoding="utf-8") as f:
                src_tree = ast.parse(f.read(), filename=fpath)
            for node in ast.walk(src_tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertNotIn(
                        node.value,
                        forbidden_names,
                        msg=f"Object name literal {node.value!r} found in {rel_p}",
                    )


if __name__ == "__main__":
    unittest.main()
