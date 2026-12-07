"""
Step 5 Regression Tests: Place Orientation & Clearance, Push Reach/Stability,
Geometry-Based Tip Classification, and Alternate-Seed Flat-Box Pick Verification.
"""

import os
import sys
import unittest

import mujoco
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evolution.fitness import (
    compute_pick_fitness,
    compute_place_fitness_from_metrics,
    compute_push_fitness_from_metrics,
)
from evolution.warp_es_env import JitteredTrial, WarpObjectSlot
from grabability.vector_fields import TABLE_Z, build_grabable_object
from tactile.physics_grasp_synthesizer import PhysicsGraspSynthesizer


class TestStep5PlacePushPickFixes(unittest.TestCase):
    def test_push_tippable_classification_by_geometry(self) -> None:
        cases = (
            ("cylinder_slender", 42 + 8 * 17, True),
            ("t_tool", 42 + 4 * 17, True),
            ("bottle", 42 + 3 * 17, True),
            ("dumbbell", 42 + 0 * 17, False),
            ("capsule", 42 + 14 * 17, False),
            ("sphere_small", 42 + 11 * 17, False),
        )
        for obj_name, seed, expected_tippable in cases:
            slot = WarpObjectSlot(
                object_name=obj_name,
                chunk_worlds=2,
                seed=seed,
                device=torch.device("cpu"),
                skills=("push",),
                lazy_warp=True,
                scenario_cache_dir=None,
            )
            try:
                self.assertGreaterEqual(len(slot.push_scenarios), 1, msg=f"{obj_name} has no push scenarios")
                actual = bool(slot.push_scenarios[0].is_tippable)
                self.assertEqual(
                    actual,
                    expected_tippable,
                    msg=f"{obj_name} expected is_tippable={expected_tippable}, got {actual}",
                )
            finally:
                slot.close()

    def test_box_flat_yaw0_pick_verifies_via_alt_seed(self) -> None:
        g_obj = build_grabable_object(
            "box_flat",
            seed=42 + 7 * 17,
            device=torch.device("cpu"),
            num_surface_points=360,
            extract_mesh=False,
        )
        synth = PhysicsGraspSynthesizer(g_obj.model, table_z=TABLE_Z, eager_warp=False)
        try:
            d_w = mujoco.MjData(g_obj.model)
            d_w.qpos[:] = g_obj.data.qpos[:]
            mujoco.mj_forward(g_obj.model, d_w)
            cands = synth.plan_pick_candidates(
                d_w,
                g_obj.target_body_name,
                verify_in_sim=True,
                top_k_verify=4,
                grasp_engine="vector_field",
                vf_field_type="table_pinch",
                vf_solver="multi_seed_rank",
                vf_preset="auto",
                grasp_seed=0,
            )
            self.assertTrue(
                any(bool(getattr(c, "sim_verified", False)) for c in cands),
                msg="box_flat yaw=0 failed to find any sim_verified candidate via alternate seed",
            )
        finally:
            synth.close()

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for Warp Pick rollout check")
        slot = WarpObjectSlot(
            object_name="box_flat",
            chunk_worlds=2,
            seed=42 + 7 * 17,
            device=torch.device("cuda"),
            skills=("pick",),
            lazy_warp=False,
            scenario_cache_dir=None,
        )
        try:
            pm = slot.rollout_chunk(
                [JitteredTrial(object_name="box_flat", scenario_id=0, skill="pick")],
                brain=None,
                use_brain=False,
            )
            fit = compute_pick_fitness(pm)
            self.assertFalse(bool(pm.any_nan[0].item()))
            self.assertTrue(
                bool(fit.passed_pick_shake[0].item()),
                msg=f"box_flat sc=0 pick failed: hold={float(pm.hold_final_lift_m[0].item())*100:.1f}cm",
            )
        finally:
            slot.close()

    def test_place_t_tool_capsule_dumbbell_clean_pass(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for Warp Place verification")
        dev = torch.device("cuda")
        failures = []
        for obj_name, seed in (("t_tool", 42 + 4 * 17), ("capsule", 42 + 14 * 17), ("dumbbell", 42 + 0 * 17)):
            slot = WarpObjectSlot(
                object_name=obj_name,
                chunk_worlds=4,
                seed=seed,
                device=dev,
                skills=("pick", "place"),
                lazy_warp=False,
                scenario_cache_dir=None,
            )
            try:
                if len(slot.place_scenarios) < 2:
                    failures.append(f"{obj_name} missing table Place scenarios (n={len(slot.place_scenarios)})")
                    continue
                trials = [JitteredTrial(object_name=obj_name, scenario_id=i, skill="place") for i in range(2)]
                pm = slot.rollout_place_chunk(trials, brain=None, use_brain=False)
                fres = compute_place_fitness_from_metrics(pm)
                passed_count = 0
                details = []
                for i in range(2):
                    held = float(pm.transit_held_frac[i].item())
                    xy = float(pm.final_xy_err_m[i].item())
                    up = float(pm.upright_cos[i].item())
                    reb = float(pm.rebound_disp_m[i].item())
                    ok = bool(fres["passed_place"][i].item())
                    if ok:
                        passed_count += 1
                    details.append(
                        f"sc={i}(ok={ok},held={held:.2f},xy={xy*100:.1f}cm,up={up:.3f},reb={reb*100:.1f}cm)"
                    )
                    if bool(pm.any_nan[i].item()):
                        failures.append(f"{obj_name} place sc={i} NaN")
                    elif held < 0.85:
                        failures.append(f"{obj_name} place sc={i} dropped during transit: held={held:.2f}")
                if passed_count < 1:
                    failures.append(f"{obj_name} place passed {passed_count}/2 (<1): " + ", ".join(details))
            finally:
                slot.close()
        self.assertEqual(failures, [], "\n".join(failures))

    def test_push_bottleneck_objects_pass(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for Warp Push verification")
        dev = torch.device("cuda")
        failures = []
        targets = (
            ("sphere_small", 42 + 11 * 17),
            ("box_small", 42 + 5 * 17),
            ("capsule", 42 + 14 * 17),
            ("dumbbell", 42 + 0 * 17),
            ("pen", 42 + 1 * 17),
            ("cylinder_slender", 42 + 8 * 17),
        )
        for obj_name, seed in targets:
            slot = WarpObjectSlot(
                object_name=obj_name,
                chunk_worlds=4,
                seed=seed,
                device=dev,
                skills=("push",),
                lazy_warp=False,
                scenario_cache_dir=None,
            )
            try:
                if len(slot.push_scenarios) < 2:
                    failures.append(f"{obj_name} missing Push scenarios (n={len(slot.push_scenarios)})")
                    continue
                trials = [JitteredTrial(object_name=obj_name, scenario_id=i, skill="push") for i in range(2)]
                pm = slot.rollout_push_chunk(trials, brain=None, use_brain=False)
                fres = compute_push_fitness_from_metrics(pm)
                passed_count = 0
                details = []
                for i in range(2):
                    fwd = float(pm.forward_disp_m[i].item())
                    lat = float(pm.lateral_drift_m[i].item())
                    tilt = float(pm.tilt_cos[i].item())
                    cf = float(pm.contact_frac[i].item())
                    ang = float(slot.push_scenarios[i].push_angle_deg)
                    ok = bool(fres["passed_push"][i].item())
                    if ok:
                        passed_count += 1
                    details.append(
                        f"sc={i}(ang={ang:.0f},ok={ok},fwd={fwd*100:.1f}cm,lat={lat*100:.1f}cm,tilt={tilt:.3f},cf={cf:.2f})"
                    )
                    if bool(pm.any_nan[i].item()):
                        failures.append(f"{obj_name} push sc={i} NaN")
                    elif obj_name == "sphere_small":
                        if fwd < 0.058 or lat > 0.030:
                            failures.append(
                                f"{obj_name} push sc={i} (ang={ang:.0f}) out of sphere bounds: "
                                f"fwd={fwd*100:.1f}cm (<5.8cm) or lat={lat*100:.1f}cm (>3.0cm)"
                            )
                    elif not ok:
                        failures.append(f"{obj_name} push sc={i} (ang={ang:.0f}) failed: {details[-1]}")
                if obj_name == "sphere_small" and passed_count < 1:
                    failures.append(f"{obj_name} push passed {passed_count}/2 (<1): " + ", ".join(details))
            finally:
                slot.close()
        self.assertEqual(failures, [], "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
