"""
Step 4 Regression Tests: Place & Push Physics Fixes, Deterministic Auto-Invalidating
Scenario Caching, and Non-Locked Validation Promotion Gate.

Verifies:
  1. `should_promote_validation` in `evolution/train_eggroll.py` avoids early `fake=0`
     lock-in, stays strictly transitive, prefers `fake=0` within `0.6 pp`, and caps
     excessive fake-lift checkpoints.
  2. `compute_scenario_cache_fingerprint` and `WarpObjectSlot._cache_file_path()`
     embed cache `version` + code SHA-256 and invalidate automatically on source edits.
  3. `chips_packet` along `90 deg` (`[0, 1]`) produces a feasible `PushPlan`.
  4. `box_flat` synthesizes `>= 1` Place scenario and passes Place; `mug`, `bottle`,
     and `pen` pass GPU Warp Place with low release rebound and proper orientation.
  5. Tall `90 deg` pushes (`bottle`, `box_medium`, `cylinder_can`) stay upright and
     translate `>= 6.75 cm`, and `cylinder_disk` passes BOTH `90 deg` and `270 deg`.
"""

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evolution.train_eggroll import compute_validation_selection_score, should_promote_validation
from evolution.warp_es_env import (
    SCENARIO_CACHE_VERSION,
    JitteredTrial,
    WarpObjectSlot,
    compute_scenario_cache_fingerprint,
)
from grabability.vector_fields import TABLE_Z, build_grabable_object
from tactile.physics_grasp_synthesizer import PhysicsGraspSynthesizer


class TestStep4PlacePushAndTraining(unittest.TestCase):
    def test_validation_promotion_no_zero_fake_lockin(self) -> None:
        # Gen 90 (67.65%, f=1) beats earlier Gen 20 (66.91%, f=0) on N=136
        self.assertTrue(
            should_promote_validation(
                cand_pass_rate=0.6765,
                cand_mean_fitness=7.12,
                cand_fake_lifts=1,
                best_pass_rate=0.6691,
                best_mean_fitness=7.153,
                best_fake_lifts=0,
                n_trials=136,
            )
        )
        # Same pass rate with MORE fakes must NOT promote
        self.assertFalse(
            should_promote_validation(
                cand_pass_rate=0.6765,
                cand_mean_fitness=7.20,
                cand_fake_lifts=2,
                best_pass_rate=0.6765,
                best_mean_fitness=7.12,
                best_fake_lifts=1,
                n_trials=136,
            )
        )
        # High-fake cheat is capped and rejected even with higher raw pass rate
        self.assertFalse(
            should_promote_validation(
                cand_pass_rate=0.7500,
                cand_mean_fitness=8.00,
                cand_fake_lifts=10,
                best_pass_rate=0.6691,
                best_mean_fitness=7.153,
                best_fake_lifts=0,
                n_trials=136,
            )
        )
        # fake=0 is still preferred when within < 0.6 pp of a fake=1 candidate
        self.assertTrue(
            should_promote_validation(
                cand_pass_rate=0.6710,
                cand_mean_fitness=7.10,
                cand_fake_lifts=0,
                best_pass_rate=0.6765,
                best_mean_fitness=7.12,
                best_fake_lifts=1,
                n_trials=136,
            )
        )
        # Transitivity check across realistic candidates within max_allowed fakes (<= 5)
        cands = [
            (0.6691, 7.153, 0),
            (0.6765, 7.120, 1),
            (0.6765, 7.200, 2),
            (0.6710, 7.100, 0),
            (0.6800, 7.300, 1),
            (0.6705, 7.050, 0),
        ]
        scores = []
        for p, fit, f in cands:
            eff_p, mean_fit = compute_validation_selection_score(p, fit, f)
            scores.append((eff_p, -f, mean_fit))
        for i, a in enumerate(cands):
            for j, b in enumerate(cands):
                ab = should_promote_validation(*a, *b, n_trials=136)
                ba = should_promote_validation(*b, *a, n_trials=136)
                self.assertFalse(ab and ba, msg=f"Promotion cycle between {a} and {b}")
                if ab:
                    self.assertGreater(scores[i], scores[j])

    def test_scenario_cache_fingerprint_invalidates_on_code_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            probe_file = os.path.join(tmpd, "dummy_planner.py")
            with open(probe_file, "w", encoding="utf-8") as f:
                f.write("VERSION = 1\n")
            fp1 = compute_scenario_cache_fingerprint(extra_paths=(probe_file,))
            with open(probe_file, "w", encoding="utf-8") as f:
                f.write("VERSION = 2\n")
            fp2 = compute_scenario_cache_fingerprint(extra_paths=(probe_file,))
            self.assertNotEqual(fp1, fp2)

            slot = WarpObjectSlot(
                object_name="box_small",
                chunk_worlds=2,
                seed=42,
                device=torch.device("cpu"),
                skills=("pick",),
                lazy_warp=True,
                scenario_cache_dir=tmpd,
            )
            try:
                cp = slot._cache_file_path()
                expected_sha = compute_scenario_cache_fingerprint()
                self.assertIn(f"_v{SCENARIO_CACHE_VERSION}_{expected_sha}.pt", cp)
            finally:
                slot.close()

    def test_chips_packet_90deg_push_feasible(self) -> None:
        g_obj = build_grabable_object(
            "chips_packet",
            seed=42 + 16 * 17,
            device=torch.device("cpu"),
            num_surface_points=360,
            extract_mesh=False,
        )
        synth = PhysicsGraspSynthesizer(g_obj.model, table_z=TABLE_Z, eager_warp=False)
        try:
            pp = synth.plan_push(
                g_obj.data,
                g_obj.target_body_name,
                push_dir_xy=np.array([0.0, 1.0], dtype=np.float64),
                push_distance=0.09,
                posture_override="auto",
            )
            self.assertTrue(pp.push_quality.feasible, msg=f"chips_packet 90deg push quality infeasible: {pp.push_quality}")
            self.assertTrue(pp.success, msg="chips_packet 90deg push plan not successful")
        finally:
            synth.close()

    def test_box_flat_synthesizes_place_and_mug_bottle_pen_low_rebound(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for Warp Place verification")
        dev = torch.device("cuda")

        # 1. box_flat (seed=42+7*17=161): previously failed with WARP_ES_NO_PLACE_SCENARIO
        slot_bf = WarpObjectSlot(
            object_name="box_flat",
            chunk_worlds=4,
            seed=42 + 7 * 17,
            device=dev,
            skills=("pick", "place"),
            lazy_warp=False,
            scenario_cache_dir=None,
        )
        try:
            self.assertGreaterEqual(len(slot_bf.place_scenarios), 1)
            pm = slot_bf.rollout_place_chunk(
                [JitteredTrial(object_name="box_flat", scenario_id=0, skill="place")],
                brain=None,
                use_brain=False,
            )
            self.assertFalse(bool(pm.any_nan[0].item()))
            self.assertGreaterEqual(float(pm.transit_held_frac[0].item()), 0.85)
            self.assertLessEqual(float(pm.final_xy_err_m[0].item()), 0.035)
        finally:
            slot_bf.close()

        # 2. mug (76), bottle (93), pen (59): verify low rebound & proper orientation across Place scenarios
        for obj_name, seed in (("mug", 76), ("bottle", 93), ("pen", 59)):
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
                self.assertGreaterEqual(len(slot.place_scenarios), 1, msg=f"{obj_name} has no Place scenarios")
                # Evaluate table_left / table_right scenarios (and index 0 at minimum)
                trials = [
                    JitteredTrial(object_name=obj_name, scenario_id=i, skill="place")
                    for i in range(min(2, len(slot.place_scenarios)))
                ]
                pm = slot.rollout_place_chunk(trials, brain=None, use_brain=False)
                for i in range(len(trials)):
                    self.assertFalse(bool(pm.any_nan[i].item()), msg=f"{obj_name} sc={i} NaN")
                    self.assertGreaterEqual(
                        float(pm.transit_held_frac[i].item()),
                        0.85,
                        msg=f"{obj_name} sc={i} dropped in transit: {float(pm.transit_held_frac[i].item()):.2f}",
                    )
                    self.assertLessEqual(
                        float(pm.final_xy_err_m[i].item()),
                        0.035,
                        msg=f"{obj_name} sc={i} xy_err={float(pm.final_xy_err_m[i].item())*100:.1f}cm",
                    )
                    self.assertLessEqual(
                        float(pm.rebound_disp_m[i].item()),
                        0.035,
                        msg=f"{obj_name} sc={i} rebound={float(pm.rebound_disp_m[i].item())*100:.1f}cm",
                    )
                    self.assertGreaterEqual(
                        float(pm.upright_cos[i].item()),
                        0.70,
                        msg=f"{obj_name} sc={i} upright_cos={float(pm.upright_cos[i].item()):.2f}",
                    )
            finally:
                slot.close()

    def test_tall_90deg_and_disk_270deg_push_physics(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for Warp Push verification")
        dev = torch.device("cuda")

        # Tall objects at 90 deg (scenario_id=0 in PUSH_ANGLES_SPEC=(90.0, 270.0, 0.0))
        for obj_name, seed in (("bottle", 93), ("box_medium", 144), ("cylinder_can", 195)):
            slot = WarpObjectSlot(
                object_name=obj_name,
                chunk_worlds=4,
                seed=seed,
                device=dev,
                skills=("pick", "push"),
                lazy_warp=False,
                scenario_cache_dir=None,
            )
            try:
                idx_90 = next(
                    i for i, sc in enumerate(slot.push_scenarios) if abs(float(sc.push_angle_deg) - 90.0) < 1e-3
                )
                ps = slot.rollout_push_chunk(
                    [JitteredTrial(object_name=obj_name, scenario_id=idx_90, skill="push")],
                    brain=None,
                    use_brain=False,
                )
                self.assertFalse(bool(ps.any_nan[0].item()))
                self.assertGreaterEqual(
                    float(ps.tilt_cos[0].item()),
                    0.75,
                    msg=f"{obj_name} 90deg tipped: tilt_cos={float(ps.tilt_cos[0].item()):.2f}",
                )
                self.assertGreaterEqual(
                    float(ps.forward_disp_m[0].item()),
                    0.0675,
                    msg=f"{obj_name} 90deg under-pushed: fwd={float(ps.forward_disp_m[0].item())*100:.1f}cm",
                )
                self.assertLessEqual(
                    float(ps.lateral_drift_m[0].item()),
                    0.035,
                    msg=f"{obj_name} 90deg lateral drift: {float(ps.lateral_drift_m[0].item())*100:.1f}cm",
                )
            finally:
                slot.close()

        # cylinder_disk at BOTH 90 deg and 270 deg
        slot_disk = WarpObjectSlot(
            object_name="cylinder_disk",
            chunk_worlds=4,
            seed=212,
            device=dev,
            skills=("pick", "push"),
            lazy_warp=False,
            scenario_cache_dir=None,
        )
        try:
            trials = [
                JitteredTrial(object_name="cylinder_disk", scenario_id=i, skill="push")
                for i in range(min(2, len(slot_disk.push_scenarios)))
            ]
            ps = slot_disk.rollout_push_chunk(trials, brain=None, use_brain=False)
            for i in range(len(trials)):
                self.assertFalse(bool(ps.any_nan[i].item()))
                self.assertGreaterEqual(
                    float(ps.forward_disp_m[i].item()),
                    0.0675,
                    msg=f"cylinder_disk sc={i} fwd={float(ps.forward_disp_m[i].item())*100:.1f}cm",
                )
        finally:
            slot_disk.close()


if __name__ == "__main__":
    unittest.main()
