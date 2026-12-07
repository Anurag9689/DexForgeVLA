"""
Unit & GPU Integration Tests for M4 Multi-Skill L4 Scaling:
  1. All 17 stress objects build cleanly with `extract_mesh=False` and ZERO Open3D imports.
  2. Place/Push metrics dataclasses, NaN-hardened obs encoding, and non-finite ES step safety.
  3. Multi-skill Pick+Place+Push GPU `WarpEvolutionEnv`, LRU slot eviction (`max_gpu_slots=1`),
     disk scenario cache, batched `evaluate_suite`, and Spot-preemption `--resume-state`.
"""

import json
import os
import sys
import tempfile
import unittest

import mujoco
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.stress_matrix import OBJECT_SLUG_MAP
from evolution.eggroll import EggrollOptimizer
from evolution.fitness import (
    PickEpisodeMetrics,
    PlaceEpisodeMetrics,
    PushEpisodeMetrics,
    compute_pick_fitness,
    compute_place_fitness_from_metrics,
    compute_push_fitness_from_metrics,
)
from evolution.tactile_engine import (
    PhaseTactileConfig,
    PhaseTactileNeuralEngine,
    SensorLayout,
    apply_reflex_and_wiggle,
    encode_sensor_obs_148d_torch,
)
from evolution.train_eggroll import run_training
from evolution.warp_es_env import JitteredTrial, WarpEvolutionEnv, _summarize_eval_trials
from grabability.vector_fields import (
    ALL_17_STRESS_OBJECTS,
    TABLE_Z,
    build_grabable_object,
)


class TestEggrollM4L4Scaling(unittest.TestCase):
    def test_all_17_stress_objects_build_headless_without_open3d(self) -> None:
        self.assertEqual(len(ALL_17_STRESS_OBJECTS), 17)
        self.assertEqual(set(ALL_17_STRESS_OBJECTS), set(OBJECT_SLUG_MAP.values()))

        # Block `open3d` completely to emulate headless GCP L4 environment without Open3D installed
        saved_mods = {k: v for k, v in sys.modules.items() if k == "open3d" or k.startswith("open3d.")}
        for k in list(saved_mods.keys()):
            sys.modules[k] = None  # type: ignore[assignment]
        sys.modules["open3d"] = None  # type: ignore[assignment]

        try:
            for name in ALL_17_STRESS_OBJECTS:
                obj = build_grabable_object(
                    name,
                    seed=42,
                    device=torch.device("cpu"),
                    num_surface_points=120,
                    extract_mesh=False,
                )
                self.assertEqual(obj.mesh_verts.shape[0], 0, msg=f"{name} should skip trimesh")
                self.assertGreater(int(obj.surface_pts.shape[0]), 60, msg=name)
                self.assertGreater(float(obj.mass), 0.0, msg=name)
                self.assertGreaterEqual(float(obj.aabb_min[2]), TABLE_Z - 0.01, msg=name)
        finally:
            for k in list(sys.modules.keys()):
                if k == "open3d" or k.startswith("open3d."):
                    sys.modules.pop(k, None)
            sys.modules.update(saved_mods)

    def test_place_push_fitness_and_nan_hardening(self) -> None:
        pl_m = PlaceEpisodeMetrics(
            transit_held_frac=torch.tensor([1.0, 0.4, 1.0]),
            soft_touchdown_score=torch.tensor([0.9, 0.2, 0.9]),
            final_xy_err_m=torch.tensor([0.015, 0.080, 0.015]),
            upright_cos=torch.tensor([0.98, 0.50, float("nan")]),
            rebound_disp_m=torch.tensor([0.005, 0.040, 0.005]),
            peak_hand_force_N=torch.tensor([12.0, 35.0, 10.0]),
            peak_arm_skin_N=torch.tensor([0.0, 2.0, 0.0]),
            nudge_jerk_penalty=torch.tensor([0.02, 0.10, 0.02]),
            any_nan=torch.tensor([False, False, False]),
        )
        pl_res = compute_place_fitness_from_metrics(pl_m)
        self.assertTrue(bool(pl_res["passed_place"][0].item()))
        self.assertFalse(bool(pl_res["passed_place"][1].item()))
        self.assertFalse(bool(pl_res["passed_place"][2].item()))
        self.assertGreater(float(pl_res["total_fitness"][0].item()), float(pl_res["total_fitness"][1].item()) + 3.0)
        self.assertEqual(float(pl_res["total_fitness"][2].item()), -10.0)

        ps_m = PushEpisodeMetrics(
            forward_disp_m=torch.tensor([0.095, 0.030, 0.090]),
            target_dist_m=torch.tensor([0.090, 0.090, 0.090]),
            lateral_drift_m=torch.tensor([0.008, 0.060, 0.010]),
            tilt_cos=torch.tensor([0.97, 0.40, float("nan")]),
            contact_frac=torch.tensor([0.85, 0.20, 0.85]),
            peak_hand_force_N=torch.tensor([10.0, 10.0, 10.0]),
            peak_arm_skin_N=torch.tensor([0.0, 0.0, 0.0]),
            nudge_jerk_penalty=torch.tensor([0.01, 0.01, 0.01]),
            any_nan=torch.tensor([False, False, False]),
        )
        ps_res = compute_push_fitness_from_metrics(ps_m)
        self.assertTrue(bool(ps_res["passed_push"][0].item()))
        self.assertFalse(bool(ps_res["passed_push"][1].item()))
        self.assertFalse(bool(ps_res["passed_push"][2].item()))
        self.assertGreater(float(ps_res["total_fitness"][0].item()), float(ps_res["total_fitness"][1].item()) + 4.0)
        self.assertEqual(float(ps_res["total_fitness"][2].item()), -10.0)

        # Verify extreme contact force spikes stay bounded >= -12.0 on Pick, Place, Push
        spike_pick = PickEpisodeMetrics(
            pre_knock_disp_m=torch.tensor([0.50, 0.005, 0.005]),
            contact_probe_touch_digits=torch.tensor([0.5, 0.6, 0.6]),
            contact_probe_opp_score=torch.tensor([0.5, 0.4, 0.4]),
            contact_probe_balance=torch.tensor([0.5, 0.4, 0.4]),
            contact_probe_two_sided_frac=torch.tensor([0.5, 0.3, 0.3]),
            close_two_sided_frac=torch.tensor([0.5, 0.2, 0.2]),
            close_opp_score=torch.tensor([0.5, 0.2, 0.2]),
            close_balance=torch.tensor([0.5, 0.2, 0.2]),
            lift_height_m=torch.tensor([0.05, 0.08, 0.04]),
            lift_two_sided_frac=torch.tensor([0.4, 0.2, 0.2]),
            hold_final_lift_m=torch.tensor([0.04, 0.08, 0.04]),
            hold_two_sided_frac=torch.tensor([0.3, 0.2, 0.2]),
            hold_end_two_sided=torch.tensor([False, False, False]),
            peak_hand_force_N=torch.tensor([5000.0, 15.0, 15.0]),
            peak_arm_skin_N=torch.tensor([5000.0, 0.0, 0.0]),
            wiggle_quiet_penalty=torch.tensor([20.0, 0.0, 0.0]),
            nudge_jerk_penalty=torch.tensor([20.0, 0.0, 0.0]),
            any_nan=torch.tensor([False, False, False]),
        )
        pk_res = compute_pick_fitness(spike_pick)
        self.assertTrue(torch.isfinite(pk_res.total_fitness).all())
        self.assertGreaterEqual(float(pk_res.total_fitness[0].item()), -12.0)
        self.assertTrue(bool(pk_res.fake_single_finger_lift[1].item()))
        self.assertFalse(bool(pk_res.fake_single_finger_lift[2].item()))
        self.assertLess(float(pk_res.total_fitness[1].item()), float(pk_res.total_fitness[2].item()) - 1.5)

        pl_spike = PlaceEpisodeMetrics(
            transit_held_frac=torch.tensor([0.5]),
            soft_touchdown_score=torch.tensor([0.2]),
            final_xy_err_m=torch.tensor([0.05]),
            upright_cos=torch.tensor([0.8]),
            rebound_disp_m=torch.tensor([2.0]),
            peak_hand_force_N=torch.tensor([5000.0]),
            peak_arm_skin_N=torch.tensor([5000.0]),
            nudge_jerk_penalty=torch.tensor([20.0]),
            any_nan=torch.tensor([False]),
        )
        pl_sp_res = compute_place_fitness_from_metrics(pl_spike)
        self.assertTrue(torch.isfinite(pl_sp_res["total_fitness"]).all())
        self.assertGreaterEqual(float(pl_sp_res["total_fitness"][0].item()), -12.0)

        ps_spike = PushEpisodeMetrics(
            forward_disp_m=torch.tensor([0.0]),
            target_dist_m=torch.tensor([0.09]),
            lateral_drift_m=torch.tensor([2.0]),
            tilt_cos=torch.tensor([0.0]),
            contact_frac=torch.tensor([0.0]),
            peak_hand_force_N=torch.tensor([5000.0]),
            peak_arm_skin_N=torch.tensor([5000.0]),
            nudge_jerk_penalty=torch.tensor([20.0]),
            any_nan=torch.tensor([False]),
        )
        ps_sp_res = compute_push_fitness_from_metrics(ps_spike)
        self.assertTrue(torch.isfinite(ps_sp_res["total_fitness"]).all())
        self.assertGreaterEqual(float(ps_sp_res["total_fitness"][0].item()), -12.0)

        # Verify 148D sensor encoder outputs strictly finite tensors under NaN/Inf inputs
        obs_148, t_log = encode_sensor_obs_148d_torch(
            touch_28=torch.full((2, 28), float("nan")),
            prev_touch_log_28=torch.full((2, 28), float("inf")),
            wrist_force_3=torch.full((2, 3), float("-inf")),
            wrist_torque_3=torch.full((2, 3), float("nan")),
            arm_torque_7=torch.full((2, 7), float("nan")),
            act_pos_25=torch.full((2, 25), float("nan")),
            act_vel_25=torch.full((2, 25), float("inf")),
            base_target_25=torch.full((2, 25), float("-inf")),
            phase_progress=torch.tensor([float("nan"), 0.5]),
            wiggle_phase_rad=torch.tensor([float("inf"), 1.0]),
            act_mid_25=torch.zeros(1, 25),
            act_half_25=torch.ones(1, 25),
        )
        self.assertEqual(obs_148.shape, (2, 148))
        self.assertTrue(torch.isfinite(obs_148).all())
        self.assertTrue(torch.isfinite(t_log).all())

        # Verify EggrollOptimizer handles NaN fitness inputs cleanly
        brain = PhaseTactileNeuralEngine(PhaseTactileConfig()).eval()
        opt = EggrollOptimizer(brain, lr=1e-3)
        st = opt.step(
            pair_seeds=[11, 22, 33, 44],
            fitness_plus=torch.tensor([float("nan"), 1.0, float("inf"), -2.0]),
            fitness_minus=torch.tensor([0.5, float("-inf"), 0.0, float("nan")]),
            sigma=0.02,
        )
        self.assertFalse(bool(st["skipped_nonfinite"]))
        for p in brain.parameters():
            self.assertTrue(torch.isfinite(p).all())

    def test_apply_reflex_preserves_open_loop_clamping_parity(self) -> None:
        xml_path = os.path.join(ROOT_DIR, "franka_shadow_scene.xml")
        model = mujoco.MjModel.from_xml_path(xml_path)
        layout = SensorLayout.from_model(model)
        t_lay = layout.torch_tensors(device="cpu", dtype=torch.float32)

        cur_pos = (t_lay["act_lower_25"] + 0.05).unsqueeze(0)
        deltas = torch.cat(
            [
                torch.full((1, 7), 0.25, dtype=torch.float32),
                torch.full((1, 18), 0.70, dtype=torch.float32),
            ],
            dim=-1,
        )
        base_target = torch.clamp(cur_pos + deltas, t_lay["act_lower_25"].unsqueeze(0), t_lay["act_upper_25"].unsqueeze(0))
        # Ensure test exercises offsets larger than old 0.12/0.25 slew caps
        self.assertGreater(float((base_target[0, 0:7] - cur_pos[0, 0:7]).max().item()), 0.20)
        self.assertGreater(float((base_target[0, 7:25] - cur_pos[0, 7:25]).max().item()), 0.50)

        safe_cmd, smooth_nudge, dials, wiggle_25 = apply_reflex_and_wiggle(
            raw_out_28=torch.zeros((1, 28), dtype=torch.float32),
            base_target_25=base_target,
            cur_pos_25=cur_pos,
            prev_nudge_25=torch.zeros((1, 25), dtype=torch.float32),
            phase_id=torch.tensor([4], dtype=torch.int64),  # lift phase (wiggle_gain=0.0)
            wiggle_phase_rad=torch.tensor([1.0], dtype=torch.float32),
            layout=layout,
        )
        expected = torch.clamp(base_target, t_lay["act_lower_25"].unsqueeze(0), t_lay["act_upper_25"].unsqueeze(0))
        self.assertLess(float((safe_cmd - expected).abs().max().item()), 1e-6)
        self.assertEqual(float(smooth_nudge.abs().max().item()), 0.0)
        self.assertEqual(float(dials.abs().max().item()), 0.0)
        self.assertEqual(float(wiggle_25.abs().max().item()), 0.0)

    def test_multiskill_warp_es_env_lru_and_resume_smoke(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for multi-skill WarpEvolutionEnv smoke test")

        with tempfile.TemporaryDirectory() as tmpd:
            cache_dir = os.path.join(tmpd, "cache")
            ckpt_best = os.path.join(tmpd, "best.pt")
            ckpt_latest = os.path.join(tmpd, "latest.pt")
            metrics_p = os.path.join(tmpd, "metrics.json")
            hc_dir = os.path.join(tmpd, "hard_cases")

            # Verify LRU eviction directly on max_gpu_slots=1 & non-empty Place transit_held_frac
            env = WarpEvolutionEnv(
                object_names=("box_flat", "cylinder_disk"),
                chunk_worlds=4,
                seed=42,
                device="cuda",
                skills=("pick", "place", "push"),
                max_gpu_slots=1,
                scenario_cache_dir=cache_dir,
            )
            try:
                self.assertEqual(len(env.slots), 2)
                suite = env.build_validation_suite(
                    trials_per_object=1,
                    place_trials_per_object=1,
                    push_trials_per_object=1,
                )
                val_ol = env.evaluate_suite(None, suite, use_brain=False)
                compiled_slots = sum(1 for s in env.slots.values() if s.d_warp is not None)
                self.assertLessEqual(compiled_slots, 1)
                self.assertIn("per_skill", val_ol)
                self.assertIn("pick", val_ol["per_skill"])
                self.assertIn("push", val_ol["per_skill"])
                if any(s.place_scenarios for s in env.slots.values()):
                    self.assertIn("place", val_ol["per_skill"])
                    pl_slot = next(s for s in env.slots.values() if s.place_scenarios)
                    env._acquire_slot(pl_slot.object_name)
                    pl_m = pl_slot.rollout_place_chunk(
                        [JitteredTrial(object_name=pl_slot.object_name, scenario_id=0, skill="place")],
                        brain=None,
                        use_brain=False,
                    )
                    self.assertGreater(float(pl_m.transit_held_frac[0].item()), 0.5)
            finally:
                env.close()

            # Verify scenario cache was populated & run 2 gens + 1 resumed gen
            cache_files = [f for f in os.listdir(cache_dir) if f.endswith(".pt")]
            self.assertEqual(len(cache_files), 2)

            summary2 = run_training(
                objects=("box_flat", "cylinder_disk"),
                generations=2,
                pop_size=8,
                chunk_worlds=4,
                eval_every=1,
                checkpoint_path=ckpt_best,
                latest_checkpoint_path=ckpt_latest,
                metrics_out_path=metrics_p,
                hard_cases_dir=hc_dir,
                scenario_cache_dir=cache_dir,
                skills=("pick", "place", "push"),
                max_gpu_slots=1,
                trials_per_object=1,
                place_trials_per_object=1,
                push_trials_per_object=1,
                seed=7,
            )
            self.assertEqual(len(summary2["history"]), 2)
            self.assertTrue(os.path.isfile(ckpt_latest))
            self.assertTrue(os.path.isfile(metrics_p))

            summary3 = run_training(
                objects=("box_flat", "cylinder_disk"),
                generations=3,
                pop_size=8,
                chunk_worlds=4,
                eval_every=1,
                checkpoint_path=ckpt_best,
                latest_checkpoint_path=ckpt_latest,
                metrics_out_path=metrics_p,
                hard_cases_dir=hc_dir,
                scenario_cache_dir=cache_dir,
                skills=("pick", "place", "push"),
                max_gpu_slots=1,
                trials_per_object=1,
                place_trials_per_object=1,
                push_trials_per_object=1,
                seed=7,
                resume_state=True,
            )
            self.assertEqual(len(summary3["history"]), 3)
            self.assertEqual(int(summary3["history"][-1]["gen"]), 3)
            with open(metrics_p, "r", encoding="utf-8") as f:
                disk_json = json.load(f)
            self.assertEqual(len(disk_json["history"]), 3)
            self.assertIn("per_skill", disk_json["gen0_initial"])

    def test_evaluate_suite_summary_handles_nan_trials(self) -> None:
        synthetic_trials = [
            {
                "object": "box_flat",
                "skill": "pick",
                "tag": "val",
                "fitness": 8.0,
                "passed": True,
                "fake_lift": False,
                "any_nan": False,
                "hold_lift_cm": 10.0,
                "close_opp_deg": 150.0,
                "hard_case_id": "",
            },
            {
                "object": "box_flat",
                "skill": "pick",
                "tag": "val",
                "fitness": float("nan"),
                "passed": True,
                "fake_lift": True,
                "any_nan": True,
                "hold_lift_cm": float("nan"),
                "close_opp_deg": float("inf"),
                "hard_case_id": "",
            },
            {
                "object": "box_flat",
                "skill": "place",
                "tag": "val_place",
                "fitness": 6.0,
                "passed": True,
                "fake_lift": False,
                "any_nan": False,
                "hold_lift_cm": 0.0,
                "close_opp_deg": 0.0,
                "hard_case_id": "",
            },
            {
                "object": "sphere_small",
                "skill": "push",
                "tag": "val_push",
                "fitness": float("-inf"),
                "passed": False,
                "fake_lift": False,
                "any_nan": True,
                "hold_lift_cm": 0.0,
                "close_opp_deg": 0.0,
                "hard_case_id": "",
            },
        ]
        summary = _summarize_eval_trials(synthetic_trials)
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["nan_trials"], 2)
        self.assertEqual(summary["fake_lifts"], 0)
        self.assertAlmostEqual(summary["pass_rate"], 0.5, places=6)
        self.assertAlmostEqual(summary["mean_lift_cm"], 5.0, places=6)
        self.assertAlmostEqual(summary["mean_opp_deg"], 75.0, places=6)
        self.assertTrue(np.isfinite(summary["mean_fitness"]))
        self.assertTrue(np.isfinite(summary["per_object"]["box_flat"]["mean_lift_cm"]))
        self.assertTrue(np.isfinite(summary["per_skill"]["push"]["mean_fitness"]))
        dumped = json.dumps(summary, allow_nan=False)
        self.assertIn("nan_trials", dumped)


if __name__ == "__main__":
    unittest.main()
