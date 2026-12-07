"""
Unit & Smoke Tests for M2 Pipeline: Anti-Cheat Fitness, Hard-Case Replay Pool,
Chunked GPU `WarpEvolutionEnv`, and 2-Generation EGGROLL Optimization Loop.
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

from evolution.eggroll import EggrollOptimizer
from evolution.fitness import PickEpisodeMetrics, compute_pick_fitness
from evolution.replay_pool import HardCasePool, HardCaseRecord
from evolution.tactile_engine import PhaseTactileConfig, PhaseTactileNeuralEngine
from evolution.warp_es_env import JitteredTrial, WarpEvolutionEnv


class TestEggrollM2Pipeline(unittest.TestCase):
    def test_fitness_blocks_single_finger_cheat_and_rewards_two_sided_shake_survival(self) -> None:
        # [0]=honest 2-sided shake survivor, [1]=fake high single-finger lift, [2]=failed drop
        m = PickEpisodeMetrics(
            pre_knock_disp_m=torch.tensor([0.004, 0.004, 0.025]),
            contact_probe_touch_digits=torch.tensor([0.9, 0.3, 0.2]),
            contact_probe_opp_score=torch.tensor([0.9, 0.0, 0.0]),
            contact_probe_balance=torch.tensor([0.8, 0.0, 0.0]),
            contact_probe_two_sided_frac=torch.tensor([0.8, 0.0, 0.0]),
            close_two_sided_frac=torch.tensor([1.0, 0.0, 0.0]),
            close_opp_score=torch.tensor([0.95, 0.0, 0.0]),
            close_balance=torch.tensor([0.85, 0.0, 0.0]),
            lift_height_m=torch.tensor([0.11, 0.12, 0.01]),
            lift_two_sided_frac=torch.tensor([1.0, 0.08, 0.0]),
            hold_final_lift_m=torch.tensor([0.10, 0.11, 0.00]),
            hold_two_sided_frac=torch.tensor([1.0, 0.0, 0.0]),
            hold_end_two_sided=torch.tensor([True, False, False]),
            peak_hand_force_N=torch.tensor([18.0, 14.0, 8.0]),
            peak_arm_skin_N=torch.tensor([0.0, 0.0, 0.0]),
            wiggle_quiet_penalty=torch.tensor([0.05, 0.4, 0.0]),
            nudge_jerk_penalty=torch.tensor([0.01, 0.02, 0.0]),
            any_nan=torch.tensor([False, False, False]),
        )
        res = compute_pick_fitness(m)
        self.assertTrue(bool(res.passed_pick_shake[0].item()))
        self.assertFalse(bool(res.fake_single_finger_lift[0].item()))
        self.assertFalse(bool(res.passed_pick_shake[1].item()))
        self.assertTrue(bool(res.fake_single_finger_lift[1].item()))
        self.assertEqual(float(res.valid_lift_gate[1].item()), 0.0)
        self.assertGreater(float(res.total_fitness[0].item()), float(res.total_fitness[1].item()) + 7.0)
        self.assertGreater(float(res.total_fitness[0].item()), 8.0)

    def test_hard_case_replay_pool_logging_and_weighted_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            pool = HardCasePool(root_dir=tmpd, max_cases=10)
            r_hard = HardCaseRecord.create(
                object_name="pen",
                failure_reason="1finger_cheat",
                aim_jitter_xy_m=(0.007, -0.005),
                aim_jitter_yaw_deg=6.0,
                weight=3.0,
            )
            r_easy = HardCaseRecord.create(
                object_name="box_small",
                failure_reason="slip",
                weight=0.5,
            )
            pool.log_case(r_hard)
            pool.log_case(r_easy)
            # Mark easy solved 4 times so hard gets sampled much more frequently
            for _ in range(4):
                pool.record_outcome(r_easy.case_id, passed=True)
            pool.record_outcome(r_hard.case_id, passed=False)

            loaded = pool.load_cases()
            self.assertEqual(len(loaded), 2)
            pen_only = pool.load_cases(object_filter=["pen"])
            self.assertEqual(len(pen_only), 1)

            rng = np.random.default_rng(12)
            draws = pool.sample_weighted(80, rng=rng, skill="pick")
            n_hard = sum(1 for d in draws if d.case_id == r_hard.case_id)
            self.assertGreater(n_hard, 60)

    def test_warp_es_env_chunked_rollout_and_two_gen_smoke(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for WarpEvolutionEnv smoke test")

        torch.manual_seed(42)
        env = WarpEvolutionEnv(object_names=("pen",), chunk_worlds=8, seed=42, device="cuda")
        try:
            brain = PhaseTactileNeuralEngine(PhaseTactileConfig()).cuda().eval()
            opt = EggrollOptimizer(brain, lr=2e-3)

            trial = JitteredTrial(object_name="pen", scenario_id=0, dx_m=0.004, dy_m=-0.003, dyaw_rad=0.05)
            # Test deterministic open-loop rollout & chunked population eval (P=16 in 2 chunks of W=8)
            val_ol = env.evaluate_suite(None, [trial], use_brain=False)
            self.assertEqual(val_ol["n"], 1)
            self.assertTrue(np.isfinite(val_ol["mean_fitness"]))

            rng = np.random.default_rng(5)
            w_before = brain.out_head.weight.detach().clone()
            for _ in range(2):
                pair_seeds = [int(s) for s in rng.integers(1, 1_000_000, size=8)]
                pop = env.evaluate_population(brain, [trial, trial], pair_seeds, sigma=0.03)
                self.assertEqual(pop["fitness_plus"].shape, (8,))
                self.assertTrue(torch.isfinite(pop["fitness_plus"]).all())
                self.assertTrue(torch.isfinite(pop["fitness_minus"]).all())
                opt.step(
                    pair_seeds,
                    pop["fitness_plus"],
                    pop["fitness_minus"],
                    sigma=0.03,
                    group_ids=pop["group_ids"],
                )

            self.assertGreater(float((brain.out_head.weight - w_before).abs().max().item()), 1e-6)
            with tempfile.TemporaryDirectory() as tmpd:
                ckpt = os.path.join(tmpd, "smoke.pt")
                brain.save_checkpoint(ckpt, metadata={"smoke": True})
                reloaded, meta = PhaseTactileNeuralEngine.load_checkpoint(ckpt, device="cuda")
                self.assertTrue(meta["smoke"])
                self.assertLess(
                    float((reloaded.out_head.weight - brain.out_head.weight).abs().max().item()),
                    1e-7,
                )
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
