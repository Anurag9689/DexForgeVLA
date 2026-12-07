"""
Unit Tests for M1 Native PyTorch-CUDA EGGROLL, Hybrid Tactile Brain,
148D Sensor CPU/GPU Parity, KV-Cache Equivalence, and Noisy-Contact ES Toy Control.
"""

import math
import os
import sys
import tempfile
import unittest

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evolution.eggroll import (
    EggrollLinear,
    EggrollOptimizer,
    assign_eggroll_layer_ids,
    centered_rank_fitness,
    dequantize_linear_int8,
    prepare_perturbation_cache,
    quantize_linear_int8,
    stateless_normal,
)
from evolution.tactile_engine import (
    PhaseTactileConfig,
    PhaseTactileNeuralEngine,
    SensorLayout,
    apply_reflex_and_wiggle,
    build_sensor_obs_148d_cpu,
    build_sensor_obs_148d_gpu,
)
from grabability.vector_fields import DEFAULT_XML_PATH


class TestEggrollCore(unittest.TestCase):
    def test_stateless_normal_cpu_cuda_parity_and_stats(self) -> None:
        seeds = [11, 202, 9991, 42]
        z_cpu = stateless_normal(seeds, layer_salt=37, shape_tail=(128, 64), device="cpu")
        self.assertTrue(torch.isfinite(z_cpu).all())
        self.assertAlmostEqual(float(z_cpu.mean().item()), 0.0, delta=0.05)
        self.assertAlmostEqual(float(z_cpu.std().item()), 1.0, delta=0.05)

        if torch.cuda.is_available():
            z_gpu = stateless_normal(seeds, layer_salt=37, shape_tail=(128, 64), device="cuda")
            max_diff = float((z_cpu - z_gpu.cpu()).abs().max().item())
            self.assertLess(max_diff, 1e-5)

    def test_eggroll_linear_low_rank_matches_dense(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            torch.manual_seed(0)
            layer = EggrollLinear(32, 48, rank=2, bias=True, layer_id=3).to(dev)
            pair_seeds = [10, 20, 30, 40]
            seeds = [10, 10, 20, 20, 30, 30, 40, 40]
            signs = [1.0, -1.0] * 4
            sigma = 0.05

            A_pair, B_pair, eb_pair = layer.sample_pair_factors(pair_seeds, device=dev, dtype=torch.float32)
            factors = layer.make_world_factors(seeds, signs, sigma=sigma, device=dev, dtype=torch.float32)
            cache = prepare_perturbation_cache(nn.Sequential(layer), seeds, signs, sigma=sigma, device=dev)

            x2 = torch.randn(8, 32, device=dev)
            y2_lr = layer(x2, pert_cache=cache)

            y2_dense = torch.empty_like(y2_lr)
            for w in range(8):
                k = w // 2
                sg = signs[w]
                W_w = layer.weight + (sg * sigma / math.sqrt(2.0)) * (A_pair[k] @ B_pair[k].T)
                b_w = layer.bias + (sg * sigma) * eb_pair[k]
                y2_dense[w] = F.linear(x2[w : w + 1], W_w, b_w).squeeze(0)
            self.assertLess(float((y2_lr - y2_dense).abs().max().item()), 1e-5)

            # Check 3D sequence batch too
            x3 = torch.randn(8, 5, 32, device=dev)
            y3_lr = layer(x3, pert_cache=cache)
            y3_dense = torch.empty_like(y3_lr)
            for w in range(8):
                k = w // 2
                sg = signs[w]
                W_w = layer.weight + (sg * sigma / math.sqrt(2.0)) * (A_pair[k] @ B_pair[k].T)
                b_w = layer.bias + (sg * sigma) * eb_pair[k]
                y3_dense[w] = F.linear(x3[w], W_w, b_w)
            self.assertLess(float((y3_lr - y3_dense).abs().max().item()), 1e-5)
            self.assertEqual(factors.A.shape, (8, 48, 2))

    def test_hybrid_brain_kv_cache_and_bookmarks_and_int8(self) -> None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(7)
        brain = PhaseTactileNeuralEngine(PhaseTactileConfig()).to(dev).eval()
        n_params = brain.count_parameters()
        self.assertGreater(n_params, 150_000)
        self.assertLess(n_params, 400_000)

        B, T = 4, 36
        obs_seq = torch.randn(B, T, 148, device=dev)
        phase_seq = torch.randint(0, 10, (B, T), device=dev)

        with torch.no_grad():
            seq_out = brain.forward_sequence(obs_seq, phase_seq)
            state = brain.init_state(B, device=dev)
            step_outs = []
            for t in range(T):
                out_t, state = brain.step(obs_seq[:, t, :], phase_seq[:, t], state)
                step_outs.append(out_t)
            step_stack = torch.stack(step_outs, dim=1)

        max_kv_diff = float((seq_out - step_stack).abs().max().item())
        self.assertLess(max_kv_diff, 1e-5, f"KV cache step vs forward_sequence diff={max_kv_diff}")

        # Test Phase Bookmark injection modifies downstream output meaningfully
        with torch.no_grad():
            st_a = brain.init_state(1, device=dev)
            st_b = brain.init_state(1, device=dev)
            for t in range(4):
                _, st_a = brain.step(obs_seq[:1, t, :], phase_seq[:1, t], st_a)
                _, st_b = brain.step(obs_seq[:1, t, :], phase_seq[:1, t], st_b)
            st_b = brain.save_phase_bookmark(st_b, slot_idx=1)
            q_obs = obs_seq[:1, 4, :]
            q_ph = phase_seq[:1, 4]
            out_no_bm, _ = brain.step(q_obs, q_ph, st_a)
            out_with_bm, _ = brain.step(q_obs, q_ph, st_b)
        self.assertGreater(float((out_with_bm - out_no_bm).abs().max().item()), 1e-4)

        # Checkpoint save/load & INT8 quantization helper
        with tempfile.TemporaryDirectory() as tmpd:
            ckpt_path = os.path.join(tmpd, "brain.pt")
            brain.save_checkpoint(ckpt_path, metadata={"gen": 3})
            loaded, meta = PhaseTactileNeuralEngine.load_checkpoint(ckpt_path, device=dev)
            self.assertEqual(meta["gen"], 3)
            with torch.no_grad():
                out_reload = loaded.forward_sequence(obs_seq, phase_seq)
            self.assertLess(float((out_reload - seq_out).abs().max().item()), 1e-6)

        w = brain.in_proj.weight.detach()
        wq, wscales = quantize_linear_int8(w)
        self.assertEqual(wq.dtype, torch.int8)
        w_rec = dequantize_linear_int8(wq, wscales, dtype=w.dtype)
        tol = float(wscales.max().item()) * 0.55
        self.assertLessEqual(float((w - w_rec).abs().max().item()), tol)

    def test_sensor_148d_and_brain_gpu_cpu_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available for mujoco_warp 148D parity test")
        import warp as wp
        import mujoco_warp as mjw

        model = mujoco.MjModel.from_xml_path(DEFAULT_XML_PATH)
        layout = SensorLayout.from_model(model)
        data_cpu = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data_cpu, 0)
        # Set non-trivial velocities/actuator targets (close fingers so <touch>/torques are non-zero)
        data_cpu.ctrl[7:25] = 0.65
        for _ in range(10):
            mujoco.mj_step(model, data_cpu)

        wp.config.quiet = True
        wp.init()
        W = 2
        mw = mjw.put_model(model)
        dw = mjw.make_data(model, nworld=W, naconmax=256, njmax=512)
        for wid in range(W):
            wp.to_torch(dw.qpos)[wid].copy_(torch.tensor(data_cpu.qpos, dtype=torch.float32, device="cuda"))
            wp.to_torch(dw.qvel)[wid].copy_(torch.tensor(data_cpu.qvel, dtype=torch.float32, device="cuda"))
            wp.to_torch(dw.ctrl)[wid].copy_(torch.tensor(data_cpu.ctrl, dtype=torch.float32, device="cuda"))
        mjw.forward(mw, dw)
        wp.synchronize()

        for _ in range(4):
            mujoco.mj_step(model, data_cpu)
            mjw.step(mw, dw)
        wp.synchronize()

        prev_cpu = torch.zeros(1, 28, dtype=torch.float32, device="cpu")
        prev_gpu = torch.zeros(W, 28, dtype=torch.float32, device="cuda")
        base_cpu = torch.tensor(data_cpu.ctrl[:25], dtype=torch.float32).unsqueeze(0)
        base_gpu = base_cpu.to("cuda").expand(W, -1)

        obs_cpu, tlog_cpu = build_sensor_obs_148d_cpu(
            data_cpu, layout, prev_cpu, base_cpu, phase_progress=0.5, wiggle_phase_rad=1.2, device="cpu"
        )
        obs_gpu, tlog_gpu = build_sensor_obs_148d_gpu(
            dw,
            layout,
            prev_gpu,
            base_gpu,
            phase_progress=torch.full((W,), 0.5, device="cuda"),
            wiggle_phase_rad=torch.full((W,), 1.2, device="cuda"),
            n_worlds=W,
            device="cuda",
        )
        max_obs_diff = float((obs_cpu - obs_gpu[:1].cpu()).abs().max().item())
        self.assertLess(max_obs_diff, 1e-4, f"148D sensor CPU vs GPU mismatch: {max_obs_diff}")
        self.assertLess(float((tlog_cpu - tlog_gpu[:1].cpu()).abs().max().item()), 1e-4)

        torch.manual_seed(9)
        brain_cpu = PhaseTactileNeuralEngine(PhaseTactileConfig()).cpu().eval()
        brain_gpu = PhaseTactileNeuralEngine(PhaseTactileConfig()).cuda().eval()
        brain_gpu.load_state_dict(brain_cpu.state_dict())

        with torch.no_grad():
            st_c = brain_cpu.init_state(1, "cpu")
            st_g = brain_gpu.init_state(W, "cuda")
            out_c, _ = brain_cpu.step(obs_cpu, torch.tensor([2]), st_c)
            out_g, _ = brain_gpu.step(obs_gpu, torch.tensor([2, 2], device="cuda"), st_g)
            cmd_c, _, dial_c, _ = apply_reflex_and_wiggle(
                out_c,
                base_cpu,
                base_cpu,
                torch.zeros_like(base_cpu),
                torch.tensor([2]),
                torch.tensor([1.2]),
                layout,
            )
            cmd_g, _, dial_g, _ = apply_reflex_and_wiggle(
                out_g,
                base_gpu,
                base_gpu,
                torch.zeros_like(base_gpu),
                torch.tensor([2, 2], device="cuda"),
                torch.tensor([1.2, 1.2], device="cuda"),
                layout,
            )
        self.assertLess(float((cmd_c - cmd_g[:1].cpu()).abs().max().item()), 1e-4)
        self.assertLess(float((dial_c - dial_g[:1].cpu()).abs().max().item()), 1e-4)

    def test_eggroll_es_solves_noisy_contact_toy_task(self) -> None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(123)

        class _ToyPolicy(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.l1 = EggrollLinear(4, 32, rank=2)
                self.l2 = EggrollLinear(32, 2, rank=2)
                assign_eggroll_layer_ids(self)

            def forward(self, x: torch.Tensor, pert_cache=None) -> torch.Tensor:
                h = torch.tanh(self.l1(x, pert_cache))
                return self.l2(h, pert_cache)

        policy = _ToyPolicy().to(dev)
        opt = EggrollOptimizer(policy, lr=0.02)
        P = 32
        K = P // 2
        sigma = 0.05

        def _eval_toy(pert_cache, x_obs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                pred = torch.tanh(policy(x_obs, pert_cache=pert_cache))
                err = torch.linalg.norm(pred - target, dim=-1)
                # Piecewise-discontinuous "contact valley" reward (steps at 0.35 and 0.15)
                contact_bonus = (err < 0.35).to(torch.float32) * 1.0 + (err < 0.15).to(torch.float32) * 1.5
                return contact_bonus - 2.0 * err

        # Fixed held-out test batch for tracking improvement
        eval_x = torch.randn(64, 4, device=dev)
        eval_tgt = torch.stack(
            [torch.tanh(eval_x[:, 0] - 0.5 * eval_x[:, 1]), torch.tanh(0.6 * eval_x[:, 2] + eval_x[:, 3])],
            dim=-1,
        )
        init_score = float(_eval_toy(None, eval_x, eval_tgt).mean().item())

        rng = np.random.default_rng(77)
        # Sanity check centered_rank_fitness with ties and order
        tied = torch.tensor([1.0, 2.0, 2.0, 5.0])
        r = centered_rank_fitness(tied)
        self.assertAlmostEqual(float(r[0].item()), -0.5, places=6)
        self.assertAlmostEqual(float(r[1].item()), float(r[2].item()), places=6)
        self.assertAlmostEqual(float(r[3].item()), +0.5, places=6)

        for _gen in range(80):
            pair_seeds = [int(s) for s in rng.integers(1, 2_000_000, size=K)]
            # 2 scene groups, each evaluating a common-random-number batch of 16 inputs per world
            gids = torch.arange(K, device=dev) % 2
            sx = torch.randn(2, 16, 4, device=dev)
            st = torch.stack(
                [torch.tanh(sx[:, :, 0] - 0.5 * sx[:, :, 1]), torch.tanh(0.6 * sx[:, :, 2] + sx[:, :, 3])],
                dim=-1,
            )
            x_w = torch.cat([sx[gids], sx[gids]], dim=0)
            t_w = torch.cat([st[gids], st[gids]], dim=0)
            seeds_all = pair_seeds + pair_seeds
            signs_all = [1.0] * K + [-1.0] * K
            cache = prepare_perturbation_cache(policy, seeds_all, signs_all, sigma=sigma, device=dev)
            fit_all = _eval_toy(cache, x_w, t_w).mean(dim=-1)
            opt.step(pair_seeds, fit_all[:K], fit_all[K:], sigma=sigma, group_ids=gids)

        final_score = float(_eval_toy(None, eval_x, eval_tgt).mean().item())
        self.assertGreater(final_score, init_score + 2.5, f"EGGROLL ES failed to improve: {init_score:.2f} -> {final_score:.2f}")
        self.assertGreater(final_score, 1.2)


if __name__ == "__main__":
    unittest.main()
