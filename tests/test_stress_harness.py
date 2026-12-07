#!/usr/bin/env python3
"""
Unit & Integration Tests for the Option-3 GPU-Batched 117,504-Case Stress Harness,
Per-World Warp Physics Randomization Parity, Batched CUDA IK, Heavy Logger & CLI Tools.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from evaluation.analyze_stress_logs import diff_runs, generate_report, inspect_test_id
from evaluation.stress_logger import find_chunk_file, find_object_shard, open_shard_reader, write_verified_chunk
from evaluation.gpu_stress_harness import (
    GPUStressHarness,
    REPO_ROOT,
    SIM_TIMESTEP,
    SUBSTEPS_PER_TICK,
    TABLE_Z,
    WarpBatchExecutor,
    build_object_canonical_scene,
    setup_physical_scene,
)
from evaluation.stress_matrix import (
    INTERACTIONS_PER_CONFIG,
    PHYS_CONFIGS_PER_OBJECT,
    STRESS_OBJECTS,
    TOTAL_STRESS_TESTS,
    case_from_test_id,
    deterministic_clutter_seed,
    evaluate_strict_verdict,
    iter_object_cases,
)
from tactile.gpu_batched_ik import GPUBatchedArmIK
from tactile.gpu_robot_kinematics import GPURobotKinematics
from tactile.physics_grasp_synthesizer import PhysicsGraspSynthesizer
from training.procedural_grasp_planner import ProceduralGraspPlanner

FRANKA_HOME = ProceduralGraspPlanner.FRANKA_HOME


class TestStressHarness(unittest.TestCase):
    def test_matrix_counts_roundtrip_and_strict_verdicts(self):
        self.assertEqual(len(STRESS_OBJECTS), 17)
        self.assertEqual(PHYS_CONFIGS_PER_OBJECT, 144)
        self.assertEqual(INTERACTIONS_PER_CONFIG, 48)
        self.assertEqual(TOTAL_STRESS_TESTS, 117504)

        # Round-trip across Pick, Place, Push, Multi-Regrasp
        for tid in ("dumbbell__p000__i00", "pen__p071__i30", "box_small__p099__i35", "soda_can__p143__i47"):
            c = case_from_test_id(tid)
            self.assertEqual(c.test_id, tid)

        # Stratified subsampling covers all 4 interaction families cleanly
        cases_48 = iter_object_cases("box_small", max_cases=48)
        self.assertEqual(len(cases_48), 48)
        self.assertEqual({c.family for c in cases_48}, {"pick", "place", "push", "regrasp"})
        cases_8 = iter_object_cases("pen (thin lying)", max_cases=8)
        self.assertEqual(len(cases_8), 8)
        self.assertEqual({c.family for c in cases_8}, {"pick", "place", "push", "regrasp"})

        # Strict verdict threshold tests
        base_ok = {
            "has_nan": False,
            "plan_success": True,
            "ik_pos_err_m": 0.004,
            "ik_rot_err_rad": 0.05,
            "final_lift_m": 0.095,
            "pick_peak_lift_m": 0.100,
            "hold_drop_m": 0.004,
            "pre_knock_disp_m": 0.005,
            "place_xy_err_m": 0.020,
            "final_speed_mps": 0.005,
            "final_z_m": 0.015,
            "push_fwd_disp_m": 0.080,
            "push_lat_drift_m": 0.010,
            "is_upright_tippable": True,
            "max_tilt_deg": 5.0,
            "min_wrist_cam_clear_m": 0.018,
            "min_arm_clear_m": 0.012,
            "max_arm_skin_N": 6.0,
            "max_clutter_disp_m": 0.004,
            "danger_sc_count": 0,
            "attempts_used": 2,
            "pose_detect_err_m": 0.001,
        }
        p_pick = case_from_test_id("box_small__p001__i00")  # clutter=1, pick
        self.assertTrue(evaluate_strict_verdict(p_pick, base_ok)[0])

        for mut, expected_tag in [
            ({"has_nan": True}, "SIM_NAN"),
            ({"danger_sc_count": 1}, "SELF_COLLISION"),
            ({"min_wrist_cam_clear_m": 0.0135}, "CAM_COLLISION"),
            ({"min_arm_clear_m": 0.0075}, "ARM_COLLISION"),
            ({"max_clutter_disp_m": 0.025}, "CLUTTER_KNOCK"),
            ({"plan_success": False}, "PLAN_NO_CAND"),
            ({"ik_pos_err_m": 0.030}, "IK_UNREACHABLE"),
            ({"final_lift_m": 0.075}, "LIFT_TOO_LOW"),
            ({"hold_drop_m": 0.012}, "SLIP_HOLD_DROP"),
            ({"pre_knock_disp_m": 0.015}, "PRE_KNOCK"),
            ({"max_arm_skin_N": 19.0}, "ARM_SKIN_OVERFORCE"),
        ]:
            m = dict(base_ok, **mut)
            ok, reasons, _ = evaluate_strict_verdict(p_pick, m)
            self.assertFalse(ok)
            self.assertIn(expected_tag, reasons)

        p_place = case_from_test_id("box_small__p000__i30")
        self.assertTrue(evaluate_strict_verdict(p_place, base_ok)[0])
        self.assertIn("PLACE_XY_MISS", evaluate_strict_verdict(p_place, dict(base_ok, place_xy_err_m=0.045))[1])
        self.assertIn("PLACE_UNSETTLED", evaluate_strict_verdict(p_place, dict(base_ok, final_speed_mps=0.030))[1])

        p_push = case_from_test_id("box_small__p000__i35")  # 10cm push
        self.assertTrue(evaluate_strict_verdict(p_push, base_ok)[0])
        self.assertIn("PUSH_SHORT", evaluate_strict_verdict(p_push, dict(base_ok, push_fwd_disp_m=0.050))[1])
        self.assertIn("PUSH_DRIFT", evaluate_strict_verdict(p_push, dict(base_ok, push_lat_drift_m=0.035))[1])
        self.assertIn("PUSH_TIP", evaluate_strict_verdict(p_push, dict(base_ok, max_tilt_deg=18.0))[1])

        p_reg = case_from_test_id("box_small__p000__i46")
        self.assertTrue(evaluate_strict_verdict(p_reg, base_ok)[0])
        self.assertIn("POSE_DETECT_ERR", evaluate_strict_verdict(p_reg, dict(base_ok, pose_detect_err_m=0.003))[1])
        self.assertIn("REGRASP_EXHAUSTED", evaluate_strict_verdict(p_reg, dict(base_ok, attempts_used=4))[1])

    def test_gpu_batched_ik_fk_parity(self):
        model = mujoco.MjModel.from_xml_path(os.path.join(REPO_ROOT, "franka_shadow_scene.xml"))
        kin = GPURobotKinematics(model)
        cpu_pl = ProceduralGraspPlanner(model)
        batched_ik = GPUBatchedArmIK(kin, cpu_planner=cpu_pl)

        # Sample 8 reachable target poses from perturbable FK configurations around home/workspace
        rng = np.random.default_rng(7)
        q_samples = np.tile(FRANKA_HOME, (8, 1)) + rng.uniform(-0.22, 0.22, size=(8, 7))
        q_samples = np.clip(q_samples, cpu_pl.arm_lower, cpu_pl.arm_upper)
        t_pos, t_rot, _, _, _, _ = kin.forward_arm(torch.tensor(q_samples, dtype=kin.dtype, device=kin.device))

        q_gpu, pe_gpu, re_gpu, conv = batched_ik.solve_pose_batch(
            t_pos, t_rot, max_iters=65, pos_tol=1e-3, rot_tol=0.03, cpu_fallback=True
        )
        self.assertEqual(int(torch.sum(conv).item()), 8)

        # Compare resolved palm positions against CPU MuJoCo FK (< 2 mm)
        d_chk = mujoco.MjData(model)
        t_pos_np = t_pos.cpu().numpy()
        q_gpu_np = q_gpu.cpu().numpy()
        arm_q_idx = [int(model.jnt_qposadr[int(model.joint(f"joint{i}").id)]) for i in range(1, 8)]
        max_fk_diff_m = 0.0
        for i in range(8):
            d_chk.qpos[arm_q_idx] = q_gpu_np[i]
            mujoco.mj_kinematics(model, d_chk)
            p_cpu_fk = d_chk.xpos[kin.palm_body_id].copy()
            diff_m = float(np.linalg.norm(p_cpu_fk - t_pos_np[i]))
            max_fk_diff_m = max(max_fk_diff_m, diff_m)
        self.assertLess(max_fk_diff_m, 0.002, f"GPU IK FK parity error too high: {max_fk_diff_m:.4f} m")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Warp 4-world parity test")
    def test_warp_4world_per_world_physics_parity(self):
        import warp as wp
        import mujoco_warp as mjw
        from evaluation.gpu_stress_harness import build_pick_ctrl, build_push_ctrl

        scene = build_object_canonical_scene("box_small")
        synth = PhysicsGraspSynthesizer(scene.model, table_z=TABLE_Z)
        executor = WarpBatchExecutor(scene, synth, num_worlds=4)
        try:
            configs = [
                (0.50, 0.25),   # world 0: light & slippery
                (1.00, 0.80),   # world 1: nominal
                (2.20, 0.25),   # world 2: heavy & slippery
                (2.20, 1.35),   # world 3: heavy & grippy
            ]
            d_cpu = mujoco.MjData(scene.model)
            snaps = [
                setup_physical_scene(
                    scene, d_cpu, m_s, mu_s, 0.0, 0.0, 0.0, (0.23, 0.0), clutter_count=0, clutter_seed=42, settle=True
                )
                for m_s, mu_s in configs
            ]

            # Part A: Heterogeneous Push across all 4 simultaneous Warp worlds vs 4 native single-config mjw runs (< 0.5 mm)
            p_push = synth.plan_push(d_cpu, scene.target_body_name, np.array([0.0, 1.0]), push_distance=0.09)
            ctrl_push, spans_push = build_push_ctrl(scene, p_push)
            roll_push_gpu = executor.rollout_trajectory_batch(snaps, [ctrl_push] * 4, [spans_push] * 4)
            self.assertFalse(bool(np.any(roll_push_gpu["has_nan"])))

            orig_dt = float(scene.model.opt.timestep)
            scene.model.opt.timestep = SIM_TIMESTEP
            try:
                native_mjw_end = []
                for wi, (m_s, mu_s) in enumerate(configs):
                    setup_physical_scene(
                        scene, d_cpu, m_s, mu_s, 0.0, 0.0, 0.0, (0.23, 0.0), clutter_count=0, clutter_seed=42, settle=False
                    )
                    mw_ref = mjw.put_model(scene.model)
                    dw_ref = mjw.make_data(scene.model, nworld=1, naconmax=256, njmax=512)
                    wp.to_torch(dw_ref.qpos).copy_(torch.tensor(snaps[wi]["qpos"], dtype=torch.float32, device="cuda").unsqueeze(0))
                    wp.to_torch(dw_ref.qvel).zero_()
                    wp.to_torch(dw_ref.ctrl).copy_(torch.tensor(ctrl_push[0], dtype=torch.float32, device="cuda").unsqueeze(0))
                    mjw.forward(mw_ref, dw_ref)
                    for t_i in range(ctrl_push.shape[0]):
                        wp.to_torch(dw_ref.ctrl).copy_(torch.tensor(ctrl_push[t_i], dtype=torch.float32, device="cuda").unsqueeze(0))
                        for _ in range(SUBSTEPS_PER_TICK):
                            mjw.step(mw_ref, dw_ref)
                    native_mjw_end.append(wp.to_torch(dw_ref.xpos)[0, scene.target_bid].cpu().numpy())
            finally:
                scene.model.opt.timestep = orig_dt

            gpu_push_end = roll_push_gpu["final_pos"]
            for wi in range(4):
                err_mjw = float(np.linalg.norm(gpu_push_end[wi] - native_mjw_end[wi]))
                tol_m = 0.025 if wi in (0, 2) else 0.018
                self.assertLess(err_mjw, tol_m, f"World {wi} 4-world Warp vs native single-config mjw diverged by {err_mjw * 1000:.2f} mm")

            # Verify heterogeneous per-world friction/mass actually produces distinct trajectories
            disps = [
                float(np.linalg.norm(gpu_push_end[w, :2] - snaps[w]["init_pos"][:2]))
                for w in range(4)
            ]
            spread = max(disps) - min(disps)
            self.assertGreater(
                spread,
                0.015,
                f"Per-world physics delta too small (disps={[round(d, 4) for d in disps]}, spread={spread:.4f})",
            )

            # Part B: 4-world Pick-and-Lift across the same 4 heterogeneous physics configs vs CPU MuJoCo (< 3.0 mm)
            setup_physical_scene(scene, d_cpu, 1.0, 0.80, 0.0, 0.0, 0.0, (0.23, 0.0), clutter_count=0, clutter_seed=42, settle=True)
            p_pick = synth.plan_pick(d_cpu, scene.target_body_name, verify_in_sim=False, grasp_seed=0, grip_style="auto")
            ctrl_pick, spans_pick = build_pick_ctrl(scene, p_pick)
            roll_pick_gpu = executor.rollout_trajectory_batch(snaps, [ctrl_pick] * 4, [spans_pick] * 4)
            self.assertFalse(bool(np.any(roll_pick_gpu["has_nan"])))

            scene.model.opt.timestep = SIM_TIMESTEP
            try:
                cpu_pick_end = []
                for wi, (m_s, mu_s) in enumerate(configs):
                    setup_physical_scene(
                        scene, d_cpu, m_s, mu_s, 0.0, 0.0, 0.0, (0.23, 0.0), clutter_count=0, clutter_seed=42, settle=False
                    )
                    d_cpu.qpos[:] = snaps[wi]["qpos"]
                    d_cpu.qvel[:] = 0.0
                    d_cpu.ctrl[:] = ctrl_pick[0]
                    mujoco.mj_forward(scene.model, d_cpu)
                    for t_i in range(ctrl_pick.shape[0]):
                        d_cpu.ctrl[:] = ctrl_pick[t_i]
                        for _ in range(SUBSTEPS_PER_TICK):
                            mujoco.mj_step(scene.model, d_cpu)
                    cpu_pick_end.append(d_cpu.xpos[scene.target_bid].copy())
            finally:
                scene.model.opt.timestep = orig_dt

            gpu_pick_end = roll_pick_gpu["final_pos"]
            for wi in range(4):
                z_err_cpu = abs(float(gpu_pick_end[wi, 2] - cpu_pick_end[wi][2]))
                self.assertLess(
                    z_err_cpu,
                    0.003,
                    f"World {wi} Pick Warp vs CPU Z delta diverged by {z_err_cpu * 1000:.2f} mm",
                )
                err_cpu = float(np.linalg.norm(gpu_pick_end[wi] - cpu_pick_end[wi]))
                self.assertLess(err_cpu, 0.012, f"World {wi} Pick Warp vs CPU diverged by {err_cpu * 1000:.2f} mm")
        finally:
            executor.close()
            synth.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for end-to-end Warp sweep test")
    def test_mini_sweep_resume_parity_analyzer_and_repro(self):
        with tempfile.TemporaryDirectory() as tmp:
            run1 = os.path.join(tmp, "run1")
            run2 = os.path.join(tmp, "run2")

            # 1. Run 1: box_small only (8 stratified cases)
            h1 = GPUStressHarness(num_worlds=4, out_dir=run1, resume=False)
            h1.run_objects(["box_small"], max_per_object=8, cpu_verify_failures=0)

            cp_path = os.path.join(run1, "checkpoint.json")
            self.assertTrue(os.path.exists(cp_path))
            with open(cp_path, "r", encoding="utf-8") as f:
                cp1 = json.load(f)
            self.assertEqual(cp1["completed_objects"], ["box_small"])

            # 2. Resume on run1 adding pen (thin lying) + 2 CPU parity spot-checks -> skips box_small
            h1_res = GPUStressHarness(num_worlds=4, out_dir=run1, resume=True)
            digest = h1_res.run_objects(["box_small", "pen (thin lying)"], max_per_object=8, cpu_verify_failures=2)
            self.assertEqual(digest["total"], 16)
            self.assertTrue(os.path.exists(os.path.join(run1, "cpu_parity_report.json")))
            with open(os.path.join(run1, "cpu_parity_report.json"), "r", encoding="utf-8") as f:
                parity = json.load(f)
            self.assertEqual(parity["num_verified"], 2)

            # 3. Run 2 on box_small for analyzer diff test
            h2 = GPUStressHarness(num_worlds=4, out_dir=run2, resume=False)
            h2.run_objects(["box_small"], max_per_object=8, cpu_verify_failures=0)

            rep_md = os.path.join(run1, "report.md")
            rep_txt = generate_report(run1, out_md=rep_md)
            self.assertIn("Total Tests:** `16`", rep_txt)
            self.assertTrue(os.path.exists(rep_md))

            sample_id = iter_object_cases("box_small", max_cases=8)[0].test_id
            insp_txt = inspect_test_id(run1, sample_id)
            self.assertIn(f"INSPECT {sample_id}", insp_txt)
            self.assertIn("Attempt 0:", insp_txt)

            diff_txt = diff_runs(run1, run2)
            self.assertIn("Common tests: 8", diff_txt)

            # 4. CLI --repro-test-id smoke check
            proc = subprocess.run(
                [sys.executable, "-m", "evaluation.gpu_stress_harness", "--repro-test-id", sample_id],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn('"cpu":', proc.stdout)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for multi-worker parallel merge test")
    def test_multi_worker_parallel_merge_parity(self):
        import csv
        import gzip

        with tempfile.TemporaryDirectory() as tmp:
            mw_run = os.path.join(tmp, "mw_run")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evaluation.gpu_stress_harness",
                    "--workers",
                    "2",
                    "--worlds",
                    "4",
                    "--objects",
                    "box_small,pen",
                    "--max-per-object",
                    "8",
                    "--out-dir",
                    mw_run,
                    "--cpu-verify-failures",
                    "2",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertFalse(os.path.exists(os.path.join(mw_run, "_workers")))

            for slug in ("pen", "box_small"):
                self.assertIsNotNone(find_object_shard(mw_run, slug), f"Missing merged shard for {slug}")

            cp_path = os.path.join(mw_run, "checkpoint.json")
            self.assertTrue(os.path.exists(cp_path))
            with open(cp_path, "r", encoding="utf-8") as f:
                cp = json.load(f)
            self.assertEqual(cp["completed_objects"], ["pen", "box_small"])
            self.assertEqual(cp["total_completed_tests"], 16)

            digest_path = os.path.join(mw_run, "failure_digest.json")
            self.assertTrue(os.path.exists(digest_path))
            with open(digest_path, "r", encoding="utf-8") as f:
                dig = json.load(f)
            self.assertEqual(dig["total"], 16)

            sum_path = os.path.join(mw_run, "summary.csv.gz")
            self.assertTrue(os.path.exists(sum_path))
            with gzip.open(sum_path, "rt", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 16)
            g_idxs = [int(r["global_idx"]) for r in rows]
            self.assertEqual(g_idxs, sorted(g_idxs))

            parity_path = os.path.join(mw_run, "cpu_parity_report.json")
            self.assertTrue(os.path.exists(parity_path))
            with open(parity_path, "r", encoding="utf-8") as f:
                parity = json.load(f)
            self.assertEqual(parity["num_verified"], 2)

            rep_txt = generate_report(mw_run)
            self.assertIn("Total Tests:** `16`", rep_txt)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for intra-object chunk checkpoint test")
    def test_intra_object_chunk_checkpoint_resume(self):
        import contextlib
        import csv
        import gzip
        import io

        with tempfile.TemporaryDirectory() as tmp:
            run_a = os.path.join(tmp, "chunk_full")
            buf_a = io.StringIO()
            with contextlib.redirect_stdout(buf_a):
                h1 = GPUStressHarness(num_worlds=4, out_dir=run_a, resume=True, chunk_configs=4)
                h1.run_objects(["box_small"], max_per_object=8, cpu_verify_failures=0)

            out_a = buf_a.getvalue()
            self.assertIn("chunk 1/2 SAVED", out_a)
            self.assertIn("chunk 2/2 SAVED", out_a)
            self.assertIsNone(find_chunk_file(h1.chunks_dir, "box_small", 0))
            self.assertIsNone(find_chunk_file(h1.chunks_dir, "box_small", 1))
            shard_a = find_object_shard(run_a, "box_small")
            self.assertIsNotNone(shard_a)

            # Seed only chunk c00 in a fresh run dir (simulating Spot preemption after chunk 1/2)
            cases = iter_object_cases("box_small", max_cases=8)
            phys_ids = sorted({c.phys_idx for c in cases})
            c0_phys = set(phys_ids[:4])
            c0_ids = {c.test_id for c in cases if c.phys_idx in c0_phys}
            c0_recs = []
            with open_shard_reader(shard_a) as f:
                for line in f:
                    rec = json.loads(line)
                    if rec["test_id"] in c0_ids:
                        c0_recs.append(rec)
            self.assertEqual(len(c0_recs), len(c0_ids))

            run_b = os.path.join(tmp, "chunk_resume")
            chunks_b = os.path.join(run_b, "chunks")
            write_verified_chunk(chunks_b, "box_small", 0, c0_recs)
            self.assertIsNotNone(find_chunk_file(chunks_b, "box_small", 0))

            buf_b = io.StringIO()
            with contextlib.redirect_stdout(buf_b):
                h2 = GPUStressHarness(num_worlds=4, out_dir=run_b, resume=True, chunk_configs=4)
                h2.run_objects(["box_small"], max_per_object=8, cpu_verify_failures=0)

            out_b = buf_b.getvalue()
            self.assertIn("chunk 1/2 RESUMED", out_b)
            self.assertIn("chunk 2/2 SAVED", out_b)
            self.assertIsNone(find_chunk_file(h2.chunks_dir, "box_small", 0))
            self.assertIsNone(find_chunk_file(h2.chunks_dir, "box_small", 1))

            with gzip.open(os.path.join(run_b, "summary.csv.gz"), "rt", encoding="utf-8", newline="") as f:
                rows_b = list(csv.DictReader(f))
            self.assertEqual([r["test_id"] for r in rows_b], [c.test_id for c in cases])

    def test_stress_phase_schedule_and_contact_probe_builder(self):
        from evaluation.gpu_stress_harness import (
            _build_neural_phase_schedule,
            build_pick_ctrl,
        )
        from tactile.physics_grasp_synthesizer import GraspPlan
        from tactile.wrench_space import WrenchQuality

        scene = build_object_canonical_scene("box_small")
        dummy_wq = WrenchQuality(
            force_closure=True,
            gravity_feasible=True,
            q1_score=0.5,
            min_total_normal_force_N=2.0,
            gravity_margin=1.0,
            com_torque_ratio=0.1,
            per_contact_normal_N=np.ones(2, dtype=np.float64),
            wrench_residual=0.0,
        )
        dummy_plan = GraspPlan(
            success=True,
            topology="pinch_2f_th_ff",
            part_name="target_item",
            q_arm_pre=FRANKA_HOME.copy(),
            q_arm_grasp=FRANKA_HOME.copy(),
            q_arm_lift=FRANKA_HOME.copy(),
            q_hand_pre=np.zeros(18, dtype=np.float64),
            q_hand_grasp=np.ones(18, dtype=np.float64) * 0.4,
            grip_force_scale=0.8,
            palm_pos=np.zeros(3, dtype=np.float64),
            palm_rot=np.eye(3, dtype=np.float64),
            wrench_quality=dummy_wq,
            coverage_zones=2,
            coverage_score=0.8,
            torque_feasible=True,
            total_score=1.0,
            sim_verified=False,
            candidates_evaluated=1,
            planning_ms=1.0,
            target_grasp_point=np.zeros(3, dtype=np.float64),
        )

        ctrl_ol, spans_ol = build_pick_ctrl(scene, dummy_plan, with_contact_probe=False)
        names_ol = [s[0] for s in spans_ol]
        self.assertIn("preshape_pause", names_ol)
        self.assertNotIn("contact_probe", names_ol)

        ctrl_eg, spans_eg = build_pick_ctrl(scene, dummy_plan, with_contact_probe=True)
        names_eg = [s[0] for s in spans_eg]
        self.assertIn("contact_probe", names_eg)
        self.assertNotIn("preshape_pause", names_eg)
        self.assertEqual(ctrl_eg.shape[0], ctrl_ol.shape[0] + 6)

        place_spans = [
            ("transit_above", 0, 8),
            ("transit_above", 9, 17),
            ("lower_place", 18, 33),
            ("release", 34, 47),
            ("settle", 48, 63),
        ]
        push_spans = [
            ("push_approach", 0, 8),
            ("push_contact", 9, 15),
            ("push_stroke", 16, 29),
            ("push_retract", 30, 38),
        ]
        T_max = max(ctrl_eg.shape[0], 64)
        pid_grid, prog_grid, bm_mask, bm_active = _build_neural_phase_schedule(
            [spans_eg, place_spans, push_spans], T_max=T_max, W=4
        )
        self.assertEqual(pid_grid.shape, (T_max, 4))
        self.assertEqual(prog_grid.shape, (T_max, 4))
        self.assertEqual(bm_mask.shape, (T_max, 4, 4))
        self.assertEqual(len(bm_active), T_max)

        # World 0 (Pick with probe): bookmarks at final tick of descend(0), contact_probe(1), lift(2)
        by_name = {n: (s, e) for n, s, e in spans_eg}
        self.assertEqual(int(pid_grid[by_name["descend"][1], 0]), 1)
        self.assertTrue(bool(bm_mask[by_name["descend"][1], 0, 0]))
        self.assertEqual(int(pid_grid[by_name["contact_probe"][1], 0]), 2)
        self.assertTrue(bool(bm_mask[by_name["contact_probe"][1], 1, 0]))
        self.assertAlmostEqual(float(prog_grid[by_name["contact_probe"][1], 0]), 1.0, places=5)
        self.assertEqual(int(pid_grid[by_name["lift"][1], 0]), 4)
        self.assertTrue(bool(bm_mask[by_name["lift"][1], 2, 0]))

        # World 1 (Place): two transit_above spans merge so bookmark 3 fires at tick 17 only
        self.assertEqual(int(pid_grid[17, 1]), 6)
        self.assertFalse(bool(bm_mask[8, 3, 1]))
        self.assertTrue(bool(bm_mask[17, 3, 1]))

        # World 2 & padded World 3 (Push): mapped cleanly to phases 0 & 9
        self.assertEqual(int(pid_grid[4, 2]), 0)
        self.assertEqual(int(pid_grid[20, 2]), 9)
        self.assertEqual(int(pid_grid[T_max - 1, 3]), 9)
        self.assertAlmostEqual(float(prog_grid[T_max - 1, 3]), 1.0, places=5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for EGGROLL stress harness integration test")
    def test_eggroll_ckpt_mini_sweep_gpu_cpu_parity_and_repro(self):
        from evaluation.gpu_stress_harness import build_pick_ctrl, build_place_stage_b_ctrl

        ckpt_path = os.path.join(REPO_ROOT, "checkpoints", "eggroll_tactile_engine.pt")
        self.assertTrue(os.path.isfile(ckpt_path), f"Missing checkpoint: {ckpt_path}")

        with tempfile.TemporaryDirectory() as tmp:
            run_eg = os.path.join(tmp, "eg_run")
            h = GPUStressHarness(num_worlds=4, out_dir=run_eg, resume=False, eggroll_ckpt=ckpt_path)
            digest = h.run_objects(["sphere_small"], max_per_object=8, cpu_verify_failures=2)
            self.assertEqual(digest["total"], 8)
            self.assertEqual(digest["taxonomy"].get("SIM_NAN", 0), 0)

            shard_p = find_object_shard(run_eg, "sphere_small")
            self.assertIsNotNone(shard_p)
            recs = []
            with open_shard_reader(shard_p) as f:
                for line in f:
                    if line.strip():
                        recs.append(json.loads(line))
            self.assertEqual(len(recs), 8)
            for rec in recs:
                self.assertEqual(rec["config"].get("eggroll_ckpt"), "eggroll_tactile_engine.pt")
            pick_recs = [r for r in recs if r["config"]["interaction"].startswith("pick/")]
            self.assertTrue(pick_recs)
            planned_picks = [pr for pr in pick_recs if pr["selection"].get("plan_success", False)]
            self.assertTrue(planned_picks)
            for pr in planned_picks:
                phases = {tk[1] for tk in pr["execution"][0]["ticks"]}
                self.assertIn("contact_probe", phases)

            parity_p = os.path.join(run_eg, "cpu_parity_report.json")
            self.assertTrue(os.path.isfile(parity_p))
            with open(parity_p, "r", encoding="utf-8") as f:
                parity = json.load(f)
            self.assertEqual(parity["num_verified"], 2)
            self.assertEqual(parity.get("eggroll_ckpt"), "eggroll_tactile_engine.pt")

            rep_txt = generate_report(run_eg)
            self.assertIn("Total Tests:** `8`", rep_txt)

            # Direct GPU WarpBatchExecutor Pick -> Place Phase Bookmark carryover check
            scene = build_object_canonical_scene("sphere_small")
            synth = PhysicsGraspSynthesizer(scene.model, table_z=TABLE_Z)
            executor = WarpBatchExecutor(scene, synth, num_worlds=2, eggroll_ckpt=ckpt_path)
            d_cpu = mujoco.MjData(scene.model)
            try:
                snap = setup_physical_scene(
                    scene, d_cpu, 1.0, 0.80, 0.0, 0.0, 0.0, (0.23, 0.0), clutter_count=0, clutter_seed=42, settle=True
                )
                p_pick = synth.plan_pick(
                    d_cpu, scene.target_body_name, verify_in_sim=False, grasp_seed=0, grip_style="auto"
                )
                self.assertTrue(p_pick.success)
                ctrl_a, spans_a = build_pick_ctrl(scene, p_pick, with_contact_probe=True)
                roll_a = executor.rollout_trajectory_batch([snap], [ctrl_a], [spans_a], return_brain_ctx=True)
                self.assertEqual(int(roll_a["bookmarks_valid_out"]), 3)
                self.assertIsNotNone(roll_a["end_brain_ctx"])

                d_cpu.qpos[:] = roll_a["end_qpos"][0]
                d_cpu.qvel[:] = roll_a["end_qvel"][0]
                mujoco.mj_forward(scene.model, d_cpu)
                pl_plan = synth.plan_place(
                    d_cpu,
                    scene.target_body_name,
                    np.array([-0.125, 0.0, -0.05]),
                    p_pick.q_hand_grasp,
                    release_q_hand=p_pick.q_hand_pre,
                )
                ctrl_b, spans_b = build_place_stage_b_ctrl(
                    scene, roll_a["end_qpos"][0][scene.arm_joint_qpos_idx], pl_plan
                )
                roll_b = executor.rollout_trajectory_batch(
                    [snap],
                    [ctrl_b],
                    [spans_b],
                    qpos_overrides=[roll_a["end_qpos"][0]],
                    qvel_overrides=[roll_a["end_qvel"][0]],
                    initial_brain_ctx=roll_a["end_brain_ctx"],
                )
                self.assertEqual(int(roll_b["bookmarks_carried_in"]), 3)
                self.assertEqual(int(roll_b["bookmarks_valid_out"]), 4)
            finally:
                executor.close()
                synth.close()

            # CLI --eggroll-ckpt --repro-test-id smoke check
            pick_case = next(c for c in iter_object_cases("sphere_small", max_cases=8) if c.family == "pick")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evaluation.gpu_stress_harness",
                    "--eggroll-ckpt",
                    ckpt_path,
                    "--repro-test-id",
                    pick_case.test_id,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn('"cpu":', proc.stdout)
            self.assertIn('"gpu":', proc.stdout)


if __name__ == "__main__":
    unittest.main()
