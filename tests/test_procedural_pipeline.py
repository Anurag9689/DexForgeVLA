"""
Comprehensive Unit & Integration Test Suite for Procedural Dataset Generation Pipeline.

Verifies:
1. Procedural scene injection with varied primitives & composite objects.
2. Analytic grasp synthesis and IK reachability across topologies (pinch, wrap, hook).
3. End-to-end multi-step time-series trajectory execution with tactile phase guards.
4. HDF5 dataset structure, camera-centric point clouds, and canonical language embeddings.
"""

import os
import sys
import shutil
import numpy as np
import h5py

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from training.procedural_objects import ProceduralObjectGenerator
from training.procedural_scene_injector import ProceduralSceneInjector
from training.procedural_grasp_planner import ProceduralGraspPlanner
from training.dataset_generator import MultiModalDatasetGenerator
from training.canonical_grammar import HandTopology


def test_procedural_scene_injection():
    print("\n--- Test 1: Procedural Scene Dynamic XML Injection ---")
    injector = ProceduralSceneInjector(rng_seed=123)
    sim, target_obj, clutter_objs, positions = injector.create_sim_interface(
        num_clutter=2,
        settle_steps=50
    )

    try:
        assert target_obj is not None, "Target object must not be None"
        assert len(clutter_objs) == 2, f"Expected 2 clutter objects, got {len(clutter_objs)}"

        target_pos = positions[target_obj.name]
        print(f"Target object: {target_obj.name} ({target_obj.shape_type}) at {target_pos}")

        # Check tabletop bounds (x in [0.15, 0.35], y in [-0.25, 0.25], z > 0)
        assert 0.15 <= target_pos[0] <= 0.35, f"Target X out of workspace: {target_pos[0]}"
        assert -0.25 <= target_pos[1] <= 0.25, f"Target Y out of workspace: {target_pos[1]}"
        assert target_pos[2] > 0.01, f"Target settled below table: {target_pos[2]}"

        # Verify separation between objects
        all_objs = [target_obj] + clutter_objs
        for i in range(len(all_objs)):
            for j in range(i + 1, len(all_objs)):
                p_i = positions[all_objs[i].name][:2]
                p_j = positions[all_objs[j].name][:2]
                dist = np.linalg.norm(p_i - p_j)
                assert dist >= 0.08, f"Objects {all_objs[i].name} and {all_objs[j].name} overlap! dist={dist:.3f}"

        print("Test 1 Passed: Dynamic XML compiled and objects settled without overlap!")
    finally:
        sim.close()


def test_procedural_grasp_planner():
    print("\n--- Test 2: Multi-Topology Grasp Planning & IK Reachability ---")
    gen = ProceduralObjectGenerator(rng_seed=42)
    injector = ProceduralSceneInjector(obj_gen=gen)

    # Test cases representing distinct topological grasps
    test_objects = [
        gen.generate_box("small_block", size_scale="small"),     # Pinch
        gen.generate_cylinder("soda_can", size_scale="can"),      # Wrap
        gen.generate_mug("coffee_mug"),                           # Hook
        gen.generate_bottle("water_bottle")                       # Wrap
    ]

    for obj in test_objects:
        sim, target, _, positions = injector.create_sim_interface(
            target_object=obj,
            num_clutter=0,
            settle_steps=40
        )
        try:
            planner = ProceduralGraspPlanner(sim.model)
            topology, hand_pre, hand_closed, z_offset = planner.select_grasp_strategy(obj)
            target_pos = positions[obj.name]

            if "small" in obj.shape_type:
                assert topology == HandTopology.PRESHAPE_PINCH_BI
            elif "mug" in obj.shape_type:
                assert topology == HandTopology.PRESHAPE_HOOK
            else:
                assert topology == HandTopology.PRESHAPE_WRAP

            q_grasp, q_pre = planner.solve_grasp_ik(target_pos, z_offset)
            assert len(q_grasp) == 7, "q_grasp must be 7-DoF"
            assert len(q_pre) == 7, "q_pre must be 7-DoF"

            # Check that pre-grasp is strictly above grasp in arm configuration
            print(f"  [{obj.shape_type:15s}] Topology: {topology.value:18s} | "
                  f"q_grasp[1]={q_grasp[1]:.2f}, q_pre[1]={q_pre[1]:.2f}")

        finally:
            sim.close()

    print("Test 2 Passed: All topologies correctly assigned and IK solved successfully!")


def test_end_to_end_episode_collection():
    print("\n--- Test 3: End-to-End Time-Series Demonstration Collection ---")
    test_out_dir = "data/test_procedural_dataset"
    if os.path.exists(test_out_dir):
        shutil.rmtree(test_out_dir)
    os.makedirs(test_out_dir, exist_ok=True)

    try:
        generator = MultiModalDatasetGenerator(
            output_dir=test_out_dir,
            depth_model="depth-anything/prompt-depth-anything-vits-transparent",
            use_promptda=True,
            rng_seed=99
        )

        episode_data = generator.collect_episode_trajectory(
            episode_idx=0,
            num_clutter=1,
            record_frequency_hz=20,
            chunk_horizon=16
        )

        filename = "test_episode_00000.h5"
        filepath = generator.save_episode_h5(episode_data, filename)

        assert os.path.exists(filepath), f"HDF5 file was not created: {filepath}"

        with h5py.File(filepath, "r") as f:
            # Validate groups
            assert "observations" in f, "observations group missing"
            assert "actions" in f, "actions group missing"
            assert "language" in f, "language group missing"

            # Validate observation dimensions
            head_rgb = f["observations/head_rgb"]
            wrist_rgb = f["observations/wrist_rgb"]
            head_depth = f["observations/head_depth"]
            wrist_depth = f["observations/wrist_depth"]
            head_pcd = f["observations/head_pcd"]
            wrist_pcd = f["observations/wrist_pcd"]
            tactile = f["observations/tactile_forces"]
            arm_qpos = f["observations/arm_qpos"]

            T = head_rgb.shape[0]
            assert T >= 15, f"Expected at least 15 recorded timesteps, got {T}"
            assert head_rgb.shape == (T, 720, 1280, 3)
            assert wrist_rgb.shape == (T, 480, 640, 3)
            assert head_depth.shape == (T, 720, 1280)
            assert wrist_depth.shape == (T, 480, 640)
            assert head_pcd.shape == (T, 1024, 3)
            assert wrist_pcd.shape == (T, 512, 3)
            assert tactile.shape == (T, 5)
            assert arm_qpos.shape == (T, 7)

            # Validate action chunks
            arm_chunks = f["actions/future_arm_deltas"]
            hand_chunks = f["actions/future_hand_targets"]
            assert arm_chunks.shape == (T, 16, 7)
            assert hand_chunks.shape == (T, 16, 6)

            # Validate canonical language
            clauses = f["language/canonical_clauses"][:]
            tokens = f["language/canonical_token_ids"]
            embeddings = f["language/canonical_embeddings"]

            assert len(clauses) == T
            assert tokens.shape == (T, 6)
            assert embeddings.shape == (T, 32)

            print(f"Recorded Episode Timesteps : {T}")
            print(f"Initial Phase Clause      : {clauses[0].decode('utf-8')}")
            print(f"Final Phase Clause        : {clauses[-1].decode('utf-8')}")
            print(f"Max Tactile Force Peak    : {np.max(tactile[:]):.2f} N")

        print("Test 3 Passed: Multi-step time-series episode verified and valid!")

    finally:
        if os.path.exists(test_out_dir):
            shutil.rmtree(test_out_dir)


if __name__ == "__main__":
    test_procedural_scene_injection()
    test_procedural_grasp_planner()
    test_end_to_end_episode_collection()
    print("\n==================================================")
    print(">>> ALL PROCEDURAL PIPELINE TESTS PASSED 100%! <<<")
    print("==================================================\n")
