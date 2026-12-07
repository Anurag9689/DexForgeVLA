"""
End-to-End Procedural Dataset Generator for Dexterous Robot Learning.

Coordinates:
- Dynamic procedural object injection (primitives & composites across scales).
- Analytic grasp planning with multi-topology pre-shapes (pinch, wrap, hook).
- 5-phase tactile-guarded continuous trajectory execution.
- Head camera + D405 Wrist camera RGB-D captures.
- RealSense noise degradation and official PromptDA depth refinement.
- Camera-centric 3D point cloud generation in native optical coordinates.
- 5-digit tactile sensory contact telemetry.
- Grounded canonical manipulation language annotations and 32D conditioning vectors.
"""

import os
import time
import math
import h5py
import numpy as np
import torch
import mujoco
from typing import Dict, List, Optional, Tuple, Any

from mujoco_interface import MuJoCoInterface
from training.procedural_objects import ProceduralObjectGenerator, GeneratedObject
from training.procedural_scene_injector import ProceduralSceneInjector
from training.procedural_grasp_planner import ProceduralGraspPlanner
from training.depth_enhancement import DepthEnhancementPipeline
from training.canonical_grammar import (
    CanonicalClause, CanonicalConditioningEmbedding, VOCABULARY_MAPS
)


class MultiModalDatasetGenerator:
    """Automated multi-modal demonstration generator for dexterous manipulation."""

    def __init__(self,
                 output_dir: str = "data/procedural_dataset",
                 base_xml_path: str = "franka_shadow_scene.xml",
                 depth_model: str = "depth-anything/prompt-depth-anything-vits-transparent",
                 use_promptda: bool = True,
                 rng_seed: Optional[int] = None):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.base_xml_path = base_xml_path

        self.obj_gen = ProceduralObjectGenerator(rng_seed=rng_seed)
        self.injector = ProceduralSceneInjector(
            base_xml_path=base_xml_path,
            obj_gen=self.obj_gen,
            rng_seed=rng_seed
        )

        self.use_promptda = use_promptda
        if self.use_promptda:
            self.depth_pipe = DepthEnhancementPipeline(model_name=depth_model)
        else:
            self.depth_pipe = None

        # 32D canonical conditioning vector embedder
        self.cond_embedder = CanonicalConditioningEmbedding(embed_dim=8, output_dim=32).eval()

    def _embed_clause(self, clause: CanonicalClause) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (6D integer token ids, 32D dense float embedding)."""
        token_dict = clause.to_token_ids()
        token_ids_arr = np.array([
            token_dict["arm_verb"],
            token_dict["arm_anchor"],
            token_dict["compliance"],
            token_dict["hand_action"],
            token_dict["hand_target"],
            token_dict["guard"]
        ], dtype=np.int32)

        tensor_dict = {k: torch.tensor([v], dtype=torch.long) for k, v in token_dict.items()}
        with torch.no_grad():
            vec = self.cond_embedder(tensor_dict)[0].cpu().numpy().astype(np.float32)

        return token_ids_arr, vec

    def _sample_fixed_pcd(self, pcd: np.ndarray, num_points: int = 1024) -> np.ndarray:
        """Subsamples or zero-pads point cloud to fixed shape (num_points, 3)."""
        if len(pcd) == 0:
            return np.zeros((num_points, 3), dtype=np.float32)
        if len(pcd) >= num_points:
            indices = np.random.choice(len(pcd), num_points, replace=False)
            return pcd[indices].astype(np.float32)
        else:
            padded = np.zeros((num_points, 3), dtype=np.float32)
            padded[:len(pcd)] = pcd.astype(np.float32)
            return padded

    def collect_episode_trajectory(self,
                                   episode_idx: int,
                                   target_obj: Optional[GeneratedObject] = None,
                                   num_clutter: int = 1,
                                   record_frequency_hz: int = 20,
                                   chunk_horizon: int = 16) -> Dict[str, Any]:
        """
        Executes a complete 5-phase manipulation trajectory with tactile guards
        and records multi-modal time-series data.
        """
        # 1. Build and spawn procedural scene
        sim, target_obj, clutter_objs, settled_positions = self.injector.create_sim_interface(
            target_object=target_obj,
            num_clutter=num_clutter,
            settle_steps=60
        )

        planner = ProceduralGraspPlanner(sim.model)

        try:
            target_pos = sim.get_body_pos(target_obj.name)
            topology, hand_pre_18d, hand_closed_18d, z_offset = planner.select_grasp_strategy(target_obj)
            q_grasp, q_pre = planner.solve_grasp_ik(target_pos, z_offset)
            canonical_program = planner.plan_full_episode_program(target_obj)

            # Precompute language embeddings for each of the 5 phases
            phase_clauses = {}
            phase_tokens = {}
            phase_embeddings = {}
            for clause in canonical_program:
                step_key = clause.step
                phase_clauses[step_key] = str(clause)
                t_ids, emb = self._embed_clause(clause)
                phase_tokens[step_key] = t_ids
                phase_embeddings[step_key] = emb

            # 2. Keyframes for continuous trajectory execution
            k_home_arm = planner.FRANKA_HOME
            k_pre_arm = q_pre
            k_grasp_arm = q_grasp
            k_bin_arm = planner.FRANKA_BIN

            hand_open_18d = planner.HAND_OPEN_18D

            # Trajectory generator helper
            def _interp(start_q, end_q, steps):
                steps = max(2, int(steps))
                return np.linspace(start_q, end_q, steps, axis=0)

            # Define phase step counts (simulation runs at 60 FPS control, 8 substeps per step)
            # Total episode: ~120 to 180 control steps (~2.0 - 3.0 seconds)
            steps_approach = 35
            steps_descend = 25
            steps_close = 20
            steps_lift = 25
            steps_bin = 35
            steps_drop = 15
            steps_retract = 25

            t_approach = _interp(k_home_arm, k_pre_arm, steps_approach)
            t_descend = _interp(k_pre_arm, k_grasp_arm, steps_descend)
            t_close = np.tile(k_grasp_arm, (steps_close, 1))
            t_lift = _interp(k_grasp_arm, k_pre_arm, steps_lift)
            t_bin = _interp(k_pre_arm, k_bin_arm, steps_bin)
            t_drop = np.tile(k_bin_arm, (steps_drop, 1))
            t_retract = _interp(k_bin_arm, k_home_arm, steps_retract)

            h_pre_seq = np.tile(hand_pre_18d, (steps_approach + steps_descend, 1))
            h_close_seq = np.linspace(hand_pre_18d, hand_closed_18d, steps_close, axis=0)
            h_hold_seq = np.tile(hand_closed_18d, (steps_lift + steps_bin, 1))
            h_drop_seq = np.linspace(hand_closed_18d, hand_open_18d, steps_drop, axis=0)
            h_open_seq = np.tile(hand_open_18d, (steps_retract, 1))

            arm_waypoints = np.vstack([t_approach, t_descend, t_close, t_lift, t_bin, t_drop, t_retract])
            hand_waypoints = np.vstack([h_pre_seq, h_close_seq, h_hold_seq, h_drop_seq, h_open_seq])

            # Phase boundaries
            idx_s1_end = steps_approach
            idx_s2_end = idx_s1_end + steps_descend
            idx_s3_end = idx_s2_end + steps_close
            idx_s4_end = idx_s3_end + steps_lift + steps_bin
            idx_s5_end = len(arm_waypoints)

            total_control_steps = len(arm_waypoints)
            substeps = 8  # 8 * 0.002s = 0.016s (~60 FPS)

            # Downsample recording: every record_interval steps
            # 60 FPS / 3 = 20 Hz recording frequency
            record_interval = max(1, 60 // record_frequency_hz)

            recorded_head_rgb = []
            recorded_wrist_rgb = []
            recorded_head_depth = []
            recorded_wrist_depth = []
            recorded_head_pcd = []
            recorded_wrist_pcd = []
            recorded_tactile = []
            recorded_arm_qpos = []
            recorded_arm_qvel = []
            recorded_hand_action = []
            recorded_phase_step = []
            recorded_canonical_str = []
            recorded_canonical_tokens = []
            recorded_canonical_vec = []
            recorded_future_arm = []
            recorded_future_hand = []

            # 3. Trajectory stepping loop with real-time sensory guard monitoring
            step_idx = 0
            while step_idx < total_control_steps:
                target_arm = arm_waypoints[step_idx]
                target_hand = hand_waypoints[step_idx]

                # Determine active canonical phase
                if step_idx < idx_s1_end:
                    curr_phase = "S1"
                elif step_idx < idx_s2_end:
                    curr_phase = "S2"
                elif step_idx < idx_s3_end:
                    curr_phase = "S3"
                elif step_idx < idx_s4_end:
                    curr_phase = "S4"
                else:
                    curr_phase = "S5"

                # Apply action & step physics
                with sim.data_lock:
                    sim.apply_action(target_arm, target_hand, infer_enabled=True)
                    for _ in range(substeps):
                        mujoco.mj_step(sim.model, sim.data)

                # Monitor tactile force guards
                tactile_forces = sim.get_tactile_forces()

                # Guard check: S2 (DESCEND) -> S3 (CLOSE) transition on contact (>0.1 N)
                if curr_phase == "S2" and np.any(tactile_forces > 0.12):
                    # Early transition to close phase if tactile contact is registered
                    if step_idx < idx_s2_end - 4:
                        step_idx = idx_s2_end

                # Record observation sample at specified frequency
                if step_idx % record_interval == 0:
                    head_rgb = sim.get_camera_image("head_camera", blocking=True)
                    wrist_rgb = sim.get_camera_image("wrist_camera", blocking=True)
                    head_depth_clean = sim.get_camera_depth("head_camera", blocking=True, max_range=2.0)
                    wrist_depth_clean = sim.get_camera_depth("wrist_camera", blocking=True, max_range=1.0)

                    if self.depth_pipe is not None:
                        _, head_depth_ref = self.depth_pipe.simulate_and_refine(head_depth_clean, head_rgb)
                        _, wrist_depth_ref = self.depth_pipe.simulate_and_refine(wrist_depth_clean, wrist_rgb)
                        head_pcd, _ = self.depth_pipe.depth_to_point_cloud(head_depth_ref, fovy_deg=58.0, voxel_size=0.008)
                        wrist_pcd, _ = self.depth_pipe.depth_to_point_cloud(wrist_depth_ref, fovy_deg=58.0, voxel_size=0.005)
                    else:
                        head_depth_ref = head_depth_clean
                        wrist_depth_ref = wrist_depth_clean
                        head_pcd = np.zeros((10, 3), dtype=np.float32)
                        wrist_pcd = np.zeros((10, 3), dtype=np.float32)

                    # Subsample / pad point clouds to fixed tensors (1024 and 512)
                    head_pcd_fixed = self._sample_fixed_pcd(head_pcd, num_points=1024)
                    wrist_pcd_fixed = self._sample_fixed_pcd(wrist_pcd, num_points=512)

                    # Proprioception
                    arm_q = sim.get_current_joint_angles()
                    with sim.data_lock:
                        arm_qd = sim.data.qvel[sim.arm_joint_ids].copy()
                    hand_6d = sim.get_last_6d_hand_action()

                    # Future action chunk (relative arm joint deltas over horizon H)
                    future_arm_chunk = np.zeros((chunk_horizon, 7), dtype=np.float32)
                    future_hand_chunk = np.zeros((chunk_horizon, 6), dtype=np.float32)

                    for h in range(chunk_horizon):
                        future_step = min(step_idx + (h + 1) * record_interval, total_control_steps - 1)
                        future_arm_chunk[h] = (arm_waypoints[future_step] - arm_q).astype(np.float32)
                        # Map 18D hand targets to 6D
                        h18 = hand_waypoints[future_step]
                        future_hand_chunk[h] = np.array([h18[0], h18[6], h18[9], h18[12], h18[16], h18[7]], dtype=np.float32)

                    recorded_head_rgb.append(head_rgb)
                    recorded_wrist_rgb.append(wrist_rgb)
                    recorded_head_depth.append(head_depth_ref)
                    recorded_wrist_depth.append(wrist_depth_ref)
                    recorded_head_pcd.append(head_pcd_fixed)
                    recorded_wrist_pcd.append(wrist_pcd_fixed)
                    recorded_tactile.append(tactile_forces)
                    recorded_arm_qpos.append(arm_q)
                    recorded_arm_qvel.append(arm_qd)
                    recorded_hand_action.append(hand_6d)
                    recorded_phase_step.append(curr_phase)
                    recorded_canonical_str.append(phase_clauses[curr_phase])
                    recorded_canonical_tokens.append(phase_tokens[curr_phase])
                    recorded_canonical_vec.append(phase_embeddings[curr_phase])
                    recorded_future_arm.append(future_arm_chunk)
                    recorded_future_hand.append(future_hand_chunk)

                step_idx += 1

            # 4. Check task success: target object transported into bin
            final_target_pos = sim.get_body_pos(target_obj.name)
            # Bin bounds: x in [-0.35, -0.05], y in [-0.15, 0.25]
            success = bool(final_target_pos[0] < -0.05 and -0.15 <= final_target_pos[1] <= 0.25)

            episode_data = {
                "observations/head_rgb": np.stack(recorded_head_rgb, axis=0),
                "observations/wrist_rgb": np.stack(recorded_wrist_rgb, axis=0),
                "observations/head_depth": np.stack(recorded_head_depth, axis=0),
                "observations/wrist_depth": np.stack(recorded_wrist_depth, axis=0),
                "observations/head_pcd": np.stack(recorded_head_pcd, axis=0),
                "observations/wrist_pcd": np.stack(recorded_wrist_pcd, axis=0),
                "observations/tactile_forces": np.stack(recorded_tactile, axis=0),
                "observations/arm_qpos": np.stack(recorded_arm_qpos, axis=0),
                "observations/arm_qvel": np.stack(recorded_arm_qvel, axis=0),
                "observations/hand_action": np.stack(recorded_hand_action, axis=0),
                "actions/future_arm_deltas": np.stack(recorded_future_arm, axis=0),
                "actions/future_hand_targets": np.stack(recorded_future_hand, axis=0),
                "language/canonical_clauses": recorded_canonical_str,
                "language/canonical_token_ids": np.stack(recorded_canonical_tokens, axis=0),
                "language/canonical_embeddings": np.stack(recorded_canonical_vec, axis=0),
                "metadata": {
                    "episode_idx": episode_idx,
                    "target_name": target_obj.name,
                    "target_category": target_obj.category,
                    "target_shape": target_obj.shape_type,
                    "target_mass": target_obj.mass,
                    "target_color": target_obj.color_name,
                    "target_bbox": list(target_obj.bounding_box),
                    "success": success,
                    "total_timesteps": len(recorded_head_rgb)
                }
            }
            return episode_data

        finally:
            sim.close()

    def save_episode_h5(self, episode_data: Dict[str, Any], filename: str) -> str:
        """Saves multi-modal episode trajectory to structured HDF5 file."""
        filepath = os.path.join(self.output_dir, filename)
        with h5py.File(filepath, "w") as f:
            # Create sub-groups
            obs_grp = f.create_group("observations")
            act_grp = f.create_group("actions")
            lang_grp = f.create_group("language")

            for k, v in episode_data.items():
                if k == "metadata":
                    for mk, mv in v.items():
                        if isinstance(mv, list):
                            f.attrs[mk] = np.array(mv)
                        else:
                            f.attrs[mk] = mv
                elif k.startswith("observations/"):
                    dname = k.split("/")[1]
                    if "rgb" in dname:
                        obs_grp.create_dataset(dname, data=v, compression="gzip", compression_opts=4)
                    elif "depth" in dname:
                        # Store depth with compression
                        obs_grp.create_dataset(dname, data=v, compression="gzip", compression_opts=4)
                    else:
                        obs_grp.create_dataset(dname, data=v)
                elif k.startswith("actions/"):
                    dname = k.split("/")[1]
                    act_grp.create_dataset(dname, data=v)
                elif k.startswith("language/"):
                    dname = k.split("/")[1]
                    if isinstance(v, list):
                        dt = h5py.special_dtype(vlen=str)
                        dset = lang_grp.create_dataset(dname, (len(v),), dtype=dt)
                        for i, s in enumerate(v):
                            dset[i] = s
                    else:
                        lang_grp.create_dataset(dname, data=v)

        return filepath
