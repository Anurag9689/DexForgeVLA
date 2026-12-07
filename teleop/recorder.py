"""
Episodic HDF5 Demonstration Recorder for Vision-Based Teleoperation.

Produces structured `episode_XXXX.h5` datasets directly consumable by
`training/convert_dataset_to_zarr.py` (head/wrist RGB, optional depth, 7D arm
proprioception, 6D + 18D Shadow Hand actions, 5D tactile forces, backfilled
16-step future action horizons, and canonical 32D manipulation embeddings).
"""

import glob
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import h5py
import numpy as np
import torch

from training.canonical_grammar import (
    ArmMacroVerb,
    CanonicalClause,
    CanonicalConditioningEmbedding,
    ComplianceModifier,
    HandTopology,
    SensoryGuard,
    SpatialAnchor,
)


def _build_default_phase_program() -> Dict[str, CanonicalClause]:
    return {
        "S1": CanonicalClause(
            "S1",
            ArmMacroVerb.APPROACH,
            SpatialAnchor.OBJ_BODY,
            ComplianceModifier.RIGID,
            HandTopology.PRESHAPE_WRAP,
            SpatialAnchor.OBJ_BODY,
            SensoryGuard.UNTIL_PROXIMITY,
        ),
        "S2": CanonicalClause(
            "S2",
            ArmMacroVerb.DESCEND,
            SpatialAnchor.OBJ_BODY,
            ComplianceModifier.SOFT_NORMAL,
            HandTopology.PRESHAPE_WRAP,
            SpatialAnchor.OBJ_BODY,
            SensoryGuard.UNTIL_OBJ_CONTACT,
        ),
        "S3": CanonicalClause(
            "S3",
            ArmMacroVerb.ALIGN_NORMAL,
            SpatialAnchor.OBJ_BODY,
            ComplianceModifier.ACTIVE_PRESS,
            HandTopology.SQUEEZE_LOCK,
            SpatialAnchor.OBJ_BODY,
            SensoryGuard.UNTIL_FORCE_CLOSURE,
        ),
        "S4": CanonicalClause(
            "S4",
            ArmMacroVerb.TRANSPORT,
            SpatialAnchor.GOAL_ZONE,
            ComplianceModifier.RIGID,
            HandTopology.SQUEEZE_LOCK,
            SpatialAnchor.IN_HAND,
            SensoryGuard.UNTIL_ALIGNED,
        ),
        "S5": CanonicalClause(
            "S5",
            ArmMacroVerb.RETRACT,
            SpatialAnchor.GOAL_ZONE,
            ComplianceModifier.SOFT_ISO,
            HandTopology.RELEASE,
            SpatialAnchor.GOAL_ZONE,
            SensoryGuard.UNTIL_SEPARATED,
        ),
    }


class TeleopDatasetRecorder:
    """
    Buffers live 20 Hz teleoperation frames in RAM and writes complete,
    chunk-aligned HDF5 demonstration files upon episode completion.
    """

    def __init__(
        self,
        output_dir: str = "data/teleop_dataset",
        chunk_horizon: int = 16,
        record_depth: bool = True,
    ):
        self.output_dir = output_dir
        self.chunk_horizon = int(chunk_horizon)
        self.record_depth = bool(record_depth)
        os.makedirs(self.output_dir, exist_ok=True)

        self.active: bool = False
        self.awaiting_label: bool = False
        self.episode_counter: int = self._find_next_episode_index()

        # Precompute 32D canonical conditioning vectors for the 5 manipulation stages
        self.cond_embedder = CanonicalConditioningEmbedding(embed_dim=8, output_dim=32).eval()
        self._phase_clauses = _build_default_phase_program()
        self._phase_str: Dict[str, str] = {}
        self._phase_tokens: Dict[str, np.ndarray] = {}
        self._phase_emb: Dict[str, np.ndarray] = {}
        for k, clause in self._phase_clauses.items():
            self._phase_str[k] = str(clause)
            td = clause.to_token_ids()
            self._phase_tokens[k] = np.array(
                [
                    td["arm_verb"],
                    td["arm_anchor"],
                    td["compliance"],
                    td["hand_action"],
                    td["hand_target"],
                    td["guard"],
                ],
                dtype=np.int32,
            )
            tensor_dict = {tk: torch.tensor([tv], dtype=torch.long) for tk, tv in td.items()}
            with torch.no_grad():
                vec = self.cond_embedder(tensor_dict)[0].cpu().numpy().astype(np.float32)
            self._phase_emb[k] = vec

        self._reset_buffers()

    def _find_next_episode_index(self) -> int:
        existing = glob.glob(os.path.join(self.output_dir, "episode_*.h5"))
        max_idx = 0
        for p in existing:
            m = re.search(r"episode_(\d+)\.h5$", os.path.basename(p))
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        return max_idx + 1

    def _reset_buffers(self) -> None:
        self._head_rgb: List[np.ndarray] = []
        self._wrist_rgb: List[np.ndarray] = []
        self._head_depth: List[np.ndarray] = []
        self._wrist_depth: List[np.ndarray] = []
        self._arm_qpos: List[np.ndarray] = []
        self._arm_qvel: List[np.ndarray] = []
        self._hand_6d: List[np.ndarray] = []
        self._hand_18d: List[np.ndarray] = []
        self._cmd_arm_qpos: List[np.ndarray] = []
        self._tactile: List[np.ndarray] = []
        self._ee_pos: List[np.ndarray] = []
        self._qpos_25d: List[np.ndarray] = []
        self._tactile_zones: List[np.ndarray] = []
        self._wrist_ft_raw: List[np.ndarray] = []
        self._hand_ext_wrench: List[np.ndarray] = []
        self._arm_torques: List[np.ndarray] = []
        self._self_collision: List[np.ndarray] = []
        self._head_qpos: List[np.ndarray] = []
        self._head_action: List[np.ndarray] = []

    def start_episode(self) -> int:
        self._reset_buffers()
        self.active = True
        self.awaiting_label = False
        return self.episode_counter

    def stop_for_labeling(self) -> int:
        self.active = False
        self.awaiting_label = len(self._head_rgb) > 0
        return len(self._head_rgb)

    def discard_episode(self) -> None:
        self.active = False
        self.awaiting_label = False
        self._reset_buffers()

    @property
    def num_frames(self) -> int:
        return len(self._head_rgb)

    def record_step(
        self,
        head_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        arm_qpos: np.ndarray,
        arm_qvel: np.ndarray,
        cmd_arm_qpos: np.ndarray,
        hand_6d: np.ndarray,
        hand_18d: np.ndarray,
        tactile_forces: np.ndarray,
        ee_pos_world: np.ndarray,
        head_depth: Optional[np.ndarray] = None,
        wrist_depth: Optional[np.ndarray] = None,
        qpos_25d: Optional[np.ndarray] = None,
        tactile_obs: Optional[Any] = None,
        head_qpos: Optional[np.ndarray] = None,
        head_action: Optional[np.ndarray] = None,
    ) -> None:
        if not self.active:
            return
        self._head_rgb.append(np.asarray(head_rgb, dtype=np.uint8))
        self._wrist_rgb.append(np.asarray(wrist_rgb, dtype=np.uint8))
        self._arm_qpos.append(np.asarray(arm_qpos, dtype=np.float32))
        self._arm_qvel.append(np.asarray(arm_qvel, dtype=np.float32))
        self._cmd_arm_qpos.append(np.asarray(cmd_arm_qpos, dtype=np.float32))
        self._hand_6d.append(np.asarray(hand_6d, dtype=np.float32))
        self._hand_18d.append(np.asarray(hand_18d, dtype=np.float32))
        self._tactile.append(np.asarray(tactile_forces, dtype=np.float32))
        self._ee_pos.append(np.asarray(ee_pos_world, dtype=np.float32))
        if self.record_depth and head_depth is not None and wrist_depth is not None:
            self._head_depth.append(np.asarray(head_depth, dtype=np.float32))
            self._wrist_depth.append(np.asarray(wrist_depth, dtype=np.float32))
        if qpos_25d is not None:
            self._qpos_25d.append(np.asarray(qpos_25d, dtype=np.float32))
        if tactile_obs is not None:
            self._tactile_zones.append(np.asarray(tactile_obs.zones, dtype=np.float32))
            self._wrist_ft_raw.append(np.asarray(tactile_obs.wrist_ft_raw, dtype=np.float32))
            self._hand_ext_wrench.append(np.asarray(tactile_obs.hand_ext_wrench, dtype=np.float32))
            self._arm_torques.append(np.asarray(tactile_obs.arm_torques, dtype=np.float32))
            self._self_collision.append(np.asarray(tactile_obs.self_collision_flags_3d, dtype=np.float32))
        if head_qpos is not None:
            self._head_qpos.append(np.asarray(head_qpos, dtype=np.float32).reshape(3))
        if head_action is not None:
            self._head_action.append(np.asarray(head_action, dtype=np.float32).reshape(3))

    def _infer_phase_sequence(self) -> List[str]:
        """Segments a completed human demo into canonical phases S1..S5."""
        n = len(self._ee_pos)
        phases: List[str] = []
        had_contact = False
        had_lift_after_contact = False

        for i in range(n):
            ee = self._ee_pos[i]
            tac = self._tactile[i]
            curl = float(np.mean(self._hand_6d[i][1:5]))  # finger flexion
            touching = bool(np.any(tac > 0.10))

            if touching:
                had_contact = True
            if had_contact and ee[0] < 0.05:  # Moving toward drop bin (x < 0.05)
                had_lift_after_contact = True

            if had_lift_after_contact and curl < 0.25 and ee[0] < 0.02:
                phases.append("S5")
            elif had_contact and ee[2] > 0.14:
                phases.append("S4")
            elif touching or (had_contact and curl > 0.35):
                phases.append("S3")
            elif ee[2] < 0.16:
                phases.append("S2")
            else:
                phases.append("S1")
        return phases

    def save_episode(
        self,
        success: bool,
        target_name: str = "soda_can",
        target_color: str = "blue",
        target_shape: str = "cylinder_can",
        extra_attrs: Optional[Dict[str, Any]] = None,
    ) -> str:
        n = len(self._head_rgb)
        if n == 0:
            raise ValueError("Cannot save empty teleoperation episode (0 frames recorded).")

        arm_qpos_arr = np.stack(self._arm_qpos, axis=0)         # (T, 7)
        arm_qvel_arr = np.stack(self._arm_qvel, axis=0)         # (T, 7)
        cmd_arm_arr = np.stack(self._cmd_arm_qpos, axis=0)      # (T, 7)
        hand_6d_arr = np.stack(self._hand_6d, axis=0)           # (T, 6)
        hand_18d_arr = np.stack(self._hand_18d, axis=0)         # (T, 18)
        tactile_arr = np.stack(self._tactile, axis=0)           # (T, 5)
        head_rgb_arr = np.stack(self._head_rgb, axis=0)         # (T, H, W, 3)
        wrist_rgb_arr = np.stack(self._wrist_rgb, axis=0)       # (T, H, W, 3)

        # Backfill 16-step forward action chunks matching MultiModalDatasetGenerator
        future_arm = np.zeros((n, self.chunk_horizon, 7), dtype=np.float32)
        future_hand = np.zeros((n, self.chunk_horizon, 6), dtype=np.float32)
        for t in range(n):
            for h in range(self.chunk_horizon):
                idx_f = min(t + h + 1, n - 1)
                future_arm[t, h] = cmd_arm_arr[idx_f] - arm_qpos_arr[t]
                future_hand[t, h] = hand_6d_arr[idx_f]

        phases = self._infer_phase_sequence()
        canonical_clauses = [self._phase_str[p] for p in phases]
        canonical_tokens = np.stack([self._phase_tokens[p] for p in phases], axis=0)
        canonical_vecs = np.stack([self._phase_emb[p] for p in phases], axis=0)

        ep_idx = self.episode_counter
        filepath = os.path.join(self.output_dir, f"episode_{ep_idx:04d}.h5")
        self.episode_counter += 1

        with h5py.File(filepath, "w") as f:
            obs_grp = f.create_group("observations")
            act_grp = f.create_group("actions")
            lang_grp = f.create_group("language")

            obs_grp.create_dataset("head_rgb", data=head_rgb_arr, compression="gzip", compression_opts=4)
            obs_grp.create_dataset("wrist_rgb", data=wrist_rgb_arr, compression="gzip", compression_opts=4)
            if self._head_depth and len(self._head_depth) == n:
                obs_grp.create_dataset(
                    "head_depth",
                    data=np.stack(self._head_depth, axis=0),
                    compression="gzip",
                    compression_opts=4,
                )
            if self._wrist_depth and len(self._wrist_depth) == n:
                obs_grp.create_dataset(
                    "wrist_depth",
                    data=np.stack(self._wrist_depth, axis=0),
                    compression="gzip",
                    compression_opts=4,
                )

            obs_grp.create_dataset("arm_qpos", data=arm_qpos_arr)
            obs_grp.create_dataset("arm_qvel", data=arm_qvel_arr)
            obs_grp.create_dataset("hand_action", data=hand_6d_arr)
            obs_grp.create_dataset("hand_action_18d", data=hand_18d_arr)
            obs_grp.create_dataset("tactile_forces", data=tactile_arr)
            if self._qpos_25d and len(self._qpos_25d) == n:
                obs_grp.create_dataset("qpos_25d", data=np.stack(self._qpos_25d, axis=0))
            if self._tactile_zones and len(self._tactile_zones) == n:
                obs_grp.create_dataset("tactile_zones", data=np.stack(self._tactile_zones, axis=0))
                obs_grp.create_dataset("wrist_ft_raw", data=np.stack(self._wrist_ft_raw, axis=0))
                obs_grp.create_dataset("hand_ext_wrench", data=np.stack(self._hand_ext_wrench, axis=0))
                obs_grp.create_dataset("arm_torques", data=np.stack(self._arm_torques, axis=0))
                obs_grp.create_dataset("self_collision", data=np.stack(self._self_collision, axis=0))

            act_grp.create_dataset("commanded_arm_qpos", data=cmd_arm_arr)
            act_grp.create_dataset("commanded_action_25d", data=np.concatenate([cmd_arm_arr, hand_18d_arr], axis=-1))
            if self._head_qpos and len(self._head_qpos) == n:
                obs_grp.create_dataset("head_qpos", data=np.stack(self._head_qpos, axis=0))
            if self._head_action and len(self._head_action) == n:
                act_grp.create_dataset("head_action", data=np.stack(self._head_action, axis=0))
                if self._head_qpos and len(self._head_qpos) == n:
                    act_grp.create_dataset(
                        "commanded_action_28d",
                        data=np.concatenate([cmd_arm_arr, hand_18d_arr, np.stack(self._head_action, axis=0)], axis=-1),
                    )
            act_grp.create_dataset("future_arm_deltas", data=future_arm)
            act_grp.create_dataset("future_hand_targets", data=future_hand)

            dt_vlen = h5py.special_dtype(vlen=str)
            dset_str = lang_grp.create_dataset("canonical_clauses", (n,), dtype=dt_vlen)
            for i, s in enumerate(canonical_clauses):
                dset_str[i] = s
            lang_grp.create_dataset("canonical_token_ids", data=canonical_tokens)
            lang_grp.create_dataset("canonical_embeddings", data=canonical_vecs)

            f.attrs["episode_idx"] = int(ep_idx)
            f.attrs["target_name"] = str(target_name)
            f.attrs["target_color"] = str(target_color)
            f.attrs["target_shape"] = str(target_shape)
            f.attrs["success"] = bool(success)
            f.attrs["total_timesteps"] = int(n)
            f.attrs["source"] = "teleop_mediapipe"
            if extra_attrs:
                for k, v in extra_attrs.items():
                    f.attrs[k] = v

        self.active = False
        self.awaiting_label = False
        self._reset_buffers()
        return filepath
