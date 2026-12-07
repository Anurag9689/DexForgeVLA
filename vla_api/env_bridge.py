"""
Simulation Bridge & Closed-Loop Rollout Runner for connecting any `BaseVLAPolicy`
to DexForgeVLA (`PhysicsGraspStudio`) or a standalone `MuJoCoInterface`.

Features:
  - Unified 28-DoF / 25-DoF / 13-DoF action-space adapter (absolute or delta)
  - Optional automatic active-gaze 3-DOF head tracking for 13D/25D VLAs
  - Optional real-time `TactileSafetyShield` protection against self-collisions & excess force
  - Receding-horizon action-chunk execution with lift, contact, and latency telemetry
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from tactile.head_camera_controller import ActiveHeadCameraController
from tactile.tactile_sensor_suite import TactileSafetyShield
from teleop import (
    FRANKA_ACT_LOWER,
    FRANKA_ACT_UPPER,
    HEAD_CAM_ACT_LOWER,
    HEAD_CAM_ACT_UPPER,
    SHADOW_ACT_LOWER,
    SHADOW_ACT_UPPER,
)
from vla_api.policy import BaseVLAPolicy
from vla_api.schema import ActionChunk, ObservationPacket, RolloutResult


ACT_LOWER_28D = np.concatenate([FRANKA_ACT_LOWER, SHADOW_ACT_LOWER, HEAD_CAM_ACT_LOWER]).astype(np.float64)
ACT_UPPER_28D = np.concatenate([FRANKA_ACT_UPPER, SHADOW_ACT_UPPER, HEAD_CAM_ACT_UPPER]).astype(np.float64)


class DexGraspEnvBridge:
    """
    Clean Gym-like adapter wrapping either `PhysicsGraspStudio` or `MuJoCoInterface`
    for closed-loop VLA policy evaluation and data collection.
    """

    def __init__(
        self,
        studio: Optional[Any] = None,
        sim: Optional[Any] = None,
        target_body_name: Optional[str] = None,
        use_safety_shield: bool = True,
        auto_track_head: bool = True,
        include_depth: bool = False,
        physics_substeps: int = 10,
        render_cameras: bool = True,
    ) -> None:
        if studio is None and sim is None:
            raise ValueError("Provide either `studio` (PhysicsGraspStudio) or `sim` (MuJoCoInterface).")
        self.studio = studio
        self._sim = sim
        self.target_body_name = target_body_name
        self.use_safety_shield = bool(use_safety_shield)
        self.auto_track_head = bool(auto_track_head)
        self.include_depth = bool(include_depth)
        self.physics_substeps = max(1, int(physics_substeps))
        self.render_cameras = bool(render_cameras)

        self.shield = TactileSafetyShield() if self.use_safety_shield else None
        self.head_ctrl = ActiveHeadCameraController() if self.auto_track_head else None

        self._step_idx: int = 0
        self._instruction: str = "pick up the object"
        self._initial_obj_z: Optional[float] = None
        self._peak_lift_m: float = 0.0
        self._self_collision_steps: int = 0
        self._shield_trigger_count: int = 0
        self._max_contact_force_n: float = 0.0

    @property
    def sim(self) -> Any:
        if self.studio is not None:
            if self.studio.sim is None:
                raise RuntimeError("PhysicsGraspStudio has no active simulation; call spawn_scene() first.")
            return self.studio.sim
        return self._sim

    def _resolve_target_body(self) -> Optional[str]:
        if self.target_body_name:
            return self.target_body_name
        if self.studio is not None and getattr(self.studio, "target_body_name", None):
            return str(self.studio.target_body_name)
        sim = self.sim
        for candidate in ("target_item", "soda_can", "chips_packet"):
            try:
                sim.model.body(candidate)
                return candidate
            except Exception:
                continue
        return None

    def _get_target_pose(self) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray]]:
        bname = self._resolve_target_body()
        if not bname:
            return "", None, None
        try:
            pos = self.sim.get_body_pos(bname).astype(np.float32)
            quat = self.sim.get_body_quat(bname).astype(np.float32)
            return bname, pos, quat
        except Exception:
            return bname, None, None

    def reset(
        self,
        instruction: str = "pick up the object",
        shape_choice: Optional[str] = None,
        seed: int = 42,
        num_clutter: int = 0,
        reset_robot: bool = True,
    ) -> ObservationPacket:
        """Resets the scene/robot and returns the initial `ObservationPacket`."""
        self._instruction = str(instruction)
        self._step_idx = 0
        self._peak_lift_m = 0.0
        self._self_collision_steps = 0
        self._shield_trigger_count = 0
        self._max_contact_force_n = 0.0

        if self.studio is not None and shape_choice is not None:
            self.studio.spawn_scene(shape_choice=shape_choice, seed=int(seed), num_clutter=int(num_clutter))
        elif reset_robot:
            self.sim.reset_to_home()

        qpos_28d, _ = self.sim.get_full_28d_state()
        if self.shield is not None:
            self.shield.reset(qpos_28d[:25])
        if self.head_ctrl is not None:
            self.head_ctrl.reset(qpos_28d[25:28])

        _, obj_pos, _ = self._get_target_pose()
        self._initial_obj_z = float(obj_pos[2]) if obj_pos is not None else None
        return self.get_observation()

    def get_observation(self, blocking_render: bool = True) -> ObservationPacket:
        """Reads synchronized RGB(+Depth), 28-DoF proprioception, and 28-zone tactile data."""
        sim = self.sim
        qpos_28d, qvel_28d = sim.get_full_28d_state()
        tact = sim.get_structured_tactile()
        bname, obj_pos, obj_quat = self._get_target_pose()

        head_rgb = None
        wrist_rgb = None
        head_depth = None
        wrist_depth = None
        if self.render_cameras and getattr(sim, "enable_renderer", False):
            head_rgb = sim.get_camera_image("head_camera", blocking=blocking_render)
            wrist_rgb = sim.get_camera_image("wrist_camera", blocking=blocking_render)
            if self.include_depth:
                head_depth = sim.get_camera_depth("head_camera", blocking=blocking_render)
                wrist_depth = sim.get_camera_depth("wrist_camera", blocking=blocking_render)

        with sim.data_lock:
            sim_time = float(sim.data.time)

        return ObservationPacket(
            step=int(self._step_idx),
            timestamp_s=sim_time,
            instruction=self._instruction,
            head_rgb=head_rgb,
            wrist_rgb=wrist_rgb,
            head_depth=head_depth,
            wrist_depth=wrist_depth,
            qpos_28d=qpos_28d.astype(np.float32),
            qvel_28d=qvel_28d.astype(np.float32),
            tactile_fingertips_5d=tact.fingertip_forces_5d.astype(np.float32),
            tactile_zones_28x7=tact.zones.astype(np.float32),
            wrist_ft_6d=tact.hand_ext_wrench.astype(np.float32),
            arm_torques_7d=tact.arm_torques.astype(np.float32),
            self_collision=dict(tact.self_collision),
            target_object_name=bname,
            target_pos_3d=obj_pos,
            target_quat_4d=obj_quat,
        )

    def resolve_target_28d(self, raw_action: np.ndarray, mode: str) -> np.ndarray:
        """Converts any supported action mode (13D/25D/28D, abs/delta) into a clipped 28D actuator target."""
        sim = self.sim
        qpos_28d, _ = sim.get_full_28d_state()
        qpos_28d = qpos_28d.astype(np.float64)
        a = np.asarray(raw_action, dtype=np.float64).reshape(-1)

        if mode == "absolute_28d":
            target = a[:28].copy()
            has_head = True
        elif mode == "delta_28d":
            target = qpos_28d + a[:28]
            has_head = True
        elif mode == "absolute_25d":
            target = qpos_28d.copy()
            target[:25] = a[:25]
            has_head = False
        elif mode == "delta_25d":
            target = qpos_28d.copy()
            target[:25] = qpos_28d[:25] + a[:25]
            has_head = False
        elif mode == "absolute_13d":
            target = qpos_28d.copy()
            target[:7] = a[:7]
            target[7:25] = sim._map_6d_to_18d(a[7:13])
            has_head = False
        elif mode == "delta_13d":
            target = qpos_28d.copy()
            cur_6d = sim._map18d_to_6d(qpos_28d[7:25])
            target[:7] = qpos_28d[:7] + a[:7]
            target[7:25] = sim._map_6d_to_18d(cur_6d + a[7:13])
            has_head = False
        else:
            raise ValueError(f"Unsupported action mode: {mode!r}")

        if not has_head and self.head_ctrl is not None and getattr(sim, "has_head_gimbal", False):
            _, obj_pos, _ = self._get_target_pose()
            carrying = self._peak_lift_m >= 0.04
            dt = float(sim.model.opt.timestep) * self.physics_substeps
            with sim.data_lock:
                target[25:28] = self.head_ctrl.compute_action(
                    sim.model, sim.data, target_obj_pos=obj_pos, carrying=carrying, dt=dt
                )

        return np.clip(target, ACT_LOWER_28D, ACT_UPPER_28D)

    def step(
        self,
        raw_action: np.ndarray,
        mode: str = "absolute_28d",
        substeps: Optional[int] = None,
    ) -> Tuple[ObservationPacket, Dict[str, Any]]:
        """Applies one action vector, advances physics by `substeps`, and returns `(obs, step_info)`."""
        sim = self.sim
        n_sub = self.physics_substeps if substeps is None else max(1, int(substeps))
        target_28d = self.resolve_target_28d(raw_action, mode=mode)

        shield_triggered = False
        shield_reason = "SAFE"
        if self.shield is not None:
            qpos_28d, _ = sim.get_full_28d_state()
            tact_now = sim.get_structured_tactile()
            safe_25d, shield_triggered, shield_reason = self.shield.filter_action(
                target_28d[:25], qpos_28d[:25], tact_now
            )
            target_28d[:25] = safe_25d
            if shield_triggered:
                self._shield_trigger_count += 1

        with sim.data_lock:
            sim.apply_action_28d(target_28d)
            for _ in range(n_sub):
                sim.step()

        self._step_idx += 1
        obs = self.get_observation(blocking_render=self.render_cameras)

        # Track telemetry
        if obs.self_collision.get("has_dangerous_self_collision", False):
            self._self_collision_steps += 1
        if obs.tactile_zones_28x7 is not None and obs.tactile_zones_28x7.size > 0:
            step_max_f = float(np.max(obs.tactile_zones_28x7[:20, 3]))
            self._max_contact_force_n = max(self._max_contact_force_n, step_max_f)
        lift_m = 0.0
        if self._initial_obj_z is not None and obs.target_pos_3d is not None:
            lift_m = float(obs.target_pos_3d[2]) - self._initial_obj_z
            self._peak_lift_m = max(self._peak_lift_m, lift_m)

        return obs, {
            "lift_cm": lift_m * 100.0,
            "peak_lift_cm": self._peak_lift_m * 100.0,
            "shield_triggered": shield_triggered,
            "shield_reason": shield_reason,
            "applied_target_28d": target_28d.astype(np.float32),
        }


def run_vla_rollout(
    policy: BaseVLAPolicy,
    bridge: DexGraspEnvBridge,
    instruction: str = "pick up the object",
    max_steps: int = 80,
    exec_horizon: Optional[int] = None,
    lift_success_cm: float = 5.0,
    shape_choice: Optional[str] = None,
    seed: int = 42,
    num_clutter: int = 0,
    reset_robot: bool = True,
    record_trajectory: bool = False,
    frame_callback: Optional[Callable[[ObservationPacket, Dict[str, Any]], None]] = None,
    save_video_path: Optional[str] = None,
) -> RolloutResult:
    """
    Executes a full closed-loop rollout of any `BaseVLAPolicy` inside DexForgeVLA.
    Supports single-step policies and receding-horizon action-chunking VLAs transparently.
    """
    t_start = time.perf_counter()
    obs = bridge.reset(
        instruction=instruction,
        shape_choice=shape_choice,
        seed=seed,
        num_clutter=num_clutter,
        reset_robot=reset_robot,
    )
    policy.reset(
        instruction=instruction,
        metadata={
            "target_object": obs.target_object_name,
            "seed": int(seed),
            "shape_choice": shape_choice,
        },
    )

    policy_latencies_ms: List[float] = []
    traj: List[List[float]] = [obs.qpos_28d.tolist()] if record_trajectory else []
    frames: List[np.ndarray] = []

    steps_done = 0
    last_lift_cm = 0.0
    termination = "max_steps"

    while steps_done < int(max_steps):
        t0 = time.perf_counter()
        chunk: ActionChunk = policy.predict(obs)
        policy_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        horizon = chunk.horizon if exec_horizon is None else min(chunk.horizon, max(1, int(exec_horizon)))
        for k in range(horizon):
            if steps_done >= int(max_steps):
                break
            obs, s_info = bridge.step(chunk.actions[k], mode=chunk.mode)
            steps_done += 1
            last_lift_cm = float(s_info["lift_cm"])
            if record_trajectory:
                traj.append(obs.qpos_28d.tolist())
            if frame_callback is not None:
                frame_callback(obs, s_info)
            if save_video_path and obs.head_rgb is not None:
                frames.append(obs.head_rgb.copy())

        if chunk.done:
            termination = "policy_done"
            break

    if save_video_path and frames:
        _write_rollout_video(save_video_path, frames, fps=20)

    elapsed = time.perf_counter() - t_start
    mean_ms = float(np.mean(policy_latencies_ms)) if policy_latencies_ms else 0.0
    peak_cm = bridge._peak_lift_m * 100.0
    success = (last_lift_cm >= float(lift_success_cm)) and (bridge._self_collision_steps == 0)

    return RolloutResult(
        success=success,
        lift_cm=last_lift_cm,
        peak_lift_cm=peak_cm,
        steps=steps_done,
        self_collisions=bridge._self_collision_steps,
        shield_triggers=bridge._shield_trigger_count,
        max_contact_force_n=bridge._max_contact_force_n,
        elapsed_s=elapsed,
        mean_policy_ms=mean_ms,
        termination_reason=termination,
        policy_name=str(policy.info().get("name", policy.__class__.__name__)),
        instruction=instruction,
        target_object=obs.target_object_name,
        video_path=save_video_path if (save_video_path and frames) else None,
        trajectory_qpos=traj,
    )


def _write_rollout_video(path: str, frames: List[np.ndarray], fps: int = 20) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(path, fps=fps) as writer:
            for fr in frames:
                writer.append_data(fr)
        return
    except Exception:
        pass
    import cv2

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(path, fourcc, float(fps), (w, h))
    try:
        for fr in frames:
            vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        vw.release()


DexForgeEnvBridge = DexGraspEnvBridge
