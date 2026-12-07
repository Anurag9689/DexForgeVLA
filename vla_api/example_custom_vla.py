"""
Minimal reference example showing how to connect ANY custom VLA model
to DexGraspVLA Studio using the `vla_api` Policy API Kit.

Run locally:
    python -m vla_api.example_custom_vla
"""
from __future__ import annotations

import numpy as np

from vla_api import (
    ActionChunk,
    BaseVLAPolicy,
    ObservationPacket,
    RemoteHTTPVLAPolicy,
    VLAPolicyServer,
    register_vla_policy,
)


@register_vla_policy("example_reach_close")
class ExampleReachAndCloseVLA(BaseVLAPolicy):
    """
    Template showing the two methods (`reset`, `predict`) required to plug your own
    PyTorch / JAX / ONNX / OpenVLA / Octo / Pi0 policy into DexGraspVLA Studio.
    """

    name = "example_reach_close"
    action_mode = "delta_25d"  # Active 3-DOF head gimbal auto-tracks the hand when outputting 25D!

    def reset(self, instruction: str, metadata=None) -> None:
        super().reset(instruction, metadata)
        self.phase = 0

    def predict(self, obs: ObservationPacket) -> ActionChunk:
        # Access multi-modal inputs:
        #   obs.head_rgb              -> (720, 1280, 3) uint8 active head camera
        #   obs.wrist_rgb             -> (480, 640, 3) uint8 wrist camera
        #   obs.qpos_28d              -> (28,) [7 arm, 18 Shadow Hand, 3 head gimbal]
        #   obs.tactile_fingertips_5d -> (5,) fingertip normal forces (N)
        #   obs.tactile_zones_28x7    -> (28, 7) whole-hand + arm skin tactile tensor
        #   obs.wrist_ft_6d           -> (6,) gravity-free external wrist wrench
        #   obs.instruction           -> language prompt string
        delta_25d = np.zeros(25, dtype=np.float32)

        # Gently curl fingers if not yet feeling contact
        if float(np.sum(obs.tactile_fingertips_5d)) < 1.0:
            delta_25d[7:25] = 0.02

        self.phase += 1
        return ActionChunk(actions=delta_25d, mode="delta_25d", control_hz=20.0)


def demo_http_roundtrip() -> None:
    """Demonstrates serving a VLA over HTTP and querying it from a client."""
    server = VLAPolicyServer(ExampleReachAndCloseVLA(), host="127.0.0.1", port=0).start(background=True)
    try:
        client = RemoteHTTPVLAPolicy(server.url)
        print("Health:", client.health())
        client.reset("pick up the soda can")
        dummy_obs = ObservationPacket(
            step=0,
            instruction="pick up the soda can",
            head_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
            wrist_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
        )
        chunk = client.predict(dummy_obs)
        print("Predicted ActionChunk:", chunk.actions.shape, chunk.mode, chunk.info)
    finally:
        server.stop()


if __name__ == "__main__":
    demo_http_roundtrip()
