"""
DexForgeVLA Policy API Kit (`vla_api`).

Connect any external Vision-Language-Action (VLA) model — in-process via Python or
out-of-process over HTTP/JSON — to DexForgeVLA's 28-DoF Franka + Shadow Hand +
Active Head Gimbal simulation, 28-zone tactile suite, and 46-asset USDCraft workbench.
"""

from vla_api.schema import (
    API_SCHEMA_VERSION,
    ActionChunk,
    ActionMode,
    EXPECTED_ACTION_DIM,
    ObservationPacket,
    RolloutResult,
    VALID_ACTION_MODES,
)
from vla_api.policy import (
    BaseVLAPolicy,
    CallableVLAPolicy,
    HoldPosePolicy,
    POLICY_REGISTRY,
    RemoteHTTPVLAPolicy,
    TinyTactVLAAdapter,
    list_vla_policies,
    load_vla_policy,
    register_vla_policy,
)
from vla_api.server import VLAPolicyServer

__all__ = [
    "API_SCHEMA_VERSION",
    "ActionChunk",
    "ActionMode",
    "EXPECTED_ACTION_DIM",
    "ObservationPacket",
    "RolloutResult",
    "VALID_ACTION_MODES",
    "BaseVLAPolicy",
    "CallableVLAPolicy",
    "HoldPosePolicy",
    "POLICY_REGISTRY",
    "RemoteHTTPVLAPolicy",
    "TinyTactVLAAdapter",
    "list_vla_policies",
    "load_vla_policy",
    "register_vla_policy",
    "VLAPolicyServer",
]


def __getattr__(name: str):
    """Lazy-load MuJoCo-dependent bridge classes so lightweight VLA servers need zero MuJoCo install."""
    if name in ("DexForgeEnvBridge", "DexGraspEnvBridge", "run_vla_rollout"):
        from vla_api import env_bridge

        return getattr(env_bridge, name)
    raise AttributeError(f"module 'vla_api' has no attribute {name!r}")
