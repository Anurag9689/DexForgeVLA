"""
Pluggable VLA policy abstractions, registry, built-in adapters, and HTTP remote client.

Implement `BaseVLAPolicy` (just `reset()` and `predict()`) to connect any custom PyTorch,
JAX, ONNX, OpenVLA, Octo, Pi0, or TinyTactVLA model to DexGraspVLA Studio.
"""
from __future__ import annotations

import importlib
import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Type, Union

import numpy as np

from vla_api.schema import ActionChunk, ActionMode, ObservationPacket


class BaseVLAPolicy(ABC):
    """Minimal contract every external or built-in VLA policy implements."""

    name: str = "base_vla"
    action_mode: ActionMode = "absolute_28d"

    def reset(self, instruction: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Called once at the start of every episode."""
        self._instruction = str(instruction)
        self._metadata = dict(metadata or {})

    @abstractmethod
    def predict(self, obs: ObservationPacket) -> ActionChunk:
        """Maps a multi-modal `ObservationPacket` into an `ActionChunk`."""

    def close(self) -> None:
        """Optional resource cleanup (GPU memory, sockets, child workers)."""

    def info(self) -> Dict[str, Any]:
        return {
            "name": getattr(self, "name", self.__class__.__name__),
            "class": self.__class__.__name__,
            "action_mode": getattr(self, "action_mode", "absolute_28d"),
        }


POLICY_REGISTRY: Dict[str, Type[BaseVLAPolicy]] = {}


def register_vla_policy(name: str) -> Callable[[Type[BaseVLAPolicy]], Type[BaseVLAPolicy]]:
    """Decorator to register a `BaseVLAPolicy` subclass under a short CLI/SDK name."""
    key = str(name).strip().lower()

    def _decorator(cls: Type[BaseVLAPolicy]) -> Type[BaseVLAPolicy]:
        POLICY_REGISTRY[key] = cls
        if getattr(cls, "name", "base_vla") == "base_vla":
            cls.name = key
        return cls

    return _decorator


def list_vla_policies() -> List[str]:
    return sorted(POLICY_REGISTRY.keys())


@register_vla_policy("hold")
class HoldPosePolicy(BaseVLAPolicy):
    """Zero-delta baseline policy that holds the robot's current 28-DoF joint pose."""

    name = "hold"
    action_mode: ActionMode = "delta_28d"

    def __init__(self, chunk_size: int = 1) -> None:
        self.chunk_size = max(1, int(chunk_size))

    def predict(self, obs: ObservationPacket) -> ActionChunk:
        zeros = np.zeros((self.chunk_size, 28), dtype=np.float32)
        return ActionChunk(actions=zeros, mode="delta_28d")


class CallableVLAPolicy(BaseVLAPolicy):
    """Wraps any plain Python function `fn(obs) -> ActionChunk | np.ndarray` as a VLA policy."""

    def __init__(
        self,
        fn: Callable[[ObservationPacket], Union[ActionChunk, np.ndarray]],
        mode: ActionMode = "absolute_28d",
        name: str = "callable_vla",
        reset_fn: Optional[Callable[[str, Optional[Dict[str, Any]]], None]] = None,
    ) -> None:
        self._fn = fn
        self._reset_fn = reset_fn
        self.action_mode = mode
        self.name = str(name)

    def reset(self, instruction: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        super().reset(instruction, metadata)
        if self._reset_fn is not None:
            self._reset_fn(instruction, metadata)

    def predict(self, obs: ObservationPacket) -> ActionChunk:
        out = self._fn(obs)
        if isinstance(out, ActionChunk):
            return out
        return ActionChunk(actions=np.asarray(out, dtype=np.float32), mode=self.action_mode)


@register_vla_policy("remote_http")
class RemoteHTTPVLAPolicy(BaseVLAPolicy):
    """
    Zero-dependency HTTP/JSON client that connects DexGraspVLA Studio to a VLA policy
    running in another virtualenv, Docker container, or remote GPU server (`VLAPolicyServer`).
    """

    name = "remote_http"

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 30.0,
        image_format: str = "jpeg",
        jpeg_quality: int = 88,
        include_depth: bool = False,
        include_tactile_zones: bool = True,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.timeout_s = float(timeout_s)
        self.image_format = str(image_format)
        self.jpeg_quality = int(jpeg_quality)
        self.include_depth = bool(include_depth)
        self.include_tactile_zones = bool(include_tactile_zones)
        self._remote_info: Dict[str, Any] = {}

    def _post_json(self, route: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{route}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Remote VLA HTTP {e.code} on {route}: {err_body}") from e
        except urllib.error.URLError as e:
            raise ConnectionError(f"Failed to reach Remote VLA at {self.base_url}{route}: {e}") from e

    def health(self) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            self._remote_info = json.loads(resp.read().decode("utf-8"))
        return dict(self._remote_info)

    def reset(self, instruction: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        super().reset(instruction, metadata)
        self._post_json("/reset", {"instruction": str(instruction), "metadata": dict(metadata or {})})

    def predict(self, obs: ObservationPacket) -> ActionChunk:
        payload = obs.to_json_dict(
            image_format=self.image_format,
            jpeg_quality=self.jpeg_quality,
            include_depth=self.include_depth,
            include_tactile_zones=self.include_tactile_zones,
        )
        resp = self._post_json("/predict", payload)
        chunk = ActionChunk.from_json_dict(resp)
        self.action_mode = chunk.mode
        return chunk

    def info(self) -> Dict[str, Any]:
        base = super().info()
        base["base_url"] = self.base_url
        if self._remote_info:
            base["remote"] = self._remote_info
        return base


@register_vla_policy("tinytact")
class TinyTactVLAAdapter(BaseVLAPolicy):
    """Built-in adapter exposing `tinytact_vla.TinyTactVLA` (v1 25-DoF or v2 28-DoF) via `vla_api`."""

    name = "tinytact"

    def __init__(
        self,
        checkpoint: str,
        device: Optional[str] = None,
        pure_rgb: bool = False,
        ode_steps: int = 8,
    ) -> None:
        import torch
        from tinytact_vla import TinyTactVLA

        self._torch = torch
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.pure_rgb = bool(pure_rgb)
        self.ode_steps = int(ode_steps)
        self.checkpoint = str(checkpoint)

        ckpt = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
        cfg = ckpt.get("cfg") or ckpt.get("config")
        self.policy = TinyTactVLA(cfg).to(self.device).eval() if cfg is not None else TinyTactVLA().to(self.device).eval()
        state = ckpt.get("policy", ckpt.get("model", ckpt))
        self.policy.load_state_dict(state, strict=False)
        self._action_dim = int(getattr(self.policy.cfg, "action_dim", 28))
        self.action_mode = "delta_28d" if self._action_dim >= 28 else "delta_25d"

    def predict(self, obs: ObservationPacket) -> ActionChunk:
        from tinytact_vla.eval_rollout import _prepare_policy_inputs

        head_rgb = obs.head_rgb
        if head_rgb is None:
            head_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        wrist_rgb = obs.wrist_rgb
        if wrist_rgb is None:
            wrist_rgb = np.zeros((224, 224, 3), dtype=np.uint8)

        h_t, fov_t, w_t, q_t, hq_t = _prepare_policy_inputs(
            self.policy,
            head_rgb,
            wrist_rgb,
            obs.qpos_28d,
            pure_rgb=self.pure_rgb,
            device=self.device,
        )
        with self._torch.no_grad():
            pred = self.policy.sample_actions(
                head_img=h_t,
                head_fovea_img=fov_t,
                wrist_img=w_t,
                proprio=q_t,
                head_pose=hq_t,
                instructions=[obs.instruction or "pick up the object"],
                num_steps=self.ode_steps,
            )
            if isinstance(pred, dict):
                dq = pred["actions"]
            elif isinstance(pred, tuple):
                dq = pred[0]
            else:
                dq = pred
            arr = dq[0].detach().cpu().numpy().astype(np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        mode: ActionMode = "delta_28d" if arr.shape[1] >= 28 else "delta_25d"
        return ActionChunk(actions=arr[:, :28] if mode == "delta_28d" else arr[:, :25], mode=mode)


def load_vla_policy(spec: str, **kwargs: Any) -> BaseVLAPolicy:
    """
    Loads a VLA policy from:
      - An HTTP URL (`http://host:port` or `https://...`) -> `RemoteHTTPVLAPolicy`
      - A registered short name (`hold`, `tinytact`, or custom `@register_vla_policy`)
      - A Python dotted import path (`my_pkg.my_mod:MyVLAClass`)
    """
    s = str(spec).strip()
    if s.startswith("http://") or s.startswith("https://"):
        return RemoteHTTPVLAPolicy(base_url=s, **kwargs)
    low = s.lower()
    if low in POLICY_REGISTRY:
        return POLICY_REGISTRY[low](**kwargs)
    if ":" in s:
        mod_name, cls_name = s.split(":", 1)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        inst = cls(**kwargs)
        if not isinstance(inst, BaseVLAPolicy):
            raise TypeError(f"{s} must instantiate a BaseVLAPolicy subclass, got {type(inst)}")
        return inst
    raise ValueError(
        f"Unknown VLA policy spec {spec!r}. Use an http(s):// URL, a registered policy "
        f"({list_vla_policies()}), or 'module.path:ClassName'."
    )
