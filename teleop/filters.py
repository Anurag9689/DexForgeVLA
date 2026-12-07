"""
Signal conditioning, noise protection, running average, and smoothing filters
for low-latency vision teleoperation.

Includes:
- Vectorized One-Euro Filter (Casiez et al., CHI 2012) supporting per-axis anisotropic
  cutoff frequencies.
- Geodesic SO(3) Tangent-Space One-Euro Filter.
- RunningAverageFilter & RotationRunningAverageFilter (moving window mean + SO(3) SVD mean).
- SpikeGuard3D (soft continuous deadzone + single-frame outlier / sudden-movement clamp).
- JointActuationConditioner (running average + actuation_factor EMA + joint velocity slew cap).
- SlewRateLimiter for joint space and Cartesian velocity clamping.
"""

from collections import deque
import math
from typing import Union, Optional
import numpy as np
from scipy.spatial.transform import Rotation


def _smoothing_factor(dt: float, cutoff: np.ndarray) -> np.ndarray:
    """Computes discrete exponential smoothing factor alpha in (0, 1]."""
    tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))
    return 1.0 / (1.0 + tau / max(dt, 1e-5))


class OneEuroFilter:
    """
    Adaptive low-pass filter that suppresses webcam jitter at rest while preserving
    responsive motion during intentional trajectories.
    """

    def __init__(
        self,
        min_cutoff: Union[float, np.ndarray] = 1.0,
        beta: Union[float, np.ndarray] = 0.03,
        d_cutoff: Union[float, np.ndarray] = 1.0,
    ):
        self.min_cutoff = np.asarray(min_cutoff, dtype=np.float64)
        self.beta = np.asarray(beta, dtype=np.float64)
        self.d_cutoff = np.asarray(d_cutoff, dtype=np.float64)

        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def seed(self, x: np.ndarray, t: float) -> None:
        x_arr = np.asarray(x, dtype=np.float64).copy()
        self._x_prev = x_arr
        self._dx_prev = np.zeros_like(x_arr)
        self._t_prev = float(t)

    def filter(self, x: np.ndarray, t: float) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64).copy()
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x_arr
            self._dx_prev = np.zeros_like(x_arr)
            self._t_prev = float(t)
            return x_arr.copy()

        dt = max(float(t) - self._t_prev, 1e-4)
        self._t_prev = float(t)

        dx = (x_arr - self._x_prev) / dt
        alpha_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = _smoothing_factor(dt, cutoff)
        x_hat = alpha * x_arr + (1.0 - alpha) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


class RotationOneEuroFilter:
    """
    Tangent-space SO(3) One-Euro filter operating directly on 3x3 rotation matrices.
    Free from Euler gimbal singularities and quaternion sign-flip jumps.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.025,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        self._r_prev: Optional[np.ndarray] = None
        self._vel_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._r_prev = None
        self._vel_prev = None
        self._t_prev = None

    def seed(self, r_mat: np.ndarray, t: float) -> None:
        self._r_prev = np.asarray(r_mat, dtype=np.float64).reshape(3, 3).copy()
        self._vel_prev = np.zeros(3, dtype=np.float64)
        self._t_prev = float(t)

    def filter(self, r_mat: np.ndarray, t: float) -> np.ndarray:
        r_curr = np.asarray(r_mat, dtype=np.float64).reshape(3, 3)
        if self._r_prev is None or self._t_prev is None:
            self._r_prev = r_curr.copy()
            self._vel_prev = np.zeros(3, dtype=np.float64)
            self._t_prev = float(t)
            return r_curr.copy()

        dt = max(float(t) - self._t_prev, 1e-4)
        self._t_prev = float(t)

        delta_rotvec = Rotation.from_matrix(r_curr @ self._r_prev.T).as_rotvec()
        omega = delta_rotvec / dt

        alpha_d = float(_smoothing_factor(dt, np.asarray(self.d_cutoff)))
        omega_hat = alpha_d * omega + (1.0 - alpha_d) * self._vel_prev

        speed = float(np.linalg.norm(omega_hat))
        cutoff = self.min_cutoff + self.beta * speed
        alpha = float(_smoothing_factor(dt, np.asarray(cutoff)))

        r_filt = Rotation.from_rotvec(alpha * delta_rotvec).as_matrix() @ self._r_prev
        self._r_prev = r_filt.copy()
        self._vel_prev = omega_hat
        return r_filt.copy()


class SlewRateLimiter:
    """Clamps step-to-step change to max_rate * dt per element."""

    def __init__(self, max_rate: Union[float, np.ndarray]):
        self.max_rate = np.asarray(max_rate, dtype=np.float64)
        self._prev: Optional[np.ndarray] = None

    def reset(self, value: Optional[np.ndarray] = None) -> None:
        self._prev = None if value is None else np.asarray(value, dtype=np.float64).copy()

    def apply(self, target: np.ndarray, dt: float) -> np.ndarray:
        tgt = np.asarray(target, dtype=np.float64).copy()
        if self._prev is None:
            self._prev = tgt
            return tgt.copy()
        max_delta = self.max_rate * max(float(dt), 1e-4)
        delta = np.clip(tgt - self._prev, -max_delta, max_delta)
        out = self._prev + delta
        self._prev = out
        return out.copy()


class RunningAverageFilter:
    """Fixed-window circular moving average filter for vectors."""

    def __init__(self, window_size: int = 5):
        self.window_size = max(1, int(window_size))
        self._buf: deque = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self._buf.clear()

    def seed(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64).copy()
        self._buf.clear()
        for _ in range(self.window_size):
            self._buf.append(arr.copy())

    def filter(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64).copy()
        self._buf.append(arr)
        if len(self._buf) == 1:
            return arr
        return np.mean(np.stack(self._buf, axis=0), axis=0)


class RotationRunningAverageFilter:
    """
    Fixed-window moving average on SO(3) using exact Chordal L2 SVD projection.
    Eliminates rotational jitter cleanly with det(R) == +1.
    """

    def __init__(self, window_size: int = 5):
        self.window_size = max(1, int(window_size))
        self._buf: deque = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self._buf.clear()

    def seed(self, r_mat: np.ndarray) -> None:
        r = np.asarray(r_mat, dtype=np.float64).reshape(3, 3).copy()
        self._buf.clear()
        for _ in range(self.window_size):
            self._buf.append(r.copy())

    @staticmethod
    def project_so3(mat: np.ndarray) -> np.ndarray:
        u, _, vt = np.linalg.svd(mat)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1.0
        return u @ vt

    def filter(self, r_mat: np.ndarray) -> np.ndarray:
        r = np.asarray(r_mat, dtype=np.float64).reshape(3, 3).copy()
        self._buf.append(r)
        if len(self._buf) == 1:
            return r
        m_avg = np.mean(np.stack(self._buf, axis=0), axis=0)
        return self.project_so3(m_avg)


class SpikeGuard3D:
    """
    Protects against sudden noisy detection spikes and tiny stationary tremor:
    1. Rejects / rate-clamps sudden single-frame jumps above `max_speed_mps * dt`.
    2. Applies a continuous C^0 soft deadband below `deadband_m` around current output.
    """

    def __init__(
        self,
        max_speed_mps: float = 0.45,
        deadband_m: float = 0.0025,
        outlier_jump_m: float = 0.14,
    ):
        self.max_speed_mps = float(max_speed_mps)
        self.deadband_m = float(deadband_m)
        self.outlier_jump_m = float(outlier_jump_m)
        self._last: Optional[np.ndarray] = None
        self._last_t: Optional[float] = None

    def reset(self) -> None:
        self._last = None
        self._last_t = None

    def seed(self, pos: np.ndarray, t: float) -> None:
        self._last = np.asarray(pos, dtype=np.float64).copy()
        self._last_t = float(t)

    def filter(self, pos: np.ndarray, t: float) -> np.ndarray:
        p = np.asarray(pos, dtype=np.float64).copy()
        if self._last is None or self._last_t is None:
            self._last = p
            self._last_t = float(t)
            return p.copy()

        dt = max(float(t) - self._last_t, 1e-4)
        self._last_t = float(t)

        delta = p - self._last
        dist = float(np.linalg.norm(delta))

        # 1. Soft radial deadband suppresses micro-tremor smoothly
        if dist <= self.deadband_m:
            return self._last.copy()

        eff_dist = dist - self.deadband_m
        dir_vec = delta / dist

        # 2. Sudden spike / outlier guard: heavily damp single-frame teleports
        if dist > self.outlier_jump_m:
            max_step = 0.25 * self.max_speed_mps * dt
        else:
            max_step = self.max_speed_mps * dt

        step = min(eff_dist, max_step)
        out = self._last + step * dir_vec
        self._last = out
        return out.copy()


class JointActuationConditioner:
    """
    Smooth control bridge between target joint positions and robot actuators:
    1. Maintains a moving RunningAverageFilter across target joint snapshots.
    2. Applies user-tunable `actuation_factor` (alpha in (0, 1]) EMA blending
       against previous commanded joint angles so high-frequency hand noise transfers minimally.
    3. Enforces a joint velocity SlewRateLimiter protecting against sudden movements.
    """

    def __init__(
        self,
        actuation_factor: float = 0.35,
        window_size: int = 4,
        max_joint_vel: Union[float, np.ndarray] = 1.8,
        init_value: Optional[np.ndarray] = None,
    ):
        self.actuation_factor = float(np.clip(actuation_factor, 0.02, 1.0))
        self.avg = RunningAverageFilter(window_size=window_size)
        self.slew = SlewRateLimiter(max_rate=max_joint_vel)
        self._state: Optional[np.ndarray] = None
        if init_value is not None:
            self.reset(init_value)

    def set_actuation_factor(self, value: float) -> float:
        self.actuation_factor = float(np.clip(value, 0.02, 1.0))
        return self.actuation_factor

    def reset(self, value: Optional[np.ndarray] = None) -> None:
        if value is None:
            self.avg.reset()
            self.slew.reset(None)
            self._state = None
        else:
            v = np.asarray(value, dtype=np.float64).copy()
            self.avg.seed(v)
            self.slew.reset(v)
            self._state = v.copy()

    def apply(self, target_joints: np.ndarray, dt: float) -> np.ndarray:
        tgt = self.avg.filter(target_joints)
        if self._state is None:
            self._state = tgt.copy()
            self.slew.reset(self._state)
            return self._state.copy()

        blended = (1.0 - self.actuation_factor) * self._state + self.actuation_factor * tgt
        limited = self.slew.apply(blended, dt)
        self._state = limited.copy()
        return limited
