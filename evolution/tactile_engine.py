"""
Hybrid Tactile Brain (`EggrollMinGRU` + Modern Causal Transformer with
`QK-Norm + RoPE + SwiGLU` + 24-tick lookback + 4 Phase Bookmarks),
Canonical 148D Real-Sensor Builder (CPU/GPU Parity), and Smooth Quadrature Wiggle.
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diagnostics.verbose_logger import log_anomaly
from evolution.eggroll import (
    EggrollLinear,
    EggrollMinGRUCell,
    EggrollPerturbationCache,
    assign_eggroll_layer_ids,
)
from tactile.tactile_sensor_suite import TACTILE_ZONE_SPECS
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER


ACTUATOR_NAMES_25: Tuple[str, ...] = (
    "actuator1",
    "actuator2",
    "actuator3",
    "actuator4",
    "actuator5",
    "actuator6",
    "actuator7",
    "rh_A_THJ5",
    "rh_A_THJ4",
    "rh_A_THJ3",
    "rh_A_THJ2",
    "rh_A_THJ1",
    "rh_A_FFJ4",
    "rh_A_FFJ3",
    "rh_A_FFJ0",
    "rh_A_MFJ4",
    "rh_A_MFJ3",
    "rh_A_MFJ0",
    "rh_A_RFJ4",
    "rh_A_RFJ3",
    "rh_A_RFJ0",
    "rh_A_LFJ5",
    "rh_A_LFJ4",
    "rh_A_LFJ3",
    "rh_A_LFJ0",
)


@dataclass(frozen=True)
class PhaseSpec:
    phase_id: int
    name: str
    arm_nudge_cap: float
    hand_nudge_cap: float
    wiggle_gain: float


PHASE_SPECS: Tuple[PhaseSpec, ...] = (
    PhaseSpec(0, "approach", 0.010, 0.030, 0.00),
    PhaseSpec(1, "descend", 0.015, 0.060, 0.35),
    PhaseSpec(2, "contact_probe", 0.025, 0.180, 1.00),
    PhaseSpec(3, "close_settle", 0.020, 0.150, 0.45),
    PhaseSpec(4, "lift", 0.015, 0.100, 0.00),
    PhaseSpec(5, "hold_disturb", 0.012, 0.120, 0.00),
    PhaseSpec(6, "place_transit", 0.010, 0.080, 0.00),
    PhaseSpec(7, "place_lower", 0.020, 0.080, 0.00),
    PhaseSpec(8, "place_release", 0.015, 0.150, 0.00),
    PhaseSpec(9, "push_contact_stroke", 0.025, 0.140, 0.25),
)

NUM_PHASES: int = len(PHASE_SPECS)
PHASE_NAME_TO_ID: Dict[str, int] = {p.name: p.phase_id for p in PHASE_SPECS}
# Bookmark slot saved upon completing: 1=descend, 2=contact_probe, 4=lift, 6=place_transit
BOOKMARK_PHASE_TO_SLOT: Dict[int, int] = {1: 0, 2: 1, 4: 2, 6: 3}

# 5 digit touch sensor triplets (distal, middle, proximal) in TACTILE_ZONE_SPECS 0..14
_DIGIT_ZONE_GROUPS: Tuple[Tuple[int, int, int], ...] = (
    (0, 5, 10),
    (1, 6, 11),
    (2, 7, 12),
    (3, 8, 13),
    (4, 9, 14),
)


@dataclass
class SensorLayout:
    """Cached sensor and actuator indices enabling identical CPU/GPU 148D readout."""

    touch_adrs_28: np.ndarray
    wrist_force_adr: int
    wrist_torque_adr: int
    arm_torque_adrs_7: np.ndarray
    act_ids_25: np.ndarray
    act_lower_25: np.ndarray
    act_upper_25: np.ndarray
    act_mid_25: np.ndarray
    act_half_25: np.ndarray
    sensordata_obs_idx_41: np.ndarray  # [28 touch, 3 wf, 3 wt, 7 arm_trq]
    _torch_cache: Dict[str, Dict[str, torch.Tensor]]

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> "SensorLayout":
        touch_adrs = np.full(28, -1, dtype=np.int64)
        missing_sensors: List[str] = []
        for i, (sname, _, _, _) in enumerate(TACTILE_ZONE_SPECS):
            try:
                touch_adrs[i] = int(model.sensor_adr[int(model.sensor(sname).id)])
            except Exception:
                touch_adrs[i] = -1
                missing_sensors.append(sname)

        def _try_adr(name: str) -> int:
            try:
                return int(model.sensor_adr[int(model.sensor(name).id)])
            except Exception:
                missing_sensors.append(name)
                return -1

        wf_adr = _try_adr("wrist_force")
        wt_adr = _try_adr("wrist_torque")
        arm_trq = np.array([_try_adr(f"arm_torque_{i}") for i in range(1, 8)], dtype=np.int64)
        if missing_sensors:
            log_anomaly(
                "evolution.sensor",
                "MISSING_MUJOCO_SENSOR",
                f"SensorLayout missing {len(missing_sensors)} MuJoCo sensor(s): {missing_sensors[:6]}",
                severity="WARNING",
                rate_limit_key="missing_mj_sensor",
                min_interval_s=30.0,
                missing_sensors=missing_sensors,
            )
        act_ids = np.array([int(model.actuator(n).id) for n in ACTUATOR_NAMES_25], dtype=np.int64)

        act_lower = np.concatenate([FRANKA_ACT_LOWER, SHADOW_ACT_LOWER]).astype(np.float32)
        act_upper = np.concatenate([FRANKA_ACT_UPPER, SHADOW_ACT_UPPER]).astype(np.float32)
        act_mid = 0.5 * (act_lower + act_upper)
        act_half = np.maximum(0.5 * (act_upper - act_lower), 1e-4).astype(np.float32)

        obs_41: List[int] = list(touch_adrs)
        for k in range(3):
            obs_41.append(wf_adr + k if wf_adr >= 0 else -1)
        for k in range(3):
            obs_41.append(wt_adr + k if wt_adr >= 0 else -1)
        obs_41.extend(int(a) for a in arm_trq)

        return cls(
            touch_adrs_28=touch_adrs,
            wrist_force_adr=wf_adr,
            wrist_torque_adr=wt_adr,
            arm_torque_adrs_7=arm_trq,
            act_ids_25=act_ids,
            act_lower_25=act_lower,
            act_upper_25=act_upper,
            act_mid_25=act_mid,
            act_half_25=act_half,
            sensordata_obs_idx_41=np.array(obs_41, dtype=np.int64),
            _torch_cache={},
        )

    def torch_tensors(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> Dict[str, torch.Tensor]:
        dev = torch.device(device)
        key = f"{dev}_{dtype}"
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        idx_41 = np.maximum(self.sensordata_obs_idx_41, 0)
        mask_41 = (self.sensordata_obs_idx_41 >= 0).astype(np.float32)
        arm_caps = np.array([p.arm_nudge_cap for p in PHASE_SPECS], dtype=np.float32)
        hand_caps = np.array([p.hand_nudge_cap for p in PHASE_SPECS], dtype=np.float32)
        wig_gains = np.array([p.wiggle_gain for p in PHASE_SPECS], dtype=np.float32)
        t_dict = {
            "obs_idx_41": torch.tensor(idx_41, dtype=torch.long, device=dev),
            "obs_mask_41": torch.tensor(mask_41, dtype=dtype, device=dev),
            "act_ids_25": torch.tensor(self.act_ids_25, dtype=torch.long, device=dev),
            "act_lower_25": torch.tensor(self.act_lower_25, dtype=dtype, device=dev),
            "act_upper_25": torch.tensor(self.act_upper_25, dtype=dtype, device=dev),
            "act_mid_25": torch.tensor(self.act_mid_25, dtype=dtype, device=dev),
            "act_half_25": torch.tensor(self.act_half_25, dtype=dtype, device=dev),
            "arm_caps": torch.tensor(arm_caps, dtype=dtype, device=dev),
            "hand_caps": torch.tensor(hand_caps, dtype=dtype, device=dev),
            "wiggle_gains": torch.tensor(wig_gains, dtype=dtype, device=dev),
        }
        self._torch_cache[key] = t_dict
        return t_dict


def encode_sensor_obs_148d_torch(
    touch_28: torch.Tensor,
    prev_touch_log_28: torch.Tensor,
    wrist_force_3: torch.Tensor,
    wrist_torque_3: torch.Tensor,
    arm_torque_7: torch.Tensor,
    act_pos_25: torch.Tensor,
    act_vel_25: torch.Tensor,
    base_target_25: torch.Tensor,
    phase_progress: torch.Tensor,
    wiggle_phase_rad: torch.Tensor,
    act_mid_25: torch.Tensor,
    act_half_25: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Canonical 148D real-sensor feature builder shared identically by GPU rollouts and CPU GUI:
      - `[0:28]`: `log1p(touch) / 3.0`
      - `[28:56]`: `tanh(4 * (touch_log - prev_touch_log))`
      - `[56:62]`: `tanh(wrist_force / 25.0)`, `tanh(wrist_torque / 5.0)`
      - `[62:69]`: `tanh(arm_torque / 40.0)`
      - `[69:94]`: normalized actuator positions in `[-2, 2]`
      - `[94:119]`: `tanh(actuator_velocity / 3.0)`
      - `[119:144]`: `tanh((base_target - act_pos) / 0.5)`
      - `[144:148]`: `[phase_progress, active_digits_frac, sin(wt), cos(wt)]`
    """
    touch_pos = torch.relu(torch.nan_to_num(touch_28, nan=0.0, posinf=1e4, neginf=0.0))
    prev_tl = torch.nan_to_num(prev_touch_log_28, nan=0.0, posinf=3.0, neginf=0.0)
    wf_raw = torch.nan_to_num(wrist_force_3, nan=0.0, posinf=1e4, neginf=-1e4)
    wt_raw = torch.nan_to_num(wrist_torque_3, nan=0.0, posinf=1e4, neginf=-1e4)
    trq_raw = torch.nan_to_num(arm_torque_7, nan=0.0, posinf=1e4, neginf=-1e4)
    apos_raw = torch.nan_to_num(act_pos_25, nan=0.0, posinf=10.0, neginf=-10.0)
    avel_raw = torch.nan_to_num(act_vel_25, nan=0.0, posinf=50.0, neginf=-50.0)
    btgt_raw = torch.nan_to_num(base_target_25, nan=0.0, posinf=10.0, neginf=-10.0)

    touch_log = torch.log1p(touch_pos).clamp(max=9.0) / 3.0
    touch_delta = torch.tanh((touch_log - prev_tl) * 4.0)

    wf_scaled = torch.tanh(wf_raw / 25.0)
    wt_scaled = torch.tanh(wt_raw / 5.0)
    trq_scaled = torch.tanh(trq_raw / 40.0)

    pos_norm = ((apos_raw - act_mid_25) / act_half_25.clamp(min=1e-4)).clamp(-2.0, 2.0)
    vel_norm = torch.tanh(avel_raw / 3.0)
    plan_gap = torch.tanh((btgt_raw - apos_raw) / 0.5)

    # Active digit fraction from real <touch> groups (5 digits: TH, FF, MF, RF, LF)
    digit_sums = torch.stack(
        [touch_pos[..., g0] + touch_pos[..., g1] + touch_pos[..., g2] for (g0, g1, g2) in _DIGIT_ZONE_GROUPS],
        dim=-1,
    )
    active_frac = (digit_sums >= 0.15).to(touch_log.dtype).sum(dim=-1) / 5.0

    clock_feats = torch.stack(
        [
            torch.nan_to_num(phase_progress, nan=0.0, posinf=1.0, neginf=0.0).to(touch_log.dtype).clamp(0.0, 1.0),
            active_frac,
            torch.sin(torch.nan_to_num(wiggle_phase_rad, nan=0.0, posinf=0.0, neginf=0.0).to(touch_log.dtype)),
            torch.cos(torch.nan_to_num(wiggle_phase_rad, nan=0.0, posinf=0.0, neginf=0.0).to(touch_log.dtype)),
        ],
        dim=-1,
    )

    obs_148 = torch.cat(
        [
            touch_log,
            touch_delta,
            wf_scaled,
            wt_scaled,
            trq_scaled,
            pos_norm,
            vel_norm,
            plan_gap,
            clock_feats,
        ],
        dim=-1,
    )
    obs_148 = torch.nan_to_num(obs_148, nan=0.0, posinf=2.0, neginf=-2.0)
    touch_log = torch.nan_to_num(touch_log, nan=0.0, posinf=3.0, neginf=0.0)
    return obs_148, touch_log


def build_sensor_obs_148d_gpu(
    dw,
    layout: SensorLayout,
    prev_touch_log_28: torch.Tensor,
    base_target_25: torch.Tensor,
    phase_progress: torch.Tensor,
    wiggle_phase_rad: torch.Tensor,
    n_worlds: Optional[int] = None,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy builds `(W, 148)` real-sensor observations directly from `mujoco_warp` state."""
    import warp as wp

    t = layout.torch_tensors(device=device, dtype=dtype)
    sd = wp.to_torch(dw.sensordata).to(dtype=dtype)
    alen = wp.to_torch(dw.actuator_length).to(dtype=dtype)
    avel = wp.to_torch(dw.actuator_velocity).to(dtype=dtype)
    if n_worlds is not None:
        W = int(n_worlds)
        sd = sd[:W]
        alen = alen[:W]
        avel = avel[:W]

    raw_41 = sd[:, t["obs_idx_41"]] * t["obs_mask_41"].unsqueeze(0)
    act_pos = alen[:, t["act_ids_25"]]
    act_vel = avel[:, t["act_ids_25"]]

    return encode_sensor_obs_148d_torch(
        touch_28=raw_41[:, 0:28],
        prev_touch_log_28=prev_touch_log_28,
        wrist_force_3=raw_41[:, 28:31],
        wrist_torque_3=raw_41[:, 31:34],
        arm_torque_7=raw_41[:, 34:41],
        act_pos_25=act_pos,
        act_vel_25=act_vel,
        base_target_25=base_target_25,
        phase_progress=phase_progress,
        wiggle_phase_rad=wiggle_phase_rad,
        act_mid_25=t["act_mid_25"].unsqueeze(0),
        act_half_25=t["act_half_25"].unsqueeze(0),
    )


def build_sensor_obs_148d_cpu(
    data: mujoco.MjData,
    layout: SensorLayout,
    prev_touch_log_28: torch.Tensor,
    base_target_25: torch.Tensor,
    phase_progress: float,
    wiggle_phase_rad: float,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Builds `(1, 148)` real-sensor observations from CPU `mujoco.MjData`."""
    dev = torch.device(device)
    t = layout.torch_tensors(device=dev, dtype=dtype)
    sd = torch.as_tensor(np.asarray(data.sensordata, dtype=np.float32), device=dev, dtype=dtype)
    alen = torch.as_tensor(np.asarray(data.actuator_length, dtype=np.float32), device=dev, dtype=dtype)
    avel = torch.as_tensor(np.asarray(data.actuator_velocity, dtype=np.float32), device=dev, dtype=dtype)

    raw_41 = (sd[t["obs_idx_41"]] * t["obs_mask_41"]).unsqueeze(0)
    act_pos = alen[t["act_ids_25"]].unsqueeze(0)
    act_vel = avel[t["act_ids_25"]].unsqueeze(0)

    prev_t = prev_touch_log_28.to(device=dev, dtype=dtype).reshape(1, 28)
    base_t = base_target_25.to(device=dev, dtype=dtype).reshape(1, 25)
    prog_t = torch.tensor([float(phase_progress)], dtype=dtype, device=dev)
    wig_t = torch.tensor([float(wiggle_phase_rad)], dtype=dtype, device=dev)

    return encode_sensor_obs_148d_torch(
        touch_28=raw_41[:, 0:28],
        prev_touch_log_28=prev_t,
        wrist_force_3=raw_41[:, 28:31],
        wrist_torque_3=raw_41[:, 31:34],
        arm_torque_7=raw_41[:, 34:41],
        act_pos_25=act_pos,
        act_vel_25=act_vel,
        base_target_25=base_t,
        phase_progress=prog_t,
        wiggle_phase_rad=wig_t,
        act_mid_25=t["act_mid_25"].unsqueeze(0),
        act_half_25=t["act_half_25"].unsqueeze(0),
    )


class UnitRMSNorm(nn.Module):
    """Parameter-free RMS normalization for perturbation-stable activations & QK-Norm."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms


def _apply_rope(x: torch.Tensor, positions: torch.Tensor, base_theta: float = 10000.0) -> torch.Tensor:
    """
    Applies rotary positional embedding to `x` of shape `(B, H, L, D_h)` with `positions` `(L,)`.
    """
    D_h = int(x.shape[-1])
    half = D_h // 2
    freq_seq = torch.arange(0, half, dtype=torch.float32, device=x.device) / float(half)
    inv_freq = base_theta ** (-freq_seq)
    angles = positions.to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)  # (L, half)
    cos = torch.cos(angles).to(dtype=x.dtype).view(1, 1, -1, half)
    sin = torch.sin(angles).to(dtype=x.dtype).view(1, 1, -1, half)

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    return torch.stack([rot_even, rot_odd], dim=-1).flatten(-2)


@dataclass
class PhaseTactileConfig:
    obs_dim: int = 148
    n_phases: int = NUM_PHASES
    phase_emb_dim: int = 16
    d_model: int = 128
    n_heads: int = 4
    ffn_dim: int = 256
    window_len: int = 24
    n_bookmarks: int = 4
    out_dim: int = 28
    eggroll_rank: int = 2


@dataclass
class TactileEngineState:
    h_mingru: torch.Tensor
    k_ring: torch.Tensor
    v_ring: torch.Tensor
    ring_valid: torch.Tensor
    k_bm: torch.Tensor
    v_bm: torch.Tensor
    bm_valid: torch.Tensor
    step_idx: torch.Tensor


class PhaseTactileNeuralEngine(nn.Module):
    """
    Hybrid Tactile Reflex Engine (~223K params):
      - One-hot Phase Tag -> `EggrollLinear(10 -> 16)`
      - Input Fusion -> `EggrollLinear(164 -> 128) + RMSNorm`
      - Layer 1: `EggrollMinGRUCell(128)` + Residual + `RMSNorm`
      - Layer 2A: 4-Head Causal Transformer (`EggrollLinear` Q/K/V/O + `QK-Norm` + `RoPE` +
                  `24`-tick rolling KV ring + `4` Phase Bookmark slots)
      - Layer 2B: `SwiGLU` FFN (`128 -> 256 -> 128`)
      - Output Head: `EggrollLinear(128 -> 28)` (`7` arm nudges + `18` hand nudges + `3` wiggle dials)
    """

    def __init__(self, cfg: Optional[PhaseTactileConfig] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else PhaseTactileConfig()
        c = self.cfg
        if c.d_model % c.n_heads != 0 or (c.d_model // c.n_heads) % 2 != 0:
            raise ValueError(f"d_model={c.d_model} must be evenly divisible by 2*n_heads={2*c.n_heads}")
        self.head_dim = c.d_model // c.n_heads

        self.phase_proj = EggrollLinear(c.n_phases, c.phase_emb_dim, rank=c.eggroll_rank, bias=False)
        self.in_proj = EggrollLinear(c.obs_dim + c.phase_emb_dim, c.d_model, rank=c.eggroll_rank)
        self.in_norm = UnitRMSNorm()

        self.mingru = EggrollMinGRUCell(c.d_model, rank=c.eggroll_rank)
        self.attn_in_norm = UnitRMSNorm()

        self.q_proj = EggrollLinear(c.d_model, c.d_model, rank=c.eggroll_rank)
        self.k_proj = EggrollLinear(c.d_model, c.d_model, rank=c.eggroll_rank)
        self.v_proj = EggrollLinear(c.d_model, c.d_model, rank=c.eggroll_rank)
        self.o_proj = EggrollLinear(c.d_model, c.d_model, rank=c.eggroll_rank)
        self.qk_norm = UnitRMSNorm()
        self.ffn_in_norm = UnitRMSNorm()

        self.ffn_gate = EggrollLinear(c.d_model, c.ffn_dim, rank=c.eggroll_rank)
        self.ffn_up = EggrollLinear(c.d_model, c.ffn_dim, rank=c.eggroll_rank)
        self.ffn_down = EggrollLinear(c.ffn_dim, c.d_model, rank=c.eggroll_rank)
        self.out_norm = UnitRMSNorm()

        self.out_head = EggrollLinear(c.d_model, c.out_dim, rank=c.eggroll_rank)
        self._init_near_identity_head()
        assign_eggroll_layer_ids(self)

    def _init_near_identity_head(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.out_head.weight, mean=0.0, std=1e-3)
            if self.out_head.bias is not None:
                self.out_head.bias.zero_()
                if self.out_head.bias.numel() >= 28:
                    # Mild initial wiggle bias (~0.38 after sigmoid; gated to 0 except feel phases)
                    self.out_head.bias[25:28].fill_(-0.5)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> TactileEngineState:
        dev = torch.device(device)
        c = self.cfg
        B, H, D_h = int(batch_size), c.n_heads, self.head_dim
        return TactileEngineState(
            h_mingru=torch.zeros((B, c.d_model), dtype=dtype, device=dev),
            k_ring=torch.zeros((B, H, c.window_len, D_h), dtype=dtype, device=dev),
            v_ring=torch.zeros((B, H, c.window_len, D_h), dtype=dtype, device=dev),
            ring_valid=torch.zeros((B, c.window_len), dtype=torch.bool, device=dev),
            k_bm=torch.zeros((B, H, c.n_bookmarks, D_h), dtype=dtype, device=dev),
            v_bm=torch.zeros((B, H, c.n_bookmarks, D_h), dtype=dtype, device=dev),
            bm_valid=torch.zeros((B, c.n_bookmarks), dtype=torch.bool, device=dev),
            step_idx=torch.zeros((1,), dtype=torch.int64, device=dev),
        )

    def save_phase_bookmark(
        self,
        state: TactileEngineState,
        slot_idx: int,
        mask: Optional[torch.Tensor] = None,
    ) -> TactileEngineState:
        """Copies the latest rolling KV slot into persistent Phase Bookmark slot `slot_idx`."""
        slot = int(slot_idx)
        if slot < 0 or slot >= self.cfg.n_bookmarks:
            raise ValueError(f"Bookmark slot_idx={slot} out of range [0, {self.cfg.n_bookmarks})")
        k_latest = state.k_ring[:, :, -1:, :]
        v_latest = state.v_ring[:, :, -1:, :]
        has_token = state.ring_valid[:, -1:]
        if mask is not None:
            m = mask.to(device=has_token.device, dtype=torch.bool).view(-1, 1)
            has_token = has_token & m

        k_bm = state.k_bm.clone()
        v_bm = state.v_bm.clone()
        bm_valid = state.bm_valid.clone()

        m_kv = has_token.view(-1, 1, 1, 1)
        k_bm[:, :, slot : slot + 1, :] = torch.where(m_kv, k_latest, k_bm[:, :, slot : slot + 1, :])
        v_bm[:, :, slot : slot + 1, :] = torch.where(m_kv, v_latest, v_bm[:, :, slot : slot + 1, :])
        bm_valid[:, slot : slot + 1] = bm_valid[:, slot : slot + 1] | has_token

        return TactileEngineState(
            h_mingru=state.h_mingru,
            k_ring=state.k_ring,
            v_ring=state.v_ring,
            ring_valid=state.ring_valid,
            k_bm=k_bm,
            v_bm=v_bm,
            bm_valid=bm_valid,
            step_idx=state.step_idx,
        )

    def step(
        self,
        obs_148: torch.Tensor,
        phase_id: torch.Tensor,
        state: TactileEngineState,
        pert_cache: Optional[EggrollPerturbationCache] = None,
    ) -> Tuple[torch.Tensor, TactileEngineState]:
        """Single-tick stateful forward step (`(B, 148)` -> `(B, 28)` + next state)."""
        c = self.cfg
        B = int(obs_148.shape[0])
        p_onehot = F.one_hot(phase_id.long().clamp(0, c.n_phases - 1), num_classes=c.n_phases).to(obs_148.dtype)
        p_emb = self.phase_proj(p_onehot, pert_cache)
        x = self.in_norm(self.in_proj(torch.cat([obs_148, p_emb], dim=-1), pert_cache))

        h_next = self.mingru.step(x, state.h_mingru, pert_cache=pert_cache)
        x = self.attn_in_norm(x + h_next)

        q = self.q_proj(x, pert_cache).view(B, c.n_heads, 1, self.head_dim)
        k = self.k_proj(x, pert_cache).view(B, c.n_heads, 1, self.head_dim)
        v = self.v_proj(x, pert_cache).view(B, c.n_heads, 1, self.head_dim)

        q = _apply_rope(self.qk_norm(q), state.step_idx)
        k = _apply_rope(self.qk_norm(k), state.step_idx)

        k_ring_new = torch.cat([state.k_ring[:, :, 1:, :], k], dim=2)
        v_ring_new = torch.cat([state.v_ring[:, :, 1:, :], v], dim=2)
        ring_valid_new = torch.cat(
            [state.ring_valid[:, 1:], torch.ones((B, 1), dtype=torch.bool, device=obs_148.device)],
            dim=1,
        )

        k_all = torch.cat([state.k_bm, k_ring_new], dim=2)
        v_all = torch.cat([state.v_bm, v_ring_new], dim=2)
        valid_all = torch.cat([state.bm_valid, ring_valid_new], dim=1)

        scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        scores = scores.masked_fill(~valid_all[:, None, None, :], -1e9)
        probs = torch.softmax(scores, dim=-1)
        attn_ctx = torch.matmul(probs, v_all).transpose(1, 2).reshape(B, c.d_model)
        attn_out = self.o_proj(attn_ctx, pert_cache)

        x = self.ffn_in_norm(x + attn_out)
        ffn_out = self.ffn_down(
            F.silu(self.ffn_gate(x, pert_cache)) * self.ffn_up(x, pert_cache),
            pert_cache,
        )
        x = self.out_norm(x + ffn_out)
        raw_out = self.out_head(x, pert_cache)

        next_state = TactileEngineState(
            h_mingru=h_next,
            k_ring=k_ring_new,
            v_ring=v_ring_new,
            ring_valid=ring_valid_new,
            k_bm=state.k_bm,
            v_bm=state.v_bm,
            bm_valid=state.bm_valid,
            step_idx=state.step_idx + 1,
        )
        return raw_out, next_state

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        phase_seq: torch.Tensor,
        pert_cache: Optional[EggrollPerturbationCache] = None,
    ) -> torch.Tensor:
        """
        Full-sequence causal windowed forward pass `(B, T, 148)` -> `(B, T, 28)` (no bookmarks).
        Used for verification and sequence-level diagnostics matching `step()` tick-for-tick.
        """
        c = self.cfg
        B, T, _ = obs_seq.shape
        p_onehot = F.one_hot(phase_seq.long().clamp(0, c.n_phases - 1), num_classes=c.n_phases).to(obs_seq.dtype)
        p_emb = self.phase_proj(p_onehot, pert_cache)
        x = self.in_norm(self.in_proj(torch.cat([obs_seq, p_emb], dim=-1), pert_cache))

        h_seq, _ = self.mingru.forward_seq(x, h0=None, pert_cache=pert_cache)
        x = self.attn_in_norm(x + h_seq)

        pos = torch.arange(T, dtype=torch.int64, device=obs_seq.device)
        q = self.q_proj(x, pert_cache).view(B, T, c.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x, pert_cache).view(B, T, c.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x, pert_cache).view(B, T, c.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(self.qk_norm(q), pos)
        k = _apply_rope(self.qk_norm(k), pos)

        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        mask = (diff >= 0) & (diff < c.window_len)  # (T, T) causal sliding window

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        scores = scores.masked_fill(~mask.view(1, 1, T, T), -1e9)
        probs = torch.softmax(scores, dim=-1)
        attn_ctx = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, c.d_model)
        attn_out = self.o_proj(attn_ctx, pert_cache)

        x = self.ffn_in_norm(x + attn_out)
        ffn_out = self.ffn_down(
            F.silu(self.ffn_gate(x, pert_cache)) * self.ffn_up(x, pert_cache),
            pert_cache,
        )
        x = self.out_norm(x + ffn_out)
        return self.out_head(x, pert_cache)

    def count_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def save_checkpoint(self, path: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "config": asdict(self.cfg),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str,
        device: torch.device | str = "cpu",
    ) -> Tuple["PhaseTactileNeuralEngine", Dict[str, Any]]:
        payload = torch.load(path, map_location=device, weights_only=False)
        cfg = PhaseTactileConfig(**payload["config"])
        model = cls(cfg).to(device)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.eval()
        return model, dict(payload.get("metadata", {}))


def apply_reflex_and_wiggle(
    raw_out_28: torch.Tensor,
    base_target_25: torch.Tensor,
    cur_pos_25: torch.Tensor,
    prev_nudge_25: torch.Tensor,
    phase_id: torch.Tensor,
    wiggle_phase_rad: torch.Tensor,
    layout: SensorLayout,
    ema_alpha: float = 0.45,
    max_arm_slew: float = 0.12,
    max_hand_slew: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Converts raw 28D brain outputs into safe smoothed motor targets:
      1. Bounds raw 25D motor nudges cleanly by phase limits.
      2. Applies EMA temporal smoothing (`ema_alpha * bounded + (1 - ema_alpha) * prev_nudge`).
      3. Synthesizes smooth quadrature sine micro-wiggle (`~1.5-3 mm` tip sweep) scaled by
         learned `wiggle_dials = sigmoid(out[:, 25:28]) * phase_wiggle_gain`.
      4. Adds bounded slew-limited residuals to `base_target_25` and enforces actuator limits
         (preserving exact open-loop torque parity when residual is zero).
    """
    dev = raw_out_28.device
    dt = raw_out_28.dtype
    t = layout.torch_tensors(device=dev, dtype=dt)
    pids = phase_id.long().clamp(0, NUM_PHASES - 1)

    arm_cap = t["arm_caps"][pids].unsqueeze(-1)
    hand_cap = t["hand_caps"][pids].unsqueeze(-1)
    wig_gain = t["wiggle_gains"][pids].unsqueeze(-1)

    raw_arm = torch.tanh(raw_out_28[:, 0:7]) * arm_cap
    raw_hand = torch.tanh(raw_out_28[:, 7:25]) * hand_cap
    bounded = torch.cat([raw_arm, raw_hand], dim=-1)

    alpha = float(ema_alpha)
    smooth_nudge = alpha * bounded + (1.0 - alpha) * prev_nudge_25
    cap_25 = torch.cat([arm_cap.expand(-1, 7), hand_cap.expand(-1, 18)], dim=-1)
    smooth_nudge = torch.clamp(smooth_nudge, -cap_25, cap_25)

    # 3 learned Wiggle Dials in [0, 1] gated by active phase gain:
    # [0]=thumb feeler sweep, [1]=opposing finger sweep (90 deg quadrature), [2]=wrist scan
    dials = torch.sigmoid(raw_out_28[:, 25:28]) * wig_gain
    wt = wiggle_phase_rad.to(dtype=dt).unsqueeze(-1)
    s_th = torch.sin(wt)
    s_fg = torch.cos(wt)  # 90 deg quadrature between thumb & fingers
    s_wr = torch.sin(0.5 * wt + 0.785398)

    wiggle_25 = torch.zeros_like(base_target_25)
    # Wrist micro-scan (actuator5/6/7 indices 4,5,6; ~0.008 rad)
    wiggle_25[:, 4] = 0.006 * dials[:, 2] * s_wr[:, 0]
    wiggle_25[:, 5] = 0.008 * dials[:, 2] * s_wr[:, 0]
    # Thumb feeler sweep (THJ4=8, THJ2=10, THJ1=11; ~0.022 rad)
    wiggle_25[:, 8] = 0.014 * dials[:, 0] * s_th[:, 0]
    wiggle_25[:, 10] = 0.018 * dials[:, 0] * s_th[:, 0]
    wiggle_25[:, 11] = 0.022 * dials[:, 0] * s_th[:, 0]
    # Opposing fingers sweep (splay/proximal/distal)
    for j4_idx in (12, 15, 18, 22):
        wiggle_25[:, j4_idx] = 0.012 * dials[:, 1] * s_fg[:, 0]
    for curl_idx in (13, 14, 16, 17, 19, 20, 23, 24):
        wiggle_25[:, curl_idx] = 0.020 * dials[:, 1] * s_fg[:, 0]

    residual_25 = smooth_nudge + wiggle_25
    arm_res = (
        torch.clamp(residual_25[:, 0:7] - prev_nudge_25[:, 0:7], -max_arm_slew, max_arm_slew)
        + prev_nudge_25[:, 0:7]
    )
    hand_res = (
        torch.clamp(residual_25[:, 7:25] - prev_nudge_25[:, 7:25], -max_hand_slew, max_hand_slew)
        + prev_nudge_25[:, 7:25]
    )
    safe_residual = torch.cat([arm_res, hand_res], dim=-1)
    safe_cmd = torch.clamp(
        base_target_25 + safe_residual,
        t["act_lower_25"].unsqueeze(0),
        t["act_upper_25"].unsqueeze(0),
    )
    return safe_cmd, smooth_nudge, dials, wiggle_25
