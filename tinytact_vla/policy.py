"""
TinyTactVLA Student Policy (~29.5M Trainable Params):
  - Deployment Inputs: RGB Stream(s) + Language (+ Optional 25D Proprioception with 30% Dropout)
  - ZERO Tactile Input Required at Inference!
  - Outputs:
      1. Factored FSQ Latent Action Prior (pretrained on Online Videos + OXE + MuJoCo)
      2. 25-DoF Relative-Delta Rectified Flow-Matching Action Chunks (7 Arm + 18 Shadow Hand, 6 Euler steps)
      3. Training-Only AuxTactileDistillationHead (distills 28-zone contact/shear/slip +
         gravity-free external wrench + 7D arm torque + self-collision into visual features!)
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from teleop import (
    FRANKA_ACT_LOWER,
    FRANKA_ACT_UPPER,
    HEAD_CAM_ACT_LOWER,
    HEAD_CAM_ACT_UPPER,
    SHADOW_ACT_LOWER,
    SHADOW_ACT_UPPER,
)
from tinytact_vla import TinyTactVLAConfig
from tinytact_vla.encoders import (
    FrozenDINOv2Small,
    HeadPoseEncoder,
    PerceiverResampler,
    PluggableLanguageEncoder,
    SpatialSoftmaxKeypoints,
    crop_center_fovea_tensor,
)


class _SinusoidalTimestepEmbedder(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = int(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        # Scale continuous flow time tau in [0, 1] by 1000.0 so sinusoidal channels resolve every timestep!
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return self.mlp(emb)


class _FlowDiTBlock(nn.Module):
    """Lightweight AdaLN-Zero Diffusion/Flow Transformer block with conditioning cross-attention."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, cond_seq: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        shift_sa, scale_sa, gate_sa, shift_ff, scale_ff, gate_ff = self.adaLN(t_emb).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_sa) + shift_sa
        x = x + gate_sa * self.self_attn(h, h, h, need_weights=False)[0]
        h2 = self.norm2(x)
        x = x + self.cross_attn(h2, cond_seq, cond_seq, need_weights=False)[0]
        h3 = self.norm3(x) * (1.0 + scale_ff) + shift_ff
        x = x + gate_ff * self.ffn(h3)
        return x


class FlowMatchingActionHead(nn.Module):
    """
    Conditional Rectified Flow-Matching head generating smooth N-DoF action chunks
    (default 28-DoF: 7 Arm + 18 Shadow Hand + 3 Head Gimbal; supports 25-DoF legacy).
    """

    def __init__(
        self,
        action_dim: int = 28,
        action_horizon: int = 16,
        d_model: int = 384,
        num_layers: int = 4,
        n_head: int = 6,
        dropout: float = 0.1,
        head_action_loss_weight: float = 0.60,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.d_model = int(d_model)
        self.head_action_loss_weight = float(head_action_loss_weight)

        self.in_proj = nn.Linear(action_dim, d_model)
        self.horizon_pos = nn.Parameter(torch.randn(1, action_horizon, d_model) * 0.02)
        self.time_embed = _SinusoidalTimestepEmbedder(d_model)
        self.blocks = nn.ModuleList([_FlowDiTBlock(d_model, n_head, dropout) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, action_dim)

        # Weighted losses: arm (1.5), primary hand flexion (1.25), head gimbal (head_action_loss_weight)
        w = torch.ones(action_dim, dtype=torch.float32)
        w[:7] = 1.5
        for idx in (7, 8, 13, 14, 16, 17):  # THJ5, THJ4, FFJ3, FFJ0, MFJ3, MFJ0
            if idx < action_dim:
                w[idx] = 1.25
        if action_dim >= 28:
            w[25:28] = float(self.head_action_loss_weight)
        self.register_buffer("joint_loss_weights", w)

    def predict_clean_actions(self, x_tau: torch.Tensor, tau: torch.Tensor, cond_seq: torch.Tensor) -> torch.Tensor:
        """x1-parameterized Rectified Flow predictor: maps noisy x_tau + tau -> clean N-DoF chunk x1_hat."""
        h = self.in_proj(x_tau) + self.horizon_pos[:, : x_tau.shape[1], :]
        t_emb = self.time_embed(tau)
        for blk in self.blocks:
            h = blk(h, cond_seq, t_emb)
        return self.out_proj(self.out_norm(h))

    def predict_velocity(self, x_tau: torch.Tensor, tau: torch.Tensor, cond_seq: torch.Tensor) -> torch.Tensor:
        """Exact Rectified Flow velocity implied by x1_hat: v = (x1_hat - x_tau) / (1 - tau)."""
        x1_hat = self.predict_clean_actions(x_tau, tau, cond_seq)
        denom = (1.0 - tau.float()).clamp(min=0.05).view(-1, 1, 1)
        return (x1_hat - x_tau) / denom

    def compute_loss(
        self,
        target_actions: torch.Tensor,
        cond_seq: torch.Tensor,
        smooth_weight: float = 0.25,
        return_parts: bool = False,
    ):
        """x1-parameterized Rectified Flow MSE + direct clean-trajectory jerk smoothness penalty."""
        b = target_actions.shape[0]
        dev = target_actions.device
        x0 = torch.randn_like(target_actions)
        u_base = (torch.arange(b, device=dev, dtype=torch.float32) + torch.rand(b, device=dev)) / max(b, 1)
        tau = u_base[torch.randperm(b, device=dev)]
        tau_view = tau.view(b, 1, 1)
        x_tau = (1.0 - tau_view) * x0 + tau_view * target_actions

        x1_hat = self.predict_clean_actions(x_tau, tau, cond_seq)
        w = self.joint_loss_weights.to(dev).view(1, 1, -1)
        mse_loss = ((x1_hat - target_actions).pow(2) * w).mean()
        l1_loss = (F.smooth_l1_loss(x1_hat, target_actions, beta=0.05, reduction="none") * w).mean()
        flow_loss = mse_loss + 0.5 * l1_loss

        if x1_hat.shape[1] >= 3:
            accel = x1_hat[:, 2:, :] - 2.0 * x1_hat[:, 1:-1, :] + x1_hat[:, :-2, :]
            gt_accel = target_actions[:, 2:, :] - 2.0 * target_actions[:, 1:-1, :] + target_actions[:, :-2, :]
            smooth_loss = (accel - gt_accel).pow(2).mean() + 0.5 * accel.pow(2).mean()
        else:
            smooth_loss = torch.zeros((), device=dev)

        head_loss = (
            F.smooth_l1_loss(x1_hat[:, :, 25:28], target_actions[:, :, 25:28], beta=0.05).detach()
            if target_actions.shape[-1] >= 28
            else torch.zeros((), device=dev)
        )
        total = flow_loss + smooth_weight * smooth_loss
        if return_parts:
            return total, flow_loss.detach(), head_loss
        return total, flow_loss.detach()

    @torch.no_grad()
    def sample(self, cond_seq: torch.Tensor, num_steps: int = 6) -> torch.Tensor:
        """
        Samples a smooth (B, H, 25) action chunk via exact x1-parameterized Rectified Flow ODE:
          x_{t+dt} = (1 - dt/(1-t)) * x_t + (dt/(1-t)) * x1_hat(x_t, t)
        At the final step (t = 1 - dt), dt/(1-t) = 1.0 -> pure denoised trajectory with zero x0 jitter.
        """
        b = cond_seq.shape[0]
        dev = cond_seq.device
        x = torch.randn((b, self.action_horizon, self.action_dim), device=dev, dtype=cond_seq.dtype)
        n = max(int(num_steps), 1)
        dt = 1.0 / n
        for i in range(n):
            t_cur = i * dt
            tau = torch.full((b,), t_cur, device=dev, dtype=torch.float32)
            x1_hat = self.predict_clean_actions(x, tau, cond_seq)
            step_frac = min(1.0, dt / max(1.0 - t_cur, 1e-5))
            x = (1.0 - step_frac) * x + step_frac * x1_hat
        return x


FlowMatchingActionHead25D = FlowMatchingActionHead


class AuxGazeHead(nn.Module):
    """
    Training-only auxiliary gaze supervision head predicting `(hand_uv, obj_uv, visibility)`
    normalized image coordinates on the HD head camera frame.
    """

    def __init__(self, d_model: int = 384):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
        )
        self.hand_uv = nn.Linear(d_model // 2, 2)
        self.obj_uv = nn.Linear(d_model // 2, 2)
        self.vis_logits = nn.Linear(d_model // 2, 2)

    def forward(self, cls_h: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.shared(cls_h)
        return {
            "hand_uv": torch.sigmoid(self.hand_uv(h)),
            "obj_uv": torch.sigmoid(self.obj_uv(h)),
            "vis_logits": self.vis_logits(h),
        }

    def compute_loss(
        self,
        cls_h: torch.Tensor,
        hand_uv_norm: Optional[torch.Tensor] = None,
        obj_uv_norm: Optional[torch.Tensor] = None,
        gaze_visibility: Optional[torch.Tensor] = None,
        has_gaze_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev = cls_h.device
        if hand_uv_norm is None and obj_uv_norm is None and gaze_visibility is None:
            return torch.zeros((), device=dev)
        if has_gaze_labels is not None:
            valid = has_gaze_labels.bool().view(-1)
            if not valid.any():
                return torch.zeros((), device=dev)
        else:
            valid = torch.ones(cls_h.shape[0], dtype=torch.bool, device=dev)

        preds = self.forward(cls_h[valid])
        loss = torch.zeros((), device=dev)
        if hand_uv_norm is not None:
            gt_h = hand_uv_norm[valid].float().clamp(0.0, 1.0)
            if gaze_visibility is not None:
                hv = gaze_visibility[valid, 0:1].float()
                if hv.sum() > 0:
                    loss = loss + (F.smooth_l1_loss(preds["hand_uv"], gt_h, beta=0.05, reduction="none") * hv).sum() / hv.sum().clamp(min=1.0)
            else:
                loss = loss + F.smooth_l1_loss(preds["hand_uv"], gt_h, beta=0.05)
        if obj_uv_norm is not None:
            gt_o = obj_uv_norm[valid].float().clamp(0.0, 1.0)
            if gaze_visibility is not None:
                ov = gaze_visibility[valid, 1:2].float()
                if ov.sum() > 0:
                    loss = loss + (F.smooth_l1_loss(preds["obj_uv"], gt_o, beta=0.05, reduction="none") * ov).sum() / ov.sum().clamp(min=1.0)
            else:
                loss = loss + F.smooth_l1_loss(preds["obj_uv"], gt_o, beta=0.05)
        if gaze_visibility is not None:
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(preds["vis_logits"], gaze_visibility[valid].float())
        return loss


class AuxTactileDistillationHead(nn.Module):
    """
    Training-only privileged supervision head.
    Predicts full 28-zone contact/shear/slip, gravity-free external hand wrench (6D),
    arm joint torques (7D), and 3D self-collision flags from RGB + Language (+ optional Proprio).
    """

    def __init__(
        self,
        d_model: int = 384,
        num_zones: int = 28,
        zone_feat_dim: int = 7,
        wrench_dim: int = 6,
        arm_torque_dim: int = 7,
        self_col_dim: int = 3,
    ):
        super().__init__()
        self.num_zones = int(num_zones)
        self.zone_feat_dim = int(zone_feat_dim)

        self.shared = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.zone_head = nn.Linear(d_model, num_zones * zone_feat_dim)
        self.wrench_head = nn.Linear(d_model, wrench_dim)
        self.torque_head = nn.Linear(d_model, arm_torque_dim)
        self.self_col_head = nn.Linear(d_model, self_col_dim)

    def forward(self, pooled_h: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.shared(pooled_h)
        return {
            "tactile_zones": self.zone_head(h).view(-1, self.num_zones, self.zone_feat_dim),
            "hand_ext_wrench": self.wrench_head(h),
            "arm_torques": self.torque_head(h),
            "self_collision_logits": self.self_col_head(h),
        }

    def compute_loss(
        self,
        pooled_h: torch.Tensor,
        tactile_zones: Optional[torch.Tensor] = None,
        hand_ext_wrench: Optional[torch.Tensor] = None,
        arm_torques: Optional[torch.Tensor] = None,
        self_collision: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        preds = self.forward(pooled_h)
        dev = pooled_h.device
        tac_loss = torch.zeros((), device=dev)
        sc_loss = torch.zeros((), device=dev)

        if tactile_zones is not None:
            tz = tactile_zones.clone()
            tz[..., 3:6] = torch.sign(tz[..., 3:6]) * torch.log1p(tz[..., 3:6].abs())
            tac_loss = tac_loss + F.smooth_l1_loss(preds["tactile_zones"], tz)
        if hand_ext_wrench is not None:
            ew = torch.sign(hand_ext_wrench) * torch.log1p(hand_ext_wrench.abs())
            tac_loss = tac_loss + 0.5 * F.smooth_l1_loss(preds["hand_ext_wrench"], ew)
        if arm_torques is not None:
            at = torch.sign(arm_torques) * torch.log1p(arm_torques.abs())
            tac_loss = tac_loss + 0.25 * F.smooth_l1_loss(preds["arm_torques"], at)
        if self_collision is not None:
            # Upweight positive self-collision events since they are rare under safety shield
            pos_w = torch.tensor([6.0, 6.0, 1.5], device=dev)
            sc_loss = F.binary_cross_entropy_with_logits(
                preds["self_collision_logits"], self_collision, pos_weight=pos_w
            )
        return tac_loss, sc_loss


class TinyTactVLA(nn.Module):
    """
    Compact (~31M trainable) Dual-Scale Active-Gaze RGB + Language -> 28-DoF Student Policy.

    Supports:
      - HD 16:9 global head camera (`224x392`) + center 50% fovea (`224x224`) + wrist (`224x224`)
      - Fourier 3-DOF head gimbal pose encoder (`pan_z, tilt_y, roll_x`) + AuxGazeHead
      - Full 28-DoF (`7 arm + 18 hand + 3 head`) AND legacy 25-DoF (`action_dim=25`) checkpoints
      - Zero tactile inputs required at deployment!
    """

    def __init__(self, cfg: Optional[TinyTactVLAConfig] = None):
        super().__init__()
        self.cfg = cfg or TinyTactVLAConfig()
        d = self.cfg.d_model

        # 1. Shared frozen visual backbone (dynamic grid size) + trainable Perceiver Resampler
        self.vision_backbone = FrozenDINOv2Small(
            model_name=self.cfg.vision_model_name,
            pretrained=self.cfg.vision_pretrained,
            img_size=self.cfg.img_size,
        )
        self.perceiver = PerceiverResampler(
            in_dim=self.vision_backbone.out_dim,
            d_model=d,
            num_latents=self.cfg.num_perceiver_tokens,
            num_layers=self.cfg.perceiver_layers,
            n_head=self.cfg.perceiver_heads,
            dropout=self.cfg.dropout,
        )
        self.lang_encoder = PluggableLanguageEncoder(
            d_model=d,
            num_tokens=self.cfg.num_lang_tokens,
            backend=self.cfg.language_backend,
        )
        # Spatial-softmax keypoint heads preserve explicit "where" information per camera stream
        self.head_keypoints = SpatialSoftmaxKeypoints(self.vision_backbone.out_dim, d, self.cfg.num_keypoints)
        self.fovea_keypoints = (
            SpatialSoftmaxKeypoints(self.vision_backbone.out_dim, d, self.cfg.num_keypoints)
            if self.cfg.use_head_fovea
            else None
        )
        self.wrist_keypoints = SpatialSoftmaxKeypoints(self.vision_backbone.out_dim, d, self.cfg.num_keypoints)
        self.head_pose_encoder = HeadPoseEncoder(d) if self.cfg.use_head_pose_encoder else None

        # Modality & missing-modality learned embeddings
        self.head_cam_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.fovea_cam_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.wrist_cam_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.no_wrist_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.no_proprio_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        self.proprio_encoder = nn.Sequential(
            nn.Linear(self.cfg.action_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # 2. Core Multimodal Policy Transformer
        self.policy_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d,
                nhead=self.cfg.policy_heads,
                dim_feedforward=d * 4,
                dropout=self.cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=self.cfg.policy_layers,
        )
        self.policy_norm = nn.LayerNorm(d)

        # 3. Factored FSQ Latent Action Prior Head (predicts each FSQ level cleanly)
        self.fsq_levels = tuple(self.cfg.fsq_levels)
        self.latent_prior_heads = nn.ModuleList([nn.Linear(d, lv) for lv in self.fsq_levels])
        self.latent_prior_to_cond = nn.Sequential(
            nn.Linear(len(self.fsq_levels), d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # 4. N-DoF Rectified Flow-Matching Action Head (28-DoF default, 25-DoF legacy)
        self.action_head = FlowMatchingActionHead(
            action_dim=self.cfg.action_dim,
            action_horizon=self.cfg.action_horizon,
            d_model=d,
            num_layers=self.cfg.flow_layers,
            n_head=self.cfg.flow_heads,
            dropout=self.cfg.dropout,
            head_action_loss_weight=self.cfg.head_action_loss_weight,
        )

        # 5. Training-only Auxiliary Privileged Tactile & Gaze Distillation Heads
        self.aux_tactile_head = AuxTactileDistillationHead(
            d_model=d,
            num_zones=self.cfg.num_tactile_zones,
            zone_feat_dim=self.cfg.tactile_zone_feat_dim,
            wrench_dim=self.cfg.wrist_wrench_dim,
            arm_torque_dim=self.cfg.arm_torque_dim,
            self_col_dim=self.cfg.self_col_dim,
        )
        self.aux_gaze_head = AuxGazeHead(d_model=d) if self.cfg.use_aux_gaze else None

        # Exact XML actuator bounds for safe normalized delta-action scaling (28-DoF or 25-DoF)
        lower_parts = [FRANKA_ACT_LOWER, SHADOW_ACT_LOWER]
        upper_parts = [FRANKA_ACT_UPPER, SHADOW_ACT_UPPER]
        if self.cfg.action_dim >= 28:
            lower_parts.append(HEAD_CAM_ACT_LOWER)
            upper_parts.append(HEAD_CAM_ACT_UPPER)
        lower_nd = np.concatenate(lower_parts).astype(np.float32)[: self.cfg.action_dim]
        upper_nd = np.concatenate(upper_parts).astype(np.float32)[: self.cfg.action_dim]
        self.register_buffer("act_lower", torch.from_numpy(lower_nd))
        self.register_buffer("act_upper", torch.from_numpy(upper_nd))
        self.register_buffer("act_center", torch.from_numpy(0.5 * (lower_nd + upper_nd)))
        self.register_buffer("act_half_span", torch.from_numpy(np.maximum(0.5 * (upper_nd - lower_nd), 0.1)))

    def count_parameters(self) -> Dict[str, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return {"trainable": trainable, "frozen": frozen, "total": trainable + frozen}

    def _adapt_vec(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == self.cfg.action_dim:
            return x
        if x.shape[-1] > self.cfg.action_dim:
            return x[..., : self.cfg.action_dim]
        pad = torch.zeros((*x.shape[:-1], self.cfg.action_dim - x.shape[-1]), device=x.device, dtype=x.dtype)
        return torch.cat([x, pad], dim=-1)

    def normalize_qpos(self, qpos: torch.Tensor) -> torch.Tensor:
        q = self._adapt_vec(qpos)
        return (q - self.act_center) / self.act_half_span

    def normalize_action_chunk(
        self, action_chunk: torch.Tensor, qpos_25d: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        a = self._adapt_vec(action_chunk)
        return (a - self.act_center.view(1, 1, -1)) / self.act_half_span.view(1, 1, -1)

    def unnormalize_action_chunk(
        self, norm_chunk: torch.Tensor, qpos_25d: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        raw = self.act_center.view(1, 1, -1) + norm_chunk * self.act_half_span.view(1, 1, -1)
        return torch.clamp(raw, self.act_lower.view(1, 1, -1), self.act_upper.view(1, 1, -1))

    def encode_observations(
        self,
        head_rgb: torch.Tensor,
        lang_input: Union[Sequence[str], torch.Tensor],
        wrist_rgb: Optional[torch.Tensor] = None,
        qpos_25d: Optional[torch.Tensor] = None,
        apply_proprio_dropout: bool = False,
        head_fovea_rgb: Optional[torch.Tensor] = None,
        head_qpos_3d: Optional[torch.Tensor] = None,
        qpos_28d: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """Encodes HD Head (+ Fovea) + Wrist + Language + HeadPose + Proprio into policy tokens."""
        b = head_rgb.shape[0]
        dev = head_rgb.device
        ps = self.vision_backbone.patch_size
        h_in, w_in = int(head_rgb.shape[-2]), int(head_rgb.shape[-1])
        head_target_hw = None if (h_in % ps == 0 and w_in % ps == 0 and max(h_in, w_in) <= 560) else self.cfg.head_global_size

        head_patches, head_grid_hw = self.vision_backbone.forward_with_grid(head_rgb, target_hw=head_target_hw)
        head_tokens = torch.cat(
            [
                self.perceiver(head_patches) + self.head_cam_emb,
                self.head_keypoints(head_patches, grid_hw=head_grid_hw) + self.head_cam_emb,
            ],
            dim=1,
        )

        token_chunks = []
        if self.cfg.use_head_fovea and self.fovea_keypoints is not None:
            fov_in = (
                head_fovea_rgb
                if head_fovea_rgb is not None
                else crop_center_fovea_tensor(head_rgb, self.cfg.fovea_crop_ratio, self.cfg.img_size)
            )
            fov_patches, fov_grid_hw = self.vision_backbone.forward_with_grid(
                fov_in, target_hw=(self.cfg.img_size, self.cfg.img_size)
            )
            fovea_tokens = torch.cat(
                [
                    self.perceiver(fov_patches) + self.fovea_cam_emb,
                    self.fovea_keypoints(fov_patches, grid_hw=fov_grid_hw) + self.fovea_cam_emb,
                ],
                dim=1,
            )
        else:
            fovea_tokens = None

        use_wrist = wrist_rgb is not None
        if use_wrist and apply_proprio_dropout and self.cfg.wrist_dropout_p > 0.0:
            if float(torch.rand(1, device=dev).item()) < self.cfg.wrist_dropout_p:
                use_wrist = False

        if use_wrist:
            wrist_patches, wrist_grid_hw = self.vision_backbone.forward_with_grid(
                wrist_rgb, target_hw=(self.cfg.img_size, self.cfg.img_size)
            )
            wrist_tokens = torch.cat(
                [
                    self.perceiver(wrist_patches) + self.wrist_cam_emb,
                    self.wrist_keypoints(wrist_patches, grid_hw=wrist_grid_hw) + self.wrist_cam_emb,
                ],
                dim=1,
            )
        else:
            wrist_tokens = self.no_wrist_token.expand(b, 1, -1)

        lang_tokens = self.lang_encoder(lang_input, device=dev)

        q_src = qpos_28d if qpos_28d is not None else qpos_25d
        if q_src is not None:
            prop_tok = self.proprio_encoder(self.normalize_qpos(q_src)).unsqueeze(1)
            if apply_proprio_dropout and self.cfg.proprio_dropout_p > 0.0:
                drop_mask = torch.rand(b, 1, 1, device=dev) < self.cfg.proprio_dropout_p
                prop_tok = torch.where(drop_mask, self.no_proprio_token.expand(b, 1, -1), prop_tok)
        else:
            prop_tok = self.no_proprio_token.expand(b, 1, -1)

        cls_tok = self.cls_token.expand(b, -1, -1)
        token_chunks.extend([cls_tok, lang_tokens, prop_tok])

        if self.cfg.use_head_pose_encoder and self.head_pose_encoder is not None:
            hq_in = head_qpos_3d
            if hq_in is None and q_src is not None and q_src.shape[-1] >= 28:
                hq_in = q_src[:, 25:28]
            head_pose_tok = self.head_pose_encoder(
                hq_in,
                batch_size=b,
                device=dev,
                dropout_p=self.cfg.head_pose_dropout_p,
                training=apply_proprio_dropout,
            )
            token_chunks.append(head_pose_tok)

        token_chunks.append(head_tokens)
        if fovea_tokens is not None:
            token_chunks.append(fovea_tokens)
        token_chunks.append(wrist_tokens)

        seq = torch.cat(token_chunks, dim=1)
        h = self.policy_norm(self.policy_transformer(seq))
        cls_h = h[:, 0, :]

        # Predict factored FSQ latent action prior & convert expected code into conditioning token
        level_logits = [head(cls_h) for head in self.latent_prior_heads]
        expected_code_dims = []
        for logits, lv in zip(level_logits, self.fsq_levels):
            probs = F.softmax(logits, dim=-1)
            grid = torch.linspace(-1.0, 1.0, lv, device=dev, dtype=probs.dtype)
            expected_code_dims.append((probs * grid.unsqueeze(0)).sum(dim=-1))
        expected_z_act = torch.stack(expected_code_dims, dim=-1)
        z_act_tok = self.latent_prior_to_cond(expected_z_act).unsqueeze(1)
        cond_seq = torch.cat([h, z_act_tok], dim=1)

        return cond_seq, cls_h, level_logits, expected_z_act

    def compute_loss(
        self,
        head_rgb: torch.Tensor,
        lang_input: Union[Sequence[str], torch.Tensor],
        wrist_rgb: Optional[torch.Tensor] = None,
        qpos_25d: Optional[torch.Tensor] = None,
        action_chunk_25d: Optional[torch.Tensor] = None,
        target_fsq_levels: Optional[torch.Tensor] = None,
        tactile_zones: Optional[torch.Tensor] = None,
        hand_ext_wrench: Optional[torch.Tensor] = None,
        arm_torques: Optional[torch.Tensor] = None,
        self_collision: Optional[torch.Tensor] = None,
        head_fovea_rgb: Optional[torch.Tensor] = None,
        head_qpos_3d: Optional[torch.Tensor] = None,
        qpos_28d: Optional[torch.Tensor] = None,
        action_chunk_28d: Optional[torch.Tensor] = None,
        hand_uv_norm: Optional[torch.Tensor] = None,
        obj_uv_norm: Optional[torch.Tensor] = None,
        gaze_visibility: Optional[torch.Tensor] = None,
        has_gaze_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Joint Stage 3 loss: 28D Rectified Flow + FSQ Prior + Aux Tactile + Aux Gaze."""
        q_src = qpos_28d if qpos_28d is not None else qpos_25d
        act_src = action_chunk_28d if action_chunk_28d is not None else action_chunk_25d

        cond_seq, cls_h, level_logits, _ = self.encode_observations(
            head_rgb=head_rgb,
            lang_input=lang_input,
            wrist_rgb=wrist_rgb,
            qpos_25d=q_src,
            apply_proprio_dropout=True,
            head_fovea_rgb=head_fovea_rgb,
            head_qpos_3d=head_qpos_3d,
        )
        dev = head_rgb.device
        total_loss = torch.zeros((), device=dev)
        flow_loss_log = torch.zeros((), device=dev)
        flow_head_log = torch.zeros((), device=dev)
        prior_loss_log = torch.zeros((), device=dev)
        aux_tac_log = torch.zeros((), device=dev)
        aux_sc_log = torch.zeros((), device=dev)
        aux_gaze_log = torch.zeros((), device=dev)

        if act_src is not None:
            norm_targets = self.normalize_action_chunk(act_src, qpos_25d=q_src)
            flow_total, flow_raw, flow_head = self.action_head.compute_loss(
                norm_targets, cond_seq, smooth_weight=self.cfg.w_smooth, return_parts=True
            )
            total_loss = total_loss + self.cfg.w_flow * flow_total
            flow_loss_log = flow_raw
            flow_head_log = flow_head

        if target_fsq_levels is not None:
            ploss = torch.zeros((), device=dev)
            for d_idx, logits in enumerate(level_logits):
                ploss = ploss + F.cross_entropy(logits, target_fsq_levels[:, d_idx])
            ploss = ploss / len(level_logits)
            total_loss = total_loss + self.cfg.w_latent_prior * ploss
            prior_loss_log = ploss.detach()

        if any(x is not None for x in (tactile_zones, hand_ext_wrench, arm_torques, self_collision)):
            tac_loss, sc_loss = self.aux_tactile_head.compute_loss(
                cls_h,
                tactile_zones=tactile_zones,
                hand_ext_wrench=hand_ext_wrench,
                arm_torques=arm_torques,
                self_collision=self_collision,
            )
            total_loss = total_loss + self.cfg.w_aux_tactile * tac_loss + self.cfg.w_aux_self_col * sc_loss
            aux_tac_log = tac_loss.detach()
            aux_sc_log = sc_loss.detach()

        if self.cfg.use_aux_gaze and self.aux_gaze_head is not None and any(
            x is not None for x in (hand_uv_norm, obj_uv_norm, gaze_visibility)
        ):
            gaze_loss = self.aux_gaze_head.compute_loss(
                cls_h,
                hand_uv_norm=hand_uv_norm,
                obj_uv_norm=obj_uv_norm,
                gaze_visibility=gaze_visibility,
                has_gaze_labels=has_gaze_labels,
            )
            total_loss = total_loss + float(self.cfg.aux_gaze_loss_weight) * gaze_loss
            aux_gaze_log = gaze_loss.detach()

        return {
            "loss": total_loss,
            "flow_loss": flow_loss_log,
            "flow_head_loss": flow_head_log,
            "prior_loss": prior_loss_log,
            "aux_tactile_loss": aux_tac_log,
            "aux_self_col_loss": aux_sc_log,
            "aux_gaze_loss": aux_gaze_log,
        }

    @torch.no_grad()
    def predict_action_28d(
        self,
        head_rgb: torch.Tensor,
        lang_input: Union[Sequence[str], torch.Tensor],
        wrist_rgb: Optional[torch.Tensor] = None,
        qpos_28d: Optional[torch.Tensor] = None,
        head_fovea_rgb: Optional[torch.Tensor] = None,
        head_qpos_3d: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        qpos_25d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Deployment inference returning `(B, action_horizon, cfg.action_dim)` targets
        (`28D` for v2, `25D` for legacy configs). Zero tactile input required!
        """
        self.eval()
        q_src = qpos_28d if qpos_28d is not None else qpos_25d
        cond_seq, _, _, _ = self.encode_observations(
            head_rgb=head_rgb,
            lang_input=lang_input,
            wrist_rgb=wrist_rgb,
            qpos_25d=q_src,
            apply_proprio_dropout=False,
            head_fovea_rgb=head_fovea_rgb,
            head_qpos_3d=head_qpos_3d,
        )
        steps = self.cfg.flow_infer_steps if num_steps is None else int(num_steps)
        norm_chunk = self.action_head.sample(cond_seq, num_steps=steps)
        return self.unnormalize_action_chunk(norm_chunk, qpos_25d=q_src)

    @torch.no_grad()
    def predict_action_25d(
        self,
        head_rgb: torch.Tensor,
        lang_input: Union[Sequence[str], torch.Tensor],
        wrist_rgb: Optional[torch.Tensor] = None,
        qpos_25d: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        head_fovea_rgb: Optional[torch.Tensor] = None,
        head_qpos_3d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Backward-compatible wrapper returning `(B, action_horizon, 25)` arm+hand targets."""
        chunk = self.predict_action_28d(
            head_rgb=head_rgb,
            lang_input=lang_input,
            wrist_rgb=wrist_rgb,
            qpos_28d=qpos_25d,
            head_fovea_rgb=head_fovea_rgb,
            head_qpos_3d=head_qpos_3d,
            num_steps=num_steps,
        )
        return chunk[..., :25]
