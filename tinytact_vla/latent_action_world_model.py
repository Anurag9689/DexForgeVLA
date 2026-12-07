"""
Unsupervised Finite-Scalar-Quantized Latent Action Model (FSQ-LAM, Approach B)
and V-JEPA Latent World Model with Motion-Weighted Patch Loss & Self-Awareness Dynamics.

Trains jointly on:
  - 80% action-free online human videos + Open X-Embodiment videos (visual dynamics only)
  - 20% MuJoCo 25-DoF self-exploration & procedural episodes (visual + tactile + self-collision dynamics)
so human hand motions and Franka+Shadow motions share a single aligned latent action vocabulary.
"""

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from tinytact_vla.encoders import infer_patch_grid_hw


class FiniteScalarQuantizer(nn.Module):
    """
    Finite Scalar Quantization (Mentzer et al., 2023).
    Zero codebook collapse, straight-through gradient estimator, exact per-level indices.
    Default levels=(8, 5, 5, 5) -> 1,000 implicit latent action codes.
    """

    def __init__(self, levels: Sequence[int] = (8, 5, 5, 5)):
        super().__init__()
        self.levels = tuple(int(x) for x in levels)
        self.code_dim = len(self.levels)
        self.codebook_size = 1
        for lv in self.levels:
            self.codebook_size *= lv

        basis = []
        acc = 1
        for lv in self.levels:
            basis.append(acc)
            acc *= lv

        self.register_buffer("_levels_f", torch.tensor(self.levels, dtype=torch.float32))
        self.register_buffer("_basis", torch.tensor(basis, dtype=torch.long))

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z: (..., code_dim) unbounded continuous tensor.
        Returns:
            z_q: (..., code_dim) quantized latent in [-1, 1] with straight-through grad
            level_indices: (..., code_dim) integer class per level in [0, L_d - 1]
            code_ids: (...) integer index in [0, codebook_size - 1]
        """
        lv_max = (self._levels_f - 1.0).to(z.device)
        u = 0.5 * (torch.tanh(z) + 1.0) * lv_max
        u_round = torch.round(u)
        u_ste = u + (u_round - u).detach()
        z_q = (u_ste / (lv_max * 0.5)) - 1.0
        level_indices = u_round.long()
        # Clamp per channel safely
        for d, lv in enumerate(self.levels):
            level_indices[..., d] = level_indices[..., d].clamp(0, lv - 1)
        code_ids = (level_indices * self._basis.to(z.device)).sum(dim=-1)
        return z_q, level_indices, code_ids

    def indices_to_codes(self, level_indices: torch.Tensor) -> torch.Tensor:
        lv_max = (self._levels_f - 1.0).to(level_indices.device)
        return (level_indices.float() / (lv_max * 0.5)) - 1.0


class MotionWeightedFSQ_LAM(nn.Module):
    """
    Combines:
      1. Inverse Dynamics Model (IDM): (z_{t-1}, z_t, z_{t+k}) -> FSQ latent action z_act
      2. V-JEPA Forward World Model (FDM): (z_t, z_act) -> predicted future Perceiver tokens z_hat_{t+k}
      3. Self-Awareness Dynamics Head (MuJoCo batches): (z_t, z_act, q_t) -> (q_{t+k}, tac_{t+k}, self_col_{t+k})
    """

    def __init__(
        self,
        d_model: int = 384,
        num_tokens: int = 24,
        fsq_levels: Sequence[int] = (8, 5, 5, 5),
        num_layers: int = 4,
        n_head: int = 6,
        action_dim: int = 25,
        num_tactile_zones: int = 28,
        tactile_feat_dim: int = 7,
        motion_loss_alpha: float = 3.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_tokens = int(num_tokens)
        self.action_dim = int(action_dim)
        self.motion_loss_alpha = float(motion_loss_alpha)
        self.num_tactile_zones = int(num_tactile_zones)
        self.tactile_feat_dim = int(tactile_feat_dim)

        self.fsq = FiniteScalarQuantizer(fsq_levels)
        code_dim = self.fsq.code_dim

        # Ego-motion conditioning for active pan/tilt/roll head camera (null token for fixed/external video)
        self.ego_motion_proj = nn.Sequential(
            nn.Linear(3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.null_ego_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Temporal motion-delta embeddings (0=backward delta, 1=forward delta) + 8x8 spatial pos emb
        self.time_role_emb = nn.Embedding(2, d_model)
        self.motion_pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.idm_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        # Zero dropout in IDM so train() == eval() identically and dropout cannot fake variance
        self.idm_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_head,
                dim_feedforward=d_model * 3,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=max(2, num_layers // 2),
        )
        self.idm_to_fsq = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.LayerNorm(d_model // 2),
            nn.Linear(d_model // 2, code_dim),
        )
        nn.init.orthogonal_(self.idm_to_fsq[-1].weight, gain=2.0)
        nn.init.zeros_(self.idm_to_fsq[-1].bias)

        # Forward World Model (V-JEPA feature-space predictor)
        self.z_act_proj = nn.Sequential(
            nn.Linear(code_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fdm_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_head,
                dim_feedforward=d_model * 3,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=num_layers,
        )
        self.fdm_out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        # Collapse-proof Frozen-DINOv2 8x8 spatial feature delta decoder
        self.dino_grid_queries = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.dino_delta_xattn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.dino_delta_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )

        # Self-Awareness Dynamics Head (for MuJoCo batches & latent rollout safety planning)
        self.proprio_in = nn.Sequential(
            nn.Linear(action_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.sa_next_q = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, action_dim),
        )
        self.sa_next_tac = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_tactile_zones * tactile_feat_dim),
        )
        self.sa_next_self_col = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )

    def _encode_ego_token(
        self,
        batch_size: int,
        device: torch.device,
        head_delta_3d: Optional[torch.Tensor] = None,
        has_head_delta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if head_delta_3d is None:
            return self.null_ego_token.expand(batch_size, 1, -1)
        tok = self.ego_motion_proj(head_delta_3d.float()).unsqueeze(1)
        if has_head_delta is not None:
            mask = has_head_delta.bool().view(batch_size, 1, 1)
            tok = torch.where(mask, tok, self.null_ego_token.expand(batch_size, 1, -1))
        return tok

    def _adapt_q(self, q: torch.Tensor) -> torch.Tensor:
        if q.shape[-1] == self.action_dim:
            return q
        if q.shape[-1] > self.action_dim:
            return q[..., : self.action_dim]
        pad = torch.zeros((*q.shape[:-1], self.action_dim - q.shape[-1]), device=q.device, dtype=q.dtype)
        return torch.cat([q, pad], dim=-1)

    def encode_latent_action(
        self,
        z_curr: torch.Tensor,
        z_next: torch.Tensor,
        z_prev: Optional[torch.Tensor] = None,
        p_curr_dino: Optional[torch.Tensor] = None,
        p_next_dino: Optional[torch.Tensor] = None,
        p_prev_dino: Optional[torch.Tensor] = None,
        head_delta_3d: Optional[torch.Tensor] = None,
        has_head_delta: Optional[torch.Tensor] = None,
        return_raw: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Infers quantized latent action z_act strictly from pure temporal motion deltas
        (never static scene appearance!), preferring frozen DINOv2 8x8 motion deltas
        when provided and conditioning on optional head gimbal ego-motion.
        """
        b = z_curr.shape[0]
        dev = z_curr.device
        role_bwd = self.time_role_emb(torch.zeros(1, dtype=torch.long, device=dev)).view(1, 1, -1)
        role_fwd = self.time_role_emb(torch.ones(1, dtype=torch.long, device=dev)).view(1, 1, -1)

        if p_curr_dino is not None and p_next_dino is not None:
            pc = self._pool_dino_8x8(p_curr_dino.detach())
            pn = self._pool_dino_8x8(p_next_dino.detach())
            delta_fwd = pn - pc
            delta_bwd = (pc - self._pool_dino_8x8(p_prev_dino.detach())) if p_prev_dino is not None else None
        else:
            delta_fwd = z_next - z_curr
            delta_bwd = (z_curr - z_prev) if z_prev is not None else None

        n_tok = delta_fwd.shape[1]
        pos = self.motion_pos_emb[:, :n_tok, :]
        ego_tok = self._encode_ego_token(b, dev, head_delta_3d=head_delta_3d, has_head_delta=has_head_delta)
        parts = [self.idm_query.expand(b, -1, -1), ego_tok]
        if delta_bwd is not None:
            parts.append(delta_bwd + pos + role_bwd)
        parts.append(delta_fwd + pos + role_fwd)

        seq = torch.cat(parts, dim=1)
        h = self.idm_transformer(seq)
        z_raw = self.idm_to_fsq(h[:, 0, :])
        z_q, level_indices, code_ids = self.fsq(z_raw)
        if return_raw:
            return z_q, level_indices, code_ids, z_raw
        return z_q, level_indices, code_ids

    @staticmethod
    def _pool_dino_8x8(patches: torch.Tensor, grid_hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """Pools `(B, N, D)` DINOv2 grid (256=16x16 or 448=16x28) -> `(B, 64, D)` 8x8 spatial tokens."""
        b, n, d = patches.shape
        h_p, w_p = infer_patch_grid_hw(int(n), grid_hw)
        if h_p * w_p == n and h_p >= 4 and w_p >= 4:
            grid = patches.transpose(1, 2).reshape(b, d, h_p, w_p)
            pooled = F.adaptive_avg_pool2d(grid, (8, 8))
            return pooled.flatten(2).transpose(1, 2)
        return patches[:, :64, :]

    def predict_dino_delta_8x8(self, z_pred: torch.Tensor) -> torch.Tensor:
        """Decodes predicted Perceiver future state into frozen DINOv2 8x8 spatial delta."""
        b = z_pred.shape[0]
        q = self.dino_grid_queries.expand(b, -1, -1)
        h = q + self.dino_delta_xattn(q, z_pred, z_pred, need_weights=False)[0]
        return self.dino_delta_proj(h)

    def predict_future_latents(
        self,
        z_curr: torch.Tensor,
        z_act_q: torch.Tensor,
        head_delta_3d: Optional[torch.Tensor] = None,
        has_head_delta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predicts future Perceiver tokens z_hat_{t+k} given z_curr, z_act_q, and optional head ego-motion."""
        act_tok = self.z_act_proj(z_act_q).unsqueeze(1)  # (B, 1, D)
        ego_tok = self._encode_ego_token(
            z_curr.shape[0], z_curr.device, head_delta_3d=head_delta_3d, has_head_delta=has_head_delta
        )
        seq = torch.cat([act_tok, ego_tok, z_curr], dim=1)
        h = self.fdm_transformer(seq)
        # Residual delta prediction in Perceiver latent space
        return z_curr + self.fdm_out_head(h[:, 2:, :])

    def predict_self_awareness(
        self,
        z_curr: torch.Tensor,
        z_act_q: torch.Tensor,
        q_curr_25d: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Predicts future proprioception, 28x7 tactile contact state, and 3D self-collision logits."""
        q_in = self._adapt_q(q_curr_25d)
        vis_pool = z_curr.mean(dim=1)
        act_emb = self.z_act_proj(z_act_q)
        prop_emb = self.proprio_in(q_in)
        fused = torch.cat([vis_pool + act_emb, prop_emb], dim=-1)
        pred_q = q_in + self.sa_next_q(fused)
        return {
            "next_qpos_25d": pred_q,
            "next_qpos": pred_q,
            "next_tactile_zones": self.sa_next_tac(fused).view(-1, self.num_tactile_zones, self.tactile_feat_dim),
            "next_self_col_logits": self.sa_next_self_col(fused),
        }

    @torch.no_grad()
    def score_candidate_latents(
        self,
        z_curr: torch.Tensor,
        z_goal: torch.Tensor,
        candidate_z_q: torch.Tensor,
        q_curr_25d: Optional[torch.Tensor] = None,
        safety_penalty: float = 5.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Lightweight latent world-model planning: scores K candidate latent actions
        by goal proximity in V-JEPA space minus predicted dangerous self-collision probability.
        Args:
            z_curr: (1, N, D), z_goal: (1, N, D), candidate_z_q: (K, code_dim)
        Returns:
            (scores [K], best_idx scalar tensor)
        """
        k = candidate_z_q.shape[0]
        zc = z_curr.expand(k, -1, -1)
        zg = z_goal.expand(k, -1, -1)
        z_pred = self.predict_future_latents(zc, candidate_z_q)
        goal_dist = F.mse_loss(z_pred, zg, reduction="none").mean(dim=(1, 2))
        scores = -goal_dist
        if q_curr_25d is not None:
            qc = q_curr_25d.expand(k, -1)
            sa = self.predict_self_awareness(zc, candidate_z_q, qc)
            # Penalize hand_to_arm (0) and arm_to_arm (1) probabilities
            danger_prob = torch.sigmoid(sa["next_self_col_logits"][:, :2]).max(dim=-1).values
            scores = scores - safety_penalty * danger_prob
        return scores, torch.argmax(scores)

    @staticmethod
    def _fsq_spread_loss(z_sub: torch.Tensor) -> torch.Tensor:
        """Enforces zero-mean, std >= 1.25, and decorrelated axes within a homogeneous subset."""
        if z_sub.shape[0] < 2:
            return torch.zeros((), device=z_sub.device)
        z_mean_pen = z_sub.mean(dim=0).pow(2).mean()
        z_std = torch.sqrt(z_sub.var(dim=0, unbiased=False) + 1e-4)
        z_std_pen = F.relu(1.25 - z_std).mean() + 0.1 * F.relu(z_std - 2.5).mean()
        z_tanh = torch.tanh(z_sub)
        z_centered = z_tanh - z_tanh.mean(dim=0, keepdim=True)
        cov = (z_centered.T @ z_centered) / max(1, z_sub.shape[0] - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        return z_mean_pen + z_std_pen + off_diag.pow(2).mean()

    def compute_loss(
        self,
        z_curr: torch.Tensor,
        z_next_online: torch.Tensor,
        z_next_target: torch.Tensor,
        z_prev: Optional[torch.Tensor] = None,
        p_curr_dino: Optional[torch.Tensor] = None,
        p_next_dino: Optional[torch.Tensor] = None,
        p_prev_dino: Optional[torch.Tensor] = None,
        q_curr_25d: Optional[torch.Tensor] = None,
        q_next_25d: Optional[torch.Tensor] = None,
        tactile_next: Optional[torch.Tensor] = None,
        self_col_next: Optional[torch.Tensor] = None,
        mujoco_mask: Optional[torch.Tensor] = None,
        head_delta_3d: Optional[torch.Tensor] = None,
        has_head_delta: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Computes collapse-proof motion-weighted world-model loss + optional MuJoCo self-awareness loss."""
        z_q, level_indices, code_ids, z_raw = self.encode_latent_action(
            z_curr,
            z_next_online,
            z_prev=z_prev,
            p_curr_dino=p_curr_dino,
            p_next_dino=p_next_dino,
            p_prev_dino=p_prev_dino,
            head_delta_3d=head_delta_3d,
            has_head_delta=has_head_delta,
            return_raw=True,
        )
        z_pred = self.predict_future_latents(
            z_curr, z_q, head_delta_3d=head_delta_3d, has_head_delta=has_head_delta
        )

        target = z_next_target.detach()
        # 1. Motion-weighted EMA Perceiver V-JEPA loss
        delta_mag = (target - z_curr.detach()).norm(dim=-1)  # (B, N)
        rel_motion = delta_mag / (delta_mag.mean(dim=-1, keepdim=True) + 1e-4)
        token_weights = (1.0 + self.motion_loss_alpha * rel_motion).detach()
        per_token_mse = (z_pred - target).pow(2).mean(dim=-1)
        world_loss = (per_token_mse * token_weights).mean()

        # 2. Collapse-proof Frozen-DINOv2 8x8 spatial feature delta loss (cannot be cheated!)
        if p_curr_dino is not None and p_next_dino is not None:
            p_curr_8 = self._pool_dino_8x8(p_curr_dino.detach())
            p_next_8 = self._pool_dino_8x8(p_next_dino.detach())
            gt_delta = p_next_8 - p_curr_8
            pred_delta = self.predict_dino_delta_8x8(z_pred)
            d_mag = gt_delta.norm(dim=-1)
            d_rel = d_mag / (d_mag.mean(dim=-1, keepdim=True) + 1e-4)
            d_w = (1.0 + self.motion_loss_alpha * d_rel).detach()
            dino_world_loss = ((pred_delta - gt_delta).pow(2).mean(dim=-1) * d_w).mean()
            world_loss = 0.25 * world_loss + dino_world_loss

        # 3. VICReg variance floor + WITHIN-DOMAIN stateless FSQ spread (prevents domain-binary cheating!)
        if z_curr.shape[0] > 1:
            std_z = torch.sqrt(z_curr.var(dim=0, unbiased=False) + 1e-4)
            var_loss = F.relu(0.75 - std_z).mean()

            if mujoco_mask is not None:
                m = mujoco_mask.bool()
                spread_loss = self._fsq_spread_loss(z_raw[m]) + self._fsq_spread_loss(z_raw[~m])
            else:
                spread_loss = self._fsq_spread_loss(z_raw)
            world_loss = world_loss + 0.5 * var_loss + 1.0 * spread_loss

        total_loss = world_loss
        sa_loss = torch.zeros((), device=z_curr.device)

        if q_curr_25d is not None and q_next_25d is not None:
            if mujoco_mask is not None:
                valid = mujoco_mask.bool()
            else:
                valid = torch.ones(z_curr.shape[0], dtype=torch.bool, device=z_curr.device)

            if valid.any():
                q_next_t = self._adapt_q(q_next_25d[valid])
                sa_pred = self.predict_self_awareness(z_curr[valid], z_q[valid], q_curr_25d[valid])
                loss_q = F.smooth_l1_loss(sa_pred["next_qpos_25d"], q_next_t)
                sa_loss = loss_q
                if tactile_next is not None:
                    # Log1p compress force channels [3,4,5] for balanced gradients
                    tac_t = tactile_next[valid].clone()
                    tac_t[..., 3:6] = torch.sign(tac_t[..., 3:6]) * torch.log1p(tac_t[..., 3:6].abs())
                    sa_loss = sa_loss + 0.3 * F.smooth_l1_loss(sa_pred["next_tactile_zones"], tac_t)
                if self_col_next is not None:
                    sa_loss = sa_loss + 0.5 * F.binary_cross_entropy_with_logits(
                        sa_pred["next_self_col_logits"], self_col_next[valid]
                    )
                total_loss = total_loss + sa_loss

        unique_codes = torch.unique(code_ids).numel()
        return {
            "loss": total_loss,
            "world_loss": world_loss.detach(),
            "sa_loss": sa_loss.detach(),
            "z_q": z_q,
            "level_indices": level_indices,
            "code_ids": code_ids,
            "unique_codes": torch.tensor(unique_codes, device=z_curr.device),
        }
