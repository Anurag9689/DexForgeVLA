"""
Lightweight Vision, Perceiver Token Compression, and Pluggable Language Encoders.

Designed to fit comfortably inside 4 GB VRAM (local RTX 3050 PoC) while scaling
seamlessly to Colab A100 bf16 pretraining on Online Videos + Open X-Embodiment.
"""

import hashlib
import math
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def crop_center_fovea_numpy(img_hwc: np.ndarray, crop_ratio: float = 0.5, out_size: int = 224) -> np.ndarray:
    """Crops the square center `crop_ratio` region of an HD/RGB image and resizes to `(out_size, out_size)`."""
    h, w = img_hwc.shape[:2]
    crop_h = max(2, int(round(h * float(crop_ratio))))
    crop_w = min(w, crop_h)
    y0 = max(0, (h - crop_h) // 2)
    x0 = max(0, (w - crop_w) // 2)
    crop = img_hwc[y0 : y0 + crop_h, x0 : x0 + crop_w]
    if crop.shape[0] != out_size or crop.shape[1] != out_size:
        crop = cv2.resize(crop, (int(out_size), int(out_size)), interpolation=cv2.INTER_AREA)
    return crop


def crop_center_fovea_tensor(
    img_bchw: torch.Tensor, crop_ratio: float = 0.5, out_size: int = 224
) -> torch.Tensor:
    """Extracts the square center `crop_ratio` fovea crop from `(B, 3, H, W)` and bilinearly resizes to `out_size`."""
    _, _, h, w = img_bchw.shape
    crop_h = max(2, int(round(h * float(crop_ratio))))
    crop_w = min(w, crop_h)
    y0 = max(0, (h - crop_h) // 2)
    x0 = max(0, (w - crop_w) // 2)
    patch = img_bchw[:, :, y0 : y0 + crop_h, x0 : x0 + crop_w]
    if patch.shape[-2] != out_size or patch.shape[-1] != out_size:
        patch = F.interpolate(patch, size=(int(out_size), int(out_size)), mode="bilinear", align_corners=False)
    return patch


def infer_patch_grid_hw(num_patches: int, hint_hw: Optional[Tuple[int, int]] = None) -> Tuple[int, int]:
    """Resolves `(H_p, W_p)` patch grid dimensions for square or rectangular (e.g. 16:9 16x28=448) grids."""
    if hint_hw is not None and int(hint_hw[0]) * int(hint_hw[1]) == int(num_patches):
        return int(hint_hw[0]), int(hint_hw[1])
    if num_patches == 448:
        return 16, 28
    g = int(round(num_patches ** 0.5))
    if g * g == num_patches:
        return g, g
    # Prefer balanced landscape factor pair (h <= w)
    for h_cand in range(g, 0, -1):
        if num_patches % h_cand == 0:
            return h_cand, num_patches // h_cand
    return 1, num_patches


class FrozenDINOv2Small(nn.Module):
    """
    Frozen `vit_small_patch14_dinov2.lvd142m` (`timm`) with `dynamic_img_size=True`,
    supporting both 224x224 (256 tokens) and 224x392 16:9 HD (448 tokens).
    """

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        pretrained: bool = True,
        img_size: int = 224,
        use_bf16: bool = True,
    ):
        super().__init__()
        self.img_size = int(img_size)
        self.use_bf16 = bool(use_bf16)
        self._is_torchhub_dino = False

        try:
            try:
                self.backbone = timm.create_model(
                    model_name,
                    pretrained=pretrained,
                    img_size=self.img_size,
                    dynamic_img_size=True,
                    num_classes=0,
                    global_pool="",
                )
            except TypeError:
                self.backbone = timm.create_model(
                    model_name,
                    pretrained=pretrained,
                    img_size=self.img_size,
                    num_classes=0,
                    global_pool="",
                )
            self.out_dim = int(getattr(self.backbone, "embed_dim", 384))
            self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 1))
        except Exception as timm_err:
            if not pretrained:
                raise
            print(f"[FrozenDINOv2Small] timm pretrained load unavailable ({timm_err}); falling back to torch.hub dinov2_vits14.")
            self.backbone = torch.hub.load(
                "facebookresearch/dinov2",
                "dinov2_vits14",
                pretrained=True,
                force_reload=False,
                trust_repo=True,
            )
            self._is_torchhub_dino = True
            self.out_dim = int(getattr(self.backbone, "embed_dim", 384))
            self.num_prefix_tokens = 0

        ps = getattr(getattr(self.backbone, "patch_embed", None), "patch_size", (14, 14))
        self.patch_size = int(ps[0] if isinstance(ps, (tuple, list)) else ps)

        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward_with_grid(
        self, rgb: torch.Tensor, target_hw: Optional[Tuple[int, int]] = None
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Extracts spatial patch tokens `(B, H_p * W_p, D)` and returns `(tokens, (H_p, W_p))`.
        Preserves valid patch-14 multiples (like `(224, 392)`) when `target_hw` is not overridden.
        """
        x = rgb
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        elif x.max() > 1.5:
            x = x.float() / 255.0
        else:
            x = x.float()

        h_in, w_in = int(x.shape[-2]), int(x.shape[-1])
        if target_hw is not None:
            th, tw = int(target_hw[0]), int(target_hw[1])
            if (h_in, w_in) != (th, tw):
                x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False)
                h_in, w_in = th, tw
        elif (h_in % self.patch_size != 0) or (w_in % self.patch_size != 0) or min(h_in, w_in) < 112:
            if (h_in, w_in) != (self.img_size, self.img_size):
                x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
                h_in, w_in = self.img_size, self.img_size

        x = (x - self.mean.to(x.device)) / self.std.to(x.device)

        use_amp = self.use_bf16 and x.is_cuda and torch.cuda.is_bf16_supported()
        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_amp):
            if self._is_torchhub_dino:
                feats = self.backbone.get_intermediate_layers(x, n=1)[0]
            else:
                feats = self.backbone.forward_features(x)
                if feats.ndim == 3 and self.num_prefix_tokens > 0:
                    feats = feats[:, self.num_prefix_tokens :, :]
        grid_hw = infer_patch_grid_hw(int(feats.shape[1]), (h_in // self.patch_size, w_in // self.patch_size))
        return feats.float(), grid_hw

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor, target_hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """Backward-compatible forward returning `(B, N_patches, 384)`."""
        feats, _ = self.forward_with_grid(rgb, target_hw=target_hw)
        return feats


class SpatialSoftmaxKeypoints(nn.Module):
    """
    Embodiment-agnostic learned spatial-softmax keypoint head (Levine et al. 2016 style).

    Supports arbitrary rectangular or square `(H_p, W_p)` patch grids (e.g. `16x28=448`
    for 16:9 HD frames or `16x16=256` for square frames).
    """

    def __init__(self, in_dim: int = 384, d_model: int = 384, num_keypoints: int = 16, feat_dim: int = 32):
        super().__init__()
        self.k = int(num_keypoints)
        self.score = nn.Linear(in_dim, self.k)
        self.feat = nn.Linear(in_dim, feat_dim)
        self.log_temp = nn.Parameter(torch.zeros(1))
        self.out = nn.Sequential(
            nn.Linear(2 + feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.kp_id = nn.Parameter(torch.randn(1, self.k, d_model) * 0.02)

    def forward(self, patches: torch.Tensor, grid_hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        _, n, _ = patches.shape
        h_p, w_p = infer_patch_grid_hw(int(n), grid_hw)
        ys_1d = torch.linspace(-1.0, 1.0, h_p, device=patches.device, dtype=patches.dtype)
        xs_1d = torch.linspace(-1.0, 1.0, w_p, device=patches.device, dtype=patches.dtype)
        ys, xs = torch.meshgrid(ys_1d, xs_1d, indexing="ij")
        grid = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)  # (N, 2)

        logits = self.score(patches) * torch.exp(self.log_temp)  # (B, N, K)
        attn = torch.softmax(logits, dim=1)
        coords = torch.einsum("bnk,nc->bkc", attn, grid)  # (B, K, 2)
        feats = torch.einsum("bnk,bnf->bkf", attn, self.feat(patches))  # (B, K, F)
        return self.out(torch.cat([coords, feats], dim=-1)) + self.kp_id


class HeadPoseEncoder(nn.Module):
    """
    Encodes the 3-DOF active head gimbal pose `[pan_z, tilt_y, roll_x]` (rad) via
    Fourier-angle representation `[sin(q), cos(q), q]` with a learned missing-pose token.
    """

    def __init__(self, d_model: int = 384):
        super().__init__()
        self.d_model = int(d_model)
        self.net = nn.Sequential(
            nn.Linear(9, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.null_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(
        self,
        head_qpos_3d: Optional[torch.Tensor],
        batch_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        dropout_p: float = 0.0,
        training: bool = False,
    ) -> torch.Tensor:
        if head_qpos_3d is None:
            b = int(batch_size or 1)
            tok = self.null_token.expand(b, 1, -1)
            return tok.to(device) if device is not None else tok
        q = head_qpos_3d.float()
        feat = torch.cat([torch.sin(q), torch.cos(q), q], dim=-1)
        tok = self.net(feat).unsqueeze(1)
        if training and dropout_p > 0.0:
            drop_mask = torch.rand((q.shape[0], 1, 1), device=q.device) < float(dropout_p)
            tok = torch.where(drop_mask, self.null_token.expand(q.shape[0], 1, -1), tok)
        return tok


class _PerceiverBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)

        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)

        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, latents: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(latents)
        k_v = self.norm_kv(kv)
        latents = latents + self.cross_attn(q, k_v, k_v, need_weights=False)[0]
        sa_in = self.norm_sa(latents)
        latents = latents + self.self_attn(sa_in, sa_in, sa_in, need_weights=False)[0]
        latents = latents + self.ffn(self.norm_ff(latents))
        return latents


class PerceiverResampler(nn.Module):
    """Compresses visual patch grids (256 or 448 tokens) -> compact spatial-semantic latent tokens."""

    def __init__(
        self,
        in_dim: int = 384,
        d_model: int = 384,
        num_latents: int = 24,
        num_layers: int = 2,
        n_head: int = 6,
        max_patches: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_latents = int(num_latents)
        self.d_model = int(d_model)
        self.in_proj = nn.Linear(in_dim, d_model) if in_dim != d_model else nn.Identity()
        self.patch_pos_emb = nn.Parameter(torch.randn(1, max_patches, d_model) * 0.02)
        self.latents = nn.Parameter(torch.randn(1, num_latents, d_model) * 0.02)
        self.blocks = nn.ModuleList([_PerceiverBlock(d_model, n_head, dropout) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Args: (B, N, in_dim) -> Returns: (B, num_latents, d_model)."""
        b, n, _ = patch_tokens.shape
        x = self.in_proj(patch_tokens)
        if n <= self.patch_pos_emb.shape[1]:
            x = x + self.patch_pos_emb[:, :n, :]
        else:
            pe = F.interpolate(
                self.patch_pos_emb.transpose(1, 2), size=n, mode="linear", align_corners=False
            ).transpose(1, 2)
            x = x + pe
        latents = self.latents.expand(b, -1, -1)
        for blk in self.blocks:
            latents = blk(latents, x)
        return self.out_norm(latents)


class PluggableLanguageEncoder(nn.Module):
    """
    Zero-dependency-friendly language encoder supporting:
      1. Precomputed embeddings (B, D) or (B, L, D) — fastest for Colab pretraining
      2. Frozen `sentence-transformers/all-MiniLM-L6-v2` (auto-enabled on Colab when `transformers` is installed)
      3. Deterministic hashed word/trigram token encoder fallback for local `dex` RTX 3050 PoC & tests
    """

    def __init__(
        self,
        d_model: int = 384,
        num_tokens: int = 4,
        backend: str = "auto",
        vocab_size: int = 4096,
        max_words: int = 24,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_tokens = int(num_tokens)
        self.vocab_size = int(vocab_size)
        self.max_words = int(max_words)

        self._hf_tokenizer = None
        self._hf_model = None
        self.active_backend = "local_hash"

        if backend in ("auto", "minilm"):
            try:
                from transformers import AutoModel, AutoTokenizer

                self._hf_tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
                self._hf_model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
                self._hf_model.eval()
                for p in self._hf_model.parameters():
                    p.requires_grad = False
                self.active_backend = "minilm"
            except Exception:
                if backend == "minilm":
                    raise
                self.active_backend = "local_hash"
        elif backend == "precomputed":
            self.active_backend = "precomputed"

        # Lightweight local fallback / projection layers
        self.word_emb = nn.Embedding(self.vocab_size, d_model, padding_idx=0)
        self.word_pos = nn.Parameter(torch.randn(1, max_words, d_model) * 0.02)
        self.local_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=6,
                dim_feedforward=d_model * 2,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=2,
        )
        self.pool_queries = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02)
        self.pool_attn = nn.MultiheadAttention(d_model, 6, dropout=0.1, batch_first=True)
        self.precomp_proj = nn.Linear(d_model, d_model * num_tokens)
        self.out_norm = nn.LayerNorm(d_model)

    def _hash_text_batch(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        ids = torch.zeros((len(texts), self.max_words), dtype=torch.long)
        for bi, txt in enumerate(texts):
            words = [w.strip(".,!?;:\"'()[]{}").lower() for w in str(txt).split() if w.strip()]
            for wi, w in enumerate(words[: self.max_words]):
                h = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16)
                ids[bi, wi] = 1 + (h % (self.vocab_size - 1))
        return ids.to(device)

    def forward(
        self,
        lang_input: Union[Sequence[str], torch.Tensor],
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Returns (B, num_tokens, d_model) language conditioning tokens."""
        if isinstance(lang_input, torch.Tensor):
            x = lang_input
            if x.ndim == 2:
                b = x.shape[0]
                x = self.precomp_proj(x).view(b, self.num_tokens, self.d_model)
                return self.out_norm(x)
            return self.out_norm(x[:, : self.num_tokens, :])

        target_dev = device if device is not None else self.pool_queries.device
        texts = list(lang_input)
        b = len(texts)

        if self.active_backend == "minilm" and self._hf_model is not None:
            enc = self._hf_tokenizer(
                texts, padding=True, truncation=True, max_length=32, return_tensors="pt"
            ).to(target_dev)
            with torch.no_grad():
                out = self._hf_model(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            tokens = self.precomp_proj(pooled).view(b, self.num_tokens, self.d_model)
            return self.out_norm(tokens)

        token_ids = self._hash_text_batch(texts, target_dev)
        x = self.word_emb(token_ids) + self.word_pos[:, : token_ids.shape[1], :]
        h = self.local_encoder(x)
        q = self.pool_queries.expand(b, -1, -1)
        pooled = q + self.pool_attn(q, h, h, need_weights=False)[0]
        return self.out_norm(pooled)
