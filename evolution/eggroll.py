"""
Native PyTorch-CUDA Implementation of Low-Rank EGGROLL Evolution Strategies.

Provides deterministic cross-device low-rank perturbation sampling (`A @ B^T`),
antithetic +/- mirror forward passes that never materialize dense (P, out, in) matrices,
a parallel-friendly `EggrollMinGRUCell`, per-group centered rank fitness shaping,
an `AdamW`-backed `EggrollOptimizer`, and per-channel INT8 weight quantization helpers.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_MASK32 = 0xFFFFFFFF
_HASH_MULT = 0x45D9F3B
_SEED_STEP = 2654435761
_IDX_STEP = 2246822519
_SALT_STEP = 3266489917
_STREAM2_OFFSET = 0x9E3779B9


def stateless_normal(
    seeds: Sequence[int] | torch.Tensor,
    layer_salt: int,
    shape_tail: Tuple[int, ...],
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Generates deterministic i.i.d. `N(0, 1)` samples `(K, *shape_tail)` from integer seeds.

    Uses pure non-overflowing `int64` arithmetic masked to 32 bits + Box-Muller so
    CPU and CUDA produce matching random factors without host-device synchronization.
    """
    dev = torch.device(device)
    if isinstance(seeds, torch.Tensor):
        seeds_t = seeds.to(device=dev, dtype=torch.int64).reshape(-1)
    else:
        seeds_t = torch.tensor([int(s) for s in seeds], dtype=torch.int64, device=dev)

    K = int(seeds_t.shape[0])
    numel = 1
    for dim in shape_tail:
        numel *= int(dim)
    if K == 0 or numel == 0:
        return torch.empty((K, *shape_tail), dtype=dtype, device=dev)

    half_n = (numel + 1) // 2
    s = (seeds_t & 0x7FFFFFFF).unsqueeze(1)
    idx = torch.arange(half_n, dtype=torch.int64, device=dev).unsqueeze(0)
    salt = int(layer_salt) & 0x7FFFFFFF

    x = (s * _SEED_STEP + idx * _IDX_STEP + salt * _SALT_STEP) & _MASK32
    x = ((x ^ (x >> 16)) * _HASH_MULT) & _MASK32
    x = ((x ^ (x >> 16)) * _HASH_MULT) & _MASK32
    x_out = x ^ (x >> 16)

    y = (x_out + _STREAM2_OFFSET) & _MASK32
    y = ((y ^ (y >> 16)) * _HASH_MULT) & _MASK32
    y = ((y ^ (y >> 16)) * _HASH_MULT) & _MASK32
    y_out = y ^ (y >> 16)

    u1 = (x_out.to(torch.float32) + 0.5) / 4294967296.0
    u2 = (y_out.to(torch.float32) + 0.5) / 4294967296.0

    rad = torch.sqrt(-2.0 * torch.log(u1))
    ang = (2.0 * math.pi) * u2
    z = torch.cat([rad * torch.cos(ang), rad * torch.sin(ang)], dim=1)[:, :numel]
    return z.reshape((K, *shape_tail)).to(dtype=dtype)


@dataclass
class EggrollLayerFactors:
    """Low-rank perturbation tensors for `W` parallel worlds on one `EggrollLinear`."""

    A: torch.Tensor
    B: torch.Tensor
    scale: torch.Tensor
    bias_eps: Optional[torch.Tensor] = None


@dataclass
class EggrollPerturbationCache:
    """Pre-sampled per-layer perturbation cache shared across an entire rollout."""

    factors_by_id: Dict[int, EggrollLayerFactors]
    seeds: Tuple[int, ...]
    signs: Tuple[float, ...]
    sigma: float


class EggrollLinear(nn.Module):
    """
    Linear layer supporting zero-copy batched low-rank ES mirror perturbations:

        y_w = x_w @ W^T + scale_w * ((x_w @ B_w) @ A_w^T) + b + sign_w * sigma * eps_b
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 2,
        bias: bool = True,
        perturb_bias: bool = True,
        layer_id: int = 0,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = max(1, int(rank))
        self.perturb_bias = bool(perturb_bias and bias)
        self.layer_id = int(layer_id)

        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(max(1, self.in_features))
        nn.init.normal_(self.weight, mean=0.0, std=bound)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _pair_salt_offset(self) -> int:
        # Distinct salts per tensor within a layer (A, B, bias)
        return (self.layer_id + 1) * 1009

    def sample_pair_factors(
        self,
        pair_seeds: Sequence[int] | torch.Tensor,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Generates deterministic `(A, B, eps_b)` factors for a batch of pair seeds."""
        salt = self._pair_salt_offset()
        ab = stateless_normal(
            pair_seeds,
            layer_salt=salt,
            shape_tail=((self.out_features + self.in_features) * self.rank,),
            device=device,
            dtype=dtype,
        )
        n_a = self.out_features * self.rank
        A = ab[:, :n_a].reshape(-1, self.out_features, self.rank)
        B = ab[:, n_a:].reshape(-1, self.in_features, self.rank)
        eps_b = None
        if self.bias is not None and self.perturb_bias:
            eps_b = stateless_normal(
                pair_seeds,
                layer_salt=salt + 313,
                shape_tail=(self.out_features,),
                device=device,
                dtype=dtype,
            )
        return A, B, eps_b

    def make_world_factors(
        self,
        seeds: Sequence[int],
        signs: Sequence[float],
        sigma: float,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> EggrollLayerFactors:
        """Builds `(W, ...)` perturbation factors, deduplicating repeated pair seeds."""
        dev = torch.device(device)
        seeds_t = torch.tensor([int(s) for s in seeds], dtype=torch.int64, device=dev)
        signs_t = torch.tensor([float(sg) for sg in signs], dtype=dtype, device=dev)

        unique_seeds, inv = torch.unique(seeds_t, sorted=True, return_inverse=True)
        A_u, B_u, eps_u = self.sample_pair_factors(unique_seeds, device=dev, dtype=dtype)
        A = A_u[inv]
        B = B_u[inv]
        scale = signs_t * (float(sigma) / math.sqrt(float(self.rank)))
        bias_eps = None if eps_u is None else (eps_u[inv] * (signs_t * float(sigma)).unsqueeze(-1))
        return EggrollLayerFactors(A=A, B=B, scale=scale, bias_eps=bias_eps)

    def forward(
        self,
        x: torch.Tensor,
        pert_cache: Optional[EggrollPerturbationCache] = None,
    ) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if pert_cache is None:
            return out
        factors = pert_cache.factors_by_id.get(self.layer_id)
        if factors is None:
            return out

        W = int(factors.A.shape[0])
        if int(x.shape[0]) != W:
            raise ValueError(
                f"Perturbed batch dim mismatch in layer {self.layer_id}: "
                f"expected W={W}, got {tuple(x.shape)}"
            )

        if x.ndim == 2:
            # (W, I) @ (W, I, R) -> (W, R); (W, R) @ (W, R, O) -> (W, O)
            proj = torch.bmm(x.unsqueeze(1), factors.B).squeeze(1)
            delta = torch.bmm(proj.unsqueeze(1), factors.A.transpose(1, 2)).squeeze(1)
            out = out + delta * factors.scale.unsqueeze(-1)
            if factors.bias_eps is not None:
                out = out + factors.bias_eps
            return out

        if x.ndim == 3:
            proj = torch.bmm(x, factors.B)
            delta = torch.bmm(proj, factors.A.transpose(1, 2))
            out = out + delta * factors.scale.view(W, 1, 1)
            if factors.bias_eps is not None:
                out = out + factors.bias_eps.unsqueeze(1)
            return out

        # Generic N-D case with leading world axis W
        x_flat = x.reshape(W, -1, self.in_features)
        proj = torch.bmm(x_flat, factors.B)
        delta = torch.bmm(proj, factors.A.transpose(1, 2)).reshape(*x.shape[:-1], self.out_features)
        scale_view = factors.scale.view(W, *([1] * (x.ndim - 1)))
        out = out + delta * scale_view
        if factors.bias_eps is not None:
            bias_view = factors.bias_eps.view(W, *([1] * (x.ndim - 2)), self.out_features)
            out = out + bias_view
        return out

    @torch.no_grad()
    def accumulate_eggroll_grad(
        self,
        pair_seeds: Sequence[int],
        pair_diffs: torch.Tensor,
        sigma: float,
        weight_scale: float = 1.0,
    ) -> None:
        """
        Accumulates negative ascent gradient `-(weight_scale / (K * sigma)) * sum_k d_k * E_k`
        into `.weight.grad` and `.bias.grad` for `AdamW` maximization.
        """
        K = len(pair_seeds)
        if K == 0:
            return
        dev = self.weight.device
        dtype = self.weight.dtype
        diffs = pair_diffs.to(device=dev, dtype=dtype).reshape(K)

        A, B, eps_b = self.sample_pair_factors(pair_seeds, device=dev, dtype=dtype)
        inv_norm = float(weight_scale) / (float(K) * max(float(sigma), 1e-8))
        inv_rank_scale = inv_norm / math.sqrt(float(self.rank))

        g_w = torch.einsum("k,kor,kir->oi", diffs, A, B) * inv_rank_scale
        if self.weight.grad is None:
            self.weight.grad = -g_w
        else:
            self.weight.grad.add_(-g_w)

        if eps_b is not None and self.bias is not None:
            g_b = torch.einsum("k,ko->o", diffs, eps_b) * inv_norm
            if self.bias.grad is None:
                self.bias.grad = -g_b
            else:
                self.bias.grad.add_(-g_b)


class EggrollMinGRUCell(nn.Module):
    """Minimal gated recurrent unit backed by low-rank `EggrollLinear` projections."""

    def __init__(self, dim: int, rank: int = 2):
        super().__init__()
        self.dim = int(dim)
        self.proj_z = EggrollLinear(self.dim, self.dim, rank=rank, bias=True)
        self.proj_h = EggrollLinear(self.dim, self.dim, rank=rank, bias=True)

    def step(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor,
        pert_cache: Optional[EggrollPerturbationCache] = None,
    ) -> torch.Tensor:
        z = torch.sigmoid(self.proj_z(x, pert_cache))
        h_tilde = F.silu(self.proj_h(x, pert_cache))
        return (1.0 - z) * h_prev + z * h_tilde

    def forward_seq(
        self,
        x_seq: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        pert_cache: Optional[EggrollPerturbationCache] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x_seq.shape
        h = (
            torch.zeros((B, D), dtype=x_seq.dtype, device=x_seq.device)
            if h0 is None
            else h0
        )
        z_all = torch.sigmoid(self.proj_z(x_seq, pert_cache))
        h_tilde_all = F.silu(self.proj_h(x_seq, pert_cache))
        outs = []
        for t in range(T):
            zt = z_all[:, t, :]
            h = (1.0 - zt) * h + zt * h_tilde_all[:, t, :]
            outs.append(h)
        return torch.stack(outs, dim=1), h


def assign_eggroll_layer_ids(module: nn.Module) -> List[EggrollLinear]:
    """Deterministically numbers every `EggrollLinear` submodule `0, 1, ...`."""
    layers: List[EggrollLinear] = []
    for sub in module.modules():
        if isinstance(sub, EggrollLinear):
            sub.layer_id = len(layers)
            layers.append(sub)
    return layers


def prepare_perturbation_cache(
    module: nn.Module,
    seeds: Sequence[int],
    signs: Sequence[float],
    sigma: float,
    device: Optional[torch.device | str] = None,
    dtype: Optional[torch.dtype] = None,
) -> EggrollPerturbationCache:
    """Samples/builds low-rank perturbation factors for all `EggrollLinear` layers."""
    layers = [sub for sub in module.modules() if isinstance(sub, EggrollLinear)]
    if not layers:
        return EggrollPerturbationCache(
            factors_by_id={},
            seeds=tuple(int(s) for s in seeds),
            signs=tuple(float(sg) for sg in signs),
            sigma=float(sigma),
        )
    existing_ids = [layer.layer_id for layer in layers]
    if len(set(existing_ids)) != len(existing_ids):
        assign_eggroll_layer_ids(module)
    dev = layers[0].weight.device if device is None else torch.device(device)
    dt = layers[0].weight.dtype if dtype is None else dtype
    factors: Dict[int, EggrollLayerFactors] = {}
    for layer in layers:
        factors[layer.layer_id] = layer.make_world_factors(
            seeds=seeds,
            signs=signs,
            sigma=sigma,
            device=dev,
            dtype=dt,
        )
    return EggrollPerturbationCache(
        factors_by_id=factors,
        seeds=tuple(int(s) for s in seeds),
        signs=tuple(float(sg) for sg in signs),
        sigma=float(sigma),
    )


def centered_rank_fitness(
    scores: torch.Tensor,
    group_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Transforms raw scalar fitness scores into centered average-tie ranks in `[-0.5, +0.5]`.

    Higher fitness scores map to higher positive ranks (`+0.5` for maximum, `-0.5` for minimum).
    If `group_ids` is provided, ranking is computed independently within each same-scene group
    so harder scenes do not penalize a valid candidate relative to an easier scene.
    """
    s = scores.to(torch.float64).reshape(-1)
    n = int(s.numel())
    out = torch.zeros(n, dtype=torch.float32, device=s.device)
    if n <= 1:
        return out

    if group_ids is None:
        groups = [torch.arange(n, device=s.device)]
    else:
        gids = group_ids.reshape(-1)
        unique_g = torch.unique(gids)
        groups = [torch.nonzero(gids == ug, as_tuple=False).reshape(-1) for ug in unique_g]

    for idx in groups:
        m = int(idx.numel())
        if m <= 1:
            continue
        vals = s[idx]
        if float((vals.max() - vals.min()).item()) <= 1e-12:
            continue
        # Count rows i with vals[i] < vals[j] (strictly lower) and <= vals[j] for average-tie ranks
        lt = (vals.unsqueeze(1) < vals.unsqueeze(0)).to(torch.float64).sum(dim=0)
        le = (vals.unsqueeze(1) <= vals.unsqueeze(0)).to(torch.float64).sum(dim=0) - 1.0
        avg_rank = 0.5 * (lt + le)
        out[idx] = ((avg_rank / float(m - 1)) - 0.5).to(torch.float32)
    return out


class EggrollOptimizer:
    """Updates all `EggrollLinear` weights using antithetic low-rank ES + `AdamW`."""

    def __init__(
        self,
        module: nn.Module,
        lr: float = 2e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.0,
        grad_clip: float = 5.0,
    ):
        self.module = module
        self.layers = assign_eggroll_layer_ids(module)
        self.grad_clip = float(grad_clip)
        params: List[nn.Parameter] = []
        for layer in self.layers:
            params.append(layer.weight)
            if layer.bias is not None and layer.perturb_bias:
                params.append(layer.bias)
        self.params = params
        self.adamw = torch.optim.AdamW(
            params,
            lr=float(lr),
            betas=betas,
            weight_decay=float(weight_decay),
        )

    @torch.no_grad()
    def step(
        self,
        pair_seeds: Sequence[int],
        fitness_plus: torch.Tensor,
        fitness_minus: torch.Tensor,
        sigma: float,
        group_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Applies one EGGROLL ES + `AdamW` step from `K = P/2` antithetic `+/-` pairs.

        `group_ids` (optional `(K,)` or `(2K,)`) normalizes ranks inside common-scene groups
        while always preserving exact opposing differences inside each `+/-` mirror pair.
        """
        K = len(pair_seeds)
        if K == 0:
            return {"mean_abs_diff": 0.0, "grad_norm": 0.0, "skipped_nonfinite": False}

        f_p = torch.nan_to_num(fitness_plus.reshape(K), nan=-10.0, posinf=20.0, neginf=-10.0)
        f_m = torch.nan_to_num(fitness_minus.reshape(K), nan=-10.0, posinf=20.0, neginf=-10.0)
        all_scores = torch.cat([f_p, f_m], dim=0)

        if group_ids is not None:
            gid_t = group_ids.reshape(-1)
            if int(gid_t.numel()) == K:
                gid_all = torch.cat([gid_t, gid_t], dim=0)
            else:
                gid_all = gid_t
        else:
            gid_all = None

        ranked = centered_rank_fitness(all_scores, group_ids=gid_all)
        pair_diffs = 0.5 * (ranked[:K] - ranked[K:])

        self.adamw.zero_grad(set_to_none=True)
        for layer in self.layers:
            layer.accumulate_eggroll_grad(pair_seeds, pair_diffs, sigma=float(sigma))

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.params, self.grad_clip).item()
            if self.grad_clip > 0.0
            else 0.0
        )
        if not math.isfinite(grad_norm):
            self.adamw.zero_grad(set_to_none=True)
            return {
                "mean_abs_diff": float(pair_diffs.abs().mean().item()),
                "grad_norm": grad_norm,
                "skipped_nonfinite": True,
            }
        self.adamw.step()
        return {
            "mean_abs_diff": float(pair_diffs.abs().mean().item()),
            "grad_norm": grad_norm,
            "skipped_nonfinite": False,
        }


def quantize_linear_int8(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 quantization for compact inference."""
    max_abs = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scales = (max_abs / 127.0).squeeze(1).to(torch.float32)
    q = torch.round(weight / max_abs * 127.0).clamp(-127.0, 127.0).to(torch.int8)
    return q, scales


def dequantize_linear_int8(
    weight_q: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Restores per-output-channel INT8 weight tensor to floating point."""
    return weight_q.to(dtype=dtype) * scales.to(dtype=dtype).unsqueeze(1)
