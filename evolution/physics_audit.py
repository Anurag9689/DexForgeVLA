"""
Anti-Cheat Two-Sided Contact Opposition Audit & 3D Shake Disturbance Injector
for CPU MuJoCo and GPU `mujoco_warp`.

Verifies that a lift is supported by genuinely opposing hand digits rather
than high-friction single-finger sticking or object pinch traps, and applies
deterministic alternating 3D wrenches during Hold verification.
"""

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np
import torch

DIGIT_NAMES: Tuple[str, ...] = ("TH", "FF", "MF", "RF", "LF", "PALM")
NUM_DIGITS: int = len(DIGIT_NAMES)


def _body_name_to_digit_id(body_name: str) -> int:
    """Maps a MuJoCo body name to a digit group `0..5`, or `-1` if not part of the hand."""
    if not body_name.startswith("rh_"):
        return -1
    if body_name.startswith("rh_th"):
        return 0
    if body_name.startswith("rh_ff"):
        return 1
    if body_name.startswith("rh_mf"):
        return 2
    if body_name.startswith("rh_rf"):
        return 3
    if body_name.startswith("rh_lf"):
        return 4
    return 5


def build_hand_geom_digit_map(model: mujoco.MjModel) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precomputes `(geom_to_body, geom_to_digit)` lookup arrays of length `model.ngeom`.

    Non-hand geoms receive digit id `-1`; Shadow Hand geoms map to `0..5`
    following `DIGIT_NAMES` (`TH, FF, MF, RF, LF, PALM`).
    """
    ngeom = int(model.ngeom)
    geom_to_body = np.asarray(model.geom_bodyid, dtype=np.int32).reshape(ngeom).copy()
    geom_to_digit = np.full(ngeom, -1, dtype=np.int32)
    for gid in range(ngeom):
        bid = int(geom_to_body[gid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        geom_to_digit[gid] = _body_name_to_digit_id(bname)
    return geom_to_body, geom_to_digit


@dataclass
class DigitOppositionAudit:
    """CPU result of the 2-sided contact opposition check on a target body."""

    is_two_sided: bool
    n_active_digits: int
    active_digit_names: Tuple[str, ...]
    min_normal_dot: float
    opposition_angle_deg: float
    force_balance_ratio: float
    min_side_force_N: float
    total_contact_force_N: float
    per_digit_forces_6d: np.ndarray


@dataclass
class GPUOppositionAudit:
    """Batched CUDA result of the 2-sided contact opposition check across `W` worlds."""

    is_two_sided: torch.Tensor
    n_active_digits: torch.Tensor
    min_normal_dot: torch.Tensor
    opposition_angle_deg: torch.Tensor
    force_balance_ratio: torch.Tensor
    min_side_force_N: torch.Tensor
    total_contact_force_N: torch.Tensor
    per_digit_forces_6d: torch.Tensor


def _normalize_target_body_ids(target_body_id: Union[int, Sequence[int]]) -> Tuple[int, ...]:
    if isinstance(target_body_id, (int, np.integer)):
        return (int(target_body_id),)
    return tuple(int(b) for b in target_body_id)


def audit_contact_opposition_cpu(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body_id: Union[int, Sequence[int]],
    geom_to_digit: Optional[np.ndarray] = None,
    min_digit_force_N: float = 0.15,
    max_dot: float = -0.50,
    min_balance_ratio: float = 0.15,
    min_weak_side_force_N: float = 0.20,
) -> DigitOppositionAudit:
    """
    Audits hand-object contacts in `data` for genuine 2-sided opposing forces.

    Each contact between a hand geom and `target_body_id` contributes its scalar normal
    force `fn` and inward normal unit vector (pointing into the target object) to its
    digit bin. A grasp is `is_two_sided` iff at least two digits exceed
    `min_digit_force_N`, at least one pair satisfies `dot <= max_dot` (default <= -0.50,
    i.e. >= 120 deg), and the weaker side has adequate support.
    """
    if geom_to_digit is None:
        _, geom_to_digit = build_hand_geom_digit_map(model)

    target_bids = set(_normalize_target_body_ids(target_body_id))
    digit_forces = np.zeros(NUM_DIGITS, dtype=np.float64)
    digit_nrm_sum = np.zeros((NUM_DIGITS, 3), dtype=np.float64)
    cf = np.zeros(6, dtype=np.float64)

    for k in range(int(data.ncon)):
        c = data.contact[k]
        g1 = int(c.geom1)
        g2 = int(c.geom2)
        if g1 < 0 or g2 < 0:
            continue
        b1 = int(model.geom_bodyid[g1])
        b2 = int(model.geom_bodyid[g2])
        d1 = int(geom_to_digit[g1])
        d2 = int(geom_to_digit[g2])

        if d1 >= 0 and b2 in target_bids:
            digit_id = d1
            # c.frame[0:3] points from geom1 (hand) -> geom2 (object): already INTO object
            sign_into_obj = 1.0
        elif d2 >= 0 and b1 in target_bids:
            digit_id = d2
            # c.frame[0:3] points from geom1 (object) -> geom2 (hand): flip to point INTO object
            sign_into_obj = -1.0
        else:
            continue

        mujoco.mj_contactForce(model, data, k, cf)
        fn = float(cf[0])
        if fn <= 0.0:
            continue

        nrm_into = sign_into_obj * np.asarray(c.frame[0:3], dtype=np.float64)
        nrm_norm = float(np.linalg.norm(nrm_into))
        if nrm_norm <= 1e-8:
            continue
        nrm_into = nrm_into / nrm_norm

        digit_forces[digit_id] += fn
        digit_nrm_sum[digit_id] += fn * nrm_into

    total_force = float(np.sum(digit_forces))
    active_ids = []
    unit_normals = np.zeros((NUM_DIGITS, 3), dtype=np.float64)
    for d in range(NUM_DIGITS):
        nrm_len = float(np.linalg.norm(digit_nrm_sum[d]))
        if digit_forces[d] >= float(min_digit_force_N) and nrm_len > 1e-6:
            active_ids.append(d)
            unit_normals[d] = digit_nrm_sum[d] / nrm_len

    n_active = len(active_ids)
    active_names = tuple(DIGIT_NAMES[d] for d in active_ids)

    if n_active < 2:
        return DigitOppositionAudit(
            is_two_sided=False,
            n_active_digits=n_active,
            active_digit_names=active_names,
            min_normal_dot=1.0,
            opposition_angle_deg=0.0,
            force_balance_ratio=0.0,
            min_side_force_N=0.0,
            total_contact_force_N=total_force,
            per_digit_forces_6d=digit_forces.astype(np.float32),
        )

    min_dot = 1.0
    best_min_side = 0.0
    best_bal = 0.0
    found_opposing_pair = False

    for idx_i in range(n_active):
        di = active_ids[idx_i]
        fi = float(digit_forces[di])
        ui = unit_normals[di]
        for idx_j in range(idx_i + 1, n_active):
            dj = active_ids[idx_j]
            fj = float(digit_forces[dj])
            uj = unit_normals[dj]
            dot_ij = float(np.clip(np.dot(ui, uj), -1.0, 1.0))
            if dot_ij < min_dot:
                min_dot = dot_ij
            if dot_ij <= float(max_dot):
                found_opposing_pair = True
                f_min = min(fi, fj)
                f_max = max(fi, fj, 1e-9)
                bal = f_min / f_max
                if f_min > best_min_side:
                    best_min_side = f_min
                    best_bal = bal

    opp_angle_deg = float(np.degrees(np.arccos(np.clip(min_dot, -1.0, 1.0))))
    is_two_sided = bool(
        found_opposing_pair
        and (best_bal >= float(min_balance_ratio) or best_min_side >= float(min_weak_side_force_N))
    )

    return DigitOppositionAudit(
        is_two_sided=is_two_sided,
        n_active_digits=n_active,
        active_digit_names=active_names,
        min_normal_dot=float(min_dot),
        opposition_angle_deg=opp_angle_deg,
        force_balance_ratio=float(best_bal),
        min_side_force_N=float(best_min_side),
        total_contact_force_N=total_force,
        per_digit_forces_6d=digit_forces.astype(np.float32),
    )


def audit_contact_opposition_gpu(
    dw,
    target_body_id: Union[int, Sequence[int]],
    geom_to_body_t: torch.Tensor,
    geom_to_digit_t: torch.Tensor,
    n_worlds: int,
    min_digit_force_N: float = 0.15,
    max_dot: float = -0.50,
    min_balance_ratio: float = 0.15,
    min_weak_side_force_N: float = 0.20,
    graph_safe: bool = False,
) -> GPUOppositionAudit:
    """
    Computes the batched 2-sided contact opposition audit directly on `mujoco_warp` GPU tensors.

    Assumes elliptic friction cones (`cone="elliptic"`), where `dw.efc.force[w, dw.contact.efc_address[k, 0]]`
    stores the scalar normal contact force and `dw.contact.frame[k, 0, :]` is the unit contact normal
    from `geom[k, 0]` toward `geom[k, 1]`.

    When `graph_safe=True`, no host synchronization (`.item()`) is performed so the call is safe
    inside captured CUDA graphs.
    """
    import warp as wp

    device = geom_to_body_t.device
    W = int(n_worlds)
    nacon_t = wp.to_torch(dw.nacon)  # (1,) int32
    c_geom = wp.to_torch(dw.contact.geom)  # (naconmax, 2) int32
    c_frame = wp.to_torch(dw.contact.frame)  # (naconmax, 3, 3) float32
    c_wid = wp.to_torch(dw.contact.worldid)  # (naconmax,) int32
    c_efc = wp.to_torch(dw.contact.efc_address)  # (naconmax, 4) int32
    efc_force = wp.to_torch(dw.efc.force)  # (W, njmax) float32

    target_bids = _normalize_target_body_ids(target_body_id)
    naconmax = int(c_geom.shape[0])

    if not graph_safe:
        n_act = min(int(nacon_t[0].item()), naconmax)
        if n_act <= 0:
            zeros_w = torch.zeros(W, dtype=torch.float32, device=device)
            return GPUOppositionAudit(
                is_two_sided=torch.zeros(W, dtype=torch.bool, device=device),
                n_active_digits=torch.zeros(W, dtype=torch.int32, device=device),
                min_normal_dot=torch.ones(W, dtype=torch.float32, device=device),
                opposition_angle_deg=zeros_w,
                force_balance_ratio=zeros_w.clone(),
                min_side_force_N=zeros_w.clone(),
                total_contact_force_N=zeros_w.clone(),
                per_digit_forces_6d=torch.zeros((W, NUM_DIGITS), dtype=torch.float32, device=device),
            )
        c_geom = c_geom[:n_act]
        c_frame = c_frame[:n_act]
        c_wid = c_wid[:n_act]
        c_efc = c_efc[:n_act]
        slot_mask = torch.ones(n_act, dtype=torch.bool, device=device)
    else:
        idx = torch.arange(naconmax, dtype=torch.int32, device=device)
        slot_mask = idx < nacon_t[0]

    g0 = c_geom[:, 0].long()
    g1 = c_geom[:, 1].long()
    ngeom = int(geom_to_body_t.shape[0])
    geom_valid = slot_mask & (g0 >= 0) & (g0 < ngeom) & (g1 >= 0) & (g1 < ngeom)
    g0_s = g0.clamp(0, ngeom - 1)
    g1_s = g1.clamp(0, ngeom - 1)

    b0 = geom_to_body_t[g0_s]
    b1 = geom_to_body_t[g1_s]
    d0 = geom_to_digit_t[g0_s]
    d1 = geom_to_digit_t[g1_s]

    if len(target_bids) == 1:
        tb = target_bids[0]
        is_t0 = b0 == tb
        is_t1 = b1 == tb
    else:
        tb_t = torch.tensor(target_bids, dtype=b0.dtype, device=device)
        is_t0 = (b0.unsqueeze(-1) == tb_t.unsqueeze(0)).any(dim=-1)
        is_t1 = (b1.unsqueeze(-1) == tb_t.unsqueeze(0)).any(dim=-1)

    case_01 = (d0 >= 0) & is_t1
    case_10 = (d1 >= 0) & is_t0 & (~case_01)
    wid_l = c_wid.long()
    efc0 = c_efc[:, 0].long()
    njmax = int(efc_force.shape[1])

    valid = (
        geom_valid
        & (case_01 | case_10)
        & (wid_l >= 0)
        & (wid_l < W)
        & (efc0 >= 0)
        & (efc0 < njmax)
    )

    wid_s = wid_l.clamp(0, W - 1)
    efc0_s = efc0.clamp(0, njmax - 1)
    fn = torch.relu(efc_force[wid_s, efc0_s]) * valid.to(torch.float32)

    digit_id = torch.where(case_01, d0.long(), d1.long()).clamp(0, NUM_DIGITS - 1)
    sign_into = torch.where(case_01, 1.0, -1.0).to(torch.float32)

    raw_nrm = c_frame[:, 0, :].to(torch.float32) * sign_into.unsqueeze(-1)
    raw_len = torch.linalg.norm(raw_nrm, dim=-1, keepdim=True).clamp(min=1e-8)
    nrm_into = raw_nrm / raw_len

    flat_bin = wid_s * NUM_DIGITS + digit_id
    flat_f = torch.zeros(W * NUM_DIGITS, dtype=torch.float32, device=device)
    flat_n = torch.zeros((W * NUM_DIGITS, 3), dtype=torch.float32, device=device)
    flat_f.index_add_(0, flat_bin, fn)
    flat_n.index_add_(0, flat_bin, fn.unsqueeze(-1) * nrm_into)

    digit_forces = flat_f.view(W, NUM_DIGITS)
    digit_nrm_sum = flat_n.view(W, NUM_DIGITS, 3)
    total_force = digit_forces.sum(dim=-1)

    nrm_mag = torch.linalg.norm(digit_nrm_sum, dim=-1)  # (W, 6)
    active = (digit_forces >= float(min_digit_force_N)) & (nrm_mag > 1e-6)
    n_active = active.to(torch.int32).sum(dim=-1)
    unit_n = digit_nrm_sum / nrm_mag.clamp(min=1e-8).unsqueeze(-1)

    dots = torch.einsum("wid,wjd->wij", unit_n, unit_n).clamp(-1.0, 1.0)
    pair_active = active.unsqueeze(2) & active.unsqueeze(1)
    triu = torch.triu(torch.ones((NUM_DIGITS, NUM_DIGITS), dtype=torch.bool, device=device), diagonal=1).unsqueeze(0)
    valid_pair = pair_active & triu

    dots_masked = torch.where(valid_pair, dots, torch.ones_like(dots))
    min_dot_pair = dots_masked.amin(dim=(-2, -1))
    min_dot = torch.where(n_active >= 2, min_dot_pair, torch.ones_like(min_dot_pair))
    opp_angle_deg = torch.where(
        n_active >= 2,
        torch.rad2deg(torch.acos(min_dot.clamp(-1.0, 1.0))),
        torch.zeros_like(min_dot),
    )

    f_i = digit_forces.unsqueeze(2).expand(-1, NUM_DIGITS, NUM_DIGITS)
    f_j = digit_forces.unsqueeze(1).expand(-1, NUM_DIGITS, NUM_DIGITS)
    f_min = torch.minimum(f_i, f_j)
    f_max = torch.maximum(f_i, f_j).clamp(min=1e-9)
    bal = f_min / f_max

    opp_pair = valid_pair & (dots <= float(max_dot))
    score_pair = torch.where(opp_pair, f_min, torch.full_like(f_min, -1.0))
    flat_opp_idx = score_pair.view(W, -1).argmax(dim=-1)
    has_opp = opp_pair.view(W, -1).any(dim=-1)

    best_min_side = torch.where(
        has_opp,
        f_min.reshape(W, -1).gather(1, flat_opp_idx.unsqueeze(-1)).squeeze(-1),
        torch.zeros(W, dtype=torch.float32, device=device),
    )
    best_bal = torch.where(
        has_opp,
        bal.reshape(W, -1).gather(1, flat_opp_idx.unsqueeze(-1)).squeeze(-1),
        torch.zeros(W, dtype=torch.float32, device=device),
    )
    is_two_sided = (n_active >= 2) & has_opp & (
        (best_bal >= float(min_balance_ratio)) | (best_min_side >= float(min_weak_side_force_N))
    )

    return GPUOppositionAudit(
        is_two_sided=is_two_sided,
        n_active_digits=n_active,
        min_normal_dot=min_dot,
        opposition_angle_deg=opp_angle_deg,
        force_balance_ratio=best_bal,
        min_side_force_N=best_min_side,
        total_contact_force_N=total_force,
        per_digit_forces_6d=digit_forces,
    )


def build_shake_wrench_schedule(
    obj_mass: float,
    n_shake_ticks: int = 12,
    n_settle_ticks: int = 4,
    force_mult: float = 1.2,
    torque_arm_m: float = 0.015,
    gravity: float = 9.81,
) -> np.ndarray:
    """
    Builds a deterministic 3D shake + twist wrench schedule `(n_shake_ticks + n_settle_ticks, 6)`
    in MuJoCo spatial order `[fx, fy, fz, tx, ty, tz]`.

    Alternates `+X, -X, +Y, -Y, +Z, -Z` pushes of magnitude `force_mult * obj_mass * gravity`
    paired with small alternating torques, followed by `n_settle_ticks` zero-wrench ticks.
    """
    m = max(float(obj_mass), 1e-4)
    f_mag = float(force_mult) * m * float(gravity)
    t_mag = f_mag * float(torque_arm_m)
    dirs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0, 0.0, 0.0, -1.0],
        ],
        dtype=np.float32,
    )
    total_ticks = max(0, int(n_shake_ticks)) + max(0, int(n_settle_ticks))
    sched = np.zeros((total_ticks, 6), dtype=np.float32)
    for t in range(int(n_shake_ticks)):
        d = dirs[t % len(dirs)]
        sched[t, 0:3] = f_mag * d[0:3]
        sched[t, 3:6] = t_mag * d[3:6]
    return sched


def apply_shake_wrench_cpu(
    data: mujoco.MjData,
    target_body_id: int,
    wrench_6d: Iterable[float],
) -> None:
    """Writes `[fx, fy, fz, tx, ty, tz]` into CPU `data.xfrc_applied[target_body_id]`."""
    w = np.asarray(list(wrench_6d), dtype=np.float64).reshape(6)
    data.xfrc_applied[int(target_body_id), :6] = w


def apply_shake_wrench_gpu(
    dw,
    target_body_id: int,
    wrench_6d: torch.Tensor,
) -> None:
    """
    Writes `[fx, fy, fz, tx, ty, tz]` into GPU `dw.xfrc_applied[:, target_body_id, :]`.
    Accepts shape `(6,)` (broadcast to all worlds) or `(W, 6)`.
    """
    import warp as wp

    xfrc = wp.to_torch(dw.xfrc_applied)  # (W, nbody, 6)
    w = wrench_6d.to(device=xfrc.device, dtype=xfrc.dtype)
    if w.ndim == 1:
        xfrc[:, int(target_body_id), :6] = w.unsqueeze(0)
    else:
        xfrc[: w.shape[0], int(target_body_id), :6] = w[:, :6]
