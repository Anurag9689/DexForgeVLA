"""
Phase-Decomposed Anti-Cheat Fitness Functions for Pick, Place, and Push
under Realistic Low-Torsion Physics.
"""

from dataclasses import dataclass
from typing import Dict

import torch


@dataclass
class PickEpisodeMetrics:
    """Per-world `(W,)` episode summary metrics accumulated across Pick phases 1..5."""

    pre_knock_disp_m: torch.Tensor
    contact_probe_touch_digits: torch.Tensor
    contact_probe_opp_score: torch.Tensor
    contact_probe_balance: torch.Tensor
    contact_probe_two_sided_frac: torch.Tensor
    close_two_sided_frac: torch.Tensor
    close_opp_score: torch.Tensor
    close_balance: torch.Tensor
    lift_height_m: torch.Tensor
    lift_two_sided_frac: torch.Tensor
    hold_final_lift_m: torch.Tensor
    hold_two_sided_frac: torch.Tensor
    hold_end_two_sided: torch.Tensor
    peak_hand_force_N: torch.Tensor
    peak_arm_skin_N: torch.Tensor
    wiggle_quiet_penalty: torch.Tensor
    nudge_jerk_penalty: torch.Tensor
    any_nan: torch.Tensor


@dataclass
class PickFitnessResult:
    """Anti-cheat gated Pick+Shake fitness outputs `(W,)`."""

    total_fitness: torch.Tensor
    passed_pick_shake: torch.Tensor
    fake_single_finger_lift: torch.Tensor
    valid_lift_gate: torch.Tensor


def compute_pick_fitness(m: PickEpisodeMetrics) -> PickFitnessResult:
    """
    Computes phase-decomposed Pick + 3D Shake fitness with a strict two-sided
    opposition anti-cheat gate: single-finger friction/pinch cheats earn zero
    lift and shake points.
    """
    valid_lift_gate = (m.lift_two_sided_frac >= 0.50).to(torch.float32)
    passed_pick_shake = (
        (m.hold_final_lift_m >= 0.075)
        & (m.hold_two_sided_frac >= 0.60)
        & m.hold_end_two_sided.to(torch.bool)
        & (~m.any_nan.to(torch.bool))
    )
    fake_single_finger_lift = (
        (m.hold_final_lift_m >= 0.060)
        & ((~m.hold_end_two_sided.to(torch.bool)) | (m.lift_two_sided_frac < 0.50))
        & (~m.any_nan.to(torch.bool))
    )

    descend_term = -3.0 * torch.relu(m.pre_knock_disp_m - 0.015).clamp(max=0.5)

    probe_term = (
        0.40 * m.contact_probe_touch_digits
        + 0.70 * m.contact_probe_opp_score
        + 0.50 * m.contact_probe_balance
        + 0.40 * m.contact_probe_two_sided_frac
    )

    close_term = (
        0.80 * m.close_two_sided_frac
        + 0.60 * m.close_opp_score
        + 0.60 * m.close_balance
    )

    lift_term = valid_lift_gate * (3.5 * torch.clamp(m.lift_height_m / 0.10, 0.0, 1.2))
    hold_term = (
        valid_lift_gate * (2.5 * torch.clamp(m.hold_final_lift_m / 0.10, 0.0, 1.2))
        + 2.5 * passed_pick_shake.to(torch.float32)
    )

    penalty_term = (
        -0.15 * torch.relu(m.peak_hand_force_N - 25.0).clamp(max=20.0)
        - 0.20 * torch.relu(m.peak_arm_skin_N - 15.0).clamp(max=15.0)
        - 0.25 * m.wiggle_quiet_penalty.clamp(max=8.0)
        - 0.50 * m.nudge_jerk_penalty.clamp(max=4.0)
        - 2.0 * fake_single_finger_lift.to(torch.float32)
    )

    raw_total = descend_term + probe_term + close_term + lift_term + hold_term + penalty_term
    any_nan_eff = m.any_nan.to(torch.bool) | (~torch.isfinite(raw_total))
    total = torch.where(any_nan_eff, torch.full_like(raw_total, -10.0), raw_total.clamp(-12.0, 16.0))
    passed_pick_shake = passed_pick_shake & (~any_nan_eff)
    fake_single_finger_lift = fake_single_finger_lift & (~any_nan_eff)

    return PickFitnessResult(
        total_fitness=total,
        passed_pick_shake=passed_pick_shake,
        fake_single_finger_lift=fake_single_finger_lift,
        valid_lift_gate=valid_lift_gate,
    )


def compute_place_fitness(
    transit_held_frac: torch.Tensor,
    soft_touchdown_score: torch.Tensor,
    final_xy_err_m: torch.Tensor,
    upright_cos: torch.Tensor,
    rebound_disp_m: torch.Tensor,
    any_nan: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Computes Phase 6..8 Place fitness (transit hold, table touch sense, gentle release)."""
    placed_clean = (
        (transit_held_frac >= 0.85)
        & (final_xy_err_m <= 0.035)
        & (upright_cos >= 0.70)
        & (~any_nan.to(torch.bool))
    )
    xy_score = 2.5 * torch.clamp(1.0 - final_xy_err_m / 0.06, 0.0, 1.0)
    total = (
        2.0 * transit_held_frac
        + 1.5 * soft_touchdown_score
        + xy_score * transit_held_frac
        + 1.5 * torch.clamp(upright_cos, 0.0, 1.0) * transit_held_frac
        - 2.0 * torch.relu(rebound_disp_m - 0.015).clamp(max=0.5)
        + 2.5 * placed_clean.to(torch.float32)
    )
    total = torch.where(any_nan.to(torch.bool), torch.full_like(total, -10.0), total)
    return {"total_fitness": total, "passed_place": placed_clean}


def compute_push_fitness(
    forward_disp_m: torch.Tensor,
    target_dist_m: torch.Tensor,
    lateral_drift_m: torch.Tensor,
    tilt_cos: torch.Tensor,
    contact_frac: torch.Tensor,
    any_nan: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Computes Phase 9 Push fitness (straight displacement along heading without tip-over)."""
    goal_dist = target_dist_m.clamp(min=0.04)
    prog = torch.clamp(forward_disp_m / goal_dist, 0.0, 1.2)
    passed_push = (
        (forward_disp_m >= 0.75 * goal_dist)
        & (lateral_drift_m <= 0.035)
        & (tilt_cos >= 0.75)
        & (~any_nan.to(torch.bool))
    )
    total = (
        4.0 * prog
        + 1.2 * contact_frac
        + 1.0 * torch.clamp(tilt_cos, 0.0, 1.0)
        - 3.5 * torch.relu(lateral_drift_m - 0.012).clamp(max=0.4)
        - 2.5 * torch.relu(0.75 - tilt_cos).clamp(max=1.0)
        + 2.0 * passed_push.to(torch.float32)
    )
    total = torch.where(any_nan.to(torch.bool), torch.full_like(total, -10.0), total)
    return {"total_fitness": total, "passed_push": passed_push}


@dataclass
class PlaceEpisodeMetrics:
    """Per-world `(W,)` episode summary metrics accumulated across Place phases 6..8."""

    transit_held_frac: torch.Tensor
    soft_touchdown_score: torch.Tensor
    final_xy_err_m: torch.Tensor
    upright_cos: torch.Tensor
    rebound_disp_m: torch.Tensor
    peak_hand_force_N: torch.Tensor
    peak_arm_skin_N: torch.Tensor
    nudge_jerk_penalty: torch.Tensor
    any_nan: torch.Tensor


def compute_place_fitness_from_metrics(m: PlaceEpisodeMetrics) -> Dict[str, torch.Tensor]:
    """Computes safety-regularized Place fitness from `PlaceEpisodeMetrics`."""
    base = compute_place_fitness(
        transit_held_frac=m.transit_held_frac,
        soft_touchdown_score=m.soft_touchdown_score,
        final_xy_err_m=m.final_xy_err_m,
        upright_cos=m.upright_cos,
        rebound_disp_m=m.rebound_disp_m,
        any_nan=m.any_nan,
    )
    penalty = (
        -0.15 * torch.relu(m.peak_hand_force_N - 25.0).clamp(max=20.0)
        - 0.20 * torch.relu(m.peak_arm_skin_N - 15.0).clamp(max=15.0)
        - 0.50 * m.nudge_jerk_penalty.clamp(max=4.0)
    )
    raw_total = base["total_fitness"] + penalty
    any_nan_eff = (
        m.any_nan.to(torch.bool)
        | (~torch.isfinite(base["total_fitness"]))
        | (~torch.isfinite(penalty))
        | (~torch.isfinite(raw_total))
    )
    total = torch.where(any_nan_eff, torch.full_like(raw_total, -10.0), raw_total.clamp(-12.0, 16.0))
    passed_place = base["passed_place"].to(torch.bool) & (~any_nan_eff)
    return {"total_fitness": total, "passed_place": passed_place}


@dataclass
class PushEpisodeMetrics:
    """Per-world `(W,)` episode summary metrics accumulated across Push Phase 9."""

    forward_disp_m: torch.Tensor
    target_dist_m: torch.Tensor
    lateral_drift_m: torch.Tensor
    tilt_cos: torch.Tensor
    contact_frac: torch.Tensor
    peak_hand_force_N: torch.Tensor
    peak_arm_skin_N: torch.Tensor
    nudge_jerk_penalty: torch.Tensor
    any_nan: torch.Tensor


def compute_push_fitness_from_metrics(m: PushEpisodeMetrics) -> Dict[str, torch.Tensor]:
    """Computes safety-regularized Push fitness from `PushEpisodeMetrics`."""
    base = compute_push_fitness(
        forward_disp_m=m.forward_disp_m,
        target_dist_m=m.target_dist_m,
        lateral_drift_m=m.lateral_drift_m,
        tilt_cos=m.tilt_cos,
        contact_frac=m.contact_frac,
        any_nan=m.any_nan,
    )
    penalty = (
        -0.15 * torch.relu(m.peak_hand_force_N - 25.0).clamp(max=20.0)
        - 0.20 * torch.relu(m.peak_arm_skin_N - 15.0).clamp(max=15.0)
        - 0.50 * m.nudge_jerk_penalty.clamp(max=4.0)
    )
    raw_total = base["total_fitness"] + penalty
    any_nan_eff = (
        m.any_nan.to(torch.bool)
        | (~torch.isfinite(base["total_fitness"]))
        | (~torch.isfinite(penalty))
        | (~torch.isfinite(raw_total))
    )
    total = torch.where(any_nan_eff, torch.full_like(raw_total, -10.0), raw_total.clamp(-12.0, 16.0))
    passed_push = base["passed_push"].to(torch.bool) & (~any_nan_eff)
    return {"total_fitness": total, "passed_push": passed_push}
