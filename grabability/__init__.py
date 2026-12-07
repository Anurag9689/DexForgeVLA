"""
Opposing Vector-Field Grabability Engine & Interactive Open3D Skeleton Sandbox.
"""

from grabability.energy_and_closure import (
    GrababilityMetrics,
    GrababilityWeights,
    compute_grabability_energy,
    evaluate_grabability_metrics,
    simulate_virtual_lift_and_shake,
    verify_grasp_in_mujoco,
)
from grabability.mujoco_overlay import (
    GrababilityOverlayScene,
    build_grabability_overlay_scene,
    inject_overlays_into_mjv_scene,
)
from grabability.solvers import (
    SolveFrame,
    SolveResult,
    ensure_frame_metrics,
    solve_field_gradient,
    solve_multi_seed_rank,
    solve_virtual_force,
    step_once_incremental,
)
from grabability.vector_fields import (
    ALL_17_STRESS_OBJECTS,
    FIELD_TYPES,
    FINGER_PRESETS,
    OBJECT_ORIENTATIONS,
    SUPPORTED_OBJECTS,
    VF_PRESET_CHOICES,
    VF_SOLVER_CHOICES,
    GrabableObject,
    ShadowSkeletonHand,
    SkeletonState,
    build_field_sample_points,
    build_grabable_object,
    build_grabable_object_from_mujoco,
    eval_object_vector_field,
    resolve_auto_finger_preset,
)

__all__ = [
    "ALL_17_STRESS_OBJECTS",
    "FIELD_TYPES",
    "FINGER_PRESETS",
    "OBJECT_ORIENTATIONS",
    "SUPPORTED_OBJECTS",
    "VF_PRESET_CHOICES",
    "VF_SOLVER_CHOICES",
    "GrababilityOverlayScene",
    "GrabableObject",
    "GrababilityMetrics",
    "GrababilityWeights",
    "ShadowSkeletonHand",
    "SkeletonState",
    "SolveFrame",
    "SolveResult",
    "build_field_sample_points",
    "build_grabability_overlay_scene",
    "build_grabable_object",
    "build_grabable_object_from_mujoco",
    "compute_grabability_energy",
    "ensure_frame_metrics",
    "eval_object_vector_field",
    "evaluate_grabability_metrics",
    "inject_overlays_into_mjv_scene",
    "resolve_auto_finger_preset",
    "simulate_virtual_lift_and_shake",
    "solve_field_gradient",
    "solve_multi_seed_rank",
    "solve_virtual_force",
    "step_once_incremental",
    "verify_grasp_in_mujoco",
]
