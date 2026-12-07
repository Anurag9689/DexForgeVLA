#!/usr/bin/env python3
"""
Interactive Physics-Driven Grasp & Manipulation Studio GUI for DexForgeVLA.

Experiment live in MuJoCo + Gradio 6 (and optional native 3D passive viewer) with:
  - 17 Procedural & Triangle-Mesh Objects (`dumbbell`, `mug`, `bottle`, `t_tool`,
    `box_*`, `cylinder_*`, `sphere_*`, `capsule`, `soda_can`, `chips_packet`)
  - Live Mass (kg), Friction (mu), 2D Table XY, and 3D Pose (Upright/Sideways/Custom RPY)
  - Ranked Multi-Topology Grasp Analyzer (Bar Wrap, Side Barrel Wrap, Top Envelop,
    Precision Pinch, Antipodal Surface, CoM Wrap) with 3D Scratch Pose Preview
  - Grip Force Override, Gentle In-Hand Placement, and Lynch & Mason Anti-Tip Push
  - Side-by-side Free-Orbit 3D Overview + Wrist Camera H.264 Rollout Playback

Usage:
  /home/anurag/miniconda3/envs/dex/bin/python physics_grasp_gui.py
  /home/anurag/miniconda3/envs/dex/bin/python physics_grasp_gui.py --viewer --port 7861
  /home/anurag/miniconda3/envs/dex/bin/python physics_grasp_gui.py --self-test
"""

import os
import sys

if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("CUDA_CACHE_DISABLE", "0")
os.environ.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")

import argparse
import gc
import glob
import json
import logging
import math
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from diagnostics.verbose_logger import (
    GraspFailureTracker,
    get_log_manager,
    init_logging,
    log_anomaly,
    log_event,
    log_exception,
)

from grabability.energy_and_closure import GrababilityMetrics, GrababilityWeights, evaluate_grabability_metrics
from grabability.mujoco_overlay import (
    GrababilityOverlayScene,
    build_grabability_overlay_scene,
    inject_overlays_into_mjv_scene,
)
from grabability.solvers import SolveFrame, _best_initial_seed, ensure_frame_metrics, step_once_incremental
from grabability.vector_fields import (
    FIELD_TYPES,
    FINGER_PRESETS,
    VF_PRESET_CHOICES as _VF_PRESET_TUPLE,
    VF_SOLVER_CHOICES as _VF_SOLVER_TUPLE,
    build_field_sample_points,
    build_grabable_object_from_mujoco,
    resolve_auto_finger_preset,
)
from assets.usdcraft_importer import CatalogEntry, load_usdcraft_catalog
from mujoco_interface import MuJoCoInterface
from tactile.grasp_manifold_sampler import GRIP_STYLE_CHOICES, UNUSED_POSTURE_CHOICES, format_finger_label
from tactile.tactile_sensor_suite import contact_side_body
from tactile.head_camera_controller import (
    ActiveHeadCameraController,
    compute_arm_framing_diagnostics,
    compute_hand_focus_point,
    compute_look_at_angles,
)
from tactile.gpu_object_sdf import GPUSceneSDF
from tactile.human_grasp_snapshots import (
    ARCHETYPE_NAMES,
    ARCHETYPE_PRESETS,
    DEFAULT_SNAPSHOT_DIR,
    HumanEigengraspModel,
    HumanGraspKeyframe,
    HumanGraspSnapshot,
    SnapshotLibrary,
    build_auto_n_keyframes,
    ensure_starter_archetypes,
    get_object_canonical_frame,
    get_object_obb_frame,
    make_preshape_from_grasp,
    palm_rot_obj_to_rel_rpy_deg,
    quat_wxyz_to_rotmat,
    rel_rpy_deg_to_palm_rot_obj,
    retarget_tracked_hand_to_snapshot_joints,
    rotmat_to_quat_wxyz,
    snap_hand_to_object_surface,
    snapshot_to_world_poses,
)
from tactile.keyframe_imitation_learner import (
    KeyframeImitationLearner,
    TaughtAffordancePrior,
    extract_teaching_insight,
)
from tactile.object_surface_model import ObjectPhysicsModel
from tactile.physics_grasp_synthesizer import _HAND_FULL_WRAP, _HAND_OPEN_WRAP, GraspPlan, PhysicsGraspSynthesizer
from tactile.tactile_sensor_suite import TactileSafetyShield
from teleop import (
    BIN_FLOOR_Z,
    BIN_X_RANGE,
    BIN_Y_RANGE,
    FRANKA_ACT_LOWER,
    FRANKA_ACT_UPPER,
    HEAD_CAM_ACT_LOWER,
    HEAD_CAM_ACT_UPPER,
    SHADOW_ACT_LOWER,
    SHADOW_ACT_UPPER,
    WORKBENCH_X_MAX,
    WORKBENCH_X_MIN,
    WORKBENCH_Y_MAX,
    WORKBENCH_Y_MIN,
)
from teleop.hand_tracker import TrackedHandPose
from teleop.retargeting import apply_hand_18d_to_qpos, extract_hand_18d_from_qpos
from training.procedural_objects import GeneratedObject, ProceduralObjectGenerator
from training.procedural_scene_injector import ProceduralSceneInjector


DEFAULT_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_shadow_scene.xml")
GUI_ROLLOUT_DIR = os.environ.get("DEXFORGEVLA_ROLLOUT_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "evaluation", "gui_rollouts"
)
DEFAULT_EGGROLL_CKPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "checkpoints", "eggroll_tactile_engine.pt"
)
DEFAULT_HARD_CASES_DIR = os.environ.get("DEXFORGEVLA_HARD_CASES_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "evolution", "hard_cases"
)

OBJECT_CHOICES = [
    "random",
    "dumbbell",
    "pen (thin lying)",
    "mug",
    "bottle",
    "t_tool",
    "box_small",
    "box_medium",
    "box_flat",
    "cylinder_slender",
    "cylinder_can",
    "cylinder_disk",
    "sphere_small",
    "sphere_medium",
    "sphere_large",
    "capsule",
    "soda_can (mesh)",
    "chips_packet (mesh)",
]

POSE_PRESETS = [
    "Upright (0, 0, yaw)",
    "Lying Sideways X (90, 0, yaw)",
    "Lying Sideways Y (0, 90, yaw)",
    "Tilted (35, 25, yaw)",
    "Random 3D",
    "Custom RPY",
]

TOPOLOGY_CHOICES = [
    "auto",
    "bar_top_wrap",
    "side_barrel_wrap",
    "top_envelop_wrap",
    "precision_pinch",
    "antipodal_surface",
    "com_top_wrap",
    "ref_top_wrap",
]

GRASP_ENGINE_CHOICES = ["vector_field", "manifold_legacy"]
VF_FIELD_TYPE_CHOICES = list(FIELD_TYPES)
VF_SOLVER_CHOICES = list(_VF_SOLVER_TUPLE)
VF_PRESET_CHOICES = list(_VF_PRESET_TUPLE)

PLACE_PRESETS = {
    "Left Bin (-0.125, 0.00, -0.050)": (-0.125, 0.00, -0.050),
    "Table Left (0.20, -0.14, 0.013)": (0.20, -0.14, 0.013),
    "Table Center (0.23, 0.00, 0.013)": (0.23, 0.00, 0.013),
    "Table Right (0.20, 0.14, 0.013)": (0.20, 0.14, 0.013),
    "Table Far Center (0.42, 0.00, 0.013)": (0.42, 0.00, 0.013),
    "Table Wide Left (0.28, -0.30, 0.013)": (0.28, -0.30, 0.013),
    "Table Wide Right (0.28, 0.28, 0.013)": (0.28, 0.28, 0.013),
}

CAND_TABLE_HEADERS = [
    "#",
    "Style",
    "Fingers",
    "Topology",
    "Part",
    "Q1",
    "GravMargin",
    "CoM Torque",
    "MinForce (N)",
    "Zones",
    "GripScale",
    "CamClr (mm)",
    "MicroSim OK",
    "Score",
]

BOTTLENECK_OBJECTS = {
    "pen",
    "capsule",
    "cylinder_slender",
    "t_tool",
    "dumbbell",
    "chips_packet",
    "box_flat",
    "bottle",
}

AB_SHOWCASE_PRESETS: List[Dict[str, object]] = [
    {
        "label": "Dumbbell Pick (Bottleneck, Clutter=1)",
        "shape": "dumbbell",
        "skill": "pick",
        "seed": 42,
        "clutter": 1,
        "pose": "Upright (0, 0, yaw)",
        "x": 0.23,
        "y": 0.0,
        "ovr_phys": False,
        "mass": 0.20,
        "mu": 0.65,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
        "angle_deg": 90.0,
        "distance_m": 0.10,
        "before_id": "open_loop",
        "after_id": "m4_l4_v5_gen220",
        "note": "Narrow handle wrap vs dumbbell bells; tests closed-loop finger opposition & slip recovery.",
    },
    {
        "label": "Thin Pen Flat Pick (Hardest Lying Object)",
        "shape": "pen (thin lying)",
        "skill": "pick",
        "seed": 17,
        "clutter": 0,
        "pose": "Sideways (90, 0, yaw)",
        "x": 0.23,
        "y": 0.0,
        "ovr_phys": False,
        "mass": 0.05,
        "mu": 0.55,
        "roll": 90.0,
        "pitch": 0.0,
        "yaw": 25.0,
        "angle_deg": 90.0,
        "distance_m": 0.10,
        "before_id": "open_loop",
        "after_id": "m4_l4_v5_gen220",
        "note": "Low-profile lying cylinder near table plane; tests fingertip table-clearance squeeze.",
    },
    {
        "label": "Slippery Bottle Pick (Low Friction mu=0.28)",
        "shape": "bottle",
        "skill": "pick",
        "seed": 42,
        "clutter": 0,
        "pose": "Upright (0, 0, yaw)",
        "x": 0.23,
        "y": 0.0,
        "ovr_phys": True,
        "mass": 0.22,
        "mu": 0.28,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
        "angle_deg": 90.0,
        "distance_m": 0.10,
        "before_id": "open_loop",
        "after_id": "m4_l4_v5_gen220",
        "note": "Low friction bottle; tests tactile reflex extra squeeze when incipient slip occurs.",
    },
    {
        "label": "Box Medium Anti-Tip Push (Closed-Loop)",
        "shape": "box_medium",
        "skill": "push",
        "seed": 99,
        "clutter": 0,
        "pose": "Upright (0, 0, yaw)",
        "x": 0.23,
        "y": 0.0,
        "ovr_phys": False,
        "mass": 0.20,
        "mu": 0.65,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
        "angle_deg": 90.0,
        "distance_m": 0.10,
        "before_id": "open_loop",
        "after_id": "m4_l4_v5_gen220",
        "note": "Lynch & Mason straight push along CoM line comparing Open-Loop vs Neural Reflex stabilization.",
    },
    {
        "label": "Chips Packet Mesh Pick+Place to Bin",
        "shape": "chips_packet (mesh)",
        "skill": "pick+place",
        "seed": 42,
        "clutter": 1,
        "pose": "Upright (0, 0, yaw)",
        "x": 0.23,
        "y": 0.0,
        "ovr_phys": False,
        "mass": 0.12,
        "mu": 0.55,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 15.0,
        "angle_deg": 90.0,
        "distance_m": 0.10,
        "before_id": "open_loop",
        "after_id": "m4_l4_v5_gen220",
        "note": "Deformable-shape pillow mesh pick + gentle transport into left bin.",
    },
]


def canonical_to_object_choice(name: str) -> str:
    """Maps a benchmark canonical object name (e.g. 'pen') to `OBJECT_CHOICES`."""
    raw = str(name or "").strip()
    if raw in OBJECT_CHOICES:
        return raw
    clean = raw.split(" (")[0].strip().lower()
    explicit = {
        "pen": "pen (thin lying)",
        "soda_can": "soda_can (mesh)",
        "chips_packet": "chips_packet (mesh)",
    }
    if clean in explicit and explicit[clean] in OBJECT_CHOICES:
        return explicit[clean]
    for ch in OBJECT_CHOICES:
        if ch.split(" (")[0].strip().lower() == clean:
            return ch
    return "dumbbell"


def discover_neural_checkpoints(base_dir: Optional[str] = None) -> List[Dict[str, object]]:
    """Lists Open-Loop mode plus available EGGROLL neural checkpoints without loading weights."""
    root = os.path.abspath(base_dir or os.path.dirname(os.path.abspath(__file__)))
    out: List[Dict[str, object]] = [
        {
            "id": "open_loop",
            "label": "Era 2: Open-Loop Physics (No Neural Reflex)",
            "short": "Open-Loop",
            "path": None,
            "era": "Era 2",
            "is_open_loop": True,
            "description": "Pure Grabability Vector Field + MuJoCo planner (no neural reflex). 86.8% post-Step-5 (236/272).",
        }
    ]
    seen_paths = set()
    specs = [
        (
            "m4_l4_v5_gen220",
            "Active: m4_l4_v5 Gen 220 (Promoted)",
            "v5 Gen220",
            "Era 3",
            os.path.join(root, "checkpoints", "eggroll_tactile_engine.pt"),
            "Promoted active EGGROLL brain (Gen 220). 89.3% post-Step-5 (243/272), 1 fake lift across 17 objects & 3 skills.",
        ),
        (
            "m4_l4_v5_gen30",
            "m4_l4_v5 Gen 30 (Train Best)",
            "v5 Gen30",
            "Era 3",
            os.path.join(root, "checkpoints", "eggroll_runs", "m4_l4_v5", "eggroll_tactile_engine.pt"),
            "Training-batch best from m4_l4_v5 (77.2% train eval, 81.6% pre-fix 272-ep eval).",
        ),
        (
            "m4_l4_v4",
            "m4_l4_v4 (17-Obj Hard Run)",
            "v4",
            "Era 3",
            os.path.join(root, "checkpoints", "eggroll_runs", "m4_l4_v4", "eggroll_tactile_engine.pt"),
            "Cloud L4 run v4 across 17 objects and pick/place/push (66.9% train eval).",
        ),
        (
            "m4_l4_v3",
            "m4_l4_v3 (17-Obj Prior Best)",
            "v3",
            "Era 3",
            os.path.join(root, "checkpoints", "eggroll_tactile_m4_l4_v3_backup.pt"),
            "Prior 17-object L4 best (81.6% pre-fix 272-ep eval, 5 fake lifts).",
        ),
        (
            "m4_l4_v3",
            "m4_l4_v3 (17-Obj Prior Best)",
            "v3",
            "Era 3",
            os.path.join(root, "checkpoints", "eggroll_runs", "m4_l4_v3", "eggroll_tactile_engine.pt"),
            "Prior 17-object L4 best (81.6% pre-fix 272-ep eval, 5 fake lifts).",
        ),
        (
            "m4_l4_v2",
            "m4_l4_v2 (17-Obj Gen 110)",
            "v2",
            "Era 3",
            os.path.join(root, "checkpoints", "eggroll_runs", "m4_l4_v2", "eggroll_tactile_engine.pt"),
            "Early 17-object L4 v2 checkpoint (Gen 110/220).",
        ),
        (
            "m4_l4_v1",
            "m4_l4_v1 (First 17-Obj L4)",
            "v1",
            "Era 3",
            os.path.join(root, "checkpoints", "eggroll_runs", "m4_l4_v1", "eggroll_tactile_engine.pt"),
            "First 17-object cloud L4 checkpoint (Gen 180/180).",
        ),
        (
            "m2_3obj",
            "M2 Backup (3-Obj Pick Only)",
            "M2 (3-obj)",
            "Era 3 (M2)",
            os.path.join(root, "checkpoints", "eggroll_tactile_m2_backup.pt"),
            "First local EGGROLL milestone: 40.0% -> 73.3% pick on 3 objects (dumbbell, box_medium, cylinder_can).",
        ),
    ]
    seen_ids = set()
    for cid, label, short, era, path, desc in specs:
        abs_p = os.path.abspath(path)
        if not os.path.isfile(abs_p):
            continue
        if abs_p in seen_paths or cid in seen_ids:
            continue
        seen_paths.add(abs_p)
        seen_ids.add(cid)
        out.append(
            {
                "id": cid,
                "label": label,
                "short": short,
                "path": abs_p,
                "era": era,
                "is_open_loop": False,
                "description": desc,
            }
        )
    return out


def _aggregate_benchmark_contender(contender: Dict[str, object]) -> Dict[str, object]:
    """Combines `suite_val` and `suite_heldout` metrics into a unified n=272 view."""
    sv = contender.get("suite_val") if isinstance(contender, dict) else None
    sh = contender.get("suite_heldout") if isinstance(contender, dict) else None
    suites = [s for s in (sv, sh) if isinstance(s, dict) and int(s.get("n", 0)) > 0]
    if not suites:
        return {
            "n": 0,
            "passed": 0,
            "pass_rate_pct": 0.0,
            "mean_fitness": 0.0,
            "fake_lifts": 0,
            "per_skill": {},
            "per_object": {},
        }
    tot_n = sum(int(s.get("n", 0)) for s in suites)
    tot_passed = sum(int(s.get("passed", 0)) for s in suites)
    tot_fake = sum(int(s.get("fake_lifts", 0)) for s in suites)
    tot_fit_w = sum(float(s.get("mean_fitness", 0.0)) * int(s.get("n", 0)) for s in suites)

    per_skill: Dict[str, Dict[str, object]] = {}
    for sk in ("pick", "place", "push"):
        sn = 0
        sp = 0
        sf = 0
        sfit = 0.0
        for s in suites:
            d = (s.get("per_skill") or {}).get(sk)
            if isinstance(d, dict) and int(d.get("n", 0)) > 0:
                dn = int(d.get("n", 0))
                sn += dn
                sp += int(d.get("passed", 0))
                sf += int(d.get("fake_lifts", 0))
                sfit += float(d.get("mean_fitness", 0.0)) * dn
        per_skill[sk] = {
            "n": sn,
            "passed": sp,
            "pass_rate_pct": (100.0 * sp / sn) if sn > 0 else 0.0,
            "mean_fitness": (sfit / sn) if sn > 0 else 0.0,
            "fake_lifts": sf,
        }

    obj_names = set()
    for s in suites:
        obj_names.update((s.get("per_object") or {}).keys())
    per_object: Dict[str, Dict[str, object]] = {}
    for obj in sorted(obj_names):
        on = 0
        op = 0
        ofake = 0
        ofit = 0.0
        for s in suites:
            d = (s.get("per_object") or {}).get(obj)
            if isinstance(d, dict) and int(d.get("n", 0)) > 0:
                dn = int(d.get("n", 0))
                on += dn
                op += int(d.get("passed", 0))
                ofake += int(d.get("fake_lifts", 0))
                ofit += float(d.get("mean_fitness", 0.0)) * dn
        per_object[obj] = {
            "n": on,
            "passed": op,
            "pass_rate_pct": (100.0 * op / on) if on > 0 else 0.0,
            "mean_fitness": (ofit / on) if on > 0 else 0.0,
            "fake_lifts": ofake,
        }

    return {
        "n": tot_n,
        "passed": tot_passed,
        "pass_rate_pct": (100.0 * tot_passed / tot_n) if tot_n > 0 else 0.0,
        "mean_fitness": (tot_fit_w / tot_n) if tot_n > 0 else 0.0,
        "fake_lifts": tot_fake,
        "per_skill": per_skill,
        "per_object": per_object,
    }


def load_three_era_benchmarks(base_dir: Optional[str] = None) -> Dict[str, object]:
    """Loads persisted Era 1/2/3 evaluation JSONs and Era-1 video index without decoding videos."""
    root = os.path.abspath(base_dir or os.path.dirname(os.path.abspath(__file__)))
    colab_path = os.path.join(root, "evaluation", "colab_eval_results.json")
    pre_path = os.path.join(root, "evaluation", "benchmarks", "pre_step5_v5_head_to_head.json")
    post_path = os.path.join(root, "evaluation", "benchmarks", "post_step5_benchmark.json")

    colab: Dict[str, object] = {}
    if os.path.isfile(colab_path):
        with open(colab_path, "r") as f:
            colab = json.load(f)

    pre_cont: Dict[str, Dict[str, object]] = {}
    if os.path.isfile(pre_path):
        with open(pre_path, "r") as f:
            raw = json.load(f).get("contenders", {})
        for k, v in raw.items():
            pre_cont[k] = _aggregate_benchmark_contender(v)

    post_cont: Dict[str, Dict[str, object]] = {}
    if os.path.isfile(post_path):
        with open(post_path, "r") as f:
            raw = json.load(f).get("contenders", {})
        for k, v in raw.items():
            post_cont[k] = _aggregate_benchmark_contender(v)

    era1_grasp = float(colab.get("grasp_success_rate", 40.0)) if colab else 40.0
    era1_trans = float(colab.get("transport_success_rate", 20.0)) if colab else 20.0
    era1_n = int(colab.get("num_episodes", 5)) if colab else 5
    era1_f = float(colab.get("mean_peak_tactile_force", 8.8)) if colab else 8.8

    pre_ol = pre_cont.get("open_loop", {})
    pre_v5 = pre_cont.get("m4_l4_v5_gen220", {})
    post_ol = post_cont.get("open_loop", {})
    post_v5 = post_cont.get("m4_l4_v5_gen220", {})

    eras: List[Dict[str, object]] = [
        {
            "id": "era1",
            "title": "Era 1 • Early BC / VLA",
            "headline": f"{era1_trans:.0f}% Transport ({era1_grasp:.0f}% Grasp)",
            "sub": f"n={era1_n} Colab eps | Blind RGB-only, peak {era1_f:.1f}N",
            "accent": "#f87171",
            "bg": "#281518",
            "border": "#7f1d1d",
        },
        {
            "id": "era2_pre",
            "title": "Era 2a • Open-Loop Pre-Step-5",
            "headline": f"{float(pre_ol.get('pass_rate_pct', 0.0)):.1f}% ({int(pre_ol.get('passed', 0))}/{int(pre_ol.get('n', 0))})",
            "sub": f"Fit {float(pre_ol.get('mean_fitness', 0.0)):.2f} | Fake lifts: {int(pre_ol.get('fake_lifts', 0))}",
            "accent": "#fbbf24",
            "bg": "#282011",
            "border": "#78350f",
        },
        {
            "id": "era2_post",
            "title": "Era 2b • Open-Loop Post-Step-5",
            "headline": f"{float(post_ol.get('pass_rate_pct', 0.0)):.1f}% ({int(post_ol.get('passed', 0))}/{int(post_ol.get('n', 0))})",
            "sub": f"Fit {float(post_ol.get('mean_fitness', 0.0)):.2f} | Step-5 geometry (+{float(post_ol.get('pass_rate_pct', 0.0)) - float(pre_ol.get('pass_rate_pct', 0.0)):.1f} pts)",
            "accent": "#38bdf8",
            "bg": "#112233",
            "border": "#0369a1",
        },
        {
            "id": "era3",
            "title": "Era 3 • Step-5 + EGGROLL v5 Gen220",
            "headline": f"{float(post_v5.get('pass_rate_pct', 0.0)):.1f}% ({int(post_v5.get('passed', 0))}/{int(post_v5.get('n', 0))})",
            "sub": f"Fit {float(post_v5.get('mean_fitness', 0.0)):.2f} | Fake: {int(post_v5.get('fake_lifts', 0))} (vs {int(pre_ol.get('fake_lifts', 0))})",
            "accent": "#34d399",
            "bg": "#0f2920",
            "border": "#059669",
        },
    ]

    skills: List[Dict[str, object]] = []
    for key, label in (("pick", "Pick"), ("place", "Place"), ("push", "Push"), ("overall", "Overall")):
        if key == "overall":
            a = pre_ol
            b = pre_v5
            c = post_ol
            d = post_v5
        else:
            a = (pre_ol.get("per_skill") or {}).get(key, {})
            b = (pre_v5.get("per_skill") or {}).get(key, {})
            c = (post_ol.get("per_skill") or {}).get(key, {})
            d = (post_v5.get("per_skill") or {}).get(key, {})
        pre_ol_p = float(a.get("pass_rate_pct", 0.0))
        pre_v5_p = float(b.get("pass_rate_pct", 0.0))
        post_ol_p = float(c.get("pass_rate_pct", 0.0))
        post_v5_p = float(d.get("pass_rate_pct", 0.0))
        skills.append(
            {
                "skill": label,
                "pre_ol_pct": pre_ol_p,
                "pre_v5_pct": pre_v5_p,
                "post_ol_pct": post_ol_p,
                "post_v5_pct": post_v5_p,
                "delta_total_pct": post_v5_p - pre_ol_p,
                "delta_reflex_pct": post_v5_p - post_ol_p,
                "n": int(d.get("n", 0)),
            }
        )

    all_objs = sorted(
        set((pre_ol.get("per_object") or {}).keys())
        | set((post_ol.get("per_object") or {}).keys())
        | set((post_v5.get("per_object") or {}).keys())
    )
    objects: List[Dict[str, object]] = []
    for obj in all_objs:
        o_pre_ol = (pre_ol.get("per_object") or {}).get(obj, {})
        o_post_ol = (post_ol.get("per_object") or {}).get(obj, {})
        o_post_v5 = (post_v5.get("per_object") or {}).get(obj, {})
        p_pre = float(o_pre_ol.get("pass_rate_pct", 0.0))
        p_ol = float(o_post_ol.get("pass_rate_pct", 0.0))
        p_v5 = float(o_post_v5.get("pass_rate_pct", 0.0))
        objects.append(
            {
                "canonical": obj,
                "object_choice": canonical_to_object_choice(obj),
                "is_bottleneck": obj in BOTTLENECK_OBJECTS,
                "n": int(o_post_v5.get("n") or o_post_ol.get("n") or o_pre_ol.get("n") or 0),
                "pre_ol_pct": p_pre,
                "post_ol_pct": p_ol,
                "post_v5_pct": p_v5,
                "delta_v5_vs_post_ol": p_v5 - p_ol,
                "delta_v5_vs_pre_ol": p_v5 - p_pre,
                "post_ol_fit": float(o_post_ol.get("mean_fitness", 0.0)),
                "post_v5_fit": float(o_post_v5.get("mean_fitness", 0.0)),
                "post_ol_fake": int(o_post_ol.get("fake_lifts", 0)),
                "post_v5_fake": int(o_post_v5.get("fake_lifts", 0)),
            }
        )

    videos: List[Dict[str, object]] = []
    seen_vpaths = set()
    for ep in colab.get("episode_details", []) if isinstance(colab, dict) else []:
        if not isinstance(ep, dict):
            continue
        rel = str(ep.get("video_path", ""))
        abs_v = os.path.abspath(rel if os.path.isabs(rel) else os.path.join(root, rel))
        if os.path.isfile(abs_v):
            seen_vpaths.add(abs_v)
            ep_idx = int(ep.get("episode_idx", 0))
            cat = str(ep.get("category", ""))
            gr = "Grasped" if ep.get("grasped") else "Miss"
            tr = "Transported" if ep.get("transported") else "No Transport"
            videos.append(
                {
                    "label": f"Era 1 Ep{ep_idx:02d} ({cat}) — {gr} / {tr}",
                    "path": abs_v,
                    "summary": (
                        f"Ep {ep_idx} ({cat}) | steps={ep.get('steps_executed', '--')} | "
                        f"dur={float(ep.get('duration_sec', 0.0)):.1f}s | "
                        f"peak_force={float(ep.get('peak_tactile_force', 0.0)):.1f}N"
                    ),
                }
            )
    extra_videos = [
        (
            "Era 1 TinyTact Proof v2 (Colab RGB Tactile BC)",
            os.path.join(root, "evaluation", "tinytact_grasp_proof_v2.mp4"),
            "Earlier TinyTact proof-of-concept rollout (Colab BC policy).",
        ),
        (
            "Era 1 A100 Multi-Task Pure RGB Rollout",
            os.path.join(root, "evaluation", "tinytact_a100", "a100_multitask_pure_rgb.mp4"),
            "Pure-RGB Latent Action Model A100 evaluation rollout.",
        ),
    ]
    for lbl, path, summ in extra_videos:
        abs_v = os.path.abspath(path)
        if os.path.isfile(abs_v) and abs_v not in seen_vpaths:
            seen_vpaths.add(abs_v)
            videos.append({"label": lbl, "path": abs_v, "summary": summ})

    return {
        "eras": eras,
        "skills": skills,
        "objects": objects,
        "videos": videos,
        "has_benchmarks": bool(post_cont or pre_cont or colab),
    }


def load_video_frames_rgb(
    video_path: str, max_frames: int = 240, target_width: int = 560
) -> Tuple[List[np.ndarray], float]:
    """Lazily reads an MP4 into memory-bounded RGB numpy frames for in-app preview."""
    if not os.path.isfile(video_path):
        return [], 15.0
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 15.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        if not math.isfinite(fps) or fps <= 1.0 or fps > 120.0:
            fps = 15.0
        total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, total_est // max(1, int(max_frames))) if total_est > max_frames else 1
        frames: List[np.ndarray] = []
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                if target_width > 0 and w > target_width:
                    scale = float(target_width) / float(w)
                    nh = max(2, int(round(h * scale)))
                    rgb = cv2.resize(rgb, (int(target_width), nh), interpolation=cv2.INTER_AREA)
                frames.append(np.ascontiguousarray(rgb))
                if len(frames) >= max_frames:
                    break
            idx += 1
        eff_fps = max(4.0, fps / float(stride))
        return frames, eff_fps
    finally:
        cap.release()


def _cosine_interp(start: np.ndarray, end: np.ndarray, n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, max(2, int(n)), dtype=np.float64)
    alpha = 0.5 * (1.0 - np.cos(math.pi * t))
    return start[None, :] + alpha[:, None] * (end - start)[None, :]


def _encode_browser_mp4(frames_rgb: List[np.ndarray], out_path: str, fps: int = 20) -> str:
    """Writes H.264/yuv420p MP4 playable directly inside HTML5 <video> elements."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if not frames_rgb:
        raise ValueError("Cannot encode empty frame list.")

    h, w = frames_rgb[0].shape[:2]
    h_even = h - (h % 2)
    w_even = w - (w % 2)

    try:
        import av

        with av.open(out_path, mode="w") as container:
            stream = container.add_stream("libx264", rate=int(fps))
            stream.width = int(w_even)
            stream.height = int(h_even)
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "ultrafast", "crf": "23", "movflags": "+faststart"}
            for fr in frames_rgb:
                vf = av.VideoFrame.from_ndarray(fr[:h_even, :w_even], format="rgb24")
                for pkt in stream.encode(vf):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        return out_path
    except Exception as exc:
        log_exception(
            "studio.video",
            "PYAV_ENCODE_FALLBACK",
            exc,
            message="PyAV H.264 encode failed; falling back to OpenCV + ffmpeg",
            level=logging.DEBUG,
            out_path=out_path,
        )

    raw_fd, raw_path = tempfile.mkstemp(suffix=".mp4")
    os.close(raw_fd)
    try:
        writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w_even, h_even))
        for fr in frames_rgb:
            writer.write(cv2.cvtColor(fr[:h_even, :w_even], cv2.COLOR_RGB2BGR))
        writer.release()

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            res = subprocess.run(
                [ffmpeg_bin, "-y", "-i", raw_path, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if res.returncode == 0 and os.path.exists(out_path):
                return out_path
        shutil.move(raw_path, out_path)
        return out_path
    finally:
        if os.path.exists(raw_path):
            os.remove(raw_path)


def _prune_rollouts(rollout_dir: str, keep: int = 6) -> None:
    files = sorted(glob.glob(os.path.join(rollout_dir, "rollout_*.mp4")))
    for old_f in files[:-keep]:
        try:
            os.remove(old_f)
        except OSError:
            pass


def _make_hud_frame(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    banner_top: str,
    banner_sub: str,
    right_stat: str,
) -> np.ndarray:
    lb = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
    rb = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)
    cv2.putText(lb, banner_top[:58], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (60, 240, 140), 2)
    cv2.putText(lb, banner_sub[:60], (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1)
    cv2.putText(rb, right_stat[:54], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (100, 230, 255), 2)
    combo_bgr = np.hstack([lb, rb])
    return cv2.cvtColor(combo_bgr, cv2.COLOR_BGR2RGB)


def _parse_cand_index(choice: Optional[str]) -> int:
    if not choice:
        return 0
    try:
        return int(str(choice).split(":")[0].strip())
    except (ValueError, IndexError):
        return 0


class HDViewportRenderer:
    """
    Thread-safe dedicated single-context EGL/OSMesa MuJoCo renderer supporting dynamic HD viewport resizing
    and secondary PiP cameras with zero GL context eviction or EGL FBO corruption.
    """

    def __init__(self, model: mujoco.MjModel, default_width: int = 640, default_height: int = 480):
        self.model = model
        self.default_width = int(default_width)
        self.default_height = int(default_height)
        self.cmd_queue: "queue.Queue[Optional[Tuple]]" = queue.Queue()
        self.running = True
        self.worker_thread = threading.Thread(target=self._run, name="HDViewportRenderer", daemon=True)
        self.worker_thread.start()

    @staticmethod
    def _resolve_camera(model: mujoco.MjModel, cam) -> mujoco.MjvCamera:
        if isinstance(cam, mujoco.MjvCamera):
            return cam
        c = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(c)
        cam_id = -1
        if isinstance(cam, str):
            cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA.value, cam))
        elif isinstance(cam, (int, np.integer)):
            cam_id = int(cam)
        if 0 <= cam_id < int(model.ncam):
            c.type = mujoco.mjtCamera.mjCAMERA_FIXED
            c.fixedcamid = cam_id
        else:
            c.type = mujoco.mjtCamera.mjCAMERA_FREE
            mujoco.mjv_defaultFreeCamera(model, c)
        return c

    def _run(self) -> None:
        import importlib
        try:
            from mujoco.rendering.classic import gl_context as mj_gl_context
        except Exception:
            import mujoco.gl_context as mj_gl_context

        cur_model = self.model
        max_w = max(1600, int(cur_model.vis.global_.offwidth))
        max_h = max(1000, int(cur_model.vis.global_.offheight))

        gl_ctx = None
        try:
            gl_ctx = mj_gl_context.GLContext(max_w, max_h)
            gl_ctx.make_current()
        except Exception as exc:
            log_exception(
                "studio.render",
                "EGL_CONTEXT_FALLBACK_OSMESA",
                exc,
                message="Primary GLContext failed; falling back to OSMesa software rendering",
                level=logging.WARNING,
            )
            try:
                if sys.platform.startswith("linux"):
                    os.environ["MUJOCO_GL"] = "osmesa"
                    importlib.reload(mj_gl_context)
                    gl_ctx = mj_gl_context.GLContext(max_w, max_h)
                    gl_ctx.make_current()
            except Exception as exc2:
                log_exception(
                    "studio.render",
                    "HEADLESS_GL_UNAVAILABLE",
                    exc2,
                    message="No offscreen OpenGL context available; serving fallback frames",
                    level=logging.WARNING,
                )
                gl_ctx = None

        default_opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(default_opt)
        scn = None
        mjr_ctx = None
        if gl_ctx is not None:
            try:
                scn = mujoco.MjvScene(cur_model, maxgeom=10000)
                mjr_ctx = mujoco.MjrContext(cur_model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
                mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, mjr_ctx)
            except Exception as exc_mjr:
                log_exception(
                    "studio.render",
                    "MJR_CONTEXT_INIT_FAILED",
                    exc_mjr,
                    message="MjrContext failed (e.g. headless OpenGL < 1.5); serving fallback frames",
                    level=logging.WARNING,
                )
                try:
                    gl_ctx.free()
                except Exception:
                    pass
                gl_ctx = None
                scn = None
                mjr_ctx = None

        if gl_ctx is None:
            while self.running:
                item = self.cmd_queue.get()
                if item is None:
                    break
                op = item[0]
                if op == "reload":
                    _, new_model, ack_q = item
                    cur_model = new_model
                    ack_q.put((True, None))
                elif op == "render":
                    _, _data, _cam, w, h, _scene_opt, _overlay_scene, res_q = item
                    res_q.put((True, np.zeros((max(16, int(h)), max(16, int(w)), 3), dtype=np.uint8)))
            return

        while self.running:
            item = self.cmd_queue.get()
            if item is None:
                break
            op = item[0]
            if op == "reload":
                _, new_model, ack_q = item
                try:
                    gl_ctx.make_current()
                    if mjr_ctx is not None:
                        mjr_ctx.free()
                        mjr_ctx = None
                    cur_model = new_model
                    scn = mujoco.MjvScene(cur_model, maxgeom=10000)
                    mjr_ctx = mujoco.MjrContext(cur_model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
                    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, mjr_ctx)
                    ack_q.put((True, None))
                except Exception as exc:
                    ack_q.put((False, exc))
            elif op == "render":
                _, data, cam, w, h, scene_opt, overlay_scene, res_q = item
                try:
                    buf_w = max(320, int(cur_model.vis.global_.offwidth))
                    buf_h = max(240, int(cur_model.vis.global_.offheight))
                    rw = max(160, min(int(w), buf_w))
                    rh = max(120, min(int(h), buf_h))
                    gl_ctx.make_current()
                    mjv_cam = self._resolve_camera(cur_model, cam)
                    opt = default_opt if scene_opt is None else scene_opt
                    mujoco.mjv_updateCamera(cur_model, data, mjv_cam, scn)
                    mujoco.mjv_updateScene(
                        cur_model,
                        data,
                        opt,
                        None,
                        mjv_cam,
                        mujoco.mjtCatBit.mjCAT_ALL.value,
                        scn,
                    )
                    if overlay_scene is not None:
                        inject_overlays_into_mjv_scene(scn, overlay_scene)
                    rect = mujoco.MjrRect(0, 0, rw, rh)
                    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, mjr_ctx)
                    mujoco.mjr_render(rect, scn, mjr_ctx)
                    out = np.empty((rh, rw, 3), dtype=np.uint8)
                    mujoco.mjr_readPixels(out, None, rect, mjr_ctx)
                    out[:] = np.flipud(out)
                    res_q.put((True, out))
                except Exception as exc:
                    res_q.put((False, exc))

        try:
            if gl_ctx is not None:
                gl_ctx.make_current()
            if mjr_ctx is not None:
                mjr_ctx.free()
        except Exception:
            pass
        try:
            if gl_ctx is not None:
                gl_ctx.free()
        except Exception:
            pass

    def render(
        self,
        data: mujoco.MjData,
        cam=None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        scene_option: Optional[mujoco.MjvOption] = None,
        overlay_scene: Optional[GrababilityOverlayScene] = None,
    ) -> np.ndarray:
        res_q: "queue.Queue[Tuple[bool, object]]" = queue.Queue()
        w = self.default_width if width is None else int(width)
        h = self.default_height if height is None else int(height)
        self.cmd_queue.put(("render", data, cam, w, h, scene_option, overlay_scene, res_q))
        try:
            ok, payload = res_q.get(timeout=20.0)
        except queue.Empty:
            return np.zeros((max(16, h), max(16, w), 3), dtype=np.uint8)
        if not ok:
            raise payload  # type: ignore[misc]
        return payload  # type: ignore[return-value]

    def reload_model(self, model: mujoco.MjModel) -> None:
        self.model = model
        ack_q: "queue.Queue[Tuple[bool, object]]" = queue.Queue()
        self.cmd_queue.put(("reload", model, ack_q))
        try:
            ok, payload = ack_q.get(timeout=20.0)
        except queue.Empty:
            return
        if not ok and payload is not None:
            raise payload  # type: ignore[misc]

    def close(self) -> None:
        self.running = False
        self.cmd_queue.put(None)
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)


DEFAULT_USDCRAFT_CATALOG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "assets", "usdcraft_mujoco", "catalog.json"
)


def list_usdcraft_assets(
    catalog_path: str = DEFAULT_USDCRAFT_CATALOG,
    physics_filter: Optional[Sequence[str]] = None,
) -> List[CatalogEntry]:
    """Loads verified USDCraft MJCF catalog entries, optionally filtered by physics type."""
    entries = load_usdcraft_catalog(catalog_path)
    if physics_filter:
        allowed = {str(p).strip().lower() for p in physics_filter}
        entries = [e for e in entries if e.physics_type.lower() in allowed]
    return entries


def _resolve_usdcraft_entry(
    shape_choice: str,
    catalog_path: str = DEFAULT_USDCRAFT_CATALOG,
) -> Optional[CatalogEntry]:
    raw = str(shape_choice or "").strip()
    if not raw.startswith("usdcraft:"):
        return None
    asset_id = raw[len("usdcraft:"):].split(" (", 1)[0].strip()
    for e in list_usdcraft_assets(catalog_path):
        if e.asset_id == asset_id:
            return e
    return None


def get_available_object_choices(catalog_path: str = DEFAULT_USDCRAFT_CATALOG) -> List[str]:
    """Returns canonical procedural + mesh choices followed by verified USDCraft catalog entries."""
    out = list(OBJECT_CHOICES)
    for e in list_usdcraft_assets(catalog_path):
        out.append(f"usdcraft:{e.asset_id} ({e.physics_type}: {e.category})")
    return out


class PhysicsGraspStudio:
    """Thread-safe MuJoCo simulation + PhysicsGraspSynthesizer backend for interactive experiments."""

    def __init__(self, base_xml_path: str = DEFAULT_XML, show_viewer: bool = False, table_z: float = 0.0125):
        self.base_xml_path = os.path.abspath(base_xml_path)
        if not os.path.exists(self.base_xml_path):
            raise FileNotFoundError(f"Scene XML not found: {self.base_xml_path}")
        with open(self.base_xml_path, "r") as f:
            self._base_xml = f.read()

        self.show_viewer = bool(show_viewer)
        self.table_z = float(table_z)
        self.lock = threading.RLock()
        self._cam_lock = threading.RLock()
        self._render_gate = threading.RLock()

        self.sim: Optional[MuJoCoInterface] = None
        self.synth: Optional[PhysicsGraspSynthesizer] = None
        self.renderer: Optional[HDViewportRenderer] = None
        self._preview_data: Optional[mujoco.MjData] = None
        self._replay_data: Optional[mujoco.MjData] = None
        self._render_snap_data: Optional[mujoco.MjData] = None
        self._scene_gen: int = 0
        self._preview_sdf_cache: Optional[Tuple[Tuple[object, ...], ObjectPhysicsModel, GPUSceneSDF]] = None
        self._last_preview_q_arm: Optional[np.ndarray] = None
        self._interactive_drag_fast: bool = False
        self._viewer_ctx = None
        self._viewer = None

        self.shield = TactileSafetyShield(
            self_force_limit_N=2.0,
            arm_env_force_limit_N=45.0,
            max_step_arm_rad=0.18,
        )
        self.overview_cam = mujoco.MjvCamera()
        self.overview_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.overview_cam.distance = 1.05
        self.overview_cam.azimuth = 135.0
        self.overview_cam.elevation = -24.0
        self.overview_cam.lookat = np.array([0.20, 0.0, 0.08], dtype=np.float64)
        self.head_controller = ActiveHeadCameraController()
        self.viewport_camera_mode: str = "free"

        self.vis_option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(self.vis_option)
        self.vis_option.sitegroup[4] = 0
        self.preview_active: bool = False
        self.replay_active: bool = False
        self._exec_replay_frames: List[Dict[str, object]] = []
        self._exec_replay_meta: Dict[str, object] = {}
        self._exec_replay_idx: float = 0.0
        self.last_telemetry: Dict[str, object] = {}

        self.target_body_name: str = "target_item"
        self.target_shape_label: str = "dumbbell"
        self._active_usdcraft_entry: Optional[CatalogEntry] = None
        self.ranked_plans: List[GraspPlan] = []
        self._planned_obj_pos: Optional[np.ndarray] = None
        self._planned_obj_quat: Optional[np.ndarray] = None
        self.vf_cfg: Dict[str, object] = {
            "grasp_engine": "vector_field",
            "vf_field_type": "table_pinch",
            "vf_solver": "multi_seed_rank",
            "vf_preset": "auto",
            "vf_decay_lambda": 0.025,
            "vf_oppose_weight": 5.0,
            "vf_spiral_loop_weight": 2.8,
            "obj_opacity": 1.0,
        }
        self.vf_vis: Dict[str, bool] = {
            "show_obj_arrows": True,
            "show_shell_arrows": False,
            "show_hand_arrows": True,
            "show_closure": True,
            "show_skeleton": False,
            "show_collision": False,
        }
        self._last_analyze_cfg: Dict[str, object] = {
            "topology_filter": "auto",
            "verify_in_sim": True,
            "top_k_verify": 5,
            "grip_override_enabled": False,
            "grip_override_val": 0.72,
            "grasp_seed": 0,
            "grip_style": "auto",
            "unused_posture": "relaxed_extended",
            "grasp_engine": "vector_field",
            "vf_field_type": "table_pinch",
            "vf_solver": "multi_seed_rank",
            "vf_preset": "auto",
            "vf_decay_lambda": 0.025,
            "vf_oppose_weight": 5.0,
            "vf_spiral_loop_weight": 2.8,
        }
        self._vf_live_obj = None
        self._vf_obj_pose_key = None
        self._vf_auto_preset_key = None
        self._vf_auto_preset: Optional[str] = None
        self._vf_surf_q = None
        self._vf_shell_q = None
        self._vf_frames: List[SolveFrame] = []
        self._vf_frame_idx: int = 0
        self._vf_frame_arm_qs: Dict[int, np.ndarray] = {}
        self._active_cand_idx: int = 0
        self._last_vf_metrics: Optional[GrababilityMetrics] = None
        self._cached_overlay_key = None
        self._cached_overlay: Optional[GrababilityOverlayScene] = None
        self._orig_target_geom_rgba: Dict[int, np.ndarray] = {}
        self.last_held_hand_q: Optional[np.ndarray] = None
        self.last_held_hand_pre_q: Optional[np.ndarray] = None
        self.last_video_path: Optional[str] = None

        self.eggroll_ckpt_path: str = DEFAULT_EGGROLL_CKPT
        self.neural_reflex_enabled: bool = os.path.isfile(self.eggroll_ckpt_path)
        self.auto_log_hard_cases: bool = True
        self.hard_cases_dir: str = DEFAULT_HARD_CASES_DIR
        self._eggroll_brain = None
        self._eggroll_meta: Dict[str, object] = {}
        self._eggroll_device: str = "cpu"
        self._held_brain_ctx: Optional[Dict[str, object]] = None
        self._sensor_layout = None
        self._hand_geom_to_digit: Optional[np.ndarray] = None
        self._last_spawn_choice: str = "dumbbell"
        self._last_spawn_seed: int = 42
        get_log_manager()
        self.failure_tracker = GraspFailureTracker()

    def _ensure_neural_brain_unlocked(self) -> bool:
        """Lazily loads `PhaseTactileNeuralEngine` on CPU (< 50 ms) with zero Warp compilation."""
        if not os.path.isfile(self.eggroll_ckpt_path):
            self._eggroll_brain = None
            return False
        if self._eggroll_brain is not None:
            return True
        try:
            from evolution.tactile_engine import PhaseTactileNeuralEngine

            brain, meta = PhaseTactileNeuralEngine.load_checkpoint(
                self.eggroll_ckpt_path, device=self._eggroll_device
            )
            brain.eval()
            self._eggroll_brain = brain
            self._eggroll_meta = dict(meta) if isinstance(meta, dict) else {}
            log_event(
                "studio.neural",
                "neural_checkpoint_loaded",
                f"Loaded EGGROLL brain checkpoint (gen={self._eggroll_meta.get('generation', '--')}, objects={self._eggroll_meta.get('objects', [])})",
                level=logging.INFO,
                ckpt_path=self.eggroll_ckpt_path,
                generation=self._eggroll_meta.get("generation"),
                trained_objects=self._eggroll_meta.get("objects", []),
            )
            return True
        except Exception as exc:
            self._eggroll_brain = None
            self._eggroll_meta = {}
            self._held_brain_ctx = None
            log_exception(
                "studio.neural",
                "NEURAL_CKPT_LOAD_FAILED",
                exc,
                message=f"Failed loading EGGROLL checkpoint at {self.eggroll_ckpt_path}",
                level=logging.ERROR,
                ckpt_path=self.eggroll_ckpt_path,
            )
            return False

    def _should_activate_neural_reflex_unlocked(
        self,
        use_neural_reflex: Optional[bool],
        skill: str = "pick",
    ) -> bool:
        """Resolves whether EGGROLL neural reflex should run for `(skill, target_object)`."""
        if use_neural_reflex is False:
            return False
        if use_neural_reflex is True:
            return self._ensure_neural_brain_unlocked()
        if not self.neural_reflex_enabled:
            return False
        if not self._ensure_neural_brain_unlocked():
            return False
        meta = self._eggroll_meta or {}
        trained_skills = meta.get("skills")
        if isinstance(trained_skills, (list, tuple, set)) and len(trained_skills) > 0:
            skill_set = {str(s).strip().lower() for s in trained_skills}
        else:
            skill_set = {"pick"}
        if skill.strip().lower() not in skill_set and "*" not in skill_set and "all" not in skill_set:
            return False
        trained_objs = meta.get("objects")
        if isinstance(trained_objs, (list, tuple, set)) and len(trained_objs) > 0:
            obj_clean = self._last_spawn_choice.split(" (")[0].strip().lower()
            trained_set = {str(o).split(" (")[0].strip().lower() for o in trained_objs}
            if obj_clean not in trained_set and "*" not in trained_set and "all" not in trained_set:
                return False
        return True

    def _reflex_status_label_unlocked(self, brain_active: bool, use_neural_reflex: Optional[bool]) -> str:
        """Formats human-readable neural reflex badge for GUI status lines & diagnostics."""
        if brain_active:
            return "ON"
        if (use_neural_reflex is None) and self.neural_reflex_enabled and os.path.isfile(self.eggroll_ckpt_path):
            return "AUTO-OOD"
        return "OFF"

    def _log_hard_case_unlocked(
        self,
        skill: str,
        fail_reason: str,
        notes: str = "",
        aim_jitter_xy_m: Tuple[float, float] = (0.0, 0.0),
        aim_jitter_yaw_deg: float = 0.0,
        obj_pos_3d: Optional[Sequence[float]] = None,
        obj_quat_wxyz: Optional[Sequence[float]] = None,
    ) -> str:
        """Persists a compact HardCaseRecord JSON for failed Pick, Place, or Push episodes."""
        from evolution.replay_pool import HardCasePool, HardCaseRecord

        with self.sim.data_lock:
            _, actual_mass, actual_mu = self._object_summary_unlocked()
            live_pose = self._read_target_pose_unlocked()
            bid = int(self.sim.model.body(self.target_body_name).id)
            om_fr_3d = [
                float(self.sim.model.geom_friction[g, k])
                for g in [gid for gid in range(self.sim.model.ngeom) if int(self.sim.model.geom_bodyid[gid]) == bid][:1]
                for k in range(3)
            ]
            q_wxyz = self.sim.data.xquat[bid].tolist()

        pos_3d = (
            [float(v) for v in obj_pos_3d[:3]]
            if obj_pos_3d is not None
            else [float(live_pose["x"]), float(live_pose["y"]), float(live_pose["z"])]
        )
        quat_4d = [float(v) for v in obj_quat_wxyz[:4]] if obj_quat_wxyz is not None else [float(v) for v in q_wxyz]
        obj_clean = self._last_spawn_choice.split(" (")[0].strip()
        rec = HardCaseRecord.create(
            object_name=obj_clean,
            skill=str(skill),
            seed=int(self._last_spawn_seed),
            obj_pos_3d=pos_3d,
            obj_quat_wxyz=quat_4d,
            mass=float(actual_mass),
            friction_3d=om_fr_3d if len(om_fr_3d) == 3 else [float(actual_mu), 0.005, 0.0003],
            failure_reason=str(fail_reason),
            aim_jitter_xy_m=[float(aim_jitter_xy_m[0]), float(aim_jitter_xy_m[1])],
            aim_jitter_yaw_deg=float(aim_jitter_yaw_deg),
            notes=str(notes),
        )
        hc_logged_path = HardCasePool(root_dir=self.hard_cases_dir).log_case(rec)
        log_event(
            "studio.hardcase",
            "hard_case_logged",
            f"Saved HardCaseRecord ({skill}/{fail_reason}) -> {hc_logged_path}",
            level=logging.INFO,
            skill=str(skill),
            object_name=obj_clean,
            reason=str(fail_reason),
            path=hc_logged_path,
        )
        return hc_logged_path

    def _ensure_audit_maps_unlocked(self) -> None:
        if self.sim is None:
            return
        if self._sensor_layout is None:
            from evolution.tactile_engine import SensorLayout

            self._sensor_layout = SensorLayout.from_model(self.sim.model)
        if self._hand_geom_to_digit is None:
            from evolution.physics_audit import build_hand_geom_digit_map

            _, g2d = build_hand_geom_digit_map(self.sim.model)
            self._hand_geom_to_digit = g2d

    @staticmethod
    def _phase_id_for_label(label: str) -> int:
        low = (label or "").strip().lower()
        if "contact" in low and "feel" in low:
            return 2
        if "squeeze" in low or "close" in low:
            return 3
        if "descend" in low or "settle grasp" in low:
            return 1
        if "lift" in low:
            return 4
        if "hold" in low or low == "settle":
            return 5
        if "carry" in low:
            return 6
        if "lower" in low:
            return 7
        if "release" in low or "retreat" in low:
            return 8
        if "push" in low or "engage trailing" in low or "finish" in low:
            return 9
        return 0

    def set_neural_reflex_options(
        self,
        enabled: Optional[bool] = None,
        auto_log_hard_cases: Optional[bool] = None,
    ) -> Dict[str, object]:
        with self.lock:
            if enabled is not None:
                self.neural_reflex_enabled = bool(enabled)
                if self.neural_reflex_enabled:
                    self._ensure_neural_brain_unlocked()
            if auto_log_hard_cases is not None:
                self.auto_log_hard_cases = bool(auto_log_hard_cases)
            return self.get_neural_status()

    def reload_neural_checkpoint(self, path: Optional[str] = None) -> Dict[str, object]:
        with self.lock:
            if path is not None:
                self.eggroll_ckpt_path = str(path)
            self._eggroll_brain = None
            self._eggroll_meta = {}
            self._held_brain_ctx = None
            loaded = self._ensure_neural_brain_unlocked()
            if loaded:
                self.neural_reflex_enabled = True
            return self.get_neural_status()

    def get_neural_status(self) -> Dict[str, object]:
        from evolution.replay_pool import HardCasePool

        ckpt_exists = os.path.isfile(self.eggroll_ckpt_path)
        meta = self._eggroll_meta or {}
        if ckpt_exists and not meta and self._eggroll_brain is None:
            # Read lightweight metadata on demand only if requested explicitly or after load
            pass
        hc_count = len(HardCasePool(root_dir=self.hard_cases_dir).load_cases())
        return {
            "ckpt_exists": ckpt_exists,
            "loaded": self._eggroll_brain is not None,
            "enabled": bool(self.neural_reflex_enabled and ckpt_exists),
            "auto_log": bool(self.auto_log_hard_cases),
            "ckpt_path": self.eggroll_ckpt_path,
            "generation": meta.get("generation", "--"),
            "val_pass_rate": meta.get("val_pass_rate", None),
            "val_mean_fitness": meta.get("val_mean_fitness", None),
            "hard_case_count": hc_count,
            "trained_objects": list(meta.get("objects", [])),
            "trained_skills": list(meta.get("skills", ["pick"])),
        }

    def warm_warp_async(self) -> None:
        """Pre-warms Warp physics kernels on a daemon thread so first Analyze avoids JIT stall."""
        synth_ref = getattr(self, "synth", None)
        if synth_ref is None:
            return

        def _warm() -> None:
            try:
                synth_ref.warp_verifier._ensure_warp()
            except Exception as exc:
                log_exception("studio.warp", "WARP_PREWARM_FAILED", exc, level=logging.WARNING)

        threading.Thread(target=_warm, name="warp-prewarm", daemon=True).start()

    def _close_viewer(self) -> None:
        if self._viewer_ctx is not None:
            try:
                self._viewer_ctx.__exit__(None, None, None)
            except Exception:
                pass
            self._viewer_ctx = None
            self._viewer = None

    def close(self) -> None:
        with self.lock:
            with self._render_gate:
                self._close_viewer()
                if self.renderer is not None:
                    self.renderer.close()
                    self.renderer = None
                if getattr(self, "synth", None) is not None:
                    self.synth.close()
                    self.synth = None
                if self.sim is not None:
                    self.sim.close()
                    self.sim = None

    def _subtree_bodies_and_geoms(self, body_name: str) -> Tuple[List[int], List[int]]:
        model = self.sim.model
        root_bid = int(model.body(body_name).id)
        body_ids = [root_bid]
        changed = True
        while changed:
            changed = False
            for b in range(1, model.nbody):
                if b not in body_ids and int(model.body_parentid[b]) in body_ids:
                    body_ids.append(b)
                    changed = True
        geom_ids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in body_ids]
        return body_ids, geom_ids

    @staticmethod
    def _build_procedural_object(gen: ProceduralObjectGenerator, choice: str, name: str = "target_item") -> GeneratedObject:
        dispatch = {
            "dumbbell": lambda: gen.generate_dumbbell(name),
            "pen (thin lying)": lambda: gen.generate_pen(name),
            "mug": lambda: gen.generate_mug(name),
            "bottle": lambda: gen.generate_bottle(name),
            "t_tool": lambda: gen.generate_tool_tshape(name),
            "box_small": lambda: gen.generate_box(name, size_scale="small"),
            "box_medium": lambda: gen.generate_box(name, size_scale="medium"),
            "box_flat": lambda: gen.generate_box(name, size_scale="flat"),
            "cylinder_slender": lambda: gen.generate_cylinder(name, size_scale="slender"),
            "cylinder_can": lambda: gen.generate_cylinder(name, size_scale="can"),
            "cylinder_disk": lambda: gen.generate_cylinder(name, size_scale="disk"),
            "sphere_small": lambda: gen.generate_sphere(name, size_scale="small"),
            "sphere_medium": lambda: gen.generate_sphere(name, size_scale="medium"),
            "sphere_large": lambda: gen.generate_sphere(name, size_scale="large"),
            "capsule": lambda: gen.generate_capsule(name),
        }
        if choice in dispatch:
            return dispatch[choice]()
        return gen.sample_random_object(name)

    def _build_mesh_scene_xml(self, target_mesh: str, num_clutter: int, seed: int) -> str:
        """Uses scene's native `soda_can` or `chips_packet` mesh and optionally adds procedural clutter."""
        root = ET.fromstring(self._base_xml)
        worldbody = root.find("worldbody")
        other_mesh = "chips_packet" if target_mesh == "soda_can" else "soda_can"
        for b in list(worldbody.findall("body")):
            bname = b.get("name", "")
            if bname in ("cereal_box", "juice_pack") or bname == other_mesh:
                worldbody.remove(b)

        asset_el = root.find("asset")
        if asset_el is not None:
            drop_prefixes = ("tex_cereal", "mat_cereal", "mesh_cereal", "tex_juice", "mat_juice", "mesh_juice")
            other_drop = (
                ("tex_chips", "mat_chips", "mesh_chips")
                if target_mesh == "soda_can"
                else ("tex_soda", "mat_soda", "mesh_soda")
            )
            drop_names = set(drop_prefixes + other_drop)
            for ch in list(asset_el):
                if ch.get("name", "") in drop_names:
                    asset_el.remove(ch)

        if int(num_clutter) > 0:
            gen = ProceduralObjectGenerator(rng_seed=int(seed) + 13, wide_physics=True)
            for idx in range(int(num_clutter)):
                c_obj = gen.sample_random_object(f"clutter_item_{idx + 1}")
                c_el = ET.fromstring(c_obj.xml_string.strip())
                cy = 0.16 if idx % 2 == 0 else -0.17
                cx = 0.27 - 0.04 * (idx // 2)
                c_el.set("pos", f"{cx:.4f} {cy:.4f} {self.table_z + float(c_obj.bounding_box[2]) + 0.002:.4f}")
                worldbody.append(c_el)
        return ET.tostring(root, encoding="unicode")

    @staticmethod
    def resolve_pose_preset(
        preset: str,
        roll_deg: float,
        pitch_deg: float,
        yaw_deg: float,
        seed: int = 0,
    ) -> Tuple[float, float, float]:
        if preset.startswith("Upright"):
            return 0.0, 0.0, float(yaw_deg)
        if preset.startswith("Lying Sideways X"):
            return 90.0, 0.0, float(yaw_deg)
        if preset.startswith("Lying Sideways Y"):
            return 0.0, 90.0, float(yaw_deg)
        if preset.startswith("Tilted"):
            return 35.0, 25.0, float(yaw_deg)
        if preset == "Random 3D":
            rng = np.random.default_rng(int(seed) + int(time.time() * 1000) % 100000)
            yaw = float(round(rng.uniform(-180.0, 180.0), 1))
            mode = float(rng.random())
            if mode < 0.35:
                return 0.0, 0.0, yaw
            if mode < 0.68:
                return float(rng.choice([-90.0, 90.0])), 0.0, yaw
            return 0.0, float(rng.choice([-90.0, 90.0])), yaw
        return float(roll_deg), float(pitch_deg), float(yaw_deg)

    def _support_z_at_xy(self, x: float, y: float) -> float:
        """Returns expected horizontal support plane Z at world (x, y) (bin floor, workbench top, or floor)."""
        if BIN_X_RANGE[0] <= x <= BIN_X_RANGE[1] and BIN_Y_RANGE[0] <= y <= BIN_Y_RANGE[1]:
            return float(BIN_FLOOR_Z)
        if WORKBENCH_X_MIN <= x <= WORKBENCH_X_MAX and WORKBENCH_Y_MIN <= y <= WORKBENCH_Y_MAX:
            return float(self.table_z)
        return -0.75

    def _build_usdcraft_scene_xml(
        self,
        entry: CatalogEntry,
        num_clutter: int,
        seed: int,
        obj_x: float,
        obj_y: float,
        yaw_deg: float,
    ) -> str:
        """Composes franka_shadow_scene.xml with a compiled USDCraft asset (+ optional clutter)."""
        with open(entry.snippet_json, "r", encoding="utf-8") as f:
            sn = json.load(f)

        root = ET.fromstring(self._base_xml)
        body_xml = str(sn["body_xml"])
        if entry.is_deformable or "<elasticity" in body_xml:
            opt = root.find("option")
            if opt is not None:
                opt.attrib["integrator"] = "discrete"

        wb = root.find("worldbody")
        assert wb is not None
        for rem in ("soda_can", "chips_packet", "cereal_box", "juice_pack"):
            for el in list(wb):
                if el.attrib.get("name") == rem:
                    wb.remove(el)

        asset_el = root.find("asset")
        if asset_el is None:
            asset_el = ET.SubElement(root, "asset")
        else:
            default_asset_names = {
                "tex_chips", "mat_chips", "mesh_chips",
                "tex_soda", "mat_soda", "mesh_soda",
                "tex_cereal", "mat_cereal", "mesh_cereal",
                "tex_juice", "mat_juice", "mesh_juice",
            }
            for ch in list(asset_el):
                if ch.attrib.get("name", "") in default_asset_names or ch.attrib.get("file", "").startswith("3d_models/"):
                    asset_el.remove(ch)
        asset_xml = str(sn.get("asset_xml", "")).strip()
        if asset_xml:
            wrapper = ET.fromstring(f"<asset_wrapper>{asset_xml}</asset_wrapper>")
            for ch in list(wrapper):
                fpath = ch.attrib.get("file", "")
                if fpath and not os.path.isabs(fpath):
                    ch.attrib["file"] = os.path.abspath(os.path.join(entry.asset_dir, fpath))
                asset_el.append(ch)

        body_el = ET.fromstring(body_xml)
        if entry.is_deformable:
            p = [float(x) for x in body_el.attrib.get("pos", "0 0 0").split()]
            body_el.attrib["pos"] = f"{p[0] + float(obj_x):.5f} {p[1] + float(obj_y):.5f} {p[2] + self.table_z:.5f}"
            body_el.attrib["euler"] = f"0 0 {float(yaw_deg):.2f}"
        wb.append(body_el)

        if int(num_clutter) > 0:
            rng = np.random.default_rng(int(seed) + 91)
            colors = ["0.78 0.28 0.24 1", "0.24 0.56 0.80 1", "0.28 0.72 0.38 1", "0.85 0.65 0.22 1"]
            placed: List[Tuple[float, float]] = [(float(obj_x), float(obj_y))]
            for ci in range(int(num_clutter)):
                cx, cy = float(obj_x) + 0.19, float(obj_y) + (0.18 if ci % 2 == 0 else -0.18)
                for _ in range(30):
                    cand_x = float(rng.uniform(0.10, min(WORKBENCH_X_MAX - 0.35, 0.45)))
                    cand_y = float(rng.uniform(max(WORKBENCH_Y_MIN + 0.25, -0.35), min(WORKBENCH_Y_MAX - 0.25, 0.35)))
                    if all(math.hypot(cand_x - px, cand_y - py) >= 0.16 for px, py in placed):
                        cx, cy = cand_x, cand_y
                        break
                placed.append((cx, cy))
                sx, sy, sz = float(rng.uniform(0.022, 0.032)), float(rng.uniform(0.022, 0.032)), float(rng.uniform(0.026, 0.042))
                cz = self.table_z + sz + 0.002
                c_xml = (
                    f'<body name="clutter_item_{ci}" pos="{cx:.4f} {cy:.4f} {cz:.4f}">'
                    f'<freejoint name="clutter_free_{ci}"/>'
                    f'<geom name="clutter_geom_{ci}" type="box" size="{sx:.4f} {sy:.4f} {sz:.4f}" '
                    f'mass="0.14" friction="0.72 0.005 0.0005" rgba="{colors[ci % len(colors)]}"/>'
                    f"</body>"
                )
                wb.append(ET.fromstring(c_xml))

        return ET.tostring(root, encoding="unicode")

    def _target_flex_info_unlocked(
        self,
        body_name: Optional[str] = None,
    ) -> Optional[Tuple[int, slice, Set[int]]]:
        """Returns `(flex_id, vert_slice, vert_body_ids)` if target body hosts a `<flexcomp>`."""
        if self.sim is None or int(self.sim.model.nflex) <= 0:
            return None
        model = self.sim.model
        bname = self.target_body_name if body_name is None else body_name
        bid = int(model.body(bname).id)
        if int(model.body_jntadr[bid]) >= 0:
            return None
        for fi in range(int(model.nflex)):
            va = int(model.flex_vertadr[fi])
            vn = int(model.flex_vertnum[fi])
            if vn <= 0:
                continue
            vbs = [int(vb) for vb in model.flex_vertbodyid[va : va + vn]]
            if any(int(model.body_parentid[vb]) == bid for vb in vbs) or int(model.nflex) == 1:
                return fi, slice(va, va + vn), set(vbs)
        return None

    def _target_world_pos_unlocked(self, data_ref: Optional[mujoco.MjData] = None) -> np.ndarray:
        """Returns live target world center position, averaging flex vertices for `<flexcomp>` targets."""
        model = self.sim.model
        data = self.sim.data if data_ref is None else data_ref
        flex_info = self._target_flex_info_unlocked()
        if flex_info is not None:
            _, v_slice, _ = flex_info
            return np.mean(data.flexvert_xpos[v_slice], axis=0).astype(np.float64)
        bid = int(model.body(self.target_body_name).id)
        return data.xpos[bid].copy()

    def _audit_flex_contact_opposition_unlocked(self, flex_id: int) -> SimpleNamespace:
        """Evaluates 2-sided Shadow Hand contact opposition against `<flexcomp>` flex contacts."""
        self._ensure_audit_maps_unlocked()
        model, data = self.sim.model, self.sim.data
        g2d = self._hand_geom_to_digit
        flex_info = self._target_flex_info_unlocked()
        vert_body_ids = flex_info[2] if flex_info is not None else set()

        def _digit_of(gid: int) -> int:
            if gid < 0 or g2d is None:
                return -1
            if isinstance(g2d, np.ndarray):
                return int(g2d[gid]) if gid < len(g2d) else -1
            return int(g2d.get(gid, -1))

        digit_names = ("thumb", "index", "middle", "ring", "little", "palm")
        digit_forces = np.zeros(6, dtype=np.float64)
        digit_nrm = np.zeros((6, 3), dtype=np.float64)
        cf = np.zeros(6, dtype=np.float64)
        for k in range(int(data.ncon)):
            c = data.contact[k]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            f1, f2 = int(c.flex[0]), int(c.flex[1])
            d1 = _digit_of(g1)
            d2 = _digit_of(g2)
            t1 = (f1 == flex_id) or (g1 >= 0 and int(model.geom_bodyid[g1]) in vert_body_ids)
            t2 = (f2 == flex_id) or (g2 >= 0 and int(model.geom_bodyid[g2]) in vert_body_ids)
            if d1 >= 0 and t2:
                d_id, sign_in = d1, 1.0
            elif d2 >= 0 and t1:
                d_id, sign_in = d2, -1.0
            else:
                continue
            mujoco.mj_contactForce(model, data, k, cf)
            fn = max(0.0, float(cf[0]))
            if fn <= 0.0:
                continue
            n_in = sign_in * np.asarray(c.frame[0:3], dtype=np.float64)
            n_len = float(np.linalg.norm(n_in))
            if n_len > 1e-8:
                digit_forces[d_id] += fn
                digit_nrm[d_id] += fn * (n_in / n_len)

        active = [i for i in range(6) if digit_forces[i] >= 0.05]
        opp_deg = 0.0
        best_bal = 0.0
        two_sided = False
        for i_idx in range(len(active)):
            di = active[i_idx]
            ni = digit_nrm[di] / max(float(np.linalg.norm(digit_nrm[di])), 1e-9)
            for j_idx in range(i_idx + 1, len(active)):
                dj = active[j_idx]
                nj = digit_nrm[dj] / max(float(np.linalg.norm(digit_nrm[dj])), 1e-9)
                dot_ij = float(np.clip(np.dot(ni, nj), -1.0, 1.0))
                ang = float(math.degrees(math.acos(dot_ij)))
                opp_deg = max(opp_deg, ang)
                if ang >= 110.0:
                    two_sided = True
                    f_min = min(float(digit_forces[di]), float(digit_forces[dj]))
                    f_max = max(float(digit_forces[di]), float(digit_forces[dj]), 1e-9)
                    best_bal = max(best_bal, f_min / f_max)
        return SimpleNamespace(
            is_two_sided=bool(two_sided),
            opposition_angle_deg=float(opp_deg),
            force_balance_ratio=float(best_bal),
            total_contact_force_N=float(np.sum(digit_forces)),
            active_digit_names=[digit_names[i] for i in active],
        )

    def _free_joint_bodies_unlocked(self) -> List[Tuple[int, str, int, int]]:
        """Returns (body_id, body_name, qpos_adr, dof_adr) for every free-joint object in the scene."""
        model = self.sim.model
        free_type = int(mujoco.mjtJoint.mjJNT_FREE)
        out: List[Tuple[int, str, int, int]] = []
        for bid in range(1, model.nbody):
            jadr = int(model.body_jntadr[bid])
            if jadr >= 0 and int(model.jnt_type[jadr]) == free_type:
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
                out.append((bid, bname, int(model.jnt_qposadr[jadr]), int(model.jnt_dofadr[jadr])))
        return out

    def _subtree_body_set_unlocked(self, root_bid: int) -> set:
        model = self.sim.model
        body_ids = {int(root_bid)}
        changed = True
        while changed:
            changed = False
            for b in range(1, model.nbody):
                if b not in body_ids and int(model.body_parentid[b]) in body_ids:
                    body_ids.add(b)
                    changed = True
        return body_ids

    def _body_has_contact_unlocked(
        self,
        body_id: int,
        other_body_ids: Optional[set] = None,
        exclude_body_ids: Optional[set] = None,
    ) -> bool:
        """Checks whether `body_id` (or its subtree) is actively contacting a qualifying body."""
        model, data = self.sim.model, self.sim.data
        subtree = self._subtree_body_set_unlocked(body_id)
        flex_info = self._target_flex_info_unlocked()
        if flex_info is not None and int(model.body(self.target_body_name).id) == int(body_id):
            subtree = subtree | flex_info[2]
        for ci in range(int(data.ncon)):
            con = data.contact[ci]
            if float(con.dist) > 0.004:
                continue
            b1 = contact_side_body(model, con, 0)
            b2 = contact_side_body(model, con, 1)
            if b1 in subtree and b2 not in subtree:
                other = b2
            elif b2 in subtree and b1 not in subtree:
                other = b1
            else:
                continue
            if exclude_body_ids is not None and other in exclude_body_ids:
                continue
            if other_body_ids is not None and other not in other_body_ids:
                continue
            return True
        return False

    def _snap_free_body_to_surface_unlocked(self, body_name: str, extra_clearance: float = 0.001) -> None:
        """Shifts a free-joint body vertically so its rotated world AABB base sits cleanly on the support plane."""
        model, data = self.sim.model, self.sim.data
        bid = int(model.body(body_name).id)
        jadr = int(model.body_jntadr[bid])
        if jadr < 0 or int(model.jnt_type[jadr]) != int(mujoco.mjtJoint.mjJNT_FREE):
            return
        qadr = int(model.jnt_qposadr[jadr])
        dadr = int(model.jnt_dofadr[jadr])
        mujoco.mj_forward(model, data)
        om = ObjectPhysicsModel.from_mujoco(model, data, body_name, table_z=self.table_z)
        support_z = self._support_z_at_xy(float(om.com_world[0]), float(om.com_world[1]))
        dz = support_z + float(extra_clearance) - float(om.aabb_min[2])
        data.qpos[qadr + 2] = float(data.qpos[qadr + 2]) + dz
        data.qvel[dadr : dadr + 6] = 0.0
        mujoco.mj_forward(model, data)

    def _all_free_bodies_grounded_and_settled_unlocked(
        self,
        lin_tol: float = 0.010,
        ang_tol: float = 0.08,
        gap_tol: float = 0.005,
    ) -> bool:
        """True only when every free-joint object is both resting against support and kinetically settled."""
        model, data = self.sim.model, self.sim.data
        robot_ids = self.synth.robot_body_ids
        for bid, bname, _, dadr in self._free_joint_bodies_unlocked():
            lin_v = float(np.linalg.norm(data.qvel[dadr : dadr + 3]))
            ang_v = float(np.linalg.norm(data.qvel[dadr + 3 : dadr + 6]))
            if lin_v > lin_tol or ang_v > ang_tol:
                return False
            if self._body_has_contact_unlocked(bid, exclude_body_ids=robot_ids):
                continue
            om = ObjectPhysicsModel.from_mujoco(model, data, bname, table_z=self.table_z)
            support_z = self._support_z_at_xy(float(om.com_world[0]), float(om.com_world[1]))
            if float(om.aabb_min[2]) > support_z + gap_tol:
                return False
        return True

    def _settle_all_free_bodies_unlocked(
        self,
        max_steps: int = 450,
        min_steps: int = 30,
        keep_robot_home: bool = True,
        preserve_head_gaze: bool = False,
    ) -> None:
        """Runs physics under gravity until all free objects are grounded and settled (with snap fallback)."""
        model, data = self.sim.model, self.sim.data
        start_arm = self.synth.planner.FRANKA_HOME.copy()
        saved_head_ctrl = (
            data.ctrl[self.sim.head_actuator_ids].copy()
            if (preserve_head_gaze and getattr(self.sim, "has_head_gimbal", False))
            else None
        )
        if keep_robot_home:
            self._reset_robot_only(preserve_head_gaze=preserve_head_gaze)

        for step_i in range(1, max(int(max_steps), int(min_steps), 1) + 1):
            if keep_robot_home:
                data.ctrl[self.sim.arm_actuator_ids] = start_arm
                data.ctrl[self.sim.hand_actuator_ids] = _HAND_OPEN_WRAP
                if saved_head_ctrl is not None:
                    data.ctrl[self.sim.head_actuator_ids] = saved_head_ctrl
            mujoco.mj_step(model, data)
            if step_i >= min_steps and (step_i % 15 == 0):
                if self._all_free_bodies_grounded_and_settled_unlocked():
                    break

        # Fallback: if any free body is still ungrounded after max_steps (e.g. dropped from high up), snap & re-settle
        robot_ids = self.synth.robot_body_ids
        snapped_any = False
        snapped_bodies: List[str] = []
        for bid, bname, _, _ in self._free_joint_bodies_unlocked():
            if not self._body_has_contact_unlocked(bid, exclude_body_ids=robot_ids):
                om = ObjectPhysicsModel.from_mujoco(model, data, bname, table_z=self.table_z)
                support_z = self._support_z_at_xy(float(om.com_world[0]), float(om.com_world[1]))
                if float(om.aabb_min[2]) > support_z + 0.006:
                    self._snap_free_body_to_surface_unlocked(bname, extra_clearance=0.001)
                    snapped_any = True
                    snapped_bodies.append(bname)

        if snapped_any:
            log_anomaly(
                "studio.settle",
                "SETTLE_SNAP_FALLBACK",
                f"Used vertical snap fallback to ground floating bodies: {snapped_bodies}",
                severity="WARNING",
                bodies=snapped_bodies,
            )
            for step_i in range(1, 151):
                if keep_robot_home:
                    data.ctrl[self.sim.arm_actuator_ids] = start_arm
                    data.ctrl[self.sim.hand_actuator_ids] = _HAND_OPEN_WRAP
                    if saved_head_ctrl is not None:
                        data.ctrl[self.sim.head_actuator_ids] = saved_head_ctrl
                mujoco.mj_step(model, data)
                if step_i >= 20 and (step_i % 15 == 0):
                    if self._all_free_bodies_grounded_and_settled_unlocked():
                        break

        if not self._all_free_bodies_grounded_and_settled_unlocked(lin_tol=0.025, ang_tol=0.15, gap_tol=0.008):
            log_anomaly(
                "studio.settle",
                "SETTLE_UNSETTLED_RESIDUAL",
                "Some free bodies still had residual velocity or gap after settle pass",
                severity="WARNING",
                rate_limit_key="settle_residual",
                min_interval_s=2.0,
            )

        for _, _, _, dadr in self._free_joint_bodies_unlocked():
            if float(np.linalg.norm(data.qvel[dadr : dadr + 3])) <= 0.025:
                data.qvel[dadr : dadr + 6] = 0.0
        if keep_robot_home:
            self._reset_robot_only(preserve_head_gaze=preserve_head_gaze)
        else:
            mujoco.mj_forward(model, data)

    def _reset_robot_only(self, preserve_head_gaze: bool = False) -> None:
        start_arm = self.synth.planner.FRANKA_HOME.copy()
        self.sim.data.qpos[self.sim.arm_joint_ids] = start_arm
        self.sim.data.ctrl[self.sim.arm_actuator_ids] = start_arm
        self.sim.data.qvel[self.sim.arm_joint_ids] = 0.0
        if len(self.synth.hand_qpos_idx) > 0:
            self.sim.data.qpos[self.synth.hand_qpos_idx] = 0.0
            self.sim.data.qvel[self.synth.hand_dof_idx] = 0.0
            apply_hand_18d_to_qpos(self.sim.model, self.sim.data, _HAND_OPEN_WRAP)
        self.sim.data.ctrl[self.sim.hand_actuator_ids] = _HAND_OPEN_WRAP
        if getattr(self.sim, "has_head_gimbal", False):
            if preserve_head_gaze:
                self.sim.data.qvel[self.sim.head_joint_dof_ids] = 0.0
                q_head = self.sim.data.qpos[self.sim.head_joint_ids].copy()
                self.sim.data.ctrl[self.sim.head_actuator_ids] = q_head
                self.head_controller.reset(q_head)
            else:
                self.sim.data.qpos[self.sim.head_joint_ids] = 0.0
                self.sim.data.qvel[self.sim.head_joint_dof_ids] = 0.0
                self.sim.data.ctrl[self.sim.head_actuator_ids] = 0.0
                self.head_controller.reset(np.zeros(3, dtype=np.float32))
        mujoco.mj_forward(self.sim.model, self.sim.data)

    def _reset_robot_and_settle_unlocked(self, preserve_head_gaze: bool = False) -> None:
        """Resets robot to home and settles any dropped/held objects onto their support surfaces."""
        self._scene_gen += 1
        self._preview_sdf_cache = None
        self._last_preview_q_arm = None
        self._settle_all_free_bodies_unlocked(
            max_steps=450,
            min_steps=30,
            keep_robot_home=True,
            preserve_head_gaze=preserve_head_gaze,
        )

    def _apply_pose_and_physics_unlocked(
        self,
        obj_x: float,
        obj_y: float,
        roll_deg: float,
        pitch_deg: float,
        yaw_deg: float,
        override_physics: bool,
        mass_kg: float,
        friction_mu: float,
        settle_steps: int = 450,
    ) -> Tuple[float, float, float]:
        model, data = self.sim.model, self.sim.data
        flex_info = self._target_flex_info_unlocked()
        if override_physics:
            if flex_info is not None:
                fi, _, flex_bids = flex_info
                cur_mass = sum(float(model.body_mass[b]) for b in flex_bids)
                if cur_mass > 1e-6:
                    ratio = max(0.03, float(mass_kg)) / cur_mass
                    for b in flex_bids:
                        model.body_mass[b] *= ratio
                        model.body_inertia[b] *= ratio
                if hasattr(model, "flex_friction"):
                    model.flex_friction[fi, 0] = max(0.05, float(friction_mu))
                mujoco.mj_setConst(model, data)
            else:
                body_ids, geom_ids = self._subtree_bodies_and_geoms(self.target_body_name)
                cur_mass = sum(float(model.body_mass[b]) for b in body_ids)
                if cur_mass > 1e-6:
                    ratio = max(0.02, float(mass_kg)) / cur_mass
                    for b in body_ids:
                        model.body_mass[b] *= ratio
                        model.body_inertia[b] *= ratio
                for g in geom_ids:
                    model.geom_friction[g, 0] = max(0.05, float(friction_mu))
                mujoco.mj_setConst(model, data)

        bid = int(model.body(self.target_body_name).id)
        jadr = int(model.body_jntadr[bid])
        if jadr >= 0 and int(model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE):
            qadr = int(model.jnt_qposadr[jadr])
            dadr = int(model.jnt_dofadr[jadr])
            q_xyzw = Rotation.from_euler("xyz", [roll_deg, pitch_deg, yaw_deg], degrees=True).as_quat()
            mj_quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
            data.qpos[qadr : qadr + 3] = [float(obj_x), float(obj_y), 0.28]
            data.qpos[qadr + 3 : qadr + 7] = mj_quat
            data.qvel[dadr : dadr + 6] = 0.0
            mujoco.mj_forward(model, data)
            self._snap_free_body_to_surface_unlocked(self.target_body_name, extra_clearance=0.001)
        elif flex_info is not None:
            mujoco.mj_forward(model, data)
            cur_xy = np.mean(data.flexvert_xpos[flex_info[1], :2], axis=0)
            delta_w = np.array([float(obj_x) - float(cur_xy[0]), float(obj_y) - float(cur_xy[1]), 0.0], dtype=np.float64)
            if math.hypot(delta_w[0], delta_w[1]) > 1e-4:
                slide_t = int(mujoco.mjtJoint.mjJNT_SLIDE)
                for vb in flex_info[2]:
                    vj0 = int(model.body_jntadr[vb])
                    vjn = int(model.body_jntnum[vb])
                    R_vb = data.xmat[vb].reshape(3, 3)
                    for vj in range(vj0, vj0 + vjn):
                        if int(model.jnt_type[vj]) == slide_t:
                            ax_w = R_vb @ model.jnt_axis[vj]
                            data.qpos[int(model.jnt_qposadr[vj])] += float(np.dot(delta_w, ax_w))
                            data.qvel[int(model.jnt_dofadr[vj])] = 0.0
                mujoco.mj_forward(model, data)

        # Snap any other free body (clutter) that spawned above or intersecting its support plane
        for _, other_name, _, _ in self._free_joint_bodies_unlocked():
            if other_name == self.target_body_name:
                continue
            om_other = ObjectPhysicsModel.from_mujoco(model, data, other_name, table_z=self.table_z)
            sup_z = self._support_z_at_xy(float(om_other.com_world[0]), float(om_other.com_world[1]))
            if float(om_other.aabb_min[2]) > sup_z + 0.003 or float(om_other.aabb_min[2]) < sup_z - 0.002:
                self._snap_free_body_to_surface_unlocked(other_name, extra_clearance=0.001)

        self._settle_all_free_bodies_unlocked(
            max_steps=max(450, int(settle_steps)),
            min_steps=max(30, min(60, int(settle_steps))),
            keep_robot_home=True,
        )
        self.ranked_plans = []
        self._planned_obj_pos = None
        self._planned_obj_quat = None
        self.last_held_hand_q = None
        self.last_held_hand_pre_q = None
        self._held_brain_ctx = None

        if jadr >= 0 and int(model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE):
            qadr = int(model.jnt_qposadr[jadr])
            mq = data.qpos[qadr + 3 : qadr + 7]
            settled_rpy = Rotation.from_quat([mq[1], mq[2], mq[3], mq[0]]).as_euler("xyz", degrees=True)
            return float(round(settled_rpy[0], 1)), float(round(settled_rpy[1], 1)), float(round(settled_rpy[2], 1))
        return float(roll_deg), float(pitch_deg), float(yaw_deg)

    def _read_target_pose_unlocked(self) -> Dict[str, object]:
        """Reads the target object's exact live 6-DoF world pose, velocity, and contact support flags."""
        model, data = self.sim.model, self.sim.data
        bid = int(model.body(self.target_body_name).id)
        pos = self._target_world_pos_unlocked(data)
        quat = data.xquat[bid].copy()  # [w, x, y, z]
        rpy = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler("xyz", degrees=True)

        lin_v = 0.0
        jadr = int(model.body_jntadr[bid])
        flex_info = self._target_flex_info_unlocked()
        if jadr >= 0 and int(model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE):
            dadr = int(model.jnt_dofadr[jadr])
            lin_v = float(np.linalg.norm(data.qvel[dadr : dadr + 3]))
        elif flex_info is not None and flex_info[2]:
            vb_list = list(flex_info[2])
            lin_v = float(np.mean(np.linalg.norm(data.cvel[vb_list, 3:6], axis=1)))

        held_in_hand = self._body_has_contact_unlocked(bid, other_body_ids=self.synth.hand_body_ids)
        grounded = self._body_has_contact_unlocked(bid, exclude_body_ids=self.synth.robot_body_ids)
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        on_table = bool(
            0.02 <= px <= (WORKBENCH_X_MAX - 0.05)
            and (WORKBENCH_Y_MIN + 0.05) <= py <= (WORKBENCH_Y_MAX - 0.05)
            and pz >= (self.table_z - 0.02)
        )
        in_bin = bool(BIN_X_RANGE[0] <= px <= BIN_X_RANGE[1] and BIN_Y_RANGE[0] <= py <= BIN_Y_RANGE[1] and pz >= -0.075)
        return {
            "pos": pos,
            "quat": quat,
            "x": px,
            "y": py,
            "z": pz,
            "roll_deg": round(float(rpy[0]), 1),
            "pitch_deg": round(float(rpy[1]), 1),
            "yaw_deg": round(float(rpy[2]), 1),
            "speed": lin_v,
            "held_in_hand": bool(held_in_hand),
            "grounded": bool(grounded),
            "on_table": on_table,
            "in_bin": in_bin,
        }

    def _pose_delta_from_plan_unlocked(self) -> Tuple[float, float]:
        """Returns (position_drift_m, geodesic_rotation_drift_deg) relative to `_planned_obj_pos/_quat`."""
        if self._planned_obj_pos is None or self._planned_obj_quat is None:
            return float("inf"), float("inf")
        bid = int(self.sim.model.body(self.target_body_name).id)
        pos_now = self._target_world_pos_unlocked()
        pos_err_m = float(np.linalg.norm(pos_now - self._planned_obj_pos))
        if self._target_flex_info_unlocked() is not None:
            return pos_err_m, 0.0
        quat_now = self.sim.data.xquat[bid]
        dot_q = min(1.0, abs(float(np.dot(quat_now, self._planned_obj_quat))))
        rot_err_deg = float(math.degrees(2.0 * math.acos(dot_q)))
        return pos_err_m, rot_err_deg

    def get_live_target_pose(self) -> Dict[str, object]:
        """Thread-safe non-blocking reader of the target body's real-time 6-DoF pose."""
        with self._render_gate:
            if self.sim is None or self.synth is None:
                return {
                    "pos": np.zeros(3),
                    "quat": np.array([1.0, 0.0, 0.0, 0.0]),
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "roll_deg": 0.0,
                    "pitch_deg": 0.0,
                    "yaw_deg": 0.0,
                    "speed": 0.0,
                    "held_in_hand": False,
                    "grounded": False,
                    "on_table": False,
                    "in_bin": False,
                }
            with self.sim.data_lock:
                return self._read_target_pose_unlocked()

    def get_live_target_summary(self) -> Tuple[str, float, float, Dict[str, object]]:
        """Thread-safe reader of summary text, mass, friction, and live 6-DoF pose."""
        with self._render_gate:
            if self.sim is None or self.synth is None:
                return "", 0.0, 0.0, self.get_live_target_pose()
            with self.sim.data_lock:
                summary, actual_mass, mu_mean = self._object_summary_unlocked()
                pose = self._read_target_pose_unlocked()
                return summary, actual_mass, mu_mean, pose

    def _render_triplet_unlocked(self, mj_data: Optional[mujoco.MjData] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        data_ref = self.sim.data if mj_data is None else mj_data
        overlay = self._get_overlay_for_data_unlocked(data_ref)
        ov = self.renderer.render(data_ref, cam=self.overview_cam, scene_option=self.vis_option, overlay_scene=overlay)
        hd = self.renderer.render(data_ref, cam="head_camera", scene_option=self.vis_option)
        wr = self.renderer.render(data_ref, cam="wrist_camera", scene_option=self.vis_option)
        return ov, hd, wr

    def _object_summary_unlocked(self) -> Tuple[str, float, float]:
        om = ObjectPhysicsModel.from_mujoco(self.sim.model, self.sim.data, self.target_body_name, table_z=self.table_z)
        mu_mean = float(np.mean(om.surface_mu))
        dims = (om.aabb_max - om.aabb_min) * 100.0
        part_list = ", ".join(p.geom_name.replace(f"{self.target_body_name}_", "") for p in om.sub_parts)
        summary = (
            f"**Active Target:** `{self.target_shape_label}` (`{self.target_body_name}`) | "
            f"**Mass:** `{om.mass:.3f} kg` | **Friction:** `mu={mu_mean:.2f}`\n"
            f"**Size (LxWxH):** `{dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f} cm` | "
            f"**CoM:** `[{om.com_world[0]:.3f}, {om.com_world[1]:.3f}, {om.com_world[2]:.3f}]` | "
            f"**Sub-Parts:** `{part_list}`"
        )
        return summary, float(om.mass), mu_mean

    def spawn_scene(
        self,
        shape_choice: str = "dumbbell",
        seed: int = 42,
        num_clutter: int = 1,
        override_physics: bool = False,
        mass_kg: float = 0.20,
        friction_mu: float = 0.70,
        obj_x: float = 0.23,
        obj_y: float = 0.00,
        pose_preset: str = "Upright (0, 0, yaw)",
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 25.0,
    ) -> Dict[str, object]:
        """Spawns a fresh procedural or mesh scene, applies pose & physics, and returns initial views + info."""
        with self.lock:
            self.preview_active = False
            self.replay_active = False
            self._last_spawn_choice = str(shape_choice)
            self._last_spawn_seed = int(seed)
            self._sensor_layout = None
            self._hand_geom_to_digit = None
            self._held_brain_ctx = None
            self.last_held_hand_q = None
            self.last_held_hand_pre_q = None
            r_deg, p_deg, y_deg = self.resolve_pose_preset(pose_preset, roll_deg, pitch_deg, yaw_deg, seed=seed)
            self._active_usdcraft_entry = None
            _base_dir = os.path.dirname(os.path.abspath(self.base_xml_path))
            _soda_ok = os.path.isfile(os.path.join(_base_dir, "3d_models", "soda_can", "soda_can_v2.obj"))
            _chips_ok = os.path.isfile(os.path.join(_base_dir, "3d_models", "Chips_packet", "10874_Chips_v1_L3.obj"))
            if shape_choice.startswith("soda_can") and _soda_ok:
                self.target_body_name = "soda_can"
                self.target_shape_label = "soda_can (mesh)"
                xml_str = self._build_mesh_scene_xml("soda_can", num_clutter, seed)
            elif shape_choice.startswith("chips_packet") and _chips_ok:
                self.target_body_name = "chips_packet"
                self.target_shape_label = "chips_packet (mesh)"
                xml_str = self._build_mesh_scene_xml("chips_packet", num_clutter, seed)
            elif shape_choice.startswith("usdcraft:"):
                entry = _resolve_usdcraft_entry(shape_choice)
                if entry is None:
                    raise ValueError(f"USDCraft asset not found in catalog: {shape_choice}")
                self._active_usdcraft_entry = entry
                self.target_body_name = "target_item"
                self.target_shape_label = f"{entry.category} ({entry.physics_type})"
                xml_str = self._build_usdcraft_scene_xml(entry, num_clutter, seed, obj_x, obj_y, y_deg)
            else:
                fallback_choice = (
                    "cylinder_can"
                    if shape_choice.startswith("soda_can")
                    else ("box_flat" if shape_choice.startswith("chips_packet") else shape_choice)
                )
                gen = ProceduralObjectGenerator(rng_seed=int(seed), wide_physics=True)
                target_obj = self._build_procedural_object(gen, fallback_choice, name="target_item")
                inj = ProceduralSceneInjector(base_xml_path=self.base_xml_path, obj_gen=gen, rng_seed=int(seed))
                xml_str, target_obj, _, _ = inj.build_scene(
                    target_object=target_obj,
                    num_clutter=int(num_clutter),
                    distinct_clutter=True,
                )
                self.target_body_name = target_obj.name
                self.target_shape_label = f"{target_obj.color_name} {target_obj.shape_type}"

            with self._render_gate:
                self._close_viewer()
                self._scene_gen += 1
                self._preview_sdf_cache = None
                self._last_preview_q_arm = None
                self._interactive_drag_fast = False
                self._invalidate_vf_state_unlocked(keep_trajectory=False)
                if getattr(self, "synth", None) is not None:
                    self.synth.close()
                    self.synth = None
                if self.sim is not None:
                    self.sim.close()
                    self.sim = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                self.sim = MuJoCoInterface(xml_string=xml_str, enable_renderer=False)
                self.sim.model.vis.global_.offwidth = max(int(self.sim.model.vis.global_.offwidth), 1600)
                self.sim.model.vis.global_.offheight = max(int(self.sim.model.vis.global_.offheight), 1000)
                self.synth = PhysicsGraspSynthesizer(self.sim.model, table_z=self.table_z, eager_warp=False)
                self._preview_data = mujoco.MjData(self.sim.model)
                self._replay_data = mujoco.MjData(self.sim.model)
                self._render_snap_data = mujoco.MjData(self.sim.model)
                self._exec_replay_frames = []
                self._exec_replay_meta = {}
                self._exec_replay_idx = 0.0
                if self.renderer is None:
                    self.renderer = HDViewportRenderer(self.sim.model, default_width=640, default_height=480)
                else:
                    self.renderer.reload_model(self.sim.model)
                self._capture_target_geom_rgba_unlocked()
                self._apply_object_opacity_unlocked(float(self.vf_cfg.get("obj_opacity", 1.0)))

            with self.sim.data_lock:
                r_deg, p_deg, y_deg = self._apply_pose_and_physics_unlocked(
                    obj_x, obj_y, r_deg, p_deg, y_deg, override_physics, mass_kg, friction_mu
                )
                if self.head_controller.enabled:
                    self._center_head_on_hand_unlocked(immediate=True)
                summary, actual_mass, actual_mu = self._object_summary_unlocked()
                live_pose = self._read_target_pose_unlocked()
                ov, hd, wr = self._render_triplet_unlocked()
                if self.show_viewer:
                    self._viewer_ctx = mujoco.viewer.launch_passive(self.sim.model, self.sim.data)
                    self._viewer = self._viewer_ctx.__enter__()
                    self._viewer.sync()
            self.failure_tracker.reset_target(self.target_body_name, self.target_shape_label)
            log_event(
                "studio.scene",
                "spawn_scene",
                f"Spawned '{self.target_shape_label}' ({self.target_body_name}) seed={seed} clutter={num_clutter} m={actual_mass:.3f}kg mu={actual_mu:.2f}",
                level=logging.INFO,
                shape=self.target_shape_label,
                body=self.target_body_name,
                seed=int(seed),
                num_clutter=int(num_clutter),
                mass_kg=round(actual_mass, 4),
                friction_mu=round(actual_mu, 3),
                pos=[round(float(live_pose["x"]), 4), round(float(live_pose["y"]), 4), round(float(live_pose["z"]), 4)],
                rpy=[r_deg, p_deg, y_deg],
            )

            return {
                "x": live_pose["x"],
                "y": live_pose["y"],
                "z": live_pose["z"],
                "roll_deg": r_deg,
                "pitch_deg": p_deg,
                "yaw_deg": y_deg,
                "mass_kg": round(actual_mass, 3),
                "friction_mu": round(actual_mu, 2),
                "pose": live_pose,
                "overview": ov,
                "head": hd,
                "wrist": wr,
                "summary": summary,
                "status": f"Spawned **{self.target_shape_label}** at `[{obj_x:.2f}, {obj_y:.2f}]` (RPY `[{r_deg:.0f}, {p_deg:.0f}, {y_deg:.0f}]`).",
            }

    def update_object_live(
        self,
        obj_x: float,
        obj_y: float,
        pose_preset: str,
        roll_deg: float,
        pitch_deg: float,
        yaw_deg: float,
        override_physics: bool,
        mass_kg: float,
        friction_mu: float,
    ) -> Dict[str, object]:
        """Fast in-place update of pose, mass, and friction without reloading XML."""
        with self.lock:
            self.preview_active = False
            self.replay_active = False
            r_deg, p_deg, y_deg = self.resolve_pose_preset(pose_preset, roll_deg, pitch_deg, yaw_deg, seed=7)
            with self.sim.data_lock:
                self._scene_gen += 1
                self._preview_sdf_cache = None
                self._last_preview_q_arm = None
                r_deg, p_deg, y_deg = self._apply_pose_and_physics_unlocked(
                    obj_x, obj_y, r_deg, p_deg, y_deg, override_physics, mass_kg, friction_mu, settle_steps=450
                )
                self._invalidate_vf_state_unlocked(keep_trajectory=False)
                summary, actual_mass, actual_mu = self._object_summary_unlocked()
                live_pose = self._read_target_pose_unlocked()
                ov, hd, wr = self._render_triplet_unlocked()
                if self._viewer is not None:
                    self._viewer.sync()
            log_event(
                "studio.scene",
                "update_object_live",
                f"Updated '{self.target_shape_label}' live: m={actual_mass:.3f}kg mu={actual_mu:.2f} RPY=[{r_deg:.0f},{p_deg:.0f},{y_deg:.0f}]",
                level=logging.INFO,
                body=self.target_body_name,
                mass_kg=round(actual_mass, 4),
                friction_mu=round(actual_mu, 3),
                pos=[round(float(live_pose["x"]), 4), round(float(live_pose["y"]), 4), round(float(live_pose["z"]), 4)],
                rpy=[r_deg, p_deg, y_deg],
            )
            return {
                "x": live_pose["x"],
                "y": live_pose["y"],
                "z": live_pose["z"],
                "roll_deg": r_deg,
                "pitch_deg": p_deg,
                "yaw_deg": y_deg,
                "mass_kg": round(actual_mass, 3),
                "friction_mu": round(actual_mu, 2),
                "pose": live_pose,
                "overview": ov,
                "head": hd,
                "wrist": wr,
                "summary": summary,
                "status": f"Updated **{self.target_shape_label}** live (`m={actual_mass:.2f}kg`, `mu={actual_mu:.2f}`, RPY `[{r_deg:.0f}, {p_deg:.0f}, {y_deg:.0f}]`).",
            }

    def reset_robot_home(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        with self.lock:
            self.preview_active = False
            self.replay_active = False
            with self.sim.data_lock:
                self._reset_robot_and_settle_unlocked()
                if self.head_controller.enabled:
                    self._center_head_on_hand_unlocked(immediate=True)
                self.last_held_hand_q = None
                self.last_held_hand_pre_q = None
                self._held_brain_ctx = None
                self._scene_gen += 1
                self._preview_sdf_cache = None
                self._last_preview_q_arm = None
                self._interactive_drag_fast = False
                self._invalidate_vf_state_unlocked(keep_trajectory=False)
                ov, hd, wr = self._render_triplet_unlocked()
                if self._viewer is not None:
                    self._viewer.sync()
            log_event("studio.scene", "reset_robot_home", "Robot reset to FRANKA_HOME and objects settled", level=logging.DEBUG)
            return ov, hd, wr, "Robot reset to `FRANKA_HOME` (objects settled onto support)."

    def _head_status_unlocked(self) -> Dict[str, object]:
        if self.sim is None:
            return {
                "auto_track": bool(self.head_controller.enabled),
                "qpos_rad": [0.0, 0.0, 0.0],
                "qpos_deg": [0.0, 0.0, 0.0],
                "ctrl_deg": [0.0, 0.0, 0.0],
                "viewport_camera_mode": self.viewport_camera_mode,
                "hand_visible": False,
                "arm_visible_fraction": 0.0,
                "focus_center_err": 0.0,
            }
        hq, _ = self.sim.get_head_camera_state()
        ctrl = (
            self.sim.data.ctrl[self.sim.head_actuator_ids].copy()
            if getattr(self.sim, "has_head_gimbal", False)
            else np.zeros(3, dtype=np.float32)
        )
        try:
            obj_pos = self._target_world_pos_unlocked()
        except Exception:
            obj_pos = None
        diag = compute_arm_framing_diagnostics(self.sim.model, self.sim.data, target_obj_pos=obj_pos)
        return {
            "auto_track": bool(self.head_controller.enabled),
            "qpos_rad": [float(x) for x in hq],
            "qpos_deg": [float(round(math.degrees(float(x)), 1)) for x in hq],
            "ctrl_deg": [float(round(math.degrees(float(x)), 1)) for x in ctrl],
            "viewport_camera_mode": self.viewport_camera_mode,
            "hand_uv": list(diag["hand_uv"]),
            "obj_uv": list(diag["obj_uv"]),
            "hand_visible": bool(diag["hand_visible"]),
            "obj_visible": bool(diag["obj_visible"]),
            "arm_visible_fraction": float(diag["arm_visible_fraction"]),
            "focus_center_err": float(diag["focus_center_err"]),
        }

    def _apply_head_cmd_unlocked(self, cmd_rad: np.ndarray, immediate: bool = True) -> None:
        if self.sim is None or not getattr(self.sim, "has_head_gimbal", False):
            return
        cmd = np.clip(np.asarray(cmd_rad, dtype=np.float64).reshape(3), HEAD_CAM_ACT_LOWER, HEAD_CAM_ACT_UPPER)
        self.sim.data.ctrl[self.sim.head_actuator_ids] = cmd
        if immediate and (not self.replay_active):
            self.sim.data.qpos[self.sim.head_joint_ids] = cmd
            self.sim.data.qvel[self.sim.head_joint_dof_ids] = 0.0
            mujoco.mj_forward(self.sim.model, self.sim.data)
            if self._viewer is not None:
                self._viewer.sync()
        self.head_controller._filtered_target = cmd.copy()
        self.head_controller._last_cmd = cmd.copy()
        self.head_controller._initialized = True

    def _center_head_on_hand_unlocked(self, immediate: bool = True) -> Dict[str, object]:
        if self.sim is not None and getattr(self.sim, "has_head_gimbal", False):
            try:
                bid = int(self.sim.model.body(self.target_body_name).id)
                obj_pos = self.sim.data.xpos[bid].copy()
            except Exception:
                obj_pos = None
            focus, _ = compute_hand_focus_point(self.sim.model, self.sim.data, target_obj_pos=obj_pos, carrying=False)
            ang = compute_look_at_angles(
                self.sim.model,
                self.sim.data,
                focus,
                roll_rad=float(self.head_controller.manual_target[2]),
            )
            self._apply_head_cmd_unlocked(ang, immediate=immediate)
        return self._head_status_unlocked()

    def get_head_camera_status(self) -> Dict[str, object]:
        with self._render_gate:
            if self.sim is None:
                return self._head_status_unlocked()
            with self.sim.data_lock:
                return self._head_status_unlocked()

    def set_head_auto_track(self, enabled: bool) -> Dict[str, object]:
        with self._render_gate:
            self.head_controller.set_enabled(bool(enabled))
            if self.sim is None:
                return self._head_status_unlocked()
            with self.sim.data_lock:
                if enabled:
                    return self._center_head_on_hand_unlocked(immediate=True)
                return self._head_status_unlocked()

    def set_head_gimbal_manual(
        self,
        pan_deg: float,
        tilt_deg: float,
        roll_deg: float,
        immediate: bool = True,
        disable_auto: bool = False,
    ) -> Dict[str, object]:
        rad = np.deg2rad(np.array([float(pan_deg), float(tilt_deg), float(roll_deg)], dtype=np.float64))
        with self._render_gate:
            if disable_auto:
                self.head_controller.set_enabled(False)
            clipped = self.head_controller.set_manual_target(rad)
            if self.sim is None:
                return self._head_status_unlocked()
            with self.sim.data_lock:
                if self.head_controller.enabled and not disable_auto:
                    # Only apply roll offset if auto-track remains active
                    self._center_head_on_hand_unlocked(immediate=immediate)
                else:
                    self._apply_head_cmd_unlocked(clipped, immediate=immediate)
                return self._head_status_unlocked()

    def center_head_on_hand(self, immediate: bool = True) -> Dict[str, object]:
        with self._render_gate:
            if self.sim is None:
                return self._head_status_unlocked()
            with self.sim.data_lock:
                return self._center_head_on_hand_unlocked(immediate=immediate)

    def reset_head_neutral(self, immediate: bool = True) -> Dict[str, object]:
        with self._render_gate:
            self.head_controller.set_manual_target(np.zeros(3, dtype=np.float64))
            self.head_controller.reset(np.zeros(3, dtype=np.float64))
            if self.sim is None:
                return self._head_status_unlocked()
            with self.sim.data_lock:
                self._apply_head_cmd_unlocked(np.zeros(3, dtype=np.float64), immediate=immediate)
                return self._head_status_unlocked()

    def _plan_rows_and_choices(self, plans: List[GraspPlan]) -> Tuple[List[List[object]], List[str]]:
        rows = []
        choices = []
        for idx, p in enumerate(plans):
            part_short = p.part_name.replace(f"{self.target_body_name}_", "")
            mf = f"{p.wrench_quality.min_total_normal_force_N:.1f}" if np.isfinite(p.wrench_quality.min_total_normal_force_N) else "inf"
            flabel = format_finger_label(p.active_digits, p.engagement_level == "palm_power")
            rows.append([
                idx,
                p.finger_subset,
                flabel,
                p.topology,
                part_short,
                round(p.wrench_quality.q1_score, 3),
                round(p.wrench_quality.gravity_margin, 3),
                round(p.wrench_quality.com_torque_ratio, 3),
                mf,
                f"{p.coverage_zones}/20",
                round(p.grip_force_scale, 2),
                round(p.min_wrist_cam_clearance_m * 1000.0, 1),
                "YES" if p.sim_verified else "NO",
                round(p.total_score, 3),
            ])
            choices.append(
                f"{idx}: {p.finger_subset} ({flabel}) [{part_short}] Q1={p.wrench_quality.q1_score:.2f} V={int(p.sim_verified)}"
            )
        return rows, choices

    def _invalidate_vf_state_unlocked(self, keep_trajectory: bool = False) -> None:
        self._vf_live_obj = None
        self._vf_obj_pose_key = None
        self._vf_auto_preset_key = None
        self._vf_auto_preset = None
        self._vf_surf_q = None
        self._vf_shell_q = None
        self._cached_overlay_key = None
        self._cached_overlay = None
        if not keep_trajectory:
            self._vf_frames = []
            self._vf_frame_idx = 0
            self._vf_frame_arm_qs = {}
            self._active_cand_idx = 0
            self._last_vf_metrics = None

    def _capture_target_geom_rgba_unlocked(self) -> None:
        self._orig_target_geom_rgba = {}
        if self.sim is None:
            return
        _, geom_ids = self._subtree_bodies_and_geoms(self.target_body_name)
        for gid in geom_ids:
            self._orig_target_geom_rgba[int(gid)] = self.sim.model.geom_rgba[int(gid)].copy()

    def _apply_object_opacity_unlocked(self, alpha: float) -> float:
        a = float(np.clip(alpha, 0.15, 1.0))
        self.vf_cfg["obj_opacity"] = a
        if self.sim is None:
            return a
        if not self._orig_target_geom_rgba:
            self._capture_target_geom_rgba_unlocked()
        for gid, orig in self._orig_target_geom_rgba.items():
            if 0 <= gid < int(self.sim.model.ngeom):
                self.sim.model.geom_rgba[gid, 3] = float(orig[3]) * a
        return a

    def set_object_opacity(self, alpha: float) -> float:
        """Sets target object translucency [0.15..1.0] in the live MuJoCo viewport."""
        with self._render_gate:
            if self.sim is None:
                a = float(np.clip(alpha, 0.15, 1.0))
                self.vf_cfg["obj_opacity"] = a
                return a
            with self.sim.data_lock:
                return self._apply_object_opacity_unlocked(alpha)

    def _resolve_vf_preset_unlocked(self, g_obj) -> str:
        raw_p = str(self.vf_cfg.get("vf_preset", "auto"))
        if raw_p in FINGER_PRESETS:
            return raw_p
        style_key = str(self._last_analyze_cfg.get("grip_style", "auto"))
        cache_key = (self._vf_obj_pose_key, style_key)
        if self._vf_auto_preset is not None and self._vf_auto_preset_key == cache_key:
            return self._vf_auto_preset
        resolved = resolve_auto_finger_preset(
            g_obj,
            grip_style=style_key,
            table_z=self.table_z,
        )
        self._vf_auto_preset_key = cache_key
        self._vf_auto_preset = resolved
        return resolved

    def _ensure_vf_live_object_unlocked(self, data_ref: mujoco.MjData):
        if self.sim is None or self.synth is None:
            return None
        bid = int(self.sim.model.body(self.target_body_name).id)
        pos = data_ref.xpos[bid]
        quat = data_ref.xquat[bid]
        pose_key = (
            self.target_body_name,
            int(round(float(pos[0]) * 250.0)),
            int(round(float(pos[1]) * 250.0)),
            int(round(float(pos[2]) * 250.0)),
            tuple(int(round(float(q) * 40.0)) for q in quat),
        )
        if self._vf_live_obj is None or self._vf_obj_pose_key != pose_key:
            try:
                self._vf_live_obj = build_grabable_object_from_mujoco(
                    self.sim.model,
                    data_ref,
                    self.target_body_name,
                    robot_body_ids=self.synth.robot_body_ids,
                    table_z=self.table_z,
                    device=self.synth.gpu_device,
                    num_surface_points=400,
                    extract_mesh=False,
                )
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._vf_live_obj = build_grabable_object_from_mujoco(
                    self.sim.model,
                    data_ref,
                    self.target_body_name,
                    robot_body_ids=self.synth.robot_body_ids,
                    table_z=self.table_z,
                    device=torch.device("cpu"),
                    num_surface_points=400,
                    extract_mesh=False,
                )
            self._vf_surf_q, self._vf_shell_q = build_field_sample_points(self._vf_live_obj, n_surface=130, n_shell=64)
            self._vf_obj_pose_key = pose_key
            self._vf_auto_preset_key = None
            self._vf_auto_preset = None
            self._cached_overlay_key = None
        return self._vf_live_obj

    def _get_cached_obj_and_sdf_unlocked(self) -> Tuple[ObjectPhysicsModel, GPUSceneSDF]:
        """Returns cached `(ObjectPhysicsModel, GPUSceneSDF)` for the current object pose (call under `data_lock`)."""
        bid = int(self.sim.model.body(self.target_body_name).id)
        obj_pos = self.sim.data.xpos[bid]
        obj_rot = self.sim.data.xmat[bid]
        key = (
            int(self._scene_gen),
            str(self.target_body_name),
            tuple(np.round(obj_pos, 4).tolist()),
            tuple(np.round(obj_rot, 3).tolist()),
        )
        if self._preview_sdf_cache is not None and self._preview_sdf_cache[0] == key:
            return self._preview_sdf_cache[1], self._preview_sdf_cache[2]
        obj_m = ObjectPhysicsModel.from_mujoco(
            self.sim.model, self.sim.data, self.target_body_name, table_z=self.table_z
        )
        scene_sdf = GPUSceneSDF.from_mujoco(
            self.sim.model,
            self.sim.data,
            obj_m,
            self.synth.robot_body_ids,
            table_z=self.table_z,
            device=self.synth.gpu_device,
        )
        self._preview_sdf_cache = (key, obj_m, scene_sdf)
        return obj_m, scene_sdf

    def _get_overlay_for_data_unlocked(self, data_ref: Optional[mujoco.MjData]) -> Optional[GrababilityOverlayScene]:
        if data_ref is None or self.sim is None or self.synth is None:
            return None
        if not any(self.vf_vis.values()):
            return None
        if self._interactive_drag_fast and self._cached_overlay is not None:
            return self._cached_overlay
        live_obj = self._ensure_vf_live_object_unlocked(data_ref)
        if live_obj is None or self._vf_surf_q is None or self._vf_shell_q is None:
            return None

        palm_id = self.synth.palm_body_id
        palm_pos = data_ref.xpos[palm_id].astype(np.float64)
        palm_rot = data_ref.xmat[palm_id].reshape(3, 3).astype(np.float64)
        q_hand = extract_hand_18d_from_qpos(self.sim.model, data_ref)
        field_type = str(self.vf_cfg.get("vf_field_type", "table_pinch"))
        decay_lam = float(self.vf_cfg.get("vf_decay_lambda", 0.025))
        preset_name = self._resolve_vf_preset_unlocked(live_obj)

        cache_key = (
            self._vf_obj_pose_key,
            tuple(np.round(palm_pos, 3).tolist()),
            tuple(np.round(palm_rot.reshape(-1), 2).tolist()),
            tuple(np.round(q_hand, 2).tolist()),
            tuple((k, bool(self.vf_vis[k])) for k in sorted(self.vf_vis.keys())),
            field_type,
            round(decay_lam, 4),
            preset_name,
        )
        if self._cached_overlay is not None and self._cached_overlay_key == cache_key:
            return self._cached_overlay

        skel = self.synth.skel_hand
        with torch.no_grad():
            p_t = torch.tensor(palm_pos, dtype=skel.dtype, device=skel.device).view(1, 3)
            R_t = torch.tensor(palm_rot, dtype=skel.dtype, device=skel.device).view(1, 3, 3)
            q_t = torch.tensor(q_hand, dtype=skel.dtype, device=skel.device).view(1, 18)
            st = skel.forward_skeleton(p_t, R_t, q_t)

        cur_metrics = evaluate_grabability_metrics(
            st,
            live_obj,
            skel,
            field_type=field_type,
            decay_lambda=decay_lam,
            preset_name=preset_name,
            batch_idx=0,
            run_lift_test=False,
        )
        # Preserve cached virtual_lift_pass verdict if viewing the matching analyzed trajectory frame
        if (
            self.preview_active
            and self._vf_frames
            and 0 <= self._vf_frame_idx < len(self._vf_frames)
            and self._vf_frames[self._vf_frame_idx].metrics is not None
        ):
            fm = self._vf_frames[self._vf_frame_idx].metrics
            f_fr = self._vf_frames[self._vf_frame_idx]
            if (
                float(np.linalg.norm(f_fr.palm_pos - palm_pos)) < 0.008
                and float(np.linalg.norm(f_fr.q_hand - q_hand)) < 0.25
            ):
                cur_metrics = fm
        self._last_vf_metrics = cur_metrics

        overlay = build_grabability_overlay_scene(
            live_obj,
            skel,
            st,
            cur_metrics,
            self._vf_surf_q,
            self._vf_shell_q,
            field_type=field_type,
            decay_lambda=decay_lam,
            preset_name=preset_name,
            show_obj_arrows=bool(self.vf_vis["show_obj_arrows"]),
            show_shell_arrows=bool(self.vf_vis["show_shell_arrows"]),
            show_hand_arrows=bool(self.vf_vis["show_hand_arrows"]),
            show_closure=bool(self.vf_vis["show_closure"]),
            show_skeleton=bool(self.vf_vis["show_skeleton"]),
            show_collision=bool(self.vf_vis["show_collision"]),
        )
        self._cached_overlay_key = cache_key
        self._cached_overlay = overlay
        return overlay

    def set_vf_options(
        self,
        grasp_engine: Optional[str] = None,
        vf_field_type: Optional[str] = None,
        vf_solver: Optional[str] = None,
        vf_preset: Optional[str] = None,
        vf_decay_lambda: Optional[float] = None,
        vf_oppose_weight: Optional[float] = None,
        vf_spiral_loop_weight: Optional[float] = None,
    ) -> None:
        with self._render_gate:
            if grasp_engine is not None and grasp_engine in GRASP_ENGINE_CHOICES:
                self.vf_cfg["grasp_engine"] = str(grasp_engine)
            if vf_field_type is not None and vf_field_type in FIELD_TYPES:
                self.vf_cfg["vf_field_type"] = str(vf_field_type)
            if vf_solver is not None and vf_solver in VF_SOLVER_CHOICES:
                self.vf_cfg["vf_solver"] = str(vf_solver)
            if vf_preset is not None and vf_preset in VF_PRESET_CHOICES:
                self.vf_cfg["vf_preset"] = str(vf_preset)
            if vf_decay_lambda is not None:
                self.vf_cfg["vf_decay_lambda"] = float(np.clip(vf_decay_lambda, 0.008, 0.060))
            if vf_oppose_weight is not None:
                self.vf_cfg["vf_oppose_weight"] = float(np.clip(vf_oppose_weight, 0.2, 12.0))
            if vf_spiral_loop_weight is not None:
                self.vf_cfg["vf_spiral_loop_weight"] = float(np.clip(vf_spiral_loop_weight, 0.0, 8.0))
            self._vf_auto_preset_key = None
            self._vf_auto_preset = None
            self._cached_overlay_key = None

    def set_vf_overlay_flags(
        self,
        show_obj_arrows: Optional[bool] = None,
        show_shell_arrows: Optional[bool] = None,
        show_hand_arrows: Optional[bool] = None,
        show_closure: Optional[bool] = None,
        show_skeleton: Optional[bool] = None,
        show_collision: Optional[bool] = None,
    ) -> None:
        with self._render_gate:
            if show_obj_arrows is not None:
                self.vf_vis["show_obj_arrows"] = bool(show_obj_arrows)
            if show_shell_arrows is not None:
                self.vf_vis["show_shell_arrows"] = bool(show_shell_arrows)
            if show_hand_arrows is not None:
                self.vf_vis["show_hand_arrows"] = bool(show_hand_arrows)
            if show_closure is not None:
                self.vf_vis["show_closure"] = bool(show_closure)
            if show_skeleton is not None:
                self.vf_vis["show_skeleton"] = bool(show_skeleton)
            if show_collision is not None:
                self.vf_vis["show_collision"] = bool(show_collision)
            self._cached_overlay_key = None

    def _metrics_to_hud(self, m: Optional[GrababilityMetrics]) -> Dict[str, object]:
        n_fr = len(self._vf_frames)
        idx = max(0, min(self._vf_frame_idx, n_fr - 1)) if n_fr > 0 else 0
        if m is None:
            return {
                "has_metrics": False,
                "is_grabbed": False,
                "is_closed_loop": False,
                "grab_score_pct": 0.0,
                "field_canceled_pct": 0.0,
                "opposition_angle_deg": 0.0,
                "wrap_angle_deg": 0.0,
                "force_balance_ratio": 0.0,
                "torque_balance_ratio": 0.0,
                "active_digits": [],
                "max_penetration_mm": 0.0,
                "min_table_clear_mm": 0.0,
                "virtual_lift_pass": False,
                "virtual_lift_margin": 0.0,
                "virtual_lift_reason": "Run Analyze or Next >",
                "frame_idx": idx,
                "total_frames": n_fr,
                "has_trajectory": n_fr > 0,
            }
        return {
            "has_metrics": True,
            "is_grabbed": bool(m.is_grabbed),
            "is_closed_loop": bool(m.is_closed_loop),
            "grab_score_pct": float(m.grab_score_pct),
            "field_canceled_pct": float(m.field_canceled_pct),
            "opposition_angle_deg": float(m.opposition_angle_deg),
            "wrap_angle_deg": float(m.wrap_angle_deg),
            "force_balance_ratio": float(m.force_balance_ratio),
            "torque_balance_ratio": float(m.torque_balance_ratio),
            "active_digits": list(m.active_digits),
            "max_penetration_mm": float(m.max_penetration_mm),
            "min_table_clear_mm": float(m.min_table_clear_mm),
            "virtual_lift_pass": bool(m.virtual_lift_pass),
            "virtual_lift_margin": float(m.virtual_lift_margin),
            "virtual_lift_reason": str(m.virtual_lift_reason),
            "frame_idx": idx,
            "total_frames": n_fr,
            "has_trajectory": n_fr > 0,
        }

    def get_grabability_hud_dict(self, non_blocking: bool = False) -> Optional[Dict[str, object]]:
        if not self._render_gate.acquire(blocking=(not bool(non_blocking))):
            return None
        try:
            return self._metrics_to_hud(self._last_vf_metrics)
        finally:
            self._render_gate.release()

    @staticmethod
    def _preview_hand_q_for_plan(plan: GraspPlan) -> np.ndarray:
        """Returns the surface-conforming contact q_hand for kinematic 3D preview (keeping q_hand_grasp overshoot for live physics)."""
        sr = getattr(plan, "grabability_result", None)
        if sr is not None and getattr(sr, "frames", None):
            return sr.frames[-1].q_hand
        return plan.q_hand_grasp

    def _load_trajectory_for_plan_unlocked(self, plan_idx: int) -> None:
        self._vf_frames = []
        self._vf_frame_idx = 0
        self._vf_frame_arm_qs = {}
        self._active_cand_idx = int(plan_idx)
        self._cached_overlay_key = None
        if not self.ranked_plans or not (0 <= plan_idx < len(self.ranked_plans)):
            self._last_vf_metrics = None
            return
        plan = self.ranked_plans[plan_idx]
        sr = getattr(plan, "grabability_result", None)
        if sr is not None and getattr(sr, "frames", None):
            self._vf_frames = list(sr.frames)
            last_i = len(self._vf_frames) - 1
            self._vf_frame_idx = last_i
            self._vf_frame_arm_qs[last_i] = plan.q_arm_grasp.copy()
            self._vf_frame_arm_qs[0] = plan.q_arm_pre.copy() if len(self._vf_frames) == 1 else self._vf_frame_arm_qs.get(0)
            if self._vf_frame_arm_qs.get(0) is None:
                del self._vf_frame_arm_qs[0]
            self._last_vf_metrics = getattr(plan, "grabability_metrics", None) or sr.final_metrics
        else:
            m_plan = getattr(plan, "grabability_metrics", None)
            self._vf_frames = [
                SolveFrame(
                    palm_pos=plan.palm_pos.copy(),
                    palm_rot=plan.palm_rot.copy(),
                    q_hand=plan.q_hand_grasp.copy(),
                    metrics=m_plan,
                )
            ]
            self._vf_frame_idx = 0
            self._vf_frame_arm_qs[0] = plan.q_arm_grasp.copy()
            self._last_vf_metrics = m_plan

    def _solve_arm_q_for_frame_unlocked(self, frame_idx: int, frame: SolveFrame) -> np.ndarray:
        if frame_idx in self._vf_frame_arm_qs:
            return self._vf_frame_arm_qs[frame_idx]
        seeds = []
        if frame_idx + 1 in self._vf_frame_arm_qs:
            seeds.append(self._vf_frame_arm_qs[frame_idx + 1])
        elif frame_idx - 1 in self._vf_frame_arm_qs:
            seeds.append(self._vf_frame_arm_qs[frame_idx - 1])
        elif self.ranked_plans and 0 <= self._active_cand_idx < len(self.ranked_plans):
            seeds.append(self.ranked_plans[self._active_cand_idx].q_arm_grasp)
        q_arm, _, _, p_e, r_e = self.synth.planner.solve_oriented_grasp_ik(
            frame.palm_pos,
            frame.palm_rot,
            standoff_vec=np.zeros(3),
            seed_qs=seeds if seeds else None,
            pos_tol=0.008,
            rot_tol=0.14,
            max_iters=32,
        )
        if (p_e > 0.025 or r_e > 0.35) and seeds:
            q_alt, _, _, p_b, r_b = self.synth.planner.solve_oriented_grasp_ik(
                frame.palm_pos,
                frame.palm_rot,
                standoff_vec=np.zeros(3),
                seed_qs=None,
                pos_tol=0.008,
                rot_tol=0.14,
                max_iters=32,
            )
            if (p_b + 0.05 * r_b) < (p_e + 0.05 * r_e):
                q_arm = q_alt
        self._vf_frame_arm_qs[frame_idx] = q_arm.copy()
        return q_arm

    def set_preview_trajectory_frame(self, frame_idx: int) -> Dict[str, object]:
        """Moves preview scratch pose to a recorded closing-trajectory frame and updates HUD."""
        with self.lock:
            if not self._vf_frames:
                return {"frame_idx": 0, "total_frames": 0, "hud": self.get_grabability_hud_dict(), "status": "No trajectory frames loaded yet."}
            idx = max(0, min(int(frame_idx), len(self._vf_frames) - 1))
            with self.sim.data_lock:
                self._vf_frame_idx = idx
                frame = self._vf_frames[idx]
                q_arm = self._solve_arm_q_for_frame_unlocked(idx, frame)
                self.preview_active = True
                # On the final frame of a legacy plan with grip overshoot, keep real squeeze q_hand; VF plans show surface contact q_hand
                q_hand_show = frame.q_hand
                if (
                    idx == len(self._vf_frames) - 1
                    and self.ranked_plans
                    and 0 <= self._active_cand_idx < len(self.ranked_plans)
                ):
                    pl = self.ranked_plans[self._active_cand_idx]
                    if getattr(pl, "grabability_result", None) is None and float(np.linalg.norm(pl.palm_pos - frame.palm_pos)) < 0.006:
                        q_hand_show = pl.q_hand_grasp
                self._render_scratch_pose(q_arm, q_hand_show)
                live_obj = self._ensure_vf_live_object_unlocked(self._preview_data)
                if live_obj is not None:
                    preset = self._resolve_vf_preset_unlocked(live_obj)
                    m = ensure_frame_metrics(
                        frame,
                        live_obj,
                        self.synth.skel_hand,
                        field_type=str(self.vf_cfg["vf_field_type"]),
                        decay_lambda=float(self.vf_cfg["vf_decay_lambda"]),
                        preset_name=preset,
                        run_lift_test=(idx == len(self._vf_frames) - 1),
                    )
                    self._last_vf_metrics = m
                self._cached_overlay_key = None
            hud = self.get_grabability_hud_dict()
            return {
                "frame_idx": idx,
                "total_frames": len(self._vf_frames),
                "hud": hud,
                "status": f"Trajectory Frame {idx}/{len(self._vf_frames) - 1} | Score {hud['grab_score_pct']:.1f}% | Wrap {hud['wrap_angle_deg']:.0f} deg",
            }

    def step_preview_frame(self, delta: int) -> Dict[str, object]:
        """Steps forward/backward frame-by-frame; appends live incremental VF steps when past the end."""
        with self.lock:
            with self.sim.data_lock:
                live_obj = self._ensure_vf_live_object_unlocked(self.sim.data)
                if live_obj is None:
                    return {"frame_idx": 0, "total_frames": 0, "hud": self.get_grabability_hud_dict(), "status": "No object loaded."}
                preset = self._resolve_vf_preset_unlocked(live_obj)
                field_type = str(self.vf_cfg["vf_field_type"])
                decay_lam = float(self.vf_cfg["vf_decay_lambda"])
                solver_name = str(self.vf_cfg["vf_solver"])
                weights = GrababilityWeights(
                    w_oppose_force=float(self.vf_cfg["vf_oppose_weight"]),
                    w_spiral_loop=float(self.vf_cfg["vf_spiral_loop_weight"]),
                    w_wrist_cam=1800.0,
                )

                if delta > 0 and not self._vf_frames:
                    p0, R0, q0 = _best_initial_seed(live_obj, self.synth.skel_hand, field_type, decay_lam, preset, grasp_seed=0)
                    fr0 = SolveFrame(
                        palm_pos=p0[0].detach().cpu().numpy().astype(np.float64),
                        palm_rot=R0[0].detach().cpu().numpy().astype(np.float64),
                        q_hand=q0[0].detach().cpu().numpy().astype(np.float64),
                        metrics=None,
                    )
                    ensure_frame_metrics(fr0, live_obj, self.synth.skel_hand, field_type=field_type, decay_lambda=decay_lam, preset_name=preset, run_lift_test=False)
                    self._vf_frames = [fr0]
                    self._vf_frame_idx = 0
                    target_idx = 0
                elif delta > 0 and self._vf_frame_idx >= len(self._vf_frames) - 1:
                    last_fr = self._vf_frames[-1]
                    nxt_fr = step_once_incremental(
                        live_obj,
                        self.synth.skel_hand,
                        last_fr.palm_pos,
                        last_fr.palm_rot,
                        last_fr.q_hand,
                        field_type=field_type,
                        decay_lambda=decay_lam,
                        preset_name=preset,
                        solver_name="virtual_force" if solver_name == "virtual_force" else "field_gradient",
                        weights=weights,
                        n_substeps=4,
                    )
                    self._vf_frames.append(nxt_fr)
                    target_idx = len(self._vf_frames) - 1
                else:
                    target_idx = max(0, min(self._vf_frame_idx + int(delta), max(0, len(self._vf_frames) - 1)))

            return self.set_preview_trajectory_frame(target_idx)

    def run_virtual_lift_test(self) -> Dict[str, object]:
        """Evaluates full 6-way gravity + shake LP Virtual Lift Test on the current pose."""
        with self.lock:
            with self.sim.data_lock:
                data_ref = self._preview_data if (self.preview_active and self._preview_data is not None) else self.sim.data
                live_obj = self._ensure_vf_live_object_unlocked(data_ref)
                if live_obj is None:
                    return {"hud": self.get_grabability_hud_dict(), "status": "No active scene."}
                skel = self.synth.skel_hand
                palm_pos = data_ref.xpos[self.synth.palm_body_id].astype(np.float64)
                palm_rot = data_ref.xmat[self.synth.palm_body_id].reshape(3, 3).astype(np.float64)
                q_hand = extract_hand_18d_from_qpos(self.sim.model, data_ref)
                with torch.no_grad():
                    st = skel.forward_skeleton(
                        torch.tensor(palm_pos, dtype=skel.dtype, device=skel.device).view(1, 3),
                        torch.tensor(palm_rot, dtype=skel.dtype, device=skel.device).view(1, 3, 3),
                        torch.tensor(q_hand, dtype=skel.dtype, device=skel.device).view(1, 18),
                    )
                preset = self._resolve_vf_preset_unlocked(live_obj)
                m = evaluate_grabability_metrics(
                    st,
                    live_obj,
                    skel,
                    field_type=str(self.vf_cfg["vf_field_type"]),
                    decay_lambda=float(self.vf_cfg["vf_decay_lambda"]),
                    preset_name=preset,
                    batch_idx=0,
                    run_lift_test=True,
                )
                self._last_vf_metrics = m
                if self.preview_active and self._vf_frames and 0 <= self._vf_frame_idx < len(self._vf_frames):
                    self._vf_frames[self._vf_frame_idx].metrics = m
                self._cached_overlay_key = None
            hud = self.get_grabability_hud_dict()
            verdict = f"PASS (+{hud['virtual_lift_margin'] * 100.0:.0f}%)" if hud["virtual_lift_pass"] else f"FAIL ({hud['virtual_lift_reason']})"
            return {
                "hud": hud,
                "status": f"Virtual Lift + 6-Way Shake: {verdict} | Grab {hud['grab_score_pct']:.1f}% | Opp {hud['opposition_angle_deg']:.0f} deg | Wrap {hud['wrap_angle_deg']:.0f} deg",
            }

    def _render_scratch_pose(self, q_arm: np.ndarray, q_hand: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = self._preview_data
        d.qpos[:] = self.sim.data.qpos[:]
        d.qvel[:] = 0.0
        d.qpos[self.sim.arm_joint_ids] = q_arm
        if len(self.synth.hand_qpos_idx) > 0:
            d.qpos[self.synth.hand_qpos_idx] = 0.0
            apply_hand_18d_to_qpos(self.sim.model, d, q_hand)
        mujoco.mj_forward(self.sim.model, d)
        return self._render_triplet_unlocked(d)

    def analyze_grasps(
        self,
        topology_filter: str = "auto",
        verify_in_sim: bool = True,
        top_k_verify: int = 5,
        grip_override_enabled: bool = False,
        grip_override_val: float = 0.70,
        grasp_seed: int = 0,
        grip_style: str = "auto",
        unused_posture: str = "relaxed_extended",
        grasp_engine: Optional[str] = None,
        vf_field_type: Optional[str] = None,
        vf_solver: Optional[str] = None,
        vf_preset: Optional[str] = None,
        vf_decay_lambda: Optional[float] = None,
        vf_oppose_weight: Optional[float] = None,
        vf_spiral_loop_weight: Optional[float] = None,
        activate_preview: bool = True,
        improv_level: float = 0.35,
    ) -> Dict[str, object]:
        """Generates & scores all grasp candidates and optionally previews #0 in scratch MjData."""
        with self.lock:
            self.replay_active = False
            self.set_vf_options(
                grasp_engine=grasp_engine,
                vf_field_type=vf_field_type,
                vf_solver=vf_solver,
                vf_preset=vf_preset,
                vf_decay_lambda=vf_decay_lambda,
                vf_oppose_weight=vf_oppose_weight,
                vf_spiral_loop_weight=vf_spiral_loop_weight,
            )
            eng = str(self.vf_cfg["grasp_engine"])
            ft = str(self.vf_cfg["vf_field_type"])
            slv = str(self.vf_cfg["vf_solver"])
            prs = str(self.vf_cfg["vf_preset"])
            lam = float(self.vf_cfg["vf_decay_lambda"])
            opp_w = float(self.vf_cfg["vf_oppose_weight"])
            loop_w = float(self.vf_cfg["vf_spiral_loop_weight"])

            g_ovr = float(grip_override_val) if grip_override_enabled else None
            flex_info = self._target_flex_info_unlocked()
            is_volumetric_soft = bool(
                flex_info is not None and int(self.sim.model.flex_dim[flex_info[0]]) == 3
            )
            if is_volumetric_soft:
                g_ovr = min(float(grip_override_val), 0.60) if grip_override_enabled else 0.55
            self._last_analyze_cfg = {
                "topology_filter": topology_filter,
                "verify_in_sim": bool(verify_in_sim),
                "top_k_verify": int(top_k_verify),
                "grip_override_enabled": bool(grip_override_enabled),
                "grip_override_val": float(grip_override_val),
                "grasp_seed": int(grasp_seed),
                "grip_style": str(grip_style),
                "unused_posture": str(unused_posture),
                "grasp_engine": eng,
                "vf_field_type": ft,
                "vf_solver": slv,
                "vf_preset": prs,
                "vf_decay_lambda": lam,
                "vf_oppose_weight": opp_w,
                "vf_spiral_loop_weight": loop_w,
            }
            with self.sim.data_lock:
                self._reset_robot_and_settle_unlocked()
                bid = int(self.sim.model.body(self.target_body_name).id)
                snap = mujoco.MjData(self.sim.model)
                snap.qpos[:] = self.sim.data.qpos[:]
                snap.qvel[:] = self.sim.data.qvel[:]
                snap.ctrl[:] = self.sim.data.ctrl[:]
                mujoco.mj_forward(self.sim.model, snap)
                planned_pos = self._target_world_pos_unlocked(snap)
                planned_quat = snap.xquat[bid].copy()

            asset_id_arg = (
                f"usdcraft:{self._active_usdcraft_entry.asset_id}"
                if self._active_usdcraft_entry is not None
                else str(self._last_spawn_choice)
            )
            phys_type_arg = (
                str(self._active_usdcraft_entry.physics_type)
                if self._active_usdcraft_entry is not None
                else "rigid"
            )
            plans = self.synth.plan_pick_candidates(
                snap,
                self.target_body_name,
                verify_in_sim=bool(verify_in_sim),
                top_k_verify=int(top_k_verify),
                topology_filter=topology_filter,
                grip_force_override=g_ovr,
                grasp_seed=int(grasp_seed),
                grip_style=str(grip_style),
                unused_posture=str(unused_posture),
                grasp_engine=eng,
                vf_field_type=ft,
                vf_solver=slv,
                vf_preset=prs,
                vf_decay_lambda=lam,
                vf_oppose_weight=opp_w,
                vf_spiral_loop_weight=loop_w,
                asset_id=asset_id_arg,
                shape_label=str(self.target_shape_label),
                physics_type=phys_type_arg,
                improv_level=float(improv_level),
            )
            with self.sim.data_lock:
                self.ranked_plans = plans
                self._planned_obj_pos = planned_pos
                self._planned_obj_quat = planned_quat
                best = plans[0]
                self._load_trajectory_for_plan_unlocked(0)
                if activate_preview:
                    self.preview_active = True
                    ov, hd, wr = self._render_scratch_pose(best.q_arm_grasp, self._preview_hand_q_for_plan(best))
                else:
                    ov, hd, wr = None, None, None
                live_pose = self._read_target_pose_unlocked()
            rows, choices = self._plan_rows_and_choices(plans)
            hud = self.get_grabability_hud_dict()
            flabel = format_finger_label(best.active_digits, best.engagement_level == "palm_power")
            log_event(
                "studio.analyze",
                "analyze_grasps_done",
                (
                    f"Analyzed {len(plans)} plans for '{self.target_shape_label}' ({eng}): "
                    f"#0={best.topology} on {best.part_name} Q1={best.wrench_quality.q1_score:.2f} "
                    f"cam={best.min_wrist_cam_clearance_m*1000:.0f}mm V={int(best.sim_verified)} score={best.total_score:.2f} ({best.planning_ms:.0f}ms)"
                ),
                level=logging.INFO,
                body=self.target_body_name,
                engine=eng,
                style=grip_style,
                seed=int(grasp_seed),
                verify_in_sim=bool(verify_in_sim),
                n_plans=len(plans),
                best_topology=best.topology,
                best_verified=bool(best.sim_verified),
                best_q1=round(best.wrench_quality.q1_score, 3),
                planning_ms=round(best.planning_ms, 1),
            )
            if best.topology == "fallback_top":
                log_anomaly(
                    "studio.analyze",
                    "FALLBACK_TOP_PLANNED",
                    f"Grasp analyzer fell back to unverified 'fallback_top' for '{self.target_shape_label}'!",
                    severity="ERROR",
                    hint="No main VF or manifold candidate passed IK/clearance; execution likely to fail.",
                    body=self.target_body_name,
                )
            elif verify_in_sim and int(top_k_verify) > 0 and (not any(p.sim_verified for p in plans)):
                log_anomaly(
                    "studio.analyze",
                    "NO_SIM_VERIFIED_CANDIDATE",
                    f"None of top-{top_k_verify} candidates passed Micro-Sim verification for '{self.target_shape_label}'.",
                    severity="WARNING",
                    hint="Check pose, clutter, or increase top-k / grip override / try another seed.",
                    body=self.target_body_name,
                )
            vf_note = (
                f", `Wrap={best.wrap_angle_deg:.0f}°`, `Opp={best.opposition_angle_deg:.0f}°`"
                if best.wrap_angle_deg > 1.0
                else ""
            )
            return {
                "plans": plans,
                "rows": rows,
                "choices": choices,
                "pose": live_pose,
                "overview": ov,
                "head": hd,
                "wrist": wr,
                "hud": hud,
                "status": (
                    f"Analyzed **{len(plans)}** ranked candidates (`engine={eng}`, `style={best.finger_subset}`, "
                    f"`fingers={flabel}`, `seed={int(grasp_seed)}`, `posture={best.unused_posture}`, "
                    f"`cam_clear={best.min_wrist_cam_clearance_m * 1000.0:.0f}mm`, "
                    f"`#0={best.topology}` on `{best.part_name}`, `Q1={best.wrench_quality.q1_score:.2f}`{vf_note}, "
                    f"`V={int(best.sim_verified)}`, `{best.planning_ms:.0f} ms`). Showing 3D scratch preview of `#0`."
                ),
            }

    def preview_grasp_candidate(self, cand_choice: Optional[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        with self.lock:
            need_replan = not self.ranked_plans
            if not need_replan:
                with self.sim.data_lock:
                    pos_err, rot_err = self._pose_delta_from_plan_unlocked()
                    need_replan = (pos_err > 0.008) or (rot_err > 6.0)
            if need_replan:
                self.analyze_grasps(**self._last_analyze_cfg)
            idx = max(0, min(_parse_cand_index(cand_choice), len(self.ranked_plans) - 1))
            p = self.ranked_plans[idx]
            with self.sim.data_lock:
                self.replay_active = False
                self.preview_active = True
                self._load_trajectory_for_plan_unlocked(idx)
                ov, hd, wr = self._render_scratch_pose(p.q_arm_grasp, self._preview_hand_q_for_plan(p))
            flabel = format_finger_label(p.active_digits, p.engagement_level == "palm_power")
            vf_info = f" | `Wrap={p.wrap_angle_deg:.0f}°` | `Opp={p.opposition_angle_deg:.0f}°`" if p.wrap_angle_deg > 1.0 else ""
            return ov, hd, wr, (
                f"3D Preview of **#{idx}: {p.finger_subset}** ({flabel}, `{p.topology}`) on `{p.part_name}` | "
                f"`Q1={p.wrench_quality.q1_score:.2f}` | `cam_clear={p.min_wrist_cam_clearance_m * 1000.0:.0f}mm` | "
                f"`CoM Torque={p.wrench_quality.com_torque_ratio:.2f}` | `GripScale={p.grip_force_scale:.2f}`{vf_info}"
            )

    def _begin_exec_replay_unlocked(self, label: str, initial_phase: str = "Reset Home") -> None:
        if self.sim is None:
            return
        pose = self._read_target_pose_unlocked()
        init_telem: Dict[str, object] = {
            "phase": initial_phase,
            "lift_cm": 0.0,
            "peak_cm": 0.0,
            "disp_cm": 0.0,
            "total_force_N": 0.0,
            "digit_forces_5": [0.0, 0.0, 0.0, 0.0, 0.0],
            "sc": 0,
            "sh": 0,
            "max_f": 0.0,
            "obj_pos": pose["pos"].tolist() if isinstance(pose.get("pos"), np.ndarray) else [0.0, 0.0, 0.0],
            "obj_rpy": [pose.get("roll_deg", 0.0), pose.get("pitch_deg", 0.0), pose.get("yaw_deg", 0.0)],
            "is_two_sided": False,
            "opp_angle_deg": 0.0,
            "force_balance": 0.0,
            "active_digits": "--",
            "wiggle_pct": 0.0,
            "neural_reflex": False,
        }
        self._exec_replay_meta = {
            "label": str(label),
            "object": str(self.target_shape_label),
        }
        self._exec_replay_idx = 0.0
        self.replay_active = False
        self._exec_replay_frames = [
            {"qpos": self.sim.data.qpos.copy(), "telem": init_telem}
        ]

    def _append_exec_replay_frame_unlocked(self, qpos: np.ndarray, telem: Dict[str, object]) -> None:
        if len(self._exec_replay_frames) >= 2400:
            return
        self._exec_replay_frames.append(
            {
                "qpos": np.asarray(qpos, dtype=np.float64).copy(),
                "telem": dict(telem),
            }
        )

    def _run_segments_and_record_unlocked(
        self,
        segments: List[Tuple[np.ndarray, np.ndarray, str]],
        settle_targets: Optional[List[Tuple[np.ndarray, np.ndarray, int, float, str]]] = None,
        banner_sub: str = "",
        settle_free_bodies_after: bool = False,
        settle_only_if_unheld: bool = False,
        max_settle_ticks: int = 25,
        record_video: bool = True,
        on_frame: Optional[Callable[[Dict[str, object]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        step_delay_s: float = 0.0,
        use_neural_reflex: Optional[bool] = None,
        skill: str = "pick",
        initial_brain_ctx: Optional[Dict[str, object]] = None,
        step_delay_fn: Optional[Callable[[], float]] = None,
        record_replay: bool = False,
        frame_recorder_cb: Optional[Callable[[Dict[str, object]], None]] = None,
    ) -> Dict[str, object]:
        """Executes joint trajectories through TactileSafetyShield, optionally streaming telemetry or saving MP4."""
        with self.sim.data_lock:
            bid = int(self.sim.model.body(self.target_body_name).id)
            flex_info = self._target_flex_info_unlocked()
            obj_init = self._target_world_pos_unlocked()
            q25_init = self.sim.data.actuator_length[self.sim.all_actuator_ids_25d].copy().astype(np.float32)
            self.shield.reset(q25_init)
            self._ensure_audit_maps_unlocked()

        from evolution.physics_audit import audit_contact_opposition_cpu

        brain_active = self._should_activate_neural_reflex_unlocked(use_neural_reflex, skill=skill)
        bookmarks_carried_in = 0
        if brain_active:
            from evolution.tactile_engine import (
                BOOKMARK_PHASE_TO_SLOT,
                TactileEngineState,
                apply_reflex_and_wiggle,
                build_sensor_obs_148d_cpu,
            )

            brain = self._eggroll_brain
            brain_dev = self._eggroll_device
            can_carry = (
                isinstance(initial_brain_ctx, dict)
                and initial_brain_ctx.get("brain_id") == id(brain)
                and initial_brain_ctx.get("object_body") == self.target_body_name
                and initial_brain_ctx.get("brain_state") is not None
            )
            if can_carry:
                src_st = initial_brain_ctx["brain_state"]
                brain_state = TactileEngineState(
                    h_mingru=src_st.h_mingru.detach().clone().to(brain_dev),
                    k_ring=src_st.k_ring.detach().clone().to(brain_dev),
                    v_ring=src_st.v_ring.detach().clone().to(brain_dev),
                    ring_valid=src_st.ring_valid.detach().clone().to(brain_dev),
                    k_bm=src_st.k_bm.detach().clone().to(brain_dev),
                    v_bm=src_st.v_bm.detach().clone().to(brain_dev),
                    bm_valid=src_st.bm_valid.detach().clone().to(brain_dev),
                    step_idx=src_st.step_idx.detach().clone().to(brain_dev),
                )
                src_tl = initial_brain_ctx.get("prev_touch_log")
                src_nd = initial_brain_ctx.get("prev_nudge_25")
                prev_touch_log = (
                    src_tl.detach().clone().to(brain_dev)
                    if src_tl is not None
                    else torch.zeros((1, 28), dtype=torch.float32, device=brain_dev)
                )
                prev_nudge_25 = (
                    src_nd.detach().clone().to(brain_dev)
                    if src_nd is not None
                    else torch.zeros((1, 25), dtype=torch.float32, device=brain_dev)
                )
                tick_count = int(initial_brain_ctx.get("tick_count", 0))
                bookmarks_carried_in = int(brain_state.bm_valid.sum().item())
                log_event(
                    "studio.neural",
                    "brain_state_carried",
                    f"Carried {bookmarks_carried_in} Phase Bookmark(s) into skill='{skill}'",
                    level=logging.DEBUG,
                    skill=skill,
                    bookmarks_carried_in=bookmarks_carried_in,
                    step_idx=int(brain_state.step_idx.item()),
                )
            else:
                brain_state = brain.init_state(1, device=brain_dev, dtype=torch.float32)
                prev_touch_log = torch.zeros((1, 28), dtype=torch.float32, device=brain_dev)
                prev_nudge_25 = torch.zeros((1, 25), dtype=torch.float32, device=brain_dev)
                tick_count = 0
            dt_tick = float(self.sim.model.opt.timestep) * 10.0
            wiggle_hz = 8.0
        else:
            brain = None
            brain_dev = "cpu"
            brain_state = None
            prev_touch_log = None
            prev_nudge_25 = None
            dt_tick = 0.02
            wiggle_hz = 8.0
            tick_count = 0

        frames_rgb: List[np.ndarray] = []
        peak_z = float(obj_init[2])
        ep_sc = 0
        ep_sh = 0
        max_f = 0.0
        max_target_f = 0.0
        peak_wiggle_pct = 0.0
        lift_two_sided_ticks = 0
        lift_total_ticks = 0
        last_audit = None

        phase_summaries: List[Dict[str, object]] = []
        cur_phase_acc: Optional[Dict[str, object]] = None
        all_shield_reasons: List[str] = []
        all_sc_pairs: List[object] = []
        max_arm_track_err = 0.0
        max_hand_track_err = 0.0
        descend_probe_xy_drift_cm = 0.0
        prev_tick_force_N = 0.0
        rec_data = mujoco.MjData(self.sim.model) if frame_recorder_cb is not None else None

        def _flush_phase_acc() -> None:
            nonlocal cur_phase_acc
            if cur_phase_acc is None or int(cur_phase_acc["ticks"]) <= 0:
                cur_phase_acc = None
                return
            tks = int(cur_phase_acc["ticks"])
            summary_row = {
                "phase": cur_phase_acc["phase"],
                "ticks": tks,
                "end_lift_cm": round(float(cur_phase_acc["end_lift_cm"]), 2),
                "peak_lift_cm": round(float(cur_phase_acc["peak_lift_cm"]), 2),
                "max_xy_drift_cm": round(float(cur_phase_acc["max_xy_drift_cm"]), 2),
                "peak_force_N": round(float(cur_phase_acc["peak_force_N"]), 2),
                "mean_force_N": round(float(cur_phase_acc["sum_force_N"]) / float(tks), 2),
                "two_sided_ticks": int(cur_phase_acc["two_sided_ticks"]),
                "max_opp_deg": round(float(cur_phase_acc["max_opp_deg"]), 1),
                "peak_wiggle_pct": round(float(cur_phase_acc["peak_wiggle_pct"]), 1),
                "max_arm_err": round(float(cur_phase_acc["max_arm_err"]), 3),
                "max_hand_err": round(float(cur_phase_acc["max_hand_err"]), 3),
                "sc_ticks": int(cur_phase_acc["sc_ticks"]),
                "shield_ticks": int(cur_phase_acc["shield_ticks"]),
            }
            phase_summaries.append(summary_row)
            log_event(
                "studio.exec",
                "phase_summary",
                (
                    f"Phase '{summary_row['phase']}' ({tks} ticks): lift={summary_row['end_lift_cm']:+.1f}cm "
                    f"drift={summary_row['max_xy_drift_cm']:.1f}cm Fmax={summary_row['peak_force_N']:.1f}N "
                    f"2S={summary_row['two_sided_ticks']}/{tks} opp={summary_row['max_opp_deg']:.0f}deg "
                    f"SC={summary_row['sc_ticks']} SH={summary_row['shield_ticks']}"
                ),
                level=logging.DEBUG,
                **summary_row,
            )
            cur_phase_acc = None

        def _tick(
            qa_1d: np.ndarray,
            qh_1d: np.ndarray,
            phase_lbl: str,
            phase_prog: float = 0.5,
            is_seg_end: bool = False,
        ) -> None:
            nonlocal peak_z, ep_sc, ep_sh, max_f, max_target_f, brain_state, prev_touch_log, prev_nudge_25
            nonlocal tick_count, peak_wiggle_pct, lift_two_sided_ticks, lift_total_ticks, last_audit
            nonlocal cur_phase_acc, max_arm_track_err, max_hand_track_err, descend_probe_xy_drift_cm, prev_tick_force_N
            with self.sim.data_lock:
                q25 = self.sim.data.actuator_length[self.sim.all_actuator_ids_25d].copy().astype(np.float32)
                obs = self.sim.tactile_suite.read(self.sim.data)
                sc_info = obs.self_collision
                has_sc_now = bool(sc_info["has_dangerous_self_collision"])
                if has_sc_now:
                    ep_sc += 1
                    for pair_item in sc_info.get("dangerous_pairs", []):
                        if pair_item not in all_sc_pairs and len(all_sc_pairs) < 8:
                            all_sc_pairs.append(pair_item)
                    log_anomaly(
                        "studio.exec",
                        "DANGEROUS_SELF_COLLISION",
                        f"Self-collision during '{phase_lbl}': pairs={sc_info.get('dangerous_pairs', [])} F={sc_info.get('max_dangerous_self_force_N', 0.0):.2f}N",
                        severity="WARNING",
                        rate_limit_key=f"sc:{phase_lbl}",
                        min_interval_s=0.35,
                        phase=phase_lbl,
                        dangerous_pairs=sc_info.get("dangerous_pairs", []),
                        max_sc_force_N=round(float(sc_info.get("max_dangerous_self_force_N", 0.0)), 3),
                    )
                max_f = max(max_f, obs.total_hand_normal_force)

                base_25 = np.concatenate([qa_1d, qh_1d]).astype(np.float64)
                wiggle_pct = 0.0
                if brain_active and brain is not None and brain_state is not None:
                    pid = self._phase_id_for_label(phase_lbl)
                    wiggle_rad = 2.0 * math.pi * wiggle_hz * (float(tick_count) * dt_tick)
                    base_t = torch.tensor(base_25, dtype=torch.float32, device=brain_dev).unsqueeze(0)
                    cur_t = torch.tensor(q25, dtype=torch.float32, device=brain_dev).unsqueeze(0)
                    with torch.no_grad():
                        obs_148, prev_touch_log = build_sensor_obs_148d_cpu(
                            self.sim.data,
                            self._sensor_layout,
                            prev_touch_log,
                            base_t,
                            phase_progress=float(phase_prog),
                            wiggle_phase_rad=float(wiggle_rad),
                            device=brain_dev,
                        )
                        pid_t = torch.tensor([pid], dtype=torch.int64, device=brain_dev)
                        wig_t = torch.tensor([wiggle_rad], dtype=torch.float32, device=brain_dev)
                        raw_28, brain_state = brain.step(obs_148, pid_t, brain_state)
                        cmd_25_t, prev_nudge_25, dials_3, _ = apply_reflex_and_wiggle(
                            raw_28,
                            base_t,
                            cur_t,
                            prev_nudge_25,
                            pid_t,
                            wig_t,
                            self._sensor_layout,
                        )
                        if is_seg_end and pid in BOOKMARK_PHASE_TO_SLOT:
                            brain_state = brain.save_phase_bookmark(
                                brain_state, slot_idx=BOOKMARK_PHASE_TO_SLOT[pid]
                            )
                    target_25 = cmd_25_t[0].detach().cpu().numpy().astype(np.float64)
                    wiggle_pct = float(dials_3[0].mean().item()) * 100.0
                    peak_wiggle_pct = max(peak_wiggle_pct, wiggle_pct)
                    tick_count += 1
                else:
                    target_25 = base_25

                safe_25d, trig, sh_reason = self.shield.filter_action(target_25, q25, obs)
                if trig:
                    ep_sh += 1
                    if sh_reason not in all_shield_reasons:
                        all_shield_reasons.append(sh_reason)
                lbl_low_tick = phase_lbl.lower()
                is_carrying_tick = any(
                    k in lbl_low_tick for k in ("lift", "hold", "place", "carry", "lower", "move")
                ) and not any(k in lbl_low_tick for k in ("retreat", "release", "retract"))
                if getattr(self.sim, "has_head_gimbal", False):
                    dt_head = max(1e-3, float(self.sim.model.opt.timestep) * 10.0)
                    head_cmd_3d = self.head_controller.compute_action(
                        self.sim.model,
                        self.sim.data,
                        target_obj_pos=self._target_world_pos_unlocked(),
                        carrying=is_carrying_tick,
                        dt=dt_head,
                    )
                else:
                    head_cmd_3d = np.zeros(3, dtype=np.float32)
                self.sim.apply_action(
                    safe_25d[:7],
                    safe_25d[7:],
                    infer_enabled=True,
                    head_action_3d=(head_cmd_3d if getattr(self.sim, "has_head_gimbal", False) else None),
                )
            cur_delay = max(0.0, float(step_delay_fn())) if step_delay_fn is not None else max(0.0, float(step_delay_s))
            if cur_delay >= 0.032:
                n_batches = 10 if cur_delay >= 0.08 else 5
                sub_steps = 10 // n_batches
                dt_sub = cur_delay / float(n_batches)
                for b_idx in range(n_batches):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    with self.sim.data_lock:
                        for _ in range(sub_steps):
                            mujoco.mj_step(self.sim.model, self.sim.data)
                        if self._viewer is not None:
                            self._viewer.sync()
                    if on_frame is not None and b_idx < (n_batches - 1):
                        on_frame({"_refresh_only": True})
                    if dt_sub > 0.0:
                        time.sleep(dt_sub)
                stepped_outside = True
            else:
                stepped_outside = False

            with self.sim.data_lock:
                if not stepped_outside:
                    for _ in range(10):
                        mujoco.mj_step(self.sim.model, self.sim.data)
                    if self._viewer is not None:
                        self._viewer.sync()
                qpos_snap = self.sim.data.qpos.copy()

                audit = (
                    self._audit_flex_contact_opposition_unlocked(flex_info[0])
                    if flex_info is not None
                    else audit_contact_opposition_cpu(
                        self.sim.model,
                        self.sim.data,
                        bid,
                        geom_to_digit=self._hand_geom_to_digit,
                    )
                )
                last_audit = audit
                max_target_f = max(max_target_f, float(audit.total_contact_force_N))
                lbl_low = phase_lbl.lower()
                if "lift" in lbl_low or "hold" in lbl_low:
                    lift_total_ticks += 1
                    if audit.is_two_sided:
                        lift_two_sided_ticks += 1

                obj_now = self._target_world_pos_unlocked()
                q_now = self.sim.data.xquat[bid].copy()
                q25_after = self.sim.data.actuator_length[self.sim.all_actuator_ids_25d].copy().astype(np.float64)
                hq_3d, hdq_3d = self.sim.get_head_camera_state()
                q28_after = np.concatenate([q25_after.astype(np.float32), hq_3d])
                dq28_after = np.concatenate([
                    self.sim.data.actuator_velocity[self.sim.all_actuator_ids_25d].copy().astype(np.float32),
                    hdq_3d,
                ])
                gaze_diag = compute_arm_framing_diagnostics(
                    self.sim.model,
                    self.sim.data,
                    target_obj_pos=obj_now,
                    carrying=is_carrying_tick,
                )
                peak_z = max(peak_z, float(obj_now[2]))
                if (not np.all(np.isfinite(obj_now))) or (not np.all(np.isfinite(q25_after))):
                    log_anomaly(
                        "studio.exec",
                        "NON_FINITE_SIM_STATE",
                        f"Detected NaN/Inf in MuJoCo state during '{phase_lbl}'",
                        severity="ERROR",
                        rate_limit_key="nan_state",
                        min_interval_s=1.0,
                        phase=phase_lbl,
                    )
                if frame_recorder_cb is not None and rec_data is not None:
                    rec_data.qpos[:] = self.sim.data.qpos[:]
                    rec_data.qvel[:] = self.sim.data.qvel[:]
                    rec_data.ctrl[:] = self.sim.data.ctrl[:]
                    if self.sim.model.nmocap > 0:
                        rec_data.mocap_pos[:] = self.sim.data.mocap_pos[:]
                        rec_data.mocap_quat[:] = self.sim.data.mocap_quat[:]
                    mujoco.mj_forward(self.sim.model, rec_data)
                    rec_payload = {
                        "qpos_28d": q28_after,
                        "qvel_28d": dq28_after,
                        "action_28d": np.concatenate([
                            safe_25d.astype(np.float32),
                            head_cmd_3d.astype(np.float32),
                        ]),
                        "tactile_obs": obs,
                        "phase_lbl": phase_lbl,
                        "carrying": bool(is_carrying_tick),
                        "target_obj_pos": obj_now.copy(),
                        "gaze_diag": gaze_diag,
                        "sim_data": rec_data,
                    }
                else:
                    rec_payload = None
                ov = (
                    self.renderer.render(
                        self.sim.data,
                        cam=self.overview_cam,
                        scene_option=self.vis_option,
                        overlay_scene=self._get_overlay_for_data_unlocked(self.sim.data),
                    )
                    if record_video
                    else None
                )
                wr = self.renderer.render(self.sim.data, cam="wrist_camera", scene_option=self.vis_option) if record_video else None

            if frame_recorder_cb is not None and rec_payload is not None:
                frame_recorder_cb(rec_payload)

            obj_rpy = Rotation.from_quat([q_now[1], q_now[2], q_now[3], q_now[0]]).as_euler("xyz", degrees=True)
            lift_cm = (float(obj_now[2]) - float(obj_init[2])) * 100.0
            disp_cm = float(np.linalg.norm(obj_now[:2] - obj_init[:2])) * 100.0
            arm_err = float(np.max(np.abs(target_25[:7] - q25_after[:7])))
            hand_err = float(np.max(np.abs(target_25[7:] - q25_after[7:])))
            max_arm_track_err = max(max_arm_track_err, arm_err)
            max_hand_track_err = max(max_hand_track_err, hand_err)
            if "descend" in lbl_low or ("contact" in lbl_low and "feel" in lbl_low):
                descend_probe_xy_drift_cm = max(descend_probe_xy_drift_cm, disp_cm)
            if ("lift" in lbl_low or "hold" in lbl_low) and prev_tick_force_N >= 1.0 and obs.total_hand_normal_force < 0.1:
                log_anomaly(
                    "studio.exec",
                    "LIFT_CONTACT_LOST",
                    f"Hand normal contact dropped from {prev_tick_force_N:.2f}N to {obs.total_hand_normal_force:.2f}N during '{phase_lbl}' (lift={lift_cm:+.1f}cm)",
                    severity="WARNING",
                    rate_limit_key=f"drop_contact:{phase_lbl}",
                    min_interval_s=0.5,
                    phase=phase_lbl,
                    lift_cm=round(lift_cm, 2),
                )
            if ("squeeze" in lbl_low or "lift" in lbl_low) and arm_err > 0.35:
                log_anomaly(
                    "studio.exec",
                    "HIGH_JOINT_TRACKING_ERROR",
                    f"Large arm tracking lag {arm_err:.3f} rad during '{phase_lbl}'",
                    severity="WARNING",
                    rate_limit_key=f"arm_err:{phase_lbl}",
                    min_interval_s=0.5,
                    phase=phase_lbl,
                    arm_err_rad=round(arm_err, 3),
                )
            prev_tick_force_N = float(obs.total_hand_normal_force)

            if cur_phase_acc is None or cur_phase_acc["phase"] != phase_lbl:
                _flush_phase_acc()
                cur_phase_acc = {
                    "phase": phase_lbl,
                    "ticks": 0,
                    "end_lift_cm": lift_cm,
                    "peak_lift_cm": lift_cm,
                    "max_xy_drift_cm": disp_cm,
                    "peak_force_N": 0.0,
                    "sum_force_N": 0.0,
                    "two_sided_ticks": 0,
                    "max_opp_deg": 0.0,
                    "peak_wiggle_pct": 0.0,
                    "max_arm_err": 0.0,
                    "max_hand_err": 0.0,
                    "sc_ticks": 0,
                    "shield_ticks": 0,
                }
            cur_phase_acc["ticks"] = int(cur_phase_acc["ticks"]) + 1
            cur_phase_acc["end_lift_cm"] = lift_cm
            cur_phase_acc["peak_lift_cm"] = max(float(cur_phase_acc["peak_lift_cm"]), lift_cm)
            cur_phase_acc["max_xy_drift_cm"] = max(float(cur_phase_acc["max_xy_drift_cm"]), disp_cm)
            cur_phase_acc["peak_force_N"] = max(float(cur_phase_acc["peak_force_N"]), float(obs.total_hand_normal_force))
            cur_phase_acc["sum_force_N"] = float(cur_phase_acc["sum_force_N"]) + float(obs.total_hand_normal_force)
            if audit.is_two_sided:
                cur_phase_acc["two_sided_ticks"] = int(cur_phase_acc["two_sided_ticks"]) + 1
            cur_phase_acc["max_opp_deg"] = max(float(cur_phase_acc["max_opp_deg"]), float(audit.opposition_angle_deg))
            cur_phase_acc["peak_wiggle_pct"] = max(float(cur_phase_acc["peak_wiggle_pct"]), float(wiggle_pct))
            cur_phase_acc["max_arm_err"] = max(float(cur_phase_acc["max_arm_err"]), arm_err)
            cur_phase_acc["max_hand_err"] = max(float(cur_phase_acc["max_hand_err"]), hand_err)
            if has_sc_now:
                cur_phase_acc["sc_ticks"] = int(cur_phase_acc["sc_ticks"]) + 1
            if trig:
                cur_phase_acc["shield_ticks"] = int(cur_phase_acc["shield_ticks"]) + 1

            digit_forces = [
                float(obs.zones[i, 3] + obs.zones[i + 5, 3] + obs.zones[i + 10, 3]) for i in range(5)
            ]
            active_str = "+".join(audit.active_digit_names) if audit.active_digit_names else "--"
            telem = {
                "phase": phase_lbl,
                "lift_cm": lift_cm,
                "peak_cm": (float(peak_z) - float(obj_init[2])) * 100.0,
                "disp_cm": disp_cm,
                "total_force_N": float(obs.total_hand_normal_force),
                "digit_forces_5": digit_forces,
                "sc": int(ep_sc),
                "sh": int(ep_sh),
                "max_f": float(max_f),
                "obj_pos": obj_now.tolist(),
                "obj_rpy": [round(float(obj_rpy[0]), 1), round(float(obj_rpy[1]), 1), round(float(obj_rpy[2]), 1)],
                "is_two_sided": bool(audit.is_two_sided),
                "opp_angle_deg": float(audit.opposition_angle_deg),
                "force_balance": float(audit.force_balance_ratio),
                "active_digits": active_str,
                "wiggle_pct": float(wiggle_pct),
                "neural_reflex": bool(brain_active),
                "head_deg_3d": [round(float(math.degrees(float(x))), 1) for x in hq_3d],
                "head_auto_track": bool(self.head_controller.enabled),
                "hand_uv": [round(float(gaze_diag["hand_uv"][0]), 3), round(float(gaze_diag["hand_uv"][1]), 3)],
                "arm_visible_fraction": round(float(gaze_diag["arm_visible_fraction"]), 3),
            }
            self.last_telemetry = telem
            if record_replay:
                self._append_exec_replay_frame_unlocked(qpos_snap, telem)
            if on_frame is not None:
                on_frame(telem)
            if record_video and ov is not None and wr is not None:
                two_tag = "2S:Y" if audit.is_two_sided else "2S:N"
                frames_rgb.append(
                    _make_hud_frame(
                        ov,
                        wr,
                        f"{self.target_shape_label} | {phase_lbl}",
                        banner_sub,
                        f"Lift:{lift_cm:+.1f}cm {two_tag}({audit.opposition_angle_deg:.0f}deg) Wig:{wiggle_pct:.0f}% SC:{ep_sc}",
                    )
                )
            if (not stepped_outside) and cur_delay > 0.0:
                time.sleep(float(cur_delay))

        cancelled = False
        for seg_idx, (qa_mat, qh_mat, lbl) in enumerate(segments):
            n_seg = len(qa_mat)
            for k in range(n_seg):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                _tick(
                    qa_mat[k],
                    qh_mat[k],
                    lbl,
                    phase_prog=float(k + 1) / float(max(1, n_seg)),
                    is_seg_end=(k == n_seg - 1),
                )
            if cancelled:
                break
            if settle_targets and seg_idx < len(settle_targets) and settle_targets[seg_idx] is not None:
                t_a, t_h, max_t, tol, s_lbl = settle_targets[seg_idx]
                for sk in range(max_t):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    with self.sim.data_lock:
                        q25_now = self.sim.data.actuator_length[self.sim.all_actuator_ids_25d].copy()
                    if float(np.max(np.abs(q25_now[:7] - t_a))) <= tol:
                        break
                    _tick(t_a, t_h, s_lbl, phase_prog=float(sk + 1) / float(max(1, max_t)), is_seg_end=False)
            if cancelled:
                break

        if (not cancelled) and settle_free_bodies_after and segments:
            qa_end = segments[-1][0][-1]
            qh_end = segments[-1][1][-1]
            with self.sim.data_lock:
                held_in_hand = self._body_has_contact_unlocked(bid, other_body_ids=self.synth.hand_body_ids)
            if not (settle_only_if_unheld and held_in_hand):
                for sk in range(int(max_settle_ticks)):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    with self.sim.data_lock:
                        settled_now = self._all_free_bodies_grounded_and_settled_unlocked(
                            lin_tol=0.012, ang_tol=0.10, gap_tol=0.006
                        )
                    if settled_now:
                        break
                    _tick(qa_end, qh_end, "Settle", phase_prog=1.0, is_seg_end=False)
        _flush_phase_acc()

        mp4_path = ""
        if record_video and frames_rgb:
            os.makedirs(GUI_ROLLOUT_DIR, exist_ok=True)
            mp4_path = os.path.join(GUI_ROLLOUT_DIR, f"rollout_{int(time.time() * 1000)}.mp4")
            _encode_browser_mp4(frames_rgb, mp4_path, fps=20)
            _prune_rollouts(GUI_ROLLOUT_DIR, keep=6)
            self.last_video_path = mp4_path

        with self.sim.data_lock:
            obj_final = self._target_world_pos_unlocked()
            ov, hd, wr = self._render_triplet_unlocked()
        final_two_s = bool(last_audit.is_two_sided) if last_audit is not None else False
        final_opp = float(last_audit.opposition_angle_deg) if last_audit is not None else 0.0
        final_digs = "+".join(last_audit.active_digit_names) if (last_audit is not None and last_audit.active_digit_names) else "--"
        lift_two_s_frac = float(lift_two_sided_ticks) / float(max(1, lift_total_ticks))
        bookmarks_valid_out = int(brain_state.bm_valid.sum().item()) if (brain_active and brain_state is not None) else 0
        final_brain_ctx = (
            {
                "brain_id": id(brain),
                "object_body": self.target_body_name,
                "brain_state": brain_state,
                "prev_touch_log": prev_touch_log,
                "prev_nudge_25": prev_nudge_25,
                "tick_count": int(tick_count),
            }
            if (brain_active and brain_state is not None and (not cancelled))
            else None
        )
        return {
            "video": mp4_path,
            "overview": ov,
            "head": hd,
            "wrist": wr,
            "lift_cm": (float(obj_final[2]) - float(obj_init[2])) * 100.0,
            "peak_cm": (float(peak_z) - float(obj_init[2])) * 100.0,
            "disp_cm": float(np.linalg.norm(obj_final[:2] - obj_init[:2])) * 100.0,
            "sc": ep_sc,
            "sh": ep_sh,
            "max_f": max_f,
            "max_target_f": float(max_target_f),
            "cancelled": cancelled,
            "final_two_sided": final_two_s,
            "final_opp_deg": final_opp,
            "final_active_digits": final_digs,
            "lift_two_sided_frac": lift_two_s_frac,
            "peak_wiggle_pct": float(peak_wiggle_pct),
            "neural_reflex_used": bool(brain_active),
            "bookmarks_carried_in": int(bookmarks_carried_in),
            "bookmarks_valid_out": int(bookmarks_valid_out),
            "final_brain_ctx": final_brain_ctx,
            "phase_summaries": phase_summaries,
            "shield_reasons": all_shield_reasons,
            "sc_pairs": all_sc_pairs,
            "max_arm_track_err": float(max_arm_track_err),
            "max_hand_track_err": float(max_hand_track_err),
            "descend_probe_xy_drift_cm": float(descend_probe_xy_drift_cm),
        }

    def execute_pick(
        self,
        cand_choice: Optional[str] = None,
        also_place: bool = False,
        place_x: float = -0.125,
        place_y: float = 0.0,
        place_z: float = -0.05,
        place_clearance: float = 0.11,
        record_video: bool = True,
        on_frame: Optional[Callable[[Dict[str, object]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        step_delay_s: float = 0.0,
        topology_filter: Optional[str] = None,
        verify_in_sim: Optional[bool] = None,
        top_k_verify: Optional[int] = None,
        grip_override_enabled: Optional[bool] = None,
        grip_override_val: Optional[float] = None,
        max_attempts: int = 1,
        grasp_seed: Optional[int] = None,
        grip_style: Optional[str] = None,
        unused_posture: Optional[str] = None,
        grasp_engine: Optional[str] = None,
        vf_field_type: Optional[str] = None,
        vf_solver: Optional[str] = None,
        vf_preset: Optional[str] = None,
        vf_decay_lambda: Optional[float] = None,
        vf_oppose_weight: Optional[float] = None,
        vf_spiral_loop_weight: Optional[float] = None,
        use_neural_reflex: Optional[bool] = None,
        log_hard_case: Optional[bool] = None,
        step_delay_fn: Optional[Callable[[], float]] = None,
        record_replay: bool = True,
        replan_on_seed_change: bool = False,
        preserve_head_gaze: bool = False,
        frame_recorder_cb: Optional[Callable[[Dict[str, object]], None]] = None,
        skip_auto_replan: bool = False,
    ) -> Dict[str, object]:
        """Executes a grasp at the object's real-time pose, auto-replanning on drift and optionally retrying slips."""
        with self.lock:
            self.preview_active = False
            self.replay_active = False

            cfg = dict(self._last_analyze_cfg)
            if topology_filter is not None:
                cfg["topology_filter"] = topology_filter
            if verify_in_sim is not None:
                cfg["verify_in_sim"] = bool(verify_in_sim)
            if top_k_verify is not None:
                cfg["top_k_verify"] = int(top_k_verify)
            if grip_override_enabled is not None:
                cfg["grip_override_enabled"] = bool(grip_override_enabled)
            if grip_override_val is not None:
                cfg["grip_override_val"] = float(grip_override_val)
            if grasp_seed is not None:
                cfg["grasp_seed"] = int(grasp_seed)
            if grip_style is not None:
                cfg["grip_style"] = str(grip_style)
            if unused_posture is not None:
                cfg["unused_posture"] = str(unused_posture)
            if grasp_engine is not None:
                cfg["grasp_engine"] = str(grasp_engine)
            if vf_field_type is not None:
                cfg["vf_field_type"] = str(vf_field_type)
            if vf_solver is not None:
                cfg["vf_solver"] = str(vf_solver)
            if vf_preset is not None:
                cfg["vf_preset"] = str(vf_preset)
            if vf_decay_lambda is not None:
                cfg["vf_decay_lambda"] = float(vf_decay_lambda)
            if vf_oppose_weight is not None:
                cfg["vf_oppose_weight"] = float(vf_oppose_weight)
            if vf_spiral_loop_weight is not None:
                cfg["vf_spiral_loop_weight"] = float(vf_spiral_loop_weight)

            # Settle robot & free objects first so pose drift reflects true resting state
            with self.sim.data_lock:
                self._reset_robot_and_settle_unlocked(preserve_head_gaze=preserve_head_gaze)
                pose_now = self._read_target_pose_unlocked()
                pos_err, rot_err = self._pose_delta_from_plan_unlocked()

            if float(pose_now["z"]) < -0.15:
                log_anomaly(
                    "studio.pick",
                    "TARGET_FELL_OFF_WORKBENCH",
                    f"Target '{self.target_shape_label}' is below workbench before pick (z={pose_now['z']:.3f}m)",
                    severity="ERROR",
                    z_m=round(float(pose_now["z"]), 4),
                    pose=pose_now,
                )
                with self.sim.data_lock:
                    summary, actual_mass, actual_mu = self._object_summary_unlocked()
                    ov, hd, wr = self._render_triplet_unlocked()
                return {
                    "video": "",
                    "overview": ov,
                    "head": hd,
                    "wrist": wr,
                    "lift_cm": 0.0,
                    "peak_cm": 0.0,
                    "disp_cm": 0.0,
                    "sc": 0,
                    "sh": 0,
                    "max_f": 0.0,
                    "cancelled": False,
                    "replanned": False,
                    "attempts": 0,
                    "replan_res": None,
                    "live_pose": pose_now,
                    "summary_info": (summary, actual_mass, actual_mu),
                    "status": (
                        f"Target fallen off workbench (`z={pose_now['z']:.3f} m` at "
                        f"`[{pose_now['x']:.2f}, {pose_now['y']:.2f}]`); reset/spawn pose to re-grasp."
                    ),
                }

            replanned = False
            replan_res = None
            seed_changed = bool(
                replan_on_seed_change
                and self.ranked_plans
                and (grasp_seed is not None)
                and int(getattr(self.ranked_plans[0], "grasp_seed", -1)) != int(grasp_seed)
            )
            if (not skip_auto_replan) and ((not self.ranked_plans) or (pos_err > 0.008) or (rot_err > 6.0) or seed_changed):
                log_event(
                    "studio.pick",
                    "auto_replan_triggered",
                    (
                        f"Auto-replanning grasp for '{self.target_shape_label}' "
                        f"(has_plans={bool(self.ranked_plans)}, pos_err_mm={pos_err*1000:.1f}, rot_err_deg={rot_err:.1f}, seed_changed={seed_changed})"
                    ),
                    level=logging.INFO,
                    pos_err_mm=round(pos_err * 1000.0, 2) if math.isfinite(pos_err) else "inf",
                    rot_err_deg=round(rot_err, 2) if math.isfinite(rot_err) else "inf",
                    seed_changed=seed_changed,
                )
                if on_frame is not None:
                    on_frame({"phase": "Replanning at Live Pose..."})
                replan_res = self.analyze_grasps(**cfg, activate_preview=False)
                self.preview_active = False
                replanned = True
                idx = 0
            else:
                idx = max(0, min(_parse_cand_index(cand_choice), len(self.ranked_plans) - 1))

            total_attempts = max(1, int(max_attempts))
            attempts_run = 0
            res: Dict[str, object] = {}
            plan = self.ranked_plans[idx]

            for attempt in range(1, total_attempts + 1):
                attempts_run = attempt
                plan = self.ranked_plans[idx]
                reflex_on = self._should_activate_neural_reflex_unlocked(use_neural_reflex, skill="pick")
                log_event(
                    "studio.pick",
                    "pick_attempt_start",
                    f"Starting pick attempt {attempt}/{total_attempts} on '{self.target_shape_label}' (cand=#{idx}, topo={plan.topology}, V={plan.sim_verified}, reflex_on={reflex_on})",
                    level=logging.INFO,
                    attempt=attempt,
                    total_attempts=total_attempts,
                    cand=idx,
                    topology=plan.topology,
                    sim_verified=bool(plan.sim_verified),
                    reflex_on=bool(reflex_on),
                    use_neural_reflex_arg=use_neural_reflex,
                )
                with self.sim.data_lock:
                    self._reset_robot_only()
                    self.sim.data.ctrl[self.sim.hand_actuator_ids] = plan.q_hand_pre
                    if len(self.synth.hand_qpos_idx) > 0:
                        self.sim.data.qpos[self.synth.hand_qpos_idx] = 0.0
                        apply_hand_18d_to_qpos(self.sim.model, self.sim.data, plan.q_hand_pre)
                    mujoco.mj_forward(self.sim.model, self.sim.data)
                    if record_replay and attempt == 1:
                        self._begin_exec_replay_unlocked(f"Pick #{idx} ({plan.topology})", initial_phase="Reset Home")
                d_init = max(0.0, float(step_delay_fn())) if step_delay_fn is not None else max(0.0, float(step_delay_s))
                if on_frame is not None:
                    on_frame({"phase": "Reset Home"})
                if d_init > 0.0 and not (cancel_event is not None and cancel_event.is_set()):
                    time.sleep(min(0.06, max(0.03, d_init)))

                kf_arms = getattr(plan, "keyframe_arm_waypoints", None)
                kf_hands = getattr(plan, "keyframe_hand_waypoints", None)
                kf_g_idx = int(getattr(plan, "grasp_keyframe_idx", -1))
                use_kf_exec = bool(
                    kf_arms is not None
                    and kf_hands is not None
                    and len(kf_arms) >= 2
                    and len(kf_arms) == len(kf_hands)
                    and 0 <= kf_g_idx < len(kf_arms)
                )

                start_arm = self.synth.planner.FRANKA_HOME.copy()
                if use_kf_exec:
                    q_arm_kf0 = np.asarray(kf_arms[0], dtype=np.float64).reshape(7)
                    q_hand_kf0 = np.asarray(kf_hands[0], dtype=np.float64).reshape(18)
                    n_trans = max(24, int(math.ceil(float(np.max(np.abs(q_arm_kf0 - start_arm))) / 0.045)))
                    arm_transit = _cosine_interp(start_arm, q_arm_kf0, n_trans)
                    segments = [(arm_transit, np.tile(q_hand_kf0, (n_trans, 1)), "Transit PreGrasp")]
                    settle_targets = [(q_arm_kf0, q_hand_kf0, 12, 0.03, "Settle Pre")]

                    for ki in range(0, kf_g_idx):
                        qa0 = np.asarray(kf_arms[ki], dtype=np.float64).reshape(7)
                        qa1 = np.asarray(kf_arms[ki + 1], dtype=np.float64).reshape(7)
                        qh0 = np.asarray(kf_hands[ki], dtype=np.float64).reshape(18)
                        qh1 = np.asarray(kf_hands[ki + 1], dtype=np.float64).reshape(18)
                        if ki == kf_g_idx - 1:
                            # Keep last pre-grasp hand posture before Contact/Squeeze closure
                            qh_end = qh0
                            lbl_seg = "Descend"
                            n_seg = 16
                        else:
                            qh_end = qh1
                            lbl_seg = f"KF Approach {ki + 1}"
                            n_seg = 12
                        segments.append((_cosine_interp(qa0, qa1, n_seg), _cosine_interp(qh0, qh_end, n_seg), lbl_seg))
                        settle_targets.append((qa1, qh_end, 6, 0.03, "Settle Grasp") if ki == kf_g_idx - 1 else None)

                    q_arm_g = np.asarray(kf_arms[kf_g_idx], dtype=np.float64).reshape(7)
                    q_h_close_start = (
                        np.asarray(kf_hands[kf_g_idx - 1], dtype=np.float64).reshape(18)
                        if kf_g_idx > 0
                        else plan.q_hand_pre
                    )
                    if reflex_on:
                        q_hand_probe = 0.55 * q_h_close_start + 0.45 * plan.q_hand_grasp
                        segments.append((np.tile(q_arm_g, (8, 1)), _cosine_interp(q_h_close_start, q_hand_probe, 8), "Contact & Feel"))
                        segments.append((np.tile(q_arm_g, (16, 1)), _cosine_interp(q_hand_probe, plan.q_hand_grasp, 16), "Squeeze Close"))
                        settle_targets.extend([None, None])
                    else:
                        segments.append((np.tile(q_arm_g, (16, 1)), _cosine_interp(q_h_close_start, plan.q_hand_grasp, 16), "Squeeze Close"))
                        settle_targets.append(None)

                    for ki in range(kf_g_idx, len(kf_arms) - 1):
                        qa0 = np.asarray(kf_arms[ki], dtype=np.float64).reshape(7)
                        qa1 = np.asarray(kf_arms[ki + 1], dtype=np.float64).reshape(7)
                        n_seg = 12 if ki == kf_g_idx and (len(kf_arms) - 1 - kf_g_idx) >= 2 else 18
                        lbl_seg = "Squeeze" if (ki == kf_g_idx and (len(kf_arms) - 1 - kf_g_idx) >= 2) else "Lift"
                        segments.append((_cosine_interp(qa0, qa1, n_seg), np.tile(plan.q_hand_grasp, (n_seg, 1)), lbl_seg))
                        settle_targets.append(None)

                    q_arm_l = np.asarray(kf_arms[-1], dtype=np.float64).reshape(7)
                    segments.append((np.tile(q_arm_l, (6, 1)), np.tile(plan.q_hand_grasp, (6, 1)), "Hold"))
                    settle_targets.append(None)
                else:
                    wpts = getattr(plan, "arm_transit_waypoints", None)
                    if wpts is not None and len(wpts) >= 2:
                        arm_parts = []
                        for wi in range(len(wpts) - 1):
                            seg_n = max(4, int(math.ceil(float(np.max(np.abs(wpts[wi + 1] - wpts[wi]))) / 0.035)))
                            seg = _cosine_interp(np.asarray(wpts[wi], dtype=np.float64), np.asarray(wpts[wi + 1], dtype=np.float64), seg_n)
                            arm_parts.append(seg if wi == len(wpts) - 2 else seg[:-1])
                        arm_transit = np.concatenate(arm_parts, axis=0)
                        n_trans = int(arm_transit.shape[0])
                    else:
                        n_trans = max(28, int(math.ceil(float(np.max(np.abs(plan.q_arm_pre - start_arm))) / 0.045)))
                        arm_transit = _cosine_interp(start_arm, plan.q_arm_pre, n_trans)
                    if reflex_on:
                        q_hand_probe = 0.55 * plan.q_hand_pre + 0.45 * plan.q_hand_grasp
                        segments = [
                            (arm_transit, np.tile(plan.q_hand_pre, (n_trans, 1)), "Transit PreGrasp"),
                            (_cosine_interp(plan.q_arm_pre, plan.q_arm_grasp, 18), np.tile(plan.q_hand_pre, (18, 1)), "Descend"),
                            (np.tile(plan.q_arm_grasp, (8, 1)), _cosine_interp(plan.q_hand_pre, q_hand_probe, 8), "Contact & Feel"),
                            (np.tile(plan.q_arm_grasp, (16, 1)), _cosine_interp(q_hand_probe, plan.q_hand_grasp, 16), "Squeeze Close"),
                            (_cosine_interp(plan.q_arm_grasp, plan.q_arm_lift, 22), np.tile(plan.q_hand_grasp, (22, 1)), "Lift"),
                            (np.tile(plan.q_arm_lift, (6, 1)), np.tile(plan.q_hand_grasp, (6, 1)), "Hold"),
                        ]
                        settle_targets = [
                            (plan.q_arm_pre, plan.q_hand_pre, 16, 0.03, "Settle Pre"),
                            (plan.q_arm_grasp, plan.q_hand_pre, 6, 0.03, "Settle Grasp"),
                            None,
                            None,
                            None,
                            None,
                        ]
                    else:
                        segments = [
                            (arm_transit, np.tile(plan.q_hand_pre, (n_trans, 1)), "Transit PreGrasp"),
                            (_cosine_interp(plan.q_arm_pre, plan.q_arm_grasp, 18), np.tile(plan.q_hand_pre, (18, 1)), "Descend"),
                            (np.tile(plan.q_arm_grasp, (16, 1)), _cosine_interp(plan.q_hand_pre, plan.q_hand_grasp, 16), "Squeeze Close"),
                            (_cosine_interp(plan.q_arm_grasp, plan.q_arm_lift, 22), np.tile(plan.q_hand_grasp, (22, 1)), "Lift"),
                            (np.tile(plan.q_arm_lift, (6, 1)), np.tile(plan.q_hand_grasp, (6, 1)), "Hold"),
                        ]
                        settle_targets = [
                            (plan.q_arm_pre, plan.q_hand_pre, 16, 0.03, "Settle Pre"),
                            (plan.q_arm_grasp, plan.q_hand_pre, 6, 0.03, "Settle Grasp"),
                            None,
                            None,
                            None,
                        ]
                sub = f"Pick #{idx} {plan.topology} | Q1={plan.wrench_quality.q1_score:.2f} scale={plan.grip_force_scale:.2f}"
                res = self._run_segments_and_record_unlocked(
                    segments,
                    settle_targets=settle_targets,
                    banner_sub=sub,
                    settle_free_bodies_after=True,
                    settle_only_if_unheld=True,
                    max_settle_ticks=25,
                    record_video=record_video,
                    on_frame=on_frame,
                    cancel_event=cancel_event,
                    step_delay_s=step_delay_s,
                    use_neural_reflex=reflex_on,
                    skill="pick",
                    step_delay_fn=step_delay_fn,
                    record_replay=record_replay,
                    frame_recorder_cb=frame_recorder_cb,
                )
                final_ctx = res.pop("final_brain_ctx", None)
                self._held_brain_ctx = final_ctx if (not res.get("cancelled")) else None
                self.last_held_hand_q = plan.q_hand_grasp.copy()
                self.last_held_hand_pre_q = plan.q_hand_pre.copy()

                if res.get("cancelled") or attempt >= total_attempts:
                    break

                with self.sim.data_lock:
                    bid = int(self.sim.model.body(self.target_body_name).id)
                    held_in_hand = self._body_has_contact_unlocked(bid, other_body_ids=self.synth.hand_body_ids)
                if held_in_hand and float(res.get("lift_cm", 0.0)) >= 4.0:
                    break

                # Slip / failed lift -> settle to new resting pose and re-plan with forced micro-sim verification
                log_anomaly(
                    "studio.pick",
                    "PICK_ATTEMPT_FAILED_RETRYING",
                    f"Pick attempt {attempt}/{total_attempts} failed for '{self.target_shape_label}' (held={held_in_hand}, lift={res.get('lift_cm', 0.0):+.1f}cm, 2S={res.get('final_two_sided', False)}); re-planning with forced Micro-Sim",
                    severity="WARNING",
                    attempt=attempt,
                    total_attempts=total_attempts,
                    held_in_hand=bool(held_in_hand),
                    lift_cm=round(float(res.get("lift_cm", 0.0)), 2),
                    peak_cm=round(float(res.get("peak_cm", 0.0)), 2),
                )
                if on_frame is not None:
                    on_frame({"phase": f"Slip Detected -> Replanning (Attempt {attempt + 1}/{total_attempts})"})
                retry_cfg = dict(cfg)
                retry_cfg["verify_in_sim"] = True
                retry_cfg["top_k_verify"] = max(int(retry_cfg.get("top_k_verify", 5)), 5)
                replan_res = self.analyze_grasps(**retry_cfg, activate_preview=False)
                self.preview_active = False
                replanned = True
                idx = 0
                with self.sim.data_lock:
                    pose_now = self._read_target_pose_unlocked()
                if float(pose_now["z"]) < -0.15:
                    log_anomaly(
                        "studio.pick",
                        "TARGET_FELL_OFF_WORKBENCH",
                        f"Target '{self.target_shape_label}' fell off workbench after slip (z={pose_now['z']:.3f}m)",
                        severity="ERROR",
                        z_m=round(float(pose_now["z"]), 4),
                    )
                    break

            if also_place and not res.get("cancelled"):
                pl_res = self.execute_place_held(
                    place_x,
                    place_y,
                    place_z,
                    place_clearance,
                    combine_note=f"Pick Peak `+{res['peak_cm']:.1f}cm` -> ",
                    record_video=record_video,
                    on_frame=on_frame,
                    cancel_event=cancel_event,
                    step_delay_s=step_delay_s,
                    use_neural_reflex=use_neural_reflex,
                    log_hard_case=log_hard_case,
                    step_delay_fn=step_delay_fn,
                    record_replay=record_replay,
                    append_replay=True,
                    frame_recorder_cb=frame_recorder_cb,
                )
                pl_res["pick_peak_cm"] = float(res["peak_cm"])
                pl_res["pick_lift_cm"] = float(res["lift_cm"])
                pl_res["peak_cm"] = max(float(res["peak_cm"]), float(pl_res.get("peak_cm", 0.0)))
                pl_res["replanned"] = replanned
                pl_res["attempts"] = attempts_run
                pl_res["replan_res"] = replan_res
                return pl_res

            with self.sim.data_lock:
                summary, actual_mass, actual_mu = self._object_summary_unlocked()
                live_pose = self._read_target_pose_unlocked()

            should_log_hc = self.auto_log_hard_cases if log_hard_case is None else bool(log_hard_case)
            hc_logged_path = ""
            if (not also_place) and (not res.get("cancelled")) and should_log_hc:
                l_cm = float(res.get("lift_cm", 0.0))
                two_s = bool(res.get("final_two_sided", False))
                fail_reason = ""
                if l_cm < 4.5:
                    fail_reason = "drop_or_slip"
                elif l_cm >= 5.0 and (not two_s):
                    fail_reason = "one_finger_cheat"
                if fail_reason:
                    p0 = self._planned_obj_pos
                    dx = float(live_pose["x"]) - float(p0[0]) if p0 is not None else 0.0
                    dy = float(live_pose["y"]) - float(p0[1]) if p0 is not None else 0.0
                    hc_logged_path = self._log_hard_case_unlocked(
                        skill="pick",
                        fail_reason=fail_reason,
                        aim_jitter_xy_m=(dx, dy),
                        aim_jitter_yaw_deg=0.0,
                        notes=f"GUI {self.target_shape_label} | {plan.topology}",
                    )

            replan_note = (
                f" (Auto-replanned at `[{pose_now['x']:.2f}, {pose_now['y']:.2f}]`, yaw=`{pose_now['yaw_deg']:.0f}°`)"
                if replanned
                else ""
            )
            retry_note = f" [Attempts: {attempts_run}]" if attempts_run > 1 else ""
            two_lbl = "YES" if res.get("final_two_sided", False) else "NO"
            reflex_lbl = self._reflex_status_label_unlocked(
                bool(res.get("neural_reflex_used", False)), use_neural_reflex
            )

            if res.get("cancelled"):
                diag_report = {"failed": False, "consecutive_failures": 0, "anomaly_code": "", "diagnoses": [], "phase_summaries": res.get("phase_summaries", [])}
                log_event("studio.pick", "pick_cancelled", f"Pick cancelled by user for '{self.target_shape_label}'", level=logging.INFO)
            else:
                l_cm_fin = float(res.get("lift_cm", 0.0))
                two_s_fin = bool(res.get("final_two_sided", False))
                pick_succeeded = (l_cm_fin >= 4.5) and (two_s_fin or l_cm_fin < 5.0)
                diag_report = self.failure_tracker.record_pick_outcome(
                    target_body=self.target_body_name,
                    target_shape=self.target_shape_label,
                    success=pick_succeeded,
                    peak_cm=float(res.get("peak_cm", 0.0)),
                    lift_cm=l_cm_fin,
                    sc=int(res.get("sc", 0)),
                    sh=int(res.get("sh", 0)),
                    max_force_N=float(res.get("max_f", 0.0)),
                    max_target_force_N=float(res.get("max_target_f", 0.0)),
                    final_two_sided=two_s_fin,
                    final_opp_deg=float(res.get("final_opp_deg", 0.0)),
                    lift_two_sided_frac=float(res.get("lift_two_sided_frac", 0.0)),
                    attempts_run=int(attempts_run),
                    mass_kg=float(actual_mass),
                    friction_mu=float(actual_mu),
                    obj_z=float(live_pose["z"]),
                    plan_topology=str(plan.topology),
                    plan_success=bool(plan.success),
                    plan_sim_verified=bool(plan.sim_verified),
                    plan_q1=float(plan.wrench_quality.q1_score),
                    shield_reasons=list(res.get("shield_reasons", [])),
                    sc_pairs=list(res.get("sc_pairs", [])),
                    max_arm_track_err=float(res.get("max_arm_track_err", 0.0)),
                    max_hand_track_err=float(res.get("max_hand_track_err", 0.0)),
                    descend_probe_xy_drift_cm=float(res.get("descend_probe_xy_drift_cm", 0.0)),
                    reflex_mode=reflex_lbl,
                    phase_summaries=list(res.get("phase_summaries", [])),
                    hard_case_path=hc_logged_path,
                )

            hc_note = " | Hard-Case Logged" if hc_logged_path else ""
            res["replanned"] = replanned
            res["attempts"] = attempts_run
            res["replan_res"] = replan_res
            res["live_pose"] = live_pose
            res["summary_info"] = (summary, actual_mass, actual_mu)
            res["hard_case_logged"] = hc_logged_path
            res["diagnostics"] = diag_report
            res["status"] = (
                f"Executed **Pick #{idx} ({plan.topology})**{replan_note}{retry_note} | Peak Lift: `{res['peak_cm']:+.1f} cm` | "
                f"Final Lift: `{res['lift_cm']:+.1f} cm` | 2-Sided: `{two_lbl} ({res.get('final_opp_deg', 0.0):.0f}°)` | "
                f"Reflex: `{reflex_lbl}` | Peak Force: `{res['max_f']:.1f} N` | "
                f"Dangerous SC: `{res['sc']}` | Shield: `{res['sh']}`{hc_note}"
            )
            return res

    def execute_place_held(
        self,
        target_x: float = -0.125,
        target_y: float = 0.0,
        target_z: float = -0.05,
        approach_clearance: float = 0.11,
        combine_note: str = "",
        record_video: bool = True,
        on_frame: Optional[Callable[[Dict[str, object]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        step_delay_s: float = 0.0,
        use_neural_reflex: Optional[bool] = None,
        log_hard_case: Optional[bool] = None,
        step_delay_fn: Optional[Callable[[], float]] = None,
        record_replay: bool = True,
        append_replay: bool = False,
        frame_recorder_cb: Optional[Callable[[Dict[str, object]], None]] = None,
    ) -> Dict[str, object]:
        """Places the currently held object gently at the target location using in-hand AABB clearance."""
        with self.lock:
            self.preview_active = False
            self.replay_active = False
            hold_q = _HAND_FULL_WRAP.copy() if self.last_held_hand_q is None else self.last_held_hand_q.copy()
            rel_pre_q = None if self.last_held_hand_pre_q is None else self.last_held_hand_pre_q.copy()
            carry_ctx = self._held_brain_ctx
            self._held_brain_ctx = None
            with self.sim.data_lock:
                if record_replay and not append_replay:
                    self._begin_exec_replay_unlocked(f"Place -> [{target_x:.2f}, {target_y:.2f}]", initial_phase="Start Held")
                q_arm_now = self.sim.data.qpos[self.sim.arm_joint_ids].copy()
                snap = mujoco.MjData(self.sim.model)
                snap.qpos[:] = self.sim.data.qpos[:]
                snap.qvel[:] = self.sim.data.qvel[:]
                snap.ctrl[:] = self.sim.data.ctrl[:]
                mujoco.mj_forward(self.sim.model, snap)

            pl_plan = self.synth.plan_place(
                snap,
                self.target_body_name,
                np.array([float(target_x), float(target_y), float(target_z)], dtype=np.float64),
                hold_q,
                release_q_hand=rel_pre_q,
                approach_clearance=float(approach_clearance),
            )
            dq_tr = float(np.linalg.norm(pl_plan.q_arm_above - q_arm_now))
            arch_s = float(np.clip((dq_tr - 0.35) / 0.65, 0.0, 1.0))
            q_mid = np.clip(
                0.5 * (q_arm_now + pl_plan.q_arm_above)
                + 2.0 * arch_s * np.array([0.0, -0.14, 0.0, 0.10, 0.0, 0.0, 0.0], dtype=np.float64),
                FRANKA_ACT_LOWER,
                FRANKA_ACT_UPPER,
            )
            n_move = max(24, int(math.ceil(float(np.max(np.abs(pl_plan.q_arm_above - q_arm_now))) / 0.045)))
            t_tr = np.linspace(1.0 / float(n_move), 1.0, n_move, dtype=np.float64)
            u_tr = 0.5 * (1.0 - np.cos(math.pi * t_tr))
            q_carry = np.clip(
                ((1.0 - u_tr)[:, None] ** 2) * q_arm_now[None, :]
                + (2.0 * u_tr * (1.0 - u_tr))[:, None] * q_mid[None, :]
                + (u_tr[:, None] ** 2) * pl_plan.q_arm_above[None, :],
                FRANKA_ACT_LOWER,
                FRANKA_ACT_UPPER,
            )
            segments = [
                (q_carry, np.tile(pl_plan.q_hand_hold, (n_move, 1)), "Carry to Target"),
                (_cosine_interp(pl_plan.q_arm_above, pl_plan.q_arm_place, 16), np.tile(pl_plan.q_hand_hold, (16, 1)), "Gentle Lower"),
                (np.tile(pl_plan.q_arm_place, (4, 1)), np.tile(pl_plan.q_hand_hold, (4, 1)), "Gentle Lower Pause"),
                (np.tile(pl_plan.q_arm_place, (10, 1)), _cosine_interp(pl_plan.q_hand_hold, pl_plan.q_hand_release, 10), "Release"),
                (_cosine_interp(pl_plan.q_arm_place, pl_plan.q_arm_retreat, 14), np.tile(pl_plan.q_hand_release, (14, 1)), "Retreat"),
            ]
            sub = f"Place -> [{target_x:.2f}, {target_y:.2f}, {target_z:.2f}] (offset={pl_plan.object_bottom_offset_z*100:.1f}cm)"
            res = self._run_segments_and_record_unlocked(
                segments,
                banner_sub=sub,
                settle_free_bodies_after=True,
                settle_only_if_unheld=False,
                max_settle_ticks=30,
                record_video=record_video,
                on_frame=on_frame,
                cancel_event=cancel_event,
                step_delay_s=step_delay_s,
                use_neural_reflex=use_neural_reflex,
                skill="place",
                initial_brain_ctx=carry_ctx,
                step_delay_fn=step_delay_fn,
                record_replay=record_replay,
                frame_recorder_cb=frame_recorder_cb,
            )
            res.pop("final_brain_ctx", None)
            self.last_held_hand_q = None
            self.last_held_hand_pre_q = None
            self.ranked_plans = []
            self._planned_obj_pos = None
            self._planned_obj_quat = None
            with self.sim.data_lock:
                bid = int(self.sim.model.body(self.target_body_name).id)
                fpos = self.sim.data.xpos[bid].copy()
                live_pose = self._read_target_pose_unlocked()
                summary, actual_mass, actual_mu = self._object_summary_unlocked()

            res["live_pose"] = live_pose
            res["summary_info"] = (summary, actual_mass, actual_mu)
            xy_err_m = float(math.hypot(float(fpos[0]) - float(target_x), float(fpos[1]) - float(target_y)))
            unsettled_pl = (not bool(live_pose.get("grounded", True))) or (float(live_pose.get("speed", 0.0)) > 0.10)
            dropped_off_table = float(fpos[2]) < (float(self.table_z) - 0.10)
            if not pl_plan.success:
                log_anomaly(
                    "studio.place",
                    "PLACE_PLAN_INFEASIBLE",
                    f"Gentle Place ran with infeasible plan on '{self.target_shape_label}'",
                    severity="WARNING",
                    target_xyz=[target_x, target_y, target_z],
                )
            if xy_err_m > 0.06:
                log_anomaly(
                    "studio.place",
                    "PLACE_TARGET_MISS",
                    f"Placed '{self.target_shape_label}' {xy_err_m*100:.1f} cm away from target [{target_x:.2f}, {target_y:.2f}]",
                    severity="WARNING",
                    xy_err_cm=round(xy_err_m * 100.0, 2),
                    final_pos=fpos.tolist(),
                )
            if unsettled_pl:
                log_anomaly(
                    "studio.place",
                    "PLACE_OBJECT_UNSETTLED",
                    f"Placed object still moving/ungrounded after Place settle (grounded={live_pose.get('grounded')}, speed={live_pose.get('speed'):.3f})",
                    severity="WARNING",
                    live_pose=live_pose,
                )

            should_log_hc = self.auto_log_hard_cases if log_hard_case is None else bool(log_hard_case)
            hc_logged_path = ""
            if (not res.get("cancelled")) and should_log_hc:
                fail_reason = (
                    "place_drop"
                    if dropped_off_table
                    else (
                        "place_target_miss"
                        if xy_err_m > 0.06
                        else ("place_unsettled" if unsettled_pl else ("place_infeasible" if (not pl_plan.success) else ""))
                    )
                )
                if fail_reason:
                    hc_logged_path = self._log_hard_case_unlocked(
                        skill="place",
                        fail_reason=fail_reason,
                        aim_jitter_xy_m=(float(fpos[0]) - float(target_x), float(fpos[1]) - float(target_y)),
                        notes=f"GUI Place {self.target_shape_label} -> [{target_x:.3f}, {target_y:.3f}, {target_z:.3f}] | xy_err={xy_err_m*100:.1f}cm",
                    )

            reflex_lbl = self._reflex_status_label_unlocked(
                bool(res.get("neural_reflex_used", False)), use_neural_reflex
            )
            hc_note = " | Hard-Case Logged" if hc_logged_path else ""
            res["xy_err_cm"] = float(xy_err_m * 100.0)
            res["hard_case_logged"] = hc_logged_path
            log_event(
                "studio.place",
                "place_done",
                f"Gentle Place completed: xy_err={xy_err_m*100:.1f}cm Reflex={reflex_lbl} SC={res['sc']} SH={res['sh']}",
                level=logging.INFO,
                xy_err_cm=round(xy_err_m * 100.0, 2),
                reflex_mode=reflex_lbl,
                hard_case_path=hc_logged_path,
                sc=res["sc"],
                sh=res["sh"],
            )
            res["status"] = (
                f"{combine_note}Executed **Gentle Place** -> `[{target_x:.3f}, {target_y:.3f}, {target_z:.3f}]` | "
                f"Final Obj Pos: `[{fpos[0]:.3f}, {fpos[1]:.3f}, {fpos[2]:.3f}]` | "
                f"XY Moved: `{res['disp_cm']:.1f} cm` | Reflex: `{reflex_lbl}` | "
                f"Dangerous SC: `{res['sc']}` | Shield: `{res['sh']}`{hc_note}"
            )
            return res

    def preview_push(self, angle_deg: float = 90.0, distance_m: float = 0.10, posture_mode: str = "auto") -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        with self.lock:
            rad = math.radians(float(angle_deg))
            d_xy = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
            with self.sim.data_lock:
                self._reset_robot_and_settle_unlocked()
                pp = self.synth.plan_push(
                    self.sim.data,
                    self.target_body_name,
                    push_dir_xy=d_xy,
                    push_distance=float(distance_m),
                    posture_override=posture_mode,
                )
                self.replay_active = False
                self.preview_active = True
                ov, hd, wr = self._render_scratch_pose(pp.q_arm_contact, pp.q_hand_push)
            return ov, hd, wr, (
                f"Push 3D Preview (`{pp.posture_type}`) | Dir `{angle_deg:.0f} deg` | "
                f"CoM Align=`{pp.push_quality.com_colinearity:.2f}` | Anti-Tip=`{pp.push_quality.anti_tip_margin:.2f}` | "
                f"IK/Feasible=`{pp.success}`"
            )

    def execute_push(
        self,
        angle_deg: float = 90.0,
        distance_m: float = 0.10,
        posture_mode: str = "auto",
        record_video: bool = True,
        on_frame: Optional[Callable[[Dict[str, object]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        step_delay_s: float = 0.0,
        use_neural_reflex: Optional[bool] = None,
        log_hard_case: Optional[bool] = None,
        step_delay_fn: Optional[Callable[[], float]] = None,
        record_replay: bool = True,
        preserve_head_gaze: bool = False,
        frame_recorder_cb: Optional[Callable[[Dict[str, object]], None]] = None,
    ) -> Dict[str, object]:
        """Executes a physics-grounded Lynch & Mason anti-tipping straight push."""
        with self.lock:
            self.preview_active = False
            self.replay_active = False
            self._held_brain_ctx = None
            self.last_held_hand_q = None
            self.last_held_hand_pre_q = None
            rad = math.radians(float(angle_deg))
            d_xy = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
            with self.sim.data_lock:
                self._reset_robot_and_settle_unlocked(preserve_head_gaze=preserve_head_gaze)
                push_bid = int(self.sim.model.body(self.target_body_name).id)
                push_init_pos = self.sim.data.xpos[push_bid].copy().tolist()
                push_init_quat = self.sim.data.xquat[push_bid].copy().tolist()
                snap = mujoco.MjData(self.sim.model)
                snap.qpos[:] = self.sim.data.qpos[:]
                snap.qvel[:] = self.sim.data.qvel[:]
                snap.ctrl[:] = self.sim.data.ctrl[:]
                mujoco.mj_forward(self.sim.model, snap)

            pp = self.synth.plan_push(
                snap,
                self.target_body_name,
                push_dir_xy=d_xy,
                push_distance=float(distance_m),
                posture_override=posture_mode,
            )
            with self.sim.data_lock:
                self.sim.data.ctrl[self.sim.hand_actuator_ids] = pp.q_hand_push
                if len(self.synth.hand_qpos_idx) > 0:
                    self.sim.data.qpos[self.synth.hand_qpos_idx] = 0.0
                    apply_hand_18d_to_qpos(self.sim.model, self.sim.data, pp.q_hand_push)
                mujoco.mj_forward(self.sim.model, self.sim.data)
                if record_replay:
                    self._begin_exec_replay_unlocked(f"Push ({pp.posture_type}) {angle_deg:.0f}deg", initial_phase="Reset Home")
            d_init = max(0.0, float(step_delay_fn())) if step_delay_fn is not None else max(0.0, float(step_delay_s))
            if on_frame is not None:
                on_frame({"phase": "Reset Home"})
            if d_init > 0.0 and not (cancel_event is not None and cancel_event.is_set()):
                time.sleep(min(0.06, max(0.03, d_init)))

            start_arm = self.synth.planner.FRANKA_HOME.copy()
            n_trans = max(28, int(math.ceil(float(np.max(np.abs(pp.q_arm_pre - start_arm))) / 0.045)))
            qa_push_mid = pp.q_arm_contact if pp.q_arm_push_mid is None else pp.q_arm_push_mid
            segments = [
                (_cosine_interp(start_arm, pp.q_arm_pre, n_trans), np.tile(pp.q_hand_push, (n_trans, 1)), "Transit PushPre"),
                (_cosine_interp(pp.q_arm_pre, pp.q_arm_contact, 14), np.tile(pp.q_hand_push, (14, 1)), "Engage Trailing Face"),
                (_cosine_interp(pp.q_arm_contact, qa_push_mid, 16), np.tile(pp.q_hand_push, (16, 1)), "Push Along CoM (1/2)"),
                (_cosine_interp(qa_push_mid, pp.q_arm_push_end, 16), np.tile(pp.q_hand_push, (16, 1)), "Push Along CoM (2/2)"),
                (np.tile(pp.q_arm_push_end, (4, 1)), np.tile(pp.q_hand_push, (4, 1)), "Finish"),
            ]
            settle_targets = [
                (pp.q_arm_pre, pp.q_hand_push, 16, 0.03, "Settle PushPre"),
                None,
                None,
                None,
                None,
            ]
            if pp.q_arm_retract is not None:
                segments.append(
                    (_cosine_interp(pp.q_arm_push_end, pp.q_arm_retract, 10), np.tile(pp.q_hand_push, (10, 1)), "Retract Clear")
                )
                settle_targets.append(None)
            sub = f"PUSH ({pp.posture_type}) dir={angle_deg:.0f}deg CoM={pp.push_quality.com_colinearity:.2f}"
            res = self._run_segments_and_record_unlocked(
                segments,
                settle_targets=settle_targets,
                banner_sub=sub,
                settle_free_bodies_after=True,
                settle_only_if_unheld=False,
                max_settle_ticks=20,
                record_video=record_video,
                on_frame=on_frame,
                cancel_event=cancel_event,
                step_delay_s=step_delay_s,
                use_neural_reflex=use_neural_reflex,
                skill="push",
                step_delay_fn=step_delay_fn,
                record_replay=record_replay,
                frame_recorder_cb=frame_recorder_cb,
            )
            res.pop("final_brain_ctx", None)

            self.ranked_plans = []
            self._planned_obj_pos = None
            self._planned_obj_quat = None
            with self.sim.data_lock:
                live_pose = self._read_target_pose_unlocked()
                summary, actual_mass, actual_mu = self._object_summary_unlocked()

            res["live_pose"] = live_pose
            res["summary_info"] = (summary, actual_mass, actual_mu)
            disp_cm = float(res["disp_cm"])
            lift_cm = float(res["lift_cm"])
            if not pp.success:
                log_anomaly(
                    "studio.push",
                    "PUSH_PLAN_INFEASIBLE",
                    f"Anti-tip push executed with degraded/infeasible plan on '{self.target_shape_label}'",
                    severity="WARNING",
                    angle_deg=angle_deg,
                    posture=pp.posture_type,
                )
            if disp_cm < 3.0 and (not res.get("cancelled")):
                log_anomaly(
                    "studio.push",
                    "PUSH_LOW_DISPLACEMENT",
                    f"Push moved '{self.target_shape_label}' only {disp_cm:.1f} cm (< 3.0 cm)",
                    severity="WARNING",
                    disp_cm=round(disp_cm, 2),
                    sc=res["sc"],
                    sh=res["sh"],
                )
            if abs(lift_cm) > 4.0 and (not res.get("cancelled")):
                log_anomaly(
                    "studio.push",
                    "PUSH_HIGH_TILT_OR_LIFT",
                    f"Push tilted/lifted '{self.target_shape_label}' by {lift_cm:+.1f} cm",
                    severity="WARNING",
                    lift_cm=round(lift_cm, 2),
                )

            should_log_hc = self.auto_log_hard_cases if log_hard_case is None else bool(log_hard_case)
            hc_logged_path = ""
            if (not res.get("cancelled")) and should_log_hc:
                fail_reason = (
                    "push_low_disp"
                    if disp_cm < 3.0
                    else ("push_tip_or_lift" if abs(lift_cm) > 4.0 else ("push_infeasible" if (not pp.success) else ""))
                )
                if fail_reason:
                    hc_logged_path = self._log_hard_case_unlocked(
                        skill="push",
                        fail_reason=fail_reason,
                        aim_jitter_yaw_deg=float(angle_deg),
                        obj_pos_3d=push_init_pos,
                        obj_quat_wxyz=push_init_quat,
                        notes=f"GUI Push {self.target_shape_label} ({pp.posture_type}) dir={angle_deg:.0f}deg dist={distance_m:.2f}m | disp={disp_cm:.1f}cm lift={lift_cm:+.1f}cm",
                    )

            reflex_lbl = self._reflex_status_label_unlocked(
                bool(res.get("neural_reflex_used", False)), use_neural_reflex
            )
            hc_note = " | Hard-Case Logged" if hc_logged_path else ""
            res["hard_case_logged"] = hc_logged_path
            log_event(
                "studio.push",
                "push_done",
                f"Push completed ({pp.posture_type}, dir={angle_deg:.0f}deg): disp={disp_cm:.1f}cm lift={lift_cm:+.1f}cm Reflex={reflex_lbl} SC={res['sc']} SH={res['sh']}",
                level=logging.INFO,
                disp_cm=round(disp_cm, 2),
                lift_cm=round(lift_cm, 2),
                reflex_mode=reflex_lbl,
                hard_case_path=hc_logged_path,
                sc=res["sc"],
                sh=res["sh"],
            )
            res["status"] = (
                f"Executed **Push ({pp.posture_type})** dir=`{angle_deg:.0f} deg` | "
                f"Disp: `{disp_cm:.1f} cm` | Lift/Tilt Delta: `{lift_cm:+.1f} cm` | "
                f"CoM Align=`{pp.push_quality.com_colinearity:.2f}` | Reflex: `{reflex_lbl}` | "
                f"Dangerous SC: `{res['sc']}` | Shield: `{res['sh']}`{hc_note}"
            )
            return res

    def update_camera(self, preset: Optional[str] = None, az: float = 135.0, el: float = -24.0, dist: float = 1.05) -> Tuple[float, float, float, np.ndarray]:
        with self._render_gate:
            if self.sim is None or self.renderer is None:
                return float(az), float(el), float(dist), np.zeros((480, 640, 3), dtype=np.uint8)
            with self.sim.data_lock:
                with self._cam_lock:
                    if preset == "head":
                        self.viewport_camera_mode = "head_camera"
                        ov = self.renderer.render(
                            self.sim.data,
                            cam="head_camera",
                            scene_option=self.vis_option,
                            overlay_scene=self._get_overlay_for_data_unlocked(self.sim.data),
                        )
                        return float(self.overview_cam.azimuth), float(self.overview_cam.elevation), float(self.overview_cam.distance), ov

                    self.viewport_camera_mode = "free"
                    bid = int(self.sim.model.body(self.target_body_name).id)
                    obj_pos = self.sim.data.xpos[bid].copy()
                    if preset == "isometric":
                        az, el, dist = 135.0, -24.0, 1.05
                        lookat = np.array([0.20, 0.0, 0.08], dtype=np.float64)
                    elif preset == "focus":
                        az, el, dist = 135.0, -22.0, 0.48
                        lookat = obj_pos
                    elif preset == "top":
                        az, el, dist = 90.0, -86.0, 0.90
                        lookat = np.array([0.22, 0.0, 0.04], dtype=np.float64)
                    elif preset == "front":
                        az, el, dist = 90.0, -14.0, 0.95
                        lookat = np.array([0.22, 0.0, 0.08], dtype=np.float64)
                    elif preset == "side":
                        az, el, dist = 0.0, -14.0, 0.95
                        lookat = np.array([0.22, 0.0, 0.08], dtype=np.float64)
                    else:
                        lookat = obj_pos

                    self.overview_cam.azimuth = float(az)
                    self.overview_cam.elevation = float(el)
                    self.overview_cam.distance = float(dist)
                    self.overview_cam.lookat = lookat
                    ov = self.renderer.render(
                        self.sim.data,
                        cam=self.overview_cam,
                        scene_option=self.vis_option,
                        overlay_scene=self._get_overlay_for_data_unlocked(self.sim.data),
                    )
                    return float(az), float(el), float(dist), ov

    def orbit_camera(self, dx_px: float, dy_px: float, shift: bool = False) -> None:
        with self._cam_lock:
            scale = 0.25 if shift else 0.35
            self.overview_cam.azimuth = float((self.overview_cam.azimuth - dx_px * scale) % 360.0)
            self.overview_cam.elevation = float(np.clip(self.overview_cam.elevation - dy_px * scale, -89.0, 89.0))

    def pan_camera(self, dx_px: float, dy_px: float, shift: bool = False) -> None:
        with self._cam_lock:
            az_rad = math.radians(float(self.overview_cam.azimuth))
            el_rad = math.radians(float(self.overview_cam.elevation))
            forward = np.array(
                [math.cos(el_rad) * math.cos(az_rad), math.cos(el_rad) * math.sin(az_rad), math.sin(el_rad)],
                dtype=np.float64,
            )
            right = np.cross(forward, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            rn = float(np.linalg.norm(right))
            right = right / rn if rn > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if shift:
                up_vec = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), right)
            else:
                up_vec = np.cross(right, forward)
            step = float(self.overview_cam.distance) * 0.0016
            self.overview_cam.lookat[:] = self.overview_cam.lookat - dx_px * step * right + dy_px * step * up_vec

    def zoom_camera(self, scale_factor: float) -> None:
        with self._cam_lock:
            self.overview_cam.distance = float(np.clip(self.overview_cam.distance * float(scale_factor), 0.18, 3.50))

    def focus_target_camera(self) -> None:
        with self._render_gate:
            if self.sim is None:
                return
            with self.sim.data_lock:
                bid = int(self.sim.model.body(self.target_body_name).id)
                obj_pos = self.sim.data.xpos[bid].copy()
            with self._cam_lock:
                self.overview_cam.lookat[:] = obj_pos
                self.overview_cam.distance = float(min(max(self.overview_cam.distance, 0.25), 0.55))

    def set_vis_options(
        self,
        contacts: Optional[bool] = None,
        forces: Optional[bool] = None,
        com: Optional[bool] = None,
        transparent: Optional[bool] = None,
        tactile_sites: Optional[bool] = None,
    ) -> None:
        with self._cam_lock:
            if contacts is not None:
                self.vis_option.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTPOINT)] = int(bool(contacts))
            if forces is not None:
                self.vis_option.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTFORCE)] = int(bool(forces))
            if com is not None:
                self.vis_option.flags[int(mujoco.mjtVisFlag.mjVIS_COM)] = int(bool(com))
            if transparent is not None:
                self.vis_option.flags[int(mujoco.mjtVisFlag.mjVIS_TRANSPARENT)] = int(bool(transparent))
            if tactile_sites is not None:
                self.vis_option.sitegroup[4] = 1 if tactile_sites else 0

    def snapshot_scene_state(self) -> Dict[str, object]:
        """Captures full MuJoCo physics & target state so A/B comparisons run on identical scenes."""
        with self.lock:
            if self.sim is None or self.synth is None:
                raise RuntimeError("Simulation is not initialized.")
            with self.sim.data_lock:
                data = self.sim.data
                start_arm = self.synth.planner.FRANKA_HOME
                arm_ok = bool(
                    np.max(np.abs(data.qpos[self.sim.arm_joint_ids] - start_arm)) < 1e-4
                    and np.max(np.abs(data.qvel[self.sim.arm_joint_ids])) < 1e-4
                )
                hand_ok = bool(
                    np.max(np.abs(data.ctrl[self.sim.hand_actuator_ids] - _HAND_OPEN_WRAP)) < 1e-4
                    and (
                        len(self.synth.hand_dof_idx) == 0
                        or np.max(np.abs(data.qvel[self.synth.hand_dof_idx])) < 1e-4
                    )
                )
                head_ok = (not getattr(self.sim, "has_head_gimbal", False)) or bool(
                    np.max(np.abs(data.qpos[self.sim.head_joint_ids])) < 1e-4
                    and np.max(np.abs(data.qvel[self.sim.head_joint_dof_ids])) < 1e-4
                )
                already_settled = (
                    arm_ok
                    and hand_ok
                    and head_ok
                    and self._all_free_bodies_grounded_and_settled_unlocked(
                        lin_tol=1e-4, ang_tol=5e-4, gap_tol=0.005
                    )
                )
                if already_settled:
                    mujoco.mj_forward(self.sim.model, self.sim.data)
                else:
                    self._reset_robot_and_settle_unlocked()
                return {
                    "nq": int(self.sim.model.nq),
                    "nv": int(self.sim.model.nv),
                    "nu": int(self.sim.model.nu),
                    "qpos": self.sim.data.qpos.copy(),
                    "qvel": self.sim.data.qvel.copy(),
                    "ctrl": self.sim.data.ctrl.copy(),
                    "body_mass": self.sim.model.body_mass.copy(),
                    "body_inertia": self.sim.model.body_inertia.copy(),
                    "geom_friction": self.sim.model.geom_friction.copy(),
                    "target_body_name": str(self.target_body_name),
                    "target_shape_label": str(self.target_shape_label),
                    "last_spawn_choice": str(self._last_spawn_choice),
                    "last_spawn_seed": int(self._last_spawn_seed),
                    "last_analyze_cfg": dict(self._last_analyze_cfg),
                }

    def restore_scene_state(self, snap: Dict[str, object]) -> None:
        """Restores a previously captured MuJoCo scene snapshot deterministically."""
        with self.lock:
            if self.sim is None or self.synth is None:
                raise RuntimeError("Simulation is not initialized.")
            qpos = np.asarray(snap["qpos"], dtype=np.float64)
            qvel = np.asarray(snap["qvel"], dtype=np.float64)
            ctrl = np.asarray(snap["ctrl"], dtype=np.float64)
            if qpos.shape[0] != int(self.sim.model.nq) or qvel.shape[0] != int(self.sim.model.nv):
                raise ValueError(
                    f"Snapshot mismatch: expected nq={self.sim.model.nq}/nv={self.sim.model.nv}, "
                    f"got nq={qpos.shape[0]}/nv={qvel.shape[0]}"
                )
            with self.sim.data_lock:
                if "body_mass" in snap and np.asarray(snap["body_mass"]).shape == self.sim.model.body_mass.shape:
                    self.sim.model.body_mass[:] = snap["body_mass"]
                if "body_inertia" in snap and np.asarray(snap["body_inertia"]).shape == self.sim.model.body_inertia.shape:
                    self.sim.model.body_inertia[:] = snap["body_inertia"]
                if "geom_friction" in snap and np.asarray(snap["geom_friction"]).shape == self.sim.model.geom_friction.shape:
                    self.sim.model.geom_friction[:] = snap["geom_friction"]
                mujoco.mj_setConst(self.sim.model, self.sim.data)
                self.sim.data.qpos[:] = qpos
                self.sim.data.qvel[:] = qvel
                self.sim.data.ctrl[:] = ctrl
                if getattr(self.sim, "has_head_gimbal", False):
                    self.head_controller.reset(self.sim.data.qpos[self.sim.head_joint_ids])
                if self.sim.model.na > 0:
                    self.sim.data.act[:] = 0.0
                mujoco.mj_forward(self.sim.model, self.sim.data)
                self.preview_active = False
                self.replay_active = False
                self.ranked_plans = []
                self._planned_obj_pos = None
                self._planned_obj_quat = None
                self.last_held_hand_q = None
                self.last_held_hand_pre_q = None
                self._held_brain_ctx = None
                self._scene_gen += 1
                self._preview_sdf_cache = None
                self._last_preview_q_arm = None
                self._interactive_drag_fast = False
                self._invalidate_vf_state_unlocked(keep_trajectory=False)

    def run_ab_comparison(
        self,
        skill: str = "pick",
        before_ckpt: Optional[str] = None,
        after_ckpt: Optional[str] = None,
        before_label: Optional[str] = None,
        after_label: Optional[str] = None,
        cand_choice: Optional[str] = "0",
        place_x: float = -0.125,
        place_y: float = 0.0,
        place_z: float = -0.05,
        place_clearance: float = 0.11,
        angle_deg: float = 90.0,
        distance_m: float = 0.10,
        posture_mode: str = "auto",
        on_frame: Optional[Callable[[Dict[str, object]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        capture_replay_frames: bool = True,
        step_delay_s: float = 0.0,
        step_delay_fn: Optional[Callable[[], float]] = None,
    ) -> Dict[str, object]:
        """Runs two systems back-to-back on an identical MuJoCo scene snapshot and returns deltas + replay frames."""
        t0 = time.perf_counter()
        skill_norm = str(skill or "pick").strip().lower()
        if skill_norm not in ("pick", "pick+place", "push"):
            skill_norm = "pick"

        orig_status = self.get_neural_status()
        orig_ckpt_path = str(orig_status.get("ckpt_path", DEFAULT_EGGROLL_CKPT))
        orig_enabled = bool(orig_status.get("enabled", False))
        orig_auto_hc = bool(orig_status.get("auto_log_hard_cases", True))
        snap = self.snapshot_scene_state()

        lbl_a = str(before_label or ("Open-Loop Physics" if not before_ckpt else os.path.basename(str(before_ckpt))))
        lbl_b = str(after_label or ("Open-Loop Physics" if not after_ckpt else os.path.basename(str(after_ckpt))))

        def _score_arm(raw_res: Dict[str, object], pose: Dict[str, object]) -> Dict[str, object]:
            lift_cm = float(raw_res.get("lift_cm", 0.0))
            peak_cm = float(raw_res.get("peak_cm", 0.0))
            disp_cm = float(raw_res.get("disp_cm", 0.0))
            sc = int(raw_res.get("sc", 0))
            sh = int(raw_res.get("sh", 0))
            max_f = float(raw_res.get("max_target_f", raw_res.get("max_f", 0.0)))
            two_s = bool(raw_res.get("final_two_sided", False))
            opp_deg = float(raw_res.get("final_opp_deg", 0.0))
            two_frac = float(raw_res.get("lift_two_sided_frac", 0.0)) * 100.0
            wiggle = float(raw_res.get("peak_wiggle_pct", 0.0))
            cancelled = bool(raw_res.get("cancelled", False))
            fake_lift = bool((skill_norm == "pick") and (lift_cm >= 5.0) and (not two_s))
            if skill_norm == "push":
                passed = (not cancelled) and (disp_cm >= 3.0) and (abs(lift_cm) <= 4.0) and (sc == 0)
                score = (10.0 if passed else 0.0) + min(disp_cm, 15.0) * 0.2 - abs(lift_cm) * 0.5 - 2.0 * sc
            elif skill_norm == "pick+place":
                final_xy = np.array([float(pose.get("x", 0.0)), float(pose.get("y", 0.0))], dtype=np.float64)
                tgt_xy = np.array([float(place_x), float(place_y)], dtype=np.float64)
                near_tgt = float(np.linalg.norm(final_xy - tgt_xy)) <= 0.14
                passed = (not cancelled) and (bool(pose.get("in_bin", False)) or near_tgt) and (float(pose.get("z", -1.0)) >= -0.075) and (sc == 0)
                score = (10.0 if passed else 0.0) + min(peak_cm, 20.0) * 0.1 + opp_deg * 0.01 - 2.0 * sc
            else:
                passed = (not cancelled) and (lift_cm >= 4.5) and two_s and (sc == 0)
                score = (
                    (10.0 if passed else 0.0)
                    + min(lift_cm, 20.0) * 0.1
                    + opp_deg * 0.015
                    + two_frac * 0.01
                    - (3.0 if fake_lift else 0.0)
                    - 2.0 * sc
                )
            return {
                "passed": bool(passed),
                "fake_lift": bool(fake_lift),
                "lift_cm": lift_cm,
                "peak_cm": peak_cm,
                "disp_cm": disp_cm,
                "sc": sc,
                "sh": sh,
                "max_force_N": max_f,
                "final_two_sided": two_s,
                "opp_deg": opp_deg,
                "two_sided_frac_pct": two_frac,
                "wiggle_pct": wiggle,
                "final_active_digits": str(raw_res.get("final_active_digits", "--")),
                "neural_reflex_used": bool(raw_res.get("neural_reflex_used", False)),
                "cancelled": cancelled,
                "score": float(score),
                "status": str(raw_res.get("status", "")),
            }

        def _run_arm(tag: str, ckpt_path: Optional[str], lbl: str) -> Dict[str, object]:
            self.restore_scene_state(snap)
            use_reflex = bool(ckpt_path)
            if use_reflex:
                st = self.reload_neural_checkpoint(str(ckpt_path))
                if not st.get("loaded", False):
                    raise RuntimeError(f"Failed to load checkpoint for arm {tag}: {ckpt_path}")
            else:
                self.set_neural_reflex_options(enabled=False, auto_log_hard_cases=orig_auto_hc)

            frames: List[np.ndarray] = []
            frame_telem: List[Dict[str, object]] = []
            tick_idx = 0

            def _wrapped_cb(telem: Dict[str, object]) -> None:
                nonlocal tick_idx
                if telem.get("_refresh_only"):
                    if on_frame is not None:
                        on_frame({"_refresh_only": True})
                    return
                tick_idx += 1
                if capture_replay_frames and len(frames) < 90 and (tick_idx == 1 or tick_idx % 2 == 0):
                    img = self.render_live_viewport(480, 360)
                    frames.append(img)
                    frame_telem.append(dict(telem))
                if on_frame is not None:
                    t_copy = dict(telem)
                    t_copy["ab_arm"] = tag
                    t_copy["ab_label"] = lbl
                    t_copy["phase"] = f"[{tag}: {lbl}] {telem.get('phase', '')}"
                    on_frame(t_copy)

            if skill_norm in ("pick", "pick+place"):
                with self.lock:
                    cfg = dict(self._last_analyze_cfg)
                self.analyze_grasps(**cfg, activate_preview=False)
                raw = self.execute_pick(
                    cand_choice=cand_choice,
                    also_place=(skill_norm == "pick+place"),
                    place_x=float(place_x),
                    place_y=float(place_y),
                    place_z=float(place_z),
                    place_clearance=float(place_clearance),
                    record_video=False,
                    on_frame=_wrapped_cb,
                    cancel_event=cancel_event,
                    step_delay_s=float(step_delay_s),
                    use_neural_reflex=use_reflex,
                    log_hard_case=False,
                    step_delay_fn=step_delay_fn,
                    record_replay=False,
                )
            else:
                raw = self.execute_push(
                    angle_deg=float(angle_deg),
                    distance_m=float(distance_m),
                    posture_mode=str(posture_mode),
                    record_video=False,
                    on_frame=_wrapped_cb,
                    cancel_event=cancel_event,
                    step_delay_s=float(step_delay_s),
                    use_neural_reflex=use_reflex,
                    log_hard_case=False,
                    step_delay_fn=step_delay_fn,
                    record_replay=False,
                )

            if capture_replay_frames:
                final_img = self.render_live_viewport(480, 360)
                if (not frames) or (len(frames) < 92):
                    frames.append(final_img)
                    frame_telem.append(dict(self.last_telemetry))

            pose = self.get_live_target_pose()
            metrics = _score_arm(raw, pose)
            metrics["tag"] = tag
            metrics["label"] = lbl
            metrics["ckpt_path"] = ckpt_path
            metrics["frames"] = frames
            metrics["frame_telem"] = frame_telem
            return metrics

        try:
            arm_a = _run_arm("A", before_ckpt, lbl_a)
            if cancel_event is not None and cancel_event.is_set():
                return {
                    "skill": skill_norm,
                    "object": self.target_shape_label,
                    "before": arm_a,
                    "after": dict(arm_a, tag="B", label=lbl_b, cancelled=True),
                    "deltas": {},
                    "winner": "tie",
                    "verdict_text": "A/B comparison cancelled during System A run.",
                    "elapsed_s": time.perf_counter() - t0,
                    "cancelled": True,
                }
            arm_b = _run_arm("B", after_ckpt, lbl_b)
        finally:
            try:
                self.restore_scene_state(snap)
            except Exception:
                pass
            if orig_enabled and os.path.isfile(orig_ckpt_path):
                with self.lock:
                    same_loaded = (
                        os.path.abspath(self.eggroll_ckpt_path) == os.path.abspath(orig_ckpt_path)
                        and self._eggroll_brain is not None
                    )
                if same_loaded:
                    self.set_neural_reflex_options(enabled=True, auto_log_hard_cases=orig_auto_hc)
                else:
                    self.reload_neural_checkpoint(orig_ckpt_path)
                    self.set_neural_reflex_options(enabled=True, auto_log_hard_cases=orig_auto_hc)
            else:
                with self.lock:
                    self.eggroll_ckpt_path = orig_ckpt_path
                    self.neural_reflex_enabled = orig_enabled
                    self.auto_log_hard_cases = orig_auto_hc
                    self._eggroll_brain = None
                    self._eggroll_meta = {}
                    self._held_brain_ctx = None

        deltas = {
            "lift_cm": arm_b["lift_cm"] - arm_a["lift_cm"],
            "peak_cm": arm_b["peak_cm"] - arm_a["peak_cm"],
            "disp_cm": arm_b["disp_cm"] - arm_a["disp_cm"],
            "opp_deg": arm_b["opp_deg"] - arm_a["opp_deg"],
            "two_sided_frac_pct": arm_b["two_sided_frac_pct"] - arm_a["two_sided_frac_pct"],
            "max_force_N": arm_b["max_force_N"] - arm_a["max_force_N"],
            "sc": int(arm_b["sc"]) - int(arm_a["sc"]),
            "score": arm_b["score"] - arm_a["score"],
        }

        if arm_b["cancelled"] or arm_a["cancelled"]:
            winner = "tie"
            verdict = "A/B Comparison Cancelled"
        elif arm_b["passed"] and (not arm_a["passed"]):
            winner = "after"
            verdict = f"WINNER: {lbl_b} (PASS vs {lbl_a} FAIL)"
        elif arm_a["passed"] and (not arm_b["passed"]):
            winner = "before"
            verdict = f"REGRESSION: {lbl_a} PASSED while {lbl_b} FAILED"
        elif arm_b["score"] > arm_a["score"] + 0.15:
            winner = "after"
            verdict = f"IMPROVED: {lbl_b} (+{deltas['score']:.2f} pts, {deltas['opp_deg']:+.0f}° Opp)"
        elif arm_a["score"] > arm_b["score"] + 0.15:
            winner = "before"
            verdict = f"{lbl_a} Ahead ({deltas['score']:+.2f} pts)"
        else:
            winner = "tie"
            verdict = f"TIE: Both {'PASSED' if arm_b['passed'] else 'FAILED'} ({deltas['opp_deg']:+.0f}° Opp, {deltas['lift_cm']:+.1f}cm Lift)"

        log_event(
            "studio.ab",
            "ab_compare_done",
            f"A/B {skill_norm} on '{self.target_shape_label}': {verdict}",
            level=logging.INFO,
            skill=skill_norm,
            object=self.target_shape_label,
            before=lbl_a,
            after=lbl_b,
            winner=winner,
            a_pass=arm_a["passed"],
            b_pass=arm_b["passed"],
            a_lift_cm=round(arm_a["lift_cm"], 2),
            b_lift_cm=round(arm_b["lift_cm"], 2),
        )
        return {
            "skill": skill_norm,
            "object": self.target_shape_label,
            "before": arm_a,
            "after": arm_b,
            "deltas": deltas,
            "winner": winner,
            "verdict_text": verdict,
            "elapsed_s": time.perf_counter() - t0,
            "cancelled": bool(arm_a["cancelled"] or arm_b["cancelled"]),
        }

    def exit_preview(self) -> None:
        self.preview_active = False
        self._interactive_drag_fast = False

    def get_exec_replay_info(self) -> Dict[str, object]:
        """Returns metadata about the most recent executed movement replay buffer."""
        with self._render_gate:
            n = len(self._exec_replay_frames)
            idx = int(max(0, min(round(self._exec_replay_idx), n - 1))) if n > 0 else 0
            return {
                "available": n > 1,
                "active": bool(self.replay_active and n > 0),
                "frame_idx": idx,
                "frame_pos": float(self._exec_replay_idx),
                "total_frames": n,
                "label": str(self._exec_replay_meta.get("label", "")),
                "object": str(self._exec_replay_meta.get("object", self.target_shape_label)),
            }

    def set_exec_replay_frame(self, frame_pos: float) -> Dict[str, object]:
        """Interpolates `qpos` safely into scratch `_replay_data` without modifying live simulation state."""
        with self._render_gate:
            if self.sim is None or self._replay_data is None or not self._exec_replay_frames:
                return {"available": False, "active": False, "frame_idx": 0, "frame_pos": 0.0, "total_frames": 0, "telem": {}, "label": ""}
            with self.sim.data_lock:
                n = len(self._exec_replay_frames)
                pos = float(np.clip(float(frame_pos), 0.0, float(max(0, n - 1))))
                i0 = int(math.floor(pos))
                i1 = min(n - 1, i0 + 1)
                alpha = pos - float(i0)

                q0 = np.asarray(self._exec_replay_frames[i0]["qpos"], dtype=np.float64)
                if q0.shape[0] != int(self.sim.model.nq):
                    return {"available": False, "active": False, "frame_idx": 0, "frame_pos": 0.0, "total_frames": 0, "telem": {}, "label": ""}
                if i1 == i0 or alpha <= 1e-6:
                    q_interp = q0.copy()
                else:
                    q1 = np.asarray(self._exec_replay_frames[i1]["qpos"], dtype=np.float64)
                    if q1.shape[0] != q0.shape[0]:
                        q_interp = q0.copy()
                    else:
                        q_interp = (1.0 - alpha) * q0 + alpha * q1
                        for _, _, qadr, _ in self._free_joint_bodies_unlocked():
                            qa = q0[qadr + 3 : qadr + 7]
                            qb = q1[qadr + 3 : qadr + 7]
                            if float(np.dot(qa, qb)) < 0.0:
                                qb = -qb
                            qi = (1.0 - alpha) * qa + alpha * qb
                            nrm = float(np.linalg.norm(qi))
                            q_interp[qadr + 3 : qadr + 7] = (qi / nrm) if nrm > 1e-9 else qa

                d = self._replay_data
                d.qpos[:] = q_interp
                d.qvel[:] = 0.0
                mujoco.mj_forward(self.sim.model, d)
                self.preview_active = False
                self.replay_active = True
                self._exec_replay_idx = pos
                idx_round = int(round(pos))
                telem = dict(self._exec_replay_frames[idx_round].get("telem") or {})
                return {
                    "available": n > 1,
                    "active": True,
                    "frame_idx": idx_round,
                    "frame_pos": pos,
                    "total_frames": n,
                    "telem": telem,
                    "label": str(self._exec_replay_meta.get("label", "")),
                }

    def exit_exec_replay(self) -> None:
        self.replay_active = False

    def _active_render_data_unlocked(self, use_preview: Optional[bool] = None) -> mujoco.MjData:
        show_prev = self.preview_active if use_preview is None else bool(use_preview)
        if show_prev and self._preview_data is not None:
            return self._preview_data
        if (use_preview is not True) and self.replay_active and self._replay_data is not None:
            return self._replay_data
        return self.sim.data

    def _snapshot_render_data_unlocked(self, data_ref: mujoco.MjData) -> mujoco.MjData:
        """Copies kinematic pose from `data_ref` into `_render_snap_data` so EGL can render outside `data_lock`."""
        if self._render_snap_data is None:
            self._render_snap_data = mujoco.MjData(self.sim.model)
        snap = self._render_snap_data
        snap.qpos[:] = data_ref.qpos[:]
        snap.qvel[:] = data_ref.qvel[:]
        snap.ctrl[:] = data_ref.ctrl[:]
        if self.sim.model.nmocap > 0:
            snap.mocap_pos[:] = data_ref.mocap_pos[:]
            snap.mocap_quat[:] = data_ref.mocap_quat[:]
        mujoco.mj_forward(self.sim.model, snap)
        return snap

    def render_live_viewport(
        self,
        width: int = 1080,
        height: int = 720,
        use_preview: Optional[bool] = None,
        non_blocking: bool = False,
    ) -> Optional[np.ndarray]:
        w = max(320, min(int(width), 1600))
        h = max(240, min(int(height), 1000))
        if not self._render_gate.acquire(blocking=(not bool(non_blocking))):
            return None
        try:
            if self.sim is None or self.renderer is None:
                return np.zeros((h, w, 3), dtype=np.uint8)
            if not self.sim.data_lock.acquire(blocking=(not bool(non_blocking))):
                return None
            try:
                data_ref = self._active_render_data_unlocked(use_preview)
                overlay = self._get_overlay_for_data_unlocked(data_ref)
                snap = self._snapshot_render_data_unlocked(data_ref)
            finally:
                self.sim.data_lock.release()
            with self._cam_lock:
                cam_arg = "head_camera" if self.viewport_camera_mode == "head_camera" else self.overview_cam
                return self.renderer.render(
                    snap,
                    cam=cam_arg,
                    width=w,
                    height=h,
                    scene_option=self.vis_option,
                    overlay_scene=overlay,
                )
        finally:
            self._render_gate.release()

    def render_pip_views(
        self,
        use_preview: Optional[bool] = None,
        non_blocking: bool = False,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self._render_gate.acquire(blocking=(not bool(non_blocking))):
            return None
        try:
            if self.sim is None or self.renderer is None:
                return (
                    np.zeros((240, 320, 3), dtype=np.uint8),
                    np.zeros((216, 384, 3), dtype=np.uint8),
                )
            if not self.sim.data_lock.acquire(blocking=(not bool(non_blocking))):
                return None
            try:
                data_ref = self._active_render_data_unlocked(use_preview)
                snap = self._snapshot_render_data_unlocked(data_ref)
            finally:
                self.sim.data_lock.release()
            with self._cam_lock:
                wr = self.renderer.render(
                    snap, cam="wrist_camera", width=320, height=240, scene_option=self.vis_option
                )
                hd = self.renderer.render(
                    snap, cam="head_camera", width=384, height=216, scene_option=self.vis_option
                )
                return wr, hd
        finally:
            self._render_gate.release()

    def step_live_physics(self, num_steps: int = 4) -> Dict[str, object]:
        """Advances free physics gently when desktop Live Physics toggle is enabled."""
        with self._render_gate:
            if self.sim is None:
                return {}
            with self.sim.data_lock:
                if self.preview_active or self.replay_active:
                    return {}
                pose_pre = self._read_target_pose_unlocked()
                if getattr(self.sim, "has_head_gimbal", False):
                    dt_head = float(self.sim.model.opt.timestep) * max(1, int(num_steps))
                    head_cmd = self.head_controller.compute_action(
                        self.sim.model,
                        self.sim.data,
                        target_obj_pos=pose_pre["pos"],
                        carrying=bool(pose_pre.get("held_in_hand", False)),
                        dt=dt_head,
                    )
                    self.sim.set_head_camera_target(head_cmd)
                for _ in range(max(1, int(num_steps))):
                    mujoco.mj_step(self.sim.model, self.sim.data)
                obs = self.sim.tactile_suite.read(self.sim.data)
                pose = self._read_target_pose_unlocked()
                hq_3d, _ = self.sim.get_head_camera_state()
                gaze_diag = compute_arm_framing_diagnostics(
                    self.sim.model,
                    self.sim.data,
                    target_obj_pos=pose["pos"],
                    carrying=bool(pose.get("held_in_hand", False)),
                )
                digit_forces = [
                    float(obs.zones[i, 3] + obs.zones[i + 5, 3] + obs.zones[i + 10, 3]) for i in range(5)
                ]
                return {
                    "phase": "Live Physics",
                    "total_force_N": float(obs.total_hand_normal_force),
                    "digit_forces_5": digit_forces,
                    "sc": int(obs.self_collision.get("has_dangerous_self_collision", False)),
                    "obj_pos": pose["pos"].tolist(),
                    "obj_rpy": [pose["roll_deg"], pose["pitch_deg"], pose["yaw_deg"]],
                    "head_deg_3d": [round(float(math.degrees(float(x))), 1) for x in hq_3d],
                    "head_auto_track": bool(self.head_controller.enabled),
                    "hand_uv": [round(float(gaze_diag["hand_uv"][0]), 3), round(float(gaze_diag["hand_uv"][1]), 3)],
                    "arm_visible_fraction": round(float(gaze_diag["arm_visible_fraction"]), 3),
                }

    # ------------------------------------------------------------------
    # Track B: Human Skeleton Hand Grasp Snapshot Studio + DemoGen
    # ------------------------------------------------------------------

    def _compute_snapshot_world_pose_unlocked(
        self,
        rel_xyz: Sequence[float],
        rel_rpy_deg: Sequence[float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Computes `(palm_pos_w, palm_rot_w, obj_pos, obj_rot, is_deform)` from object-relative UI offsets."""
        obj_pos, obj_rot, is_deform = get_object_canonical_frame(
            self.sim.model, self.sim.data, self.target_body_name
        )
        r_loc = np.asarray(rel_xyz, dtype=np.float64).reshape(3)
        rpy = np.asarray(rel_rpy_deg, dtype=np.float64).reshape(3)
        R_palm_obj = rel_rpy_deg_to_palm_rot_obj(rpy[0], rpy[1], rpy[2])
        palm_pos_w = obj_pos + obj_rot @ r_loc
        palm_pos_w[2] = max(float(palm_pos_w[2]), self.table_z + 0.015)
        palm_rot_w = obj_rot @ R_palm_obj
        return palm_pos_w, palm_rot_w, obj_pos, obj_rot, is_deform

    def get_snapshot_state_for_archetype(self, archetype: str = "precision_pinch") -> Dict[str, object]:
        """Returns default `(rel_xyz, rel_rpy_deg, synergies, q_hand_pre, q_hand_grasp)` tuned to target object."""
        ensure_starter_archetypes()
        key = str(archetype or "precision_pinch").strip().lower()
        if key not in ARCHETYPE_PRESETS:
            key = "precision_pinch"
        cfg = ARCHETYPE_PRESETS[key]
        rel_xyz = np.asarray(cfg["rel_xyz_ui"], dtype=np.float64).copy()
        rel_rpy = np.asarray(cfg["rel_rpy_deg_ui"], dtype=np.float64).copy()
        local_anc = np.asarray(cfg.get("local_anchor_palm", [0.004, -0.036, 0.095]), dtype=np.float64)
        syns = HumanEigengraspModel.default_synergies(key)
        qp, qg = HumanEigengraspModel.synergies_to_hand_18d(syns)

        with self.lock:
            if self.sim is not None:
                with self.sim.data_lock:
                    obj_pos, obj_rot, _ = get_object_canonical_frame(
                        self.sim.model, self.sim.data, self.target_body_name
                    )
                    obj_m = ObjectPhysicsModel.from_mujoco(
                        self.sim.model, self.sim.data, self.target_body_name, table_z=self.table_z
                    )
                _, R_obb, obb_half = get_object_obb_frame(obj_m)
                # Align hand fingers (+Z_palm) perpendicular to major XY axis so wrap crosses narrow bar/shaft
                rob_to_obj = obj_pos[:2] - np.array([-0.305, -0.20], dtype=np.float64)
                narrow_w = R_obb[:, 1]
                if float(np.dot(narrow_w[:2], rob_to_obj)) < 0.0:
                    narrow_w = -narrow_w
                narrow_obj = obj_rot.T @ narrow_w
                yaw_deg = float(math.degrees(math.atan2(float(narrow_obj[1]), float(narrow_obj[0]))))
                rel_rpy[2] = float(np.clip(yaw_deg, -180.0, 180.0))
                R_palm_obj = rel_rpy_deg_to_palm_rot_obj(rel_rpy[0], rel_rpy[1], rel_rpy[2])
                target_off = np.array([0.0, 0.0, max(0.0, float(obb_half[2]) * 0.25)], dtype=np.float64)
                rel_xyz = target_off - R_palm_obj @ local_anc
                rel_xyz[2] = float(np.clip(rel_xyz[2], float(obb_half[2]) + 0.028, 0.16))

        return {
            "archetype": key,
            "rel_xyz": rel_xyz.tolist(),
            "rel_rpy_deg": rel_rpy.tolist(),
            "synergies": syns,
            "q_hand_pre_18d": qp.copy(),
            "q_hand_grasp_18d": qg.copy(),
            "active_digits": list(cfg["active_digits"]),
            "engagement_level": str(cfg["engagement_level"]),
        }

    def preview_human_snapshot(
        self,
        rel_xyz: Sequence[float],
        rel_rpy_deg: Sequence[float],
        q_hand_pre: np.ndarray,
        q_hand_grasp: np.ndarray,
        show_grasp_pose: bool = True,
        active_digits: Sequence[str] = ("TH", "FF", "MF", "RF", "LF"),
        engagement_level: str = "precision",
        fast_preview: bool = False,
    ) -> Dict[str, object]:
        """Renders the live skeleton Shadow Hand preview around the object & returns IK/SDF telemetry."""
        qp = np.asarray(q_hand_pre, dtype=np.float64).reshape(18)
        qg = np.asarray(q_hand_grasp, dtype=np.float64).reshape(18)
        q_show = qg if bool(show_grasp_pose) else qp
        with self.lock:
            with self.sim.data_lock:
                self.replay_active = False
                palm_pos_w, palm_rot_w, _, _, _ = self._compute_snapshot_world_pose_unlocked(rel_xyz, rel_rpy_deg)
                seeds = (
                    [self._last_preview_q_arm, self.synth.planner.FRANKA_HOME]
                    if self._last_preview_q_arm is not None
                    else None
                )
                q_arm, _, _, p_err, r_err = self.synth.planner.solve_oriented_grasp_ik(
                    palm_pos_w,
                    palm_rot_w,
                    standoff_vec=np.zeros(3),
                    seed_qs=seeds,
                    pos_tol=0.008,
                    rot_tol=0.14,
                    max_iters=14 if fast_preview else 36,
                )
                self._last_preview_q_arm = q_arm.copy()
                ik_ok = bool(p_err <= 0.025 and r_err <= 0.35)
                self.preview_active = True
                self._interactive_drag_fast = bool(fast_preview)
                self._render_scratch_pose(q_arm, q_show)

                _, scene_sdf = self._get_cached_obj_and_sdf_unlocked()
                with torch.no_grad():
                    st = self.synth.robot_kin.forward_hand_from_palm(
                        torch.tensor(palm_pos_w, dtype=self.synth.robot_kin.dtype, device=self.synth.gpu_device).view(1, 3),
                        torch.tensor(palm_rot_w, dtype=self.synth.robot_kin.dtype, device=self.synth.gpu_device).view(1, 3, 3),
                        torch.tensor(qg, dtype=self.synth.robot_kin.dtype, device=self.synth.gpu_device).view(1, 18),
                    )
                    ap_np = st.anchor_pos[0].detach().cpu().numpy().astype(np.float64)
                tip_sdfs = scene_sdf.object_sdf_np(np.vstack([ap_np[0:5], ap_np[20:25]]))
                min_tip_sdf_mm = float(np.min(tip_sdfs) * 1000.0) if len(tip_sdfs) else 0.0

                if not fast_preview:
                    live_obj = self._ensure_vf_live_object_unlocked(self._preview_data)
                    if live_obj is not None:
                        preset = self._resolve_vf_preset_unlocked(live_obj)
                        fr_pre = SolveFrame(palm_pos=palm_pos_w.copy(), palm_rot=palm_rot_w.copy(), q_hand=qp.copy(), metrics=None)
                        fr_grasp = SolveFrame(palm_pos=palm_pos_w.copy(), palm_rot=palm_rot_w.copy(), q_hand=qg.copy(), metrics=None)
                        m_grasp = ensure_frame_metrics(
                            fr_grasp,
                            live_obj,
                            self.synth.skel_hand,
                            field_type=str(self.vf_cfg["vf_field_type"]),
                            decay_lambda=float(self.vf_cfg["vf_decay_lambda"]),
                            preset_name=preset,
                            run_lift_test=False,
                        )
                        self._vf_frames = [fr_pre, fr_grasp]
                        self._vf_frame_idx = 1 if bool(show_grasp_pose) else 0
                        self._vf_frame_arm_qs = {0: q_arm.copy(), 1: q_arm.copy()}
                        self._last_vf_metrics = m_grasp
                        opp_deg = float(m_grasp.opposition_angle_deg)
                    else:
                        opp_deg = 0.0
                    self._cached_overlay_key = None
                else:
                    opp_deg = float(getattr(self._last_vf_metrics, "opposition_angle_deg", 0.0)) if self._last_vf_metrics is not None else 0.0

            hud = None if fast_preview else self.get_grabability_hud_dict()
            err_mm = float(p_err) * 1000.0
            status = (
                f"{'IK OK' if ik_ok else 'IK OOR'} | Err {err_mm:.1f}mm | "
                f"Tip SDF {min_tip_sdf_mm:+.1f}mm | Opp {opp_deg:.0f} deg"
            )
            return {
                "ik_ok": ik_ok,
                "p_err_mm": round(err_mm, 2),
                "r_err_deg": round(float(math.degrees(r_err)), 1),
                "min_tip_sdf_mm": round(min_tip_sdf_mm, 2),
                "opposition_angle_deg": round(opp_deg, 1),
                "q_arm_7d": q_arm.tolist(),
                "q_hand_pre_18d": qp.tolist(),
                "q_hand_grasp_18d": qg.tolist(),
                "hud": hud,
                "status": status,
            }

    def preview_joint_pose(
        self,
        q_arm_7d: Sequence[float],
        q_hand_18d: Sequence[float],
        q_hand_pre: Optional[Sequence[float]] = None,
        fast_preview: bool = False,
    ) -> Dict[str, object]:
        """Direct 25-DoF FK preview (`7 Arm + 18 Hand`): updates preview, computes relative palm pose & SDF."""
        qa = np.clip(np.asarray(q_arm_7d, dtype=np.float64).reshape(7), FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
        qg = np.clip(np.asarray(q_hand_18d, dtype=np.float64).reshape(18), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
        qp = (
            np.clip(np.asarray(q_hand_pre, dtype=np.float64).reshape(18), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
            if q_hand_pre is not None
            else make_preshape_from_grasp(qg, aperture=0.45)
        )
        with self.lock:
            with self.sim.data_lock:
                self.replay_active = False
                self.preview_active = True
                self._interactive_drag_fast = bool(fast_preview)
                self._last_preview_q_arm = qa.copy()
                self._render_scratch_pose(qa, qg)
                palm_pos_w = self._preview_data.xpos[self.synth.palm_body_id].copy().astype(np.float64)
                palm_rot_w = self._preview_data.xmat[self.synth.palm_body_id].reshape(3, 3).copy().astype(np.float64)
                obj_pos, obj_rot, _ = get_object_canonical_frame(
                    self.sim.model, self.sim.data, self.target_body_name
                )
                rel_xyz = (obj_rot.T @ (palm_pos_w - obj_pos)).astype(np.float64)
                rel_rpy = palm_rot_obj_to_rel_rpy_deg(obj_rot.T @ palm_rot_w)

                _, scene_sdf = self._get_cached_obj_and_sdf_unlocked()
                with torch.no_grad():
                    st = self.synth.robot_kin.forward_hand_from_palm(
                        torch.tensor(palm_pos_w, dtype=self.synth.robot_kin.dtype, device=self.synth.gpu_device).view(1, 3),
                        torch.tensor(palm_rot_w, dtype=self.synth.robot_kin.dtype, device=self.synth.gpu_device).view(1, 3, 3),
                        torch.tensor(qg, dtype=self.synth.robot_kin.dtype, device=self.synth.gpu_device).view(1, 18),
                    )
                    ap_np = st.anchor_pos[0].detach().cpu().numpy().astype(np.float64)
                tip_sdfs = scene_sdf.object_sdf_np(np.vstack([ap_np[0:5], ap_np[20:25]]))
                min_tip_sdf_mm = float(np.min(tip_sdfs) * 1000.0) if len(tip_sdfs) else 0.0

                if not fast_preview:
                    live_obj = self._ensure_vf_live_object_unlocked(self._preview_data)
                    if live_obj is not None:
                        preset = self._resolve_vf_preset_unlocked(live_obj)
                        fr_pre = SolveFrame(palm_pos=palm_pos_w.copy(), palm_rot=palm_rot_w.copy(), q_hand=qp.copy(), metrics=None)
                        fr_g = SolveFrame(palm_pos=palm_pos_w.copy(), palm_rot=palm_rot_w.copy(), q_hand=qg.copy(), metrics=None)
                        m_g = ensure_frame_metrics(
                            fr_g,
                            live_obj,
                            self.synth.skel_hand,
                            field_type=str(self.vf_cfg["vf_field_type"]),
                            decay_lambda=float(self.vf_cfg["vf_decay_lambda"]),
                            preset_name=preset,
                            run_lift_test=False,
                        )
                        self._vf_frames = [fr_pre, fr_g]
                        self._vf_frame_idx = 1
                        self._vf_frame_arm_qs = {0: qa.copy(), 1: qa.copy()}
                        self._last_vf_metrics = m_g
                        opp_deg = float(m_g.opposition_angle_deg)
                    else:
                        opp_deg = 0.0
                    self._cached_overlay_key = None
                else:
                    opp_deg = float(getattr(self._last_vf_metrics, "opposition_angle_deg", 0.0)) if self._last_vf_metrics is not None else 0.0

            hud = None if fast_preview else self.get_grabability_hud_dict()
            status = f"25-DoF FK | Tip SDF {min_tip_sdf_mm:+.1f}mm | Opp {opp_deg:.0f} deg"
            return {
                "q_arm_7d": qa.tolist(),
                "q_hand_18d": qg.tolist(),
                "q_hand_pre_18d": qp.tolist(),
                "rel_xyz": rel_xyz.tolist(),
                "rel_rpy_deg": rel_rpy.tolist(),
                "palm_pos_w": palm_pos_w.tolist(),
                "min_tip_sdf_mm": round(min_tip_sdf_mm, 2),
                "opposition_angle_deg": round(opp_deg, 1),
                "hud": hud,
                "status": status,
            }

    def capture_current_keyframe(
        self,
        label: str,
        role: str,
        q_arm_7d: Sequence[float],
        q_hand_18d: Sequence[float],
        rel_xyz: Optional[Sequence[float]] = None,
        rel_rpy_deg: Optional[Sequence[float]] = None,
        duration_steps: int = 14,
    ) -> Dict[str, object]:
        """Captures exact 25-DoF + object-frame + OBB-frame state into a `HumanGraspKeyframe` dict."""
        qa = np.clip(np.asarray(q_arm_7d, dtype=np.float64).reshape(7), FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
        qh = np.clip(np.asarray(q_hand_18d, dtype=np.float64).reshape(18), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)
        with self.lock:
            with self.sim.data_lock:
                self._render_scratch_pose(qa, qh)
                palm_pos_w = self._preview_data.xpos[self.synth.palm_body_id].copy().astype(np.float64)
                palm_rot_w = self._preview_data.xmat[self.synth.palm_body_id].reshape(3, 3).copy().astype(np.float64)
                obj_pos, obj_rot, _ = get_object_canonical_frame(
                    self.sim.model, self.sim.data, self.target_body_name
                )
                obj_m = ObjectPhysicsModel.from_mujoco(
                    self.sim.model, self.sim.data, self.target_body_name, table_z=self.table_z
                )
                obb_ctr, R_obb, _ = get_object_obb_frame(obj_m)
                p_obj = (obj_rot.T @ (palm_pos_w - obj_pos)).astype(np.float64)
                R_obj = obj_rot.T @ palm_rot_w
                p_obb = (R_obb.T @ (palm_pos_w - obb_ctr)).astype(np.float64)
                R_obb_loc = R_obb.T @ palm_rot_w
                r_ui = list(rel_xyz) if rel_xyz is not None else p_obj.tolist()
                rpy_ui = list(rel_rpy_deg) if rel_rpy_deg is not None else palm_rot_obj_to_rel_rpy_deg(R_obj).tolist()

        kf = HumanGraspKeyframe(
            kf_index=0,
            label=str(label),
            role=str(role),
            palm_pos_obj=p_obj.tolist(),
            palm_quat_obj=rotmat_to_quat_wxyz(R_obj).tolist(),
            palm_pos_obb=p_obb.tolist(),
            palm_quat_obb=rotmat_to_quat_wxyz(R_obb_loc).tolist(),
            q_arm_7d=qa.tolist(),
            q_hand_18d=qh.tolist(),
            rel_xyz_ui=[float(x) for x in r_ui],
            rel_rpy_deg_ui=[float(x) for x in rpy_ui],
            duration_steps=int(duration_steps),
        )
        return kf.to_dict()

    def auto_generate_keyframes(
        self,
        rel_xyz: Sequence[float],
        rel_rpy_deg: Sequence[float],
        q_arm_7d: Optional[Sequence[float]],
        q_hand_pre: Sequence[float],
        q_hand_grasp: Sequence[float],
        n_keyframes: int = 5,
    ) -> Dict[str, object]:
        """Generates N keyframes around the middle `★ Ideal Grasp` and solves chained 7-DoF IK for each."""
        qp = np.asarray(q_hand_pre, dtype=np.float64).reshape(18)
        qg = np.asarray(q_hand_grasp, dtype=np.float64).reshape(18)
        with self.lock:
            with self.sim.data_lock:
                palm_pos_w, palm_rot_w, obj_pos, obj_rot, _ = self._compute_snapshot_world_pose_unlocked(
                    rel_xyz, rel_rpy_deg
                )
                obj_m = ObjectPhysicsModel.from_mujoco(
                    self.sim.model, self.sim.data, self.target_body_name, table_z=self.table_z
                )
                obb_ctr, R_obb, _ = get_object_obb_frame(obj_m)
                p_obj = (obj_rot.T @ (palm_pos_w - obj_pos)).astype(np.float64)
                R_obj = obj_rot.T @ palm_rot_w
                p_obb = (R_obb.T @ (palm_pos_w - obb_ctr)).astype(np.float64)
                R_obb_loc = R_obb.T @ palm_rot_w

                if q_arm_7d is not None:
                    qa_mid = np.clip(np.asarray(q_arm_7d, dtype=np.float64).reshape(7), FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)
                else:
                    qa_mid, _, _, _, _ = self.synth.planner.solve_oriented_grasp_ik(
                        palm_pos_w, palm_rot_w, standoff_vec=np.zeros(3), pos_tol=0.008, rot_tol=0.14, max_iters=36
                    )

                kfs, mid = build_auto_n_keyframes(
                    base_palm_pos_obj=p_obj,
                    base_palm_rot_obj=R_obj,
                    base_palm_pos_obb=p_obb,
                    base_palm_rot_obb=R_obb_loc,
                    base_rel_xyz_ui=rel_xyz,
                    base_rel_rpy_deg_ui=rel_rpy_deg,
                    q_arm_grasp_7d=qa_mid,
                    q_hand_pre_18d=qp,
                    q_hand_grasp_18d=qg,
                    n_keyframes=int(n_keyframes),
                )
                # Solve chained IK for all non-mid keyframes so direct joint sliders stay accurate per KF
                prev_q = qa_mid
                for ik_idx in range(mid - 1, -1, -1):
                    kf = kfs[ik_idx]
                    pw = obj_pos + obj_rot @ np.asarray(kf.palm_pos_obj, dtype=np.float64)
                    Rw = obj_rot @ quat_wxyz_to_rotmat(kf.palm_quat_obj)
                    q_sol, _, _, pe, _ = self.synth.planner.solve_oriented_grasp_ik(
                        pw, Rw, standoff_vec=np.zeros(3), seed_qs=[prev_q], pos_tol=0.010, rot_tol=0.22, max_iters=32
                    )
                    if pe <= 0.04:
                        kf.q_arm_7d = q_sol.tolist()
                        prev_q = q_sol
                prev_q = qa_mid
                for ik_idx in range(mid + 1, len(kfs)):
                    kf = kfs[ik_idx]
                    pw = obj_pos + obj_rot @ np.asarray(kf.palm_pos_obj, dtype=np.float64)
                    Rw = obj_rot @ quat_wxyz_to_rotmat(kf.palm_quat_obj)
                    q_sol, _, _, pe, _ = self.synth.planner.solve_oriented_grasp_ik(
                        pw, Rw, standoff_vec=np.zeros(3), seed_qs=[prev_q], pos_tol=0.012, rot_tol=0.28, max_iters=32
                    )
                    if pe <= 0.045:
                        kf.q_arm_7d = q_sol.tolist()
                        prev_q = q_sol

        kf_dicts = [kf.to_dict() for kf in kfs]
        prev = self.preview_keyframe_sequence(kf_dicts, start_idx=mid)
        return {
            "keyframes": kf_dicts,
            "grasp_keyframe_idx": int(mid),
            "hud": prev.get("hud"),
            "status": f"Generated {len(kfs)} keyframes (Ideal Grasp at #{mid})",
        }

    def preview_keyframe_sequence(
        self,
        keyframes: Sequence[Dict[str, object]],
        start_idx: int = 0,
    ) -> Dict[str, object]:
        """Loads N keyframes into the preview scrubber timeline so Step / Play animates all KFs."""
        if not keyframes:
            return {"total_frames": 0, "hud": self.get_grabability_hud_dict(), "status": "No keyframes."}
        idx = max(0, min(int(start_idx), len(keyframes) - 1))
        with self.lock:
            with self.sim.data_lock:
                self.replay_active = False
                obj_pos, obj_rot, _ = get_object_canonical_frame(
                    self.sim.model, self.sim.data, self.target_body_name
                )
                frames: List[SolveFrame] = []
                arm_qs: Dict[int, np.ndarray] = {}
                live_obj = self._ensure_vf_live_object_unlocked(self.sim.data)
                preset = self._resolve_vf_preset_unlocked(live_obj) if live_obj is not None else "all_5_precision"
                for ki, kfd in enumerate(keyframes):
                    kf = HumanGraspKeyframe.from_dict(kfd)
                    pw = obj_pos + obj_rot @ np.asarray(kf.palm_pos_obj, dtype=np.float64).reshape(3)
                    Rw = obj_rot @ quat_wxyz_to_rotmat(kf.palm_quat_obj)
                    qh = np.asarray(kf.q_hand_18d, dtype=np.float64).reshape(18)
                    qa = np.asarray(kf.q_arm_7d, dtype=np.float64).reshape(7)
                    frames.append(SolveFrame(palm_pos=pw, palm_rot=Rw, q_hand=qh, metrics=None))
                    arm_qs[ki] = qa
                self._vf_frames = frames
                self._vf_frame_arm_qs = arm_qs
                self._vf_frame_idx = idx
                self.preview_active = True
                self._render_scratch_pose(arm_qs[idx], frames[idx].q_hand)
                if live_obj is not None:
                    self._last_vf_metrics = ensure_frame_metrics(
                        frames[idx],
                        live_obj,
                        self.synth.skel_hand,
                        field_type=str(self.vf_cfg["vf_field_type"]),
                        decay_lambda=float(self.vf_cfg["vf_decay_lambda"]),
                        preset_name=preset,
                        run_lift_test=False,
                    )
                self._cached_overlay_key = None
        hud = self.get_grabability_hud_dict()
        return {
            "total_frames": len(keyframes),
            "frame_idx": idx,
            "hud": hud,
            "status": f"Loaded {len(keyframes)} keyframes (showing #{idx})",
        }

    def get_taught_affordance_summary(self, snapshot_dir: Optional[str] = None) -> Dict[str, object]:
        """Returns learned cross-object grasp-region insight for the live scene object."""
        sdir = snapshot_dir or DEFAULT_SNAPSHOT_DIR
        with self.lock:
            if self.sim is None:
                return {"has_insight": False, "top_part": "", "similarity": 0.0, "summary": "No scene loaded.", "priors": []}
            with self.sim.data_lock:
                obj_m = ObjectPhysicsModel.from_mujoco(
                    self.sim.model, self.sim.data, self.target_body_name, table_z=self.table_z
                )
            aid = (
                f"usdcraft:{self._active_usdcraft_entry.asset_id}"
                if self._active_usdcraft_entry is not None
                else str(self._last_spawn_choice)
            )
            ptype = (
                str(self._active_usdcraft_entry.physics_type)
                if self._active_usdcraft_entry is not None
                else "rigid"
            )
            priors = KeyframeImitationLearner.infer_taught_affordances_for_object(
                obj_model=obj_m,
                asset_id=aid,
                shape_label=str(self.target_shape_label),
                physics_type=ptype,
                table_z=self.table_z,
                snapshot_dir=sdir,
                max_priors=4,
                include_archetype_seeds=False,
            )
        if not priors:
            return {
                "has_insight": False,
                "top_part": "",
                "similarity": 0.0,
                "summary": "Insight: No user keyframes taught for this shape family yet.",
                "priors": [],
            }
        top = priors[0]
        return {
            "has_insight": True,
            "top_part": str(top.matched_part.geom_name),
            "similarity": round(float(top.similarity), 3),
            "summary": f"Insight: {top.reason}",
            "priors": [{"snapshot": p.snapshot.name, "part": p.matched_part.geom_name, "sim": round(p.similarity, 3)} for p in priors],
        }

    def snap_human_snapshot_to_surface(
        self,
        rel_xyz: Sequence[float],
        rel_rpy_deg: Sequence[float],
        q_hand_grasp: np.ndarray,
        aperture: float = 0.45,
        active_digits: Sequence[str] = ("TH", "FF", "MF", "RF", "LF"),
        engagement_level: str = "precision",
    ) -> Dict[str, object]:
        """Auto-snaps palm & active fingers onto real object SDF normals and refreshes preview."""
        with self.lock:
            with self.sim.data_lock:
                palm_pos_w, palm_rot_w, obj_pos, obj_rot, _ = self._compute_snapshot_world_pose_unlocked(
                    rel_xyz, rel_rpy_deg
                )
                obj_m = ObjectPhysicsModel.from_mujoco(
                    self.sim.model, self.sim.data, self.target_body_name, table_z=self.table_z
                )
                scene_sdf = GPUSceneSDF.from_mujoco(
                    self.sim.model,
                    self.sim.data,
                    obj_m,
                    self.synth.robot_body_ids,
                    table_z=self.table_z,
                    device=self.synth.gpu_device,
                )
                p_snapped, _, qh_pre, qh_grasp, snap_diag = snap_hand_to_object_surface(
                    palm_pos_w=palm_pos_w,
                    palm_rot_w=palm_rot_w,
                    q_hand_grasp_18d=q_hand_grasp,
                    robot_kin=self.synth.robot_kin,
                    scene_sdf=scene_sdf,
                    table_z=self.table_z,
                    active_digits=active_digits,
                    engagement_level=engagement_level,
                    aperture=float(aperture),
                )
                rel_xyz_snapped = (obj_rot.T @ (p_snapped - obj_pos)).astype(np.float64)

        prev = self.preview_human_snapshot(
            rel_xyz=rel_xyz_snapped,
            rel_rpy_deg=rel_rpy_deg,
            q_hand_pre=qh_pre,
            q_hand_grasp=qh_grasp,
            show_grasp_pose=True,
            active_digits=active_digits,
            engagement_level=engagement_level,
        )
        return {
            "rel_xyz": rel_xyz_snapped.tolist(),
            "rel_rpy_deg": [float(x) for x in rel_rpy_deg],
            "q_hand_pre_18d": qh_pre,
            "q_hand_grasp_18d": qh_grasp,
            "snap_diag": snap_diag,
            "preview_diag": prev,
            "status": (
                f"Snapped ({snap_diag['n_tips_in_contact']} tips, SDF {snap_diag['min_tip_sdf_mm']:+.1f}mm) | "
                f"{prev['status']}"
            ),
        }

    def freeze_webcam_hand_pose(
        self,
        pose: TrackedHandPose,
        rel_xyz: Sequence[float],
        rel_rpy_deg: Sequence[float],
        aperture: float = 0.45,
        active_digits: Sequence[str] = ("TH", "FF", "MF", "RF", "LF"),
        engagement_level: str = "precision",
    ) -> Dict[str, object]:
        """Retargets a frozen webcam 21-keypoint `TrackedHandPose` onto the live preview object."""
        qp, qg, rt_diag = retarget_tracked_hand_to_snapshot_joints(pose, aperture=float(aperture))
        prev = self.preview_human_snapshot(
            rel_xyz=rel_xyz,
            rel_rpy_deg=rel_rpy_deg,
            q_hand_pre=qp,
            q_hand_grasp=qg,
            show_grasp_pose=True,
            active_digits=active_digits,
            engagement_level=engagement_level,
        )
        return {
            "q_hand_pre_18d": qp,
            "q_hand_grasp_18d": qg,
            "retarget_diag": rt_diag,
            "preview_diag": prev,
            "status": (
                f"Frozen Webcam Hand (curl={rt_diag['avg_curl_norm']:.2f}, pinch={rt_diag['pinch_distance_m']*1000:.0f}mm) | "
                f"{prev['status']}"
            ),
        }

    def test_and_save_human_snapshot(
        self,
        name: str,
        grasp_archetype: str,
        rel_xyz: Sequence[float],
        rel_rpy_deg: Sequence[float],
        q_hand_pre: np.ndarray,
        q_hand_grasp: np.ndarray,
        synergies: Optional[Dict[str, float]] = None,
        active_digits: Sequence[str] = ("TH", "FF", "MF", "RF", "LF"),
        engagement_level: str = "precision",
        source: str = "studio_slider",
        run_physics_test: bool = True,
        save: bool = True,
        snapshot_dir: Optional[str] = None,
        on_frame: Optional[Callable[[Dict[str, object]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        keyframes: Optional[Sequence[Dict[str, object]]] = None,
        grasp_keyframe_idx: int = -1,
        improv_level: float = 0.0,
        q_arm_7d: Optional[Sequence[float]] = None,
        step_delay_s: float = 0.0,
        step_delay_fn: Optional[Callable[[], float]] = None,
    ) -> Dict[str, object]:
        """
        Tests the current posed human snapshot (or full N-keyframe trajectory + optional improvisation)
        in live MuJoCo physics (`execute_pick`) and saves a v2.0 SE(3) + OBB + Sub-Part Insight snapshot.
        """
        qp = np.asarray(q_hand_pre, dtype=np.float64).reshape(18)
        qg = np.asarray(q_hand_grasp, dtype=np.float64).reshape(18)
        entry = self._active_usdcraft_entry
        aid = f"usdcraft:{entry.asset_id}" if entry is not None else str(self._last_spawn_choice)
        cat = str(getattr(entry, "category", grasp_archetype)) if entry is not None else str(grasp_archetype)
        ptype = str(getattr(entry, "physics_type", "rigid")) if entry is not None else "rigid"

        kf_objs: List[HumanGraspKeyframe] = []
        g_idx_use = -1
        with self.lock:
            with self.sim.data_lock:
                self._reset_robot_and_settle_unlocked()
                palm_pos_w, palm_rot_w, obj_pos, obj_rot, is_deform = self._compute_snapshot_world_pose_unlocked(
                    rel_xyz, rel_rpy_deg
                )
                obj_m = ObjectPhysicsModel.from_mujoco(
                    self.sim.model, self.sim.data, self.target_body_name, table_z=self.table_z
                )
                scene_sdf = GPUSceneSDF.from_mujoco(
                    self.sim.model,
                    self.sim.data,
                    obj_m,
                    self.synth.robot_body_ids,
                    table_z=self.table_z,
                    device=self.synth.gpu_device,
                )
                obb_ctr, R_obb, obb_half = get_object_obb_frame(obj_m)
                palm_pos_obj = (obj_rot.T @ (palm_pos_w - obj_pos)).astype(np.float64)
                palm_rot_obj = obj_rot.T @ palm_rot_w
                palm_quat_obj = rotmat_to_quat_wxyz(palm_rot_obj)
                palm_pos_obb = (R_obb.T @ (palm_pos_w - obb_ctr)).astype(np.float64)
                palm_quat_obb = rotmat_to_quat_wxyz(R_obb.T @ palm_rot_w)
                app_obj = -palm_rot_obj[:, 1]
                app_obj = app_obj / max(float(np.linalg.norm(app_obj)), 1e-9)

                if keyframes and len(keyframes) >= 2:
                    kf_objs = [HumanGraspKeyframe.from_dict(k) for k in keyframes]
                    for idx_k, kf in enumerate(kf_objs):
                        kf.kf_index = idx_k
                    g_idx_use = int(grasp_keyframe_idx)
                    if not (0 <= g_idx_use < len(kf_objs)):
                        g_matches = [i for i, k in enumerate(kf_objs) if str(k.role).lower() == "grasp"]
                        g_idx_use = g_matches[0] if g_matches else (len(kf_objs) // 2)
                    # Override base pose & qg from middle ★ Ideal Grasp keyframe if valid
                    kf_mid = kf_objs[g_idx_use]
                    palm_pos_obj = np.asarray(kf_mid.palm_pos_obj, dtype=np.float64).reshape(3)
                    palm_quat_obj = np.asarray(kf_mid.palm_quat_obj, dtype=np.float64).reshape(4)
                    palm_pos_obb = np.asarray(kf_mid.palm_pos_obb, dtype=np.float64).reshape(3)
                    palm_quat_obb = np.asarray(kf_mid.palm_quat_obb, dtype=np.float64).reshape(4)
                    palm_pos_w = obj_pos + obj_rot @ palm_pos_obj
                    palm_rot_w = obj_rot @ quat_wxyz_to_rotmat(palm_quat_obj)
                    qg = np.asarray(kf_mid.q_hand_18d, dtype=np.float64).reshape(18)
                    qp = np.asarray(kf_objs[max(0, g_idx_use - 1)].q_hand_18d, dtype=np.float64).reshape(18)

                insight = extract_teaching_insight(
                    palm_pos_w=palm_pos_w,
                    palm_rot_w=palm_rot_w,
                    q_hand_grasp_18d=qg,
                    obj_model=obj_m,
                    robot_kin=self.synth.robot_kin,
                    scene_sdf=scene_sdf,
                    table_z=self.table_z,
                    physics_type=ptype,
                )

                bid = int(self.sim.model.body(self.target_body_name).id)
                snap_data = mujoco.MjData(self.sim.model)
                snap_data.qpos[:] = self.sim.data.qpos[:]
                snap_data.qvel[:] = self.sim.data.qvel[:]
                snap_data.ctrl[:] = self.sim.data.ctrl[:]
                mujoco.mj_forward(self.sim.model, snap_data)
                planned_pos = self._target_world_pos_unlocked(snap_data)
                planned_quat = snap_data.xquat[bid].copy()

            plan: Optional[GraspPlan] = None
            plan_diag: Dict[str, object] = {}
            if kf_objs:
                wpts_w = [
                    {
                        "palm_pos_w": (obj_pos + obj_rot @ np.asarray(kf.palm_pos_obj, dtype=np.float64)).tolist(),
                        "palm_rot_w": (obj_rot @ quat_wxyz_to_rotmat(kf.palm_quat_obj)).tolist(),
                        "q_arm_seed_7d": kf.q_arm_7d,
                        "q_hand_18d": kf.q_hand_18d,
                        "role": kf.role,
                        "label": kf.label,
                        "duration_steps": kf.duration_steps,
                    }
                    for kf in kf_objs
                ]
                tmp_snap = HumanGraspSnapshot(
                    snapshot_id="transient_test",
                    name=str(name or "Test"),
                    asset_id=aid,
                    shape_label=str(self.target_shape_label),
                    physics_type=ptype,
                    grasp_archetype=str(grasp_archetype),
                    palm_pos_obj=palm_pos_obj.tolist(),
                    palm_quat_obj=palm_quat_obj.tolist(),
                    palm_pos_obb=palm_pos_obb.tolist(),
                    palm_quat_obb=palm_quat_obb.tolist(),
                    approach_dir_obj=app_obj.tolist(),
                    obb_half=obb_half.tolist(),
                    q_hand_pre_18d=qp.tolist(),
                    q_hand_grasp_18d=qg.tolist(),
                    active_digits=[str(d) for d in active_digits],
                    engagement_level=str(engagement_level),
                    keyframes=[k.to_dict() for k in kf_objs],
                    grasp_keyframe_idx=g_idx_use,
                    grasp_region_obb_norm=list(insight["grasp_region_obb_norm"]),
                    approach_dir_obb=list(insight["approach_dir_obb"]),
                    local_part_shape=dict(insight["local_part_shape"]),
                )
                nearest_sp = min(
                    obj_m.sub_parts,
                    key=lambda sp: float(np.linalg.norm(sp.center_world - np.asarray(insight["contact_ctr_world"]))),
                )
                prior = TaughtAffordancePrior(
                    snapshot=tmp_snap,
                    matched_part=nearest_sp,
                    similarity=1.0,
                    exact_match=True,
                    target_region_world=np.asarray(insight["contact_ctr_world"]),
                    reason="Direct Keyframe Improv Test",
                )

                if float(improv_level) > 0.05:
                    trajs = KeyframeImitationLearner.generate_improvisational_keyframe_trajectories(
                        prior=prior,
                        model=self.sim.model,
                        live_data=snap_data,
                        body_name=self.target_body_name,
                        obj_model=obj_m,
                        scene_sdf=scene_sdf,
                        robot_kin=self.synth.robot_kin,
                        table_z=self.table_z,
                        improv_level=float(improv_level),
                        n_variants=4,
                        seed=int(time.time() * 1000) % 100000,
                    )
                    for tr in reversed(trajs):
                        topo_tr = (
                            f"human_improv:{grasp_archetype}"
                            if float(tr["improv_used"]) > 0.01
                            else f"human_keyframes:{grasp_archetype}"
                        )
                        p_try, d_try = self.synth.build_plan_from_keyframes(
                            snap_data,
                            self.target_body_name,
                            keyframes=tr["waypoints"],
                            grasp_idx=int(tr["grasp_idx"]),
                            topology=topo_tr,
                            active_digits=active_digits,
                            engagement_level=engagement_level,
                            verify_in_sim=bool(run_physics_test),
                            taught_note=str(tr["note"]),
                        )
                        plan_diag = d_try
                        if p_try is not None:
                            plan = p_try
                            break
                    if plan is None:
                        p_raw, d_raw = self.synth.build_plan_from_keyframes(
                            snap_data,
                            self.target_body_name,
                            keyframes=wpts_w,
                            grasp_idx=g_idx_use,
                            topology=f"human_keyframes:{grasp_archetype}",
                            active_digits=active_digits,
                            engagement_level=engagement_level,
                            verify_in_sim=bool(run_physics_test),
                            taught_note=f"Taught {len(kf_objs)} KFs ({insight['matched_part_name']})",
                        )
                        if p_raw is not None:
                            plan, plan_diag = p_raw, d_raw
                else:
                    plan, plan_diag = self.synth.build_plan_from_keyframes(
                        snap_data,
                        self.target_body_name,
                        keyframes=wpts_w,
                        grasp_idx=g_idx_use,
                        topology=f"human_keyframes:{grasp_archetype}",
                        active_digits=active_digits,
                        engagement_level=engagement_level,
                        verify_in_sim=bool(run_physics_test),
                        taught_note=f"Taught {len(kf_objs)} KFs ({insight['matched_part_name']})",
                    )
                    if plan is None:
                        anchor_trajs = KeyframeImitationLearner.generate_improvisational_keyframe_trajectories(
                            prior=prior,
                            model=self.sim.model,
                            live_data=snap_data,
                            body_name=self.target_body_name,
                            obj_model=obj_m,
                            scene_sdf=scene_sdf,
                            robot_kin=self.synth.robot_kin,
                            table_z=self.table_z,
                            improv_level=0.0,
                            n_variants=1,
                            seed=0,
                        )
                        for tr in anchor_trajs:
                            p_anc, d_anc = self.synth.build_plan_from_keyframes(
                                snap_data,
                                self.target_body_name,
                                keyframes=tr["waypoints"],
                                grasp_idx=int(tr["grasp_idx"]),
                                topology=f"human_keyframes:{grasp_archetype}",
                                active_digits=active_digits,
                                engagement_level=engagement_level,
                                verify_in_sim=bool(run_physics_test),
                                taught_note=f"SDF-Snapped {len(kf_objs)} KFs ({insight['matched_part_name']})",
                            )
                            if p_anc is not None:
                                plan, plan_diag = p_anc, d_anc
                                break
            else:
                plan, plan_diag = self.synth.build_plan_from_snapshot(
                    snap_data,
                    self.target_body_name,
                    palm_pos_w=palm_pos_w,
                    palm_rot_w=palm_rot_w,
                    q_hand_pre=qp,
                    q_hand_grasp=qg,
                    topology=f"human_snapshot:{grasp_archetype}",
                    active_digits=active_digits,
                    engagement_level=engagement_level,
                    verify_in_sim=bool(run_physics_test),
                )
                if plan is None:
                    p_sn, R_sn, qp_sn, qg_sn, _ = snap_hand_to_object_surface(
                        palm_pos_w=palm_pos_w,
                        palm_rot_w=palm_rot_w,
                        q_hand_grasp_18d=qg,
                        robot_kin=self.synth.robot_kin,
                        scene_sdf=scene_sdf,
                        table_z=self.table_z,
                        active_digits=active_digits,
                        engagement_level=engagement_level,
                    )
                    p_sn_plan, d_sn_plan = self.synth.build_plan_from_snapshot(
                        snap_data,
                        self.target_body_name,
                        palm_pos_w=p_sn,
                        palm_rot_w=R_sn,
                        q_hand_pre=qp_sn,
                        q_hand_grasp=qg_sn,
                        topology=f"human_snapshot:{grasp_archetype}",
                        active_digits=active_digits,
                        engagement_level=engagement_level,
                        verify_in_sim=bool(run_physics_test),
                    )
                    if p_sn_plan is not None:
                        plan, plan_diag = p_sn_plan, d_sn_plan

        exec_res: Optional[Dict[str, object]] = None
        verified = False
        peak_cm = 0.0
        opp_deg = float(plan_diag.get("hold_opp_angle_deg", 0.0))

        if run_physics_test and plan is not None:
            with self.lock:
                self.ranked_plans = [plan]
                self._planned_obj_pos = planned_pos
                self._planned_obj_quat = planned_quat
            exec_res = self.execute_pick(
                cand_choice="0",
                also_place=False,
                record_video=False,
                record_replay=True,
                log_hard_case=False,
                max_attempts=1,
                on_frame=on_frame,
                cancel_event=cancel_event,
                step_delay_s=float(step_delay_s),
                step_delay_fn=step_delay_fn,
                skip_auto_replan=True,
            )
            sc = int(exec_res.get("sc", 0))
            peak_cm = float(exec_res.get("peak_cm", 0.0))
            min_lift = 5.0 if is_deform else 6.0
            verified = bool(sc == 0 and peak_cm >= min_lift)

        clean_name = str(name or "").strip() or f"{self.target_shape_label} ({grasp_archetype})"
        sid_slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_")[:36] or "snap"
        sid = f"{sid_slug}_{int(time.time()) % 100000:05d}"

        snapshot = HumanGraspSnapshot(
            snapshot_id=sid,
            name=clean_name,
            asset_id=aid,
            shape_label=str(self.target_shape_label),
            category=cat,
            physics_type=ptype,
            grasp_archetype=str(grasp_archetype),
            palm_pos_obj=palm_pos_obj.tolist(),
            palm_quat_obj=palm_quat_obj.tolist(),
            palm_pos_obb=palm_pos_obb.tolist(),
            palm_quat_obb=palm_quat_obb.tolist(),
            approach_dir_obj=app_obj.tolist(),
            obb_half=obb_half.tolist(),
            q_hand_pre_18d=qp.tolist(),
            q_hand_grasp_18d=qg.tolist(),
            synergies={k: float(v) for k, v in (synergies or HumanEigengraspModel.default_synergies(grasp_archetype)).items()},
            rel_xyz_ui=[float(x) for x in rel_xyz],
            rel_rpy_deg_ui=[float(x) for x in rel_rpy_deg],
            active_digits=[str(d) for d in active_digits],
            engagement_level=str(engagement_level),
            source=str(source),
            verified=bool(verified),
            verify_lift_cm=round(peak_cm, 2),
            verify_opp_deg=round(opp_deg, 1),
            tags=[str(grasp_archetype), ptype] + (["keyframes"] if kf_objs else []),
            schema_version="2.0",
            keyframes=[k.to_dict() for k in kf_objs],
            grasp_keyframe_idx=int(g_idx_use if kf_objs else 0),
            grasp_region_obb_norm=list(insight["grasp_region_obb_norm"]),
            approach_dir_obb=list(insight["approach_dir_obb"]),
            local_part_shape=dict(insight["local_part_shape"]),
        )

        fpath = ""
        if save:
            sdir = snapshot_dir or DEFAULT_SNAPSHOT_DIR
            fpath = SnapshotLibrary.save_snapshot(snapshot, directory=sdir)

        if plan is None:
            reason = str(plan_diag.get("fail_reason") or ("self_col" if plan_diag.get("self_col") else "IK/clearance"))
            status = (
                f"Plan failed ({reason}) "
                f"[err={plan_diag.get('p_err_mm', '--')}mm cam={plan_diag.get('cam_clear_mm', '--')}mm arm={plan_diag.get('arm_clear_mm', '--')}mm]"
            )
        elif run_physics_test:
            status = (
                f"{'VERIFIED' if verified else 'TESTED (Failed)'} peak +{peak_cm:.1f} cm "
                f"| {'Saved ' + sid if fpath else 'Not saved'}"
            )
        elif save:
            status = f"Saved snapshot '{sid}' (untested)"
        else:
            status = "Planned (untested, not saved)"

        return {
            "snapshot": snapshot,
            "filepath": fpath,
            "verified": bool(verified),
            "peak_cm": peak_cm,
            "exec_res": exec_res,
            "plan_diag": plan_diag,
            "status": status,
        }

    def generate_demogen_vla_episodes(
        self,
        snapshot_id: str,
        num_episodes: int = 5,
        out_dir: str = "data/tinytact_v2_demogen",
        num_clutter: int = 1,
        expanded_workspace: bool = True,
        seed: int = 100,
        snapshot_dir: Optional[str] = None,
        jpeg_quality: int = 95,
        progress_cb: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        improv_level: float = 0.35,
        on_frame: Optional[Callable[[Dict[str, object]], None]] = None,
    ) -> Dict[str, object]:
        """
        DemoGen / MimicGen trajectory multiplier: transforms a canonical `HumanGraspSnapshot`
        (and its N keyframes with controlled improvisation) across randomized workbench poses,
        clutter, and perturbed initial head gaze, writing verified 28-DoF `TinyTactVLA v2` HDF5 episodes.
        """
        from tactile.studio_vla_collector import make_vla_frame_recorder, save_studio_vla_episode

        sdir = snapshot_dir or DEFAULT_SNAPSHOT_DIR
        snap = SnapshotLibrary.load_snapshot(snapshot_id, directory=sdir)
        target_choice = str(snap.asset_id or snap.shape_label or self._last_spawn_choice or "dumbbell")
        rng = np.random.default_rng(int(seed))
        os.makedirs(out_dir, exist_ok=True)

        want = max(1, int(num_episodes))
        max_attempts = max(want * 3, want + 4)
        saved_files: List[str] = []
        n_attempted = 0
        ap_val = float(snap.synergies.get("aperture", 0.45)) if isinstance(snap.synergies, dict) else 0.45
        qg_seed = np.asarray(snap.q_hand_grasp_18d, dtype=np.float64)
        imp = float(np.clip(improv_level, 0.0, 1.0))

        while len(saved_files) < want and n_attempted < max_attempts:
            if cancel_event is not None and cancel_event.is_set():
                break
            n_attempted += 1
            ep_seed = int(rng.integers(0, 100000))
            if expanded_workspace:
                rx = float(rng.uniform(0.16, 0.36))
                ry = float(rng.uniform(-0.20, 0.20))
            else:
                rx = float(rng.uniform(0.18, 0.28))
                ry = float(rng.uniform(-0.10, 0.10))
            ryaw = float(rng.uniform(-180.0, 180.0))
            rc = int(rng.integers(0, max(1, int(num_clutter) + 1))) if int(num_clutter) > 0 else 0

            if progress_cb is not None:
                progress_cb(
                    f"DemoGen {len(saved_files)}/{want} (try {n_attempted}/{max_attempts}: xy=[{rx:.2f},{ry:.2f}] yaw={ryaw:.0f} deg)"
                )

            self.spawn_scene(
                shape_choice=target_choice,
                seed=ep_seed,
                num_clutter=rc,
                override_physics=False,
                obj_x=rx,
                obj_y=ry,
                pose_preset="Upright (0, 0, yaw)",
                yaw_deg=ryaw,
            )
            if on_frame is not None:
                on_frame({"_refresh_only": True})

            with self.sim.data_lock:
                self.head_controller.set_enabled(True)
                perturbed_gaze = bool(rng.random() < 0.70)
                if perturbed_gaze and getattr(self.sim, "has_head_gimbal", False):
                    q0_head = self.head_controller.sample_perturbed_initial_gaze(rng)
                    self._apply_head_cmd_unlocked(q0_head, immediate=True)
                else:
                    self._center_head_on_hand_unlocked(immediate=True)

                obj_m = ObjectPhysicsModel.from_mujoco(
                    self.sim.model, self.sim.data, self.target_body_name, table_z=self.table_z
                )
                scene_sdf = GPUSceneSDF.from_mujoco(
                    self.sim.model,
                    self.sim.data,
                    obj_m,
                    self.synth.robot_body_ids,
                    table_z=self.table_z,
                    device=self.synth.gpu_device,
                )
                poses = snapshot_to_world_poses(
                    snap, self.sim.model, self.sim.data, self.target_body_name, obj_m, self.table_z, exact_match=True
                )
                bid = int(self.sim.model.body(self.target_body_name).id)
                snap_data = mujoco.MjData(self.sim.model)
                snap_data.qpos[:] = self.sim.data.qpos[:]
                snap_data.qvel[:] = self.sim.data.qvel[:]
                snap_data.ctrl[:] = self.sim.data.ctrl[:]
                mujoco.mj_forward(self.sim.model, snap_data)
                planned_pos = self._target_world_pos_unlocked(snap_data)
                planned_quat = snap_data.xquat[bid].copy()
                is_deform = bool(
                    self._active_usdcraft_entry is not None and getattr(self._active_usdcraft_entry, "is_deformable", False)
                )

            chosen_plan: Optional[GraspPlan] = None
            if snap.keyframes and len(snap.keyframes) >= 2:
                nearest_sp = min(
                    obj_m.sub_parts,
                    key=lambda sp: float(np.linalg.norm(sp.center_world - obj_m.com_world)),
                )
                prior = TaughtAffordancePrior(
                    snapshot=snap,
                    matched_part=nearest_sp,
                    similarity=1.0,
                    exact_match=True,
                    target_region_world=nearest_sp.center_world.copy(),
                    reason="DemoGen taught N-keyframe",
                )
                trajs = KeyframeImitationLearner.generate_improvisational_keyframe_trajectories(
                    prior=prior,
                    model=self.sim.model,
                    live_data=snap_data,
                    body_name=self.target_body_name,
                    obj_model=obj_m,
                    scene_sdf=scene_sdf,
                    robot_kin=self.synth.robot_kin,
                    table_z=self.table_z,
                    improv_level=imp,
                    n_variants=2 if imp > 0.05 else 1,
                    seed=ep_seed,
                )
                for tr in reversed(trajs):  # try improvised variant first when imp > 0, fall back to anchor
                    cand_plan, _ = self.synth.build_plan_from_keyframes(
                        snap_data,
                        self.target_body_name,
                        keyframes=tr["waypoints"],
                        grasp_idx=int(tr["grasp_idx"]),
                        topology=f"human_demogen:{snap.grasp_archetype}",
                        active_digits=snap.active_digits or ("TH", "FF", "MF", "RF", "LF"),
                        engagement_level=snap.engagement_level,
                        verify_in_sim=False,
                        taught_note=str(tr["note"]),
                    )
                    if cand_plan is not None:
                        chosen_plan = cand_plan
                        break
            if chosen_plan is None:
                for p_w, R_w, standoff_w in poses:
                    p_snapped, R_snapped, qh_pre, qh_grasp, _ = snap_hand_to_object_surface(
                        p_w,
                        R_w,
                        qg_seed,
                        self.synth.robot_kin,
                        scene_sdf,
                        table_z=self.table_z,
                        active_digits=snap.active_digits or ("TH", "FF", "MF", "RF", "LF"),
                        engagement_level=snap.engagement_level,
                        aperture=ap_val,
                    )
                    cand_plan, _ = self.synth.build_plan_from_snapshot(
                        snap_data,
                        self.target_body_name,
                        palm_pos_w=p_snapped,
                        palm_rot_w=R_snapped,
                        q_hand_pre=qh_pre,
                        q_hand_grasp=qh_grasp,
                        standoff_vec_w=standoff_w,
                        topology=f"human_snapshot:{snap.grasp_archetype}",
                        active_digits=snap.active_digits or ("TH", "FF", "MF", "RF", "LF"),
                        engagement_level=snap.engagement_level,
                        verify_in_sim=False,
                    )
                    if cand_plan is not None:
                        chosen_plan = cand_plan
                        break

            if chosen_plan is None:
                continue

            record_cb, assemble_rec = make_vla_frame_recorder(self, jpeg_quality=jpeg_quality)
            with self.lock:
                self.ranked_plans = [chosen_plan]
                self._planned_obj_pos = planned_pos
                self._planned_obj_quat = planned_quat
            res = self.execute_pick(
                cand_choice="0",
                also_place=False,
                record_video=False,
                record_replay=False,
                log_hard_case=False,
                max_attempts=1,
                on_frame=on_frame,
                cancel_event=cancel_event,
                preserve_head_gaze=True,
                frame_recorder_cb=record_cb,
                skip_auto_replan=True,
            )
            peak_cm = float(res.get("peak_cm", 0.0))
            lift_cm = float(res.get("lift_cm", 0.0))
            disp_cm = float(res.get("disp_cm", 0.0))
            sc = int(res.get("sc", 0))
            ep_rec = assemble_rec()
            n_frames = int(ep_rec["qpos_28d"].shape[0])
            min_lift = 5.0 if is_deform else 7.0
            if not (sc == 0 and peak_cm >= min_lift and n_frames >= 20):
                continue

            entry = self._active_usdcraft_entry
            obj_desc = str(self.target_shape_label).replace("_", " ")
            ep_rec.update({
                "task_text": f"pick up and lift the {obj_desc}",
                "skill": "pick_lift",
                "shape_type": str(target_choice),
                "shape_label": str(self.target_shape_label),
                "seed": int(ep_seed),
                "perturbed_init_gaze": bool(perturbed_gaze),
                "neural_reflex": bool(res.get("neural_reflex_used", False)),
                "lift_cm": float(lift_cm),
                "peak_cm": float(peak_cm),
                "disp_cm": float(disp_cm),
                "sc": int(sc),
                "success": True,
                "asset_id": str(getattr(entry, "asset_id", target_choice)),
                "asset_source": "usdcraft" if target_choice.startswith("usdcraft:") else "procedural",
                "physics_type": str(getattr(entry, "physics_type", snap.physics_type or "rigid")),
                "is_deformable": bool(is_deform),
                "source": "demogen_human_snapshot",
                "source_snapshot_id": str(snap.snapshot_id),
            })
            out_path = os.path.join(out_dir, f"demogen_{snap.snapshot_id}_ep{len(saved_files):04d}.h5")
            save_studio_vla_episode(ep_rec, out_path)
            saved_files.append(out_path)

        status = f"DemoGen saved {len(saved_files)}/{want} verified 28-DoF episodes ({n_attempted} attempts) -> {out_dir}"
        return {
            "saved": len(saved_files),
            "attempted": n_attempted,
            "failed": n_attempted - len(saved_files),
            "out_dir": out_dir,
            "files": saved_files,
            "snapshot_id": snap.snapshot_id,
            "status": status,
        }


def build_gradio_app(studio: PhysicsGraspStudio, init_state: Dict[str, object]):
    import gradio as gr

    custom_css = """
    .gradio-container { max-width: 1480px !important; margin: auto !important; }
    .status-banner { font-family: monospace; font-size: 0.90rem; }
    """

    with gr.Blocks(title="DexForgeVLA — Physics Grasp & Manipulation Studio") as demo:
        gr.Markdown(
            """
            # 🦾 Physics-Driven Graspability & Manipulation Studio
            Experiment interactively with **17 procedural & mesh objects**, arbitrary **3D poses, mass & friction**,
            ranked **6-DoF Wrench-Space grasp topologies**, **gentle in-hand placement**, and **CoM anti-tipping pushes** — zero ML, 100% live MuJoCo physics.
            """
        )

        with gr.Row():
            # ---------------- LEFT CONTROL COLUMN ----------------
            with gr.Column(scale=5):
                with gr.Group():
                    gr.Markdown("### 🧪 1. Object, Pose & Physics Lab")
                    with gr.Row():
                        dd_shape = gr.Dropdown(choices=get_available_object_choices(), value="dumbbell", label="Object Shape", scale=2)
                        num_seed = gr.Number(value=42, precision=0, label="Seed", scale=1)
                        sl_clutter = gr.Slider(0, 3, value=1, step=1, label="Clutter", scale=1)

                    with gr.Row():
                        cb_override_phys = gr.Checkbox(value=False, label="Override Mass / Friction")
                        sl_mass = gr.Slider(0.03, 0.50, value=float(init_state["mass_kg"]), step=0.01, label="Mass (kg)")
                        sl_mu = gr.Slider(0.15, 1.50, value=float(init_state["friction_mu"]), step=0.02, label="Friction (mu)")

                    with gr.Row():
                        sl_x = gr.Slider(0.05, 0.55, value=0.23, step=0.005, label="Table X (m)")
                        sl_y = gr.Slider(-0.45, 0.45, value=0.00, step=0.005, label="Table Y (m)")
                        dd_pose = gr.Dropdown(choices=POSE_PRESETS, value="Upright (0, 0, yaw)", label="3D Pose Preset")

                    with gr.Row():
                        sl_roll = gr.Slider(-180, 180, value=float(init_state["roll_deg"]), step=5, label="Roll (deg)")
                        sl_pitch = gr.Slider(-180, 180, value=float(init_state["pitch_deg"]), step=5, label="Pitch (deg)")
                        sl_yaw = gr.Slider(-180, 180, value=float(init_state["yaw_deg"]), step=5, label="Yaw (deg)")

                    with gr.Row():
                        btn_spawn = gr.Button("🔄 Spawn Object & Scene", variant="primary")
                        btn_rand_seed = gr.Button("🎲 Randomize Object + Pose")
                        btn_apply_live = gr.Button("⚡ Apply Pose / Physics Live")
                        btn_reset_arm = gr.Button("🏠 Reset Robot Home")

                    md_obj_info = gr.Markdown(init_state["summary"])

                with gr.Tabs():
                    # ---- TAB 1: PICK & GRASP EXPLORER ----
                    with gr.TabItem("🤏 Pick & Grasp Topologies"):
                        with gr.Row():
                            dd_engine = gr.Dropdown(choices=GRASP_ENGINE_CHOICES, value="vector_field", label="Grasp Engine")
                            dd_vf_field = gr.Dropdown(choices=VF_FIELD_TYPE_CHOICES, value="table_pinch", label="Vector Field")
                            dd_vf_solver = gr.Dropdown(choices=VF_SOLVER_CHOICES, value="multi_seed_rank", label="Closing Algo")
                            dd_vf_preset = gr.Dropdown(choices=VF_PRESET_CHOICES, value="auto", label="VF Fingers")

                        with gr.Row():
                            sl_vf_lambda = gr.Slider(0.010, 0.050, value=0.025, step=0.002, label="Field Range (m)")
                            sl_vf_oppose = gr.Slider(0.50, 10.00, value=5.00, step=0.25, label="Oppose Wt")
                            sl_vf_loop = gr.Slider(0.00, 6.00, value=2.80, step=0.20, label="Loop Wrap Wt")
                            sl_obj_opacity = gr.Slider(0.15, 1.00, value=1.00, step=0.05, label="Obj Opacity")

                        with gr.Row():
                            cb_vf_obj = gr.Checkbox(value=True, label="Obj Field")
                            cb_vf_shell = gr.Checkbox(value=False, label="3D Shell")
                            cb_vf_hand = gr.Checkbox(value=True, label="Hand Field")
                            cb_vf_halo = gr.Checkbox(value=True, label="Force/Halo")
                            cb_vf_skel = gr.Checkbox(value=False, label="Skeleton")
                            cb_vf_col = gr.Checkbox(value=False, label="ColSph")

                        with gr.Row():
                            dd_topo = gr.Dropdown(choices=TOPOLOGY_CHOICES, value="auto", label="Topology Filter")
                            cb_verify = gr.Checkbox(value=True, label="Verify Top-K in Micro-Sim")
                            sl_topk = gr.Slider(1, 8, value=5, step=1, label="Top-K Verify")

                        with gr.Row():
                            cb_grip_ovr = gr.Checkbox(value=False, label="Manual Grip Force Override")
                            sl_grip_scale = gr.Slider(0.10, 1.00, value=0.72, step=0.02, label="Grip Force Scale")

                        btn_analyze = gr.Button("🧠 Analyze & Rank All Grasps (Vector-Field + Micro-Sim)", variant="primary")
                        df_cands = gr.Dataframe(
                            headers=CAND_TABLE_HEADERS,
                            value=[],
                            type="array",
                            datatype="str",
                            interactive=False,
                            wrap=False,
                            label="Ranked Grasp Candidates",
                        )
                        with gr.Row():
                            dd_cand = gr.Dropdown(choices=[], value=None, label="Select Candidate to Preview / Execute", scale=3)
                            btn_preview_grasp = gr.Button("👁 Preview in 3D", scale=1)
                            btn_virt_lift = gr.Button("🧪 Virtual Lift Test", scale=1)
                            btn_exec_pick = gr.Button("▶ Execute Pick & Lift", variant="primary", scale=2)

                    # ---- TAB 2: PLACE ----
                    with gr.TabItem("📦 Gentle Placement"):
                        dd_place_preset = gr.Dropdown(
                            choices=list(PLACE_PRESETS.keys()),
                            value="Left Bin (-0.125, 0.00, -0.050)",
                            label="Target Destination Preset",
                        )
                        with gr.Row():
                            sl_px = gr.Slider(-0.20, 0.30, value=-0.125, step=0.005, label="Target X (m)")
                            sl_py = gr.Slider(-0.22, 0.22, value=0.00, step=0.005, label="Target Y (m)")
                            sl_pz = gr.Slider(-0.07, 0.15, value=-0.050, step=0.005, label="Surface Z (m)")
                            sl_pclr = gr.Slider(0.05, 0.18, value=0.11, step=0.01, label="Approach Clearance (m)")
                        with gr.Row():
                            btn_pick_and_place = gr.Button("▶ Pick Selected & Gentle Place", variant="primary")
                            btn_place_held = gr.Button("🤲 Place Currently Held Object")

                    # ---- TAB 3: ANTI-TIP PUSH ----
                    with gr.TabItem("👉 Anti-Tip Straight Push"):
                        with gr.Row():
                            btn_push_py = gr.Button("Push +Y (90°)")
                            btn_push_ny = gr.Button("Push -Y (-90°)")
                            btn_push_px = gr.Button("Push +X (0°)")
                            btn_push_nx = gr.Button("Push -X (180°)")
                        with gr.Row():
                            sl_push_ang = gr.Slider(-180, 180, value=90.0, step=5, label="Push Direction (deg)")
                            sl_push_dist = gr.Slider(0.04, 0.16, value=0.10, step=0.01, label="Push Distance (m)")
                            rad_push_posture = gr.Radio(["auto", "cupped_cradle", "flat_ridge"], value="auto", label="Hand Push Posture")
                        with gr.Row():
                            btn_preview_push = gr.Button("👁 Preview Push Contact")
                            btn_exec_push = gr.Button("▶ Execute Anti-Tip Push", variant="primary")

            # ---------------- RIGHT VIEWPORT & VIDEO COLUMN ----------------
            with gr.Column(scale=6):
                md_status = gr.Markdown(init_state["status"], elem_classes=["status-banner"])

                vid_rollout = gr.Video(
                    label="Execution Replay (Side-by-Side 3D Overview | Wrist Cam)",
                    autoplay=True,
                    loop=True,
                    height=330,
                    interactive=False,
                )

                with gr.Tabs():
                    with gr.TabItem("🌐 Free-Orbit 3D Overview"):
                        img_overview = gr.Image(value=init_state["overview"], label="MuJoCo 3D Scene", height=360, interactive=False)
                        with gr.Row():
                            btn_c_iso = gr.Button("Isometric", size="sm")
                            btn_c_focus = gr.Button("Focus Object", size="sm")
                            btn_c_top = gr.Button("Top-Down", size="sm")
                            btn_c_front = gr.Button("Front", size="sm")
                            btn_c_side = gr.Button("Side", size="sm")
                        with gr.Row():
                            sl_cam_az = gr.Slider(0, 360, value=135, step=5, label="Azimuth")
                            sl_cam_el = gr.Slider(-88, 10, value=-24, step=2, label="Elevation")
                            sl_cam_dist = gr.Slider(0.35, 2.0, value=1.05, step=0.05, label="Zoom Dist")

                    with gr.TabItem("📷 Head & Wrist Cameras"):
                        with gr.Row():
                            img_head = gr.Image(value=init_state["head"], label="Head Camera", height=340, interactive=False)
                            img_wrist = gr.Image(value=init_state["wrist"], label="Wrist Camera", height=340, interactive=False)

        # ---------------- EVENT WIRING ----------------

        def _spawn_cb(shape, seed, clutter, ovr, m, mu, ox, oy, preset, r, p, y):
            res = studio.spawn_scene(shape, int(seed), int(clutter), bool(ovr), float(m), float(mu), float(ox), float(oy), preset, float(r), float(p), float(y))
            return (
                res["roll_deg"], res["pitch_deg"], res["yaw_deg"],
                res["mass_kg"], res["friction_mu"],
                res["overview"], res["head"], res["wrist"],
                res["summary"], res["status"],
                [], gr.update(choices=[], value=None),
            )

        spawn_inputs = [dd_shape, num_seed, sl_clutter, cb_override_phys, sl_mass, sl_mu, sl_x, sl_y, dd_pose, sl_roll, sl_pitch, sl_yaw]
        spawn_outputs = [sl_roll, sl_pitch, sl_yaw, sl_mass, sl_mu, img_overview, img_head, img_wrist, md_obj_info, md_status, df_cands, dd_cand]
        btn_spawn.click(_spawn_cb, inputs=spawn_inputs, outputs=spawn_outputs)

        def _rand_seed_cb(shape, clutter, ovr, m, mu, ox, oy):
            new_seed = int(time.time() * 1000) % 100000
            res = studio.spawn_scene(shape, new_seed, int(clutter), bool(ovr), float(m), float(mu), float(ox), float(oy), "Random 3D", 0, 0, 0)
            return (new_seed,) + (
                res["roll_deg"], res["pitch_deg"], res["yaw_deg"],
                res["mass_kg"], res["friction_mu"],
                res["overview"], res["head"], res["wrist"],
                res["summary"], res["status"],
                [], gr.update(choices=[], value=None),
            )

        btn_rand_seed.click(
            _rand_seed_cb,
            inputs=[dd_shape, sl_clutter, cb_override_phys, sl_mass, sl_mu, sl_x, sl_y],
            outputs=[num_seed] + spawn_outputs,
        )

        def _apply_live_cb(ox, oy, preset, r, p, y, ovr, m, mu):
            res = studio.update_object_live(float(ox), float(oy), preset, float(r), float(p), float(y), bool(ovr), float(m), float(mu))
            return (
                res["roll_deg"], res["pitch_deg"], res["yaw_deg"],
                res["mass_kg"], res["friction_mu"],
                res["overview"], res["head"], res["wrist"],
                res["summary"], res["status"],
                [], gr.update(choices=[], value=None),
            )

        btn_apply_live.click(
            _apply_live_cb,
            inputs=[sl_x, sl_y, dd_pose, sl_roll, sl_pitch, sl_yaw, cb_override_phys, sl_mass, sl_mu],
            outputs=spawn_outputs,
        )

        btn_reset_arm.click(
            lambda: studio.reset_robot_home(),
            outputs=[img_overview, img_head, img_wrist, md_status],
        )

        def _analyze_cb(eng, ft, slv, prs, lam, opp_w, loop_w, topo, ver, topk, g_ovr, g_val):
            res = studio.analyze_grasps(
                topo,
                bool(ver),
                int(topk),
                bool(g_ovr),
                float(g_val),
                grasp_engine=str(eng),
                vf_field_type=str(ft),
                vf_solver=str(slv),
                vf_preset=str(prs),
                vf_decay_lambda=float(lam),
                vf_oppose_weight=float(opp_w),
                vf_spiral_loop_weight=float(loop_w),
            )
            first_choice = res["choices"][0] if res["choices"] else None
            return (
                res["rows"],
                gr.update(choices=res["choices"], value=first_choice),
                res["overview"], res["head"], res["wrist"], res["status"],
            )

        btn_analyze.click(
            _analyze_cb,
            inputs=[dd_engine, dd_vf_field, dd_vf_solver, dd_vf_preset, sl_vf_lambda, sl_vf_oppose, sl_vf_loop, dd_topo, cb_verify, sl_topk, cb_grip_ovr, sl_grip_scale],
            outputs=[df_cands, dd_cand, img_overview, img_head, img_wrist, md_status],
        )

        def _vf_vis_cb(o_arr, sh_arr, h_arr, cl_arr, sk_arr, col_arr, opacity):
            studio.set_vf_overlay_flags(
                show_obj_arrows=bool(o_arr),
                show_shell_arrows=bool(sh_arr),
                show_hand_arrows=bool(h_arr),
                show_closure=bool(cl_arr),
                show_skeleton=bool(sk_arr),
                show_collision=bool(col_arr),
            )
            studio.set_object_opacity(float(opacity))
            return studio.render_live_viewport(640, 480)

        for vf_ctrl in (cb_vf_obj, cb_vf_shell, cb_vf_hand, cb_vf_halo, cb_vf_skel, cb_vf_col, sl_obj_opacity):
            vf_ctrl.change(
                _vf_vis_cb,
                inputs=[cb_vf_obj, cb_vf_shell, cb_vf_hand, cb_vf_halo, cb_vf_skel, cb_vf_col, sl_obj_opacity],
                outputs=[img_overview],
            )

        btn_virt_lift.click(
            lambda: studio.run_virtual_lift_test()["status"],
            outputs=[md_status],
        )

        btn_preview_grasp.click(
            lambda c: studio.preview_grasp_candidate(c),
            inputs=[dd_cand],
            outputs=[img_overview, img_head, img_wrist, md_status],
        )

        def _exec_pick_cb(c):
            res = studio.execute_pick(c, also_place=False)
            return res["video"], res["overview"], res["head"], res["wrist"], res["status"]

        exec_outputs = [vid_rollout, img_overview, img_head, img_wrist, md_status]
        btn_exec_pick.click(_exec_pick_cb, inputs=[dd_cand], outputs=exec_outputs)

        def _preset_place_cb(label):
            x, y, z = PLACE_PRESETS[label]
            return float(x), float(y), float(z)

        dd_place_preset.change(_preset_place_cb, inputs=[dd_place_preset], outputs=[sl_px, sl_py, sl_pz])

        def _pick_place_cb(c, px, py, pz, pclr):
            res = studio.execute_pick(c, also_place=True, place_x=float(px), place_y=float(py), place_z=float(pz), place_clearance=float(pclr))
            return res["video"], res["overview"], res["head"], res["wrist"], res["status"]

        btn_pick_and_place.click(_pick_place_cb, inputs=[dd_cand, sl_px, sl_py, sl_pz, sl_pclr], outputs=exec_outputs)

        def _place_held_cb(px, py, pz, pclr):
            res = studio.execute_place_held(float(px), float(py), float(pz), float(pclr))
            return res["video"], res["overview"], res["head"], res["wrist"], res["status"]

        btn_place_held.click(_place_held_cb, inputs=[sl_px, sl_py, sl_pz, sl_pclr], outputs=exec_outputs)

        btn_push_py.click(lambda: 90.0, outputs=[sl_push_ang])
        btn_push_ny.click(lambda: -90.0, outputs=[sl_push_ang])
        btn_push_px.click(lambda: 0.0, outputs=[sl_push_ang])
        btn_push_nx.click(lambda: 180.0, outputs=[sl_push_ang])

        btn_preview_push.click(
            lambda ang, dist, pm: studio.preview_push(float(ang), float(dist), pm),
            inputs=[sl_push_ang, sl_push_dist, rad_push_posture],
            outputs=[img_overview, img_head, img_wrist, md_status],
        )

        def _exec_push_cb(ang, dist, pm):
            res = studio.execute_push(float(ang), float(dist), pm)
            return res["video"], res["overview"], res["head"], res["wrist"], res["status"]

        btn_exec_push.click(_exec_push_cb, inputs=[sl_push_ang, sl_push_dist, rad_push_posture], outputs=exec_outputs)

        cam_out = [sl_cam_az, sl_cam_el, sl_cam_dist, img_overview]
        btn_c_iso.click(lambda: studio.update_camera("isometric"), outputs=cam_out)
        btn_c_focus.click(lambda: studio.update_camera("focus"), outputs=cam_out)
        btn_c_top.click(lambda: studio.update_camera("top"), outputs=cam_out)
        btn_c_front.click(lambda: studio.update_camera("front"), outputs=cam_out)
        btn_c_side.click(lambda: studio.update_camera("side"), outputs=cam_out)
        for s_cam in (sl_cam_az, sl_cam_el, sl_cam_dist):
            s_cam.change(
                lambda az, el, dist: studio.update_camera(None, float(az), float(el), float(dist)),
                inputs=[sl_cam_az, sl_cam_el, sl_cam_dist],
                outputs=cam_out,
            )

    return demo, custom_css


def run_self_test() -> None:
    print("[GUI Self-Test] Initializing PhysicsGraspStudio...")
    studio = PhysicsGraspStudio(show_viewer=False)
    try:
        init_state = studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
        assert init_state["overview"].shape == (480, 640, 3)

        # Verify HD live viewport, PiP views, camera orbit/zoom, vis toggles, and PySide6 window construction
        hd_img = studio.render_live_viewport(1080, 720)
        assert hd_img.shape == (720, 1080, 3) and int(hd_img.std()) > 5
        wr_pip, hd_pip = studio.render_pip_views()
        assert wr_pip.shape == (240, 320, 3) and hd_pip.shape == (216, 384, 3)

        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import PhysicsGraspDesktopWindow

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        win = PhysicsGraspDesktopWindow(studio, init_state, start_timers=False)
        win.resize(1520, 900)
        win.viewport.refresh_frame(studio.render_live_viewport(960, 640))
        win.close()

        demo, custom_css = build_gradio_app(studio, init_state)
        assert demo is not None and isinstance(custom_css, str)

        an = studio.analyze_grasps(topology_filter="auto", verify_in_sim=True, top_k_verify=3)
        assert len(an["plans"]) >= 1
        pick_res = studio.execute_pick("0", also_place=False, log_hard_case=False)
        assert os.path.exists(pick_res["video"]) and os.path.getsize(pick_res["video"]) > 1000
        assert pick_res["peak_cm"] >= 7.0 and pick_res["sc"] == 0, f"Unexpected pick result: {pick_res}"

        studio.spawn_scene(shape_choice="box_medium", seed=99, num_clutter=0)
        push_res = studio.execute_push(angle_deg=90.0, distance_m=0.09, posture_mode="auto", log_hard_case=False)
        assert os.path.exists(push_res["video"]) and os.path.getsize(push_res["video"]) > 1000
        assert push_res["disp_cm"] >= 3.5 and push_res["sc"] == 0, f"Unexpected push result: {push_res}"
        print(
            f"[GUI Self-Test] PASSED | Pick Peak={pick_res['peak_cm']:+.1f}cm SC={pick_res['sc']} | "
            f"Push Disp={push_res['disp_cm']:.1f}cm SC={push_res['sc']}"
        )
    finally:
        studio.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Physics Grasp & Manipulation Studio GUI")
    parser.add_argument("--web", action="store_true", help="Launch legacy Gradio browser UI instead of integrated PySide6 Desktop Studio")
    parser.add_argument("--port", type=int, default=7861, help="Gradio web UI port (with --web)")
    parser.add_argument("--viewer", action="store_true", help="Also open separate MuJoCo GLFW viewer window (with --web)")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link (with --web)")
    parser.add_argument("--self-test", action="store_true", help="Run headless backend & Desktop/Gradio wiring smoke check")
    parser.add_argument("--log-level", type=str, default=None, help="Console log level (DEBUG, INFO, WARNING)")
    args = parser.parse_args()

    init_logging(
        app_name="self_test" if args.self_test else ("web_studio" if args.web else "desktop_studio"),
        console_level=args.log_level,
    )

    if args.self_test:
        run_self_test()
        return

    if args.web:
        studio = PhysicsGraspStudio(show_viewer=bool(args.viewer))
        try:
            init_state = studio.spawn_scene(shape_choice="dumbbell", seed=42, num_clutter=1)
            demo, custom_css = build_gradio_app(studio, init_state)
            print("\n============================================================")
            print("  DexForgeVLA Physics Grasp & Manipulation Studio (Web Mode)")
            print(f"  Web Studio GUI : http://127.0.0.1:{args.port}")
            print(f"  Native 3D View : {'ENABLED' if args.viewer else 'Disabled (pass --viewer to enable)'}")
            print("============================================================\n")
            demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share, css=custom_css)
        finally:
            studio.close()
        return

    from physics_grasp_desktop import launch_desktop_gui

    launch_desktop_gui(log_level=args.log_level)


if __name__ == "__main__":
    main()
