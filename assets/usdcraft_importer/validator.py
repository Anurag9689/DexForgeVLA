"""
MuJoCo 200-Step Stability Validator, Offscreen Thumbnailer & End-to-End Converter.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

import mujoco
import numpy as np
from PIL import Image

from assets.usdcraft_importer.graspability_gate import GraspabilityReport, evaluate_graspability
from assets.usdcraft_importer.mjcf_builder import CatalogEntry, build_mjcf_asset
from assets.usdcraft_importer.usd_parser import parse_asset


@dataclass
class ValidationResult:
    passed: bool
    reason: str
    max_speed_mps: float
    final_z_m: float
    obb_ratio: float
    thumb_path: Optional[str]


def _render_thumbnail(model: mujoco.MjModel, data: mujoco.MjData, entry: CatalogEntry) -> Optional[str]:
    try:
        r = mujoco.Renderer(model, height=256, width=256)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        span = max(entry.obb_half) * 2.0
        cam.lookat = np.array([0.0, 0.0, float(entry.obb_half[2])], dtype=np.float64)
        cam.distance = float(max(0.18, span * 1.9))
        cam.azimuth = 135.0
        cam.elevation = -28.0
        r.update_scene(data, camera=cam)
        img = r.render().copy()
        r.close()
        tp = os.path.join(entry.asset_dir, "thumb.png")
        Image.fromarray(img).save(tp)
        return tp
    except Exception:
        return None


def validate_mjcf_asset(
    entry: CatalogEntry,
    settle_steps: int = 200,
    render_thumb: bool = True,
) -> ValidationResult:
    """
    Compiles `entry.model_xml` in MuJoCo, drops the asset +2cm onto a plane, steps 200 ticks,
    verifies finite state, non-exploding bounds & settled speed, and optionally saves `thumb.png`.
    """
    try:
        model = mujoco.MjModel.from_xml_path(entry.model_xml)
    except Exception as exc:
        return ValidationResult(False, f"MJCF_COMPILE_ERROR: {exc}", float("inf"), 0.0, 0.0, None)

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Shift initial height +2cm above tabletop
    if model.nflex > 0:
        free_dofs = [int(model.jnt_dofadr[j]) for j in range(model.njnt) if model.jnt_qposadr[j] >= 0]
        # Shift body qpos if freejoint exists, else flex vertex bodies start settled near table
        for b in range(1, model.nbody):
            jadr = int(model.body_jntadr[b])
            if jadr >= 0 and int(model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
                # flex vertex Z dof comes every 3rd slide if full, skip direct perturbation and drop via body pos
                pass
        init_pts = data.flexvert_xpos.copy() if model.nflexvert > 0 else np.zeros((1, 3))
        init_span = max(1e-4, float(np.linalg.norm(init_pts.max(0) - init_pts.min(0))))
    else:
        for b in range(1, model.nbody):
            jadr = int(model.body_jntadr[b])
            if jadr >= 0 and int(model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE):
                qadr = int(model.jnt_qposadr[jadr])
                data.qpos[qadr + 2] += 0.02
        init_span = max(1e-4, 2.0 * float(np.linalg.norm(entry.obb_half)))

    mujoco.mj_forward(model, data)

    peak_step_v = 0.0
    for _ in range(int(settle_steps)):
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            return ValidationResult(False, "SIM_NAN_INSTABILITY", float("inf"), 0.0, 0.0, None)
        if model.nv > 0:
            peak_step_v = max(peak_step_v, float(np.max(np.abs(data.qvel))))
    if peak_step_v > 6.0:
        return ValidationResult(False, f"SIM_VELOCITY_SPIKE (peak_v={peak_step_v:.2f})", peak_step_v, 0.0, 0.0, None)

    max_v = float(np.max(np.abs(data.qvel))) if model.nv > 0 else 0.0
    if model.nflex > 0 and model.nflexvert > 0:
        fin_pts = data.flexvert_xpos.copy()
        fin_z = float(np.mean(fin_pts[:, 2]))
        fin_span = float(np.linalg.norm(fin_pts.max(0) - fin_pts.min(0)))
        obb_ratio = fin_span / max(init_span, 1e-4)
        speed_limit = 0.45
    else:
        bid = int(model.body(entry.model_xml and "target_item").id) if "target_item" in [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, model.nbody)
        ] else 1
        fin_z = float(data.xpos[bid, 2])
        obb_ratio = 1.0
        speed_limit = 0.25

    if fin_z < -0.05 or fin_z > 0.65:
        return ValidationResult(False, f"SIM_OUT_OF_BOUNDS (z={fin_z:.3f})", max_v, fin_z, obb_ratio, None)
    if obb_ratio < 0.30 or obb_ratio > 2.60:
        return ValidationResult(False, f"SIM_DEFORM_EXPLOSION (ratio={obb_ratio:.2f})", max_v, fin_z, obb_ratio, None)
    if max_v > speed_limit:
        # Give deformables or articulated hinges extra settle ticks before declaring failure
        for _ in range(150):
            mujoco.mj_step(model, data)
            if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                return ValidationResult(False, "SIM_NAN_EXTENDED", float("inf"), fin_z, obb_ratio, None)
        max_v = float(np.max(np.abs(data.qvel))) if model.nv > 0 else 0.0
        if max_v > speed_limit * 1.5:
            return ValidationResult(False, f"SIM_UNSETTLED (v={max_v:.3f}>{speed_limit:.2f})", max_v, fin_z, obb_ratio, None)

    thumb_p = _render_thumbnail(model, data, entry) if render_thumb else None
    entry.thumb_path = thumb_p
    return ValidationResult(True, "VALIDATED_OK", max_v, fin_z, obb_ratio, thumb_p)


def convert_usd_or_urdf_to_mjcf(
    asset_dir_or_file: str,
    out_root: str = "assets/usdcraft_mujoco",
    meta_override: Optional[Dict[str, object]] = None,
    source_repo: str = "local",
    render_thumb: bool = True,
) -> tuple[Optional[CatalogEntry], GraspabilityReport, Optional[ValidationResult]]:
    """
    Full single-asset pipeline:
      parse USD/URDF/OBJ -> Shadow Hand graspability gate -> compile MJCF/<flexcomp> + CoACD -> validate in MuJoCo.
    """
    ir = parse_asset(asset_dir_or_file, meta_override=meta_override, source_repo=source_repo)
    ir, g_rep = evaluate_graspability(ir, apply_scale_in_place=True)
    if not g_rep.passed:
        return None, g_rep, None

    entry = build_mjcf_asset(ir, g_rep, out_root=out_root)
    val = validate_mjcf_asset(entry, render_thumb=render_thumb)
    if not val.passed:
        return None, g_rep, val
    return entry, g_rep, val
