"""
Shadow Hand Graspability & Physical Size/Mass Gate for USDCraft Assets.

Measures whole-object and per-part / handle PCA oriented bounding boxes against the
measured Shadow Dexterous Hand grasp envelope (`TH-FF = 100.5 mm`, `TH-MF = 116.3 mm`,
`FF-LF = 66.5 mm`, safe single-grasp width <= 88 mm), auto-scaling mildly oversized
tabletop items cleanly while rejecting furniture-scale or degenerate objects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from assets.usdcraft_importer.usd_parser import ParsedAssetIR
from teleop import SHADOW_HAND_MAX_GRASP_WIDTH_M, SHADOW_HAND_MAX_PART_WIDTH_M


@dataclass
class GraspabilityReport:
    passed: bool
    reason: str
    scale_factor: float
    raw_obb_m: Tuple[float, float, float]      # sorted (d_min, d_mid, d_max)
    scaled_obb_m: Tuple[float, float, float]
    effective_grasp_width_m: float
    best_grasp_part: str
    part_graspable: bool
    mass_kg: float


def _pca_obb_extents(pts: np.ndarray) -> Tuple[float, float, float]:
    if pts.shape[0] < 3:
        return (0.0, 0.0, 0.0)
    c = pts - np.mean(pts, axis=0, keepdims=True)
    cov = (c.T @ c) / max(len(c), 1)
    _, evecs = np.linalg.eigh(cov)
    proj = c @ evecs
    spans = np.sort(proj.max(axis=0) - proj.min(axis=0))
    return (float(spans[0]), float(spans[1]), float(spans[2]))


def _extract_candidate_parts_world(ir: ParsedAssetIR) -> List[Tuple[str, np.ndarray]]:
    """Collects world-frame point clouds for whole links plus slender axial slices/handles."""
    parts: List[Tuple[str, np.ndarray]] = []
    for lk in ir.links:
        q = lk.world_quat  # w, x, y, z
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        t = np.asarray(lk.world_pos, dtype=np.float64)
        link_pts: List[np.ndarray] = []
        for mp in lk.meshes:
            if len(mp.vertices) == 0:
                continue
            vw = mp.vertices @ R.T + t[None, :]
            link_pts.append(vw)
            parts.append((f"{lk.name}/{mp.name}", vw))
        if link_pts:
            combined = np.vstack(link_pts)
            parts.append((lk.name, combined))
            # Check thinner waist/handle halves along major axis (catches spray bottles, tools, bottles)
            c = combined - np.mean(combined, axis=0, keepdims=True)
            cov = (c.T @ c) / max(len(c), 1)
            _, evecs = np.linalg.eigh(cov)
            u_long = evecs[:, 2]
            proj_long = (combined - np.mean(combined, axis=0)) @ u_long
            lo, hi = float(proj_long.min()), float(proj_long.max())
            if (hi - lo) >= 0.05:
                for tag, mask in (
                    (f"{lk.name}_top_half", proj_long >= 0.5 * (lo + hi)),
                    (f"{lk.name}_mid_band", np.abs(proj_long - 0.5 * (lo + hi)) <= 0.22 * (hi - lo)),
                ):
                    if int(np.sum(mask)) >= 12:
                        parts.append((tag, combined[mask]))
    return parts


def _apply_uniform_scale_to_ir(ir: ParsedAssetIR, scale: float, new_total_mass: float) -> ParsedAssetIR:
    """Scales link vertices, positions, joint offsets, and masses uniformly in-place."""
    if abs(scale - 1.0) > 1e-6:
        for lk in ir.links:
            lk.world_pos = tuple(float(v * scale) for v in lk.world_pos)
            for mp in lk.meshes:
                mp.vertices = mp.vertices * scale
        for j in ir.joints:
            j.pos0 = tuple(float(v * scale) for v in j.pos0)
            j.pos1 = tuple(float(v * scale) for v in j.pos1)
            if j.joint_type == "slide":
                j.lower_limit *= scale
                j.upper_limit *= scale

    old_sum = max(sum(float(lk.mass) for lk in ir.links), 1e-6)
    for lk in ir.links:
        lk.mass = max(0.008, float(new_total_mass) * (float(lk.mass) / old_sum))
    ir.total_mass = float(sum(lk.mass for lk in ir.links))
    return ir


def evaluate_graspability(
    ir: ParsedAssetIR,
    apply_scale_in_place: bool = True,
    max_grasp_width_m: float = SHADOW_HAND_MAX_GRASP_WIDTH_M,
    max_part_width_m: float = SHADOW_HAND_MAX_PART_WIDTH_M,
) -> Tuple[ParsedAssetIR, GraspabilityReport]:
    """
    Checks whether `ir` (or a graspable handle/link of `ir`) fits inside the Shadow Hand's
    grasp envelope, downscaling mildly oversized tabletop items cleanly with `s^3` mass scaling.
    """
    parts = _extract_candidate_parts_world(ir)
    if not parts:
        rep = GraspabilityReport(
            passed=False,
            reason="REJECT_EMPTY_MESH",
            scale_factor=1.0,
            raw_obb_m=(0.0, 0.0, 0.0),
            scaled_obb_m=(0.0, 0.0, 0.0),
            effective_grasp_width_m=0.0,
            best_grasp_part="",
            part_graspable=False,
            mass_kg=float(ir.total_mass),
        )
        return ir, rep

    all_world = np.vstack([pts for nm, pts in parts if "/" not in nm and not nm.endswith(("_top_half", "_mid_band"))])
    d_min, d_mid, d_max = _pca_obb_extents(all_world)
    raw_obb = (d_min, d_mid, d_max)
    if d_max < 0.008 or d_mid < 0.004:
        rep = GraspabilityReport(
            passed=False,
            reason=f"REJECT_TOO_SMALL ({d_max*1000:.1f}mm)",
            scale_factor=1.0,
            raw_obb_m=raw_obb,
            scaled_obb_m=raw_obb,
            effective_grasp_width_m=d_min,
            best_grasp_part="root",
            part_graspable=False,
            mass_kg=float(ir.total_mass),
        )
        return ir, rep

    # Evaluate each candidate part/handle OBB
    best_part_name = "whole"
    best_part_width = d_min
    best_part_mid = d_mid
    for pname, pts in parts:
        p0, p1, p2 = _pca_obb_extents(pts)
        if p2 < 0.014 or p1 < 0.005:
            continue
        # Rank smallest graspable cross-section with sufficient mid support
        if (p0 < best_part_width and p1 <= 0.115) or (p0 <= max_part_width_m and p1 < best_part_mid):
            best_part_name = pname
            best_part_width = p0
            best_part_mid = p1

    ptype = ir.physics_type
    scale = 1.0
    part_ok = False

    if ptype == "flex_cloth":
        # Thin sheet cloth: folds easily in hand if largest edge <= 0.30m (downscale tabletop cloths up to 0.85m)
        if d_max > 0.90:
            return ir, GraspabilityReport(False, f"REJECT_OVERSIZED_CLOTH ({d_max*100:.0f}cm)", 1.0, raw_obb, raw_obb, d_min, "whole", False, ir.total_mass)
        if d_max > 0.26:
            scale = float(np.clip(0.22 / d_max, 0.25, 1.0))
        effective_w = min(d_min * scale, d_mid * scale)
        reason = "PASS_CLOTH_SCALED" if scale < 0.999 else "PASS_CLOTH"
    elif ptype == "flex_rod":
        if d_max > 0.85 or best_part_width > 0.095:
            return ir, GraspabilityReport(False, f"REJECT_OVERSIZED_ROD ({d_max*100:.0f}cm)", 1.0, raw_obb, raw_obb, best_part_width, best_part_name, False, ir.total_mass)
        if d_max > 0.30:
            scale = float(np.clip(0.25 / d_max, 0.35, 1.0))
        effective_w = best_part_width * scale
        reason = "PASS_ROD_SCALED" if scale < 0.999 else "PASS_ROD"
    else:
        # Rigid / Articulated / Soft solid
        if d_max > 0.600 or (best_part_width > 0.175 and d_min > 0.175):
            return ir, GraspabilityReport(
                False,
                f"REJECT_FURNITURE_SCALE ({d_min*100:.1f}x{d_mid*100:.1f}x{d_max*100:.1f}cm)",
                1.0,
                raw_obb,
                raw_obb,
                best_part_width,
                best_part_name,
                False,
                ir.total_mass,
            )

        whole_pass = (d_min <= max_grasp_width_m and d_mid <= 0.110 and d_max <= 0.320)
        part_pass = (d_max <= 0.340 and d_mid <= 0.280 and d_min <= 0.240 and best_part_width <= max_part_width_m and best_part_mid <= 0.092)
        if whole_pass:
            scale = 1.0
            effective_w = d_min
            reason = "PASS_WHOLE_BODY"
        elif part_pass:
            scale = 1.0
            part_ok = True
            effective_w = best_part_width
            reason = f"PASS_PART ({best_part_name})"
        else:
            # Check whether uniform downscaling <= 1.8x (scale >= 0.55) brings whole body or part cleanly into hand aperture
            target_w = 0.078
            cand_w = min(d_min, best_part_width) if d_mid <= 0.26 else d_min
            s_w = target_w / max(cand_w, 1e-4)
            s_max = 0.31 / max(d_max, 1e-4)
            s_req = min(s_w, s_max, 1.0)
            if s_req < 0.50:
                return ir, GraspabilityReport(
                    False,
                    f"REJECT_TOO_WIDE_FOR_SHADOW_HAND (req_scale={s_req:.2f}<0.50, obb={d_min*100:.1f}x{d_mid*100:.1f}x{d_max*100:.1f}cm)",
                    s_req,
                    raw_obb,
                    tuple(x * s_req for x in raw_obb),
                    cand_w,
                    best_part_name,
                    False,
                    ir.total_mass,
                )
            sc_d_min, sc_d_mid, sc_d_max = d_min * s_req, d_mid * s_req, d_max * s_req
            sc_part_w, sc_part_mid = best_part_width * s_req, best_part_mid * s_req
            if not (
                (sc_d_min <= max_grasp_width_m and sc_d_mid <= 0.115 and sc_d_max <= 0.320)
                or (sc_d_max <= 0.340 and sc_part_w <= max_part_width_m and sc_part_mid <= 0.095)
            ):
                return ir, GraspabilityReport(
                    False,
                    f"REJECT_POST_SCALE_OBB ({sc_d_min*100:.1f}x{sc_d_mid*100:.1f}x{sc_d_max*100:.1f}cm)",
                    s_req,
                    raw_obb,
                    (sc_d_min, sc_d_mid, sc_d_max),
                    sc_part_w,
                    best_part_name,
                    False,
                    ir.total_mass,
                )
            scale = float(s_req)
            part_ok = sc_d_min > max_grasp_width_m
            effective_w = min(sc_d_min, sc_part_w) if part_ok else sc_d_min
            reason = f"PASS_AUTOSCALE ({scale:.2f}x)"

    # Physical mass scaling s^3, clamped into realistic Franka+Shadow payload range [0.015, 0.45] kg
    raw_mass = float(ir.total_mass) if ir.total_mass > 1e-4 else 0.12
    scaled_mass = float(np.clip(raw_mass * (scale ** 3), 0.015, 0.45))
    scaled_obb = (float(d_min * scale), float(d_mid * scale), float(d_max * scale))

    if apply_scale_in_place:
        ir = _apply_uniform_scale_to_ir(ir, scale=scale, new_total_mass=scaled_mass)

    rep = GraspabilityReport(
        passed=True,
        reason=reason,
        scale_factor=scale,
        raw_obb_m=raw_obb,
        scaled_obb_m=scaled_obb,
        effective_grasp_width_m=float(effective_w),
        best_grasp_part=best_part_name,
        part_graspable=part_ok,
        mass_kg=scaled_mass,
    )
    return ir, rep
