"""
Cross-Object Grasp-Region Affordance Learner & Improvisational N-Keyframe Imitation.

Extracts pose-invariant sub-part geometric affordance insights from user-authored
N-keyframe grasp demonstrations (`HumanGraspSnapshot` v2.0 with middle `★ Ideal Grasp`),
transfers those insights to completely new unseen objects (predicting WHICH sub-part /
region should be grasped and HOW), and generates bounded improvisational keyframe
variations grounded in live MuJoCo SDF & clutter collision avoidance.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple
import mujoco
import numpy as np
import torch

from tactile.gpu_object_sdf import GPUSceneSDF
from tactile.gpu_robot_kinematics import DIGIT_NAMES, GPURobotKinematics
from tactile.human_grasp_snapshots import (
    DEFAULT_SNAPSHOT_DIR,
    HumanGraspKeyframe,
    HumanGraspSnapshot,
    SnapshotLibrary,
    get_object_canonical_frame,
    get_object_obb_frame,
    make_preshape_from_grasp,
    quat_wxyz_to_rotmat,
    rel_rpy_deg_to_palm_rot_obj,
    resolve_snapshot_keyframes,
    snap_hand_to_object_surface,
)
from tactile.object_surface_model import ObjectPhysicsModel, SubPartInfo, _normalize
from teleop import SHADOW_ACT_LOWER, SHADOW_ACT_UPPER


_CURVED_GEOM_TYPES = (
    int(mujoco.mjtGeom.mjGEOM_CYLINDER),
    int(mujoco.mjtGeom.mjGEOM_SPHERE),
    int(mujoco.mjtGeom.mjGEOM_CAPSULE),
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
)

_ROBOT_BASE_XY = np.array([-0.305, -0.20], dtype=np.float64)


def _build_palm_rotation(approach_dir: np.ndarray, knuckle_axis_hint: np.ndarray) -> np.ndarray:
    """Builds SO(3) palm frame (`-Y_palm` approach, `+X_palm` along knuckle axis, `+Z_palm` fingertips)."""
    a_hat = _normalize(np.asarray(approach_dir, dtype=np.float64))
    y_palm = -a_hat
    b = np.asarray(knuckle_axis_hint, dtype=np.float64)
    b_proj = b - float(np.dot(b, y_palm)) * y_palm
    if float(np.linalg.norm(b_proj)) < 1e-4:
        fallback = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(y_palm[2]) < 0.85
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        b_proj = fallback - float(np.dot(fallback, y_palm)) * y_palm
    x_palm = _normalize(b_proj)
    z_palm = _normalize(np.cross(x_palm, y_palm))
    x_palm = _normalize(np.cross(y_palm, z_palm))
    return np.column_stack([x_palm, y_palm, z_palm])


def extract_part_descriptor(
    sp: SubPartInfo,
    obj_model: ObjectPhysicsModel,
    table_z: float,
    physics_type: str = "rigid",
) -> Dict[str, object]:
    """Extracts pose-invariant geometric & spatial affordance features for one MuJoCo sub-part."""
    obb_ctr, R_obb, obb_half = get_object_obb_frame(obj_model)
    safe_half = np.maximum(obb_half, 0.008)
    rel_obb = (R_obb.T @ (sp.center_world - obb_ctr)) / safe_half
    z_span = max(float(obj_model.aabb_max[2] - obj_model.aabb_min[2]), 0.012)
    z_rel_norm = float(np.clip((sp.center_world[2] - obj_model.aabb_min[2]) / z_span, 0.0, 1.5))
    gw = max(float(sp.grasp_width), 0.003)
    gl = max(float(sp.grasp_length), gw)
    return {
        "geom_name": str(sp.geom_name),
        "grasp_width_m": round(gw, 4),
        "grasp_length_m": round(gl, 4),
        "aspect_ratio": round(float(gl / gw), 3),
        "is_slender_handle": bool(sp.is_slender_handle),
        "is_root_body": bool(getattr(sp, "is_root_body", True)),
        "geom_curved": bool(int(sp.geom_type) in _CURVED_GEOM_TYPES),
        "z_rel_norm": round(z_rel_norm, 3),
        "height_above_table_m": round(max(0.0, float(sp.center_world[2]) - float(table_z)), 4),
        "dist_to_com_norm": round(float(sp.dist_to_com) / max(float(obj_model.char_radius), 0.025), 3),
        "obb_norm_xyz": [round(float(x), 3) for x in np.clip(rel_obb, -2.0, 2.0)],
        "physics_type": str(physics_type or "rigid").strip().lower(),
    }


def extract_teaching_insight(
    palm_pos_w: np.ndarray,
    palm_rot_w: np.ndarray,
    q_hand_grasp_18d: np.ndarray,
    obj_model: ObjectPhysicsModel,
    robot_kin: GPURobotKinematics,
    scene_sdf: GPUSceneSDF,
    table_z: float,
    physics_type: str = "rigid",
) -> Dict[str, object]:
    """
    Identifies WHICH sub-part and relative OBB region the user taught on the middle
    `★ Ideal Grasp` keyframe so future seen and unseen objects know where to grapple.
    """
    p_w = np.asarray(palm_pos_w, dtype=np.float64).reshape(3)
    R_w = np.asarray(palm_rot_w, dtype=np.float64).reshape(3, 3)
    qg = np.clip(np.asarray(q_hand_grasp_18d, dtype=np.float64).reshape(18), SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

    with torch.no_grad():
        st = robot_kin.forward_hand_from_palm(
            torch.tensor(p_w, dtype=robot_kin.dtype, device=robot_kin.device).view(1, 3),
            torch.tensor(R_w, dtype=robot_kin.dtype, device=robot_kin.device).view(1, 3, 3),
            torch.tensor(qg, dtype=robot_kin.dtype, device=robot_kin.device).view(1, 18),
        )
        ap_np = st.anchor_pos[0].detach().cpu().numpy().astype(np.float64)

    sdfs = scene_sdf.object_sdf_np(ap_np)
    near_idxs = np.argsort(sdfs)[:5]
    contact_ctr_w = np.mean(ap_np[near_idxs], axis=0) if len(near_idxs) else (p_w - 0.08 * R_w[:, 1])

    obb_ctr, R_obb, obb_half = get_object_obb_frame(obj_model)
    safe_half = np.maximum(obb_half, 0.008)
    region_obb_norm = np.clip((R_obb.T @ (contact_ctr_w - obb_ctr)) / safe_half, -2.0, 2.0)
    app_obb = _normalize(R_obb.T @ (-R_w[:, 1]), fallback=np.array([0.0, 0.0, -1.0]))

    nearest_sp = min(
        obj_model.sub_parts,
        key=lambda sp: float(np.linalg.norm(sp.center_world - contact_ctr_w)),
    )
    part_desc = extract_part_descriptor(nearest_sp, obj_model, table_z=table_z, physics_type=physics_type)
    return {
        "grasp_region_obb_norm": [round(float(x), 3) for x in region_obb_norm],
        "approach_dir_obb": [round(float(x), 4) for x in app_obb],
        "local_part_shape": part_desc,
        "matched_part_name": str(nearest_sp.geom_name),
        "contact_ctr_world": contact_ctr_w,
    }


@dataclass
class TaughtAffordancePrior:
    """Inferred grasp-region & keyframe imitation prior for a target object."""

    snapshot: HumanGraspSnapshot
    matched_part: SubPartInfo
    similarity: float
    exact_match: bool
    target_region_world: np.ndarray
    reason: str


class KeyframeImitationLearner:
    """
    Matches user-taught N-keyframe snapshots against ANY target MuJoCo object's sub-parts
    (both seen objects and completely novel shapes) and produces improvisational variations.
    """

    @staticmethod
    def infer_taught_affordances_for_object(
        obj_model: ObjectPhysicsModel,
        asset_id: str = "",
        shape_label: str = "",
        physics_type: str = "rigid",
        table_z: float = 0.0125,
        snapshot_dir: str = DEFAULT_SNAPSHOT_DIR,
        max_priors: int = 5,
        include_archetype_seeds: bool = False,
    ) -> List[TaughtAffordancePrior]:
        snaps = SnapshotLibrary.list_snapshots(directory=snapshot_dir)
        if not snaps or not obj_model.sub_parts:
            return []

        aid_norm = str(asset_id or "").strip().lower().replace("usdcraft:", "").split(" (", 1)[0]
        lbl_norm = str(shape_label or "").strip().lower().split(" (", 1)[0]
        phys_norm = str(physics_type or "rigid").strip().lower()
        obb_ctr, R_obb, obb_half = get_object_obb_frame(obj_model)

        part_descs = {
            sp.geom_name: extract_part_descriptor(sp, obj_model, table_z=table_z, physics_type=phys_norm)
            for sp in obj_model.sub_parts
        }

        candidates: List[TaughtAffordancePrior] = []
        for snap in snaps:
            if (not include_archetype_seeds) and snap.source == "archetype_seed":
                continue

            s_aid = str(snap.asset_id or "").strip().lower().replace("usdcraft:", "").split(" (", 1)[0]
            s_lbl = str(snap.shape_label or "").strip().lower().split(" (", 1)[0]
            exact = bool((aid_norm and s_aid and aid_norm == s_aid) or (lbl_norm and s_lbl and lbl_norm == s_lbl))

            lps = snap.local_part_shape if isinstance(snap.local_part_shape, dict) and snap.local_part_shape else None
            reg_obb = np.asarray(snap.grasp_region_obb_norm or [0.0, 0.0, 0.0], dtype=np.float64).reshape(3)
            s_phys = str((lps or {}).get("physics_type", snap.physics_type) or "rigid").strip().lower()

            best_sp: Optional[SubPartInfo] = None
            best_sim = -1e9
            best_reason = ""

            for sp in obj_model.sub_parts:
                pd = part_descs[sp.geom_name]
                sim = 0.0

                if s_phys == phys_norm or s_phys == "any":
                    sim += 0.22
                elif (s_phys == "flex_cloth" and phys_norm != "flex_cloth") or (
                    phys_norm == "flex_cloth" and s_phys != "flex_cloth"
                ):
                    sim -= 0.45

                if lps is not None:
                    w_t = float(pd["grasp_width_m"])
                    w_s = float(lps.get("grasp_width_m", w_t))
                    ar_t = max(float(pd["aspect_ratio"]), 1.0)
                    ar_s = max(float(lps.get("aspect_ratio", ar_t)), 1.0)
                    sim += 0.28 * math.exp(-abs(w_t - w_s) / 0.025)
                    sim += 0.18 * math.exp(-abs(math.log(ar_t) - math.log(ar_s)) / 0.90)
                    if bool(pd["is_slender_handle"]) == bool(lps.get("is_slender_handle", False)):
                        sim += 0.20 if bool(pd["is_slender_handle"]) else 0.06
                    else:
                        sim -= 0.10
                    if bool(pd["geom_curved"]) == bool(lps.get("geom_curved", False)):
                        sim += 0.08
                    sp_reg = np.asarray(pd["obb_norm_xyz"], dtype=np.float64)
                    reg_dist = float(np.linalg.norm(sp_reg - reg_obb))
                    sim += 0.22 * math.exp(-reg_dist / 1.1)
                else:
                    # Fallback to OBB dimensions when snapshot has no detailed part descriptor yet
                    s_half = np.sort(np.asarray(snap.obb_half or [0.035, 0.035, 0.035], dtype=np.float64))
                    t_half = np.sort(obb_half)
                    sim += 0.35 * math.exp(-float(np.linalg.norm(t_half - s_half)) / 0.055)
                    if snap.grasp_archetype in ("tripod_pinch", "handle_hook", "power_wrap") and sp.is_slender_handle:
                        sim += 0.18

                if snap.verified:
                    sim += 0.12
                if snap.keyframes and len(snap.keyframes) >= 3:
                    sim += 0.08
                if snap.source != "archetype_seed":
                    sim += 0.10
                if exact:
                    sim += 0.50

                if sim > best_sim:
                    best_sim = sim
                    best_sp = sp
                    tag = "Exact match" if exact else (
                        "slender/handle match" if bool(pd["is_slender_handle"]) else "geometry match"
                    )
                    best_reason = (
                        f"Learned from '{snap.name}' -> grab '{sp.geom_name}' ({tag}, sim={sim:.2f})"
                    )

            if best_sp is not None and (exact or best_sim >= 0.32 or include_archetype_seeds):
                reg_w = best_sp.center_world.copy()
                if exact:
                    reg_w = obb_ctr + R_obb @ (reg_obb * np.maximum(obb_half, 0.008))
                candidates.append(
                    TaughtAffordancePrior(
                        snapshot=snap,
                        matched_part=best_sp,
                        similarity=float(best_sim),
                        exact_match=exact,
                        target_region_world=reg_w,
                        reason=best_reason,
                    )
                )

        candidates.sort(key=lambda c: (1 if c.exact_match else 0, c.similarity), reverse=True)
        out: List[TaughtAffordancePrior] = []
        seen_keys = set()
        for c in candidates:
            key = (c.snapshot.snapshot_id, c.matched_part.geom_name)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            out.append(c)
            if len(out) >= max(1, int(max_priors)):
                break
        return out

    @staticmethod
    def compute_taught_part_bonus_map(priors: Sequence[TaughtAffordancePrior]) -> Dict[str, float]:
        """Converts inferred priors into per-part score bonuses in `[0.0, 0.22]`."""
        bonuses: Dict[str, float] = {}
        for pr in priors:
            if pr.snapshot.source == "archetype_seed" and (not pr.exact_match):
                continue
            pname = str(pr.matched_part.geom_name)
            b = float(np.clip(0.10 + 0.10 * max(0.0, pr.similarity - 0.30), 0.04, 0.22))
            if b > bonuses.get(pname, 0.0):
                bonuses[pname] = b
        return bonuses

    @staticmethod
    def generate_improvisational_keyframe_trajectories(
        prior: TaughtAffordancePrior,
        model: mujoco.MjModel,
        live_data: mujoco.MjData,
        body_name: str,
        obj_model: ObjectPhysicsModel,
        scene_sdf: GPUSceneSDF,
        robot_kin: GPURobotKinematics,
        table_z: float,
        improv_level: float = 0.35,
        n_variants: int = 3,
        seed: int = 0,
    ) -> List[Dict[str, object]]:
        """
        Generates `[faithful_anchor, improv_1, ...]` N-keyframe world trajectories around
        a `TaughtAffordancePrior`, snapping the middle `★ Ideal Grasp` onto the live object
        surface and adapting approach waypoints away from clutter.
        """
        snap = prior.snapshot
        kfs, g_idx = resolve_snapshot_keyframes(snap)
        if not kfs:
            return []

        kf_mid = kfs[g_idx]
        obb_ctr, R_obb, obb_half = get_object_obb_frame(obj_model)
        obj_pos, obj_rot, _ = get_object_canonical_frame(model, live_data, body_name)

        # Build anchor world transforms for every keyframe i=0..N-1
        base_poses: List[Tuple[np.ndarray, np.ndarray]] = []
        pa = np.asarray(prior.matched_part.principal_axis, dtype=np.float64).reshape(3)
        if pa[2] < 0.0:
            pa = -pa
        is_vertical_part = False
        if prior.exact_match:
            for kf in kfs:
                pw = obj_pos + obj_rot @ np.asarray(kf.palm_pos_obj, dtype=np.float64).reshape(3)
                Rw = obj_rot @ quat_wxyz_to_rotmat(kf.palm_quat_obj)
                base_poses.append((pw, Rw))
            alt_sign = -1.0  # allow 180-deg branch if needed
        else:
            # Transfer middle ★ Ideal Grasp to matched sub-part on new object while keeping arc shape
            rob_to_part = prior.matched_part.center_world[:2] - _ROBOT_BASE_XY
            is_vertical_part = abs(float(pa[2])) >= 0.55 and (
                float(prior.matched_part.z_max) - float(table_z)
            ) >= 0.055

            R_mid_obb = quat_wxyz_to_rotmat(kf_mid.palm_quat_obb)
            p_mid_obb = np.asarray(kf_mid.palm_pos_obb, dtype=np.float64).reshape(3)
            # Taught contact vector in palm coordinates
            reg_obb_m = np.asarray(snap.grasp_region_obb_norm or [0.0, 0.0, 0.0], dtype=np.float64) * np.maximum(
                np.asarray(snap.obb_half or [0.035, 0.035, 0.030], dtype=np.float64), 0.006
            )
            local_anc = R_mid_obb.T @ (reg_obb_m - p_mid_obb)
            if float(np.linalg.norm(local_anc)) < 0.03 or float(np.linalg.norm(local_anc)) > 0.16:
                local_anc = np.array([0.004, -0.036, 0.092], dtype=np.float64)

            cand_poses: List[Tuple[np.ndarray, np.ndarray]] = []
            u_fwd = _normalize(np.array([rob_to_part[0], rob_to_part[1], 0.0], dtype=np.float64))
            if is_vertical_part:
                overhangs = [
                    sp
                    for sp in obj_model.sub_parts
                    if sp.geom_name != prior.matched_part.geom_name
                    and float(sp.center_world[2]) > float(prior.matched_part.center_world[2]) + 0.025
                ]
                target_pt = prior.matched_part.center_world.copy()
                target_pt[2] = max(float(target_pt[2]), float(table_z) + 0.042)
                if overhangs:
                    min_over_z = min(float(sp.z_min) for sp in overhangs)
                    target_pt[2] = min(float(target_pt[2]), max(float(table_z) + 0.044, min_over_z - 0.020))

                # Right-hand thumb-up side wrap: +pi/2 approach aligns +Z_palm (forearm->tips) with rob_to_part
                base_ang = math.atan2(float(rob_to_part[1]), float(rob_to_part[0])) + math.pi * 0.5
                for deg_off in (0.0, -25.0, 25.0, -45.0, 45.0):
                    ang = base_ang + math.radians(deg_off)
                    a_dir = _normalize(np.array([math.cos(ang), math.sin(ang), -0.15], dtype=np.float64))
                    R_cand = _build_palm_rotation(a_dir, pa)
                    p_cand = target_pt - R_cand @ local_anc
                    p_cand[2] = max(float(p_cand[2]), float(table_z) + 0.040)
                    cand_poses.append((p_cand, R_cand))
            else:
                if float(np.linalg.norm(pa[:2])) > 0.30:
                    cross_w = _normalize(np.array([-pa[1], pa[0], 0.0], dtype=np.float64))
                else:
                    cross_w = _normalize(np.array([rob_to_part[0], rob_to_part[1], 0.0], dtype=np.float64))
                if float(np.dot(cross_w[:2], rob_to_part)) < 0.0:
                    cross_w = -cross_w

                rpy_taught = np.asarray(kf_mid.rel_rpy_deg_ui or [0.0, 22.0, 0.0], dtype=np.float64).reshape(3)
                pitch_use = float(np.clip(rpy_taught[1], 10.0, 42.0))
                yaw_part_deg = float(math.degrees(math.atan2(cross_w[1], cross_w[0])))
                for yaw_off in (0.0, 22.0, -22.0, 180.0):
                    R_cand = rel_rpy_deg_to_palm_rot_obj(rpy_taught[0], pitch_use, yaw_part_deg + yaw_off)
                    p_cand = prior.matched_part.center_world - R_cand @ local_anc
                    p_cand[2] = max(float(p_cand[2]), float(table_z) + 0.035)
                    cand_poses.append((p_cand, R_cand))

            best_cand_score = -1e9
            p_mid_w, R_mid_w = cand_poses[0]
            for c_idx, (p_cand, R_cand) in enumerate(cand_poses):
                probe = np.vstack([
                    p_cand - 0.04 * R_cand[:, 2],
                    p_cand - 0.08 * R_cand[:, 2],
                    p_cand - 0.13 * R_cand[:, 2],
                    p_cand - 0.06 * R_cand[:, 2] + 0.055 * R_cand[:, 1],
                ]).astype(np.float32)
                sdfs_w = scene_sdf.full_scene_sdf_np(probe)
                fwd_align = float(np.dot(R_cand[:2, 2], u_fwd[:2]))
                fwd_pen = 0.25 if fwd_align < 0.25 else 0.0
                cand_score = float(np.min(sdfs_w)) - 0.008 * float(c_idx) - fwd_pen
                if cand_score > best_cand_score:
                    best_cand_score = cand_score
                    p_mid_w, R_mid_w = p_cand, R_cand

            R_delta = R_mid_w @ R_mid_obb.T
            scale = float(
                np.clip(
                    np.linalg.norm(obb_half) / max(float(np.linalg.norm(snap.obb_half or obb_half)), 0.02),
                    0.75,
                    1.45,
                )
            )
            for i_kf, kf in enumerate(kfs):
                pi_obb = np.asarray(kf.palm_pos_obb, dtype=np.float64).reshape(3)
                Ri_obb = quat_wxyz_to_rotmat(kf.palm_quat_obb)
                if i_kf <= g_idx:
                    pw = p_mid_w + scale * (R_delta @ (pi_obb - p_mid_obb))
                    Rw = R_delta @ Ri_obb
                else:
                    dz_k = max(0.04 * float(i_kf - g_idx), float(pi_obb[2] - p_mid_obb[2]))
                    if i_kf == len(kfs) - 1:
                        dz_k = max(dz_k, 0.16)
                    pw = p_mid_w + np.array([0.0, 0.0, dz_k], dtype=np.float64)
                    Rw = R_mid_w.copy()
                base_poses.append((pw, Rw))
            alt_sign = 1.0

        imp = float(np.clip(improv_level, 0.0, 1.0))
        tot_variants = 1 if imp < 0.05 else max(1, int(n_variants))
        rng = np.random.default_rng(int(seed) + 17)
        ap_val = float(snap.synergies.get("aperture", 0.45)) if isinstance(snap.synergies, dict) else 0.45
        act_digits = list(snap.active_digits or DIGIT_NAMES)
        eng_lvl = str(snap.engagement_level or "precision")

        trajectories: List[Dict[str, object]] = []
        for v_i in range(tot_variants):
            cur_imp = 0.0 if v_i == 0 else imp
            yaw_j = math.radians(float(rng.uniform(-16.0, 16.0)) * cur_imp) if cur_imp > 0 else 0.0
            pitch_j = math.radians(float(rng.uniform(-9.0, 9.0)) * cur_imp) if cur_imp > 0 else 0.0
            slide_s = float(rng.uniform(-1.0, 1.0)) * min(0.018, 0.35 * max(prior.matched_part.grasp_length, 0.02)) * cur_imp
            app_az_j = math.radians(float(rng.uniform(-20.0, 20.0)) * cur_imp) if cur_imp > 0 else 0.0

            c_y, s_y = math.cos(yaw_j), math.sin(yaw_j)
            Rz_j = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            c_a, s_a = math.cos(app_az_j), math.sin(app_az_j)
            R_app_j = np.array([[c_a, -s_a, 0.0], [s_a, c_a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

            p_mid0, R_mid0 = base_poses[g_idx]
            R_mid_try = Rz_j @ R_mid0
            if cur_imp > 0.0:
                ax_tilt = _normalize(R_mid_try[:, 0])
                ct, st_sin = math.cos(pitch_j), math.sin(pitch_j)
                K = np.array([[0, -ax_tilt[2], ax_tilt[1]], [ax_tilt[2], 0, -ax_tilt[0]], [-ax_tilt[1], ax_tilt[0], 0]], dtype=np.float64)
                R_tilt = np.eye(3) + st_sin * K + (1.0 - ct) * (K @ K)
                R_mid_try = R_tilt @ R_mid_try
            if is_vertical_part:
                slide_axis = pa
                slide_vec = slide_s * slide_axis
                p_mid_try = p_mid0 + slide_vec
                p_mid_try[2] = max(float(p_mid_try[2]), float(table_z) + 0.035)
            else:
                slide_vec = slide_s * _normalize(np.array([pa[0], pa[1], 0.0]))
                p_mid_try = p_mid0 + slide_vec

            qh_mid_seed = np.asarray(kf_mid.q_hand_18d, dtype=np.float64).copy()
            if cur_imp > 0.0:
                curl_j = float(rng.uniform(-0.16, 0.16)) * cur_imp
                qh_mid_seed[[4, 7, 10, 13, 17]] += curl_j
                qh_mid_seed = np.clip(qh_mid_seed, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

            # Snap middle ★ Ideal Grasp cleanly onto live object SDF
            p_mid_snap, R_mid_snap, qh_pre_snap, qh_grasp_snap, snap_diag = snap_hand_to_object_surface(
                p_mid_try,
                R_mid_try,
                qh_mid_seed,
                robot_kin,
                scene_sdf,
                table_z=table_z,
                active_digits=act_digits,
                engagement_level=eng_lvl,
                aperture=ap_val,
            )

            dp_snap = p_mid_snap - p_mid0
            dR_snap = R_mid_snap @ R_mid0.T

            wpts_world: List[Dict[str, object]] = []
            for i_kf, (kf, (p_orig, R_orig)) in enumerate(zip(kfs, base_poses)):
                rel_p = p_orig - p_mid0
                if i_kf < g_idx:
                    p_w = p_mid_snap + (R_app_j @ (dR_snap @ rel_p))
                    R_w = R_app_j @ (dR_snap @ R_orig)
                    p_w[2] = max(float(p_w[2]), float(table_z) + 0.045)
                    # Gently deflect away from clutter if needed
                    if scene_sdf.clutter_parts:
                        c_sdf = float(scene_sdf.clutter_sdf_np(p_w.reshape(1, 3).astype(np.float32))[0])
                        if c_sdf < 0.045:
                            p_w[2] += (0.045 - c_sdf)
                    qh_w = make_preshape_from_grasp(qh_grasp_snap, aperture=ap_val) if i_kf == 0 else np.clip(
                        0.80 * qh_pre_snap + 0.20 * np.asarray(kf.q_hand_18d, dtype=np.float64),
                        SHADOW_ACT_LOWER,
                        SHADOW_ACT_UPPER,
                    )
                elif i_kf == g_idx:
                    p_w = p_mid_snap.copy()
                    R_w = R_mid_snap.copy()
                    qh_w = qh_grasp_snap.copy()
                else:
                    if is_vertical_part:
                        p_w = p_mid_snap + np.array([0.0, 0.0, max(0.0, float(p_orig[2] - p_mid0[2]))], dtype=np.float64)
                        R_w = R_mid_snap.copy()
                    else:
                        p_w = p_mid_snap + dR_snap @ rel_p
                        R_w = dR_snap @ R_orig
                    if i_kf == len(kfs) - 1:
                        p_w[2] = max(float(p_w[2]), float(p_mid_snap[2]) + 0.155)
                    qh_w = qh_grasp_snap.copy()
                    if str(kf.role) == "squeeze":
                        qh_w[[4, 7, 10, 13, 17]] += 0.08
                        qh_w = np.clip(qh_w, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER)

                wpts_world.append({
                    "palm_pos_w": p_w,
                    "palm_rot_w": R_w,
                    "q_arm_seed_7d": np.asarray(kf.q_arm_7d, dtype=np.float64).reshape(7).copy()
                    if prior.exact_match
                    else None,
                    "q_hand_18d": qh_w,
                    "role": str(kf.role),
                    "label": str(kf.label),
                    "duration_steps": int(kf.duration_steps),
                })

            trajectories.append({
                "waypoints": wpts_world,
                "grasp_idx": int(g_idx),
                "improv_used": float(cur_imp),
                "prior": prior,
                "active_digits": tuple(act_digits),
                "engagement_level": eng_lvl,
                "snap_diag": snap_diag,
                "note": f"{prior.reason} | improv={cur_imp:.2f}",
                "alt_sign": alt_sign,
            })

        return trajectories
