"""
Core Vector Fields, Shadow Hand Skeleton Kinematics, and Graspable Object Loader.

Implements:
  - `GrabableObject`: loads procedural/mesh tabletop objects settled on MuJoCo's
    workbench (`z = 0.0125`), extracting exact `GPUSceneSDF`, oriented surface
    points/normals, precomputed table-aware pinchability weights, and triangle meshes.
  - `eval_object_vector_field`: three switchable differentiable vector fields:
      1. `decay_normal`: smooth Gaussian+rational distance decay along SDF normal
      2. `blended_flux`: inverse-distance smoothed surface normal blend (smooth at edges)
      3. `table_pinch`: blended flux gated by tabletop clearance & opposing-pair reach
  - `ShadowSkeletonHand`: exact Shadow Dexterous Hand kinematics via `GPURobotKinematics`,
    returning joint sphere positions, bone edges, collision spheres, and 25 inner-hand
    outward closing vectors.
"""

from dataclasses import dataclass
import math
import os
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from tactile.gpu_object_sdf import GPUSceneSDF
from tactile.gpu_robot_kinematics import DIGIT_NAMES, GPURobotKinematics
from tactile.object_surface_model import ObjectPhysicsModel
from teleop import SHADOW_ACT_LOWER, SHADOW_ACT_UPPER
from teleop.retargeting import R_PALM_TOPDOWN_BASE
from training.procedural_grasp_planner import ProceduralGraspPlanner
from training.procedural_objects import GeneratedObject, ProceduralObjectGenerator
from training.procedural_scene_injector import ProceduralSceneInjector

TABLE_Z: float = 0.0125
DEFAULT_OBJ_XY: Tuple[float, float] = (0.24, 0.0)
REPO_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_XML_PATH: str = os.path.join(REPO_ROOT, "franka_shadow_scene.xml")

ALL_17_STRESS_OBJECTS: Tuple[str, ...] = (
    "dumbbell",
    "pen",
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
    "soda_can",
    "chips_packet",
)

SUPPORTED_OBJECTS: Tuple[str, ...] = (
    "pen",
    "sphere_small",
    "cylinder_slender",
    "cylinder_medium",
    "box_small",
    "box_medium",
    "mug",
    "bottle",
    "dumbbell",
    "t_tool",
    "soda_can",
    "chips_packet",
    "box_flat",
    "cylinder_can",
    "cylinder_disk",
    "sphere_medium",
    "sphere_large",
    "capsule",
)

FIELD_TYPES: Tuple[str, ...] = ("table_pinch", "blended_flux", "decay_normal")
OBJECT_ORIENTATIONS: Tuple[str, ...] = ("default", "lying_horizontal")
VF_SOLVER_CHOICES: Tuple[str, ...] = ("multi_seed_rank", "field_gradient", "virtual_force")


@dataclass(frozen=True)
class FingerPreset:
    name: str
    active_digits: Tuple[int, ...]
    uses_palm: bool
    pad_weights: Tuple[float, ...]  # length 25
    spiral_loop_enabled: bool = False


def _make_pad_weights(
    active_digits: Tuple[int, ...],
    distal_w: float = 1.0,
    mid_w: float = 0.40,
    prox_w: float = 0.15,
    palm_w: float = 0.0,
) -> Tuple[float, ...]:
    w = np.zeros(25, dtype=np.float64)
    for d in active_digits:
        w[d] = distal_w
        w[20 + d] = distal_w
        w[5 + d] = mid_w
        w[10 + d] = prox_w
    if palm_w > 0.0:
        w[15:20] = palm_w
    return tuple(float(x) for x in w)


FINGER_PRESETS: Dict[str, FingerPreset] = {
    "envelop_spiral_wrap": FingerPreset(
        name="envelop_spiral_wrap",
        active_digits=(0, 1, 2, 3, 4),
        uses_palm=True,
        pad_weights=_make_pad_weights((0, 1, 2, 3, 4), distal_w=1.0, mid_w=0.90, prox_w=0.80, palm_w=0.90),
        spiral_loop_enabled=True,
    ),
    "all_5_precision": FingerPreset(
        name="all_5_precision",
        active_digits=(0, 1, 2, 3, 4),
        uses_palm=False,
        pad_weights=_make_pad_weights((0, 1, 2, 3, 4), distal_w=0.85, mid_w=0.10, prox_w=0.0, palm_w=0.0),
        spiral_loop_enabled=False,
    ),
    "pinch_2_th_ff": FingerPreset(
        name="pinch_2_th_ff",
        active_digits=(0, 1),
        uses_palm=False,
        pad_weights=_make_pad_weights((0, 1), distal_w=0.90, mid_w=0.0, prox_w=0.0, palm_w=0.0),
        spiral_loop_enabled=False,
    ),
    "tripod_3_th_ff_mf": FingerPreset(
        name="tripod_3_th_ff_mf",
        active_digits=(0, 1, 2),
        uses_palm=False,
        pad_weights=_make_pad_weights((0, 1, 2), distal_w=0.90, mid_w=0.05, prox_w=0.0, palm_w=0.0),
        spiral_loop_enabled=False,
    ),
    "power_5_palm": FingerPreset(
        name="power_5_palm",
        active_digits=(0, 1, 2, 3, 4),
        uses_palm=True,
        pad_weights=_make_pad_weights((0, 1, 2, 3, 4), distal_w=0.85, mid_w=0.65, prox_w=0.45, palm_w=0.75),
        spiral_loop_enabled=True,
    ),
}

VF_PRESET_CHOICES: Tuple[str, ...] = ("auto",) + tuple(FINGER_PRESETS.keys())


def resolve_auto_finger_preset(
    obj: "GrabableObject",
    grip_style: str = "auto",
    table_z: float = TABLE_Z,
) -> str:
    """Resolves the optimal Vector-Field finger preset for a live object & requested grip style."""
    style = (grip_style or "auto").strip().lower()
    style_map = {
        "2f_pinch": "pinch_2_th_ff",
        "3f_tripod": "tripod_3_th_ff_mf",
        "4f_5f_precision": "all_5_precision",
        "palm_power": "envelop_spiral_wrap",
    }
    if style in style_map:
        return style_map[style]

    ext = np.sort(obj.aabb_max - obj.aabb_min)
    min_dim, mid_dim, max_dim = float(ext[0]), float(ext[1]), float(ext[2])
    obj_h = float(obj.aabb_max[2] - float(table_z))

    p_xy = np.asarray(obj.principal_axis[:2], dtype=np.float64)
    p_norm = float(np.linalg.norm(p_xy))
    if p_norm >= 1e-4 and getattr(obj, "surface_pts", None) is not None and len(obj.surface_pts) >= 4:
        ax = p_xy / p_norm
        perp = np.array([-ax[1], ax[0]], dtype=np.float64)
        pts_xy = obj.surface_pts[:, :2].detach().cpu().numpy().astype(np.float64)
        proj_along = pts_xy @ ax
        proj_perp = pts_xy @ perp
        l_along = float(np.max(proj_along) - np.min(proj_along))
        w_perp = float(np.max(proj_perp) - np.min(proj_perp))
    else:
        w_perp, l_along = min_dim, max_dim

    # Pure-geometry & mass preset selection (zero object-name hardcoding)
    if obj_h <= 0.020 and w_perp <= 0.022 and l_along >= 2.2 * max(w_perp, obj_h, 1e-4) and obj.mass <= 0.08:
        return "tripod_3_th_ff_mf"
    if obj_h <= 0.030 and min_dim <= 0.024:
        return "all_5_precision"
    if mid_dim <= 0.026 and obj.mass <= 0.08 and obj_h > 0.030:
        return "all_5_precision"
    if max_dim <= 0.052 and obj.mass <= 0.12:
        return "all_5_precision"
    return "envelop_spiral_wrap"


@dataclass
class GrabableObject:
    object_name: str
    model: mujoco.MjModel
    data: mujoco.MjData
    target_body_name: str
    target_bid: int
    obj_physics: ObjectPhysicsModel
    scene_sdf: GPUSceneSDF
    surface_pts: torch.Tensor          # (M, 3) float32 on device
    surface_nrm: torch.Tensor          # (M, 3) float32 on device
    pinchability_weights: torch.Tensor # (M,) float32 on device
    com_world: torch.Tensor            # (3,) float32 on device
    mass: float
    mu_slide: float
    char_radius: float
    principal_axis: np.ndarray         # (3,) unit vector
    aabb_min: np.ndarray               # (3,)
    aabb_max: np.ndarray               # (3,)
    mesh_verts: np.ndarray             # (V, 3) float64 world triangles for visualization
    mesh_tris: np.ndarray              # (T, 3) int32
    mesh_color: np.ndarray             # (3,) float64 RGB in [0, 1]
    principal_axis_t: Optional[torch.Tensor] = None
    flux_pts: Optional[torch.Tensor] = None
    flux_nrm: Optional[torch.Tensor] = None
    flux_pinch_w: Optional[torch.Tensor] = None


def _extract_body_trimesh(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_bid: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds combined triangle vertices, indices, and RGB color for a MuJoCo body's geoms."""
    import open3d as o3d

    body_ids = {int(target_bid)}
    changed = True
    while changed:
        changed = False
        for b in range(1, model.nbody):
            if b not in body_ids and int(model.body_parentid[b]) in body_ids:
                body_ids.add(b)
                changed = True

    all_verts: List[np.ndarray] = []
    all_tris: List[np.ndarray] = []
    v_offset = 0
    picked_color = np.array([0.32, 0.56, 0.88], dtype=np.float64)

    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) not in body_ids:
            continue
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue

        rgba = model.geom_rgba[gid]
        if float(rgba[3]) > 0.05 and float(np.sum(rgba[:3])) > 0.05:
            picked_color = np.clip(rgba[:3].astype(np.float64), 0.12, 0.95)

        gtype = int(model.geom_type[gid])
        gsize = model.geom_size[gid].copy()
        gpos = data.geom_xpos[gid].copy()
        grot = data.geom_xmat[gid].reshape(3, 3).copy()

        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(model.geom_dataid[gid])
            vadr = int(model.mesh_vertadr[mid])
            vnum = int(model.mesh_vertnum[mid])
            fadr = int(model.mesh_faceadr[mid])
            fnum = int(model.mesh_facenum[mid])
            verts = model.mesh_vert[vadr : vadr + vnum].reshape(-1, 3).astype(np.float64)
            tris = model.mesh_face[fadr : fadr + fnum].reshape(-1, 3).astype(np.int32)
            verts_w = verts @ grot.T + gpos[None, :]
        else:
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                m = o3d.geometry.TriangleMesh.create_box(2.0 * float(gsize[0]), 2.0 * float(gsize[1]), 2.0 * float(gsize[2]))
                m.translate([-float(gsize[0]), -float(gsize[1]), -float(gsize[2])])
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                m = o3d.geometry.TriangleMesh.create_cylinder(radius=float(gsize[0]), height=2.0 * float(gsize[1]), resolution=28, split=4)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                m = o3d.geometry.TriangleMesh.create_sphere(radius=float(gsize[0]), resolution=20)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                r, hl = float(gsize[0]), float(gsize[1])
                cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=r, height=2.0 * max(hl, 1e-4), resolution=24, split=3)
                top = o3d.geometry.TriangleMesh.create_sphere(radius=r, resolution=16)
                top.translate([0.0, 0.0, hl])
                bot = o3d.geometry.TriangleMesh.create_sphere(radius=r, resolution=16)
                bot.translate([0.0, 0.0, -hl])
                m = cyl + top + bot
            else:
                r = float(np.max(gsize[:3]))
                m = o3d.geometry.TriangleMesh.create_sphere(radius=max(r, 0.01), resolution=16)
                verts_s = np.asarray(m.vertices) / max(r, 0.01) * np.maximum(gsize[:3], 1e-3)[None, :]
                m.vertices = o3d.utility.Vector3dVector(verts_s)

            verts_loc = np.asarray(m.vertices, dtype=np.float64)
            verts_w = verts_loc @ grot.T + gpos[None, :]
            tris = np.asarray(m.triangles, dtype=np.int32)

        all_verts.append(verts_w)
        all_tris.append(tris + v_offset)
        v_offset += len(verts_w)

    if not all_verts:
        sph = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
        return np.asarray(sph.vertices), np.asarray(sph.triangles, dtype=np.int32), picked_color
    return np.vstack(all_verts), np.vstack(all_tris), picked_color


def _build_procedural_gen(gen: ProceduralObjectGenerator, name: str, target_body: str = "target_item") -> GeneratedObject:
    dispatch = {
        "pen": lambda: gen.generate_pen(target_body),
        "sphere_small": lambda: gen.generate_sphere(target_body, size_scale="small"),
        "sphere_medium": lambda: gen.generate_sphere(target_body, size_scale="medium"),
        "sphere_large": lambda: gen.generate_sphere(target_body, size_scale="large"),
        "cylinder_slender": lambda: gen.generate_cylinder(target_body, size_scale="slender"),
        "cylinder_medium": lambda: gen.generate_cylinder(target_body, size_scale="can"),
        "cylinder_can": lambda: gen.generate_cylinder(target_body, size_scale="can"),
        "cylinder_disk": lambda: gen.generate_cylinder(target_body, size_scale="disk"),
        "box_small": lambda: gen.generate_box(target_body, size_scale="small"),
        "box_medium": lambda: gen.generate_box(target_body, size_scale="medium"),
        "box_flat": lambda: gen.generate_box(target_body, size_scale="flat"),
        "capsule": lambda: gen.generate_capsule(target_body),
        "mug": lambda: gen.generate_mug(target_body),
        "bottle": lambda: gen.generate_bottle(target_body),
        "dumbbell": lambda: gen.generate_dumbbell(target_body),
        "t_tool": lambda: gen.generate_tool_tshape(target_body),
    }
    if name not in dispatch:
        raise ValueError(f"Unknown procedural object '{name}'. Supported: {SUPPORTED_OBJECTS}")
    return dispatch[name]()


def _compute_pinchability_weights(
    pts: torch.Tensor,
    nrm: torch.Tensor,
    table_z: float,
) -> torch.Tensor:
    """
    Scores surface points by (1) tabletop reachability and (2) presence of opposite-facing
    counterpart patches within reachable hand aperture [5 mm .. 110 mm].
    """
    M = pts.shape[0]
    diff = pts.unsqueeze(0) - pts.unsqueeze(1)  # (M, M, 3): p_k - p_j
    dist = torch.linalg.norm(diff, dim=-1).clamp(min=1e-6)  # (M, M)
    ray = diff / dist.unsqueeze(-1)
    n_dot = torch.sum(nrm.unsqueeze(1) * nrm.unsqueeze(0), dim=-1)  # n_j . n_k
    inward_align = torch.sum((-nrm).unsqueeze(1) * ray, dim=-1)     # (-n_j) . (p_k - p_j)/d

    valid_pair = (
        (n_dot < -0.50)
        & (inward_align > 0.55)
        & (dist >= 0.005)
        & (dist <= 0.115)
    )
    pair_score = torch.where(
        valid_pair,
        (-n_dot - 0.50) * inward_align * torch.exp(-((dist - 0.045).clamp(min=0.0) / 0.055) ** 2),
        torch.zeros_like(dist),
    )
    opp_strength = pair_score.max(dim=1).values
    opp_norm = 0.55 + 0.70 * (opp_strength / (opp_strength.max().clamp(min=1e-6)))

    # Attenuate points facing downward right onto the workbench
    near_table = pts[:, 2] < (table_z + 0.013)
    down_facing = nrm[:, 2] < -0.25
    table_mask = torch.where(near_table & down_facing, torch.full((M,), 0.08, device=pts.device), torch.ones((M,), device=pts.device))
    return (opp_norm * table_mask).clamp(0.08, 1.35)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


_ROBOT_BODY_PREFIXES: Tuple[str, ...] = (
    "rh_",
    "link",
    "attachment",
    "arm_mount",
    "wrist_camera",
    "d435i",
    "robot_stand",
    "head_camera",
    "camera_roll",
)


def build_grabable_object_from_mujoco(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body_name: str,
    object_name: Optional[str] = None,
    obj_physics: Optional[ObjectPhysicsModel] = None,
    scene_sdf: Optional[GPUSceneSDF] = None,
    robot_body_ids: Optional[set] = None,
    table_z: float = TABLE_Z,
    device: Optional[torch.device] = None,
    num_surface_points: int = 480,
    extract_mesh: bool = False,
) -> GrabableObject:
    """
    Constructs a `GrabableObject` directly from any live MuJoCo `(model, data, target_body_name)`
    without XML reload or Open3D dependency (unless `extract_mesh=True`).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_bid = int(model.body(target_body_name).id)
    if robot_body_ids is None and scene_sdf is None:
        robot_body_ids = {
            bid
            for bid in range(model.nbody)
            if any((mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").startswith(p) for p in _ROBOT_BODY_PREFIXES)
        }

    if obj_physics is None:
        obj_physics = ObjectPhysicsModel.from_mujoco(
            model, data, target_body_name, table_z=float(table_z), num_surface_points=int(num_surface_points)
        )
    if scene_sdf is None:
        scene_sdf = GPUSceneSDF.from_mujoco(
            model, data, obj_physics, robot_body_ids=robot_body_ids, table_z=float(table_z), device=device
        )

    surf_pts = torch.tensor(obj_physics.surface_pts, dtype=torch.float32, device=device)
    surf_nrm = F.normalize(torch.tensor(obj_physics.surface_normals, dtype=torch.float32, device=device), dim=-1, eps=1e-8)
    pinch_w = _compute_pinchability_weights(surf_pts, surf_nrm, float(table_z))
    com_t = torch.tensor(obj_physics.com_world, dtype=torch.float32, device=device)

    if extract_mesh:
        verts_w, tris_w, color_rgb = _extract_body_trimesh(model, data, target_bid)
        aabb_min = verts_w.min(axis=0)
        aabb_max = verts_w.max(axis=0)
    else:
        verts_w = np.zeros((0, 3), dtype=np.float64)
        tris_w = np.zeros((0, 3), dtype=np.int32)
        color_rgb = np.array([0.32, 0.56, 0.88], dtype=np.float64)
        aabb_min = obj_physics.aabb_min.copy()
        aabb_max = obj_physics.aabb_max.copy()

    diag = float(np.linalg.norm(aabb_max - aabb_min))
    char_radius = max(0.010, 0.35 * diag)

    # True global longest axis via PCA of settled world-frame surface cloud
    s_np = obj_physics.surface_pts
    centered_s = s_np - np.mean(s_np, axis=0, keepdims=True)
    evals, evecs = np.linalg.eigh((centered_s.T @ centered_s) / max(len(centered_s), 1))
    p_axis = evecs[:, int(np.argmax(evals))].copy()
    p_axis /= max(float(np.linalg.norm(p_axis)), 1e-9)
    p_axis_t = torch.tensor(p_axis, dtype=torch.float32, device=device)

    n_m = int(surf_pts.shape[0])
    f_step = max(1, n_m // 160)
    flux_pts = surf_pts[::f_step][:160].contiguous()
    flux_nrm = surf_nrm[::f_step][:160].contiguous()
    flux_pinch_w = pinch_w[::f_step][:160].contiguous()

    mu_s = float(np.mean([sp.mu_slide for sp in obj_physics.sub_parts])) if obj_physics.sub_parts else 0.8

    return GrabableObject(
        object_name=object_name or target_body_name,
        model=model,
        data=data,
        target_body_name=target_body_name,
        target_bid=target_bid,
        obj_physics=obj_physics,
        scene_sdf=scene_sdf,
        surface_pts=surf_pts,
        surface_nrm=surf_nrm,
        pinchability_weights=pinch_w,
        com_world=com_t,
        mass=float(obj_physics.mass),
        mu_slide=mu_s,
        char_radius=char_radius,
        principal_axis=p_axis,
        aabb_min=aabb_min,
        aabb_max=aabb_max,
        mesh_verts=verts_w,
        mesh_tris=tris_w,
        mesh_color=color_rgb,
        principal_axis_t=p_axis_t,
        flux_pts=flux_pts,
        flux_nrm=flux_nrm,
        flux_pinch_w=flux_pinch_w,
    )


def build_grabable_object(
    object_name: str,
    seed: int = 42,
    device: Optional[torch.device] = None,
    base_xml_path: str = DEFAULT_XML_PATH,
    num_surface_points: int = 480,
    orientation: str = "default",
    extract_mesh: bool = True,
) -> GrabableObject:
    """Spawns a MuJoCo scene with the requested object settled cleanly on the tabletop."""
    if object_name not in SUPPORTED_OBJECTS:
        raise ValueError(f"Unsupported object {object_name!r}. Choose from {SUPPORTED_OBJECTS}")
    if orientation not in OBJECT_ORIENTATIONS:
        raise ValueError(f"Unsupported orientation {orientation!r}. Choose from {OBJECT_ORIENTATIONS}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(base_xml_path, "r", encoding="utf-8") as f:
        base_xml = f.read()

    if object_name in ("soda_can", "chips_packet"):
        target_body_name = object_name
        root = ET.fromstring(base_xml)
        wb = root.find("worldbody")
        other = "chips_packet" if object_name == "soda_can" else "soda_can"
        for b in list(wb.findall("body")):
            if b.get("name", "") in ("cereal_box", "juice_pack", other):
                wb.remove(b)
        raw_xml = ET.tostring(root, encoding="unicode")
    else:
        gen = ProceduralObjectGenerator(rng_seed=int(seed), wide_physics=False)
        obj_spec = _build_procedural_gen(gen, object_name, target_body="target_item")
        inj = ProceduralSceneInjector(base_xml_path=base_xml_path, obj_gen=gen, rng_seed=int(seed))
        raw_xml, _, _, _ = inj.build_scene(target_object=obj_spec, num_clutter=0, distinct_clutter=False)
        target_body_name = obj_spec.name

    model = mujoco.MjModel.from_xml_string(raw_xml)
    data = mujoco.MjData(model)

    # Place arm neatly at home keyframe far away from tabletop center
    home_q = ProceduralGraspPlanner.FRANKA_HOME
    arm_qidx = [int(model.jnt_qposadr[int(model.joint(f"joint{i}").id)]) for i in range(1, 8)]
    arm_act = [int(model.actuator(f"actuator{i}").id) for i in range(1, 8)]
    data.qpos[arm_qidx] = home_q
    data.ctrl[arm_act] = home_q

    target_bid = int(model.body(target_body_name).id)
    tj = int(model.body_jntadr[target_bid])
    qadr = int(model.jnt_qposadr[tj])
    dadr = int(model.jnt_dofadr[tj])

    # Move target object to workbench center (0.24, 0.0) and apply orientation
    data.qpos[qadr] = DEFAULT_OBJ_XY[0]
    data.qpos[qadr + 1] = DEFAULT_OBJ_XY[1]
    if object_name == "soda_can":
        if orientation == "default":
            data.qpos[qadr + 3 : qadr + 7] = [0.7071068, 0.0, 0.7071068, 0.0]
        else:
            data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    elif orientation == "lying_horizontal":
        mujoco.mj_kinematics(model, data)
        if extract_mesh:
            verts_pre, _, _ = _extract_body_trimesh(model, data, target_bid)
            span_pre = verts_pre.max(axis=0) - verts_pre.min(axis=0)
        else:
            opm_pre = ObjectPhysicsModel.from_mujoco(model, data, target_body_name, table_z=TABLE_Z)
            span_pre = opm_pre.aabb_max - opm_pre.aabb_min
        if float(span_pre[2]) > max(float(span_pre[0]), float(span_pre[1])) * 0.85:
            q_y90 = np.array([0.7071068, 0.0, 0.7071068, 0.0], dtype=np.float64)
            data.qpos[qadr + 3 : qadr + 7] = _quat_mul(q_y90, data.qpos[qadr + 3 : qadr + 7])

    mujoco.mj_kinematics(model, data)

    # Snap lowest mesh vertex onto TABLE_Z and settle gently
    if extract_mesh:
        verts_init, _, _ = _extract_body_trimesh(model, data, target_bid)
        z_min_cur = float(np.min(verts_init[:, 2]))
    else:
        opm_init = ObjectPhysicsModel.from_mujoco(model, data, target_body_name, table_z=TABLE_Z)
        z_min_cur = float(opm_init.aabb_min[2])
    data.qpos[qadr + 2] += (TABLE_Z + 0.0015) - z_min_cur
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    for _ in range(90):
        mujoco.mj_step(model, data)
    data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    return build_grabable_object_from_mujoco(
        model,
        data,
        target_body_name=target_body_name,
        object_name=object_name,
        table_z=TABLE_Z,
        device=device,
        num_surface_points=num_surface_points,
        extract_mesh=bool(extract_mesh),
    )


def eval_object_vector_field(
    pts: torch.Tensor,
    obj: GrabableObject,
    field_type: str = "table_pinch",
    decay_lambda: float = 0.025,
    flux_sigma: float = 0.014,
    precomputed_sdf: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Evaluates the outward object vector field `V_obj(x)` for `(B, N, 3)` query points.

    Returns:
        vec:     (B, N, 3) outward field vectors (magnitude near 1.0 on surface, decays outward)
        sdf:     (B, N) signed distance to object surface (m)
        nrm_sdf: (B, N, 3) raw outward SDF surface normal
    """
    if field_type not in FIELD_TYPES:
        raise ValueError(f"Unknown field_type {field_type!r}. Choose from {FIELD_TYPES}")

    B, N, _ = pts.shape
    if precomputed_sdf is not None:
        sdf, nrm_sdf = precomputed_sdf
    else:
        sdf, nrm_sdf, _ = obj.scene_sdf.object_sdf(pts)
    nrm_sdf = F.normalize(nrm_sdf, dim=-1, eps=1e-8)

    d_pos = torch.clamp(sdf, min=0.0)
    lam = max(float(decay_lambda), 1e-4)
    ratio = d_pos / lam
    # Smooth Gaussian + long-range inverse tail so pads 4-8 cm away still get pull gradients
    w_decay = 0.80 * torch.exp(-0.5 * ratio * ratio) + 0.20 / (1.0 + ratio * ratio)

    if field_type == "decay_normal":
        vec = w_decay.unsqueeze(-1) * nrm_sdf
        return vec, sdf, nrm_sdf

    f_pts = obj.flux_pts if obj.flux_pts is not None else obj.surface_pts
    f_nrm = obj.flux_nrm if obj.flux_nrm is not None else obj.surface_nrm
    f_pw = obj.flux_pinch_w if obj.flux_pinch_w is not None else obj.pinchability_weights

    pts_flat = pts.reshape(-1, 3)
    sq_dist = torch.cdist(pts_flat, f_pts).pow(2)  # (BN, M)
    k_w = 1.0 / (sq_dist + float(flux_sigma) ** 2)
    raw_dir = k_w @ f_nrm
    nrm_flux = F.normalize(raw_dir, dim=-1, eps=1e-8).view(B, N, 3)

    if field_type == "blended_flux":
        vec = w_decay.unsqueeze(-1) * nrm_flux
        return vec, sdf, nrm_sdf

    # field_type == "table_pinch"
    pinch_w = ((k_w @ f_pw) / (k_w.sum(dim=-1) + 1e-8)).view(B, N)
    table_fade = torch.where(
        (pts[..., 2] < (TABLE_Z + 0.012)) & (nrm_flux[..., 2] < -0.25),
        torch.full_like(pinch_w, 0.12),
        torch.ones_like(pinch_w),
    )
    weight = (w_decay * pinch_w.clamp(0.12, 1.35) * table_fade).clamp(0.0, 1.35)
    vec = weight.unsqueeze(-1) * nrm_flux
    return vec, sdf, nrm_sdf


@dataclass
class SkeletonState:
    palm_pos: torch.Tensor        # (B, 3)
    palm_rot: torch.Tensor        # (B, 3, 3)
    q_hand: torch.Tensor          # (B, 18)
    joint_pos: torch.Tensor       # (B, N_joints, 3)
    anchor_pos: torch.Tensor      # (B, 25, 3)
    anchor_nrm: torch.Tensor      # (B, 25, 3)
    hand_spheres: torch.Tensor    # (B, K_h, 4)
    wrist_cam_spheres: Optional[torch.Tensor] = None  # (B, K_c, 4)
    arm_spheres: Optional[torch.Tensor] = None        # (B, K_a, 4)


class ShadowSkeletonHand:
    """Exact articulated Shadow Hand skeleton wrapper built on `GPURobotKinematics`."""

    _DISTAL_BODY_NAMES: Tuple[str, ...] = (
        "rh_thdistal",
        "rh_ffdistal",
        "rh_mfdistal",
        "rh_rfdistal",
        "rh_lfdistal",
    )

    def __init__(
        self,
        model: mujoco.MjModel,
        device: Optional[torch.device] = None,
        kin: Optional[GPURobotKinematics] = None,
    ):
        self.model = model
        self.kin = kin if kin is not None else GPURobotKinematics(model, device=device)
        self.device = self.kin.device
        self.dtype = self.kin.dtype
        self.shadow_lower = self.kin.shadow_lower
        self.shadow_upper = self.kin.shadow_upper

        # Reconstruct exact node index map matching pos_buf in GPURobotKinematics._run_hand_chain:
        # pos_buf starts with rh_palm (index 0), then levels 1..max_d ordered by hand_depth.
        self._chain_body_order: List[int] = [int(self.kin.palm_body_id)]
        max_d = max(self.kin._hand_depth.values())
        for d in range(1, max_d + 1):
            lv_bids = [b for b in self.kin._hand_chain_mj if self.kin._hand_depth[b] == d]
            self._chain_body_order.extend(lv_bids)

        buf_idx_by_mj = {bid: i for i, bid in enumerate(self._chain_body_order)}
        self.joint_names: List[str] = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            for bid in self._chain_body_order
        ]

        self.joint_digit_ids: List[int] = []
        self.bone_edges: List[Tuple[int, int, int]] = []
        for idx, bid in enumerate(self._chain_body_order):
            bname = self.joint_names[idx]
            dig = self._digit_from_name(bname)
            self.joint_digit_ids.append(dig)
            if idx == 0:
                continue
            pid = int(model.body_parentid[bid])
            if pid in buf_idx_by_mj:
                self.bone_edges.append((buf_idx_by_mj[pid], idx, dig))

        # Append 5 distal fingertip apex terminal nodes (local [0, -0.003, 0.029] on each distal phalanx)
        self._distal_parent_buf_idx: List[int] = []
        n_base = len(self._chain_body_order)
        for dig_i, dname in enumerate(self._DISTAL_BODY_NAMES):
            bid = int(model.body(dname).id)
            p_buf = buf_idx_by_mj[bid]
            self._distal_parent_buf_idx.append(p_buf)
            tip_idx = n_base + dig_i
            self.joint_names.append(f"{dname}_tip")
            self.joint_digit_ids.append(dig_i)
            self.bone_edges.append((p_buf, tip_idx, dig_i))

        self._distal_p_t = torch.tensor(self._distal_parent_buf_idx, dtype=torch.long, device=self.device)
        self._tip_local = torch.tensor([0.0, -0.003, 0.029], dtype=self.dtype, device=self.device)
        self._anchor_digit_t = self.kin.anchor_digit_idx
        self._pad_weights_cache: Dict[str, torch.Tensor] = {
            k: torch.tensor(v.pad_weights, dtype=self.dtype, device=self.device)
            for k, v in FINGER_PRESETS.items()
        }

    @staticmethod
    def _digit_from_name(bname: str) -> int:
        if "_th" in bname:
            return 0
        if "_ff" in bname:
            return 1
        if "_mf" in bname:
            return 2
        if "_rf" in bname:
            return 3
        if "_lf" in bname:
            return 4
        return -1

    def get_pad_weights(self, preset_name: str) -> torch.Tensor:
        if preset_name in self._pad_weights_cache:
            return self._pad_weights_cache[preset_name]
        preset = FINGER_PRESETS[preset_name]
        return torch.tensor(preset.pad_weights, dtype=self.dtype, device=self.device)

    def make_open_hand_q(self, preset_name: str = "all_5_precision") -> torch.Tensor:
        """Clean natural open Shadow Hand actuator vector for a given finger preset."""
        q = np.zeros(18, dtype=np.float32)
        # Thumb abducted forward ready to oppose fingers
        q[0:5] = np.array([0.42, 0.72, 0.0, 0.20, 0.15], dtype=np.float32)
        # Active fingers gently arched open
        q[5:8] = np.array([0.02, 0.35, 0.45], dtype=np.float32)
        q[8:11] = np.array([0.00, 0.35, 0.45], dtype=np.float32)
        q[11:14] = np.array([0.00, 0.35, 0.45], dtype=np.float32)
        q[14:18] = np.array([0.05, 0.02, 0.35, 0.45], dtype=np.float32)

        preset = FINGER_PRESETS[preset_name]
        if 2 not in preset.active_digits:
            q[8:11] = np.array([-0.10, -0.22, 0.0], dtype=np.float32)
        if 3 not in preset.active_digits:
            q[11:14] = np.array([-0.10, -0.22, 0.0], dtype=np.float32)
        if 4 not in preset.active_digits:
            q[14:18] = np.array([0.0, -0.15, -0.22, 0.0], dtype=np.float32)

        q = np.clip(q, SHADOW_ACT_LOWER + 1e-3, SHADOW_ACT_UPPER - 1e-3)
        return torch.tensor(q, dtype=self.dtype, device=self.device)

    def forward_skeleton(
        self,
        palm_pos: torch.Tensor,
        palm_rot: torch.Tensor,
        q_hand_18d: torch.Tensor,
        need_joints: bool = True,
        need_wrist_cam: bool = True,
    ) -> SkeletonState:
        """Evaluates Shadow Hand joint spheres, optional bone joints/wrist-cam spheres, and 25 inner-hand vectors."""
        B = palm_pos.shape[0]
        if need_wrist_cam:
            l7_pos = palm_pos + torch.einsum("bij,j->bi", palm_rot, self.kin.p_palm_to_l7)
            l7_rot = torch.einsum("bij,jk->bik", palm_rot, self.kin.R_palm_to_l7)
            wc_pos = l7_pos + torch.einsum("bij,j->bi", l7_rot, self.kin.p_l7_to_cam)
            wc_rot = torch.einsum("bij,jk->bik", l7_rot, self.kin.R_l7_to_cam)
            cs_w = wc_pos.unsqueeze(1) + torch.einsum("bij,kj->bki", wc_rot, self.kin.wrist_cam_spheres_local)
            cs_r = self.kin.wrist_cam_spheres_rad.view(1, -1, 1).expand(B, -1, 1)
            wrist_cam_spheres: Optional[torch.Tensor] = torch.cat([cs_w, cs_r], dim=-1)
            l7_w = l7_pos.unsqueeze(1) + torch.einsum("bij,kj->bki", l7_rot, self.kin.l7_spheres_local)
            l7_r = self.kin.l7_spheres_rad.view(1, -1, 1).expand(B, -1, 1)
            arm_spheres: Optional[torch.Tensor] = torch.cat([l7_w, l7_r], dim=-1)
        else:
            l7_pos = None
            wc_pos = None
            wrist_cam_spheres = None
            arm_spheres = None

        h_pos, h_rot = self.kin._run_hand_chain(palm_pos, palm_rot, q_hand_18d)
        k_st = self.kin._assemble_hand_outputs(h_pos, h_rot, arm_spheres, wrist_cam_spheres, l7_pos, wc_pos)

        if need_joints:
            d_pos = h_pos[:, self._distal_p_t]  # (B, 5, 3)
            d_rot = h_rot[:, self._distal_p_t]  # (B, 5, 3, 3)
            tip_pos = d_pos + torch.einsum("bdij,j->bdi", d_rot, self._tip_local)
            joint_pos = torch.cat([h_pos, tip_pos], dim=1)
        else:
            joint_pos = h_pos

        return SkeletonState(
            palm_pos=palm_pos,
            palm_rot=palm_rot,
            q_hand=q_hand_18d,
            joint_pos=joint_pos,
            anchor_pos=k_st.anchor_pos,
            anchor_nrm=k_st.anchor_nrm,
            hand_spheres=k_st.hand_spheres,
            wrist_cam_spheres=wrist_cam_spheres,
            arm_spheres=arm_spheres,
        )

    def build_initial_seed_poses(
        self,
        obj: GrabableObject,
        preset_name: str = "envelop_spiral_wrap",
        n_seeds: int = 32,
        grasp_seed: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generates geometry-driven multi-family approach seeds `(palm_pos, palm_rot, q_hand)`
        covering:
          - Family A: Side-hold horizontal wraps around standing cylinders/cans/bottles/mugs
          - Family B: Middle-shaft saddle spiral wraps across horizontal cylinders/bars/pens
          - Family C: Slanted & top-down overhead pinches/wraps
        All seeds stay inside Franka's verified reachable IK hemisphere across the workbench.
        """
        com = obj.com_world.detach().cpu().numpy().astype(np.float64)
        span = obj.aabb_max - obj.aabb_min
        obj_h = float(obj.aabb_max[2] - TABLE_Z)
        horiz_span = max(float(span[0]), float(span[1]))
        q_open = self.make_open_hand_q(preset_name)
        pad_w = self.get_pad_weights(preset_name)
        is_wrap_preset = FINGER_PRESETS[preset_name].spiral_loop_enabled

        # Shift azimuths relative to Franka shoulder (-0.305, -0.20) so arbitrary workbench XY stays reachable
        default_base_az_deg = math.degrees(math.atan2(DEFAULT_OBJ_XY[1] + 0.20, DEFAULT_OBJ_XY[0] + 0.305))
        cur_base_az_deg = math.degrees(math.atan2(float(com[1]) + 0.20, float(com[0]) + 0.305))
        if abs(float(com[0]) - DEFAULT_OBJ_XY[0]) < 1e-4 and abs(float(com[1]) - DEFAULT_OBJ_XY[1]) < 1e-4:
            delta_az_deg = 0.0
        else:
            delta_az_deg = cur_base_az_deg - default_base_az_deg
        delta_az_rad = math.radians(delta_az_deg)

        seed_val = int(grasp_seed)
        rng = np.random.default_rng(seed_val * 104729 + 17) if seed_val != 0 else None
        az_jit_deg = float(rng.uniform(-14.0, 14.0)) if rng is not None else 0.0
        yaw_jit_rad = float(rng.uniform(-0.22, 0.22)) if rng is not None else 0.0
        pitch_jit_rad = float(rng.uniform(-0.07, 0.07)) if rng is not None else 0.0

        with torch.no_grad():
            eye_r = torch.eye(3, dtype=self.dtype, device=self.device).unsqueeze(0)
            z_p = torch.zeros((1, 3), dtype=self.dtype, device=self.device)
            st_loc = self.forward_skeleton(z_p, eye_r, q_open.unsqueeze(0))
            loc_pts = st_loc.anchor_pos[0].detach().cpu().numpy().astype(np.float64)
            pw_np = (pad_w.detach().cpu().numpy() > 0.05).astype(np.float64)
            pinch_loc = np.sum(loc_pts * pw_np[:, None], axis=0) / max(float(np.sum(pw_np)), 1.0)
            # C-arch palm interior wrap center (palm center + proximal/mid pads)
            wrap_cup_loc = 0.55 * loc_pts[15] + 0.25 * loc_pts[7] + 0.20 * loc_pts[0]

        p_ax = obj.principal_axis.copy()
        is_standing_tall = obj_h >= 0.042 and abs(float(p_ax[2])) >= 0.40
        is_horiz_shaft = abs(float(p_ax[2])) < 0.50 and horiz_span >= 0.055
        is_wrap_or_thick_shaft = is_horiz_shaft and (is_wrap_preset or float(span[2]) >= 0.025)
        wrap_cross_loc = np.array([0.020, float(wrap_cup_loc[1]), float(wrap_cup_loc[2])], dtype=np.float64)

        palm_positions: List[np.ndarray] = []
        palm_rots: List[np.ndarray] = []

        # Family A: Side-Hold Horizontal Wraps (for standing cans, bottles, mugs, tall boxes)
        if obj_h >= 0.042:
            r_xy = 0.5 * min(float(span[0]), float(span[1]))
            z_waist = max(TABLE_Z + 0.052, min(float(com[2]), float(obj.aabb_max[2]) - 0.058))
            # Franka verified low-error (<4mm) side-approach azimuth range shifted by workbench location
            side_az_degs = [a + delta_az_deg + az_jit_deg for a in (75.0, 100.0, 125.0, 150.0, 175.0, 55.0)]
            # Natural forward-angled side hold (dorsal slightly up +Z by 5..21 deg) keeps thumb on barrel & wrist clear
            side_pitches = [0.22 + pitch_jit_rad, 0.36 + pitch_jit_rad, 0.08 + pitch_jit_rad]
            for pitch_t in side_pitches:
                for az_d in side_az_degs:
                    th = math.radians(az_d)
                    inward = np.array([math.cos(th), math.sin(th), 0.0], dtype=np.float64)
                    y_palm = -math.cos(pitch_t) * inward + math.sin(pitch_t) * np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    y_palm /= max(float(np.linalg.norm(y_palm)), 1e-9)
                    x_raw = np.array([0.0, 0.0, 1.0], dtype=np.float64)  # thumb points UP
                    z_palm = np.cross(x_raw, y_palm)
                    z_palm /= max(float(np.linalg.norm(z_palm)), 1e-9)
                    x_palm = np.cross(y_palm, z_palm)
                    R_side = np.column_stack([x_palm, y_palm, z_palm])
                    target_side = np.array([com[0], com[1], z_waist], dtype=np.float64) - (r_xy * 0.50) * inward
                    p_pos = target_side - (R_side @ wrap_cup_loc)
                    p_pos[2] = max(p_pos[2], TABLE_Z + 0.056)
                    palm_positions.append(p_pos)
                    palm_rots.append(R_side)

        # Family B: Middle-Shaft Arch / Saddle Spiral Wraps (horizontal cylinders, dumbbells, T-tools, pens)
        middle_positions: List[np.ndarray] = []
        middle_rots: List[np.ndarray] = []
        yaw_lo = delta_az_rad - 0.20 * math.pi
        yaw_hi = delta_az_rad + 0.75 * math.pi
        if is_wrap_or_thick_shaft:
            yaw_cross = math.atan2(float(p_ax[1]), float(p_ax[0])) + 0.5 * math.pi
            while yaw_cross > yaw_hi:
                yaw_cross -= math.pi
            while yaw_cross < yaw_lo:
                yaw_cross += math.pi
            r_cross = max(0.008, 0.5 * float(span[2]))
            mid_yaws = [y + yaw_jit_rad for y in (0.0, 0.20, -0.20, -0.38, 0.32)]
            mid_tilts = [0.45, 0.65, 0.25, 0.82] if (is_wrap_preset and r_cross >= 0.015) else [0.40, 0.60, 0.26, 0.85]
            for t_ang in mid_tilts:
                for y_off in mid_yaws:
                    yaw = yaw_cross + y_off
                    cz, sz = math.cos(yaw), math.sin(yaw)
                    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    ax_dir = Rz @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    c_t, s_t = math.cos(t_ang), math.sin(t_ang)
                    K = np.array([
                        [0.0, -ax_dir[2], ax_dir[1]],
                        [ax_dir[2], 0.0, -ax_dir[0]],
                        [-ax_dir[1], ax_dir[0], 0.0],
                    ], dtype=np.float64)
                    R_mid = (np.eye(3) + s_t * K + (1.0 - c_t) * (K @ K)) @ Rz @ R_PALM_TOPDOWN_BASE
                    ref_loc = wrap_cross_loc if (r_cross >= 0.015 and is_wrap_preset) else pinch_loc
                    z_hover_m = 0.020 if is_wrap_preset else 0.016
                    desired_mid = np.array([com[0], com[1], max(com[2] + z_hover_m, TABLE_Z + 0.024)], dtype=np.float64)
                    if r_cross >= 0.015 and is_wrap_preset:
                        desired_mid = desired_mid - 0.35 * r_cross * R_mid[:, 2]
                    p_pos = desired_mid - (R_mid @ ref_loc)
                    p_pos[2] = max(p_pos[2], TABLE_Z + 0.055)
                    middle_positions.append(p_pos)
                    middle_rots.append(R_mid)

        # Family C: Overhead / Slanted General Seeds (spheres, small boxes, pens, fallback)
        base_yaw = (
            math.atan2(float(p_ax[1]), float(p_ax[0])) + 0.5 * math.pi
            if float(np.hypot(p_ax[0], p_ax[1])) > 0.25
            else delta_az_rad + 0.25 * math.pi
        )
        while base_yaw > yaw_hi:
            base_yaw -= math.pi
        while base_yaw < yaw_lo:
            base_yaw += math.pi
        yaw_offsets = [y + yaw_jit_rad for y in (0.0, 0.20 * math.pi, -0.20 * math.pi, 0.40 * math.pi, -0.35 * math.pi, 0.55 * math.pi)]
        tilt_specs = [(0.40, 0.0), (0.18, 0.0), (0.60, 0.0), (0.35, 0.5 * math.pi)]
        hover_clearance = 0.016 if obj_h < 0.03 else 0.022
        top_positions: List[np.ndarray] = []
        top_rots: List[np.ndarray] = []
        for t_ang, t_dir in tilt_specs:
            for y_off in yaw_offsets:
                yaw = base_yaw + y_off
                cz, sz = math.cos(yaw), math.sin(yaw)
                Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                ax_dir = Rz @ np.array([math.cos(t_dir), math.sin(t_dir), 0.0], dtype=np.float64)
                c_t, s_t = math.cos(t_ang), math.sin(t_ang)
                K = np.array([
                    [0.0, -ax_dir[2], ax_dir[1]],
                    [ax_dir[2], 0.0, -ax_dir[0]],
                    [-ax_dir[1], ax_dir[0], 0.0],
                ], dtype=np.float64)
                R_p = (np.eye(3) + s_t * K + (1.0 - c_t) * (K @ K)) @ Rz @ R_PALM_TOPDOWN_BASE
                desired_pinch = np.array([com[0], com[1], max(com[2] + hover_clearance, TABLE_Z + 0.022)], dtype=np.float64)
                p_pos = desired_pinch - (R_p @ pinch_loc)
                p_pos[2] = max(p_pos[2], TABLE_Z + 0.055)
                top_positions.append(p_pos)
                top_rots.append(R_p)

        # Combine cleanly so primary physical mode leads when n_seeds==1 or single-seed solve,
        # while multi-seed batch keeps balanced representation across families.
        combined_p: List[np.ndarray] = []
        combined_R: List[np.ndarray] = []
        if is_wrap_or_thick_shaft and middle_positions:
            # Horizontal shaft: middle-arch wraps + side + top fallback
            take_m = middle_positions[: max(1, (n_seeds * 2) // 3)]
            take_m_R = middle_rots[: len(take_m)]
            combined_p.extend(take_m)
            combined_R.extend(take_m_R)
            combined_p.extend(palm_positions[: max(0, (n_seeds - len(combined_p)) // 2)])
            combined_R.extend(palm_rots[: len(combined_p) - len(take_m)])
            combined_p.extend(top_positions)
            combined_R.extend(top_rots)
        elif (is_standing_tall or (is_wrap_preset and obj_h >= 0.042)) and palm_positions:
            # Standing object: side-hold wraps lead, top-down covers rim fallback
            take_s = palm_positions[: max(1, (n_seeds * 3) // 4)]
            take_s_R = palm_rots[: len(take_s)]
            combined_p.extend(take_s)
            combined_R.extend(take_s_R)
            combined_p.extend(top_positions)
            combined_R.extend(top_rots)
        else:
            combined_p.extend(top_positions)
            combined_R.extend(top_rots)
            combined_p.extend(palm_positions)
            combined_R.extend(palm_rots)

        combined_p = combined_p[:n_seeds]
        combined_R = combined_R[:n_seeds]
        B = len(combined_p)
        p_t = torch.tensor(np.stack(combined_p), dtype=self.dtype, device=self.device)
        R_t = torch.tensor(np.stack(combined_R), dtype=self.dtype, device=self.device)
        q_t = q_open.unsqueeze(0).expand(B, 18).clone()
        return p_t, R_t, q_t


def build_field_sample_points(
    obj: GrabableObject,
    n_surface: int = 160,
    n_shell: int = 72,
    shell_dist: float = 0.020,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Builds clean evenly-spaced surface and outer-shell query points for Open3D visualization."""
    pts = obj.surface_pts
    nrm = obj.surface_nrm
    M = pts.shape[0]
    step = max(1, M // max(1, n_surface))
    surf_sub = pts[::step][:n_surface]

    step_sh = max(1, M // max(1, n_shell))
    sh_pts = (pts[::step_sh][:n_shell] + float(shell_dist) * nrm[::step_sh][:n_shell])
    sh_pts = sh_pts[sh_pts[:, 2] >= (TABLE_Z + 0.002)]
    return surf_sub.unsqueeze(0), sh_pts.unsqueeze(0)
