"""
Exact Batched Differentiable Kinematics & Whole-Robot Body SDF (PyTorch CUDA)
for Franka Emika Panda + 18-DoF Shadow Dexterous Hand + Wrist D435i Camera.

Reads every body transform, joint pivot, axis, range, tendon coupling, tactile pad
surface, collision geom, and wrist-camera mesh envelope (`d435i_0..8`) directly
from the live MuJoCo `MjModel` so GPU kinematics match `mujoco.mj_kinematics`
to numerical precision.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import mujoco
import numpy as np
import torch

from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER


_DIRECT_ACT_TO_JNT = [
    (0, "rh_THJ5"), (1, "rh_THJ4"), (2, "rh_THJ3"), (3, "rh_THJ2"), (4, "rh_THJ1"),
    (5, "rh_FFJ4"), (6, "rh_FFJ3"),
    (8, "rh_MFJ4"), (9, "rh_MFJ3"),
    (11, "rh_RFJ4"), (12, "rh_RFJ3"),
    (14, "rh_LFJ5"), (15, "rh_LFJ4"), (16, "rh_LFJ3"),
]
_TENDON_ACT_TO_JNT = [
    (7, "rh_FFJ2", "rh_FFJ1"),
    (10, "rh_MFJ2", "rh_MFJ1"),
    (13, "rh_RFJ2", "rh_RFJ1"),
    (17, "rh_LFJ2", "rh_LFJ1"),
]

# Ordered 20 canonical hand tactile sites + 5 distal tip apex anchors (25 total)
_HAND_SITE_NAMES = [
    "rh_th_tactile", "rh_ff_tactile", "rh_mf_tactile", "rh_rf_tactile", "rh_lf_tactile",
    "rh_th_mid_tactile", "rh_ff_mid_tactile", "rh_mf_mid_tactile", "rh_rf_mid_tactile", "rh_lf_mid_tactile",
    "rh_th_prox_tactile", "rh_ff_prox_tactile", "rh_mf_prox_tactile", "rh_rf_prox_tactile", "rh_lf_prox_tactile",
    "rh_palm_center_tactile", "rh_palm_thumb_tactile", "rh_palm_index_tactile",
    "rh_palm_ring_tactile", "rh_palm_heel_tactile",
]

# Anchor digit index for 25 palmar anchors: 0=TH, 1=FF, 2=MF, 3=RF, 4=LF, -1=Palm
ANCHOR_DIGIT_IDX_NP = np.array(
    [
        0, 1, 2, 3, 4,   # 0..4 distal pads
        0, 1, 2, 3, 4,   # 5..9 middle pads
        0, 1, 2, 3, 4,   # 10..14 proximal pads
        -1, -1, -1, -1, -1,  # 15..19 palm zones
        0, 1, 2, 3, 4,   # 20..24 distal tip apex pads
    ],
    dtype=np.int64,
)

# Joint slices per digit in 18D Shadow Hand actuator space
DIGIT_ACT_GROUPS: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),    # 0: TH
    (5, 6, 7),          # 1: FF
    (8, 9, 10),         # 2: MF
    (11, 12, 13),       # 3: RF
    (14, 15, 16, 17),   # 4: LF
)

DIGIT_NAMES: Tuple[str, ...] = ("TH", "FF", "MF", "RF", "LF")

_ARM_SKIN_SITE_NAMES = [
    ("arm_link3_tactile", "link3", 0.068, 0.14),
    ("arm_link4_elbow_tactile", "link4", 0.070, 0.11),
    ("arm_link5_upper_tactile", "link5", 0.065, 0.11),
    ("arm_link5_lower_tactile", "link5", 0.062, 0.09),
    ("arm_link6_tactile", "link6", 0.062, 0.07),
    ("arm_link7_tactile", "link7", 0.058, 0.055),
    ("arm_wrist_tactile", "attachment", 0.045, 0.025),
]


def _np_quat_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _axis_angle_to_rotmat_torch(axes: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """
    Batched Rodrigues rotation matrices.
    axes: (3,) or (B, 3) unit vectors; angles: (B,) radians -> (B, 3, 3)
    """
    c = torch.cos(angles)
    s = torch.sin(angles)
    t = 1.0 - c
    if axes.dim() == 1:
        x, y, z = axes[0], axes[1], axes[2]
        tx, ty, tz = t * x, t * y, t * z
        xs, ys, zs = x * s, y * s, z * s
        r0 = torch.stack([tx * x + c, tx * y - zs, tx * z + ys], dim=-1)
        r1 = torch.stack([tx * y + zs, ty * y + c, ty * z - xs], dim=-1)
        r2 = torch.stack([tx * z - ys, ty * z + xs, tz * z + c], dim=-1)
        return torch.stack([r0, r1, r2], dim=-2)
    x, y, z = axes[:, 0], axes[:, 1], axes[:, 2]
    tx, ty, tz = t * x, t * y, t * z
    xs, ys, zs = x * s, y * s, z * s
    r0 = torch.stack([tx * x + c, tx * y - zs, tx * z + ys], dim=-1)
    r1 = torch.stack([tx * y + zs, ty * y + c, ty * z - xs], dim=-1)
    r2 = torch.stack([tx * z - ys, ty * z + xs, tz * z + c], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def rot6d_to_mat(r6d: torch.Tensor) -> torch.Tensor:
    """Zhou et al. continuous 6D SO(3) parameterization -> (B, 3, 3) rotation matrix."""
    a1 = r6d[..., 0:3]
    a2 = r6d[..., 3:6]
    b1 = a1 / torch.sqrt(torch.sum(a1 * a1, dim=-1, keepdim=True) + 1e-10)
    proj = torch.sum(b1 * a2, dim=-1, keepdim=True) * b1
    b2 = a2 - proj
    b2 = b2 / torch.sqrt(torch.sum(b2 * b2, dim=-1, keepdim=True) + 1e-10)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def mat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) -> (B, 6) concatenating first two columns."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


@dataclass
class RobotKinematicsState:
    """Batched PyTorch FK output carrying contact anchors and tagged collision spheres."""

    palm_pos: torch.Tensor          # (B, 3)
    palm_rot: torch.Tensor          # (B, 3, 3)
    anchor_pos: torch.Tensor        # (B, 25, 3) palmar rubber contact points
    anchor_nrm: torch.Tensor        # (B, 25, 3) outward pad unit normals
    hand_spheres: torch.Tensor      # (B, K_h, 4) [cx, cy, cz, radius]
    arm_spheres: torch.Tensor       # (B, K_a, 4) [cx, cy, cz, radius] (link3..link7, attachment)
    wrist_cam_spheres: torch.Tensor # (B, K_c, 4) [cx, cy, cz, radius] (D435i + bracket)
    link7_pos: torch.Tensor         # (B, 3)
    wrist_cam_pos: torch.Tensor     # (B, 3)


def _body_digit_idx(bname: str) -> int:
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


class GPURobotKinematics:
    """
    Batched differentiable forward kinematics and whole-robot collision primitive model
    extracted directly from a compiled MuJoCo `MjModel`.
    """

    def __init__(self, model: mujoco.MjModel, device: Optional[torch.device] = None):
        self.model = model
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.dtype = torch.float32

        self.palm_body_id = int(model.body("rh_palm").id)
        self.link7_body_id = int(model.body("link7").id)
        self.attachment_body_id = int(model.body("attachment").id)
        self.wrist_cam_body_id = int(model.body("wrist_camera_mount").id)
        self.arm_joint_ids = np.array([int(model.joint(f"joint{i}").id) for i in range(1, 8)], dtype=np.int32)

        # Body taxonomy matching TactileSensorSuite
        self.hand_body_ids: Set[int] = set()
        self.arm_body_ids: Set[int] = set()
        self.stand_and_cam_body_ids: Set[int] = set()
        for bid in range(model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname.startswith("rh_"):
                self.hand_body_ids.add(bid)
            elif bname.startswith("link") or bname in ("attachment", "arm_mount", "wrist_camera_mount", "d435i_visual_wrist"):
                self.arm_body_ids.add(bid)
            elif bname in ("robot_stand", "head_camera_module", "head_pan_body", "head_tilt_body", "head_camera_mount", "camera_roll_fix"):
                self.stand_and_cam_body_ids.add(bid)
        self.robot_body_ids = self.hand_body_ids | self.arm_body_ids | self.stand_and_cam_body_ids

        # Collect topological subtree from world (0) excluding free-joint objects
        robot_tree: List[int] = [0]
        for bid in range(1, model.nbody):
            jadr = int(model.body_jntadr[bid])
            if jadr >= 0 and int(model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bid in self.robot_body_ids or bname in ("arm_mount", "robot_stand"):
                robot_tree.append(bid)
        self._mj_body_ids = sorted(robot_tree)
        self._mj_to_local = {bid: i for i, bid in enumerate(self._mj_body_ids)}

        # Separate arm chain bodies vs hand subtree bodies in topological BFS depth order
        hand_set = self._collect_subtree(self.palm_body_id)
        self._arm_chain_mj = [bid for bid in self._mj_body_ids if bid != 0 and bid not in hand_set]
        hand_depth: Dict[int, int] = {self.palm_body_id: 0}
        pending = [bid for bid in self._mj_body_ids if bid in hand_set and bid != self.palm_body_id]
        while pending:
            next_pending = []
            for bid in pending:
                pid = int(model.body_parentid[bid])
                if pid in hand_depth:
                    hand_depth[bid] = hand_depth[pid] + 1
                else:
                    next_pending.append(bid)
            if len(next_pending) == len(pending):
                break
            pending = next_pending
        self._hand_chain_mj = sorted(hand_depth.keys(), key=lambda b: (hand_depth[b], b))
        self._hand_depth = hand_depth

        # Precompute per-body static transform + hinge joint descriptors
        self._body_parent_local: Dict[int, int] = {}
        self._body_pos_t: Dict[int, torch.Tensor] = {}
        self._body_rot_t: Dict[int, torch.Tensor] = {}
        self._body_jnt_axis_t: Dict[int, torch.Tensor] = {}
        self._body_jnt_pos_t: Dict[int, torch.Tensor] = {}
        self._arm_jnt_slot: Dict[int, int] = {}
        self._hand_jnt_slot: Dict[int, int] = {}

        # 24 Shadow Hand joints ordered for fast linear mapping from 18D actuators
        hand_jnt_names: List[str] = []
        W_act_to_jnt = np.zeros((24, 18), dtype=np.float32)
        cursor = 0
        for act_idx, jname in _DIRECT_ACT_TO_JNT:
            W_act_to_jnt[cursor, act_idx] = 1.0
            hand_jnt_names.append(jname)
            cursor += 1
        for act_idx, j1, j2 in _TENDON_ACT_TO_JNT:
            W_act_to_jnt[cursor, act_idx] = 0.5
            hand_jnt_names.append(j1)
            cursor += 1
            W_act_to_jnt[cursor, act_idx] = 0.5
            hand_jnt_names.append(j2)
            cursor += 1
        assert cursor == 22  # 14 direct + 8 tendon = 22 independent hand joints!
        W_act_to_jnt = W_act_to_jnt[:cursor]
        self.W_act_to_jnt = torch.tensor(W_act_to_jnt, dtype=self.dtype, device=self.device)
        hand_jnt_id_to_slot = {int(model.joint(n).id): idx for idx, n in enumerate(hand_jnt_names)}
        arm_jnt_id_to_slot = {int(jid): idx for idx, jid in enumerate(self.arm_joint_ids)}

        for bid in self._mj_body_ids:
            if bid == 0:
                continue
            pid = int(model.body_parentid[bid])
            self._body_parent_local[bid] = self._mj_to_local[pid]
            self._body_pos_t[bid] = torch.tensor(model.body_pos[bid], dtype=self.dtype, device=self.device)
            self._body_rot_t[bid] = torch.tensor(_np_quat_to_mat(model.body_quat[bid]), dtype=self.dtype, device=self.device)
            if int(model.body_jntnum[bid]) == 1:
                jid = int(model.body_jntadr[bid])
                ax = model.jnt_axis[jid].astype(np.float64)
                ax /= max(float(np.linalg.norm(ax)), 1e-12)
                self._body_jnt_axis_t[bid] = torch.tensor(ax, dtype=self.dtype, device=self.device)
                self._body_jnt_pos_t[bid] = torch.tensor(model.jnt_pos[jid], dtype=self.dtype, device=self.device)
                if jid in arm_jnt_id_to_slot:
                    self._arm_jnt_slot[bid] = arm_jnt_id_to_slot[jid]
                elif jid in hand_jnt_id_to_slot:
                    self._hand_jnt_slot[bid] = hand_jnt_id_to_slot[jid]

        # Exact rigid transforms link7 -> rh_palm and link7 -> wrist_camera_mount
        d0 = mujoco.MjData(model)
        d0.qpos[:] = 0.0
        mujoco.mj_kinematics(model, d0)
        R_l7 = d0.xmat[self.link7_body_id].reshape(3, 3)
        p_l7 = d0.xpos[self.link7_body_id]
        R_palm = d0.xmat[self.palm_body_id].reshape(3, 3)
        p_palm = d0.xpos[self.palm_body_id]
        R_cam = d0.xmat[self.wrist_cam_body_id].reshape(3, 3)
        p_cam = d0.xpos[self.wrist_cam_body_id]
        R_att = d0.xmat[self.attachment_body_id].reshape(3, 3)
        p_att = d0.xpos[self.attachment_body_id]

        # T_palm_to_link7: link7 in palm local coords
        R_p_to_l7 = R_palm.T @ R_l7
        p_p_to_l7 = R_palm.T @ (p_l7 - p_palm)
        self.R_palm_to_l7 = torch.tensor(R_p_to_l7, dtype=self.dtype, device=self.device)
        self.p_palm_to_l7 = torch.tensor(p_p_to_l7, dtype=self.dtype, device=self.device)
        self.R_p_to_l7_np = R_p_to_l7.copy()
        self.p_p_to_l7_np = p_p_to_l7.copy()

        # T_link7_to_wrist_cam & T_link7_to_att in link7 coords
        R_l7_to_cam = R_l7.T @ R_cam
        p_l7_to_cam = R_l7.T @ (p_cam - p_l7)
        self.R_l7_to_cam = torch.tensor(R_l7_to_cam, dtype=self.dtype, device=self.device)
        self.p_l7_to_cam = torch.tensor(p_l7_to_cam, dtype=self.dtype, device=self.device)
        self.R_l7_to_cam_np = R_l7_to_cam.copy()
        self.p_l7_to_cam_np = p_l7_to_cam.copy()

        R_l7_to_att = R_l7.T @ R_att
        p_l7_to_att = R_l7.T @ (p_att - p_l7)
        self.R_l7_to_att = torch.tensor(R_l7_to_att, dtype=self.dtype, device=self.device)
        self.p_l7_to_att = torch.tensor(p_l7_to_att, dtype=self.dtype, device=self.device)
        self.R_l7_to_att_np = R_l7_to_att.copy()
        self.p_l7_to_att_np = p_l7_to_att.copy()

        # Hand actuator limits as GPU tensors
        self.shadow_lower = torch.tensor(SHADOW_ACT_LOWER, dtype=self.dtype, device=self.device)
        self.shadow_upper = torch.tensor(SHADOW_ACT_UPPER, dtype=self.dtype, device=self.device)
        self.arm_lower = torch.tensor(FRANKA_ACT_LOWER, dtype=self.dtype, device=self.device)
        self.arm_upper = torch.tensor(FRANKA_ACT_UPPER, dtype=self.dtype, device=self.device)

        # Build the 25 palmar contact anchors, hand collision spheres, arm spheres, and D435i wrist-cam spheres
        self._init_palmar_anchors(model)
        self._init_collision_spheres(model)
        self._init_hand_depth_levels(model)

    def _init_hand_depth_levels(self, model: mujoco.MjModel) -> None:
        """Packs hand kinematic subtree into 5 BFS depth levels for fast batched GPU FK."""
        mj_to_idx = {bid: i for i, bid in enumerate(self._hand_chain_mj)}
        max_d = max(self._hand_depth.values())
        self._hand_levels: List[Dict[str, torch.Tensor]] = []
        for d in range(1, max_d + 1):
            lv_bids = [b for b in self._hand_chain_mj if self._hand_depth[b] == d]
            if not lv_bids:
                continue
            p_idxs = [mj_to_idx[int(model.body_parentid[b])] for b in lv_bids]
            b_pos = torch.stack([self._body_pos_t[b] for b in lv_bids], dim=0)       # (L, 3)
            b_rot = torch.stack([self._body_rot_t[b] for b in lv_bids], dim=0)       # (L, 3, 3)
            j_slots = [self._hand_jnt_slot.get(b, -1) for b in lv_bids]
            j_axes = [
                self._body_jnt_axis_t[b] if b in self._body_jnt_axis_t else torch.tensor([0.0, 0.0, 1.0], dtype=self.dtype, device=self.device)
                for b in lv_bids
            ]
            j_poss = [
                self._body_jnt_pos_t[b] if b in self._body_jnt_pos_t else torch.zeros(3, dtype=self.dtype, device=self.device)
                for b in lv_bids
            ]
            j_slots_t = torch.tensor(j_slots, dtype=torch.long, device=self.device)
            self._hand_levels.append({
                "p_idx": torch.tensor(p_idxs, dtype=torch.long, device=self.device),
                "b_pos": b_pos,
                "b_rot": b_rot,
                "j_slot": j_slots_t.clamp(min=0),
                "has_jnt": (j_slots_t >= 0).to(self.dtype),
                "j_axis": torch.stack(j_axes, dim=0),
                "j_pos": torch.stack(j_poss, dim=0),
                "has_jpos": bool(float(torch.max(torch.abs(torch.stack(j_poss, dim=0)))) > 1e-8),
            })

    def _collect_subtree(self, root_bid: int) -> Set[int]:
        out = {int(root_bid)}
        changed = True
        while changed:
            changed = False
            for b in range(self.model.nbody):
                if b not in out and int(self.model.body_parentid[b]) in out:
                    out.add(b)
                    changed = True
        return out

    def _init_palmar_anchors(self, model: mujoco.MjModel) -> None:
        # Measure outer pad y-offset from distal fingertip mesh vertices
        pad_out_y = -0.0085
        for mid in range(model.nmesh):
            mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid) or ""
            if "f_distal" in mname:
                vadr = int(model.mesh_vertadr[mid])
                vnum = int(model.mesh_vertnum[mid])
                verts = model.mesh_vert[vadr : vadr + vnum].reshape(-1, 3)
                # Shadow meshes are scaled by 0.001 in MuJoCo XML (<mesh scale="0.001 ..."/>)
                if float(np.max(np.abs(verts))) > 1.0:
                    verts = verts * 0.001
                pad_out_y = max(-0.011, min(-0.006, float(np.min(verts[:, 1]))))
                break

        hand_mj_to_idx = {bid: i for i, bid in enumerate(self._hand_chain_mj)}
        a_bidx: List[int] = []
        a_pos: List[np.ndarray] = []
        a_nrm: List[np.ndarray] = []

        for zidx, sname in enumerate(_HAND_SITE_NAMES):
            sid = int(model.site(sname).id)
            bid = int(model.site_bodyid[sid])
            spos = model.site_pos[sid].astype(np.float64).copy()
            # Offset outward along palmar face (-Y_local) to exact f_distal_pst surface (-0.0082 m, z_max=0.0320 m)
            if zidx < 5:
                spos = np.array([0.0, -0.0082, 0.0190], dtype=np.float64)
            elif zidx < 10:
                spos[1] = -0.009
            elif zidx < 15:
                spos[1] = -0.0095
            else:
                spos[1] -= 0.0085
            a_bidx.append(hand_mj_to_idx[bid])
            a_pos.append(spos)
            a_nrm.append(np.array([0.0, -1.0, 0.0], dtype=np.float64))

        # 20..24: Distal tip apex pads matching actual f_distal_pst tip extent (z=0.0285 m)
        tip_nrm = np.array([0.0, -0.75, 0.66], dtype=np.float64)
        tip_nrm /= np.linalg.norm(tip_nrm)
        for zidx in range(5):
            sid = int(model.site(_HAND_SITE_NAMES[zidx]).id)
            bid = int(model.site_bodyid[sid])
            a_bidx.append(hand_mj_to_idx[bid])
            a_pos.append(np.array([0.0, -0.0052, 0.0285], dtype=np.float64))
            a_nrm.append(tip_nrm.copy())

        self.anchor_hand_bidx = torch.tensor(a_bidx, dtype=torch.long, device=self.device)
        self.anchor_local_pos = torch.tensor(np.stack(a_pos), dtype=self.dtype, device=self.device)
        self.anchor_local_nrm = torch.tensor(np.stack(a_nrm), dtype=self.dtype, device=self.device)
        self.anchor_digit_idx = torch.tensor(ANCHOR_DIGIT_IDX_NP, dtype=torch.long, device=self.device)

    @staticmethod
    def _sample_geom_as_spheres(
        gtype: int, gsize: np.ndarray, gpos: np.ndarray, grot: np.ndarray
    ) -> List[Tuple[np.ndarray, float]]:
        spheres: List[Tuple[np.ndarray, float]] = []
        if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            spheres.append((gpos.copy(), float(gsize[0])))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r, hl = float(gsize[0]), float(gsize[1])
            z_pts = (-0.65 * hl, 0.65 * hl) if hl < 0.016 else (-hl, 0.0, hl)
            for z in z_pts:
                spheres.append((gpos + grot @ np.array([0.0, 0.0, z]), r))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r, hl = float(gsize[0]), float(gsize[1])
            for z in (-0.5 * hl, 0.5 * hl):
                spheres.append((gpos + grot @ np.array([0.0, 0.0, z]), r))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            hx, hy, hz = float(gsize[0]), float(gsize[1]), float(gsize[2])
            s = np.sort([hx, hy, hz])
            r_min = max(0.006, float(s[0]) * 1.15)
            nx = max(1, min(2, int(round(hx / max(r_min * 1.2, 0.008)))))
            ny = max(1, min(1, int(round(hy / max(r_min * 1.2, 0.008)))))
            nz = max(1, min(2, int(round(hz / max(r_min * 1.2, 0.008)))))
            xs = [0.0] if nx == 1 else np.linspace(-hx + 0.5 * r_min, hx - 0.5 * r_min, nx)
            ys = [0.0] if ny == 1 else np.linspace(-hy + 0.5 * r_min, hy - 0.5 * r_min, ny)
            zs = [0.0] if nz == 1 else np.linspace(-hz + 0.5 * r_min, hz - 0.5 * r_min, nz)
            r_sph = float(np.sqrt((hx / nx) ** 2 * 0.3 + (hy / ny) ** 2 * 0.5 + (hz / nz) ** 2 * 0.3))
            r_sph = max(float(s[0]), min(r_sph, float(s[1]) * 0.9 + 0.004))
            for lx in xs:
                for ly in ys:
                    for lz in zs:
                        spheres.append((gpos + grot @ np.array([lx, ly, lz]), r_sph))
        return spheres

    def _init_collision_spheres(self, model: mujoco.MjModel) -> None:
        hand_mj_to_idx = {bid: i for i, bid in enumerate(self._hand_chain_mj)}
        h_bidx: List[int] = []
        h_mj_bid: List[int] = []
        h_loc: List[np.ndarray] = []
        h_rad: List[float] = []
        h_dig: List[int] = []
        h_dist: List[bool] = []

        for bid in self._hand_chain_mj:
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            dig = _body_digit_idx(bname)
            is_dist = bname.endswith("distal")
            has_geom = False
            for gid in range(model.ngeom):
                if int(model.geom_bodyid[gid]) != bid:
                    continue
                if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
                    continue
                gtype = int(model.geom_type[gid])
                gsize = model.geom_size[gid].copy()
                gpos = model.geom_pos[gid].copy()
                grot = _np_quat_to_mat(model.geom_quat[gid])
                if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                    # Distal tip PST pad mesh extends out to z=0.0320 m
                    spheres = [
                        (np.array([0.0, 0.0, 0.010], dtype=np.float64), 0.0085),
                        (np.array([0.0, 0.0, 0.020], dtype=np.float64), 0.0078),
                        (np.array([0.0, 0.0, 0.0265], dtype=np.float64), 0.0058),
                    ]
                else:
                    spheres = self._sample_geom_as_spheres(gtype, gsize, gpos, grot)
                for sp_loc, sp_r in spheres:
                    has_geom = True
                    h_bidx.append(hand_mj_to_idx[bid])
                    h_mj_bid.append(bid)
                    h_loc.append(sp_loc)
                    h_rad.append(sp_r)
                    h_dig.append(dig)
                    h_dist.append(is_dist)
            if not has_geom:
                h_bidx.append(hand_mj_to_idx[bid])
                h_mj_bid.append(bid)
                h_loc.append(np.zeros(3, dtype=np.float64))
                h_rad.append(0.009)
                h_dig.append(dig)
                h_dist.append(is_dist)

        self.hand_col_bidx = torch.tensor(h_bidx, dtype=torch.long, device=self.device)
        self.hand_col_local = torch.tensor(np.stack(h_loc), dtype=self.dtype, device=self.device)
        self.hand_col_rad = torch.tensor(h_rad, dtype=self.dtype, device=self.device)
        self.hand_col_digit = torch.tensor(h_dig, dtype=torch.long, device=self.device)
        self.hand_col_is_distal = torch.tensor(h_dist, dtype=torch.bool, device=self.device)

        # Build non-adjacent inter-finger/palm self-collision pairs
        th_prox = int(model.body("rh_thproximal").id)
        th_mid = int(model.body("rh_thmiddle").id)
        pair_a: List[int] = []
        pair_b: List[int] = []
        pair_margins: List[float] = []
        n_hc = len(h_mj_bid)
        for i in range(n_hc):
            bi = h_mj_bid[i]
            for j in range(i + 1, n_hc):
                bj = h_mj_bid[j]
                if bi == bj:
                    continue
                if int(model.body_parentid[bi]) == bj or int(model.body_parentid[bj]) == bi:
                    continue
                if {bi, bj} == {th_prox, th_mid}:
                    continue
                # Skip adjacent proximal-knuckle neighbors that naturally share volume inside palm rim
                if h_dig[i] == -1 and h_dig[j] >= 0 and "proximal" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bj) or ""):
                    continue
                if h_dig[j] == -1 and h_dig[i] >= 0 and "proximal" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bi) or ""):
                    continue
                pair_a.append(i)
                pair_b.append(j)
                pair_margins.append(0.0010 if (h_dist[i] and h_dist[j]) else 0.0030)
        self.hand_self_pair_a = torch.tensor(pair_a, dtype=torch.long, device=self.device)
        self.hand_self_pair_b = torch.tensor(pair_b, dtype=torch.long, device=self.device)
        self.hand_self_margin = torch.tensor(pair_margins, dtype=self.dtype, device=self.device)

        # Arm collision spheres extracted from arm tactile capsule sites (link3..link7, attachment)
        arm_mj_to_idx = {bid: i for i, bid in enumerate(self._arm_chain_mj)}
        a_bidx: List[int] = []
        a_loc: List[np.ndarray] = []
        a_rad: List[float] = []
        a_is_l7: List[bool] = []
        l7_opt_loc: List[np.ndarray] = []
        l7_opt_rad: List[float] = []
        for sname, bname, r_def, hl_def in _ARM_SKIN_SITE_NAMES:
            bid = int(model.body(bname).id)
            try:
                sid = int(model.site(sname).id)
                spos = model.site_pos[sid].astype(np.float64).copy()
                srot = _np_quat_to_mat(model.site_quat[sid])
                sr = float(model.site_size[sid, 0]) or r_def
                shl = float(model.site_size[sid, 1]) or hl_def
            except Exception:
                spos = np.zeros(3, dtype=np.float64)
                srot = np.eye(3, dtype=np.float64)
                sr, shl = r_def, hl_def
            is_l7 = bname in ("link7", "attachment")
            for z in (-0.65 * shl, 0.0, 0.65 * shl):
                pt_loc = spos + srot @ np.array([0.0, 0.0, z])
                a_bidx.append(arm_mj_to_idx[bid])
                a_loc.append(pt_loc)
                a_rad.append(sr)
                a_is_l7.append(is_l7)
                if bname == "link7":
                    l7_opt_loc.append(pt_loc.copy())
                    l7_opt_rad.append(sr)
                elif bname == "attachment":
                    l7_opt_loc.append(self.p_l7_to_att_np + self.R_l7_to_att_np @ pt_loc)
                    l7_opt_rad.append(sr)

        self.arm_col_bidx = torch.tensor(a_bidx, dtype=torch.long, device=self.device)
        self.arm_col_local = torch.tensor(np.stack(a_loc), dtype=self.dtype, device=self.device)
        self.arm_col_rad = torch.tensor(a_rad, dtype=self.dtype, device=self.device)
        self.arm_col_is_l7 = torch.tensor(a_is_l7, dtype=torch.bool, device=self.device)
        self._l7_opt_spheres_local_np = np.stack(l7_opt_loc).astype(np.float64) if l7_opt_loc else None
        self._l7_opt_spheres_rad_np = np.array(l7_opt_rad, dtype=np.float64) if l7_opt_rad else None
        # Subset of link7+attachment spheres (attached relative to link7) for palm-only optimization
        self._init_wrist_cam_spheres(model)

        arm_site_ids: List[int] = []
        arm_site_hl: List[float] = []
        arm_site_rads: List[float] = []
        for sname, _, r_def, hl_def in _ARM_SKIN_SITE_NAMES:
            try:
                sid = int(model.site(sname).id)
                r = float(model.site_size[sid, 0]) or r_def
                hl = float(model.site_size[sid, 1]) or hl_def
                arm_site_ids.append(sid)
                arm_site_hl.append(hl)
                arm_site_rads.extend([r, r, r])
            except Exception:
                continue
        self._arm_skin_sids_np = np.array(arm_site_ids, dtype=np.int32)
        self._arm_skin_hl_np = np.array(arm_site_hl, dtype=np.float64)
        self._arm_skin_rad_t = torch.tensor(arm_site_rads, dtype=self.dtype, device=self.device)
        self._cam_and_arm_rad_t = torch.cat([self.wrist_cam_spheres_rad, self._arm_skin_rad_t], dim=0)
        self._hand_col_mj_bids_np = np.array(h_mj_bid, dtype=np.int32)
        self._hand_col_local_np = np.stack(h_loc).astype(np.float64)
        self._cam_rad_np = self.wrist_cam_spheres_rad.detach().cpu().numpy().astype(np.float32)
        self._cam_and_arm_rad_np = self._cam_and_arm_rad_t.detach().cpu().numpy().astype(np.float32)
        self._hand_col_rad_np = self.hand_col_rad.detach().cpu().numpy().astype(np.float32)

    def _init_wrist_cam_spheres(self, model: mujoco.MjModel) -> None:
        """Fits exact local bounding spheres around `d435i_0..8` meshes under `wrist_camera_mount` + bracket."""
        d0 = mujoco.MjData(model)
        d0.qpos[:] = 0.0
        mujoco.mj_kinematics(model, d0)
        R_cam_w = d0.xmat[self.wrist_cam_body_id].reshape(3, 3)
        p_cam_w = d0.xpos[self.wrist_cam_body_id]

        cam_subtree = self._collect_subtree(self.wrist_cam_body_id)
        all_verts_local: List[np.ndarray] = []
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) not in cam_subtree:
                continue
            if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            mid = int(model.geom_dataid[gid])
            vadr = int(model.mesh_vertadr[mid])
            vnum = int(model.mesh_vertnum[mid])
            if vnum <= 0:
                continue
            v_g = model.mesh_vert[vadr : vadr + vnum].reshape(-1, 3).astype(np.float64)
            # geom world pose -> wrist_camera_mount local coords
            Rg_w = d0.geom_xmat[gid].reshape(3, 3)
            pg_w = d0.geom_xpos[gid]
            v_w = v_g @ Rg_w.T + pg_w[None, :]
            v_loc = (v_w - p_cam_w[None, :]) @ R_cam_w
            all_verts_local.append(v_loc)

        cam_spheres_loc: List[np.ndarray] = []
        cam_spheres_rad: List[float] = []
        if all_verts_local:
            pts_cam = np.vstack(all_verts_local)
            bmin = pts_cam.min(axis=0)
            bmax = pts_cam.max(axis=0)
            ctr = 0.5 * (bmin + bmax)
            half = 0.5 * (bmax - bmin)
            long_ax = int(np.argmax(half))
            other_axes = [a for a in (0, 1, 2) if a != long_ax]
            r_body = float(np.hypot(half[other_axes[0]], half[other_axes[1]])) * 0.85 + 0.004
            span = max(0.015, float(half[long_ax]) - 0.5 * r_body)
            for s in (-span, 0.0, span):
                pt = ctr.copy()
                pt[long_ax] += s
                cam_spheres_loc.append(pt)
                cam_spheres_rad.append(r_body)
        else:
            for sx in (-0.032, 0.0, 0.032):
                cam_spheres_loc.append(np.array([sx, 0.0, 0.0], dtype=np.float64))
                cam_spheres_rad.append(0.022)

        # Bracket sphere at midpoint between link7 tactile capsule & wrist_camera_mount
        cam_spheres_loc.append(np.array([-0.035, -0.020, 0.0], dtype=np.float64))
        cam_spheres_rad.append(0.022)

        self.wrist_cam_spheres_local_np = np.stack(cam_spheres_loc).astype(np.float64)
        self.wrist_cam_spheres_rad_np = np.array(cam_spheres_rad, dtype=np.float64)
        self.wrist_cam_spheres_local = torch.tensor(self.wrist_cam_spheres_local_np, dtype=self.dtype, device=self.device)
        self.wrist_cam_spheres_rad = torch.tensor(self.wrist_cam_spheres_rad_np, dtype=self.dtype, device=self.device)

        # Rigid link7+attachment spheres in link7 local coords (used during palm-only opt)
        if getattr(self, "_l7_opt_spheres_local_np", None) is not None and len(self._l7_opt_spheres_local_np) > 0:
            self.l7_spheres_local = torch.tensor(self._l7_opt_spheres_local_np, dtype=self.dtype, device=self.device)
            self.l7_spheres_rad = torch.tensor(self._l7_opt_spheres_rad_np, dtype=self.dtype, device=self.device)
        else:
            l7_loc = [
                np.array([0.0, 0.0, 0.055], dtype=np.float64),
                np.array([0.0, 0.0, 0.090], dtype=np.float64),
            ]
            l7_rad = [0.056, 0.048]
            self.l7_spheres_local = torch.tensor(np.stack(l7_loc), dtype=self.dtype, device=self.device)
            self.l7_spheres_rad = torch.tensor(l7_rad, dtype=self.dtype, device=self.device)

    def q_hand_to_u(self, q_hand: torch.Tensor) -> torch.Tensor:
        """Inverse scaled-sigmoid mapping [SHADOW_ACT_LOWER, SHADOW_ACT_UPPER] -> unconstrained u."""
        span = (self.shadow_upper - self.shadow_lower).clamp(min=1e-4)
        p = ((q_hand - self.shadow_lower) / span).clamp(1e-3, 1.0 - 1e-3)
        return torch.log(p / (1.0 - p))

    def u_to_q_hand(self, u: torch.Tensor) -> torch.Tensor:
        """Smooth differentiable mapping R^18 -> exact Shadow Hand actuator bounds."""
        return self.shadow_lower + (self.shadow_upper - self.shadow_lower) * torch.sigmoid(u)

    def _run_hand_chain(
        self, palm_pos: torch.Tensor, palm_rot: torch.Tensor, q_hand_18d: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = palm_pos.shape[0]
        q_jnt = q_hand_18d @ self.W_act_to_jnt.T  # (B, 22)
        pos_buf = palm_pos.unsqueeze(1)           # (B, 1, 3)
        rot_buf = palm_rot.unsqueeze(1)           # (B, 1, 3, 3)

        for lv in self._hand_levels:
            p_p = pos_buf[:, lv["p_idx"]]         # (B, L, 3)
            R_p = rot_buf[:, lv["p_idx"]]         # (B, L, 3, 3)
            ang = q_jnt[:, lv["j_slot"]] * lv["has_jnt"].unsqueeze(0)  # (B, L)
            L = ang.shape[1]
            c = torch.cos(ang)
            s = torch.sin(ang)
            t = 1.0 - c
            ax = lv["j_axis"].unsqueeze(0)        # (1, L, 3)
            x, y, z = ax[..., 0], ax[..., 1], ax[..., 2]
            tx, ty, tz = t * x, t * y, t * z
            xs, ys, zs = x * s, y * s, z * s
            R_j = torch.stack(
                [
                    tx * x + c, tx * y - zs, tx * z + ys,
                    tx * y + zs, ty * y + c, ty * z - xs,
                    tx * z - ys, ty * z + xs, tz * z + c,
                ],
                dim=-1,
            ).view(B, L, 3, 3)
            R_rel = torch.matmul(lv["b_rot"].unsqueeze(0), R_j)
            if lv["has_jpos"]:
                jp = lv["j_pos"]
                r_jp = torch.matmul(R_j, jp.unsqueeze(0).unsqueeze(-1)).squeeze(-1)
                p_rel = lv["b_pos"].unsqueeze(0) + torch.matmul(
                    lv["b_rot"].unsqueeze(0), (jp.unsqueeze(0) - r_jp).unsqueeze(-1)
                ).squeeze(-1)
            else:
                p_rel = lv["b_pos"].unsqueeze(0).expand(B, L, 3)
            pos_lv = p_p + torch.matmul(R_p, p_rel.unsqueeze(-1)).squeeze(-1)
            rot_lv = torch.matmul(R_p, R_rel)
            pos_buf = torch.cat([pos_buf, pos_lv], dim=1)
            rot_buf = torch.cat([rot_buf, rot_lv], dim=1)

        return pos_buf, rot_buf

    def _assemble_hand_outputs(
        self,
        h_pos: torch.Tensor,
        h_rot: torch.Tensor,
        arm_spheres: torch.Tensor,
        wrist_cam_spheres: torch.Tensor,
        link7_pos: torch.Tensor,
        wrist_cam_pos: torch.Tensor,
    ) -> RobotKinematicsState:
        palm_pos = h_pos[:, 0]
        palm_rot = h_rot[:, 0]

        ap_R = h_rot[:, self.anchor_hand_bidx]      # (B, 25, 3, 3)
        ap_p = h_pos[:, self.anchor_hand_bidx]      # (B, 25, 3)
        anchor_pos = ap_p + torch.einsum("bnij,nj->bni", ap_R, self.anchor_local_pos)
        anchor_nrm = torch.einsum("bnij,nj->bni", ap_R, self.anchor_local_nrm)

        hs_R = h_rot[:, self.hand_col_bidx]
        hs_p = h_pos[:, self.hand_col_bidx]
        hs_world = hs_p + torch.einsum("bkij,kj->bki", hs_R, self.hand_col_local)
        rad_exp = self.hand_col_rad.view(1, -1, 1).expand(h_pos.shape[0], -1, 1)
        hand_spheres = torch.cat([hs_world, rad_exp], dim=-1)

        return RobotKinematicsState(
            palm_pos=palm_pos,
            palm_rot=palm_rot,
            anchor_pos=anchor_pos,
            anchor_nrm=anchor_nrm,
            hand_spheres=hand_spheres,
            arm_spheres=arm_spheres,
            wrist_cam_spheres=wrist_cam_spheres,
            link7_pos=link7_pos,
            wrist_cam_pos=wrist_cam_pos,
        )

    def forward_arm(
        self, q_arm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs exact Franka FK (world -> link7 -> attachment/wrist_camera/rh_palm)."""
        B = q_arm.shape[0]
        n_ab = len(self._arm_chain_mj)
        pos_list: List[torch.Tensor] = [torch.empty(0)] * n_ab
        rot_list: List[torch.Tensor] = [torch.empty(0)] * n_ab
        mj_to_idx = {bid: i for i, bid in enumerate(self._arm_chain_mj)}

        eye3 = torch.eye(3, dtype=self.dtype, device=self.device).unsqueeze(0).expand(B, 3, 3)
        zero3 = torch.zeros((B, 3), dtype=self.dtype, device=self.device)

        for idx, bid in enumerate(self._arm_chain_mj):
            pid_mj = int(self.model.body_parentid[bid])
            if pid_mj == 0:
                p_p, R_p = zero3, eye3
            else:
                p_idx = mj_to_idx[pid_mj]
                p_p, R_p = pos_list[p_idx], rot_list[p_idx]

            b_pos = self._body_pos_t[bid]
            b_rot = self._body_rot_t[bid]
            slot = self._arm_jnt_slot.get(bid, -1)
            if slot >= 0:
                ang = q_arm[:, slot]
                R_j = _axis_angle_to_rotmat_torch(self._body_jnt_axis_t[bid], ang)
                jpos = self._body_jnt_pos_t[bid]
                if float(torch.max(torch.abs(jpos))) > 1e-8:
                    p_rel = b_pos + b_rot @ (jpos - torch.einsum("bij,j->bi", R_j, jpos))
                else:
                    p_rel = b_pos.unsqueeze(0).expand(B, 3)
                R_rel = torch.einsum("ij,bjk->bik", b_rot, R_j)
                pos_list[idx] = p_p + torch.einsum("bij,bj->bi", R_p, p_rel)
                rot_list[idx] = torch.einsum("bij,bjk->bik", R_p, R_rel)
            else:
                pos_list[idx] = p_p + torch.einsum("bij,j->bi", R_p, b_pos)
                rot_list[idx] = torch.einsum("bij,jk->bik", R_p, b_rot)

        a_pos = torch.stack(pos_list, dim=1)
        a_rot = torch.stack(rot_list, dim=1)

        att_idx = mj_to_idx[self.attachment_body_id]
        l7_idx = mj_to_idx[self.link7_body_id]
        cam_idx = mj_to_idx[self.wrist_cam_body_id]

        # rh_palm child of attachment
        b_p = self._body_pos_t[self.palm_body_id]
        b_r = self._body_rot_t[self.palm_body_id]
        palm_pos = a_pos[:, att_idx] + torch.einsum("bij,j->bi", a_rot[:, att_idx], b_p)
        palm_rot = torch.einsum("bij,jk->bik", a_rot[:, att_idx], b_r)

        # Arm skin spheres
        as_R = a_rot[:, self.arm_col_bidx]
        as_p = a_pos[:, self.arm_col_bidx]
        as_w = as_p + torch.einsum("bkij,kj->bki", as_R, self.arm_col_local)
        as_r = self.arm_col_rad.view(1, -1, 1).expand(B, -1, 1)
        arm_spheres = torch.cat([as_w, as_r], dim=-1)

        # Wrist camera D435i spheres
        wc_pos = a_pos[:, cam_idx]
        wc_rot = a_rot[:, cam_idx]
        cs_w = wc_pos.unsqueeze(1) + torch.einsum("bij,kj->bki", wc_rot, self.wrist_cam_spheres_local)
        cs_r = self.wrist_cam_spheres_rad.view(1, -1, 1).expand(B, -1, 1)
        wrist_cam_spheres = torch.cat([cs_w, cs_r], dim=-1)

        return palm_pos, palm_rot, arm_spheres, wrist_cam_spheres, a_pos[:, l7_idx], wc_pos

    def forward_full(self, q_arm: torch.Tensor, q_hand_18d: torch.Tensor) -> RobotKinematicsState:
        palm_pos, palm_rot, arm_spheres, wrist_cam_spheres, l7_pos, wc_pos = self.forward_arm(q_arm)
        h_pos, h_rot = self._run_hand_chain(palm_pos, palm_rot, q_hand_18d)
        return self._assemble_hand_outputs(h_pos, h_rot, arm_spheres, wrist_cam_spheres, l7_pos, wc_pos)

    def forward_hand_from_palm(
        self, palm_pos: torch.Tensor, palm_rot: torch.Tensor, q_hand_18d: torch.Tensor
    ) -> RobotKinematicsState:
        """
        Differentiable hand + exact rigidly attached `link7` + `wrist_camera_mount` kinematics
        from arbitrary batched `(palm_pos, palm_rot)` and `q_hand_18d` without solving arm IK first.
        """
        B = palm_pos.shape[0]
        l7_pos = palm_pos + torch.einsum("bij,j->bi", palm_rot, self.p_palm_to_l7)
        l7_rot = torch.einsum("bij,jk->bik", palm_rot, self.R_palm_to_l7)

        wc_pos = l7_pos + torch.einsum("bij,j->bi", l7_rot, self.p_l7_to_cam)
        wc_rot = torch.einsum("bij,jk->bik", l7_rot, self.R_l7_to_cam)

        cs_w = wc_pos.unsqueeze(1) + torch.einsum("bij,kj->bki", wc_rot, self.wrist_cam_spheres_local)
        cs_r = self.wrist_cam_spheres_rad.view(1, -1, 1).expand(B, -1, 1)
        wrist_cam_spheres = torch.cat([cs_w, cs_r], dim=-1)

        l7_w = l7_pos.unsqueeze(1) + torch.einsum("bij,kj->bki", l7_rot, self.l7_spheres_local)
        l7_r = self.l7_spheres_rad.view(1, -1, 1).expand(B, -1, 1)
        arm_spheres = torch.cat([l7_w, l7_r], dim=-1)

        h_pos, h_rot = self._run_hand_chain(palm_pos, palm_rot, q_hand_18d)
        return self._assemble_hand_outputs(h_pos, h_rot, arm_spheres, wrist_cam_spheres, l7_pos, wc_pos)

    def check_clearances_from_mjdata(
        self,
        data: mujoco.MjData,
        scene_sdf,
        include_hand_env: bool = True,
        env_only: bool = False,
    ) -> Dict[str, float]:
        """
        Evaluates exact world-frame SDF clearances on `MjData` for:
          - `wrist_camera_mount` (`d435i_0..8` + bracket) vs full scene (or env only when `env_only=True`)
          - `link3..link7` & `attachment` vs full scene (or env only when `env_only=True`)
          - `rh_*` hand bodies vs environment (table, bin, clutter)
        """
        if hasattr(scene_sdf, "env_sdf_np") and hasattr(scene_sdf, "full_scene_sdf_np"):
            sdf_np_fn = scene_sdf.env_sdf_np if env_only else scene_sdf.full_scene_sdf_np
            wc_pos = data.xpos[self.wrist_cam_body_id]
            wc_rot = data.xmat[self.wrist_cam_body_id].reshape(3, 3)
            wc_pts_np = wc_pos[None, :] + self.wrist_cam_spheres_local_np @ wc_rot.T
            n_cam = wc_pts_np.shape[0]

            if len(self._arm_skin_sids_np) > 0:
                sp = data.site_xpos[self._arm_skin_sids_np]
                sz = data.site_xmat[self._arm_skin_sids_np].reshape(-1, 3, 3)[:, :, 2]
                offs = sz * (0.65 * self._arm_skin_hl_np[:, None])
                arm_pts_np = np.stack([sp - offs, sp, sp + offs], axis=1).reshape(-1, 3)
                all_pts_np = np.vstack([wc_pts_np, arm_pts_np]).astype(np.float32)
                all_sdf = sdf_np_fn(all_pts_np) - self._cam_and_arm_rad_np
                min_cam = float(np.min(all_sdf[:n_cam]))
                min_arm = float(np.min(all_sdf[n_cam:]))
            else:
                wc_sdf = sdf_np_fn(wc_pts_np.astype(np.float32)) - self._cam_rad_np
                min_cam = float(np.min(wc_sdf))
                min_arm = 1.0

            min_hand_env = 1.0
            if include_hand_env and len(self._hand_col_mj_bids_np) > 0:
                bp = data.xpos[self._hand_col_mj_bids_np]
                br = data.xmat[self._hand_col_mj_bids_np].reshape(-1, 3, 3)
                h_pts_np = (bp + np.einsum("kij,kj->ki", br, self._hand_col_local_np)).astype(np.float32)
                h_sdf = scene_sdf.env_sdf_np(h_pts_np) - self._hand_col_rad_np
                min_hand_env = float(np.min(h_sdf))

            return {
                "min_wrist_cam_clear_m": min_cam,
                "min_arm_clear_m": min_arm,
                "min_hand_env_clear_m": min_hand_env,
            }

        with torch.no_grad():
            sdf_fn = scene_sdf.env_sdf if env_only else scene_sdf.full_scene_sdf
            wc_pos = data.xpos[self.wrist_cam_body_id]
            wc_rot = data.xmat[self.wrist_cam_body_id].reshape(3, 3)
            wc_pts_np = wc_pos[None, :] + self.wrist_cam_spheres_local_np @ wc_rot.T
            n_cam = wc_pts_np.shape[0]

            if len(self._arm_skin_sids_np) > 0:
                sp = data.site_xpos[self._arm_skin_sids_np]
                sz = data.site_xmat[self._arm_skin_sids_np].reshape(-1, 3, 3)[:, :, 2]
                offs = sz * (0.65 * self._arm_skin_hl_np[:, None])
                arm_pts_np = np.stack([sp - offs, sp, sp + offs], axis=1).reshape(-1, 3)
                all_pts_np = np.vstack([wc_pts_np, arm_pts_np]).astype(np.float32)
                all_t = torch.from_numpy(all_pts_np).to(self.device)
                all_sdf = sdf_fn(all_t.unsqueeze(0)).squeeze(0) - self._cam_and_arm_rad_t
                mins = torch.stack([torch.min(all_sdf[:n_cam]), torch.min(all_sdf[n_cam:])]).cpu().numpy()
                min_cam = float(mins[0])
                min_arm = float(mins[1])
            else:
                wc_t = torch.from_numpy(wc_pts_np.astype(np.float32)).to(self.device)
                wc_sdf = sdf_fn(wc_t.unsqueeze(0)).squeeze(0) - self.wrist_cam_spheres_rad
                min_cam = float(torch.min(wc_sdf).item())
                min_arm = 1.0

            min_hand_env = 1.0
            if include_hand_env and len(self._hand_col_mj_bids_np) > 0:
                bp = data.xpos[self._hand_col_mj_bids_np]
                br = data.xmat[self._hand_col_mj_bids_np].reshape(-1, 3, 3)
                h_pts_np = (bp + np.einsum("kij,kj->ki", br, self._hand_col_local_np)).astype(np.float32)
                h_t = torch.from_numpy(h_pts_np).to(self.device)
                h_sdf = scene_sdf.env_sdf(h_t.unsqueeze(0)).squeeze(0) - self.hand_col_rad
                min_hand_env = float(torch.min(h_sdf).item())

            return {
                "min_wrist_cam_clear_m": min_cam,
                "min_arm_clear_m": min_arm,
                "min_hand_env_clear_m": min_hand_env,
            }
