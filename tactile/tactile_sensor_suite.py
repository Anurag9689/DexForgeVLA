"""
Canonical 28-Zone Tactile Sensor Suite, Gravity-Free External Hand Wrench,
7D Arm Joint Torque Extractor, Hierarchical Self-Collision Detector, and
Real-Time TactileSafetyShield for Franka Emika Panda + Shadow Dexterous Hand.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import mujoco
import numpy as np

from teleop import (
    FRANKA_ACT_LOWER,
    FRANKA_ACT_UPPER,
    SHADOW_ACT_LOWER,
    SHADOW_ACT_UPPER,
)

def contact_side_body(model: mujoco.MjModel, con: Any, side: int) -> int:
    """Resolves the MuJoCo body ID for contact side 0 or 1 across both rigid geoms and <flexcomp> flexes."""
    g = int(con.geom[side])
    if 0 <= g < int(model.ngeom):
        return int(model.geom_bodyid[g])
    if int(model.nflex) > 0:
        f = int(con.flex[side])
        if 0 <= f < int(model.nflex):
            va = int(model.flex_vertadr[f])
            vn = int(model.flex_vertnum[f])
            v = int(con.vert[side])
            if 0 <= v < vn:
                return int(model.flex_vertbodyid[va + v])
            e = int(con.elem[side])
            if e >= 0:
                ea = int(model.flex_elemdataadr[f]) + e * (int(model.flex_dim[f]) + 1)
                if 0 <= ea < len(model.flex_elem):
                    vl = int(model.flex_elem[ea])
                    if 0 <= vl < vn:
                        return int(model.flex_vertbodyid[va + vl])
    return 0


# Canonical 28 tactile zones matching franka_shadow_scene.xml <sensor> ordering:
# (sensor_name, site_name, body_name, zone_type_id)
# zone_type_id: 0=hand_tip, 1=hand_mid, 2=hand_prox, 3=hand_palm, 4=arm_skin
TACTILE_ZONE_SPECS: List[Tuple[str, str, str, int]] = [
    # 0..4: Distal fingertips (preserve exact order of legacy 5D get_tactile_forces)
    ("tactile_thumb", "rh_th_tactile", "rh_thdistal", 0),
    ("tactile_index", "rh_ff_tactile", "rh_ffdistal", 0),
    ("tactile_middle", "rh_mf_tactile", "rh_mfdistal", 0),
    ("tactile_ring", "rh_rf_tactile", "rh_rfdistal", 0),
    ("tactile_little", "rh_lf_tactile", "rh_lfdistal", 0),
    # 5..9: Middle phalanges
    ("tactile_thumb_mid", "rh_th_mid_tactile", "rh_thmiddle", 1),
    ("tactile_index_mid", "rh_ff_mid_tactile", "rh_ffmiddle", 1),
    ("tactile_middle_mid", "rh_mf_mid_tactile", "rh_mfmiddle", 1),
    ("tactile_ring_mid", "rh_rf_mid_tactile", "rh_rfmiddle", 1),
    ("tactile_little_mid", "rh_lf_mid_tactile", "rh_lfmiddle", 1),
    # 10..14: Proximal phalanges
    ("tactile_thumb_prox", "rh_th_prox_tactile", "rh_thproximal", 2),
    ("tactile_index_prox", "rh_ff_prox_tactile", "rh_ffproximal", 2),
    ("tactile_middle_prox", "rh_mf_prox_tactile", "rh_mfproximal", 2),
    ("tactile_ring_prox", "rh_rf_prox_tactile", "rh_rfproximal", 2),
    ("tactile_little_prox", "rh_lf_prox_tactile", "rh_lfproximal", 2),
    # 15..19: Palmar hand grid
    ("tactile_palm_center", "rh_palm_center_tactile", "rh_palm", 3),
    ("tactile_palm_thumb", "rh_palm_thumb_tactile", "rh_palm", 3),
    ("tactile_palm_index", "rh_palm_index_tactile", "rh_palm", 3),
    ("tactile_palm_ring", "rh_palm_ring_tactile", "rh_palm", 3),
    ("tactile_palm_heel", "rh_palm_heel_tactile", "rh_palm", 3),
    # 20..27: Whole-arm & dorsal hand skin
    ("tactile_arm_link3", "arm_link3_tactile", "link3", 4),
    ("tactile_arm_link4_elbow", "arm_link4_elbow_tactile", "link4", 4),
    ("tactile_arm_link5_upper", "arm_link5_upper_tactile", "link5", 4),
    ("tactile_arm_link5_lower", "arm_link5_lower_tactile", "link5", 4),
    ("tactile_arm_link6", "arm_link6_tactile", "link6", 4),
    ("tactile_arm_link7", "arm_link7_tactile", "link7", 4),
    ("tactile_arm_wrist", "arm_wrist_tactile", "attachment", 4),
    ("tactile_palm_dorsal", "rh_palm_dorsal_tactile", "rh_palm", 4),
]

NUM_TACTILE_ZONES = len(TACTILE_ZONE_SPECS)
ZONE_TYPE_IDS = np.array([spec[3] for spec in TACTILE_ZONE_SPECS], dtype=np.int64)


@dataclass
class TactileObservation:
    """Structured canonical tactile & self-awareness snapshot at one simulation tick."""

    # (28, 7): [pos_rel_x, pos_rel_y, pos_rel_z, f_normal, f_shear_x, f_shear_y, slip_ratio]
    zones: np.ndarray
    # (5,) legacy fingertip normal forces (N)
    fingertip_forces_5d: np.ndarray
    # (6,) raw <force>+<torque> at attachment_site (includes Shadow Hand gravity + inertia)
    wrist_ft_raw: np.ndarray
    # (6,) gravity-free external contact wrench on hand about attachment_site (0 in free air)
    hand_ext_wrench: np.ndarray
    # (7,) Franka Panda actuator joint torques (N*m)
    arm_torques: np.ndarray
    # Hierarchical self-collision details
    self_collision: Dict[str, Any] = field(default_factory=dict)

    @property
    def self_collision_flags_3d(self) -> np.ndarray:
        """[hand_to_arm_contact, arm_to_arm_contact, finger_to_finger_contact] as float32."""
        return np.array(
            [
                float(self.self_collision.get("hand_to_arm_contact", False)),
                float(self.self_collision.get("arm_to_arm_contact", False)),
                float(self.self_collision.get("finger_to_finger_contact", False)),
            ],
            dtype=np.float32,
        )

    @property
    def total_hand_normal_force(self) -> float:
        return float(np.sum(self.zones[:20, 3]))

    @property
    def total_arm_skin_force(self) -> float:
        return float(np.sum(self.zones[20:27, 3]))

    @property
    def max_hand_slip_ratio(self) -> float:
        return float(np.max(self.zones[:20, 6]))


class TactileSensorSuite:
    """
    Extracts structured 28-zone tactile observations (normal + 2D shear + slip),
    6-DoF raw & external wrist wrenches, 7D arm joint torques, and hierarchical
    self-collision states from MuJoCo with minimal runtime overhead.
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model

        self.zone_sensor_adr = np.full(NUM_TACTILE_ZONES, -1, dtype=np.int32)
        self.zone_site_ids = np.full(NUM_TACTILE_ZONES, -1, dtype=np.int32)
        self.zone_body_ids = np.full(NUM_TACTILE_ZONES, -1, dtype=np.int32)
        self.body_to_zone_indices: Dict[int, List[int]] = {}

        for idx, (sname, site_name, bname, _) in enumerate(TACTILE_ZONE_SPECS):
            try:
                sid = int(model.sensor(sname).id)
                self.zone_sensor_adr[idx] = int(model.sensor_adr[sid])
            except Exception:
                pass
            try:
                site_id = int(model.site(site_name).id)
                self.zone_site_ids[idx] = site_id
            except Exception:
                pass
            try:
                bid = int(model.body(bname).id)
                self.zone_body_ids[idx] = bid
                self.body_to_zone_indices.setdefault(bid, []).append(idx)
            except Exception:
                pass

        # Wrist F/T sensor addresses
        self.wrist_force_adr = self._try_sensor_adr("wrist_force")
        self.wrist_torque_adr = self._try_sensor_adr("wrist_torque")
        self.attachment_site_id = self._try_site_id("attachment_site")
        self.palm_body_id = self._try_body_id("rh_palm")
        self.stand_body_id = self._try_body_id("robot_stand")

        # 7D Arm torque sensor addresses
        self.arm_torque_adrs = [self._try_sensor_adr(f"arm_torque_{i}") for i in range(1, 8)]

        # Body taxonomy for self-collision classification
        self.hand_body_ids = set()
        self.arm_body_ids = set()
        self.stand_and_cam_body_ids = set()

        for bid in range(model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname.startswith("rh_"):
                self.hand_body_ids.add(bid)
            elif bname.startswith("link") or bname in ("attachment", "arm_mount", "wrist_camera_mount"):
                self.arm_body_ids.add(bid)
            elif bname in ("robot_stand", "head_camera_module", "head_pan_body", "head_tilt_body", "head_camera_mount", "camera_roll_fix"):
                self.stand_and_cam_body_ids.add(bid)

        # Scratch buffers to avoid per-step heap allocations
        self._c_force = np.zeros(6, dtype=np.float64)
        self._vel1 = np.zeros(6, dtype=np.float64)
        self._vel2 = np.zeros(6, dtype=np.float64)

    def _try_sensor_adr(self, name: str) -> int:
        try:
            sid = int(self.model.sensor(name).id)
            return int(self.model.sensor_adr[sid])
        except Exception:
            return -1

    def _try_site_id(self, name: str) -> int:
        try:
            return int(self.model.site(name).id)
        except Exception:
            return -1

    def _try_body_id(self, name: str) -> int:
        try:
            return int(self.model.body(name).id)
        except Exception:
            return -1

    def _are_adjacent(self, b1: int, b2: int) -> bool:
        if b1 == b2:
            return True
        if int(self.model.body_parentid[b1]) == b2 or int(self.model.body_parentid[b2]) == b1:
            return True
        return False

    def _assign_zone_for_contact(self, body_id: int, contact_pos: np.ndarray, data: mujoco.MjData) -> int:
        """Maps a contact on `body_id` to its nearest tactile zone on that body (handles multi-zone palm/link5)."""
        candidates = self.body_to_zone_indices.get(body_id)
        if not candidates:
            return -1
        if len(candidates) == 1:
            return candidates[0]
        best_idx = candidates[0]
        best_dist = float("inf")
        for zidx in candidates:
            sid = self.zone_site_ids[zidx]
            if sid >= 0:
                d = float(np.sum((data.site_xpos[sid] - contact_pos) ** 2))
                if d < best_dist:
                    best_dist = d
                    best_idx = zidx
        return best_idx

    def read(self, data: mujoco.MjData) -> TactileObservation:
        """Reads all tactile, force/torque, joint torque, and self-collision signals (caller holds data_lock)."""
        zones = np.zeros((NUM_TACTILE_ZONES, 7), dtype=np.float32)

        # Reference frames for local zone coordinates
        if self.palm_body_id >= 0:
            palm_pos = data.xpos[self.palm_body_id]
            palm_rot_T = data.xmat[self.palm_body_id].reshape(3, 3).T
        else:
            palm_pos = np.zeros(3)
            palm_rot_T = np.eye(3)

        if self.stand_body_id >= 0:
            base_pos = data.xpos[self.stand_body_id]
            base_rot_T = data.xmat[self.stand_body_id].reshape(3, 3).T
        else:
            base_pos = np.zeros(3)
            base_rot_T = np.eye(3)

        # 1. Populate local 3D positions & <touch> site scalar pressures
        touch_vals = np.zeros(NUM_TACTILE_ZONES, dtype=np.float64)
        for zidx in range(NUM_TACTILE_ZONES):
            sid = self.zone_site_ids[zidx]
            if sid >= 0:
                spos = data.site_xpos[sid]
                if zidx < 20 or zidx == 27:
                    rel = palm_rot_T @ (spos - palm_pos)
                else:
                    rel = base_rot_T @ (spos - base_pos)
                zones[zidx, 0:3] = rel.astype(np.float32)
            adr = self.zone_sensor_adr[zidx]
            if adr >= 0:
                touch_vals[zidx] = max(0.0, float(data.sensordata[adr]))

        # 2. Aggregate exact 3D contact forces (normal + tangential shear + slip),
        #    gravity-free external hand wrench, and hierarchical self-collision taxonomy
        zone_fn = np.zeros(NUM_TACTILE_ZONES, dtype=np.float64)
        zone_fsx = np.zeros(NUM_TACTILE_ZONES, dtype=np.float64)
        zone_fsy = np.zeros(NUM_TACTILE_ZONES, dtype=np.float64)
        zone_slip = np.zeros(NUM_TACTILE_ZONES, dtype=np.float64)

        ext_force_world = np.zeros(3, dtype=np.float64)
        ext_torque_world = np.zeros(3, dtype=np.float64)
        attach_pos = data.site_xpos[self.attachment_site_id] if self.attachment_site_id >= 0 else palm_pos
        attach_rot_T = (
            data.site_xmat[self.attachment_site_id].reshape(3, 3).T
            if self.attachment_site_id >= 0
            else palm_rot_T
        )

        hand_to_arm = False
        arm_to_arm = False
        finger_to_finger = False
        max_dangerous_force = 0.0
        max_finger_force = 0.0
        dangerous_pairs: List[Tuple[str, str, float]] = []

        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            b1 = contact_side_body(self.model, c, 0)
            b2 = contact_side_body(self.model, c, 1)

            b1_hand = b1 in self.hand_body_ids
            b2_hand = b2 in self.hand_body_ids
            b1_arm = b1 in self.arm_body_ids
            b2_arm = b2 in self.arm_body_ids
            b1_stand = b1 in self.stand_and_cam_body_ids
            b2_stand = b2 in self.stand_and_cam_body_ids

            if not (b1_hand or b2_hand or b1_arm or b2_arm):
                continue

            self._c_force.fill(0.0)
            mujoco.mj_contactForce(self.model, data, ci, self._c_force)
            fn = max(0.0, float(self._c_force[0]))
            ft1 = float(self._c_force[1])
            ft2 = float(self._c_force[2])
            f_shear_mag = float(np.hypot(ft1, ft2))
            f_total = float(np.sqrt(fn * fn + ft1 * ft1 + ft2 * ft2))

            # Estimate slip ratio: friction cone utilization + relative tangential contact speed
            mu_t = max(float(c.friction[0]), 0.1)
            cone_ratio = f_shear_mag / (mu_t * fn + 1e-4) if fn > 0.05 else 0.0
            rel_tan_speed = 0.0
            if fn > 0.05:
                # Contact frame rows: row0=normal, row1=tan1, row2=tan2
                cframe = c.frame.reshape(3, 3)
                mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, b1, self._vel1, 0)
                mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, b2, self._vel2, 0)
                # Linear velocity at contact point: v_c = v_lin + omega x (c.pos - xipos)
                r1 = c.pos - data.xipos[b1]
                r2 = c.pos - data.xipos[b2]
                vc1 = self._vel1[3:6] + np.cross(self._vel1[0:3], r1)
                vc2 = self._vel2[3:6] + np.cross(self._vel2[0:3], r2)
                v_rel_local = cframe @ (vc2 - vc1)
                rel_tan_speed = float(np.hypot(v_rel_local[1], v_rel_local[2]))
            slip_val = float(np.clip(max(cone_ratio, rel_tan_speed / 0.05), 0.0, 1.0)) if fn > 0.05 else 0.0

            # Assign force/shear/slip to matching tactile zones on b1 and/or b2
            for b_hit, sign in ((b1, -1.0), (b2, 1.0)):
                zidx = self._assign_zone_for_contact(b_hit, c.pos, data)
                if zidx >= 0:
                    zone_fn[zidx] += fn
                    zone_fsx[zidx] += sign * ft1
                    zone_fsy[zidx] += sign * ft2
                    if slip_val > zone_slip[zidx]:
                        zone_slip[zidx] = slip_val

            # Gravity-free external contact wrench on the hand (excludes internal finger-to-finger)
            if b1_hand ^ b2_hand:
                cframe = c.frame.reshape(3, 3)
                # c_force[0:3] is force exerted by geom1 ON geom2 in contact frame
                f_world_on_2 = cframe.T @ self._c_force[0:3]
                f_world_on_hand = f_world_on_2 if b2_hand else -f_world_on_2
                ext_force_world += f_world_on_hand
                ext_torque_world += np.cross(c.pos - attach_pos, f_world_on_hand)

            # Hierarchical Self-Collision Classification
            if b1_hand and b2_hand:
                if not self._are_adjacent(b1, b2):
                    finger_to_finger = True
                    max_finger_force = max(max_finger_force, f_total)
            elif (b1_hand and (b2_arm or b2_stand)) or (b2_hand and (b1_arm or b1_stand)):
                if not self._are_adjacent(b1, b2):
                    hand_to_arm = True
                    max_dangerous_force = max(max_dangerous_force, f_total)
                    n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b1) or f"b{b1}"
                    n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b2) or f"b{b2}"
                    dangerous_pairs.append((n1, n2, round(f_total, 3)))
            elif (b1_arm and (b2_arm or b2_stand)) or (b2_arm and (b1_arm or b1_stand)):
                if not self._are_adjacent(b1, b2):
                    arm_to_arm = True
                    max_dangerous_force = max(max_dangerous_force, f_total)
                    n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b1) or f"b{b1}"
                    n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b2) or f"b{b2}"
                    dangerous_pairs.append((n1, n2, round(f_total, 3)))

        # Combine volumetric <touch> readings with body-level mj_contactForce normals (100% coverage)
        for zidx in range(NUM_TACTILE_ZONES):
            zones[zidx, 3] = float(max(touch_vals[zidx], zone_fn[zidx]))
            zones[zidx, 4] = float(zone_fsx[zidx])
            zones[zidx, 5] = float(zone_fsy[zidx])
            zones[zidx, 6] = float(zone_slip[zidx])

        # 3. Raw 6-DoF wrist F/T & gravity-free external wrench (in attachment_site frame)
        wrist_ft_raw = np.zeros(6, dtype=np.float32)
        if self.wrist_force_adr >= 0:
            wrist_ft_raw[0:3] = data.sensordata[self.wrist_force_adr : self.wrist_force_adr + 3].astype(np.float32)
        if self.wrist_torque_adr >= 0:
            wrist_ft_raw[3:6] = data.sensordata[self.wrist_torque_adr : self.wrist_torque_adr + 3].astype(np.float32)

        hand_ext_wrench = np.concatenate(
            [attach_rot_T @ ext_force_world, attach_rot_T @ ext_torque_world]
        ).astype(np.float32)

        # 4. 7D Franka arm actuator joint torques
        arm_torques = np.zeros(7, dtype=np.float32)
        for i, adr in enumerate(self.arm_torque_adrs):
            if adr >= 0:
                arm_torques[i] = float(data.sensordata[adr])

        # Legacy 5D fingertips come directly from <touch> / zones[0:5]
        fingertip_5d = zones[0:5, 3].copy()

        return TactileObservation(
            zones=zones,
            fingertip_forces_5d=fingertip_5d,
            wrist_ft_raw=wrist_ft_raw,
            hand_ext_wrench=hand_ext_wrench,
            arm_torques=arm_torques,
            self_collision={
                "hand_to_arm_contact": hand_to_arm,
                "arm_to_arm_contact": arm_to_arm,
                "finger_to_finger_contact": finger_to_finger,
                "has_dangerous_self_collision": bool(hand_to_arm or arm_to_arm),
                "max_dangerous_self_force_N": float(max_dangerous_force),
                "max_finger_self_force_N": float(max_finger_force),
                "dangerous_pairs": dangerous_pairs,
            },
        )


class TactileSafetyShield:
    """
    Real-time reflexive safety filter guarding 25-DoF commands against
    hand-to-arm / arm-to-arm / robot-to-stand self-collisions and excess arm contact forces.
    """

    def __init__(
        self,
        self_force_limit_N: float = 2.0,
        arm_env_force_limit_N: float = 22.0,
        backoff_alpha: float = 0.70,
        max_step_arm_rad: float = 0.18,
    ):
        self.self_force_limit_N = float(self_force_limit_N)
        self.arm_env_force_limit_N = float(arm_env_force_limit_N)
        self.backoff_alpha = float(np.clip(backoff_alpha, 0.1, 1.0))
        self.max_step_arm_rad = float(max_step_arm_rad)
        self.act_lower_25d = np.concatenate([FRANKA_ACT_LOWER, SHADOW_ACT_LOWER])
        self.act_upper_25d = np.concatenate([FRANKA_ACT_UPPER, SHADOW_ACT_UPPER])
        self.last_safe_qpos_25d: Optional[np.ndarray] = None

    def reset(self, safe_qpos_25d: Optional[Sequence[float]] = None) -> None:
        if safe_qpos_25d is None:
            self.last_safe_qpos_25d = None
        else:
            self.last_safe_qpos_25d = np.clip(
                np.asarray(safe_qpos_25d, dtype=np.float64).reshape(25),
                self.act_lower_25d,
                self.act_upper_25d,
            )

    def filter_action(
        self,
        target_25d: Sequence[float],
        current_qpos_25d: Sequence[float],
        obs: TactileObservation,
    ) -> Tuple[np.ndarray, bool, str]:
        """Returns (safe_25d_action, shield_triggered, reason)."""
        cmd = np.clip(
            np.asarray(target_25d, dtype=np.float64).reshape(25),
            self.act_lower_25d,
            self.act_upper_25d,
        )
        cur = np.clip(
            np.asarray(current_qpos_25d, dtype=np.float64).reshape(25),
            self.act_lower_25d,
            self.act_upper_25d,
        )

        # Bound single-tick arm jump first
        arm_delta = np.clip(cmd[:7] - cur[:7], -self.max_step_arm_rad, self.max_step_arm_rad)
        cmd[:7] = np.clip(cur[:7] + arm_delta, FRANKA_ACT_LOWER, FRANKA_ACT_UPPER)

        sc = obs.self_collision
        has_danger = bool(sc.get("has_dangerous_self_collision", False))
        danger_force = float(sc.get("max_dangerous_self_force_N", 0.0))
        arm_skin_max = float(np.max(obs.zones[20:27, 3]))

        if has_danger or danger_force > self.self_force_limit_N:
            safe_anchor = cur if self.last_safe_qpos_25d is None else self.last_safe_qpos_25d
            # Pull arm smoothly back toward last safe posture and relax fingers to prevent crushing
            safe_cmd = cmd.copy()
            safe_cmd[:7] = (1.0 - self.backoff_alpha) * cur[:7] + self.backoff_alpha * safe_anchor[:7]
            safe_cmd[7:] = 0.5 * cur[7:] + 0.5 * safe_anchor[7:]
            reason = "HAND_TO_ARM_SELF_COLLISION" if sc.get("hand_to_arm_contact") else "ARM_SELF_COLLISION"
            from diagnostics.verbose_logger import log_anomaly

            log_anomaly(
                "tactile.shield",
                reason,
                f"Safety shield backoff triggered: {reason} (self_force={danger_force:.2f}N > {self.self_force_limit_N:.2f}N)",
                severity="WARNING",
                hint="Inspect dangerous_pairs and arm IK proximity.",
                rate_limit_key=f"shield:{reason}",
                min_interval_s=0.25,
                danger_force_N=round(danger_force, 3),
                arm_skin_max_N=round(arm_skin_max, 3),
                dangerous_pairs=sc.get("dangerous_pairs", []),
            )
            return np.clip(safe_cmd, self.act_lower_25d, self.act_upper_25d), True, reason

        if arm_skin_max > self.arm_env_force_limit_N:
            safe_anchor = cur if self.last_safe_qpos_25d is None else self.last_safe_qpos_25d
            safe_cmd = cmd.copy()
            safe_cmd[:7] = 0.5 * cur[:7] + 0.5 * safe_anchor[:7]
            from diagnostics.verbose_logger import log_anomaly

            log_anomaly(
                "tactile.shield",
                "ARM_EXCESS_CONTACT_FORCE",
                f"Safety shield backoff triggered: ARM_EXCESS_CONTACT_FORCE ({arm_skin_max:.2f}N > {self.arm_env_force_limit_N:.2f}N)",
                severity="WARNING",
                hint="Arm skin link contacted table/clutter/target during motion.",
                rate_limit_key="shield:ARM_EXCESS_CONTACT_FORCE",
                min_interval_s=0.25,
                danger_force_N=round(danger_force, 3),
                arm_skin_max_N=round(arm_skin_max, 3),
                dangerous_pairs=sc.get("dangerous_pairs", []),
            )
            return np.clip(safe_cmd, self.act_lower_25d, self.act_upper_25d), True, "ARM_EXCESS_CONTACT_FORCE"

        # State is safe: update anchor
        self.last_safe_qpos_25d = cur.copy()
        return cmd, False, "SAFE"
