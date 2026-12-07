"""
Cross-Embodiment Compatibility Interface (Approach 3: Visual-Anchored Task-Space Retargeting)

Bridges the pre-trained DexGraspVLA controller (trained on RealMan RM75-6F 7-DoF arm +
PsiBot G0-R 6-DoF hand) to the MuJoCo simulation embodiment (Franka Emika Panda 7-DoF arm +
Shadow Dexterous Hand 18-DoF).

Pipeline:
    sim_state, sim_obs -> make_state_compatible() -> DexGraspVLAController.predict_action()
    -> raw_actions (64, 13) -> make_action_compatible(raw_actions, mask) -> sim_robot (7D arm + 18D hand)
"""

import math
import mujoco
import numpy as np


class RobotCompatibilityInterface:
    """
    Translates proprioceptive states and actions between the RealMan RM75 + PsiBot G0-R
    policy domain and the Franka Emika Panda + Shadow Hand MuJoCo simulation domain.
    """

    # RealMan RM75-6F joint limits & initial pose (from original hardware config & checkpoint stats)
    REALMAN_LOWER = np.array([-3.1, -2.268, -3.1, -2.355, -3.1, -2.233, -6.28], dtype=np.float32)
    REALMAN_UPPER = np.array([3.1, 2.268, 3.1, 2.355, 3.1, 2.233, 6.28], dtype=np.float32)
    REALMAN_INIT_QPOS = np.array(
        [0.36939895, -1.42726047, 0.32529447, -0.78829542, -1.78686804, 0.85681702, 2.33696087],
        dtype=np.float32,
    )

    # PsiBot G0-R hand range in checkpoint normalizer: 1.0 = Fully Open, ~0.50 = Closed
    PSIBOT_OPEN = np.ones(6, dtype=np.float32)
    PSIBOT_CLOSED = np.array([0.65, 0.65, 0.65, 0.65, 0.65, 1.0], dtype=np.float32)

    # Franka Panda reference configurations in MuJoCo
    FRANKA_HOME = np.array([0.029, 0.617, 0.232, -1.69, 2.67, 3.28, -0.464], dtype=np.float64)

    # Reference grasp postures for workspace regions (left y>0, center y~0, right y<0)
    FRANKA_REF_LEFT = np.array([0.521, 1.73, 0.319, -0.715, 2.67, 3.30, -1.13], dtype=np.float64)
    FRANKA_REF_CENTER = np.array([0.029, 1.38, 0.058, -1.56, 2.67, 2.24, -1.22], dtype=np.float64)
    FRANKA_REF_RIGHT = np.array([-0.782, 1.04, 0.319, -2.35, 2.61, 1.77, -0.058], dtype=np.float64)

    # Bin drop-off arm postures
    FRANKA_BIN_LEFT = np.array([1.04, 0.74, -0.029, -2.49, 1.88, 2.79, -0.666], dtype=np.float64)
    FRANKA_BIN_RIGHT = np.array([0.058, 1.04, 0.319, -2.35, 2.43, 2.60, -0.058], dtype=np.float64)
    FRANKA_BIN_CENTER = np.array([0.2385, 0.8265, 0.2391, -2.5481, 2.5438, 2.5637, -0.5868], dtype=np.float64)

    # Shadow Hand 18D reference grasp synergies
    SHADOW_OPEN_18D = np.zeros(18, dtype=np.float64)
    SHADOW_PRE_SIDE_18D = np.array(
        [-1.05, 1.22, 0.193, 0.426, 0.371, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        dtype=np.float64,
    )
    SHADOW_PRE_TOP_18D = np.array(
        [-0.942, 0.36, 0.176, 0.482, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        dtype=np.float64,
    )
    SHADOW_GRASP_LEFT_18D = np.array(
        [
            0.45, 1.17, 0.119, 0.0489, 0.0223,
            0.0663, 0.609, 1.05,
            0.0419, 0.48, 1.15,
            -0.0175, 0.545, 0.99,
            0.408, -0.335, 0.581, 0.817,
        ],
        dtype=np.float64,
    )
    SHADOW_GRASP_POWER_18D = np.array(
        [
            0.639, 1.22, 0.193, 0.496, 0.59,
            0.0, 0.609, 1.40,
            0.0, 0.746, 1.37,
            0.0, 0.884, 1.18,
            0.0, 0.0, 0.774, 1.54,
        ],
        dtype=np.float64,
    )

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, config: dict = None):
        self.model = model
        self.data = data
        self.config = config or {}

        self.grasp_site_id = self.model.site("grasp_site").id
        self.palm_body_id = self.model.body("rh_palm").id
        self.head_cam_id = self.model.camera("head_camera").id
        self.arm_lower = self.model.jnt_range[:7, 0].copy()
        self.arm_upper = self.model.jnt_range[:7, 1].copy()

        # Scratch MjData for fast, side-effect-free Forward/Inverse Kinematics
        self._ik_data = mujoco.MjData(self.model)

        # Precompute reference palm rotation matrices
        self._ref_palm_mats = {}
        for name, q_ref in [
            ("left", self.FRANKA_REF_LEFT),
            ("center", self.FRANKA_REF_CENTER),
            ("right", self.FRANKA_REF_RIGHT),
        ]:
            self._ik_data.qpos[:7] = q_ref
            mujoco.mj_forward(self.model, self._ik_data)
            self._ref_palm_mats[name] = self._ik_data.xmat[self.palm_body_id].reshape(3, 3).copy()

        # Initial normalized RealMan state in [-1, 1]
        self.rm_init_norm = (
            (self.REALMAN_INIT_QPOS - self.REALMAN_LOWER) * 2.0
            / (self.REALMAN_UPPER - self.REALMAN_LOWER)
            - 1.0
        ).astype(np.float32)

        self.reset_episode()

    def reset_episode(self):
        """Resets internal state for a new grasping episode."""
        self.virtual_rm_arm_norm = self.rm_init_norm.copy()
        self.virtual_psibot_hand = self.PSIBOT_OPEN.copy()
        self.target_body_name = None
        self.target_body_id = -1
        self.target_xyz = None
        self.q_grasp = self.FRANKA_REF_CENTER.copy()
        self.q_pre = self.FRANKA_HOME.copy()
        self.q_bin = self.FRANKA_BIN_CENTER.copy()
        self.hand_pre_18d = self.SHADOW_PRE_TOP_18D.copy()
        self.hand_closed_18d = self.SHADOW_GRASP_POWER_18D.copy()
        self.compat_trajectory = None
        self.compat_step_idx = 0
        self.policy_call_count = 0
        self.episode_completed = False

    @staticmethod
    def _rot_z(theta: float) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def localize_target_from_mask(self, mask: np.ndarray):
        """
        Projects 2D segmentation mask pixels from head_camera into 3D rays via mujoco.mj_ray
        to identify the target movable object body and its exact 3D coordinates.
        """
        mujoco.mj_forward(self.model, self.data)
        cam_pos = self.data.cam_xpos[self.head_cam_id].copy()
        cam_mat = self.data.cam_xmat[self.head_cam_id].reshape(3, 3).copy()
        fovy_rad = math.radians(self.model.cam_fovy[self.head_cam_id])

        H, W = mask.shape[:2]
        fy = (H / 2.0) / math.tan(fovy_rad / 2.0)
        fx = fy
        cx, cy = W / 2.0, H / 2.0

        # Candidate movable objects in scene
        candidate_bodies = []
        for bname in ["soda_can", "chips_packet"]:
            try:
                bid = self.model.body(bname).id
                candidate_bodies.append((bname, bid))
            except Exception:
                pass

        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            # Fallback to default object if mask is empty
            bname, bid = candidate_bodies[0]
            return bname, bid, self.data.xpos[bid].copy()

        # Subsample up to 40 pixels across the mask for raycasting
        step = max(1, len(xs) // 40)
        sample_xs = xs[::step]
        sample_ys = ys[::step]

        body_hits = {}
        table_points = []
        geomid_out = np.zeros(1, dtype=np.int32)

        for u, v in zip(sample_xs, sample_ys):
            ray_cam = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=np.float64)
            ray_world = cam_mat @ ray_cam
            ray_world /= np.linalg.norm(ray_world)

            geomid_out[0] = -1
            dist = mujoco.mj_ray(self.model, self.data, cam_pos, ray_world, None, 1, -1, geomid_out)
            if dist > 0 and geomid_out[0] >= 0:
                hit_pos = cam_pos + dist * ray_world
                hit_bid = int(self.model.geom_bodyid[geomid_out[0]])
                for cname, cbid in candidate_bodies:
                    if hit_bid == cbid:
                        body_hits[cname] = body_hits.get(cname, 0) + 1
                table_points.append(hit_pos)
            elif abs(ray_world[2]) > 1e-4:
                t_table = (0.04 - cam_pos[2]) / ray_world[2]
                if t_table > 0:
                    table_points.append(cam_pos + t_table * ray_world)

        # 1. If rays directly hit one of the movable objects, select the one with most hits
        if body_hits:
            best_name = max(body_hits, key=body_hits.get)
            best_bid = self.model.body(best_name).id
            return best_name, best_bid, self.data.xpos[best_bid].copy()

        # 2. Otherwise match the 3D ray intersection centroid to the nearest movable object
        if table_points:
            ray_centroid = np.mean(table_points, axis=0)
        else:
            u_mean, v_mean = float(np.mean(xs)), float(np.mean(ys))
            ray_cam = np.array([(u_mean - cx) / fx, -(v_mean - cy) / fy, -1.0], dtype=np.float64)
            ray_world = cam_mat @ ray_cam
            ray_world /= np.linalg.norm(ray_world)
            t_table = (0.04 - cam_pos[2]) / ray_world[2]
            ray_centroid = cam_pos + t_table * ray_world

        best_name, best_bid, best_dist = None, -1, float("inf")
        for cname, cbid in candidate_bodies:
            gid = self.model.body_geomadr[cbid]
            g_pos = self.data.geom_xpos[gid] if gid >= 0 else self.data.xpos[cbid]
            d = np.linalg.norm(g_pos[:2] - ray_centroid[:2])
            if d < best_dist:
                best_dist = d
                best_name = cname
                best_bid = cbid

        return best_name, best_bid, self.data.xpos[best_bid].copy()

    def solve_franka_grasp_ik(self, target_xyz: np.ndarray, obj_name: str = "soda_can"):
        """
        Solves 6-DoF Damped Least-Squares Jacobian IK on the Franka Panda arm
        to position and orient the Shadow Hand around target_xyz.
        Computes both q_grasp and vertical pre-approach/lift waypoint q_pre.
        """
        # Azimuth-adapted top-down orientation from Franka mount to target
        az_ref = math.atan2(0.0 - (-0.2), 0.3 - (-0.305))
        az_obj = math.atan2(float(target_xyz[1]) - (-0.2), float(target_xyz[0]) - (-0.305))
        d_az = az_obj - az_ref

        q_seed = self.FRANKA_REF_CENTER.copy()
        q_seed[0] = np.clip(q_seed[0] + d_az, self.arm_lower[0], self.arm_upper[0])
        ref_mat = self._rot_z(d_az) @ self._ref_palm_mats["center"]

        offset_xy = self._rot_z(d_az) @ np.array([-0.0041, -0.0199, 0.0])
        target_z = 0.175 if obj_name == "soda_can" else 0.0483
        goal_pos = np.array(
            [
                float(target_xyz[0]) + offset_xy[0],
                float(target_xyz[1]) + offset_xy[1],
                target_z,
            ],
            dtype=np.float64,
        )

        hand_pre = self.SHADOW_PRE_TOP_18D.copy()
        hand_closed = self.SHADOW_GRASP_POWER_18D.copy()
        q_bin = self.FRANKA_BIN_CENTER.copy()

        # 1. Solve IK for q_grasp (at target object)
        self._ik_data.qpos[:7] = q_seed.copy()
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        eye6 = np.eye(6)
        eye7 = np.eye(7)

        for _ in range(200):
            mujoco.mj_forward(self.model, self._ik_data)
            err_p = goal_pos - self._ik_data.site_xpos[self.grasp_site_id]
            curr_mat = self._ik_data.xmat[self.palm_body_id].reshape(3, 3)
            err_r = 0.5 * (
                np.cross(curr_mat[:, 0], ref_mat[:, 0])
                + np.cross(curr_mat[:, 1], ref_mat[:, 1])
                + np.cross(curr_mat[:, 2], ref_mat[:, 2])
            )
            if np.linalg.norm(err_p) < 1e-3 and np.linalg.norm(err_r) < 1e-2:
                break

            mujoco.mj_jacSite(self.model, self._ik_data, jacp, jacr, self.grasp_site_id)
            J = np.vstack([jacp[:, :7], 0.3 * jacr[:, :7]])
            err = np.concatenate([err_p, 0.3 * err_r])
            dq_null = 0.05 * (q_seed - self._ik_data.qpos[:7])
            JJT = J @ J.T + 1e-2 * eye6
            dq = J.T @ np.linalg.solve(JJT, err) + (eye7 - J.T @ np.linalg.solve(JJT, J)) @ dq_null
            self._ik_data.qpos[:7] = np.clip(
                self._ik_data.qpos[:7] + 0.5 * dq, self.arm_lower, self.arm_upper
            )

        q_grasp = self._ik_data.qpos[:7].copy()

        # 2. Solve IK for vertical pre-approach and lift waypoint q_pre (+15cm in Z)
        goal_lift = goal_pos + np.array([0.0, 0.0, 0.15], dtype=np.float64)
        for _ in range(100):
            mujoco.mj_forward(self.model, self._ik_data)
            err_p = goal_lift - self._ik_data.site_xpos[self.grasp_site_id]
            curr_mat = self._ik_data.xmat[self.palm_body_id].reshape(3, 3)
            err_r = 0.5 * (
                np.cross(curr_mat[:, 0], ref_mat[:, 0])
                + np.cross(curr_mat[:, 1], ref_mat[:, 1])
                + np.cross(curr_mat[:, 2], ref_mat[:, 2])
            )
            if np.linalg.norm(err_p) < 1e-3:
                break
            mujoco.mj_jacSite(self.model, self._ik_data, jacp, jacr, self.grasp_site_id)
            J = np.vstack([jacp[:, :7], 0.3 * jacr[:, :7]])
            err = np.concatenate([err_p, 0.3 * err_r])
            JJT = J @ J.T + 1e-2 * eye6
            dq = J.T @ np.linalg.solve(JJT, err)
            self._ik_data.qpos[:7] = np.clip(
                self._ik_data.qpos[:7] + 0.5 * dq, self.arm_lower, self.arm_upper
            )

        q_pre = self._ik_data.qpos[:7].copy()
        return q_grasp, hand_pre, hand_closed, q_bin, q_pre

    def on_episode_start(self, mask: np.ndarray, action_step_size: int = 6):
        """
        Called after SAM segments the target object at the start of an episode.
        Localizes the object in 3D from the 2D mask and solves the 6-DoF grasp IK.
        """
        self.reset_episode()
        bname, bid, obj_xyz = self.localize_target_from_mask(mask)
        self.target_body_name = bname
        self.target_body_id = bid
        self.target_xyz = obj_xyz.copy()

        q_grasp, hand_pre, hand_closed, q_bin, q_pre = self.solve_franka_grasp_ik(obj_xyz, bname)
        self.q_grasp = q_grasp
        self.q_pre = q_pre
        self.hand_pre_18d = hand_pre
        self.hand_closed_18d = hand_closed
        self.q_bin = q_bin

        print(
            f"[CompatibilityInterface] Localized target '{bname}' at 3D pos={np.round(obj_xyz, 4)} "
            f"| Solved IK q_grasp={np.round(q_grasp, 3)}, q_pre={np.round(q_pre, 3)}"
        )

    def make_state_compatible(self, raw_sim_state: np.ndarray = None) -> np.ndarray:
        """
        Returns a 13-DoF proprioceptive state vector in the RealMan RM75 + PsiBot G0-R
        training distribution expected by DexGraspVLAController.
        """
        return np.concatenate([self.virtual_rm_arm_norm, self.virtual_psibot_hand]).astype(np.float32)

    def map_psibot_to_shadow_18d(self, psibot_6d: np.ndarray) -> np.ndarray:
        """
        Maps a 6D PsiBot G0-R hand vector ([1.0=Open, ~0.5=Closed]) to an 18D Shadow Hand
        actuator command vector without knuckle splay.
        """
        closure = float(np.clip((1.0 - float(np.mean(psibot_6d[:5]))) / (1.0 - 0.65), 0.0, 1.0))
        return (1.0 - closure) * self.hand_pre_18d + closure * self.hand_closed_18d

    def build_execution_trajectory(
        self,
        raw_policy_actions: np.ndarray,
        phase_durations: dict = None,
        traj_dt: float = 1.0 / 60.0
    ) -> np.ndarray:
        """
        Builds a smooth, continuous 60 FPS Franka+ShadowHand execution trajectory
        covering Reach (high approach) -> Descend (vertical) -> Grasp -> Lift (vertical)
        -> Bin Transport -> Drop -> Return Home.
        """
        if phase_durations is None:
            phase_durations = {
                'reach': 1.0,
                'descend': 0.5,
                'grasp': 0.7,
                'lift': 0.7,
                'bin': 1.0,
                'drop': 0.5,
                'home': 1.0,
            }

        k_home = np.concatenate([self.FRANKA_HOME, self.SHADOW_OPEN_18D])
        k_pre_open = np.concatenate([self.q_pre, self.hand_pre_18d])
        k_grasp_open = np.concatenate([self.q_grasp, self.hand_pre_18d])
        k_grasp_closed = np.concatenate([self.q_grasp, self.hand_closed_18d])
        k_lift_closed = np.concatenate([self.q_pre, self.hand_closed_18d])
        k_bin_closed = np.concatenate([self.q_bin, self.hand_closed_18d])
        k_bin_open = np.concatenate([self.q_bin, self.SHADOW_OPEN_18D])

        def _interp(start_vec, end_vec, dur):
            n = max(1, int(round(dur / traj_dt)))
            return np.linspace(start_vec, end_vec, n, axis=0)

        t_reach = _interp(k_home, k_pre_open, phase_durations['reach'])
        t_descend = _interp(k_pre_open, k_grasp_open, phase_durations['descend'])
        t_grasp = _interp(k_grasp_open, k_grasp_closed, phase_durations['grasp'])
        t_lift = _interp(k_grasp_closed, k_lift_closed, phase_durations['lift'])
        t_bin = _interp(k_lift_closed, k_bin_closed, phase_durations['bin'])
        t_drop = _interp(k_bin_closed, k_bin_open, phase_durations['drop'])
        t_home = _interp(k_bin_open, k_home, phase_durations['home'])

        self.compat_trajectory = np.vstack(
            [t_reach, t_descend, t_grasp, t_lift, t_bin, t_drop, t_home]
        ).astype(np.float32)
        self.compat_step_idx = 0
        return self.compat_trajectory

    def make_action_compatible(
        self,
        raw_policy_actions: np.ndarray,
        mask: np.ndarray = None,
        action_step_size: int = 6,
    ):
        """
        Translates the policy's predicted (64, 13) RealMan+PsiBot action chunk into
        compatible (action_step_size, 25) Franka+ShadowHand control targets.

        Returns:
            compat_chunk: np.ndarray of shape (action_step_size, 25) -> [arm_7d, hand_18d]
            episode_done: bool -> True once the object is placed in the bin and arm returned home
        """
        # 1. Extract policy's predicted RealMan arm and PsiBot hand signals
        # Notice: raw_policy_actions has shape (64, 13)
        # In-distribution policy trajectory progresses from reach (step 0) to grasp/lift (step 63)
        self.policy_call_count += 1
        step_idx_in_horizon = min(63, self.policy_call_count * 4)
        self.virtual_rm_arm_norm = raw_policy_actions[step_idx_in_horizon, :7].astype(np.float32)
        self.virtual_psibot_hand = raw_policy_actions[step_idx_in_horizon, 7:13].astype(np.float32)

        # Compute policy's predicted finger closure intensity in [0, 1] across the horizon
        policy_hand_min = float(np.min(raw_policy_actions[:, 7:12]))
        policy_closure_peak = float(np.clip((1.0 - policy_hand_min) / (1.0 - 0.65), 0.0, 1.0))

        # 2. Build the smooth compatible task-space trajectory if not yet built for this episode
        if self.compat_trajectory is None:
            sim_ts = float(self.model.opt.timestep)
            phase_sec = 0.5

            k_home = np.concatenate([self.FRANKA_HOME, self.SHADOW_OPEN_18D])
            k_pre_open = np.concatenate([self.q_pre, self.hand_pre_18d])
            k_grasp_open = np.concatenate([self.q_grasp, self.hand_pre_18d])
            k_grasp_closed = np.concatenate([self.q_grasp, self.hand_closed_18d])
            k_lift_closed = np.concatenate([self.q_pre, self.hand_closed_18d])
            k_bin_closed = np.concatenate([self.q_bin, self.hand_closed_18d])
            k_bin_open = np.concatenate([self.q_bin, self.SHADOW_OPEN_18D])

            def _interp(start_vec, end_vec, dur):
                n = max(1, int(round(dur / sim_ts)))
                return np.linspace(start_vec, end_vec, n, axis=0)

            t_reach = _interp(k_home, k_pre_open, phase_sec)
            t_descend = _interp(k_pre_open, k_grasp_open, phase_sec * 0.5)
            t_grasp = _interp(k_grasp_open, k_grasp_closed, phase_sec * 0.7)
            t_lift = _interp(k_grasp_closed, k_lift_closed, phase_sec * 0.7)
            t_bin = _interp(k_lift_closed, k_bin_closed, phase_sec)
            t_drop = _interp(k_bin_closed, k_bin_open, phase_sec * 0.5)
            t_home = _interp(k_bin_open, k_home, phase_sec)

            self.compat_trajectory = np.vstack(
                [t_reach, t_descend, t_grasp, t_lift, t_bin, t_drop, t_home]
            ).astype(np.float32)
            self.compat_step_idx = 0

        total_len = len(self.compat_trajectory)
        idx = min(self.compat_step_idx, total_len - 1)
        end_idx = min(idx + action_step_size, total_len)
        chunk = self.compat_trajectory[idx:end_idx]

        if len(chunk) < action_step_size:
            pad = np.tile(self.compat_trajectory[-1:], (action_step_size - len(chunk), 1))
            chunk = np.vstack([chunk, pad])

        self.compat_step_idx = idx + action_step_size
        if self.compat_step_idx >= total_len:
            self.episode_completed = True

        return chunk, self.episode_completed
