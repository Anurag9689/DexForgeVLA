#
# NEW mujoco_interface.py
# (Viewer thread has been removed)
#
import logging
import mujoco
import numpy as np
import threading
import queue
import time
import random
from diagnostics.verbose_logger import log_anomaly, log_event, log_exception
from sim_grasp import euler_to_quat, set_body_xyz_quat, PRESET_KEYFRAME_OBJECT_MAP, PRESET_KEYFRAMES
from tactile.tactile_sensor_suite import TactileSensorSuite
from teleop import (
    HEAD_CAM_JOINT_NAMES,
    HEAD_CAM_ACTUATOR_NAMES,
    HEAD_CAM_ACT_LOWER,
    HEAD_CAM_ACT_UPPER,
    HEAD_CAM_RESOLUTION,
    WRIST_CAM_RESOLUTION,
)

class MuJoCoInterface:
    def __init__(self, xml_path='franka_shadow_scene.xml', infer_key:int=None,
                 soda_pos=None, chips_pos=None, random_pos:bool=False,
                 xml_string:str=None, model=None, enable_renderer:bool=True,
                 head_resolution=HEAD_CAM_RESOLUTION,
                 wrist_resolution=WRIST_CAM_RESOLUTION):
        print("Loading MuJoCo model...")
        self.enable_renderer = bool(enable_renderer)
        if model is not None:
            self.model = model
        elif xml_string is not None:
            self.model = mujoco.MjModel.from_xml_string(xml_string)
        else:
            self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.data_lock = threading.RLock()
        print("Model loaded successfully.")
        log_event(
            "mujoco.sim",
            "model_loaded",
            f"Loaded MuJoCo model (nq={self.model.nq}, nv={self.model.nv}, nbody={self.model.nbody}, ngeom={self.model.ngeom})",
            level=logging.DEBUG,
            enable_renderer=self.enable_renderer,
        )

        try:
            if random_pos:
                self.randomize_objects()
            else:
                quat_soda = euler_to_quat(*[0.0, 1.57, 0.0])
                quat_chips = [1.0, 0.0, 0.0, 0.0]

                # Soda position resolution: CLI override > infer preset > default
                if soda_pos is not None:
                    s_xy = soda_pos
                elif infer_key and infer_key in PRESET_KEYFRAME_OBJECT_MAP.get("soda_can", []):
                    s_xy = PRESET_KEYFRAMES[infer_key]['pos']
                else:
                    s_xy = [0.2, 0.25]
                set_body_xyz_quat(self.model, self.data, "soda_can", s_xy[0], s_xy[1], 0.05, quat_soda)

                # Chips position resolution: CLI override > infer preset > default
                if chips_pos is not None:
                    c_xy = chips_pos
                elif infer_key and infer_key in PRESET_KEYFRAME_OBJECT_MAP.get("chips_packet", []):
                    c_xy = PRESET_KEYFRAMES[infer_key]['pos']
                else:
                    c_xy = [0.3, -0.2]
                set_body_xyz_quat(self.model, self.data, "chips_packet", c_xy[0], c_xy[1], 0.05, quat_chips)
        except (KeyError, Exception):
            pass

        # --- Get Actuator and Joint Indices ---
        self.arm_actuator_names = [f'actuator{i}' for i in range(1, 8)]
        self.arm_actuator_ids = [self.model.actuator(name).id for name in self.arm_actuator_names]
        self.hand_actuator_names = [
            'rh_A_THJ5', 'rh_A_THJ4', 'rh_A_THJ3', 'rh_A_THJ2', 'rh_A_THJ1',
            'rh_A_FFJ4', 'rh_A_FFJ3', 'rh_A_FFJ0', 'rh_A_MFJ4', 'rh_A_MFJ3',
            'rh_A_MFJ0', 'rh_A_RFJ4', 'rh_A_RFJ3', 'rh_A_RFJ0', 'rh_A_LFJ5',
            'rh_A_LFJ4', 'rh_A_LFJ3', 'rh_A_LFJ0'
        ]
        self.hand_actuator_ids = [self.model.actuator(name).id for name in self.hand_actuator_names]
        self.arm_joint_names = [f'joint{i}' for i in range(1, 8)]
        self.arm_joint_ids = [self.model.joint(name).qposadr[0] for name in self.arm_joint_names]

        # Active 3-DOF Head Camera Gimbal (graceful fallback on legacy 25-DoF XML)
        self.head_actuator_names = list(HEAD_CAM_ACTUATOR_NAMES)
        self.head_joint_names = list(HEAD_CAM_JOINT_NAMES)
        self.head_actuator_ids = []
        self.head_joint_ids = []
        self.head_joint_dof_ids = []
        self.has_head_gimbal = False
        try:
            self.head_actuator_ids = [self.model.actuator(name).id for name in self.head_actuator_names]
            self.head_joint_ids = [self.model.joint(name).qposadr[0] for name in self.head_joint_names]
            self.head_joint_dof_ids = [
                int(self.model.jnt_dofadr[self.model.joint(name).id]) for name in self.head_joint_names
            ]
            self.has_head_gimbal = (len(self.head_actuator_ids) == 3 and len(self.head_joint_ids) == 3)
        except Exception:
            self.head_actuator_ids = []
            self.head_joint_ids = []
            self.head_joint_dof_ids = []
            self.has_head_gimbal = False

        self.head_resolution = tuple(int(v) for v in (head_resolution or HEAD_CAM_RESOLUTION))
        self.wrist_resolution = tuple(int(v) for v in (wrist_resolution or WRIST_CAM_RESOLUTION))
        self.camera_resolutions = {
            'head_camera': self.head_resolution,
            'wrist_camera': self.wrist_resolution,
        }
        
        self.last_hand_action_6d = np.zeros(6) 

        # --- Thread-safe Renderer Setup ---
        self.render_queue = queue.Queue()
        self.stop_threads = False
        self._render_complete_event = threading.Event()
        self._blocking_request_name = None
        self.render_worker = threading.Thread(target=self._rendering_thread_func, name="RendererThread", daemon=True)
        
        h_w, h_h = self.head_resolution
        w_w, w_h = self.wrist_resolution
        self._latest_images = {
            'head_camera': np.zeros((h_h, h_w, 3), dtype=np.uint8),
            'wrist_camera': np.zeros((w_h, w_w, 3), dtype=np.uint8),
        }
        self._latest_depth = {
            'head_camera': np.zeros((h_h, h_w), dtype=np.float32),
            'wrist_camera': np.zeros((w_h, w_w), dtype=np.float32),
        }
        self._image_lock = threading.Lock() 

        # --- Tactile Sensors Setup ---
        self.tactile_sensor_names = [
            'tactile_thumb', 'tactile_index', 'tactile_middle', 'tactile_ring', 'tactile_little'
        ]
        self.tactile_sensor_ids = []
        missing_tips = []
        for name in self.tactile_sensor_names:
            try:
                sid = self.model.sensor(name).id
                self.tactile_sensor_ids.append(sid)
            except Exception:
                missing_tips.append(name)
        if missing_tips:
            log_anomaly(
                "mujoco.sim",
                "MISSING_FINGERTIP_SENSORS",
                f"Optional fingertip tactile sensors missing: {missing_tips}",
                severity="WARNING",
                rate_limit_key="missing_tips",
                min_interval_s=30.0,
            )
        self.all_actuator_ids_25d = np.asarray(self.arm_actuator_ids + self.hand_actuator_ids, dtype=np.int32)
        self.all_actuator_ids_28d = np.asarray(
            self.arm_actuator_ids + self.hand_actuator_ids + self.head_actuator_ids,
            dtype=np.int32,
        )
        self.tactile_suite = TactileSensorSuite(self.model)

        # --- Start ONLY the Renderer Thread ---
        if self.enable_renderer:
            self.render_worker.start()

        self.reset_to_home()
        print("MuJoCoInterface initialized.")

    def _rendering_thread_func(self):
        """Dedicated thread for offscreen multi-resolution rendering (1280x720 head + 640x480 wrist)."""
        max_w = max(w for w, _ in self.camera_resolutions.values())
        max_h = max(h for _, h in self.camera_resolutions.values())
        gl_ctx = None
        mjr_context = None
        try:
            if self.model.vis.global_.offwidth < max_w:
                self.model.vis.global_.offwidth = max_w
            if self.model.vis.global_.offheight < max_h:
                self.model.vis.global_.offheight = max_h

            try:
                gl_ctx = mujoco.GLContext(max_w, max_h)
                gl_ctx.make_current()
            except Exception:
                if hasattr(mujoco, "osmesa") and hasattr(mujoco.osmesa, "GLContext"):
                    gl_ctx = mujoco.osmesa.GLContext(max_w, max_h)
                    gl_ctx.make_current()
                else:
                    raise

            mjv_scene = mujoco.MjvScene(self.model, maxgeom=10000)
            mjv_cam = mujoco.MjvCamera()
            mjv_opt = mujoco.MjvOption()
            mujoco.mjv_defaultOption(mjv_opt)
            mjr_context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, mjr_context)
            mjr_context.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
            print(
                f"[RendererThread] Offscreen dual-res renderer created "
                f"(head={self.head_resolution[0]}x{self.head_resolution[1]}, "
                f"wrist={self.wrist_resolution[0]}x{self.wrist_resolution[1]})."
            )
            log_event(
                "mujoco.render",
                "offscreen_renderer_ready",
                "Offscreen MuJoCo dual-res renderer created",
                level=logging.DEBUG,
                head_resolution=list(self.head_resolution),
                wrist_resolution=list(self.wrist_resolution),
            )
        except Exception as e:
            print(f"[RendererThread] FATAL: Failed to create renderer: {e}")
            log_exception("mujoco.render", "RENDERER_INIT_FAILED", e, level=logging.ERROR)
            if gl_ctx is not None:
                try:
                    gl_ctx.free()
                except Exception:
                    pass
            return

        while not self.stop_threads:
            try:
                item = self.render_queue.get(timeout=0.01)
            except queue.Empty:
                continue

            if item is None:
                self.render_queue.task_done()
                break

            try:
                if isinstance(item, tuple):
                    cam_name, mode = item
                else:
                    cam_name, mode = item, 'rgb'

                rw, rh = self.camera_resolutions.get(cam_name, (640, 480))
                cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
                if cam_id < 0:
                    raise ValueError(f"Unknown camera '{cam_name}'")
                mjv_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                mjv_cam.fixedcamid = cam_id

                with self.data_lock:
                    mujoco.mjv_updateScene(
                        self.model,
                        self.data,
                        mjv_opt,
                        None,
                        mjv_cam,
                        mujoco.mjtCatBit.mjCAT_ALL,
                        mjv_scene,
                    )

                gl_ctx.make_current()
                viewport = mujoco.MjrRect(0, 0, rw, rh)
                if mode == 'depth':
                    orig_flags = mjv_scene.flags.copy()
                    mjv_scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
                    mjv_scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
                    mujoco.mjr_render(viewport, mjv_scene, mjr_context)
                    depth_buf = np.empty((rh, rw), dtype=np.float32)
                    mujoco.mjr_readPixels(None, depth_buf, viewport, mjr_context)
                    np.copyto(mjv_scene.flags, orig_flags)
                    extent = self.model.stat.extent
                    znear = np.float32(self.model.vis.map.znear * extent)
                    zfar = np.float32(self.model.vis.map.zfar * extent)
                    c_coef = -(zfar + znear) / (zfar - znear)
                    d_coef = -(np.float32(2) * zfar * znear) / (zfar - znear)
                    c_coef = np.float32(-0.5) * c_coef - np.float32(0.5)
                    d_coef = np.float32(-0.5) * d_coef
                    pixels = np.flipud(
                        (d_coef / (depth_buf.astype(np.float64) + c_coef)).astype(np.float32)
                    ).copy()
                else:
                    mujoco.mjr_render(viewport, mjv_scene, mjr_context)
                    rgb_buf = np.empty((rh, rw, 3), dtype=np.uint8)
                    mujoco.mjr_readPixels(rgb_buf, None, viewport, mjr_context)
                    pixels = np.flipud(rgb_buf).copy()

                with self._image_lock:
                    if mode == 'depth':
                        self._latest_depth[cam_name] = pixels
                    else:
                        self._latest_images[cam_name] = pixels

                if item == self._blocking_request_name or (
                    isinstance(self._blocking_request_name, str)
                    and cam_name == self._blocking_request_name
                    and mode == 'rgb'
                ):
                    self._render_complete_event.set()
            except Exception as e:
                cam_dbg = item[0] if isinstance(item, tuple) else item
                mode_dbg = item[1] if isinstance(item, tuple) else 'rgb'
                print(f"[RendererThread] Error rendering {cam_dbg} ({mode_dbg}): {e}")
                log_exception(
                    "mujoco.render",
                    "OFFSCREEN_RENDER_ERROR",
                    e,
                    level=logging.WARNING,
                    rate_limit_key=f"mj_ren_{cam_dbg}_{mode_dbg}",
                    min_interval_s=5.0,
                    camera=cam_dbg,
                    mode=mode_dbg,
                )
            finally:
                self.render_queue.task_done()

        try:
            del mjr_context
        except Exception:
            pass
        if gl_ctx is not None:
            try:
                gl_ctx.free()
            except Exception:
                pass
        print("[RendererThread] Exiting.")

    def _map_6d_to_18d(self, action_6d):
        """
        Maps 6-DoF synergy targets [Thumb, Index, Middle, Ring, Little, Curl]
        to 18-DoF Shadow Hand actuator commands with proper anatomical synergy coupling.
        Actuator order:
          0..4:  rh_A_THJ5, rh_A_THJ4, rh_A_THJ3, rh_A_THJ2, rh_A_THJ1 (Thumb)
          5..7:  rh_A_FFJ4, rh_A_FFJ3, rh_A_FFJ0 (Index)
          8..10: rh_A_MFJ4, rh_A_MFJ3, rh_A_MFJ0 (Middle)
          11..13:rh_A_RFJ4, rh_A_RFJ3, rh_A_RFJ0 (Ring)
          14..17:rh_A_LFJ5, rh_A_LFJ4, rh_A_LFJ3, rh_A_LFJ0 (Little)
        """
        action_18d = np.zeros(18, dtype=np.float64)
        th = float(action_6d[0])
        ff = float(action_6d[1])
        mf = float(action_6d[2])
        rf = float(action_6d[3])
        lf = float(action_6d[4])
        curl = float(action_6d[5])

        # Thumb (opposition + curl)
        action_18d[0] = th
        action_18d[1] = np.clip(1.5 * th, 0.0, 1.2)
        action_18d[2] = np.clip(0.3 * th, -0.2, 0.3)
        action_18d[3] = np.clip(0.8 * th, 0.0, 0.9)
        action_18d[4] = np.clip(0.9 * th, 0.0, 1.0)

        # Index finger
        action_18d[5] = 0.0
        action_18d[6] = ff
        action_18d[7] = max(curl, 1.4 * ff)

        # Middle finger
        action_18d[8] = 0.0
        action_18d[9] = mf
        action_18d[10] = 1.4 * mf

        # Ring finger
        action_18d[11] = 0.0
        action_18d[12] = rf
        action_18d[13] = 1.3 * rf

        # Little finger
        action_18d[14] = 0.0
        action_18d[15] = 0.0
        action_18d[16] = lf
        action_18d[17] = 1.5 * lf

        return action_18d
    
    def _map18d_to_6d(self, action_18d):
        action_6d = np.zeros(6)
        action_6d[0] = action_18d[0] # rh_A_THJ5
        action_6d[1] = action_18d[6] # rh_A_FFJ3
        action_6d[2] = action_18d[9] # rh_A_MFJ3
        action_6d[3] = action_18d[12] # rh_A_RFJ3
        action_6d[4] = action_18d[16] # rh_A_LFJ3
        action_6d[5] = action_18d[7] # rh_A_FFJ0
        return action_6d

    def apply_action(self, arm_action_7d, hand_action_6d, infer_enabled:bool=False, head_action_3d=None):
        """Applies action to data.ctrl (MUST be locked by caller)."""
        hand_action_18d = np.asarray(hand_action_6d)
        if not infer_enabled and len(hand_action_18d) == 6:
            hand_action_18d = self._map_6d_to_18d(hand_action_18d)
        self.last_hand_action_6d = hand_action_18d
        self.data.ctrl[self.arm_actuator_ids] = arm_action_7d
        self.data.ctrl[self.hand_actuator_ids] = hand_action_18d
        if head_action_3d is not None and self.has_head_gimbal:
            self.set_head_camera_target(head_action_3d)

    def set_head_camera_target(self, target_3d):
        """Sets head gimbal actuator target [pan_z, tilt_y, roll_x] clipped to joint limits."""
        if not self.has_head_gimbal:
            return np.zeros(3, dtype=np.float32)
        cmd = np.clip(np.asarray(target_3d, dtype=np.float64).reshape(3), HEAD_CAM_ACT_LOWER, HEAD_CAM_ACT_UPPER)
        self.data.ctrl[self.head_actuator_ids] = cmd
        return cmd.astype(np.float32)

    def get_head_camera_state(self):
        """Returns (qpos_3d, qvel_3d) in [pan_z, tilt_y, roll_x] order."""
        if not self.has_head_gimbal:
            return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
        with self.data_lock:
            qpos_3d = self.data.qpos[self.head_joint_ids].copy().astype(np.float32)
            qvel_3d = self.data.qvel[self.head_joint_dof_ids].copy().astype(np.float32)
        return qpos_3d, qvel_3d

    def apply_action_28d(self, action_28d):
        """Applies full 28-DoF target [7 arm, 18 hand, 3 head] (MUST be locked by caller)."""
        a = np.asarray(action_28d, dtype=np.float64).reshape(-1)
        if a.shape[0] < 25:
            raise ValueError(f"Expected >= 25D action, got {a.shape[0]}D")
        head = a[25:28] if a.shape[0] >= 28 else None
        self.apply_action(a[:7], a[7:25], infer_enabled=True, head_action_3d=head)

    def step(self):
        """Steps the simulation forward (MUST be locked by caller)."""
        mujoco.mj_step(self.model, self.data)
        
        # Asynchronously request new images
        if self.render_queue.empty():
            self.render_queue.put('head_camera')
            self.render_queue.put('wrist_camera')

    def get_camera_image(self, cam_name, blocking=False):
        """Gets a rendered image (blocking or latest)."""
        if blocking:
            with self._image_lock: 
                self._blocking_request_name = cam_name
            self._render_complete_event.clear()
            self.render_queue.put(cam_name)
            success = self._render_complete_event.wait(timeout=1.0) 
            if not success:
                print(f"Warning: Timed out waiting for {cam_name} render.")
                log_anomaly("mujoco.render", "RENDER_TIMEOUT", f"Timed out waiting for blocking {cam_name} RGB render", severity="WARNING", camera=cam_name)
            with self._image_lock:
                self._blocking_request_name = None
                return self._latest_images[cam_name].copy()
        else:
            with self._image_lock:
                return self._latest_images[cam_name].copy()

    def get_camera_depth(self, cam_name, blocking=False, max_range=2.0):
        """Gets metric depth map (float32, in meters) clipped to max_range."""
        req_item = (cam_name, 'depth')
        if blocking:
            with self._image_lock:
                self._blocking_request_name = req_item
            self._render_complete_event.clear()
            self.render_queue.put(req_item)
            success = self._render_complete_event.wait(timeout=1.0)
            if not success:
                print(f"Warning: Timed out waiting for {cam_name} depth render.")
                log_anomaly("mujoco.render", "DEPTH_RENDER_TIMEOUT", f"Timed out waiting for blocking {cam_name} depth render", severity="WARNING", camera=cam_name)
            with self._image_lock:
                self._blocking_request_name = None
                raw_depth = self._latest_depth[cam_name].copy()
        else:
            with self._image_lock:
                raw_depth = self._latest_depth[cam_name].copy()

        # Clean background readings beyond max sensor range
        raw_depth[raw_depth > max_range] = 0.0
        return raw_depth

    def get_tactile_forces(self):
        """
        Returns 5D numpy array of normal contact forces (N) on each fingertip:
        [thumb, index, middle, ring, little]
        """
        forces = np.zeros(len(self.tactile_sensor_ids), dtype=np.float32)
        with self.data_lock:
            for idx, sid in enumerate(self.tactile_sensor_ids):
                adr = self.model.sensor_adr[sid]
                forces[idx] = self.data.sensordata[adr]
        return forces

    def is_touching(self, threshold=0.1):
        """Returns bool array indicating which fingertips register contact above threshold (N)."""
        return self.get_tactile_forces() > threshold

    def get_structured_tactile(self):
        """Returns full 28-zone canonical TactileObservation (hand+arm force/shear/slip, F/T, torques, self-collision)."""
        with self.data_lock:
            return self.tactile_suite.read(self.data)

    def get_self_collision_info(self):
        """Returns hierarchical self-collision dictionary (hand_to_arm, arm_to_arm, finger_to_finger)."""
        return self.get_structured_tactile().self_collision

    def get_full_25d_state(self):
        """Returns (qpos_25d, qvel_25d) aligned 1:1 with the 7 arm + 18 Shadow Hand actuator space."""
        with self.data_lock:
            qpos_25d = self.data.actuator_length[self.all_actuator_ids_25d].copy().astype(np.float32)
            qvel_25d = self.data.actuator_velocity[self.all_actuator_ids_25d].copy().astype(np.float32)
        return qpos_25d, qvel_25d

    def get_full_28d_state(self):
        """Returns (qpos_28d, qvel_28d) aligned with [7 arm, 18 hand, 3 head gimbal] space."""
        with self.data_lock:
            qpos_25d = self.data.actuator_length[self.all_actuator_ids_25d].copy().astype(np.float32)
            qvel_25d = self.data.actuator_velocity[self.all_actuator_ids_25d].copy().astype(np.float32)
            if self.has_head_gimbal:
                qpos_3d = self.data.qpos[self.head_joint_ids].copy().astype(np.float32)
                qvel_3d = self.data.qvel[self.head_joint_dof_ids].copy().astype(np.float32)
            else:
                qpos_3d = np.zeros(3, dtype=np.float32)
                qvel_3d = np.zeros(3, dtype=np.float32)
        return np.concatenate([qpos_25d, qpos_3d]), np.concatenate([qvel_25d, qvel_3d])

    def get_current_joint_angles(self):
        """Gets arm joint angles (MUST be locked by caller)."""
        return self.data.qpos[self.arm_joint_ids].copy()

    def get_last_6d_hand_action(self):
        # print("(before) self.last_hand_action_6d: ", self.last_hand_action_6d, self.last_hand_action_6d.shape)
        if len(self.last_hand_action_6d) > 6:
            self.last_hand_action_6d = self._map18d_to_6d(self.last_hand_action_6d)
        # print("(after) self.last_hand_action_6d: ", self.last_hand_action_6d, self.last_hand_action_6d.shape)
        return self.last_hand_action_6d.copy()

    def reset_to_home(self):
        """Resets robot to 'home' keyframe (thread-safe)."""
        with self.data_lock:
            base_target_controls = np.array([
                    0.029, 0.617, 0.232, -1.69, 2.67, 3.28, -0.464, # Arm
                0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 # Hand
            ], dtype=np.float64)
            self.data.qpos[self.arm_joint_ids] = base_target_controls[:7]
            self.data.qvel[:] = 0.0
            self.data.qacc[:] = 0.0
            self.data.ctrl[self.all_actuator_ids_25d] = base_target_controls
            if self.has_head_gimbal:
                self.data.qpos[self.head_joint_ids] = 0.0
                if self.head_joint_dof_ids:
                    self.data.qvel[self.head_joint_dof_ids] = 0.0
                self.data.ctrl[self.head_actuator_ids] = 0.0
            self.last_hand_action_6d = np.zeros(6)
            mujoco.mj_forward(self.model, self.data)
        print("Robot reset to 'home' keyframe.")

    def place_objects(self, soda_xy=None, chips_xy=None):
        """Places objects at specific (x, y) coordinates on the table."""
        with self.data_lock:
            quat_soda = euler_to_quat(*[0.0, 1.57, 0.0])
            quat_chips = [1.0, 0.0, 0.0, 0.0]
            if soda_xy is not None:
                set_body_xyz_quat(self.model, self.data, "soda_can", soda_xy[0], soda_xy[1], 0.05, quat_soda)
            if chips_xy is not None:
                set_body_xyz_quat(self.model, self.data, "chips_packet", chips_xy[0], chips_xy[1], 0.05, quat_chips)
            for _ in range(50):
                mujoco.mj_step(self.model, self.data)
        print(f"[MuJoCoInterface] Placed soda_can at {soda_xy}, chips_packet at {chips_xy}")

    def randomize_objects(self, min_separation=0.12):
        """Randomizes the position of objects on the reachable table area."""
        with self.data_lock:
            quat_soda = euler_to_quat(*[0.0, 1.57, 0.0])
            quat_chips = [1.0, 0.0, 0.0, 0.0]

            soda_xy = [round(random.uniform(0.18, 0.30), 3), round(random.uniform(-0.18, 0.22), 3)]
            chips_xy = [round(random.uniform(0.18, 0.30), 3), round(random.uniform(-0.18, 0.22), 3)]
            while np.linalg.norm(np.array(soda_xy) - np.array(chips_xy)) < min_separation:
                chips_xy = [round(random.uniform(0.18, 0.30), 3), round(random.uniform(-0.18, 0.22), 3)]

            set_body_xyz_quat(self.model, self.data, "soda_can", soda_xy[0], soda_xy[1], 0.05, quat_soda)
            set_body_xyz_quat(self.model, self.data, "chips_packet", chips_xy[0], chips_xy[1], 0.05, quat_chips)
            for _ in range(50):
                mujoco.mj_step(self.model, self.data)
        print(f"[MuJoCoInterface] Randomized objects: soda_can={soda_xy}, chips_packet={chips_xy}")
        return soda_xy, chips_xy

    def set_body_pos_quat(self, body_name: str, x: float, y: float, z: float, quat=None):
        """Sets arbitrary body translation and quaternion."""
        if quat is None:
            quat = [1.0, 0.0, 0.0, 0.0]
        with self.data_lock:
            set_body_xyz_quat(self.model, self.data, body_name, x, y, z, quat)

    def get_body_pos(self, body_name: str) -> np.ndarray:
        """Gets current 3D world position of a body."""
        with self.data_lock:
            bid = self.model.body(body_name).id
            return self.data.xpos[bid].copy()

    def get_body_quat(self, body_name: str) -> np.ndarray:
        """Gets current world orientation quaternion [w, x, y, z] of a body."""
        with self.data_lock:
            bid = self.model.body(body_name).id
            return self.data.xquat[bid].copy()
        
    def close(self):
        """Shuts down the renderer thread."""
        if not self.enable_renderer:
            return
        print("Stopping render thread...")
        self.stop_threads = True
        self.render_queue.put(None)
        if self.render_worker.is_alive():
            self.render_worker.join(timeout=2)
        print("Render thread joined.")