"""
Important links: 

 RUN - python3 inference.py --manual --save_deployment_data --gen_attn_map --infer 1

- https://mujoco.readthedocs.io/en/stable/overview.html

- https://github.com/hkchengrex/Cutie/tree/main/

- https://github.com/Psi-Robot/DexGraspVLA?tab=readme-ov-file

- https://dexgraspvla.github.io/

- https://github.com/google-deepmind/mujoco_menagerie/blob/main/shadow_hand/shadow_hand.png

- https://gemini.google.com/app/4d91edec5bd83161


"""

# Python standard library imports
import argparse
import os
import select
import sys
import threading
import time
from datetime import datetime
import yaml
import traceback
import queue


# Third-party library imports

import cv2
import h5py
import sim_grasp
import mujoco
import mujoco.viewer
import hydra
from hydra.core.global_hydra import GlobalHydra
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torchvision.transforms.functional import to_tensor

# Computer vision model imports
from cutie.inference.inference_core import InferenceCore
from cutie.utils.get_default_model import get_default_model
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# Local imports
from controller.common.pytorch_util import dict_apply
from planner.dexgraspvla_planner import DexGraspVLAPlanner
from inference_utils.utils import (cubic_spline_interpolation_7d, clear_input_buffer,
                                    get_start_command, load_config, show_mask, update_array,
                                    get_image_url, preprocess_img, check_url, timer, log)
from inference_utils.compatibility import RobotCompatibilityInterface

from mujoco_interface import MuJoCoInterface

# Register now resolver
def now_resolver(pattern: str):
    """Handle ${now:} time formatting"""
    return datetime.now().strftime(pattern)

# Register resolvers
OmegaConf.register_new_resolver("now", now_resolver, replace=True)
OmegaConf.register_new_resolver("eval", eval, replace=True)


class RoboticsSystem:
    def __init__(self, args):
        self.args = args
        ckpt_arg = getattr(self.args, 'checkpoint', None)
        if ckpt_arg is None and getattr(self.args, 'direct_policy', False) and os.path.exists('checkpoints/colab_pro_best.ckpt'):
            self.args.checkpoint = 'checkpoints/colab_pro_best.ckpt'
        if getattr(self.args, 'checkpoint', None) is not None:
            self.args.direct_policy = True
        else:
            self.args.direct_policy = bool(getattr(self.args, 'direct_policy', False))
        self.config = self.load_inference_config()
        self.running = True
        self.start_inference = False

        # Initialize the MuJoCo simulation
        self.sim = MuJoCoInterface(
            infer_key=getattr(self.args, 'infer', 0),
            soda_pos=getattr(self.args, 'soda_pos', None),
            chips_pos=getattr(self.args, 'chips_pos', None),
            random_pos=getattr(self.args, 'random_pos', False)
        )
        self.compat = RobotCompatibilityInterface(self.sim.model, self.sim.data, self.config)
        self.episode_active = False
        self.episode_called = False
        self.full_trajectory = None
        self.traj_idx = 0
        self.last_policy_action = np.zeros((64, 13), dtype=np.float32)
        self.request_randomize = False

        self.init_robot()
        print("init_robot done")
        self.init_robot_state()
        print("init_robot_state done")
        self.init_controller()
        print("init_controller done")
        self.init_planner()
        print("init_planner done")
        self.init_utils_and_data()
        print("init_utils_and_data done")
        self.init_threads() 
        print("init_threads done")


    def load_inference_config(self):
        """Load system configuration from YAML file"""
        config_path = os.path.join(os.path.dirname(__file__), 'inference_utils', 'config.yaml')
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)


    def init_robot(self):
        # Load DOF limits from config
        self.dof_lower_limits = self.config['robot']['dof_limits']['lower']
        self.dof_upper_limits = self.config['robot']['dof_limits']['upper']
        # The sim handles all hardware
        print("MuJoCo simulation bridge initialized.")


    def init_robot_state(self):
        # Load initial positions from config
        self.right_init_qpos = self.config['robot']['arms']['right']['init_qpos']
        self.right_placement_joint = np.array(self.config['robot']['arms']['right']['placement_joint'])
        self.right_return_medium_joint = np.array(self.config['robot']['arms']['right']['return_medium_joint'])

        self.sim.reset_to_home()

        self.target_right_arm_joint = np.array(self.right_init_qpos)[None, :]
        self.update_target = True # Not used by sim, but maybe by logic
        self.in_post_run = True # Start in "idle" mode


    def init_controller(self):
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        ckpt_override = getattr(self.args, 'checkpoint', None)
        if ckpt_override and os.path.exists(ckpt_override):
            print(f"Loading custom policy checkpoint: {ckpt_override}")
            import dill
            payload = torch.load(ckpt_override, map_location='cpu', pickle_module=dill)
            self.cfg = payload['cfg']
            cls = hydra.utils.get_class(self.cfg._target_)
            workspace = cls(self.cfg)
            workspace.load_payload(payload)
            self.policy = workspace.model
            self.policy.eval().to(self.device)
            print(f"[Policy] Custom checkpoint successfully loaded from {ckpt_override}")
        else:
            main_config_path = os.path.join(os.path.dirname(__file__), 'controller', 'config', 'train_dexgraspvla_controller_workspace.yaml')
            task_config_path = os.path.join(os.path.dirname(__file__), 'controller', 'config', 'task', 'grasp.yaml')
            
            self.cfg = load_config(
                main_config_path=main_config_path,
                task_config_path=task_config_path
            )
            workspace = hydra.utils.get_class(self.cfg._target_)(self.cfg)
            self.policy = workspace.model
            self.policy.eval().to(self.device)

        # Initialize SAM
        sam_checkpoint = self.config['sam']['checkpoint']
        model_type = self.config['sam']['model_type']
        model_config = self.config['sam']['model_config']
        print("Loading SAM model to CPU...")
        self.sam = build_sam2(model_config, sam_checkpoint, device='cpu')
        self.predictor = SAM2ImagePredictor(self.sam)
        print("SAM model loaded to CPU.")

        # Clear the hydra singleton before cutie tries to initialize it
        GlobalHydra.instance().clear()
        print("Hydra instance cleared.")
        
        # Initialize Cutie
        self.cutie = get_default_model()
        self.processor = InferenceCore(self.cutie, cfg=self.cutie.cfg)
        self.processor.max_internal_size = -1


    def init_planner(self):
        if not self.args.manual:
            assert check_url(self.config["planner"]["base_url"]), "URL is not working!"
            print("URL checked")
            self.planner = DexGraspVLAPlanner(
                api_key=self.config["planner"]["api_key"], 
                base_url=self.config["planner"]["base_url"],
                model_name=self.config["planner"]["model_name"])


    def init_utils_and_data(self):
        self.record_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', self.config['logging']['exp_name'])
        os.makedirs(self.record_dir, exist_ok=True)
        resolution = self.config['cameras']['right_first']['resolution']
        self.right_first_color_image_buffer = np.zeros((self.cfg.n_obs_steps, resolution[1], resolution[0], 3))
        self.third_color_image_buffer = np.zeros((self.cfg.n_obs_steps, resolution[1], resolution[0], 4))
        self.state_buffer = np.zeros((self.cfg.n_obs_steps, 13))
        self.height_threshold = 0


    def init_threads(self):
        self.keyboard_listener_thread = threading.Thread(target=self.keyboard_listener, daemon=True)
        self.keyboard_listener_thread.start()

        if not self.args.manual:
            self.check_grasp_success_thread = threading.Thread(target=self.check_grasp_success, daemon=True)
            self.check_grasp_success_thread.start()

        self.monitor_execution_time_thread = threading.Thread(target=self.monitor_execution_time, daemon=True)
        self.monitor_execution_time_thread.start()

    def keyboard_listener(self):
        """Thread to listen for keyboard input"""
        while True:
            if not self.in_post_run:
                if select.select([sys.stdin], [], [], 0.1)[0]:
                    sys.stdin.readline()
                    self.log("<Enter> detected, ending this episode.", message_type="info")
                    self.save_image(self.third_color_image, "head_image_grasp_finish")
                    self.log(f"Head camera image saved at grasp finish.", message_type="info")
                    self.save_image(self.right_first_color_image, "wrist_image_grasp_finish")
                    self.log(f"Wrist camera image saved at grasp finish.", message_type="info")
                    self.in_post_run = True
            else:
                time.sleep(0.1)  # Avoid excessive CPU usage
            if not self.running:
                break


    def check_grasp_success(self):
        while True:
            if not self.in_post_run:
                # Get current pose (This is tricky, we need to get pose from sim)
                # For now, let's assume height is roughly related to joint 0
                current_joints = self.sim.get_current_joint_angles()
                current_height = current_joints[0] # FAKE HEIGHT. TODO: Get real end-effector height
                if current_height > self.height_threshold:
                    # Get current head and wrist camera images
                    head_image = self.sim.get_camera_image('head_camera')
                    wrist_image = self.sim.get_camera_image('wrist_camera')
                    head_image_url = get_image_url(head_image[..., ::-1])
                    wrist_image_url = get_image_url(wrist_image[..., ::-1])

                    # Step 3: Check if grasp is successful
                    with timer("grasp outcome verification", self.log_file):
                        grasp_success = self.planner.request_task(
                            task_name="grasp_outcome_verification",
                            vl_inputs={
                                "images": {
                                    "current_head_image": head_image_url,
                                    "current_wrist_image": wrist_image_url
                                },
                                "grasping_instruction": self.current_instruction
                            }
                        )
                        
                    if grasp_success:
                        self.consecutive_failed_attempts = 0  # Reset counter on success
                        self.in_post_run = True
                        self.log("Grasp successful. Object has been grasped.", message_type="outcome")
                    else:
                        self.consecutive_failed_attempts += 1
                        self.log("Grasp failed. Object is not successfully grasped.", message_type="outcome")

                        # If 3 consecutive failures, reset
                        if self.consecutive_failed_attempts >= 3:
                            self.log("Three consecutive failed attempts. Resetting robot.", message_type="outcome")
                            self.in_post_run = True
                            self.consecutive_failed_attempts = 0
            time.sleep(0.1)
            if not self.running:
                break


    def monitor_execution_time(self):
        """Thread to monitor task execution time"""
        max_duration = self.config['control']['monitor']['max_episode_duration']
        
        while True:
            if not self.in_post_run:
                elapsed_time = time.time() - self.episode_start
                if elapsed_time > max_duration:
                    print(f"Episode exceeded maximum duration of {max_duration}s")
                    self.in_post_run = True
            # Reduce CPU usage
            time.sleep(1)
            if not self.running:
                break


    def run(self):
        if self.args.manual:
            self.run_manual()
        else:
            self.run_planner()


    def key_callback(self, keycode):
        clear_input_buffer()
        """Callback for key presses - flags control variables."""
        if keycode == ord('P') or keycode == ord('p'):
            print(f"[Viewer Thread] 'P' pressed: request for {'pausing' if self.start_inference else 'starting'} inference")
            self.start_inference = not self.start_inference
        elif keycode == ord('R') or keycode == ord('r'):
            print("[Viewer Thread] 'R' pressed: queuing object randomization and robot reset...")
            self.request_randomize = True


    def run_manual(self):
        action_step_size = 6

        # MuJoCo timestep is typically 0.002s. Target 60 FPS pacing (frame_dt ≈ 0.01667s)
        target_fps = 60.0
        frame_dt = 1.0 / target_fps
        sim_timestep = self.sim.model.opt.timestep
        sim_substeps = max(1, int(round(frame_dt / sim_timestep)))
        
        try:
            with mujoco.viewer.launch_passive(self.sim.model, self.sim.data, key_callback=self.key_callback) as viewer:
                while viewer.is_running() and self.running:
                    step_start = time.time()

                    # Handle queued randomize request on the main simulation thread
                    if getattr(self, 'request_randomize', False):
                        self.request_randomize = False
                        print("[Simulation] Processing 'R': Randomizing objects and resetting robot to home...")
                        self.sim.randomize_objects()
                        self.sim.reset_to_home()
                        self.start_inference = False
                        self.in_post_run = True
                        self.episode_called = False
                        self.full_trajectory = None
                        self.traj_idx = 0
                        viewer.sync()
                        time.sleep(0.01)
                        continue

                    # Check if policy is paused or idle
                    if not self.start_inference:
                        with self.sim.data_lock:
                            self.sim.step()
                        viewer.sync()
                        time.sleep(0.005)
                        continue

                    # --- Episode start: single inference pass & trajectory generation ---
                    if not self.episode_called:
                        self.time_step = 0
                        self.init_episode(manual=True)
                        
                        # Step sim to settle objects and get a blocking frame for bbox
                        with self.sim.data_lock:
                            for _ in range(50):
                                self.sim.step()
                        
                        # Get Manual BBox (runs on main thread)
                        bbox = self.mark_bbox_manual()
                        self.initialize_sam_cutie(bbox)
                        self.compat.on_episode_start(self.best_mask, action_step_size=action_step_size)
                        print(f"[Selection] Target localized: '{self.compat.target_body_name}' at 3D position {np.round(self.compat.target_xyz, 3)}")
                        self.reset_flags()
                        clear_input_buffer()

                        if getattr(self.args, 'direct_policy', False):
                            self.replan_interval = 16
                            self.max_episode_steps = 150
                            self.policy_substeps = 24  # 24 * 0.002s = 0.048s (~20 Hz matching dataset)
                            self.policy_step = 0
                            self.action_chunk = None
                            self.episode_called = True
                            self.log("Closed-Loop Receding-Horizon Policy started (replanning every 16 steps)...", message_type="info")
                            print(f"[Simulation] Closed-Loop Policy active: Replanning every {self.replan_interval} steps up to {self.max_episode_steps} steps (24 substeps/step).")
                            continue

                        self.log("Controller starts executing. Streaming smooth motion in viewer...")
                        
                        # 1. Get State and Images from Sim
                        head_image = self.sim.get_camera_image('head_camera', blocking=False)
                        wrist_image = self.sim.get_camera_image('wrist_camera', blocking=False)
                        self.third_color_image = head_image
                        self.right_first_color_image = wrist_image
                        
                        with self.sim.data_lock:
                            state_joints = self.sim.get_current_joint_angles()
                        
                        raw_state = self.get_state(state_joints)
                        state = self.compat.make_state_compatible(raw_state)
                        mask = self.get_mask(head_image)
                        obs = self.get_obs(state, mask, head_image, wrist_image)

                        # 2. Single GPU Inference pass to get model action prediction & attention map
                        attn_map_output_path = os.path.join(self.current_attn_maps_dir, f'{self.time_step}.pkl') if self.args.gen_attn_map else None
                        self.time_step += 1
                        obs_dict_np = self.process_obs(env_obs=obs, shape_meta=self.cfg.task.shape_meta)

                        obs_dict = dict_apply(obs_dict_np, 
                            lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))
                        
                        with torch.no_grad():
                            action_pred = self.policy.predict_action(obs_dict, attn_map_output_path)
                            self.last_policy_action = action_pred[0].detach().to('cpu').numpy()
                            _action = self.last_policy_action

                        # 3. Build smooth continuous trajectory
                        if getattr(self.args, 'preset_override', False) and self.args.infer in (1, 2, 3):
                            if not getattr(self, 'sim_traj_ready', False):
                                self._build_sim_traj()
                            self.full_trajectory = self.arm_hand_grouped
                        else:
                            self.full_trajectory = self.compat.build_execution_trajectory(_action, traj_dt=frame_dt)

                        self.log(f"Generated smooth {len(self.full_trajectory)}-step execution trajectory. Streaming at 60 FPS...", message_type="info")
                        print(f"[Simulation] Generated smooth {len(self.full_trajectory)}-step execution trajectory. Streaming at 60 FPS...")
                        self.traj_idx = 0
                        self.episode_called = True

                    # Direct policy closed-loop receding-horizon execution
                    if getattr(self.args, 'direct_policy', False):
                        if self.policy_step >= self.max_episode_steps:
                            self.log("Policy episode steps completed. Finishing episode.", message_type="outcome")
                            self.save_image(self.sim.get_camera_image('head_camera', blocking=True), "head_image_episode_finish")
                            self.close_episode()
                            self.start_inference = False
                            self.episode_called = False
                            self.in_post_run = True
                            print("[Viewer] Episode complete! Press 'P' to select another object, 'R' to randomize objects, or close window to exit.")
                            continue

                        # Closed-loop Replanning Step
                        if self.action_chunk is None or (self.policy_step % self.replan_interval == 0):
                            head_image = self.sim.get_camera_image('head_camera', blocking=False)
                            wrist_image = self.sim.get_camera_image('wrist_camera', blocking=False)
                            self.third_color_image = head_image
                            self.right_first_color_image = wrist_image
                            mask = self.get_mask(head_image)

                            with self.sim.data_lock:
                                arm_q = self.sim.get_current_joint_angles()
                                hand_6d = self.sim.get_last_6d_hand_action()

                            state = np.concatenate([arm_q, hand_6d]).astype(np.float32)
                            obs = self.get_obs(state, mask, head_image, wrist_image)
                            attn_map_output_path = os.path.join(self.current_attn_maps_dir, f'{self.time_step}.pkl') if self.args.gen_attn_map else None
                            self.time_step += 1
                            obs_dict_np = self.process_obs(env_obs=obs, shape_meta=self.cfg.task.shape_meta)
                            obs_dict = dict_apply(obs_dict_np, lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))

                            with torch.no_grad():
                                action_pred = self.policy.predict_action(obs_dict, attn_map_output_path)
                                if isinstance(action_pred, dict):
                                    action_pred = action_pred.get("action", action_pred.get("pred_action"))
                                self.action_chunk = action_pred[0].detach().to('cpu').numpy()
                                self.last_policy_action = self.action_chunk

                            print(f"[Policy Replanning] Step {self.policy_step:03d}/{self.max_episode_steps}: Fresh 64-step chunk generated from current visual feedback.")

                        act_idx = min(self.policy_step % self.replan_interval, len(self.action_chunk) - 1)
                        target_action = self.action_chunk[act_idx]
                        target_arm_joint = target_action[:7]
                        target_hand_6d = target_action[7:]

                        policy_substeps = getattr(self, 'policy_substeps', 24)
                        with self.sim.data_lock:
                            self.sim.apply_action(target_arm_joint, target_hand_6d, infer_enabled=False)
                            for _ in range(policy_substeps):
                                self.sim.step()

                        viewer.sync()

                        if self.args.save_deployment_data and (self.policy_step % 2 == 0):
                            head_img_rec = self.sim.get_camera_image('head_camera')
                            wrist_img_rec = self.sim.get_camera_image('wrist_camera')
                            mask_rec = self.get_mask(head_img_rec)
                            rgbm = np.concatenate([head_img_rec, mask_rec[..., None]], axis=-1)
                            raw_st = np.concatenate([target_arm_joint, target_hand_6d]).astype(np.float32)
                            self.record_frame(
                                state=raw_st,
                                action=target_action,
                                right_cam_img=wrist_img_rec,
                                rgbm=rgbm
                            )

                        self.policy_step += 1

                        # Real-time pacing (matched to 20 Hz policy steps)
                        policy_dt = policy_substeps * sim_timestep
                        elapsed = time.time() - step_start
                        sleep_time = policy_dt - elapsed
                        if sleep_time > 0:
                            time.sleep(sleep_time)

                    # Stream trajectory point-by-point at 60 FPS (Legacy trajectory mode)
                    elif self.full_trajectory is not None and self.traj_idx < len(self.full_trajectory):
                        target = self.full_trajectory[self.traj_idx]
                        target_arm_joint = target[0:7]
                        target_hand_joint = target[7:]
                        
                        with self.sim.data_lock:
                            self.sim.apply_action(target_arm_joint, target_hand_joint, infer_enabled=True)
                            for _ in range(sim_substeps):
                                self.sim.step()
                        
                        viewer.sync()

                        if self.args.save_deployment_data and (self.traj_idx % 3 == 0 or self.traj_idx == len(self.full_trajectory) - 1):
                            head_img_after = self.sim.get_camera_image('head_camera')
                            wrist_img_after = self.sim.get_camera_image('wrist_camera')
                            mask_after = self.get_mask(head_img_after)
                            rgbm = np.concatenate([head_img_after, mask_after[..., None]], axis=-1)
                            raw_st = self.get_state()
                            compat_st = self.compat.make_state_compatible(raw_st)
                            
                            recorded_action = np.zeros(13, dtype=np.float32)
                            policy_idx = min(self.traj_idx, len(self.last_policy_action) - 1)
                            recorded_action[:7] = self.last_policy_action[policy_idx, :7]
                            if len(target_hand_joint) == 6:
                                recorded_action[7:] = target_hand_joint
                            else:
                                closure = float(np.clip(np.mean(target_hand_joint) / 0.8, 0.0, 1.0))
                                recorded_action[7:] = 1.0 - 0.35 * closure

                            self.record_frame(
                                state=compat_st,
                                action=recorded_action,
                                right_cam_img=wrist_img_after,
                                rgbm=rgbm
                            )

                        self.traj_idx += 1

                        # Real-time pacing (60 FPS)
                        elapsed = time.time() - step_start
                        sleep_time = frame_dt - elapsed
                        if sleep_time > 0:
                            time.sleep(sleep_time)

                    else:
                        # Trajectory completed
                        self.log("Grasp and bin placement completed. Finishing episode.", message_type="outcome")
                        self.save_image(self.sim.get_camera_image('head_camera', blocking=True), "head_image_episode_finish")
                        self.log("Head camera image saved at the end of the episode.", message_type="info")
                        self.close_episode()
                        self.start_inference = False
                        self.episode_called = False
                        self.full_trajectory = None
                        self.traj_idx = 0
                        self.in_post_run = True
                        print("[Viewer] Episode complete! Press 'P' to select another object, 'R' to randomize objects, or close window to exit.")
                        continue
        
        except Exception as e:
            print(f"Main simulation loop crashed: {e}")
            traceback.print_exc()
        finally:
            # Finish and reset
            if getattr(self, 'episode_active', False):
                self.save_image(self.sim.get_camera_image('head_camera', blocking=True), "head_image_episode_finish")
                self.log("Head camera image saved at the end of the episode.", message_type="info")
                self.close_episode()


    def run_planner(self):
        while True:
            if not get_start_command():
                print("Bye.")
                break

            # Setup
            self.time_step = 0
            self.init_episode(manual=False)
            self.process_user_prompt()

            # Add initial check here to see if prompt is already completed
            if self.check_complete():
                self.close_episode()
                continue
            
            while True:
                self.save_image(self.third_color_image, "head_image")
                self.log("Head camera image saved at the beginning of a grasping loop.", message_type="info")

                # Step 1: Plan which object to grasp next
                self.get_current_instruction()
                
                # Step 2: Mark bounding box for the target object
                bbox = self.mark_bbox_planner()
                self.initialize_sam_cutie(bbox)
                self.reset_flags()
                clear_input_buffer()

                # Step 3: Execute grasping & check grasp outcome
                self.log("Controller starts executing the current instruction.", message_type="info")
                self.execute_grasping()
                
                # Reset arm position after grasp attempt
                self.right_finish_reset()
                
                # Step 4: Check if the entire task is completed
                task_completed = self.check_complete()
                if task_completed:
                    break
                    
            self.save_image(self.third_color_image, "head_image_episode_finish")
            self.log("Head camera image saved at the end of the episode.", message_type="info")
            self.close_episode()


    def execute_grasping(self):
        """Executes grasping trajectory in simulation using RobotCompatibilityInterface."""
        action_step_size = 6
        target_fps = 60.0
        frame_dt = 1.0 / target_fps
        sim_timestep = self.sim.model.opt.timestep
        sim_substeps = max(1, int(round(frame_dt / sim_timestep)))

        self.compat.on_episode_start(self.best_mask, action_step_size=action_step_size)
        self.reset_flags()
        clear_input_buffer()

        head_image = self.sim.get_camera_image('head_camera', blocking=True)
        wrist_image = self.sim.get_camera_image('wrist_camera', blocking=True)
        self.third_color_image = head_image
        self.right_first_color_image = wrist_image

        with self.sim.data_lock:
            state_joints = self.sim.get_current_joint_angles()

        raw_state = self.get_state(state_joints)
        if getattr(self.args, 'direct_policy', False):
            state = raw_state
        else:
            state = self.compat.make_state_compatible(raw_state)
        mask = self.get_mask(head_image)
        obs = self.get_obs(state, mask, head_image, wrist_image)

        attn_map_output_path = os.path.join(self.current_attn_maps_dir, f'{self.time_step}.pkl') if self.args.gen_attn_map else None
        self.time_step += 1
        obs_dict_np = self.process_obs(env_obs=obs, shape_meta=self.cfg.task.shape_meta)

        obs_dict = dict_apply(obs_dict_np, lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))
        with torch.no_grad():
            action_pred = self.policy.predict_action(obs_dict, attn_map_output_path)
            self.last_policy_action = action_pred[0].detach().to('cpu').numpy()

        if getattr(self.args, 'direct_policy', False):
            # Pure closed-loop receding-horizon direct policy execution
            max_steps = 150
            replan_interval = 16
            policy_substeps = 24
            action_chunk = None

            self.log(f"Executing closed-loop receding-horizon direct policy (up to {max_steps} steps, 24 substeps/step)...", message_type="info")
            for step_idx in range(max_steps):
                if action_chunk is None or (step_idx % replan_interval == 0):
                    head_image = self.sim.get_camera_image('head_camera', blocking=True)
                    wrist_image = self.sim.get_camera_image('wrist_camera', blocking=True)
                    mask = self.get_mask(head_image)

                    with self.sim.data_lock:
                        arm_q = self.sim.get_current_joint_angles()
                        hand_6d = self.sim.get_last_6d_hand_action()

                    raw_state = np.concatenate([arm_q, hand_6d]).astype(np.float32)
                    obs = self.get_obs(raw_state, mask, head_image, wrist_image)
                    attn_map_output_path = os.path.join(self.current_attn_maps_dir, f'{self.time_step}.pkl') if self.args.gen_attn_map else None
                    self.time_step += 1
                    obs_dict_np = self.process_obs(env_obs=obs, shape_meta=self.cfg.task.shape_meta)
                    obs_dict = dict_apply(obs_dict_np, lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))

                    with torch.no_grad():
                        pred = self.policy.predict_action(obs_dict, attn_map_output_path)
                        if isinstance(pred, dict):
                            pred = pred.get("action", pred.get("pred_action"))
                        action_chunk = pred[0].detach().cpu().numpy()
                        self.last_policy_action = action_chunk

                act_idx = min(step_idx % replan_interval, len(action_chunk) - 1)
                target_action = action_chunk[act_idx]
                target_arm_joint = target_action[:7]
                target_hand_6d = target_action[7:]

                with self.sim.data_lock:
                    self.sim.apply_action(target_arm_joint, target_hand_6d, infer_enabled=False)
                    for _ in range(policy_substeps):
                        self.sim.step()

                if self.args.save_deployment_data and (step_idx % 2 == 0):
                    head_img_rec = self.sim.get_camera_image('head_camera')
                    wrist_img_rec = self.sim.get_camera_image('wrist_camera')
                    mask_rec = self.get_mask(head_img_rec)
                    rgbm = np.concatenate([head_img_rec, mask_rec[..., None]], axis=-1)
                    raw_st = np.concatenate([target_arm_joint, target_hand_6d]).astype(np.float32)
                    self.record_frame(
                        state=raw_st,
                        action=target_action,
                        right_cam_img=wrist_img_rec,
                        rgbm=rgbm
                    )
                time.sleep(policy_substeps * sim_timestep)
            return

        elif getattr(self.args, 'preset_override', False) and self.args.infer in (1, 2, 3):
            if not getattr(self, 'sim_traj_ready', False):
                self._build_sim_traj()
            trajectory = self.arm_hand_grouped
        else:
            trajectory = self.compat.build_execution_trajectory(self.last_policy_action, traj_dt=frame_dt)

        self.log(f"Generated smooth {len(trajectory)}-step execution trajectory.", message_type="info")

        for step_idx, target in enumerate(trajectory):
            target_arm_joint = target[0:7]
            target_hand_joint = target[7:]

            with self.sim.data_lock:
                self.sim.apply_action(target_arm_joint, target_hand_joint, infer_enabled=True)
                for _ in range(sim_substeps):
                    self.sim.step()

            if self.args.save_deployment_data and (step_idx % 3 == 0 or step_idx == len(trajectory) - 1):
                head_img_after = self.sim.get_camera_image('head_camera')
                wrist_img_after = self.sim.get_camera_image('wrist_camera')
                mask_after = self.get_mask(head_img_after)
                rgbm = np.concatenate([head_img_after, mask_after[..., None]], axis=-1)
                raw_st = self.get_state()
                compat_st = self.compat.make_state_compatible(raw_st)

                recorded_action = np.zeros(13, dtype=np.float32)
                policy_idx = min(step_idx, len(self.last_policy_action) - 1)
                recorded_action[:7] = self.last_policy_action[policy_idx, :7]
                if len(target_hand_joint) == 6:
                    recorded_action[7:] = target_hand_joint
                else:
                    closure = float(np.clip(np.mean(target_hand_joint) / 0.8, 0.0, 1.0))
                    recorded_action[7:] = 1.0 - 0.35 * closure

                self.record_frame(
                    state=compat_st,
                    action=recorded_action,
                    right_cam_img=wrist_img_after,
                    rgbm=rgbm
                )

            time.sleep(frame_dt)

    def init_episode(self, manual=False):
        # Create episode directory
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.current_episode_dir = os.path.join(self.record_dir, timestamp)
        os.makedirs(self.current_episode_dir, exist_ok=True)

        # Create log file
        self.log_file_path = os.path.join(self.current_episode_dir, 'run.log')
        self.log_file = open(self.log_file_path, 'w')

        if manual:
            self.log(f"Episode starts, using manual mode.", message_type="info")
        else:
            self.log(f"Episode starts, using planner mode.", message_type="info")

        # Create image directory
        self.img_dir = os.path.join(self.current_episode_dir, 'images')
        os.makedirs(self.img_dir, exist_ok=True)

        if not manual:
            self.planner.set_logging(self.log_file, self.img_dir)

        # Initialize data buffers and video writer
        if self.args.save_deployment_data:
            self.right_cam_buffer, self.rgbm_buffer, self.state_buffer_save, self.action_buffer = [], [], [], []

            width, height = 640, 480
            fps = 20
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_path = os.path.join(self.current_episode_dir, 'video.mp4')
            self.video_writer = cv2.VideoWriter(
                video_path,
                fourcc, fps, (width * 3, height))

        # Create attention maps directory
        if self.args.gen_attn_map:
            self.current_attn_maps_dir = os.path.join(self.current_episode_dir, 'attn_maps')
            os.makedirs(self.current_attn_maps_dir, exist_ok=True)
        self.episode_active = True


    def mark_bbox_manual(self):
        # Save original image (MuJoCo renders in RGB)
        img_to_show = self.sim.get_camera_image('head_camera', blocking=True)
        self.save_image(img_to_show, "head_image_start")
        self.log("Head camera image saved at the beginning of the episode.", message_type="info")
        # Display image and get bounding box
        infer_key = getattr(self.args, 'infer', 0)
        target_hint = ""
        if infer_key in (1, 2):
            target_hint = "Target: RED SODA CAN on LEFT side of table (approx x: 175, y: 170)"
        elif infer_key == 3:
            target_hint = "Target: CHIPS PACKET on RIGHT side of table (approx x: 430, y: 120)"

        if target_hint:
            print(f"\n>>> [Selection Guidance] {target_hint} <<<\n")

        plt.figure(figsize=(10, 7.5))
        plt.imshow(img_to_show.copy())
        plt.axis('off')
        if target_hint:
            plt.title(f"Click 2 points to define BBox (top-left & bottom-right)\n{target_hint}", fontsize=11, fontweight="bold", color="darkred")
        else:
            plt.title("Please click two points to define the bounding box (top left and bottom right)")
        bbox_points = plt.ginput(n=2, timeout=0)
        plt.close()
        (x1, y1), (x2, y2) = bbox_points
        bbox = np.array([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])

        # Save image with bounding box
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        img_with_bbox_filename = f"{timestamp}_head_image_with_bbox.png"
        self.show_and_save_image_with_bbox(img_to_show.copy(), bbox, img_with_bbox_filename)
        return bbox
    

    def initialize_sam_cutie(self, bbox):
        img_for_sam = self.sim.get_camera_image('head_camera', blocking=True)
        if self.device.type == 'cuda':
            # --- ADD MODEL SWAPPING LOGIC ---
            print("Swapping models: Policy/Cutie -> CPU, SAM -> GPU")
            # 1. Move Policy and Cutie to CPU
            self.policy.to('cpu')
            self.cutie.to('cpu')
            torch.cuda.empty_cache() # Free up VRAM
            # 2. Move SAM to GPU
            self.sam.to(self.device)
            # --- END ADD ---

        self.processor.clear_memory()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        
        self.predictor.set_image(img_for_sam.copy())

        masks, scores, _ = self.predictor.predict(box=bbox, multimask_output=True)

        if self.device.type == 'cuda':
            # --- ADD MODEL SWAPPING (REVERSE) ---
            print("Swapping models: SAM -> CPU, Policy/Cutie -> GPU")
            # 3. Move SAM back to CPU
            self.sam.to('cpu')
            torch.cuda.empty_cache()

            # 4. Move Policy and Cutie back to GPU
            self.policy.to(self.device)
            self.cutie.to(self.device)
            # --- END ADD ---

        self.best_mask = masks[np.argmax(scores)]
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        img_with_mask_filename = f"{timestamp}_head_image_with_mask.png"
        self.show_and_save_image_with_mask(img_for_sam.copy(), self.best_mask, img_with_mask_filename)

        # Reinitialize Cutie
        self.mask = torch.from_numpy(self.best_mask.astype('uint8')).to(self.device)
        self.objects = np.unique(self.best_mask.astype('uint8'))
        self.objects = self.objects[self.objects != 0].tolist()
        self.cutie_initialized = False  # Reset Cutie initialization flag


    def process_user_prompt(self):
        img_for_prompt = self.sim.get_camera_image('head_camera', blocking=True)
        # Show head camera image
        plt.imshow(img_for_prompt.copy())
        plt.axis('off')
        plt.pause(1)

        # Save head camera image
        self.save_image(img_for_prompt, "head_image_for_user_prompt")
        self.log("Head camera image saved at the beginning of the episode.", message_type="info")

        clear_input_buffer()
        self.user_prompt = input("""Please enter your instruction: (It can be an abstract instruction like 'clear the table' or specific objects to be grabbed, such as 'grasp the red cups and blue cookies')\n>>>  """)
        self.log(f"User prompt: {self.user_prompt}", message_type="outcome")

        plt.close()

        # Save the initial image for comparison later
        self.initial_image_url = self.prepare_head_image(img_for_prompt)


    def get_current_instruction(self):
        # Get the current desktop image
        current_image_url = self.prepare_head_image()
        
        # Step 1: Plan which object to grasp next based on initial and current images
        with timer("grasping instruction proposal", self.log_file):
            self.current_instruction = self.planner.request_task(
                task_name="grasping_instruction_proposal",
                vl_inputs={
                    "images": {
                        "initial_head_image": self.initial_image_url,
                        "current_head_image": current_image_url
                    },
                    "user_prompt": self.user_prompt
                }
            )
        self.log(f"Current instruction: {self.current_instruction}", message_type="outcome")


    def mark_bbox_planner(self):
        # Get the current desktop image for bounding box detection
        current_image_url = self.prepare_head_image()
        
        # Step 2: Mark bounding box for the selected object
        with timer("bounding box prediction", self.log_file):
            bbox_info = self.planner.request_task(
                task_name="bounding_box_prediction",
                vl_inputs={
                    "images": {
                        "current_head_image": current_image_url
                    },
                    "grasping_instruction": self.current_instruction
                }
            )
        bbox = bbox_info['bbox_2d']
        self.log(f"Bounding box marked by the planner: {bbox}.", message_type="outcome")
        bbox = np.array(bbox)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        img_with_bbox_filename = f"{timestamp}_head_image_with_bbox.png"
        self.show_and_save_image_with_bbox(self.third_color_image[..., ::-1], bbox, img_with_bbox_filename)
        return bbox


    def check_complete(self):
        # Get the current desktop image for completion check
        current_image_url = self.prepare_head_image()
        
        # Step 4: Check if the overall task is completed
        with timer("prompt completion check", self.log_file):
            task_completed = self.planner.request_task(
                task_name="prompt_completion_check",
                vl_inputs={
                    "images": {
                        "initial_head_image": self.initial_image_url,
                        "current_head_image": current_image_url
                    },
                    "user_prompt": self.user_prompt
                }
            )
            
        if task_completed:
            self.log(f"User prompt '{self.user_prompt}' is completed.", message_type="outcome")
        else:
            self.log(f"User prompt '{self.user_prompt}' is not completed, continuing to grasp.", message_type="outcome")
            
        return task_completed


    def show_and_save_image_with_bbox(self, image, bbox, filename):
        """Save and display image with bounding box
        
        Args:
            image: Original image
            bbox: Bounding box coordinates [x1, y1, x2, y2]
            filename: Filename to save
        """
        # Create an image with the same size as the original
        height, width = image.shape[:2]
        fig = plt.figure(figsize=(width/100, height/100), dpi=100)
        ax = plt.Axes(fig, [0., 0., 1., 1.])  # Create axes without margins
        ax.set_axis_off()
        fig.add_axes(ax)
        
        # Display image
        ax.imshow(image)
        
        # Get bounding box color and line width from config
        bbox_color = self.config['visualization']['bbox']['color']
        bbox_linewidth = self.config['visualization']['bbox']['linewidth']
        
        # Draw bounding box
        x1, y1, x2, y2 = bbox.astype(int)
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                            linewidth=bbox_linewidth, 
                            edgecolor=bbox_color, 
                            facecolor='none')
        ax.add_patch(rect)
        
        # Save image
        img_path = os.path.join(self.img_dir, filename)
        plt.savefig(img_path, bbox_inches='tight', pad_inches=0)
        
        # Display image
        plt.draw()
        plt.pause(0.5)
        plt.close(fig)
        
        self.log(f"Head camera image with bounding box saved.", message_type="info")


    def show_and_save_image_with_mask(self, image, mask, filename):
        """Save and display image with mask
        
        Args:
            image: Original image
            mask: Binary mask
            filename: Filename to save
        """
        # Create an image with the same size as the original
        height, width = image.shape[:2]
        fig = plt.figure(figsize=(width/100, height/100), dpi=100)
        ax = plt.Axes(fig, [0., 0., 1., 1.])  # Create axes without margins
        ax.set_axis_off()
        fig.add_axes(ax)
        
        # Display image
        ax.imshow(image)
        
        # Get mask color and random color settings from config
        mask_color = self.config['visualization']['mask']['color']
        
        # Display mask with configured color
        show_mask(mask, ax, color=mask_color)
        
        # Save image
        img_path = os.path.join(self.img_dir, filename)
        plt.savefig(img_path, bbox_inches='tight', pad_inches=0)
        
        # Display image
        plt.draw()
        plt.pause(0.5)
        plt.close(fig)
        
        self.log(f"Head camera image with mask saved.", message_type="info")


    def _build_sim_traj(self):
        """Builds and caches sim trajectory for --infer mode."""
        infer_id = int(self.args.infer)
        if infer_id not in (1, 2, 3):
            return

        sim_ts = float(self.sim.model.opt.timestep)

        # Get preset from sim_grasp.py
        try:
            arm_hand_grouped = sim_grasp.get_preset_traj(infer_id, sim_ts, group_size=6)
        except Exception as e:
            traceback.print_exc()
            print("[infer] Failed loading presets:", e)
            return

        self.arm_hand_grouped = arm_hand_grouped
        self.sim_step = 0
        self.sim_traj_ready = True

    def build_direct_trajectory(self, action_chunk, substeps_per_waypoint=3):
        """
        Builds smooth 60 FPS Franka+Shadow execution trajectory directly from
        the policy's predicted 13D action chunk (7D arm joint positions + 6D hand synergies).
        Expands 6D hand synergies to 18D Shadow Hand actuators and interpolates at 60 FPS.
        """
        with self.sim.data_lock:
            current_arm = self.sim.get_current_joint_angles()
            current_hand_18d = self.sim.last_hand_action_6d if len(self.sim.last_hand_action_6d) == 18 else self.sim._map_6d_to_18d(self.sim.get_last_6d_hand_action())

        waypoints = [np.concatenate([current_arm, current_hand_18d])]
        for act in action_chunk:
            arm_tar = act[:7]
            hand_tar_18d = self.sim._map_6d_to_18d(act[7:])
            waypoints.append(np.concatenate([arm_tar, hand_tar_18d]))
        waypoints = np.array(waypoints)

        traj = []
        for i in range(len(waypoints) - 1):
            for s in range(substeps_per_waypoint):
                alpha = s / float(substeps_per_waypoint)
                traj.append((1.0 - alpha) * waypoints[i] + alpha * waypoints[i + 1])
        traj.append(waypoints[-1])
        return np.array(traj, dtype=np.float32)

    def get_state(self, arm_joint_7d=None):
        """Gets the 13-DoF state vector for the policy."""
        if getattr(self.args, 'direct_policy', False):
            # Direct policy mode: Raw Franka Panda 7-DoF angles + Shadow Hand 6-DoF synergies
            if arm_joint_7d is None:
                arm_joint_7d = self.sim.get_current_joint_angles()
            right_hand_joint_6d = self.sim.get_last_6d_hand_action()
            return np.concatenate([arm_joint_7d, right_hand_joint_6d]).astype(np.float32)

        # Legacy RM75 mode (unscaled and signed)
        if arm_joint_7d is None:
            arm_joint_7d = self.sim.get_current_joint_angles()
        right_arm_joint_unscaled = self.unscale(arm_joint_7d,
                                        self.dof_lower_limits[:7], 
                                        self.dof_upper_limits[:7])
        
        right_arm_joint_unscaled[1] = -1 * right_arm_joint_unscaled[1]
        right_arm_joint_unscaled[2] = -1 * right_arm_joint_unscaled[2]
        right_arm_joint_unscaled[6] = -1 * right_arm_joint_unscaled[6]

        # Get 6D hand state (last commanded action)
        right_hand_joint_6d = self.sim.get_last_6d_hand_action()
        
        state = np.concatenate([right_arm_joint_unscaled, right_hand_joint_6d])
        return state

    def get_mask(self, head_image=None):
        """Updates the Cutie mask based on the provided head image."""
        if head_image is None:
            head_image = self.sim.get_camera_image('head_camera')
            
        with torch.no_grad():
            image_tensor = to_tensor(head_image.copy()).to(self.device).float()
            if self.cutie_initialized == False:
                # This uses self.mask from initialize_sam_cutie
                output_prob = self.processor.step(image_tensor, self.mask, objects=self.objects)
                self.cutie_initialized = True
            else:
                output_prob = self.processor.step(image_tensor)
            current_mask = self.processor.output_prob_to_mask(output_prob)
            current_mask_np = current_mask.cpu().numpy().astype(np.uint8)
        return current_mask_np

    def get_obs(self, state, mask, head_image, wrist_image):
        """Updates observation buffers with provided data."""
        # Convert MuJoCo RGB images to BGR because ObsEncoder internally flips BGR -> RGB
        head_bgr = head_image[..., ::-1].copy()
        wrist_bgr = wrist_image[..., ::-1].copy()

        # Create RGBM image
        self.third_color_image_with_mask = np.concatenate([
            head_bgr,
            mask[..., None]
        ], axis=-1)
        
        # Update buffers
        self.right_first_color_image_buffer = update_array(
            self.right_first_color_image_buffer, 
            wrist_bgr
        )
        self.third_color_image_buffer = update_array(
            self.third_color_image_buffer, 
            self.third_color_image_with_mask
        )
        self.state_buffer = update_array(self.state_buffer, state)
        
        obs = {
            "right_cam_img": self.right_first_color_image_buffer, 
            "rgbm": self.third_color_image_buffer, 
            "right_state": self.state_buffer
        }
        return obs
    

    def process_obs(self, env_obs, shape_meta):
        """Get observation dictionary, using torch for image processing"""
        obs_dict_np = {}
        obs_shape_meta = shape_meta['obs']
        
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            shape = attr.get('shape')

            if type == 'rgb':
                imgs_in = env_obs[key]
                rgb = torch.from_numpy(imgs_in[..., :3]).float()  # [T, H, W, 3]
                rgb = rgb.permute(0, 3, 1, 2)  # [T, 3, H, W]
                # Scale image
                rgb = F.interpolate(
                    rgb / 255.0,
                    size=(shape[1], shape[2]),
                    mode='bilinear',
                    align_corners=False
                )
                obs_dict_np[key] = rgb.numpy()

            elif type == 'rgbm':  # Process mask image
                imgs_in = env_obs[key]
                # Convert to torch tensor and adjust dimensions
                rgb = torch.from_numpy(imgs_in[..., :3]).float()  # [T, H, W, 3]
                mask = torch.from_numpy(imgs_in[..., 3:]).float()
                # Adjust channel order
                rgb = rgb.permute(0, 3, 1, 2)  # [T, 3, H, W]
                # Scale RGB
                rgb = F.interpolate(
                    rgb / 255.0,
                    size=(shape[1], shape[2]),  # Use the size specified in shape_meta
                    mode='bilinear',
                    align_corners=False
                )
                # Process mask
                mask = mask.permute(0, 3, 1, 2)  # [T, 1, H, W]
                mask = F.interpolate(
                    mask,
                    size=(shape[1], shape[2]),
                    mode='nearest'
                )
                mask = (mask > 0.5).float()
                # Combine RGB and mask
                out_imgs = torch.cat([rgb, mask], dim=1)  # [T, 4, H, W]
                obs_dict_np[key] = out_imgs.numpy()

            elif type == 'low_dim':
                obs_dict_np[key] = env_obs[key].astype(np.float32)
        
        return obs_dict_np


    def record_frame(self, state, action, right_cam_img, rgbm):
        """Record single frame data to buffer"""
        # Add to buffer
        self.right_cam_buffer.append(right_cam_img)
        self.rgbm_buffer.append(rgbm)
        self.state_buffer_save.append(state)
        self.action_buffer.append(action)
        
        # Prepare mask image matched to right_cam_img dimensions
        mask_img = rgbm[..., 3]  # Get mask channel
        rgbm_rgb = rgbm[..., :3]
        target_h, target_w = right_cam_img.shape[:2]
        if rgbm_rgb.shape[:2] != (target_h, target_w):
            rgbm_rgb = cv2.resize(rgbm_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
            mask_img = cv2.resize(mask_img, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        mask_colored = np.zeros_like(right_cam_img)  # Create colored mask
        mask_colored[mask_img > 0] = [0, 255, 0]  # Mark mask area as green
        
        # Create combined image and write (convert RGB -> BGR for OpenCV VideoWriter)
        combined_frame = np.hstack([
            right_cam_img[..., ::-1],  # Right camera image
            rgbm_rgb[..., ::-1],       # RGB part of RGBM
            mask_colored               # Colored mask
        ])
        self.video_writer.write(combined_frame)


    def scale(self, x, lower, upper):
        """
        Scale a list of angles from [-1, 1] to a specified range [lower, upper].

        Parameters:
        x (list or np.ndarray): List of angles in the range [-1, 1].
        lower (list or np.ndarray): Lower bounds for each angle.
        upper (list or np.ndarray): Upper bounds for each angle.

        Returns:
        np.ndarray: Scaled angles.
        """
        x = np.array(x, dtype=np.float32)
        lower = np.array(lower, dtype=np.float32)
        upper = np.array(upper, dtype=np.float32)

        if len(x.shape) > 1:
            lower = np.expand_dims(lower, axis=0)  # Shape (1, 7)
            upper = np.expand_dims(upper, axis=0)  # Shape (1, 7)

        return 0.5 * (x + 1.0) * (upper - lower) + lower


    def unscale(self, x, lower, upper):
        """
        Convert a list of scaled values to [-1, 1].

        Parameters:
        x (list of float): List of scaled values.
        lower (list of float): List of lower bounds for scaling.
        upper (list of float): List of upper bounds for scaling.
        
        Returns:
        list of float: List of unscaled values.
        """
        return [(xi - lower_i) * 2 / (upper_i - lower_i) - 1 for xi, lower_i, upper_i in zip(x, lower, upper)]


    def set_left_hand_open(self):
        pass


    def set_right_hand_open(self):
        """Opens the right hand by zeroing 6D hand actions in simulation."""
        self.sim.apply_action(self.sim.get_current_joint_angles(), np.zeros(6))

    def right_finish_reset(self):
        """Moves the sim robot to placement and then back to home."""
        self.log("Moving to placement joint angles...")
        self.move_to_target_joint_angle(self.right_placement_joint, step=0.05)
        
        # Open hand (by sending 0s for 6D hand action)
        current_arm_joints = self.sim.get_current_joint_angles()
        self.sim.apply_action(current_arm_joints, np.zeros(6))
        self.sim.step()
        
        self.log("Moving to return medium joint angles...")
        self.move_to_target_joint_angle(self.right_return_medium_joint, step=0.05)
        
        self.log("Moving to initial joint angles...")
        self.move_to_target_joint_angle(self.right_init_qpos, step=0.05)

    def move_to_target_joint_angle(self, target_joint_angle, step=None):
        """Linearly interpolates to a target joint angle in simulation."""
        if step is None:
            step = self.config['control']['arm_trajectory']['interpolation_step']
        
        current_joints = self.sim.get_current_joint_angles()
        points_7d = np.array([current_joints, target_joint_angle])
        dist = np.linalg.norm(target_joint_angle - current_joints)
        num_steps = max(int(dist / step), 10)

        arm_traj_interp = cubic_spline_interpolation_7d(points_7d, step=(1 / num_steps))
        hand_action_6d = self.sim.get_last_6d_hand_action()

        for joint_pos in arm_traj_interp:
            self.sim.apply_action(joint_pos, hand_action_6d)
            self.sim.step()
            time.sleep(0.001)

        self.sim.apply_action(target_joint_angle, hand_action_6d)
        self.sim.step()


    def reset_flags(self):
        self.init_low_level_control = True
        self.target_right_arm_joint = np.array(self.right_init_qpos)[None, :]
        self.update_target = True
        self.in_post_run = False
        self.episode_start = time.time()
        self.consecutive_failed_attempts = 0

    
    def prepare_head_image(self, img=None):
        if img:
            head_image = img
        else:
            head_image = self.sim.get_camera_image('head_camera')
        processed_image = preprocess_img(head_image[..., ::-1])
        return get_image_url(processed_image)


    def log(self, message, message_type = None):
        log(message, message_type, self.log_file)


    def save_image(self, image, filename):
        """Saves a provided RGB image as a true-color PNG."""
        if not hasattr(self, 'img_dir'):
            return
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        img_path = os.path.join(self.img_dir, f"{timestamp}_{filename}.png")
        cv2.imwrite(img_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


    def close_episode(self):
        """Save data for the entire episode"""
        if not getattr(self, 'episode_active', False):
            return
        self.episode_active = False
        if self.args.save_deployment_data:
            # Convert lists to numpy arrays
            right_cam_array = np.array(self.right_cam_buffer)
            rgbm_array = np.array(self.rgbm_buffer)
            state_array = np.array(self.state_buffer_save)
            action_array = np.array(self.action_buffer)
            
            # Save h5 file in the current episode directory
            h5_path = os.path.join(self.current_episode_dir, "data.h5")
            
            with h5py.File(h5_path, 'w') as f:
                f.create_dataset('right_cam_img', data=right_cam_array)
                f.create_dataset('rgbm', data=rgbm_array)
                f.create_dataset('state', data=state_array)
                f.create_dataset('action', data=action_array)

            self.log(f"Total number of frames in this episode: {len(self.right_cam_buffer)}.", message_type="info")
            
            # Close video writer and create new one
            self.video_writer.release()
        
        self.log("Episode ends.", message_type="info")

        self.log_file.close()

    def close(self):
        try:
            self.running = False # Signal threads to stop
            
            # Wait for logic threads
            if hasattr(self, 'keyboard_listener_thread'):
                self.keyboard_listener_thread.join(timeout=1)
            if hasattr(self, 'check_grasp_success_thread'):
                self.check_grasp_success_thread.join(timeout=1)
            if hasattr(self, 'monitor_execution_time_thread'):
                self.monitor_execution_time_thread.join(timeout=1)
            
            # Close the simulation interface
            self.sim.close()

        except Exception as e:
            print(f"Error during close: {str(e)}")
        finally:
            print("System shutdown complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='DexGraspVLA Inference')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to custom checkpoint file (e.g. checkpoints/latest.ckpt or colab_best.ckpt).')
    parser.add_argument('--direct_policy', action='store_true', default=False,
                        help='Direct Franka+Shadow policy execution (bypasses RM75 compatibility layer).')
    parser.add_argument('--manual', action='store_true', help='Manually select the target object.')
    parser.add_argument('--gen_attn_map', action='store_true', help='Generate attention maps.')
    parser.add_argument('--save_deployment_data', action='store_true', help='Save deployment data.')
    parser.add_argument("--infer", type=int, default=0,
                    help="Scene object placement preset: "
                         "1=soda1, 2=soda2, 3=chips, 0=default scene.")
    parser.add_argument("--preset_override", action='store_true',
                    help="Use legacy hardcoded keyframe trajectory override instead of RobotCompatibilityInterface.")
    parser.add_argument('--soda_pos', type=float, nargs=2, default=None,
                        help="Custom (x, y) coordinates for soda can, e.g. --soda_pos 0.25 -0.10")
    parser.add_argument('--chips_pos', type=float, nargs=2, default=None,
                        help="Custom (x, y) coordinates for chips packet, e.g. --chips_pos 0.25 0.15")
    parser.add_argument('--random_pos', action='store_true',
                        help="Randomize object positions on the table within reachable bounds.")
    args = parser.parse_args()
    system = RoboticsSystem(args)
    system.run()
    system.close()
