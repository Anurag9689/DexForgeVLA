#!/usr/bin/env python3
"""
DexGraspVLA - Scene & Camera 6-DoF Pose Tuner
=====================================================
Interactive interface to inspect, adjust, and persist 6-DoF position
and orientation (Euler angles / Quaternions) for any object, mount,
or camera body in `franka_shadow_scene.xml`.

Features:
  - Full Free Orbit 3D Camera with 360° rotation, tilt, zoom, and auto-target tracking
  - 5 Viewpoint Presets (Focus Mount, Isometric, Top-Down, Front View, Side View)
  - Thread-safe offscreen GPU EGL rendering with zero GLX / X11 collision
  - Millimeter-precision 6-DoF sliders & nudge controls
  - 1-Click XML persistence with safe automatic backups

Usage:
  1. Interactive Web GUI (Recommended):
     python scene_pose_tuner.py
     python scene_pose_tuner.py --port 7860

  2. Native MuJoCo 3D Viewer (Mouse Drag-to-Orbit):
     python scene_pose_tuner.py --viewer

  3. Command Line Interface (CLI):
     python scene_pose_tuner.py --list-bodies
     python scene_pose_tuner.py --body wrist_camera_mount --info
     python scene_pose_tuner.py --body wrist_camera_mount --pos -0.07 0.08 0.15 --rpy 50 20 45 --save

  4. Native OpenCV Window (with hotkeys):
     python scene_pose_tuner.py --opencv --body wrist_camera_mount
"""

import os
import sys

# Ensure offscreen GPU EGL backend is default before importing/initializing mujoco
# This prevents glXMakeCurrent / X11 BadAccess errors across Gradio worker threads.
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import re
import shutil
import time
import argparse
import threading
import queue
from datetime import datetime
import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation as R

# Monkey-patch Gradio 6 Slider and Number components to safely handle string numeric inputs
# and automatically clamp out-of-bounds values instead of throwing unhandled exceptions.
def _patch_gradio_numeric_preprocess():
    try:
        import gradio.components.slider as s
        import gradio.components.number as n

        def make_safe(orig_func):
            def safe_preprocess(self, payload):
                if payload is not None:
                    try:
                        payload = float(payload)
                        if hasattr(self, "minimum") and self.minimum is not None and payload < self.minimum:
                            payload = float(self.minimum)
                        if hasattr(self, "maximum") and self.maximum is not None and payload > self.maximum:
                            payload = float(self.maximum)
                    except (ValueError, TypeError):
                        pass
                return orig_func(self, payload)
            return safe_preprocess

        s.Slider.preprocess = make_safe(s.Slider.preprocess)
        n.Number.preprocess = make_safe(n.Number.preprocess)
    except Exception:
        pass

_patch_gradio_numeric_preprocess()

# Default scene XML
DEFAULT_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_shadow_scene.xml")

# Priority bodies for user convenience
PRIORITY_BODIES = [
    "wrist_camera_mount",
    "head_camera_mount",
    "soda_can",
    "chips_packet",
    "robot_stand",
    "bin_base",
    "workbench_base1",
    "workbench_base4"
]

# Mapping from body names to associated child cameras
BODY_CAMERA_MAP = {
    "wrist_camera_mount": "wrist_camera",
    "head_camera_mount": "head_camera",
    "head_camera_module": "head_camera",
    "head_pan_body": "head_camera",
    "head_tilt_body": "head_camera",
    "camera_roll_fix": "head_camera"
}


class DedicatedRenderer:
    """Thread-safe rendering worker that hosts the OpenGL context on a single dedicated thread."""

    def __init__(self, model, height=480, width=640):
        self.model = model
        self.height = height
        self.width = width
        self.cmd_queue = queue.Queue()
        self.running = True
        self.worker_thread = threading.Thread(target=self._run, name="MjDedicatedRenderer", daemon=True)
        self.worker_thread.start()

    def _run(self):
        try:
            renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        except Exception:
            # Fallback to osmesa software rendering if EGL encounters hardware constraints
            os.environ["MUJOCO_GL"] = "osmesa"
            renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)

        while self.running:
            item = self.cmd_queue.get()
            if item is None:
                break
            data, cam, res_queue = item
            try:
                renderer.update_scene(data, camera=cam)
                img = renderer.render()
                res_queue.put((True, img))
            except Exception as e:
                res_queue.put((False, e))

        try:
            renderer.close()
        except Exception:
            pass

    def render(self, data, cam=None):
        res_queue = queue.Queue()
        self.cmd_queue.put((data, cam, res_queue))
        success, res = res_queue.get()
        if not success:
            raise res
        return res

    def reload_model(self, model):
        self.close()
        self.model = model
        self.cmd_queue = queue.Queue()
        self.running = True
        self.worker_thread = threading.Thread(target=self._run, name="MjDedicatedRenderer", daemon=True)
        self.worker_thread.start()

    def close(self):
        self.running = False
        self.cmd_queue.put(None)
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)


class ScenePoseManager:
    """Manages MuJoCo scene loading, kinematic manipulation, rendering, and XML persistence."""

    def __init__(self, xml_path=DEFAULT_XML):
        self.xml_path = os.path.abspath(xml_path)
        if not os.path.exists(self.xml_path):
            raise FileNotFoundError(f"Scene XML not found: {self.xml_path}")

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        
        # Reset to home keyframe if available
        try:
            key_id = self.model.key("home").id
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        except Exception:
            pass
            
        mujoco.mj_forward(self.model, self.data)

        # Store initial poses for reset capability
        self.initial_poses = {}
        self.all_bodies = []
        for i in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if name and name != "world":
                self.all_bodies.append(name)
                pos = self.model.body_pos[i].copy()
                quat = self.model.body_quat[i].copy()
                self.initial_poses[name] = (pos, quat)

        # Sort bodies with priority items first
        self.sorted_bodies = [b for b in PRIORITY_BODIES if b in self.all_bodies]
        self.sorted_bodies += [b for b in sorted(self.all_bodies) if b not in self.sorted_bodies]

        # Thread-safe dedicated renderer
        self.renderer = DedicatedRenderer(self.model, height=480, width=640)

        # Configurable 3D Free Orbit Overview Camera
        self.overview_cam = mujoco.MjvCamera()
        self.overview_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.overview_cam.distance = 1.45
        self.overview_cam.azimuth = 135.0
        self.overview_cam.elevation = -22.0
        self.overview_cam.lookat = np.array([0.0, 0.0, 0.22], dtype=np.float64)

    def __del__(self):
        try:
            if hasattr(self, "renderer"):
                self.renderer.close()
        except Exception:
            pass

    def update_overview_camera(self, azimuth=None, elevation=None, distance=None, lookat=None, focus_body=None):
        """Updates the free overview camera position, orbit, zoom, or body focus."""
        if focus_body is not None and focus_body in self.all_bodies:
            b_id = self.model.body(focus_body).id
            self.overview_cam.lookat = self.data.xpos[b_id].copy()
        elif lookat is not None:
            self.overview_cam.lookat = np.array(lookat, dtype=np.float64)

        if azimuth is not None:
            self.overview_cam.azimuth = float(azimuth)
        if elevation is not None:
            self.overview_cam.elevation = float(elevation)
        if distance is not None:
            self.overview_cam.distance = float(distance)

    def get_body_info(self, body_name):
        """Returns 6-DoF pose and structural metadata for the specified body."""
        if body_name not in self.all_bodies:
            raise ValueError(f"Body '{body_name}' not found in scene.")

        b_id = self.model.body(body_name).id
        parent_id = self.model.body_parentid[b_id]
        parent_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, parent_id) if parent_id >= 0 else "world"

        pos = self.model.body_pos[b_id].copy()
        quat = self.model.body_quat[b_id].copy()  # [w, x, y, z]

        # Scipy uses [x, y, z, w]
        rot = R.from_quat([quat[1], quat[2], quat[3], quat[0]])
        rpy_deg = rot.as_euler("xyz", degrees=True)

        jnt_num = self.model.body_jntnum[b_id]
        is_free = False
        if jnt_num > 0:
            jnt_adr = self.model.body_jntadr[b_id]
            is_free = (self.model.jnt_type[jnt_adr] == mujoco.mjtJoint.mjJNT_FREE)

        has_cam = BODY_CAMERA_MAP.get(body_name, None)

        return {
            "name": body_name,
            "id": b_id,
            "parent": parent_name,
            "pos": pos,
            "rpy": rpy_deg,
            "quat": quat,
            "is_free": is_free,
            "camera": has_cam
        }

    def set_body_pose(self, body_name, pos, rpy_deg):
        """Applies 6-DoF position and Euler rotation (degrees) to the body in memory."""
        b_id = self.model.body(body_name).id
        rot = R.from_euler("xyz", rpy_deg, degrees=True)
        q = rot.as_quat()  # [x, y, z, w]
        mj_quat = np.array([q[3], q[0], q[1], q[2]])  # [w, x, y, z]

        self.model.body_pos[b_id] = pos
        self.model.body_quat[b_id] = mj_quat

        # If body has a free joint, also sync its runtime qpos
        jnt_num = self.model.body_jntnum[b_id]
        if jnt_num > 0:
            jnt_adr = self.model.body_jntadr[b_id]
            if self.model.jnt_type[jnt_adr] == mujoco.mjtJoint.mjJNT_FREE:
                qpos_adr = self.model.jnt_qposadr[jnt_adr]
                self.data.qpos[qpos_adr : qpos_adr + 3] = pos
                self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = mj_quat

        mujoco.mj_forward(self.model, self.data)
        return mj_quat

    def reset_body(self, body_name):
        """Restores the initial pose captured when the manager was initialized."""
        if body_name in self.initial_poses:
            init_pos, init_quat = self.initial_poses[body_name]
            rot = R.from_quat([init_quat[1], init_quat[2], init_quat[3], init_quat[0]])
            rpy_deg = rot.as_euler("xyz", degrees=True)
            self.set_body_pose(body_name, init_pos, rpy_deg)
            return init_pos, rpy_deg, init_quat
        return None

    def render_views(self, body_name, autocenter=False):
        """Renders the relevant perspective views for the selected body via the dedicated renderer."""
        if autocenter and body_name in self.all_bodies:
            b_id = self.model.body(body_name).id
            self.overview_cam.lookat = self.data.xpos[b_id].copy()

        views = {}

        # 1. Target POV Camera (if camera mount or associated camera exists)
        cam_name = BODY_CAMERA_MAP.get(body_name, None)
        if cam_name is None and body_name.startswith("wrist"):
            cam_name = "wrist_camera"
        elif cam_name is None and body_name.startswith("head"):
            cam_name = "head_camera"

        if cam_name:
            views["target_pov"] = self.renderer.render(self.data, cam=cam_name)
            views["target_pov_name"] = f"Camera POV: {cam_name}"
        else:
            # For objects, render from wrist camera so user can inspect grasping view
            views["target_pov"] = self.renderer.render(self.data, cam="wrist_camera")
            views["target_pov_name"] = "Wrist Camera View (Target Object)"

        # 2. 3D External Free Orbit Overview
        views["overview"] = self.renderer.render(self.data, cam=self.overview_cam)

        # 3. Head Camera View (Primary observer)
        views["head_cam"] = self.renderer.render(self.data, cam="head_camera")

        return views

    def generate_xml_snippet(self, body_name, pos, mj_quat):
        """Generates the updated XML body tag string."""
        with open(self.xml_path, "r") as f:
            content = f.read()

        pattern = rf'(<body\s+[^>]*name=[\"\']{re.escape(body_name)}[\"\'][^>]*>)'
        match = re.search(pattern, content)
        if not match:
            return f'<body name="{body_name}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" quat="{mj_quat[0]:.5f} {mj_quat[1]:.5f} {mj_quat[2]:.5f} {mj_quat[3]:.5f}">'

        tag = match.group(0)
        for attr in ["pos", "quat", "euler", "axisangle", "xyaxes", "zaxis"]:
            tag = re.sub(rf'\s+{attr}=[\"\'][^\"\']*[\"\']', '', tag)

        pos_str = f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"
        quat_str = f"{mj_quat[0]:.5f} {mj_quat[1]:.5f} {mj_quat[2]:.5f} {mj_quat[3]:.5f}"
        new_tag = tag[:-1] + f' pos="{pos_str}" quat="{quat_str}">'
        return new_tag

    def save_to_xml(self, body_name, pos, mj_quat):
        """Creates a timestamped backup and overwrites franka_shadow_scene.xml with new body pose."""
        # 1. Create backup
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = f"{self.xml_path}.bak_{timestamp}"
        shutil.copyfile(self.xml_path, backup_path)

        # 2. Read content and update body tag
        with open(self.xml_path, "r") as f:
            content = f.read()

        pattern = rf'(<body\s+[^>]*name=[\"\']{re.escape(body_name)}[\"\'][^>]*>)'
        match = re.search(pattern, content)
        if not match:
            raise ValueError(f"Could not locate <body name='{body_name}'> in {self.xml_path}")

        tag = match.group(0)
        for attr in ["pos", "quat", "euler", "axisangle", "xyaxes", "zaxis"]:
            tag = re.sub(rf'\s+{attr}=[\"\'][^\"\']*[\"\']', '', tag)

        pos_str = f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"
        quat_str = f"{mj_quat[0]:.5f} {mj_quat[1]:.5f} {mj_quat[2]:.5f} {mj_quat[3]:.5f}"
        new_tag = tag[:-1] + f' pos="{pos_str}" quat="{quat_str}">'

        updated_content = content[:match.start()] + new_tag + content[match.end():]

        # 3. Test compile updated content before writing to disk
        test_model = mujoco.MjModel.from_xml_string(updated_content)
        assert test_model.nbody > 0, "Failed to compile updated XML string."

        # 4. Write back to disk
        with open(self.xml_path, "w") as f:
            f.write(updated_content)

        # 5. Reload model cleanly
        self.model = test_model
        self.data = mujoco.MjData(self.model)
        self.renderer.reload_model(self.model)
        mujoco.mj_forward(self.model, self.data)

        # Update initial pose for this body to the newly saved pose
        self.initial_poses[body_name] = (pos.copy(), mj_quat.copy())

        return backup_path, new_tag


# ---------------------------------------------------------------------------
# Gradio Web GUI with Interactive 3D Free Camera Viewport
# ---------------------------------------------------------------------------

def launch_gradio_app(manager, port=7860, share=False):
    import gradio as gr

    custom_css = """
    .gradio-container { max-width: 1420px !important; margin: auto !important; }
    .status-box { font-family: monospace; font-size: 0.88rem; }
    .camera-control-box { background: rgba(0, 0, 0, 0.03); border-radius: 8px; padding: 12px; margin-top: 8px; }
    """

    with gr.Blocks(title="DexGraspVLA - Scene Pose Tuner") as demo:
        gr.Markdown(
            """
            # 🦾 DexGraspVLA Scene Pose & Camera Tuner
            Interactive 6-DoF position and rotation tuner for cameras (`wrist_camera_mount`, `head_camera_mount`)
            and scene objects in `franka_shadow_scene.xml`. Features a full **3D Free Orbit Overview Camera** with 360° rotation, tilt, zoom, and instant focus presets.
            """
        )

        with gr.Row():
            # Left Column: 6-DoF Controls
            with gr.Column(scale=5):
                with gr.Group():
                    gr.Markdown("### 🎯 Target Selection")
                    body_dropdown = gr.Dropdown(
                        choices=manager.sorted_bodies,
                        value="wrist_camera_mount",
                        label="Select Body / Mount to Adjust",
                        interactive=True
                    )
                    body_meta_info = gr.Markdown("Parent: `link7` | Type: `Fixed Mount` | Attached Camera: `wrist_camera`")

                with gr.Group():
                    gr.Markdown("### 📍 Position (Meters)")
                    with gr.Row():
                        slider_x = gr.Slider(-1.5, 1.5, value=-0.07, step=0.002, label="X (Forward / Back)", interactive=True)
                        slider_y = gr.Slider(-1.5, 1.5, value=0.07, step=0.002, label="Y (Left / Right)", interactive=True)
                        slider_z = gr.Slider(-0.5, 1.5, value=0.14, step=0.002, label="Z (Up / Down)", interactive=True)

                with gr.Group():
                    gr.Markdown("### 🔄 Orientation (Euler Angles - Degrees)")
                    with gr.Row():
                        slider_roll = gr.Slider(-180.0, 180.0, value=50.0, step=0.5, label="Roll (X-axis)", interactive=True)
                        slider_pitch = gr.Slider(-180.0, 180.0, value=22.0, step=0.5, label="Pitch (Y-axis)", interactive=True)
                        slider_yaw = gr.Slider(-180.0, 180.0, value=45.0, step=0.5, label="Yaw (Z-axis)", interactive=True)

                with gr.Group():
                    gr.Markdown("### 🕹️ Quick Nudge Controls")
                    with gr.Row():
                        pos_step = gr.Radio(["1 mm", "5 mm", "10 mm", "50 mm"], value="5 mm", label="Position Step Size")
                        rot_step = gr.Radio(["1°", "5°", "15°", "45°"], value="5°", label="Rotation Step Size")
                    
                    gr.Markdown("**Position Nudges:**")
                    with gr.Row():
                        btn_sub_x = gr.Button("-X")
                        btn_add_x = gr.Button("+X")
                        btn_sub_y = gr.Button("-Y")
                        btn_add_y = gr.Button("+Y")
                        btn_sub_z = gr.Button("-Z")
                        btn_add_z = gr.Button("+Z")

                    gr.Markdown("**Rotation Nudges:**")
                    with gr.Row():
                        btn_sub_roll = gr.Button("-Roll")
                        btn_add_roll = gr.Button("+Roll")
                        btn_sub_pitch = gr.Button("-Pitch")
                        btn_add_pitch = gr.Button("+Pitch")
                        btn_sub_yaw = gr.Button("-Yaw")
                        btn_add_yaw = gr.Button("+Yaw")

                with gr.Group():
                    gr.Markdown("### 💾 Persistence & Actions")
                    with gr.Row():
                        btn_save = gr.Button("💾 Save Changes to XML", variant="primary")
                        btn_reset = gr.Button("↩️ Reset to Initial", variant="secondary")
                        btn_reload = gr.Button("🔄 Reload XML from Disk", variant="secondary")

                    xml_snippet_box = gr.Textbox(
                        label="Generated XML Body Tag",
                        lines=2,
                        interactive=False,
                        elem_classes=["status-box"]
                    )
                    status_log = gr.Markdown("Ready. Select a body or drag sliders to adjust pose.")

            # Right Column: Visual Previews & Free Camera Viewport
            with gr.Column(scale=7):
                with gr.Group():
                    gr.Markdown("### 📷 Live Visual Previews")
                    with gr.Tabs():
                        # Tab 1: 3D Free Orbit Overview
                        with gr.TabItem("🌐 3D Free Overview Camera"):
                            img_overview = gr.Image(label="3D Free Orbit Viewport", interactive=False, height=360)

                            with gr.Group(elem_classes=["camera-control-box"]):
                                gr.Markdown("#### 🎥 Free Camera Presets")
                                with gr.Row():
                                    btn_cam_focus = gr.Button("🎯 Focus Mount", size="sm", variant="primary")
                                    btn_cam_iso = gr.Button("🌐 Isometric", size="sm")
                                    btn_cam_top = gr.Button("🛰️ Top-Down", size="sm")
                                    btn_cam_front = gr.Button("👁️ Front View", size="sm")
                                    btn_cam_side = gr.Button("📐 Side View", size="sm")

                                gr.Markdown("#### 🔄 Free Orbit, Tilt & Zoom Controls")
                                with gr.Row():
                                    cam_azimuth = gr.Slider(0.0, 360.0, value=135.0, step=2.0, label="Orbit Angle (Azimuth: 0°-360°)", interactive=True)
                                    cam_elevation = gr.Slider(-90.0, 90.0, value=-22.0, step=2.0, label="Tilt Angle (Elevation: -90° to +90°)", interactive=True)
                                    cam_distance = gr.Slider(0.2, 3.5, value=1.45, step=0.02, label="Zoom (Distance: 0.2m to 3.5m)", interactive=True)

                                with gr.Row():
                                    btn_orb_left = gr.Button("◀ Orbit -15°", size="sm")
                                    btn_orb_right = gr.Button("Orbit +15° ▶", size="sm")
                                    btn_tilt_up = gr.Button("▲ Tilt Up 10°", size="sm")
                                    btn_tilt_down = gr.Button("▼ Tilt Down 10°", size="sm")
                                    btn_zoom_in = gr.Button("🔍+ Zoom In", size="sm")
                                    btn_zoom_out = gr.Button("🔍- Zoom Out", size="sm")

                                with gr.Row():
                                    cam_autocenter = gr.Checkbox(value=True, label="🎯 Auto-Track Target (Keep selected body in center as you move it)", interactive=True)

                                with gr.Accordion("🧭 Manual Look-At Target (Pan Coordinates)", open=False):
                                    with gr.Row():
                                        lookat_x = gr.Slider(-1.5, 1.5, value=0.0, step=0.02, label="LookAt X (Center X)")
                                        lookat_y = gr.Slider(-1.5, 1.5, value=0.0, step=0.02, label="LookAt Y (Center Y)")
                                        lookat_z = gr.Slider(-0.5, 1.5, value=0.22, step=0.02, label="LookAt Z (Center Z)")

                        # Tab 2: Target POV Camera
                        with gr.TabItem("📷 Target POV Camera"):
                            img_pov = gr.Image(label="Live Camera Feed", interactive=False, height=360)

                        # Tab 3: Head Camera
                        with gr.TabItem("👁️ Head Camera"):
                            img_head = gr.Image(label="Head Camera (Observer)", interactive=False, height=360)

                    with gr.Row():
                        gr.Markdown("💡 *Tip: Click 'Focus Mount' to instantly zoom directly onto the camera mount or selected object.*")

        # --- Event Handlers ---

        def on_body_change(body_name, autocenter):
            info = manager.get_body_info(body_name)
            pos = info["pos"]
            rpy = info["rpy"]
            mj_quat = info["quat"]

            if autocenter:
                manager.update_overview_camera(focus_body=body_name)

            views = manager.render_views(body_name, autocenter=autocenter)
            meta_str = f"Parent: `{info['parent']}` | Free Joint: `{info['is_free']}` | Camera: `{info['camera'] or 'None'}`"
            snippet = manager.generate_xml_snippet(body_name, pos, mj_quat)
            status = f"Switched to body: **{body_name}**"

            return (
                float(pos[0]), float(pos[1]), float(pos[2]),
                float(rpy[0]), float(rpy[1]), float(rpy[2]),
                meta_str,
                views["target_pov"],
                views["overview"],
                views["head_cam"],
                snippet,
                status
            )

        def on_slider_update(body_name, x, y, z, roll, pitch, yaw, autocenter):
            pos = np.array([float(x), float(y), float(z)], dtype=np.float64)
            rpy = np.array([float(roll), float(pitch), float(yaw)], dtype=np.float64)
            mj_quat = manager.set_body_pose(body_name, pos, rpy)

            views = manager.render_views(body_name, autocenter=autocenter)
            snippet = manager.generate_xml_snippet(body_name, pos, mj_quat)
            status = f"Updated **{body_name}** | Pos: [{float(x):.3f}, {float(y):.3f}, {float(z):.3f}] | RPY: [{float(roll):.1f}°, {float(pitch):.1f}°, {float(yaw):.1f}°]"

            return (
                views["target_pov"],
                views["overview"],
                views["head_cam"],
                snippet,
                status
            )

        # Free Camera Orbit / Zoom Handler
        def on_camera_change(body_name, azimuth, elevation, distance, autocenter, lx, ly, lz):
            if autocenter and body_name in manager.all_bodies:
                b_id = manager.model.body(body_name).id
                lookat = manager.data.xpos[b_id].copy()
            else:
                lookat = [float(lx), float(ly), float(lz)]

            manager.update_overview_camera(
                azimuth=float(azimuth),
                elevation=float(elevation),
                distance=float(distance),
                lookat=lookat
            )
            views = manager.render_views(body_name, autocenter=False)
            return views["overview"]

        # Camera Presets
        def apply_cam_preset(preset_name, body_name):
            if preset_name == "focus":
                b_id = manager.model.body(body_name).id
                lookat = manager.data.xpos[b_id].copy()
                az = 135.0
                el = -20.0
                dist = 0.45
            elif preset_name == "isometric":
                lookat = [0.0, 0.0, 0.22]
                az = 135.0
                el = -22.0
                dist = 1.45
            elif preset_name == "top_down":
                lookat = [0.0, 0.0, 0.05]
                az = 90.0
                el = -88.0
                dist = 1.25
            elif preset_name == "front":
                lookat = [0.0, 0.0, 0.15]
                az = 90.0
                el = -12.0
                dist = 1.20
            elif preset_name == "side":
                lookat = [0.0, 0.0, 0.15]
                az = 0.0
                el = -12.0
                dist = 1.20
            else:
                return [gr.update()] * 5

            manager.update_overview_camera(azimuth=az, elevation=el, distance=dist, lookat=lookat)
            views = manager.render_views(body_name, autocenter=False)
            return (
                float(az),
                float(el),
                float(dist),
                float(lookat[0]),
                float(lookat[1]),
                float(lookat[2]),
                views["overview"]
            )

        # Step Parse Helper
        def parse_step(pos_str, rot_str):
            p_map = {"1 mm": 0.001, "5 mm": 0.005, "10 mm": 0.010, "50 mm": 0.050}
            r_map = {"1°": 1.0, "5°": 5.0, "15°": 15.0, "45°": 45.0}
            return p_map.get(pos_str, 0.005), r_map.get(rot_str, 5.0)

        # Nudge Position Helpers
        def nudge_x(val, sign, pos_str):
            dp, _ = parse_step(pos_str, "")
            return float(round(float(val) + sign * dp, 4))

        def nudge_y(val, sign, pos_str):
            dp, _ = parse_step(pos_str, "")
            return float(round(float(val) + sign * dp, 4))

        def nudge_z(val, sign, pos_str):
            dp, _ = parse_step(pos_str, "")
            return float(round(float(val) + sign * dp, 4))

        # Nudge Rotation Helpers
        def nudge_rot(val, sign, rot_str):
            _, dr = parse_step("", rot_str)
            new_val = float(val) + sign * dr
            if new_val > 180.0: new_val -= 360.0
            if new_val < -180.0: new_val += 360.0
            return float(round(new_val, 1))

        # Camera Nudges
        def nudge_cam_az(az, delta):
            new_az = (float(az) + delta) % 360.0
            return float(round(new_az, 1))

        def nudge_cam_el(el, delta):
            new_el = np.clip(float(el) + delta, -90.0, 90.0)
            return float(round(new_el, 1))

        def nudge_cam_dist(dist, factor):
            new_d = np.clip(float(dist) * factor, 0.20, 3.50)
            return float(round(new_d, 2))

        # Bind 6-DoF Sliders
        slider_inputs = [body_dropdown, slider_x, slider_y, slider_z, slider_roll, slider_pitch, slider_yaw, cam_autocenter]
        slider_outputs = [img_pov, img_overview, img_head, xml_snippet_box, status_log]

        for s in [slider_x, slider_y, slider_z, slider_roll, slider_pitch, slider_yaw]:
            s.change(on_slider_update, inputs=slider_inputs, outputs=slider_outputs)

        # Bind Body Dropdown
        body_dropdown.change(
            on_body_change,
            inputs=[body_dropdown, cam_autocenter],
            outputs=[
                slider_x, slider_y, slider_z,
                slider_roll, slider_pitch, slider_yaw,
                body_meta_info,
                img_pov, img_overview, img_head,
                xml_snippet_box, status_log
            ]
        )

        # Bind Free Camera Orbit & Zoom Sliders
        cam_inputs = [body_dropdown, cam_azimuth, cam_elevation, cam_distance, cam_autocenter, lookat_x, lookat_y, lookat_z]
        for c in [cam_azimuth, cam_elevation, cam_distance, cam_autocenter, lookat_x, lookat_y, lookat_z]:
            c.change(on_camera_change, inputs=cam_inputs, outputs=[img_overview])

        # Bind Camera Preset Buttons
        cam_preset_outputs = [cam_azimuth, cam_elevation, cam_distance, lookat_x, lookat_y, lookat_z, img_overview]
        btn_cam_focus.click(lambda b: apply_cam_preset("focus", b), inputs=[body_dropdown], outputs=cam_preset_outputs)
        btn_cam_iso.click(lambda b: apply_cam_preset("isometric", b), inputs=[body_dropdown], outputs=cam_preset_outputs)
        btn_cam_top.click(lambda b: apply_cam_preset("top_down", b), inputs=[body_dropdown], outputs=cam_preset_outputs)
        btn_cam_front.click(lambda b: apply_cam_preset("front", b), inputs=[body_dropdown], outputs=cam_preset_outputs)
        btn_cam_side.click(lambda b: apply_cam_preset("side", b), inputs=[body_dropdown], outputs=cam_preset_outputs)

        # Bind Camera Nudge Buttons
        btn_orb_left.click(lambda az: nudge_cam_az(az, -15.0), inputs=[cam_azimuth], outputs=[cam_azimuth])
        btn_orb_right.click(lambda az: nudge_cam_az(az, 15.0), inputs=[cam_azimuth], outputs=[cam_azimuth])
        btn_tilt_up.click(lambda el: nudge_cam_el(el, 10.0), inputs=[cam_elevation], outputs=[cam_elevation])
        btn_tilt_down.click(lambda el: nudge_cam_el(el, -10.0), inputs=[cam_elevation], outputs=[cam_elevation])
        btn_zoom_in.click(lambda d: nudge_cam_dist(d, 0.85), inputs=[cam_distance], outputs=[cam_distance])
        btn_zoom_out.click(lambda d: nudge_cam_dist(d, 1.15), inputs=[cam_distance], outputs=[cam_distance])

        # Bind 6-DoF Nudge Buttons
        btn_sub_x.click(lambda v, ps: nudge_x(v, -1, ps), inputs=[slider_x, pos_step], outputs=[slider_x])
        btn_add_x.click(lambda v, ps: nudge_x(v, 1, ps), inputs=[slider_x, pos_step], outputs=[slider_x])
        btn_sub_y.click(lambda v, ps: nudge_y(v, -1, ps), inputs=[slider_y, pos_step], outputs=[slider_y])
        btn_add_y.click(lambda v, ps: nudge_y(v, 1, ps), inputs=[slider_y, pos_step], outputs=[slider_y])
        btn_sub_z.click(lambda v, ps: nudge_z(v, -1, ps), inputs=[slider_z, pos_step], outputs=[slider_z])
        btn_add_z.click(lambda v, ps: nudge_z(v, 1, ps), inputs=[slider_z, pos_step], outputs=[slider_z])

        btn_sub_roll.click(lambda v, rs: nudge_rot(v, -1, rs), inputs=[slider_roll, rot_step], outputs=[slider_roll])
        btn_add_roll.click(lambda v, rs: nudge_rot(v, 1, rs), inputs=[slider_roll, rot_step], outputs=[slider_roll])
        btn_sub_pitch.click(lambda v, rs: nudge_rot(v, -1, rs), inputs=[slider_pitch, rot_step], outputs=[slider_pitch])
        btn_add_pitch.click(lambda v, rs: nudge_rot(v, 1, rs), inputs=[slider_pitch, rot_step], outputs=[slider_pitch])
        btn_sub_yaw.click(lambda v, rs: nudge_rot(v, -1, rs), inputs=[slider_yaw, rot_step], outputs=[slider_yaw])
        btn_add_yaw.click(lambda v, rs: nudge_rot(v, 1, rs), inputs=[slider_yaw, rot_step], outputs=[slider_yaw])

        # Save Action
        def on_save(body_name, x, y, z, roll, pitch, yaw):
            pos = np.array([float(x), float(y), float(z)], dtype=np.float64)
            rpy = np.array([float(roll), float(pitch), float(yaw)], dtype=np.float64)
            rot = R.from_euler("xyz", rpy, degrees=True)
            q = rot.as_quat()
            mj_quat = np.array([q[3], q[0], q[1], q[2]])

            backup_path, new_tag = manager.save_to_xml(body_name, pos, mj_quat)
            status = f"✅ **SUCCESSFULLY SAVED TO XML!**\nBackup created at: `{os.path.basename(backup_path)}`\nUpdated Tag: `{new_tag}`"
            views = manager.render_views(body_name)
            return (
                views["target_pov"],
                views["overview"],
                views["head_cam"],
                new_tag,
                status
            )

        btn_save.click(on_save, inputs=[body_dropdown, slider_x, slider_y, slider_z, slider_roll, slider_pitch, slider_yaw], outputs=slider_outputs)

        # Reset Action
        def on_reset(body_name, autocenter):
            res = manager.reset_body(body_name)
            if res is None:
                return [gr.update()] * 11
            init_pos, init_rpy, init_quat = res
            views = manager.render_views(body_name, autocenter=autocenter)
            meta_info = manager.get_body_info(body_name)
            meta_str = f"Parent: `{meta_info['parent']}` | Free Joint: `{meta_info['is_free']}` | Camera: `{meta_info['camera'] or 'None'}`"
            snippet = manager.generate_xml_snippet(body_name, init_pos, init_quat)
            status = f"↩️ Reset **{body_name}** to initial pose."

            return (
                float(init_pos[0]), float(init_pos[1]), float(init_pos[2]),
                float(init_rpy[0]), float(init_rpy[1]), float(init_rpy[2]),
                meta_str,
                views["target_pov"],
                views["overview"],
                views["head_cam"],
                snippet,
                status
            )

        btn_reset.click(
            on_reset,
            inputs=[body_dropdown, cam_autocenter],
            outputs=[
                slider_x, slider_y, slider_z,
                slider_roll, slider_pitch, slider_yaw,
                body_meta_info,
                img_pov, img_overview, img_head,
                xml_snippet_box, status_log
            ]
        )

        # Reload from Disk Action
        def on_reload(body_name, autocenter):
            manager.__init__(manager.xml_path)
            return on_body_change(body_name, autocenter)

        btn_reload.click(
            on_reload,
            inputs=[body_dropdown, cam_autocenter],
            outputs=[
                slider_x, slider_y, slider_z,
                slider_roll, slider_pitch, slider_yaw,
                body_meta_info,
                img_pov, img_overview, img_head,
                xml_snippet_box, status_log
            ]
        )

        # Initial Load
        demo.load(
            on_body_change,
            inputs=[body_dropdown, cam_autocenter],
            outputs=[
                slider_x, slider_y, slider_z,
                slider_roll, slider_pitch, slider_yaw,
                body_meta_info,
                img_pov, img_overview, img_head,
                xml_snippet_box, status_log
            ]
        )

    print(f"\n=======================================================")
    print(f" DexGraspVLA Scene Pose Tuner GUI Ready")
    print(f" Web Interface: http://127.0.0.1:{port}")
    print(f"=======================================================\n")
    demo.launch(server_name="0.0.0.0", server_port=port, share=share, css=custom_css)


# ---------------------------------------------------------------------------
# Native MuJoCo Passive Viewer Mode (Mouse Drag Orbit/Pan/Zoom)
# ---------------------------------------------------------------------------

def run_mujoco_viewer(manager):
    """Launches the interactive native MuJoCo passive viewer window with mouse controls."""
    print("\n=======================================================")
    print(" Launching Native MuJoCo Passive 3D Viewer")
    print(" Mouse Controls:")
    print("   - Left Click + Drag   : Orbit / Rotate camera")
    print("   - Right Click + Drag  : Zoom camera in / out")
    print("   - Middle Click + Drag : Pan camera position")
    print("   - Double Left Click   : Select and focus on geom/body")
    print("   - Space               : Pause / Step simulation")
    print("=======================================================\n")
    
    import mujoco.viewer
    with mujoco.viewer.launch_passive(manager.model, manager.data) as viewer:
        while viewer.is_running():
            mujoco.mj_forward(manager.model, manager.data)
            viewer.sync()
            time.sleep(0.016)


# ---------------------------------------------------------------------------
# Native OpenCV Interactive Window
# ---------------------------------------------------------------------------

def run_opencv_gui(manager, body_name="wrist_camera_mount"):
    """Runs a keyboard-controlled desktop OpenCV window with live multi-angle views."""
    print("\nStarting OpenCV Desktop Viewer...")
    print("Controls:")
    print("  Position: W/S (+/-X), A/D (+/-Y), R/F (+/-Z)")
    print("  Rotation: U/O (+/-Roll), I/K (+/-Pitch), J/L (+/-Yaw)")
    print("  Step:     1 (1mm), 2 (5mm), 3 (10mm), 4 (50mm)")
    print("  Save:     Enter or Space to save to XML")
    print("  Reset:    Backspace to reset pose")
    print("  Exit:     Esc or Q to exit\n")

    info = manager.get_body_info(body_name)
    pos = info["pos"].copy()
    rpy = info["rpy"].copy()

    step_pos = 0.005
    step_rot = 5.0
    status_msg = f"Tuning {body_name} (Step: {step_pos*1000:.0f}mm, {step_rot:.0f}deg)"

    win_name = f"DexGraspVLA Pose Tuner - {body_name}"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    while True:
        mj_quat = manager.set_body_pose(body_name, pos, rpy)
        views = manager.render_views(body_name)

        v_pov = cv2.cvtColor(views["target_pov"], cv2.COLOR_RGB2BGR)
        v_over = cv2.cvtColor(views["overview"], cv2.COLOR_RGB2BGR)

        # Annotate
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(v_pov, views.get("target_pov_name", "Target POV"), (15, 30), font, 0.7, (0, 255, 0), 2)
        cv2.putText(v_over, "3D Overview", (15, 30), font, 0.7, (0, 255, 0), 2)

        combined = np.hstack([v_pov, v_over])

        # Bottom info banner
        bar = np.zeros((80, combined.shape[1], 3), dtype=np.uint8)
        info_line1 = f"Body: {body_name} | Pos: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] | RPY: [{rpy[0]:.1f}, {rpy[1]:.1f}, {rpy[2]:.1f}]"
        info_line2 = f"Controls: W/S/A/D/R/F (XYZ) | U/O/I/K/J/L (RPY) | Enter: Save | Esc: Quit | Status: {status_msg}"
        cv2.putText(bar, info_line1, (15, 30), font, 0.55, (255, 255, 255), 1)
        cv2.putText(bar, info_line2, (15, 60), font, 0.50, (180, 220, 255), 1)

        display = np.vstack([combined, bar])
        cv2.imshow(win_name, display)

        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord('q'): # Esc or Q
            break
        elif key == ord('w'): pos[0] += step_pos
        elif key == ord('s'): pos[0] -= step_pos
        elif key == ord('a'): pos[1] += step_pos
        elif key == ord('d'): pos[1] -= step_pos
        elif key == ord('r'): pos[2] += step_pos
        elif key == ord('f'): pos[2] -= step_pos
        elif key == ord('u'): rpy[0] -= step_rot
        elif key == ord('o'): rpy[0] += step_rot
        elif key == ord('i'): rpy[1] += step_rot
        elif key == ord('k'): rpy[1] -= step_rot
        elif key == ord('j'): rpy[2] += step_rot
        elif key == ord('l'): rpy[2] -= step_rot
        elif key == ord('1'): step_pos = 0.001; step_rot = 1.0; status_msg = "Step: 1mm, 1deg"
        elif key == ord('2'): step_pos = 0.005; step_rot = 5.0; status_msg = "Step: 5mm, 5deg"
        elif key == ord('3'): step_pos = 0.010; step_rot = 15.0; status_msg = "Step: 10mm, 15deg"
        elif key == ord('4'): step_pos = 0.050; step_rot = 45.0; status_msg = "Step: 50mm, 45deg"
        elif key == 13 or key == 32: # Enter or Space
            backup, tag = manager.save_to_xml(body_name, pos, mj_quat)
            status_msg = f"SAVED TO XML! Backup: {os.path.basename(backup)}"
            print(f"\nSaved {body_name} to XML. Updated Tag: {tag}")
        elif key == 8: # Backspace
            res = manager.reset_body(body_name)
            if res:
                pos = res[0].copy()
                rpy = res[1].copy()
                status_msg = f"Reset {body_name} to initial pose."

    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI Command Runner
# ---------------------------------------------------------------------------

def run_cli_mode(manager, args):
    if args.list_bodies:
        print("\nAll Available Bodies in Scene:")
        for idx, name in enumerate(manager.all_bodies):
            cam = BODY_CAMERA_MAP.get(name, "")
            cam_str = f" [Camera: {cam}]" if cam else ""
            print(f"  {idx+1:2d}. {name}{cam_str}")
        return

    if not args.body:
        print("Error: --body <name> required when running in CLI mode. Use --list-bodies to view available bodies.")
        return

    info = manager.get_body_info(args.body)
    print(f"\n=======================================================")
    print(f" Body: {info['name']} (ID: {info['id']})")
    print(f" Parent: {info['parent']}")
    print(f" Current Position (X, Y, Z) : {info['pos']}")
    print(f" Current RPY Euler (Degrees) : {info['rpy']}")
    print(f" Current Quaternion (w,x,y,z): {info['quat']}")
    if info['camera']:
        print(f" Associated Camera          : {info['camera']}")
    print(f"=======================================================")

    if args.info:
        return

    pos = info["pos"].copy()
    rpy = info["rpy"].copy()

    if args.pos:
        pos = np.array(args.pos, dtype=np.float64)
    if args.rpy:
        rpy = np.array(args.rpy, dtype=np.float64)

    mj_quat = manager.set_body_pose(args.body, pos, rpy)
    new_tag = manager.generate_xml_snippet(args.body, pos, mj_quat)
    print(f"Generated Tag:\n  {new_tag}\n")

    if args.render_out:
        views = manager.render_views(args.body)
        out_bgr = cv2.cvtColor(views["target_pov"], cv2.COLOR_RGB2BGR)
        cv2.imwrite(args.render_out, out_bgr)
        print(f"Rendered POV saved to: {args.render_out}")

    if args.save:
        backup, tag = manager.save_to_xml(args.body, pos, mj_quat)
        print(f"Successfully saved to {manager.xml_path}!")
        print(f"Backup created at: {backup}")


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="DexGraspVLA Scene & Camera 6-DoF Pose Tuner")
    parser.add_argument("--xml", type=str, default=DEFAULT_XML, help="Path to scene XML file")
    parser.add_argument("--body", type=str, default=None, help="Target body to adjust")
    parser.add_argument("--pos", type=float, nargs=3, help="New X Y Z position in meters")
    parser.add_argument("--rpy", type=float, nargs=3, help="New Roll Pitch Yaw in degrees")
    parser.add_argument("--save", action="store_true", help="Persist changes to XML file")
    parser.add_argument("--info", action="store_true", help="Display 6-DoF pose info for body")
    parser.add_argument("--list-bodies", action="store_true", help="List all bodies in the scene")
    parser.add_argument("--render-out", type=str, default=None, help="Save offscreen render to image file")
    parser.add_argument("--web", action="store_true", help="Launch interactive Gradio Web GUI")
    parser.add_argument("--port", type=int, default=7860, help="Web server port (default: 7860)")
    parser.add_argument("--viewer", action="store_true", help="Launch native MuJoCo passive 3D viewer window")
    parser.add_argument("--opencv", action="store_true", help="Launch OpenCV desktop window with hotkeys")

    args = parser.parse_args()

    manager = ScenePoseManager(args.xml)

    # Determine execution mode
    if args.viewer:
        run_mujoco_viewer(manager)
    elif args.opencv:
        target_body = args.body or "wrist_camera_mount"
        run_opencv_gui(manager, target_body)
    elif args.list_bodies or args.info or args.pos or args.rpy or args.render_out:
        run_cli_mode(manager, args)
    else:
        # Default mode is the rich Web GUI
        launch_gradio_app(manager, port=args.port)


if __name__ == "__main__":
    main()
