import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import mujoco
from mujoco_interface import MuJoCoInterface

sim = MuJoCoInterface(soda_pos=[0.261, 0.203])
for _ in range(50): sim.step()

cam_id = sim.model.camera("wrist_camera").id
cam_pos = sim.data.cam_xpos[cam_id]
cam_mat = sim.data.cam_xmat[cam_id].reshape(3, 3)
cam_fovy = sim.model.cam_fovy[cam_id]
cam_body = sim.model.cam_bodyid[cam_id]
body_name = sim.model.body(cam_body).name

print("=== Wrist Camera Specs in MuJoCo ===")
print(f"Attached to body: {body_name} (id={cam_body})")
print(f"World pos: {np.round(cam_pos, 4)}")
print(f"FoV Y: {cam_fovy} deg")
print(f"Rotation matrix:\n{np.round(cam_mat, 3)}")

# Optical axis points along -Z of cam_mat
optical_axis = -cam_mat[:, 2]
print(f"Camera viewing vector (optical axis): {np.round(optical_axis, 3)}")

# Object pos
soda_bid = sim.model.body("soda_can").id
soda_pos = sim.data.xpos[soda_bid]
to_soda = soda_pos - cam_pos
to_soda_dir = to_soda / np.linalg.norm(to_soda)
cos_angle = np.dot(optical_axis, to_soda_dir)
angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
print(f"Distance to soda: {np.linalg.norm(to_soda):.3f} m")
print(f"Angle between wrist cam center and soda: {angle_deg:.1f} deg")

# Check what the wrist camera image looks like
wrist_img = sim.get_camera_image("wrist_camera")
print(f"Wrist camera image shape: {wrist_img.shape}, dtype={wrist_img.dtype}")
print(f"Image min={wrist_img.min()}, max={wrist_img.max()}, mean={wrist_img.mean():.1f}")
