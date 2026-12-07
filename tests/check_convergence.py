import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, yaml, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

sim = MuJoCoInterface(soda_pos=[0.261, 0.203])
compat = RobotCompatibilityInterface(sim.model, sim.data, config)
for _ in range(50):
    sim.step()

az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
az_obj = np.arctan2(0.203 - (-0.2), 0.261 - (-0.305))
d_az = az_obj - az_ref
q_seed = compat.FRANKA_REF_CENTER.copy()
q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats['center']

# Let's see: target is soda geom pos
soda_bid = sim.model.body('soda_can').id
soda_pos = sim.data.geom_xpos[sim.model.body_geomadr[soda_bid]].copy()
print(f"Target soda geom pos: {soda_pos}")

goal_pos = soda_pos.copy() # exactly at soda center
d = mujoco.MjData(sim.model)
d.qpos[:7] = q_seed.copy()
jacp = np.zeros((3, sim.model.nv))
jacr = np.zeros((3, sim.model.nv))
for _ in range(250):
    mujoco.mj_forward(sim.model, d)
    err_p = goal_pos - d.site_xpos[compat.grasp_site_id]
    curr_mat = d.xmat[compat.palm_body_id].reshape(3, 3)
    err_r = 0.5 * (np.cross(curr_mat[:, 0], ref_mat[:, 0]) + np.cross(curr_mat[:, 1], ref_mat[:, 1]) + np.cross(curr_mat[:, 2], ref_mat[:, 2]))
    if np.linalg.norm(err_p) < 1e-3 and np.linalg.norm(err_r) < 1e-2:
        break
    mujoco.mj_jacSite(sim.model, d, jacp, jacr, compat.grasp_site_id)
    J = np.vstack([jacp[:, :7], 0.3 * jacr[:, :7]])
    err = np.concatenate([err_p, 0.3 * err_r])
    JJT = J @ J.T + 1e-2 * np.eye(6)
    dq = J.T @ np.linalg.solve(JJT, err)
    d.qpos[:7] = np.clip(d.qpos[:7] + 0.5 * dq, compat.arm_lower, compat.arm_upper)

q_grasp = d.qpos[:7].copy()
mujoco.mj_forward(sim.model, d)
print(f"IK result site_pos: {d.site_xpos[compat.grasp_site_id]}")
print(f"IK result palm_pos: {d.xpos[compat.palm_body_id]}")

# Now let's command sim.data.ctrl[sim.arm_actuator_ids] = q_grasp for 500 steps
sim.data.ctrl[sim.arm_actuator_ids] = q_grasp
for step in range(500):
    sim.step()
    if step % 100 == 0:
        err = np.linalg.norm(sim.data.qpos[:7] - q_grasp)
        site_err = np.linalg.norm(sim.data.site_xpos[compat.grasp_site_id] - goal_pos)
        print(f"Step {step}: qpos err = {err:.4f}, site err = {site_err:.4f}")

print(f"Final sim site_pos: {sim.data.site_xpos[compat.grasp_site_id]}")
