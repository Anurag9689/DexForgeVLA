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

soda_bid = sim.model.body('soda_can').id

def get_contacts():
    res = []
    for i in range(sim.data.ncon):
        con = sim.data.contact[i]
        b1 = sim.model.geom_bodyid[con.geom1]
        b2 = sim.model.geom_bodyid[con.geom2]
        if b1 == soda_bid or b2 == soda_bid:
            other_b = b2 if b1 == soda_bid else b1
            bname = sim.model.body(other_b).name
            c_force = np.zeros(6)
            mujoco.mj_contactForce(sim.model, sim.data, i, c_force)
            res.append((bname, con.dist, c_force[0]))
    return res

# Run the test steps and log contacts at each stage
# Let's see what happens with different finger poses
az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
az_obj = np.arctan2(0.203 - (-0.2), 0.261 - (-0.305))
d_az = az_obj - az_ref
q_seed = compat.FRANKA_REF_CENTER.copy()
q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats['center']

offset_xy = compat._rot_z(d_az) @ np.array([-0.0041, -0.0199, 0.0])
goal_pos = np.array([0.261 + offset_xy[0], 0.203 + offset_xy[1], 0.08])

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
target_lift = d.site_xpos[compat.grasp_site_id].copy() + np.array([0.0, 0.0, 0.14])
for _ in range(100):
    mujoco.mj_forward(sim.model, d)
    err_p = target_lift - d.site_xpos[compat.grasp_site_id]
    if np.linalg.norm(err_p) < 1e-4:
        break
    mujoco.mj_jacSite(sim.model, d, jacp, None, compat.grasp_site_id)
    J = jacp[:, :7]
    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err_p)
    d.qpos[:7] = np.clip(d.qpos[:7] + 0.4 * dq, compat.arm_lower, compat.arm_upper)
q_pre = d.qpos[:7].copy()

hand_pre = compat.SHADOW_PRE_TOP_18D.copy()
# Move to pre
for a in np.linspace(0, 1, 60):
    sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*compat.FRANKA_HOME + a*q_pre
    sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
    sim.step()

# Descend to grasp
for a in np.linspace(0, 1, 40):
    sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*q_grasp
    sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
    sim.step()

print("Contacts right after descend:")
for c in get_contacts():
    print(c)

# Test closing fingers with stronger grip
# Let's inspect different hand_closed vectors
# Notice: what is the geometry of the hand enclosing the can?
# Palm orientation and position:
mujoco.mj_forward(sim.model, sim.data)
print(f"Palm pos: {np.round(sim.data.xpos[compat.palm_body_id], 4)}")
print(f"Grasp site pos: {np.round(sim.data.site_xpos[compat.grasp_site_id], 4)}")
print(f"Soda pos: {np.round(sim.data.xpos[soda_bid], 4)}")
soda_geom_pos = sim.data.geom_xpos[sim.model.body_geomadr[soda_bid]]
print(f"Soda geom pos: {np.round(soda_geom_pos, 4)}")
