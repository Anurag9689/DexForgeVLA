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
soda_gid = sim.model.body_geomadr[soda_bid]

# Check contacts function
def print_contacts(label):
    print(f"\n--- Contacts: {label} ---")
    soda_contacts = 0
    for i in range(sim.data.ncon):
        con = sim.data.contact[i]
        g1, g2 = con.geom1, con.geom2
        b1 = sim.model.geom_bodyid[g1]
        b2 = sim.model.geom_bodyid[g2]
        if b1 == soda_bid or b2 == soda_bid:
            other_b = b2 if b1 == soda_bid else b1
            bname = sim.model.body(other_b).name
            c_force = np.zeros(6)
            mujoco.mj_contactForce(sim.model, sim.data, i, c_force)
            print(f"  Contact with body: {bname} (geom {g1} vs {g2}) | dist: {con.dist:.4f} | normal force: {c_force[0]:.2f}")
            soda_contacts += 1
    print(f"Total soda contacts: {soda_contacts}")

# Let's run grasp IK and check palm position & site position
az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
az_obj = np.arctan2(0.203 - (-0.2), 0.261 - (-0.305))
d_az = az_obj - az_ref
q_seed = compat.FRANKA_REF_CENTER.copy()
q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats['center']

# Let's test different grasp heights and offsets!
for z_target in [0.07, 0.08, 0.09, 0.10, 0.11]:
    goal_pos = np.array([0.261, 0.203, z_target])
    # Where does palm end up?
    d = mujoco.MjData(sim.model)
    d.qpos[:7] = q_seed.copy()
    jacp = np.zeros((3, sim.model.nv))
    jacr = np.zeros((3, sim.model.nv))
    for _ in range(150):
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
    mujoco.mj_forward(sim.model, d)
    print(f"z_target={z_target:.2f} -> grasp_site={np.round(d.site_xpos[compat.grasp_site_id], 3)}, palm_xpos={np.round(d.xpos[compat.palm_body_id], 3)}")
