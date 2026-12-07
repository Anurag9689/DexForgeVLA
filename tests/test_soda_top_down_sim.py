import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_grasp_simulation(pos=[0.25, 0.0]):
    sim = MuJoCoInterface(soda_pos=pos)
    compat = RobotCompatibilityInterface(sim.model, sim.data)
    for _ in range(50):
        sim.step()
    
    bid = sim.model.body('soda_can').id
    init_obj = sim.data.xpos[bid].copy()

    az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
    az_obj = np.arctan2(init_obj[1] - (-0.2), init_obj[0] - (-0.305))
    d_az = az_obj - az_ref

    q_seed = compat.FRANKA_REF_CENTER.copy()
    q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
    ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats["center"]

    # Let's test different heights z_target
    for z_target in [0.06, 0.08, 0.10, 0.12, 0.14]:
        offset_xy = compat._rot_z(d_az) @ np.array([-0.0041, -0.0199, 0.0])
        goal_pos = np.array([init_obj[0] + offset_xy[0], init_obj[1] + offset_xy[1], z_target])

        d = mujoco.MjData(sim.model)
        d.qpos[:7] = q_seed.copy()
        jacp = np.zeros((3, sim.model.nv))
        jacr = np.zeros((3, sim.model.nv))
        for _ in range(200):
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

        # Let's test executing this grasp in fresh sim
        sim_test = MuJoCoInterface(soda_pos=pos)
        for _ in range(50):
            sim_test.step()
        
        # 1. Approach to q_grasp
        for a in np.linspace(0, 1, 60):
            sim_test.data.ctrl[sim_test.arm_actuator_ids] = (1-a)*compat.FRANKA_HOME + a*q_grasp
            sim_test.data.ctrl[sim_test.hand_actuator_ids] = compat.SHADOW_PRE_TOP_18D
            for _ in range(8):
                sim_test.step()
        
        # 2. Close hand
        for a in np.linspace(0, 1, 48):
            sim_test.data.ctrl[sim_test.hand_actuator_ids] = (1-a)*compat.SHADOW_PRE_TOP_18D + a*compat.SHADOW_GRASP_POWER_18D
            for _ in range(8):
                sim_test.step()
        
        # 3. Lift to bin
        q_bin = compat.FRANKA_BIN_CENTER
        for a in np.linspace(0, 1, 72):
            sim_test.data.ctrl[sim_test.arm_actuator_ids] = (1-a)*q_grasp + a*q_bin
            for _ in range(8):
                sim_test.step()

        # 4. Open hand
        for a in np.linspace(0, 1, 36):
            sim_test.data.ctrl[sim_test.hand_actuator_ids] = (1-a)*compat.SHADOW_GRASP_POWER_18D + a*compat.SHADOW_OPEN_18D
            for _ in range(8):
                sim_test.step()

        for _ in range(200):
            sim_test.step()

        res = sim_test.data.xpos[bid].copy()
        in_bin = res[2] < 0.0 and -0.25 <= res[0] <= 0.0 and -0.25 <= res[1] <= 0.25
        print(f"z_target={z_target:.2f}: final={np.round(res, 3)} | In bin: {in_bin}")

test_grasp_simulation()
