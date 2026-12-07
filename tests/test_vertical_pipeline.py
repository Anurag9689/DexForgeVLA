import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_vertical_pipeline(test_positions=[[0.25, 0.0], [0.22, 0.12], [0.261, 0.203], [0.18, -0.18], [0.20, 0.25]]):
    sim_init = MuJoCoInterface()
    compat = RobotCompatibilityInterface(sim_init.model, sim_init.data)
    
    # Clean centered bin pose at height z = 0.20
    d_bin = mujoco.MjData(sim_init.model)
    d_bin.qpos[:7] = compat.FRANKA_BIN_CENTER.copy()
    target_bin = np.array([-0.125, 0.0, 0.20])
    jacp = np.zeros((3, sim_init.model.nv))
    for _ in range(150):
        mujoco.mj_forward(sim_init.model, d_bin)
        err_p = target_bin - d_bin.site_xpos[compat.grasp_site_id]
        if np.linalg.norm(err_p) < 1e-3:
            break
        mujoco.mj_jacSite(sim_init.model, d_bin, jacp, None, compat.grasp_site_id)
        J = jacp[:, :7]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err_p)
        d_bin.qpos[:7] = np.clip(d_bin.qpos[:7] + 0.3 * dq, compat.arm_lower, compat.arm_upper)
    q_bin_centered = d_bin.qpos[:7].copy()

    all_passed = True
    for pos in test_positions:
        sim = MuJoCoInterface(soda_pos=pos)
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

        offset_xy = compat._rot_z(d_az) @ np.array([-0.0041, -0.0199, 0.0])
        goal_pos = np.array([init_obj[0] + offset_xy[0], init_obj[1] + offset_xy[1], 0.10])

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

        # True vertical pre-approach & lift (+15cm)
        goal_lift = goal_pos + np.array([0.0, 0.0, 0.15])
        for _ in range(100):
            mujoco.mj_forward(sim.model, d)
            err_p = goal_lift - d.site_xpos[compat.grasp_site_id]
            curr_mat = d.xmat[compat.palm_body_id].reshape(3, 3)
            err_r = 0.5 * (np.cross(curr_mat[:, 0], ref_mat[:, 0]) + np.cross(curr_mat[:, 1], ref_mat[:, 1]) + np.cross(curr_mat[:, 2], ref_mat[:, 2]))
            if np.linalg.norm(err_p) < 1e-3:
                break
            mujoco.mj_jacSite(sim.model, d, jacp, jacr, compat.grasp_site_id)
            J = np.vstack([jacp[:, :7], 0.3 * jacr[:, :7]])
            err = np.concatenate([err_p, 0.3 * err_r])
            JJT = J @ J.T + 1e-2 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJT, err)
            d.qpos[:7] = np.clip(d.qpos[:7] + 0.5 * dq, compat.arm_lower, compat.arm_upper)

        q_lift = d.qpos[:7].copy()
        q_pre = q_lift.copy()

        hand_pre = compat.SHADOW_PRE_TOP_18D.copy()
        hand_closed = compat.SHADOW_GRASP_POWER_18D.copy()

        # 1. Reach: HOME -> q_pre
        for a in np.linspace(0, 1, 60):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*compat.FRANKA_HOME + a*q_pre
            sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
            for _ in range(8): sim.step()

        # 2. Descend: q_pre -> q_grasp
        for a in np.linspace(0, 1, 30):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*q_grasp
            sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
            for _ in range(8): sim.step()

        # 3. Grasp: close fingers
        for a in np.linspace(0, 1, 40):
            sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_pre + a*hand_closed
            for _ in range(8): sim.step()

        # 4. Lift: q_grasp -> q_lift
        for a in np.linspace(0, 1, 40):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_grasp + a*q_lift
            sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
            for _ in range(8): sim.step()

        # 5. Move to Bin: q_lift -> q_bin
        for a in np.linspace(0, 1, 60):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_lift + a*q_bin_centered
            sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
            for _ in range(8): sim.step()

        # 6. Release: open hand
        for a in np.linspace(0, 1, 30):
            sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_closed + a*compat.SHADOW_OPEN_18D
            for _ in range(8): sim.step()

        for _ in range(100):
            sim.step()

        final_pos = sim.data.xpos[bid].copy()
        in_bin = final_pos[2] < 0.0 and -0.25 <= final_pos[0] <= 0.0 and -0.25 <= final_pos[1] <= 0.25
        print(f"Pos {pos} -> final={np.round(final_pos, 3)} | In Bin: {in_bin}")
        if not in_bin:
            all_passed = False

    print(f"\nOVERALL RESULT: {'ALL PASSED 100%' if all_passed else 'SOME FAILED'}")

test_vertical_pipeline()
