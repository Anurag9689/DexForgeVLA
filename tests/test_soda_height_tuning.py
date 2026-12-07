import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface
from tests.test_full_grasp_reliability import create_mask_for_body

sim = MuJoCoInterface(soda_pos=[0.261, 0.203])
compat = RobotCompatibilityInterface(sim.model, sim.data)
for _ in range(50): sim.step()

soda_bid = sim.model.body("soda_can").id
soda_pos = sim.data.xpos[soda_bid].copy()

# Test different target_z values for soda_can in full pipeline
for target_z in [0.16, 0.17, 0.175, 0.18, 0.185]:
    sim_test = MuJoCoInterface(soda_pos=[0.261, 0.203])
    for _ in range(50): sim_test.step()

    az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
    az_obj = np.arctan2(soda_pos[1] - (-0.2), soda_pos[0] - (-0.305))
    d_az = az_obj - az_ref
    q_seed = compat.FRANKA_REF_CENTER.copy()
    q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
    ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats["center"]
    offset_xy = compat._rot_z(d_az) @ np.array([-0.0041, -0.0199, 0.0])
    goal_pos = np.array([soda_pos[0] + offset_xy[0], soda_pos[1] + offset_xy[1], target_z])

    d = mujoco.MjData(sim_test.model)
    d.qpos[:7] = q_seed.copy()
    jacp = np.zeros((3, sim_test.model.nv))
    jacr = np.zeros((3, sim_test.model.nv))
    for _ in range(200):
        mujoco.mj_forward(sim_test.model, d)
        err_p = goal_pos - d.site_xpos[compat.grasp_site_id]
        curr_mat = d.xmat[compat.palm_body_id].reshape(3, 3)
        err_r = 0.5 * (np.cross(curr_mat[:, 0], ref_mat[:, 0]) + np.cross(curr_mat[:, 1], ref_mat[:, 1]) + np.cross(curr_mat[:, 2], ref_mat[:, 2]))
        if np.linalg.norm(err_p) < 1e-3 and np.linalg.norm(err_r) < 1e-2:
            break
        mujoco.mj_jacSite(sim_test.model, d, jacp, jacr, compat.grasp_site_id)
        J = np.vstack([jacp[:, :7], 0.3 * jacr[:, :7]])
        err = np.concatenate([err_p, 0.3 * err_r])
        JJT = J @ J.T + 1e-2 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJT, err)
        d.qpos[:7] = np.clip(d.qpos[:7] + 0.5 * dq, compat.arm_lower, compat.arm_upper)

    q_grasp = d.qpos[:7].copy()

    # Pre-approach & lift (+12cm)
    goal_lift = goal_pos + np.array([0.0, 0.0, 0.12])
    for _ in range(100):
        mujoco.mj_forward(sim_test.model, d)
        err_p = goal_lift - d.site_xpos[compat.grasp_site_id]
        curr_mat = d.xmat[compat.palm_body_id].reshape(3, 3)
        err_r = 0.5 * (np.cross(curr_mat[:, 0], ref_mat[:, 0]) + np.cross(curr_mat[:, 1], ref_mat[:, 1]) + np.cross(curr_mat[:, 2], ref_mat[:, 2]))
        if np.linalg.norm(err_p) < 1e-3:
            break
        mujoco.mj_jacSite(sim_test.model, d, jacp, jacr, compat.grasp_site_id)
        J = np.vstack([jacp[:, :7], 0.3 * jacr[:, :7]])
        err = np.concatenate([err_p, 0.3 * err_r])
        JJT = J @ J.T + 1e-2 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJT, err)
        d.qpos[:7] = np.clip(d.qpos[:7] + 0.5 * dq, compat.arm_lower, compat.arm_upper)

    q_pre = d.qpos[:7].copy()
    q_bin = compat.FRANKA_BIN_CENTER.copy()

    hand_pre = compat.SHADOW_PRE_TOP_18D.copy()
    hand_closed = compat.SHADOW_GRASP_POWER_18D.copy()

    max_downward_force = 0.0

    # 1. Reach: HOME -> q_pre
    for a in np.linspace(0, 1, 60):
        sim_test.data.ctrl[sim_test.arm_actuator_ids] = (1-a)*compat.FRANKA_HOME + a*q_pre
        sim_test.data.ctrl[sim_test.hand_actuator_ids] = hand_pre
        for _ in range(8): sim_test.step()

    # 2. Descend: q_pre -> q_grasp
    for a in np.linspace(0, 1, 30):
        sim_test.data.ctrl[sim_test.arm_actuator_ids] = (1-a)*q_pre + a*q_grasp
        sim_test.data.ctrl[sim_test.hand_actuator_ids] = hand_pre
        for _ in range(8):
            sim_test.step()
            for i in range(sim_test.data.ncon):
                con = sim_test.data.contact[i]
                b1 = sim_test.model.geom_bodyid[con.geom1]
                b2 = sim_test.model.geom_bodyid[con.geom2]
                if b1 == soda_bid or b2 == soda_bid:
                    other_b = b2 if b1 == soda_bid else b1
                    if sim_test.model.body(other_b).name == "rh_palm":
                        c_force = np.zeros(6)
                        mujoco.mj_contactForce(sim_test.model, sim_test.data, i, c_force)
                        max_downward_force = max(max_downward_force, abs(c_force[0]))

    # 3. Grasp: close fingers
    for a in np.linspace(0, 1, 40):
        sim_test.data.ctrl[sim_test.hand_actuator_ids] = (1-a)*hand_pre + a*hand_closed
        for _ in range(8):
            sim_test.step()
            for i in range(sim_test.data.ncon):
                con = sim_test.data.contact[i]
                b1 = sim_test.model.geom_bodyid[con.geom1]
                b2 = sim_test.model.geom_bodyid[con.geom2]
                if b1 == soda_bid or b2 == soda_bid:
                    other_b = b2 if b1 == soda_bid else b1
                    if sim_test.model.body(other_b).name == "rh_palm":
                        c_force = np.zeros(6)
                        mujoco.mj_contactForce(sim_test.model, sim_test.data, i, c_force)
                        max_downward_force = max(max_downward_force, abs(c_force[0]))

    # 4. Lift: q_grasp -> q_lift
    for a in np.linspace(0, 1, 40):
        sim_test.data.ctrl[sim_test.arm_actuator_ids] = (1-a)*q_grasp + a*q_pre
        sim_test.data.ctrl[sim_test.hand_actuator_ids] = hand_closed
        for _ in range(8): sim_test.step()

    # 5. Move to Bin: q_lift -> q_bin
    for a in np.linspace(0, 1, 60):
        sim_test.data.ctrl[sim_test.arm_actuator_ids] = (1-a)*q_pre + a*q_bin
        sim_test.data.ctrl[sim_test.hand_actuator_ids] = hand_closed
        for _ in range(8): sim_test.step()

    # 6. Release: open hand
    for a in np.linspace(0, 1, 30):
        sim_test.data.ctrl[sim_test.hand_actuator_ids] = (1-a)*hand_closed + a*compat.SHADOW_OPEN_18D
        for _ in range(8): sim_test.step()

    for _ in range(100): sim_test.step()

    final_pos = sim_test.data.xpos[soda_bid].copy()
    in_bin = final_pos[2] < 0.0 and -0.25 <= final_pos[0] <= 0.0 and -0.25 <= final_pos[1] <= 0.25
    print(f"target_z={target_z:.3f}m -> Max Palm Downward Force: {max_downward_force:.2f}N | Final={np.round(final_pos, 3)} | In Bin: {in_bin}")
    sim_test.close()
