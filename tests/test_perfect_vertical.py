import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_perfect_vertical_pipeline():
    print("=== Testing Perfect Vertical Approach + Grasp + Lift + Bin Drop ===")
    config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Spawn soda_can at [0.261, 0.203] (User's video case!)
    sim = MuJoCoInterface(soda_pos=[0.261, 0.203], chips_pos=[0.191, 0.059])
    compat = RobotCompatibilityInterface(sim.model, sim.data, config)
    for _ in range(50):
        sim.step()

    soda_bid = sim.model.body('soda_can').id
    init_soda = sim.data.xpos[soda_bid].copy()
    print(f"Initial soda: {np.round(init_soda, 4)}")

    # 1. Grasp IK at can height (z = 0.08)
    az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
    az_obj = np.arctan2(init_soda[1] - (-0.2), init_soda[0] - (-0.305))
    d_az = az_obj - az_ref

    q_seed = compat.FRANKA_REF_CENTER.copy()
    q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
    ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats['center']
    offset_xy = compat._rot_z(d_az) @ np.array([-0.0041, -0.0199, 0.0])
    goal_pos = np.array([init_soda[0] + offset_xy[0], init_soda[1] + offset_xy[1], 0.08])

    d = mujoco.MjData(sim.model)
    d.qpos[:7] = q_seed.copy()
    jacp = np.zeros((3, sim.model.nv))
    jacr = np.zeros((3, sim.model.nv))
    eye6 = np.eye(6)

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
        JJT = J @ J.T + 1e-2 * eye6
        dq = J.T @ np.linalg.solve(JJT, err)
        d.qpos[:7] = np.clip(d.qpos[:7] + 0.5 * dq, compat.arm_lower, compat.arm_upper)

    q_grasp = d.qpos[:7].copy()
    sp_grasp = d.site_xpos[compat.grasp_site_id].copy()

    # 2. Compute true vertical lift pose (site + 0.14m in Z)
    target_lift = sp_grasp + np.array([0.0, 0.0, 0.14])
    for _ in range(100):
        mujoco.mj_forward(sim.model, d)
        err_p = target_lift - d.site_xpos[compat.grasp_site_id]
        if np.linalg.norm(err_p) < 1e-4:
            break
        mujoco.mj_jacSite(sim.model, d, jacp, None, compat.grasp_site_id)
        J = jacp[:, :7]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err_p)
        d.qpos[:7] = np.clip(d.qpos[:7] + 0.4 * dq, compat.arm_lower, compat.arm_upper)

    q_lift = d.qpos[:7].copy()
    q_pre = q_lift.copy()

    # 3. Bin pose directly over bin center [-0.125, 0.0, 0.18]
    target_bin = np.array([-0.125, 0.0, 0.18])
    d.qpos[:7] = q_lift.copy()
    for _ in range(150):
        mujoco.mj_forward(sim.model, d)
        err_p = target_bin - d.site_xpos[compat.grasp_site_id]
        if np.linalg.norm(err_p) < 1e-3:
            break
        mujoco.mj_jacSite(sim.model, d, jacp, None, compat.grasp_site_id)
        J = jacp[:, :7]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err_p)
        d.qpos[:7] = np.clip(d.qpos[:7] + 0.3 * dq, compat.arm_lower, compat.arm_upper)
    q_bin = d.qpos[:7].copy()

    print(f"q_grasp site: {np.round(sp_grasp, 3)}")
    print(f"q_lift site:  {np.round(target_lift, 3)}")
    print(f"q_bin site:   {np.round(target_bin, 3)}")

    hand_pre = compat.SHADOW_PRE_TOP_18D.copy()
    hand_closed = np.array([
        0.639, 1.22, 0.193, 0.496, 0.59,
        0.00, 0.80, 1.60,
        0.00, 0.80, 1.60,
        0.00, 0.80, 1.60,
        0.00, 0.00, 0.80, 1.60
    ], dtype=np.float64)

    # Phase 1: Home -> Pre-approach (14cm above can)
    print("Phase 1: Approaching high above target...")
    for a in np.linspace(0, 1, 60):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*compat.FRANKA_HOME + a*q_pre
        sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
        sim.step()
    s1 = sim.data.xpos[soda_bid].copy()
    print(f"  Soda pos: {np.round(s1, 4)}")

    # Phase 2: True vertical descent
    print("Phase 2: Pure vertical descent...")
    for a in np.linspace(0, 1, 40):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*q_grasp
        sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
        sim.step()
    s2 = sim.data.xpos[soda_bid].copy()
    print(f"  Soda pos: {np.round(s2, 4)}")

    # Phase 3: Close fingers firmly in power clamp
    print("Phase 3: Closing fingers in power clamp...")
    for a in np.linspace(0, 1, 60):
        sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_pre + a*hand_closed
        sim.step()
    s3 = sim.data.xpos[soda_bid].copy()
    print(f"  Soda pos: {np.round(s3, 4)}")

    # Phase 4: Pure vertical lift straight up
    print("Phase 4: Pure vertical lift straight up...")
    for a in np.linspace(0, 1, 60):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_grasp + a*q_lift
        sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
        sim.step()
    s4 = sim.data.xpos[soda_bid].copy()
    lift_height = (s4[2] - init_soda[2]) * 100
    print(f"  Soda pos after lift: {np.round(s4, 4)} | LIFT HEIGHT: {lift_height:.1f} cm")

    # Phase 5: Transport smoothly to bin
    print("Phase 5: Transporting to bin...")
    for a in np.linspace(0, 1, 100):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_lift + a*q_bin
        sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
        sim.step()
    s5 = sim.data.xpos[soda_bid].copy()
    print(f"  Soda pos at bin before release: {np.round(s5, 4)}")

    # Phase 6: Release into bin
    print("Phase 6: Releasing into bin...")
    for a in np.linspace(0, 1, 40):
        sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_closed + a*compat.SHADOW_OPEN_18D
        sim.step()
    for _ in range(120):
        sim.step()

    final_soda = sim.data.xpos[soda_bid].copy()
    in_bin = final_soda[2] < 0.0 and -0.25 <= final_soda[0] <= 0.0 and -0.25 <= final_soda[1] <= 0.25
    print(f"Final soda pos in bin: {np.round(final_soda, 4)} | IN BIN: {in_bin}")
    assert in_bin, f"Failed! Final={final_soda}"
    print(">>> 100% SUCCESS: CLEAN VERTICAL GRASP, LIFT, AND BIN DROP! <<<")
    sim.close()

if __name__ == "__main__":
    test_perfect_vertical_pipeline()
