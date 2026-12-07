import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_centered_pinch_grasp():
    print("=== Testing Centered Pinch Grasp with Offset ===")
    config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    sim = MuJoCoInterface(soda_pos=[0.261, 0.203], chips_pos=[0.191, 0.059])
    compat = RobotCompatibilityInterface(sim.model, sim.data, config)
    for _ in range(50):
        sim.step()

    soda_bid = sim.model.body('soda_can').id
    init_soda = sim.data.xpos[soda_bid].copy()
    print(f"Initial soda: {np.round(init_soda, 4)}")

    # Calculate desired pinch center at soda can center:
    pinch_target = np.array([init_soda[0], init_soda[1], 0.08])

    az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
    az_obj = np.arctan2(init_soda[1] - (-0.2), init_soda[0] - (-0.305))
    d_az = az_obj - az_ref

    q_seed = compat.FRANKA_REF_CENTER.copy()
    q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
    ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats["center"]

    # Offset from grasp_site to pinch center in palm frame
    offset_local = np.array([0.0527, 0.0307, 0.0327])
    offset_world = ref_mat @ offset_local
    goal_site_pos = pinch_target - offset_world
    print(f"Pinch target: {pinch_target}")
    print(f"Goal grasp_site pos: {np.round(goal_site_pos, 4)}")

    # Solve IK
    d = mujoco.MjData(sim.model)
    d.qpos[:7] = q_seed.copy()
    jacp = np.zeros((3, sim.model.nv))
    jacr = np.zeros((3, sim.model.nv))
    eye6 = np.eye(6)

    for _ in range(250):
        mujoco.mj_forward(sim.model, d)
        err_p = goal_site_pos - d.site_xpos[compat.grasp_site_id]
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
    q_pre = q_grasp.copy()
    q_pre[1] -= 0.35 # vertical pre-approach

    # Check distances to soda can at grasp pose
    th_pos = d.xpos[sim.model.body('rh_thdistal').id]
    ff_pos = d.xpos[sim.model.body('rh_ffdistal').id]
    print(f"Thumb distal pos: {np.round(th_pos, 3)} | dist to can: {np.linalg.norm(th_pos[:2] - init_soda[:2])*100:.1f} cm")
    print(f"Index distal pos: {np.round(ff_pos, 3)} | dist to can: {np.linalg.norm(ff_pos[:2] - init_soda[:2])*100:.1f} cm")

    hand_pre = compat.SHADOW_PRE_TOP_18D.copy()
    hand_closed = np.array([
        0.35, 1.15, 0.15, 0.40, 0.55,
        0.00, 0.85, 1.55,
        0.00, 0.85, 1.55,
        0.00, 0.85, 1.55,
        0.00, 0.00, 0.85, 1.55
    ], dtype=np.float64)

    # Approach
    for a in np.linspace(0, 1, 60):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*compat.FRANKA_HOME + a*q_pre
        sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
        sim.step()

    for a in np.linspace(0, 1, 40):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*q_grasp
        sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
        sim.step()

    s_desc = sim.data.xpos[soda_bid].copy()
    print(f"Soda pos after descent: {np.round(s_desc, 4)}")

    # Close
    for a in np.linspace(0, 1, 60):
        sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_pre + a*hand_closed
        sim.step()

    s_close = sim.data.xpos[soda_bid].copy()
    print(f"Soda pos after close: {np.round(s_close, 4)}")

    # Lift
    for a in np.linspace(0, 1, 60):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_grasp + a*q_pre
        sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
        sim.step()

    s_lift = sim.data.xpos[soda_bid].copy()
    lift_height = s_lift[2] - init_soda[2]
    print(f"Soda pos after lift: {np.round(s_lift, 4)}")
    print(f"LIFT HEIGHT: {lift_height * 100:.1f} cm")

    # Move to bin
    for a in np.linspace(0, 1, 80):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*compat.FRANKA_BIN_LEFT
        sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
        sim.step()

    s_bin = sim.data.xpos[soda_bid].copy()
    print(f"Soda pos at bin before release: {np.round(s_bin, 4)}")

    # Drop
    for a in np.linspace(0, 1, 40):
        sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_closed + a*compat.SHADOW_OPEN_18D
        sim.step()

    for _ in range(100):
        sim.step()

    s_final = sim.data.xpos[soda_bid].copy()
    in_bin = s_final[2] < 0.0
    print(f"Final soda pos in bin: {np.round(s_final, 4)} | In bin: {in_bin}")
    assert in_bin, f"Failed to place in bin! Final={s_final}"
    print(">>> 100% PERFECT GRASP & BIN PLACEMENT CONFIRMED! <<<")
    sim.close()

if __name__ == "__main__":
    test_centered_pinch_grasp()
