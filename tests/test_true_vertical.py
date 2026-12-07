import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_true_vertical_grasp_cycle():
    print("=== Testing Mathematically Exact Vertical Grasp Cycle ===")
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

    az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
    az_obj = np.arctan2(init_soda[1] - (-0.2), init_soda[0] - (-0.305))
    d_az = az_obj - az_ref

    q_seed = compat.FRANKA_REF_CENTER.copy()
    q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
    ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats['center']
    offset_xy = compat._rot_z(d_az) @ np.array([-0.0041, -0.0199, 0.0])

    def solve_ik(target_xyz, q_init):
        d = mujoco.MjData(sim.model)
        d.qpos[:7] = q_init.copy()
        jacp = np.zeros((3, sim.model.nv))
        jacr = np.zeros((3, sim.model.nv))
        eye6 = np.eye(6)
        for _ in range(300):
            mujoco.mj_forward(sim.model, d)
            err_p = target_xyz - d.site_xpos[compat.grasp_site_id]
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
        return d.qpos[:7].copy()

    goal_grasp = np.array([init_soda[0] + offset_xy[0], init_soda[1] + offset_xy[1], 0.09])
    goal_pre = np.array([init_soda[0] + offset_xy[0], init_soda[1] + offset_xy[1], 0.22])

    q_pre = solve_ik(goal_pre, q_seed)
    q_grasp = solve_ik(goal_grasp, q_pre)

    # Clean bin pose directly over bin center [-0.125, 0.0, 0.18]
    q_bin = solve_ik(np.array([-0.125, 0.0, 0.18]), compat.FRANKA_BIN_CENTER)

    hand_pre = compat.SHADOW_PRE_TOP_18D.copy()
    hand_closed = np.array([
        0.639, 1.22, 0.193, 0.496, 0.59,
        0.00, 0.80, 1.60,
        0.00, 0.80, 1.60,
        0.00, 0.80, 1.60,
        0.00, 0.00, 0.80, 1.60
    ], dtype=np.float64)

    # Phase 1: Home -> Pre-approach (high above)
    print("Phase 1: Home -> Pre-approach...")
    for a in np.linspace(0, 1, 60):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*compat.FRANKA_HOME + a*q_pre
        sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
        sim.step()
    s1 = sim.data.xpos[soda_bid].copy()
    print(f"  Soda pos: {np.round(s1, 4)}")

    # Phase 2: True vertical descent
    print("Phase 2: True vertical descent...")
    for a in np.linspace(0, 1, 40):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*q_grasp
        sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
        sim.step()
    s2 = sim.data.xpos[soda_bid].copy()
    print(f"  Soda pos: {np.round(s2, 4)}")

    # Phase 3: Close fingers firmly
    print("Phase 3: Closing fingers...")
    for a in np.linspace(0, 1, 60):
        sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_pre + a*hand_closed
        sim.step()
    s3 = sim.data.xpos[soda_bid].copy()
    print(f"  Soda pos: {np.round(s3, 4)}")

    # Phase 4: True vertical lift
    print("Phase 4: True vertical lift...")
    for a in np.linspace(0, 1, 60):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_grasp + a*q_pre
        sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
        sim.step()
    s4 = sim.data.xpos[soda_bid].copy()
    lift_height = (s4[2] - init_soda[2]) * 100
    print(f"  Soda pos: {np.round(s4, 4)} | LIFT: {lift_height:.1f} cm")
    assert lift_height > 10.0, f"Lift failed! Height={lift_height:.1f} cm"

    # Phase 5: Move to bin high in the air
    print("Phase 5: Transport to bin...")
    for a in np.linspace(0, 1, 80):
        sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*q_bin
        sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
        sim.step()
    s5 = sim.data.xpos[soda_bid].copy()
    print(f"  Soda pos at bin: {np.round(s5, 4)}")
    assert s5[2] > 0.05, f"Dropped during transport! Z={s5[2]}"

    # Phase 6: Release into bin
    print("Phase 6: Releasing into bin...")
    for a in np.linspace(0, 1, 40):
        sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_closed + a*compat.SHADOW_OPEN_18D
        sim.step()
    for _ in range(120):
        sim.step()

    s_final = sim.data.xpos[soda_bid].copy()
    in_bin = s_final[2] < 0.0 and -0.25 <= s_final[0] <= 0.0 and -0.25 <= s_final[1] <= 0.25
    print(f"Final soda pos: {np.round(s_final, 4)} | IN BIN: {in_bin}")
    assert in_bin, f"Failed to drop in bin! Final={s_final}"
    print(">>> SUCCESS: 100% PERFECT GRASP, LIFT, TRANSPORT, AND IN-BIN PLACEMENT! <<<")
    sim.close()

if __name__ == "__main__":
    test_true_vertical_grasp_cycle()
