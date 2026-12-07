import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_symmetric_grasp():
    print("=== Tuning Symmetric Top-Down Enclosing Grasp ===")
    config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    sim = MuJoCoInterface(soda_pos=[0.261, 0.203], chips_pos=[0.191, 0.059])
    compat = RobotCompatibilityInterface(sim.model, sim.data, config)
    for _ in range(50):
        sim.step()

    soda_bid = sim.model.body('soda_can').id
    init_soda = sim.data.xpos[soda_bid].copy()

    # Pre-grasp: open wide
    hand_pre = compat.SHADOW_PRE_TOP_18D.copy()

    # We want fingers and thumb to meet at the cylinder center
    # Actuators:
    # 0..4: THJ5, THJ4, THJ3, THJ2, THJ1
    # 5..7: FFJ4, FFJ3, FFJ0
    # 8..10: MFJ4, MFJ3, MFJ0
    # 11..13: RFJ4, RFJ3, RFJ0
    # 14..17: LFJ5, LFJ4, LFJ3, LFJ0
    for th5, th4, th2, th1, ff3, ff0 in [
        (0.20, 1.10, 0.35, 0.50, 0.90, 1.50),
        (0.35, 1.15, 0.40, 0.55, 0.85, 1.55),
        (0.45, 1.15, 0.30, 0.45, 0.95, 1.60),
        (0.50, 1.20, 0.40, 0.50, 0.90, 1.70),
    ]:
        hand_closed = np.array([
            th5, th4, 0.15, th2, th1,
            0.00, ff3, ff0,
            0.00, ff3, ff0,
            0.00, ff3, ff0,
            0.00, 0.00, ff3, ff0
        ], dtype=np.float64)

        # Reset sim
        sim.reset_to_home()
        sim.place_objects(soda_xy=[0.261, 0.203], chips_xy=[0.191, 0.059])
        for _ in range(50):
            sim.step()

        # IK for grasp_z = 0.085
        az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
        az_obj = np.arctan2(init_soda[1] - (-0.2), init_soda[0] - (-0.305))
        d_az = az_obj - az_ref

        q_seed = compat.FRANKA_REF_CENTER.copy()
        q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
        ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats["center"]

        offset_xy = compat._rot_z(d_az) @ np.array([-0.0041, -0.0199, 0.0])
        goal_pos = np.array([init_soda[0] + offset_xy[0], init_soda[1] + offset_xy[1], 0.085])

        d = mujoco.MjData(sim.model)
        d.qpos[:7] = q_seed.copy()
        jacp = np.zeros((3, sim.model.nv))
        jacr = np.zeros((3, sim.model.nv))
        eye6 = np.eye(6)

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
            JJT = J @ J.T + 1e-2 * eye6
            dq = J.T @ np.linalg.solve(JJT, err)
            d.qpos[:7] = np.clip(d.qpos[:7] + 0.5 * dq, compat.arm_lower, compat.arm_upper)

        q_grasp = d.qpos[:7].copy()
        q_pre = q_grasp.copy()
        q_pre[1] -= 0.35 # raise shoulder

        # Approach -> Descend -> Close -> Lift -> Bin
        for a in np.linspace(0, 1, 60):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*compat.FRANKA_HOME + a*q_pre
            sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
            sim.step()

        for a in np.linspace(0, 1, 40):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*q_grasp
            sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
            sim.step()

        for a in np.linspace(0, 1, 60):
            sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_pre + a*hand_closed
            sim.step()

        s_close = sim.data.xpos[soda_bid].copy()

        # Lift
        for a in np.linspace(0, 1, 60):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_grasp + a*q_pre
            sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
            sim.step()

        s_lift = sim.data.xpos[soda_bid].copy()
        lift_cm = (s_lift[2] - init_soda[2]) * 100

        # Move to bin
        for a in np.linspace(0, 1, 80):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*compat.FRANKA_BIN_LEFT
            sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
            sim.step()

        s_bin_air = sim.data.xpos[soda_bid].copy()

        # Drop into bin
        for a in np.linspace(0, 1, 40):
            sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_closed + a*compat.SHADOW_OPEN_18D
            sim.step()

        for _ in range(100):
            sim.step()

        s_final = sim.data.xpos[soda_bid].copy()
        in_bin = s_final[2] < 0.0
        print(f"th5={th5:.2f}, ff0={ff0:.2f} | close_shift={np.linalg.norm(s_close[:2]-init_soda[:2])*100:.1f}cm | lift={lift_cm:.1f}cm | bin_air_z={s_bin_air[2]:.2f}m | in_bin={in_bin} (z={s_final[2]:.2f})")

    sim.close()

if __name__ == "__main__":
    test_symmetric_grasp()
