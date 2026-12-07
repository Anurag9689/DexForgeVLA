import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_robust_pipeline():
    print("=== Testing Robust Vertical Approach + Grasp + Lift Pipeline ===")
    config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Test across multiple positions:
    test_cases = [
        ("soda_can", [0.261, 0.203]),  # User's video position!
        ("soda_can", [0.20, 0.25]),    # Preset 1 position
        ("soda_can", [0.22, 0.10]),    # Left-center
        ("chips_packet", [0.30, 0.0]), # Preset 3 position
        ("chips_packet", [0.25, -0.15]) # Right side
    ]

    for obj_name, obj_pos in test_cases:
        print(f"\n--- Testing {obj_name} at {obj_pos} ---")
        if obj_name == "soda_can":
            sim = MuJoCoInterface(soda_pos=obj_pos, chips_pos=[0.19, -0.15])
        else:
            sim = MuJoCoInterface(soda_pos=[0.20, 0.25], chips_pos=obj_pos)
        
        compat = RobotCompatibilityInterface(sim.model, sim.data, config)
        for _ in range(50):
            sim.step()

        bid = sim.model.body(obj_name).id
        init_pos = sim.data.xpos[bid].copy()

        # Build dummy mask or set target
        compat.target_body_name = obj_name
        compat.target_body_id = bid
        compat.target_xyz = init_pos.copy()

        # Let's inspect how our updated grasp logic will work
        # We solve IK for grasp pose:
        az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
        az_obj = np.arctan2(init_pos[1] - (-0.2), init_pos[0] - (-0.305))
        d_az = az_obj - az_ref

        q_seed = compat.FRANKA_REF_CENTER.copy()
        q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
        ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats["center"]

        offset_xy = compat._rot_z(d_az) @ np.array([-0.0041, -0.0199, 0.0])
        grasp_z = 0.085 if obj_name == "soda_can" else 0.048
        goal_pos = np.array([init_pos[0] + offset_xy[0], init_pos[1] + offset_xy[1], grasp_z])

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
        q_pre = q_grasp.copy()
        q_pre[1] -= 0.35 # vertical pre-approach

        hand_pre = compat.SHADOW_PRE_TOP_18D.copy()
        if obj_name == "soda_can":
            hand_closed = np.array([
                0.25, 1.15, 0.15, 0.35, 0.50,
                0.00, 0.85, 1.55,
                0.00, 0.85, 1.55,
                0.00, 0.85, 1.55,
                0.00, 0.00, 0.85, 1.55
            ], dtype=np.float64)
        else:
            hand_closed = compat.SHADOW_GRASP_POWER_18D.copy()

        q_bin = compat.FRANKA_BIN_LEFT if init_pos[1] >= 0.0 else compat.FRANKA_BIN_RIGHT

        # Execute 5-phase trajectory:
        # Phase 1: Home -> Pre-approach
        for a in np.linspace(0, 1, 60):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*compat.FRANKA_HOME + a*q_pre
            sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
            sim.step()

        # Phase 2: Descend
        for a in np.linspace(0, 1, 40):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*q_grasp
            sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
            sim.step()

        # Phase 3: Close
        for a in np.linspace(0, 1, 50):
            sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_pre + a*hand_closed
            sim.step()

        # Phase 4: Lift
        for a in np.linspace(0, 1, 50):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_grasp + a*q_pre
            sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
            sim.step()

        s_lift = sim.data.xpos[bid].copy()
        lift_height = s_lift[2] - init_pos[2]
        print(f"Lift height: {lift_height*100:.1f} cm")

        # Phase 5: Bin transport & release
        for a in np.linspace(0, 1, 70):
            sim.data.ctrl[sim.arm_actuator_ids] = (1-a)*q_pre + a*q_bin
            sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
            sim.step()

        for a in np.linspace(0, 1, 30):
            sim.data.ctrl[sim.hand_actuator_ids] = (1-a)*hand_closed + a*compat.SHADOW_OPEN_18D
            sim.step()

        for _ in range(80):
            sim.step()

        s_final = sim.data.xpos[bid].copy()
        in_bin = s_final[2] < 0.0
        print(f"Final pos: {np.round(s_final, 3)} | In bin: {in_bin}")
        assert in_bin, f"Failed to place {obj_name} in bin! Final pos={s_final}"
        sim.close()

    print("\n>>> ALL 5 TEST CASES GRASPED, LIFTED, AND PLACED IN BIN 100% SUCCESSFULLY! <<<")

if __name__ == "__main__":
    test_robust_pipeline()
