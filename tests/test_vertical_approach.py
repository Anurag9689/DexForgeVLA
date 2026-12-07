import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_vertical_approach_grasp():
    print("=== Testing Vertical Pre-Approach + Deep Grasp + Vertical Lift ===")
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

    # Solve IK for grasp pose: site at z = 0.08
    target_pos = np.array([init_soda[0], init_soda[1], 0.08])
    site_id = sim.model.site('grasp_site').id
    
    # Solve for q_grasp
    d = mujoco.MjData(sim.model)
    d.qpos[:7] = np.array([0.574, 1.761, -0.2, -1.09, 2.625, 2.148, -1.025])
    jacp = np.zeros((3, sim.model.nv))
    jacr = np.zeros((3, sim.model.nv))
    for _ in range(100):
        mujoco.mj_forward(sim.model, d)
        err = target_pos - d.site_xpos[site_id]
        if np.linalg.norm(err) < 2e-3:
            break
        mujoco.mj_jacSite(sim.model, d, jacp, jacr, site_id)
        J = jacp[:, :7]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err)
        d.qpos[:7] = np.clip(d.qpos[:7] + 0.4 * dq, sim.model.jnt_range[:7, 0], sim.model.jnt_range[:7, 1])
    q_grasp = d.qpos[:7].copy()

    # Pre-approach pose: raise Franka shoulder joint 1 or joint 3 by 10-12 cm in Z
    # In q_grasp, decreasing joint 1 raises the arm vertically!
    q_pre = q_grasp.copy()
    q_pre[1] -= 0.35 # raises hand by ~15 cm vertically!
    
    # Check pre-approach hand position:
    d.qpos[:7] = q_pre
    mujoco.mj_forward(sim.model, d)
    pre_site = d.site_xpos[site_id].copy()
    print(f"Pre-approach site pos: {np.round(pre_site, 4)} (height above table: {pre_site[2]*100:.1f} cm)")

    # Hand configurations:
    hand_pre = np.zeros(18)
    hand_pre[0] = -1.05 # THJ5 wide open
    hand_pre[1] = 1.22
    hand_pre[2] = 0.193
    hand_pre[3] = 0.426
    hand_pre[4] = 0.371
    
    # Power clamp
    hand_closed = np.array([
        0.639, 1.22, 0.193, 0.496, 0.59,
        0.00, 0.80, 1.60,
        0.00, 0.80, 1.60,
        0.00, 0.80, 1.60,
        0.00, 0.00, 0.80, 1.60
    ], dtype=np.float64)

    # 1. Move from HOME to PRE-APPROACH (high above table, hand wide open)
    print("Step 1: Moving to Pre-Approach high above table...")
    n_steps = 100
    for alpha in np.linspace(0, 1, n_steps):
        q_cur = (1 - alpha) * compat.FRANKA_HOME + alpha * q_pre
        sim.data.ctrl[sim.arm_actuator_ids] = q_cur
        sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
        sim.step()
    
    s1 = sim.data.xpos[soda_bid]
    print(f"Soda pos after pre-approach move: {np.round(s1, 4)}")
    assert np.linalg.norm(s1[:2] - init_soda[:2]) < 0.02, "Soda was knocked during approach!"

    # 2. Descend VERTICALLY from PRE-APPROACH to Q_GRASP
    print("Step 2: Descending vertically onto soda can...")
    for alpha in np.linspace(0, 1, 60):
        q_cur = (1 - alpha) * q_pre + alpha * q_grasp
        sim.data.ctrl[sim.arm_actuator_ids] = q_cur
        sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
        sim.step()

    s2 = sim.data.xpos[soda_bid]
    print(f"Soda pos after vertical descent: {np.round(s2, 4)}")
    assert np.linalg.norm(s2[:2] - init_soda[:2]) < 0.03, "Soda was knocked during descent!"

    # 3. Close hand firmly around can
    print("Step 3: Closing fingers in power grasp...")
    for alpha in np.linspace(0, 1, 60):
        h_cur = (1 - alpha) * hand_pre + alpha * hand_closed
        sim.data.ctrl[sim.hand_actuator_ids] = h_cur
        sim.step()

    s3 = sim.data.xpos[soda_bid]
    print(f"Soda pos after hand closed: {np.round(s3, 4)}")

    # 4. Lift VERTICALLY straight up
    print("Step 4: Lifting vertically straight up...")
    for alpha in np.linspace(0, 1, 80):
        q_cur = (1 - alpha) * q_grasp + alpha * q_pre
        sim.data.ctrl[sim.arm_actuator_ids] = q_cur
        sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
        sim.step()

    s4 = sim.data.xpos[soda_bid]
    print(f"Soda pos after vertical lift: {np.round(s4, 4)}")
    lift_height = s4[2] - init_soda[2]
    print(f"LIFT HEIGHT: {lift_height * 100:.1f} cm")
    assert s4[2] > 0.15, f"Soda can was not lifted! Z={s4[2]}"

    # 5. Move to BIN and release
    print("Step 5: Moving to bin and dropping object...")
    q_bin = compat.FRANKA_BIN_LEFT
    for alpha in np.linspace(0, 1, 100):
        q_cur = (1 - alpha) * q_pre + alpha * q_bin
        sim.data.ctrl[sim.arm_actuator_ids] = q_cur
        sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
        sim.step()

    # Open hand over bin
    for alpha in np.linspace(0, 1, 40):
        h_cur = (1 - alpha) * hand_closed + alpha * compat.SHADOW_OPEN_18D
        sim.data.ctrl[sim.hand_actuator_ids] = h_cur
        sim.step()

    for _ in range(100):
        sim.step()

    s_final = sim.data.xpos[soda_bid]
    print(f"Final soda pos in bin: {np.round(s_final, 4)}")
    assert s_final[2] < 0.0, "Object should be inside the bin (z < 0)!"
    print(">>> 100% PERFECT GRASP, LIFT, TRANSPORT, AND BIN PLACEMENT! <<<")
    sim.close()

if __name__ == "__main__":
    test_vertical_approach_grasp()
