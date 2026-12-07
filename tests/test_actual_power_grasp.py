import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface

def test_actual_power_grasp():
    q_grasp = np.array([0.574, 1.761, -0.2, -1.09, 2.625, 2.148, -1.025])
    
    # Pre-grasp: open thumb wide, fingers straight
    hand_pre = np.zeros(18)
    hand_pre[0] = -1.05 # THJ5 wide open
    hand_pre[1] = 1.22  # THJ4
    hand_pre[2] = 0.193
    hand_pre[3] = 0.426
    hand_pre[4] = 0.371
    
    # Powerful clamp
    hand_closed = np.array([
        0.639, 1.22, 0.193, 0.496, 0.59,
        0.00, 0.80, 1.60,
        0.00, 0.80, 1.60,
        0.00, 0.80, 1.60,
        0.00, 0.00, 0.80, 1.60
    ], dtype=np.float64)

    sim = MuJoCoInterface(soda_pos=[0.261, 0.203], chips_pos=[0.191, 0.059])
    for _ in range(50):
        sim.step()

    soda_bid = sim.model.body('soda_can').id
    init_soda = sim.data.xpos[soda_bid].copy()
    print(f"Initial soda: {np.round(init_soda, 4)}")

    # Move arm to grasp pose with hand open
    sim.data.ctrl[sim.arm_actuator_ids] = q_grasp
    sim.data.ctrl[sim.hand_actuator_ids] = hand_pre
    for _ in range(150):
        sim.step()

    mid_soda = sim.data.xpos[soda_bid].copy()
    print(f"Soda pos with hand around it: {np.round(mid_soda, 4)}")

    # Close hand
    sim.data.ctrl[sim.hand_actuator_ids] = hand_closed
    for _ in range(150):
        sim.step()

    grasped_soda = sim.data.xpos[soda_bid].copy()
    print(f"Soda pos after grasp: {np.round(grasped_soda, 4)}")

    # Lift arm straight up
    q_lift = q_grasp.copy()
    q_lift[1] -= 0.45 # raise Franka shoulder
    sim.data.ctrl[sim.arm_actuator_ids] = q_lift
    for _ in range(250):
        sim.step()

    lifted_soda = sim.data.xpos[soda_bid].copy()
    print(f"Soda pos after lift: {np.round(lifted_soda, 4)}")
    lift_height = lifted_soda[2] - init_soda[2]
    print(f"LIFT HEIGHT: {lift_height * 100:.1f} cm")
    assert lifted_soda[2] > 0.15, f"Failed to lift! Z={lifted_soda[2]}"
    print(">>> ROCK SOLID GRASP AND LIFT SUCCEEDED! <<<")
    sim.close()

if __name__ == "__main__":
    test_actual_power_grasp()
