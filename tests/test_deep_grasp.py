import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface

def test_deep_grasp():
    q_grasp = np.array([0.451, 1.713, 0.0, -1.109, 0.0, 2.795, -0.786])
    
    # Hand open (pre-grasp)
    hand_open = np.zeros(18)
    # Set thumb slightly abducted to clear can on approach
    hand_open[0] = -0.5
    
    # Power cylinder grasp
    power_grasp = np.array([
        0.55, 1.20, 0.15, 0.45, 0.60,
        0.00, 0.90, 1.80,
        0.00, 0.90, 1.80,
        0.00, 0.90, 1.80,
        0.00, 0.00, 0.90, 1.80
    ], dtype=np.float64)

    sim = MuJoCoInterface(soda_pos=[0.261, 0.203], chips_pos=[0.191, 0.059])
    for _ in range(50):
        sim.step()

    soda_bid = sim.model.body('soda_can').id
    init_pos = sim.data.xpos[soda_bid].copy()
    print(f"Initial soda pos: {np.round(init_pos, 4)}")

    # Move to grasp pose
    sim.data.qpos[:7] = q_grasp
    sim.data.ctrl[sim.arm_actuator_ids] = q_grasp
    sim.data.ctrl[sim.hand_actuator_ids] = hand_open
    for _ in range(100):
        sim.step()

    s_pos = sim.data.xpos[soda_bid]
    print(f"After arm at grasp: soda pos: {np.round(s_pos, 4)}")

    # Close hand
    sim.data.ctrl[sim.hand_actuator_ids] = power_grasp
    for _ in range(150):
        sim.step()

    s_pos = sim.data.xpos[soda_bid]
    print(f"After hand closed: soda pos: {np.round(s_pos, 4)}")

    # Lift arm
    q_lift = q_grasp.copy()
    q_lift[1] -= 0.4 # raise shoulder
    sim.data.ctrl[sim.arm_actuator_ids] = q_lift
    for _ in range(200):
        sim.step()

    final_soda = sim.data.xpos[soda_bid]
    print(f"FINAL soda pos after lift: {np.round(final_soda, 4)}")
    lift_height = final_soda[2] - init_pos[2]
    print(f"LIFT HEIGHT: {lift_height*100:.1f} cm")
    assert final_soda[2] > 0.15, f"Failed to lift! Z={final_soda[2]}"
    print("SUCCESSFULLY GRASPED AND LIFTED!")
    sim.close()

if __name__ == "__main__":
    test_deep_grasp()
