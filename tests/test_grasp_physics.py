import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_grasp_strengths():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Hand closure presets to test
    # Actuators:
    # 0..4: THJ5, THJ4, THJ3, THJ2, THJ1
    # 5..7: FFJ4, FFJ3, FFJ0
    # 8..10: MFJ4, MFJ3, MFJ0
    # 11..13: RFJ4, RFJ3, RFJ0
    # 14..17: LFJ5, LFJ4, LFJ3, LFJ0
    
    # Powerful enveloping cylindrical grasp:
    power_cylinder = np.array([
        0.55, 1.20, 0.15, 0.45, 0.60, # Thumb wrapped around
        0.00, 0.90, 1.80,             # Index firmly curled
        0.00, 0.90, 1.80,             # Middle firmly curled
        0.00, 0.90, 1.80,             # Ring firmly curled
        0.00, 0.00, 0.90, 1.80        # Little firmly curled
    ], dtype=np.float64)

    # Test with soda at [0.261, 0.203]
    for z_offset in [0.0, -0.02, -0.04, -0.05]:
        sim = MuJoCoInterface(soda_pos=[0.261, 0.203], chips_pos=[0.191, 0.059])
        compat = RobotCompatibilityInterface(sim.model, sim.data, config)
        for _ in range(50):
            sim.step()
        
        soda_bid = sim.model.body('soda_can').id
        soda_xyz = sim.data.xpos[soda_bid].copy()

        # Solve IK with z_offset
        test_xyz = soda_xyz.copy()
        test_xyz[2] += z_offset
        q_grasp, _, _, q_bin = compat.solve_franka_grasp_ik(test_xyz, "soda_can")

        # Let's test grasping:
        # 1. Approach to pre-grasp (above)
        # 2. Descend to q_grasp
        # 3. Close with power_cylinder
        # 4. Lift vertically
        
        # Test direct grasp
        sim.data.qpos[:7] = q_grasp
        sim.data.ctrl[sim.arm_actuator_ids] = q_grasp
        sim.data.ctrl[sim.hand_actuator_ids] = compat.SHADOW_OPEN_18D
        for _ in range(100):
            sim.step()

        # Close hand firmly
        sim.data.ctrl[sim.hand_actuator_ids] = power_cylinder
        for _ in range(150):
            sim.step()

        # Lift arm by raising joint 1 or joint 3
        q_lift = q_grasp.copy()
        q_lift[1] -= 0.35 # Franka joint 2 raises shoulder
        sim.data.ctrl[sim.arm_actuator_ids] = q_lift
        for _ in range(200):
            sim.step()

        final_soda_pos = sim.data.xpos[soda_bid]
        lifted = final_soda_pos[2] > 0.15
        print(f"z_offset={z_offset:+.2f}m | Soda Z after lift: {final_soda_pos[2]:.4f}m | Lifted: {lifted} | Pos: {np.round(final_soda_pos, 3)}")
        sim.close()

if __name__ == "__main__":
    test_grasp_strengths()
