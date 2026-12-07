import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_soda_grasp():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Spawn soda_can at [0.261, 0.203] as in the user's video
    sim = MuJoCoInterface(soda_pos=[0.261, 0.203], chips_pos=[0.191, 0.059])
    compat = RobotCompatibilityInterface(sim.model, sim.data, config)

    for _ in range(50):
        sim.step()

    soda_bid = sim.model.body('soda_can').id
    soda_xyz = sim.data.xpos[soda_bid].copy()
    print(f"Target soda_can 3D pos: {soda_xyz}")

    compat.target_body_name = "soda_can"
    compat.target_body_id = soda_bid
    compat.target_xyz = soda_xyz
    q_grasp, hand_pre, hand_closed, q_bin = compat.solve_franka_grasp_ik(soda_xyz, "soda_can")
    compat.q_grasp = q_grasp
    compat.hand_pre_18d = hand_pre
    compat.hand_closed_18d = hand_closed
    compat.q_bin = q_bin

    print(f"q_grasp: {np.round(q_grasp, 3)}")
    print(f"hand_closed[:5] (thumb): {np.round(hand_closed[:5], 3)}")
    print(f"hand_closed[5:8] (index): {np.round(hand_closed[5:8], 3)}")

    traj = compat.build_execution_trajectory(np.zeros((64, 13)), traj_dt=1.0/60.0)
    sim_substeps = max(1, int(round((1.0/60.0) / sim.model.opt.timestep)))

    max_z = 0.0
    for idx, pt in enumerate(traj):
        target_arm = pt[:7]
        target_hand = pt[7:]
        sim.apply_action(target_arm, target_hand, infer_enabled=True)
        for _ in range(sim_substeps):
            sim.step()
        s_pos = sim.data.xpos[soda_bid]
        max_z = max(max_z, s_pos[2])
        if idx % 30 == 0 or idx == len(traj) - 1:
            print(f"Step {idx:3d}/{len(traj)}: soda z={s_pos[2]:.4f}, pos={np.round(s_pos, 3)}")

    final_pos = sim.data.xpos[soda_bid]
    print(f"Max Z achieved: {max_z:.4f} (initial was {soda_xyz[2]:.4f})")
    print(f"Final pos: {np.round(final_pos, 3)}")
    sim.close()

if __name__ == "__main__":
    test_soda_grasp()
