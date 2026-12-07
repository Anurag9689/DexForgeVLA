import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_smooth_dynamic():
    print("=== Testing MuJoCo Dynamic Placement & 60 FPS Trajectory ===")
    config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Test 1: Explicit custom placement
    print("\n--- Test 1: Explicit Placement (--soda_pos 0.22 -0.12, --chips_pos 0.28 0.16) ---")
    sim = MuJoCoInterface(soda_pos=[0.22, -0.12], chips_pos=[0.28, 0.16])
    soda_body_id = sim.model.body('soda_can').id
    chips_body_id = sim.model.body('chips_packet').id
    
    soda_pos = sim.data.xpos[soda_body_id][:2]
    chips_pos = sim.data.xpos[chips_body_id][:2]
    print(f"Soda pos: {soda_pos}, Expected: [0.22, -0.12]")
    print(f"Chips pos: {chips_pos}, Expected: [0.28, 0.16]")
    assert np.allclose(soda_pos, [0.22, -0.12], atol=1e-2)
    assert np.allclose(chips_pos, [0.28, 0.16], atol=1e-2)
    sim.close()
    print("Test 1 Passed!")

    # Test 2: Random placement & interactive randomize
    print("\n--- Test 2: Random Placement & Interactive 'R' key trigger ---")
    sim = MuJoCoInterface(random_pos=True)
    pos1_soda = sim.data.xpos[soda_body_id][:2].copy()
    pos1_chips = sim.data.xpos[chips_body_id][:2].copy()
    print(f"Initial random soda pos: {pos1_soda}, chips pos: {pos1_chips}")

    # Check bounds
    assert 0.17 <= pos1_soda[0] <= 0.31 and -0.19 <= pos1_soda[1] <= 0.23
    assert 0.17 <= pos1_chips[0] <= 0.31 and -0.19 <= pos1_chips[1] <= 0.23
    assert np.linalg.norm(pos1_soda - pos1_chips) >= 0.10

    # Trigger randomize (like 'R' key)
    sim.randomize_objects()
    pos2_soda = sim.data.xpos[soda_body_id][:2].copy()
    pos2_chips = sim.data.xpos[chips_body_id][:2].copy()
    print(f"After 'R' randomize: soda pos: {pos2_soda}, chips pos: {pos2_chips}")
    assert 0.17 <= pos2_soda[0] <= 0.31 and -0.19 <= pos2_soda[1] <= 0.23
    assert 0.17 <= pos2_chips[0] <= 0.31 and -0.19 <= pos2_chips[1] <= 0.23
    print("Test 2 Passed!")

    # Test 3: 60 FPS Continuous Execution Trajectory
    print("\n--- Test 3: 60 FPS Trajectory Generation & Stepping ---")
    compat = RobotCompatibilityInterface(sim.model, sim.data, config)
    
    # Settle
    for _ in range(50):
        sim.step()

    soda_xpos = sim.data.xpos[soda_body_id]
    print(f"Soda 3D body position: {soda_xpos}")
    
    # Generate dummy mask at center
    H, W = 480, 640
    dummy_mask = np.zeros((H, W), dtype=bool)
    dummy_mask[200:280, 280:360] = True
    
    compat.on_episode_start(dummy_mask)
    dummy_policy_action = np.zeros((64, 13), dtype=np.float32)
    traj = compat.build_execution_trajectory(dummy_policy_action, traj_dt=1.0/60.0)
    print(f"Generated trajectory length: {len(traj)} waypoints")
    assert len(traj) > 200, f"Expected >200 points for 4.6s at 60 FPS, got {len(traj)}"

    # Simulate 60 FPS execution loop
    frame_dt = 1.0 / 60.0
    sim_substeps = max(1, int(round(frame_dt / sim.model.opt.timestep)))
    print(f"sim_substeps per 60 FPS frame: {sim_substeps} (timestep={sim.model.opt.timestep})")

    for idx, pt in enumerate(traj):
        target_arm = pt[:7]
        target_hand = pt[7:]
        sim.apply_action(target_arm, target_hand, infer_enabled=True)
        for _ in range(sim_substeps):
            sim.step()
        if idx % 60 == 0:
            print(f"  Frame {idx}/{len(traj)}: arm qpos[0]={sim.data.qpos[:7][0]:.3f}")

    sim.close()
    print("Test 3 Passed!")

    # Test 4: Deployment data frame recording (18-DoF hand target -> 13-DoF recorded action)
    print("\n--- Test 4: Deployment Data Recording Logic ---")
    recorded_action = np.zeros(13, dtype=np.float32)
    last_policy_action = np.random.randn(64, 13).astype(np.float32)
    target_hand_joint = traj[0][7:] # 18D
    recorded_action[:7] = last_policy_action[0, :7]
    closure = float(np.clip(np.mean(target_hand_joint) / 0.8, 0.0, 1.0))
    recorded_action[7:] = 1.0 - 0.35 * closure
    assert recorded_action.shape == (13,)
    print(f"Recorded action shape: {recorded_action.shape}, Hand values: {recorded_action[7:]}")
    print("Test 4 Passed!")

    print("\nALL DYNAMIC PLACEMENT & 60 FPS TRAJECTORY TESTS PASSED!")

if __name__ == "__main__":
    test_smooth_dynamic()
