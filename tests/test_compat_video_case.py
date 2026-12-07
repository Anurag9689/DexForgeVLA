import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_compat_on_soda():
    sim = MuJoCoInterface(soda_pos=[0.261, 0.203])
    compat = RobotCompatibilityInterface(sim.model, sim.data)
    for _ in range(50):
        sim.step()

    # Mask simulation: target soda_can
    soda_bid = sim.model.body('soda_can').id
    init_soda = sim.data.xpos[soda_bid].copy()
    print(f"Initial soda: {np.round(init_soda, 4)}")

    # Set up compat
    compat.reset_episode()
    compat.target_body_name = "soda_can"
    compat.target_body_id = soda_bid
    compat.target_xyz = init_soda.copy()
    q_grasp, hand_pre, hand_closed, q_bin = compat.solve_franka_grasp_ik(init_soda, "soda_can")
    compat.q_grasp = q_grasp
    compat.hand_pre_18d = hand_pre
    compat.hand_closed_18d = hand_closed
    compat.q_bin = q_bin

    print(f"q_grasp: {np.round(q_grasp, 3)}")
    print(f"q_bin: {np.round(q_bin, 3)}")

    # Build trajectory
    traj = compat.build_execution_trajectory(np.zeros((64, 13)), traj_dt=1.0/60.0)
    print(f"Traj length: {len(traj)} frames")

    # Step through trajectory at 60 FPS (8 sim substeps per frame)
    sim_substeps = 8
    phase_names = ["reach", "grasp", "lift", "drop", "home"]
    # 60 frames reach, 48 frames grasp, 72 frames lift, 36 frames drop, 60 frames home
    
    for idx, frame in enumerate(traj):
        arm_target = frame[:7]
        hand_target = frame[7:]
        sim.apply_action(arm_target, hand_target, infer_enabled=True)
        for _ in range(sim_substeps):
            sim.step()
        
        if idx in [59, 107, 179, 215, 275]:
            s_pos = sim.data.xpos[soda_bid].copy()
            site_pos = sim.data.site_xpos[compat.grasp_site_id].copy()
            print(f"Frame {idx:3d}: soda={np.round(s_pos, 4)}, site={np.round(site_pos, 4)}")

    final_soda = sim.data.xpos[soda_bid].copy()
    in_bin = final_soda[2] < 0.0 and -0.25 <= final_soda[0] <= 0.0 and -0.25 <= final_soda[1] <= 0.25
    print(f"Final soda pos: {np.round(final_soda, 4)} | In bin: {in_bin}")

test_compat_on_soda()
