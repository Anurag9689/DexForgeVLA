import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

test_cases = [
    ("soda_can", [0.261, 0.203]),
    ("soda_can", [0.20, 0.25]),
    ("soda_can", [0.18, -0.18]),
    ("soda_can", [0.25, 0.0]),
    ("soda_can", [0.22, 0.12]),
    ("chips_packet", [0.30, 0.0]),
    ("chips_packet", [0.22, 0.15]),
    ("chips_packet", [0.19, -0.10]),
]

for obj_name, pos in test_cases:
    if obj_name == "soda_can":
        sim = MuJoCoInterface(soda_pos=pos, chips_pos=[0.191, 0.059])
    else:
        sim = MuJoCoInterface(soda_pos=[0.261, 0.203], chips_pos=pos)
    
    for _ in range(50):
        sim.step()
    
    compat = RobotCompatibilityInterface(sim.model, sim.data)
    bid = sim.model.body(obj_name).id
    init_obj = sim.data.xpos[bid].copy()

    compat.reset_episode()
    compat.target_body_name = obj_name
    compat.target_body_id = bid
    compat.target_xyz = init_obj.copy()

    q_grasp, hand_pre, hand_closed, q_bin = compat.solve_franka_grasp_ik(init_obj, obj_name)
    compat.q_grasp = q_grasp
    compat.hand_pre_18d = hand_pre
    compat.hand_closed_18d = hand_closed
    compat.q_bin = q_bin

    traj = compat.build_execution_trajectory(np.zeros((64, 13)), traj_dt=1.0/60.0)

    for idx, frame in enumerate(traj):
        arm_target = frame[:7]
        hand_target = frame[7:]
        sim.apply_action(arm_target, hand_target, infer_enabled=True)
        for _ in range(8):
            sim.step()

    final_obj = sim.data.xpos[bid].copy()
    in_bin = final_obj[2] < 0.0 and -0.25 <= final_obj[0] <= 0.0 and -0.25 <= final_obj[1] <= 0.25
    print(f"[{obj_name:12s} @ {pos}] -> final={np.round(final_obj, 3)} | In Bin: {in_bin}")
