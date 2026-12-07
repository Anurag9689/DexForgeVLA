import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface
from tests.test_full_grasp_reliability import create_mask_for_body

sim = MuJoCoInterface(soda_pos=[0.261, 0.203])
compat = RobotCompatibilityInterface(sim.model, sim.data)
for _ in range(50): sim.step()

mask = create_mask_for_body(sim, "soda_can")
compat.on_episode_start(mask)
traj = compat.build_execution_trajectory(np.zeros((64, 13)), traj_dt=1.0/60.0)

soda_bid = sim.model.body("soda_can").id
sim_substeps = 8

print(f"Traj length: {len(traj)}")
print(f"Phase durations in frames: reach=60, descend=30, grasp=42, lift=42, bin=60, drop=30, home=60")

# Let's inspect contacts during each step of descend (frame 60 to 90)
for idx, pt in enumerate(traj):
    sim.apply_action(pt[:7], pt[7:], infer_enabled=True)
    for _ in range(sim_substeps):
        sim.step()
    
    # Check contacts with soda_can
    if 50 <= idx <= 100:
        for i in range(sim.data.ncon):
            con = sim.data.contact[i]
            b1 = sim.model.geom_bodyid[con.geom1]
            b2 = sim.model.geom_bodyid[con.geom2]
            if b1 == soda_bid or b2 == soda_bid:
                other_b = b2 if b1 == soda_bid else b1
                other_name = sim.model.body(other_b).name
                g1_name = sim.model.geom(con.geom1).name
                g2_name = sim.model.geom(con.geom2).name
                c_force = np.zeros(6)
                mujoco.mj_contactForce(sim.model, sim.data, i, c_force)
                # Print any contact force > 0.1 N
                if abs(c_force[0]) > 0.05:
                    print(f"Frame {idx:2d}: Contact with {other_name} ({g1_name} vs {g2_name}) | normal_force={c_force[0]:.2f}N | con_pos={np.round(con.pos, 3)} | soda_pos={np.round(sim.data.xpos[soda_bid], 3)}")

