import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface
from tests.test_full_grasp_reliability import create_mask_for_body

sim = MuJoCoInterface(soda_pos=[0.200, -0.150], chips_pos=[0.220, 0.150])
compat = RobotCompatibilityInterface(sim.model, sim.data)
for _ in range(50): sim.step()

mask = create_mask_for_body(sim, "chips_packet")
compat.on_episode_start(mask)
traj = compat.build_execution_trajectory(np.zeros((64, 13)), traj_dt=1.0/60.0)

bid = sim.model.body("chips_packet").id
sim_substeps = max(1, int(round((1.0/60.0) / sim.model.opt.timestep)))

for idx, pt in enumerate(traj):
    sim.apply_action(pt[:7], pt[7:], infer_enabled=True)
    for _ in range(sim_substeps):
        sim.step()
    if idx % 30 == 0:
        print(f"Step {idx:3d}/{len(traj)}: chips pos = {np.round(sim.data.xpos[bid], 3)}")

print(f"At trajectory end: chips pos = {np.round(sim.data.xpos[bid], 3)}")

# Let's inspect contacts
for _ in range(100):
    sim.step()
print(f"After 100 extra steps: chips pos = {np.round(sim.data.xpos[bid], 3)}")

for i in range(sim.data.ncon):
    con = sim.data.contact[i]
    b1 = sim.model.geom_bodyid[con.geom1]
    b2 = sim.model.geom_bodyid[con.geom2]
    if b1 == bid or b2 == bid:
        other_b = b2 if b1 == bid else b1
        bname = sim.model.body(other_b).name
        print(f"Contact with: {bname} (geom {sim.model.geom(con.geom1).name} vs {sim.model.geom(con.geom2).name}), pos={con.pos}, dist={con.dist:.4f}")
