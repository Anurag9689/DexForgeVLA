import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from sim_grasp import PRESET_1

sim = MuJoCoInterface()
palm_id = sim.model.body("rh_palm").id
site_id = sim.model.site("grasp_site").id

# 1. Inspect PRESET_1 K2
sim.data.qpos[:7] = PRESET_1['K2'][:7]
sim.data.ctrl[sim.hand_actuator_ids] = PRESET_1['K2'][7:7+len(sim.hand_actuator_ids)]
mujoco.mj_forward(sim.model, sim.data)

print("PRESET_1 K2:")
print("Palm xpos:", np.round(sim.data.xpos[palm_id], 4))
print("Site xpos:", np.round(sim.data.site_xpos[site_id], 4))
palm_mat = sim.data.xmat[palm_id].reshape(3, 3)
print("Palm xmat:\n", np.round(palm_mat, 3))

# Check lowest point on palm geoms in PRESET_1
palm_geom_start = sim.model.body_geomadr[palm_id]
palm_geom_num = sim.model.body_geomnum[palm_id]
lowest_palm = min(sim.data.geom_xpos[gid][2] - sim.model.geom_size[gid][2] for gid in range(palm_geom_start, palm_geom_start + palm_geom_num))
print(f"Lowest palm geom z in PRESET_1: {lowest_palm:.4f}m (Can Top = 0.1607m)")

fingers = ["rh_thdistal", "rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal"]
for f in fingers:
    bid = sim.model.body(f).id
    print(f"  {f:12s} pos: {np.round(sim.data.xpos[bid], 3)}")

# Check contacts if soda is present at [0.2, 0.25]
soda_bid = sim.model.body("soda_can").id
sim.data.qpos[sim.model.jnt_qposadr[sim.model.body_jntadr[soda_bid]]:sim.model.jnt_qposadr[sim.model.body_jntadr[soda_bid]]+3] = [0.2, 0.25, 0.05]
mujoco.mj_forward(sim.model, sim.data)
print(f"\nContacts at PRESET_1 K2 with soda:")
for i in range(sim.data.ncon):
    con = sim.data.contact[i]
    b1 = sim.model.geom_bodyid[con.geom1]
    b2 = sim.model.geom_bodyid[con.geom2]
    if b1 == soda_bid or b2 == soda_bid:
        other = b2 if b1 == soda_bid else b1
        print(f"  Contact with {sim.model.body(other).name}: dist={con.dist:.4f}")
