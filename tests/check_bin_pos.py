import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

sim = MuJoCoInterface()
compat = RobotCompatibilityInterface(sim.model, sim.data)

for name, q in [("HOME", compat.FRANKA_HOME), ("BIN_LEFT", compat.FRANKA_BIN_LEFT), ("BIN_CENTER", compat.FRANKA_BIN_CENTER), ("BIN_RIGHT", compat.FRANKA_BIN_RIGHT)]:
    sim.data.qpos[:7] = q
    mujoco.mj_forward(sim.model, sim.data)
    site = sim.data.site_xpos[compat.grasp_site_id].copy()
    palm = sim.data.xpos[compat.palm_body_id].copy()
    print(f"{name:12s}: site={np.round(site, 3)}, palm={np.round(palm, 3)}")

# Bin body pos
bin_bid = sim.model.body("bin").id
print(f"Bin body pos: {np.round(sim.data.xpos[bin_bid], 3)}")
