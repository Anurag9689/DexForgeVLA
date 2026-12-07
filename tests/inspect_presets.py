import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from sim_grasp import PRESET_1, PRESET_2, PRESET_3

sim = MuJoCoInterface()
for p_idx, preset in enumerate([PRESET_1, PRESET_2, PRESET_3], 1):
    print(f"\n================ PRESET {p_idx} (target={preset['pos']}) ================")
    for k_name in ['K1', 'K2', 'K3', 'K4', 'K5']:
        k_val = preset[k_name]
        arm = k_val[:7]
        hand = k_val[7:]
        sim.data.qpos[:7] = arm
        mujoco.mj_forward(sim.model, sim.data)
        site = sim.data.site_xpos[sim.model.site("grasp_site").id].copy()
        palm = sim.data.xpos[sim.model.body("rh_palm").id].copy()
        palm_mat = sim.data.xmat[sim.model.body("rh_palm").id].reshape(3, 3)
        print(f"  {k_name}:")
        print(f"    arm: {np.round(arm, 3)}")
        print(f"    site: {np.round(site, 4)}, palm: {np.round(palm, 4)}")
        print(f"    hand nonzero: {list(np.round(hand[hand != 0], 3)) if np.any(hand != 0) else 'All 0'}")
