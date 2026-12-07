import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def debug_hand_can_alignment():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    sim = MuJoCoInterface(soda_pos=[0.261, 0.203], chips_pos=[0.191, 0.059])
    compat = RobotCompatibilityInterface(sim.model, sim.data, config)
    for _ in range(50):
        sim.step()

    soda_bid = sim.model.body('soda_can').id
    soda_xyz = sim.data.xpos[soda_bid].copy()

    q_grasp, hand_pre, hand_closed, q_bin = compat.solve_franka_grasp_ik(soda_xyz, "soda_can")
    
    # Put robot in q_grasp and inspect
    sim.data.qpos[:7] = q_grasp
    sim.data.ctrl[sim.arm_actuator_ids] = q_grasp
    mujoco.mj_forward(sim.model, sim.data)

    palm_pos = sim.data.xpos[sim.model.body('rh_palm').id]
    site_pos = sim.data.site_xpos[sim.model.site('grasp_site').id]
    palm_mat = sim.data.xmat[sim.model.body('rh_palm').id].reshape(3, 3)
    
    # Check fingertips
    ff_pos = sim.data.xpos[sim.model.body('rh_ffdistal').id]
    th_pos = sim.data.xpos[sim.model.body('rh_thdistal').id]

    print("--- Alignment Debug ---")
    print(f"Soda can pos:     {np.round(soda_xyz, 4)}")
    print(f"Grasp site pos:   {np.round(site_pos, 4)}")
    print(f"Difference (site - soda): {np.round(site_pos - soda_xyz, 4)}")
    print(f"Palm center pos:  {np.round(palm_pos, 4)}")
    print(f"Index distal pos: {np.round(ff_pos, 4)}")
    print(f"Thumb distal pos: {np.round(th_pos, 4)}")
    print("Palm X axis (normal):", np.round(palm_mat[:, 0], 3))
    print("Palm Y axis:", np.round(palm_mat[:, 1], 3))
    print("Palm Z axis:", np.round(palm_mat[:, 2], 3))
    
    # Check contacts between robot and soda can
    sim.step()
    contacts = []
    for i in range(sim.data.ncon):
        con = sim.data.contact[i]
        g1 = sim.model.geom(con.geom1).name
        g2 = sim.model.geom(con.geom2).name
        b1 = sim.model.body(sim.model.geom_bodyid[con.geom1]).name
        b2 = sim.model.body(sim.model.geom_bodyid[con.geom2]).name
        if 'soda' in b1 or 'soda' in b2:
            contacts.append((b1, b2, con.dist))
    print(f"Contacts with soda: {contacts}")
    sim.close()

if __name__ == "__main__":
    debug_hand_can_alignment()
