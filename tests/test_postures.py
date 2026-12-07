import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, yaml, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def test_grasp_postures():
    sim = MuJoCoInterface(soda_pos=[0.261, 0.203])
    compat = RobotCompatibilityInterface(sim.model, sim.data)
    for _ in range(50):
        sim.step()

    soda_bid = sim.model.body('soda_can').id
    soda_geom_pos = sim.data.geom_xpos[sim.model.body_geomadr[soda_bid]].copy()
    print(f"Soda geom pos: {soda_geom_pos}")

    # Let's inspect the grasp site relative to palm
    sid = compat.grasp_site_id
    palm_id = compat.palm_body_id
    
    # In rh_palm body coordinates, what are the positions of the fingertips?
    fingers = ["rh_thdistal", "rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal"]
    for f in fingers:
        f_bid = sim.model.body(f).id
        print(f"Finger {f} local to palm: {sim.data.xpos[f_bid] - sim.data.xpos[palm_id]}")

test_grasp_postures()
