import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def inspect_grasp():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    sim = MuJoCoInterface(soda_pos=[0.261, 0.203], chips_pos=[0.191, 0.059])
    compat = RobotCompatibilityInterface(sim.model, sim.data, config)
    for _ in range(50):
        sim.step()

    soda_bid = sim.model.body('soda_can').id
    init_soda = sim.data.xpos[soda_bid].copy()
    print(f"Initial soda: {np.round(init_soda, 4)}")

    # Let's check geom bounds of soda_can
    soda_gid = sim.model.body_geomadr[soda_bid]
    print(f"Soda geom rbound: {sim.model.geom_rbound[soda_gid]}")
    print(f"Soda geom size: {sim.model.geom_size[soda_gid]}")
    print(f"Soda mass: {sim.model.body_mass[soda_bid]}")

    # Let's inspect grasp_site vs palm vs fingertips
    for site_name in ["grasp_site"]:
        sid = sim.model.site(site_name).id
        print(f"Site {site_name} local pos: {sim.model.site_pos[sid]}")

    # Inspect fingertips bodies/geoms
    fingertip_bodies = ["rh_thdistal", "rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal"]
    for b in fingertip_bodies:
        bid = sim.model.body(b).id
        print(f"Body {b} id={bid}")

inspect_grasp()
