import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface

def test_grasp_strategies():
    print("=== Testing Grasp Strategies on soda_can ===")
    
    # We want to test different palm orientations and grasp heights:
    # Strategy A: Top-Down Grasp (palm pointing down -Z, fingers curled around can from sides)
    # Strategy B: Side Power Grasp (palm pointing horizontally, fingers wrapping cylinder)
    # Strategy C: Pinch / Cage Grasp
    
    m = mujoco.MjModel.from_xml_path('franka_shadow_scene.xml')
    d = mujoco.MjData(m)
    
    # Let's see what happens if we position the palm directly over the can
    # with fingers extending downward around the cylinder:
    # If palm is at [soda_x, soda_y, soda_z + 0.12]
    # Palm normal (-Y) pointing DOWN towards table [0, 0, -1]
    # Fingers (+Z) pointing horizontally or down
    
    # Let's inspect the hand frames
    palm_id = m.body('rh_palm').id
    grasp_site_id = m.site('grasp_site').id
    
    print("Testing various hand orientations and closures...")

if __name__ == "__main__":
    test_grasp_strategies()
