import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import mujoco
from mujoco_interface import MuJoCoInterface

sim = MuJoCoInterface()
for i in range(7):
    print(f"Actuator {i}: gainprm={sim.model.actuator_gainprm[i]}, biasprm={sim.model.actuator_biasprm[i]}")
