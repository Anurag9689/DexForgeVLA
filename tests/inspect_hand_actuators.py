import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import mujoco
from mujoco_interface import MuJoCoInterface

sim = MuJoCoInterface()
for i in sim.hand_actuator_ids:
    name = sim.model.actuator(i).name
    ctrlrange = sim.model.actuator_ctrlrange[i]
    forcerange = sim.model.actuator_forcerange[i]
    print(f"Actuator {i}: {name} | ctrlrange={ctrlrange} | forcerange={forcerange}")
