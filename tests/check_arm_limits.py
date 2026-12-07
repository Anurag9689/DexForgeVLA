import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, yaml, mujoco
from mujoco_interface import MuJoCoInterface

sim = MuJoCoInterface()
print("Arm joint limits:")
for i in range(7):
    jname = sim.model.joint(i).name
    jrange = sim.model.jnt_range[i]
    print(f"Joint {i} ({jname}): range={jrange}")

print("\nActuator ctrl ranges:")
for i in range(7):
    aname = sim.model.actuator(i).name
    crange = sim.model.actuator_ctrlrange[i]
    print(f"Actuator {i} ({aname}): ctrlrange={crange}")
