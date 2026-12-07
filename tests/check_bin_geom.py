import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import mujoco
from mujoco_interface import MuJoCoInterface

sim = MuJoCoInterface()
for i in range(sim.model.ngeom):
    name = sim.model.geom(i).name
    if "bin" in name.lower() or "box" in name.lower():
        print(f"Geom {i}: {name} | pos={sim.data.geom_xpos[i]} | size={sim.model.geom_size[i]}")
