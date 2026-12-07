import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from sim_grasp import PRESET_1

sim = MuJoCoInterface(soda_pos=[0.2, 0.25])
soda_bid = sim.model.body('soda_can').id

def pad(v):
    out = np.zeros(25)
    out[:len(v)] = v
    return out

k1 = pad(PRESET_1['K1'])
k2 = pad(PRESET_1['K2'])
k3 = pad(PRESET_1['K3'])
k4 = pad(PRESET_1['K4'])
k5 = pad(PRESET_1['K5'])

print("Testing PRESET_1 on soda @ [0.2, 0.25]:")
for a in np.linspace(0, 1, 500):
    sim.data.ctrl[:] = (1-a)*k1 + a*k2
    sim.step()
print("After K2:", sim.data.xpos[soda_bid])

for a in np.linspace(0, 1, 500):
    sim.data.ctrl[:] = (1-a)*k2 + a*k3
    sim.step()
print("After K3 (Grasp):", sim.data.xpos[soda_bid])

for a in np.linspace(0, 1, 500):
    sim.data.ctrl[:] = (1-a)*k3 + a*k4
    sim.step()
print("After K4 (Lift/Move):", sim.data.xpos[soda_bid])

for a in np.linspace(0, 1, 500):
    sim.data.ctrl[:] = (1-a)*k4 + a*k5
    sim.step()
print("After K5 (Release):", sim.data.xpos[soda_bid])

for _ in range(500):
    sim.step()
final_soda = sim.data.xpos[soda_bid]
in_bin = final_soda[2] < 0.0 and -0.25 <= final_soda[0] <= 0.0 and -0.25 <= final_soda[1] <= 0.25
print(f"Final soda pos: {np.round(final_soda, 4)} | In bin: {in_bin}")
