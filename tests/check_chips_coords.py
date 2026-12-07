import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface

sim = MuJoCoInterface(chips_pos=[-0.125, 0.0])
for _ in range(50): sim.step()

bid = sim.model.body("chips_packet").id
gid = sim.model.body_geomadr[bid]
g_pos = sim.data.geom_xpos[gid]
g_mat = sim.data.geom_xmat[gid].reshape(3, 3)
dataid = sim.model.geom_dataid[gid]
vertadr = sim.model.mesh_vertadr[dataid]
vertnum = sim.model.mesh_vertnum[dataid]
verts = sim.model.mesh_vert[vertadr:vertadr+vertnum]
world_verts = verts @ g_mat.T + g_pos

print(f"body xpos: {sim.data.xpos[bid]}")
print(f"geom xpos: {g_pos}")
print(f"min vert z: {np.min(world_verts[:, 2])}")
print(f"max vert z: {np.max(world_verts[:, 2])}")
print(f"min vert x/max vert x: {np.min(world_verts[:, 0])}, {np.max(world_verts[:, 0])}")
print(f"min vert y/max vert y: {np.min(world_verts[:, 1])}, {np.max(world_verts[:, 1])}")
