import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, yaml, mujoco
from mujoco_interface import MuJoCoInterface

sim = MuJoCoInterface(soda_pos=[0.261, 0.203])
for _ in range(50):
    sim.step()
bid = sim.model.body('soda_can').id
gid = sim.model.body_geomadr[bid]
print(f"body xpos: {sim.data.xpos[bid]}")
print(f"geom xpos: {sim.data.geom_xpos[gid]}")
print(f"geom size: {sim.model.geom_size[gid]}")
print(f"geom type: {sim.model.geom_type[gid]}") # 7 is mesh?
# Let's check mesh data if it's mesh
dataid = sim.model.geom_dataid[gid]
vertadr = sim.model.mesh_vertadr[dataid]
vertnum = sim.model.mesh_vertnum[dataid]
verts = sim.model.mesh_vert[vertadr:vertadr+vertnum]
mat = sim.data.geom_xmat[gid].reshape(3, 3)
pos = sim.data.geom_xpos[gid]
world_verts = verts @ mat.T + pos
print(f"Min world z of soda: {np.min(world_verts[:, 2])}")
print(f"Max world z of soda: {np.max(world_verts[:, 2])}")
print(f"Center z: {0.5 * (np.min(world_verts[:, 2]) + np.max(world_verts[:, 2]))}")
print(f"Min/Max x: {np.min(world_verts[:, 0])}, {np.max(world_verts[:, 0])}")
print(f"Min/Max y: {np.min(world_verts[:, 1])}, {np.max(world_verts[:, 1])}")
