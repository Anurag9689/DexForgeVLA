import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface

sim = MuJoCoInterface()
palm_id = sim.model.body("rh_palm").id
site_id = sim.model.site("grasp_site").id

print("Site 'grasp_site' relative to rh_palm body:")
print("site pos in body:", sim.model.site_pos[site_id])
print("site quat in body:", sim.model.site_quat[site_id])

# Also let's inspect all geoms attached to rh_palm body
palm_geom_start = sim.model.body_geomadr[palm_id]
palm_geom_num = sim.model.body_geomnum[palm_id]
print(f"\nrh_palm has {palm_geom_num} geoms:")
for gid in range(palm_geom_start, palm_geom_start + palm_geom_num):
    gname = sim.model.geom(gid).name
    gpos = sim.model.geom_pos[gid]
    gsize = sim.model.geom_size[gid]
    gtype = sim.model.geom_type[gid]
    print(f"  Geom {gid}: name='{gname}', type={gtype}, pos={gpos}, size={gsize}")
