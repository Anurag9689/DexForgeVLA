import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

sim = MuJoCoInterface()
compat = RobotCompatibilityInterface(sim.model, sim.data)

d = mujoco.MjData(sim.model)
d.qpos[:7] = compat.FRANKA_BIN_CENTER.copy()
target_bin = np.array([-0.125, 0.0, 0.20])
jacp = np.zeros((3, sim.model.nv))

for _ in range(200):
    mujoco.mj_forward(sim.model, d)
    err = target_bin - d.site_xpos[compat.grasp_site_id]
    if np.linalg.norm(err) < 1e-4:
        break
    mujoco.mj_jacSite(sim.model, d, jacp, None, compat.grasp_site_id)
    J = jacp[:, :7]
    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err)
    d.qpos[:7] = np.clip(d.qpos[:7] + 0.3 * dq, compat.arm_lower, compat.arm_upper)

q_bin_20 = d.qpos[:7].copy()
mujoco.mj_forward(sim.model, d)
print("q_bin for z=0.20:", np.round(q_bin_20, 4))
print("grasp_site:", np.round(d.site_xpos[compat.grasp_site_id], 4))
