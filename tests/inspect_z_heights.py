import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, mujoco
from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

sim = MuJoCoInterface(soda_pos=[0.261, 0.203])
compat = RobotCompatibilityInterface(sim.model, sim.data)
for _ in range(50): sim.step()

soda_bid = sim.model.body("soda_can").id
soda_pos = sim.data.xpos[soda_bid].copy()

# Can height bounds
soda_gid = sim.model.body_geomadr[soda_bid]
dataid = sim.model.geom_dataid[soda_gid]
vertadr = sim.model.mesh_vertadr[dataid]
vertnum = sim.model.mesh_vertnum[dataid]
verts = sim.model.mesh_vert[vertadr:vertadr+vertnum]
mat = sim.data.geom_xmat[soda_gid].reshape(3, 3)
pos = sim.data.geom_xpos[soda_gid]
world_verts = verts @ mat.T + pos
soda_z_min = np.min(world_verts[:, 2])
soda_z_max = np.max(world_verts[:, 2])
print(f"Soda can bounds in Z: [{soda_z_min:.4f}, {soda_z_max:.4f}] (height = {soda_z_max - soda_z_min:.4f}m)")

fingers = ["rh_thdistal", "rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal"]
finger_bids = [sim.model.body(f).id for f in fingers]

# Let's test different target_z values for soda_can
for test_z in [0.08, 0.10, 0.12, 0.14, 0.16, 0.18]:
    q_grasp, hand_pre, hand_closed, q_bin, q_pre = compat.solve_franka_grasp_ik(soda_pos, "soda_can")
    
    # We want to test solve_franka_grasp_ik with goal_pos[2] = test_z
    az_ref = np.arctan2(0.0 - (-0.2), 0.3 - (-0.305))
    az_obj = np.arctan2(soda_pos[1] - (-0.2), soda_pos[0] - (-0.305))
    d_az = az_obj - az_ref
    q_seed = compat.FRANKA_REF_CENTER.copy()
    q_seed[0] = np.clip(q_seed[0] + d_az, compat.arm_lower[0], compat.arm_upper[0])
    ref_mat = compat._rot_z(d_az) @ compat._ref_palm_mats["center"]
    offset_xy = compat._rot_z(d_az) @ np.array([-0.0041, -0.0199, 0.0])
    goal_pos = np.array([soda_pos[0] + offset_xy[0], soda_pos[1] + offset_xy[1], test_z])

    d = mujoco.MjData(sim.model)
    d.qpos[:7] = q_seed.copy()
    jacp = np.zeros((3, sim.model.nv))
    jacr = np.zeros((3, sim.model.nv))
    for _ in range(200):
        mujoco.mj_forward(sim.model, d)
        err_p = goal_pos - d.site_xpos[compat.grasp_site_id]
        curr_mat = d.xmat[compat.palm_body_id].reshape(3, 3)
        err_r = 0.5 * (np.cross(curr_mat[:, 0], ref_mat[:, 0]) + np.cross(curr_mat[:, 1], ref_mat[:, 1]) + np.cross(curr_mat[:, 2], ref_mat[:, 2]))
        if np.linalg.norm(err_p) < 1e-3 and np.linalg.norm(err_r) < 1e-2:
            break
        mujoco.mj_jacSite(sim.model, d, jacp, jacr, compat.grasp_site_id)
        J = np.vstack([jacp[:, :7], 0.3 * jacr[:, :7]])
        err = np.concatenate([err_p, 0.3 * err_r])
        JJT = J @ J.T + 1e-2 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJT, err)
        d.qpos[:7] = np.clip(d.qpos[:7] + 0.5 * dq, compat.arm_lower, compat.arm_upper)

    # Set hand to pre-shape
    d.ctrl[sim.hand_actuator_ids] = hand_pre
    for _ in range(10):
        mujoco.mj_step(sim.model, d)

    palm_z = d.xpos[compat.palm_body_id][2]
    # Check lowest point on palm geoms
    palm_geom_start = sim.model.body_geomadr[compat.palm_body_id]
    palm_geom_num = sim.model.body_geomnum[compat.palm_body_id]
    palm_lowest_z = min(d.geom_xpos[gid][2] - sim.model.geom_size[gid][2] for gid in range(palm_geom_start, palm_geom_start + palm_geom_num))
    
    f_zs = [d.xpos[bid][2] for bid in finger_bids]
    print(f"\ntarget_z={test_z:.2f}m:")
    print(f"  grasp_site z={d.site_xpos[compat.grasp_site_id][2]:.4f}m")
    print(f"  palm body z={palm_z:.4f}m, palm lowest geom z={palm_lowest_z:.4f}m (Can Top = {soda_z_max:.4f}m)")
    print(f"  Fingertip Zs: thumb={f_zs[0]:.3f}, index={f_zs[1]:.3f}, mid={f_zs[2]:.3f}, ring={f_zs[3]:.3f}, little={f_zs[4]:.3f}")
    if palm_lowest_z < soda_z_max:
        overlap = (soda_z_max - palm_lowest_z) * 100
        print(f"  >>> WARNING: PALM COLLIDES WITH CAN TOP BY {overlap:.1f} cm! <<<")
    else:
        clearance = (palm_lowest_z - soda_z_max) * 100
        print(f"  >>> CLEARANCE: Palm is {clearance:.1f} cm above can top! <<<")
