import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import yaml
import mujoco

from mujoco_interface import MuJoCoInterface
from inference_utils.compatibility import RobotCompatibilityInterface

def create_mask_for_body(sim, body_name, H=480, W=640):
    """Generates ground-truth 2D mask by projecting 3D mesh vertices into head_camera."""
    cam_id = sim.model.camera("head_camera").id
    cam_pos = sim.data.cam_xpos[cam_id]
    cam_mat = sim.data.cam_xmat[cam_id].reshape(3, 3)
    fovy_rad = np.radians(sim.model.cam_fovy[cam_id])
    fy = (H / 2.0) / np.tan(fovy_rad / 2.0)
    fx = fy
    cx, cy = W / 2.0, H / 2.0

    bid = sim.model.body(body_name).id
    gid = sim.model.body_geomadr[bid]
    g_pos = sim.data.geom_xpos[gid]
    g_mat = sim.data.geom_xmat[gid].reshape(3, 3)
    dataid = sim.model.geom_dataid[gid]
    vertadr = sim.model.mesh_vertadr[dataid]
    vertnum = sim.model.mesh_vertnum[dataid]
    verts = sim.model.mesh_vert[vertadr:vertadr+vertnum]
    world_verts = verts @ g_mat.T + g_pos

    # Project to camera
    cam_verts = (world_verts - cam_pos) @ cam_mat
    xs = (cam_verts[:, 0] / (-cam_verts[:, 2])) * fx + cx
    ys = (-cam_verts[:, 1] / (-cam_verts[:, 2])) * fy + cy

    mask = np.zeros((H, W), dtype=bool)
    valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H) & (-cam_verts[:, 2] > 0)
    for u, v in zip(xs[valid].astype(int), ys[valid].astype(int)):
        mask[max(0, v-2):min(H, v+3), max(0, u-2):min(W, u+3)] = True
    return mask

def test_full_grasp_reliability():
    print("=== Testing End-to-End Grasp Reliability Across Workspace ===")
    config_path = os.path.join(os.path.dirname(__file__), '..', 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    test_suite = [
        # 1. User's exact failure video case
        ("soda_can", [0.261, 0.203], [0.191, 0.059]),
        # 2. Right workspace soda
        ("soda_can", [0.180, -0.180], [0.250, 0.050]),
        # 3. Center workspace soda
        ("soda_can", [0.250, 0.000], [0.200, -0.150]),
        # 4. Far left workspace soda
        ("soda_can", [0.200, 0.250], [0.250, -0.100]),
        # 5. Center-right soda
        ("soda_can", [0.220, 0.120], [0.280, -0.120]),
        # 6. Chips packet center
        ("chips_packet", [0.200, 0.200], [0.300, 0.000]),
        # 7. Chips packet left
        ("chips_packet", [0.200, -0.150], [0.220, 0.150]),
        # 8. Chips packet right
        ("chips_packet", [0.260, 0.200], [0.190, -0.100]),
    ]

    all_passed = True
    for idx, (target_obj, soda_p, chips_p) in enumerate(test_suite, 1):
        sim = MuJoCoInterface(soda_pos=soda_p, chips_pos=chips_p)
        compat = RobotCompatibilityInterface(sim.model, sim.data, config)
        
        # Settle
        for _ in range(50):
            sim.step()

        target_bid = sim.model.body(target_obj).id
        init_pos = sim.data.xpos[target_bid].copy()

        # Generate accurate mask for the target object
        mask = create_mask_for_body(sim, target_obj)
        compat.on_episode_start(mask)
        assert compat.target_body_name == target_obj, f"Expected {target_obj}, got {compat.target_body_name}"

        # Build trajectory
        dummy_action = np.zeros((64, 13), dtype=np.float32)
        traj = compat.build_execution_trajectory(dummy_action, traj_dt=1.0/60.0)

        # Step at 60 FPS
        sim_substeps = max(1, int(round((1.0/60.0) / sim.model.opt.timestep)))
        for pt in traj:
            sim.apply_action(pt[:7], pt[7:], infer_enabled=True)
            for _ in range(sim_substeps):
                sim.step()

        # Settle in bin
        for _ in range(100):
            sim.step()

        final_pos = sim.data.xpos[target_bid].copy()
        # Bin bounds: X in [-0.25, 0.0], Y in [-0.25, 0.25], touching bin base or Z < 0.02
        touching_bin = False
        for i in range(sim.data.ncon):
            con = sim.data.contact[i]
            b1 = sim.model.geom_bodyid[con.geom1]
            b2 = sim.model.geom_bodyid[con.geom2]
            if b1 == target_bid or b2 == target_bid:
                g1_name = sim.model.geom(con.geom1).name
                g2_name = sim.model.geom(con.geom2).name
                if "bin" in g1_name or "bin" in g2_name:
                    touching_bin = True
                    break

        in_bin = (-0.25 <= final_pos[0] <= 0.0) and (-0.25 <= final_pos[1] <= 0.25) and (touching_bin or final_pos[2] < 0.02)
        print(f"Test {idx}/8: {target_obj:12s} init={np.round(init_pos[:2], 3)} -> final={np.round(final_pos, 3)} | In Bin: {in_bin} (touching_bin={touching_bin})")
        
        sim.close()
        if not in_bin:
            all_passed = False

    print("\n" + "="*50)
    if all_passed:
        print(">>> 100% SUCCESS: ALL 8 TEST CASES PASSED PERFECTLY! <<<")
    else:
        print(">>> FAILED: SOME TEST CASES DID NOT LAND IN BIN <<<")
    print("="*50)
    assert all_passed, "Grasp reliability test failed!"

if __name__ == "__main__":
    test_full_grasp_reliability()
