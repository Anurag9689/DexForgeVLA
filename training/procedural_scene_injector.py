"""
Procedural Scene Injector for DexGraspVLA & MuJoCo.

Dynamically synthesizes MuJoCo XML simulation scenes with procedurally generated
geometric primitives and composite objects without modifying source XML files on disk.
"""

import os
import random
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from mujoco_interface import MuJoCoInterface
from teleop import FRANKA_REACH_SPAWN_X, FRANKA_REACH_SPAWN_Y, WORKBENCH_TABLE_Z
from training.procedural_objects import ProceduralObjectGenerator, GeneratedObject


class ProceduralSceneInjector:
    """
    Dynamically injects procedural objects into the Franka+Shadow MuJoCo scene
    and instantiates a live simulation interface.
    """

    def __init__(self,
                 base_xml_path: str = "franka_shadow_scene.xml",
                 obj_gen: Optional[ProceduralObjectGenerator] = None,
                 rng_seed: Optional[int] = None):
        self.base_xml_path = base_xml_path
        if not os.path.exists(self.base_xml_path):
            raise FileNotFoundError(f"Base scene XML '{self.base_xml_path}' not found.")

        self.obj_gen = obj_gen or ProceduralObjectGenerator(rng_seed=rng_seed)
        if rng_seed is not None:
            random.seed(rng_seed)
            np.random.seed(rng_seed)

        # Cache base XML string
        with open(self.base_xml_path, "r") as f:
            self._base_xml_content = f.read()

    def build_scene(self,
                    target_object: Optional[GeneratedObject] = None,
                    num_clutter: int = 1,
                    keep_default_objects: bool = False,
                    workspace_x: Tuple[float, float] = (0.19, 0.28),
                    workspace_y: Tuple[float, float] = (-0.18, 0.18),
                    min_separation: float = 0.10,
                    randomize_3d_pose: bool = False,
                    distinct_clutter: bool = False,
                    expanded_workspace: bool = False) -> Tuple[str, GeneratedObject, List[GeneratedObject], Dict[str, np.ndarray]]:
        """
        Dynamically generates XML scene string containing the Franka arm, Shadow hand,
        and dynamically placed procedural objects.

        Returns:
            compiled_xml_str: Valid MuJoCo XML string ready for mj_loadXML.
            target_obj: Metadata for the target procedural object.
            clutter_objs: List of metadata for clutter objects.
            object_positions: Initial 3D spawn coordinates {name: np.array([x, y, z])}.
        """
        root = ET.fromstring(self._base_xml_content)
        worldbody = root.find("worldbody")
        if worldbody is None:
            raise ValueError("Malformed XML: '<worldbody>' not found in base scene.")

        # Optionally remove default benchmark bodies (and their unused 3d_models assets)
        if not keep_default_objects:
            bodies_to_remove = []
            for body in worldbody.findall("body"):
                bname = body.get("name", "")
                if bname in ["soda_can", "chips_packet", "cereal_box", "juice_pack"]:
                    bodies_to_remove.append(body)
            for b in bodies_to_remove:
                worldbody.remove(b)

            asset_el = root.find("asset")
            if asset_el is not None:
                default_asset_names = {
                    "tex_chips", "mat_chips", "mesh_chips",
                    "tex_soda", "mat_soda", "mesh_soda",
                    "tex_cereal", "mat_cereal", "mesh_cereal",
                    "tex_juice", "mat_juice", "mesh_juice",
                }
                for child in list(asset_el):
                    cname = child.get("name", "")
                    cfile = child.get("file", "")
                    if cname in default_asset_names or cfile.startswith("3d_models/"):
                        asset_el.remove(child)

        # Prepare target object
        if target_object is None:
            target_object = self.obj_gen.sample_random_object("target_item")

        # Prepare clutter objects
        clutter_objs = []
        for i in range(num_clutter):
            clutter_name = f"clutter_item_{i + 1}"
            c_obj = self.obj_gen.sample_random_object(clutter_name)
            if distinct_clutter:
                for _ in range(10):
                    if not (c_obj.color_name == target_object.color_name and c_obj.shape_type == target_object.shape_type):
                        break
                    c_obj = self.obj_gen.sample_random_object(clutter_name)
            clutter_objs.append(c_obj)

        all_objects = [target_object] + clutter_objs
        spawned_positions = {}
        placed_xy: List[np.ndarray] = []

        wx = FRANKA_REACH_SPAWN_X if (expanded_workspace and tuple(workspace_x) == (0.19, 0.28)) else workspace_x
        wy = FRANKA_REACH_SPAWN_Y if (expanded_workspace and tuple(workspace_y) == (-0.18, 0.18)) else workspace_y
        table_top_z = float(WORKBENCH_TABLE_Z)  # Workbench top height in franka_shadow_scene.xml

        for obj in all_objects:
            # Rejection sampling for non-overlapping placement
            max_attempts = 150
            chosen_xy = None
            obj_radius = max(obj.bounding_box[0], obj.bounding_box[1])

            for _ in range(max_attempts):
                x = round(random.uniform(wx[0], wx[1]), 4)
                y = round(random.uniform(wy[0], wy[1]), 4)
                candidate_xy = np.array([x, y], dtype=np.float64)

                overlap = False
                for p, prev_r in placed_xy:
                    req_dist = max(min_separation, obj_radius + prev_r + 0.04)
                    if np.linalg.norm(candidate_xy - p) < req_dist:
                        overlap = True
                        break
                if not overlap:
                    chosen_xy = candidate_xy
                    placed_xy.append((chosen_xy, obj_radius))
                    break

            if chosen_xy is None:
                # Fallback spacing along workspace boundary
                offset_idx = len(placed_xy)
                chosen_xy = np.array([0.22, -0.15 + offset_idx * 0.12], dtype=np.float64)
                placed_xy.append((chosen_xy, obj_radius))

            # Randomize full 3D orientation when enabled, otherwise yaw around Z
            yaw_deg = random.uniform(-180.0, 180.0)
            roll_deg = 0.0
            pitch_deg = 0.0
            if randomize_3d_pose:
                pose_mode = random.random()
                if "sphere" not in obj.shape_type and pose_mode < 0.50:
                    if random.random() < 0.5:
                        roll_deg = random.choice([-90.0, 90.0])
                    else:
                        pitch_deg = random.choice([-90.0, 90.0])
                elif pose_mode < 0.65 and "dumbbell" in obj.shape_type:
                    roll_deg = random.uniform(-35.0, 35.0)
            rot_mat = Rotation.from_euler("xyz", [roll_deg, pitch_deg, yaw_deg], degrees=True).as_matrix()
            hx, hy, hz = obj.bounding_box
            rot_half_z = abs(rot_mat[2, 0]) * hx + abs(rot_mat[2, 1]) * hy + abs(rot_mat[2, 2]) * hz
            z_spawn = table_top_z + rot_half_z + 0.006
            spawn_pos = np.array([chosen_xy[0], chosen_xy[1], z_spawn], dtype=np.float64)
            spawned_positions[obj.name] = spawn_pos

            # Parse object XML snippet and inject into worldbody
            obj_root = ET.fromstring(obj.xml_string.strip())
            obj_root.set("pos", f"{spawn_pos[0]:.4f} {spawn_pos[1]:.4f} {spawn_pos[2]:.4f}")
            q_xyzw = Rotation.from_matrix(rot_mat).as_quat()
            obj_root.set("quat", f"{q_xyzw[3]:.5f} {q_xyzw[0]:.5f} {q_xyzw[1]:.5f} {q_xyzw[2]:.5f}")
            if "euler" in obj_root.attrib:
                del obj_root.attrib["euler"]

            worldbody.append(obj_root)

        compiled_xml_str = ET.tostring(root, encoding="unicode")
        return compiled_xml_str, target_object, clutter_objs, spawned_positions

    def create_sim_interface(self,
                             target_object: Optional[GeneratedObject] = None,
                             num_clutter: int = 1,
                             keep_default_objects: bool = False,
                             settle_steps: int = 60,
                             randomize_3d_pose: bool = False,
                             distinct_clutter: bool = False) -> Tuple[MuJoCoInterface, GeneratedObject, List[GeneratedObject], Dict[str, np.ndarray]]:
        """
        Builds the dynamic scene, initializes MuJoCoInterface in-memory,
        and steps physics to settle objects under gravity.
        """
        xml_str, target_obj, clutter_objs, positions = self.build_scene(
            target_object=target_object,
            num_clutter=num_clutter,
            keep_default_objects=keep_default_objects,
            randomize_3d_pose=randomize_3d_pose,
            distinct_clutter=distinct_clutter,
        )

        sim = MuJoCoInterface(xml_string=xml_str)

        # Apply high-friction tactile rubber pads on distal fingertips (friction=2.2)
        for f in ['th', 'ff', 'mf', 'rf', 'lf']:
            try:
                bid = sim.model.body(f'rh_{f}distal').id
                for gid in range(sim.model.ngeom):
                    if sim.model.geom_bodyid[gid] == bid:
                        sim.model.geom_friction[gid] = [2.2, 0.05, 0.001]
            except Exception:
                pass

        # Allow gravity to settle dynamic objects onto the tabletop until kinetic rest
        free_type = int(mujoco.mjtJoint.mjJNT_FREE)
        free_dofs = [
            int(sim.model.jnt_dofadr[int(sim.model.body_jntadr[b])])
            for b in range(1, sim.model.nbody)
            if int(sim.model.body_jntadr[b]) >= 0 and int(sim.model.jnt_type[int(sim.model.body_jntadr[b])]) == free_type
        ]
        with sim.data_lock:
            for _ in range(settle_steps):
                mujoco.mj_step(sim.model, sim.data)
            max_total_steps = max(int(settle_steps), 350)
            ran_steps = int(settle_steps)
            while ran_steps < max_total_steps and free_dofs:
                settled = True
                for dadr in free_dofs:
                    if float(np.linalg.norm(sim.data.qvel[dadr : dadr + 3])) > 0.010 or float(
                        np.linalg.norm(sim.data.qvel[dadr + 3 : dadr + 6])
                    ) > 0.08:
                        settled = False
                        break
                if settled:
                    break
                block = min(15, max_total_steps - ran_steps)
                for _ in range(block):
                    mujoco.mj_step(sim.model, sim.data)
                ran_steps += block
            for dadr in free_dofs:
                if float(np.linalg.norm(sim.data.qvel[dadr : dadr + 3])) <= 0.025:
                    sim.data.qvel[dadr : dadr + 6] = 0.0
            mujoco.mj_forward(sim.model, sim.data)

        # Update settled positions from physics engine
        settled_positions = {}
        for obj in [target_obj] + clutter_objs:
            settled_positions[obj.name] = sim.get_body_pos(obj.name)

        return sim, target_obj, clutter_objs, settled_positions
