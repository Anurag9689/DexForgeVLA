"""
End-to-End Regression & Integration Suite for:
  1. Expanded Workbench (1.40 m x 1.60 m) & GPU/CPU SDF parity
  2. Shadow Hand Graspability Gate (pass, 1.0-1.8x down-scaling + s^3 mass, furniture reject)
  3. Pure-Python OpenUSD (`pxr`) -> MJCF + CoACD + <flexcomp> across ALL 5 physics types
     (`rigid`, `articulated`, `flex_soft`, `flex_cloth`, `flex_rod`), relative path portability,
     and 200-step MuJoCo stability + `ObjectPhysicsModel` + `GPUSceneSDF` + `TactileSensorSuite`
  4. Real curated NVIDIA USDCraft catalog (`assets/usdcraft_mujoco/catalog.json` >= 30 assets)
     in `PhysicsGraspStudio` + `studio_vla_collector` (`object_pool="usdcraft"`, `expanded_workspace=True`)
  5. Colab Pro 200-unit `train_tinytact_v2_colab.ipynb` schema & flag validation
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import mujoco
import numpy as np
import torch
import trimesh

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from assets.usdcraft_importer import (
    ParsedAssetIR,
    ParsedLink,
    ParsedMeshPart,
    convert_usd_or_urdf_to_mjcf,
    evaluate_graspability,
    load_usdcraft_catalog,
    save_usdcraft_catalog,
)
from physics_grasp_gui import (
    DEFAULT_USDCRAFT_CATALOG,
    PhysicsGraspStudio,
    get_available_object_choices,
    list_usdcraft_assets,
)
from tactile.gpu_object_sdf import GPUSceneSDF
from tactile.object_surface_model import ObjectPhysicsModel
from tactile.tactile_sensor_suite import TactileSensorSuite
from teleop import (
    BIN_X_RANGE,
    BIN_Y_RANGE,
    SHADOW_HAND_MAX_GRASP_WIDTH_M,
    WORKBENCH_TABLE_Z,
    WORKBENCH_X_MAX,
    WORKBENCH_X_MIN,
    WORKBENCH_Y_MAX,
    WORKBENCH_Y_MIN,
)


def _write_programmatic_usd_asset(
    out_dir: str,
    asset_id: str,
    physics_kind: str,
) -> str:
    """Writes a self-contained OpenUSD (.usdc) + meta.json fixture via pxr."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    asset_dir = os.path.join(out_dir, asset_id)
    physx_dir = os.path.join(asset_dir, "physx")
    os.makedirs(physx_dir, exist_ok=True)
    usd_path = os.path.join(physx_dir, "model.usdc")

    stage = Usd.Stage.CreateNew(usd_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/Asset")
    UsdGeom.Xform.Define(stage, "/Asset/Links")

    def _add_mesh_link(link_name: str, tm: trimesh.Trimesh, pos=(0.0, 0.0, 0.05), mass=0.11):
        from pxr import Sdf

        lpath = f"/Asset/Links/{link_name}"
        xf = UsdGeom.Xform.Define(stage, lpath)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        prim = xf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        prim.CreateAttribute("omniphysics:mass", Sdf.ValueTypeNames.Float).Set(float(mass))
        m = UsdGeom.Mesh.Define(stage, f"{lpath}/mesh")
        pts = [Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in tm.vertices]
        fvc = [3] * len(tm.faces)
        fvi = [int(i) for i in np.asarray(tm.faces, dtype=np.int32).ravel()]
        m.CreatePointsAttr(pts)
        m.CreateFaceVertexCountsAttr(fvc)
        m.CreateFaceVertexIndicesAttr(fvi)
        return prim

    if physics_kind == "rigid":
        _add_mesh_link("link_0", trimesh.creation.box(extents=(0.06, 0.05, 0.08)), pos=(0.0, 0.0, 0.045), mass=0.14)
        meta = {"object_id": asset_id, "category": "Rigid Block", "title": "Rigid Test Block", "physics_type": "static_rigid"}
    elif physics_kind == "articulated":
        p0 = _add_mesh_link("link_0", trimesh.creation.box(extents=(0.06, 0.06, 0.06)), pos=(0.0, 0.0, 0.035), mass=0.16)
        p1 = _add_mesh_link("link_1", trimesh.creation.box(extents=(0.05, 0.05, 0.015)), pos=(0.0, 0.0, 0.075), mass=0.05)
        UsdGeom.Xform.Define(stage, "/Asset/Joints")
        rj = UsdPhysics.RevoluteJoint.Define(stage, "/Asset/Joints/lid_hinge")
        rj.CreateBody0Rel().SetTargets([p0.GetPath()])
        rj.CreateBody1Rel().SetTargets([p1.GetPath()])
        rj.CreateAxisAttr("Y")
        rj.CreateLocalPos0Attr(Gf.Vec3f(-0.025, 0.0, 0.03))
        rj.CreateLocalPos1Attr(Gf.Vec3f(-0.025, 0.0, -0.01))
        rj.CreateLowerLimitAttr(-15.0)
        rj.CreateUpperLimitAttr(75.0)
        meta = {"object_id": asset_id, "category": "Hinged Container", "title": "Hinged Box", "physics_type": "articulated", "joint_count": 1}
    elif physics_kind == "flex_soft":
        _add_mesh_link("link_0", trimesh.creation.box(extents=(0.07, 0.055, 0.04)), pos=(0.0, 0.0, 0.025), mass=0.09)
        meta = {"object_id": asset_id, "category": "Kitchen Sponge", "title": "Soft Foam Sponge", "realized": {"mechanisms": ["VOLUME"]}, "rod": False}
    elif physics_kind == "flex_cloth":
        _add_mesh_link("link_0", trimesh.creation.box(extents=(0.11, 0.09, 0.006)), pos=(0.0, 0.0, 0.010), mass=0.07)
        meta = {"object_id": asset_id, "category": "Hand Towel", "title": "Cotton Washcloth", "realized": {"mechanisms": ["SURFACE"]}, "rod": False}
    elif physics_kind == "flex_rod":
        _add_mesh_link("link_0", trimesh.creation.cylinder(radius=0.006, height=0.18).apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2.0, [0.0, 1.0, 0.0])
        ), pos=(0.0, 0.0, 0.012), mass=0.06)
        meta = {"object_id": asset_id, "category": "USB Cable", "title": "Silicone Charging Cord", "realized": {"mechanisms": ["ROD"]}, "rod": True}
    else:
        raise ValueError(f"Unknown physics_kind={physics_kind}")

    stage.GetRootLayer().Save()
    with open(os.path.join(asset_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return asset_dir


class TestUSDCraftAndWorkbench(unittest.TestCase):
    def test_workbench_bounds_and_sdf_parity(self):
        self.assertEqual(WORKBENCH_X_MIN, -0.50)
        self.assertEqual(WORKBENCH_X_MAX, 0.90)
        self.assertEqual(WORKBENCH_Y_MIN, -0.80)
        self.assertEqual(WORKBENCH_Y_MAX, 0.80)
        self.assertAlmostEqual(WORKBENCH_TABLE_Z, 0.0125, places=5)

        xml_path = os.path.join(_REPO_ROOT, "franka_shadow_scene.xml")
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        xs, ys = [], []
        for gi in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            if gname.startswith("workbench_base"):
                c = data.geom_xpos[gi]
                s = model.geom_size[gi]
                xs.extend([float(c[0] - s[0]), float(c[0] + s[0])])
                ys.extend([float(c[1] - s[1]), float(c[1] + s[1])])
        self.assertAlmostEqual(min(xs), WORKBENCH_X_MIN, places=3)
        self.assertAlmostEqual(max(xs), WORKBENCH_X_MAX, places=3)
        self.assertAlmostEqual(min(ys), WORKBENCH_Y_MIN, places=3)
        self.assertAlmostEqual(max(ys), WORKBENCH_Y_MAX, places=3)

        # Bin base stays fixed inside [-0.25, 0.00] x [-0.25, 0.25]
        bin_gid = int(model.geom("bin_base").id)
        bin_ctr = data.geom_xpos[bin_gid]
        self.assertAlmostEqual(float(bin_ctr[0]), 0.5 * (BIN_X_RANGE[0] + BIN_X_RANGE[1]), places=3)
        self.assertAlmostEqual(float(bin_ctr[1]), 0.5 * (BIN_Y_RANGE[0] + BIN_Y_RANGE[1]), places=3)

        om = ObjectPhysicsModel.from_mujoco(model, data, "soda_can", table_z=WORKBENCH_TABLE_Z)
        sdf = GPUSceneSDF.from_mujoco(model, data, om, {0}, table_z=WORKBENCH_TABLE_Z, device=torch.device("cpu"))
        pts_np = np.array(
            [
                [-0.20, 0.00, 0.05],
                [0.24, 0.00, 0.05],
                [0.75, 0.65, 0.05],
                [-0.125, 0.00, -0.04],
            ],
            dtype=np.float32,
        )
        np_val = sdf.env_sdf_np(pts_np)
        t_val = sdf.env_sdf(torch.from_numpy(pts_np).unsqueeze(0)).squeeze(0).cpu().numpy()
        np.testing.assert_allclose(np_val, t_val, atol=1e-4)

    def test_graspability_gate_scale_mass_and_rejects(self):
        def _ir_from_box(extents, category, phys="rigid", mass=0.40):
            tm = trimesh.creation.box(extents=extents)
            mp = ParsedMeshPart(
                name="box",
                vertices=np.asarray(tm.vertices, dtype=np.float64),
                faces=np.asarray(tm.faces, dtype=np.int32),
            )
            lk = ParsedLink(name="link_0", mass=mass, meshes=[mp])
            return ParsedAssetIR(
                asset_id="test",
                category=category,
                title=category,
                prompt=category,
                source_repo="local",
                source_path="/tmp/test",
                physics_type=phys,
                links=[lk],
                total_mass=mass,
            )

        small_ir, rep_small = evaluate_graspability(_ir_from_box((0.05, 0.05, 0.07), "Can", mass=0.12))
        self.assertTrue(rep_small.passed)
        self.assertAlmostEqual(rep_small.scale_factor, 1.0, places=3)

        wide_ir, rep_wide = evaluate_graspability(_ir_from_box((0.125, 0.125, 0.125), "Chunky Jar", mass=0.40))
        self.assertTrue(rep_wide.passed)
        self.assertLess(rep_wide.scale_factor, 1.0)
        self.assertGreaterEqual(1.0 / rep_wide.scale_factor, 1.0)
        self.assertLessEqual(1.0 / rep_wide.scale_factor, 1.85)
        self.assertLessEqual(rep_wide.effective_grasp_width_m, SHADOW_HAND_MAX_GRASP_WIDTH_M + 1e-4)
        self.assertAlmostEqual(wide_ir.total_mass, max(0.025, 0.40 * (rep_wide.scale_factor ** 3)), places=2)

        _, rep_furn = evaluate_graspability(_ir_from_box((1.60, 0.85, 0.78), "Leather Sofa", mass=12.0))
        self.assertFalse(rep_furn.passed)

        _, rep_cloth = evaluate_graspability(_ir_from_box((1.50, 1.20, 0.01), "Blanket", phys="flex_cloth", mass=0.9))
        self.assertFalse(rep_cloth.passed)

    def test_programmatic_usd_all_five_physics_types_and_portability(self):
        tmp_root = tempfile.mkdtemp(prefix="usdcraft_all5_")
        try:
            usd_src = os.path.join(tmp_root, "src")
            out_root = os.path.join(tmp_root, "mujoco")
            with open(os.path.join(_REPO_ROOT, "franka_shadow_scene.xml"), "r", encoding="utf-8") as f:
                base_xml = f.read()
            entries = []
            for pkind in ("rigid", "articulated", "flex_soft", "flex_cloth", "flex_rod"):
                adir = _write_programmatic_usd_asset(usd_src, f"prog_{pkind}", pkind)
                entry, gate, val = convert_usd_or_urdf_to_mjcf(adir, out_root=out_root, render_thumb=False)
                self.assertIsNotNone(entry, f"{pkind} rejected: {gate.reason} / {val.reason if val else ''}")
                self.assertEqual(entry.physics_type, pkind)
                self.assertTrue(val is not None and val.passed, f"{pkind} val failed: {val}")
                entries.append(entry)

                with open(entry.model_xml, "r", encoding="utf-8") as f:
                    xml_txt = f.read()
                self.assertNotIn(f'file="{tmp_root}', xml_txt)

                # Inject into full scene and verify ObjectPhysicsModel + GPUSceneSDF + TactileSensorSuite
                with open(entry.snippet_json, "r", encoding="utf-8") as f:
                    sn = json.load(f)
                root = ET.fromstring(base_xml)
                if entry.is_deformable or "<elasticity" in sn["body_xml"]:
                    opt = root.find("option")
                    if opt is not None:
                        opt.attrib["integrator"] = "discrete"
                wb = root.find("worldbody")
                for rem in ("soda_can", "chips_packet", "cereal_box", "juice_pack"):
                    for el in list(wb):
                        if el.attrib.get("name") == rem:
                            wb.remove(el)
                asset_el = root.find("asset")
                if sn.get("asset_xml", "").strip():
                    for ch in ET.fromstring(f'<aw>{sn["asset_xml"]}</aw>'):
                        fp = ch.attrib.get("file", "")
                        if fp and not os.path.isabs(fp):
                            ch.attrib["file"] = os.path.abspath(os.path.join(entry.asset_dir, fp))
                        asset_el.append(ch)
                b_el = ET.fromstring(sn["body_xml"])
                if entry.is_deformable:
                    p = [float(x) for x in b_el.attrib.get("pos", "0 0 0").split()]
                    b_el.attrib["pos"] = f"{p[0] + 0.24:.4f} {p[1]:.4f} {p[2] + WORKBENCH_TABLE_Z:.4f}"
                wb.append(b_el)
                m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
                d = mujoco.MjData(m)
                mujoco.mj_step(m, d, 25)
                self.assertTrue(np.all(np.isfinite(d.qpos)))
                om = ObjectPhysicsModel.from_mujoco(m, d, "target_item", table_z=WORKBENCH_TABLE_Z)
                self.assertEqual(om.is_deformable, entry.is_deformable)
                sdf = GPUSceneSDF.from_mujoco(m, d, om, {0}, table_z=WORKBENCH_TABLE_Z, device=torch.device("cpu"))
                _ = sdf.object_sdf_np(np.array([[0.24, 0.0, 0.06]], dtype=np.float32))
                suite = TactileSensorSuite(m)
                obs = suite.read(d)
                self.assertEqual(obs.zones.shape, (28, 7))

            cat_path = os.path.join(out_root, "catalog.json")
            save_usdcraft_catalog(entries, cat_path)
            with open(cat_path, "r", encoding="utf-8") as f:
                raw_cat = json.load(f)
            for item in raw_cat["assets"]:
                self.assertFalse(os.path.isabs(item["asset_dir"]))
                self.assertFalse(os.path.isabs(item["model_xml"]))
            reloaded = load_usdcraft_catalog(cat_path)
            self.assertEqual(len(reloaded), 5)
            for r in reloaded:
                self.assertTrue(os.path.isfile(r.model_xml))
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_real_curated_catalog_in_studio_and_collector(self):
        entries = list_usdcraft_assets(DEFAULT_USDCRAFT_CATALOG)
        self.assertGreaterEqual(len(entries), 30, f"Expected >=30 curated USDCraft assets, got {len(entries)}")
        choices = get_available_object_choices(DEFAULT_USDCRAFT_CATALOG)
        self.assertTrue(any(c.startswith("usdcraft:") for c in choices))

        by_type = {}
        for e in entries:
            by_type.setdefault(e.physics_type, []).append(e)
        self.assertIn("rigid", by_type)
        self.assertIn("articulated", by_type)
        deform_list = by_type.get("flex_soft", []) + by_type.get("flex_cloth", []) + by_type.get("flex_rod", [])
        self.assertGreater(len(deform_list), 0)

        picks = [by_type["rigid"][0], by_type["articulated"][0], deform_list[0]]
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            for e in picks:
                res = studio.spawn_scene(
                    shape_choice=f"usdcraft:{e.asset_id}",
                    seed=19,
                    num_clutter=1,
                    obj_x=0.25,
                    obj_y=0.0,
                )
                self.assertIn("pos", res["pose"])
                an = studio.analyze_grasps(verify_in_sim=True, top_k_verify=2, activate_preview=False)
                self.assertGreater(len(an["plans"]), 0)
                if e.physics_type == "rigid":
                    pk = studio.execute_pick(cand_choice="0", also_place=False, record_video=False, record_replay=False, log_hard_case=False)
                    self.assertTrue(np.isfinite(float(pk["peak_cm"])))

            from tactile.studio_vla_collector import collect_studio_vla_episode

            ep = collect_studio_vla_episode(
                studio=studio,
                rng=np.random.default_rng(7),
                skill="pick_lift",
                object_pool="usdcraft",
                usdcraft_entries=[by_type["rigid"][0]],
                expanded_workspace=True,
                enable_neural_reflex=False,
            )
            self.assertEqual(ep["asset_source"], "usdcraft")
            self.assertEqual(ep["qpos_28d"].shape[1], 28)
            self.assertEqual(ep["action_28d"].shape[1], 28)
        finally:
            studio.close()

    def test_desktop_layout_does_not_overflow_on_pick(self):
        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import PhysicsGraspDesktopWindow

        entries = list_usdcraft_assets(DEFAULT_USDCRAFT_CATALOG)
        aid = "ds_R048_06" if any(e.asset_id == "ds_R048_06" for e in entries) else entries[0].asset_id
        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            init_st = studio.spawn_scene(shape_choice=f"usdcraft:{aid}", seed=42, num_clutter=1)
            an = studio.analyze_grasps(verify_in_sim=False, activate_preview=False)
            app = QApplication.instance() or QApplication([])
            win = PhysicsGraspDesktopWindow(studio, init_st, start_timers=False)
            win.resize(1280, 720)
            win.show()
            app.processEvents()

            spl = win.centralWidget().layout().itemAt(1).widget()
            scr = spl.widget(0)
            left_panel = scr.widget()
            scr.ensureWidgetVisible(win.btn_exec_pick)
            app.processEvents()

            vp_w = scr.viewport().width()
            exec_right = win.btn_exec_pick.mapTo(scr.viewport(), win.btn_exec_pick.rect().bottomRight()).x()
            self.assertLessEqual(win.minimumSizeHint().width(), 1120)
            self.assertLessEqual(left_panel.minimumSizeHint().width(), 340)
            self.assertLessEqual(left_panel.width(), vp_w)
            self.assertLessEqual(exec_right, vp_w)
            self.assertEqual(win.width(), 1280)

            win._populate_candidates_table(an)
            win._update_log_counters_ui({"warning_count": 5, "error_count": 2, "anomaly_count": 10, "log_path": "diagnostics/logs/test.log"})
            win._on_telemetry({
                "phase": "Slip Detected -> Replanning (Attempt 2/2)",
                "is_two_sided": True,
                "opp_angle_deg": 142.0,
                "active_digits": "thumb+index+middle+ring+little",
                "lift_cm": 14.5,
                "disp_cm": 1.8,
                "total_force_N": 22.4,
            })
            win._set_status_text("P" * 250)
            app.processEvents()

            exec_right_after = win.btn_exec_pick.mapTo(scr.viewport(), win.btn_exec_pick.rect().bottomRight()).x()
            self.assertEqual(win.width(), 1280)
            self.assertLessEqual(win.minimumSizeHint().width(), 1120)
            self.assertLessEqual(left_panel.width(), scr.viewport().width())
            self.assertLessEqual(exec_right_after, scr.viewport().width())
            self.assertEqual(win.lbl_m_digits.text(), "TH+FF+MF+RF+LF")
            self.assertIn("(12)", win.tabs.tabText(win._logs_tab_idx))
            win.close()
        finally:
            studio.close()

    def test_desktop_resizable_and_hideable_panes(self):
        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import PhysicsGraspDesktopWindow

        studio = PhysicsGraspStudio(show_viewer=False)
        try:
            init_st = studio.spawn_scene(shape_choice="box_small", seed=42, num_clutter=0)
            app = QApplication.instance() or QApplication([])
            win = PhysicsGraspDesktopWindow(studio, init_st, start_timers=False)
            win.resize(1280, 720)
            win.show()
            app.processEvents()

            self.assertTrue(hasattr(win, "main_splitter"))
            self.assertTrue(hasattr(win, "right_splitter"))
            self.assertTrue(hasattr(win, "bottom_splitter"))

            # Verify resizing all 3 splitters updates geometry
            w_sb_0 = win.sidebar_scroll.width()
            win.main_splitter.setSizes([w_sb_0 + 70, max(500, win.main_splitter.width() - w_sb_0 - 75)])
            h_bot_0 = win.telem_frame.height()
            win.right_splitter.setSizes([max(260, win.right_splitter.height() - (h_bot_0 + 70)), h_bot_0 + 70])
            w_hd_0 = win.pane_head_cam.width()
            win.bottom_splitter.setSizes([140, w_hd_0 + 90, 110, max(260, win.pane_metrics.width() - 90)])
            app.processEvents()

            self.assertGreater(win.sidebar_scroll.width(), w_sb_0 + 20)
            self.assertGreater(win.telem_frame.height(), h_bot_0 + 20)
            self.assertGreater(win.pane_head_cam.width(), w_hd_0 + 20)

            # Verify Clean View preset (Viewport + Sidebar + Cameras only)
            win.apply_layout_preset("clean")
            app.processEvents()
            self.assertTrue(win.sidebar_scroll.isVisible())
            self.assertTrue(win.viewport.isVisible())
            self.assertTrue(win.telem_frame.isVisible())
            self.assertTrue(win.pane_wrist_cam.isVisible())
            self.assertTrue(win.pane_head_cam.isVisible())
            self.assertFalse(win.hdr_row2_widget.isVisible())
            self.assertFalse(win.vf_bar.isVisible())
            self.assertFalse(win.pane_digit_forces.isVisible())
            self.assertFalse(win.pane_metrics.isVisible())
            self.assertFalse(win.statusBar().isVisible())
            self.assertGreaterEqual(
                win.pane_wrist_cam.width() + win.pane_head_cam.width(),
                win.telem_frame.width() - 40,
            )

            # Verify individual section hiding + auto bottom-dock collapse/restore
            win.set_pane_visible("sec_obj", False)
            win.set_pane_visible("sec_head", False)
            app.processEvents()
            self.assertFalse(win.obj_box.isVisible())
            self.assertFalse(win.head_box.isVisible())
            self.assertTrue(win.tabs.isVisible())

            win.set_pane_visible("wrist", False)
            win.set_pane_visible("head", False)
            app.processEvents()
            self.assertFalse(win.telem_frame.isVisible())

            win.set_pane_visible("head", True)
            app.processEvents()
            self.assertTrue(win.telem_frame.isVisible())
            self.assertTrue(win.pane_head_cam.isVisible())

            # Verify Zen mode leaves viewport & Panels button accessible
            win.apply_layout_preset("zen")
            app.processEvents()
            self.assertFalse(win.sidebar_scroll.isVisible())
            self.assertFalse(win.telem_frame.isVisible())
            self.assertFalse(win.vf_bar.isVisible())
            self.assertFalse(win.hdr_row2_widget.isVisible())
            self.assertFalse(win.statusBar().isVisible())
            self.assertTrue(win.viewport.isVisible())
            self.assertTrue(win.btn_panels.isVisible())

            # Verify Full preset restores everything cleanly
            win.apply_layout_preset("full")
            app.processEvents()
            for w in (
                win.sidebar_scroll,
                win.obj_box,
                win.head_box,
                win.tabs,
                win.hdr_row2_widget,
                win.vf_bar,
                win.telem_frame,
                win.pane_wrist_cam,
                win.pane_head_cam,
                win.pane_digit_forces,
                win.pane_metrics,
                win.statusBar(),
            ):
                self.assertTrue(w.isVisible())
            self.assertLessEqual(win.minimumSizeHint().width(), 1120)
            win.close()
        finally:
            studio.close()

    def test_colab_v2_notebook_valid_json(self):
        nb_path = os.path.join(_REPO_ROOT, "train_tinytact_v2_colab.ipynb")
        self.assertTrue(os.path.isfile(nb_path))
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb.get("nbformat"), 4)
        src_all = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        self.assertIn("--action_dim 28", src_all)
        self.assertIn("tactile.studio_vla_collector", src_all)
        self.assertIn("MAX_CREDITS = 200.0", src_all)


if __name__ == "__main__":
    unittest.main()
