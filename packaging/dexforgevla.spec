# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller Cross-Platform Spec for DexForgeVLA Desktop Studio.
Produces:
  - Windows : dist/DexForgeVLA/DexForgeVLA.exe
  - Linux   : dist/DexForgeVLA/DexForgeVLA
  - macOS   : dist/DexForgeVLA.app (and dist/DexForgeVLA/DexForgeVLA)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

REPO_ROOT = Path(SPECPATH).resolve().parent
IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"


def _add_dir_if_exists(rel_src: str, rel_dst: str | None = None):
    src = REPO_ROOT / rel_src
    if src.exists():
        return [(str(src), rel_dst or rel_src)]
    return []


def _add_file_if_exists(rel_src: str, rel_dst_dir: str = "."):
    src = REPO_ROOT / rel_src
    if src.is_file():
        return [(str(src), rel_dst_dir)]
    return []


datas = []
binaries = []

# --- Core Scene, Robot Meshes, USDCraft Catalog & Production EGGROLL Reflex ---
datas += _add_file_if_exists("franka_shadow_scene.xml", ".")
datas += _add_file_if_exists("checkpoints/eggroll_tactile_engine.pt", "checkpoints")
datas += _add_file_if_exists("checkpoints/eggroll_tactile_metrics.json", "checkpoints")
datas += _add_dir_if_exists("assets/usdcraft_mujoco", "assets/usdcraft_mujoco")
datas += _add_dir_if_exists("assets/human_grasp_snapshots", "assets/human_grasp_snapshots")
datas += _add_dir_if_exists("config", "config")
datas += _add_dir_if_exists("mujoco_menagerie/franka_emika_panda", "mujoco_menagerie/franka_emika_panda")
datas += _add_dir_if_exists("mujoco_menagerie/shadow_hand", "mujoco_menagerie/shadow_hand")
datas += _add_dir_if_exists("mujoco_menagerie/realsense_d435i", "mujoco_menagerie/realsense_d435i")
datas += _add_file_if_exists("models/hand_landmarker.task", "models")

# --- Native Libraries & Package Data ---
for pkg in ("mujoco", "glfw", "cv2", "imageio", "imageio_ffmpeg"):
    try:
        binaries += collect_dynamic_libs(pkg)
        pkg_datas = collect_data_files(pkg)
        if pkg == "mujoco":
            # Exclude macOS mjpython nested .app symlinks that break ad-hoc codesign
            pkg_datas = [d for d in pkg_datas if "mjpython" not in str(d[0]).lower()]
        datas += pkg_datas
    except Exception:
        pass

for pkg in ("scipy", "torch", "trimesh"):
    try:
        datas += collect_data_files(pkg, include_py_files=False)
    except Exception:
        pass

# --- Hidden Imports ---
hiddenimports = [
    "physics_grasp_desktop",
    "physics_grasp_gui",
    "mujoco_interface",
    "sim_grasp",
    "scipy.optimize._highs",
    "scipy.optimize._highs._highs_wrapper",
    "scipy.optimize._highs._highs_constants",
    "scipy.spatial.transform._rotation",
    "scipy.ndimage",
    "h5py.defs",
    "h5py.utils",
    "h5py.h5ac",
    "h5py._proxy",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFont",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtSvg",
    "OpenGL",
    "OpenGL.GL",
    "OpenGL.platform",
    "OpenGL.platform.osmesa",
    "OpenGL.platform.egl",
    "OpenGL.platform.glx",
    "OpenGL.platform.win32",
    "OpenGL.platform.darwin",
    "OpenGL.arrays",
    "OpenGL.arrays.numpymodule",
    "OpenGL.arrays.ctypesarrays",
    "OpenGL.arrays.ctypesparameters",
    "OpenGL.arrays.ctypespointers",
    "OpenGL.arrays.lists",
    "OpenGL.arrays.nones",
    "OpenGL.arrays.numbers",
    "OpenGL.arrays.strings",
    "OpenGL.arrays.vbo",
]

for dyn_pkg in ("mujoco", "OpenGL.platform", "OpenGL.arrays"):
    try:
        hiddenimports += collect_submodules(dyn_pkg)
    except Exception:
        pass

for local_pkg in (
    "tactile",
    "grabability",
    "evolution",
    "tinytact_vla",
    "teleop",
    "diagnostics",
    "vla_api",
    "training",
    "assets.usdcraft_importer",
):
    try:
        hiddenimports += collect_submodules(local_pkg)
    except Exception:
        pass

# Exclude heavy training/notebook/web-only packages and unused Qt modules to keep bundle lean
excludes = [
    "gradio",
    "gradio_client",
    "open3d",
    "diffusers",
    "wandb",
    "IPython",
    "jupyter",
    "notebook",
    "ipykernel",
    "pytest",
    "tkinter",
    "_tkinter",
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtCharts",
    "PySide6.QtPdf",
    "PySide6.QtSql",
    "PySide6.QtNetworkAuth",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtTextToSpeech",
    "PySide6.QtVirtualKeyboard",
]

a = Analysis(
    [str(REPO_ROOT / "desktop_launcher.py")],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DexForgeVLA",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False if (IS_WIN or IS_MAC) else True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DexForgeVLA",
)

if IS_MAC:
    app = BUNDLE(
        coll,
        name="DexForgeVLA.app",
        icon=None,
        bundle_identifier="io.github.anurag9689.dexforgevla",
        info_plist={
            "CFBundleDisplayName": "DexForgeVLA Studio",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
            "NSCameraUsageDescription": "DexForgeVLA uses the webcam optionally for MediaPipe hand pose freeze.",
        },
    )
