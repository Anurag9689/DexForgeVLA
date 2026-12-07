#!/usr/bin/env python3
"""
Standalone Desktop Executable Entrypoint for DexForgeVLA Studio (Windows, Linux, macOS).

Handles PyInstaller frozen-bundle path resolution (`sys._MEIPASS`), creates a writable
per-user application data directory for logs, rollouts, and human grasp snapshots,
selects a safe OpenGL backend per OS, and launches the native PySide6 Desktop Studio.

CLI Flags:
  DexForgeVLA                 # Launch full native PySide6 Desktop Studio
  DexForgeVLA --self-test     # Headless smoke-test (MuJoCo + USDCraft + Qt window + VLA API)
  DexForgeVLA --log-level DEBUG
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import traceback


def _resolve_bundle_root() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _resolve_user_data_dir() -> Path:
    override = os.environ.get("DEXFORGEVLA_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "DexForgeVLA"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "DexForgeVLA"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return base / "dexforgevla"


def _seed_user_snapshots(bundle_root: Path, user_snap_dir: Path) -> None:
    """Copies bundled human grasp archetypes into the writable user directory on first launch."""
    user_snap_dir.mkdir(parents=True, exist_ok=True)
    bundled = bundle_root / "assets" / "human_grasp_snapshots"
    if not bundled.is_dir():
        return
    for src in bundled.glob("*.json"):
        dst = user_snap_dir / src.name
        if not dst.exists():
            try:
                shutil.copy2(src, dst)
            except Exception:
                pass


def _configure_runtime_environment(bundle_root: Path, headless: bool = False) -> Path:
    """Sets up CWD, writable user paths, and OS-appropriate MuJoCo GL backend before heavy imports."""
    os.chdir(str(bundle_root))
    if str(bundle_root) not in sys.path:
        sys.path.insert(0, str(bundle_root))

    user_data = _resolve_user_data_dir()
    if getattr(sys, "frozen", False):
        log_dir = user_data / "logs"
        rollout_dir = user_data / "gui_rollouts"
        hard_cases_dir = user_data / "hard_cases"
        snap_dir = user_data / "human_grasp_snapshots"
        for d in (log_dir, rollout_dir, hard_cases_dir, snap_dir):
            d.mkdir(parents=True, exist_ok=True)
        _seed_user_snapshots(bundle_root, snap_dir)

        os.environ.setdefault("DEXFORGEVLA_LOG_DIR", str(log_dir))
        os.environ.setdefault("DEXFORGEVLA_ROLLOUT_DIR", str(rollout_dir))
        os.environ.setdefault("DEXFORGEVLA_HARD_CASES_DIR", str(hard_cases_dir))
        os.environ.setdefault("DEXFORGEVLA_SNAPSHOT_DIR", str(snap_dir))

    # Platform-safe MuJoCo OpenGL selection
    if "MUJOCO_GL" not in os.environ:
        if sys.platform.startswith("linux"):
            import ctypes.util

            has_nvidia_egl = os.path.exists("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
            has_egl = has_nvidia_egl or bool(ctypes.util.find_library("EGL"))
            has_osmesa = bool(ctypes.util.find_library("OSMesa"))
            if has_nvidia_egl:
                os.environ["MUJOCO_GL"] = "egl"
            elif headless and has_osmesa:
                os.environ["MUJOCO_GL"] = "osmesa"
            elif has_egl:
                os.environ["MUJOCO_GL"] = "egl"
            elif has_osmesa:
                os.environ["MUJOCO_GL"] = "osmesa"
            else:
                os.environ["MUJOCO_GL"] = "glfw"
        # Windows (WGL) and macOS (CGL) work best with MuJoCo's native default backend.

    if headless:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    return user_data


def _run_binary_self_test(bundle_root: Path) -> int:
    """Fast end-to-end verification of the standalone bundle (no display required)."""
    print(f"[DexForgeVLA Self-Test] Bundle root: {bundle_root}")
    required = [
        "franka_shadow_scene.xml",
        "checkpoints/eggroll_tactile_engine.pt",
        "assets/usdcraft_mujoco/catalog.json",
        "mujoco_menagerie/franka_emika_panda",
        "mujoco_menagerie/shadow_hand",
    ]
    for rel in required:
        p = bundle_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required bundled asset: {p}")

    from physics_grasp_gui import PhysicsGraspStudio
    from vla_api import HoldPosePolicy, DexGraspEnvBridge, run_vla_rollout

    studio = PhysicsGraspStudio(show_viewer=False)
    try:
        st_proc = studio.spawn_scene(shape_choice="soda_can", seed=42, num_clutter=0)
        assert st_proc["overview"].shape == (480, 640, 3), f"Bad overview shape: {st_proc['overview'].shape}"

        st_usd = studio.spawn_scene(shape_choice="usdcraft:ds_R048_06", seed=42, num_clutter=0)
        assert st_usd["overview"].shape == (480, 640, 3)

        # Verify EGGROLL checkpoint loads cleanly from bundle
        import torch
        ckpt = torch.load(str(bundle_root / "checkpoints" / "eggroll_tactile_engine.pt"), map_location="cpu", weights_only=False)
        assert ckpt is not None

        bridge = DexGraspEnvBridge(studio=studio, render_cameras=False, physics_substeps=2)
        roll = run_vla_rollout(HoldPosePolicy(), bridge, instruction="self-test", max_steps=3, reset_robot=True)
        assert roll.steps == 3

        from PySide6.QtWidgets import QApplication
        from physics_grasp_desktop import PhysicsGraspDesktopWindow

        app = QApplication.instance() or QApplication([])
        win = PhysicsGraspDesktopWindow(studio, st_usd, start_timers=False)
        win.resize(1280, 720)
        win.close()
        app.processEvents()
        print("[DexForgeVLA Self-Test] PASSED (MuJoCo + USDCraft + EGGROLL + VLA API + PySide6 GUI OK)")
        return 0
    finally:
        studio.close()


def _show_fatal_error(exc: BaseException) -> None:
    tb = traceback.format_exc()
    sys.stderr.write(f"\n[DexForgeVLA Fatal Error]\n{tb}\n")
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication([])
        box = QMessageBox()
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("DexForgeVLA — Startup Error")
        box.setText(f"DexForgeVLA encountered an error while starting:\n{exc}")
        box.setDetailedText(tb)
        box.exec()
    except Exception:
        pass


def main() -> int:
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(
        prog="DexForgeVLA",
        description="DexForgeVLA Desktop Studio (28-DoF Dexterous Manipulation & VLA Workbench)",
    )
    parser.add_argument("--self-test", action="store_true", help="Run headless standalone bundle smoke test and exit")
    parser.add_argument("--self-test-log", type=str, default=None, help="Optional file path to mirror self-test logs")
    parser.add_argument("--log-level", type=str, default=None, help="Console log level (DEBUG, INFO, WARNING)")
    args = parser.parse_args()

    log_fp = None
    if args.self_test and args.self_test_log:
        log_fp = open(args.self_test_log, "w", encoding="utf-8", buffering=1)
        sys.stdout = log_fp
        sys.stderr = log_fp

    bundle_root = _resolve_bundle_root()
    _configure_runtime_environment(bundle_root, headless=bool(args.self_test))

    try:
        if args.self_test:
            return _run_binary_self_test(bundle_root)

        from physics_grasp_desktop import launch_desktop_gui

        launch_desktop_gui(log_level=args.log_level)
        return 0
    except Exception as exc:
        if args.self_test:
            traceback.print_exc()
            return 1
        _show_fatal_error(exc)
        return 1
    finally:
        if log_fp is not None:
            try:
                log_fp.flush()
                log_fp.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
