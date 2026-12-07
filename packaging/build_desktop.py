#!/usr/bin/env python3
"""
Cross-Platform Standalone Binary Builder for DexForgeVLA Studio (Windows, Linux, macOS).

Steps performed:
  1. Verifies/fetches required `mujoco_menagerie` robot meshes (sparse checkout).
  2. Compiles standalone bundle with PyInstaller (`packaging/dexforgevla.spec`).
  3. Runs `<built_binary> --self-test` to prove MuJoCo + USDCraft + EGGROLL + VLA API + Qt work.
  4. Archives the bundle into `dist/DexForgeVLA-<os>-<arch>.(zip|tar.gz)` ready for GitHub Releases.

Usage:
  python packaging/build_desktop.py
  python packaging/build_desktop.py --skip-archive
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile


REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / "packaging" / "dexforgevla.spec"
DIST_DIR = REPO_ROOT / "dist"


def _run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict | None = None, timeout: int | None = None) -> None:
    print(f"[build_desktop] $ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True, timeout=timeout)


def ensure_menagerie_assets() -> None:
    required = [
        REPO_ROOT / "mujoco_menagerie" / "franka_emika_panda",
        REPO_ROOT / "mujoco_menagerie" / "shadow_hand",
        REPO_ROOT / "mujoco_menagerie" / "realsense_d435i",
    ]
    if all(p.is_dir() for p in required):
        print("[build_desktop] Required mujoco_menagerie models already present.")
        return

    men_dir = REPO_ROOT / "mujoco_menagerie"
    if men_dir.exists():
        shutil.rmtree(men_dir)
    print("[build_desktop] Fetching Franka Panda, Shadow Hand & D435i via sparse checkout...")
    _run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            "https://github.com/google-deepmind/mujoco_menagerie.git",
            str(men_dir),
        ]
    )
    _run(
        ["git", "sparse-checkout", "set", "franka_emika_panda", "shadow_hand", "realsense_d435i"],
        cwd=men_dir,
    )


def find_built_binary() -> Path:
    if sys.platform == "win32":
        return DIST_DIR / "DexForgeVLA" / "DexForgeVLA.exe"
    if sys.platform == "darwin":
        app_bin = DIST_DIR / "DexForgeVLA.app" / "Contents" / "MacOS" / "DexForgeVLA"
        if app_bin.exists():
            return app_bin
    return DIST_DIR / "DexForgeVLA" / "DexForgeVLA"


def archive_release_bundle(os_tag: str, arch_tag: str) -> Path:
    if sys.platform == "darwin" and (DIST_DIR / "DexForgeVLA.app").is_dir():
        target = DIST_DIR / "DexForgeVLA.app"
        out_path = DIST_DIR / f"DexForgeVLA-{os_tag}-{arch_tag}.zip"
        if out_path.exists():
            out_path.unlink()
        _run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(target), str(out_path)])
        return out_path

    bundle_dir = DIST_DIR / "DexForgeVLA"
    if sys.platform == "win32":
        out_path = DIST_DIR / f"DexForgeVLA-{os_tag}-{arch_tag}.zip"
        if out_path.exists():
            out_path.unlink()
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for f in bundle_dir.rglob("*"):
                if f.is_file():
                    zf.write(f, arcname=f.relative_to(DIST_DIR))
        return out_path

    out_path = DIST_DIR / f"DexForgeVLA-{os_tag}-{arch_tag}.tar.gz"
    if out_path.exists():
        out_path.unlink()
    with tarfile.open(out_path, "w:gz") as tf:
        tf.add(bundle_dir, arcname="DexForgeVLA")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone DexForgeVLA desktop executable")
    parser.add_argument("--skip-menagerie", action="store_true", help="Skip checking/downloading mujoco_menagerie")
    parser.add_argument("--skip-self-test", action="store_true", help="Skip running --self-test on built binary")
    parser.add_argument("--skip-archive", action="store_true", help="Skip creating .zip / .tar.gz release archive")
    args = parser.parse_args()

    if not args.skip_menagerie:
        ensure_menagerie_assets()

    _run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", str(SPEC_PATH)])

    built_bin = find_built_binary()
    if not built_bin.is_file():
        raise FileNotFoundError(f"Expected built executable not found: {built_bin}")
    print(f"[build_desktop] Built executable: {built_bin}")

    if not args.skip_self_test:
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        if sys.platform.startswith("linux") and "MUJOCO_GL" not in env:
            import ctypes.util

            if os.path.exists("/usr/share/glvnd/egl_vendor.d/10_nvidia.json"):
                env["MUJOCO_GL"] = "egl"
            elif ctypes.util.find_library("OSMesa"):
                env["MUJOCO_GL"] = "osmesa"
        selftest_log = DIST_DIR / "selftest.log"
        cmd = [str(built_bin), "--self-test", "--self-test-log", str(selftest_log)]
        try:
            _run(cmd, cwd=DIST_DIR, env=env, timeout=180)
        finally:
            if selftest_log.is_file():
                print("=== [self-test output] ===")
                print(selftest_log.read_text(encoding="utf-8", errors="replace"))
                selftest_log.unlink(missing_ok=True)

    os_tag = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    machine = platform.machine().lower()
    arch_tag = "arm64" if machine in ("arm64", "aarch64") else "x64"

    if not args.skip_archive:
        archive = archive_release_bundle(os_tag, arch_tag)
        size_mb = archive.stat().st_size / (1024 * 1024)
        print(f"[build_desktop] Release archive ready: {archive} ({size_mb:.1f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
