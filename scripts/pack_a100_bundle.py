#!/usr/bin/env python3
"""
Packs a clean A100 cloud deployment archive (`dist/dexgrasp_a100_bundle.zip`) containing
only runtime source code and assets actively referenced by `franka_shadow_scene.xml`,
plus a code-only incremental patch (`dist/dexgrasp_code_patch.zip` < 2 MB) for Round 2.

Usage:
  python scripts/pack_a100_bundle.py
  python scripts/pack_a100_bundle.py --verify
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from typing import Dict, List, Set


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML_PATH = os.path.join(REPO_ROOT, "franka_shadow_scene.xml")

ROOT_CODE_FILES = (
    "franka_shadow_scene.xml",
    "mujoco_interface.py",
    "sim_grasp.py",
    "physics_grasp_gui.py",
    "requirements_a100.txt",
)

CODE_DIRS = ("tactile", "teleop", "training", "evaluation", "evolution", "grabability", "diagnostics", "tests", "scripts", "assets/usdcraft_importer")
OPTIONAL_BUNDLE_FILES = ("checkpoints/eggroll_tactile_engine.pt",)
SKIP_DIR_PARTS = {"__pycache__", ".git", "stress_runs", "gui_rollouts", "videos", "plots", "colab_videos", "colab_plots", "colab_attention", "attention_visualizations", "tinytact_a100", "hard_cases"}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_xml_assets(xml_path: str, repo_root: str) -> List[str]:
    """Parses active `<mesh>` and `<texture>` file paths from XML (ignoring XML comments)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    rels: Set[str] = set()
    for tag in ("mesh", "texture"):
        for el in root.iter(tag):
            fp = el.attrib.get("file", "").strip()
            if not fp:
                continue
            abs_p = os.path.normpath(os.path.join(os.path.dirname(xml_path), fp))
            if not os.path.exists(abs_p):
                raise FileNotFoundError(f"Asset referenced by XML does not exist: {fp} ({abs_p})")
            rels.add(os.path.relpath(abs_p, repo_root))
    return sorted(rels)


def collect_code_files(repo_root: str) -> List[str]:
    files: List[str] = []
    for rel in ROOT_CODE_FILES:
        abs_p = os.path.join(repo_root, rel)
        if not os.path.exists(abs_p):
            raise FileNotFoundError(f"Required bundle file missing: {rel}")
        files.append(rel)

    for rel in OPTIONAL_BUNDLE_FILES:
        abs_p = os.path.join(repo_root, rel)
        if os.path.isfile(abs_p):
            files.append(rel)

    for d in CODE_DIRS:
        base = os.path.join(repo_root, d)
        if not os.path.isdir(base):
            continue
        for cur, dirs, names in os.walk(base):
            dirs[:] = sorted(dn for dn in dirs if dn not in SKIP_DIR_PARTS)
            for name in sorted(names):
                if name.endswith((".py", ".sh", ".yaml", ".yml", ".txt")):
                    abs_p = os.path.join(cur, name)
                    files.append(os.path.relpath(abs_p, repo_root))
    return sorted(set(files))


def collect_usdcraft_assets(repo_root: str) -> List[str]:
    base = os.path.join(repo_root, "assets", "usdcraft_mujoco")
    if not os.path.isdir(base):
        return []
    out: List[str] = []
    for cur, dirs, names in os.walk(base):
        dirs[:] = sorted(dn for dn in dirs if dn not in SKIP_DIR_PARTS)
        for name in sorted(names):
            if name.endswith((".json", ".xml", ".obj", ".png")):
                out.append(os.path.relpath(os.path.join(cur, name), repo_root))
    return sorted(set(out))


def _write_zip(out_zip: str, repo_root: str, rel_files: List[str]) -> Dict[str, str]:
    os.makedirs(os.path.dirname(out_zip), exist_ok=True)
    manifest: Dict[str, str] = {}
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in rel_files:
            abs_p = os.path.join(repo_root, rel)
            digest = _sha256(abs_p)
            manifest[rel] = digest
            zf.write(abs_p, arcname=rel)
        manifest_text = "\n".join(f"{manifest[k]}  {k}" for k in sorted(manifest.keys())) + "\n"
        zf.writestr("MANIFEST.sha256", manifest_text)
    return manifest


def verify_bundle(bundle_zip: str, python_exe: str) -> None:
    tmp_dir = tempfile.mkdtemp(prefix="dexgrasp_bundle_verify_")
    try:
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            zf.extractall(tmp_dir)
        manifest_p = os.path.join(tmp_dir, "MANIFEST.sha256")
        if not os.path.exists(manifest_p):
            raise RuntimeError("Missing MANIFEST.sha256 in bundle.")
        with open(manifest_p, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        for ln in lines:
            expected_hash, rel = ln.split("  ", 1)
            fp = os.path.join(tmp_dir, rel)
            if not os.path.exists(fp):
                raise RuntimeError(f"Bundle missing manifested file: {rel}")
            actual = _sha256(fp)
            if actual != expected_hash:
                raise RuntimeError(f"Checksum mismatch for {rel}: {actual} != {expected_hash}")

        smoke_code = (
            "import mujoco, trimesh, coacd; from pxr import Usd; "
            "m = mujoco.MjModel.from_xml_path('franka_shadow_scene.xml'); "
            "from evaluation.stress_matrix import TOTAL_STRESS_TESTS; "
            "assert TOTAL_STRESS_TESTS == 117504, TOTAL_STRESS_TESTS; "
            "from evaluation.gpu_stress_harness import GPUStressHarness; "
            "from grabability.vector_fields import ALL_17_STRESS_OBJECTS; "
            "assert len(ALL_17_STRESS_OBJECTS) == 17, ALL_17_STRESS_OBJECTS; "
            "from assets.usdcraft_importer import load_usdcraft_catalog; "
            "uc = load_usdcraft_catalog('assets/usdcraft_mujoco/catalog.json'); "
            "(mujoco.MjModel.from_xml_path(uc[0].model_xml) if uc else None); "
            "import evolution.train_eggroll, evolution.warp_es_env, diagnostics.verbose_logger; "
            "print(f'ISOLATED_VERIFY_OK nbody={m.nbody} total_tests={TOTAL_STRESS_TESTS} objects={len(ALL_17_STRESS_OBJECTS)} usdcraft={len(uc)}')"
        )
        res = subprocess.run(
            [python_exe, "-c", smoke_code],
            cwd=tmp_dir,
            env={**os.environ, "MUJOCO_GL": "egl", "PYTHONPATH": tmp_dir},
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Isolated bundle smoke check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        print(f"[pack_a100_bundle] {res.stdout.strip()}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Package DexGraspVLA bundle and code patch for A100")
    parser.add_argument("--out-dir", type=str, default=os.path.join(REPO_ROOT, "dist"))
    parser.add_argument("--verify", action="store_true", help="Verify full zip via isolated /tmp extract & import test")
    args = parser.parse_args()

    code_files = collect_code_files(REPO_ROOT)
    asset_files = collect_xml_assets(XML_PATH, REPO_ROOT)
    usdcraft_files = collect_usdcraft_assets(REPO_ROOT)
    full_files = sorted(set(code_files) | set(asset_files) | set(usdcraft_files))

    full_zip = os.path.join(args.out_dir, "dexgrasp_a100_bundle.zip")
    patch_zip = os.path.join(args.out_dir, "dexgrasp_code_patch.zip")

    _write_zip(full_zip, REPO_ROOT, full_files)
    _write_zip(patch_zip, REPO_ROOT, code_files)

    full_mb = os.path.getsize(full_zip) / (1024 * 1024)
    patch_kb = os.path.getsize(patch_zip) / 1024
    print(f"[pack_a100_bundle] Full bundle : {full_zip} ({full_mb:.2f} MB, {len(full_files)} files)")
    print(f"[pack_a100_bundle] Code patch  : {patch_zip} ({patch_kb:.1f} KB, {len(code_files)} files)")

    if args.verify:
        verify_bundle(full_zip, sys.executable)


if __name__ == "__main__":
    main()
