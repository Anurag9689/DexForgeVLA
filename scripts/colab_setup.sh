#!/usr/bin/env bash
# ==============================================================================
# Colab Pro A100 One-Shot Setup Script for TinyTactVLA
#
# Usage inside Colab (after drive.mount('/content/drive')):
#   !bash /content/DexGraspVLA/scripts/colab_setup.sh
#   # OR directly if you uploaded a zip into /content/drive/MyDrive/DexGraspVLA/:
#   !bash colab_setup.sh /content/drive/MyDrive/DexGraspVLA/DexGraspVLA_colab.zip
# ==============================================================================
set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/DexGraspVLA}"
WORKDIR="${WORKDIR:-/content/DexGraspVLA}"
ZIP_PATH="${1:-}"

echo "================================================================"
echo "  TinyTactVLA — Colab A100 Automated Environment Setup"
echo "================================================================"

# 1. Locate uploaded zip in Google Drive (if WORKDIR isn't already populated)
if [ -z "${ZIP_PATH}" ]; then
    if [ -f "${DRIVE_ROOT}/DexGraspVLA_colab.zip" ]; then
        ZIP_PATH="${DRIVE_ROOT}/DexGraspVLA_colab.zip"
    else
        # Fallback: pick the newest .zip inside DRIVE_ROOT
        ZIP_PATH="$(ls -t "${DRIVE_ROOT}"/*.zip 2>/dev/null | head -n 1 || true)"
    fi
fi

if [ -n "${ZIP_PATH}" ] && [ -f "${ZIP_PATH}" ]; then
    if [ ! -f "${WORKDIR}/franka_shadow_scene.xml" ]; then
        echo "[1/4] Extracting ${ZIP_PATH} -> ${WORKDIR} (fast local SSD)..."
        mkdir -p "${WORKDIR}"
        unzip -o -q "${ZIP_PATH}" -d "${WORKDIR}"
        # Handle zips that have a single nested top-level directory
        if [ ! -f "${WORKDIR}/franka_shadow_scene.xml" ]; then
            SUBDIR="$(find "${WORKDIR}" -maxdepth 2 -name 'franka_shadow_scene.xml' -exec dirname {} \; | head -n 1 || true)"
            if [ -n "${SUBDIR}" ] && [ "${SUBDIR}" != "${WORKDIR}" ]; then
                echo "      Flattening nested folder ${SUBDIR} -> ${WORKDIR}..."
                cp -a "${SUBDIR}/." "${WORKDIR}/"
                rm -rf "${SUBDIR}"
            fi
        fi
    else
        echo "[1/4] Workspace already extracted at ${WORKDIR}."
    fi
else
    if [ ! -f "${WORKDIR}/franka_shadow_scene.xml" ]; then
        echo "ERROR: No zip file found in ${DRIVE_ROOT}/ and ${WORKDIR} is empty."
        echo "Upload DexGraspVLA_colab.zip into Google Drive -> MyDrive/DexGraspVLA/ first."
        exit 1
    fi
fi

# 2. Create Drive output folders & fast local NVMe data directory
echo "[2/4] Preparing Drive checkpoint/eval folders & local NVMe data dir..."
mkdir -p "${DRIVE_ROOT}/checkpoints/tinytact_a100"
mkdir -p "${DRIVE_ROOT}/evaluation/tinytact_a100"
mkdir -p "${DRIVE_ROOT}/checkpoints/tinytact_v2"
mkdir -p "${DRIVE_ROOT}/evaluation/tinytact_v2"
mkdir -p "/content/tinytact_data"

# 3. Install Python dependencies (pinned for clean compatibility with Colab PyTorch/CUDA)
echo "[3/4] Installing required Python packages..."
pip install -q --upgrade \
    timm \
    av \
    transformers \
    sentence-transformers \
    mujoco \
    mujoco-warp \
    warp-lang \
    h5py \
    einops \
    diffusers \
    tensorflow-datasets \
    scipy \
    pyyaml \
    opencv-python-headless \
    usd-core \
    trimesh \
    coacd \
    huggingface_hub \
    Pillow

export MUJOCO_GL=egl
export PYTHONPATH="${WORKDIR}:${PYTHONPATH:-}"

# 4. Run 5-second end-to-end verification (CUDA + MuJoCo XML + EGL render + TinyTactVLA)
echo "[4/4] Verifying GPU, MuJoCo EGL renderer, 28-zone tactile suite, and TinyTactVLA..."
cd "${WORKDIR}"
python3 - <<'PYEOF'
import os
os.environ["MUJOCO_GL"] = "egl"
import torch, mujoco, trimesh, coacd
from pxr import Usd
from assets.usdcraft_importer import load_usdcraft_catalog
from teleop import WORKBENCH_X_MIN, WORKBENCH_X_MAX
from tactile import TactileSensorSuite
from tinytact_vla import TinyTactVLA, TinyTactVLAConfig

assert torch.cuda.is_available(), "CUDA GPU not detected! Switch Colab runtime to L4/A100 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"  [OK] GPU: {gpu_name} ({vram_gb:.1f} GB VRAM, bf16={torch.cuda.is_bf16_supported()})")

model = mujoco.MjModel.from_xml_path("franka_shadow_scene.xml")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
suite = TactileSensorSuite(model)
obs = suite.read(data)
renderer = mujoco.Renderer(model, height=720, width=1280)
renderer.update_scene(data, camera="head_camera")
rgb = renderer.render()
renderer.close()
entries = load_usdcraft_catalog("assets/usdcraft_mujoco/catalog.json")
print(
    f"  [OK] MuJoCo + EGL HD render: {rgb.shape} | Workbench X=[{WORKBENCH_X_MIN:.2f}, {WORKBENCH_X_MAX:.2f}] | "
    f"Tactile={obs.zones.shape} | USDCraft catalog={len(entries)} assets"
)

cfg = TinyTactVLAConfig(action_dim=28, vision_pretrained=False, language_backend="local_hash")
pol = TinyTactVLA(cfg).cuda()
pc = pol.count_parameters()
print(f"  [OK] TinyTactVLA v2 (28-DoF) ready: {pc['trainable']:,} trainable + {pc['frozen']:,} frozen params | pxr/trimesh/coacd OK")
PYEOF

echo "================================================================"
echo "  SETUP COMPLETE! Run Stage 1 -> Stage 4 cells in order."
echo "  Checkpoints & videos will auto-save to:"
echo "    ${DRIVE_ROOT}/checkpoints/tinytact_a100/"
echo "    ${DRIVE_ROOT}/evaluation/tinytact_a100/"
echo "================================================================"
