#!/usr/bin/env bash
# ==============================================================================
# Packages DexGraspVLA into a lightweight zip (`DexGraspVLA_colab.zip`) ready
# to upload to Google Drive -> MyDrive/DexGraspVLA/DexGraspVLA_colab.zip
#
# Excludes heavy datasets, checkpoints, videos, and unused repos so upload is fast.
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ZIP="${1:-${REPO_ROOT}/DexGraspVLA_colab.zip}"

cd "${REPO_ROOT}"
rm -f "${OUT_ZIP}"

echo "Packaging lightweight Colab bundle -> ${OUT_ZIP} ..."
zip -r -q "${OUT_ZIP}" \
    franka_shadow_scene.xml \
    mujoco_interface.py \
    physics_grasp_gui.py \
    sim_grasp.py \
    train_tinytact_colab.ipynb \
    train_tinytact_v2_colab.ipynb \
    checkpoints/eggroll_tactile_engine.pt \
    config \
    diagnostics \
    evolution \
    grabability \
    scripts \
    tactile \
    teleop \
    tinytact_vla \
    training \
    assets \
    3d_models/Cereal \
    3d_models/Chips_packet \
    3d_models/juice \
    3d_models/soda_can \
    mujoco_menagerie/franka_emika_panda \
    mujoco_menagerie/realsense_d435i \
    mujoco_menagerie/shadow_hand \
    -x "*/__pycache__/*" "*.pyc" "*.pyo" "*.bak*" "training/*.zip" "evolution/hard_cases/*" "diagnostics/logs/*" "*.mp4"

SIZE_H="$(du -h "${OUT_ZIP}" | awk '{print $1}')"
echo "Done! Created ${OUT_ZIP} (${SIZE_H})."
echo "Next step: Upload ONLY '${OUT_ZIP}' to Google Drive -> MyDrive/DexGraspVLA/"
