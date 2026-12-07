#!/usr/bin/env bash
# ==============================================================================
# One-Shot Setup Script on GCP Spot A100 VM (us-east5-a, Deep Learning on Linux)
#
# Extracts either the full deployment bundle or incremental Round-2 code patch
# into WORKDIR, reuses the VM's preinstalled CUDA PyTorch via --system-site-packages,
# pre-warms mujoco_warp CUDA kernels, and optionally verifies GCS write access.
# ==============================================================================
set -euo pipefail

WORKDIR="${WORKDIR:-$HOME/dexgrasp_a100}"
BUNDLE_PATH="${1:-$HOME/dexgrasp_a100_bundle.zip}"
PATCH_PATH=""
GCS_URI="${GCS_URI:-}"
SKIP_PIP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bundle) BUNDLE_PATH="$2"; shift 2 ;;
    --patch) PATCH_PATH="$2"; shift 2 ;;
    --workdir) WORKDIR="$2"; shift 2 ;;
    --gcs-uri) GCS_URI="$2"; shift 2 ;;
    --skip-pip) SKIP_PIP=1; shift ;;
    *) shift ;;
  esac
done

if ! command -v unzip >/dev/null 2>&1 || ! command -v tmux >/dev/null 2>&1 || ! ldconfig -p | grep -q "libEGL.so.1"; then
  echo "[0/4] Installing missing system packages (unzip, tmux, libegl1, libosmesa6)..."
  sudo apt-get update -qq && sudo apt-get install -y -qq unzip tmux libegl1 libgl1 libgles2 libglvnd0 libosmesa6
fi

mkdir -p "${WORKDIR}"
mkdir -p "${WORKDIR}/.cache/warp"

if [[ -n "${PATCH_PATH}" ]]; then
  echo "[1/4] Applying code patch ${PATCH_PATH} -> ${WORKDIR}..."
  unzip -o -q "${PATCH_PATH}" -d "${WORKDIR}"
elif [[ -f "${BUNDLE_PATH}" ]]; then
  echo "[1/4] Extracting full bundle ${BUNDLE_PATH} -> ${WORKDIR}..."
  unzip -o -q "${BUNDLE_PATH}" -d "${WORKDIR}"
else
  echo "ERROR: Neither patch nor bundle found at ${BUNDLE_PATH}"
  exit 1
fi

cd "${WORKDIR}"
if [[ -f "MANIFEST.sha256" ]]; then
  echo "      Verifying MANIFEST.sha256 checksums..."
  sha256sum -c --quiet MANIFEST.sha256
fi

# Detect Deep Learning VM Python (prefer conda/preinstalled CUDA PyTorch if available)
PY_BIN=""
for cand in "/opt/conda/bin/python" "$(command -v python3 || true)"; do
  if [[ -n "${cand}" && -x "${cand}" ]]; then
    if "${cand}" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      PY_BIN="${cand}"
      break
    fi
  fi
done
if [[ -z "${PY_BIN}" ]]; then
  PY_BIN="$(command -v python3)"
fi
echo "[2/4] Using base Python: ${PY_BIN} ($("${PY_BIN}" --version 2>&1))"

VENV_DIR="${WORKDIR}/.venv"
if [[ ! -d "${VENV_DIR}" ]]; then
  echo "      Creating persistent virtual environment (--system-site-packages) at ${VENV_DIR}..."
  if ! "${PY_BIN}" -m venv --system-site-packages "${VENV_DIR}" 2>/dev/null; then
    rm -rf "${VENV_DIR}"
    sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv
    "${PY_BIN}" -m venv --system-site-packages "${VENV_DIR}"
  fi
fi
source "${VENV_DIR}/bin/activate"

STAMP_FILE="${WORKDIR}/.deps_sha256"
REQ_SHA="$(sha256sum requirements_a100.txt | awk '{print $1}')"
if [[ "${SKIP_PIP}" -eq 0 ]] && [[ ! -f "${STAMP_FILE}" || "$(cat "${STAMP_FILE}")" != "${REQ_SHA}" ]]; then
  echo "[3/4] Installing pinned A100 dependencies (mujoco-warp 3.17.0 + warp-lang 1.19.0)..."
  python -m pip install --upgrade pip wheel setuptools -q
  if python -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    TORCH_VER="$(python -c 'import torch; print(torch.__version__)')"
    echo "      Reusing preinstalled CUDA PyTorch ${TORCH_VER} from Deep Learning image."
  else
    echo "      Preinstalled CUDA PyTorch unavailable; installing torch==2.5.1+cu124..."
    python -m pip install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
  fi
  python -m pip install -q -r requirements_a100.txt
  echo "${REQ_SHA}" > "${STAMP_FILE}"
else
  echo "[3/4] Persistent .venv already matches requirements_a100.txt (${REQ_SHA:0:12}). Skipping pip install."
fi

export MUJOCO_GL=egl
export WARP_CACHE_DIR="${WORKDIR}/.cache/warp"
export PYTHONPATH="${WORKDIR}:${PYTHONPATH:-}"

echo "[4/4] Verifying A100 GPU, MuJoCo XML load, and pre-warming Warp kernels..."
python - <<'PYEOF'
import os, torch, mujoco, warp as wp, mujoco_warp as mjw
assert torch.cuda.is_available(), "CUDA unavailable on VM!"
name = torch.cuda.get_device_name(0)
vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"  [OK] GPU: {name} ({vram:.1f} GB VRAM) torch={torch.__version__}")
wp.init()
m = mujoco.MjModel.from_xml_path("franka_shadow_scene.xml")
m_w = mjw.put_model(m)
d_w = mjw.make_data(m, nworld=8, naconmax=1024, njmax=2048)
mjw.step(m_w, d_w)
wp.synchronize()
print(f"  [OK] mujoco_warp step warm: nbody={m.nbody} cache={os.environ.get('WARP_CACHE_DIR')}")
import evaluation.gpu_stress_harness, evaluation.analyze_stress_logs, evaluation.stress_matrix, evaluation.stress_logger
print(f"  [OK] stress harness imports verified: total_tests={evaluation.stress_matrix.TOTAL_STRESS_TESTS}")
import evolution.train_eggroll, evolution.warp_es_env, grabability.vector_fields, diagnostics.verbose_logger
print(f"  [OK] evolution + grabability + diagnostics imports verified: all_17_objects={len(grabability.vector_fields.ALL_17_STRESS_OBJECTS)}")
import trimesh, coacd
from pxr import Usd
from assets.usdcraft_importer import load_usdcraft_catalog
uc_entries = load_usdcraft_catalog("assets/usdcraft_mujoco/catalog.json")
print(f"  [OK] pxr/trimesh/coacd + USDCraft catalog verified: {len(uc_entries)} assets")
PYEOF

if [[ -n "${GCS_URI}" ]]; then
  echo "      Testing GCS bucket write access -> ${GCS_URI}/_probe.txt..."
  date -u +"probe %Y-%m-%dT%H:%M:%SZ" | gcloud storage cp - "${GCS_URI%/}/_probe.txt"
  gcloud storage rm "${GCS_URI%/}/_probe.txt" --quiet || true
  echo "  [OK] GCS bucket read/write verified."
fi

echo "Setup complete in ${WORKDIR}."
