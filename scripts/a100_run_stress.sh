#!/usr/bin/env bash
# ==============================================================================
# Autonomous A100 Stress-Sweep Launcher with Safety Shutdown & GCS Sync
#
# Usage:
#   bash scripts/a100_run_stress.sh --gcs-uri gs://my-bucket/dexgrasp --run-name round1
# ==============================================================================
set -euo pipefail

WORKDIR="${WORKDIR:-$HOME/dexgrasp_a100}"
GCS_URI="${GCS_URI:-}"
RUN_NAME="round1"
WORLDS=256
WORKERS=9
CHUNK_CONFIGS=24
CPU_VERIFY=150
SHUTDOWN_MINS=95
NO_SHUTDOWN=0
FOREGROUND=0
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workdir) WORKDIR="$2"; shift 2 ;;
    --gcs-uri) GCS_URI="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --worlds) WORLDS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --chunk-configs) CHUNK_CONFIGS="$2"; shift 2 ;;
    --cpu-verify) CPU_VERIFY="$2"; shift 2 ;;
    --shutdown-mins) SHUTDOWN_MINS="$2"; shift 2 ;;
    --no-shutdown) NO_SHUTDOWN=1; shift ;;
    --foreground) FOREGROUND=1; shift ;;
    --) shift; EXTRA_ARGS="$*"; break ;;
    *) shift ;;
  esac
done

OUT_DIR="${WORKDIR}/evaluation/stress_runs/${RUN_NAME}"
mkdir -p "${OUT_DIR}"

if [[ "${FOREGROUND}" -eq 0 ]]; then
  CMD="bash \"${WORKDIR}/scripts/a100_run_stress.sh\" --workdir \"${WORKDIR}\" --run-name \"${RUN_NAME}\" --worlds \"${WORLDS}\" --workers \"${WORKERS}\" --chunk-configs \"${CHUNK_CONFIGS}\" --cpu-verify \"${CPU_VERIFY}\" --shutdown-mins \"${SHUTDOWN_MINS}\" --foreground"
  if [[ -n "${GCS_URI}" ]]; then CMD="${CMD} --gcs-uri \"${GCS_URI}\""; fi
  if [[ "${NO_SHUTDOWN}" -eq 1 ]]; then CMD="${CMD} --no-shutdown"; fi
  if [[ -n "${EXTRA_ARGS}" ]]; then CMD="${CMD} -- ${EXTRA_ARGS}"; fi
  tmux kill-session -t dex_stress 2>/dev/null || true
  tmux new-session -d -s dex_stress "${CMD} 2>&1 | tee -a \"${OUT_DIR}/runner.log\""
  echo "Launched detached tmux session 'dex_stress' logging to ${OUT_DIR}/runner.log"
  echo "Monitor with: tmux attach -t dex_stress"
  exit 0
fi

cd "${WORKDIR}"
source "${WORKDIR}/.venv/bin/activate"
export MUJOCO_GL=egl
export WARP_CACHE_DIR="${WORKDIR}/.cache/warp"
export PYTHONPATH="${WORKDIR}"

cleanup_on_exit() {
  if [[ -n "${MON_PID:-}" ]]; then
    kill "${MON_PID}" 2>/dev/null || true
  fi
  if [[ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]]; then
    echo quit | nvidia-cuda-mps-control 2>/dev/null || true
  fi
  if [[ "${NO_SHUTDOWN}" -eq 0 ]]; then
    sudo shutdown -c 2>/dev/null || true
  fi
}
trap cleanup_on_exit EXIT

if [[ "${WORKERS}" -gt 1 ]]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
  export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log
  mkdir -p "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
  if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    echo quit | nvidia-cuda-mps-control 2>/dev/null || true
    nvidia-cuda-mps-control -d 2>/dev/null || sudo -E nvidia-cuda-mps-control -d 2>/dev/null || true
  fi
  if ! pgrep -f nvidia-cuda-mps-control >/dev/null 2>&1; then
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    echo "[MPS] Unavailable; falling back to per-process CUDA contexts for ${WORKERS} workers."
  else
    echo "[MPS] NVIDIA CUDA MPS daemon active for ${WORKERS} parallel workers."
  fi
fi

if [[ "${NO_SHUTDOWN}" -eq 0 ]]; then
  echo "[Watchdog] Arming hard safety auto-shutdown in +${SHUTDOWN_MINS} minutes..."
  sudo shutdown -h +"${SHUTDOWN_MINS}" "DexGraspVLA A100 stress-sweep hard cost guard"
fi

# Background VRAM/GPU monitor every 60s
(
  while true; do
    if command -v nvidia-smi >/dev/null 2>&1; then
      echo "[$(date -u +%H:%M:%SZ)] $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits)" >> "${OUT_DIR}/gpu_usage.log"
    fi
    sleep 60
  done
) &
MON_PID=$!

GCS_ARG=""
if [[ -n "${GCS_URI}" ]]; then
  GCS_ARG="${GCS_URI%/}/${RUN_NAME}"
  mkdir -p "${OUT_DIR}/chunks"
  gcloud storage cp -n "${GCS_ARG}/chunks/*" "${OUT_DIR}/chunks/" 2>/dev/null || true
fi

echo "================================================================"
echo "  DexGraspVLA Option-3 GPU Stress Sweep: ${RUN_NAME}"
echo "  Worlds/Worker: ${WORLDS} | Workers: ${WORKERS} | Chunk: ${CHUNK_CONFIGS} | CPU Parity: ${CPU_VERIFY}"
echo "  Out Dir: ${OUT_DIR}"
echo "  GCS Sync: ${GCS_ARG:-<disabled>}"
echo "================================================================"

python -m evaluation.gpu_stress_harness \
  --worlds "${WORLDS}" \
  --workers "${WORKERS}" \
  --chunk-configs "${CHUNK_CONFIGS}" \
  --resume \
  --out-dir "${OUT_DIR}" \
  ${GCS_ARG:+--gcs-uri "${GCS_ARG}"} \
  --cpu-verify-failures "${CPU_VERIFY}" \
  ${EXTRA_ARGS}

python -m evaluation.analyze_stress_logs \
  --run-dir "${OUT_DIR}" \
  --out-md "${OUT_DIR}/report.md"

(cd "${OUT_DIR}" && find . -maxdepth 2 -type f ! -name "SHA256SUMS.txt" | sort | xargs sha256sum > SHA256SUMS.txt)

kill "${MON_PID}" 2>/dev/null || true

if [[ -n "${GCS_ARG}" ]]; then
  echo "[Sync] Final rsync ${OUT_DIR} -> ${GCS_ARG} ..."
  gcloud storage rsync -r "${OUT_DIR}" "${GCS_ARG}"
fi

echo "[Done] Sweep ${RUN_NAME} completed cleanly."
if [[ "${NO_SHUTDOWN}" -eq 0 ]]; then
  echo "[Shutdown] Powering down Spot VM in 2 minutes to save billing..."
  sudo shutdown -h +2 "DexGraspVLA stress sweep complete"
fi
