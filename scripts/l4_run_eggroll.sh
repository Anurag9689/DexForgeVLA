#!/usr/bin/env bash
# ==============================================================================
# Autonomous L4 Multi-Skill EGGROLL Launcher with GCS Sync & Safety Shutdown
#
# Runs all 17 objects across Pick, Place, and Push inside a detached `tmux`
# session (`dex_eggroll`) with periodic GCS checkpoint syncing, GPU usage logs,
# Spot preemption recovery (--resume-state), and hard cost-guard auto-shutdown.
#
# Usage:
#   bash scripts/l4_run_eggroll.sh --gcs-uri gs://my-bucket/dexgrasp/eggroll --run-name m4_l4_v1
# ==============================================================================
set -euo pipefail

WORKDIR="${WORKDIR:-$HOME/dexgrasp_a100}"
GCS_URI="${GCS_URI:-}"
RUN_NAME="m4_l4_v1"
GENERATIONS=180
POP_SIZE=256
CHUNK_WORLDS=64
EVAL_EVERY=10
OBJECTS="all"
SKILLS="pick place push"
SKILL_WEIGHTS="0.55 0.25 0.20"
MAX_GPU_SLOTS=0
N_GROUPS=0
LR=""
LR_END=""
SIGMA=""
SIGMA_END=""
RESUME_INIT=""
SHUTDOWN_MINS=120
NO_SHUTDOWN=0
FOREGROUND=0
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workdir) WORKDIR="$2"; shift 2 ;;
    --gcs-uri) GCS_URI="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --generations) GENERATIONS="$2"; shift 2 ;;
    --pop-size) POP_SIZE="$2"; shift 2 ;;
    --chunk-worlds) CHUNK_WORLDS="$2"; shift 2 ;;
    --eval-every) EVAL_EVERY="$2"; shift 2 ;;
    --objects) OBJECTS="$2"; shift 2 ;;
    --skills) SKILLS="$2"; shift 2 ;;
    --skill-weights) SKILL_WEIGHTS="$2"; shift 2 ;;
    --max-gpu-slots) MAX_GPU_SLOTS="$2"; shift 2 ;;
    --n-groups) N_GROUPS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --lr-end) LR_END="$2"; shift 2 ;;
    --sigma) SIGMA="$2"; shift 2 ;;
    --sigma-end) SIGMA_END="$2"; shift 2 ;;
    --resume-init) RESUME_INIT="$2"; shift 2 ;;
    --fresh) RESUME_INIT="none"; shift ;;
    --shutdown-mins) SHUTDOWN_MINS="$2"; shift 2 ;;
    --no-shutdown) NO_SHUTDOWN=1; shift ;;
    --foreground) FOREGROUND=1; shift ;;
    --) shift; EXTRA_ARGS="$*"; break ;;
    *) shift ;;
  esac
done

if [[ -z "${RESUME_INIT}" ]]; then
  RESUME_INIT="${WORKDIR}/checkpoints/eggroll_tactile_engine.pt"
fi

OUT_DIR="${WORKDIR}/evaluation/eggroll_runs/${RUN_NAME}"
mkdir -p "${OUT_DIR}"

if [[ "${FOREGROUND}" -eq 0 ]]; then
  CMD="bash \"${WORKDIR}/scripts/l4_run_eggroll.sh\" --workdir \"${WORKDIR}\" --run-name \"${RUN_NAME}\" --generations \"${GENERATIONS}\" --pop-size \"${POP_SIZE}\" --chunk-worlds \"${CHUNK_WORLDS}\" --eval-every \"${EVAL_EVERY}\" --objects \"${OBJECTS}\" --skills \"${SKILLS}\" --skill-weights \"${SKILL_WEIGHTS}\" --max-gpu-slots \"${MAX_GPU_SLOTS}\" --n-groups \"${N_GROUPS}\" --resume-init \"${RESUME_INIT}\" --shutdown-mins \"${SHUTDOWN_MINS}\" --foreground"
  if [[ -n "${LR}" ]]; then CMD="${CMD} --lr \"${LR}\""; fi
  if [[ -n "${LR_END}" ]]; then CMD="${CMD} --lr-end \"${LR_END}\""; fi
  if [[ -n "${SIGMA}" ]]; then CMD="${CMD} --sigma \"${SIGMA}\""; fi
  if [[ -n "${SIGMA_END}" ]]; then CMD="${CMD} --sigma-end \"${SIGMA_END}\""; fi
  if [[ -n "${GCS_URI}" ]]; then CMD="${CMD} --gcs-uri \"${GCS_URI}\""; fi
  if [[ "${NO_SHUTDOWN}" -eq 1 ]]; then CMD="${CMD} --no-shutdown"; fi
  if [[ -n "${EXTRA_ARGS}" ]]; then CMD="${CMD} -- ${EXTRA_ARGS}"; fi
  tmux kill-session -t dex_eggroll 2>/dev/null || true
  tmux new-session -d -s dex_eggroll "set -o pipefail; (${CMD}) 2>&1 | tee -a \"${OUT_DIR}/runner.log\""
  echo "Launched detached tmux session 'dex_eggroll' logging to ${OUT_DIR}/runner.log"
  echo "Monitor with: tmux attach -t dex_eggroll"
  exit 0
fi

cd "${WORKDIR}"
source "${WORKDIR}/.venv/bin/activate"
export MUJOCO_GL=egl
export WARP_CACHE_DIR="${WORKDIR}/.cache/warp"
export PYTHONPATH="${WORKDIR}"
export PYTHONUNBUFFERED=1

GCS_RUN_URI=""
if [[ -n "${GCS_URI}" ]]; then
  GCS_RUN_URI="${GCS_URI%/}/${RUN_NAME}"
  echo "[GCS] Pulling prior run state (if any) from ${GCS_RUN_URI} -> ${OUT_DIR} ..."
  gcloud storage rsync -r "${GCS_RUN_URI}" "${OUT_DIR}" 2>/dev/null || true
fi

sync_to_gcs() {
  if [[ -n "${GCS_RUN_URI}" ]]; then
    gcloud storage rsync -r "${OUT_DIR}" "${GCS_RUN_URI}" 2>/dev/null || true
    if [[ -d "${WORKDIR}/logs" ]]; then
      gcloud storage rsync -r "${WORKDIR}/logs" "${GCS_RUN_URI}/logs" 2>/dev/null || true
    fi
  fi
}

cleanup_on_exit() {
  if [[ -n "${MON_PID:-}" ]]; then
    kill "${MON_PID}" 2>/dev/null || true
  fi
  if [[ -n "${SYNC_PID:-}" ]]; then
    kill "${SYNC_PID}" 2>/dev/null || true
  fi
  sync_to_gcs || true
  if [[ "${NO_SHUTDOWN}" -eq 0 ]]; then
    sudo shutdown -c 2>/dev/null || true
  fi
}
trap cleanup_on_exit EXIT

if [[ "${NO_SHUTDOWN}" -eq 0 ]]; then
  echo "[Watchdog] Arming hard safety auto-shutdown in +${SHUTDOWN_MINS} minutes..."
  sudo shutdown -h +"${SHUTDOWN_MINS}" "DexGraspVLA L4 EGGROLL hard cost guard"
fi

# Background VRAM/GPU monitor every 60s
(
  while true; do
    if command -v nvidia-smi >/dev/null 2>&1; then
      echo "[$(date -u +%H:%M:%SZ)] $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits)" >> "${OUT_DIR}/gpu_usage.log"
    fi
    sleep 60
  done
) &
MON_PID=$!

# Background GCS sync every 5 minutes
SYNC_PID=""
if [[ -n "${GCS_RUN_URI}" ]]; then
  (
    while true; do
      sleep 300
      sync_to_gcs
    done
  ) &
  SYNC_PID=$!
fi

# Split whitespace-separated list options into arrays cleanly
read -r -a OBJECT_ARR <<< "${OBJECTS}"
read -r -a SKILL_ARR <<< "${SKILLS}"
read -r -a WEIGHT_ARR <<< "${SKILL_WEIGHTS}"

CKPT_BEST="${OUT_DIR}/eggroll_tactile_engine.pt"
CKPT_LATEST="${OUT_DIR}/eggroll_tactile_latest.pt"
METRICS_JSON="${OUT_DIR}/eggroll_tactile_metrics.json"
SCENARIO_CACHE="${WORKDIR}/.cache/scenarios"

echo "================================================================"
echo "  DexGraspVLA M4 L4 Multi-Skill EGGROLL Run: ${RUN_NAME}"
echo "  Generations : ${GENERATIONS} | Pop: ${POP_SIZE} | Chunk W: ${CHUNK_WORLDS}"
echo "  Objects     : ${OBJECT_ARR[*]}"
echo "  Skills      : ${SKILL_ARR[*]} (weights: ${WEIGHT_ARR[*]})"
echo "  MaxGPUSlots : ${MAX_GPU_SLOTS} (0=auto) | ResumeInit: ${RESUME_INIT}"
echo "  Out Dir     : ${OUT_DIR}"
echo "  GCS Sync    : ${GCS_RUN_URI:-<disabled>}"
echo "================================================================"

CMD_ARGS=(
  -m evolution.train_eggroll
  --objects "${OBJECT_ARR[@]}"
  --skills "${SKILL_ARR[@]}"
  --skill-weights "${WEIGHT_ARR[@]}"
  --generations "${GENERATIONS}"
  --pop-size "${POP_SIZE}"
  --chunk-worlds "${CHUNK_WORLDS}"
  --eval-every "${EVAL_EVERY}"
  --max-gpu-slots "${MAX_GPU_SLOTS}"
  --n-groups "${N_GROUPS}"
  --checkpoint "${CKPT_BEST}"
  --latest-checkpoint "${CKPT_LATEST}"
  --metrics-out "${METRICS_JSON}"
  --scenario-cache-dir "${SCENARIO_CACHE}"
  --resume-state
  --log-level INFO
)

RESUME_LOWER="${RESUME_INIT,,}"
if [[ -n "${RESUME_INIT}" && "${RESUME_LOWER}" != "none" && "${RESUME_LOWER}" != "fresh" ]]; then
  CMD_ARGS+=(--resume "${RESUME_INIT}")
fi
if [[ -n "${LR}" ]]; then
  CMD_ARGS+=(--lr "${LR}")
fi
if [[ -n "${LR_END}" ]]; then
  CMD_ARGS+=(--lr-end "${LR_END}")
fi
if [[ -n "${SIGMA}" ]]; then
  CMD_ARGS+=(--sigma "${SIGMA}")
fi
if [[ -n "${SIGMA_END}" ]]; then
  CMD_ARGS+=(--sigma-end "${SIGMA_END}")
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  read -r -a EXTRA_ARR <<< "${EXTRA_ARGS}"
  CMD_ARGS+=("${EXTRA_ARR[@]}")
fi

python "${CMD_ARGS[@]}"

sync_to_gcs
echo "[Done] M4 EGGROLL run '${RUN_NAME}' completed cleanly."

if [[ "${NO_SHUTDOWN}" -eq 0 ]]; then
  trap - EXIT
  kill "${MON_PID:-}" 2>/dev/null || true
  kill "${SYNC_PID:-}" 2>/dev/null || true
  sudo shutdown -c 2>/dev/null || true
  echo "[Shutdown] Powering down Spot VM in 2 minutes to save billing..."
  sudo shutdown -h +2 "DexGraspVLA L4 EGGROLL complete"
fi
