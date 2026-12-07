#!/usr/bin/env bash
# ==============================================================================
# Host-Side GCP Spot A100 (us-east5-a) VM + GCS Bucket Lifecycle Helper
#
# Required env vars:
#   export GCP_PROJECT="your-gcp-project-id"
#   export GCS_BUCKET="gs://your-bucket-name"
#
# Subcommands:
#   create | upload-full | upload-patch | setup | run | status | download | stop | start | delete
# ==============================================================================
set -euo pipefail

SUBCMD="${1:-}"
if [[ -z "${SUBCMD}" ]]; then
  echo "Usage: $0 {create|upload-full|upload-patch|setup|run|status|download|stop|start|delete} [run_name]"
  exit 1
fi
RUN_NAME="${2:-}"
NO_SHUTDOWN="${NO_SHUTDOWN:-0}"
for extra_arg in "${@:3}"; do
  if [[ "${extra_arg}" == "--no-shutdown" ]]; then
    NO_SHUTDOWN=1
  fi
done
if [[ -z "${RUN_NAME}" ]]; then
  if [[ "${SUBCMD}" == *eggroll* ]]; then
    RUN_NAME="m4_l4_v1"
  else
    RUN_NAME="round1"
  fi
fi

GCP_PROJECT="${GCP_PROJECT:?Set GCP_PROJECT to your Google Cloud Project ID}"
GCS_BUCKET="${GCS_BUCKET:?Set GCS_BUCKET to e.g. gs://dexgrasp-stress-logs}"
GCP_ZONE="${GCP_ZONE:-europe-west4-a}"
GCP_FALLBACK_ZONES="${GCP_FALLBACK_ZONES:-europe-west4-a europe-west4-b us-central1-a us-east4-a}"
VM_NAME="${VM_NAME:-dexgrasp-l4-stress}"
MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-12}"
BOOT_DISK_SIZE="${BOOT_DISK_SIZE:-100GB}"
IMAGE_FAMILY="${GCP_IMAGE_FAMILY:-pytorch-2-9-cu129-ubuntu-2204-nvidia-580}"
IMAGE_PROJECT="${GCP_IMAGE_PROJECT:-deeplearning-platform-release}"
WORKERS="${WORKERS:-9}"
WORLDS="${WORLDS:-64}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GCS_PREFIX="${GCS_BUCKET%/}/dexgrasp"
ZONE_CACHE_FILE="${REPO_ROOT}/dist/.vm_zone_${VM_NAME}"

_active_zone() {
  if [[ -f "${ZONE_CACHE_FILE}" ]]; then
    cat "${ZONE_CACHE_FILE}"
  else
    echo "${GCP_ZONE}"
  fi
}

_ssh() {
  local z
  z="$(_active_zone)"
  gcloud compute ssh "${VM_NAME}" \
    --project="${GCP_PROJECT}" \
    --zone="${z}" \
    --command="$1"
}

case "${SUBCMD}" in
  create)
    ZONES_TO_TRY=("${GCP_ZONE}")
    for z in ${GCP_FALLBACK_ZONES}; do
      if [[ "${z}" != "${GCP_ZONE}" ]]; then
        ZONES_TO_TRY+=("${z}")
      fi
    done
    CREATED_ZONE=""
    for z in "${ZONES_TO_TRY[@]}"; do
      echo "Provisioning Spot ${MACHINE_TYPE} (${VM_NAME}) in ${z}..."
      CREATE_OUT=""
      if CREATE_OUT="$(gcloud compute instances create "${VM_NAME}" \
        --project="${GCP_PROJECT}" \
        --zone="${z}" \
        --machine-type="${MACHINE_TYPE}" \
        --provisioning-model=SPOT \
        --instance-termination-action=STOP \
        --maintenance-policy=TERMINATE \
        --boot-disk-size="${BOOT_DISK_SIZE}" \
        --boot-disk-type=pd-ssd \
        --image-family="${IMAGE_FAMILY}" \
        --image-project="${IMAGE_PROJECT}" \
        --scopes=storage-rw 2>&1)"; then
        echo "${CREATE_OUT}"
        CREATED_ZONE="${z}"
        mkdir -p "$(dirname "${ZONE_CACHE_FILE}")"
        echo "${CREATED_ZONE}" > "${ZONE_CACHE_FILE}"
        echo "Chosen zone: ${CREATED_ZONE}"
        break
      fi
      echo "${CREATE_OUT}" >&2
      if [[ "${CREATE_OUT}" != *"ZONE_RESOURCE_POOL_EXHAUSTED"* && "${CREATE_OUT}" != *"resource pool exhausted"* && "${CREATE_OUT}" != *"does not have enough resources"* ]]; then
        exit 1
      fi
      echo "Zone ${z} exhausted; trying next fallback zone..."
    done
    if [[ -z "${CREATED_ZONE}" ]]; then
      echo "ERROR: Spot ${MACHINE_TYPE} exhausted across all zones: ${ZONES_TO_TRY[*]}" >&2
      exit 1
    fi
    ;;

  upload-full)
    BUNDLE="${REPO_ROOT}/dist/dexgrasp_a100_bundle.zip"
    if [[ ! -f "${BUNDLE}" ]]; then
      echo "Bundle not found; run python scripts/pack_a100_bundle.py first."
      exit 1
    fi
    Z="$(_active_zone)"
    echo "Uploading ${BUNDLE} -> ${VM_NAME} (${Z}):~/dexgrasp_a100_bundle.zip ..."
    gcloud compute scp "${BUNDLE}" "${VM_NAME}:~/dexgrasp_a100_bundle.zip" \
      --project="${GCP_PROJECT}" --zone="${Z}"
    ;;

  upload-patch)
    PATCH="${REPO_ROOT}/dist/dexgrasp_code_patch.zip"
    if [[ ! -f "${PATCH}" ]]; then
      echo "Patch not found; run python scripts/pack_a100_bundle.py first."
      exit 1
    fi
    Z="$(_active_zone)"
    echo "Uploading ${PATCH} -> ${VM_NAME} (${Z}):~/dexgrasp_code_patch.zip ..."
    gcloud compute scp "${PATCH}" "${VM_NAME}:~/dexgrasp_code_patch.zip" \
      --project="${GCP_PROJECT}" --zone="${Z}"
    ;;

  setup)
    if [[ "${RUN_NAME}" == "patch" ]]; then
      _ssh "(command -v unzip >/dev/null || (sudo apt-get update -qq && sudo apt-get install -y -qq unzip tmux)) && unzip -o -q ~/dexgrasp_code_patch.zip scripts/a100_setup.sh -d ~/dexgrasp_a100 && bash ~/dexgrasp_a100/scripts/a100_setup.sh --patch ~/dexgrasp_code_patch.zip --gcs-uri ${GCS_PREFIX}"
    else
      _ssh "(command -v unzip >/dev/null || (sudo apt-get update -qq && sudo apt-get install -y -qq unzip tmux)) && unzip -o -q ~/dexgrasp_a100_bundle.zip scripts/a100_setup.sh -d ~/ && bash ~/scripts/a100_setup.sh --bundle ~/dexgrasp_a100_bundle.zip --gcs-uri ${GCS_PREFIX}"
    fi
    ;;

  run)
    echo "Launching stress sweep '${RUN_NAME}' on ${VM_NAME} (GCS=${GCS_PREFIX}, WORKERS=${WORKERS}, WORLDS=${WORLDS}, NO_SHUTDOWN=${NO_SHUTDOWN})..."
    if [[ "${NO_SHUTDOWN}" == "1" ]]; then
      _ssh "bash ~/dexgrasp_a100/scripts/a100_run_stress.sh --gcs-uri ${GCS_PREFIX} --run-name ${RUN_NAME} --workers ${WORKERS} --worlds ${WORLDS} --cpu-verify 150 --no-shutdown"
    else
      _ssh "bash ~/dexgrasp_a100/scripts/a100_run_stress.sh --gcs-uri ${GCS_PREFIX} --run-name ${RUN_NAME} --workers ${WORKERS} --worlds ${WORLDS} --cpu-verify 150 --shutdown-mins 95"
    fi
    ;;

  run-eggroll)
    EGG_GENS="${EGG_GENS:-180}"
    EGG_POP="${EGG_POP:-256}"
    EGG_WORLDS="${EGG_WORLDS:-64}"
    EGG_SLOTS="${EGG_SLOTS:-0}"
    EGG_GROUPS="${EGG_GROUPS:-0}"
    EGG_LR="${EGG_LR:-}"
    EGG_LR_END="${EGG_LR_END:-}"
    EGG_SIGMA="${EGG_SIGMA:-}"
    EGG_SIGMA_END="${EGG_SIGMA_END:-}"
    EGG_RESUME_INIT="${EGG_RESUME_INIT:-}"
    EGG_SKILL_WEIGHTS="${EGG_SKILL_WEIGHTS:-}"
    EGG_SHUTDOWN="${EGG_SHUTDOWN:-120}"
    echo "Launching M4 L4 EGGROLL '${RUN_NAME}' on ${VM_NAME} (GCS=${GCS_PREFIX}/eggroll, GENS=${EGG_GENS}, P=${EGG_POP}, W=${EGG_WORLDS}, G=${EGG_GROUPS}, SLOTS=${EGG_SLOTS}, LR=${EGG_LR:-default}, SIGMA=${EGG_SIGMA:-default}, RESUME=${EGG_RESUME_INIT:-default}, NO_SHUTDOWN=${NO_SHUTDOWN})..."
    EGG_CMD="bash ~/dexgrasp_a100/scripts/l4_run_eggroll.sh --gcs-uri '${GCS_PREFIX}/eggroll' --run-name '${RUN_NAME}' --generations '${EGG_GENS}' --pop-size '${EGG_POP}' --chunk-worlds '${EGG_WORLDS}' --max-gpu-slots '${EGG_SLOTS}' --n-groups '${EGG_GROUPS}'"
    if [[ -n "${EGG_SKILL_WEIGHTS}" ]]; then EGG_CMD="${EGG_CMD} --skill-weights '${EGG_SKILL_WEIGHTS}'"; fi
    if [[ -n "${EGG_LR}" ]]; then EGG_CMD="${EGG_CMD} --lr '${EGG_LR}'"; fi
    if [[ -n "${EGG_LR_END}" ]]; then EGG_CMD="${EGG_CMD} --lr-end '${EGG_LR_END}'"; fi
    if [[ -n "${EGG_SIGMA}" ]]; then EGG_CMD="${EGG_CMD} --sigma '${EGG_SIGMA}'"; fi
    if [[ -n "${EGG_SIGMA_END}" ]]; then EGG_CMD="${EGG_CMD} --sigma-end '${EGG_SIGMA_END}'"; fi
    if [[ -n "${EGG_RESUME_INIT}" ]]; then EGG_CMD="${EGG_CMD} --resume-init '${EGG_RESUME_INIT}'"; fi
    if [[ "${NO_SHUTDOWN}" == "1" ]]; then
      EGG_CMD="${EGG_CMD} --no-shutdown"
    else
      EGG_CMD="${EGG_CMD} --shutdown-mins '${EGG_SHUTDOWN}'"
    fi
    _ssh "${EGG_CMD}"
    ;;

  status)
    Z="$(_active_zone)"
    gcloud compute instances describe "${VM_NAME}" \
      --project="${GCP_PROJECT}" --zone="${Z}" \
      --format="value(status)"
    _ssh "tmux capture-pane -pt dex_stress | tail -n 25 || true"
    ;;

  status-eggroll)
    Z="$(_active_zone)"
    gcloud compute instances describe "${VM_NAME}" \
      --project="${GCP_PROJECT}" --zone="${Z}" \
      --format="value(status)"
    _ssh "tmux capture-pane -pt dex_eggroll | tail -n 35 || true; echo '--- GPU ---'; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader 2>/dev/null || true"
    ;;

  download)
    LOCAL_OUT="${REPO_ROOT}/evaluation/stress_runs/${RUN_NAME}"
    mkdir -p "${LOCAL_OUT}"
    echo "Syncing ${GCS_PREFIX}/${RUN_NAME} -> ${LOCAL_OUT} ..."
    gcloud storage rsync -r "${GCS_PREFIX}/${RUN_NAME}" "${LOCAL_OUT}"
    ;;

  download-eggroll)
    LOCAL_OUT="${REPO_ROOT}/checkpoints/eggroll_runs/${RUN_NAME}"
    mkdir -p "${LOCAL_OUT}"
    echo "Syncing ${GCS_PREFIX}/eggroll/${RUN_NAME} -> ${LOCAL_OUT} ..."
    gcloud storage rsync -r "${GCS_PREFIX}/eggroll/${RUN_NAME}" "${LOCAL_OUT}"
    ;;

  stop)
    Z="$(_active_zone)"
    gcloud compute instances stop "${VM_NAME}" \
      --project="${GCP_PROJECT}" --zone="${Z}"
    ;;

  start)
    Z="$(_active_zone)"
    gcloud compute instances start "${VM_NAME}" \
      --project="${GCP_PROJECT}" --zone="${Z}"
    ;;

  delete)
    Z="$(_active_zone)"
    gcloud compute instances delete "${VM_NAME}" \
      --project="${GCP_PROJECT}" --zone="${Z}"
    rm -f "${ZONE_CACHE_FILE}"
    ;;

  *)
    echo "Unknown subcommand: ${SUBCMD} (expected: create|upload-full|upload-patch|setup|run|run-eggroll|status|status-eggroll|download|download-eggroll|stop|start|delete)"
    exit 1
    ;;
esac
