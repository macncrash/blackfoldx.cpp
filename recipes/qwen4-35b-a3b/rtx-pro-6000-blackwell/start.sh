#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

BIN_DIR="${BIN_DIR:-${REPO_ROOT}/build-cuda}"
RUN_WRAPPER="${RUN_WRAPPER:-}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to Qwen4-35B-A3B-BLACKFOLDX checkpoint path}"
DRAFTER_DIR="${DRAFTER_DIR:-}"
MODEL_NAME="${MODEL_NAME:-Qwen4-35B-A3B-BLACKFOLDX}"
GPUS="${GPUS:-0,1,2}"
BASE_WORKER_PORT="${BASE_WORKER_PORT:-9120}"
WORKER_BIND="${WORKER_BIND:-127.0.0.1}"
ROUTER_BIND="${ROUTER_BIND:-127.0.0.1}"
ROUTER_PORT="${ROUTER_PORT:-8210}"
MAX_CTX="${MAX_CTX:-262144}"
MAX_SLOTS="${MAX_SLOTS:-16}"
MAX_QUEUED="${MAX_QUEUED:-2048}"
FP8_KV="${FP8_KV:-1}"
DRAFT_BLOCK="${DRAFT_BLOCK:-8}"
ROUTING="${ROUTING:-least-loaded}"
SPILLOVER_SLOTS="${SPILLOVER_SLOTS:-0}"
LOG_DIR="${LOG_DIR:-/tmp/blackfold-pro6000}"
PID_DIR="${PID_DIR:-/tmp/blackfold-pro6000/pids}"

mkdir -p "${LOG_DIR}" "${PID_DIR}"

run_bin() {
  if [[ -n "${RUN_WRAPPER}" ]]; then
    "${RUN_WRAPPER}" "$@"
  else
    "$@"
  fi
}

IFS=',' read -r -a GPU_LIST <<< "${GPUS}"
WORKER_ARGS=()

for idx in "${!GPU_LIST[@]}"; do
  gpu="${GPU_LIST[$idx]}"
  port=$((BASE_WORKER_PORT + idx))
  log="${LOG_DIR}/worker-gpu${gpu}.log"
  pidf="${PID_DIR}/worker-gpu${gpu}.pid"

  cmd=("${BIN_DIR}/blackfold-worker"
    --bind "${WORKER_BIND}"
    --port "${port}"
    --model "${MODEL_DIR}"
    --w4a16-dense
    --max-ctx "${MAX_CTX}"
    --max-slots "${MAX_SLOTS}"
    --max-queued "${MAX_QUEUED}"
  )
  if [[ "${FP8_KV}" != "0" ]]; then
    cmd+=(--fp8-kv)
  fi
  if [[ -n "${DRAFTER_DIR}" ]]; then
    cmd+=(--drafter "${DRAFTER_DIR}" --draft-block "${DRAFT_BLOCK}")
  fi

  echo "[blackfold] starting worker GPU=${gpu} on ${WORKER_BIND}:${port} (max_slots=${MAX_SLOTS})"
  CUDA_VISIBLE_DEVICES="${gpu}" nohup $([[ -n "${RUN_WRAPPER}" ]] && echo "${RUN_WRAPPER}") "${cmd[@]}" \
    > "${log}" 2>&1 < /dev/null &
  echo $! > "${pidf}"
  WORKER_ARGS+=(--worker "${WORKER_BIND}:${port}")
done

echo "[blackfold] waiting for ${#GPU_LIST[@]} workers to become ready..."
for i in $(seq 1 90); do
  ready=0
  for gpu in "${GPU_LIST[@]}"; do
    if grep -q "listening on " "${LOG_DIR}/worker-gpu${gpu}.log" 2>/dev/null; then
      ready=$((ready + 1))
    fi
  done
  if [[ "${ready}" -eq "${#GPU_LIST[@]}" ]]; then
    break
  fi
  sleep 1
done

router_cmd=("${BIN_DIR}/blackfold-router"
  --bind "${ROUTER_BIND}"
  --port "${ROUTER_PORT}"
  --model-name "${MODEL_NAME}"
  --routing "${ROUTING}"
  "${WORKER_ARGS[@]}"
)
if [[ "${ROUTING}" == "sticky" && "${SPILLOVER_SLOTS}" -gt 0 ]]; then
  router_cmd+=(--spillover-slots "${SPILLOVER_SLOTS}")
fi

echo "[blackfold] starting router on ${ROUTER_BIND}:${ROUTER_PORT} (${ROUTING}, ${#GPU_LIST[@]} workers)"
nohup $([[ -n "${RUN_WRAPPER}" ]] && echo "${RUN_WRAPPER}") "${router_cmd[@]}" \
  > "${LOG_DIR}/router.log" 2>&1 < /dev/null &
echo $! > "${PID_DIR}/router.pid"

sleep 2
curl -fsS "http://${ROUTER_BIND}:${ROUTER_PORT}/metrics"
echo ""
