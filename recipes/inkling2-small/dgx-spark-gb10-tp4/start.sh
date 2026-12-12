#!/usr/bin/env bash
set -euo pipefail

BIN_DIR="${BIN_DIR:-/home/user1/blackfold-ink2/build}"
MODEL_DIR="${MODEL_DIR:-/mnt/nasmodels/Testing/thinkingmachines/Inkling-2-Small}"
RANK="${RANK:?set RANK=0..WORLD-1}"
WORLD="${WORLD:-4}"
MASTER_IP="${MASTER_IP:-10.100.1.5}"
TP_PORT="${TP_PORT:-29630}"
RDMA_DEV="${RDMA_DEV:-rocep1s0f1}"
MAX_CTX="${MAX_CTX:-131072}"
PREFILL_CHUNK="${PREFILL_CHUNK:-192}"
WORKER_PORT="${WORKER_PORT:-9130}"
ROUTER_PORT="${ROUTER_PORT:-8225}"
MODEL_NAME="${MODEL_NAME:-Inkling-2-Small-BLACKFOLDX}"

if [[ "${RANK}" == "0" ]]; then
  "${BIN_DIR}/blackfold-worker" \
    --arch inkling2 \
    --bind 0.0.0.0 \
    --port "${WORKER_PORT}" \
    --tp-rank 0 \
    --tp-world "${WORLD}" \
    --tp-master "${MASTER_IP}" \
    --tp-port "${TP_PORT}" \
    --rdma "${RDMA_DEV}" \
    --model "${MODEL_DIR}" \
    --max-ctx "${MAX_CTX}" \
    --prefill-chunk "${PREFILL_CHUNK}" &
  WORKER_PID=$!
  trap 'kill "${WORKER_PID}" 2>/dev/null || true' EXIT

  exec "${BIN_DIR}/blackfold-router" \
    --bind 0.0.0.0 \
    --port "${ROUTER_PORT}" \
    --model-name "${MODEL_NAME}" \
    --chat-template inkling2 \
    --worker "127.0.0.1:${WORKER_PORT}"
else
  exec "${BIN_DIR}/blackfold-worker" \
    --arch inkling2 \
    --bind 0.0.0.0 \
    --port "${WORKER_PORT}" \
    --tp-rank "${RANK}" \
    --tp-world "${WORLD}" \
    --tp-master "${MASTER_IP}" \
    --tp-port "${TP_PORT}" \
    --rdma "${RDMA_DEV}" \
    --model "${MODEL_DIR}" \
    --max-ctx "${MAX_CTX}" \
    --prefill-chunk "${PREFILL_CHUNK}"
fi
