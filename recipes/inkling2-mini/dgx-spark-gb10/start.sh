#!/usr/bin/env bash
set -euo pipefail

BIN_DIR="${BIN_DIR:-/home/user1/blackfold.cpp/build-cuda}"
MODEL_DIR="${MODEL_DIR:-/home/user1/models/Inkling-2-Mini}"
MAX_CTX="${MAX_CTX:-1048576}"
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
DRAFT_BLOCK="${DRAFT_BLOCK:-5}"
WORKER_PORT="${WORKER_PORT:-9120}"
ROUTER_PORT="${ROUTER_PORT:-8210}"
MODEL_NAME="${MODEL_NAME:-Inkling-2-Mini-BLACKFOLDX}"

"${BIN_DIR}/blackfold-worker" \
  --arch inkling2 \
  --bind 127.0.0.1 \
  --port "${WORKER_PORT}" \
  --model "${MODEL_DIR}" \
  --max-ctx "${MAX_CTX}" \
  --prefill-chunk "${PREFILL_CHUNK}" \
  --draft-block "${DRAFT_BLOCK}" &
WORKER_PID=$!

trap 'kill "${WORKER_PID}" 2>/dev/null || true' EXIT

exec "${BIN_DIR}/blackfold-router" \
  --bind 0.0.0.0 \
  --port "${ROUTER_PORT}" \
  --model-name "${MODEL_NAME}" \
  --chat-template inkling2 \
  --worker "127.0.0.1:${WORKER_PORT}"
