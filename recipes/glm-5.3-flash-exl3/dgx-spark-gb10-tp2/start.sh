#!/usr/bin/env bash
set -euo pipefail

# Launch GLM-5.3-Flash-EXL3-BLACKFOLDX TP=2 (2M ctx, FP8 MLA KV, Q4 DFlash2) on 2x DGX Spark GB10.
# Usage:
#   On Rank 0 (master):   RANK=0 ./start.sh
#   On Rank 1 (follower): RANK=1 ./start.sh
#   Router (on Rank 0):   ROLE=router ./start.sh

BUILD_DIR="${BUILD_DIR:-/home/user1/blackfold-glm5/build}"
MODEL_DIR="${MODEL_DIR:-/home/user1/.cache/huggingface/hub/models--Mia-AiLab--GLM-5.3-Flash-EXL3-TR3-4bpw/snapshots/25a44fdbf16862a46b7cc9921142c6c81350af2f}"
DRAFTER_DIR="${DRAFTER_DIR:-/home/user1/.cache/huggingface/hub/models--incoai--GLM-5.3-Flash-DFlash2/snapshots/bf582e4eacc1810f76656d1811693ff6c6737d2a}"
TP_MASTER="${TP_MASTER:-10.100.1.3}"
TP_PORT="${TP_PORT:-29640}"
RDMA_DEV="${RDMA_DEV:-rocep1s0f1}"
MAX_CTX="${MAX_CTX:-2097152}"
PREFILL_CHUNK="${PREFILL_CHUNK:-1024}"
WORKER_PORT="${WORKER_PORT:-9150}"
ROUTER_PORT="${ROUTER_PORT:-8889}"
MODEL_NAME="${MODEL_NAME:-GLM-5.3-Flash-EXL3-BLACKFOLDX}"

if [[ "${ROLE:-worker}" == "router" ]]; then
  exec "${BUILD_DIR}/blackfold-router" \
    --bind 0.0.0.0 --port "${ROUTER_PORT}" \
    --model-name "${MODEL_NAME}" \
    --chat-template glm5 \
    --worker "127.0.0.1:${WORKER_PORT}"
fi

RANK="${RANK:-0}"
if [[ "${RANK}" == "0" ]]; then
  exec "${BUILD_DIR}/blackfold-worker" \
    --arch glm5 --bind 127.0.0.1 --port "${WORKER_PORT}" \
    --model "${MODEL_DIR}" \
    --drafter "${DRAFTER_DIR}" \
    --max-ctx "${MAX_CTX}" --prefill-chunk "${PREFILL_CHUNK}" --fp8-kv \
    --tp-rank 0 --tp-world 2 --tp-master "${TP_MASTER}" --tp-port "${TP_PORT}" --rdma "${RDMA_DEV}"
else
  exec "${BUILD_DIR}/blackfold-worker" \
    --arch glm5 \
    --model "${MODEL_DIR}" \
    --drafter "${DRAFTER_DIR}" \
    --max-ctx "${MAX_CTX}" --prefill-chunk "${PREFILL_CHUNK}" --fp8-kv \
    --tp-rank "${RANK}" --tp-world 2 --tp-master "${TP_MASTER}" --tp-port "${TP_PORT}" --rdma "${RDMA_DEV}"
fi
