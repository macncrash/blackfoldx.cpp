#!/usr/bin/env bash
# Start Qwen4-35B-A3B on Intel Arc Pro B65 (best lossless W8A16/MXFP8 + NVFP4 MoE + host PLE recipe).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

BIN_DIR="${BIN_DIR:-$REPO_ROOT/build-xpu}"
KERNELS_DIR="${BLACKFOLD_XPU_KERNELS:-$REPO_ROOT/backends/xpu/kernels}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to Qwen4-35B-A3B-BLACKFOLDX or Qwen4-35B-A3B-NVFP4}"
MODEL_NAME="${MODEL_NAME:-Qwen4-35B-A3B-BLACKFOLDX}"
WORKER_BIND="${WORKER_BIND:-127.0.0.1}"
WORKER_PORT="${WORKER_PORT:-9130}"
ROUTER_BIND="${ROUTER_BIND:-0.0.0.0}"
ROUTER_PORT="${ROUTER_PORT:-8890}"
MAX_CTX="${MAX_CTX:-32768}"
PLE_MODE="${BLACKFOLD_XPU_PLE:-auto}"
UPLOAD_THREADS="${BLACKFOLD_XPU_UPLOAD_THREADS:-1}"
RUN_DIR="${RUN_DIR:-/tmp/blackfold-b65}"

mkdir -p "$RUN_DIR"

echo "==> Starting blackfold-worker (XPU, lossless W8A16/MXFP8, PLE=$PLE_MODE) on $WORKER_BIND:$WORKER_PORT"
BLACKFOLD_XPU_KERNELS="$KERNELS_DIR" \
BLACKFOLD_XPU_PLE="$PLE_MODE" \
BLACKFOLD_XPU_UPLOAD_THREADS="$UPLOAD_THREADS" \
nohup "$BIN_DIR/blackfold-worker" \
  --bind "$WORKER_BIND" \
  --port "$WORKER_PORT" \
  --model "$MODEL_DIR" \
  --max-ctx "$MAX_CTX" \
  >"$RUN_DIR/worker.log" 2>&1 &
echo $! >"$RUN_DIR/worker.pid"

echo "==> Starting blackfold-router on $ROUTER_BIND:$ROUTER_PORT (model=$MODEL_NAME)"
nohup "$BIN_DIR/blackfold-router" \
  --bind "$ROUTER_BIND" \
  --port "$ROUTER_PORT" \
  --model-name "$MODEL_NAME" \
  --worker "$WORKER_BIND:$WORKER_PORT" \
  --routing sticky \
  >"$RUN_DIR/router.log" 2>&1 &
echo $! >"$RUN_DIR/router.pid"

echo "==> Waiting for worker to finish loading and pass health check (logs: $RUN_DIR/worker.log)"
for _ in $(seq 1 360); do
  if ! kill -0 "$(cat "$RUN_DIR/worker.pid")" 2>/dev/null; then
    echo "ERROR: worker exited early. Last 40 lines of $RUN_DIR/worker.log:" >&2
    tail -n 40 "$RUN_DIR/worker.log" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:$ROUTER_PORT/metrics" | grep -q '"healthy":true'; then
    echo "==> Ready: http://$ROUTER_BIND:$ROUTER_PORT/v1/chat/completions (model=$MODEL_NAME)"
    curl -s "http://127.0.0.1:$ROUTER_PORT/metrics"
    echo ""
    exit 0
  fi
  sleep 2
done

echo "ERROR: timed out waiting for worker health check" >&2
tail -n 40 "$RUN_DIR/worker.log" >&2
exit 1
