#!/usr/bin/env bash
# Launch Qwen4-35B-A3B-BLACKFOLDX worker and/or sticky DP router on DGX Spark (GB10).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
RUN_DIR="${RUN_DIR:-/tmp/blackfold-qwen4}"

MODE="single"  # single | worker | router
MODEL_NAME="${MODEL_NAME:-Qwen4-35B-A3B-BLACKFOLDX}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4}"
DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2}"
DRAFT_BLOCK="${DRAFT_BLOCK:-8}"
MAX_CTX="${MAX_CTX:-32768}"
W4A16_DENSE="${W4A16_DENSE:-1}"

WORKER_BIND="${WORKER_BIND:-0.0.0.0}"
WORKER_PORT="${WORKER_PORT:-9120}"
ROUTER_BIND="${ROUTER_BIND:-0.0.0.0}"
ROUTER_PORT="${ROUTER_PORT:-8210}"
ROUTING="${ROUTING:-sticky}"
SPILLOVER_SLOTS="${SPILLOVER_SLOTS:-1}"
WORKERS=""  # comma-separated host:port list; defaults to 127.0.0.1:$WORKER_PORT

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --mode single|worker|router   What to launch locally (default: single)
  --model-name NAME             OpenAI served model ID (default: Qwen4-35B-A3B-BLACKFOLDX)
  --model-dir DIR               Path to Qwen4-35B-A3B-NVFP4 checkpoint
  --drafter-dir DIR             Path to RadixArk Qwen4-35B-A3B-Dflash2 checkpoint
  --draft-block N               DFlash2 block size, 0 disables (default: 8)
  --max-ctx N                   Max context length per slot (default: 32768)
  --no-w4a16-dense              Disable W4A16 dense quantization (use W8A16)
  --worker-bind IP              Worker bind host (default: 0.0.0.0)
  --worker-port PORT            Worker bf_transport port (default: 9120)
  --router-bind IP              Router HTTP bind host (default: 0.0.0.0)
  --router-port PORT            Router HTTP port (default: 8210)
  --routing sticky|least-loaded Router policy (default: sticky)
  --spillover-slots N           Spill to least-loaded worker at >=N slots (default: 1)
  --workers LIST                Comma-separated host:port worker list for router
  -h, --help                    Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --drafter-dir) DRAFTER_DIR="$2"; shift 2 ;;
    --draft-block) DRAFT_BLOCK="$2"; shift 2 ;;
    --max-ctx) MAX_CTX="$2"; shift 2 ;;
    --no-w4a16-dense) W4A16_DENSE=0; shift ;;
    --worker-bind) WORKER_BIND="$2"; shift 2 ;;
    --worker-port) WORKER_PORT="$2"; shift 2 ;;
    --router-bind) ROUTER_BIND="$2"; shift 2 ;;
    --router-port) ROUTER_PORT="$2"; shift 2 ;;
    --routing) ROUTING="$2"; shift 2 ;;
    --spillover-slots) SPILLOVER_SLOTS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

mkdir -p "$RUN_DIR"

if [[ "$MODE" == "single" || "$MODE" == "worker" ]]; then
  [[ -x "$BUILD_DIR/blackfold-worker" ]] || { echo "ERROR: $BUILD_DIR/blackfold-worker not built. Run install.sh first." >&2; exit 1; }
  [[ -d "$MODEL_DIR" ]] || { echo "ERROR: model dir not found: $MODEL_DIR" >&2; exit 1; }

  WORKER_ARGS=(
    --bind "$WORKER_BIND"
    --port "$WORKER_PORT"
    --model "$MODEL_DIR"
    --max-ctx "$MAX_CTX"
  )
  if [[ "$DRAFT_BLOCK" -gt 0 && -d "$DRAFTER_DIR" ]]; then
    WORKER_ARGS+=(--drafter "$DRAFTER_DIR" --draft-block "$DRAFT_BLOCK")
  fi
  if [[ "$W4A16_DENSE" -eq 1 ]]; then
    WORKER_ARGS+=(--w4a16-dense)
  fi

  echo "==> Starting blackfold-worker on $WORKER_BIND:$WORKER_PORT (log: $RUN_DIR/worker.log)"
  nohup "$BUILD_DIR/blackfold-worker" "${WORKER_ARGS[@]}" >"$RUN_DIR/worker.log" 2>&1 </dev/null &
  echo $! >"$RUN_DIR/worker.pid"

  echo "==> Waiting for worker to load weights (~15-20s cold)..."
  for _ in $(seq 1 90); do
    if grep -q "listening on" "$RUN_DIR/worker.log" 2>/dev/null; then
      grep "blackfold-worker ready" "$RUN_DIR/worker.log" || true
      break
    fi
    if ! kill -0 "$(cat "$RUN_DIR/worker.pid")" 2>/dev/null; then
      echo "ERROR: blackfold-worker exited prematurely:" >&2
      tail -n 30 "$RUN_DIR/worker.log" >&2
      exit 1
    fi
    sleep 1
  done
fi

if [[ "$MODE" == "single" || "$MODE" == "router" ]]; then
  [[ -x "$BUILD_DIR/blackfold-router" ]] || { echo "ERROR: $BUILD_DIR/blackfold-router not built. Run install.sh first." >&2; exit 1; }
  if [[ -z "$WORKERS" ]]; then
    WORKERS="127.0.0.1:$WORKER_PORT"
  fi

  ROUTER_ARGS=(
    --bind "$ROUTER_BIND"
    --port "$ROUTER_PORT"
    --model-name "$MODEL_NAME"
    --routing "$ROUTING"
    --spillover-slots "$SPILLOVER_SLOTS"
  )
  IFS=',' read -ra WLIST <<<"$WORKERS"
  for w in "${WLIST[@]}"; do
    [[ -n "$w" ]] && ROUTER_ARGS+=(--worker "$w")
  done

  echo "==> Starting blackfold-router on $ROUTER_BIND:$ROUTER_PORT (model: $MODEL_NAME, workers: $WORKERS)"
  nohup "$BUILD_DIR/blackfold-router" "${ROUTER_ARGS[@]}" >"$RUN_DIR/router.log" 2>&1 </dev/null &
  echo $! >"$RUN_DIR/router.pid"

  for _ in $(seq 1 20); do
    if curl -sf "http://127.0.0.1:$ROUTER_PORT/health" >/dev/null 2>&1; then
      echo "==> Router healthy:"
      curl -s "http://127.0.0.1:$ROUTER_PORT/v1/models"; echo ""
      curl -s "http://127.0.0.1:$ROUTER_PORT/metrics"; echo ""
      break
    fi
    sleep 1
  done
fi
