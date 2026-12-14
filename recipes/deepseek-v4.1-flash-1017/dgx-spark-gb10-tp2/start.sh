#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1017-BLACKFOLDX (TP=2 over dual-rail RoCEv2, optional DP=N router).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
PLATFORM_DIR="$REPO_ROOT/recipes/platform/dgx-spark-gb10"
RUN_DIR="${RUN_DIR:-/tmp/blackfold-dsv41}"

ROLE="rank0-router"  # rank0-router | rank0 | rank1 | router
MODEL_NAME="${MODEL_NAME:-DeepSeek-V4.1-Flash-1017-BLACKFOLDX}"
MODEL_DIR=""
CACHE_DIR=""
KIT_DIR=""
ENGRAM_DIR=""
TOKEN_MAP=""

TP_MASTER="127.0.0.1"
TP_PORT="29620"
RDMA_DEVICES="${RDMA_DEVICES:-rocep1s0f1,roceP2p1s0f1}"
POOL_CAP="${POOL_CAP:-1048576}"

WORKER_BIND="0.0.0.0"
WORKER_PORT="9120"
ROUTER_BIND="0.0.0.0"
ROUTER_PORT="8210"
WORKERS_LIST=""
ROUTING="sticky"
SPILLOVER_SLOTS="1"
CLEAN_CACHE=0

usage() {
  cat <<EOF
Usage: $(basename "$0") --role rank0-router|rank0|rank1|router [options]

Roles:
  rank0-router  Start TP Rank 0 worker + OpenAI HTTP/SSE router (default)
  rank0         Start TP Rank 0 worker only (e.g., secondary DP lane)
  rank1         Start TP Rank 1 follower only (pairs with Rank 0 over RoCEv2)
  router        Start OpenAI HTTP/SSE router only

Required for worker roles (rank0-router, rank0, rank1):
  --model-dir DIR       EXL3 checkpoint directory (tokenizer + config)
  --cache-dir DIR       Pre-sharded TP=2 rank cache directory (98.9 GiB/rank)
  --kit-dir DIR         SM121 kernel kit v0.6.0 directory
  --engram-dir DIR      DeepSeek Engram directory

Options:
  --token-map PATH      Optional token_map path
  --tp-master IP        Rank 0 fabric IP for TCP lockstep & IB QP exchange
  --tp-port PORT        Rank 0 TCP control port (default: 29620)
  --rdma DEVS           Comma-separated IB devices (default: rocep1s0f1,roceP2p1s0f1)
  --pool-cap N          KV cache token pool capacity (default: 32768)
  --worker-bind IP      Worker bind address (default: 0.0.0.0)
  --worker-port PORT    Worker bf_transport port (default: 9120)
  --router-bind IP      Router HTTP bind address (default: 0.0.0.0)
  --router-port PORT    Router HTTP port (default: 8210)
  --workers CSV         Comma-separated Rank-0 worker endpoints for DP=N
                        (default: 127.0.0.1:<worker-port>)
  --model-name ID       Served OpenAI model ID (default: DeepSeek-V4.1-Flash-1017-BLACKFOLDX)
  --routing MODE        sticky | least-loaded (default: sticky)
  --spillover-slots N   Sticky spillover threshold (default: 1)
  --clean               Run sudo gb10-tune.sh --clean before loading weights
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --role) ROLE="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --kit-dir) KIT_DIR="$2"; shift 2 ;;
    --engram-dir) ENGRAM_DIR="$2"; shift 2 ;;
    --token-map) TOKEN_MAP="$2"; shift 2 ;;
    --tp-master) TP_MASTER="$2"; shift 2 ;;
    --tp-port) TP_PORT="$2"; shift 2 ;;
    --rdma) RDMA_DEVICES="$2"; shift 2 ;;
    --pool-cap) POOL_CAP="$2"; shift 2 ;;
    --worker-bind) WORKER_BIND="$2"; shift 2 ;;
    --worker-port) WORKER_PORT="$2"; shift 2 ;;
    --router-bind) ROUTER_BIND="$2"; shift 2 ;;
    --router-port) ROUTER_PORT="$2"; shift 2 ;;
    --workers) WORKERS_LIST="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --routing) ROUTING="$2"; shift 2 ;;
    --spillover-slots) SPILLOVER_SLOTS="$2"; shift 2 ;;
    --clean) CLEAN_CACHE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

mkdir -p "$RUN_DIR"

if [[ "$ROLE" != "router" ]]; then
  [[ -x "$BUILD_DIR/blackfold-worker" ]] || { echo "ERROR: $BUILD_DIR/blackfold-worker not built. Run install.sh first." >&2; exit 1; }
  for req in MODEL_DIR CACHE_DIR KIT_DIR ENGRAM_DIR; do
    if [[ -z "${!req}" ]]; then
      echo "ERROR: --${req,,} is required for role $ROLE" | tr '_' '-' >&2
      exit 1
    fi
  done

  if [[ -x "$PLATFORM_DIR/gb10-check.sh" ]]; then
    echo "==> Running GB10 UMA preflight check"
    "$PLATFORM_DIR/gb10-check.sh" || true
  fi

  if [[ "$CLEAN_CACHE" -eq 1 && -x "$PLATFORM_DIR/gb10-tune.sh" ]]; then
    echo "==> Dropping page cache and compacting UMA memory"
    sudo "$PLATFORM_DIR/gb10-tune.sh" --clean
  fi

  TP_RANK=0
  [[ "$ROLE" == "rank1" ]] && TP_RANK=1

  WORKER_ARGS=(
    --arch dsv41
    --bind "$WORKER_BIND"
    --port "$WORKER_PORT"
    --model "$MODEL_DIR"
    --cache-dir "$CACHE_DIR"
    --kit-dir "$KIT_DIR"
    --engram-dir "$ENGRAM_DIR"
    --tp-rank "$TP_RANK"
    --tp-world 2
    --tp-master "$TP_MASTER"
    --tp-port "$TP_PORT"
    --rdma "$RDMA_DEVICES"
    --pool-cap "$POOL_CAP"
  )
  [[ -n "$TOKEN_MAP" ]] && WORKER_ARGS+=(--token-map "$TOKEN_MAP")

  echo "==> Starting blackfold-worker (arch=dsv41, tp_rank=$TP_RANK, rdma=$RDMA_DEVICES)"
  nohup "$BUILD_DIR/blackfold-worker" "${WORKER_ARGS[@]}" \
    >"$RUN_DIR/worker-rank${TP_RANK}.log" 2>&1 &
  echo $! >"$RUN_DIR/worker.pid"
  echo "    PID $(cat "$RUN_DIR/worker.pid"), log: $RUN_DIR/worker-rank${TP_RANK}.log"
fi

if [[ "$ROLE" == "rank0-router" || "$ROLE" == "router" ]]; then
  [[ -x "$BUILD_DIR/blackfold-router" ]] || { echo "ERROR: $BUILD_DIR/blackfold-router not built. Run install.sh first." >&2; exit 1; }
  [[ -z "$WORKERS_LIST" ]] && WORKERS_LIST="127.0.0.1:$WORKER_PORT"

  ROUTER_ARGS=(
    --bind "$ROUTER_BIND"
    --port "$ROUTER_PORT"
    --model-name "$MODEL_NAME"
    --chat-template deepseek
    --routing "$ROUTING"
    --spillover-slots "$SPILLOVER_SLOTS"
  )
  IFS=',' read -ra W_ARR <<< "$WORKERS_LIST"
  for w in "${W_ARR[@]}"; do
    ROUTER_ARGS+=(--worker "$w")
  done

  echo "==> Starting blackfold-router ($MODEL_NAME on $ROUTER_BIND:$ROUTER_PORT -> $WORKERS_LIST)"
  nohup "$BUILD_DIR/blackfold-router" "${ROUTER_ARGS[@]}" \
    >"$RUN_DIR/router.log" 2>&1 &
  echo $! >"$RUN_DIR/router.pid"
  echo "    PID $(cat "$RUN_DIR/router.pid"), log: $RUN_DIR/router.log"

  echo "==> Waiting for router HTTP health on http://127.0.0.1:$ROUTER_PORT/health"
  for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:$ROUTER_PORT/health" >/dev/null 2>&1; then
      echo "Router is up. Note: TP=2 Rank 0+1 cold load takes ~35 s before worker heartbeat turns healthy."
      exit 0
    fi
    sleep 1
  done
  echo "WARNING: router did not respond within 30s; inspect $RUN_DIR/router.log" >&2
fi
