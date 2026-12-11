#!/usr/bin/env bash
# Launch Qwen4-35B-A3B-BLACKFOLDX worker and/or sticky DP router on DGX Spark (GB10).
# Exposes OpenAI (/v1/chat/completions, /v1/models, /tokenize) + native Anthropic (/v1/messages,
# /v1/messages/count_tokens) endpoints with Blackwell mxf4nvf4 prefill, Dual-SAM v2, RAM + NVMe
# .bfsnap prefix snapshots, 0-TV sampled speculative decoding, and native 27L ViT vision.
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
MAX_SLOTS="${MAX_SLOTS:-1}"
PREFILL_CHUNK="${PREFILL_CHUNK:-2048}"
W4A16_DENSE="${W4A16_DENSE:-1}"
MXF4_PREFILL="${MXF4_PREFILL:-1}"
FP8_KV="${FP8_KV:-0}"
LM_2PASS="${LM_2PASS:-0}"
DUAL_SAM="${DUAL_SAM:-1}"
DUAL_SAM_MIN_MATCH="${DUAL_SAM_MIN_MATCH:-8}"
DUAL_SAM_MAX_K="${DUAL_SAM_MAX_K:-64}"
PREFIX_CACHE="${PREFIX_CACHE:-1}"
SNAP_DIR="${SNAP_DIR:-$HOME/.cache/blackfold/bfsnap}"
SNAP_MIN_TOKENS="${SNAP_MIN_TOKENS:-1024}"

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
  --model-name NAME             Served OpenAI/Anthropic model ID (default: Qwen4-35B-A3B-BLACKFOLDX)
  --model-dir DIR               Path to Qwen4-35B-A3B-NVFP4 checkpoint
  --drafter-dir DIR             Path to RadixArk Qwen4-35B-A3B-Dflash2 checkpoint
  --draft-block N               DFlash2 block size, 0 disables (default: 8)
  --max-ctx N                   Max context length per slot (default: 32768; >65536 auto-enables FP8 KV)
  --max-slots N                 Concurrent continuous-batching slots per worker (default: 1 = DFlash2 graph; >1 = SessionPool)
  --prefill-chunk N             Tokens per prefill chunk (default: 2048; L2-optimal on GB10)
  --no-w4a16-dense              Disable W4A16 dense quantization (use W8A16)
  --no-mxf4-prefill             Disable Blackwell mxf4nvf4 W4A4 prefill + TC WY GDN
  --fp8-kv                      Enable FP8 E4M3 KV cache (~12.7 GiB @ 1M ctx)
  --lm-2pass                    Enable opt-in 1-bit sign-sketch Pass-1 + Top-512 refine lm_head
  --no-dual-sam                 Disable prompt-bounded Dual-SAM v2 suffix drafter
  --dual-sam-min-match N        Min suffix match length for Dual-SAM (default: 8)
  --dual-sam-max-k N            Max draft tokens per Dual-SAM step (default: 64, max: 160)
  --no-prefix-cache             Disable in-memory LRU prefix cache
  --snap-dir DIR                NVMe .bfsnap prefix snapshot directory (default: \$HOME/.cache/blackfold/bfsnap)
  --no-snap                     Disable persistent NVMe .bfsnap disk snapshots
  --snap-min-tokens N           Min prefix tokens before snapshotting (default: 1024)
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
    --max-slots) MAX_SLOTS="$2"; shift 2 ;;
    --prefill-chunk) PREFILL_CHUNK="$2"; shift 2 ;;
    --no-w4a16-dense) W4A16_DENSE=0; shift ;;
    --no-mxf4-prefill) MXF4_PREFILL=0; shift ;;
    --fp8-kv) FP8_KV=1; shift ;;
    --lm-2pass) LM_2PASS=1; shift ;;
    --no-dual-sam) DUAL_SAM=0; shift ;;
    --dual-sam-min-match) DUAL_SAM_MIN_MATCH="$2"; shift 2 ;;
    --dual-sam-max-k) DUAL_SAM_MAX_K="$2"; shift 2 ;;
    --no-prefix-cache) PREFIX_CACHE=0; shift ;;
    --snap-dir) SNAP_DIR="$2"; shift 2 ;;
    --no-snap) SNAP_DIR=""; shift ;;
    --snap-min-tokens) SNAP_MIN_TOKENS="$2"; shift 2 ;;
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
    --max-slots "$MAX_SLOTS"
    --prefill-chunk "$PREFILL_CHUNK"
  )
  if [[ "$DRAFT_BLOCK" -gt 0 && -d "$DRAFTER_DIR" ]]; then
    WORKER_ARGS+=(--drafter "$DRAFTER_DIR" --draft-block "$DRAFT_BLOCK")
  fi
  if [[ "$W4A16_DENSE" -eq 1 ]]; then
    WORKER_ARGS+=(--w4a16-dense)
  fi
  if [[ "$MXF4_PREFILL" -eq 0 ]]; then
    WORKER_ARGS+=(--no-mxf4-prefill)
  fi
  if [[ "$FP8_KV" -eq 1 ]]; then
    WORKER_ARGS+=(--fp8-kv)
  fi
  if [[ "$LM_2PASS" -eq 1 ]]; then
    WORKER_ARGS+=(--lm-2pass)
  fi
  if [[ "$DUAL_SAM" -eq 0 ]]; then
    WORKER_ARGS+=(--no-dual-sam)
  else
    WORKER_ARGS+=(--dual-sam-min-match "$DUAL_SAM_MIN_MATCH" --dual-sam-max-k "$DUAL_SAM_MAX_K")
  fi
  if [[ "$PREFIX_CACHE" -eq 0 ]]; then
    WORKER_ARGS+=(--no-prefix-cache)
  fi
  if [[ -n "$SNAP_DIR" ]]; then
    mkdir -p "$SNAP_DIR"
    WORKER_ARGS+=(--snap-dir "$SNAP_DIR" --snap-min-tokens "$SNAP_MIN_TOKENS")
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
      echo "==> Router healthy (OpenAI /v1/chat/completions + Anthropic /v1/messages):"
      curl -s "http://127.0.0.1:$ROUTER_PORT/v1/models"; echo ""
      curl -s "http://127.0.0.1:$ROUTER_PORT/metrics"; echo ""
      echo "==> Claude Code CLI quickstart:"
      echo "    ANTHROPIC_BASE_URL=http://127.0.0.1:$ROUTER_PORT ANTHROPIC_API_KEY=blackfold ANTHROPIC_MODEL=$MODEL_NAME claude"
      break
    fi
    sleep 1
  done
fi
