#!/bin/sh
# Launch Qwen4-35B-A3B-BLACKFOLDX on Godbox (FreeBSD 16, 3x RTX PRO 6000 Blackwell Max-Q)
# Architecture: 100% native FreeBSD blackfold-router + Linuxulator SM120a CUDA 13 blackfold-worker(s).
#
# Usage:
#   ./launch-blackfold-dp.sh --dp 3 --max-slots 4 --port 8210
#   ./launch-blackfold-dp.sh --dp 1 --max-slots 1 --port 8210
#   ./launch-blackfold-dp.sh --stop

set -eu

DP=3
MAX_SLOTS=4
ROUTER_PORT=8210
ROUTER_BIND="127.0.0.1"
MAX_CTX=32768
PREFILL_CHUNK=2048
READY_TIMEOUT=180
MAX_POWER_W=300
MODEL_DIR="/data/models/Qwen4-35B-A3B-BLACKFOLDX"
MODEL_NAME=""
DRAFTER_DIR="/data/models/RadixArk--Qwen4-35B-A3B-Dflash2"
SNAP_ROOT="/data/cache/blackfold/bfsnap"
LOG_DIR="/data/logs/blackfold"
RUN_DIR="/var/run/godbox"
BASE_WORKER_PORT=9120
ACTION="start"

need_arg() {
  if [ "$1" -lt 2 ]; then
    echo "ERROR: option $2 requires a value" >&2
    exit 2
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dp) need_arg $# "$1"; DP="$2"; shift 2 ;;
    --max-slots) need_arg $# "$1"; MAX_SLOTS="$2"; shift 2 ;;
    --port) need_arg $# "$1"; ROUTER_PORT="$2"; shift 2 ;;
    --bind) need_arg $# "$1"; ROUTER_BIND="$2"; shift 2 ;;
    --max-ctx) need_arg $# "$1"; MAX_CTX="$2"; shift 2 ;;
    --timeout) need_arg $# "$1"; READY_TIMEOUT="$2"; shift 2 ;;
    --model) need_arg $# "$1"; MODEL_DIR="$2"; shift 2 ;;
    --model-name) need_arg $# "$1"; MODEL_NAME="$2"; shift 2 ;;
    --drafter) need_arg $# "$1"; DRAFTER_DIR="$2"; shift 2 ;;
    --stop) ACTION="stop"; shift ;;
    -h|--help)
      echo "usage: $0 [--dp 1|2|3] [--max-slots 1|4] [--port 8210] [--bind 127.0.0.1] [--max-ctx 32768] [--timeout 180] [--stop]"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$MODEL_NAME" ]; then
  MODEL_NAME="$(basename "$MODEL_DIR")"
fi

mkdir -p "$RUN_DIR"

# Serialize GPU stack operations via FreeBSD lockf (-k keeps lockfile to prevent unlink race)
if [ -z "${GODBOX_GPU_LOCKED:-}" ] && command -v lockf >/dev/null 2>&1; then
  export GODBOX_GPU_LOCKED=1
  if [ "$ACTION" = "stop" ]; then
    exec lockf -k -t 0 "$RUN_DIR/gpu.lock" /bin/sh "$0" --stop
  else
    exec lockf -k -t 0 "$RUN_DIR/gpu.lock" /bin/sh "$0" \
      --dp "$DP" --max-slots "$MAX_SLOTS" --port "$ROUTER_PORT" --bind "$ROUTER_BIND" \
      --max-ctx "$MAX_CTX" --timeout "$READY_TIMEOUT" \
      --model "$MODEL_DIR" --model-name "$MODEL_NAME" --drafter "$DRAFTER_DIR"
  fi
fi

kill_pidfile_wait() {
  pidfile="$1"
  pattern="$2"
  [ -f "$pidfile" ] || return 0
  pid="$(cat "$pidfile" 2>/dev/null || true)"
  if [ -z "$pid" ]; then
    rm -f "$pidfile"
    return 0
  fi
  # Verify PID matches expected process (-ww avoids FreeBSD 80-col truncation) before signalling
  if ! ps -ww -p "$pid" -o args= 2>/dev/null | grep -q "$pattern"; then
    rm -f "$pidfile"
    return 0
  fi
  pkill -P "$pid" 2>/dev/null || true
  kill "$pid" 2>/dev/null || true
  w=0
  while [ "$w" -lt 15 ]; do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$pidfile"
      return 0
    fi
    sleep 1
    w=$((w + 1))
  done
  pkill -9 -P "$pid" 2>/dev/null || true
  kill -9 "$pid" 2>/dev/null || true
  rm -f "$pidfile"
}

stop_all() {
  kill_pidfile_wait "$RUN_DIR/blackfold-router.pid" "blackfold-router"
  for f in "$RUN_DIR"/blackfold-worker-*.pid; do
    [ -f "$f" ] || continue
    kill_pidfile_wait "$f" "blackfold-worker"
  done
  # Also stop any competing TensorFold TP=3 ranks holding GPUs
  for f in "$RUN_DIR"/tp3-rank-*.pid; do
    [ -f "$f" ] || continue
    kill_pidfile_wait "$f" "tensorfold"
  done
}

if [ "$ACTION" = "stop" ]; then
  stop_all
  echo "Stopped blackfold router and workers."
  exit 0
fi

case "$DP" in
  1|2|3) ;;
  *) echo "ERROR: --dp must be 1, 2, or 3 (got $DP)" >&2; exit 2 ;;
esac

# Fail-closed safety guard: verify all GPU power limits are numeric and <= MAX_POWER_W
if ! command -v curl >/dev/null 2>&1; then
  echo "ERROR: curl is required for health probing" >&2
  exit 1
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  pl_count=0
  for pl in $(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null); do
    pl_int="${pl%%.*}"
    case "$pl_int" in
      ''|*[!0-9]*)
        echo "ERROR: unreadable GPU power limit '$pl' (fail-closed PSU guard)" >&2
        exit 1 ;;
    esac
    if [ "$pl_int" -gt "$MAX_POWER_W" ]; then
      echo "ERROR: GPU power limit ${pl}W exceeds ${MAX_POWER_W}W PSU safety cap! Run: sudo service godbox_gpu_power start" >&2
      exit 1
    fi
    pl_count=$((pl_count + 1))
  done
  if [ "$pl_count" -lt "$DP" ]; then
    echo "ERROR: detected $pl_count GPU(s), need $DP" >&2
    exit 1
  fi
fi

mkdir -p "$LOG_DIR" "$SNAP_ROOT"
stop_all

WORKER_ARGS=""
i=0
while [ "$i" -lt "$DP" ]; do
  WPORT=$((BASE_WORKER_PORT + i))
  mkdir -p "$SNAP_ROOT/w$i"
  LOGF="$LOG_DIR/worker-$i.log"
  [ -f "$LOGF" ] && mv -f "$LOGF" "$LOGF.prev"
  nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$i" \
    /data/opt/blackfold/run-cuda.sh /data/opt/blackfold/bin/blackfold-worker \
    --bind 127.0.0.1 --port "$WPORT" \
    --model "$MODEL_DIR" \
    --drafter "$DRAFTER_DIR" \
    --w4a16-dense --draft-block 8 \
    --max-ctx "$MAX_CTX" --prefill-chunk "$PREFILL_CHUNK" \
    --max-slots "$MAX_SLOTS" --snap-dir "$SNAP_ROOT/w$i" \
    > "$LOGF" 2>&1 < /dev/null &
  echo $! > "$RUN_DIR/blackfold-worker-$i.pid"
  WORKER_ARGS="$WORKER_ARGS --worker 127.0.0.1:$WPORT"
  i=$((i + 1))
done

echo "Waiting up to ${READY_TIMEOUT}s for $DP blackfold-worker(s) to load $MODEL_NAME..."
sec=0
ready=0
while [ "$sec" -lt "$READY_TIMEOUT" ]; do
  ready=0
  i=0
  while [ "$i" -lt "$DP" ]; do
    wpid="$(cat "$RUN_DIR/blackfold-worker-$i.pid" 2>/dev/null || true)"
    if [ -z "$wpid" ] || ! kill -0 "$wpid" 2>/dev/null; then
      echo "ERROR: worker-$i exited prematurely! Last log lines:" >&2
      tail -n 20 "$LOG_DIR/worker-$i.log" >&2 || true
      stop_all
      exit 1
    fi
    if grep -q "blackfold-worker .* listening on " "$LOG_DIR/worker-$i.log" 2>/dev/null; then
      ready=$((ready + 1))
    fi
    i=$((i + 1))
  done
  if [ "$ready" -eq "$DP" ]; then
    break
  fi
  sleep 1
  sec=$((sec + 1))
done

if [ "$ready" -ne "$DP" ]; then
  echo "ERROR: only $ready/$DP workers ready after ${READY_TIMEOUT}s; check $LOG_DIR/worker-*.log" >&2
  stop_all
  exit 1
fi

ROUTING_FLAGS=""
if [ "$DP" -gt 1 ]; then
  ROUTING_FLAGS="--routing sticky --spillover-slots 1"
fi

RLOG="$LOG_DIR/router.log"
[ -f "$RLOG" ] && mv -f "$RLOG" "$RLOG.prev"

# shellcheck disable=SC2086
nohup /data/opt/blackfold/blackfold-router \
  --bind "$ROUTER_BIND" --port "$ROUTER_PORT" \
  --model-name "$MODEL_NAME" \
  $WORKER_ARGS $ROUTING_FLAGS \
  > "$RLOG" 2>&1 < /dev/null &
RPID=$!
echo "$RPID" > "$RUN_DIR/blackfold-router.pid"

# Verify router process is alive and responds on /health
PROBE_HOST="$ROUTER_BIND"
case "$PROBE_HOST" in
  0.0.0.0|::|"*") PROBE_HOST="127.0.0.1" ;;
esac
ok=0
for _ in 1 2 3 4 5 6 7 8 9 10; do
  if ! kill -0 "$RPID" 2>/dev/null; then
    echo "ERROR: blackfold-router exited prematurely:" >&2
    cat "$RLOG" >&2 || true
    stop_all
    exit 1
  fi
  if curl -sf "http://$PROBE_HOST:$ROUTER_PORT/health" >/dev/null 2>&1 || \
     curl -sf "http://$PROBE_HOST:$ROUTER_PORT/v1/models" >/dev/null 2>&1; then
    ok=1
    break
  fi
  sleep 0.5
done

if [ "$ok" -ne 1 ]; then
  echo "ERROR: blackfold-router failed health probe on http://$ROUTER_BIND:$ROUTER_PORT" >&2
  cat "$RLOG" >&2 || true
  stop_all
  exit 1
fi

echo "Native FreeBSD blackfold-router UP on http://$ROUTER_BIND:$ROUTER_PORT (DP=$DP, max_slots=$MAX_SLOTS)"
cat "$RLOG"
