#!/bin/sh
# Inkling-2-Small-NF3-BLACKFOLDX on 3x NVIDIA RTX PRO 6000 Blackwell Max-Q (EP=3 + BF16 Vision)
# Transport: Single-host PCIe P2P via dynamic NCCL 2.32.7 (--use-nccl)
# Quantization: L0 & L47 NVFP4 (4.50 bpw), L1..46 BF_NF3_G32 (3.25 bpw), BF16 Vision (0.61 GiB)

set -eu

MODEL_DIR="${MODEL_DIR:-/data/models/Inkling-2-Small-NF3-BLACKFOLDX}"
MODEL_NAME="${MODEL_NAME:-Inkling-2-Small-NF3-BLACKFOLDX}"
BIN_DIR="${BIN_DIR:-/data/opt/blackfold/bin-inkling2}"
RUN_CUDA="${RUN_CUDA:-/data/opt/blackfold/run-cuda.sh}"
NCCL_LIB="${BF_NCCL_LIB:-/data/opt/libnccl.so.2}"
ROUTER_BIND="${ROUTER_BIND:-127.0.0.1}"
ROUTER_PORT="${ROUTER_PORT:-8210}"
WORKER_PORT="${WORKER_PORT:-9130}"
TP_PORT="${TP_PORT:-29630}"
MAX_CTX="${MAX_CTX:-262144}"
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
EXTRA_ARGS="${EXTRA_ARGS:---q8-attn}"
LOG_DIR="${LOG_DIR:-/data/logs/inkling2-ep3}"

mkdir -p "$LOG_DIR"

exec_bin() {
  if [ -n "$RUN_CUDA" ] && [ -x "$RUN_CUDA" ]; then
    "$RUN_CUDA" "$@"
  else
    "$@"
  fi
}

for r in 0 1 2; do
  PORT_ARGS=""
  if [ "$r" -eq 0 ]; then
    PORT_ARGS="--bind 127.0.0.1 --port $WORKER_PORT"
  fi
  # shellcheck disable=SC2086
  nohup env \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    BF_NCCL_LIB="$NCCL_LIB" \
    NCCL_CUMEM_ENABLE=0 \
    NCCL_IB_DISABLE=1 \
    NCCL_NET_GDR_LEVEL=0 \
    NCCL_SOCKET_IFNAME=lo \
    NCCL_P2P_DISABLE=0 \
    NCCL_SHM_DISABLE=0 \
    "$RUN_CUDA" "$BIN_DIR/blackfold-worker" \
    --arch inkling2 \
    --model "$MODEL_DIR" \
    --device "$r" \
    --tp-rank "$r" --tp-world 3 \
    --tp-master 127.0.0.1 --tp-port "$TP_PORT" \
    --use-nccl \
    --max-ctx "$MAX_CTX" --prefill-chunk "$PREFILL_CHUNK" \
    $PORT_ARGS $EXTRA_ARGS \
    > "$LOG_DIR/rank-$r.log" 2>&1 < /dev/null &
  if [ "$r" -eq 0 ]; then sleep 1; fi
done

echo "Waiting for rank 0 worker..."
for _ in $(seq 1 360); do
  if grep -q "blackfold-worker .* listening on " "$LOG_DIR/rank-0.log" 2>/dev/null; then
    break
  fi
  sleep 1
done

nohup "$RUN_CUDA" "$BIN_DIR/blackfold-router" \
  --bind "$ROUTER_BIND" --port "$ROUTER_PORT" \
  --model-name "$MODEL_NAME" \
  --worker "127.0.0.1:$WORKER_PORT" \
  > "$LOG_DIR/router.log" 2>&1 < /dev/null &

echo "Inkling-2-Small-NF3-BLACKFOLDX EP=3 + Vision started on http://$ROUTER_BIND:$ROUTER_PORT"
