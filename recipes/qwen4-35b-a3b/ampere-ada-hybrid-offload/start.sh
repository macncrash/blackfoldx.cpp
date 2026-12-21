#!/bin/sh
# Launch Qwen4-35B-A3B-BLACKFOLDX on Ampere (sm_86) / Ada (sm_89) GPUs with
# auto-sized hybrid VRAM + GPU-mapped pinned host RAM offload.
#
# Environment variables:
#   BLACKFOLD_CLI   Path to blackfold-qwen4-cli (default: ./build-sm86/blackfold-qwen4-cli)
#   RUN_WRAPPER     Optional exec wrapper (e.g. /data/opt/blackfold/run-cuda.sh on FreeBSD)
#   MODEL_DIR       Path to Qwen4-35B-A3B-BLACKFOLDX safetensors directory (required)
#   DRAFTER_DIR     Optional path to RadixArk--Qwen4-35B-A3B-Dflash2 drafter directory
#   DRAFT_BLOCK     Speculative draft block size when DRAFTER_DIR is set (default: 8)
#   MOE_GPU_LAYERS  MoE layers kept in VRAM (-1 = auto-fit free VRAM, default: -1)
#   MAX_CTX         KV cache context length (default: 4096)
#   MAX_TOKENS      Max tokens to generate (default: 256)
#   EXTRA_ARGS      Additional CLI flags (e.g. "--no-vision --zero-copy-ple")

set -eu

BLACKFOLD_CLI="${BLACKFOLD_CLI:-./build-sm86/blackfold-qwen4-cli}"
RUN_WRAPPER="${RUN_WRAPPER:-}"
MODEL_DIR="${MODEL_DIR:-}"
DRAFTER_DIR="${DRAFTER_DIR:-}"
DRAFT_BLOCK="${DRAFT_BLOCK:-8}"
MOE_GPU_LAYERS="${MOE_GPU_LAYERS:--1}"
MAX_CTX="${MAX_CTX:-4096}"
MAX_TOKENS="${MAX_TOKENS:-256}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [ -z "$MODEL_DIR" ]; then
    echo "ERROR: MODEL_DIR is required (path to Qwen4-35B-A3B-BLACKFOLDX directory)" >&2
    exit 1
fi

set -- \
    --model "$MODEL_DIR" \
    --w4a16-dense \
    --moe-gpu-layers "$MOE_GPU_LAYERS" \
    --max-ctx "$MAX_CTX" \
    --max-tokens "$MAX_TOKENS"

if [ -n "$DRAFTER_DIR" ]; then
    set -- "$@" --drafter "$DRAFTER_DIR" --draft-block "$DRAFT_BLOCK"
fi

# shellcheck disable=SC2086
if [ -n "$EXTRA_ARGS" ]; then
    set -- "$@" $EXTRA_ARGS
fi

if [ -n "$RUN_WRAPPER" ]; then
    exec "$RUN_WRAPPER" "$BLACKFOLD_CLI" "$@"
else
    exec "$BLACKFOLD_CLI" "$@"
fi
