#!/usr/bin/env bash
# One-command build + pinned artifact installer for Qwen4-35B-A3B-BLACKFOLDX on DGX Spark (GB10).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

MODELS_DIR="${MODELS_DIR:-$HOME/models}"
CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
NVCC="${NVCC:-$CUDA_BIN/nvcc}"
SKIP_DOWNLOAD=0
SKIP_TESTS=0

# Pinned upstream HuggingFace snapshots
TARGET_REPO="RadixArk/Qwen4-35B-A3B-NVFP4"
TARGET_REV="2dcbb0bfb2aa3144d979d588ed01c97732aa5bee"
DRAFTER_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFTER_REV="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --models-dir DIR    Directory for downloaded checkpoints (default: \$HOME/models)
  --nvcc PATH         Path to CUDA 13 nvcc (default: /usr/local/cuda/bin/nvcc)
  --skip-download     Skip HuggingFace downloads (offline / pre-staged weights)
  --skip-tests        Skip ctest after building
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --nvcc) NVCC="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

echo "==> [1/3] Checking toolchain"
command -v cmake >/dev/null 2>&1 || { echo "ERROR: cmake not found" >&2; exit 1; }
command -v g++ >/dev/null 2>&1 || { echo "ERROR: g++ not found" >&2; exit 1; }
[[ -x "$NVCC" ]] || { echo "ERROR: nvcc not found at $NVCC" >&2; exit 1; }
export PATH="$(dirname "$NVCC"):$PATH"

echo "==> [2/3] Building blackfold.cpp (CUDA 13 Blackwell sm_120a/sm_121a)"
cmake -S "$REPO_ROOT" -B "$REPO_ROOT/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBLACKFOLD_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$NVCC"
cmake --build "$REPO_ROOT/build" -j"$(nproc)"

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  echo "==> Running ctest suite"
  ctest --test-dir "$REPO_ROOT/build" --output-on-failure
fi

if [[ "$SKIP_DOWNLOAD" -eq 0 ]]; then
  echo "==> [3/3] Downloading pinned checkpoints into $MODELS_DIR"
  HF_CLI="$(command -v hf || command -v huggingface-cli || true)"
  if [[ -z "$HF_CLI" ]]; then
    echo "ERROR: neither 'hf' nor 'huggingface-cli' found in PATH. Install huggingface_hub or pass --skip-download." >&2
    exit 1
  fi
  mkdir -p "$MODELS_DIR"
  "$HF_CLI" download "$TARGET_REPO" \
    --revision "$TARGET_REV" \
    --local-dir "$MODELS_DIR/Qwen4-35B-A3B-NVFP4"
  "$HF_CLI" download "$DRAFTER_REPO" \
    --revision "$DRAFTER_REV" \
    --local-dir "$MODELS_DIR/RadixArk--Qwen4-35B-A3B-Dflash2"

  if ! grep -q '"ple_embedding_dtype": "nvfp4"' "$MODELS_DIR/Qwen4-35B-A3B-NVFP4/config.json" 2>/dev/null; then
    echo ""
    echo "NOTE: $MODELS_DIR/Qwen4-35B-A3B-NVFP4 still has FP8 PLE shards."
    echo "      blackfold.cpp requires NVFP4-converted PLE shards (ple_embedding_dtype=nvfp4)."
    echo "      Convert PLE shards in-place before starting (see README.md Credits)."
  fi
else
  echo "==> [3/3] Skipping downloads (--skip-download)"
fi

echo ""
echo "Install complete. Binaries ready in $REPO_ROOT/build:"
ls -lh "$REPO_ROOT/build/blackfold-worker" "$REPO_ROOT/build/blackfold-router" "$REPO_ROOT/build/blackfold-qwen4-cli"
