#!/usr/bin/env bash
# Build blackfold.cpp with CUDA 13 + libibverbs RDMA support for DeepSeek-V4.1-Flash-1017-BLACKFOLDX (TP=2 on GB10).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PLATFORM_DIR="$REPO_ROOT/recipes/platform/dgx-spark-gb10"

CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
NVCC="${NVCC:-$CUDA_BIN/nvcc}"
SKIP_TESTS=0
SKIP_PREFLIGHT=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Builds blackfold-worker, blackfold-router, blackfold-dsv41-cli, and
blackfold-dsv41-smoke with CUDA 13 (sm_120a/sm_121a) and libibverbs RDMA.

Options:
  --nvcc PATH         Path to CUDA 13 nvcc (default: /usr/local/cuda/bin/nvcc)
  --skip-tests        Skip ctest after building
  --skip-preflight    Skip read-only GB10 platform preflight check
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nvcc) NVCC="$2"; shift 2 ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --skip-preflight) SKIP_PREFLIGHT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

echo "==> [1/4] Checking toolchain and RDMA libraries"
command -v cmake >/dev/null 2>&1 || { echo "ERROR: cmake not found" >&2; exit 1; }
command -v g++ >/dev/null 2>&1 || { echo "ERROR: g++ not found" >&2; exit 1; }
[[ -x "$NVCC" ]] || { echo "ERROR: nvcc not found at $NVCC" >&2; exit 1; }
if ! ldconfig -p 2>/dev/null | grep -q libibverbs; then
  echo "ERROR: libibverbs not found. Install libibverbs-dev / rdma-core before building TP=2 RDMA." >&2
  exit 1
fi
export PATH="$(dirname "$NVCC"):$PATH"

if [[ "$SKIP_PREFLIGHT" -eq 0 && -x "$PLATFORM_DIR/gb10-check.sh" ]]; then
  echo "==> [2/4] Running read-only GB10 platform preflight check"
  "$PLATFORM_DIR/gb10-check.sh" || true
else
  echo "==> [2/4] Skipping GB10 preflight check"
fi

echo "==> [3/4] Configuring & building blackfold.cpp (Release, CUDA 13 + libibverbs)"
cmake -S "$REPO_ROOT" -B "$REPO_ROOT/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBLACKFOLD_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$NVCC"
cmake --build "$REPO_ROOT/build" -j"$(nproc)"

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  echo "==> [4/4] Running ctest suite"
  ctest --test-dir "$REPO_ROOT/build" --output-on-failure
else
  echo "==> [4/4] Skipping ctest (--skip-tests)"
fi

echo ""
echo "Install complete. Binaries ready in $REPO_ROOT/build:"
ls -lh \
  "$REPO_ROOT/build/blackfold-worker" \
  "$REPO_ROOT/build/blackfold-router" \
  "$REPO_ROOT/build/blackfold-dsv41-cli" \
  "$REPO_ROOT/build/blackfold-dsv41-smoke"
echo ""
echo "Next steps:"
echo "  1. Ensure GB10 UMA tuning is applied: sudo $PLATFORM_DIR/gb10-tune.sh --apply"
echo "  2. Verify dual-rail 200G RoCEv2 with blackfold-dsv41-smoke between Rank 0 and Rank 1."
echo "  3. Stage the EXL3 checkpoint, TP=2 rank cache (98.9 GiB/rank), SM121 kit v0.6.0, and Engram dir."
echo "  4. Launch via $SCRIPT_DIR/start.sh (see README.md)."
