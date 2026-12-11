#!/usr/bin/env bash
# Build Blackfold XPU (Intel Arc Pro B65 / Battlemage Xe2) binaries and run hardware probe.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-xpu}"
PREFIX="${PREFIX:-/opt/blackfold}"
INSTALL_BIN="${INSTALL_BIN:-0}"

echo "==> Checking Intel Level Zero & ocloc runtime"
if ! command -v ocloc >/dev/null 2>&1; then
  echo "WARNING: ocloc not found on PATH (required on the B65 host for native -device bmg compile)" >&2
else
  ocloc ids bmg || true
fi

echo "==> Configuring CMake (-DBLACKFOLD_ENABLE_XPU=ON) in $BUILD_DIR"
cmake -S "$REPO_ROOT" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBLACKFOLD_ENABLE_XPU=ON \
  -DBLACKFOLD_BUILD_TESTS=ON

echo "==> Building blackfold-xpu-probe, blackfold-qwen4-cli, blackfold-worker, blackfold-router"
cmake --build "$BUILD_DIR" -j "$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

echo "==> Running unit tests"
ctest --test-dir "$BUILD_DIR" --output-on-failure

if [[ "$INSTALL_BIN" == "1" ]]; then
  echo "==> Installing to $PREFIX"
  install -d "$PREFIX/bin" "$PREFIX/kernels"
  install -m 0755 "$BUILD_DIR/blackfold-xpu-probe" "$PREFIX/bin/"
  install -m 0755 "$BUILD_DIR/blackfold-qwen4-cli" "$PREFIX/bin/"
  install -m 0755 "$BUILD_DIR/blackfold-worker" "$PREFIX/bin/"
  install -m 0755 "$BUILD_DIR/blackfold-router" "$PREFIX/bin/"
  install -m 0644 "$REPO_ROOT/backends/xpu/kernels/qwen4_bmg.cl" "$PREFIX/kernels/"
fi

if [[ -e /dev/dri/renderD128 ]]; then
  echo "==> Running B65 hardware probe"
  "$BUILD_DIR/blackfold-xpu-probe" --kernels "$REPO_ROOT/backends/xpu/kernels/qwen4_bmg.cl"
fi
