#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-cuda}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
SKIP_DOWNLOAD=0
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    -j|--jobs) JOBS="$2"; shift 2 ;;
    -h|--help)
      echo "usage: $0 [--build-dir DIR] [--models-dir DIR] [--skip-download] [-j N]"
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

echo "[blackfold] configuring CUDA 13 Blackwell (sm_120a;sm_121a) build in ${BUILD_DIR}"
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBLACKFOLD_ENABLE_CUDA=ON \
  -DBLACKFOLD_BUILD_TESTS=OFF

echo "[blackfold] building blackfold-worker, blackfold-router, blackfold-qwen4-cli (-j${JOBS})"
ninja -C "${BUILD_DIR}" -j"${JOBS}" blackfold-worker blackfold-router blackfold-qwen4-cli

if [[ "${SKIP_DOWNLOAD}" -eq 0 ]]; then
  if ! command -v huggingface-cli >/dev/null 2>&1; then
    echo "huggingface-cli not found; pass --skip-download or install huggingface_hub" >&2
    exit 1
  fi
  mkdir -p "${MODELS_DIR}"
  echo "[blackfold] downloading pinned Qwen4-35B-A3B-NVFP4 snapshot"
  huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
    --revision 2dcbb0bfb2aa3144d979d588ed01c97732aa5bee \
    --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-NVFP4"
  echo "[blackfold] downloading pinned Qwen4-35B-A3B-Dflash2 drafter snapshot"
  huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
    --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 \
    --local-dir "${MODELS_DIR}/RadixArk--Qwen4-35B-A3B-Dflash2"
fi

echo "[blackfold] done. Binaries ready in ${BUILD_DIR}"
