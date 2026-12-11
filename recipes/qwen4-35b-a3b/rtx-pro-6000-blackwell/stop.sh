#!/usr/bin/env bash
set -euo pipefail

PID_DIR="${PID_DIR:-/tmp/blackfold-pro6000/pids}"

if [[ -d "${PID_DIR}" ]]; then
  for pf in "${PID_DIR}"/*.pid; do
    [[ -f "${pf}" ]] || continue
    pid="$(cat "${pf}")"
    if kill -0 "${pid}" 2>/dev/null; then
      echo "[blackfold] stopping $(basename "${pf}" .pid) (pid ${pid})"
      kill "${pid}" 2>/dev/null || true
    fi
    rm -f "${pf}"
  done
fi
echo "[blackfold] stopped."
