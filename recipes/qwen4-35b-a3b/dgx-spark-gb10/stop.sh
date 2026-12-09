#!/usr/bin/env bash
# Gracefully stop local blackfold-router and blackfold-worker started by start.sh.
set -euo pipefail

RUN_DIR="${RUN_DIR:-/tmp/blackfold-qwen4}"

stop_pidfile() {
  local name="$1"
  local pf="$RUN_DIR/$name.pid"
  if [[ -f "$pf" ]]; then
    local pid
    pid="$(cat "$pf")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "==> Stopping $name (pid $pid)"
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 20); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
      done
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pf"
  fi
}

stop_pidfile router
stop_pidfile worker
echo "Stopped."
