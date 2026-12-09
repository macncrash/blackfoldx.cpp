#!/usr/bin/env bash
# Turnkey DP=2 / DP=3 staging for the 07:30 window.
#
#   ./tools/stage_dp.sh start \
#       --nodes "dgx9,dgx10" \
#       --model /path/to/Qwen4 \
#       --drafter /path/to/DFlash2 \
#       --router-host 0.0.0.0 --router-port 8200 \
#       --ssh-key ~/.ssh/dgx_user1_rsa16384_202612 \
#       --max-ctx 16384 --max-slots 64 --w4a16-dense \
#       --stop-existing
#   ./tools/stage_dp.sh status
#   ./tools/stage_dp.sh stop
#
# start records whether qwen4-35b-a3b.service was active on each node into
# /tmp/blackfold_dp_state.json BEFORE touching it, stops that unit only when
# --stop-existing is set, syncs blackfold-worker, starts it on port 9110,
# waits for "blackfold-worker ready", then starts a local blackfold-router.
# stop kills the router and those workers and restarts every unit that was
# active. --max-slots is the router --spillover-slots threshold (0 = strict
# sticky). It is also forwarded to the worker, which ignores unknown flags
# until a build honors --max-slots / --w4a16-dense. --max-ctx is honored.

set -euo pipefail

STATE=/tmp/blackfold_dp_state.json
NODES_TSV=/tmp/blackfold_dp_nodes.tsv
ROUTER_LOG=/tmp/blackfold-router.log
WORKER_PORT=9110
ROOT=$(cd "$(dirname "$0")/.." && pwd)

SSH_USER=user1
SSH_KEY=""
NODES=""
MODEL=""
DRAFTER=""
ROUTER_HOST=0.0.0.0
ROUTER_PORT=8200
MAX_CTX=""
MAX_SLOTS=""
W4=0
STOP_EXISTING=0
ROUTER_PID=""
PROBE_URL=""

usage() {
  cat <<EOF
usage: $0 start --nodes HOSTS --model PATH [options]
       $0 status
       $0 stop

start options:
  --nodes "dgx9,dgx10"          comma-separated hosts (user@host allowed)
  --model PATH                  worker --model
  --drafter PATH                worker --drafter
  --router-host ADDR            default 0.0.0.0
  --router-port PORT            default 8200
  --ssh-key PATH                default ~/.ssh/dgx_user1_rsa16384_202612 if present
  --ssh-user USER               default user1 (overridden by user@host)
  --max-ctx N                   worker --max-ctx
  --max-slots N                 router --spillover-slots (also forwarded)
  --w4a16-dense                 forwarded to the worker
  --stop-existing               stop qwen4-35b-a3b.service before workers start
EOF
}

die() {
  echo "stage_dp: $*" >&2
  exit 1
}

init_ssh() {
  if [ -z "$SSH_KEY" ]; then
    local def="$HOME/.ssh/dgx_user1_rsa16384_202612"
    if [ -f "$def" ]; then
      SSH_KEY=$def
    fi
  fi
  if [ -n "$SSH_KEY" ] && [ ! -f "$SSH_KEY" ]; then
    die "ssh key not found: $SSH_KEY"
  fi
  SSH_BASE=(ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o LogLevel=ERROR)
  SCP_BASE=(scp -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o LogLevel=ERROR)
  if [ -n "$SSH_KEY" ]; then
    SSH_BASE+=(-i "$SSH_KEY" -o IdentitiesOnly=yes)
    SCP_BASE+=(-i "$SSH_KEY" -o IdentitiesOnly=yes)
  fi
}

remote_bash() {
  local user=$1
  local host=$2
  shift 2
  "${SSH_BASE[@]}" "${user}@${host}" bash -s -- "$@"
}

split_node() {
  # Sets NODE_USER and NODE_HOST from user@host or host.
  local spec=$1
  case "$spec" in
    *@*)
      NODE_USER=${spec%%@*}
      NODE_HOST=${spec#*@}
      ;;
    *)
      NODE_USER=$SSH_USER
      NODE_HOST=$spec
      ;;
  esac
  if [ -z "$NODE_HOST" ] || [ -z "$NODE_USER" ]; then
    die "bad node spec: $spec"
  fi
}

emit_state() {
  ROUTER_PID=${ROUTER_PID:-}
  PROBE_URL=${PROBE_URL:-}
  python3 - "$STATE" "$NODES_TSV" "$ROUTER_PID" "$PROBE_URL" "$SSH_KEY" "$SSH_USER" \
    "$ROUTER_HOST" "$ROUTER_PORT" <<'PY'
import json, sys
state_path, tsv_path, router_pid, probe, key, user, rhost, rport = sys.argv[1:9]
nodes = []
try:
    lines = open(tsv_path, encoding="utf-8").read().splitlines()
except FileNotFoundError:
    lines = []
for line in lines:
    if not line.strip():
        continue
    parts = line.split("\t")
    while len(parts) < 4:
        parts.append("")
    u, host, active, pid = parts[:4]
    nodes.append({
        "user": u,
        "host": host,
        "port": 9110,
        "service_was_active": active == "yes",
        "worker_pid": int(pid) if pid.isdigit() else None,
    })
doc = {
    "router_pid": int(router_pid) if str(router_pid).isdigit() else None,
    "router_host": rhost,
    "router_port": int(rport) if str(rport).isdigit() else 8200,
    "probe_url": probe,
    "ssh_key": key,
    "ssh_user": user,
    "worker_port": 9110,
    "nodes": nodes,
}
with open(state_path, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=2)
    fh.write("\n")
PY
}

upsert_node() {
  # user host active pid  — replace any previous row for this host
  local user=$1 host=$2 active=$3 pid=$4
  local tmp
  tmp=$(mktemp)
  if [ -f "$NODES_TSV" ]; then
    awk -F '\t' -v h="$host" '$2 != h { print }' "$NODES_TSV" >"$tmp" || true
  fi
  printf '%s\t%s\t%s\t%s\n' "$user" "$host" "$active" "$pid" >>"$tmp"
  mv "$tmp" "$NODES_TSV"
}

service_state() {
  local user=$1 host=$2
  remote_bash "$user" "$host" <<'EOF'
if systemctl is-active --quiet qwen4-35b-a3b.service 2>/dev/null; then
  echo ACTIVE
elif sudo -n systemctl is-active --quiet qwen4-35b-a3b.service 2>/dev/null; then
  echo ACTIVE
else
  echo INACTIVE
fi
EOF
}

stop_service() {
  local user=$1 host=$2
  remote_bash "$user" "$host" <<'EOF'
if sudo -n systemctl stop qwen4-35b-a3b.service; then
  exit 0
fi
systemctl stop qwen4-35b-a3b.service
EOF
}

start_service() {
  local user=$1 host=$2
  remote_bash "$user" "$host" <<'EOF'
if sudo -n systemctl start qwen4-35b-a3b.service; then
  exit 0
fi
systemctl start qwen4-35b-a3b.service
EOF
}

sync_worker() {
  local user=$1 host=$2
  remote_bash "$user" "$host" <<'EOF'
mkdir -p "$HOME/blackfold-test"
EOF
  local local_bin="$ROOT/build/blackfold-worker"
  if [ -x "$local_bin" ]; then
    echo "stage_dp: sync $local_bin -> ${user}@${host}:blackfold-test/blackfold-worker"
    "${SCP_BASE[@]}" "$local_bin" "${user}@${host}:blackfold-test/blackfold-worker"
    remote_bash "$user" "$host" <<'EOF'
chmod +x "$HOME/blackfold-test/blackfold-worker"
test -x "$HOME/blackfold-test/blackfold-worker"
EOF
  else
    echo "stage_dp: no local build/blackfold-worker; checking ${host}" >&2
    remote_bash "$user" "$host" <<'EOF'
test -x "$HOME/blackfold-test/blackfold-worker"
EOF
  fi
}

start_remote_worker() {
  local user=$1 host=$2
  remote_bash "$user" "$host" "$MODEL" "$DRAFTER" "$MAX_CTX" "$MAX_SLOTS" "$W4" <<'EOF'
set -eu
model=$1
drafter=$2
max_ctx=$3
max_slots=$4
w4=$5
bin="$HOME/blackfold-test/blackfold-worker"
test -x "$bin"
if [ -f "$HOME/blackfold-test/worker.pid" ]; then
  old=$(cat "$HOME/blackfold-test/worker.pid" 2>/dev/null || true)
  if [ -n "${old:-}" ]; then
    kill "$old" 2>/dev/null || true
  fi
fi
: > "$HOME/blackfold-test/worker.log"
set -- "$bin" --bind 0.0.0.0 --port 9110 --model "$model"
if [ -n "$drafter" ]; then set -- "$@" --drafter "$drafter"; fi
if [ -n "$max_ctx" ]; then set -- "$@" --max-ctx "$max_ctx"; fi
if [ -n "$max_slots" ]; then set -- "$@" --max-slots "$max_slots"; fi
if [ "$w4" = "1" ]; then set -- "$@" --w4a16-dense; fi
nohup "$@" > "$HOME/blackfold-test/worker.log" 2>&1 < /dev/null &
echo $! > "$HOME/blackfold-test/worker.pid"
echo "BF_PID:$!"
EOF
}

remote_tail() {
  local user=$1 host=$2
  remote_bash "$user" "$host" <<'EOF'
tail -n 60 "$HOME/blackfold-test/worker.log" 2>/dev/null || true
EOF
}

wait_ready() {
  local user=$1 host=$2
  local i=0
  while [ "$i" -lt 150 ]; do
    i=$((i + 1))
    local mark
    mark=$(remote_bash "$user" "$host" <<'EOF'
if grep -q "blackfold-worker ready" "$HOME/blackfold-test/worker.log" 2>/dev/null; then
  echo READY
elif [ -f "$HOME/blackfold-test/worker.pid" ] && kill -0 "$(cat "$HOME/blackfold-test/worker.pid")" 2>/dev/null; then
  echo WAIT
else
  echo DEAD
fi
EOF
)
    case "$mark" in
      *READY*) return 0 ;;
      *DEAD*)
        echo "stage_dp: worker on $host exited before ready" >&2
        remote_tail "$user" "$host" || true
        return 1
        ;;
    esac
    sleep 2
  done
  echo "stage_dp: timed out waiting for blackfold-worker ready on $host" >&2
  remote_tail "$user" "$host" || true
  return 1
}

probe_router() {
  local url=$1
  python3 - "$url" <<'PY'
import sys, time, urllib.request
base = sys.argv[1].rstrip("/")
last = "probe failed"
for _ in range(25):
    try:
        for path in ("/health", "/metrics"):
            with urllib.request.urlopen(base + path, timeout=3) as resp:
                body = resp.read(1 << 20)
                if resp.status != 200:
                    raise RuntimeError("%s status %s" % (path, resp.status))
                if path == "/health" and b'"status":"ok"' not in body:
                    raise RuntimeError("health body missing status ok")
                if path == "/metrics" and b'"workers"' not in body:
                    raise RuntimeError("metrics body missing workers")
        print("probe ok", base)
        sys.exit(0)
    except Exception as exc:
        last = str(exc)
        time.sleep(0.2)
print(last, file=sys.stderr)
sys.exit(1)
PY
}

cmd_start() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --nodes) NODES=${2:-}; shift 2 ;;
      --model) MODEL=${2:-}; shift 2 ;;
      --drafter) DRAFTER=${2:-}; shift 2 ;;
      --router-host) ROUTER_HOST=${2:-}; shift 2 ;;
      --router-port) ROUTER_PORT=${2:-}; shift 2 ;;
      --ssh-key) SSH_KEY=${2:-}; shift 2 ;;
      --ssh-user) SSH_USER=${2:-}; shift 2 ;;
      --max-ctx) MAX_CTX=${2:-}; shift 2 ;;
      --max-slots) MAX_SLOTS=${2:-}; shift 2 ;;
      --w4a16-dense) W4=1; shift ;;
      --stop-existing) STOP_EXISTING=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) die "unknown start option: $1" ;;
    esac
  done
  [ -n "$NODES" ] || die "--nodes is required"
  [ -n "$MODEL" ] || die "--model is required"
  case "$ROUTER_PORT" in
    ''|*[!0-9]*) die "bad --router-port" ;;
  esac
  if [ -f "$STATE" ]; then
    die "state already exists ($STATE); run stop first"
  fi
  init_ssh
  local router_bin="$ROOT/build/blackfold-router"
  [ -x "$router_bin" ] || die "missing $router_bin (cmake --build build)"

  : >"$NODES_TSV"
  local spec user host active_raw active pid out
  local IFS=','
  for spec in $NODES; do
    IFS=' '
    spec=$(printf '%s' "$spec" | tr -d '[:space:]')
    [ -n "$spec" ] || continue
    split_node "$spec"
    user=$NODE_USER
    host=$NODE_HOST
    echo "stage_dp: check $user@$host"
    active_raw=$(service_state "$user" "$host" | tr -d '[:space:]')
    if [ "$active_raw" = "ACTIVE" ]; then
      active=yes
    else
      active=no
    fi
    echo "stage_dp: $host qwen4-35b-a3b.service was ${active}"
    upsert_node "$user" "$host" "$active" ""
    emit_state
  done
  IFS=' '

  trap 'echo "stage_dp: start failed. State is $STATE — run: $0 stop" >&2' ERR

  IFS=','
  for spec in $NODES; do
    IFS=' '
    spec=$(printf '%s' "$spec" | tr -d '[:space:]')
    [ -n "$spec" ] || continue
    split_node "$spec"
    user=$NODE_USER
    host=$NODE_HOST
    active=$(awk -F '\t' -v h="$host" '$2 == h { print $3; exit }' "$NODES_TSV")
    if [ "$active" = "yes" ] && [ "$STOP_EXISTING" -eq 1 ]; then
      echo "stage_dp: stopping qwen4-35b-a3b.service on $host"
      stop_service "$user" "$host"
    elif [ "$active" = "yes" ]; then
      echo "stage_dp: WARNING $host still has qwen4-35b-a3b.service active (pass --stop-existing to stop it)" >&2
    fi
    sync_worker "$user" "$host"
    echo "stage_dp: starting blackfold-worker on $host:$WORKER_PORT"
    out=$(start_remote_worker "$user" "$host")
    pid=$(printf '%s\n' "$out" | sed -n 's/^BF_PID://p' | tail -n 1)
    [ -n "$pid" ] || die "worker on $host did not report a pid"
    upsert_node "$user" "$host" "$active" "$pid"
    emit_state
    wait_ready "$user" "$host"
    echo "stage_dp: $host ready (pid $pid)"
  done
  IFS=' '

  local -a router_cmd
  router_cmd=("$router_bin" --bind "$ROUTER_HOST" --port "$ROUTER_PORT" --routing sticky)
  if [ -n "$MAX_SLOTS" ]; then
    router_cmd+=(--spillover-slots "$MAX_SLOTS")
  fi
  while IFS=$'\t' read -r user host active pid; do
    [ -n "${host:-}" ] || continue
    router_cmd+=(--worker "${host}:${WORKER_PORT}")
  done <"$NODES_TSV"

  if [ "$ROUTER_HOST" = "0.0.0.0" ] || [ "$ROUTER_HOST" = "::" ]; then
    PROBE_URL="http://127.0.0.1:${ROUTER_PORT}"
  else
    PROBE_URL="http://${ROUTER_HOST}:${ROUTER_PORT}"
  fi

  echo "stage_dp: starting router ${PROBE_URL}"
  nohup "${router_cmd[@]}" >"$ROUTER_LOG" 2>&1 < /dev/null &
  ROUTER_PID=$!
  emit_state
  if ! probe_router "$PROBE_URL"; then
    echo "stage_dp: router probe failed; log follows" >&2
    tail -n 40 "$ROUTER_LOG" >&2 || true
    exit 1
  fi
  trap - ERR
  echo "stage_dp: up. status: $0 status    restore: $0 stop"
}

cmd_status() {
  local url="http://127.0.0.1:8200"
  if [ -f "$STATE" ]; then
    url=$(python3 - "$STATE" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
print(doc.get("probe_url") or "http://127.0.0.1:8200")
PY
)
  fi
  python3 - "$url" <<'PY'
import json, sys, urllib.request
base = sys.argv[1].rstrip("/")
try:
    with urllib.request.urlopen(base + "/metrics", timeout=5) as resp:
        body = resp.read(1 << 20)
        if resp.status != 200:
            raise RuntimeError("status %s" % resp.status)
        doc = json.loads(body.decode("utf-8"))
except Exception as exc:
    print("metrics unavailable at %s (%s)" % (base, exc), file=sys.stderr)
    sys.exit(1)
print("probe %s" % base)
print("%-24s %-8s %-8s %-12s %s" % ("addr", "healthy", "slots", "ewma_tps", "routed"))
for w in doc.get("workers") or []:
    print("%-24s %-8s %-8s %-12s %s" % (
        w.get("addr", ""),
        w.get("healthy", ""),
        w.get("active_slots", ""),
        w.get("ewma_tps", ""),
        w.get("routed_requests", ""),
    ))
print("total=%s active=%s completed=%s failed=%s ttft_p50_ms=%s ttft_p99_ms=%s" % (
    doc.get("total_requests"), doc.get("active_requests"),
    doc.get("completed_requests"), doc.get("failed_requests"),
    doc.get("ttft_p50_ms"), doc.get("ttft_p99_ms"),
))
PY
}

load_stop_plan() {
  python3 - "$STATE" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
key = doc.get("ssh_key") or ""
print("META\t%s\t%s" % (key, doc.get("router_pid") or ""))
for n in doc.get("nodes") or []:
    pid = n.get("worker_pid")
    print("NODE\t%s\t%s\t%s\t%s" % (
        n.get("user") or "",
        n.get("host") or "",
        "" if pid is None else pid,
        "yes" if n.get("service_was_active") else "no",
    ))
PY
}

cmd_stop() {
  if [ ! -f "$STATE" ]; then
    echo "stage_dp: no state at $STATE (nothing to stop)"
    exit 0
  fi
  init_ssh
  # Prefer the key recorded at start.
  local recorded_key recorded_pid
  recorded_key=$(python3 - "$STATE" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("ssh_key") or "")
PY
)
  if [ -n "$recorded_key" ]; then
    SSH_KEY=$recorded_key
    init_ssh
  fi
  local failed=0
  local kind key pid user host wpid active
  while IFS=$'\t' read -r kind a b c d; do
    [ -n "${kind:-}" ] || continue
    if [ "$kind" = "META" ]; then
      pid=$b
      if [ -n "$pid" ]; then
        echo "stage_dp: stopping router pid $pid"
        kill "$pid" 2>/dev/null || true
        local n=0
        while [ "$n" -lt 25 ] && kill -0 "$pid" 2>/dev/null; do
          n=$((n + 1))
          sleep 0.2
        done
        if kill -0 "$pid" 2>/dev/null; then
          kill -9 "$pid" 2>/dev/null || true
        fi
      fi
    elif [ "$kind" = "NODE" ]; then
      user=$a
      host=$b
      wpid=$c
      active=$d
      echo "stage_dp: stopping worker on $host (pid ${wpid:-none})"
      if ! remote_bash "$user" "$host" "$wpid" <<'EOF'
set -u
pid=$1
if [ -n "${pid:-}" ]; then
  kill "$pid" 2>/dev/null || true
fi
if [ -f "$HOME/blackfold-test/worker.pid" ]; then
  filepid=$(cat "$HOME/blackfold-test/worker.pid" 2>/dev/null || true)
  if [ -n "${filepid:-}" ]; then
    kill "$filepid" 2>/dev/null || true
  fi
  rm -f "$HOME/blackfold-test/worker.pid"
fi
exit 0
EOF
      then
        echo "stage_dp: ssh stop failed for $host" >&2
        failed=1
      fi
      if [ "$active" = "yes" ]; then
        echo "stage_dp: restarting qwen4-35b-a3b.service on $host"
        if ! start_service "$user" "$host"; then
          echo "stage_dp: failed to start qwen4-35b-a3b.service on $host" >&2
          failed=1
          continue
        fi
        local up=0 i=0 st
        while [ "$i" -lt 20 ]; do
          i=$((i + 1))
          st=$(service_state "$user" "$host" | tr -d '[:space:]' || true)
          if [ "$st" = "ACTIVE" ]; then
            up=1
            break
          fi
          sleep 1
        done
        if [ "$up" -ne 1 ]; then
          echo "stage_dp: $host qwen4-35b-a3b.service did not become active" >&2
          failed=1
        else
          echo "stage_dp: $host qwen4-35b-a3b.service active"
        fi
      fi
    fi
  done < <(load_stop_plan)
  if [ "$failed" -ne 0 ]; then
    echo "stage_dp: stop incomplete; state kept at $STATE" >&2
    exit 1
  fi
  rm -f "$STATE" "$NODES_TSV"
  echo "stage_dp: stopped and state cleared"
}

main() {
  local cmd=${1:-}
  if [ $# -gt 0 ]; then
    shift
  fi
  case "$cmd" in
    start) cmd_start "$@" ;;
    status) cmd_status "$@" ;;
    stop) cmd_stop "$@" ;;
    -h|--help|"") usage; [ "$cmd" = "" ] && exit 2 || exit 0 ;;
    *) usage; exit 2 ;;
  esac
}

main "$@"
