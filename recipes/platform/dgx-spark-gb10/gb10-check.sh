#!/usr/bin/env bash
# Read-only preflight check for NVIDIA DGX Spark (GB10) nodes.
# Checks UMA memory headroom, VM watermarks, NVMe read-ahead, STA_UNSYNC clock-latch guard,
# UEFI display reservation, default target, GPU/CPU clocks, and ConnectX-7 RoCEv2 rails.
set -euo pipefail

MODEL_PATH="${1:-/}"
WARN=0

echo "=== DGX Spark (GB10) Platform Preflight ($(hostname)) ==="

# 1. Boot target & desktop
TARGET="$(systemctl get-default 2>/dev/null || echo unknown)"
printf "  boot_target       : %s" "$TARGET"
if [[ "$TARGET" != "multi-user.target" ]]; then
  echo "  [WARN: graphical.target reserves extra UMA RAM; prefer multi-user.target]"
  WARN=$((WARN + 1))
else
  echo "  [OK]"
fi

# 2. TrueAvailable UMA memory (MemAvailable - KReclaimable + SReclaimable)
python3 - <<'PY'
info = {}
with open("/proc/meminfo") as f:
    for line in f:
        parts = line.split()
        if len(parts) >= 2:
            info[parts[0].rstrip(":")] = int(parts[1])
tot = info.get("MemTotal", 0) / 1048576.0
avail = info.get("MemAvailable", 0) / 1048576.0
krec = info.get("KReclaimable", 0)
srec = info.get("SReclaimable", 0)
true_avail = (info.get("MemAvailable", 0) - krec + srec) / 1048576.0
print(f"  uma_memory        : TrueAvailable={true_avail:.1f} GiB (MemAvailable={avail:.1f} GiB / Total={tot:.1f} GiB)")
PY

# 3. VM memory hardening sysctls
MIN_FREE="$(cat /proc/sys/vm/min_free_kbytes 2>/dev/null || echo 0)"
WM_SCALE="$(cat /proc/sys/vm/watermark_scale_factor 2>/dev/null || echo 0)"
WM_BOOST="$(cat /proc/sys/vm/watermark_boost_factor 2>/dev/null || echo 0)"
printf "  vm_watermarks     : min_free_kbytes=%s watermark_scale=%s watermark_boost=%s" "$MIN_FREE" "$WM_SCALE" "$WM_BOOST"
if (( MIN_FREE < 524288 || WM_SCALE < 50 || WM_BOOST > 0 )); then
  echo "  [WARN: recommend 524288 / 100 / 0 to prevent UMA OOM freeze]"
  WARN=$((WARN + 1))
else
  echo "  [OK]"
fi

# 4. NVMe read-ahead on model filesystem block device
SRC_DEV="$(findmnt -n -o SOURCE --target "$MODEL_PATH" 2>/dev/null || true)"
BLK_DEV="$(lsblk -no PKNAME "$SRC_DEV" 2>/dev/null | head -n1 || true)"
[[ -z "$BLK_DEV" ]] && BLK_DEV="nvme0n1"
RA_KB="$(cat "/sys/block/${BLK_DEV}/queue/read_ahead_kb" 2>/dev/null || echo n/a)"
printf "  nvme_read_ahead   : %s = %s KiB" "$BLK_DEV" "$RA_KB"
if [[ "$RA_KB" != "n/a" ]] && (( RA_KB < 4096 )); then
  echo "  [WARN: recommend 8192 KiB for fast sequential model loads]"
  WARN=$((WARN + 1))
else
  echo "  [OK]"
fi

# 5. Kernel STA_UNSYNC check (GB10 EC mailbox 500-850 MHz stuck-clock prevention)
python3 - <<'PY'
import ctypes, os
class Timeval(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_long)]
class Timex(ctypes.Structure):
    _fields_ = [
        ("modes", ctypes.c_uint), ("offset", ctypes.c_long), ("freq", ctypes.c_long),
        ("maxerror", ctypes.c_long), ("esterror", ctypes.c_long), ("status", ctypes.c_int),
        ("constant", ctypes.c_long), ("precision", ctypes.c_long), ("tolerance", ctypes.c_long),
        ("time", Timeval), ("tick", ctypes.c_long), ("ppsfreq", ctypes.c_long),
        ("jitter", ctypes.c_long), ("shift", ctypes.c_int), ("stabil", ctypes.c_long),
        ("jitcnt", ctypes.c_long), ("calcnt", ctypes.c_long), ("errcnt", ctypes.c_long),
        ("stbcnt", ctypes.c_long), ("tai", ctypes.c_int), ("pad", ctypes.c_int * 11),
    ]
libc = ctypes.CDLL("libc.so.6")
tx = Timex()
rc = libc.adjtimex(ctypes.byref(tx))
sta_unsync = bool(tx.status & 0x40)
tag = "[OK]" if sta_unsync else "[WARN: STA_UNSYNC=False -> EC clock-latch risk!]"
print(f"  ec_clock_guard    : STA_UNSYNC={sta_unsync} (adjtimex rc={rc}, status=0x{tx.status:x})  {tag}")
PY

# 6. UEFI display memory reservation
EFI_VAR="/sys/firmware/efi/efivars/NvidiaDispFrmStatus-284e19b9-235f-4aab-ae4c-190456d1bd76"
if [[ -r "$EFI_VAR" ]]; then
  python3 - "$EFI_VAR" <<'PY'
import struct, sys
b = open(sys.argv[1], "rb").read()
if len(b) >= 9:
    mode = b[4]
    mib = struct.unpack("<I", b[5:9])[0]
    names = {0: "Auto", 1: "0.5 GB", 2: "1 GB", 3: "2 GB", 5: "4 GB"}
    print(f"  uefi_display_res  : {names.get(mode, mode)} ({mib} MiB)" + ("  [OK]" if mib <= 512 else "  [INFO: headless can lower to 512 MiB]"))
else:
    print(f"  uefi_display_res  : raw={b.hex()}")
PY
else
  echo "  uefi_display_res  : unreadable (non-root or non-UEFI)"
fi

# 7. GPU clock & thermal state
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_INFO="$(nvidia-smi --query-gpu=clocks.gr,clocks.max.gr,clocks.applications.graphics,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null || echo n/a)"
  echo "  gpu_status        : $GPU_INFO"
fi

# 8. CPU P-core scaling max
P_MAX="$(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_max_freq 2>/dev/null | sort -nr | head -n1 || echo n/a)"
echo "  cpu_pcore_max_khz : $P_MAX"

# 9. ConnectX-7 RoCEv2 rails
if command -v ibdev2netdev >/dev/null 2>&1; then
  echo "  rocev2_rails      :"
  ibdev2netdev | while read -r line; do
    dev="$(echo "$line" | awk '{print $5}')"
    mtu="$(cat "/sys/class/net/${dev}/mtu" 2>/dev/null || echo '?')"
    ip4="$(ip -4 -o addr show dev "$dev" 2>/dev/null | awk '{print $4}' | head -n1 || true)"
    echo "    $line  mtu=$mtu  ipv4=${ip4:-none}"
  done
fi

echo "=== Preflight complete (warnings=$WARN) ==="
