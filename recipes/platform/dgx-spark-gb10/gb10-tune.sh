#!/usr/bin/env bash
# Offline-safe, idempotent DGX Spark (GB10) system tuner for locked-egress clusters.
# Based on the validated settings of 0xWhiteMage/DGX-Spark-GB10-SystemOptimiser (MIT).
# Default is --dry-run. Pass --apply to persist changes, or --clean for one-shot cache/UMA compact.
set -euo pipefail

MODE="dry-run"
DISK=""
READAHEAD_KB=8192
MIN_FREE_KB=524288
WM_SCALE=100
WM_BOOST=0
HEADLESS=1
DISPLAY_HALF_GB=1
TRIM_SERVICES=1
NVME_LOW_LATENCY=0
GPU_MHZ=""
CPU_MHZ=""
CLEAN_NOW=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) MODE="dry-run"; shift ;;
    --apply) MODE="apply"; shift ;;
    --clean) CLEAN_NOW=1; shift ;;
    --disk) DISK="$2"; shift 2 ;;
    --readahead-kb) READAHEAD_KB="$2"; shift 2 ;;
    --min-free-kb) MIN_FREE_KB="$2"; shift 2 ;;
    --watermark) WM_SCALE="$2"; shift 2 ;;
    --keep-desktop) HEADLESS=0; DISPLAY_HALF_GB=0; shift ;;
    --skip-services) TRIM_SERVICES=0; shift ;;
    --nvme-low-latency) NVME_LOW_LATENCY=1; shift ;;
    --gpu-mhz) GPU_MHZ="$2"; shift 2 ;;
    --cpu-mhz) CPU_MHZ="$2"; shift 2 ;;
    -h|--help)
      cat <<'USAGE'
Usage: sudo ./gb10-tune.sh [--dry-run | --apply] [--clean]
  --dry-run            Show exact changes without modifying the host (default)
  --apply              Apply offline-safe GB10 tuning persistently
  --clean              One-shot sync + drop_caches=3 + compact_memory=1 (before >90 GiB loads)
  --disk DEV           NVMe device name (default: auto-detected root block device)
  --readahead-kb N     NVMe read_ahead_kb (default: 8192)
  --min-free-kb N      vm.min_free_kbytes (default: 524288 = 512 MiB)
  --watermark N        vm.watermark_scale_factor (default: 100)
  --keep-desktop       Keep graphical.target and stock display reservation
  --skip-services      Skip disabling bluetooth/cups/snapd/dgx-dashboard
  --nvme-low-latency   Disable NVMe interrupt coalescing, iostats, and PCIe ASPM (faster io_uring Engram)
  --gpu-mhz N|uncapped Optional persistent GPU clock cap (e.g. 2200) or uncapped
  --cpu-mhz N|uncapped Optional persistent P-core cap (e.g. 3000) or uncapped
USAGE
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

run() {
  if [[ "$MODE" == "dry-run" ]]; then
    echo "[dry-run] $*"
  else
    echo "[apply]   $*"
    eval "$@"
  fi
}

if [[ "$CLEAN_NOW" == "1" ]]; then
  if [[ "$MODE" == "dry-run" ]]; then
    echo "[dry-run] sync && echo 3 > /proc/sys/vm/drop_caches && echo 1 > /proc/sys/vm/compact_memory"
  else
    echo "[clean] dropping page cache and compacting unified memory..."
    sync
    echo 3 > /proc/sys/vm/drop_caches
    echo 1 > /proc/sys/vm/compact_memory
    echo "[clean] done."
  fi
  [[ "$MODE" == "dry-run" ]] && exit 0
fi

# Auto-detect block device if unset
if [[ -z "$DISK" ]]; then
  SRC="$(findmnt -n -o SOURCE / 2>/dev/null || true)"
  DISK="$(lsblk -no PKNAME "$SRC" 2>/dev/null | head -n1 || true)"
  [[ -z "$DISK" ]] && DISK="nvme0n1"
fi

echo "=== GB10 Offline Platform Tune (mode=$MODE, disk=$DISK) ==="

# 1. Unified-memory OOM livelock prevention sysctls
if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] write /etc/sysctl.d/99-dgxgb10-memory.conf (min_free_kbytes=$MIN_FREE_KB, watermark_scale_factor=$WM_SCALE, watermark_boost_factor=$WM_BOOST)"
else
  cat >/etc/sysctl.d/99-dgxgb10-memory.conf <<EOF
vm.min_free_kbytes = ${MIN_FREE_KB}
vm.watermark_scale_factor = ${WM_SCALE}
vm.watermark_boost_factor = ${WM_BOOST}
vm.compaction_proactiveness = 0
EOF
  sysctl -p /etc/sysctl.d/99-dgxgb10-memory.conf
fi

# 2. Persistent NVMe read-ahead
if [[ "$MODE" == "dry-run" ]]; then
  echo "[dry-run] write /etc/udev/rules.d/99-dgxgb10-readahead.rules ($DISK -> ${READAHEAD_KB} KiB)"
else
  cat >/etc/udev/rules.d/99-dgxgb10-readahead.rules <<EOF
ACTION=="add|change", SUBSYSTEM=="block", KERNEL=="${DISK}", ATTR{queue/read_ahead_kb}="${READAHEAD_KB}"
EOF
  if [[ -w "/sys/block/${DISK}/queue/read_ahead_kb" ]]; then
    echo "$READAHEAD_KB" > "/sys/block/${DISK}/queue/read_ahead_kb"
  fi
  udevadm control --reload
  udevadm trigger --sysname-match="$DISK" || true
fi

# 3. EC-mailbox stuck-clock guard (keep STA_UNSYNC=True without requiring internet/apt)
if [[ -f /etc/chrony/chrony.conf ]]; then
  run "sed -i 's/^rtcsync/#rtcsync  # disabled for GB10 EC clock-latch guard/' /etc/chrony/chrony.conf"
  run "systemctl disable --now systemd-timesyncd.service 2>/dev/null || true"
  run "systemctl restart chrony 2>/dev/null || true"
else
  run "systemctl disable --now systemd-timesyncd.service 2>/dev/null || true"
fi

# 4. Headless boot & 0.5 GB UEFI display memory reservation (reclaims ~2.0 GiB UMA after reboot)
if [[ "$HEADLESS" == "1" ]]; then
  run "systemctl set-default multi-user.target"
fi

if [[ "$DISPLAY_HALF_GB" == "1" ]]; then
  EFI_REQ="/sys/firmware/efi/efivars/NvidiaDispFrmSizeRequest-284e19b9-235f-4aab-ae4c-190456d1bd76"
  if [[ "$MODE" == "dry-run" ]]; then
    echo "[dry-run] set UEFI $EFI_REQ = 0.5 GB (code 0x01; applies after reboot)"
  elif [[ -d /sys/firmware/efi/efivars ]]; then
    [[ -e "$EFI_REQ" ]] && chattr -i "$EFI_REQ" 2>/dev/null || true
    python3 -c 'open("'"$EFI_REQ"'", "wb").write(b"\x07\x00\x00\x00\x01")'
    chattr +i "$EFI_REQ" 2>/dev/null || true
    echo "[apply]   UEFI NvidiaDispFrmSizeRequest set to 0.5 GB (reboot required)"
  fi
fi

# 5. Trim idle desktop/background services (never enables fwupd-refresh.timer on offline clusters)
if [[ "$TRIM_SERVICES" == "1" ]]; then
  for svc in bluetooth.service cups.service cups.socket cups-browsed.service \
             snapd.service snapd.socket snapd.seeded.service snapd.snap-repair.timer \
             dgx-dashboard.service dgx-dashboard-admin.service; do
    if systemctl list-unit-files "$svc" --no-legend 2>/dev/null | grep -q .; then
      run "systemctl disable --now $svc 2>/dev/null || true"
    fi
  done
fi

# 6. Optional GPU clock cap / uncap
if [[ "$GPU_MHZ" == "uncapped" ]]; then
  run "systemctl disable --now dgxgb10-gpu.service 2>/dev/null || true"
  run "nvidia-smi -rgc 2>/dev/null || true"
elif [[ -n "$GPU_MHZ" ]]; then
  if [[ "$MODE" == "dry-run" ]]; then
    echo "[dry-run] install dgxgb10-gpu.service locking GPU to 0,${GPU_MHZ} MHz"
  else
    cat >/etc/systemd/system/dgxgb10-gpu.service <<EOF
[Unit]
Description=GB10 GPU Clock Cap (${GPU_MHZ} MHz)
After=nvidia-persistenced.service
Wants=nvidia-persistenced.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/nvidia-smi -lgc 0,${GPU_MHZ}
ExecStop=-/usr/bin/nvidia-smi -rgc

[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload
    systemctl enable --now dgxgb10-gpu.service
  fi
fi

# 7. Optional CPU P-core cap / uncap
if [[ "$CPU_MHZ" == "uncapped" ]]; then
  run "systemctl disable --now dgxgb10-cpu.service 2>/dev/null || true"
elif [[ -n "$CPU_MHZ" ]]; then
  KHZ=$((CPU_MHZ * 1000))
  if [[ "$MODE" == "dry-run" ]]; then
    echo "[dry-run] install dgxgb10-cpu.service capping X925 P-cores (>3 GHz max) to ${CPU_MHZ} MHz"
  else
    install -d /usr/local/libexec
    cat >/usr/local/libexec/dgxgb10-cpu-cap <<EOF
#!/usr/bin/env bash
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  [ -r "\$p/cpuinfo_max_freq" ] || continue
  max=\$(cat "\$p/cpuinfo_max_freq")
  echo schedutil > "\$p/scaling_governor" 2>/dev/null || true
  if [ "\$max" -gt 3000000 ]; then
    echo ${KHZ} > "\$p/scaling_max_freq" 2>/dev/null || true
  fi
done
EOF
    chmod 0755 /usr/local/libexec/dgxgb10-cpu-cap
    cat >/etc/systemd/system/dgxgb10-cpu.service <<EOF
[Unit]
Description=GB10 P-Core Frequency Cap (${CPU_MHZ} MHz)
After=sysinit.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/libexec/dgxgb10-cpu-cap

[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload
    systemctl enable --now dgxgb10-cpu.service
  fi
fi

# 8. Optional NVMe low-latency & PCIe ASPM disable (reduces tail latency on io_uring Engram reads)
if [[ "$NVME_LOW_LATENCY" == "1" ]]; then
  if [[ "$MODE" == "dry-run" ]]; then
    echo "[dry-run] disable PCIe ASPM, set NVMe power/control=on, queue/iostats=0, disable nvme interrupt coalescing (feature 0x08=0), mask nvidia-nvme-interrupt-coalescing.service"
  else
    echo performance >/sys/module/pcie_aspm/parameters/policy 2>/dev/null || true
    for p in /sys/class/nvme/nvme*/device/power/control; do [ -w "$p" ] && echo on >"$p" 2>/dev/null || true; done
    for q in /sys/block/nvme*/queue/iostats; do [ -w "$q" ] && echo 0 >"$q" 2>/dev/null || true; done
    if command -v nvme >/dev/null 2>&1 && [[ -e /dev/nvme0 ]]; then
      nvme set-feature /dev/nvme0 -f 0x08 -v 0x0 2>/dev/null || true
    fi
    systemctl disable --now nvidia-nvme-interrupt-coalescing.service 2>/dev/null || true
    systemctl mask nvidia-nvme-interrupt-coalescing.service 2>/dev/null || true
    echo "[apply]   NVMe low-latency tuning applied"
  fi
fi

echo "=== Done ($MODE) ==="
