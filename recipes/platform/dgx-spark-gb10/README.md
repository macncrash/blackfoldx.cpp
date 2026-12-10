# NVIDIA DGX Spark (GB10) — Standard Platform Checklist & Offline Tuner

Reproducible host-level tuning and preflight checklist for **NVIDIA DGX Spark / GB10** nodes running large unified-memory LLM workloads (`blackfold.cpp`, DeepSeek-V4.1 99 GiB/rank, Qwen4-35B-A3B, etc.).

Built directly on the validated community research and tooling in **[0xWhiteMage/DGX-Spark-GB10-SystemOptimiser](https://github.com/0xWhiteMage/DGX-Spark-GB10-SystemOptimiser)** (`sparktuner` v0.2, MIT License), adapted for **air-gapped / egress-firewalled clusters** (no `apt-get` or internet calls required) and paired with GB10 ConnectX-7 RoCEv2 dual-rail checks.

---

## Why This Checklist Is Mandatory on GB10

Stock DGX Spark OS ships with desktop defaults (`graphical.target`, `min_free_kbytes ≈ 44 MiB`, `watermark_scale_factor = 10`, `watermark_boost_factor = 15000`, `read_ahead_kb = 128`, `systemd-timesyncd` active) that cause three well-documented production failures on 95+ GiB unified-memory model loads:

1. **Unified-memory `kswapd` OOM freezes** — sudden large `cudaMalloc` allocations (~99–105 GiB) after stopping another model or under dirty page-cache pressure can livelock the kernel while ICMP ping still replies and SSH hangs at banner exchange.
   - **Fix:** `vm.min_free_kbytes=524288` (512 MiB), `vm.watermark_scale_factor=100`, `vm.watermark_boost_factor=0`, headless boot + `0.5 GB` UEFI display reservation (+~2.0 GiB usable UMA RAM), and a one-shot pre-load `sync && drop_caches=3 && compact_memory=1` (`--clean`) before 90+ GiB cold loads.
2. **GB10 EC-mailbox 500–850 MHz stuck GPU clock latch** — periodic kernel EFI RTC syncs (`rtcsync` / `systemd-timesyncd` clearing `STA_UNSYNC`) can latch the GB10 EC into a low-clock state that requires an AC power-off (1–5 min) to clear.
   - **Fix:** keep kernel `STA_UNSYNC=True` (disable `systemd-timesyncd`, or use `chrony` with `rtcsync` commented out against an internal NTP server) and check `STA_UNSYNC` in preflight.
3. **Slow cold model loads & single-rail RDMA** — default `128 KiB` NVMe read-ahead throttles sequential 99 GiB rank-cache reads, and unconfigured twin ConnectX-7 ports leave 100 Gb/s of 200G fabric unused.
   - **Fix:** persistent udev `read_ahead_kb=8192` on the model NVMe device + MTU 9000 IPv4 alignment on both RoCEv2 rails.

---

## Quick Start

### 1. Read-Only Preflight Audit (safe on live nodes)
```bash
./gb10-check.sh
```
Reports `TrueAvailable` UMA RAM (`MemAvailable - KReclaimable + SReclaimable`), VM watermark sysctls, NVMe read-ahead, `STA_UNSYNC` clock-latch guard, UEFI display reservation (`NvidiaDispFrmStatus`), default boot target, GPU clock cap/temperature, CPU P-core cap, and ConnectX-7 RoCEv2 rail MTU/GID status.

### 2. Preview Offline-Safe Platform Tuning (`--dry-run`)
```bash
sudo ./gb10-tune.sh --dry-run
```

### 3. Apply Offline-Safe Baseline Tuning
```bash
# Headless + 0.5 GB display reservation + UMA memory sysctls + 8192 KiB NVMe read-ahead + idle service trim
sudo ./gb10-tune.sh --apply

# Optional: 24/7 thermal-efficiency clock profile (2200 MHz GPU / 3000 MHz P-core)
sudo ./gb10-tune.sh --apply --gpu-mhz 2200 --cpu-mhz 3000

# Benchmark / peak-throughput profile (uncapped clocks)
sudo ./gb10-tune.sh --apply --gpu-mhz uncapped --cpu-mhz uncapped

# One-shot cache drop & compaction right before loading a >90 GiB model
sudo ./gb10-tune.sh --clean
```
> **Reboot required** for `multi-user.target` (headless) and `0.5 GB` UEFI display memory reservation (`NvidiaDispFrmSizeRequest`) to reclaim the ~2.0 GiB UMA headroom. Memory sysctls, NVMe read-ahead, service trims, and clock settings take effect immediately.

### Full Interactive TUI (on internet-connected hosts)
On standalone DGX Spark machines with internet access, you can also run the upstream tool directly:
```bash
git clone https://github.com/0xWhiteMage/DGX-Spark-GB10-SystemOptimiser.git
cd DGX-Spark-GB10-SystemOptimiser
./sparktuner setup --dry-run --yes
sudo ./install.sh && sudo sparktuner setup
```

---

## Differences vs Upstream `sparktuner` Defaults (Cluster / Air-Gapped Profile)

| Setting | Upstream `sparktuner` Default | `gb10-tune.sh` Cluster Default | Why |
|---|---|---|---|
| `memory` sysctls | `512 MiB` / `wm=100` / `boost=0` | **Same** | Prevents UMA OOM livelock |
| `storage` read-ahead | `8192 KiB` + udev | **Same** (targets model NVMe) | Faster eager/O_DIRECT model loads |
| `headless` + `display` | `multi-user.target` + `0.5 GB` | **Same** | Reclaims ~2.0 GiB UMA RAM + 3–8 W |
| `services` trim | Disables desktop/snap/cups/bt + **enables `fwupd-refresh.timer`** | Disables desktop/snap/cups/bt; **keeps `fwupd-refresh.timer` disabled** | Avoids daily failed LVFS fetches behind egress firewall |
| `earlyoom` | Installs via `apt` (`-m 5,3`) | **Skipped by default** | Offline-safe & avoids false SIGKILL on 100+ GiB UMA model servers |
| `time` (`STA_UNSYNC`) | Installs `chrony`, comments `rtcsync` | Comments `rtcsync` if `chrony` installed; disables `systemd-timesyncd` when offline | Preserves `STA_UNSYNC=True` without requiring `apt` |
| `cpu` / `gpu` caps | `3000 MHz` / `2200 MHz` | **Uncapped by default** (`--gpu-mhz 2200 --cpu-mhz 3000` opt-in) | Keeps peak compile/prefill/benchmark speed unless thermal cap requested |

---

## Credits & Licenses

- **[0xWhiteMage/DGX-Spark-GB10-SystemOptimiser](https://github.com/0xWhiteMage/DGX-Spark-GB10-SystemOptimiser)** (`sparktuner` v0.2, MIT License) — packaging, validation, UEFI display helper, and research compilation.
- **Stuck-clock EC-mailbox fix (`STA_UNSYNC` / chrony no-`rtcsync`)**: Christopher Owen (`@christopherowen`, `spark-ds41f`).
- **Unified-memory OOM hardening (`min_free_kbytes`, `watermark_scale_factor`)**: Adithya Rajendran (`gb10-hardening`) and `al-engr` production operators.
- **GPU & P-core clock caps**: Aleksandar Grbic (`gb10-clock-cap`), `trevtravtrev/sparktuner`, and `jetspark`.
- **NVMe `read_ahead_kb=8192` & headless service trimming**: `sumitg`, `TechnoTimLive`, `Sggin1`, and NVIDIA DGX Spark UEFI documentation.
