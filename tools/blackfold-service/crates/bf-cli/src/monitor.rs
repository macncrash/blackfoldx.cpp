use anyhow::Result;
use bf_common::config::Config;
use bf_common::hardware::format_bytes;
use bf_common::ipc::{
    send_ipc_request_timeout, IpcRequest, IpcResponse, ModelUsageStats, ServiceStatus,
};
use bf_common::store::ModelEntry;
use std::collections::VecDeque;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const HISTORY_LEN: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FocusPanel {
    Running,
    Installed,
}

#[derive(Clone, Default)]
struct GpuSample {
    model: String,
    cores: u32,
    device_util_pct: f64,
    renderer_util_pct: f64,
    tiler_util_pct: f64,
    in_use_bytes: u64,
    alloc_bytes: u64,
    available: bool,
}

#[derive(Clone, Default)]
struct MemSample {
    total_bytes: u64,
    wired_bytes: u64,
    active_bytes: u64,
    cached_bytes: u64,
    compressed_bytes: u64,
    free_bytes: u64,
    swap_used_bytes: u64,
    swap_total_bytes: u64,
}

#[derive(Clone, Default)]
struct DiskSample {
    total_bytes: u64,
    used_bytes: u64,
    free_bytes: u64,
}

#[derive(Clone, Default)]
struct NetSample {
    rx_bytes_per_sec: f64,
    tx_bytes_per_sec: f64,
    lo_bytes_per_sec: f64,
    rx_total: u64,
    tx_total: u64,
}

#[derive(Clone)]
struct ProcEntry {
    pid: u32,
    cpu_pct: f64,
    rss_bytes: u64,
    name: String,
}

#[derive(Clone, Default)]
struct CpuTicks {
    user: u64,
    system: u64,
    idle: u64,
    nice: u64,
}

impl CpuTicks {
    fn total(&self) -> u64 {
        self.user
            .saturating_add(self.system)
            .saturating_add(self.idle)
            .saturating_add(self.nice)
    }
    fn active(&self) -> u64 {
        self.user
            .saturating_add(self.system)
            .saturating_add(self.nice)
    }
}

struct SysTelemetry {
    prev_cpu: Vec<CpuTicks>,
    per_core_pct: Vec<f64>,
    cpu_total_pct: f64,
    load_avg: [f64; 3],
    gpu: GpuSample,
    mem: MemSample,
    disk: DiskSample,
    prev_net: Option<(u64, u64, u64, Instant)>,
    net: NetSample,
    procs: Vec<ProcEntry>,
    cpu_hist: VecDeque<f64>,
    gpu_hist: VecDeque<f64>,
    tps_hist: VecDeque<f64>,
}

impl SysTelemetry {
    fn new() -> Self {
        let mut s = Self {
            prev_cpu: Vec::new(),
            per_core_pct: Vec::new(),
            cpu_total_pct: 0.0,
            load_avg: [0.0; 3],
            gpu: GpuSample::default(),
            mem: MemSample::default(),
            disk: DiskSample::default(),
            prev_net: None,
            net: NetSample::default(),
            procs: Vec::new(),
            cpu_hist: VecDeque::with_capacity(HISTORY_LEN),
            gpu_hist: VecDeque::with_capacity(HISTORY_LEN),
            tps_hist: VecDeque::with_capacity(HISTORY_LEN),
        };
        // Prime CPU/net baseline so the very first refresh has a clean delta.
        s.prev_cpu = sample_cpu_ticks();
        if let Some((rx, tx, lo)) = sample_net_counters() {
            s.prev_net = Some((rx, tx, lo, Instant::now()));
        }
        s
    }

    fn push_hist(q: &mut VecDeque<f64>, val: f64) {
        if q.len() >= HISTORY_LEN {
            q.pop_front();
        }
        q.push_back(val);
    }

    fn sample(&mut self, models_dir: &str, active_tps: f64) {
        // 1. Per-core CPU + total CPU %
        let cur = sample_cpu_ticks();
        if !cur.is_empty() && cur.len() == self.prev_cpu.len() {
            let mut sum_active = 0u64;
            let mut sum_total = 0u64;
            self.per_core_pct.clear();
            for (p, c) in self.prev_cpu.iter().zip(cur.iter()) {
                let da = c.active().saturating_sub(p.active());
                let dt = c.total().saturating_sub(p.total());
                sum_active = sum_active.saturating_add(da);
                sum_total = sum_total.saturating_add(dt);
                let pct = if dt > 0 {
                    (da as f64 / dt as f64) * 100.0
                } else {
                    0.0
                };
                self.per_core_pct.push(pct.clamp(0.0, 100.0));
            }
            self.cpu_total_pct = if sum_total > 0 {
                ((sum_active as f64 / sum_total as f64) * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            };
        } else if !cur.is_empty() {
            self.per_core_pct = vec![0.0; cur.len()];
        }
        self.prev_cpu = cur;
        Self::push_hist(&mut self.cpu_hist, self.cpu_total_pct);

        // 2. Load average
        #[cfg(unix)]
        unsafe {
            let mut avg = [0.0f64; 3];
            if libc::getloadavg(avg.as_mut_ptr(), 3) == 3 {
                self.load_avg = avg;
            }
        }

        // 3. GPU (Apple Silicon IOAccelerator on macOS)
        self.gpu = sample_gpu();
        Self::push_hist(&mut self.gpu_hist, self.gpu.device_util_pct);

        // 4. Unified Memory & Page Cache breakdown
        self.mem = sample_memory();

        // 5. Models Disk usage
        self.disk = sample_disk(models_dir);

        // 6. Network RX/TX + Loopback API traffic
        if let Some((rx, tx, lo)) = sample_net_counters() {
            let now = Instant::now();
            if let Some((prx, ptx, plo, pt)) = self.prev_net {
                let dt = now.duration_since(pt).as_secs_f64().max(0.05);
                self.net.rx_bytes_per_sec = rx.saturating_sub(prx) as f64 / dt;
                self.net.tx_bytes_per_sec = tx.saturating_sub(ptx) as f64 / dt;
                self.net.lo_bytes_per_sec = lo.saturating_sub(plo) as f64 / dt;
            }
            self.net.rx_total = rx;
            self.net.tx_total = tx;
            self.prev_net = Some((rx, tx, lo, now));
        }

        // 7. Inference process table
        self.procs = sample_inference_procs();

        // 8. Live tok/s history
        Self::push_hist(&mut self.tps_hist, active_tps.max(0.0));
    }
}

#[cfg(target_os = "macos")]
fn sample_cpu_ticks() -> Vec<CpuTicks> {
    const PROCESSOR_CPU_LOAD_INFO: libc::c_int = 2;
    const CPU_STATE_USER: usize = 0;
    const CPU_STATE_SYSTEM: usize = 1;
    const CPU_STATE_IDLE: usize = 2;
    const CPU_STATE_NICE: usize = 3;
    const CPU_STATE_MAX: usize = 4;

    extern "C" {
        fn mach_host_self() -> libc::c_uint;
        fn mach_task_self() -> libc::c_uint;
        fn host_processor_info(
            host: libc::c_uint,
            flavor: libc::c_int,
            out_processor_count: *mut libc::c_uint,
            out_processor_info: *mut *mut libc::c_int,
            out_processor_info_cnt: *mut libc::c_uint,
        ) -> libc::c_int;
        fn vm_deallocate(
            target_task: libc::c_uint,
            address: usize,
            size: usize,
        ) -> libc::c_int;
    }

    unsafe {
        let mut num_cpus: libc::c_uint = 0;
        let mut info_ptr: *mut libc::c_int = std::ptr::null_mut();
        let mut info_cnt: libc::c_uint = 0;
        let kr = host_processor_info(
            mach_host_self(),
            PROCESSOR_CPU_LOAD_INFO,
            &mut num_cpus,
            &mut info_ptr,
            &mut info_cnt,
        );
        if kr != 0 || info_ptr.is_null() || num_cpus == 0 {
            return Vec::new();
        }
        let slice = std::slice::from_raw_parts(info_ptr, info_cnt as usize);
        let mut out = Vec::with_capacity(num_cpus as usize);
        for i in 0..(num_cpus as usize) {
            let base = i * CPU_STATE_MAX;
            if base + CPU_STATE_NICE < slice.len() {
                out.push(CpuTicks {
                    user: slice[base + CPU_STATE_USER] as u32 as u64,
                    system: slice[base + CPU_STATE_SYSTEM] as u32 as u64,
                    idle: slice[base + CPU_STATE_IDLE] as u32 as u64,
                    nice: slice[base + CPU_STATE_NICE] as u32 as u64,
                });
            }
        }
        let byte_len = (info_cnt as usize) * std::mem::size_of::<libc::c_int>();
        let _ = vm_deallocate(mach_task_self(), info_ptr as usize, byte_len);
        out
    }
}

#[cfg(target_os = "linux")]
fn sample_cpu_ticks() -> Vec<CpuTicks> {
    let Ok(text) = std::fs::read_to_string("/proc/stat") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("cpu") {
            if rest.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                let parts: Vec<u64> = rest
                    .split_whitespace()
                    .skip(1)
                    .filter_map(|s| s.parse::<u64>().ok())
                    .collect();
                if parts.len() >= 4 {
                    let iowait = parts.get(4).copied().unwrap_or(0);
                    let irq = parts.get(5).copied().unwrap_or(0);
                    let softirq = parts.get(6).copied().unwrap_or(0);
                    out.push(CpuTicks {
                        user: parts[0],
                        nice: parts[1],
                        system: parts[2] + irq + softirq,
                        idle: parts[3] + iowait,
                    });
                }
            }
        }
    }
    out
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn sample_cpu_ticks() -> Vec<CpuTicks> {
    Vec::new()
}

#[cfg(target_os = "macos")]
fn extract_ioreg_u64(haystack: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"=");
    let start = haystack.find(&needle)? + needle.len();
    let tail = &haystack[start..];
    let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

#[cfg(target_os = "macos")]
fn extract_ioreg_str(haystack: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\" = \"");
    let start = haystack.find(&needle)? + needle.len();
    let tail = &haystack[start..];
    let end = tail.find('"')?;
    Some(tail[..end].to_string())
}

#[cfg(target_os = "macos")]
fn sample_gpu() -> GpuSample {
    let Ok(out) = Command::new("ioreg")
        .args(["-r", "-c", "IOAccelerator", "-d", "2"])
        .output()
    else {
        return GpuSample::default();
    };
    if !out.status.success() {
        return GpuSample::default();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut g = GpuSample::default();
    if let Some(m) = extract_ioreg_str(&text, "model") {
        g.model = m;
    }
    for line in text.lines() {
        if line.contains("\"gpu-core-count\"") {
            if let Some(eq) = line.rfind('=') {
                if let Ok(n) = line[eq + 1..].trim().parse::<u32>() {
                    g.cores = n;
                }
            }
        }
        if line.contains("\"PerformanceStatistics\"") {
            if let Some(v) = extract_ioreg_u64(line, "Device Utilization %") {
                g.device_util_pct = v as f64;
                g.available = true;
            }
            if let Some(v) = extract_ioreg_u64(line, "Renderer Utilization %") {
                g.renderer_util_pct = v as f64;
            }
            if let Some(v) = extract_ioreg_u64(line, "Tiler Utilization %") {
                g.tiler_util_pct = v as f64;
            }
            if let Some(v) = extract_ioreg_u64(line, "In use system memory") {
                g.in_use_bytes = v;
            }
            if let Some(v) = extract_ioreg_u64(line, "Alloc system memory") {
                g.alloc_bytes = v;
            }
        }
    }
    g
}

#[cfg(not(target_os = "macos"))]
fn sample_gpu() -> GpuSample {
    // On Linux NVIDIA hosts, fall back to nvidia-smi if present.
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return GpuSample::default();
    };
    if !out.status.success() {
        return GpuSample::default();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().next() else {
        return GpuSample::default();
    };
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 4 {
        return GpuSample::default();
    }
    GpuSample {
        model: parts[0].to_string(),
        cores: 0,
        device_util_pct: parts[1].parse::<f64>().unwrap_or(0.0),
        renderer_util_pct: 0.0,
        tiler_util_pct: 0.0,
        in_use_bytes: parts[2].parse::<u64>().unwrap_or(0) * 1024 * 1024,
        alloc_bytes: parts[3].parse::<u64>().unwrap_or(0) * 1024 * 1024,
        available: true,
    }
}

#[cfg(target_os = "macos")]
fn sample_memory() -> MemSample {
    const HOST_VM_INFO64: libc::c_int = 4;
    const HOST_VM_INFO64_COUNT: libc::c_uint =
        (std::mem::size_of::<libc::vm_statistics64>() / std::mem::size_of::<libc::c_int>())
            as libc::c_uint;

    #[repr(C)]
    struct XswUsage {
        xsu_total: u64,
        xsu_avail: u64,
        xsu_used: u64,
        xsu_pagesize: u32,
        xsu_encrypted: bool,
    }

    extern "C" {
        fn mach_host_self() -> libc::c_uint;
        fn host_statistics64(
            host: libc::c_uint,
            flavor: libc::c_int,
            host_info_out: *mut libc::vm_statistics64,
            host_info_out_cnt: *mut libc::c_uint,
        ) -> libc::c_int;
    }

    let mut m = MemSample::default();
    unsafe {
        let mut total: u64 = 0;
        let mut sz = std::mem::size_of::<u64>();
        let key = b"hw.memsize\0";
        if libc::sysctlbyname(
            key.as_ptr() as *const libc::c_char,
            &mut total as *mut u64 as *mut libc::c_void,
            &mut sz,
            std::ptr::null_mut(),
            0,
        ) == 0
        {
            m.total_bytes = total;
        }

        let mut swap = XswUsage {
            xsu_total: 0,
            xsu_avail: 0,
            xsu_used: 0,
            xsu_pagesize: 0,
            xsu_encrypted: false,
        };
        let mut swap_sz = std::mem::size_of::<XswUsage>();
        let skey = b"vm.swapusage\0";
        if libc::sysctlbyname(
            skey.as_ptr() as *const libc::c_char,
            &mut swap as *mut XswUsage as *mut libc::c_void,
            &mut swap_sz,
            std::ptr::null_mut(),
            0,
        ) == 0
        {
            m.swap_used_bytes = swap.xsu_used;
            m.swap_total_bytes = swap.xsu_total;
        }

        let page = libc::sysconf(libc::_SC_PAGESIZE).max(4096) as u64;
        let mut vm: libc::vm_statistics64 = std::mem::zeroed();
        let mut cnt = HOST_VM_INFO64_COUNT;
        if host_statistics64(mach_host_self(), HOST_VM_INFO64, &mut vm, &mut cnt) == 0 {
            m.wired_bytes = (vm.wire_count as u64) * page;
            m.active_bytes = (vm.active_count as u64) * page;
            // File-backed / mmap cache (`external_page_count`) + inactive reclaimable pages
            let file_cache = (vm.external_page_count as u64) * page;
            let inactive = (vm.inactive_count as u64) * page;
            m.cached_bytes = file_cache.max(inactive);
            m.compressed_bytes = (vm.compressor_page_count as u64) * page;
            m.free_bytes = ((vm.free_count as u64) + (vm.speculative_count as u64)) * page;
        }
    }
    m
}

#[cfg(not(target_os = "macos"))]
fn sample_memory() -> MemSample {
    let mut m = MemSample::default();
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        let mut avail = 0u64;
        let mut swap_free = 0u64;
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let Some(k) = parts.next() else { continue };
            let v = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0) * 1024;
            match k {
                "MemTotal:" => m.total_bytes = v,
                "MemFree:" => m.free_bytes = v,
                "MemAvailable:" => avail = v,
                "Cached:" | "Buffers:" => m.cached_bytes = m.cached_bytes.saturating_add(v),
                "Active:" => m.active_bytes = v,
                "SwapTotal:" => m.swap_total_bytes = v,
                "SwapFree:" => swap_free = v,
                _ => {}
            }
        }
        m.swap_used_bytes = m.swap_total_bytes.saturating_sub(swap_free);
        if m.active_bytes == 0 && m.total_bytes > avail {
            m.active_bytes = m.total_bytes.saturating_sub(avail);
        }
    }
    m
}

#[cfg(unix)]
fn sample_disk(path: &str) -> DiskSample {
    let target = if path.is_empty() || !Path::new(path).exists() {
        "/"
    } else {
        path
    };
    let Ok(cpath) = std::ffi::CString::new(target) else {
        return DiskSample::default();
    };
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(cpath.as_ptr(), &mut st) == 0 {
            let frsize = if st.f_frsize > 0 {
                st.f_frsize as u64
            } else {
                st.f_bsize as u64
            };
            let total = (st.f_blocks as u64).saturating_mul(frsize);
            let free = (st.f_bavail as u64).saturating_mul(frsize);
            let used = total.saturating_sub((st.f_bfree as u64).saturating_mul(frsize));
            return DiskSample {
                total_bytes: total,
                used_bytes: used,
                free_bytes: free,
            };
        }
    }
    DiskSample::default()
}

#[cfg(not(unix))]
fn sample_disk(_path: &str) -> DiskSample {
    DiskSample::default()
}

#[cfg(target_os = "macos")]
fn sample_net_counters() -> Option<(u64, u64, u64)> {
    unsafe {
        let mut addrs: *mut libc::ifaddrs = std::ptr::null_mut();
        if libc::getifaddrs(&mut addrs) != 0 || addrs.is_null() {
            return None;
        }
        let mut rx_ext = 0u64;
        let mut tx_ext = 0u64;
        let mut lo_total = 0u64;
        let mut cur = addrs;
        while !cur.is_null() {
            let ifa = &*cur;
            if !ifa.ifa_addr.is_null()
                && !ifa.ifa_data.is_null()
                && (*ifa.ifa_addr).sa_family as libc::c_int == libc::AF_LINK
            {
                let data = &*(ifa.ifa_data as *const libc::if_data);
                let is_lo = (ifa.ifa_flags as i32 & libc::IFF_LOOPBACK) != 0;
                if is_lo {
                    lo_total = lo_total
                        .saturating_add(data.ifi_ibytes as u64)
                        .saturating_add(data.ifi_obytes as u64);
                } else {
                    rx_ext = rx_ext.saturating_add(data.ifi_ibytes as u64);
                    tx_ext = tx_ext.saturating_add(data.ifi_obytes as u64);
                }
            }
            cur = ifa.ifa_next;
        }
        libc::freeifaddrs(addrs);
        Some((rx_ext, tx_ext, lo_total))
    }
}

#[cfg(not(target_os = "macos"))]
fn sample_net_counters() -> Option<(u64, u64, u64)> {
    let text = std::fs::read_to_string("/proc/net/dev").ok()?;
    let mut rx_ext = 0u64;
    let mut tx_ext = 0u64;
    let mut lo_total = 0u64;
    for line in text.lines().skip(2) {
        let Some((iface, rest)) = line.split_once(':') else {
            continue;
        };
        let vals: Vec<u64> = rest
            .split_whitespace()
            .filter_map(|s| s.parse::<u64>().ok())
            .collect();
        if vals.len() >= 9 {
            if iface.trim() == "lo" {
                lo_total = lo_total.saturating_add(vals[0]).saturating_add(vals[8]);
            } else {
                rx_ext = rx_ext.saturating_add(vals[0]);
                tx_ext = tx_ext.saturating_add(vals[8]);
            }
        }
    }
    Some((rx_ext, tx_ext, lo_total))
}

fn sample_inference_procs() -> Vec<ProcEntry> {
    let Ok(out) = Command::new("ps")
        .args(["-axo", "pid=,pcpu=,rss=,comm="])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut rows = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        let mut parts = trimmed.splitn(4, char::is_whitespace);
        let Some(pid_s) = parts.next() else { continue };
        let rest1 = parts.next().unwrap_or("").trim_start();
        let mut p2 = rest1.splitn(2, char::is_whitespace);
        let cpu_s = p2.next().unwrap_or("0").trim();
        let rest2 = p2.next().unwrap_or("").trim_start();
        let mut p3 = rest2.splitn(2, char::is_whitespace);
        let rss_s = p3.next().unwrap_or("0").trim();
        let comm_raw = p3.next().unwrap_or("").trim();
        let short_name = Path::new(comm_raw)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| comm_raw.to_string());
        let lower = short_name.to_ascii_lowercase();
        let is_ai = lower.contains("blackfold")
            || lower.contains("llama")
            || lower.contains("mlx")
            || lower.contains("omlx")
            || lower.contains("hermes")
            || lower.contains("claude")
            || lower.contains("grok")
            || lower.contains("ollama")
            || (lower.starts_with("python") && rss_s.parse::<u64>().unwrap_or(0) > 50_000);
        if !is_ai {
            continue;
        }
        if let Ok(pid) = pid_s.parse::<u32>() {
            let cpu_pct = cpu_s.parse::<f64>().unwrap_or(0.0);
            let rss_bytes = rss_s.parse::<u64>().unwrap_or(0) * 1024;
            rows.push(ProcEntry {
                pid,
                cpu_pct,
                rss_bytes,
                name: short_name,
            });
        }
    }
    rows.sort_by(|a, b| {
        b.rss_bytes
            .cmp(&a.rss_bytes)
            .then_with(|| b.cpu_pct.partial_cmp(&a.cpu_pct).unwrap_or(std::cmp::Ordering::Equal))
    });
    rows.truncate(7);
    rows
}

/// High-resolution Unicode Braille sparkline (`⠀..⣿`): 2 samples per character column, 4 vertical levels.
fn braille_sparkline(data: &VecDeque<f64>, width_chars: usize, max_val: f64) -> String {
    if width_chars == 0 {
        return String::new();
    }
    let cap = width_chars * 2;
    let mut vals = vec![0.0f64; cap];
    let n = data.len().min(cap);
    let offset = cap - n;
    for (i, &v) in data.iter().rev().take(n).enumerate() {
        vals[offset + (n - 1 - i)] = v;
    }
    let scale = max_val.max(1e-6);
    let left_bits: [u32; 5] = [0x00, 0x40, 0x44, 0x46, 0x47];
    let right_bits: [u32; 5] = [0x00, 0x80, 0xA0, 0xB0, 0xB8];
    let mut out = String::with_capacity(width_chars * 3);
    for col in 0..width_chars {
        let lv = ((vals[col * 2] / scale).clamp(0.0, 1.0) * 4.0).round() as usize;
        let rv = ((vals[col * 2 + 1] / scale).clamp(0.0, 1.0) * 4.0).round() as usize;
        let code = 0x2800 + left_bits[lv.min(4)] + right_bits[rv.min(4)];
        out.push(char::from_u32(code).unwrap_or('⠀'));
    }
    out
}

fn color_bar(ratio: f64, width: usize, fg_ansi: &str) -> String {
    let clamped = ratio.clamp(0.0, 1.0);
    let filled = ((clamped * width as f64).round() as usize).min(width);
    let empty = width.saturating_sub(filled);
    format!(
        "{fg_ansi}{}\x1b[90m{}\x1b[0m",
        "█".repeat(filled),
        "░".repeat(empty)
    )
}

fn heat_color(pct: f64) -> &'static str {
    if pct >= 85.0 {
        "\x1b[31m"
    } else if pct >= 55.0 {
        "\x1b[33m"
    } else if pct >= 20.0 {
        "\x1b[32m"
    } else {
        "\x1b[36m"
    }
}

fn format_rate(bytes_per_sec: f64) -> String {
    if bytes_per_sec >= 1024.0 * 1024.0 {
        format!("{:.1} MiB/s", bytes_per_sec / (1024.0 * 1024.0))
    } else if bytes_per_sec >= 1024.0 {
        format!("{:.1} KiB/s", bytes_per_sec / 1024.0)
    } else {
        format!("{:.0} B/s", bytes_per_sec)
    }
}

struct MonitorState {
    status: Option<ServiceStatus>,
    models: Vec<ModelEntry>,
    log_tail: Vec<String>,
    http_addr: String,
    focus: FocusPanel,
    running_idx: usize,
    installed_idx: usize,
    focus_model: Option<String>,
    toast: String,
    tokenmaxxing_bin: Option<PathBuf>,
    sys: SysTelemetry,
}

impl MonitorState {
    fn new(focus_model: Option<String>) -> Self {
        let http_addr = Config::load()
            .map(|c| c.http_listen_addr)
            .unwrap_or_else(|_| "127.0.0.1:11434".to_string());
        Self {
            status: None,
            models: Vec::new(),
            log_tail: Vec::new(),
            http_addr,
            focus: FocusPanel::Running,
            running_idx: 0,
            installed_idx: 0,
            focus_model,
            toast: String::new(),
            tokenmaxxing_bin: find_tokenmaxxing_bin(),
            sys: SysTelemetry::new(),
        }
    }

    fn clamp_selection(&mut self) {
        let run_len = self
            .status
            .as_ref()
            .map(|s| s.loaded_models.len())
            .unwrap_or(0);
        if run_len == 0 {
            self.running_idx = 0;
            if !self.models.is_empty() && self.focus == FocusPanel::Running {
                self.focus = FocusPanel::Installed;
            }
        } else if self.running_idx >= run_len {
            self.running_idx = run_len - 1;
        }
        if self.models.is_empty() {
            self.installed_idx = 0;
        } else if self.installed_idx >= self.models.len() {
            self.installed_idx = self.models.len() - 1;
        }
    }

    fn selected_model_name(&self) -> Option<String> {
        if let Some(m) = &self.focus_model {
            return Some(m.clone());
        }
        match self.focus {
            FocusPanel::Running => self
                .status
                .as_ref()
                .and_then(|s| s.loaded_models.get(self.running_idx))
                .map(|m| m.name.clone())
                .or_else(|| self.models.get(self.installed_idx).map(|m| m.name.clone())),
            FocusPanel::Installed => self.models.get(self.installed_idx).map(|m| m.name.clone()),
        }
    }

    fn active_tok_per_sec(&self) -> f64 {
        let Some(st) = &self.status else {
            return 0.0;
        };
        if let Some(fm) = &self.focus_model {
            return st
                .usage
                .get(fm)
                .map(|u| u.last_tok_per_sec)
                .unwrap_or(0.0);
        }
        st.usage
            .values()
            .map(|u| u.last_tok_per_sec)
            .fold(0.0f64, f64::max)
    }
}

pub fn find_tokenmaxxing_bin() -> Option<PathBuf> {
    if let Some(home) = dirs::home_dir() {
        for rel in [
            "bin/tokenmaxxing",
            ".local/bin/tokenmaxxing",
            "dev/tokenmaxxing/target/release/tokenmaxxing",
        ] {
            let p = home.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for abs in ["/opt/homebrew/bin/tokenmaxxing", "/usr/local/bin/tokenmaxxing"] {
        let p = PathBuf::from(abs);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn find_tokenmaxxing_config() -> Option<PathBuf> {
    if let Some(home) = dirs::home_dir() {
        for rel in [
            "dev/tokenmaxxing/fleet.toml",
            ".config/tokenmaxxing/fleet.toml",
        ] {
            let p = home.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

#[cfg(unix)]
struct TermGuard {
    orig: libc::termios,
    active: bool,
}

#[cfg(unix)]
impl TermGuard {
    fn enter() -> io::Result<Self> {
        unsafe {
            let mut orig: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(libc::STDIN_FILENO, &mut orig) != 0 {
                return Err(io::Error::last_os_error());
            }
            let mut raw = orig;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO);
            raw.c_cc[libc::VMIN] = 0;
            raw.c_cc[libc::VTIME] = 0;
            if libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &raw) != 0 {
                return Err(io::Error::last_os_error());
            }
            let mut out = io::stdout();
            let _ = write!(out, "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
            let _ = out.flush();
            Ok(Self { orig, active: true })
        }
    }

    fn suspend(&mut self) {
        if !self.active {
            return;
        }
        unsafe {
            let _ = libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &self.orig);
        }
        let mut out = io::stdout();
        let _ = write!(out, "\x1b[?25h\x1b[?1049l\x1b[0m");
        let _ = out.flush();
        self.active = false;
    }

    fn resume(&mut self) {
        if self.active {
            return;
        }
        unsafe {
            let mut raw = self.orig;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO);
            raw.c_cc[libc::VMIN] = 0;
            raw.c_cc[libc::VTIME] = 0;
            let _ = libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &raw);
        }
        let mut out = io::stdout();
        let _ = write!(out, "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
        let _ = out.flush();
        self.active = true;
    }
}

#[cfg(unix)]
impl Drop for TermGuard {
    fn drop(&mut self) {
        self.suspend();
    }
}

#[cfg(unix)]
fn terminal_size() -> (usize, usize) {
    unsafe {
        let mut ws: libc::winsize = std::mem::zeroed();
        if libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) == 0
            && ws.ws_col > 20
            && ws.ws_row > 10
        {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
    }
    (112, 38)
}

#[cfg(not(unix))]
fn terminal_size() -> (usize, usize) {
    (112, 38)
}

async fn poll_state(state: &mut MonitorState) {
    let sock = Config::socket_path();
    state.status = match send_ipc_request_timeout(&sock, &IpcRequest::Status, Duration::from_secs(2))
        .await
    {
        Ok(IpcResponse::Ok { data: Some(v), .. }) => serde_json::from_value(v).ok(),
        _ => None,
    };
    if let Ok(IpcResponse::Ok { data: Some(v), .. }) =
        send_ipc_request_timeout(&sock, &IpcRequest::ListModels, Duration::from_secs(2)).await
    {
        if let Ok(list) = serde_json::from_value::<Vec<ModelEntry>>(v) {
            state.models = list;
        }
    }
    let models_dir = state
        .status
        .as_ref()
        .map(|s| s.models_dir.clone())
        .unwrap_or_else(|| "/".to_string());
    let active_tps = state.active_tok_per_sec();
    state.sys.sample(&models_dir, active_tps);
    state.log_tail = read_log_tail(16, state.focus_model.as_deref());
    state.clamp_selection();
}

fn read_log_tail(max_lines: usize, filter_model: Option<&str>) -> Vec<String> {
    let path = Config::log_dir().join("blackfoldd.log");
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut lines: Vec<String> = text
        .lines()
        .rev()
        .filter(|l| match filter_model {
            Some(m) if !m.is_empty() => l.contains(m),
            _ => true,
        })
        .take(max_lines)
        .map(|s| s.to_string())
        .collect();
    if lines.is_empty() && filter_model.is_some() {
        lines = text
            .lines()
            .rev()
            .take(max_lines.min(4))
            .map(|s| s.to_string())
            .collect();
    }
    lines.into_iter().rev().collect()
}

fn format_uptime(secs: u64) -> String {
    let d = secs / 86400;
    let h = (secs % 86400) / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if d > 0 {
        format!("{d}d {h}h {m}m")
    } else if h > 0 {
        format!("{h}h {m}m {s}s")
    } else if m > 0 {
        format!("{m}m {s}s")
    } else {
        format!("{s}s")
    }
}

fn truncate(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = s.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

fn render_per_core_grid(cores: &[f64], width: usize) -> Vec<String> {
    if cores.is_empty() {
        return Vec::new();
    }
    // Each cell: "C00 ████ 100%" = ~14 chars; fit up to 4 or 8 columns cleanly.
    let cols = (width / 15).clamp(2, 8);
    let mut lines = Vec::new();
    for chunk in cores.chunks(cols) {
        let mut row = String::from("  ");
        for (idx_in_row, &pct) in chunk.iter().enumerate() {
            let core_id = lines.len() * cols + idx_in_row;
            let bar = color_bar(pct / 100.0, 4, heat_color(pct));
            row.push_str(&format!(
                "\x1b[90mC{:<2}\x1b[0m {} {:>3.0}%  ",
                core_id, bar, pct
            ));
        }
        lines.push(row);
    }
    lines
}

fn render_frame(state: &MonitorState, interactive: bool) -> String {
    let (cols, rows) = terminal_size();
    let w = cols.clamp(72, 160);
    let rule = "─".repeat(w);
    let mut buf = String::with_capacity(8192);

    if interactive {
        buf.push_str("\x1b[H\x1b[2J");
    }

    // ── Header ───────────────────────────────────────────────────────────────
    if let Some(st) = &state.status {
        let mode_badge = if let Some(fm) = &state.focus_model {
            format!("  \x1b[1;46;30m MODEL FOCUS: {} \x1b[0m", truncate(fm, 34))
        } else {
            String::new()
        };
        buf.push_str(&format!(
            "\x1b[1;45;97m BLACKFOLD MONITOR \x1b[0m{}  \x1b[1;32m● ONLINE\x1b[0m  v{} · pid {} · up {} · http://{}\r\n",
            mode_badge,
            st.version,
            st.pid,
            format_uptime(st.uptime_secs),
            if state.http_addr.is_empty() {
                "disabled"
            } else {
                &state.http_addr
            }
        ));
    } else {
        buf.push_str(
            "\x1b[1;45;97m BLACKFOLD MONITOR \x1b[0m  \x1b[1;31m● OFFLINE\x1b[0m  (blackfoldd not reachable — run `blackfold serve`)\r\n",
        );
    }
    buf.push_str(&format!("\x1b[90m{}\x1b[0m\r\n", rule));

    // ── btop-style Hardware Telemetry: CPU + GPU Braille Graphs ──────────────
    let spark_w = ((w.saturating_sub(42)) / 2).clamp(16, 36);
    let cpu_spark = braille_sparkline(&state.sys.cpu_hist, spark_w, 100.0);
    let gpu_spark = braille_sparkline(&state.sys.gpu_hist, spark_w, 100.0);
    let cpu_col = heat_color(state.sys.cpu_total_pct);
    let gpu_col = heat_color(state.sys.gpu.device_util_pct);

    let cpu_label = state
        .status
        .as_ref()
        .map(|s| truncate(&s.hardware.cpu_brand, 20))
        .unwrap_or_else(|| "CPU".to_string());
    buf.push_str(&format!(
        "  \x1b[1mCPU\x1b[0m {:<18} {}{:>5.1}%\x1b[0m  {}{}\x1b[0m  \x1b[90mload {:.2} {:.2} {:.2}\x1b[0m\r\n",
        cpu_label,
        cpu_col,
        state.sys.cpu_total_pct,
        cpu_col,
        cpu_spark,
        state.sys.load_avg[0],
        state.sys.load_avg[1],
        state.sys.load_avg[2],
    ));

    if state.sys.gpu.available {
        let gpu_tag = if state.sys.gpu.cores > 0 {
            format!("{} ({}c)", truncate(&state.sys.gpu.model, 12), state.sys.gpu.cores)
        } else {
            truncate(&state.sys.gpu.model, 18)
        };
        buf.push_str(&format!(
            "  \x1b[1mGPU\x1b[0m {:<18} {}{:>5.1}%\x1b[0m  {}{}\x1b[0m  \x1b[90mrnd:{:.0}% til:{:.0}% vram:{}/{}\x1b[0m\r\n",
            gpu_tag,
            gpu_col,
            state.sys.gpu.device_util_pct,
            gpu_col,
            gpu_spark,
            state.sys.gpu.renderer_util_pct,
            state.sys.gpu.tiler_util_pct,
            format_bytes(state.sys.gpu.in_use_bytes),
            format_bytes(state.sys.gpu.alloc_bytes),
        ));
    }

    // Per-core CPU utilization grid (btop-style)
    if rows >= 30 && !state.sys.per_core_pct.is_empty() {
        for line in render_per_core_grid(&state.sys.per_core_pct, w) {
            buf.push_str(&line);
            buf.push_str("\r\n");
        }
    }

    // ── Unified Memory / Weight Page-Cache + Disk + Network Row ──────────────
    let mem = &state.sys.mem;
    if mem.total_bytes > 0 {
        let used = mem
            .wired_bytes
            .saturating_add(mem.active_bytes)
            .saturating_add(mem.compressed_bytes);
        let mem_ratio = used as f64 / mem.total_bytes as f64;
        let bar_w = (w / 5).clamp(14, 26);
        let cache_ratio = mem.cached_bytes as f64 / mem.total_bytes as f64;
        buf.push_str(&format!(
            "  \x1b[1mMEM\x1b[0m [{}] {} / {}  \x1b[36mWired:\x1b[0m {}  \x1b[32mCached(mmap):\x1b[0m {} ({:.0}%)  \x1b[33mComp:\x1b[0m {}  \x1b[90mFree:\x1b[0m {}\r\n",
            color_bar(mem_ratio, bar_w, heat_color(mem_ratio * 100.0)),
            format_bytes(used),
            format_bytes(mem.total_bytes),
            format_bytes(mem.wired_bytes),
            format_bytes(mem.cached_bytes),
            cache_ratio * 100.0,
            format_bytes(mem.compressed_bytes),
            format_bytes(mem.free_bytes),
        ));
    }

    let disk_pct = if state.sys.disk.total_bytes > 0 {
        (state.sys.disk.used_bytes as f64 / state.sys.disk.total_bytes as f64) * 100.0
    } else {
        0.0
    };
    let swap_str = if mem.swap_total_bytes > 0 {
        format!(
            "Swap {}/{}",
            format_bytes(mem.swap_used_bytes),
            format_bytes(mem.swap_total_bytes)
        )
    } else {
        "Swap 0 B".to_string()
    };
    buf.push_str(&format!(
        "  \x1b[1mI/O\x1b[0m \x1b[90mModels Disk:\x1b[0m {} free ({:.0}% used)  ·  \x1b[90m{}\x1b[0m  ·  \x1b[1mNET\x1b[0m \x1b[36m↓{}\x1b[0m \x1b[35m↑{}\x1b[0m  \x1b[90mlo0:{}\x1b[0m\r\n",
        format_bytes(state.sys.disk.free_bytes),
        disk_pct,
        swap_str,
        format_rate(state.sys.net.rx_bytes_per_sec),
        format_rate(state.sys.net.tx_bytes_per_sec),
        format_rate(state.sys.net.lo_bytes_per_sec),
    ));
    buf.push_str(&format!("\x1b[90m{}\x1b[0m\r\n", rule));

    // ── Model Focus Mode (one-off model monitor!) OR Full Service View ───────
    if let Some(focus_name) = &state.focus_model {
        let loaded = state
            .status
            .as_ref()
            .and_then(|s| s.loaded_models.iter().find(|m| m.name == *focus_name));
        let usage = state
            .status
            .as_ref()
            .and_then(|s| s.usage.get(focus_name))
            .cloned()
            .unwrap_or_default();
        let entry = state.models.iter().find(|m| m.name == *focus_name);

        let max_tps = state
            .sys
            .tps_hist
            .iter()
            .copied()
            .fold(10.0f64, f64::max);
        let tps_spark = braille_sparkline(&state.sys.tps_hist, spark_w, max_tps);

        buf.push_str(&format!(
            "  \x1b[1;36m▸ MODEL USAGE FOCUS: {}\x1b[0m\r\n",
            focus_name
        ));
        if let Some(m) = loaded {
            let ttl = match m.idle_remaining_secs {
                None => "pinned".to_string(),
                Some(s) if s >= 60 => format!("{}m left", s / 60),
                Some(s) => format!("{s}s left"),
            };
            buf.push_str(&format!(
                "    \x1b[32m● LOADED\x1b[0m  backend={}  format={}  pid={}  rss={}  ttl={}  endpoint={}\r\n",
                m.backend,
                m.format,
                m.pid,
                format_bytes(m.rss_bytes),
                ttl,
                m.endpoint
            ));
        } else if let Some(e) = entry {
            buf.push_str(&format!(
                "    \x1b[33m○ STANDBY (not in RAM)\x1b[0m  backend={}  format={}  disk={}  fit={}  (press [l] to load)\r\n",
                e.backend,
                e.format,
                format_bytes(e.size_bytes),
                e.verdict
            ));
        } else {
            buf.push_str("    \x1b[31m✕ Model not found in local store\x1b[0m\r\n");
        }

        buf.push_str(&format!(
            "    \x1b[1mSpeed:\x1b[0m \x1b[32m{:>6.1} tok/s\x1b[0m  \x1b[32m{}\x1b[0m  \x1b[1mTTFT:\x1b[0m {:.0} ms  \x1b[1mLast Lat:\x1b[0m {:.0} ms\r\n",
            usage.last_tok_per_sec,
            tps_spark,
            usage.last_ttft_ms,
            usage.last_latency_ms
        ));
        buf.push_str(&format!(
            "    \x1b[1mTraffic:\x1b[0m active={}  total_req={}  errors={}  prompt_tok={}  gen_tok={}  last_api={}\r\n",
            usage.requests_active,
            usage.requests_total,
            usage.errors_total,
            usage.prompt_tokens,
            usage.completion_tokens,
            if usage.last_endpoint.is_empty() {
                "-"
            } else {
                &usage.last_endpoint
            }
        ));
    } else {
        // Running models + live per-model usage
        let run_title_style = if state.focus == FocusPanel::Running && interactive {
            "\x1b[1;36m▸ RUNNING MODELS (blackfoldd)\x1b[0m"
        } else {
            "\x1b[1m  RUNNING MODELS (blackfoldd)\x1b[0m"
        };
        buf.push_str(&format!("{}\r\n", run_title_style));
        let loaded = state
            .status
            .as_ref()
            .map(|s| s.loaded_models.as_slice())
            .unwrap_or(&[]);
        if loaded.is_empty() {
            buf.push_str("    \x1b[90m(none loaded — select an installed model below and press [l] to load, [Enter] to chat, or [f] to focus)\x1b[0m\r\n");
        } else {
            buf.push_str(&format!(
                "    \x1b[90m{:<30} {:<10} {:>8} {:>9} {:>9} {:>8} {:>9}\x1b[0m\r\n",
                "MODEL", "BACKEND", "RSS", "REQS(ACT)", "TOK/S", "TTFT", "IDLE TTL"
            ));
            for (i, m) in loaded.iter().enumerate() {
                let u: ModelUsageStats = state
                    .status
                    .as_ref()
                    .and_then(|s| s.usage.get(&m.name))
                    .cloned()
                    .unwrap_or_default();
                let ttl = match m.idle_remaining_secs {
                    None => "pinned".to_string(),
                    Some(s) if s >= 60 => format!("{}m left", s / 60),
                    Some(s) => format!("{s}s left"),
                };
                let req_col = format!("{}({})", u.requests_total, u.requests_active);
                let tps_col = if u.last_tok_per_sec > 0.0 {
                    format!("{:.1} t/s", u.last_tok_per_sec)
                } else {
                    "-".to_string()
                };
                let ttft_col = if u.last_ttft_ms > 0.0 {
                    format!("{:.0}ms", u.last_ttft_ms)
                } else {
                    "-".to_string()
                };
                let selected =
                    interactive && state.focus == FocusPanel::Running && i == state.running_idx;
                if selected {
                    buf.push_str(&format!(
                        "  \x1b[7m> {:<30} {:<10} {:>8} {:>9} {:>9} {:>8} {:>9}\x1b[0m\r\n",
                        truncate(&m.name, 30),
                        truncate(&m.backend.to_string(), 10),
                        format_bytes(m.rss_bytes),
                        req_col,
                        tps_col,
                        ttft_col,
                        ttl,
                    ));
                } else {
                    buf.push_str(&format!(
                        "    \x1b[32m●\x1b[0m {:<28} {:<10} {:>8} {:>9} {:>9} {:>8} {:>9}\r\n",
                        truncate(&m.name, 28),
                        truncate(&m.backend.to_string(), 10),
                        format_bytes(m.rss_bytes),
                        req_col,
                        tps_col,
                        ttft_col,
                        ttl,
                    ));
                }
            }
        }

        // Installed models section
        let inst_title_style = if state.focus == FocusPanel::Installed && interactive {
            "\x1b[1;36m▸ INSTALLED MODELS\x1b[0m"
        } else {
            "\x1b[1m  INSTALLED MODELS\x1b[0m"
        };
        buf.push_str(&format!("\r\n{}\r\n", inst_title_style));
        if state.models.is_empty() {
            buf.push_str("    \x1b[90m(no models installed — run `blackfold pull <org/repo>`)\x1b[0m\r\n");
        } else {
            buf.push_str(&format!(
                "    \x1b[90m{:<36} {:<14} {:>9} {:<12} {:<8} {}\x1b[0m\r\n",
                "MODEL", "FORMAT", "SIZE", "BACKEND", "FIT", "REQS"
            ));
            let max_show = rows.saturating_sub(28).clamp(3, 8);
            let start = if state.installed_idx >= max_show {
                state.installed_idx + 1 - max_show
            } else {
                0
            };
            for (i, m) in state.models.iter().enumerate().skip(start).take(max_show) {
                let selected =
                    interactive && state.focus == FocusPanel::Installed && i == state.installed_idx;
                let verdict_str = m.verdict.to_string();
                let vcolor = match verdict_str.as_str() {
                    "OPTIMAL" | "GOOD" => "\x1b[32m",
                    "WARNING" | "TIGHT" => "\x1b[33m",
                    _ => "\x1b[31m",
                };
                let reqs = state
                    .status
                    .as_ref()
                    .and_then(|s| s.usage.get(&m.name))
                    .map(|u| u.requests_total)
                    .unwrap_or(0);
                if selected {
                    buf.push_str(&format!(
                        "  \x1b[7m> {:<36} {:<14} {:>9} {:<12} {:<8} {}\x1b[0m\r\n",
                        truncate(&m.name, 36),
                        truncate(&m.format.to_string(), 14),
                        format_bytes(m.size_bytes),
                        truncate(&m.backend.to_string(), 12),
                        verdict_str,
                        reqs,
                    ));
                } else {
                    buf.push_str(&format!(
                        "    {:<36} {:<14} {:>9} {:<12} {}{:<8}\x1b[0m {}\r\n",
                        truncate(&m.name, 36),
                        truncate(&m.format.to_string(), 14),
                        format_bytes(m.size_bytes),
                        truncate(&m.backend.to_string(), 12),
                        vcolor,
                        verdict_str,
                        reqs,
                    ));
                }
            }
        }
    }

    // ── Local Inference Process Table (btop-style) ───────────────────────────
    if !state.sys.procs.is_empty() {
        buf.push_str("\r\n\x1b[1m  LOCAL AI / INFERENCE PROCESSES\x1b[0m\r\n");
        buf.push_str(&format!(
            "    \x1b[90m{:>7}  {:<28} {:>10}  {:>7}\x1b[0m\r\n",
            "PID", "PROCESS", "RSS", "CPU%"
        ));
        let max_p = if state.focus_model.is_some() { 6 } else { 4 };
        for p in state.sys.procs.iter().take(max_p) {
            let ccol = heat_color(p.cpu_pct);
            buf.push_str(&format!(
                "    {:>7}  {:<28} {:>10}  {}{:>6.1}%\x1b[0m\r\n",
                p.pid,
                truncate(&p.name, 28),
                format_bytes(p.rss_bytes),
                ccol,
                p.cpu_pct
            ));
        }
    }

    // ── Recent Daemon Logs ───────────────────────────────────────────────────
    let log_budget = if state.focus_model.is_some() { 6 } else { 4 };
    buf.push_str("\r\n\x1b[1m  RECENT DAEMON LOGS\x1b[0m \x1b[90m(~/.blackfold/logs/blackfoldd.log)\x1b[0m\r\n");
    if state.log_tail.is_empty() {
        buf.push_str("    \x1b[90m(no log entries yet)\x1b[0m\r\n");
    } else {
        let skip = state.log_tail.len().saturating_sub(log_budget);
        for line in state.log_tail.iter().skip(skip) {
            buf.push_str(&format!(
                "    \x1b[90m{}\x1b[0m\r\n",
                truncate(line, w.saturating_sub(6))
            ));
        }
    }

    if interactive {
        buf.push_str(&format!("\r\n\x1b[90m{}\x1b[0m\r\n", rule));
        if !state.toast.is_empty() {
            buf.push_str(&format!(
                "  \x1b[33m{}\x1b[0m\r\n",
                truncate(&state.toast, w - 4)
            ));
        }
        let focus_hint = if state.focus_model.is_some() {
            "\x1b[1m[f]\x1b[0m All Models"
        } else {
            "\x1b[1m[f]\x1b[0m Focus Model"
        };
        let tm_hint = if state.tokenmaxxing_bin.is_some() {
            "  \x1b[1m[t]\x1b[0m Remote Fleet"
        } else {
            ""
        };
        buf.push_str(&format!(
            "  \x1b[1m[↑/↓]\x1b[0m Select  \x1b[1m[Tab]\x1b[0m Panel  {}  \x1b[1m[Enter/c]\x1b[0m Chat  \x1b[1m[l]\x1b[0m Load  \x1b[1m[x]\x1b[0m Unload  \x1b[1m[X]\x1b[0m Stop All  \x1b[1m[p]\x1b[0m P2P{}  \x1b[1m[r]\x1b[0m Refresh  \x1b[1m[q]\x1b[0m Quit\r\n",
            focus_hint, tm_hint
        ));
    }
    buf
}

#[cfg(unix)]
fn read_key_nonblocking() -> Option<Vec<u8>> {
    let mut pfd = libc::pollfd {
        fd: libc::STDIN_FILENO,
        events: libc::POLLIN,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, 80) };
    if rc <= 0 || (pfd.revents & libc::POLLIN) == 0 {
        return None;
    }
    let mut buf = [0u8; 8];
    let n = io::stdin().read(&mut buf).ok()?;
    if n == 0 {
        return None;
    }
    Some(buf[..n].to_vec())
}

pub async fn cmd_monitor(interval_secs: u64, model: Option<String>, once: bool) -> Result<()> {
    let mut state = MonitorState::new(model);
    // Tiny pause on `--once` so the CPU/Net delta is non-zero.
    if once {
        tokio::time::sleep(Duration::from_millis(120)).await;
    }
    poll_state(&mut state).await;

    if once || !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        let frame = render_frame(&state, false);
        print!("{frame}");
        io::stdout().flush()?;
        return Ok(());
    }

    #[cfg(not(unix))]
    {
        let frame = render_frame(&state, false);
        print!("{frame}");
        io::stdout().flush()?;
        return Ok(());
    }

    #[cfg(unix)]
    {
        let mut guard = TermGuard::enter()?;
        let interval = Duration::from_secs(interval_secs.max(1));
        let mut last_poll = Instant::now();
        let mut dirty = true;

        loop {
            if last_poll.elapsed() >= interval {
                poll_state(&mut state).await;
                last_poll = Instant::now();
                dirty = true;
            }
            if dirty {
                let frame = render_frame(&state, true);
                let mut out = io::stdout();
                let _ = out.write_all(frame.as_bytes());
                let _ = out.flush();
                dirty = false;
            }

            let Some(bytes) = read_key_nonblocking() else {
                continue;
            };

            if bytes.len() >= 3 && bytes[0] == 0x1b && bytes[1] == b'[' {
                match bytes[2] {
                    b'A' => {
                        match state.focus {
                            FocusPanel::Running => {
                                state.running_idx = state.running_idx.saturating_sub(1);
                            }
                            FocusPanel::Installed => {
                                state.installed_idx = state.installed_idx.saturating_sub(1);
                            }
                        }
                        dirty = true;
                    }
                    b'B' => {
                        match state.focus {
                            FocusPanel::Running => state.running_idx += 1,
                            FocusPanel::Installed => state.installed_idx += 1,
                        }
                        state.clamp_selection();
                        dirty = true;
                    }
                    _ => {}
                }
                continue;
            }

            match bytes[0] {
                b'q' | b'Q' | 0x03 | 0x1b => break,
                b'\t' => {
                    state.focus = match state.focus {
                        FocusPanel::Running => FocusPanel::Installed,
                        FocusPanel::Installed => FocusPanel::Running,
                    };
                    state.clamp_selection();
                    dirty = true;
                }
                b'f' | b'F' => {
                    if state.focus_model.is_some() {
                        state.focus_model = None;
                        state.toast = "Switched to full blackfoldd view".to_string();
                    } else if let Some(name) = state.selected_model_name() {
                        state.focus_model = Some(name.clone());
                        state.toast = format!("Focused on model: {name}");
                    }
                    poll_state(&mut state).await;
                    last_poll = Instant::now();
                    dirty = true;
                }
                b'k' => {
                    match state.focus {
                        FocusPanel::Running => {
                            state.running_idx = state.running_idx.saturating_sub(1);
                        }
                        FocusPanel::Installed => {
                            state.installed_idx = state.installed_idx.saturating_sub(1);
                        }
                    }
                    dirty = true;
                }
                b'j' => {
                    match state.focus {
                        FocusPanel::Running => state.running_idx += 1,
                        FocusPanel::Installed => state.installed_idx += 1,
                    }
                    state.clamp_selection();
                    dirty = true;
                }
                b'r' | b'R' => {
                    state.toast = "Refreshing…".to_string();
                    poll_state(&mut state).await;
                    last_poll = Instant::now();
                    state.toast.clear();
                    dirty = true;
                }
                b'l' | b'L' => {
                    if let Some(name) = state.selected_model_name() {
                        state.toast = format!("Loading {name}…");
                        let frame = render_frame(&state, true);
                        let _ = io::stdout().write_all(frame.as_bytes());
                        let _ = io::stdout().flush();
                        let res = send_ipc_request_timeout(
                            &Config::socket_path(),
                            &IpcRequest::LoadModel {
                                name: name.clone(),
                                keep_alive_secs: None,
                                context_length: None,
                            },
                            Duration::from_secs(180),
                        )
                        .await;
                        state.toast = match res {
                            Ok(IpcResponse::Ok { .. }) => format!("Loaded {name}"),
                            Ok(IpcResponse::Error { message, .. }) => {
                                format!("Load error: {message}")
                            }
                            Err(e) => format!("Load failed: {e}"),
                        };
                        poll_state(&mut state).await;
                        last_poll = Instant::now();
                        dirty = true;
                    }
                }
                b'x' => {
                    let target = state.focus_model.clone().or_else(|| {
                        state
                            .status
                            .as_ref()
                            .and_then(|s| s.loaded_models.get(state.running_idx))
                            .map(|m| m.name.clone())
                    });
                    if let Some(name) = target {
                        let _ = send_ipc_request_timeout(
                            &Config::socket_path(),
                            &IpcRequest::StopModel {
                                name: Some(name.clone()),
                                all: false,
                            },
                            Duration::from_secs(10),
                        )
                        .await;
                        state.toast = format!("Unloaded {name}");
                        poll_state(&mut state).await;
                        last_poll = Instant::now();
                        dirty = true;
                    }
                }
                b'X' => {
                    let _ = send_ipc_request_timeout(
                        &Config::socket_path(),
                        &IpcRequest::StopModel {
                            name: None,
                            all: true,
                        },
                        Duration::from_secs(10),
                    )
                    .await;
                    state.toast = "Stopped all running models".to_string();
                    poll_state(&mut state).await;
                    last_poll = Instant::now();
                    dirty = true;
                }
                b'p' | b'P' => {
                    if let Some(st) = &state.status {
                        let next = !st.p2p.seeding_enabled;
                        let _ = send_ipc_request_timeout(
                            &Config::socket_path(),
                            &IpcRequest::P2pSetSeeding { enabled: next },
                            Duration::from_secs(10),
                        )
                        .await;
                        state.toast = format!(
                            "P2P Seeding {}",
                            if next { "enabled" } else { "disabled" }
                        );
                        poll_state(&mut state).await;
                        last_poll = Instant::now();
                        dirty = true;
                    }
                }
                b'\r' | b'\n' | b'c' | b'C' => {
                    if let Some(name) = state.selected_model_name() {
                        guard.suspend();
                        let self_bin = std::env::current_exe()
                            .unwrap_or_else(|_| PathBuf::from("blackfold"));
                        println!(
                            "Opening Blackfold chat with {name} (type /exit or Ctrl-D to return to monitor)…\n"
                        );
                        let _ = Command::new(self_bin).args(["run", &name]).status();
                        guard.resume();
                        poll_state(&mut state).await;
                        last_poll = Instant::now();
                        state.toast = format!("Returned from chat ({name})");
                        dirty = true;
                    }
                }
                b't' | b'T' => {
                    if let Some(tm_bin) = state.tokenmaxxing_bin.clone() {
                        guard.suspend();
                        let mut cmd = Command::new(&tm_bin);
                        if let Some(cfg) = find_tokenmaxxing_config() {
                            cmd.arg("--config").arg(cfg);
                        }
                        let _ = cmd.status();
                        guard.resume();
                        poll_state(&mut state).await;
                        last_poll = Instant::now();
                        state.toast = "Returned from remote fleet monitor".to_string();
                        dirty = true;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}
