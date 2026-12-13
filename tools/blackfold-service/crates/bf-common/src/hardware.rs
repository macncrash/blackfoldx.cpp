use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub total_ram_bytes: u64,
    pub recommended_model_budget_bytes: u64,
    pub is_apple_silicon: bool,
    pub has_metal: bool,
    pub has_cuda: bool,
    pub available_backends: Vec<String>,
}

impl HardwareInfo {
    pub fn probe(max_memory_fraction: f64) -> Self {
        let os = std::env::consts::OS.to_string();
        let arch = std::env::consts::ARCH.to_string();
        let is_apple_silicon = os == "macos" && arch == "aarch64";
        let has_metal = is_apple_silicon || os == "macos";
        let cpu_brand = probe_cpu_brand();
        let total_ram_bytes = probe_total_ram_bytes();
        let clamped_frac = max_memory_fraction.clamp(0.25, 0.90);
        let recommended_model_budget_bytes =
            ((total_ram_bytes as f64) * clamped_frac) as u64;
        let has_cuda = probe_cuda();
        let available_backends = discover_backends();

        Self {
            os,
            arch,
            cpu_brand,
            total_ram_bytes,
            recommended_model_budget_bytes,
            is_apple_silicon,
            has_metal,
            has_cuda,
            available_backends,
        }
    }

    pub fn human_ram(&self) -> String {
        format_bytes(self.total_ram_bytes)
    }

    pub fn human_budget(&self) -> String {
        format_bytes(self.recommended_model_budget_bytes)
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{} B", bytes)
    }
}

fn probe_cpu_brand() -> String {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    return s;
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("model name") {
                    if let Some((_, val)) = rest.split_once(':') {
                        let s = val.trim().to_string();
                        if !s.is_empty() {
                            return s;
                        }
                    }
                }
            }
        }
    }
    format!("{} {}", std::env::consts::OS, std::env::consts::ARCH)
}

fn probe_total_ram_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut memsize: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = b"hw.memsize\0";
        // SAFETY: standard macOS sysctlbyname call with valid output pointer & length.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr() as *const libc::c_char,
                &mut memsize as *mut u64 as *mut libc::c_void,
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && memsize > 0 {
            return memsize;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb_str = rest.trim().split_whitespace().next().unwrap_or("0");
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        return kb * 1024;
                    }
                }
            }
        }
    }
    // Safe fallback if sysctl/proc fails (16 GiB).
    16 * 1024 * 1024 * 1024
}

fn probe_cuda() -> bool {
    Command::new("nvidia-smi")
        .arg("-L")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn discover_backends() -> Vec<String> {
    let mut found = Vec::new();
    for (name, candidates) in [
        (
            "llama-server",
            &["llama-server", "/opt/homebrew/bin/llama-server", "/usr/local/bin/llama-server"][..],
        ),
        (
            "blackfold-worker",
            &[
                "blackfold-worker",
                "/usr/local/bin/blackfold-worker",
                "/opt/homebrew/bin/blackfold-worker",
            ][..],
        ),
        (
            "mlx-lm",
            &["mlx_lm.server", "/opt/homebrew/bin/mlx_lm.server"][..],
        ),
    ] {
        if candidates.iter().any(|c| which_exists(c)) {
            found.push(name.to_string());
        }
    }
    found
}

pub fn which_exists(bin: &str) -> bool {
    let p = std::path::Path::new(bin);
    if p.is_absolute() {
        return p.is_file();
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if dir.join(bin).is_file() {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_nonzero_ram() {
        let hw = HardwareInfo::probe(0.75);
        assert!(hw.total_ram_bytes > 0);
        assert!(hw.recommended_model_budget_bytes <= hw.total_ram_bytes);
        assert!(!hw.cpu_brand.is_empty());
    }

    #[test]
    fn format_bytes_human() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(10 * 1024 * 1024), "10.0 MiB");
        assert_eq!(format_bytes(4 * 1024 * 1024 * 1024), "4.00 GiB");
    }
}
