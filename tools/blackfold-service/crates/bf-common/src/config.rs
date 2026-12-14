use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// Primary common directory where migrated and downloaded models live.
    /// Defaults to `~/Models/blackfold` (matching omlx-paths neutral `~/Models` root).
    pub models_dir: PathBuf,

    /// Additional read-only model search roots (e.g. `~/.cache/huggingface/hub`, `~/Models`).
    #[serde(default = "default_extra_roots")]
    pub extra_roots: Vec<PathBuf>,

    /// Default idle auto-unload timeout in seconds (0 = never unload).
    #[serde(default = "default_keep_alive_secs")]
    pub keep_alive_secs: u64,

    /// Maximum fraction of system RAM allowed for loaded models (default 0.75 on Apple Silicon).
    #[serde(default = "default_max_memory_fraction")]
    pub max_memory_fraction: f64,

    /// Base TCP port for supervised local model workers (always bound to 127.0.0.1).
    #[serde(default = "default_worker_base_port")]
    pub worker_base_port: u16,

    /// Loopback HTTP listen address for the OpenAI + Ollama drop-in gateway
    /// (default `127.0.0.1:11434`; set to `""` to disable).
    #[serde(default = "default_http_listen_addr")]
    pub http_listen_addr: String,

    /// Optional explicit binary paths (auto-discovered on PATH if None).
    #[serde(default)]
    pub backends: BackendPaths,

    /// Opt-in P2P (PirateFace / OpenFace BEP-52 BitTorrent) configuration.
    #[serde(default)]
    pub p2p: P2pConfig,

    /// Friendly short aliases (e.g. "qwen2.5:0.5b" -> "qwen2.5-0.5b-instruct").
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BackendPaths {
    pub blackfold_worker: Option<PathBuf>,
    pub blackfold_router: Option<PathBuf>,
    pub llama_server: Option<PathBuf>,
    pub omlx_server: Option<PathBuf>,
    pub mlx_lm_server: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct P2pConfig {
    /// Disabled by default — user must opt in to seeding or P2P downloads.
    #[serde(default)]
    pub seeding_enabled: bool,

    /// Allow PirateFace (`pf://` / `pirateface.co`) protocol & tracker.
    #[serde(default = "default_true")]
    pub pirateface_enabled: bool,

    /// Allow OpenFace (`of://` / `openface.co`) BEP-52 + BEP-19 protocol.
    #[serde(default = "default_true")]
    pub openface_enabled: bool,

    /// TCP listen port for the built-in BEP-52 seeder (0 = ephemeral / default 6889).
    #[serde(default = "default_p2p_port")]
    pub listen_port: u16,

    /// Maximum upload rate in KiB/s (0 = unlimited).
    #[serde(default)]
    pub max_upload_kib_s: u64,

    /// Models explicitly opted into zero-copy seeding (by canonical model name).
    #[serde(default)]
    pub seeded_models: Vec<String>,
}

impl Default for P2pConfig {
    fn default() -> Self {
        Self {
            seeding_enabled: false,
            pirateface_enabled: true,
            openface_enabled: true,
            listen_port: default_p2p_port(),
            max_upload_kib_s: 0,
            seeded_models: Vec::new(),
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_keep_alive_secs() -> u64 {
    300
}

fn default_max_memory_fraction() -> f64 {
    0.75
}

fn default_worker_base_port() -> u16 {
    11440
}

fn default_http_listen_addr() -> String {
    if let Ok(v) = std::env::var("BLACKFOLD_HTTP_ADDR") {
        return v.trim().to_string();
    }
    "127.0.0.1:11434".to_string()
}

fn default_p2p_port() -> u16 {
    6889
}

fn default_extra_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(hf_hub) = std::env::var("HF_HUB_CACHE") {
        if !hf_hub.is_empty() {
            roots.push(PathBuf::from(hf_hub));
        }
    } else if let Ok(hf_home) = std::env::var("HF_HOME") {
        if !hf_home.is_empty() {
            roots.push(PathBuf::from(hf_home).join("hub"));
        }
    } else if let Some(home) = dirs::home_dir() {
        roots.push(home.join(".cache/huggingface/hub"));
    }
    if let Ok(omlx) = std::env::var("OMLX_MODELS_ROOT") {
        if !omlx.is_empty() {
            roots.push(PathBuf::from(omlx));
        }
    }
    roots
}

impl Default for Config {
    fn default() -> Self {
        let models_dir = std::env::var_os("BLACKFOLD_MODELS_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| dirs::home_dir().map(|h| h.join("Models/blackfold")))
            .unwrap_or_else(|| PathBuf::from("/tmp/blackfold-models"));

        Self {
            models_dir,
            extra_roots: default_extra_roots(),
            keep_alive_secs: default_keep_alive_secs(),
            max_memory_fraction: default_max_memory_fraction(),
            worker_base_port: default_worker_base_port(),
            http_listen_addr: default_http_listen_addr(),
            backends: BackendPaths::default(),
            p2p: P2pConfig::default(),
            aliases: BTreeMap::new(),
        }
    }
}

impl Config {
    pub fn state_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("BLACKFOLD_HOME") {
            if !dir.is_empty() {
                return PathBuf::from(dir);
            }
        }
        dirs::home_dir()
            .map(|h| h.join(".blackfold"))
            .unwrap_or_else(|| PathBuf::from("/tmp/blackfold-state"))
    }

    pub fn config_path() -> PathBuf {
        Self::state_dir().join("config.toml")
    }

    pub fn socket_path() -> PathBuf {
        Self::state_dir().join("service.sock")
    }

    pub fn pid_path() -> PathBuf {
        Self::state_dir().join("blackfoldd.pid")
    }

    pub fn log_dir() -> PathBuf {
        Self::state_dir().join("logs")
    }

    pub fn torrent_dir() -> PathBuf {
        Self::state_dir().join("torrents")
    }

    pub fn load() -> Result<Self> {
        let path = Self::config_path();
        if !path.exists() {
            let cfg = Self::default();
            return Ok(cfg);
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading config {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("parsing config {}", path.display()))?;
        Ok(cfg)
    }

    pub fn save(&self) -> Result<()> {
        let state_dir = Self::state_dir();
        ensure_private_dir(&state_dir)?;
        let path = Self::config_path();
        let serialized = toml::to_string_pretty(self).context("serializing config")?;
        write_atomic_private(&path, serialized.as_bytes())
    }
}

/// Atomically write a file using a unique sibling temp file (`O_CREAT|O_EXCL`, mode 0600 on Unix),
/// `sync_all`, and rename — never follows an existing symlink at `dest`.
pub fn write_atomic_private(dest: &Path, data: &[u8]) -> Result<()> {
    use std::io::Write;
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name = dest
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "tmp".to_string());
    let tmp = parent.join(format!(".{file_name}.{pid}.{nanos}.tmp"));

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts
        .open(&tmp)
        .with_context(|| format!("creating temp file {}", tmp.display()))?;
    if let Err(e) = f.write_all(data).and_then(|_| f.sync_all()) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("writing temp file {}", tmp.display()));
    }
    drop(f);
    std::fs::rename(&tmp, dest).with_context(|| {
        let _ = std::fs::remove_file(&tmp);
        format!("renaming {} -> {}", tmp.display(), dest.display())
    })?;
    Ok(())
}

/// Create a directory with mode 0700 on Unix so sockets/tokens stay owner-only.
pub fn ensure_private_dir(path: &Path) -> Result<()> {
    std::fs::create_dir_all(path)
        .with_context(|| format!("creating directory {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
            .with_context(|| format!("chmod 0700 {}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrip_toml() {
        let mut cfg = Config::default();
        cfg.aliases
            .insert("qwen".into(), "qwen2.5-0.5b-instruct".into());
        cfg.p2p.seeding_enabled = true;
        let text = toml::to_string_pretty(&cfg).unwrap();
        let parsed: Config = toml::from_str(&text).unwrap();
        assert_eq!(parsed.keep_alive_secs, 300);
        assert!(parsed.p2p.seeding_enabled);
        assert_eq!(
            parsed.aliases.get("qwen").map(String::as_str),
            Some("qwen2.5-0.5b-instruct")
        );
    }
}
