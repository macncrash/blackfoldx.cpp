use anyhow::{anyhow, bail, Context, Result};
use bf_common::config::Config;
use bf_common::format::{BackendKind, CompatibilityVerdict};
use bf_common::hardware::{format_bytes, which_exists, HardwareInfo};
use bf_common::ipc::LoadedModelInfo;
use bf_common::store::{ModelEntry, ModelStore};
use chrono::{DateTime, Utc};
use std::collections::{BTreeMap, HashSet};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

pub struct ManagedWorker {
    pub entry: ModelEntry,
    pub child: Child,
    pub pid: u32,
    pub port: u16,
    pub started_at: DateTime<Utc>,
    pub last_used_at: DateTime<Utc>,
    pub keep_alive_secs: u64,
    pub exited: bool,
}

pub struct PendingSpawn {
    pub entry: ModelEntry,
    pub child: Child,
    pub pid: u32,
    pub port: u16,
    pub keep_alive_secs: u64,
    pub log_path: PathBuf,
}

pub struct Supervisor {
    pub config: Config,
    pub hw: HardwareInfo,
    workers: BTreeMap<String, ManagedWorker>,
    used_ports: HashSet<u16>,
    http: reqwest::Client,
}

impl Supervisor {
    pub fn new(config: Config, hw: HardwareInfo) -> Self {
        // Always bypass HTTP_PROXY / ALL_PROXY for loopback 127.0.0.1 worker probes!
        let http = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(3))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            config,
            hw,
            workers: BTreeMap::new(),
            used_ports: HashSet::new(),
            http,
        }
    }

    pub fn http_client(&self) -> reqwest::Client {
        self.http.clone()
    }

    pub fn store(&self) -> ModelStore {
        ModelStore::new(self.config.clone(), self.hw.clone())
    }

    pub fn reload_config(&mut self) {
        if let Ok(cfg) = Config::load() {
            self.config = cfg;
        }
    }

    /// Reap any exited children and auto-unload idle workers past their `keep_alive` TTL
    /// (checking `/slots` first so an actively generating worker is NEVER killed mid-request!).
    pub async fn reap_and_evict_idle(&mut self) {
        let now = Utc::now();
        let mut exited_names = Vec::new();
        let mut idle_candidates = Vec::new();

        for (name, w) in &mut self.workers {
            match w.child.try_wait() {
                Ok(Some(_status)) => {
                    tracing::info!("worker '{name}' (pid {}) exited", w.pid);
                    w.exited = true;
                    exited_names.push(name.clone());
                    continue;
                }
                Ok(None) => {}
                Err(_) => {
                    w.exited = true;
                    exited_names.push(name.clone());
                    continue;
                }
            }
            if w.keep_alive_secs > 0 {
                let idle = (now - w.last_used_at).num_seconds().max(0) as u64;
                if idle >= w.keep_alive_secs {
                    idle_candidates.push((name.clone(), w.port, w.entry.backend, idle, w.keep_alive_secs));
                }
            }
        }

        // Remove already-reaped processes WITHOUT signaling their (possibly reused) PIDs
        for name in exited_names {
            if let Some(w) = self.workers.remove(&name) {
                self.used_ports.remove(&w.port);
            }
        }

        for (name, port, backend, idle, ka) in idle_candidates {
            if backend == BackendKind::LlamaServer && self.is_llama_slot_busy(port).await {
                if let Some(w) = self.workers.get_mut(&name) {
                    w.last_used_at = Utc::now();
                }
                continue;
            }
            tracing::info!(
                "auto-unloading idle model '{name}' after {}s (keep_alive={}s)",
                idle,
                ka
            );
            let _ = self.stop_model(&name).await;
        }
    }

    async fn is_llama_slot_busy(&self, port: u16) -> bool {
        let url = format!("http://127.0.0.1:{port}/slots");
        let Ok(resp) = self.http.get(&url).send().await else {
            return false;
        };
        if !resp.status().is_success() {
            return false;
        }
        let Ok(val) = resp.json::<serde_json::Value>().await else {
            return false;
        };
        val.as_array()
            .map(|slots| {
                slots
                    .iter()
                    .any(|s| s.get("is_processing").and_then(|v| v.as_bool()).unwrap_or(false))
            })
            .unwrap_or(false)
    }

    /// Snapshot running workers without spawning blocking subprocesses under lock.
    pub fn ps_snapshot(&mut self) -> Vec<LoadedModelInfo> {
        let now = Utc::now();
        let mut out = Vec::new();
        let mut reaped = Vec::new();
        for (name, w) in &mut self.workers {
            if w.exited || matches!(w.child.try_wait(), Ok(Some(_))) {
                w.exited = true;
                reaped.push(name.clone());
                continue;
            }
            let idle_remaining_secs = if w.keep_alive_secs == 0 {
                None
            } else {
                let idle = (now - w.last_used_at).num_seconds().max(0) as u64;
                Some(w.keep_alive_secs.saturating_sub(idle))
            };
            out.push(LoadedModelInfo {
                name: name.clone(),
                backend: w.entry.backend,
                format: w.entry.format,
                pid: w.pid,
                port: w.port,
                endpoint: format!("http://127.0.0.1:{}", w.port),
                is_embedding: w.entry.is_embedding,
                rss_bytes: w.entry.estimated_ram_bytes,
                estimated_ram_bytes: w.entry.estimated_ram_bytes,
                started_at: w.started_at,
                last_used_at: w.last_used_at,
                keep_alive_secs: w.keep_alive_secs,
                idle_remaining_secs,
            });
        }
        for name in reaped {
            if let Some(w) = self.workers.remove(&name) {
                self.used_ports.remove(&w.port);
            }
        }
        out
    }

    pub fn touch(&mut self, name: &str) -> bool {
        if let Some(w) = self.workers.get_mut(name) {
            w.last_used_at = Utc::now();
            return true;
        }
        false
    }

    /// Fast-path lookup for an already-loaded live worker matching `query` (exact name,
    /// configured alias, or implicit `:latest` tag). Refreshes `last_used_at` without disk I/O.
    pub fn get_warm_worker(
        &mut self,
        query: &str,
        keep_alive_override: Option<u64>,
    ) -> Option<LoadedModelInfo> {
        let target = self
            .config
            .aliases
            .get(query)
            .map(String::as_str)
            .unwrap_or(query);
        let key = if self.workers.contains_key(target) {
            target.to_string()
        } else if !target.contains(':') {
            let with_latest = format!("{target}:latest");
            if self.workers.contains_key(&with_latest) {
                with_latest
            } else {
                return None;
            }
        } else {
            return None;
        };

        let w = self.workers.get_mut(&key)?;
        if w.exited || !matches!(w.child.try_wait(), Ok(None)) {
            return None;
        }
        w.last_used_at = Utc::now();
        if let Some(ka) = keep_alive_override {
            w.keep_alive_secs = ka;
        }
        let idle_remaining_secs = if w.keep_alive_secs == 0 {
            None
        } else {
            Some(w.keep_alive_secs)
        };
        Some(LoadedModelInfo {
            name: key,
            backend: w.entry.backend,
            format: w.entry.format,
            pid: w.pid,
            port: w.port,
            endpoint: format!("http://127.0.0.1:{}", w.port),
            is_embedding: w.entry.is_embedding,
            rss_bytes: w.entry.estimated_ram_bytes,
            estimated_ram_bytes: w.entry.estimated_ram_bytes,
            started_at: w.started_at,
            last_used_at: w.last_used_at,
            keep_alive_secs: w.keep_alive_secs,
            idle_remaining_secs,
        })
    }

    /// Phase 1 (holds lock briefly): return existing warm worker OR validate hardware/RAM,
    /// evict LRU idle workers if needed, allocate port, and spawn child process.
    pub async fn prepare_load(
        &mut self,
        query: &str,
        keep_alive_override: Option<u64>,
        context_override: Option<u64>,
    ) -> Result<std::result::Result<LoadedModelInfo, PendingSpawn>> {
        self.reap_and_evict_idle().await;
        let entry = self.store().resolve(query)?;

        // Check hardware & unified memory guard BEFORE evicting or loading!
        if entry.verdict == CompatibilityVerdict::Incompatible {
            bail!(
                "refusing to load incompatible model '{}' ({}) on {}: {}",
                entry.name,
                entry.format,
                self.hw.cpu_brand,
                entry.notes.join("; ")
            );
        }
        if entry.estimated_ram_bytes > self.hw.total_ram_bytes && entry.size_bytes > 0 {
            bail!(
                "refusing to load '{}': estimated RAM ({}) exceeds total system RAM ({})",
                entry.name,
                format_bytes(entry.estimated_ram_bytes),
                self.hw.human_ram()
            );
        }

        // Already running? Refresh TTL and return immediately.
        if let Some(w) = self.workers.get_mut(&entry.name) {
            if !w.exited && matches!(w.child.try_wait(), Ok(None)) {
                w.last_used_at = Utc::now();
                if let Some(ka) = keep_alive_override {
                    w.keep_alive_secs = ka;
                }
                return Ok(Ok(LoadedModelInfo {
                    name: entry.name.clone(),
                    backend: w.entry.backend,
                    format: w.entry.format,
                    pid: w.pid,
                    port: w.port,
                    endpoint: format!("http://127.0.0.1:{}", w.port),
                    is_embedding: w.entry.is_embedding,
                    rss_bytes: w.entry.estimated_ram_bytes,
                    estimated_ram_bytes: w.entry.estimated_ram_bytes,
                    started_at: w.started_at,
                    last_used_at: w.last_used_at,
                    keep_alive_secs: w.keep_alive_secs,
                    idle_remaining_secs: if w.keep_alive_secs == 0 {
                        None
                    } else {
                        Some(w.keep_alive_secs)
                    },
                }));
            }
        }

        // Enforce unified memory budget by evicting oldest idle LRU workers
        let budget = self.hw.recommended_model_budget_bytes;
        while self.estimated_loaded_bytes().saturating_add(entry.estimated_ram_bytes) > budget
            && !self.workers.is_empty()
        {
            let lru_name = self
                .workers
                .iter()
                .min_by_key(|(_, w)| w.last_used_at)
                .map(|(k, _)| k.clone());
            if let Some(victim) = lru_name {
                tracing::info!("memory budget eviction: unloading LRU model '{victim}'");
                let _ = self.stop_model(&victim).await;
            } else {
                break;
            }
        }

        let port = self.allocate_port()?;
        let res = self.spawn_worker_on_port(&entry, port, keep_alive_override, context_override);
        match res {
            Ok(pending) => Ok(Err(pending)),
            Err(e) => {
                // Guaranteed port release on ANY early spawn error!
                self.used_ports.remove(&port);
                Err(e)
            }
        }
    }

    fn spawn_worker_on_port(
        &self,
        entry: &ModelEntry,
        port: u16,
        keep_alive_override: Option<u64>,
        context_override: Option<u64>,
    ) -> Result<PendingSpawn> {
        let log_dir = Config::log_dir();
        let _ = std::fs::create_dir_all(&log_dir);
        let safe_log_name = bf_common::store::sanitize_dir_name(&entry.name);
        let log_path = log_dir.join(format!("worker-{safe_log_name}-{port}.log"));
        let log_file = std::fs::File::create(&log_path)
            .with_context(|| format!("creating worker log {}", log_path.display()))?;
        let log_err = log_file.try_clone()?;

        let mut cmd = self.build_backend_command(entry, port, context_override)?;
        cmd.stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err))
            .stdin(Stdio::null())
            .kill_on_drop(true);

        let child = cmd
            .spawn()
            .with_context(|| format!("spawning {} backend for '{}'", entry.backend, entry.name))?;
        let pid = child.id().ok_or_else(|| anyhow!("spawned worker has no PID"))?;

        Ok(PendingSpawn {
            entry: entry.clone(),
            child,
            pid,
            port,
            keep_alive_secs: keep_alive_override.unwrap_or(self.config.keep_alive_secs),
            log_path,
        })
    }

    /// Phase 3 (re-acquire lock briefly): register ready worker or roll back port reservation.
    pub fn commit_loaded(&mut self, pending: PendingSpawn) -> LoadedModelInfo {
        let now = Utc::now();
        let name = pending.entry.name.clone();
        let info = LoadedModelInfo {
            name: name.clone(),
            backend: pending.entry.backend,
            format: pending.entry.format,
            pid: pending.pid,
            port: pending.port,
            endpoint: format!("http://127.0.0.1:{}", pending.port),
            is_embedding: pending.entry.is_embedding,
            rss_bytes: pending.entry.estimated_ram_bytes,
            estimated_ram_bytes: pending.entry.estimated_ram_bytes,
            started_at: now,
            last_used_at: now,
            keep_alive_secs: pending.keep_alive_secs,
            idle_remaining_secs: if pending.keep_alive_secs == 0 {
                None
            } else {
                Some(pending.keep_alive_secs)
            },
        };
        self.workers.insert(
            name,
            ManagedWorker {
                entry: pending.entry,
                child: pending.child,
                pid: pending.pid,
                port: pending.port,
                started_at: now,
                last_used_at: now,
                keep_alive_secs: pending.keep_alive_secs,
                exited: false,
            },
        );
        info
    }

    pub fn release_port(&mut self, port: u16) {
        self.used_ports.remove(&port);
    }

    pub async fn stop_model(&mut self, query: &str) -> Result<bool> {
        let key = if self.workers.contains_key(query) {
            query.to_string()
        } else if let Ok(entry) = self.store().resolve(query) {
            entry.name
        } else {
            return Ok(false);
        };

        let Some(mut w) = self.workers.remove(&key) else {
            return Ok(false);
        };
        self.used_ports.remove(&w.port);
        if !w.exited && matches!(w.child.try_wait(), Ok(None)) {
            terminate_child(&mut w.child, w.pid).await;
        }
        Ok(true)
    }

    pub async fn stop_all(&mut self) -> usize {
        let names: Vec<String> = self.workers.keys().cloned().collect();
        let count = names.len();
        for name in names {
            let _ = self.stop_model(&name).await;
        }
        count
    }

    pub fn is_model_loaded(&self, name: &str) -> bool {
        self.workers.contains_key(name)
    }

    fn estimated_loaded_bytes(&self) -> u64 {
        self.workers
            .values()
            .map(|w| w.entry.estimated_ram_bytes)
            .sum()
    }

    fn allocate_port(&mut self) -> Result<u16> {
        let base = self.config.worker_base_port.max(1024);
        for offset in 0..200u16 {
            let Some(candidate) = base.checked_add(offset) else {
                break;
            };
            if self.used_ports.contains(&candidate) {
                continue;
            }
            if TcpListener::bind(("127.0.0.1", candidate)).is_ok() {
                self.used_ports.insert(candidate);
                return Ok(candidate);
            }
        }
        bail!("no free loopback TCP ports available starting at {base}");
    }

    fn build_backend_command(
        &self,
        entry: &ModelEntry,
        port: u16,
        context_override: Option<u64>,
    ) -> Result<Command> {
        match entry.backend {
            BackendKind::LlamaServer => {
                let bin = self.resolve_llama_server()?;
                let mut cmd = Command::new(bin);
                cmd.arg("--model")
                    .arg(&entry.entrypoint)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(port.to_string())
                    .arg("--alias")
                    .arg(&entry.name)
                    .arg("--n-gpu-layers")
                    .arg("99");

                // Always cap default context safely (4096 fallback if header omitted it, max 8192 unless explicit)
                let ctx = match (context_override, entry.context_length) {
                    (Some(c), _) => c,
                    (None, Some(c)) => c.min(8192),
                    (None, None) => 4096,
                };
                cmd.arg("--ctx-size").arg(ctx.to_string());

                if entry.is_embedding {
                    cmd.arg("--embedding");
                }
                if let Some(ref prof) = entry.profile {
                    // Reject dangerous bind/auth override flags from profile.toml
                    let mut skip_next = false;
                    for extra in &prof.extra_args {
                        if skip_next {
                            skip_next = false;
                            continue;
                        }
                        if matches!(
                            extra.as_str(),
                            "--host" | "-h" | "--port" | "--api-key" | "--api-key-file"
                        ) {
                            skip_next = true;
                            continue;
                        }
                        if extra.starts_with("--host=")
                            || extra.starts_with("--port=")
                            || extra.starts_with("--api-key=")
                        {
                            continue;
                        }
                        cmd.arg(extra);
                    }
                }
                Ok(cmd)
            }
            BackendKind::MlxLm => {
                let bin = self.resolve_mlx_server()?;
                let mut cmd = Command::new(bin);
                cmd.arg("--model")
                    .arg(&entry.path)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(port.to_string());
                Ok(cmd)
            }
            BackendKind::BlackfoldNative => {
                let bin = self.resolve_blackfold_router()?;
                let mut cmd = Command::new(bin);
                cmd.arg("--bind")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(port.to_string())
                    .arg("--model")
                    .arg(&entry.path);
                Ok(cmd)
            }
            BackendKind::Unsupported => {
                bail!(
                    "model '{}' ({}) has no supported backend on {} ({})",
                    entry.name,
                    entry.format,
                    self.hw.cpu_brand,
                    entry.notes.join("; ")
                );
            }
        }
    }

    fn resolve_llama_server(&self) -> Result<PathBuf> {
        if let Some(ref p) = self.config.backends.llama_server {
            if p.is_file() {
                return Ok(p.clone());
            }
        }
        // Check bundled sibling binary inside BlackfoldService.app/Contents/MacOS/ FIRST!
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let bundled = dir.join("llama-server");
                if bundled.is_file() {
                    return Ok(bundled);
                }
            }
        }
        for c in [
            "/opt/homebrew/bin/llama-server",
            "/usr/local/bin/llama-server",
            "llama-server",
        ] {
            if which_exists(c) {
                return Ok(PathBuf::from(c));
            }
        }
        bail!("llama-server not found (install via `brew install llama.cpp` or set backends.llama_server in ~/.blackfold/config.toml)")
    }

    fn resolve_mlx_server(&self) -> Result<PathBuf> {
        if let Some(ref p) = self.config.backends.mlx_lm_server {
            if p.is_file() {
                return Ok(p.clone());
            }
        }
        for c in ["/opt/homebrew/bin/mlx_lm.server", "mlx_lm.server"] {
            if which_exists(c) {
                return Ok(PathBuf::from(c));
            }
        }
        bail!("mlx_lm.server not found for MLX checkpoint (install with `uv tool install mlx-lm` or use a GGUF checkpoint)")
    }

    fn resolve_blackfold_router(&self) -> Result<PathBuf> {
        if let Some(ref p) = self.config.backends.blackfold_router {
            if p.is_file() {
                return Ok(p.clone());
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let bundled = dir.join("blackfold-router");
                if bundled.is_file() {
                    return Ok(bundled);
                }
            }
        }
        for c in [
            "/usr/local/bin/blackfold-router",
            "/opt/homebrew/bin/blackfold-router",
            "blackfold-router",
        ] {
            if which_exists(c) {
                return Ok(PathBuf::from(c));
            }
        }
        bail!("blackfold-router not found (build blackfold.cpp or set backends.blackfold_router in config.toml)")
    }
}

/// Phase 2 (unlocked — never blocks Status/Ps/Stop/Quit!): poll loopback readiness until ready.
pub async fn wait_for_ready_unlocked(
    http: &reqwest::Client,
    pending: &mut PendingSpawn,
) -> Result<()> {
    let health_url = format!("http://127.0.0.1:{}/health", pending.port);
    let models_url = format!("http://127.0.0.1:{}/v1/models", pending.port);
    // Scale timeout gently for large checkpoints (minimum 120s)
    let extra_secs = (pending.entry.size_bytes / (1024 * 1024 * 1024)) * 3;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(120 + extra_secs.min(300));

    while tokio::time::Instant::now() < deadline {
        if let Ok(Some(status)) = pending.child.try_wait() {
            let tail = read_log_tail(&pending.log_path, 15);
            bail!("backend worker exited early with {status}:\n{tail}");
        }
        if let Ok(resp) = http.get(&health_url).send().await {
            if resp.status().is_success() {
                return Ok(());
            }
        }
        if let Ok(resp) = http.get(&models_url).send().await {
            if resp.status().is_success() {
                return Ok(());
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let tail = read_log_tail(&pending.log_path, 15);
    bail!(
        "backend worker on 127.0.0.1:{} timed out waiting for readiness:\n{tail}",
        pending.port
    );
}

/// Enrich a `LoadedModelInfo` snapshot with live RSS outside the supervisor lock.
pub async fn enrich_ps_rss(mut list: Vec<LoadedModelInfo>) -> Vec<LoadedModelInfo> {
    tokio::task::spawn_blocking(move || {
        for m in &mut list {
            if let Some(rss) = sample_process_rss_bytes(m.pid) {
                m.rss_bytes = rss;
            }
        }
        list
    })
    .await
    .unwrap_or_default()
}

async fn terminate_child(child: &mut Child, pid: u32) {
    #[cfg(unix)]
    {
        // SAFETY: child was checked alive via try_wait before sending SIGTERM.
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGTERM);
        }
    }
    let wait_res = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
    if wait_res.is_err() {
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

fn read_log_tail(path: &PathBuf, max_lines: usize) -> String {
    let Ok(text) = std::fs::read_to_string(path) else {
        return String::new();
    };
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

fn sample_process_rss_bytes(pid: u32) -> Option<u64> {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let kb: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(kb * 1024)
}

pub type SharedSupervisor = Arc<Mutex<Supervisor>>;
