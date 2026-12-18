use crate::supervisor::{enrich_ps_rss, wait_for_ready_unlocked, SharedSupervisor};
use anyhow::Result;
use bf_common::config::Config;
use bf_common::ipc::{
    read_bounded_line, IpcRequest, IpcResponse, LoadedModelInfo, ModelUsageStats, ServiceStatus,
    MAX_IPC_LINE_BYTES,
};
use bf_common::store::{ModelEntry, ModelStore};
use bf_p2p::SeederEngine;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::{watch, Mutex};

const MODEL_CACHE_TTL: Duration = Duration::from_secs(60);

#[derive(Clone, PartialEq, Eq)]
struct PathStamp {
    path: PathBuf,
    mtime: Option<SystemTime>,
    len: u64,
}

#[derive(Default)]
pub struct ModelListCache {
    stamps: Vec<PathStamp>,
    entries: Vec<ModelEntry>,
    populated_at: Option<Instant>,
}

impl ModelListCache {
    pub fn invalidate(&mut self) {
        self.populated_at = None;
        self.stamps.clear();
    }
}

fn stamp_path(path: &Path) -> PathStamp {
    match std::fs::metadata(path) {
        Ok(m) => PathStamp {
            path: path.to_path_buf(),
            mtime: m.modified().ok(),
            len: m.len(),
        },
        Err(_) => PathStamp {
            path: path.to_path_buf(),
            mtime: None,
            len: 0,
        },
    }
}

/// Compute a lightweight metadata fingerprint of `config.toml` and top-level model roots
/// without opening any model weights or GGUF headers.
fn compute_store_stamps(cfg: &Config) -> Vec<PathStamp> {
    let mut stamps = Vec::new();
    stamps.push(stamp_path(&Config::config_path()));

    let mut roots: Vec<&Path> = vec![cfg.models_dir.as_path()];
    for r in &cfg.extra_roots {
        if r != &cfg.models_dir {
            roots.push(r.as_path());
        }
    }

    for (idx, root) in roots.into_iter().enumerate() {
        let is_managed = idx == 0;
        stamps.push(stamp_path(root));
        let Ok(rd) = std::fs::read_dir(root) else {
            continue;
        };
        let mut children: Vec<(String, PathBuf)> = rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with('.') {
                    return None;
                }
                Some((name, e.path()))
            })
            .collect();
        children.sort_by(|a, b| a.0.cmp(&b.0));

        for (name, path) in children {
            stamps.push(stamp_path(&path));
            if is_managed {
                let profile = path.join("profile.toml");
                if profile.exists() {
                    stamps.push(stamp_path(&profile));
                }
            } else if name.starts_with("models--") {
                let refs_main = path.join("refs/main");
                if refs_main.exists() {
                    stamps.push(stamp_path(&refs_main));
                }
                let snapshots = path.join("snapshots");
                if snapshots.exists() {
                    stamps.push(stamp_path(&snapshots));
                }
            }
        }
    }
    stamps
}

/// Return cached `ModelStore::list()` results when roots/config mtimes are unchanged and within TTL;
/// serializes concurrent cache refreshes so back-to-back `Status` + `ListModels` never double-scan.
pub(crate) async fn cached_model_list(
    cache: &Arc<Mutex<ModelListCache>>,
    cfg: Config,
    store: ModelStore,
) -> Result<Vec<ModelEntry>> {
    let mut guard = cache.lock().await;
    let prev_stamps = guard.stamps.clone();
    let prev_fresh = guard
        .populated_at
        .map(|t| t.elapsed() < MODEL_CACHE_TTL)
        .unwrap_or(false);

    let (stamps, rescan) = tokio::task::spawn_blocking(move || {
        let stamps = compute_store_stamps(&cfg);
        if prev_fresh && stamps == prev_stamps {
            return (stamps, None);
        }
        (stamps, Some(store.list()))
    })
    .await?;

    match rescan {
        None => Ok(guard.entries.clone()),
        Some(Ok(entries)) => {
            guard.stamps = stamps;
            guard.entries = entries.clone();
            guard.populated_at = Some(Instant::now());
            Ok(entries)
        }
        Some(Err(e)) => Err(e),
    }
}

pub struct DaemonState {
    pub supervisor: SharedSupervisor,
    pub seeder: Arc<SeederEngine>,
    pub model_cache: Arc<Mutex<ModelListCache>>,
    pub load_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    pub usage: std::sync::Mutex<HashMap<String, ModelUsageStats>>,
    pub proxy_http: reqwest::Client,
    pub started_at: Instant,
    pub shutdown_tx: watch::Sender<bool>,
}

impl DaemonState {
    pub fn record_request_start(&self, model: &str, endpoint: &str) {
        if let Ok(mut map) = self.usage.lock() {
            let entry = map.entry(model.to_string()).or_default();
            entry.requests_total = entry.requests_total.saturating_add(1);
            entry.requests_active = entry.requests_active.saturating_add(1);
            entry.last_endpoint = endpoint.to_string();
            entry.last_request_at = Some(chrono::Utc::now());
        }
    }

    pub fn record_request_done(
        &self,
        model: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
        ttft_ms: Option<f64>,
        latency_ms: f64,
        had_error: bool,
    ) {
        if let Ok(mut map) = self.usage.lock() {
            let entry = map.entry(model.to_string()).or_default();
            entry.requests_active = entry.requests_active.saturating_sub(1);
            if had_error {
                entry.errors_total = entry.errors_total.saturating_add(1);
            }
            entry.prompt_tokens = entry.prompt_tokens.saturating_add(prompt_tokens);
            entry.completion_tokens = entry.completion_tokens.saturating_add(completion_tokens);
            if let Some(t) = ttft_ms {
                if t.is_finite() && t >= 0.0 {
                    entry.last_ttft_ms = t;
                }
            }
            if latency_ms.is_finite() && latency_ms >= 0.0 {
                entry.last_latency_ms = latency_ms;
                if completion_tokens > 0 && latency_ms > 0.0 {
                    // Decode window excludes TTFT when we got >1 token so tok/s reflects generation speed.
                    let gen_ms = match ttft_ms {
                        Some(t) if completion_tokens > 1 && latency_ms > t + 1.0 => latency_ms - t,
                        _ => latency_ms,
                    };
                    entry.last_tok_per_sec = (completion_tokens as f64) / (gen_ms / 1000.0);
                }
            }
            entry.last_request_at = Some(chrono::Utc::now());
        }
    }

    pub fn usage_snapshot(&self) -> HashMap<String, ModelUsageStats> {
        self.usage.lock().map(|m| m.clone()).unwrap_or_default()
    }
}

/// Ensure a model is loaded and ready on its supervised loopback worker.
///
/// Uses a zero-I/O fast path when already warm, and serializes concurrent cold loads of the same
/// model via a per-model async mutex so simultaneous HTTP/IPC requests never spawn duplicates.
pub async fn ensure_model_loaded(
    state: &Arc<DaemonState>,
    name: &str,
    keep_alive_secs: Option<u64>,
    context_length: Option<u64>,
) -> std::result::Result<LoadedModelInfo, (String, String)> {
    // Fast path: already loaded and alive, no disk scan or load lock needed.
    {
        let mut sup = state.supervisor.lock().await;
        if let Some(info) = sup.get_warm_worker(name, keep_alive_secs) {
            return Ok(info);
        }
    }

    // Resolve canonical model name outside the supervisor lock so aliases and implicit `:latest`
    // share the same per-model load lock.
    let store = {
        let mut sup = state.supervisor.lock().await;
        sup.reload_config();
        sup.store()
    };
    let query_owned = name.to_string();
    let canonical = tokio::task::spawn_blocking(move || store.resolve(&query_owned))
        .await
        .map_err(|e| ("load_failed".to_string(), format!("resolver join error: {e}")))?
        .map(|entry| entry.name)
        .map_err(|e| ("not_found".to_string(), format!("{e:#}")))?;

    let per_model_lock = {
        let mut locks = state.load_locks.lock().await;
        locks
            .entry(canonical.clone())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    };
    let _guard = per_model_lock.lock().await;

    let (http, prep) = {
        let mut sup = state.supervisor.lock().await;
        sup.reload_config();
        let http = sup.http_client();
        let res = sup
            .prepare_load(&canonical, keep_alive_secs, context_length)
            .await;
        (http, res)
    };

    match prep {
        Ok(Ok(already_loaded)) => Ok(already_loaded),
        Ok(Err(mut pending)) => {
            // Readiness wait happens UNLOCKED so Ps/Status/Stop/other models stay instant.
            match wait_for_ready_unlocked(&http, &mut pending).await {
                Ok(()) => {
                    let mut sup = state.supervisor.lock().await;
                    Ok(sup.commit_loaded(pending))
                }
                Err(e) => {
                    let _ = pending.child.kill().await;
                    let _ = pending.child.wait().await;
                    state.supervisor.lock().await.release_port(pending.port);
                    Err(("load_failed".to_string(), format!("{e:#}")))
                }
            }
        }
        Err(e) => {
            let msg = format!("{e:#}");
            let code = if msg.to_ascii_lowercase().contains("not found") {
                "not_found"
            } else {
                "load_failed"
            };
            Err((code.to_string(), msg))
        }
    }
}

pub async fn touch_model(state: &Arc<DaemonState>, name: &str) {
    let mut sup = state.supervisor.lock().await;
    sup.touch(name);
}

pub async fn handle_client(stream: UnixStream, state: Arc<DaemonState>) -> Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut buf = Vec::new();

    let n = tokio::time::timeout(
        Duration::from_secs(15),
        read_bounded_line(&mut reader, &mut buf, MAX_IPC_LINE_BYTES),
    )
    .await??;
    if n == 0 {
        return Ok(());
    }

    let response = match serde_json::from_slice::<IpcRequest>(&buf) {
        Ok(req) => dispatch(req, &state).await,
        Err(e) => IpcResponse::err("bad_request", format!("invalid JSON IPC request: {e}")),
    };

    let mut out = serde_json::to_string(&response)?;
    out.push('\n');
    tokio::time::timeout(Duration::from_secs(15), async {
        write_half.write_all(out.as_bytes()).await?;
        write_half.flush().await?;
        Ok::<(), anyhow::Error>(())
    })
    .await??;
    Ok(())
}

async fn dispatch(req: IpcRequest, state: &Arc<DaemonState>) -> IpcResponse {
    match req {
        IpcRequest::Health => IpcResponse::ok_msg("ok"),

        IpcRequest::Status => {
            let (cfg, models_dir, hw, loaded_raw, store) = {
                let mut sup = state.supervisor.lock().await;
                sup.reload_config();
                sup.reap_and_evict_idle().await;
                let loaded = sup.ps_snapshot();
                (
                    sup.config.clone(),
                    sup.config.models_dir.display().to_string(),
                    sup.hw.clone(),
                    loaded,
                    sup.store(),
                )
            };
            // Disk scan (cached by directory mtime) + ps RSS sampling happen OUTSIDE supervisor mutex!
            let loaded = enrich_ps_rss(loaded_raw).await;
            let installed_count = cached_model_list(&state.model_cache, cfg, store)
                .await
                .map(|v| v.len())
                .unwrap_or(0);
            let p2p = state.seeder.status().await;
            let usage = state.usage_snapshot();
            let status = ServiceStatus {
                version: env!("CARGO_PKG_VERSION").to_string(),
                pid: std::process::id(),
                uptime_secs: state.started_at.elapsed().as_secs(),
                models_dir,
                hardware: hw,
                loaded_models: loaded,
                installed_count,
                p2p,
                usage,
            };
            IpcResponse::ok_data(&status)
                .unwrap_or_else(|e| IpcResponse::err("encode", e.to_string()))
        }

        IpcRequest::ListModels => {
            let (cfg, store) = {
                let mut sup = state.supervisor.lock().await;
                sup.reload_config();
                (sup.config.clone(), sup.store())
            };
            match cached_model_list(&state.model_cache, cfg, store).await {
                Ok(models) => IpcResponse::ok_data(&models)
                    .unwrap_or_else(|e| IpcResponse::err("encode", e.to_string())),
                Err(e) => IpcResponse::err("store_error", e.to_string()),
            }
        }

        IpcRequest::Ps => {
            let loaded_raw = {
                let mut sup = state.supervisor.lock().await;
                sup.reap_and_evict_idle().await;
                sup.ps_snapshot()
            };
            let loaded = enrich_ps_rss(loaded_raw).await;
            IpcResponse::ok_data(&loaded)
                .unwrap_or_else(|e| IpcResponse::err("encode", e.to_string()))
        }

        IpcRequest::ShowModel { name } => {
            let store = {
                let mut sup = state.supervisor.lock().await;
                sup.reload_config();
                sup.store()
            };
            match tokio::task::spawn_blocking(move || store.resolve(&name)).await {
                Ok(Ok(entry)) => IpcResponse::ok_data(&entry)
                    .unwrap_or_else(|e| IpcResponse::err("encode", e.to_string())),
                Ok(Err(e)) => IpcResponse::err("not_found", e.to_string()),
                Err(e) => IpcResponse::err("not_found", e.to_string()),
            }
        }

        IpcRequest::LoadModel {
            name,
            keep_alive_secs,
            context_length,
        } => match ensure_model_loaded(state, &name, keep_alive_secs, context_length).await {
            Ok(info) => {
                let enriched = enrich_ps_rss(vec![info]).await;
                let info = enriched.into_iter().next().unwrap();
                IpcResponse::ok_data(&info)
                    .unwrap_or_else(|e| IpcResponse::err("encode", e.to_string()))
            }
            Err((code, msg)) => IpcResponse::err(code, msg),
        },

        IpcRequest::StopModel { name, all } => {
            let mut sup = state.supervisor.lock().await;
            if all {
                let count = sup.stop_all().await;
                IpcResponse::ok_msg(format!("stopped {count} model(s)"))
            } else if let Some(m) = name {
                match sup.stop_model(&m).await {
                    Ok(true) => IpcResponse::ok_msg(format!("stopped '{m}'")),
                    Ok(false) => {
                        IpcResponse::err("not_running", format!("model '{m}' is not running"))
                    }
                    Err(e) => IpcResponse::err("stop_failed", e.to_string()),
                }
            } else {
                IpcResponse::err(
                    "bad_request",
                    "specify a model name (`blackfold stop <model>`) or pass `--all`",
                )
            }
        }

        IpcRequest::TouchModel { name } => {
            let mut sup = state.supervisor.lock().await;
            if sup.touch(&name) {
                IpcResponse::ok_msg("touched")
            } else {
                IpcResponse::err("not_running", format!("model '{name}' is not running"))
            }
        }

        IpcRequest::RemoveModel { name } => {
            let mut sup = state.supervisor.lock().await;
            sup.reload_config();
            let resolved_name = sup
                .store()
                .resolve(&name)
                .map(|e| e.name)
                .unwrap_or_else(|_| name.clone());
            if sup.is_model_loaded(&resolved_name) {
                return IpcResponse::err(
                    "model_running",
                    format!(
                        "refusing to delete running model '{resolved_name}'; run `blackfold stop {resolved_name}` first"
                    ),
                );
            }
            match sup.store().remove_managed(&name) {
                Ok(freed) => {
                    drop(sup);
                    state.model_cache.lock().await.invalidate();
                    let _ = state.seeder.unregister_model(&resolved_name).await;
                    IpcResponse::ok_msg(format!(
                        "removed '{}' (freed {})",
                        resolved_name,
                        bf_common::hardware::format_bytes(freed)
                    ))
                }
                Err(e) => IpcResponse::err("remove_failed", e.to_string()),
            }
        }

        IpcRequest::SetAlias { alias, target } => {
            let mut sup = state.supervisor.lock().await;
            sup.reload_config();
            match sup.store().resolve(&target) {
                Ok(entry) => {
                    sup.config.aliases.insert(alias.clone(), entry.name.clone());
                    if let Err(e) = sup.config.save() {
                        return IpcResponse::err("save_failed", e.to_string());
                    }
                    drop(sup);
                    state.model_cache.lock().await.invalidate();
                    IpcResponse::ok_msg(format!("aliased '{alias}' -> '{}'", entry.name))
                }
                Err(e) => IpcResponse::err("not_found", e.to_string()),
            }
        }

        IpcRequest::P2pStatus => {
            let st = state.seeder.status().await;
            IpcResponse::ok_data(&st).unwrap_or_else(|e| IpcResponse::err("encode", e.to_string()))
        }

        IpcRequest::P2pSetSeeding { enabled } => {
            let (port, seeded_models) = {
                let mut sup = state.supervisor.lock().await;
                sup.reload_config();
                sup.config.p2p.seeding_enabled = enabled;
                if let Err(e) = sup.config.save() {
                    return IpcResponse::err("save_failed", e.to_string());
                }
                (sup.config.p2p.listen_port, sup.config.p2p.seeded_models.clone())
            };
            if enabled {
                let bind = format!("0.0.0.0:{port}");
                match state.seeder.start_listener(&bind).await {
                    Ok(addr) => {
                        let store = state.supervisor.lock().await.store();
                        let seeder = state.seeder.clone();
                        tokio::spawn(async move {
                            for m in seeded_models {
                                if let Ok(entry) = store.resolve(&m) {
                                    let _ = seeder
                                        .register_model_dir(&entry.name, &entry.path, None, Vec::new())
                                        .await;
                                }
                            }
                        });
                        IpcResponse::ok_msg(format!("BEP-52 seeding enabled on {addr}"))
                    }
                    Err(e) => IpcResponse::err("p2p_start_failed", e.to_string()),
                }
            } else {
                state.seeder.stop_listener().await;
                IpcResponse::ok_msg("BEP-52 seeding disabled")
            }
        }

        IpcRequest::P2pSeedModel { name, enable } => {
            let entry = {
                let mut sup = state.supervisor.lock().await;
                sup.reload_config();
                sup.store().resolve(&name)
            };
            let entry = match entry {
                Ok(e) => e,
                Err(e) => return IpcResponse::err("not_found", e.to_string()),
            };
            if enable {
                match state
                    .seeder
                    .register_model_dir(&entry.name, &entry.path, None, Vec::new())
                    .await
                {
                    Ok(meta) => {
                        let mut sup = state.supervisor.lock().await;
                        sup.reload_config();
                        if !sup.config.p2p.seeded_models.contains(&entry.name) {
                            sup.config.p2p.seeded_models.push(entry.name.clone());
                            let _ = sup.config.save();
                        }
                        let _ = std::fs::create_dir_all(Config::torrent_dir());
                        let tpath = Config::torrent_dir().join(format!(
                            "{}.torrent",
                            bf_common::store::sanitize_dir_name(&entry.name)
                        ));
                        let _ = std::fs::write(&tpath, &meta.raw_bencode);
                        IpcResponse::ok_data(&serde_json::json!({
                            "name": entry.name,
                            "infohash_v2": meta.infohash_v2_hex(),
                            "infohash_v1": meta.infohash_v1_hex(),
                            "magnet": meta.magnet_uri(),
                            "torrent_file": tpath.display().to_string(),
                        }))
                        .unwrap_or_else(|e| IpcResponse::err("encode", e.to_string()))
                    }
                    Err(e) => IpcResponse::err("seed_failed", e.to_string()),
                }
            } else {
                let removed = state.seeder.unregister_model(&entry.name).await;
                let mut sup = state.supervisor.lock().await;
                sup.reload_config();
                sup.config.p2p.seeded_models.retain(|m| m != &entry.name);
                let _ = sup.config.save();
                if removed {
                    IpcResponse::ok_msg(format!("stopped seeding '{}'", entry.name))
                } else {
                    IpcResponse::ok_msg(format!("'{}' was not actively seeded", entry.name))
                }
            }
        }

        IpcRequest::Shutdown => {
            let _ = state.shutdown_tx.send(true);
            IpcResponse::ok_msg("shutting down blackfoldd")
        }
    }
}
