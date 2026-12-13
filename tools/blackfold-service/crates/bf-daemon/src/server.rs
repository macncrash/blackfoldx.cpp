use crate::supervisor::{enrich_ps_rss, wait_for_ready_unlocked, SharedSupervisor};
use anyhow::Result;
use bf_common::config::Config;
use bf_common::ipc::{
    read_bounded_line, IpcRequest, IpcResponse, ServiceStatus, MAX_IPC_LINE_BYTES,
};
use bf_p2p::SeederEngine;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::watch;

pub struct DaemonState {
    pub supervisor: SharedSupervisor,
    pub seeder: Arc<SeederEngine>,
    pub started_at: Instant,
    pub shutdown_tx: watch::Sender<bool>,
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
            let (models_dir, hw, loaded_raw, store) = {
                let mut sup = state.supervisor.lock().await;
                sup.reload_config();
                sup.reap_and_evict_idle().await;
                let loaded = sup.ps_snapshot();
                (
                    sup.config.models_dir.display().to_string(),
                    sup.hw.clone(),
                    loaded,
                    sup.store(),
                )
            };
            // Disk scan + ps RSS sampling happen OUTSIDE the supervisor mutex!
            let loaded = enrich_ps_rss(loaded_raw).await;
            let installed_count = tokio::task::spawn_blocking(move || {
                store.list().map(|v| v.len()).unwrap_or(0)
            })
            .await
            .unwrap_or(0);
            let p2p = state.seeder.status().await;
            let status = ServiceStatus {
                version: env!("CARGO_PKG_VERSION").to_string(),
                pid: std::process::id(),
                uptime_secs: state.started_at.elapsed().as_secs(),
                models_dir,
                hardware: hw,
                loaded_models: loaded,
                installed_count,
                p2p,
            };
            IpcResponse::ok_data(&status)
                .unwrap_or_else(|e| IpcResponse::err("encode", e.to_string()))
        }

        IpcRequest::ListModels => {
            let store = {
                let mut sup = state.supervisor.lock().await;
                sup.reload_config();
                sup.store()
            };
            match tokio::task::spawn_blocking(move || store.list()).await {
                Ok(Ok(models)) => IpcResponse::ok_data(&models)
                    .unwrap_or_else(|e| IpcResponse::err("encode", e.to_string())),
                Ok(Err(e)) => IpcResponse::err("store_error", e.to_string()),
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
        } => {
            let (http, prep) = {
                let mut sup = state.supervisor.lock().await;
                sup.reload_config();
                let http = sup.http_client();
                let res = sup.prepare_load(&name, keep_alive_secs, context_length).await;
                (http, res)
            };
            match prep {
                Ok(Ok(already_loaded)) => {
                    let enriched = enrich_ps_rss(vec![already_loaded]).await;
                    let info = enriched.into_iter().next().unwrap();
                    IpcResponse::ok_data(&info)
                        .unwrap_or_else(|e| IpcResponse::err("encode", e.to_string()))
                }
                Ok(Err(mut pending)) => {
                    // Readiness wait happens UNLOCKED so Ps/Status/Stop/Quit stay instant!
                    match wait_for_ready_unlocked(&http, &mut pending).await {
                        Ok(()) => {
                            let info = {
                                let mut sup = state.supervisor.lock().await;
                                sup.commit_loaded(pending)
                            };
                            let enriched = enrich_ps_rss(vec![info]).await;
                            let info = enriched.into_iter().next().unwrap();
                            IpcResponse::ok_data(&info)
                                .unwrap_or_else(|e| IpcResponse::err("encode", e.to_string()))
                        }
                        Err(e) => {
                            let _ = pending.child.kill().await;
                            let _ = pending.child.wait().await;
                            state.supervisor.lock().await.release_port(pending.port);
                            IpcResponse::err("load_failed", format!("{e:#}"))
                        }
                    }
                }
                Err(e) => IpcResponse::err("load_failed", format!("{e:#}")),
            }
        }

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
