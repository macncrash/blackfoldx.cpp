#[cfg(target_os = "macos")]
mod macos {
    use bf_common::config::Config;
    use bf_common::hardware::format_bytes;
    use bf_common::ipc::{send_ipc_request_timeout, IpcRequest, IpcResponse, ServiceStatus};
    use bf_common::store::ModelEntry;
    use std::ffi::{CStr, CString};
    use std::os::raw::c_char;
    use std::path::PathBuf;
    use std::process::{Command, Stdio};
    use std::sync::{Arc, OnceLock};
    use std::time::Duration;
    use tokio::sync::{mpsc, Mutex, Notify};

    const POLL_ACTIVE_SECS: u64 = 3;
    const POLL_IDLE_SECS: u64 = 10;

    #[derive(Default)]
    struct TrayCache {
        models: Vec<ModelEntry>,
        models_loaded: bool,
        last_installed_count: Option<usize>,
        last_json: Option<String>,
        has_loaded_models: bool,
    }

    type ActionCb = extern "C" fn(*const c_char, *const c_char);

    extern "C" {
        fn bf_tray_run(cb: ActionCb);
        fn bf_tray_update_json(json_utf8: *const c_char);
        fn bf_tray_copy_clipboard(text_utf8: *const c_char);
        fn bf_tray_quit();
    }

    static TX: OnceLock<mpsc::UnboundedSender<(String, String)>> = OnceLock::new();

    extern "C" fn on_tray_action(action: *const c_char, arg: *const c_char) {
        let act = if action.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(action) }.to_string_lossy().into_owned()
        };
        let val = if arg.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(arg) }.to_string_lossy().into_owned()
        };
        if let Some(tx) = TX.get() {
            let _ = tx.send((act, val));
        }
    }

    pub fn run() {
        let (tx, mut rx) = mpsc::unbounded_channel::<(String, String)>();
        let _ = TX.set(tx);

        // Run Tokio async daemon monitor on a background thread while AppKit owns the main thread.
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("tokio runtime");

            rt.block_on(async move {
                let cache = Arc::new(Mutex::new(TrayCache::default()));
                let wake = Arc::new(Notify::new());

                ensure_daemon_started().await;
                let mut active = push_state(&cache, true).await;

                loop {
                    let delay = Duration::from_secs(if active {
                        POLL_ACTIVE_SECS
                    } else {
                        POLL_IDLE_SECS
                    });
                    tokio::select! {
                        _ = tokio::time::sleep(delay) => {
                            active = push_state(&cache, false).await;
                        }
                        _ = wake.notified() => {
                            active = cache.lock().await.has_loaded_models;
                        }
                        Some((act, arg)) = rx.recv() => {
                            if act == "quit" {
                                let _ = send_ipc_request_timeout(
                                    &Config::socket_path(),
                                    &IpcRequest::Shutdown,
                                    Duration::from_secs(2),
                                )
                                .await;
                                unsafe { bf_tray_quit() };
                                break;
                            }
                            // Spawn slow actions asynchronously so Quit & refresh NEVER block!
                            let cache_bg = cache.clone();
                            let wake_bg = wake.clone();
                            tokio::spawn(async move {
                                handle_action(&act, &arg).await;
                                push_state(&cache_bg, true).await;
                                wake_bg.notify_one();
                            });
                        }
                    }
                }
            });
        });

        unsafe {
            bf_tray_run(on_tray_action);
        }
    }

    async fn ensure_daemon_started() {
        let sock = Config::socket_path();
        if send_ipc_request_timeout(&sock, &IpcRequest::Health, Duration::from_secs(2))
            .await
            .is_ok()
        {
            return;
        }
        let bin = find_daemon_bin();
        let log_dir = Config::log_dir();
        let _ = std::fs::create_dir_all(&log_dir);
        if let Ok(log_file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_dir.join("blackfoldd.log"))
        {
            if let Ok(log_err) = log_file.try_clone() {
                let mut cmd = Command::new(&bin);
                cmd.stdout(Stdio::from(log_file))
                    .stderr(Stdio::from(log_err))
                    .stdin(Stdio::null());
                #[cfg(unix)]
                {
                    use std::os::unix::process::CommandExt;
                    cmd.process_group(0);
                }
                let _ = cmd.spawn();
            }
        }
        for _ in 0..30 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if send_ipc_request_timeout(&sock, &IpcRequest::Health, Duration::from_secs(2))
                .await
                .is_ok()
            {
                return;
            }
        }
    }

    fn find_daemon_bin() -> PathBuf {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let sibling = dir.join("blackfoldd");
                if sibling.is_file() {
                    return sibling;
                }
            }
        }
        if let Some(home) = dirs::home_dir() {
            let p = home.join(".local/bin/blackfoldd");
            if p.is_file() {
                return p;
            }
        }
        PathBuf::from("blackfoldd")
    }

    async fn handle_action(act: &str, arg: &str) {
        let sock = Config::socket_path();
        match act {
            "refresh" => {}
            "load" => {
                let _ = send_ipc_request_timeout(
                    &sock,
                    &IpcRequest::LoadModel {
                        name: arg.to_string(),
                        keep_alive_secs: None,
                        context_length: None,
                    },
                    Duration::from_secs(180),
                )
                .await;
            }
            "stop" => {
                let _ = send_ipc_request_timeout(
                    &sock,
                    &IpcRequest::StopModel {
                        name: Some(arg.to_string()),
                        all: false,
                    },
                    Duration::from_secs(10),
                )
                .await;
            }
            "stop_all" => {
                let _ = send_ipc_request_timeout(
                    &sock,
                    &IpcRequest::StopModel {
                        name: None,
                        all: true,
                    },
                    Duration::from_secs(10),
                )
                .await;
            }
            "toggle_seeding" => {
                let enabled = arg == "on";
                let _ = send_ipc_request_timeout(
                    &sock,
                    &IpcRequest::P2pSetSeeding { enabled },
                    Duration::from_secs(10),
                )
                .await;
            }
            "copy" => {
                if let Ok(c) = CString::new(arg) {
                    unsafe { bf_tray_copy_clipboard(c.as_ptr()) };
                }
            }
            "open_models" => {
                if let Ok(cfg) = Config::load() {
                    let _ = std::fs::create_dir_all(&cfg.models_dir);
                    let _ = Command::new("open").arg(&cfg.models_dir).spawn();
                }
            }
            "open_logs" => {
                let logs = Config::log_dir();
                let _ = std::fs::create_dir_all(&logs);
                let _ = Command::new("open").arg(&logs).spawn();
            }
            _ => {}
        }
    }

    async fn fetch_status(sock: &PathBuf) -> Option<ServiceStatus> {
        match send_ipc_request_timeout(sock, &IpcRequest::Status, Duration::from_secs(3)).await {
            Ok(IpcResponse::Ok { data: Some(v), .. }) => serde_json::from_value(v).ok(),
            _ => None,
        }
    }

    /// Poll daemon status and update the macOS menu bar only when state changes.
    /// Returns `true` if at least one model is currently loaded.
    async fn push_state(cache: &Arc<Mutex<TrayCache>>, force_models: bool) -> bool {
        let sock = Config::socket_path();
        let mut status = fetch_status(&sock).await;
        if status.is_none() {
            // Auto-restart blackfoldd only when Status actually fails (saves a Health IPC every tick)
            ensure_daemon_started().await;
            status = fetch_status(&sock).await;
        }

        let (payload, has_loaded) = if let Some(st) = status {
            let need_models = {
                let c = cache.lock().await;
                force_models
                    || !c.models_loaded
                    || c.last_installed_count != Some(st.installed_count)
            };

            let models: Vec<ModelEntry> = if need_models {
                let fetched = match send_ipc_request_timeout(
                    &sock,
                    &IpcRequest::ListModels,
                    Duration::from_secs(3),
                )
                .await
                {
                    Ok(IpcResponse::Ok { data: Some(v), .. }) => {
                        serde_json::from_value(v).unwrap_or_default()
                    }
                    _ => Vec::new(),
                };
                let mut c = cache.lock().await;
                c.models = fetched.clone();
                c.models_loaded = true;
                c.last_installed_count = Some(st.installed_count);
                fetched
            } else {
                cache.lock().await.models.clone()
            };

            let total_rss: u64 = st.loaded_models.iter().map(|m| m.rss_bytes).sum();
            let loaded_json: Vec<serde_json::Value> = st
                .loaded_models
                .iter()
                .map(|m| {
                    let ttl = match m.idle_remaining_secs {
                        None => "pinned".to_string(),
                        Some(s) if s >= 60 => format!("{}m left", s / 60),
                        Some(s) => format!("{s}s left"),
                    };
                    serde_json::json!({
                        "name": m.name,
                        "endpoint": m.endpoint,
                        "label": format!("● {} — {} ({}, {})", m.name, format_bytes(m.rss_bytes), m.backend, ttl),
                    })
                })
                .collect();

            let installed_json: Vec<serde_json::Value> = models
                .iter()
                .map(|m| {
                    serde_json::json!({
                        "name": m.name,
                        "label": format!("{} [{} · {} · {}]", m.name, m.format, format_bytes(m.size_bytes), m.verdict),
                    })
                })
                .collect();

            let total_up: u64 = st.p2p.active_torrents.iter().map(|t| t.bytes_uploaded).sum();
            let p2p_summary = if st.p2p.seeding_enabled {
                format!(
                    "P2P Seeding (PirateFace/OpenFace): ON ({} seeded, {} up)",
                    st.p2p.active_torrents.len(),
                    format_bytes(total_up)
                )
            } else {
                "P2P Seeding (PirateFace/OpenFace): OFF".to_string()
            };

            let has_loaded = !st.loaded_models.is_empty();
            let payload = serde_json::json!({
                "online": true,
                "header": format!("Blackfold Service v{} — {} loaded ({})", st.version, st.loaded_models.len(), format_bytes(total_rss)),
                "hardware": format!("{} · {} RAM", st.hardware.cpu_brand, format_bytes(st.hardware.total_ram_bytes)),
                "loaded": loaded_json,
                "installed": installed_json,
                "seeding_enabled": st.p2p.seeding_enabled,
                "p2p_summary": p2p_summary,
            });
            (payload, has_loaded)
        } else {
            let payload = serde_json::json!({
                "online": false,
                "header": "Blackfold Service (Offline)",
                "loaded": [],
                "installed": [],
                "seeding_enabled": false,
            });
            (payload, false)
        };

        if let Ok(json_str) = serde_json::to_string(&payload) {
            let changed = {
                let mut c = cache.lock().await;
                c.has_loaded_models = has_loaded;
                if c.last_json.as_deref() == Some(json_str.as_str()) {
                    false
                } else {
                    c.last_json = Some(json_str.clone());
                    true
                }
            };
            if changed {
                if let Ok(c) = CString::new(json_str) {
                    unsafe { bf_tray_update_json(c.as_ptr()) };
                }
            }
        }
        has_loaded
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    {
        macos::run();
    }
    #[cfg(not(target_os = "macos"))]
    {
        eprintln!(
            "blackfold-menubar is currently implemented for macOS (AppKit NSStatusBar).\n\
             On Linux/Windows, run `blackfoldd` + `blackfold` CLI directly; tray porters can add \
             StatusNotifierItem/AppIndicator or Shell_NotifyIcon here."
        );
    }
}
