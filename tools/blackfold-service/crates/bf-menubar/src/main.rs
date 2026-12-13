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
    use std::sync::OnceLock;
    use std::time::Duration;
    use tokio::sync::mpsc;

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
                ensure_daemon_started().await;
                push_state().await;

                let mut ticker = tokio::time::interval(Duration::from_secs(2));
                loop {
                    tokio::select! {
                        _ = ticker.tick() => {
                            // Auto-restart blackfoldd if it unexpectedly died
                            ensure_daemon_started().await;
                            push_state().await;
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
                            tokio::spawn(async move {
                                handle_action(&act, &arg).await;
                                push_state().await;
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

    async fn push_state() {
        let sock = Config::socket_path();
        let status: Option<ServiceStatus> =
            match send_ipc_request_timeout(&sock, &IpcRequest::Status, Duration::from_secs(3)).await
            {
                Ok(IpcResponse::Ok { data: Some(v), .. }) => serde_json::from_value(v).ok(),
                _ => None,
            };
        let models: Vec<ModelEntry> =
            match send_ipc_request_timeout(&sock, &IpcRequest::ListModels, Duration::from_secs(3))
                .await
            {
                Ok(IpcResponse::Ok { data: Some(v), .. }) => {
                    serde_json::from_value(v).unwrap_or_default()
                }
                _ => Vec::new(),
            };

        let payload = if let Some(st) = status {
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

            serde_json::json!({
                "online": true,
                "header": format!("Blackfold Service v{} — {} loaded ({})", st.version, st.loaded_models.len(), format_bytes(total_rss)),
                "hardware": format!("{} · {} RAM", st.hardware.cpu_brand, format_bytes(st.hardware.total_ram_bytes)),
                "loaded": loaded_json,
                "installed": installed_json,
                "seeding_enabled": st.p2p.seeding_enabled,
                "p2p_summary": p2p_summary,
            })
        } else {
            serde_json::json!({
                "online": false,
                "header": "Blackfold Service (Offline)",
                "loaded": [],
                "installed": [],
                "seeding_enabled": false,
            })
        };

        if let Ok(json_str) = serde_json::to_string(&payload) {
            if let Ok(c) = CString::new(json_str) {
                unsafe { bf_tray_update_json(c.as_ptr()) };
            }
        }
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
