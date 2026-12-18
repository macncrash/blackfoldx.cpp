mod http_gateway;
mod server;
mod supervisor;

use anyhow::{bail, Context, Result};
use bf_common::config::{ensure_private_dir, Config};
use bf_common::hardware::HardwareInfo;
use bf_p2p::SeederEngine;
use server::{handle_client, DaemonState, ModelListCache};
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::sync::Arc;
use std::time::{Duration, Instant};
use supervisor::Supervisor;
use tokio::net::UnixListener;
use tokio::sync::{watch, Mutex};

/// Exclusive non-blocking advisory lock (`flock`) held for the daemon's entire lifetime so two
/// `blackfoldd` instances can NEVER race on `service.sock` or PID files.
struct DaemonLock {
    _file: std::fs::File,
}

impl DaemonLock {
    fn acquire(path: &std::path::Path) -> Result<Self> {
        let f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(path)
            .with_context(|| format!("opening lock file {}", path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 {
                bail!("another blackfoldd instance holds lock {}", path.display());
            }
        }
        Ok(Self { _file: f })
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let state_dir = Config::state_dir();
    ensure_private_dir(&state_dir)?;
    let _daemon_lock = DaemonLock::acquire(&state_dir.join("blackfoldd.lock"))?;

    let cfg = Config::load()?;
    std::fs::create_dir_all(&cfg.models_dir)
        .with_context(|| format!("ensuring models_dir {}", cfg.models_dir.display()))?;
    if !Config::config_path().exists() {
        let _ = cfg.save();
    }

    let hw = HardwareInfo::probe(cfg.max_memory_fraction);
    tracing::info!(
        "blackfoldd v{} starting on {} ({}, budget {})",
        env!("CARGO_PKG_VERSION"),
        hw.cpu_brand,
        hw.human_ram(),
        hw.human_budget()
    );

    let sock_path = Config::socket_path();
    if sock_path.exists() {
        let _ = std::fs::remove_file(&sock_path);
    }

    let listener = UnixListener::bind(&sock_path)
        .with_context(|| format!("binding Unix socket {}", sock_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))?;
    }
    std::fs::write(Config::pid_path(), std::process::id().to_string())?;

    let seeder = Arc::new(SeederEngine::new(
        cfg.p2p.seeding_enabled,
        cfg.p2p.pirateface_enabled,
        cfg.p2p.openface_enabled,
        cfg.p2p.max_upload_kib_s,
    ));

    // Start P2P seeder hashing in the background so IPC socket accepts immediately!
    if cfg.p2p.seeding_enabled {
        let seeder_bg = seeder.clone();
        let cfg_bg = cfg.clone();
        let hw_bg = hw.clone();
        tokio::spawn(async move {
            let bind = format!("0.0.0.0:{}", cfg_bg.p2p.listen_port);
            match seeder_bg.start_listener(&bind).await {
                Ok(addr) => {
                    tracing::info!("BEP-52 seeder active on {addr}");
                    let store = bf_common::store::ModelStore::new(cfg_bg.clone(), hw_bg);
                    for m in &cfg_bg.p2p.seeded_models {
                        if let Ok(entry) = store.resolve(m) {
                            let _ = seeder_bg
                                .register_model_dir(&entry.name, &entry.path, None, Vec::new())
                                .await;
                        }
                    }
                }
                Err(e) => tracing::warn!("failed to start BEP-52 seeder: {e}"),
            }
        });
    }

    let http_listen_addr = std::env::var("BLACKFOLD_HTTP_ADDR")
        .map(|v| v.trim().to_string())
        .unwrap_or_else(|_| cfg.http_listen_addr.clone());

    let proxy_http = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .read_timeout(Duration::from_secs(300))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let sup = Arc::new(Mutex::new(Supervisor::new(cfg, hw)));
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    let state = Arc::new(DaemonState {
        supervisor: sup.clone(),
        seeder: seeder.clone(),
        model_cache: Arc::new(Mutex::new(ModelListCache::default())),
        load_locks: Mutex::new(HashMap::new()),
        usage: std::sync::Mutex::new(HashMap::new()),
        proxy_http,
        started_at: Instant::now(),
        shutdown_tx: shutdown_tx.clone(),
    });

    // OpenAI + Ollama drop-in HTTP gateway (default http://127.0.0.1:11434 + [::1]:11434)
    http_gateway::spawn_http_gateways(&http_listen_addr, state.clone(), shutdown_rx.clone()).await;

    // Background idle reaper task
    let sup_reaper = sup.clone();
    let mut reaper_rx = shutdown_rx.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(10));
        loop {
            tokio::select! {
                _ = reaper_rx.changed() => {
                    if *reaper_rx.borrow() {
                        break;
                    }
                }
                _ = interval.tick() => {
                    let mut s = sup_reaper.lock().await;
                    s.reap_and_evict_idle().await;
                }
            }
        }
    });

    // Signal handler (SIGTERM / SIGINT)
    let sig_tx = shutdown_tx.clone();
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("SIGTERM handler");
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
        tracing::info!("received shutdown signal");
        let _ = sig_tx.send(true);
    });

    tracing::info!("listening on {}", sock_path.display());

    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _addr)) => {
                        let st = state.clone();
                        tokio::spawn(async move {
                            if let Err(e) = handle_client(stream, st).await {
                                tracing::debug!("IPC client error: {e}");
                            }
                        });
                    }
                    Err(e) => {
                        tracing::error!("Unix accept error (backing off): {e}");
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                }
            }
        }
    }

    tracing::info!("stopping managed workers and BEP-52 seeder...");
    seeder.stop_listener().await;
    let stopped = sup.lock().await.stop_all().await;
    tracing::info!("stopped {stopped} worker(s)");
    let _ = std::fs::remove_file(&sock_path);
    let _ = std::fs::remove_file(Config::pid_path());
    Ok(())
}
