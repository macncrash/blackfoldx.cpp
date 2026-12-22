mod cluster;
mod monitor;

use anyhow::{anyhow, bail, Context, Result};
use bf_common::config::Config;
use bf_common::hardware::{format_bytes, HardwareInfo};
use bf_common::ipc::{send_ipc_request, IpcRequest, IpcResponse, LoadedModelInfo, ServiceStatus};
use bf_common::store::{ModelEntry, ModelStore};
use bf_download::{
    analyze_hf_repo, download_git_repo, download_hf_repo, is_git_source, GitDownloadOptions,
    HfDownloadOptions,
};
use bf_migrate::{
    default_ollama_models_root, migrate_ollama_models, remove_ollama_installation, TransferMode,
};
use bf_p2p::{is_p2p_source, pull_p2p_source, P2pPullOptions, TorrentMetainfo};
use clap::{Parser, Subcommand};
use futures_util::StreamExt;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "blackfold",
    version,
    about = "Lightweight local LLM service, downloader, and Ollama replacement for Blackfold"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// List locally installed models across the common store and HF cache
    #[command(alias = "list")]
    Ls {
        #[arg(long)]
        json: bool,
    },

    /// List currently running/loaded models in blackfoldd
    Ps {
        #[arg(long)]
        json: bool,
    },

    /// Run a model (auto-starts daemon, loads warm worker, streams chat or one-shot reply)
    Run {
        /// Model name, alias, HF repo, or local path
        model: String,
        /// Optional one-shot prompt (if omitted, opens interactive chat or reads piped stdin)
        prompt: Vec<String>,
        /// Idle auto-unload timeout in seconds (0 = keep loaded)
        #[arg(long)]
        keep_alive: Option<u64>,
        /// Override context length
        #[arg(long)]
        context: Option<u64>,
        /// Optional system prompt override
        #[arg(long)]
        system: Option<String>,
        /// Sampling temperature
        #[arg(long)]
        temperature: Option<f32>,
        /// Run embedding endpoint instead of chat completions
        #[arg(long)]
        embed: bool,
    },

    /// Stop/unload a running model (or --all)
    Stop {
        model: Option<String>,
        #[arg(long)]
        all: bool,
    },

    /// Show detailed metadata, format, and hardware compatibility for a model
    Show {
        model: String,
        #[arg(long)]
        json: bool,
    },

    /// Remove a managed model from the common Blackfold model store
    Rm {
        model: String,
        #[arg(short = 'y', long)]
        yes: bool,
    },

    /// Create a short alias for an existing model (zero disk copy)
    #[command(alias = "cp")]
    Alias {
        source: String,
        alias: String,
    },

    /// Analyze a Hugging Face repo before downloading (GGUF quant ratings + Mac hardware fit)
    Analyze {
        repo: String,
        #[arg(long)]
        endpoint: Option<String>,
        #[arg(long)]
        proxy: Option<String>,
        #[arg(long)]
        json: bool,
    },

    /// Download a model from Hugging Face, a local Git server, PirateFace (pf://), or OpenFace (of://)
    Pull {
        /// Source: org/repo[:quant], hf://..., http(s)://.../repo.git, git@..., pf://org/repo, of://org/repo, or file.torrent
        source: String,
        /// Custom Hugging Face endpoint mirror
        #[arg(long)]
        endpoint: Option<String>,
        /// HTTP or SOCKS5 proxy URL
        #[arg(long)]
        proxy: Option<String>,
        /// Parallel chunk connections per large file (1-16)
        #[arg(short = 'c', long, default_value_t = 8)]
        connections: usize,
        /// Optional custom local model name
        #[arg(long)]
        name: Option<String>,
        /// Optional git branch for Git sources
        #[arg(long)]
        branch: Option<String>,
        /// Override Apple Silicon / RAM incompatibility refusal
        #[arg(long)]
        force: bool,
        /// Disable Hugging Face fallback when pulling via pf:// or of://
        #[arg(long)]
        no_hf_fallback: bool,
    },

    /// Manage opt-in PirateFace / OpenFace BEP-52 BitTorrent zero-copy seeding
    Seed {
        #[command(subcommand)]
        action: SeedCommands,
    },

    /// Migrate existing models from Ollama (~/.ollama/models) into the common Blackfold store
    MigrateOllama {
        /// Copy blobs (safe default) instead of moving them
        #[arg(long, conflicts_with = "move_files")]
        copy: bool,
        /// Move weight blobs to save disk space
        #[arg(long = "move", conflicts_with = "copy")]
        move_files: bool,
        /// Override Ollama models directory (defaults to ~/.ollama/models)
        #[arg(long)]
        ollama_dir: Option<PathBuf>,
        /// Show what would be migrated without touching disk
        #[arg(long)]
        dry_run: bool,
        /// Skip SHA-256 verification of Ollama blobs
        #[arg(long)]
        skip_verify: bool,
        /// Smoke-test every migrated model through blackfoldd after migration
        #[arg(long)]
        smoke_test: bool,
        /// Remove Ollama app, CLI, and ~/.ollama after successful migration
        #[arg(long)]
        remove_ollama: bool,
        /// Skip confirmation prompts
        #[arg(short = 'y', long)]
        yes: bool,
    },

    /// Start the background blackfoldd daemon (or verify it is running)
    Serve {
        /// Run in foreground instead of backgrounding
        #[arg(long)]
        foreground: bool,
    },

    /// Show daemon status, hardware profile, running models, and P2P status
    Status {
        #[arg(long)]
        json: bool,
    },

    /// Interactive live TUI monitor for blackfoldd (GPU/CPU/RAM/Net, per-model tok/s & usage)
    #[command(alias = "top")]
    Monitor {
        /// Refresh interval in seconds
        #[arg(long, default_value_t = 1)]
        interval: u64,
        /// Focus on a specific model's one-off usage & telemetry
        #[arg(short = 'm', long)]
        model: Option<String>,
        /// Render a single snapshot and exit
        #[arg(long)]
        once: bool,
    },

    /// Declarative multi-node cluster supervisor (validate, check, up, status, down, logs)
    Cluster(cluster::ClusterArgs),

    /// Gracefully stop the blackfoldd daemon and all managed workers
    Shutdown,
}

#[derive(Subcommand)]
enum SeedCommands {
    /// Show BEP-52 seeding status, active torrents, and magnet URIs
    Status,
    /// Enable zero-copy BEP-52 seeding in blackfoldd
    Enable,
    /// Disable BEP-52 seeding in blackfoldd
    Disable,
    /// Add a local model to the zero-copy BEP-52 seeder
    Add { model: String },
    /// Remove a local model from the seeder
    Rm { model: String },
    /// Export a deterministic BEP-52 hybrid .torrent file for a local model
    ExportTorrent {
        model: String,
        #[arg(short = 'o', long)]
        out: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Ls { json } => cmd_ls(json).await,
        Commands::Ps { json } => cmd_ps(json).await,
        Commands::Run {
            model,
            prompt,
            keep_alive,
            context,
            system,
            temperature,
            embed,
        } => cmd_run(model, prompt, keep_alive, context, system, temperature, embed).await,
        Commands::Stop { model, all } => cmd_stop(model, all).await,
        Commands::Show { model, json } => cmd_show(&model, json).await,
        Commands::Rm { model, yes } => cmd_rm(&model, yes).await,
        Commands::Alias { source, alias } => cmd_alias(&source, &alias).await,
        Commands::Analyze {
            repo,
            endpoint,
            proxy,
            json,
        } => cmd_analyze(&repo, endpoint.as_deref(), proxy.as_deref(), json).await,
        Commands::Pull {
            source,
            endpoint,
            proxy,
            connections,
            name,
            branch,
            force,
            no_hf_fallback,
        } => {
            cmd_pull(
                &source,
                endpoint,
                proxy,
                connections,
                name,
                branch,
                force,
                no_hf_fallback,
            )
            .await
        }
        Commands::Seed { action } => cmd_seed(action).await,
        Commands::MigrateOllama {
            copy,
            move_files,
            ollama_dir,
            dry_run,
            skip_verify,
            smoke_test,
            remove_ollama,
            yes,
        } => {
            let mode = if move_files && !copy {
                TransferMode::Move
            } else {
                TransferMode::Copy
            };
            cmd_migrate_ollama(
                mode,
                ollama_dir,
                dry_run,
                !skip_verify,
                smoke_test,
                remove_ollama,
                yes,
            )
            .await
        }
        Commands::Serve { foreground } => cmd_serve(foreground).await,
        Commands::Status { json } => cmd_status(json).await,
        Commands::Monitor {
            interval,
            model,
            once,
        } => monitor::cmd_monitor(interval, model, once).await,
        Commands::Cluster(args) => cluster::cmd_cluster(args).await,
        Commands::Shutdown => cmd_shutdown().await,
    }
}

async fn ensure_daemon_running() -> Result<()> {
    let sock = Config::socket_path();
    if send_ipc_request(&sock, &IpcRequest::Health).await.is_ok() {
        return Ok(());
    }
    let daemon_bin = find_daemon_binary()?;
    let log_dir = Config::log_dir();
    let _ = std::fs::create_dir_all(&log_dir);
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("blackfoldd.log"))?;
    let log_err = log_file.try_clone()?;

    let mut cmd = Command::new(&daemon_bin);
    cmd.stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err))
        .stdin(Stdio::null());
    // Detach into its own process group so Ctrl-C in `blackfold run` NEVER kills blackfoldd!
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.spawn()
        .with_context(|| format!("spawning {}", daemon_bin.display()))?;

    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if send_ipc_request(&sock, &IpcRequest::Health).await.is_ok() {
            return Ok(());
        }
    }
    bail!(
        "blackfoldd did not become ready on {} (check {})",
        sock.display(),
        log_dir.join("blackfoldd.log").display()
    );
}

fn find_daemon_binary() -> Result<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("blackfoldd");
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }
    for c in [
        "/usr/local/bin/blackfoldd",
        "/opt/homebrew/bin/blackfoldd",
    ] {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Some(home) = dirs::home_dir() {
        let local = home.join(".local/bin/blackfoldd");
        if local.is_file() {
            return Ok(local);
        }
    }
    Ok(PathBuf::from("blackfoldd"))
}

async fn cmd_serve(foreground: bool) -> Result<()> {
    let sock = Config::socket_path();
    if send_ipc_request(&sock, &IpcRequest::Health).await.is_ok() {
        println!("blackfoldd is already running at {}", sock.display());
        return Ok(());
    }
    let bin = find_daemon_binary()?;
    if foreground {
        let status = Command::new(&bin).status()?;
        if !status.success() {
            bail!("blackfoldd exited with {status}");
        }
    } else {
        ensure_daemon_running().await?;
        println!("blackfoldd started (socket: {})", sock.display());
    }
    Ok(())
}

async fn cmd_status(json: bool) -> Result<()> {
    let sock = Config::socket_path();
    let resp = send_ipc_request(&sock, &IpcRequest::Status).await?;
    let st: ServiceStatus = decode_ok_data(resp)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&st)?);
        return Ok(());
    }
    println!(
        "Blackfold Service v{} (pid {}, uptime {}s)",
        st.version, st.pid, st.uptime_secs
    );
    println!(
        "Hardware:    {} ({} RAM, {} model budget)",
        st.hardware.cpu_brand,
        format_bytes(st.hardware.total_ram_bytes),
        format_bytes(st.hardware.recommended_model_budget_bytes)
    );
    println!("Models Dir:  {}", st.models_dir);
    println!(
        "Models:      {} installed, {} loaded",
        st.installed_count,
        st.loaded_models.len()
    );
    println!(
        "P2P Seeding: {} (PirateFace: {}, OpenFace: {}, active torrents: {})",
        if st.p2p.seeding_enabled { "ON" } else { "OFF" },
        if st.p2p.pirateface_enabled { "on" } else { "off" },
        if st.p2p.openface_enabled { "on" } else { "off" },
        st.p2p.active_torrents.len()
    );
    Ok(())
}

async fn cmd_shutdown() -> Result<()> {
    let resp = send_ipc_request(&Config::socket_path(), &IpcRequest::Shutdown).await?;
    print_ok_msg(resp)
}

async fn cmd_ls(json: bool) -> Result<()> {
    let models: Vec<ModelEntry> = match send_ipc_request(&Config::socket_path(), &IpcRequest::ListModels).await {
        Ok(resp) => decode_ok_data(resp)?,
        Err(_) => {
            let cfg = Config::load()?;
            let hw = HardwareInfo::probe(cfg.max_memory_fraction);
            ModelStore::new(cfg, hw).list()?
        }
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&models)?);
        return Ok(());
    }
    if models.is_empty() {
        println!("No models found. Run `blackfold pull <repo>` or `blackfold migrate-ollama`.");
        return Ok(());
    }

    println!(
        "{:<42} {:<16} {:<10} {:<10} {:<13} {:<12}",
        "NAME", "FORMAT", "QUANT", "SIZE", "BACKEND", "FIT"
    );
    for m in models {
        let quant = m.quantization.as_deref().unwrap_or("-");
        println!(
            "{:<42} {:<16} {:<10} {:<10} {:<13} {:<12}",
            truncate(&m.name, 41),
            m.format.to_string(),
            truncate(quant, 9),
            format_bytes(m.size_bytes),
            m.backend.to_string(),
            m.verdict.to_string()
        );
    }
    Ok(())
}

async fn cmd_ps(json: bool) -> Result<()> {
    let resp = send_ipc_request(&Config::socket_path(), &IpcRequest::Ps).await?;
    let loaded: Vec<LoadedModelInfo> = decode_ok_data(resp)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&loaded)?);
        return Ok(());
    }
    if loaded.is_empty() {
        println!("No models currently loaded.");
        return Ok(());
    }
    println!(
        "{:<34} {:<13} {:<8} {:<10} {:<22} {:<12}",
        "NAME", "BACKEND", "PID", "RSS", "ENDPOINT", "UNTIL"
    );
    for m in loaded {
        let until = match m.idle_remaining_secs {
            None => "forever".to_string(),
            Some(s) if s >= 60 => format!("{}m {}s", s / 60, s % 60),
            Some(s) => format!("{s}s"),
        };
        println!(
            "{:<34} {:<13} {:<8} {:<10} {:<22} {:<12}",
            truncate(&m.name, 33),
            m.backend.to_string(),
            m.pid,
            format_bytes(m.rss_bytes),
            m.endpoint,
            until
        );
    }
    Ok(())
}

async fn cmd_show(model: &str, json: bool) -> Result<()> {
    let entry: ModelEntry = match send_ipc_request(
        &Config::socket_path(),
        &IpcRequest::ShowModel {
            name: model.to_string(),
        },
    )
    .await
    {
        Ok(resp) => decode_ok_data(resp)?,
        Err(_) => {
            let cfg = Config::load()?;
            let hw = HardwareInfo::probe(cfg.max_memory_fraction);
            ModelStore::new(cfg, hw).resolve(model)?
        }
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&entry)?);
        return Ok(());
    }

    println!("Name:         {}", entry.name);
    if !entry.aliases.is_empty() {
        println!("Aliases:      {}", entry.aliases.join(", "));
    }
    println!("Path:         {}", entry.path.display());
    println!("Entrypoint:   {}", entry.entrypoint.display());
    println!("Managed:      {}", entry.managed);
    println!("Format:       {}", entry.format);
    println!("Backend:      {}", entry.backend);
    println!("Architecture: {}", entry.architecture.as_deref().unwrap_or("-"));
    println!("Quantization: {}", entry.quantization.as_deref().unwrap_or("-"));
    println!(
        "Context:      {}",
        entry
            .context_length
            .map(|c| c.to_string())
            .unwrap_or_else(|| "-".into())
    );
    println!("Disk Size:    {}", format_bytes(entry.size_bytes));
    println!("Est. RAM:     {}", format_bytes(entry.estimated_ram_bytes));
    println!("Embedding:    {}", entry.is_embedding);
    println!("Fit Verdict:  {}", entry.verdict);
    for note in &entry.notes {
        println!("  - {note}");
    }
    if let Some(ref p) = entry.profile {
        if let Some(ref src) = p.source {
            println!("Source:       {src}");
        }
        if let Some(ref sys) = p.system_prompt {
            println!("System:       {sys}");
        }
        if let Some(ref sha) = p.sha256 {
            println!("SHA-256:      {sha}");
        }
    }
    Ok(())
}

async fn cmd_stop(model: Option<String>, all: bool) -> Result<()> {
    let resp = send_ipc_request(&Config::socket_path(), &IpcRequest::StopModel { name: model, all }).await?;
    print_ok_msg(resp)
}

async fn cmd_rm(model: &str, yes: bool) -> Result<()> {
    if !yes {
        print!("Remove managed model '{model}' from disk? [y/N] ");
        io::stdout().flush()?;
        let mut line = String::new();
        io::stdin().read_line(&mut line)?;
        if !matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            println!("Cancelled.");
            return Ok(());
        }
    }
    match send_ipc_request(
        &Config::socket_path(),
        &IpcRequest::RemoveModel {
            name: model.to_string(),
        },
    )
    .await
    {
        Ok(resp) => print_ok_msg(resp),
        Err(_) => {
            let cfg = Config::load()?;
            let hw = HardwareInfo::probe(cfg.max_memory_fraction);
            let freed = ModelStore::new(cfg, hw).remove_managed(model)?;
            println!("removed '{model}' (freed {})", format_bytes(freed));
            Ok(())
        }
    }
}

async fn cmd_alias(source: &str, alias: &str) -> Result<()> {
    match send_ipc_request(
        &Config::socket_path(),
        &IpcRequest::SetAlias {
            alias: alias.to_string(),
            target: source.to_string(),
        },
    )
    .await
    {
        Ok(resp) => print_ok_msg(resp),
        Err(_) => {
            let mut cfg = Config::load()?;
            let hw = HardwareInfo::probe(cfg.max_memory_fraction);
            let entry = ModelStore::new(cfg.clone(), hw).resolve(source)?;
            cfg.aliases.insert(alias.to_string(), entry.name.clone());
            cfg.save()?;
            println!("aliased '{alias}' -> '{}'", entry.name);
            Ok(())
        }
    }
}

async fn cmd_analyze(
    repo: &str,
    endpoint: Option<&str>,
    proxy: Option<&str>,
    json: bool,
) -> Result<()> {
    let cfg = Config::load()?;
    let hw = HardwareInfo::probe(cfg.max_memory_fraction);
    let analysis = analyze_hf_repo(repo, endpoint, proxy, &hw).await?;
    if json {
        println!("{}", serde_json::to_string_pretty(&analysis)?);
        return Ok(());
    }
    println!("Repository:  {}@{}", analysis.repo_id, analysis.revision);
    println!("Hardware:    {} ({} RAM, {} budget)", hw.cpu_brand, hw.human_ram(), hw.human_budget());
    println!("Format:      {}", analysis.inspection.format);
    println!("Backend:     {}", analysis.inspection.backend);
    println!("Fit Verdict: {}", analysis.inspection.verdict);
    for note in &analysis.inspection.notes {
        println!("  - {note}");
    }
    if !analysis.gguf_variants.is_empty() {
        println!("\nGGUF Quantization Variants:");
        println!(
            "{:<10} {:<10} {:<10} {:<8} {:<6} {}",
            "QUANT", "SIZE", "EST RAM", "QUALITY", "FITS", "RECOMMENDED"
        );
        for v in &analysis.gguf_variants {
            let stars = "★".repeat(v.quality_stars as usize)
                + &"☆".repeat(5usize.saturating_sub(v.quality_stars as usize));
            println!(
                "{:<10} {:<10} {:<10} {:<8} {:<6} {}",
                v.quant,
                format_bytes(v.total_bytes),
                format_bytes(v.estimated_ram_bytes),
                stars,
                if v.fits_hardware { "yes" } else { "NO" },
                if v.recommended { "RECOMMENDED" } else { "" }
            );
        }
        println!(
            "\nDownload a specific quant with: blackfold pull {}:q4_k_m",
            analysis.repo_id
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_pull(
    source: &str,
    endpoint: Option<String>,
    proxy: Option<String>,
    connections: usize,
    name: Option<String>,
    branch: Option<String>,
    force: bool,
    no_hf_fallback: bool,
) -> Result<()> {
    let cfg = Config::load()?;
    let hw = HardwareInfo::probe(cfg.max_memory_fraction);
    std::fs::create_dir_all(&cfg.models_dir)?;

    if is_p2p_source(source) {
        println!("Pulling via P2P (BEP-52 / WebSeed): {source}");
        let res = pull_p2p_source(
            source,
            &cfg.models_dir,
            &hw,
            &P2pPullOptions {
                hf_fallback: !no_hf_fallback,
                force,
                target_name: name,
                proxy,
            },
        )
        .await?;
        println!(
            "Downloaded '{}' via {} ({}) -> {}",
            res.model_name,
            res.protocol,
            format_bytes(res.total_bytes),
            res.dest_dir.display()
        );
        if let Some(ih) = res.infohash_v2 {
            println!("BEP-52 infohash v2: {ih}");
        }
        return Ok(());
    }

    if is_git_source(source) {
        println!("Cloning model from Git server: {source}");
        let res = download_git_repo(
            source,
            &cfg.models_dir,
            &hw,
            &GitDownloadOptions {
                branch,
                target_name: name,
                force,
            },
        )
        .await?;
        println!(
            "Cloned '{}' ({}) -> {}",
            res.model_name,
            format_bytes(res.total_bytes),
            res.dest_dir.display()
        );
        return Ok(());
    }

    println!(
        "Analyzing & pulling from Hugging Face ({} connections/file): {source}",
        connections
    );
    let res = download_hf_repo(
        source,
        &cfg.models_dir,
        &hw,
        &HfDownloadOptions {
            endpoint,
            proxy,
            connections_per_file: connections,
            max_concurrent_files: 4,
            force,
            target_name: name,
        },
    )
    .await?;
    println!(
        "Downloaded '{}' ({} files, {}) -> {}",
        res.model_name,
        res.files_downloaded,
        format_bytes(res.total_bytes),
        res.dest_dir.display()
    );
    Ok(())
}

async fn cmd_run(
    model: String,
    prompt_parts: Vec<String>,
    keep_alive: Option<u64>,
    context: Option<u64>,
    system_override: Option<String>,
    temperature: Option<f32>,
    embed: bool,
) -> Result<()> {
    ensure_daemon_running().await?;

    // Auto-pull if model is not local and looks like a remote repo/URL
    let cfg = Config::load()?;
    let hw = HardwareInfo::probe(cfg.max_memory_fraction);
    if ModelStore::new(cfg.clone(), hw.clone()).resolve(&model).is_err() {
        if model.contains('/') || is_p2p_source(&model) || is_git_source(&model) {
            eprintln!("Model '{model}' not found locally; pulling first...");
            cmd_pull(&model, None, None, 8, None, None, false, false).await?;
        }
    }

    let sock = Config::socket_path();
    let resp = send_ipc_request(
        &sock,
        &IpcRequest::LoadModel {
            name: model.clone(),
            keep_alive_secs: keep_alive,
            context_length: context,
        },
    )
    .await?;
    let loaded: LoadedModelInfo = decode_ok_data(resp)?;

    // Loopback client: bypass HTTP_PROXY, no total deadline (supports long generations), per-chunk idle timeout
    let client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(120))
        .build()?;

    // Embedding mode
    if embed || loaded.is_embedding {
        let input = if !prompt_parts.is_empty() {
            prompt_parts.join(" ")
        } else if !io::stdin().is_terminal() {
            let mut s = String::new();
            io::stdin().read_to_string(&mut s)?;
            s.trim().to_string()
        } else {
            bail!("embedding model '{}' requires input text: `blackfold run {} \"your text\"`", loaded.name, loaded.name);
        };
        let url = format!("{}/v1/embeddings", loaded.endpoint);
        let body = serde_json::json!({ "model": loaded.name, "input": input });
        let r = client.post(&url).json(&body).send().await?;
        if !r.status().is_success() {
            bail!("embeddings request failed: HTTP {} {}", r.status(), r.text().await?);
        }
        let val: serde_json::Value = r.json().await?;
        let dims = val["data"][0]["embedding"]
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0);
        println!("Embedding computed ({dims} dimensions) via {} ({})", loaded.name, loaded.backend);
        if let Some(arr) = val["data"][0]["embedding"].as_array() {
            let preview: Vec<String> = arr.iter().take(6).map(|v| format!("{:.5}", v.as_f64().unwrap_or(0.0))).collect();
            println!("Preview: [{} ...]", preview.join(", "));
        }
        let _ = send_ipc_request(&sock, &IpcRequest::TouchModel { name: loaded.name }).await;
        return Ok(());
    }

    // Resolve default system prompt & sampling defaults from profile if any
    let mut system_prompt = system_override;
    let mut eff_temp = temperature;
    let mut eff_top_p: Option<f32> = None;
    if let Ok(entry) = ModelStore::new(cfg, hw).resolve(&loaded.name) {
        if let Some(prof) = entry.profile {
            if system_prompt.is_none() {
                system_prompt = prof.system_prompt;
            }
            if eff_temp.is_none() {
                eff_temp = prof.temperature;
            }
            eff_top_p = prof.top_p;
        }
    }

    // One-shot prompt (argv or piped stdin)
    let one_shot = if !prompt_parts.is_empty() {
        Some(prompt_parts.join(" "))
    } else if !io::stdin().is_terminal() {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s)?;
        Some(s.trim().to_string())
    } else {
        None
    };

    if let Some(user_prompt) = one_shot {
        let mut messages = Vec::new();
        if let Some(ref sys) = system_prompt {
            messages.push(serde_json::json!({"role": "system", "content": sys}));
        }
        messages.push(serde_json::json!({"role": "user", "content": user_prompt}));
        let _ = stream_chat_turn(&client, &loaded, &messages, eff_temp, eff_top_p, &sock).await?;
        let _ = send_ipc_request(&sock, &IpcRequest::TouchModel { name: loaded.name }).await;
        return Ok(());
    }

    // Interactive terminal chat loop
    eprintln!(
        "Connected to '{}' via {} ({}). Type /bye or Ctrl-D to exit; /help for commands.",
        loaded.name, loaded.backend, loaded.endpoint
    );
    let mut history: Vec<serde_json::Value> = Vec::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        print!(">>> ");
        stdout.flush()?;
        let mut line = String::new();
        let n = stdin.lock().read_line(&mut line)?;
        if n == 0 {
            println!();
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "/bye" | "/exit" | "/quit" => break,
            "/clear" => {
                history.clear();
                eprintln!("Conversation cleared.");
                continue;
            }
            "/help" => {
                eprintln!("Commands: /bye, /clear, /system <text>, /ps, /help");
                continue;
            }
            "/ps" => {
                let _ = cmd_ps(false).await;
                continue;
            }
            _ if trimmed.starts_with("/system") => {
                let rest = trimmed.trim_start_matches("/system").trim();
                system_prompt = if rest.is_empty() { None } else { Some(rest.to_string()) };
                eprintln!("System prompt updated.");
                continue;
            }
            _ => {}
        }

        let mut messages = Vec::new();
        if let Some(ref sys) = system_prompt {
            messages.push(serde_json::json!({"role": "system", "content": sys}));
        }
        messages.extend(history.iter().cloned());
        messages.push(serde_json::json!({"role": "user", "content": trimmed}));

        match stream_chat_turn(&client, &loaded, &messages, eff_temp, eff_top_p, &sock).await {
            Ok(reply) => {
                history.push(serde_json::json!({"role": "user", "content": trimmed}));
                history.push(serde_json::json!({"role": "assistant", "content": reply}));
                let _ = send_ipc_request(&sock, &IpcRequest::TouchModel { name: loaded.name.clone() }).await;
            }
            Err(e) => {
                eprintln!("Error: {e}");
            }
        }
    }

    Ok(())
}

async fn stream_chat_turn(
    client: &reqwest::Client,
    loaded: &LoadedModelInfo,
    messages: &[serde_json::Value],
    temperature: Option<f32>,
    top_p: Option<f32>,
    sock: &std::path::Path,
) -> Result<String> {
    let url = format!("{}/v1/chat/completions", loaded.endpoint);
    let mut body = serde_json::json!({
        "model": loaded.name,
        "messages": messages,
        "stream": true,
    });
    if let Some(t) = temperature {
        body["temperature"] = serde_json::json!(t);
    }
    if let Some(p) = top_p {
        body["top_p"] = serde_json::json!(p);
    }

    let resp = client.post(&url).json(&body).send().await?;
    if !resp.status().is_success() {
        bail!("HTTP {} from backend: {}", resp.status(), resp.text().await?);
    }

    // Buffer raw bytes until '\n' so multi-byte UTF-8 sequences split across chunks NEVER corrupt!
    let mut full_reply = String::new();
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut stream = resp.bytes_stream();
    let mut stdout = io::stdout();
    let mut last_touch = tokio::time::Instant::now();
    let mut done = false;

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        raw_buf.extend_from_slice(&bytes);

        // Keep idle TTL fresh during long generations (>30s)
        if last_touch.elapsed() >= Duration::from_secs(30) {
            let _ = send_ipc_request(
                sock,
                &IpcRequest::TouchModel {
                    name: loaded.name.clone(),
                },
            )
            .await;
            last_touch = tokio::time::Instant::now();
        }

        while let Some(pos) = raw_buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = raw_buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let trimmed = line.trim();
            let Some(payload) = trimmed.strip_prefix("data:") else {
                continue;
            };
            let payload = payload.trim();
            if payload == "[DONE]" {
                done = true;
                break;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) {
                if let Some(err) = val.get("error") {
                    bail!("backend stream error: {err}");
                }
                if let Some(delta) = val["choices"][0]["delta"]["content"].as_str() {
                    print!("{delta}");
                    stdout.flush()?;
                    full_reply.push_str(delta);
                }
            }
        }
        if done {
            break;
        }
    }
    println!();
    Ok(full_reply)
}

async fn cmd_seed(action: SeedCommands) -> Result<()> {
    match action {
        SeedCommands::Status => {
            ensure_daemon_running().await?;
            let resp = send_ipc_request(&Config::socket_path(), &IpcRequest::P2pStatus).await?;
            let st: bf_common::ipc::P2pStatusInfo = decode_ok_data(resp)?;
            println!(
                "BEP-52 Seeding: {} (listen: {})",
                if st.seeding_enabled { "ENABLED" } else { "DISABLED" },
                st.listen_addr.as_deref().unwrap_or("-")
            );
            println!(
                "Protocols:      PirateFace={}  OpenFace={}",
                st.pirateface_enabled, st.openface_enabled
            );
            for t in st.active_torrents {
                println!(
                    "  - {} | {} | v2:{} | peers:{} | up:{}",
                    t.name,
                    format_bytes(t.total_bytes),
                    &t.infohash_v2[..16.min(t.infohash_v2.len())],
                    t.peers_connected,
                    format_bytes(t.bytes_uploaded)
                );
                println!("    {}", t.magnet_uri);
            }
            Ok(())
        }
        SeedCommands::Enable => {
            ensure_daemon_running().await?;
            let resp = send_ipc_request(
                &Config::socket_path(),
                &IpcRequest::P2pSetSeeding { enabled: true },
            )
            .await?;
            print_ok_msg(resp)
        }
        SeedCommands::Disable => {
            ensure_daemon_running().await?;
            let resp = send_ipc_request(
                &Config::socket_path(),
                &IpcRequest::P2pSetSeeding { enabled: false },
            )
            .await?;
            print_ok_msg(resp)
        }
        SeedCommands::Add { model } => {
            ensure_daemon_running().await?;
            let resp = send_ipc_request(
                &Config::socket_path(),
                &IpcRequest::P2pSeedModel {
                    name: model,
                    enable: true,
                },
            )
            .await?;
            let data: serde_json::Value = decode_ok_data(resp)?;
            println!("{}", serde_json::to_string_pretty(&data)?);
            Ok(())
        }
        SeedCommands::Rm { model } => {
            ensure_daemon_running().await?;
            let resp = send_ipc_request(
                &Config::socket_path(),
                &IpcRequest::P2pSeedModel {
                    name: model,
                    enable: false,
                },
            )
            .await?;
            print_ok_msg(resp)
        }
        SeedCommands::ExportTorrent { model, out } => {
            let cfg = Config::load()?;
            let hw = HardwareInfo::probe(cfg.max_memory_fraction);
            let entry = ModelStore::new(cfg, hw).resolve(&model)?;
            let meta = TorrentMetainfo::generate_from_path(
                &entry.name,
                &entry.path,
                bf_p2p::metainfo::DEFAULT_PIECE_LENGTH,
                vec![
                    bf_p2p::session::PIRATEFACE_TRACKER.to_string(),
                    bf_p2p::session::OPENFACE_TRACKER.to_string(),
                ],
                Vec::new(),
            )?;
            let out_path = out.unwrap_or_else(|| {
                PathBuf::from(format!(
                    "{}.torrent",
                    bf_common::store::sanitize_dir_name(&entry.name)
                ))
            });
            std::fs::write(&out_path, &meta.raw_bencode)?;
            println!("Exported BEP-52 hybrid torrent -> {}", out_path.display());
            println!("Infohash v2: {}", meta.infohash_v2_hex());
            if let Some(v1) = meta.infohash_v1_hex() {
                println!("Infohash v1: {v1}");
            }
            println!("Magnet:      {}", meta.magnet_uri());
            Ok(())
        }
    }
}

async fn cmd_migrate_ollama(
    mode: TransferMode,
    ollama_dir: Option<PathBuf>,
    dry_run: bool,
    verify_sha256: bool,
    smoke_test: bool,
    remove_ollama: bool,
    yes: bool,
) -> Result<()> {
    let mut cfg = Config::load()?;
    let hw = HardwareInfo::probe(cfg.max_memory_fraction);
    let src_root = ollama_dir.unwrap_or_else(default_ollama_models_root);

    println!(
        "Scanning Ollama store at {} -> {}",
        src_root.display(),
        cfg.models_dir.display()
    );
    let summary = migrate_ollama_models(
        &src_root,
        &cfg.models_dir,
        mode,
        verify_sha256,
        dry_run,
        &hw,
    )?;

    if summary.models.is_empty() {
        println!("No Ollama models found under {}.", src_root.display());
        return Ok(());
    }

    for m in &summary.models {
        println!(
            "  {} {} ({}, {}, sha256_ok={}, dest={})",
            if m.skipped_existing {
                "[EXISTS]"
            } else if dry_run {
                "[PLAN]  "
            } else {
                "[OK]    "
            },
            m.ollama_name,
            m.format,
            format_bytes(m.size_bytes),
            m.sha256_verified,
            m.dest_dir.display()
        );
        if !dry_run {
            cfg.aliases
                .insert(m.ollama_name.clone(), m.blackfold_name.clone());
        }
    }
    if !dry_run {
        cfg.save()?;
    }

    if !summary.skipped_manifests.is_empty() {
        println!("\nSkipped Ollama manifests:");
        for s in &summary.skipped_manifests {
            println!("  [SKIP]  {s}");
        }
    }
    if !summary.failed_models.is_empty() {
        println!("\nFailed Ollama migrations:");
        for f in &summary.failed_models {
            println!("  [FAIL]  {f}");
        }
    }

    if smoke_test && !dry_run {
        println!("\nRunning live smoke tests on migrated models...");
        ensure_daemon_running().await?;
        let sock = Config::socket_path();
        let client = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(60))
            .build()?;
        for m in &summary.models {
            print!("  Testing {} ... ", m.ollama_name);
            io::stdout().flush()?;
            let resp = send_ipc_request(
                &sock,
                &IpcRequest::LoadModel {
                    name: m.ollama_name.clone(),
                    keep_alive_secs: Some(60),
                    context_length: None,
                },
            )
            .await?;
            let loaded: LoadedModelInfo = decode_ok_data(resp)?;
            if loaded.is_embedding {
                let r = client
                    .post(format!("{}/v1/embeddings", loaded.endpoint))
                    .json(&serde_json::json!({"model": loaded.name, "input": "hello blackfold"}))
                    .send()
                    .await?;
                if !r.status().is_success() {
                    bail!("smoke test failed for {}: HTTP {}", loaded.name, r.status());
                }
                let val: serde_json::Value = r.json().await?;
                let dims = val["data"][0]["embedding"].as_array().map(|a| a.len()).unwrap_or(0);
                if dims == 0 {
                    bail!("smoke test failed for {}: empty embedding vector", loaded.name);
                }
                println!("PASS (embedding {dims} dims via {})", loaded.backend);
            } else {
                let r = client
                    .post(format!("{}/v1/chat/completions", loaded.endpoint))
                    .json(&serde_json::json!({
                        "model": loaded.name,
                        "messages": [{"role": "user", "content": "Reply with exactly OK."}],
                        "max_tokens": 16,
                        "temperature": 0.0
                    }))
                    .send()
                    .await?;
                if !r.status().is_success() {
                    bail!("smoke test failed for {}: HTTP {}", loaded.name, r.status());
                }
                let val: serde_json::Value = r.json().await?;
                let txt = val["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .trim();
                if txt.is_empty() {
                    bail!("smoke test failed for {}: empty chat completion reply", loaded.name);
                }
                println!("PASS (reply: {:?} via {})", txt, loaded.backend);
            }
            let _ = send_ipc_request(
                &sock,
                &IpcRequest::StopModel {
                    name: Some(loaded.name),
                    all: false,
                },
            )
            .await;
        }
    }

    if remove_ollama {
        // Hard safety gate: NEVER delete Ollama unless every manifest migrated cleanly AND passed SHA-256!
        if !dry_run && !summary.safe_to_remove_ollama() {
            bail!(
                "refusing --remove-ollama: not all Ollama manifests passed SHA-256 verification (skipped={}, failed={}, unverified={}). Re-run without --skip-verify and resolve skipped/failed models first.",
                summary.skipped_manifests.len(),
                summary.failed_models.len(),
                summary.models.iter().filter(|m| !m.sha256_verified).count()
            );
        }
        let preview = remove_ollama_installation(true)?;
        println!("\nOllama removal targets:");
        for p in &preview.removed_paths {
            println!("  - {}", p.display());
        }
        if dry_run {
            return Ok(());
        }
        if !yes {
            print!("Stop and remove Ollama from this machine? [y/N] ");
            io::stdout().flush()?;
            let mut line = String::new();
            io::stdin().read_line(&mut line)?;
            if !matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
                println!("Kept Ollama installed.");
                return Ok(());
            }
        }
        let report = remove_ollama_installation(false)?;
        println!(
            "Stopped: {:?} | Removed {} path(s).",
            report.stopped_processes,
            report.removed_paths.len()
        );
        for note in report.notes {
            println!("  Note: {note}");
        }
    }

    Ok(())
}

fn decode_ok_data<T: serde::de::DeserializeOwned>(resp: IpcResponse) -> Result<T> {
    match resp {
        IpcResponse::Ok { data: Some(v), .. } => Ok(serde_json::from_value(v)?),
        IpcResponse::Ok { .. } => Err(anyhow!("daemon returned empty payload")),
        IpcResponse::Error { message, .. } => bail!("{message}"),
    }
}

fn print_ok_msg(resp: IpcResponse) -> Result<()> {
    match resp {
        IpcResponse::Ok { message, .. } => {
            if let Some(m) = message {
                println!("{m}");
            }
            Ok(())
        }
        IpcResponse::Error { message, .. } => bail!("{message}"),
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
