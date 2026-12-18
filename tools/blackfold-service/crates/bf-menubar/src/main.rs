#[cfg(target_os = "macos")]
mod macos {
    use bf_common::config::Config;
    use bf_common::hardware::format_bytes;
    use bf_common::ipc::{send_ipc_request_timeout, IpcRequest, IpcResponse, ServiceStatus};
    use bf_common::store::ModelEntry;
    use std::ffi::{CStr, CString};
    use std::os::raw::c_char;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::{Arc, OnceLock};
    use std::time::Duration;
    use tokio::sync::{mpsc, Mutex, Notify};

    const POLL_ACTIVE_SECS: u64 = 3;
    const POLL_IDLE_SECS: u64 = 10;

    #[derive(Clone)]
    struct DetectedTool {
        id: &'static str,
        label: &'static str,
        bin_name: &'static str,
    }

    const CODING_TOOL_SPECS: &[(&str, &str, &str)] = &[
        ("claude", "Claude Code", "claude"),
        ("hermes", "Hermes Agent", "hermes"),
        ("grok", "Grok CLI", "grok"),
        ("pi", "Pi Coding Agent", "pi"),
        ("codex", "Codex CLI", "codex"),
        ("opencode", "OpenCode", "opencode"),
        ("aider", "Aider", "aider"),
    ];

    #[derive(Default)]
    struct TrayCache {
        models: Vec<ModelEntry>,
        models_loaded: bool,
        last_installed_count: Option<usize>,
        last_json: Option<String>,
        has_loaded_models: bool,
        tools: Vec<DetectedTool>,
        tools_scanned: bool,
        tokenmaxxing_bin: Option<PathBuf>,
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
        let bin = find_sibling_bin("blackfoldd");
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

    fn find_sibling_bin(name: &str) -> PathBuf {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let sibling = dir.join(name);
                if sibling.is_file() {
                    return sibling;
                }
            }
        }
        if let Some(home) = dirs::home_dir() {
            let p = home.join(".local/bin").join(name);
            if p.is_file() {
                return p;
            }
        }
        PathBuf::from(name)
    }

    fn is_executable_file(p: &Path) -> bool {
        let Ok(meta) = std::fs::metadata(p) else {
            return false;
        };
        meta.is_file() && (meta.permissions().mode() & 0o111) != 0
    }

    fn find_tool_binary(bin_name: &str) -> Option<PathBuf> {
        let mut dirs_to_check: Vec<PathBuf> = Vec::new();
        if let Some(home) = dirs::home_dir() {
            dirs_to_check.push(home.join(".local/bin"));
            dirs_to_check.push(home.join("bin"));
            dirs_to_check.push(home.join(".grok/bin"));
            dirs_to_check.push(home.join(".bun/bin"));
            dirs_to_check.push(home.join(".cargo/bin"));
        }
        dirs_to_check.push(PathBuf::from("/opt/homebrew/bin"));
        dirs_to_check.push(PathBuf::from("/usr/local/bin"));
        if let Ok(path_var) = std::env::var("PATH") {
            for part in path_var.split(':') {
                if !part.is_empty() {
                    dirs_to_check.push(PathBuf::from(part));
                }
            }
        }
        for dir in dirs_to_check {
            let candidate = dir.join(bin_name);
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
        None
    }

    fn detect_coding_tools() -> Vec<DetectedTool> {
        let mut out = Vec::new();
        for &(id, label, bin_name) in CODING_TOOL_SPECS {
            if find_tool_binary(bin_name).is_some() {
                out.push(DetectedTool {
                    id,
                    label,
                    bin_name,
                });
            }
        }
        out
    }

    fn find_tokenmaxxing_bin() -> Option<PathBuf> {
        if let Some(p) = find_tool_binary("tokenmaxxing") {
            return Some(p);
        }
        if let Some(home) = dirs::home_dir() {
            let p = home.join("dev/tokenmaxxing/target/release/tokenmaxxing");
            if is_executable_file(&p) {
                return Some(p);
            }
        }
        None
    }

    fn find_tokenmaxxing_config() -> Option<PathBuf> {
        let home = dirs::home_dir()?;
        for rel in [
            "dev/tokenmaxxing/fleet.toml",
            ".config/tokenmaxxing/fleet.toml",
        ] {
            let p = home.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
        None
    }

    fn shell_quote(s: &str) -> String {
        format!("'{}'", s.replace('\'', "'\\''"))
    }

    fn default_work_dir() -> PathBuf {
        if let Some(home) = dirs::home_dir() {
            let dev = home.join("dev");
            if dev.is_dir() {
                return dev;
            }
            return home;
        }
        PathBuf::from("/tmp")
    }

    fn http_base_url() -> String {
        let addr = Config::load()
            .ok()
            .map(|c| c.http_listen_addr)
            .filter(|a| !a.trim().is_empty())
            .unwrap_or_else(|| "127.0.0.1:11434".to_string());
        if addr.starts_with("http://") || addr.starts_with("https://") {
            addr
        } else {
            format!("http://{addr}")
        }
    }

    /// Writes a launcher script under `~/.blackfold/run/` and opens it in a single Ghostty/iTerm/Terminal window.
    fn launch_in_terminal(tag: &str, title: &str, command_lines: &str, work_dir: &Path) {
        let run_dir = Config::log_dir()
            .parent()
            .map(|p| p.join("run"))
            .unwrap_or_else(|| PathBuf::from("/tmp/blackfold-run"));
        if std::fs::create_dir_all(&run_dir).is_err() {
            return;
        }
        let safe_tag: String = tag
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        // Use `.sh` for Ghostty so macOS LaunchServices never double-opens it as a `.command` doc.
        let base_url = http_base_url();

        let script = format!(
            "#!/bin/zsh -l\n\
             export PATH=\"$HOME/.local/bin:$HOME/bin:$HOME/.grok/bin:$HOME/.bun/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH\"\n\
             export OLLAMA_HOST={base}\n\
             export BLACKFOLD_HTTP_URL={base}\n\
             cd {wd} 2>/dev/null || cd \"$HOME\"\n\
             {body}\n",
            base = shell_quote(&base_url),
            wd = shell_quote(&work_dir.to_string_lossy()),
            body = command_lines,
        );

        let preferred = std::env::var("BLACKFOLD_TERMINAL").ok();
        let ghostty = Path::new("/Applications/Ghostty.app");
        let iterm = Path::new("/Applications/iTerm.app");

        let use_ghostty = match preferred.as_deref().map(|s| s.to_ascii_lowercase()) {
            Some(ref t) if t == "ghostty" => ghostty.is_dir(),
            Some(_) => false,
            None => ghostty.is_dir(),
        };
        let use_iterm = match preferred.as_deref().map(|s| s.to_ascii_lowercase()) {
            Some(ref t) if t == "iterm" || t == "iterm2" => iterm.is_dir(),
            Some(_) => false,
            None => !use_ghostty && iterm.is_dir(),
        };

        let ext = if use_ghostty { "sh" } else { "command" };
        let script_path = run_dir.join(format!("{safe_tag}.{ext}"));
        if std::fs::write(&script_path, script).is_err() {
            return;
        }
        let _ = std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755));

        if use_ghostty {
            // `--window-save-state=never` prevents Ghostty from restoring a previous tab alongside this one,
            // and `--command=<script>` replaces the initial shell so exactly ONE window/tab opens.
            let _ = Command::new("open")
                .args([
                    "-na",
                    "Ghostty.app",
                    "--args",
                    "--window-save-state=never",
                    "--quit-after-last-window-closed=true",
                    &format!("--title={title}"),
                    &format!("--command={}", script_path.to_string_lossy()),
                ])
                .spawn();
        } else if use_iterm {
            let _ = Command::new("open")
                .args(["-a", "iTerm", &script_path.to_string_lossy()])
                .spawn();
        } else {
            let _ = Command::new("open")
                .args(["-a", "Terminal", &script_path.to_string_lossy()])
                .spawn();
        }
    }

    /// Upsert ONLY `[model.blackfold-local]` in `~/.grok/config.toml` pointing at local `blackfoldd`.
    fn upsert_grok_local_model(base_url: &str, model: &str) {
        let Some(home) = dirs::home_dir() else {
            return;
        };
        let cfg_dir = home.join(".grok");
        let _ = std::fs::create_dir_all(&cfg_dir);
        let cfg_path = cfg_dir.join("config.toml");
        let existing = std::fs::read_to_string(&cfg_path).unwrap_or_default();

        // Remove any prior `[model.blackfold-local]` section cleanly while preserving everything else.
        let mut kept = Vec::new();
        let mut skipping = false;
        for line in existing.lines() {
            let trimmed = line.trim();
            if trimmed == "[model.blackfold-local]" {
                skipping = true;
                continue;
            }
            if skipping && trimmed.starts_with('[') && trimmed.ends_with(']') {
                skipping = false;
            }
            if !skipping {
                kept.push(line);
            }
        }
        let mut out = kept.join("\n");
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        let esc_model = model.replace('\\', "\\\\").replace('"', "\\\"");
        let esc_url = format!("{base_url}/v1").replace('\\', "\\\\").replace('"', "\\\"");
        out.push_str(&format!(
            "\n[model.blackfold-local]\n\
             model = \"{esc_model}\"\n\
             base_url = \"{esc_url}\"\n\
             name = \"Blackfold Local ({esc_model})\"\n\
             api_key = \"blackfold\"\n\
             context_window = 131072\n"
        ));
        let _ = std::fs::write(&cfg_path, out);
    }

    /// Upsert ONLY the `"blackfold"` provider in `~/.pi/agent/models.json` pointing at local `blackfoldd`.
    fn upsert_pi_local_model(base_url: &str, model: &str) {
        let Some(home) = dirs::home_dir() else {
            return;
        };
        let agent_dir = home.join(".pi/agent");
        let _ = std::fs::create_dir_all(&agent_dir);
        let models_path = agent_dir.join("models.json");
        let mut root: serde_json::Value = std::fs::read_to_string(&models_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .filter(|v: &serde_json::Value| v.is_object())
            .unwrap_or_else(|| serde_json::json!({}));

        let providers = root
            .as_object_mut()
            .unwrap()
            .entry("providers")
            .or_insert_with(|| serde_json::json!({}));
        if let Some(pmap) = providers.as_object_mut() {
            pmap.insert(
                "blackfold".to_string(),
                serde_json::json!({
                    "api": "openai-completions",
                    "apiKey": "blackfold",
                    "baseUrl": format!("{base_url}/v1"),
                    "models": [
                        {
                            "_launch": true,
                            "contextWindow": 131072,
                            "id": model,
                            "input": ["text"]
                        }
                    ]
                }),
            );
        }
        if let Ok(pretty) = serde_json::to_string_pretty(&root) {
            let _ = std::fs::write(&models_path, pretty);
        }
    }

    fn build_coding_tool_launch(
        tool_id: &str,
        bin_path: &Path,
        model: &str,
        base_url: &str,
        cli_path: &Path,
    ) -> String {
        let bin = shell_quote(&bin_path.to_string_lossy());
        let cli = shell_quote(&cli_path.to_string_lossy());
        let oai_url = format!("{base_url}/v1");
        let oai_q = shell_quote(&oai_url);
        let base_q = shell_quote(base_url);

        let mut lines = Vec::new();
        lines.push(format!("export OPENAI_BASE_URL={oai_q}"));
        lines.push(format!("export OPENAI_API_BASE={oai_q}"));
        lines.push("export OPENAI_API_KEY='blackfold'".to_string());

        if !model.is_empty() {
            let mq = shell_quote(model);
            lines.push(format!(
                "echo 'Blackfold Local Session -> model: {m} ({base_url})'",
                m = model.replace('\'', "")
            ));
            lines.push(format!("echo 'Ensuring model is loaded in blackfoldd...'"));
            lines.push(format!("{cli} load {mq} || true"));
            lines.push("echo ''".to_string());

            match tool_id {
                "claude" => {
                    lines.push(format!("export ANTHROPIC_BASE_URL={base_q}"));
                    lines.push("export ANTHROPIC_AUTH_TOKEN='blackfold'".to_string());
                    lines.push("export ANTHROPIC_API_KEY=''".to_string());
                    lines.push("export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1".to_string());
                    lines.push(format!("{bin} --model {mq}"));
                }
                "hermes" => {
                    lines.push(format!(
                        "{bin} chat --provider custom --base-url {oai_q} --api-key 'blackfold' -m {mq}"
                    ));
                }
                "grok" => {
                    upsert_grok_local_model(base_url, model);
                    lines.push(format!("{bin} --model blackfold-local"));
                }
                "pi" => {
                    upsert_pi_local_model(base_url, model);
                    lines.push(format!("{bin} --provider blackfold --model {mq}"));
                }
                "codex" => {
                    let prov_url = format!("model_providers.blackfold.base_url={oai_url}");
                    lines.push(format!(
                        "{bin} -c 'model_providers.blackfold.name=blackfold' -c {} -c 'model_provider=blackfold' -m {mq}",
                        shell_quote(&prov_url)
                    ));
                }
                "aider" => {
                    let oai_model = format!("openai/{model}");
                    lines.push(format!("{bin} --model {}", shell_quote(&oai_model)));
                }
                "opencode" => {
                    lines.push(format!("{bin} -m {mq}"));
                }
                _ => {
                    lines.push(bin);
                }
            }
        } else {
            lines.push("echo 'No local chat model found in blackfoldd yet — run `blackfold pull <org/repo>` first.'".to_string());
            lines.push(bin);
        }

        lines.push("exec /bin/zsh -il".to_string());
        lines.join("\n")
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
            "chat" => {
                let cli = find_sibling_bin("blackfold");
                let wd = default_work_dir();
                if arg.trim().is_empty() {
                    let body = format!(
                        "{cli} status\necho ''\necho 'Tip: run `blackfold run <model>` or `blackfold monitor`'\nexec /bin/zsh -il",
                        cli = shell_quote(&cli.to_string_lossy()),
                    );
                    launch_in_terminal("blackfold-chat", "Blackfold Chat", &body, &wd);
                } else {
                    let body = format!(
                        "echo 'Starting Blackfold chat: {m}'\n{cli} run {mq}\necho ''\nexec /bin/zsh -il",
                        m = arg.replace('\'', ""),
                        cli = shell_quote(&cli.to_string_lossy()),
                        mq = shell_quote(arg),
                    );
                    launch_in_terminal(
                        &format!("chat-{arg}"),
                        &format!("Blackfold Chat — {arg}"),
                        &body,
                        &wd,
                    );
                }
            }
            "tool" => {
                // Arg format: "<tool_id>" or "<tool_id>|<model_name>"
                let (tool_id, explicit_model) = match arg.split_once('|') {
                    Some((id, m)) => (id, m.trim().to_string()),
                    None => (arg, String::new()),
                };
                let model = if !explicit_model.is_empty() {
                    explicit_model
                } else {
                    resolve_default_chat_model(&sock).await
                };
                let wd = default_work_dir();
                let cli = find_sibling_bin("blackfold");
                let base_url = http_base_url();
                if let Some((id, label, bin_name)) =
                    CODING_TOOL_SPECS.iter().copied().find(|(id, _, _)| *id == tool_id)
                {
                    if let Some(bin_path) = find_tool_binary(bin_name) {
                        let body = build_coding_tool_launch(id, &bin_path, &model, &base_url, &cli);
                        let title = if model.is_empty() {
                            format!("{label} - Blackfold")
                        } else {
                            format!("{label} ({model})")
                        };
                        launch_in_terminal(&format!("tool-{id}"), &title, &body, &wd);
                    }
                }
            }
            "open_terminal" => {
                let cli = find_sibling_bin("blackfold");
                let wd = default_work_dir();
                let base_url = http_base_url();
                let body = format!(
                    "export OPENAI_BASE_URL={oai}\n\
                     export OPENAI_API_KEY='blackfold'\n\
                     export ANTHROPIC_BASE_URL={base}\n\
                     export ANTHROPIC_AUTH_TOKEN='blackfold'\n\
                     {cli} status\n\
                     echo \"OpenAI / Anthropic / Ollama API: {base_url}\"\n\
                     echo ''\n\
                     exec /bin/zsh -il",
                    oai = shell_quote(&format!("{base_url}/v1")),
                    base = shell_quote(&base_url),
                    cli = shell_quote(&cli.to_string_lossy()),
                );
                launch_in_terminal("blackfold-terminal", "Blackfold Terminal", &body, &wd);
            }
            "open_monitor" => {
                let cli = find_sibling_bin("blackfold");
                let wd = default_work_dir();
                let target_model = arg.trim();
                let (tag, title, body) = if target_model.is_empty() {
                    (
                        "blackfold-monitor".to_string(),
                        "Blackfold Local Monitor".to_string(),
                        format!("exec {} monitor", shell_quote(&cli.to_string_lossy())),
                    )
                } else {
                    (
                        format!("monitor-{target_model}"),
                        format!("Blackfold Monitor - {target_model}"),
                        format!(
                            "exec {} monitor --model {}",
                            shell_quote(&cli.to_string_lossy()),
                            shell_quote(target_model)
                        ),
                    )
                };
                launch_in_terminal(&tag, &title, &body, &wd);
            }
            "open_tokenmaxxing" => {
                if let Some(tm_bin) = find_tokenmaxxing_bin() {
                    let wd = dirs::home_dir()
                        .map(|h| h.join("dev/tokenmaxxing"))
                        .filter(|p| p.is_dir())
                        .unwrap_or_else(default_work_dir);
                    let body = if let Some(cfg) = find_tokenmaxxing_config() {
                        format!(
                            "exec {bin} --config {cfg}",
                            bin = shell_quote(&tm_bin.to_string_lossy()),
                            cfg = shell_quote(&cfg.to_string_lossy()),
                        )
                    } else {
                        format!("exec {}", shell_quote(&tm_bin.to_string_lossy()))
                    };
                    launch_in_terminal("tokenmaxxing", "Tokenmaxxing Remote Fleet", &body, &wd);
                }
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

    async fn resolve_default_chat_model(sock: &PathBuf) -> String {
        if let Some(st) = fetch_status(sock).await {
            if let Some(m) = st.loaded_models.iter().find(|m| !m.is_embedding) {
                return m.name.clone();
            }
        }
        if let Ok(IpcResponse::Ok { data: Some(v), .. }) =
            send_ipc_request_timeout(sock, &IpcRequest::ListModels, Duration::from_secs(3)).await
        {
            if let Ok(models) = serde_json::from_value::<Vec<ModelEntry>>(v) {
                if let Some(m) = models
                    .iter()
                    .find(|m| !m.is_embedding && m.backend.to_string() != "unsupported")
                {
                    return m.name.clone();
                }
                if let Some(m) = models.first() {
                    return m.name.clone();
                }
            }
        }
        String::new()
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

        // Refresh detected coding tools + tokenmaxxing on startup or explicit menu refresh
        let (tools, has_tokenmaxxing) = {
            let need_scan = {
                let c = cache.lock().await;
                force_models || !c.tools_scanned
            };
            if need_scan {
                let found_tools = detect_coding_tools();
                let found_tm = find_tokenmaxxing_bin();
                let has_tm = found_tm.is_some();
                let mut c = cache.lock().await;
                c.tools = found_tools.clone();
                c.tokenmaxxing_bin = found_tm;
                c.tools_scanned = true;
                (found_tools, has_tm)
            } else {
                let c = cache.lock().await;
                (c.tools.clone(), c.tokenmaxxing_bin.is_some())
            }
        };

        let tools_json: Vec<serde_json::Value> = tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "id": t.id,
                    "label": format!("{} ({})", t.label, t.bin_name),
                })
            })
            .collect();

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

            let default_chat_model = st
                .loaded_models
                .iter()
                .find(|m| !m.is_embedding)
                .map(|m| m.name.clone())
                .or_else(|| {
                    models
                        .iter()
                        .find(|m| !m.is_embedding && m.backend.to_string() != "unsupported")
                        .map(|m| m.name.clone())
                })
                .or_else(|| models.first().map(|m| m.name.clone()))
                .unwrap_or_default();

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
                "tools": tools_json,
                "has_tokenmaxxing": has_tokenmaxxing,
                "default_chat_model": default_chat_model,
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
                "tools": tools_json,
                "has_tokenmaxxing": has_tokenmaxxing,
                "default_chat_model": "",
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
             On Linux/Windows, run `blackfoldd` + `blackfold monitor` directly; tray porters can add \
             StatusNotifierItem/AppIndicator or Shell_NotifyIcon here."
        );
    }
}
