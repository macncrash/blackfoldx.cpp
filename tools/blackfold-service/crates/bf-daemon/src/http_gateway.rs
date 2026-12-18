use crate::server::{cached_model_list, ensure_model_loaded, touch_model, DaemonState};
use crate::supervisor::enrich_ps_rss;
use anyhow::{anyhow, bail, Result};
use bf_common::store::ModelEntry;
use chrono::{Duration as ChronoDuration, SecondsFormat, Utc};
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const READ_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const OLLAMA_COMPAT_VERSION: &str = "0.6.0-blackfold";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeepAlivePolicy {
    Default,
    UnloadNow,
    Forever,
    Seconds(u64),
}

impl KeepAlivePolicy {
    pub fn as_supervisor_override(self) -> Option<u64> {
        match self {
            KeepAlivePolicy::Default | KeepAlivePolicy::UnloadNow => None,
            // In Supervisor, keep_alive_secs == 0 means never auto-unload.
            KeepAlivePolicy::Forever => Some(0),
            KeepAlivePolicy::Seconds(s) => Some(s.max(1)),
        }
    }
}

/// Parse Ollama's `keep_alive` field (number of seconds or Go duration string like "5m", "1h30m", "-1", "0").
pub fn parse_keep_alive(val: Option<&Value>) -> KeepAlivePolicy {
    let Some(v) = val else {
        return KeepAlivePolicy::Default;
    };
    match v {
        Value::Null => KeepAlivePolicy::Default,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if i < 0 {
                    KeepAlivePolicy::Forever
                } else if i == 0 {
                    KeepAlivePolicy::UnloadNow
                } else {
                    KeepAlivePolicy::Seconds(i as u64)
                }
            } else if let Some(f) = n.as_f64() {
                if f < 0.0 {
                    KeepAlivePolicy::Forever
                } else if f == 0.0 {
                    KeepAlivePolicy::UnloadNow
                } else {
                    KeepAlivePolicy::Seconds(f.ceil().max(1.0) as u64)
                }
            } else {
                KeepAlivePolicy::Default
            }
        }
        Value::String(s) => parse_keep_alive_str(s),
        _ => KeepAlivePolicy::Default,
    }
}

fn parse_keep_alive_str(raw: &str) -> KeepAlivePolicy {
    let s = raw.trim();
    if s.is_empty() {
        return KeepAlivePolicy::Default;
    }
    if s.starts_with('-') {
        return KeepAlivePolicy::Forever;
    }
    if let Ok(n) = s.parse::<f64>() {
        return if n < 0.0 {
            KeepAlivePolicy::Forever
        } else if n == 0.0 {
            KeepAlivePolicy::UnloadNow
        } else {
            KeepAlivePolicy::Seconds(n.ceil().max(1.0) as u64)
        };
    }

    // Parse compound Go-style duration (e.g. "5m", "1h30m", "45s", "500ms")
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut total_secs = 0.0f64;
    let mut matched_any = false;
    while i < bytes.len() {
        let num_start = i;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
            i += 1;
        }
        if i == num_start {
            return KeepAlivePolicy::Default;
        }
        let Ok(num) = s[num_start..i].parse::<f64>() else {
            return KeepAlivePolicy::Default;
        };
        let unit_start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let unit = &s[unit_start..i];
        let mult = match unit {
            "ns" => 1e-9,
            "us" => 1e-6,
            "ms" => 1e-3,
            "s" | "" => 1.0,
            "m" => 60.0,
            "h" => 3600.0,
            "d" => 86400.0,
            _ => return KeepAlivePolicy::Default,
        };
        total_secs += num * mult;
        matched_any = true;
    }
    if !matched_any {
        KeepAlivePolicy::Default
    } else if total_secs <= 0.0 {
        KeepAlivePolicy::UnloadNow
    } else {
        KeepAlivePolicy::Seconds(total_secs.ceil().max(1.0) as u64)
    }
}

struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
    keep_alive: bool,
}

/// Bind `addr` (plus best-effort `[::1]:<port>` on dual-stack loopback) and serve OpenAI + Ollama HTTP.
pub async fn spawn_http_gateways(
    listen_addr: &str,
    state: Arc<DaemonState>,
    shutdown_rx: watch::Receiver<bool>,
) {
    let trimmed = listen_addr.trim();
    if trimmed.is_empty() {
        tracing::info!("HTTP gateway disabled (http_listen_addr is empty)");
        return;
    }

    match TcpListener::bind(trimmed).await {
        Ok(listener) => {
            let local_addr = listener
                .local_addr()
                .map(|a| a.to_string())
                .unwrap_or_else(|_| trimmed.to_string());
            tracing::info!("HTTP gateway (OpenAI + Ollama drop-in) listening on http://{local_addr}");
            let st = state.clone();
            let rx = shutdown_rx.clone();
            tokio::spawn(async move {
                accept_loop(listener, st, rx).await;
            });

            // On macOS, `localhost` resolves to both `::1` and `127.0.0.1`. Bind `[::1]:<port>`
            // best-effort when configured for IPv4 loopback so clients hitting `localhost` never stall.
            if let Ok(sock_addr) = local_addr.parse::<std::net::SocketAddr>() {
                if sock_addr.ip() == std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST) {
                    let v6_addr = format!("[::1]:{}", sock_addr.port());
                    if let Ok(v6_listener) = TcpListener::bind(&v6_addr).await {
                        tracing::info!(
                            "HTTP gateway (IPv6 loopback) listening on http://{v6_addr}"
                        );
                        tokio::spawn(async move {
                            accept_loop(v6_listener, state, shutdown_rx).await;
                        });
                    }
                }
            }
        }
        Err(e) => {
            tracing::warn!(
                "HTTP gateway could not bind {trimmed} ({e}); continuing with Unix IPC only. \
                 Stop any conflicting service on that port or set http_listen_addr in ~/.blackfold/config.toml."
            );
        }
    }
}

async fn accept_loop(
    listener: TcpListener,
    state: Arc<DaemonState>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _peer)) => {
                        let _ = stream.set_nodelay(true);
                        let st = state.clone();
                        tokio::spawn(async move {
                            if let Err(e) = handle_connection(stream, st).await {
                                tracing::debug!("HTTP connection ended: {e}");
                            }
                        });
                    }
                    Err(e) => {
                        tracing::warn!("HTTP accept error (backing off): {e}");
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                }
            }
        }
    }
}

async fn handle_connection(stream: TcpStream, state: Arc<DaemonState>) -> Result<()> {
    let (read_half, mut writer) = stream.into_split();
    let mut reader = BufReader::new(read_half);

    loop {
        let req = match read_http_request(&mut reader, &mut writer).await {
            Ok(Some(r)) => r,
            Ok(None) => return Ok(()),
            Err(e) => {
                let status = if e.to_string().contains("too large") {
                    (413, "Payload Too Large")
                } else {
                    (400, "Bad Request")
                };
                let _ = write_json_response(
                    &mut writer,
                    status.0,
                    status.1,
                    &json!({ "error": { "message": e.to_string(), "type": "invalid_request_error" } }),
                    false,
                )
                .await;
                return Ok(());
            }
        };

        let keep_alive = dispatch_http(req, &state, &mut writer).await?;
        if !keep_alive {
            return Ok(());
        }
    }
}

async fn read_http_request<R, W>(
    reader: &mut BufReader<R>,
    writer: &mut W,
) -> Result<Option<HttpRequest>>
where
    R: tokio::io::AsyncRead + Unpin,
    W: tokio::io::AsyncWrite + Unpin,
{
    let mut request_line = String::new();
    let n = match tokio::time::timeout(READ_IDLE_TIMEOUT, reader.read_line(&mut request_line)).await
    {
        Ok(res) => res?,
        Err(_) => return Ok(None),
    };
    if n == 0 {
        return Ok(None);
    }

    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| anyhow!("missing HTTP method"))?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .ok_or_else(|| anyhow!("missing HTTP request target"))?;
    let version = parts.next().unwrap_or("HTTP/1.1");

    // Strip query string and normalize trailing slash (keeping root "/")
    let path_only = raw_target.split('?').next().unwrap_or(raw_target);
    let path = if path_only.len() > 1 {
        path_only.trim_end_matches('/').to_string()
    } else {
        path_only.to_string()
    };

    let mut headers = HashMap::new();
    let mut header_bytes = request_line.len();
    loop {
        let mut line = String::new();
        let read = tokio::time::timeout(READ_IDLE_TIMEOUT, reader.read_line(&mut line))
            .await
            .map_err(|_| anyhow!("timeout reading HTTP headers"))??;
        if read == 0 {
            bail!("unexpected EOF in HTTP headers");
        }
        header_bytes += read;
        if header_bytes > MAX_HEADER_BYTES {
            bail!("HTTP headers too large");
        }
        let stripped = line.trim_end_matches(['\r', '\n']);
        if stripped.is_empty() {
            break;
        }
        if let Some((k, v)) = stripped.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    // Honor `Expect: 100-continue` (sent by curl for larger JSON payloads)
    if headers
        .get("expect")
        .map(|v| v.eq_ignore_ascii_case("100-continue"))
        .unwrap_or(false)
    {
        writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await?;
        writer.flush().await?;
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let body = if is_chunked {
        read_chunked_body(reader, MAX_BODY_BYTES).await?
    } else if let Some(cl_str) = headers.get("content-length") {
        let cl: usize = cl_str
            .parse()
            .map_err(|_| anyhow!("invalid Content-Length header"))?;
        if cl > MAX_BODY_BYTES {
            bail!("request body too large ({cl} bytes > {MAX_BODY_BYTES})");
        }
        let mut buf = vec![0u8; cl];
        if cl > 0 {
            tokio::time::timeout(Duration::from_secs(60), reader.read_exact(&mut buf))
                .await
                .map_err(|_| anyhow!("timeout reading HTTP request body"))??;
        }
        buf
    } else {
        Vec::new()
    };

    let conn_hdr = headers
        .get("connection")
        .map(|v| v.to_ascii_lowercase())
        .unwrap_or_default();
    let keep_alive = if version.eq_ignore_ascii_case("HTTP/1.0") {
        conn_hdr.contains("keep-alive")
    } else {
        !conn_hdr.contains("close")
    };

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
        keep_alive,
    }))
}

async fn read_chunked_body<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut BufReader<R>,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(60), reader.read_line(&mut size_line))
            .await
            .map_err(|_| anyhow!("timeout reading chunk size"))??;
        if n == 0 {
            bail!("unexpected EOF reading chunked body");
        }
        let hex_part = size_line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| anyhow!("invalid chunk size '{hex_part}'"))?;
        if chunk_size == 0 {
            // Drain optional trailing headers until blank line
            loop {
                let mut trailer = String::new();
                let tn = reader.read_line(&mut trailer).await?;
                if tn == 0 || trailer.trim_end_matches(['\r', '\n']).is_empty() {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_size) > max_bytes {
            bail!("chunked request body too large");
        }
        let start = out.len();
        out.resize(start + chunk_size, 0);
        reader.read_exact(&mut out[start..]).await?;
        // Consume CRLF after chunk payload
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).await?;
    }
    Ok(out)
}

async fn dispatch_http<W: tokio::io::AsyncWrite + Unpin>(
    req: HttpRequest,
    state: &Arc<DaemonState>,
    writer: &mut W,
) -> Result<bool> {
    let keep_alive = req.keep_alive;
    let _ = &req.headers;

    if req.method == "OPTIONS" {
        write_empty_cors_ok(writer, keep_alive).await?;
        return Ok(keep_alive);
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => {
            write_raw_response(
                writer,
                200,
                "OK",
                "text/plain; charset=utf-8",
                b"Ollama is running",
                keep_alive,
            )
            .await?;
            Ok(keep_alive)
        }
        ("HEAD", "/") => {
            write_head_response(
                writer,
                200,
                "OK",
                "text/plain; charset=utf-8",
                b"Ollama is running".len(),
                keep_alive,
            )
            .await?;
            Ok(keep_alive)
        }
        ("GET", "/health") | ("GET", "/v1/health") => {
            write_json_response(
                writer,
                200,
                "OK",
                &json!({
                    "status": "ok",
                    "service": "blackfoldd",
                    "version": env!("CARGO_PKG_VERSION"),
                }),
                keep_alive,
            )
            .await?;
            Ok(keep_alive)
        }
        ("GET", "/v1/stats") | ("GET", "/api/stats") => {
            let usage = state.usage_snapshot();
            let loaded = {
                let mut sup = state.supervisor.lock().await;
                sup.ps_snapshot()
            };
            let loaded = enrich_ps_rss(loaded).await;
            write_json_response(
                writer,
                200,
                "OK",
                &json!({
                    "status": "ok",
                    "version": env!("CARGO_PKG_VERSION"),
                    "uptime_secs": state.started_at.elapsed().as_secs(),
                    "loaded_models": loaded,
                    "usage": usage,
                }),
                keep_alive,
            )
            .await?;
            Ok(keep_alive)
        }
        ("GET", "/api/version") => {
            write_json_response(
                writer,
                200,
                "OK",
                &json!({ "version": OLLAMA_COMPAT_VERSION }),
                keep_alive,
            )
            .await?;
            Ok(keep_alive)
        }
        ("GET", "/v1/models") => {
            handle_openai_models(state, writer, keep_alive).await?;
            Ok(keep_alive)
        }
        ("GET", path) if path.starts_with("/v1/models/") => {
            let model_id = &path["/v1/models/".len()..];
            handle_openai_model_by_id(state, model_id, writer, keep_alive).await?;
            Ok(keep_alive)
        }
        ("GET", "/api/tags") => {
            handle_ollama_tags(state, writer, keep_alive).await?;
            Ok(keep_alive)
        }
        ("GET", "/api/ps") => {
            handle_ollama_ps(state, writer, keep_alive).await?;
            Ok(keep_alive)
        }
        ("POST", "/api/show") => {
            handle_ollama_show(state, &req.body, writer, keep_alive).await?;
            Ok(keep_alive)
        }
        ("POST", "/v1/embeddings") => {
            handle_openai_embeddings(state, &req.body, writer, keep_alive).await?;
            Ok(keep_alive)
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            handle_openai_proxy(state, &req.path, &req.body, writer, keep_alive).await
        }
        ("POST", "/v1/messages") => {
            handle_anthropic_messages(state, &req.body, writer, keep_alive).await
        }
        ("POST", "/api/embed") => {
            handle_ollama_embed(state, &req.body, writer, keep_alive).await?;
            Ok(keep_alive)
        }
        ("POST", "/api/embeddings") => {
            handle_ollama_legacy_embeddings(state, &req.body, writer, keep_alive).await?;
            Ok(keep_alive)
        }
        ("POST", "/api/chat") => {
            handle_ollama_chat(state, &req.body, writer, keep_alive).await
        }
        ("POST", "/api/generate") => {
            handle_ollama_generate(state, &req.body, writer, keep_alive).await
        }
        _ => {
            write_json_response(
                writer,
                404,
                "Not Found",
                &json!({
                    "error": {
                        "message": format!("unsupported endpoint {} {}", req.method, req.path),
                        "type": "invalid_request_error",
                        "code": "not_found"
                    }
                }),
                keep_alive,
            )
            .await?;
            Ok(keep_alive)
        }
    }
}

async fn load_model_entries(state: &Arc<DaemonState>) -> Result<Vec<ModelEntry>> {
    let (cfg, store) = {
        let mut sup = state.supervisor.lock().await;
        sup.reload_config();
        (sup.config.clone(), sup.store())
    };
    cached_model_list(&state.model_cache, cfg, store).await
}

fn entry_to_openai_model(entry: &ModelEntry) -> Value {
    let created = entry
        .modified_at
        .map(|dt| dt.timestamp())
        .unwrap_or_else(|| Utc::now().timestamp());
    json!({
        "id": entry.name,
        "object": "model",
        "created": created,
        "owned_by": "blackfold",
    })
}

fn entry_to_ollama_tag(entry: &ModelEntry) -> Value {
    let modified = entry
        .modified_at
        .unwrap_or_else(Utc::now)
        .to_rfc3339_opts(SecondsFormat::Nanos, true);
    let digest = entry
        .profile
        .as_ref()
        .and_then(|p| p.sha256.clone())
        .unwrap_or_default();
    let family = entry.architecture.clone().unwrap_or_default();
    let families = if family.is_empty() {
        Vec::new()
    } else {
        vec![family.clone()]
    };
    json!({
        "name": entry.name,
        "model": entry.name,
        "modified_at": modified,
        "size": entry.size_bytes,
        "digest": digest,
        "details": {
            "parent_model": "",
            "format": entry.format.to_string(),
            "family": family,
            "families": families,
            "parameter_size": "",
            "quantization_level": entry.quantization.clone().unwrap_or_default(),
        }
    })
}

async fn handle_openai_models<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    writer: &mut W,
    keep_alive: bool,
) -> Result<()> {
    match load_model_entries(state).await {
        Ok(entries) => {
            let data: Vec<Value> = entries.iter().map(entry_to_openai_model).collect();
            write_json_response(
                writer,
                200,
                "OK",
                &json!({ "object": "list", "data": data }),
                keep_alive,
            )
            .await
        }
        Err(e) => write_openai_error(writer, 500, "server_error", &e.to_string(), keep_alive).await,
    }
}

async fn handle_openai_model_by_id<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    model_id: &str,
    writer: &mut W,
    keep_alive: bool,
) -> Result<()> {
    let store = {
        let mut sup = state.supervisor.lock().await;
        sup.reload_config();
        sup.store()
    };
    let q = model_id.to_string();
    match tokio::task::spawn_blocking(move || store.resolve(&q)).await {
        Ok(Ok(entry)) => {
            write_json_response(writer, 200, "OK", &entry_to_openai_model(&entry), keep_alive).await
        }
        _ => {
            write_openai_error(
                writer,
                404,
                "invalid_request_error",
                &format!("model '{model_id}' not found"),
                keep_alive,
            )
            .await
        }
    }
}

async fn handle_ollama_tags<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    writer: &mut W,
    keep_alive: bool,
) -> Result<()> {
    match load_model_entries(state).await {
        Ok(entries) => {
            let models: Vec<Value> = entries.iter().map(entry_to_ollama_tag).collect();
            write_json_response(writer, 200, "OK", &json!({ "models": models }), keep_alive).await
        }
        Err(e) => {
            write_ollama_error(writer, 500, &e.to_string(), keep_alive).await
        }
    }
}

async fn handle_ollama_ps<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    writer: &mut W,
    keep_alive: bool,
) -> Result<()> {
    let loaded_raw = {
        let mut sup = state.supervisor.lock().await;
        sup.reap_and_evict_idle().await;
        sup.ps_snapshot()
    };
    let loaded = enrich_ps_rss(loaded_raw).await;
    let now = Utc::now();
    let models: Vec<Value> = loaded
        .into_iter()
        .map(|m| {
            let expires_at = match m.idle_remaining_secs {
                Some(rem) => (now + ChronoDuration::seconds(rem as i64))
                    .to_rfc3339_opts(SecondsFormat::Nanos, true),
                None => (now + ChronoDuration::days(3650))
                    .to_rfc3339_opts(SecondsFormat::Nanos, true),
            };
            json!({
                "name": m.name,
                "model": m.name,
                "size": m.rss_bytes,
                "digest": "",
                "details": {
                    "parent_model": "",
                    "format": m.format.to_string(),
                    "family": "",
                    "families": [],
                    "parameter_size": "",
                    "quantization_level": "",
                },
                "expires_at": expires_at,
                "size_vram": m.rss_bytes,
            })
        })
        .collect();
    write_json_response(writer, 200, "OK", &json!({ "models": models }), keep_alive).await
}

async fn handle_ollama_show<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    body: &[u8],
    writer: &mut W,
    keep_alive: bool,
) -> Result<()> {
    let payload: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return write_ollama_error(writer, 400, &format!("invalid JSON: {e}"), keep_alive)
                .await;
        }
    };
    let Some(name) = payload
        .get("model")
        .or_else(|| payload.get("name"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    else {
        return write_ollama_error(writer, 400, "model name is required", keep_alive).await;
    };

    let store = {
        let mut sup = state.supervisor.lock().await;
        sup.reload_config();
        sup.store()
    };
    let q = name.to_string();
    let entry = match tokio::task::spawn_blocking(move || store.resolve(&q)).await {
        Ok(Ok(e)) => e,
        Ok(Err(e)) => return write_ollama_error(writer, 404, &e.to_string(), keep_alive).await,
        Err(e) => return write_ollama_error(writer, 500, &e.to_string(), keep_alive).await,
    };

    let modified = entry
        .modified_at
        .unwrap_or_else(Utc::now)
        .to_rfc3339_opts(SecondsFormat::Nanos, true);
    let family = entry.architecture.clone().unwrap_or_default();
    let mut model_info = Map::new();
    if let Some(ctx) = entry.context_length {
        model_info.insert(
            format!(
                "{}.context_length",
                if family.is_empty() { "general" } else { &family }
            ),
            json!(ctx),
        );
    }
    if !family.is_empty() {
        model_info.insert("general.architecture".into(), json!(family));
    }

    let resp = json!({
        "modelfile": format!("FROM {}", entry.entrypoint.display()),
        "parameters": "",
        "template": entry.profile.as_ref().and_then(|p| p.chat_template.clone()).unwrap_or_default(),
        "details": {
            "parent_model": "",
            "format": entry.format.to_string(),
            "family": family,
            "families": if family.is_empty() { json!([]) } else { json!([family]) },
            "parameter_size": "",
            "quantization_level": entry.quantization.clone().unwrap_or_default(),
        },
        "model_info": model_info,
        "modified_at": modified,
    });
    write_json_response(writer, 200, "OK", &resp, keep_alive).await
}

async fn handle_openai_embeddings<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    body: &[u8],
    writer: &mut W,
    keep_alive: bool,
) -> Result<()> {
    let mut payload: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return write_openai_error(
                writer,
                400,
                "invalid_request_error",
                &format!("invalid JSON body: {e}"),
                keep_alive,
            )
            .await;
        }
    };
    let Some(req_model) = payload
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty())
    else {
        return write_openai_error(
            writer,
            400,
            "invalid_request_error",
            "missing required field 'model'",
            keep_alive,
        )
        .await;
    };

    let ka_policy = parse_keep_alive(payload.get("keep_alive"));
    let loaded = match ensure_model_loaded(
        state,
        &req_model,
        ka_policy.as_supervisor_override(),
        None,
    )
    .await
    {
        Ok(info) => info,
        Err((code, msg)) => {
            let status = if code == "not_found" { 404 } else { 500 };
            let err_type = if status == 404 {
                "invalid_request_error"
            } else {
                "server_error"
            };
            return write_openai_error(writer, status, err_type, &msg, keep_alive).await;
        }
    };

    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".into(), json!(loaded.name));
        obj.remove("keep_alive");
    }

    let url = format!("{}/v1/embeddings", loaded.endpoint);
    let resp = match state.proxy_http.post(&url).json(&payload).send().await {
        Ok(r) => r,
        Err(e) => {
            return write_openai_error(
                writer,
                502,
                "server_error",
                &format!("upstream worker error for '{}': {e}", loaded.name),
                keep_alive,
            )
            .await;
        }
    };

    let status = resp.status();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let bytes = resp.bytes().await.unwrap_or_default();

    if ka_policy == KeepAlivePolicy::UnloadNow {
        let _ = state.supervisor.lock().await.stop_model(&loaded.name).await;
    } else {
        touch_model(state, &loaded.name).await;
    }

    write_raw_response(
        writer,
        status.as_u16(),
        status.canonical_reason().unwrap_or("OK"),
        &content_type,
        &bytes,
        keep_alive,
    )
    .await
}

/// Transparent OpenAI proxy for `/v1/chat/completions` and `/v1/completions` (streaming & non-streaming).
async fn handle_openai_proxy<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    path: &str,
    body: &[u8],
    writer: &mut W,
    keep_alive: bool,
) -> Result<bool> {
    let mut payload: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            write_openai_error(
                writer,
                400,
                "invalid_request_error",
                &format!("invalid JSON body: {e}"),
                keep_alive,
            )
            .await?;
            return Ok(keep_alive);
        }
    };

    let Some(req_model) = payload
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty())
    else {
        write_openai_error(
            writer,
            400,
            "invalid_request_error",
            "missing required field 'model'",
            keep_alive,
        )
        .await?;
        return Ok(keep_alive);
    };

    let stream_req = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let ka_policy = parse_keep_alive(payload.get("keep_alive"));

    let loaded = match ensure_model_loaded(
        state,
        &req_model,
        ka_policy.as_supervisor_override(),
        None,
    )
    .await
    {
        Ok(info) => info,
        Err((code, msg)) => {
            let status = if code == "not_found" { 404 } else { 500 };
            let err_type = if status == 404 {
                "invalid_request_error"
            } else {
                "server_error"
            };
            write_openai_error(writer, status, err_type, &msg, keep_alive).await?;
            return Ok(keep_alive);
        }
    };

    let t0 = Instant::now();
    state.record_request_start(&loaded.name, path);

    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".into(), json!(loaded.name));
        obj.remove("keep_alive");
        if stream_req && !obj.contains_key("stream_options") {
            obj.insert("stream_options".into(), json!({"include_usage": true}));
        }
    }

    let url = format!("{}{}", loaded.endpoint, path);
    let resp = match state.proxy_http.post(&url).json(&payload).send().await {
        Ok(r) => r,
        Err(e) => {
            state.record_request_done(
                &loaded.name,
                0,
                0,
                None,
                t0.elapsed().as_secs_f64() * 1000.0,
                true,
            );
            write_openai_error(
                writer,
                502,
                "server_error",
                &format!("upstream worker error for '{}': {e}", loaded.name),
                keep_alive,
            )
            .await?;
            return Ok(keep_alive);
        }
    };

    let status = resp.status();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or(if stream_req {
            "text/event-stream; charset=utf-8"
        } else {
            "application/json"
        })
        .to_string();

    if stream_req && status.is_success() {
        write_chunked_headers(
            writer,
            status.as_u16(),
            status.canonical_reason().unwrap_or("OK"),
            &content_type,
        )
        .await?;
        let mut byte_stream = resp.bytes_stream();
        let mut sse_buf = String::new();
        let mut ttft_ms: Option<f64> = None;
        let mut prompt_tokens: u64 = 0;
        let mut completion_tokens: u64 = 0;
        let mut delta_chunks: u64 = 0;
        let mut had_err = false;
        while let Some(chunk_res) = byte_stream.next().await {
            match chunk_res {
                Ok(chunk) if !chunk.is_empty() => {
                    if let Ok(s) = std::str::from_utf8(&chunk) {
                        sse_buf.push_str(s);
                        while let Some(pos) = sse_buf.find('\n') {
                            let line = sse_buf[..pos].trim().to_string();
                            sse_buf.drain(..=pos);
                            if let Some(data) = line.strip_prefix("data:") {
                                let d = data.trim();
                                if d != "[DONE]" && !d.is_empty() {
                                    if let Ok(v) = serde_json::from_str::<Value>(d) {
                                        if let Some(u) = v.get("usage") {
                                            if let Some(p) = u.get("prompt_tokens").and_then(|x| x.as_u64()) {
                                                prompt_tokens = p;
                                            }
                                            if let Some(c) = u.get("completion_tokens").and_then(|x| x.as_u64()) {
                                                completion_tokens = c;
                                            }
                                        }
                                        let has_delta = v
                                            .pointer("/choices/0/delta/content")
                                            .and_then(|x| x.as_str())
                                            .map(|s| !s.is_empty())
                                            .unwrap_or(false)
                                            || v.pointer("/choices/0/delta/tool_calls").is_some()
                                            || v.pointer("/choices/0/text")
                                                .and_then(|x| x.as_str())
                                                .map(|s| !s.is_empty())
                                                .unwrap_or(false);
                                        if has_delta {
                                            if ttft_ms.is_none() {
                                                ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                                            }
                                            delta_chunks = delta_chunks.saturating_add(1);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if write_chunk(writer, &chunk).await.is_err() {
                        break;
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::debug!("upstream SSE stream interrupted for '{}': {e}", loaded.name);
                    had_err = true;
                    break;
                }
            }
        }
        let _ = finish_chunked(writer).await;
        let final_comp = if completion_tokens > 0 {
            completion_tokens
        } else {
            delta_chunks
        };
        state.record_request_done(
            &loaded.name,
            prompt_tokens,
            final_comp,
            ttft_ms,
            t0.elapsed().as_secs_f64() * 1000.0,
            had_err,
        );
        if ka_policy == KeepAlivePolicy::UnloadNow {
            let _ = state.supervisor.lock().await.stop_model(&loaded.name).await;
        } else {
            touch_model(state, &loaded.name).await;
        }
        return Ok(false);
    }

    let bytes = resp.bytes().await.unwrap_or_default();
    let (p_tok, c_tok) = serde_json::from_slice::<Value>(&bytes)
        .ok()
        .map(|v| {
            let p = v.pointer("/usage/prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
            let c = v.pointer("/usage/completion_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
            (p, c)
        })
        .unwrap_or((0, 0));
    state.record_request_done(
        &loaded.name,
        p_tok,
        c_tok,
        None,
        t0.elapsed().as_secs_f64() * 1000.0,
        !status.is_success(),
    );
    if ka_policy == KeepAlivePolicy::UnloadNow {
        let _ = state.supervisor.lock().await.stop_model(&loaded.name).await;
    } else {
        touch_model(state, &loaded.name).await;
    }
    write_raw_response(
        writer,
        status.as_u16(),
        status.canonical_reason().unwrap_or("OK"),
        &content_type,
        &bytes,
        keep_alive,
    )
    .await?;
    Ok(keep_alive)
}

fn anthropic_request_to_openai(body: &Value, canonical_model: &str, stream: bool) -> Value {
    let mut oai_messages: Vec<Value> = Vec::new();

    if let Some(sys) = body.get("system") {
        let sys_text = match sys {
            Value::String(s) => s.clone(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if !sys_text.trim().is_empty() {
            oai_messages.push(json!({ "role": "system", "content": sys_text }));
        }
    }

    if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            match m.get("content") {
                Some(Value::String(s)) => {
                    oai_messages.push(json!({ "role": role, "content": s }));
                }
                Some(Value::Array(blocks)) => {
                    let mut text_parts: Vec<String> = Vec::new();
                    let mut tool_calls: Vec<Value> = Vec::new();
                    let mut tool_results: Vec<Value> = Vec::new();
                    for b in blocks {
                        let btype = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        match btype {
                            "text" => {
                                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                    text_parts.push(t.to_string());
                                }
                            }
                            "tool_use" => {
                                let id = b.get("id").and_then(|v| v.as_str()).unwrap_or("toolu_0");
                                let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                                let args = b
                                    .get("input")
                                    .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".into()))
                                    .unwrap_or_else(|| "{}".into());
                                tool_calls.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": { "name": name, "arguments": args }
                                }));
                            }
                            "tool_result" => {
                                let id = b
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("toolu_0");
                                let content_str = match b.get("content") {
                                    Some(Value::String(s)) => s.clone(),
                                    Some(Value::Array(arr)) => arr
                                        .iter()
                                        .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
                                        .collect::<Vec<_>>()
                                        .join("\n"),
                                    Some(other) => other.to_string(),
                                    None => String::new(),
                                };
                                tool_results.push(json!({
                                    "role": "tool",
                                    "tool_call_id": id,
                                    "content": content_str,
                                }));
                            }
                            _ => {}
                        }
                    }
                    if !tool_results.is_empty() {
                        oai_messages.extend(tool_results);
                        if !text_parts.is_empty() {
                            oai_messages.push(json!({
                                "role": role,
                                "content": text_parts.join("\n"),
                            }));
                        }
                    } else if !tool_calls.is_empty() {
                        let mut msg_obj = Map::new();
                        msg_obj.insert("role".into(), json!("assistant"));
                        if !text_parts.is_empty() {
                            msg_obj.insert("content".into(), json!(text_parts.join("\n")));
                        } else {
                            msg_obj.insert("content".into(), Value::Null);
                        }
                        msg_obj.insert("tool_calls".into(), Value::Array(tool_calls));
                        oai_messages.push(Value::Object(msg_obj));
                    } else {
                        oai_messages.push(json!({
                            "role": role,
                            "content": text_parts.join("\n"),
                        }));
                    }
                }
                _ => {
                    oai_messages.push(json!({ "role": role, "content": "" }));
                }
            }
        }
    }

    let mut req = Map::new();
    req.insert("model".into(), json!(canonical_model));
    req.insert("messages".into(), Value::Array(oai_messages));
    req.insert("stream".into(), json!(stream));
    if stream {
        req.insert("stream_options".into(), json!({"include_usage": true}));
    }
    if let Some(mt) = body.get("max_tokens").and_then(|v| v.as_u64()) {
        req.insert("max_tokens".into(), json!(mt));
    }
    if let Some(temp) = body.get("temperature").and_then(|v| v.as_f64()) {
        req.insert("temperature".into(), json!(temp));
    }
    if let Some(tp) = body.get("top_p").and_then(|v| v.as_f64()) {
        req.insert("top_p".into(), json!(tp));
    }
    if let Some(stops) = body.get("stop_sequences").and_then(|v| v.as_array()) {
        if !stops.is_empty() {
            req.insert("stop".into(), Value::Array(stops.clone()));
        }
    }
    if let Some(tools) = body.get("tools").and_then(|v| v.as_array()) {
        let oai_tools: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let name = t.get("name").and_then(|v| v.as_str())?;
                let desc = t.get("description").and_then(|v| v.as_str()).unwrap_or("");
                let params = t
                    .get("input_schema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                Some(json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": params,
                    }
                }))
            })
            .collect();
        if !oai_tools.is_empty() {
            req.insert("tools".into(), Value::Array(oai_tools));
        }
    }
    if let Some(tc) = body.get("tool_choice") {
        if let Some(kind) = tc.get("type").and_then(|v| v.as_str()) {
            match kind {
                "auto" => {
                    req.insert("tool_choice".into(), json!("auto"));
                }
                "any" => {
                    req.insert("tool_choice".into(), json!("required"));
                }
                "none" => {
                    req.insert("tool_choice".into(), json!("none"));
                }
                "tool" => {
                    if let Some(name) = tc.get("name").and_then(|v| v.as_str()) {
                        req.insert(
                            "tool_choice".into(),
                            json!({"type": "function", "function": {"name": name}}),
                        );
                    }
                }
                _ => {}
            }
        }
    }
    Value::Object(req)
}

fn map_finish_reason_to_anthropic(reason: Option<&str>, has_tool_use: bool) -> &'static str {
    if has_tool_use {
        return "tool_use";
    }
    match reason.unwrap_or("stop") {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        "stop" => "end_turn",
        _ => "end_turn",
    }
}

async fn write_anthropic_sse<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    event: &str,
    data: &Value,
) -> Result<()> {
    let payload = format!("event: {event}\ndata: {}\n\n", serde_json::to_string(data)?);
    write_chunk(writer, payload.as_bytes()).await
}

/// Native Anthropic Messages API (`POST /v1/messages`) translated to local OpenAI worker
/// so Claude Code (`ANTHROPIC_BASE_URL=http://127.0.0.1:11434 claude --model <model>`) works out-of-the-box.
async fn handle_anthropic_messages<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    body: &[u8],
    writer: &mut W,
    keep_alive: bool,
) -> Result<bool> {
    let payload: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                writer,
                400,
                "Bad Request",
                &json!({
                    "type": "error",
                    "error": { "type": "invalid_request_error", "message": format!("invalid JSON: {e}") }
                }),
                keep_alive,
            )
            .await?;
            return Ok(keep_alive);
        }
    };

    let req_model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty())
        .unwrap_or_default();
    if req_model.is_empty() {
        write_json_response(
            writer,
            400,
            "Bad Request",
            &json!({
                "type": "error",
                "error": { "type": "invalid_request_error", "message": "missing required field 'model'" }
            }),
            keep_alive,
        )
        .await?;
        return Ok(keep_alive);
    }

    let stream_req = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let loaded = match ensure_model_loaded(state, &req_model, None, None).await {
        Ok(info) => info,
        Err((code, msg)) => {
            let status = if code == "not_found" { 404 } else { 500 };
            write_json_response(
                writer,
                status,
                if status == 404 { "Not Found" } else { "Internal Server Error" },
                &json!({
                    "type": "error",
                    "error": { "type": if status == 404 { "not_found_error" } else { "api_error" }, "message": msg }
                }),
                keep_alive,
            )
            .await?;
            return Ok(keep_alive);
        }
    };

    let t0 = Instant::now();
    state.record_request_start(&loaded.name, "/v1/messages");

    let oai_body = anthropic_request_to_openai(&payload, &loaded.name, stream_req);
    let url = format!("{}/v1/chat/completions", loaded.endpoint);
    let resp = match state.proxy_http.post(&url).json(&oai_body).send().await {
        Ok(r) => r,
        Err(e) => {
            state.record_request_done(
                &loaded.name,
                0,
                0,
                None,
                t0.elapsed().as_secs_f64() * 1000.0,
                true,
            );
            write_json_response(
                writer,
                502,
                "Bad Gateway",
                &json!({
                    "type": "error",
                    "error": { "type": "api_error", "message": format!("upstream worker error: {e}") }
                }),
                keep_alive,
            )
            .await?;
            return Ok(keep_alive);
        }
    };

    let status = resp.status();
    if !status.is_success() {
        let err_text = resp.text().await.unwrap_or_default();
        state.record_request_done(
            &loaded.name,
            0,
            0,
            None,
            t0.elapsed().as_secs_f64() * 1000.0,
            true,
        );
        write_json_response(
            writer,
            status.as_u16(),
            status.canonical_reason().unwrap_or("Error"),
            &json!({
                "type": "error",
                "error": { "type": "api_error", "message": err_text }
            }),
            keep_alive,
        )
        .await?;
        return Ok(keep_alive);
    }

    let msg_id = format!("msg_bf_{}", Utc::now().timestamp_millis());

    if stream_req {
        write_chunked_headers(writer, 200, "OK", "text/event-stream; charset=utf-8").await?;
        let _ = write_anthropic_sse(
            writer,
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": loaded.name,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": { "input_tokens": 0, "output_tokens": 0 }
                }
            }),
        )
        .await;

        let mut byte_stream = resp.bytes_stream();
        let mut sse_buf = String::new();
        let mut text_block_idx: Option<usize> = None;
        let mut next_block_idx: usize = 0;
        let mut tool_block_indices: HashMap<usize, usize> = HashMap::new();
        let mut finish_reason: Option<String> = None;
        let mut input_tokens: u64 = 0;
        let mut output_tokens: u64 = 0;
        let mut delta_chunks: u64 = 0;
        let mut ttft_ms: Option<f64> = None;
        let mut had_err = false;

        while let Some(chunk_res) = byte_stream.next().await {
            match chunk_res {
                Ok(chunk) if !chunk.is_empty() => {
                    sse_buf.push_str(&String::from_utf8_lossy(&chunk));
                    while let Some(pos) = sse_buf.find('\n') {
                        let line = sse_buf[..pos].trim().to_string();
                        sse_buf.drain(..=pos);
                        let Some(data) = line.strip_prefix("data:") else {
                            continue;
                        };
                        let d = data.trim();
                        if d.is_empty() || d == "[DONE]" {
                            continue;
                        }
                        let Ok(v) = serde_json::from_str::<Value>(d) else {
                            continue;
                        };
                        if let Some(u) = v.get("usage") {
                            if let Some(p) = u.get("prompt_tokens").and_then(|x| x.as_u64()) {
                                input_tokens = p;
                            }
                            if let Some(c) = u.get("completion_tokens").and_then(|x| x.as_u64()) {
                                output_tokens = c;
                            }
                        }
                        if let Some(fr) = v.pointer("/choices/0/finish_reason").and_then(|x| x.as_str()) {
                            finish_reason = Some(fr.to_string());
                        }
                        if let Some(text) = v.pointer("/choices/0/delta/content").and_then(|x| x.as_str()) {
                            if !text.is_empty() {
                                if ttft_ms.is_none() {
                                    ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                                }
                                delta_chunks = delta_chunks.saturating_add(1);
                                let idx = match text_block_idx {
                                    Some(i) => i,
                                    None => {
                                        let i = next_block_idx;
                                        next_block_idx += 1;
                                        text_block_idx = Some(i);
                                        let _ = write_anthropic_sse(
                                            writer,
                                            "content_block_start",
                                            &json!({
                                                "type": "content_block_start",
                                                "index": i,
                                                "content_block": { "type": "text", "text": "" }
                                            }),
                                        )
                                        .await;
                                        i
                                    }
                                };
                                let _ = write_anthropic_sse(
                                    writer,
                                    "content_block_delta",
                                    &json!({
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": { "type": "text_delta", "text": text }
                                    }),
                                )
                                .await;
                            }
                        }
                        if let Some(tcs) = v.pointer("/choices/0/delta/tool_calls").and_then(|x| x.as_array()) {
                            for tc in tcs {
                                if ttft_ms.is_none() {
                                    ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                                }
                                delta_chunks = delta_chunks.saturating_add(1);
                                let tc_idx = tc.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                                let block_idx = if let Some(&existing) = tool_block_indices.get(&tc_idx) {
                                    existing
                                } else {
                                    if let Some(ti) = text_block_idx.take() {
                                        let _ = write_anthropic_sse(
                                            writer,
                                            "content_block_stop",
                                            &json!({ "type": "content_block_stop", "index": ti }),
                                        )
                                        .await;
                                    }
                                    let bi = next_block_idx;
                                    next_block_idx += 1;
                                    tool_block_indices.insert(tc_idx, bi);
                                    let id = tc
                                        .get("id")
                                        .and_then(|x| x.as_str())
                                        .map(str::to_string)
                                        .unwrap_or_else(|| format!("toolu_bf_{tc_idx}"));
                                    let name = tc
                                        .pointer("/function/name")
                                        .and_then(|x| x.as_str())
                                        .unwrap_or("tool");
                                    let _ = write_anthropic_sse(
                                        writer,
                                        "content_block_start",
                                        &json!({
                                            "type": "content_block_start",
                                            "index": bi,
                                            "content_block": {
                                                "type": "tool_use",
                                                "id": id,
                                                "name": name,
                                                "input": {}
                                            }
                                        }),
                                    )
                                    .await;
                                    bi
                                };
                                if let Some(args) = tc.pointer("/function/arguments").and_then(|x| x.as_str()) {
                                    if !args.is_empty() {
                                        let _ = write_anthropic_sse(
                                            writer,
                                            "content_block_delta",
                                            &json!({
                                                "type": "content_block_delta",
                                                "index": block_idx,
                                                "delta": { "type": "input_json_delta", "partial_json": args }
                                            }),
                                        )
                                        .await;
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(_) => {}
                Err(_) => {
                    had_err = true;
                    break;
                }
            }
        }

        if let Some(ti) = text_block_idx.take() {
            let _ = write_anthropic_sse(
                writer,
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": ti }),
            )
            .await;
        }
        let mut tool_idxs: Vec<usize> = tool_block_indices.values().copied().collect();
        tool_idxs.sort_unstable();
        for bi in tool_idxs {
            let _ = write_anthropic_sse(
                writer,
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": bi }),
            )
            .await;
        }

        let final_out = if output_tokens > 0 { output_tokens } else { delta_chunks };
        let stop_reason = map_finish_reason_to_anthropic(
            finish_reason.as_deref(),
            !tool_block_indices.is_empty(),
        );
        let _ = write_anthropic_sse(
            writer,
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
                "usage": { "output_tokens": final_out }
            }),
        )
        .await;
        let _ = write_anthropic_sse(writer, "message_stop", &json!({ "type": "message_stop" })).await;
        let _ = finish_chunked(writer).await;

        state.record_request_done(
            &loaded.name,
            input_tokens,
            final_out,
            ttft_ms,
            t0.elapsed().as_secs_f64() * 1000.0,
            had_err,
        );
        touch_model(state, &loaded.name).await;
        return Ok(false);
    }

    // Non-streaming Anthropic JSON response
    let oai_resp: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    let mut content_blocks: Vec<Value> = Vec::new();
    if let Some(text) = oai_resp
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
    {
        if !text.is_empty() {
            content_blocks.push(json!({ "type": "text", "text": text }));
        }
    }
    let mut has_tools = false;
    if let Some(tcs) = oai_resp
        .pointer("/choices/0/message/tool_calls")
        .and_then(|v| v.as_array())
    {
        for (i, tc) in tcs.iter().enumerate() {
            has_tools = true;
            let id = tc
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("toolu_bf_{i}"));
            let name = tc
                .pointer("/function/name")
                .and_then(|v| v.as_str())
                .unwrap_or("tool");
            let input: Value = tc
                .pointer("/function/arguments")
                .and_then(|v| v.as_str())
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or_else(|| json!({}));
            content_blocks.push(json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": input,
            }));
        }
    }
    let input_tokens = oai_resp
        .pointer("/usage/prompt_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let output_tokens = oai_resp
        .pointer("/usage/completion_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let stop_reason = map_finish_reason_to_anthropic(
        oai_resp
            .pointer("/choices/0/finish_reason")
            .and_then(|v| v.as_str()),
        has_tools,
    );

    state.record_request_done(
        &loaded.name,
        input_tokens,
        output_tokens,
        None,
        t0.elapsed().as_secs_f64() * 1000.0,
        false,
    );
    touch_model(state, &loaded.name).await;

    write_json_response(
        writer,
        200,
        "OK",
        &json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": loaded.name,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
        }),
        keep_alive,
    )
    .await?;
    Ok(keep_alive)
}

async fn handle_ollama_embed<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    body: &[u8],
    writer: &mut W,
    keep_alive: bool,
) -> Result<()> {
    let t0 = Instant::now();
    let payload: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return write_ollama_error(writer, 400, &format!("invalid JSON: {e}"), keep_alive)
                .await;
        }
    };
    let Some(req_model) = payload
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty())
    else {
        return write_ollama_error(writer, 400, "model is required", keep_alive).await;
    };

    let ka_policy = parse_keep_alive(payload.get("keep_alive"));
    let input_val = payload.get("input");
    let input_is_empty = match input_val {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(Value::Array(a)) => a.is_empty(),
        _ => false,
    };

    if input_is_empty && ka_policy == KeepAlivePolicy::UnloadNow {
        let _ = state.supervisor.lock().await.stop_model(&req_model).await;
        return write_json_response(
            writer,
            200,
            "OK",
            &json!({ "model": req_model, "embeddings": [] }),
            keep_alive,
        )
        .await;
    }

    let load_start = Instant::now();
    let loaded = match ensure_model_loaded(
        state,
        &req_model,
        ka_policy.as_supervisor_override(),
        None,
    )
    .await
    {
        Ok(info) => info,
        Err((code, msg)) => {
            let status = if code == "not_found" { 404 } else { 500 };
            return write_ollama_error(writer, status, &msg, keep_alive).await;
        }
    };
    let load_duration = load_start.elapsed().as_nanos() as u64;

    if input_is_empty {
        return write_json_response(
            writer,
            200,
            "OK",
            &json!({
                "model": req_model,
                "embeddings": [],
                "total_duration": t0.elapsed().as_nanos() as u64,
                "load_duration": load_duration,
            }),
            keep_alive,
        )
        .await;
    }

    let mut upstream_req = json!({
        "model": loaded.name,
        "input": input_val.cloned().unwrap_or(Value::Null),
    });
    if let Some(dim) = payload.get("dimensions") {
        upstream_req["dimensions"] = dim.clone();
    }

    let url = format!("{}/v1/embeddings", loaded.endpoint);
    let resp = match state.proxy_http.post(&url).json(&upstream_req).send().await {
        Ok(r) => r,
        Err(e) => {
            return write_ollama_error(
                writer,
                502,
                &format!("upstream worker error: {e}"),
                keep_alive,
            )
            .await;
        }
    };

    let status = resp.status();
    let resp_bytes = resp.bytes().await.unwrap_or_default();

    if ka_policy == KeepAlivePolicy::UnloadNow {
        let _ = state.supervisor.lock().await.stop_model(&loaded.name).await;
    } else {
        touch_model(state, &loaded.name).await;
    }

    if !status.is_success() {
        let msg = String::from_utf8_lossy(&resp_bytes).to_string();
        return write_ollama_error(writer, status.as_u16(), &msg, keep_alive).await;
    }

    let parsed: Value = match serde_json::from_slice(&resp_bytes) {
        Ok(v) => v,
        Err(e) => {
            return write_ollama_error(
                writer,
                502,
                &format!("invalid upstream embedding JSON: {e}"),
                keep_alive,
            )
            .await;
        }
    };

    let (embeddings, prompt_tokens) = extract_openai_embeddings(&parsed);
    let out = json!({
        "model": req_model,
        "embeddings": embeddings,
        "total_duration": t0.elapsed().as_nanos() as u64,
        "load_duration": load_duration,
        "prompt_eval_count": prompt_tokens,
    });
    write_json_response(writer, 200, "OK", &out, keep_alive).await
}

async fn handle_ollama_legacy_embeddings<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    body: &[u8],
    writer: &mut W,
    keep_alive: bool,
) -> Result<()> {
    let payload: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return write_ollama_error(writer, 400, &format!("invalid JSON: {e}"), keep_alive)
                .await;
        }
    };
    let Some(req_model) = payload
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty())
    else {
        return write_ollama_error(writer, 400, "model is required", keep_alive).await;
    };

    let ka_policy = parse_keep_alive(payload.get("keep_alive"));
    let prompt = payload
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    if prompt.is_empty() && ka_policy == KeepAlivePolicy::UnloadNow {
        let _ = state.supervisor.lock().await.stop_model(&req_model).await;
        return write_json_response(writer, 200, "OK", &json!({ "embedding": [] }), keep_alive)
            .await;
    }

    let loaded = match ensure_model_loaded(
        state,
        &req_model,
        ka_policy.as_supervisor_override(),
        None,
    )
    .await
    {
        Ok(info) => info,
        Err((code, msg)) => {
            let status = if code == "not_found" { 404 } else { 500 };
            return write_ollama_error(writer, status, &msg, keep_alive).await;
        }
    };

    let upstream_req = json!({
        "model": loaded.name,
        "input": prompt,
    });
    let url = format!("{}/v1/embeddings", loaded.endpoint);
    let resp = match state.proxy_http.post(&url).json(&upstream_req).send().await {
        Ok(r) => r,
        Err(e) => {
            return write_ollama_error(
                writer,
                502,
                &format!("upstream worker error: {e}"),
                keep_alive,
            )
            .await;
        }
    };

    let status = resp.status();
    let resp_bytes = resp.bytes().await.unwrap_or_default();

    if ka_policy == KeepAlivePolicy::UnloadNow {
        let _ = state.supervisor.lock().await.stop_model(&loaded.name).await;
    } else {
        touch_model(state, &loaded.name).await;
    }

    if !status.is_success() {
        let msg = String::from_utf8_lossy(&resp_bytes).to_string();
        return write_ollama_error(writer, status.as_u16(), &msg, keep_alive).await;
    }

    let parsed: Value = match serde_json::from_slice(&resp_bytes) {
        Ok(v) => v,
        Err(e) => {
            return write_ollama_error(
                writer,
                502,
                &format!("invalid upstream embedding JSON: {e}"),
                keep_alive,
            )
            .await;
        }
    };

    let (embeddings, _) = extract_openai_embeddings(&parsed);
    let first = embeddings.into_iter().next().unwrap_or_else(|| json!([]));
    write_json_response(writer, 200, "OK", &json!({ "embedding": first }), keep_alive).await
}

fn extract_openai_embeddings(parsed: &Value) -> (Vec<Value>, u64) {
    let mut items: Vec<(usize, Value)> = parsed
        .get("data")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .enumerate()
                .filter_map(|(pos, item)| {
                    let idx = item
                        .get("index")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize)
                        .unwrap_or(pos);
                    item.get("embedding").cloned().map(|emb| (idx, emb))
                })
                .collect()
        })
        .unwrap_or_default();
    items.sort_by_key(|(idx, _)| *idx);
    let embeddings = items.into_iter().map(|(_, e)| e).collect();
    let prompt_tokens = parsed
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    (embeddings, prompt_tokens)
}

fn apply_ollama_options(src: &Value, dst: &mut Map<String, Value>) {
    if let Some(opts) = src.get("options").and_then(|v| v.as_object()) {
        if let Some(t) = opts.get("temperature") {
            dst.insert("temperature".into(), t.clone());
        }
        if let Some(p) = opts.get("top_p") {
            dst.insert("top_p".into(), p.clone());
        }
        if let Some(n) = opts.get("num_predict") {
            if n.as_i64().map(|v| v > 0).unwrap_or(false) {
                dst.insert("max_tokens".into(), n.clone());
            }
        }
        if let Some(stop) = opts.get("stop") {
            dst.insert("stop".into(), stop.clone());
        }
        if let Some(seed) = opts.get("seed") {
            dst.insert("seed".into(), seed.clone());
        }
    }
    if let Some(fmt) = src.get("format") {
        if fmt.as_str() == Some("json") {
            dst.insert("response_format".into(), json!({ "type": "json_object" }));
        }
    }
}

async fn handle_ollama_chat<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    body: &[u8],
    writer: &mut W,
    keep_alive: bool,
) -> Result<bool> {
    let t0 = Instant::now();
    let payload: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            write_ollama_error(writer, 400, &format!("invalid JSON: {e}"), keep_alive).await?;
            return Ok(keep_alive);
        }
    };
    let Some(req_model) = payload
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty())
    else {
        write_ollama_error(writer, 400, "model is required", keep_alive).await?;
        return Ok(keep_alive);
    };

    let stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let ka_policy = parse_keep_alive(payload.get("keep_alive"));
    let messages = payload
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let ctx_override = payload
        .get("options")
        .and_then(|o| o.get("num_ctx"))
        .and_then(|v| v.as_u64());

    // Ollama convention: empty messages loads or unloads the model without generating tokens
    if messages.is_empty() {
        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true);
        if ka_policy == KeepAlivePolicy::UnloadNow {
            let _ = state.supervisor.lock().await.stop_model(&req_model).await;
            write_json_response(
                writer,
                200,
                "OK",
                &json!({
                    "model": req_model,
                    "created_at": now,
                    "message": { "role": "assistant", "content": "" },
                    "done": true,
                    "done_reason": "unload",
                }),
                keep_alive,
            )
            .await?;
            return Ok(keep_alive);
        }
        match ensure_model_loaded(
            state,
            &req_model,
            ka_policy.as_supervisor_override(),
            ctx_override,
        )
        .await
        {
            Ok(_) => {
                write_json_response(
                    writer,
                    200,
                    "OK",
                    &json!({
                        "model": req_model,
                        "created_at": now,
                        "message": { "role": "assistant", "content": "" },
                        "done": true,
                        "done_reason": "load",
                    }),
                    keep_alive,
                )
                .await?;
            }
            Err((code, msg)) => {
                let status = if code == "not_found" { 404 } else { 500 };
                write_ollama_error(writer, status, &msg, keep_alive).await?;
            }
        }
        return Ok(keep_alive);
    }

    let load_start = Instant::now();
    let loaded = match ensure_model_loaded(
        state,
        &req_model,
        ka_policy.as_supervisor_override(),
        ctx_override,
    )
    .await
    {
        Ok(info) => info,
        Err((code, msg)) => {
            let status = if code == "not_found" { 404 } else { 500 };
            write_ollama_error(writer, status, &msg, keep_alive).await?;
            return Ok(keep_alive);
        }
    };
    let load_duration = load_start.elapsed().as_nanos() as u64;

    let mut openai_req = Map::new();
    openai_req.insert("model".into(), json!(loaded.name));
    openai_req.insert("messages".into(), Value::Array(messages));
    openai_req.insert("stream".into(), json!(stream));
    if let Some(tools) = payload.get("tools") {
        openai_req.insert("tools".into(), tools.clone());
    }
    apply_ollama_options(&payload, &mut openai_req);

    proxy_openai_chat_to_ollama(
        state,
        &loaded.name,
        &loaded.endpoint,
        &req_model,
        Value::Object(openai_req),
        stream,
        false,
        ka_policy,
        t0,
        load_duration,
        writer,
        keep_alive,
    )
    .await
}

async fn handle_ollama_generate<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    body: &[u8],
    writer: &mut W,
    keep_alive: bool,
) -> Result<bool> {
    let t0 = Instant::now();
    let payload: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            write_ollama_error(writer, 400, &format!("invalid JSON: {e}"), keep_alive).await?;
            return Ok(keep_alive);
        }
    };
    let Some(req_model) = payload
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty())
    else {
        write_ollama_error(writer, 400, "model is required", keep_alive).await?;
        return Ok(keep_alive);
    };

    let stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let ka_policy = parse_keep_alive(payload.get("keep_alive"));
    let prompt = payload
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let ctx_override = payload
        .get("options")
        .and_then(|o| o.get("num_ctx"))
        .and_then(|v| v.as_u64());

    if prompt.is_empty() {
        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true);
        if ka_policy == KeepAlivePolicy::UnloadNow {
            let _ = state.supervisor.lock().await.stop_model(&req_model).await;
            write_json_response(
                writer,
                200,
                "OK",
                &json!({
                    "model": req_model,
                    "created_at": now,
                    "response": "",
                    "done": true,
                    "done_reason": "unload",
                }),
                keep_alive,
            )
            .await?;
            return Ok(keep_alive);
        }
        match ensure_model_loaded(
            state,
            &req_model,
            ka_policy.as_supervisor_override(),
            ctx_override,
        )
        .await
        {
            Ok(_) => {
                write_json_response(
                    writer,
                    200,
                    "OK",
                    &json!({
                        "model": req_model,
                        "created_at": now,
                        "response": "",
                        "done": true,
                        "done_reason": "load",
                    }),
                    keep_alive,
                )
                .await?;
            }
            Err((code, msg)) => {
                let status = if code == "not_found" { 404 } else { 500 };
                write_ollama_error(writer, status, &msg, keep_alive).await?;
            }
        }
        return Ok(keep_alive);
    }

    let load_start = Instant::now();
    let loaded = match ensure_model_loaded(
        state,
        &req_model,
        ka_policy.as_supervisor_override(),
        ctx_override,
    )
    .await
    {
        Ok(info) => info,
        Err((code, msg)) => {
            let status = if code == "not_found" { 404 } else { 500 };
            write_ollama_error(writer, status, &msg, keep_alive).await?;
            return Ok(keep_alive);
        }
    };
    let load_duration = load_start.elapsed().as_nanos() as u64;

    let mut messages = Vec::new();
    if let Some(sys) = payload
        .get("system")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        messages.push(json!({ "role": "system", "content": sys }));
    }
    messages.push(json!({ "role": "user", "content": prompt }));

    let mut openai_req = Map::new();
    openai_req.insert("model".into(), json!(loaded.name));
    openai_req.insert("messages".into(), Value::Array(messages));
    openai_req.insert("stream".into(), json!(stream));
    apply_ollama_options(&payload, &mut openai_req);

    proxy_openai_chat_to_ollama(
        state,
        &loaded.name,
        &loaded.endpoint,
        &req_model,
        Value::Object(openai_req),
        stream,
        true,
        ka_policy,
        t0,
        load_duration,
        writer,
        keep_alive,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn proxy_openai_chat_to_ollama<W: tokio::io::AsyncWrite + Unpin>(
    state: &Arc<DaemonState>,
    loaded_name: &str,
    endpoint: &str,
    req_model: &str,
    openai_req: Value,
    stream: bool,
    is_generate: bool,
    ka_policy: KeepAlivePolicy,
    t0: Instant,
    load_duration: u64,
    writer: &mut W,
    keep_alive: bool,
) -> Result<bool> {
    let url = format!("{endpoint}/v1/chat/completions");
    let resp = match state.proxy_http.post(&url).json(&openai_req).send().await {
        Ok(r) => r,
        Err(e) => {
            write_ollama_error(
                writer,
                502,
                &format!("upstream worker error: {e}"),
                keep_alive,
            )
            .await?;
            return Ok(keep_alive);
        }
    };

    let status = resp.status();
    if !status.is_success() {
        let bytes = resp.bytes().await.unwrap_or_default();
        let msg = String::from_utf8_lossy(&bytes).to_string();
        write_ollama_error(writer, status.as_u16(), &msg, keep_alive).await?;
        return Ok(keep_alive);
    }

    if !stream {
        let bytes = resp.bytes().await.unwrap_or_default();
        if ka_policy == KeepAlivePolicy::UnloadNow {
            let _ = state.supervisor.lock().await.stop_model(loaded_name).await;
        } else {
            touch_model(state, loaded_name).await;
        }
        let parsed: Value = match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(e) => {
                write_ollama_error(
                    writer,
                    502,
                    &format!("invalid upstream chat JSON: {e}"),
                    keep_alive,
                )
                .await?;
                return Ok(keep_alive);
            }
        };

        let choice = parsed
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first());
        let content = choice
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|s| s.as_str())
            .unwrap_or("");
        let finish_reason = choice
            .and_then(|c| c.get("finish_reason"))
            .and_then(|s| s.as_str())
            .unwrap_or("stop");
        let prompt_tokens = parsed
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let completion_tokens = parsed
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true);

        let body_json = if is_generate {
            json!({
                "model": req_model,
                "created_at": now,
                "response": content,
                "done": true,
                "done_reason": finish_reason,
                "total_duration": t0.elapsed().as_nanos() as u64,
                "load_duration": load_duration,
                "prompt_eval_count": prompt_tokens,
                "eval_count": completion_tokens,
            })
        } else {
            let mut msg = json!({ "role": "assistant", "content": content });
            if let Some(tcs) = choice
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("tool_calls"))
            {
                if !tcs.is_null() {
                    msg["tool_calls"] = tcs.clone();
                }
            }
            json!({
                "model": req_model,
                "created_at": now,
                "message": msg,
                "done": true,
                "done_reason": finish_reason,
                "total_duration": t0.elapsed().as_nanos() as u64,
                "load_duration": load_duration,
                "prompt_eval_count": prompt_tokens,
                "eval_count": completion_tokens,
            })
        };
        write_json_response(writer, 200, "OK", &body_json, keep_alive).await?;
        return Ok(keep_alive);
    }

    // Streaming NDJSON translation from OpenAI SSE -> Ollama NDJSON
    write_chunked_headers(writer, 200, "OK", "application/x-ndjson").await?;
    let mut byte_stream = resp.bytes_stream();
    let mut pending = String::new();
    let mut last_finish_reason = "stop".to_string();
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;
    let mut sent_done = false;

    while let Some(chunk_res) = byte_stream.next().await {
        let Ok(chunk) = chunk_res else {
            break;
        };
        pending.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(nl_pos) = pending.find('\n') {
            let line = pending[..nl_pos].trim_end_matches('\r').to_string();
            pending.drain(..=nl_pos);

            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                let done_line = build_ollama_done_line(
                    req_model,
                    is_generate,
                    &last_finish_reason,
                    t0,
                    load_duration,
                    prompt_tokens,
                    completion_tokens,
                );
                let _ = write_chunk(writer, done_line.as_bytes()).await;
                sent_done = true;
                break;
            }

            let Ok(ev) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(u) = ev.get("usage") {
                if let Some(pt) = u.get("prompt_tokens").and_then(|v| v.as_u64()) {
                    prompt_tokens = pt;
                }
                if let Some(ct) = u.get("completion_tokens").and_then(|v| v.as_u64()) {
                    completion_tokens = ct;
                }
            }
            let Some(choice) = ev
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
            else {
                continue;
            };
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                last_finish_reason = fr.to_string();
            }
            let delta = choice.get("delta");
            let content = delta
                .and_then(|d| d.get("content"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let tool_calls = delta.and_then(|d| d.get("tool_calls")).filter(|v| !v.is_null());

            if !content.is_empty() || tool_calls.is_some() {
                let now = Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true);
                let ndjson = if is_generate {
                    json!({
                        "model": req_model,
                        "created_at": now,
                        "response": content,
                        "done": false,
                    })
                } else {
                    let mut msg = json!({ "role": "assistant", "content": content });
                    if let Some(tcs) = tool_calls {
                        msg["tool_calls"] = tcs.clone();
                    }
                    json!({
                        "model": req_model,
                        "created_at": now,
                        "message": msg,
                        "done": false,
                    })
                };
                let mut line_out = serde_json::to_string(&ndjson).unwrap_or_default();
                line_out.push('\n');
                if write_chunk(writer, line_out.as_bytes()).await.is_err() {
                    sent_done = true;
                    break;
                }
            }
        }
        if sent_done {
            break;
        }
    }

    if !sent_done {
        let done_line = build_ollama_done_line(
            req_model,
            is_generate,
            &last_finish_reason,
            t0,
            load_duration,
            prompt_tokens,
            completion_tokens,
        );
        let _ = write_chunk(writer, done_line.as_bytes()).await;
    }
    let _ = finish_chunked(writer).await;

    if ka_policy == KeepAlivePolicy::UnloadNow {
        let _ = state.supervisor.lock().await.stop_model(loaded_name).await;
    } else {
        touch_model(state, loaded_name).await;
    }
    Ok(false)
}

fn build_ollama_done_line(
    req_model: &str,
    is_generate: bool,
    finish_reason: &str,
    t0: Instant,
    load_duration: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
) -> String {
    let now = Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true);
    let val = if is_generate {
        json!({
            "model": req_model,
            "created_at": now,
            "response": "",
            "done": true,
            "done_reason": finish_reason,
            "total_duration": t0.elapsed().as_nanos() as u64,
            "load_duration": load_duration,
            "prompt_eval_count": prompt_tokens,
            "eval_count": completion_tokens,
        })
    } else {
        json!({
            "model": req_model,
            "created_at": now,
            "message": { "role": "assistant", "content": "" },
            "done": true,
            "done_reason": finish_reason,
            "total_duration": t0.elapsed().as_nanos() as u64,
            "load_duration": load_duration,
            "prompt_eval_count": prompt_tokens,
            "eval_count": completion_tokens,
        })
    };
    let mut s = serde_json::to_string(&val).unwrap_or_default();
    s.push('\n');
    s
}

async fn write_empty_cors_ok<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    keep_alive: bool,
) -> Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let header = format!(
        "HTTP/1.1 204 No Content\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS, HEAD\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With\r\n\
         Content-Length: 0\r\n\
         Connection: {conn}\r\n\r\n"
    );
    writer.write_all(header.as_bytes()).await?;
    writer.flush().await?;
    Ok(())
}

async fn write_head_response<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    reason: &str,
    content_type: &str,
    content_length: usize,
    keep_alive: bool,
) -> Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {content_length}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Connection: {conn}\r\n\r\n"
    );
    writer.write_all(header.as_bytes()).await?;
    writer.flush().await?;
    Ok(())
}

async fn write_raw_response<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) -> Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Connection: {conn}\r\n\r\n",
        body.len()
    );
    writer.write_all(header.as_bytes()).await?;
    writer.write_all(body).await?;
    writer.flush().await?;
    Ok(())
}

async fn write_json_response<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    reason: &str,
    body: &Value,
    keep_alive: bool,
) -> Result<()> {
    let bytes = serde_json::to_vec(body)?;
    write_raw_response(writer, status, reason, "application/json", &bytes, keep_alive).await
}

async fn write_openai_error<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    err_type: &str,
    message: &str,
    keep_alive: bool,
) -> Result<()> {
    let reason = status_reason(status);
    write_json_response(
        writer,
        status,
        reason,
        &json!({
            "error": {
                "message": message,
                "type": err_type,
                "param": Value::Null,
                "code": Value::Null,
            }
        }),
        keep_alive,
    )
    .await
}

async fn write_ollama_error<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    message: &str,
    keep_alive: bool,
) -> Result<()> {
    let reason = status_reason(status);
    write_json_response(writer, status, reason, &json!({ "error": message }), keep_alive).await
}

async fn write_chunked_headers<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    reason: &str,
    content_type: &str,
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Cache-Control: no-cache\r\n\
         Transfer-Encoding: chunked\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Connection: close\r\n\r\n"
    );
    writer.write_all(header.as_bytes()).await?;
    writer.flush().await?;
    Ok(())
}

async fn write_chunk<W: tokio::io::AsyncWrite + Unpin>(writer: &mut W, data: &[u8]) -> Result<()> {
    let prefix = format!("{:x}\r\n", data.len());
    writer.write_all(prefix.as_bytes()).await?;
    writer.write_all(data).await?;
    writer.write_all(b"\r\n").await?;
    writer.flush().await?;
    Ok(())
}

async fn finish_chunked<W: tokio::io::AsyncWrite + Unpin>(writer: &mut W) -> Result<()> {
    writer.write_all(b"0\r\n\r\n").await?;
    writer.flush().await?;
    Ok(())
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ollama_keep_alive_values() {
        assert_eq!(parse_keep_alive(None), KeepAlivePolicy::Default);
        assert_eq!(parse_keep_alive(Some(&json!(0))), KeepAlivePolicy::UnloadNow);
        assert_eq!(parse_keep_alive(Some(&json!("0"))), KeepAlivePolicy::UnloadNow);
        assert_eq!(parse_keep_alive(Some(&json!("0s"))), KeepAlivePolicy::UnloadNow);
        assert_eq!(parse_keep_alive(Some(&json!(-1))), KeepAlivePolicy::Forever);
        assert_eq!(parse_keep_alive(Some(&json!("-1m"))), KeepAlivePolicy::Forever);
        assert_eq!(
            parse_keep_alive(Some(&json!(300))),
            KeepAlivePolicy::Seconds(300)
        );
        assert_eq!(
            parse_keep_alive(Some(&json!("5m"))),
            KeepAlivePolicy::Seconds(300)
        );
        assert_eq!(
            parse_keep_alive(Some(&json!("1h30m"))),
            KeepAlivePolicy::Seconds(5400)
        );
        assert_eq!(KeepAlivePolicy::Forever.as_supervisor_override(), Some(0));
        assert_eq!(
            KeepAlivePolicy::Seconds(120).as_supervisor_override(),
            Some(120)
        );
        assert_eq!(KeepAlivePolicy::UnloadNow.as_supervisor_override(), None);
    }

    #[test]
    fn extracts_and_sorts_openai_embeddings() {
        let resp = json!({
            "object": "list",
            "data": [
                { "object": "embedding", "index": 1, "embedding": [0.3, 0.4] },
                { "object": "embedding", "index": 0, "embedding": [0.1, 0.2] }
            ],
            "usage": { "prompt_tokens": 7, "total_tokens": 7 }
        });
        let (embs, tokens) = extract_openai_embeddings(&resp);
        assert_eq!(tokens, 7);
        assert_eq!(embs.len(), 2);
        assert_eq!(embs[0], json!([0.1, 0.2]));
        assert_eq!(embs[1], json!([0.3, 0.4]));
    }

    #[tokio::test]
    async fn decodes_chunked_http_request() {
        let raw = b"POST /v1/embeddings?foo=1 HTTP/1.1\r\n\
                    Host: localhost:11434\r\n\
                    Transfer-Encoding: chunked\r\n\r\n\
                    5\r\nhello\r\n\
                    6\r\n world\r\n\
                    0\r\n\r\n";
        let mut reader = BufReader::new(&raw[..]);
        let mut sink = Vec::new();
        let req = read_http_request(&mut reader, &mut sink)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/embeddings");
        assert_eq!(req.body, b"hello world");
        assert!(req.keep_alive);
    }
}
