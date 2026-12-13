use crate::analyze::{analyze_hf_repo, filter_files};
use anyhow::{anyhow, bail, Context, Result};
use bf_common::format::CompatibilityVerdict;
use bf_common::hardware::{format_bytes, HardwareInfo};
use bf_common::store::{sanitize_dir_name, ModelProfile};
use chrono::Utc;
use futures_util::StreamExt;
use reqwest::header::{AUTHORIZATION, RANGE};
use reqwest::{Client, Proxy, Url};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::fs::{File, OpenOptions};
use tokio::io::{AsyncSeekExt, AsyncWriteExt, SeekFrom};
use tokio::sync::Semaphore;

const CHUNK_THRESHOLD_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CHUNKS_PER_FILE: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfFileEntry {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
    pub is_lfs: bool,
}

#[derive(Debug, Clone)]
pub struct ParsedRepoSpec {
    pub repo_id: String,
    pub revision: String,
    pub filter: Option<String>,
}

#[derive(Debug, Clone)]
pub struct HfDownloadOptions {
    pub endpoint: Option<String>,
    pub proxy: Option<String>,
    pub connections_per_file: usize,
    pub max_concurrent_files: usize,
    pub force: bool,
    pub target_name: Option<String>,
}

impl Default for HfDownloadOptions {
    fn default() -> Self {
        Self {
            endpoint: None,
            proxy: None,
            connections_per_file: 8,
            max_concurrent_files: 4,
            force: false,
            target_name: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PullProgress {
    pub model_name: String,
    pub dest_dir: PathBuf,
    pub files_downloaded: usize,
    pub total_bytes: u64,
}

/// Parse `org/repo[@revision][:filter]` (supporting hfdownloader's `:q4_k_m` syntax).
pub fn parse_repo_spec(spec: &str) -> Result<ParsedRepoSpec> {
    let trimmed = spec.trim();
    let trimmed = trimmed
        .strip_prefix("hf://")
        .or_else(|| trimmed.strip_prefix("https://huggingface.co/"))
        .or_else(|| trimmed.strip_prefix("http://huggingface.co/"))
        .unwrap_or(trimmed)
        .trim_end_matches('/');

    let (without_filter, filter) = match trimmed.split_once(':') {
        Some((left, right)) if !right.is_empty() => (left, Some(right.to_string())),
        _ => (trimmed, None),
    };

    let (repo_id, revision) = match without_filter.split_once('@') {
        Some((r, rev)) if !rev.is_empty() => (r.to_string(), rev.to_string()),
        _ => (without_filter.to_string(), "main".to_string()),
    };

    if revision.contains("..")
        || revision.contains('?')
        || revision.contains('#')
        || revision.starts_with('/')
        || revision.contains('\\')
    {
        bail!("unsafe characters in revision '{revision}'");
    }

    let parts: Vec<&str> = repo_id.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        bail!("invalid Hugging Face repo spec '{spec}' (expected owner/repo[@rev][:filter])");
    }
    if !is_safe_segment(parts[0]) || !is_safe_segment(parts[1]) {
        bail!("unsafe characters in repo id '{repo_id}'");
    }

    Ok(ParsedRepoSpec {
        repo_id,
        revision,
        filter,
    })
}

fn is_safe_segment(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub fn resolve_hf_token() -> Option<String> {
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(v) = std::env::var(var) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    let token_path = std::env::var_os("HF_TOKEN_PATH")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("token"))
        })
        .or_else(|| dirs::home_dir().map(|h| h.join(".cache/huggingface/token")));

    token_path
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn build_http_client(proxy: Option<&str>) -> Result<Client> {
    // Disable automatic cross-host redirects so Authorization headers never leak to CDN storage hosts.
    let mut builder = Client::builder()
        .user_agent("blackfold-service/0.1 (hfdownloader-compat)")
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(30))
        .read_timeout(std::time::Duration::from_secs(60));

    if let Some(p) = proxy {
        builder = builder.proxy(Proxy::all(p).with_context(|| format!("invalid proxy '{p}'"))?);
    }
    builder.build().context("building HTTP client")
}

#[derive(Deserialize)]
struct HfTreeItem {
    #[serde(rename = "type")]
    item_type: String,
    path: String,
    size: Option<u64>,
    lfs: Option<HfLfsMeta>,
}

#[derive(Deserialize)]
struct HfLfsMeta {
    oid: String,
    size: u64,
}

pub async fn fetch_hf_tree(
    client: &Client,
    endpoint: &str,
    repo_id: &str,
    revision: &str,
    token: Option<&str>,
) -> Result<Vec<HfFileEntry>> {
    let url = format!("{endpoint}/api/models/{repo_id}/tree/{revision}?recursive=true");
    let resp = send_following_safe_redirects(client, &url, endpoint, token, None).await?;
    let status = resp.status();
    if status.as_u16() == 401 || status.as_u16() == 403 {
        bail!(
            "access denied for {repo_id} (HTTP {status}); if gated or private, set HF_TOKEN or run `hf auth login`"
        );
    }
    if !status.is_success() {
        bail!("HF tree API failed for {repo_id}@{revision}: HTTP {status}");
    }
    let items: Vec<HfTreeItem> = resp.json().await.context("parsing HF tree JSON")?;
    let mut files = Vec::new();
    for item in items {
        if item.item_type != "file" {
            continue;
        }
        validate_rel_path(&item.path)?;
        let (size, sha256, is_lfs) = if let Some(lfs) = item.lfs {
            (lfs.size, Some(lfs.oid), true)
        } else {
            (item.size.unwrap_or(0), None, false)
        };
        files.push(HfFileEntry {
            path: item.path,
            size,
            sha256,
            is_lfs,
        });
    }
    Ok(files)
}

pub async fn fetch_hf_file_text(
    client: &Client,
    endpoint: &str,
    repo_id: &str,
    revision: &str,
    rel_path: &str,
    token: Option<&str>,
) -> Result<String> {
    let url = format!("{endpoint}/{repo_id}/resolve/{revision}/{rel_path}");
    let resp = send_following_safe_redirects(client, &url, endpoint, token, None).await?;
    if !resp.status().is_success() {
        bail!("HTTP {} fetching {}", resp.status(), rel_path);
    }
    let bytes = resp.bytes().await?;
    if bytes.len() > 2 * 1024 * 1024 {
        bail!("metadata file {} exceeds 2 MiB safety cap", rel_path);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Follow up to 8 HTTP redirects, sending `Authorization: Bearer` ONLY on an exact
/// (scheme, host, port) origin match with HTTPS (or explicit localhost/127.0.0.1 for local mirrors).
pub async fn send_following_safe_redirects(
    client: &Client,
    initial_url: &str,
    hub_endpoint: &str,
    token: Option<&str>,
    range_header: Option<&str>,
) -> Result<reqwest::Response> {
    let hub_origin = Url::parse(hub_endpoint).ok().map(|u| {
        (
            u.scheme().to_string(),
            u.host_str().map(String::from),
            u.port_or_known_default(),
        )
    });

    let mut current = Url::parse(initial_url).with_context(|| format!("invalid URL {initial_url}"))?;
    for _ in 0..8 {
        let mut req = client.get(current.clone());
        if let Some(tok) = token {
            let cur_origin = (
                current.scheme().to_string(),
                current.host_str().map(String::from),
                current.port_or_known_default(),
            );
            let is_secure_or_local = current.scheme() == "https"
                || matches!(current.host_str(), Some("127.0.0.1" | "localhost" | "::1"));
            if is_secure_or_local && hub_origin.as_ref() == Some(&cur_origin) {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
        }
        if let Some(range) = range_header {
            req = req.header(RANGE, range);
        }
        let resp = req.send().await.with_context(|| format!("GET {}", current))?;
        if resp.status().is_redirection() {
            let loc = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| anyhow!("redirect missing Location header"))?;
            current = current.join(loc).context("resolving redirect URL")?;
            continue;
        }
        return Ok(resp);
    }
    bail!("too many redirects fetching {initial_url}");
}

/// Download a Hugging Face repository into `models_dir/<sanitized_name>/` with hardware pre-check,
/// parallel ranged chunks, resume, and SHA-256 verification.
pub async fn download_hf_repo(
    spec: &str,
    models_dir: &Path,
    hw: &HardwareInfo,
    opts: &HfDownloadOptions,
) -> Result<PullProgress> {
    let analysis = analyze_hf_repo(spec, opts.endpoint.as_deref(), opts.proxy.as_deref(), hw).await?;

    // Hardware compatibility guard (prevents pulling broken/incompatible weights for Mac!)
    if analysis.inspection.verdict == CompatibilityVerdict::Incompatible && !opts.force {
        let notes = analysis.inspection.notes.join(" ");
        bail!(
            "refusing incompatible download for {} on {} ({}): {} (pass --force to override)",
            analysis.repo_id,
            hw.cpu_brand,
            analysis.inspection.format,
            notes
        );
    }

    // Select files to download
    let mut selected = if let Some(ref f) = analysis.filter {
        let matched = filter_files(&analysis.files, f);
        if matched.is_empty() {
            bail!("no files in {} matched filter ':{}'", analysis.repo_id, f);
        }
        matched
    } else if analysis.gguf_variants.len() > 1 {
        // Auto-pick the recommended GGUF variant instead of downloading 20 duplicate quants!
        if let Some(rec) = analysis
            .gguf_variants
            .iter()
            .find(|v| v.recommended)
            .or_else(|| analysis.gguf_variants.first())
        {
            eprintln!(
                "Multiple GGUF quantizations found; auto-selecting recommended {} ({}, fits {}). Use `repo:QUANT` to pick another.",
                rec.quant,
                format_bytes(rec.total_bytes),
                hw.cpu_brand
            );
            analysis
                .files
                .iter()
                .filter(|f| {
                    rec.files.contains(&f.path)
                        || (!f.path.to_lowercase().ends_with(".gguf") && f.size < 64 * 1024 * 1024)
                })
                .cloned()
                .collect()
        } else {
            analysis.files.clone()
        }
    } else {
        analysis.files.clone()
    };

    if selected.is_empty() {
        bail!("no downloadable files found in {}", analysis.repo_id);
    }

    let model_name = opts.target_name.clone().unwrap_or_else(|| {
        if let Some(ref f) = analysis.filter {
            format!("{}:{}", analysis.repo_id, f)
        } else {
            analysis.repo_id.clone()
        }
    });
    let dest_dir = models_dir.join(sanitize_dir_name(&model_name));
    std::fs::create_dir_all(&dest_dir)
        .with_context(|| format!("creating {}", dest_dir.display()))?;

    let token = resolve_hf_token();
    let client = Arc::new(build_http_client(opts.proxy.as_deref())?);
    let file_sem = Arc::new(Semaphore::new(opts.max_concurrent_files.clamp(1, 8)));
    let conns = opts.connections_per_file.clamp(1, MAX_CHUNKS_PER_FILE);
    let total_bytes: u64 = selected
        .iter()
        .fold(0u64, |acc, f| acc.saturating_add(f.size));
    let downloaded_bytes = Arc::new(AtomicU64::new(0));

    selected.sort_by_key(|f| f.size);
    let mut handles = Vec::with_capacity(selected.len());
    for entry in selected.clone() {
        let sem = file_sem.clone();
        let client = client.clone();
        let ep = analysis.endpoint.clone();
        let repo = analysis.repo_id.clone();
        let rev = analysis.revision.clone();
        let tok = token.clone();
        let dest = dest_dir.clone();
        let progress_counter = downloaded_bytes.clone();

        handles.push(tokio::spawn(async move {
            let _permit = sem.acquire_owned().await?;
            download_single_file(
                &client,
                &ep,
                &repo,
                &rev,
                &entry,
                &dest,
                tok.as_deref(),
                conns,
                &progress_counter,
            )
            .await
        }));
    }

    for h in handles {
        h.await.context("download worker panicked")??;
    }

    // Write profile.toml so `blackfold ls` / `run` recognizes this model cleanly
    let primary_gguf = selected
        .iter()
        .filter(|f| f.path.to_lowercase().ends_with(".gguf"))
        .max_by_key(|f| f.size)
        .map(|f| f.path.clone());

    let profile = ModelProfile {
        name: model_name.clone(),
        source: Some(format!("hf://{}@{}", analysis.repo_id, analysis.revision)),
        entrypoint: primary_gguf,
        context_length: analysis.inspection.context_length,
        created_at: Some(Utc::now()),
        ..Default::default()
    };
    let profile_text = toml::to_string_pretty(&profile)?;
    bf_common::config::write_atomic_private(&dest_dir.join("profile.toml"), profile_text.as_bytes())?;

    Ok(PullProgress {
        model_name,
        dest_dir,
        files_downloaded: selected.len(),
        total_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
async fn download_single_file(
    client: &Client,
    endpoint: &str,
    repo_id: &str,
    revision: &str,
    entry: &HfFileEntry,
    dest_root: &Path,
    token: Option<&str>,
    connections: usize,
    progress_counter: &Arc<AtomicU64>,
) -> Result<()> {
    validate_rel_path(&entry.path)?;
    let target_path = dest_root.join(&entry.path);
    if let Some(parent) = target_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    // Skip if already present and verified
    if target_path.is_file() {
        let meta = tokio::fs::metadata(&target_path).await?;
        if meta.len() == entry.size {
            if let Some(ref expected_sha) = entry.sha256 {
                if verify_file_sha256(&target_path, expected_sha).await? {
                    progress_counter.fetch_add(entry.size, Ordering::Relaxed);
                    return Ok(());
                }
            } else {
                progress_counter.fetch_add(entry.size, Ordering::Relaxed);
                return Ok(());
            }
        }
    }

    let url = format!("{endpoint}/{repo_id}/resolve/{revision}/{}", entry.path);
    let path_hash = hex::encode(Sha256::digest(entry.path.as_bytes()));
    let part_path = dest_root.join(format!(".bfpart-{}", &path_hash[..24]));

    if entry.size >= CHUNK_THRESHOLD_BYTES && connections > 1 {
        download_ranged_parallel(
            client,
            &url,
            endpoint,
            token,
            entry.size,
            &part_path,
            connections,
            progress_counter,
        )
        .await?;
    } else {
        download_streaming_resume(
            client,
            &url,
            endpoint,
            token,
            entry.size,
            &part_path,
            progress_counter,
        )
        .await?;
    }

    // Verify exact size on all files (catches truncated non-LFS transfers too)
    let actual_len = tokio::fs::metadata(&part_path).await?.len();
    if entry.size > 0 && actual_len != entry.size {
        let _ = tokio::fs::remove_file(&part_path).await;
        bail!(
            "downloaded size mismatch for {} (expected {} bytes, got {})",
            entry.path,
            entry.size,
            actual_len
        );
    }

    if let Some(ref expected_sha) = entry.sha256 {
        if !verify_file_sha256(&part_path, expected_sha).await? {
            let _ = tokio::fs::remove_file(&part_path).await;
            bail!(
                "SHA-256 verification failed for {} (expected {})",
                entry.path,
                expected_sha
            );
        }
    }

    tokio::fs::rename(&part_path, &target_path)
        .await
        .with_context(|| format!("committing {}", target_path.display()))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn download_ranged_parallel(
    client: &Client,
    url: &str,
    endpoint: &str,
    token: Option<&str>,
    total_size: u64,
    part_path: &Path,
    connections: usize,
    progress_counter: &Arc<AtomicU64>,
) -> Result<()> {
    // Probe whether server honors HTTP Range (206 Partial Content)
    let probe = send_following_safe_redirects(client, url, endpoint, token, Some("bytes=0-0")).await?;
    if probe.status().as_u16() != 206 {
        drop(probe);
        return download_streaming_resume(
            client,
            url,
            endpoint,
            token,
            total_size,
            part_path,
            progress_counter,
        )
        .await;
    }
    drop(probe);

    // Pre-allocate destination file
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(part_path)
        .await?;
    file.set_len(total_size).await?;
    drop(file);

    let num_chunks = connections.clamp(2, MAX_CHUNKS_PER_FILE);
    let chunk_size = total_size.div_ceil(num_chunks as u64);
    let mut handles = Vec::new();

    for idx in 0..num_chunks {
        let start = (idx as u64) * chunk_size;
        if start >= total_size {
            break;
        }
        let end = ((start + chunk_size).min(total_size)) - 1;
        let client = client.clone();
        let url = url.to_string();
        let endpoint = endpoint.to_string();
        let tok = token.map(String::from);
        let path = part_path.to_path_buf();
        let counter = progress_counter.clone();

        handles.push(tokio::spawn(async move {
            let mut last_err = None;
            for attempt in 0..3 {
                let range = format!("bytes={start}-{end}");
                let expected_chunk_len = (end - start) + 1;
                match fetch_chunk_into_file(
                    &client,
                    &url,
                    &endpoint,
                    tok.as_deref(),
                    &range,
                    start,
                    expected_chunk_len,
                    &path,
                    &counter,
                )
                .await
                {
                    Ok(()) => return Ok::<(), anyhow::Error>(()),
                    Err(e) => {
                        last_err = Some(e);
                        tokio::time::sleep(std::time::Duration::from_millis(400 * (attempt + 1))).await;
                    }
                }
            }
            Err(last_err.unwrap_or_else(|| anyhow!("chunk download failed")))
        }));
    }

    for h in handles {
        h.await.context("range chunk task panicked")??;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn fetch_chunk_into_file(
    client: &Client,
    url: &str,
    endpoint: &str,
    token: Option<&str>,
    range: &str,
    offset: u64,
    expected_len: u64,
    path: &Path,
    progress_counter: &Arc<AtomicU64>,
) -> Result<()> {
    let resp = send_following_safe_redirects(client, url, endpoint, token, Some(range)).await?;
    if resp.status().as_u16() != 206 {
        bail!("expected HTTP 206 for {range}, got {}", resp.status());
    }
    let mut f = OpenOptions::new().write(true).open(path).await?;
    f.seek(SeekFrom::Start(offset)).await?;
    let mut stream = resp.bytes_stream();
    let mut written = 0u64;
    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        written = written.saturating_add(bytes.len() as u64);
        if written > expected_len {
            bail!("HTTP 206 chunk overflowed expected {expected_len} bytes for {range}");
        }
        f.write_all(&bytes).await?;
        progress_counter.fetch_add(bytes.len() as u64, Ordering::Relaxed);
    }
    if written != expected_len {
        bail!("short HTTP 206 chunk for {range}: expected {expected_len}, got {written}");
    }
    f.flush().await?;
    Ok(())
}

async fn download_streaming_resume(
    client: &Client,
    url: &str,
    endpoint: &str,
    token: Option<&str>,
    expected_size: u64,
    part_path: &Path,
    progress_counter: &Arc<AtomicU64>,
) -> Result<()> {
    let existing = tokio::fs::metadata(part_path).await.map(|m| m.len()).unwrap_or(0);
    let range = if existing > 0 && existing < expected_size {
        Some(format!("bytes={existing}-"))
    } else {
        None
    };

    let resp = send_following_safe_redirects(client, url, endpoint, token, range.as_deref()).await?;
    if !resp.status().is_success() {
        bail!("HTTP {} downloading {}", resp.status(), url);
    }

    let append = resp.status().as_u16() == 206
        && existing > 0
        && resp
            .headers()
            .get(reqwest::header::CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .map(|cr| cr.starts_with(&format!("bytes {existing}-")))
            .unwrap_or(false);
    let mut f = if append {
        progress_counter.fetch_add(existing, Ordering::Relaxed);
        OpenOptions::new().append(true).open(part_path).await?
    } else {
        File::create(part_path).await?
    };

    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        f.write_all(&bytes).await?;
        progress_counter.fetch_add(bytes.len() as u64, Ordering::Relaxed);
    }
    f.flush().await?;
    Ok(())
}

pub async fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<bool> {
    let path = path.to_path_buf();
    let expected = expected_hex.trim().to_ascii_lowercase();
    tokio::task::spawn_blocking(move || -> Result<bool> {
        let mut f = std::fs::File::open(&path)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = std::io::Read::read(&mut f, &mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let actual = hex::encode(hasher.finalize());
        Ok(actual == expected)
    })
    .await?
}

pub fn validate_rel_path(rel: &str) -> Result<()> {
    if rel.is_empty() || rel.starts_with('/') || rel.starts_with('\\') {
        bail!("unsafe absolute path '{rel}'");
    }
    let lower = rel.to_ascii_lowercase();
    if lower == "profile.toml" || lower.ends_with(".bfpart") {
        bail!("refusing reserved local control file '{rel}' from remote repository");
    }
    let p = Path::new(rel);
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                if s.eq_ignore_ascii_case(".git") {
                    bail!("refusing .git path component in remote repository: '{rel}'");
                }
            }
            _ => bail!("unsafe path traversal component in '{rel}'"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_specs_with_revision_and_quant_filter() {
        let p = parse_repo_spec("TheBloke/Mistral-7B-GGUF:q4_k_m").unwrap();
        assert_eq!(p.repo_id, "TheBloke/Mistral-7B-GGUF");
        assert_eq!(p.revision, "main");
        assert_eq!(p.filter.as_deref(), Some("q4_k_m"));

        let p2 = parse_repo_spec("hf://mlx-community/Qwen2.5-0.5B-Instruct-4bit@abc123").unwrap();
        assert_eq!(p2.repo_id, "mlx-community/Qwen2.5-0.5B-Instruct-4bit");
        assert_eq!(p2.revision, "abc123");
        assert!(p2.filter.is_none());
    }

    #[test]
    fn rejects_traversal_paths() {
        assert!(validate_rel_path("../etc/passwd").is_err());
        assert!(validate_rel_path("/etc/passwd").is_err());
        assert!(validate_rel_path("subdir/model.gguf").is_ok());
    }
}
