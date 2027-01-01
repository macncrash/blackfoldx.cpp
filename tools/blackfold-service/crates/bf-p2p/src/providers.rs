//! Opt-in PirateFace (`pf://` / `pirateface.co`) and OpenFace (`of://` / `openface.co`)
//! decentralized model download & zero-copy BEP-52 seeding providers.

use crate::metainfo::{MagnetUri, TorrentMetainfo};
use crate::session::{download_from_peers_or_webseed, OPENFACE_TRACKER, PIRATEFACE_TRACKER};
use anyhow::{bail, Context, Result};
use bf_common::config::write_atomic_private;
use bf_common::format::{inspect_local_path, CompatibilityVerdict, ModelFormat};
use bf_common::hardware::HardwareInfo;
use bf_common::store::{sanitize_dir_name, ModelProfile};
use bf_download::{download_hf_repo, HfDownloadOptions};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const MAX_TORRENT_META_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct P2pPullOptions {
    pub hf_fallback: bool,
    pub force: bool,
    pub target_name: Option<String>,
    pub proxy: Option<String>,
}

impl Default for P2pPullOptions {
    fn default() -> Self {
        Self {
            hf_fallback: true,
            force: false,
            target_name: None,
            proxy: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct P2pPullResult {
    pub model_name: String,
    pub dest_dir: PathBuf,
    pub protocol: String,
    pub total_bytes: u64,
    pub infohash_v2: Option<String>,
}

pub fn is_p2p_source(spec: &str) -> bool {
    let s = spec.trim();
    s.starts_with("pf://")
        || s.starts_with("pirateface://")
        || s.starts_with("of://")
        || s.starts_with("openface://")
        || s.starts_with("magnet:?")
        || s.ends_with(".torrent")
}

/// Download a model via PirateFace (`pf://`), OpenFace (`of://`), local `.torrent`, or `magnet:?`.
/// Falls back to verified Hugging Face parallel download when `opts.hf_fallback` is true and no
/// live swarm torrent succeeds.
pub async fn pull_p2p_source(
    spec: &str,
    models_dir: &Path,
    hw: &HardwareInfo,
    opts: &P2pPullOptions,
) -> Result<P2pPullResult> {
    let s = spec.trim();

    // 1. Direct `.torrent` file (local path or HTTPS URL)
    if s.ends_with(".torrent") {
        let bytes = if s.starts_with("https://") {
            let client = build_meta_http_client("blackfold-service/0.1", opts.proxy.as_deref())?;
            fetch_torrent_bytes(&client, s).await?
        } else if s.starts_with("http://") {
            bail!("refusing insecure http:// torrent URL (use https:// or local .torrent file)");
        } else {
            std::fs::read(s).with_context(|| format!("reading torrent file {s}"))?
        };
        let meta = TorrentMetainfo::from_bytes(&bytes)?;
        let model_name = opts
            .target_name
            .clone()
            .unwrap_or_else(|| meta.name.clone());
        let dest_dir = models_dir.join(sanitize_dir_name(&model_name));
        let total = download_from_peers_or_webseed(&meta, &dest_dir, &[]).await?;
        check_downloaded_compatibility(&dest_dir, &model_name, hw, opts.force)?;
        write_p2p_profile(&dest_dir, &model_name, s)?;
        return Ok(P2pPullResult {
            model_name,
            dest_dir,
            protocol: "bep52-torrent".into(),
            total_bytes: total,
            infohash_v2: Some(meta.infohash_v2_hex()),
        });
    }

    // 2. Magnet URI
    if s.starts_with("magnet:?") {
        let mag = MagnetUri::parse(s)?;
        // If PirateFace hosts the .torrent for this infohash, resolve it automatically
        let base = std::env::var("PIRATEFACE_ENDPOINT")
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "https://pirateface.co".to_string());
        let base = base.trim_end_matches('/');
        let client = build_meta_http_client("blackfold-service/0.1 (pirateface BEP-52)", opts.proxy.as_deref())?;
        for ih in mag.infohash_v1.iter().chain(mag.infohash_v2.iter()) {
            let url = format!("{base}/api/torrents/{ih}.torrent");
            if let Ok(bytes) = fetch_torrent_bytes(&client, &url).await {
                if let Ok(mut meta) = TorrentMetainfo::from_bytes(&bytes) {
                    for tr in &mag.trackers {
                        if !meta.trackers.contains(tr) {
                            meta.trackers.push(tr.clone());
                        }
                    }
                    for ws in &mag.web_seeds {
                        if !meta.web_seeds.contains(ws) {
                            meta.web_seeds.push(ws.clone());
                        }
                    }
                    let model_name = opts
                        .target_name
                        .clone()
                        .or_else(|| mag.display_name.clone())
                        .unwrap_or_else(|| meta.name.clone());
                    let dest_dir = models_dir.join(sanitize_dir_name(&model_name));
                    let total = download_from_peers_or_webseed(&meta, &dest_dir, &[]).await?;
                    check_downloaded_compatibility(&dest_dir, &model_name, hw, opts.force)?;
                    write_p2p_profile(&dest_dir, &model_name, s)?;
                    return Ok(P2pPullResult {
                        model_name,
                        dest_dir,
                        protocol: "bep52-magnet".into(),
                        total_bytes: total,
                        infohash_v2: Some(meta.infohash_v2_hex()),
                    });
                }
            }
        }
        bail!(
            "magnet URI parsed (v2={:?}, v1={:?}, trackers={}), but downloading from a bare magnet requires a `.torrent` file or `pf://org/repo` / `of://org/repo`",
            mag.infohash_v2,
            mag.infohash_v1,
            mag.trackers.len()
        );
    }

    // 3. OpenFace (`of://org/repo` or `openface://org/repo`)
    if let Some(repo) = s.strip_prefix("of://").or_else(|| s.strip_prefix("openface://")) {
        let repo = repo.trim_matches('/');
        validate_repo_or_infohash(repo)?;
        return pull_via_hub_provider(
            repo,
            "openface",
            "OPENFACE_ENDPOINT",
            "https://openface.co",
            OPENFACE_TRACKER,
            &["api/models/{repo}/torrent", "torrents/{repo}.torrent"],
            models_dir,
            hw,
            opts,
        )
        .await;
    }

    // 4. PirateFace (`pf://org/repo`, `pf://org/repo:spec`, or `pf://<infohash>`)
    if let Some(repo) = s.strip_prefix("pf://").or_else(|| s.strip_prefix("pirateface://")) {
        let repo = repo.trim_matches('/');
        validate_repo_or_infohash(repo)?;
        return pull_via_hub_provider(
            repo,
            "pirateface",
            "PIRATEFACE_ENDPOINT",
            "https://pirateface.co",
            PIRATEFACE_TRACKER,
            &[],
            models_dir,
            hw,
            opts,
        )
        .await;
    }

    bail!("unrecognized P2P source '{spec}'");
}

fn build_meta_http_client(ua: &str, proxy: Option<&str>) -> Result<reqwest::Client> {
    let mut b = reqwest::Client::builder()
        .user_agent(ua)
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(30));
    if let Some(p) = proxy.filter(|s| !s.is_empty()) {
        b = b.proxy(reqwest::Proxy::all(p)?);
    }
    Ok(b.build()?)
}

async fn fetch_torrent_bytes(client: &reqwest::Client, url: &str) -> Result<Vec<u8>> {
    let resp = client.get(url).send().await?;
    if !resp.status().is_success() {
        bail!("HTTP {} fetching torrent {}", resp.status(), url);
    }
    if resp
        .content_length()
        .map(|l| l > MAX_TORRENT_META_BYTES as u64)
        .unwrap_or(false)
    {
        bail!("torrent file exceeds 32 MiB cap");
    }
    let b = resp.bytes().await?;
    if b.len() > MAX_TORRENT_META_BYTES {
        bail!("torrent file exceeds 32 MiB cap");
    }
    Ok(b.to_vec())
}

#[derive(Debug, Deserialize)]
struct PirateFacePack {
    #[serde(default)]
    spec: Option<String>,
    #[serde(default)]
    infohash: Option<String>,
    #[serde(default)]
    torrent: Option<String>,
    #[serde(default)]
    seeders: u64,
}

#[derive(Debug, Deserialize)]
struct PirateFaceTorrentLookup {
    #[serde(default)]
    infohash: Option<String>,
    #[serde(default)]
    torrent: Option<String>,
    #[serde(default, rename = "servedSpec")]
    served_spec: Option<String>,
    #[serde(default)]
    packs: Vec<PirateFacePack>,
}

/// Resolve PirateFace `.torrent` URL(s) from the `/api/torrents?repo={repo}` JSON response.
/// Prefers an exact `spec_hint` pack if provided, otherwise the top-level `"torrent"` / `"infohash"`
/// followed by packs ordered by `servedSpec` and descending `seeders`.
fn extract_hub_torrent_urls(
    base: &str,
    body: &str,
    spec_hint: Option<&str>,
) -> Vec<String> {
    let Ok(lookup) = serde_json::from_str::<PirateFaceTorrentLookup>(body) else {
        return Vec::new();
    };
    let mut urls = Vec::new();
    let mut push_candidate = |torrent_path: Option<&str>, infohash: Option<&str>| {
        let resolved = if let Some(tp) = torrent_path.filter(|s| !s.is_empty()) {
            if tp.starts_with("https://") {
                Some(tp.to_string())
            } else if tp.starts_with('/') {
                Some(format!("{base}{tp}"))
            } else {
                Some(format!("{base}/{tp}"))
            }
        } else {
            infohash
                .filter(|ih| is_hex_infohash(ih))
                .map(|ih| format!("{base}/api/torrents/{ih}.torrent"))
        };
        if let Some(u) = resolved {
            if !urls.contains(&u) {
                urls.push(u);
            }
        }
    };

    // If caller specified `pf://org/repo:v1.1` (or quant tag), prioritize matching pack first.
    if let Some(hint) = spec_hint.filter(|s| !s.is_empty()) {
        for pack in &lookup.packs {
            if pack
                .spec
                .as_deref()
                .map(|sp| sp.eq_ignore_ascii_case(hint))
                .unwrap_or(false)
            {
                push_candidate(pack.torrent.as_deref(), pack.infohash.as_deref());
            }
        }
    }

    // Primary top-level endpoint (`/api/torrents/{infohash}.torrent`).
    push_candidate(lookup.torrent.as_deref(), lookup.infohash.as_deref());

    // Fallback packs sorted by servedSpec match then descending seeders.
    let mut packs: Vec<&PirateFacePack> = lookup.packs.iter().collect();
    let served = lookup.served_spec.as_deref();
    packs.sort_by(|a, b| {
        let a_served = a.spec.as_deref() == served;
        let b_served = b.spec.as_deref() == served;
        b_served
            .cmp(&a_served)
            .then_with(|| b.seeders.cmp(&a.seeders))
    });
    for pack in packs {
        push_candidate(pack.torrent.as_deref(), pack.infohash.as_deref());
    }

    urls
}

#[allow(clippy::too_many_arguments)]
async fn pull_via_hub_provider(
    raw_spec: &str,
    provider_name: &str,
    endpoint_env: &str,
    default_endpoint: &str,
    tracker_url: &str,
    fallback_path_templates: &[&str],
    models_dir: &Path,
    hw: &HardwareInfo,
    opts: &P2pPullOptions,
) -> Result<P2pPullResult> {
    let client = build_meta_http_client(
        &format!("blackfold-service/0.1 ({provider_name} BEP-52)"),
        opts.proxy.as_deref(),
    )?;

    let base = std::env::var(endpoint_env)
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_endpoint.to_string());
    let base = base.trim_end_matches('/');

    let (repo, spec_hint) = match raw_spec.split_once(':') {
        Some((r, q)) => (r, Some(q)),
        None => (raw_spec, None),
    };

    let mut candidate_urls: Vec<String> = Vec::new();

    // 1. Direct infohash (`pf://<40-or-64-hex>`) -> `/api/torrents/{infohash}.torrent`
    if is_hex_infohash(repo) {
        candidate_urls.push(format!("{base}/api/torrents/{repo}.torrent"));
    } else {
        // 2. PirateFace / OpenFace JSON torrent API: `GET /api/torrents?repo=author/model`
        let api_url = format!("{base}/api/torrents?repo={repo}");
        if let Ok(resp) = client.get(&api_url).send().await {
            if resp.status().is_success() {
                if let Ok(text) = resp.text().await {
                    for u in extract_hub_torrent_urls(base, &text, spec_hint) {
                        if !candidate_urls.contains(&u) {
                            candidate_urls.push(u);
                        }
                    }
                }
            }
        }

        // 3. Any provider-specific fallback path templates (e.g. OpenFace legacy routes)
        for tmpl in fallback_path_templates {
            let rel = tmpl.replace("{repo}", repo);
            let url = format!("{base}/{rel}");
            if !candidate_urls.contains(&url) {
                candidate_urls.push(url);
            }
        }
    }

    for url in &candidate_urls {
        let Ok(bytes) = fetch_torrent_bytes(&client, url).await else {
            continue;
        };
        let Ok(mut meta) = TorrentMetainfo::from_bytes(&bytes) else {
            continue;
        };
        if !meta.trackers.iter().any(|t| t == tracker_url) {
            meta.trackers.push(tracker_url.to_string());
        }
        if !is_hex_infohash(repo) {
            let hf_ws = format!("https://huggingface.co/{repo}/resolve/main/");
            if !meta.web_seeds.contains(&hf_ws) {
                meta.web_seeds.push(hf_ws);
            }
        }
        let model_name = opts.target_name.clone().unwrap_or_else(|| {
            if is_hex_infohash(repo) {
                meta.name.clone()
            } else {
                repo.to_string()
            }
        });
        let dest_dir = models_dir.join(sanitize_dir_name(&model_name));
        match download_from_peers_or_webseed(&meta, &dest_dir, &[]).await {
            Ok(total) => {
                check_downloaded_compatibility(&dest_dir, &model_name, hw, opts.force)?;
                write_p2p_profile(&dest_dir, &model_name, &format!("{provider_name}://{raw_spec}"))?;
                return Ok(P2pPullResult {
                    model_name,
                    dest_dir,
                    protocol: format!("{provider_name}-bep52"),
                    total_bytes: total,
                    infohash_v2: Some(meta.infohash_v2_hex()),
                });
            }
            Err(e) => {
                // Clean partial artifacts and continue to next candidate or HF fallback
                eprintln!("{provider_name} swarm download failed ({e}); trying fallback...");
                let _ = std::fs::remove_dir_all(&dest_dir);
            }
        }
    }

    if !opts.hf_fallback || is_hex_infohash(repo) {
        bail!(
            "{provider_name} swarm download failed for '{raw_spec}' (tried {} candidate torrent URL(s)) and HF fallback is unavailable",
            candidate_urls.len()
        );
    }

    eprintln!(
        "{provider_name} swarm unavailable for '{repo}'; falling back to SHA-256 verified Hugging Face download..."
    );
    let hf_opts = HfDownloadOptions {
        force: opts.force,
        proxy: opts.proxy.clone(),
        target_name: opts.target_name.clone(),
        ..Default::default()
    };
    let res = download_hf_repo(repo, models_dir, hw, &hf_opts).await?;
    Ok(P2pPullResult {
        model_name: res.model_name,
        dest_dir: res.dest_dir,
        protocol: format!("{provider_name}->hf-fallback"),
        total_bytes: res.total_bytes,
        infohash_v2: None,
    })
}

fn is_hex_infohash(s: &str) -> bool {
    (s.len() == 40 || s.len() == 64) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn validate_repo_or_infohash(spec: &str) -> Result<()> {
    let base = spec.split(':').next().unwrap_or(spec);
    if is_hex_infohash(base) {
        return Ok(());
    }
    let parts: Vec<&str> = base.split('/').collect();
    if parts.len() != 2
        || parts.iter().any(|p| {
            p.is_empty()
                || *p == "."
                || *p == ".."
                || !p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        })
    {
        bail!("invalid repository id or infohash '{spec}'");
    }
    Ok(())
}

fn check_downloaded_compatibility(
    dest_dir: &Path,
    model_name: &str,
    hw: &HardwareInfo,
    force: bool,
) -> Result<()> {
    let insp = inspect_local_path(dest_dir, hw);
    // Do NOT delete valid non-LLM checkpoints downloaded via PirateFace / .torrent (e.g. Whisper
    // CTranslate2 `model.bin`, ONNX, PyTorch audio/vision weights) when format is Unknown — only
    // refuse explicitly hardware-incompatible LLM formats or models exceeding total system RAM.
    if insp.format == ModelFormat::Unknown {
        if insp.estimated_ram_bytes <= hw.total_ram_bytes || force {
            eprintln!(
                "Note: '{}' uses an external/non-LLM weight format (not served directly by blackfoldd LLM workers); verified files kept at {}",
                model_name,
                dest_dir.display()
            );
            return Ok(());
        }
    }
    if insp.verdict == CompatibilityVerdict::Incompatible && !force {
        let _ = std::fs::remove_dir_all(dest_dir);
        bail!(
            "refusing incompatible P2P model '{}' on {} ({}): {} (pass --force to override)",
            model_name,
            hw.cpu_brand,
            insp.format,
            insp.notes.join(" ")
        );
    }
    Ok(())
}

fn write_p2p_profile(dest_dir: &Path, model_name: &str, source: &str) -> Result<()> {
    let profile = ModelProfile {
        name: model_name.to_string(),
        source: Some(source.to_string()),
        created_at: Some(Utc::now()),
        ..Default::default()
    };
    write_atomic_private(
        &dest_dir.join("profile.toml"),
        toml::to_string_pretty(&profile)?.as_bytes(),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_pirateface_api_torrent_and_pack_urls() {
        let sample = r#"{
            "repoId": "Systran/faster-whisper-base",
            "servedSpec": "v1.0",
            "infohash": "d8975cdfc007bf8a570c3d99e8e7c64ed10e5213",
            "torrent": "/api/torrents/d8975cdfc007bf8a570c3d99e8e7c64ed10e5213.torrent",
            "packs": [
                {
                    "spec": "v1.0",
                    "infohash": "d8975cdfc007bf8a570c3d99e8e7c64ed10e5213",
                    "torrent": "/api/torrents/d8975cdfc007bf8a570c3d99e8e7c64ed10e5213.torrent",
                    "seeders": 7
                },
                {
                    "spec": "v1.1",
                    "infohash": "26e302df9cea59842f459bbc40cbe7f942e9e15b",
                    "torrent": "/api/torrents/26e302df9cea59842f459bbc40cbe7f942e9e15b.torrent",
                    "seeders": 0
                }
            ]
        }"#;
        let urls = extract_hub_torrent_urls("https://pirateface.co", sample, None);
        assert_eq!(
            urls,
            vec![
                "https://pirateface.co/api/torrents/d8975cdfc007bf8a570c3d99e8e7c64ed10e5213.torrent",
                "https://pirateface.co/api/torrents/26e302df9cea59842f459bbc40cbe7f942e9e15b.torrent",
            ]
        );

        let v11_urls = extract_hub_torrent_urls("https://pirateface.co", sample, Some("v1.1"));
        assert_eq!(
            v11_urls[0],
            "https://pirateface.co/api/torrents/26e302df9cea59842f459bbc40cbe7f942e9e15b.torrent"
        );
    }

    #[test]
    fn validates_repo_and_direct_infohash_specs() {
        assert!(validate_repo_or_infohash("Systran/faster-whisper-base").is_ok());
        assert!(validate_repo_or_infohash("Systran/faster-whisper-base:v1.0").is_ok());
        assert!(validate_repo_or_infohash("d8975cdfc007bf8a570c3d99e8e7c64ed10e5213").is_ok());
        assert!(validate_repo_or_infohash("../etc/passwd").is_err());
    }
}
