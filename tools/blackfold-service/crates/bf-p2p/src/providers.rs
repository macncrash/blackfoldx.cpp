//! Opt-in PirateFace (`pf://` / `pirateface.co`) and OpenFace (`of://` / `openface.co`)
//! decentralized model download & zero-copy BEP-52 seeding providers.

use crate::metainfo::{MagnetUri, TorrentMetainfo};
use crate::session::{download_from_peers_or_webseed, OPENFACE_TRACKER, PIRATEFACE_TRACKER};
use anyhow::{bail, Context, Result};
use bf_common::config::write_atomic_private;
use bf_common::format::{inspect_local_path, CompatibilityVerdict};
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
            let client = reqwest::Client::builder()
                .user_agent("blackfold-service/0.1")
                .timeout(std::time::Duration::from_secs(30))
                .build()?;
            let resp = client.get(s).send().await?;
            if !resp.status().is_success() {
                bail!("HTTP {} fetching torrent {}", resp.status(), s);
            }
            if resp.content_length().map(|l| l > MAX_TORRENT_META_BYTES as u64).unwrap_or(false) {
                bail!("torrent file exceeds 32 MiB cap");
            }
            let b = resp.bytes().await?;
            if b.len() > MAX_TORRENT_META_BYTES {
                bail!("torrent file exceeds 32 MiB cap");
            }
            b.to_vec()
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
        bail!(
            "magnet URI parsed (v2={:?}, v1={:?}, trackers={}), but downloading from a bare magnet requires a `.torrent` file or `of://org/repo` / `pf://org/repo`",
            mag.infohash_v2,
            mag.infohash_v1,
            mag.trackers.len()
        );
    }

    // 3. OpenFace (`of://org/repo` or `openface://org/repo`)
    if let Some(repo) = s.strip_prefix("of://").or_else(|| s.strip_prefix("openface://")) {
        validate_repo_id(repo)?;
        return pull_via_hub_provider(
            repo,
            "openface",
            "OPENFACE_ENDPOINT",
            "https://openface.co",
            OPENFACE_TRACKER,
            &["torrents/{repo}.torrent", "api/models/{repo}/torrent"],
            models_dir,
            hw,
            opts,
        )
        .await;
    }

    // 4. PirateFace (`pf://org/repo` or `pirateface://org/repo`)
    if let Some(repo) = s.strip_prefix("pf://").or_else(|| s.strip_prefix("pirateface://")) {
        validate_repo_id(repo)?;
        return pull_via_hub_provider(
            repo,
            "pirateface",
            "PIRATEFACE_ENDPOINT",
            "https://pirateface.co",
            PIRATEFACE_TRACKER,
            &["torrents/{repo}.torrent"],
            models_dir,
            hw,
            opts,
        )
        .await;
    }

    bail!("unrecognized P2P source '{spec}'");
}

#[allow(clippy::too_many_arguments)]
async fn pull_via_hub_provider(
    repo: &str,
    provider_name: &str,
    endpoint_env: &str,
    default_endpoint: &str,
    tracker_url: &str,
    path_templates: &[&str],
    models_dir: &Path,
    hw: &HardwareInfo,
    opts: &P2pPullOptions,
) -> Result<P2pPullResult> {
    let client = reqwest::Client::builder()
        .user_agent(format!("blackfold-service/0.1 ({provider_name} BEP-52)"))
        .timeout(std::time::Duration::from_secs(15))
        .build()?;

    let base = std::env::var(endpoint_env)
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_endpoint.to_string());
    let base = base.trim_end_matches('/');

    for tmpl in path_templates {
        let rel = tmpl.replace("{repo}", repo);
        let url = format!("{base}/{rel}");
        let Ok(resp) = client.get(&url).send().await else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        let Ok(bytes) = resp.bytes().await else {
            continue;
        };
        if bytes.len() > MAX_TORRENT_META_BYTES {
            continue;
        }
        let Ok(mut meta) = TorrentMetainfo::from_bytes(&bytes) else {
            continue;
        };
        if !meta.trackers.iter().any(|t| t == tracker_url) {
            meta.trackers.push(tracker_url.to_string());
        }
        let hf_ws = format!("https://huggingface.co/{repo}/resolve/main/");
        if !meta.web_seeds.contains(&hf_ws) {
            meta.web_seeds.push(hf_ws);
        }
        let model_name = opts
            .target_name
            .clone()
            .unwrap_or_else(|| repo.to_string());
        let dest_dir = models_dir.join(sanitize_dir_name(&model_name));
        match download_from_peers_or_webseed(&meta, &dest_dir, &[]).await {
            Ok(total) => {
                check_downloaded_compatibility(&dest_dir, &model_name, hw, opts.force)?;
                write_p2p_profile(&dest_dir, &model_name, &format!("{provider_name}://{repo}"))?;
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

    if !opts.hf_fallback {
        bail!("{provider_name} swarm download failed for '{repo}' and HF fallback is disabled");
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

fn validate_repo_id(repo: &str) -> Result<()> {
    let base = repo.split(':').next().unwrap_or(repo);
    let parts: Vec<&str> = base.split('/').collect();
    if parts.len() != 2
        || parts.iter().any(|p| {
            p.is_empty()
                || *p == "."
                || *p == ".."
                || !p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        })
    {
        bail!("invalid repository id '{repo}'");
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
