//! Ollama -> Blackfold Migration Assistant.
//!
//! Discovers models stored in `~/.ollama/models` (or `$OLLAMA_MODELS`), validates OCI v2 digests
//! strictly (`^sha256:[0-9a-f]{64}$`), preserves weights + projectors/adapters + system prompts +
//! templates + params into the common Blackfold model store, refcounts shared blobs in Move mode,
//! performs post-copy SHA-256 verification + fsync, and strictly gates optional Ollama removal.

use anyhow::{anyhow, bail, Context, Result};
use bf_common::config::write_atomic_private;
use bf_common::format::{inspect_local_path, is_gguf_file, ModelFormat};
use bf_common::hardware::HardwareInfo;
use bf_common::store::{sanitize_dir_name, ModelProfile};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TransferMode {
    Copy,
    Move,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtraLayer {
    pub role: String,
    pub digest: String,
    pub blob_path: PathBuf,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredOllamaModel {
    pub ollama_name: String,
    pub manifest_path: PathBuf,
    pub weight_blob_path: PathBuf,
    pub weight_digest: String,
    pub weight_size_bytes: u64,
    pub extra_layers: Vec<ExtraLayer>,
    pub is_gguf: bool,
    pub system_prompt: Option<String>,
    pub chat_template: Option<String>,
    pub license_path: Option<PathBuf>,
    pub params_json: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveryResult {
    pub models: Vec<DiscoveredOllamaModel>,
    pub skipped_manifests: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigratedModelReport {
    pub ollama_name: String,
    pub blackfold_name: String,
    pub dest_dir: PathBuf,
    pub format: ModelFormat,
    pub size_bytes: u64,
    pub sha256_verified: bool,
    pub skipped_existing: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigrationSummary {
    pub ollama_root: PathBuf,
    pub dest_root: PathBuf,
    pub mode: TransferMode,
    pub dry_run: bool,
    pub models: Vec<MigratedModelReport>,
    pub skipped_manifests: Vec<String>,
    pub failed_models: Vec<String>,
}

impl MigrationSummary {
    /// True ONLY when every discovered manifest migrated cleanly and every model passed SHA-256.
    pub fn safe_to_remove_ollama(&self) -> bool {
        !self.dry_run
            && !self.models.is_empty()
            && self.skipped_manifests.is_empty()
            && self.failed_models.is_empty()
            && self.models.iter().all(|m| m.sha256_verified)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaRemovalReport {
    pub dry_run: bool,
    pub stopped_processes: Vec<String>,
    pub removed_paths: Vec<PathBuf>,
    pub notes: Vec<String>,
}

#[derive(Deserialize)]
struct OciManifest {
    layers: Vec<OciLayer>,
}

#[derive(Deserialize)]
struct OciLayer {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
    size: u64,
}

pub fn default_ollama_models_root() -> PathBuf {
    if let Ok(env_dir) = std::env::var("OLLAMA_MODELS") {
        if !env_dir.is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    dirs::home_dir()
        .map(|h| h.join(".ollama/models"))
        .unwrap_or_else(|| PathBuf::from("/tmp/.ollama/models"))
}

/// Strictly validate an OCI SHA-256 digest (`sha256:<64 hex chars>`) to block path traversal.
pub fn validate_sha256_digest(digest: &str) -> Result<String> {
    let hex_part = digest
        .strip_prefix("sha256:")
        .ok_or_else(|| anyhow!("invalid digest '{digest}' (missing sha256: prefix)"))?;
    if hex_part.len() != 64 || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid SHA-256 digest '{digest}'");
    }
    Ok(hex_part.to_ascii_lowercase())
}

fn safe_blob_path(blobs_root: &Path, digest: &str) -> Result<(PathBuf, String)> {
    let hex_part = validate_sha256_digest(digest)?;
    Ok((blobs_root.join(format!("sha256-{hex_part}")), hex_part))
}

/// Discover every locally installed Ollama model by walking `manifests/**`, explicitly recording
/// any unreadable or malformed manifests so removal never silently destroys unmigrated models.
pub fn discover_ollama_models(ollama_models_root: &Path) -> Result<DiscoveryResult> {
    let manifests_root = ollama_models_root.join("manifests");
    let blobs_root = ollama_models_root.join("blobs");
    if !manifests_root.is_dir() {
        return Ok(DiscoveryResult {
            models: Vec::new(),
            skipped_manifests: Vec::new(),
        });
    }

    let mut manifest_files = Vec::new();
    collect_files(&manifests_root, &mut manifest_files)?;
    manifest_files.sort();

    let mut discovered = Vec::new();
    let mut skipped_manifests = Vec::new();

    for mf in manifest_files {
        let rel = mf
            .strip_prefix(&manifests_root)
            .unwrap_or(&mf)
            .to_string_lossy()
            .replace('\\', "/");
        if rel.split('/').any(|s| s.starts_with('.')) {
            continue;
        }
        let raw = match std::fs::read_to_string(&mf) {
            Ok(s) => s,
            Err(e) => {
                skipped_manifests.push(format!("{rel}: unreadable ({e})"));
                continue;
            }
        };
        let manifest = match serde_json::from_str::<OciManifest>(&raw) {
            Ok(m) => m,
            Err(e) => {
                skipped_manifests.push(format!("{rel}: invalid JSON manifest ({e})"));
                continue;
            }
        };

        let model_layers: Vec<&OciLayer> = manifest
            .layers
            .iter()
            .filter(|l| l.media_type == "application/vnd.ollama.image.model")
            .collect();
        let Some(primary_layer) = model_layers.first() else {
            skipped_manifests.push(format!("{rel}: no application/vnd.ollama.image.model layer"));
            continue;
        };

        let (weight_blob_path, _) = match safe_blob_path(&blobs_root, &primary_layer.digest) {
            Ok(pair) => pair,
            Err(e) => {
                skipped_manifests.push(format!("{rel}: unsafe model digest ({e})"));
                continue;
            }
        };
        if !weight_blob_path.is_file() {
            skipped_manifests.push(format!(
                "{rel}: missing weight blob {}",
                weight_blob_path.display()
            ));
            continue;
        }

        // Preserve any extra model shards, vision projectors, or LoRA adapters
        let mut extra_layers = Vec::new();
        for (idx, l) in model_layers.iter().skip(1).enumerate() {
            if let Ok((p, _)) = safe_blob_path(&blobs_root, &l.digest) {
                if p.is_file() {
                    extra_layers.push(ExtraLayer {
                        role: format!("shard-{}", idx + 2),
                        digest: l.digest.clone(),
                        blob_path: p,
                        size_bytes: l.size,
                    });
                }
            }
        }
        for l in &manifest.layers {
            if l.media_type == "application/vnd.ollama.image.projector"
                || l.media_type == "application/vnd.ollama.image.adapter"
            {
                if let Ok((p, _)) = safe_blob_path(&blobs_root, &l.digest) {
                    if p.is_file() {
                        let role = if l.media_type.ends_with("projector") {
                            "mmproj"
                        } else {
                            "adapter"
                        };
                        extra_layers.push(ExtraLayer {
                            role: role.to_string(),
                            digest: l.digest.clone(),
                            blob_path: p,
                            size_bytes: l.size,
                        });
                    }
                }
            }
        }

        let ollama_name = manifest_rel_to_ollama_name(&rel);
        let is_gguf = is_gguf_file(&weight_blob_path);

        let system_prompt = manifest
            .layers
            .iter()
            .find(|l| l.media_type == "application/vnd.ollama.image.system")
            .and_then(|l| safe_blob_path(&blobs_root, &l.digest).ok())
            .and_then(|(p, _)| std::fs::read_to_string(p).ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let chat_template = manifest
            .layers
            .iter()
            .find(|l| l.media_type == "application/vnd.ollama.image.template")
            .and_then(|l| safe_blob_path(&blobs_root, &l.digest).ok())
            .and_then(|(p, _)| std::fs::read_to_string(p).ok());

        let license_path = manifest
            .layers
            .iter()
            .find(|l| l.media_type == "application/vnd.ollama.image.license")
            .and_then(|l| safe_blob_path(&blobs_root, &l.digest).ok())
            .map(|(p, _)| p)
            .filter(|p| p.is_file());

        let params_json = manifest
            .layers
            .iter()
            .find(|l| l.media_type == "application/vnd.ollama.image.params")
            .and_then(|l| safe_blob_path(&blobs_root, &l.digest).ok())
            .and_then(|(p, _)| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());

        discovered.push(DiscoveredOllamaModel {
            ollama_name,
            manifest_path: mf,
            weight_blob_path,
            weight_digest: primary_layer.digest.clone(),
            weight_size_bytes: primary_layer.size,
            extra_layers,
            is_gguf,
            system_prompt,
            chat_template,
            license_path,
            params_json,
        });
    }

    Ok(DiscoveryResult {
        models: discovered,
        skipped_manifests,
    })
}

/// Migrate all discovered Ollama models into `dest_root` (e.g. `~/Models/blackfold`).
pub fn migrate_ollama_models(
    ollama_models_root: &Path,
    dest_root: &Path,
    mode: TransferMode,
    verify_sha256: bool,
    dry_run: bool,
    hw: &HardwareInfo,
) -> Result<MigrationSummary> {
    let discovery = discover_ollama_models(ollama_models_root)?;
    if !dry_run {
        std::fs::create_dir_all(dest_root)
            .with_context(|| format!("creating {}", dest_root.display()))?;
    }

    // Refcount weight blobs across all manifests so Move mode NEVER deletes a blob still needed
    // by another Ollama tag!
    let mut remaining_blob_refs: HashMap<PathBuf, usize> = HashMap::new();
    for m in &discovery.models {
        *remaining_blob_refs
            .entry(m.weight_blob_path.clone())
            .or_insert(0) += 1;
        for ex in &m.extra_layers {
            *remaining_blob_refs.entry(ex.blob_path.clone()).or_insert(0) += 1;
        }
    }

    let mut reports = Vec::new();
    let mut failed_models = Vec::new();

    for m in discovery.models {
        match migrate_one_model(
            &m,
            dest_root,
            mode,
            verify_sha256,
            dry_run,
            hw,
            &mut remaining_blob_refs,
        ) {
            Ok(rep) => reports.push(rep),
            Err(e) => failed_models.push(format!("{}: {e:#}", m.ollama_name)),
        }
    }

    Ok(MigrationSummary {
        ollama_root: ollama_models_root.to_path_buf(),
        dest_root: dest_root.to_path_buf(),
        mode,
        dry_run,
        models: reports,
        skipped_manifests: discovery.skipped_manifests,
        failed_models,
    })
}

fn migrate_one_model(
    m: &DiscoveredOllamaModel,
    dest_root: &Path,
    mode: TransferMode,
    verify_sha256: bool,
    dry_run: bool,
    hw: &HardwareInfo,
    remaining_blob_refs: &mut HashMap<PathBuf, usize>,
) -> Result<MigratedModelReport> {
    let dir_name = sanitize_dir_name(&m.ollama_name);
    let model_dir = dest_root.join(&dir_name);
    let weight_filename = if m.is_gguf {
        format!("{dir_name}.gguf")
    } else {
        format!("{dir_name}.bin")
    };
    let dest_weight = model_dir.join(&weight_filename);
    let expected_hex = validate_sha256_digest(&m.weight_digest)?;

    // Decrement refcount for this model's weight blob
    let refs_left = remaining_blob_refs
        .get_mut(&m.weight_blob_path)
        .map(|c| {
            *c = c.saturating_sub(1);
            *c
        })
        .unwrap_or(0);

    if dest_weight.is_file() {
        let verified = if verify_sha256 && !dry_run {
            let actual = sha256_file(&dest_weight)?;
            actual == expected_hex
        } else {
            false
        };
        if verified || dry_run || !verify_sha256 {
            let insp = inspect_local_path(&model_dir, hw);
            return Ok(MigratedModelReport {
                ollama_name: m.ollama_name.clone(),
                blackfold_name: m.ollama_name.clone(),
                dest_dir: model_dir,
                format: insp.format,
                size_bytes: m.weight_size_bytes,
                sha256_verified: verified,
                skipped_existing: true,
            });
        }
        // Existing file failed SHA-256 check -> overwrite cleanly below
    }

    if dry_run {
        return Ok(MigratedModelReport {
            ollama_name: m.ollama_name.clone(),
            blackfold_name: m.ollama_name.clone(),
            dest_dir: model_dir,
            format: if m.is_gguf {
                ModelFormat::Gguf
            } else {
                ModelFormat::Unknown
            },
            size_bytes: m.weight_size_bytes,
            sha256_verified: false,
            skipped_existing: false,
        });
    }

    std::fs::create_dir_all(&model_dir)?;

    // Transfer primary weight blob with post-copy SHA-256 verification and fsync
    let can_move_primary = mode == TransferMode::Move && refs_left == 0;
    let verified = transfer_verified_blob(
        &m.weight_blob_path,
        &dest_weight,
        &expected_hex,
        can_move_primary,
        verify_sha256,
    )?;

    // Transfer any projector/adapter/extra shard layers
    for ex in &m.extra_layers {
        let ex_refs = remaining_blob_refs
            .get_mut(&ex.blob_path)
            .map(|c| {
                *c = c.saturating_sub(1);
                *c
            })
            .unwrap_or(0);
        let ex_hex = validate_sha256_digest(&ex.digest)?;
        let ext = if is_gguf_file(&ex.blob_path) {
            "gguf"
        } else {
            "bin"
        };
        let ex_dest = model_dir.join(format!("{}-{}.{ext}", dir_name, ex.role));
        let _ = transfer_verified_blob(
            &ex.blob_path,
            &ex_dest,
            &ex_hex,
            mode == TransferMode::Move && ex_refs == 0,
            verify_sha256,
        )?;
    }

    if let Some(ref lic) = m.license_path {
        let _ = std::fs::copy(lic, model_dir.join("LICENSE.txt"));
    }

    let temperature = m
        .params_json
        .as_ref()
        .and_then(|v| v.get("temperature"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let top_p = m
        .params_json
        .as_ref()
        .and_then(|v| v.get("top_p"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let context_length = m
        .params_json
        .as_ref()
        .and_then(|v| v.get("num_ctx"))
        .and_then(|v| v.as_u64());

    let profile = ModelProfile {
        name: m.ollama_name.clone(),
        source: Some(format!("ollama://{}", m.ollama_name)),
        entrypoint: Some(weight_filename),
        system_prompt: m.system_prompt.clone(),
        chat_template: m.chat_template.clone(),
        temperature,
        top_p,
        context_length,
        extra_args: Vec::new(),
        sha256: Some(expected_hex),
        migrated_from: Some(m.manifest_path.display().to_string()),
        created_at: Some(Utc::now()),
    };
    write_atomic_private(
        &model_dir.join("profile.toml"),
        toml::to_string_pretty(&profile)?.as_bytes(),
    )?;

    let insp = inspect_local_path(&model_dir, hw);
    Ok(MigratedModelReport {
        ollama_name: m.ollama_name.clone(),
        blackfold_name: m.ollama_name.clone(),
        dest_dir: model_dir,
        format: insp.format,
        size_bytes: m.weight_size_bytes,
        sha256_verified: verified,
        skipped_existing: false,
    })
}

fn transfer_verified_blob(
    src: &Path,
    dest: &Path,
    expected_hex: &str,
    move_source: bool,
    verify_sha256: bool,
) -> Result<bool> {
    if move_source {
        if verify_sha256 {
            let actual = sha256_file(src)?;
            if actual != expected_hex {
                bail!(
                    "SHA-256 mismatch on source {} (expected {}, got {})",
                    src.display(),
                    expected_hex,
                    actual
                );
            }
        }
        // Fast atomic rename when on same filesystem
        if std::fs::rename(src, dest).is_ok() {
            return Ok(verify_sha256);
        }
    }

    let tmp = dest.with_extension("bfpart");
    if let Err(e) = std::fs::copy(src, &tmp) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("copying {} -> {}", src.display(), tmp.display()));
    }
    // Sync copied bytes to disk before verifying & committing
    if let Ok(f) = std::fs::File::open(&tmp) {
        let _ = f.sync_all();
    }
    let verified = if verify_sha256 {
        let actual = sha256_file(&tmp)?;
        if actual != expected_hex {
            let _ = std::fs::remove_file(&tmp);
            bail!(
                "post-copy SHA-256 mismatch for {} (expected {}, got {})",
                dest.display(),
                expected_hex,
                actual
            );
        }
        true
    } else {
        false
    };
    std::fs::rename(&tmp, dest)?;
    if move_source {
        let _ = std::fs::remove_file(src);
    }
    Ok(verified)
}

/// Optionally stop and remove Ollama from macOS (or Linux) after migration verification.
/// Never runs automatically — requires explicit opt-in from the user.
pub fn remove_ollama_installation(dry_run: bool) -> Result<OllamaRemovalReport> {
    let mut stopped_processes = Vec::new();
    let mut removed_paths = Vec::new();
    let mut notes = Vec::new();

    let candidates: Vec<PathBuf> = {
        let mut v = vec![
            PathBuf::from("/Applications/Ollama.app"),
            PathBuf::from("/usr/local/bin/ollama"),
        ];
        if let Some(home) = dirs::home_dir() {
            v.push(home.join(".ollama"));
            v.push(home.join("Library/Application Support/Ollama"));
            v.push(home.join("Library/LaunchAgents/com.ollama.ollama.plist"));
            v.push(home.join("Library/LaunchAgents/homebrew.mxcl.ollama.plist"));
        }
        v
    };

    if dry_run {
        notes.push(
            "Dry run: would bootout Ollama LaunchAgents, stop Ollama processes, and remove existing paths below."
                .into(),
        );
        for p in candidates {
            if p.exists() {
                removed_paths.push(p);
            }
        }
        return Ok(OllamaRemovalReport {
            dry_run: true,
            stopped_processes,
            removed_paths,
            notes,
        });
    }

    // 1. Unload LaunchAgents and Homebrew service first so launchd does not respawn Ollama
    let _ = Command::new("brew").args(["services", "stop", "ollama"]).output();
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = dirs::home_dir() {
            let uid = unsafe { libc::getuid() };
            for plist in [
                home.join("Library/LaunchAgents/com.ollama.ollama.plist"),
                home.join("Library/LaunchAgents/homebrew.mxcl.ollama.plist"),
            ] {
                if plist.exists() {
                    let _ = Command::new("launchctl")
                        .args(["bootout", &format!("gui/{uid}"), &plist.to_string_lossy()])
                        .output();
                }
            }
        }
    }

    for proc_name in ["Ollama", "ollama"] {
        if let Ok(status) = Command::new("pkill").args(["-TERM", "-x", proc_name]).status() {
            if status.success() {
                stopped_processes.push(proc_name.to_string());
            }
        }
    }
    if !stopped_processes.is_empty() {
        std::thread::sleep(std::time::Duration::from_secs(1));
    }

    // 2. Remove files/directories that exist and are writable
    for p in candidates {
        if !p.exists() {
            continue;
        }
        let res = if p.is_dir() {
            std::fs::remove_dir_all(&p)
        } else {
            std::fs::remove_file(&p)
        };
        match res {
            Ok(()) => removed_paths.push(p),
            Err(e) => notes.push(format!(
                "Could not remove {} without elevated privileges ({e}); remove manually with sudo.",
                p.display()
            )),
        }
    }

    Ok(OllamaRemovalReport {
        dry_run: false,
        stopped_processes,
        removed_paths,
        notes,
    })
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)?.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_files(&p, out)?;
        } else if p.is_file() {
            out.push(p);
        }
    }
    Ok(())
}

/// Convert `registry.ollama.ai/library/qwen2.5/0.5b-instruct` -> `qwen2.5:0.5b-instruct`.
fn manifest_rel_to_ollama_name(rel: &str) -> String {
    let parts: Vec<&str> = rel.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() >= 4 && parts[0] == "registry.ollama.ai" && parts[1] == "library" {
        format!("{}:{}", parts[2], parts[3..].join("/"))
    } else if parts.len() >= 3 {
        let tag = parts.last().copied().unwrap_or("latest");
        let repo = parts[..parts.len() - 1].join("/");
        format!("{repo}:{tag}")
    } else {
        rel.to_string()
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("opening {} for SHA-256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_strict_sha256_digest() {
        assert!(validate_sha256_digest("sha256:../../etc/passwd").is_err());
        assert!(validate_sha256_digest("md5:1234").is_err());
        let good = format!("sha256:{}", "a".repeat(64));
        assert!(validate_sha256_digest(&good).is_ok());
    }

    #[test]
    fn converts_manifest_paths_to_ollama_names() {
        assert_eq!(
            manifest_rel_to_ollama_name("registry.ollama.ai/library/qwen2.5/0.5b-instruct"),
            "qwen2.5:0.5b-instruct"
        );
        assert_eq!(
            manifest_rel_to_ollama_name("registry.ollama.ai/library/nomic-embed-text/latest"),
            "nomic-embed-text:latest"
        );
    }

    #[test]
    fn move_mode_handles_shared_blobs_without_losing_second_tag() {
        let src = tempfile::tempdir().unwrap();
        let dst = tempfile::tempdir().unwrap();

        let blobs = src.path().join("blobs");
        let mf_dir = src.path().join("manifests/registry.ollama.ai/library/tiny");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&mf_dir).unwrap();

        let gguf_bytes =
            b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
        let digest_hex = hex::encode(Sha256::digest(gguf_bytes));
        std::fs::write(blobs.join(format!("sha256-{digest_hex}")), gguf_bytes).unwrap();

        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "layers": [{
                "mediaType": "application/vnd.ollama.image.model",
                "digest": format!("sha256:{digest_hex}"),
                "size": gguf_bytes.len()
            }]
        });
        std::fs::write(mf_dir.join("tag1"), manifest.to_string()).unwrap();
        std::fs::write(mf_dir.join("tag2"), manifest.to_string()).unwrap();

        let hw = HardwareInfo::probe(0.75);
        let summary = migrate_ollama_models(
            src.path(),
            dst.path(),
            TransferMode::Move,
            true,
            false,
            &hw,
        )
        .unwrap();

        assert_eq!(summary.models.len(), 2);
        assert!(summary.safe_to_remove_ollama());
        assert!(summary.models[0].sha256_verified);
        assert!(summary.models[1].sha256_verified);
    }
}
