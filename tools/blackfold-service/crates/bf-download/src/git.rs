use crate::hf::PullProgress;
use anyhow::{bail, Context, Result};
use bf_common::format::{inspect_local_path, CompatibilityVerdict};
use bf_common::hardware::HardwareInfo;
use bf_common::store::{sanitize_dir_name, ModelProfile};
use chrono::Utc;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, Default)]
pub struct GitDownloadOptions {
    pub branch: Option<String>,
    pub target_name: Option<String>,
    pub force: bool,
}

/// Detect whether a pull source points to a local/private Git server rather than Hugging Face.
pub fn is_git_source(spec: &str) -> bool {
    let s = spec.trim();
    s.starts_with("git://")
        || s.starts_with("ssh://")
        || s.starts_with("git@")
        || s.starts_with("file://")
        || s.ends_with(".git")
}

/// Clone/fetch a model repository from a local or private Git + Git-LFS server into the common store.
pub async fn download_git_repo(
    url: &str,
    models_dir: &Path,
    hw: &HardwareInfo,
    opts: &GitDownloadOptions,
) -> Result<PullProgress> {
    let url_owned = url.trim().to_string();
    let models_dir = models_dir.to_path_buf();
    let hw = hw.clone();
    let opts = opts.clone();

    tokio::task::spawn_blocking(move || download_git_repo_blocking(&url_owned, &models_dir, &hw, &opts))
        .await
        .context("git download task panicked")?
}

fn download_git_repo_blocking(
    url: &str,
    models_dir: &Path,
    hw: &HardwareInfo,
    opts: &GitDownloadOptions,
) -> Result<PullProgress> {
    let derived_name = opts
        .target_name
        .clone()
        .unwrap_or_else(|| derive_name_from_git_url(url));
    let dest_dir = models_dir.join(sanitize_dir_name(&derived_name));
    std::fs::create_dir_all(models_dir)?;

    if dest_dir.join(".git").is_dir() {
        let mut pull_cmd = Command::new("git");
        pull_cmd.current_dir(&dest_dir).args(["pull", "--ff-only"]);
        let out = pull_cmd.output().context("running git pull")?;
        if !out.status.success() {
            bail!(
                "git pull failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
    } else {
        let mut clone_cmd = Command::new("git");
        clone_cmd.args(["clone", "--depth", "1"]);
        if let Some(ref b) = opts.branch {
            clone_cmd.args(["--branch", b]);
        }
        clone_cmd.arg("--").arg(url).arg(&dest_dir);
        let out = clone_cmd.output().context("running git clone")?;
        if !out.status.success() {
            bail!(
                "git clone failed for {}: {}",
                url,
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
    }

    // Pull Git-LFS objects if git-lfs is installed and repo uses LFS pointers
    if has_lfs_pointers(&dest_dir) {
        let lfs_out = Command::new("git")
            .current_dir(&dest_dir)
            .args(["lfs", "pull"])
            .output();
        match lfs_out {
            Ok(o) if o.status.success() => {}
            Ok(o) => {
                bail!(
                    "repository contains Git-LFS pointers, and `git lfs pull` failed: {}",
                    String::from_utf8_lossy(&o.stderr).trim()
                );
            }
            Err(_) => {
                bail!("repository contains Git-LFS pointers, but `git-lfs` is not installed");
            }
        }
    }

    // Security: strip any symlinks from the cloned working tree so a malicious repo can never
    // plant `profile.toml -> ~/.zshrc` or point `bf-p2p` at arbitrary host files.
    strip_symlinks_recursive(&dest_dir)?;

    let insp = inspect_local_path(&dest_dir, hw);
    if insp.verdict == CompatibilityVerdict::Incompatible && !opts.force {
        let _ = std::fs::remove_dir_all(&dest_dir);
        bail!(
            "refusing incompatible Git model '{}' on {} ({}): {} (pass --force to override)",
            derived_name,
            hw.cpu_brand,
            insp.format,
            insp.notes.join(" ")
        );
    }

    let profile = ModelProfile {
        name: derived_name.clone(),
        source: Some(url.to_string()),
        context_length: insp.context_length,
        created_at: Some(Utc::now()),
        ..Default::default()
    };
    bf_common::config::write_atomic_private(
        &dest_dir.join("profile.toml"),
        toml::to_string_pretty(&profile)?.as_bytes(),
    )?;

    Ok(PullProgress {
        model_name: derived_name,
        dest_dir,
        files_downloaded: 1,
        total_bytes: insp.size_bytes,
    })
}

fn strip_symlinks_recursive(dir: &Path) -> Result<()> {
    for entry in std::fs::read_dir(dir)?.flatten() {
        let p = entry.path();
        if entry.file_name() == ".git" {
            continue;
        }
        let meta = std::fs::symlink_metadata(&p)?;
        if meta.file_type().is_symlink() {
            std::fs::remove_file(&p)?;
        } else if meta.is_dir() {
            strip_symlinks_recursive(&p)?;
        }
    }
    Ok(())
}

fn derive_name_from_git_url(url: &str) -> String {
    let trimmed = url.trim_end_matches('/').trim_end_matches(".git");
    trimmed
        .rsplit(['/', ':'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("git-model")
        .to_string()
}

fn has_lfs_pointers(dir: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return false;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_file() {
            if let Ok(meta) = p.metadata() {
                if meta.len() < 1024 {
                    if let Ok(text) = std::fs::read_to_string(&p) {
                        if text.starts_with("version https://git-lfs.github.com/spec/v1") {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_local_git_sources() {
        assert!(is_git_source("http://git.example.local:3000/models/qwen2.5.git"));
        assert!(is_git_source("ssh://git@git.example.local/srv/models/llama.git"));
        assert!(is_git_source("git@git.example.local:models/test.git"));
        assert!(!is_git_source("mlx-community/Qwen2.5-0.5B-Instruct-4bit"));
        assert!(!is_git_source("https://huggingface.co/org/repo"));
    }
}
