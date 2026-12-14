use crate::config::Config;
use crate::format::{inspect_local_path, BackendKind, CompatibilityVerdict, ModelFormat, ModelInspection};
use crate::hardware::HardwareInfo;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Optional `profile.toml` living inside a managed model folder (replaces Ollama's Modelfile).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelProfile {
    pub name: String,
    pub source: Option<String>,
    pub entrypoint: Option<String>,
    pub system_prompt: Option<String>,
    pub chat_template: Option<String>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub context_length: Option<u64>,
    pub extra_args: Vec<String>,
    pub sha256: Option<String>,
    pub migrated_from: Option<String>,
    pub created_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    pub aliases: Vec<String>,
    pub path: PathBuf,
    pub entrypoint: PathBuf,
    pub managed: bool,
    pub format: ModelFormat,
    pub backend: BackendKind,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub context_length: Option<u64>,
    pub size_bytes: u64,
    pub estimated_ram_bytes: u64,
    pub is_embedding: bool,
    pub verdict: CompatibilityVerdict,
    pub notes: Vec<String>,
    pub modified_at: Option<DateTime<Utc>>,
    pub profile: Option<ModelProfile>,
}

pub struct ModelStore {
    config: Config,
    hw: HardwareInfo,
}

impl ModelStore {
    pub fn new(config: Config, hw: HardwareInfo) -> Self {
        Self { config, hw }
    }

    pub fn models_dir(&self) -> &Path {
        &self.config.models_dir
    }

    /// Scan the primary managed store (`~/Models/blackfold`) plus Hugging Face cache / extra roots.
    pub fn list(&self) -> Result<Vec<ModelEntry>> {
        let mut by_name: BTreeMap<String, ModelEntry> = BTreeMap::new();

        // 1. Primary managed store
        if self.config.models_dir.is_dir() {
            self.scan_managed_root(&self.config.models_dir, &mut by_name)?;
        }

        // 2. Extra read-only roots (HF Hub cache, ~/Models, etc.)
        for root in &self.config.extra_roots {
            if !root.is_dir() || root == &self.config.models_dir {
                continue;
            }
            self.scan_extra_root(root, &mut by_name)?;
        }

        // 3. Attach configured aliases
        for (alias, target) in &self.config.aliases {
            if let Some(entry) = by_name.get_mut(target) {
                if !entry.aliases.contains(alias) {
                    entry.aliases.push(alias.clone());
                }
            }
        }

        Ok(by_name.into_values().collect())
    }

    /// Resolve a user-supplied name, alias, or direct filesystem path to a ModelEntry.
    pub fn resolve(&self, query: &str) -> Result<ModelEntry> {
        let target = self
            .config
            .aliases
            .get(query)
            .map(String::as_str)
            .unwrap_or(query);

        // Direct path support ONLY when explicitly formatted as a path (prevents CWD hijacking)
        let looks_like_path = target.starts_with('/')
            || target.starts_with("./")
            || target.starts_with("../")
            || target.starts_with("~/");
        if looks_like_path {
            let expanded = if let Some(rest) = target.strip_prefix("~/") {
                dirs::home_dir()
                    .map(|h| h.join(rest))
                    .unwrap_or_else(|| PathBuf::from(target))
            } else {
                PathBuf::from(target)
            };
            if expanded.exists() {
                return self.entry_from_dir_or_file(
                    expanded
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| target.to_string()),
                    &expanded,
                    false,
                    None,
                );
            }
        }

        let entries = self.list()?;
        // Exact match first
        if let Some(e) = entries.iter().find(|e| {
            e.name.eq_ignore_ascii_case(target)
                || e.aliases.iter().any(|a| a.eq_ignore_ascii_case(query))
        }) {
            return Ok(e.clone());
        }

        // Normalized match (e.g. `qwen2.5:0.5b-instruct` <-> `qwen2.5-0.5b-instruct`)
        let norm_q = normalize_name(target);
        if let Some(e) = entries
            .iter()
            .find(|e| normalize_name(&e.name) == norm_q)
        {
            return Ok(e.clone());
        }

        // Implicit `:latest` tag match (Ollama convention: `nomic-embed-text` -> `nomic-embed-text:latest`)
        if !target.contains(':') {
            let with_latest = format!("{target}:latest");
            let norm_latest = normalize_name(&with_latest);
            if let Some(e) = entries.iter().find(|e| {
                e.name.eq_ignore_ascii_case(&with_latest)
                    || e.aliases.iter().any(|a| a.eq_ignore_ascii_case(&with_latest))
                    || normalize_name(&e.name) == norm_latest
            }) {
                return Ok(e.clone());
            }
        }

        // Unique suffix match (e.g. `Qwen2.5-0.5B-Instruct-4bit` matches `mlx-community/Qwen2.5-0.5B-Instruct-4bit`)
        let suffix_matches: Vec<&ModelEntry> = entries
            .iter()
            .filter(|e| {
                e.name
                    .to_lowercase()
                    .ends_with(&format!("/{}", target.to_lowercase()))
            })
            .collect();
        if suffix_matches.len() == 1 {
            return Ok(suffix_matches[0].clone());
        }

        bail!("model '{query}' not found in local store (run `blackfold ls` or `blackfold pull`)");
    }

    /// Remove a managed model directory safely (refuses read-only external caches).
    pub fn remove_managed(&self, name: &str) -> Result<u64> {
        let entry = self.resolve(name)?;
        if !entry.managed {
            bail!(
                "refusing to delete unmanaged external cache entry at {} (only models inside {} can be removed with `blackfold rm`)",
                entry.path.display(),
                self.config.models_dir.display()
            );
        }
        let canon_root = std::fs::canonicalize(&self.config.models_dir)
            .with_context(|| format!("canonicalizing {}", self.config.models_dir.display()))?;
        let canon_entry = std::fs::canonicalize(&entry.path)
            .with_context(|| format!("canonicalizing {}", entry.path.display()))?;
        if !canon_entry.starts_with(&canon_root) || canon_entry == canon_root {
            bail!(
                "safety refusal: {} is outside managed store {}",
                canon_entry.display(),
                canon_root.display()
            );
        }
        let freed = entry.size_bytes;
        if canon_entry.is_dir() {
            std::fs::remove_dir_all(&canon_entry)
                .with_context(|| format!("removing {}", canon_entry.display()))?;
        } else {
            std::fs::remove_file(&canon_entry)
                .with_context(|| format!("removing {}", canon_entry.display()))?;
        }
        Ok(freed)
    }

    fn scan_managed_root(
        &self,
        root: &Path,
        out: &mut BTreeMap<String, ModelEntry>,
    ) -> Result<()> {
        for entry in std::fs::read_dir(root)?.flatten() {
            let path = entry.path();
            let fname = entry.file_name().to_string_lossy().to_string();
            if fname.starts_with('.') {
                continue;
            }
            if path.is_dir() {
                let profile_path = path.join("profile.toml");
                let profile: Option<ModelProfile> = if profile_path.is_file() {
                    std::fs::read_to_string(&profile_path)
                        .ok()
                        .and_then(|s| toml::from_str(&s).ok())
                } else {
                    None
                };
                let model_name = profile
                    .as_ref()
                    .map(|p| p.name.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| fname.clone());
                if let Ok(item) = self.entry_from_dir_or_file(model_name.clone(), &path, true, profile) {
                    if item.format != ModelFormat::Unknown {
                        out.insert(model_name, item);
                    }
                }
            } else if path.is_file() && fname.to_lowercase().ends_with(".gguf") {
                let model_name = fname.trim_end_matches(".gguf").to_string();
                if let Ok(item) = self.entry_from_dir_or_file(model_name.clone(), &path, true, None) {
                    out.insert(model_name, item);
                }
            }
        }
        Ok(())
    }

    fn scan_extra_root(&self, root: &Path, out: &mut BTreeMap<String, ModelEntry>) -> Result<()> {
        for entry in std::fs::read_dir(root)?.flatten() {
            let path = entry.path();
            let fname = entry.file_name().to_string_lossy().to_string();
            if fname.starts_with('.') {
                continue;
            }
            // Hugging Face hub cache layout: models--org--repo/snapshots/<rev>/
            if let Some(rest) = fname.strip_prefix("models--") {
                let repo_id = rest.replacen("--", "/", 1);
                if out.contains_key(&repo_id) {
                    continue;
                }
                if let Some(snap) = resolve_hf_snapshot(&path) {
                    if let Ok(item) = self.entry_from_dir_or_file(repo_id.clone(), &snap, false, None) {
                        if item.format != ModelFormat::Unknown {
                            out.insert(repo_id, item);
                        }
                    }
                }
            } else if path.is_dir() && !out.contains_key(&fname) {
                if let Ok(item) = self.entry_from_dir_or_file(fname.clone(), &path, false, None) {
                    if item.format != ModelFormat::Unknown {
                        out.insert(fname, item);
                    }
                }
            }
        }
        Ok(())
    }

    fn entry_from_dir_or_file(
        &self,
        name: String,
        path: &Path,
        managed: bool,
        profile: Option<ModelProfile>,
    ) -> Result<ModelEntry> {
        let insp: ModelInspection = inspect_local_path(path, &self.hw);
        let entrypoint = resolve_entrypoint(path, profile.as_ref(), insp.format);
        let modified_at = path
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .map(DateTime::<Utc>::from);

        Ok(ModelEntry {
            name,
            aliases: Vec::new(),
            path: path.to_path_buf(),
            entrypoint,
            managed,
            format: insp.format,
            backend: insp.backend,
            architecture: insp.architecture,
            quantization: insp.quantization,
            context_length: profile
                .as_ref()
                .and_then(|p| p.context_length)
                .or(insp.context_length),
            size_bytes: insp.size_bytes,
            estimated_ram_bytes: insp.estimated_ram_bytes,
            is_embedding: insp.is_embedding,
            verdict: insp.verdict,
            notes: insp.notes,
            modified_at,
            profile,
        })
    }
}

fn resolve_hf_snapshot(model_cache_dir: &Path) -> Option<PathBuf> {
    let snapshots = model_cache_dir.join("snapshots");
    if !snapshots.is_dir() {
        return None;
    }
    // Prefer refs/main if present
    let ref_main = model_cache_dir.join("refs/main");
    if let Ok(rev) = std::fs::read_to_string(&ref_main) {
        let candidate = snapshots.join(rev.trim());
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    // Otherwise pick most recently modified snapshot directory
    let mut dirs: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(&snapshots)
        .ok()?
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.is_dir() {
                let m = p.metadata().ok()?.modified().ok()?;
                Some((m, p))
            } else {
                None
            }
        })
        .collect();
    dirs.sort_by(|a, b| b.0.cmp(&a.0));
    dirs.into_iter().next().map(|(_, p)| p)
}

fn resolve_entrypoint(path: &Path, profile: Option<&ModelProfile>, fmt: ModelFormat) -> PathBuf {
    if path.is_file() {
        return path.to_path_buf();
    }
    if let Some(ep) = profile.and_then(|p| p.entrypoint.as_deref()) {
        // Confine profile.toml entrypoint strictly inside the model directory (blocks traversal/symlinks)
        if let (Ok(canon_dir), Ok(canon_ep)) = (
            std::fs::canonicalize(path),
            std::fs::canonicalize(path.join(ep)),
        ) {
            if canon_ep.starts_with(&canon_dir) && canon_ep.is_file() {
                return canon_ep;
            }
        }
    }
    if fmt == ModelFormat::Gguf {
        let mut ggufs: Vec<(String, u64, PathBuf)> = std::fs::read_dir(path)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                let name = e.file_name().to_string_lossy().to_lowercase();
                if p.is_file() && name.ends_with(".gguf") {
                    let len = p.metadata().ok()?.len();
                    Some((name, len, p))
                } else {
                    None
                }
            })
            .collect();
        // Prefer shard 00001 for split GGUFs (llama.cpp requires the first shard), else largest non-mmproj GGUF.
        if let Some((_, _, first_shard)) = ggufs.iter().find(|(n, _, _)| n.contains("-00001-of-")) {
            return first_shard.clone();
        }
        ggufs.sort_by(|a, b| {
            let a_proj = a.0.contains("mmproj");
            let b_proj = b.0.contains("mmproj");
            a_proj.cmp(&b_proj).then_with(|| b.1.cmp(&a.1))
        });
        if let Some((_, _, p)) = ggufs.into_iter().next() {
            return p;
        }
    }
    path.to_path_buf()
}

pub fn sanitize_dir_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
            out.push(c);
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches(|c| c == '.' || c == '-');
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed.to_string()
    }
}

fn normalize_name(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_blocks_path_traversal() {
        assert_eq!(sanitize_dir_name("../../etc/passwd"), "etc-passwd");
        assert_eq!(sanitize_dir_name("qwen2.5:0.5b-instruct"), "qwen2.5-0.5b-instruct");
        assert_eq!(sanitize_dir_name("..."), "model");
    }

    #[test]
    fn resolve_matches_implicit_latest_tag() {
        let dir = std::env::temp_dir().join(format!(
            "bf-store-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let model_dir = dir.join("nomic-embed-text-latest");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("nomic-embed-text-latest.gguf"), b"GGUF\0\0\0\0").unwrap();
        std::fs::write(
            model_dir.join("profile.toml"),
            "name = \"nomic-embed-text:latest\"\nentrypoint = \"nomic-embed-text-latest.gguf\"\nextra_args = []\n",
        )
        .unwrap();

        let mut cfg = Config::default();
        cfg.models_dir = dir.clone();
        cfg.extra_roots.clear();
        let hw = HardwareInfo::probe(0.75);
        let store = ModelStore::new(cfg, hw);

        let exact = store.resolve("nomic-embed-text:latest").unwrap();
        assert_eq!(exact.name, "nomic-embed-text:latest");

        let implicit = store.resolve("nomic-embed-text").unwrap();
        assert_eq!(implicit.name, "nomic-embed-text:latest");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
