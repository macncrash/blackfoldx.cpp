use crate::hf::{build_http_client, fetch_hf_file_text, fetch_hf_tree, parse_repo_spec, resolve_hf_token, HfFileEntry};
use anyhow::Result;
use bf_common::format::{estimate_runtime_ram, inspect_remote_repo, ModelInspection};
use bf_common::hardware::HardwareInfo;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufVariant {
    pub quant: String,
    pub files: Vec<String>,
    pub total_bytes: u64,
    pub estimated_ram_bytes: u64,
    pub quality_stars: u8,
    pub recommended: bool,
    pub fits_hardware: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoAnalysis {
    pub repo_id: String,
    pub revision: String,
    pub filter: Option<String>,
    pub endpoint: String,
    pub files: Vec<HfFileEntry>,
    pub gguf_variants: Vec<GgufVariant>,
    pub inspection: ModelInspection,
}

pub async fn analyze_hf_repo(
    spec: &str,
    endpoint: Option<&str>,
    proxy: Option<&str>,
    hw: &HardwareInfo,
) -> Result<RepoAnalysis> {
    let parsed = parse_repo_spec(spec)?;
    let ep = endpoint
        .map(String::from)
        .or_else(|| std::env::var("HF_ENDPOINT").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| "https://huggingface.co".to_string());
    let ep = ep.trim_end_matches('/').to_string();

    let token = resolve_hf_token();
    let client = build_http_client(proxy)?;
    let files = fetch_hf_tree(&client, &ep, &parsed.repo_id, &parsed.revision, token.as_deref()).await?;

    let config_json = if files.iter().any(|f| f.path == "config.json") {
        fetch_hf_file_text(&client, &ep, &parsed.repo_id, &parsed.revision, "config.json", token.as_deref())
            .await
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
    } else {
        None
    };

    let gguf_variants = extract_gguf_variants(&files, hw);
    let selected_files: Vec<(String, u64)> = if let Some(ref filter) = parsed.filter {
        let filtered = filter_files(&files, filter);
        filtered.into_iter().map(|f| (f.path, f.size)).collect()
    } else if !gguf_variants.is_empty() {
        // When analyzing a multi-quant GGUF repo without filter, evaluate the recommended variant
        if let Some(rec) = gguf_variants.iter().find(|v| v.recommended).or_else(|| gguf_variants.first()) {
            files
                .iter()
                .filter(|f| rec.files.contains(&f.path))
                .map(|f| (f.path.clone(), f.size))
                .collect()
        } else {
            files.iter().map(|f| (f.path.clone(), f.size)).collect()
        }
    } else {
        files.iter().map(|f| (f.path.clone(), f.size)).collect()
    };

    let inspection = inspect_remote_repo(&parsed.repo_id, &selected_files, config_json.as_ref(), hw);

    Ok(RepoAnalysis {
        repo_id: parsed.repo_id,
        revision: parsed.revision,
        filter: parsed.filter,
        endpoint: ep,
        files,
        gguf_variants,
        inspection,
    })
}

pub fn filter_files(files: &[HfFileEntry], filter: &str) -> Vec<HfFileEntry> {
    let needle = filter.to_lowercase();
    let mut out = Vec::new();
    for f in files {
        let lower = f.path.to_lowercase();
        let is_weight = lower.ends_with(".gguf") || lower.ends_with(".safetensors") || lower.ends_with(".bin");
        if !is_weight {
            // Keep lightweight metadata/tokenizer files alongside filtered weights
            if f.size < 64 * 1024 * 1024 {
                out.push(f.clone());
            }
        } else if lower.contains(&needle) {
            out.push(f.clone());
        }
    }
    out
}

fn extract_gguf_variants(files: &[HfFileEntry], hw: &HardwareInfo) -> Vec<GgufVariant> {
    use std::collections::BTreeMap;
    let mut grouped: BTreeMap<String, (Vec<String>, u64)> = BTreeMap::new();
    for f in files {
        if !f.path.to_lowercase().ends_with(".gguf") {
            continue;
        }
        let quant = detect_gguf_quant_tag(&f.path);
        let entry = grouped.entry(quant).or_default();
        entry.0.push(f.path.clone());
        entry.1 = entry.1.saturating_add(f.size);
    }

    let mut variants: Vec<GgufVariant> = grouped
        .into_iter()
        .map(|(quant, (paths, total_bytes))| {
            let estimated_ram_bytes = estimate_runtime_ram(total_bytes);
            let fits_hardware = estimated_ram_bytes <= hw.recommended_model_budget_bytes;
            let quality_stars = quant_quality_stars(&quant);
            let recommended = fits_hardware && (quant == "Q4_K_M" || quant == "Q4_K_S" || quant == "Q5_K_M");
            GgufVariant {
                quant,
                files: paths,
                total_bytes,
                estimated_ram_bytes,
                quality_stars,
                recommended,
                fits_hardware,
            }
        })
        .collect();

    // Mark only one single recommended variant (prefer Q4_K_M, else highest fitting stars)
    let mut picked = false;
    for v in &mut variants {
        if v.quant == "Q4_K_M" && v.fits_hardware {
            v.recommended = true;
            picked = true;
        } else {
            v.recommended = false;
        }
    }
    if !picked {
        if let Some(best) = variants
            .iter_mut()
            .filter(|v| v.fits_hardware)
            .max_by_key(|v| (v.quality_stars, v.total_bytes))
        {
            best.recommended = true;
        }
    }

    variants.sort_by_key(|v| v.total_bytes);
    variants
}

pub fn detect_gguf_quant_tag(filename: &str) -> String {
    let upper = filename.to_uppercase();
    const KNOWN: &[&str] = &[
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S",
        "IQ3_M", "IQ4_XS", "IQ4_NL", "Q2_K_S", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S",
        "Q4_K_M", "Q4_0", "Q4_1", "Q5_K_S", "Q5_K_M", "Q5_0", "Q5_1", "Q6_K", "Q8_0", "BF16",
        "F16", "F32",
    ];
    for tag in KNOWN {
        if upper.contains(tag) {
            return (*tag).to_string();
        }
    }
    "GGUF".to_string()
}

fn quant_quality_stars(quant: &str) -> u8 {
    match quant {
        "F32" | "F16" | "BF16" | "Q8_0" => 5,
        "Q6_K" | "Q5_K_M" | "Q5_K_S" | "Q4_K_M" => 4,
        "Q4_K_S" | "Q4_0" | "IQ4_NL" | "IQ4_XS" => 3,
        "Q3_K_L" | "Q3_K_M" | "Q3_K_S" | "IQ3_M" | "IQ3_S" => 2,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_quant_tags() {
        assert_eq!(detect_gguf_quant_tag("qwen2.5-7b-instruct-q4_k_m.gguf"), "Q4_K_M");
        assert_eq!(detect_gguf_quant_tag("model-IQ4_XS-00001-of-00002.gguf"), "IQ4_XS");
        assert_eq!(detect_gguf_quant_tag("weights-Q8_0.gguf"), "Q8_0");
    }
}
