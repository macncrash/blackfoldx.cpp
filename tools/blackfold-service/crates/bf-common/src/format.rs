use crate::hardware::{format_bytes, HardwareInfo};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelFormat {
    Gguf,
    MlxSafetensors,
    BlackfoldNvfp4,
    Exl3,
    SafetensorsDense,
    Unknown,
}

impl std::fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelFormat::Gguf => write!(f, "GGUF"),
            ModelFormat::MlxSafetensors => write!(f, "MLX-Safetensors"),
            ModelFormat::BlackfoldNvfp4 => write!(f, "Blackfold-NVFP4"),
            ModelFormat::Exl3 => write!(f, "EXL3"),
            ModelFormat::SafetensorsDense => write!(f, "Safetensors"),
            ModelFormat::Unknown => write!(f, "Unknown"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    LlamaServer,
    BlackfoldNative,
    MlxLm,
    Unsupported,
}

impl std::fmt::Display for BackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackendKind::LlamaServer => write!(f, "llama-server"),
            BackendKind::BlackfoldNative => write!(f, "blackfold"),
            BackendKind::MlxLm => write!(f, "mlx-lm"),
            BackendKind::Unsupported => write!(f, "unsupported"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CompatibilityVerdict {
    Optimal,
    Compatible,
    Warning,
    Incompatible,
}

impl std::fmt::Display for CompatibilityVerdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompatibilityVerdict::Optimal => write!(f, "OPTIMAL"),
            CompatibilityVerdict::Compatible => write!(f, "COMPATIBLE"),
            CompatibilityVerdict::Warning => write!(f, "WARNING"),
            CompatibilityVerdict::Incompatible => write!(f, "INCOMPATIBLE"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInspection {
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
}

/// Inspect a local model file or directory and compute hardware compatibility.
pub fn inspect_local_path(path: &Path, hw: &HardwareInfo) -> ModelInspection {
    if path.is_file() {
        let size_bytes = path.metadata().map(|m| m.len()).unwrap_or(0);
        if is_gguf_file(path) {
            return inspect_gguf_file(path, size_bytes, hw);
        }
        return ModelInspection {
            format: ModelFormat::Unknown,
            backend: BackendKind::Unsupported,
            architecture: None,
            quantization: None,
            context_length: None,
            size_bytes,
            estimated_ram_bytes: estimate_runtime_ram(size_bytes),
            is_embedding: false,
            verdict: CompatibilityVerdict::Incompatible,
            notes: vec!["Single file is not a valid GGUF checkpoint.".into()],
        };
    }

    // Directory inspection: scan top-level files
    let mut gguf_files = Vec::new();
    let mut safetensors_count = 0usize;
    let mut has_config_json = false;
    let mut total_size = 0u64;

    if let Ok(rd) = std::fs::read_dir(path) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() {
                let len = p.metadata().map(|m| m.len()).unwrap_or(0);
                total_size = total_size.saturating_add(len);
                let name = entry.file_name().to_string_lossy().to_lowercase();
                if name.ends_with(".gguf") {
                    gguf_files.push((p, len));
                } else if name.ends_with(".safetensors") {
                    safetensors_count += 1;
                } else if name == "config.json" {
                    has_config_json = true;
                }
            }
        }
    }

    if !gguf_files.is_empty() {
        gguf_files.sort_by(|a, b| b.1.cmp(&a.1));
        let mut insp = inspect_gguf_file(&gguf_files[0].0, total_size, hw);
        if gguf_files.len() > 1 {
            insp.notes.push(format!(
                "Directory contains {} GGUF files; inspected largest shard.",
                gguf_files.len()
            ));
        }
        return insp;
    }

    if safetensors_count > 0 || has_config_json {
        return inspect_safetensors_dir(path, total_size, hw);
    }

    ModelInspection {
        format: ModelFormat::Unknown,
        backend: BackendKind::Unsupported,
        architecture: None,
        quantization: None,
        context_length: None,
        size_bytes: total_size,
        estimated_ram_bytes: estimate_runtime_ram(total_size),
        is_embedding: false,
        verdict: CompatibilityVerdict::Incompatible,
        notes: vec!["No GGUF or safetensors weights found in directory.".into()],
    }
}

/// Inspect a remote repo file list + optional config.json BEFORE downloading bytes.
pub fn inspect_remote_repo(
    repo_id: &str,
    file_names_and_sizes: &[(String, u64)],
    config_json: Option<&serde_json::Value>,
    hw: &HardwareInfo,
) -> ModelInspection {
    let lower_repo = repo_id.to_lowercase();
    let total_size: u64 = file_names_and_sizes.iter().map(|(_, s)| *s).sum();
    let has_gguf = file_names_and_sizes
        .iter()
        .any(|(n, _)| n.to_lowercase().ends_with(".gguf"));
    let has_safetensors = file_names_and_sizes
        .iter()
        .any(|(n, _)| n.to_lowercase().ends_with(".safetensors"));

    let mut format = if has_gguf {
        ModelFormat::Gguf
    } else if lower_repo.contains("nvfp4") {
        ModelFormat::BlackfoldNvfp4
    } else if lower_repo.contains("exl3") || lower_repo.contains("exl2") {
        ModelFormat::Exl3
    } else if lower_repo.contains("mlx") {
        ModelFormat::MlxSafetensors
    } else if has_safetensors {
        ModelFormat::SafetensorsDense
    } else {
        ModelFormat::Unknown
    };

    let mut architecture = None;
    let mut quantization = None;
    let mut context_length = None;

    if let Some(cfg) = config_json {
        architecture = cfg
            .get("model_type")
            .and_then(|v| v.as_str())
            .map(String::from)
            .or_else(|| {
                cfg.get("architectures")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                    .and_then(|v| v.as_str())
                    .map(String::from)
            });
        context_length = cfg
            .get("max_position_embeddings")
            .and_then(|v| v.as_u64());
        if let Some(q) = cfg.get("quantization") {
            let bits = q.get("bits").and_then(|v| v.as_u64());
            let group = q.get("group_size").and_then(|v| v.as_u64());
            if let Some(b) = bits {
                quantization = Some(match group {
                    Some(g) => format!("MLX-{b}bit-g{g}"),
                    None => format!("{b}-bit"),
                });
                if format == ModelFormat::SafetensorsDense {
                    format = ModelFormat::MlxSafetensors;
                }
            }
        }
        if let Some(qc) = cfg.get("quantization_config") {
            if let Some(method) = qc.get("quant_method").and_then(|v| v.as_str()) {
                quantization = Some(method.to_string());
                let m = method.to_lowercase();
                if m.contains("nvfp4") || m.contains("modelopt") {
                    format = ModelFormat::BlackfoldNvfp4;
                }
            }
        }
    }

    let is_embedding = lower_repo.contains("embed")
        || lower_repo.contains("bge-")
        || architecture
            .as_deref()
            .map(|a| a.to_lowercase().contains("bert") || a.to_lowercase().contains("nomic"))
            .unwrap_or(false);

    evaluate_compatibility(
        format,
        architecture,
        quantization,
        context_length,
        total_size,
        is_embedding,
        hw,
    )
}

fn inspect_safetensors_dir(dir: &Path, total_size: u64, hw: &HardwareInfo) -> ModelInspection {
    let dir_name = dir
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let cfg_val = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
    let mut files = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let len = e.metadata().map(|m| m.len()).unwrap_or(0);
            files.push((e.file_name().to_string_lossy().to_string(), len));
        }
    }
    let mut insp = inspect_remote_repo(&dir_name, &files, cfg_val.as_ref(), hw);
    insp.size_bytes = total_size;
    insp.estimated_ram_bytes = estimate_runtime_ram(total_size);
    insp
}

pub fn is_gguf_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

fn inspect_gguf_file(path: &Path, size_bytes: u64, hw: &HardwareInfo) -> ModelInspection {
    let meta = parse_gguf_header(path).unwrap_or_default();
    let is_embedding = meta
        .architecture
        .as_deref()
        .map(|a| {
            let l = a.to_lowercase();
            l.contains("bert") || l.contains("nomic") || l.contains("embed")
        })
        .unwrap_or(false)
        || path
            .to_string_lossy()
            .to_lowercase()
            .contains("embed");

    evaluate_compatibility(
        ModelFormat::Gguf,
        meta.architecture,
        meta.quantization,
        meta.context_length,
        size_bytes,
        is_embedding,
        hw,
    )
}

fn evaluate_compatibility(
    format: ModelFormat,
    architecture: Option<String>,
    quantization: Option<String>,
    context_length: Option<u64>,
    size_bytes: u64,
    is_embedding: bool,
    hw: &HardwareInfo,
) -> ModelInspection {
    let estimated_ram_bytes = estimate_runtime_ram(size_bytes);
    let mut notes = Vec::new();

    let (backend, mut verdict) = match format {
        ModelFormat::Gguf => {
            if hw.is_apple_silicon {
                notes.push("GGUF runs natively via Metal GPU acceleration (llama-server).".into());
                (BackendKind::LlamaServer, CompatibilityVerdict::Optimal)
            } else {
                (BackendKind::LlamaServer, CompatibilityVerdict::Compatible)
            }
        }
        ModelFormat::MlxSafetensors => {
            if hw.is_apple_silicon {
                if hw.available_backends.iter().any(|b| b == "mlx-lm") {
                    notes.push("Native Apple Silicon MLX safetensors checkpoint.".into());
                    (BackendKind::MlxLm, CompatibilityVerdict::Optimal)
                } else {
                    notes.push(
                        "Apple Silicon MLX checkpoint detected; install mlx-lm or configure an MLX runner to serve it directly."
                            .into(),
                    );
                    (BackendKind::MlxLm, CompatibilityVerdict::Warning)
                }
            } else {
                notes.push("MLX affine checkpoints require Apple Silicon (macOS arm64).".into());
                (BackendKind::Unsupported, CompatibilityVerdict::Incompatible)
            }
        }
        ModelFormat::BlackfoldNvfp4 => {
            if hw.has_cuda {
                notes.push("Blackwell NVFP4 checkpoint targeting blackfold-worker (CUDA 13).".into());
                (BackendKind::BlackfoldNative, CompatibilityVerdict::Optimal)
            } else if hw.is_apple_silicon {
                notes.push(
                    "NVFP4 checkpoint targets NVIDIA Blackwell GPUs (sm_120a/sm_121a); not optimal for Apple Silicon Metal."
                        .into(),
                );
                (BackendKind::BlackfoldNative, CompatibilityVerdict::Incompatible)
            } else {
                notes.push("NVFP4 requires NVIDIA Blackwell CUDA hardware.".into());
                (BackendKind::Unsupported, CompatibilityVerdict::Incompatible)
            }
        }
        ModelFormat::Exl3 => {
            if hw.has_cuda {
                notes.push("EXL3 checkpoint for CUDA backend.".into());
                (BackendKind::BlackfoldNative, CompatibilityVerdict::Compatible)
            } else {
                notes.push("EXL3 weights require CUDA GPUs; not supported on macOS Metal.".into());
                (BackendKind::Unsupported, CompatibilityVerdict::Incompatible)
            }
        }
        ModelFormat::SafetensorsDense => {
            notes.push(
                "Unquantized safetensors weights; convert to GGUF or MLX 4-bit for fast Apple Silicon inference."
                    .into(),
            );
            (BackendKind::Unsupported, CompatibilityVerdict::Warning)
        }
        ModelFormat::Unknown => {
            notes.push("Unrecognized checkpoint format.".into());
            (BackendKind::Unsupported, CompatibilityVerdict::Incompatible)
        }
    };

    if estimated_ram_bytes > hw.total_ram_bytes && size_bytes > 0 {
        verdict = CompatibilityVerdict::Incompatible;
        notes.push(format!(
            "Estimated runtime RAM ({}) exceeds total system RAM ({}).",
            format_bytes(estimated_ram_bytes),
            hw.human_ram()
        ));
    } else if estimated_ram_bytes > hw.recommended_model_budget_bytes && size_bytes > 0 {
        if verdict == CompatibilityVerdict::Optimal || verdict == CompatibilityVerdict::Compatible {
            verdict = CompatibilityVerdict::Warning;
        }
        notes.push(format!(
            "Estimated runtime RAM ({}) exceeds recommended budget ({}); may swap heavily.",
            format_bytes(estimated_ram_bytes),
            hw.human_budget()
        ));
    }

    ModelInspection {
        format,
        backend,
        architecture,
        quantization,
        context_length,
        size_bytes,
        estimated_ram_bytes,
        is_embedding,
        verdict,
        notes,
    }
}

pub fn estimate_runtime_ram(weight_bytes: u64) -> u64 {
    // Weights + ~20% KV cache & runtime overhead + 256 MiB floor.
    let overhead = weight_bytes / 5 + 256 * 1024 * 1024;
    weight_bytes.saturating_add(overhead)
}

#[derive(Default)]
struct GgufMeta {
    architecture: Option<String>,
    quantization: Option<String>,
    context_length: Option<u64>,
}

/// Lightweight, bounded GGUF v2/v3 header reader (reads only metadata keys, never tensors).
fn parse_gguf_header(path: &Path) -> Option<GgufMeta> {
    let f = File::open(path).ok()?;
    let mut r = BufReader::with_capacity(64 * 1024, f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let version = read_u32(&mut r)?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let _tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?.min(4096); // safety bound

    let mut meta = GgufMeta::default();
    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r)?;
        let val_type = read_u32(&mut r)?;
        match val_type {
            8 => {
                // STRING
                if key == "general.architecture" {
                    meta.architecture = Some(read_gguf_string(&mut r)?);
                } else if !skip_gguf_value(&mut r, 8, 0) {
                    break;
                }
            }
            4 => {
                // UINT32
                let v = read_u32(&mut r)?;
                if key == "general.file_type" {
                    meta.quantization = Some(gguf_file_type_name(v).to_string());
                } else if key.ends_with(".context_length") {
                    meta.context_length = Some(v as u64);
                }
            }
            10 => {
                // UINT64
                let v = read_u64(&mut r)?;
                if key.ends_with(".context_length") {
                    meta.context_length = Some(v);
                }
            }
            _ => {
                if !skip_gguf_value(&mut r, val_type, 0) {
                    break;
                }
            }
        }
        // Stop immediately once all desired fields are found (avoids walking huge tokenizer arrays).
        if meta.architecture.is_some()
            && meta.quantization.is_some()
            && meta.context_length.is_some()
        {
            break;
        }
    }
    Some(meta)
}

fn read_u32<R: Read>(r: &mut R) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Option<String> {
    let len = read_u64(r)? as usize;
    if len > 4 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// Skip `n` bytes using `BufReader::seek_relative` so in-buffer skips never discard the buffer
/// or trigger `lseek` + `read` syscall pairs (critical when skipping 150k+ tokenizer strings).
fn skip_bytes<R: Read + Seek>(r: &mut BufReader<R>, n: u64) -> bool {
    let Ok(delta) = i64::try_from(n) else {
        return false;
    };
    r.seek_relative(delta).is_ok()
}

fn skip_gguf_value<R: Read + Seek>(r: &mut BufReader<R>, val_type: u32, depth: usize) -> bool {
    if depth > 4 {
        return false;
    }
    match val_type {
        0 | 1 | 7 => skip_bytes(r, 1), // u8, i8, bool
        2 | 3 => skip_bytes(r, 2),     // u16, i16
        4 | 5 | 6 => skip_bytes(r, 4), // u32, i32, f32
        10 | 11 | 12 => skip_bytes(r, 8),
        8 => {
            let Some(len) = read_u64(r) else {
                return false;
            };
            if len > 64 * 1024 * 1024 {
                return false;
            }
            skip_bytes(r, len)
        }
        9 => {
            // ARRAY
            let Some(elem_type) = read_u32(r) else {
                return false;
            };
            let Some(count) = read_u64(r) else {
                return false;
            };
            if count > 2_000_000 {
                return false;
            }
            // Fast path for fixed-width arrays
            let fixed = match elem_type {
                0 | 1 | 7 => Some(1u64),
                2 | 3 => Some(2),
                4 | 5 | 6 => Some(4),
                10 | 11 | 12 => Some(8),
                _ => None,
            };
            if let Some(w) = fixed {
                return skip_bytes(r, count.saturating_mul(w));
            }
            for _ in 0..count {
                if !skip_gguf_value(r, elem_type, depth + 1) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

fn gguf_file_type_name(ft: u32) -> &'static str {
    match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => "GGUF",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parses_synthetic_gguf_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.gguf");
        let mut f = File::create(&path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap(); // version 3
        f.write_all(&0u64.to_le_bytes()).unwrap(); // tensor count
        f.write_all(&3u64.to_le_bytes()).unwrap(); // 3 KV pairs

        let write_str = |f: &mut File, s: &str| {
            f.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
            f.write_all(s.as_bytes()).unwrap();
        };

        // 1) general.architecture = "qwen2"
        write_str(&mut f, "general.architecture");
        f.write_all(&8u32.to_le_bytes()).unwrap();
        write_str(&mut f, "qwen2");

        // 2) general.file_type = 15 (Q4_K_M)
        write_str(&mut f, "general.file_type");
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&15u32.to_le_bytes()).unwrap();

        // 3) qwen2.context_length = 32768
        write_str(&mut f, "qwen2.context_length");
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&32768u32.to_le_bytes()).unwrap();
        drop(f);

        let hw = HardwareInfo::probe(0.75);
        let insp = inspect_local_path(&path, &hw);
        assert_eq!(insp.format, ModelFormat::Gguf);
        assert_eq!(insp.architecture.as_deref(), Some("qwen2"));
        assert_eq!(insp.quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(insp.context_length, Some(32768));
    }

    #[test]
    fn skips_large_string_array_fast_with_seek_relative() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("big_vocab.gguf");
        let mut f = File::create(&path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&0u64.to_le_bytes()).unwrap();
        f.write_all(&4u64.to_le_bytes()).unwrap(); // 4 KV pairs

        let write_str = |f: &mut File, s: &str| {
            f.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
            f.write_all(s.as_bytes()).unwrap();
        };

        // 1) Large string array BEFORE the desired keys to exercise skip_gguf_value
        write_str(&mut f, "tokenizer.ggml.tokens");
        f.write_all(&9u32.to_le_bytes()).unwrap(); // ARRAY
        f.write_all(&8u32.to_le_bytes()).unwrap(); // STRING elem
        let count = 20_000u64;
        f.write_all(&count.to_le_bytes()).unwrap();
        for i in 0..count {
            let tok = format!("tok_{i}");
            write_str(&mut f, &tok);
        }

        // 2..4) Metadata keys after the giant array
        write_str(&mut f, "general.architecture");
        f.write_all(&8u32.to_le_bytes()).unwrap();
        write_str(&mut f, "llama");

        write_str(&mut f, "general.file_type");
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&7u32.to_le_bytes()).unwrap(); // Q8_0

        write_str(&mut f, "llama.context_length");
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&16384u32.to_le_bytes()).unwrap();
        drop(f);

        let meta = parse_gguf_header(&path).expect("should parse header");
        assert_eq!(meta.architecture.as_deref(), Some("llama"));
        assert_eq!(meta.quantization.as_deref(), Some("Q8_0"));
        assert_eq!(meta.context_length, Some(16384));
    }

    #[test]
    fn flags_nvfp4_incompatible_on_apple_silicon() {
        let hw = HardwareInfo {
            os: "macos".into(),
            arch: "aarch64".into(),
            cpu_brand: "Apple M3 Max".into(),
            total_ram_bytes: 64 * 1024 * 1024 * 1024,
            recommended_model_budget_bytes: 48 * 1024 * 1024 * 1024,
            is_apple_silicon: true,
            has_metal: true,
            has_cuda: false,
            available_backends: vec!["llama-server".into()],
        };
        let insp = inspect_remote_repo(
            "RadixArk/Qwen4-35B-A3B-NVFP4",
            &[("model.safetensors".into(), 20_000_000_000)],
            None,
            &hw,
        );
        assert_eq!(insp.format, ModelFormat::BlackfoldNvfp4);
        assert_eq!(insp.verdict, CompatibilityVerdict::Incompatible);
    }
}
