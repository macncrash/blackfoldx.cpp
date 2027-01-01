use crate::bencode::{decode_with_info_span, BValue};
use crate::merkle::{compute_file_merkle, Hash32, BLOCK_SIZE};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

pub const DEFAULT_PIECE_LENGTH: usize = 1024 * 1024; // 1 MiB (power of two >= 16 KiB)

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TorrentFileEntry {
    pub rel_path: String,
    pub length: u64,
    pub pieces_root: Option<Hash32>,
    pub piece_layer: Vec<Hash32>,
    /// Piece index start in the BEP-52 piece space (each file is piece-aligned in v2).
    pub first_piece_index: usize,
    pub piece_count: usize,
    /// Number of trailing zero padding bytes (`attr = "p"` BEP-47 pad file) included in the final
    /// v1 SHA-1 piece of this file in hybrid v1+v2 torrents.
    #[serde(default)]
    pub v1_tail_pad: usize,
}

#[derive(Debug, Clone)]
pub struct TorrentMetainfo {
    pub name: String,
    pub piece_length: usize,
    pub meta_version: u32,
    pub infohash_v2: Option<Hash32>,
    pub infohash_v1: Option<[u8; 20]>,
    pub trackers: Vec<String>,
    pub web_seeds: Vec<String>,
    pub files: Vec<TorrentFileEntry>,
    pub v1_pieces: Vec<[u8; 20]>,
    pub total_length: u64,
    pub is_multi_file: bool,
    pub raw_bencode: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MagnetUri {
    pub infohash_v2: Option<String>,
    pub infohash_v1: Option<String>,
    pub display_name: Option<String>,
    pub trackers: Vec<String>,
    pub web_seeds: Vec<String>,
}

impl TorrentMetainfo {
    /// Wire-protocol 20-byte infohash: v1 if present, else truncated SHA-256 v2 infohash per BEP-52.
    pub fn wire_infohash(&self) -> [u8; 20] {
        if let Some(v1) = self.infohash_v1 {
            return v1;
        }
        let mut out = [0u8; 20];
        if let Some(v2) = self.infohash_v2 {
            out.copy_from_slice(&v2[..20]);
        }
        out
    }

    pub fn infohash_v2_hex(&self) -> String {
        self.infohash_v2
            .map(hex::encode)
            .unwrap_or_else(|| self.infohash_v1.map(hex::encode).unwrap_or_default())
    }

    pub fn infohash_v1_hex(&self) -> Option<String> {
        self.infohash_v1.map(hex::encode)
    }

    pub fn total_pieces(&self) -> usize {
        if !self.files.is_empty() && self.meta_version == 2 {
            self.files.iter().map(|f| f.piece_count).sum()
        } else if !self.v1_pieces.is_empty() {
            self.v1_pieces.len()
        } else {
            (self.total_length as usize).div_ceil(self.piece_length.max(1))
        }
    }

    pub fn magnet_uri(&self) -> String {
        let mut parts = Vec::new();
        if let Some(v2) = self.infohash_v2 {
            parts.push(format!("xt=urn:btmh:1220{}", hex::encode(v2)));
        }
        if let Some(v1) = self.infohash_v1 {
            parts.push(format!("xt=urn:btih:{}", hex::encode(v1)));
        }
        parts.push(format!("dn={}", urlencoding_simple(&self.name)));
        for tr in &self.trackers {
            parts.push(format!("tr={}", urlencoding_simple(tr)));
        }
        for ws in &self.web_seeds {
            parts.push(format!("ws={}", urlencoding_simple(ws)));
        }
        format!("magnet:?{}", parts.join("&"))
    }

    /// Deterministically generate a BEP-52 hybrid v1+v2 `.torrent` from a local model directory
    /// or single file — zero-copy (never duplicates model weights on disk).
    pub fn generate_from_path(
        name: &str,
        root_path: &Path,
        piece_length: usize,
        trackers: Vec<String>,
        web_seeds: Vec<String>,
    ) -> Result<Self> {
        if piece_length < BLOCK_SIZE || !piece_length.is_power_of_two() {
            bail!("piece_length must be a power of 2 >= 16384");
        }

        let mut collected: Vec<(String, PathBuf)> = Vec::new();
        if root_path.is_file() {
            let fname = root_path
                .file_name()
                .ok_or_else(|| anyhow!("missing filename"))?
                .to_string_lossy()
                .to_string();
            collected.push((fname, root_path.to_path_buf()));
        } else {
            collect_files_sorted(root_path, root_path, &mut collected)?;
        }
        // Sort by BEP-52 per-component byte order (matches `file tree` BTreeMap traversal!)
        collected.sort_by(|a, b| a.0.split('/').cmp(b.0.split('/')));
        if collected.is_empty() {
            bail!("no files found under {}", root_path.display());
        }

        let mut file_tree_root: BTreeMap<Vec<u8>, BValue> = BTreeMap::new();
        let mut piece_layers_dict: BTreeMap<Vec<u8>, BValue> = BTreeMap::new();
        let mut v1_files_list: Vec<BValue> = Vec::new();
        let mut v1_pieces_concat: Vec<u8> = Vec::new();
        let mut v1_pieces_vec: Vec<[u8; 20]> = Vec::new();
        let mut entries: Vec<TorrentFileEntry> = Vec::new();

        let mut total_length = 0u64;
        let mut next_piece_index = 0usize;

        for (rel_path, abs_path) in &collected {
            let merkle = compute_file_merkle(abs_path, piece_length)?;
            let piece_count = if merkle.file_len == 0 {
                0
            } else {
                (merkle.file_len as usize).div_ceil(piece_length)
            };

            // Insert into BEP-52 `file tree`
            insert_into_file_tree(
                &mut file_tree_root,
                rel_path,
                merkle.file_len,
                if merkle.file_len > 0 {
                    Some(merkle.pieces_root)
                } else {
                    None
                },
            )?;

            if !merkle.piece_layer.is_empty() {
                let mut concat = Vec::with_capacity(merkle.piece_layer.len() * 32);
                for h in &merkle.piece_layer {
                    concat.extend_from_slice(h);
                }
                piece_layers_dict.insert(merkle.pieces_root.to_vec(), BValue::Bytes(concat));
            }

            // Hybrid v1 file entry (aligned on piece boundary with pad files per BEP-52)
            let path_components: Vec<BValue> = rel_path
                .split('/')
                .map(|c| BValue::Bytes(c.as_bytes().to_vec()))
                .collect();
            let mut fdict = BTreeMap::new();
            fdict.insert(b"length".to_vec(), BValue::Int(merkle.file_len as i64));
            fdict.insert(b"path".to_vec(), BValue::List(path_components));
            v1_files_list.push(BValue::Dict(fdict));

            // Hash v1 SHA-1 pieces aligned to piece boundary (padding remainder with zeros)
            if merkle.file_len > 0 {
                let mut f = std::fs::File::open(abs_path)?;
                let mut buf = vec![0u8; piece_length];
                let mut remaining = merkle.file_len as usize;
                while remaining > 0 {
                    let want = remaining.min(piece_length);
                    f.read_exact(&mut buf[..want])?;
                    if want < piece_length {
                        buf[want..].fill(0);
                    }
                    // For hybrid BEP-52 alignment, non-final files pad to piece_length
                    let hash_slice = if want < piece_length && abs_path != &collected.last().unwrap().1 {
                        &buf[..piece_length]
                    } else {
                        &buf[..want]
                    };
                    let sha1_hash: [u8; 20] = Sha1::digest(hash_slice).into();
                    v1_pieces_concat.extend_from_slice(&sha1_hash);
                    v1_pieces_vec.push(sha1_hash);
                    remaining -= want;
                }

                // Add BEP-47 pad file if not the last file and not piece-aligned
                let rem = (merkle.file_len as usize) % piece_length;
                if rem != 0 && abs_path != &collected.last().unwrap().1 {
                    let pad_len = piece_length - rem;
                    let mut pdict = BTreeMap::new();
                    pdict.insert(b"attr".to_vec(), BValue::Bytes(b"p".to_vec()));
                    pdict.insert(b"length".to_vec(), BValue::Int(pad_len as i64));
                    pdict.insert(
                        b"path".to_vec(),
                        BValue::List(vec![
                            BValue::Bytes(b".pad".to_vec()),
                            BValue::Bytes(pad_len.to_string().into_bytes()),
                        ]),
                    );
                    v1_files_list.push(BValue::Dict(pdict));
                }
            }

            let v1_tail_pad = if merkle.file_len > 0 && abs_path != &collected.last().unwrap().1 {
                let rem = (merkle.file_len as usize) % piece_length;
                if rem != 0 {
                    piece_length - rem
                } else {
                    0
                }
            } else {
                0
            };

            entries.push(TorrentFileEntry {
                rel_path: rel_path.clone(),
                length: merkle.file_len,
                pieces_root: if merkle.file_len > 0 {
                    Some(merkle.pieces_root)
                } else {
                    None
                },
                piece_layer: merkle.piece_layer,
                first_piece_index: next_piece_index,
                piece_count,
                v1_tail_pad,
            });
            next_piece_index += piece_count;
            total_length = total_length.saturating_add(merkle.file_len);
        }

        let mut info = BTreeMap::new();
        info.insert(b"file tree".to_vec(), BValue::Dict(file_tree_root));
        info.insert(b"files".to_vec(), BValue::List(v1_files_list));
        info.insert(b"meta version".to_vec(), BValue::Int(2));
        info.insert(b"name".to_vec(), BValue::Bytes(name.as_bytes().to_vec()));
        info.insert(b"piece length".to_vec(), BValue::Int(piece_length as i64));
        info.insert(b"pieces".to_vec(), BValue::Bytes(v1_pieces_concat));

        let info_encoded = BValue::Dict(info.clone()).encode();
        let infohash_v2: Hash32 = Sha256::digest(&info_encoded).into();
        let infohash_v1: [u8; 20] = Sha1::digest(&info_encoded).into();

        let mut root = BTreeMap::new();
        if let Some(first_tr) = trackers.first() {
            root.insert(
                b"announce".to_vec(),
                BValue::Bytes(first_tr.as_bytes().to_vec()),
            );
        }
        if !trackers.is_empty() {
            let tiers: Vec<BValue> = trackers
                .iter()
                .map(|t| BValue::List(vec![BValue::Bytes(t.as_bytes().to_vec())]))
                .collect();
            root.insert(b"announce-list".to_vec(), BValue::List(tiers));
        }
        if !web_seeds.is_empty() {
            let urls: Vec<BValue> = web_seeds
                .iter()
                .map(|u| BValue::Bytes(u.as_bytes().to_vec()))
                .collect();
            root.insert(b"url-list".to_vec(), BValue::List(urls));
        }
        root.insert(
            b"created by".to_vec(),
            BValue::Bytes(b"blackfold-service/0.1".to_vec()),
        );
        root.insert(b"info".to_vec(), BValue::Dict(info));
        root.insert(b"piece layers".to_vec(), BValue::Dict(piece_layers_dict));

        let raw_bencode = BValue::Dict(root).encode();

        Ok(Self {
            name: name.to_string(),
            piece_length,
            meta_version: 2,
            infohash_v2: Some(infohash_v2),
            infohash_v1: Some(infohash_v1),
            trackers,
            web_seeds,
            files: entries,
            v1_pieces: v1_pieces_vec,
            total_length,
            is_multi_file: true,
            raw_bencode,
        })
    }

    /// Parse a `.torrent` file (BEP-52 v2, hybrid v1+v2, or legacy v1).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (root, info_span) = decode_with_info_span(bytes).context("decoding torrent bencode")?;
        let (span_start, span_end) = info_span.ok_or_else(|| anyhow!("torrent missing 'info' dictionary"))?;
        let info_bytes = &bytes[span_start..span_end];
        let info = root
            .dict_get(b"info")
            .ok_or_else(|| anyhow!("torrent missing 'info' dict"))?;

        let name = info
            .dict_get(b"name")
            .and_then(BValue::as_str)
            .ok_or_else(|| anyhow!("torrent missing 'info.name'"))?
            .to_string();
        let piece_length_i64 = info
            .dict_get(b"piece length")
            .and_then(BValue::as_int)
            .ok_or_else(|| anyhow!("torrent missing 'info.piece length'"))?;
        if piece_length_i64 < (BLOCK_SIZE as i64)
            || piece_length_i64 > (64 * 1024 * 1024)
            || !(piece_length_i64 as usize).is_power_of_two()
        {
            bail!("invalid piece length {piece_length_i64} (must be power of 2 in [16 KiB, 64 MiB])");
        }
        let piece_length = piece_length_i64 as usize;

        let meta_version = info
            .dict_get(b"meta version")
            .and_then(BValue::as_int)
            .unwrap_or(1) as u32;

        let infohash_v2 = if meta_version == 2 {
            Some(Sha256::digest(info_bytes).into())
        } else {
            None
        };

        let mut v1_pieces = Vec::new();
        let infohash_v1 = if let Some(pieces_raw) = info.dict_get(b"pieces").and_then(BValue::as_bytes) {
            if pieces_raw.len() % 20 != 0 {
                bail!("invalid v1 pieces byte length");
            }
            for chunk in pieces_raw.chunks_exact(20) {
                let mut h = [0u8; 20];
                h.copy_from_slice(chunk);
                v1_pieces.push(h);
            }
            Some(Sha1::digest(info_bytes).into())
        } else {
            None
        };

        let mut trackers = Vec::new();
        if let Some(a) = root.dict_get(b"announce").and_then(BValue::as_str) {
            trackers.push(a.to_string());
        }
        if let Some(tiers) = root.dict_get(b"announce-list").and_then(BValue::as_list) {
            for tier in tiers {
                if let Some(urls) = tier.as_list() {
                    for u in urls {
                        if let Some(s) = u.as_str() {
                            if !trackers.contains(&s.to_string()) {
                                trackers.push(s.to_string());
                            }
                        }
                    }
                }
            }
        }

        let mut web_seeds = Vec::new();
        if let Some(ws) = root.dict_get(b"url-list") {
            if let Some(s) = ws.as_str() {
                web_seeds.push(s.to_string());
            } else if let Some(list) = ws.as_list() {
                for item in list {
                    if let Some(s) = item.as_str() {
                        web_seeds.push(s.to_string());
                    }
                }
            }
        }

        // Piece layers map (root -> Vec<Hash32>)
        let mut layers_map: BTreeMap<Hash32, Vec<Hash32>> = BTreeMap::new();
        if let Some(pl) = root.dict_get(b"piece layers").and_then(BValue::as_dict) {
            for (k, v) in pl {
                if k.len() == 32 {
                    if let Some(raw) = v.as_bytes() {
                        if raw.len() % 32 == 0 {
                            let mut root_hash = [0u8; 32];
                            root_hash.copy_from_slice(k);
                            let hashes: Vec<Hash32> = raw
                                .chunks_exact(32)
                                .map(|c| {
                                    let mut h = [0u8; 32];
                                    h.copy_from_slice(c);
                                    h
                                })
                                .collect();
                            layers_map.insert(root_hash, hashes);
                        }
                    }
                }
            }
        }

        // Parse BEP-47 padding lengths from `info.files` (when present in hybrid v1+v2 or padded v1 torrents)
        // so v1 SHA-1 verification accurately zero-pads the final piece of each padded file.
        let mut v1_pad_by_path: BTreeMap<String, usize> = BTreeMap::new();
        if let Some(v1_files) = info.dict_get(b"files").and_then(BValue::as_list) {
            let mut last_real_path: Option<String> = None;
            for f in v1_files {
                let is_pad = f.dict_get(b"attr").and_then(BValue::as_str) == Some("p")
                    || f.dict_get(b"path")
                        .and_then(BValue::as_list)
                        .and_then(|l| l.first())
                        .and_then(BValue::as_str)
                        == Some(".pad");
                if is_pad {
                    if let (Some(prev), Some(pad_len)) = (
                        last_real_path.as_ref(),
                        f.dict_get(b"length").and_then(BValue::as_int),
                    ) {
                        if pad_len > 0 && (pad_len as usize) < piece_length {
                            v1_pad_by_path.insert(prev.clone(), pad_len as usize);
                        }
                    }
                    last_real_path = None;
                } else {
                    let comps: Vec<String> = f
                        .dict_get(b"path")
                        .and_then(BValue::as_list)
                        .unwrap_or(&[])
                        .iter()
                        .filter_map(|c| c.as_str().map(String::from))
                        .collect();
                    last_real_path = Some(comps.join("/"));
                }
            }
        }

        let mut files = Vec::new();
        let mut total_length = 0u64;
        let mut next_piece_index = 0usize;
        let is_multi_file =
            info.dict_get(b"file tree").is_some() || info.dict_get(b"files").is_some();

        if let Some(ft) = info.dict_get(b"file tree").and_then(BValue::as_dict) {
            walk_file_tree(
                ft,
                "",
                piece_length,
                &layers_map,
                &mut files,
                &mut total_length,
                &mut next_piece_index,
            )?;
            for entry in &mut files {
                if let Some(&pad) = v1_pad_by_path.get(&entry.rel_path) {
                    entry.v1_tail_pad = pad;
                }
            }
        } else if let Some(v1_files) = info.dict_get(b"files").and_then(BValue::as_list) {
            for f in v1_files {
                // Skip BEP-47 padding files
                if f.dict_get(b"attr").and_then(BValue::as_str) == Some("p") {
                    continue;
                }
                let len_i64 = f
                    .dict_get(b"length")
                    .and_then(BValue::as_int)
                    .ok_or_else(|| anyhow!("v1 file entry missing length"))?;
                if !(0..=(4i64 << 40)).contains(&len_i64) {
                    bail!("invalid negative or oversized file length {len_i64}");
                }
                let len = len_i64 as u64;
                let comps: Vec<String> = f
                    .dict_get(b"path")
                    .and_then(BValue::as_list)
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(|c| c.as_str().map(String::from))
                    .collect();
                let rel_path = comps.join("/");
                validate_safe_rel_path(&rel_path)?;
                let pc = (len as usize).div_ceil(piece_length);
                let v1_tail_pad = v1_pad_by_path.get(&rel_path).copied().unwrap_or(0);
                files.push(TorrentFileEntry {
                    rel_path,
                    length: len,
                    pieces_root: None,
                    piece_layer: Vec::new(),
                    first_piece_index: next_piece_index,
                    piece_count: pc,
                    v1_tail_pad,
                });
                next_piece_index += pc;
                total_length = total_length.saturating_add(len);
            }
        } else if let Some(len_i64) = info.dict_get(b"length").and_then(BValue::as_int) {
            if !(0..=(4i64 << 40)).contains(&len_i64) {
                bail!("invalid negative or oversized single-file length {len_i64}");
            }
            let len = len_i64 as u64;
            validate_safe_rel_path(&name)?;
            let pc = (len as usize).div_ceil(piece_length);
            files.push(TorrentFileEntry {
                rel_path: name.clone(),
                length: len,
                pieces_root: None,
                piece_layer: Vec::new(),
                first_piece_index: 0,
                piece_count: pc,
                v1_tail_pad: 0,
            });
            total_length = len;
        }

        if files.is_empty() || total_length == 0 {
            bail!("torrent contains no downloadable files");
        }
        // Validate piece layers match piece counts upfront so downloader never panics
        for f in &files {
            if !f.piece_layer.is_empty() && f.piece_layer.len() != f.piece_count {
                bail!(
                    "piece layer length mismatch for {} (expected {}, got {})",
                    f.rel_path,
                    f.piece_count,
                    f.piece_layer.len()
                );
            }
        }

        Ok(Self {
            name,
            piece_length,
            meta_version,
            infohash_v2,
            infohash_v1,
            trackers,
            web_seeds,
            files,
            v1_pieces,
            total_length,
            is_multi_file,
            raw_bencode: bytes.to_vec(),
        })
    }
}

impl MagnetUri {
    pub fn parse(uri: &str) -> Result<Self> {
        let rest = uri
            .trim()
            .strip_prefix("magnet:?")
            .ok_or_else(|| anyhow!("invalid magnet URI (must start with magnet:?)"))?;
        let mut infohash_v2 = None;
        let mut infohash_v1 = None;
        let mut display_name = None;
        let mut trackers = Vec::new();
        let mut web_seeds = Vec::new();

        for pair in rest.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                let decoded = urldecode_simple(v);
                match k {
                    "xt" => {
                        if let Some(h) = decoded.strip_prefix("urn:btmh:1220") {
                            if h.len() == 64 && h.chars().all(|c| c.is_ascii_hexdigit()) {
                                infohash_v2 = Some(h.to_ascii_lowercase());
                            }
                        } else if let Some(h) = decoded.strip_prefix("urn:btih:") {
                            if h.len() == 40 && h.chars().all(|c| c.is_ascii_hexdigit()) {
                                infohash_v1 = Some(h.to_ascii_lowercase());
                            }
                        }
                    }
                    "dn" => display_name = Some(decoded),
                    "tr" => trackers.push(decoded),
                    "ws" => web_seeds.push(decoded),
                    _ => {}
                }
            }
        }

        if infohash_v2.is_none() && infohash_v1.is_none() {
            bail!("magnet URI missing valid btih or btmh infohash");
        }
        Ok(Self {
            infohash_v2,
            infohash_v1,
            display_name,
            trackers,
            web_seeds,
        })
    }
}

fn collect_files_sorted(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<()> {
    for entry in std::fs::read_dir(dir)?.flatten() {
        let path = entry.path();
        let fname = entry.file_name().to_string_lossy().to_string();
        // Exclude dotfiles, temp parts, and local per-machine profile.toml so infohashes are reproducible!
        if fname.starts_with('.') || fname.ends_with(".bfpart") || fname.eq_ignore_ascii_case("profile.toml") {
            continue;
        }
        // Security: never follow symlinks into arbitrary host paths when generating torrents
        let meta = std::fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_files_sorted(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)?
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
    Ok(())
}

fn insert_into_file_tree(
    tree: &mut BTreeMap<Vec<u8>, BValue>,
    rel_path: &str,
    length: u64,
    pieces_root: Option<Hash32>,
) -> Result<()> {
    let parts: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        bail!("empty rel_path");
    }
    insert_parts(tree, &parts, length, pieces_root)
}

fn insert_parts(
    map: &mut BTreeMap<Vec<u8>, BValue>,
    parts: &[&str],
    length: u64,
    pieces_root: Option<Hash32>,
) -> Result<()> {
    let key = parts[0].as_bytes().to_vec();
    if parts.len() == 1 {
        let mut meta = BTreeMap::new();
        meta.insert(b"length".to_vec(), BValue::Int(length as i64));
        if let Some(root) = pieces_root {
            meta.insert(b"pieces root".to_vec(), BValue::Bytes(root.to_vec()));
        }
        let mut leaf = BTreeMap::new();
        leaf.insert(Vec::new(), BValue::Dict(meta));
        map.insert(key, BValue::Dict(leaf));
        return Ok(());
    }
    let entry = map
        .entry(key)
        .or_insert_with(|| BValue::Dict(BTreeMap::new()));
    match entry {
        BValue::Dict(sub) => insert_parts(sub, &parts[1..], length, pieces_root),
        _ => bail!("path collision in BEP-52 file tree"),
    }
}

fn walk_file_tree(
    map: &BTreeMap<Vec<u8>, BValue>,
    prefix: &str,
    piece_length: usize,
    layers_map: &BTreeMap<Hash32, Vec<Hash32>>,
    out: &mut Vec<TorrentFileEntry>,
    total_length: &mut u64,
    next_piece_index: &mut usize,
) -> Result<()> {
    for (k, v) in map {
        let Some(sub) = v.as_dict() else {
            continue;
        };
        if k.is_empty() {
            // Leaf file metadata dict
            validate_safe_rel_path(prefix)?;
            let length_i64 = sub
                .get(&b"length"[..])
                .and_then(BValue::as_int)
                .ok_or_else(|| anyhow!("BEP-52 file entry '{prefix}' missing length"))?;
            if !(0..=(4i64 << 40)).contains(&length_i64) {
                bail!("invalid negative or oversized file length {length_i64} for '{prefix}'");
            }
            let length = length_i64 as u64;
            let pieces_root = sub
                .get(&b"pieces root"[..])
                .and_then(BValue::as_bytes)
                .and_then(|b| {
                    if b.len() == 32 {
                        let mut h = [0u8; 32];
                        h.copy_from_slice(b);
                        Some(h)
                    } else {
                        None
                    }
                });
            let piece_layer = pieces_root
                .and_then(|r| layers_map.get(&r).cloned())
                .unwrap_or_default();
            let piece_count = if length == 0 {
                0
            } else {
                (length as usize).div_ceil(piece_length)
            };
            out.push(TorrentFileEntry {
                rel_path: prefix.to_string(),
                length,
                pieces_root,
                piece_layer,
                first_piece_index: *next_piece_index,
                piece_count,
                v1_tail_pad: 0,
            });
            *next_piece_index += piece_count;
            *total_length = total_length.saturating_add(length);
        } else {
            let seg = std::str::from_utf8(k)?;
            let next_prefix = if prefix.is_empty() {
                seg.to_string()
            } else {
                format!("{prefix}/{seg}")
            };
            walk_file_tree(
                sub,
                &next_prefix,
                piece_length,
                layers_map,
                out,
                total_length,
                next_piece_index,
            )?;
        }
    }
    Ok(())
}

pub fn validate_safe_rel_path(rel: &str) -> Result<()> {
    if rel.is_empty() || rel.starts_with('/') || rel.starts_with('\\') {
        bail!("unsafe torrent file path '{rel}'");
    }
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(_) => {}
            _ => bail!("unsafe traversal component in torrent file path '{rel}'"),
        }
    }
    Ok(())
}

fn urlencoding_simple(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn urldecode_simple(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(val) = u8::from_str_radix(
                std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or(""),
                16,
            ) {
                out.push(val);
                i += 3;
                continue;
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_and_parses_deterministic_bep52_hybrid_torrent() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), b"{\"model_type\":\"qwen2\"}").unwrap();
        let weights: Vec<u8> = (0..90_000).map(|i| (i % 199) as u8).collect();
        std::fs::write(dir.path().join("model.gguf"), &weights).unwrap();

        let t1 = TorrentMetainfo::generate_from_path(
            "qwen2.5-0.5b",
            dir.path(),
            32 * 1024,
            vec!["udp://tracker.pirateface.co:6969/announce".into()],
            vec!["https://huggingface.co/test/repo/resolve/main/".into()],
        )
        .unwrap();

        let t2 = TorrentMetainfo::from_bytes(&t1.raw_bencode).unwrap();
        assert_eq!(t1.infohash_v2, t2.infohash_v2);
        assert_eq!(t1.infohash_v1, t2.infohash_v1);
        assert_eq!(t2.meta_version, 2);
        assert_eq!(t2.files.len(), 2);
        assert_eq!(t2.total_length, t1.total_length);

        let mag = MagnetUri::parse(&t1.magnet_uri()).unwrap();
        assert_eq!(mag.infohash_v2.as_deref(), Some(t1.infohash_v2_hex().as_str()));
        assert_eq!(mag.trackers.len(), 1);
        assert_eq!(mag.web_seeds.len(), 1);
    }
}
