//! BEP-52 (BitTorrent v2) SHA-256 Merkle tree computation & verification.
//!
//! Per BEP-52:
//! - Files are split into 16 KiB (`16384` byte) leaf blocks.
//! - Each leaf is `SHA-256(block)`.
//! - Padding at the leaf layer uses `[0u8; 32]`.
//! - Padding at height `h` (e.g. piece layer where `h = log2(piece_length / 16384)`) uses the
//!   hash of an all-zero subtree of height `h`: `pad(0) = [0u8; 32]`, `pad(k+1) = SHA256(pad(k) || pad(k))`.
//! - Internal nodes are `SHA-256(left_32 || right_32)`.

use anyhow::{bail, Result};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

pub const BLOCK_SIZE: usize = 16 * 1024;
pub type Hash32 = [u8; 32];

#[derive(Debug, Clone)]
pub struct FileMerkle {
    pub file_len: u64,
    pub pieces_root: Hash32,
    /// One 32-byte hash per piece (empty if `file_len <= piece_length`).
    pub piece_layer: Vec<Hash32>,
}

/// BEP-52 padding hash for an empty subtree of `height` levels above 16 KiB leaves.
/// `height = 0` -> `[0u8; 32]`; `height = k` -> `SHA256(pad(k-1) || pad(k-1))`.
pub fn zero_subtree_hash(height: u32) -> Hash32 {
    let mut h = [0u8; 32];
    for _ in 0..height {
        let mut hasher = Sha256::new();
        hasher.update(h);
        hasher.update(h);
        h = hasher.finalize().into();
    }
    h
}

/// Compute the BEP-52 Merkle root and piece-layer hashes for an on-disk file.
pub fn compute_file_merkle(path: &Path, piece_length: usize) -> Result<FileMerkle> {
    if piece_length < BLOCK_SIZE || !piece_length.is_power_of_two() {
        bail!("BEP-52 piece_length must be a power of two >= 16384, got {piece_length}");
    }
    let blocks_per_piece = piece_length / BLOCK_SIZE;
    let piece_height = blocks_per_piece.trailing_zeros();

    let mut f = std::fs::File::open(path)?;
    let file_len = f.metadata()?.len();
    if file_len == 0 {
        return Ok(FileMerkle {
            file_len: 0,
            pieces_root: [0u8; 32],
            piece_layer: Vec::new(),
        });
    }

    let mut piece_hashes: Vec<Hash32> = Vec::new();
    let mut block_buf = vec![0u8; BLOCK_SIZE];
    let mut piece_leaves: Vec<Hash32> = Vec::with_capacity(blocks_per_piece);

    loop {
        let n = read_full_or_eof(&mut f, &mut block_buf)?;
        if n == 0 {
            break;
        }
        let leaf: Hash32 = Sha256::digest(&block_buf[..n]).into();
        piece_leaves.push(leaf);
        if piece_leaves.len() == blocks_per_piece {
            piece_hashes.push(merkle_root_with_pad(&piece_leaves, blocks_per_piece, [0u8; 32]));
            piece_leaves.clear();
        }
    }

    if !piece_leaves.is_empty() {
        if piece_hashes.is_empty() {
            // File fits inside a single piece: pad leaf layer only to next power of 2 of actual blocks.
            let target = piece_leaves.len().next_power_of_two();
            let root = merkle_root_with_pad(&piece_leaves, target, [0u8; 32]);
            return Ok(FileMerkle {
                file_len,
                pieces_root: root,
                piece_layer: Vec::new(),
            });
        } else {
            // Final partial piece of a multi-piece file: pad leaf layer to full blocks_per_piece.
            piece_hashes.push(merkle_root_with_pad(&piece_leaves, blocks_per_piece, [0u8; 32]));
        }
    }

    if piece_hashes.len() == 1 {
        return Ok(FileMerkle {
            file_len,
            pieces_root: piece_hashes[0],
            piece_layer: Vec::new(),
        });
    }

    // Pad piece layer with BEP-52 zero-subtree hash at `piece_height`!
    let piece_pad = zero_subtree_hash(piece_height);
    let root = merkle_root_with_pad(
        &piece_hashes,
        piece_hashes.len().next_power_of_two(),
        piece_pad,
    );
    Ok(FileMerkle {
        file_len,
        pieces_root: root,
        piece_layer: piece_hashes,
    })
}

/// Compute the BEP-52 hash for a single piece payload in memory.
pub fn compute_piece_hash(
    piece_bytes: &[u8],
    piece_length: usize,
    is_only_piece: bool,
) -> Result<Hash32> {
    if piece_length < BLOCK_SIZE || !piece_length.is_power_of_two() {
        bail!("invalid piece_length {piece_length}");
    }
    if piece_bytes.is_empty() {
        return Ok([0u8; 32]);
    }
    let blocks_per_piece = piece_length / BLOCK_SIZE;
    let leaves: Vec<Hash32> = piece_bytes
        .chunks(BLOCK_SIZE)
        .map(|chunk| Sha256::digest(chunk).into())
        .collect();
    let target = if is_only_piece {
        leaves.len().next_power_of_two()
    } else {
        blocks_per_piece
    };
    Ok(merkle_root_with_pad(&leaves, target, [0u8; 32]))
}

/// Verify that a list of piece-layer hashes reduces to `expected_root` under BEP-52 padding.
pub fn verify_piece_layer(
    piece_layer: &[Hash32],
    piece_length: usize,
    expected_root: &Hash32,
) -> bool {
    if piece_layer.is_empty() || piece_length < BLOCK_SIZE || !piece_length.is_power_of_two() {
        return false;
    }
    let piece_height = (piece_length / BLOCK_SIZE).trailing_zeros();
    let piece_pad = zero_subtree_hash(piece_height);
    let root = merkle_root_with_pad(
        piece_layer,
        piece_layer.len().next_power_of_two(),
        piece_pad,
    );
    &root == expected_root
}

/// Reduce `nodes` padded to `padded_len` using `pad_hash` into a SHA-256 Merkle root.
pub fn merkle_root_with_pad(nodes: &[Hash32], padded_len: usize, pad_hash: Hash32) -> Hash32 {
    if nodes.is_empty() {
        return [0u8; 32];
    }
    let target = padded_len.max(nodes.len()).next_power_of_two();
    let mut layer = Vec::with_capacity(target);
    layer.extend_from_slice(nodes);
    layer.resize(target, pad_hash);

    while layer.len() > 1 {
        let mut next = Vec::with_capacity(layer.len() / 2);
        for pair in layer.chunks_exact(2) {
            let mut h = Sha256::new();
            h.update(pair[0]);
            h.update(pair[1]);
            next.push(h.finalize().into());
        }
        layer = next;
    }
    layer[0]
}

fn read_full_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut read_total = 0;
    while read_total < buf.len() {
        match r.read(&mut buf[read_total..]) {
            Ok(0) => break,
            Ok(n) => read_total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(read_total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn single_block_merkle_root_equals_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("small.bin");
        let data = b"hello blackfold bep-52";
        std::fs::write(&p, data).unwrap();
        let m = compute_file_merkle(&p, 32 * 1024).unwrap();
        let expected: Hash32 = Sha256::digest(data).into();
        assert_eq!(m.pieces_root, expected);
        assert!(m.piece_layer.is_empty());
    }

    #[test]
    fn multi_piece_non_power_of_two_matches_bep52_zero_subtree_padding() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("weights.bin");
        let piece_len = 32 * 1024; // 2 blocks per piece -> height = 1
        let payload: Vec<u8> = (0..(piece_len * 2 + 5000)).map(|i| (i % 251) as u8).collect();
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&payload).unwrap();
        drop(f);

        let m = compute_file_merkle(&p, piece_len).unwrap();
        assert_eq!(m.piece_layer.len(), 3);
        assert!(verify_piece_layer(&m.piece_layer, piece_len, &m.pieces_root));

        // Manually verify against the exact BEP-52 formula:
        // pad_height_1 = SHA256(0^32 || 0^32) (NOT 0^32!)
        let mut h_pad = Sha256::new();
        h_pad.update([0u8; 32]);
        h_pad.update([0u8; 32]);
        let pad1: Hash32 = h_pad.finalize().into();
        assert_ne!(pad1, [0u8; 32]);

        let mut left_h = Sha256::new();
        left_h.update(m.piece_layer[0]);
        left_h.update(m.piece_layer[1]);
        let left: Hash32 = left_h.finalize().into();

        let mut right_h = Sha256::new();
        right_h.update(m.piece_layer[2]);
        right_h.update(pad1);
        let right: Hash32 = right_h.finalize().into();

        let mut root_h = Sha256::new();
        root_h.update(left);
        root_h.update(right);
        let expected_root: Hash32 = root_h.finalize().into();
        assert_eq!(m.pieces_root, expected_root);

        for (idx, chunk) in payload.chunks(piece_len).enumerate() {
            let h = compute_piece_hash(chunk, piece_len, false).unwrap();
            assert_eq!(h, m.piece_layer[idx]);
        }
    }
}
