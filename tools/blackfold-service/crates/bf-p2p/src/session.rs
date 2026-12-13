//! Native BEP-52 zero-copy SeederEngine and Swarm + BEP-19 WebSeed Downloader.

use crate::merkle::{compute_piece_hash, verify_piece_layer};
use crate::metainfo::{TorrentFileEntry, TorrentMetainfo, DEFAULT_PIECE_LENGTH};
use crate::tracker::{announce_tracker, AnnounceParams};
use crate::wire::{
    fetch_piece_from_peer, generate_peer_id, handle_inbound_peer, make_seeded_torrent,
    SeededTorrent,
};
use anyhow::{anyhow, bail, Context, Result};
use bf_common::ipc::{P2pStatusInfo, P2pTorrentStatus};
use reqwest::header::RANGE;
use sha1::{Digest as Sha1Digest, Sha1};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokio::fs::OpenOptions;
use tokio::io::{AsyncSeekExt, AsyncWriteExt, SeekFrom};
use tokio::net::TcpListener;
use tokio::sync::{RwLock, Semaphore};

pub const PIRATEFACE_TRACKER: &str = "udp://tracker.pirateface.co:6969/announce";
pub const OPENFACE_TRACKER: &str = "udp://tracker.openface.co:6969/announce";
const MAX_CONCURRENT_PEERS: usize = 64;

pub struct SeederEngine {
    peer_id: [u8; 20],
    torrents: Arc<RwLock<HashMap<[u8; 20], Arc<SeededTorrent>>>>,
    seeding_enabled: Arc<AtomicBool>,
    pirateface_enabled: Arc<AtomicBool>,
    openface_enabled: Arc<AtomicBool>,
    listen_addr: Arc<RwLock<Option<SocketAddr>>>,
    listener_gen: Arc<AtomicU64>,
    max_upload_kib_s: u64,
    shutdown_tx: Arc<RwLock<Option<tokio::sync::watch::Sender<bool>>>>,
}

impl SeederEngine {
    pub fn new(
        seeding_enabled: bool,
        pirateface_enabled: bool,
        openface_enabled: bool,
        max_upload_kib_s: u64,
    ) -> Self {
        Self {
            peer_id: generate_peer_id(),
            torrents: Arc::new(RwLock::new(HashMap::new())),
            seeding_enabled: Arc::new(AtomicBool::new(seeding_enabled)),
            pirateface_enabled: Arc::new(AtomicBool::new(pirateface_enabled)),
            openface_enabled: Arc::new(AtomicBool::new(openface_enabled)),
            listen_addr: Arc::new(RwLock::new(None)),
            listener_gen: Arc::new(AtomicU64::new(0)),
            max_upload_kib_s,
            shutdown_tx: Arc::new(RwLock::new(None)),
        }
    }

    pub async fn start_listener(&self, bind_addr: &str) -> Result<SocketAddr> {
        if let Some(addr) = *self.listen_addr.read().await {
            return Ok(addr);
        }
        let listener = TcpListener::bind(bind_addr)
            .await
            .with_context(|| format!("binding BEP-52 seeder on {bind_addr}"))?;
        let local_addr = listener.local_addr()?;
        let gen = self.listener_gen.fetch_add(1, Ordering::SeqCst) + 1;
        *self.listen_addr.write().await = Some(local_addr);
        self.seeding_enabled.store(true, Ordering::Relaxed);

        let (tx, mut rx) = tokio::sync::watch::channel(false);
        *self.shutdown_tx.write().await = Some(tx);

        let torrents = self.torrents.clone();
        let peer_id = self.peer_id;
        let max_up = self.max_upload_kib_s;
        let enabled = self.seeding_enabled.clone();
        let listen_addr_slot = self.listen_addr.clone();
        let gen_counter = self.listener_gen.clone();
        let conn_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_PEERS));

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = rx.changed() => {
                        if *rx.borrow() {
                            break;
                        }
                    }
                    accepted = listener.accept() => {
                        match accepted {
                            Ok((stream, _peer)) => {
                                if !enabled.load(Ordering::Relaxed) {
                                    drop(stream);
                                    continue;
                                }
                                let Ok(permit) = conn_sem.clone().try_acquire_owned() else {
                                    drop(stream);
                                    continue;
                                };
                                let t = torrents.clone();
                                tokio::spawn(async move {
                                    let _p = permit;
                                    let _ = handle_inbound_peer(stream, peer_id, t, max_up).await;
                                });
                            }
                            Err(e) => {
                                // Never kill the seeder permanently on transient EMFILE / ECONNABORTED
                                tracing::warn!("BEP-52 accept error (backing off): {e}");
                                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                            }
                        }
                    }
                }
            }
            if gen_counter.load(Ordering::SeqCst) == gen {
                *listen_addr_slot.write().await = None;
            }
        });

        Ok(local_addr)
    }

    pub async fn stop_listener(&self) {
        self.seeding_enabled.store(false, Ordering::Relaxed);
        if let Some(tx) = self.shutdown_tx.write().await.take() {
            let _ = tx.send(true);
        }
        *self.listen_addr.write().await = None;
    }

    /// Register a local model directory for zero-copy BEP-52 hybrid seeding.
    pub async fn register_model_dir(
        &self,
        model_name: &str,
        model_path: &Path,
        piece_length: Option<usize>,
        extra_web_seeds: Vec<String>,
    ) -> Result<TorrentMetainfo> {
        let mut trackers = Vec::new();
        if self.pirateface_enabled.load(Ordering::Relaxed) {
            trackers.push(PIRATEFACE_TRACKER.to_string());
        }
        if self.openface_enabled.load(Ordering::Relaxed) {
            trackers.push(OPENFACE_TRACKER.to_string());
        }

        let name_owned = model_name.to_string();
        let path_owned = model_path.to_path_buf();
        let plen = piece_length.unwrap_or(DEFAULT_PIECE_LENGTH);
        let metainfo = tokio::task::spawn_blocking(move || {
            TorrentMetainfo::generate_from_path(&name_owned, &path_owned, plen, trackers, extra_web_seeds)
        })
        .await??;

        let seeded = make_seeded_torrent(metainfo.clone(), model_path);
        let mut map = self.torrents.write().await;
        // Drop any stale infohashes previously registered under the same model name
        map.retain(|_, v| v.metainfo.name != model_name);
        // Register both v1 infohash and truncated v2 infohash so v1 and BEP-52 v2 peers both match!
        if let Some(v1) = metainfo.infohash_v1 {
            map.insert(v1, seeded.clone());
        }
        if let Some(v2) = metainfo.infohash_v2 {
            let mut trunc = [0u8; 20];
            trunc.copy_from_slice(&v2[..20]);
            map.insert(trunc, seeded);
        }
        drop(map);

        // Fire non-blocking tracker announce when listener is active
        if let Some(addr) = *self.listen_addr.read().await {
            let trackers = metainfo.trackers.clone();
            let params = AnnounceParams {
                info_hash: metainfo.wire_infohash(),
                peer_id: self.peer_id,
                port: addr.port(),
                uploaded: 0,
                downloaded: metainfo.total_length,
                left: 0,
                event: 2,
            };
            tokio::spawn(async move {
                for tr in trackers {
                    let _ = announce_tracker(&tr, &params).await;
                }
            });
        }

        Ok(metainfo)
    }

    pub async fn unregister_model(&self, model_name: &str) -> bool {
        let mut map = self.torrents.write().await;
        let before = map.len();
        map.retain(|_, v| v.metainfo.name != model_name);
        map.len() < before
    }

    pub async fn status(&self) -> P2pStatusInfo {
        let map = self.torrents.read().await;
        let mut seen = std::collections::BTreeSet::new();
        let mut active = Vec::new();
        for t in map.values() {
            let v2 = t.metainfo.infohash_v2_hex();
            if seen.insert(v2.clone()) {
                active.push(P2pTorrentStatus {
                    name: t.metainfo.name.clone(),
                    infohash_v2: v2,
                    infohash_v1: t.metainfo.infohash_v1_hex(),
                    total_bytes: t.metainfo.total_length,
                    pieces_total: t.metainfo.total_pieces(),
                    peers_connected: t.peers_connected.load(Ordering::Relaxed),
                    bytes_uploaded: t.bytes_uploaded.load(Ordering::Relaxed),
                    magnet_uri: t.metainfo.magnet_uri(),
                });
            }
        }
        P2pStatusInfo {
            seeding_enabled: self.seeding_enabled.load(Ordering::Relaxed),
            pirateface_enabled: self.pirateface_enabled.load(Ordering::Relaxed),
            openface_enabled: self.openface_enabled.load(Ordering::Relaxed),
            listen_addr: self.listen_addr.read().await.map(|a| a.to_string()),
            active_torrents: active,
        }
    }
}

/// Download every file described in `metainfo` into `dest_dir`, using discovered swarm peers
/// and/or BEP-19 HTTP WebSeeds, verifying EVERY piece cryptographically against BEP-52 SHA-256
/// Merkle roots/piece-layers (or v1 SHA-1 fallback).
pub async fn download_from_peers_or_webseed(
    metainfo: &TorrentMetainfo,
    dest_dir: &Path,
    explicit_peers: &[SocketAddr],
) -> Result<u64> {
    std::fs::create_dir_all(dest_dir)?;
    let peer_id = generate_peer_id();
    let info_hash = metainfo.wire_infohash();

    // Verify all BEP-52 piece layers against their declared file Merkle roots upfront!
    for f in &metainfo.files {
        if !f.piece_layer.is_empty() {
            if f.piece_layer.len() != f.piece_count {
                bail!(
                    "BEP-52 piece layer count mismatch for {} (expected {}, got {})",
                    f.rel_path,
                    f.piece_count,
                    f.piece_layer.len()
                );
            }
            if let Some(root) = f.pieces_root {
                if !verify_piece_layer(&f.piece_layer, metainfo.piece_length, &root) {
                    bail!(
                        "BEP-52 Merkle piece layer failed root verification for {}",
                        f.rel_path
                    );
                }
            }
        }
    }

    // Collect swarm peers (explicit + tracker announcements)
    let mut peers: Vec<SocketAddr> = explicit_peers.to_vec();
    if peers.is_empty() {
        let params = AnnounceParams {
            info_hash,
            peer_id,
            port: 6889,
            uploaded: 0,
            downloaded: 0,
            left: metainfo.total_length,
            event: 2,
        };
        for tr in &metainfo.trackers {
            if let Ok(found) = announce_tracker(tr, &params).await {
                for p in found {
                    if !peers.contains(&p) {
                        peers.push(p);
                    }
                }
            }
        }
    }

    let http_client = reqwest::Client::builder()
        .user_agent("blackfold-service/0.1 (BEP-52/BEP-19)")
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(45))
        .build()?;

    let mut total_written = 0u64;
    for file in &metainfo.files {
        let out_path = dest_dir.join(&file.rel_path);
        if let Some(parent) = out_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        if file.length == 0 {
            tokio::fs::File::create(&out_path).await?;
            continue;
        }
        let part_path = PathBuf::from(format!("{}.bfpart", out_path.display()));
        let f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&part_path)
            .await?;
        f.set_len(file.length).await?;
        drop(f);

        for local_piece in 0..file.piece_count {
            let global_piece = file.first_piece_index + local_piece;
            let offset = (local_piece as u64) * (metainfo.piece_length as u64);
            let piece_len = (file.length - offset).min(metainfo.piece_length as u64) as usize;

            let data = fetch_verified_piece(
                metainfo,
                file,
                global_piece,
                local_piece,
                offset,
                piece_len,
                &peers,
                info_hash,
                peer_id,
                &http_client,
            )
            .await?;

            let mut wf = OpenOptions::new().write(true).open(&part_path).await?;
            wf.seek(SeekFrom::Start(offset)).await?;
            wf.write_all(&data).await?;
            wf.flush().await?;
            total_written = total_written.saturating_add(data.len() as u64);
        }

        tokio::fs::rename(&part_path, &out_path).await?;
    }

    Ok(total_written)
}

#[allow(clippy::too_many_arguments)]
async fn fetch_verified_piece(
    metainfo: &TorrentMetainfo,
    file: &TorrentFileEntry,
    global_piece: usize,
    local_piece: usize,
    offset: u64,
    piece_len: usize,
    peers: &[SocketAddr],
    info_hash: [u8; 20],
    peer_id: [u8; 20],
    http_client: &reqwest::Client,
) -> Result<Vec<u8>> {
    // 1. Try BitTorrent swarm peers first
    for &peer in peers {
        if let Ok(bytes) =
            fetch_piece_from_peer(peer, info_hash, peer_id, global_piece as u32, piece_len).await
        {
            if verify_piece_bytes(metainfo, file, global_piece, local_piece, &bytes)? {
                return Ok(bytes);
            }
        }
    }

    // 2. Fall back to BEP-19 HTTP WebSeeds (HTTPS public hosts only, strict HTTP 206 & exact length)
    for ws in &metainfo.web_seeds {
        if !is_safe_webseed_url(ws) {
            continue;
        }
        let base = ws.trim_end_matches('/');
        let url = format!("{base}/{}", file.rel_path);
        let range = format!("bytes={offset}-{}", offset + (piece_len as u64) - 1);
        if let Ok(resp) = http_client.get(&url).header(RANGE, range).send().await {
            if resp.status().as_u16() == 206 {
                if resp.content_length().map(|l| l > piece_len as u64).unwrap_or(false) {
                    continue;
                }
                if let Ok(bytes) = resp.bytes().await {
                    let vec = bytes.to_vec();
                    if vec.len() == piece_len
                        && verify_piece_bytes(metainfo, file, global_piece, local_piece, &vec)?
                    {
                        return Ok(vec);
                    }
                }
            }
        }
    }

    Err(anyhow!(
        "failed to download verified piece {} for {} from {} peers and {} web-seeds",
        global_piece,
        file.rel_path,
        peers.len(),
        metainfo.web_seeds.len()
    ))
}

fn is_safe_webseed_url(raw: &str) -> bool {
    let Ok(u) = url::Url::parse(raw) else {
        return false;
    };
    if u.scheme() != "https" {
        return false;
    }
    let Some(host) = u.host_str() else {
        return false;
    };
    // Block localhost / link-local / private IPs to prevent blind SSRF from untrusted torrents
    if host.eq_ignore_ascii_case("localhost") || host.ends_with(".local") {
        return false;
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(v4) => {
                !v4.is_loopback() && !v4.is_private() && !v4.is_link_local() && !v4.is_unspecified()
            }
            std::net::IpAddr::V6(v6) => !v6.is_loopback() && !v6.is_unspecified(),
        };
    }
    true
}

fn verify_piece_bytes(
    metainfo: &TorrentMetainfo,
    file: &TorrentFileEntry,
    global_piece: usize,
    local_piece: usize,
    bytes: &[u8],
) -> Result<bool> {
    // Prefer BEP-52 SHA-256 Merkle verification
    if !file.piece_layer.is_empty() {
        let Some(&expected) = file.piece_layer.get(local_piece) else {
            bail!("piece_layer index {local_piece} out of bounds");
        };
        let actual = compute_piece_hash(bytes, metainfo.piece_length, false)?;
        return Ok(actual == expected);
    }
    if file.piece_count == 1 {
        if let Some(expected_root) = file.pieces_root {
            let actual = compute_piece_hash(bytes, metainfo.piece_length, true)?;
            return Ok(actual == expected_root);
        }
    }
    // Fallback to v1 SHA-1 piece hash
    if let Some(expected_sha1) = metainfo.v1_pieces.get(global_piece) {
        let actual: [u8; 20] = Sha1::digest(bytes).into();
        return Ok(&actual == expected_sha1);
    }
    bail!("no cryptographic hash available to verify piece {global_piece}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn loopback_bep52_seeder_to_leecher_transfers_and_verifies_files() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();

        let cfg = b"{\"model_type\":\"qwen2\",\"hidden_size\":896}";
        let weights: Vec<u8> = (0..100_000).map(|i| ((i * 31) % 256) as u8).collect();
        std::fs::write(src_dir.path().join("config.json"), cfg).unwrap();
        std::fs::write(src_dir.path().join("model.gguf"), &weights).unwrap();

        let seeder = SeederEngine::new(true, false, false, 0);
        let addr = seeder.start_listener("127.0.0.1:0").await.unwrap();
        let meta = seeder
            .register_model_dir("test-model", src_dir.path(), Some(32 * 1024), Vec::new())
            .await
            .unwrap();

        let downloaded = download_from_peers_or_webseed(&meta, dst_dir.path(), &[addr])
            .await
            .unwrap();
        assert_eq!(downloaded, (cfg.len() + weights.len()) as u64);
        assert_eq!(std::fs::read(dst_dir.path().join("config.json")).unwrap(), cfg);
        assert_eq!(std::fs::read(dst_dir.path().join("model.gguf")).unwrap(), weights);

        let st = seeder.status().await;
        assert_eq!(st.active_torrents.len(), 1);
        assert_eq!(st.active_torrents[0].bytes_uploaded, downloaded);

        seeder.stop_listener().await;
    }
}
