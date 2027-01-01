//! Native BEP-52 zero-copy SeederEngine and concurrent Swarm + BEP-19 WebSeed Downloader.

use crate::merkle::{compute_file_merkle, compute_piece_hash, verify_piece_layer};
use crate::metainfo::{TorrentFileEntry, TorrentMetainfo, DEFAULT_PIECE_LENGTH};
use crate::tracker::{announce_tracker, AnnounceParams};
use crate::wire::{
    generate_peer_id, handle_inbound_peer, make_seeded_torrent, PeerSession, SeededTorrent,
};
use anyhow::{anyhow, bail, Context, Result};
use bf_common::ipc::{P2pStatusInfo, P2pTorrentStatus};
use reqwest::header::RANGE;
use sha1::{Digest as Sha1Digest, Sha1};
use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, RwLock, Semaphore};

pub const PIRATEFACE_TRACKER: &str = "udp://tracker.pirateface.co:6969/announce";
pub const OPENFACE_TRACKER: &str = "udp://tracker.openface.co:6969/announce";
const MAX_CONCURRENT_PEERS: usize = 64;
const MAX_PROBE_PEERS: usize = 12;
const PEER_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const PEER_PIECE_TIMEOUT: Duration = Duration::from_secs(15);
const WEBSEED_CONCURRENCY: usize = 8;
const WEBSEED_TARGET_CHUNK_BYTES: usize = 8 * 1024 * 1024; // 8 MiB aligned multi-piece HTTP Range spans
const WEBSEED_MAX_RETRIES: usize = 3;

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
                                tokio::time::sleep(Duration::from_millis(150)).await;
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

/// Write `data` at exact byte `offset` in a shared file handle (lock-free `pwrite` on Unix).
fn write_all_at_file(file: &std::fs::File, offset: u64, data: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut written = 0usize;
        while written < data.len() {
            let n = file.write_at(&data[written..], offset + written as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "write_at returned 0 bytes",
                ));
            }
            written += n;
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.write_all(data)
    }
}

/// Build BEP-19 candidate URLs for `file` given a webseed `ws` entry.
/// Per BEP-19, multi-file torrents with trailing-slash `url-list` use `{ws}{info.name}/{rel_path}`.
/// Flat hubs like Hugging Face `/resolve/{rev}/` always serve `{ws}{rel_path}` directly, so we
/// put the flat URL first for them to avoid slow 404 round-trips.
pub(crate) fn webseed_candidate_urls(
    ws: &str,
    torrent_name: &str,
    rel_path: &str,
    is_multi_file: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    let trimmed = ws.trim_end_matches('/');
    let rel = rel_path.trim_start_matches('/');
    if is_multi_file {
        let is_flat_hf = trimmed.contains("huggingface.co/") && trimmed.contains("/resolve/");
        let flat = format!("{trimmed}/{rel}");
        if is_flat_hf {
            out.push(flat);
        } else {
            if ws.ends_with('/') && !torrent_name.is_empty() {
                // Standard BEP-19 multi-file URL
                out.push(format!("{trimmed}/{torrent_name}/{rel}"));
            }
            if !out.contains(&flat) {
                out.push(flat);
            }
        }
    } else if ws.ends_with('/') {
        out.push(format!("{trimmed}/{rel}"));
    } else {
        out.push(ws.to_string());
    }
    out
}

/// Announce to all trackers concurrently (with a short deadline) for both v1 and v2_trunc
/// infohashes on hybrid torrents, returning deduplicated peer addresses.
async fn discover_swarm_peers(
    metainfo: &TorrentMetainfo,
    peer_id: [u8; 20],
    explicit_peers: &[SocketAddr],
) -> Vec<SocketAddr> {
    if !explicit_peers.is_empty() {
        return explicit_peers.to_vec();
    }
    if metainfo.trackers.is_empty() {
        return Vec::new();
    }

    let mut infohashes = vec![metainfo.wire_infohash()];
    if let Some(v2) = metainfo.infohash_v2 {
        let mut trunc = [0u8; 20];
        trunc.copy_from_slice(&v2[..20]);
        if !infohashes.contains(&trunc) {
            infohashes.push(trunc);
        }
    }

    let mut set = tokio::task::JoinSet::new();
    for tr in metainfo.trackers.clone() {
        for &ih in &infohashes {
            let params = AnnounceParams {
                info_hash: ih,
                peer_id,
                port: 6889,
                uploaded: 0,
                downloaded: 0,
                left: metainfo.total_length,
                event: 2,
            };
            let tr_clone = tr.clone();
            set.spawn(async move {
                tokio::time::timeout(Duration::from_secs(4), announce_tracker(&tr_clone, &params))
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .unwrap_or_default()
            });
        }
    }

    let mut peers = Vec::new();
    while let Some(res) = set.join_next().await {
        if let Ok(found) = res {
            for p in found {
                if !peers.contains(&p) {
                    peers.push(p);
                }
            }
        }
    }
    peers
}

/// Probe up to `MAX_PROBE_PEERS` in parallel ONCE with a short timeout and keep only live,
/// unchoked persistent `PeerSession`s. Dead/NAT'd/choking peers are dropped once up-front so
/// they NEVER stall piece downloads.
async fn connect_healthy_peers(
    candidates: &[SocketAddr],
    info_hash: [u8; 20],
    peer_id: [u8; 20],
) -> Vec<PeerSession> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut set = tokio::task::JoinSet::new();
    for &addr in candidates.iter().take(MAX_PROBE_PEERS) {
        set.spawn(async move {
            PeerSession::connect(addr, info_hash, peer_id, PEER_CONNECT_TIMEOUT)
                .await
                .ok()
        });
    }
    let mut live = Vec::new();
    while let Some(res) = set.join_next().await {
        if let Ok(Some(sess)) = res {
            live.push(sess);
        }
    }
    live
}

#[derive(Debug, Clone)]
struct ResolvedWebSeed {
    /// Original BEP-19 candidate URL (used if a signed/redirected CDN URL expires).
    origin_url: String,
    /// Cached final URL after following redirects (avoids hitting redirect hops on every chunk).
    direct_url: String,
}

/// Resolve the first working webseed URL for a multi-chunk file (1 lightweight probe) and cache
/// its final redirected CDN URL so all subsequent multi-MiB Range GETs hit the CDN directly.
/// Stops as soon as one working webseed is found (keeping remaining webseeds as lazy fallbacks).
async fn resolve_webseeds_for_file(
    http_client: &reqwest::Client,
    metainfo: &TorrentMetainfo,
    file: &TorrentFileEntry,
    safe_webseeds: &[String],
    skip_probe: bool,
) -> Vec<ResolvedWebSeed> {
    let mut resolved = Vec::new();
    if skip_probe {
        // Single-chunk file: skip the extra `bytes=0-0` RTT and fetch the file in 1 direct GET!
        for ws in safe_webseeds {
            for cand in
                webseed_candidate_urls(ws, &metainfo.name, &file.rel_path, metainfo.is_multi_file)
            {
                resolved.push(ResolvedWebSeed {
                    origin_url: cand.clone(),
                    direct_url: cand,
                });
            }
        }
        return resolved;
    }

    let mut fallback_candidates = Vec::new();
    for (idx, ws) in safe_webseeds.iter().enumerate() {
        let cands =
            webseed_candidate_urls(ws, &metainfo.name, &file.rel_path, metainfo.is_multi_file);
        if !resolved.is_empty() {
            // Already have a verified primary CDN URL; keep remaining webseeds as lazy fallbacks
            // without spending seconds probing them!
            for cand in cands {
                fallback_candidates.push(ResolvedWebSeed {
                    origin_url: cand.clone(),
                    direct_url: cand,
                });
            }
            continue;
        }
        let _ = idx;
        for cand in cands {
            let req = http_client.get(&cand).header(RANGE, "bytes=0-0");
            if let Ok(resp) = req.send().await {
                let status = resp.status().as_u16();
                let final_url = resp.url().as_str().to_string();
                if (status == 206 || status == 200) && is_safe_webseed_url(&final_url) {
                    resolved.push(ResolvedWebSeed {
                        origin_url: cand,
                        direct_url: final_url,
                    });
                    break;
                }
            }
        }
    }
    resolved.extend(fallback_candidates);
    resolved
}

/// Download a contiguous range of pieces `[first_local..first_local + count)` via HTTP Range GET,
/// split into individual pieces, and verify every single piece cryptographically.
async fn fetch_verified_chunk_from_webseeds(
    http_client: &reqwest::Client,
    metainfo: &TorrentMetainfo,
    file: &TorrentFileEntry,
    first_local: usize,
    count: usize,
    webseeds: &[ResolvedWebSeed],
) -> Result<Vec<u8>> {
    let plen = metainfo.piece_length as u64;
    let start_offset = (first_local as u64) * plen;
    let end_offset_excl = (((first_local + count) as u64) * plen).min(file.length);
    let expected_bytes = (end_offset_excl - start_offset) as usize;
    let range_hdr = format!("bytes={start_offset}-{}", end_offset_excl - 1);

    for ws in webseeds {
        for attempt in 0..WEBSEED_MAX_RETRIES {
            let url = if attempt == 0 {
                &ws.direct_url
            } else {
                &ws.origin_url
            };
            let resp = match http_client.get(url).header(RANGE, &range_hdr).send().await {
                Ok(r) => r,
                Err(_) => {
                    tokio::time::sleep(Duration::from_millis(200 * (attempt as u64 + 1))).await;
                    continue;
                }
            };
            let status = resp.status().as_u16();
            let acceptable = status == 206
                || (status == 200 && start_offset == 0 && end_offset_excl == file.length);
            if !acceptable {
                if attempt + 1 < WEBSEED_MAX_RETRIES {
                    tokio::time::sleep(Duration::from_millis(200 * (attempt as u64 + 1))).await;
                }
                continue;
            }
            if resp
                .content_length()
                .map(|l| l > expected_bytes as u64)
                .unwrap_or(false)
            {
                continue;
            }
            let Ok(bytes) = resp.bytes().await else {
                continue;
            };
            if bytes.len() != expected_bytes {
                continue;
            }
            // Verify EVERY piece inside the downloaded multi-piece chunk!
            let mut all_ok = true;
            let mut cursor = 0usize;
            for k in 0..count {
                let lp = first_local + k;
                let gp = file.first_piece_index + lp;
                let p_off = (lp as u64) * plen;
                let p_len = (file.length - p_off).min(plen) as usize;
                let slice = &bytes[cursor..cursor + p_len];
                if !verify_piece_bytes(metainfo, file, gp, lp, slice).unwrap_or(false) {
                    all_ok = false;
                    break;
                }
                cursor += p_len;
            }
            if all_ok {
                return Ok(bytes.to_vec());
            }
        }
    }

    bail!(
        "webseeds failed to deliver verified pieces [{}..{}) for {}",
        first_local,
        first_local + count,
        file.rel_path
    )
}

/// Download every file described in `metainfo` into `dest_dir`, racing live BitTorrent swarm
/// peers concurrently with parallel multi-piece BEP-19 HTTP WebSeed workers, verifying EVERY
/// piece cryptographically against BEP-52 SHA-256 Merkle piece-layers/roots (and v1 SHA-1 with
/// exact BEP-47 padding), plus full post-file BEP-52 Merkle root verification when `pieces_root`
/// is declared.
pub async fn download_from_peers_or_webseed(
    metainfo: &TorrentMetainfo,
    dest_dir: &Path,
    explicit_peers: &[SocketAddr],
) -> Result<u64> {
    std::fs::create_dir_all(dest_dir)?;
    let peer_id = generate_peer_id();
    let info_hash = metainfo.wire_infohash();
    let started = Instant::now();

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

    // Filter safe public HTTPS webseeds upfront
    let safe_webseeds: Vec<String> = metainfo
        .web_seeds
        .iter()
        .filter(|ws| is_safe_webseed_url(ws))
        .cloned()
        .collect();

    // Build pooled HTTPS client with SSRF-safe redirect validation on EVERY redirect hop!
    let redirect_policy = reqwest::redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= 10 {
            attempt.error("too many redirects")
        } else if !is_safe_webseed_url(attempt.url().as_str()) {
            attempt.error("refusing unsafe redirect target from webseed")
        } else {
            attempt.follow()
        }
    });
    let http_client = reqwest::Client::builder()
        .user_agent("blackfold-service/0.1 (BEP-52/BEP-19)")
        .redirect(redirect_policy)
        .pool_max_idle_per_host(WEBSEED_CONCURRENCY * 2)
        .tcp_keepalive(Duration::from_secs(30))
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(60))
        .build()?;

    // Keep live persistent peer sessions across all files in the torrent!
    // When webseeds are present, run tracker/peer discovery in the background so webseed downloads
    // begin immediately at t=0s without stalling 7 seconds waiting for firewalled peers!
    let peer_pool: Arc<Mutex<Vec<PeerSession>>> = Arc::new(Mutex::new(Vec::new()));
    if safe_webseeds.is_empty() || !explicit_peers.is_empty() {
        let candidate_peers = discover_swarm_peers(metainfo, peer_id, explicit_peers).await;
        let live_peers = connect_healthy_peers(&candidate_peers, info_hash, peer_id).await;
        eprintln!(
            "[p2p] {} ({:.2} MiB, {} files): {} live swarm peer(s), {} webseed(s)",
            metainfo.name,
            metainfo.total_length as f64 / (1024.0 * 1024.0),
            metainfo.files.len(),
            live_peers.len(),
            safe_webseeds.len()
        );
        *peer_pool.lock().await = live_peers;
    } else {
        eprintln!(
            "[p2p] {} ({:.2} MiB, {} files): probing swarm peers concurrently with {} webseed(s)...",
            metainfo.name,
            metainfo.total_length as f64 / (1024.0 * 1024.0),
            metainfo.files.len(),
            safe_webseeds.len()
        );
        let bg_meta = metainfo.clone();
        let bg_pool = peer_pool.clone();
        tokio::spawn(async move {
            let candidates = discover_swarm_peers(&bg_meta, peer_id, &[]).await;
            let live = connect_healthy_peers(&candidates, info_hash, peer_id).await;
            if !live.is_empty() {
                bg_pool.lock().await.extend(live);
            }
        });
    }

    let total_done = Arc::new(AtomicU64::new(0));
    let peer_bytes = Arc::new(AtomicU64::new(0));
    let webseed_bytes = Arc::new(AtomicU64::new(0));
    let meta_arc = Arc::new(metainfo.clone());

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
        let std_file = {
            let f = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part_path)?;
            f.set_len(file.length)?;
            Arc::new(f)
        };

        // Resolve working webseed redirect target ONCE for multi-chunk files; skip probe for
        // single-chunk files (<= WEBSEED_TARGET_CHUNK_BYTES) so they finish in 1 round-trip!
        let skip_probe = file.length <= WEBSEED_TARGET_CHUNK_BYTES as u64;
        let resolved_ws = if !safe_webseeds.is_empty() {
            Arc::new(
                resolve_webseeds_for_file(
                    &http_client,
                    metainfo,
                    file,
                    &safe_webseeds,
                    skip_probe,
                )
                .await,
            )
        } else {
            Arc::new(Vec::new())
        };

        // Shared queue of remaining local piece indices [0..file.piece_count)
        let queue: Arc<Mutex<VecDeque<usize>>> =
            Arc::new(Mutex::new((0..file.piece_count).collect()));
        let file_arc = Arc::new(file.clone());
        let file_done_pieces = Arc::new(AtomicU64::new(0));
        let abort_flag = Arc::new(AtomicBool::new(false));
        let first_err: Arc<Mutex<Option<anyhow::Error>>> = Arc::new(Mutex::new(None));

        // 1. Spawn persistent BitTorrent peer workers (one per live peer)
        let mut peer_handles = Vec::new();
        let active_peers: Vec<PeerSession> = {
            let mut guard = peer_pool.lock().await;
            std::mem::take(&mut *guard)
        };
        for mut sess in active_peers {
            let q = queue.clone();
            let f_arc = file_arc.clone();
            let m_arc = meta_arc.clone();
            let fh = std_file.clone();
            let done_bytes = total_done.clone();
            let p_bytes = peer_bytes.clone();
            let f_done = file_done_pieces.clone();
            let abort = abort_flag.clone();
            let pool_return = peer_pool.clone();

            peer_handles.push(tokio::spawn(async move {
                let mut healthy = true;
                while !abort.load(Ordering::Relaxed) {
                    let lp = {
                        let mut guard = q.lock().await;
                        guard.pop_front()
                    };
                    let Some(lp) = lp else { break };
                    let gp = f_arc.first_piece_index + lp;
                    if !sess.may_have_piece(gp as u32) {
                        // Peer lacks this piece; push back and let other workers handle it
                        q.lock().await.push_back(lp);
                        break;
                    }
                    let offset = (lp as u64) * (m_arc.piece_length as u64);
                    let piece_len = (f_arc.length - offset).min(m_arc.piece_length as u64) as usize;
                    match sess.fetch_piece(gp as u32, piece_len, PEER_PIECE_TIMEOUT).await {
                        Ok(data)
                            if verify_piece_bytes(&m_arc, &f_arc, gp, lp, &data).unwrap_or(false) =>
                        {
                            let fh_c = fh.clone();
                            let wres = tokio::task::spawn_blocking(move || {
                                write_all_at_file(&fh_c, offset, &data)
                            })
                            .await;
                            match wres {
                                Ok(Ok(())) => {
                                    f_done.fetch_add(1, Ordering::Relaxed);
                                    p_bytes.fetch_add(piece_len as u64, Ordering::Relaxed);
                                    done_bytes.fetch_add(piece_len as u64, Ordering::Relaxed);
                                }
                                _ => {
                                    q.lock().await.push_front(lp);
                                    healthy = false;
                                    break;
                                }
                            }
                        }
                        _ => {
                            // Requeue piece and retire broken/slow peer
                            q.lock().await.push_front(lp);
                            healthy = false;
                            break;
                        }
                    }
                }
                if healthy {
                    pool_return.lock().await.push(sess);
                }
            }));
        }

        // 2. Spawn concurrent multi-piece BEP-19 WebSeed workers (popping contiguous 4 MiB spans!)
        let mut ws_handles = Vec::new();
        if !resolved_ws.is_empty() {
            let chunk_pieces = (WEBSEED_TARGET_CHUNK_BYTES / metainfo.piece_length.max(1))
                .clamp(1, 32);
            let n_workers = WEBSEED_CONCURRENCY.min(file.piece_count.div_ceil(chunk_pieces).max(1));
            for _ in 0..n_workers {
                let q = queue.clone();
                let f_arc = file_arc.clone();
                let m_arc = meta_arc.clone();
                let fh = std_file.clone();
                let ws_list = resolved_ws.clone();
                let client = http_client.clone();
                let done_bytes = total_done.clone();
                let w_bytes = webseed_bytes.clone();
                let f_done = file_done_pieces.clone();
                let abort = abort_flag.clone();
                let err_slot = first_err.clone();
                let total_len = metainfo.total_length;

                ws_handles.push(tokio::spawn(async move {
                    while !abort.load(Ordering::Relaxed) {
                        // Pop a contiguous run of up to `chunk_pieces` pieces from the queue
                        let span: Option<(usize, usize)> = {
                            let mut guard = q.lock().await;
                            if let Some(first) = guard.pop_front() {
                                let mut count = 1usize;
                                while count < chunk_pieces {
                                    if guard.front().copied() == Some(first + count) {
                                        guard.pop_front();
                                        count += 1;
                                    } else {
                                        break;
                                    }
                                }
                                Some((first, count))
                            } else {
                                None
                            }
                        };
                        let Some((first_lp, count)) = span else { break };

                        match fetch_verified_chunk_from_webseeds(
                            &client, &m_arc, &f_arc, first_lp, count, &ws_list,
                        )
                        .await
                        {
                            Ok(bytes) => {
                                let offset = (first_lp as u64) * (m_arc.piece_length as u64);
                                let byte_len = bytes.len() as u64;
                                let fh_c = fh.clone();
                                let wres = tokio::task::spawn_blocking(move || {
                                    write_all_at_file(&fh_c, offset, &bytes)
                                })
                                .await;
                                match wres {
                                    Ok(Ok(())) => {
                                        f_done.fetch_add(count as u64, Ordering::Relaxed);
                                        w_bytes.fetch_add(byte_len, Ordering::Relaxed);
                                        let cur = done_bytes.fetch_add(byte_len, Ordering::Relaxed)
                                            + byte_len;
                                        if total_len >= 4 * 1024 * 1024 {
                                            let elapsed = started.elapsed().as_secs_f64().max(0.001);
                                            let mb_s = (cur as f64 / (1024.0 * 1024.0)) / elapsed;
                                            eprint!(
                                                "\r[p2p] {:.1} / {:.1} MiB ({:.1} MiB/s)   ",
                                                cur as f64 / (1024.0 * 1024.0),
                                                total_len as f64 / (1024.0 * 1024.0),
                                                mb_s
                                            );
                                        }
                                    }
                                    Ok(Err(io_err)) => {
                                        abort.store(true, Ordering::Relaxed);
                                        let mut eg = err_slot.lock().await;
                                        if eg.is_none() {
                                            *eg = Some(anyhow!("disk write failed: {io_err}"));
                                        }
                                        break;
                                    }
                                    Err(join_err) => {
                                        abort.store(true, Ordering::Relaxed);
                                        let mut eg = err_slot.lock().await;
                                        if eg.is_none() {
                                            *eg = Some(anyhow!("write task panicked: {join_err}"));
                                        }
                                        break;
                                    }
                                }
                            }
                            Err(e) => {
                                // Requeue pieces in case a peer or another worker can complete them
                                {
                                    let mut guard = q.lock().await;
                                    for k in (0..count).rev() {
                                        guard.push_front(first_lp + k);
                                    }
                                }
                                let mut eg = err_slot.lock().await;
                                if eg.is_none() {
                                    *eg = Some(e);
                                }
                                break;
                            }
                        }
                    }
                }));
            }
        }

        for h in peer_handles {
            let _ = h.await;
        }
        for h in ws_handles {
            let _ = h.await;
        }

        let completed_pieces = file_done_pieces.load(Ordering::Relaxed) as usize;
        if completed_pieces != file.piece_count {
            let _ = std::fs::remove_file(&part_path);
            if let Some(e) = first_err.lock().await.take() {
                return Err(e);
            }
            bail!(
                "incomplete download for {}: got {}/{} verified pieces ({} live peers, {} webseeds)",
                file.rel_path,
                completed_pieces,
                file.piece_count,
                peer_pool.lock().await.len(),
                resolved_ws.len()
            );
        }

        // Flush file data before verification & rename
        {
            let fh_c = std_file.clone();
            tokio::task::spawn_blocking(move || fh_c.sync_data()).await??;
        }
        drop(std_file);

        // Full BEP-52 SHA-256 Merkle root verification for multi-piece files that omitted `piece layers`
        // (e.g. hybrid PirateFace torrents where per-piece verification used v1 SHA-1).
        if let Some(expected_root) = file.pieces_root {
            if file.piece_layer.is_empty() && file.piece_count > 1 {
                let p_clone = part_path.clone();
                let plen = metainfo.piece_length;
                let merkle =
                    tokio::task::spawn_blocking(move || compute_file_merkle(&p_clone, plen))
                        .await??;
                if merkle.pieces_root != expected_root {
                    let _ = std::fs::remove_file(&part_path);
                    bail!(
                        "BEP-52 SHA-256 Merkle root mismatch for {} after assembly",
                        file.rel_path
                    );
                }
            }
        }

        tokio::fs::rename(&part_path, &out_path).await?;
    }

    let total_written = total_done.load(Ordering::Relaxed);
    if metainfo.total_length >= 4 * 1024 * 1024 {
        let elapsed = started.elapsed().as_secs_f64().max(0.001);
        let mb_s = (total_written as f64 / (1024.0 * 1024.0)) / elapsed;
        eprintln!(
            "\r[p2p] verified {:.2} MiB in {:.1}s ({:.1} MiB/s; swarm {:.1} MiB, webseed {:.1} MiB)",
            total_written as f64 / (1024.0 * 1024.0),
            elapsed,
            mb_s,
            peer_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
            webseed_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
        );
    }

    Ok(total_written)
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

pub(crate) fn verify_piece_bytes(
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
    // Fallback to v1 SHA-1 piece hash (with exact BEP-47 `.pad` zero-padding on final piece!)
    if let Some(expected_sha1) = metainfo.v1_pieces.get(global_piece) {
        let mut hasher = Sha1::new();
        hasher.update(bytes);
        let is_last_piece = local_piece + 1 == file.piece_count;
        if is_last_piece && bytes.len() < metainfo.piece_length && file.v1_tail_pad > 0 {
            let pad = file.v1_tail_pad.min(metainfo.piece_length - bytes.len());
            let zeros = [0u8; 4096];
            let mut rem = pad;
            while rem > 0 {
                let n = rem.min(zeros.len());
                hasher.update(&zeros[..n]);
                rem -= n;
            }
        }
        let actual: [u8; 20] = hasher.finalize().into();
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

    #[test]
    fn hybrid_torrent_without_piece_layers_verifies_padded_tail_piece() {
        let src_dir = tempfile::tempdir().unwrap();
        // Multi-piece first file (non-multiple of 32 KiB) followed by a second file => has `.pad`
        let first_weights: Vec<u8> = (0..70_000).map(|i| ((i * 17 + 3) % 256) as u8).collect();
        let second_cfg = b"{\"ok\":true}";
        std::fs::write(src_dir.path().join("a_model.bin"), &first_weights).unwrap();
        std::fs::write(src_dir.path().join("z_config.json"), second_cfg).unwrap();

        let meta_full = TorrentMetainfo::generate_from_path(
            "hybrid-pad-test",
            src_dir.path(),
            32 * 1024,
            Vec::new(),
            Vec::new(),
        )
        .unwrap();

        // Re-parse and strip piece_layer (simulating PirateFace's hybrid .torrent without `piece layers`)
        let mut meta = TorrentMetainfo::from_bytes(&meta_full.raw_bencode).unwrap();
        for f in &mut meta.files {
            f.piece_layer.clear();
        }
        let f0 = &meta.files[0];
        assert_eq!(f0.rel_path, "a_model.bin");
        assert_eq!(f0.piece_count, 3);
        assert_eq!(f0.v1_tail_pad, 3 * 32 * 1024 - 70_000);

        // Verify all 3 pieces including the zero-padded tail piece!
        for lp in 0..f0.piece_count {
            let start = lp * meta.piece_length;
            let end = (start + meta.piece_length).min(first_weights.len());
            assert!(
                verify_piece_bytes(&meta, f0, f0.first_piece_index + lp, lp, &first_weights[start..end])
                    .unwrap(),
                "piece {lp} should verify via v1 SHA-1 with BEP-47 padding"
            );
        }
    }

    #[test]
    fn bep19_webseed_candidates_include_torrent_name_and_flat_fallback() {
        let urls = webseed_candidate_urls(
            "https://pirateface.co/api/ws/Systran/faster-whisper-base/abc123/",
            "Systran__faster-whisper-base",
            "model.bin",
            true,
        );
        assert_eq!(
            urls,
            vec![
                "https://pirateface.co/api/ws/Systran/faster-whisper-base/abc123/Systran__faster-whisper-base/model.bin",
                "https://pirateface.co/api/ws/Systran/faster-whisper-base/abc123/model.bin",
            ]
        );
    }
}
