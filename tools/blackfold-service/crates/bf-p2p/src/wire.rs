//! Native BitTorrent peer wire protocol (BEP-3 + BEP-52 truncated infohash handshake).

use crate::merkle::BLOCK_SIZE;
use crate::metainfo::TorrentMetainfo;
use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt, SeekFrom};
use tokio::net::TcpStream;
use tokio::sync::RwLock;

const PROTOCOL_STR: &[u8; 19] = b"BitTorrent protocol";
const MAX_WIRE_MSG_LEN: usize = 2 * 1024 * 1024; // Supports bitfields up to 16M pieces while pieces stay capped at BLOCK_SIZE+8

pub const MSG_CHOKE: u8 = 0;
pub const MSG_UNCHOKE: u8 = 1;
pub const MSG_INTERESTED: u8 = 2;
pub const MSG_NOT_INTERESTED: u8 = 3;
pub const MSG_HAVE: u8 = 4;
pub const MSG_BITFIELD: u8 = 5;
pub const MSG_REQUEST: u8 = 6;
pub const MSG_PIECE: u8 = 7;
pub const MSG_CANCEL: u8 = 8;

#[derive(Debug)]
pub struct SeededTorrent {
    pub metainfo: TorrentMetainfo,
    pub root_dir: PathBuf,
    pub peers_connected: AtomicUsize,
    pub bytes_uploaded: AtomicU64,
}

impl SeededTorrent {
    /// Zero-copy read of `(piece_index, begin, length)` directly from the underlying model file(s)
    /// in the common store without duplicating weights.
    pub async fn read_block(&self, piece_index: u32, begin: u32, length: u32) -> Result<Vec<u8>> {
        if length == 0 || (length as usize) > BLOCK_SIZE {
            bail!("invalid block length {length} (max {BLOCK_SIZE})");
        }
        let piece_idx = piece_index as usize;
        let begin_u64 = begin as u64;
        let len_usize = length as usize;

        // Locate the file owning `piece_idx` in BEP-52 piece-aligned layout
        let file = self
            .metainfo
            .files
            .iter()
            .find(|f| piece_idx >= f.first_piece_index && piece_idx < f.first_piece_index + f.piece_count)
            .ok_or_else(|| anyhow!("piece index {piece_idx} out of range"))?;

        let local_piece = piece_idx - file.first_piece_index;
        let offset = (local_piece as u64) * (self.metainfo.piece_length as u64) + begin_u64;
        if offset >= file.length {
            bail!("block offset {offset} past EOF ({})", file.length);
        }
        let avail = (file.length - offset).min(len_usize as u64) as usize;
        let abs_path = if self.root_dir.is_file() {
            self.root_dir.clone()
        } else {
            let candidate = self.root_dir.join(&file.rel_path);
            let meta = tokio::fs::symlink_metadata(&candidate).await?;
            if meta.file_type().is_symlink() {
                bail!("refusing to seed symlinked file {}", file.rel_path);
            }
            candidate
        };

        let mut f = tokio::fs::File::open(&abs_path).await?;
        f.seek(SeekFrom::Start(offset)).await?;
        let mut buf = vec![0u8; avail];
        f.read_exact(&mut buf).await?;
        Ok(buf)
    }

    pub fn build_full_bitfield(&self) -> Vec<u8> {
        let total = self.metainfo.total_pieces();
        let byte_len = total.div_ceil(8);
        let mut bf = vec![0xFFu8; byte_len];
        let rem = total % 8;
        if rem != 0 && !bf.is_empty() {
            let mask = 0xFFu8 << (8 - rem);
            if let Some(last) = bf.last_mut() {
                *last = mask;
            }
        }
        bf
    }
}

pub fn build_handshake(info_hash: &[u8; 20], peer_id: &[u8; 20]) -> [u8; 68] {
    let mut hs = [0u8; 68];
    hs[0] = 19;
    hs[1..20].copy_from_slice(PROTOCOL_STR);
    // Reserved bytes: bit 4 of byte 7 signals BEP-52 v2 support
    hs[27] = 0x10;
    hs[28..48].copy_from_slice(info_hash);
    hs[48..68].copy_from_slice(peer_id);
    hs
}

pub async fn write_wire_msg(stream: &mut TcpStream, msg_id: u8, payload: &[u8]) -> Result<()> {
    let len = (1 + payload.len()) as u32;
    stream.write_all(&len.to_be_bytes()).await?;
    stream.write_all(&[msg_id]).await?;
    if !payload.is_empty() {
        stream.write_all(payload).await?;
    }
    Ok(())
}

pub async fn read_wire_msg(stream: &mut TcpStream) -> Result<Option<(u8, Vec<u8>)>> {
    let mut len_buf = [0u8; 4];
    match stream.read_exact(&mut len_buf).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 {
        // keep-alive
        return Ok(Some((255, Vec::new())));
    }
    if len > MAX_WIRE_MSG_LEN {
        bail!("peer wire message length {len} exceeds cap {MAX_WIRE_MSG_LEN}");
    }
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).await?;
    let id = body[0];
    let payload = body[1..].to_vec();
    Ok(Some((id, payload)))
}

/// Serve one inbound BitTorrent peer connection zero-copy from the local seeded torrent map.
pub async fn handle_inbound_peer(
    mut stream: TcpStream,
    peer_id: [u8; 20],
    torrents: Arc<RwLock<HashMap<[u8; 20], Arc<SeededTorrent>>>>,
    max_upload_kib_s: u64,
) -> Result<()> {
    let mut hs = [0u8; 68];
    tokio::time::timeout(std::time::Duration::from_secs(10), stream.read_exact(&mut hs)).await??;
    if hs[0] != 19 || &hs[1..20] != PROTOCOL_STR {
        bail!("invalid BitTorrent handshake");
    }
    let mut info_hash = [0u8; 20];
    info_hash.copy_from_slice(&hs[28..48]);

    let seeded = {
        let map = torrents.read().await;
        map.get(&info_hash).cloned()
    };
    let Some(seeded) = seeded else {
        bail!("unknown infohash requested");
    };

    seeded.peers_connected.fetch_add(1, Ordering::Relaxed);
    let _guard = PeerDropGuard(seeded.clone());

    // Reply with handshake + full bitfield + unchoke (bounded write timeout)
    let reply_hs = build_handshake(&info_hash, &peer_id);
    let bitfield = seeded.build_full_bitfield();
    tokio::time::timeout(std::time::Duration::from_secs(15), async {
        stream.write_all(&reply_hs).await?;
        write_wire_msg(&mut stream, MSG_BITFIELD, &bitfield).await?;
        write_wire_msg(&mut stream, MSG_UNCHOKE, &[]).await?;
        stream.flush().await?;
        Ok::<(), anyhow::Error>(())
    })
    .await??;

    let mut last_useful = tokio::time::Instant::now();
    while let Some((msg_id, payload)) =
        tokio::time::timeout(std::time::Duration::from_secs(30), read_wire_msg(&mut stream))
            .await??
    {
        if last_useful.elapsed() > std::time::Duration::from_secs(120) {
            break;
        }
        match msg_id {
            MSG_REQUEST if payload.len() == 12 => {
                last_useful = tokio::time::Instant::now();
                let index = u32::from_be_bytes(payload[0..4].try_into()?);
                let begin = u32::from_be_bytes(payload[4..8].try_into()?);
                let length = u32::from_be_bytes(payload[8..12].try_into()?);
                let block = seeded.read_block(index, begin, length).await?;
                let mut piece_payload = Vec::with_capacity(8 + block.len());
                piece_payload.extend_from_slice(&index.to_be_bytes());
                piece_payload.extend_from_slice(&begin.to_be_bytes());
                piece_payload.extend_from_slice(&block);
                tokio::time::timeout(std::time::Duration::from_secs(15), async {
                    write_wire_msg(&mut stream, MSG_PIECE, &piece_payload).await?;
                    stream.flush().await?;
                    Ok::<(), anyhow::Error>(())
                })
                .await??;
                seeded
                    .bytes_uploaded
                    .fetch_add(block.len() as u64, Ordering::Relaxed);

                if max_upload_kib_s > 0 {
                    let delay_ms = (block.len() as u64 * 1000) / (max_upload_kib_s * 1024).max(1);
                    if delay_ms > 0 {
                        tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                    }
                }
            }
            MSG_INTERESTED => {
                last_useful = tokio::time::Instant::now();
                tokio::time::timeout(std::time::Duration::from_secs(15), async {
                    write_wire_msg(&mut stream, MSG_UNCHOKE, &[]).await?;
                    stream.flush().await?;
                    Ok::<(), anyhow::Error>(())
                })
                .await??;
            }
            MSG_CHOKE | MSG_UNCHOKE | MSG_NOT_INTERESTED | MSG_HAVE | MSG_BITFIELD | MSG_CANCEL
            | 255 => {}
            _ => {}
        }
    }
    Ok(())
}

/// Persistent outbound BitTorrent peer connection: handshakes + unchokes ONCE, tracks peer
/// bitfield / HAVE messages, and streams multiple pieces over the same TCP socket.
pub struct PeerSession {
    pub addr: std::net::SocketAddr,
    stream: TcpStream,
    bitfield: Option<Vec<u8>>,
    have_pieces: std::collections::HashSet<u32>,
}

impl PeerSession {
    /// Connect, complete BitTorrent handshake, send INTERESTED, and wait for UNCHOKE within `timeout`.
    pub async fn connect(
        peer_addr: std::net::SocketAddr,
        info_hash: [u8; 20],
        peer_id: [u8; 20],
        timeout: std::time::Duration,
    ) -> Result<Self> {
        let deadline = tokio::time::Instant::now() + timeout;
        tokio::time::timeout_at(deadline, async {
            let mut stream = TcpStream::connect(peer_addr).await?;
            let _ = stream.set_nodelay(true);
            let hs = build_handshake(&info_hash, &peer_id);
            stream.write_all(&hs).await?;
            stream.flush().await?;

            let mut reply_hs = [0u8; 68];
            stream.read_exact(&mut reply_hs).await?;
            if reply_hs[0] != 19
                || &reply_hs[1..20] != PROTOCOL_STR
                || &reply_hs[28..48] != &info_hash
            {
                bail!("peer handshake mismatch");
            }

            write_wire_msg(&mut stream, MSG_INTERESTED, &[]).await?;
            stream.flush().await?;

            let mut bitfield: Option<Vec<u8>> = None;
            let mut have_pieces = std::collections::HashSet::new();

            loop {
                let Some((id, payload)) = read_wire_msg(&mut stream).await? else {
                    bail!("peer closed before unchoke");
                };
                match id {
                    MSG_BITFIELD => bitfield = Some(payload),
                    MSG_HAVE if payload.len() == 4 => {
                        let idx = u32::from_be_bytes(payload[0..4].try_into()?);
                        have_pieces.insert(idx);
                    }
                    MSG_UNCHOKE => break,
                    _ => {}
                }
            }

            Ok(Self {
                addr: peer_addr,
                stream,
                bitfield,
                have_pieces,
            })
        })
        .await
        .map_err(|_| anyhow!("peer {peer_addr} connect/unchoke timed out"))?
    }

    /// Returns true if the peer announced having `piece_index` (or if it sent no bitfield yet).
    pub fn may_have_piece(&self, piece_index: u32) -> bool {
        if self.have_pieces.contains(&piece_index) {
            return true;
        }
        let Some(bf) = self.bitfield.as_ref() else {
            return true;
        };
        let byte_idx = (piece_index as usize) / 8;
        let bit_idx = 7 - ((piece_index as usize) % 8);
        bf.get(byte_idx)
            .map(|b| (b & (1u8 << bit_idx)) != 0)
            .unwrap_or(false)
    }

    /// Fetch one complete piece (pipelined 16 KiB block requests) over the persistent TCP connection.
    pub async fn fetch_piece(
        &mut self,
        piece_index: u32,
        expected_len: usize,
        timeout: std::time::Duration,
    ) -> Result<Vec<u8>> {
        if expected_len == 0 || expected_len > 64 * 1024 * 1024 {
            bail!("invalid expected piece length {expected_len}");
        }
        let deadline = tokio::time::Instant::now() + timeout;
        tokio::time::timeout_at(deadline, async {
            let mut piece_buf = vec![0u8; expected_len];
            let mut pending: std::collections::HashMap<usize, usize> =
                std::collections::HashMap::new();
            let mut offset = 0usize;
            while offset < expected_len {
                let block_len = (expected_len - offset).min(BLOCK_SIZE);
                let mut req = [0u8; 12];
                req[0..4].copy_from_slice(&piece_index.to_be_bytes());
                req[4..8].copy_from_slice(&(offset as u32).to_be_bytes());
                req[8..12].copy_from_slice(&(block_len as u32).to_be_bytes());
                write_wire_msg(&mut self.stream, MSG_REQUEST, &req).await?;
                pending.insert(offset, block_len);
                offset += block_len;
            }
            self.stream.flush().await?;

            while !pending.is_empty() {
                let Some((id, payload)) = read_wire_msg(&mut self.stream).await? else {
                    bail!("peer closed mid-piece");
                };
                match id {
                    MSG_PIECE if payload.len() >= 8 => {
                        let idx = u32::from_be_bytes(payload[0..4].try_into()?);
                        let begin = u32::from_be_bytes(payload[4..8].try_into()?) as usize;
                        let data = &payload[8..];
                        if idx == piece_index {
                            if let Some(&want_len) = pending.get(&begin) {
                                if data.len() == want_len && begin + want_len <= expected_len {
                                    piece_buf[begin..begin + want_len].copy_from_slice(data);
                                    pending.remove(&begin);
                                }
                            }
                        }
                    }
                    MSG_CHOKE => bail!("peer choked mid-piece"),
                    MSG_HAVE if payload.len() == 4 => {
                        let idx = u32::from_be_bytes(payload[0..4].try_into()?);
                        self.have_pieces.insert(idx);
                    }
                    _ => {}
                }
            }
            Ok(piece_buf)
        })
        .await
        .map_err(|_| anyhow!("peer {} timed out fetching piece {piece_index}", self.addr))?
    }
}

/// Outbound BitTorrent client: fetch one complete piece (split into 16 KiB blocks) from a peer
/// under an overall deadline with exact block-offset deduplication.
pub async fn fetch_piece_from_peer(
    peer_addr: std::net::SocketAddr,
    info_hash: [u8; 20],
    peer_id: [u8; 20],
    piece_index: u32,
    expected_len: usize,
) -> Result<Vec<u8>> {
    let mut sess = PeerSession::connect(
        peer_addr,
        info_hash,
        peer_id,
        std::time::Duration::from_secs(10),
    )
    .await?;
    sess.fetch_piece(piece_index, expected_len, std::time::Duration::from_secs(20))
        .await
}

pub fn generate_peer_id() -> [u8; 20] {
    let mut id = [0u8; 20];
    id[0..8].copy_from_slice(b"-BF0100-");
    let mut rng = rand::thread_rng();
    for b in &mut id[8..] {
        *b = rand::Rng::gen_range(&mut rng, b'0'..=b'9');
    }
    id
}

pub fn make_seeded_torrent(metainfo: TorrentMetainfo, root_dir: &Path) -> Arc<SeededTorrent> {
    Arc::new(SeededTorrent {
        metainfo,
        root_dir: root_dir.to_path_buf(),
        peers_connected: AtomicUsize::new(0),
        bytes_uploaded: AtomicU64::new(0),
    })
}

struct PeerDropGuard(Arc<SeededTorrent>);
impl Drop for PeerDropGuard {
    fn drop(&mut self) {
        self.0.peers_connected.fetch_sub(1, Ordering::Relaxed);
    }
}
