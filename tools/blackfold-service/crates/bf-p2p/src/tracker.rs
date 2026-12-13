//! Native BEP-15 UDP tracker and HTTP/HTTPS tracker announce client.

use crate::bencode::{decode, BValue};
use anyhow::{anyhow, bail, Result};
use rand::Rng;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::Duration;
use tokio::net::UdpSocket;
use url::Url;

const BEP15_PROTOCOL_ID: u64 = 0x417_2710_1980;

#[derive(Debug, Clone)]
pub struct AnnounceParams {
    pub info_hash: [u8; 20],
    pub peer_id: [u8; 20],
    pub port: u16,
    pub uploaded: u64,
    pub downloaded: u64,
    pub left: u64,
    /// 0 = none, 1 = completed, 2 = started, 3 = stopped
    pub event: u32,
}

pub async fn announce_tracker(tracker_url: &str, params: &AnnounceParams) -> Result<Vec<SocketAddr>> {
    let url = Url::parse(tracker_url)?;
    match url.scheme() {
        "udp" => announce_udp(&url, params).await,
        "http" | "https" => announce_http(&url, params).await,
        other => bail!("unsupported tracker scheme '{other}'"),
    }
}

async fn announce_udp(url: &Url, params: &AnnounceParams) -> Result<Vec<SocketAddr>> {
    let host = url.host_str().ok_or_else(|| anyhow!("UDP tracker missing host"))?;
    let port = url.port().unwrap_or(6969);
    let target = format!("{host}:{port}");

    let sock = UdpSocket::bind("0.0.0.0:0").await?;
    sock.connect(&target).await?;

    // 1. Connect request (16 bytes)
    let tx_id: u32 = rand::thread_rng().gen();
    let mut connect_req = [0u8; 16];
    connect_req[0..8].copy_from_slice(&BEP15_PROTOCOL_ID.to_be_bytes());
    connect_req[8..12].copy_from_slice(&0u32.to_be_bytes()); // action = connect
    connect_req[12..16].copy_from_slice(&tx_id.to_be_bytes());
    sock.send(&connect_req).await?;

    let mut resp_buf = [0u8; 2048];
    let n = tokio::time::timeout(Duration::from_secs(5), sock.recv(&mut resp_buf))
        .await
        .map_err(|_| anyhow!("UDP tracker connect timed out for {target}"))??;
    if n < 16 {
        bail!("UDP tracker connect response too short ({n} bytes)");
    }
    let action = u32::from_be_bytes(resp_buf[0..4].try_into()?);
    let resp_tx = u32::from_be_bytes(resp_buf[4..8].try_into()?);
    if action != 0 || resp_tx != tx_id {
        bail!("UDP tracker connect mismatch (action={action})");
    }
    let conn_id = u64::from_be_bytes(resp_buf[8..16].try_into()?);

    // 2. Announce request (98 bytes)
    let tx2: u32 = rand::thread_rng().gen();
    let key: u32 = rand::thread_rng().gen();
    let mut ann = [0u8; 98];
    ann[0..8].copy_from_slice(&conn_id.to_be_bytes());
    ann[8..12].copy_from_slice(&1u32.to_be_bytes()); // action = announce
    ann[12..16].copy_from_slice(&tx2.to_be_bytes());
    ann[16..36].copy_from_slice(&params.info_hash);
    ann[36..56].copy_from_slice(&params.peer_id);
    ann[56..64].copy_from_slice(&params.downloaded.to_be_bytes());
    ann[64..72].copy_from_slice(&params.left.to_be_bytes());
    ann[72..80].copy_from_slice(&params.uploaded.to_be_bytes());
    ann[80..84].copy_from_slice(&params.event.to_be_bytes());
    ann[84..88].copy_from_slice(&0u32.to_be_bytes()); // IP = default
    ann[88..92].copy_from_slice(&key.to_be_bytes());
    ann[92..96].copy_from_slice(&(-1i32).to_be_bytes()); // num_want = default
    ann[96..98].copy_from_slice(&params.port.to_be_bytes());
    sock.send(&ann).await?;

    let n2 = tokio::time::timeout(Duration::from_secs(5), sock.recv(&mut resp_buf))
        .await
        .map_err(|_| anyhow!("UDP tracker announce timed out for {target}"))??;
    if n2 < 20 {
        bail!("UDP tracker announce response too short ({n2} bytes)");
    }
    let ann_action = u32::from_be_bytes(resp_buf[0..4].try_into()?);
    let ann_tx = u32::from_be_bytes(resp_buf[4..8].try_into()?);
    if ann_action != 1 || ann_tx != tx2 {
        bail!("UDP tracker announce error (action={ann_action})");
    }

    Ok(parse_compact_peers_v4(&resp_buf[20..n2]))
}

async fn announce_http(url: &Url, params: &AnnounceParams) -> Result<Vec<SocketAddr>> {
    let sep = if url.query().is_some() { '&' } else { '?' };
    let full = format!(
        "{url}{sep}info_hash={}&peer_id={}&port={}&uploaded={}&downloaded={}&left={}&compact=1",
        pct_encode_bytes(&params.info_hash),
        pct_encode_bytes(&params.peer_id),
        params.port,
        params.uploaded,
        params.downloaded,
        params.left
    );
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .user_agent("blackfold-service/0.1")
        .build()?;
    let resp = client.get(&full).send().await?;
    if !resp.status().is_success() {
        bail!("HTTP tracker returned {}", resp.status());
    }
    let body = resp.bytes().await?;
    let val = decode(&body)?;
    if let Some(reason) = val.dict_get(b"failure reason").and_then(BValue::as_str) {
        bail!("tracker error: {reason}");
    }
    let mut peers = Vec::new();
    if let Some(p) = val.dict_get(b"peers") {
        if let Some(compact) = p.as_bytes() {
            peers.extend(parse_compact_peers_v4(compact));
        } else if let Some(list) = p.as_list() {
            for item in list {
                if let (Some(ip), Some(port)) = (
                    item.dict_get(b"ip").and_then(BValue::as_str),
                    item.dict_get(b"port").and_then(BValue::as_int),
                ) {
                    if let Ok(ip_addr) = ip.parse::<IpAddr>() {
                        peers.push(SocketAddr::new(ip_addr, port as u16));
                    }
                }
            }
        }
    }
    Ok(peers)
}

pub fn parse_compact_peers_v4(bytes: &[u8]) -> Vec<SocketAddr> {
    let mut peers = Vec::new();
    for chunk in bytes.chunks_exact(6) {
        let ip = Ipv4Addr::new(chunk[0], chunk[1], chunk[2], chunk[3]);
        let port = u16::from_be_bytes([chunk[4], chunk[5]]);
        if port > 0 {
            peers.push(SocketAddr::new(IpAddr::V4(ip), port));
        }
    }
    peers
}

fn pct_encode_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 3);
    for &b in bytes {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_compact_ipv4_peers() {
        let raw = [127, 0, 0, 1, 0x1A, 0xE1, 198, 51, 100, 5, 0x1A, 0xE9];
        let peers = parse_compact_peers_v4(&raw);
        assert_eq!(peers.len(), 2);
        assert_eq!(peers[0].to_string(), "127.0.0.1:6881");
        assert_eq!(peers[1].to_string(), "198.51.100.5:6889");
    }
}
