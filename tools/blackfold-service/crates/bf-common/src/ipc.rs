use crate::format::{BackendKind, ModelFormat};
use crate::hardware::HardwareInfo;
use crate::store::ModelEntry;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

pub const MAX_IPC_LINE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum IpcRequest {
    Health,
    Status,
    ListModels,
    Ps,
    ShowModel {
        name: String,
    },
    LoadModel {
        name: String,
        #[serde(default)]
        keep_alive_secs: Option<u64>,
        #[serde(default)]
        context_length: Option<u64>,
    },
    StopModel {
        name: Option<String>,
        #[serde(default)]
        all: bool,
    },
    TouchModel {
        name: String,
    },
    RemoveModel {
        name: String,
    },
    SetAlias {
        alias: String,
        target: String,
    },
    P2pStatus,
    P2pSetSeeding {
        enabled: bool,
    },
    P2pSeedModel {
        name: String,
        enable: bool,
    },
    Shutdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedModelInfo {
    pub name: String,
    pub backend: BackendKind,
    pub format: ModelFormat,
    pub pid: u32,
    pub port: u16,
    pub endpoint: String,
    pub is_embedding: bool,
    pub rss_bytes: u64,
    pub estimated_ram_bytes: u64,
    pub started_at: DateTime<Utc>,
    pub last_used_at: DateTime<Utc>,
    pub keep_alive_secs: u64,
    pub idle_remaining_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct P2pTorrentStatus {
    pub name: String,
    pub infohash_v2: String,
    pub infohash_v1: Option<String>,
    pub total_bytes: u64,
    pub pieces_total: usize,
    pub peers_connected: usize,
    pub bytes_uploaded: u64,
    pub magnet_uri: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct P2pStatusInfo {
    pub seeding_enabled: bool,
    pub pirateface_enabled: bool,
    pub openface_enabled: bool,
    pub listen_addr: Option<String>,
    pub active_torrents: Vec<P2pTorrentStatus>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelUsageStats {
    pub requests_total: u64,
    pub requests_active: u64,
    pub errors_total: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub last_tok_per_sec: f64,
    pub last_ttft_ms: f64,
    pub last_latency_ms: f64,
    #[serde(default)]
    pub last_endpoint: String,
    #[serde(default)]
    pub last_request_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServiceStatus {
    pub version: String,
    pub pid: u32,
    pub uptime_secs: u64,
    pub models_dir: String,
    pub hardware: HardwareInfo,
    pub loaded_models: Vec<LoadedModelInfo>,
    pub installed_count: usize,
    pub p2p: P2pStatusInfo,
    #[serde(default)]
    pub usage: std::collections::HashMap<String, ModelUsageStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum IpcResponse {
    Ok {
        #[serde(default)]
        message: Option<String>,
        #[serde(default)]
        data: Option<serde_json::Value>,
    },
    Error {
        code: String,
        message: String,
    },
}

impl IpcResponse {
    pub fn ok_msg(msg: impl Into<String>) -> Self {
        Self::Ok {
            message: Some(msg.into()),
            data: None,
        }
    }

    pub fn ok_data<T: Serialize>(val: &T) -> Result<Self> {
        Ok(Self::Ok {
            message: None,
            data: Some(serde_json::to_value(val)?),
        })
    }

    pub fn err(code: impl Into<String>, msg: impl Into<String>) -> Self {
        Self::Error {
            code: code.into(),
            message: msg.into(),
        }
    }
}

pub async fn send_ipc_request(
    socket_path: &std::path::Path,
    req: &IpcRequest,
) -> Result<IpcResponse> {
    let timeout_secs = match req {
        IpcRequest::LoadModel { .. } => 180,
        IpcRequest::P2pSeedModel { .. } => 120,
        _ => 15,
    };
    send_ipc_request_timeout(
        socket_path,
        req,
        std::time::Duration::from_secs(timeout_secs),
    )
    .await
}

pub async fn send_ipc_request_timeout(
    socket_path: &std::path::Path,
    req: &IpcRequest,
    timeout: std::time::Duration,
) -> Result<IpcResponse> {
    tokio::time::timeout(timeout, async {
        let mut stream = UnixStream::connect(socket_path).await.with_context(|| {
            format!(
                "cannot connect to blackfoldd at {} (start it with `blackfold serve` or the menu bar app)",
                socket_path.display()
            )
        })?;
        let mut line = serde_json::to_string(req)?;
        line.push('\n');
        stream.write_all(line.as_bytes()).await?;
        stream.flush().await?;

        let mut reader = BufReader::new(stream);
        let mut buf = Vec::new();
        let n = read_bounded_line(&mut reader, &mut buf, MAX_IPC_LINE_BYTES).await?;
        if n == 0 {
            bail!("blackfoldd closed connection without responding");
        }
        let resp: IpcResponse = serde_json::from_slice(&buf).context("decoding IPC response")?;
        Ok(resp)
    })
    .await
    .map_err(|_| anyhow::anyhow!("IPC request timed out after {}s", timeout.as_secs()))?
}

pub async fn read_bounded_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<usize> {
    out.clear();
    let mut total = 0usize;
    loop {
        let avail = reader.fill_buf().await?;
        if avail.is_empty() {
            return Ok(total);
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if total + take > max_bytes {
                bail!("IPC frame exceeded {} bytes limit", max_bytes);
            }
            out.extend_from_slice(&avail[..pos]);
            reader.consume(take);
            total += take;
            return Ok(total);
        } else {
            let len = avail.len();
            if total + len > max_bytes {
                bail!("IPC frame exceeded {} bytes limit", max_bytes);
            }
            out.extend_from_slice(avail);
            reader.consume(len);
            total += len;
        }
    }
}

pub fn decode_models(resp: IpcResponse) -> Result<Vec<ModelEntry>> {
    match resp {
        IpcResponse::Ok { data: Some(v), .. } => Ok(serde_json::from_value(v)?),
        IpcResponse::Ok { .. } => Ok(Vec::new()),
        IpcResponse::Error { message, .. } => bail!("{message}"),
    }
}
