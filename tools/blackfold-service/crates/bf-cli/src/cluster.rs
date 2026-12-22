use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Subcommand};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::process::Command as TokioCommand;
use tokio::task::JoinSet;

const VALID_ARCHS: &[&str] = &["qwen4", "dsv41", "glm5", "inkling2"];
const VALID_KV_QUANTS: &[&str] = &["auto", "bf16", "fp8", "q4", "q4_had"];
const VALID_SPEC_MODES: &[&str] = &["auto", "dspark", "dflash", "copy", "none", "dual_sam"];
const VALID_CHAT_TEMPLATES: &[&str] = &["auto", "qwen4", "deepseek", "inkling2", "glm5"];
const VALID_ROUTINGS: &[&str] = &["sticky", "least-loaded"];

fn canonical_spec_mode(mode: &str) -> Option<&'static str> {
    match mode {
        "auto" => Some("auto"),
        "dspark" => Some("dspark"),
        "dflash" => Some("dflash"),
        "copy" | "dual_sam" => Some("copy"),
        "none" => Some("none"),
        _ => None,
    }
}

/// Format host:port, bracketing bare IPv6 literals containing ':'.
pub fn format_host_port(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

const DEFAULT_TP_PORT: u16 = 29620;
const DEFAULT_WORKER_PORT: u16 = 9120;
const DEFAULT_ROUTER_PORT: u16 = 8210;
const RUN_ROOT: &str = "/tmp/blackfold-cluster";

fn default_bind() -> String {
    "0.0.0.0".to_string()
}

fn default_router_port() -> u16 {
    DEFAULT_ROUTER_PORT
}

fn default_worker_port() -> u16 {
    DEFAULT_WORKER_PORT
}

#[derive(Args, Debug)]
pub struct ClusterArgs {
    /// Path to declarative cluster JSON specification
    #[arg(short = 'f', long = "file", global = true)]
    pub file: Option<PathBuf>,

    #[command(subcommand)]
    pub action: ClusterCommand,
}

#[derive(Subcommand, Debug)]
pub enum ClusterCommand {
    /// Offline schema & topology validation + topology table
    Validate {
        #[arg(long)]
        json: bool,
    },

    /// Read-only SSH preflight across all cluster hosts (RAM, GPU, RDMA/MTU, binaries, conflicts)
    Check,

    /// Start followers (rank > 0), then leaders (rank == 0), then router, and wait for /v1/models
    Up {
        /// Print exact launch commands without executing anything
        #[arg(long)]
        dry_run: bool,
        /// Readiness timeout in seconds waiting for router /v1/models
        #[arg(long, default_value_t = 120)]
        wait_secs: u64,
    },

    /// Live fleet health (process/systemd, nvidia-smi, MemAvailable, router /v1/models + /metrics)
    Status {
        #[arg(long)]
        json: bool,
    },

    /// Cleanly stop router then workers (systemd or recorded PIDs)
    Down {
        /// Print exact stop commands without executing anything
        #[arg(long)]
        dry_run: bool,
    },

    /// Fetch recent logs from journalctl or /tmp/blackfold-cluster/<cluster_name>/*.log
    Logs {
        /// Number of trailing lines per service
        #[arg(short = 'n', long, default_value_t = 40)]
        lines: usize,
        /// Filter logs to a single host
        #[arg(long)]
        node: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterSpec {
    pub cluster_name: String,
    #[serde(default)]
    pub ssh_user: Option<String>,
    #[serde(default)]
    pub ssh_key: Option<String>,
    pub router: RouterSpec,
    pub groups: Vec<WorkerGroupSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouterSpec {
    pub host: String,
    #[serde(default = "default_bind")]
    pub bind: String,
    #[serde(default = "default_router_port")]
    pub port: u16,
    pub model_name: String,
    #[serde(default)]
    pub chat_template: Option<String>,
    #[serde(default)]
    pub routing: Option<String>,
    #[serde(default)]
    pub spillover_slots: Option<u32>,
    #[serde(default)]
    pub binary: Option<String>,
    #[serde(default)]
    pub systemd_unit: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerGroupSpec {
    pub name: String,
    pub arch: String,
    pub model_dir: String,
    #[serde(default)]
    pub drafter_dir: Option<String>,
    #[serde(default)]
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub kit_dir: Option<String>,
    #[serde(default)]
    pub engram_dir: Option<String>,
    #[serde(default)]
    pub max_ctx: Option<u64>,
    #[serde(default)]
    pub max_slots: Option<u32>,
    #[serde(default)]
    pub prefill_chunk: Option<u32>,
    #[serde(default)]
    pub kv_quant: Option<String>,
    #[serde(default)]
    pub spec_mode: Option<String>,
    #[serde(default)]
    pub w8a16_dense: Option<bool>,
    #[serde(default)]
    pub w4a16_dense: Option<bool>,
    #[serde(default)]
    pub rdma_devices: Option<String>,
    #[serde(default)]
    pub tp_port: Option<u16>,
    #[serde(default = "default_worker_port")]
    pub worker_port: u16,
    #[serde(default)]
    pub min_free_gib: Option<f64>,
    pub nodes: Vec<NodeSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeSpec {
    pub host: String,
    #[serde(default)]
    pub fabric_ip: Option<String>,
    #[serde(default)]
    pub rank: u32,
    #[serde(default)]
    pub device_id: Option<u32>,
    #[serde(default)]
    pub binary: Option<String>,
    #[serde(default)]
    pub systemd_unit: Option<String>,
}

impl WorkerGroupSpec {
    pub fn world_size(&self) -> usize {
        self.nodes.len()
    }

    pub fn effective_tp_port(&self) -> u16 {
        self.tp_port.unwrap_or(DEFAULT_TP_PORT)
    }

    pub fn leader_node(&self) -> Option<&NodeSpec> {
        self.nodes.iter().find(|n| n.rank == 0)
    }

    pub fn rdma_device_list(&self) -> Vec<String> {
        self.rdma_devices
            .as_deref()
            .unwrap_or("")
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    }
}

impl ClusterSpec {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading cluster spec {}", path.display()))?;
        let spec: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parsing cluster spec JSON {}", path.display()))?;
        Ok(spec)
    }

    pub fn run_dir(&self) -> String {
        format!("{}/{}", RUN_ROOT, self.cluster_name)
    }

    pub fn unique_hosts(&self) -> Vec<String> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        if seen.insert(self.router.host.clone()) {
            out.push(self.router.host.clone());
        }
        for g in &self.groups {
            for n in &g.nodes {
                if seen.insert(n.host.clone()) {
                    out.push(n.host.clone());
                }
            }
        }
        out
    }

    /// Strict offline schema & topology validation. Returns all collected errors.
    pub fn validate(&self) -> std::result::Result<(), Vec<String>> {
        let mut errs = Vec::new();

        if !is_safe_ident(&self.cluster_name) {
            errs.push(format!(
                "cluster_name '{}' must be non-empty and match [A-Za-z0-9._-] (not starting with '.' or '-')",
                self.cluster_name
            ));
        }

        if let Some(ref u) = self.ssh_user {
            if !is_safe_user(u) {
                errs.push(format!(
                    "ssh_user '{}' contains invalid characters or starts with '-'",
                    u
                ));
            }
        }

        if let Some(ref k) = self.ssh_key {
            if k.trim().is_empty() || k.contains('\0') || k.contains('\n') || k.contains('\r') {
                errs.push("ssh_key must be a non-empty single-line path".to_string());
            }
        }

        // Router checks
        if !is_safe_host(&self.router.host) {
            errs.push(format!(
                "router.host '{}' is invalid (must be hostname/IP without whitespace or leading '-')",
                self.router.host
            ));
        }
        if !is_safe_host(&self.router.bind) {
            errs.push(format!("router.bind '{}' is invalid", self.router.bind));
        }
        if self.router.port == 0 {
            errs.push("router.port must be > 0".to_string());
        }
        if self.router.model_name.trim().is_empty()
            || self.router.model_name.contains('\n')
            || self.router.model_name.contains('\0')
        {
            errs.push("router.model_name must be non-empty".to_string());
        }
        if let Some(ref ct) = self.router.chat_template {
            if !VALID_CHAT_TEMPLATES.contains(&ct.as_str()) {
                errs.push(format!(
                    "router.chat_template '{}' is invalid (expected one of: {})",
                    ct,
                    VALID_CHAT_TEMPLATES.join("|")
                ));
            }
        }
        if let Some(ref rt) = self.router.routing {
            if !VALID_ROUTINGS.contains(&rt.as_str()) {
                errs.push(format!(
                    "router.routing '{}' is invalid (expected one of: {})",
                    rt,
                    VALID_ROUTINGS.join("|")
                ));
            }
        }
        if let Some(ref unit) = self.router.systemd_unit {
            if !is_safe_systemd_unit(unit) {
                errs.push(format!("router.systemd_unit '{}' is invalid", unit));
            }
        }

        if self.groups.is_empty() {
            errs.push("groups must contain at least one worker group".to_string());
        }

        let mut port_owners: HashMap<(String, u16), String> = HashMap::new();
        if self.router.port > 0 && is_safe_host(&self.router.host) {
            port_owners.insert(
                (self.router.host.clone(), self.router.port),
                "router".to_string(),
            );
        }

        let mut group_names = BTreeSet::new();
        for (gi, g) in self.groups.iter().enumerate() {
            let prefix = format!("groups[{gi}] ('{}')", g.name);

            if !is_safe_ident(&g.name) {
                errs.push(format!(
                    "{prefix}: name must be non-empty and match [A-Za-z0-9._-] (not starting with '.' or '-')"
                ));
            } else if !group_names.insert(g.name.clone()) {
                errs.push(format!("{prefix}: duplicate group name '{}'", g.name));
            }

            if !VALID_ARCHS.contains(&g.arch.as_str()) {
                errs.push(format!(
                    "{prefix}: unknown arch '{}' (expected one of: {})",
                    g.arch,
                    VALID_ARCHS.join("|")
                ));
            }

            if g.model_dir.trim().is_empty() {
                errs.push(format!("{prefix}: model_dir must be non-empty"));
            }

            if g.arch == "dsv41" {
                if g.cache_dir.as_deref().map(str::trim).unwrap_or("").is_empty() {
                    errs.push(format!("{prefix}: arch 'dsv41' requires non-empty cache_dir"));
                }
                if g.kit_dir.as_deref().map(str::trim).unwrap_or("").is_empty() {
                    errs.push(format!("{prefix}: arch 'dsv41' requires non-empty kit_dir"));
                }
            }

            if let Some(ref q) = g.kv_quant {
                if !VALID_KV_QUANTS.contains(&q.as_str()) {
                    errs.push(format!(
                        "{prefix}: unknown kv_quant '{}' (expected one of: {})",
                        q,
                        VALID_KV_QUANTS.join("|")
                    ));
                }
            }

            if let Some(ref sm) = g.spec_mode {
                match canonical_spec_mode(sm) {
                    None => {
                        errs.push(format!(
                            "{prefix}: unknown spec_mode '{}' (expected one of: {})",
                            sm,
                            VALID_SPEC_MODES.join("|")
                        ));
                    }
                    Some("dflash")
                        if g.drafter_dir
                            .as_deref()
                            .map(str::trim)
                            .unwrap_or("")
                            .is_empty() =>
                    {
                        errs.push(format!(
                            "{prefix}: spec_mode 'dflash' requires non-empty drafter_dir"
                        ));
                    }
                    Some(_) => {}
                }
            }

            if g.w4a16_dense == Some(true) && g.w8a16_dense == Some(true) {
                errs.push(format!(
                    "{prefix}: w4a16_dense and w8a16_dense cannot both be true"
                ));
            }

            if let Some(min_free) = g.min_free_gib {
                if !min_free.is_finite() || min_free < 0.0 {
                    errs.push(format!("{prefix}: min_free_gib must be finite and >= 0"));
                }
            }

            if g.worker_port == 0 {
                errs.push(format!("{prefix}: worker_port must be > 0"));
            }

            if let Some(ref rdma) = g.rdma_devices {
                let devs: Vec<&str> = rdma.split(',').map(str::trim).collect();
                if devs.is_empty() || devs.iter().any(|d| d.is_empty() || !is_safe_rdma_dev(d)) {
                    errs.push(format!(
                        "{prefix}: rdma_devices '{}' contains invalid device name",
                        rdma
                    ));
                }
            }

            if g.nodes.is_empty() {
                errs.push(format!("{prefix}: nodes must contain at least one node"));
                continue;
            }

            let world = g.nodes.len();
            if world > 1 && g.tp_port == Some(0) {
                errs.push(format!("{prefix}: tp_port must be > 0 when world > 1"));
            }

            let mut seen_ranks = BTreeSet::new();
            let mut seen_host_dev = BTreeSet::new();

            for (ni, n) in g.nodes.iter().enumerate() {
                let np = format!("{prefix}.nodes[{ni}]");

                if !is_safe_host(&n.host) {
                    errs.push(format!(
                        "{np}: host '{}' is invalid (must be hostname/IP without whitespace or leading '-')",
                        n.host
                    ));
                }

                if let Some(ref unit) = n.systemd_unit {
                    if !is_safe_systemd_unit(unit) {
                        errs.push(format!("{np}: systemd_unit '{}' is invalid", unit));
                    }
                }

                if !seen_ranks.insert(n.rank) {
                    errs.push(format!("{np}: duplicate rank {}", n.rank));
                }

                if let Some(ref fip) = n.fabric_ip {
                    if fip.parse::<IpAddr>().is_err() {
                        errs.push(format!("{np}: fabric_ip '{}' is not a valid IP address", fip));
                    }
                } else if world > 1 {
                    errs.push(format!(
                        "{np}: fabric_ip is required for multi-node TP group (world={world})"
                    ));
                }

                let dev_key = (n.host.clone(), n.device_id.unwrap_or(0));
                if !seen_host_dev.insert(dev_key.clone()) {
                    errs.push(format!(
                        "{np}: duplicate host/device placement ({}, device {}) within group",
                        dev_key.0, dev_key.1
                    ));
                }

                // Register worker_port for rank 0 (listener) and tp_port for world > 1 rank 0
                if n.rank == 0 && g.worker_port > 0 && is_safe_host(&n.host) {
                    let key = (n.host.clone(), g.worker_port);
                    let owner = format!("group '{}' worker_port", g.name);
                    if let Some(existing) = port_owners.insert(key.clone(), owner.clone()) {
                        errs.push(format!(
                            "duplicate host:port {}:{} claimed by both {} and {}",
                            key.0, key.1, existing, owner
                        ));
                    }
                }
                if world > 1 && n.rank == 0 && is_safe_host(&n.host) {
                    let tp_port = g.effective_tp_port();
                    if tp_port > 0 {
                        let key = (n.host.clone(), tp_port);
                        let owner = format!("group '{}' tp_port", g.name);
                        if let Some(existing) = port_owners.insert(key.clone(), owner.clone()) {
                            errs.push(format!(
                                "duplicate host:port {}:{} claimed by both {} and {}",
                                key.0, key.1, existing, owner
                            ));
                        }
                    }
                }
            }

            // Contiguous ranks 0..world-1
            let expected: BTreeSet<u32> = (0..world as u32).collect();
            if seen_ranks != expected {
                let actual: Vec<String> = seen_ranks.iter().map(|r| r.to_string()).collect();
                errs.push(format!(
                    "{prefix}: TP ranks must be contiguous 0..{} (found [{}])",
                    world - 1,
                    actual.join(", ")
                ));
            }
        }

        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs)
        }
    }
}

fn is_safe_ident(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('.')
        && !s.starts_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn is_safe_user(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn is_safe_host(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':'))
}

fn is_safe_systemd_unit(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'@' | b'.' | b'_' | b':' | b'-'))
}

fn is_safe_rdma_dev(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'))
}

/// Strictly POSIX single-quote a string so it is completely immune to shell injection.
pub fn shell_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Join argv into a POSIX shell-quoted command string.
pub fn shell_join(argv: &[String]) -> String {
    argv.iter()
        .map(|a| shell_quote(a))
        .collect::<Vec<_>>()
        .join(" ")
}

fn expand_tilde(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest).to_string_lossy().into_owned();
        }
    }
    path.to_string()
}

/// Build safe `ssh` argument vector using `BatchMode=yes`, `ConnectTimeout=5`,
/// optional `-i <ssh_key>`, `--` option terminator, and `[user@]host`.
pub fn build_ssh_args(spec: &ClusterSpec, host: &str, remote_cmd: &str) -> Vec<String> {
    let mut args = vec![
        "-o".to_string(),
        "BatchMode=yes".to_string(),
        "-o".to_string(),
        "ConnectTimeout=5".to_string(),
    ];
    if let Some(ref key) = spec.ssh_key {
        args.push("-i".to_string());
        args.push(expand_tilde(key));
    }
    let target = match spec.ssh_user.as_deref() {
        Some(user) => format!("{user}@{host}"),
        None => host.to_string(),
    };
    args.push("--".to_string());
    args.push(target);
    args.push(remote_cmd.to_string());
    args
}

pub fn format_ssh_preview(spec: &ClusterSpec, host: &str, remote_cmd: &str) -> String {
    let mut full = Vec::with_capacity(10);
    full.push("ssh".to_string());
    full.extend(build_ssh_args(spec, host, remote_cmd));
    shell_join(&full)
}

#[derive(Debug)]
struct SshOutput {
    success: bool,
    exit_code: Option<i32>,
    stdout: String,
    stderr: String,
}

async fn run_ssh(spec: &ClusterSpec, host: &str, remote_cmd: &str) -> Result<SshOutput> {
    let args = build_ssh_args(spec, host, remote_cmd);
    let output = TokioCommand::new("ssh")
        .args(&args)
        .output()
        .await
        .with_context(|| format!("spawning ssh for host '{host}'"))?;
    Ok(SshOutput {
        success: output.status.success(),
        exit_code: output.status.code(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    })
}

/// Build `blackfold-worker` command argv (element 0 is binary path).
pub fn build_worker_argv(
    group: &WorkerGroupSpec,
    node: &NodeSpec,
    tp_master: Option<&str>,
) -> Vec<String> {
    let bin = node
        .binary
        .as_deref()
        .unwrap_or("blackfold-worker")
        .to_string();
    let mut argv = vec![bin, "--arch".to_string(), group.arch.clone()];

    if node.rank == 0 {
        argv.push("--bind".to_string());
        argv.push("0.0.0.0".to_string());
        argv.push("--port".to_string());
        argv.push(group.worker_port.to_string());
    }

    argv.push("--model".to_string());
    argv.push(group.model_dir.clone());

    let canonical_spec = group
        .spec_mode
        .as_deref()
        .map(|sm| canonical_spec_mode(sm).unwrap_or(sm));
    let disable_drafter = matches!(canonical_spec, Some("none") | Some("copy"));
    if !disable_drafter {
        if let Some(ref drafter) = group.drafter_dir {
            if !drafter.is_empty() {
                argv.push("--drafter".to_string());
                argv.push(drafter.clone());
            }
        }
    }

    if let Some(ref dir) = group.cache_dir {
        argv.push("--cache-dir".to_string());
        argv.push(dir.clone());
    }
    if let Some(ref dir) = group.kit_dir {
        argv.push("--kit-dir".to_string());
        argv.push(dir.clone());
    }
    if let Some(ref dir) = group.engram_dir {
        argv.push("--engram-dir".to_string());
        argv.push(dir.clone());
    }
    if let Some(v) = group.max_ctx {
        if group.arch == "dsv41" {
            argv.push("--pool-cap".to_string());
        } else {
            argv.push("--max-ctx".to_string());
        }
        argv.push(v.to_string());
    }
    if let Some(v) = group.max_slots {
        argv.push("--max-slots".to_string());
        argv.push(v.to_string());
    }
    if let Some(v) = group.prefill_chunk {
        argv.push("--prefill-chunk".to_string());
        argv.push(v.to_string());
    }
    if let Some(ref kv) = group.kv_quant {
        argv.push("--kv-quant".to_string());
        argv.push(kv.clone());
    }

    if let Some(mode) = canonical_spec {
        argv.push("--spec".to_string());
        argv.push(mode.to_string());
        if matches!(mode, "none" | "copy") && matches!(group.arch.as_str(), "dsv41" | "inkling2") {
            argv.push("--no-dspark".to_string());
        }
    }

    if group.w4a16_dense == Some(true) {
        argv.push("--w4a16-dense".to_string());
    }
    match group.w8a16_dense {
        Some(true) => argv.push("--w8a16-dense".to_string()),
        Some(false) => argv.push("--no-w8a16-dense".to_string()),
        None => {}
    }

    if let Some(dev) = node.device_id {
        argv.push("--device".to_string());
        argv.push(dev.to_string());
    }

    let world = group.world_size();
    if world > 1 {
        argv.push("--tp-rank".to_string());
        argv.push(node.rank.to_string());
        argv.push("--tp-world".to_string());
        argv.push(world.to_string());
        if let Some(master) = tp_master {
            argv.push("--tp-master".to_string());
            argv.push(master.to_string());
        }
        argv.push("--tp-port".to_string());
        argv.push(group.effective_tp_port().to_string());
        if let Some(ref rdma) = group.rdma_devices {
            if !rdma.trim().is_empty() {
                argv.push("--rdma".to_string());
                argv.push(rdma.clone());
            }
        }
    }

    argv
}

/// Build `blackfold-router` command argv (element 0 is binary path).
pub fn build_router_argv(spec: &ClusterSpec) -> Vec<String> {
    let bin = spec
        .router
        .binary
        .as_deref()
        .unwrap_or("blackfold-router")
        .to_string();
    let mut argv = vec![
        bin,
        "--bind".to_string(),
        spec.router.bind.clone(),
        "--port".to_string(),
        spec.router.port.to_string(),
        "--model-name".to_string(),
        spec.router.model_name.clone(),
    ];

    if let Some(ref ct) = spec.router.chat_template {
        argv.push("--chat-template".to_string());
        argv.push(ct.clone());
    }
    if let Some(ref routing) = spec.router.routing {
        argv.push("--routing".to_string());
        argv.push(routing.clone());
    }
    if let Some(spill) = spec.router.spillover_slots {
        argv.push("--spillover-slots".to_string());
        argv.push(spill.to_string());
    }

    for g in &spec.groups {
        if let Some(leader) = g.leader_node() {
            let endpoint = if leader.host == spec.router.host {
                format_host_port("127.0.0.1", g.worker_port)
            } else {
                format_host_port(&leader.host, g.worker_port)
            };
            argv.push("--worker".to_string());
            argv.push(endpoint);
        }
    }

    argv
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaunchPhase {
    Follower,
    Leader,
    Router,
}

#[derive(Debug, Clone)]
pub struct ServiceUnit {
    pub phase: LaunchPhase,
    pub role_label: String,
    pub slug: String,
    pub host: String,
    pub systemd_unit: Option<String>,
    pub argv: Vec<String>,
}

impl ServiceUnit {
    pub fn pid_file(&self, spec: &ClusterSpec) -> String {
        format!("{}/{}.pid", spec.run_dir(), self.slug)
    }

    pub fn log_file(&self, spec: &ClusterSpec) -> String {
        format!("{}/{}.log", spec.run_dir(), self.slug)
    }

    pub fn start_command(&self, spec: &ClusterSpec) -> String {
        if let Some(ref unit) = self.systemd_unit {
            format!("systemctl start {}", shell_quote(unit))
        } else {
            let run_dir = shell_quote(&spec.run_dir());
            let cmd = shell_join(&self.argv);
            let log = shell_quote(&self.log_file(spec));
            let pid = shell_quote(&self.pid_file(spec));
            format!(
                "mkdir -p -m 700 {run_dir} && {{ nohup {cmd} >{log} 2>&1 </dev/null & echo $! >{pid}; }}"
            )
        }
    }

    pub fn stop_command(&self, spec: &ClusterSpec) -> String {
        if let Some(ref unit) = self.systemd_unit {
            format!("systemctl stop {}", shell_quote(unit))
        } else {
            let pid = shell_quote(&self.pid_file(spec));
            format!(
                "if [ -f {pid} ]; then p=$(cat {pid}); if [ -n \"$p\" ] && kill -0 \"$p\" 2>/dev/null; then if [ ! -e \"/proc/$p/cmdline\" ] || tr '\\0' ' ' <\"/proc/$p/cmdline\" 2>/dev/null | grep -qi blackfold; then kill -TERM \"$p\" 2>/dev/null || true; for _ in 1 2 3 4 5; do kill -0 \"$p\" 2>/dev/null || break; sleep 1; done; kill -0 \"$p\" 2>/dev/null && kill -KILL \"$p\" 2>/dev/null || true; fi; fi; rm -f {pid}; fi"
            )
        }
    }

    pub fn logs_command(&self, spec: &ClusterSpec, lines: usize) -> String {
        if let Some(ref unit) = self.systemd_unit {
            format!(
                "journalctl -u {} -n {} --no-pager",
                shell_quote(unit),
                lines
            )
        } else {
            let log = shell_quote(&self.log_file(spec));
            format!(
                "if [ -f {log} ]; then tail -n {lines} {log}; else echo '(log file not found: '{log}')'; fi"
            )
        }
    }
}

/// Build ordered startup plan: followers (rank > 0) -> leaders (rank == 0) -> router.
pub fn build_service_units(spec: &ClusterSpec) -> Vec<ServiceUnit> {
    let mut followers = Vec::new();
    let mut leaders = Vec::new();

    for g in &spec.groups {
        let tp_master = g
            .leader_node()
            .and_then(|n| n.fabric_ip.as_deref());
        let mut nodes_sorted: Vec<&NodeSpec> = g.nodes.iter().collect();
        nodes_sorted.sort_by_key(|n| n.rank);

        for n in nodes_sorted {
            let argv = build_worker_argv(g, n, tp_master);
            let slug = format!("worker-{}-rank{}", g.name, n.rank);
            let role_label = format!("{}:r{}", g.name, n.rank);
            let unit = ServiceUnit {
                phase: if n.rank > 0 {
                    LaunchPhase::Follower
                } else {
                    LaunchPhase::Leader
                },
                role_label,
                slug,
                host: n.host.clone(),
                systemd_unit: n.systemd_unit.clone(),
                argv,
            };
            if n.rank > 0 {
                followers.push(unit);
            } else {
                leaders.push(unit);
            }
        }
    }

    let router = ServiceUnit {
        phase: LaunchPhase::Router,
        role_label: "router".to_string(),
        slug: "router".to_string(),
        host: spec.router.host.clone(),
        systemd_unit: spec.router.systemd_unit.clone(),
        argv: build_router_argv(spec),
    };

    let mut all = Vec::with_capacity(followers.len() + leaders.len() + 1);
    all.extend(followers);
    all.extend(leaders);
    all.push(router);
    all
}

/// Entrypoint for `blackfold cluster`.
pub async fn cmd_cluster(args: ClusterArgs) -> Result<()> {
    let file = args
        .file
        .ok_or_else(|| anyhow!("missing required cluster spec: pass -f/--file <cluster.json>"))?;
    let spec = ClusterSpec::load(&file)?;
    match args.action {
        ClusterCommand::Validate { json } => cmd_validate(&spec, json),
        ClusterCommand::Check => cmd_check(&spec).await,
        ClusterCommand::Up { dry_run, wait_secs } => cmd_up(&spec, dry_run, wait_secs).await,
        ClusterCommand::Status { json } => cmd_status(&spec, json).await,
        ClusterCommand::Down { dry_run } => cmd_down(&spec, dry_run).await,
        ClusterCommand::Logs { lines, node } => cmd_logs(&spec, lines, node.as_deref()).await,
    }
}

fn ensure_valid(spec: &ClusterSpec) -> Result<()> {
    if let Err(errs) = spec.validate() {
        let mut msg = format!(
            "Cluster spec '{}' failed validation ({} error{}):\n",
            spec.cluster_name,
            errs.len(),
            if errs.len() == 1 { "" } else { "s" }
        );
        for (i, e) in errs.iter().enumerate() {
            msg.push_str(&format!("  {}. {e}\n", i + 1));
        }
        bail!("{msg}");
    }
    Ok(())
}

fn cmd_validate(spec: &ClusterSpec, json: bool) -> Result<()> {
    ensure_valid(spec)?;
    if json {
        println!("{}", serde_json::to_string_pretty(spec)?);
        return Ok(());
    }

    let total_nodes: usize = spec.groups.iter().map(|g| g.nodes.len()).sum();
    let unique_hosts = spec.unique_hosts();

    println!("Cluster Spec VALID: {}", spec.cluster_name);
    println!(
        "Router:   http://{} (bind {}, model '{}', routing={}, template={})",
        format_host_port(&spec.router.host, spec.router.port),
        spec.router.bind,
        spec.router.model_name,
        spec.router.routing.as_deref().unwrap_or("sticky"),
        spec.router.chat_template.as_deref().unwrap_or("auto")
    );
    println!(
        "Fleet:    {} group(s), {} worker rank(s) across {} unique host(s)",
        spec.groups.len(),
        total_nodes,
        unique_hosts.len()
    );
    println!();
    println!(
        "{:<18} {:<9} {:<6} {:<5} {:<28} {:<16} {:<4} {:<9} {:<7} {:<17} {:<16}",
        "GROUP", "ARCH", "TOPO", "RANK", "HOST", "FABRIC_IP", "DEV", "PORT", "KV", "SPEC", "SUPERVISOR"
    );
    println!("{}", "-".repeat(143));

    for g in &spec.groups {
        let topo = if g.world_size() > 1 {
            format!("TP={}", g.world_size())
        } else {
            "DP=1".to_string()
        };
        let kv = g.kv_quant.as_deref().unwrap_or("auto");
        let spec_mode = g.spec_mode.as_deref().unwrap_or("auto");
        let mut nodes: Vec<&NodeSpec> = g.nodes.iter().collect();
        nodes.sort_by_key(|n| n.rank);
        for n in nodes {
            let fip = n.fabric_ip.as_deref().unwrap_or("-");
            let dev = n
                .device_id
                .map(|d| d.to_string())
                .unwrap_or_else(|| "0".to_string());
            let port = if n.rank == 0 {
                g.worker_port.to_string()
            } else {
                format!("tp:{}", g.effective_tp_port())
            };
            let sup = n
                .systemd_unit
                .as_deref()
                .map(|u| format!("systemd:{u}"))
                .unwrap_or_else(|| "nohup/pid".to_string());
            println!(
                "{:<18} {:<9} {:<6} {:<5} {:<28} {:<16} {:<4} {:<9} {:<7} {:<17} {:<16}",
                truncate(&g.name, 17),
                &g.arch,
                topo,
                n.rank,
                truncate(&n.host, 27),
                truncate(fip, 15),
                dev,
                port,
                kv,
                truncate(spec_mode, 16),
                truncate(&sup, 15)
            );
        }
    }
    Ok(())
}

#[derive(Debug, Default)]
struct HostCheckReq {
    host: String,
    has_workers: bool,
    min_free_gib: f64,
    binaries: Vec<String>,
    rdma_devices: Vec<String>,
}

#[derive(Debug, Default)]
struct ParsedHostCheck {
    mem_avail_gib: Option<f64>,
    mem_total_gib: Option<f64>,
    gpus: Vec<String>,
    gpu_procs: Vec<String>,
    no_nvidia_smi: bool,
    ibv_devs: BTreeSet<String>,
    no_ibv_devices: bool,
    rdma_mtu: BTreeMap<String, (String, u32)>,
    bins_ok: BTreeSet<usize>,
    bins_miss: BTreeSet<usize>,
}

fn build_check_remote_script(req: &HostCheckReq) -> String {
    let mut s = String::new();
    s.push_str(
        "awk '/^MemAvailable:/ {print \"BF_MEM_AVAIL_KB=\" $2} /^MemTotal:/ {print \"BF_MEM_TOTAL_KB=\" $2}' /proc/meminfo 2>/dev/null || true; ",
    );
    if req.has_workers {
        s.push_str(
            "if command -v nvidia-smi >/dev/null 2>&1; then \
             nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | sed 's/^/BF_GPU=/' || true; \
             nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/BF_GPU_PROC=/' || true; \
             else echo BF_NO_NVIDIA_SMI=1; fi; ",
        );
    }
    if !req.rdma_devices.is_empty() {
        s.push_str(
            "if command -v ibv_devices >/dev/null 2>&1; then \
             ibv_devices 2>/dev/null | awk 'NR>2 && $1 != \"\" {print \"BF_IBV_DEV=\" $1}' || true; \
             else echo BF_NO_IBV_DEVICES=1; fi; ",
        );
        s.push_str(
            "if command -v ibdev2netdev >/dev/null 2>&1; then \
             ibdev2netdev 2>/dev/null | while read -r dev p1 port p2 net rest; do \
             [ -n \"$dev\" ] && [ -n \"$net\" ] || continue; \
             mtu=$(cat \"/sys/class/net/$net/mtu\" 2>/dev/null || echo 0); \
             echo \"BF_RDMA_NET=${dev}|${net}|${mtu}\"; done; fi; ",
        );
    }
    for (idx, bin) in req.binaries.iter().enumerate() {
        let q = shell_quote(bin);
        s.push_str(&format!(
            "if [ -x {q} ] || command -v {q} >/dev/null 2>&1; then echo BF_BIN_OK={idx}; else echo BF_BIN_MISS={idx}; fi; "
        ));
    }
    s
}

fn parse_check_output(stdout: &str) -> ParsedHostCheck {
    let mut out = ParsedHostCheck::default();
    for line in stdout.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("BF_MEM_AVAIL_KB=") {
            if let Ok(kb) = v.parse::<f64>() {
                out.mem_avail_gib = Some(kb / 1_048_576.0);
            }
        } else if let Some(v) = line.strip_prefix("BF_MEM_TOTAL_KB=") {
            if let Ok(kb) = v.parse::<f64>() {
                out.mem_total_gib = Some(kb / 1_048_576.0);
            }
        } else if let Some(v) = line.strip_prefix("BF_GPU=") {
            if !v.is_empty() {
                out.gpus.push(v.to_string());
            }
        } else if let Some(v) = line.strip_prefix("BF_GPU_PROC=") {
            if !v.is_empty() {
                out.gpu_procs.push(v.to_string());
            }
        } else if line == "BF_NO_NVIDIA_SMI=1" {
            out.no_nvidia_smi = true;
        } else if let Some(v) = line.strip_prefix("BF_IBV_DEV=") {
            if !v.is_empty() {
                out.ibv_devs.insert(v.to_string());
            }
        } else if line == "BF_NO_IBV_DEVICES=1" {
            out.no_ibv_devices = true;
        } else if let Some(v) = line.strip_prefix("BF_RDMA_NET=") {
            let parts: Vec<&str> = v.split('|').collect();
            if parts.len() == 3 {
                if let Ok(mtu) = parts[2].parse::<u32>() {
                    out.rdma_mtu
                        .insert(parts[0].to_string(), (parts[1].to_string(), mtu));
                }
            }
        } else if let Some(v) = line.strip_prefix("BF_BIN_OK=") {
            if let Ok(i) = v.parse::<usize>() {
                out.bins_ok.insert(i);
            }
        } else if let Some(v) = line.strip_prefix("BF_BIN_MISS=") {
            if let Ok(i) = v.parse::<usize>() {
                out.bins_miss.insert(i);
            }
        }
    }
    out
}

fn collect_host_check_reqs(spec: &ClusterSpec) -> Vec<HostCheckReq> {
    let mut by_host: BTreeMap<String, HostCheckReq> = BTreeMap::new();
    for h in spec.unique_hosts() {
        by_host.insert(
            h.clone(),
            HostCheckReq {
                host: h,
                ..Default::default()
            },
        );
    }

    if let Some(req) = by_host.get_mut(&spec.router.host) {
        let bin = spec
            .router
            .binary
            .as_deref()
            .unwrap_or("blackfold-router")
            .to_string();
        if !req.binaries.contains(&bin) {
            req.binaries.push(bin);
        }
    }

    for g in &spec.groups {
        let mut group_hosts_seen = BTreeSet::new();
        for n in &g.nodes {
            if let Some(req) = by_host.get_mut(&n.host) {
                req.has_workers = true;
                if group_hosts_seen.insert(n.host.clone()) {
                    if let Some(min_free) = g.min_free_gib {
                        req.min_free_gib += min_free;
                    }
                }
                let bin = n
                    .binary
                    .as_deref()
                    .unwrap_or("blackfold-worker")
                    .to_string();
                if !req.binaries.contains(&bin) {
                    req.binaries.push(bin);
                }
                for dev in g.rdma_device_list() {
                    if !req.rdma_devices.contains(&dev) {
                        req.rdma_devices.push(dev);
                    }
                }
            }
        }
    }

    spec.unique_hosts()
        .into_iter()
        .filter_map(|h| by_host.remove(&h))
        .collect()
}

async fn cmd_check(spec: &ClusterSpec) -> Result<()> {
    ensure_valid(spec)?;
    let reqs = collect_host_check_reqs(spec);
    println!(
        "Running SSH preflight across {} host(s) for cluster '{}'...\n",
        reqs.len(),
        spec.cluster_name
    );

    let mut join_set = JoinSet::new();
    for (idx, req) in reqs.into_iter().enumerate() {
        let spec_c = spec.clone();
        join_set.spawn(async move {
            let script = build_check_remote_script(&req);
            let res = run_ssh(&spec_c, &req.host, &script).await;
            (idx, req, res)
        });
    }

    let mut results = Vec::new();
    while let Some(joined) = join_set.join_next().await {
        results.push(joined?);
    }
    results.sort_by_key(|(idx, _, _)| *idx);

    let mut hard_failures = 0usize;
    let mut warnings = 0usize;

    for (_, req, res) in results {
        println!("=== Host: {} ===", req.host);
        let ssh = match res {
            Ok(o) => o,
            Err(e) => {
                println!("  [FAIL] ssh         : {e}");
                hard_failures += 1;
                println!();
                continue;
            }
        };
        if !ssh.success {
            println!(
                "  [FAIL] ssh         : unreachable (exit {:?}): {}",
                ssh.exit_code,
                ssh.stderr.trim()
            );
            hard_failures += 1;
            println!();
            continue;
        }
        println!("  [OK]   ssh         : reachable");

        let parsed = parse_check_output(&ssh.stdout);

        // Memory check
        match (parsed.mem_avail_gib, parsed.mem_total_gib) {
            (Some(avail), Some(total)) => {
                if req.min_free_gib > 0.0 && avail < req.min_free_gib {
                    println!(
                        "  [FAIL] memory      : MemAvailable={avail:.1} GiB / {total:.1} GiB (required >= {:.1} GiB)",
                        req.min_free_gib
                    );
                    hard_failures += 1;
                } else {
                    println!(
                        "  [OK]   memory      : MemAvailable={avail:.1} GiB / {total:.1} GiB (required >= {:.1} GiB)",
                        req.min_free_gib
                    );
                }
            }
            _ => {
                println!("  [WARN] memory      : could not parse /proc/meminfo");
                warnings += 1;
            }
        }

        // GPU check (only required on hosts running worker ranks)
        if !req.has_workers {
            println!("  [SKIP] gpu         : router-only host (no worker ranks)");
        } else {
            if parsed.no_nvidia_smi {
                println!("  [FAIL] gpu         : nvidia-smi not found");
                hard_failures += 1;
            } else if parsed.gpus.is_empty() {
                println!("  [FAIL] gpu         : no GPUs reported by nvidia-smi");
                hard_failures += 1;
            } else {
                println!("  [OK]   gpu         : {} device(s)", parsed.gpus.len());
                for g in &parsed.gpus {
                    println!("           - {g}");
                }
            }

            // Conflicting GPU processes
            if parsed.gpu_procs.is_empty() {
                println!("  [OK]   gpu_procs   : none running");
            } else {
                println!(
                    "  [WARN] gpu_procs   : {} active compute process(es) detected",
                    parsed.gpu_procs.len()
                );
                warnings += 1;
                for p in &parsed.gpu_procs {
                    println!("           - {p}");
                }
            }
        }

        // RDMA / RoCEv2 check
        if !req.rdma_devices.is_empty() {
            if parsed.no_ibv_devices {
                println!("  [FAIL] rdma        : ibv_devices not installed");
                hard_failures += 1;
            } else {
                for dev in &req.rdma_devices {
                    if !parsed.ibv_devs.contains(dev) {
                        println!("  [FAIL] rdma        : device '{dev}' not found in ibv_devices");
                        hard_failures += 1;
                    } else if let Some((net, mtu)) = parsed.rdma_mtu.get(dev) {
                        if *mtu >= 9000 {
                            println!("  [OK]   rdma        : {dev} -> {net} (MTU {mtu})");
                        } else {
                            println!(
                                "  [WARN] rdma        : {dev} -> {net} (MTU {mtu}, recommend 9000 for RoCEv2)"
                            );
                            warnings += 1;
                        }
                    } else {
                        println!("  [OK]   rdma        : {dev} present (ibdev2netdev unavailable)");
                    }
                }
            }
        }

        // Binary existence check
        for (idx, bin) in req.binaries.iter().enumerate() {
            if parsed.bins_ok.contains(&idx) {
                println!("  [OK]   binary      : {bin}");
            } else {
                println!("  [FAIL] binary      : missing or non-executable '{bin}'");
                hard_failures += 1;
            }
        }
        println!();
    }

    if hard_failures > 0 {
        bail!("Preflight failed: {hard_failures} failure(s), {warnings} warning(s)");
    }
    println!("Preflight PASSED (0 failures, {warnings} warning(s)).");
    Ok(())
}

async fn cmd_up(spec: &ClusterSpec, dry_run: bool, wait_secs: u64) -> Result<()> {
    ensure_valid(spec)?;
    let units = build_service_units(spec);

    let phases = [
        (LaunchPhase::Follower, "Phase 1/3: Follower ranks (rank > 0)"),
        (LaunchPhase::Leader, "Phase 2/3: Leader ranks (rank == 0)"),
        (LaunchPhase::Router, "Phase 3/3: Router"),
    ];

    if dry_run {
        println!(
            "[DRY-RUN] Cluster '{}' startup plan ({} unit(s)):\n",
            spec.cluster_name,
            units.len()
        );
        for (phase, title) in &phases {
            let batch: Vec<&ServiceUnit> = units.iter().filter(|u| &u.phase == phase).collect();
            if batch.is_empty() {
                continue;
            }
            println!("== {title} ==");
            for u in batch {
                let remote = u.start_command(spec);
                println!("  [{}] {}", u.role_label, format_ssh_preview(spec, &u.host, &remote));
            }
            println!();
        }
        println!(
            "== Readiness probe ==\n  GET http://{}/v1/models (timeout {}s)",
            format_host_port(&spec.router.host, spec.router.port),
            wait_secs
        );
        return Ok(());
    }

    for (phase, title) in &phases {
        let batch: Vec<&ServiceUnit> = units.iter().filter(|u| &u.phase == phase).collect();
        if batch.is_empty() {
            continue;
        }
        println!("==> {title}");
        for u in &batch {
            let remote = u.start_command(spec);
            print!("  Starting [{}] on {} ... ", u.role_label, u.host);
            let out = run_ssh(spec, &u.host, &remote).await?;
            if !out.success {
                println!("FAILED");
                bail!(
                    "failed to start [{}] on {} (exit {:?}): {}",
                    u.role_label,
                    u.host,
                    out.exit_code,
                    out.stderr.trim()
                );
            }
            println!("ok");
        }
        if *phase != LaunchPhase::Router {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }

    let url = format!(
        "http://{}/v1/models",
        format_host_port(&spec.router.host, spec.router.port)
    );
    println!("==> Waiting for router readiness at {url} (timeout {wait_secs}s)...");
    let client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(5))
        .build()?;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(wait_secs);
    loop {
        if let Ok(resp) = client.get(&url).send().await {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<serde_json::Value>().await {
                    let models: Vec<&str> = val["data"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|m| m["id"].as_str())
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    println!(
                        "Cluster '{}' is UP! Router ready at {} (models: {})",
                        spec.cluster_name,
                        url,
                        if models.is_empty() {
                            spec.router.model_name.clone()
                        } else {
                            models.join(", ")
                        }
                    );
                    return Ok(());
                }
            }
        }
        if tokio::time::Instant::now() >= deadline {
            bail!(
                "router at {} did not become ready within {}s; inspect logs with `blackfold cluster -f <file> logs`",
                url,
                wait_secs
            );
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

async fn cmd_down(spec: &ClusterSpec, dry_run: bool) -> Result<()> {
    ensure_valid(spec)?;
    let units = build_service_units(spec);

    let phases = [
        (LaunchPhase::Router, "Phase 1/3: Stop router"),
        (LaunchPhase::Leader, "Phase 2/3: Stop leader ranks (rank == 0)"),
        (LaunchPhase::Follower, "Phase 3/3: Stop follower ranks (rank > 0)"),
    ];

    if dry_run {
        println!(
            "[DRY-RUN] Cluster '{}' shutdown plan ({} unit(s)):\n",
            spec.cluster_name,
            units.len()
        );
        for (phase, title) in &phases {
            let batch: Vec<&ServiceUnit> = units.iter().filter(|u| &u.phase == phase).collect();
            if batch.is_empty() {
                continue;
            }
            println!("== {title} ==");
            for u in batch {
                let remote = u.stop_command(spec);
                println!("  [{}] {}", u.role_label, format_ssh_preview(spec, &u.host, &remote));
            }
            println!();
        }
        return Ok(());
    }

    let mut errors = Vec::new();
    for (phase, title) in &phases {
        let batch: Vec<&ServiceUnit> = units.iter().filter(|u| &u.phase == phase).collect();
        if batch.is_empty() {
            continue;
        }
        println!("==> {title}");
        for u in batch {
            let remote = u.stop_command(spec);
            print!("  Stopping [{}] on {} ... ", u.role_label, u.host);
            match run_ssh(spec, &u.host, &remote).await {
                Ok(out) if out.success => println!("ok"),
                Ok(out) => {
                    println!("FAILED ({})", out.stderr.trim());
                    errors.push(format!("[{}] on {}: {}", u.role_label, u.host, out.stderr.trim()));
                }
                Err(e) => {
                    println!("ERROR ({e})");
                    errors.push(format!("[{}] on {}: {e}", u.role_label, u.host));
                }
            }
        }
    }

    if !errors.is_empty() {
        bail!("Errors during cluster shutdown:\n  - {}", errors.join("\n  - "));
    }
    println!("Cluster '{}' stopped cleanly.", spec.cluster_name);
    Ok(())
}

#[derive(Debug, Serialize)]
struct ServiceStatusRow {
    role: String,
    host: String,
    supervisor: String,
    state: String,
    gpu_mem: String,
    mem_avail: String,
}

#[derive(Debug, Serialize)]
struct FleetStatusReport {
    cluster_name: String,
    services: Vec<ServiceStatusRow>,
    router_endpoint: String,
    router_models: Option<Vec<String>>,
    router_metrics: Option<serde_json::Value>,
    router_error: Option<String>,
}

fn build_status_remote_script(spec: &ClusterSpec, host_units: &[&ServiceUnit]) -> String {
    let mut s = String::new();
    s.push_str(
        "awk '/^MemAvailable:/ {print \"BF_MEM_AVAIL_KB=\" $2} /^MemTotal:/ {print \"BF_MEM_TOTAL_KB=\" $2}' /proc/meminfo 2>/dev/null || true; ",
    );
    s.push_str(
        "if command -v nvidia-smi >/dev/null 2>&1; then \
         nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | sed 's/^/BF_GPU_MEM=/' || true; fi; ",
    );
    for (idx, u) in host_units.iter().enumerate() {
        if let Some(ref unit) = u.systemd_unit {
            let q = shell_quote(unit);
            s.push_str(&format!(
                "st=$(systemctl is-active {q} 2>/dev/null || echo inactive); echo \"BF_SVC={idx}|systemd|${{st}}\"; "
            ));
        } else {
            let q = shell_quote(&u.pid_file(spec));
            s.push_str(&format!(
                "if [ -f {q} ]; then p=$(cat {q} 2>/dev/null || true); \
                 if [ -n \"$p\" ] && kill -0 \"$p\" 2>/dev/null; then echo \"BF_SVC={idx}|pid:${{p}}|active\"; \
                 else echo \"BF_SVC={idx}|pid:${{p:-none}}|dead\"; fi; \
                 else echo \"BF_SVC={idx}|pid|stopped\"; fi; "
            ));
        }
    }
    s
}

#[derive(Debug, Default)]
struct ParsedHostStatus {
    mem_avail_gib: Option<f64>,
    mem_total_gib: Option<f64>,
    gpu_mem: Option<String>,
    svc_states: BTreeMap<usize, (String, String)>,
}

fn parse_status_output(stdout: &str) -> ParsedHostStatus {
    let mut out = ParsedHostStatus::default();
    for line in stdout.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("BF_MEM_AVAIL_KB=") {
            if let Ok(kb) = v.parse::<f64>() {
                out.mem_avail_gib = Some(kb / 1_048_576.0);
            }
        } else if let Some(v) = line.strip_prefix("BF_MEM_TOTAL_KB=") {
            if let Ok(kb) = v.parse::<f64>() {
                out.mem_total_gib = Some(kb / 1_048_576.0);
            }
        } else if let Some(v) = line.strip_prefix("BF_GPU_MEM=") {
            let parts: Vec<&str> = v.split(',').map(str::trim).collect();
            if parts.len() == 2 {
                out.gpu_mem = Some(format!("{}/{} MiB", parts[0], parts[1]));
            } else if !v.is_empty() {
                out.gpu_mem = Some(v.to_string());
            }
        } else if let Some(v) = line.strip_prefix("BF_SVC=") {
            let parts: Vec<&str> = v.splitn(3, '|').collect();
            if parts.len() == 3 {
                if let Ok(idx) = parts[0].parse::<usize>() {
                    out.svc_states
                        .insert(idx, (parts[1].to_string(), parts[2].to_string()));
                }
            }
        }
    }
    out
}

async fn cmd_status(spec: &ClusterSpec, json: bool) -> Result<()> {
    ensure_valid(spec)?;
    let units = build_service_units(spec);
    let unique_hosts = spec.unique_hosts();

    let mut join_set = JoinSet::new();
    for host in unique_hosts {
        let spec_c = spec.clone();
        let host_units: Vec<ServiceUnit> = units
            .iter()
            .filter(|u| u.host == host)
            .cloned()
            .collect();
        join_set.spawn(async move {
            let refs: Vec<&ServiceUnit> = host_units.iter().collect();
            let script = build_status_remote_script(&spec_c, &refs);
            let res = run_ssh(&spec_c, &host, &script).await;
            (host, host_units, res)
        });
    }

    // Query router /v1/models and /metrics concurrently while SSH runs
    let router_base = format!(
        "http://{}",
        format_host_port(&spec.router.host, spec.router.port)
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(5))
        .build()?;
    let models_fut = client.get(format!("{router_base}/v1/models")).send();
    let metrics_fut = client.get(format!("{router_base}/metrics")).send();

    let mut host_map: BTreeMap<String, (Vec<ServiceUnit>, Result<SshOutput>)> = BTreeMap::new();
    while let Some(joined) = join_set.join_next().await {
        let (h, hu, res) = joined?;
        host_map.insert(h, (hu, res));
    }

    let mut rows = Vec::new();
    for u in &units {
        let (gpu_mem, mem_avail, supervisor, state) = match host_map.get(&u.host) {
            Some((hu, Ok(out))) if out.success => {
                let parsed = parse_status_output(&out.stdout);
                let idx = hu.iter().position(|x| x.slug == u.slug);
                let (sup, st) = idx
                    .and_then(|i| parsed.svc_states.get(&i).cloned())
                    .unwrap_or_else(|| ("-".to_string(), "unknown".to_string()));
                let gm = parsed.gpu_mem.unwrap_or_else(|| "-".to_string());
                let ma = match (parsed.mem_avail_gib, parsed.mem_total_gib) {
                    (Some(a), Some(t)) => format!("{a:.1}/{t:.1} GiB"),
                    (Some(a), None) => format!("{a:.1} GiB"),
                    _ => "-".to_string(),
                };
                (gm, ma, sup, st)
            }
            _ => (
                "-".to_string(),
                "-".to_string(),
                u.systemd_unit
                    .clone()
                    .unwrap_or_else(|| "pid".to_string()),
                "ssh-unreachable".to_string(),
            ),
        };
        rows.push(ServiceStatusRow {
            role: u.role_label.clone(),
            host: u.host.clone(),
            supervisor,
            state,
            gpu_mem,
            mem_avail,
        });
    }

    let mut router_models = None;
    let mut router_metrics = None;
    let mut router_error = None;

    match models_fut.await {
        Ok(resp) if resp.status().is_success() => {
            if let Ok(val) = resp.json::<serde_json::Value>().await {
                let ids: Vec<String> = val["data"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|m| m["id"].as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                router_models = Some(ids);
            }
        }
        Ok(resp) => {
            router_error = Some(format!("/v1/models returned HTTP {}", resp.status()));
        }
        Err(e) => {
            router_error = Some(format!("unreachable ({e})"));
        }
    }

    if let Ok(resp) = metrics_fut.await {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<serde_json::Value>().await {
                router_metrics = Some(val);
            }
        }
    }

    let report = FleetStatusReport {
        cluster_name: spec.cluster_name.clone(),
        services: rows,
        router_endpoint: router_base,
        router_models,
        router_metrics,
        router_error,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("Cluster: {}", report.cluster_name);
    println!(
        "{:<18} {:<28} {:<16} {:<16} {:<18} {:<18}",
        "ROLE", "HOST", "SUPERVISOR", "STATE", "GPU MEM", "MEM AVAIL"
    );
    println!("{}", "-".repeat(118));
    for r in &report.services {
        println!(
            "{:<18} {:<28} {:<16} {:<16} {:<18} {:<18}",
            truncate(&r.role, 17),
            truncate(&r.host, 27),
            truncate(&r.supervisor, 15),
            truncate(&r.state, 15),
            truncate(&r.gpu_mem, 17),
            truncate(&r.mem_avail, 17)
        );
    }

    println!("\nRouter Endpoint: {}", report.router_endpoint);
    if let Some(ref err) = report.router_error {
        println!("  HTTP Health  : DOWN ({err})");
    } else {
        let models_str = report
            .router_models
            .as_deref()
            .map(|m| m.join(", "))
            .unwrap_or_else(|| "-".to_string());
        println!("  /v1/models   : {models_str}");
    }
    if let Some(ref m) = report.router_metrics {
        println!(
            "  /metrics     : total={} active={} completed={} failed={} ttft_p50={:.1}ms ttft_p99={:.1}ms",
            m["total_requests"].as_u64().unwrap_or(0),
            m["active_requests"].as_u64().unwrap_or(0),
            m["completed_requests"].as_u64().unwrap_or(0),
            m["failed_requests"].as_u64().unwrap_or(0),
            m["ttft_p50_ms"].as_f64().unwrap_or(0.0),
            m["ttft_p99_ms"].as_f64().unwrap_or(0.0),
        );
        if let Some(workers) = m["workers"].as_array() {
            for w in workers {
                println!(
                    "    worker {:<26} healthy={:<5} active_slots={} ewma_tps={:.1} routed={}",
                    w["addr"].as_str().unwrap_or("-"),
                    w["healthy"].as_bool().unwrap_or(false),
                    w["active_slots"].as_u64().unwrap_or(0),
                    w["ewma_tps"].as_f64().unwrap_or(0.0),
                    w["routed_requests"].as_u64().unwrap_or(0)
                );
            }
        }
    }

    Ok(())
}

async fn cmd_logs(spec: &ClusterSpec, lines: usize, node_filter: Option<&str>) -> Result<()> {
    ensure_valid(spec)?;
    let valid_hosts = spec.unique_hosts();
    if let Some(target) = node_filter {
        if !valid_hosts.iter().any(|h| h == target) {
            return Err(anyhow!(
                "host '{}' is not in cluster '{}' (valid hosts: {})",
                target,
                spec.cluster_name,
                valid_hosts.join(", ")
            ));
        }
    }

    let units: Vec<ServiceUnit> = build_service_units(spec)
        .into_iter()
        .filter(|u| node_filter.map(|f| u.host == f).unwrap_or(true))
        .collect();

    for u in units {
        let source = u
            .systemd_unit
            .as_deref()
            .map(|s| format!("journalctl -u {s}"))
            .unwrap_or_else(|| u.log_file(spec));
        println!("=== [{}] {} ({}) ===", u.role_label, u.host, source);
        let remote = u.logs_command(spec, lines);
        match run_ssh(spec, &u.host, &remote).await {
            Ok(out) => {
                if !out.stdout.is_empty() {
                    print!("{}", out.stdout);
                    if !out.stdout.ends_with('\n') {
                        println!();
                    }
                }
                if !out.success && !out.stderr.trim().is_empty() {
                    eprintln!("[stderr] {}", out.stderr.trim());
                }
            }
            Err(e) => {
                eprintln!("[error] failed to fetch logs from {}: {e}", u.host);
            }
        }
        println!();
    }

    Ok(())
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_router() -> RouterSpec {
        RouterSpec {
            host: "spark-01.example.internal".to_string(),
            bind: "0.0.0.0".to_string(),
            port: 8210,
            model_name: "Test-Model-BLACKFOLDX".to_string(),
            chat_template: Some("auto".to_string()),
            routing: Some("sticky".to_string()),
            spillover_slots: Some(1),
            binary: Some("/opt/blackfold/build/blackfold-router".to_string()),
            systemd_unit: None,
        }
    }

    #[test]
    fn parses_and_validates_example_cluster_json() {
        let example_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../recipes/platform/dgx-spark-gb10/cluster.example.json");
        let spec = ClusterSpec::load(&example_path)
            .expect("cluster.example.json should parse cleanly");
        if let Err(errs) = spec.validate() {
            panic!("cluster.example.json failed validation: {errs:?}");
        }
        assert_eq!(spec.groups.len(), 3);
        assert_eq!(spec.groups[0].arch, "glm5");
        assert_eq!(spec.groups[0].world_size(), 2);
        assert_eq!(spec.groups[1].arch, "qwen4");
        assert_eq!(spec.groups[2].arch, "qwen4");
    }

    #[test]
    fn validates_dp2_qwen4_tp2_glm5_and_tp4_dsv41() {
        let spec = ClusterSpec {
            cluster_name: "multi-arch-fleet".to_string(),
            ssh_user: Some("operator".to_string()),
            ssh_key: Some("~/.ssh/id_ed25519".to_string()),
            router: sample_router(),
            groups: vec![
                // DP=2 Qwen4 across two hosts
                WorkerGroupSpec {
                    name: "qwen4-dp0".to_string(),
                    arch: "qwen4".to_string(),
                    model_dir: "/srv/models/qwen4".to_string(),
                    drafter_dir: Some("/srv/models/qwen4-dflash2".to_string()),
                    cache_dir: None,
                    kit_dir: None,
                    engram_dir: None,
                    max_ctx: Some(262144),
                    max_slots: Some(4),
                    prefill_chunk: Some(2048),
                    kv_quant: Some("fp8".to_string()),
                    spec_mode: Some("auto".to_string()),
                    w8a16_dense: None,
                    w4a16_dense: Some(true),
                    rdma_devices: None,
                    tp_port: None,
                    worker_port: 9120,
                    min_free_gib: Some(40.0),
                    nodes: vec![NodeSpec {
                        host: "spark-01.example.internal".to_string(),
                        fabric_ip: None,
                        rank: 0,
                        device_id: Some(0),
                        binary: None,
                        systemd_unit: None,
                    }],
                },
                WorkerGroupSpec {
                    name: "qwen4-dp1".to_string(),
                    arch: "qwen4".to_string(),
                    model_dir: "/srv/models/qwen4".to_string(),
                    drafter_dir: Some("/srv/models/qwen4-dflash2".to_string()),
                    cache_dir: None,
                    kit_dir: None,
                    engram_dir: None,
                    max_ctx: Some(262144),
                    max_slots: Some(4),
                    prefill_chunk: Some(2048),
                    kv_quant: Some("q4".to_string()),
                    spec_mode: Some("dual_sam".to_string()),
                    w8a16_dense: None,
                    w4a16_dense: Some(true),
                    rdma_devices: None,
                    tp_port: None,
                    worker_port: 9120,
                    min_free_gib: Some(40.0),
                    nodes: vec![NodeSpec {
                        host: "spark-02.example.internal".to_string(),
                        fabric_ip: None,
                        rank: 0,
                        device_id: Some(0),
                        binary: None,
                        systemd_unit: None,
                    }],
                },
                // TP=2 GLM-5
                WorkerGroupSpec {
                    name: "glm5-tp2".to_string(),
                    arch: "glm5".to_string(),
                    model_dir: "/srv/models/glm5".to_string(),
                    drafter_dir: Some("/srv/models/glm5-dflash2".to_string()),
                    cache_dir: None,
                    kit_dir: None,
                    engram_dir: None,
                    max_ctx: Some(2097152),
                    max_slots: Some(1),
                    prefill_chunk: Some(1024),
                    kv_quant: Some("fp8".to_string()),
                    spec_mode: Some("dflash".to_string()),
                    w8a16_dense: Some(true),
                    w4a16_dense: None,
                    rdma_devices: Some("rocep1s0f1,roceP2p1s0f1".to_string()),
                    tp_port: Some(29640),
                    worker_port: 9150,
                    min_free_gib: Some(96.0),
                    nodes: vec![
                        NodeSpec {
                            host: "spark-03.example.internal".to_string(),
                            fabric_ip: Some("198.51.100.13".to_string()),
                            rank: 0,
                            device_id: Some(0),
                            binary: None,
                            systemd_unit: Some("blackfold-glm5-r0.service".to_string()),
                        },
                        NodeSpec {
                            host: "spark-04.example.internal".to_string(),
                            fabric_ip: Some("198.51.100.14".to_string()),
                            rank: 1,
                            device_id: Some(0),
                            binary: None,
                            systemd_unit: Some("blackfold-glm5-r1.service".to_string()),
                        },
                    ],
                },
                // TP=4 DSV4.1
                WorkerGroupSpec {
                    name: "dsv41-tp4".to_string(),
                    arch: "dsv41".to_string(),
                    model_dir: "/srv/models/dsv41".to_string(),
                    drafter_dir: None,
                    cache_dir: Some("/srv/cache/dsv41-tp4".to_string()),
                    kit_dir: Some("/srv/kits/sm121-v0.6.0".to_string()),
                    engram_dir: Some("/srv/models/dsv41-engram".to_string()),
                    max_ctx: Some(131072),
                    max_slots: Some(2),
                    prefill_chunk: Some(1024),
                    kv_quant: Some("bf16".to_string()),
                    spec_mode: Some("none".to_string()),
                    w8a16_dense: None,
                    w4a16_dense: None,
                    rdma_devices: Some("rocep1s0f1,roceP2p1s0f1".to_string()),
                    tp_port: Some(29620),
                    worker_port: 9160,
                    min_free_gib: Some(98.0),
                    nodes: vec![
                        NodeSpec {
                            host: "spark-05.example.internal".to_string(),
                            fabric_ip: Some("203.0.113.15".to_string()),
                            rank: 0,
                            device_id: Some(0),
                            binary: None,
                            systemd_unit: None,
                        },
                        NodeSpec {
                            host: "spark-06.example.internal".to_string(),
                            fabric_ip: Some("203.0.113.16".to_string()),
                            rank: 1,
                            device_id: Some(0),
                            binary: None,
                            systemd_unit: None,
                        },
                        NodeSpec {
                            host: "spark-07.example.internal".to_string(),
                            fabric_ip: Some("203.0.113.17".to_string()),
                            rank: 2,
                            device_id: Some(0),
                            binary: None,
                            systemd_unit: None,
                        },
                        NodeSpec {
                            host: "spark-08.example.internal".to_string(),
                            fabric_ip: Some("203.0.113.18".to_string()),
                            rank: 3,
                            device_id: Some(0),
                            binary: None,
                            systemd_unit: None,
                        },
                    ],
                },
            ],
        };

        assert!(spec.validate().is_ok(), "expected valid spec: {:?}", spec.validate());

        // Verify phased startup order: followers -> leaders -> router
        let units = build_service_units(&spec);
        let phases: Vec<LaunchPhase> = units.iter().map(|u| u.phase.clone()).collect();
        let first_leader = phases.iter().position(|p| *p == LaunchPhase::Leader).unwrap();
        let last_follower = phases.iter().rposition(|p| *p == LaunchPhase::Follower).unwrap();
        assert!(last_follower < first_leader, "followers must start before leaders");
        assert_eq!(phases.last(), Some(&LaunchPhase::Router));

        // Router argv should use 127.0.0.1 for co-located leader on spark-01 and hostname for remote leaders
        let router_argv = build_router_argv(&spec);
        assert!(router_argv.contains(&"127.0.0.1:9120".to_string()));
        assert!(router_argv.contains(&"spark-02.example.internal:9120".to_string()));
        assert!(router_argv.contains(&"spark-03.example.internal:9150".to_string()));
        assert!(router_argv.contains(&"spark-05.example.internal:9160".to_string()));
    }

    #[test]
    fn rejects_duplicate_ports_and_non_contiguous_ranks() {
        let mut spec = ClusterSpec {
            cluster_name: "bad-cluster".to_string(),
            ssh_user: None,
            ssh_key: None,
            router: sample_router(),
            groups: vec![
                WorkerGroupSpec {
                    name: "g1".to_string(),
                    arch: "qwen4".to_string(),
                    model_dir: "/srv/m".to_string(),
                    drafter_dir: None,
                    cache_dir: None,
                    kit_dir: None,
                    engram_dir: None,
                    max_ctx: None,
                    max_slots: None,
                    prefill_chunk: None,
                    kv_quant: None,
                    spec_mode: None,
                    w8a16_dense: None,
                    w4a16_dense: None,
                    rdma_devices: None,
                    tp_port: None,
                    worker_port: 8210, // collides with router.port on spark-01!
                    min_free_gib: None,
                    nodes: vec![NodeSpec {
                        host: "spark-01.example.internal".to_string(),
                        fabric_ip: None,
                        rank: 0,
                        device_id: None,
                        binary: None,
                        systemd_unit: None,
                    }],
                },
                WorkerGroupSpec {
                    name: "g2".to_string(),
                    arch: "glm5".to_string(),
                    model_dir: "/srv/m2".to_string(),
                    drafter_dir: None,
                    cache_dir: None,
                    kit_dir: None,
                    engram_dir: None,
                    max_ctx: None,
                    max_slots: None,
                    prefill_chunk: None,
                    kv_quant: None,
                    spec_mode: None,
                    w8a16_dense: None,
                    w4a16_dense: None,
                    rdma_devices: None,
                    tp_port: Some(29640),
                    worker_port: 9150,
                    min_free_gib: None,
                    nodes: vec![
                        NodeSpec {
                            host: "spark-02.example.internal".to_string(),
                            fabric_ip: Some("198.51.100.2".to_string()),
                            rank: 0,
                            device_id: None,
                            binary: None,
                            systemd_unit: None,
                        },
                        NodeSpec {
                            host: "spark-03.example.internal".to_string(),
                            fabric_ip: Some("198.51.100.3".to_string()),
                            rank: 2, // non-contiguous! missing rank 1
                            device_id: None,
                            binary: None,
                            systemd_unit: None,
                        },
                    ],
                },
            ],
        };

        let errs = spec.validate().unwrap_err();
        assert!(
            errs.iter().any(|e| e.contains("duplicate host:port")),
            "expected duplicate port error, got: {errs:?}"
        );
        assert!(
            errs.iter().any(|e| e.contains("contiguous")),
            "expected non-contiguous rank error, got: {errs:?}"
        );

        // Also test duplicate worker_port across two groups on the same host
        spec.groups[0].worker_port = 9150;
        spec.groups[0].nodes[0].host = "spark-02.example.internal".to_string();
        spec.groups[1].nodes[1].rank = 1;
        let errs2 = spec.validate().unwrap_err();
        assert!(
            errs2.iter().any(|e| e.contains("duplicate host:port spark-02.example.internal:9150")),
            "expected duplicate worker_port error, got: {errs2:?}"
        );
    }

    #[test]
    fn rejects_unknown_arch_kv_quant_missing_fabric_ip_and_dsv41_dirs() {
        let spec = ClusterSpec {
            cluster_name: "invalid-fields".to_string(),
            ssh_user: None,
            ssh_key: None,
            router: sample_router(),
            groups: vec![
                WorkerGroupSpec {
                    name: "bad-arch-kv".to_string(),
                    arch: "llama99".to_string(),
                    model_dir: "/srv/m".to_string(),
                    drafter_dir: None,
                    cache_dir: None,
                    kit_dir: None,
                    engram_dir: None,
                    max_ctx: None,
                    max_slots: None,
                    prefill_chunk: None,
                    kv_quant: Some("int2_bogus".to_string()),
                    spec_mode: Some("magic_spec".to_string()),
                    w8a16_dense: None,
                    w4a16_dense: None,
                    rdma_devices: None,
                    tp_port: None,
                    worker_port: 9120,
                    min_free_gib: None,
                    nodes: vec![
                        NodeSpec {
                            host: "spark-02.example.internal".to_string(),
                            fabric_ip: None, // missing fabric_ip for world > 1
                            rank: 0,
                            device_id: None,
                            binary: None,
                            systemd_unit: None,
                        },
                        NodeSpec {
                            host: "spark-03.example.internal".to_string(),
                            fabric_ip: Some("not-an-ip".to_string()),
                            rank: 1,
                            device_id: None,
                            binary: None,
                            systemd_unit: None,
                        },
                    ],
                },
                WorkerGroupSpec {
                    name: "dsv41-missing-dirs".to_string(),
                    arch: "dsv41".to_string(),
                    model_dir: "/srv/dsv41".to_string(),
                    drafter_dir: None,
                    cache_dir: None, // required for dsv41
                    kit_dir: None,   // required for dsv41
                    engram_dir: None,
                    max_ctx: None,
                    max_slots: None,
                    prefill_chunk: None,
                    kv_quant: Some("fp8".to_string()),
                    spec_mode: None,
                    w8a16_dense: None,
                    w4a16_dense: None,
                    rdma_devices: None,
                    tp_port: None,
                    worker_port: 9130,
                    min_free_gib: None,
                    nodes: vec![NodeSpec {
                        host: "spark-04.example.internal".to_string(),
                        fabric_ip: None,
                        rank: 0,
                        device_id: None,
                        binary: None,
                        systemd_unit: None,
                    }],
                },
            ],
        };

        let errs = spec.validate().unwrap_err();
        assert!(errs.iter().any(|e| e.contains("unknown arch 'llama99'")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("unknown kv_quant 'int2_bogus'")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("unknown spec_mode 'magic_spec'")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("fabric_ip is required")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("not a valid IP address")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("requires non-empty cache_dir")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("requires non-empty kit_dir")), "{errs:?}");
    }

    #[test]
    fn ssh_and_shell_quoting_prevent_command_and_option_injection() {
        // Dangerous shell payload
        let payload = "/srv/models/$(rm -rf /); echo 'pwned' && `id`";
        let quoted = shell_quote(payload);
        assert_eq!(quoted, "'/srv/models/$(rm -rf /); echo '\\''pwned'\\'' && `id`'");
        // No unquoted metacharacters outside single quotes
        assert!(quoted.starts_with('\'') && quoted.ends_with('\''));

        let spec = ClusterSpec {
            cluster_name: "safe-cluster".to_string(),
            ssh_user: Some("operator".to_string()),
            ssh_key: Some("/home/operator/.ssh/key with spaces".to_string()),
            router: sample_router(),
            groups: vec![WorkerGroupSpec {
                name: "g0".to_string(),
                arch: "qwen4".to_string(),
                model_dir: payload.to_string(),
                drafter_dir: None,
                cache_dir: None,
                kit_dir: None,
                engram_dir: None,
                max_ctx: None,
                max_slots: None,
                prefill_chunk: None,
                kv_quant: None,
                spec_mode: None,
                w8a16_dense: None,
                w4a16_dense: None,
                rdma_devices: None,
                tp_port: None,
                worker_port: 9120,
                min_free_gib: None,
                nodes: vec![NodeSpec {
                    host: "spark-02.example.internal".to_string(),
                    fabric_ip: None,
                    rank: 0,
                    device_id: None,
                    binary: None,
                    systemd_unit: None,
                }],
            }],
        };

        let units = build_service_units(&spec);
        let worker_start = units[0].start_command(&spec);
        assert!(
            worker_start.contains(&quoted),
            "worker start command must safely single-quote payload: {worker_start}"
        );

        let ssh_args = build_ssh_args(&spec, "spark-02.example.internal", &worker_start);
        assert_eq!(ssh_args[0], "-o");
        assert_eq!(ssh_args[1], "BatchMode=yes");
        assert_eq!(ssh_args[2], "-o");
        assert_eq!(ssh_args[3], "ConnectTimeout=5");
        assert_eq!(ssh_args[4], "-i");
        assert_eq!(ssh_args[5], "/home/operator/.ssh/key with spaces");
        assert_eq!(ssh_args[6], "--");
        assert_eq!(ssh_args[7], "operator@spark-02.example.internal");

        // Option injection via host starting with '-' must be rejected by validate()
        let mut bad_host_spec = spec.clone();
        bad_host_spec.groups[0].nodes[0].host = "-oProxyCommand=id".to_string();
        bad_host_spec.ssh_user = Some("-oBadUser".to_string());
        let errs = bad_host_spec.validate().unwrap_err();
        assert!(errs.iter().any(|e| e.contains("host '-oProxyCommand=id' is invalid")));
        assert!(errs.iter().any(|e| e.contains("ssh_user '-oBadUser'")));
    }

    #[test]
    fn parses_remote_check_and_status_probes() {
        let check_out = "\
BF_MEM_TOTAL_KB=134217728
BF_MEM_AVAIL_KB=104857600
BF_GPU=0, NVIDIA GB10, 1024, 131072, 3
BF_GPU_PROC=1234, /usr/bin/python3, 4096 MiB
BF_IBV_DEV=rocep1s0f1
BF_IBV_DEV=roceP2p1s0f1
BF_RDMA_NET=rocep1s0f1|enp1s0f1np1|9000
BF_RDMA_NET=roceP2p1s0f1|enP2p1s0f1np1|1500
BF_BIN_OK=0
BF_BIN_MISS=1
";
        let parsed = parse_check_output(check_out);
        assert!((parsed.mem_total_gib.unwrap() - 128.0).abs() < 0.01);
        assert!((parsed.mem_avail_gib.unwrap() - 100.0).abs() < 0.01);
        assert_eq!(parsed.gpus.len(), 1);
        assert_eq!(parsed.gpu_procs.len(), 1);
        assert!(parsed.ibv_devs.contains("rocep1s0f1"));
        assert_eq!(parsed.rdma_mtu.get("rocep1s0f1"), Some(&("enp1s0f1np1".to_string(), 9000)));
        assert_eq!(parsed.rdma_mtu.get("roceP2p1s0f1"), Some(&("enP2p1s0f1np1".to_string(), 1500)));
        assert!(parsed.bins_ok.contains(&0));
        assert!(parsed.bins_miss.contains(&1));

        let status_out = "\
BF_MEM_TOTAL_KB=134217728
BF_MEM_AVAIL_KB=20971520
BF_GPU_MEM=98304, 131072
BF_SVC=0|pid:4242|active
BF_SVC=1|systemd|inactive
";
        let st = parse_status_output(status_out);
        assert!((st.mem_avail_gib.unwrap() - 20.0).abs() < 0.01);
        assert_eq!(st.gpu_mem.as_deref(), Some("98304/131072 MiB"));
        assert_eq!(st.svc_states.get(&0), Some(&("pid:4242".to_string(), "active".to_string())));
        assert_eq!(st.svc_states.get(&1), Some(&("systemd".to_string(), "inactive".to_string())));
    }

    #[test]
    fn clap_cluster_args_parse_before_and_after_subcommand() {
        use clap::Parser;

        #[derive(Parser)]
        struct Wrapper {
            #[command(flatten)]
            cluster: ClusterArgs,
        }

        // Verify clap internal assertions (e.g., global arg rules)
        <Wrapper as clap::CommandFactory>::command().debug_assert();

        let a = Wrapper::try_parse_from(["cluster", "-f", "fleet.json", "validate"]).unwrap();
        assert_eq!(a.cluster.file, Some(PathBuf::from("fleet.json")));
        assert!(matches!(a.cluster.action, ClusterCommand::Validate { json: false }));

        let b = Wrapper::try_parse_from(["cluster", "up", "--dry-run", "-f", "fleet.json"]).unwrap();
        assert_eq!(b.cluster.file, Some(PathBuf::from("fleet.json")));
        assert!(matches!(b.cluster.action, ClusterCommand::Up { dry_run: true, .. }));
    }

    #[test]
    fn remediates_start_precedence_and_stop_pid_reuse_guard() {
        let spec = ClusterSpec {
            cluster_name: "p1-p2-test".to_string(),
            ssh_user: None,
            ssh_key: None,
            router: sample_router(),
            groups: vec![WorkerGroupSpec {
                name: "q0".to_string(),
                arch: "qwen4".to_string(),
                model_dir: "/srv/qwen4".to_string(),
                drafter_dir: None,
                cache_dir: None,
                kit_dir: None,
                engram_dir: None,
                max_ctx: Some(32768),
                max_slots: None,
                prefill_chunk: None,
                kv_quant: None,
                spec_mode: Some("dspark".to_string()),
                w8a16_dense: None,
                w4a16_dense: None,
                rdma_devices: None,
                tp_port: None,
                worker_port: 9120,
                min_free_gib: None,
                nodes: vec![NodeSpec {
                    host: "spark-02.example.internal".to_string(),
                    fabric_ip: None,
                    rank: 0,
                    device_id: None,
                    binary: None,
                    systemd_unit: None,
                }],
            }],
        };
        assert!(spec.validate().is_ok());

        let units = build_service_units(&spec);
        let start_cmd = units[0].start_command(&spec);
        assert!(
            start_cmd.starts_with("mkdir -p -m 700 '/tmp/blackfold-cluster/p1-p2-test' && { nohup "),
            "expected synchronous mkdir -p -m 700 before braced background block, got: {start_cmd}"
        );
        assert!(
            start_cmd.ends_with("& echo $! >'/tmp/blackfold-cluster/p1-p2-test/worker-q0-rank0.pid'; }"),
            "expected braced $! capture, got: {start_cmd}"
        );

        let stop_cmd = units[0].stop_command(&spec);
        assert!(
            stop_cmd.contains("/proc/$p/cmdline") && stop_cmd.contains("grep -qi blackfold"),
            "stop_command must verify /proc/$p/cmdline contains blackfold before signaling: {stop_cmd}"
        );
    }

    #[test]
    fn worker_cli_spec_mode_aliases_no_dspark_and_dsv41_pool_cap() {
        let base_node = NodeSpec {
            host: "spark-02.example.internal".to_string(),
            fabric_ip: None,
            rank: 0,
            device_id: Some(0),
            binary: None,
            systemd_unit: None,
        };

        // dsv41 with max_ctx -> --pool-cap (NOT --max-ctx) and dual_sam alias -> --spec copy --no-dspark
        let dsv41 = WorkerGroupSpec {
            name: "ds".to_string(),
            arch: "dsv41".to_string(),
            model_dir: "/srv/dsv41".to_string(),
            drafter_dir: Some("/srv/unused".to_string()),
            cache_dir: Some("/srv/cache".to_string()),
            kit_dir: Some("/srv/kit".to_string()),
            engram_dir: None,
            max_ctx: Some(1048576),
            max_slots: None,
            prefill_chunk: None,
            kv_quant: None,
            spec_mode: Some("dual_sam".to_string()),
            w8a16_dense: None,
            w4a16_dense: None,
            rdma_devices: None,
            tp_port: None,
            worker_port: 9160,
            min_free_gib: None,
            nodes: vec![base_node.clone()],
        };
        let ds_argv = build_worker_argv(&dsv41, &base_node, None);
        assert!(ds_argv.windows(2).any(|w| w == ["--pool-cap", "1048576"]), "{ds_argv:?}");
        assert!(!ds_argv.contains(&"--max-ctx".to_string()), "{ds_argv:?}");
        assert!(ds_argv.windows(2).any(|w| w == ["--spec", "copy"]), "{ds_argv:?}");
        assert!(ds_argv.contains(&"--no-dspark".to_string()), "{ds_argv:?}");
        assert!(!ds_argv.contains(&"--drafter".to_string()), "{ds_argv:?}");

        // inkling2 with spec_mode = "none" -> --max-ctx, --spec none, --no-dspark
        let ink = WorkerGroupSpec {
            arch: "inkling2".to_string(),
            cache_dir: None,
            kit_dir: None,
            max_ctx: Some(131072),
            spec_mode: Some("none".to_string()),
            ..dsv41.clone()
        };
        let ink_argv = build_worker_argv(&ink, &base_node, None);
        assert!(ink_argv.windows(2).any(|w| w == ["--max-ctx", "131072"]), "{ink_argv:?}");
        assert!(!ink_argv.contains(&"--pool-cap".to_string()), "{ink_argv:?}");
        assert!(ink_argv.windows(2).any(|w| w == ["--spec", "none"]), "{ink_argv:?}");
        assert!(ink_argv.contains(&"--no-dspark".to_string()), "{ink_argv:?}");

        // qwen4 with spec_mode = "dflash" -> --spec dflash, includes --drafter, no --no-dspark
        let qwen = WorkerGroupSpec {
            arch: "qwen4".to_string(),
            cache_dir: None,
            kit_dir: None,
            max_ctx: Some(65536),
            spec_mode: Some("dflash".to_string()),
            drafter_dir: Some("/srv/dflash".to_string()),
            ..dsv41
        };
        let qw_argv = build_worker_argv(&qwen, &base_node, None);
        assert!(qw_argv.windows(2).any(|w| w == ["--max-ctx", "65536"]), "{qw_argv:?}");
        assert!(qw_argv.windows(2).any(|w| w == ["--spec", "dflash"]), "{qw_argv:?}");
        assert!(qw_argv.windows(2).any(|w| w == ["--drafter", "/srv/dflash"]), "{qw_argv:?}");
        assert!(!qw_argv.contains(&"--no-dspark".to_string()), "{qw_argv:?}");
    }

    #[test]
    fn cpu_only_router_skips_gpu_check_and_ipv6_host_port_is_bracketed() {
        assert_eq!(format_host_port("2001:db8::1", 8210), "[2001:db8::1]:8210");
        assert_eq!(format_host_port("::1", 9120), "[::1]:9120");
        assert_eq!(format_host_port("[::1]", 9120), "[::1]:9120");
        assert_eq!(format_host_port("198.51.100.1", 8210), "198.51.100.1:8210");
        assert_eq!(format_host_port("spark-01.example.internal", 8210), "spark-01.example.internal:8210");

        let spec = ClusterSpec {
            cluster_name: "cpu-router-ipv6".to_string(),
            ssh_user: None,
            ssh_key: None,
            router: RouterSpec {
                host: "2001:db8::10".to_string(),
                bind: "::".to_string(),
                port: 8210,
                model_name: "Qwen4-BLACKFOLDX".to_string(),
                chat_template: Some("qwen4".to_string()),
                routing: Some("sticky".to_string()),
                spillover_slots: Some(1),
                binary: None,
                systemd_unit: None,
            },
            groups: vec![WorkerGroupSpec {
                name: "w0".to_string(),
                arch: "qwen4".to_string(),
                model_dir: "/srv/qwen4".to_string(),
                drafter_dir: None,
                cache_dir: None,
                kit_dir: None,
                engram_dir: None,
                max_ctx: Some(32768),
                max_slots: None,
                prefill_chunk: None,
                kv_quant: None,
                spec_mode: Some("auto".to_string()),
                w8a16_dense: None,
                w4a16_dense: None,
                rdma_devices: None,
                tp_port: None,
                worker_port: 9120,
                min_free_gib: Some(32.0),
                nodes: vec![NodeSpec {
                    host: "2001:db8::20".to_string(),
                    fabric_ip: None,
                    rank: 0,
                    device_id: Some(0),
                    binary: None,
                    systemd_unit: None,
                }],
            }],
        };

        assert!(spec.validate().is_ok(), "{:?}", spec.validate());

        let router_argv = build_router_argv(&spec);
        assert!(
            router_argv.contains(&"[2001:db8::20]:9120".to_string()),
            "router --worker must bracket IPv6 literal: {router_argv:?}"
        );

        let reqs = collect_host_check_reqs(&spec);
        let router_req = reqs.iter().find(|r| r.host == "2001:db8::10").unwrap();
        let worker_req = reqs.iter().find(|r| r.host == "2001:db8::20").unwrap();
        assert!(!router_req.has_workers, "router-only host must have has_workers=false");
        assert!(worker_req.has_workers, "worker host must have has_workers=true");

        let router_script = build_check_remote_script(router_req);
        let worker_script = build_check_remote_script(worker_req);
        assert!(
            !router_script.contains("nvidia-smi"),
            "router-only host check script should not require nvidia-smi: {router_script}"
        );
        assert!(
            worker_script.contains("nvidia-smi"),
            "worker host check script must check nvidia-smi: {worker_script}"
        );
    }
}
