# `blackfold-service`

Lightweight, native Rust local model daemon, Ollama-compatible CLI, hardware-verified model downloader (`hfdownloader`-style), built-in BEP-52 BitTorrent v1/v2 engine (PirateFace & OpenFace), Ollama migration assistant, and macOS Menu Bar app for [`blackfold.cpp`](../../README.md).

## Why?

Replaces 99% of day-to-day local Ollama usage (`ls`, `ps`, `run`, `stop`, `pull`, `rm`, `show`, menu bar icon, idle auto-unload) without cloud routing, opaque blob registries, or Electron bloat:

- **Hardware & Format Guard:** Inspects GGUF headers and Hugging Face `config.json` *before* downloading so you never pull CUDA-only NVFP4/EXL3 weights or oversized quants onto an Apple Silicon Mac by mistake.
- **Common Model Store:** Stores managed models cleanly in `~/Models/blackfold` (plus read-only discovery of `~/.cache/huggingface/hub` and `$OMLX_MODELS_ROOT`).
- **Multi-Source Downloader:** Parallel ranged HTTP downloads (up to 16 connections/file, `.bfpart` resume, SHA-256 verification, `org/repo:q4_k_m` quant filters, custom `HF_ENDPOINT`, SOCKS5/HTTP proxies) + local/private **Git & Git-LFS** server clones.
- **Built-in Native BEP-52 BitTorrent v1/v2 (PirateFace & OpenFace):** Optional, zero-copy seeding directly from your common model store and verified P2P/BEP-19 WebSeed downloads (`pf://`, `of://`, `.torrent`) with SHA-256 Merkle verification. Seeding is **OFF by default**.
- **Ollama Migration Assistant:** Reads `~/.ollama/models/manifests`, verifies SHA-256 blobs, migrates weights + system prompts + templates + params into `~/Models/blackfold`, smoke-tests them live, and optionally removes Ollama.
- **Native macOS Menu Bar App:** Pure AppKit `NSStatusBar` (`BlackfoldService.app`, `LSUIElement=true`), self-signed, <15 MiB RSS, with `launchd` LaunchAgent support.

## Quick Start

```bash
# Build, bundle, self-sign, and install ~/.local/bin/blackfold + ~/Applications/BlackfoldService.app
./packaging/macos/bundle-and-sign.sh

# Migrate existing Ollama models (copy mode + SHA-256 verification + live smoke test)
blackfold migrate-ollama --copy --smoke-test

# Everyday commands (Ollama-compatible ergonomics)
blackfold ls
blackfold ps
blackfold run qwen2.5:0.5b-instruct "Explain BEP-52 in two sentences."
blackfold stop qwen2.5:0.5b-instruct

# Analyze & pull from Hugging Face (with Mac/GGUF quant recommendations)
blackfold analyze Qwen/Qwen2.5-0.5B-Instruct-GGUF
blackfold pull Qwen/Qwen2.5-0.5B-Instruct-GGUF:q4_k_m

# Pull from a local Git/Git-LFS server
blackfold pull http://git.example.local:3000/models/qwen2.5.git

# Optional PirateFace / OpenFace BEP-52 P2P pull & zero-copy seeding
blackfold pull of://Qwen/Qwen2.5-0.5B-Instruct-GGUF
blackfold seed enable
blackfold seed add qwen2.5:0.5b-instruct
blackfold seed status
```

## Multi-Node Cluster Supervisor (`blackfold cluster` / `bf cluster`)

Declaratively validate, preflight-check, launch, monitor, inspect logs, and cleanly stop multi-node DGX Spark / GPU fleets (`DP=N` single-node workers and `TP=2`/`TP=4` RoCEv2/NCCL groups + `blackfold-router`) from a single JSON manifest (see [`recipes/platform/dgx-spark-gb10/cluster.example.json`](../../recipes/platform/dgx-spark-gb10/cluster.example.json)):

```bash
# 1. Offline schema & topology validation (prints topology table; --json supported)
blackfold cluster -f recipes/platform/dgx-spark-gb10/cluster.example.json validate

# 2. Read-only SSH preflight across all unique hosts (MemAvailable, GPU, RDMA/MTU 9000, binaries, conflicts)
blackfold cluster -f cluster.json check

# 3. Preview exact SSH launch plan without executing (--dry-run), then bring up the cluster
#    Starts followers (rank > 0) -> leaders (rank == 0) -> router, and waits for /v1/models
blackfold cluster -f cluster.json up --dry-run
blackfold cluster -f cluster.json up

# 4. Live fleet health (process/systemd state, nvidia-smi, MemAvailable, router /v1/models + /metrics)
blackfold cluster -f cluster.json status

# 5. Fetch trailing logs across all nodes (or filter to one host with --node)
blackfold cluster -f cluster.json logs --lines 40
blackfold cluster -f cluster.json logs --node spark-01.example.internal --lines 80

# 6. Cleanly stop router then workers (supports --dry-run)
blackfold cluster -f cluster.json down --dry-run
blackfold cluster -f cluster.json down
```

## Porting to Linux & Windows

- `bf-common`, `bf-download`, `bf-p2p`, `bf-migrate`, `bf-daemon`, and `bf-cli` are pure Rust.
- `bf-menubar` uses an isolated `#[cfg(target_os = "macos")]` AppKit bridge (`src/macos_tray.m`); Linux (`StatusNotifierItem`/AppIndicator) and Windows (`Shell_NotifyIcon`) porters only need to add a platform module in `crates/bf-menubar`.
