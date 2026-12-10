# `DeepSeek-V4.1-Flash-1017-BLACKFOLDX` on 2× NVIDIA DGX Spark (GB10, `sm_121a`, `TP=2` / `DP=N × TP=2`)

Native C++20 + CUDA 13 Blackwell deployment recipe for **DeepSeek-V4.1-Flash-1017** (236B-class MoE + Engram) powered by [`blackfold.cpp`](../../../README.md) — **zero NCCL**, **zero Python runtime**, pure `libibverbs` dual-rail 200G RoCEv2 AllGather across two DGX Sparks (`TP=2`), O_DIRECT rank-cache loading, CUDA-Graph-captured decode rounds, Blackwell L2 bulk prefetching, DSpark block-5 speculative decoding, and a sticky + spillover OpenAI HTTP/SSE router (`DP=1` on 2 Sparks or `DP=2 × TP=2` on 4 Sparks).

> **Mandatory Host Prerequisite (Read First):** Each GB10 rank allocates **~101.6 GiB** of unified memory (`98.9 GiB` weights + KV/runtime buffers) on a 121 GiB usable host. Stock DGX Spark desktop defaults (`min_free_kbytes ≈ 44 MiB`, `graphical.target`) can trigger a unified-memory `kswapd` OOM livelock during cold loads. Run the platform checklist in **[`recipes/platform/dgx-spark-gb10/`](../../platform/dgx-spark-gb10/README.md)** (`gb10-check.sh` / `gb10-tune.sh --apply` + `--clean`) on every Spark before starting this recipe.

---

## Architecture Highlights

- **Pure `libibverbs` Dual-Rail 200G RoCEv2 (Zero NCCL):** Striped AllGather over both ConnectX-7 200GbE ports (`rocep1s0f1,roceP2p1s0f1` at MTU 9000):
  - `20 KB` (1-row hidden): **`11.46 µs`** (`1.8 GB/s`)
  - `120 KB` (6-row hidden): **`17.80 µs`** (`6.9 GB/s`)
  - `1.55 MB` (6-row logits): **`91.04 µs`** (`17.0 GB/s`)
- **Fast O_DIRECT Cold Load (`34.3 s`):** Loads the `98.9 GiB` per-rank weight file directly into pinned unified memory without polluting OS page cache.
- **CUDA Graph Decode + Side-Stream Overlap:** Captures full decode rounds per `(R, bucket, stretch)` with deferred side-stream mHC Sinkhorn and Blackwell `cp.async.bulk.prefetch.L2.global` paced L2 weight prefetching (`delay_ns=3000`, `wave_ns=4559`).
- **DSpark Speculative Drafter + Engram NVMe Prefetch:** Native block-5 DSpark speculative verifier with Markov rank-256 cached bias, confidence head, and a persistent background Engram NVMe prefetch thread.
- **Linear Multi-Lane Scaling (`DP=N × TP=2`):** Run one `blackfold-worker` (`--arch dsv41`) pair per 2-Spark lane and attach every Lane's Rank 0 (`host:9120`) to `blackfold-router --routing sticky --spillover-slots 1`. If a lane restarts or goes offline, the router's heartbeat loop automatically routes 100% of traffic to healthy lanes.

---

## Pinned Upstream Artifacts & Provenance

| Role | Repository / Source | Exact Artifact / Revision | Size | License |
|---|---|---|---:|---|
| Base Model & Engram Tables | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | Upstream base architecture + Engram shards 47–48 (`engram.json`) | — | MIT |
| EXL3 2.9 bpw Checkpoint | [`Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw) (or equivalent `exllamav3` 1.6.2 `mul1` quant) | 43 safetensors shards (`mul1` codebook, `exllamav3` 1.6.2) | 210.7 GB (196.3 GiB) | MIT (Model + ExLlamaV3) |
| SM121 Kernel Kit (`kit-dir`) | [`bertholomus/DeepSeek-V4.1-Flash-TensorFold-TP2-2xGB10`](https://github.com/bertholomus/DeepSeek-V4.1-Flash-TensorFold-TP2-2xGB10) / `bertholomus/TensorFold` (`deepseek-v41-zig`) | Kit **`v0.6.0`** (197 Triton AOT cubins, 4 EXL3 cubins, `engram.json`, 4 fp32 RoPE tables) | ~180 MiB | Apache-2.0 / MIT |
| Pre-Sharded TP=2 Rank Cache (`cache-dir`) | Generated from the EXL3 checkpoint (one `98.9 GiB` rank file per Spark) | `rank0` on Node A, `rank1` on Node B | 98.9 GiB / node | MIT |
| Platform OS Hardening | [`0xWhiteMage/DGX-Spark-GB10-SystemOptimiser`](https://github.com/0xWhiteMage/DGX-Spark-GB10-SystemOptimiser) | Commit `f08a043539412ce775ae3b553a55fb9c8a9678cb` (`sparktuner` v0.2) | — | MIT |

---

## Measured Results (2× NVIDIA DGX Spark GB10, CUDA 13.0, Driver 580.178.04)

Measured directly over local LAN (`0 ms` VPN hop) on **2× NVIDIA DGX Spark GB10** (`121 GiB` usable unified LPDDR5X-8533 per Spark) linked via dual-rail 200G ConnectX-7 RoCEv2 (`rocep1s0f1,roceP2p1s0f1`, MTU 9000), greedy decoding (`temperature=0`, `max_tokens=256`, `enable_thinking=false`), apples-to-apples non-streaming `usage.completion_tokens` + streaming TTFT:

### 1. Head-to-Head Single-Lane (`TP=2`, 2× GB10) vs TensorFold Reference

| Category | `DeepSeek-V4.1-Flash-1017-BLACKFOLDX` (`blackfold.cpp`, zero NCCL) | `DeepSeek-V4.1-Flash-1017-BLACKFOLD` (TensorFold Zig baseline) | `blackfold.cpp` Decode Peak | Notes |
|---|---:|---:|---:|---|
| `code` (256 tok) | **77.49 tok/s** (`309.6 char/s`, TTFT `194.7 ms`) | 87.59 tok/s (`342.4 char/s`, TTFT `193.0 ms`) | **92.37 tok/s** | 88.5% of reference on v1 C++ engine |
| `math` (256 tok) | **79.73 tok/s** (`265.7 char/s`, TTFT `201.6 ms`) | 81.39 tok/s (`251.2 char/s`, TTFT `190.4 ms`) | **90.36 tok/s** | **`+5.8%` higher `char/s`** |
| `prose` (256 tok) | **52.28 tok/s** (`268.7 char/s`, TTFT `179.9 ms`) | 56.41 tok/s (`289.2 char/s`, TTFT `192.6 ms`) | — | **`-12.7 ms` faster TTFT** |
| `struct` (JSON, 256 tok) | **101.42 tok/s** (`286.0 char/s`, TTFT `203.2 ms`) | 110.72 tok/s (`306.8 char/s`, TTFT `192.0 ms`) | **109.32 tok/s** | >100 tok/s wall on structured output |
| **4-Category Mean** | **77.73 tok/s** (`282.5 char/s`, **TTFT `194.9 ms`**) | **84.03 tok/s** (`297.4 char/s`, TTFT `192.0 ms`) | — | **92.5% of TensorFold on 1st-gen C++20 engine, zero NCCL** |

- **Cold load per lane (`TP=2`):** **`34.3 s`** (`98.9 GiB` O_DIRECT per rank + dual-rail IB QP bring-up + CUDA Graph capture).
- **Egress lockdown verified:** 100% air-gapped operation (zero outbound network traffic required).

### 2. Dual-Rail 200G RoCEv2 Microbenchmark (`blackfold-dsv41-smoke`)

| Collective Payload | Latency | Effective Bandwidth | Status |
|---|---:|---:|---|
| `20 KB` (1-row hidden) | **11.46 µs** | 1.8 GB/s | `RDMA_SMOKE_PASS` |
| `120 KB` (6-row hidden) | **17.80 µs** | 6.9 GB/s | `RDMA_SMOKE_PASS` |
| `1.55 MB` (6-row logits) | **91.04 µs** | **17.0 GB/s** | `RDMA_SMOKE_PASS` |

---

## Prerequisites & Dual-Rail 200G Fabric Setup

1. **Apply GB10 Platform Tuning** on both Sparks (and reboot if switching from `graphical.target` / changing UEFI display reservation):
   ```bash
   ./recipes/platform/dgx-spark-gb10/gb10-check.sh
   sudo ./recipes/platform/dgx-spark-gb10/gb10-tune.sh --apply
   ```
2. **Configure Both ConnectX-7 Rails (MTU 9000)** on your point-to-point DAC cables (example RFC 5737 subnets — replace with your own private subnets):
   - Rail 0 (`enp1s0f1np1` / `rocep1s0f1`): `198.51.100.1/24` (Rank 0) ↔ `198.51.100.2/24` (Rank 1), MTU `9000`.
   - Rail 1 (`enP2p1s0f1np1` / `roceP2p1s0f1`): `203.0.113.1/24` (Rank 0) ↔ `203.0.113.2/24` (Rank 1), MTU `9000`.
   - Verify both rails with `ping -M do -s 8972 <PEER_IP>` and `ibv_devices`.

---

## Quick Start

### 1. Build `blackfold.cpp` (on both Sparks)

```bash
# Requires CUDA 13 (nvcc), CMake, g++, and libibverbs-dev
./recipes/deepseek-v4.1-flash-1017/dgx-spark-gb10-tp2/install.sh
```

Verify dual-rail RDMA between Rank 0 and Rank 1 before loading 98.9 GiB weights:

```bash
# Rank 0 (Node A):
./build/blackfold-dsv41-smoke --rank 0 --world 2 --master <RANK0_RAIL0_IP> --port 29620 --rdma rocep1s0f1,roceP2p1s0f1

# Rank 1 (Node B):
./build/blackfold-dsv41-smoke --rank 1 --world 2 --master <RANK0_RAIL0_IP> --port 29620 --rdma rocep1s0f1,roceP2p1s0f1
```

### 2. Start a `TP=2` Lane (2× Sparks)

Drop caches & compact UMA memory right before cold load (`sudo ./recipes/platform/dgx-spark-gb10/gb10-tune.sh --clean`), then launch:

On **Rank 1 (Node B — follower)**:

```bash
./recipes/deepseek-v4.1-flash-1017/dgx-spark-gb10-tp2/start.sh \
  --role rank1 \
  --tp-master <RANK0_RAIL0_IP> \
  --rdma rocep1s0f1,roceP2p1s0f1 \
  --model-dir "$HOME/models/DeepSeek-V4.1-Flash-EXL3-2.9bpw" \
  --cache-dir "$HOME/models/dsv41-rank-cache" \
  --kit-dir "$HOME/models/dsv41-sm121-kit-v0.6.0" \
  --engram-dir "$HOME/models/DeepSeek-V4.1-Flash-1017-engram"
```

On **Rank 0 (Node A — leader + OpenAI HTTP/SSE router)**:

```bash
./recipes/deepseek-v4.1-flash-1017/dgx-spark-gb10-tp2/start.sh \
  --role rank0-router \
  --tp-master <RANK0_RAIL0_IP> \
  --rdma rocep1s0f1,roceP2p1s0f1 \
  --worker-bind 0.0.0.0 \
  --worker-port 9120 \
  --router-bind 0.0.0.0 \
  --router-port 8210 \
  --model-dir "$HOME/models/DeepSeek-V4.1-Flash-EXL3-2.9bpw" \
  --cache-dir "$HOME/models/dsv41-rank-cache" \
  --kit-dir "$HOME/models/dsv41-sm121-kit-v0.6.0" \
  --engram-dir "$HOME/models/DeepSeek-V4.1-Flash-1017-engram"
```

### 3. Scale to 4× Sparks (`DP=2 × TP=2`)

1. Bring up **Lane 1** (Node C as `--role rank0` worker-only on `:9120` + Node D as `--role rank1` follower).
2. On **Lane 0 Node A**, pass both Lane Rank-0 endpoints to `--workers`:
   ```bash
   --workers "127.0.0.1:9120,<LANE1_RANK0_IP>:9120"
   ```
3. Verify health & routing:
   ```bash
   curl -s http://127.0.0.1:8210/v1/models
   curl -s http://127.0.0.1:8210/metrics
   ```

### 4. Reboot-Persistent `systemd` Deployment

Parameterized unit templates live under [`systemd/`](systemd/):
- [`systemd/blackfold-dsv41-worker.service.template`](systemd/blackfold-dsv41-worker.service.template) — includes `ExecStartPre` UMA cache drop/compaction (`sync; drop_caches=3; compact_memory=1`) and high `LimitMEMLOCK=infinity` for RDMA MR registration.
- [`systemd/blackfold-dsv41-router.service.template`](systemd/blackfold-dsv41-router.service.template) — runs `blackfold-router --chat-template deepseek --routing sticky --spillover-slots 1`.

---

## Credits & Licenses

- **DeepSeek-V4.1-Flash-1017 & Engram Architecture:** DeepSeek AI ([`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), MIT License, Copyright 2023 DeepSeek).
- **EXL3 Quantization (`exllamav3` 1.6.2 `mul1`):** Turboderp ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3), MIT License, Copyright 2025 Turboderp) and community 2.9 bpw checkpoint publishers (`Mia-AiLab`).
- **SM121 Kernel Kit (`v0.6.0`) & TensorFold Reference Architecture:** Bertholomus AI ([`bertholomus/DeepSeek-V4.1-Flash-TensorFold-TP2-2xGB10`](https://github.com/bertholomus/DeepSeek-V4.1-Flash-TensorFold-TP2-2xGB10) and `bertholomus/TensorFold`, Apache-2.0 License; bundled Triton AOT cubins under MIT/Apache-2.0).
- **DGX Spark GB10 Platform Tuning & OOM Hardening:** `0xWhiteMage` ([`DGX-Spark-GB10-SystemOptimiser`](https://github.com/0xWhiteMage/DGX-Spark-GB10-SystemOptimiser), MIT License), Christopher Owen (`@christopherowen`), Adithya Rajendran (`gb10-hardening`), and Aleksandar Grbic (`gb10-clock-cap`).
- **`blackfold.cpp` Native C++20/CUDA Engine, Dual-Rail `libibverbs` Transport & Router:** Repository authors (see top-level `LICENSE`).
