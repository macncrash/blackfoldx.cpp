# Blackfold (`blackfold.cpp`)

A lean, single-purpose **C++20 / CUDA 13 inference engine and binary-bus OpenAI + Anthropic router** targeting **NVIDIA Blackwell GPUs** — **DGX Spark GB10 / GX10 (`sm_121a`)** and **RTX PRO 6000 Blackwell (`sm_120a`)** (plus an experimental Intel Arc Pro B65 XPU backend).

No Python, no multi-backend abstraction tax, no feature-parity bloat. Runs stock **`RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`** (`TP=1` / `DP=N`) and **`DeepSeek-V4.1-Flash-1017`** (`TP=2` dual-rail 200G RoCEv2) with native Blackwell `mxf4nvf4` W4A4 prefill, Tensor-Core Chunk-64 WY GDN, prompt-bounded `Dual-SAM v2`, turn-boundary RAM + persistent NVMe `.bfsnap` prefix snapshots, FP8 E4M3 KV (`1M` context), exact `0-TV` sampled speculative verification, native 27-layer ViT vision, and zero-proxy **Claude Code CLI** (`/v1/messages`) support.

## Highlights & Measured Results (Single GB10 / `sm_121a`, `Qwen4-35B-A3B`)

| Metric | TensorFold v1.2.7 (FP8+MTP) | HyperFlare v2 (NVFP4+DFlash2) | Basalt BE + DFlash2 | **Blackfold (Measured on GB10)** |
|---|---:|---:|---:|---:|
| **Cold / Warm Load** | 54.5 s | 28.6 s | 15.6 s | **3.2 s warm / 16.6–20.8 s cold** |
| **4-Cat Mean (Greedy `T=0.0`)** | 84.53 tok/s | 96.43 tok/s | 148.68 tok/s | **159.9 tok/s CLI / 137.5 HTTP** |
| **Cold Code (Greedy `T=0.0`)** | 92.3 tok/s | 129.5 tok/s | 186.3 tok/s | **227.1 tok/s CLI** (`avg_accept=6.33`) |
| **Verbatim File Edits (`Dual-SAM v2`)** | — | — | — | **405.1 tok/s** (live HTTP/SSE, `2.66×` HTTP) |
| **7.1K Multi-Turn Warm / Cold `.bfsnap` TTFT** | — | — | — | **93.5 ms RAM (`55.2×`) / 186.0 ms NVMe (`27.7×`)** |
| **Cold 7.7K Prefill (Flash-QSA TC + `BK=128` `mxf4nvf4` + WY-TC)** | 3.4–3.9K tok/s | 4.9–5.2K tok/s | 3.8–4.3K tok/s | **~3,131 tok/s** (`4.05×` over baseline; `10.23×` Flash-QSA TC, `115.9 TFLOP/s` dense) |
| **Single-Spark Concurrency (`--max-slots 8`)** | — | — | — | **157.5 tok/s agg** (`8/8` concurrent streams via `SessionPool`) |
| **Long Context + Vision + APIs** | 262K, Vision, OpenAI | Vision, OpenAI | OpenAI + Tools | **1M FP8 KV (`~12.7 GiB`), 27L ViT, OpenAI + Tools + Anthropic `/v1/messages`** |

## Architecture at a Glance

```
  OpenAI Client (/v1/chat/completions, /v1/models, /tokenize)
  Anthropic / Claude Code CLI (/v1/messages, /v1/messages/count_tokens)
          │
          ▼
  ┌──────────────────────────────────────────────────────────┐
  │ blackfold-router  (C++20, zero external dependencies)    │
  │  • OpenAI + native Anthropic SSE (thinking/text/tool_use)│
  │  • Incremental UTF-8 + <think>/<tool_call> stream parser │
  │  • O(1) sticky hash (session_hash % N) + spillover       │
  │  • Pre-checkout 413 guard, queued ping, unique nonce IDs │
  └──────────────────────────┬───────────────────────────────┘
                             │  bf_transport (32B binary header + optional 24B
                             │  SamplingWireHeader, persistent TCP_NODELAY +
                             │  SO_BUSY_POLL, BFR2 multimodal frames, Tick)
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │ blackfold-worker  (Blackwell SM121 GB10 / SM120 PRO 6000)│
  │  • Native BPE tokenizer + 27L BF16 ViT + 3D mRoPE        │
  │  • Prefill: sm_120a mxf4nvf4 m16n8k64 W4A4 + TC WY GDN   │
  │  • Decode: NVFP4 experts + W4A16/W8A16 dense + PDL Graph │
  │  • DFlash2 + O(1) Dual-SAM v2 + exact 0-TV sampling      │
  │  • FP8 E4M3 KV (1M ctx) + RAM & NVMe .bfsnap snapshots   │
  └──────────────────────────────────────────────────────────┘
```

## Documentation

- [recipes/README.md](recipes/README.md) — Turnkey model × hardware deployment recipes (`-BLACKFOLDX`):
  - [Qwen4-35B-A3B on DGX Spark GB10 (`DP=1` / `DP=2`)](recipes/qwen4-35b-a3b/dgx-spark-gb10/README.md)
  - [DeepSeek-V4.1-Flash-1017 on 2× DGX Spark GB10 (`TP=2` RoCEv2)](recipes/deepseek-v4.1-flash-1017/dgx-spark-gb10-tp2/README.md)
  - [DGX Spark GB10 Platform Tuning & Preflight Checklist](recipes/platform/dgx-spark-gb10/README.md)
- [docs/DESIGN.md](docs/DESIGN.md) — Silicon bandwidth math, Blackwell SM120/SM121 kernel & CUDA-graph architecture, and exactness contract.
- [docs/TRANSPORT.md](docs/TRANSPORT.md) — Router ↔ worker latency budget and `bf_transport` wire specification.
- [docs/ROADMAP.md](docs/ROADMAP.md) — Milestones M0–M4, verified GB10 numbers, and DGX Spark safe test & restore protocol.
- [docs/REDTEAM-ALDRISE-UPGRADE.md](docs/REDTEAM-ALDRISE-UPGRADE.md) — 4-agent adversarial red-team audit (3× Claude Code + Grok) and P0/P1 remediation trail.

## Build & Test

Builds on macOS (CPU-only router + transport + Dual-SAM + `.bfsnap` + Anthropic API + `SessionPool` + fixture worker; **8/8 CTests**) and Linux + CUDA 13 (`sm_120a`/`sm_121a`; **12/12 CTests**, including 44,613 `mxf4nvf4` + 108 Flash-QSA TC Blackwell hardware kernel checks):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

To enable Blackwell CUDA 13 targets on a DGX Spark GB10 or RTX PRO 6000 host:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBLACKFOLD_ENABLE_CUDA=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

Run the loopback wire-latency probe (measures exact `bf_transport` framing overhead in microseconds):

```bash
./build/blackfold_loopback_bench
```
