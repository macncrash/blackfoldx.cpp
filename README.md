# Blackfold (`blackfold.cpp`)

A lean, single-purpose **C++20 / CUDA inference engine and binary-bus OpenAI router** targeting **NVIDIA Blackwell GPUs only** — initially **DGX Spark GB10 / GX10 (`sm_121a`)** and **RTX PRO 6000 Blackwell (`sm_120a`)**.

No Python, no multi-backend abstraction tax, no feature-parity bloat. The initial goal is **TP=1, single-user, single-session** inference on **`Qwen4-35B-A3B`** that beats **Basalt BE + DFlash2** on single-GB10 throughput, cold boot, and prefill, while keeping a clean seam for multi-node sticky routing and ConnectX-7 RoCEv2 `TP=2+`.

## Benchmark Target (Single GB10 / SM121, `Qwen4-35B-A3B`)

| Metric | TensorFold v1.2.7 (FP8+MTP) | HyperFlare v2 (NVFP4+DFlash2) | Basalt BE + DFlash2 | **Blackfold Target** |
|---|---:|---:|---:|---:|
| **Cold Load / Boot** | 54.5 s | 28.6 s | 15.6 s | **< 15 s** |
| **4-Cat Mean (Greedy, No-Think)** | 84.53 tok/s | 96.43 tok/s | 148.68 tok/s | **> 165 tok/s** |
| **Held-Out Code** | 92.3 tok/s | 129.5 tok/s | 186.3 tok/s | **> 200 tok/s** |
| **Thinking-ON Sampled (1024 tok)** | 72.2 tok/s | 86.7 tok/s | 136.3 tok/s | **> 150 tok/s** |
| **Cold Prefill (5K–159K)** | 3.4–3.9K tok/s | 4.9–5.2K tok/s | 3.8–4.3K tok/s | **> 5.0K tok/s** |
| **Decode @ 159K** | 71.9 tok/s | 106.0 tok/s | 130.6 tok/s | **> 145 tok/s** |

## Architecture at a Glance

```
  OpenAI Client (HTTP/SSE)
          │
          ▼
  ┌──────────────────────────────────────────────────────────┐
  │ blackfold-router  (1–2 external LAN hosts, C++20)        │
  │  • OpenAI /v1/chat/completions + /v1/models + /health    │
  │  • Stateless O(1) sticky session hash: session_hash % N  │
  │  • Zero-buffering SSE push + per-req deadline & CANCEL   │
  └──────────────────────────┬───────────────────────────────┘
                             │  bf_transport (32-byte binary frame,
                             │  persistent TCP_NODELAY + SO_BUSY_POLL,
                             │  DELTA turns, raw u32 token IDs)
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │ blackfold-worker  (Blackwell SM121 GB10 / SM120 PRO 6000)│
  │  • Native tokenizer + resident KV / GDN / PLE cache      │
  │  • NVFP4 W4A16 routed experts + W8A16 INT8 dense/HC/head │
  │  • Full-round CUDA Graph (conditional WHILE) + PDL       │
  │  • Unique-expert grouped verify + GDN replay rollback    │
  │  • Adaptive-W DFlash2 drafter + host-mapped token ring   │
  └──────────────────────────────────────────────────────────┘
```

## Documentation

- [recipes/README.md](recipes/README.md) — Turnkey model × hardware deployment recipes (`-BLACKFOLDX`), starting with [Qwen4-35B-A3B on DGX Spark GB10 (`DP=1` / `DP=2`)](recipes/qwen4-35b-a3b/dgx-spark-gb10/README.md).
- [docs/DESIGN.md](docs/DESIGN.md) — Silicon bandwidth math, Blackwell SM120/SM121 kernel & CUDA-graph architecture, exactness contract, and fork-vs-fresh plan from `tensorfold.cpp`.
- [docs/TRANSPORT.md](docs/TRANSPORT.md) — Router ↔ worker latency budget, comparison of persistent TCP / ZeroMQ / hash-broadcast / AF_XDP / DPDK / RoCEv2, and `bf_transport` wire spec.
- [docs/ROADMAP.md](docs/ROADMAP.md) — Milestones M0–M4 and DGX Spark safe testing & restore protocol.

## Build & Test (M0 Skeleton)

Builds on macOS (CPU-only router + transport + fixture worker) and Linux + CUDA 13 (`sm_120a`/`sm_121a`):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

To enable Blackwell CUDA targets on a GB10 or RTX PRO 6000 host:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBLACKFOLD_ENABLE_CUDA=ON
cmake --build build
```

Run M0 loopback latency probe (measures exact `bf_transport` wire + framing overhead in microseconds):

```bash
./build/blackfold_loopback_bench
```
