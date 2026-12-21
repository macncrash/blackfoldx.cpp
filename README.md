# Blackfold (`blackfold.cpp`)

A lean, single-purpose **C++20 / CUDA 13 inference engine and binary-bus OpenAI + Anthropic router** targeting **NVIDIA Blackwell GPUs** — **DGX Spark GB10 / GX10 (`sm_121a`)** and **RTX PRO 6000 Blackwell (`sm_120a`)** (plus an Intel Arc Pro B65 Battlemage XPU backend).

No Python serving runtime, no multi-backend abstraction tax, no feature-parity bloat. Blackfold natively serves **four production model families** over a shared `bf_transport` binary bus with OpenAI (`/v1/chat/completions`, `/v1/models`, `/tokenize`) and zero-proxy **Anthropic / Claude Code CLI** (`/v1/messages`, `/v1/messages/count_tokens`) endpoints:

1. **`Qwen4-35B-A3B`** (`TP=1` / `DP=N` + `DFlash2` + `Dual-SAM v2` + 27L ViT vision + 1M–2M FP8 KV + Tier-1 GPU / RAM / `.bfsnap` NVMe prefix caching + `SessionPool` continuous batching)
2. **`DeepSeek-V4.1-Flash-1017` & `DeepSeek-V4.1-Flash-1214`** (`TP=2` / `TP=4` / `DP=N×TP=2` pure `libibverbs` dual-rail 200G RoCEv2, zero NCCL, EXL3 & native lossless MXFP4+FP8 + Engram + DSpark)
3. **`GLM-5.3-Flash-EXL3`** (`TP=2` RoCEv2, `2M`-token FP8 MLA KV cache + adaptive Q4 DFlash2 speculative decoding)
4. **`Inkling-2-Mini` & `Inkling-2-Small`** (`1× GB10` looped core + `1M` KV + DSpark + continuous batching, `4× GB10` `TP=4` RoCEv2 / `3× RTX PRO 6000` `EP=3` + native BF16 vision tower)

Alongside the inference engine, this repository includes **`blackfold-service`** (native Rust daemon, Ollama/OpenAI/Anthropic CLI & HTTP gateway, `btop`-style live monitor, BEP-52 downloader, and macOS Menu Bar app), **`blackfold-quant`** (quantization & KV budget planner), **`blackfold-doctor`** (host & fabric preflight), and **native grid-aware lossless abliteration** tools (`abliterate_dsv41_native`, `abliterate_inkling2_nf3`, `abliterate_glm5_native`).

---

## Verified Fleet Results (Committed Manifests & Recipes, Dec 2026)

All numbers below come directly from committed manifests in [benchmarks/REPORT.md](benchmarks/REPORT.md), [benchmarks/manifests/](benchmarks/manifests/), [benchmarks/results/dsv41_1214_obliterated/AUDIT.md](benchmarks/results/dsv41_1214_obliterated/AUDIT.md), and [recipes/](recipes/README.md).

### 1. Verified Cluster Manifest Summary ([benchmarks/REPORT.md](benchmarks/REPORT.md))

| Model Family | Hardware / Topology | Gate | Prose / Code `c1` (dec) | Peak Conc | Peak Cold Prefill | Warm TTFT (Speedup) |
|---|---|---|---:|---:|---:|---:|
| **`Qwen4-35B-A3B`** | `1×`/`2× GB10` `DP=2` (`dgx7+dgx8`) | **PASS** | `87.7` / `91.1` tok/s | `168.9 tok/s` | **`6,666 tok/s`** @ 32K (`6,410` @ 8K, `6,631` @ 131K) | **`34 ms` (`38.9×`)** |
| **`DeepSeek-V4.1-Flash-1017`** | `4× GB10` `DP=2×TP=2` RoCE (`dgx1+2,5+6`) | **PASS** | `58.0` / `79.8` tok/s | `136.0 tok/s` | `1,864 tok/s` | `725 ms` (`7.9×`) |
| **`Inkling-2-Mini`** | `1× GB10` Batched (`dgx9`) | **PASS** | `28.3` / `28.3` tok/s | `66.3 tok/s` | `2,223 tok/s` | `589 ms` (`6.1×`) |
| **`GLM-5.3-Flash-EXL3`** | `2× GB10` `TP=2` RoCE (`dgx3+dgx4`) | **PASS** | `30.2` / `32.6` tok/s | `32.6 tok/s` | `1,616 tok/s` | `1,080 ms` (`5.0×`) |

### 2. Platform & Architecture Highlights

- **`Qwen4-35B-A3B` on Single DGX Spark GB10 (`sm_121a`):** `3.2 s` warm load, **`159.9 tok/s`** 4-cat greedy mean / **`227.1 tok/s`** cold code CLI (`avg_accept=6.33`), **`405.1 tok/s`** live HTTP/SSE verbatim file edits (`Dual-SAM v2`), **`6,410 tok/s`** cold prefill @ 8K / **`6,666 tok/s`** @ 32K, and **`34 ms`** Tier-1 GPU KV warm TTFT (`38.9×`).
- **`Qwen4-35B-A3B` on `3× RTX PRO 6000 Blackwell` (`sm_120a`, `DP=3`):**
  - **`2,072 agg tok/s`** @ `C=300` (`48 × 32K` BF16 KV) and **`2,030 agg tok/s`** @ `C=300` (`48 × 256K` FP8 KV, **`12.6M` live VRAM tokens**).
  - Extreme stress: **`10,000 / 10,000`** consecutive requests (`0` failures) across `C=1,000` + `C=2,000` (`1,621.4 agg tok/s` @ `C=2000`).
  - Mega-context (`12 × 1M` FP8 KV): **`17,229 tok/s`** single-GPU prefill and **`56.9 tok/s`** decode at **`1.03M` tokens** (`4/4` 50%-depth needle recall); single-stream DFlash2 **`464.1 tok/s`** code / **`333.2 tok/s`** 4-cat mean.
- **`Qwen4-35B-A3B` on Intel Arc Pro B65 XPU (`DP=1`):** **`40.4 tok/s`** SSE / **`38.5 tok/s`** e2e with NVFP4 PLE (`22.4 GB` VRAM).
- **`DeepSeek-V4.1-Flash-1017` (`TP=2`, `2× GB10`) & `1214` (`TP=4`, `4× GB10`):**
  - `1017` `TP=2`: `77.7 tok/s` 4-cat greedy mean (`101.4 tok/s` structured JSON), `11.46 µs` 20 KB dual-rail 200G RoCEv2 AllGather, `34.3 s` O_DIRECT cold load.
  - `1214` `TP=4` Lossless Grid-Aware Native Abliteration ([AUDIT.md](benchmarks/results/dsv41_1214_obliterated/AUDIT.md)): `0 / 1,372` G-QUANT gate failures (`97.19%` unchanged quant codes, 100% bit-identical UE8M0 scales), `seq_kl_p50 = 0.00143 nats`, combined harmful chat refusal `98.67% → 5.33%` with GSM8K (`p = 1.000`) and MMLU (`p = 0.625`) statistically unchanged.
- **`Inkling-2-Mini` (`1× GB10`, `1M` KV) & `Inkling-2-Small` (`4× GB10`, `TP=4`):**
  - Mini: **`40.69 tok/s`** 4-cat mean with DSpark (`59.2` struct / `50.1` math), `2,074 tok/s` cold prefill @ 45K, `1M` KV in `66 / 121 GiB` UMA.
  - Small (`366 GiB`): `19.29 tok/s` 4-cat mean, `548 tok/s` cold prefill to `99.7K` with zero prefill slowdown and 50%-depth needle PASS.
- **`GLM-5.3-Flash-EXL3` (`TP=2`, `2× GB10`):** `2,097,152` (`2M`) FP8 MLA KV in `108 / 121 GiB` UMA, `44.77 tok/s` 4-cat greedy mean (100% bit-exact DFlash2 + CUDA Graphs), `100K` needle recall PASS.

### 3. Latest M5 Engine Upgrades *(Grok Red-Teamed & SM121a CUDA 13 Verified)*

All 4 upgrades passed **`18/18` SM121a CUDA 13 CTests + `blackfold_dsv41_mxfp4_test`** on GB10 (`dgx3`, CUDA 13.0.88):
- **GLM-5.3 (`dgx3 + dgx4` live TP=2 verified):** online W8A16 dense linear compression (`-3.75 GiB`/node UMA, `98.3 → 94.4 GiB`), CUDA-graphed DFlash2 draft/ingest, and pieced RoCEv2 prefill overlap — **`50.61` wall / `55.07` decode tok/s** 4-cat mean (`Math 63.5/70.7`, `Struct 56.8/62.2`, `Code 46.9/50.3`, `Prose 35.3/37.1`), **`1,253–1,486 tok/s`** prefill (`3/3` exact `ORION-8841` needles @ 2K/8K/16K).
- **DeepSeek-V4.1 (`blackfold_dsv41_mxfp4_test` SM121a verified):** grouped/tiled Tensor-Core `m16n8k16` MXFP4 MoE (`120 dB` / `max_abs=0.000000` one-hot exact across `R ∈ {1,6,16,17,32}`, CUDA Graph dual replay `134–143 dB`), multi-row vectorized FP8/BF16 GEMV (`136–144 dB`), cuBLAS shared expert, and dynamic phase-unwrapped RoPE extrapolation (`1.73e-07` error) *(live TP=4 end-to-end re-benchmark pending)*.
- **Qwen4 `SessionPool` (`22/22` CTest + ASan/UBSan/TSan + SM121a verified):** `B == 1` DFlash2 + Dual-SAM speculative fast-path inside continuous batching with lowest-slot-ID (`slot 0`) preference and idle short-prompt burst admission *(live Qwen4 GB10 re-benchmark pending)*.
- **Inkling-2 `--kv-quant q4` (`kv_quant_hadamard_test` SM121a verified):** end-to-end 4-bit Hadamard KV cache (`3.56×` smaller global KV rings, bit-exact `prepRow` reduction parity, global Q4 prefix save/restore, single-pass + split-K long-prefill/decode/batched attention) *(live Inkling-2 GB10 re-benchmark pending)*.

---

## Architecture at a Glance

```
  OpenAI Client (/v1/chat/completions, /v1/models, /tokenize)
  Anthropic / Claude Code CLI (/v1/messages, /v1/messages/count_tokens)
  blackfold-service (Rust daemon, Ollama-compatible CLI, btop monitor, macOS tray)
          │
          ▼
  ┌──────────────────────────────────────────────────────────┐
  │ blackfold-router  (C++20, zero external dependencies)    │
  │  • OpenAI + native Anthropic SSE (thinking/text/tool_use)│
  │  • Incremental UTF-8 + <think>/<tool_call> stream parser │
  │  • Sticky hash / least-loaded routing + spillover        │
  │  • Pre-checkout 413 guard, queued ping, unique nonce IDs │
  └──────────────────────────┬───────────────────────────────┘
                             │  bf_transport (32B binary header + optional
                             │  Sampling/Steering wire headers, TCP_NODELAY +
                             │  SO_BUSY_POLL, BFR2 multimodal frames, Tick)
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │ blackfold-worker  (SM121 GB10 / SM120 PRO 6000 / Xe2 XPU)│
  │  • --arch qwen4 | dsv41 | glm5 | inkling2                │
  │  • Native BPE tokenizer + ViT vision (Qwen4 & Inkling-2) │
  │  • Blackwell mxf4nvf4 / MXFP8 / EXL3 / NVFP4 / NF3 kernels│
  │  • DFlash2 / DSpark / O(1) Dual-SAM v2 + 0-TV sampling   │
  │  • BF16 / FP8 E4M3 / Q4 Hadamard KV + GPU/RAM/.bfsnap    │
  │  • Zero-copy SessionPool continuous batching + RoCEv2 TP │
  └──────────────────────────────────────────────────────────┘
```

## Documentation

- [benchmarks/REPORT.md](benchmarks/REPORT.md) — Auto-generated fleet correctness gate & performance table from [benchmarks/manifests/](benchmarks/manifests/).
- [recipes/README.md](recipes/README.md) — Turnkey model × hardware deployment recipes (`-BLACKFOLDX`):
  - [Qwen4-35B-A3B on DGX Spark GB10 (`DP=1` / `DP=2`)](recipes/qwen4-35b-a3b/dgx-spark-gb10/README.md)
  - [Qwen4-35B-A3B on RTX PRO 6000 Blackwell (`DP=1` / `DP=2` / `DP=3`)](recipes/qwen4-35b-a3b/rtx-pro-6000-blackwell/README.md)
  - [Qwen4-35B-A3B on Intel Arc Pro B65 XPU](recipes/qwen4-35b-a3b/intel-arc-pro-b65/README.md)
  - [DeepSeek-V4.1-Flash-1017 on 2× DGX Spark GB10 (`TP=2` RoCEv2)](recipes/deepseek-v4.1-flash-1017/dgx-spark-gb10-tp2/README.md)
  - [GLM-5.3-Flash-EXL3 on 2× DGX Spark GB10 (`TP=2` RoCEv2)](recipes/glm-5.3-flash-exl3/dgx-spark-gb10-tp2/README.md)
  - [Inkling-2-Mini on 1× DGX Spark GB10 (`1M` KV + DSpark)](recipes/inkling2-mini/dgx-spark-gb10/README.md)
  - [Inkling-2-Small on 4× DGX Spark GB10 (`TP=4` RoCEv2)](recipes/inkling2-small/dgx-spark-gb10-tp4/README.md)
  - [DGX Spark GB10 Platform Tuning & Preflight Checklist](recipes/platform/dgx-spark-gb10/README.md)
- [tools/blackfold-service/README.md](tools/blackfold-service/README.md) — Rust local model daemon, CLI, live `btop` monitor, BEP-52 downloader, and macOS Menu Bar app.
- [docs/DESIGN.md](docs/DESIGN.md) — Silicon bandwidth math, Blackwell SM120/SM121 kernel & CUDA-graph architecture, and exactness contract.
- [docs/TRANSPORT.md](docs/TRANSPORT.md) — Router ↔ worker latency budget and `bf_transport` wire specification.
- [docs/ROADMAP.md](docs/ROADMAP.md) — Milestones M0–M5, verified numbers, and DGX Spark safe test & restore protocol.
- [docs/REDTEAM-ALDRISE-UPGRADE.md](docs/REDTEAM-ALDRISE-UPGRADE.md) — Adversarial red-team audit and P0/P1 remediation trail.

## Build & Test

Builds on macOS (CPU-only router + transport + Dual-SAM + `.bfsnap` + Anthropic API + `SessionPool` + KV prefix tracker + Q4 Hadamard host reference + `blackfold-quant` planner + fixture worker; **11/11 CTests**) and Linux + CUDA 13 (`sm_120a`/`sm_121a`; **18/18 CTests**):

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
