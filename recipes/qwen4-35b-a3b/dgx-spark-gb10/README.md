# `Qwen4-35B-A3B-BLACKFOLDX` on NVIDIA DGX Spark (GB10, `sm_121a`)

Single-Spark (`DP=1`) and Multi-Spark (`DP=2` / `DP=N`) deployment recipe for **Qwen4-35B-A3B** powered by `blackfold.cpp` — pure C++20 + CUDA 13 Blackwell kernels:

- **Native Blackwell `mxf4nvf4` (`BK=128` coalesced `m16n8k64` W4A4) Prefill + Flash-QSA BF16 Tensor-Core + TC Chunk-64 WY GDN** (`~3,131 tok/s` cold 7.7K prefill, `4.05×` over baseline; no duplicate weight sidecar)
- **W4A16-dense + NVFP4 routed experts + full-round CUDA Graphs + PDL**
- **Single-Spark Continuous Batching (`--max-slots N`, `SessionPool` + `IBatchedModelBackend`)** serving up to 64 concurrent streams with lock-decoupled token delivery (`157.5 tok/s` E2E aggregate @ `C=8` on 1 Spark) and race-free `run_exclusive()` multimodal support
- **DFlash2 block-diffusion + prompt-bounded O(1) `Dual-SAM v2` suffix drafter** (`405+ tok/s` live HTTP/SSE on verbatim file edits)
- **Exact `0-TV` sampled speculative verification** (`temperature`, `top_p`, `top_k`, `presence_penalty` via global `d_gen_seen` bitmap, `seed`) alongside bit-exact greedy (`T=0.0`)
- **Turn-boundary (`<|im_end|>`) RAM prefix cache + persistent NVMe `.bfsnap` cold-restart snapshots** (`93.5 ms` warm / `186.0 ms` cold-restart TTFT on 7.1K tokens — **55.2× / 27.7×** faster)
- **Optional FP8 E4M3 KV cache** (`--fp8-kv`, auto-enabled above `65,536` context → `~12.7 GiB` KV+indexer at full `1,048,576`-token context)
- **Native 27-layer BF16 `qwen4_moe_vision` ViT + 3D interleaved mRoPE**
- **Dual OpenAI + Native Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`, `POST /tokenize`, OpenAI `tools`/`tool_calls`)** for zero-proxy **Claude Code CLI** serving

## Why `DP=2` / `DP=N` (Not `TP=2`) on DGX Spark

- The full `Qwen4-35B-A3B-NVFP4` model + 27-layer BF16 `qwen4_moe_vision` ViT + DFlash2 drafter occupies **`31.07 GiB`** of device weights and **`0.42–0.78 GiB`** of BF16 KV/GDN state (`16K–32K` context), or **`~12.7 GiB`** of FP8 KV + indexer at full **`1M` context** (`~44 GiB` total), leaving **>75–85 GiB** of unified memory free on each 128 GB (121 GiB usable) GB10.
- Running independent single-Spark `blackfold-worker` replicas behind `blackfold-router` (`--routing sticky --spillover-slots 1`) avoids 80 cross-node AllReduce barriers per token, preserves full single-stream speed, and scales concurrent throughput linearly across Sparks over 200G ConnectX-7 or 10GbE LAN.

---

## Pinned Upstream Artifacts & Snapshots

| Role | Repository | Exact Revision / Snapshot | Size | License |
|---|---|---|---:|---|
| Base Model | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Upstream base architecture (40L, 256E, 8 active) | — | Apache 2.0 |
| Target Quantized Checkpoint | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `2dcbb0bfb2aa3144d979d588ed01c97732aa5bee` (+ in-place NVFP4 PLE conversion: `"ple_embedding_dtype": "nvfp4"`) | 35.0 GiB on disk (`31.07 GiB` device incl. ViT) | Apache 2.0 |
| Speculative Drafter (DFlash2) | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (5-layer GQA, 395M BF16 params) | 754 MiB | Apache 2.0 |
| Optional FP8 Reference Checkpoint | [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | `4d35041fcd017a5608bd83bb65388757919d029c` (reference / standby comparison) | 57.0 GiB | Apache 2.0 |

> **PLE Note:** `blackfold.cpp` loads `Qwen4-35B-A3B-NVFP4` with NVFP4-quantized PLE n-gram shards (`ngram_embedding.weight_scale_2` / `"ple_embedding_dtype": "nvfp4"` in `config.json`), shrinking the checkpoint from 42.5 GiB to 35.0 GiB on disk. See the Credits section for the upstream PLE conversion layout.

---

## Measured Results (DGX Spark GB10, CUDA 13.0.88, Driver 580.178.04)

### 1. Live Serving, Prefill, Prefix Snapshots, Dual-SAM & Anthropic API (`blackfold-router` → `blackfold-worker`)

Verified on **NVIDIA DGX Spark GB10** (`sm_121a`, `121 GiB` unified LPDDR5X-8533, `273 GB/s`), **12/12 CUDA 13 CTests PASS** (including **44,613 / 44,613** `mxf4nvf4` checks with exact `0.0f` error on the SM121 one-hot scale & nibble probe + **108 / 108** Flash-QSA TC checks at **`10.23×`** speedup and `15.5×` smaller workspace):

| Benchmark | Tokens | Wall / TTFT | Throughput / Gain | Status |
|---|---:|---:|---:|---|
| **Cold 7.7K Prefill (Flash-QSA TC + `BK=128` `mxf4nvf4` + WY-TC)** | ~7,700 | **2,459.3 ms** (vs `10,795 ms` baseline) | **~3,131 tok/s** (**4.05×** vs W4A16 `chunk=256`, `115.9 TFLOP/s` dense) | **PASS** |
| **Single-Spark Continuous Batching (`--max-slots 8`, `C=8`)** | 1,024 (`8×128`) | 6.50 s wall | **157.5 tok/s agg E2E** (`8/8` concurrent streams) | **8/8 PASS** |
| **Multi-Turn 7.1K RAM Prefix Cache Hit** (`<\|im_end\|>` turn boundary) | 7,096 cached | **93.5 ms TTFT** | **~76,000 eff. tok/s** (**55.2×** faster TTFT) | **PASS** |
| **Multi-Turn 7.1K Cold-Restart NVMe `.bfsnap` Restore** | 7,096 cached | **186.0 ms TTFT** (post worker restart) | **~38,200 eff. tok/s** (**27.7×** faster TTFT) | **PASS** |
| **Verbatim C++ File Edit (Live HTTP/SSE, `Dual-SAM v2`)** | 256 | 631.9 ms decode | **405.1 tok/s** (**2.66×** vs baseline HTTP) | **PASS** |
| **Native Anthropic `POST /v1/messages` (`T=0.6`, `0-TV` SSE)** | 64 | **88.5 ms TTFT** | `message_start` → `content_block_delta` → `message_stop` | **PASS** |
| **CLI Direct Greedy (`blackfold-qwen4-cli`, code 128 tok, standalone)** | 128 | 0.56 s / 65.7 ms TTFT | **227.13 tok/s** (`avg_accept=6.333`) | **PASS** |
| **4-Category Mean Greedy (CLI standalone / Live HTTP)** | 256/cat | 69.5 ms mean TTFT | **159.9 CLI / 137.5 HTTP tok/s** | **PASS** |
| **DP=2 Parallel `c=2`** (256 tok/stream) | 512 | p50/p95 **86.0 ms** TTFT | **295.47 tok/s agg** | **2/2 PASS** |
| **DP=2 Parallel `c=8`** (256 tok/stream) | 1,644 | 6.88 s wall | **239.12 tok/s agg** | **8/8 PASS** |
| **Multimodal Vision (`image_url` base64 PNG, 480×240)** | 16 | **0.62 s** | Native 27L BF16 ViT + 3D mRoPE | **PASS** |

- **Cold load per Spark**: `3.2–3.4 s` (warm page cache) / `16.6–23.6 s` (cold NVMe, `31.07 GiB` weights incl. 0.83 GiB ViT).
- **Egress lockdown verified**: runs 100% offline with outbound internet blocked (`HTTP 000`).

### 2. Single-GB10 Engine Comparison (Same Hardware Class, `Qwen4-35B-A3B`)

| Engine | Quant / Speculation | Cold Load | Greedy Code / 4-Cat | File Edits / Warm Prefix | Notes |
|---|---|---:|---:|---:|---|
| **Blackfold (`blackfold.cpp`, this recipe)** | Stock NVFP4 + W4A16-dense + `mxf4nvf4` prefill + DFlash2 + Dual-SAM | **3.2–20 s** | **227.1 CLI / 159.9 mean** (`T=0.0`) | **405 tok/s edits · 93.5 ms RAM / 186 ms `.bfsnap`** | Pure C++20/CUDA, **native 27L ViT vision**, OpenAI + Anthropic `/v1/messages`, `0-TV` sampling, `1M` FP8 KV |
| Basalt BE + DFlash2 | BE + DFlash2 | 15.6 s | 186.3 / 148.7 tok/s | — | Full tool-calling, vision off |
| HyperFlare v2 + DFlash2 | NVFP4 + DFlash2 | 28.6 s | 129.5 / 96.4 tok/s | — | Strong multi-stream & prefill, vision on |
| TensorFold v1.2.7 | FP8 + MTP | 54.5 s | 92.3 / 84.5 tok/s | — | Full tool-calling, vision, 262K ctx |

> **API Coverage:** `blackfold-router` serves OpenAI `/v1/chat/completions` (text, `tools`/`tool_calls`, `reasoning_content`, sampling `temperature`/`top_p`/`top_k`/`presence_penalty`/`seed`, and multimodal `image_url`), `/v1/models`, `/tokenize`, `/health`, `/metrics`, **and native Anthropic `POST /v1/messages` + `POST /v1/messages/count_tokens`** (with streaming `thinking_delta`, `signature_delta`, `text_delta`, `input_json_delta`, `ping`, and `error` events for zero-proxy Claude Code CLI).

---

## Quick Start

### 1. Build & Fetch Weights (One Command)

```bash
# Online host (builds CUDA 13 sm_120a/sm_121a binaries, runs 10/10 ctests, downloads pinned HF snapshots):
./recipes/qwen4-35b-a3b/dgx-spark-gb10/install.sh --models-dir "$HOME/models"

# Air-gapped / offline host (weights already staged in $HOME/models):
./recipes/qwen4-35b-a3b/dgx-spark-gb10/install.sh --skip-download
```

### 2. Start Single-Spark (`DP=1`) with `.bfsnap` Persistence & Dual-SAM

```bash
./recipes/qwen4-35b-a3b/dgx-spark-gb10/start.sh \
  --mode single \
  --model-dir "$HOME/models/Qwen4-35B-A3B-NVFP4" \
  --drafter-dir "$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2" \
  --router-port 8210 \
  --max-ctx 32768 \
  --prefill-chunk 2048 \
  --snap-dir "$HOME/.cache/blackfold/bfsnap"
```

For long-context (`128K`–`1M` tokens), pass `--max-ctx 262144 --fp8-kv` (FP8 E4M3 KV also auto-enables for `--max-ctx > 65536`).

### 3. Point Claude Code CLI Directly at Your DGX Spark (Zero Proxy)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8210 \
ANTHROPIC_API_KEY=blackfold \
ANTHROPIC_MODEL=Qwen4-35B-A3B-BLACKFOLDX \
claude
```

### 4. Start Two-Spark (`DP=2`) Over Dedicated Fabric or LAN

On **Node B (worker-only)**:

```bash
./recipes/qwen4-35b-a3b/dgx-spark-gb10/start.sh \
  --mode worker \
  --worker-bind 0.0.0.0 \
  --worker-port 9120 \
  --model-dir "$HOME/models/Qwen4-35B-A3B-NVFP4" \
  --drafter-dir "$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2" \
  --snap-dir "$HOME/.cache/blackfold/bfsnap"
```

On **Node A (worker + sticky DP=2 router)**:

```bash
./recipes/qwen4-35b-a3b/dgx-spark-gb10/start.sh \
  --mode single \
  --worker-bind 0.0.0.0 \
  --worker-port 9120 \
  --router-bind 0.0.0.0 \
  --router-port 8210 \
  --workers "127.0.0.1:9120,<NODE_B_FABRIC_OR_LAN_IP>:9120" \
  --model-dir "$HOME/models/Qwen4-35B-A3B-NVFP4" \
  --drafter-dir "$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2" \
  --snap-dir "$HOME/.cache/blackfold/bfsnap"
```

Verify & stop:

```bash
curl -s http://127.0.0.1:8210/v1/models
curl -s http://127.0.0.1:8210/metrics
./recipes/qwen4-35b-a3b/dgx-spark-gb10/stop.sh
```

### 5. Configuration Options (`start.sh`)

| Flag / Env Var | Default | Description |
|---|---|---|
| `--max-ctx` / `MAX_CTX` | `32768` | Context capacity per slot (`>65536` auto-enables FP8 E4M3 KV in single-slot mode) |
| `--max-slots` / `MAX_SLOTS` | `1` | Concurrent continuous-batching slots (`1` = DFlash2 CUDA Graph; `>1` = `SessionPool` batched BF16 KV) |
| `--prefill-chunk` / `PREFILL_CHUNK` | `2048` | Tokens per prefill chunk (`2048` keeps `mxf4nvf4` + TC WY GDN L2-hot on GB10) |
| `--no-mxf4-prefill` / `MXF4_PREFILL=0` | enabled | Disable Blackwell `mxf4nvf4` W4A4 prefill + TC WY GDN (fall back to W4A16/FP32) |
| `--fp8-kv` / `FP8_KV=1` | `0` (auto `>64K`) | Store QSA K/V in FP8 E4M3 with per-token-head FP32 scales (`~12.7 GiB` @ 1M ctx) |
| `--lm-2pass` / `LM_2PASS=1` | `0` (opt-in) | 1-bit sign-sketch Pass-1 + exact Top-512 Pass-2 `lm_head` |
| `--no-dual-sam` / `DUAL_SAM=0` | enabled | Disable prompt-bounded O(1) `Dual-SAM v2` suffix drafter (`min_match=8`, `max_k=64`) |
| `--snap-dir` / `SNAP_DIR` | `~/.cache/blackfold/bfsnap` | Persistent NVMe `.bfsnap` cold-restart snapshot cache (`--no-snap` disables) |
| `--snap-min-tokens` / `SNAP_MIN_TOKENS` | `1024` | Minimum prefix length before checkpointing |

### 6. Persistent `systemd` Deployment

Parameterized unit templates live in [`systemd/`](systemd/):
- [`blackfold-qwen4-worker.service.template`](systemd/blackfold-qwen4-worker.service.template)
- [`blackfold-qwen4-router.service.template`](systemd/blackfold-qwen4-router.service.template)

Substitute `{{USER}}`, `{{REPO_DIR}}`, `{{MODEL_DIR}}`, `{{DRAFTER_DIR}}`, `{{SNAP_DIR}}`, `{{WORKER_PORT}}`, `{{ROUTER_PORT}}`, and `{{WORKER_ARGS}}`, copy to `/etc/systemd/system/`, and enable with `sudo systemctl enable --now`.

---

## Credits & Licenses

- **Qwen Team (Alibaba Cloud)** — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) model weights and architecture (Apache 2.0).
- **RadixArk** — [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) quantized checkpoint (NVIDIA Model Optimizer, Apache 2.0) and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) DFlash2 speculative draft model (Apache 2.0).
- **NVIDIA** — CUDA 13 Blackwell (`sm_120a`/`sm_121a`) toolchain, Model Optimizer, and DGX Spark GB10 platform.
- **Community Prior Art & Benchmarks**:
  - [`Aldrise/aldrise-qwen4-spark`](https://github.com/Aldrise/aldrise-qwen4-spark) — inspiration for Blackwell `mxf4nvf4` `m16n8k64` prefill, prompt-bounded Dual-SAM suffix verification, persistent NVMe prefix snapshots, and zero-proxy Anthropic `/v1/messages` serving (Apache 2.0).
  - [`sxuff/qwen4-35b-a3b-single-spark`](https://github.com/sxuff/qwen4-35b-a3b-single-spark) — NVFP4 PLE conversion layout & single-Spark HyperFlare v2 + DFlash2 reference.
  - [`Blackwellboy/qwen4-be-spark`](https://github.com/Blackwellboy/qwen4-be-spark) — Basalt BE + DFlash2 single-Spark optimization target & benchmark methodology.
  - [`bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark`](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark) — `DP=2` sticky KV-prefix routing pattern & multi-Spark scaling architecture.
  - **TensorFold** (`tensorfold.cpp`) & **SparkModelBench** ([`enntity/sparkmodelbench`](https://enntity.github.io/sparkmodelbench/?model=Qwen4-35B-A3B)) — reference GB10 baselines and open leaderboard tracking.
- **Sean Barrett (`nothings/stb`)** — [`stb_image.h`](../../../third_party/stb_image.h) single-header image decoder (Public Domain / MIT).
- **Blackfold (`blackfold.cpp`)** — C++20/CUDA inference engine, SM121 `mxf4nvf4`/WY-TC/FP8-KV kernels, Dual-SAM v2, `.bfsnap` snapshots, native ViT vision encoder, `bf_transport` binary bus, and OpenAI + Anthropic sticky/spillover router in this repository.
