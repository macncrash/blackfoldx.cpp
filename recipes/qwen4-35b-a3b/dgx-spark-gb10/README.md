# `Qwen4-35B-A3B-BLACKFOLDX` on NVIDIA DGX Spark (GB10, `sm_121a`)

Single-Spark (`DP=1`) and Multi-Spark (`DP=2` / `DP=N`) deployment recipe for **Qwen4-35B-A3B** powered by `blackfold.cpp` — pure C++20 + CUDA 13 Blackwell kernels, W4A16 dense + NVFP4 routed experts, full-round CUDA Graphs + PDL, DFlash2 block-diffusion speculative decoding, and a binary-bus (`bf_transport`) sticky + spillover OpenAI HTTP/SSE router.

## Why `DP=2` / `DP=N` (Not `TP=2`) on DGX Spark

- The full `Qwen4-35B-A3B-NVFP4` model + 27-layer BF16 `qwen4_moe_vision` ViT + DFlash2 drafter occupies **`31.07 GiB`** of device weights and **`0.42–0.78 GiB`** of KV/GDN state (`16K–32K` context), leaving **>85 GiB** of unified memory free on each 128 GB (121 GiB usable) GB10.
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

## Measured Results (DGX Spark GB10, CUDA 13.0, Driver 580.178.04)

Tested on **2× NVIDIA DGX Spark GB10** (`121 GiB` unified LPDDR5X-8533, `273 GB/s` per Spark) linked over 200G ConnectX-7, built from `blackfold.cpp` (`M4 part 1` + idle pool fix), launched with:

```text
--w4a16-dense --draft-block 8 --max-ctx 32768   (workers)
--routing sticky --spillover-slots 1            (router)
```

### 1. Live `DP=2` HTTP/SSE Serving (`blackfold-router` → 2× `blackfold-worker`)

| Benchmark | Tokens | Wall Time | TTFT | Throughput | Status |
|---|---:|---:|---:|---:|---|
| Single-stream `code` (256 tok) | 256 | 1.74 s | 57.6 ms | **152.57 tok/s** | PASS |
| Single-stream `math` (256 tok) | 256 | 1.62 s | 86.6 ms | **166.67 tok/s** | PASS |
| Single-stream `prose` (256 tok) | 256 | 2.97 s | 61.9 ms | **88.04 tok/s** | PASS |
| Single-stream `struct` (JSON) | 54 | 0.45 s | 72.0 ms | **142.74 tok/s** | PASS |
| **4-Category Mean (Live HTTP/SSE)** | — | — | **69.5 ms mean** | **137.50 tok/s** | **4/4 PASS** |
| **CLI Direct (`blackfold-qwen4-cli`, code 128 tok)** | 128 | 0.56 s | 65.7 ms | **227.13 tok/s** (`avg_accept=6.333`) | PASS |
| **DP=2 Parallel `c=2`** (256 tok/stream) | 512 | 1.73 s | p50/p95 **86.0 ms** | **295.47 tok/s agg** | **2/2 PASS** |
| **DP=2 Parallel `c=4`** (256 tok/stream) | 822 | 4.70 s | p50 1,687 ms | **174.97 tok/s agg** | **4/4 PASS** |
| **DP=2 Parallel `c=8`** (256 tok/stream) | 1,644 | 6.88 s | p50 2,123 ms | **239.12 tok/s agg** | **8/8 PASS** |
| Post-7s-idle pooled socket resilience | 4 reqs | — | — | — | **4/4 PASS** |
| Multimodal Vision (`image_url` base64 PNG, 480×240) | 16 tok | **0.62 s** | — | Native 27L BF16 ViT + 3D mRoPE | **PASS (red circle/blue square + green triangle/yellow circle)** |
| Overall `/metrics` across full run | 25 reqs | — | p50 **85.4 ms** | **12 / 13** worker split | **25/25 (0 errors)** |

- **Cold load per Spark**: `16.6–23.6 s` (`31.07 GiB` weights incl. 0.83 GiB ViT, `dflash2=1`, `spec_graph=1`, `vision=1`, `max_ctx=32768`).
- **Egress lockdown verified**: runs 100% offline with outbound internet blocked (`HTTP 000`).

### 2. Single-GB10 Engine Comparison (Same Hardware Class, `Qwen4-35B-A3B`)

| Engine | Quant / Speculation | Cold Load | Code Decode | 4-Cat Mean | Notes |
|---|---|---:|---:|---:|---|
| **Blackfold (`blackfold.cpp`, this recipe)** | NVFP4 + W4A16-dense + DFlash2 | **15.0–23.6 s** | **152.6 HTTP / 227.1 CLI** | **137.5 HTTP / 159.9 CLI** | Pure C++20/CUDA, 31.1 GiB weights, **native ViT vision on**, DP=2 `295.5 tok/s` @ `c=2` |
| Basalt BE + DFlash2 | BE + DFlash2 | 15.6 s | 186.3 tok/s | 148.7 tok/s | Full tool-calling, vision off |
| HyperFlare v2 + DFlash2 | NVFP4 + DFlash2 | 28.6 s | 129.5 tok/s | 96.4 tok/s | Strong multi-stream & prefill, vision on |
| TensorFold v1.2.7 | FP8 + MTP | 54.5 s | 92.3 tok/s | 84.5 tok/s | Full tool-calling, vision, 262K ctx |

> **Current Engine Scope (`M4 part 1` + Native Vision):** `blackfold-router` serves OpenAI `/v1/chat/completions` (text and multimodal `image_url` data URLs, streaming & non-streaming), `/v1/models`, `/health`, and `/metrics` with greedy decoding, native 27-layer BF16 `qwen4_moe_vision` ViT + 3D interleaved mRoPE, and 1 active slot per worker (with automatic DP spillover via `--spillover-slots 1`). Structured OpenAI `tools`/`tool_calls` parsing is not wired into `blackfold-router` yet — if your cluster serves agentic tool-calling clients, keep your tool-calling model ID on TensorFold/Basalt/HyperFlare and expose `blackfold.cpp` under `Qwen4-35B-A3B-BLACKFOLDX`.

---

## Quick Start

### 1. Build & Fetch Weights (One Command)

```bash
# Online host (builds CUDA 13 binaries, runs 7/7 ctest, downloads pinned HF snapshots):
./recipes/qwen4-35b-a3b/dgx-spark-gb10/install.sh --models-dir "$HOME/models"

# Air-gapped / offline host (weights already staged in $HOME/models):
./recipes/qwen4-35b-a3b/dgx-spark-gb10/install.sh --skip-download
```

### 2. Start Single-Spark (`DP=1`)

```bash
./recipes/qwen4-35b-a3b/dgx-spark-gb10/start.sh \
  --mode single \
  --model-dir "$HOME/models/Qwen4-35B-A3B-NVFP4" \
  --drafter-dir "$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2" \
  --router-port 8210
```

### 3. Start Two-Spark (`DP=2`) Over Dedicated Fabric or LAN

On **Node B (worker-only)**:

```bash
./recipes/qwen4-35b-a3b/dgx-spark-gb10/start.sh \
  --mode worker \
  --worker-bind 0.0.0.0 \
  --worker-port 9120 \
  --model-dir "$HOME/models/Qwen4-35B-A3B-NVFP4" \
  --drafter-dir "$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2"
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
  --drafter-dir "$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2"
```

Verify & stop:

```bash
curl -s http://127.0.0.1:8210/v1/models
curl -s http://127.0.0.1:8210/metrics
./recipes/qwen4-35b-a3b/dgx-spark-gb10/stop.sh
```

### 4. Persistent `systemd` Deployment

Parameterized unit templates live in [`systemd/`](systemd/):
- [`blackfold-qwen4-worker.service.template`](systemd/blackfold-qwen4-worker.service.template)
- [`blackfold-qwen4-router.service.template`](systemd/blackfold-qwen4-router.service.template)

Substitute `{{USER}}`, `{{REPO_DIR}}`, `{{MODEL_DIR}}`, `{{DRAFTER_DIR}}`, `{{WORKER_PORT}}`, `{{ROUTER_PORT}}`, and `{{WORKER_ARGS}}`, copy to `/etc/systemd/system/`, and enable with `sudo systemctl enable --now`.

---

## Credits & Licenses

- **Qwen Team (Alibaba Cloud)** — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) model weights and architecture (Apache 2.0).
- **RadixArk** — [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) quantized checkpoint (NVIDIA Model Optimizer, Apache 2.0) and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) DFlash2 speculative draft model (Apache 2.0).
- **NVIDIA** — CUDA 13 Blackwell (`sm_120a`/`sm_121a`) toolchain, Model Optimizer, and DGX Spark GB10 platform.
- **Community Prior Art & Benchmarks**:
  - [`sxuff/qwen4-35b-a3b-single-spark`](https://github.com/sxuff/qwen4-35b-a3b-single-spark) — NVFP4 PLE conversion layout & single-Spark HyperFlare v2 + DFlash2 reference.
  - [`Blackwellboy/qwen4-be-spark`](https://github.com/Blackwellboy/qwen4-be-spark) — Basalt BE + DFlash2 single-Spark optimization target & benchmark methodology.
  - [`bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark`](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark) — `DP=2` sticky KV-prefix routing pattern & multi-Spark scaling architecture.
  - **TensorFold** (`tensorfold.cpp`) & **SparkModelBench** ([`enntity/sparkmodelbench`](https://enntity.github.io/sparkmodelbench/?model=Qwen4-35B-A3B)) — reference GB10 baselines and open leaderboard tracking.
- **Sean Barrett (`nothings/stb`)** — [`stb_image.h`](../../../third_party/stb_image.h) single-header image decoder (Public Domain / MIT).
- **Blackfold (`blackfold.cpp`)** — C++20/CUDA inference engine, SM121 kernels, native ViT vision encoder, `bf_transport` binary bus, and DP sticky+spillover router in this repository.
