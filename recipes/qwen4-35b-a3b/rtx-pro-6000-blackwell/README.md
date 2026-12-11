# `Qwen4-35B-A3B-BLACKFOLDX` on NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, DP=1 / DP=2 / DP=3)

Turnkey single-GPU (`DP=1`) and multi-GPU (`DP=2` / `DP=3` / `DP=N`) deployment recipe for **Qwen4-35B-A3B** on **NVIDIA RTX PRO 6000 Blackwell (`96 GB` GDDR7, `sm_120a`)** powered by `blackfold.cpp` — pure C++20 + CUDA 13 Blackwell kernels:

- **Native Blackwell `mxf4nvf4` (`BK=128` coalesced `m16n8k64` W4A4) Prefill + Flash-QSA BF16 Tensor-Core + TC Chunk-64 WY GDN** (`27,769 prefill agg tok/s` across 200 concurrent 2K coding agents on DP=3)
- **Continuous Batching (`--max-slots 16`, `SessionPool`)** — **`2,072 agg tok/s`** at `C=300` (`47.9 tok/s` per agent, `0` failures, `45.8 GiB / 97.9 GiB` VRAM per GPU with `52 GiB` headroom)
- **Peak Single-Stream DFlash2 + `Dual-SAM v2` (`--max-slots 1`)** — **`464.1 tok/s` code**, **`450.8 tok/s` math**, **`333.16 tok/s` 4-cat mean** (`19–36 ms` TTFT, `33.6 GiB` VRAM)
- **Native 27-layer BF16 `qwen4_moe_vision` ViT + 3D mRoPE** and **Dual OpenAI + Anthropic `/v1/messages` API**
- **3.6 s warm load** across all 3 GPUs simultaneously

## Why `DP=3` (Not `TP=3`) for `Qwen4-35B-A3B` on 96 GB RTX PRO 6000s

`Qwen4-35B-A3B-BLACKFOLDX` (NVFP4 + 27L BF16 ViT + DFlash2 drafter) occupies **`31.07 GiB`** of device weights (`45.8 GiB` total with 16 active `32K`-ctx slots) — less than half of one `96 GB` RTX PRO 6000. Because only 3B parameters activate per token, splitting the model across 2–3 GPUs (`TP=2`/`TP=3`) adds cross-GPU PCIe synchronization latency that degrades both single-stream decode and concurrency (`89–183 tok/s` 1-stream, `116–127 agg tok/s @ C=24` on `llama-server-cuda` TP=3), whereas **Blackfold `DP=3` + `SessionPool`** reaches **`1,377 agg tok/s` at `C=24`** (**`10.9×` faster**) and **`2,072 agg tok/s` at `C=300`**.

---

## Choosing `--max-slots` (Latency vs Swarm Throughput)

| Profile | Worker Flag | Router Routing | VRAM / GPU (`32K` ctx) | Single-Stream Code / 4-Cat | Peak `DP=3` Aggregate (`C=48..300`) | Best For |
|---|---|---|---|---:|---:|---|
| **Agent Swarm (Default)** | `--max-slots 16` | `--routing least-loaded` | `45.8 GiB / 97.9 GiB` | `160.5 tok/s` (`20–39 ms` TTFT) | **`1,972–2,072 tok/s`** (`27.8K` prefill) | Multi-agent coding (`C=6..300`), parallel CI/tool loops |
| **Ultra-Low-Latency Single Stream** | `--max-slots 1` | `--routing sticky --spillover-slots 1` | `33.6 GiB / 97.9 GiB` | **`464.1` / `333.2 tok/s`** (`19–36 ms` TTFT) | `515–533 tok/s` (DFlash2 spec decode) | 1–3 interactive human sessions |

---

## Pinned Upstream Artifacts & Snapshots

| Role | Repository | Exact Revision / Snapshot | Size | License |
|---|---|---|---:|---|
| Base Model | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Upstream base architecture (40L, 256E, 8 active) | — | Apache 2.0 |
| Target Quantized Checkpoint | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `2dcbb0bfb2aa3144d979d588ed01c97732aa5bee` (+ in-place NVFP4 PLE conversion) | 35.0 GiB on disk (`31.07 GiB` VRAM incl. ViT) | Apache 2.0 |
| Speculative Drafter (DFlash2) | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (5-layer GQA, 395M BF16 params) | 754 MiB | Apache 2.0 |

---

## Measured Benchmarks (3× NVIDIA RTX PRO 6000 Blackwell Max-Q, Driver `595.104.02`, CUDA `13.0.48`)

### 1. Single-Stream 4-Category Greedy (`1× RTX PRO 6000`, `max_slots=1`, DFlash2 `--draft-block 8`)
- **Code:** **`464.1 tok/s`** (`TTFT 35.6 ms`) · **Math:** **`450.8 tok/s`** (`26.2 ms`) · **Struct:** **`226.5 tok/s`** (`29.8 ms`) · **Prose:** **`191.2 tok/s`** (`19.4 ms`)
- **4-Cat Mean:** **`333.16 tok/s`** (`2.08×` DGX Spark GB10 `159.9 tok/s`, `8.7×` Intel Arc Pro B65 `38.5 tok/s`)

### 2. Concurrency Saturate Sweep (`128` max tokens, 1 turn): Blackfold `DP=3` vs `llama-server-cuda` `TP=1/2/3`

| Engine / Topology | Active Slots | `C=3` Agg | `C=6` Agg (`p50` TTFT) | `C=24` Agg (`p50` TTFT) | `C=48` Agg (`p50` TTFT) | `C=200` / `C=300` Agg (`p50` TTFT) | Prefill Agg (Peak) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama-server-cuda` TP=1 (`sm=none`, `Q4_K_M`) | 16 | — | `192.4` (`870 ms`) | `136.8` (`1.63 s`) | — | — | `812 tok/s` |
| `llama-server-cuda` TP=2 (`sm=layer` / `tensor`) | 16 | — | `117.0` / `130.6` | `157.4` / `121.2` | — | — | `676 tok/s` |
| `llama-server-cuda` TP=3 (`sm=layer` / `tensor`) | 16 | — | `90.9` / `113.8` | `116.1` / `126.7` | — | — | `536 tok/s` |
| Blackfold `DP=3` (`--max-slots 1`, DFlash2) | 3 | `460.6` | `486.7` (`178 ms`) | `~500` | `533.0` | `512.0` (`19.9 s`) / `515.6` (`31.1 s`) | `2,611 tok/s` |
| **Blackfold `DP=3` (`--max-slots 16`, `SessionPool`)** | **48** | `385.4` | **`680.0`** (`53 ms`) | **`1,377.0`** (`232 ms`) | **`1,972.3`** (`465 ms`) | **`2,024.9`** (`4.01 s`) / **`2,072.0`** (`6.84 s`) | **`10,149 tok/s`** |

- **`C=24` Batched Coherence Audit (`24` distinct concurrent math + QA prompts):** **`24/24 PASSED`** in `0.42 s` (`980.4 agg tok/s`), zero cross-slot bleed.
- **`C=300` Reliability:** `300/300` completed in `16.88 s`, `47.94 tok/s` per agent, exact `195 / 195 / 195` balance across GPUs 0–2, `0` failures.

### 3. Multi-Turn Agentic Coding Sweep (`2,048`-token prompt, `64` max tokens, 2 turns, `2 s` tool pause)

| Concurrency (`DP=3`) | Blackfold `slots=1` | **Blackfold `slots=16` (`SessionPool` + Flash-QSA TC)** | Wall Time | `p50` / `p99` TTFT | Prefill Agg | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| **`C=30`** (60 turns) | `157.3 agg` (`7.97 s` TTFT) | **`510.5 agg`** (`40.9`/agent) | `7.06 s` (vs `21.79 s`) | **`780 ms`** / `1.61 s` | **`17,980 tok/s`** | **`3.24×`** (`10.2×` TTFT) |
| **`C=100`** (200 turns) | `160.6 agg` (`33.85 s` TTFT) | **`784.8 agg`** (`19.8`/agent) | `15.67 s` (vs `74.57 s`) | **`2.15 s`** / `6.92 s` | **`27,473 tok/s`** | **`4.89×`** (`15.7×` TTFT) |
| **`C=200`** (400 turns) | `159.3 agg` (`71.47 s` TTFT) | **`791.1 agg`** (`18.6`/agent) | `30.92 s` (vs `152.82 s`) | **`9.64 s`** / `14.75 s` | **`27,769 tok/s`** | **`4.97×`** (`7.4×` TTFT, `0` fails) |

---

## Quick Start

```bash
# 1. Build CUDA 13 sm_120a binaries (add --skip-download if weights are already staged):
./recipes/qwen4-35b-a3b/rtx-pro-6000-blackwell/install.sh --models-dir /data/models

# 2. Start DP=3 continuous-batching cluster (48 active slots across GPUs 0,1,2):
GPUS=0,1,2 \
MAX_SLOTS=16 \
MODEL_DIR=/data/models/Qwen4-35B-A3B-BLACKFOLDX \
DRAFTER_DIR=/data/models/RadixArk--Qwen4-35B-A3B-Dflash2 \
ROUTER_PORT=8210 \
./recipes/qwen4-35b-a3b/rtx-pro-6000-blackwell/start.sh

# 3. Or start peak single-stream DFlash2 mode (464 tok/s code):
GPUS=0,1,2 MAX_SLOTS=1 ROUTING=sticky SPILLOVER_SLOTS=1 \
MODEL_DIR=/data/models/Qwen4-35B-A3B-BLACKFOLDX \
DRAFTER_DIR=/data/models/RadixArk--Qwen4-35B-A3B-Dflash2 \
./recipes/qwen4-35b-a3b/rtx-pro-6000-blackwell/start.sh

# 4. Stop cleanly:
./recipes/qwen4-35b-a3b/rtx-pro-6000-blackwell/stop.sh
```

### Systemd Deployment
Parameterized unit templates are provided in `systemd/`:
- `systemd/blackfold-pro6000-worker@.service` (instantiate `@0`, `@1`, `@2`)
- `systemd/blackfold-pro6000-router.service`
