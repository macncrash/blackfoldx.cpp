# `Qwen4-35B-A3B-BLACKFOLDX` on NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, DP=1 / DP=2 / DP=3)

Turnkey single-GPU (`DP=1`) and multi-GPU (`DP=2` / `DP=3` / `DP=N`) deployment recipe for **Qwen4-35B-A3B** on **NVIDIA RTX PRO 6000 Blackwell (`96 GB` GDDR7, `sm_120a`)** powered by `blackfold.cpp` — pure C++20 + CUDA 13 Blackwell kernels:

- **Native Blackwell `mxf4nvf4` (`BK=128` coalesced `m16n8k64` W4A4) Prefill + Flash-QSA BF16 Tensor-Core + TC Chunk-64 WY GDN** (`21,865 tok/s` single-GPU cold prefill @ 152K, `17,229 tok/s` @ **1.03M tokens**, `27,769 prefill agg tok/s` across 200 concurrent 2K coding agents on DP=3)
- **Multi-Slot FP8 E4M3 KV + `SessionPool` Continuous Batching (`12.6M` live VRAM tokens across DP=3):**
  - **`48 × 256K` Swarm Profile (`--max-ctx 262144 --max-slots 16 --fp8-kv`):** **`2,030 agg tok/s`** at `C=300` (`47.5 tok/s`/agent, `26.9K` prefill agg, `86.1 GiB / 97.9 GiB` VRAM/GPU)
  - **`12 × 1M` Mega-Context Profile (`--max-ctx 1048576 --max-slots 4 --fp8-kv`):** **4/4 exact needle recall up to `1,027,945` (1.03M) tokens** (`59.7 s` TTFT = `17,229 pf tok/s`, **`56.9 tok/s` decode at 1.03M depth**), plus **`966 agg tok/s` @ `C=48`** (`85.5 GiB / 97.9 GiB` VRAM/GPU)
- **Peak Single-Stream DFlash2 + `Dual-SAM v2` (`--max-slots 1 --max-ctx 1048576 --fp8-kv`):** **`464.1 tok/s` code**, **`450.8 tok/s` math**, **`333.16 tok/s` 4-cat mean** (`19–36 ms` TTFT, `44 GiB` VRAM @ 1M ctx)
- **Native 27-layer BF16 `qwen4_moe_vision` ViT + 3D mRoPE** and **Dual OpenAI + Anthropic `/v1/messages` API**
- **3.4–4.0 s warm load** across all 3 GPUs simultaneously

## Why `DP=3` (Not `TP=3`) for `Qwen4-35B-A3B` on 96 GB RTX PRO 6000s

`Qwen4-35B-A3B-BLACKFOLDX` (NVFP4 + 27L BF16 ViT + DFlash2 drafter) occupies **`31.07 GiB`** of device weights (`45.8 GiB` total with 16 active `32K`-ctx slots) — less than half of one `96 GB` RTX PRO 6000. Because only 3B parameters activate per token, splitting the model across 2–3 GPUs (`TP=2`/`TP=3`) adds cross-GPU PCIe synchronization latency that degrades both single-stream decode and concurrency (`89–183 tok/s` 1-stream, `116–127 agg tok/s @ C=24` on `llama-server-cuda` TP=3), whereas **Blackfold `DP=3` + `SessionPool`** reaches **`1,377 agg tok/s` at `C=24`** (**`10.9×` faster**) and **`2,072 agg tok/s` at `C=300`**.

---

## Choosing Context × Slots (`12.6M` Live Tokens Across 3× 96 GB GPUs)

| Profile | Worker Flags | Router Routing | VRAM / GPU | Live Context Pool (`DP=3`) | Peak `DP=3` Aggregate / Speed | Best For |
|---|---|---|---:|---:|---:|---|
| **`48 × 256K` Agent Swarm (Default)** | `--max-ctx 262144 --max-slots 16 --fp8-kv` | `--routing least-loaded` | `86.1 GiB` | **`12.6M` tokens** (48 × 256K) | **`2,030 agg tok/s`** @ `C=300` (`26.9K` pref) | Massive coding-agent swarms + huge repos |
| **`6 × 2M` + Vision Ultra-Context** | `--max-ctx 2097152 --max-slots 2 --fp8-kv` | `--routing least-loaded` | `85.4 GiB` | **`12.6M` tokens** (6 × 2M) | `6/6` text + live ViT PNG (`3.5 s` load) | 2M-token codebases + multimodal Vision |
| **`12 × 1M` Full-1M Multi-Slot** | `--max-ctx 1048576 --max-slots 4 --fp8-kv` | `--routing least-loaded` | `85.5 GiB` | **`12.6M` tokens** (12 × 1M) | **`966 agg tok/s`** @ `C=48` · **`56.9 t/s` @ 1.03M** | Multi-user 1M-context repo/doc analysis |
| **`48 × 32K` Fast BF16 Swarm** | `--max-ctx 32768 --max-slots 16` | `--routing least-loaded` | `45.8 GiB` | `1.57M` tokens (48 × 32K) | **`2,072 agg tok/s`** @ `C=300` (`27.8K` pref) | Max headroom (`52 GiB`/GPU free) |
| **`3 × 1M` DFlash2 Peak Latency** | `--max-ctx 1048576 --max-slots 1 --fp8-kv` | `--routing sticky --spillover-slots 1` | `~44 GiB` | `3.1M` tokens (3 × 1M) | **`464.1` code / `333.2` 4-cat** (`533` agg) | 1–3 interactive human sessions at 1M ctx |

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
| **Blackfold `DP=3` (`48 × 32K` BF16 KV)** | **48** | `385.4` | **`680.0`** (`53 ms`) | **`1,377.0`** (`232 ms`) | **`1,972.3`** (`465 ms`) | **`2,024.9`** (`4.01 s`) / **`2,072.0`** (`6.84 s`) | **`10,149 tok/s`** |
| **Blackfold `DP=3` (`48 × 256K` FP8 KV)** | **48** | — | — | — | **`1,941.3`** (`479 ms`) | **`1,918.4`** (`4.00 s`) / **`2,030.1`** (`6.72 s`) | **`10,296 tok/s`** |
| **Blackfold `DP=3` (`12 × 1M` FP8 KV)** | **12** | — | — | `954.9` (`C=12`, `121 ms`) | **`966.2`** (`1.63 s`) | — | `4,925 tok/s` |

- **`C=24` BF16 & `C=12` FP8-KV (1M engine) Batched Coherence Audits:** **`24/24`** & **`12/12 PASSED`** (`0` cross-slot bleed, `44,624/44,624` CUDA kernel checks passing including bit-identical multi-slot FP8 KV decode).
- **`C=300` Reliability (`48 × 256K` FP8 KV):** `1,148/1,148` router-completed, **`0` failed**, balanced `384 / 380 / 384`, `2,030 agg tok/s` in `16.41 s` (`47.5 tok/s` per agent).

### 2b. Extreme Concurrency Stress Sweep (`C=500` → `C=2,000` Simultaneous Agents, `48 × 256K` FP8 KV, `--max-queued 2048`)

| Concurrency (`DP=3`) | Workload (`64` max tok) | Router Completed / Failed | Wall Time | **Agg Decode** | Per-Agent | **Prefill Agg** | `p50` / `p99` TTFT |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`C=500`** | Saturate (`500` reqs) | `500 / 0` | `18.18 s` | **`1,668.2 tok/s`** | `38.2 tok/s` | `15,543 tok/s` | `16.7 s` / `17.5 s` |
| **`C=500`** | Agentic `2K` prompt (`500` reqs) | `500 / 0` | `38.46 s` | **`819.4 tok/s`** | `18.4 tok/s` | **`27,259 tok/s`** | `18.6 s` / `36.4 s` |
| **`C=1,000`** | Saturate (`3,000` reqs, 3 turns) | **`3,000 / 0`** | `108.96 s` | **`1,668.4 tok/s`** | `36.3 tok/s` | `15,556 tok/s` | `34.2 s` / `35.2 s` |
| **`C=1,000`** | Agentic `2K` prompt (`1,000` reqs) | **`1,000 / 0`** | `78.39 s` | **`792.8 tok/s`** | `18.3 tok/s` | **`26,140 tok/s`** | `37.8 s` / `75.6 s` |
| **`C=2,000`** | Saturate (`6,000` reqs, 3 turns) | **`6,000 / 0`** | `223.25 s` | **`1,621.4 tok/s`** | `35.2 tok/s` | `15,176 tok/s` | `72.1 s` / `73.0 s` |

- **10,000 consecutive requests across `C=1,000` + `C=2,000`:** **`10,000 / 10,000` router-completed (`0` failures)**, balanced `3,335 / 3,330 / 3,335` across GPUs 0, 1, 2.
- **OS tuning for `C >= 500`:** pass `--max-queued 2048` to `blackfold-worker` (`MAX_QUEUED=2048` in `start.sh`). On Linux, raise `LimitNOFILE=65536` and `net.core.somaxconn=4096`. On FreeBSD Linuxulator, also set `kern.ipc.soacceptqueue=4096`, `compat.linux.default_openfiles=65536`, and `kern.threads.max_threads_per_proc=8192`.

### 3. Live Long-Context Needle-in-a-Haystack Sweep (`12 × 1M` FP8 KV Cluster, `85.5 GiB` VRAM/GPU)

Verified live through `blackfold-router` with a unique override passcode buried at 50% context depth:

| Context Depth | Exact Prompt Tokens | Prefill Wall (TTFT) | **Prefill Speed (1 GPU)** | **Decode Speed @ Depth** | 50%-Depth Needle Recall |
|---|---:|---:|---:|---:|---|
| **152K** | `152,608` | `6.98 s` | **`21,865 tok/s`** | **`78.9 tok/s`** | **PASS (`ORBIT-7429`)** |
| **397K** | `396,608` | `19.38 s` | **`20,460 tok/s`** | **`71.9 tok/s`** | **PASS (`QUASAR-9183`)** |
| **793K** | `793,108` | `42.66 s` | **`18,593 tok/s`** | **`61.6 tok/s`** | **PASS (`NEBULA-3851`)** |
| **1.03M** | **`1,027,945`** | **`59.66 s`** | **`17,229 tok/s`** | **`56.9 tok/s`** | **PASS (`TITAN-6047`)** |

### 4. Multi-Turn Agentic Coding Sweep (`2,048`-token prompt, `64` max tokens, 2 turns, `2 s` tool pause)

| Concurrency (`DP=3`) | Blackfold `slots=1` | **`48 × 32K` BF16 KV** | **`48 × 256K` FP8 KV** | Wall Time | `p50` / `p99` TTFT | Prefill Agg |
|---:|---:|---:|---:|---:|---:|---:|
| **`C=30`** (60 turns) | `157.3 agg` (`7.97 s`) | **`510.5 agg`** (`40.9`/ag) | — | `7.06 s` (vs `21.79 s`) | `780 ms` / `1.61 s` | `17,980 tok/s` |
| **`C=100`** (200 turns) | `160.6 agg` (`33.85 s`) | **`784.8 agg`** (`19.8`/ag) | **`766.5 agg`** (`19.4`/ag) | `15.7–16.0 s` (vs `74.6 s`) | `2.15–2.23 s` / `7.06 s` | **`26,896–27,473 tok/s`** |
| **`C=200`** (400 turns) | `159.3 agg` (`71.47 s`) | **`791.1 agg`** (`18.6`/ag) | **`779.2 agg`** (`18.5`/ag) | `30.9–32.1 s` (vs `152.8 s`) | `9.64–9.96 s` / `15.1 s` | **`26,750–27,769 tok/s`** |

---

## Quick Start

```bash
# 1. Build CUDA 13 sm_120a binaries (add --skip-download if weights are already staged):
./recipes/qwen4-35b-a3b/rtx-pro-6000-blackwell/install.sh --models-dir /data/models

# 2. Start DP=3 48 x 256K FP8-KV cluster (12.6M live tokens, 2,030 agg tok/s @ C=300):
GPUS=0,1,2 \
MAX_CTX=262144 \
MAX_SLOTS=16 \
MODEL_DIR=/data/models/Qwen4-35B-A3B-BLACKFOLDX \
DRAFTER_DIR=/data/models/RadixArk--Qwen4-35B-A3B-Dflash2 \
ROUTER_PORT=8210 \
./recipes/qwen4-35b-a3b/rtx-pro-6000-blackwell/start.sh

# 3. Or start DP=3 12 x 1M full-1M-context cluster (12.6M live tokens, 17.2K pf / 56.9 dec @ 1.03M):
GPUS=0,1,2 MAX_CTX=1048576 MAX_SLOTS=4 \
MODEL_DIR=/data/models/Qwen4-35B-A3B-BLACKFOLDX \
DRAFTER_DIR=/data/models/RadixArk--Qwen4-35B-A3B-Dflash2 \
./recipes/qwen4-35b-a3b/rtx-pro-6000-blackwell/start.sh

# 4. Or start peak single-stream DFlash2 mode (464 tok/s code, 1M ctx):
GPUS=0,1,2 MAX_CTX=1048576 MAX_SLOTS=1 ROUTING=sticky SPILLOVER_SLOTS=1 \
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
