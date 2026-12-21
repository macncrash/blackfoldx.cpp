# Blackfold Recipes

Turnkey, reproducible deployment recipes for serving models with [`blackfold.cpp`](../README.md) across supported accelerators and multi-node data-parallel (`DP=N`) topologies.

Each recipe is self-contained under `recipes/<model>/<platform>/` so it can be maintained cleanly inside this repository — or mirrored out into a standalone repository whenever independent distribution is useful.

## Naming Convention

Served OpenAI model IDs produced by these recipes use the **`-BLACKFOLDX`** suffix (for example, `Qwen4-35B-A3B-BLACKFOLDX`) so Blackfold deployments can coexist alongside reference engines (TensorFold, Basalt, HyperFlare, vLLM, SGLang) behind a shared cluster router without colliding on model IDs. Override with `MODEL_NAME=...` or `--model-name ...` if desired.

## Recipe Index

| Model | Platform / Target | Topology | Served Model ID | Status | Recipe |
|---|---|---|---|---|---|
| `DeepSeek-V4.1-Flash-1017` | NVIDIA DGX Spark (GB10, `sm_121a`, dual-rail 200G RoCEv2) | `TP=2`, `DP=N × TP=2` | `DeepSeek-V4.1-Flash-1017-BLACKFOLDX` | **Verified** | [deepseek-v4.1-flash-1017/dgx-spark-gb10-tp2](deepseek-v4.1-flash-1017/dgx-spark-gb10-tp2/README.md) |
| `Qwen4-35B-A3B` | NVIDIA DGX Spark (GB10, `sm_121a`) | `DP=1`, `DP=2`, `DP=N` | `Qwen4-35B-A3B-BLACKFOLDX` | **Verified** (`mxf4nvf4` prefill, Dual-SAM, `.bfsnap`, FP8 1M KV, OpenAI + Anthropic `/v1/messages`) | [qwen4-35b-a3b/dgx-spark-gb10](qwen4-35b-a3b/dgx-spark-gb10/README.md) |
| `Qwen4-35B-A3B` | NVIDIA RTX PRO 6000 Blackwell (`sm_120a`) | `DP=1` / `DP=2` / `DP=3` | `Qwen4-35B-A3B-BLACKFOLDX` | **Verified** (`12.6M` live FP8-KV pool: **`12 × 1M`** @ `17.2K` pf / `56.9` dec @ `1.03M` HIT; **`48 × 256K`** @ **`2,030 agg tok/s`** @ `C=300`; `464 tok/s` code @ `DP=1`) | [qwen4-35b-a3b/rtx-pro-6000-blackwell](qwen4-35b-a3b/rtx-pro-6000-blackwell/README.md) |
| `Qwen4-35B-A3B` | NVIDIA Ampere (`sm_86`) & Ada (`sm_89`) 6–24 GB | `DP=1` (Hybrid VRAM + Mapped Host RAM) | `Qwen4-35B-A3B-BLACKFOLDX` | **Verified** (`624+` `sm_86` kernel checks PASS on RTX 3050 6 GB; `16.1 GiB` VRAM + DFlash2 @ **`214 tok/s`**, bit-exact to full VRAM) | [qwen4-35b-a3b/ampere-ada-hybrid-offload](qwen4-35b-a3b/ampere-ada-hybrid-offload/README.md) |
| `Qwen4-35B-A3B` | Intel Arc Pro B65 (Battlemage XPU) | `DP=1` | `Qwen4-35B-A3B-BLACKFOLDX` | **Verified** (`40.4 tok/s` SSE / `38.5 tok/s` e2e with NVFP4 PLE; `34.7 tok/s` FP8 PLE, `3.5–5×` vs `llama.cpp` Vulkan, `22.4 GB` VRAM) | [qwen4-35b-a3b/intel-arc-pro-b65](qwen4-35b-a3b/intel-arc-pro-b65/README.md) |

## Platform Checklists & Host Tuning

| Platform | Scope | Status | Guide |
|---|---|---|---|
| NVIDIA DGX Spark (GB10) | UMA OOM hardening, `STA_UNSYNC` clock-latch guard, 8192 KiB NVMe read-ahead, headless + 0.5 GB UEFI display, ConnectX-7 RoCEv2 preflight | **Verified (Offline-Safe)** | [platform/dgx-spark-gb10](platform/dgx-spark-gb10/README.md) |

## Adding a Recipe

Contributions for new models or hardware targets (Blackwell `sm_120a`/`sm_121a`, Intel XPU, etc.) are welcome. Follow this layout:

```text
recipes/
└── <model-slug>/
    └── <platform-slug>/
        ├── README.md        # Architecture, pinned HF snapshots, measured stats, credits & licenses
        ├── install.sh       # Build + optional pinned weight/drafter download (--skip-download for offline)
        ├── start.sh         # One-command start (single-node or multi-node DP=N) + health check
        ├── stop.sh          # Graceful shutdown
        └── systemd/         # Parameterized systemd unit templates (no hardcoded IPs/usernames)
```

### Checklist for Every Recipe

1. **Pin exact upstream snapshots** (HuggingFace repo ID + commit SHA) for every target checkpoint and drafter.
2. **Attribute upstream work & licenses** accurately (model authors, quantizers, drafter authors, kernel/routing prior art).
3. **Include real measured results** (hardware, driver/CUDA version, exact flags, cold/warm load time, single-stream 4-cat tok/s, multi-stream `DP=N` aggregate tok/s, TTFT, and error rate).
4. **Never commit secrets, internal IPs, hostnames, or personal paths** — parameterize via environment variables and CLI flags.
