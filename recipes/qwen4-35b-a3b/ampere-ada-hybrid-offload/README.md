# Qwen4-35B-A3B on NVIDIA Ampere (`sm_86`) & Ada (`sm_89`) with Hybrid MoE + PLE Offload

Run **`Qwen4-35B-A3B-BLACKFOLDX`** (NVFP4 experts + NVFP4 PLE + optional 27L BF16 Vision + DFlash2 speculative decoding) on **6 GB–24 GB Ampere (`sm_86`) and Ada Lovelace (`sm_89`) GPUs** — including RTX 3050 6 GB, RTX A4500 20 GB, RTX 3090 24 GB, RTX 4500 Ada 24 GB, and RTX 4090 24 GB — on Linux x86_64 or FreeBSD 16 Linuxulator (`dummy-uvm.so`).

---

## Architecture: Auto-Sized Hybrid VRAM + GPU-Mapped Pinned Host RAM

Standard `Qwen4-35B-A3B-BLACKFOLDX` weighs **`30.62 GiB`** (`10.73 GiB` 128-shard NVFP4 PLE N-gram table + `~18.1 GiB` 40-layer NVFP4 MoE experts + `~1.8–2.2 GiB` dense/GDN/QSA/embeddings + `~0.9 GiB` 27L BF16 Vision).

On GPUs with `< 36 GiB` VRAM, `blackfold.cpp` automatically splits weights across VRAM and GPU-mapped pinned host RAM (`cudaHostAlloc(..., cudaHostAllocMapped | cudaHostAllocPortable)`) with **zero kernel changes** and **full CUDA Graph compatibility**:

1. **PLE N-gram Table (`10.73 GiB`, `--zero-copy-ple`, auto-enabled `< 36 GiB` VRAM):** Placed in mapped pinned host RAM. Because PLE reads only a single 64-byte row per token, PCIe latency overhead is negligible while immediately saving **10.73 GiB VRAM**.
2. **MoE Experts (`~18.1 GiB` across 40 layers, `--moe-gpu-layers N`, default `-1` auto-fit):** Keeps as many MoE layers in VRAM as fit within free VRAM (minus KV/workspace headroom) and places remaining layers in mapped pinned host RAM. Because only `top_k = 8` of `256` experts (`3.1%`) activate per token, the GPU fetches only active expert tiles over PCIe on demand.
3. **Optional Vision Skip (`--no-vision`):** Omits the 27-layer BF16 ViT encoder (`~0.9 GiB` VRAM) on 6–8 GB cards when text-only serving is desired.
4. **SM86 / SM89 Execution Path:** Automatically disables Hopper/Blackwell-only features (`PDL`, thread-block clusters, `mxf4nvf4` W4A4 prefill) at compile time and runtime while retaining native `mma.sync.aligned.m16n8k16` BF16/FP16 Tensor Core GEMV/GEMM and Flash-QSA Tensor Core attention.

---

## Build (`sm_86;sm_89` or Unified Multi-Arch)

Requires CUDA Toolkit 13.0+ (`nvcc`) and CMake 3.24+:

```sh
cmake -S . -B build-sm86 \
    -DCMAKE_BUILD_TYPE=Release \
    -DBLACKFOLD_ENABLE_CUDA=ON \
    -DBLACKFOLD_QWEN4_ONLY=ON \
    -DBLACKFOLD_CUDA_ARCHS="86;89;120a"

cmake --build build-sm86 --target \
    blackfold-doctor \
    blackfold-qwen4-cli \
    blackfold_qwen4_kernels_test \
    blackfold_qwen4_qsa_tc_test \
    blackfold_dflash2_kernels_test \
    blackfold_kv_quant_hadamard_test \
    -j$(nproc)
```

*(Omit `-DBLACKFOLD_QWEN4_ONLY=ON` for full multi-model builds including `blackfold-worker`.)*

---

## Quick Start

```sh
# 20–24 GB GPU (e.g. RTX A4500 20 GB / RTX 4500 Ada 24 GB) — auto-fits ~30–35/40 MoE layers in VRAM
MODEL_DIR=/path/to/Qwen4-35B-A3B-BLACKFOLDX \
DRAFTER_DIR=/path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
./start.sh

# 6–8 GB GPU (e.g. RTX 3050 6 GB) — text-only, auto-fits ~2–4/40 MoE layers in VRAM
MODEL_DIR=/path/to/Qwen4-35B-A3B-BLACKFOLDX \
EXTRA_ARGS="--no-vision --max-ctx 4096" \
./start.sh
```

Direct CLI invocation examples:

```sh
# Auto-fit VRAM + mapped host RAM (recommended)
./blackfold-qwen4-cli \
    --model /path/to/Qwen4-35B-A3B-BLACKFOLDX \
    --drafter /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
    --draft-block 8 \
    --w4a16-dense \
    --max-ctx 8192 \
    --max-tokens 256

# Explicit MoE layer cap (e.g. force 30/40 MoE layers in VRAM, PLE in mapped host RAM)
./blackfold-qwen4-cli \
    --model /path/to/Qwen4-35B-A3B-BLACKFOLDX \
    --w4a16-dense \
    --zero-copy-ple \
    --moe-gpu-layers 30 \
    --max-ctx 4096 \
    --max-tokens 128
```

---

## Verified Hardware Results

### 1. Hardware CUDA Kernel Suite on NVIDIA GeForce RTX 3050 6 GB (`sm_86`)
*Host: AMD Ryzen 9 7900X (12C/24T), 32 GiB RAM, FreeBSD 16.0-CURRENT Linuxulator (`nvidia-drm` 595.104.02 + `dummy-uvm.so`), CUDA 13.0.48 build / 13.5 runtime, PCIe Gen3 x8 (`ASPM` disabled).*

| Test Binary | Result | Notes |
|---|---|---|
| `blackfold-doctor` | **3 PASS, 0 FAIL** | Auto-tuned `prefill_chunk=512`, `gdn_wave=8`, `prefix_cache=3.9 GiB` |
| `blackfold_qwen4_kernels_test` | **516 / 516 PASS** (0 failures) | BF16, MXFP8, NVFP4, W8A16 GEMV/TC, GDN, QSA, MoE, PLE, batched decode |
| `blackfold_dflash2_kernels_test` | **PASS** | Speculative verify & DFlash2 kernels |
| `blackfold_qwen4_qsa_tc_test` | **108 / 108 PASS** | Flash-QSA Tensor Core **11.86× speedup** (`254.97 ms` → `21.49 ms` @ `pos0=4096, rows=2048`) |
| `blackfold_kv_quant_hadamard_test` | **ALL PASS** | Q4_HAD KV attention + universal EXL3 4bpw quantize/GEMM |
| Mapped pinned RAM probe (`cudaHostAllocMapped`) | **16 / 16 GiB PASS** | Direct GPU kernel reads from 16 GiB pinned host RAM over PCIe Gen3 x8 |

### 2. End-to-End `Qwen4-35B-A3B-BLACKFOLDX` Hybrid VRAM / Host Offload Matrix
*Measured on FreeBSD 16 Linuxulator (`CUDA 13.0.48`, `nvidia-drm` 595.104.02, `--w4a16-dense --max-ctx 4096 --max-tokens 128`, prompt: Python Dijkstra with `heapq`). All offload profiles ran with static CUDA Graphs (`graph=1`).*

| Profile | Flags | VRAM Weights | Mapped Host RAM | State+KV | Load Time | Decode Speed | Output Parity vs Run A |
|---|---|---:|---:|---:|---:|---:|---|
| **Run A** (Full VRAM) | `--moe-gpu-layers 40` | `30.62 GiB` | `0.00 GiB` | `0.15 GiB` | `2.56 s` | **163.43 tok/s** | Baseline (`sha256: 693585ca...`) |
| **Run B** (20 GB Card Profile) | `--zero-copy-ple --moe-gpu-layers 32` | **`16.51 GiB`** | `14.10 GiB` | `0.15 GiB` | `5.37 s` | **114.64 tok/s** | Deterministic (38-tok prefix match; 1-ULP prefill tie-break on docstring) |
| **Run B2** (20 GB + DFlash2) | `--zero-copy-ple --moe-gpu-layers 30 --drafter DFlash2 --draft-block 8` | **`16.12 GiB`** | `14.95 GiB` | `0.16 GiB` | `5.69 s` | **213.97 tok/s** (`avg_accept=5.167`) | **100% BIT-EXACT** (`sha256: 693585ca...`) |
| **Run C** (6 GB Card Profile) | `--zero-copy-ple --moe-gpu-layers 4 --no-vision` | **`3.87 GiB`** | `25.92 GiB` | `0.15 GiB` | `7.54 s` | **56.10 tok/s** *(Gen5 x16 host)* | Valid Python output |
| **Run D** (0 MoE GPU Layers) | `--zero-copy-ple --moe-gpu-layers 0 --no-vision` | **`2.18 GiB`** | `27.60 GiB` | `0.15 GiB` | `7.68 s` | **52.36 tok/s** *(Gen5 x16 host)* | **100% BIT-EXACT** (`sha256: 693585ca...`) |

*(Note: Run C/D decode speeds were measured on a PCIe Gen5 x16 host; on PCIe Gen3 x8 / Gen4 x16 systems, offloaded-layer throughput scales with PCIe bandwidth. For 6 GB GPUs with 32 GiB RAM, `Qwen4-35B-A3B-TableFree` — which removes the `10.73 GiB` PLE table — provides substantial extra RAM headroom.)*

### 3. Reference Comparison: `Qwen4-35B-A3B-TableFree` (`Q3_K_XL`) on RTX 3050 6 GB (`llama.cpp b13017`)
*Same RTX 3050 6 GB (`sm_86`) + Ryzen 9 7900X (12C Zen 4 AVX-512), `wolle-one-checkpoint-Q3_K_XL.gguf` (`14.45 GiB`) + `mmproj-BF16.gguf` (`861 MiB`), `-ngl 99 -ot "\.ffn_.*_exps\.=CPU" -c 16384 -fa on -ctk q8_0 -ctv q8_0 -t 12`.*

- **VRAM**: `4,105 MiB / 6,144 MiB` (`38°C`, `30.5 W / 70 W`)
- **`llama-bench`**: **`19.82 tok/s`** decode (`tg64`) / **`33.46 tok/s`** prefill (`pp256`)
- **Live OpenAI HTTP `/v1/chat/completions`**: **`18.9 tok/s`** decode

---

## Platform Notes (FreeBSD 16 / AM5)

- **AM5 PCIe Stability**: On AMD AM5 motherboards with bus-powered or warm-reset-sensitive PCIe x8/x16 cards (such as RTX 3050 6 GB), force the primary PCIe slot to **Gen3** and disable **PCIe ASPM** in BIOS if the card drops config space (`0xffffffff`) across warm reboots.
- **FreeBSD Linuxulator**: Keep `LD_PRELOAD=/path/to/dummy-uvm.so` scoped strictly inside the Linux exec wrapper (never exported to native FreeBSD shell utilities).

---

## Credits & Upstream Checkpoints

- Base model: `Qwen/Qwen4-35B-A3B` (Apache-2.0)
- TableFree post-training & QAD GGUF reference: `wolledotai/Qwen4-35B-A3B-TableFree` & `wolledotai/Qwen4-35B-A3B-TableFree-GGUF` (Apache-2.0)
- Speculative drafter: `RadixArk/Qwen4-35B-A3B-Dflash2`
