# Qwen4-35B-A3B on Intel Arc Pro B65 (Battlemage Xe2 / Level Zero XPU)

Turnkey Blackfold XPU deployment recipe for serving `Qwen4-35B-A3B` (and `Inkling-2-Mini`) on a single **Intel Arc Pro B65** (`32 GiB` / `33.56 GB` VRAM, Battlemage G31, 20 Xe-cores @ 2400 MHz) via zero-SDK Level Zero (`dlopen("libze_loader.so.1")`) + `ocloc -device bmg` native OpenCL C 3.0 kernels.

## Highlights (Measured on Real Arc Pro B65 Hardware, `x3-b65`)

- **DFlash2 + Dual-SAM v2 Speculative Decode (Recommended):** **`71.43 tok/s`** 4-category mean (**`95.16 tok/s`** code, **`89.15 tok/s`** math, **`57.34 tok/s`** JSON, **`44.06 tok/s`** prose) using 5-layer DFlash2 + 64K lossless W8A16 shortlist + adaptive W=8↔W=4 + Level Zero in-order `CommandList` spec graphs (`9.6 ms` capture) + zero-snapshot GDN/PLE verify/commit.
- **Serial W=1 Decode (`graph=1`, multi-col/SG + branchless ALU):** **`51.28 tok/s`** (up from `40.22 tok/s` initial XPU bring-up, **`4.5×–6.4×` faster** than `llama.cpp` Vulkan `7.98–11.51 tok/s` on the exact same GPU).
- **2K Context Prefill (Battlemage Xe2 XMX DPAS + Grouped NVFP4 MoE):** **`649.0 tok/s`** BF16 KV (**`5.36×`** speedup over `121 tok/s` baseline) and **`600.8 tok/s`** with FP8 E4M3 QSA KV (`BLACKFOLD_XPU_FP8_KV=1`), with 100% bit-exact needle recall.
- **Memory Footprint:** **`22.59 GB / 33.56 GB` VRAM** with DFlash2 loaded (`22.16 GB` core + drafter weights + `0.26 GB` state/KV @ `8K` ctx, `11 GB` VRAM free), plus **`11.52 GB`** pinned host USM for NVFP4 PLE (`+1.5 µs` over PCIe vs VRAM).
- **Bonus — Inkling-2-Mini on the Same B65:** Fits 100% in VRAM (`18.42 GB` weights / `19.10 GB` total @ `8K` ctx), **`40.52 tok/s`** serial W=1 decode across 48 looped visits (`graph=1`, `q8_unembed=1`), **`2.85 s`** warm load, bit-exact 2K needle recall.

## Measured Benchmarks (Intel Arc Pro B65, `0xe222`)

| Configuration | Quantization & Features | Code | Math | Struct | Prose | **Mean** | 2K Prefill | VRAM Used |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `llama.cpp` Vulkan (`llama-b13017`) | `UD-Q4_K_M`, CPU PLE | `7.98` | `11.51` | — | — | `~9.7 tok/s` | TTFT `1.2–2.8 s` | ~22 GB |
| **Blackfold XPU (Initial Bring-up)** | W8A16/MXFP8 + NVFP4 MoE + NVFP4 PLE | `38.6` | `38.3` | `36.7` | `38.3` | `40.2 tok/s` | `121 tok/s` | `22.42 GB` |
| **Blackfold XPU (Phase 1+2, W=1)** | + Branchless ALU, 2×/4× cols/SG, `graph=1`, Xe2 XMX DPAS | — | — | — | — | **`51.28 tok/s`** | **`649.0 tok/s`** (`600.8` FP8 KV) | `21.76 GB` |
| **Blackfold XPU (Phase 3, DFlash2 + Dual-SAM)** | **+ 5-layer DFlash2, 64K shortlist, `spec_graph=1`, W=8↔W=4, XMX `r8` verify, grouped NVFP4 MoE** | **`95.16`** | **`89.15`** | **`57.34`** | **`44.06`** | **`71.43 tok/s`** | **`649.0 tok/s`** | **`22.59 GB`** |
| **Blackfold XPU (`Inkling-2-Mini`, W=1)** | 24L/48-visit looped core, mixed NVFP4+MXFP8, `graph=1`, `q8_unembed=1` | `40.15` | `40.52` | — | — | **`40.3 tok/s`** | `116.3 tok/s` | **`19.10 GB`** |

### Microbenchmarks (`blackfold-xpu-probe`, native `ocloc -device bmg`)
- VRAM copy D2D (512 MiB): **`1,364.7 GB/s`** r+w (`682.3 GB/s` one-way); streaming read: **`1,159.1 GB/s`**
- Kernel launch overhead (in-order immediate command list): **`1.45 µs/launch`**
- `q4_gemv_w8a16_r1 [248320,2048]` (`lm_head`, 2 cols/SG): **`835.1 µs`** (**`610.7 GB/s`**, up from `369 GB/s`)
- `q4_gemv_mxfp8_r1 [8192,2048]` (`in_proj_qkv`): **`49.6 µs`** (**`349.0 GB/s`**, up from `206 GB/s`)
- `q4_moe_nvfp4_r1` (`top_k=8` of 256 experts, pure ALU 2×/4× cols/SG): **`72.4 µs/layer`** (**`195.4 GB/s`**, up from `167 GB/s`)
- `q4_xmx_gemm_bf16 / mxfp8 [256,8192,2048]` (Battlemage Xe2 DPAS): **`585.3 µs` (`14.68 TFLOPS`)** / **`946.8 µs` (`9.07 TFLOPS`)**
- `q4_ple_gather` (pinned host USM over PCIe vs device VRAM): **`12.9 µs`** vs **`11.4 µs`**

### Battlemage Xe2 Kernel Engineering Notes
- **Lossless W8A16/MXFP8 beats `--w4a16-dense` on Xe2:** Scalar OpenCL FP4 bit-unpacking is ALU-limited (`195 GB/s` NVFP4 vs `611 GB/s` INT8 `convert_float8`). Keep dense layers in W8A16/MXFP8 (default).
- **Avoid non-uniform `intel_sub_group_shuffle` LUTs on Xe2:** Non-uniform shuffles scalarize on Xe2 (`213 µs` vs `72 µs` for pure branchless ALU `fp4_to_f`).
- **Two XMX GEMM regimes:** Direct-vload `BM=32, BN=64, BK=32` maximizes prefill (`rows >= 9`: `14.68 TFLOPS` BF16), while SLM-coalesced `BM=8, BN=128, BK=64` (`q4_xmx_r8_*`) eliminates wasted M-padding on W=4/W=8 speculative verify (`lm_head` for 8 rows in `1.11 ms`).
- **Split-K narrow-N GEMV (`n <= 64, k >= 512`):** Essential for `hc.inject [4,8192]`, `g.a/b [32,2048]`, and `sh_egate [1,2048]` (cut `hc` stage from `30.6 ms` → `8.64 ms`).

## Quick Start

### Prerequisites (Linux host or PCIe-passthrough VM)
- `/dev/dri/renderD128` accessible to the service user (`video` / `render` groups)
- Intel Level Zero loader + compute runtime (`libze_loader.so.1`) and `ocloc` (`ocloc ids bmg`)
- No oneAPI / SYCL SDK required at build or runtime

### Build & Run
```bash
# 1. Build XPU binaries
./install.sh

# 2. Start blackfold-worker + OpenAI-compatible blackfold-router
MODEL_DIR=/path/to/Qwen4-35B-A3B-BLACKFOLDX \
DRAFTER_DIR=/path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
ROUTER_PORT=8890 \
./start.sh

# 3. Stop cleanly
./stop.sh
```

### Systemd Deployment
Parameterized unit templates are provided in `systemd/`:
- `systemd/blackfold-b65-worker.service`
- `systemd/blackfold-b65-router.service`
