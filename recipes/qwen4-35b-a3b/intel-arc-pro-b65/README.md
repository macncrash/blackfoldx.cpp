# Qwen4-35B-A3B on Intel Arc Pro B65 (Battlemage Xe2 / Level Zero XPU)

Turnkey Blackfold XPU deployment recipe for serving `Qwen4-35B-A3B` on a single **Intel Arc Pro B65** (`32 GB` / `33.56 GB` VRAM, Battlemage G31, 20 Xe-cores @ 2400 MHz) via zero-SDK Level Zero (`dlopen("libze_loader.so.1")`) + `ocloc -device bmg` native OpenCL C 3.0 kernels.

## Highlights (Measured on Real Arc Pro B65 Hardware)

- **Best configuration:** Lossless **W8A16 / MXFP8 dense** + native **NVFP4 MoE** + **NVFP4 PLE (`Qwen4-35B-A3B-BLACKFOLDX`) in pinned host USM** (`W=1` serial decode) — **do NOT pass `--w4a16-dense` on Battlemage Xe2** (see below).
- **Live HTTP/SSE Decode (NVFP4 PLE, `Qwen4-35B-A3B-BLACKFOLDX`):** **`40.42 tok/s`** SSE decode (`228 ms` TTFT), **`37.5–38.6 tok/s`** end-to-end HTTP across 25/25 coherent requests (128–400 tok outputs + 2K context needle recall), **`30.9 s`** load — **`3.5×–5.0×` faster** than `llama.cpp` Vulkan (`7.98–11.51 tok/s`) on the exact same GPU.
- **4-Category Greedy CLI Mean (FP8 E4M3 PLE, `Qwen4-35B-A3B-NVFP4`):** **`34.69 tok/s`** (`code 34.35`, `math 34.87`, `struct 34.72`, `prose 34.83`) — **`3.0×–4.3×` faster** than `llama.cpp` Vulkan.
- **Memory Footprint:** **`22.42 GB` / `33.56 GB` VRAM** at `max_ctx=32768` (`21.51 GB` core weights + `0.82 GB` GDN/QSA/PLE state, `11.1 GB` VRAM free), plus **`11.52 GB`** pinned host USM for NVFP4 PLE (`20.48 GB` page-cache-warmed `mmap` if using FP8 E4M3 PLE).
- **Zero-penalty PCIe PLE:** Hardware probe measured `13.3 µs` latency for pinned host USM over PCIe vs `13.3 µs` in VRAM (`+0.0 µs/token` penalty for the `1,152 B/token` 16-head gather).

## Measured Benchmarks (Intel Arc Pro B65, `0xe222`)

| Configuration | Quantization | Code | Math | Struct | Prose | **Mean / Live** | Prefill / TTFT | VRAM Used |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `llama.cpp` Vulkan (`llama-b13017`) | `UD-Q4_K_M`, CPU PLE | `7.98` | `11.51` | — | — | `~9.7` | TTFT `1.2–2.8 s` | ~22 GB |
| **Blackfold XPU (`--w4a16-dense`)** | Online NVFP4 dense + NVFP4 MoE + FP8 PLE | `32.78` | `33.62` | `33.25` | `33.22` | `33.22 tok/s` | `51–63 tok/s` | `20.70 GB` |
| **Blackfold XPU (FP8 PLE)** | W8A16/MXFP8 dense + NVFP4 MoE + FP8 PLE (`mmap`) | `34.35` | `34.87` | `34.72` | `34.83` | `34.69 tok/s` | `67–92 tok/s` | `21.75 GB` |
| **Blackfold XPU (Recommended, NVFP4 PLE)** | **W8A16/MXFP8 dense + NVFP4 MoE + NVFP4 PLE (host USM)** | **`38.6–40.4`** | **`38.31`** | **`36.74`** | **`38.31`** | **`38.5 tok/s` e2e (`40.4` SSE)** | **TTFT `228 ms` (`121 tok/s` @ 2K)** | **`22.42 GB` (`32K` ctx)** |

### Microbenchmarks (`blackfold-xpu-probe`, native `ocloc -device bmg`)
- Kernel launch overhead (in-order immediate command list): **`1.49 µs/launch`**
- `q4_gemv_w8a16` `[248320, 2048]` (`lm_head`): **`1,386 µs`** (`368.0 GB/s`)
- `q4_gemv_mxfp8` `[8192, 2048]` (`in_proj_qkv`): **`83.9 µs`** (`206.3 GB/s`)
- `q4_moe_nvfp4` (`top_k=8` of 256 experts): **`84.7 µs/layer`** (`167.2 GB/s`)
- `q4_ple_gather` (pinned host USM vs device VRAM): **`13.3 µs` vs `13.3 µs`** (`4.3 µs` vs `3.5 µs` batched)

### Why Lossless W8A16/MXFP8 Beats `--w4a16-dense` on Battlemage Xe2
Unlike NVIDIA Blackwell GB10 (`273 GB/s`, strictly memory-bandwidth bound with hardware FP4/FP8 converters), Battlemage Xe2 has high GDDR6 bandwidth while scalar OpenCL FP4/FP8 bit-unpacking is ALU-bound (`167 GB/s` on NVFP4 vs `368 GB/s` on INT8 `convert_float8`). Keeping dense layers in **W8A16/MXFP8** (the default without `--w4a16-dense`) is both faster (`34.69` vs `33.22 tok/s`) and higher precision.

## Checkpoint & PLE Placement

Both Qwen4-35B-A3B NVFP4 checkpoint layouts are supported automatically:
1. **NVFP4 PLE (`Qwen4-35B-A3B-BLACKFOLDX`, `~11.5 GB` PLE — Recommended):** Automatically placed in pinned host USM (`zeMemAllocHost`), read directly by GPU `q4_ple_gather` over PCIe with `+0.0 µs` penalty. Fits cleanly in a 32 GiB host/VM with ~18 GiB RAM to spare.
2. **FP8 E4M3 PLE (`~20.48 GB` PLE):** Automatically uses `mmap` + CPU gather with a post-load 4 MiB sequential `read()` page-cache warm (evicting VRAM-uploaded weight files so 100% of PLE stays resident in RAM with zero virtio-9p/disk page faults during decode).

Override placement with `BLACKFOLD_XPU_PLE=auto|host|mmap|cpu|device`.

## Quick Start

### Prerequisites (Linux host or PCIe-passthrough VM)
- `/dev/dri/renderD128` accessible to the service user (`video` / `render` groups)
- Intel Level Zero loader + compute runtime (`libze_loader.so.1`) and `ocloc` (`ocloc ids bmg`)
- No oneAPI / SYCL SDK required at build or runtime

### Build & Run
```bash
# 1. Build XPU binaries (native Linux build or Zig cross-compile)
./install.sh

# 2. Start blackfold-worker + OpenAI-compatible blackfold-router
MODEL_DIR=/path/to/Qwen4-35B-A3B-BLACKFOLDX \
ROUTER_PORT=8890 \
./start.sh

# 3. Stop cleanly
./stop.sh
```

### Systemd Deployment
Parameterized unit templates are provided in `systemd/`:
- `systemd/blackfold-b65-worker.service`
- `systemd/blackfold-b65-router.service`
