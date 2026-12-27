# Blackfold XPU backend (Intel Arc Pro B-series, Battlemage Xe2 / `bmg`)

Opt-in Level Zero + OpenCL C 3.0 backend targeting **Intel Arc Pro B65** (Battlemage Xe2 / `0xe222`,
20 Xe-cores @ 2400 MHz, 32 GiB / 33.56 GB VRAM) and other Battlemage cards. It provides drop-in
`bf::Qwen4Engine` and `bf::Inkling2Engine` implementations behind the standard headers so
`blackfold-qwen4-cli`, `blackfold-inkling2-cli`, and `blackfold-worker` run unchanged under
`-DBLACKFOLD_ENABLE_XPU=ON`.

| File | Purpose |
|---|---|
| `include/blackfold/xpu_runtime.hpp`, `backends/xpu/ze_runtime.cpp` | `dlopen("libze_loader.so.1")` runtime: `bf::xpu::Device` / `Buffer` / `Module` / `Kernel`, Level Zero in-order `CommandList` graph capture/replay, `ocloc` AOT helpers, binary cache |
| `backends/xpu/kernels/qwen4_bmg.cl` | Qwen4-35B-A3B kernels: 2×/4× multi-col/SG W8A16/MXFP8/NVFP4 decode, narrow-N split-K BF16 GEMV, Battlemage Xe2 XMX DPAS prefill (`BM=32, BN=64`) & verify (`BM=8, BN=128`), GPU-driven unique-expert grouped NVFP4 MoE, FP8 E4M3 QSA KV cache, zero-snapshot GDN/PLE verify+commit, 5-layer DFlash2 drafter |
| `backends/xpu/qwen4_xpu_engine.cpp` | `bf::Qwen4Engine` on XPU: W=1 decode graph, DFlash2 speculative decoding (64K lossless W8A16 shortlist, adaptive W=8↔W=4, spec `CommandList` graphs) + Dual-SAM v2 suffix drafting, real top-M=256 sampling |
| `backends/xpu/kernels/inkling2_bmg.cl` | Inkling-2-Mini kernels: Block AttnRes, 3-pass loop messages & rank-64 controller gates, 4-tap static/dynamic sconv, sliding/global L2-clip log-tau GQA with relative bias table + sink + gate, mixed NVFP4 (layers 0–19) + MXFP8 (layers 20–23) 128-expert MoE, Xe2 XMX DPAS BF16 prefill, online W8A16 unembed |
| `backends/xpu/inkling2_xpu_engine.cpp` | `bf::Inkling2Engine` on XPU: 24-layer / 48-visit looped core, Level Zero `CommandList` W=1 decode graph, optional online W8A16 `unembed` |
| `backends/xpu/xpu_probe.cpp` | `blackfold-xpu-probe`: device info + live GB/s & XMX TFLOPS microbenchmarks |

No oneAPI / Level Zero SDK headers are needed to **build**: the loader is opened at run time via
`dlopen("libze_loader.so.1")` and the C ABI structs are declared in `ze_runtime.cpp`.

## Verified Silicon Results (Intel Arc Pro B65, `0xe222`, 20 Xe-cores @ 2400 MHz)

### Microbenchmarks (`blackfold-xpu-probe`, native `ocloc -device bmg`)
- `q4_gemv_w8a16_r1 [248320,2048]` (`lm_head`, 2 cols/SG): **`610.7 GB/s`** (`835.1 µs`, up from `369 GB/s`)
- `q4_gemv_mxfp8_r1 [8192,2048]` (`in_proj_qkv`): **`349.0 GB/s`** (`49.6 µs`, up from `206 GB/s`)
- `q4_moe_nvfp4_r1` (`top_k=8` of 256, pure branchless ALU, 2×/4× cols/SG): **`195.4 GB/s`** (`72.4 µs/layer`)
- `q4_xmx_gemm_bf16 / mxfp8 [256,8192,2048]` (Xe2 XMX DPAS): **`14.68 / 9.07 TFLOPS`** (`585 / 947 µs`)
- `q4_ple_gather` (pinned host USM over PCIe vs VRAM): **`12.9 µs` vs `11.4 µs`** (`+1.5 µs` delta)

### End-to-End Inference (`x3-b65`, Linux 7.0 KVM/bhyve PCIe passthrough)
- **Qwen4-35B-A3B (`Qwen4-35B-A3B-BLACKFOLDX`, W=1 serial, `graph=1`):** **`51.28 tok/s`** decode (up from `40.22 tok/s`), **`649.0 tok/s`** 2K prefill (BF16 KV, `5.36×` speedup) / **`600.8 tok/s`** FP8 E4M3 KV (100% needle recall PASS).
- **Qwen4-35B-A3B + DFlash2 (`spec_graph=1`, 64K shortlist, adaptive W=8↔W=4, Dual-SAM v2):**
  - `[code]`: **`95.16 tok/s`** (`avg_accept=4.846`)
  - `[math]`: **`89.15 tok/s`** (`avg_accept=4.536`)
  - `[struct]`: **`57.34 tok/s`** (`avg_accept=2.646`)
  - `[prose]`: **`44.06 tok/s`** (`avg_accept=1.838`)
  - **4-Category Mean:** **`71.43 tok/s`** (`22.59 GB` VRAM + `11.52 GB` host USM PLE).
- **Inkling-2-Mini (`inkling2_loop`, 24 layers / 48 visits, mixed NVFP4 L0–19 + MXFP8 L20–23, `graph=1`, `q8_unembed=1`):**
  - **`40.52 tok/s`** serial W=1 decode (`40.15 tok/s` code, `40.52 tok/s` math `37*43=1591`, `31.84 tok/s` @ 2K context with bit-exact needle recall `ARC-B65-XMX-7741` & clean EOS).
  - **`19.10 GB / 33.56 GB` VRAM** total (`18.42 GB` weights + `0.52 GB` KV @ `max_ctx=8192` + `0.16 GB` workspace; `14.46 GB` VRAM free), **`2.85 s`** warm load.

## Requirements (run time, Linux)

* Intel compute runtime + Level Zero loader (`libze_loader.so.1`), kernel driver `xe` or `i915`
* `ocloc` (package `intel-ocloc`) on `PATH` for AOT compilation to native `bmg` ISA
* Resizable BAR enabled; ~12 GB host RAM to pin Qwen4 NVFP4 PLE shards (Inkling-2-Mini fits 100% in VRAM)

## Build & Run

```bash
cmake -S . -B build-xpu -G Ninja -DBLACKFOLD_ENABLE_XPU=ON
ninja -C build-xpu blackfold-xpu-probe blackfold-qwen4-cli blackfold-inkling2-cli blackfold-worker

# Hardware microbenchmark
./build-xpu/blackfold-xpu-probe --iters 100

# Qwen4-35B-A3B with DFlash2 speculative decoding
./build-xpu/blackfold-qwen4-cli \
  --model /path/to/Qwen4-35B-A3B-BLACKFOLDX \
  --drafter /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
  --max-ctx 8192 --max-tokens 128 --bench-4cat

# Inkling-2-Mini (100% VRAM resident on 32 GiB B65)
BLACKFOLD_XPU_Q8_UNEMBED=1 ./build-xpu/blackfold-inkling2-cli \
  --model /path/to/Inkling-2-Mini \
  --max-ctx 8192 --max-tokens 128 --prompt "What is 37 * 43?"
```

## Environment Variables

| Variable | Meaning |
|---|---|
| `BLACKFOLD_XPU_DEVICE=N` | Select N-th Intel GPU (default `0`) |
| `BLACKFOLD_XPU_KERNELS=DIR` | Directory containing `qwen4_bmg.cl` and `inkling2_bmg.cl` |
| `BLACKFOLD_XPU_PLE=auto\|host\|mmap\|cpu\|device` | Qwen4 PLE shard placement (default `auto`: pinned host USM when VRAM < 40 GiB) |
| `BLACKFOLD_XPU_FP8_KV=1` | Enable FP8 E4M3 QSA KV cache in Qwen4 (halves KV footprint) |
| `BLACKFOLD_XPU_NO_GRAPH=1` | Disable Level Zero in-order `CommandList` graph replay |
| `BLACKFOLD_XPU_NO_SPEC_GRAPH=1` | Disable DFlash2 spec `CommandList` graphs |
| `BLACKFOLD_XPU_NO_XMX=1` | Disable Xe2 XMX DPAS tiled GEMM |
| `BLACKFOLD_XPU_Q8_UNEMBED=1` | Enable online W8A16 `unembed` in Inkling-2-Mini |
| `BLACKFOLD_XPU_PROFILE_SPEC=1` | Print per-stage DFlash2 verify timing breakdown |
