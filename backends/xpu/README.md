# Blackfold XPU backend (Intel Arc Pro B-series, Battlemage Xe2 / `bmg`)

Opt-in Level Zero + OpenCL C 3.0 backend for **Qwen4-35B-A3B-NVFP4** on a 32 GB Intel Arc Pro B65
(or any Battlemage card). It provides a drop-in `bf::Qwen4Engine` (same header as the CUDA engine),
so `blackfold-qwen4-cli` and `blackfold-worker` run on it unchanged once the build is wired.

| File | Purpose |
|---|---|
| `include/blackfold/xpu_runtime.hpp`, `backends/xpu/ze_runtime.cpp` | `dlopen("libze_loader.so.1")` runtime: `bf::xpu::Device` / `Buffer` / `Module` / `Kernel`, `ocloc` helpers, binary cache |
| `backends/xpu/kernels/qwen4_bmg.cl` | all Qwen4 kernels (GEMV x4 formats, HC, GDN, QSA, PLE, MoE, argmax) |
| `backends/xpu/qwen4_xpu_engine.cpp` | `bf::Qwen4Engine` on the XPU |
| `backends/xpu/xpu_probe.cpp` | `blackfold-xpu-probe`: device info + live GB/s benchmarks + tok/s projection |

No oneAPI / Level Zero headers are needed to **build**: the loader is opened at run time and the
C ABI structs are declared in `ze_runtime.cpp`. Off Linux the runtime compiles to stubs that fail
with a clear message.

## Requirements (run time, Linux)

* Intel compute runtime + Level Zero loader (`libze_loader.so.1`), kernel driver `xe` or `i915`
* `ocloc` (package `intel-ocloc`) on `PATH` for AOT compilation to a native `bmg` binary. Without it
  the backend falls back to SPIR-V (`ocloc -spv_only`, or `clang` + `llvm-spirv`) and lets the
  driver JIT it; startup is slower and a warning is printed.
* Resizable BAR enabled, and enough host RAM to pin the PLE shards (~12 GB)

## Build

The CMake wiring is done by the coordinator (`BLACKFOLD_ENABLE_XPU`); the intended targets are:

```
cmake -S . -B build -DBLACKFOLD_ENABLE_XPU=ON
cmake --build build -j
# -> blackfold-xpu-probe, plus blackfold-qwen4-cli / blackfold-worker linked against the XPU engine
```

Both XPU executables need only `ze_runtime.cpp` (+ `-ldl`); the engine additionally needs the
existing `safetensors.cpp` loader. A standalone probe build without CMake:

```
g++ -std=c++20 -O2 -Wall -Wextra -Iinclude backends/xpu/ze_runtime.cpp backends/xpu/xpu_probe.cpp -ldl -o blackfold-xpu-probe
```

The kernel source is found via `$BLACKFOLD_XPU_KERNELS` (a directory), a compile-time
`-DBLACKFOLD_XPU_KERNEL_DIR="..."`, `./backends/xpu/kernels`, or relative to the executable.

## Run

```
./blackfold-xpu-probe                      # device info, compile, benchmarks, projection
./blackfold-xpu-probe --iters 200 --launch-us 5

./blackfold-qwen4-cli --model /path/to/Qwen4-35B-A3B-NVFP4 --prompt "Hello" --max-tokens 64 --max-ctx 8192
```

Compiled binaries are cached in `/tmp/blackfold-xpu-cache/` keyed on (source, options, device).
Delete the directory after a driver / `ocloc` upgrade.

| Variable | Meaning |
|---|---|
| `BLACKFOLD_XPU_DEVICE=N` | use the N-th Intel GPU (default 0) |
| `BLACKFOLD_XPU_KERNELS=DIR` | directory containing `qwen4_bmg.cl` |
| `BLACKFOLD_XPU_PLE=host\|device\|auto` | PLE shard placement (default `auto`: host USM when VRAM < 40 GiB) |

## Memory placement (32 GB B65)

| Data | Where | Approx. size |
|---|---|---|
| embed_tokens (BF16), lm_head (online W8A16), dense mixers / HC / routers / shared experts (MXFP8 or online W8A16), 40 x 256 NVFP4 experts | device VRAM (`zeMemAllocDevice`) | ~20-24.5 GB |
| 128 PLE n-gram shards (NVFP4) | pinned host USM (`zeMemAllocHost`), read by the GPU over PCIe | ~11.5 GB |
| GDN state + conv tails, PLE tail, QSA KV (BF16) | device VRAM | 61 MB + ~2.3 KB x max_ctx x 10 layers |

The engine prints the exact VRAM / host-USM split at the end of `load()`.

## Kernel / engine notes

* One QSA step is four launches: `q4_qsa_prep` (RMSNorm + partial RoPE + cache append),
  `q4_qsa_score` + `q4_qsa_select` (only once `pos + 1 > budget`), then `q4_qsa_step` (attention + gate).
* GDN: `q4_gdn_step` then `q4_gdn_conv_tail`. PLE: `q4_ple_gather`, key/value GEMVs, `q4_ple_gate`, `q4_ple_mix`, `q4_ple_tail`.
* All submissions go to one in-order immediate command list; decode synchronizes once per token.
* Not implemented on XPU: DFlash2 speculative decoding (a configured drafter is ignored with a warning),
  CUDA-graph-style capture, unique-expert grouping for multi-row MoE (each (row, slot) streams its expert).
* **Status:** this code was written and syntax-checked on a Mac; it has not been run on an Arc card.
  Treat the first run as bring-up: compare the greedy tokens against the CUDA engine before trusting
  numbers, and report any `ocloc` / `zeModuleCreate` diagnostics (printed verbatim).
