# `Qwen4-35B-A3B-BLACKFOLDX` on FreeBSD 16 + 3× NVIDIA RTX PRO 6000 Blackwell Max-Q (`sm_120a`)

Single-GPU (`DP=1`), Dual-GPU (`DP=2`), and Triple-GPU (`DP=3`) deployment recipe for **Qwen4-35B-A3B** on **FreeBSD 16** with **3× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition** (`sm_120a`, 188 SMs, 96 GiB GDDR7 @ 1,792 GB/s each = 288 GiB VRAM, capped at 300 W/card).

---

## Hybrid FreeBSD Architecture

Because NVIDIA ships no native FreeBSD `nvcc` or `libcuda.so`, `blackfold.cpp` runs cleanly in a hybrid architecture:

1. **100% Native FreeBSD 16 ELFs (`clang++ -std=c++20 -O3`)**:
   - `blackfold-router` compiles natively on FreeBSD 16 with **zero code changes and zero warnings** (`-Wall -Wextra -Wpedantic`), serving OpenAI `/v1/chat/completions`, `/v1/models`, `/tokenize`, `/health`, `/metrics`, **plus native Anthropic `POST /v1/messages` & `/v1/messages/count_tokens`**.
   - `blackfold-convert-ple` (`tools/convert_ple_nvfp4.cpp`) compiles natively on FreeBSD/Linux/macOS with **zero Python/PyTorch/FlashInfer dependencies**, converting all 128 FP8 PLE shards (`20.48 GB` / `19.07 GiB` → `11.52 GB` / `10.73 GiB`) in **16.6 s** (`cosine_sim=0.995543`).
2. **Linux x86_64 SM120a CUDA 13.0.48 ELFs under FreeBSD Linuxulator**:
   - `blackfold-worker` and `blackfold-qwen4-cli` execute on FreeBSD's native `nvidia.ko` (595.104.02) via Linux glibc 2.43 loader + `LD_PRELOAD=/data/opt/dummy-uvm.so` (set strictly inside the Linux exec wrapper, never exported to FreeBSD shell tools).
   - **Zero `cudaMallocManaged`/UVM calls** in `blackfold.cpp` — every kernel runs natively on `sm_120a` over PCIe Gen5!

### Build Notes (CUDA 13.0.48 + Ubuntu 26.04 / glibc 2.43)
- If compiling the Linux x86_64 CUDA worker on Ubuntu 26.04 (glibc 2.43), add `noexcept(true)` to the two `rsqrt`/`rsqrtf` declarations in `<cuda-13.0>/include/crt/math_functions.h` (lines 629 & 653) to match glibc 2.43's C23 `<bits/mathcalls.h>`.
- Build native FreeBSD router + PLE converter directly on FreeBSD:
  ```sh
  cmake -S . -B build-freebsd -DCMAKE_BUILD_TYPE=Release -DBLACKFOLD_ENABLE_CUDA=OFF
  cmake --build build-freebsd --target blackfold-router blackfold-convert-ple -j
  ```

---

## Verified Hardware Tests (`sm_120`, FreeBSD 16, Driver 595.104.02)

All **45,237 / 45,237** SM120a CUDA kernel checks + C++ unit tests PASS (0 failures):
- `blackfold_qwen4_kernels_test`: **516 / 516 PASS**
- `blackfold_dflash2_kernels_test`: **PASS**
- `blackfold_qwen4_prefill_mxf4_test`: **44,613 / 44,613 PASS** (Dense GEMM `[2048×2048→8192]` = **435.0 TFLOP/s**, 40L MoE `rows=2048` = **22.2 ms**)
- `blackfold_qwen4_qsa_tc_test`: **108 / 108 PASS** (Flash-QSA TC Sparse `pos0=4096 rows=2048 BF16` = **12.13×** speedup, 10L = **16.5 ms**)
- `blackfold_session_pool_test`, `blackfold_dual_sam_snapshot_test`, `blackfold_anthropic_api_test`: **ALL PASS**

---

## Measured Results (`HEAD 20f6fa4`, 3× RTX PRO 6000 Max-Q @ 300 W/card Cap)

Model: `Qwen4-35B-A3B-NVFP4` (converted with `blackfold-convert-ple`, `31.07 GiB` device weights incl. 27L BF16 ViT) + `RadixArk/Qwen4-35B-A3B-Dflash2` (`754 MiB`), `--w4a16-dense --draft-block 8 --max-ctx 32768 --prefill-chunk 2048`.
Warm ZFS ARC load: **1.99–2.01 s** (1 GPU), **3.35–3.77 s** (3 GPUs simultaneously ≈ **25 GiB/s** aggregate H2D DMA).

### 1. Single-Stream & Feature Benchmarks (`DP=1`, `--max-slots 1`, DFlash2 + Dual-SAM v2)

| Benchmark | Tokens | TTFT | Decode / Throughput | vs DGX Spark GB10 |
|---|---:|---:|---:|---:|
| **CLI Direct Dijkstra Code** (`draft-block 8` vs `0`) | 256 | **20.5 ms** | **428.96 tok/s** (`avg_accept=4.322`, bit-exact to `161.06 tok/s` plain) | **1.89×** (`227.1`) |
| **Live HTTP 4-Category** (`code`/`math`/`prose`/`struct`) | 256/cat | **27.9 ms** | **348.7 tok/s** harmonic / **373.0** arith (`481.9` JSON, `388.2` math, `384.8` code, `237.1` prose) | **2.54–2.71×** (`137.5`) |
| **Live HTTP Dijkstra Code `c=1`** | 256 | **20.4 ms** | **456.31 tok/s** decode | **2.01×** |
| **Dual-SAM v2 Verbatim C++ Edit (Live HTTP/SSE)** | 384 | **83.8 ms** | **1,363.22 tok/s** decode (**1,052.64 tok/s** e2e) | **3.37×** (`405.1`) |
| **Cold 8.6K Prefill (`mxf4nvf4` + Flash-QSA TC + WY GDN)** | 8,572 | **773.3 ms** | **11,085.5 tok/s** prefill | **8.06×** (`1,376`) |
| **Multimodal Vision (`240×120` PNG, 27L BF16 ViT + 3D mRoPE)** | 12 | **105–117 ms** | **0.137 s** total | **4.5×** (`0.62 s`) |
| **Native FreeBSD Anthropic `POST /v1/messages` (`T=0.6`, SSE)** | 22 | **23.0 ms** | `163.9 ms` total | **3.85×** TTFT (`88.5 ms`) |

### 2. Weak-Scaling `DP=1` vs `DP=2` vs `DP=3` (Live HTTP/SSE via Native FreeBSD Router)

> Power/temp figures are short-burst readings (`0.6–2.5 s` runs), not thermal steady state. TTFT reports `median / max` across `n = c` requests.

#### Speculative Low-Latency (`--max-slots 1`, DFlash2 + Dual-SAM)

| Mode | `c` | Tokens | Wall | Aggregate tok/s | Mean Stream Decode | TTFT med / max | Burst 3-GPU Power |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DP=1` | 1 | 256 | 0.59 s | **432.4** | **456.3 tok/s** | 20.4 / 20.4 ms | 173.8 W |
| `DP=1` | 3 | 768 | 2.348 s | 327.1 | 349.1 tok/s | 886.9 / 1,788.0 ms | 240.5 W |
| `DP=2` | 2 | 512 | 0.904 s | **566.4** | 373.6 tok/s | 23.3 / 26.0 ms | 304.4 W |
| `DP=2` | 6 | 1,536 | 2.429 s | **632.3** (`1.93×`) | 350.7 tok/s | 757.3 / 1,732.7 ms | 447.6 W |
| `DP=3` | 3 | 768 | 0.902 s | **851.8** | 349.1 tok/s | **20.7 / 21.0 ms** | 469.5 W |
| `DP=3` | 6 | 1,536 | 1.785 s | 860.5 | 349.7 tok/s | 310.5 / 926.3 ms | 648.1 W |
| `DP=3` | 9 | 2,304 | 2.529 s | **911.2** (`2.79×`) | 359.6 tok/s | 879.2 / 1,628.4 ms | **649.9 W** |

#### High-Concurrency Swarm (`--max-slots 4`, `SessionPool` Continuous Batching)

| Mode | `c` | Tokens | Wall | Aggregate tok/s | Mean Stream Decode | TTFT med / max | Burst 3-GPU Power |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DP=1` | 3 | 768 | 2.005 s | **383.1** (`1.00×`) | 131.4 tok/s | 52.4 / 78.2 ms | 239.1 W |
| `DP=2` | 6 | 1,536 | 2.001 s | **767.6** (`2.00×`) | 132.1 tok/s | 53.1 / 82.2 ms | 424.2 W |
| `DP=3` | 3 | 768 | 1.666 s | 460.9 | 157.2 tok/s | 23.4 / 27.4 ms | 571.5 W |
| `DP=3` | 6 | 1,536 | 1.871 s | 821.1 | 141.1 tok/s | 39.8 / 58.7 ms | 621.8 W |
| `DP=3` | 9 | 2,304 | 2.016 s | **1,142.8** (`2.98×`) | 131.9 tok/s | **51.7 / 87.3 ms** | **664.9 W** |
| `DP=3` | 12 | 2,813 *(2 early EOS)* | 2.184 s | **1,288.0** | 126.0 tok/s | 136.4 / 191.1 ms | — |

---

## Upstream Findings & Open Improvement

1. **`SessionPool` `batch == 1` DFlash2 bypass (open optimization):** When `--max-slots > 1`, `SessionPool` dispatches `decode_batch()` without DFlash2/Dual-SAM even when only 1 slot is active, reducing `c=1` decode from **456 tok/s → 157 tok/s**. Adding a `batch == 1` speculative fast-path inside `SessionPool` (seamless switch back to `decode_batch` when a 2nd slot arrives) will give both `456+ tok/s` solo latency and `1,288+ tok/s` `c=12` swarm throughput from a single launch configuration.
2. **Multi-GPU device selection (fixed in this tree):** Replaced hardcoded `cudaSetDevice(0)` in `Qwen4Engine` and `ParallelUploader` with `--device N` / `BLACKFOLD_DEVICE` + per-thread `ensure_device()`.
3. **Zero-dependency PLE converter (added in `tools/convert_ple_nvfp4.cpp`):** Eliminates the PyTorch/FlashInfer requirement for converting FP8 PLE shards to NVFP4 (`blackfold-convert-ple`).
