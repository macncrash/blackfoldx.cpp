# GLM-5.3-Flash-EXL3 (`BLACKFOLDX`, TP=2 on 2× DGX Spark GB10)

Native `blackfold.cpp` CUDA engine for **GLM-5.3-Flash-EXL3** (`Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw`) with adaptive Q4 **DFlash2** speculative decoding (`incoai/GLM-5.3-Flash-DFlash2`), 200 GbE RoCEv2 RDMA AllGather (`rocep1s0f1`), and **2M-token (`2,097,152`)** FP8 MLA KV cache (`6.23 KiB/tok` across all 11 MLA/DSA layers = `12.63 GiB/node` state arena).

## Hardware & Build
- **Nodes:** 2× NVIDIA DGX Spark (GB10, SM121a, 121 GiB UMA per node) connected over 200G RoCEv2 (`rocep1s0f1`)
- **Build flags:**
  ```bash
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=121a
  cmake --build build --target blackfold-worker blackfold-router blackfold-glm5-cli -j8
  ```

## Verified Benchmark (`dgx3 + dgx4`, TensorFold v0.6.0 vs BLACKFOLDX Baseline vs W8A16 + Graphed DFlash2)

| Metric | TensorFold v0.6.0 + DFlash2 (`1M` ctx) | BLACKFOLDX BF16-Dense (`2M` ctx) | **BLACKFOLDX W8A16-Dense + Graphed DFlash2 (`2M` ctx)** |
|---|---|---|---|
| Max Context | `1,048,576` (`1M`) | `2,097,152` (`2M`, 2×) | **`2,097,152` (`2M`, 2×)** |
| UMA Memory Used (`dgx3 / dgx4`) | `111 / 109 GiB` of `121 GiB` | `108 / 107 GiB` (`98.3 GiB` GPU) | **`103 / 102 GiB` (`94.4 GiB` GPU, `-3.75 GiB`/node)** |
| 4-Cat Greedy Mean (`Code/Math/Prose/Struct`) | `67.11 tok/s` (`64.3 / 78.1 / 44.9 / 81.2`) | `44.77 tok/s` (`53.3 / 46.8 / 29.7 / 49.4`) | **`50.61` wall / `55.07` dec** (`46.9/50.3` Code, `63.5/70.7` Math, `35.3/37.1` Prose, `56.8/62.2` Struct) |
| Thinking-ON (`19 * 23`) | PASS (`437`) | PASS (`437`, `46.4 tok/s`) | **PASS (`437`)** |
| 50%-Depth Needle (`ORION-8841`) @ `2K / 8K / 16K` | `2,733 pf tok/s` @ `11.3K` | `650 pf tok/s` @ `11.3K` | **PASS `3/3` (`1,253` @ 2K · `1,442` @ 8K · `1,486 pf tok/s` @ 16K)** |
| 50%-Depth Needle (`ORION-8841`) @ `100K` | — | PASS (`166.21 s`, `602 pf tok/s`, `100,075` tok) | — |

## Implemented & Remaining Optimization Headroom
- **Implemented (`--w8a16-dense`, default ON):** Online per-row INT8 quantization of `7.51 GiB/rank` BF16 dense linears (`-3.75 GiB`/node UMA, `18 GiB` free/node), CUDA-graphed Q4 `DFlash2` draft/ingest with pinned staging, and pieced RoCEv2 AllGather + `hc_post` overlap on `comm_stream`.
- **Next:** Reduce per-round decode overhead (`56–77 ms/round` → `~40–45 ms/round`) via fused EXL3/W8A16 verify kernels and multi-slot `SessionPool` batching.

## Quick Launch
See [`start.sh`](start.sh) — run with `RANK=0` on master (`10.100.1.3`) and `RANK=1` on follower (`10.100.1.4`), then start `blackfold-router` on Rank 0 with `--chat-template glm5`.
