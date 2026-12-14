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

## Verified Benchmark (`dgx3 + dgx4`, BEFORE TensorFold v0.6.0 vs AFTER BLACKFOLDX)

| Metric | TensorFold v0.6.0 + DFlash2 (`1M` ctx) | BLACKFOLDX + Q4 DFlash2 (`2M` ctx) |
|---|---|---|
| Max Context | `1,048,576` (`1M`) | **`2,097,152` (`2M`, 2×)** |
| UMA Memory Used (`dgx3 / dgx4`) | `111 / 109 GiB` of `121 GiB` | **`108 / 107 GiB` of `121 GiB`** |
| 4-Cat Greedy Mean (`Code/Math/Prose/Struct`) | `67.11 tok/s` (`64.3 / 78.1 / 44.9 / 81.2`) | `44.77 tok/s` (`53.3 / 46.8 / 29.7 / 49.4`) |
| Short TTFT | `148–169 ms` | `178–248 ms` |
| Thinking-ON Split (`19 * 23`) | PASS (`437`) | **PASS (`437`, `46.4 tok/s`, clean `reasoning_content` split)** |
| 50%-Depth Needle (`ORION-8841`) @ `11.3K` | PASS (`4.14 s`, `2,733 pf tok/s`) | **PASS (`17.33 s`, `650 pf tok/s`)** |
| 50%-Depth Needle (`ORION-8841`) @ `45.1K` | PASS (`15.55 s`, `2,904 pf tok/s`) | **PASS (`67.54 s`, `666 pf tok/s`)** |
| 50%-Depth Needle (`ORION-8841`) @ `100K` | — | **PASS (`166.21 s`, `602 pf tok/s`, `100,075` tok)** |
| Bit-Exactness (`DFlash2 + CUDA Graphs` vs Eager Target-Only) | — | **100% character-for-character identical** |

## Known Optimization Headroom (Next Pass)
- **Decode (`44.8 -> ~68–75+ tok/s`):** Pack the `7.9 GB/rank` BF16 dense linears (`KDA proj/o_proj`, `MLA proj/q_b/o_proj`, shared expert, `lm_head`) to Q8/FP8 (saves `~17 ms/round` + `~4 GiB/node` UMA, enabling `3M` ctx) and CUDA-graph `DFlash2` (`~3–5 ms/round`).
- **Prefill (`666 -> ~2,500+ tok/s`):** Overlap pieced RoCEv2 AllGather with `o_proj`/`down_proj` GEMMs and split-prefill reduce.

## Quick Launch
See [`start.sh`](start.sh) — run with `RANK=0` on master (`10.100.1.3`) and `RANK=1` on follower (`10.100.1.4`), then start `blackfold-router` on Rank 0 with `--chat-template glm5`.
