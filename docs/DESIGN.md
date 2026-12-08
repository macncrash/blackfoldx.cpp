# Blackfold Architecture & Blackwell Kernel Design

**Target hardware:** NVIDIA Blackwell only — **DGX Spark GB10 / GX10 (`sm_121a`, 128 GB unified LPDDR5X @ 273 GB/s, 2200 MHz)** and **RTX PRO 6000 Blackwell (`sm_120a`, 96 GB GDDR7 @ ~1.8 TB/s)**.
**Initial scope:** `TP=1`, single-user, single-session, **`Qwen4-35B-A3B` + DFlash2**.
**Non-goal:** Multi-architecture portability, Metal/ROCm/Vulkan support, Python runtime, or multi-tenant feature parity.

---

## 1. Exact Qwen4-35B-A3B Anatomy & Memory-Bandwidth Budget

Derived directly from `tensorfold.cpp/zig/src/families/qwen4/fixtures/exlr8-qwen4-35b-headers.json` and `config.zig`:

- **40 layers total:** 30 Gated DeltaNet (`linear_attn`), 10 QSA Indexed Sparse Attention (`self_attn`, every 4th layer: 3, 7, 11, ..., 39), 1 PLE (Per-Layer Embedding N-gram table at layer 1).
- **Dimensions:** `hidden = 2048`, `vocab = 248,320`, `streams = 4` (`wide = 8192`, `hc_lowrank = 256`), `experts = 256`, `top_k = 8`, `moe_intermediate = 512`, `shared_expert_intermediate = 512`.
- **Linear attention (GDN):** `32` value heads × `128 × 128` FP32 state, `conv1d` kernel width `4`, `in_proj_qkv` `[8192, 2048]`, `in_proj_z` `[4096, 2048]`, `out_proj` `[2048, 4096]`.
- **Indexed attention (QSA):** `head_dim = 256`, `2` KV heads, `indexer_head_dim = 128`, `index_qk_proj` `[640, 2048]`, `q_proj` `[8192, 2048]`, `k_proj/v_proj` `[512, 2048]`, `o_proj` `[2048, 4096]`.

### Per-Verify-Round Byte Cost (`W` = verify window tokens, `U` = unique experts/layer)

| Component | Params | BF16 | W8A16 / FP8 | NVFP4 (W4A16) | Blackfold Choice |
|---|---:|---:|---:|---:|---|
| GDN projections (`qkv`, `z`, `out` × 30) | 1.007 B | 2.01 GB | 1.07 GB | 0.57 GB | **W8A16 INT8** (preserve argmax/acceptance) |
| QSA projections (`q,k,v,o,idx` × 10) | 0.286 B | 0.57 GB | 0.30 GB | 0.16 GB | **W8A16 INT8** |
| **HC mix `down`/`up` (80 mixers/token)** | **0.335 B** | **0.67 GB** | **0.36 GB** | 0.19 GB | **W8A16 INT8** (saves 0.31 GB vs BF16!) |
| Shared expert + router + PLE projections | 0.168 B | 0.34 GB | 0.18 GB | 0.10 GB | **W8A16 INT8** |
| LM head (`248,320 × 2048`) | 0.509 B | 1.02 GB | 0.54 GB | 0.29 GB | **W8A16 INT8** (protects greedy tie breaks) |
| Routed experts (`3.15M` / expert / layer) | 3.15M × U | 252 MB × U/40 | 126 MB × U/40 | **70.8 MB / slot** | **NVFP4 W4A16** (~2.8 GB at `U≈40`) |
| GDN state (FP32, 30 layers × 32 × 128²) | — | 63 MB R + 63 MB W | — | — | **126 MB** (replay rollback eliminates 570 MB W!) |
| PLE N-gram lookup (`16 × 128` FP8) | — | ~2 KB/tok | — | — | Latency-bound; zero-copy mapped RAM on GB10 |
| QSA KV cache (`2` KV heads × `256`) | — | 20 KB/tok | 10 KB/tok (INT8) | 5.6 KB/tok | **INT8 or NVFP4 KV** (read only for indexer top-k) |

### Why Basalt Currently Wins (and Where the Remaining Headroom Lives)

On GB10 (`273 GB/s`), a Basalt-style `W=9` verify round (`U≈40` unique experts) moves ~**5.9 GB** → **21.6 ms** at peak bandwidth (~25 ms at 85% efficiency). Committing ~3.7 tokens/round produces **148.7 tok/s** mean (and ~4.7 tokens/round on code → **186.3 tok/s**).

1. **vs TensorFold v1.2.7 FP8+MTP (84.5 tok/s):** ~1.3× from bytes (FP8 experts are 1.78× larger than 4-bit) × ~1.4× from acceptance (DFlash2 ~3.7 tok/round vs MTP ~1.8).
2. **vs HyperFlare v2 NVFP4+DFlash2 (96.4 tok/s):** HyperFlare actually moves *fewer* bytes (~4.8 GB/round) yet trails Basalt by **1.54×** — proving that **host dispatch gaps, verify-path bubbles, and non-overlapped scheduling** are decisive.
3. **On RTX PRO 6000 (~1.8 TB/s):** The same 5.5–5.9 GB takes only **3.1–3.3 ms**, while ~600 un-fused kernel launches at 3–5 µs drain/ramp add **2–3 ms** — meaning launch & bubble overhead is **nearly 50% of total decode latency**.
4. **The `llm.asm` takeaway:** The real transferable win is **zero host round-trip per decode step**, not writing a UEFI Ring-0 OS. On Blackwell we get the same effect cleanly inside Linux using **CUDA Graphs with conditional `WHILE` nodes + PDL (`griddepcontrol`) + mapped pinned token rings**.

---

## 2. How Blackfold Beats Basalt (`>165` Mean / `>200` Code / `<15s` Boot / `>5K` Prefill on GB10)

Target round budget at `W=9`, `U≈40`:
`2.80 GB` (NVFP4 experts) + `1.55 GB` (W8A16 dense/shared) + `0.36 GB` (W8A16 HC) + `0.54 GB` (W8A16 LM head) + `0.13 GB` (GDN state) + `0.25 GB` (DFlash2 draft) ≈ **5.6 GB** → **~22.8 ms at 90% GB10 efficiency** (~44 rounds/s). At 3.8 tok/round → **~167 tok/s mean**; at 5.0 tok/round on code → **~220 tok/s**.

Every piece below is required to hold that margin:

### 2.1 Mixed Quantization Tuned for Acceptance + Bandwidth
- **Routed experts (`256 × 40`):** **NVFP4 (E2M1, block-16 FP8 scales) W4A16**, unpacking into BF16 `mma` using the SM121 register-ring schedule (`tensorfold.cpp/zig/kernels/cuda/nvfp4_experts.cu`, `#if __CUDA_ARCH__ == 1210`).
- **Dense projections, 80 HC mixers, shared expert, LM head:** **W8A16 INT8** (matching SparkModelBench #1's insight: cuts 0.31 GB off HC alone and 0.48 GB off LM head without triggering greedy argmax tie-flips that kill DFlash2 acceptance).
- **KV cache:** **INT8** initially (matching Basalt's 130.6 tok/s @ 159K with 3/3 needle accuracy), with **NVFP4 KV** as a follow-up flag for 5M+ token capacity.

### 2.2 Unique-Expert Grouped Verify + Adaptive Window `W`
- **Unique-expert grouping:** In a `W`-token verify pass, sort/group the `W × 8` `(row, expert_id)` pairs by `expert_id` on-device so each unique expert is streamed from memory **once** and multiplied against all `m ∈ [1..W]` rows routed to it. At `W=9`, this reads **~40 experts instead of 72** (1.8× expert-bandwidth cut).
- **Adaptive `W` controller (on-device):** Track EWMA acceptance length $\bar{\alpha}$ and select the captured graph bucket $W \in \{1, 2, 4, 6, 9, 12, 16\}$ maximizing $\mathbb{E}[\text{accepted}(W)] / T(W)$.
  - Low-acceptance prose drops to `W=4` (`U≈22` → ~16 ms rounds → **125+ tok/s** vs Basalt's 107).
  - High-acceptance code/math/structured text stretches to `W=9..16` (**200+ tok/s**).

### 2.3 Zero-Snapshot GDN Replay Rollback (Saves 0.57 GB / ~2 ms per Round on GB10)
- `tensorfold.cpp`'s `qwen4_gdn_chain` writes a full `63 MB` FP32 `state_out` snapshot for *every* verify row (`9 × 63 MB = 570 MB/round` written to LPDDR5X!).
- **Blackfold fix:** During verify, write only the **final** post-window state (or pre-window checkpoint + tiny per-row `(k, v, g, β)` and conv1d tail). On partial rejection (`accepted < W`), a tiny replay kernel advances the pre-window FP32 state by exactly `accepted` rows. Cuts ~0.57 GB of memory writes per round.

### 2.4 Full-Round CUDA Graph + Conditional `WHILE` + Blackwell PDL
- Capture the entire round — **DFlash2 draft → target verify (`W` rows) → device-side greedy/sampled accept → KV/GDN/PLE commit → write committed tokens to mapped pinned host ring → adaptive `W` selection** — inside a **CUDA Graph with a conditional `WHILE` node** (CUDA 12.4+/13.0 native on Blackwell).
- **Zero `cudaStreamSynchronize` per round:** The CPU ingress/egress thread polls a cache-line-aligned mapped pinned ring buffer (`std::atomic_ref` / acquire-load on tail index) and immediately flushes `u32` token IDs to `bf_transport`. Cancellation sets a single mapped pinned `cancel_flag` that exits the GPU `WHILE` node cleanly at the next round boundary.
- **Blackwell PDL (`griddepcontrol`):** Keep `qwen_pdl::enter()` (`grid_launch` early, `grid_wait` before reading dependent activations) and issue **L2 / `cp.async` weight prefetches** *between* `trigger` and `wait` so the next kernel's weight stream overlaps the previous kernel's epilogue drain.
- **Kernel fusion (target `≤ 250` graph nodes/round):** Fuse HC pre-mix + RMSNorm + MoE router; fuse SiLU×up epilogue into `down_proj` input staging. Essential for **RTX PRO 6000**, where kernel bubbles otherwise match total memory transfer time.

### 2.5 Hardware-Specific PLE Placement
- **GB10 (`sm_121a`, unified LPDDR5X):** `mmap` the pre-packed FP8 PLE N-gram table (~11 GiB) and `cudaHostRegister(..., cudaHostRegisterReadOnly)`. GPU gathers directly inside the CUDA graph with zero host copies.
- **RTX PRO 6000 (`sm_120a`, 96 GB GDDR7):** Keep the 11 GiB PLE table resident in VRAM — plenty of headroom, avoids PCIe stalls.

### 2.6 Cold Boot `< 15 s`
1. **Pre-packed native checkpoint format (`.bfw` / index + flat aligned shards):** Weights are stored on disk in the exact SM120/SM121 tile + scale layout — zero runtime repacking.
2. **AOT SASS fatbins only (`sm_120a`, `sm_121a`):** Zero PTX JIT compilation at startup; `CUDA_MODULE_LOADING=LAZY`.
3. **Parallel `O_DIRECT` / `io_uring` loader** directly into pinned staging / unified memory; PLE table pre-faulted asynchronously in background while dense/expert shards stream.
4. **Minimal graph instantiation:** Only ~6 graph buckets (`W ∈ {1, 2, 4, 6, 9, 12}`), ~50 ms each (~0.3 s total).

### 2.7 Cold Prefill `> 5,000 tok/s`
- Replace serial row-by-row `qwen4_gdn_chain` (only 32 CTAs!) during prefill with **chunked WY Gated DeltaNet** (chunk size `64`, Tensor Core matmuls).
- Run the **QSA top-k indexer in FP8**.
- Use grouped prompt GEMMs (`nvfp4_experts` prompt-rows path + cuBLASLt W8/FP8 dense prefill).

---

## 3. Fork-vs-Fresh Matrix (from `tensorfold.cpp` & `omlxplusplus.rs`)

| Milestone | Reuse / Fork Directly | Write Fresh in `blackfold.cpp` |
|---|---|---|
| **M0** Wire & Router | Rules & failure lessons from `omlxplusplus.rs/docs/transport-redesign-plan.md` | Lean C++20 `bf_transport` (32B header), `blackfold-router`, `blackfold-worker`, loopback microsecond bench |
| **M1** Serial Exact Greedy (`W=1`) | CUDA kernels from `tensorfold.cpp/zig/kernels/cuda/`: `nvfp4_experts.cu` (SM121 Register Ring), `qwen4_gdn.cu`, `qwen4_hc.cu`, `qwen4_ple.cu`, `qwen4_moe_route.cuh`, `flashnext_qsa_tile.cuh`, `qwen35_argmax.cuh` | Pre-packed `.bfw` converter & parallel loader, static device arena, C++20 Qwen4 layer driver, fast multi-row W8A16/W4A16 ring GEMV (replacing naive `qwen4_projection.cu`, kept only as bit-oracle) |
| **M2** CUDA Graph + PDL | `qwen_pdl.cuh` (`griddepcontrol` primitives) | Graph builder + conditional `WHILE` loop, mapped pinned token ring, PDL weight-prefetch prologues, fused HC/norm/router kernels |
| **M3** DFlash2 Verify Window | State machine & acceptance contracts from `zig/src/families/dflash/{round_gpu,selector,catchup,caches}.zig` & `glm_dflash.cu` | Unique-expert grouped verify, GDN replay rollback, on-device accept/commit, adaptive-`W` controller |
| **M4** Fast Prefill & Scale | `sparkwire` ConnectX-7 RoCEv2 topology notes | Chunked WY GDN prefill, FP8 QSA indexer, 2-node sticky hash routing, NCCL/UCX RoCEv2 `TP=2` collective |

---

## 4. Non-Negotiable Exactness Contract & Qwen4 Traps

1. **Batch invariance (`M=W` == `M=1`):** Verify with `W` rows must match serial `M=1` decoding bit-for-bit. Never change tile sizes or split-K partitioning based on `M`; preserve the `nvfp4_experts.cu` per-16-element MMA-from-zero + FMA accumulation order.
2. **GDN FP32 recurrence:** No FMA contraction (`-fmad=false` on GDN recurrence kernels); preserve exact `bf()` rounding points and warp-reduction order. Chunked WY prefill is *not* bit-identical to serial recurrence — test decode-after-prefill parity against the chunked prefill reference, and verify `W>1` vs `W=1` bit-exactness over 10K-token fuzz suites.
3. **Hyper-Connections (HC):** Preserve exact `tf_exp` (not `__expf`), `round_mid`, `__fdiv_rn`, and 4-stream summation order.
4. **PLE dilated conv tail:** Maintain `(TAPS - 1) * DIL` rows per stream and roll back the tail cleanly on partial verify acceptance; handle `ple_eos` boundaries separately.
5. **QSA top-k ties:** Deterministic tie-breaking by lowest token index; reference must use the same indexer dtype.
6. **DFlash2 acceptance:** Always compare against target's own argmax (ties → lowest token ID), never draft probabilities. Commit KV, GDN state, PLE tail, and DFlash2 cache atomically for the exact accepted prefix.

### First-Week Empirical Checks (Before Locking Final Numbers)
Before committing to final tuning constants, measure three real numbers on `dgx9` (GB10):
1. Actual unique expert count `U(W)` on held-out code vs prose vs thinking traces for `W ∈ {2, 4, 6, 9, 12, 16}`.
2. Achieved LPDDR5X sustained bandwidth efficiency (%) of the SM121 register-ring NVFP4 kernel and W8A16 GEMV on GB10.
3. Latency of `cudaHostRegister(ReadOnly)` PLE random gather vs unified-memory `cudaMallocManaged` on GB10 Linux kernel.

---

## 5. Addendum: Analysis of `PicoNVIDIA/qwen4-35b-dgx-spark-sglang` (265.8 tok/s Code / 193.0 Single-Stream / 168.02 Suite Mean)

Analysis of the PicoNVIDIA SGLang recipe confirms **both** why it hits the highest single-GB10 numbers seen to date and which optimizations transfer directly into Blackfold's C++20/CUDA engine:

1. **Model/weight optimization (~half of the gain): Curriculum `top-8 → top-4` KL-QAT + full-415-layer `W4A16_NVFP4` (`piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark`, 40.7 GB):**
   - Cuts active routed MoE bytes by **50%** (`top_k = 4` instead of `8`) and shrinks all dense/GDN/QSA/HC/`lm_head` projections to NVFP4 while beating BF16 quality (`389/400` `arith` vs `272/400` BF16).
   - **Blackfold design rule:** Parameterize `top_k` and per-layer weight quantization (`MXFP8` / `W8A16` / `NVFP4` / `BF16`) from checkpoint config/headers so Blackfold runs **both** standard `Qwen4-35B-A3B-NVFP4` (`top_k=8`, `MXFP8` dense + `NVFP4` experts as present on `dgx9`) **and** `piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark` (`top_k=4`, full `W4A16_NVFP4`) on the exact same engine.
2. **Pure runtime optimizations adopted directly into Blackfold (apply to BOTH `top-8` and `top-4`):**
   - **64K lossless draft `lm_head` shortlist (+12.6 tok/s on `t0/off`):** Restricts *only* the DFlash2 draft `lm_head` + top-k to a 65,536-row W4A16 shortlist (3.8× smaller GEMM, 99.47% coverage) while keeping full-248K target verification **100% lossless**.
   - **GB10 Grace P-core pinning (`CPUs 5-9, 15-19`):** Pin worker/graph host threads to the 10 Cortex-X925 3.9 GHz P-cores (`pthread_setaffinity_np`) to eliminate Cortex-A725 E-core dispatch jitter.
   - **Lossless BF16 KV default for single-stream:** SGLang measured BF16 KV (`193.0 tok/s`, 1.03M token budget) faster than FP8 (`182.0`) and FP4 (`177.5`) on single-stream short/medium context because it skips KV quant/dequant overhead while still fitting >1M tokens on a 128 GB Spark. Keep BF16 KV as the single-stream default with optional INT8/FP8/FP4 KV flags.
   - **Marlin-style W4A16 verify GEMM + deferred draft KV + fused accept tail (`NV_MEGA` added +14.9 tok/s alone):** On SM121 at `M=8`, Marlin W4A16 (`18.2 µs`) beats CuTe-DSL (`29.5 µs`).
