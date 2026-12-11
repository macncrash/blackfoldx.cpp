# Blackfold Execution Roadmap & DGX Spark Test Protocol

## Milestones

### M0 — Wire Protocol, Router, Fixture Worker & Microsecond Probe *(done — `e30831b`)*
- `include/blackfold/wire.hpp`: 32-byte `bf_transport` header + validation.
- `include/blackfold/transport.hpp` + `src/transport/tcp_transport.cpp`: tuned persistent binary TCP (`TCP_NODELAY`, `SO_BUSY_POLL`, torn-write retirement).
- `src/worker/worker_main.cpp`: `blackfold-worker` speaking `bf_transport` (`REQ`, `TOKEN`, `EOS`, `CANCEL`, `HEARTBEAT`, `TICK`) with nanosecond timestamps.
- `src/router/router_main.cpp`: `blackfold-router` OpenAI HTTP/SSE frontend with `session_hash % N` sticky routing and zero-buffering SSE push.
- **Verified on `dgx9`:** `p50 = 4.1 µs` (`p99 = 13.1 µs`) worker→router binary hop.

### M1 — Qwen4-35B-A3B Serial Exact Greedy (`W=1`, SM121 GB10 & SM120 RTX PRO 6000) *(done — `db7df81`)*
- Zero-copy multi-shard `mmap` Safetensors loader (`68.2 ms` for 35.8 GB / 124,545 tensors) + native HF `tokenizer.json` BPE tokenizer (`82.7 ms`).
- Full 40-layer Qwen4-35B-A3B Blackwell CUDA kernel suite (NVFP4 experts, MXFP8 dense, GDN, QSA, 4-stream HC, PLE) + GB10 X925 P-core pinning.
- **Verified on `dgx9`:** exact `391<|im_end|>` and Python binary search at `31.01 tok/s` (`W=1`).

### M2 — Online W8A16 + Static CUDA Graph + Blackwell PDL + Live Router↔Worker *(done — `cef4c0d`)*
- Online GPU BF16→W8A16 quantization (`lm_head`, 80 HC mixers, shared experts, routers, PLE projections).
- Streaming 16B GEMV + Blackwell PDL (`griddepcontrol`) + static 40-layer `W=1` CUDA Graph (`25.6 ms` capture).
- Live `blackfold-router ↔ blackfold-worker` OpenAI HTTP/SSE serving.
- **Verified on `dgx9`:** `54.4–55.9 tok/s` (`W=1`, `~0%` router overhead, `253.5 GB/s` MXFP8 / `251.9 GB/s` W8A16).

### M3 — DFlash2 Speculative Decoding + Tensor-Core `m16n8k16` + Cluster Split-K + `<3s` Parallel Loader *(done)*
- 8-thread P-core double-buffered pinned-staging uploader (`parallel_upload.cu`) + row-striped online W8A16 quantization: **cold load dropped `54.5 s → 2.92–3.02 s` (5.3× faster than Basalt's 15.6 s)**.
- Full 5-layer causal `RadixArk/Qwen4-35B-A3B-DFlash2` drafter in W8A16 (`dflash2_kernels.cu`, `dflash2_loader.cpp`) with **64K lossless draft `lm_head` shortlist** + bigram candidate selector walk.
- Unique-expert grouped NVFP4 MoE verify + zero-snapshot read-only GDN/PLE/QSA verify & commit + **single static CUDA Graph per speculative round** (`draft → verify W=8 → accept → commit → ctx_append`).
- **Blackwell Tensor-Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`** GEMV (`BF16`, `W8A16`, `MXFP8`, `NVFP4`) + **Thread-Block Cluster Split-K** (`hc.inject` 7.1×, `hc.down` 4.4×, `lm_head` 259.6 GB/s = 95.1% peak!) + Tensor-Core `m16n8k16` NVFP4 MoE (`508 → 284 µs`).
- **Verified on `dgx9` (7/7 CTests, 100% exact token match `W=8 == W=1` across all 4 categories, `top_k=8`):**
  - Cold load: **`2.92–3.02 s`** (vs Basalt `15.6 s`)
  - Speculative `W=8` round: **`31.8 ms/round`** (down from `58.5 ms`)
  - Direct CLI (`top_k=8`, 128 tok): **Code `187.5–190.0 tok/s` (accept `6.05`, beating Basalt's `186.3` held-out / `143.4` 4-cat code!)**, **Math `167.8 tok/s` (`5.33`)**, **Struct `115.7 tok/s` (`3.74`)**, **Prose `70.8 tok/s` (`2.19`)**, 4-cat mean **`135.5 tok/s`**
  - Live `blackfold-router ↔ blackfold-worker` HTTP/SSE: **TTFT `68.9–104.6 ms`**, **Code `161.8 ch/s`**, **Math `139.5 ch/s`**, **Prose `75.0 ch/s`**.

### M4 — W4A16-Dense (Beats Basalt!), Chunked WY Prefill, Multi-Slot DP=2/DP=3 & Intel Arc Pro B65 XPU *(in progress)*
- **Online ModelOpt NVFP4 (`--w4a16-dense`) + Fused HC Inject + Adaptive `W ∈ {4, 8}`** *(done & verified on `dgx9`)*:
  - **4-Cat Mean: `159.86 tok/s` vs Basalt `148.68 tok/s` (`1.08×` faster!)**
  - **Code: `225.58–231.35 tok/s` (`accept=6.33`) vs Basalt `186.3` held-out (`1.21×` faster!) / `143.4` 4-cat (`1.57×` faster!)**
  - **Math `176.7 tok/s`, Struct `144.1 tok/s`, Prose `93.1 tok/s`**, serial `W=1` **`71.8 tok/s`**, cold load **`3.20–3.36 s`**, **100% token-for-token exact match (`W=8/4 == W=1`)**.
- **Chunked WY GDN prefill (`chunk=64`) + `max_batch_rows=256`** *(done)*: `2.0×` faster GDN kernel (`1.60 → 0.81 ms/layer` @ 512 rows), `900.5 tok/s` cold prefill on 2,685-tok prompt (next: TF32 Tensor-Core intra-chunk pass for `>4–5K tok/s`).
- **Multi-slot batched decode kernels** (`launch_gdn_step_batched`, `launch_qsa_decode_batched`, `launch_ple_step_batched`, bit-exact verified on `dgx9`) + **DP=2/DP=3 router `/metrics` + sticky spillover** (`src/router/router_main.cpp`) + **`tools/bench_agents.py` (200–300 agent load generator)** + **`tools/stage_dp.sh`** + **`docs/CLUSTER_BENCH.md`** *(done)*.
- **Intel Arc Pro B65 (32 GB Battlemage Xe2) XPU backend (`-DBLACKFOLD_ENABLE_XPU=ON`)** *(done, awaiting live B65 host run)*: zero-SDK `dlopen("libze_loader.so.1")` Level Zero runtime, 27 OpenCL C 3.0 kernels (`backends/xpu/kernels/qwen4_bmg.cl`), host-USM PLE placement for 32 GB VRAM, `blackfold-xpu-probe`, and full `bf::Qwen4Engine` XPU implementation.
- **M4 part 2 — Blackwell `mxf4nvf4` Prefill, Dual-SAM v2, `.bfsnap` Snapshots, FP8 KV, `0-TV` Sampling & Native Anthropic `/v1/messages`** *(done & verified on `dgx9`, 10/10 CUDA 13 CTests + 7/7 macOS CTests, 4-agent Claude+Grok red-team remediated in `docs/REDTEAM-ALDRISE-UPGRADE.md`)*:
  - Native Blackwell `sm_120a`/`sm_121a` `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` W4A4 dense & MoE prefill (with per-slot dynamic intermediate scaling + exact `0.0f` one-hot scale/nibble silicon probe) + Tensor-Core `m16n8k16` Chunk-64 WY GDN prefill (`out_cos=0.999998`, `state_cos=1.000000` at slow decay `a_log=-6`): **7.1K–8.4K cold prefill `10,795 ms → 5,158–6,076 ms` (`1.78×` faster, `~1,376 tok/s`)**.
  - Turn-boundary (`<|im_end|>`) RAM LRU prefix cache + persistent NVMe `.bfsnap` cold-restart snapshots (zero-copy `mmap`, Safetensors weight fingerprinting, XXH64 CRC, exact `memcmp`): **7.1K multi-turn TTFT `5,158 ms → 93.5 ms` RAM (`55.2×`) and `186.0 ms` cold-restart NVMe (`27.7×`)**.
  - Prompt-bounded O(1) `Dual-SAM v2` suffix drafter (`0.04 µs` query @ 200K tokens, `min_match=8`, 4-round cooldown gating): **`405.1 tok/s` live HTTP/SSE on verbatim C++ file edits (`2.66×` baseline HTTP)**.
  - Exact Dirac `0-TV` sampled speculative verification (`temperature`, `top_p`, `top_k`, global `d_gen_seen` `presence_penalty` bitmap, Philox PRNG `seed`), opt-in 2-pass 1-bit sign-sketch `lm_head` (`K=512`), and FP8 E4M3 KV cache (`--fp8-kv`, auto-enabled `>65,536` ctx → `~12.7 GiB` @ 1M ctx).
  - Native Anthropic `POST /v1/messages` + `POST /v1/messages/count_tokens` (Claude Code CLI SSE `thinking_delta`, `signature_delta`, `text_delta`, `input_json_delta`, `ping`, `error`), `POST /tokenize`, OpenAI `tools`/`tool_calls`, UTF-8 token-boundary buffering, pre-checkout HTTP `413` guard, and `wire_flags::kSampling` 24-byte LE sampling header (`88.5 ms` live TTFT on GB10).
- **M4 part 3 — Flash-QSA Tensor-Core Prefill, Coalesced `BK=128` `mxf4nvf4` + Shared Pre-Quant `X` & Single-Spark Continuous Batching (`SessionPool`)** *(done & verified on `dgx9`, 12/12 CUDA 13 CTests + 8/8 macOS CTests, 2nd 4-agent Claude+Grok red-team remediated in `docs/REDTEAM-ALDRISE-UPGRADE.md`)*:
  - **Flash-QSA BF16 Tensor-Core Prefill (`qwen4_qsa_tc.cu`)**: Split-D (`BQ=16, BKV=32`, 4 warps × 64 dims, 32.6 KB XOR-swizzled SMEM, `cp.async` pipelined) + Union-16 sparse indexer for both BF16 and FP8 E4M3 KV: **10.23×** real QSA speedup (`68.2 → 6.67 ms/layer`, `10L = 66.7 ms` sparse / `33.7 ms` cold), **15.5×** smaller workspace (`306 → 19.75 MiB`), `cos = 0.999998–1.000000`.
  - **Coalesced `BK=128` `mxf4nvf4` + Shared Pre-Quant `X` + Row-Parallel `hc.inject`**: **`115.9 TFLOP/s`** dense GEMM, **148.8 ms** 40-layer MoE, lifting unprofiled cold 7.7K prefill to **`2,459.3 ms` (`~3,131 tok/s`, `4.05×` over baseline `774 tok/s`)**.
  - **Continuous-Batching `SessionPool` (`--max-slots N`)**: Lock-decoupled per-request delivery queues, `run_exclusive()` for race-free multimodal alongside active slots, per-request `max_ctx` clamping + `recover()`, `--fp8-kv` multi-slot guard, and `Qwen4BatchedBackend` (`launch_*_batched`): **`157.5 tok/s` aggregate E2E (`8/8` concurrent streams on 1 Spark)**; 15/15 unit tests passing under `-O2`, ASan+UBSan, and TSan.
- **Next:** fuse `hc_norm`/`hc_mix_gated` and optimize `gdn_prefill_tc` to push cold prefill past `5K+ tok/s`; add batched speculative decoding (`DFlash2`) inside `SessionPool`.

---

## DGX Spark Safe Test & Restore Protocol

The test DGX Spark (`ssh -i ~/.ssh/dgx_user1_rsa*`, e.g. `dgx9`) runs live production services (`qwen4-35b-a3b.service` with egress lockdown). **Every benchmark session MUST follow this checklist:**

1. **Snapshot state before touching anything:**
   - Record active systemd units (`systemctl status qwen4-35b-a3b.service`), GPU memory (`nvidia-smi`), and network/egress state.
2. **Isolate build & scratch artifacts:**
   - Put all Blackfold binaries, `.bfw` test caches, and logs under `/tmp/blackfold-test` or `~/blackfold-test` (never modify system `/etc`, NIC bindings, `vfio-pci`, or live TensorFold configs).
3. **Stop live service cleanly only for the GPU test window, then ALWAYS restore:**
   - `sudo systemctl stop qwen4-35b-a3b.service` → run Blackfold benchmark → kill all `blackfold-*` processes → `sudo systemctl start qwen4-35b-a3b.service`.
4. **Verify restoration before exiting:**
   - Confirm `qwen4-35b-a3b.service` is `active (running)`, responds on its expected health/models endpoint, and egress lockdown remains untouched.
