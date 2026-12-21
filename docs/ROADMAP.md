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

### M4 — W4A16-Dense (Beats Basalt!), Chunked WY Prefill, Multi-Slot DP=2/DP=3 & Intel Arc Pro B65 XPU *(done)*
- **Online ModelOpt NVFP4 (`--w4a16-dense`) + Fused HC Inject + Adaptive `W ∈ {4, 8}`** *(done & verified on `dgx9`)*:
  - **4-Cat Mean: `159.86 tok/s` vs Basalt `148.68 tok/s` (`1.08×` faster!)**
  - **Code: `225.58–231.35 tok/s` (`accept=6.33`) vs Basalt `186.3` held-out (`1.21×` faster!) / `143.4` 4-cat (`1.57×` faster!)**
  - **Math `176.7 tok/s`, Struct `144.1 tok/s`, Prose `93.1 tok/s`**, serial `W=1` **`71.8 tok/s`**, cold load **`3.20–3.36 s`**, **100% token-for-token exact match (`W=8/4 == W=1`)**.
- **Chunked WY GDN prefill (`chunk=64`) + `max_batch_rows=256`** *(done)*: `2.0×` faster GDN kernel (`1.60 → 0.81 ms/layer` @ 512 rows), `900.5 tok/s` cold prefill on 2,685-tok prompt.
- **Multi-slot batched decode kernels** (`launch_gdn_step_batched`, `launch_qsa_decode_batched`, `launch_ple_step_batched`, bit-exact verified on `dgx9`) + **DP=2/DP=3 router `/metrics` + sticky spillover** (`src/router/router_main.cpp`) + **`tools/bench_agents.py` (200–300 agent load generator)** + **`tools/stage_dp.sh`** + **`docs/CLUSTER_BENCH.md`** *(done)*.
- **Intel Arc Pro B65 (32 GB Battlemage Xe2) XPU backend (`-DBLACKFOLD_ENABLE_XPU=ON`)** *(done & verified)*: zero-SDK `dlopen("libze_loader.so.1")` Level Zero runtime, 27 OpenCL C 3.0 kernels (`backends/xpu/kernels/qwen4_bmg.cl`), NVFP4 PLE conversion (`blackfold-convert-ple`), **`40.4 tok/s` SSE / `38.5 tok/s` e2e** in `22.4 GB` VRAM (`3.5–5×` vs `llama.cpp` Vulkan).
- **M4 part 2 — Blackwell `mxf4nvf4` Prefill, Dual-SAM v2, `.bfsnap` Snapshots, FP8 KV, `0-TV` Sampling & Native Anthropic `/v1/messages`** *(done & verified on `dgx9`, 4-agent Claude+Grok red-team remediated in `docs/REDTEAM-ALDRISE-UPGRADE.md`)*:
  - Native Blackwell `sm_120a`/`sm_121a` `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` W4A4 dense & MoE prefill + Tensor-Core `m16n8k16` Chunk-64 WY GDN prefill (`out_cos=0.999998`, `state_cos=1.000000`).
  - Turn-boundary (`<|im_end|>`) RAM LRU prefix cache + persistent NVMe `.bfsnap` cold-restart snapshots (zero-copy `mmap`, Safetensors weight fingerprinting, XXH64 CRC, exact `memcmp`).
  - Prompt-bounded O(1) `Dual-SAM v2` suffix drafter (`0.04 µs` query @ 200K tokens): **`405.1 tok/s` live HTTP/SSE on verbatim C++ file edits (`2.66×` baseline HTTP)**.
  - Exact Dirac `0-TV` sampled speculative verification, FP8 E4M3 KV cache (`--fp8-kv`), and native Anthropic `POST /v1/messages` + `POST /v1/messages/count_tokens`.
- **M4 part 3 — Flash-QSA Tensor-Core Prefill, Coalesced `BK=128` `mxf4nvf4` + Shared Pre-Quant `X` & Single-Spark/Workstation Continuous Batching (`SessionPool`)** *(done & verified)*:
  - **Flash-QSA BF16 Tensor-Core Prefill (`qwen4_qsa_tc.cu`)** + **Coalesced `BK=128` `mxf4nvf4` + Tier-1 In-Place GPU KV Prefix Cache** + **Fused HC/Multi-GEMV & Batched Decode CUDA Graphs**:
    - **DGX Spark GB10 (`dgx7+dgx8`):** cold prefill **`6,410 tok/s` @ 8K / `6,666 tok/s` @ 32K / `6,631 tok/s` @ 131K**, Tier-1 GPU KV warm TTFT **`34 ms` (`38.9×`)** (`benchmarks/manifests/qwen4_dgx7_8.json`).
    - **3× RTX PRO 6000 Blackwell (`DP=3`, `sm_120a`):** **`2,072 agg tok/s`** @ `C=300` (`48 × 32K` BF16 KV), **`2,030 agg tok/s`** @ `C=300` (`48 × 256K` FP8 KV, **`12.6M` live tokens**), **`10,000 / 10,000`** @ `C=1000`+`C=2000` (`0` failures), **`17,229 tok/s`** prefill & **`56.9 tok/s`** decode @ `1.03M` tokens, **`464.1 tok/s`** single-stream code.

### M5 — Four-Family Native Fleet, `blackfold-service`, Grid-Aware Abliteration & Q4 Hadamard KV *(in progress — Dec 2026)*
- **Verified Multi-Family Native Engines (committed manifests in `benchmarks/REPORT.md`):**
  - **`DeepSeek-V4.1-Flash-1017` (`TP=2` / `DP=2×TP=2` RoCEv2, zero NCCL):** `77.7 tok/s` 4-cat mean (`TP=2`), `136.0 tok/s` peak concurrent / `1,864 tok/s` prefill / `725 ms` warm TTFT (`7.9×`) on `DP=2×TP=2` (`benchmarks/manifests/dsv41_dgx1_2_5_6.json`).
  - **`DeepSeek-V4.1-Flash-1214` (`TP=4` RoCEv2, native lossless MXFP4+FP8 + Engram + DSpark) + Lossless Grid-Aware Abliteration:** `0 / 1,372` G-QUANT failures, `97.19%` unchanged quant codes, `seq_kl_p50 = 0.00143 nats`, combined harmful chat refusal `98.67% → 5.33%` with GSM8K (`p = 1.000`) and MMLU (`p = 0.625`) preserved (`benchmarks/results/dsv41_1214_obliterated/AUDIT.md`).
  - **`GLM-5.3-Flash-EXL3` (`TP=2` RoCEv2, `2M` FP8 MLA KV + Q4 DFlash2):** `44.77 tok/s` 4-cat mean (bit-exact DFlash2 + CUDA Graphs), `1,616 tok/s` prefill, `1.080 s` warm TTFT (`5.0×`), `100K` needle PASS (`benchmarks/manifests/glm53_dgx3_4.json`).
  - **`Inkling-2-Mini` (`1× GB10`, `1M` KV + DSpark + Zero-Copy Continuous Batching) & `Inkling-2-Small` (`4× GB10` `TP=4` RoCEv2 / `3× RTX PRO 6000` `EP=3` + Vision):** Mini `40.69 tok/s` 4-cat mean with DSpark, `66.3 tok/s` peak batched conc / `2,223 tok/s` prefill / `589 ms` warm TTFT (`6.1×`) (`benchmarks/manifests/inkling2_dgx9_batched.json`); Small `19.29 tok/s` 4-cat mean, `548 tok/s` prefill to `99.7K` (`0` slowdown).
- **Platform Tooling (`blackfold-service`, `blackfold-quant`, `blackfold-doctor`, `tools/bench_manifest.py`):**
  - Native Rust `blackfold-service` (`tools/blackfold-service/`) with OpenAI/Ollama/Anthropic gateway, `btop`-style monitor, BEP-52 downloader, and macOS Menu Bar app.
  - `blackfold-quant` planner + universal EXL3 linear API + `tools/kld_eval.py` + `tools/bench_manifest.py` manifest correctness gate (with repo-root `git_rev` detection & `--git-rev` override).
- **Latest M5 Engine Upgrades *(Grok Red-Teamed & SM121a CUDA 13 Verified — `18/18` CTests + `blackfold_dsv41_mxfp4_test` PASS on GB10)*:**
  - **GLM-5.3 (`dgx3 + dgx4` live TP=2 verified):** online W8A16 dense linear compression (`-3.75 GiB`/node UMA, `94.4 GiB` GPU), CUDA-graphed DFlash2 draft/ingest, and pieced RoCEv2 prefill overlap — **`50.61` wall / `55.07` decode** 4-cat mean (`Math 70.7`, `Struct 62.2`, `Code 50.3`, `Prose 37.1` dec), **`1,253–1,486 tok/s`** prefill (`3/3 ORION-8841` needles).
  - **DeepSeek-V4.1 (`blackfold_dsv41_mxfp4_test` SM121a verified):** grouped/tiled Tensor-Core `m16n8k16` MXFP4 MoE (`max_abs=0.000000` one-hot exact across `R=1,6,16,17,32`, CUDA Graph dual replay `134–143 dB`), multi-row vectorized FP8/BF16 GEMV, cuBLAS shared expert, and dynamic phase-unwrapped RoPE extrapolation.
  - **Qwen4 `SessionPool` (`22/22` CTest + ASan/UBSan/TSan verified):** `B == 1` DFlash2 + Dual-SAM speculative fast-path inside continuous batching with lowest-slot-ID (`slot 0`) preference and idle short-prompt burst admission.
  - **Inkling-2 `--kv-quant q4` (`kv_quant_hadamard_test` SM121a verified):** end-to-end 4-bit Hadamard KV cache wired into `Inkling2Engine` and `blackfold-worker` (`3.56×` smaller global KV rings, bit-exact `prepRow` reduction parity, global Q4 prefix save/restore, single-pass + split-K prefill/decode/batched attention).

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
