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

### M4 — Chunked WY Prefill, Multi-Worker Sticky Bus & ConnectX-7 RoCEv2 `TP=2`
- Chunked WY GDN prefill (`chunk=64`, Tensor Cores) + FP8 QSA indexer → **`> 5,000 tok/s` cold prefill**.
- 2-worker sticky `session_hash % N` router with `DELTA` turn reuse and live `HEARTBEAT` failover.
- `bf::Collective` over ConnectX-7 RoCEv2 (NCCL/UCX on dedicated QSFP rails) for `TP=2+` without touching `bf_transport`.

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
