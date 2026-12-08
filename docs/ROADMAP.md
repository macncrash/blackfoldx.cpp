# Blackfold Execution Roadmap & DGX Spark Test Protocol

## Milestones

### M0 — Wire Protocol, Router, Fixture Worker & Microsecond Probe *(current)*
- `include/blackfold/wire.hpp`: 32-byte `bf_transport` header + validation.
- `include/blackfold/transport.hpp` + `src/transport/tcp_transport.cpp`: tuned persistent binary TCP (`TCP_NODELAY`, `SO_BUSY_POLL`, torn-write retirement).
- `src/worker/worker_main.cpp`: `blackfold-worker` speaking `bf_transport` (`REQ`, `TOKEN`, `EOS`, `CANCEL`, `HEARTBEAT`, `TICK`) with nanosecond timestamps.
- `src/router/router_main.cpp`: `blackfold-router` OpenAI HTTP/SSE frontend with `session_hash % N` sticky routing and zero-buffering SSE push.
- `tests/wire_test.cpp` & `tests/loopback_bench.cpp`: prove `< 50 µs` loopback framing + transport overhead before writing a single CUDA line.
- **Gate:** `ctest` passes on macOS and Linux; loopback p50 wire latency `< 50 µs`.

### M1 — Qwen4-35B-A3B Serial Exact Greedy (`W=1`, SM121 GB10 & SM120 RTX PRO 6000)
- Offline packer (`tools/pack_qwen4`): converts checkpoint safetensors into device-native `.bfw` layout (NVFP4 experts, W8A16 INT8 dense/HC/head, pre-packed FP8 PLE shard).
- Parallel `O_DIRECT` loader + static device arena + `mmap`/`cudaHostRegister(ReadOnly)` PLE on GB10 (VRAM on RTX PRO 6000).
- Native HuggingFace `tokenizer.json` loader (porting `tensorfold.cpp` exact chat template & special tokens).
- CUDA kernels ported from `tensorfold.cpp/zig/kernels/cuda/`: `nvfp4_experts.cu` (SM121 register ring), `qwen4_gdn.cu`, `qwen4_hc.cu`, `qwen4_ple.cu`, `qwen4_moe_route.cuh`, `flashnext_qsa_tile.cuh`, `qwen35_argmax.cuh`, plus a fast multi-row W8A16 ring GEMV.
- **Gate:** Greedy output matches TensorFold / HF teacher-forced reference token-for-token on 5-problem QA + code prompt; measure real `U(W)` and sustained LPDDR5X GB/s on `dgx9`.

### M2 — Full-Round CUDA Graph + Blackwell PDL + Zero-Sync Token Ring
- Capture single-token decode loop into CUDA Graph with conditional `WHILE` node and mapped pinned host token ring (`cancel_flag` + `tail` atomic).
- Add `qwen_pdl.cuh` (`griddepcontrol`) with L2/`cp.async` weight prefetch between `trigger` and `wait`.
- Fuse HC pre-mix + RMSNorm + router; fuse SiLU×up epilogue. Target `≤ 250` graph nodes/round.
- AOT SASS fatbins (`sm_120a`, `sm_121a`) + `CUDA_MODULE_LOADING=LAZY`.
- **Gate:** Cold boot `< 15 s`; zero host sync during generation; `W=1` decode hits `> 80%` theoretical GB10 bandwidth ceiling (`> 100 tok/s` *without* drafting).

### M3 — DFlash2 Verify Window + Unique-Expert Grouping + GDN Replay Rollback
- Load `RadixArk/Qwen4-35B-A3B-DFlash2` drafter in W8A16.
- Unique-expert grouped verify kernel (load each unique expert once per window `W`).
- GDN `(k, v, g, β)` replay rollback (eliminating `W × 63 MB` state snapshots).
- On-device exact acceptance + KV/GDN/PLE/DFlash2 commit + adaptive `W ∈ {1, 2, 4, 6, 9, 12, 16}` controller inside the CUDA Graph `WHILE` loop.
- **Gate:** 10K-token fuzz test proves bit-exact `W>1 == W=1`; **beats Basalt BE + DFlash2 on single GB10 (`> 165 tok/s` 4-cat mean, `> 200 tok/s` held-out code, `> 150 tok/s` thinking-ON, `> 145 tok/s` @ 159K)**.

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
