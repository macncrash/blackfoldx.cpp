# Adversarial Red-Team Synthesis — ALDRISE Parity Upgrade (`blackfold.cpp`)

**Review Panel (4 Independent Read-Only Adversarial Reviewers):**
1. **Claude Code #1 (`claude -p`)** — Blackwell `sm_120a`/`sm_121a` CUDA 13 & PTX Kernel Auditor
2. **Claude Code #2 (`claude -p`)** — Qwen4 Engine, Speculative Math, Dual-SAM & `.bfsnap` Persistence Auditor
3. **Claude Code #3 (`claude -p`)** — Wire Protocol, Router, Worker & Native Anthropic `/v1/messages` Auditor
4. **Grok (`grok --permission-mode plan`)** — Principal Blackwell Inference & Competitive Performance Go/No-Go Gate

---

## Consolidated P0 Findings (Must Fix Before GB10 Benchmark)

| ID | Source | Area | Issue | Action |
|---|---|---|---|---|
| **P0-1** | Claude #1, Grok | `qwen4_prefill_mxf4.cu` | `mxf4nvf4` `scale_vec::4X` `sa`/`sb` lane mapping (`t4==0/1`) and PTX opcode must be proven on real CUDA 13 `sm_121a` silicon; uniform random tests cannot detect permuted scales. | Verify on `dgx9` (`nvcc` CUDA 13) + add exact **one-hot power-of-two scale & single-nibble probe test** asserting exact `D[n][m] = sum_j 16*sa[n][j]*sb[m][j]`. |
| **P0-2** | Claude #1 | `qwen4_prefill_mxf4.cu` | Non-Dirac `draft_probs` residual in `launch_spec_verify_sampled` subtracted `q_d` only at `d` instead of full `max(0, p(x) - q(x))`. | Restrict `launch_spec_verify_sampled` strictly to exact Dirac point-mass `q(d)=1` (`draft_probs` rejected if non-null or removed) and update docs/tests. |
| **P0-3** | Claude #2, Claude #1 | `qwen4_engine.cu`, `qwen4_prefill_mxf4.cu` | `presence_penalty` only saw tokens inside the current speculative block, breaking `0-TV` equivalence between serial and speculative paths. | Add device-resident `d_gen_seen` (`uint8_t[vocab_size]`, 248 KB) updated on every committed generated token, passed into `launch_spec_verify_sampled` across all paths. |
| **P0-4** | Claude #1, Claude #2, Grok | `qwen4_prefill_mxf4.cu`, `qwen4_engine.cu` | `lm_head_2pass` with `top_cands == 64 == out_top_m` loses Top-1/Top-32 support on flat distributions and ranks FP32 instead of BF16-rounded argmax ties; test planted an easy winner. | Raise `kLm2PassTopCands` to `512` (well above `out_top_m = 64`), match BF16 argmax tie semantics, fix NaN sort padding & output stride, document honestly as candidate-set exact, and replace rigged test with random-Gaussian + near-tie recall test. Keep `--lm-2pass` opt-in (default OFF). |
| **P0-5** | Claude #2 | `qwen4_engine.cu` | `SnapshotCompatKey` hashed raw directory string instead of canonical path + actual weight/shard metadata + `use_mxf4_prefill` / compute capability / numerics epoch. | Canonicalize `model_dir` (`realpath`), fingerprint actual safetensors shard names + sizes + header hash, and include `use_mxf4_prefill`, `cc_major/minor`, `max_batch_rows`, and `kNumericsEpoch`. |
| **P0-6** | Claude #3 | `router_main.cpp`, `worker_main.cpp` | Worker silence/disconnect emitted `end_turn` + `message_stop` (Anthropic) / `finish_reason:"stop"` (OpenAI) instead of an error; queued workers sent no `Tick` heartbeats. | Emit Anthropic `event: error` (no `message_stop`) / HTTP `502` on `!synced && !stopped`, skip OpenAI final stop chunk on error, and send periodic `Tick` / SSE `ping` while waiting. |
| **P0-7** | Claude #3 | `anthropic_api.cpp`, `router_main.cpp` | Tool-use IDs repeated `toolu_bf_1` / `call_bf_1` across requests in multi-turn sessions. | Include boot nonce + monotonic `rid` (`toolu_bf_<nonce>_<rid>_<n>` / `call_bf_<nonce>_<rid>_<n>` / `msg_bf_<nonce>_<rid>`). |
| **P0-8** | Claude #3 | `router_main.cpp` | Oversized HTTP payload (`>16 MiB` wire frame cap, `<=32 MiB` HTTP cap) failed `send_frame` and falsely flipped a healthy worker to `healthy=false`. | Validate `payload_len <= kMaxFramePayloadBytes` BEFORE `checkout()`, return HTTP `413` (`request_too_large`), never flip health on local size errors, and let `heartbeat_loop` restore `healthy=true`. |

---

## Consolidated High-Impact P1 Findings (Remediated Alongside P0s)

1. **MoE intermediate dynamic scale (Claude #1 P1-1):** Replace fixed `kMoeInterS2 = 2.0f` with per-slot dynamic block/token scaling so small SwiGLU activations never underflow into E4M3 subnormals or zero out.
2. **GDN TC `alignas(16)` + exact `gdn_sigmoid`/`gdn_silu` + `philox_u01 < 1.0` (Claude #1 P1-3/4/5/P2):** Add explicit `alignas(16)` on SMEM arrays, align `gdn_sigmoid`/`gdn_silu` with `qwen4_layers.cu`'s `e^-|x|` stable form, guard `philox_u01` strictly `< 1.0`, and verify slow-decay `a_log = -6` multi-chunk accuracy on GB10.
3. **Dual-SAM acceptance gating, O(1) append & prompt-only indexing (Claude #2 P1-7/8, Grok P0-6):** Index only `[0, prompt_bound)` when prompt-bounded, avoid per-step full-history `memcmp`, add EWMA acceptance gating + 4-round cooldown on `< 2` accept, raise default `dual_sam_min_match` to `8` (eliminates cold-code false triggers while preserving verbatim file-edit speedups!), and truncate drafts at EOS/stop tokens.
4. **Snapshot capture memory guard + host `ple_state.hist` sync + poisoned flag (Claude #2 P1-4/5/6/9):** Pre-check snapshot byte size before D2H copy (skip if over budget with no `snap_dir`), keep host `ple_state.hist` synced on all decode/spec paths, cap `cur_w` to remaining tokens, and set a poisoned flag requiring `reset()` on partial CUDA failures.
5. **QSA prefill score-grid sizing (Grok P0-7):** Size prefill QSA score grid to `(pos0 + rows + C - 1) / C` instead of `max_ctx / C` to eliminate tens of thousands of empty CTAs at large `max_ctx`, and log clearly when `fp8_kv` auto-enables above 65,536.
6. **Router/Anthropic P1s (Claude #3 P1-4/5/6/7):** Hold incomplete multi-byte UTF-8 tails across token frames; in `StreamTagParser`, do not close `<tool_call>` on `</tool_call>` inside a JSON string, leniently escape raw `\n`/`\t` inside JSON strings, and try parsing unclosed `<tool_call>` at `finish()`; gate `<tool_call>` parsing on declared `tools`; parse OpenAI multi-turn `tool_calls` + `tool_call_id` and emit initial `delta.role:"assistant"` chunk.

---

## Pass-2 Adversarial Red-Team (Flash-QSA TC, Coalesced `BK=128` `mxf4nvf4` & `SessionPool`)

Second independent 4-agent read-only audit (3× Claude Code + Grok) completed and fully remediated:

| ID | Source | Area | Issue & Fix |
|---|---|---|---|
| **R2-P0-1** | Claude #3, Grok | `session_pool.cpp`, `worker_main.cpp` | Multimodal bypassed `SessionPool` and raced GPU / `engine.reset()`. Fixed with `SessionPool::run_exclusive()` draining active slots before exclusive GPU execution. |
| **R2-P0-2** | Claude #3 | `session_pool.cpp`, `qwen4_engine.cu` | One slot hitting `max_ctx` failed the entire batch, and a poisoned engine stuck forever. Added `max_ctx()` admission reject/clamp, `recover()` after fatal batch errors, and `in_flight_callers_` drain in `stop()`. |
| **R2-P0-3** | Grok | `qwen4_engine.cu` | Hardened `--fp8-kv` + `--max-slots > 1` guard before slot-0 allocation + `SlotBindGuard` assertion & runtime rejection (verified live on `dgx9`). |
| **R2-P1-1** | Claude #1 | `qwen4_qsa_tc.cu` | Added `alignas(16)` on SMEM arrays, fixed straddling-`budget` early-out (`g_pos_end + 1 <= budget`), NaN propagation, BF16 `rbf(p)` softmax consistency, and honest Union-16 header docs. |
| **R2-P1-2** | Claude #2 + GB10 profile | `qwen4_prefill_mxf4.cu`, `qwen4_engine.cu` | Restored parallel `BK=128` MoE Stage-1 across `inter/64` CTAs for SM saturation, kept `in_a`/`in_b` (`N=32`) on faster `launch_gemv`, added 16B workspace alignment guards, and skipped dead `!has_hi` stores. |

### Final Pass-2 Hardware Verification (`dgx9`, NVIDIA GB10 SM 12.1, CUDA 13.0.88)
- **macOS CTest:** `8/8 PASS` (`2.30 s`, zero warnings; `session_pool_test` 15/15 PASS under `-O2`, ASan+UBSan, and TSan).
- **GB10 CUDA 13 CTest:** **`12/12 PASS`** (`7.66 s`, zero warnings), **`44,613 / 44,613`** `mxf4nvf4` checks + **`108 / 108`** Flash-QSA TC checks (`10.23×` speedup, `15.5×` smaller workspace).
- **Live End-to-End GB10:** Unprofiled cold ~7.7K prefill **`2,459.3 ms` (`~3,131 tok/s`, `4.05×` vs baseline `774 tok/s`)**; single-Spark `C=8` continuous batching (`--max-slots 8 --fp8-kv` guarded) **`157.5 tok/s` aggregate E2E** (`8/8` concurrent streams); `qwen4-35b-a3b.service` untouched and `active`.
