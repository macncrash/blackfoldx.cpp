# SparkModelBench Methodology & Blackfold Engineering Reference

Reference summary derived from `Enntity/sparkmodelbench` (`protocol.json` v2, `leaderboard/build.py` SparkIndex 2.3, `leaderboard/policy.py`, `leaderboard/nll_references.json`).

---

## 1. SparkIndex 2.3 Composite Formula (100 Points)

45% Quality / Recall / Fidelity + 55% Per-Model Normalized Serving Performance:

| Pillar | Max Pts | Formula |
|---|---:|---|
| **Agentic Quality & Gates** | **25** | `16 × (passed_tasks / 12)` + `4 × mean(min(1, tier_median_s / run_s))` for timed passing finished tasks + `5 × (decode_gates_passed / 15)` |
| **Recall & Prompt NLL** | **20** | `12 × (needles_passed / 24) × (0.85 + 0.15 × depths_run / 4)` + `4 × short_nll_score` + `4 × long_32k_nll_score` |
| **Staggered C4** | **20** | Standard families: `14 × min(1, best_wall / wall)` + `3 × min(1, 2.0 / max_gap_s)` + `3 × visible_completion_rate`. Always-thinking families: `17 × min(1, best_wall / wall)` + `3 × token_completion_rate`. |
| **Prefill & Replay** | **15** | Cold (`9`): `9 × mean(cold_d / best_cold_d for d in 8K..128K) × (0.85 + 0.15 × depths_run / max_depths)` (or `2.25` unverified fallback for chat-only endpoints that passed C4 or needles). Replay (`6`): log-scale from `0` at `1.0×` speedup to `6` at `min(30×, cold_ttft / 0.25s)` (measured at 32K, fallback 8K). |
| **Interactive Decode** | **12** | `12 × min(1, geomean(code, prose, structured) / best_family_geomean)` |
| **Concurrency** | **8** | `8 × min(1, (0.4×C4_agg + 0.6×C8_agg) / best_family_conc)` |

### Prompt NLL Scoring (`fidelity`, 8 pts total = 4 short + 4 long 32K)
- Corpus: frozen `fidelity_corpus.json` (`skip_tokens = 32`), 46 short mixed chunks + 1 contiguous 32K document.
- Excess NLL: `Δ = run_nll - ref_nll` (nats/token, 4-decimal inputs).
- `Δ <= +0.015`: full `4.0` pts (no bonus for lower NLL).
- `+0.015 < Δ < +0.135`: linear decay `4 × (1 - (Δ - 0.015) / 0.120)`, scaled by finite token ratio.
- `Δ >= +0.135`: `0.0` pts.
- Unavailable / capped / unreferenced bucket: **1.8 / 4.0** allowance by convention (and triggers `Incomplete` badge).

### Frozen NLL References for Blackfold Model Families

| `model_display` | `short_nll` ref | `long_32k_nll` ref | Yellow Lossy (`>+0.015`) | Red Lossy (`>+0.050`) |
|---|---:|---:|---:|---:|
| `DeepSeek-V4.1-Flash` | `1.2955` | `0.5542` | `> 1.3105` / `> 0.5692` | `> 1.3455` / `> 0.6042` |
| `GLM-5.3-Flash` | `1.5280` | `0.6973` | `> 1.5430` / `> 0.7123` | `> 1.5780` / `> 0.7473` |
| `Qwen4-35B-A3B` | `1.3165` | `0.6083` | `> 1.3315` / `> 0.6233` | `> 1.3665` / `> 0.6583` |
| `Inkling-2-Mini` | `1.0932` | `0.4395` | `> 1.1082` / `> 0.4545` | `> 1.1432` / `> 0.4895` |

---

## 2. Badges & Evidence Rules (0 points, informational)

- **Native (`badges.native`)**: `checkpoint_use == "as_shipped"` AND `precision.kv in {"bf16", "fp16", "exact"}`. Any online weight conversion, activation rounding, or FP8/Q4 KV cache sets `native: false`.
- **Lossy (`badges.lossy`)**: `yellow` if `max(short_delta_nll, long_32k_delta_nll) > +0.015`; `red` if `> +0.050`; else `null`.
- **Incomplete (`badges.incomplete`)**: Triggered if short or 32K NLL is unmeasured / non-finite / unreferenced, OR if any prefill depth in `[8192, 32768, 65536, 131072, 262144]` fitting `depth + 8 <= context_limit` lacks 3 cold/replay pairs with explicit `cached_tokens == [0, 0, 0]` on cold reads.

---

## 3. API Requirements & Blackfold Parity Checklist

When targeting `blackfold-router` (`src/router/router_main.cpp`), check these endpoint capabilities with `preflight.py`:

1. **`/v1/models`**: Returns `data[].id` and `max_model_len`. (Supported in Blackfold.)
2. **`/v1/chat/completions`**:
   - Streaming SSE (`stream: true`, `stream_options: {"include_usage": true}`), `usage.prompt_tokens` & `usage.completion_tokens`, `finish_reason`, `reasoning_effort` (`low`/`medium`/`xhigh`). (Supported in Blackfold.)
   - `ignore_eos: true` & `chat_template_kwargs: {"enable_thinking": false}` (used by non-portable staggered C4 to force exact 400-token streams). If unsupported, pass `--portable` or add `ignore_eos` support to `blackfold-router` + worker wire flags.
3. **`/v1/completions` for Exact Prefill (`prefill` lane — up to 15 pts)**:
   - Must accept integer token-ID array `prompt: [int, ...]` (RigMark sends exact token IDs at 8K–256K).
   - Must return `usage.prompt_tokens_details.cached_tokens` (`0` on cold reads, `>0` on warm prefix cache replay).
   - Without these, you must pass `--portable`, capping `cold_prefill` at `2.25/9`, `replay` at `0/6` (losing up to **12.75 pts**), and triggering `Incomplete`.
4. **`/v1/completions` for Prompt NLL (`fidelity` lane — up to 8 pts)**:
   - Probes `echo: true, logprobs: 1` (returns `choices[0].logprobs.token_logprobs`), falling back to `prompt_logprobs: 0` (returns `choices[0].prompt_logprobs`).
   - Without prompt logprobs, fidelity falls back to `3.6/8` (`1.8 + 1.8`) and triggers `Incomplete`.
5. **RigMark Quality (`quality` lane — 20 pts)**:
   - Runs 12 containerized coding/agentic tasks via Docker image `rigmark-quality-runtime:0.4` against `/v1/chat/completions` (including OpenAI tool calling).
   - Each task has a 300 s budget and 8,192 output token cap.

---

## 4. `entry.json` Required Fields & Validation Rules

`leaderboard/build.py` requires all of:
`id` (must equal directory name), `date` (`YYYY-MM-DD`), `model_family`, `model_display`, `engine_display`, `engine_vendor`, `hardware_short`, `hardware_group`, `precision_short`, `precision` (`{"target": "native"|"reduced"|"unknown", "kv": "bf16"|"fp16"|"exact"|"bf12"|"fp8"|"int8"|"int4"|"nvfp4"|"other-reduced"|"unknown"}`), `precision_detail`, `checkpoint_use` (`"as_shipped"|"modified"|"unknown"`), `provenance` (`"community"` for non-Enntity submissions).

Strongly recommended fields:
`package` (stable ID grouping historical versions of the same engine+config), `engine_tag`, `tp_tier`, `tp_tier_label`, `min_memory_gb`, `memory_range`, `gpu_clock_capped`, `gpu_clock_limit_mhz` (must agree with `appliance`), `source_url`, `precision_source` (`https://...`), `precision_note`, `notes`.

Never add computed/override fields (`badges`, `native`, `lossy`, `incomplete`, `precision_tags`, `fidelity`, `quality_passed_override`) to `entry.json` — `build.py` rejects them.
