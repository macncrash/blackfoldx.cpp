---
name: sparkmodelbench
description: >-
  Run, score, and iterate on Enntity SparkModelBench (SparkIndex 2.3: RigMark decode/prefill/concurrency,
  RigMark Quality, staggered C4, 2-hop needles, and prompt NLL fidelity) against local or cluster inference
  endpoints as a private RL-style engineering reward signal—without posting results publicly unless explicitly
  requested. Use whenever the user asks to benchmark an engine/model with SparkModelBench, check SparkIndex
  scores locally, compare before/after optimization deltas, diagnose missing SparkIndex points/badges, or
  prepare an optional leaderboard PR submission.
---

# SparkModelBench Local RL Eval & Optional Publisher

Use SparkModelBench as a **reproducible local engineering reward signal** (RL-style hypothesize → change → measure → attribute delta → keep/revert) rather than a leaderboard-chasing vanity run.

**Default privacy policy:** Every run is **local-only by default**. NEVER commit to a public fork, push branches, or open a PR to `Enntity/sparkmodelbench` unless the user explicitly asks to publish a verified run.

---

## Quick Decision: Which Loop?

| Mode | Lanes | Typical Runtime | Use When |
|---|---|---|---|
| **Preflight** | API & Docker probe | ~5 s | First time targeting an endpoint, or after router/API changes. Shows exact SparkIndex points capped by endpoint features. |
| **Fast RL Inner Loop** | `decode c4 needles` (or `decode c4`) | ~5–15 min | Iterating on kernels, RoCE collectives, scheduler/batching, or spec-decode acceptance. |
| **Full Serving + Fidelity** | `decode prefill c4 needles fidelity concurrency` | ~20–45 min | Measuring all non-Docker lanes (80/100 pts) including prefix replay & prompt NLL. |
| **Full 7-Lane Audit** | `decode prefill c4 quality needles fidelity concurrency` | ~45–120 min | Complete 100-point SparkIndex 2.3 evaluation (requires Docker `rigmark-quality-runtime:0.4`). |
| **Optional Publish Prep** | Local stage + validation only | ~10 s | **Only when user explicitly asks** to prepare a PR for `Enntity/sparkmodelbench`. |

For the full SparkIndex 2.3 formula, badge rules, NLL references, and known Blackfold API gaps, read [references/methodology.md](./references/methodology.md).

---

## Step 1: Ensure `sparkmodelbench` Checkout & Docker Runtime

Locate or clone the upstream harness (keep it outside the engine repo, e.g. `~/dev/sparkmodelbench`, or pass `--bench-repo`):

```bash
export SPARKMODELBENCH_DIR="${SPARKMODELBENCH_DIR:-$HOME/dev/sparkmodelbench}"
if [ ! -d "$SPARKMODELBENCH_DIR/.git" ]; then
  git clone --recurse-submodules https://github.com/Enntity/sparkmodelbench "$SPARKMODELBENCH_DIR"
fi
```

`run.py` strictly checks that tracked workload files and both submodules (`upstream/rigmark`, `upstream/rigmark-quality`) are clean at their pinned commits. Never edit files inside `$SPARKMODELBENCH_DIR` when benchmarking.

If running the `quality` lane (20 pts), ensure the grader container exists on the benchmark runner host:

```bash
docker image inspect rigmark-quality-runtime:0.4 >/dev/null 2>&1 || \
  docker build -t rigmark-quality-runtime:0.4 "$SPARKMODELBENCH_DIR/upstream/rigmark-quality/quality_suite"
```

---

## Step 2: Preflight Endpoint Capability Probe

Always run [scripts/preflight.py](./scripts/preflight.py) before a long suite to verify model ID, streaming usage, token-ID `/v1/completions`, `cached_tokens`, prompt logprobs, and Docker readiness:

```bash
python3 .agents/skills/sparkmodelbench/scripts/preflight.py \
  --base-url http://dgx5:8210 \
  --check-docker
```

Review the preflight table:
- If token-ID `/v1/completions` is **not** supported yet, run `run.py` with `--portable` (chat-only mode). Preflight will tell you the exact points left on the table (`cold_prefill` capped at 2.25/9, `replay` 0/6, `Incomplete` badge) so you know whether implementing `/v1/completions` token-ID + `cached_tokens` or `echo/logprobs` is a higher-leverage fix than kernel tuning.
- Record GPU clock policy honestly (`gpu_clock_capped: true, gpu_clock_limit_mhz: 2200` for Enntity house protocol, or `gpu_clock_capped: false` for uncapped boost).

---

## Step 3: Build `appliance.json` & Run the Suite

Generate an `appliance.json` from [resources/presets.json](./resources/presets.json) (or customize it with exact git rev, runtime flags, context limit, and GPU clock policy). Presets exist for:
- `dsv41-tp4` (`DeepSeek-V4.1-Flash` · `tp4-512gb`)
- `dsv41-tp2` (`DeepSeek-V4.1-Flash` · `tp2-256gb`)
- `glm53-tp2` (`GLM-5.3-Flash` · `tp2-256gb`)
- `qwen4-tp1` (`Qwen4-35B-A3B` · `tp1-128gb`)
- `inkling2-mini-tp1` (`Inkling-2-Mini` · `tp1-128gb`)

Use a **fresh output directory per run** (e.g. `benchmarks/sparkmodelbench/runs/<timestamp>-<preset>-<label>`). For an A/B comparison between two engine commits, pass the **same `--trial` salt** and the **same `--comparison-id`** to both runs:

```bash
OUT_DIR="$(pwd)/benchmarks/sparkmodelbench/runs/$(date -u +%Y%m%dT%H%M%SZ)-dsv41-tp4-baseline"
mkdir -p "$(dirname "$OUT_DIR")"

# Example: full 7-lane run (add --portable if preflight flagged chat-only)
python3 "$SPARKMODELBENCH_DIR/run.py" \
  --base-url http://dgx5:8210 \
  --model DeepSeek-V4.1-Flash-1214-BLACKFOLDX \
  --metadata /path/to/appliance.json \
  --effort low \
  --lanes decode prefill c4 quality needles fidelity concurrency \
  --out "$OUT_DIR"
```

For fast RL iterations, restrict `--lanes`, e.g. `--lanes decode c4 needles` or `--lanes decode prefill c4 fidelity concurrency`.

---

## Step 4: Score Locally & Compute RL Reward Delta (Never Posts)

Run [scripts/score_local.py](./scripts/score_local.py) to compile the run against the local `$SPARKMODELBENCH_DIR` leaderboard using the **exact upstream `leaderboard/build.py` scoring engine** inside an isolated temporary overlay (zero edits to `$SPARKMODELBENCH_DIR`, zero network/git writes):

```bash
python3 .agents/skills/sparkmodelbench/scripts/score_local.py \
  --bench-repo "$SPARKMODELBENCH_DIR" \
  --run-dir "$OUT_DIR" \
  --preset dsv41-tp4 \
  --label "git-$(git rev-parse --short HEAD)" \
  --history benchmarks/sparkmodelbench/history.jsonl
```

`score_local.py` prints and records:
1. **Exact SparkIndex 2.3** (`total` / `total_exact`) and **Active-Pillar Subtotal** (fairly comparable even on partial fast-loop runs).
2. **Hypothetical Tier Rank** (`#k / N`) within `(model_family, tp_tier)` plus direct comparison against the #1 tier leader on every pillar.
3. **Badges & Missing-Evidence Gaps** (`native`, `lossy`, `incomplete`).
4. **RL Attribution Delta** (`+Δ` / `-Δ` vs previous run in `history.jsonl` or explicit `--baseline`):
   - Per-pillar and per-subscore changes
   - Quality task flips (pass/fail + wall time vs tier median)
   - Needle depth pass-rate changes & ΔNLL drift
   - Automatic **KEEP / REVERT / MIXED** signal and **Top 3 Highest-Leverage Points Left on the Table** (your next RL action gradient).

### RL Iteration Protocol

When iterating in an optimization loop:
1. **Fix the control variables:** same hardware, same clock cap, same `--effort`, same `--trial` (for direct A/B), same lane subset.
2. **Protect quality & fidelity first (hard guardrail):** Treat any drop in `quality` task passes, `decode_gates`, `needles`, or ΔNLL > `+0.015` nats (yellow Lossy threshold) as a **regression** even if decode tok/s rises.
3. **Follow the largest point gradient:** Prioritize missing points in order of effort-to-points (e.g., broken/missing API lanes or C4 stalls often yield +5–15 pts vs +0.3 pts from a micro-kernel tweak).
4. **Confirm winners with a full 7-lane run** before claiming an overall SparkIndex improvement.

---

## Step 5 (Opt-In Only): Stage a Verified Leaderboard PR

**Skip this step completely unless the user explicitly asks to publish.**

Only publish runs that are:
- Complete (all 7 lanes or explicitly justified scope, `errors == {}` in `result.json`)
- Verified against `SHA256SUMS` (`result.json` strictly unedited)
- Honest on precision metadata (`checkpoint_use`, `precision.target`, `precision.kv`, `precision_note`, `precision_source`, `gpu_clock_capped`)

Stage and validate locally with [scripts/prepare_submission.py](./scripts/prepare_submission.py):

```bash
python3 .agents/skills/sparkmodelbench/scripts/prepare_submission.py \
  --bench-repo "$SPARKMODELBENCH_DIR" \
  --run-dir "$OUT_DIR" \
  --preset dsv41-tp4 \
  --slug deepseek-v41-flash-1214-blackfold-v010-tp4 \
  --engine-display "Blackfold.cpp v0.1.0 (1214 native, TP=4)" \
  --checkpoint-use modified \
  --precision-target native \
  --precision-kv fp8 \
  --source-url "https://github.com/..." \
  --notes "..."
```

The script validates `SHA256SUMS`, writes `entry.json`, copies unedited receipts into `leaderboard/runs/<slug>/`, runs `python3 -m unittest test_protocol.py` and `python3 leaderboard/build.py --check`, and **stops before pushing or opening a PR**. Present the validation summary and exact `git` / `gh pr create` commands for the user to approve before anything leaves the machine.
