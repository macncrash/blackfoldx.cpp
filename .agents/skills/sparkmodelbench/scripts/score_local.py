#!/usr/bin/env python3
"""Offline/local SparkIndex 2.3 scorer & RL reward-delta analyzer.

Overlays a local run directory onto a local Enntity/sparkmodelbench checkout in a
temporary directory (ZERO edits to sparkmodelbench, ZERO git pushes/PRs), runs the
exact upstream leaderboard/build.py scoring formula, compares against the tier leader
and the previous local run in history.jsonl, and outputs actionable RL attribution.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SKILL_DIR = Path(__file__).resolve().parent.parent
PRESETS_PATH = SKILL_DIR / "resources" / "presets.json"

PILLAR_MAX = {
    "quality": 25.0,
    "fidelity": 20.0,
    "c4": 20.0,
    "prefill": 15.0,
    "decode": 12.0,
    "concurrency": 8.0,
}

# Maps SparkIndex pillar -> which result.json requested lanes contribute to it.
PILLAR_LANES = {
    "quality": ("quality", "decode"),
    "fidelity": ("needles", "fidelity"),
    "c4": ("c4",),
    "prefill": ("prefill",),
    "decode": ("decode",),
    "concurrency": ("concurrency",),
}


def find_bench_repo(explicit: Path | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(explicit)
    env = os.getenv("SPARKMODELBENCH_DIR")
    if env:
        candidates.append(Path(env))
    candidates.extend([
        Path.home() / "dev" / "sparkmodelbench",
        Path.cwd() / "third_party" / "sparkmodelbench",
        Path.cwd().parent / "sparkmodelbench",
    ])
    for c in candidates:
        if (c / "leaderboard" / "build.py").is_file():
            return c.resolve()
    raise SystemExit(
        "Could not locate sparkmodelbench checkout. Pass --bench-repo PATH or set SPARKMODELBENCH_DIR."
    )


def infer_kv_from_appliance(appliance: dict, default_kv: str) -> str:
    raw = str(appliance.get("kv_cache_dtype", "")).strip().lower()
    for prefix, mapped in (
        ("bf16", "bf16"),
        ("fp16", "fp16"),
        ("f16", "fp16"),
        ("bf12", "bf12"),
        ("fp8", "fp8"),
        ("int8", "int8"),
        ("q8", "int8"),
        ("int4", "int4"),
        ("nvfp4", "nvfp4"),
    ):
        if raw.startswith(prefix) and (len(raw) == len(prefix) or raw[len(prefix)] in " _/(,"):
            return mapped
    return default_kv


def build_local_entry(
    slug: str,
    result: dict,
    preset_name: str | None,
    entry_override_path: Path | None,
    label: str | None,
) -> dict:
    if entry_override_path:
        entry = json.loads(entry_override_path.read_text())
        entry["id"] = slug
        return entry

    presets = json.loads(PRESETS_PATH.read_text())
    if not preset_name or preset_name not in presets:
        raise SystemExit(
            f"Provide --preset ({', '.join(sorted(presets))}) or --entry-json PATH."
        )
    entry = json.loads(json.dumps(presets[preset_name]["entry_defaults"]))
    entry["id"] = slug
    entry["date"] = dt.date.today().isoformat()
    if label:
        entry["engine_display"] = f"{entry['engine_display']} [{label}]"

    appliance = result.get("appliance") or {}
    # Ensure local scoring never trips policy.py's kv_cache_dtype consistency check
    # when experimenting with different KV dtypes on the same preset.
    inferred_kv = infer_kv_from_appliance(appliance, entry["precision"]["kv"])
    entry["precision"]["kv"] = inferred_kv
    for clock_key in ("gpu_clock_capped", "gpu_clock_limit_mhz"):
        if clock_key in appliance:
            entry[clock_key] = appliance[clock_key]
    return entry


def load_upstream_build(bench_repo: Path):
    lb_dir = str(bench_repo / "leaderboard")
    if lb_dir not in sys.path:
        sys.path.insert(0, lb_dir)
    spec = importlib.util.spec_from_file_location("smb_build", bench_repo / "leaderboard" / "build.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def compile_with_overlay(bench_repo: Path, run_dir: Path, entry: dict) -> dict:
    build_mod = load_upstream_build(bench_repo)
    slug = entry["id"]
    upstream_runs = bench_repo / "leaderboard" / "runs"

    with tempfile.TemporaryDirectory(prefix="smb-local-score-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "protocol.json").symlink_to(bench_repo / "protocol.json")
        (tmp_path / "fidelity_corpus.json").symlink_to(bench_repo / "fidelity_corpus.json")
        lb_tmp = tmp_path / "leaderboard"
        lb_tmp.mkdir()
        (lb_tmp / "nll_references.json").symlink_to(bench_repo / "leaderboard" / "nll_references.json")
        shadow_runs = lb_tmp / "runs"
        shadow_runs.mkdir()

        for child in upstream_runs.iterdir():
            if child.is_dir() and child.name != slug:
                (shadow_runs / child.name).symlink_to(child)

        cand_dir = shadow_runs / slug
        cand_dir.mkdir()
        (cand_dir / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
        for fname in ("result.json", "concurrency.json", "fidelity.json", "quality_review.json"):
            src = run_dir / fname
            if src.is_file():
                (cand_dir / fname).symlink_to(src.resolve())

        out_json = tmp_path / "site" / "data" / "leaderboard.json"
        orig_root = build_mod.ROOT
        orig_runs_dir = build_mod.RUNS_DIR
        orig_out_path = build_mod.OUT_PATH
        try:
            build_mod.ROOT = tmp_path
            build_mod.RUNS_DIR = shadow_runs
            build_mod.OUT_PATH = out_json
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = build_mod.build(check_only=False)
            if rc != 0:
                raise SystemExit(f"Upstream leaderboard/build.py validation failed (exit {rc}).")
            return json.loads(out_json.read_text())
        finally:
            build_mod.ROOT = orig_root
            build_mod.RUNS_DIR = orig_runs_dir
            build_mod.OUT_PATH = orig_out_path


def git_short_rev() -> str:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return f"{rev}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def active_pillar_subtotal(composite: dict, requested_lanes: list[str]) -> tuple[float, float, list[str]]:
    req = set(requested_lanes)
    active = []
    got = 0.0
    possible = 0.0
    sub = composite["subscores"]
    # Exact subscore-level accounting so partial runs (e.g., decode+c4+needles) are scored cleanly.
    if "quality" in req:
        active.append("quality_tasks(20)")
        got += sub["task_checks"] + sub["task_speed"]
        possible += 20.0
    if "decode" in req:
        active.append("decode+gates(17)")
        got += sub["decode_gates"] + composite["pillars"]["decode"]
        possible += 17.0
    if "needles" in req:
        active.append("needles(12)")
        got += sub["needles"]
        possible += 12.0
    if "fidelity" in req:
        active.append("fidelity(8)")
        got += sub["fidelity_short"] + sub["fidelity_32k"]
        possible += 8.0
    if "c4" in req:
        active.append("c4(20)")
        got += composite["pillars"]["c4"]
        possible += 20.0
    if "prefill" in req:
        active.append("prefill(15)")
        got += composite["pillars"]["prefill"]
        possible += 15.0
    if "concurrency" in req:
        active.append("concurrency(8)")
        got += composite["pillars"]["concurrency"]
        possible += 8.0
    return round(got, 4), round(possible, 1), active


def top_missing_points(composite: dict, requested_lanes: list[str]) -> list[tuple[str, float, float, float]]:
    sub = composite["subscores"]
    pil = composite["pillars"]
    req = set(requested_lanes)
    items = [
        ("quality.task_checks", sub["task_checks"], 16.0, "quality" in req),
        ("quality.task_speed", sub["task_speed"], 4.0, "quality" in req),
        ("decode.gates", sub["decode_gates"], 5.0, "decode" in req),
        ("needles.2hop", sub["needles"], 12.0, "needles" in req),
        ("fidelity.short_nll", sub["fidelity_short"], 4.0, "fidelity" in req),
        ("fidelity.long_32k_nll", sub["fidelity_32k"], 4.0, "fidelity" in req),
        ("c4.wall", sub["c4_wall"], 17.0 if sub.get("c4_always_thinking") else 14.0, "c4" in req),
        ("c4.gap", sub["c4_gap"], 0.0 if sub.get("c4_always_thinking") else 3.0, "c4" in req),
        ("c4.complete", sub["c4_complete"], 3.0, "c4" in req),
        ("prefill.cold", sub["cold_prefill"], 9.0, "prefill" in req),
        ("prefill.replay", sub["replay"], 6.0, "prefill" in req),
        ("decode.geomean", pil["decode"], 12.0, "decode" in req),
        ("concurrency.c4_c8", pil["concurrency"], 8.0, "concurrency" in req),
    ]
    gaps = []
    for name, got, cap, was_run in items:
        if not was_run or cap <= 0:
            continue
        missing = round(max(0.0, cap - got), 2)
        if missing >= 0.05:
            gaps.append((name, round(got, 2), cap, missing))
    gaps.sort(key=lambda x: -x[3])
    return gaps


def load_last_baseline(history_path: Path, model_family: str, tp_tier: str) -> dict | None:
    if not history_path.is_file():
        return None
    last = None
    for line in history_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("model_family") == model_family and row.get("tp_tier") == tp_tier:
            last = row
    return last


def evaluate_rl_verdict(curr: dict, prev: dict) -> tuple[str, list[str]]:
    reasons = []
    guardrail_hit = False

    cq = curr["metrics"]["quality"]["passed"]
    pq = prev["metrics"]["quality"]["passed"]
    if curr["metrics"]["quality"]["total"] and prev["metrics"]["quality"]["total"] and cq < pq:
        guardrail_hit = True
        reasons.append(f"Quality regression: {pq} -> {cq} passed tasks")

    cg = curr["metrics"]["gates_passed"]
    pg = prev["metrics"]["gates_passed"]
    if curr["metrics"]["gates_total"] and prev["metrics"]["gates_total"] and cg < pg:
        guardrail_hit = True
        reasons.append(f"Decode gate regression: {pg} -> {cg}")

    cn = (curr["metrics"].get("needles") or {}).get("passed")
    pn = (prev["metrics"].get("needles") or {}).get("passed")
    if cn is not None and pn is not None and cn < pn:
        guardrail_hit = True
        reasons.append(f"Needles regression: {pn} -> {cn}")

    cf = curr["metrics"].get("fidelity") or {}
    for k in ("short_delta_nll", "long_32k_delta_nll"):
        d = cf.get(k)
        if isinstance(d, (int, float)) and d > 0.015:
            guardrail_hit = True
            reasons.append(f"Fidelity {k} = +{d:.4f} nats (> +0.015 tolerance)")

    delta_active = curr["active_subtotal"] - prev["active_subtotal"]
    delta_total = curr["composite"]["total_exact"] - prev["composite"]["total_exact"]
    same_lanes = set(curr["requested_lanes"]) == set(prev["requested_lanes"])
    primary_delta = delta_active if same_lanes else delta_total

    if guardrail_hit:
        return "REVERT / INVESTIGATE (GUARDRAIL)", reasons
    if primary_delta >= 0.25:
        reasons.append(f"+{primary_delta:.2f} pts improvement with all guardrails clean")
        return "KEEP", reasons
    if primary_delta <= -0.25:
        reasons.append(f"{primary_delta:.2f} pts net score drop")
        return "REVERT", reasons
    reasons.append(f"Within noise band ({primary_delta:+.2f} pts)")
    return "NEUTRAL", reasons


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench-repo", type=Path, help="Path to local Enntity/sparkmodelbench checkout")
    p.add_argument("--run-dir", type=Path, required=True, help="Output directory from run.py containing result.json")
    p.add_argument("--preset", help="Preset from resources/presets.json (e.g. dsv41-tp4, glm53-tp2, qwen4-tp1, inkling2-mini-tp1)")
    p.add_argument("--entry-json", type=Path, help="Optional custom entry.json override")
    p.add_argument("--label", help="Experiment tag (e.g. m5-roce-overlap-v2)")
    p.add_argument("--baseline", type=Path, help="Explicit previous score JSON to diff against")
    p.add_argument("--history", type=Path, default=Path("benchmarks/sparkmodelbench/history.jsonl"),
                   help="Local append-only RL history JSONL (never published)")
    p.add_argument("--no-record", action="store_true", help="Do not append this run to --history")
    p.add_argument("--json-out", type=Path, help="Write full structured score report JSON")
    args = p.parse_args()

    bench_repo = find_bench_repo(args.bench_repo)
    run_dir = args.run_dir.resolve()
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        raise SystemExit(f"Missing {result_path}")
    result = json.loads(result_path.read_text())

    slug = f"local-candidate-{run_dir.name}"
    entry = build_local_entry(slug, result, args.preset, args.entry_json, args.label)
    compiled = compile_with_overlay(bench_repo, run_dir, entry)

    cand = next(r for r in compiled["runs"] if r["id"] == slug)
    tier_peers = [
        r for r in compiled["runs"]
        if r["model_family"] == cand["model_family"]
        and r["tp_tier"] == cand["tp_tier"]
        and r["is_current_best"]
    ]
    tier_peers.sort(key=lambda r: (-r["composite"]["total_exact"], r["id"]))
    rank = next(i + 1 for i, r in enumerate(tier_peers) if r["id"] == slug)
    leader = tier_peers[0] if tier_peers else cand

    requested_lanes = result.get("requested") or list((result.get("lanes") or {}).keys())
    active_got, active_possible, active_desc = active_pillar_subtotal(cand["composite"], requested_lanes)
    missing = top_missing_points(cand["composite"], requested_lanes)

    record = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "label": args.label or run_dir.name,
        "git_rev": git_short_rev(),
        "run_dir": str(run_dir),
        "model_family": cand["model_family"],
        "tp_tier": cand["tp_tier"],
        "portable": cand["portable"],
        "effort": cand["effort"],
        "requested_lanes": requested_lanes,
        "errors": cand["errors"],
        "rank": rank,
        "tier_total": len(tier_peers),
        "tier_leader": {
            "id": leader["id"],
            "engine_display": leader["engine_display"],
            "total": leader["composite"]["total"],
            "pillars": leader["composite"]["pillars"],
        },
        "active_subtotal": active_got,
        "active_possible": active_possible,
        "active_components": active_desc,
        "composite": cand["composite"],
        "badges": cand["badges"],
        "metrics": cand["metrics"],
    }

    prev = None
    if args.baseline:
        prev = json.loads(args.baseline.read_text())
    else:
        prev = load_last_baseline(args.history, cand["model_family"], cand["tp_tier"])

    verdict = None
    verdict_reasons = []
    if prev:
        verdict, verdict_reasons = evaluate_rl_verdict(record, prev)
        record["vs_baseline"] = {
            "baseline_label": prev.get("label"),
            "baseline_git_rev": prev.get("git_rev"),
            "delta_total_exact": round(cand["composite"]["total_exact"] - prev["composite"]["total_exact"], 4),
            "delta_active_subtotal": round(active_got - prev.get("active_subtotal", 0.0), 4),
            "delta_pillars": {
                k: round(cand["composite"]["pillars"][k] - prev["composite"]["pillars"][k], 2)
                for k in PILLAR_MAX
            },
            "verdict": verdict,
            "reasons": verdict_reasons,
        }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(record, indent=2) + "\n")

    if not args.no_record:
        args.history.parent.mkdir(parents=True, exist_ok=True)
        with args.history.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    # Human-readable terminal report
    comp = cand["composite"]
    print("=" * 76)
    print(f"LOCAL SPARKINDEX 2.3 SCORE  |  {cand['model_family']} · {cand['tp_tier']}  |  {record['label']}")
    print(f"Run dir: {run_dir}  |  git: {record['git_rev']}  |  portable={cand['portable']} effort={cand['effort']}")
    print("=" * 76)
    print(
        f"SparkIndex Total: {comp['total']:5.1f} / 100.0  (exact: {comp['total_exact']:.4f})   "
        f"Hypothetical Tier Rank: #{rank} / {len(tier_peers)}"
    )
    if active_possible < 100.0:
        print(f"Active-Lane Subtotal: {active_got:5.2f} / {active_possible:5.1f}  [{', '.join(active_desc)}]")
    print(f"Tier Leader (#1): {leader['engine_display']} ({leader['composite']['total']:.1f})")
    print(f"Badges: native={cand['badges']['native']}  lossy={cand['badges']['lossy']}  incomplete={bool(cand['badges']['incomplete'])}")
    if cand["badges"]["incomplete"]:
        print(f"  Incomplete evidence: {json.dumps(cand['badges']['incomplete'])}")
    if cand["errors"]:
        print(f"  LANE ERRORS: {json.dumps(cand['errors'])}")

    print("\nPillar Breakdown (You vs Tier #1 Leader):")
    print(f"  {'Pillar':14s} {'Yours':>7s} / {'Max':>4s}   {'#1':>6s}   {'Gap':>7s}" + (f"   {'Delta':>7s}" if prev else ""))
    for k, mx in PILLAR_MAX.items():
        yours = comp["pillars"][k]
        lval = leader["composite"]["pillars"][k]
        gap = yours - lval
        dstr = ""
        if prev:
            dv = yours - prev["composite"]["pillars"][k]
            dstr = f"   {dv:+7.2f}"
        print(f"  {k:14s} {yours:7.1f} / {mx:4.0f}   {lval:6.1f}   {gap:+7.1f}{dstr}")

    fid = cand["metrics"].get("fidelity") or {}
    if fid.get("supported"):
        print(
            f"\nPrompt NLL: short={fid.get('short_nll')} (Δ={fid.get('short_delta_nll')}) | "
            f"32K={fid.get('long_32k_nll')} (Δ={fid.get('long_32k_delta_nll')}, status={fid.get('long_32k_status')})"
        )
    elif "fidelity" in requested_lanes:
        print(f"\nPrompt NLL: UNSUPPORTED ({fid.get('reason', 'unknown')}) -> 3.6/8.0 convention allowance")

    ndl = cand["metrics"].get("needles")
    if ndl:
        depths_str = ", ".join(
            f"{d}:{v['passed']}/{v['total']}" if "passed" in v else f"{d}:skip"
            for d, v in sorted(ndl.get("depths", {}).items(), key=lambda x: int(x[0]))
        )
        print(f"2-Hop Needles: {ndl['passed']}/{ndl['total']}  ({depths_str})")

    q = cand["metrics"]["quality"]
    if q["total"]:
        failed = [t["task"] for t in q["tasks"] if not t["passed"]]
        slow = sorted(
            [t for t in q["tasks"] if t["passed"] and t.get("speed_fraction", 1.0) < 0.85],
            key=lambda t: t.get("speed_fraction", 1.0),
        )[:3]
        print(f"RigMark Quality: {q['passed']}/{q['total']} passed (wall={q['total_wall_s']}s)")
        if failed:
            print(f"  Failed tasks: {', '.join(failed)}")
        if slow:
            print("  Slowest passing tasks: " + ", ".join(
                f"{t['task']} ({t['wall_s']}s vs med {t.get('median_s')}s, spd={t['speed_fraction']:.2f})"
                for t in slow
            ))

    if missing:
        print("\nTop Highest-Leverage Points Left on the Table (Next RL Gradient):")
        for name, got, cap, gap in missing[:5]:
            print(f"  -{gap:5.2f} pts  {name:24s} ({got:.2f} / {cap:.1f})")

    if prev and verdict:
        print("\n" + "-" * 76)
        print(f"RL DELTA vs previous '{prev.get('label')}' ({prev.get('git_rev')}): {verdict}")
        print(
            f"  ΔTotal: {cand['composite']['total_exact'] - prev['composite']['total_exact']:+.4f}   "
            f"ΔActive: {active_got - prev.get('active_subtotal', 0.0):+.4f}"
        )
        for r in verdict_reasons:
            print(f"  * {r}")
        print("-" * 76)

    if not args.no_record:
        print(f"Recorded locally to {args.history} (nothing posted publicly).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
