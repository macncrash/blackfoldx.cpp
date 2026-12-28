#!/usr/bin/env python3
"""Opt-in SparkModelBench leaderboard PR staging & local validation helper.

Stages an unedited result.json (+ optional concurrency.json, fidelity.json, CARD.md,
SHA256SUMS) and a validated entry.json into <bench-repo>/leaderboard/runs/<slug>/,
verifies SHA256SUMS, and runs upstream test_protocol.py + leaderboard/build.py --check.

NEVER commits, NEVER pushes, NEVER opens a PR automatically.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

SKILL_DIR = Path(__file__).resolve().parent.parent
PRESETS_PATH = SKILL_DIR / "resources" / "presets.json"
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,80}$")


def verify_sha256sums(run_dir: Path) -> tuple[bool, list[str]]:
    sums_file = run_dir / "SHA256SUMS"
    if not sums_file.is_file():
        return False, ["SHA256SUMS not found in run directory"]
    mismatches = []
    for line in sums_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected, rel = parts[0], parts[1].strip()
        target = run_dir / rel
        if not target.is_file():
            mismatches.append(f"missing {rel}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(f"checksum mismatch: {rel}")
    return not mismatches, mismatches


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench-repo", type=Path, required=True, help="Path to local sparkmodelbench fork/checkout")
    p.add_argument("--run-dir", type=Path, required=True, help="Output directory produced by run.py")
    p.add_argument("--preset", required=True, help="Preset from resources/presets.json")
    p.add_argument("--slug", required=True, help="Leaderboard directory/entry ID (lowercase alphanumeric + hyphens)")
    p.add_argument("--engine-display", required=True, help="Display name for leaderboard, e.g. 'Blackfold.cpp v0.1.0 (TP=4)'")
    p.add_argument("--checkpoint-use", required=True, choices=["as_shipped", "modified", "unknown"])
    p.add_argument("--precision-target", required=True, choices=["native", "reduced", "unknown"])
    p.add_argument("--precision-kv", required=True,
                   choices=["bf16", "fp16", "exact", "bf12", "fp8", "int8", "int4", "nvfp4", "other-reduced", "unknown"])
    p.add_argument("--precision-short", help="Short precision summary override")
    p.add_argument("--precision-detail", help="Detailed precision description override")
    p.add_argument("--precision-note", default="", help="Optional precision disclosure note")
    p.add_argument("--precision-source", default="", help="Optional https:// link to precision evidence")
    p.add_argument("--build-revision", default="", help="Optional 40-char git commit or sha256:<64-hex> binary digest override")
    p.add_argument("--source-url", required=True, help="https:// link to reproducible engine commit/release")
    p.add_argument("--notes", required=True, help="Concise factual run summary")
    p.add_argument("--date", default=dt.date.today().isoformat(), help="YYYY-MM-DD run date")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing staged slug directory")
    p.add_argument("--allow-errors", action="store_true", help="Allow staging even if result.json has lane errors")
    p.add_argument("--skip-unit-tests", action="store_true", help="Skip unittest test_protocol.py (still runs leaderboard/build.py --check)")
    args = p.parse_args()

    if not SLUG_RE.match(args.slug):
        raise SystemExit(f"Invalid slug '{args.slug}': use lowercase letters, digits, and hyphens.")
    if not args.source_url.startswith("https://"):
        raise SystemExit("--source-url must start with https://")
    if args.precision_source and not args.precision_source.startswith("https://"):
        raise SystemExit("--precision-source must start with https://")

    presets = json.loads(PRESETS_PATH.read_text())
    if args.preset not in presets:
        raise SystemExit(f"Unknown preset '{args.preset}'. Available: {', '.join(sorted(presets))}")

    bench_repo = args.bench_repo.resolve()
    run_dir = args.run_dir.resolve()
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        raise SystemExit(f"Missing {result_path}")

    ok_sha, sha_errs = verify_sha256sums(run_dir)
    if not ok_sha:
        raise SystemExit("SHA256SUMS verification failed (never edit result.json): " + "; ".join(sha_errs))

    result = json.loads(result_path.read_text())
    if result.get("errors") and not args.allow_errors:
        raise SystemExit(
            f"result.json contains lane errors: {result['errors']}. "
            "Re-run cleanly or pass --allow-errors to stage anyway."
        )

    entry = json.loads(json.dumps(presets[args.preset]["entry_defaults"]))
    entry["id"] = args.slug
    entry["date"] = args.date
    entry["engine_display"] = args.engine_display
    entry["checkpoint_use"] = args.checkpoint_use
    entry["precision"] = {"target": args.precision_target, "kv": args.precision_kv}
    if args.precision_short:
        entry["precision_short"] = args.precision_short
    if args.precision_detail:
        entry["precision_detail"] = args.precision_detail
    if args.precision_note:
        entry["precision_note"] = args.precision_note
    if args.precision_source:
        entry["precision_source"] = args.precision_source
    if args.build_revision:
        entry["build_revision"] = args.build_revision
    entry["provenance"] = "community"
    entry["source_url"] = args.source_url
    entry["card_url"] = f"https://github.com/Enntity/sparkmodelbench/blob/main/leaderboard/runs/{args.slug}/CARD.md"
    entry["notes"] = args.notes

    appliance = result.get("appliance") or {}
    for clock_key in ("gpu_clock_capped", "gpu_clock_limit_mhz"):
        if clock_key in appliance:
            entry[clock_key] = appliance[clock_key]

    dest_dir = bench_repo / "leaderboard" / "runs" / args.slug
    if dest_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{dest_dir} already exists (pass --overwrite to replace)")
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True)

    (dest_dir / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    copied = ["entry.json"]
    rel_paths: list[str] = ["SHA256SUMS"]
    for line in (run_dir / "SHA256SUMS").read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            rel_paths.append(parts[1].strip())
    for extra in ("result.json", "concurrency.json", "fidelity.json", "CARD.md", "rigmark.json", "rigmark.card.txt"):
        if extra not in rel_paths:
            rel_paths.append(extra)
    for rel in rel_paths:
        src = run_dir / rel
        if src.is_file():
            dst = dest_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel)

    ok_dest, dest_errs = verify_sha256sums(dest_dir)
    if not ok_dest:
        raise SystemExit("Staged SHA256SUMS verification failed: " + "; ".join(dest_errs))

    print(f"Staged {args.slug} -> {dest_dir}")
    print(f"  Files ({len(copied)}): {', '.join(copied[:10])}{' ...' if len(copied) > 10 else ''}")

    print("\nRunning upstream leaderboard/build.py --check...")
    r1 = subprocess.run([sys.executable, "leaderboard/build.py", "--check"], cwd=bench_repo)
    if r1.returncode != 0:
        return r1.returncode

    if not args.skip_unit_tests:
        print("\nRunning upstream protocol unit tests...")
        r2 = subprocess.run([sys.executable, "-m", "unittest", "test_protocol.py"], cwd=bench_repo)
        if r2.returncode != 0:
            return r2.returncode

    print("\nVALIDATION PASSED. Nothing was committed, pushed, or posted.")
    print("If you want to publish this run as a PR to Enntity/sparkmodelbench, run manually:")
    print(f"  cd {bench_repo}")
    print(f"  git checkout -b submit/{args.slug}")
    print(f"  git add leaderboard/runs/{args.slug}")
    print(f"  git commit -m 'Add {args.engine_display} ({args.slug})'")
    print(f"  git push -u origin submit/{args.slug}")
    print("  gh pr create --repo Enntity/sparkmodelbench --fill")
    return 0


if __name__ == "__main__":
    sys.exit(main())
