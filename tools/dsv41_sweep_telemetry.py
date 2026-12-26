#!/usr/bin/env python3
"""Thermal-guarded telemetry writer for DeepSeek-V4.1 GB10 overnight kernel sweeps.

Emits:
  1. watchdog.log lines compatible with ~/dev/tokenmaxxing `parse_watchdog_line()`:
       HH:MM:SS dt=<sec>s rows=<completed> temps=[<t0> ] pwr=[<p0> ] maxT=<t0>C state=<state>
  2. Atomic status.json (tmp + os.replace) compatible with ~/dev/tokenmaxxing `parse_cook_status()`.
  3. Thermal guard <= 80C: OK (<76C), THROTTLE (>=76C), PAUSE (>=79C).

Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


THROTTLE_TEMP_C = 76.0
PAUSE_TEMP_C = 79.0


def query_gpu_telemetry() -> tuple[list[float], list[float]]:
    """Return (temps_c, power_w) from nvidia-smi; empty lists if unavailable."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return [], []
    if proc.returncode != 0:
        return [], []

    temps: list[float] = []
    powers: list[float] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 1:
            try:
                temps.append(float(parts[0]))
            except ValueError:
                pass
        if len(parts) >= 2:
            try:
                powers.append(float(parts[1]))
            except ValueError:
                # Some GB10 / unified-SoC drivers report [N/A] for board power; emit 0.0 placeholder
                powers.append(0.0)
    return temps, powers


def classify_thermal_state(temps_c: list[float]) -> tuple[str, float]:
    """Return (state, max_temp_c) with <=80C guard: OK / THROTTLE (>=76C) / PAUSE (>=79C)."""
    if not temps_c:
        return "OK", 0.0
    max_t = max(temps_c)
    if max_t >= PAUSE_TEMP_C:
        return "PAUSE", max_t
    if max_t >= THROTTLE_TEMP_C:
        return "THROTTLE", max_t
    return "OK", max_t


def format_watchdog_line(
    dt_secs: int,
    completed: int,
    temps_c: list[float],
    power_w: list[float],
    state: str,
    max_t: float,
    now: datetime.datetime | None = None,
) -> str:
    ts = (now or datetime.datetime.now()).strftime("%H:%M:%S")
    t_str = "".join(f"{int(round(t))} " for t in temps_c)
    p_str = "".join(f"{p:.2f} " for p in power_w)
    return (
        f"{ts} dt={max(0, int(dt_secs))}s rows={max(0, int(completed))} "
        f"temps=[{t_str}] pwr=[{p_str}] maxT={int(round(max_t))}C state={state}"
    )


def append_watchdog_line(watchdog_path: Path, line: str) -> None:
    watchdog_path.parent.mkdir(parents=True, exist_ok=True)
    with watchdog_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()


def write_status_atomic(status_path: Path, payload: dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = status_path.with_name(f"{status_path.name}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, status_path)


def derive_metrics_from_sweep(sweep_json_path: Path | None) -> tuple[dict[str, Any], float, float]:
    """Load optional blackfold_dsv41_sweep JSON and derive summary metrics + tok/s estimates."""
    if sweep_json_path is None or not sweep_json_path.exists():
        return {}, 0.0, 0.0
    try:
        raw = json.loads(sweep_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, 0.0, 0.0

    metrics: dict[str, Any] = {
        "gpu": raw.get("gpu", ""),
        "sm": raw.get("sm", ""),
        "all_ok": bool(raw.get("all_ok", False)),
    }
    gen_tok_s = 0.0
    total_tok_s = 0.0

    moe = raw.get("moe")
    if isinstance(moe, dict):
        metrics["moe_direct_cg4_ms"] = moe.get("direct_cg4_ms", 0.0)
        metrics["moe_direct_cg4_tflops"] = moe.get("direct_cg4_tflops", 0.0)
        metrics["moe_pair_ms"] = moe.get("pair_ms", 0.0)
        metrics["moe_subprof"] = moe.get("subprof", {})
        metrics["moe_sqnr_vs_pair_db"] = moe.get("sqnr_vs_pair_db", 0.0)
        cg4_ms = float(moe.get("direct_cg4_ms") or 0.0)
        if cg4_ms > 0.0:
            # Projected 16K prefill tok/s across 40 MoE layers alone (useful relative speed proxy)
            total_tok_s = round(16384.0 / (cg4_ms * 40.0 / 1000.0), 2)

    sa = raw.get("sa")
    if isinstance(sa, dict):
        metrics["sa_sqnr_db"] = sa.get("sqnr_db", 0.0)
        for c in sa.get("cases", []):
            if c.get("rows") == 16384 and c.get("n_idx") == 512:
                metrics["sa_16k_idx512_ms"] = c.get("ms", 0.0)

    dense = raw.get("dense")
    if isinstance(dense, dict):
        metrics["dense_attn_in_ms"] = dense.get("attn_in_ms", 0.0)
        metrics["dense_attn_out_ms"] = dense.get("attn_out_ms", 0.0)
        metrics["dense_total_ms"] = dense.get("total_ms", 0.0)
        metrics["dense_sqnr_db"] = dense.get("sqnr_db", 0.0)

    decode = raw.get("decode")
    if isinstance(decode, dict):
        metrics["decode_sqnr_db"] = decode.get("sqnr_db", 0.0)
        for row in decode.get("rows", []):
            if row.get("r") == 16:
                x40_ms = float(row.get("x40_ms") or 0.0)
                if x40_ms > 0.0:
                    gen_tok_s = round(16.0 / (x40_ms / 1000.0), 2)
                metrics["decode_r16_x40_ms"] = x40_ms
            elif row.get("r") == 32:
                metrics["decode_r32_x40_ms"] = row.get("x40_ms", 0.0)

    hc = raw.get("hc")
    if isinstance(hc, dict):
        metrics["hc_ms"] = hc.get("ms", 0.0)
        metrics["hc_gbs"] = hc.get("gbs", 0.0)

    return metrics, gen_tok_s, total_tok_s


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DSV41 GB10 overnight sweep telemetry & thermal guard.")
    p.add_argument("--out-dir", type=Path, default=None, help="Directory for status.json & watchdog.log")
    p.add_argument("--status-path", type=Path, default=None, help="Explicit path to status.json")
    p.add_argument("--watchdog-path", type=Path, default=None, help="Explicit path to watchdog.log")
    p.add_argument("--sweep-json", type=Path, default=None, help="Optional blackfold_dsv41_sweep JSON output")
    p.add_argument("--wave", type=int, default=0)
    p.add_argument("--elapsed-s", type=float, default=0.0)
    p.add_argument("--target-total", type=int, default=100)
    p.add_argument("--completed", type=int, default=0)
    p.add_argument("--verified", type=int, default=0)
    p.add_argument("--first-shot", type=int, default=0)
    p.add_argument("--repaired", type=int, default=0)
    p.add_argument("--gen-tok-s", type=float, default=None)
    p.add_argument("--total-tok-s", type=float, default=None)
    p.add_argument("--model", type=str, default="DeepSeek-V4.1-Flash-1214-GB10-Sweep")
    p.add_argument("--verifier", type=str, default="blackfold_dsv41_sweep+sqnr")
    p.add_argument("--final", action="store_true", help="Mark run final=true in status.json")
    p.add_argument(
        "--check-thermal",
        action="store_true",
        help="Only check nvidia-smi thermal state (prints OK/THROTTLE/PAUSE and exits 0/2/3)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    temps_c, power_w = query_gpu_telemetry()
    state, max_t = classify_thermal_state(temps_c)

    if args.check_thermal:
        print(f"{state} maxT={max_t:.1f}C temps={temps_c} pwr={power_w}")
        if state == "PAUSE":
            return 3
        if state == "THROTTLE":
            return 2
        return 0

    out_dir = args.out_dir or Path(".")
    status_path = args.status_path or (out_dir / "status.json")
    watchdog_path = args.watchdog_path or (out_dir / "watchdog.log")

    elapsed_s = max(0.0, float(args.elapsed_s))
    completed = max(0, int(args.completed))
    verified = max(0, int(args.verified))
    first_shot = max(0, int(args.first_shot))
    repaired = max(0, int(args.repaired))
    target_total = max(0, int(args.target_total))

    verify_rate = (verified / completed) if completed > 0 else 0.0
    mins = elapsed_s / 60.0 if elapsed_s > 0.0 else 0.0
    tasks_per_min = (completed / mins) if mins > 0.0 else 0.0
    verified_per_min = (verified / mins) if mins > 0.0 else 0.0

    sweep_metrics, derived_gen_tps, derived_tot_tps = derive_metrics_from_sweep(args.sweep_json)
    sweep_metrics["thermal_state"] = state
    sweep_metrics["max_temp_c"] = round(max_t, 1)
    if temps_c:
        sweep_metrics["temps_c"] = temps_c
    if power_w:
        sweep_metrics["power_w"] = power_w

    gen_tok_s = float(args.gen_tok_s) if args.gen_tok_s is not None else derived_gen_tps
    total_tok_s = float(args.total_tok_s) if args.total_tok_s is not None else derived_tot_tps

    status_payload: dict[str, Any] = {
        "final": bool(args.final),
        "wave": int(args.wave),
        "elapsed_s": round(elapsed_s, 2),
        "target_total": target_total,
        "completed": completed,
        "verified": verified,
        "first_shot": first_shot,
        "repaired": repaired,
        "verify_rate": round(verify_rate, 4),
        "tasks_per_min": round(tasks_per_min, 3),
        "verified_per_min": round(verified_per_min, 3),
        "gen_tok_s": round(gen_tok_s, 2),
        "total_tok_s": round(total_tok_s, 2),
        "model": args.model,
        "verifier": args.verifier,
        "metrics": sweep_metrics,
    }

    wd_line = format_watchdog_line(
        dt_secs=int(round(elapsed_s)),
        completed=completed,
        temps_c=temps_c,
        power_w=power_w,
        state=state,
        max_t=max_t,
    )
    append_watchdog_line(watchdog_path, wd_line)
    write_status_atomic(status_path, status_payload)
    print(f"THERMAL={state} maxT={max_t:.1f}C | {wd_line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
