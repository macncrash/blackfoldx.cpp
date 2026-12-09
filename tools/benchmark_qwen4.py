#!/usr/bin/env python3
"""Minimal zero-dependency OpenAI HTTP/SSE benchmark & greedy exactness harness for Blackfold."""

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request

PROMPTS = [
    ("code", "Write a concise Python function implementing iterative binary search and explain its complexity."),
    ("math", "A train leaves at 9:15 AM at 72 km/h. Another leaves at 10:15 AM from the same station at 108 km/h. When and at what distance do they meet?"),
    ("prose", "Write two clear paragraphs explaining why unified memory bandwidth shapes Mixture-of-Experts decode latency."),
    ("struct", "Return a JSON object with keys model, arch, layers, active_experts for Qwen4-35B-A3B."),
]

# Basalt Qwen4-35B-A3B greedy decode reference (tok/s).
BASALT_MEAN_TPS = 148.68
BASALT_CODE_TPS = 186.3

_FLOAT = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
_TELEM = {
    "avg_accept": re.compile(rf"\bavg_accept\s*[=:]\s*{_FLOAT}"),
    "accepted": re.compile(r"\baccepted\s*[=:]\s*(\d+)"),
    "rounds": re.compile(r"\brounds\s*[=:]\s*(\d+)"),
    "load_ms": re.compile(rf"\bload_ms\s*[=:]\s*{_FLOAT}"),
}
_ID_LINE = re.compile(
    r"\b(token_ids|out_ids|generated_ids|first_16_ids|ids)\s*=\s*([0-9]+(?:\s*,\s*[0-9]+)*)"
)
_DECODE = re.compile(
    r"decode:\s*(\d+)\s+tok\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)"
)


def run_prompt(url: str, model: str, prompt: str, max_tokens: int, session_id: str):
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-Session-Id": session_id,
        },
        method="POST",
    )
    t0 = time.perf_counter()
    first_t = None
    chunks = 0
    text_parts = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            now = time.perf_counter()
            if first_t is None:
                first_t = now
            obj = json.loads(data)
            delta = obj.get("choices", [{}])[0].get("delta", {})
            content = delta.get("content") or ""
            if content:
                chunks += 1
                text_parts.append(content)
    t1 = time.perf_counter()
    ttft_ms = ((first_t or t1) - t0) * 1000.0
    gen_s = max(t1 - (first_t or t0), 1e-6)
    return {
        "ttft_ms": ttft_ms,
        "total_s": t1 - t0,
        "chunks": chunks,
        "chunks_per_s": chunks / gen_s,
        "text": "".join(text_parts),
    }


def parse_cli_output(stdout: str, stderr: str):
    telem = {}
    ids = {}
    decode_tps = None
    decode_tokens = None
    decode_ms = None
    for line in stderr.splitlines():
        for key, rx in _TELEM.items():
            m = rx.search(line)
            if not m:
                continue
            telem[key] = float(m.group(1)) if key in ("avg_accept", "load_ms") else int(m.group(1))
        m = _ID_LINE.search(line)
        if m:
            ids[m.group(1)] = [int(x) for x in m.group(2).replace(" ", "").split(",") if x]
        m = _DECODE.search(line)
        if m:
            decode_tokens = int(m.group(1))
            decode_ms = float(m.group(2))
            decode_tps = float(m.group(3))
    return {
        "stdout": stdout,
        "telemetry": telem,
        "ids": ids,
        "decode_tps": decode_tps,
        "decode_tokens": decode_tokens,
        "decode_ms": decode_ms,
    }


def acceptance_rate(telem):
    if "avg_accept" in telem:
        return float(telem["avg_accept"])
    rounds = telem.get("rounds")
    if rounds:
        return float(telem.get("accepted", 0)) / float(rounds)
    return None


def exact_match(serial, spec):
    if serial["stdout"] != spec["stdout"]:
        return False
    for key in serial["ids"].keys() & spec["ids"].keys():
        if serial["ids"][key] != spec["ids"][key]:
            return False
    return True


def cli_argv(args, prompt, speculative):
    cmd = [
        args.cli,
        "--model",
        args.model_dir,
        "--prompt",
        prompt,
        "--max-tokens",
        str(args.max_tokens),
    ]
    if args.w4a16_dense:
        cmd.append("--w4a16-dense")
    if speculative:
        if args.drafter:
            cmd.extend(["--drafter", args.drafter])
        if args.draft_block is not None:
            cmd.extend(["--draft-block", str(args.draft_block)])
        if args.shortlist is not None:
            cmd.extend(["--shortlist", str(args.shortlist)])
        if args.tap_mode:
            cmd.extend(["--tap-mode", args.tap_mode])
        if args.no_adaptive_w:
            cmd.append("--no-adaptive-w")
    return cmd


def run_cli(args, prompt, speculative):
    cmd = cli_argv(args, prompt, speculative)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    parsed = parse_cli_output(proc.stdout, proc.stderr)
    parsed["returncode"] = proc.returncode
    parsed["stderr"] = proc.stderr
    parsed["cmd"] = cmd
    return parsed


def _fmt_tps(value):
    return "n/a" if value is None else f"{value:.2f}"


def _basalt_note(spec_by_cat):
    rates = [v for v in spec_by_cat.values() if v is not None]
    parts = []
    if rates:
        mean = sum(rates) / len(rates)
        parts.append(f"mean {mean:.2f} tok/s vs Basalt {BASALT_MEAN_TPS:.2f} ({mean / BASALT_MEAN_TPS:.2f}x)")
    code = spec_by_cat.get("code")
    if code is not None:
        parts.append(f"code {code:.2f} tok/s vs Basalt {BASALT_CODE_TPS:.1f} ({code / BASALT_CODE_TPS:.2f}x)")
    return " | ".join(parts)


def run_cli_bench(args):
    failed = False
    spec_by_cat = {}
    for cat, prompt in PROMPTS:
        if args.compare_serial:
            serial = run_cli(args, prompt, speculative=False)
            spec = run_cli(args, prompt, speculative=True)
            if serial["returncode"] != 0 or spec["returncode"] != 0:
                failed = True
                print(f"[{cat:6s}] cli failed serial={serial['returncode']} spec={spec['returncode']}", file=sys.stderr)
                if serial["returncode"] != 0:
                    print(serial["stderr"][-2000:], file=sys.stderr)
                if spec["returncode"] != 0:
                    print(spec["stderr"][-2000:], file=sys.stderr)
                continue
            match = exact_match(serial, spec)
            if not match:
                failed = True
            serial_tps = serial["decode_tps"]
            spec_tps = spec["decode_tps"]
            spec_by_cat[cat] = spec_tps
            if serial_tps and spec_tps:
                speedup = spec_tps / serial_tps
                speedup_s = f"{speedup:.2f}x"
            else:
                speedup_s = "n/a"
            accept = acceptance_rate(spec["telemetry"])
            accept_s = "n/a" if accept is None else f"{accept:.3f}"
            load_ms = spec["telemetry"].get("load_ms")
            load_s = "" if load_ms is None else f" load_ms={load_ms:.1f}"
            print(
                f"[{cat:6s}] serial={_fmt_tps(serial_tps)} tok/s spec={_fmt_tps(spec_tps)} tok/s "
                f"speedup={speedup_s} accept={accept_s} exact={'MATCH' if match else 'MISMATCH'}{load_s}"
            )
            if not match:
                print("--- serial stdout ---")
                print(serial["stdout"][:500])
                print("--- spec stdout ---")
                print(spec["stdout"][:500])
                for key in sorted(serial["ids"].keys() & spec["ids"].keys()):
                    if serial["ids"][key] != spec["ids"][key]:
                        print(f"--- {key} serial={serial['ids'][key][:32]} spec={spec['ids'][key][:32]}")
        else:
            spec = run_cli(args, prompt, speculative=bool(args.drafter or args.draft_block is not None or args.shortlist is not None or args.tap_mode))
            if spec["returncode"] != 0:
                failed = True
                print(f"[{cat:6s}] cli failed rc={spec['returncode']}", file=sys.stderr)
                print(spec["stderr"][-2000:], file=sys.stderr)
                continue
            spec_by_cat[cat] = spec["decode_tps"]
            accept = acceptance_rate(spec["telemetry"])
            accept_s = "n/a" if accept is None else f"{accept:.3f}"
            print(
                f"[{cat:6s}] decode={_fmt_tps(spec['decode_tps'])} tok/s accept={accept_s} "
                f"preview={spec['stdout'][:60]!r}"
            )
    note = _basalt_note(spec_by_cat)
    if note:
        print(f"[basalt] {note}")
    if failed:
        print("EXACT MATCH FAILED", file=sys.stderr)
        return 1
    if args.compare_serial:
        print("EXACT MATCH 100%")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--cli", default="blackfold-qwen4-cli", help="blackfold-qwen4-cli binary")
    ap.add_argument("--model-dir", default="", help="checkpoint dir passed as --model to the CLI")
    ap.add_argument("--drafter", default="", help="passed through as --drafter DIR")
    ap.add_argument("--draft-block", type=int, default=None, help="passed through as --draft-block N")
    ap.add_argument("--shortlist", type=int, default=None, help="passed through as --shortlist N")
    ap.add_argument("--tap-mode", default="", help="passed through as --tap-mode MODE")
    ap.add_argument("--w4a16-dense", action="store_true", help="enable online NVFP4 for dense/HC/lm_head")
    ap.add_argument("--no-adaptive-w", action="store_true", help="disable adaptive W=4/8 switching")
    ap.add_argument(
        "--compare-serial",
        action="store_true",
        help="run each prompt twice (no drafter, then --drafter) and require identical output",
    )
    args = ap.parse_args()

    cli_requested = bool(
        args.compare_serial
        or args.model_dir
        or args.drafter
        or args.draft_block is not None
        or args.shortlist is not None
        or args.tap_mode
    )
    if cli_requested:
        if not args.model_dir:
            ap.error("--model-dir is required to launch blackfold-qwen4-cli")
        if args.compare_serial and not args.drafter:
            ap.error("--compare-serial requires --drafter DIR")
        sys.exit(run_cli_bench(args))

    for cat, prompt in PROMPTS:
        res = run_prompt(args.url, args.model, prompt, args.max_tokens, f"bench-{cat}")
        print(
            f"[{cat:6s}] TTFT={res['ttft_ms']:6.1f} ms | "
            f"chunks={res['chunks']:4d} | rate={res['chunks_per_s']:6.1f} ch/s | "
            f"preview={res['text'][:60]!r}"
        )


if __name__ == "__main__":
    main()
