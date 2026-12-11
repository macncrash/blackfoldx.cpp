#!/usr/bin/env python3
"""200-300 concurrent agent load generator for any OpenAI-compatible server.

Zero third-party dependencies (stdlib only). Speaks HTTP/1.1 + SSE via
http.client so chunked responses from blackfold-router, SGLang, Basalt,
HyperFlare, TensorFold, or Inkling2 are handled the same way.

Modes
  saturate  Each of C agents sends --turns requests back-to-back (no pause).
            Measures raw aggregate tok/s and TTFT under load.
  agentic   Each agent is a multi-turn coding loop: shared system prefix padded
            to --prompt-tokens, a unique task, X-Session-Id: agent-{i}, and
            --tool-pause-ms of idle between turns so prefix cache, sticky
            routing, and KV capacity are all in the path.

Per concurrency level the harness prints ok/total, wall time, aggregate and
per-agent tok/s, TTFT p50/p95/p99, aggregate prefill tok/s, and GET /metrics
worker balance when the server exposes it. A Markdown table of every level
is written to stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import ssl
import statistics
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPConnection, HTTPSConnection, HTTPException

DEFAULT_CONCURRENCY = "1,4,8,16,32,64,128,200,300"

_SYSTEM_SEED = (
    "You are a careful coding agent working in a C++20 inference repository. "
    "Prefer small patches, keep the public wire format stable, and measure "
    "latency before changing a hot path. The router fronts data-parallel "
    "workers with sticky session affinity so a multi-turn agent must keep "
    "one session id for its whole task.\n"
)
_SYSTEM_BLOCK = (
    "Repository context: Qwen4-35B-A3B, GDN recurrent state plus QSA KV, "
    "DFlash2 speculative decode, OpenAI HTTP/SSE on the front door. "
    "Do not add dependencies. Report tok/s and TTFT, not just correctness.\n"
)
_TASKS = (
    "Write an iterative binary search over a sorted int array and state its complexity.",
    "Fix an off-by-one in a 512-sample latency ring buffer. Show the patch only.",
    "Add a least-loaded fallback when a sticky worker's active slots are full.",
    "Explain how prefix-cache locality changes if session_hash % N flips mid-conversation.",
    "Draft a unit test that posts three streamed chat turns with the same X-Session-Id.",
    "Reduce KV traffic for a 16K context agent without dropping the GDN state.",
)


def parse_concurrency(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            n = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"bad concurrency {part!r}") from exc
        if n <= 0:
            raise argparse.ArgumentTypeError("concurrency must be positive")
        out.append(n)
    if not out:
        raise argparse.ArgumentTypeError("empty --concurrency")
    return out


def parse_urls(text: str) -> list[tuple[str, str]]:
    targets: list[tuple[str, str]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            name, url = part.split("=", 1)
            name = name.strip() or f"url{len(targets)}"
            url = url.strip()
        else:
            name = f"url{len(targets)}"
            url = part
        if not url:
            raise argparse.ArgumentTypeError(f"missing url in {part!r}")
        targets.append((name, url))
    if not targets:
        raise argparse.ArgumentTypeError("empty --urls")
    return targets


def split_origin(url: str) -> tuple[str, str, int, str]:
    if "://" not in url:
        url = "http://" + url
    parts = urllib.parse.urlsplit(url)
    if not parts.hostname:
        raise ValueError(f"bad url {url}")
    scheme = parts.scheme or "http"
    port = parts.port or (443 if scheme == "https" else 80)
    prefix = (parts.path or "").rstrip("/")
    return scheme, parts.hostname, port, prefix


def build_system(prompt_tokens: int) -> str:
    """Pad a shared system prefix to about prompt_tokens (bytes/4, ASCII)."""
    if prompt_tokens <= 0:
        return _SYSTEM_SEED.strip()
    target = prompt_tokens * 4
    text = _SYSTEM_SEED
    while len(text) < target:
        text += _SYSTEM_BLOCK
    if len(text) > target:
        text = text[:target]
    return text


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = math.ceil(q * len(ordered))
    if idx <= 0:
        idx = 1
    idx -= 1
    if idx >= len(ordered):
        idx = len(ordered) - 1
    return ordered[idx]


def _conn(scheme: str, host: str, port: int, timeout: float):
    if scheme == "https":
        ctx = ssl.create_default_context()
        return HTTPSConnection(host, port, timeout=timeout, context=ctx)
    return HTTPConnection(host, port, timeout=timeout)


def _read_body(resp, deadline: float, limit: int = 32 << 20) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while total < limit:
        if time.perf_counter() >= deadline:
            raise TimeoutError("response deadline")
        block = resp.read(min(65536, limit - total))
        if not block:
            break
        chunks.append(block)
        total += len(block)
    return b"".join(chunks)


def _usage_from(obj: dict) -> dict:
    usage = obj.get("usage")
    return usage if isinstance(usage, dict) else {}


def _content_from_choice(choice: dict) -> str:
    delta = choice.get("delta")
    if isinstance(delta, dict):
        for key in ("content", "reasoning_content", "text"):
            val = delta.get(key)
            if isinstance(val, str) and val:
                return val
    message = choice.get("message")
    if isinstance(message, dict):
        val = message.get("content")
        if isinstance(val, str) and val:
            return val
    text = choice.get("text")
    if isinstance(text, str) and text:
        return text
    return ""


def chat_once(
    origin: tuple[str, str, int, str],
    model: str,
    messages: list[dict],
    max_tokens: int,
    session_id: str,
    timeout: float,
) -> dict:
    scheme, host, port, prefix = origin
    path = prefix + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
        "X-Session-Id": session_id,
    }
    t0 = time.perf_counter()
    deadline = t0 + timeout
    prompt_est = max(1, sum(len(str(m.get("content") or "")) for m in messages) // 4)
    result = {
        "ok": False,
        "status": 0,
        "error": "",
        "ttft_s": None,
        "total_s": 0.0,
        "decode_s": 0.0,
        "prompt_tokens": prompt_est,
        "completion_tokens": 0,
        "text": "",
    }
    conn = None
    try:
        conn = _conn(scheme, host, port, timeout)
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        result["status"] = resp.status
        text_parts: list[str] = []
        usage: dict = {}
        first_t = None
        saw_done = False
        err_msg = ""
        if resp.status != 200:
            raw = _read_body(resp, deadline)
            result["error"] = raw.decode("utf-8", "replace")[:500]
            result["total_s"] = time.perf_counter() - t0
            return result
        if resp.status == 200:
            # Line-oriented: SSE when data: lines appear, otherwise one JSON body.
            buffered = bytearray()
            sse = False
            while True:
                if time.perf_counter() >= deadline:
                    raise TimeoutError("stream deadline")
                line = resp.readline()
                if not line:
                    break
                if len(buffered) + len(line) > (32 << 20):
                    raise RuntimeError("response too large")
                if not sse and not buffered and line[:1] in (b"{", b"["):
                    buffered.extend(line)
                    buffered.extend(_read_body(resp, deadline))
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith(b"data:"):
                    sse = True
                    data = stripped[5:].strip()
                    if data == b"[DONE]":
                        saw_done = True
                        break
                    try:
                        obj = json.loads(data.decode("utf-8"))
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("error") and not obj.get("choices"):
                        err = obj["error"]
                        err_msg = err if isinstance(err, str) else json.dumps(err)
                        continue
                    got = _usage_from(obj)
                    if got:
                        usage = got
                    choices = obj.get("choices") or []
                    piece = ""
                    if choices and isinstance(choices[0], dict):
                        piece = _content_from_choice(choices[0])
                    if piece:
                        now = time.perf_counter()
                        if first_t is None:
                            first_t = now
                        text_parts.append(piece)
                else:
                    buffered.extend(line)
            if not sse and buffered:
                try:
                    obj = json.loads(bytes(buffered).decode("utf-8"))
                except json.JSONDecodeError as exc:
                    result["error"] = f"bad json: {exc}"
                    result["total_s"] = time.perf_counter() - t0
                    return result
                if isinstance(obj, dict):
                    if obj.get("error") and not obj.get("choices"):
                        err = obj["error"]
                        err_msg = err if isinstance(err, str) else json.dumps(err)
                    usage = _usage_from(obj) or usage
                    choices = obj.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        piece = _content_from_choice(choices[0])
                        if piece:
                            first_t = first_t or time.perf_counter()
                            text_parts.append(piece)
                    saw_done = bool(choices) or saw_done
        t1 = time.perf_counter()
        text = "".join(text_parts)
        completion = usage.get("completion_tokens")
        if not isinstance(completion, int) or completion < 0:
            completion = len(text_parts) if text_parts else (len(text) // 4 if text else 0)
        prompt_tokens = usage.get("prompt_tokens")
        if not isinstance(prompt_tokens, int) or prompt_tokens < 0:
            prompt_tokens = prompt_est
        ttft_s = (first_t - t0) if first_t is not None else None
        decode_s = (t1 - first_t) if first_t is not None else 0.0
        ok = (not err_msg) and (saw_done or bool(text) or completion > 0 or sse)
        # A 200 with an explicit error object and no tokens is a failure.
        if err_msg and completion == 0 and not text:
            ok = False
        result.update(
            {
                "ok": bool(ok),
                "error": err_msg,
                "ttft_s": ttft_s,
                "total_s": t1 - t0,
                "decode_s": max(decode_s, 0.0),
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion),
                "text": text,
            }
        )
        return result
    except (TimeoutError, OSError, HTTPException, ssl.SSLError, ValueError) as exc:
        result["error"] = str(exc)
        result["total_s"] = time.perf_counter() - t0
        return result
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def fetch_metrics(origin: tuple[str, str, int, str], timeout: float = 5.0) -> dict | None:
    scheme, host, port, prefix = origin
    path = prefix + "/metrics"
    conn = None
    try:
        conn = _conn(scheme, host, port, timeout)
        conn.request("GET", path, headers={"Connection": "close", "Accept": "application/json"})
        resp = conn.getresponse()
        raw = resp.read(1 << 20)
        if resp.status != 200:
            return None
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, HTTPException, ssl.SSLError, json.JSONDecodeError, ValueError, TimeoutError):
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def print_metrics(metrics: dict | None) -> None:
    if not metrics:
        print("  /metrics: unavailable", file=sys.stderr)
        return
    print(
        "  /metrics"
        f" total={metrics.get('total_requests')}"
        f" active={metrics.get('active_requests')}"
        f" completed={metrics.get('completed_requests')}"
        f" failed={metrics.get('failed_requests')}"
        f" ttft_p50_ms={metrics.get('ttft_p50_ms')}"
        f" ttft_p99_ms={metrics.get('ttft_p99_ms')}",
        file=sys.stderr,
    )
    workers = metrics.get("workers")
    if not isinstance(workers, list) or not workers:
        return
    print("  worker load:", file=sys.stderr)
    for w in workers:
        if not isinstance(w, dict):
            continue
        print(
            f"    {w.get('addr')} healthy={w.get('healthy')}"
            f" active_slots={w.get('active_slots')}"
            f" ewma_tps={w.get('ewma_tps')}"
            f" routed={w.get('routed_requests')}",
            file=sys.stderr,
        )


def run_agent(
    index: int,
    origin: tuple[str, str, int, str],
    model: str,
    system: str,
    mode: str,
    turns: int,
    tool_pause_s: float,
    max_tokens: int,
    timeout: float,
) -> list[dict]:
    session = f"agent-{index}"
    task = _TASKS[index % len(_TASKS)] + f"\nAgent {index}. Keep this session sticky."
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": task},
    ]
    out: list[dict] = []
    for turn in range(turns):
        if turn > 0 and mode == "agentic":
            time.sleep(tool_pause_s)
        rec = chat_once(origin, model, messages, max_tokens, session, timeout)
        out.append(rec)
        if mode == "agentic":
            messages.append({"role": "assistant", "content": rec.get("text") or ""})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Tool result turn {turn + 1}: command exited 0. "
                        "Apply the next small edit and keep the same session."
                    ),
                }
            )
    return out


def summarize(records_by_agent: list[list[dict]], wall_s: float) -> dict:
    flat = [rec for agent in records_by_agent for rec in agent]
    total = len(flat)
    ok_recs = [rec for rec in flat if rec.get("ok")]
    ok = len(ok_recs)
    completion = sum(int(rec.get("completion_tokens") or 0) for rec in ok_recs)
    prompt = sum(int(rec.get("prompt_tokens") or 0) for rec in ok_recs)
    ttfts = [float(rec["ttft_s"]) * 1000.0 for rec in ok_recs if rec.get("ttft_s") is not None]
    agent_rates: list[float] = []
    for agent in records_by_agent:
        tokens = 0
        decode_s = 0.0
        for rec in agent:
            if not rec.get("ok"):
                continue
            tokens += int(rec.get("completion_tokens") or 0)
            if rec.get("ttft_s") is not None and float(rec.get("decode_s") or 0.0) > 0.0:
                decode_s += float(rec["decode_s"])
        if tokens > 0 and decode_s > 0.0:
            agent_rates.append(tokens / decode_s)
    wall = wall_s if wall_s > 0 else 1e-6
    return {
        "ok": ok,
        "total": total,
        "wall_s": wall_s,
        "agg_tok_s": completion / wall,
        "per_agent_tok_s": statistics.mean(agent_rates) if agent_rates else 0.0,
        "ttft_p50_ms": percentile(ttfts, 0.50),
        "ttft_p95_ms": percentile(ttfts, 0.95),
        "ttft_p99_ms": percentile(ttfts, 0.99),
        "prefill_agg_tok_s": prompt / wall,
        "completion_tokens": completion,
        "prompt_tokens": prompt,
    }


def fmt_num(value, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def run_level(
    name: str,
    url: str,
    concurrency: int,
    args: argparse.Namespace,
    system: str,
) -> dict:
    origin = split_origin(url)
    print(
        f"[{name}] C={concurrency} mode={args.mode} turns={args.turns} url={url}",
        file=sys.stderr,
    )
    t0 = time.perf_counter()
    records: list[list[dict] | None] = [None] * concurrency
    workers = min(concurrency, 2048)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                run_agent,
                i,
                origin,
                args.model,
                system,
                args.mode,
                args.turns,
                args.tool_pause_ms / 1000.0,
                args.max_tokens,
                args.timeout,
            ): i
            for i in range(concurrency)
        }
        for fut in as_completed(futs):
            idx = futs[fut]
            try:
                records[idx] = fut.result()
            except Exception as exc:  # noqa: BLE001 — one agent must not kill the sweep
                records[idx] = [
                    {
                        "ok": False,
                        "error": str(exc),
                        "ttft_s": None,
                        "total_s": 0.0,
                        "decode_s": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "text": "",
                    }
                ]
    wall = time.perf_counter() - t0
    packed = [rec if rec is not None else [] for rec in records]
    summary = summarize(packed, wall)
    metrics = fetch_metrics(origin)
    print_metrics(metrics)
    print(
        f"  ok={summary['ok']}/{summary['total']}"
        f" wall_s={summary['wall_s']:.2f}"
        f" agg_tok_s={summary['agg_tok_s']:.2f}"
        f" per_agent_tok_s={summary['per_agent_tok_s']:.2f}"
        f" ttft_p50_ms={fmt_num(summary['ttft_p50_ms'])}"
        f" ttft_p95_ms={fmt_num(summary['ttft_p95_ms'])}"
        f" ttft_p99_ms={fmt_num(summary['ttft_p99_ms'])}"
        f" prefill_agg_tok_s={summary['prefill_agg_tok_s']:.2f}",
        file=sys.stderr,
    )
    row = {
        "target": name,
        "url": url,
        "concurrency": concurrency,
        "mode": args.mode,
        **summary,
        "metrics": metrics,
    }
    return row


def markdown_table(label: str, rows: list[dict]) -> str:
    header = (
        "| label | target | mode | C | ok/total | wall_s | agg_tok_s | per_agent_tok_s "
        "| ttft_p50_ms | ttft_p95_ms | ttft_p99_ms | prefill_agg_tok_s |"
    )
    sep = "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in rows:
        lines.append(
            "| {label} | {target} | {mode} | {C} | {ok}/{total} | {wall} | {agg} | {per} "
            "| {p50} | {p95} | {p99} | {prefill} |".format(
                label=label or "",
                target=row["target"],
                mode=row["mode"],
                C=row["concurrency"],
                ok=row["ok"],
                total=row["total"],
                wall=fmt_num(row["wall_s"], 3),
                agg=fmt_num(row["agg_tok_s"]),
                per=fmt_num(row["per_agent_tok_s"]),
                p50=fmt_num(row["ttft_p50_ms"]),
                p95=fmt_num(row["ttft_p95_ms"]),
                p99=fmt_num(row["ttft_p99_ms"]),
                prefill=fmt_num(row["prefill_agg_tok_s"]),
            )
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Concurrent agent benchmark for OpenAI-compatible servers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--url", help="Single server, e.g. http://127.0.0.1:8200")
    p.add_argument(
        "--urls",
        type=parse_urls,
        help="Side-by-side targets: name1=url1,name2=url2",
    )
    p.add_argument("--model", default="Qwen4-35B-A3B")
    p.add_argument("--concurrency", type=parse_concurrency, default=parse_concurrency(DEFAULT_CONCURRENCY))
    p.add_argument("--mode", choices=("saturate", "agentic"), default="agentic")
    p.add_argument("--turns", type=int, default=3, help="Requests per agent (saturate) or conversation turns (agentic)")
    p.add_argument("--tool-pause-ms", type=int, default=1500, help="Idle between agentic turns")
    p.add_argument("--prompt-tokens", type=int, default=512, help="Shared system prefix length (approx tokens)")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--timeout", type=float, default=180, help="Per-request deadline in seconds")
    p.add_argument("--json-out", help="Write structured results to this path")
    p.add_argument("--label", default="", help="Run label, e.g. blackfold-dp2-gb10")
    return p


def collect_targets(args: argparse.Namespace) -> list[tuple[str, str]]:
    targets: list[tuple[str, str]] = []
    if args.url:
        targets.append((args.label or "url", args.url))
    if args.urls:
        for name, url in args.urls:
            targets.append((name, url))
    return targets


def raise_nofile() -> None:
    """300 agents need more than the default 256-fd soft limit."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = 8192
        if hard != resource.RLIM_INFINITY:
            want = min(want, hard)
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ValueError, OSError):
        pass


def main(argv: list[str] | None = None) -> int:
    raise_nofile()
    args = build_parser().parse_args(argv)
    if args.turns <= 0:
        print("--turns must be positive", file=sys.stderr)
        return 2
    if args.max_tokens <= 0:
        print("--max-tokens must be positive", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("--timeout must be positive", file=sys.stderr)
        return 2
    if args.tool_pause_ms < 0:
        print("--tool-pause-ms must be >= 0", file=sys.stderr)
        return 2
    targets = collect_targets(args)
    if not targets:
        print("pass --url or --urls", file=sys.stderr)
        return 2
    system = build_system(args.prompt_tokens)
    rows: list[dict] = []
    for name, url in targets:
        for c in args.concurrency:
            rows.append(run_level(name, url, c, args, system))
    table = markdown_table(args.label, rows)
    print(table)
    if args.json_out:
        doc = {
            "label": args.label,
            "model": args.model,
            "mode": args.mode,
            "prompt_tokens": args.prompt_tokens,
            "max_tokens": args.max_tokens,
            "turns": args.turns,
            "tool_pause_ms": args.tool_pause_ms,
            "timeout_s": args.timeout,
            "concurrency": args.concurrency,
            "results": rows,
        }
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2)
            fh.write("\n")
        print(f"wrote {args.json_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
