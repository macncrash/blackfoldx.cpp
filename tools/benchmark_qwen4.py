#!/usr/bin/env python3
"""Minimal zero-dependency OpenAI HTTP/SSE benchmark & greedy exactness harness for Blackfold."""

import argparse
import json
import time
import urllib.request

PROMPTS = [
    ("code", "Write a concise Python function implementing iterative binary search and explain its complexity."),
    ("math", "A train leaves at 9:15 AM at 72 km/h. Another leaves at 10:15 AM from the same station at 108 km/h. When and at what distance do they meet?"),
    ("prose", "Write two clear paragraphs explaining why unified memory bandwidth shapes Mixture-of-Experts decode latency."),
    ("struct", "Return a JSON object with keys model, arch, layers, active_experts for Qwen4-35B-A3B."),
]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    for cat, prompt in PROMPTS:
        res = run_prompt(args.url, args.model, prompt, args.max_tokens, f"bench-{cat}")
        print(
            f"[{cat:6s}] TTFT={res['ttft_ms']:6.1f} ms | "
            f"chunks={res['chunks']:4d} | rate={res['chunks_per_s']:6.1f} ch/s | "
            f"preview={res['text'][:60]!r}"
        )


if __name__ == "__main__":
    main()
