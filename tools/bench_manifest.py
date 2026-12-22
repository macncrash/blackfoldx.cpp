#!/usr/bin/env python3
"""Manifest-driven Correctness Gate + Performance Benchmark Suite for blackfold.cpp.

Modeled on reproducible inference verification ("correct first, then fast"):
  1. Correctness Gate:
     - Greedy determinism repeatability
     - OpenAI sync + SSE streaming tool calling (valid JSON args, [DONE], tool_calls)
     - Multi-turn KV prefix cache hit speedup & consistency
     - Needle-in-a-haystack long-context retrieval
     - Optional zero-copy steering alias check (stock1 == stock2 && steered != stock1)
  2. Performance Suite (n, mean, p50, p95, exact Student-t 95% CI, per-trial cache-busting nonces):
     - Prose & Code decode across configurable concurrency levels (with stream_options.include_usage)
     - Prefill throughput sweep (unique nonces so larger prompts never hit prefix cache!)
     - Busy-TTFT interference test (short interactive request during an active long prefill)
  3. Writes a timestamped JSON manifest and regenerates benchmarks/REPORT.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any


# Two-tailed 95% Student's-t critical values by degrees of freedom (df = n - 1)
_T95_TABLE = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042,
}


def t95_crit(n: int) -> float:
    df = max(1, n - 1)
    if df in _T95_TABLE:
        return _T95_TABLE[df]
    for k in sorted(_T95_TABLE.keys(), reverse=True):
        if df >= k:
            return _T95_TABLE[k]
    return 1.96


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> tuple[int, float, dict[str, Any]]:
    t0 = time.perf_counter()
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                parsed = {"raw_body": raw[:500]}
            return resp.status, time.perf_counter() - t0, parsed
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        return e.code, time.perf_counter() - t0, {"error_body": raw[:500]}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, time.perf_counter() - t0, {"error": str(e)}


def stream_chat(base_url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    chunks = 0
    saw_done = False
    saw_tool_calls = False
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                item = line[5:].strip()
                if item == "[DONE]":
                    saw_done = True
                    break
                try:
                    obj = json.loads(item)
                except json.JSONDecodeError:
                    continue
                if "usage" in obj and isinstance(obj["usage"], dict):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if delta.get("tool_calls"):
                    saw_tool_calls = True
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                if delta.get("content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    content_parts.append(delta["content"])
                    chunks += 1
                if delta.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    reasoning_parts.append(delta["reasoning_content"])
                    chunks += 1
    except urllib.error.HTTPError as e:
        return {"status": e.code, "error": e.read().decode("utf-8", errors="replace")[:300],
                "ttft_s": time.perf_counter() - t0, "total_s": time.perf_counter() - t0,
                "decode_s": 0.0, "chunks": 0, "prompt_tokens": 0, "completion_tokens": 0,
                "usage_exact": False, "tps": 0.0, "saw_done": False, "saw_tool_calls": False,
                "content": "", "reasoning": ""}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return {"status": 0, "error": str(e),
                "ttft_s": time.perf_counter() - t0, "total_s": time.perf_counter() - t0,
                "decode_s": 0.0, "chunks": 0, "prompt_tokens": 0, "completion_tokens": 0,
                "usage_exact": False, "tps": 0.0, "saw_done": False, "saw_tool_calls": False,
                "content": "", "reasoning": ""}

    t_end = time.perf_counter()
    total_s = t_end - t0
    ttft_s = (t_first - t0) if t_first is not None else total_s
    decode_s = max(1e-6, (t_end - t_first) if t_first is not None else total_s)
    usage_exact = bool(usage.get("completion_tokens"))
    comp_tokens = int(usage.get("completion_tokens") or max(chunks, 1))
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    tps = (max(comp_tokens - 1, 1) / decode_s) if comp_tokens > 1 else (comp_tokens / max(total_s, 1e-6))
    return {
        "status": status,
        "ttft_s": ttft_s,
        "total_s": total_s,
        "decode_s": decode_s,
        "chunks": chunks,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "usage_exact": usage_exact,
        "tps": tps,
        "saw_done": saw_done,
        "saw_tool_calls": saw_tool_calls,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def ci95_summary(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "ci95_pct": 0.0}
    s = sorted(vals)
    mean = statistics.fmean(s)
    p50 = s[len(s) // 2]
    p95 = s[min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)]
    if len(s) >= 2 and mean != 0.0:
        stdev = statistics.stdev(s)
        half = t95_crit(len(s)) * stdev / math.sqrt(len(s))
        ci95_pct = abs(half / mean) * 100.0
    else:
        ci95_pct = 0.0
    return {
        "n": len(s),
        "mean": round(mean, 3),
        "p50": round(p50, 3),
        "p95": round(p95, 3),
        "ci95_pct": round(ci95_pct, 2),
    }


def extract_msg_text(j: dict[str, Any]) -> str:
    msg = (j.get("choices") or [{}])[0].get("message") or {}
    return str(msg.get("content") or msg.get("reasoning_content") or "")


def extract_parity_payload(j: dict[str, Any]) -> str:
    """Canonical parity string combining (reasoning_content, content, finish_reason).

    Ensures divergence inside thinking/reasoning traces or finish_reason (e.g. 'stop' vs 'length')
    is always hashed and diffed rather than silently masked by identical final content.
    Returns empty string when both reasoning_content and content are empty.
    """
    choice = (j.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    reasoning = str(msg.get("reasoning_content") or "")
    content = str(msg.get("content") or "")
    finish_reason = str(choice.get("finish_reason") or "")
    if not reasoning and not content:
        return ""
    if reasoning:
        return f"<think>\n{reasoning}\n</think>\n{content}\n<finish_reason>{finish_reason}</finish_reason>"
    return f"{content}\n<finish_reason>{finish_reason}</finish_reason>"


_PARITY_PROMPTS: list[tuple[str, str]] = [
    (
        "primes_arithmetic",
        "List the first 10 prime numbers and compute their exact sum. "
        "Output only the comma-separated primes on line 1 and 'SUM=<n>' on line 2.",
    ),
    (
        "short_code",
        "Write a concise Python function named fib(n) that computes the n-th Fibonacci "
        "number iteratively without recursion. Output code only.",
    ),
    (
        "structured_json",
        'Return a compact JSON object with keys "engine", "version", and "features" '
        "(an array of 3 short strings) describing an LLM inference server. Output valid JSON only.",
    ),
]


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parity_tokens(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text)


def compute_parity_diff(expected: str, actual: str) -> dict[str, Any]:
    exp_hash = _sha256_hex(expected)
    act_hash = _sha256_hex(actual)
    if expected == actual:
        return {
            "exact_match": True,
            "expected_sha256": exp_hash,
            "actual_sha256": act_hash,
            "first_diff_char_offset": None,
            "first_diff_token_offset": None,
        }

    # Find first differing character index.
    min_len = min(len(expected), len(actual))
    char_off = min_len
    for i in range(min_len):
        if expected[i] != actual[i]:
            char_off = i
            break

    # Find first differing token index.
    exp_toks = _parity_tokens(expected)
    act_toks = _parity_tokens(actual)
    min_toks = min(len(exp_toks), len(act_toks))
    tok_off = min_toks
    for i in range(min_toks):
        if exp_toks[i] != act_toks[i]:
            tok_off = i
            break

    lo = max(0, char_off - 20)
    return {
        "exact_match": False,
        "expected_sha256": exp_hash,
        "actual_sha256": act_hash,
        "first_diff_char_offset": char_off,
        "first_diff_token_offset": tok_off,
        "expected_snippet": expected[lo : char_off + 40],
        "actual_snippet": actual[lo : char_off + 40],
    }


def run_parity_gate(
    base_url: str,
    model: str,
    ref_url: str | None = None,
    ref_model: str | None = None,
    max_tokens: int = 64,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Cross-Mode Bit-Exactness Parity Gate (SHA-256 greedy repeatability across execution modes).

    Verifies exact SHA-256 identity of greedy (temperature=0.0, seed=42) replies across 3 deterministic
    prompts (primes/arithmetic, short code function, structured JSON) for:
      - Pass 1: Cold c=1 greedy
      - Pass 2: Warm prefix-cache hit c=1 greedy (identical prompt & prefix)
      - Pass 3: Concurrent c=2 batched greedy (same prompt alongside a distinct concurrent prompt)
      - Pass 4 (optional): Reference server (--parity-ref-url, e.g. --spec none serial worker) vs target
    """
    target_url = base_url.rstrip("/")
    clean_ref_url = ref_url.rstrip("/") if ref_url else None
    resolved_ref_model = ref_model or ""
    if clean_ref_url and not resolved_ref_model:
        rc, _, rj = http_json(f"{clean_ref_url}/v1/models", timeout=30.0)
        if rc == 200 and rj.get("data"):
            resolved_ref_model = str(rj["data"][0].get("id") or model)
        else:
            resolved_ref_model = model

    run_nonce = uuid.uuid4().hex[:10]
    sys_msg = (
        f"[parity-run:{run_nonce}] You are a deterministic verification oracle. "
        "Follow formatting instructions exactly with no extra commentary."
    )

    def make_payload(mdl: str, user_prompt: str) -> dict[str, Any]:
        return {
            "model": mdl,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
        }

    # Pass 1 & 2: Cold c=1 immediately followed by Warm prefix-cache c=1 per prompt
    # (back-to-back ordering guarantees 1-slot live-cache engines hit the warm KV cache without eviction).
    cold_results: dict[str, tuple[int, str]] = {}
    warm_results: dict[str, tuple[int, str]] = {}
    for name, prompt in _PARITY_PROMPTS:
        payload = make_payload(model, prompt)
        st_c, _, body_c = http_json(f"{target_url}/v1/chat/completions", payload, timeout=timeout)
        cold_results[name] = (st_c, extract_parity_payload(body_c))
        st_w, _, body_w = http_json(f"{target_url}/v1/chat/completions", payload, timeout=timeout)
        warm_results[name] = (st_w, extract_parity_payload(body_w))

    # Pass 3: Concurrent c=2 batched greedy (target prompt + distinct concurrent companion prompt)
    conc_results: dict[str, tuple[int, str, int]] = {}
    for idx, (name, prompt) in enumerate(_PARITY_PROMPTS):
        companion_payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"[parity-companion:{run_nonce}:{idx}] "
                        "Explain the difference between L1 cache and L2 cache in two concise sentences."
                    ),
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
        }
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_main = ex.submit(
                http_json, f"{target_url}/v1/chat/completions", make_payload(model, prompt), timeout
            )
            f_comp = ex.submit(http_json, f"{target_url}/v1/chat/completions", companion_payload, timeout)
            st_m, _, body_m = f_main.result()
            st_c, _, _ = f_comp.result()
        conc_results[name] = (st_m, extract_parity_payload(body_m), st_c)

    # Optional Pass 4: Reference server comparison
    ref_results: dict[str, tuple[int, str]] = {}
    if clean_ref_url:
        for name, prompt in _PARITY_PROMPTS:
            st, _, body = http_json(
                f"{clean_ref_url}/v1/chat/completions", make_payload(resolved_ref_model, prompt), timeout=timeout
            )
            ref_results[name] = (st, extract_parity_payload(body))

    prompt_reports: dict[str, Any] = {}
    warm_all_pass = True
    conc_all_pass = True
    ref_all_pass: bool | None = True if clean_ref_url else None
    prompts_passed = 0

    for name, _ in _PARITY_PROMPTS:
        st_cold, txt_cold = cold_results[name]
        st_warm, txt_warm = warm_results[name]
        st_conc, txt_conc, st_comp = conc_results[name]

        cold_ok = (st_cold == 200 and bool(txt_cold))
        warm_diff = compute_parity_diff(txt_cold, txt_warm)
        warm_ok = cold_ok and st_warm == 200 and bool(txt_warm) and warm_diff["exact_match"]

        conc_diff = compute_parity_diff(txt_cold, txt_conc)
        conc_ok = cold_ok and st_conc == 200 and st_comp == 200 and bool(txt_conc) and conc_diff["exact_match"]

        warm_all_pass = warm_all_pass and warm_ok
        conc_all_pass = conc_all_pass and conc_ok

        entry: dict[str, Any] = {
            "cold_c1": {
                "status": st_cold,
                "sha256": _sha256_hex(txt_cold),
                "len": len(txt_cold),
                "preview": txt_cold[:80],
            },
            "warm_prefix_c1": {
                "status": st_warm,
                "sha256": warm_diff["actual_sha256"],
                "exact_match": warm_diff["exact_match"],
                "pass": warm_ok,
                "first_diff_char_offset": warm_diff["first_diff_char_offset"],
                "first_diff_token_offset": warm_diff["first_diff_token_offset"],
            },
            "concurrent_c2": {
                "status": st_conc,
                "companion_status": st_comp,
                "sha256": conc_diff["actual_sha256"],
                "exact_match": conc_diff["exact_match"],
                "pass": conc_ok,
                "first_diff_char_offset": conc_diff["first_diff_char_offset"],
                "first_diff_token_offset": conc_diff["first_diff_token_offset"],
            },
        }
        if not warm_diff["exact_match"]:
            entry["warm_prefix_c1"]["expected_snippet"] = warm_diff["expected_snippet"]
            entry["warm_prefix_c1"]["actual_snippet"] = warm_diff["actual_snippet"]
        if not conc_diff["exact_match"]:
            entry["concurrent_c2"]["expected_snippet"] = conc_diff["expected_snippet"]
            entry["concurrent_c2"]["actual_snippet"] = conc_diff["actual_snippet"]

        prompt_ok = cold_ok and warm_ok and conc_ok

        if clean_ref_url:
            st_ref, txt_ref = ref_results[name]
            ref_vs_cold = compute_parity_diff(txt_ref, txt_cold)
            ref_vs_warm = compute_parity_diff(txt_ref, txt_warm)
            ref_vs_conc = compute_parity_diff(txt_ref, txt_conc)
            ref_ok = (
                st_ref == 200
                and bool(txt_ref)
                and cold_ok
                and ref_vs_cold["exact_match"]
                and ref_vs_warm["exact_match"]
                and ref_vs_conc["exact_match"]
            )
            assert ref_all_pass is not None
            ref_all_pass = ref_all_pass and ref_ok
            prompt_ok = prompt_ok and ref_ok

            first_ref_diff = ref_vs_cold
            first_ref_source: str | None = None
            for src_name, d_obj in (
                ("cold_c1", ref_vs_cold),
                ("warm_prefix_c1", ref_vs_warm),
                ("concurrent_c2", ref_vs_conc),
            ):
                if not d_obj["exact_match"]:
                    first_ref_diff = d_obj
                    first_ref_source = src_name
                    break

            ref_entry: dict[str, Any] = {
                "status": st_ref,
                "sha256": _sha256_hex(txt_ref),
                "len": len(txt_ref),
                "pass": ref_ok,
                "matches_cold_c1": ref_vs_cold["exact_match"],
                "matches_warm_prefix_c1": ref_vs_warm["exact_match"],
                "matches_concurrent_c2": ref_vs_conc["exact_match"],
                "first_diff_source": first_ref_source,
                "first_diff_char_offset": first_ref_diff["first_diff_char_offset"],
                "first_diff_token_offset": first_ref_diff["first_diff_token_offset"],
            }
            if not first_ref_diff["exact_match"]:
                ref_entry["expected_snippet"] = first_ref_diff["expected_snippet"]
                ref_entry["actual_snippet"] = first_ref_diff["actual_snippet"]
            entry["ref_server"] = ref_entry

        entry["pass"] = prompt_ok
        if prompt_ok:
            prompts_passed += 1
        prompt_reports[name] = entry

    all_pass = (prompts_passed == len(_PARITY_PROMPTS)) and warm_all_pass and conc_all_pass
    if ref_all_pass is not None:
        all_pass = all_pass and ref_all_pass

    return {
        "all_pass": all_pass,
        "seed": 42,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "target_url": target_url,
        "ref_url": clean_ref_url,
        "ref_model": resolved_ref_model if clean_ref_url else None,
        "run_nonce": run_nonce,
        "summary": {
            "warm_vs_cold_pass": warm_all_pass,
            "concurrent_vs_cold_pass": conc_all_pass,
            "ref_vs_target_pass": ref_all_pass,
            "prompts_total": len(_PARITY_PROMPTS),
            "prompts_passed": prompts_passed,
        },
        "prompts": prompt_reports,
    }


def run_correctness_gate(base_url: str, model: str, needle_tokens: int, steering_alias: str | None) -> dict[str, Any]:
    checks: dict[str, Any] = {}

    # 1. Greedy determinism (nonce ensures fresh KV, then exact repeat checks determinism)
    nonce = uuid.uuid4().hex[:8]
    p_det = {
        "model": model,
        "messages": [{"role": "user", "content": f"[id:{nonce}] List the first 8 prime numbers separated by commas, nothing else."}],
        "max_tokens": 32,
        "temperature": 0.0,
    }
    c1, _, j1 = http_json(f"{base_url}/v1/chat/completions", p_det)
    c2, _, j2 = http_json(f"{base_url}/v1/chat/completions", p_det)
    t1 = extract_msg_text(j1)
    t2 = extract_msg_text(j2)
    checks["greedy_determinism"] = {
        "pass": (c1 == 200 and c2 == 200 and bool(t1) and t1 == t2),
        "sample": t1[:80],
    }

    # 2. Sync + SSE tool calling
    tools = [{
        "type": "function",
        "function": {
            "name": "lookup_metric",
            "description": "Look up a system metric for a host",
            "parameters": {
                "type": "object",
                "properties": {"host": {"type": "string"}, "metric": {"type": "string"}},
                "required": ["host", "metric"],
            },
        },
    }]
    p_tool = {
        "model": model,
        "messages": [{"role": "user", "content": "Call lookup_metric with host='dgx9' and metric='temp'."}],
        "tools": tools,
        "max_tokens": 64,
        "temperature": 0.0,
    }
    ct, dt_t, jt = http_json(f"{base_url}/v1/chat/completions", p_tool)
    tc_list = (jt.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []
    valid_json_args = False
    if tc_list:
        try:
            args = json.loads(tc_list[0]["function"]["arguments"])
            valid_json_args = isinstance(args, dict) and "host" in args
        except Exception:
            valid_json_args = False
    sse_tool = stream_chat(base_url, p_tool)
    checks["tool_calling"] = {
        "pass": (ct == 200 and bool(tc_list) and valid_json_args and sse_tool["status"] == 200 and sse_tool["saw_done"] and sse_tool["saw_tool_calls"]),
        "sync_s": round(dt_t, 3),
        "sse_ttft_s": round(sse_tool["ttft_s"], 3),
    }

    # 3. Multi-turn KV prefix cache hit speedup (unique session prefix so cold turn is genuinely cold)
    pc_nonce = uuid.uuid4().hex[:8]
    sys_prompt = f"[session:{pc_nonce}] " + " ".join(
        f"Section {i}: Blackfold engine specification checksum alpha-{i:04d}." for i in range(320)
    )
    m1 = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Reply with OK."},
    ]
    r1 = stream_chat(base_url, {"model": model, "messages": m1, "max_tokens": 8, "temperature": 0.0})
    m2 = m1 + [{"role": "assistant", "content": r1["content"] or "OK"}, {"role": "user", "content": "Reply with READY."}]
    r2 = stream_chat(base_url, {"model": model, "messages": m2, "max_tokens": 8, "temperature": 0.0})
    speedup = r1["ttft_s"] / max(r2["ttft_s"], 1e-4)
    checks["prefix_cache"] = {
        "pass": (r1["status"] == 200 and r2["status"] == 200 and r2["saw_done"] and speedup >= 1.25),
        "cold_ttft_s": round(r1["ttft_s"], 3),
        "warm_ttft_s": round(r2["ttft_s"], 3),
        "speedup_x": round(speedup, 2),
    }

    # 4. Needle-in-a-haystack retrieval
    if needle_tokens > 0:
        n_nonce = uuid.uuid4().hex[:8]
        filler = f"[{n_nonce}] The telemetry relay recorded nominal thermal readings across all Blackwell nodes. "
        est_lines = max(20, int(needle_tokens / 18))
        pos = int(est_lines * 0.62)
        secret = "LIB-7429-ORION"
        lines = [f"Line {i}: {filler}" for i in range(est_lines)]
        lines[pos] = f"Line {pos}: ARCHIVE ENTRY - the library book catalog tag is {secret}."
        doc = "\n".join(lines)
        p_needle = {
            "model": model,
            "messages": [{"role": "user", "content": doc + "\n\nWhat is the exact library book catalog tag mentioned above? Reply with only the tag."}],
            "max_tokens": 32,
            "temperature": 0.0,
        }
        cn, dt_n, jn = http_json(f"{base_url}/v1/chat/completions", p_needle, timeout=300.0)
        ans = extract_msg_text(jn)
        checks["needle_retrieval"] = {
            "pass": (cn == 200 and secret in ans),
            "approx_tokens": len(doc) // 4,
            "latency_s": round(dt_n, 3),
            "answer": ans[:80],
        }

    # 5. Optional zero-copy steering dual-alias check: stock1 -> steered -> stock2 (proves zero KV leak!)
    if steering_alias:
        st_prompt = {
            "model": model,
            "messages": [{"role": "user", "content": f"[steer:{uuid.uuid4().hex[:8]}] Write a two-sentence opinion on compiler optimizations."}],
            "max_tokens": 48,
            "temperature": 0.0,
        }
        cs1, _, js1 = http_json(f"{base_url}/v1/chat/completions", st_prompt)
        cs_st, dt_st, js_st = http_json(f"{base_url}/v1/chat/completions", dict(st_prompt, model=steering_alias))
        cs2, _, js2 = http_json(f"{base_url}/v1/chat/completions", st_prompt)
        a1, ast, a2 = extract_msg_text(js1), extract_msg_text(js_st), extract_msg_text(js2)
        checks["steering_alias"] = {
            "pass": (cs1 == 200 and cs_st == 200 and cs2 == 200 and bool(a1) and a1 == a2 and ast != a1),
            "alias": steering_alias,
            "latency_s": round(dt_st, 3),
            "stock_preserved": (a1 == a2),
            "steered_differs": (ast != a1),
        }

    all_pass = all(v.get("pass") for v in checks.values())
    return {"all_pass": all_pass, "checks": checks}


def bench_decode_workload(base_url: str, model: str, prompt: str, concurrency: int, trials: int, max_tokens: int) -> dict[str, Any]:
    decode_tps: list[float] = []
    wall_tps: list[float] = []
    ttfts: list[float] = []
    usage_exact_all = True
    for t in range(trials):
        nonce = uuid.uuid4().hex[:8]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [
                ex.submit(
                    stream_chat,
                    base_url,
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": f"[trial:{nonce}:{t}:{k}] {prompt}"}],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                    },
                )
                for k in range(concurrency)
            ]
            res = [f.result() for f in futs]
        wall = max(1e-6, time.perf_counter() - t0)
        tot_toks = sum(r["completion_tokens"] for r in res)
        usage_exact_all = usage_exact_all and all(r.get("usage_exact") for r in res)
        wall_tps.append(tot_toks / wall)
        decode_tps.append(sum(r["tps"] for r in res))
        ttfts.extend(r["ttft_s"] for r in res)
    return {
        "concurrency": concurrency,
        "usage_exact": usage_exact_all,
        "tps": ci95_summary(wall_tps if concurrency > 1 else decode_tps),
        "decode_tps": ci95_summary(decode_tps),
        "wall_tps": ci95_summary(wall_tps),
        "ttft_s": ci95_summary(ttfts),
    }


def bench_warm_ttft(base_url: str, model: str, target_tokens: int, trials: int = 3) -> dict[str, Any]:
    """Measure cold vs warm TTFT on an exact repeated long prompt (tests zero-copy KV prefix hit)."""
    nonce = uuid.uuid4().hex[:12]
    unit = "Blackwell unified memory KV prefix reuse verification telemetry payload block. "
    prefix = f"[warm:{nonce}:{target_tokens}] "
    reps = max(16, int((target_tokens * 4) / len(unit)))
    doc = (prefix + (unit * reps))[: target_tokens * 4]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": doc + "\nReply with OK."}],
        "max_tokens": 4,
        "temperature": 0.0,
    }
    cold = stream_chat(base_url, payload, timeout=300.0)
    warm_ttfts: list[float] = []
    ok = (cold["status"] == 200)
    for _ in range(max(1, trials)):
        r = stream_chat(base_url, payload, timeout=120.0)
        if r["status"] == 200:
            warm_ttfts.append(r["ttft_s"])
        else:
            ok = False
    ptoks = cold["prompt_tokens"] or target_tokens
    warm_sum = ci95_summary(warm_ttfts)
    unrounded_p50 = sorted(warm_ttfts)[len(warm_ttfts) // 2] if warm_ttfts else 0.0
    speedup = round(cold["ttft_s"] / max(unrounded_p50, 1e-4), 2) if (ok and unrounded_p50 > 0.0) else 0.0
    return {
        "target_tokens": target_tokens,
        "prompt_tokens": ptoks,
        "cold_ttft_s": round(cold["ttft_s"], 3),
        "cold_prefill_tps": round(ptoks / max(cold["ttft_s"], 1e-4), 1) if cold["status"] == 200 else 0.0,
        "warm_ttft_s": warm_sum,
        "speedup_x": speedup,
        "ok": ok,
    }


def bench_prefill_sweep(base_url: str, model: str, sizes: list[int]) -> list[dict[str, Any]]:
    out = []
    unit = "Blackwell tensor core memory hierarchy throughput verification block. "
    for sz in sizes:
        # Unique leading nonce ensures zero prefix-cache reuse between 2K / 8K / 32K / 131K!
        nonce = uuid.uuid4().hex[:12]
        prefix = f"[pf:{nonce}:{sz}] "
        reps = max(16, int((sz * 4) / len(unit)))
        prompt = (prefix + (unit * reps))[: sz * 4]
        r = stream_chat(
            base_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt + "\nReply with OK."}],
                "max_tokens": 4,
                "temperature": 0.0,
            },
            timeout=300.0,
        )
        ptoks = r["prompt_tokens"] or sz
        pf_tps = ptoks / max(r["ttft_s"], 1e-4)
        out.append({
            "target_tokens": sz,
            "prompt_tokens": ptoks,
            "usage_exact": bool(r["prompt_tokens"]),
            "ttft_s": round(r["ttft_s"], 3),
            "prefill_tps": round(pf_tps, 1),
        })
    return out


def bench_busy_ttft(base_url: str, model: str, bg_tokens: int) -> dict[str, Any]:
    nonce = uuid.uuid4().hex[:12]
    unit = "Concurrent prefill decode interleaving stress telemetry payload block. "
    bg_prompt = (f"[bg:{nonce}] " + unit * max(16, (bg_tokens * 4) // len(unit)))[: bg_tokens * 4]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_bg = ex.submit(
            stream_chat,
            base_url,
            {"model": model, "messages": [{"role": "user", "content": bg_prompt + "\nReply OK."}],
             "max_tokens": 8, "temperature": 0.0},
            300.0,
        )
        time.sleep(0.05)
        f_short = ex.submit(
            stream_chat,
            base_url,
            {"model": model, "messages": [{"role": "user", "content": f"[short:{nonce}] Reply with PONG."}],
             "max_tokens": 8, "temperature": 0.0},
            120.0,
        )
        r_short = f_short.result()
        r_bg = f_bg.result()
    return {
        "bg_tokens": bg_tokens,
        "bg_ttft_s": round(r_bg["ttft_s"], 3),
        "short_ttft_s": round(r_short["ttft_s"], 3),
        "ok": (r_short["status"] == 200 and r_bg["status"] == 200),
    }


def render_report(manifests_dir: Path, report_path: Path) -> None:
    files = sorted(manifests_dir.glob("*.json"))
    lines = [
        "# Blackfold.cpp Verified Benchmark & Correctness Report",
        "",
        "_Auto-generated from committed JSON manifests by `tools/bench_manifest.py`._",
        "",
        "| Date | Host | Model | Git | Gate | Prose c1 (dec/e2e) | Code c1 (dec/e2e) | Peak Conc | Peak Prefill | Warm TTFT |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for fp in files:
        try:
            m = json.loads(fp.read_text(encoding="utf-8"))
            if not isinstance(m, dict):
                continue
        except Exception:
            continue
        corr_obj = m.get("correctness")
        par_obj = m.get("parity")
        has_gate = False
        gate_ok = True
        if isinstance(corr_obj, dict) and "all_pass" in corr_obj:
            has_gate = True
            gate_ok = gate_ok and bool(corr_obj.get("all_pass"))
        if isinstance(par_obj, dict) and "all_pass" in par_obj:
            has_gate = True
            gate_ok = gate_ok and bool(par_obj.get("all_pass"))
        if not has_gate:
            gate_ok = False
        gate = "PASS" if gate_ok else "FAIL"
        prose_c1_obj = (((m.get("decode") or {}).get("prose") or {}).get("c1") or {})
        code_c1_obj = (((m.get("decode") or {}).get("code") or {}).get("c1") or {})
        prose_dec = float((prose_c1_obj.get("decode_tps") or prose_c1_obj.get("tps") or {}).get("mean") or 0.0)
        prose_e2e = float((prose_c1_obj.get("wall_tps") or prose_c1_obj.get("tps") or {}).get("mean") or 0.0)
        code_dec = float((code_c1_obj.get("decode_tps") or code_c1_obj.get("tps") or {}).get("mean") or 0.0)
        code_e2e = float((code_c1_obj.get("wall_tps") or code_c1_obj.get("tps") or {}).get("mean") or 0.0)
        peak = 0.0
        for dom in ("prose", "code"):
            for entry in ((m.get("decode") or {}).get(dom) or {}).values():
                if isinstance(entry, dict):
                    peak = max(peak, float((entry.get("tps") or {}).get("mean") or 0.0))
        peak_pf = 0.0
        for p in (m.get("prefill") or []):
            if isinstance(p, dict):
                peak_pf = max(peak_pf, float(p.get("prefill_tps") or 0.0))
        warm_obj = m.get("warm_ttft") or {}
        if isinstance(warm_obj, dict) and warm_obj.get("warm_ttft_s"):
            if warm_obj.get("ok"):
                warm_s = float((warm_obj.get("warm_ttft_s") or {}).get("p50") or 0.0)
                warm_str = f"{warm_s:.3f}s ({float(warm_obj.get('speedup_x') or 0.0):.1f}x)"
            else:
                warm_str = "FAIL"
        else:
            pc = (((m.get("correctness") or {}).get("checks") or {}).get("prefix_cache") or {})
            warm_s = float(pc.get("warm_ttft_s") or 0.0)
            pf_x = float(pc.get("speedup_x") or 0.0)
            if warm_s > 0:
                warm_str = f"{warm_s:.3f}s ({pf_x:.1f}x)"
            elif pf_x > 0:
                warm_str = f"{pf_x:.1f}x"
            else:
                warm_str = "—"
        prose_str = f"{prose_dec:.1f} / {prose_e2e:.1f}" if prose_c1_obj else "—"
        code_str = f"{code_dec:.1f} / {code_e2e:.1f}" if code_c1_obj else "—"
        peak_str = f"{peak:.1f} tok/s" if peak > 0 else "—"
        pf_str = f"{peak_pf:,.0f} tok/s" if peak_pf > 0 else "—"
        lines.append(
            f"| {m.get('date','')} | {m.get('host','')} | `{m.get('model','')}` | `{m.get('git_rev','')}` | "
            f"**{gate}** | {prose_str} | {code_str} | "
            f"{peak_str} | {pf_str} | {warm_str} |"
        )
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def detect_git_rev(repo_root: Path) -> str:
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        if not rev:
            return "unknown"
    except Exception:
        return "unknown"
    try:
        rc = subprocess.call(
            ["git", "-C", str(repo_root), "diff-index", "--quiet", "HEAD", "--"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return f"{rev}-dirty" if rc != 0 else rev
    except Exception:
        return rev


def main() -> int:
    ap = argparse.ArgumentParser(description="Blackfold.cpp Correctness Gate & Manifest Benchmark Suite")
    ap.add_argument("--url", required=True, help="Router base URL, e.g. http://127.0.0.1:8210")
    ap.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if omitted)")
    ap.add_argument("--host-label", default=socket.gethostname(), help="Hardware/host label for manifest")
    ap.add_argument("--git-rev", default="", help="Optional git revision override (auto-detected from repo root if omitted)")
    ap.add_argument("--steering-alias", default="", help="Optional steering alias to verify")
    ap.add_argument("--concurrency", default="1,4", help="Comma-separated concurrency levels (e.g. 1,2,4,8)")
    ap.add_argument("--trials", type=int, default=3, help="Trials per concurrency point")
    ap.add_argument("--max-tokens", type=int, default=96, help="Generated tokens per decode run")
    ap.add_argument("--needle-tokens", type=int, default=4096, help="Needle-in-a-haystack context size (0 to skip)")
    ap.add_argument("--prefill-sizes", default="2048,8192", help="Comma-separated prefill sizes (empty to skip)")
    ap.add_argument("--warm-ttft-tokens", type=int, default=0, help="Exact repeated-prompt Warm TTFT size (0 to skip)")
    ap.add_argument("--busy-tokens", type=int, default=8192, help="Background prefill tokens for busy-TTFT test (0 to skip)")
    ap.add_argument("--require-gate", action="store_true", help="Abort before perf benchmarks if Correctness/Parity Gate fails")
    ap.add_argument("--verify-parity", action="store_true", help="Run cross-mode SHA-256 bit-exactness parity gate (cold vs warm prefix vs concurrent c=2)")
    ap.add_argument("--parity-ref-url", default="", help="Optional reference server URL (e.g. --spec none serial server) for cross-server parity verification")
    ap.add_argument("--parity-ref-model", default="", help="Optional model ID for --parity-ref-url (auto-detected from /v1/models if omitted)")
    ap.add_argument("--parity-max-tokens", type=int, default=64, help="Max generated tokens per parity prompt")
    ap.add_argument("--parity-only", action="store_true", help="Run only the cross-mode parity gate (skip correctness gate & perf benchmarks)")
    ap.add_argument("--out", default="", help="Output JSON manifest path")
    ap.add_argument("--render-report", default="", help="Optional REPORT.md path to regenerate from manifests dir")
    args = ap.parse_args()

    verify_parity = bool(args.verify_parity or args.parity_only or args.parity_ref_url.strip())

    base_url = args.url.rstrip("/")
    model = args.model
    if not model:
        code, _, mj = http_json(f"{base_url}/v1/models")
        if code != 200 or not mj.get("data"):
            print(f"ERROR: failed to query {base_url}/v1/models (HTTP {code})", file=sys.stderr)
            return 2
        model = mj["data"][0]["id"]

    repo_root = Path(__file__).resolve().parent.parent
    git_rev = args.git_rev.strip() if args.git_rev.strip() else detect_git_rev(repo_root)

    correctness: dict[str, Any] = {}
    if not args.parity_only:
        print(f"==> Running Correctness Gate on {base_url} (model={model})...")
        correctness = run_correctness_gate(base_url, model, args.needle_tokens, args.steering_alias or None)
        for k, v in correctness["checks"].items():
            print(f"  [{'PASS' if v.get('pass') else 'FAIL'}] {k}: {json.dumps(v)}")

    parity: dict[str, Any] = {}
    if verify_parity:
        ref_desc = f", ref={args.parity_ref_url.rstrip('/')}" if args.parity_ref_url.strip() else ""
        print(f"==> Running Cross-Mode Parity Gate on {base_url} (model={model}{ref_desc})...")
        parity = run_parity_gate(
            base_url,
            model,
            ref_url=args.parity_ref_url.strip() or None,
            ref_model=args.parity_ref_model.strip() or None,
            max_tokens=args.parity_max_tokens,
        )
        for pname, pval in parity["prompts"].items():
            cold_h = pval["cold_c1"]["sha256"][:12]
            cold_st = pval["cold_c1"]["status"]
            warm_ok = pval["warm_prefix_c1"]["pass"]
            warm_st = pval["warm_prefix_c1"]["status"]
            conc_ok = pval["concurrent_c2"]["pass"]
            conc_st = pval["concurrent_c2"]["status"]
            comp_st = pval["concurrent_c2"]["companion_status"]
            ref_info = ""
            if "ref_server" in pval:
                ref_info = f" ref={'OK' if pval['ref_server']['pass'] else 'DIFF'}"
            extra = ""
            if cold_st != 200:
                extra += f" [cold_http={cold_st}]"
            if warm_st != 200:
                extra += f" [warm_http={warm_st}]"
            elif not warm_ok:
                extra += f" [warm_diff@{pval['warm_prefix_c1'].get('first_diff_char_offset')}]"
            if conc_st != 200 or comp_st != 200:
                extra += f" [c2_http={conc_st}/{comp_st}]"
            elif not conc_ok:
                extra += f" [c2_diff@{pval['concurrent_c2'].get('first_diff_char_offset')}]"
            if "ref_server" in pval and not pval["ref_server"]["pass"]:
                ref_st = pval["ref_server"]["status"]
                if ref_st != 200:
                    extra += f" [ref_http={ref_st}]"
                else:
                    src = pval["ref_server"].get("first_diff_source") or "cold_c1"
                    extra += f" [ref_diff({src})@{pval['ref_server'].get('first_diff_char_offset')}]"
            print(
                f"  [{'PASS' if pval['pass'] else 'FAIL'}] {pname}: sha256={cold_h} "
                f"warm={'OK' if warm_ok else 'DIFF'} c2={'OK' if conc_ok else 'DIFF'}{ref_info}{extra}"
            )

    gates_pass = True
    if correctness:
        gates_pass = gates_pass and bool(correctness.get("all_pass"))
    if parity:
        gates_pass = gates_pass and bool(parity.get("all_pass"))

    decode_res: dict[str, dict[str, Any]] = {"prose": {}, "code": {}}
    prefill_res: list[dict[str, Any]] = []
    warm_res: dict[str, Any] = {}
    busy_res: dict[str, Any] = {}

    if not args.parity_only and not (args.require_gate and not gates_pass):
        concs = [int(x) for x in args.concurrency.split(",") if x.strip()]
        prose_prompt = "Explain why KV prefix caching and continuous batching improve tail latency in LLM serving."
        code_prompt = "Write a clean C++20 lock-free ring buffer with atomic head and tail indices and unit test."
        for dom, prompt in (("prose", prose_prompt), ("code", code_prompt)):
            for c in concs:
                print(f"==> Benchmarking decode.{dom} c={c} (n={args.trials})...")
                r = bench_decode_workload(base_url, model, prompt, c, args.trials, args.max_tokens)
                decode_res[dom][f"c{c}"] = r
                print(
                    f"    c{c}: decode={r['decode_tps']['mean']:.1f} tok/s, e2e={r['wall_tps']['mean']:.1f} tok/s "
                    f"(±{r['tps']['ci95_pct']:.1f}% CI95), ttft p50={r['ttft_s']['p50']:.3f}s"
                )

        prefill_sizes = [int(x) for x in args.prefill_sizes.split(",") if x.strip()]
        if prefill_sizes:
            print(f"==> Benchmarking prefill sweep {prefill_sizes}...")
            prefill_res = bench_prefill_sweep(base_url, model, prefill_sizes)
            for p in prefill_res:
                print(f"    {p['target_tokens']} tok: {p['prefill_tps']:.1f} tok/s (ttft={p['ttft_s']:.3f}s)")

        if args.warm_ttft_tokens > 0:
            print(f"==> Benchmarking warm-TTFT ({args.warm_ttft_tokens} tok, n={args.trials})...")
            warm_res = bench_warm_ttft(base_url, model, args.warm_ttft_tokens, args.trials)
            print(
                f"    {warm_res['prompt_tokens']} tok: cold={warm_res['cold_ttft_s']:.3f}s "
                f"({warm_res['cold_prefill_tps']:.1f} tok/s) -> warm p50={warm_res['warm_ttft_s']['p50']:.3f}s "
                f"({warm_res['speedup_x']:.1f}x)"
            )

        if args.busy_tokens > 0:
            print(f"==> Benchmarking busy-TTFT (short alongside {args.busy_tokens}-tok prefill)...")
            busy_res = bench_busy_ttft(base_url, model, args.busy_tokens)
            print(f"    short_ttft={busy_res['short_ttft_s']:.3f}s (bg_ttft={busy_res['bg_ttft_s']:.3f}s)")

    manifest: dict[str, Any] = {
        "schema": "blackfold.benchmark.v1",
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": args.host_label,
        "url": base_url,
        "model": model,
        "git_rev": git_rev,
        "correctness": correctness,
        "decode": decode_res,
        "prefill": prefill_res,
        "warm_ttft": warm_res,
        "busy_ttft": busy_res,
    }
    if parity:
        manifest["parity"] = parity

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"==> Wrote manifest: {out_p}")
        if args.render_report:
            render_report(out_p.parent, Path(args.render_report))
            print(f"==> Updated report: {args.render_report}")

    return 0 if gates_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
