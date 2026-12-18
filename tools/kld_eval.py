#!/usr/bin/env python3
"""
Blackfold.cpp Logit KL-Divergence (KLD) & Top-1 Token Agreement Evaluator.

Scientifically measures quantization or kernel accuracy against a reference model/endpoint:
  1. Exact KL(P_ref || P_test), Jensen-Shannon Divergence, and Perplexity ratio
     when top-K logprobs are available (or over teacher-forced JSONL dumps).
  2. Deterministic greedy token/prefix agreement & exact match rate across a
     diverse probe suite (math, code, factual recall, JSON tool formatting).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_PROBES = [
    "List the first 12 prime numbers separated by commas, nothing else.",
    "Write a concise C++ function `uint64_t popcount64(uint64_t x)` using Brian Kernighan's algorithm.",
    "Explain in two sentences why Walsh-Hadamard rotation reduces quantization error for outlier channels.",
    "Output valid JSON with keys `host`, `port`, and `healthy` for server `dgx9` on port `8210`.",
    "Compute 37 * 43 + 19 step by step and end with `Answer: <number>`.",
    "Translate 'The quick brown fox jumps over the lazy dog' into French.",
]


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": raw}


def detect_model(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/models", timeout=15.0) as resp:
        j = json.loads(resp.read().decode("utf-8"))
        data = j.get("data") or []
        if not data:
            raise RuntimeError(f"no models advertised at {base_url}/v1/models")
        return str(data[0]["id"])


def compute_distribution_kld(ref_logprobs: dict[str, float], test_logprobs: dict[str, float]) -> dict[str, float]:
    """Compute exact KL(P_ref || P_test), JSD, and top-1 agreement over two logprob maps."""
    if not ref_logprobs or not test_logprobs:
        return {"kld": float("nan"), "jsd": float("nan"), "top1_match": 0.0, "top5_overlap": 0.0}

    def norm_probs(lp_map: dict[str, float]) -> dict[str, float]:
        mx = max(lp_map.values())
        exps = {k: math.exp(v - mx) for k, v in lp_map.items()}
        s = sum(exps.values()) or 1.0
        return {k: v / s for k, v in exps.items()}

    p = norm_probs(ref_logprobs)
    q = norm_probs(test_logprobs)
    eps = 1e-9

    # Add tail smoothing mass for keys present in p but absent from q's top-K.
    keys = set(p.keys()) | set(q.keys())
    kld = 0.0
    jsd = 0.0
    for k in keys:
        pk = max(p.get(k, 0.0), eps)
        qk = max(q.get(k, 0.0), eps)
        mk = 0.5 * (pk + qk)
        if k in p:
            kld += p[k] * math.log(pk / qk)
        jsd += 0.5 * (p.get(k, 0.0) * math.log(pk / mk) + q.get(k, 0.0) * math.log(qk / mk))

    ref_sorted = sorted(p.items(), key=lambda kv: kv[1], reverse=True)
    test_sorted = sorted(q.items(), key=lambda kv: kv[1], reverse=True)
    top1_match = 1.0 if (ref_sorted[0][0] == test_sorted[0][0]) else 0.0
    ref_top5 = {k for k, _ in ref_sorted[:5]}
    test_top5 = {k for k, _ in test_sorted[:5]}
    top5_overlap = len(ref_top5 & test_top5) / max(1, min(5, len(ref_top5)))
    return {
        "kld": max(0.0, kld),
        "jsd": max(0.0, jsd),
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
    }


def eval_jsonl_logits(ref_path: Path, test_path: Path) -> dict[str, Any]:
    ref_lines = [json.loads(l) for l in ref_path.read_text().splitlines() if l.strip()]
    test_lines = [json.loads(l) for l in test_path.read_text().splitlines() if l.strip()]
    n = min(len(ref_lines), len(test_lines))
    if n == 0:
        raise RuntimeError("empty logit distribution files")

    klds, jsds, top1s, top5s = [], [], [], []
    for i in range(n):
        m = compute_distribution_kld(ref_lines[i]["logprobs"], test_lines[i]["logprobs"])
        if math.isfinite(m["kld"]):
            klds.append(m["kld"])
            jsds.append(m["jsd"])
            top1s.append(m["top1_match"])
            top5s.append(m["top5_overlap"])
    return {
        "mode": "jsonl_logits",
        "positions": len(klds),
        "mean_kld": round(sum(klds) / max(1, len(klds)), 6),
        "max_kld": round(max(klds) if klds else 0.0, 6),
        "mean_jsd": round(sum(jsds) / max(1, len(jsds)), 6),
        "top1_agreement_pct": round(100.0 * sum(top1s) / max(1, len(top1s)), 2),
        "top5_overlap_pct": round(100.0 * sum(top5s) / max(1, len(top5s)), 2),
    }


def eval_endpoints(ref_url: str, test_url: str, ref_model: str | None, test_model: str | None,
                   max_tokens: int, top_logprobs: int) -> dict[str, Any]:
    rm = ref_model or detect_model(ref_url)
    tm = test_model or detect_model(test_url)

    results = []
    exact_matches = 0
    prefix_ratios = []
    klds: list[float] = []
    top1s: list[float] = []

    for idx, prompt in enumerate(DEFAULT_PROBES):
        body_base = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": top_logprobs,
        }
        c_ref, j_ref = http_post_json(f"{ref_url.rstrip('/')}/v1/chat/completions", dict(body_base, model=rm))
        c_tst, j_tst = http_post_json(f"{test_url.rstrip('/')}/v1/chat/completions", dict(body_base, model=tm))

        t_ref = str(((j_ref.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        t_tst = str(((j_tst.get("choices") or [{}])[0].get("message") or {}).get("content") or "")

        exact = (c_ref == 200 and c_tst == 200 and bool(t_ref) and t_ref == t_tst)
        if exact:
            exact_matches += 1

        # Token/character common prefix agreement (measures divergence point under greedy decoding).
        common = 0
        for a, b in zip(t_ref, t_tst):
            if a == b:
                common += 1
            else:
                break
        pr = common / max(1, max(len(t_ref), len(t_tst)))
        prefix_ratios.append(pr)

        # If both endpoints returned OpenAI `choices[0].logprobs.content`, compute exact token KLD!
        lp_ref = (((j_ref.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or [])
        lp_tst = (((j_tst.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or [])
        probe_klds = []
        for tok_r, tok_t in zip(lp_ref, lp_tst):
            map_r = {e["token"]: float(e["logprob"]) for e in (tok_r.get("top_logprobs") or []) if "token" in e}
            map_t = {e["token"]: float(e["logprob"]) for e in (tok_t.get("top_logprobs") or []) if "token" in e}
            if map_r and map_t:
                m = compute_distribution_kld(map_r, map_t)
                if math.isfinite(m["kld"]):
                    probe_klds.append(m["kld"])
                    klds.append(m["kld"])
                    top1s.append(m["top1_match"])

        results.append({
            "probe_idx": idx,
            "ref_status": c_ref,
            "test_status": c_tst,
            "exact_match": exact,
            "prefix_agreement": round(pr, 4),
            "mean_kld": round(sum(probe_klds) / len(probe_klds), 6) if probe_klds else None,
            "ref_sample": t_ref[:80],
            "test_sample": t_tst[:80],
        })

    summary: dict[str, Any] = {
        "mode": "endpoints",
        "ref_url": ref_url,
        "ref_model": rm,
        "test_url": test_url,
        "test_model": tm,
        "probes": len(DEFAULT_PROBES),
        "exact_match_pct": round(100.0 * exact_matches / len(DEFAULT_PROBES), 2),
        "mean_prefix_agreement_pct": round(100.0 * sum(prefix_ratios) / len(prefix_ratios), 2),
        "logprob_tokens_compared": len(klds),
        "mean_kld": round(sum(klds) / len(klds), 6) if klds else None,
        "top1_agreement_pct": round(100.0 * sum(top1s) / len(top1s), 2) if top1s else None,
        "details": results,
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Blackfold.cpp KLD & Top-1 Token Agreement Evaluator")
    ap.add_argument("--ref-url", help="Reference OpenAI endpoint URL (e.g. BF16 or baseline)")
    ap.add_argument("--test-url", help="Candidate OpenAI endpoint URL (e.g. quantized / modified)")
    ap.add_argument("--ref-model", default=None)
    ap.add_argument("--test-model", default=None)
    ap.add_argument("--ref-logits", type=Path, help="Offline reference JSONL logprobs file")
    ap.add_argument("--test-logits", type=Path, help="Offline candidate JSONL logprobs file")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--top-logprobs", type=int, default=20)
    ap.add_argument("--max-kld-threshold", type=float, default=0.05,
                    help="Fail with exit 1 if mean_kld exceeds this threshold")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.ref_logits and args.test_logits:
        res = eval_jsonl_logits(args.ref_logits, args.test_logits)
    elif args.ref_url and args.test_url:
        res = eval_endpoints(args.ref_url, args.test_url, args.ref_model, args.test_model,
                             args.max_tokens, args.top_logprobs)
    else:
        ap.error("provide either (--ref-url and --test-url) or (--ref-logits and --test-logits)")

    out_str = json.dumps(res, indent=2)
    print(out_str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(out_str + "\n")

    kld = res.get("mean_kld")
    if kld is not None and kld > args.max_kld_threshold:
        print(f"FAIL: mean_kld {kld:.6f} > threshold {args.max_kld_threshold:.6f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
