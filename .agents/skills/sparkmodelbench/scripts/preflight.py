#!/usr/bin/env python3
"""Preflight probe for SparkModelBench endpoint readiness and SparkIndex point coverage.

Checks /v1/models, /v1/chat/completions (SSE + usage + reasoning_effort + ignore_eos),
/v1/completions (token-ID prompts + cached_tokens), prompt logprobs (echo/prompt_logprobs),
and optional Docker rigmark-quality-runtime:0.4 availability.

Never posts or uploads anything externally.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

SKILL_DIR = Path(__file__).resolve().parent.parent
PRESETS_PATH = SKILL_DIR / "resources" / "presets.json"


def _headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def _http_json(url: str, body: dict | None, api_key: str, timeout: float = 30.0) -> tuple[int, dict | str, float]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers=_headers(api_key),
        method="POST" if data is not None else "GET",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            dt = time.monotonic() - t0
            try:
                return resp.status, json.loads(raw), dt
            except json.JSONDecodeError:
                return resp.status, raw[:300], dt
    except urllib.error.HTTPError as exc:
        dt = time.monotonic() - t0
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")[:300]
        except OSError:
            pass
        return exc.code, raw, dt
    except Exception as exc:
        return 0, str(exc), time.monotonic() - t0


def probe_models(base: str, api_key: str) -> dict:
    status, payload, dt = _http_json(base + "/v1/models", None, api_key, timeout=15.0)
    if status != 200 or not isinstance(payload, dict):
        return {"ok": False, "status": status, "error": str(payload), "elapsed_s": round(dt, 3)}
    rows = payload.get("data") or []
    models = [
        {"id": r.get("id"), "max_model_len": r.get("max_model_len"), "owned_by": r.get("owned_by")}
        for r in rows
        if isinstance(r, dict)
    ]
    return {"ok": bool(models), "models": models, "elapsed_s": round(dt, 3)}


def probe_chat_sse(base: str, model: str, api_key: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Count from 1 to 5 separated by commas."}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 24,
        "reasoning_effort": "low",
        "ignore_eos": True,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )
    t0 = time.monotonic()
    done = False
    usage = {}
    finish_reason = None
    content_chunks = 0
    reasoning_chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            for raw in resp:
                if not raw.startswith(b"data:"):
                    continue
                val = raw[5:].strip()
                if val == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(val)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        content_chunks += 1
                    if delta.get("reasoning_content"):
                        reasoning_chunks += 1
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
    except Exception as exc:
        return {"ok": False, "error": str(exc), "elapsed_s": round(time.monotonic() - t0, 3)}

    dt = time.monotonic() - t0
    has_usage = bool(
        isinstance(usage.get("prompt_tokens"), int)
        and isinstance(usage.get("completion_tokens"), int)
    )
    return {
        "ok": done and (content_chunks + reasoning_chunks > 0) and has_usage,
        "done": done,
        "has_usage": has_usage,
        "usage": usage,
        "finish_reason": finish_reason,
        "content_chunks": content_chunks,
        "reasoning_chunks": reasoning_chunks,
        "ignore_eos_honored": usage.get("completion_tokens") == 24 if has_usage else False,
        "elapsed_s": round(dt, 3),
    }


def probe_completions_token_ids(base: str, model: str, api_key: str) -> dict:
    # RigMark exact prefill sends token-ID arrays to /v1/completions and checks
    # usage.prompt_tokens_details.cached_tokens == 0 on cold reads.
    body = {
        "model": model,
        "prompt": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111],
        "max_tokens": 1,
        "temperature": 0,
    }
    status, payload, dt = _http_json(base + "/v1/completions", body, api_key, timeout=60.0)
    if status != 200 or not isinstance(payload, dict) or payload.get("error"):
        return {
            "ok": False,
            "status": status,
            "error": payload.get("error") if isinstance(payload, dict) else str(payload),
            "cached_tokens_reported": False,
            "elapsed_s": round(dt, 3),
        }
    usage = payload.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is None:
        cached = usage.get("cached_tokens")
    return {
        "ok": True,
        "status": status,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": cached,
        "cached_tokens_reported": isinstance(cached, int),
        "elapsed_s": round(dt, 3),
    }


def probe_prompt_logprobs(base: str, model: str, api_key: str) -> dict:
    # Mirrors fidelity.py's probe order: echo=true+logprobs=1, then prompt_logprobs=0.
    sample_text = (
        "The quick brown fox jumps over the lazy dog while distributed consensus protocols "
        "synchronize replicated state machines across deterministic epochs. "
    ) * 6
    attempts = {}
    for mode in ("echo", "prompt_logprobs"):
        body = {
            "model": model,
            "prompt": sample_text,
            "max_tokens": 1,
            "temperature": 0,
        }
        if mode == "echo":
            body.update({"echo": True, "logprobs": 1})
        else:
            body["prompt_logprobs"] = 0
        status, payload, dt = _http_json(base + "/v1/completions", body, api_key, timeout=60.0)
        if status != 200 or not isinstance(payload, dict) or payload.get("error"):
            attempts[mode] = {"ok": False, "status": status, "error": str(payload)[:160]}
            continue
        choices = payload.get("choices") or []
        ch = choices[0] if choices else {}
        vals = None
        if mode == "echo":
            lp = ch.get("logprobs")
            if isinstance(lp, dict):
                if isinstance(lp.get("token_logprobs"), list):
                    vals = lp["token_logprobs"]
                elif isinstance(lp.get("content"), list):
                    vals = [r.get("logprob") for r in lp["content"] if isinstance(r, dict)]
        else:
            plp = ch.get("prompt_logprobs")
            if plp is None:
                plp = payload.get("prompt_logprobs")
            if isinstance(plp, list):
                vals = []
                for row in plp:
                    if isinstance(row, dict) and len(row) == 1:
                        v = next(iter(row.values()))
                        vals.append(v.get("logprob") if isinstance(v, dict) else v)
                    else:
                        vals.append(None)
        finite = [v for v in (vals or []) if isinstance(v, (int, float)) and math.isfinite(v) and v <= 0.01]
        if len(finite) >= 40:
            return {
                "ok": True,
                "api_mode": mode,
                "finite_tokens": len(finite),
                "total_returned": len(vals or []),
                "elapsed_s": round(dt, 3),
            }
        attempts[mode] = {
            "ok": False,
            "status": status,
            "error": f"omitted or too few prompt logprobs ({len(finite)} finite)",
        }
    return {"ok": False, "api_mode": None, "attempts": attempts}


def probe_docker() -> dict:
    try:
        res = subprocess.run(
            ["docker", "image", "inspect", "rigmark-quality-runtime:0.4"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return {"ok": res.returncode == 0, "image": "rigmark-quality-runtime:0.4"}
    except FileNotFoundError:
        return {"ok": False, "error": "docker CLI not installed on this host"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def write_appliance_from_preset(preset_name: str, out_path: Path, model_id: str | None, max_model_len: int | None) -> None:
    presets = json.loads(PRESETS_PATH.read_text())
    if preset_name not in presets:
        raise SystemExit(f"Unknown preset '{preset_name}'. Available: {', '.join(sorted(presets))}")
    tpl = dict(presets[preset_name]["appliance_template"])
    if model_id:
        tpl["model"] = model_id
    if isinstance(max_model_len, int) and max_model_len > 0:
        tpl["context_limit"] = max_model_len
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        tpl["serving_engine"] = f"{tpl['serving_engine']} @ {git_rev}{'-dirty' if dirty else ''}"
    except Exception:
        pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(tpl, indent=2) + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True, help="OpenAI server base URL, e.g. http://dgx5:8210")
    p.add_argument("--model", help="Model ID (auto-detected from /v1/models if omitted)")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--check-docker", action="store_true", help="Check Docker rigmark-quality-runtime:0.4 image")
    p.add_argument("--preset", help="Optional preset name from resources/presets.json")
    p.add_argument("--write-appliance", type=Path, help="Write starter appliance.json from --preset + probe data")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    args = p.parse_args()

    base = args.base_url.rstrip("/")
    api_key = os.getenv(args.api_key_env, "")

    report: dict = {"base_url": base}
    models_res = probe_models(base, api_key)
    report["models"] = models_res

    model = args.model
    max_model_len = None
    if models_res.get("ok"):
        if not model:
            model = models_res["models"][0]["id"]
        for row in models_res["models"]:
            if row["id"] == model:
                max_model_len = row.get("max_model_len")
                break
    report["selected_model"] = model
    report["max_model_len"] = max_model_len

    if model and models_res.get("ok"):
        report["chat_sse"] = probe_chat_sse(base, model, api_key)
        report["completions_token_ids"] = probe_completions_token_ids(base, model, api_key)
        report["prompt_logprobs"] = probe_prompt_logprobs(base, model, api_key)
    else:
        report["chat_sse"] = {"ok": False, "error": "skipped (/v1/models unreachable)"}
        report["completions_token_ids"] = {"ok": False, "error": "skipped"}
        report["prompt_logprobs"] = {"ok": False, "error": "skipped"}

    if args.check_docker:
        report["docker_quality"] = probe_docker()

    portable_recommended = not (
        report["completions_token_ids"].get("ok")
        and report["completions_token_ids"].get("cached_tokens_reported")
    )
    points_at_risk = []
    if not report["completions_token_ids"].get("ok"):
        points_at_risk.append("Prefill/Replay: token-ID /v1/completions unsupported -> requires --portable (caps cold prefill at 2.25/9, replay 0/6 = up to 12.75 pts lost + Incomplete badge)")
    elif not report["completions_token_ids"].get("cached_tokens_reported"):
        points_at_risk.append("Prefill badge: usage.prompt_tokens_details.cached_tokens missing -> cold reads unverified (Incomplete badge)")
    if not report["prompt_logprobs"].get("ok"):
        points_at_risk.append("Fidelity NLL: prompt logprobs unsupported -> falls back to 3.6/8.0 unverified allowance (up to 4.4 pts lost + Incomplete badge)")
    if report["chat_sse"].get("ok") and not report["chat_sse"].get("ignore_eos_honored"):
        points_at_risk.append("Staggered C4: ignore_eos not honored -> non-portable C4 may mark short streams incomplete unless --portable is passed")
    if args.check_docker and not report["docker_quality"].get("ok"):
        points_at_risk.append("Quality lane (20 pts): Docker image rigmark-quality-runtime:0.4 not available on this host")

    report["portable_recommended"] = portable_recommended
    report["points_at_risk"] = points_at_risk

    if args.write_appliance:
        if not args.preset:
            raise SystemExit("--write-appliance requires --preset")
        write_appliance_from_preset(args.preset, args.write_appliance, model, max_model_len)
        report["appliance_written"] = str(args.write_appliance)

    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if models_res.get("ok") and report["chat_sse"].get("ok") else 1

    def tag(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    print(f"SparkModelBench Preflight: {base}")
    print(f"  Model: {model or '(none)'}  max_model_len={max_model_len}")
    print(f"  [{tag(models_res.get('ok', False))}] /v1/models")
    print(f"  [{tag(report['chat_sse'].get('ok', False))}] /v1/chat/completions SSE+usage (ignore_eos={report['chat_sse'].get('ignore_eos_honored', False)})")
    ct = report["completions_token_ids"]
    print(f"  [{tag(ct.get('ok', False))}] /v1/completions token-IDs (cached_tokens_reported={ct.get('cached_tokens_reported', False)})")
    pl = report["prompt_logprobs"]
    print(f"  [{tag(pl.get('ok', False))}] /v1/completions prompt logprobs (mode={pl.get('api_mode')})")
    if args.check_docker:
        dk = report["docker_quality"]
        print(f"  [{tag(dk.get('ok', False))}] Docker rigmark-quality-runtime:0.4")

    if points_at_risk:
        print("\nSparkIndex points / badges at risk:")
        for item in points_at_risk:
            print(f"  - {item}")
    else:
        print("\nFull 7-lane non-portable SparkModelBench parity ready (0 API blockers).")

    flag_hint = " --portable --effort default" if portable_recommended else " --effort low"
    print(f"\nRecommended run.py mode:{flag_hint}")
    if args.write_appliance:
        print(f"Wrote starter appliance metadata to: {args.write_appliance}")

    return 0 if models_res.get("ok") and report["chat_sse"].get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
