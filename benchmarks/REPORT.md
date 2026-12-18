# Blackfold.cpp Verified Benchmark & Correctness Report

_Auto-generated from committed JSON manifests by `tools/bench_manifest.py`._

| Date | Host | Model | Git | Gate | Prose c1 (dec/e2e) | Code c1 (dec/e2e) | Peak Conc | Peak Prefill | Warm TTFT |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| 2026-12-18 | 4x GB10 DP=2xTP=2 RoCE (dgx1+2,5+6) | `DeepSeek-V4.1-Flash-1017-BLACKFOLDX` | `dd211c4-dirty` | **PASS** | 58.0 / 45.3 | 79.8 / 60.9 | 136.0 tok/s | 1,864 tok/s | 0.725s (7.9x) |
| 2026-12-18 | 2x GB10 TP=2 RoCE (dgx3+dgx4) | `GLM-5.3-BLACKFOLDX` | `dd211c4-dirty` | **PASS** | 30.2 / 25.0 | 32.6 / 26.5 | 32.6 tok/s | 1,616 tok/s | 1.080s (5.0x) |
| 2026-12-18 | 1x GB10 (dgx9) | `Inkling-2-Mini-BLACKFOLDX` | `dd211c4-dirty` | **PASS** | 27.8 / 23.5 | 27.5 / 24.0 | 27.8 tok/s | 1,990 tok/s | 0.873s (4.6x) |
| 2026-12-18 | 1x GB10 Batched (dgx9) | `Inkling-2-Mini-BLACKFOLDX` | `1f39451-dirty` | **PASS** | 28.3 / 25.9 | 28.3 / 25.9 | 66.3 tok/s | 2,223 tok/s | 0.589s (6.1x) |
| 2026-12-18 | 1x GB10 (c1) / 2x GB10 DP=2 (dgx7+dgx8) | `Qwen4-35B-A3B-BLACKFOLDX` | `unknown` | **PASS** | 87.7 / 84.4 | 91.1 / 87.5 | 168.9 tok/s | 6,666 tok/s | 0.034s (38.9x) |
