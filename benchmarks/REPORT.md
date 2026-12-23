# Blackfold.cpp Verified Benchmark & Correctness Report

_Auto-generated from committed JSON manifests by `tools/bench_manifest.py`._

| Date | Host | Model | Git | Gate | Prose c1 (dec/e2e) | Code c1 (dec/e2e) | Peak Conc | Peak Prefill | Warm TTFT |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| 2026-12-23 | 4x GB10 TP=4 Dual-Rail RoCE (dgx5-dgx8) | `DeepSeek-V4.1-Flash-1214-BLACKFOLDX` | `1e0ec43-dirty` | **PASS** | 72.1 / 65.0 | 105.3 / 90.1 | 155.7 tok/s | 7,684 tok/s | 0.643s (7.8x) |
| 2026-12-18 | 4x GB10 DP=2xTP=2 RoCE (dgx1+2,5+6) | `DeepSeek-V4.1-Flash-1017-BLACKFOLDX` | `dd211c4-dirty` | **PASS** | 58.0 / 45.3 | 79.8 / 60.9 | 136.0 tok/s | 1,864 tok/s | 0.725s (7.9x) |
| 2026-12-22 | 2x GB10 TP=2 RoCE (dgx3+dgx4) | `GLM-5.3-BLACKFOLDX` | `3dc3aa0-dirty` | **PASS** | 39.6 / 36.2 | 44.5 / 40.2 | 44.5 tok/s | 1,725 tok/s | 0.457s (10.9x) |
| 2026-12-18 | 1x GB10 (dgx9) | `Inkling-2-Mini-BLACKFOLDX` | `dd211c4-dirty` | **PASS** | 27.8 / 23.5 | 27.5 / 24.0 | 27.8 tok/s | 1,990 tok/s | 0.873s (4.6x) |
| 2026-12-18 | 1x GB10 Batched (dgx9) | `Inkling-2-Mini-BLACKFOLDX` | `1f39451-dirty` | **PASS** | 28.3 / 25.9 | 28.3 / 25.9 | 66.3 tok/s | 2,223 tok/s | 0.589s (6.1x) |
| 2026-12-22 | 1x GB10 (dgx2) | `Qwen4-35B-A3B-BLACKFOLDX` | `3dc3aa0-dirty` | **PASS** | 86.8 / 77.5 | 89.8 / 79.6 | 90.6 tok/s | 4,404 tok/s | 0.372s (4.6x) |
| 2026-12-18 | 1x GB10 (c1) / 2x GB10 DP=2 (dgx7+dgx8) | `Qwen4-35B-A3B-BLACKFOLDX` | `unknown` | **PASS** | 87.7 / 84.4 | 91.1 / 87.5 | 168.9 tok/s | 6,666 tok/s | 0.034s (38.9x) |
