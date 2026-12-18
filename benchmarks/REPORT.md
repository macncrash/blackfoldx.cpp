# Blackfold.cpp Verified Benchmark & Correctness Report

_Auto-generated from committed JSON manifests by `tools/bench_manifest.py`._

| Date | Host | Model | Git | Gate | Prose c1 | Code c1 | Peak Conc | Prefix Hit |
|---|---|---|---|---|---:|---:|---:|---:|
| 2026-12-18 | 4x GB10 DP=2xTP=2 RoCE (dgx1+2,5+6) | `DeepSeek-V4.1-Flash-1017-BLACKFOLDX` | `dd211c4-dirty` | **PASS** | 58.0 tok/s | 79.8 tok/s | 136.0 tok/s | 7.9x |
| 2026-12-18 | 2x GB10 TP=2 RoCE (dgx3+dgx4) | `GLM-5.3-BLACKFOLDX` | `dd211c4-dirty` | **PASS** | 30.2 tok/s | 32.6 tok/s | 32.6 tok/s | 5.0x |
| 2026-12-18 | 1x GB10 (dgx9) | `Inkling-2-Mini-BLACKFOLDX` | `dd211c4-dirty` | **PASS** | 27.8 tok/s | 27.5 tok/s | 27.8 tok/s | 4.6x |
| 2026-12-18 | 2x GB10 DP=2 (dgx7+dgx8) | `Qwen4-35B-A3B-BLACKFOLDX` | `dd211c4-dirty` | **PASS** | 75.4 tok/s | 117.3 tok/s | 167.9 tok/s | 20.7x |
