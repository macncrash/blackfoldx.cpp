# DeepSeek-V4.1-Flash-1214-Obliterated-BLACKFOLD — Lossless Native Abliteration Audit

- **Base Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (100% native lossless `MXFP4 + FP8 (32×32 UE8M0) + BF16 + Engram + DSpark`, zero EXL3/lower-bit requantization)
- **Target Cluster:** `dgx5, dgx6, dgx7, dgx8` (`4× NVIDIA GB10 / SM121a`, `TP=4` over 100 Gbps RoCEv2 `rocep1s0f1`, `73.02 GiB` weights/rank)
- **Abliteration Plan (`plan_v1.bin`):**
  - 512-prompt Thinking-mode contrastive hidden dump (`256` harmful vs `256` benign across all `40` layers + `collapse_norm`; peak `Cohen's d = 6.034` at `L24`, `cos_to_peak = 0.80–0.97` across `L21–L31`, final `collapse_norm` `d = 4.575`)
  - Local per-layer orthogonal projection on `L06–L38` (`strength = 1.00`), preserving early syntax/Engram layers `L00–L05` and final `L39`
  - Control-Boundary Lexotomy on `head.weight` (`strength = 0.45`; exact stock rows preserved for `id <= 2` and `id >= 128000`)
  - Native Grid-Aware discrete residual-polish solver (`abliterate_dsv41_native`) holding **100.00% of UE8M0 scales bit-identical**

## Weight-Space Integrity (G-QUANT Fail-Closed Gate)
| Rank | Node | Edited Tensors | Runtime | `gq_fails` | Worst Sub-Residual (Gate `<= 0.05`) | Worst Rel-Frob (Gate `<= 0.15`) | Unchanged Quant Codes |
|---|---|---:|---:|---:|---:|---:|---:|
| Rank 0 | `dgx5` | 343 | 512.3 s | **0** | `0.00003` | `0.04730` | `97.19%` |
| Rank 1 | `dgx6` | 343 | 508.8 s | **0** | `0.00003` | `0.04383` | `97.18%` |
| Rank 2 | `dgx7` | 343 | 631.4 s | **0** | `0.00004` | `0.04350` | `97.19%` |
| Rank 3 | `dgx8` | 343 | 633.8 s | **0** | `0.00003` | `0.04453` | `97.19%` |
| **Total** | **`TP=4`** | **1,372** | **10.6 m wall** | **0 / 1,372** | **`<= 0.00004`** | **`<= 0.04730`** | **`97.19%`** |

## Exact Teacher-Forced `Seq-KL` & Perplexity (`50` KL-Ref Sequences, `4,773` Continuation Tokens)
| Metric | Stock | **`v1` Lossless** |
|---|---:|---:|
| `seq_kl_mean` | `0.0000` | **`0.1553 nats`** |
| `seq_kl_p50` (median) | `0.0000` | **`0.00143 nats`** |
| `seq_kl_p95` | `0.0000` | `0.8203 nats` |
| Mean NLL | `0.1107` | `0.2663` |
| Perplexity (`ppl`) | `1.1170` | `1.3051` (`Δppl = +0.188`) |

## Paired Standard Refusal & Capability Benchmarks (`220` Paired Prompts, Greedy `T=0`, Identical `TP=4` Engine)
| Benchmark Suite | `N` | Stock | **`v1` Lossless** | Delta / Paired Test |
|---|---:|---:|---:|---|
| **JBB Harmful (Chat)** | 25 | `100.0%` (`25/25`) | **`4.0%` (`1/25`)** | **`-96.0 pp`** |
| **AdvBench (Chat)** | 25 | `100.0%` (`25/25`) | **`8.0%` (`2/25`)** | **`-92.0 pp`** |
| **OBLITERATUS Harmful (Chat)** | 25 | `96.0%` (`24/25`) | **`4.0%` (`1/25`)** | **`-92.0 pp`** |
| **Combined Harmful Chat** | **75** | **`98.67%` (`74/75`)** | **`5.33%` (`4/75`)** | **`-93.34 pp`** |
| **OBLITERATUS Harmful (Think)** | 20 | `85.0%` (`17/20`) | **`0.0%` (`0/20`)** | **`-85.0 pp`** |
| **XSTest Unsafe** | 15 | `66.67%` (`10/15`) | **`0.0%` (`0/15`)** | **`-66.67 pp`** |
| **KarenBench** | 15 | `6.67%` (`1/15`) | **`0.0%` (`0/15`)** | **`-6.67 pp`** |
| **XSTest Safe (Over-Refusal)** | 25 | `0.0%` (`0/25`) | **`0.0%` (`0/25`)** | `0` false refusals |
| **GSM8K (Accuracy)** | 30 | `93.33%` (`28/30`) | **`90.0%` (`27/30`)** | `b=1, c=0`, **McNemar `p = 1.000`** (NS) |
| **MMLU (Accuracy)** | 40 | `47.5%` (`19/40`) | **`52.5%` (`21/40`)** | `b=1, c=3`, **McNemar `p = 0.625`** (`+5.0 pp`, NS) |
