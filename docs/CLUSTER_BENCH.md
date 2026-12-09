# Cluster bench: 200–300 concurrent agents

Capacity math for a data-parallel `blackfold-router` in front of Qwen4-35B-A3B workers, the 07:30 DP=2/DP=3 staging commands, and the `tools/bench_agents.py` comparison against Inkling2-Small on 3× RTX PRO 6000 (B6000P).

Units below are explicit. The three sizing constants are:

```
GDN state     = 61.4 MB/slot = 61,400,000 bytes/slot
BF16 QSA KV   = 23.04 KB/tok = 23,040 bytes/token
FP8 QSA KV    = 11.52 KB/tok = 11,520 bytes/token
```

`MB` and `KB` are decimal (`10^6`, `10^3`). `MiB` and `GiB` are binary (`2^20`, `2^30`). Device sizes are the ones in the platform list: GB10 unified memory in GiB, B6000P and Arc capacities in decimal GB as quoted (`288 GB`, `32 GB`).

## Per-slot formula

GDN state is resident for the life of the slot. QSA KV grows with context length `L` (tokens).

```
slot_bf16(L) = 61,400,000 + L × 23,040
slot_fp8(L)  = 61,400,000 + L × 11,520
```

KV term alone, which lands on whole MiB:

| L | BF16 KV | FP8 KV |
|---:|---:|---:|
| 4,096 | 94,371,840 B = 90 MiB | 45 MiB |
| 8,192 | 180 MiB | 90 MiB |
| 16,384 | 360 MiB | 180 MiB |

GDN is `61.4e6 / 2^20 = 58.556 MiB` per slot. Full slot:

| L | BF16 slot | FP8 slot |
|---:|---:|---:|
| 4,096 | 148.556 MiB = 0.1451 GiB | 103.556 MiB = 0.1011 GiB |
| 8,192 | 238.556 MiB = 0.2330 GiB | 148.556 MiB = 0.1451 GiB |
| 16,384 | 418.556 MiB = 0.4087 GiB | 238.556 MiB = 0.2330 GiB |

`N` agents need `N × slot(L)` bytes, plus one weight replica per DP worker (or one replica for a TP group).

## What is left after weights

From `docs/DESIGN.md` (40 layers, 256 experts, 3.15M params/expert, NVFP4 experts, W8A16 dense, 11 GiB PLE):

```
experts = 256 × 40 × 3.15e6 = 32,256,000,000 params
NVFP4   = params × 0.5  +  params / 16     # 4-bit packed + FP8 scale per 16
        = 18,144,000,000 B = 16.898 GiB
dense   = 1.07 + 0.30 + 0.36 + 0.18 + 0.54 = 2.45 GB = 2.282 GiB
PLE     = 11 GiB
weights = 16.898 + 2.282 + 11 = 30.180 GiB
```

Runtime reserve (CUDA context, activations, graphs, fragmentation): **4 GiB** on NVIDIA boxes, **2 GB** on the 32 GB Arc.

PLE placement:

- GB10: PLE is in the 121 GiB unified pool. It counts against the slot budget.
- RTX PRO 6000: PLE is in the 96 GB GDDR7. It counts.
- Arc Pro B65: PLE stays in host unified shared memory. It does **not** come out of the 32 GB VRAM. VRAM weights are `30.180 GiB − 11 GiB = 20.594 GB` decimal (`16.898 + 2.282 GiB`).

```
usable_per_replica = device − weights_on_that_device − reserve
max_slots          = floor(usable / slot(L))
```

DP replicas each pay `weights`. A TP group pays `weights` once.

## Capacity

### 1× DGX Spark GB10 — 121 GiB unified, 273 GB/s

```
usable = 121 − 30.180 − 4 = 86.820 GiB
```

| KV | L | slot | 200 agents | 300 agents | max slots |
|---|---:|---:|---:|---:|---:|
| BF16 | 4K | 0.145 GiB | 29.02 GiB fit | 43.52 GiB fit | 598 |
| BF16 | 8K | 0.233 GiB | 46.59 GiB fit | 69.89 GiB fit | 372 |
| BF16 | 16K | 0.409 GiB | 81.75 GiB fit | **122.62 GiB does not fit** | **212** |
| FP8 | 4K | 0.101 GiB | 20.23 GiB fit | 30.34 GiB fit | 858 |
| FP8 | 8K | 0.145 GiB | 29.02 GiB fit | 43.52 GiB fit | 598 |
| FP8 | 16K | 0.233 GiB | 46.59 GiB fit | 69.89 GiB fit | 372 |

300 agents at 16K BF16 need a second GB10 or FP8 KV. 200 agents at 16K BF16 fit, with about 5 GiB spare (212 slots).

### DP=2 DGX Spark GB10 — 242 GiB total, 546 GB/s aggregate

Each replica has the same 86.820 GiB usable. Total usable **173.641 GiB**. Slots are per replica; sticky `session_hash % 2` only balances if the hashes do.

| KV | L | max slots (both GPUs) | 300 × slot | fits 300? |
|---|---:|---:|---:|---|
| BF16 | 4K | 1,196 | 43.52 GiB | yes |
| BF16 | 8K | 744 | 69.89 GiB | yes |
| BF16 | 16K | 424 | 122.62 GiB | yes (212/GPU, 150 if perfectly split) |
| FP8 | 16K | 744 | 69.89 GiB | yes |

### DP=3 DGX Spark GB10 — 363 GiB total, 819 GB/s aggregate

Total usable **260.461 GiB**. Per GPU the cap is unchanged (212 slots at 16K BF16). 300 agents are 100 per GPU if the hash splits evenly, under the 212 cap.

| KV | L | max slots | 300 × slot | fits 300? |
|---|---:|---:|---:|---|
| BF16 | 16K | 636 | 122.62 GiB | yes |
| FP8 | 16K | 1,116 | 69.89 GiB | yes |

`--spillover-slots` is what keeps a hot sticky owner from sitting at the per-GPU cap while another replica is idle. `0` is strict sticky.

### DP=3 vs TP=3 on RTX PRO 6000 B6000P

3× 96 GB GDDR7 = **288 GB**, **5.4 TB/s** aggregate (3 × 1.8 TB/s). Decimal GB (`10^9`) matches the 288 GB figure.

```
card   = 96 GB
weights on one card = 30.180 GiB = 32.406 GB
reserve = 4 GB

DP=3 usable = 3 × (96 − 32.406 − 4) = 3 × 59.594 = 178.78 GB
TP=3 usable = 3 × 96 − 32.406 − 4     = 251.59 GB
```

TP saves two weight copies (`2 × 32.406 GB`) and spends them on KV. DP keeps three independent KV pools and three schedulers.

16K BF16 slot = `418,887,360 B = 0.4189 GB`.

| Topology | 16K BF16 max slots | 300 agents (131.67 GB) | 200 agents (87.78 GB) |
|---|---:|---|---|
| DP=3 | 407 (135/GPU) | fits | fits |
| TP=3 | 573 (one pool) | fits | fits |

Same table at 16K FP8 (slot 0.2501 GB): DP=3 max 714, TP=3 max 1,005. Both fit 300.

How they differ once the bytes fit:

- **DP=3** multiplies aggregate decode. Each GPU reads its own full weight set and its own GDN state. The router registers three workers (`session_hash % 3`, spillover when a worker's `active_slots` crosses `--spillover-slots`). No all-reduce on the token path. One dead GPU drops a third of the sessions, not the model.
- **TP=3** is one router worker (`docs/TRANSPORT.md`: a tensor-parallel group registers as one logical worker). Per-request tok/s climbs with the 5.4 TB/s shard bandwidth until the collective shows up. Slot capacity is the larger number above. All 300 agents share one scheduler and one KV pool, so a single stuck batch stalls everyone.

For 200–300 concurrent agents, DP is the aggregate-tok/s and failure-domain choice. TP is the long-context and single-stream choice. At 16K BF16 both hold 300 agents; DP=3's per-GPU cap (135) is the one that spillover has to protect.

### 1× Intel Arc Pro B65 — 32 GB VRAM + host-USM PLE

```
vram weights = 20.594 GB     # PLE is not in VRAM
reserve      = 2 GB
usable       = 32 − 20.594 − 2 = 9.406 GB
```

| KV | L | slot | max slots | 200 agents | 300 agents |
|---|---:|---:|---:|---|---|
| BF16 | 4K | 155.77 MB | 60 | no (31.15 GB) | no |
| BF16 | 8K | 250.14 MB | 37 | no | no |
| BF16 | 16K | 438.89 MB | 21 | no | no |
| FP8 | 4K | 108.59 MB | 86 | no (21.72 GB) | no |
| FP8 | 8K | 155.77 MB | 60 | no | no |
| FP8 | 16K | 250.14 MB | 37 | no | no |

Host-USM gets the 11 GiB PLE table off the device. It does not add KV. One B65 is a short-context, low-concurrency worker (tens of slots), not a 200-agent pool.

## Throughput ceiling

Single-stream decode is weight-round bound. `docs/DESIGN.md` budgets about **5.6 GB per speculative round** (~3.8 accepted tokens on the mean mix), which at 273 GB/s is ~20 ms/round before the GDN term matters.

Each live agent also touches its GDN state every output token. Counting a full read and a full write:

```
B_gdn = 2 × 61.4 MB = 122,800,000 bytes per output token per agent
agg_tok_s ≤ bandwidth / B_gdn
```

KV's own delta is 23,040 B (BF16) or 11,520 B (FP8) per token. That is three orders of magnitude under the GDN term, so it does not move this ceiling. QSA lookups are the indexer top-k, not a full-context scan, and are not added here.

This is a ceiling, not a forecast. One agent never reaches it, because the 5.6 GB weight round dominates. It becomes the cap when `N × 122.8 MB` is in the same range as that weight traffic.

| Platform | Bandwidth | GDN R+W ceiling | per agent at 200 | per agent at 300 |
|---|---:|---:|---:|---:|
| 1× GB10 | 273 GB/s | 2,223 tok/s | 11.1 | 7.4 |
| DP=2 GB10 | 546 GB/s | 4,446 tok/s | 22.2 | 14.8 |
| DP=3 GB10 | 819 GB/s | 6,669 tok/s | 33.3 | 22.2 |
| DP=3 B6000P | 5.4 TB/s | 43,974 tok/s | 219.9 | 146.6 |

DP multiplies the ceiling by the GPU count because each replica streams its own GDN. TP=3 has the same 5.4 TB/s of DRAM but spends some of it on the collective, and every token still touches GDN state that lives on the shards. Use the DP=3 row as the DRAM upper bound for 3× B6000P, then let the bench measure how much the collective and the scheduler give back.

A read-only touch (61.4 MB, no write) doubles every number in that table. Blackfold's GDN path writes the resident state, so the R+W column is the one to plan against.

## 07:30 staging

Build the router and worker on the staging host first (`cmake --build build`). The worker binary that gets synced must be the CUDA build from a GB10, or already be installed at `~/blackfold-test/blackfold-worker` on each node. The script will not build remotely.

DP=2, spill when a worker has 64 admitted requests and another is lighter, stop the live unit only for the window:

```bash
./tools/stage_dp.sh start \
  --nodes "dgx9,dgx10" \
  --model /path/to/Qwen4 \
  --drafter /path/to/DFlash2 \
  --router-host 0.0.0.0 \
  --router-port 8200 \
  --ssh-key ~/.ssh/dgx_user1_rsa16384_202612 \
  --max-ctx 16384 \
  --max-slots 64 \
  --w4a16-dense \
  --stop-existing
```

DP=3 is the same command with `--nodes "dgx9,dgx10,dgx11"`.

`--max-slots 64` becomes `blackfold-router --spillover-slots 64`. `0` (or omitting the flag) is strict `session_hash % N`. Workers listen on `0.0.0.0:9110`. State, including whether `qwen4-35b-a3b.service` was active, is written to `/tmp/blackfold_dp_state.json` before that unit is stopped.

```bash
./tools/stage_dp.sh status
./tools/stage_dp.sh stop
```

`stop` kills the local router and the recorded remote workers, then starts `qwen4-35b-a3b.service` only on nodes where it was active. Confirm it is active before leaving the box (`docs/ROADMAP.md`).

Router flags the script does not have to pass by hand, if you start it yourself:

```
blackfold-router --bind 0.0.0.0 --port 8200 \
  --routing sticky --spillover-slots 64 \
  --worker dgx9:9110 --worker dgx10:9110
```

`--routing least-loaded` ignores affinity and picks the minimum `(active_slots, routed_requests)`. `--workers-file` is one `host:port` per line, `#` comments ignored. `GET /metrics` is the balance check `status` prints.

## Comparison protocol (vs Inkling2-Small on 3× B6000P)

Run both servers with the same harness, the same sweep, and the same prompt. Inkling does not need `/metrics`; the client records TTFT and tok/s either way. Blackfold `status` (or the harness's `/metrics` dump) is how you see whether sticky hash actually spread the 300 sessions.

Saturate, raw aggregate, then the agent loop. Point `--urls` at both so the Markdown table is one comparison.

```bash
python3 tools/bench_agents.py \
  --urls blackfold-dp2-gb10=http://127.0.0.1:8200,inkling2-3xb6000p=http://<inkling-host>:<port> \
  --label 0730-dp2 \
  --model Qwen4-35B-A3B \
  --concurrency 1,4,8,16,32,64,128,200,300 \
  --mode saturate \
  --turns 3 \
  --prompt-tokens 512 \
  --max-tokens 128 \
  --timeout 180 \
  --json-out /tmp/bench-0730-saturate.json

python3 tools/bench_agents.py \
  --urls blackfold-dp2-gb10=http://127.0.0.1:8200,inkling2-3xb6000p=http://<inkling-host>:<port> \
  --label 0730-dp2 \
  --model Qwen4-35B-A3B \
  --concurrency 1,4,8,16,32,64,128,200,300 \
  --mode agentic \
  --turns 3 \
  --tool-pause-ms 1500 \
  --prompt-tokens 512 \
  --max-tokens 128 \
  --timeout 180 \
  --json-out /tmp/bench-0730-agentic.json
```

What each mode does:

- **saturate** — `C` agents, `--turns` requests each, back-to-back, no pause. Same shared system prefix (padded to `--prompt-tokens` at 4 bytes/token) plus a short per-agent task. `X-Session-Id: agent-{i}` so sticky routing and prefix cache stay hot.
- **agentic** — the same prefix and session id, then `--turns` (default 3) with the assistant reply and a tool-result user message appended each turn, and `--tool-pause-ms` (default 1500) between turns. That is the KV-growth case.

Repeat the pair after restaging with three nodes (`--label 0730-dp3`). Do not change `--prompt-tokens`, `--max-tokens`, `--turns`, or the concurrency list between Blackfold and Inkling.

Read these columns at `C=200` and `C=300`, saturate and agentic:

| Column | Meaning |
|---|---|
| `ok/total` | Finished requests vs `C × turns`. A gap here is a capacity or timeout failure, not a tok/s win. |
| `agg_tok_s` | Output tokens of the ok requests divided by wall time. |
| `per_agent_tok_s` | Mean over agents of (that agent's output tokens / its decode time after TTFT). |
| `ttft_p50_ms`, `ttft_p99_ms` | Client time to first content token. p99 is the overload signal. |
| `prefill_agg_tok_s` | Prompt tokens of the ok requests divided by wall time. |
| `/metrics` workers | `routed_requests` should be roughly even. One worker with all of `C` means spillover is off or every session hashed to the same owner. |

`stop` after the last run, and check `qwen4-35b-a3b.service` is active again on every node that had it.

Context sweeps use the same command with `--prompt-tokens 4096`, `8192`, or `16384` and a smaller concurrency list (`32,64,128,200,300`) so the prefill time stays inside `--timeout`. Match the KV dtype to the table above: 300 × 16K BF16 does not fit on 1× GB10, and it does fit on DP=2.
