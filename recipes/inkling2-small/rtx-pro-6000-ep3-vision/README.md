# Inkling-2-Small-NF3-BLACKFOLDX (3× RTX PRO 6000 Blackwell Max-Q, EP=3 + BF16 Vision)

Native C++/CUDA `blackfold.cpp` single-host 3-GPU Expert-Parallel (`EP=3`, 128 routed experts/GPU) deployment of `thinkingmachines/Inkling-2-Small` requantized from `366.5 GiB` down to **`238.68 GiB`** while preserving the full **BF16 Vision tower (`model.visual.*`, `0.610 GiB`)** intact and delivering **`262,144` (`256K`) full-precision BF16 KV context** across `3× 95.6 GiB` RTX PRO 6000 Blackwell Max-Q GPUs (`286.8 GiB` total VRAM).

## Requantization Recipe (`tools/requant_inkling2_nf3.cpp`)

- **Edge Expert Layers (`L0`, `L47`):** Kept in **NVFP4** (`4.50 bpw`, group-16 E4M3 scales) — `L0` copied verbatim zero-loss from source, `L47` converted `MXFP8 -> NVFP4` at **`20.43–20.47 dB` SQNR**.
- **Core Expert Layers (`L1..46`):** Converted `NVFP4/MXFP8 -> BF_NF3_G32` (`3.25 bpw`, sign-magnitude 8-level optimal codebook `{±0.095, ±0.320, ±0.600, ±1.000}` with 4-iteration ALS optimal per-32-element `F8_E4M3` scales + per-expert `F32 amax`) at **`15.65–16.02 dB` SQNR**.
- **Vision Tower (`model.visual.*`, 422 tensors, `0.610 GiB`):** Preserved **100% verbatim in BF16** (loaded on Rank 0 only; encoded `[T, 4608]` BF16 embeddings broadcast to Ranks 1–2 before prefill splice).
- **Attention & Embeddings (`12.44 GiB`):** Stored verbatim in BF16 on disk; optional online `--q8-attn` compresses `wq_du / wo_ud / gate_attn` to per-row symmetric INT8 (`46.22 dB` SQNR, saving `3.80 GiB/GPU`), and follower ranks skip loading `unembed.weight` (saving `1.73 GiB` on Ranks 1–2).
- **Transport:** Single-host PCIe P2P via dynamic `libnccl.so.2` (`--use-nccl`, NCCL 2.32.7) with CUDA Graphs ON.

## Verified Numbers (`x42`, 3× NVIDIA RTX PRO 6000 Blackwell Max-Q, 250 W cap, FreeBSD 16 + Linuxulator SM120a)

| Metric | Measured Result |
|---|---|
| Checkpoint on Disk | `238.68 GiB` (24 shards, `1,802` tensors incl. `422` BF16 vision tensors) |
| CUDA Kernel Unit Tests (`blackfold_inkling2_nf3_test`) | **PASS** — `NF3_G32` `rows=1/4/48`: `max_abs=0.00000`, `55.44–55.79 dB`; `Q8_ROW`: `46.22 dB` |
| VRAM Footprint (`256K` BF16 KV + Vision + `--q8-attn`) | Rank 0: **`96,870 / 97,887 MiB`** (`83.83 GiB` weights + `8.24 GiB` KV + `0.82 GiB` vision); Rank 1: **`94,258 MiB`**; Rank 2: **`94,776 MiB`** |
| **4-Cat Greedy Mean (No-Think, 192 tok)** | **`49.07 tok/s`** (`Code 49.4 / Math 49.0 / Prose 48.9 / Struct 49.0`, TTFT `106–112 ms`) — **2.54× faster** than 4× DGX Spark (`19.29 tok/s`) |
| **5-Problem QA** | **`5 / 5 PASS`** (`1591`, `Canberra`, `W`, `Yes`, `O(log n)`) |
| **Thinking-ON Reasoning Split** | **PASS** (`46.8 tok/s`, clean `reasoning_content` / `content` split -> `5 cents`) |
| **Vision (Synthetic 160×160 PNG)** | **PASS** (`238 ms` TTFT, `45.5 tok/s` — accurately identified centered yellow square over red/blue horizontal split) |
| **Vision (Real Benchmark Screenshot OCR)** | **PASS** (`1.73 s` TTFT, `45.7 tok/s` — exact table readout: `TensorFold 84.53`, `Basalt 148.68`, `HyperFlare 96.43`, winner `Basalt`) |
| **50%-Depth Needles (`ORION-*`)** | **`4 / 4 PASS`**: `16K` (`9.25 s`, `1,730 pf tok/s`, `43.9 dec`), `64K` (`38.95 s`, `1,643 pf`, `43.0 dec`), `128K` (`84.49 s`, `1,515 pf`, `39.3 dec`), **`200K`** (`144.79 s`, `1,381 pf`, `35.0 dec`) |

## Usage

```bash
# 1. Requantize official thinkingmachines/Inkling-2-Small shard-by-shard (keeps L0/L47 NVFP4 + BF16 Vision):
for i in $(seq -w 1 24); do
  ./blackfold-requant-inkling2-nf3 \
    --in  /path/to/Inkling-2-Small/model-000${i}-of-00024.safetensors \
    --out /data/models/Inkling-2-Small-NF3-BLACKFOLDX/model-000${i}-of-00024.safetensors \
    --keep-nvfp4 0,47
done

# 2. Launch EP=3 + BF16 Vision OpenAI-compatible router on :8210:
MODEL_DIR=/data/models/Inkling-2-Small-NF3-BLACKFOLDX MAX_CTX=262144 ./start.sh
```
