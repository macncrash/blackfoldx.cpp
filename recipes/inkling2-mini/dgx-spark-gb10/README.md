# Inkling-2-Mini-BLACKFOLDX (1× DGX Spark / ASUS GX10 GB10 SM121, 1M Context)

Native C++/CUDA `blackfold.cpp` engine for lossless `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`: 24 physical layers → 48-visit looped core, NVFP4/MXFP8 experts) on a single 128 GiB GB10 unified-memory node with full **1,048,576-token (1M) KV cache** and CUDA Graphs enabled.

## Verified Numbers (`dgx9`, ASUS GX10 GB10 SM121)

| Metric | Measured Result |
|---|---|
| Checkpoint | `thinkingmachines/Inkling-2-Mini` (`17.6 GiB` weights) |
| Context / KV Cache | **`1,048,576` tokens (1M)** (`32.5 GiB` BF16 KV, `60 / 121 GiB` UMA used, `60 GiB` free) |
| Cold Load | `68 s` |
| 4-Cat Greedy Mean (No-Think, 256 tok) | **`28.64 tok/s`** (`Code 28.80 / Math 28.50 / Prose 28.56 / Struct 28.72`, TTFT `247–255 ms`) — **98.2%** of GB10 `29.17 tok/s` LPDDR5X ceiling |
| 5-Problem QA | **`5/5 PASS`** |
| Thinking-ON Split | Clean `<think>` → `reasoning_content` / `content` split |
| Cold Prefill + 50%-Depth Needle (`HELIOS-7319`) | `11.4K` tok: `1,300 pf tok/s` **PASS** · `45.2K` tok: `31.53 s` (`1,433 pf tok/s`) **PASS** |

## Usage

```bash
MODEL_DIR=/home/user1/models/Inkling-2-Mini ./start.sh
```
