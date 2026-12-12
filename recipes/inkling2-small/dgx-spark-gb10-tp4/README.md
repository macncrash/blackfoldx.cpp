# Inkling-2-Small-BLACKFOLDX (4× DGX Spark / GB10 SM121, TP=4 / EP=4 over 200G RoCEv2)

Native C++/CUDA `blackfold.cpp` distributed engine for lossless `366 GiB` `thinkingmachines/Inkling-2-Small` (48 layers: 40 sliding `window=1024` + 8 global, `48 Q / 8 KV` heads, 384 routed experts — L0–39 NVFP4, L40–47 MXFP8) across a 4-node ConnectX-7 200 Gbps RoCEv2 full-mesh (`--tp-world 4`, also supports `--tp-world 2..8` when evenly dividing 48 Q / 8 KV / 384 E).

## Verified Numbers (`dgx5 + dgx6 + dgx7 + dgx8`, 4× GB10 SM121, `rocep1s0f1` 200G RoCEv2)

| Metric | Measured Result |
|---|---|
| Checkpoint | Lossless `thinkingmachines/Inkling-2-Small` (`366 GiB`, `93.38 GiB/node` sharded) |
| Context / KV Cache | `131,072` tested (`1.05 GiB/node` BF16 KV; `104–105 / 121 GiB` UMA used, `15–17 GiB/node` free — fits `1M` ctx in `8.4 GiB/node` KV) |
| 4-Cat Greedy Mean (No-Think, 256 tok) | **`19.29 tok/s`** (`Code 19.42 / Math 19.31 / Prose 19.13 / Struct 19.29`, TTFT `359–373 ms`, CUDA Graphs ON) |
| Thinking-ON Split | Clean `<think>` → `reasoning_content` / `content` split (`437`) |
| 50%-Depth Needle (`POLARIS-9412`) | `11.3K` tok: `21.16 s` (`534 pf tok/s`, **PASS**) · `45.1K` tok: `82.58 s` (`547 pf tok/s`, **PASS**) · `99.7K` tok: `181.88 s` (`548 pf tok/s`, **PASS**, zero prefill slowdown to 100K) |

## Usage (run on each rank node 0..3)

```bash
# Rank 0 (master, e.g. dgx5 = 10.100.1.5):
RANK=0 WORLD=4 MASTER_IP=10.100.1.5 MODEL_DIR=/mnt/nasmodels/Testing/thinkingmachines/Inkling-2-Small ./start.sh
# Ranks 1..3 (e.g. dgx6..dgx8):
RANK=1 WORLD=4 MASTER_IP=10.100.1.5 MODEL_DIR=/mnt/nasmodels/Testing/thinkingmachines/Inkling-2-Small ./start.sh
```
