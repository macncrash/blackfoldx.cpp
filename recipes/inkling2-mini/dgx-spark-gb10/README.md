# Inkling-2-Mini-BLACKFOLDX (1× DGX Spark / ASUS GX10 GB10 SM121, 1M Context + DSpark)

Native C++/CUDA `blackfold.cpp` engine for lossless `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`: 24 physical layers → 48-visit looped core, NVFP4/MXFP8 experts) + `mtp.safetensors` **DSpark MTP speculative drafter** (3-layer BF16 DFlare + Q4 group-32 draft unembed + SM121 cuBLAS Tensor-Core verify/prefill + CUDA Graphs) on a single 128 GiB GB10 unified-memory node with full **1,048,576-token (1M) KV cache**.

## Verified Numbers (`dgx9`, ASUS GX10 GB10 SM121)

| Metric | Base (`--no-dspark`) | With `mtp.safetensors` DSpark (`--draft-block 5`) |
|---|---|---|
| Checkpoint | `thinkingmachines/Inkling-2-Mini` (`17.6 GiB`) | `+ mtp.safetensors` (`0.61 GiB` + `0.25 GiB` Q4 draft head) |
| Context / KV Cache | `1,048,576` (1M) (`60 / 121 GiB` UMA) | **`1,048,576` (1M)** (`66 / 121 GiB` UMA, `55 GiB` free) |
| 4-Cat Greedy Mean (256 tok) | `28.64 tok/s` (`28.8 / 28.5 / 28.6 / 28.7`) | **`40.69 tok/s` (`+42%`)** (`Struct 59.20 / Math 50.13 / Code 30.70 / Prose 22.73`) |
| TTFT (Short) | `247–255 ms` | **`145–153 ms` (`-40%`)** |
| 5-Problem QA / Thinking-ON | `5/5 PASS` · Clean split | **`5/5 PASS` · Clean split** (100% bit-exact greedy) |
| 11.3K Cold Prefill + Needle (`HELIOS-7319`) | `8.74 s` (`1,300 pf tok/s`), `17.8 dec`, PASS | **`5.50 s` (`2,055 pf tok/s`, `+58%`), `49.16 dec` (`2.76×`), PASS** |
| 45.1K Cold Prefill + Needle (`HELIOS-7319`) | `31.53 s` (`1,433 pf tok/s`), `23.4 dec`, PASS | **`21.77 s` (`2,074 pf tok/s`, `+45%`), `43.45 dec` (`1.86×`), PASS** |

## Usage

```bash
MODEL_DIR=/home/user1/models/Inkling-2-Mini DRAFT_BLOCK=5 ./start.sh
```
