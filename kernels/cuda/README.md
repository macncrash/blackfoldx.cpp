# Blackwell CUDA Kernels (`sm_120a` / `sm_121a`)

Compiled exclusively as AOT SASS fatbins (`CMAKE_CUDA_ARCHITECTURES="120a;121a"`) with `--use_fast_math=false` to preserve Qwen4-35B-A3B bit-exactness across `M=1` and `M=W` verify passes.

## Kernel Port & Implementation Checklist

- [x] `blackwell_probe.cu` — M0 SM120a/SM121a compile & device probe gate.
- [ ] `nvfp4_experts.cu` — Fork SM121 register-ring NVFP4 W4A16 MoE from `tensorfold.cpp/zig/kernels/cuda/nvfp4_experts.cu`, add unique-expert grouped verify (`M ∈ [1..W]`).
- [ ] `w8a16_ring_gemv.cu` — Fresh multi-row W8A16 INT8 ring GEMV for dense GDN/QSA projections, 80 HC mixers, shared expert, and LM head (bit-exact `M=W == M=1`).
- [ ] `qwen4_gdn.cu` — Fork FP32 recurrence + add replay-rollback kernel (eliminates `W × 63 MB` snapshots/round) + M4 chunked WY prefill (`chunk=64`).
- [ ] `qwen4_hc.cu` — Fork 4-stream HC (`tf_exp` / `round_mid`) + fuse pre-mix + RMSNorm + MoE router.
- [ ] `qwen4_ple.cu` — Fork PLE gate & dilated conv + zero-copy `cudaHostRegister(ReadOnly)` gather on GB10 / VRAM resident on RTX PRO 6000.
- [ ] `qwen4_qsa.cu` — Fork indexed sparse attention (`flashnext_qsa_tile.cuh`) + INT8 KV + FP8 indexer.
- [ ] `dflash2_loop.cu` — Full-round CUDA Graph conditional `WHILE` loop + PDL (`griddepcontrol`) weight-prefetch prologues + mapped pinned token ring.
