// Host launch API for Flash-QSA Tensor-Core Prefill kernels (kernels/cuda/qwen4_qsa_tc.cu).
//
// High-throughput BF16 Tensor-Core prefill counterpart to launch_qsa_step (BF16 KV) and
// launch_qsa_step_fp8 (FP8 E4M3 KV + per-token-head FP32 scales) using Blackwell / Ampere+
// BF16 Tensor Cores (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32):
//   1. Exact bit-identical Q/K/indexer RMSNorm + partial RoPE (including 3D mRoPE & d_rope_delta)
//      + KV / idx_k cache append.
//   2. Sparse Union-16 Block Indexer (only when cfg.budget > 0 && pos0 + rows > cfg.budget):
//      mean-pools C-token indexer blocks (BF16), scores 16-row query groups against 32-block tiles
//      on BF16 Tensor Cores, takes the causal max-union across each 16-row group, and runs exact
//      4-pass radix select (always retaining all local causal tail blocks for the group).
//      NOTE: Sparse mode intentionally uses ALDRISE-style Union-16 group block selection (anchored
//      to the chunk's 16-row grid) rather than independent per-token selection, so sparse outputs
//      are a high-throughput prefill approximation rather than per-token bit-identical to
//      launch_qsa_step / decode, and depend on chunk alignment when sparse.  Dense mode
//      (cfg.budget == 0 || pos0 + rows <= cfg.budget) uses exact per-row causal masking.
//   3. FlashAttention-2 Split-D BF16 Tensor-Core Attention (BQ = 16, BKV = 32, 4 warps x 64 dims):
//      online FP32 softmax (with BF16-matched P normalization in BF16 KV mode) + exact per-row
//      causal masking + sigmoid output gate, with zero [rows, H, max_attend] probs materialization
//      in global memory.
//
// Zero CUDA toolkit dependency for host .cpp callers: tensors are raw device pointers, streams are
// `bf::qwen4::Stream` (ABI-identical to cudaStream_t), and launchers return cudaError_t as int
// (0 == cudaSuccess).  Falls back to launch_qsa_step / launch_qsa_step_fp8 if head_dim > 256,
// head_dim % 16 != 0, or (sparse && index_head_dim % 16 != 0).
#pragma once

#include <cstddef>
#include <cstdint>

#include "blackfold/qwen4_kernels.hpp"

namespace bf::qwen4 {

// Required device workspace bytes for launch_qsa_prefill_tc / launch_qsa_prefill_tc_fp8.
// Monotonically non-decreasing in `rows` and `max_ctx` so a workspace sized for max_rows can be
// reused for any smaller chunk 1 <= rows <= max_rows.
size_t qsa_prefill_tc_workspace_bytes(int rows, int max_ctx, const QsaConfig& cfg);

// Flash-QSA BF16 Tensor-Core prefill with BF16 KV cache.
//   q_gate       [rows, heads, 2 * head_dim]             BF16
//   k_new, v_new [rows, kv_heads, head_dim]              BF16
//   index_qk     [rows, (index_heads + 1) * idx_dim]     BF16 (may be null when cfg.budget == 0)
//   k_cache, v_cache [kv_heads, max_ctx, head_dim]       BF16 (appended at pos0 .. pos0 + rows - 1)
//   idx_k_cache  [max_ctx, index_head_dim]               BF16 (appended when cfg.budget > 0)
//   out          [rows, heads, head_dim]                 BF16
//   mrope_pos    optional [rows, 3] int32 (t, h, w) for 3D mRoPE
//   d_rope_delta optional device scalar int32 added to pos for post-image RoPE
int launch_qsa_prefill_tc(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                          const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                          const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint16_t* k_cache,
                          uint16_t* v_cache, uint16_t* idx_k_cache, uint16_t* out, void* workspace, int rows,
                          int pos0, int max_ctx, const QsaConfig& cfg, Stream stream,
                          const int32_t* mrope_pos = nullptr, const int32_t* d_rope_delta = nullptr);

// Flash-QSA BF16 Tensor-Core prefill with FP8 E4M3 KV cache + per-token-head FP32 scales.
//   k_cache_fp8, v_cache_fp8 [kv_heads, max_ctx, head_dim] uint8_t (OCP E4M3)
//   k_scale, v_scale         [kv_heads, max_ctx]           FP32 (max(amax / 448, 1e-12))
// All other buffers and semantics are identical to launch_qsa_prefill_tc.
int launch_qsa_prefill_tc_fp8(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                              const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                              const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint8_t* k_cache_fp8,
                              uint8_t* v_cache_fp8, float* k_scale, float* v_scale, uint16_t* idx_k_cache,
                              uint16_t* out, void* workspace, int rows, int pos0, int max_ctx,
                              const QsaConfig& cfg, Stream stream, const int32_t* mrope_pos = nullptr,
                              const int32_t* d_rope_delta = nullptr);

}  // namespace bf::qwen4
