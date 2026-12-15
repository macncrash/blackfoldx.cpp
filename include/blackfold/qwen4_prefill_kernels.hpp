// Host launch API for the Blackwell SM120a/SM121a high-throughput prefill, 2-pass lm_head,
// exact 0-TV sampled speculative verification, and FP8 E4M3 KV-cache QSA kernels
// (kernels/cuda/qwen4_prefill_mxf4.cu).
//
// Like qwen4_kernels.hpp, this header does not require the CUDA toolkit: all tensors are raw
// device pointers (BF16 as uint16_t bit patterns, FP8 E4M3 as uint8_t), streams are
// `bf::qwen4::Stream`, and every launcher returns the cudaError_t value as an int (0 == success,
// 1 == cudaErrorInvalidValue for rejected arguments).  All launchers are asynchronous on `stream`
// and stay 100% compatible with blackfold.cpp's row-major ModelOpt NVFP4 weight layout (no weight
// repacking or duplicate MoE sidecar required).
#pragma once

#include <cstddef>
#include <cstdint>

#include "blackfold/qwen4_kernels.hpp"

namespace bf::qwen4 {

// =============================================================================================
// 1. Native Blackwell SM120a/SM121a W4A4 NVFP4 Tensor-Core Kernels (mxf4nvf4.m16n8k64)
// =============================================================================================

// Returns true when the current CUDA device is SM 12.0+ (Blackwell mxf4nvf4 capable).
bool mxf4_device_is_sm120();

// Dynamic 2-level NVFP4 activation quantizer (K % 64 == 0):
//   x_bf16   [rows, K]     BF16 input activations
//   x_q4     [rows, K/8]   uint32_t (8 packed E2M1 nibbles per word, low nibble = even k)
//   x_s4     [rows, K/64]  uint32_t (4 packed ue4m3 bytes per K=64 tile, 16 elements/block)
//   x_tok_sc [rows]        FP32 per-row global scale
// Dequantized value: x[r, k] ≈ fp4(x_q4[r, k]) * e4m3(x_s4[r, k/16]) * x_tok_sc[r].
int launch_quant_bf16_to_nvfp4(const uint16_t* x_bf16, uint32_t* x_q4, uint32_t* x_s4, float* x_tok_sc, int rows,
                               int K, Stream stream);

// Pre-quantized native Blackwell SM120a/SM121a W4A4 NVFP4 GEMM:
//   y[rows, N] = dequant(x_q4, x_s4, x_tok_sc) · dequant(w)^T.
// Requires K % 64 == 0, NVFP4 weights with 16-byte aligned w.weight / x_q4 and 4-byte aligned
// w.scale / x_s4.  Never falls back to W4A16; returns cudaErrorNotSupported on pre-SM120 GPUs.
// y_bf16 and y_f32 are independently optional (at least one must be non-null).
int launch_gemm_nvfp4_mxf4_prequant(const uint32_t* x_q4, const uint32_t* x_s4, const float* x_tok_sc, const Weight& w,
                                    uint16_t* y_bf16, float* y_f32, int rows, int N, int K, Stream stream);

// Dense L2-tiled W4A4 NVFP4 prefill GEMM: y[rows, N] = x_bf16[rows, K] · W[N, K]^T.
// Uses native Blackwell mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 directly on ModelOpt
// row-major NVFP4 weights (w.weight [N, K/2], w.scale [N, K/16], w.global_scale).
// Falls back to launch_gemv for rows < 16, non-NVFP4 weights, K % 64 != 0, unaligned workspace/weights,
// or pre-SM120 GPUs.  y_bf16 is required on the launch_gemv fallback path (may be null when y_f32 is
// provided on the native SM120 path); y_f32 is optional (may be null).
size_t gemm_nvfp4_mxf4_workspace_bytes(int rows, int K);
int launch_gemm_nvfp4_mxf4(const uint16_t* x_bf16, const Weight& w, uint16_t* y_bf16, float* y_f32, void* workspace,
                           int rows, int N, int K, Stream stream);

// Grouped unique-expert W4A4 NVFP4 MoE prefill:
//   Stage-1 Gate+Up -> SwiGLU (parallel BK=128 across inter/64 CTAs -> dynamic per-slot 2-level
//   NVFP4 quantization, or fused single-CTA Stage-1 for inter <= 128 at large P >= 8192) ->
//   Stage-2 Down -> coalesced FP32 weighted accumulate + optional shared expert.
// Operates directly on ExpertTable (row-major ModelOpt NVFP4, zero repacking; workspace and expert
// weight pointers must be 16-byte aligned and scale pointers 4-byte aligned).
// Falls back to launch_moe_nvfp4_forward when rows < 16, hidden % 64 != 0, inter % 64 != 0,
// unaligned workspace, or on pre-SM120 GPUs (workspace sizing covers both paths).
size_t moe_prefill_mxf4_workspace_bytes(int rows, int hidden, int inter, int shared_inter, int top_k,
                                        int num_experts = 256);

// Pre-quantized grouped unique-expert W4A4 NVFP4 MoE prefill: reuses caller-supplied
// (x_q4, x_s4, x_tok_sc) for routed Stage-1 AND NVFP4 shared_gate / shared_up without redundant
// activation quantization.  x_bf16 is required when a shared expert is present (for
// shared_expert_gate and any non-NVFP4 shared weights), and may be nullptr otherwise.
// Never falls back to W4A16; returns cudaErrorNotSupported on pre-SM120 GPUs.
int launch_moe_nvfp4_prefill_mxf4_prequant(const uint32_t* x_q4, const uint32_t* x_s4, const float* x_tok_sc,
                                           const uint16_t* x_bf16, const int32_t* picks, const uint16_t* weights,
                                           const ExpertTable& experts, const Weight& shared_gate,
                                           const Weight& shared_up, const Weight& shared_down,
                                           const Weight& shared_expert_gate, uint16_t* out, void* workspace, int rows,
                                           int hidden, int inter, int shared_inter, int top_k, Stream stream);

int launch_moe_nvfp4_prefill_mxf4(const uint16_t* x, const int32_t* picks, const uint16_t* weights,
                                  const ExpertTable& experts, const Weight& shared_gate, const Weight& shared_up,
                                  const Weight& shared_down, const Weight& shared_expert_gate, uint16_t* out,
                                  void* workspace, int rows, int hidden, int inter, int shared_inter, int top_k,
                                  Stream stream);

// Fast row-parallel prefill linear for tiny output width (n <= 32, rows >= 32), e.g.,
// hc.inject (N=4, K=256), shared_expert_gate (N=1, K=2048), and gdn.in_a/in_b (N=32, K=2048).
// Caches K-tiles of W in shared memory once per CTA across 8-16 rows with full SM saturation.
// Supports BF16, W8A16, MXFP8 (k % 32 == 0), and NVFP4 (k % 16 == 0) weights using lane-strided
// FP32 accumulation (high-accuracy approximation, not bit-identical to launch_gemv).
// For n <= 32, y and y_f32 are independently optional (at least one must be non-null; y_f32-only
// calls run the tiny-linear kernel directly for any rows >= 1).  Falls back to launch_gemv when
// n > 32, or when rows < 32 and y is non-null (launch_gemv requires non-null y).
int launch_prefill_tiny_linear(const Weight& w, const uint16_t* x, uint16_t* y, int rows, int n, int k, Stream stream,
                               float* y_f32 = nullptr);

// =============================================================================================
// 2. Tensor-Core Chunk-64 WY GDN Prefill (L2-resident FP16 MMA with dynamic per-row FP32 scales)
// =============================================================================================
// Drop-in accelerated counterpart to launch_gdn_prefill: exact FP32 conv1d+SiLU+L2 norm, FP32
// forward substitution (with exact FP32 K RHS), and FP32 state recurrence, evaluating the 6 chunk
// GEMMs (K*K^T, Q*K^T, W*H^T, Q*H^T, P*V_eff, V_eff^T*K_end) via mma.sync.aligned.m16n8k16.row.col
// .f32.f16 with dynamic per-row FP32 scaling.  Because the 6 chunk GEMM operands are rounded to
// scaled FP16, results are high-accuracy approximations (typically cosine > 0.999 vs exact serial
// launch_gdn_step) rather than bit-identical.
// Macro-batched in L2-adaptive waves (512 tokens / 8 chunks on 24 MiB L2 GB10; 1024 tokens /
// 16 chunks on 48-79 MiB L2; 2048 tokens / 32 chunks on >= 80 MiB L2 like RTX PRO 6000's 128 MiB
// L2, saturating all 188 SMs with 4x fewer macro-wave barriers while staying L2-resident).
size_t gdn_prefill_tc_workspace_bytes(int rows, int num_k_heads, int num_v_heads);
int launch_gdn_prefill_tc(const uint16_t* qkv, const uint16_t* z, const uint16_t* b, const uint16_t* a,
                          uint16_t* conv_tail, const void* conv_w, const float* a_log, const float* dt_bias,
                          const void* norm_w, float eps, float* state, uint16_t* out, void* workspace, int rows,
                          int num_k_heads, int num_v_heads, int gate_sigmoid, int flags, Stream stream);

// =============================================================================================
// 3. Fast 2-Pass Sign-Sketch lm_head (1-bit weights x full-precision activations -> exact Pass 2)
// =============================================================================================
// Device-resident 1-bit sign sketch of lm_head:
//   bits      [vocab, hidden / 32] uint32_t (bit b of word w is 1 iff lm_head[v, 32*w + b] >= 0)
//   row_norms [vocab]              FP32 L1-mean scale (mean_d |lm_head[v, d]|)
struct LmHeadSignSketch {
  uint32_t* bits = nullptr;
  float* row_norms = nullptr;
  int vocab = 0;
  int hidden = 0;
};

// Quantizes a BF16 / MXFP8 / NVFP4 / W8A16 lm_head [vocab, hidden] (hidden % 32 == 0) into `out`.
// Caller allocates out.bits (vocab * (hidden/32) * 4 bytes) and out.row_norms (vocab * 4 bytes);
// out.vocab and out.hidden are populated on success.
int launch_quantize_lm_1bit(const Weight& lm_head, LmHeadSignSketch& out, int vocab, int hidden, Stream stream);

size_t lm_head_2pass_workspace_bytes(int rows, int vocab, int top_k_cands = 512);

// Pass 1 scores all `vocab` rows via 1-bit sign weights x exact activations (4-bit nibble LUT in
// SMEM, ~64 MB weight read for 248320x2048) and radix-selects the top `top_cands` sketch candidates
// per row.  Pass 2 evaluates ONLY those `top_cands` candidates against `exact_lm_head` and sorts
// them descending (exact over the top-`top_cands` candidate set; approximate globally on flat
// distributions — recommend `top_cands = 512` for `out_top_m <= 64` and keep opt-in).
//   out_top_ids / out_top_logits: [rows, out_top_m] (stride is ALWAYS `out_top_m`; either may be
//     null).  When min(top_cands, vocab) < out_top_m, unused tail slots are filled with id = -1
//     and logit = -INFINITY.
//   out_argmax: optional [rows] int32 ranked over the `top_cands` exact candidates using BF16-
//     rounded logit keys with lowest-id tie-break to match launch_argmax_bf16 semantics.
int launch_lm_head_2pass(const uint16_t* x, const Weight& exact_lm_head, const LmHeadSignSketch& sketch,
                         int32_t* out_top_ids, float* out_top_logits, int32_t* out_argmax, void* workspace, int rows,
                         int vocab, int hidden, int top_cands, Stream stream, int out_top_m = 32);

// =============================================================================================
// 3B. Certified Rank-32 PCA lm_head (0.0000 ΔNLL via Cauchy-Schwarz Bound + Predicated Fallback)
// =============================================================================================
// Device-resident online Rank-32 PCA factorization of exact_lm_head [vocab, hidden] built on CPU
// at load time (no offline calibration files):
//   u_f16   [vocab, 32]      FP16 projections (~15.8 MiB for V=248320, L2-resident on RTX PRO 6000)
//   v_basis [32, hidden]     FP32 orthonormal right singular basis (~256 KiB)
//   r_norm  [vocab]          FP32 exact orthogonal residual L2 norms (~993 KiB)
//   eps_u   float            max_v ||U_f16[v] - U_exact[v]||_2
struct LmHeadPca32 {
  const uint16_t* u_f16 = nullptr;
  const float* v_basis = nullptr;
  const float* r_norm = nullptr;
  float eps_u = 0.0f;
  int vocab = 0;
  int hidden = 0;
};

size_t lm_head_pca32_workspace_bytes(int rows, int vocab, int top_k_cands = 512);

// Computes exact Cauchy-Schwarz upper bounds across all `vocab` rows reading only ~16.8 MiB,
// evaluates exact_lm_head on ONLY the top `top_cands` candidates, certifies exactness on GPU,
// and runs a zero-sync CUDA-Graph-safe predicated exact full-vocab fallback for any uncertified
// row — guaranteeing 0.0000 ΔNLL bit-exact argmax (when !need_topm) and exact top-M (when
// need_topm).
int launch_lm_head_pca32(const uint16_t* x, const Weight& exact_lm_head, const LmHeadPca32& pca,
                         int32_t* out_top_ids, float* out_top_logits, int32_t* out_argmax, void* workspace, int rows,
                         int vocab, int hidden, int top_cands, Stream stream, int out_top_m = 32,
                         bool need_topm = false);

// =============================================================================================
// 4. Exact 0-TV Dirac Sampled Speculative Verification (Leviathan / Chen Rejection Sampling)
// =============================================================================================
struct SamplingConfig {
  float temperature = 0.0f;       // <= 0: exact deterministic greedy verification
  float top_p = 1.0f;             // (0, 1): nucleus truncation after top_k
  int top_k = 0;                  // > 0: keep top_k candidates before softmax
  float presence_penalty = 0.0f;  // if != 0, subtracted from logits of tokens in seen_bitmap or draft_tokens[1..pos]
  uint64_t seed = 0;              // Philox4x32-10 key
  uint64_t step_idx = 0;          // Philox4x32-10 step counter
};

// Verifies a speculative block of `block_size` tokens (draft_tokens[0] = anchor,
// draft_tokens[1..block_size-1] = drafts) against target top-M distributions
// (target_top_ids / target_top_logits: [block_size, top_m], top_m <= 2048).
// Strictly implements exact Dirac point-mass q(d) = 1.0 0-TV verification (exact for Dual-SAM
// and other deterministic drafters):
//   draft_probs:     reserved; MUST be nullptr (any non-null value returns cudaErrorInvalidValue).
//   out_spec:        [1 + block_size] int32: out_spec[0] = accepted_count in [1, block_size],
//                    out_spec[1..accepted_count] = emitted tokens (accepted drafts + correction/bonus).
//   out_next_anchor: optional [1] int32 receiving out_spec[accepted_count] (the bonus/correction token).
//   seen_bitmap:     optional device uint8_t[vocab_size] marking previously generated tokens (non-zero
//                    entries receive -cfg.presence_penalty, combined with newly accepted in-block drafts
//                    draft_tokens[1..pos] so block_size=1 and block_size=B are 100% 0-TV identical).
//   vocab_size:      length of seen_bitmap (must be > 0 when seen_bitmap != nullptr).
int launch_spec_verify_sampled(const int32_t* target_top_ids, const float* target_top_logits, int top_m,
                               const int32_t* draft_tokens, const float* draft_probs, int block_size,
                               const SamplingConfig& cfg, int32_t* out_spec, Stream stream,
                               int32_t* out_next_anchor = nullptr, const uint8_t* seen_bitmap = nullptr,
                               int vocab_size = 0);

// =============================================================================================
// 5. FP8 E4M3 KV-Cache QSA Kernels (halves KV VRAM with per-token-head FP32 outlier scales)
// =============================================================================================
// Identical semantics to launch_qsa_step / launch_qsa_decode_devpos / launch_qsa_verify_devpos,
// storing k_cache / v_cache as uint8_t FP8 E4M3 [kv_heads, max_ctx, head_dim] with per-token-head
// FP32 scales k_scale / v_scale [kv_heads, max_ctx] (scale = max(amax / 448, 1e-12)).
// Workspace size is identical to qsa_workspace_bytes(rows, max_ctx, cfg).
int launch_qsa_step_fp8(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new, const uint16_t* index_qk,
                        const uint16_t* q_norm_w, const uint16_t* k_norm_w, const uint16_t* idx_q_norm_w,
                        const uint16_t* idx_k_norm_w, uint8_t* k_cache, uint8_t* v_cache, float* k_scale,
                        float* v_scale, uint16_t* idx_k_cache, uint16_t* out, int32_t* sel_tok_out,
                        int32_t* sel_cnt_out, void* workspace, int rows, int pos0, int max_ctx, const QsaConfig& cfg,
                        Stream stream, const int32_t* mrope_pos = nullptr, const int32_t* d_rope_delta = nullptr);

int launch_qsa_decode_devpos_fp8(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                                 const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                                 const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint8_t* k_cache,
                                 uint8_t* v_cache, float* k_scale, float* v_scale, uint16_t* idx_k_cache,
                                 uint16_t* out, void* workspace, const int32_t* d_pos, int max_ctx,
                                 const QsaConfig& cfg, Stream stream, const int32_t* d_rope_delta = nullptr);

int launch_qsa_verify_devpos_fp8(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                                 const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                                 const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint8_t* k_cache,
                                 uint8_t* v_cache, float* k_scale, float* v_scale, uint16_t* idx_k_cache,
                                 uint16_t* out, void* workspace, const int32_t* d_pos, int rows, int max_ctx,
                                 const QsaConfig& cfg, Stream stream, const int32_t* d_rope_delta = nullptr);

// Multi-slot batched FP8 E4M3 KV decode: slot r attends to its own FP8 KV caches + scales +
// idx_k_caches at position d_positions[r].  When active_max_pos >= 0, trims the sparse indexer
// score grid to [0..active_max_pos] (and skips scoring completely when active_max_pos + 1 <= budget),
// eliminating empty-CTA overhead for short/medium sequences inside a 1M-context engine.
int launch_qsa_decode_batched_fp8(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                                  const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                                  const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w,
                                  uint8_t* const* k_caches, uint8_t* const* v_caches, float* const* k_scales,
                                  float* const* v_scales, uint16_t* const* idx_k_caches, uint16_t* out,
                                  void* workspace, const int32_t* d_positions, int batch, int max_ctx,
                                  const QsaConfig& cfg, Stream stream, int active_max_pos = -1);

}  // namespace bf::qwen4
