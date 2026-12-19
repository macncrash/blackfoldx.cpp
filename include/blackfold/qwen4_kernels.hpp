// Host launch API for the Qwen4-35B-A3B Blackwell kernels (kernels/cuda/qwen4_*.cu).
//
// The header does not need the CUDA toolkit: tensors are raw device pointers (BF16 as uint16_t
// bit patterns), streams are `bf::qwen4::Stream` (ABI-identical to cudaStream_t), and every
// launcher returns the cudaError_t value as an int (0 == cudaSuccess, 1 == cudaErrorInvalidValue
// for rejected arguments).  All launchers are asynchronous on the given stream.
//
// Conventions shared by every kernel:
//   * "rows" is the number of tokens in the step (1 for decode, W for a verify window).  Each
//     row's arithmetic is independent of `rows`, so a W-row launch is bit-identical to W
//     one-row launches.
//   * Activations are BF16 unless stated; reductions run in FP32 in a fixed order.
//   * Weight matrices are row-major [N, K] (PyTorch Linear layout).
#pragma once

#include <cstddef>
#include <cstdint>

struct CUstream_st;

namespace bf::qwen4 {

using Stream = CUstream_st*;  // == cudaStream_t

enum class WeightFormat : int {
  BF16 = 0,   // weight: BF16 [N, K]
  MXFP8 = 1,  // weight: E4M3 [N, K], scale: UE8M0 [N, K/32] (OCP MX, group 32)
  NVFP4 = 2,  // weight: U8 [N, K/2] (low nibble = even k), scale: E4M3 [N, K/16], global_scale (weight_scale_2)
  W8A16 = 3,  // weight: I8 [N, K] (per-row symmetric), row_scale: FP32 [N]; w[n, k] = q[n, k] * row_scale[n]
};

// One quantized (or BF16) linear weight.
struct Weight {
  WeightFormat format = WeightFormat::BF16;
  const void* weight = nullptr;
  const uint8_t* scale = nullptr;  // MXFP8 / NVFP4 only
  float global_scale = 1.0f;       // NVFP4 only
  const float* row_scale = nullptr;  // W8A16 only
};

// ---------------------------------------------------------------------------------------------
// GEMV / skinny GEMM:  y[rows, N] = x[rows, K] · W[N, K]^T
//   One warp per output column (grid-stride over columns); up to 8 activation rows share each
//   128-bit weight load, and the activation rows are staged in shared memory once per CTA when
//   they fit.  y is BF16 (round-to-nearest-even of the FP32 sum); y_f32 (optional, may be null)
//   receives the FP32 sum.  Every lane owns a fixed set of 16-byte weight chunks and accumulates
//   them in increasing k, so the result for a row does not depend on `rows` (batch invariance).
// ---------------------------------------------------------------------------------------------
int launch_gemv_bf16(const uint16_t* x, const uint16_t* w, uint16_t* y, float* y_f32, int rows, int n, int k,
                     Stream stream);
// k % 32 == 0.
int launch_gemv_mxfp8(const uint16_t* x, const uint8_t* w, const uint8_t* scale, uint16_t* y, float* y_f32,
                      int rows, int n, int k, Stream stream);
// k % 16 == 0.
int launch_gemv_nvfp4(const uint16_t* x, const uint8_t* w, const uint8_t* scale, float global_scale, uint16_t* y,
                      float* y_f32, int rows, int n, int k, Stream stream);
// Per-row symmetric INT8 weights with an FP32 row scale: y = row_scale[n] * sum_k x[k] * q[n, k].
int launch_gemv_w8a16(const uint16_t* x, const int8_t* w, const float* row_scale, uint16_t* y, float* y_f32,
                      int rows, int n, int k, Stream stream);
// Dispatch on w.format.
int launch_gemv(const Weight& w, const uint16_t* x, uint16_t* y, float* y_f32, int rows, int n, int k,
                Stream stream);

// Descriptor for one output of launch_gemv_multi (shared input x [rows, k]).
struct MultiGemvOutput {
  const Weight* w = nullptr;
  uint16_t* y = nullptr;
  int n = 0;
};

// Fused multi-output GEMV sharing input `x [rows, k]` across up to 4 projections.
// Groups outputs sharing the same WeightFormat into a single tensor-core launch when aligned
// (zero weight repacking, zero extra VRAM, eliminates tiny-N wave-tail stalls and launch overhead);
// falls back transparently to individual launch_gemv calls otherwise.
int launch_gemv_multi(const uint16_t* x, const MultiGemvOutput* outs, int count, int rows, int k,
                      Stream stream);

// Online BF16 -> W8A16 compression (lm_head, HC mixers, shared experts, routers), deterministic:
//   row_scale[n] = max_k |w[n, k]| / 127  (1 when the row is all zero)
//   q[n, k]      = clamp(rint(w[n, k] / row_scale[n]), -127, 127)
// w [n, k] BF16 -> q [n, k] I8, row_scale [n] FP32.
int launch_quantize_w8a16(const uint16_t* w, int8_t* q, float* row_scale, int n, int k, Stream stream);

// Programmatic dependent launch (Blackwell / Hopper griddepcontrol).  When enabled (the default on
// sm_90+ unless the environment sets BLACKFOLD_PDL=0) the GEMV / MoE launchers attach
// cudaLaunchAttributeProgrammaticStreamSerialization so they can prefetch weights while the
// previous kernel drains; they wait for it (griddepcontrol.wait) before touching activations or
// writing outputs, so results are identical either way.  Valid inside CUDA Graph capture.
void set_pdl_enabled(bool enabled);
bool pdl_enabled();

// ---------------------------------------------------------------------------------------------
// Embedding: out[r, s, :] = table[token[r], :] for s < streams (HC initial state [rows, 4, hidden]).
// Out-of-range token ids produce zeros.
// ---------------------------------------------------------------------------------------------
int launch_embed_lookup(const int32_t* tokens, const uint16_t* table, uint16_t* out, int rows, int hidden,
                        int streams, int vocab, Stream stream);

// ---------------------------------------------------------------------------------------------
// Hyper-connections (4-stream residual).
// ---------------------------------------------------------------------------------------------
// RMSNorm over `width` per row (width = 8192 for the flattened HC state, 2048 for a stream).
//   centered != 0:  y = bf16(x * rinv * (1 + w))        (Qwen3-Next / Qwen4 zero-centred weights)
//   centered == 0:  y = bf16(bf16(x * rinv) * w)        (classic weights)
//   w may be null (no affine).  rinv = 1 / sqrt(mean(x^2) + eps).
int launch_hc_norm(const uint16_t* x, const uint16_t* w, uint16_t* y, int rows, int width, float eps, int centered,
                   Stream stream);

// Per-stream HC RMSNorm (Flash Next / Qwen4 exact): normalizes each stream s in [0, streams)
// independently over `hidden` using w[s*hidden + d] (centered: 1 + w[s*hidden + d]).
int launch_hc_norm_streams(const uint16_t* x, const uint16_t* w, uint16_t* y, int rows, int hidden, int streams,
                           float eps, int centered, Stream stream);

// Mixer-logit activation (TensorFold tf_hc_activation), elementwise on `count` values:
//   d = bf16(x / streams);  injection ? bf16(2 * bf16(sigmoid(d))) : bf16(silu(d)).
int launch_hc_act(const uint16_t* x, uint16_t* y, long long count, int streams, int injection, Stream stream);

// Pre-mix: out[r, d] = bf16( sum_s coef[r, s] * h[r, s, d] )   (FP32 fma chain in stream order).
int launch_hc_mix(const uint16_t* h, const uint16_t* coef, uint16_t* out, int rows, int hidden, int streams,
                  Stream stream);

// Qwen4 / Flash Next exact gated pre-mix (fn_hc_mix_h):
//   up [rows, streams*hidden], normed [rows, streams*hidden] -> out [rows, hidden]
//   out[r, d] = bf16( (sum_s bf16(bf16(sigmoid(up[r, s, d])) * normed[r, s, d])) / streams )
int launch_hc_mix_gated(const uint16_t* normed, const uint16_t* up, uint16_t* out, int rows, int hidden, int streams,
                        Stream stream);

// Returns true when launch_hc_up_mix_gated can execute the fused tensor-core path for (hc_up, lr).
bool can_hc_up_mix_gated(const Weight& hc_up, int lr);

// Fused HC up-projection + gated stream pre-mix:
//   up[r, s, d] = bf16( dot(hc_up[s*hidden + d, :], hc_low[r, :]) )   (kept in registers!)
//   out[r, d]   = bf16( (sum_s bf16(bf16(sigmoid(up[r, s, d])) * normed[r, s, d])) / streams )
// Eliminates writing/reading the [rows, streams*hidden] intermediate buffer and fuses both
// launches into one batch-invariant tensor-core kernel.
int launch_hc_up_mix_gated(const Weight& hc_up, const uint16_t* hc_low, const uint16_t* normed, uint16_t* out,
                           int rows, int hidden, int streams, int lr, Stream stream);

// Write-back / injection (TensorFold tf_hc_branch), in place allowed (h_out == h):
//   round_mid ? bf16(h + bf16(branch * inject)) : bf16(fma(branch, inject, h))
//   h, h_out: [rows, streams, hidden]; branch: [rows, hidden]; inject: [rows, streams].
int launch_hc_writeback(const uint16_t* h, const uint16_t* branch, const uint16_t* inject, uint16_t* h_out,
                        int rows, int hidden, int streams, int round_mid, Stream stream);

// ---------------------------------------------------------------------------------------------
// Gated DeltaNet (linear attention) step — port of TensorFold qwen4_gdn_chain.
//   key_dim = value_dim = 128, conv kernel = 4 (fixed); num_k_heads | num_v_heads.
//   qkv     [rows, C]  C = 2*NK*128 + NV*128 (8192): conv1d input (q | k | v channels)
//   z       [rows, NV*128] output-gate projection
//   b, a    [rows, NV] beta / decay projections (in_proj_b, in_proj_a)
//   conv_tail [3, C] previous conv inputs (BF16), advanced in place by `rows`
//   conv_w  [C, 4]   BF16 (flags bit0: FP32)
//   a_log, dt_bias [NV] FP32
//   norm_w  [128]    BF16 (flags bit1: FP32)
//   state   [NV, 128(v), 128(k)] FP32, updated in place to the state after the last row
//   state_hist (optional) [rows, NV, 128, 128]: the state after each row (verify rollback)
//   out     [rows, NV*128] BF16
//   gate_sigmoid: 1 = sigmoid output gate (Qwen4), 0 = SiLU.
//   flags bit2: skip the BF16 rounding of the normed*weight product; bit3: round conv sum to BF16.
// ---------------------------------------------------------------------------------------------
int launch_gdn_step(const uint16_t* qkv, const uint16_t* z, const uint16_t* b, const uint16_t* a,
                    uint16_t* conv_tail, const void* conv_w, const float* a_log, const float* dt_bias,
                    const void* norm_w, float eps, float* state, float* state_hist, uint16_t* out, int rows,
                    int num_k_heads, int num_v_heads, int gate_sigmoid, int flags, Stream stream);

// ---------------------------------------------------------------------------------------------
// Indexed sparse attention (QSA) step.
// ---------------------------------------------------------------------------------------------
struct QsaConfig {
  int heads = 16;
  int kv_heads = 2;
  int head_dim = 256;         // <= 512, % 8 == 0
  int rotary_dim = 64;        // partial rotary (factor 0.25), rotate-half pairing
  float rope_theta = 10000000.0f;
  int index_heads = 4;
  int index_head_dim = 128;   // <= 256
  int budget = 2048;          // attended tokens once pos + 1 > budget; 0 = always dense
  int compress_ratio = 4;     // indexer block size in tokens; budget % compress_ratio == 0
  float eps = 1e-6f;
  int centered_norm = 1;      // q_norm / k_norm / indexer norms use (1 + w)
};

// Per row r (absolute position pos = pos0 + r):
//  1. q,gate = split(q_gate[r, h, 0:2D]); q = RMSNorm(q) ; k = RMSNorm(k_new) ; partial RoPE on the
//     first rotary_dim dims (BF16 cos/sin, mrope sections collapse to one position for text);
//     k, v appended to the BF16 caches at pos.  Indexer q (index_heads) / k (1 head) normalised;
//     indexer k appended to idx_k_cache at pos.
//  2. If budget > 0 and pos + 1 > budget: each compress_ratio-token block b of [0, pos] is scored
//     sum_h relu(q_idx_h · mean(k_idx over the block)); the top budget/compress_ratio blocks
//     (ties -> lower block; the block holding pos is always kept) give the attended tokens.
//     Otherwise attention is dense over [0, pos].
//  3. Exact softmax attention (FP32, scale 1/sqrt(D)), GQA heads/kv_heads, then
//     out = bf16(bf16(attn) * bf16(sigmoid(gate))).
// Buffers:
//   q_gate [rows, heads, 2*D]; k_new / v_new [rows, kv_heads, D];
//   index_qk [rows, (index_heads + 1) * index_head_dim] (may be null when budget == 0);
//   k_cache / v_cache [kv_heads, max_ctx, D]; idx_k_cache [max_ctx, index_head_dim];
//   out [rows, heads, D]; sel_tok_out (optional) [rows, budget], sel_cnt_out (optional) [rows]:
//   the attended token list in ascending order (written only for sparse rows; count always).
// pos0 + rows <= max_ctx.
size_t qsa_workspace_bytes(int rows, int max_ctx, const QsaConfig& cfg);
int launch_qsa_step(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new, const uint16_t* index_qk,
                    const uint16_t* q_norm_w, const uint16_t* k_norm_w, const uint16_t* idx_q_norm_w,
                    const uint16_t* idx_k_norm_w, uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache,
                    uint16_t* out, int32_t* sel_tok_out, int32_t* sel_cnt_out, void* workspace, int rows, int pos0,
                    int max_ctx, const QsaConfig& cfg, Stream stream,
                    const int32_t* mrope_pos = nullptr, const int32_t* d_rope_delta = nullptr);

// Graph-capturable rows = 1 decode step: identical to launch_qsa_step(rows = 1, pos0 = *d_pos)
// (bit for bit), but the position is read on the device, so a captured CUDA Graph can be replayed
// for every token without node updates.  The attended list / count go to the workspace
// (qsa_workspace_bytes(1, max_ctx, cfg)).  A position outside [0, max_ctx) writes nothing to the
// caches and zeros to `out`.
int launch_qsa_decode_devpos(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                             const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                             const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint16_t* k_cache,
                             uint16_t* v_cache, uint16_t* idx_k_cache, uint16_t* out, void* workspace,
                             const int32_t* d_pos, int max_ctx, const QsaConfig& cfg, Stream stream,
                             const int32_t* d_rope_delta = nullptr);

// Overwrites h_out[r, s, :] for all streams s in [0, streams) wherever vis_slot_idx[r] >= 0.
int launch_inject_vision_embeds(const int32_t* vis_slot_idx, const uint16_t* vis_embeds, uint16_t* h_out,
                                int rows, int hidden, int streams, Stream stream);

// ---------------------------------------------------------------------------------------------
// Device-resident decode state (CUDA Graph helpers, all single-thread kernels).
// ---------------------------------------------------------------------------------------------
// PLE 3-gram inputs for one decode token (ngram_geometry.zig history rule):
//   ngram_out[0] = *d_token;  for j = 1, 2: ngram_out[j] = cut ? eos : hist[2 - j],
//   cut |= (hist[2 - j] == eos);   then hist = {hist[1], *d_token}  (oldest first, in place).
int launch_ple_decode_prep(const int32_t* d_token, int32_t* d_ple_hist2, int32_t* d_ngram_out, int32_t eos_id,
                           Stream stream);
// *d_pos += delta.
int launch_advance_pos(int32_t* d_pos, int32_t delta, Stream stream);
// *dst = *src (e.g. argmax id -> next step's token).
int launch_copy_token(const int32_t* src, int32_t* dst, Stream stream);

// ---------------------------------------------------------------------------------------------
// Per-layer n-gram embedding (PLE, layer 1).
// ---------------------------------------------------------------------------------------------
// N-gram hash table backed by NVFP4 shards.  For head h (n = head_order[h] tokens):
//   mix   = XOR_{i<n} (uint64)ngram_tokens[r, i] * (uint64)multipliers[i]     (wrapping)
//   index = offsets[h] + python_mod((int64)mix, vocab_sizes[h])
//   shard = index / rows_per_shard, row = index % rows_per_shard
//   emb[r, h*head_dim + d] = bf16((fp4 * e4m3(scale[row, d/16])) * shard_global_scale[shard])
// ngram_tokens[r, i] is the token at position pos - i (caller pads before the sequence start).
// All tables are device-visible arrays (shard pointers may be host-registered mmaps on GB10).
struct PleTable {
  const uint8_t* const* shard_weight = nullptr;  // [n_shards] -> U8 [rows_per_shard, head_dim/2]
  const uint8_t* const* shard_scale = nullptr;   // [n_shards] -> E4M3 [rows_per_shard, head_dim/16]
  const float* shard_global_scale = nullptr;     // [n_shards]
  const int64_t* multipliers = nullptr;          // [max_n]  (layer_multipliers)
  const int64_t* offsets = nullptr;              // [heads]  (ngram_heads_offsets)
  const int64_t* vocab_sizes = nullptr;          // [heads]  (ngram_heads_vocab_sizes)
  const int32_t* head_order = nullptr;           // [heads]  n-gram length per head (1..max_n)
  int heads = 16;
  int head_dim = 128;                            // % 16 == 0
  int max_n = 3;
  int n_shards = 128;
  long long rows_per_shard = 1250028;
};

int launch_ple_gather(const int32_t* ngram_tokens, const PleTable& table, uint16_t* emb, int rows, Stream stream);

// Gate + dilated conv + residual injection (TensorFold qwen4_ple_gate / qwen4_ple_conv):
//   keys [rows, S*D] (key_proj(emb)), vals [rows, D] (value_proj(emb)), h [rows, S, D] HC state.
//   norm_key / norm_query / norm_conv [S*D] FP32 weights; conv_w [S*D, taps] FP32.
//   tail [(taps-1)*dilation, S*D] BF16 normalised gated rows of earlier tokens, advanced in place.
//   h_out may alias h.  Workspace: ple_mix_workspace_bytes.
size_t ple_mix_workspace_bytes(int rows, int streams, int hidden);
int launch_ple_mix(const uint16_t* keys, const uint16_t* vals, const uint16_t* h, const float* norm_key,
                   const float* norm_query, const float* norm_conv, const float* conv_w, uint16_t* tail,
                   uint16_t* h_out, void* workspace, float eps, int rows, int streams, int hidden, int taps,
                   int dilation, Stream stream);

// Full PLE step: gather -> key_proj / value_proj GEMVs -> launch_ple_mix.
size_t ple_step_workspace_bytes(int rows, int streams, int hidden, int emb_dim);
int launch_ple_step(const int32_t* ngram_tokens, const PleTable& table, const Weight& key_proj,
                    const Weight& value_proj, const uint16_t* h, const float* norm_key, const float* norm_query,
                    const float* norm_conv, const float* conv_w, uint16_t* tail, uint16_t* h_out, void* workspace,
                    float eps, int rows, int streams, int hidden, int taps, int dilation, Stream stream);

// ---------------------------------------------------------------------------------------------
// MoE.
// ---------------------------------------------------------------------------------------------
// Router (TensorFold q4_route): top_k (1..8) largest logits, ties -> lower expert; weights =
// softmax over the selected logits (norm_topk_prob).  logits [rows, n_experts] BF16 ->
// picks [rows, top_k] int32, weights [rows, top_k] BF16.
// When `nonfinite_flag != nullptr`, enables warp-wide non-finite router quarantine: NaN/Inf logits
// are masked out, `nonfinite_flag` is atomically incremented, and degenerate rows fall back to
// finite uniform weights without firing device_assert or poisoning the CUDA context.
int launch_moe_route(const uint16_t* logits, int32_t* picks, uint16_t* weights, int rows, int n_experts, int top_k,
                     Stream stream, uint32_t* nonfinite_flag = nullptr);

// Routed NVFP4 experts (ModelOpt, group 16), device arrays indexed by expert id.
struct ExpertTable {
  const uint8_t* const* gate_w = nullptr;  // [E] -> U8 [inter, hidden/2]
  const uint8_t* const* gate_s = nullptr;  // [E] -> E4M3 [inter, hidden/16]
  const float* gate_gs = nullptr;          // [E]
  const uint8_t* const* up_w = nullptr;
  const uint8_t* const* up_s = nullptr;
  const float* up_gs = nullptr;
  const uint8_t* const* down_w = nullptr;  // [E] -> U8 [hidden, inter/2]
  const uint8_t* const* down_s = nullptr;  // [E] -> E4M3 [hidden, inter/16]
  const float* down_gs = nullptr;
  int num_experts = 256;
};

// out[r] = bf16( bf16(sum_j bf16(expert_j(x_r) * w_rj)) + bf16(shared(x_r) * bf16(sigmoid(sg(x_r)))) )
//   expert_j(x) = bf16(down · bf16(silu(gate·x) * (up·x)))     (FP32 gate/up sums)
//   shared(x)   = bf16(down · bf16(bf16(silu(bf16(gate·x))) * bf16(up·x)))
// The shared expert is skipped when shared_gate.weight is null.  x [rows, hidden] BF16.
size_t moe_workspace_bytes(int rows, int hidden, int inter, int shared_inter, int top_k);
int launch_moe_nvfp4_forward(const uint16_t* x, const int32_t* picks, const uint16_t* weights,
                             const ExpertTable& experts, const Weight& shared_gate, const Weight& shared_up,
                             const Weight& shared_down, const Weight& shared_expert_gate, uint16_t* out,
                             void* workspace, int rows, int hidden, int inter, int shared_inter, int top_k,
                             Stream stream);

// ---------------------------------------------------------------------------------------------
// Greedy argmax over BF16 logits [rows, vocab] -> ids [rows]; ties -> lowest index, +0 == -0,
// NaN ranks highest (torch.argmax semantics).
// ---------------------------------------------------------------------------------------------
int launch_argmax_bf16(const uint16_t* logits, int32_t* ids, int rows, int vocab, Stream stream);

// =============================================================================================
// Speculative verify window (M3): zero-snapshot verify + commit.
//
// A verify round runs the target over W = rows tokens (anchor + drafts) without mutating any
// recurrent state; once the device-side acceptance count is known, the *_commit launchers advance
// that state by exactly `accepted` rows.  Everything reads counts / positions from device memory,
// so a whole round can be captured once into a CUDA Graph.  Verify outputs are bit-identical to
// W one-row decode steps and the committed state is bit-identical to `accepted` one-row steps.
//
// launch_moe_nvfp4_forward with rows > 1 groups the (row, slot) pairs by expert on the device and
// streams each routed expert's NVFP4 weights once for all rows that picked it; it remains
// bit-identical to `rows` one-row launches (moe_workspace_bytes includes the grouping scratch).
// =============================================================================================

// Read-only GDN verify: launch_gdn_step's arithmetic for `rows` rows, but conv_tail and state_in
// are never written (the state advances in registers only).  out [rows, NV*128] BF16.
int launch_gdn_verify(const uint16_t* qkv, const uint16_t* z, const uint16_t* b, const uint16_t* a,
                      const uint16_t* conv_tail, const void* conv_w, const float* a_log, const float* dt_bias,
                      const void* norm_w, float eps, const float* state_in, uint16_t* out, int rows,
                      int num_k_heads, int num_v_heads, int gate_sigmoid, int flags, Stream stream);

// GDN commit: accepted = clamp(*d_accepted, 0, max_rows) is read on the device; state and
// conv_tail advance in place by the first `accepted` rows of the verify inputs (qkv, b, a).
// Bit-identical to `accepted` sequential launch_gdn_step(rows = 1) calls (flags bit0 / bit3 as
// for launch_gdn_step; the output-side flags are irrelevant).
int launch_gdn_commit(const uint16_t* qkv, const uint16_t* b, const uint16_t* a, uint16_t* conv_tail,
                      const void* conv_w, const float* a_log, const float* dt_bias, float* state,
                      const int32_t* d_accepted, int max_rows, int num_k_heads, int num_v_heads, int flags,
                      Stream stream);

// Multi-row QSA verify at a device position: identical (bit for bit) to
// launch_qsa_step(rows, pos0 = *d_pos).  Writes k/v/idx caches at *d_pos .. *d_pos + rows - 1
// (rejected slots are overwritten by the next round).  Workspace: qsa_workspace_bytes(rows, ...).
int launch_qsa_verify_devpos(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                             const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                             const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint16_t* k_cache,
                             uint16_t* v_cache, uint16_t* idx_k_cache, uint16_t* out, void* workspace,
                             const int32_t* d_pos, int rows, int max_ctx, const QsaConfig& cfg, Stream stream,
                             const int32_t* d_rope_delta = nullptr);

// PLE n-grams for a verify window without touching the history: d_ngram_out[r, 0..2] is what
// launch_ple_decode_prep would produce for d_tokens[r] after d_tokens[0 .. r-1] (same EOS cut).
int launch_ple_verify_prep(const int32_t* d_tokens, const int32_t* d_ple_hist2, int32_t* d_ngram_out, int rows,
                           int32_t eos_id, Stream stream);

// launch_ple_mix with a read-only tail; the per-row normalised gated rows [rows, S*D] BF16 that
// launch_ple_mix would have shifted into the tail go to norm_gated_out.  Workspace:
// ple_mix_workspace_bytes(rows, streams, hidden).
int launch_ple_mix_readonly(const uint16_t* keys, const uint16_t* vals, const uint16_t* h, const float* norm_key,
                            const float* norm_query, const float* norm_conv, const float* conv_w,
                            const uint16_t* tail_in, uint16_t* norm_gated_out, uint16_t* h_out, void* workspace,
                            float eps, int rows, int streams, int hidden, int taps, int dilation, Stream stream);

// PLE commit: accepted = clamp(*d_accepted, 0, max_rows); appends d_tokens[0 .. accepted-1] to the
// 2-token history and shifts tail [(taps-1)*dilation, S*D] by norm_gated[0 .. accepted-1].
// Bit-identical to `accepted` launch_ple_decode_prep + launch_ple_mix(rows = 1) steps.
int launch_ple_commit(const int32_t* d_tokens, const uint16_t* norm_gated, const int32_t* d_accepted,
                      int32_t* d_ple_hist2, uint16_t* tail, int max_rows, int streams, int hidden, int taps,
                      int dilation, Stream stream);

// Target hidden-state taps for the drafter.  taps_out [rows, num_taps * hidden] BF16.
//   copy: taps_out[r, tap_idx*hidden + d] = src[r, d]
//   mean: taps_out[r, tap_idx*hidden + d] = bf16((sum_s h_streams[r, s, d]) / streams)  (FP32, s order)
int launch_tap_copy_slot(const uint16_t* src, uint16_t* taps_out, int rows, int hidden, int num_taps, int tap_idx,
                         Stream stream);
int launch_tap_mean_streams_slot(const uint16_t* h_streams, uint16_t* taps_out, int rows, int hidden, int streams,
                                 int num_taps, int tap_idx, Stream stream);

// Greedy speculative acceptance (one thread).  draft[0] is the anchor, draft[1..B-1] the drafts;
// target_argmax[r] is the target's greedy token after draft[r].  k = the longest prefix with
// target_argmax[i] == draft[i + 1] for all i < k (k <= B - 1); then
//   *d_accepted_count = k + 1, d_accepted_tokens[0..k] = target_argmax[0..k],
//   *d_next_anchor = target_argmax[k] (the bonus / correction token).
int launch_spec_accept_greedy(const int32_t* d_draft_tokens, const int32_t* d_target_argmax,
                              int32_t* d_accepted_count, int32_t* d_accepted_tokens, int32_t* d_next_anchor,
                              int block_size, Stream stream);

// *d_pos += *d_delta (one thread).
int launch_advance_pos_dev(int32_t* d_pos, const int32_t* d_delta, Stream stream);

// =============================================================================================
// M4: online NVFP4 quantization, fused HC injection, chunked GDN prefill, multi-slot decode.
// =============================================================================================

// ---------------------------------------------------------------------------------------------
// Online ModelOpt NVFP4 quantization (BF16 -> NVFP4, MXFP8 -> NVFP4), deterministic.
//   global_scale       = amax / (448 * 6)                      (1 when amax == 0; FP32, host side)
//   scale[n, b]        = e4m3_rne_satfinite(blk_amax / (6 * global_scale))   (16-element blocks)
//   q nibble           = nearest E2M1 of w / (e4m3(scale[n, b]) * global_scale), ties to even,
//                        saturating at 6, sign bit set for negative non-zero codes
//   q [n, k/2] U8 (low nibble = even k), scale [n, k/16] E4M3: exactly the layout that
//   launch_gemv_nvfp4 / WeightFormat::NVFP4 decodes (w = fp4 * e4m3(scale) * global_scale).
// The MXFP8 source value is e4m3(w) * 2^(s - 127) (UE8M0 0xFF -> 0, as in the GEMV decoder).
// ---------------------------------------------------------------------------------------------
// *d_amax = max(*d_amax, max |w|) over `count` BF16 values (NaN ignored).  The caller zeroes
// *d_amax first; one pass with atomicMax on the (non-negative) float bits.
int launch_amax_bf16(const uint16_t* w, float* d_amax, long long count, Stream stream);
// *d_amax = max(*d_amax, max |e4m3(w) * ue8m0(scale)|) over an MXFP8 [n, k] matrix (k % 32 == 0).
int launch_amax_mxfp8(const uint8_t* w, const uint8_t* scale, float* d_amax, int n, int k, Stream stream);
// BF16 [n, k] -> NVFP4 (k % 16 == 0).
int launch_quantize_nvfp4_bf16(const uint16_t* w, uint8_t* q, uint8_t* scale, float global_scale, int n, int k,
                               Stream stream);
// MXFP8 E4M3 [n, k] + UE8M0 [n, k/32] -> NVFP4 (k % 32 == 0).
int launch_quantize_nvfp4_mxfp8(const uint8_t* w_fp8, const uint8_t* s_ue8m0, uint8_t* q, uint8_t* scale,
                                float global_scale, int n, int k, Stream stream);

// ---------------------------------------------------------------------------------------------
// Fused HC injection: inj_out[r, s] = hc_act(bf16(inject_w[s, :] · normed[r, :]), injection = 1)
//   = bf16(2 * bf16(sigmoid(bf16(bf16(dot) / streams)))), for s < streams (<= 8).
//   normed [rows, width] BF16, inject_w [streams, width] BF16 (row-major), inj_out [rows, streams].
// One thread-block cluster per row splits `width` (cluster size and split depend only on width
// and the device, never on rows); partial sums are reduced in rank order through distributed
// shared memory, so the result for a row is bit-identical for any `rows`.  PDL aware.
// ---------------------------------------------------------------------------------------------
int launch_hc_fused_inject_act(const uint16_t* normed, const uint16_t* inject_w_bf16, uint16_t* inj_out, int rows,
                               int width, int streams, Stream stream);

// ---------------------------------------------------------------------------------------------
// Chunked (WY) Gated DeltaNet prefill, chunk = 64 tokens.  Same inputs / outputs / flags as
// launch_gdn_step (no state_hist): conv_tail and state advance in place by `rows` and
// out [rows, NV*128] receives the gated, normed outputs.  q / k / v / beta / decay are computed
// exactly as in launch_gdn_step; the recurrence uses the WY form
//   A[t, s] = beta_t exp(G_t - G_s) k_t·k_s (s < t),  T = (I + A)^-1,
//   W = T (beta exp(G) K),  U = T (beta V),  V_new = U - W S^T,
//   O = exp(G) Q S^T + (tril(Q K^T) * exp(G_t - G_s)) V_new,
//   S <- exp(G_last) S + V_new^T (exp(G_last - G) K)
// (FP32 throughout; agrees with launch_gdn_step to FP32 rounding, not bit for bit; conv_tail is
// bit-identical).  Workspace: gdn_prefill_workspace_bytes(rows, NK, NV) bytes of device memory.
// ---------------------------------------------------------------------------------------------
size_t gdn_prefill_workspace_bytes(int rows, int num_k_heads, int num_v_heads);
int launch_gdn_prefill(const uint16_t* qkv, const uint16_t* z, const uint16_t* b, const uint16_t* a,
                       uint16_t* conv_tail, const void* conv_w, const float* a_log, const float* dt_bias,
                       const void* norm_w, float eps, float* state, uint16_t* out, void* workspace, int rows,
                       int num_k_heads, int num_v_heads, int gate_sigmoid, int flags, Stream stream);

// ---------------------------------------------------------------------------------------------
// Multi-slot batched decode (one token for each of `batch` independent sessions).  Activation
// buffers are row-major [batch, ...] (row r = slot r); per-slot recurrent state is addressed
// through DEVICE-resident pointer tables (conv_tails[r], states[r], k_caches[r], ...).  Every slot
// is bit-identical to the corresponding single-slot launch (launch_gdn_step(rows = 1),
// launch_qsa_decode_devpos, launch_ple_step(rows = 1)).
// ---------------------------------------------------------------------------------------------
// conv_tails[r]: [3, C] BF16, states[r]: [NV, 128, 128] FP32 (both advanced by one token).
int launch_gdn_step_batched(const uint16_t* qkv, const uint16_t* z, const uint16_t* b, const uint16_t* a,
                            uint16_t* const* conv_tails, const void* conv_w, const float* a_log,
                            const float* dt_bias, const void* norm_w, float eps, float* const* states, uint16_t* out,
                            int batch, int num_k_heads, int num_v_heads, int gate_sigmoid, int flags, Stream stream);

// Slot r attends to its own caches k_caches[r] / v_caches[r] ([kv_heads, max_ctx, D]) and
// idx_k_caches[r] ([max_ctx, index_head_dim]) at position d_positions[r] (device array [batch]).
// Workspace: qsa_workspace_bytes(batch, max_ctx, cfg).  A position outside [0, max_ctx) writes
// nothing to that slot's caches and zeros to its output row.
int launch_qsa_decode_batched(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                              const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                              const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w,
                              uint16_t* const* k_caches, uint16_t* const* v_caches, uint16_t* const* idx_k_caches,
                              uint16_t* out, void* workspace, const int32_t* d_positions, int batch, int max_ctx,
                              const QsaConfig& cfg, Stream stream, int active_max_pos = -1);

// Slot r reads and advances its own PLE tail tails[r] ([(taps-1)*dilation, S*D] BF16) by one
// token.  ngram_tokens [batch, max_n], h / h_out [batch, S, D].  Workspace:
// ple_step_workspace_bytes(batch, streams, hidden, table.heads * table.head_dim).
int launch_ple_step_batched(const int32_t* ngram_tokens, const PleTable& table, const Weight& key_proj,
                            const Weight& value_proj, const uint16_t* h, const float* norm_key,
                            const float* norm_query, const float* norm_conv, const float* conv_w,
                            uint16_t* const* tails, uint16_t* h_out, void* workspace, float eps, int batch,
                            int streams, int hidden, int taps, int dilation, Stream stream);

}  // namespace bf::qwen4
