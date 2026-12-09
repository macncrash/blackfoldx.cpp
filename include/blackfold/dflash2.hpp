// Host launch API for the Qwen4-35B-A3B-DFlash2 drafter kernels (kernels/cuda/dflash2_kernels.cu).
//
// The drafter is a 5-layer causal block transformer that drafts block_size - 1 tokens after an
// anchor from target hidden-state taps.  Linear projections (q/k/v/o, gate/up/down, the dynamic
// convolution projections, the selector head, the draft lm_head shortlist) run through
// bf::qwen4::launch_gemv with a bf::qwen4::Weight; this header covers everything between them.
//
// Same conventions as qwen4_kernels.hpp: raw device pointers, BF16 as uint16_t bit patterns,
// launchers return a cudaError_t value as int (0 == success, 1 == invalid argument), all
// asynchronous on `stream`.  Rounding points follow TensorFold's Inkling 2 DFlash2 kernels
// (zig/kernels/cuda/inkling2/dflash2.cu); FP32 math uses explicit round-to-nearest intrinsics and
// correctly rounded 1/sqrt so results do not depend on -fmad / -use_fast_math.  Device-pointer
// counts / positions keep every launcher CUDA Graph capturable.
#pragma once

#include <cstddef>
#include <cstdint>

#include "blackfold/qwen4_kernels.hpp"

namespace bf::dflash2 {

using Stream = bf::qwen4::Stream;
using Weight = bf::qwen4::Weight;

// RadixArk/Qwen4-35B-A3B-DFlash2 geometry.
struct Config {
  int hidden = 2048;
  int intermediate = 6144;
  int layers = 5;
  int vocab = 248320;
  int heads = 16;
  int kv_heads = 2;
  int head_dim = 128;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1e7f;
  int is_causal = 1;
  int sliding_window = 2048;
  int block_size = 8;
  int32_t mask_token_id = 248077;
  int conv_group_size = 16;
  int conv_kernel_size = 2;
  int selector_rank = 256;
  int selector_top_k = 16;
  int conv_groups() const { return hidden / conv_group_size; }
};

// Plain RMSNorm (no Gemma +1): out[r, i] = bf16(bf16(w[i]) * bf16(x[r, i] * rinv)),
// rinv = 1 / sqrt(mean(x^2) + eps) (FP32, fixed reduction order).
int launch_rmsnorm(const uint16_t* x, const uint16_t* weight, uint16_t* out, int rows, int width, float eps,
                   Stream stream);

// Grouped dynamic 2-tap causal convolution inside each draft block of `block` rows.
//   dyn  [rows, 4 * groups] BF16: tap 0 at side*2*groups, tap 1 at side*2*groups + groups
//   base [2, 2, width] BF16:      tap 0 at side*2*width,  tap 1 at (side*2 + 1)*width
//   group = ch / (width / groups);  c0 = bf16(base_t0[ch] + dyn_t0[group]), c1 likewise
//   y = bf16(c0 * x[r, ch]);  if r % block >= 1: y = bf16(y + bf16(c1 * x[r-1, ch]))
//   residual (optional) [rows, width]: y = bf16(y + residual[r, ch]);  out[r, ch] = y
// width % groups == 0, side in {0, 1}.  out may alias residual (not x).
int launch_grouped_conv(const uint16_t* x, const uint16_t* dyn, const uint16_t* base, const uint16_t* residual,
                        uint16_t* out, int rows, int width, int block, int groups, int side, Stream stream);

// Appends context K/V rows to the sliding ring [ring_size, kv_heads, head_dim] (head_dim == 128):
// k = RoPE(RMSNorm(k_raw) * k_norm_w) (NeoX half split, angle = pos / theta^(2i/128)), v copied;
// row r goes to slot (pos0 + r) % ring_size.  pos0 = *d_pos0 (device; graph decode) or pos0_host
// when d_pos0 is null; d_rows (optional) limits the rows to *d_rows (rows past it return at once).
// k_raw / v_raw [rows, kv_heads, head_dim].
int launch_ctx_kv_append(const uint16_t* k_raw, const uint16_t* v_raw, const uint16_t* k_norm_w, uint16_t* k_ring,
                         uint16_t* v_ring, const int32_t* d_pos0, int pos0_host, const int32_t* d_rows, int rows,
                         int kv_heads, int head_dim, int ring_size, float eps, float theta, Stream stream);
// Device position, all `rows` rows.
int launch_ctx_kv_append(const uint16_t* k_raw, const uint16_t* v_raw, const uint16_t* k_norm_w, uint16_t* k_ring,
                         uint16_t* v_ring, const int32_t* d_pos0, int rows, int kv_heads, int head_dim, int ring_size,
                         float eps, float theta, Stream stream);

// Draft-block Q/K/V: row r at position *d_anchor_pos + r; q and k get RMSNorm (q_norm_w / k_norm_w)
// + NeoX RoPE, v is copied.  q_raw / q_out [block, q_heads, 128]; k / v [block, kv_heads, 128].
int launch_block_qkv_prep(const uint16_t* q_raw, const uint16_t* k_raw, const uint16_t* v_raw,
                          const uint16_t* q_norm_w, const uint16_t* k_norm_w, uint16_t* q_out, uint16_t* k_blk,
                          uint16_t* v_blk, const int32_t* d_anchor_pos, int block_size, int q_heads, int kv_heads,
                          int head_dim, float eps, float theta, Stream stream);

// Sliding-window GQA of a draft block over the context ring plus the block itself.
//   ctx_end = *d_ctx_end committed context tokens (positions 0 .. ctx_end - 1, ring slot p % ring_size);
//   the ring keeps lo = max(0, ctx_end - (ring_size - 1)) .. ctx_end - 1.
//   Query row r (position ctx_end + r) sees context p >= max(lo, ctx_end + r + 1 - window_size) and
//   block keys j <= r (is_causal) or all j < block_size (non-causal).
// FP32 online softmax (scale 1/sqrt(head_dim)) split over 128-key chunks, then a merge pass.
// q / out [block, q_heads, 128]; k_blk / v_blk [block, kv_heads, 128]; rings [ring, kv_heads, 128];
// q_heads / kv_heads in {1, 2, 4, 8}; partial_buf: sliding_gqa_partial_bytes(...).
size_t sliding_gqa_partial_bytes(int block_size, int q_heads, int kv_heads, int head_dim, int window_size);
int launch_sliding_gqa(const uint16_t* q, const uint16_t* k_blk, const uint16_t* v_blk, const uint16_t* k_ring,
                       const uint16_t* v_ring, uint16_t* out, float* partial_buf, const int32_t* d_ctx_end,
                       int block_size, int q_heads, int kv_heads, int head_dim, int window_size, int ring_size,
                       int is_causal, Stream stream);

// out[i] = bf16(bf16(silu(gate[i])) * up[i]).
int launch_silu_mul(const uint16_t* gate, const uint16_t* up, uint16_t* out, int count, Stream stream);

// Top-k (k <= 16) per row of BF16 logits [rows, width]: values descending, ties -> lower index.
// out_vals [rows, k] FP32, out_ids [rows, k]; with shortlist_ids (optional, [width]) the ids are
// shortlist_ids[local index].  A row holding any Inf / NaN yields vals = -inf, ids = 0xffffffff.
int launch_topk16_bf16(const uint16_t* logits, const uint32_t* shortlist_ids, float* out_vals, uint32_t* out_ids,
                       int rows, int width, int k, Stream stream);

// Greedy bigram selector walk (one CTA of `rank` threads, rank % 32 == 0, rank <= 1024, top_k <= 16).
//   d_draft_tokens[0] = *d_anchor; for e in [0, slots): with prev = d_draft_tokens[e],
//     ah[t]    = bf16(pred_codebook[prev, t] * h_sel[e, t])
//     score(c) = unary_vals[e, c] + sum_t ah[t] * succ_codebook[unary_ids[e, c], t]   (softcap > 0:
//                softcap * tanh(score / softcap))
//     d_draft_tokens[1 + e] = the candidate id with the largest finite score (ties -> lower c).
//   pred_codebook == null (v1 / greedy): d_draft_tokens[1 + e] = unary_ids[e, 0].
//   An invalid prev (outside [0, vocab)) or no finite candidate gives -1.
// unary_vals / unary_ids [slots, top_k]; h_sel [slots, rank]; codebooks [vocab, rank] BF16.
int launch_selector_walk(const float* unary_vals, const uint32_t* unary_ids, const uint16_t* h_sel,
                         const uint16_t* pred_codebook, const uint16_t* succ_codebook, const int32_t* d_anchor,
                         int32_t* d_draft_tokens, int slots, int rank, int top_k, int vocab, float softcap,
                         Stream stream);

// d_block_ids[0] = *d_anchor, d_block_ids[1 .. block_size-1] = mask_token_id.
int launch_prepare_draft_ids(const int32_t* d_anchor, int32_t* d_block_ids, int block_size, int32_t mask_token_id,
                             Stream stream);

}  // namespace bf::dflash2
