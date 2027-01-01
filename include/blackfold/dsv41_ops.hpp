#pragma once

#include <cstddef>
#include <cstdint>

struct CUstream_st;

namespace bf::dsv41 {

using Stream = CUstream_st*;

// Exact Blackwell CUDA helper kernels for DeepSeek-V4.1 (matching ops.zig & exact.zig).
int launch_bf16_to_f32(uint64_t in_bf16, uint64_t out_f32, size_t count, Stream stream);
int launch_f16_to_f32(uint64_t in_f16, uint64_t out_f32, size_t count, Stream stream);
int launch_f16_to_bf16(uint64_t in_f16, uint64_t out_bf16, size_t count, Stream stream);
int launch_f32_to_bf16(uint64_t in_f32, uint64_t out_bf16, size_t count, Stream stream);
int launch_add2_bf16(uint64_t g0_f32, uint64_t g1_f32, uint64_t out_bf16, size_t count, Stream stream);

int launch_copy_rows(uint64_t src, size_t src_ld_bytes, uint64_t dst, size_t dst_ld_bytes,
                     size_t row_bytes, size_t rows, Stream stream);
int launch_scatter_rows(uint64_t src, size_t src_ld_bytes, uint64_t idx_i64, uint64_t dst,
                        size_t dst_ld_bytes, size_t row_bytes, size_t rows, Stream stream);
int launch_scatter_pair_rows_f32(uint64_t src0, uint64_t src1, uint64_t idx_i64, uint64_t dst0,
                                 uint64_t dst1, size_t elems_per_row, size_t rows, Stream stream);
int launch_gather_compress2_rmsnorm(uint64_t raw_kv_f32, uint64_t raw_score_f32, uint64_t gi_i64,
                                    uint64_t norm_w_bf16, uint64_t out_bf16, size_t rows,
                                    size_t hd, float eps, Stream stream);
int launch_q_kv_norm_rope(uint64_t qa_bf16, uint64_t q_norm_bf16, uint64_t qr_bf16, size_t q_dim,
                          uint64_t ykv_bf16, uint64_t kv_norm_bf16, uint64_t cos_f32,
                          uint64_t sin_f32, uint64_t pos_i64, uint64_t ring_bf16,
                          size_t ring_total_rows, uint64_t slots_i64, uint64_t kout_bf16,
                          size_t hd, size_t rd_dim, size_t rows, float eps, Stream stream);
int launch_rope_heads_bf16(uint64_t x_bf16, size_t h_stride, uint64_t cos_f32, uint64_t sin_f32,
                           uint64_t pos_i64, size_t rows, size_t h, size_t hd, size_t rd_dim,
                           bool inverse, Stream stream);
int launch_gather_rows(uint64_t src, size_t src_ld_bytes, uint64_t idx_i64, uint64_t dst,
                       size_t dst_ld_bytes, size_t row_bytes, size_t rows, Stream stream);

int launch_topk_i64(uint64_t keys_i64, size_t ks, size_t rows, size_t n, size_t k, uint64_t top_i64,
                    Stream stream, uint64_t vis_i64 = 0);
int launch_topk_finish_i64(uint64_t top_i64, uint64_t vis_i64, uint64_t out_i64, size_t rows,
                           size_t k, Stream stream);
int launch_gather_tiles_i64(uint64_t keys_i64, size_t ks, uint64_t tpos_i64, uint64_t cand_i64,
                            size_t rows, size_t n, size_t k, Stream stream);
int launch_topk_indices(uint64_t score_f32, size_t ss, size_t rows, size_t n, size_t k,
                        uint64_t vis_i64, uint64_t out_i64, Stream stream);
int launch_iota_vis(uint64_t vis_i64, uint64_t out_i64, size_t nb, size_t rows, Stream stream);
int launch_cand_fast(uint64_t score_f32, size_t ss, size_t nb, size_t bsize, uint64_t vis_i64,
                     uint64_t out_u8, size_t os, size_t rows, Stream stream);
int launch_block_max(uint64_t score_f32, size_t ss, size_t width, size_t bsize, uint64_t vis_i64,
                     uint64_t out_f32, size_t os, size_t rows, Stream stream);
int launch_pool_pick(uint64_t bmax_f32, size_t bs, size_t nb, uint64_t idx_i64, size_t k,
                     uint64_t mask_u8, size_t ms, uint64_t cblk_i32, size_t rows, Stream stream);
int launch_apply_pool(uint64_t score_f32, size_t ss, size_t width, size_t bsize, uint64_t mask_u8,
                      size_t ms, size_t rows, Stream stream);
int launch_argmax_rows_f32(uint64_t logits_f32, size_t ld, size_t n, size_t rows, uint64_t out_u32,
                           Stream stream);
// Sharded greedy argmax helpers (16,000x less RDMA traffic than gathering full FP32 vocab logits):
//   1. Each rank writes [max_val_f32, __uint_as_float(local_idx)] into out_pair_f32[rows * 2].
//   2. gather_f32 exchanges 2 * rows floats across all ranks into gathered_f32[world * rows * 2].
//   3. launch_reduce_sharded_argmax_f32 computes global token ID = best_rank * shard_n + local_idx
//      with bit-exact lowest-index tie-breaking identical to full-vocab launch_argmax_rows_f32.
int launch_local_argmax_rows_f32(uint64_t logits_f32, size_t ld, size_t n, size_t rows,
                                 uint64_t out_pair_f32, Stream stream);
// 0-ULP exact HeadScreen refine: selects top-64 local candidates from screened FP32 logits,
// evaluates exact FP32 dot product against original BF16 lm_head weights, and writes
// [exact_max_val_f32, __uint_as_float(local_idx)] into out_pair_f32[rows * 2].
int launch_local_argmax_refine_bf16(uint64_t logits_f32, size_t ld, size_t n,
                                    uint64_t x_bf16, size_t ldx, uint64_t head_bf16, size_t d,
                                    size_t rows, uint64_t out_pair_f32, Stream stream);
// HeadScreen + exact BF16 draft-token score + local partition sum_exp for near-max spec verify.
// Writes [rows, 4] = {local_max_bf16, u32_bits(local_idx), local_draft_bf16, local_sum_exp}.
int launch_local_argmax_refine_bf16_relax(uint64_t logits_f32, size_t ld, size_t n,
                                          uint64_t x_bf16, size_t ldx, uint64_t head_bf16, size_t d,
                                          size_t rows, uint32_t rank, uint64_t relax_drafts_i32,
                                          uint64_t out_quad_f32, Stream stream);
// Pack/unpack (int32 pick, float wt) into 1x uint32 (low 16b = int16 pick, high 16b = bf16 wt)
// to halve prefill SP router All-Gather bytes and RDMA sync count.
int launch_pack_route_u32(uint64_t pick_i32, uint64_t wts_f32, uint64_t out_u32, size_t count,
                          Stream stream);
int launch_unpack_route_u32(uint64_t in_u32, uint64_t pick_i32, uint64_t wts_f32, size_t count,
                            Stream stream);
int launch_reduce_sharded_argmax_f32(uint64_t gathered_pairs_f32, size_t rows,
                                     size_t rank_stride_f32, size_t world, size_t shard_n,
                                     uint64_t out_u32, Stream stream);
int launch_reduce_sharded_argmax_relax_f32(uint64_t gathered_quads_f32, size_t rows,
                                           size_t rank_stride_f32, size_t world, size_t shard_n,
                                           uint64_t relax_drafts_i32, float relax_margin,
                                           float relax_p_min, float relax_ratio_min,
                                           uint64_t out_u32, Stream stream);
int launch_row_target_logprob_f32(uint64_t logits_f32, size_t ld, size_t vocab,
                                  const uint64_t targets_i32, uint64_t out_lp_f32, size_t rows,
                                  Stream stream);

// Torch-exact math helpers (exact.zig)
int launch_exact_rms_norm(uint64_t x_bf16, size_t ldx, uint64_t w_bf16, uint64_t out_bf16,
                          size_t ldo, size_t rows, size_t d, float eps, Stream stream);
int launch_exact_compress2(uint64_t kv_f32, uint64_t score_f32, uint64_t out_bf16, size_t g,
                           size_t c, Stream stream);
int launch_exact_rope(uint64_t x_bf16, size_t ldx, size_t off, uint64_t cos_f32, uint64_t sin_f32,
                      uint64_t pos_i64, size_t n, size_t half, bool inverse, Stream stream);
int launch_exact_bf16_scale(uint64_t in_f32, uint64_t out_bf16, size_t count, float scale,
                            Stream stream);
int launch_exact_hc_mean4(uint64_t h_bf16, uint64_t out_bf16, size_t os, size_t rows, size_t d,
                          Stream stream);

struct L2PrefetchArgs {
  uint64_t ptr[16]{};
  uint64_t bytes[16]{};
  int32_t n = 0;
};

int launch_l2_prefetch(const L2PrefetchArgs& args, Stream stream);

// Multi-rank WORLD-agnostic TP=2/4/8 native CUDA helpers (avoiding WORLD=2 Triton AOT lock)
int launch_hc_post_world(uint64_t gathered_f32, uint64_t h_bf16, uint64_t post_f32,
                         uint64_t comb_f32, uint64_t out_bf16, size_t world, size_t rows,
                         size_t d, Stream stream);
int launch_hc_post_and_rmsnorm_bf16(uint64_t gathered_f32, uint64_t h_bf16, uint64_t post_f32,
                                    uint64_t comb_f32, uint64_t h_out_bf16, uint64_t pre_in_f32,
                                    uint64_t norm_w_bf16, uint64_t out_bf16, size_t world,
                                    float eps, size_t rows, size_t d, Stream stream);
int launch_hc_post_bf16(uint64_t summed_bf16, uint64_t h_bf16, uint64_t post_f32,
                        uint64_t comb_f32, uint64_t out_bf16, size_t rows, size_t d,
                        Stream stream);
int launch_hc_post_sum_sq(uint64_t summed_f32, uint64_t h_bf16, uint64_t post_f32,
                          uint64_t comb_f32, uint64_t out_bf16, uint64_t part_f32, size_t rows,
                          size_t d, Stream stream);
int launch_row_sum_sq_bf16(uint64_t h_bf16, uint64_t part_f32, size_t rows, size_t wide,
                           Stream stream);
int launch_zero_part_sq(uint64_t part_f32, size_t rows, Stream stream);
int launch_sum_world_bf16(uint64_t gathered_f32, uint64_t out_bf16, size_t count, size_t world,
                          Stream stream);
int launch_pick_world(uint64_t gathered_f32, size_t n_rows, size_t world, uint64_t out_i64,
                      size_t o_stride, Stream stream);

// Standalone Sinkhorn-Knopp + HC coefficient finish from [rows, proj_stride] FP32
// (cols [0..23] = h @ W_hc^T, col [24] = row sum of squares).
int launch_hc_sinkhorn(uint64_t proj_sq_f32, size_t proj_stride, uint64_t hc_base_f32,
                       uint64_t hc_scale_f32, uint64_t pre_out_f32, uint64_t post_out_f32,
                       uint64_t comb_out_f32, size_t rows, size_t d, int hc_iters, float eps,
                       float hc_eps, Stream stream);

// Returns true iff launch_hc_fused_pre_tc supports fused H32/Raw MXFP4 output quantization
// for the given row count, hidden dim, and alignment on the current device.
bool hc_fused_pre_tc_supports_quant(size_t rows, size_t d, uint64_t h_in_bf16, uint64_t h_out_bf16,
                                    bool has_posted, uint64_t posted_ptr, uint64_t w_hc_bf16,
                                    uint64_t norm_w_bf16, uint64_t x_out_bf16);

// Single-pass fused HC prefill (replaces hc_post_sum_sq + cublasGemmEx + Triton _hc_finish):
// Reads h_in (+ posted if has_posted) ONCE, writes h_out (if has_posted) and
// x_out = RMSNorm(pre_in @ h_new, norm_w, eps), accumulates [rows, 25] (proj24 + sum_sq)
// into ws_f32 (requires >= rows * 32 * sizeof(float) bytes), then runs launch_hc_sinkhorn.
// Optionally fuses H_32-rotated MXFP4 (x_h32_q4/s8), raw MXFP4 (x_raw_q4/s8), or cuBLASLt
// NVFP4 VEC16_UE4M3 (x_nv_q4/x_nv_sf at row offset nv_row_offset) quantization directly in
// Phase 3 registers with zero extra DRAM reads of x_out.
// Aliasing post_out == post_in, comb_out == comb_in, pre_out == pre_in is safe.
int launch_hc_fused_pre_tc(uint64_t h_in_bf16, uint64_t h_out_bf16, bool has_posted,
                           uint64_t posted_ptr, uint64_t w_hc_bf16, uint64_t hc_scale_f32,
                           uint64_t hc_base_f32, uint64_t pre_in_f32, uint64_t post_in_f32,
                           uint64_t comb_in_f32, uint64_t norm_w_bf16, uint64_t x_out_bf16,
                           uint64_t pre_out_f32, uint64_t post_out_f32, uint64_t comb_out_f32,
                           uint64_t ws_f32, size_t rows, size_t d, int hc_iters, float eps,
                           float hc_eps, Stream stream, bool posted_bf16 = false,
                           uint32_t* x_h32_q4 = nullptr, uint8_t* x_h32_s8 = nullptr,
                           uint32_t* x_raw_q4 = nullptr, uint8_t* x_raw_s8 = nullptr,
                           uint8_t* x_nv_q4 = nullptr, uint8_t* x_nv_sf = nullptr,
                           size_t nv_row_offset = 0);

// Device-side index array generators (eliminates pageable host cudaMemcpyAsync sync stalls).
int launch_fill_iota_step_i64(uint64_t out_i64, int64_t start, int64_t step, size_t n,
                              Stream stream);
int launch_fill_ring_idx_i64(uint64_t out_i64, int64_t start, int64_t mod_n, size_t n,
                             Stream stream);

// Native Blackwell SM120a/SM121a MXFP4 Tensor Core Lightning Indexer (IH=32, ID=128).
// Returns true iff the current device supports SM120+ MXFP4 MMA.
bool dsv41_ops_device_is_sm120();
int launch_repack_idx_k_mxfp4(uint64_t k_codes_u8, uint64_t k_mxfp4_out_u8, size_t n_keys,
                              Stream stream);
int launch_mxfp4_index_score_sm120(uint64_t q_bf16, uint64_t k_mxfp4_u8, uint64_t k_scales_u8,
                                   uint64_t wt_bf16, uint64_t vis_i64, uint64_t out_buf,
                                   uint64_t tmax_i64, uint64_t scratch_q4_u8,
                                   uint64_t scratch_qs_u8, size_t rows, size_t n_keys,
                                   bool keyed, bool has_tmax, Stream stream);

// Output-Energy-Aware (OEA) tail-expert skipping (prefill & CUDA-graph-capturable decode).
// Keeps top experts in descending weight order per row until BOTH kept >= min_k AND
// cum_w >= cum_thresh * W_tot, setting pruned routed slots (< top_k) to pick=-1, wts=0.0f.
// Preserves shared expert slots (>= top_k) untouched; optionally renormalizes kept weights to W_tot.
int launch_oea_prune_pick(uint64_t pick_i32, uint64_t wts_f32, size_t rows, size_t slots,
                          size_t top_k, int min_k, float cum_thresh, bool renorm, Stream stream);

// Fused DSV4.1 gate sqrt(softplus(logits)) + bias-steered top-k + norm/scale + shared slot
// + optional in-register OEA & relative-weight tail pruning (val[i] < rel_thresh * val[0]).
// Optional bias_vl_f32 + image_mask_u8 (1 per image-span row) switches router bias to bias_vl.
int launch_dsv41_route_topk_oea(uint64_t logits_f32, uint64_t bias_f32, uint64_t pick_i32,
                                uint64_t wts_f32, size_t rows, size_t n_experts, size_t top_k,
                                size_t slots, int32_t shared_id, float routed_scaling,
                                int oea_min_k, float oea_thresh, bool oea_renorm, Stream stream,
                                uint64_t bias_vl_f32 = 0, uint64_t image_mask_u8 = 0,
                                float rel_thresh = 0.0f);

// Batch-shared-aware singleton expert pruning (1 CTA, CUDA-graph-capturable):
// Counts expert occurrences across all `rows` in the verify round; always keeps each row's top-1
// expert AND every expert shared by >=2 rows (0 extra DRAM bytes), while dropping lonely singleton
// tail experts (count==1 && w < singleton_rel * w_max) and renormalizing kept routed weights.
int launch_dsv41_prune_singleton_experts(uint64_t pick_i32, uint64_t wts_f32, size_t rows,
                                         size_t slots, size_t top_k, size_t n_experts,
                                         float singleton_rel, bool renorm, Stream stream);

// Batch-coherent top-K expert selection (1 CTA, CUDA-graph-capturable):
// Operates on full exact top-K router picks across all `rows` in a round:
//   1. Keeps every row's top-1 expert (cnt_top1[e]++).
//   2. Piggybacks FREE on any expert already loaded as top-1 (w >= free_rel * w_max).
//   3. Promotes batch-shared experts (cnt_all[e] >= 2, w >= shared_rel * w_max) before paying
//      for a singleton, ensuring >= min_k (typically 2) genuine top-K experts per row, plus keeps
//      overwhelmingly strong ties (w >= sing_keep_rel * w_max).
//   4. Second-pass FREE piggyback on any expert promoted in step 3, then renormalizes weights.
int launch_dsv41_batch_oea_select(uint64_t pick_i32, uint64_t wts_f32, size_t rows, size_t slots,
                                  size_t top_k, size_t n_experts, int min_k, float free_rel,
                                  float shared_rel, float sing_keep_rel, bool renorm,
                                  Stream stream);

// Overwrites rows [dst_row0 .. dst_row0 + span_rows) of h_bf16 ([N, hc, hidden]) across all hc
// streams with span_embeds_bf16 ([span_rows, hidden]).
int launch_dsv41_inject_image_embeds(uint64_t h_bf16, uint64_t span_embeds_bf16, size_t dst_row0,
                                     size_t span_rows, size_t hidden, size_t hc, Stream stream);

// Fast vectorized BF16 -> FP16 conversion (used to pre-convert prefill sliding-window KV once
// so Sparse Attention Phase A avoids 128x redundant per-query BF16->FP16 conversions).
int launch_convert_bf16_to_f16(uint64_t src_bf16, uint64_t dst_f16, size_t n_elems, Stream stream);

// Native Blackwell SM120a/SM121a 8-warp Split-D Tensor-Core Sparse Attention Prefill
// with fused inverse RoPE on the trailing 64 rope dims (hl=16, hd=512, rd_dim=64, window=128).
// Supports window-only (n_idx==0) and window + compressed FP4 KV (split-half E2M1 + E4M3FN 1x16).
// Optional wave-G17 fusions (zero quality loss):
// - fuse_q_rope: apply forward RoPE on Q dims 448..511 during Q load (skips standalone Q RoPE).
// - out_nvfp4_q4/sf: emit 4-group NVFP4 E2M1 + 128x4-swizzled UE4M3 scales directly for wo_a[0..3].
// - wsrc_f16: pre-converted FP16 WSRC buffer enabling cp.async.ca Phase A + 2x FP16-acc win_mq4.
int launch_dsv41_sparse_attn_prefill_sm120(
    uint64_t q_bf16, uint64_t wsrc_bf16, uint64_t wlo_i64, uint64_t comp_codes_u8,
    uint64_t comp_scales_u8, uint64_t idx_i64, uint64_t pos_i64, uint64_t sink_f32,
    uint64_t cos_f32, uint64_t sin_f32, uint64_t out_bf16, float scale, size_t rows,
    size_t h_stride, size_t wsrc_rows, size_t n_idx, Stream stream,
    bool fuse_q_rope = false, uint64_t out_nvfp4_q4 = 0, uint64_t out_nvfp4_sf = 0,
    uint64_t wsrc_f16 = 0, size_t out_h_stride = 0, size_t out_groups = 2,
    size_t out_nv_rows = 0);

// Pre-configures dynamic SMEM attribute for launch_dsv41_sparse_attn_decode_sm120 (call outside
// CUDA graph capture before capturing decode graphs).
int init_dsv41_sparse_attn_decode_sm120();

// Native Blackwell SM120a/SM121a 8-warp Split-D Tensor-Core Sparse Attention Decode
// (ring-buffer WBASE[r] + compressed FP4 CBASE[r] + fused inverse RoPE on trailing 64 dims).
// Supports 1-pass (n_splits=1, R>=16 or window-only) and tile-balanced split-K (n_splits=4..6,
// R=2..15) using existing rd.pm_/pl_/po_ buffers + fused merge/inv-RoPE epilogue.
int launch_dsv41_sparse_attn_decode_sm120(
    uint64_t q_bf16, uint64_t ring_bf16, uint64_t wlo_i64, uint64_t wbase_i64,
    uint64_t comp_codes_u8, uint64_t comp_scales_u8, uint64_t cbase_i64, uint64_t idx_i64,
    uint64_t pos_i64, uint64_t sink_f32, uint64_t cos_f32, uint64_t sin_f32, uint64_t out_bf16,
    float scale, size_t rows, size_t h_stride, size_t ring_rows, size_t n_idx, Stream stream,
    uint64_t pm_f32 = 0, uint64_t pl_f32 = 0, uint64_t po_f32 = 0, size_t n_splits = 1,
    bool fuse_q_rope = false);

// Compact i64 <-> u16/i32 index packing for SP=4 indexer AllGather (-1 <-> 0xFFFF / -1).
int launch_pack_i64_to_u16(uint64_t src_i64, uint64_t dst_u16, size_t n, Stream stream);
int launch_unpack_u16_to_i64(uint64_t src_u16, uint64_t dst_i64, size_t n, Stream stream);
int launch_pack_i64_to_i32(uint64_t src_i64, uint64_t dst_i32, size_t n, Stream stream);
int launch_unpack_i32_to_i64(uint64_t src_i32, uint64_t dst_i64, size_t n, Stream stream);

// Speculative B=1 tree helpers (lossless 2-branch verification):
// 1. Mask/restore a single global token ID in sharded FP32 logits [n_cols] on the owning rank.
//    tok_dev_i64 points to device int64_t token ID (100% CUDA-graph-safe!).
int launch_mask_logit_dev_f32(uint64_t logits_f32, size_t n_cols, size_t rank, uint64_t tok_dev_i64,
                              uint64_t saved_f32, int restore, Stream stream);

// 2. Exact FP32 online-softmax 4-split sparse attention for k_alt (1..2) alt-branch rows (hd=512).
//    Uses caller's preallocated split buffers pm/pl/po [k_alt, hl_stride, 4, (1/1/512)] for 64-CTA
//    full-SM saturation on GB10 (~0.2ms total across 40 layers).
//    tree_meta[0..7] (device i64): {base_pos, alt_ring_base, wbase, cbase1, cbase2,
//                                   comp_scratch1, comp_scratch2, unused}
int launch_dsv41_decode_tree_alt_attn(
    uint64_t q_bf16, uint64_t out_bf16, uint64_t ring_bf16, uint64_t comp_codes_u8,
    uint64_t comp_scales_u8, uint64_t idx_i64, uint64_t sink_f32, uint64_t tree_meta_i64,
    uint64_t pm_f32, uint64_t pl_f32, uint64_t po_f32, float scale, size_t k_alt, size_t hl,
    size_t h_stride, size_t hd, size_t window, size_t ring_rows, size_t n_idx, int ratio,
    Stream stream);

// 3. Single-launch 40-layer KV commit when alt branch wins (copies 1..2 accepted alt rows
//    from ring/comp/idx/raw scratch slots to the real sequence positions).
struct AltCommitLayer {
  uint64_t ring = 0;
  uint64_t comp_codes = 0;
  uint64_t comp_scales = 0;
  uint64_t idx_codes = 0;
  uint64_t idx_scales = 0;
  uint64_t raw_kv = 0;
  uint64_t raw_score = 0;
  int32_t ratio = 0;
  int32_t has_comp = 0;
  int32_t has_idx = 0;
  int32_t pad = 0;
};

int launch_dsv41_commit_alt_kv(uint64_t layers_dev, size_t n_layers, size_t accepted_alt,
                               int64_t base_pos, int64_t alt_ring_base, int64_t wbase,
                               int64_t ring_rows, int64_t cbase1, int64_t cbase2,
                               int64_t cscratch1, int64_t cscratch2, int64_t rbase,
                               int64_t raw_rows, size_t hd, size_t id, Stream stream);

// Single-kernel fused DSpark confidence projection (replaces 6 launches + 4 temp buffers):
// conf[s * steps + j] = dot(xc[s * n_stride + j, 0..d), confw[0..d))
//                     + dot(markov_embed[out_toks[s * ts + j], 0..mrank), confw[d..d+mrank))
int launch_dsv41_draft_conf_dot_bf16(uint64_t xc_bf16, uint64_t markov_embed_bf16,
                                     uint64_t out_toks_i64, uint64_t confw_f32, uint64_t conf_f32,
                                     size_t N, size_t steps, size_t n_stride, size_t ts, size_t d,
                                     size_t mrank, Stream stream);

}  // namespace bf::dsv41
