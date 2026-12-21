#pragma once

#include <cstddef>
#include <cstdint>

struct CUstream_st;

namespace bf::glm5 {

using Stream = CUstream_st*;

// glm_glue.cu launchers
void init_glm5_kernel_attrs();

void launch_embed_b16(uint64_t ids, uint64_t table, uint64_t out, uint32_t rows, uint32_t d,
                      uint32_t copies, Stream s);
void launch_stream_mean(uint64_t x, uint64_t out, uint32_t rows, uint32_t d, uint32_t hc, Stream s);
void launch_rmsnorm(uint64_t x, size_t x_stride, uint64_t w, uint64_t out, size_t o_stride,
                    uint64_t xs, float eps, uint32_t rows, uint32_t d, Stream s);
void launch_hc_pre(uint64_t x, uint64_t fn_w, uint64_t base, uint64_t scale, uint64_t norm_w,
                   uint64_t out, uint64_t xs, uint64_t post, uint64_t comb, uint64_t part,
                   float eps, float hc_eps, uint32_t iters, uint32_t rows, uint32_t d,
                   uint32_t hc, Stream s);
void launch_hc_post(uint64_t x, uint64_t xout, uint64_t g, uint64_t post, uint64_t comb,
                    uint32_t rows, uint32_t d, uint32_t world, Stream s);
void launch_swiglu(uint64_t gu, uint64_t out, uint64_t xs, float limit, uint32_t rows, uint32_t w,
                   Stream s);
void launch_router(uint64_t x, size_t x_stride, uint64_t w, uint64_t out, uint64_t part,
                   uint32_t rows, uint32_t d, uint32_t ne, Stream s);
void launch_topk(uint64_t logits, uint64_t bias, uint64_t pick, uint64_t wts, float scale,
                 uint32_t rows, uint32_t experts, uint32_t top_k, bool norm, uint64_t flat_pick,
                 Stream s);
void launch_combine_tail(uint64_t routed_y, uint64_t shared_y, uint64_t wts, uint64_t out,
                         uint32_t rows, uint32_t d, uint32_t slots, Stream s);
void launch_conv_shift(uint64_t conv, uint64_t proj, uint32_t keep, uint32_t proj_layer,
                       uint32_t proj_row, uint32_t layers, uint32_t c, Stream s);
void launch_top1_bf16(uint64_t logits_bf16, uint32_t rows, uint32_t n_cols, uint32_t col_base,
                      uint64_t out_pairs_u32, Stream s);
void launch_f32_to_bf16(uint64_t src_f32, uint64_t dst_bf16, size_t n, Stream s);
void launch_add_i32(uint64_t x_dev, int32_t a, uint64_t out_dev, Stream s);

// glm_ops.cu W8A16 (per-row symmetric INT8) dense projection launchers
void launch_quantize_bf16_to_w8a16_rowwise(uint64_t src_bf16, uint64_t dst_q_i8,
                                           uint64_t dst_scale_f32, uint32_t n, uint32_t k,
                                           Stream s);
void launch_gemv_w8a16_bf16(uint64_t x_bf16, uint32_t ldx, uint64_t w_q_i8,
                            uint64_t w_scale_f32, uint64_t y_out, uint32_t m, uint32_t n,
                            uint32_t k, bool out_f32, Stream s);
void launch_dequant_w8a16_to_bf16(uint64_t src_q_i8, uint64_t src_scale_f32,
                                  uint64_t dst_bf16, uint32_t n, uint32_t k, Stream s);

// Latent / MLA / DSA launchers (in glm_glue.cu + glm_ops.cu)
void launch_absorb_q(uint64_t q, uint64_t wk, uint64_t qa, uint32_t rows, uint32_t heads, Stream s);
void launch_expand_v(uint64_t ol, uint64_t wv, uint64_t out, uint32_t rows, uint32_t heads, Stream s);
void launch_lat_write(uint64_t lat, uint32_t lat_stride, uint64_t cache, uint64_t scales,
                      uint64_t pos_dev, uint32_t rows, uint32_t lw, Stream s);
void launch_dense_attn(uint64_t qa, uint64_t lc, uint64_t ls, uint64_t pos_dev,
                       uint64_t po, uint64_t pm, uint64_t pl, uint64_t out, uint64_t dummy_cnt,
                       uint32_t rows, uint32_t heads, uint32_t nch, float scale, Stream s);
void launch_sparse_attn(uint64_t qa, uint64_t lc, uint64_t ls, uint64_t tokens, uint64_t counts,
                        uint32_t width, uint64_t po, uint64_t pm, uint64_t pl, uint64_t out,
                        uint32_t rows, uint32_t heads, float scale, Stream s);
void launch_index_update(uint64_t k_raw, uint32_t k_stride, uint64_t gate, uint64_t ln_w,
                         uint64_t ln_b, uint64_t ape, uint64_t ik, uint64_t ig, uint64_t pk,
                         uint64_t pos_dev, uint32_t rows, uint32_t pool, Stream s);
void launch_select_tokens(uint64_t qi, uint64_t wts, uint32_t w_stride, uint64_t pk,
                          uint64_t pos_dev, uint32_t host_pos, uint32_t rows, uint32_t heads,
                          uint32_t d, uint32_t pool, uint32_t topk_pools, uint32_t np_max_cap,
                          uint64_t scores_buf, uint64_t bits_buf, uint64_t pools_buf,
                          uint64_t at_dev, uint64_t tokens_out, uint64_t counts_out, Stream s);

// glm_kda.cu launchers
void launch_kda_chain(uint32_t heads, uint64_t p, uint32_t p_stride, uint32_t b_off,
                      uint64_t ka, uint32_t a_stride, uint64_t kg, uint32_t g_stride,
                      uint64_t conv_state, uint64_t conv_w, uint64_t state_in,
                      uint64_t a_log, uint64_t dt_bias, uint64_t norm_w,
                      float eps, float lower, uint32_t rows,
                      uint64_t out, uint64_t state_out,
                      uint64_t k_save, uint64_t v_save, uint64_t g_save, uint64_t b_save,
                      bool wide, uint64_t q_tmp, uint64_t y_tmp, Stream s);
void launch_kda_replay_layers(uint32_t n_layers, uint32_t heads, uint64_t state_in,
                              size_t state_stride, uint64_t k_save, uint64_t v_save,
                              uint64_t g_save, uint64_t b_save, size_t kv_stride,
                              size_t b_stride, uint32_t rows, uint64_t state_out, Stream s);

// exl3_experts.cu launchers (mcg codebook=1, 4bpw)
struct Exl3LayerPod {
  uint64_t gate_ptrs = 0;  // int64[E]
  uint64_t up_ptrs = 0;    // int64[E]
  uint64_t down_ptrs = 0;  // int64[E]
  uint64_t gate_k2 = 0;    // int32[E]
  uint64_t up_k2 = 0;      // int32[E]
  uint64_t down_k2 = 0;    // int32[E]
  uint64_t suh_g = 0;      // fp16[E, D]
  uint64_t suh_u = 0;      // fp16[E, D]
  uint64_t svh_g = 0;      // fp16[E, I]
  uint64_t svh_u = 0;      // fp16[E, I]
  uint64_t suh_d = 0;      // fp16[E, I]
  uint64_t svh_d = 0;      // fp16[E, D]
  uint32_t experts = 288;
  uint32_t dims = 4096;
  uint32_t width = 1024;
  float limit = 10.0f;
  uint32_t gu_k2_mask = 0;    // bit k2 set for each width present in gate==up (4=2b, 6=3b, 8=4b)
  uint32_t down_k2_mask = 0;  // bit k2 set for each width present in down
  bool shared_input = false;  // true if all experts share identical gate/up suh rotation
};

size_t exl3_moe_scratch_bytes(uint32_t max_rows, uint32_t slots, uint32_t experts,
                              uint32_t dims, uint32_t width);
// Runs grouped EXL3 routed experts on flat picks [rows, slots] (slots=8) into per-slot FP32 y_out [rows, slots, D].
void launch_exl3_moe_slots(const Exl3LayerPod& l, uint64_t x_bf16, uint32_t x_stride,
                           uint64_t flat_picks_i32, uint32_t rows, uint32_t slots,
                           uint64_t scratch_base, uint64_t y_out_f32, Stream s);

// glm_dflash.cu launchers (DFlash2 drafter + Q4 group-32 fast draft GEMM)
void launch_df_tap(uint64_t x, uint64_t out, int32_t slot, uint32_t rows, Stream s);
void launch_df_ctx_kv(uint64_t kv, uint64_t kn, uint64_t pos_i64, uint64_t rings_u64,
                      int32_t layer, uint32_t n_rows, float eps, float theta, Stream s);
void launch_df_conv(uint64_t z, uint64_t dyn, int32_t which, uint64_t base, uint64_t out,
                    bool add, uint32_t m_rows, Stream s);
void launch_df_block_qkv(uint64_t qkv, int32_t ldq, uint64_t qn, uint64_t kn, uint64_t bpos_i32,
                         float eps, float theta, uint64_t q, uint64_t kb, uint64_t vb,
                         uint32_t m_rows, Stream s);
void launch_df_attn(uint64_t q, uint64_t kb, uint64_t vb, uint64_t rings_u64, uint64_t starts_i64,
                    uint64_t froms_i64, int32_t layer, float scale, uint64_t pm, uint64_t pl,
                    uint64_t pacc, uint64_t out, uint32_t n_streams, Stream s);
void launch_df_swiglu(uint64_t gu, uint64_t out, uint32_t m_rows, uint32_t ff, Stream s);
void launch_df_sumn(uint64_t g_f32, uint64_t out_bf16, uint32_t m_rows, uint32_t world, Stream s);
void launch_df_top16(uint64_t logits_bf16, uint32_t m_rows, uint32_t cols, uint32_t offset,
                     uint64_t pv, uint64_t pi, uint64_t out_i32, Stream s);
void launch_df_quantize_q4(uint64_t src_bf16, uint64_t dst_q, uint64_t dst_s, uint64_t dst_b,
                           uint32_t n, uint32_t k, Stream s);
void launch_df_q4_gemm(uint64_t x_bf16, uint64_t wq, uint64_t ws, uint64_t wb, uint64_t y_out,
                       uint32_t m, uint32_t n, uint32_t k, bool out_f32, Stream s);

}  // namespace bf::glm5
