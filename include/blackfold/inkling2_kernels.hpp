#pragma once

#include <cstddef>
#include <cstdint>

struct CUstream_st;

namespace bf::inkling2 {

using Stream = CUstream_st*;

inline constexpr uint32_t kAttnTileKeys = 64;
inline constexpr uint32_t kAttnTilePairs = 64;
inline constexpr uint32_t kAttnSlidingChunk = 256;
inline constexpr uint32_t kAttnGlobalChunk = 16384;
inline constexpr uint32_t kAttnGlobalSub = 1024;
inline constexpr uint32_t kAttnSubs = kAttnGlobalChunk / kAttnGlobalSub;
inline constexpr uint32_t kAttnSplitRows = 64;
inline constexpr uint32_t kAttnPromptPairs = 128;
inline constexpr uint32_t kAttnPromptThreads = 256;
inline constexpr uint32_t kAttnPromptSharedBytes = 3u * 2u * kAttnTileKeys * 128u * 2u;

// ABI-matched structs for ops.cu / attention.cu / modelopt.cu / loop_math.cu.
struct MixArgsPod {
  uint64_t blocks[8]{};
  uint64_t partial = 0;
  uint64_t query = 0;
  uint64_t norm[3]{};
  uint64_t out = 0;
  int32_t n_blocks = 0;
  int32_t partial_bf16 = 0;
  int32_t nq = 0;
  int32_t rows = 0;
  int32_t c = 0;
  float eps = 1e-6f;
};

struct ConvArgsPod {
  uint64_t x = 0;
  uint64_t state = 0;
  uint64_t w = 0;
  uint64_t dyn = 0;
  uint64_t base = 0;
  uint64_t resid = 0;
  uint64_t out = 0;
  uint64_t segs = 0;
  uint64_t hist = 0;
  int64_t part_stride = 0;
  int64_t state_stride = 0;
  int32_t parts = 1;
  int32_t x_bf16 = 0;
  int32_t round_in = 0;
  int32_t heads = 1;
  int32_t c = 0;
  int32_t rows = 0;
  int32_t mode = 0;
};

struct SegPod {
  int32_t row0 = 0;
  int32_t n = 0;
  int32_t p0 = 0;
  int32_t pad = 0;
  int64_t off = 0;
};

struct TilePod {
  int32_t seg = 0;
  int32_t m0 = 0;
};

struct ArArgsPod {
  uint64_t blocks[8]{};
  uint64_t partial = 0;
  uint64_t query = 0;
  uint64_t out = 0;
  int32_t n_blocks = 0;
  int32_t partial_bf16 = 0;
  int32_t nq = 0;
  int32_t rows = 0;
  int32_t c = 0;
  float eps = 1e-6f;
};

struct GateRolesPod {
  uint64_t h[3]{};
  uint64_t m[3]{};
  uint64_t down[3]{};
  uint64_t zeta[3]{};
  uint64_t forget[3]{};
  uint64_t gain[3]{};
  uint64_t out[3]{};
  int32_t c = 0;
  float eps = 1e-6f;
};

struct ModeloptWeightPod {
  uint64_t codes = 0;
  uint64_t scales = 0;
  uint64_t amax = 0;
  uint64_t den = 0;
  int64_t experts = 0;
  int64_t n = 0;
  int64_t k = 0;
  int32_t group = 16;
  int32_t format = 0;  // 0 = NVFP4, 1 = MXFP8
  int32_t row0 = 0;
  int32_t row_step = 1;
};

struct RewindSitePod {
  uint64_t state = 0;
  int64_t hist = 0;
  int64_t backup = 0;
  int32_t c = 0;
  int32_t pad = 0;
};

// ops.cu & rows.cu launchers
void launch_embed(uint64_t ids, uint64_t table, uint64_t norm, uint64_t out,
                  uint32_t rows, uint32_t c, float eps, Stream s);
void launch_mix(const MixArgsPod& a, Stream s);
void launch_mix_roles(const MixArgsPod roles[3], uint32_t n_roles, Stream s);
void launch_rowdot(uint64_t x, uint64_t w, uint64_t out, uint32_t rows, uint32_t j,
                   uint32_t c, bool out_bf16, bool sigmoid, Stream s);
void launch_topk(uint64_t scores, uint64_t bias, uint64_t pick, uint64_t wts,
                 uint32_t rows, uint32_t experts, uint32_t topk, float scale, Stream s);
void launch_conv(const ConvArgsPod& a, uint32_t streams, Stream s);
void launch_conv_backup(uint64_t sites_dev, uint64_t backup_dev, uint32_t n_sites,
                        uint32_t max_c, Stream s);
void launch_conv_rewind(uint64_t sites_dev, uint64_t backup_dev, uint64_t hist_dev,
                        uint32_t n_sites, uint32_t max_c, int32_t slot, int32_t row0,
                        int32_t n_keep, Stream s);
void launch_softcap(uint64_t x, size_t n, float cap, Stream s);
void launch_top1(uint64_t x, uint32_t rows, size_t stride, uint32_t n, uint32_t base,
                 uint64_t out_val, uint64_t out_id, Stream s);

// dspark.cu launchers (Inkling-2 Mini & Small DSpark MTP drafter)
void launch_mini_tap(uint64_t src_bf16, uint64_t taps_bf16, uint32_t rows, uint32_t channel,
                     uint32_t width, Stream s);
void launch_dsp_mix(uint64_t taps_bf16, uint64_t alpha_f32, uint64_t w_bf16, uint64_t out_bf16,
                    uint32_t rows, uint32_t taps_n, uint32_t c, float eps, Stream s);
void launch_dsp_addnorm(uint64_t resid_bf16, uint64_t parts_f32, int32_t nparts,
                        int64_t part_stride, uint64_t w_bf16, uint64_t out_bf16,
                        uint32_t rows, uint32_t c, float eps, Stream s);
void launch_dsp_qk(uint64_t x_bf16, uint64_t qw_bf16, uint64_t kw_bf16, uint64_t q_bf16,
                   uint64_t kc_bf16, uint64_t vc_bf16, int64_t ld, uint32_t rows,
                   int32_t hq, int32_t hk, int32_t ring, int32_t pos0, float eps,
                   float theta, Stream s);
void launch_dsp_qk_dev(uint64_t x_bf16, uint64_t qw_bf16, uint64_t kw_bf16, uint64_t q_bf16,
                       uint64_t kc_bf16, uint64_t vc_bf16, int64_t ld, uint32_t rows,
                       int32_t hq, int32_t hk, int32_t ring, uint64_t pos_dev, float eps,
                       float theta, Stream s);
void launch_dsp_attend(uint64_t q_bf16, uint64_t kc_bf16, uint64_t vc_bf16,
                       uint64_t po_f32, uint64_t pml_f32, uint64_t out_bf16,
                       int32_t T, int32_t hq, int32_t hk, int32_t ring,
                       int32_t lo, int32_t hi, float scale, Stream s);
void launch_dsp_attend_dev(uint64_t q_bf16, uint64_t kc_bf16, uint64_t vc_bf16,
                           uint64_t po_f32, uint64_t pml_f32, uint64_t out_bf16,
                           int32_t T, int32_t hq, int32_t hk, int32_t ring,
                           uint64_t pos_dev, int32_t win, int32_t grid_chunks,
                           float scale, Stream s);
void launch_dsp_fill_mask(uint64_t mask_bf16, uint64_t dst_bf16, uint32_t n_rows,
                          uint32_t width, Stream s);
void launch_dsp_silu(uint64_t gu_bf16, uint64_t out_bf16, uint32_t rows, uint32_t inter,
                     Stream s);
void launch_dsp_ctx(uint64_t hidden_bf16, uint64_t frnn_bf16, uint64_t w_bf16,
                    uint64_t bias_bf16, uint64_t out_f32, uint32_t rows, uint32_t c,
                    uint32_t r, Stream s);
void launch_dsp_rnn(uint64_t ctx_f32, uint64_t w_bf16, uint64_t w1_bf16, uint64_t walk_i32,
                    int32_t step_j, uint64_t state_bf16, uint64_t latent_bf16,
                    uint32_t r, uint32_t c, Stream s);
void launch_mini_hidden(uint64_t y_bf16, int64_t y_stride, uint64_t latent_bf16,
                        uint64_t w_bf16, uint64_t bias_bf16, uint64_t out_bf16,
                        uint32_t width, uint32_t rank, Stream s);
void launch_quantize_q4_g32(uint64_t src_bf16, uint64_t dst_q4, uint64_t dst_scales_f16,
                            uint32_t rows, uint32_t cols, Stream s);
void launch_dsp_unembed_q4(uint64_t x_bf16, uint64_t w_q4, uint64_t w_scales_f16,
                           uint64_t out_f32, uint32_t vocab, uint32_t cols, Stream s);

// Multi-rank EP/TP & utility kernels (in ops.cu)
void launch_filter_local_picks(uint64_t pick_i32, size_t count, int32_t e_start,
                               int32_t e_count, Stream s);
void launch_bf16_to_f32(uint64_t src_bf16, uint64_t dst_f32, size_t n, Stream s);
void launch_reduce_ranks_f32_to_bf16(uint64_t gathered_f32, uint64_t dst_bf16,
                                     size_t count, uint32_t world, Stream s);

// Optional online Q8_ROW (int8 + per-row f32 scale) dense attention & unembed compression (in ops.cu)
void launch_quantize_q8_row(uint64_t src_bf16, uint64_t dst_i8, uint64_t dst_scales_f32,
                            uint32_t rows, uint32_t cols, Stream s);
void launch_dequant_q8_row_to_bf16(uint64_t src_i8, uint64_t src_scales_f32, uint64_t dst_bf16,
                                   uint32_t rows, uint32_t cols, Stream s);
void launch_rowdot_q8_row(uint64_t x_bf16, uint64_t w_i8, uint64_t w_scales_f32, uint64_t out,
                          uint32_t rows, uint32_t n, uint32_t k, bool out_bf16, Stream s);

// attention.cu & prompt_attention.cu launchers
void launch_attn_prep(uint64_t q_raw, uint64_t k_raw, uint64_t v_raw, uint64_t rel_raw,
                      uint64_t q_scale, uint64_t rel_scale, uint64_t pos, uint64_t seg_of,
                      uint64_t segs, uint64_t q_out, uint64_t rel_out, uint64_t kc,
                      uint64_t vc, uint32_t rows, uint32_t heads, uint32_t kv_heads,
                      uint32_t ring, bool tau, float qk_clip, float rel_clip,
                      float log_floor, float log_alpha, float eps, Stream s);
void launch_rel_table(uint64_t rel, uint64_t proj, uint64_t tab,
                      uint32_t rows, uint32_t heads, Stream s);
void launch_attend(uint64_t q, uint64_t kc, uint64_t vc, uint64_t tab,
                   uint64_t segs, uint64_t tiles, uint64_t part_o, uint64_t part_ml,
                   uint64_t sink, uint64_t gate, uint64_t rpos, uint64_t out,
                   uint32_t rows, uint32_t heads, uint32_t kv_heads, uint32_t ring,
                   uint32_t window, uint32_t chunk, uint32_t stride, size_t part_slots,
                   uint32_t n_tiles, uint32_t streams, Stream s);

// modelopt.cu launchers
int query_modelopt_resident_blocks(int sm_count);
void launch_modelopt_moe(const ModeloptWeightPod& w13, const ModeloptWeightPod& w2,
                         uint64_t x, uint32_t x_stride, uint64_t pick, uint64_t wts,
                         uint64_t out, uint64_t scratch, uint32_t rows, uint32_t slots,
                         uint32_t experts, uint32_t hidden, uint32_t inter,
                         float gate_cap, float up_cap, int resident_blocks, Stream s);
size_t modelopt_scratch_bytes(uint32_t rows, uint32_t slots, uint32_t hidden, uint32_t inter);

// loop_math.cu launchers
void launch_loop_ar(const ArArgsPod& a, Stream s);
void launch_loop_messages(uint64_t bank0, uint64_t bank1, uint64_t qm, uint64_t kv,
                          uint64_t out_f32, uint32_t rows, uint32_t core_layers,
                          uint32_t c, float eps, Stream s);
void launch_loop_gate(uint64_t state_f32, uint64_t msg_f32, uint64_t down_bf16,
                      uint64_t forget_bf16, uint64_t gain_bf16, uint64_t zeta_bf16,
                      uint64_t out_f32, uint32_t rows, uint32_t c, float eps, Stream s);
void launch_loop_gate_roles(const GateRolesPod& g, uint32_t n_roles, uint32_t rows, Stream s);
void launch_loop_project_qkv(uint64_t uq, uint64_t uk, uint64_t uv,
                             uint64_t wq, uint64_t wk, uint64_t wv,
                             uint64_t rq, uint64_t rk, uint64_t rv,
                             uint32_t rows, uint32_t c, uint32_t q_width,
                             uint32_t kv_width, Stream s);
void launch_loop_round_bf16(uint64_t in_f32, uint64_t out_f32, size_t n, Stream s);

}  // namespace bf::inkling2
