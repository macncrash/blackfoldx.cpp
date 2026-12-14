// GLM-5.3-Flash's glue (the Python family's glue, latent, sparse and qmm) in CUDA, each with its Triton PTX math.
#include "glm_glue_norm.cuh"
#include "glm_glue_rows.cuh"
#include "glm_glue_hc.cuh"
#include "glm_glue_moe.cuh"
#include "glm_glue_router.cuh"
#include "glm_glue_latent.cuh"
#include "glm_glue_index.cuh"
#include "glm_glue_bmm.cuh"
#include "glm_glue_attn.cuh"
#include "glm_index_decode.cuh"
#include "blackfold/glm5_kernels.hpp"
#include <algorithm>
#include <cmath>

static __global__ void bf_glm5_f32_to_bf16(const float* __restrict__ src,
                                           __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

static __global__ void __launch_bounds__(1024) bf_glm5_top1_rows(const unsigned short* logits,
                                                                 int64_t n, unsigned lo,
                                                                 unsigned* out) {
    glm_pdl::enter();
    const int64_t r = blockIdx.x;
    glm_top1<false>(logits + r * n, n, lo, out + r * 2);
}

namespace bf::glm5 {

void launch_add_i32_internal(uint64_t x_dev, int32_t a, uint64_t out_dev, Stream s);
void launch_dsa_tokens_internal(uint64_t pools_dev, uint64_t pos_dev, int32_t topk_pools,
                                uint64_t tokens_out, uint64_t counts_out, int32_t pool,
                                uint32_t rows, Stream s);

static inline uint32_t cdiv(size_t a, size_t b) {
    return static_cast<uint32_t>((a + b - 1u) / b);
}

static inline uint32_t chunks_smem(uint32_t hb) {
    return (hb * 512u + 2u * 32u * 512u + hb * 32u) * 2u + (hb * 4u + 2u * hb) * 4u;
}

void init_exl3_kernel_attrs();

void init_glm5_kernel_attrs() {
    constexpr int smem16 = (16 * 512 + 2 * 32 * 512 + 16 * 32) * 2 + (16 * 4 + 2 * 16) * 4;
    constexpr int smem32 = (32 * 512 + 2 * 32 * 512 + 32 * 32) * 2 + (32 * 4 + 2 * 32) * 4;
    cudaFuncSetAttribute(tf_glm_chunks_16, cudaFuncAttributeMaxDynamicSharedMemorySize, smem16);
    cudaFuncSetAttribute(tf_glm_chunks_32, cudaFuncAttributeMaxDynamicSharedMemorySize, smem32);
    cudaFuncSetAttribute(tf_glm_chunks_16_fp8, cudaFuncAttributeMaxDynamicSharedMemorySize, smem16);
    cudaFuncSetAttribute(tf_glm_chunks_32_fp8, cudaFuncAttributeMaxDynamicSharedMemorySize, smem32);
    init_exl3_kernel_attrs();
}

void launch_embed_b16(uint64_t ids, uint64_t table, uint64_t out, uint32_t rows, uint32_t d,
                      uint32_t copies, Stream s) {
    tf_glm_embed_b16<<<dim3(rows, cdiv(d, 256u)), dim3(256), 0, s>>>(
        reinterpret_cast<const int*>(ids), reinterpret_cast<const __nv_bfloat16*>(table),
        reinterpret_cast<__nv_bfloat16*>(out), static_cast<int64_t>(d), static_cast<int>(copies));
}

void launch_stream_mean(uint64_t x, uint64_t out, uint32_t rows, uint32_t d, uint32_t hc, Stream s) {
    tf_glm_stream_mean<<<dim3(rows, cdiv(d, 1024u)), dim3(128), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out),
        static_cast<int64_t>(d), static_cast<int>(hc));
}

void launch_rmsnorm(uint64_t x, size_t x_stride, uint64_t w, uint64_t out, size_t o_stride,
                    uint64_t xs, float eps, uint32_t rows, uint32_t d, Stream s) {
    const int has_xs = xs != 0 ? 1 : 0;
    auto* px = reinterpret_cast<const __nv_bfloat16*>(x);
    auto* pw = reinterpret_cast<const __nv_bfloat16*>(w);
    auto* po = reinterpret_cast<__nv_bfloat16*>(out);
    auto* pxs = reinterpret_cast<float*>(xs);
    if (d == 4096u) {
        tf_glm_rmsnorm_4096<<<dim3(rows), dim3(256), 0, s>>>(px, static_cast<int64_t>(x_stride), pw, po, static_cast<int64_t>(o_stride), pxs, eps, has_xs);
    } else if (d == 1536u) {
        tf_glm_rmsnorm_1536<<<dim3(rows), dim3(128), 0, s>>>(px, static_cast<int64_t>(x_stride), pw, po, static_cast<int64_t>(o_stride), pxs, eps, has_xs);
    } else if (d == 512u) {
        tf_glm_rmsnorm_512<<<dim3(rows), dim3(128), 0, s>>>(px, static_cast<int64_t>(x_stride), pw, po, static_cast<int64_t>(o_stride), pxs, eps, has_xs);
    } else if (d == 2048u) {
        tf_glm_rmsnorm_2048<<<dim3(rows), dim3(128), 0, s>>>(px, static_cast<int64_t>(x_stride), pw, po, static_cast<int64_t>(o_stride), pxs, eps, has_xs);
    }
}

void launch_hc_pre(uint64_t x, uint64_t fn_w, uint64_t base, uint64_t scale, uint64_t norm_w,
                   uint64_t out, uint64_t xs, uint64_t post, uint64_t comb, uint64_t part,
                   float eps, float hc_eps, uint32_t iters, uint32_t rows, uint32_t d,
                   uint32_t hc, Stream s) {
    constexpr int kHcBlocks = 16;
    const int64_t wide = static_cast<int64_t>(hc) * static_cast<int64_t>(d);
    if (rows < 64u) {
        tf_glm_hc_partial8<<<dim3(rows, kHcBlocks), dim3(1024), 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(fn_w),
            reinterpret_cast<float*>(part), wide, kHcBlocks);
    } else {
        tf_glm_hc_partial<<<dim3(cdiv(rows, 4u), kHcBlocks), dim3(128), 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(fn_w),
            reinterpret_cast<float*>(part), wide, kHcBlocks, static_cast<int64_t>(rows));
    }
    tf_glm_hc_finish<<<dim3(rows), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const float*>(part),
        reinterpret_cast<const float*>(base), reinterpret_cast<const float*>(scale),
        reinterpret_cast<const __nv_bfloat16*>(norm_w), reinterpret_cast<__nv_bfloat16*>(out),
        reinterpret_cast<float*>(xs), reinterpret_cast<float*>(post), reinterpret_cast<float*>(comb),
        eps, hc_eps, kHcBlocks, static_cast<int>(iters));
}

void launch_hc_post(uint64_t x, uint64_t xout, uint64_t g, uint64_t post, uint64_t comb,
                    uint32_t rows, uint32_t d, uint32_t world, Stream s) {
    tf_glm_hc_post<<<dim3(rows, cdiv(d, 1024u)), dim3(128), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(xout),
        reinterpret_cast<const float*>(g), reinterpret_cast<const float*>(post),
        reinterpret_cast<const float*>(comb), static_cast<int64_t>(rows) * static_cast<int64_t>(d),
        static_cast<int64_t>(d), static_cast<int>(world));
}

void launch_swiglu(uint64_t gu, uint64_t out, uint64_t xs, float limit, uint32_t rows, uint32_t w,
                   Stream s) {
    if (w % 512u == 0u) {
        tf_glm_swiglu_512<<<dim3(rows, w / 512u), dim3(128), 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu), reinterpret_cast<__nv_bfloat16*>(out),
            reinterpret_cast<float*>(xs), limit, static_cast<int64_t>(w));
    } else {
        tf_glm_swiglu_64<<<dim3(rows, w / 64u), dim3(64), 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu), reinterpret_cast<__nv_bfloat16*>(out),
            reinterpret_cast<float*>(xs), limit, static_cast<int64_t>(w));
    }
}

void launch_router(uint64_t x, size_t x_stride, uint64_t w, uint64_t out, uint64_t part,
                   uint32_t rows, uint32_t d, uint32_t ne, Stream s) {
    constexpr int kKs = 8;
    constexpr uint32_t kSmem = 2u * (64u + 32u) * (64u + 8u) * 2u;
    tf_glm_router_tile<<<dim3(cdiv(rows, 64u), cdiv(ne, 32u), kKs), dim3(128), kSmem, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(w),
        reinterpret_cast<float*>(part), static_cast<int64_t>(rows), static_cast<int64_t>(x_stride),
        static_cast<int64_t>(d), static_cast<int64_t>(ne), kKs);
    const size_t total = static_cast<size_t>(rows) * ne;
    tf_glm_slice_sum<<<dim3(cdiv(total, 1024u)), dim3(128), 0, s>>>(
        reinterpret_cast<const float*>(part), reinterpret_cast<void*>(out),
        static_cast<int64_t>(total), kKs, 1);
}

void launch_topk(uint64_t logits, uint64_t bias, uint64_t pick, uint64_t wts, float scale,
                 uint32_t rows, uint32_t experts, uint32_t top_k, bool norm, uint64_t flat_pick,
                 Stream s) {
    tf_glm_topk<<<dim3(rows), dim3(32), 0, s>>>(
        reinterpret_cast<const float*>(logits), reinterpret_cast<const float*>(bias),
        reinterpret_cast<int*>(pick), reinterpret_cast<float*>(wts), scale,
        static_cast<int>(experts), static_cast<int>(top_k), norm ? 1 : 0,
        reinterpret_cast<int*>(flat_pick));
}

void launch_combine_tail(uint64_t routed_y, uint64_t shared_y, uint64_t wts, uint64_t out,
                         uint32_t rows, uint32_t d, uint32_t slots, Stream s) {
    tf_glm_combine_tail<<<dim3(rows, cdiv(d, 1024u)), dim3(128), 0, s>>>(
        reinterpret_cast<const float*>(routed_y), reinterpret_cast<const float*>(shared_y),
        reinterpret_cast<const float*>(wts), reinterpret_cast<float*>(out),
        static_cast<int64_t>(d), static_cast<int>(slots));
}

void launch_conv_shift(uint64_t conv, uint64_t proj, uint32_t keep, uint32_t proj_layer,
                       uint32_t proj_row, uint32_t layers, uint32_t c, Stream s) {
    tf_glm_conv_shift<<<dim3(layers, cdiv(c, 256u)), dim3(256), 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(conv), reinterpret_cast<const __nv_bfloat16*>(proj),
        static_cast<int64_t>(keep), static_cast<int64_t>(3u * c), static_cast<int64_t>(proj_layer),
        static_cast<int64_t>(proj_row), static_cast<int64_t>(c));
}

void launch_top1_bf16(uint64_t logits_bf16, uint32_t rows, uint32_t n_cols, uint32_t col_base,
                      uint64_t out_pairs_u32, Stream s) {
    bf_glm5_top1_rows<<<dim3(rows), dim3(1024), 0, s>>>(
        reinterpret_cast<const unsigned short*>(logits_bf16), static_cast<int64_t>(n_cols),
        static_cast<unsigned>(col_base), reinterpret_cast<unsigned*>(out_pairs_u32));
}

void launch_f32_to_bf16(uint64_t src_f32, uint64_t dst_bf16, size_t n, Stream s) {
    if (n == 0) return;
    bf_glm5_f32_to_bf16<<<dim3(cdiv(n, 256u)), dim3(256), 0, s>>>(
        reinterpret_cast<const float*>(src_f32), reinterpret_cast<__nv_bfloat16*>(dst_bf16), n);
}

void launch_absorb_q(uint64_t q, uint64_t wk, uint64_t qa, uint32_t rows, uint32_t heads, Stream s) {
    const uint32_t rb = (rows >= 64u) ? 64u : rows;
    tf_glm_absorb_q<<<dim3(heads, 512u / 32u, cdiv(rows, rb)), dim3(128), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(q), reinterpret_cast<const __nv_bfloat16*>(wk),
        reinterpret_cast<__nv_bfloat16*>(qa), static_cast<int64_t>(rows),
        static_cast<int64_t>(heads), static_cast<int64_t>(rb));
}

void launch_expand_v(uint64_t ol, uint64_t wv, uint64_t out, uint32_t rows, uint32_t heads, Stream s) {
    const uint32_t rb = (rows >= 64u) ? 64u : rows;
    tf_glm_expand_v<<<dim3(heads, 256u / 16u, cdiv(rows, rb)), dim3(128), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(ol), reinterpret_cast<const __nv_bfloat16*>(wv),
        reinterpret_cast<__nv_bfloat16*>(out), static_cast<int64_t>(rows),
        static_cast<int64_t>(heads), static_cast<int64_t>(rb));
}

void launch_lat_write(uint64_t lat, uint32_t lat_stride, uint64_t cache, uint64_t scales,
                      uint64_t pos_dev, uint32_t rows, uint32_t lw, Stream s) {
    if (scales != 0) {
        tf_glm_lat_write_fp8<<<dim3(rows), dim3(512), 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(lat), static_cast<int64_t>(lat_stride),
            reinterpret_cast<unsigned char*>(cache), reinterpret_cast<float*>(scales),
            reinterpret_cast<const int*>(pos_dev));
    } else {
        tf_glm_lat_write<<<dim3(rows), dim3(128), 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(lat), static_cast<int64_t>(lat_stride),
            reinterpret_cast<__nv_bfloat16*>(cache), reinterpret_cast<const int*>(pos_dev),
            static_cast<int64_t>(lw), nullptr, 0);
    }
}

static void launch_mla_chunks_and_merge(uint64_t qa, uint64_t lc, uint64_t ls, uint64_t pos_dev,
                                        uint64_t tokens, uint64_t counts, uint32_t width,
                                        uint64_t po, uint64_t pm, uint64_t pl, uint64_t out,
                                        uint32_t rows, uint32_t heads, uint32_t nch, float scale,
                                        bool sparse, Stream s) {
    const uint32_t hb = (rows >= 64u) ? 32u : 16u;
    const dim3 grid(rows, cdiv(heads, hb), nch);
    const uint32_t smem = chunks_smem(hb);
    const int sp = sparse ? 1 : 0;
    if (ls != 0) {
        if (hb == 32u) {
            tf_glm_chunks_32_fp8<<<grid, dim3(256), smem, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(qa), reinterpret_cast<const unsigned char*>(lc),
                reinterpret_cast<const float*>(ls), reinterpret_cast<const int*>(pos_dev),
                reinterpret_cast<const int*>(tokens), reinterpret_cast<const int*>(counts),
                reinterpret_cast<float*>(po), reinterpret_cast<float*>(pm), reinterpret_cast<float*>(pl),
                static_cast<int64_t>(rows), static_cast<int64_t>(heads), static_cast<int64_t>(width),
                scale, sp);
        } else {
            tf_glm_chunks_16_fp8<<<grid, dim3(256), smem, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(qa), reinterpret_cast<const unsigned char*>(lc),
                reinterpret_cast<const float*>(ls), reinterpret_cast<const int*>(pos_dev),
                reinterpret_cast<const int*>(tokens), reinterpret_cast<const int*>(counts),
                reinterpret_cast<float*>(po), reinterpret_cast<float*>(pm), reinterpret_cast<float*>(pl),
                static_cast<int64_t>(rows), static_cast<int64_t>(heads), static_cast<int64_t>(width),
                scale, sp);
        }
    } else {
        if (hb == 32u) {
            tf_glm_chunks_32<<<grid, dim3(256), smem, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(qa), reinterpret_cast<const __nv_bfloat16*>(lc),
                reinterpret_cast<const int*>(pos_dev), reinterpret_cast<const int*>(tokens),
                reinterpret_cast<const int*>(counts), reinterpret_cast<float*>(po),
                reinterpret_cast<float*>(pm), reinterpret_cast<float*>(pl),
                static_cast<int64_t>(rows), static_cast<int64_t>(heads), static_cast<int64_t>(width),
                scale, sp, nullptr, 0);
        } else {
            tf_glm_chunks_16<<<grid, dim3(256), smem, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(qa), reinterpret_cast<const __nv_bfloat16*>(lc),
                reinterpret_cast<const int*>(pos_dev), reinterpret_cast<const int*>(tokens),
                reinterpret_cast<const int*>(counts), reinterpret_cast<float*>(po),
                reinterpret_cast<float*>(pm), reinterpret_cast<float*>(pl),
                static_cast<int64_t>(rows), static_cast<int64_t>(heads), static_cast<int64_t>(width),
                scale, sp, nullptr, 0);
        }
    }
    tf_glm_merge<<<dim3(rows, heads), dim3(128), 0, s>>>(
        reinterpret_cast<const float*>(po), reinterpret_cast<const float*>(pm),
        reinterpret_cast<const float*>(pl), reinterpret_cast<__nv_bfloat16*>(out),
        reinterpret_cast<const int*>(counts), static_cast<int64_t>(rows),
        static_cast<int64_t>(heads), static_cast<int>(nch), sp);
}

void launch_dense_attn(uint64_t qa, uint64_t lc, uint64_t ls, uint64_t pos_dev,
                       uint64_t po, uint64_t pm, uint64_t pl, uint64_t out, uint64_t dummy_cnt,
                       uint32_t rows, uint32_t heads, uint32_t nch, float scale, Stream s) {
    launch_mla_chunks_and_merge(qa, lc, ls, pos_dev, 0, dummy_cnt, 0, po, pm, pl, out,
                                rows, heads, nch, scale, false, s);
}

void launch_sparse_attn(uint64_t qa, uint64_t lc, uint64_t ls, uint64_t tokens, uint64_t counts,
                        uint32_t width, uint64_t po, uint64_t pm, uint64_t pl, uint64_t out,
                        uint32_t rows, uint32_t heads, float scale, Stream s) {
    const uint32_t nch = cdiv(width, 512u);
    launch_mla_chunks_and_merge(qa, lc, ls, 0, tokens, counts, width, po, pm, pl, out,
                                rows, heads, nch, scale, true, s);
}

void launch_index_update(uint64_t k_raw, uint32_t k_stride, uint64_t gate, uint64_t ln_w,
                         uint64_t ln_b, uint64_t ape, uint64_t ik, uint64_t ig, uint64_t pk,
                         uint64_t pos_dev, uint32_t rows, uint32_t pool, Stream s) {
    tf_glm_index_write<<<dim3(rows), dim3(32), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_raw), static_cast<int64_t>(k_stride),
        reinterpret_cast<const float*>(gate), reinterpret_cast<const __nv_bfloat16*>(ln_w),
        reinterpret_cast<const __nv_bfloat16*>(ln_b), reinterpret_cast<__nv_bfloat16*>(ik),
        reinterpret_cast<__nv_bfloat16*>(ig), reinterpret_cast<const int*>(pos_dev),
        1e-6f, 0, nullptr);
    tf_glm_pool_keys<<<dim3(rows / pool + 2u), dim3(32), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(ik), reinterpret_cast<const __nv_bfloat16*>(ig),
        reinterpret_cast<const __nv_bfloat16*>(ape), reinterpret_cast<__nv_bfloat16*>(pk),
        reinterpret_cast<const int*>(pos_dev), static_cast<int64_t>(rows),
        nullptr, 0, static_cast<int>(pool));
}

void launch_select_tokens(uint64_t qi, uint64_t wts, uint32_t w_stride, uint64_t pk,
                          uint64_t pos_dev, uint32_t host_pos, uint32_t rows, uint32_t heads,
                          uint32_t d, uint32_t pool, uint32_t topk_pools, uint32_t np_max_cap,
                          uint64_t scores_buf, uint64_t bits_buf, uint64_t pools_buf,
                          uint64_t at_dev, uint64_t tokens_out, uint64_t counts_out, Stream s) {
    const size_t vis = (static_cast<size_t>(host_pos) + rows) / pool + 1u;
    size_t np = 1024u;
    while (np < vis && np < np_max_cap) np <<= 1u;
    np = std::min<size_t>(np, np_max_cap);

    const uint32_t b = std::min<uint32_t>(rows, 256u);
    const uint32_t loop = (rows >= 64u) ? 32u : 1u;
    const float scale = static_cast<float>(std::pow(static_cast<double>(d), -0.5));
    const float wscale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(heads)));

    for (uint32_t a = 0; a < rows; a += b) {
        const uint32_t n = std::min<uint32_t>(b, rows - a);
        uint64_t at = pos_dev;
        if (a > 0u) {
            launch_add_i32_internal(pos_dev, static_cast<int32_t>(a), at_dev, s);
            at = at_dev;
        }
        const size_t raw_cols = std::max<size_t>(topk_pools, (static_cast<size_t>(host_pos) + a + n) / pool);
        // For decode/verify windows (rows <= 16), round sc_cols up to 4096-pool (16K-token) buckets so CUDA graphs stay valid.
        const size_t bucket_cols = (rows <= 16u) ? (((raw_cols + 4095u) / 4096u) * 4096u) : raw_cols;
        const size_t sc_cols = std::min<size_t>(np, bucket_cols);
        const uint32_t nb = cdiv(sc_cols, 64u);
        tf_glm_scores<<<dim3(n, cdiv(nb, loop)), dim3(128), 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(qi + static_cast<uint64_t>(a) * heads * d * 2u),
            reinterpret_cast<const __nv_bfloat16*>(wts + static_cast<uint64_t>(a) * w_stride * 2u),
            static_cast<int64_t>(w_stride), reinterpret_cast<const __nv_bfloat16*>(pk),
            reinterpret_cast<float*>(scores_buf), reinterpret_cast<const int*>(at),
            static_cast<int64_t>(np), static_cast<int64_t>(nb), scale, wscale,
            static_cast<int64_t>(heads), static_cast<int>(loop), nullptr, 0,
            static_cast<int>(pool), 0, nullptr);

        uint64_t p_out = pools_buf + static_cast<uint64_t>(a) * topk_pools * 8u;
        const bool wide = (n <= 48u) && (np >= 4096u);
        if (wide && bits_buf != 0) {
            const size_t words = cdiv(np, 32u);
            const size_t last = sc_cols;
            const uint32_t ctas = (last <= 4096u) ? 0u : cdiv(last, 4096u);
            if (ctas > 0u) {
                tf_glm_dsel_scan<<<dim3(ctas, n), dim3(256), 0, s>>>(
                    reinterpret_cast<const float*>(scores_buf), static_cast<int64_t>(np),
                    reinterpret_cast<const int*>(at), static_cast<int>(topk_pools), 2048,
                    reinterpret_cast<uint32_t*>(bits_buf), static_cast<int64_t>(words),
                    static_cast<int>(pool));
            }
            tf_glm_dsel_merge<<<dim3(n), dim3(1024), 0, s>>>(
                reinterpret_cast<const float*>(scores_buf), reinterpret_cast<int64_t*>(p_out),
                static_cast<int64_t>(np), reinterpret_cast<const int*>(at),
                static_cast<int>(topk_pools), reinterpret_cast<const uint32_t*>(bits_buf),
                static_cast<int64_t>(words), nullptr, static_cast<int>(pool));
        } else if (wide) {
            tf_glm_select_rows_wide<<<dim3(n), dim3(1024), 0, s>>>(
                reinterpret_cast<const float*>(scores_buf), reinterpret_cast<int64_t*>(p_out),
                static_cast<int64_t>(np), reinterpret_cast<const int*>(at),
                static_cast<int>(topk_pools), static_cast<int>(pool));
        } else {
            tf_glm_select_rows<<<dim3(n), dim3(128), 0, s>>>(
                reinterpret_cast<const float*>(scores_buf), reinterpret_cast<int64_t*>(p_out),
                static_cast<int64_t>(np), reinterpret_cast<const int*>(at),
                static_cast<int>(topk_pools), static_cast<int>(pool));
        }
    }
    launch_dsa_tokens_internal(pools_buf, pos_dev, static_cast<int32_t>(topk_pools),
                               tokens_out, counts_out, static_cast<int32_t>(pool), rows, s);
}

}  // namespace bf::glm5
