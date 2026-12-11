// Flash-QSA Tensor-Core Prefill kernels for Blackwell (sm_120a / sm_121a) & Ampere+ (sm_80+).
//
// Replaces scalar 1-row-per-CTA qsa_attn_kernel + O(rows * H * max_attend) global probs buffer
// with:
//   1. qsa_tc_prep_kernel<FP8_KV>: exact bit-identical Q/K/indexer RMSNorm, partial RoPE / 3D mRoPE
//      + d_rope_delta, and BF16 / FP8-E4M3 KV + idx_k cache append.
//   2. Sparse Union-16 Block Indexer (only when cfg.budget > 0 && pos0 + rows > cfg.budget):
//      - qsa_tc_pool_idx_k_kernel: mean-pools C-token indexer blocks into k_idx_blk [active_blocks, ID].
//      - qsa_tc_union16_score_kernel: BF16 mma.m16n8k16 over (16-row query group x 32-block tile)
//        with ReLU head sum and warp-shuffle causal max-union across the 16 queries.
//      - qsa_tc_union16_select_kernel: exact 4-pass radix select per 16-row group (forcing all local
//        causal tail blocks holding [g_pos0 .. g_pos_end] into the selected set).
//   3. qsa_tc_flash_attn_kernel<FP8_KV>: FlashAttention-2 Split-D (4 warps x 64 dims, BQ=16, BKV=32)
//      using BF16 mma.m16n8k16 for both Q*K^T and P*V, online FP32 softmax, exact per-row causal
//      masking, XOR-swizzled bank-conflict-free SMEM (32.6 KB -> 3 CTAs/SM on GB10), pipelined
//      cp.async KV overlap, and fused hc_sigmoid output gating.
#include "blackfold/qwen4_qsa_tc.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "blackfold/qwen4_kernels.hpp"
#include "blackfold/qwen4_prefill_kernels.hpp"
#include "qwen4_ops.cuh"

namespace bf::qwen4 {

using namespace dev;

namespace {

constexpr int kInvalid = static_cast<int>(cudaErrorInvalidValue);
constexpr int kQsaTcMaxHeadDim = 512;
constexpr int kQsaTcMaxIndexDim = 256;
constexpr int kBQ = 16;
constexpr int kBKV = 32;

inline int last_error() { return static_cast<int>(cudaGetLastError()); }

inline unsigned blocks_for(long long n, int b) {
  return n > 0 ? static_cast<unsigned>((n + b - 1) / b) : 1u;
}

struct Carver {
  char* base;
  size_t off = 0;

  template <typename T>
  T* take(size_t count) {
    off = (off + 255u) & ~size_t(255u);
    T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
    off += count * sizeof(T);
    return p;
  }
};

inline bool qsa_tc_supported(const QsaConfig& c) {
  if (c.head_dim <= 0 || c.head_dim > 256 || (c.head_dim % 16) != 0) return false;
  if (c.budget > 0) {
    if (c.index_head_dim <= 0 || c.index_head_dim > kQsaTcMaxIndexDim || (c.index_head_dim % 16) != 0) {
      return false;
    }
  }
  return true;
}

inline int qsa_tc_max_blocks(int max_ctx, const QsaConfig& c) {
  return c.budget > 0 ? (max_ctx + c.compress_ratio - 1) / c.compress_ratio : 1;
}

inline int qsa_tc_max_sel_blks(const QsaConfig& c) {
  if (c.budget <= 0) return 1;
  const int C = c.compress_ratio;
  return c.budget / C + (kBQ + C - 1) / C + 2;
}

struct QsaTcWs {
  uint16_t* qn;              // [rows, H, D]
  uint16_t* iq;              // [rows, IH, ID]          (sparse only)
  uint16_t* k_idx_blk;       // [max_blocks, ID]        (sparse only)
  float* group_scores;       // [num_groups, max_blocks](sparse only)
  int32_t* group_sel_blks;   // [num_groups, max_sel_blks] (sparse only)
  int32_t* group_sel_cnt;    // [num_groups]            (sparse only)
};

QsaTcWs qsa_tc_carve(void* base, size_t* bytes, int rows, int max_ctx, const QsaConfig& c) {
  Carver cv{static_cast<char*>(base)};
  QsaTcWs w{};
  w.qn = cv.take<uint16_t>(static_cast<size_t>(rows) * c.heads * c.head_dim);
  if (c.budget > 0) {
    const int num_groups = (rows + kBQ - 1) / kBQ;
    const int max_blocks = qsa_tc_max_blocks(max_ctx, c);
    const int max_sel_blks = qsa_tc_max_sel_blks(c);
    w.iq = cv.take<uint16_t>(static_cast<size_t>(rows) * c.index_heads * c.index_head_dim);
    w.k_idx_blk = cv.take<uint16_t>(static_cast<size_t>(max_blocks) * c.index_head_dim);
    w.group_scores = cv.take<float>(static_cast<size_t>(num_groups) * max_blocks);
    w.group_sel_blks = cv.take<int32_t>(static_cast<size_t>(num_groups) * max_sel_blks);
    w.group_sel_cnt = cv.take<int32_t>(static_cast<size_t>(num_groups));
  }
  if (bytes) *bytes = cv.off;
  return w;
}

// =============================================================================================
// Step 1: Exact bit-identical Q/K/indexer RMSNorm + partial RoPE / 3D mRoPE + cache append
// =============================================================================================
struct QsaTcPrepArgs {
  const uint16_t* q_gate;
  const uint16_t* k_new;
  const uint16_t* v_new;
  const uint16_t* index_qk;
  const uint16_t* q_norm_w;
  const uint16_t* k_norm_w;
  const uint16_t* iq_norm_w;
  const uint16_t* ik_norm_w;
  uint16_t* k_cache_bf16;
  uint16_t* v_cache_bf16;
  uint8_t* k_cache_fp8;
  uint8_t* v_cache_fp8;
  float* k_scale;
  float* v_scale;
  uint16_t* ik_cache;
  uint16_t* qn;
  uint16_t* iq;
  const int32_t* mrope_pos;
  const int32_t* d_rope_delta;
  int pos0, max_ctx;
  int H, KV, D, rot, IH, ID;
  float theta, eps;
  int centered;
};

__device__ __forceinline__ float qsa_tc_norm_apply(float x, float rinv, const uint16_t* w, int d, int centered) {
  const float n = __fmul_rn(x, rinv);
  if (!w) return rbf(n);
  if (centered) return rbf(__fmul_rn(n, __fadd_rn(1.0f, bf2f(w[d]))));
  return rbf(__fmul_rn(rbf(n), bf2f(w[d])));
}

template <bool FP8_KV>
__global__ void __launch_bounds__(256) qsa_tc_prep_kernel(QsaTcPrepArgs a) {
  __shared__ float sm[kQsaTcMaxHeadDim];
  __shared__ float scratch[32];
  const int slot = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const int pos = a.pos0 + r;
  if (pos < 0 || pos >= a.max_ctx) return;

  const uint16_t* src = nullptr;
  const uint16_t* nw = nullptr;
  uint16_t* dst_bf16 = nullptr;
  uint8_t* dst_fp8 = nullptr;
  float* dst_sc = nullptr;
  int width = a.D;
  bool norm = true, rope = false, to_fp8 = false;

  if (slot < a.H) {
    src = a.q_gate + (static_cast<long long>(r) * a.H + slot) * 2 * a.D;
    nw = a.q_norm_w;
    dst_bf16 = a.qn + (static_cast<long long>(r) * a.H + slot) * a.D;
    rope = true;
  } else if (slot < a.H + a.KV) {
    const int kvh = slot - a.H;
    src = a.k_new + (static_cast<long long>(r) * a.KV + kvh) * a.D;
    nw = a.k_norm_w;
    if constexpr (FP8_KV) {
      dst_fp8 = a.k_cache_fp8 + (static_cast<long long>(kvh) * a.max_ctx + pos) * a.D;
      dst_sc = a.k_scale + static_cast<long long>(kvh) * a.max_ctx + pos;
      to_fp8 = true;
    } else {
      dst_bf16 = a.k_cache_bf16 + (static_cast<long long>(kvh) * a.max_ctx + pos) * a.D;
    }
    rope = true;
  } else if (slot < a.H + 2 * a.KV) {
    const int kvh = slot - a.H - a.KV;
    src = a.v_new + (static_cast<long long>(r) * a.KV + kvh) * a.D;
    if constexpr (FP8_KV) {
      dst_fp8 = a.v_cache_fp8 + (static_cast<long long>(kvh) * a.max_ctx + pos) * a.D;
      dst_sc = a.v_scale + static_cast<long long>(kvh) * a.max_ctx + pos;
      to_fp8 = true;
    } else {
      dst_bf16 = a.v_cache_bf16 + (static_cast<long long>(kvh) * a.max_ctx + pos) * a.D;
    }
    norm = false;
  } else if (slot < a.H + 2 * a.KV + a.IH) {
    const int ih = slot - a.H - 2 * a.KV;
    src = a.index_qk + (static_cast<long long>(r) * (a.IH + 1) + ih) * a.ID;
    nw = a.iq_norm_w;
    dst_bf16 = a.iq + (static_cast<long long>(r) * a.IH + ih) * a.ID;
    width = a.ID;
  } else {
    src = a.index_qk + (static_cast<long long>(r) * (a.IH + 1) + a.IH) * a.ID;
    nw = a.ik_norm_w;
    dst_bf16 = a.ik_cache + static_cast<long long>(pos) * a.ID;
    width = a.ID;
  }

  // V path (no RMSNorm).
  if (!norm) {
    if constexpr (FP8_KV) {
      float vreg[2] = {0.0f, 0.0f};
      float am = 0.0f;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int d = t + k * 256;
        if (d < width) {
          vreg[k] = bf2f(src[d]);
          am = fmaxf(am, fabsf(vreg[k]));
        }
      }
      am = block_max_serial(am, scratch);
      const float sc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
      const float inv_sc = __fdiv_rn(1.0f, sc);
      if (t == 0) *dst_sc = sc;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int d = t + k * 256;
        if (d < width) dst_fp8[d] = static_cast<uint8_t>(f_to_e4m3(__fmul_rn(vreg[k], inv_sc)));
      }
    } else {
      for (int d = t; d < width; d += 256) dst_bf16[d] = src[d];
    }
    return;
  }

  float ss = 0.0f;
  for (int d = t; d < width; d += 256) {
    const float v = bf2f(src[d]);
    ss = __fmaf_rn(v, v, ss);
  }
  ss = block_sum_serial(ss, scratch);
  const float rinv = rms_scale(ss, width, a.eps);
  for (int d = t; d < width; d += 256) sm[d] = qsa_tc_norm_apply(bf2f(src[d]), rinv, nw, d, a.centered);
  __syncthreads();

  const int half = a.rot / 2;
  const int32_t rope_delta = a.d_rope_delta ? *a.d_rope_delta : 0;

  if constexpr (FP8_KV) {
    float yreg[2] = {0.0f, 0.0f};
    float am = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int d = t + k * 256;
      if (d < width) {
        float y = sm[d];
        if (rope && d < a.rot) {
          const int i = (d < half) ? d : (d - half);
          const int32_t rpos = a.mrope_pos ? a.mrope_pos[r * 3 + (i % 3)] : (pos + rope_delta);
          const float inv_freq =
              __fdiv_rn(1.0f, powf(a.theta, __fdiv_rn(static_cast<float>(2 * i), static_cast<float>(a.rot))));
          const float ang = __fmul_rn(static_cast<float>(rpos), inv_freq);
          const float cv = rbf(cosf(ang)), sv = rbf(sinf(ang));
          const float partner = (d < half) ? -sm[d + half] : sm[d - half];
          y = rbf(__fadd_rn(rbf(__fmul_rn(y, cv)), rbf(__fmul_rn(partner, sv))));
        }
        yreg[k] = y;
        am = fmaxf(am, fabsf(y));
      }
    }
    if (to_fp8) {
      am = block_max_serial(am, scratch);
      const float sc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
      const float inv_sc = __fdiv_rn(1.0f, sc);
      if (t == 0) *dst_sc = sc;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int d = t + k * 256;
        if (d < width) dst_fp8[d] = static_cast<uint8_t>(f_to_e4m3(__fmul_rn(yreg[k], inv_sc)));
      }
    } else {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int d = t + k * 256;
        if (d < width) dst_bf16[d] = f2bf(yreg[k]);
      }
    }
  } else {
    for (int d = t; d < width; d += 256) {
      float y = sm[d];
      if (rope && d < a.rot) {
        const int i = (d < half) ? d : (d - half);
        const int32_t rpos = a.mrope_pos ? a.mrope_pos[r * 3 + (i % 3)] : (pos + rope_delta);
        const float inv_freq =
            __fdiv_rn(1.0f, powf(a.theta, __fdiv_rn(static_cast<float>(2 * i), static_cast<float>(a.rot))));
        const float ang = __fmul_rn(static_cast<float>(rpos), inv_freq);
        const float cv = rbf(cosf(ang)), sv = rbf(sinf(ang));
        const float partner = (d < half) ? -sm[d + half] : sm[d - half];
        y = rbf(__fadd_rn(rbf(__fmul_rn(y, cv)), rbf(__fmul_rn(partner, sv))));
      }
      dst_bf16[d] = f2bf(y);
    }
  }
}

// =============================================================================================
// Step 2: Sparse Union-16 Block Indexer
// =============================================================================================
// Step 2a: Mean-pool C-token indexer blocks into k_idx_blk [active_blocks, ID] (1 warp/block).
__global__ void __launch_bounds__(256) qsa_tc_pool_idx_k_kernel(const uint16_t* __restrict__ ikc,
                                                                uint16_t* __restrict__ k_idx_blk, int active_blocks,
                                                                int max_tok, int C, int ID) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = static_cast<int>(blockIdx.x) * 8 + warp;
  if (b >= active_blocks) return;

  const int t0 = b * C;
  const int t1 = min(b * C + C - 1, max_tok);
  const float cnt = static_cast<float>(t1 - t0 + 1);
  uint16_t* dst = k_idx_blk + static_cast<long long>(b) * ID;

  for (int d = lane; d < ID; d += 32) {
    float sum = 0.0f;
    for (int tok = t0; tok <= t1; ++tok) {
      sum = __fadd_rn(sum, bf2f(ikc[static_cast<long long>(tok) * ID + d]));
    }
    dst[d] = f2bf(__fdiv_rn(sum, cnt));
  }
}

// Step 2b: BF16 Tensor-Core Union-16 block scorer (1 CTA per (32-block tile, 16-row query group)).
// ID_STRIDE is 136 (ID <= 128) or 264 (ID <= 256) -> stride_u32 % 32 == 4 -> zero bank conflicts.
template <int ID_STRIDE>
__global__ void __launch_bounds__(128) qsa_tc_union16_score_kernel(const uint16_t* __restrict__ iq,
                                                                   const uint16_t* __restrict__ k_idx_blk,
                                                                   float* __restrict__ group_scores, int score_stride,
                                                                   int active_blocks, int rows, int pos0, int budget,
                                                                   int C, int IH, int ID) {
  alignas(16) __shared__ uint16_t s_Kblk[32][ID_STRIDE];
  alignas(16) __shared__ uint16_t s_Qidx[kBQ][ID_STRIDE];

  const int grp = blockIdx.y;
  const int b_tile = static_cast<int>(blockIdx.x) * 32;
  const int r0 = grp * kBQ;
  const int r_end = min(r0 + kBQ - 1, rows - 1);
  const int g_pos_end = pos0 + r_end;

  // Fully-dense groups (every row <= budget) do not use group_scores; groups straddling budget do.
  if (g_pos_end + 1 <= budget) return;
  const int b_tail_end = g_pos_end / C;
  if (b_tile > b_tail_end) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t_lane = lane & 3;

  // Cooperatively load K_idx_blk [b_tile .. b_tile + 31, 0..ID-1] once per CTA.
  const int chunks_per_row = ID >> 3;  // ID % 16 == 0
  const bool k_vec = aligned_to(k_idx_blk, 16);
  for (int idx = tid; idx < 32 * chunks_per_row; idx += 128) {
    const int rb = idx / chunks_per_row;
    const int c = idx - rb * chunks_per_row;
    const int b = b_tile + rb;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (b < active_blocks && b <= b_tail_end) {
      const uint16_t* src = k_idx_blk + static_cast<long long>(b) * ID + c * 8;
      if (k_vec) {
        v = __ldg(reinterpret_cast<const uint4*>(src));
      } else {
        uint16_t tmp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) tmp[i] = __ldg(src + i);
        v = *reinterpret_cast<const uint4*>(tmp);
      }
    }
    *reinterpret_cast<uint4*>(&s_Kblk[rb][c * 8]) = v;
  }

  float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const bool q_vec = aligned_to(iq, 16);

  for (int ih = 0; ih < IH; ++ih) {
    for (int idx = tid; idx < kBQ * chunks_per_row; idx += 128) {
      const int rq = idx / chunks_per_row;
      const int c = idx - rq * chunks_per_row;
      const int r = r0 + rq;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (r < rows) {
        const uint16_t* src = iq + (static_cast<long long>(r) * IH + ih) * ID + c * 8;
        if (q_vec) {
          v = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
          uint16_t tmp[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) tmp[i] = __ldg(src + i);
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&s_Qidx[rq][c * 8]) = v;
    }
    __syncthreads();

    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int kb_row = warp * 8 + g_lane;
    for (int k0 = 0; k0 < ID; k0 += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Qidx[g_lane][k0 + 2 * t_lane]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Qidx[g_lane + 8][k0 + 2 * t_lane]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Qidx[g_lane][k0 + 2 * t_lane + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Qidx[g_lane + 8][k0 + 2 * t_lane + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Kblk[kb_row][k0 + 2 * t_lane]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Kblk[kb_row][k0 + 2 * t_lane + 8]);
      mma_bf16_16816(dot, a0, a1, a2, a3, b0, b1);
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) score[i] = __fadd_rn(score[i], fmaxf(dot[i], 0.0f));
    __syncthreads();
  }

  // Causal max-union across the 16 query rows for each of the 8 blocks owned by this warp.
  const int b_even = b_tile + warp * 8 + 2 * t_lane;
  const int b_odd = b_even + 1;
  const int r_lo = r0 + g_lane;
  const int r_hi = r0 + g_lane + 8;
  const float neg_inf = -__int_as_float(0x7f800000);

  const bool v0 = (r_lo < rows) && (b_even <= (pos0 + r_lo) / C);
  const bool v1 = (r_lo < rows) && (b_odd <= (pos0 + r_lo) / C);
  const bool v2 = (r_hi < rows) && (b_even <= (pos0 + r_hi) / C);
  const bool v3 = (r_hi < rows) && (b_odd <= (pos0 + r_hi) / C);

  float m_even = fmaxf(v0 ? score[0] : neg_inf, v2 ? score[2] : neg_inf);
  float m_odd = fmaxf(v1 ? score[1] : neg_inf, v3 ? score[3] : neg_inf);

  // Reduce max across g_lane in 0..7 (same t_lane = lane & 3).
  m_even = fmaxf(m_even, __shfl_xor_sync(kFull, m_even, 4));
  m_even = fmaxf(m_even, __shfl_xor_sync(kFull, m_even, 8));
  m_even = fmaxf(m_even, __shfl_xor_sync(kFull, m_even, 16));
  m_odd = fmaxf(m_odd, __shfl_xor_sync(kFull, m_odd, 4));
  m_odd = fmaxf(m_odd, __shfl_xor_sync(kFull, m_odd, 8));
  m_odd = fmaxf(m_odd, __shfl_xor_sync(kFull, m_odd, 16));

  if (g_lane == 0) {
    float* out_row = group_scores + static_cast<long long>(grp) * score_stride;
    if (b_even <= b_tail_end && b_even < score_stride) out_row[b_even] = m_even;
    if (b_odd <= b_tail_end && b_odd < score_stride) out_row[b_odd] = m_odd;
  }
}

// Larger float -> larger key; NaN -> 0 (lowest); +0 == -0.  Max float (+inf) maps to 0xff800000u,
// strictly below the forced-tail sentinel 0xffffffffu.
__device__ __forceinline__ uint32_t qsa_tc_order_key(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0u;
  if ((u & 0x7fffffffu) == 0u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ int qsa_tc_block_excl_scan(int v, int* wsum, int& total) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int inc = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(kFull, inc, o);
    if (lane >= o) inc += n;
  }
  if (lane == 31) wsum[w] = inc;
  __syncthreads();
  if (w == 0) {
    int s = lane < nw ? wsum[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int n = __shfl_up_sync(kFull, s, o);
      if (lane >= o) s += n;
    }
    wsum[lane] = s;
  }
  __syncthreads();
  const int prefix = w > 0 ? wsum[w - 1] : 0;
  total = wsum[nw - 1];
  __syncthreads();
  return prefix + inc - v;
}

// Step 2c: Exact 4-pass radix select per 16-row group (1 CTA/group).
// Always forces all causal tail blocks [g_pos0/C .. g_pos_end/C] into the selected set and writes
// ascending block indices to group_sel_blks[grp, 0..K_sel).  Writes group_sel_cnt[grp] = -1 for
// dense groups.
__global__ void __launch_bounds__(512) qsa_tc_union16_select_kernel(const float* __restrict__ group_scores,
                                                                    int score_stride, int32_t* __restrict__ sel_blks,
                                                                    int max_sel_blks, int32_t* __restrict__ sel_cnt,
                                                                    int rows, int pos0, int budget, int C) {
  __shared__ unsigned hist[256];
  __shared__ int wsum[32];
  __shared__ unsigned s_prefix, s_mask;
  __shared__ int s_need;

  const int grp = blockIdx.x;
  const int tid = threadIdx.x;
  const int r0 = grp * kBQ;
  const int r_end = min(r0 + kBQ - 1, rows - 1);
  const int g_pos0 = pos0 + r0;
  const int g_pos_end = pos0 + r_end;

  if (g_pos_end + 1 <= budget) {
    if (tid == 0) sel_cnt[grp] = -1;  // dense
    return;
  }

  const int b_tail_start = g_pos0 / C;
  const int b_tail_end = g_pos_end / C;
  const int nb = b_tail_end + 1;
  const int n_tail = b_tail_end - b_tail_start + 1;
  // For groups straddling budget, anchor the extra local-tail allowance at budget/C so rows with
  // pos >= budget run sparse selection instead of attending past budget, while still forcing all
  // [b_tail_start .. b_tail_end] blocks so every row attends to its own causal block.
  const int b_sparse_start = max(b_tail_start, budget / C);
  const int K_sel = max(n_tail, budget / C + (b_tail_end - b_sparse_start));

  if (K_sel >= nb) {
    if (tid == 0) sel_cnt[grp] = -1;  // all blocks selected -> dense
    return;
  }

  const float* sc = group_scores + static_cast<long long>(grp) * score_stride;
  auto key_of = [&](int b) -> uint32_t {
    return (b >= b_tail_start) ? 0xffffffffu : qsa_tc_order_key(sc[b]);
  };

  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_need = K_sel;
  }
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0u;
    __syncthreads();
    const uint32_t prefix = s_prefix, mask = s_mask;
    for (int b = tid; b < nb; b += blockDim.x) {
      const uint32_t k = key_of(b);
      if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      unsigned cum = 0u;
      const unsigned need = static_cast<unsigned>(s_need);
      for (int bin = 255; bin >= 0; --bin) {
        const unsigned hcount = hist[bin];
        if (cum + hcount >= need) {
          s_need = static_cast<int>(need - cum);
          s_prefix = prefix | (static_cast<uint32_t>(bin) << shift);
          s_mask = mask | (255u << shift);
          break;
        }
        cum += hcount;
      }
    }
    __syncthreads();
  }

  const uint32_t T = s_prefix;
  const int take_eq = s_need;
  int32_t* out = sel_blks + static_cast<long long>(grp) * max_sel_blks;
  int carry_eq = 0, carry_sel = 0;
  for (int base = 0; base < nb; base += blockDim.x) {
    const int b = base + tid;
    const uint32_t k = (b < nb) ? key_of(b) : 0u;
    const int eq = (b < nb && k == T) ? 1 : 0;
    int tot_eq = 0, tot_sel = 0;
    const int eq_rank = carry_eq + qsa_tc_block_excl_scan(eq, wsum, tot_eq);
    const int s = (b < nb && (k > T || (eq && eq_rank < take_eq))) ? 1 : 0;
    const int idx = carry_sel + qsa_tc_block_excl_scan(s, wsum, tot_sel);
    if (s) out[idx] = b;
    carry_eq += tot_eq;
    carry_sel += tot_sel;
  }
  if (tid == 0) sel_cnt[grp] = K_sel;
}

// =============================================================================================
// Step 3: FlashAttention-2 Split-D BF16 Tensor-Core Attention (BQ = 16, BKV = 32, 4 warps x 64d)
// =============================================================================================
// XOR-swizzled index into a [32, 256] BF16 SMEM tile:
//   - 16-byte (8-BF16) chunk c16 = col >> 3 is XOR-swizzled by (row & 7).
//   - Preserves 16-byte alignment for cp.async16 / uint4 writes (col % 8 == 0).
//   - Preserves consecutive pairs (col, col + 1) for even col (Q*K^T uint32_t B loads).
//   - Zero SMEM bank conflicts across cooperative loads, Q*K^T reads, and P*V reads.
__device__ __forceinline__ int kv_swz_offset(int row, int col) {
  const int c16 = (col >> 3) ^ (row & 7);
  return (row << 8) + (c16 << 3) + (col & 7);
}

__device__ __forceinline__ uint4 decode_fp8x8_to_bf16x8(const uint8_t* p, bool vec8) {
  uint2 u;
  if (vec8) {
    u = __ldg(reinterpret_cast<const uint2*>(p));
  } else {
    uint8_t b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = __ldg(p + i);
    u.x = uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
    u.y = uint32_t(b[4]) | (uint32_t(b[5]) << 8) | (uint32_t(b[6]) << 16) | (uint32_t(b[7]) << 24);
  }
  uint4 r;
  r.x = e4m3x2_to_bf16x2(u.x);
  r.y = e4m3x2_to_bf16x2(u.x >> 16);
  r.z = e4m3x2_to_bf16x2(u.y);
  r.w = e4m3x2_to_bf16x2(u.y >> 16);
  return r;
}

struct QsaTcSmSP {
  float S_part[4][kBQ][40];
  uint16_t P[kBQ][40];
};

union QsaTcSmA {
  uint16_t K[kBKV * 256];
  QsaTcSmSP sp;
};

template <bool FP8_KV>
__global__ void __launch_bounds__(128) qsa_tc_flash_attn_kernel(
    const uint16_t* __restrict__ qn, const uint16_t* __restrict__ q_gate, const void* __restrict__ kc_raw,
    const void* __restrict__ vc_raw, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int32_t* __restrict__ group_sel_blks, int max_sel_blks, const int32_t* __restrict__ group_sel_cnt,
    uint16_t* __restrict__ out, int rows, int pos0, int max_ctx, int C, int H, int KV, int D) {
  // Union A (16,384 B): s_K[32][256] BF16 during Q*K^T; then S_part[4][16][40] (10,240 B) + P[16][40] (1,280 B).
  // Buffer B (16,384 B): s_V[32][256] BF16 (pipelined cp.async overlap for BF16 KV).
  // Total SMEM: 33,344 B (~32.6 KB) -> 3 CTAs/SM on Blackwell SM 12.x (100 KB SMEM).
  alignas(16) __shared__ QsaTcSmA sm_a;
  alignas(16) __shared__ uint16_t sm_V[kBKV * 256];
  __shared__ int s_tok[kBKV];
  __shared__ float s_kscale[kBKV];
  __shared__ float s_vscale[kBKV];
  __shared__ float s_m[kBQ];
  __shared__ float s_l[kBQ];
  __shared__ float s_alpha[kBQ];

  const int h = static_cast<int>(blockIdx.x);
  const int num_groups = static_cast<int>(gridDim.y);
  // Reverse group scheduling so longest causal groups launch first (better wave tail balance).
  const int grp = num_groups - 1 - static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t_lane = lane & 3;

  const int r0 = grp * kBQ;
  const int r_end = min(r0 + kBQ - 1, rows - 1);
  const int g_pos_end = pos0 + r_end;

  const int kvh = h / (H / KV);
  const float scale = __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(D)));
  const float neg_inf = -__int_as_float(0x7f800000);

  if (tid < kBQ) {
    s_m[tid] = neg_inf;
    s_l[tid] = 0.0f;
  }

  // Load this warp's Q[16, 64] slice permanently into 16 u32 registers (zero s_Q SMEM).
  const int d_warp = warp * 64;
  const int r_lo = r0 + g_lane;
  const int r_hi = r0 + g_lane + 8;
  uint32_t q_reg[4][4];
  const uint16_t* q_lo_ptr = (r_lo < rows) ? (qn + (static_cast<long long>(r_lo) * H + h) * D) : nullptr;
  const uint16_t* q_hi_ptr = (r_hi < rows) ? (qn + (static_cast<long long>(r_hi) * H + h) * D) : nullptr;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int d0 = d_warp + ks * 16 + 2 * t_lane;
    const int d1 = d0 + 8;
    if (d0 < D) {
      q_reg[ks][0] = q_lo_ptr ? *reinterpret_cast<const uint32_t*>(q_lo_ptr + d0) : 0u;
      q_reg[ks][1] = q_hi_ptr ? *reinterpret_cast<const uint32_t*>(q_hi_ptr + d0) : 0u;
      q_reg[ks][2] = q_lo_ptr ? *reinterpret_cast<const uint32_t*>(q_lo_ptr + d1) : 0u;
      q_reg[ks][3] = q_hi_ptr ? *reinterpret_cast<const uint32_t*>(q_hi_ptr + d1) : 0u;
    } else {
      q_reg[ks][0] = 0u;
      q_reg[ks][1] = 0u;
      q_reg[ks][2] = 0u;
      q_reg[ks][3] = 0u;
    }
  }

  // FP32 output accumulator O[16, 64] per warp (8 N-tiles x 4 floats = 32 registers).
  float o_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    o_acc[nt][0] = 0.0f;
    o_acc[nt][1] = 0.0f;
    o_acc[nt][2] = 0.0f;
    o_acc[nt][3] = 0.0f;
  }

  const bool is_sparse = (group_sel_cnt != nullptr) && (group_sel_cnt[grp] > 0);
  const int32_t* sel_blks = is_sparse ? (group_sel_blks + static_cast<long long>(grp) * max_sel_blks) : nullptr;
  const int total_kv = is_sparse ? (group_sel_cnt[grp] * C) : (g_pos_end + 1);
  const int num_tiles = (total_kv + kBKV - 1) / kBKV;

  const uint16_t* kb_bf16 =
      FP8_KV ? nullptr : (static_cast<const uint16_t*>(kc_raw) + static_cast<long long>(kvh) * max_ctx * D);
  const uint16_t* vb_bf16 =
      FP8_KV ? nullptr : (static_cast<const uint16_t*>(vc_raw) + static_cast<long long>(kvh) * max_ctx * D);
  const uint8_t* kb_fp8 =
      FP8_KV ? (static_cast<const uint8_t*>(kc_raw) + static_cast<long long>(kvh) * max_ctx * D) : nullptr;
  const uint8_t* vb_fp8 =
      FP8_KV ? (static_cast<const uint8_t*>(vc_raw) + static_cast<long long>(kvh) * max_ctx * D) : nullptr;
  const float* ksb = FP8_KV ? (k_scale + static_cast<long long>(kvh) * max_ctx) : nullptr;
  const float* vsb = FP8_KV ? (v_scale + static_cast<long long>(kvh) * max_ctx) : nullptr;

  const bool k_vec16 = !FP8_KV && aligned_to(kb_bf16, 16) && ((D & 7) == 0);
  const bool v_vec16 = !FP8_KV && aligned_to(vb_bf16, 16) && ((D & 7) == 0);
  const bool k_vec8 = FP8_KV && aligned_to(kb_fp8, 8) && ((D & 7) == 0);
  const bool v_vec8 = FP8_KV && aligned_to(vb_fp8, 8) && ((D & 7) == 0);

  for (int ti = 0; ti < num_tiles; ++ti) {
    // 1. Resolve the 32 token positions (and FP8 per-token scales) for this KV tile.
    if (tid < kBKV) {
      const int idx = ti * kBKV + tid;
      int tok = -1;
      if (idx < total_kv) {
        if (is_sparse) {
          const int blk = sel_blks[idx / C];
          tok = blk * C + (idx % C);
          if (tok > g_pos_end) tok = -1;
        } else {
          tok = idx;
        }
      }
      s_tok[tid] = tok;
      if constexpr (FP8_KV) {
        s_kscale[tid] = (tok >= 0) ? __ldg(ksb + tok) : 0.0f;
        s_vscale[tid] = (tok >= 0) ? __ldg(vsb + tok) : 0.0f;
      }
    }
    __syncthreads();

    // 2. Cooperatively stage K into sm_a.K (and issue pipelined cp.async of V into sm_V for BF16).
    if constexpr (!FP8_KV) {
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int row = idx >> 5;
        const int col = (idx & 31) << 3;
        const int tok = s_tok[row];
        uint16_t* dst = &sm_a.K[kv_swz_offset(row, col)];
        if (tok >= 0 && col < D) {
          const uint16_t* src = kb_bf16 + static_cast<long long>(tok) * D + col;
          if (k_vec16) {
            cp_async16(dst, src);
          } else {
            uint16_t tmp[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) tmp[i] = __ldg(src + i);
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tmp);
          }
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      cp_async_commit();  // Group 0: K

#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int row = idx >> 5;
        const int col = (idx & 31) << 3;
        const int tok = s_tok[row];
        uint16_t* dst = &sm_V[kv_swz_offset(row, col)];
        if (tok >= 0 && col < D) {
          const uint16_t* src = vb_bf16 + static_cast<long long>(tok) * D + col;
          if (v_vec16) {
            cp_async16(dst, src);
          } else {
            uint16_t tmp[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) tmp[i] = __ldg(src + i);
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tmp);
          }
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      cp_async_commit();  // Group 1: V
      cp_async_wait<1>(); // Wait for K while V stays in flight during Q*K^T + softmax
      __syncthreads();
    } else {
      // FP8 KV: decode raw E4M3 -> exact BF16 into sm_a.K (k_scale applied in FP32 after Q*K^T).
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int row = idx >> 5;
        const int col = (idx & 31) << 3;
        const int tok = s_tok[row];
        uint16_t* dst = &sm_a.K[kv_swz_offset(row, col)];
        if (tok >= 0 && col < D) {
          *reinterpret_cast<uint4*>(dst) =
              decode_fp8x8_to_bf16x8(kb_fp8 + static_cast<long long>(tok) * D + col, k_vec8);
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();
    }

    // 3. Q * K^T partial dot products (16x32 per warp over warp's 64 D-columns: 16 MMAs/warp).
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      acc[nt][0] = 0.0f;
      acc[nt][1] = 0.0f;
      acc[nt][2] = 0.0f;
      acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int col0 = d_warp + ks * 16 + 2 * t_lane;
      const int col1 = col0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int row_k = nt * 8 + g_lane;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_a.K[kv_swz_offset(row_k, col0)]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_a.K[kv_swz_offset(row_k, col1)]);
        mma_bf16_16816(acc[nt], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1);
      }
    }

    // All warps finish reading sm_a.K before reusing sm_a for S_part + P.
    __syncthreads();

    // 4. Write partial dots to sm_a.sp.S_part using bank-conflict-free float2 stores (stride 40).
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 8 + 2 * t_lane;
      *reinterpret_cast<float2*>(&sm_a.sp.S_part[warp][g_lane][c0]) = make_float2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<float2*>(&sm_a.sp.S_part[warp][g_lane + 8][c0]) = make_float2(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();

    // 5. Online FP32 softmax + exact per-row causal mask: each warp handles 4 rows x 32 keys.
    {
      const int tok_j = s_tok[lane];
      const float ksc_j = FP8_KV ? s_kscale[lane] : 1.0f;
      const float vsc_j = FP8_KV ? s_vscale[lane] : 1.0f;
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int q = warp * 4 + rr;
        const int q_row = r0 + q;
        const int q_pos = pos0 + q_row;
        float s = neg_inf;
        if (q_row < rows && tok_j >= 0 && tok_j <= q_pos) {
          const float dot = __fadd_rn(__fadd_rn(sm_a.sp.S_part[0][q][lane], sm_a.sp.S_part[1][q][lane]),
                                      __fadd_rn(sm_a.sp.S_part[2][q][lane], sm_a.sp.S_part[3][q][lane]));
          s = FP8_KV ? __fmul_rn(__fmul_rn(dot, ksc_j), scale) : __fmul_rn(dot, scale);
        }
        const float tile_max = warp_max(s);
        const float m_old = s_m[q];
        const float m_new = fmaxf(m_old, tile_max);
        float alpha = 1.0f;
        float p = 0.0f;
        if (m_new > neg_inf) {
          alpha = (m_old > neg_inf) ? expf(__fsub_rn(m_old, m_new)) : 0.0f;
          // Compare against neg_inf directly so corrupted NaN scores propagate instead of zeroing.
          p = (s == neg_inf) ? 0.0f : expf(__fsub_rn(s, m_new));
        } else if (s != neg_inf) {
          // Propagate NaN even if every unmasked score in the tile is NaN (fmaxf ignores NaN).
          p = s;
        }
        // In BF16 KV mode, match s_l to the BF16 P weights consumed by the P*V MMA.
        if constexpr (!FP8_KV) {
          p = rbf(p);
        }
        const float row_sum = warp_sum(p);
        if (lane == 0) {
          s_alpha[q] = alpha;
          s_m[q] = m_new;
          s_l[q] = __fmaf_rn(s_l[q], alpha, row_sum);
        }
        // For FP8 KV, fold v_scale[tok_j] into P[q, lane] before BF16 cast so V stays exact E4M3.
        const float p_v = FP8_KV ? __fmul_rn(p, vsc_j) : p;
        sm_a.sp.P[q][lane] = f2bf(p_v);
      }
    }

    // Complete V staging (BF16: finish cp.async group 1; FP8: decode E4M3 -> exact BF16).
    if constexpr (!FP8_KV) {
      cp_async_wait<0>();
    } else {
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int row = idx >> 5;
        const int col = (idx & 31) << 3;
        const int tok = s_tok[row];
        uint16_t* dst = &sm_V[kv_swz_offset(row, col)];
        if (tok >= 0 && col < D) {
          *reinterpret_cast<uint4*>(dst) =
              decode_fp8x8_to_bf16x8(vb_fp8 + static_cast<long long>(tok) * D + col, v_vec8);
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    __syncthreads();

    // 6. Rescale running O accumulators by online-softmax alpha and accumulate P * V (16 MMAs/warp).
    const float alpha_lo = s_alpha[g_lane];
    const float alpha_hi = s_alpha[g_lane + 8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o_acc[nt][0] = __fmul_rn(o_acc[nt][0], alpha_lo);
      o_acc[nt][1] = __fmul_rn(o_acc[nt][1], alpha_lo);
      o_acc[nt][2] = __fmul_rn(o_acc[nt][2], alpha_hi);
      o_acc[nt][3] = __fmul_rn(o_acc[nt][3], alpha_hi);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_base = ks * 16;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a.sp.P[g_lane][k_base + 2 * t_lane]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a.sp.P[g_lane + 8][k_base + 2 * t_lane]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a.sp.P[g_lane][k_base + 2 * t_lane + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a.sp.P[g_lane + 8][k_base + 2 * t_lane + 8]);
      const int r0_v = k_base + 2 * t_lane;
      const int r1_v = r0_v + 1;
      const int r2_v = r0_v + 8;
      const int r3_v = r0_v + 9;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = d_warp + nt * 8 + g_lane;
        const uint32_t b0 = uint32_t(sm_V[kv_swz_offset(r0_v, col)]) |
                            (uint32_t(sm_V[kv_swz_offset(r1_v, col)]) << 16);
        const uint32_t b1 = uint32_t(sm_V[kv_swz_offset(r2_v, col)]) |
                            (uint32_t(sm_V[kv_swz_offset(r3_v, col)]) << 16);
        mma_bf16_16816(o_acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }

    __syncthreads();
  }

  // 7. Epilogue: normalize O / l_i, apply fused hc_sigmoid(q_gate), write BF16 output.
  const float l_lo = s_l[g_lane];
  const float l_hi = s_l[g_lane + 8];
  const float inv_l_lo = (r_lo < rows && l_lo != 0.0f) ? __fdiv_rn(1.0f, l_lo) : 0.0f;
  const float inv_l_hi = (r_hi < rows && l_hi != 0.0f) ? __fdiv_rn(1.0f, l_hi) : 0.0f;

  const long long grow_lo = (static_cast<long long>(r_lo) * H + h) * 2 * D + D;
  const long long grow_hi = (static_cast<long long>(r_hi) * H + h) * 2 * D + D;
  const long long orow_lo = (static_cast<long long>(r_lo) * H + h) * D;
  const long long orow_hi = (static_cast<long long>(r_hi) * H + h) * D;
  const bool gate_vec4 = aligned_to(q_gate, 4);
  const bool out_vec4 = aligned_to(out, 4);

#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int d0 = d_warp + nt * 8 + 2 * t_lane;
    if (d0 >= D) continue;
    if (r_lo < rows) {
      const uint16_t* gp_ptr = q_gate + grow_lo + d0;
      const uint32_t gp = gate_vec4 ? *reinterpret_cast<const uint32_t*>(gp_ptr)
                                    : (uint32_t(gp_ptr[0]) | (uint32_t(gp_ptr[1]) << 16));
      const float o0 = rbf(__fmul_rn(o_acc[nt][0], inv_l_lo));
      const float o1 = rbf(__fmul_rn(o_acc[nt][1], inv_l_lo));
      const float sg0 = rbf(hc_sigmoid(bf2f(static_cast<uint16_t>(gp & 0xffffu))));
      const float sg1 = rbf(hc_sigmoid(bf2f(static_cast<uint16_t>(gp >> 16))));
      const uint16_t b0 = f2bf(__fmul_rn(o0, sg0));
      const uint16_t b1 = f2bf(__fmul_rn(o1, sg1));
      uint16_t* op = out + orow_lo + d0;
      if (out_vec4) {
        *reinterpret_cast<uint32_t*>(op) = uint32_t(b0) | (uint32_t(b1) << 16);
      } else {
        op[0] = b0;
        op[1] = b1;
      }
    }
    if (r_hi < rows) {
      const uint16_t* gp_ptr = q_gate + grow_hi + d0;
      const uint32_t gp = gate_vec4 ? *reinterpret_cast<const uint32_t*>(gp_ptr)
                                    : (uint32_t(gp_ptr[0]) | (uint32_t(gp_ptr[1]) << 16));
      const float o2 = rbf(__fmul_rn(o_acc[nt][2], inv_l_hi));
      const float o3 = rbf(__fmul_rn(o_acc[nt][3], inv_l_hi));
      const float sg2 = rbf(hc_sigmoid(bf2f(static_cast<uint16_t>(gp & 0xffffu))));
      const float sg3 = rbf(hc_sigmoid(bf2f(static_cast<uint16_t>(gp >> 16))));
      const uint16_t b2 = f2bf(__fmul_rn(o2, sg2));
      const uint16_t b3 = f2bf(__fmul_rn(o3, sg3));
      uint16_t* op = out + orow_hi + d0;
      if (out_vec4) {
        *reinterpret_cast<uint32_t*>(op) = uint32_t(b2) | (uint32_t(b3) << 16);
      } else {
        op[0] = b2;
        op[1] = b3;
      }
    }
  }
}

template <bool FP8_KV>
int qsa_tc_launch_impl(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new, const uint16_t* index_qk,
                       const uint16_t* q_norm_w, const uint16_t* k_norm_w, const uint16_t* idx_q_norm_w,
                       const uint16_t* idx_k_norm_w, uint16_t* k_cache_bf16, uint16_t* v_cache_bf16,
                       uint8_t* k_cache_fp8, uint8_t* v_cache_fp8, float* k_scale, float* v_scale,
                       uint16_t* idx_k_cache, uint16_t* out, void* workspace, int rows, int pos0, int max_ctx,
                       const QsaConfig& c, Stream stream, const int32_t* mrope_pos, const int32_t* d_rope_delta) {
  if (!q_gate || !k_new || !v_new || !out || !workspace) return kInvalid;
  if constexpr (FP8_KV) {
    if (!k_cache_fp8 || !v_cache_fp8 || !k_scale || !v_scale) return kInvalid;
  } else {
    if (!k_cache_bf16 || !v_cache_bf16) return kInvalid;
  }
  if (rows <= 0 || max_ctx <= 0 || pos0 < 0 || pos0 + rows > max_ctx) return kInvalid;
  if (c.heads <= 0 || c.kv_heads <= 0 || (c.heads % c.kv_heads) != 0) return kInvalid;
  if (c.head_dim <= 0 || c.head_dim > kQsaTcMaxHeadDim || (c.head_dim % 8) != 0) return kInvalid;
  if (c.rotary_dim < 0 || c.rotary_dim > c.head_dim || (c.rotary_dim % 2) != 0) return kInvalid;
  const bool has_indexer = c.budget > 0;
  if (has_indexer) {
    if (!index_qk || !idx_k_cache || c.index_heads <= 0 || c.index_head_dim <= 0 ||
        c.index_head_dim > kQsaTcMaxIndexDim || c.compress_ratio <= 0 || (c.budget % c.compress_ratio) != 0 ||
        c.budget < c.compress_ratio) {
      return kInvalid;
    }
  }

  // Fallback for unsupported head_dim / index_head_dim geometries.
  if (!qsa_tc_supported(c)) {
    if constexpr (FP8_KV) {
      return launch_qsa_step_fp8(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w,
                                 k_cache_fp8, v_cache_fp8, k_scale, v_scale, idx_k_cache, out, nullptr, nullptr,
                                 workspace, rows, pos0, max_ctx, c, stream, mrope_pos, d_rope_delta);
    } else {
      return launch_qsa_step(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w,
                             k_cache_bf16, v_cache_bf16, idx_k_cache, out, nullptr, nullptr, workspace, rows, pos0,
                             max_ctx, c, stream, mrope_pos, d_rope_delta);
    }
  }

  QsaTcWs ws = qsa_tc_carve(workspace, nullptr, rows, max_ctx, c);

  // Step 1: Bit-identical Q/K/indexer RMSNorm + partial RoPE + cache append.
  QsaTcPrepArgs pa{};
  pa.q_gate = q_gate;
  pa.k_new = k_new;
  pa.v_new = v_new;
  pa.index_qk = index_qk;
  pa.q_norm_w = q_norm_w;
  pa.k_norm_w = k_norm_w;
  pa.iq_norm_w = idx_q_norm_w;
  pa.ik_norm_w = idx_k_norm_w;
  pa.k_cache_bf16 = k_cache_bf16;
  pa.v_cache_bf16 = v_cache_bf16;
  pa.k_cache_fp8 = k_cache_fp8;
  pa.v_cache_fp8 = v_cache_fp8;
  pa.k_scale = k_scale;
  pa.v_scale = v_scale;
  pa.ik_cache = idx_k_cache;
  pa.qn = ws.qn;
  pa.iq = ws.iq;
  pa.mrope_pos = mrope_pos;
  pa.d_rope_delta = d_rope_delta;
  pa.pos0 = pos0;
  pa.max_ctx = max_ctx;
  pa.H = c.heads;
  pa.KV = c.kv_heads;
  pa.D = c.head_dim;
  pa.rot = c.rotary_dim;
  pa.IH = has_indexer ? c.index_heads : 0;
  pa.ID = c.index_head_dim;
  pa.theta = c.rope_theta;
  pa.eps = c.eps;
  pa.centered = c.centered_norm;

  const int slots = c.heads + 2 * c.kv_heads + (has_indexer ? c.index_heads + 1 : 0);
  qsa_tc_prep_kernel<FP8_KV><<<dim3(slots, rows), 256, 0, stream>>>(pa);

  const int num_groups = (rows + kBQ - 1) / kBQ;
  const bool run_sparse = has_indexer && (pos0 + rows > c.budget);
  const int max_sel_blks = qsa_tc_max_sel_blks(c);

  // Step 2: Sparse Union-16 Block Indexer (skipped entirely when dense).
  if (run_sparse) {
    const int C = c.compress_ratio;
    const int active_blocks = (pos0 + rows + C - 1) / C;
    const int max_tok = pos0 + rows - 1;

    qsa_tc_pool_idx_k_kernel<<<blocks_for(active_blocks, 8), 256, 0, stream>>>(
        idx_k_cache, ws.k_idx_blk, active_blocks, max_tok, C, c.index_head_dim);

    const dim3 score_grid(blocks_for(active_blocks, 32), static_cast<unsigned>(num_groups));
    if (c.index_head_dim <= 128) {
      qsa_tc_union16_score_kernel<136><<<score_grid, 128, 0, stream>>>(
          ws.iq, ws.k_idx_blk, ws.group_scores, active_blocks, active_blocks, rows, pos0, c.budget, C, c.index_heads,
          c.index_head_dim);
    } else {
      qsa_tc_union16_score_kernel<264><<<score_grid, 128, 0, stream>>>(
          ws.iq, ws.k_idx_blk, ws.group_scores, active_blocks, active_blocks, rows, pos0, c.budget, C, c.index_heads,
          c.index_head_dim);
    }

    qsa_tc_union16_select_kernel<<<static_cast<unsigned>(num_groups), 512, 0, stream>>>(
        ws.group_scores, active_blocks, ws.group_sel_blks, max_sel_blks, ws.group_sel_cnt, rows, pos0, c.budget, C);
  }

  // Step 3: FlashAttention-2 Split-D BF16 Tensor-Core Attention.
  const void* kc_ptr = FP8_KV ? static_cast<const void*>(k_cache_fp8) : static_cast<const void*>(k_cache_bf16);
  const void* vc_ptr = FP8_KV ? static_cast<const void*>(v_cache_fp8) : static_cast<const void*>(v_cache_bf16);
  const dim3 attn_grid(static_cast<unsigned>(c.heads), static_cast<unsigned>(num_groups));
  qsa_tc_flash_attn_kernel<FP8_KV><<<attn_grid, 128, 0, stream>>>(
      ws.qn, q_gate, kc_ptr, vc_ptr, k_scale, v_scale, run_sparse ? ws.group_sel_blks : nullptr, max_sel_blks,
      run_sparse ? ws.group_sel_cnt : nullptr, out, rows, pos0, max_ctx, has_indexer ? c.compress_ratio : 1, c.heads,
      c.kv_heads, c.head_dim);

  return last_error();
}

}  // namespace

size_t qsa_prefill_tc_workspace_bytes(int rows, int max_ctx, const QsaConfig& cfg) {
  if (rows <= 0 || max_ctx <= 0) return 0;
  if (!qsa_tc_supported(cfg)) return qsa_workspace_bytes(rows, max_ctx, cfg);
  size_t bytes = 0;
  qsa_tc_carve(nullptr, &bytes, rows, max_ctx, cfg);
  return bytes;
}

int launch_qsa_prefill_tc(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                          const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                          const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint16_t* k_cache,
                          uint16_t* v_cache, uint16_t* idx_k_cache, uint16_t* out, void* workspace, int rows,
                          int pos0, int max_ctx, const QsaConfig& cfg, Stream stream, const int32_t* mrope_pos,
                          const int32_t* d_rope_delta) {
  return qsa_tc_launch_impl<false>(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w,
                                   k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, idx_k_cache, out, workspace,
                                   rows, pos0, max_ctx, cfg, stream, mrope_pos, d_rope_delta);
}

int launch_qsa_prefill_tc_fp8(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                              const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                              const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint8_t* k_cache_fp8,
                              uint8_t* v_cache_fp8, float* k_scale, float* v_scale, uint16_t* idx_k_cache,
                              uint16_t* out, void* workspace, int rows, int pos0, int max_ctx,
                              const QsaConfig& cfg, Stream stream, const int32_t* mrope_pos,
                              const int32_t* d_rope_delta) {
  return qsa_tc_launch_impl<true>(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w,
                                  nullptr, nullptr, k_cache_fp8, v_cache_fp8, k_scale, v_scale, idx_k_cache, out,
                                  workspace, rows, pos0, max_ctx, cfg, stream, mrope_pos, d_rope_delta);
}

}  // namespace bf::qwen4
