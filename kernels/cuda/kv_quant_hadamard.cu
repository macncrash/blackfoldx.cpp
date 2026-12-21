#include "blackfold/kv_quant_hadamard.hpp"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace bf::kv {

namespace {

constexpr float kInvSqrt32 = 0.17677669529663689f;  // 1 / sqrt(32)

// Warp-level 32-point normalized orthogonal Fast Walsh-Hadamard Transform (H = H^T, H^2 = I).
// Zero shared memory, 5 warp-shuffle butterflies.
__device__ __forceinline__ float fwht32_warp(float v, int lane) {
#pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, v, step);
    v = (lane & step) ? (other - v) : (v + other);
  }
  return v * kInvSqrt32;
}

__device__ __forceinline__ float warp_max_abs(float v) {
  float a = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
  }
  return a;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Each warp packs ONE 32-element group of one row.
// grid.x = num_groups_per_row (dim / 32), grid.y = num_rows (or linearized onto grid.x for >65535 rows!).
__global__ void kv_q4_had_pack_bf16_kernel(const uint16_t* __restrict__ src_bf16,
                                           uint8_t* __restrict__ dst_packed,
                                           uint16_t* __restrict__ dst_scales,
                                           int num_rows, int dim) {
  const int groups_per_row = dim >> 5;
  const int64_t total_groups = static_cast<int64_t>(num_rows) * groups_per_row;
  const int64_t gidx = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (gidx >= total_groups) return;

  const int lane = threadIdx.x & 31;
  const int64_t row = gidx / groups_per_row;
  const int grp = static_cast<int>(gidx % groups_per_row);

  const int64_t elem_off = row * dim + static_cast<int64_t>(grp) * 32 + lane;
  float x = __bfloat162float(__ushort_as_bfloat16(src_bf16[elem_off]));
  if (!isfinite(x)) x = 0.0f;

  const float h = fwht32_warp(x, lane);
  const float amax = warp_max_abs(h);
  // Clamp scale to finite FP16 max (65504.0f) so extreme activations never produce Inf/NaN.
  const float scale = (amax > 1e-12f) ? fminf(amax / 7.0f, 65504.0f) : 1.0f;
  const __half scale_h = __float2half_rn(scale);
  const float eff_scale = __half2float(scale_h);
  const float inv_s = (eff_scale > 1e-12f) ? (1.0f / eff_scale) : 0.0f;

  int q = __float2int_rn(h * inv_s);
  q = max(-7, min(7, q));
  const uint32_t nib = static_cast<uint32_t>(q + 8) & 0xFu;  // offset-8 unsigned nibble [1..15]

  // Pack pairs (lane 2k = low nibble, lane 2k+1 = high nibble) via warp shuffle.
  const uint32_t partner = __shfl_xor_sync(0xffffffffu, nib, 1);
  if ((lane & 1) == 0) {
    const int64_t byte_off = row * (dim >> 1) + static_cast<int64_t>(grp) * 16 + (lane >> 1);
    dst_packed[byte_off] = static_cast<uint8_t>(nib | (partner << 4));
  }
  if (lane == 0) {
    dst_scales[gidx] = __half_as_ushort(scale_h);
  }
}

__global__ void kv_q4_had_unpack_bf16_kernel(const uint8_t* __restrict__ src_packed,
                                             const uint16_t* __restrict__ src_scales,
                                             uint16_t* __restrict__ dst_bf16,
                                             int num_rows, int dim) {
  const int groups_per_row = dim >> 5;
  const int64_t total_groups = static_cast<int64_t>(num_rows) * groups_per_row;
  const int64_t gidx = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (gidx >= total_groups) return;

  const int lane = threadIdx.x & 31;
  const int64_t row = gidx / groups_per_row;
  const int grp = static_cast<int>(gidx % groups_per_row);

  const float scale = __half2float(__ushort_as_half(src_scales[gidx]));
  const int64_t byte_off = row * (dim >> 1) + static_cast<int64_t>(grp) * 16 + (lane >> 1);
  const uint8_t packed = src_packed[byte_off];
  const int nib = (lane & 1) ? static_cast<int>((packed >> 4) & 0xFu) : static_cast<int>(packed & 0xFu);
  const float h = static_cast<float>(nib - 8) * scale;

  // H is self-inverse (H^T = H, H^2 = I)!
  const float x = fwht32_warp(h, lane);
  const int64_t elem_off = row * dim + static_cast<int64_t>(grp) * 32 + lane;
  dst_bf16[elem_off] = __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

// One block (1 warp = 32 threads) per query head. Supports head_dim = 32 * G (G <= 8, i.e., head_dim <= 256).
// Rotates Q ONCE in registers, streams packed Q4_HAD K & V across all seq_len tokens with online softmax,
// then applies ONE inverse FWHT per 32-element group on the final output vector!
template <int MAX_GROUPS>
__global__ void kv_q4_had_decode_attend_kernel(const uint16_t* __restrict__ q_bf16,
                                               const uint8_t* __restrict__ k_packed,
                                               const uint16_t* __restrict__ k_scales,
                                               const uint8_t* __restrict__ v_packed,
                                               const uint16_t* __restrict__ v_scales,
                                               uint16_t* __restrict__ out_bf16,
                                               int q_heads, int kv_heads, int head_dim,
                                               int max_ctx, int seq_len, float attn_scale) {
  const int qh = blockIdx.x;
  if (qh >= q_heads) return;
  const int lane = threadIdx.x & 31;
  const int groups = head_dim >> 5;
  const int kv_ratio = max(1, q_heads / max(1, kv_heads));
  const int kvh = min(kv_heads - 1, qh / kv_ratio);

  float q_rot[MAX_GROUPS];
  float acc[MAX_GROUPS];
#pragma unroll
  for (int g = 0; g < MAX_GROUPS; ++g) {
    if (g < groups) {
      const float qv = __bfloat162float(
          __ushort_as_bfloat16(q_bf16[static_cast<int64_t>(qh) * head_dim + g * 32 + lane]));
      q_rot[g] = fwht32_warp(qv, lane);
    } else {
      q_rot[g] = 0.0f;
    }
    acc[g] = 0.0f;
  }

  float m_max = -INFINITY;
  float l_sum = 0.0f;

  const int64_t kv_head_pack_base = static_cast<int64_t>(kvh) * max_ctx * (head_dim >> 1);
  const int64_t kv_head_sc_base = static_cast<int64_t>(kvh) * max_ctx * groups;

  for (int t = 0; t < seq_len; ++t) {
    const int64_t tok_pack = kv_head_pack_base + static_cast<int64_t>(t) * (head_dim >> 1);
    const int64_t tok_sc = kv_head_sc_base + static_cast<int64_t>(t) * groups;

    float dot = 0.0f;
#pragma unroll
    for (int g = 0; g < MAX_GROUPS; ++g) {
      if (g < groups) {
        const float ks = __half2float(__ushort_as_half(k_scales[tok_sc + g]));
        const uint8_t kp = k_packed[tok_pack + g * 16 + (lane >> 1)];
        const int knib = (lane & 1) ? static_cast<int>((kp >> 4) & 0xFu) : static_cast<int>(kp & 0xFu);
        dot = fmaf(q_rot[g], static_cast<float>(knib - 8) * ks, dot);
      }
    }
    const float score = warp_sum(dot) * attn_scale;

    const float m_new = fmaxf(m_max, score);
    const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
    const float beta = expf(score - m_new);
    l_sum = l_sum * alpha + beta;
    m_max = m_new;

#pragma unroll
    for (int g = 0; g < MAX_GROUPS; ++g) {
      if (g < groups) {
        const float vs = __half2float(__ushort_as_half(v_scales[tok_sc + g]));
        const uint8_t vp = v_packed[tok_pack + g * 16 + (lane >> 1)];
        const int vnib = (lane & 1) ? static_cast<int>((vp >> 4) & 0xFu) : static_cast<int>(vp & 0xFu);
        acc[g] = acc[g] * alpha + beta * (static_cast<float>(vnib - 8) * vs);
      }
    }
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
  for (int g = 0; g < MAX_GROUPS; ++g) {
    if (g < groups) {
      const float o_rot = acc[g] * inv_l;
      const float o = fwht32_warp(o_rot, lane);
      out_bf16[static_cast<int64_t>(qh) * head_dim + g * 32 + lane] =
          __bfloat16_as_ushort(__float2bfloat16_rn(o));
    }
  }
}

}  // namespace

int launch_kv_q4_had_pack_bf16(const uint16_t* src_bf16, uint8_t* dst_packed, uint16_t* dst_scales,
                               int num_rows, int dim, qwen4::Stream stream) {
  if (num_rows <= 0 || dim <= 0 || (dim % 32) != 0) return cudaErrorInvalidValue;
  const int groups_per_row = dim >> 5;
  const int64_t total_groups = static_cast<int64_t>(num_rows) * groups_per_row;
  constexpr int kWarpsPerBlock = 4;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int64_t blocks = (total_groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
  if (blocks > 2147483647LL) return cudaErrorInvalidValue;
  kv_q4_had_pack_bf16_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
      src_bf16, dst_packed, dst_scales, num_rows, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_kv_q4_had_unpack_bf16(const uint8_t* src_packed, const uint16_t* src_scales, uint16_t* dst_bf16,
                                 int num_rows, int dim, qwen4::Stream stream) {
  if (num_rows <= 0 || dim <= 0 || (dim % 32) != 0) return cudaErrorInvalidValue;
  const int groups_per_row = dim >> 5;
  const int64_t total_groups = static_cast<int64_t>(num_rows) * groups_per_row;
  constexpr int kWarpsPerBlock = 4;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int64_t blocks = (total_groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
  if (blocks > 2147483647LL) return cudaErrorInvalidValue;
  kv_q4_had_unpack_bf16_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
      src_packed, src_scales, dst_bf16, num_rows, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_kv_q4_had_decode_attend_bf16(const uint16_t* q_bf16, const uint8_t* k_packed,
                                        const uint16_t* k_scales, const uint8_t* v_packed,
                                        const uint16_t* v_scales, uint16_t* out_bf16, int q_heads,
                                        int kv_heads, int head_dim, int max_ctx, int seq_len,
                                        float attn_scale, qwen4::Stream stream) {
  if (q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0 || head_dim > 256 ||
      max_ctx <= 0 || seq_len <= 0 || seq_len > max_ctx) {
    return cudaErrorInvalidValue;
  }
  const int groups = head_dim >> 5;
  if (groups <= 4) {
    kv_q4_had_decode_attend_kernel<4><<<static_cast<unsigned int>(q_heads), 32, 0, stream>>>(
        q_bf16, k_packed, k_scales, v_packed, v_scales, out_bf16, q_heads, kv_heads, head_dim,
        max_ctx, seq_len, attn_scale);
  } else {
    kv_q4_had_decode_attend_kernel<8><<<static_cast<unsigned int>(q_heads), 32, 0, stream>>>(
        q_bf16, k_packed, k_scales, v_packed, v_scales, out_bf16, q_heads, kv_heads, head_dim,
        max_ctx, seq_len, attn_scale);
  }
  return static_cast<int>(cudaGetLastError());
}

namespace {

__device__ __forceinline__ float ink2_bf(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t ink2_tobf(float f) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__global__ void kv_q4_had_pack_strided_bf16_kernel(const uint16_t* __restrict__ src_bf16,
                                                   uint8_t* __restrict__ dst_packed,
                                                   uint16_t* __restrict__ dst_scales,
                                                   int kv_heads, int num_tokens, int dim,
                                                   int max_ctx, int pos0, int src_row_major) {
  const int groups_per_row = dim >> 5;
  const int64_t total_groups =
      static_cast<int64_t>(kv_heads) * static_cast<int64_t>(num_tokens) * groups_per_row;
  const int64_t gidx = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (gidx >= total_groups) return;

  const int lane = threadIdx.x & 31;
  const int grp = static_cast<int>(gidx % groups_per_row);
  const int64_t vec_idx = gidx / groups_per_row;
  const int h = static_cast<int>(vec_idx / num_tokens);
  const int t = static_cast<int>(vec_idx % num_tokens);

  const int64_t src_vec = src_row_major ? (static_cast<int64_t>(t) * kv_heads + h)
                                        : (static_cast<int64_t>(h) * num_tokens + t);
  float x = __bfloat162float(__ushort_as_bfloat16(
      src_bf16[src_vec * dim + static_cast<int64_t>(grp) * 32 + lane]));
  if (!isfinite(x)) x = 0.0f;

  const float hv = fwht32_warp(x, lane);
  const float amax = warp_max_abs(hv);
  const float scale = (amax > 1e-12f) ? fminf(amax / 7.0f, 65504.0f) : 1.0f;
  const __half scale_h = __float2half_rn(scale);
  const float eff_scale = __half2float(scale_h);
  const float inv_s = (eff_scale > 1e-12f) ? (1.0f / eff_scale) : 0.0f;

  int q = __float2int_rn(hv * inv_s);
  q = max(-7, min(7, q));
  const uint32_t nib = static_cast<uint32_t>(q + 8) & 0xFu;
  const uint32_t partner = __shfl_xor_sync(0xffffffffu, nib, 1);

  const int dst_tok = (pos0 + t) % max_ctx;
  const int64_t dst_row = static_cast<int64_t>(h) * max_ctx + dst_tok;
  if ((lane & 1) == 0) {
    const int64_t byte_off = dst_row * (dim >> 1) + static_cast<int64_t>(grp) * 16 + (lane >> 1);
    dst_packed[byte_off] = static_cast<uint8_t>(nib | (partner << 4));
  }
  if (lane == 0) {
    dst_scales[dst_row * groups_per_row + grp] = __half_as_ushort(scale_h);
  }
}

// Fused Inkling-2 prep + Q4_HAD ring pack (head_dim == 128, rel_dim == 16).
// Uses the exact lane*4+i reduction layout of tf_ink2_prep (attention.cu) so q_prep, rel_prep,
// and pre-FWHT clipped K / RMSNorm'd V match tf_ink2_prep bit-for-bit before 32-pt FWHT packing.
__global__ void kv_q4_had_inkling2_prep_pack_bf16_kernel(
    const uint16_t* __restrict__ q_raw, const uint16_t* __restrict__ k_raw,
    const uint16_t* __restrict__ v_raw, const uint16_t* __restrict__ rel_raw,
    const uint16_t* __restrict__ q_scale, const uint16_t* __restrict__ rel_scale,
    const int32_t* __restrict__ rpos, const int32_t* __restrict__ rseg,
    const Inkling2SegPod* __restrict__ segs, uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ rel_out, uint8_t* __restrict__ k_packed,
    uint16_t* __restrict__ k_scales, uint8_t* __restrict__ v_packed,
    uint16_t* __restrict__ v_scales, int q_heads, int kv_heads, int ring, int is_global,
    float qk_clip, float rel_clip, float floor_pos, float alpha, float eps) {
  constexpr int kDim = 128;
  constexpr int kRel = 16;
  __shared__ float s_kv[kDim];
  const int row = static_cast<int>(blockIdx.x);
  const int y = static_cast<int>(blockIdx.y);
  const int lane = threadIdx.x;

  const int pos = rpos[row];
  const float tau =
      is_global ? (1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f))) : 1.0f;

  float x[4];
  if (y < q_heads) {
    const uint16_t* src = q_raw + (static_cast<size_t>(row) * q_heads + y) * kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[i] = ink2_bf(src[lane * 4 + i]) * ink2_bf(q_scale[y * kDim + lane * 4 + i]);
    }
    const float norm = sqrtf(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
    const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
    uint16_t* dst = q_out + (static_cast<size_t>(row) * q_heads + y) * kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[i] *= f;
      dst[lane * 4 + i] =
          is_global ? ink2_tobf(ink2_bf(ink2_tobf(x[i])) * tau) : ink2_tobf(x[i]);
    }
    float r = (lane < kRel)
                  ? (ink2_bf(rel_raw[(static_cast<size_t>(row) * q_heads + y) * kRel + lane]) *
                     ink2_bf(rel_scale[y * kRel + lane]))
                  : 0.0f;
    const float rnorm = sqrtf(warp_sum(r * r));
    r *= fminf(rel_clip / (rnorm + 1e-6f), 1.0f);
    if (lane < kRel) {
      rel_out[(static_cast<size_t>(row) * q_heads + y) * kRel + lane] =
          is_global ? ink2_tobf(ink2_bf(ink2_tobf(r)) * tau) : ink2_tobf(r);
    }
    return;
  }

  const bool is_key = (y < q_heads + kv_heads);
  const int h = is_key ? (y - q_heads) : (y - q_heads - kv_heads);
  const uint16_t* src = (is_key ? k_raw : v_raw) + (static_cast<size_t>(row) * kv_heads + h) * kDim;
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = ink2_bf(src[lane * 4 + i]);

  if (is_key) {
    const float norm = sqrtf(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
    const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) s_kv[lane * 4 + i] = ink2_bf(ink2_tobf(x[i] * f));
  } else {
    const float r =
        rsqrtf(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / kDim + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) s_kv[lane * 4 + i] = ink2_bf(ink2_tobf(x[i] * r));
  }
  __syncwarp();

  const Inkling2SegPod seg = segs[rseg[row]];
  const int64_t tok_off = seg.off / kDim;
  const int64_t tok_idx = tok_off + static_cast<int64_t>(pos % ring);
  const int64_t dst_row = static_cast<int64_t>(h) * ring + tok_idx;
  uint8_t* dst_p = (is_key ? k_packed : v_packed) + dst_row * (kDim >> 1);
  uint16_t* dst_s = (is_key ? k_scales : v_scales) + dst_row * 4;

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    float v = s_kv[g * 32 + lane];
    if (!isfinite(v)) v = 0.0f;
    const float hv = fwht32_warp(v, lane);
    const float amax = warp_max_abs(hv);
    const float scale = (amax > 1e-12f) ? fminf(amax / 7.0f, 65504.0f) : 1.0f;
    const __half scale_h = __float2half_rn(scale);
    const float eff_scale = __half2float(scale_h);
    const float inv_s = (eff_scale > 1e-12f) ? (1.0f / eff_scale) : 0.0f;
    int q = __float2int_rn(hv * inv_s);
    q = max(-7, min(7, q));
    const uint32_t nib = static_cast<uint32_t>(q + 8) & 0xFu;
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, nib, 1);
    if ((lane & 1) == 0) {
      dst_p[g * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (partner << 4));
    }
    if (lane == 0) {
      dst_s[g] = __half_as_ushort(scale_h);
    }
  }
}

// Single-pass 4-warp GQA-tiled Hadamard-domain Inkling-2 global attention.
// Precondition (enforced by launcher): n_streams == 1 (all rows in the call share one segment)
// and short prefill (rows > kInkling2SplitRows && max_kv_len <= kInkling2SinglePassMaxKv).
// Note: softmax operates in FP32 natural-exp (mathematically equivalent to attention.cu's
// log2-exp without intermediate BF16 probability quantization).
__global__ void __launch_bounds__(128) kv_q4_had_inkling2_attend_single_kernel(
    const uint16_t* __restrict__ q_prep, const uint8_t* __restrict__ k_packed,
    const uint16_t* __restrict__ k_scales, const uint8_t* __restrict__ v_packed,
    const uint16_t* __restrict__ v_scales, const uint16_t* __restrict__ rel_table,
    const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate,
    const int32_t* __restrict__ rpos, const int32_t* __restrict__ rseg,
    const Inkling2SegPod* __restrict__ segs, uint16_t* __restrict__ out_bf16,
    int rows, int q_heads, int kv_heads, int ring, float attn_scale) {
  constexpr int kDim = 128;
  constexpr int kRelExtent = 1024;
  constexpr int kTileKeys = 32;

  __shared__ __align__(16) uint8_t s_kp[kTileKeys * 64];
  __shared__ __align__(16) uint8_t s_vp[kTileKeys * 64];
  __shared__ uint16_t s_ks[kTileKeys * 4];
  __shared__ uint16_t s_vs[kTileKeys * 4];
  __shared__ int s_pos_max[4];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kvh = static_cast<int>(blockIdx.y);
  const int group = q_heads / kv_heads;
  const int pair_idx = static_cast<int>(blockIdx.x) * 4 + warp;
  const bool active = (pair_idx < rows * group);
  const int row = active ? (pair_idx / group) : 0;
  const int qh = active ? (kvh * group + (pair_idx % group)) : 0;
  const int pos = active ? rpos[row] : -1;

  if (lane == 0) s_pos_max[warp] = pos;
  __syncthreads();
  const int max_pos = max(max(s_pos_max[0], s_pos_max[1]), max(s_pos_max[2], s_pos_max[3]));
  if (max_pos < 0) return;

  // n_streams == 1 precondition guarantees every row in this block belongs to the same segment.
  const int first_row = min(rows - 1, (static_cast<int>(blockIdx.x) * 4) / group);
  const Inkling2SegPod seg0 = segs[rseg[first_row]];
  const int64_t tok_off = seg0.off / kDim;
  const size_t rh = static_cast<size_t>(row) * q_heads + qh;

  float q_rot[4];
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (active) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      q_rot[g] = fwht32_warp(ink2_bf(q_prep[rh * kDim + g * 32 + lane]), lane);
    }
  } else {
#pragma unroll
    for (int g = 0; g < 4; ++g) q_rot[g] = 0.0f;
  }

  float m_max = -INFINITY;
  float l_sum = 0.0f;

  const int64_t kv_head_pack_base = static_cast<int64_t>(kvh) * ring * 64;
  const int64_t kv_head_sc_base = static_cast<int64_t>(kvh) * ring * 4;
  const int tid = threadIdx.x;
  const int load_key = tid >> 2;  // 0..31
  const int load_grp = tid & 3;   // 0..3

  for (int kt = 0; kt <= max_pos; kt += kTileKeys) {
    const int kp_load = kt + load_key;
    if (kp_load <= max_pos) {
      const int64_t tok_idx = tok_off + static_cast<int64_t>(kp_load % ring);
      *reinterpret_cast<uint4*>(s_kp + load_key * 64 + load_grp * 16) =
          *reinterpret_cast<const uint4*>(k_packed + kv_head_pack_base + tok_idx * 64 + load_grp * 16);
      *reinterpret_cast<uint4*>(s_vp + load_key * 64 + load_grp * 16) =
          *reinterpret_cast<const uint4*>(v_packed + kv_head_pack_base + tok_idx * 64 + load_grp * 16);
      s_ks[load_key * 4 + load_grp] = k_scales[kv_head_sc_base + tok_idx * 4 + load_grp];
      s_vs[load_key * 4 + load_grp] = v_scales[kv_head_sc_base + tok_idx * 4 + load_grp];
    }
    __syncthreads();

    if (active) {
      const int tile_end = min(kTileKeys, pos - kt + 1);
      for (int j = 0; j < tile_end; ++j) {
        const int kp = kt + j;
        float dot = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const float ks = __half2float(__ushort_as_half(s_ks[j * 4 + g]));
          const uint8_t kp_b = s_kp[j * 64 + g * 16 + (lane >> 1)];
          const int knib =
              (lane & 1) ? static_cast<int>((kp_b >> 4) & 0xFu) : static_cast<int>(kp_b & 0xFu);
          dot = fmaf(q_rot[g], static_cast<float>(knib - 8) * ks, dot);
        }
        const int d_rel = pos - kp;
        const float bias = (d_rel < kRelExtent) ? ink2_bf(rel_table[rh * kRelExtent + d_rel]) : 0.0f;
        const float score = warp_sum(dot) * attn_scale + bias;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const float vs = __half2float(__ushort_as_half(s_vs[j * 4 + g]));
          const uint8_t vp_b = s_vp[j * 64 + g * 16 + (lane >> 1)];
          const int vnib =
              (lane & 1) ? static_cast<int>((vp_b >> 4) & 0xFu) : static_cast<int>(vp_b & 0xFu);
          acc[g] = acc[g] * alpha + beta * (static_cast<float>(vnib - 8) * vs);
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    const float sk = ink2_bf(sink[rh]);
    const float mf = fmaxf(m_max, sk);
    const float a = (m_max == -INFINITY) ? 0.0f : expf(m_max - mf);
    const float denom = l_sum * a + expf(sk - mf);
    const float inv = (denom > 0.0f) ? (a / denom) : 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float o = fwht32_warp(acc[g] * inv, lane);
      const float gv = ink2_bf(gate[rh * kDim + g * 32 + lane]);
      out_bf16[rh * kDim + g * 32 + lane] = ink2_tobf(o * (1.0f / (1.0f + expf(-gv))));
    }
  }
}

// Stage 1 of split-K Hadamard-domain Inkling-2 global attention (for decode, verify, batched
// decode, and long prefill > kInkling2SinglePassMaxKv). Loads segs[rseg[row]] per row and
// computes online softmax in FP32 natural-exp (mathematically equivalent to log2-exp without
// intermediate BF16 probability quantization).
__global__ void __launch_bounds__(128) kv_q4_had_inkling2_attend_split_kernel(
    const uint16_t* __restrict__ q_prep, const uint8_t* __restrict__ k_packed,
    const uint16_t* __restrict__ k_scales, const uint8_t* __restrict__ v_packed,
    const uint16_t* __restrict__ v_scales, const uint16_t* __restrict__ rel_table,
    const int32_t* __restrict__ rpos, const int32_t* __restrict__ rseg,
    const Inkling2SegPod* __restrict__ segs, float* __restrict__ part_o,
    float2* __restrict__ part_ml, int q_heads, int kv_heads, int ring, int num_splits,
    float attn_scale) {
  constexpr int kDim = 128;
  constexpr int kRelExtent = 1024;
  constexpr int kTileKeys = 32;

  const int group = q_heads / kv_heads;
  const int g_blocks = (group + 3) >> 2;
  const int row = static_cast<int>(blockIdx.x) / g_blocks;
  const int gb = static_cast<int>(blockIdx.x) % g_blocks;
  const int kvh = static_cast<int>(blockIdx.y);
  const int split_id = static_cast<int>(blockIdx.z);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int qh_in_grp = gb * 4 + warp;
  const bool active = (qh_in_grp < group);
  const int qh = kvh * group + (active ? qh_in_grp : 0);
  const size_t rh = static_cast<size_t>(row) * q_heads + qh;
  const size_t slot_idx = rh * static_cast<size_t>(num_splits) + static_cast<size_t>(split_id);

  const int pos = rpos[row];
  const int seq_len = pos + 1;
  const int chunk = (seq_len + num_splits - 1) / num_splits;
  const int k_lo = split_id * chunk;
  const int k_hi = min(seq_len, k_lo + chunk);

  if (k_lo >= k_hi) {
    if (active) {
      if (lane == 0) part_ml[slot_idx] = make_float2(-INFINITY, 0.0f);
#pragma unroll
      for (int g = 0; g < 4; ++g) part_o[slot_idx * kDim + g * 32 + lane] = 0.0f;
    }
    return;
  }

  __shared__ __align__(16) uint8_t s_kp[kTileKeys * 64];
  __shared__ __align__(16) uint8_t s_vp[kTileKeys * 64];
  __shared__ uint16_t s_ks[kTileKeys * 4];
  __shared__ uint16_t s_vs[kTileKeys * 4];

  const Inkling2SegPod seg = segs[rseg[row]];
  const int64_t tok_off = seg.off / kDim;

  float q_rot[4];
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (active) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      q_rot[g] = fwht32_warp(ink2_bf(q_prep[rh * kDim + g * 32 + lane]), lane);
    }
  } else {
#pragma unroll
    for (int g = 0; g < 4; ++g) q_rot[g] = 0.0f;
  }

  float m_max = -INFINITY;
  float l_sum = 0.0f;

  const int64_t kv_head_pack_base = static_cast<int64_t>(kvh) * ring * 64;
  const int64_t kv_head_sc_base = static_cast<int64_t>(kvh) * ring * 4;
  const int tid = threadIdx.x;
  const int load_key = tid >> 2;
  const int load_grp = tid & 3;

  for (int kt = k_lo; kt < k_hi; kt += kTileKeys) {
    const int kp_load = kt + load_key;
    if (kp_load < k_hi) {
      const int64_t tok_idx = tok_off + static_cast<int64_t>(kp_load % ring);
      *reinterpret_cast<uint4*>(s_kp + load_key * 64 + load_grp * 16) =
          *reinterpret_cast<const uint4*>(k_packed + kv_head_pack_base + tok_idx * 64 + load_grp * 16);
      *reinterpret_cast<uint4*>(s_vp + load_key * 64 + load_grp * 16) =
          *reinterpret_cast<const uint4*>(v_packed + kv_head_pack_base + tok_idx * 64 + load_grp * 16);
      s_ks[load_key * 4 + load_grp] = k_scales[kv_head_sc_base + tok_idx * 4 + load_grp];
      s_vs[load_key * 4 + load_grp] = v_scales[kv_head_sc_base + tok_idx * 4 + load_grp];
    }
    __syncthreads();

    if (active) {
      const int tile_end = min(kTileKeys, k_hi - kt);
      for (int j = 0; j < tile_end; ++j) {
        const int kp = kt + j;
        float dot = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const float ks = __half2float(__ushort_as_half(s_ks[j * 4 + g]));
          const uint8_t kp_b = s_kp[j * 64 + g * 16 + (lane >> 1)];
          const int knib =
              (lane & 1) ? static_cast<int>((kp_b >> 4) & 0xFu) : static_cast<int>(kp_b & 0xFu);
          dot = fmaf(q_rot[g], static_cast<float>(knib - 8) * ks, dot);
        }
        const int d_rel = pos - kp;
        const float bias = (d_rel < kRelExtent) ? ink2_bf(rel_table[rh * kRelExtent + d_rel]) : 0.0f;
        const float score = warp_sum(dot) * attn_scale + bias;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const float vs = __half2float(__ushort_as_half(s_vs[j * 4 + g]));
          const uint8_t vp_b = s_vp[j * 64 + g * 16 + (lane >> 1)];
          const int vnib =
              (lane & 1) ? static_cast<int>((vp_b >> 4) & 0xFu) : static_cast<int>(vp_b & 0xFu);
          acc[g] = acc[g] * alpha + beta * (static_cast<float>(vnib - 8) * vs);
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    if (lane == 0) part_ml[slot_idx] = make_float2(m_max, l_sum);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      part_o[slot_idx * kDim + g * 32 + lane] = acc[g];
    }
  }
}

// Stage 2 of split-K Hadamard-domain Inkling-2 global attention:
// folds split partials in Hadamard domain, folds attention sink, applies ONE inverse FWHT-32,
// and multiplies by sigmoid(gate).
__global__ void kv_q4_had_inkling2_merge_kernel(const float* __restrict__ part_o,
                                                const float2* __restrict__ part_ml,
                                                const uint16_t* __restrict__ sink,
                                                const uint16_t* __restrict__ gate,
                                                uint16_t* __restrict__ out_bf16,
                                                int num_splits) {
  constexpr int kDim = 128;
  const size_t rh = blockIdx.x;
  const int lane = threadIdx.x;

  float mm = -INFINITY;
  float ll = 0.0f;
  float o_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int s = 0; s < num_splits; ++s) {
    const size_t at = rh * static_cast<size_t>(num_splits) + static_cast<size_t>(s);
    const float2 ml = part_ml[at];
    if (ml.x == -INFINITY) continue;
    const float mn = fmaxf(mm, ml.x);
    const float a = (mm == -INFINITY) ? 0.0f : expf(mm - mn);
    const float b = expf(ml.x - mn);
    ll = ll * a + ml.y * b;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      o_rot[g] = o_rot[g] * a + part_o[at * kDim + g * 32 + lane] * b;
    }
    mm = mn;
  }

  const float sk = ink2_bf(sink[rh]);
  const float mf = fmaxf(mm, sk);
  const float a = (mm == -INFINITY) ? 0.0f : expf(mm - mf);
  const float denom = ll * a + expf(sk - mf);
  const float inv = (denom > 0.0f) ? (a / denom) : 0.0f;

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float o = fwht32_warp(o_rot[g] * inv, lane);
    const float gv = ink2_bf(gate[rh * kDim + g * 32 + lane]);
    out_bf16[rh * kDim + g * 32 + lane] = ink2_tobf(o * (1.0f / (1.0f + expf(-gv))));
  }
}

}  // namespace

int launch_kv_q4_had_pack_strided_bf16(const uint16_t* src_bf16, uint8_t* dst_packed,
                                       uint16_t* dst_scales, int kv_heads, int num_tokens, int dim,
                                       int max_ctx, int pos0, bool src_row_major,
                                       qwen4::Stream stream) {
  if (!src_bf16 || !dst_packed || !dst_scales || kv_heads <= 0 || num_tokens <= 0 || dim <= 0 ||
      (dim % 32) != 0 || max_ctx <= 0 || pos0 < 0) {
    return cudaErrorInvalidValue;
  }
  const int groups_per_row = dim >> 5;
  const int64_t total_groups =
      static_cast<int64_t>(kv_heads) * static_cast<int64_t>(num_tokens) * groups_per_row;
  constexpr int kWarpsPerBlock = 4;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int64_t blocks = (total_groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
  if (blocks > 2147483647LL) return cudaErrorInvalidValue;
  kv_q4_had_pack_strided_bf16_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
      src_bf16, dst_packed, dst_scales, kv_heads, num_tokens, dim, max_ctx, pos0,
      src_row_major ? 1 : 0);
  return static_cast<int>(cudaGetLastError());
}

int launch_kv_q4_had_inkling2_prep_pack_bf16(
    const uint16_t* q_raw, const uint16_t* k_raw, const uint16_t* v_raw, const uint16_t* rel_raw,
    const uint16_t* q_scale, const uint16_t* rel_scale, const int32_t* rpos, const int32_t* rseg,
    const Inkling2SegPod* segs, uint16_t* q_out, uint16_t* rel_out, uint8_t* k_packed,
    uint16_t* k_scales, uint8_t* v_packed, uint16_t* v_scales, int rows, int q_heads, int kv_heads,
    int ring, bool is_global, float qk_clip, float rel_clip, float floor_pos, float alpha, float eps,
    qwen4::Stream stream) {
  if (!q_raw || !k_raw || !v_raw || !rel_raw || !q_scale || !rel_scale || !rpos || !rseg || !segs ||
      !q_out || !rel_out || !k_packed || !k_scales || !v_packed || !v_scales || rows <= 0 ||
      q_heads <= 0 || kv_heads <= 0 || ring <= 0) {
    return cudaErrorInvalidValue;
  }
  kv_q4_had_inkling2_prep_pack_bf16_kernel<<<dim3(static_cast<unsigned int>(rows),
                                                  static_cast<unsigned int>(q_heads + 2 * kv_heads)),
                                             dim3(32), 0, stream>>>(
      q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, rpos, rseg, segs, q_out, rel_out, k_packed,
      k_scales, v_packed, v_scales, q_heads, kv_heads, ring, is_global ? 1 : 0, qk_clip, rel_clip,
      floor_pos, alpha, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_kv_q4_had_inkling2_attend_bf16(
    const uint16_t* q_prep, const uint8_t* k_packed, const uint16_t* k_scales,
    const uint8_t* v_packed, const uint16_t* v_scales, const uint16_t* rel_table,
    const uint16_t* sink, const uint16_t* gate, const int32_t* rpos, const int32_t* rseg,
    const Inkling2SegPod* segs, float* part_o, void* part_ml, uint16_t* out_bf16, int rows,
    int q_heads, int kv_heads, int ring, int n_streams, int max_kv_len, int requested_splits,
    size_t part_slots, float attn_scale, qwen4::Stream stream) {
  if (!q_prep || !k_packed || !k_scales || !v_packed || !v_scales || !rel_table || !sink || !gate ||
      !rpos || !rseg || !segs || !out_bf16 || rows <= 0 || q_heads <= 0 || kv_heads <= 0 ||
      (q_heads % kv_heads) != 0 || ring <= 0 || n_streams <= 0) {
    return cudaErrorInvalidValue;
  }
  const int group = q_heads / kv_heads;
  if (n_streams == 1 && rows > kInkling2SplitRows && max_kv_len > 0 &&
      max_kv_len <= kInkling2SinglePassMaxKv) {
    const unsigned int blocks_x = static_cast<unsigned int>((rows * group + 3) / 4);
    kv_q4_had_inkling2_attend_single_kernel<<<dim3(blocks_x, static_cast<unsigned int>(kv_heads)),
                                              dim3(128), 0, stream>>>(
        q_prep, k_packed, k_scales, v_packed, v_scales, rel_table, sink, gate, rpos, rseg, segs,
        out_bf16, rows, q_heads, kv_heads, ring, attn_scale);
    return static_cast<int>(cudaGetLastError());
  }

  if (!part_o || !part_ml) return cudaErrorInvalidValue;
  const size_t rh_total = static_cast<size_t>(rows) * static_cast<size_t>(q_heads);
  const size_t max_splits = part_slots / rh_total;
  if (max_splits == 0) return cudaErrorInvalidValue;

  int num_splits = requested_splits > 0 ? requested_splits : 16;
  if (num_splits > 64) num_splits = 64;
  if (static_cast<size_t>(num_splits) > max_splits) num_splits = static_cast<int>(max_splits);
  if (num_splits < 1) num_splits = 1;

  const int g_blocks = (group + 3) / 4;
  kv_q4_had_inkling2_attend_split_kernel<<<dim3(static_cast<unsigned int>(rows * g_blocks),
                                                static_cast<unsigned int>(kv_heads),
                                                static_cast<unsigned int>(num_splits)),
                                           dim3(128), 0, stream>>>(
      q_prep, k_packed, k_scales, v_packed, v_scales, rel_table, rpos, rseg, segs, part_o,
      reinterpret_cast<float2*>(part_ml), q_heads, kv_heads, ring, num_splits, attn_scale);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int>(err);

  kv_q4_had_inkling2_merge_kernel<<<dim3(static_cast<unsigned int>(rh_total)), dim3(32), 0, stream>>>(
      part_o, reinterpret_cast<const float2*>(part_ml), sink, gate, out_bf16, num_splits);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace bf::kv
