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

}  // namespace bf::kv
