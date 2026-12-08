// Qwen4-35B-A3B device helpers for Blackwell (sm_120a / sm_121a), CUDA 13.0.
//
// Scalar math is ported op-for-op from TensorFold's verified Qwen4 kernels
// (zig/kernels/cuda/common/glue_math.cuh, metal/core/weight_only.h, metal/core/hc_activation.h):
// every rounding-sensitive expression uses explicit __f*_rn intrinsics so the result does not
// depend on -fmad / -prec-div / -prec-sqrt.  Nothing here is architecture specific; the
// kernels compile for any sm_80+ target but are tuned for sm_120a / sm_121a.
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace bf::qwen4::dev {

constexpr int kWarp = 32;
constexpr unsigned kFull = 0xffffffffu;

// Weight formats understood by warp_dot (must match bf::qwen4::WeightFormat in qwen4_kernels.hpp).
enum Fmt : int { kBF16 = 0, kMXFP8 = 1, kNVFP4 = 2 };

// ---------------------------------------------------------------------------------------------
// BF16 bit helpers (tf_wo_bf / tf_wo_round).
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float bf2f(uint16_t bits) { return __uint_as_float(uint32_t(bits) << 16); }

// Round-to-nearest-even to BF16; NaNs stay quiet NaNs with their sign and top payload.
__device__ __forceinline__ uint16_t f2bf(float x) {
  const uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t((bits >> 16) | 0x40u);
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float rbf(float x) { return bf2f(f2bf(x)); }

// ---------------------------------------------------------------------------------------------
// TensorFold glue math: tf_exp (<= 1 ulp), tf_log1p_unit, the HC sigmoid / SiLU.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float tf_exp(float x) {
  if (x != x) return x;
  if (x > 104.0f) return __int_as_float(0x7f800000);
  if (x < -104.0f) return 0.0f;
  const float j = __fsub_rn(__fmaf_rn(x, 0x1.715476p+0f, 0x1.8p+23f), 0x1.8p+23f);
  float f = __fmaf_rn(j, -0x1.62e4p-1f, x);
  f = __fmaf_rn(j, -0x1.7f7d1cp-20f, f);
  float p = 0x1.a01a02p-13f;
  p = __fmaf_rn(p, f, 0x1.6c16c2p-10f);
  p = __fmaf_rn(p, f, 0x1.111112p-7f);
  p = __fmaf_rn(p, f, 0x1.555556p-5f);
  p = __fmaf_rn(p, f, 0x1.555556p-3f);
  p = __fmaf_rn(p, f, 0.5f);
  p = __fmaf_rn(p, f, 1.0f);
  p = __fmaf_rn(p, f, 1.0f);
  const int i = static_cast<int>(j);
  const float a = __int_as_float(i > 0 ? 0x7f000000 : 0x02000000);
  const float b = __int_as_float(i > 0 ? i << 23 : (i + 250) << 23);
  return __fmul_rn(__fmul_rn(p, a), b);
}

// qwen4_hc.cu's hc_sigmoid / hc_silu (stable form on e^-|x|).
__device__ __forceinline__ float hc_sigmoid(float x) {
  const float e = tf_exp(-fabsf(x));
  return x < 0.0f ? __fdiv_rn(e, __fadd_rn(1.0f, e)) : __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
}
__device__ __forceinline__ float hc_silu(float x) {
  const float e = tf_exp(-fabsf(x));
  return __fdiv_rn(x < 0.0f ? __fmul_rn(x, e) : x, __fadd_rn(1.0f, e));
}

// qwen4_ple.cu's BF16-rounded sigmoid / SiLU.
__device__ __forceinline__ float bsig(float x) { return rbf(hc_sigmoid(x)); }
__device__ __forceinline__ float bsilu(float x) { return rbf(hc_silu(x)); }

// ---------------------------------------------------------------------------------------------
// Reductions with one fixed order each (common/reduce.cuh).
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
  return v;
}

// Every thread of the block must call; scratch holds >= blockDim.x / 32 floats.
__device__ __forceinline__ float block_sum_serial(float v, float* scratch) {
  v = warp_sum(v);
  const int warps = blockDim.x >> 5;
  if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < warps; ++w) total = __fadd_rn(total, scratch[w]);
  __syncthreads();
  return total;
}

__device__ __forceinline__ float block_max_serial(float v, float* scratch) {
  v = warp_max(v);
  const int warps = blockDim.x >> 5;
  if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
  __syncthreads();
  float m = -__int_as_float(0x7f800000);
  for (int w = 0; w < warps; ++w) m = fmaxf(m, scratch[w]);
  __syncthreads();
  return m;
}

__device__ __forceinline__ float rms_scale(float ss, int width, float eps) {
  return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(width)), eps)));
}

// ---------------------------------------------------------------------------------------------
// Quantized element decoders (exact).
// ---------------------------------------------------------------------------------------------
// OCP FP8 E4M3 (fn): bias 7, no infinities, S.1111.111 is NaN.
__device__ __forceinline__ float e4m3_to_f(uint32_t code) {
  const uint32_t e = (code >> 3) & 15u, m = code & 7u;
  if (e == 15u && m == 7u) return __uint_as_float(0x7fc00000u);
  const float v = e == 0u ? __fmul_rn(static_cast<float>(m), 0x1p-9f)
                          : __uint_as_float(((e + 120u) << 23) | (m << 20));
  return (code & 128u) ? -v : v;
}

// OCP MX UE8M0 block exponent: 2^(u - 127); the 0xFF NaN encoding is treated as a zero scale.
__device__ __forceinline__ float ue8m0_to_f(uint32_t u) {
  if (u == 255u) return 0.0f;
  if (u == 0u) return __uint_as_float(0x00400000u);  // 2^-127 (subnormal)
  return __uint_as_float(u << 23);
}

// FP4 E2M1: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with a sign bit.
__device__ __forceinline__ float fp4_to_f(uint32_t code) {
  const uint32_t e = (code >> 1) & 3u, m = code & 1u;
  const float v = e == 0u ? (m ? 0.5f : 0.0f) : __uint_as_float(((e + 126u) << 23) | (m << 22));
  return (code & 8u) ? -v : v;
}

// ---------------------------------------------------------------------------------------------
// Vector loads.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void unpack_bf16x8(const uint4 u, float (&f)[8]) {
  f[0] = __uint_as_float(u.x << 16);
  f[1] = __uint_as_float(u.x & 0xffff0000u);
  f[2] = __uint_as_float(u.y << 16);
  f[3] = __uint_as_float(u.y & 0xffff0000u);
  f[4] = __uint_as_float(u.z << 16);
  f[5] = __uint_as_float(u.z & 0xffff0000u);
  f[6] = __uint_as_float(u.w << 16);
  f[7] = __uint_as_float(u.w & 0xffff0000u);
}

// Eight consecutive BF16 values; `vec` selects one 16-byte load (same values either way).
__device__ __forceinline__ void load_bf16x8(const uint16_t* p, bool vec, float (&f)[8]) {
  if (vec) {
    unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(p)), f);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = bf2f(__ldg(p + i));
  }
}

__device__ __forceinline__ uint2 load_bytes8(const uint8_t* p, bool vec) {
  if (vec) return __ldg(reinterpret_cast<const uint2*>(p));
  uint2 r;
  r.x = uint32_t(__ldg(p + 0)) | (uint32_t(__ldg(p + 1)) << 8) | (uint32_t(__ldg(p + 2)) << 16) |
        (uint32_t(__ldg(p + 3)) << 24);
  r.y = uint32_t(__ldg(p + 4)) | (uint32_t(__ldg(p + 5)) << 8) | (uint32_t(__ldg(p + 6)) << 16) |
        (uint32_t(__ldg(p + 7)) << 24);
  return r;
}

__device__ __forceinline__ bool aligned_to(const void* p, uintptr_t bytes) {
  return (reinterpret_cast<uintptr_t>(p) & (bytes - 1)) == 0;
}

// ---------------------------------------------------------------------------------------------
// Warp dot product of one weight row against MR activation rows.
//
// Each lane owns a fixed set of K-chunks (chunk c goes to lane c % 32) and accumulates them in
// increasing k with fmaf; the caller finishes with warp_sum.  The per-row arithmetic does not
// depend on MR, on how many rows are valid, or on pointer alignment, so M = W and M = 1 runs
// produce identical bits (batch invariance).
//
//   BF16 : w = BF16[K]                    chunk 8,  requires nothing
//   MXFP8: w = E4M3[K],  s = UE8M0[K/32]  chunk 8,  requires K % 32 == 0
//   NVFP4: w = U8[K/2],  s = E4M3[K/16]   chunk 16, requires K % 16 == 0; low nibble = even k.
//          Each 16-block is summed from zero, then acc = fma(block, scale, acc); the caller
//          multiplies by the global scale (weight_scale_2) after the warp reduction.
// x rows: x0 + min(m, mr - 1) * ldx.
// ---------------------------------------------------------------------------------------------
template <int FMT, int MR>
__device__ __forceinline__ void warp_dot(const uint16_t* __restrict__ x0, long long ldx, int mr,
                                         const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, int K,
                                         int lane, float (&acc)[MR]) {
  const uint16_t* xr[MR];
#pragma unroll
  for (int m = 0; m < MR; ++m) xr[m] = x0 + static_cast<long long>(m < mr ? m : mr - 1) * ldx;
  const bool xvec = aligned_to(x0, 16) && ((ldx & 7) == 0);

  if constexpr (FMT == kBF16) {
    const uint16_t* wr = reinterpret_cast<const uint16_t*>(w);
    const bool vec = xvec && aligned_to(w, 16);
    const int nch = K >> 3;
    for (int c = lane; c < nch; c += kWarp) {
      float wf[8];
      load_bf16x8(wr + c * 8, vec, wf);
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        float xf[8];
        load_bf16x8(xr[m] + c * 8, vec, xf);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m] = fmaf(xf[i], wf[i], acc[m]);
      }
    }
    for (int k = (nch << 3) + lane; k < K; k += kWarp) {
      const float wv = bf2f(__ldg(wr + k));
#pragma unroll
      for (int m = 0; m < MR; ++m) acc[m] = fmaf(bf2f(__ldg(xr[m] + k)), wv, acc[m]);
    }
  } else if constexpr (FMT == kMXFP8) {
    const bool wvec = aligned_to(w, 8);
    const int nch = K >> 3;
    for (int c = lane; c < nch; c += kWarp) {
      const uint2 wb = load_bytes8(w + c * 8, wvec);
      const float sc = ue8m0_to_f(__ldg(s + (c >> 2)));
      float wf[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wf[i] = __fmul_rn(e4m3_to_f((wb.x >> (8 * i)) & 0xffu), sc);      // exact: power-of-two scale
        wf[4 + i] = __fmul_rn(e4m3_to_f((wb.y >> (8 * i)) & 0xffu), sc);
      }
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        float xf[8];
        load_bf16x8(xr[m] + c * 8, xvec, xf);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m] = fmaf(xf[i], wf[i], acc[m]);
      }
    }
  } else {
    const bool wvec = aligned_to(w, 8);
    const int nch = K >> 4;
    for (int c = lane; c < nch; c += kWarp) {
      const uint2 wb = load_bytes8(w + c * 8, wvec);
      const float sc = e4m3_to_f(__ldg(s + c));
      float wf[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t b0 = (wb.x >> (8 * i)) & 0xffu, b1 = (wb.y >> (8 * i)) & 0xffu;
        wf[2 * i] = fp4_to_f(b0 & 15u);
        wf[2 * i + 1] = fp4_to_f(b0 >> 4);
        wf[8 + 2 * i] = fp4_to_f(b1 & 15u);
        wf[8 + 2 * i + 1] = fp4_to_f(b1 >> 4);
      }
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        float xf[8], xg[8];
        load_bf16x8(xr[m] + c * 16, xvec, xf);
        load_bf16x8(xr[m] + c * 16 + 8, xvec, xg);
        float p = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) p = fmaf(xf[i], wf[i], p);
#pragma unroll
        for (int i = 0; i < 8; ++i) p = fmaf(xg[i], wf[8 + i], p);
        acc[m] = fmaf(p, sc, acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MR; ++m) acc[m] = warp_sum(acc[m]);
}

// Bytes in one weight row / scale row for a format.
__host__ __device__ __forceinline__ long long weight_row_bytes(int fmt, int K) {
  return fmt == kBF16 ? 2LL * K : (fmt == kMXFP8 ? static_cast<long long>(K) : static_cast<long long>(K) / 2);
}
__host__ __device__ __forceinline__ long long scale_row_bytes(int fmt, int K) {
  return fmt == kMXFP8 ? K / 32 : (fmt == kNVFP4 ? K / 16 : 0);
}

}  // namespace bf::qwen4::dev
