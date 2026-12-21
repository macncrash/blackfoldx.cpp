// Native lossless DeepSeek-V4.1-Flash-1214 Blackwell CUDA kernels (SM120/SM121):
//   - Multi-row vectorized FP8 (F8_E4M3 + F8_E8M0 32x32) GEMV (M=1..8) + vectorized unpack + cuBLAS
//   - Multi-row vectorized BF16 GEMV (M=1..8) + cuBLAS
//   - Device-grouped MXFP4 (I8 E2M1 + F8_E8M0 1x32) routed MoE:
//       * R == 1: fused single-pass W1+W3+SwiGLU & W2
//       * 2 <= R <= 16: unique-expert grouped decode kernel (streams each expert's weights ONCE)
//       * R > 16: tiled BF16 Tensor-Core (mma.m16n8k16) grouped MoE (exact lossless E2M1*UE8M0->BF16)
//   - Shared FP8 32x32 expert:
//       * R <= 8: multi-row vectorized fused W1+W3+SwiGLU & W2
//       * R > 8: vectorized FP8->BF16 unpack + cuBLAS BF16 Tensor Core GEMM (beta=1 accum on W2)
#include "blackfold/dsv41_mxfp4.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace bf::dsv41 {
namespace {

constexpr int kMaxGroupedExperts = 1024;
constexpr int kDecodeTileM = 8;
constexpr int kPrefillBM = 32;
constexpr int kPrefillBN = 64;

struct MoeTile {
  int32_t exp_id;
  int32_t start;
  int32_t count;
};

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
  if (s == 0xFFu) return 0.0f;
  if (s == 0x00u) return __uint_as_float(0x00400000u);  // 2^-127
  return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  const uint32_t u = b;
  const uint32_t abs_u = u & 0x7Fu;
  if (abs_u == 0x7Fu) return 0.0f;
  const uint32_t sign = (u & 0x80u) << 24;
  const uint32_t exp = abs_u >> 3;
  const uint32_t man = abs_u & 7u;
  if (exp == 0u) {
    return __uint_as_float(sign | __float_as_uint(static_cast<float>(man) * (1.0f / 512.0f)));
  }
  return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
}

__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
  static constexpr float kLut[16] = {
       0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[nib & 15u];
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t u) {
  return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162_raw r = __nv_bfloat162_raw(__floats2bfloat162_rn(lo, hi));
  return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

__device__ __forceinline__ uint32_t e2m1_byte_to_bf16x2(uint32_t byte, float sc) {
  const float v0 = e2m1_nib_to_f32(byte & 15u) * sc;
  const float v1 = e2m1_nib_to_f32((byte >> 4) & 15u) * sc;
  return pack_bf16x2(v0, v1);
}

__device__ __forceinline__ void unpack_fp8x4(uint32_t word, float sc, float* out4) {
  out4[0] = e4m3_to_f32(static_cast<uint8_t>(word & 0xFFu)) * sc;
  out4[1] = e4m3_to_f32(static_cast<uint8_t>((word >> 8) & 0xFFu)) * sc;
  out4[2] = e4m3_to_f32(static_cast<uint8_t>((word >> 16) & 0xFFu)) * sc;
  out4[3] = e4m3_to_f32(static_cast<uint8_t>((word >> 24) & 0xFFu)) * sc;
}

__device__ __forceinline__ void unpack_fp8x4_to_bf16x2(uint32_t word, float sc, uint32_t& lo_pair,
                                                       uint32_t& hi_pair) {
  const float f0 = e4m3_to_f32(static_cast<uint8_t>(word & 0xFFu)) * sc;
  const float f1 = e4m3_to_f32(static_cast<uint8_t>((word >> 8) & 0xFFu)) * sc;
  const float f2 = e4m3_to_f32(static_cast<uint8_t>((word >> 16) & 0xFFu)) * sc;
  const float f3 = e4m3_to_f32(static_cast<uint8_t>((word >> 24) & 0xFFu)) * sc;
  lo_pair = pack_bf16x2(f0, f1);
  hi_pair = pack_bf16x2(f2, f3);
}

__device__ __forceinline__ void unpack_e2m1x8(uint32_t word, float sc, float* out8) {
  out8[0] = e2m1_nib_to_f32(word & 15u) * sc;
  out8[1] = e2m1_nib_to_f32((word >> 4) & 15u) * sc;
  out8[2] = e2m1_nib_to_f32((word >> 8) & 15u) * sc;
  out8[3] = e2m1_nib_to_f32((word >> 12) & 15u) * sc;
  out8[4] = e2m1_nib_to_f32((word >> 16) & 15u) * sc;
  out8[5] = e2m1_nib_to_f32((word >> 20) & 15u) * sc;
  out8[6] = e2m1_nib_to_f32((word >> 24) & 15u) * sc;
  out8[7] = e2m1_nib_to_f32((word >> 28) & 15u) * sc;
}

__device__ __forceinline__ float dot_bf16x8_f32(const uint4& xv, const float* wf, float acc) {
  acc = fmaf(wf[0], bf16_lo_to_f32(xv.x), acc);
  acc = fmaf(wf[1], bf16_hi_to_f32(xv.x), acc);
  acc = fmaf(wf[2], bf16_lo_to_f32(xv.y), acc);
  acc = fmaf(wf[3], bf16_hi_to_f32(xv.y), acc);
  acc = fmaf(wf[4], bf16_lo_to_f32(xv.z), acc);
  acc = fmaf(wf[5], bf16_hi_to_f32(xv.z), acc);
  acc = fmaf(wf[6], bf16_lo_to_f32(xv.w), acc);
  acc = fmaf(wf[7], bf16_hi_to_f32(xv.w), acc);
  return acc;
}

__device__ __forceinline__ void mma_bf16_16816(float (&d)[4], uint32_t a0, uint32_t a1,
                                               uint32_t a2, uint32_t a3, uint32_t b0,
                                               uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  return v;
}

__device__ __forceinline__ int block_excl_scan_256(int v, int* wsum, int& total) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int w = static_cast<int>(threadIdx.x) >> 5;
  int inc = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
    if (lane >= off) inc += n;
  }
  if (lane == 31) wsum[w] = inc;
  __syncthreads();
  if (w == 0) {
    int s = (lane < 8) ? wsum[lane] : 0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n = __shfl_up_sync(0xFFFFFFFFu, s, off);
      if (lane >= off) s += n;
    }
    wsum[lane] = s;
  }
  __syncthreads();
  const int prefix = (w > 0) ? wsum[w - 1] : 0;
  total = wsum[7];
  __syncthreads();
  return prefix + inc - v;
}

__device__ __forceinline__ float swiglu_f32(float g, float u, float swiglu_limit) {
  if (swiglu_limit > 0.0f) {
    g = fminf(g, swiglu_limit);
    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
  }
  const float silu = g / (1.0f + expf(-g));
  return silu * u;
}

// ============================================================================
// 1. Multi-Row Vectorized FP8 (F8_E4M3 + F8_E8M0 32x32) GEMV & Vectorized Unpack
// ============================================================================

// Grid: (N + 3) / 4, Block: 128 (4 warps, 1 output row per warp across all kM rows).
// Streams each 16-byte FP8 weight chunk ONCE via coalesced uint4 loads and accumulates kM rows.
template <int kM>
__global__ void __launch_bounds__(128)
k_fp8_32x32_gemv_mr(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                    void* __restrict__ Y, int64_t ldy, int y_f32, int N, int K) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row_n = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row_n >= N) return;

  const uint8_t* wrow = W + static_cast<int64_t>(row_n) * K;
  const int kb = (K + 31) >> 5;
  const uint8_t* srow = S + static_cast<int64_t>(row_n >> 5) * kb;

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  const bool vec16 = ((K & 15) == 0) && ((ldx & 7) == 0) &&
                     ((reinterpret_cast<uintptr_t>(W) & 15u) == 0) &&
                     ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  if (vec16) {
    const int n16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(wrow);
    for (int v = lane; v < n16; v += 32) {
      const float sc = ue8m0_to_f32(srow[v >> 1]);
      const uint4 wpk = w16[v];
      float wf[8];
      unpack_fp8x4(wpk.x, sc, wf + 0);
      unpack_fp8x4(wpk.y, sc, wf + 4);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4 xv0 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * ldx)[2 * v];
        acc[m] = dot_bf16x8_f32(xv0, wf, acc[m]);
      }
      unpack_fp8x4(wpk.z, sc, wf + 0);
      unpack_fp8x4(wpk.w, sc, wf + 4);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4 xv1 =
            reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * ldx)[2 * v + 1];
        acc[m] = dot_bf16x8_f32(xv1, wf, acc[m]);
      }
    }
  } else {
    for (int b = 0; b < kb; ++b) {
      const int k = b * 32 + lane;
      if (k < K) {
        const float wv = e4m3_to_f32(wrow[k]) * ue8m0_to_f32(srow[b]);
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          acc[m] = fmaf(wv, __bfloat162float(X[static_cast<int64_t>(m) * ldx + k]), acc[m]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = warp_sum(acc[m]);

  if (lane == 0) {
    if (y_f32) {
      float* Yf = reinterpret_cast<float*>(Y);
#pragma unroll
      for (int m = 0; m < kM; ++m) Yf[static_cast<int64_t>(m) * ldy + row_n] = acc[m];
    } else {
      __nv_bfloat16* Yb = reinterpret_cast<__nv_bfloat16*>(Y);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        Yb[static_cast<int64_t>(m) * ldy + row_n] = __float2bfloat16_rn(acc[m]);
      }
    }
  }
}

void launch_fp8_gemv_mr(const __nv_bfloat16* X, int64_t ldx, const uint8_t* W, const uint8_t* S,
                        void* Y, int64_t ldy, int y_f32, size_t m, int N, int K,
                        cudaStream_t cu_s) {
  const uint32_t grid = static_cast<uint32_t>((N + 3) / 4);
  for (size_t m0 = 0; m0 < m; m0 += 8) {
    const size_t cm = std::min<size_t>(8, m - m0);
    const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * ldx;
    void* ym = y_f32 ? static_cast<void*>(reinterpret_cast<float*>(Y) + static_cast<int64_t>(m0) * ldy)
                     : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(Y) +
                                          static_cast<int64_t>(m0) * ldy);
    switch (cm) {
      case 1: k_fp8_32x32_gemv_mr<1><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 2: k_fp8_32x32_gemv_mr<2><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 3: k_fp8_32x32_gemv_mr<3><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 4: k_fp8_32x32_gemv_mr<4><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 5: k_fp8_32x32_gemv_mr<5><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 6: k_fp8_32x32_gemv_mr<6><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 7: k_fp8_32x32_gemv_mr<7><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      default: k_fp8_32x32_gemv_mr<8><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
    }
  }
}

// Vectorized unpack FP8 (F8_E4M3 + F8_E8M0 32x32) [N, K] -> BF16 [N, K] when K % 32 == 0.
// Each thread loads 16 FP8 bytes (uint4) and writes 16 BF16 elements (two uint4 stores), zero div.
__global__ void __launch_bounds__(256)
k_unpack_fp8_32x32_bf16_vec(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                            __nv_bfloat16* __restrict__ out, int N, int K) {
  const int k16 = K >> 4;
  const int kb = K >> 5;
  const int v = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
  const int n = static_cast<int>(blockIdx.y) * 8 + static_cast<int>(threadIdx.y);
  if (v >= k16 || n >= N) return;

  const float sc = ue8m0_to_f32(S[static_cast<int64_t>(n >> 5) * kb + (v >> 1)]);
  const uint4 wpk = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K)[v];

  uint4 o0, o1;
  unpack_fp8x4_to_bf16x2(wpk.x, sc, o0.x, o0.y);
  unpack_fp8x4_to_bf16x2(wpk.y, sc, o0.z, o0.w);
  unpack_fp8x4_to_bf16x2(wpk.z, sc, o1.x, o1.y);
  unpack_fp8x4_to_bf16x2(wpk.w, sc, o1.z, o1.w);

  uint4* out16 = reinterpret_cast<uint4*>(out + static_cast<int64_t>(n) * K);
  out16[2 * v] = o0;
  out16[2 * v + 1] = o1;
}

// Scalar fallback unpack for arbitrary K or unaligned pointers.
__global__ void __launch_bounds__(256)
k_unpack_fp8_32x32_bf16(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                        __nv_bfloat16* __restrict__ out, int N, int K) {
  const int64_t total = static_cast<int64_t>(N) * K;
  const int kb = (K + 31) >> 5;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int n = static_cast<int>(idx / K);
    const int k = static_cast<int>(idx - static_cast<int64_t>(n) * K);
    const float sc = ue8m0_to_f32(S[static_cast<int64_t>(n >> 5) * kb + (k >> 5)]);
    out[idx] = __float2bfloat16_rn(e4m3_to_f32(W[idx]) * sc);
  }
}

void launch_unpack_fp8_32x32_bf16(uint64_t w_fp8, uint64_t s_ue8m0, uint64_t out_bf16, int N,
                                  int K, cudaStream_t cu_s) {
  if (N <= 0 || K <= 0) return;
  const int ny_blocks = (N + 7) / 8;
  if (((K & 31) == 0) && ((w_fp8 & 15ull) == 0) && ((out_bf16 & 15ull) == 0) &&
      (ny_blocks <= 65535)) {
    const int k16 = K >> 4;
    dim3 ugrid(static_cast<uint32_t>((k16 + 31) / 32), static_cast<uint32_t>(ny_blocks));
    dim3 ublk(32, 8);
    k_unpack_fp8_32x32_bf16_vec<<<ugrid, ublk, 0, cu_s>>>(
        reinterpret_cast<const uint8_t*>(w_fp8), reinterpret_cast<const uint8_t*>(s_ue8m0),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), N, K);
  } else {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    const uint32_t blk = static_cast<uint32_t>(std::min<size_t>((total + 255) / 256, 65535));
    k_unpack_fp8_32x32_bf16<<<blk, 256, 0, cu_s>>>(
        reinterpret_cast<const uint8_t*>(w_fp8), reinterpret_cast<const uint8_t*>(s_ue8m0),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), N, K);
  }
}

// ============================================================================
// 2. Multi-Row Vectorized BF16 GEMV (head.weight, compressor, indexer.wk at small M)
// ============================================================================

template <int kM>
__global__ void __launch_bounds__(128)
k_bf16_gemv_mr(const __nv_bfloat16* __restrict__ X, int64_t ldx,
               const __nv_bfloat16* __restrict__ W,
               void* __restrict__ Y, int64_t ldy, int y_f32, int N, int K) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row_n = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row_n >= N) return;

  const __nv_bfloat16* wrow = W + static_cast<int64_t>(row_n) * K;
  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  const bool vec8 = ((K & 7) == 0) && ((ldx & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(W) & 15u) == 0) &&
                    ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  if (vec8) {
    const int k8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    for (int i = lane; i < k8; i += 32) {
      const uint4 wv = w4[i];
      float wf[8];
      wf[0] = bf16_lo_to_f32(wv.x);
      wf[1] = bf16_hi_to_f32(wv.x);
      wf[2] = bf16_lo_to_f32(wv.y);
      wf[3] = bf16_hi_to_f32(wv.y);
      wf[4] = bf16_lo_to_f32(wv.z);
      wf[5] = bf16_hi_to_f32(wv.z);
      wf[6] = bf16_lo_to_f32(wv.w);
      wf[7] = bf16_hi_to_f32(wv.w);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4 xv = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * ldx)[i];
        acc[m] = dot_bf16x8_f32(xv, wf, acc[m]);
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      const float wf = __bfloat162float(wrow[k]);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        acc[m] = fmaf(wf, __bfloat162float(X[static_cast<int64_t>(m) * ldx + k]), acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = warp_sum(acc[m]);

  if (lane == 0) {
    if (y_f32) {
      float* Yf = reinterpret_cast<float*>(Y);
#pragma unroll
      for (int m = 0; m < kM; ++m) Yf[static_cast<int64_t>(m) * ldy + row_n] = acc[m];
    } else {
      __nv_bfloat16* Yb = reinterpret_cast<__nv_bfloat16*>(Y);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        Yb[static_cast<int64_t>(m) * ldy + row_n] = __float2bfloat16_rn(acc[m]);
      }
    }
  }
}

void launch_bf16_gemv_mr(const __nv_bfloat16* X, int64_t ldx, const __nv_bfloat16* W, void* Y,
                         int64_t ldy, int y_f32, size_t m, int N, int K, cudaStream_t cu_s) {
  const uint32_t grid = static_cast<uint32_t>((N + 3) / 4);
  for (size_t m0 = 0; m0 < m; m0 += 8) {
    const size_t cm = std::min<size_t>(8, m - m0);
    const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * ldx;
    void* ym = y_f32 ? static_cast<void*>(reinterpret_cast<float*>(Y) + static_cast<int64_t>(m0) * ldy)
                     : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(Y) +
                                          static_cast<int64_t>(m0) * ldy);
    switch (cm) {
      case 1: k_bf16_gemv_mr<1><<<grid, 128, 0, cu_s>>>(xm, ldx, W, ym, ldy, y_f32, N, K); break;
      case 2: k_bf16_gemv_mr<2><<<grid, 128, 0, cu_s>>>(xm, ldx, W, ym, ldy, y_f32, N, K); break;
      case 3: k_bf16_gemv_mr<3><<<grid, 128, 0, cu_s>>>(xm, ldx, W, ym, ldy, y_f32, N, K); break;
      case 4: k_bf16_gemv_mr<4><<<grid, 128, 0, cu_s>>>(xm, ldx, W, ym, ldy, y_f32, N, K); break;
      case 5: k_bf16_gemv_mr<5><<<grid, 128, 0, cu_s>>>(xm, ldx, W, ym, ldy, y_f32, N, K); break;
      case 6: k_bf16_gemv_mr<6><<<grid, 128, 0, cu_s>>>(xm, ldx, W, ym, ldy, y_f32, N, K); break;
      case 7: k_bf16_gemv_mr<7><<<grid, 128, 0, cu_s>>>(xm, ldx, W, ym, ldy, y_f32, N, K); break;
      default: k_bf16_gemv_mr<8><<<grid, 128, 0, cu_s>>>(xm, ldx, W, ym, ldy, y_f32, N, K); break;
    }
  }
}

// ============================================================================
// 3. Optional post-linear RoPE on BF16 output [M, H * HD] (matches Exl3RopeOut)
// ============================================================================

__global__ void __launch_bounds__(256)
k_rope_out_bf16(__nv_bfloat16* __restrict__ Y, int64_t ldy,
                const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
                const int64_t* __restrict__ pos, int M, int H, int HD, int RD) {
  const int m = static_cast<int>(blockIdx.y);
  const int h = static_cast<int>(blockIdx.x);
  const int half = RD >> 1;
  const int j = static_cast<int>(threadIdx.x);
  if (m >= M || h >= H || j >= half) return;
  const int64_t p = pos[m];
  const float c = cos_tbl[p * half + j];
  const float s = sin_tbl[p * half + j];
  __nv_bfloat16* row = Y + static_cast<int64_t>(m) * ldy + static_cast<int64_t>(h) * HD + (HD - RD);
  const float a = __bfloat162float(row[2 * j]);
  const float b = __bfloat162float(row[2 * j + 1]);
  row[2 * j] = __float2bfloat16_rn(a * c - b * s);
  row[2 * j + 1] = __float2bfloat16_rn(a * s + b * c);
}

// ============================================================================
// 4. Device-Side Expert Grouping & Routed MXFP4 MoE Kernels
// ============================================================================

// Single-CTA O(P + E) histogram + exclusive prefix sum + tile worklist + scatter.
// CUDA-graph capturable (zero host sync).
__global__ void __launch_bounds__(256)
k_mxfp4_group_experts(const int32_t* __restrict__ pick, int R, int slots, int top_k,
                      int n_routed, int tile_m,
                      int32_t* __restrict__ sorted_pair,
                      MoeTile* __restrict__ tiles,
                      int32_t* __restrict__ num_tiles) {
  __shared__ int s_cnt[kMaxGroupedExperts];
  __shared__ int s_run[kMaxGroupedExperts];
  __shared__ int wsum[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t P = static_cast<int64_t>(R) * static_cast<int64_t>(top_k);
  if (P <= 0 || n_routed <= 0 || tile_m <= 0) {
    if (tid == 0) *num_tiles = 0;
    return;
  }

  for (int e = tid; e < n_routed; e += 256) s_cnt[e] = 0;
  __syncthreads();

  for (int64_t i = tid; i < P; i += 256) {
    const int64_t r = i / top_k;
    const int64_t s = i - r * top_k;
    const int e = pick[r * slots + s];
    if (e >= 0 && e < n_routed) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  int carry_off = 0;
  int carry_t = 0;
  for (int base = 0; base < n_routed; base += 256) {
    const int e = base + tid;
    const int c = (e < n_routed) ? s_cnt[e] : 0;
    const int nt = (c > 0) ? ((c + tile_m - 1) / tile_m) : 0;
    int tot_off = 0, tot_t = 0;
    const int off = carry_off + block_excl_scan_256(c, wsum, tot_off);
    const int t0 = carry_t + block_excl_scan_256(nt, wsum, tot_t);
    if (e < n_routed) {
      s_run[e] = off;
      for (int t = 0; t < nt; ++t) {
        const int t_start = off + t * tile_m;
        const int t_cnt = min(tile_m, c - t * tile_m);
        tiles[t0 + t] = MoeTile{e, t_start, t_cnt};
      }
    }
    carry_off += tot_off;
    carry_t += tot_t;
  }
  if (tid == 0) *num_tiles = carry_t;
  __syncthreads();

  for (int64_t i = tid; i < P; i += 256) {
    const int64_t r = i / top_k;
    const int64_t s = i - r * top_k;
    const int e = pick[r * slots + s];
    if (e >= 0 && e < n_routed) {
      const int pos = atomicAdd(&s_run[e], 1);
      sorted_pair[pos] = static_cast<int32_t>(i);
    }
  }
}

// 4A. Single-token (R == 1) / ungrouped fallback: fused W1+W3+SwiGLU reading xrow ONCE.
__global__ void __launch_bounds__(128)
k_mxfp4_moe_w13_swiglu(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
                       const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
                       const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                       const int32_t* __restrict__ pick, const float* __restrict__ wts,
                       __nv_bfloat16* __restrict__ act_out,
                       int R, int slots, int top_k, int n_routed, int width, int hidden,
                       float swiglu_limit) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int j = static_cast<int>(blockIdx.x) * 4 + warp;
  const int rs = static_cast<int>(blockIdx.y);
  if (j >= width || rs >= R * top_k) return;

  const int r = rs / top_k;
  const int s = rs - r * top_k;
  const int e = pick[r * slots + s];
  if (e < 0 || e >= n_routed) {
    if (lane == 0) act_out[static_cast<int64_t>(rs) * width + j] = __float2bfloat16_rn(0.0f);
    return;
  }

  const int64_t row_idx = static_cast<int64_t>(e) * width + j;
  const int64_t w_off = row_idx * (hidden >> 1);
  const int64_t s_off = row_idx * (hidden >> 5);
  const __nv_bfloat16* xrow = X + static_cast<int64_t>(r) * x_stride;

  const int nb = hidden >> 5;
  const uint4* w1_16 = reinterpret_cast<const uint4*>(W1 + w_off);
  const uint4* w3_16 = reinterpret_cast<const uint4*>(W3 + w_off);
  const uint8_t* s1_b = S1 + s_off;
  const uint8_t* s3_b = S3 + s_off;
  const bool x_vec16 = ((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const uint4* x8 = reinterpret_cast<const uint4*>(xrow);

  float g = 0.0f, u = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const float sc1 = ue8m0_to_f32(s1_b[b]);
    const float sc3 = ue8m0_to_f32(s3_b[b]);
    const uint4 pk1 = w1_16[b];
    const uint4 pk3 = w3_16[b];
    const uint32_t w1w[4] = {pk1.x, pk1.y, pk1.z, pk1.w};
    const uint32_t w3w[4] = {pk3.x, pk3.y, pk3.z, pk3.w};
    float w1f[8], w3f[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8(w1w[q], sc1, w1f);
      unpack_e2m1x8(w3w[q], sc3, w3f);
      if (x_vec16) {
        const uint4 xv = x8[b * 4 + q];
        g = dot_bf16x8_f32(xv, w1f, g);
        u = dot_bf16x8_f32(xv, w3f, u);
      } else {
        const __nv_bfloat16* xp = xrow + b * 32 + q * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float xf = __bfloat162float(xp[k]);
          g = fmaf(w1f[k], xf, g);
          u = fmaf(w3f[k], xf, u);
        }
      }
    }
  }
  g = warp_sum(g);
  u = warp_sum(u);
  if (lane == 0) {
    const float val = swiglu_f32(g, u, swiglu_limit) * wts[r * slots + s];
    act_out[static_cast<int64_t>(rs) * width + j] = __float2bfloat16_rn(val);
  }
}

__global__ void __launch_bounds__(128)
k_mxfp4_moe_w2_accum(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                     const __nv_bfloat16* __restrict__ act_in,
                     const int32_t* __restrict__ pick,
                     float* __restrict__ out_f32,
                     int R, int slots, int top_k, int n_routed, int width, int hidden) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int h = static_cast<int>(blockIdx.x) * 4 + warp;
  const int rs = static_cast<int>(blockIdx.y);
  if (h >= hidden || rs >= R * top_k) return;

  const int r = rs / top_k;
  const int s = rs - r * top_k;
  const int e = pick[r * slots + s];
  if (e < 0 || e >= n_routed) return;

  const int64_t row_idx = static_cast<int64_t>(e) * hidden + h;
  const int64_t w_off = row_idx * (width >> 1);
  const int64_t s_off = row_idx * (width >> 5);
  const __nv_bfloat16* arow = act_in + static_cast<int64_t>(rs) * width;

  const int nb = width >> 5;
  const uint4* w2_16 = reinterpret_cast<const uint4*>(W2 + w_off);
  const uint8_t* s2_b = S2 + s_off;
  const bool a_vec16 = ((reinterpret_cast<uintptr_t>(act_in) & 15u) == 0);
  const uint4* a8 = reinterpret_cast<const uint4*>(arow);

  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const float sc2 = ue8m0_to_f32(s2_b[b]);
    const uint4 pk2 = w2_16[b];
    const uint32_t w2w[4] = {pk2.x, pk2.y, pk2.z, pk2.w};
    float w2f[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8(w2w[q], sc2, w2f);
      if (a_vec16) {
        acc = dot_bf16x8_f32(a8[b * 4 + q], w2f, acc);
      } else {
        const __nv_bfloat16* ap = arow + b * 32 + q * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(w2f[k], __bfloat162float(ap[k]), acc);
      }
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    atomicAdd(&out_f32[static_cast<int64_t>(r) * hidden + h], acc);
  }
}

// 4B. Decode / Verify Unique-Expert Grouped MXFP4 (2 <= R <= 16, kDecodeTileM = 8):
// Streams each unique expert's weights ONCE across all tokens in the tile (zero duplicate reads
// across W=6 DSpark verify rows!).
__global__ void __launch_bounds__(128)
k_mxfp4_decode_w13_swiglu(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
                          const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
                          const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                          const float* __restrict__ wts,
                          const int32_t* __restrict__ sorted_pair,
                          const MoeTile* __restrict__ tiles,
                          const int32_t* __restrict__ num_tiles,
                          __nv_bfloat16* __restrict__ act_out,
                          int slots, int top_k, int width, int hidden, float swiglu_limit) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  __shared__ int32_t s_r[kDecodeTileM];
  __shared__ int32_t s_rs[kDecodeTileM];
  __shared__ float s_wt[kDecodeTileM];

  const MoeTile tl = tiles[tile_idx];
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < count) {
    const int rs = sorted_pair[tl.start + tid];
    const int r = rs / top_k;
    const int s = rs - r * top_k;
    s_rs[tid] = rs;
    s_r[tid] = r;
    s_wt[tid] = wts[r * slots + s];
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = static_cast<int>(blockIdx.x) * 4 + warp;
  if (j >= width) return;

  const int e = tl.exp_id;
  const int64_t row_idx = static_cast<int64_t>(e) * width + j;
  const int64_t w_off = row_idx * (hidden >> 1);
  const int64_t s_off = row_idx * (hidden >> 5);

  const int nb = hidden >> 5;
  const uint4* w1_16 = reinterpret_cast<const uint4*>(W1 + w_off);
  const uint4* w3_16 = reinterpret_cast<const uint4*>(W3 + w_off);
  const uint8_t* s1_b = S1 + s_off;
  const uint8_t* s3_b = S3 + s_off;

  const bool x_vec16 = ((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);

  float g_acc[kDecodeTileM];
  float u_acc[kDecodeTileM];
#pragma unroll
  for (int m = 0; m < kDecodeTileM; ++m) {
    g_acc[m] = 0.0f;
    u_acc[m] = 0.0f;
  }

  for (int b = lane; b < nb; b += 32) {
    const float sc1 = ue8m0_to_f32(s1_b[b]);
    const float sc3 = ue8m0_to_f32(s3_b[b]);
    const uint4 pk1 = w1_16[b];
    const uint4 pk3 = w3_16[b];
    const uint32_t w1w[4] = {pk1.x, pk1.y, pk1.z, pk1.w};
    const uint32_t w3w[4] = {pk3.x, pk3.y, pk3.z, pk3.w};
    float w1f[8], w3f[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8(w1w[q], sc1, w1f);
      unpack_e2m1x8(w3w[q], sc3, w3f);
      for (int m = 0; m < count; ++m) {
        const __nv_bfloat16* xrow = X + static_cast<int64_t>(s_r[m]) * x_stride;
        if (x_vec16) {
          const uint4 xv = reinterpret_cast<const uint4*>(xrow)[b * 4 + q];
          g_acc[m] = dot_bf16x8_f32(xv, w1f, g_acc[m]);
          u_acc[m] = dot_bf16x8_f32(xv, w3f, u_acc[m]);
        } else {
          const __nv_bfloat16* xp = xrow + b * 32 + q * 8;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float xf = __bfloat162float(xp[k]);
            g_acc[m] = fmaf(w1f[k], xf, g_acc[m]);
            u_acc[m] = fmaf(w3f[k], xf, u_acc[m]);
          }
        }
      }
    }
  }

  for (int m = 0; m < count; ++m) {
    const float g = warp_sum(g_acc[m]);
    const float u = warp_sum(u_acc[m]);
    if (lane == 0) {
      const float val = swiglu_f32(g, u, swiglu_limit) * s_wt[m];
      act_out[static_cast<int64_t>(s_rs[m]) * width + j] = __float2bfloat16_rn(val);
    }
  }
}

__global__ void __launch_bounds__(128)
k_mxfp4_decode_w2_accum(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                        const __nv_bfloat16* __restrict__ act_in,
                        const int32_t* __restrict__ sorted_pair,
                        const MoeTile* __restrict__ tiles,
                        const int32_t* __restrict__ num_tiles,
                        float* __restrict__ out_f32,
                        int top_k, int width, int hidden) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  __shared__ int32_t s_r[kDecodeTileM];
  __shared__ int32_t s_rs[kDecodeTileM];

  const MoeTile tl = tiles[tile_idx];
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < count) {
    const int rs = sorted_pair[tl.start + tid];
    s_rs[tid] = rs;
    s_r[tid] = rs / top_k;
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.x) * 4 + warp;
  if (h >= hidden) return;

  const int e = tl.exp_id;
  const int64_t row_idx = static_cast<int64_t>(e) * hidden + h;
  const int64_t w_off = row_idx * (width >> 1);
  const int64_t s_off = row_idx * (width >> 5);

  const int nb = width >> 5;
  const uint4* w2_16 = reinterpret_cast<const uint4*>(W2 + w_off);
  const uint8_t* s2_b = S2 + s_off;
  const bool a_vec16 = ((reinterpret_cast<uintptr_t>(act_in) & 15u) == 0);

  float acc[kDecodeTileM];
#pragma unroll
  for (int m = 0; m < kDecodeTileM; ++m) acc[m] = 0.0f;

  for (int b = lane; b < nb; b += 32) {
    const float sc2 = ue8m0_to_f32(s2_b[b]);
    const uint4 pk2 = w2_16[b];
    const uint32_t w2w[4] = {pk2.x, pk2.y, pk2.z, pk2.w};
    float w2f[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8(w2w[q], sc2, w2f);
      for (int m = 0; m < count; ++m) {
        const __nv_bfloat16* arow = act_in + static_cast<int64_t>(s_rs[m]) * width;
        if (a_vec16) {
          acc[m] = dot_bf16x8_f32(reinterpret_cast<const uint4*>(arow)[b * 4 + q], w2f, acc[m]);
        } else {
          const __nv_bfloat16* ap = arow + b * 32 + q * 8;
#pragma unroll
          for (int k = 0; k < 8; ++k) acc[m] = fmaf(w2f[k], __bfloat162float(ap[k]), acc[m]);
        }
      }
    }
  }

  for (int m = 0; m < count; ++m) {
    const float val = warp_sum(acc[m]);
    if (lane == 0) {
      atomicAdd(&out_f32[static_cast<int64_t>(s_r[m]) * hidden + h], val);
    }
  }
}

// 4C. Prefill Tiled BF16 Tensor-Core Grouped MXFP4 MoE (R >= 16):
// Tile: BM = 32 tokens x BN = 64 output cols x BK = 32 (1 MXFP4 block), Block = 128 (4 warps).
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with on-the-fly E2M1*UE8M0->BF16
// register unpacking (exact across normal UE8M0 exponents with subnormal rounding only at extreme
// UE8M0 == 0, i.e., 2^-127 * 0.5; zero activation quantization drift; up to 32x weight reuse).
__global__ void __launch_bounds__(128, 2)
k_mxfp4_prefill_tc_w13_swiglu(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
                              const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
                              const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                              const float* __restrict__ wts,
                              const int32_t* __restrict__ sorted_pair,
                              const MoeTile* __restrict__ tiles,
                              const int32_t* __restrict__ num_tiles,
                              __nv_bfloat16* __restrict__ act_out,
                              int slots, int top_k, int width, int hidden, float swiglu_limit) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  __shared__ int32_t s_r[kPrefillBM];
  __shared__ int32_t s_rs[kPrefillBM];
  __shared__ float s_wt[kPrefillBM];
  __shared__ uint32_t s_X[kPrefillBM][17];  // 32 rows x 16 bf16x2 pairs (padded stride 17)

  const MoeTile tl = tiles[tile_idx];
  const int e = tl.exp_id;
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);

  if (tid < kPrefillBM) {
    if (tid < count) {
      const int rs = sorted_pair[tl.start + tid];
      const int r = rs / top_k;
      const int s = rs - r * top_k;
      s_rs[tid] = rs;
      s_r[tid] = r;
      s_wt[tid] = wts[r * slots + s];
    } else {
      s_rs[tid] = -1;
      s_r[tid] = -1;
      s_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n0 = static_cast<int>(blockIdx.x) * kPrefillBN;
  const int row0 = n0 + wid * 16 + g;
  const int row1 = row0 + 8;
  const bool live0 = (row0 < width);
  const bool live1 = (row1 < width);

  const int nb = hidden >> 5;
  const int64_t w_stride_u32 = hidden >> 3;
  const int64_t s_stride = nb;

  const int64_t idx0 = static_cast<int64_t>(e) * width + (live0 ? row0 : 0);
  const int64_t idx1 = static_cast<int64_t>(e) * width + (live1 ? row1 : 0);
  const uint32_t* w1_r0 = reinterpret_cast<const uint32_t*>(W1) + idx0 * w_stride_u32;
  const uint32_t* w1_r1 = reinterpret_cast<const uint32_t*>(W1) + idx1 * w_stride_u32;
  const uint8_t* s1_r0 = S1 + idx0 * s_stride;
  const uint8_t* s1_r1 = S1 + idx1 * s_stride;

  const uint32_t* w3_r0 = reinterpret_cast<const uint32_t*>(W3) + idx0 * w_stride_u32;
  const uint32_t* w3_r1 = reinterpret_cast<const uint32_t*>(W3) + idx1 * w_stride_u32;
  const uint8_t* s3_r0 = S3 + idx0 * s_stride;
  const uint8_t* s3_r1 = S3 + idx1 * s_stride;

  const int ld_m = tid >> 2;
  const int ld_c = tid & 3;
  const int my_r = s_r[ld_m];
  const bool x_vec16 = ((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const __nv_bfloat16* x_row_ptr =
      (my_r >= 0) ? (X + static_cast<int64_t>(my_r) * x_stride) : nullptr;

  float g_acc[4][4] = {};
  float u_acc[4][4] = {};

  for (int b = 0; b < nb; ++b) {
    if (x_row_ptr != nullptr) {
      if (x_vec16) {
        const uint4 xv = reinterpret_cast<const uint4*>(x_row_ptr + b * 32)[ld_c];
        s_X[ld_m][4 * ld_c + 0] = xv.x;
        s_X[ld_m][4 * ld_c + 1] = xv.y;
        s_X[ld_m][4 * ld_c + 2] = xv.z;
        s_X[ld_m][4 * ld_c + 3] = xv.w;
      } else {
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_row_ptr + b * 32 + ld_c * 8);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          s_X[ld_m][4 * ld_c + q] =
              static_cast<uint32_t>(xp[2 * q]) | (static_cast<uint32_t>(xp[2 * q + 1]) << 16);
        }
      }
    } else {
      s_X[ld_m][4 * ld_c + 0] = 0u;
      s_X[ld_m][4 * ld_c + 1] = 0u;
      s_X[ld_m][4 * ld_c + 2] = 0u;
      s_X[ld_m][4 * ld_c + 3] = 0u;
    }
    __syncthreads();

    const uint32_t pk1_0 = live0 ? __ldg(w1_r0 + b * 4 + t) : 0u;
    const uint32_t pk1_1 = live1 ? __ldg(w1_r1 + b * 4 + t) : 0u;
    const float sc1_0 = live0 ? ue8m0_to_f32(__ldg(s1_r0 + b)) : 0.0f;
    const float sc1_1 = live1 ? ue8m0_to_f32(__ldg(s1_r1 + b)) : 0.0f;

    const uint32_t pk3_0 = live0 ? __ldg(w3_r0 + b * 4 + t) : 0u;
    const uint32_t pk3_1 = live1 ? __ldg(w3_r1 + b * 4 + t) : 0u;
    const float sc3_0 = live0 ? ue8m0_to_f32(__ldg(s3_r0 + b)) : 0.0f;
    const float sc3_1 = live1 ? ue8m0_to_f32(__ldg(s3_r1 + b)) : 0.0f;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int sh0 = ks * 16;
      const int sh1 = sh0 + 8;
      const uint32_t a1_0 = e2m1_byte_to_bf16x2((pk1_0 >> sh0) & 0xFFu, sc1_0);
      const uint32_t a1_1 = e2m1_byte_to_bf16x2((pk1_1 >> sh0) & 0xFFu, sc1_1);
      const uint32_t a1_2 = e2m1_byte_to_bf16x2((pk1_0 >> sh1) & 0xFFu, sc1_0);
      const uint32_t a1_3 = e2m1_byte_to_bf16x2((pk1_1 >> sh1) & 0xFFu, sc1_1);

      const uint32_t a3_0 = e2m1_byte_to_bf16x2((pk3_0 >> sh0) & 0xFFu, sc3_0);
      const uint32_t a3_1 = e2m1_byte_to_bf16x2((pk3_1 >> sh0) & 0xFFu, sc3_1);
      const uint32_t a3_2 = e2m1_byte_to_bf16x2((pk3_0 >> sh1) & 0xFFu, sc3_0);
      const uint32_t a3_3 = e2m1_byte_to_bf16x2((pk3_1 >> sh1) & 0xFFu, sc3_1);

      const int col0 = 4 * t + ks * 2;
      const int col1 = col0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const uint32_t b0 = s_X[mi * 8 + g][col0];
        const uint32_t b1 = s_X[mi * 8 + g][col1];
        mma_bf16_16816(g_acc[mi], a1_0, a1_1, a1_2, a1_3, b0, b1);
        mma_bf16_16816(u_acc[mi], a3_0, a3_1, a3_2, a3_3, b0, b1);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int m0 = mi * 8 + 2 * t;
    const int m1 = m0 + 1;
    if (m0 < count) {
      const int rs0 = s_rs[m0];
      const float wt0 = s_wt[m0];
      if (live0) {
        act_out[static_cast<int64_t>(rs0) * width + row0] =
            __float2bfloat16_rn(swiglu_f32(g_acc[mi][0], u_acc[mi][0], swiglu_limit) * wt0);
      }
      if (live1) {
        act_out[static_cast<int64_t>(rs0) * width + row1] =
            __float2bfloat16_rn(swiglu_f32(g_acc[mi][2], u_acc[mi][2], swiglu_limit) * wt0);
      }
    }
    if (m1 < count) {
      const int rs1 = s_rs[m1];
      const float wt1 = s_wt[m1];
      if (live0) {
        act_out[static_cast<int64_t>(rs1) * width + row0] =
            __float2bfloat16_rn(swiglu_f32(g_acc[mi][1], u_acc[mi][1], swiglu_limit) * wt1);
      }
      if (live1) {
        act_out[static_cast<int64_t>(rs1) * width + row1] =
            __float2bfloat16_rn(swiglu_f32(g_acc[mi][3], u_acc[mi][3], swiglu_limit) * wt1);
      }
    }
  }
}

__global__ void __launch_bounds__(128, 2)
k_mxfp4_prefill_tc_w2_accum(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                            const __nv_bfloat16* __restrict__ act_in,
                            const int32_t* __restrict__ sorted_pair,
                            const MoeTile* __restrict__ tiles,
                            const int32_t* __restrict__ num_tiles,
                            float* __restrict__ out_f32,
                            int top_k, int width, int hidden) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  __shared__ int32_t s_r[kPrefillBM];
  __shared__ int32_t s_rs[kPrefillBM];
  __shared__ uint32_t s_A[kPrefillBM][17];

  const MoeTile tl = tiles[tile_idx];
  const int e = tl.exp_id;
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);

  if (tid < kPrefillBM) {
    if (tid < count) {
      const int rs = sorted_pair[tl.start + tid];
      s_rs[tid] = rs;
      s_r[tid] = rs / top_k;
    } else {
      s_rs[tid] = -1;
      s_r[tid] = -1;
    }
  }
  __syncthreads();

  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n0 = static_cast<int>(blockIdx.x) * kPrefillBN;
  const int row0 = n0 + wid * 16 + g;
  const int row1 = row0 + 8;
  const bool live0 = (row0 < hidden);
  const bool live1 = (row1 < hidden);

  const int nb = width >> 5;
  const int64_t w_stride_u32 = width >> 3;
  const int64_t s_stride = nb;

  const int64_t idx0 = static_cast<int64_t>(e) * hidden + (live0 ? row0 : 0);
  const int64_t idx1 = static_cast<int64_t>(e) * hidden + (live1 ? row1 : 0);
  const uint32_t* w2_r0 = reinterpret_cast<const uint32_t*>(W2) + idx0 * w_stride_u32;
  const uint32_t* w2_r1 = reinterpret_cast<const uint32_t*>(W2) + idx1 * w_stride_u32;
  const uint8_t* s2_r0 = S2 + idx0 * s_stride;
  const uint8_t* s2_r1 = S2 + idx1 * s_stride;

  const int ld_m = tid >> 2;
  const int ld_c = tid & 3;
  const int my_rs = s_rs[ld_m];
  const bool a_vec16 = ((reinterpret_cast<uintptr_t>(act_in) & 15u) == 0);
  const __nv_bfloat16* a_row_ptr =
      (my_rs >= 0) ? (act_in + static_cast<int64_t>(my_rs) * width) : nullptr;

  float d_acc[4][4] = {};

  for (int b = 0; b < nb; ++b) {
    if (a_row_ptr != nullptr) {
      if (a_vec16) {
        const uint4 av = reinterpret_cast<const uint4*>(a_row_ptr + b * 32)[ld_c];
        s_A[ld_m][4 * ld_c + 0] = av.x;
        s_A[ld_m][4 * ld_c + 1] = av.y;
        s_A[ld_m][4 * ld_c + 2] = av.z;
        s_A[ld_m][4 * ld_c + 3] = av.w;
      } else {
        const uint16_t* ap = reinterpret_cast<const uint16_t*>(a_row_ptr + b * 32 + ld_c * 8);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          s_A[ld_m][4 * ld_c + q] =
              static_cast<uint32_t>(ap[2 * q]) | (static_cast<uint32_t>(ap[2 * q + 1]) << 16);
        }
      }
    } else {
      s_A[ld_m][4 * ld_c + 0] = 0u;
      s_A[ld_m][4 * ld_c + 1] = 0u;
      s_A[ld_m][4 * ld_c + 2] = 0u;
      s_A[ld_m][4 * ld_c + 3] = 0u;
    }
    __syncthreads();

    const uint32_t pk2_0 = live0 ? __ldg(w2_r0 + b * 4 + t) : 0u;
    const uint32_t pk2_1 = live1 ? __ldg(w2_r1 + b * 4 + t) : 0u;
    const float sc2_0 = live0 ? ue8m0_to_f32(__ldg(s2_r0 + b)) : 0.0f;
    const float sc2_1 = live1 ? ue8m0_to_f32(__ldg(s2_r1 + b)) : 0.0f;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int sh0 = ks * 16;
      const int sh1 = sh0 + 8;
      const uint32_t a2_0 = e2m1_byte_to_bf16x2((pk2_0 >> sh0) & 0xFFu, sc2_0);
      const uint32_t a2_1 = e2m1_byte_to_bf16x2((pk2_1 >> sh0) & 0xFFu, sc2_1);
      const uint32_t a2_2 = e2m1_byte_to_bf16x2((pk2_0 >> sh1) & 0xFFu, sc2_0);
      const uint32_t a2_3 = e2m1_byte_to_bf16x2((pk2_1 >> sh1) & 0xFFu, sc2_1);

      const int col0 = 4 * t + ks * 2;
      const int col1 = col0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const uint32_t b0 = s_A[mi * 8 + g][col0];
        const uint32_t b1 = s_A[mi * 8 + g][col1];
        mma_bf16_16816(d_acc[mi], a2_0, a2_1, a2_2, a2_3, b0, b1);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int m0 = mi * 8 + 2 * t;
    const int m1 = m0 + 1;
    if (m0 < count) {
      const int r0 = s_r[m0];
      if (live0) atomicAdd(&out_f32[static_cast<int64_t>(r0) * hidden + row0], d_acc[mi][0]);
      if (live1) atomicAdd(&out_f32[static_cast<int64_t>(r0) * hidden + row1], d_acc[mi][2]);
    }
    if (m1 < count) {
      const int r1 = s_r[m1];
      if (live0) atomicAdd(&out_f32[static_cast<int64_t>(r1) * hidden + row0], d_acc[mi][1]);
      if (live1) atomicAdd(&out_f32[static_cast<int64_t>(r1) * hidden + row1], d_acc[mi][3]);
    }
  }
}

// ============================================================================
// 5. Shared Expert FP8 32x32: Multi-Row Vectorized GEMV (R<=8) & cuBLAS SwiGLU (R>8)
// ============================================================================

template <int kR>
__global__ void __launch_bounds__(128)
k_fp8_shared_w13_swiglu_mr(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
                           const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
                           const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                           __nv_bfloat16* __restrict__ act_out,
                           int width, int hidden, float swiglu_limit) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int j = static_cast<int>(blockIdx.x) * 4 + warp;
  if (j >= width) return;

  const int kb = (hidden + 31) >> 5;
  const uint8_t* w1r = W1 + static_cast<int64_t>(j) * hidden;
  const uint8_t* w3r = W3 + static_cast<int64_t>(j) * hidden;
  const uint8_t* s1r = S1 + static_cast<int64_t>(j >> 5) * kb;
  const uint8_t* s3r = S3 + static_cast<int64_t>(j >> 5) * kb;

  float g_acc[kR], u_acc[kR];
#pragma unroll
  for (int m = 0; m < kR; ++m) {
    g_acc[m] = 0.0f;
    u_acc[m] = 0.0f;
  }

  const bool vec16 = ((hidden & 15) == 0) && ((x_stride & 7) == 0) &&
                     ((reinterpret_cast<uintptr_t>(W1) & 15u) == 0) &&
                     ((reinterpret_cast<uintptr_t>(W3) & 15u) == 0) &&
                     ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  if (vec16) {
    const int n16 = hidden >> 4;
    const uint4* w1_16 = reinterpret_cast<const uint4*>(w1r);
    const uint4* w3_16 = reinterpret_cast<const uint4*>(w3r);
    for (int v = lane; v < n16; v += 32) {
      const float sc1 = ue8m0_to_f32(s1r[v >> 1]);
      const float sc3 = ue8m0_to_f32(s3r[v >> 1]);
      const uint4 w1pk = w1_16[v];
      const uint4 w3pk = w3_16[v];
      float w1f[8], w3f[8];

      unpack_fp8x4(w1pk.x, sc1, w1f + 0);
      unpack_fp8x4(w1pk.y, sc1, w1f + 4);
      unpack_fp8x4(w3pk.x, sc3, w3f + 0);
      unpack_fp8x4(w3pk.y, sc3, w3f + 4);
#pragma unroll
      for (int m = 0; m < kR; ++m) {
        const uint4 xv0 =
            reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * x_stride)[2 * v];
        g_acc[m] = dot_bf16x8_f32(xv0, w1f, g_acc[m]);
        u_acc[m] = dot_bf16x8_f32(xv0, w3f, u_acc[m]);
      }

      unpack_fp8x4(w1pk.z, sc1, w1f + 0);
      unpack_fp8x4(w1pk.w, sc1, w1f + 4);
      unpack_fp8x4(w3pk.z, sc3, w3f + 0);
      unpack_fp8x4(w3pk.w, sc3, w3f + 4);
#pragma unroll
      for (int m = 0; m < kR; ++m) {
        const uint4 xv1 =
            reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * x_stride)[2 * v + 1];
        g_acc[m] = dot_bf16x8_f32(xv1, w1f, g_acc[m]);
        u_acc[m] = dot_bf16x8_f32(xv1, w3f, u_acc[m]);
      }
    }
  } else {
    for (int b = 0; b < kb; ++b) {
      const int k = b * 32 + lane;
      if (k < hidden) {
        const float w1v = e4m3_to_f32(w1r[k]) * ue8m0_to_f32(s1r[b]);
        const float w3v = e4m3_to_f32(w3r[k]) * ue8m0_to_f32(s3r[b]);
#pragma unroll
        for (int m = 0; m < kR; ++m) {
          const float xv = __bfloat162float(X[static_cast<int64_t>(m) * x_stride + k]);
          g_acc[m] = fmaf(w1v, xv, g_acc[m]);
          u_acc[m] = fmaf(w3v, xv, u_acc[m]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kR; ++m) {
    const float g = warp_sum(g_acc[m]);
    const float u = warp_sum(u_acc[m]);
    if (lane == 0) {
      act_out[static_cast<int64_t>(m) * width + j] =
          __float2bfloat16_rn(swiglu_f32(g, u, swiglu_limit));
    }
  }
}

template <int kR>
__global__ void __launch_bounds__(128)
k_fp8_shared_w2_accum_mr(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                         const __nv_bfloat16* __restrict__ act_in,
                         float* __restrict__ out_f32,
                         int width, int hidden) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int h = static_cast<int>(blockIdx.x) * 4 + warp;
  if (h >= hidden) return;

  const int kb = (width + 31) >> 5;
  const uint8_t* w2r = W2 + static_cast<int64_t>(h) * width;
  const uint8_t* s2r = S2 + static_cast<int64_t>(h >> 5) * kb;

  float acc[kR];
#pragma unroll
  for (int m = 0; m < kR; ++m) acc[m] = 0.0f;

  const bool vec16 = ((width & 15) == 0) &&
                     ((reinterpret_cast<uintptr_t>(W2) & 15u) == 0) &&
                     ((reinterpret_cast<uintptr_t>(act_in) & 15u) == 0);
  if (vec16) {
    const int n16 = width >> 4;
    const uint4* w2_16 = reinterpret_cast<const uint4*>(w2r);
    for (int v = lane; v < n16; v += 32) {
      const float sc2 = ue8m0_to_f32(s2r[v >> 1]);
      const uint4 w2pk = w2_16[v];
      float w2f[8];
      unpack_fp8x4(w2pk.x, sc2, w2f + 0);
      unpack_fp8x4(w2pk.y, sc2, w2f + 4);
#pragma unroll
      for (int m = 0; m < kR; ++m) {
        const uint4 av0 =
            reinterpret_cast<const uint4*>(act_in + static_cast<int64_t>(m) * width)[2 * v];
        acc[m] = dot_bf16x8_f32(av0, w2f, acc[m]);
      }
      unpack_fp8x4(w2pk.z, sc2, w2f + 0);
      unpack_fp8x4(w2pk.w, sc2, w2f + 4);
#pragma unroll
      for (int m = 0; m < kR; ++m) {
        const uint4 av1 =
            reinterpret_cast<const uint4*>(act_in + static_cast<int64_t>(m) * width)[2 * v + 1];
        acc[m] = dot_bf16x8_f32(av1, w2f, acc[m]);
      }
    }
  } else {
    for (int b = 0; b < kb; ++b) {
      const int k = b * 32 + lane;
      if (k < width) {
        const float w2v = e4m3_to_f32(w2r[k]) * ue8m0_to_f32(s2r[b]);
#pragma unroll
        for (int m = 0; m < kR; ++m) {
          acc[m] = fmaf(w2v, __bfloat162float(act_in[static_cast<int64_t>(m) * width + k]), acc[m]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kR; ++m) {
    const float v = warp_sum(acc[m]);
    if (lane == 0) out_f32[static_cast<int64_t>(m) * hidden + h] += v;
  }
}

void launch_fp8_shared_mr(const Dsv41Experts& ex, const __nv_bfloat16* X, int64_t x_stride,
                          __nv_bfloat16* shared_act, float* out_f32, size_t r, int width,
                          int hidden, float swiglu_limit, cudaStream_t cu_s) {
  const uint32_t g1 = static_cast<uint32_t>((width + 3) / 4);
  const uint32_t g2 = static_cast<uint32_t>((hidden + 3) / 4);
  const auto* w1 = reinterpret_cast<const uint8_t*>(ex.sh_w1.words);
  const auto* s1 = reinterpret_cast<const uint8_t*>(ex.sh_w1.scales);
  const auto* w3 = reinterpret_cast<const uint8_t*>(ex.sh_w3.words);
  const auto* s3 = reinterpret_cast<const uint8_t*>(ex.sh_w3.scales);
  const auto* w2 = reinterpret_cast<const uint8_t*>(ex.sh_w2.words);
  const auto* s2 = reinterpret_cast<const uint8_t*>(ex.sh_w2.scales);

  for (size_t r0 = 0; r0 < r; r0 += 8) {
    const size_t cr = std::min<size_t>(8, r - r0);
    const __nv_bfloat16* xr = X + static_cast<int64_t>(r0) * x_stride;
    __nv_bfloat16* ar = shared_act + static_cast<int64_t>(r0) * width;
    float* outr = out_f32 + static_cast<int64_t>(r0) * hidden;
    switch (cr) {
      case 1:
        k_fp8_shared_w13_swiglu_mr<1><<<g1, 128, 0, cu_s>>>(w1, s1, w3, s3, xr, x_stride, ar, width, hidden, swiglu_limit);
        k_fp8_shared_w2_accum_mr<1><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden);
        break;
      case 2:
        k_fp8_shared_w13_swiglu_mr<2><<<g1, 128, 0, cu_s>>>(w1, s1, w3, s3, xr, x_stride, ar, width, hidden, swiglu_limit);
        k_fp8_shared_w2_accum_mr<2><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden);
        break;
      case 3:
        k_fp8_shared_w13_swiglu_mr<3><<<g1, 128, 0, cu_s>>>(w1, s1, w3, s3, xr, x_stride, ar, width, hidden, swiglu_limit);
        k_fp8_shared_w2_accum_mr<3><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden);
        break;
      case 4:
        k_fp8_shared_w13_swiglu_mr<4><<<g1, 128, 0, cu_s>>>(w1, s1, w3, s3, xr, x_stride, ar, width, hidden, swiglu_limit);
        k_fp8_shared_w2_accum_mr<4><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden);
        break;
      case 5:
        k_fp8_shared_w13_swiglu_mr<5><<<g1, 128, 0, cu_s>>>(w1, s1, w3, s3, xr, x_stride, ar, width, hidden, swiglu_limit);
        k_fp8_shared_w2_accum_mr<5><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden);
        break;
      case 6:
        k_fp8_shared_w13_swiglu_mr<6><<<g1, 128, 0, cu_s>>>(w1, s1, w3, s3, xr, x_stride, ar, width, hidden, swiglu_limit);
        k_fp8_shared_w2_accum_mr<6><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden);
        break;
      case 7:
        k_fp8_shared_w13_swiglu_mr<7><<<g1, 128, 0, cu_s>>>(w1, s1, w3, s3, xr, x_stride, ar, width, hidden, swiglu_limit);
        k_fp8_shared_w2_accum_mr<7><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden);
        break;
      default:
        k_fp8_shared_w13_swiglu_mr<8><<<g1, 128, 0, cu_s>>>(w1, s1, w3, s3, xr, x_stride, ar, width, hidden, swiglu_limit);
        k_fp8_shared_w2_accum_mr<8><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden);
        break;
    }
  }
}

__global__ void __launch_bounds__(256)
k_swiglu_f32_to_bf16(const float* __restrict__ G, const float* __restrict__ U,
                     __nv_bfloat16* __restrict__ out, int64_t total, float swiglu_limit) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = __float2bfloat16_rn(swiglu_f32(G[i], U[i], swiglu_limit));
  }
}

}  // namespace

struct Dsv41NativeKernels::MoeWorkspace {
  int32_t* sorted_pair = nullptr;
  size_t sorted_pair_cap = 0;
  MoeTile* tiles = nullptr;
  size_t tiles_cap = 0;
  int32_t* num_tiles = nullptr;

  float* sh_gu_f32 = nullptr;
  size_t sh_gu_cap = 0;

  __nv_bfloat16* sh_w_bf16 = nullptr;
  size_t sh_w_cap = 0;

  void* blas_ws = nullptr;
  static constexpr size_t kBlasWsBytes = 4ull << 20;

  void free_all() {
    if (sorted_pair) { cudaFree(sorted_pair); sorted_pair = nullptr; sorted_pair_cap = 0; }
    if (tiles) { cudaFree(tiles); tiles = nullptr; tiles_cap = 0; }
    if (num_tiles) { cudaFree(num_tiles); num_tiles = nullptr; }
    if (sh_gu_f32) { cudaFree(sh_gu_f32); sh_gu_f32 = nullptr; sh_gu_cap = 0; }
    if (sh_w_bf16) { cudaFree(sh_w_bf16); sh_w_bf16 = nullptr; sh_w_cap = 0; }
    if (blas_ws) { cudaFree(blas_ws); blas_ws = nullptr; }
  }

  static bool is_capturing(cudaStream_t cu_s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(cu_s, &st) == cudaSuccess) && (st != cudaStreamCaptureStatusNone);
  }

  bool ensure_grouping(size_t p_need, size_t tiles_need, cudaStream_t cu_s) {
    if (!num_tiles) {
      if (is_capturing(cu_s)) return false;
      if (cudaMalloc(&num_tiles, sizeof(int32_t)) != cudaSuccess) return false;
    }
    if (p_need > sorted_pair_cap) {
      if (is_capturing(cu_s)) return false;
      if (sorted_pair) { cudaFree(sorted_pair); sorted_pair = nullptr; sorted_pair_cap = 0; }
      const size_t cap = std::max<size_t>(p_need, 256);
      if (cudaMalloc(&sorted_pair, cap * sizeof(int32_t)) != cudaSuccess) return false;
      sorted_pair_cap = cap;
    }
    if (tiles_need > tiles_cap) {
      if (is_capturing(cu_s)) return false;
      if (tiles) { cudaFree(tiles); tiles = nullptr; tiles_cap = 0; }
      const size_t cap = std::max<size_t>(tiles_need, 256);
      if (cudaMalloc(&tiles, cap * sizeof(MoeTile)) != cudaSuccess) return false;
      tiles_cap = cap;
    }
    return true;
  }

  float* ensure_sh_gu(size_t floats_need, cudaStream_t cu_s) {
    if (floats_need > sh_gu_cap) {
      if (is_capturing(cu_s)) return nullptr;
      if (sh_gu_f32) { cudaFree(sh_gu_f32); sh_gu_f32 = nullptr; sh_gu_cap = 0; }
      const size_t cap = std::max<size_t>(floats_need, 32ull * 2304ull * 2ull);
      if (cudaMalloc(&sh_gu_f32, cap * sizeof(float)) != cudaSuccess) return nullptr;
      sh_gu_cap = cap;
    }
    return sh_gu_f32;
  }

  uint64_t ensure_sh_w(size_t elems_need, cudaStream_t cu_s) {
    if (elems_need > sh_w_cap) {
      if (is_capturing(cu_s)) return 0;
      if (sh_w_bf16) { cudaFree(sh_w_bf16); sh_w_bf16 = nullptr; sh_w_cap = 0; }
      if (cudaMalloc(&sh_w_bf16, elems_need * sizeof(__nv_bfloat16)) != cudaSuccess) return 0;
      sh_w_cap = elems_need;
    }
    return reinterpret_cast<uint64_t>(sh_w_bf16);
  }
};

Dsv41NativeKernels::Dsv41NativeKernels() = default;
Dsv41NativeKernels::~Dsv41NativeKernels() { shutdown(); }

bool Dsv41NativeKernels::init(std::string& err) {
  shutdown();
  cublasHandle_t h = nullptr;
  cublasStatus_t st = cublasCreate(&h);
  if (st != CUBLAS_STATUS_SUCCESS) {
    err = "cublasCreate failed in Dsv41NativeKernels";
    return false;
  }
  cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
  cublas_ = h;

  ws_ = new MoeWorkspace();
  // Pre-allocate small grouping, shared-expert, and cuBLAS workspace buffers for R <= 32 so
  // decode/verify CUDA graphs never trigger cudaMalloc during graph capture.
  if (cudaMalloc(&ws_->blas_ws, MoeWorkspace::kBlasWsBytes) != cudaSuccess ||
      cublasSetWorkspace(h, ws_->blas_ws, MoeWorkspace::kBlasWsBytes) != CUBLAS_STATUS_SUCCESS ||
      !ws_->ensure_grouping(256, 256, nullptr) ||
      !ws_->ensure_sh_gu(32ull * 2304ull * 2ull, nullptr)) {
    shutdown();
    err = "Dsv41NativeKernels::init workspace allocation failed";
    return false;
  }
  return true;
}

void Dsv41NativeKernels::shutdown() {
  if (ws_) {
    ws_->free_all();
    delete ws_;
    ws_ = nullptr;
  }
  if (cublas_) {
    cublasDestroy(cublas_);
    cublas_ = nullptr;
  }
}

bool Dsv41NativeKernels::reserve(size_t max_r, size_t top_k, size_t n_routed, size_t width,
                                 size_t hidden, std::string& err) {
  (void)hidden;
  if (!ws_) {
    err = "Dsv41NativeKernels::reserve called before init()";
    return false;
  }
  if (max_r == 0 || top_k == 0) return true;
  const size_t p_max = max_r * top_k;
  const size_t max_u = (n_routed > 0) ? std::min<size_t>(p_max, n_routed) : p_max;
  const size_t r_dec = std::min<size_t>(max_r, 15);
  const size_t p_dec = r_dec * top_k;
  const size_t u_dec = (n_routed > 0) ? std::min<size_t>(p_dec, n_routed) : p_dec;
  const size_t t_dec = (p_dec + u_dec * static_cast<size_t>(kDecodeTileM - 1)) /
                       static_cast<size_t>(kDecodeTileM);
  const size_t t_pre =
      (p_max + max_u * static_cast<size_t>(kPrefillBM - 1)) / static_cast<size_t>(kPrefillBM);
  const size_t tiles_need = std::max(t_dec, t_pre);
  if (!ws_->ensure_grouping(p_max, tiles_need, nullptr)) {
    err = "Dsv41NativeKernels::reserve grouping allocation failed";
    return false;
  }
  if (top_k < 4 && width > 0) {
    if (!ws_->ensure_sh_gu(max_r * width * 2ull, nullptr)) {
      err = "Dsv41NativeKernels::reserve shared-expert buffer allocation failed";
      return false;
    }
  }
  return true;
}

bool Dsv41NativeKernels::linear(Stream stream, const Dsv41Linear& l, uint64_t x_bf16, size_t ldx,
                                uint64_t y, size_t ldy, Exl3DType y_dtype, size_t m,
                                uint64_t ws_w_bf16, const Exl3RopeOut* rope,
                                std::string& err) const {
  if (m == 0 || l.n == 0 || l.k == 0) return true;
  const bool y_f32 = (y_dtype == Exl3DType::F32);
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);

  const bool use_cublas = (m > 8) && (cublas_ != nullptr) && (l.fmt == 2 || ws_w_bf16 != 0);
  if (use_cublas) {
    uint64_t w_bf16 = l.words;
    if (l.fmt == 1) {
      launch_unpack_fp8_32x32_bf16(l.words, l.scales, ws_w_bf16, static_cast<int>(l.n),
                                   static_cast<int>(l.k), cu_s);
      w_bf16 = ws_w_bf16;
    }
    cublasSetStream(cublas_, cu_s);
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major Y[m, n] = X[m, k] @ W[n, k]^T  <==>  Col-major Y^T[n, m] = W^T[k, n]^T @ X^T[k, m]
    cublasStatus_t st = cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(l.n), static_cast<int>(m), static_cast<int>(l.k),
        &alpha,
        reinterpret_cast<const void*>(w_bf16), CUDA_R_16BF, static_cast<int>(l.k),
        reinterpret_cast<const void*>(x_bf16), CUDA_R_16BF, static_cast<int>(ldx),
        &beta,
        reinterpret_cast<void*>(y), y_f32 ? CUDA_R_32F : CUDA_R_16BF, static_cast<int>(ldy),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
      err = "cublasGemmEx failed in Dsv41NativeKernels::linear";
      return false;
    }
  } else if (l.fmt == 1) {
    launch_fp8_gemv_mr(reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(ldx),
                       reinterpret_cast<const uint8_t*>(l.words),
                       reinterpret_cast<const uint8_t*>(l.scales), reinterpret_cast<void*>(y),
                       static_cast<int64_t>(ldy), y_f32 ? 1 : 0, m, static_cast<int>(l.n),
                       static_cast<int>(l.k), cu_s);
  } else if (l.fmt == 2) {
    launch_bf16_gemv_mr(reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(ldx),
                        reinterpret_cast<const __nv_bfloat16*>(l.words), reinterpret_cast<void*>(y),
                        static_cast<int64_t>(ldy), y_f32 ? 1 : 0, m, static_cast<int>(l.n),
                        static_cast<int>(l.k), cu_s);
  } else {
    err = "Dsv41NativeKernels::linear called on non-native Dsv41Linear fmt=" + std::to_string(l.fmt);
    return false;
  }

  if (rope && rope->active && !y_f32) {
    const int H = static_cast<int>(l.n / rope->hd);
    dim3 rgrid(static_cast<uint32_t>(H), static_cast<uint32_t>(m));
    k_rope_out_bf16<<<rgrid, rope->rd / 2, 0, cu_s>>>(
        reinterpret_cast<__nv_bfloat16*>(y), static_cast<int64_t>(ldy),
        reinterpret_cast<const float*>(rope->cos), reinterpret_cast<const float*>(rope->sin),
        reinterpret_cast<const int64_t*>(rope->pos), static_cast<int>(m), H,
        static_cast<int>(rope->hd), static_cast<int>(rope->rd));
  }
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in Dsv41NativeKernels::linear: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool Dsv41NativeKernels::experts(Stream stream, const Dsv41Experts& ex, uint64_t x_bf16,
                                 size_t x_stride, uint64_t pick_i32, uint64_t wts_f32,
                                 uint64_t out_f32, uint64_t scratch_bf16, size_t r, size_t slots,
                                 float swiglu_limit, std::string& err,
                                 uint64_t ws_w_bf16) const {
  if (!ex.is_native) {
    err = "Dsv41NativeKernels::experts called on non-native Dsv41Experts";
    return false;
  }
  if (r == 0) return true;
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const int n_routed = static_cast<int>(ex.count - 1u);
  const int top_k = static_cast<int>(slots > 1 ? (slots - 1) : slots);
  const int width = static_cast<int>(ex.width);
  const int hidden = static_cast<int>(ex.dims);

  cudaError_t me = cudaMemsetAsync(reinterpret_cast<void*>(out_f32), 0,
                                   r * static_cast<size_t>(hidden) * sizeof(float), cu_s);
  if (me != cudaSuccess) {
    err = std::string("cudaMemsetAsync failed in Dsv41NativeKernels::experts: ") +
          cudaGetErrorString(me);
    return false;
  }

  const uint64_t routed_act = scratch_bf16;
  const uint64_t shared_act =
      scratch_bf16 + static_cast<uint64_t>(r) * static_cast<uint64_t>(top_k) *
                         static_cast<uint64_t>(width) * 2ull;

  // 1 & 2. Routed MXFP4 experts
  const size_t P = r * static_cast<size_t>(top_k);
  const bool can_group = (r > 1) && (ws_ != nullptr) && (n_routed > 0) &&
                         (n_routed <= kMaxGroupedExperts) && ((hidden & 31) == 0) &&
                         ((width & 31) == 0) && (P > 0);
  bool ran_grouped = false;

  if (can_group) {
    const bool use_tc_prefill = (r >= 16);
    const int tile_m = use_tc_prefill ? kPrefillBM : kDecodeTileM;
    const size_t max_u = std::min<size_t>(P, static_cast<size_t>(n_routed));
    const size_t max_tiles =
        (P + max_u * static_cast<size_t>(tile_m - 1)) / static_cast<size_t>(tile_m);
    if (max_tiles > 0 && max_tiles <= 65535) {
      if (!ws_->ensure_grouping(P, max_tiles, cu_s)) {
        if (MoeWorkspace::is_capturing(cu_s)) {
          err = "Dsv41NativeKernels::experts grouped workspace too small during CUDA graph "
                "capture (call reserve() before capture)";
          return false;
        }
      } else {
        k_mxfp4_group_experts<<<1, 256, 0, cu_s>>>(
            reinterpret_cast<const int32_t*>(pick_i32), static_cast<int>(r),
            static_cast<int>(slots), top_k, n_routed, tile_m,
            ws_->sorted_pair, ws_->tiles, ws_->num_tiles);

        if (use_tc_prefill) {
          dim3 g1(static_cast<uint32_t>((width + kPrefillBN - 1) / kPrefillBN),
                  static_cast<uint32_t>(max_tiles));
          k_mxfp4_prefill_tc_w13_swiglu<<<g1, 128, 0, cu_s>>>(
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w1),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s1),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w3),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s3),
              reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
              reinterpret_cast<const float*>(wts_f32),
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<__nv_bfloat16*>(routed_act),
              static_cast<int>(slots), top_k, width, hidden, swiglu_limit);

          dim3 g2(static_cast<uint32_t>((hidden + kPrefillBN - 1) / kPrefillBN),
                  static_cast<uint32_t>(max_tiles));
          k_mxfp4_prefill_tc_w2_accum<<<g2, 128, 0, cu_s>>>(
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
              reinterpret_cast<const __nv_bfloat16*>(routed_act),
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<float*>(out_f32), top_k, width, hidden);
        } else {
          dim3 g1(static_cast<uint32_t>((width + 3) / 4), static_cast<uint32_t>(max_tiles));
          k_mxfp4_decode_w13_swiglu<<<g1, 128, 0, cu_s>>>(
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w1),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s1),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w3),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s3),
              reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
              reinterpret_cast<const float*>(wts_f32),
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<__nv_bfloat16*>(routed_act),
              static_cast<int>(slots), top_k, width, hidden, swiglu_limit);

          dim3 g2(static_cast<uint32_t>((hidden + 3) / 4), static_cast<uint32_t>(max_tiles));
          k_mxfp4_decode_w2_accum<<<g2, 128, 0, cu_s>>>(
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
              reinterpret_cast<const __nv_bfloat16*>(routed_act),
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<float*>(out_f32), top_k, width, hidden);
        }
        ran_grouped = true;
      }
    }
  }

  if (!ran_grouped && P > 0 && n_routed > 0) {
    const size_t max_r_slice = std::max<size_t>(1, 65535 / static_cast<size_t>(top_k));
    for (size_t r0 = 0; r0 < r; r0 += max_r_slice) {
      const size_t cr = std::min<size_t>(max_r_slice, r - r0);
      const size_t cP = cr * static_cast<size_t>(top_k);
      const uint64_t x_off = x_bf16 + static_cast<uint64_t>(r0) * static_cast<uint64_t>(x_stride) * 2ull;
      const uint64_t pick_off = pick_i32 + static_cast<uint64_t>(r0) * static_cast<uint64_t>(slots) * 4ull;
      const uint64_t wts_off = wts_f32 + static_cast<uint64_t>(r0) * static_cast<uint64_t>(slots) * 4ull;
      const uint64_t act_off =
          routed_act + static_cast<uint64_t>(r0) * static_cast<uint64_t>(top_k) *
                           static_cast<uint64_t>(width) * 2ull;
      const uint64_t out_off = out_f32 + static_cast<uint64_t>(r0) * static_cast<uint64_t>(hidden) * 4ull;

      dim3 g1(static_cast<uint32_t>((width + 3) / 4), static_cast<uint32_t>(cP));
      k_mxfp4_moe_w13_swiglu<<<g1, 128, 0, cu_s>>>(
          reinterpret_cast<const uint8_t*>(ex.mxfp4_w1),
          reinterpret_cast<const uint8_t*>(ex.mxfp4_s1),
          reinterpret_cast<const uint8_t*>(ex.mxfp4_w3),
          reinterpret_cast<const uint8_t*>(ex.mxfp4_s3),
          reinterpret_cast<const __nv_bfloat16*>(x_off), static_cast<int64_t>(x_stride),
          reinterpret_cast<const int32_t*>(pick_off), reinterpret_cast<const float*>(wts_off),
          reinterpret_cast<__nv_bfloat16*>(act_off),
          static_cast<int>(cr), static_cast<int>(slots), top_k, n_routed, width, hidden,
          swiglu_limit);

      dim3 g2(static_cast<uint32_t>((hidden + 3) / 4), static_cast<uint32_t>(cP));
      k_mxfp4_moe_w2_accum<<<g2, 128, 0, cu_s>>>(
          reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
          reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
          reinterpret_cast<const __nv_bfloat16*>(act_off),
          reinterpret_cast<const int32_t*>(pick_off),
          reinterpret_cast<float*>(out_off),
          static_cast<int>(cr), static_cast<int>(slots), top_k, n_routed, width, hidden);
    }
  }

  // 3. Shared FP8 32x32 expert (cuBLAS BF16 Tensor Cores for R > 8; multi-row vec GEMV for R <= 8)
  if (ex.sh_w1.present()) {
    bool ran_cublas_shared = false;
    if (r > 8 && cublas_ != nullptr) {
      uint64_t eff_ws_w = ws_w_bf16;
      if (eff_ws_w == 0 && ws_ != nullptr) {
        const size_t max_sh = static_cast<size_t>(width) * static_cast<size_t>(hidden);
        eff_ws_w = ws_->ensure_sh_w(max_sh, cu_s);
      }
      float* sh_g = nullptr;
      float* sh_u = nullptr;
      const size_t rw = r * static_cast<size_t>(width);
      // After routed W2 completes, `routed_act` is dead: when top_k >= 4, it fits both FP32 sh_g
      // and sh_u disjoint from `shared_act` with zero extra memory.
      if (top_k >= 4 && ((scratch_bf16 & 3ull) == 0)) {
        sh_g = reinterpret_cast<float*>(scratch_bf16);
        sh_u = reinterpret_cast<float*>(scratch_bf16 + static_cast<uint64_t>(rw) * 4ull);
      } else if (ws_ != nullptr) {
        float* gu = ws_->ensure_sh_gu(rw * 2ull, cu_s);
        if (gu != nullptr) {
          sh_g = gu;
          sh_u = gu + rw;
        }
      }

      if (eff_ws_w != 0 && sh_g != nullptr && sh_u != nullptr) {
        cublasSetStream(cublas_, cu_s);
        const float one = 1.0f, zero = 0.0f;

        launch_unpack_fp8_32x32_bf16(ex.sh_w1.words, ex.sh_w1.scales, eff_ws_w, width, hidden,
                                     cu_s);
        cublasStatus_t st1 = cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, width, static_cast<int>(r), hidden,
            &one,
            reinterpret_cast<const void*>(eff_ws_w), CUDA_R_16BF, hidden,
            reinterpret_cast<const void*>(x_bf16), CUDA_R_16BF, static_cast<int>(x_stride),
            &zero,
            sh_g, CUDA_R_32F, width,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        launch_unpack_fp8_32x32_bf16(ex.sh_w3.words, ex.sh_w3.scales, eff_ws_w, width, hidden,
                                     cu_s);
        cublasStatus_t st3 = cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, width, static_cast<int>(r), hidden,
            &one,
            reinterpret_cast<const void*>(eff_ws_w), CUDA_R_16BF, hidden,
            reinterpret_cast<const void*>(x_bf16), CUDA_R_16BF, static_cast<int>(x_stride),
            &zero,
            sh_u, CUDA_R_32F, width,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        const uint32_t sblk = static_cast<uint32_t>(std::min<size_t>((rw + 255) / 256, 65535));
        k_swiglu_f32_to_bf16<<<sblk, 256, 0, cu_s>>>(
            sh_g, sh_u, reinterpret_cast<__nv_bfloat16*>(shared_act),
            static_cast<int64_t>(rw), swiglu_limit);

        launch_unpack_fp8_32x32_bf16(ex.sh_w2.words, ex.sh_w2.scales, eff_ws_w, hidden, width,
                                     cu_s);
        cublasStatus_t st2 = cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, hidden, static_cast<int>(r), width,
            &one,
            reinterpret_cast<const void*>(eff_ws_w), CUDA_R_16BF, width,
            reinterpret_cast<const void*>(shared_act), CUDA_R_16BF, width,
            &one,
            reinterpret_cast<void*>(out_f32), CUDA_R_32F, hidden,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        if (st1 != CUBLAS_STATUS_SUCCESS || st3 != CUBLAS_STATUS_SUCCESS ||
            st2 != CUBLAS_STATUS_SUCCESS) {
          err = "cublasGemmEx failed in Dsv41NativeKernels::experts (shared FP8)";
          return false;
        }
        ran_cublas_shared = true;
      }
    }

    if (!ran_cublas_shared) {
      launch_fp8_shared_mr(ex, reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                           static_cast<int64_t>(x_stride),
                           reinterpret_cast<__nv_bfloat16*>(shared_act),
                           reinterpret_cast<float*>(out_f32), r, width, hidden, swiglu_limit,
                           cu_s);
    }
  }
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in Dsv41NativeKernels::experts: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

}  // namespace bf::dsv41
