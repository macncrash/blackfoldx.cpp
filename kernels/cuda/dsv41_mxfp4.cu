// Native lossless DeepSeek-V4.1-Flash-1214 Blackwell CUDA kernels (SM120/SM121):
//   - FP8 (F8_E4M3 + F8_E8M0 32x32 block scales) GEMV + unpack-to-BF16 cuBLAS GEMM
//   - BF16 GEMV + cuBLAS GEMM
//   - Fused MXFP4 (I8 E2M1 + F8_E8M0 1x32) routed MoE + FP8 32x32 shared expert
#include "blackfold/dsv41_mxfp4.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace bf::dsv41 {
namespace {

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
  if (s == 0xFFu) return 0.0f;
  if (s == 0x00u) return __uint_as_float(0x00400000u);  // 2^-127
  return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp = (b >> 3) & 15u;
  const uint32_t man = b & 7u;
  if (exp == 15u && man == 7u) return 0.0f;
  float mag;
  if (exp == 0u) {
    mag = static_cast<float>(man) * (1.0f / 512.0f);
  } else {
    mag = (1.0f + static_cast<float>(man) * 0.125f) * __uint_as_float((exp + 120u) << 23);
  }
  return sign ? -mag : mag;
}

__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
  static constexpr float kLut[16] = {
       0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[nib & 15u];
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  return v;
}

// ============================================================================
// 1. FP8 (F8_E4M3 + F8_E8M0 32x32) GEMV & Unpack
// ============================================================================

// Grid: dim3((N + 3) / 4, M), Block: 128 (4 warps, 1 output row per warp)
__global__ void __launch_bounds__(128)
k_fp8_32x32_gemv(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                 const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                 void* __restrict__ Y, int64_t ldy, int y_f32, int M, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_n = static_cast<int>(blockIdx.x) * 4 + warp;
  const int m = static_cast<int>(blockIdx.y);
  if (row_n >= N || m >= M) return;

  const __nv_bfloat16* xrow = X + static_cast<int64_t>(m) * ldx;
  const uint8_t* wrow = W + static_cast<int64_t>(row_n) * K;
  const int kb = (K + 31) >> 5;
  const uint8_t* srow = S + static_cast<int64_t>(row_n >> 5) * kb;

  float acc = 0.0f;
  // Each iteration handles one 32-element block (lane handles 1 element, 1 shared scale).
  for (int b = 0; b < kb; ++b) {
    const int k = b * 32 + lane;
    if (k < K) {
      const float sc = ue8m0_to_f32(srow[b]);
      const float wv = e4m3_to_f32(wrow[k]) * sc;
      const float xv = __bfloat162float(xrow[k]);
      acc = fmaf(wv, xv, acc);
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    if (y_f32) {
      reinterpret_cast<float*>(Y)[static_cast<int64_t>(m) * ldy + row_n] = acc;
    } else {
      reinterpret_cast<__nv_bfloat16*>(Y)[static_cast<int64_t>(m) * ldy + row_n] =
          __float2bfloat16_rn(acc);
    }
  }
}

// Fast unpack FP8 (F8_E4M3 + F8_E8M0 32x32) [N, K] -> BF16 [N, K] for cuBLAS prefill GEMM.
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

// ============================================================================
// 2. BF16 GEMV (for head.weight, compressor, indexer.wk at small M)
// ============================================================================

__global__ void __launch_bounds__(128)
k_bf16_gemv(const __nv_bfloat16* __restrict__ X, int64_t ldx,
            const __nv_bfloat16* __restrict__ W,
            void* __restrict__ Y, int64_t ldy, int y_f32, int M, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_n = static_cast<int>(blockIdx.x) * 4 + warp;
  const int m = static_cast<int>(blockIdx.y);
  if (row_n >= N || m >= M) return;

  const __nv_bfloat16* xrow = X + static_cast<int64_t>(m) * ldx;
  const __nv_bfloat16* wrow = W + static_cast<int64_t>(row_n) * K;

  float acc = 0.0f;
  const int k8 = K >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(xrow);
  const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
  for (int i = lane; i < k8; i += 32) {
    const uint4 xv = x4[i];
    const uint4 wv = w4[i];
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
    }
  }
  for (int k = (k8 << 3) + lane; k < K; k += 32) {
    acc = fmaf(__bfloat162float(wrow[k]), __bfloat162float(xrow[k]), acc);
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    if (y_f32) {
      reinterpret_cast<float*>(Y)[static_cast<int64_t>(m) * ldy + row_n] = acc;
    } else {
      reinterpret_cast<__nv_bfloat16*>(Y)[static_cast<int64_t>(m) * ldy + row_n] =
          __float2bfloat16_rn(acc);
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
// 4. Fused MXFP4 (I8 E2M1 + F8_E8M0 1x32) Routed MoE + FP8 32x32 Shared Expert
// ============================================================================

// Helper: dot product of one MXFP4 row (len K, multiple of 32) against BF16 x[0..K-1], warp-parallel.
// Each thread processes one 32-element block (16 packed bytes = uint4, 1 scale byte) per iteration.
__device__ __forceinline__ float dot_mxfp4_row_warp(const uint8_t* __restrict__ w_bytes,
                                                    const uint8_t* __restrict__ s_bytes,
                                                    const __nv_bfloat16* __restrict__ x,
                                                    int K, int lane) {
  const int nb = K >> 5;  // number of 32-element blocks
  const uint4* w16 = reinterpret_cast<const uint4*>(w_bytes);
  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const float sc = ue8m0_to_f32(s_bytes[b]);
    const uint4 pk = w16[b];
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
    float bsum = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 xv = x8[b * 4 + q];
      const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint8_t byte = pb[q * 4 + t];
        bsum = fmaf(e2m1_nib_to_f32(byte & 15u), __bfloat162float(xb[2 * t]), bsum);
        bsum = fmaf(e2m1_nib_to_f32(byte >> 4), __bfloat162float(xb[2 * t + 1]), bsum);
      }
    }
    acc = fmaf(bsum, sc, acc);
  }
  return warp_sum(acc);
}

// Step 1 (Routed): fused w1 & w3 + SwiGLU(limit) * route_weight -> act[r * top_k + s, width] BF16
// Grid: dim3((width + 3) / 4, R * top_k), Block: 128 (4 warps)
__global__ void __launch_bounds__(128)
k_mxfp4_moe_w13_swiglu(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
                       const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
                       const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                       const int32_t* __restrict__ pick, const float* __restrict__ wts,
                       __nv_bfloat16* __restrict__ act_out,
                       int R, int slots, int top_k, int n_routed, int width, int hidden,
                       float swiglu_limit) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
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

  const float g = dot_mxfp4_row_warp(W1 + w_off, S1 + s_off, xrow, hidden, lane);
  const float u = dot_mxfp4_row_warp(W3 + w_off, S3 + s_off, xrow, hidden, lane);
  if (lane == 0) {
    float gc = g;
    float uc = u;
    if (swiglu_limit > 0.0f) {
      gc = fminf(gc, swiglu_limit);
      uc = fminf(fmaxf(uc, -swiglu_limit), swiglu_limit);
    }
    const float silu = gc / (1.0f + expf(-gc));
    const float val = silu * uc * wts[r * slots + s];
    act_out[static_cast<int64_t>(rs) * width + j] = __float2bfloat16_rn(val);
  }
}

// Step 2 (Routed): w2 accumulate into out_f32[r, hidden]
// Grid: dim3((hidden + 3) / 4, R * top_k), Block: 128 (4 warps)
__global__ void __launch_bounds__(128)
k_mxfp4_moe_w2_accum(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                     const __nv_bfloat16* __restrict__ act_in,
                     const int32_t* __restrict__ pick,
                     float* __restrict__ out_f32,
                     int R, int slots, int top_k, int n_routed, int width, int hidden) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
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

  const float val = dot_mxfp4_row_warp(W2 + w_off, S2 + s_off, arow, width, lane);
  if (lane == 0) {
    atomicAdd(&out_f32[static_cast<int64_t>(r) * hidden + h], val);
  }
}

// Step 3a (Shared Expert FP8 32x32): fused sh_w1 & sh_w3 + SwiGLU(limit) -> sh_act[R, width] BF16
__global__ void __launch_bounds__(128)
k_fp8_shared_w13_swiglu(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
                        const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
                        const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                        __nv_bfloat16* __restrict__ act_out,
                        int R, int width, int hidden, float swiglu_limit) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int j = static_cast<int>(blockIdx.x) * 4 + warp;
  const int r = static_cast<int>(blockIdx.y);
  if (j >= width || r >= R) return;

  const __nv_bfloat16* xrow = X + static_cast<int64_t>(r) * x_stride;
  const int kb = (hidden + 31) >> 5;
  const uint8_t* w1r = W1 + static_cast<int64_t>(j) * hidden;
  const uint8_t* w3r = W3 + static_cast<int64_t>(j) * hidden;
  const uint8_t* s1r = S1 + static_cast<int64_t>(j >> 5) * kb;
  const uint8_t* s3r = S3 + static_cast<int64_t>(j >> 5) * kb;

  float g = 0.0f, u = 0.0f;
  for (int b = 0; b < kb; ++b) {
    const int k = b * 32 + lane;
    if (k < hidden) {
      const float xv = __bfloat162float(xrow[k]);
      g = fmaf(e4m3_to_f32(w1r[k]) * ue8m0_to_f32(s1r[b]), xv, g);
      u = fmaf(e4m3_to_f32(w3r[k]) * ue8m0_to_f32(s3r[b]), xv, u);
    }
  }
  g = warp_sum(g);
  u = warp_sum(u);
  if (lane == 0) {
    if (swiglu_limit > 0.0f) {
      g = fminf(g, swiglu_limit);
      u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    const float silu = g / (1.0f + expf(-g));
    act_out[static_cast<int64_t>(r) * width + j] = __float2bfloat16_rn(silu * u);
  }
}

// Step 3b (Shared Expert FP8 32x32): sh_w2 accumulate into out_f32[R, hidden]
__global__ void __launch_bounds__(128)
k_fp8_shared_w2_accum(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                      const __nv_bfloat16* __restrict__ act_in,
                      float* __restrict__ out_f32,
                      int R, int width, int hidden) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = static_cast<int>(blockIdx.x) * 4 + warp;
  const int r = static_cast<int>(blockIdx.y);
  if (h >= hidden || r >= R) return;

  const __nv_bfloat16* arow = act_in + static_cast<int64_t>(r) * width;
  const int kb = (width + 31) >> 5;
  const uint8_t* w2r = W2 + static_cast<int64_t>(h) * width;
  const uint8_t* s2r = S2 + static_cast<int64_t>(h >> 5) * kb;

  float acc = 0.0f;
  for (int b = 0; b < kb; ++b) {
    const int k = b * 32 + lane;
    if (k < width) {
      acc = fmaf(e4m3_to_f32(w2r[k]) * ue8m0_to_f32(s2r[b]), __bfloat162float(arow[k]), acc);
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    out_f32[static_cast<int64_t>(r) * hidden + h] += acc;
  }
}

}  // namespace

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
  return true;
}

void Dsv41NativeKernels::shutdown() {
  if (cublas_) {
    cublasDestroy(cublas_);
    cublas_ = nullptr;
  }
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
      const size_t total = static_cast<size_t>(l.n) * l.k;
      const uint32_t blk = static_cast<uint32_t>(std::min<size_t>((total + 255) / 256, 65535));
      k_unpack_fp8_32x32_bf16<<<blk, 256, 0, cu_s>>>(
          reinterpret_cast<const uint8_t*>(l.words), reinterpret_cast<const uint8_t*>(l.scales),
          reinterpret_cast<__nv_bfloat16*>(ws_w_bf16), static_cast<int>(l.n),
          static_cast<int>(l.k));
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
    dim3 grid(static_cast<uint32_t>((l.n + 3) / 4), static_cast<uint32_t>(m));
    k_fp8_32x32_gemv<<<grid, 128, 0, cu_s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(ldx),
        reinterpret_cast<const uint8_t*>(l.words), reinterpret_cast<const uint8_t*>(l.scales),
        reinterpret_cast<void*>(y), static_cast<int64_t>(ldy), y_f32 ? 1 : 0,
        static_cast<int>(m), static_cast<int>(l.n), static_cast<int>(l.k));
  } else if (l.fmt == 2) {
    dim3 grid(static_cast<uint32_t>((l.n + 3) / 4), static_cast<uint32_t>(m));
    k_bf16_gemv<<<grid, 128, 0, cu_s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(ldx),
        reinterpret_cast<const __nv_bfloat16*>(l.words),
        reinterpret_cast<void*>(y), static_cast<int64_t>(ldy), y_f32 ? 1 : 0,
        static_cast<int>(m), static_cast<int>(l.n), static_cast<int>(l.k));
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
  return true;
}

bool Dsv41NativeKernels::experts(Stream stream, const Dsv41Experts& ex, uint64_t x_bf16,
                                 size_t x_stride, uint64_t pick_i32, uint64_t wts_f32,
                                 uint64_t out_f32, uint64_t scratch_bf16, size_t r, size_t slots,
                                 float swiglu_limit, std::string& err) const {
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

  cudaMemsetAsync(reinterpret_cast<void*>(out_f32), 0, r * hidden * sizeof(float), cu_s);

  const uint64_t routed_act = scratch_bf16;
  const uint64_t shared_act = scratch_bf16 + static_cast<uint64_t>(r * top_k * width) * 2ull;

  // 1. Routed MXFP4 experts (w1 + w3 + SwiGLU -> routed_act)
  {
    dim3 g1(static_cast<uint32_t>((width + 3) / 4), static_cast<uint32_t>(r * top_k));
    k_mxfp4_moe_w13_swiglu<<<g1, 128, 0, cu_s>>>(
        reinterpret_cast<const uint8_t*>(ex.mxfp4_w1), reinterpret_cast<const uint8_t*>(ex.mxfp4_s1),
        reinterpret_cast<const uint8_t*>(ex.mxfp4_w3), reinterpret_cast<const uint8_t*>(ex.mxfp4_s3),
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
        reinterpret_cast<const int32_t*>(pick_i32), reinterpret_cast<const float*>(wts_f32),
        reinterpret_cast<__nv_bfloat16*>(routed_act),
        static_cast<int>(r), static_cast<int>(slots), top_k, n_routed, width, hidden, swiglu_limit);
  }
  // 2. Routed MXFP4 experts (w2 accumulate -> out_f32)
  {
    dim3 g2(static_cast<uint32_t>((hidden + 3) / 4), static_cast<uint32_t>(r * top_k));
    k_mxfp4_moe_w2_accum<<<g2, 128, 0, cu_s>>>(
        reinterpret_cast<const uint8_t*>(ex.mxfp4_w2), reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
        reinterpret_cast<const __nv_bfloat16*>(routed_act),
        reinterpret_cast<const int32_t*>(pick_i32),
        reinterpret_cast<float*>(out_f32),
        static_cast<int>(r), static_cast<int>(slots), top_k, n_routed, width, hidden);
  }
  // 3. Shared FP8 32x32 expert (w1 + w3 + SwiGLU -> shared_act -> w2 accumulate -> out_f32)
  if (ex.sh_w1.present()) {
    dim3 gs1(static_cast<uint32_t>((width + 3) / 4), static_cast<uint32_t>(r));
    k_fp8_shared_w13_swiglu<<<gs1, 128, 0, cu_s>>>(
        reinterpret_cast<const uint8_t*>(ex.sh_w1.words), reinterpret_cast<const uint8_t*>(ex.sh_w1.scales),
        reinterpret_cast<const uint8_t*>(ex.sh_w3.words), reinterpret_cast<const uint8_t*>(ex.sh_w3.scales),
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
        reinterpret_cast<__nv_bfloat16*>(shared_act),
        static_cast<int>(r), width, hidden, swiglu_limit);
    dim3 gs2(static_cast<uint32_t>((hidden + 3) / 4), static_cast<uint32_t>(r));
    k_fp8_shared_w2_accum<<<gs2, 128, 0, cu_s>>>(
        reinterpret_cast<const uint8_t*>(ex.sh_w2.words), reinterpret_cast<const uint8_t*>(ex.sh_w2.scales),
        reinterpret_cast<const __nv_bfloat16*>(shared_act),
        reinterpret_cast<float*>(out_f32),
        static_cast<int>(r), width, hidden);
  }
  return true;
}

}  // namespace bf::dsv41
