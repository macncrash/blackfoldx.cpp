// Blackwell SM120a/SM121a high-throughput prefill, 2-pass sign-sketch lm_head, exact 0-TV
// sampled speculative verification, and FP8 E4M3 KV-cache QSA kernels.
//
// 100% compatible with blackfold.cpp's row-major ModelOpt NVFP4 weight layout (no weight
// repacking or duplicate MoE sidecar).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "blackfold/host_resources.hpp"
#include "blackfold/qwen4_prefill_kernels.hpp"
#include "qwen4_ops.cuh"

namespace bf::qwen4 {
namespace {

using namespace dev;

constexpr int kInvalid = static_cast<int>(cudaErrorInvalidValue);

inline int last_error() { return static_cast<int>(cudaGetLastError()); }
inline unsigned blocks_for(long long n, int threads) { return static_cast<unsigned>((n + threads - 1) / threads); }

// Cached SM >= 12.0 check per device (safe during CUDA Graph capture).
inline bool device_is_sm120() {
  static int cache[64] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  if (dev >= 64) {
    int major = 0;
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 12;
  }
  if (cache[dev] == 0) {
    int major = 0;
    const bool ok =
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 12;
    cache[dev] = ok ? 2 : 1;
  }
  return cache[dev] == 2;
}

// 256-byte aligned workspace carver (measures size when base is null).
struct Carver {
  char* base;
  size_t off = 0;
  template <typename T>
  T* take(size_t count) {
    off = (off + 255) & ~size_t(255);
    T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
    off += count * sizeof(T);
    return p;
  }
};

// =============================================================================================
// Blackwell SM120a / SM121a PTX primitives + FP16 MMA helper
// =============================================================================================

// Two FP32 values -> packed E2M1x2 byte (a in low nibble bits 3:0, b in high nibble bits 7:4).
__device__ __forceinline__ uint8_t sm120_cvt_f32x2_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint32_t out;
  asm("{\n\t"
      ".reg .b8 tmp;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n\t"
      "cvt.u32.u8 %0, tmp;\n\t"
      "}"
      : "=r"(out)
      : "f"(a), "f"(b));
  return static_cast<uint8_t>(out);
#else
  auto enc = [](float v) -> uint32_t {
    const uint32_t m = e2m1_mag_code(fabsf(v));
    const uint32_t s = (v < 0.0f && m != 0u) ? 8u : 0u;
    return s | m;
  };
  return static_cast<uint8_t>(enc(a) | (enc(b) << 4));
#endif
}

// Native Blackwell W4A4 block-scale tensor core MMA:
//   D[16, 8] += A[16, 64] * B[64, 8] with 4x ue4m3 block scales (16 elements per scale).
// Lane mapping (gid = lane >> 2, t4 = lane & 3):
//   a0 = A[gid,     t4*8..+7], a1 = A[gid+8, t4*8..+7]
//   a2 = A[gid,  32+t4*8..+7], a3 = A[gid+8, 32+t4*8..+7]
//   b0 = B[t4*8..+7, gid],     b1 = B[32+t4*8..+7, gid]
//   sa: t4==0 -> 4 ue4m3 bytes for A row gid; t4==1 -> A row gid+8; t4>=2 -> 0
//   sb: t4==0 -> 4 ue4m3 bytes for B col gid; t4>=1 -> 0
//   d0 = D[gid, 2*t4], d1 = D[gid, 2*t4+1], d2 = D[gid+8, 2*t4], d3 = D[gid+8, 2*t4+1]
__device__ __forceinline__ void sm120_mma_mxf4_m16n8k64(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                        uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                                        uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,%16}, %17, {%18,%19};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sa),
        "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)), "r"(sb), "h"(static_cast<uint16_t>(0)),
        "h"(static_cast<uint16_t>(0)));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  (void)sa;
  (void)sb;
#endif
}

// Standard FP16 tensor core MMA: D[16, 8] += A[16, 16] * B[16, 8] (row.col).
__device__ __forceinline__ void mma_f16_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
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

// Predicated 16-byte global -> shared copy (zero-fills when !pred without dereferencing gmem_src).
__device__ __forceinline__ void cp_async16_or_zero(void* smem_dst, const void* gmem_src, bool pred) {
  if (pred) {
    cp_async16(smem_dst, gmem_src);
  } else {
    *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
  }
}

// Positive float -> unsigned E4M3 (ue4m3, 0x00..0x7e) scale byte.
__device__ __forceinline__ uint8_t f_to_ue4m3_scale(float raw_sc) {
  const float clamped = fminf(fmaxf(raw_sc, 0.0f), 448.0f);
  return static_cast<uint8_t>(f_to_e4m3(clamped) & 0x7fu);
}

// Shared-memory exclusive prefix scan (blockDim.x a multiple of 32, <= 1024).
__device__ __forceinline__ int pf_block_excl_scan(int v, int* wsum, int& total) {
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

// Order-preserving float -> uint32 key (larger float -> larger key; NaN -> 0; +0 == -0).
__device__ __forceinline__ uint32_t f32_order_key(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0u;
  if ((u & 0x7fffffffu) == 0u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// =============================================================================================
// 1A. Dynamic 2-level BF16 -> NVFP4 Activation Quantizer (arbitrary K % 64 == 0)
// =============================================================================================
__global__ void __launch_bounds__(256) quant_bf16_to_nvfp4_kernel(const uint16_t* __restrict__ x_bf16,
                                                                  uint32_t* __restrict__ x_q4,
                                                                  uint32_t* __restrict__ x_s4,
                                                                  float* __restrict__ x_tok_sc, int K) {
  __shared__ float sw[8];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const uint16_t* xr = x_bf16 + static_cast<long long>(r) * K;
  const bool xvec = aligned_to(xr, 16);
  const int n8 = K >> 3;   // number of 8-element groups (= K/8, multiple of 8 since K%64==0)
  const int n64 = K >> 6;  // number of 64-element scale words (= K/64)
  uint32_t* qr = x_q4 + static_cast<long long>(r) * n8;
  uint32_t* sr = x_s4 + static_cast<long long>(r) * n64;

  // Fast single-read path when K <= 2048 (n8 <= 256): keep f[8] in registers across Pass 1 -> Pass 2.
  if (n8 <= 256) {
    const bool live = tid < n8;
    float f[8] = {};
    float am = 0.0f;
    if (live) {
      load_bf16x8(xr + tid * 8, xvec, f);
#pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(f[i]));
    }
    const float wam = warp_max(am);
    if (lane == 0) sw[wid] = wam;
    __syncthreads();
    if (wid == 0) {
      float mx = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(kFull, mx, o));
      if (lane == 0) {
        const float sc = fmaxf(mx * (1.0f / 2048.0f), 1e-12f);
        sw[0] = sc;
        x_tok_sc[r] = sc;
      }
    }
    __syncthreads();

    const float inv_tok = __fdiv_rn(1.0f, sw[0]);
    float am8 = 0.0f;
    if (live) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        f[i] = __fmul_rn(f[i], inv_tok);
        am8 = fmaxf(am8, fabsf(f[i]));
      }
    }
    const float bmax16 = fmaxf(am8, __shfl_xor_sync(kFull, am8, 1));
    const uint8_t sc_u8 = f_to_ue4m3_scale(bmax16 * (1.0f / 6.0f));
    const float sc_f = e4m3_to_f_fast(sc_u8);
    const float inv_b = (sc_f > 0.0f) ? __fdiv_rn(1.0f, sc_f) : 0.0f;

    if (live) {
      const uint32_t b0 = sm120_cvt_f32x2_e2m1x2(f[0] * inv_b, f[1] * inv_b);
      const uint32_t b1 = sm120_cvt_f32x2_e2m1x2(f[2] * inv_b, f[3] * inv_b);
      const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(f[4] * inv_b, f[5] * inv_b);
      const uint32_t b3 = sm120_cvt_f32x2_e2m1x2(f[6] * inv_b, f[7] * inv_b);
      qr[tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    const uint32_t s0 = sc_u8;
    const uint32_t s1 = __shfl_xor_sync(kFull, s0, 2);
    const uint32_t s2 = __shfl_xor_sync(kFull, s0, 4);
    const uint32_t s3 = __shfl_xor_sync(kFull, s0, 6);
    if ((tid & 7) == 0 && live) {
      sr[tid >> 3] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    return;
  }

  // General 2-pass path for K > 2048.
  float am = 0.0f;
  for (int g = tid; g < n8; g += 256) {
    float f[8];
    load_bf16x8(xr + g * 8, xvec, f);
#pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(f[i]));
  }
  const float wam = warp_max(am);
  if (lane == 0) sw[wid] = wam;
  __syncthreads();
  if (wid == 0) {
    float mx = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(kFull, mx, o));
    if (lane == 0) {
      // Scale headroom: 2048/6 = 341.33 < 448 -> block scales stay well inside normal E4M3 range.
      const float sc = fmaxf(mx * (1.0f / 2048.0f), 1e-12f);
      sw[0] = sc;
      x_tok_sc[r] = sc;
    }
  }
  __syncthreads();

  const float inv_tok = __fdiv_rn(1.0f, sw[0]);

  for (int base = 0; base < n8; base += 256) {
    const int g = base + tid;
    const bool live = g < n8;
    float f[8] = {};
    float am8 = 0.0f;
    if (live) {
      load_bf16x8(xr + g * 8, xvec, f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        f[i] = __fmul_rn(f[i], inv_tok);
        am8 = fmaxf(am8, fabsf(f[i]));
      }
    }
    // Adjacent pair (tid, tid ^ 1) shares a 16-element NVFP4 scale block.
    const float bmax16 = fmaxf(am8, __shfl_xor_sync(kFull, am8, 1));
    const uint8_t sc_u8 = f_to_ue4m3_scale(bmax16 * (1.0f / 6.0f));
    const float sc_f = e4m3_to_f_fast(sc_u8);
    const float inv_b = (sc_f > 0.0f) ? __fdiv_rn(1.0f, sc_f) : 0.0f;

    if (live) {
      const uint32_t b0 = sm120_cvt_f32x2_e2m1x2(f[0] * inv_b, f[1] * inv_b);
      const uint32_t b1 = sm120_cvt_f32x2_e2m1x2(f[2] * inv_b, f[3] * inv_b);
      const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(f[4] * inv_b, f[5] * inv_b);
      const uint32_t b3 = sm120_cvt_f32x2_e2m1x2(f[6] * inv_b, f[7] * inv_b);
      qr[g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    // Pack the 4 block scales for K=64 from lanes (t0 = 0, 2, 4, 6).
    const uint32_t s0 = sc_u8;
    const uint32_t s1 = __shfl_xor_sync(kFull, s0, 2);
    const uint32_t s2 = __shfl_xor_sync(kFull, s0, 4);
    const uint32_t s3 = __shfl_xor_sync(kFull, s0, 6);
    if ((tid & 7) == 0 && live) {
      sr[g >> 3] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  }
}

// Fused SwiGLU(gate, up) -> dynamic 2-level NVFP4 quantizer (eliminates BF16 intermediate
// round-trip for the shared expert when shared_down is NVFP4 and K % 64 == 0).
__global__ void __launch_bounds__(256) moe_mxf4_swiglu_quant_kernel(const uint16_t* __restrict__ gate,
                                                                    const uint16_t* __restrict__ up,
                                                                    uint32_t* __restrict__ x_q4,
                                                                    uint32_t* __restrict__ x_s4,
                                                                    float* __restrict__ x_tok_sc, int K) {
  __shared__ float sw[8];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const uint16_t* gr = gate + static_cast<long long>(r) * K;
  const uint16_t* ur = up + static_cast<long long>(r) * K;
  const bool gvec = aligned_to(gr, 16);
  const bool uvec = aligned_to(ur, 16);
  const int n8 = K >> 3;
  const int n64 = K >> 6;
  uint32_t* qr = x_q4 + static_cast<long long>(r) * n8;
  uint32_t* sr = x_s4 + static_cast<long long>(r) * n64;

  auto load_swiglu8 = [&](int g, float (&out)[8]) {
    float gf[8], uf[8];
    load_bf16x8(gr + g * 8, gvec, gf);
    load_bf16x8(ur + g * 8, uvec, uf);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = rbf(__fmul_rn(rbf(hc_silu(gf[i])), uf[i]));
  };

  if (n8 <= 256) {
    const bool live = tid < n8;
    float f[8] = {};
    float am = 0.0f;
    if (live) {
      load_swiglu8(tid, f);
#pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(f[i]));
    }
    const float wam = warp_max(am);
    if (lane == 0) sw[wid] = wam;
    __syncthreads();
    if (wid == 0) {
      float mx = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(kFull, mx, o));
      if (lane == 0) {
        const float sc = fmaxf(mx * (1.0f / 2048.0f), 1e-12f);
        sw[0] = sc;
        x_tok_sc[r] = sc;
      }
    }
    __syncthreads();

    const float inv_tok = __fdiv_rn(1.0f, sw[0]);
    float am8 = 0.0f;
    if (live) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        f[i] = __fmul_rn(f[i], inv_tok);
        am8 = fmaxf(am8, fabsf(f[i]));
      }
    }
    const float bmax16 = fmaxf(am8, __shfl_xor_sync(kFull, am8, 1));
    const uint8_t sc_u8 = f_to_ue4m3_scale(bmax16 * (1.0f / 6.0f));
    const float sc_f = e4m3_to_f_fast(sc_u8);
    const float inv_b = (sc_f > 0.0f) ? __fdiv_rn(1.0f, sc_f) : 0.0f;

    if (live) {
      const uint32_t b0 = sm120_cvt_f32x2_e2m1x2(f[0] * inv_b, f[1] * inv_b);
      const uint32_t b1 = sm120_cvt_f32x2_e2m1x2(f[2] * inv_b, f[3] * inv_b);
      const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(f[4] * inv_b, f[5] * inv_b);
      const uint32_t b3 = sm120_cvt_f32x2_e2m1x2(f[6] * inv_b, f[7] * inv_b);
      qr[tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    const uint32_t s0 = sc_u8;
    const uint32_t s1 = __shfl_xor_sync(kFull, s0, 2);
    const uint32_t s2 = __shfl_xor_sync(kFull, s0, 4);
    const uint32_t s3 = __shfl_xor_sync(kFull, s0, 6);
    if ((tid & 7) == 0 && live) {
      sr[tid >> 3] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    return;
  }

  float am = 0.0f;
  for (int g = tid; g < n8; g += 256) {
    float f[8];
    load_swiglu8(g, f);
#pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(f[i]));
  }
  const float wam = warp_max(am);
  if (lane == 0) sw[wid] = wam;
  __syncthreads();
  if (wid == 0) {
    float mx = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(kFull, mx, o));
    if (lane == 0) {
      const float sc = fmaxf(mx * (1.0f / 2048.0f), 1e-12f);
      sw[0] = sc;
      x_tok_sc[r] = sc;
    }
  }
  __syncthreads();

  const float inv_tok = __fdiv_rn(1.0f, sw[0]);
  for (int base = 0; base < n8; base += 256) {
    const int g = base + tid;
    const bool live = g < n8;
    float f[8] = {};
    float am8 = 0.0f;
    if (live) {
      load_swiglu8(g, f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        f[i] = __fmul_rn(f[i], inv_tok);
        am8 = fmaxf(am8, fabsf(f[i]));
      }
    }
    const float bmax16 = fmaxf(am8, __shfl_xor_sync(kFull, am8, 1));
    const uint8_t sc_u8 = f_to_ue4m3_scale(bmax16 * (1.0f / 6.0f));
    const float sc_f = e4m3_to_f_fast(sc_u8);
    const float inv_b = (sc_f > 0.0f) ? __fdiv_rn(1.0f, sc_f) : 0.0f;

    if (live) {
      const uint32_t b0 = sm120_cvt_f32x2_e2m1x2(f[0] * inv_b, f[1] * inv_b);
      const uint32_t b1 = sm120_cvt_f32x2_e2m1x2(f[2] * inv_b, f[3] * inv_b);
      const uint32_t b2 = sm120_cvt_f32x2_e2m1x2(f[4] * inv_b, f[5] * inv_b);
      const uint32_t b3 = sm120_cvt_f32x2_e2m1x2(f[6] * inv_b, f[7] * inv_b);
      qr[g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    const uint32_t s0 = sc_u8;
    const uint32_t s1 = __shfl_xor_sync(kFull, s0, 2);
    const uint32_t s2 = __shfl_xor_sync(kFull, s0, 4);
    const uint32_t s3 = __shfl_xor_sync(kFull, s0, 6);
    if ((tid & 7) == 0 && live) {
      sr[g >> 3] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  }
}

// =============================================================================================
// 1B. Dense L2-Tiled W4A4 NVFP4 Prefill GEMM (mxf4nvf4.m16n8k64)
//     Tile: BM=64 x BN=128 x BK=128 (2x K64 per async group), Block=256 (4 N-warps x 2 M-warps).
//     4 adjacent threads per row pull 64B contiguous weight/activation chunks via cp.async.cg,
//     2 adjacent threads per row pull 8B contiguous scales, zero SMEM bank conflicts (33 KB SMEM),
//     and coalesced SMEM-staged BF16 epilogue stores.
// =============================================================================================
constexpr int kGemmBM = 64;
constexpr int kGemmBN = 128;
constexpr int kGemmSwizzleM = 8;

__global__ void __launch_bounds__(256, 2) gemm_nvfp4_mxf4_kernel(
    const uint32_t* __restrict__ x_q4,   // [M, K/8]
    const uint32_t* __restrict__ x_s4,   // [M, K/64]
    const float* __restrict__ x_tok_sc,  // [M]
    const uint8_t* __restrict__ w_q,     // [N, K/2]
    const uint8_t* __restrict__ w_s,     // [N, K/16]
    float w_gs, uint16_t* __restrict__ y_bf16, float* __restrict__ y_f32, int M, int N, int K, int tiles_m,
    int tiles_n) {
  // 2D L2 swizzle: group kGemmSwizzleM M-tiles together along N so W and X stay L2-hot.
  const int lin = blockIdx.x;
  const int group_sz = kGemmSwizzleM * tiles_n;
  const int group_id = lin / group_sz;
  const int first_m = group_id * kGemmSwizzleM;
  const int group_m = min(kGemmSwizzleM, tiles_m - first_m);
  const int in_group = lin - group_id * group_sz;
  const int tile_m = first_m + (in_group % group_m);
  const int tile_n = in_group / group_m;

  const int m0 = tile_m * kGemmBM;
  const int n0 = tile_n * kGemmBN;
  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 5;     // 0..7
  const int lane = tid & 31;
  const int n_sub = wid >> 1;  // 0..3 (32 N-rows/warp)
  const int m_sub = wid & 1;   // 0..1 (32 M-rows/warp)
  const int gid = lane >> 2;   // 0..7
  const int t4 = lane & 3;     // 0..3

  const int num_k64 = K >> 6;
  const int num_k128 = (num_k64 + 1) >> 1;
  const long long w_row_u32 = K >> 3;   // K/8 uint32 per weight row
  const long long ws_row_u32 = K >> 6;  // K/64 uint32 per scale row

  const uint32_t* w_q32 = reinterpret_cast<const uint32_t*>(w_q);
  const uint32_t* w_s32 = reinterpret_cast<const uint32_t*>(w_s);

  // Stride 20 uint32 = 80 bytes -> 16-byte aligned AND zero bank conflicts for (gid, t4) across
  // both kk=0 (cols 0..7) and kk=1 (cols 8..15)!
  alignas(16) __shared__ uint32_t s_W[2][kGemmBN][20];
  __shared__ uint32_t s_Ws[2][kGemmBN][2];
  alignas(16) __shared__ uint32_t s_X[2][kGemmBM][20];
  __shared__ uint32_t s_Xs[2][kGemmBM][2];

  // 4 adjacent threads per row -> 64B contiguous half-cache-line per row!
  const int cp_r64 = tid >> 2;   // 0..63
  const int cp_col4 = tid & 3;   // 0..3 (4 x 16B = 64B = K128)
  // 2 adjacent threads per row -> 8B contiguous scales per row!
  const int ws_row = tid >> 1;   // 0..127
  const int ws_k = tid & 1;      // 0..1
  const int xs_row = tid >> 1;   // 0..63 for tid < 128
  const int xs_k = tid & 1;      // 0..1

  const bool w0_live = (n0 + cp_r64) < N;
  const bool w1_live = (n0 + 64 + cp_r64) < N;
  const bool x_live = (m0 + cp_r64) < M;
  const bool ws_row_live = (n0 + ws_row) < N;
  const bool xs_row_live = (tid < 2 * kGemmBM) && ((m0 + xs_row) < M);

  auto issue_tile = [&](int slot, int k64_base, uint32_t& pf_ws, uint32_t& pf_xs) {
    const bool has_hi = (k64_base + 1) < num_k64;
    const bool chunk_ok = (cp_col4 < 2) || has_hi;
    const long long k_u32 = static_cast<long long>(k64_base) * 8;

    if (chunk_ok) {
      const uint4* w0_src =
          reinterpret_cast<const uint4*>(w_q32 + static_cast<long long>(n0 + cp_r64) * w_row_u32 + k_u32) + cp_col4;
      cp_async16_or_zero(&reinterpret_cast<uint4*>(s_W[slot][cp_r64])[cp_col4], w0_src, w0_live);

      const uint4* w1_src =
          reinterpret_cast<const uint4*>(w_q32 + static_cast<long long>(n0 + 64 + cp_r64) * w_row_u32 + k_u32) + cp_col4;
      cp_async16_or_zero(&reinterpret_cast<uint4*>(s_W[slot][64 + cp_r64])[cp_col4], w1_src, w1_live);

      const uint4* x_src =
          reinterpret_cast<const uint4*>(x_q4 + static_cast<long long>(m0 + cp_r64) * w_row_u32 + k_u32) + cp_col4;
      cp_async16_or_zero(&reinterpret_cast<uint4*>(s_X[slot][cp_r64])[cp_col4], x_src, x_live);
    }

    cp_async_commit();
    pf_ws = (ws_row_live && (ws_k == 0 || has_hi))
                ? __ldg(w_s32 + static_cast<long long>(n0 + ws_row) * ws_row_u32 + k64_base + ws_k)
                : 0u;
    if (tid < 2 * kGemmBM) {
      pf_xs = (xs_row_live && (xs_k == 0 || has_hi))
                  ? __ldg(x_s4 + static_cast<long long>(m0 + xs_row) * ws_row_u32 + k64_base + xs_k)
                  : 0u;
    }
  };

  uint32_t pf_ws = 0u, pf_xs = 0u;
  issue_tile(0, 0, pf_ws, pf_xs);

  float acc[2][4][4];
#pragma unroll
  for (int ni = 0; ni < 2; ++ni)
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

  const int nw_base = n_sub * 32;
  const int mw_base = m_sub * 32;

#pragma unroll 1
  for (int k128 = 0; k128 < num_k128; ++k128) {
    const int k64_base = k128 * 2;
    const int cur = k128 & 1;
    const bool has_hi = (k64_base + 1) < num_k64;
    cp_async_wait<0>();
    s_Ws[cur][ws_row][ws_k] = pf_ws;
    if (tid < 2 * kGemmBM) s_Xs[cur][xs_row][xs_k] = pf_xs;
    __syncthreads();

    if (k128 + 1 < num_k128) {
      issue_tile(cur ^ 1, k64_base + 2, pf_ws, pf_xs);
    }

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      if (kk == 1 && !has_hi) break;
      const int koff = kk * 8;
      uint32_t b0[4], b1[4], sb[4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int mr = mw_base + mi * 8 + gid;
        b0[mi] = s_X[cur][mr][koff + t4];
        b1[mi] = s_X[cur][mr][koff + 4 + t4];
        sb[mi] = (t4 == 0) ? s_Xs[cur][mr][kk] : 0u;
      }

#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int r0 = nw_base + ni * 16 + gid;
        const int r1 = r0 + 8;
        const uint32_t a0 = s_W[cur][r0][koff + t4];
        const uint32_t a1 = s_W[cur][r1][koff + t4];
        const uint32_t a2 = s_W[cur][r0][koff + 4 + t4];
        const uint32_t a3 = s_W[cur][r1][koff + 4 + t4];
        const uint32_t sa = (t4 == 0) ? s_Ws[cur][r0][kk] : ((t4 == 1) ? s_Ws[cur][r1][kk] : 0u);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          sm120_mma_mxf4_m16n8k64(acc[ni][mi][0], acc[ni][mi][1], acc[ni][mi][2], acc[ni][mi][3], a0, a1, a2, a3,
                                  b0[mi], b1[mi], sa, sb[mi]);
        }
      }
    }
  }

  // Load row scales for epilogue (s_X is disjoint from s_W).
  __syncthreads();
  float* s_tsc = reinterpret_cast<float*>(&s_X[0][0][0]);
  if (tid < kGemmBM) {
    s_tsc[tid] = ((m0 + tid) < M) ? x_tok_sc[m0 + tid] : 0.0f;
  }
  __syncthreads();

  // Stage BF16 outputs in s_W (20,480 B >= 64 * 136 * 2 = 17,408 B) for 100% coalesced stores.
  constexpr int kOutStride = 136;  // multiple of 8 uint16 (16B aligned per row)
  uint16_t* s_out = reinterpret_cast<uint16_t*>(&s_W[0][0][0]);

#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int n_l0 = nw_base + ni * 16 + gid;
    const int n_l1 = n_l0 + 8;
    const int n_g0 = n0 + n_l0;
    const int n_g1 = n0 + n_l1;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int m_l0 = mw_base + mi * 8 + t4 * 2;
      const int m_l1 = m_l0 + 1;
      const int m_g0 = m0 + m_l0;
      const int m_g1 = m0 + m_l1;
      const float s0 = w_gs * s_tsc[m_l0];
      const float s1 = w_gs * s_tsc[m_l1];
      const float v0 = acc[ni][mi][0] * s0;
      const float v1 = acc[ni][mi][1] * s1;
      const float v2 = acc[ni][mi][2] * s0;
      const float v3 = acc[ni][mi][3] * s1;
      if (y_bf16) {
        s_out[m_l0 * kOutStride + n_l0] = f2bf(v0);
        s_out[m_l1 * kOutStride + n_l0] = f2bf(v1);
        s_out[m_l0 * kOutStride + n_l1] = f2bf(v2);
        s_out[m_l1 * kOutStride + n_l1] = f2bf(v3);
      }
      if (y_f32) {
        if (m_g0 < M && n_g0 < N) y_f32[static_cast<long long>(m_g0) * N + n_g0] = v0;
        if (m_g1 < M && n_g0 < N) y_f32[static_cast<long long>(m_g1) * N + n_g0] = v1;
        if (m_g0 < M && n_g1 < N) y_f32[static_cast<long long>(m_g0) * N + n_g1] = v2;
        if (m_g1 < M && n_g1 < N) y_f32[static_cast<long long>(m_g1) * N + n_g1] = v3;
      }
    }
  }

  if (y_bf16) {
    __syncthreads();
    if ((n0 + kGemmBN <= N) && ((N & 7) == 0) && aligned_to(y_bf16, 16)) {
      const int vec_col = tid & 15;  // 0..15 (8 BF16 = 16B each -> 256B per row)
      const int r0 = tid >> 4;       // 0..15
#pragma unroll
      for (int r = r0; r < kGemmBM; r += 16) {
        if (m0 + r < M) {
          *reinterpret_cast<uint4*>(y_bf16 + static_cast<long long>(m0 + r) * N + n0 + vec_col * 8) =
              *reinterpret_cast<const uint4*>(s_out + r * kOutStride + vec_col * 8);
        }
      }
    } else {
      const int col = tid & 127;
      const int r0 = tid >> 7;
      if (n0 + col < N) {
        for (int r = r0; r < kGemmBM; r += 2) {
          if (m0 + r < M) {
            y_bf16[static_cast<long long>(m0 + r) * N + n0 + col] = s_out[r * kOutStride + col];
          }
        }
      }
    }
  }
}

// =============================================================================================
// 1C. Grouped Unique-Expert W4A4 NVFP4 MoE Prefill (Zero Weight Repacking)
// =============================================================================================
constexpr int kMoeMxf4TileM = 64;
constexpr int kMoeMxf4MaxExperts = 4096;

struct MoeMxf4Tile {
  int32_t u;
  int32_t c0;
};

// O(P + E) device-side expert grouping + 64-slot tile worklist builder (CUDA Graph capturable).
__global__ void __launch_bounds__(256) moe_group_tiles_kernel(const int32_t* __restrict__ picks, int P, int E,
                                                              int32_t* __restrict__ uniq, int32_t* __restrict__ offsets,
                                                              int32_t* __restrict__ pair_slot,
                                                              MoeMxf4Tile* __restrict__ tiles,
                                                              int32_t* __restrict__ num_unique,
                                                              int32_t* __restrict__ num_tiles) {
  extern __shared__ int smem_grp[];
  int* s_cnt = smem_grp;          // [E + 1]
  int* s_run = smem_grp + E + 1;  // [E + 1]
  __shared__ int wsum[32];
  const int tid = threadIdx.x;
  const int nb = E + 1;
  auto key_of = [&](int i) {
    const int e = picks[i];
    return (e >= 0 && e < E) ? e : E;
  };
  for (int b = tid; b < nb; b += 256) s_cnt[b] = 0;
  __syncthreads();
  for (int i = tid; i < P; i += 256) atomicAdd(&s_cnt[key_of(i)], 1);
  __syncthreads();

  int carry_off = 0, carry_u = 0, carry_t = 0;
  for (int base = 0; base < nb; base += 256) {
    const int b = base + tid;
    const int c = (b < nb) ? s_cnt[b] : 0;
    const int nt = (c > 0) ? ((c + kMoeMxf4TileM - 1) / kMoeMxf4TileM) : 0;
    int tot_off = 0, tot_u = 0, tot_t = 0;
    const int off = carry_off + pf_block_excl_scan(c, wsum, tot_off);
    const int u = carry_u + pf_block_excl_scan(c > 0 ? 1 : 0, wsum, tot_u);
    const int t0 = carry_t + pf_block_excl_scan(nt, wsum, tot_t);
    if (b < nb) {
      s_run[b] = off;
      if (c > 0) {
        uniq[u] = (b == E) ? -1 : b;
        offsets[u] = off;
        for (int t = 0; t < nt; ++t) {
          tiles[t0 + t] = MoeMxf4Tile{u, t * kMoeMxf4TileM};
        }
      }
    }
    carry_off += tot_off;
    carry_u += tot_u;
    carry_t += tot_t;
  }
  if (tid == 0) {
    *num_unique = carry_u;
    offsets[carry_u] = P;
    *num_tiles = carry_t;
  }
  __syncthreads();

  for (int i = tid; i < P; i += 256) {
    const int pos = atomicAdd(&s_run[key_of(i)], 1);
    pair_slot[pos] = i;
  }
}

// Fused Stage-1 Gate+Up -> SwiGLU -> Dynamic Per-Slot 2-Level NVFP4 Quantization (used when
// inter <= 128 and P >= 8192, where single-CTA-per-tile occupancy is already saturated and
// inter/64 <= 2 avoids serializing many passes).
// Uses power-of-two per-slot global scale + 3-bit-mantissa block scales (exact in normal ue4m3
// range >= 2^-6 of the slot's max block scale; subnormal approximation below) and skips the
// intermediate BF16 rounding applied by the parallel Stage-1 + quant_bf16_to_nvfp4 path.
// Grid: max_tiles (1 CTA covers ALL `inter` columns for its 64-slot tile), Block: 256.
template <int kMaxBlocks>
__global__ void __launch_bounds__(256, 2) moe_mxf4_stage1_fused_kernel(
    const uint32_t* __restrict__ x_q4,   // [rows, hidden/8]
    const uint32_t* __restrict__ x_s4,   // [rows, hidden/64]
    const float* __restrict__ x_tok_sc,  // [rows]
    const int32_t* __restrict__ uniq, const int32_t* __restrict__ offsets, const int32_t* __restrict__ pair_slot,
    const MoeMxf4Tile* __restrict__ tiles, const int32_t* __restrict__ num_tiles, ExpertTable tb,
    uint32_t* __restrict__ inter_q4,    // [P, inter/8]
    uint32_t* __restrict__ inter_s4,    // [P, inter/64]
    float* __restrict__ inter_tok_sc,   // [P]
    int top_k, int hidden, int inter) {
  const int tile_idx = blockIdx.x;
  if (tile_idx >= *num_tiles) return;

  const MoeMxf4Tile tl = tiles[tile_idx];
  const int u = tl.u;
  const int c0 = tl.c0;
  const int e = uniq[u];
  const int off = offsets[u];
  const int end = offsets[u + 1];
  const int nc = min(kMoeMxf4TileM, end - off - c0);
  if (nc <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n_sub = wid >> 1;  // 0..3 (16 inter cols/warp = 1 NVFP4 block!)
  const int m_sub = wid & 1;   // 0..1 (32 slots/warp)
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  if (e < 0 || e >= tb.num_experts) {
    const int nq = inter >> 3;
    const int ns = inter >> 6;
    for (int i = tid; i < nc * nq; i += 256) {
      const int ci = i / nq, q = i - ci * nq;
      inter_q4[static_cast<long long>(off + c0 + ci) * nq + q] = 0u;
    }
    for (int i = tid; i < nc * ns; i += 256) {
      const int ci = i / ns, s = i - ci * ns;
      inter_s4[static_cast<long long>(off + c0 + ci) * ns + s] = 0u;
    }
    if (tid < nc) inter_tok_sc[off + c0 + tid] = 1e-12f;
    return;
  }

  __shared__ int32_t s_toks[kMoeMxf4TileM];
  __shared__ float s_tsc[kMoeMxf4TileM];
  __shared__ uint16_t s_bscale[kMoeMxf4TileM][kMaxBlocks];  // 3-bit-mantissa q_bscale (lossless in BF16)
  alignas(16) __shared__ uint32_t s_W[2][128][20];          // [0..63] = Gate, [64..127] = Up
  __shared__ uint32_t s_Ws[2][128][2];
  alignas(16) __shared__ uint32_t s_X[2][kMoeMxf4TileM][20];
  __shared__ uint32_t s_Xs[2][kMoeMxf4TileM][2];

  if (tid < kMoeMxf4TileM) {
    const int tok = (tid < nc) ? (pair_slot[off + c0 + tid] / top_k) : 0;
    s_toks[tid] = tok;
    s_tsc[tid] = (tid < nc) ? x_tok_sc[tok] : 0.0f;
  }
  __syncthreads();

  const int num_k64 = hidden >> 6;
  const int num_k128 = (num_k64 + 1) >> 1;
  const long long w_row_u32 = hidden >> 3;
  const long long ws_row_u32 = hidden >> 6;
  const uint32_t* gw_q32 = reinterpret_cast<const uint32_t*>(tb.gate_w[e]);
  const uint32_t* gw_s32 = reinterpret_cast<const uint32_t*>(tb.gate_s[e]);
  const uint32_t* uw_q32 = reinterpret_cast<const uint32_t*>(tb.up_w[e]);
  const uint32_t* uw_s32 = reinterpret_cast<const uint32_t*>(tb.up_s[e]);

  const float ggs = tb.gate_gs[e];
  const float ugs = tb.up_gs[e];

  const int cp_r64 = tid >> 2;  // 0..63
  const int cp_col4 = tid & 3;  // 0..3 (64B contiguous per row!)
  const int ws_row = tid >> 1;  // 0..127 (<64: gate, >=64: up)
  const int ws_k = tid & 1;     // 0..1
  const int xs_row = tid >> 1;  // 0..63 for tid < 128
  const int xs_k = tid & 1;     // 0..1
  const bool cp_x_live = cp_r64 < nc;
  const bool xs_live = (tid < 2 * kMoeMxf4TileM) && (xs_row < nc);

  const int nw_base = n_sub * 16;
  const int mw_base = m_sub * 32;
  const int nc_w = max(0, min(32, nc - mw_base));
  const int num_nblks = inter >> 6;
  const int nq_row = inter >> 3;

  float* s_ep = reinterpret_cast<float*>(&s_W[0][0][0]);  // 8 * 8 * 36 * 4 = 9,216 B <= 20,480 B
  float* my_r = s_ep + wid * (8 * 36);
  const int c_sub = lane >> 4;  // 0..1
  const int col = lane & 15;    // 0..15

#pragma unroll 1
  for (int n_blk = 0; n_blk < num_nblks; ++n_blk) {
    const int n0 = n_blk * 64;

    auto issue_tile = [&](int slot, int k64_base, uint32_t& pf_ws, uint32_t& pf_xs) {
      const bool has_hi = (k64_base + 1) < num_k64;
      const bool chunk_ok = (cp_col4 < 2) || has_hi;
      const long long k_u32 = static_cast<long long>(k64_base) * 8;

      if (chunk_ok) {
        const uint4* gw_src =
            reinterpret_cast<const uint4*>(gw_q32 + static_cast<long long>(n0 + cp_r64) * w_row_u32 + k_u32) + cp_col4;
        cp_async16(&reinterpret_cast<uint4*>(s_W[slot][cp_r64])[cp_col4], gw_src);

        const uint4* uw_src =
            reinterpret_cast<const uint4*>(uw_q32 + static_cast<long long>(n0 + cp_r64) * w_row_u32 + k_u32) + cp_col4;
        cp_async16(&reinterpret_cast<uint4*>(s_W[slot][64 + cp_r64])[cp_col4], uw_src);

        const uint4* x_src =
            reinterpret_cast<const uint4*>(x_q4 + static_cast<long long>(s_toks[cp_r64]) * w_row_u32 + k_u32) + cp_col4;
        cp_async16_or_zero(&reinterpret_cast<uint4*>(s_X[slot][cp_r64])[cp_col4], x_src, cp_x_live);
      }

      cp_async_commit();
      const uint32_t* sbase = (ws_row >= 64) ? uw_s32 : gw_s32;
      pf_ws = (ws_k == 0 || has_hi)
                  ? __ldg(sbase + static_cast<long long>(n0 + (ws_row & 63)) * ws_row_u32 + k64_base + ws_k)
                  : 0u;
      if (tid < 2 * kMoeMxf4TileM) {
        pf_xs = (xs_live && (xs_k == 0 || has_hi))
                    ? __ldg(x_s4 + static_cast<long long>(s_toks[xs_row]) * ws_row_u32 + k64_base + xs_k)
                    : 0u;
      }
    };

    uint32_t pf_ws = 0u, pf_xs = 0u;
    issue_tile(0, 0, pf_ws, pf_xs);

    float g_acc[4][4], u_acc[4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      g_acc[mt][0] = g_acc[mt][1] = g_acc[mt][2] = g_acc[mt][3] = 0.0f;
      u_acc[mt][0] = u_acc[mt][1] = u_acc[mt][2] = u_acc[mt][3] = 0.0f;
    }

#pragma unroll 1
    for (int k128 = 0; k128 < num_k128; ++k128) {
      const int k64_base = k128 * 2;
      const int cur = k128 & 1;
      const bool has_hi = (k64_base + 1) < num_k64;
      cp_async_wait<0>();
      s_Ws[cur][ws_row][ws_k] = pf_ws;
      if (tid < 2 * kMoeMxf4TileM) s_Xs[cur][xs_row][xs_k] = pf_xs;
      __syncthreads();

      if (k128 + 1 < num_k128) {
        issue_tile(cur ^ 1, k64_base + 2, pf_ws, pf_xs);
      }

      if (nc_w > 0) {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          if (kk == 1 && !has_hi) break;
          const int koff = kk * 8;
          const int g0 = nw_base + gid, g1 = g0 + 8;
          const uint32_t ga0 = s_W[cur][g0][koff + t4], ga1 = s_W[cur][g1][koff + t4];
          const uint32_t ga2 = s_W[cur][g0][koff + 4 + t4], ga3 = s_W[cur][g1][koff + 4 + t4];
          const uint32_t gsa = (t4 == 0) ? s_Ws[cur][g0][kk] : ((t4 == 1) ? s_Ws[cur][g1][kk] : 0u);

          const int u0 = 64 + g0, u1 = 64 + g1;
          const uint32_t ua0 = s_W[cur][u0][koff + t4], ua1 = s_W[cur][u1][koff + t4];
          const uint32_t ua2 = s_W[cur][u0][koff + 4 + t4], ua3 = s_W[cur][u1][koff + 4 + t4];
          const uint32_t usa = (t4 == 0) ? s_Ws[cur][u0][kk] : ((t4 == 1) ? s_Ws[cur][u1][kk] : 0u);

#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            if (mt == 0 || mt * 8 < nc_w) {
              const int mr = mw_base + mt * 8 + gid;
              const uint32_t b0 = (mr < nc) ? s_X[cur][mr][koff + t4] : 0u;
              const uint32_t b1 = (mr < nc) ? s_X[cur][mr][koff + 4 + t4] : 0u;
              const uint32_t sb = (t4 == 0 && mr < nc) ? s_Xs[cur][mr][kk] : 0u;
              sm120_mma_mxf4_m16n8k64(g_acc[mt][0], g_acc[mt][1], g_acc[mt][2], g_acc[mt][3], ga0, ga1, ga2, ga3, b0,
                                      b1, gsa, sb);
              sm120_mma_mxf4_m16n8k64(u_acc[mt][0], u_acc[mt][1], u_acc[mt][2], u_acc[mt][3], ua0, ua1, ua2, ua3, b0,
                                      b1, usa, sb);
            }
          }
        }
      }
    }
    __syncthreads();  // All warps finished reading s_W before aliasing s_ep onto s_W.

    if (nc_w > 0) {
      const int b_idx = n_blk * 4 + n_sub;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        if (mt * 8 < nc_w) {
          const int nc_tile = min(8, nc_w - mt * 8);
          __syncwarp();
          my_r[(t4 * 2 + 0) * 36 + gid] = g_acc[mt][0];
          my_r[(t4 * 2 + 1) * 36 + gid] = g_acc[mt][1];
          my_r[(t4 * 2 + 0) * 36 + gid + 8] = g_acc[mt][2];
          my_r[(t4 * 2 + 1) * 36 + gid + 8] = g_acc[mt][3];
          my_r[(t4 * 2 + 0) * 36 + 16 + gid] = u_acc[mt][0];
          my_r[(t4 * 2 + 1) * 36 + 16 + gid] = u_acc[mt][1];
          my_r[(t4 * 2 + 0) * 36 + 24 + gid] = u_acc[mt][2];
          my_r[(t4 * 2 + 1) * 36 + 24 + gid] = u_acc[mt][3];
          __syncwarp();

          for (int c_base2 = 0; c_base2 < nc_tile; c_base2 += 2) {
            const int c = c_base2 + c_sub;
            const bool live = c < nc_tile;
            const int ci = mw_base + mt * 8 + c;
            float y_val = 0.0f;
            if (live) {
              const float sc_t = s_tsc[ci];
              const float gv = my_r[c * 36 + col] * ggs * sc_t;
              const float uv = my_r[c * 36 + 16 + col] * ugs * sc_t;
              y_val = hc_silu(gv) * uv;
            }
            // 16-lane half-warp max reduction (all 32 lanes active for kFull).
            float bmax = fabsf(y_val);
            bmax = fmaxf(bmax, __shfl_xor_sync(kFull, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(kFull, bmax, 2));
            bmax = fmaxf(bmax, __shfl_xor_sync(kFull, bmax, 4));
            bmax = fmaxf(bmax, __shfl_xor_sync(kFull, bmax, 8));

            // Round block scale to 3-bit mantissa (exact match to ue4m3 under power-of-two tok_sc).
            const float raw_bs = fminf(bmax * (1.0f / 6.0f), 1e30f);
            float q_bs = 0.0f;
            if (raw_bs >= 1e-30f) {
              const uint32_t u32 = __float_as_uint(raw_bs);
              const uint32_t r32 = (u32 + 0x0007ffffu + ((u32 >> 20) & 1u)) & 0xfff00000u;
              q_bs = __uint_as_float(r32);
            }
            const float inv_b = (q_bs > 0.0f) ? __fdiv_rn(1.0f, q_bs) : 0.0f;

            const float y_q = y_val * inv_b;
            const float y_odd = __shfl_xor_sync(kFull, y_q, 1);
            const uint32_t byte_val = sm120_cvt_f32x2_e2m1x2(y_q, y_odd);
            const uint32_t b1 = __shfl_xor_sync(kFull, byte_val, 2);
            const uint32_t b2 = __shfl_xor_sync(kFull, byte_val, 4);
            const uint32_t b3 = __shfl_xor_sync(kFull, byte_val, 6);

            if (live) {
              if ((col & 7) == 0) {
                const uint32_t word = byte_val | (b1 << 8) | (b2 << 16) | (b3 << 24);
                inter_q4[static_cast<long long>(off + c0 + ci) * nq_row + b_idx * 2 + (col >> 3)] = word;
              }
              if (col == 0) {
                s_bscale[ci][b_idx] = f2bf(q_bs);
              }
            }
          }
        }
      }
    }
    __syncthreads();  // Ensure s_ep / s_bscale writes complete before next n_blk or final reduction.
  }

  // Final per-slot dynamic power-of-two global scale + packed ue4m3 block scale writeout.
  const int ci = tid >> 2;    // 0..63
  const int lane4 = tid & 3;  // 0..3
  const int nblocks = inter >> 4;
  const int n64 = inter >> 6;
  float max_bs = 0.0f;
  if (ci < nc) {
    for (int b = lane4; b < nblocks; b += 4) {
      max_bs = fmaxf(max_bs, bf2f(s_bscale[ci][b]));
    }
  }
  max_bs = fmaxf(max_bs, __shfl_xor_sync(kFull, max_bs, 1));
  max_bs = fmaxf(max_bs, __shfl_xor_sync(kFull, max_bs, 2));
  if (ci < nc) {
    const float raw_tok = fmaxf(max_bs * (1.0f / 340.0f), 1e-12f);
    const uint32_t tu = __float_as_uint(raw_tok);
    const float tok_sc = __uint_as_float((tu + 0x007fffffu) & 0x7f800000u);
    const float inv_tok = __fdiv_rn(1.0f, tok_sc);
    const long long row = static_cast<long long>(off + c0 + ci);
    if (lane4 == 0) inter_tok_sc[row] = tok_sc;
    for (int k64 = lane4; k64 < n64; k64 += 4) {
      const uint32_t s0 = f_to_ue4m3_scale(bf2f(s_bscale[ci][k64 * 4 + 0]) * inv_tok);
      const uint32_t s1 = f_to_ue4m3_scale(bf2f(s_bscale[ci][k64 * 4 + 1]) * inv_tok);
      const uint32_t s2 = f_to_ue4m3_scale(bf2f(s_bscale[ci][k64 * 4 + 2]) * inv_tok);
      const uint32_t s3 = f_to_ue4m3_scale(bf2f(s_bscale[ci][k64 * 4 + 3]) * inv_tok);
      inter_s4[row * n64 + k64] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  }
}

// Default high-occupancy parallel Stage-1 Gate+Up -> SwiGLU -> BF16 intermediate [P, inter]
// (coalesced BK=128 loads, parallel across inter/64 CTAs so all n_blk slices of a tile broadcast
// x_q4 from L2 simultaneously, followed by dynamic per-slot quant_bf16_to_nvfp4_kernel).
// Grid: dim3(inter / 64, max_tiles), Block: 256 (4 N-warps x 2 M-warps).
__global__ void __launch_bounds__(256, 2) moe_mxf4_stage1_kernel(
    const uint32_t* __restrict__ x_q4,   // [rows, hidden/8]
    const uint32_t* __restrict__ x_s4,   // [rows, hidden/64]
    const float* __restrict__ x_tok_sc,  // [rows]
    const int32_t* __restrict__ uniq, const int32_t* __restrict__ offsets, const int32_t* __restrict__ pair_slot,
    const MoeMxf4Tile* __restrict__ tiles, const int32_t* __restrict__ num_tiles, ExpertTable tb,
    uint16_t* __restrict__ inter_bf16,  // [P, inter] BF16
    int top_k, int hidden, int inter) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= *num_tiles) return;

  const MoeMxf4Tile tl = tiles[tile_idx];
  const int u = tl.u;
  const int c0 = tl.c0;
  const int e = uniq[u];
  const int off = offsets[u];
  const int end = offsets[u + 1];
  const int nc = min(kMoeMxf4TileM, end - off - c0);
  if (nc <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n_sub = wid >> 1;  // 0..3 (16 inter cols/warp)
  const int m_sub = wid & 1;   // 0..1 (32 tokens/warp)
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int n_blk = blockIdx.x;  // 0 .. inter/64 - 1
  const int n0 = n_blk * 64;

  if (e < 0 || e >= tb.num_experts) {
    for (int i = tid; i < nc * 64; i += 256) {
      const int ci = i >> 6, col64 = i & 63;
      inter_bf16[static_cast<long long>(off + c0 + ci) * inter + n0 + col64] = 0u;
    }
    return;
  }

  __shared__ int32_t s_toks[kMoeMxf4TileM];
  alignas(16) __shared__ uint32_t s_W[2][128][20];  // [0..63] = Gate, [64..127] = Up
  __shared__ uint32_t s_Ws[2][128][2];
  alignas(16) __shared__ uint32_t s_X[2][kMoeMxf4TileM][20];
  __shared__ uint32_t s_Xs[2][kMoeMxf4TileM][2];

  if (tid < kMoeMxf4TileM) {
    s_toks[tid] = (tid < nc) ? (pair_slot[off + c0 + tid] / top_k) : 0;
  }
  __syncthreads();

  const int num_k64 = hidden >> 6;
  const int num_k128 = (num_k64 + 1) >> 1;
  const long long w_row_u32 = hidden >> 3;
  const long long ws_row_u32 = hidden >> 6;
  const uint32_t* gw_q32 = reinterpret_cast<const uint32_t*>(tb.gate_w[e]);
  const uint32_t* gw_s32 = reinterpret_cast<const uint32_t*>(tb.gate_s[e]);
  const uint32_t* uw_q32 = reinterpret_cast<const uint32_t*>(tb.up_w[e]);
  const uint32_t* uw_s32 = reinterpret_cast<const uint32_t*>(tb.up_s[e]);

  const int cp_r64 = tid >> 2;
  const int cp_col4 = tid & 3;
  const int ws_row = tid >> 1;
  const int ws_k = tid & 1;
  const int xs_row = tid >> 1;
  const int xs_k = tid & 1;
  const bool cp_x_live = cp_r64 < nc;
  const bool xs_live = (tid < 2 * kMoeMxf4TileM) && (xs_row < nc);

  auto issue_tile = [&](int slot, int k64_base, uint32_t& pf_ws, uint32_t& pf_xs) {
    const bool has_hi = (k64_base + 1) < num_k64;
    const bool chunk_ok = (cp_col4 < 2) || has_hi;
    const long long k_u32 = static_cast<long long>(k64_base) * 8;

    if (chunk_ok) {
      const uint4* gw_src =
          reinterpret_cast<const uint4*>(gw_q32 + static_cast<long long>(n0 + cp_r64) * w_row_u32 + k_u32) + cp_col4;
      cp_async16(&reinterpret_cast<uint4*>(s_W[slot][cp_r64])[cp_col4], gw_src);

      const uint4* uw_src =
          reinterpret_cast<const uint4*>(uw_q32 + static_cast<long long>(n0 + cp_r64) * w_row_u32 + k_u32) + cp_col4;
      cp_async16(&reinterpret_cast<uint4*>(s_W[slot][64 + cp_r64])[cp_col4], uw_src);

      const uint4* x_src =
          reinterpret_cast<const uint4*>(x_q4 + static_cast<long long>(s_toks[cp_r64]) * w_row_u32 + k_u32) + cp_col4;
      cp_async16_or_zero(&reinterpret_cast<uint4*>(s_X[slot][cp_r64])[cp_col4], x_src, cp_x_live);
    }

    cp_async_commit();
    const uint32_t* sbase = (ws_row >= 64) ? uw_s32 : gw_s32;
    pf_ws = (ws_k == 0 || has_hi)
                ? __ldg(sbase + static_cast<long long>(n0 + (ws_row & 63)) * ws_row_u32 + k64_base + ws_k)
                : 0u;
    if (tid < 2 * kMoeMxf4TileM) {
      pf_xs = (xs_live && (xs_k == 0 || has_hi))
                  ? __ldg(x_s4 + static_cast<long long>(s_toks[xs_row]) * ws_row_u32 + k64_base + xs_k)
                  : 0u;
    }
  };

  uint32_t pf_ws = 0u, pf_xs = 0u;
  issue_tile(0, 0, pf_ws, pf_xs);

  float g_acc[4][4], u_acc[4][4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    g_acc[mt][0] = g_acc[mt][1] = g_acc[mt][2] = g_acc[mt][3] = 0.0f;
    u_acc[mt][0] = u_acc[mt][1] = u_acc[mt][2] = u_acc[mt][3] = 0.0f;
  }

  const int nw_base = n_sub * 16;
  const int mw_base = m_sub * 32;
  const int nc_w = max(0, min(32, nc - mw_base));

#pragma unroll 1
  for (int k128 = 0; k128 < num_k128; ++k128) {
    const int k64_base = k128 * 2;
    const int cur = k128 & 1;
    const bool has_hi = (k64_base + 1) < num_k64;
    cp_async_wait<0>();
    s_Ws[cur][ws_row][ws_k] = pf_ws;
    if (tid < 2 * kMoeMxf4TileM) s_Xs[cur][xs_row][xs_k] = pf_xs;
    __syncthreads();

    if (k128 + 1 < num_k128) {
      issue_tile(cur ^ 1, k64_base + 2, pf_ws, pf_xs);
    }

    if (nc_w > 0) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 1 && !has_hi) break;
        const int koff = kk * 8;
        const int g0 = nw_base + gid, g1 = g0 + 8;
        const uint32_t ga0 = s_W[cur][g0][koff + t4], ga1 = s_W[cur][g1][koff + t4];
        const uint32_t ga2 = s_W[cur][g0][koff + 4 + t4], ga3 = s_W[cur][g1][koff + 4 + t4];
        const uint32_t gsa = (t4 == 0) ? s_Ws[cur][g0][kk] : ((t4 == 1) ? s_Ws[cur][g1][kk] : 0u);

        const int u0 = 64 + g0, u1 = 64 + g1;
        const uint32_t ua0 = s_W[cur][u0][koff + t4], ua1 = s_W[cur][u1][koff + t4];
        const uint32_t ua2 = s_W[cur][u0][koff + 4 + t4], ua3 = s_W[cur][u1][koff + 4 + t4];
        const uint32_t usa = (t4 == 0) ? s_Ws[cur][u0][kk] : ((t4 == 1) ? s_Ws[cur][u1][kk] : 0u);

#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          if (mt == 0 || mt * 8 < nc_w) {
            const int mr = mw_base + mt * 8 + gid;
            const uint32_t b0 = (mr < nc) ? s_X[cur][mr][koff + t4] : 0u;
            const uint32_t b1 = (mr < nc) ? s_X[cur][mr][koff + 4 + t4] : 0u;
            const uint32_t sb = (t4 == 0 && mr < nc) ? s_Xs[cur][mr][kk] : 0u;
            sm120_mma_mxf4_m16n8k64(g_acc[mt][0], g_acc[mt][1], g_acc[mt][2], g_acc[mt][3], ga0, ga1, ga2, ga3, b0, b1,
                                    gsa, sb);
            sm120_mma_mxf4_m16n8k64(u_acc[mt][0], u_acc[mt][1], u_acc[mt][2], u_acc[mt][3], ua0, ua1, ua2, ua3, b0, b1,
                                    usa, sb);
          }
        }
      }
    }
  }
  __syncthreads();

  // Reuse s_W (20,480 B) as s_ep[8][8][36] (9,216 B) and s_X (10,240 B) as s_tsc.
  float* s_ep = reinterpret_cast<float*>(&s_W[0][0][0]);
  float* s_tsc = reinterpret_cast<float*>(&s_X[0][0][0]);
  if (tid < nc) s_tsc[tid] = x_tok_sc[s_toks[tid]];
  __syncthreads();

  if (nc_w > 0) {
    const float ggs = tb.gate_gs[e];
    const float ugs = tb.up_gs[e];
    float* my_r = s_ep + wid * (8 * 36);
    const int c_sub = lane >> 4;  // 0..1
    const int col = lane & 15;    // 0..15

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      if (mt * 8 < nc_w) {
        const int nc_tile = min(8, nc_w - mt * 8);
        __syncwarp();
        my_r[(t4 * 2 + 0) * 36 + gid] = g_acc[mt][0];
        my_r[(t4 * 2 + 1) * 36 + gid] = g_acc[mt][1];
        my_r[(t4 * 2 + 0) * 36 + gid + 8] = g_acc[mt][2];
        my_r[(t4 * 2 + 1) * 36 + gid + 8] = g_acc[mt][3];
        my_r[(t4 * 2 + 0) * 36 + 16 + gid] = u_acc[mt][0];
        my_r[(t4 * 2 + 1) * 36 + 16 + gid] = u_acc[mt][1];
        my_r[(t4 * 2 + 0) * 36 + 24 + gid] = u_acc[mt][2];
        my_r[(t4 * 2 + 1) * 36 + 24 + gid] = u_acc[mt][3];
        __syncwarp();

        for (int c_base2 = 0; c_base2 < nc_tile; c_base2 += 2) {
          const int c = c_base2 + c_sub;
          if (c < nc_tile) {
            const int ci = mw_base + mt * 8 + c;
            const float sc_t = s_tsc[ci];
            const float gv = my_r[c * 36 + col] * ggs * sc_t;
            const float uv = my_r[c * 36 + 16 + col] * ugs * sc_t;
            const float y = hc_silu(gv) * uv;
            const long long row = static_cast<long long>(off + c0 + ci);
            inter_bf16[row * inter + n0 + n_sub * 16 + col] = f2bf(y);
          }
        }
      }
    }
  }
}

// Stage-2 Down GEMM (BK=128 coalesced 64B weight/activation loads + 8B scale loads) +
// SMEM-staged 128-wide coalesced FP32 weighted atomic accumulate into L2-hot y_acc [rows, hidden].
// Grid: dim3((hidden + 127) / 128, max_tiles), Block: 256 (4 N-warps x 2 M-warps).
__global__ void __launch_bounds__(256, 2) moe_mxf4_stage2_kernel(
    const uint32_t* __restrict__ inter_q4,   // [P, inter/8]
    const uint32_t* __restrict__ inter_s4,   // [P, inter/64]
    const float* __restrict__ inter_tok_sc,  // [P] per-grouped-slot dynamic global scale
    const uint16_t* __restrict__ weights,    // [rows, top_k] BF16
    const int32_t* __restrict__ uniq, const int32_t* __restrict__ offsets, const int32_t* __restrict__ pair_slot,
    const MoeMxf4Tile* __restrict__ tiles, const int32_t* __restrict__ num_tiles, ExpertTable tb,
    float* __restrict__ y_acc,  // [rows, hidden] FP32
    int top_k, int hidden, int inter) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= *num_tiles) return;

  const MoeMxf4Tile tl = tiles[tile_idx];
  const int u = tl.u;
  const int c0 = tl.c0;
  const int e = uniq[u];
  if (e < 0 || e >= tb.num_experts) return;

  const int off = offsets[u];
  const int end = offsets[u + 1];
  const int nc = min(kMoeMxf4TileM, end - off - c0);
  if (nc <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n_sub = wid >> 1;  // 0..3 (32 hidden cols/warp)
  const int m_sub = wid & 1;   // 0..1 (32 slots/warp)
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int h0 = blockIdx.x * kGemmBN;

  const int num_k64 = inter >> 6;
  const int num_k128 = (num_k64 + 1) >> 1;
  const long long w_row_u32 = inter >> 3;
  const long long ws_row_u32 = inter >> 6;
  const uint32_t* dw_q32 = reinterpret_cast<const uint32_t*>(tb.down_w[e]);
  const uint32_t* dw_s32 = reinterpret_cast<const uint32_t*>(tb.down_s[e]);

  alignas(16) __shared__ uint32_t s_W[2][kGemmBN][20];
  __shared__ uint32_t s_Ws[2][kGemmBN][2];
  alignas(16) __shared__ uint32_t s_X[2][kMoeMxf4TileM][20];
  __shared__ uint32_t s_Xs[2][kMoeMxf4TileM][2];

  const int cp_r64 = tid >> 2;
  const int cp_col4 = tid & 3;
  const int ws_row = tid >> 1;
  const int ws_k = tid & 1;
  const int xs_row = tid >> 1;
  const int xs_k = tid & 1;
  const bool w0_live = (h0 + cp_r64) < hidden;
  const bool w1_live = (h0 + 64 + cp_r64) < hidden;
  const bool x_live = cp_r64 < nc;
  const bool ws_live = (h0 + ws_row) < hidden;
  const bool xs_live = (tid < 2 * kMoeMxf4TileM) && (xs_row < nc);
  const long long row_base = static_cast<long long>(off + c0);

  auto issue_tile = [&](int slot, int k64_base, uint32_t& pf_ws, uint32_t& pf_xs) {
    const bool has_hi = (k64_base + 1) < num_k64;
    const bool chunk_ok = (cp_col4 < 2) || has_hi;
    const long long k_u32 = static_cast<long long>(k64_base) * 8;

    if (chunk_ok) {
      const uint4* w0_src =
          reinterpret_cast<const uint4*>(dw_q32 + static_cast<long long>(h0 + cp_r64) * w_row_u32 + k_u32) + cp_col4;
      cp_async16_or_zero(&reinterpret_cast<uint4*>(s_W[slot][cp_r64])[cp_col4], w0_src, w0_live);

      const uint4* w1_src =
          reinterpret_cast<const uint4*>(dw_q32 + static_cast<long long>(h0 + 64 + cp_r64) * w_row_u32 + k_u32) + cp_col4;
      cp_async16_or_zero(&reinterpret_cast<uint4*>(s_W[slot][64 + cp_r64])[cp_col4], w1_src, w1_live);

      const uint4* x_src =
          reinterpret_cast<const uint4*>(inter_q4 + (row_base + cp_r64) * w_row_u32 + k_u32) + cp_col4;
      cp_async16_or_zero(&reinterpret_cast<uint4*>(s_X[slot][cp_r64])[cp_col4], x_src, x_live);
    }

    cp_async_commit();
    pf_ws = (ws_live && (ws_k == 0 || has_hi))
                ? __ldg(dw_s32 + static_cast<long long>(h0 + ws_row) * ws_row_u32 + k64_base + ws_k)
                : 0u;
    if (tid < 2 * kMoeMxf4TileM) {
      pf_xs = (xs_live && (xs_k == 0 || has_hi))
                  ? __ldg(inter_s4 + (row_base + xs_row) * ws_row_u32 + k64_base + xs_k)
                  : 0u;
    }
  };

  uint32_t pf_ws = 0u, pf_xs = 0u;
  issue_tile(0, 0, pf_ws, pf_xs);

  float acc[2][4][4];
#pragma unroll
  for (int ni = 0; ni < 2; ++ni)
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

  const int nw_base = n_sub * 32;
  const int mw_base = m_sub * 32;
  const int nc_w = max(0, min(32, nc - mw_base));

#pragma unroll 1
  for (int k128 = 0; k128 < num_k128; ++k128) {
    const int k64_base = k128 * 2;
    const int cur = k128 & 1;
    const bool has_hi = (k64_base + 1) < num_k64;
    cp_async_wait<0>();
    s_Ws[cur][ws_row][ws_k] = pf_ws;
    if (tid < 2 * kMoeMxf4TileM) s_Xs[cur][xs_row][xs_k] = pf_xs;
    __syncthreads();

    if (k128 + 1 < num_k128) {
      issue_tile(cur ^ 1, k64_base + 2, pf_ws, pf_xs);
    }

    if (nc_w > 0) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 1 && !has_hi) break;
        const int koff = kk * 8;
        uint32_t b0[4], b1[4], sb[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int mr = mw_base + mi * 8 + gid;
          b0[mi] = (mr < nc) ? s_X[cur][mr][koff + t4] : 0u;
          b1[mi] = (mr < nc) ? s_X[cur][mr][koff + 4 + t4] : 0u;
          sb[mi] = (t4 == 0 && mr < nc) ? s_Xs[cur][mr][kk] : 0u;
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          const int r0 = nw_base + ni * 16 + gid;
          const int r1 = r0 + 8;
          const uint32_t a0 = s_W[cur][r0][koff + t4], a1 = s_W[cur][r1][koff + t4];
          const uint32_t a2 = s_W[cur][r0][koff + 4 + t4], a3 = s_W[cur][r1][koff + 4 + t4];
          const uint32_t sa = (t4 == 0) ? s_Ws[cur][r0][kk] : ((t4 == 1) ? s_Ws[cur][r1][kk] : 0u);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi == 0 || mi * 8 < nc_w) {
              sm120_mma_mxf4_m16n8k64(acc[ni][mi][0], acc[ni][mi][1], acc[ni][mi][2], acc[ni][mi][3], a0, a1, a2, a3,
                                      b0[mi], b1[mi], sa, sb[mi]);
            }
          }
        }
      }
    }
  }

  __syncthreads();
  int32_t* s_tok = reinterpret_cast<int32_t*>(&s_X[0][0][0]);
  float* s_wt = reinterpret_cast<float*>(s_tok + kMoeMxf4TileM);
  const float dgs = tb.down_gs[e];
  if (tid < nc) {
    const int slot = pair_slot[off + c0 + tid];
    s_tok[tid] = slot / top_k;
    s_wt[tid] = dgs * inter_tok_sc[off + c0 + tid] * bf2f(weights[slot]);
  }
  __syncthreads();

  // Stage 32 slots x 128 cols in s_W (16,384 B <= 20,480 B) in up to 2 passes so every warp
  // issues 128-byte cache-line coalesced atomicAdd across contiguous hidden columns!
  float* s_out = reinterpret_cast<float*>(&s_W[0][0][0]);
  const int col = tid & 127;
  const int r_step = tid >> 7;  // 0..1
  const int h_col = h0 + col;

#pragma unroll
  for (int half_m = 0; half_m < 2; ++half_m) {
    const int m_base = half_m * 32;
    const int m_cnt = min(32, nc - m_base);
    if (m_cnt <= 0) break;

    if (m_sub == half_m) {
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int n_lo = nw_base + ni * 16 + gid;
        const int n_hi = n_lo + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi * 8 >= m_cnt) break;
          const int m_l0 = mi * 8 + t4 * 2;
          const int m_l1 = m_l0 + 1;
          if (m_l0 < m_cnt) {
            const float w0 = s_wt[m_base + m_l0];
            s_out[m_l0 * kGemmBN + n_lo] = acc[ni][mi][0] * w0;
            s_out[m_l0 * kGemmBN + n_hi] = acc[ni][mi][2] * w0;
          }
          if (m_l1 < m_cnt) {
            const float w1 = s_wt[m_base + m_l1];
            s_out[m_l1 * kGemmBN + n_lo] = acc[ni][mi][1] * w1;
            s_out[m_l1 * kGemmBN + n_hi] = acc[ni][mi][3] * w1;
          }
        }
      }
    }
    __syncthreads();

    if (h_col < hidden) {
      for (int r = r_step; r < m_cnt; r += 2) {
        atomicAdd(y_acc + static_cast<long long>(s_tok[m_base + r]) * hidden + h_col, s_out[r * kGemmBN + col]);
      }
    }
    if (half_m == 0 && nc > 32) __syncthreads();
  }
}

__global__ void __launch_bounds__(256) moe_mxf4_act_kernel(const uint16_t* __restrict__ gate,
                                                           const uint16_t* __restrict__ up,
                                                           uint16_t* __restrict__ out, long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= count) return;
  out[i] = f2bf(__fmul_rn(rbf(hc_silu(bf2f(gate[i]))), bf2f(up[i])));
}

__global__ void __launch_bounds__(256) moe_mxf4_finalize_kernel(const float* __restrict__ y_acc,
                                                                const uint16_t* __restrict__ shared,
                                                                const uint16_t* __restrict__ sgate,
                                                                uint16_t* __restrict__ out, int hidden) {
  const int r = blockIdx.y;
  const long long row_off = static_cast<long long>(r) * hidden;
  const float g = shared ? rbf(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-bf2f(sgate[r]))))) : 0.0f;

  // Vectorized 4-element path when hidden % 4 == 0 and pointers are naturally aligned.
  if ((hidden & 3) == 0 && aligned_to(y_acc + row_off, 16) && aligned_to(out + row_off, 8) &&
      (!shared || aligned_to(shared + row_off, 8))) {
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    if (d4 >= (hidden >> 2)) return;
    const float4 yv = reinterpret_cast<const float4*>(y_acc + row_off)[d4];
    float v[4] = {yv.x, yv.y, yv.z, yv.w};
    if (shared) {
      const uint2 sv = reinterpret_cast<const uint2*>(shared + row_off)[d4];
      const uint16_t sb[4] = {static_cast<uint16_t>(sv.x & 0xffffu), static_cast<uint16_t>(sv.x >> 16),
                              static_cast<uint16_t>(sv.y & 0xffffu), static_cast<uint16_t>(sv.y >> 16)};
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = __fadd_rn(rbf(v[i]), rbf(__fmul_rn(bf2f(sb[i]), g)));
    }
    uint2 ov;
    ov.x = static_cast<uint32_t>(f2bf(v[0])) | (static_cast<uint32_t>(f2bf(v[1])) << 16);
    ov.y = static_cast<uint32_t>(f2bf(v[2])) | (static_cast<uint32_t>(f2bf(v[3])) << 16);
    reinterpret_cast<uint2*>(out + row_off)[d4] = ov;
    return;
  }

  const int d = blockIdx.x * 256 + threadIdx.x;
  if (d >= hidden) return;
  const long long idx = row_off + d;
  float v = y_acc[idx];
  if (shared) {
    v = __fadd_rn(rbf(v), rbf(__fmul_rn(bf2f(shared[idx]), g)));
  }
  out[idx] = f2bf(v);
}

// =============================================================================================
// 1D. Fast Row-Parallel Prefill Linear for Tiny Output Width (n <= 32, rows >= 32)
//     Supports BF16, W8A16, MXFP8 (K % 32 == 0), and NVFP4 (K % 16 == 0).
//     Each CTA processes 8 * R_PER_WARP rows, cooperatively caching K=128 tiles of W in SMEM
//     (zero bank conflicts on float4 s_W[N_CAP][32]) with 100% coalesced X loads and Y stores.
// =============================================================================================
template <int FMT, int N_CAP, int R_PER_WARP>
__global__ void __launch_bounds__(256, 2) prefill_tiny_linear_kernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const float* __restrict__ row_scale, float global_scale, uint16_t* __restrict__ y, float* __restrict__ y_f32,
    int rows, int N, int K) {
  __shared__ float4 s_W[N_CAP][32];  // 32 * 4 = 128 floats per output column (zero bank conflicts!)

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int r_base = blockIdx.x * (8 * R_PER_WARP) + wid * R_PER_WARP;

  const long long wrow = weight_row_bytes(FMT, K);
  const long long srow = scale_row_bytes(FMT, K);

  float acc[R_PER_WARP][N_CAP];
#pragma unroll
  for (int rm = 0; rm < R_PER_WARP; ++rm)
#pragma unroll
    for (int j = 0; j < N_CAP; ++j) acc[rm][j] = 0.0f;

  const uint16_t* xr[R_PER_WARP];
  bool xvec[R_PER_WARP];
#pragma unroll
  for (int rm = 0; rm < R_PER_WARP; ++rm) {
    const int rr = r_base + rm;
    xr[rm] = (rr < rows) ? (x + static_cast<long long>(rr) * K) : nullptr;
    xvec[rm] = (xr[rm] != nullptr) && aligned_to(xr[rm], 8);
  }

  for (int k0 = 0; k0 < K; k0 += 128) {
    // Cooperatively dequantize W[0..N-1, k0..k0+127] into s_W[j][0..31].
    const int total_g4 = N * 32;
    for (int idx = tid; idx < total_g4; idx += 256) {
      const int j = idx >> 5;
      const int g4 = idx & 31;
      const int k = k0 + g4 * 4;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (k < K) {
        if constexpr (FMT == kBF16) {
          const uint16_t* wp = reinterpret_cast<const uint16_t*>(w + static_cast<long long>(j) * wrow) + k;
          if (k + 4 <= K && aligned_to(wp, 8)) {
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(wp));
            v.x = __uint_as_float(u.x << 16);
            v.y = __uint_as_float(u.x & 0xffff0000u);
            v.z = __uint_as_float(u.y << 16);
            v.w = __uint_as_float(u.y & 0xffff0000u);
          } else {
            v.x = bf2f(__ldg(wp));
            if (k + 1 < K) v.y = bf2f(__ldg(wp + 1));
            if (k + 2 < K) v.z = bf2f(__ldg(wp + 2));
            if (k + 3 < K) v.w = bf2f(__ldg(wp + 3));
          }
        } else if constexpr (FMT == kW8A16) {
          const int8_t* wp = reinterpret_cast<const int8_t*>(w + static_cast<long long>(j) * wrow) + k;
          if (k + 4 <= K && aligned_to(wp, 4)) {
            const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(wp));
            v.x = static_cast<float>(static_cast<int8_t>(u & 0xffu));
            v.y = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xffu));
            v.z = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xffu));
            v.w = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xffu));
          } else {
            v.x = static_cast<float>(__ldg(wp));
            if (k + 1 < K) v.y = static_cast<float>(__ldg(wp + 1));
            if (k + 2 < K) v.z = static_cast<float>(__ldg(wp + 2));
            if (k + 3 < K) v.w = static_cast<float>(__ldg(wp + 3));
          }
        } else if constexpr (FMT == kMXFP8) {
          // K % 32 == 0 -> all 4 elements are in-bounds and share one UE8M0 block scale.
          const uint8_t* wp = w + static_cast<long long>(j) * wrow + k;
          uint32_t u;
          if (aligned_to(wp, 4)) {
            u = __ldg(reinterpret_cast<const uint32_t*>(wp));
          } else {
            u = static_cast<uint32_t>(__ldg(wp)) | (static_cast<uint32_t>(__ldg(wp + 1)) << 8) |
                (static_cast<uint32_t>(__ldg(wp + 2)) << 16) | (static_cast<uint32_t>(__ldg(wp + 3)) << 24);
          }
          const float sc = ue8m0_to_f(__ldg(s + static_cast<long long>(j) * srow + (k >> 5)));
          const float2 p0 = e4m3x2_to_f2(u);
          const float2 p1 = e4m3x2_to_f2(u >> 16);
          v.x = __fmul_rn(p0.x, sc);
          v.y = __fmul_rn(p0.y, sc);
          v.z = __fmul_rn(p1.x, sc);
          v.w = __fmul_rn(p1.y, sc);
        } else {
          // kNVFP4: K % 16 == 0 -> all 4 elements are in-bounds and share one E4M3 block scale.
          const uint8_t* wp = w + static_cast<long long>(j) * wrow + (k >> 1);
          const uint32_t b0 = __ldg(wp);
          const uint32_t b1 = __ldg(wp + 1);
          const float hs = __fmul_rn(e4m3_to_f_fast(__ldg(s + static_cast<long long>(j) * srow + (k >> 4))), 0.5f);
          v.x = __fmul_rn(fp4_to_f2x(b0 & 15u), hs);
          v.y = __fmul_rn(fp4_to_f2x(b0 >> 4), hs);
          v.z = __fmul_rn(fp4_to_f2x(b1 & 15u), hs);
          v.w = __fmul_rn(fp4_to_f2x(b1 >> 4), hs);
        }
      }
      s_W[j][g4] = v;
    }
    __syncthreads();

    const int kx = k0 + lane * 4;
    float4 xv[R_PER_WARP];
#pragma unroll
    for (int rm = 0; rm < R_PER_WARP; ++rm) {
      xv[rm] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (xr[rm] != nullptr && kx < K) {
        if (xvec[rm] && kx + 4 <= K) {
          const uint2 u = __ldg(reinterpret_cast<const uint2*>(xr[rm] + kx));
          xv[rm].x = __uint_as_float(u.x << 16);
          xv[rm].y = __uint_as_float(u.x & 0xffff0000u);
          xv[rm].z = __uint_as_float(u.y << 16);
          xv[rm].w = __uint_as_float(u.y & 0xffff0000u);
        } else {
          xv[rm].x = bf2f(__ldg(xr[rm] + kx));
          if (kx + 1 < K) xv[rm].y = bf2f(__ldg(xr[rm] + kx + 1));
          if (kx + 2 < K) xv[rm].z = bf2f(__ldg(xr[rm] + kx + 2));
          if (kx + 3 < K) xv[rm].w = bf2f(__ldg(xr[rm] + kx + 3));
        }
      }
    }

#pragma unroll
    for (int j = 0; j < N_CAP; ++j) {
      if (j < N) {
        const float4 wv = s_W[j][lane];
#pragma unroll
        for (int rm = 0; rm < R_PER_WARP; ++rm) {
          acc[rm][j] = __fmaf_rn(xv[rm].x, wv.x, acc[rm][j]);
          acc[rm][j] = __fmaf_rn(xv[rm].y, wv.y, acc[rm][j]);
          acc[rm][j] = __fmaf_rn(xv[rm].z, wv.z, acc[rm][j]);
          acc[rm][j] = __fmaf_rn(xv[rm].w, wv.w, acc[rm][j]);
        }
      }
    }
    __syncthreads();
  }

  float rs_lane = 1.0f;
  if constexpr (FMT == kW8A16) {
    if (lane < N) rs_lane = __ldg(row_scale + lane);
  }

#pragma unroll
  for (int rm = 0; rm < R_PER_WARP; ++rm) {
    float my_out = 0.0f;
#pragma unroll
    for (int j = 0; j < N_CAP; ++j) {
      if (j < N) {
        const float s_val = warp_sum(acc[rm][j]);
        if (lane == j) my_out = s_val;
      }
    }
    const int rr = r_base + rm;
    if (rr < rows && lane < N) {
      if constexpr (FMT == kNVFP4) {
        my_out = __fmul_rn(my_out, global_scale);
      } else if constexpr (FMT == kW8A16) {
        my_out = __fmul_rn(my_out, rs_lane);
      }
      const long long at = static_cast<long long>(rr) * N + lane;
      if (y) y[at] = f2bf(my_out);
      if (y_f32) y_f32[at] = my_out;
    }
  }
}

template <int FMT>
int launch_tiny_fmt(const Weight& w, const uint16_t* x, uint16_t* y, float* y_f32, int rows, int n, int k,
                    Stream stream) {
  const auto* w_u8 = static_cast<const uint8_t*>(w.weight);
  const bool r2 = (rows >= 512);
  if (n <= 4) {
    if (r2) {
      prefill_tiny_linear_kernel<FMT, 4, 2><<<blocks_for(rows, 16), 256, 0, stream>>>(
          x, w_u8, w.scale, w.row_scale, w.global_scale, y, y_f32, rows, n, k);
    } else {
      prefill_tiny_linear_kernel<FMT, 4, 1><<<blocks_for(rows, 8), 256, 0, stream>>>(
          x, w_u8, w.scale, w.row_scale, w.global_scale, y, y_f32, rows, n, k);
    }
  } else if (n <= 16) {
    if (r2) {
      prefill_tiny_linear_kernel<FMT, 16, 2><<<blocks_for(rows, 16), 256, 0, stream>>>(
          x, w_u8, w.scale, w.row_scale, w.global_scale, y, y_f32, rows, n, k);
    } else {
      prefill_tiny_linear_kernel<FMT, 16, 1><<<blocks_for(rows, 8), 256, 0, stream>>>(
          x, w_u8, w.scale, w.row_scale, w.global_scale, y, y_f32, rows, n, k);
    }
  } else {
    if (r2) {
      prefill_tiny_linear_kernel<FMT, 32, 2><<<blocks_for(rows, 16), 256, 0, stream>>>(
          x, w_u8, w.scale, w.row_scale, w.global_scale, y, y_f32, rows, n, k);
    } else {
      prefill_tiny_linear_kernel<FMT, 32, 1><<<blocks_for(rows, 8), 256, 0, stream>>>(
          x, w_u8, w.scale, w.row_scale, w.global_scale, y, y_f32, rows, n, k);
    }
  }
  return last_error();
}

struct GemmMxf4Ws {
  uint32_t* x_q4;
  uint32_t* x_s4;
  float* x_tok_sc;
};

GemmMxf4Ws gemm_mxf4_carve(void* base, size_t* bytes, int rows, int K) {
  Carver cv{static_cast<char*>(base)};
  GemmMxf4Ws w;
  w.x_q4 = cv.take<uint32_t>(static_cast<size_t>(rows) * (K / 8));
  w.x_s4 = cv.take<uint32_t>(static_cast<size_t>(rows) * (K / 64));
  w.x_tok_sc = cv.take<float>(static_cast<size_t>(rows));
  if (bytes) *bytes = cv.off;
  return w;
}

struct MoeMxf4Ws {
  uint32_t* x_q4;
  uint32_t* x_s4;
  float* x_tok_sc;
  int32_t* uniq;
  int32_t* offsets;
  int32_t* pair_slot;
  MoeMxf4Tile* tiles;
  int32_t* num_unique;
  int32_t* num_tiles;
  uint16_t* inter_bf16;
  uint32_t* inter_q4;
  uint32_t* inter_s4;
  float* inter_tok_sc;
  float* y_acc;
  uint16_t* sg;
  uint16_t* su;
  uint16_t* sa;
  uint16_t* so;
  uint16_t* sgate;
  void* sh_gemm_ws;
};

inline int moe_max_tiles(int P, int E) { return std::min(P, E + 1) + (P / kMoeMxf4TileM) + 1; }

MoeMxf4Ws moe_mxf4_carve(void* base, size_t* bytes, int rows, int hidden, int inter, int shared_inter, int top_k,
                         int num_experts) {
  Carver cv{static_cast<char*>(base)};
  MoeMxf4Ws w;
  const size_t P = static_cast<size_t>(rows) * top_k;
  const size_t mt = static_cast<size_t>(moe_max_tiles(static_cast<int>(P), num_experts));
  const size_t qh = static_cast<size_t>((hidden + 7) / 8);
  const size_t sh = static_cast<size_t>((hidden + 63) / 64);
  const size_t qi = static_cast<size_t>((inter + 7) / 8);
  const size_t si = static_cast<size_t>((inter + 63) / 64);
  w.x_q4 = cv.take<uint32_t>(static_cast<size_t>(rows) * qh);
  w.x_s4 = cv.take<uint32_t>(static_cast<size_t>(rows) * sh);
  w.x_tok_sc = cv.take<float>(static_cast<size_t>(rows));
  w.uniq = cv.take<int32_t>(P + 1);
  w.offsets = cv.take<int32_t>(P + 2);
  w.pair_slot = cv.take<int32_t>(P);
  w.tiles = cv.take<MoeMxf4Tile>(mt);
  w.num_unique = cv.take<int32_t>(1);
  w.num_tiles = cv.take<int32_t>(1);
  // Always allocate inter_bf16 for the default parallel BK=128 Stage-1 path (already dominated by
  // moe_workspace_bytes in moe_prefill_mxf4_workspace_bytes).
  w.inter_bf16 = cv.take<uint16_t>(P * static_cast<size_t>(inter));
  w.inter_q4 = cv.take<uint32_t>(P * qi);
  w.inter_s4 = cv.take<uint32_t>(P * si);
  w.inter_tok_sc = cv.take<float>(P);
  w.y_acc = cv.take<float>(static_cast<size_t>(rows) * hidden);
  w.sg = cv.take<uint16_t>(static_cast<size_t>(rows) * shared_inter);
  w.su = cv.take<uint16_t>(static_cast<size_t>(rows) * shared_inter);
  w.sa = cv.take<uint16_t>(static_cast<size_t>(rows) * shared_inter);
  w.so = cv.take<uint16_t>(static_cast<size_t>(rows) * hidden);
  w.sgate = cv.take<uint16_t>(static_cast<size_t>(rows));
  const size_t sh_ws_b = gemm_nvfp4_mxf4_workspace_bytes(rows, std::max(hidden, shared_inter));
  w.sh_gemm_ws = cv.take<char>(sh_ws_b);
  if (bytes) *bytes = cv.off;
  return w;
}

// Cached L2-adaptive GDN macro-wave chunk count per device (safe during CUDA Graph capture).
//   8 chunks  (512 tok/wave,  ~21 MiB ws) -> GB10 (24 MiB L2)
//   16 chunks (1024 tok/wave, ~42 MiB ws) -> 48-79 MiB L2 GPUs
//   32 chunks (2048 tok/wave, ~84 MiB ws) -> RTX PRO 6000 (128 MiB L2, 1024 CTAs saturating 188 SMs)
inline int device_gdn_macro_chunks() {
  static int cache[64] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 8;
  if (dev >= 64) {
    int l2 = 0;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) return 8;
    return bf::auto_gdn_macro_chunks(l2);
  }
  if (cache[dev] == 0) {
    int l2 = 0;
    const int mc = (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess)
                       ? bf::auto_gdn_macro_chunks(l2)
                       : 8;
    cache[dev] = mc;
  }
  return cache[dev];
}

// =============================================================================================
// 2. Tensor-Core Chunk-64 WY GDN Prefill (FP16 MMA with dynamic per-row FP32 scaling)
// =============================================================================================
constexpr int kGdnDK = 128;
constexpr int kGdnDV = 128;
constexpr int kGdnTaps = 4;
constexpr int kGdnC = 64;

// Exact stable e^-|x| forms matching qwen4_layers.cu:242-250.
__device__ __forceinline__ float gdn_tc_sigmoid(float x) {
  const float e = expf(-fabsf(x));
  return __fdiv_rn(x < 0.0f ? e : 1.0f, __fadd_rn(1.0f, e));
}
__device__ __forceinline__ float gdn_tc_silu(float x) {
  const float e = expf(-fabsf(x));
  return __fdiv_rn(x < 0.0f ? __fmul_rn(x, e) : x, __fadd_rn(1.0f, e));
}
__device__ __forceinline__ float gdn_tc_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

struct GdnTcWs {
  __half* W_f16;   // [cb][C][DK]
  float* W_sc;     // [cb][C]
  float* U_f32;    // [cb][C][DV]
  __half* P_f16;   // [cb][C][C]
  float* P_sc;     // [cb][C]
  __half* Q_f16;   // [kb][C][DK]
  float* Q_sc;     // [kb][C]
  __half* Ke_f16;  // [cb][DK][C]
  float* Ke_sc;    // [cb][DK]
  float* eg;       // [cb][C]
  float* eL;       // [cb]
  float* o;        // [macro_rows, NV, DV]
};

GdnTcWs gdn_tc_carve(void* base, size_t* bytes, int rows, int NK, int NV, int macro_chunks) {
  Carver cv{static_cast<char*>(base)};
  const int nc_all = (rows + kGdnC - 1) / kGdnC;
  const size_t nc = static_cast<size_t>(std::min(nc_all, macro_chunks));
  const size_t mr = static_cast<size_t>(std::min(rows, macro_chunks * kGdnC));
  const size_t vb = nc * NV;
  const size_t kb = nc * NK;
  GdnTcWs w;
  w.W_f16 = cv.take<__half>(vb * kGdnC * kGdnDK);
  w.W_sc = cv.take<float>(vb * kGdnC);
  w.U_f32 = cv.take<float>(vb * kGdnC * kGdnDV);
  w.P_f16 = cv.take<__half>(vb * kGdnC * kGdnC);
  w.P_sc = cv.take<float>(vb * kGdnC);
  w.Q_f16 = cv.take<__half>(kb * kGdnC * kGdnDK);
  w.Q_sc = cv.take<float>(kb * kGdnC);
  w.Ke_f16 = cv.take<__half>(vb * kGdnDK * kGdnC);
  w.Ke_sc = cv.take<float>(vb * kGdnDK);
  w.eg = cv.take<float>(vb * kGdnC);
  w.eL = cv.take<float>(vb);
  w.o = cv.take<float>(mr * NV * kGdnDV);
  if (bytes) *bytes = cv.off;
  return w;
}

struct GdnTcArgs {
  const uint16_t* qkv;
  const uint16_t* b;
  const uint16_t* a;
  const uint16_t* cs;
  const void* cw;
  const float* a_log;
  const float* dt_bias;
  int rows, NK, NV, flags;
};

// Dynamic SMEM for gdn_tc_chunk_kernel:
//   s_buf[32,768 B]: K_f16[64][128] + Q_f16[64][128], later reused as P_f32[64][64] and W_f32[64][128]
//   s_A[64][65] float: 16,640 B
//   s_vec[6][64] float: 1,536 B (G, bet, eg, e_end, K_sc, Q_sc)
constexpr size_t kGdnTcChunkSmem = 32768 + sizeof(float) * (kGdnC * (kGdnC + 1) + 6 * kGdnC);

// Helper: conv1d + SiLU (+ optional L2 norm) for 8 consecutive rows owned by one warp, writing
// dynamically row-scaled FP16 into dst_f16[64][128] and row scale into dst_sc[64].
template <bool kNorm>
__device__ __forceinline__ void gdn_tc_conv_to_f16(const GdnTcArgs& ar, __half* dst_f16, float* dst_sc, int chan0,
                                                   int t0, int r0, int cc, int C, bool scale_q) {
  const int lane = threadIdx.x & 31;
  const int ch = chan0 + lane * 4;
  float w[4][kGdnTaps];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int tap = 0; tap < kGdnTaps; ++tap)
      w[i][tap] = (ar.flags & 1) ? static_cast<const float*>(ar.cw)[(ch + i) * kGdnTaps + tap]
                                 : bf2f(static_cast<const uint16_t*>(ar.cw)[(ch + i) * kGdnTaps + tap]);

  constexpr int kNR = 8;
  float in[kNR + kGdnTaps - 1][4];
#pragma unroll
  for (int j = 0; j < kNR + kGdnTaps - 1; ++j) {
    const int at = t0 + r0 + j;
    const bool live = (r0 + j - (kGdnTaps - 1)) < cc;
    const uint16_t* src = (at < kGdnTaps - 1) ? (ar.cs + static_cast<size_t>(at) * C)
                                              : (ar.qkv + static_cast<size_t>(at - (kGdnTaps - 1)) * C);
    if (live) {
      const uint2 u = *reinterpret_cast<const uint2*>(src + ch);
      in[j][0] = __uint_as_float(u.x << 16);
      in[j][1] = __uint_as_float(u.x & 0xffff0000u);
      in[j][2] = __uint_as_float(u.y << 16);
      in[j][3] = __uint_as_float(u.y & 0xffff0000u);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) in[j][i] = 0.0f;
    }
  }
#pragma unroll
  for (int r = 0; r < kNR; ++r) {
    const int t = r0 + r;
    float v4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float acc = 0.0f;
#pragma unroll
      for (int tap = 0; tap < kGdnTaps; ++tap) acc = __fadd_rn(acc, __fmul_rn(w[i][tap], in[r + tap][i]));
      const float conv = (ar.flags & 8) ? rbf(acc) : acc;
      v4[i] = (t < cc) ? rbf(gdn_tc_silu(conv)) : 0.0f;
    }
    if constexpr (kNorm) {
      if (t < cc) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = __fadd_rn(ss, __fmul_rn(v4[i], v4[i]));
        ss = warp_sum(ss);
        float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
        if (scale_q) inv = __fmul_rn(inv, __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(kGdnDK))));
#pragma unroll
        for (int i = 0; i < 4; ++i) v4[i] = __fmul_rn(v4[i], inv);
      }
    }
    float am = fmaxf(fmaxf(fabsf(v4[0]), fabsf(v4[1])), fmaxf(fabsf(v4[2]), fabsf(v4[3])));
    am = warp_max(am);
    const float sc = fmaxf(am, 1e-12f);
    const float inv_s = __fdiv_rn(1.0f, sc);
    if (lane == 0) dst_sc[t] = sc;
    __half* rowp = dst_f16 + t * kGdnDK + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) rowp[i] = __float2half_rn(v4[i] * inv_s);
  }
}

// Exact FP32 variant of gdn_tc_conv_to_f16 writing into float dst_f32[64][128] (32 KB SMEM reuse).
template <bool kNorm>
__device__ __forceinline__ void gdn_tc_conv_to_f32(const GdnTcArgs& ar, float* dst_f32, int chan0, int t0, int r0,
                                                   int cc, int C, bool scale_q) {
  const int lane = threadIdx.x & 31;
  const int ch = chan0 + lane * 4;
  float w[4][kGdnTaps];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int tap = 0; tap < kGdnTaps; ++tap)
      w[i][tap] = (ar.flags & 1) ? static_cast<const float*>(ar.cw)[(ch + i) * kGdnTaps + tap]
                                 : bf2f(static_cast<const uint16_t*>(ar.cw)[(ch + i) * kGdnTaps + tap]);

  constexpr int kNR = 8;
  float in[kNR + kGdnTaps - 1][4];
#pragma unroll
  for (int j = 0; j < kNR + kGdnTaps - 1; ++j) {
    const int at = t0 + r0 + j;
    const bool live = (r0 + j - (kGdnTaps - 1)) < cc;
    const uint16_t* src = (at < kGdnTaps - 1) ? (ar.cs + static_cast<size_t>(at) * C)
                                              : (ar.qkv + static_cast<size_t>(at - (kGdnTaps - 1)) * C);
    if (live) {
      const uint2 u = *reinterpret_cast<const uint2*>(src + ch);
      in[j][0] = __uint_as_float(u.x << 16);
      in[j][1] = __uint_as_float(u.x & 0xffff0000u);
      in[j][2] = __uint_as_float(u.y << 16);
      in[j][3] = __uint_as_float(u.y & 0xffff0000u);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) in[j][i] = 0.0f;
    }
  }
#pragma unroll
  for (int r = 0; r < kNR; ++r) {
    const int t = r0 + r;
    float v4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float acc = 0.0f;
#pragma unroll
      for (int tap = 0; tap < kGdnTaps; ++tap) acc = __fadd_rn(acc, __fmul_rn(w[i][tap], in[r + tap][i]));
      const float conv = (ar.flags & 8) ? rbf(acc) : acc;
      v4[i] = (t < cc) ? rbf(gdn_tc_silu(conv)) : 0.0f;
    }
    if constexpr (kNorm) {
      if (t < cc) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = __fadd_rn(ss, __fmul_rn(v4[i], v4[i]));
        ss = warp_sum(ss);
        float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
        if (scale_q) inv = __fmul_rn(inv, __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(kGdnDK))));
#pragma unroll
        for (int i = 0; i < 4; ++i) v4[i] = __fmul_rn(v4[i], inv);
      }
    }
    *reinterpret_cast<float4*>(dst_f32 + t * kGdnDK + lane * 4) = make_float4(v4[0], v4[1], v4[2], v4[3]);
  }
}

__global__ void __launch_bounds__(256) gdn_tc_chunk_kernel(GdnTcArgs ar, GdnTcWs ws) {
  extern __shared__ __align__(16) char sm_raw[];
  __half* s_K = reinterpret_cast<__half*>(sm_raw);                         // [64][128] = 16,384 B
  __half* s_Q = s_K + kGdnC * kGdnDK;                                      // [64][128] = 16,384 B
  float* s_A = reinterpret_cast<float*>(sm_raw + 32768);                   // [64][65]  = 16,640 B
  float* s_G = s_A + kGdnC * (kGdnC + 1);                                  // [64]
  float* s_bet = s_G + kGdnC;                                              // [64]
  float* s_eg = s_bet + kGdnC;                                             // [64]
  float* s_eend = s_eg + kGdnC;                                            // [64]
  float* s_Ksc = s_eend + kGdnC;                                           // [64]
  float* s_Qsc = s_Ksc + kGdnC;                                            // [64]

  const int ch = blockIdx.x, hv = blockIdx.y;
  const int NK = ar.NK, NV = ar.NV, ratio = NV / NK, hk = hv / ratio;
  const int C = 2 * NK * kGdnDK + NV * kGdnDV;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int t0 = ch * kGdnC, cc = min(kGdnC, ar.rows - t0);
  const size_t cb = static_cast<size_t>(ch) * NV + hv;

  // 1. Exact conv1d + SiLU + L2 norm for K and Q into dynamically scaled FP16 SMEM.
  gdn_tc_conv_to_f16<true>(ar, s_K, s_Ksc, NK * kGdnDK + hk * kGdnDK, t0, wid * 8, cc, C, false);
  gdn_tc_conv_to_f16<true>(ar, s_Q, s_Qsc, hk * kGdnDK, t0, wid * 8, cc, C, true);

  if (tid < kGdnC) {
    const bool live = tid < cc;
    float gam = 0.0f, bt = 0.0f;
    if (live) {
      const size_t at = static_cast<size_t>(t0 + tid) * NV + hv;
      gam = -__fmul_rn(expf(ar.a_log[hv]), gdn_tc_softplus(__fadd_rn(bf2f(ar.a[at]), ar.dt_bias[hv])));
      bt = rbf(gdn_tc_sigmoid(bf2f(ar.b[at])));
    }
    s_G[tid] = gam;
    s_bet[tid] = bt;
  }
  __syncthreads();

  if (tid == 0) {
    float acc = 0.0f;
    for (int t = 0; t < kGdnC; ++t) {
      acc = __fadd_rn(acc, s_G[t]);
      s_G[t] = acc;
    }
  }
  __syncthreads();

  const float gl = s_G[kGdnC - 1];
  if (tid < kGdnC) {
    const float egv = expf(s_G[tid]);
    s_eg[tid] = egv;
    s_eend[tid] = expf(gl - s_G[tid]);
    ws.eg[cb * kGdnC + tid] = egv;
  }
  if (tid == 0) ws.eL[cb] = expf(gl);

  // Store Q_f16 / Q_sc once per key head.
  if (hv % ratio == 0) {
    const size_t kb = static_cast<size_t>(ch) * NK + hk;
    uint4* q_dst = reinterpret_cast<uint4*>(ws.Q_f16 + kb * kGdnC * kGdnDK);
    const uint4* q_src = reinterpret_cast<const uint4*>(s_Q);
    for (int i = tid; i < (kGdnC * kGdnDK) / 8; i += 256) q_dst[i] = q_src[i];
    if (tid < kGdnC) ws.Q_sc[kb * kGdnC + tid] = s_Qsc[tid];
  }
  __syncthreads();

  // 2. Tensor-Core GEMM #1 & #2: Gram = K*K^T and QK = Q*K^T (m16n8k16 FP16).
  // 8 warps = 4 row-tiles (16 rows) x 2 col-groups (32 cols = 4 n8 tiles).
  const int mw = wid >> 1;  // 0..3
  const int nw = wid & 1;   // 0..1
  const int gid = lane >> 2, t4 = lane & 3;
  const uint32_t* s_K2 = reinterpret_cast<const uint32_t*>(s_K);
  const uint32_t* s_Q2 = reinterpret_cast<const uint32_t*>(s_Q);

  float ak[4][4], aq[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    ak[j][0] = ak[j][1] = ak[j][2] = ak[j][3] = 0.0f;
    aq[j][0] = aq[j][1] = aq[j][2] = aq[j][3] = 0.0f;
  }
  for (int k0 = 0; k0 < kGdnDK; k0 += 16) {
    const int k2 = k0 >> 1;
    const uint32_t* kl0 = s_K2 + (mw * 16 + gid) * 64 + k2;
    const uint32_t* kl1 = s_K2 + (mw * 16 + gid + 8) * 64 + k2;
    const uint32_t ka0 = kl0[t4], ka1 = kl1[t4], ka2 = kl0[t4 + 4], ka3 = kl1[t4 + 4];

    const uint32_t* ql0 = s_Q2 + (mw * 16 + gid) * 64 + k2;
    const uint32_t* ql1 = s_Q2 + (mw * 16 + gid + 8) * 64 + k2;
    const uint32_t qa0 = ql0[t4], qa1 = ql1[t4], qa2 = ql0[t4 + 4], qa3 = ql1[t4 + 4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t* bp = s_K2 + (nw * 32 + j * 8 + gid) * 64 + k2;
      const uint32_t b0 = bp[t4], b1 = bp[t4 + 4];
      mma_f16_16816(ak[j], ka0, ka1, ka2, ka3, b0, b1);
      mma_f16_16816(aq[j], qa0, qa1, qa2, qa3, b0, b1);
    }
  }

  // Write strictly-lower A[t, s] into s_A, keep decayed P[t, s] in aq registers until s_Q is freed.
  const int t_lo = mw * 16 + gid, t_hi = t_lo + 8;
  const float bt_lo = s_bet[t_lo], bt_hi = s_bet[t_hi];
  const float g_lo = s_G[t_lo], g_hi = s_G[t_hi];
  const float ksc_lo = s_Ksc[t_lo], ksc_hi = s_Ksc[t_hi];
  const float qsc_lo = s_Qsc[t_lo], qsc_hi = s_Qsc[t_hi];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int s0 = nw * 32 + j * 8 + t4 * 2;
    const int s1 = s0 + 1;
    const float ks0 = s_Ksc[s0], ks1 = s_Ksc[s1];
    const float gs0 = s_G[s0], gs1 = s_G[s1];

    const float d00 = (s0 <= t_lo) ? expf(g_lo - gs0) : 0.0f;
    const float d01 = (s1 <= t_lo) ? expf(g_lo - gs1) : 0.0f;
    const float d10 = (s0 <= t_hi) ? expf(g_hi - gs0) : 0.0f;
    const float d11 = (s1 <= t_hi) ? expf(g_hi - gs1) : 0.0f;

    s_A[t_lo * (kGdnC + 1) + s0] = (s0 < t_lo) ? (bt_lo * d00 * ak[j][0] * ksc_lo * ks0) : 0.0f;
    s_A[t_lo * (kGdnC + 1) + s1] = (s1 < t_lo) ? (bt_lo * d01 * ak[j][1] * ksc_lo * ks1) : 0.0f;
    s_A[t_hi * (kGdnC + 1) + s0] = (s0 < t_hi) ? (bt_hi * d10 * ak[j][2] * ksc_hi * ks0) : 0.0f;
    s_A[t_hi * (kGdnC + 1) + s1] = (s1 < t_hi) ? (bt_hi * d11 * ak[j][3] * ksc_hi * ks1) : 0.0f;

    aq[j][0] = aq[j][0] * qsc_lo * ks0 * d00;
    aq[j][1] = aq[j][1] * qsc_lo * ks1 * d01;
    aq[j][2] = aq[j][2] * qsc_hi * ks0 * d10;
    aq[j][3] = aq[j][3] * qsc_hi * ks1 * d11;
  }
  __syncthreads();  // s_Q is now free!

  // 3. Reuse s_Q (16 KB) as P_f32[64][64], quantize per-row to ws.P_f16 + ws.P_sc.
  float* s_P = reinterpret_cast<float*>(s_Q);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int s0 = nw * 32 + j * 8 + t4 * 2;
    s_P[t_lo * kGdnC + s0] = aq[j][0];
    s_P[t_lo * kGdnC + s0 + 1] = aq[j][1];
    s_P[t_hi * kGdnC + s0] = aq[j][2];
    s_P[t_hi * kGdnC + s0 + 1] = aq[j][3];
  }
  __syncthreads();

  for (int r = 0; r < 8; ++r) {
    const int t = wid * 8 + r;
    const float v0 = s_P[t * kGdnC + lane];
    const float v1 = s_P[t * kGdnC + lane + 32];
    const float sc = fmaxf(warp_max(fmaxf(fabsf(v0), fabsf(v1))), 1e-12f);
    const float inv_s = __fdiv_rn(1.0f, sc);
    if (lane == 0) ws.P_sc[cb * kGdnC + t] = sc;
    ws.P_f16[cb * kGdnC * kGdnC + t * kGdnC + lane] = __float2half_rn(v0 * inv_s);
    ws.P_f16[cb * kGdnC * kGdnC + t * kGdnC + lane + 32] = __float2half_rn(v1 * inv_s);
  }

  // 4. Reuse entire 32 KB (s_K + s_Q) as exact FP32 K_f32[64][128] (zero extra SMEM) so both
  // Ke_f16 and the forward-substitution W RHS receive exact FP32 K values!
  __syncthreads();
  float* s_K32 = reinterpret_cast<float*>(sm_raw);
  gdn_tc_conv_to_f32<true>(ar, s_K32, NK * kGdnDK + hk * kGdnDK, t0, wid * 8, cc, C, false);
  __syncthreads();

  // Compute Ke_f16[cb][DK][64] = exp(G_L - G_t) * K[t, k] with per-k-row dynamic scale.
  if (tid < kGdnDK) {
    float ke[kGdnC];
    float am = 0.0f;
#pragma unroll
    for (int t = 0; t < kGdnC; ++t) {
      const float v = s_K32[t * kGdnDK + tid] * s_eend[t];
      ke[t] = v;
      am = fmaxf(am, fabsf(v));
    }
    const float sc = fmaxf(am, 1e-12f);
    const float inv_s = __fdiv_rn(1.0f, sc);
    ws.Ke_sc[cb * kGdnDK + tid] = sc;
    __half* dst = ws.Ke_f16 + cb * kGdnDK * kGdnC + tid * kGdnC;
#pragma unroll
    for (int t = 0; t < kGdnC; ++t) dst[t] = __float2half_rn(ke[t] * inv_s);
  }

  // 5. Exact conv1d + SiLU for V -> write beta * V directly into ws.U_f32.
  {
    const int ch0 = 2 * NK * kGdnDK + hv * kGdnDV + lane * 4;
    float wv[4][kGdnTaps];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int tap = 0; tap < kGdnTaps; ++tap)
        wv[i][tap] = (ar.flags & 1) ? static_cast<const float*>(ar.cw)[(ch0 + i) * kGdnTaps + tap]
                                    : bf2f(static_cast<const uint16_t*>(ar.cw)[(ch0 + i) * kGdnTaps + tap]);
    const int r0 = wid * 8;
    float in[8 + kGdnTaps - 1][4];
#pragma unroll
    for (int j = 0; j < 8 + kGdnTaps - 1; ++j) {
      const int at = t0 + r0 + j;
      const bool live = (r0 + j - (kGdnTaps - 1)) < cc;
      const uint16_t* src = (at < kGdnTaps - 1) ? (ar.cs + static_cast<size_t>(at) * C)
                                                : (ar.qkv + static_cast<size_t>(at - (kGdnTaps - 1)) * C);
      if (live) {
        const uint2 u = *reinterpret_cast<const uint2*>(src + ch0);
        in[j][0] = __uint_as_float(u.x << 16);
        in[j][1] = __uint_as_float(u.x & 0xffff0000u);
        in[j][2] = __uint_as_float(u.y << 16);
        in[j][3] = __uint_as_float(u.y & 0xffff0000u);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) in[j][i] = 0.0f;
      }
    }
    float* u_base = ws.U_f32 + cb * kGdnC * kGdnDV;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int t = r0 + r;
      const float bt = s_bet[t];
      float4 out4;
      float v4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < kGdnTaps; ++tap) acc = __fadd_rn(acc, __fmul_rn(wv[i][tap], in[r + tap][i]));
        const float conv = (ar.flags & 8) ? rbf(acc) : acc;
        v4[i] = (t < cc) ? (bt * rbf(gdn_tc_silu(conv))) : 0.0f;
      }
      out4 = make_float4(v4[0], v4[1], v4[2], v4[3]);
      *reinterpret_cast<float4*>(u_base + t * kGdnDV + lane * 4) = out4;
    }
  }
  __syncthreads();

  // 6. Exact FP32 Forward Substitution: (I + A) [W | U] = [beta * exp(G) * K | beta * V].
  // Threads 0..127 solve columns of W (reading exact FP32 s_K32); threads 128..255 solve columns of U (in-place in ws.U_f32).
  float x[kGdnC];
  const bool is_w = tid < kGdnDK;
  const int col = is_w ? tid : (tid - kGdnDK);
  float* u_col = ws.U_f32 + cb * kGdnC * kGdnDV + col;
#pragma unroll
  for (int t = 0; t < kGdnC; ++t) {
    const float rhs = is_w ? (s_bet[t] * s_eg[t] * s_K32[t * kGdnDK + col]) : u_col[t * kGdnDV];
    const float* arow = s_A + t * (kGdnC + 1);
    float p[4] = {rhs, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s2 = 0; s2 < t; ++s2) p[s2 & 3] = fmaf(-arow[s2], x[s2], p[s2 & 3]);
    x[t] = (p[0] + p[1]) + (p[2] + p[3]);
  }
  if (!is_w) {
#pragma unroll
    for (int t = 0; t < kGdnC; ++t) u_col[t * kGdnDV] = x[t];
  }
  __syncthreads();  // all threads finished reading s_K!

  // Reuse entire 32 KB (s_K + s_Q) as W_f32[64][128], then quantize per-row to ws.W_f16 + ws.W_sc.
  float* s_W32 = reinterpret_cast<float*>(sm_raw);
  if (is_w) {
#pragma unroll
    for (int t = 0; t < kGdnC; ++t) s_W32[t * kGdnDK + col] = x[t];
  }
  __syncthreads();

  for (int r = 0; r < 8; ++r) {
    const int t = wid * 8 + r;
    const float4 v4 = *reinterpret_cast<const float4*>(s_W32 + t * kGdnDK + lane * 4);
    const float am = warp_max(fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w))));
    const float sc = fmaxf(am, 1e-12f);
    const float inv_s = __fdiv_rn(1.0f, sc);
    if (lane == 0) ws.W_sc[cb * kGdnC + t] = sc;
    __half* dst = ws.W_f16 + cb * kGdnC * kGdnDK + t * kGdnDK + lane * 4;
    dst[0] = __float2half_rn(v4.x * inv_s);
    dst[1] = __float2half_rn(v4.y * inv_s);
    dst[2] = __float2half_rn(v4.z * inv_s);
    dst[3] = __float2half_rn(v4.w * inv_s);
  }
}

// Stage-2 Sequential Chunk Scan with 4 FP16 Tensor-Core GEMMs per chunk and exact FP32 state.
// Grid: dim3(DV / 32, NV), Block: 256 (8 warps). Static SMEM = 41,984 B (< 48 KB -> 2 CTAs/SM!).
__global__ void __launch_bounds__(256, 2) gdn_tc_scan_kernel(GdnTcWs ws, float* __restrict__ state, int rows, int NK,
                                                             int NV) {
  alignas(16) __shared__ float H_f32[32][kGdnDK];
  union alignas(16) SmHvUnion {
    __half H_f16[32][kGdnDK];
    __half Veff_T_f16[32][kGdnC];
  };
  __shared__ SmHvUnion sm_hv;
  alignas(16) __shared__ float Veff_f32[kGdnC][32];
  alignas(16) __shared__ __half Buf_f16[kGdnC][kGdnC];
  __shared__ float H_sc[32];
  __shared__ float Veff_sc[32];
  __shared__ float s_eg[kGdnC];
  __shared__ float s_sc[kGdnDK];

  const int jb = blockIdx.x * 32;
  const int hv = blockIdx.y;
  const int ratio = NV / NK;
  const int hk = hv / ratio;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  const int nchunks = (rows + kGdnC - 1) / kGdnC;

  float* st = state + static_cast<size_t>(hv) * kGdnDV * kGdnDK;
  for (int i = tid; i < 32 * kGdnDK / 4; i += 256) {
    const int v = i >> 5, k4 = (i & 31) * 4;
    *reinterpret_cast<float4*>(&H_f32[v][k4]) = *reinterpret_cast<const float4*>(st + static_cast<size_t>(jb + v) * kGdnDK + k4);
  }
  __syncthreads();

  const int mw = wid >> 1;  // 0..3 (16 rows of 64)
  const int nw = wid & 1;   // 0..1 (16 cols of 32)
  const int vw = wid >> 2;  // 0..1 (16 rows of 32)
  const int kw = wid & 3;   // 0..3 (16 cols of 64)

  const uint32_t* buf_h2 = reinterpret_cast<const uint32_t*>(&Buf_f16[0][0]);
  const uint32_t* h_h2 = reinterpret_cast<const uint32_t*>(&sm_hv.H_f16[0][0]);
  const uint32_t* vt_h2 = reinterpret_cast<const uint32_t*>(&sm_hv.Veff_T_f16[0][0]);

  for (int ch = 0; ch < nchunks; ++ch) {
    const int t0 = ch * kGdnC, cc = min(kGdnC, rows - t0);
    const size_t cb = static_cast<size_t>(ch) * NV + hv;
    const size_t kb = static_cast<size_t>(ch) * NK + hk;

    // 1. Dynamically quantize H_f32[32][128] -> H_f16[32][128] + H_sc[32].
    for (int r = 0; r < 4; ++r) {
      const int v = wid * 4 + r;
      const float4 h4 = *reinterpret_cast<const float4*>(&H_f32[v][lane * 4]);
      const float am = warp_max(fmaxf(fmaxf(fabsf(h4.x), fabsf(h4.y)), fmaxf(fabsf(h4.z), fabsf(h4.w))));
      const float sc = fmaxf(am, 1e-12f);
      const float inv_s = __fdiv_rn(1.0f, sc);
      if (lane == 0) H_sc[v] = sc;
      sm_hv.H_f16[v][lane * 4 + 0] = __float2half_rn(h4.x * inv_s);
      sm_hv.H_f16[v][lane * 4 + 1] = __float2half_rn(h4.y * inv_s);
      sm_hv.H_f16[v][lane * 4 + 2] = __float2half_rn(h4.z * inv_s);
      sm_hv.H_f16[v][lane * 4 + 3] = __float2half_rn(h4.w * inv_s);
    }
    if (tid < kGdnC) {
      s_eg[tid] = __ldg(ws.eg + cb * kGdnC + tid);
      s_sc[tid] = __ldg(ws.W_sc + cb * kGdnC + tid);
    }
    __syncthreads();

    // 2. TC GEMM #3: WS[64, 32] = W[64, 128] * H^T[128, 32] -> Veff_f32 = U - WS.
    float ws_acc[2][4] = {};
    const __half* W_g = ws.W_f16 + cb * kGdnC * kGdnDK;
    for (int kh = 0; kh < 2; ++kh) {
      const int k_base = kh * 64;
      for (int i = tid; i < 64 * 8; i += 256) {
        const int r = i >> 3, c8 = (i & 7) * 8;
        *reinterpret_cast<uint4*>(&Buf_f16[r][c8]) =
            *reinterpret_cast<const uint4*>(W_g + r * kGdnDK + k_base + c8);
      }
      __syncthreads();
      for (int ki = 0; ki < 64; ki += 16) {
        const uint32_t* al0 = buf_h2 + (mw * 16 + gid) * 32 + (ki >> 1);
        const uint32_t* al1 = buf_h2 + (mw * 16 + gid + 8) * 32 + (ki >> 1);
        const uint32_t a0 = al0[t4], a1 = al1[t4], a2 = al0[t4 + 4], a3 = al1[t4 + 4];
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          const uint32_t* bp = h_h2 + (nw * 16 + nj * 8 + gid) * 64 + ((k_base + ki) >> 1);
          mma_f16_16816(ws_acc[nj], a0, a1, a2, a3, bp[t4], bp[t4 + 4]);
        }
      }
      __syncthreads();
    }

    const float* U_g = ws.U_f32 + cb * kGdnC * kGdnDV;
    const int t_lo = mw * 16 + gid, t_hi = t_lo + 8;
    const float wsc_lo = s_sc[t_lo], wsc_hi = s_sc[t_hi];
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      const int v0 = nw * 16 + nj * 8 + t4 * 2;
      const int v1 = v0 + 1;
      const float hs0 = H_sc[v0], hs1 = H_sc[v1];
      Veff_f32[t_lo][v0] = U_g[t_lo * kGdnDV + jb + v0] - ws_acc[nj][0] * wsc_lo * hs0;
      Veff_f32[t_lo][v1] = U_g[t_lo * kGdnDV + jb + v1] - ws_acc[nj][1] * wsc_lo * hs1;
      Veff_f32[t_hi][v0] = U_g[t_hi * kGdnDV + jb + v0] - ws_acc[nj][2] * wsc_hi * hs0;
      Veff_f32[t_hi][v1] = U_g[t_hi * kGdnDV + jb + v1] - ws_acc[nj][3] * wsc_hi * hs1;
    }

    // 3. TC GEMM #4: QS[64, 32] = Q[64, 128] * H^T[128, 32] (kept in registers!).
    __syncthreads();  // wait for all warps to finish reading s_sc (W_sc) and writing Veff_f32
    if (tid < kGdnC) s_sc[tid] = __ldg(ws.Q_sc + kb * kGdnC + tid);
    float qs_acc[2][4] = {};
    const __half* Q_g = ws.Q_f16 + kb * kGdnC * kGdnDK;
    for (int kh = 0; kh < 2; ++kh) {
      const int k_base = kh * 64;
      for (int i = tid; i < 64 * 8; i += 256) {
        const int r = i >> 3, c8 = (i & 7) * 8;
        *reinterpret_cast<uint4*>(&Buf_f16[r][c8]) =
            *reinterpret_cast<const uint4*>(Q_g + r * kGdnDK + k_base + c8);
      }
      __syncthreads();
      for (int ki = 0; ki < 64; ki += 16) {
        const uint32_t* al0 = buf_h2 + (mw * 16 + gid) * 32 + (ki >> 1);
        const uint32_t* al1 = buf_h2 + (mw * 16 + gid + 8) * 32 + (ki >> 1);
        const uint32_t a0 = al0[t4], a1 = al1[t4], a2 = al0[t4 + 4], a3 = al1[t4 + 4];
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          const uint32_t* bp = h_h2 + (nw * 16 + nj * 8 + gid) * 64 + ((k_base + ki) >> 1);
          mma_f16_16816(qs_acc[nj], a0, a1, a2, a3, bp[t4], bp[t4 + 4]);
        }
      }
      __syncthreads();
    }
    const float qsc_lo = s_eg[t_lo] * s_sc[t_lo], qsc_hi = s_eg[t_hi] * s_sc[t_hi];
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      const int v0 = nw * 16 + nj * 8 + t4 * 2;
      const int v1 = v0 + 1;
      qs_acc[nj][0] *= qsc_lo * H_sc[v0];
      qs_acc[nj][1] *= qsc_lo * H_sc[v1];
      qs_acc[nj][2] *= qsc_hi * H_sc[v0];
      qs_acc[nj][3] *= qsc_hi * H_sc[v1];
    }

    // 4. Quantize Veff_f32[64][32] -> Veff_T_f16[32][64] + Veff_sc[32] (reusing sm_hv!) and load P_f16.
    __syncthreads();  // wait for all warps to finish reading s_sc (Q_sc), H_sc, and sm_hv.H_f16
    for (int r = 0; r < 4; ++r) {
      const int v = wid * 4 + r;
      const float x0 = Veff_f32[lane][v];
      const float x1 = Veff_f32[lane + 32][v];
      const float sc = fmaxf(warp_max(fmaxf(fabsf(x0), fabsf(x1))), 1e-12f);
      const float inv_s = __fdiv_rn(1.0f, sc);
      if (lane == 0) Veff_sc[v] = sc;
      sm_hv.Veff_T_f16[v][lane] = __float2half_rn(x0 * inv_s);
      sm_hv.Veff_T_f16[v][lane + 32] = __float2half_rn(x1 * inv_s);
    }
    const __half* P_g = ws.P_f16 + cb * kGdnC * kGdnC;
    for (int i = tid; i < 64 * 8; i += 256) {
      const int r = i >> 3, c8 = (i & 7) * 8;
      *reinterpret_cast<uint4*>(&Buf_f16[r][c8]) = *reinterpret_cast<const uint4*>(P_g + r * kGdnC + c8);
    }
    if (tid < kGdnC) s_sc[tid] = __ldg(ws.P_sc + cb * kGdnC + tid);
    __syncthreads();

    // 5. TC GEMM #5: O_intra[64, 32] = P[64, 64] * V_eff[64, 32], combine with QS -> ws.o.
    float oi_acc[2][4] = {};
    for (int ki = 0; ki < kGdnC; ki += 16) {
      const uint32_t* al0 = buf_h2 + (mw * 16 + gid) * 32 + (ki >> 1);
      const uint32_t* al1 = buf_h2 + (mw * 16 + gid + 8) * 32 + (ki >> 1);
      const uint32_t a0 = al0[t4], a1 = al1[t4], a2 = al0[t4 + 4], a3 = al1[t4 + 4];
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        const uint32_t* bp = vt_h2 + (nw * 16 + nj * 8 + gid) * 32 + (ki >> 1);
        mma_f16_16816(oi_acc[nj], a0, a1, a2, a3, bp[t4], bp[t4 + 4]);
      }
    }
    const float psc_lo = s_sc[t_lo], psc_hi = s_sc[t_hi];
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      const int v0 = nw * 16 + nj * 8 + t4 * 2;
      const int v1 = v0 + 1;
      const float vs0 = Veff_sc[v0], vs1 = Veff_sc[v1];
      if (t_lo < cc) {
        float* dst = ws.o + (static_cast<size_t>(t0 + t_lo) * NV + hv) * kGdnDV + jb + v0;
        dst[0] = qs_acc[nj][0] + oi_acc[nj][0] * psc_lo * vs0;
        dst[1] = qs_acc[nj][1] + oi_acc[nj][1] * psc_lo * vs1;
      }
      if (t_hi < cc) {
        float* dst = ws.o + (static_cast<size_t>(t0 + t_hi) * NV + hv) * kGdnDV + jb + v0;
        dst[0] = qs_acc[nj][2] + oi_acc[nj][2] * psc_hi * vs0;
        dst[1] = qs_acc[nj][3] + oi_acc[nj][3] * psc_hi * vs1;
      }
    }
    __syncthreads();

    // 6. TC GEMM #6: dH[32, 128] = V_eff^T[32, 64] * K_end[64, 128]; H_f32 = eL * H_f32 + dH.
    if (tid < kGdnDK) s_sc[tid] = __ldg(ws.Ke_sc + cb * kGdnDK + tid);
    const float eL = __ldg(ws.eL + cb);
    const __half* Ke_g = ws.Ke_f16 + cb * kGdnDK * kGdnC;
    const int v_lo = vw * 16 + gid, v_hi = v_lo + 8;
    const float vsc_lo = Veff_sc[v_lo], vsc_hi = Veff_sc[v_hi];

    for (int kh = 0; kh < 2; ++kh) {
      const int k_base = kh * 64;
      for (int i = tid; i < 64 * 8; i += 256) {
        const int r = i >> 3, c8 = (i & 7) * 8;
        *reinterpret_cast<uint4*>(&Buf_f16[r][c8]) =
            *reinterpret_cast<const uint4*>(Ke_g + (k_base + r) * kGdnC + c8);
      }
      __syncthreads();
      float dh[2][4] = {};
      for (int ti = 0; ti < kGdnC; ti += 16) {
        const uint32_t* al0 = vt_h2 + v_lo * 32 + (ti >> 1);
        const uint32_t* al1 = vt_h2 + v_hi * 32 + (ti >> 1);
        const uint32_t a0 = al0[t4], a1 = al1[t4], a2 = al0[t4 + 4], a3 = al1[t4 + 4];
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          const uint32_t* bp = buf_h2 + (kw * 16 + nj * 8 + gid) * 32 + (ti >> 1);
          mma_f16_16816(dh[nj], a0, a1, a2, a3, bp[t4], bp[t4 + 4]);
        }
      }
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        const int k0 = k_base + kw * 16 + nj * 8 + t4 * 2;
        const int k1 = k0 + 1;
        const float ks0 = s_sc[k0], ks1 = s_sc[k1];
        H_f32[v_lo][k0] = fmaf(eL, H_f32[v_lo][k0], dh[nj][0] * vsc_lo * ks0);
        H_f32[v_lo][k1] = fmaf(eL, H_f32[v_lo][k1], dh[nj][1] * vsc_lo * ks1);
        H_f32[v_hi][k0] = fmaf(eL, H_f32[v_hi][k0], dh[nj][2] * vsc_hi * ks0);
        H_f32[v_hi][k1] = fmaf(eL, H_f32[v_hi][k1], dh[nj][3] * vsc_hi * ks1);
      }
      __syncthreads();
    }
  }

  for (int i = tid; i < 32 * kGdnDK / 4; i += 256) {
    const int v = i >> 5, k4 = (i & 31) * 4;
    *reinterpret_cast<float4*>(st + static_cast<size_t>(jb + v) * kGdnDK + k4) =
        *reinterpret_cast<const float4*>(&H_f32[v][k4]);
  }
}

__global__ void __launch_bounds__(256) gdn_tc_conv_tail_kernel(const uint16_t* __restrict__ qkv, uint16_t* tail,
                                                               int rows, int C) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  uint16_t old[kGdnTaps - 1], nv[kGdnTaps - 1];
#pragma unroll
  for (int i = 0; i < kGdnTaps - 1; ++i) old[i] = tail[static_cast<size_t>(i) * C + c];
#pragma unroll
  for (int i = 0; i < kGdnTaps - 1; ++i) {
    const int src = rows + i;
    nv[i] = (src < kGdnTaps - 1) ? old[src] : qkv[static_cast<size_t>(src - (kGdnTaps - 1)) * C + c];
  }
#pragma unroll
  for (int i = 0; i < kGdnTaps - 1; ++i) tail[static_cast<size_t>(i) * C + c] = nv[i];
}

__global__ void __launch_bounds__(kGdnDV) gdn_tc_out_kernel(const float* __restrict__ o, const uint16_t* __restrict__ zp,
                                                            const void* __restrict__ norm_w, float eps,
                                                            uint16_t* __restrict__ out, int NV, int gate_sigmoid,
                                                            int flags) {
  __shared__ float ys[kGdnDV];
  __shared__ float rinv;
  const int r = blockIdx.x, hv = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const size_t at = static_cast<size_t>(r) * NV * kGdnDV + static_cast<size_t>(hv) * kGdnDV + t;
  ys[t] = rbf(o[at]);
  __syncthreads();
  if (warp == 0) {
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float yv = ys[lane * 4 + i];
      ss = __fadd_rn(ss, __fmul_rn(yv, yv));
    }
    ss = warp_sum(ss);
    if (lane == 0) rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(kGdnDV)), eps)));
  }
  __syncthreads();
  const float nw = (flags & 2) ? static_cast<const float*>(norm_w)[t] : bf2f(static_cast<const uint16_t*>(norm_w)[t]);
  const float weighted = __fmul_rn(rbf(__fmul_rn(ys[t], rinv)), nw);
  const float yn = (flags & 4) ? weighted : rbf(weighted);
  const float zv = bf2f(zp[at]);
  out[at] = f2bf(rbf(__fmul_rn(yn, gate_sigmoid ? gdn_tc_sigmoid(zv) : gdn_tc_silu(zv))));
}

// =============================================================================================
// 3. Fast 2-Pass Sign-Sketch lm_head
// =============================================================================================
constexpr int kLmChunkH = 2048;      // 512 4-element groups -> 16 KB FP32 lut8 (1 row) or 32 KB FP16 lut8 (4 rows)
constexpr int kLmMaxSortK = 1024;    // max candidates sorted in SMEM

template <int FMT>
__device__ __forceinline__ float decode_lm_elem(const Weight& w, int v, int d, int hidden) {
  if constexpr (FMT == kBF16) {
    return bf2f(__ldg(static_cast<const uint16_t*>(w.weight) + static_cast<long long>(v) * hidden + d));
  } else if constexpr (FMT == kW8A16) {
    const int8_t q = __ldg(static_cast<const int8_t*>(w.weight) + static_cast<long long>(v) * hidden + d);
    return __fmul_rn(static_cast<float>(q), __ldg(w.row_scale + v));
  } else if constexpr (FMT == kMXFP8) {
    const uint8_t q = __ldg(static_cast<const uint8_t*>(w.weight) + static_cast<long long>(v) * hidden + d);
    const uint8_t s = __ldg(w.scale + static_cast<long long>(v) * (hidden >> 5) + (d >> 5));
    return __fmul_rn(e4m3_to_f_fast(q), ue8m0_to_f(s));
  } else {
    const uint8_t byte = __ldg(static_cast<const uint8_t*>(w.weight) + static_cast<long long>(v) * (hidden >> 1) + (d >> 1));
    const uint32_t nib = (d & 1) ? (byte >> 4) : (byte & 15u);
    const uint8_t s = __ldg(w.scale + static_cast<long long>(v) * (hidden >> 4) + (d >> 4));
    return __fmul_rn(__fmul_rn(fp4_to_f(nib), e4m3_to_f_fast(s)), w.global_scale);
  }
}

template <int FMT>
__global__ void __launch_bounds__(256) quantize_lm_1bit_kernel(Weight w, uint32_t* __restrict__ bits,
                                                               float* __restrict__ row_norms, int vocab, int hidden) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v = blockIdx.x * 8 + warp;
  if (v >= vocab) return;
  const int nwords = hidden >> 5;
  uint32_t* dst = bits + static_cast<long long>(v) * nwords;
  float abs_sum = 0.0f;
  for (int wi = 0; wi < nwords; ++wi) {
    const float val = decode_lm_elem<FMT>(w, v, wi * 32 + lane, hidden);
    const uint32_t word = __ballot_sync(kFull, val >= 0.0f);
    if (lane == 0) dst[wi] = word;
    abs_sum += fabsf(val);
  }
  abs_sum = warp_sum(abs_sum);
  if (lane == 0) row_norms[v] = abs_sum / static_cast<float>(hidden);
}

// Pass 1a (single-row exact FP32 8-entry antisymmetric nibble LUT):
// 16 KB SMEM, full FP32 activation fidelity, 1-bit weight bandwidth!
__global__ void __launch_bounds__(256, 2) lm_sketch_score_r1_kernel(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ bits, const float* __restrict__ row_norms,
    float* __restrict__ scores, int vocab, int hidden, int k0, int chunk_h, bool first_k, bool last_k) {
  __shared__ float lut8[kLmChunkH / 4][8];  // 16,384 B
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int ng = chunk_h >> 2;
  const uint16_t* xr = x + k0;

  for (int g = tid; g < ng; g += 256) {
    const float x0 = bf2f(xr[g * 4 + 0]);
    const float x1 = bf2f(xr[g * 4 + 1]);
    const float x2 = bf2f(xr[g * 4 + 2]);
    const float x3 = bf2f(xr[g * 4 + 3]);
    lut8[g][0] = -x0 - x1 - x2 - x3;
    lut8[g][1] = +x0 - x1 - x2 - x3;
    lut8[g][2] = -x0 + x1 - x2 - x3;
    lut8[g][3] = +x0 + x1 - x2 - x3;
    lut8[g][4] = -x0 - x1 + x2 - x3;
    lut8[g][5] = +x0 - x1 + x2 - x3;
    lut8[g][6] = -x0 + x1 + x2 - x3;
    lut8[g][7] = +x0 + x1 + x2 - x3;
  }
  __syncthreads();

  const int total_words = hidden >> 5;
  const int chunk_words = chunk_h >> 5;
  const int w_off = k0 >> 5;
  const int v_stride = gridDim.x * 8;

  for (int v = blockIdx.x * 8 + warp; v < vocab; v += v_stride) {
    const uint32_t* bp = bits + static_cast<long long>(v) * total_words + w_off;
    float acc = 0.0f;
    for (int wi = lane; wi < chunk_words; wi += 32) {
      const uint32_t w = __ldg(bp + wi);
      const int g0 = wi * 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t nib = (w >> (4 * j)) & 15u;
        const bool neg = (nib & 8u) != 0u;
        const float lv = lut8[g0 + j][neg ? (nib ^ 15u) : nib];
        acc += neg ? -lv : lv;
      }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      const float prev = first_k ? 0.0f : scores[v];
      float tot = prev + acc;
      if (last_k) tot *= __ldg(row_norms + v);
      scores[v] = tot;
    }
  }
}

// Pass 1a (multi-row batched up to 4 rows sharing every 1-bit weight read, 32 KB FP16 scaled LUT).
__global__ void __launch_bounds__(256, 2) lm_sketch_score_r4_kernel(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ bits, const float* __restrict__ row_norms,
    float* __restrict__ scores, int rows, int vocab, int hidden, int k0, int chunk_h, bool first_k, bool last_k) {
  __shared__ __half lut8[4][kLmChunkH / 4][8];  // 32,768 B
  __shared__ float row_sc[4];
  __shared__ float sw[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int r0 = blockIdx.y * 4;
  const int mr = min(4, rows - r0);
  const int ng = chunk_h >> 2;

  for (int m = 0; m < mr; ++m) {
    const uint16_t* xr = x + static_cast<long long>(r0 + m) * hidden + k0;
    float am = 0.0f;
    for (int g = tid; g < ng; g += 256) {
      const float s = fabsf(bf2f(xr[g * 4 + 0])) + fabsf(bf2f(xr[g * 4 + 1])) + fabsf(bf2f(xr[g * 4 + 2])) +
                      fabsf(bf2f(xr[g * 4 + 3]));
      am = fmaxf(am, s);
    }
    const float wam = warp_max(am);
    if (lane == 0) sw[warp] = wam;
    __syncthreads();
    if (warp == 0) {
      float mx = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(kFull, mx, o));
      if (lane == 0) row_sc[m] = fmaxf(mx * (1.0f / 32768.0f), 1e-12f);
    }
    __syncthreads();
    const float inv_s = __fdiv_rn(1.0f, row_sc[m]);
    for (int g = tid; g < ng; g += 256) {
      const float x0 = bf2f(xr[g * 4 + 0]) * inv_s;
      const float x1 = bf2f(xr[g * 4 + 1]) * inv_s;
      const float x2 = bf2f(xr[g * 4 + 2]) * inv_s;
      const float x3 = bf2f(xr[g * 4 + 3]) * inv_s;
      lut8[m][g][0] = __float2half_rn(-x0 - x1 - x2 - x3);
      lut8[m][g][1] = __float2half_rn(+x0 - x1 - x2 - x3);
      lut8[m][g][2] = __float2half_rn(-x0 + x1 - x2 - x3);
      lut8[m][g][3] = __float2half_rn(+x0 + x1 - x2 - x3);
      lut8[m][g][4] = __float2half_rn(-x0 - x1 + x2 - x3);
      lut8[m][g][5] = __float2half_rn(+x0 - x1 + x2 - x3);
      lut8[m][g][6] = __float2half_rn(-x0 + x1 + x2 - x3);
      lut8[m][g][7] = __float2half_rn(+x0 + x1 + x2 - x3);
    }
  }
  __syncthreads();

  const int total_words = hidden >> 5;
  const int chunk_words = chunk_h >> 5;
  const int w_off = k0 >> 5;
  const int v_stride = gridDim.x * 8;

  for (int v = blockIdx.x * 8 + warp; v < vocab; v += v_stride) {
    const uint32_t* bp = bits + static_cast<long long>(v) * total_words + w_off;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int wi = lane; wi < chunk_words; wi += 32) {
      const uint32_t w = __ldg(bp + wi);
      const int g0 = wi * 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t nib = (w >> (4 * j)) & 15u;
        const bool neg = (nib & 8u) != 0u;
        const uint32_t idx = neg ? (nib ^ 15u) : nib;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (m < mr) {
            const float lv = __half2float(lut8[m][g0 + j][idx]);
            acc[m] += neg ? -lv : lv;
          }
        }
      }
    }
    const float rn = last_k ? __ldg(row_norms + v) : 1.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (m < mr) {
        const float s = warp_sum(acc[m]) * row_sc[m];
        if (lane == 0) {
          float* dst = scores + static_cast<long long>(r0 + m) * vocab + v;
          const float prev = first_k ? 0.0f : *dst;
          float tot = prev + s;
          if (last_k) tot *= rn;
          *dst = tot;
        }
      }
    }
  }
}

// Pass 1b: Exact 4-pass radix select of top-K candidates per row (ties -> lower vocab id).
// Optional outputs:
//   out_kth_key:     if non-null, writes the f32_order_key of the K-th selected score (0 if K >= vocab)
//   out_cand_vals:   if non-null, copies scores[r, out[idx]] alongside out[idx]
//   skip_if_nonzero: if non-null and skip_if_nonzero[r] != 0, returns immediately (CUDA-Graph-safe)
__global__ void __launch_bounds__(1024) lm_sketch_select_topk_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ cand_ids, int vocab, int K,
    uint32_t* __restrict__ out_kth_key = nullptr, float* __restrict__ out_cand_vals = nullptr,
    const int32_t* __restrict__ skip_if_nonzero = nullptr) {
  __shared__ unsigned hist[256];
  __shared__ int wsum[32];
  __shared__ unsigned s_prefix, s_mask;
  __shared__ int s_need;
  const int r = blockIdx.x, tid = threadIdx.x;
  if (skip_if_nonzero && skip_if_nonzero[r] != 0) return;
  int32_t* out = cand_ids + static_cast<long long>(r) * K;
  float* out_v = out_cand_vals ? (out_cand_vals + static_cast<long long>(r) * K) : nullptr;
  const float* sc = scores + static_cast<long long>(r) * vocab;
  if (K >= vocab) {
    for (int i = tid; i < vocab; i += blockDim.x) {
      out[i] = i;
      if (out_v) out_v[i] = sc[i];
    }
    if (tid == 0 && out_kth_key) out_kth_key[r] = 0u;
    return;
  }
  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_need = K;
  }
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0u;
    __syncthreads();
    const uint32_t prefix = s_prefix, mask = s_mask;
    for (int v = tid; v < vocab; v += blockDim.x) {
      const uint32_t k = f32_order_key(sc[v]);
      if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      unsigned cum = 0u;
      const unsigned need = static_cast<unsigned>(s_need);
      for (int bin = 255; bin >= 0; --bin) {
        const unsigned hc = hist[bin];
        if (cum + hc >= need) {
          s_need = static_cast<int>(need - cum);
          s_prefix = prefix | (static_cast<uint32_t>(bin) << shift);
          s_mask = mask | (255u << shift);
          break;
        }
        cum += hc;
      }
    }
    __syncthreads();
  }
  const uint32_t T = s_prefix;
  if (tid == 0 && out_kth_key) out_kth_key[r] = T;
  const int take_eq = s_need;
  int carry_eq = 0, carry_sel = 0;
  for (int base = 0; base < vocab; base += blockDim.x) {
    const int v = base + tid;
    const float sv = (v < vocab) ? sc[v] : 0.0f;
    const uint32_t k = (v < vocab) ? f32_order_key(sv) : 0u;
    const int eq = (v < vocab && k == T) ? 1 : 0;
    int tot_eq = 0, tot_sel = 0;
    const int eq_rank = carry_eq + pf_block_excl_scan(eq, wsum, tot_eq);
    const int sel = (v < vocab && (k > T || (eq && eq_rank < take_eq))) ? 1 : 0;
    const int idx = carry_sel + pf_block_excl_scan(sel, wsum, tot_sel);
    if (sel && idx < K) {
      out[idx] = v;
      if (out_v) out_v[idx] = sv;
    }
    carry_eq += tot_eq;
    carry_sel += tot_sel;
  }
}

// Pass 2: Evaluate ONLY the K selected candidate rows against exact_lm_head (all 4 formats).
template <int FMT>
__global__ void __launch_bounds__(256) lm_head_exact_cands_kernel(const uint16_t* __restrict__ x, Weight exact_w,
                                                                  const int32_t* __restrict__ cand_ids,
                                                                  float* __restrict__ cand_logits, int K, int hidden,
                                                                  int use_smem) {
  extern __shared__ uint4 smem_x4[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = blockIdx.y;
  const uint16_t* xg = x + static_cast<long long>(r) * hidden;
  const uint16_t* xr[1] = {xg};
  bool xvec = aligned_to(xg, 16) && (hidden & 7) == 0;
  if (use_smem) {
    uint16_t* sx = reinterpret_cast<uint16_t*>(smem_x4);
    stage_rows(sx, xg, hidden, 1, hidden);
    xr[0] = sx;
    xvec = true;
  }
  const int c = blockIdx.x * 8 + warp;
  if (c >= K) return;
  const int v = cand_ids[static_cast<long long>(r) * K + c];
  const long long wrow = weight_row_bytes(FMT, hidden);
  const long long srow = scale_row_bytes(FMT, hidden);
  const uint8_t* const wp[1] = {static_cast<const uint8_t*>(exact_w.weight) + static_cast<long long>(v) * wrow};
  const uint8_t* const sp[1] = {exact_w.scale ? exact_w.scale + static_cast<long long>(v) * srow : nullptr};
  float acc[1][1] = {{0.0f}};
  row_dot<FMT, 1, 1, kWarp, 2>(xr, xvec, wp, sp, hidden, lane, acc);
  float dot = group_sum<kWarp>(acc[0][0]);
  if constexpr (FMT == kNVFP4) {
    dot = __fmul_rn(dot, exact_w.global_scale);
  } else if constexpr (FMT == kW8A16) {
    dot = __fmul_rn(dot, __ldg(exact_w.row_scale + v));
  }
  if (lane == 0) cand_logits[static_cast<long long>(r) * K + c] = dot;
}

// BF16 order key matching qwen4_layers.cu:2020-2024 (NaN > all; -0 == +0; larger BF16 -> larger key).
__device__ __forceinline__ uint32_t lm_bf16_order_key(uint32_t u) {
  if ((u & 0x7fffu) > 0x7f80u) return 0x10000u;
  if ((u & 0x7fffu) == 0u) u = 0u;
  return (u & 0x8000u) ? (~u & 0x7fffu) : (u | 0x8000u);
}

// Pass 3: Bitonic sort K exact candidates descending (ties -> lower id) and emit top-M + argmax.
__device__ __forceinline__ bool lm_pair_better(float la, int32_t ia, float lb, int32_t ib) {
  const uint32_t ka = f32_order_key(la), kb = f32_order_key(lb);
  if (ka != kb) return ka > kb;
  return ia < ib;
}

__global__ void __launch_bounds__(256) lm_head_sort_topm_kernel(
    const int32_t* __restrict__ cand_ids, const float* __restrict__ cand_logits,
    int32_t* __restrict__ out_top_ids, float* __restrict__ out_top_logits, int32_t* __restrict__ out_argmax,
    int K, int out_m, int N_pow2, const uint32_t* __restrict__ kth_key = nullptr, int check_idx = 0,
    int vocab_total = 0, int32_t* __restrict__ certified_out = nullptr,
    const int32_t* __restrict__ skip_if_nonzero = nullptr) {
  __shared__ int32_t s_id[kLmMaxSortK];
  __shared__ float s_lg[kLmMaxSortK];
  __shared__ unsigned long long sbest[8];
  const int r = blockIdx.x, tid = threadIdx.x;
  if (skip_if_nonzero && skip_if_nonzero[r] != 0) return;
  const int32_t* id_in = cand_ids + static_cast<long long>(r) * K;
  const float* lg_in = cand_logits + static_cast<long long>(r) * K;
  for (int i = tid; i < N_pow2; i += blockDim.x) {
    if (i < K) {
      s_id[i] = id_in[i];
      s_lg[i] = lg_in[i];
    } else {
      // Quiet NaN (f32_order_key == 0) + INT_MAX ensures padding never outranks any valid candidate.
      s_id[i] = 0x7fffffff;
      s_lg[i] = __int_as_float(0x7fc00000);
    }
  }
  __syncthreads();

  for (int k = 2; k <= N_pow2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < N_pow2; i += blockDim.x) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const bool asc_dir = (i & k) == 0;  // true -> descending (better at lower index)
          const bool b_better = lm_pair_better(s_lg[ixj], s_id[ixj], s_lg[i], s_id[i]);
          if (asc_dir ? b_better : !b_better) {
            const int32_t ti = s_id[i];
            const float tl = s_lg[i];
            s_id[i] = s_id[ixj];
            s_lg[i] = s_lg[ixj];
            s_id[ixj] = ti;
            s_lg[ixj] = tl;
          }
        }
      }
      __syncthreads();
    }
  }

  if (tid == 0 && certified_out && kth_key) {
    const int ci = (check_idx >= 0 && check_idx < K) ? check_idx : 0;
    const bool ok = (K >= vocab_total) || (f32_order_key(s_lg[ci]) > kth_key[r]);
    certified_out[r] = ok ? 1 : 0;
  }

  for (int i = tid; i < out_m; i += blockDim.x) {
    const bool valid = (i < K);
    if (out_top_ids) out_top_ids[static_cast<long long>(r) * out_m + i] = valid ? s_id[i] : -1;
    if (out_top_logits)
      out_top_logits[static_cast<long long>(r) * out_m + i] = valid ? s_lg[i] : -__int_as_float(0x7f800000);
  }

  // Argmax over K exact candidates using BF16-rounded logit keys + lowest-id tie-break
  // (matches launch_argmax_bf16 semantics).
  if (out_argmax) {
    unsigned long long best = 0ull;
    for (int i = tid; i < K; i += blockDim.x) {
      const uint32_t bkey = lm_bf16_order_key(f2bf(s_lg[i]));
      const unsigned long long packed = (static_cast<unsigned long long>(bkey) << 32) |
                                        static_cast<unsigned long long>(0xffffffffu - static_cast<uint32_t>(s_id[i]));
      best = packed > best ? packed : best;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const unsigned long long other = __shfl_xor_sync(kFull, best, o);
      best = other > best ? other : best;
    }
    if ((tid & 31) == 0) sbest[tid >> 5] = best;
    __syncthreads();
    if (tid == 0) {
      unsigned long long b = 0ull;
      for (int w = 0; w < 8; ++w) b = sbest[w] > b ? sbest[w] : b;
      out_argmax[r] = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(b & 0xffffffffull));
    }
  }
}

struct Lm2PassWs {
  float* scores;
  int32_t* cand_ids;
  float* cand_logits;
};

Lm2PassWs lm_2pass_carve(void* base, size_t* bytes, int rows, int vocab, int K) {
  Carver cv{static_cast<char*>(base)};
  Lm2PassWs w;
  w.scores = cv.take<float>(static_cast<size_t>(rows) * vocab);
  w.cand_ids = cv.take<int32_t>(static_cast<size_t>(rows) * K);
  w.cand_logits = cv.take<float>(static_cast<size_t>(rows) * K);
  if (bytes) *bytes = cv.off;
  return w;
}

// =============================================================================================
// 3B. Certified Rank-32 PCA lm_head Kernels (0.0000 ΔNLL, CUDA-Graph-safe)
// =============================================================================================
constexpr int kLmPca32Rank = 32;

// Pass 1a: Project x[r, hidden] onto orthonormal V_basis [32, hidden] and compute ||x_perp||_2
// plus FP16 rounding + FP32 accumulation safety margin. Grid = rows, Block = 256 (8 warps).
__global__ void __launch_bounds__(256) lm_pca32_project_x_kernel(
    const uint16_t* __restrict__ x, const float* __restrict__ v_basis, float eps_u,
    float* __restrict__ x_proj, float* __restrict__ x_perp, float* __restrict__ x_margin, int hidden) {
  __shared__ float s_wsum[8];
  __shared__ float s_c[kLmPca32Rank];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* xr = x + static_cast<long long>(r) * hidden;

  float xn2 = 0.0f;
  for (int d = tid; d < hidden; d += blockDim.x) {
    const float xv = bf2f(xr[d]);
    xn2 = __fmaf_rn(xv, xv, xn2);
  }
  xn2 = warp_sum(xn2);
  if (lane == 0) s_wsum[wid] = xn2;

  // 8 warps compute 4 rank components each (32 total).
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int comp = wid * 4 + j;
    const float* vr = v_basis + static_cast<long long>(comp) * hidden;
    float acc = 0.0f;
    for (int d = lane; d < hidden; d += 32) {
      acc = __fmaf_rn(bf2f(xr[d]), __ldg(vr + d), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) s_c[comp] = acc;
  }
  __syncthreads();

  if (tid < kLmPca32Rank) {
    x_proj[static_cast<long long>(r) * kLmPca32Rank + tid] = s_c[tid];
  }
  if (tid == 0) {
    float tot_xn2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_xn2 += s_wsum[w];
    float cn2 = 0.0f;
#pragma unroll
    for (int c = 0; c < kLmPca32Rank; ++c) cn2 = __fmaf_rn(s_c[c], s_c[c], cn2);
    const float x_norm = sqrtf(fmaxf(0.0f, tot_xn2));
    const float c_norm = sqrtf(fmaxf(0.0f, cn2));
    x_perp[r] = sqrtf(fmaxf(0.0f, tot_xn2 - cn2));
    x_margin[r] = __fmaf_rn(eps_u, c_norm, 1e-4f * x_norm);
  }
}

// Pass 1b: Score all `vocab` rows via coalesced 64B warp loads of U_f16 [vocab, 32] + r_norm [vocab]
// (~16.8 MiB total, L2-resident on RTX PRO 6000's 128 MiB L2).
// Grid = dim3(min(256, blocks_for(vocab, 8)), rows), Block = 256 (8 warps).
__global__ void __launch_bounds__(256) lm_pca32_score_kernel(
    const uint16_t* __restrict__ u_f16, const float* __restrict__ r_norm,
    const float* __restrict__ x_proj, const float* __restrict__ x_perp,
    const float* __restrict__ x_margin, float* __restrict__ scores, int vocab) {
  __shared__ float s_c[kLmPca32Rank];
  __shared__ float s_perp;
  __shared__ float s_margin;
  const int r = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (tid < kLmPca32Rank) s_c[tid] = x_proj[static_cast<long long>(r) * kLmPca32Rank + tid];
  if (tid == 0) {
    s_perp = x_perp[r];
    s_margin = x_margin[r];
  }
  __syncthreads();

  const float c_lane = s_c[lane];
  const float perp = s_perp;
  const float margin = s_margin;
  const __half* u_h = reinterpret_cast<const __half*>(u_f16);
  float* sc_row = scores + static_cast<long long>(r) * vocab;
  const int v_stride = gridDim.x * 8;
  for (int v = blockIdx.x * 8 + wid; v < vocab; v += v_stride) {
    const float uval = __half2float(__ldg(u_h + static_cast<long long>(v) * kLmPca32Rank + lane));
    const float approx = warp_sum(__fmul_rn(uval, c_lane));
    if (lane == 0) {
      sc_row[v] = __fmaf_rn(__ldg(r_norm + v), perp, approx) + margin;
    }
  }
}

// Predicated GPU exact full-vocab fallback: returns immediately (< 1.5 us) when certified[r] != 0.
// When certified[r] == 0 (rare flat distribution), computes exact FP32 logits into scores[r, 0..V).
template <int FMT>
__global__ void __launch_bounds__(256) lm_pca32_fallback_score_kernel(
    const uint16_t* __restrict__ x, Weight exact_w, const int32_t* __restrict__ certified,
    float* __restrict__ scores, int vocab, int hidden, int use_smem) {
  extern __shared__ uint4 smem_x4[];
  const int r = blockIdx.y;
  if (certified[r] != 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint16_t* xg = x + static_cast<long long>(r) * hidden;
  const uint16_t* xr[1] = {xg};
  bool xvec = aligned_to(xg, 16) && (hidden & 7) == 0;
  if (use_smem) {
    uint16_t* sx = reinterpret_cast<uint16_t*>(smem_x4);
    stage_rows(sx, xg, hidden, 1, hidden);
    xr[0] = sx;
    xvec = true;
  }

  const long long wrow = weight_row_bytes(FMT, hidden);
  const long long srow = scale_row_bytes(FMT, hidden);
  float* sc_row = scores + static_cast<long long>(r) * vocab;
  const int v_stride = gridDim.x * 8;
  for (int v = blockIdx.x * 8 + warp; v < vocab; v += v_stride) {
    const uint8_t* const wp[1] = {static_cast<const uint8_t*>(exact_w.weight) + static_cast<long long>(v) * wrow};
    const uint8_t* const sp[1] = {exact_w.scale ? exact_w.scale + static_cast<long long>(v) * srow : nullptr};
    float acc[1][1] = {{0.0f}};
    row_dot<FMT, 1, 1, kWarp, 2>(xr, xvec, wp, sp, hidden, lane, acc);
    float dot = group_sum<kWarp>(acc[0][0]);
    if constexpr (FMT == kNVFP4) {
      dot = __fmul_rn(dot, exact_w.global_scale);
    } else if constexpr (FMT == kW8A16) {
      dot = __fmul_rn(dot, __ldg(exact_w.row_scale + v));
    }
    if (lane == 0) sc_row[v] = dot;
  }
}

struct LmPca32Ws {
  float* scores;
  int32_t* cand_ids;
  float* cand_logits;
  float* x_proj;
  float* x_perp;
  float* x_margin;
  uint32_t* kth_key;
  int32_t* certified;
};

LmPca32Ws lm_pca32_carve(void* base, size_t* bytes, int rows, int vocab, int K) {
  Carver cv{static_cast<char*>(base)};
  LmPca32Ws w;
  w.scores = cv.take<float>(static_cast<size_t>(rows) * vocab);
  w.cand_ids = cv.take<int32_t>(static_cast<size_t>(rows) * K);
  w.cand_logits = cv.take<float>(static_cast<size_t>(rows) * K);
  w.x_proj = cv.take<float>(static_cast<size_t>(rows) * kLmPca32Rank);
  w.x_perp = cv.take<float>(static_cast<size_t>(rows));
  w.x_margin = cv.take<float>(static_cast<size_t>(rows));
  w.kth_key = cv.take<uint32_t>(static_cast<size_t>(rows));
  w.certified = cv.take<int32_t>(static_cast<size_t>(rows));
  if (bytes) *bytes = cv.off;
  return w;
}

// =============================================================================================
// 4. Exact 0-TV Sampled Speculative Verification (Philox4x32-10 + Leviathan/Chen)
// =============================================================================================
__device__ __forceinline__ uint4 philox4x32_10(uint64_t key, uint64_t ctr_lo, uint64_t ctr_hi) {
  uint32_t c0 = static_cast<uint32_t>(ctr_lo & 0xffffffffull);
  uint32_t c1 = static_cast<uint32_t>(ctr_lo >> 32);
  uint32_t c2 = static_cast<uint32_t>(ctr_hi & 0xffffffffull);
  uint32_t c3 = static_cast<uint32_t>(ctr_hi >> 32);
  uint32_t k0 = static_cast<uint32_t>(key & 0xffffffffull);
  uint32_t k1 = static_cast<uint32_t>(key >> 32);
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
    const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xffffffffull);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xffffffffull);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return make_uint4(c0, c1, c2, c3);
}

// Uniform double in [0.0, 1.0) strictly < 1.0 (53-bit dyadic grid).
__device__ __forceinline__ double philox_u01(uint64_t seed, uint64_t step_idx, uint64_t elem_id) {
  const uint4 r = philox4x32_10(seed, step_idx, elem_id);
  const uint64_t u53 = (static_cast<uint64_t>(r.x) << 21) ^ static_cast<uint64_t>(r.y >> 11);
  return static_cast<double>(u53) * 0x1.0p-53;
}

__global__ void spec_verify_sampled_kernel(const int32_t* __restrict__ target_top_ids,
                                           const float* __restrict__ target_top_logits, int top_m,
                                           const int32_t* __restrict__ draft_tokens, int block_size, SamplingConfig cfg,
                                           int32_t* __restrict__ out_spec, int32_t* __restrict__ out_next_anchor,
                                           const uint8_t* __restrict__ seen_bitmap, int vocab_size) {
  extern __shared__ __align__(8) char sm_spec[];
  double* probs = reinterpret_cast<double*>(sm_spec);
  float* logits = reinterpret_cast<float*>(probs + top_m);
  int32_t* ids = reinterpret_cast<int32_t*>(logits + top_m);

  // Helper: load position `pos` top-M, apply global seen_bitmap + in-block draft_tokens[1..pos]
  // presence penalty, and sort descending.
  auto load_and_sort = [&](int pos) {
    const int32_t* src_id = target_top_ids + static_cast<long long>(pos) * top_m;
    const float* src_lg = target_top_logits + static_cast<long long>(pos) * top_m;
    for (int j = 0; j < top_m; ++j) {
      int32_t id = src_id[j];
      float lg = src_lg[j];
      if (cfg.presence_penalty != 0.0f && id >= 0) {
        bool is_seen = (seen_bitmap != nullptr && id < vocab_size && seen_bitmap[id] != 0u);
        if (!is_seen) {
          for (int p = 1; p <= pos; ++p) {
            if (draft_tokens[p] == id) {
              is_seen = true;
              break;
            }
          }
        }
        if (is_seen) lg -= cfg.presence_penalty;
      }
      ids[j] = id;
      logits[j] = lg;
    }
    // Shell sort descending by logit (ties -> lower id). O(N) if already sorted!
    for (int gap = top_m >> 1; gap > 0; gap >>= 1) {
      for (int i = gap; i < top_m; ++i) {
        const float tl = logits[i];
        const int32_t ti = ids[i];
        int j = i;
        while (j >= gap && lm_pair_better(tl, ti, logits[j - gap], ids[j - gap])) {
          logits[j] = logits[j - gap];
          ids[j] = ids[j - gap];
          j -= gap;
        }
        logits[j] = tl;
        ids[j] = ti;
      }
    }
  };

  // Greedy regime (temperature <= 0): exact deterministic parity with launch_spec_accept_greedy.
  if (cfg.temperature <= 0.0f) {
    for (int pos = 0; pos < block_size; ++pos) {
      load_and_sort(pos);
      const int32_t argmax_id = ids[0];
      out_spec[1 + pos] = argmax_id;
      if (pos >= block_size - 1 || argmax_id != draft_tokens[pos + 1]) {
        out_spec[0] = pos + 1;
        if (out_next_anchor) *out_next_anchor = argmax_id;
        return;
      }
    }
    return;
  }

  // Sampled regime (temperature > 0): exact 0-TV Dirac (q(d) = 1.0) Leviathan/Chen rejection sampling.
  const double inv_t = 1.0 / static_cast<double>(cfg.temperature);

  auto build_target_dist = [&](int pos) -> int {
    load_and_sort(pos);
    int m = (cfg.top_k > 0 && cfg.top_k < top_m) ? cfg.top_k : top_m;
    const double max_l = static_cast<double>(logits[0]);
    double sum_w = 0.0;
    for (int j = 0; j < m; ++j) {
      const double lj = static_cast<double>(logits[j]);
      const double w = isfinite(lj) ? exp((lj - max_l) * inv_t) : 0.0;
      probs[j] = w;
      sum_w += w;
    }
    if (sum_w <= 0.0) {
      probs[0] = 1.0;
      return 1;
    }
    const double inv_sum = 1.0 / sum_w;
    for (int j = 0; j < m; ++j) probs[j] *= inv_sum;

    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
      const double tp = static_cast<double>(cfg.top_p);
      double cum = 0.0;
      int cut = 1;
      for (int j = 0; j < m; ++j) {
        cum += probs[j];
        cut = j + 1;
        if (cum >= tp) break;
      }
      m = cut;
      const double inv_c = (cum > 0.0) ? (1.0 / cum) : 1.0;
      for (int j = 0; j < m; ++j) probs[j] *= inv_c;
    }
    return m;
  };

  auto sample_from = [&](int m, double u, int32_t fallback_id) -> int32_t {
    double cum = 0.0;
    for (int j = 0; j < m; ++j) {
      cum += probs[j];
      if (u < cum) return ids[j];
    }
    for (int j = m - 1; j >= 0; --j) {
      if (probs[j] > 0.0) return ids[j];
    }
    return (m > 0) ? ids[m - 1] : fallback_id;
  };

  for (int pos = 0; pos < block_size - 1; ++pos) {
    const int m = build_target_dist(pos);
    const int32_t d = draft_tokens[pos + 1];
    double p_d = 0.0;
    int d_idx = -1;
    for (int j = 0; j < m; ++j) {
      if (ids[j] == d) {
        p_d = probs[j];
        d_idx = j;
        break;
      }
    }
    const double alpha = fmin(1.0, p_d);
    const double u_acc = philox_u01(cfg.seed, cfg.step_idx, static_cast<uint64_t>(pos) * 2ull);

    if (u_acc < alpha) {
      out_spec[1 + pos] = d;
    } else {
      // Exact Dirac residual: r(d) = 0, r(x != d) = p(x) / (1 - p(d)).
      if (d_idx >= 0) probs[d_idx] = 0.0;
      double z = 0.0;
      for (int j = 0; j < m; ++j) z += probs[j];
      int32_t corr = ids[0];
      if (z > 0.0) {
        const double inv_z = 1.0 / z;
        for (int j = 0; j < m; ++j) probs[j] *= inv_z;
        const double u_res = philox_u01(cfg.seed, cfg.step_idx, static_cast<uint64_t>(pos) * 2ull + 1ull);
        corr = sample_from(m, u_res, ids[0]);
      }
      out_spec[1 + pos] = corr;
      out_spec[0] = pos + 1;
      if (out_next_anchor) *out_next_anchor = corr;
      return;
    }
  }

  // All block_size - 1 drafts accepted -> sample bonus token from target position block_size - 1.
  const int m = build_target_dist(block_size - 1);
  const double u_bonus = philox_u01(cfg.seed, cfg.step_idx, static_cast<uint64_t>(block_size - 1) * 2ull + 1ull);
  const int32_t bonus = sample_from(m, u_bonus, ids[0]);
  out_spec[block_size] = bonus;
  out_spec[0] = block_size;
  if (out_next_anchor) *out_next_anchor = bonus;
}

// =============================================================================================
// 5. FP8 E4M3 KV-Cache QSA Kernels (per-token-head FP32 scales, halves KV VRAM)
// =============================================================================================
constexpr int kQsaFp8MaxHeadDim = 512;
constexpr int kQsaFp8MaxIndexDim = 256;

struct QsaFp8Ws {
  uint16_t* qn;   // [rows, heads, D]
  uint16_t* iq;   // [rows, index_heads, ID]
  float* scores;  // [rows, max_blocks]
  int32_t* sel;   // [rows, budget]
  int32_t* cnt;   // [rows]
  float* probs;   // [rows, heads, max_attend]
};

inline int qsa_fp8_max_blocks(int max_ctx, const QsaConfig& c) {
  return c.budget > 0 ? (max_ctx + c.compress_ratio - 1) / c.compress_ratio : 1;
}
inline int qsa_fp8_max_attend(int max_ctx, const QsaConfig& c) { return c.budget > 0 ? c.budget : max_ctx; }

QsaFp8Ws qsa_fp8_carve(void* base, int rows, int max_ctx, const QsaConfig& c) {
  Carver cv{static_cast<char*>(base)};
  QsaFp8Ws w;
  w.qn = cv.take<uint16_t>(static_cast<size_t>(rows) * c.heads * c.head_dim);
  w.iq = cv.take<uint16_t>(static_cast<size_t>(rows) * (c.index_heads > 0 ? c.index_heads : 1) * c.index_head_dim);
  w.scores = cv.take<float>(static_cast<size_t>(rows) * qsa_fp8_max_blocks(max_ctx, c));
  w.sel = cv.take<int32_t>(static_cast<size_t>(rows) * (c.budget > 0 ? c.budget : 1));
  w.cnt = cv.take<int32_t>(static_cast<size_t>(rows));
  w.probs = cv.take<float>(static_cast<size_t>(rows) * c.heads * qsa_fp8_max_attend(max_ctx, c));
  return w;
}

struct QsaFp8PrepArgs {
  const uint16_t* q_gate;
  const uint16_t* k_new;
  const uint16_t* v_new;
  const uint16_t* index_qk;
  const uint16_t* q_norm_w;
  const uint16_t* k_norm_w;
  const uint16_t* iq_norm_w;
  const uint16_t* ik_norm_w;
  uint8_t* k_cache;
  uint8_t* v_cache;
  float* k_scale;
  float* v_scale;
  uint16_t* ik_cache;
  uint16_t* qn;
  uint16_t* iq;
  const int32_t* dpos;
  const int32_t* mrope_pos;
  const int32_t* d_rope_delta;
  uint8_t* const* kc_tab;
  uint8_t* const* vc_tab;
  float* const* ks_tab;
  float* const* vs_tab;
  uint16_t* const* ikc_tab;
  int pos0, max_ctx;
  int H, KV, D, rot, IH, ID;
  float theta, eps;
  int centered;
};

__device__ __forceinline__ int qsa_fp8_pos(const int32_t* dpos, int pos0, int r) { return (dpos ? *dpos : pos0) + r; }
__device__ __forceinline__ int qsa_fp8_row_pos(const int32_t* dpos, int pos0, int r, int batched) {
  return batched ? dpos[r] : qsa_fp8_pos(dpos, pos0, r);
}
__device__ __forceinline__ bool qsa_fp8_dense(int pos, int budget) { return budget <= 0 || pos + 1 <= budget; }

__device__ __forceinline__ float qsa_fp8_norm_apply(float x, float rinv, const uint16_t* w, int d, int centered) {
  const float n = __fmul_rn(x, rinv);
  if (!w) return rbf(n);
  if (centered) return rbf(__fmul_rn(n, __fadd_rn(1.0f, bf2f(w[d]))));
  return rbf(__fmul_rn(rbf(n), bf2f(w[d])));
}

__global__ void __launch_bounds__(256) qsa_fp8_prep_kernel(QsaFp8PrepArgs a) {
  __shared__ float sm[kQsaFp8MaxHeadDim];
  __shared__ float scratch[32];
  const int slot = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const bool batched = a.kc_tab != nullptr;
  const int pos = qsa_fp8_row_pos(a.dpos, a.pos0, r, batched);
  if (pos < 0 || pos >= a.max_ctx) return;

  uint8_t* const k_cache = batched ? a.kc_tab[r] : a.k_cache;
  uint8_t* const v_cache = batched ? a.vc_tab[r] : a.v_cache;
  float* const k_scale = batched ? a.ks_tab[r] : a.k_scale;
  float* const v_scale = batched ? a.vs_tab[r] : a.v_scale;
  uint16_t* const ik_cache = batched ? (a.ikc_tab ? a.ikc_tab[r] : nullptr) : a.ik_cache;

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
    dst_fp8 = k_cache + (static_cast<long long>(kvh) * a.max_ctx + pos) * a.D;
    dst_sc = k_scale + static_cast<long long>(kvh) * a.max_ctx + pos;
    rope = true;
    to_fp8 = true;
  } else if (slot < a.H + 2 * a.KV) {
    const int kvh = slot - a.H - a.KV;
    src = a.v_new + (static_cast<long long>(r) * a.KV + kvh) * a.D;
    dst_fp8 = v_cache + (static_cast<long long>(kvh) * a.max_ctx + pos) * a.D;
    dst_sc = v_scale + static_cast<long long>(kvh) * a.max_ctx + pos;
    norm = false;
    to_fp8 = true;
  } else if (slot < a.H + 2 * a.KV + a.IH) {
    const int ih = slot - a.H - 2 * a.KV;
    src = a.index_qk + (static_cast<long long>(r) * (a.IH + 1) + ih) * a.ID;
    nw = a.iq_norm_w;
    dst_bf16 = a.iq + (static_cast<long long>(r) * a.IH + ih) * a.ID;
    width = a.ID;
  } else {
    src = a.index_qk + (static_cast<long long>(r) * (a.IH + 1) + a.IH) * a.ID;
    nw = a.ik_norm_w;
    dst_bf16 = ik_cache + static_cast<long long>(pos) * a.ID;
    width = a.ID;
  }

  // V path (no RMSNorm, quantize directly to FP8 E4M3 with per-token-head FP32 scale).
  if (!norm) {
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
    return;
  }

  float ss = 0.0f;
  for (int d = t; d < width; d += 256) {
    const float v = bf2f(src[d]);
    ss = __fmaf_rn(v, v, ss);
  }
  ss = block_sum_serial(ss, scratch);
  const float rinv = rms_scale(ss, width, a.eps);
  for (int d = t; d < width; d += 256) sm[d] = qsa_fp8_norm_apply(bf2f(src[d]), rinv, nw, d, a.centered);
  __syncthreads();

  const int half = a.rot / 2;
  const int32_t rope_delta = a.d_rope_delta ? *a.d_rope_delta : 0;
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
}

__global__ void __launch_bounds__(256) qsa_fp8_score_kernel(const uint16_t* __restrict__ iq,
                                                            const uint16_t* __restrict__ ikc,
                                                            float* __restrict__ scores, int max_blocks,
                                                            const int32_t* __restrict__ dpos, int pos0, int max_ctx,
                                                            int budget, int C, int IH, int ID,
                                                            const uint16_t* const* ikc_tab) {
  const int r = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pos = qsa_fp8_row_pos(dpos, pos0, r, ikc_tab != nullptr);
  if (ikc_tab) ikc = ikc_tab[r];
  if (pos < 0 || pos >= max_ctx || qsa_fp8_dense(pos, budget)) return;
  const int nb = pos / C + 1;
  const int b = blockIdx.x * 8 + warp;
  if (b >= nb) return;
  constexpr int kPer = kQsaFp8MaxIndexDim / 32;
  const int t0 = b * C, t1 = min(b * C + C - 1, pos);
  const float cnt = static_cast<float>(t1 - t0 + 1);
  float kc[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int d = lane + 32 * i;
    float sum = 0.0f;
    if (d < ID)
      for (int tok = t0; tok <= t1; ++tok) sum = __fadd_rn(sum, bf2f(ikc[static_cast<long long>(tok) * ID + d]));
    kc[i] = __fdiv_rn(sum, cnt);
  }
  float score = 0.0f;
  for (int h = 0; h < IH; ++h) {
    const uint16_t* q = iq + (static_cast<long long>(r) * IH + h) * ID;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int d = lane + 32 * i;
      if (d < ID) dot = __fmaf_rn(bf2f(q[d]), kc[i], dot);
    }
    dot = warp_sum(dot);
    score = __fadd_rn(score, fmaxf(dot, 0.0f));
  }
  if (lane == 0) scores[static_cast<long long>(r) * max_blocks + b] = score;
}

__global__ void __launch_bounds__(1024) qsa_fp8_select_kernel(const float* __restrict__ scores, int max_blocks,
                                                              int32_t* __restrict__ sel, int32_t* __restrict__ cnt,
                                                              const int32_t* __restrict__ dpos, int pos0, int max_ctx,
                                                              int budget, int C, int batched) {
  __shared__ unsigned hist[256];
  __shared__ int wsum[32];
  __shared__ unsigned s_prefix, s_mask;
  __shared__ int s_need;
  const int r = blockIdx.x, tid = threadIdx.x;
  const int pos = qsa_fp8_row_pos(dpos, pos0, r, batched);
  if (pos < 0 || pos >= max_ctx) {
    if (tid == 0) cnt[r] = 0;
    return;
  }
  if (qsa_fp8_dense(pos, budget)) {
    if (tid == 0) cnt[r] = pos + 1;
    return;
  }
  const int nb = pos / C + 1, K = budget / C;
  const float* sc = scores + static_cast<long long>(r) * max_blocks;
  auto key_of = [&](int b) -> uint32_t { return b == nb - 1 ? 0xffffffffu : f32_order_key(sc[b]); };
  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_need = K;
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
  int32_t* out = sel + static_cast<long long>(r) * budget;
  int carry_eq = 0, carry_sel = 0;
  for (int base = 0; base < nb; base += blockDim.x) {
    const int b = base + tid;
    const uint32_t k = (b < nb) ? key_of(b) : 0u;
    const int eq = (b < nb && k == T) ? 1 : 0;
    int tot_eq = 0, tot_sel = 0;
    const int eq_rank = carry_eq + pf_block_excl_scan(eq, wsum, tot_eq);
    const int s = (b < nb && (k > T || (eq && eq_rank < take_eq))) ? 1 : 0;
    const int idx = carry_sel + pf_block_excl_scan(s, wsum, tot_sel);
    if (s) {
      for (int i = 0; i < C; ++i) {
        const int tok = b * C + i;
        out[idx * C + i] = (tok <= pos) ? tok : -1;
      }
    }
    carry_eq += tot_eq;
    carry_sel += tot_sel;
  }
  if (tid == 0) cnt[r] = (K - 1) * C + pos % C + 1;
}

__device__ __forceinline__ void load_fp8x8(const uint8_t* p, bool vec8, float (&f)[8]) {
  if (vec8) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 p0 = e4m3x2_to_f2(u.x);
    const float2 p1 = e4m3x2_to_f2(u.x >> 16);
    const float2 p2 = e4m3x2_to_f2(u.y);
    const float2 p3 = e4m3x2_to_f2(u.y >> 16);
    f[0] = p0.x;
    f[1] = p0.y;
    f[2] = p1.x;
    f[3] = p1.y;
    f[4] = p2.x;
    f[5] = p2.y;
    f[6] = p3.x;
    f[7] = p3.y;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = e4m3_to_f_fast(__ldg(p + i));
  }
}

__global__ void __launch_bounds__(256) qsa_fp8_attn_kernel(const uint16_t* __restrict__ qn,
                                                           const uint16_t* __restrict__ q_gate,
                                                           const uint8_t* __restrict__ kc,
                                                           const uint8_t* __restrict__ vc,
                                                           const float* __restrict__ k_scale,
                                                           const float* __restrict__ v_scale,
                                                           const int32_t* __restrict__ sel,
                                                           const int32_t* __restrict__ cnt, float* probs,
                                                           uint16_t* __restrict__ out, const int32_t* __restrict__ dpos,
                                                           int pos0, int max_ctx, int budget, int max_attend, int H,
                                                           int KV, int D, uint8_t* const* kc_tab,
                                                           uint8_t* const* vc_tab, float* const* ks_tab,
                                                           float* const* vs_tab) {
  __shared__ float qs[kQsaFp8MaxHeadDim];
  __shared__ float scratch[32];
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int warps = blockDim.x >> 5;
  const int pos = qsa_fp8_row_pos(dpos, pos0, r, kc_tab != nullptr);
  if (kc_tab) {
    kc = kc_tab[r];
    vc = vc_tab[r];
    k_scale = ks_tab[r];
    v_scale = vs_tab[r];
  }
  if (pos < 0 || pos >= max_ctx) {
    for (int d = t; d < D; d += blockDim.x) out[(static_cast<long long>(r) * H + h) * D + d] = 0;
    return;
  }
  const bool dense = qsa_fp8_dense(pos, budget);
  const int n = dense ? (pos + 1) : cnt[r];
  const int32_t* tl = sel + static_cast<long long>(r) * (budget > 0 ? budget : 1);
  for (int d = t; d < D; d += blockDim.x) qs[d] = bf2f(qn[(static_cast<long long>(r) * H + h) * D + d]);
  __syncthreads();

  const int kvh = h / (H / KV);
  const uint8_t* kb = kc + static_cast<long long>(kvh) * max_ctx * D;
  const uint8_t* vb = vc + static_cast<long long>(kvh) * max_ctx * D;
  const float* ksb = k_scale + static_cast<long long>(kvh) * max_ctx;
  const float* vsb = v_scale + static_cast<long long>(kvh) * max_ctx;
  float* pr = probs + (static_cast<long long>(r) * H + h) * max_attend;
  const float scale = __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(D)));

  float lmax = -__int_as_float(0x7f800000);
  for (int j = warp; j < n; j += warps) {
    const int tok = dense ? j : tl[j];
    const uint8_t* krow = kb + static_cast<long long>(tok) * D;
    const bool vec8 = aligned_to(krow, 8);
    float dot = 0.0f;
    for (int d = lane * 8; d < D; d += 256) {
      float kf[8];
      load_fp8x8(krow + d, vec8, kf);
#pragma unroll
      for (int i = 0; i < 8; ++i) dot = __fmaf_rn(qs[d + i], kf[i], dot);
    }
    dot = warp_sum(dot);
    const float sv = __fmul_rn(__fmul_rn(dot, __ldg(ksb + tok)), scale);
    if (lane == 0) pr[j] = sv;
    lmax = fmaxf(lmax, sv);
  }
  const float m = block_max_serial(lmax, scratch);
  float sum = 0.0f;
  for (int j = t; j < n; j += blockDim.x) {
    const float e = expf(__fsub_rn(pr[j], m));
    pr[j] = e;
    sum = __fadd_rn(sum, e);
  }
  const float total = block_sum_serial(sum, scratch);
  const float inv_total = __fdiv_rn(1.0f, total);
  // Fold v_scale[tok] / total into pr[j] once so the P*V loop does zero v_scale reads per channel.
  for (int j = t; j < n; j += blockDim.x) {
    const int tok = dense ? j : tl[j];
    pr[j] = __fmul_rn(__fmul_rn(pr[j], inv_total), __ldg(vsb + tok));
  }
  __syncthreads();

  const long long grow = static_cast<long long>(r) * H * 2 * D + static_cast<long long>(h) * 2 * D + D;
  for (int d = t; d < D; d += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < n; ++j) {
      const int tok = dense ? j : tl[j];
      acc = __fmaf_rn(pr[j], e4m3_to_f_fast(__ldg(vb + static_cast<long long>(tok) * D + d)), acc);
    }
    const float o = rbf(acc);
    const float sg = rbf(hc_sigmoid(bf2f(q_gate[grow + d])));
    out[(static_cast<long long>(r) * H + h) * D + d] = f2bf(__fmul_rn(o, sg));
  }
}

int qsa_fp8_launch(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new, const uint16_t* index_qk,
                   const uint16_t* q_norm_w, const uint16_t* k_norm_w, const uint16_t* idx_q_norm_w,
                   const uint16_t* idx_k_norm_w, uint8_t* k_cache, uint8_t* v_cache, float* k_scale, float* v_scale,
                   uint16_t* idx_k_cache, uint16_t* out, int32_t* sel_tok_out, int32_t* sel_cnt_out, void* workspace,
                   int rows, int pos0, const int32_t* dpos, int max_ctx, const QsaConfig& c, Stream stream,
                   const int32_t* mrope_pos = nullptr, const int32_t* d_rope_delta = nullptr,
                   uint8_t* const* kc_tab = nullptr, uint8_t* const* vc_tab = nullptr,
                   float* const* ks_tab = nullptr, float* const* vs_tab = nullptr,
                   uint16_t* const* ikc_tab = nullptr, int active_max_pos = -1) {
  const bool batched = kc_tab != nullptr;
  if (batched && (!vc_tab || !ks_tab || !vs_tab || !dpos)) return kInvalid;
  if (!q_gate || !k_new || !v_new || !out || !workspace) return kInvalid;
  if (!batched && (!k_cache || !v_cache || !k_scale || !v_scale)) return kInvalid;
  if (rows <= 0 || max_ctx <= 0) return kInvalid;
  if (!dpos && (pos0 < 0 || pos0 + rows > max_ctx)) return kInvalid;
  if (c.heads <= 0 || c.kv_heads <= 0 || (c.heads % c.kv_heads) != 0) return kInvalid;
  if (c.head_dim <= 0 || c.head_dim > kQsaFp8MaxHeadDim || (c.head_dim % 8) != 0) return kInvalid;
  if (c.rotary_dim < 0 || c.rotary_dim > c.head_dim || (c.rotary_dim % 2) != 0) return kInvalid;
  const bool sparse = c.budget > 0;
  if (sparse) {
    if (!index_qk || (batched ? !ikc_tab : !idx_k_cache) || c.index_heads <= 0 || c.index_head_dim <= 0 ||
        c.index_head_dim > kQsaFp8MaxIndexDim || c.compress_ratio <= 0 || (c.budget % c.compress_ratio) != 0 ||
        c.budget < c.compress_ratio)
      return kInvalid;
  }

  QsaFp8Ws ws = qsa_fp8_carve(workspace, rows, max_ctx, c);
  int32_t* sel = sel_tok_out ? sel_tok_out : ws.sel;
  int32_t* cnt = sel_cnt_out ? sel_cnt_out : ws.cnt;

  QsaFp8PrepArgs pa{};
  pa.q_gate = q_gate;
  pa.k_new = k_new;
  pa.v_new = v_new;
  pa.index_qk = index_qk;
  pa.q_norm_w = q_norm_w;
  pa.k_norm_w = k_norm_w;
  pa.iq_norm_w = idx_q_norm_w;
  pa.ik_norm_w = idx_k_norm_w;
  pa.k_cache = k_cache;
  pa.v_cache = v_cache;
  pa.k_scale = k_scale;
  pa.v_scale = v_scale;
  pa.ik_cache = idx_k_cache;
  pa.qn = ws.qn;
  pa.iq = ws.iq;
  pa.dpos = dpos;
  pa.mrope_pos = mrope_pos;
  pa.d_rope_delta = d_rope_delta;
  pa.kc_tab = kc_tab;
  pa.vc_tab = vc_tab;
  pa.ks_tab = ks_tab;
  pa.vs_tab = vs_tab;
  pa.ikc_tab = ikc_tab;
  pa.pos0 = pos0;
  pa.max_ctx = max_ctx;
  pa.H = c.heads;
  pa.KV = c.kv_heads;
  pa.D = c.head_dim;
  pa.rot = c.rotary_dim;
  pa.IH = sparse ? c.index_heads : 0;
  pa.ID = c.index_head_dim;
  pa.theta = c.rope_theta;
  pa.eps = c.eps;
  pa.centered = c.centered_norm;

  const int slots = c.heads + 2 * c.kv_heads + (sparse ? c.index_heads + 1 : 0);
  qsa_fp8_prep_kernel<<<dim3(slots, rows), 256, 0, stream>>>(pa);

  const int max_blocks = qsa_fp8_max_blocks(max_ctx, c);
  if (sparse && !(active_max_pos >= 0 && active_max_pos + 1 <= c.budget)) {
    // Non-graph launches only score blocks up to the last active token, avoiding tens of thousands
    // of empty CTAs when max_ctx is large (e.g., 1M).
    const int score_blocks =
        (active_max_pos >= 0)
            ? std::max(1, std::min(max_blocks, active_max_pos / c.compress_ratio + 1))
            : (dpos ? max_blocks
                    : std::max(1, std::min(max_blocks, (pos0 + rows + c.compress_ratio - 1) / c.compress_ratio)));
    qsa_fp8_score_kernel<<<dim3(blocks_for(score_blocks, 8), rows), 256, 0, stream>>>(
        ws.iq, idx_k_cache, ws.scores, max_blocks, dpos, pos0, max_ctx, c.budget, c.compress_ratio, c.index_heads,
        c.index_head_dim, ikc_tab);
  }
  qsa_fp8_select_kernel<<<rows, 1024, 0, stream>>>(ws.scores, max_blocks, sel, cnt, dpos, pos0, max_ctx, c.budget,
                                                   sparse ? c.compress_ratio : 1, batched ? 1 : 0);
  qsa_fp8_attn_kernel<<<dim3(c.heads, rows), 256, 0, stream>>>(
      ws.qn, q_gate, k_cache, v_cache, k_scale, v_scale, sel, cnt, ws.probs, out, dpos, pos0, max_ctx, c.budget,
      qsa_fp8_max_attend(max_ctx, c), c.heads, c.kv_heads, c.head_dim, kc_tab, vc_tab, ks_tab, vs_tab);
  return last_error();
}

}  // namespace

// =============================================================================================
// Public Launchers
// =============================================================================================

bool mxf4_device_is_sm120() { return device_is_sm120(); }

int launch_quant_bf16_to_nvfp4(const uint16_t* x_bf16, uint32_t* x_q4, uint32_t* x_s4, float* x_tok_sc, int rows,
                               int K, Stream stream) {
  if (!x_bf16 || !x_q4 || !x_s4 || !x_tok_sc || rows <= 0 || K <= 0 || (K % 64) != 0) return kInvalid;
  quant_bf16_to_nvfp4_kernel<<<rows, 256, 0, stream>>>(x_bf16, x_q4, x_s4, x_tok_sc, K);
  return last_error();
}

int launch_gemm_nvfp4_mxf4_prequant(const uint32_t* x_q4, const uint32_t* x_s4, const float* x_tok_sc, const Weight& w,
                                    uint16_t* y_bf16, float* y_f32, int rows, int N, int K, Stream stream) {
  if (!x_q4 || !x_s4 || !x_tok_sc || !w.weight || !w.scale || (!y_bf16 && !y_f32)) return kInvalid;
  if (w.format != WeightFormat::NVFP4 || rows <= 0 || N <= 0 || K <= 0 || (K % 64) != 0) return kInvalid;
  if ((reinterpret_cast<uintptr_t>(w.weight) & 15u) != 0 || (reinterpret_cast<uintptr_t>(x_q4) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(w.scale) & 3u) != 0 || (reinterpret_cast<uintptr_t>(x_s4) & 3u) != 0) {
    return kInvalid;
  }
  if (!device_is_sm120()) return static_cast<int>(cudaErrorNotSupported);
  const int tiles_m = (rows + kGemmBM - 1) / kGemmBM;
  const int tiles_n = (N + kGemmBN - 1) / kGemmBN;
  const int total_tiles = tiles_m * tiles_n;
  gemm_nvfp4_mxf4_kernel<<<total_tiles, 256, 0, stream>>>(
      x_q4, x_s4, x_tok_sc, static_cast<const uint8_t*>(w.weight), w.scale, w.global_scale, y_bf16, y_f32, rows, N, K,
      tiles_m, tiles_n);
  return last_error();
}

size_t gemm_nvfp4_mxf4_workspace_bytes(int rows, int K) {
  if (rows <= 0 || K <= 0) return 0;
  const int kp = (K + 63) & ~63;
  size_t bytes = 0;
  gemm_mxf4_carve(nullptr, &bytes, rows, kp);
  return bytes;
}

int launch_gemm_nvfp4_mxf4(const uint16_t* x_bf16, const Weight& w, uint16_t* y_bf16, float* y_f32, void* workspace,
                           int rows, int N, int K, Stream stream) {
  if (!x_bf16 || !w.weight || (!y_bf16 && !y_f32) || rows <= 0 || N <= 0 || K <= 0) return kInvalid;
  const bool can_mxf4 = (w.format == WeightFormat::NVFP4) && (w.scale != nullptr) && (rows >= 16) && ((K % 64) == 0) &&
                        (workspace != nullptr) && ((reinterpret_cast<uintptr_t>(workspace) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(w.weight) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(w.scale) & 3u) == 0) && device_is_sm120();
  if (!can_mxf4) {
    if (!y_bf16) return kInvalid;
    return launch_gemv(w, x_bf16, y_bf16, y_f32, rows, N, K, stream);
  }
  GemmMxf4Ws ws = gemm_mxf4_carve(workspace, nullptr, rows, K);
  quant_bf16_to_nvfp4_kernel<<<rows, 256, 0, stream>>>(x_bf16, ws.x_q4, ws.x_s4, ws.x_tok_sc, K);
  const int tiles_m = (rows + kGemmBM - 1) / kGemmBM;
  const int tiles_n = (N + kGemmBN - 1) / kGemmBN;
  const int total_tiles = tiles_m * tiles_n;
  gemm_nvfp4_mxf4_kernel<<<total_tiles, 256, 0, stream>>>(
      ws.x_q4, ws.x_s4, ws.x_tok_sc, static_cast<const uint8_t*>(w.weight), w.scale, w.global_scale, y_bf16, y_f32,
      rows, N, K, tiles_m, tiles_n);
  return last_error();
}

size_t moe_prefill_mxf4_workspace_bytes(int rows, int hidden, int inter, int shared_inter, int top_k, int num_experts) {
  if (rows <= 0 || hidden <= 0 || inter <= 0 || top_k <= 0) return 0;
  size_t mxf4_bytes = 0;
  moe_mxf4_carve(nullptr, &mxf4_bytes, rows, hidden, inter, std::max(0, shared_inter), top_k,
                 std::max(1, num_experts));
  const size_t fb_bytes = moe_workspace_bytes(rows, hidden, inter, std::max(0, shared_inter), top_k);
  return std::max(mxf4_bytes, fb_bytes);
}

int launch_moe_nvfp4_prefill_mxf4_prequant(const uint32_t* x_q4, const uint32_t* x_s4, const float* x_tok_sc,
                                           const uint16_t* x_bf16, const int32_t* picks, const uint16_t* weights,
                                           const ExpertTable& experts, const Weight& shared_gate,
                                           const Weight& shared_up, const Weight& shared_down,
                                           const Weight& shared_expert_gate, uint16_t* out, void* workspace, int rows,
                                           int hidden, int inter, int shared_inter, int top_k, Stream stream) {
  if (!x_q4 || !x_s4 || !x_tok_sc || !picks || !weights || !out || !workspace) return kInvalid;
  if (rows <= 0 || hidden <= 0 || inter <= 0 || top_k <= 0) return kInvalid;
  if ((hidden % 64) != 0 || (inter % 64) != 0) return kInvalid;
  if ((reinterpret_cast<uintptr_t>(x_q4) & 15u) != 0 || (reinterpret_cast<uintptr_t>(x_s4) & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(workspace) & 15u) != 0) {
    return kInvalid;
  }
  if (experts.num_experts <= 0 || experts.num_experts > kMoeMxf4MaxExperts || !experts.gate_w || !experts.gate_s ||
      !experts.gate_gs || !experts.up_w || !experts.up_s || !experts.up_gs || !experts.down_w || !experts.down_s ||
      !experts.down_gs) {
    return kInvalid;
  }
  if (!device_is_sm120()) return static_cast<int>(cudaErrorNotSupported);

  const bool has_shared = (shared_gate.weight != nullptr);
  if (has_shared &&
      (!x_bf16 || !shared_up.weight || !shared_down.weight || !shared_expert_gate.weight || shared_inter <= 0)) {
    return kInvalid;
  }

  const int P = rows * top_k;
  const int E = experts.num_experts;
  const int mt = moe_max_tiles(P, E);
  MoeMxf4Ws ws = moe_mxf4_carve(workspace, nullptr, rows, hidden, inter, has_shared ? shared_inter : 0, top_k, E);

  // 1. Group slots by expert and emit 64-slot tiles.
  const size_t grp_smem = static_cast<size_t>(2 * (E + 1)) * sizeof(int);
  moe_group_tiles_kernel<<<1, 256, grp_smem, stream>>>(picks, P, E, ws.uniq, ws.offsets, ws.pair_slot, ws.tiles,
                                                       ws.num_unique, ws.num_tiles);

  // 2. Stage 1: default to parallel BK=128 Gate+Up -> SwiGLU across inter/64 CTAs (high SM
  // occupancy + simultaneous L2 broadcast of x_q4 across all n_blk slices of each tile) followed by
  // fast in-register dynamic per-slot NVFP4 quantization.  Use fused single-CTA Stage-1 only when
  // inter <= 128 and P >= 8192 (already >= 128 tiles with <= 2 n_blk passes).
  if (inter <= 128 && P >= 8192) {
    moe_mxf4_stage1_fused_kernel<32><<<mt, 256, 0, stream>>>(
        x_q4, x_s4, x_tok_sc, ws.uniq, ws.offsets, ws.pair_slot, ws.tiles, ws.num_tiles, experts, ws.inter_q4,
        ws.inter_s4, ws.inter_tok_sc, top_k, hidden, inter);
  } else {
    moe_mxf4_stage1_kernel<<<dim3(inter / 64, mt), 256, 0, stream>>>(
        x_q4, x_s4, x_tok_sc, ws.uniq, ws.offsets, ws.pair_slot, ws.tiles, ws.num_tiles, experts, ws.inter_bf16, top_k,
        hidden, inter);
    quant_bf16_to_nvfp4_kernel<<<P, 256, 0, stream>>>(ws.inter_bf16, ws.inter_q4, ws.inter_s4, ws.inter_tok_sc, inter);
  }

  // 3. Zero FP32 output accumulator, run Stage 2 Down GEMM + coalesced weighted atomic accumulate.
  const cudaError_t mem_err = cudaMemsetAsync(ws.y_acc, 0, static_cast<size_t>(rows) * hidden * sizeof(float), stream);
  if (mem_err != cudaSuccess) return static_cast<int>(mem_err);

  moe_mxf4_stage2_kernel<<<dim3(blocks_for(hidden, kGemmBN), mt), 256, 0, stream>>>(
      ws.inter_q4, ws.inter_s4, ws.inter_tok_sc, weights, ws.uniq, ws.offsets, ws.pair_slot, ws.tiles, ws.num_tiles,
      experts, ws.y_acc, top_k, hidden, inter);

  // 4. Optional shared expert: REUSE (x_q4, x_s4, x_tok_sc) directly for shared_gate & shared_up!
  if (has_shared) {
    auto is_mxf4_weight = [](const Weight& w) {
      return (w.format == WeightFormat::NVFP4) && (w.scale != nullptr) &&
             ((reinterpret_cast<uintptr_t>(w.weight) & 15u) == 0) &&
             ((reinterpret_cast<uintptr_t>(w.scale) & 3u) == 0);
    };
    int e = is_mxf4_weight(shared_gate)
                ? launch_gemm_nvfp4_mxf4_prequant(x_q4, x_s4, x_tok_sc, shared_gate, ws.sg, nullptr, rows,
                                                  shared_inter, hidden, stream)
                : launch_gemv(shared_gate, x_bf16, ws.sg, nullptr, rows, shared_inter, hidden, stream);
    if (e != 0) return e;
    e = is_mxf4_weight(shared_up)
            ? launch_gemm_nvfp4_mxf4_prequant(x_q4, x_s4, x_tok_sc, shared_up, ws.su, nullptr, rows, shared_inter,
                                              hidden, stream)
            : launch_gemv(shared_up, x_bf16, ws.su, nullptr, rows, shared_inter, hidden, stream);
    if (e != 0) return e;

    if (is_mxf4_weight(shared_down) && ((shared_inter % 64) == 0)) {
      GemmMxf4Ws sh_ws = gemm_mxf4_carve(ws.sh_gemm_ws, nullptr, rows, shared_inter);
      moe_mxf4_swiglu_quant_kernel<<<rows, 256, 0, stream>>>(ws.sg, ws.su, sh_ws.x_q4, sh_ws.x_s4, sh_ws.x_tok_sc,
                                                             shared_inter);
      e = launch_gemm_nvfp4_mxf4_prequant(sh_ws.x_q4, sh_ws.x_s4, sh_ws.x_tok_sc, shared_down, ws.so, nullptr, rows,
                                          hidden, shared_inter, stream);
    } else {
      const long long cnt = static_cast<long long>(rows) * shared_inter;
      moe_mxf4_act_kernel<<<blocks_for(cnt, 256), 256, 0, stream>>>(ws.sg, ws.su, ws.sa, cnt);
      e = launch_gemv(shared_down, ws.sa, ws.so, nullptr, rows, hidden, shared_inter, stream);
    }
    if (e != 0) return e;

    e = launch_prefill_tiny_linear(shared_expert_gate, x_bf16, ws.sgate, rows, 1, hidden, stream);
    if (e != 0) return e;
  }

  // 5. Finalize FP32 accumulator (+ gated shared expert) -> BF16 out.
  const bool fin_vec = ((hidden & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0);
  moe_mxf4_finalize_kernel<<<dim3(blocks_for(fin_vec ? (hidden >> 2) : hidden, 256), rows), 256, 0, stream>>>(
      ws.y_acc, has_shared ? ws.so : nullptr, has_shared ? ws.sgate : nullptr, out, hidden);
  return last_error();
}

int launch_moe_nvfp4_prefill_mxf4(const uint16_t* x, const int32_t* picks, const uint16_t* weights,
                                  const ExpertTable& experts, const Weight& shared_gate, const Weight& shared_up,
                                  const Weight& shared_down, const Weight& shared_expert_gate, uint16_t* out,
                                  void* workspace, int rows, int hidden, int inter, int shared_inter, int top_k,
                                  Stream stream) {
  if (!x || !picks || !weights || !out || !workspace || rows <= 0 || hidden <= 0 || inter <= 0 || top_k <= 0)
    return kInvalid;
  const bool can_mxf4 = (rows >= 16) && ((hidden % 64) == 0) && ((inter % 64) == 0) &&
                        ((reinterpret_cast<uintptr_t>(workspace) & 15u) == 0) &&
                        (experts.num_experts > 0) && (experts.num_experts <= kMoeMxf4MaxExperts) &&
                        experts.gate_w && experts.gate_s && experts.gate_gs && experts.up_w && experts.up_s &&
                        experts.up_gs && experts.down_w && experts.down_s && experts.down_gs && device_is_sm120();
  if (!can_mxf4) {
    return launch_moe_nvfp4_forward(x, picks, weights, experts, shared_gate, shared_up, shared_down,
                                    shared_expert_gate, out, workspace, rows, hidden, inter, shared_inter, top_k,
                                    stream);
  }

  const bool has_shared = (shared_gate.weight != nullptr);
  if (has_shared && (!shared_up.weight || !shared_down.weight || !shared_expert_gate.weight || shared_inter <= 0))
    return kInvalid;

  MoeMxf4Ws ws =
      moe_mxf4_carve(workspace, nullptr, rows, hidden, inter, has_shared ? shared_inter : 0, top_k, experts.num_experts);

  // Quantize x ONCE and reuse across routed Stage-1 + shared_gate + shared_up!
  quant_bf16_to_nvfp4_kernel<<<rows, 256, 0, stream>>>(x, ws.x_q4, ws.x_s4, ws.x_tok_sc, hidden);

  return launch_moe_nvfp4_prefill_mxf4_prequant(ws.x_q4, ws.x_s4, ws.x_tok_sc, x, picks, weights, experts, shared_gate,
                                                shared_up, shared_down, shared_expert_gate, out, workspace, rows,
                                                hidden, inter, shared_inter, top_k, stream);
}

int launch_prefill_tiny_linear(const Weight& w, const uint16_t* x, uint16_t* y, int rows, int n, int k, Stream stream,
                               float* y_f32) {
  if (!w.weight || !x || (!y && !y_f32) || rows <= 0 || n <= 0 || k <= 0) return kInvalid;
  if (w.format == WeightFormat::MXFP8 && (!w.scale || (k % 32) != 0)) return kInvalid;
  if (w.format == WeightFormat::NVFP4 && (!w.scale || (k % 16) != 0)) return kInvalid;
  if (w.format == WeightFormat::W8A16 && !w.row_scale) return kInvalid;

  if (n > 32 || (rows < 32 && y != nullptr)) {
    if (!y) return kInvalid;
    return launch_gemv(w, x, y, y_f32, rows, n, k, stream);
  }

  switch (w.format) {
    case WeightFormat::BF16:
      return launch_tiny_fmt<kBF16>(w, x, y, y_f32, rows, n, k, stream);
    case WeightFormat::MXFP8:
      return launch_tiny_fmt<kMXFP8>(w, x, y, y_f32, rows, n, k, stream);
    case WeightFormat::NVFP4:
      return launch_tiny_fmt<kNVFP4>(w, x, y, y_f32, rows, n, k, stream);
    case WeightFormat::W8A16:
      return launch_tiny_fmt<kW8A16>(w, x, y, y_f32, rows, n, k, stream);
    default:
      return kInvalid;
  }
}

size_t gdn_prefill_tc_workspace_bytes(int rows, int num_k_heads, int num_v_heads) {
  if (rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0) return 0;
  size_t bytes = 0;
  gdn_tc_carve(nullptr, &bytes, rows, num_k_heads, num_v_heads, device_gdn_macro_chunks());
  return bytes;
}

int launch_gdn_prefill_tc(const uint16_t* qkv, const uint16_t* z, const uint16_t* b, const uint16_t* a,
                          uint16_t* conv_tail, const void* conv_w, const float* a_log, const float* dt_bias,
                          const void* norm_w, float eps, float* state, uint16_t* out, void* workspace, int rows,
                          int num_k_heads, int num_v_heads, int gate_sigmoid, int flags, Stream stream) {
  if (!qkv || !z || !b || !a || !conv_tail || !conv_w || !a_log || !dt_bias || !norm_w || !state || !out || !workspace)
    return kInvalid;
  if (rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0) return kInvalid;

  static const bool smem_ok = [] {
    return cudaFuncSetAttribute(gdn_tc_chunk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(kGdnTcChunkSmem)) == cudaSuccess;
  }();
  if (!smem_ok) return static_cast<int>(cudaErrorInvalidConfiguration);

  const int NK = num_k_heads, NV = num_v_heads;
  const int C = 2 * NK * kGdnDK + NV * kGdnDV;
  const int macro_chunks = device_gdn_macro_chunks();
  const int macro_cap = macro_chunks * kGdnC;
  GdnTcWs ws = gdn_tc_carve(workspace, nullptr, rows, NK, NV, macro_chunks);

  for (int row0 = 0; row0 < rows; row0 += macro_cap) {
    const int mr = std::min(macro_cap, rows - row0);
    const int nchunks = (mr + kGdnC - 1) / kGdnC;
    const uint16_t* qkv_p = qkv + static_cast<size_t>(row0) * C;
    const uint16_t* z_p = z + static_cast<size_t>(row0) * NV * kGdnDV;
    const uint16_t* b_p = b + static_cast<size_t>(row0) * NV;
    const uint16_t* a_p = a + static_cast<size_t>(row0) * NV;
    uint16_t* out_p = out + static_cast<size_t>(row0) * NV * kGdnDV;

    GdnTcArgs ar{qkv_p, b_p, a_p, conv_tail, conv_w, a_log, dt_bias, mr, NK, NV, flags};
    gdn_tc_chunk_kernel<<<dim3(nchunks, NV), 256, kGdnTcChunkSmem, stream>>>(ar, ws);
    gdn_tc_conv_tail_kernel<<<blocks_for(C, 256), 256, 0, stream>>>(qkv_p, conv_tail, mr, C);
    gdn_tc_scan_kernel<<<dim3(kGdnDV / 32, NV), 256, 0, stream>>>(ws, state, mr, NK, NV);
    gdn_tc_out_kernel<<<dim3(mr, NV), kGdnDV, 0, stream>>>(ws.o, z_p, norm_w, eps, out_p, NV, gate_sigmoid, flags);
  }
  return last_error();
}

int launch_quantize_lm_1bit(const Weight& lm_head, LmHeadSignSketch& out, int vocab, int hidden, Stream stream) {
  if (!lm_head.weight || !out.bits || !out.row_norms || vocab <= 0 || hidden <= 0 || (hidden % 32) != 0)
    return kInvalid;
  if ((lm_head.format == WeightFormat::MXFP8 || lm_head.format == WeightFormat::NVFP4) && !lm_head.scale)
    return kInvalid;
  if (lm_head.format == WeightFormat::W8A16 && !lm_head.row_scale) return kInvalid;

  out.vocab = vocab;
  out.hidden = hidden;
  const unsigned grid = blocks_for(vocab, 8);
  switch (lm_head.format) {
    case WeightFormat::BF16:
      quantize_lm_1bit_kernel<kBF16><<<grid, 256, 0, stream>>>(lm_head, out.bits, out.row_norms, vocab, hidden);
      break;
    case WeightFormat::MXFP8:
      quantize_lm_1bit_kernel<kMXFP8><<<grid, 256, 0, stream>>>(lm_head, out.bits, out.row_norms, vocab, hidden);
      break;
    case WeightFormat::NVFP4:
      quantize_lm_1bit_kernel<kNVFP4><<<grid, 256, 0, stream>>>(lm_head, out.bits, out.row_norms, vocab, hidden);
      break;
    case WeightFormat::W8A16:
      quantize_lm_1bit_kernel<kW8A16><<<grid, 256, 0, stream>>>(lm_head, out.bits, out.row_norms, vocab, hidden);
      break;
    default:
      return kInvalid;
  }
  return last_error();
}

size_t lm_head_2pass_workspace_bytes(int rows, int vocab, int top_k_cands) {
  if (rows <= 0 || vocab <= 0 || top_k_cands <= 0) return 0;
  const int K = std::min(std::min(top_k_cands, vocab), kLmMaxSortK);
  size_t bytes = 0;
  lm_2pass_carve(nullptr, &bytes, rows, vocab, K);
  return bytes;
}

int launch_lm_head_2pass(const uint16_t* x, const Weight& exact_lm_head, const LmHeadSignSketch& sketch,
                         int32_t* out_top_ids, float* out_top_logits, int32_t* out_argmax, void* workspace, int rows,
                         int vocab, int hidden, int top_cands, Stream stream, int out_top_m) {
  if (!x || !exact_lm_head.weight || !sketch.bits || !sketch.row_norms || !workspace) return kInvalid;
  if (rows <= 0 || vocab <= 0 || hidden <= 0 || (hidden % 32) != 0 || top_cands <= 0 || out_top_m <= 0)
    return kInvalid;
  if (sketch.vocab != vocab || sketch.hidden != hidden) return kInvalid;
  if ((exact_lm_head.format == WeightFormat::MXFP8 || exact_lm_head.format == WeightFormat::NVFP4) &&
      !exact_lm_head.scale)
    return kInvalid;
  if (exact_lm_head.format == WeightFormat::W8A16 && !exact_lm_head.row_scale) return kInvalid;

  const int K = std::min(std::min(top_cands, vocab), kLmMaxSortK);
  Lm2PassWs ws = lm_2pass_carve(workspace, nullptr, rows, vocab, K);

  // Pass 1a: 1-bit sign sketch scoring with full-precision 4-bit nibble LUT (16 KB FP32 or 32 KB FP16).
  const int cta_x = std::min<int>(256, static_cast<int>(blocks_for(vocab, 8)));
  for (int k0 = 0; k0 < hidden; k0 += kLmChunkH) {
    const int chunk_h = std::min(kLmChunkH, hidden - k0);
    const bool first_k = (k0 == 0);
    const bool last_k = (k0 + chunk_h >= hidden);
    if (rows == 1) {
      lm_sketch_score_r1_kernel<<<cta_x, 256, 0, stream>>>(x, sketch.bits, sketch.row_norms, ws.scores, vocab, hidden,
                                                           k0, chunk_h, first_k, last_k);
    } else {
      const unsigned rblocks = blocks_for(rows, 4);
      lm_sketch_score_r4_kernel<<<dim3(cta_x, rblocks), 256, 0, stream>>>(
          x, sketch.bits, sketch.row_norms, ws.scores, rows, vocab, hidden, k0, chunk_h, first_k, last_k);
    }
  }

  // Pass 1b: Exact 4-pass radix select of top-K candidates per row.
  lm_sketch_select_topk_kernel<<<rows, 1024, 0, stream>>>(ws.scores, ws.cand_ids, vocab, K);

  // Pass 2: Exact dot products on ONLY the K selected candidate rows.
  const int ldk = (hidden + 7) & ~7;
  const size_t smem_x = static_cast<size_t>(ldk) * sizeof(uint16_t);
  const int use_smem = smem_x <= static_cast<size_t>(kMaxSmemX) ? 1 : 0;
  const dim3 grid2(blocks_for(K, 8), rows);
  switch (exact_lm_head.format) {
    case WeightFormat::BF16:
      lm_head_exact_cands_kernel<kBF16><<<grid2, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.cand_ids, ws.cand_logits, K, hidden, use_smem);
      break;
    case WeightFormat::MXFP8:
      lm_head_exact_cands_kernel<kMXFP8><<<grid2, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.cand_ids, ws.cand_logits, K, hidden, use_smem);
      break;
    case WeightFormat::NVFP4:
      lm_head_exact_cands_kernel<kNVFP4><<<grid2, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.cand_ids, ws.cand_logits, K, hidden, use_smem);
      break;
    case WeightFormat::W8A16:
      lm_head_exact_cands_kernel<kW8A16><<<grid2, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.cand_ids, ws.cand_logits, K, hidden, use_smem);
      break;
    default:
      return kInvalid;
  }

  // Pass 3: Sort K exact candidates descending and emit top-M (stride = out_top_m) + BF16-parity argmax.
  int n_pow2 = 1;
  while (n_pow2 < K) n_pow2 <<= 1;
  lm_head_sort_topm_kernel<<<rows, 256, 0, stream>>>(ws.cand_ids, ws.cand_logits, out_top_ids, out_top_logits,
                                                     out_argmax, K, out_top_m, n_pow2);
  return last_error();
}

size_t lm_head_pca32_workspace_bytes(int rows, int vocab, int top_k_cands) {
  if (rows <= 0 || vocab <= 0 || top_k_cands <= 0) return 0;
  const int K = std::min(std::min(top_k_cands, vocab), kLmMaxSortK);
  size_t bytes = 0;
  lm_pca32_carve(nullptr, &bytes, rows, vocab, K);
  return bytes;
}

int launch_lm_head_pca32(const uint16_t* x, const Weight& exact_lm_head, const LmHeadPca32& pca,
                         int32_t* out_top_ids, float* out_top_logits, int32_t* out_argmax, void* workspace, int rows,
                         int vocab, int hidden, int top_cands, Stream stream, int out_top_m, bool need_topm) {
  if (!x || !exact_lm_head.weight || !pca.u_f16 || !pca.v_basis || !pca.r_norm || !workspace) return kInvalid;
  if (rows <= 0 || vocab <= 0 || hidden <= 0 || top_cands <= 0 || out_top_m <= 0) return kInvalid;
  if (pca.vocab != vocab || pca.hidden != hidden) return kInvalid;
  if ((exact_lm_head.format == WeightFormat::MXFP8 || exact_lm_head.format == WeightFormat::NVFP4) &&
      !exact_lm_head.scale)
    return kInvalid;
  if (exact_lm_head.format == WeightFormat::W8A16 && !exact_lm_head.row_scale) return kInvalid;

  const int K = std::min(std::min(top_cands, vocab), kLmMaxSortK);
  LmPca32Ws ws = lm_pca32_carve(workspace, nullptr, rows, vocab, K);

  // Pass 1a: Project x[rows, hidden] onto V_basis [32, hidden] and compute ||x_perp||_2 + safety margin.
  lm_pca32_project_x_kernel<<<rows, 256, 0, stream>>>(x, pca.v_basis, pca.eps_u, ws.x_proj, ws.x_perp, ws.x_margin,
                                                      hidden);

  // Pass 1b: Score all `vocab` rows via L2-resident U_f16 [vocab, 32] + r_norm [vocab] (~16.8 MiB).
  const int cta_x = std::min<int>(256, static_cast<int>(blocks_for(vocab, 8)));
  lm_pca32_score_kernel<<<dim3(cta_x, rows), 256, 0, stream>>>(pca.u_f16, pca.r_norm, ws.x_proj, ws.x_perp,
                                                               ws.x_margin, ws.scores, vocab);

  // Pass 1c: Radix-select top-K upper-bound candidates and record the K-th upper-bound key.
  lm_sketch_select_topk_kernel<<<rows, 1024, 0, stream>>>(ws.scores, ws.cand_ids, vocab, K, ws.kth_key);

  // Pass 2: Exact dot products on ONLY the K selected candidate rows.
  const int ldk = (hidden + 7) & ~7;
  const size_t smem_x = static_cast<size_t>(ldk) * sizeof(uint16_t);
  const int use_smem = smem_x <= static_cast<size_t>(kMaxSmemX) ? 1 : 0;
  const dim3 grid2(blocks_for(K, 8), rows);
  switch (exact_lm_head.format) {
    case WeightFormat::BF16:
      lm_head_exact_cands_kernel<kBF16><<<grid2, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.cand_ids, ws.cand_logits, K, hidden, use_smem);
      break;
    case WeightFormat::MXFP8:
      lm_head_exact_cands_kernel<kMXFP8><<<grid2, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.cand_ids, ws.cand_logits, K, hidden, use_smem);
      break;
    case WeightFormat::NVFP4:
      lm_head_exact_cands_kernel<kNVFP4><<<grid2, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.cand_ids, ws.cand_logits, K, hidden, use_smem);
      break;
    case WeightFormat::W8A16:
      lm_head_exact_cands_kernel<kW8A16><<<grid2, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.cand_ids, ws.cand_logits, K, hidden, use_smem);
      break;
    default:
      return kInvalid;
  }

  // Pass 3: Sort K exact candidates, emit top-M + BF16-parity argmax, and certify exactness on GPU.
  int n_pow2 = 1;
  while (n_pow2 < K) n_pow2 <<= 1;
  const int check_idx = need_topm ? (std::min(out_top_m, K) - 1) : 0;
  lm_head_sort_topm_kernel<<<rows, 256, 0, stream>>>(ws.cand_ids, ws.cand_logits, out_top_ids, out_top_logits,
                                                     out_argmax, K, out_top_m, n_pow2, ws.kth_key, check_idx, vocab,
                                                     ws.certified);

  // Pass 4 (Zero-sync CUDA-Graph-safe predicated exact fallback):
  // Immediately returns (< 1.5 us) for every certified row; evaluates exact full-vocab lm_head
  // ONLY for uncertified rows, guaranteeing 0.0000 ΔNLL even on flat distributions.
  const int fb_cta_x = std::min<int>(512, static_cast<int>(blocks_for(vocab, 8)));
  const dim3 fb_grid(fb_cta_x, rows);
  switch (exact_lm_head.format) {
    case WeightFormat::BF16:
      lm_pca32_fallback_score_kernel<kBF16><<<fb_grid, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.certified, ws.scores, vocab, hidden, use_smem);
      break;
    case WeightFormat::MXFP8:
      lm_pca32_fallback_score_kernel<kMXFP8><<<fb_grid, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.certified, ws.scores, vocab, hidden, use_smem);
      break;
    case WeightFormat::NVFP4:
      lm_pca32_fallback_score_kernel<kNVFP4><<<fb_grid, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.certified, ws.scores, vocab, hidden, use_smem);
      break;
    case WeightFormat::W8A16:
      lm_pca32_fallback_score_kernel<kW8A16><<<fb_grid, 256, use_smem ? smem_x : 0, stream>>>(
          x, exact_lm_head, ws.certified, ws.scores, vocab, hidden, use_smem);
      break;
    default:
      return kInvalid;
  }

  const int fb_k = std::min(K, std::max(out_top_m, 32));
  int fb_pow2 = 1;
  while (fb_pow2 < fb_k) fb_pow2 <<= 1;
  lm_sketch_select_topk_kernel<<<rows, 1024, 0, stream>>>(ws.scores, ws.cand_ids, vocab, fb_k, nullptr,
                                                          ws.cand_logits, ws.certified);
  lm_head_sort_topm_kernel<<<rows, 256, 0, stream>>>(ws.cand_ids, ws.cand_logits, out_top_ids, out_top_logits,
                                                     out_argmax, fb_k, out_top_m, fb_pow2, nullptr, 0, vocab, nullptr,
                                                     ws.certified);
  return last_error();
}

int launch_spec_verify_sampled(const int32_t* target_top_ids, const float* target_top_logits, int top_m,
                               const int32_t* draft_tokens, const float* draft_probs, int block_size,
                               const SamplingConfig& cfg, int32_t* out_spec, Stream stream, int32_t* out_next_anchor,
                               const uint8_t* seen_bitmap, int vocab_size) {
  if (!target_top_ids || !target_top_logits || !draft_tokens || !out_spec) return kInvalid;
  if (draft_probs != nullptr) return kInvalid;  // strictly exact Dirac point-mass q(d) = 1.0
  if (top_m <= 0 || top_m > 2048 || block_size <= 0) return kInvalid;
  if (seen_bitmap != nullptr && vocab_size <= 0) return kInvalid;
  const size_t smem = static_cast<size_t>(top_m) * (sizeof(double) + sizeof(float) + sizeof(int32_t)) + 32;
  spec_verify_sampled_kernel<<<1, 1, smem, stream>>>(target_top_ids, target_top_logits, top_m, draft_tokens, block_size,
                                                     cfg, out_spec, out_next_anchor, seen_bitmap, vocab_size);
  return last_error();
}

int launch_qsa_step_fp8(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new, const uint16_t* index_qk,
                        const uint16_t* q_norm_w, const uint16_t* k_norm_w, const uint16_t* idx_q_norm_w,
                        const uint16_t* idx_k_norm_w, uint8_t* k_cache, uint8_t* v_cache, float* k_scale,
                        float* v_scale, uint16_t* idx_k_cache, uint16_t* out, int32_t* sel_tok_out,
                        int32_t* sel_cnt_out, void* workspace, int rows, int pos0, int max_ctx, const QsaConfig& cfg,
                        Stream stream, const int32_t* mrope_pos, const int32_t* d_rope_delta) {
  return qsa_fp8_launch(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w, k_cache,
                        v_cache, k_scale, v_scale, idx_k_cache, out, sel_tok_out, sel_cnt_out, workspace, rows, pos0,
                        nullptr, max_ctx, cfg, stream, mrope_pos, d_rope_delta);
}

int launch_qsa_decode_devpos_fp8(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                                 const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                                 const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint8_t* k_cache,
                                 uint8_t* v_cache, float* k_scale, float* v_scale, uint16_t* idx_k_cache,
                                 uint16_t* out, void* workspace, const int32_t* d_pos, int max_ctx,
                                 const QsaConfig& cfg, Stream stream, const int32_t* d_rope_delta) {
  if (!d_pos) return kInvalid;
  return qsa_fp8_launch(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w, k_cache,
                        v_cache, k_scale, v_scale, idx_k_cache, out, nullptr, nullptr, workspace, 1, 0, d_pos, max_ctx,
                        cfg, stream, nullptr, d_rope_delta);
}

int launch_qsa_verify_devpos_fp8(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                                 const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                                 const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint8_t* k_cache,
                                 uint8_t* v_cache, float* k_scale, float* v_scale, uint16_t* idx_k_cache,
                                 uint16_t* out, void* workspace, const int32_t* d_pos, int rows, int max_ctx,
                                 const QsaConfig& cfg, Stream stream, const int32_t* d_rope_delta) {
  if (!d_pos || rows <= 0) return kInvalid;
  return qsa_fp8_launch(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w, k_cache,
                        v_cache, k_scale, v_scale, idx_k_cache, out, nullptr, nullptr, workspace, rows, 0, d_pos,
                        max_ctx, cfg, stream, nullptr, d_rope_delta);
}

int launch_qsa_decode_batched_fp8(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                                  const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                                  const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w,
                                  uint8_t* const* k_caches, uint8_t* const* v_caches, float* const* k_scales,
                                  float* const* v_scales, uint16_t* const* idx_k_caches, uint16_t* out,
                                  void* workspace, const int32_t* d_positions, int batch, int max_ctx,
                                  const QsaConfig& cfg, Stream stream, int active_max_pos) {
  if (!d_positions || !k_caches || !v_caches || !k_scales || !v_scales || batch <= 0 || batch > 65535) return kInvalid;
  return qsa_fp8_launch(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w, nullptr,
                        nullptr, nullptr, nullptr, nullptr, out, nullptr, nullptr, workspace, batch, 0, d_positions,
                        max_ctx, cfg, stream, nullptr, nullptr, k_caches, v_caches, k_scales, v_scales, idx_k_caches,
                        active_max_pos);
}

}  // namespace bf::qwen4
