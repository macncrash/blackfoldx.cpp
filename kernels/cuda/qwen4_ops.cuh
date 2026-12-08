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
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "blackfold/qwen4_kernels.hpp"

namespace bf::qwen4::dev {

constexpr int kWarp = 32;
constexpr unsigned kFull = 0xffffffffu;

// Weight formats understood by row_dot (must match bf::qwen4::WeightFormat in qwen4_kernels.hpp).
enum Fmt : int { kBF16 = 0, kMXFP8 = 1, kNVFP4 = 2, kW8A16 = 3 };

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

// Branchless decoders for the inner dot loops.
//
// e4m3x2_to_f2: two E4M3 codes (low byte = first) -> two floats via the packed f16x2 hardware
// convert (cvt.rn.f16x2.e4m3x2 on sm_89+; every E4M3 value is exact in FP16 and FP32).
__device__ __forceinline__ float2 e4m3x2_to_f2(uint32_t two_codes) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two_codes & 0xffffu), __NV_E4M3);
  return __half22float2(__half2(h));
}
__device__ __forceinline__ float e4m3_to_f_fast(uint32_t code) { return e4m3x2_to_f2(code & 0xffu).x; }

// 2 * fp4_to_f(code), branchless: |2v| in {0,1,2,3,4,6,8,12} is a 4-bit integer packed in a
// register LUT, turned into a float with the 2^23 magic add (exact), sign OR-ed in.  Callers fold
// the 1/2 into the (exact, power-of-two) block scale: (sum x * 2v) * (s / 2) == (sum x * v) * s.
__device__ __forceinline__ float fp4_to_f2x(uint32_t code) {
  const uint32_t mag = (0xC8643210u >> ((code & 7u) << 2)) & 15u;
  const float v = __fsub_rn(__uint_as_float(0x4B000000u | mag), 8388608.0f);
  return __uint_as_float(__float_as_uint(v) | ((code & 8u) << 28));
}

// ---------------------------------------------------------------------------------------------
// Programmatic dependent launch (griddepcontrol).  Both are no-ops when the kernel was not
// launched with cudaLaunchAttributeProgrammaticStreamSerialization.  pdl_wait() blocks until the
// preceding grid has completed and its writes are visible: call it before reading activations
// produced upstream and before writing any output.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
// Warm L2 with a weight line before the dependency wait (weights never depend on upstream work).
__device__ __forceinline__ void prefetch_l2(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
#else
  (void)p;
#endif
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

// Eight consecutive BF16 values from read-only global memory; `vec` selects one 16-byte load.
__device__ __forceinline__ void load_bf16x8(const uint16_t* p, bool vec, float (&f)[8]) {
  if (vec) {
    unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(p)), f);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = bf2f(__ldg(p + i));
  }
}

// Eight consecutive BF16 activations through a generic pointer (shared or global memory).
__device__ __forceinline__ void load_x8(const uint16_t* p, bool vec, float (&f)[8]) {
  if (vec) {
    unpack_bf16x8(*reinterpret_cast<const uint4*>(p), f);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = bf2f(p[i]);
  }
}

// 16 streamed weight bytes: read-only, not allocated in L1, 256-byte L2 sector prefetch.
__device__ __forceinline__ uint4 ld_stream16(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
#else
  return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

// `nbytes` (8 or 16) weight bytes at p; bytes past nbytes are zero.  vec: p is 16-byte aligned.
__device__ __forceinline__ uint4 ld_chunk(const uint8_t* p, int nbytes, bool vec) {
  if (vec && nbytes == 16) return ld_stream16(p);
  uint32_t b[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) b[i] = i < nbytes ? uint32_t(__ldg(p + i)) : 0u;
  uint4 r;
  r.x = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24);
  r.y = b[4] | (b[5] << 8) | (b[6] << 16) | (b[7] << 24);
  r.z = b[8] | (b[9] << 8) | (b[10] << 16) | (b[11] << 24);
  r.w = b[12] | (b[13] << 8) | (b[14] << 16) | (b[15] << 24);
  return r;
}

__device__ __forceinline__ bool aligned_to(const void* p, uintptr_t bytes) {
  return (reinterpret_cast<uintptr_t>(p) & (bytes - 1)) == 0;
}

// ---------------------------------------------------------------------------------------------
// Group-of-lanes dot product of NW weight rows against MR activation rows.
//
// The K axis is cut into 16-byte weight chunks:
//   BF16 : 8 values                 MXFP8: 16 E4M3 + UE8M0 s[c/2]   (K % 32 == 0)
//   W8A16: 16 int8 (row scale later) NVFP4: 32 E2M1 + E4M3 s[2c], s[2c+1]  (K % 16 == 0; a
//          trailing 16-value block when K % 32 == 16 forms a half chunk)
// A group of G lanes works on one output column; lane `sub` owns chunks sub, sub + G, ... and
// accumulates them in increasing k with fmaf (NVFP4: each 16-block is summed from zero, then
// acc = fma(block, scale, acc)); BF16 / W8A16 elements past the last whole chunk go to lane
// (k - tail_start) % G.  U chunks per lane are loaded before any is consumed so 16*U*NW bytes per
// lane are in flight.  The caller reduces acc over the G lanes (group_sum) and applies the
// global / row scale.  Nothing here depends on MR, on how many rows are valid, on U, or on pointer
// alignment / where x lives, so M = W and M = 1 launches produce identical bits.
// xr[m]: activation row m (shared or global memory); xvec: every xr[m] is 16-byte aligned.
// ---------------------------------------------------------------------------------------------
template <int FMT>
struct ChunkGeom {
  static constexpr int elems = FMT == kBF16 ? 8 : (FMT == kNVFP4 ? 32 : 16);
};

template <int FMT, int MR>
__device__ __forceinline__ void consume_chunk(const uint4 wv, uint32_t sbits, int c, bool full,
                                              const uint16_t* const (&xr)[MR], bool xvec, float (&acc)[MR]) {
  if constexpr (FMT == kBF16) {
    float wf[8];
    unpack_bf16x8(wv, wf);
#pragma unroll
    for (int m = 0; m < MR; ++m) {
      float xf[8];
      load_x8(xr[m] + c * 8, xvec, xf);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[m] = fmaf(xf[i], wf[i], acc[m]);
    }
  } else if constexpr (FMT == kW8A16) {
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    float wf[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
      wf[i] = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(words[i >> 2] >> (8 * (i & 3)))));
#pragma unroll
    for (int m = 0; m < MR; ++m) {
      float xf[8], xg[8];
      load_x8(xr[m] + c * 16, xvec, xf);
      load_x8(xr[m] + c * 16 + 8, xvec, xg);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[m] = fmaf(xf[i], wf[i], acc[m]);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[m] = fmaf(xg[i], wf[8 + i], acc[m]);
    }
  } else if constexpr (FMT == kMXFP8) {
    const float sc = ue8m0_to_f(sbits & 0xffu);
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    float wf[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 p = e4m3x2_to_f2(words[i >> 1] >> (16 * (i & 1)));
      wf[2 * i] = __fmul_rn(p.x, sc);  // exact: power-of-two scale
      wf[2 * i + 1] = __fmul_rn(p.y, sc);
    }
#pragma unroll
    for (int m = 0; m < MR; ++m) {
      float xf[8], xg[8];
      load_x8(xr[m] + c * 16, xvec, xf);
      load_x8(xr[m] + c * 16 + 8, xvec, xg);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[m] = fmaf(xf[i], wf[i], acc[m]);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[m] = fmaf(xg[i], wf[8 + i], acc[m]);
    }
  } else {
    // Block scales with the fp4 1/2 folded in (exact).
    const float2 sp = e4m3x2_to_f2(sbits);
    const float sa = __fmul_rn(sp.x, 0.5f), sb = __fmul_rn(sp.y, 0.5f);
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      if (blk == 1 && !full) break;
      float wf[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t byte = (words[2 * blk + (i >> 2)] >> (8 * (i & 3))) & 0xffu;
        wf[2 * i] = fp4_to_f2x(byte & 15u);
        wf[2 * i + 1] = fp4_to_f2x(byte >> 4);
      }
      const int k0 = c * 32 + blk * 16;
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        float xf[8], xg[8];
        load_x8(xr[m] + k0, xvec, xf);
        load_x8(xr[m] + k0 + 8, xvec, xg);
        float p = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) p = fmaf(xf[i], wf[i], p);
#pragma unroll
        for (int i = 0; i < 8; ++i) p = fmaf(xg[i], wf[8 + i], p);
        acc[m] = fmaf(p, blk == 0 ? sa : sb, acc[m]);
      }
    }
  }
}

template <int FMT, int MR, int NW, int G, int U>
__device__ __forceinline__ void row_dot(const uint16_t* const (&xr)[MR], bool xvec, const uint8_t* const (&w)[NW],
                                        const uint8_t* const (&s)[NW], int K, int sub, float (&acc)[NW][MR]) {
  constexpr int CE = ChunkGeom<FMT>::elems;
  const int nfull = K / CE;
  const int nch = FMT == kNVFP4 ? (K + 31) / 32 : nfull;  // NVFP4: + a trailing half chunk
  bool wvec[NW];
#pragma unroll
  for (int j = 0; j < NW; ++j) wvec[j] = aligned_to(w[j], 16);
  for (int c0 = sub; c0 < nch; c0 += G * U) {
    uint4 wv[NW][U];
    uint32_t sv[NW][U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int c = c0 + u * G;
#pragma unroll
      for (int j = 0; j < NW; ++j) {
        wv[j][u] = make_uint4(0u, 0u, 0u, 0u);
        sv[j][u] = 0u;
        if (c < nch) {
          const bool full = c < nfull;
          wv[j][u] = ld_chunk(w[j] + static_cast<long long>(c) * 16, full ? 16 : 8, wvec[j]);
          if constexpr (FMT == kMXFP8) {
            sv[j][u] = __ldg(s[j] + (c >> 1));
          } else if constexpr (FMT == kNVFP4) {
            sv[j][u] = uint32_t(__ldg(s[j] + 2 * c)) | (full ? uint32_t(__ldg(s[j] + 2 * c + 1)) << 8 : 0u);
          }
        }
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int c = c0 + u * G;
      if (c < nch) {
#pragma unroll
        for (int j = 0; j < NW; ++j) consume_chunk<FMT, MR>(wv[j][u], sv[j][u], c, c < nfull, xr, xvec, acc[j]);
      }
    }
  }
  if constexpr (FMT == kBF16 || FMT == kW8A16) {
    for (int k = nfull * CE + sub; k < K; k += G) {
#pragma unroll
      for (int j = 0; j < NW; ++j) {
        float wvf;
        if constexpr (FMT == kBF16) {
          wvf = bf2f(__ldg(reinterpret_cast<const uint16_t*>(w[j]) + k));
        } else {
          wvf = static_cast<float>(static_cast<int8_t>(__ldg(w[j] + k)));
        }
#pragma unroll
        for (int m = 0; m < MR; ++m) acc[j][m] = fmaf(bf2f(xr[m][k]), wvf, acc[j][m]);
      }
    }
  }
}

// Sum over aligned groups of G lanes (G a power of two <= 32); fixed butterfly order.  Every lane
// of the warp must call it.
template <int G>
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
  for (int o = G / 2; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
  return v;
}

// Copies `rows` activation rows of `k` BF16 values (row stride ldx) into shared memory with row
// stride ldk = (k + 7) & ~7, using 16-byte moves when the source allows.  Ends with __syncthreads.
__device__ __forceinline__ void stage_rows(uint16_t* sx, const uint16_t* x, long long ldx, int rows, int k) {
  const int ldk = (k + 7) & ~7;
  if (aligned_to(x, 16) && (k & 7) == 0 && (ldx & 7) == 0) {
    const int per = k >> 3;
    for (int i = threadIdx.x; i < rows * per; i += blockDim.x) {
      const int r = i / per, c = i - r * per;
      *reinterpret_cast<uint4*>(sx + static_cast<long long>(r) * ldk + c * 8) =
          *reinterpret_cast<const uint4*>(x + r * ldx + c * 8);
    }
  } else {
    for (int i = threadIdx.x; i < rows * k; i += blockDim.x) {
      const int r = i / k, c = i - r * k;
      sx[static_cast<long long>(r) * ldk + c] = x[r * ldx + c];
    }
  }
  __syncthreads();
}

// Activation-cache budget (bytes of dynamic shared memory) for the GEMV / MoE kernels.
constexpr int kMaxSmemX = 32 * 1024;

// Bytes in one weight row / scale row for a format.
__host__ __device__ __forceinline__ long long weight_row_bytes(int fmt, int K) {
  return fmt == kBF16 ? 2LL * K
                      : (fmt == kMXFP8 || fmt == kW8A16 ? static_cast<long long>(K) : static_cast<long long>(K) / 2);
}
__host__ __device__ __forceinline__ long long scale_row_bytes(int fmt, int K) {
  return fmt == kMXFP8 ? K / 32 : (fmt == kNVFP4 ? K / 16 : 0);
}

// ---------------------------------------------------------------------------------------------
// Host launch helpers.
// ---------------------------------------------------------------------------------------------
// Multiprocessor count of the current device (cached per device; safe during graph capture).
inline int sm_count() {
  static int cache[64] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 48;
  if (dev >= 64) {
    int v = 0;
    return cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0 ? v : 48;
  }
  if (cache[dev] <= 0) {
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) v = 48;
    cache[dev] = v;
  }
  return cache[dev];
}

// Launches `kernel` with the programmatic-stream-serialization attribute when PDL is enabled.
// The kernel must call pdl_wait() before touching upstream data or writing outputs.
template <typename... KArgs, typename... Args>
inline cudaError_t launch_maybe_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                                    Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = bf::qwen4::pdl_enabled() ? 1u : 0u;
  return cudaLaunchKernelEx(&cfg, kernel, args...);
}

}  // namespace bf::qwen4::dev
