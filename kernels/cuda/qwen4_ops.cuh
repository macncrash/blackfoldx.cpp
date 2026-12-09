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
#include <cstdlib>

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
// Quantized element encoders (exact inverses of the decoders above; used by the online NVFP4
// quantizers).
// ---------------------------------------------------------------------------------------------
// FP32 -> OCP E4M3 (fn) code, round-to-nearest-even, saturating to +-448 (NaN -> 0x7f).
__device__ __forceinline__ uint32_t f_to_e4m3(float x) {
  return static_cast<uint32_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

// |y| -> E2M1 magnitude code (0..7) for the values {0, 0.5, 1, 1.5, 2, 3, 4, 6}: nearest value,
// ties to the even code (ModelOpt cast_fp4 thresholds), saturating at 6; NaN -> 0.
__device__ __forceinline__ uint32_t e2m1_mag_code(float y) {
  uint32_t c = 0u;
  c += y > 0.25f ? 1u : 0u;
  c += y >= 0.75f ? 1u : 0u;
  c += y > 1.25f ? 1u : 0u;
  c += y >= 1.75f ? 1u : 0u;
  c += y > 2.5f ? 1u : 0u;
  c += y >= 3.5f ? 1u : 0u;
  c += y > 5.0f ? 1u : 0u;
  return c;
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

// Asynchronous 16-byte global -> shared copies (cp.async.cg, L2 only), committed as one group.
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem_src) : "memory");
#else
  *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
// Waits until at most N committed groups of this thread are still in flight.
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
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
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float wf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int idx = half * 8 + i;
        wf[i] = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(words[idx >> 2] >> (8 * (idx & 3)))));
      }
      const int k0 = c * 16 + half * 8;
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        float xf[8];
        load_x8(xr[m] + k0, xvec, xf);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m] = fmaf(xf[i], wf[i], acc[m]);
      }
    }
  } else if constexpr (FMT == kMXFP8) {
    const float sc = ue8m0_to_f(sbits & 0xffu);
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float wf[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int idx = half * 4 + i;
        const float2 p = e4m3x2_to_f2(words[idx >> 1] >> (16 * (idx & 1)));
        wf[2 * i] = __fmul_rn(p.x, sc);  // exact: power-of-two scale
        wf[2 * i + 1] = __fmul_rn(p.y, sc);
      }
      const int k0 = c * 16 + half * 8;
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        float xf[8];
        load_x8(xr[m] + k0, xvec, xf);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m] = fmaf(xf[i], wf[i], acc[m]);
      }
    }
  } else {
    // Block scales with the fp4 1/2 folded in (exact).
    const float2 sp = e4m3x2_to_f2(sbits);
    const float sa = __fmul_rn(sp.x, 0.5f), sb = __fmul_rn(sp.y, 0.5f);
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      if (blk == 1 && !full) break;
      float p[MR];
#pragma unroll
      for (int m = 0; m < MR; ++m) p[m] = 0.0f;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint32_t w32 = words[2 * blk + half];
        float wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t byte = (w32 >> (8 * i)) & 0xffu;
          wf[2 * i] = fp4_to_f2x(byte & 15u);
          wf[2 * i + 1] = fp4_to_f2x(byte >> 4);
        }
        const int k0 = c * 32 + blk * 16 + half * 8;
#pragma unroll
        for (int m = 0; m < MR; ++m) {
          float xf[8];
          load_x8(xr[m] + k0, xvec, xf);
#pragma unroll
          for (int i = 0; i < 8; ++i) p[m] = fmaf(xf[i], wf[i], p[m]);
        }
      }
      const float sc = (blk == 0 ? sa : sb);
#pragma unroll
      for (int m = 0; m < MR; ++m) acc[m] = fmaf(p[m], sc, acc[m]);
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

// =============================================================================================
// Tensor-core skinny tile: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
//
// One warp computes a 16 (output columns n0 .. n0+15) x 8 (activation rows) FP32 tile:
//   mma A [16 x 16]  = weights      (A row  = output column, A col = k)
//   mma B [16 x 8]   = activations  (B row  = k,             B col = activation row)
//   mma D [16 x 8]   = outputs      (D[i][j] = output column n0 + i, activation row j)
// PTX ISA fragment layout (lane = 4 * g + t, g = lane >> 2, t = lane & 3; low 16 bits = lower k):
//   a0: A[g    ][2t, 2t+1]   a1: A[g + 8][2t, 2t+1]   a2: A[g][2t+8, 2t+9]   a3: A[g + 8][2t+8, 2t+9]
//   b0: B[2t, 2t+1][g]       b1: B[2t+8, 2t+9][g]
//   d0: D[g][2t]  d1: D[g][2t+1]  d2: D[g + 8][2t]  d3: D[g + 8][2t+1]
// so lane (g, t) streams weight rows n0+g and n0+g+8, reads activation row g, and owns the outputs
// (n0+g, rows 2t, 2t+1) and (n0+g+8, rows 2t, 2t+1).  No cross-lane traffic is needed.
//
// K permutation (exact: a dot product does not depend on the order of its terms as long as A and
// B use the same order).  The K axis is cut into 64-byte weight-row segments; lane t of a group
// owns the contiguous 16-byte chunk t of each segment (4 lanes x 16 B = one fully coalesced 64 B
// run per weight row) and the matching lane_k activations.  m16n8k16 step s of a segment maps the
// logical k positions {2t, 2t+1 | 2t+8, 2t+9} to the lane's own physical elements
// {4s, 4s+1 | 4s+2, 4s+3}, identically for A and B, so every fragment register is one 32-bit word
// the lane already holds:
//   format   lane_k  steps/segment   A pair (row g / g+8)                      B pair
//   BF16        8        2           words 2s, 2s+1 of the 16 B chunk          x words 2s, 2s+1
//   INT8/E4M3  16        4           bytes 4s..4s+1, 4s+2..4s+3 -> bf16x2       x words 2s, 2s+1
//   E2M1       32        8           nibbles 4s..4s+1, 4s+2..4s+3 -> bf16x2     x words 2s, 2s+1
// Every weight code converts to BF16 exactly: INT8 (|q| <= 128, 8 significant bits), E4M3 (4
// significant bits, 2^-9 .. 448), E2M1 * E4M3 block scale (<= 6 significant bits, 2^-10 .. 2688).
//
// Scales:
//   W8A16 : row scale after the reduction (exact chain of MMAs into acc).
//   NVFP4 : the E4M3 block scale is folded into the BF16 A values (exact, see above); global scale
//           after the reduction.
//   MXFP8 : a segment holds two 32-element UE8M0 blocks (lanes t < 2 and t >= 2).  Each block is
//           summed from zero by MMAs whose A fragment is zero outside the block, then
//           acc = fma(p_block0, 2^e0, acc); acc = fma(p_block1, 2^e1, acc) per output column, so
//           any UE8M0 exponent is honoured exactly up to FP32 range.
//
// Batch invariance: D column j depends only on B column j (activation row j), on A and on the
// split of K, and the split is a function of (format, N, K, SM count) only.  Lanes whose activation
// row does not exist feed zeros.  One-row and eight-row launches therefore produce identical bits.
// =============================================================================================
__device__ __forceinline__ void mma_bf16_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d, (void)a0, (void)a1, (void)a2, (void)a3, (void)b0, (void)b1;
#endif
}

// Two floats that are exactly representable in BF16 -> packed bf16x2 (lo in bits 0..15).
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162_raw r = __nv_bfloat162_raw(__floats2bfloat162_rn(lo, hi));
  return uint32_t(r.x) | (uint32_t(r.y) << 16);
}

// Signed INT8 code (low byte) -> float, exact: 2^23 + (q + 128) - (2^23 + 128).
__device__ __forceinline__ float i8_to_f(uint32_t byte) {
  return __fsub_rn(__uint_as_float(0x4B000000u | ((byte ^ 0x80u) & 0xffu)), 8388736.0f);
}

// Two INT8 codes (bits 0..15, first in the low byte) -> bf16x2.
__device__ __forceinline__ uint32_t i8x2_to_bf16x2(uint32_t two) { return pack_bf16x2(i8_to_f(two), i8_to_f(two >> 8)); }

// Two E4M3 codes (bits 0..15, first in the low byte) -> bf16x2 (NaN stays NaN).
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t two) {
  const float2 f = e4m3x2_to_f2(two);
  return pack_bf16x2(f.x, f.y);
}

// Two E2M1 codes (bits 0..7, first in the low nibble) times a block scale -> bf16x2.  hs is half the
// E4M3 block scale: fp4_to_f2x(c) * hs == fp4(c) * scale exactly (power-of-two 1/2 fold).
__device__ __forceinline__ uint32_t fp4x2_scaled_bf16x2(uint32_t two, float hs) {
  return pack_bf16x2(__fmul_rn(fp4_to_f2x(two & 15u), hs), __fmul_rn(fp4_to_f2x((two >> 4) & 15u), hs));
}

template <int FMT>
struct TcGeom {
  static constexpr int lane_k = FMT == kBF16 ? 8 : (FMT == kNVFP4 ? 32 : 16);  // K per 16-byte lane chunk
  static constexpr int seg_k = 4 * lane_k;                                      // K per 64-byte row segment
  static constexpr int xwords = lane_k / 2;                                     // bf16x2 activation words
  static constexpr int steps = lane_k / 4;                                      // m16n8k16 steps per segment
  // Weight byte offset of K element k within a row.
  __device__ static __forceinline__ long long wbytes(int k) {
    return FMT == kBF16 ? 2LL * k : (FMT == kNVFP4 ? static_cast<long long>(k >> 1) : static_cast<long long>(k));
  }
};

// Weight / scale row pointers of one warp tile for NMAT matrices sharing the activations:
// w[j][0] = row n0 + g, w[j][1] = row n0 + g + 8 (nullptr: column out of range, contributes 0).
template <int NMAT>
struct TcRows {
  const uint8_t* w[NMAT][2];
  const uint8_t* s[NMAT][2];
};

// lane_k activations starting at p (2-byte aligned) as bf16x2 words; zeros when !live.
template <int NW>
__device__ __forceinline__ void tc_load_x(const uint16_t* p, bool live, bool vec, uint32_t (&xw)[NW]) {
  if (!live) {
#pragma unroll
    for (int i = 0; i < NW; ++i) xw[i] = 0u;
    return;
  }
  if (vec) {
#pragma unroll
    for (int q = 0; q < NW / 4; ++q) {
      const uint4 v = *reinterpret_cast<const uint4*>(p + 8 * q);
      xw[4 * q + 0] = v.x;
      xw[4 * q + 1] = v.y;
      xw[4 * q + 2] = v.z;
      xw[4 * q + 3] = v.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < NW; ++i) xw[i] = uint32_t(p[2 * i]) | (uint32_t(p[2 * i + 1]) << 16);
  }
}

// Consumes one segment: wv[j][h] = 16-byte chunk of matrix j, row half h; sv[j][h] = its scale bits
// (MXFP8: byte 0 = block 2*seg, byte 1 = block 2*seg + 1; NVFP4: byte 0 / 1 = the chunk's two
// 16-element blocks); xw = the lane's activations.
template <int FMT, int NMAT>
__device__ __forceinline__ void tc_consume(const uint4 (&wv)[NMAT][2], const uint32_t (&sv)[NMAT][2],
                                           const uint32_t (&xw)[TcGeom<FMT>::xwords], int t, float (&acc)[NMAT][4]) {
#pragma unroll
  for (int j = 0; j < NMAT; ++j) {
    const uint32_t lo[4] = {wv[j][0].x, wv[j][0].y, wv[j][0].z, wv[j][0].w};
    const uint32_t hi[4] = {wv[j][1].x, wv[j][1].y, wv[j][1].z, wv[j][1].w};
    if constexpr (FMT == kBF16) {
#pragma unroll
      for (int s = 0; s < 2; ++s)
        mma_bf16_16816(acc[j], lo[2 * s], hi[2 * s], lo[2 * s + 1], hi[2 * s + 1], xw[2 * s], xw[2 * s + 1]);
    } else if constexpr (FMT == kW8A16) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
        mma_bf16_16816(acc[j], i8x2_to_bf16x2(lo[s]), i8x2_to_bf16x2(hi[s]), i8x2_to_bf16x2(lo[s] >> 16),
                       i8x2_to_bf16x2(hi[s] >> 16), xw[2 * s], xw[2 * s + 1]);
    } else if constexpr (FMT == kMXFP8) {
      float p0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, p1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const bool first = t < 2;  // lanes 0, 1 hold block 2*seg; lanes 2, 3 hold block 2*seg + 1
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t a0 = e4m3x2_to_bf16x2(lo[s]), a1 = e4m3x2_to_bf16x2(hi[s]);
        const uint32_t a2 = e4m3x2_to_bf16x2(lo[s] >> 16), a3 = e4m3x2_to_bf16x2(hi[s] >> 16);
        mma_bf16_16816(p0, first ? a0 : 0u, first ? a1 : 0u, first ? a2 : 0u, first ? a3 : 0u, xw[2 * s],
                       xw[2 * s + 1]);
        mma_bf16_16816(p1, first ? 0u : a0, first ? 0u : a1, first ? 0u : a2, first ? 0u : a3, xw[2 * s],
                       xw[2 * s + 1]);
      }
      const float s0lo = ue8m0_to_f(sv[j][0] & 0xffu), s1lo = ue8m0_to_f((sv[j][0] >> 8) & 0xffu);
      const float s0hi = ue8m0_to_f(sv[j][1] & 0xffu), s1hi = ue8m0_to_f((sv[j][1] >> 8) & 0xffu);
      acc[j][0] = __fmaf_rn(p1[0], s1lo, __fmaf_rn(p0[0], s0lo, acc[j][0]));
      acc[j][1] = __fmaf_rn(p1[1], s1lo, __fmaf_rn(p0[1], s0lo, acc[j][1]));
      acc[j][2] = __fmaf_rn(p1[2], s1hi, __fmaf_rn(p0[2], s0hi, acc[j][2]));
      acc[j][3] = __fmaf_rn(p1[3], s1hi, __fmaf_rn(p0[3], s0hi, acc[j][3]));
    } else {  // NVFP4
      const float h0lo = __fmul_rn(e4m3_to_f_fast(sv[j][0] & 0xffu), 0.5f);
      const float h1lo = __fmul_rn(e4m3_to_f_fast((sv[j][0] >> 8) & 0xffu), 0.5f);
      const float h0hi = __fmul_rn(e4m3_to_f_fast(sv[j][1] & 0xffu), 0.5f);
      const float h1hi = __fmul_rn(e4m3_to_f_fast((sv[j][1] >> 8) & 0xffu), 0.5f);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        // Elements 4s .. 4s+3 = bytes 2s, 2s+1 of the chunk = half (s & 1) of word s >> 1; block s >> 2.
        const uint32_t hl = lo[s >> 1] >> (16 * (s & 1)), hh = hi[s >> 1] >> (16 * (s & 1));
        const float sl = s < 4 ? h0lo : h1lo, sh = s < 4 ? h0hi : h1hi;
        mma_bf16_16816(acc[j], fp4x2_scaled_bf16x2(hl, sl), fp4x2_scaled_bf16x2(hh, sh),
                       fp4x2_scaled_bf16x2(hl >> 8, sl), fp4x2_scaled_bf16x2(hh >> 8, sh), xw[2 * s], xw[2 * s + 1]);
      }
    }
  }
}

// acc[j][*] += the tile's dot products over the segments seg0, seg0 + sstep, ... (in that order) of
// K.  Requirements: K % 16 == 0 (NVFP4 / MXFP8: K % 32 == 0).  xrow: activation row g of the tile
// (nullptr: zeros); xvec: xrow is 16-byte aligned.  U segments are loaded before any is consumed.
// All 32 lanes must call it together (mma.sync.aligned).
template <int FMT, int NMAT, int U>
__device__ __forceinline__ void tc_tile_dot(const TcRows<NMAT>& rw, const uint16_t* xrow, bool xvec, int K, int seg0,
                                            int sstep, int t, float (&acc)[NMAT][4]) {
  using G = TcGeom<FMT>;
  const int nseg = (K + G::seg_k - 1) / G::seg_k;
  const int nsb = K / 32;  // MXFP8 scale blocks per row
  bool wvec[NMAT][2];
#pragma unroll
  for (int j = 0; j < NMAT; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) wvec[j][h] = aligned_to(rw.w[j][h], 16);
  for (int s0 = seg0; s0 < nseg; s0 += sstep * U) {
    uint4 wv[U][NMAT][2];
    uint32_t sv[U][NMAT][2];
    uint32_t xw[U][G::xwords];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int seg = s0 + u * sstep;
      const int kc = seg * G::seg_k + t * G::lane_k;
      const bool live = seg < nseg && kc < K;
#pragma unroll
      for (int j = 0; j < NMAT; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint8_t* wp = rw.w[j][h];
          const uint8_t* sp = rw.s[j][h];
          wv[u][j][h] = (live && wp) ? ld_chunk(wp + G::wbytes(kc), 16, wvec[j][h]) : make_uint4(0u, 0u, 0u, 0u);
          sv[u][j][h] = 0u;
          if constexpr (FMT == kMXFP8) {
            if (seg < nseg && sp) {
              sv[u][j][h] = uint32_t(__ldg(sp + 2 * seg));
              if (2 * seg + 1 < nsb) sv[u][j][h] |= uint32_t(__ldg(sp + 2 * seg + 1)) << 8;
            }
          } else if constexpr (FMT == kNVFP4) {
            if (live && sp) sv[u][j][h] = uint32_t(__ldg(sp + (kc >> 4))) | (uint32_t(__ldg(sp + (kc >> 4) + 1)) << 8);
          }
        }
      }
      const bool xlive = live && xrow != nullptr;
      tc_load_x<G::xwords>(xlive ? xrow + kc : xrow, xlive, xvec, xw[u]);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (s0 + u * sstep < nseg) tc_consume<FMT, NMAT>(wv[u], sv[u], xw[u], t, acc);  // warp-uniform
    }
  }
}

// Sums v over the kw warps of the CTA in warp order ((v_0 + v_1) + v_2) + ... into warp 0's lanes.
// red holds kw * NV * 32 floats.  Every thread of the CTA must call it.
template <int NV>
__device__ __forceinline__ void tc_reduce_warps(float (&v)[NV], float* red, int warp, int lane, int kw) {
  __syncthreads();  // a previous call's readers are done with red
#pragma unroll
  for (int i = 0; i < NV; ++i) red[(warp * NV + i) * 32 + lane] = v[i];
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      float s = red[i * 32 + lane];
      for (int w = 1; w < kw; ++w) s = __fadd_rn(s, red[(w * NV + i) * 32 + lane]);
      v[i] = s;
    }
  }
}

// BLACKFOLD_TC=0 selects the scalar warp kernels (A/B testing); the choice is process-wide and
// never depends on the row count.
inline bool tc_enabled() {
  static const bool on = [] {
    const char* env = std::getenv("BLACKFOLD_TC");
    return !(env && env[0] == '0');
  }();
  return on;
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

// As launch_maybe_pdl, with a (1, cluster_y, 1) thread-block cluster when cluster_y > 1.
template <typename... KArgs, typename... Args>
inline cudaError_t launch_cluster_maybe_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, unsigned cluster_y,
                                            cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  unsigned na = 0;
  if (cluster_y > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = 1;
    attr[na].val.clusterDim.y = cluster_y;
    attr[na].val.clusterDim.z = 1;
    ++na;
  }
  if (bf::qwen4::pdl_enabled()) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  return cudaLaunchKernelEx(&cfg, kernel, args...);
}

}  // namespace bf::qwen4::dev
