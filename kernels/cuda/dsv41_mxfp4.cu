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
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <unordered_map>

namespace bf::dsv41 {

namespace {
thread_local bool g_force_exact_moe = false;
thread_local Dsv41NativeKernels::MoeSubprof g_moe_subprof{};
}  // namespace

void Dsv41NativeKernels::set_force_exact_moe(bool v) noexcept { g_force_exact_moe = v; }
bool Dsv41NativeKernels::force_exact_moe() noexcept { return g_force_exact_moe; }
void Dsv41NativeKernels::reset_moe_subprof() noexcept { g_moe_subprof = MoeSubprof{}; }
Dsv41NativeKernels::MoeSubprof Dsv41NativeKernels::get_moe_subprof() noexcept {
  return g_moe_subprof;
}
namespace {

constexpr int kMaxGroupedExperts = 1024;
constexpr int kDecodeTileM = 8;
constexpr int kBatchedTcBM = 16;
constexpr int kPrefillBM = 32;
constexpr int kPrefillBN = 64;
constexpr int kW4A4BM = 128;
constexpr int kW4A4BN = 64;
constexpr int kW4A4W2BN = 128;
constexpr int kW4A8BM = 128;
constexpr int kW4A8W13BN = 64;
constexpr int kW4A8W2BN = 128;
constexpr size_t kDefaultW4A8BandM = 16384;

inline bool dsv41_prefill_w4a4_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_W4A4");
  return !e || e[0] != '0';
}

inline bool dsv41_shared_nvfp4_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_SHARED_NVFP4");
  return !e || e[0] != '0';
}

inline bool dsv41_prefill_dense_fp4_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
  return !e || e[0] != '0';
}

inline bool dsv41_prefill_nvfp4_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_NVFP4");
  return !e || e[0] != '0';
}

inline bool dsv41_w2_direct_bf16_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_W2_DIRECT_BF16");
  return !e || e[0] != '0';
}

inline bool dsv41_moe_subprof_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_MOE_SUBPROF");
  return e != nullptr && e[0] == '1';
}

inline bool dsv41_fused_shared_pf_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_FUSED_SHARED_PF");
  return !e || e[0] != '0';
}

inline int dsv41_moe_l2_mgroup() {
  if (const char* e = std::getenv("BLACKFOLD_DSV41_MOE_L2_MGROUP")) {
    if (e[0]) {
      const long v = std::strtol(e, nullptr, 10);
      if (v <= 128) return 128;
      if (v >= 1024) return 1024;
      return static_cast<int>((v / 128) * 128);
    }
  }
  return 256;
}

inline bool dsv41_hc_fused_quant_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_HC_FUSED_QUANT");
  return !e || e[0] != '0';
}

inline bool dsv41_hc_fused_nvfp4_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_HC_FUSED_NVFP4");
  return !e || e[0] != '0';
}

inline bool dsv41_dec_dense_tc_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_DEC_DENSE_TC");
  return !e || e[0] != '0';
}

inline bool dsv41_dec_coal128_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("BLACKFOLD_DSV41_DEC_COAL128");
    return !e || e[0] != '0';
  }();
  return v;
}

inline int dsv41_dec_dense_tc_min_m() {
  if (const char* e = std::getenv("BLACKFOLD_DSV41_DEC_DENSE_TC_MIN_M")) {
    if (e[0]) {
      const long v = std::strtol(e, nullptr, 10);
      if (v >= 1) return static_cast<int>(v);
    }
  }
  return 2;
}

inline size_t dsv41_w4a4_min_r() {
  static const size_t v = [] {
    if (const char* e = std::getenv("BLACKFOLD_DSV41_W4A4_MIN_R")) {
      if (e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 64) return static_cast<size_t>(p);
      }
    }
    return size_t(64);
  }();
  return v;
}

inline int dsv41_tc_moe_min_r() {
  if (const char* e = std::getenv("BLACKFOLD_DSV41_TC_MOE_MIN_R")) {
    if (e[0]) {
      const long v = std::strtol(e, nullptr, 10);
      if (v >= 2) return static_cast<int>(v);
    }
  }
  return 64;
}

inline int dsv41_w2_col_group(int hidden, int /*n_routed*/ = 384) {
  if (const char* e = std::getenv("BLACKFOLD_DSV41_W2_COL_GROUP")) {
    if (e[0]) {
      const long v = std::strtol(e, nullptr, 10);
      if (v >= 8 && (hidden % 1024) == 0) return 8;
      if (v >= 4 && (hidden % 512) == 0) return 4;
      if (v >= 2 && (hidden % 256) == 0) return 2;
      return 1;
    }
  }
  if ((hidden % 256) == 0) return 2;
  return 1;
}

inline bool dsv41_w4a8_direct_enabled() {
  const char* e = std::getenv("BLACKFOLD_DSV41_W4A8_DIRECT");
  return e != nullptr && e[0] == '1';
}

inline size_t dsv41_w4a8_band_m() {
  const char* e = std::getenv("BLACKFOLD_DSV41_W4A8_BAND_M");
  if (!e || e[0] == '\0') return kDefaultW4A8BandM;
  char* end = nullptr;
  const long long v = std::strtoll(e, &end, 10);
  if (end == e || v <= 0) return 0;
  return static_cast<size_t>(v);
}

inline bool dsv41_device_is_sm120() {
  static int cache[64] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  if (dev >= 64) {
    int major = 0;
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           major >= 12;
  }
  if (cache[dev] == 0) {
    int major = 0;
    const bool ok =
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        major >= 12;
    cache[dev] = ok ? 2 : 1;
  }
  return cache[dev] == 2;
}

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

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 1200)
__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
  static constexpr float kLut[16] = {
       0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[nib & 15u];
}
#endif

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t u) {
  return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 ld_global_nc_na_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint2 ld_global_nc_na_u2(const uint2* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ void shfl_u2_pair(uint2 u, int lane, uint32_t& lo_out,
                                             uint32_t& hi_out) {
  const int t = lane & 3;
  const int src_lo = (lane & ~3) | (t >> 1);
  const int src_hi = src_lo | 2;
  const uint32_t lx = __shfl_sync(0xFFFFFFFFu, u.x, src_lo);
  const uint32_t ly = __shfl_sync(0xFFFFFFFFu, u.y, src_lo);
  const uint32_t hx = __shfl_sync(0xFFFFFFFFu, u.x, src_hi);
  const uint32_t hy = __shfl_sync(0xFFFFFFFFu, u.y, src_hi);
  lo_out = (t & 1) ? ly : lx;
  hi_out = (t & 1) ? hy : hx;
}

// 4-lane x 4-word butterfly transpose for 64B-coalesced uint4 BF16 loads (K[0..31]):
// Input: lane t in 0..3 holds K[8*t .. 8*t+7] in u.{x,y,z,w}.
// Output: lo0=K[0..7], hi0=K[8..15], lo1=K[16..23], hi1=K[24..31] matching mma_bf16_16816.
__device__ __forceinline__ void shfl_u4_quad(uint4 u, int t, uint32_t& lo0, uint32_t& hi0,
                                             uint32_t& lo1, uint32_t& hi1) {
  const uint32_t p1a = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? u.x : u.y, 1);
  const uint32_t p1b = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? u.z : u.w, 1);
  const uint32_t r0 = (t & 1) ? p1a : u.x;
  const uint32_t r1 = (t & 1) ? u.y : p1a;
  const uint32_t r2 = (t & 1) ? p1b : u.z;
  const uint32_t r3 = (t & 1) ? u.w : p1b;
  const uint32_t p2a = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? r0 : r2, 2);
  const uint32_t p2b = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? r1 : r3, 2);
  lo0 = (t & 2) ? p2a : r0;
  hi0 = (t & 2) ? p2b : r1;
  lo1 = (t & 2) ? r2 : p2a;
  hi1 = (t & 2) ? r3 : p2b;
}

__device__ __forceinline__ uint32_t ld_global_nc_na_u32(const uint32_t* p) {
  // All callers read 16B per warp (4 lanes x 4B) while adjacent warps read the companion 16B
  // half of the same 32B sector; L1::no_allocate forces a 2x DRAM sector over-fetch!
  return __ldg(p);
}

__device__ __forceinline__ uint8_t ld_global_cs_u8(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r;
  asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(r) : "l"(p));
  return static_cast<uint8_t>(r);
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162_raw r = __nv_bfloat162_raw(__floats2bfloat162_rn(lo, hi));
  return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

__device__ __forceinline__ uint32_t e2m1_byte_to_bf16x2(uint32_t byte, float sc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const float2 f = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte & 0xFFu), __NV_E2M1)));
  return pack_bf16x2(f.x * sc, f.y * sc);
#else
  const float v0 = e2m1_nib_to_f32(byte & 15u) * sc;
  const float v1 = e2m1_nib_to_f32((byte >> 4) & 15u) * sc;
  return pack_bf16x2(v0, v1);
#endif
}

__device__ __forceinline__ void unpack_fp8x4(uint32_t word, float sc, float* out4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const float2 f0 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word & 0xFFFFu), __NV_E4M3)));
  const float2 f1 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word >> 16), __NV_E4M3)));
  out4[0] = f0.x * sc;
  out4[1] = f0.y * sc;
  out4[2] = f1.x * sc;
  out4[3] = f1.y * sc;
#else
  out4[0] = e4m3_to_f32(static_cast<uint8_t>(word & 0xFFu)) * sc;
  out4[1] = e4m3_to_f32(static_cast<uint8_t>((word >> 8) & 0xFFu)) * sc;
  out4[2] = e4m3_to_f32(static_cast<uint8_t>((word >> 16) & 0xFFu)) * sc;
  out4[3] = e4m3_to_f32(static_cast<uint8_t>((word >> 24) & 0xFFu)) * sc;
#endif
}

__device__ __forceinline__ void unpack_fp8x4_to_bf16x2(uint32_t word, float sc, uint32_t& lo_pair,
                                                       uint32_t& hi_pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const float2 f0 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word & 0xFFFFu), __NV_E4M3)));
  const float2 f1 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word >> 16), __NV_E4M3)));
  lo_pair = pack_bf16x2(f0.x * sc, f0.y * sc);
  hi_pair = pack_bf16x2(f1.x * sc, f1.y * sc);
#else
  const float f0 = e4m3_to_f32(static_cast<uint8_t>(word & 0xFFu)) * sc;
  const float f1 = e4m3_to_f32(static_cast<uint8_t>((word >> 8) & 0xFFu)) * sc;
  const float f2 = e4m3_to_f32(static_cast<uint8_t>((word >> 16) & 0xFFu)) * sc;
  const float f3 = e4m3_to_f32(static_cast<uint8_t>((word >> 24) & 0xFFu)) * sc;
  lo_pair = pack_bf16x2(f0, f1);
  hi_pair = pack_bf16x2(f2, f3);
#endif
}

__device__ __forceinline__ void unpack_e2m1x8(uint32_t word, float sc, float* out8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const float2 f0 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(word & 0xFFu), __NV_E2M1)));
  const float2 f1 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((word >> 8) & 0xFFu), __NV_E2M1)));
  const float2 f2 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((word >> 16) & 0xFFu), __NV_E2M1)));
  const float2 f3 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((word >> 24) & 0xFFu), __NV_E2M1)));
  out8[0] = f0.x * sc;
  out8[1] = f0.y * sc;
  out8[2] = f1.x * sc;
  out8[3] = f1.y * sc;
  out8[4] = f2.x * sc;
  out8[5] = f2.y * sc;
  out8[6] = f3.x * sc;
  out8[7] = f3.y * sc;
#else
  out8[0] = e2m1_nib_to_f32(word & 15u) * sc;
  out8[1] = e2m1_nib_to_f32((word >> 4) & 15u) * sc;
  out8[2] = e2m1_nib_to_f32((word >> 8) & 15u) * sc;
  out8[3] = e2m1_nib_to_f32((word >> 12) & 15u) * sc;
  out8[4] = e2m1_nib_to_f32((word >> 16) & 15u) * sc;
  out8[5] = e2m1_nib_to_f32((word >> 20) & 15u) * sc;
  out8[6] = e2m1_nib_to_f32((word >> 24) & 15u) * sc;
  out8[7] = e2m1_nib_to_f32((word >> 28) & 15u) * sc;
#endif
}

__device__ __forceinline__ void unpack_e2m1x8_unscaled(uint32_t word, float* out8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const float2 f0 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(word & 0xFFu), __NV_E2M1)));
  const float2 f1 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((word >> 8) & 0xFFu), __NV_E2M1)));
  const float2 f2 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((word >> 16) & 0xFFu), __NV_E2M1)));
  const float2 f3 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((word >> 24) & 0xFFu), __NV_E2M1)));
  out8[0] = f0.x;
  out8[1] = f0.y;
  out8[2] = f1.x;
  out8[3] = f1.y;
  out8[4] = f2.x;
  out8[5] = f2.y;
  out8[6] = f3.x;
  out8[7] = f3.y;
#else
  out8[0] = e2m1_nib_to_f32(word & 15u);
  out8[1] = e2m1_nib_to_f32((word >> 4) & 15u);
  out8[2] = e2m1_nib_to_f32((word >> 8) & 15u);
  out8[3] = e2m1_nib_to_f32((word >> 12) & 15u);
  out8[4] = e2m1_nib_to_f32((word >> 16) & 15u);
  out8[5] = e2m1_nib_to_f32((word >> 20) & 15u);
  out8[6] = e2m1_nib_to_f32((word >> 24) & 15u);
  out8[7] = e2m1_nib_to_f32((word >> 28) & 15u);
#endif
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

__device__ __forceinline__ float sub_sum_16(float v) {
  v += __shfl_down_sync(0xFFFFFFFFu, v, 8, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 16);
  return v;
}

__device__ __forceinline__ float sub_sum_8(float v) {
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
  return v;
}

__device__ __forceinline__ float sub_sum_4(float v) {
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 4);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 4);
  return v;
}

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
  (void)a;
  (void)b;
  return 0u;
#endif
}

// Native Blackwell SM120a/SM121a MXFP4 (E2M1 x E2M1, UE8M0 1x32 scale_vec::2X) MMA:
//   D[16, 8] += A[16, 64] * B[64, 8].
//   sa: t4==0 holds row gid (byte0=k0..31, byte1=k32..63); t4==1 holds row gid+8; t4>=2 -> 0.
//   sb: t4==0 holds col gid (byte0=k0..31, byte1=k32..63); t4>=1 -> 0.
__device__ __forceinline__ void sm120_mma_mxf4_2x_16864(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,%16}, %17, {%18,%19};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]),
        "r"(sa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
        "r"(sb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ void sm120_mma_mxf8_1x_16832(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,%16}, %17, {%18,%19};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]),
        "r"(sa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
        "r"(sb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

// Unpack 4 packed E2M1 nibbles (lo 16 bits if !hi_half, hi 16 bits if hi_half)
// into 4 bytes with each 4-bit E2M1 left-aligned in bits [5:2] for SM120a/SM121a
// kind::mxf8f6f4 mma.m16n8k32.e2m1.e4m3.
__device__ __forceinline__ uint32_t unpack_e2m1x4_to_b8(uint32_t w, bool hi_half) {
  const uint32_t t = __byte_perm(w, 0u, hi_half ? 0x3322u : 0x1100u);
  return ((t << 2) & 0x003C003Cu) | ((t >> 2) & 0x3C003C00u);
}

// Native Blackwell SM120a/SM121a W4A8 (E2M1 x E4M3, UE8M0 1x32 scale_vec::1X) MMA:
//   D[16, 8] += A_e2m1[16, 32] * B_e4m3[32, 8].
//   a0..a3: 4 E2M1 values per u32 in byte bits [5:2] (via unpack_e2m1x4_to_b8).
//   b0..b1: 4 E4M3 bytes per u32 (ldmatrix_x2_b16 layout).
//   sa: t4==0 holds row gid; t4==1 holds row gid+8; t4>=2 -> 0.
//   sb: t4==0 holds col gid; t4>=1 -> 0.
__device__ __forceinline__ void sm120_mma_mxf4f8_1x_16832(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,%16}, %17, {%18,%19};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]),
        "r"(sa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
        "r"(sb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ uint64_t l2_evict_first_desc() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint64_t d;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(d));
  return d;
#else
  return 0ull;
#endif
}

__device__ __forceinline__ void cp_async16_cg(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
#else
  *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async16_cg_hint(void* smem_ptr, const void* gmem_ptr,
                                                   uint64_t cache_hint) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  if (cache_hint != 0ull) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 ::"r"(smem_addr), "l"(gmem_ptr), "l"(cache_hint));
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
  }
#else
  (void)cache_hint;
  *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit_grp() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n");
#endif
}

template <int kN>
__device__ __forceinline__ void cp_async_wait_grp() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kN));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_b16(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                                uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x2_b16(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
#else
  (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ uint16_t cvt_f32x2_e4m3x2(float a, float b) {
  return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE,
                                                        __NV_E4M3));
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
      const float sc = ue8m0_to_f32(__ldg(srow + (v >> 1)));
      const uint4 wpk = __ldg(w16 + v);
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

// Half-warp (16 threads/row, 8 rows/block) FP8 32x32 GEMV for moderate K (<= 2048, K % 16 == 0).
template <int kM>
__global__ void __launch_bounds__(128)
k_fp8_32x32_gemv_mr_s16(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                        void* __restrict__ Y, int64_t ldy, int y_f32, int N, int K) {
  const int row_n = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 4);
  const int sub = static_cast<int>(threadIdx.x) & 15;
  if (row_n >= N) return;

  const uint8_t* wrow = W + static_cast<int64_t>(row_n) * K;
  const int kb = (K + 31) >> 5;
  const uint8_t* srow = S + static_cast<int64_t>(row_n >> 5) * kb;

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  const int n16 = K >> 4;
  const uint4* w16 = reinterpret_cast<const uint4*>(wrow);
  for (int v = sub; v < n16; v += 16) {
    const float sc = ue8m0_to_f32(srow[v >> 1]);
    const uint4 wpk = __ldg(w16 + v);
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

#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = sub_sum_16(acc[m]);

  if (sub == 0) {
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
  const bool use_s16 = (K <= 2048) && ((K & 15) == 0) && ((ldx & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(W) & 15u) == 0) &&
                       ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const uint32_t grid = static_cast<uint32_t>(use_s16 ? ((N + 7) / 8) : ((N + 3) / 4));
  for (size_t m0 = 0; m0 < m;) {
    const size_t rem = m - m0;
    const size_t cm = (rem >= 16) ? 16 : std::min<size_t>(8, rem);
    const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * ldx;
    void* ym = y_f32 ? static_cast<void*>(reinterpret_cast<float*>(Y) + static_cast<int64_t>(m0) * ldy)
                     : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(Y) +
                                          static_cast<int64_t>(m0) * ldy);
    if (use_s16) {
      switch (cm) {
        case 1: k_fp8_32x32_gemv_mr_s16<1><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 2: k_fp8_32x32_gemv_mr_s16<2><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 3: k_fp8_32x32_gemv_mr_s16<3><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 4: k_fp8_32x32_gemv_mr_s16<4><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 5: k_fp8_32x32_gemv_mr_s16<5><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 6: k_fp8_32x32_gemv_mr_s16<6><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 7: k_fp8_32x32_gemv_mr_s16<7><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 8: k_fp8_32x32_gemv_mr_s16<8><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        default: k_fp8_32x32_gemv_mr_s16<16><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      }
    } else {
      switch (cm) {
        case 1: k_fp8_32x32_gemv_mr<1><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 2: k_fp8_32x32_gemv_mr<2><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 3: k_fp8_32x32_gemv_mr<3><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 4: k_fp8_32x32_gemv_mr<4><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 5: k_fp8_32x32_gemv_mr<5><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 6: k_fp8_32x32_gemv_mr<6><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 7: k_fp8_32x32_gemv_mr<7><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 8: k_fp8_32x32_gemv_mr<8><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        default: k_fp8_32x32_gemv_mr<16><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      }
    }
    m0 += cm;
  }
}

// ============================================================================
// 1b. Runtime 4.5-bpw FP16-Scale MXFP4 (E2M1 + __half 1x32) Quantizer & Decode GEMV
// ============================================================================

__device__ __forceinline__ uint8_t f32_to_e2m1_nib_and_val(float x, float& qval) {
  const uint8_t sign = (x < 0.0f) ? 8u : 0u;
  const float a = fabsf(x);
  uint8_t mag;
  float q;
  if (a <= 0.25f) {
    mag = 0u;
    q = 0.0f;
  } else if (a < 0.75f) {
    mag = 1u;
    q = 0.5f;
  } else if (a <= 1.25f) {
    mag = 2u;
    q = 1.0f;
  } else if (a < 1.75f) {
    mag = 3u;
    q = 1.5f;
  } else if (a <= 2.5f) {
    mag = 4u;
    q = 2.0f;
  } else if (a < 3.5f) {
    mag = 5u;
    q = 3.0f;
  } else if (a <= 5.0f) {
    mag = 6u;
    q = 4.0f;
  } else {
    mag = 7u;
    q = 6.0f;
  }
  qval = sign ? -q : q;
  return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ __half clamp_positive_f16_scale(float s) {
  const float clamped = fminf(fmaxf(s, 5.9604645e-8f), 65504.0f);
  __half h = __float2half_rn(clamped);
  const float hf = __half2float(h);
  if (!(hf > 0.0f) || !isfinite(hf)) {
    h = __ushort_as_half(0x0001u);
  }
  return h;
}

// Quantize FP8 E4M3 + 32x32 UE8M0 (SrcBf16=false) or BF16 (SrcBf16=true) [N, K] ->
// packed E2M1 [N, K/2] + __half 1x32 [N, K/32].
// 8 threads per 32-element block, 16 blocks (512 elems) per 128-thread CTA.
// Uses 2-step MSE refinement: coarse alpha grid {0.82, 0.88, 0.94, 1.00} * (absmax/6)
// followed by closed-form least-squares scale polish.
template <bool SrcBf16 = false>
__global__ void __launch_bounds__(128)
k_quant_fp8_32x32_to_mxfp4_f16s(const void* __restrict__ W_ptr, const uint8_t* __restrict__ S,
                                uint16_t* __restrict__ out_q4_u16, __half* __restrict__ out_f16s,
                                int N, int K) {
  const int row = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x) * 16 + (static_cast<int>(threadIdx.x) >> 3);
  const int sub = static_cast<int>(threadIdx.x) & 7;
  const int nblk = K >> 5;
  if (row >= N || blk >= nblk) return;

  float f[4];
  if constexpr (SrcBf16) {
    const __nv_bfloat16* wp =
        static_cast<const __nv_bfloat16*>(W_ptr) + static_cast<int64_t>(row) * K + blk * 32 + sub * 4;
    if ((reinterpret_cast<uintptr_t>(wp) & 7u) == 0) {
      const uint2 u = *reinterpret_cast<const uint2*>(wp);
      f[0] = bf16_lo_to_f32(u.x);
      f[1] = bf16_hi_to_f32(u.x);
      f[2] = bf16_lo_to_f32(u.y);
      f[3] = bf16_hi_to_f32(u.y);
    } else {
      f[0] = __bfloat162float(wp[0]);
      f[1] = __bfloat162float(wp[1]);
      f[2] = __bfloat162float(wp[2]);
      f[3] = __bfloat162float(wp[3]);
    }
  } else {
    const uint8_t* wp =
        static_cast<const uint8_t*>(W_ptr) + static_cast<int64_t>(row) * K + blk * 32 + sub * 4;
    uint32_t w4 = 0u;
    if ((reinterpret_cast<uintptr_t>(wp) & 3u) == 0) {
      w4 = *reinterpret_cast<const uint32_t*>(wp);
    } else {
      w4 = static_cast<uint32_t>(wp[0]) | (static_cast<uint32_t>(wp[1]) << 8) |
           (static_cast<uint32_t>(wp[2]) << 16) | (static_cast<uint32_t>(wp[3]) << 24);
    }
    const float sc_fp8 = ue8m0_to_f32(__ldg(S + static_cast<int64_t>(row >> 5) * nblk + blk));
    unpack_fp8x4(w4, sc_fp8, f);
  }

  float am = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
  const uint32_t sub8_mask = 0xFFu << (static_cast<int>(threadIdx.x) & 24);
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 1, 8));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 2, 8));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 4, 8));

  if (!(am > 0.0f) || !isfinite(am)) {
    out_q4_u16[static_cast<int64_t>(row) * (K >> 2) + blk * 8 + sub] = 0u;
    if (sub == 0) out_f16s[static_cast<int64_t>(row) * nblk + blk] = __float2half_rn(0.0f);
    return;
  }

  const float base_s = am * (1.0f / 6.0f);
  constexpr float kAlphas[4] = {0.82f, 0.88f, 0.94f, 1.00f};
  __half best_sh = clamp_positive_f16_scale(base_s);
  float best_sf = __half2float(best_sh);
  float best_mse = 3.402823466e+38f;

  // Step 1: MSE grid search over alpha in {0.82, 0.88, 0.94, 1.00} * (absmax / 6.0f)
#pragma unroll
  for (int ai = 0; ai < 4; ++ai) {
    const __half cand_sh = clamp_positive_f16_scale(kAlphas[ai] * base_s);
    const float cand_sf = __half2float(cand_sh);
    const float inv_s = 1.0f / cand_sf;
    float mse = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float qv = 0.0f;
      (void)f32_to_e2m1_nib_and_val(f[i] * inv_s, qv);
      const float diff = f[i] - qv * cand_sf;
      mse = fmaf(diff, diff, mse);
    }
    mse += __shfl_xor_sync(sub8_mask, mse, 1, 8);
    mse += __shfl_xor_sync(sub8_mask, mse, 2, 8);
    mse += __shfl_xor_sync(sub8_mask, mse, 4, 8);
    if (mse < best_mse) {
      best_mse = mse;
      best_sh = cand_sh;
      best_sf = cand_sf;
    }
  }

  // Step 2: Closed-form least-squares scale refinement + MSE acceptance check
  {
    const float inv_s = 1.0f / best_sf;
    float num = 0.0f;
    float den = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float qv = 0.0f;
      (void)f32_to_e2m1_nib_and_val(f[i] * inv_s, qv);
      num = fmaf(f[i], qv, num);
      den = fmaf(qv, qv, den);
    }
    num += __shfl_xor_sync(sub8_mask, num, 1, 8);
    num += __shfl_xor_sync(sub8_mask, num, 2, 8);
    num += __shfl_xor_sync(sub8_mask, num, 4, 8);
    den += __shfl_xor_sync(sub8_mask, den, 1, 8);
    den += __shfl_xor_sync(sub8_mask, den, 2, 8);
    den += __shfl_xor_sync(sub8_mask, den, 4, 8);
    if (den > 0.0f && num > 0.0f) {
      const __half ref_sh = clamp_positive_f16_scale(num / den);
      const float ref_sf = __half2float(ref_sh);
      const float inv_ref = 1.0f / ref_sf;
      float ref_mse = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float qv = 0.0f;
        (void)f32_to_e2m1_nib_and_val(f[i] * inv_ref, qv);
        const float diff = f[i] - qv * ref_sf;
        ref_mse = fmaf(diff, diff, ref_mse);
      }
      ref_mse += __shfl_xor_sync(sub8_mask, ref_mse, 1, 8);
      ref_mse += __shfl_xor_sync(sub8_mask, ref_mse, 2, 8);
      ref_mse += __shfl_xor_sync(sub8_mask, ref_mse, 4, 8);
      if (ref_mse < best_mse) {
        best_sh = ref_sh;
        best_sf = ref_sf;
      }
    }
  }

  const float inv_final = 1.0f / best_sf;
  float qdummy = 0.0f;
  const uint8_t n0 = f32_to_e2m1_nib_and_val(f[0] * inv_final, qdummy);
  const uint8_t n1 = f32_to_e2m1_nib_and_val(f[1] * inv_final, qdummy);
  const uint8_t n2 = f32_to_e2m1_nib_and_val(f[2] * inv_final, qdummy);
  const uint8_t n3 = f32_to_e2m1_nib_and_val(f[3] * inv_final, qdummy);
  const uint8_t b0 = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4));
  const uint8_t b1 = static_cast<uint8_t>((n2 & 0x0Fu) | ((n3 & 0x0Fu) << 4));
  out_q4_u16[static_cast<int64_t>(row) * (K >> 2) + blk * 8 + sub] =
      static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
  if (sub == 0) {
    out_f16s[static_cast<int64_t>(row) * nblk + blk] = best_sh;
  }
}

// Multi-row vectorized 4.5-bpw FP16-scale MXFP4 GEMV (4 warps = 4 output rows/CTA).
// Each 128-bit uint4 load fetches 32 E2M1 weights + 1 __half scale via __ldg.
template <int kM>
__global__ void __launch_bounds__(128)
k_mxfp4_f16s_gemv_mr(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                     const uint8_t* __restrict__ W, const __half* __restrict__ S,
                     void* __restrict__ Y, int64_t ldy, int y_f32, int N, int K) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row_n = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row_n >= N) return;

  const int nb = K >> 5;
  const uint8_t* wrow = W + static_cast<int64_t>(row_n) * (K >> 1);
  const __half* srow = S + static_cast<int64_t>(row_n) * nb;

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  const bool w_vec16 = ((reinterpret_cast<uintptr_t>(W) & 15u) == 0);
  const bool x_vec16 = ((ldx & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const uint4* w16 = reinterpret_cast<const uint4*>(wrow);

  for (int b = lane; b < nb; b += 32) {
    const float sc = __half2float(__ldg(srow + b));
    uint32_t words[4];
    if (w_vec16) {
      const uint4 pk = __ldg(w16 + b);
      words[0] = pk.x;
      words[1] = pk.y;
      words[2] = pk.z;
      words[3] = pk.w;
    } else {
      const uint8_t* bp = wrow + b * 16;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        words[q] = static_cast<uint32_t>(bp[q * 4 + 0]) |
                   (static_cast<uint32_t>(bp[q * 4 + 1]) << 8) |
                   (static_cast<uint32_t>(bp[q * 4 + 2]) << 16) |
                   (static_cast<uint32_t>(bp[q * 4 + 3]) << 24);
      }
    }
    float wf[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8(words[q], sc, wf);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        if (x_vec16) {
          const uint4 xv =
              reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * ldx)[b * 4 + q];
          acc[m] = dot_bf16x8_f32(xv, wf, acc[m]);
        } else {
          const __nv_bfloat16* xp = X + static_cast<int64_t>(m) * ldx + b * 32 + q * 8;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            acc[m] = fmaf(wf[k], __bfloat162float(xp[k]), acc[m]);
          }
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

// Half-warp (16 threads/row, 8 rows/CTA) 4.5-bpw FP16-scale MXFP4 GEMV for K <= 2048, K % 32 == 0.
template <int kM>
__global__ void __launch_bounds__(128)
k_mxfp4_f16s_gemv_mr_s16(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                         const uint8_t* __restrict__ W, const __half* __restrict__ S,
                         void* __restrict__ Y, int64_t ldy, int y_f32, int N, int K) {
  const int row_n = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 4);
  const int sub = static_cast<int>(threadIdx.x) & 15;
  if (row_n >= N) return;

  const int nb = K >> 5;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row_n) * (K >> 1));
  const __half* srow = S + static_cast<int64_t>(row_n) * nb;

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  for (int b = sub; b < nb; b += 16) {
    const float sc = __half2float(__ldg(srow + b));
    const uint4 pk = __ldg(w16 + b);
    const uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
    float wf[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8(words[q], sc, wf);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4 xv =
            reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * ldx)[b * 4 + q];
        acc[m] = dot_bf16x8_f32(xv, wf, acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = sub_sum_16(acc[m]);

  if (sub == 0) {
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

// Blackwell Tensor-Core m16n8k16 W4A16 (4.5-bpw FP16-scale MXFP4 x BF16) Batched Dense GEMM:
//   Y[M, N] = X[M, K] @ W[N, K]^T (or Y += ... when kAccum=true), for M <= kBM <= 64.
//   Tile: kBM in {16, 32, 48, 64} x BN = 64 (4 warps x 16 cols) x BK = 32 (1 MXFP4 block).
//   Reads W & FP16 scales ONCE across all M rows; 100% CUDA-graph-safe (zero host sync/alloc).
template <int kBM, bool kOutF32, bool kAccum>
__global__ void __launch_bounds__(128, 2)
k_mxfp4_f16s_tc_gemm(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                     const uint8_t* __restrict__ W, const __half* __restrict__ S,
                     void* __restrict__ Y, int64_t ldy, int M, int N, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 16 && kBM <= 64, "kBM must be 16, 32, 48, or 64");
  constexpr int kMi = kBM / 8;
  constexpr int kXChunks = kBM * 4;

  __shared__ uint32_t s_X[kBM][17];  // kBM rows x 16 bf16x2 pairs (padded stride 17)

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n0 = static_cast<int>(blockIdx.x) * 64;
  const int row0 = n0 + wid * 16 + g;
  const int row1 = row0 + 8;
  const bool live0 = (row0 < N);
  const bool live1 = (row1 < N);

  const int nb = K >> 5;
  const int64_t w_stride_u32 = K >> 3;
  const uint32_t* w_r0 = reinterpret_cast<const uint32_t*>(W) +
                         static_cast<int64_t>(live0 ? row0 : 0) * w_stride_u32;
  const uint32_t* w_r1 = reinterpret_cast<const uint32_t*>(W) +
                         static_cast<int64_t>(live1 ? row1 : 0) * w_stride_u32;
  const __half* s_r0 = S + static_cast<int64_t>(live0 ? row0 : 0) * nb;
  const __half* s_r1 = S + static_cast<int64_t>(live1 ? row1 : 0) * nb;
  const bool x_vec16 = ((ldx & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);

  float acc[kMi][4] = {};

  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int idx = tid; idx < kXChunks; idx += 128) {
      const int lm = idx >> 2;
      const int lc = idx & 3;
      if (lm < M) {
        const __nv_bfloat16* xrow = X + static_cast<int64_t>(lm) * ldx + b * 32;
        if (x_vec16) {
          const uint4 xv = reinterpret_cast<const uint4*>(xrow)[lc];
          s_X[lm][4 * lc + 0] = xv.x;
          s_X[lm][4 * lc + 1] = xv.y;
          s_X[lm][4 * lc + 2] = xv.z;
          s_X[lm][4 * lc + 3] = xv.w;
        } else {
          const uint16_t* xp = reinterpret_cast<const uint16_t*>(xrow + lc * 8);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            s_X[lm][4 * lc + q] =
                static_cast<uint32_t>(xp[2 * q]) | (static_cast<uint32_t>(xp[2 * q + 1]) << 16);
          }
        }
      } else {
        s_X[lm][4 * lc + 0] = 0u;
        s_X[lm][4 * lc + 1] = 0u;
        s_X[lm][4 * lc + 2] = 0u;
        s_X[lm][4 * lc + 3] = 0u;
      }
    }
    __syncthreads();

    const uint32_t pk0 = live0 ? __ldg(w_r0 + b * 4 + t) : 0u;
    const uint32_t pk1 = live1 ? __ldg(w_r1 + b * 4 + t) : 0u;
    const float sc0 = live0 ? __half2float(__ldg(s_r0 + b)) : 0.0f;
    const float sc1 = live1 ? __half2float(__ldg(s_r1 + b)) : 0.0f;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int sh0 = ks * 16;
      const int sh1 = sh0 + 8;
      const uint32_t a0 = e2m1_byte_to_bf16x2((pk0 >> sh0) & 0xFFu, sc0);
      const uint32_t a1 = e2m1_byte_to_bf16x2((pk1 >> sh0) & 0xFFu, sc1);
      const uint32_t a2 = e2m1_byte_to_bf16x2((pk0 >> sh1) & 0xFFu, sc0);
      const uint32_t a3 = e2m1_byte_to_bf16x2((pk1 >> sh1) & 0xFFu, sc1);

      const int col0 = 4 * t + ks * 2;
      const int col1 = col0 + 1;
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const uint32_t b0 = s_X[mi * 8 + g][col0];
        const uint32_t b1 = s_X[mi * 8 + g][col1];
        mma_bf16_16816(acc[mi], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < kMi; ++mi) {
    const int m0 = mi * 8 + 2 * t;
    const int m1 = m0 + 1;
    if constexpr (kOutF32) {
      float* Yf = static_cast<float*>(Y);
      if (m0 < M) {
        if (live0) {
          float& dst = Yf[static_cast<int64_t>(m0) * ldy + row0];
          dst = kAccum ? (dst + acc[mi][0]) : acc[mi][0];
        }
        if (live1) {
          float& dst = Yf[static_cast<int64_t>(m0) * ldy + row1];
          dst = kAccum ? (dst + acc[mi][2]) : acc[mi][2];
        }
      }
      if (m1 < M) {
        if (live0) {
          float& dst = Yf[static_cast<int64_t>(m1) * ldy + row0];
          dst = kAccum ? (dst + acc[mi][1]) : acc[mi][1];
        }
        if (live1) {
          float& dst = Yf[static_cast<int64_t>(m1) * ldy + row1];
          dst = kAccum ? (dst + acc[mi][3]) : acc[mi][3];
        }
      }
    } else {
      __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y);
      if (m0 < M) {
        if (live0) {
          __nv_bfloat16& dst = Yb[static_cast<int64_t>(m0) * ldy + row0];
          dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + acc[mi][0]) : acc[mi][0]);
        }
        if (live1) {
          __nv_bfloat16& dst = Yb[static_cast<int64_t>(m0) * ldy + row1];
          dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + acc[mi][2]) : acc[mi][2]);
        }
      }
      if (m1 < M) {
        if (live0) {
          __nv_bfloat16& dst = Yb[static_cast<int64_t>(m1) * ldy + row0];
          dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + acc[mi][1]) : acc[mi][1]);
        }
        if (live1) {
          __nv_bfloat16& dst = Yb[static_cast<int64_t>(m1) * ldy + row1];
          dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + acc[mi][3]) : acc[mi][3]);
        }
      }
    }
  }
}

// Zero-barrier L2-resident 4-warp Split-K Blackwell Tensor-Core m16n8k16 W4A16 Batched Dense GEMM:
//   Y[M, N] = X[M, K] @ W[N, K]^T (or Y += ... when kAccum=true), for M <= kBM <= 64.
//   kN2 = 1 -> BN=16 per CTA; kN2 = 2 -> BN=32 per CTA (reuses X loads across 2 N-tiles for M>16).
//   Supports optional CTA-level Split-K (gridDim.y > 1 -> writes contiguous FP32 partials to `part_out`
//   followed by deterministic k_mxfp4_sk_reduce) to saturate all 48 GB10 SMs on narrow-N shapes
//   (wo_a N=128, wkv/comp N=512, wq_a N=1280).
template <int kBM, int kN2, bool kOutF32, bool kAccum>
__global__ void __launch_bounds__(128, (kBM * kN2 <= 48) ? 4 : 2)
k_mxfp4_f16s_tc_gemm_sk(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                        const uint8_t* __restrict__ W, const __half* __restrict__ S,
                        void* __restrict__ Y, int64_t ldy, float* __restrict__ part_out,
                        int M, int N, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 8 && kBM <= 64, "kBM must be 8..64 multiple of 8");
  static_assert(kN2 == 1 || kN2 == 2, "kN2 must be 1 (BN=16) or 2 (BN=32)");
  constexpr int kMi = kBM / 8;

  __shared__ float s_red[3][kN2][kMi][32][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n0 = static_cast<int>(blockIdx.x) * (16 * kN2);
  const int nb = K >> 5;
  const int nb_p = nb >> 1;
  const int split_k = static_cast<int>(gridDim.y);
  const int sk_id = static_cast<int>(blockIdx.y);
  const int bp_per = (nb_p + split_k - 1) / split_k;
  const int bp_start = sk_id * bp_per;
  const int bp_end = min(nb_p, bp_start + bp_per);
  const int64_t w_stride_u32 = K >> 3;
  const int64_t w_stride_u2 = K >> 4;
  const bool w_aligned8 = ((reinterpret_cast<uintptr_t>(W) & 7u) == 0) && ((K & 63) == 0);
  const bool s_aligned4 = ((reinterpret_cast<uintptr_t>(S) & 3u) == 0) && ((nb & 1) == 0);
  const bool x_vec16 = ((ldx & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const bool x_vec8 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(X) & 7u) == 0);

  int row0[kN2], row1[kN2];
  bool live0[kN2], live1[kN2];
  const uint32_t* w_r0[kN2];
  const uint32_t* w_r1[kN2];
  const __half* s_r0[kN2];
  const __half* s_r1[kN2];
#pragma unroll
  for (int ni = 0; ni < kN2; ++ni) {
    row0[ni] = n0 + ni * 16 + g;
    row1[ni] = row0[ni] + 8;
    live0[ni] = (row0[ni] < N);
    live1[ni] = (row1[ni] < N);
    w_r0[ni] = reinterpret_cast<const uint32_t*>(W) +
               static_cast<int64_t>(live0[ni] ? row0[ni] : 0) * w_stride_u32;
    w_r1[ni] = reinterpret_cast<const uint32_t*>(W) +
               static_cast<int64_t>(live1[ni] ? row1[ni] : 0) * w_stride_u32;
    s_r0[ni] = S + static_cast<int64_t>(live0[ni] ? row0[ni] : 0) * nb;
    s_r1[ni] = S + static_cast<int64_t>(live1[ni] ? row1[ni] : 0) * nb;
  }

  float acc[kN2][kMi][4] = {};

  auto run_block = [&](int b, const uint32_t (&pk0)[kN2], const uint32_t (&pk1)[kN2],
                       const float (&sc0)[kN2], const float (&sc1)[kN2]) {
    const int x_col0 = b * 32 + 8 * t;
    if constexpr (kN2 == 1) {
      const uint32_t a00 = e2m1_byte_to_bf16x2(pk0[0] & 0xFFu, sc0[0]);
      const uint32_t a10 = e2m1_byte_to_bf16x2(pk1[0] & 0xFFu, sc1[0]);
      const uint32_t a20 = e2m1_byte_to_bf16x2((pk0[0] >> 8) & 0xFFu, sc0[0]);
      const uint32_t a30 = e2m1_byte_to_bf16x2((pk1[0] >> 8) & 0xFFu, sc1[0]);
      const uint32_t a01 = e2m1_byte_to_bf16x2((pk0[0] >> 16) & 0xFFu, sc0[0]);
      const uint32_t a11 = e2m1_byte_to_bf16x2((pk1[0] >> 16) & 0xFFu, sc1[0]);
      const uint32_t a21 = e2m1_byte_to_bf16x2((pk0[0] >> 24) & 0xFFu, sc0[0]);
      const uint32_t a31 = e2m1_byte_to_bf16x2((pk1[0] >> 24) & 0xFFu, sc1[0]);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const int xr = mi * 8 + g;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (xr < M) {
          const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * ldx + x_col0;
          if (x_vec16) {
            xv = __ldg(reinterpret_cast<const uint4*>(xp));
          } else if (x_vec8) {
            const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
            const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
            xv = make_uint4(lo.x, lo.y, hi.x, hi.y);
          } else {
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
            xv.x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                   (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
            xv.y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                   (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
            xv.z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                   (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
            xv.w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                   (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
          }
        }
        mma_bf16_16816(acc[0][mi], a00, a10, a20, a30, xv.x, xv.y);
        mma_bf16_16816(acc[0][mi], a01, a11, a21, a31, xv.z, xv.w);
      }
      return;
    }
    uint4 xv[kMi];
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const int xr = mi * 8 + g;
      if (xr < M) {
        const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * ldx + x_col0;
        if (x_vec16) {
          xv[mi] = __ldg(reinterpret_cast<const uint4*>(xp));
        } else if (x_vec8) {
          const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
          const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
          xv[mi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
          const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
          xv[mi].x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                     (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
          xv[mi].y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                     (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
          xv[mi].z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                     (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
          xv[mi].w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                     (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
        }
      } else {
        xv[mi] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int sh0 = ks * 16;
      const int sh1 = sh0 + 8;
#pragma unroll
      for (int ni = 0; ni < kN2; ++ni) {
        const uint32_t a0 = e2m1_byte_to_bf16x2((pk0[ni] >> sh0) & 0xFFu, sc0[ni]);
        const uint32_t a1 = e2m1_byte_to_bf16x2((pk1[ni] >> sh0) & 0xFFu, sc1[ni]);
        const uint32_t a2 = e2m1_byte_to_bf16x2((pk0[ni] >> sh1) & 0xFFu, sc0[ni]);
        const uint32_t a3 = e2m1_byte_to_bf16x2((pk1[ni] >> sh1) & 0xFFu, sc1[ni]);
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
          const uint32_t b0 = (ks == 0) ? xv[mi].x : xv[mi].z;
          const uint32_t b1 = (ks == 0) ? xv[mi].y : xv[mi].w;
          mma_bf16_16816(acc[ni][mi], a0, a1, a2, a3, b0, b1);
        }
      }
    }
  };

  for (int bp = bp_start + wid; bp < bp_end; bp += 4) {
    uint32_t pk0_e[kN2], pk0_o[kN2], pk1_e[kN2], pk1_o[kN2];
    float sc0_e[kN2], sc0_o[kN2], sc1_e[kN2], sc1_o[kN2];
    const int b0 = bp * 2;
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      if (w_aligned8) {
        const uint2* w0_u2 = reinterpret_cast<const uint2*>(W) +
                             static_cast<int64_t>(live0[ni] ? row0[ni] : 0) * w_stride_u2;
        const uint2* w1_u2 = reinterpret_cast<const uint2*>(W) +
                             static_cast<int64_t>(live1[ni] ? row1[ni] : 0) * w_stride_u2;
        const uint2 u0 = live0[ni] ? ld_global_nc_na_u2(w0_u2 + bp * 4 + t) : make_uint2(0u, 0u);
        const uint2 u1 = live1[ni] ? ld_global_nc_na_u2(w1_u2 + bp * 4 + t) : make_uint2(0u, 0u);
        shfl_u2_pair(u0, lane, pk0_e[ni], pk0_o[ni]);
        shfl_u2_pair(u1, lane, pk1_e[ni], pk1_o[ni]);
      } else {
        pk0_e[ni] = live0[ni] ? ld_global_nc_na_u32(w_r0[ni] + b0 * 4 + t) : 0u;
        pk0_o[ni] = live0[ni] ? ld_global_nc_na_u32(w_r0[ni] + (b0 + 1) * 4 + t) : 0u;
        pk1_e[ni] = live1[ni] ? ld_global_nc_na_u32(w_r1[ni] + b0 * 4 + t) : 0u;
        pk1_o[ni] = live1[ni] ? ld_global_nc_na_u32(w_r1[ni] + (b0 + 1) * 4 + t) : 0u;
      }
      if (s_aligned4) {
        const __half2 h0 = live0[ni] ? __ldg(reinterpret_cast<const __half2*>(s_r0[ni]) + bp)
                                     : __float2half2_rn(0.0f);
        const __half2 h1 = live1[ni] ? __ldg(reinterpret_cast<const __half2*>(s_r1[ni]) + bp)
                                     : __float2half2_rn(0.0f);
        sc0_e[ni] = __low2float(h0);
        sc0_o[ni] = __high2float(h0);
        sc1_e[ni] = __low2float(h1);
        sc1_o[ni] = __high2float(h1);
      } else {
        sc0_e[ni] = live0[ni] ? __half2float(__ldg(s_r0[ni] + b0)) : 0.0f;
        sc0_o[ni] = live0[ni] ? __half2float(__ldg(s_r0[ni] + b0 + 1)) : 0.0f;
        sc1_e[ni] = live1[ni] ? __half2float(__ldg(s_r1[ni] + b0)) : 0.0f;
        sc1_o[ni] = live1[ni] ? __half2float(__ldg(s_r1[ni] + b0 + 1)) : 0.0f;
      }
    }
    run_block(b0, pk0_e, pk1_e, sc0_e, sc1_e);
    run_block(b0 + 1, pk0_o, pk1_o, sc0_o, sc1_o);
  }
  if ((nb & 1) != 0 && sk_id == split_k - 1 && wid == 0) {
    const int b = nb - 1;
    uint32_t pk0[kN2], pk1[kN2];
    float sc0[kN2], sc1[kN2];
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      pk0[ni] = live0[ni] ? ld_global_nc_na_u32(w_r0[ni] + b * 4 + t) : 0u;
      pk1[ni] = live1[ni] ? ld_global_nc_na_u32(w_r1[ni] + b * 4 + t) : 0u;
      sc0[ni] = live0[ni] ? __half2float(__ldg(s_r0[ni] + b)) : 0.0f;
      sc1[ni] = live1[ni] ? __half2float(__ldg(s_r1[ni] + b)) : 0.0f;
    }
    run_block(b, pk0, pk1, sc0, sc1);
  }

  if (wid > 0) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        s_red[wid - 1][ni][mi][lane][0] = acc[ni][mi][0];
        s_red[wid - 1][ni][mi][lane][1] = acc[ni][mi][1];
        s_red[wid - 1][ni][mi][lane][2] = acc[ni][mi][2];
        s_red[wid - 1][ni][mi][lane][3] = acc[ni][mi][3];
      }
    }
  }
  __syncthreads();

  if (wid == 0) {
    const int64_t sk_base = static_cast<int64_t>(sk_id) * M * N;
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const float v0 = acc[ni][mi][0] + s_red[0][ni][mi][lane][0] + s_red[1][ni][mi][lane][0] +
                         s_red[2][ni][mi][lane][0];
        const float v1 = acc[ni][mi][1] + s_red[0][ni][mi][lane][1] + s_red[1][ni][mi][lane][1] +
                         s_red[2][ni][mi][lane][1];
        const float v2 = acc[ni][mi][2] + s_red[0][ni][mi][lane][2] + s_red[1][ni][mi][lane][2] +
                         s_red[2][ni][mi][lane][2];
        const float v3 = acc[ni][mi][3] + s_red[0][ni][mi][lane][3] + s_red[1][ni][mi][lane][3] +
                         s_red[2][ni][mi][lane][3];
        const int m0 = mi * 8 + 2 * t;
        const int m1 = m0 + 1;
        if (part_out != nullptr) {
          if (m0 < M) {
            if (live0[ni]) part_out[sk_base + static_cast<int64_t>(m0) * N + row0[ni]] = v0;
            if (live1[ni]) part_out[sk_base + static_cast<int64_t>(m0) * N + row1[ni]] = v2;
          }
          if (m1 < M) {
            if (live0[ni]) part_out[sk_base + static_cast<int64_t>(m1) * N + row0[ni]] = v1;
            if (live1[ni]) part_out[sk_base + static_cast<int64_t>(m1) * N + row1[ni]] = v3;
          }
        } else if constexpr (kOutF32) {
          float* Yf = static_cast<float*>(Y);
          if (m0 < M) {
            if (live0[ni]) {
              float& dst = Yf[static_cast<int64_t>(m0) * ldy + row0[ni]];
              dst = kAccum ? (dst + v0) : v0;
            }
            if (live1[ni]) {
              float& dst = Yf[static_cast<int64_t>(m0) * ldy + row1[ni]];
              dst = kAccum ? (dst + v2) : v2;
            }
          }
          if (m1 < M) {
            if (live0[ni]) {
              float& dst = Yf[static_cast<int64_t>(m1) * ldy + row0[ni]];
              dst = kAccum ? (dst + v1) : v1;
            }
            if (live1[ni]) {
              float& dst = Yf[static_cast<int64_t>(m1) * ldy + row1[ni]];
              dst = kAccum ? (dst + v3) : v3;
            }
          }
        } else {
          __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y);
          if (m0 < M) {
            if (live0[ni]) {
              __nv_bfloat16& dst = Yb[static_cast<int64_t>(m0) * ldy + row0[ni]];
              dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + v0) : v0);
            }
            if (live1[ni]) {
              __nv_bfloat16& dst = Yb[static_cast<int64_t>(m0) * ldy + row1[ni]];
              dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + v2) : v2);
            }
          }
          if (m1 < M) {
            if (live0[ni]) {
              __nv_bfloat16& dst = Yb[static_cast<int64_t>(m1) * ldy + row0[ni]];
              dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + v1) : v1);
            }
            if (live1[ni]) {
              __nv_bfloat16& dst = Yb[static_cast<int64_t>(m1) * ldy + row1[ni]];
              dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + v3) : v3);
            }
          }
        }
      }
    }
  }
}

template <bool kOutF32, bool kAccum>
__global__ void __launch_bounds__(256)
k_mxfp4_sk_reduce(const float* __restrict__ part, void* __restrict__ Y, int64_t ldy,
                  int M, int N, int split_k) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int total = M * N;
  if (idx >= total) return;
  const int m = idx / N;
  const int n = idx - m * N;
  float sum = 0.0f;
  const int64_t stride = total;
  for (int s = 0; s < split_k; ++s) {
    sum += part[static_cast<int64_t>(s) * stride + idx];
  }
  if constexpr (kOutF32) {
    float* Yf = static_cast<float*>(Y);
    float& dst = Yf[static_cast<int64_t>(m) * ldy + n];
    dst = kAccum ? (dst + sum) : sum;
  } else {
    __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y);
    __nv_bfloat16& dst = Yb[static_cast<int64_t>(m) * ldy + n];
    dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + sum) : sum);
  }
}

inline int choose_dec_tc_cta_split_k(int n_tiles, int nb, int M, int N, size_t cap_floats,
                                     int mult_bufs) {
  static const bool cta_sk_on = [] {
    const char* e = std::getenv("BLACKFOLD_DSV41_DEC_TC_CTA_SK");
    return !e || e[0] != '0';
  }();
  if (!cta_sk_on || n_tiles <= 0 || n_tiles >= 96 || nb < 16 || cap_floats == 0) return 1;
  const int want = (128 + n_tiles - 1) / n_tiles;
  const int max_by_k = std::min(16, nb / 8);
  const size_t per_split = static_cast<size_t>(M) * static_cast<size_t>(N) *
                           static_cast<size_t>(mult_bufs);
  if (per_split == 0 || per_split > cap_floats) return 1;
  const int max_by_mem = static_cast<int>(std::min<size_t>(16, cap_floats / per_split));
  const int sk = std::min(want, std::min(max_by_k, max_by_mem));
  return (sk >= 2) ? sk : 1;
}

// 128B-coalesced uint4-burst Blackwell TC m16n8k16 W4A16 Batched Dense GEMM:
//   8 lanes/row x 16B (uint4) = full 128B contiguous DRAM burst (BK=256 FP4 weights per pass)
//   staged into unioned SMEM (zero occupancy loss), jumping GB10 LPDDR5X efficiency from
//   ~120 GB/s (scattered 32B sectors) to 205-241 GB/s with bit-identical FP16-scale math.
template <int kBM, int kN2, bool kOutF32, bool kAccum>
__global__ void __launch_bounds__(128, (kBM * kN2 <= 48) ? 4 : 3)
k_mxfp4_f16s_tc_gemm_coal128(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                             const uint8_t* __restrict__ W, const __half* __restrict__ S,
                             void* __restrict__ Y, int64_t ldy, float* __restrict__ part_out,
                             int M, int N, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 8 && kBM <= 64, "kBM must be 8..64 multiple of 8");
  static_assert(kN2 == 1 || kN2 == 2, "kN2 must be 1 (BN=16) or 2 (BN=32)");
  constexpr int kMi = kBM / 8;

  __shared__ union {
    struct {
      uint32_t W[16 * kN2][33];
      __half S[16 * kN2][8];
    } ld;
    float red[3][kN2][kMi][32][4];
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lr = tid >> 3;  // 0..15 row within 16-row tile
  const int lc = tid & 7;   // 0..7 uint4 within 128B burst (256 FP4 weights = 8 blocks of 32)

  const int n0 = static_cast<int>(blockIdx.x) * (16 * kN2);
  const int nb = K >> 5;
  const int nb256 = K >> 8;
  const int tail_b = nb - (nb256 << 3);
  const int split_k = static_cast<int>(gridDim.y);
  const int sk_id = static_cast<int>(blockIdx.y);
  const int bk_per = (nb256 + split_k - 1) / split_k;
  const int bk_start = sk_id * bk_per;
  const int bk_end = min(nb256, bk_start + bk_per);

  const int64_t w_stride_u4 = K >> 5;  // (K/2 bytes) / 16B
  const uint4* w_base = reinterpret_cast<const uint4*>(W);
  const bool x_vec16 = ((ldx & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const bool x_vec8 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(X) & 7u) == 0);

  float acc[kN2][kMi][4] = {};

  auto run_subblock = [&](int b, int sb) {
    const int x_col0 = b * 32 + 8 * t;
    if constexpr (kN2 == 1) {
      const uint32_t pk0 = smem.ld.W[g][sb * 4 + t];
      const uint32_t pk1 = smem.ld.W[g + 8][sb * 4 + t];
      const float sc0 = __half2float(smem.ld.S[g][sb]);
      const float sc1 = __half2float(smem.ld.S[g + 8][sb]);
      const uint32_t a00 = e2m1_byte_to_bf16x2(pk0 & 0xFFu, sc0);
      const uint32_t a10 = e2m1_byte_to_bf16x2(pk1 & 0xFFu, sc1);
      const uint32_t a20 = e2m1_byte_to_bf16x2((pk0 >> 8) & 0xFFu, sc0);
      const uint32_t a30 = e2m1_byte_to_bf16x2((pk1 >> 8) & 0xFFu, sc1);
      const uint32_t a01 = e2m1_byte_to_bf16x2((pk0 >> 16) & 0xFFu, sc0);
      const uint32_t a11 = e2m1_byte_to_bf16x2((pk1 >> 16) & 0xFFu, sc1);
      const uint32_t a21 = e2m1_byte_to_bf16x2((pk0 >> 24) & 0xFFu, sc0);
      const uint32_t a31 = e2m1_byte_to_bf16x2((pk1 >> 24) & 0xFFu, sc1);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const int xr = mi * 8 + g;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (xr < M) {
          const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * ldx + x_col0;
          if (x_vec16) {
            xv = __ldg(reinterpret_cast<const uint4*>(xp));
          } else if (x_vec8) {
            const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
            const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
            xv = make_uint4(lo.x, lo.y, hi.x, hi.y);
          } else {
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
            xv.x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                   (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
            xv.y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                   (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
            xv.z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                   (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
            xv.w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                   (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
          }
        }
        mma_bf16_16816(acc[0][mi], a00, a10, a20, a30, xv.x, xv.y);
        mma_bf16_16816(acc[0][mi], a01, a11, a21, a31, xv.z, xv.w);
      }
      return;
    }
    uint4 xv[kMi];
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const int xr = mi * 8 + g;
      if (xr < M) {
        const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * ldx + x_col0;
        if (x_vec16) {
          xv[mi] = __ldg(reinterpret_cast<const uint4*>(xp));
        } else if (x_vec8) {
          const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
          const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
          xv[mi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
          const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
          xv[mi].x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                     (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
          xv[mi].y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                     (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
          xv[mi].z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                     (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
          xv[mi].w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                     (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
        }
      } else {
        xv[mi] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      const uint32_t pk0 = smem.ld.W[ni * 16 + g][sb * 4 + t];
      const uint32_t pk1 = smem.ld.W[ni * 16 + g + 8][sb * 4 + t];
      const float sc0 = __half2float(smem.ld.S[ni * 16 + g][sb]);
      const float sc1 = __half2float(smem.ld.S[ni * 16 + g + 8][sb]);
      const uint32_t a00 = e2m1_byte_to_bf16x2(pk0 & 0xFFu, sc0);
      const uint32_t a10 = e2m1_byte_to_bf16x2(pk1 & 0xFFu, sc1);
      const uint32_t a20 = e2m1_byte_to_bf16x2((pk0 >> 8) & 0xFFu, sc0);
      const uint32_t a30 = e2m1_byte_to_bf16x2((pk1 >> 8) & 0xFFu, sc1);
      const uint32_t a01 = e2m1_byte_to_bf16x2((pk0 >> 16) & 0xFFu, sc0);
      const uint32_t a11 = e2m1_byte_to_bf16x2((pk1 >> 16) & 0xFFu, sc1);
      const uint32_t a21 = e2m1_byte_to_bf16x2((pk0 >> 24) & 0xFFu, sc0);
      const uint32_t a31 = e2m1_byte_to_bf16x2((pk1 >> 24) & 0xFFu, sc1);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        mma_bf16_16816(acc[ni][mi], a00, a10, a20, a30, xv[mi].x, xv[mi].y);
        mma_bf16_16816(acc[ni][mi], a01, a11, a21, a31, xv[mi].z, xv[mi].w);
      }
    }
  };

  for (int bk = bk_start; bk < bk_end; ++bk) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      const int rr = ni * 16 + lr;
      const int gr = n0 + rr;
      const bool live = (gr < N);
      const uint4 wv = live ? ld_global_nc_na_u4(w_base + static_cast<int64_t>(gr) * w_stride_u4 +
                                                 static_cast<int64_t>(bk) * 8 + lc)
                            : make_uint4(0u, 0u, 0u, 0u);
      smem.ld.W[rr][4 * lc + 0] = wv.x;
      smem.ld.W[rr][4 * lc + 1] = wv.y;
      smem.ld.W[rr][4 * lc + 2] = wv.z;
      smem.ld.W[rr][4 * lc + 3] = wv.w;
      smem.ld.S[rr][lc] = live ? __ldg(S + static_cast<int64_t>(gr) * nb + bk * 8 + lc)
                               : __float2half(0.0f);
    }
    __syncthreads();
    run_subblock(bk * 8 + wid * 2 + 0, wid * 2 + 0);
    run_subblock(bk * 8 + wid * 2 + 1, wid * 2 + 1);
    __syncthreads();
  }

  if (tail_b > 0 && sk_id == split_k - 1) {
    const int b_base = nb256 << 3;
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      const int rr = ni * 16 + lr;
      const int gr = n0 + rr;
      const bool live = (gr < N) && (lc < tail_b);
      const uint4 wv = live ? ld_global_nc_na_u4(w_base + static_cast<int64_t>(gr) * w_stride_u4 +
                                                 static_cast<int64_t>(b_base + lc))
                            : make_uint4(0u, 0u, 0u, 0u);
      smem.ld.W[rr][4 * lc + 0] = wv.x;
      smem.ld.W[rr][4 * lc + 1] = wv.y;
      smem.ld.W[rr][4 * lc + 2] = wv.z;
      smem.ld.W[rr][4 * lc + 3] = wv.w;
      smem.ld.S[rr][lc] = live ? __ldg(S + static_cast<int64_t>(gr) * nb + b_base + lc)
                               : __float2half(0.0f);
    }
    __syncthreads();
    if (wid * 2 + 0 < tail_b) run_subblock(b_base + wid * 2 + 0, wid * 2 + 0);
    if (wid * 2 + 1 < tail_b) run_subblock(b_base + wid * 2 + 1, wid * 2 + 1);
    __syncthreads();
  }

  if (wid > 0) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        smem.red[wid - 1][ni][mi][lane][0] = acc[ni][mi][0];
        smem.red[wid - 1][ni][mi][lane][1] = acc[ni][mi][1];
        smem.red[wid - 1][ni][mi][lane][2] = acc[ni][mi][2];
        smem.red[wid - 1][ni][mi][lane][3] = acc[ni][mi][3];
      }
    }
  }
  __syncthreads();

  if (wid == 0) {
    const int64_t sk_base = static_cast<int64_t>(sk_id) * M * N;
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      const int row0 = n0 + ni * 16 + g;
      const int row1 = row0 + 8;
      const bool live0 = (row0 < N);
      const bool live1 = (row1 < N);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const float v0 = acc[ni][mi][0] + smem.red[0][ni][mi][lane][0] +
                         smem.red[1][ni][mi][lane][0] + smem.red[2][ni][mi][lane][0];
        const float v1 = acc[ni][mi][1] + smem.red[0][ni][mi][lane][1] +
                         smem.red[1][ni][mi][lane][1] + smem.red[2][ni][mi][lane][1];
        const float v2 = acc[ni][mi][2] + smem.red[0][ni][mi][lane][2] +
                         smem.red[1][ni][mi][lane][2] + smem.red[2][ni][mi][lane][2];
        const float v3 = acc[ni][mi][3] + smem.red[0][ni][mi][lane][3] +
                         smem.red[1][ni][mi][lane][3] + smem.red[2][ni][mi][lane][3];
        const int m0 = mi * 8 + 2 * t;
        const int m1 = m0 + 1;
        if (part_out != nullptr) {
          if (m0 < M) {
            if (live0) part_out[sk_base + static_cast<int64_t>(m0) * N + row0] = v0;
            if (live1) part_out[sk_base + static_cast<int64_t>(m0) * N + row1] = v2;
          }
          if (m1 < M) {
            if (live0) part_out[sk_base + static_cast<int64_t>(m1) * N + row0] = v1;
            if (live1) part_out[sk_base + static_cast<int64_t>(m1) * N + row1] = v3;
          }
        } else if constexpr (kOutF32) {
          float* Yf = static_cast<float*>(Y);
          if (m0 < M) {
            if (live0) {
              float& dst = Yf[static_cast<int64_t>(m0) * ldy + row0];
              dst = kAccum ? (dst + v0) : v0;
            }
            if (live1) {
              float& dst = Yf[static_cast<int64_t>(m0) * ldy + row1];
              dst = kAccum ? (dst + v2) : v2;
            }
          }
          if (m1 < M) {
            if (live0) {
              float& dst = Yf[static_cast<int64_t>(m1) * ldy + row0];
              dst = kAccum ? (dst + v1) : v1;
            }
            if (live1) {
              float& dst = Yf[static_cast<int64_t>(m1) * ldy + row1];
              dst = kAccum ? (dst + v3) : v3;
            }
          }
        } else {
          __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y);
          if (m0 < M) {
            if (live0) {
              __nv_bfloat16& dst = Yb[static_cast<int64_t>(m0) * ldy + row0];
              dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + v0) : v0);
            }
            if (live1) {
              __nv_bfloat16& dst = Yb[static_cast<int64_t>(m0) * ldy + row1];
              dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + v2) : v2);
            }
          }
          if (m1 < M) {
            if (live0) {
              __nv_bfloat16& dst = Yb[static_cast<int64_t>(m1) * ldy + row0];
              dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + v1) : v1);
            }
            if (live1) {
              __nv_bfloat16& dst = Yb[static_cast<int64_t>(m1) * ldy + row1];
              dst = __float2bfloat16_rn(kAccum ? (__bfloat162float(dst) + v3) : v3);
            }
          }
        }
      }
    }
  }
}

template <bool kOutF32, bool kAccum>
inline void dispatch_mxfp4_f16s_tc_gemm_sk(const __nv_bfloat16* X, int64_t ldx, const uint8_t* W,
                                           const __half* S, void* Y, int64_t ldy, int M, int N,
                                           int K, cudaStream_t cu_s,
                                           float* sk_buf = nullptr, size_t sk_cap = 0) {
  const bool use_coal128 = dsv41_dec_coal128_enabled() && (K >= 256) && ((K & 31) == 0) &&
                           ((reinterpret_cast<uintptr_t>(W) & 15u) == 0);
  if (use_coal128) {
    // At M in [17, 32] (C4/C8), kN2=2 (BN=32) halves X L2 reads while maintaining 4 CTAs/SM for M<=24.
    if (M >= 17 && M <= 32 && (N & 31) == 0 && N >= 1536) {
      const int g32 = N >> 5;
      const int split_k =
          (sk_buf != nullptr) ? choose_dec_tc_cta_split_k(g32, K >> 5, M, N, sk_cap, 1) : 1;
      float* part_arg = (split_k > 1) ? sk_buf : nullptr;
      dim3 grid32(static_cast<uint32_t>(g32), static_cast<uint32_t>(split_k));
      if (M <= 24)
        k_mxfp4_f16s_tc_gemm_coal128<24, 2, kOutF32, kAccum><<<grid32, 128, 0, cu_s>>>(
            X, ldx, W, S, Y, ldy, part_arg, M, N, K);
      else
        k_mxfp4_f16s_tc_gemm_coal128<32, 2, kOutF32, kAccum><<<grid32, 128, 0, cu_s>>>(
            X, ldx, W, S, Y, ldy, part_arg, M, N, K);
      if (split_k > 1) {
        const uint32_t rg = static_cast<uint32_t>((M * N + 255) / 256);
        k_mxfp4_sk_reduce<kOutF32, kAccum><<<rg, 256, 0, cu_s>>>(sk_buf, Y, ldy, M, N, split_k);
      }
      return;
    }
    const int g16 = (N + 15) / 16;
    const int split_k =
        (sk_buf != nullptr) ? choose_dec_tc_cta_split_k(g16, K >> 5, M, N, sk_cap, 1) : 1;
    float* part_arg = (split_k > 1) ? sk_buf : nullptr;
    dim3 grid16(static_cast<uint32_t>(g16), static_cast<uint32_t>(split_k));
    if (M <= 8)
      k_mxfp4_f16s_tc_gemm_coal128<8, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
          X, ldx, W, S, Y, ldy, part_arg, M, N, K);
    else if (M <= 16)
      k_mxfp4_f16s_tc_gemm_coal128<16, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
          X, ldx, W, S, Y, ldy, part_arg, M, N, K);
    else if (M <= 24)
      k_mxfp4_f16s_tc_gemm_coal128<24, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
          X, ldx, W, S, Y, ldy, part_arg, M, N, K);
    else if (M <= 32)
      k_mxfp4_f16s_tc_gemm_coal128<32, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
          X, ldx, W, S, Y, ldy, part_arg, M, N, K);
    else if (M <= 48)
      k_mxfp4_f16s_tc_gemm_coal128<48, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
          X, ldx, W, S, Y, ldy, part_arg, M, N, K);
    else
      k_mxfp4_f16s_tc_gemm_coal128<64, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
          X, ldx, W, S, Y, ldy, part_arg, M, N, K);
    if (split_k > 1) {
      const uint32_t rg = static_cast<uint32_t>((M * N + 255) / 256);
      k_mxfp4_sk_reduce<kOutF32, kAccum><<<rg, 256, 0, cu_s>>>(sk_buf, Y, ldy, M, N, split_k);
    }
    return;
  }
  // Fallback when coal128 disabled or W unaligned:
  // kN2=2 (BN=32) halves X L2 traffic while staying spill-free (REG <= 168, STACK=0).
  // For M <= 16 (B=1/C2), kN2=1 keeps REG=78 (6 CTAs/SM) vs 116 (4 CTAs/SM).
  // For M > 32, kN2=1 keeps REG <= 110 (4 CTAs/SM, STACK=0) instead of blowing registers to 255.
  if (M >= 17 && M <= 32 && (N & 31) == 0 && N >= 1536) {
    const int g32 = N >> 5;
    const int split_k =
        (sk_buf != nullptr) ? choose_dec_tc_cta_split_k(g32, K >> 5, M, N, sk_cap, 1) : 1;
    float* part_arg = (split_k > 1) ? sk_buf : nullptr;
    dim3 grid32(static_cast<uint32_t>(g32), static_cast<uint32_t>(split_k));
    if (M <= 24)
      k_mxfp4_f16s_tc_gemm_sk<24, 2, kOutF32, kAccum><<<grid32, 128, 0, cu_s>>>(
          X, ldx, W, S, Y, ldy, part_arg, M, N, K);
    else
      k_mxfp4_f16s_tc_gemm_sk<32, 2, kOutF32, kAccum><<<grid32, 128, 0, cu_s>>>(
          X, ldx, W, S, Y, ldy, part_arg, M, N, K);
    if (split_k > 1) {
      const uint32_t rg = static_cast<uint32_t>((M * N + 255) / 256);
      k_mxfp4_sk_reduce<kOutF32, kAccum><<<rg, 256, 0, cu_s>>>(sk_buf, Y, ldy, M, N, split_k);
    }
    return;
  }
  const int g16 = (N + 15) / 16;
  const int split_k =
      (sk_buf != nullptr) ? choose_dec_tc_cta_split_k(g16, K >> 5, M, N, sk_cap, 1) : 1;
  float* part_arg = (split_k > 1) ? sk_buf : nullptr;
  dim3 grid16(static_cast<uint32_t>(g16), static_cast<uint32_t>(split_k));
  if (M <= 8)
    k_mxfp4_f16s_tc_gemm_sk<8, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
        X, ldx, W, S, Y, ldy, part_arg, M, N, K);
  else if (M <= 16)
    k_mxfp4_f16s_tc_gemm_sk<16, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
        X, ldx, W, S, Y, ldy, part_arg, M, N, K);
  else if (M <= 24)
    k_mxfp4_f16s_tc_gemm_sk<24, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
        X, ldx, W, S, Y, ldy, part_arg, M, N, K);
  else if (M <= 32)
    k_mxfp4_f16s_tc_gemm_sk<32, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
        X, ldx, W, S, Y, ldy, part_arg, M, N, K);
  else if (M <= 48)
    k_mxfp4_f16s_tc_gemm_sk<48, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
        X, ldx, W, S, Y, ldy, part_arg, M, N, K);
  else
    k_mxfp4_f16s_tc_gemm_sk<64, 1, kOutF32, kAccum><<<grid16, 128, 0, cu_s>>>(
        X, ldx, W, S, Y, ldy, part_arg, M, N, K);
  if (split_k > 1) {
    const uint32_t rg = static_cast<uint32_t>((M * N + 255) / 256);
    k_mxfp4_sk_reduce<kOutF32, kAccum><<<rg, 256, 0, cu_s>>>(sk_buf, Y, ldy, M, N, split_k);
  }
}

struct AttnInGroupDesc {
  const uint8_t* w[4]{};
  const __half* s[4]{};
  void* y[4]{};
  int64_t ldy[4]{};
  int n[4]{};
  int blk_off[5]{};  // prefix sum of ceil(n[i]/16)
  uint8_t out_f32[4]{};
  int ncalls = 0;
};

// Fused shared-X decode-dense MXFP4 TC GEMM for attn_in (wq_a + wkv + comp_wkv + comp_wgate):
// Packs all projections into ONE launch with zero split-K DRAM reduction overhead and a single
// shared-X L2 pass. Uses kN2=1 (BN=16, 176 CTAs) for M<=16 and kN2=2 (BN=32, 88 CTAs) for M>16.
template <int kBM, int kN2>
__global__ void __launch_bounds__(128, (kBM * kN2 <= 48) ? 4 : 2)
k_mxfp4_f16s_tc_gemm_attn_in(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                             AttnInGroupDesc desc, int M, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 8 && kBM <= 64, "kBM must be 8..64 multiple of 8");
  static_assert(kN2 == 1 || kN2 == 2, "kN2 must be 1 or 2");
  constexpr int kMi = kBM / 8;
  constexpr int kBN = 16 * kN2;

  __shared__ float s_red[3][kN2][kMi][32][4];

  const int bx = static_cast<int>(blockIdx.x);
  int grp = 0;
#pragma unroll
  for (int i = 1; i < 4; ++i) {
    if (i < desc.ncalls && bx >= desc.blk_off[i]) grp = i;
  }
  const int local_bx = bx - desc.blk_off[grp];
  const int N = desc.n[grp];
  const uint8_t* W = desc.w[grp];
  const __half* S = desc.s[grp];
  void* Y = desc.y[grp];
  const int64_t ldy = desc.ldy[grp];
  const bool out_f32 = (desc.out_f32[grp] != 0u);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int nb = K >> 5;
  const int nb_p = nb >> 1;
  const int64_t w_stride_u32 = K >> 3;
  const int64_t w_stride_u2 = K >> 4;
  const bool w_aligned8 = ((reinterpret_cast<uintptr_t>(W) & 7u) == 0) && ((K & 63) == 0);
  const bool s_aligned4 = ((reinterpret_cast<uintptr_t>(S) & 3u) == 0) && ((nb & 1) == 0);
  const bool x_vec16 = ((ldx & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const bool x_vec8 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(X) & 7u) == 0);

  int row0[kN2], row1[kN2];
  bool live0[kN2], live1[kN2];
  const uint32_t* w_r0[kN2];
  const uint32_t* w_r1[kN2];
  const __half* s_r0[kN2];
  const __half* s_r1[kN2];
#pragma unroll
  for (int ni = 0; ni < kN2; ++ni) {
    row0[ni] = local_bx * kBN + ni * 16 + g;
    row1[ni] = row0[ni] + 8;
    live0[ni] = (row0[ni] < N);
    live1[ni] = (row1[ni] < N);
    w_r0[ni] = reinterpret_cast<const uint32_t*>(W) +
               static_cast<int64_t>(live0[ni] ? row0[ni] : 0) * w_stride_u32;
    w_r1[ni] = reinterpret_cast<const uint32_t*>(W) +
               static_cast<int64_t>(live1[ni] ? row1[ni] : 0) * w_stride_u32;
    s_r0[ni] = S + static_cast<int64_t>(live0[ni] ? row0[ni] : 0) * nb;
    s_r1[ni] = S + static_cast<int64_t>(live1[ni] ? row1[ni] : 0) * nb;
  }

  float acc[kN2][kMi][4] = {};

  auto run_block_ai = [&](int b, const uint32_t (&pk0)[kN2], const uint32_t (&pk1)[kN2],
                          const float (&sc0)[kN2], const float (&sc1)[kN2]) {
    const int x_col0 = b * 32 + 8 * t;
    if constexpr (kN2 == 1) {
      const uint32_t a00 = e2m1_byte_to_bf16x2(pk0[0] & 0xFFu, sc0[0]);
      const uint32_t a10 = e2m1_byte_to_bf16x2(pk1[0] & 0xFFu, sc1[0]);
      const uint32_t a20 = e2m1_byte_to_bf16x2((pk0[0] >> 8) & 0xFFu, sc0[0]);
      const uint32_t a30 = e2m1_byte_to_bf16x2((pk1[0] >> 8) & 0xFFu, sc1[0]);
      const uint32_t a01 = e2m1_byte_to_bf16x2((pk0[0] >> 16) & 0xFFu, sc0[0]);
      const uint32_t a11 = e2m1_byte_to_bf16x2((pk1[0] >> 16) & 0xFFu, sc1[0]);
      const uint32_t a21 = e2m1_byte_to_bf16x2((pk0[0] >> 24) & 0xFFu, sc0[0]);
      const uint32_t a31 = e2m1_byte_to_bf16x2((pk1[0] >> 24) & 0xFFu, sc1[0]);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const int xr = mi * 8 + g;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (xr < M) {
          const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * ldx + x_col0;
          if (x_vec16) {
            xv = __ldg(reinterpret_cast<const uint4*>(xp));
          } else if (x_vec8) {
            const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
            const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
            xv = make_uint4(lo.x, lo.y, hi.x, hi.y);
          } else {
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
            xv.x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                   (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
            xv.y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                   (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
            xv.z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                   (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
            xv.w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                   (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
          }
        }
        mma_bf16_16816(acc[0][mi], a00, a10, a20, a30, xv.x, xv.y);
        mma_bf16_16816(acc[0][mi], a01, a11, a21, a31, xv.z, xv.w);
      }
      return;
    }
    uint4 xv[kMi];
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const int xr = mi * 8 + g;
      if (xr < M) {
        const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * ldx + x_col0;
        if (x_vec16) {
          xv[mi] = __ldg(reinterpret_cast<const uint4*>(xp));
        } else if (x_vec8) {
          const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
          const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
          xv[mi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
          const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
          xv[mi].x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                     (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
          xv[mi].y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                     (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
          xv[mi].z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                     (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
          xv[mi].w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                     (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
        }
      } else {
        xv[mi] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int sh0 = ks * 16;
      const int sh1 = sh0 + 8;
#pragma unroll
      for (int ni = 0; ni < kN2; ++ni) {
        const uint32_t a0 = e2m1_byte_to_bf16x2((pk0[ni] >> sh0) & 0xFFu, sc0[ni]);
        const uint32_t a1 = e2m1_byte_to_bf16x2((pk1[ni] >> sh0) & 0xFFu, sc1[ni]);
        const uint32_t a2 = e2m1_byte_to_bf16x2((pk0[ni] >> sh1) & 0xFFu, sc0[ni]);
        const uint32_t a3 = e2m1_byte_to_bf16x2((pk1[ni] >> sh1) & 0xFFu, sc1[ni]);
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
          const uint32_t b0 = (ks == 0) ? xv[mi].x : xv[mi].z;
          const uint32_t b1 = (ks == 0) ? xv[mi].y : xv[mi].w;
          mma_bf16_16816(acc[ni][mi], a0, a1, a2, a3, b0, b1);
        }
      }
    }
  };

  for (int bp = wid; bp < nb_p; bp += 4) {
    uint32_t pk0_e[kN2], pk0_o[kN2], pk1_e[kN2], pk1_o[kN2];
    float sc0_e[kN2], sc0_o[kN2], sc1_e[kN2], sc1_o[kN2];
    const int b0 = bp * 2;
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      if (w_aligned8) {
        const uint2* w0_u2 = reinterpret_cast<const uint2*>(W) +
                             static_cast<int64_t>(live0[ni] ? row0[ni] : 0) * w_stride_u2;
        const uint2* w1_u2 = reinterpret_cast<const uint2*>(W) +
                             static_cast<int64_t>(live1[ni] ? row1[ni] : 0) * w_stride_u2;
        const uint2 u0 = live0[ni] ? ld_global_nc_na_u2(w0_u2 + bp * 4 + t) : make_uint2(0u, 0u);
        const uint2 u1 = live1[ni] ? ld_global_nc_na_u2(w1_u2 + bp * 4 + t) : make_uint2(0u, 0u);
        shfl_u2_pair(u0, lane, pk0_e[ni], pk0_o[ni]);
        shfl_u2_pair(u1, lane, pk1_e[ni], pk1_o[ni]);
      } else {
        pk0_e[ni] = live0[ni] ? ld_global_nc_na_u32(w_r0[ni] + b0 * 4 + t) : 0u;
        pk0_o[ni] = live0[ni] ? ld_global_nc_na_u32(w_r0[ni] + (b0 + 1) * 4 + t) : 0u;
        pk1_e[ni] = live1[ni] ? ld_global_nc_na_u32(w_r1[ni] + b0 * 4 + t) : 0u;
        pk1_o[ni] = live1[ni] ? ld_global_nc_na_u32(w_r1[ni] + (b0 + 1) * 4 + t) : 0u;
      }
      if (s_aligned4) {
        const __half2 h0 = live0[ni] ? __ldg(reinterpret_cast<const __half2*>(s_r0[ni]) + bp)
                                     : __float2half2_rn(0.0f);
        const __half2 h1 = live1[ni] ? __ldg(reinterpret_cast<const __half2*>(s_r1[ni]) + bp)
                                     : __float2half2_rn(0.0f);
        sc0_e[ni] = __low2float(h0);
        sc0_o[ni] = __high2float(h0);
        sc1_e[ni] = __low2float(h1);
        sc1_o[ni] = __high2float(h1);
      } else {
        sc0_e[ni] = live0[ni] ? __half2float(__ldg(s_r0[ni] + b0)) : 0.0f;
        sc0_o[ni] = live0[ni] ? __half2float(__ldg(s_r0[ni] + b0 + 1)) : 0.0f;
        sc1_e[ni] = live1[ni] ? __half2float(__ldg(s_r1[ni] + b0)) : 0.0f;
        sc1_o[ni] = live1[ni] ? __half2float(__ldg(s_r1[ni] + b0 + 1)) : 0.0f;
      }
    }
    run_block_ai(b0, pk0_e, pk1_e, sc0_e, sc1_e);
    run_block_ai(b0 + 1, pk0_o, pk1_o, sc0_o, sc1_o);
  }
  if ((nb & 1) != 0 && wid == 0) {
    const int b = nb - 1;
    uint32_t pk0[kN2], pk1[kN2];
    float sc0[kN2], sc1[kN2];
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      pk0[ni] = live0[ni] ? ld_global_nc_na_u32(w_r0[ni] + b * 4 + t) : 0u;
      pk1[ni] = live1[ni] ? ld_global_nc_na_u32(w_r1[ni] + b * 4 + t) : 0u;
      sc0[ni] = live0[ni] ? __half2float(__ldg(s_r0[ni] + b)) : 0.0f;
      sc1[ni] = live1[ni] ? __half2float(__ldg(s_r1[ni] + b)) : 0.0f;
    }
    run_block_ai(b, pk0, pk1, sc0, sc1);
  }

  if (wid > 0) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        s_red[wid - 1][ni][mi][lane][0] = acc[ni][mi][0];
        s_red[wid - 1][ni][mi][lane][1] = acc[ni][mi][1];
        s_red[wid - 1][ni][mi][lane][2] = acc[ni][mi][2];
        s_red[wid - 1][ni][mi][lane][3] = acc[ni][mi][3];
      }
    }
  }
  __syncthreads();

  if (wid == 0) {
    if (out_f32) {
      float* Yf = static_cast<float*>(Y);
#pragma unroll
      for (int ni = 0; ni < kN2; ++ni) {
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
          const float v0 = acc[ni][mi][0] + s_red[0][ni][mi][lane][0] + s_red[1][ni][mi][lane][0] +
                           s_red[2][ni][mi][lane][0];
          const float v1 = acc[ni][mi][1] + s_red[0][ni][mi][lane][1] + s_red[1][ni][mi][lane][1] +
                           s_red[2][ni][mi][lane][1];
          const float v2 = acc[ni][mi][2] + s_red[0][ni][mi][lane][2] + s_red[1][ni][mi][lane][2] +
                           s_red[2][ni][mi][lane][2];
          const float v3 = acc[ni][mi][3] + s_red[0][ni][mi][lane][3] + s_red[1][ni][mi][lane][3] +
                           s_red[2][ni][mi][lane][3];
          const int m0 = mi * 8 + 2 * t;
          const int m1 = m0 + 1;
          if (m0 < M) {
            if (live0[ni]) Yf[static_cast<int64_t>(m0) * ldy + row0[ni]] = v0;
            if (live1[ni]) Yf[static_cast<int64_t>(m0) * ldy + row1[ni]] = v2;
          }
          if (m1 < M) {
            if (live0[ni]) Yf[static_cast<int64_t>(m1) * ldy + row0[ni]] = v1;
            if (live1[ni]) Yf[static_cast<int64_t>(m1) * ldy + row1[ni]] = v3;
          }
        }
      }
    } else {
      __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y);
#pragma unroll
      for (int ni = 0; ni < kN2; ++ni) {
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
          const float v0 = acc[ni][mi][0] + s_red[0][ni][mi][lane][0] + s_red[1][ni][mi][lane][0] +
                           s_red[2][ni][mi][lane][0];
          const float v1 = acc[ni][mi][1] + s_red[0][ni][mi][lane][1] + s_red[1][ni][mi][lane][1] +
                           s_red[2][ni][mi][lane][1];
          const float v2 = acc[ni][mi][2] + s_red[0][ni][mi][lane][2] + s_red[1][ni][mi][lane][2] +
                           s_red[2][ni][mi][lane][2];
          const float v3 = acc[ni][mi][3] + s_red[0][ni][mi][lane][3] + s_red[1][ni][mi][lane][3] +
                           s_red[2][ni][mi][lane][3];
          const int m0 = mi * 8 + 2 * t;
          const int m1 = m0 + 1;
          if (m0 < M) {
            if (live0[ni]) Yb[static_cast<int64_t>(m0) * ldy + row0[ni]] = __float2bfloat16_rn(v0);
            if (live1[ni]) Yb[static_cast<int64_t>(m0) * ldy + row1[ni]] = __float2bfloat16_rn(v2);
          }
          if (m1 < M) {
            if (live0[ni]) Yb[static_cast<int64_t>(m1) * ldy + row0[ni]] = __float2bfloat16_rn(v1);
            if (live1[ni]) Yb[static_cast<int64_t>(m1) * ldy + row1[ni]] = __float2bfloat16_rn(v3);
          }
        }
      }
    }
  }
}

// 128B-coalesced uint4-burst fused attn_in (wq_a + wkv + comp_wkv + comp_wgate):
// Uses kN2=2 (BN=32) when all projections have N%32==0 -> 206-241 GB/s (vs 125 GB/s scattered u2).
template <int kBM, int kN2>
__global__ void __launch_bounds__(128, (kBM * kN2 <= 48) ? 4 : 3)
k_mxfp4_f16s_tc_gemm_attn_in_coal128(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                                     AttnInGroupDesc desc, int M, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 8 && kBM <= 64, "kBM must be 8..64 multiple of 8");
  static_assert(kN2 == 1 || kN2 == 2, "kN2 must be 1 or 2");
  constexpr int kMi = kBM / 8;
  constexpr int kBN = 16 * kN2;

  __shared__ union {
    struct {
      uint32_t W[kBN][33];
      __half S[kBN][8];
    } ld;
    float red[3][kN2][kMi][32][4];
  } smem;

  const int bx = static_cast<int>(blockIdx.x);
  int grp = 0;
#pragma unroll
  for (int i = 1; i < 4; ++i) {
    if (i < desc.ncalls && bx >= desc.blk_off[i]) grp = i;
  }
  const int local_bx = bx - desc.blk_off[grp];
  const int N = desc.n[grp];
  const uint4* w_base = reinterpret_cast<const uint4*>(desc.w[grp]);
  const __half* S = desc.s[grp];
  void* Y = desc.y[grp];
  const int64_t ldy = desc.ldy[grp];
  const bool out_f32 = (desc.out_f32[grp] != 0u);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lr = tid >> 3;
  const int lc = tid & 7;

  const int n0 = local_bx * kBN;
  const int nb = K >> 5;
  const int nb256 = K >> 8;
  const int64_t w_stride_u4 = K >> 5;
  const bool x_vec16 = ((ldx & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const bool x_vec8 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(X) & 7u) == 0);

  float acc[kN2][kMi][4] = {};

  for (int bk = 0; bk < nb256; ++bk) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      const int rr = ni * 16 + lr;
      const int gr = n0 + rr;
      const bool live = (gr < N);
      const uint4 wv = live ? ld_global_nc_na_u4(w_base + static_cast<int64_t>(gr) * w_stride_u4 +
                                                 static_cast<int64_t>(bk) * 8 + lc)
                            : make_uint4(0u, 0u, 0u, 0u);
      smem.ld.W[rr][4 * lc + 0] = wv.x;
      smem.ld.W[rr][4 * lc + 1] = wv.y;
      smem.ld.W[rr][4 * lc + 2] = wv.z;
      smem.ld.W[rr][4 * lc + 3] = wv.w;
      smem.ld.S[rr][lc] = live ? __ldg(S + static_cast<int64_t>(gr) * nb + bk * 8 + lc)
                               : __float2half(0.0f);
    }
    __syncthreads();
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int sb = wid * 2 + sub;
      const int b = bk * 8 + sb;
      const int x_col0 = b * 32 + 8 * t;
      uint4 xv[kMi];
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const int xr = mi * 8 + g;
        if (xr < M) {
          const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * ldx + x_col0;
          if (x_vec16) {
            xv[mi] = __ldg(reinterpret_cast<const uint4*>(xp));
          } else if (x_vec8) {
            const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
            const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
            xv[mi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
          } else {
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
            xv[mi].x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                       (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
            xv[mi].y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                       (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
            xv[mi].z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                       (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
            xv[mi].w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                       (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
          }
        } else {
          xv[mi] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int ni = 0; ni < kN2; ++ni) {
        const uint32_t pk0 = smem.ld.W[ni * 16 + g][sb * 4 + t];
        const uint32_t pk1 = smem.ld.W[ni * 16 + g + 8][sb * 4 + t];
        const float sc0 = __half2float(smem.ld.S[ni * 16 + g][sb]);
        const float sc1 = __half2float(smem.ld.S[ni * 16 + g + 8][sb]);
        const uint32_t a00 = e2m1_byte_to_bf16x2(pk0 & 0xFFu, sc0);
        const uint32_t a10 = e2m1_byte_to_bf16x2(pk1 & 0xFFu, sc1);
        const uint32_t a20 = e2m1_byte_to_bf16x2((pk0 >> 8) & 0xFFu, sc0);
        const uint32_t a30 = e2m1_byte_to_bf16x2((pk1 >> 8) & 0xFFu, sc1);
        const uint32_t a01 = e2m1_byte_to_bf16x2((pk0 >> 16) & 0xFFu, sc0);
        const uint32_t a11 = e2m1_byte_to_bf16x2((pk1 >> 16) & 0xFFu, sc1);
        const uint32_t a21 = e2m1_byte_to_bf16x2((pk0 >> 24) & 0xFFu, sc0);
        const uint32_t a31 = e2m1_byte_to_bf16x2((pk1 >> 24) & 0xFFu, sc1);
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
          mma_bf16_16816(acc[ni][mi], a00, a10, a20, a30, xv[mi].x, xv[mi].y);
          mma_bf16_16816(acc[ni][mi], a01, a11, a21, a31, xv[mi].z, xv[mi].w);
        }
      }
    }
    __syncthreads();
  }

  if (wid > 0) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        smem.red[wid - 1][ni][mi][lane][0] = acc[ni][mi][0];
        smem.red[wid - 1][ni][mi][lane][1] = acc[ni][mi][1];
        smem.red[wid - 1][ni][mi][lane][2] = acc[ni][mi][2];
        smem.red[wid - 1][ni][mi][lane][3] = acc[ni][mi][3];
      }
    }
  }
  __syncthreads();

  if (wid == 0) {
    if (out_f32) {
      float* Yf = static_cast<float*>(Y);
#pragma unroll
      for (int ni = 0; ni < kN2; ++ni) {
        const int row0 = n0 + ni * 16 + g;
        const int row1 = row0 + 8;
        const bool live0 = (row0 < N);
        const bool live1 = (row1 < N);
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
          const float v0 = acc[ni][mi][0] + smem.red[0][ni][mi][lane][0] +
                           smem.red[1][ni][mi][lane][0] + smem.red[2][ni][mi][lane][0];
          const float v1 = acc[ni][mi][1] + smem.red[0][ni][mi][lane][1] +
                           smem.red[1][ni][mi][lane][1] + smem.red[2][ni][mi][lane][1];
          const float v2 = acc[ni][mi][2] + smem.red[0][ni][mi][lane][2] +
                           smem.red[1][ni][mi][lane][2] + smem.red[2][ni][mi][lane][2];
          const float v3 = acc[ni][mi][3] + smem.red[0][ni][mi][lane][3] +
                           smem.red[1][ni][mi][lane][3] + smem.red[2][ni][mi][lane][3];
          const int m0 = mi * 8 + 2 * t;
          const int m1 = m0 + 1;
          if (m0 < M) {
            if (live0) Yf[static_cast<int64_t>(m0) * ldy + row0] = v0;
            if (live1) Yf[static_cast<int64_t>(m0) * ldy + row1] = v2;
          }
          if (m1 < M) {
            if (live0) Yf[static_cast<int64_t>(m1) * ldy + row0] = v1;
            if (live1) Yf[static_cast<int64_t>(m1) * ldy + row1] = v3;
          }
        }
      }
    } else {
      __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y);
#pragma unroll
      for (int ni = 0; ni < kN2; ++ni) {
        const int row0 = n0 + ni * 16 + g;
        const int row1 = row0 + 8;
        const bool live0 = (row0 < N);
        const bool live1 = (row1 < N);
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
          const float v0 = acc[ni][mi][0] + smem.red[0][ni][mi][lane][0] +
                           smem.red[1][ni][mi][lane][0] + smem.red[2][ni][mi][lane][0];
          const float v1 = acc[ni][mi][1] + smem.red[0][ni][mi][lane][1] +
                           smem.red[1][ni][mi][lane][1] + smem.red[2][ni][mi][lane][1];
          const float v2 = acc[ni][mi][2] + smem.red[0][ni][mi][lane][2] +
                           smem.red[1][ni][mi][lane][2] + smem.red[2][ni][mi][lane][2];
          const float v3 = acc[ni][mi][3] + smem.red[0][ni][mi][lane][3] +
                           smem.red[1][ni][mi][lane][3] + smem.red[2][ni][mi][lane][3];
          const int m0 = mi * 8 + 2 * t;
          const int m1 = m0 + 1;
          if (m0 < M) {
            if (live0) Yb[static_cast<int64_t>(m0) * ldy + row0] = __float2bfloat16_rn(v0);
            if (live1) Yb[static_cast<int64_t>(m0) * ldy + row1] = __float2bfloat16_rn(v2);
          }
          if (m1 < M) {
            if (live0) Yb[static_cast<int64_t>(m1) * ldy + row0] = __float2bfloat16_rn(v1);
            if (live1) Yb[static_cast<int64_t>(m1) * ldy + row1] = __float2bfloat16_rn(v3);
          }
        }
      }
    }
  }
}

struct WoAGroupPtrs {
  const uint8_t* w[8]{};
  const __half* s[8]{};
};

// Batched multi-group decode-dense MXFP4 TC GEMM for wo_a[0..groups-1] (BF16 out, BN=16):
// Launches all groups simultaneously across gridDim.z = groups (320 -> 40 launches/step!).
template <int kBM>
__global__ void __launch_bounds__(128, (kBM <= 32) ? 4 : 2)
k_mxfp4_f16s_tc_gemm_batched_bf16(const __nv_bfloat16* __restrict__ X_base, int64_t ldx,
                                  int64_t x_group_stride, WoAGroupPtrs ptrs,
                                  __nv_bfloat16* __restrict__ Y_base, int64_t ldy,
                                  int M, int N, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 8 && kBM <= 64, "kBM must be 8..64 multiple of 8");
  constexpr int kMi = kBM / 8;

  __shared__ float s_red[3][kMi][32][4];

  const int grp = static_cast<int>(blockIdx.z);
  const __nv_bfloat16* X = X_base + static_cast<int64_t>(grp) * x_group_stride;
  __nv_bfloat16* Y = Y_base + static_cast<int64_t>(grp) * N;
  const uint8_t* W = ptrs.w[0];
  const __half* S = ptrs.s[0];
  switch (grp) {
    case 1: W = ptrs.w[1]; S = ptrs.s[1]; break;
    case 2: W = ptrs.w[2]; S = ptrs.s[2]; break;
    case 3: W = ptrs.w[3]; S = ptrs.s[3]; break;
    case 4: W = ptrs.w[4]; S = ptrs.s[4]; break;
    case 5: W = ptrs.w[5]; S = ptrs.s[5]; break;
    case 6: W = ptrs.w[6]; S = ptrs.s[6]; break;
    case 7: W = ptrs.w[7]; S = ptrs.s[7]; break;
    default: break;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int row0 = static_cast<int>(blockIdx.x) * 16 + g;
  const int row1 = row0 + 8;
  const bool live0 = (row0 < N);
  const bool live1 = (row1 < N);

  const int nb = K >> 5;
  const int nb_p = nb >> 1;
  const int64_t w_stride_u32 = K >> 3;
  const int64_t w_stride_u2 = K >> 4;
  const bool w_aligned8 = ((reinterpret_cast<uintptr_t>(W) & 7u) == 0) && ((K & 63) == 0);
  const bool s_aligned4 = ((reinterpret_cast<uintptr_t>(S) & 3u) == 0) && ((nb & 1) == 0);
  const bool x_vec16 = ((ldx & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const bool x_vec8 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(X) & 7u) == 0);

  const uint32_t* w_r0 = reinterpret_cast<const uint32_t*>(W) +
                         static_cast<int64_t>(live0 ? row0 : 0) * w_stride_u32;
  const uint32_t* w_r1 = reinterpret_cast<const uint32_t*>(W) +
                         static_cast<int64_t>(live1 ? row1 : 0) * w_stride_u32;
  const __half* s_r0 = S + static_cast<int64_t>(live0 ? row0 : 0) * nb;
  const __half* s_r1 = S + static_cast<int64_t>(live1 ? row1 : 0) * nb;

  float acc[kMi][4] = {};

  auto run_block_wo = [&](int b, uint32_t pk0, uint32_t pk1, float sc0, float sc1) {
    uint4 xv[kMi];
    const int x_col0 = b * 32 + 8 * t;
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const int xr = mi * 8 + g;
      if (xr < M) {
        const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * ldx + x_col0;
        if (x_vec16) {
          xv[mi] = __ldg(reinterpret_cast<const uint4*>(xp));
        } else if (x_vec8) {
          const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
          const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
          xv[mi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
          const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
          xv[mi].x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                     (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
          xv[mi].y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                     (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
          xv[mi].z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                     (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
          xv[mi].w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                     (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
        }
      } else {
        xv[mi] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int sh0 = ks * 16;
      const int sh1 = sh0 + 8;
      const uint32_t a0 = e2m1_byte_to_bf16x2((pk0 >> sh0) & 0xFFu, sc0);
      const uint32_t a1 = e2m1_byte_to_bf16x2((pk1 >> sh0) & 0xFFu, sc1);
      const uint32_t a2 = e2m1_byte_to_bf16x2((pk0 >> sh1) & 0xFFu, sc0);
      const uint32_t a3 = e2m1_byte_to_bf16x2((pk1 >> sh1) & 0xFFu, sc1);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const uint32_t b0 = (ks == 0) ? xv[mi].x : xv[mi].z;
        const uint32_t b1 = (ks == 0) ? xv[mi].y : xv[mi].w;
        mma_bf16_16816(acc[mi], a0, a1, a2, a3, b0, b1);
      }
    }
  };

  for (int bp = wid; bp < nb_p; bp += 4) {
    uint32_t pk0_e, pk0_o, pk1_e, pk1_o;
    float sc0_e, sc0_o, sc1_e, sc1_o;
    const int b0 = bp * 2;
    if (w_aligned8) {
      const uint2* w0_u2 = reinterpret_cast<const uint2*>(W) +
                           static_cast<int64_t>(live0 ? row0 : 0) * w_stride_u2;
      const uint2* w1_u2 = reinterpret_cast<const uint2*>(W) +
                           static_cast<int64_t>(live1 ? row1 : 0) * w_stride_u2;
      const uint2 u0 = live0 ? ld_global_nc_na_u2(w0_u2 + bp * 4 + t) : make_uint2(0u, 0u);
      const uint2 u1 = live1 ? ld_global_nc_na_u2(w1_u2 + bp * 4 + t) : make_uint2(0u, 0u);
      shfl_u2_pair(u0, lane, pk0_e, pk0_o);
      shfl_u2_pair(u1, lane, pk1_e, pk1_o);
    } else {
      pk0_e = live0 ? ld_global_nc_na_u32(w_r0 + b0 * 4 + t) : 0u;
      pk0_o = live0 ? ld_global_nc_na_u32(w_r0 + (b0 + 1) * 4 + t) : 0u;
      pk1_e = live1 ? ld_global_nc_na_u32(w_r1 + b0 * 4 + t) : 0u;
      pk1_o = live1 ? ld_global_nc_na_u32(w_r1 + (b0 + 1) * 4 + t) : 0u;
    }
    if (s_aligned4) {
      const __half2 h0 = live0 ? __ldg(reinterpret_cast<const __half2*>(s_r0) + bp)
                               : __float2half2_rn(0.0f);
      const __half2 h1 = live1 ? __ldg(reinterpret_cast<const __half2*>(s_r1) + bp)
                               : __float2half2_rn(0.0f);
      sc0_e = __low2float(h0);
      sc0_o = __high2float(h0);
      sc1_e = __low2float(h1);
      sc1_o = __high2float(h1);
    } else {
      sc0_e = live0 ? __half2float(__ldg(s_r0 + b0)) : 0.0f;
      sc0_o = live0 ? __half2float(__ldg(s_r0 + b0 + 1)) : 0.0f;
      sc1_e = live1 ? __half2float(__ldg(s_r1 + b0)) : 0.0f;
      sc1_o = live1 ? __half2float(__ldg(s_r1 + b0 + 1)) : 0.0f;
    }
    run_block_wo(b0, pk0_e, pk1_e, sc0_e, sc1_e);
    run_block_wo(b0 + 1, pk0_o, pk1_o, sc0_o, sc1_o);
  }
  if ((nb & 1) != 0 && wid == 0) {
    const int b = nb - 1;
    const uint32_t pk0 = live0 ? ld_global_nc_na_u32(w_r0 + b * 4 + t) : 0u;
    const uint32_t pk1 = live1 ? ld_global_nc_na_u32(w_r1 + b * 4 + t) : 0u;
    const float sc0 = live0 ? __half2float(__ldg(s_r0 + b)) : 0.0f;
    const float sc1 = live1 ? __half2float(__ldg(s_r1 + b)) : 0.0f;
    run_block_wo(b, pk0, pk1, sc0, sc1);
  }

  if (wid > 0) {
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      s_red[wid - 1][mi][lane][0] = acc[mi][0];
      s_red[wid - 1][mi][lane][1] = acc[mi][1];
      s_red[wid - 1][mi][lane][2] = acc[mi][2];
      s_red[wid - 1][mi][lane][3] = acc[mi][3];
    }
  }
  __syncthreads();

  if (wid == 0) {
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const float v0 = acc[mi][0] + s_red[0][mi][lane][0] + s_red[1][mi][lane][0] +
                       s_red[2][mi][lane][0];
      const float v1 = acc[mi][1] + s_red[0][mi][lane][1] + s_red[1][mi][lane][1] +
                       s_red[2][mi][lane][1];
      const float v2 = acc[mi][2] + s_red[0][mi][lane][2] + s_red[1][mi][lane][2] +
                       s_red[2][mi][lane][2];
      const float v3 = acc[mi][3] + s_red[0][mi][lane][3] + s_red[1][mi][lane][3] +
                       s_red[2][mi][lane][3];
      const int m0 = mi * 8 + 2 * t;
      const int m1 = m0 + 1;
      if (m0 < M) {
        if (live0) Y[static_cast<int64_t>(m0) * ldy + row0] = __float2bfloat16_rn(v0);
        if (live1) Y[static_cast<int64_t>(m0) * ldy + row1] = __float2bfloat16_rn(v2);
      }
      if (m1 < M) {
        if (live0) Y[static_cast<int64_t>(m1) * ldy + row0] = __float2bfloat16_rn(v1);
        if (live1) Y[static_cast<int64_t>(m1) * ldy + row1] = __float2bfloat16_rn(v3);
      }
    }
  }
}

// 128B-coalesced uint4-burst batched wo_a (BF16 out, BN=16, BK=256): 190-204 GB/s vs 120 GB/s.
template <int kBM>
__global__ void __launch_bounds__(128, (kBM <= 32) ? 4 : 2)
k_mxfp4_f16s_tc_gemm_batched_bf16_coal128(const __nv_bfloat16* __restrict__ X_base, int64_t ldx,
                                          int64_t x_group_stride, WoAGroupPtrs ptrs,
                                          __nv_bfloat16* __restrict__ Y_base, int64_t ldy,
                                          float* __restrict__ part_out, int M, int N, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 8 && kBM <= 64, "kBM must be 8..64 multiple of 8");
  constexpr int kMi = kBM / 8;

  __shared__ union {
    struct {
      uint32_t W[16][33];
      __half S[16][8];
    } ld;
    float red[3][kMi][32][4];
  } smem;

  const int grp = static_cast<int>(blockIdx.z);
  const __nv_bfloat16* X = X_base + static_cast<int64_t>(grp) * x_group_stride;
  __nv_bfloat16* Y = Y_base + static_cast<int64_t>(grp) * N;
  const uint8_t* W = ptrs.w[0];
  const __half* S = ptrs.s[0];
  switch (grp) {
    case 1: W = ptrs.w[1]; S = ptrs.s[1]; break;
    case 2: W = ptrs.w[2]; S = ptrs.s[2]; break;
    case 3: W = ptrs.w[3]; S = ptrs.s[3]; break;
    case 4: W = ptrs.w[4]; S = ptrs.s[4]; break;
    case 5: W = ptrs.w[5]; S = ptrs.s[5]; break;
    case 6: W = ptrs.w[6]; S = ptrs.s[6]; break;
    case 7: W = ptrs.w[7]; S = ptrs.s[7]; break;
    default: break;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lr = tid >> 3;
  const int lc = tid & 7;

  const int n0 = static_cast<int>(blockIdx.x) * 16;
  const int nb = K >> 5;
  const int nb256 = K >> 8;
  const int split_k = static_cast<int>(gridDim.y);
  const int sk_id = static_cast<int>(blockIdx.y);
  const int bk_per = (nb256 + split_k - 1) / split_k;
  const int bk_start = sk_id * bk_per;
  const int bk_end = min(nb256, bk_start + bk_per);
  const int64_t w_stride_u4 = K >> 5;
  const uint4* w_base = reinterpret_cast<const uint4*>(W);
  const bool x_vec16 = ((ldx & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const bool x_vec8 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(X) & 7u) == 0);

  float acc[kMi][4] = {};

  for (int bk = bk_start; bk < bk_end; ++bk) {
    const int gr = n0 + lr;
    const bool live = (gr < N);
    const uint4 wv = live ? ld_global_nc_na_u4(w_base + static_cast<int64_t>(gr) * w_stride_u4 +
                                               static_cast<int64_t>(bk) * 8 + lc)
                          : make_uint4(0u, 0u, 0u, 0u);
    smem.ld.W[lr][4 * lc + 0] = wv.x;
    smem.ld.W[lr][4 * lc + 1] = wv.y;
    smem.ld.W[lr][4 * lc + 2] = wv.z;
    smem.ld.W[lr][4 * lc + 3] = wv.w;
    smem.ld.S[lr][lc] = live ? __ldg(S + static_cast<int64_t>(gr) * nb + bk * 8 + lc)
                             : __float2half(0.0f);
    __syncthreads();
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int sb = wid * 2 + sub;
      const int b = bk * 8 + sb;
      const uint32_t pk0 = smem.ld.W[g][sb * 4 + t];
      const uint32_t pk1 = smem.ld.W[g + 8][sb * 4 + t];
      const float sc0 = __half2float(smem.ld.S[g][sb]);
      const float sc1 = __half2float(smem.ld.S[g + 8][sb]);
      const uint32_t a00 = e2m1_byte_to_bf16x2(pk0 & 0xFFu, sc0);
      const uint32_t a10 = e2m1_byte_to_bf16x2(pk1 & 0xFFu, sc1);
      const uint32_t a20 = e2m1_byte_to_bf16x2((pk0 >> 8) & 0xFFu, sc0);
      const uint32_t a30 = e2m1_byte_to_bf16x2((pk1 >> 8) & 0xFFu, sc1);
      const uint32_t a01 = e2m1_byte_to_bf16x2((pk0 >> 16) & 0xFFu, sc0);
      const uint32_t a11 = e2m1_byte_to_bf16x2((pk1 >> 16) & 0xFFu, sc1);
      const uint32_t a21 = e2m1_byte_to_bf16x2((pk0 >> 24) & 0xFFu, sc0);
      const uint32_t a31 = e2m1_byte_to_bf16x2((pk1 >> 24) & 0xFFu, sc1);
      const int x_col0 = b * 32 + 8 * t;
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const int xr = mi * 8 + g;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (xr < M) {
          const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * ldx + x_col0;
          if (x_vec16) {
            xv = __ldg(reinterpret_cast<const uint4*>(xp));
          } else if (x_vec8) {
            const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
            const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
            xv = make_uint4(lo.x, lo.y, hi.x, hi.y);
          } else {
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
            xv.x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                   (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
            xv.y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                   (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
            xv.z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                   (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
            xv.w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                   (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
          }
        }
        mma_bf16_16816(acc[mi], a00, a10, a20, a30, xv.x, xv.y);
        mma_bf16_16816(acc[mi], a01, a11, a21, a31, xv.z, xv.w);
      }
    }
    __syncthreads();
  }

  if (wid > 0) {
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      smem.red[wid - 1][mi][lane][0] = acc[mi][0];
      smem.red[wid - 1][mi][lane][1] = acc[mi][1];
      smem.red[wid - 1][mi][lane][2] = acc[mi][2];
      smem.red[wid - 1][mi][lane][3] = acc[mi][3];
    }
  }
  __syncthreads();

  if (wid == 0) {
    const int row0 = n0 + g;
    const int row1 = row0 + 8;
    const bool live0 = (row0 < N);
    const bool live1 = (row1 < N);
    const bool use_sk = (split_k > 1 && part_out != nullptr);
    const int total_n = static_cast<int>(gridDim.z) * N;
    float* P = use_sk ? (part_out + static_cast<int64_t>(sk_id) * M * total_n + grp * N) : nullptr;
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const float v0 = acc[mi][0] + smem.red[0][mi][lane][0] + smem.red[1][mi][lane][0] +
                       smem.red[2][mi][lane][0];
      const float v1 = acc[mi][1] + smem.red[0][mi][lane][1] + smem.red[1][mi][lane][1] +
                       smem.red[2][mi][lane][1];
      const float v2 = acc[mi][2] + smem.red[0][mi][lane][2] + smem.red[1][mi][lane][2] +
                       smem.red[2][mi][lane][2];
      const float v3 = acc[mi][3] + smem.red[0][mi][lane][3] + smem.red[1][mi][lane][3] +
                       smem.red[2][mi][lane][3];
      const int m0 = mi * 8 + 2 * t;
      const int m1 = m0 + 1;
      if (use_sk) {
        if (m0 < M) {
          if (live0) P[static_cast<int64_t>(m0) * total_n + row0] = v0;
          if (live1) P[static_cast<int64_t>(m0) * total_n + row1] = v2;
        }
        if (m1 < M) {
          if (live0) P[static_cast<int64_t>(m1) * total_n + row0] = v1;
          if (live1) P[static_cast<int64_t>(m1) * total_n + row1] = v3;
        }
      } else {
        if (m0 < M) {
          if (live0) Y[static_cast<int64_t>(m0) * ldy + row0] = __float2bfloat16_rn(v0);
          if (live1) Y[static_cast<int64_t>(m0) * ldy + row1] = __float2bfloat16_rn(v2);
        }
        if (m1 < M) {
          if (live0) Y[static_cast<int64_t>(m1) * ldy + row0] = __float2bfloat16_rn(v1);
          if (live1) Y[static_cast<int64_t>(m1) * ldy + row1] = __float2bfloat16_rn(v3);
        }
      }
    }
  }
}

// Native Blackwell SM120a/SM121a FP8 E4M3 x FP8 E4M3 (UE8M0 1x32) TC GEMM for lm_head (fmt==3,
// M in [13, 64], N=32000, K=5120): halves lm_head bandwidth vs head_bf16 (168 MB vs 328 MB/step).
template <int kBM, int kN2, bool kOutF32>
__global__ void __launch_bounds__(128, (kBM <= 32) ? 4 : 2)
k_fp8_1x32_tc_gemm_sm120(const uint8_t* __restrict__ X_q8, const uint8_t* __restrict__ X_s8,
                         const uint8_t* __restrict__ W_q8, const uint8_t* __restrict__ W_s8,
                         void* __restrict__ Y, int64_t ldy, int M, int N, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 16 && kBM <= 64, "kBM must be 16..64 multiple of 8");
  constexpr int kMi = kBM / 8;

  __shared__ float s_red[3][kN2][kMi][32][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n0 = static_cast<int>(blockIdx.x) * (kN2 * 16);
  const int nb = K >> 5;
  const int64_t k_u2 = K >> 3;

  int row0[kN2], row1[kN2];
  bool live0[kN2], live1[kN2];
  const uint2* w_r0[kN2];
  const uint2* w_r1[kN2];
  const uint8_t* sw_r0[kN2];
  const uint8_t* sw_r1[kN2];
#pragma unroll
  for (int ni = 0; ni < kN2; ++ni) {
    row0[ni] = n0 + ni * 16 + g;
    row1[ni] = row0[ni] + 8;
    live0[ni] = (row0[ni] < N);
    live1[ni] = (row1[ni] < N);
    w_r0[ni] = reinterpret_cast<const uint2*>(W_q8) +
               static_cast<int64_t>(live0[ni] ? row0[ni] : 0) * k_u2;
    w_r1[ni] = reinterpret_cast<const uint2*>(W_q8) +
               static_cast<int64_t>(live1[ni] ? row1[ni] : 0) * k_u2;
    sw_r0[ni] = W_s8 + static_cast<int64_t>(live0[ni] ? row0[ni] : 0) * nb;
    sw_r1[ni] = W_s8 + static_cast<int64_t>(live1[ni] ? row1[ni] : 0) * nb;
  }

  const uint2* x_q2 = reinterpret_cast<const uint2*>(X_q8);
  float acc[kN2][kMi][4] = {};

  for (int b = wid; b < nb; b += 4) {
    const int64_t kb = static_cast<int64_t>(b) * 4 + t;
    uint32_t b0[kMi], b1[kMi], sb[kMi];
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const int xr = mi * 8 + g;
      const uint2 xu =
          (xr < M) ? __ldg(x_q2 + static_cast<int64_t>(xr) * k_u2 + kb) : make_uint2(0u, 0u);
      shfl_u2_pair(xu, lane, b0[mi], b1[mi]);
      sb[mi] = (xr < M && t == 0)
                   ? static_cast<uint32_t>(__ldg(X_s8 + static_cast<int64_t>(xr) * nb + b))
                   : 0u;
    }
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      const uint2 u0 = live0[ni] ? ld_global_nc_na_u2(w_r0[ni] + kb) : make_uint2(0u, 0u);
      const uint2 u1 = live1[ni] ? ld_global_nc_na_u2(w_r1[ni] + kb) : make_uint2(0u, 0u);
      uint32_t a0, a1, a2, a3;
      shfl_u2_pair(u0, lane, a0, a2);
      shfl_u2_pair(u1, lane, a1, a3);
      const uint32_t sa =
          (t == 0) ? (live0[ni] ? static_cast<uint32_t>(__ldg(sw_r0[ni] + b)) : 127u)
                   : ((t == 1) ? (live1[ni] ? static_cast<uint32_t>(__ldg(sw_r1[ni] + b)) : 127u)
                               : 0u);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        sm120_mma_mxf8_1x_16832(acc[ni][mi], a0, a1, a2, a3, b0[mi], b1[mi], sa, sb[mi]);
      }
    }
  }

  if (wid > 0) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        s_red[wid - 1][ni][mi][lane][0] = acc[ni][mi][0];
        s_red[wid - 1][ni][mi][lane][1] = acc[ni][mi][1];
        s_red[wid - 1][ni][mi][lane][2] = acc[ni][mi][2];
        s_red[wid - 1][ni][mi][lane][3] = acc[ni][mi][3];
      }
    }
  }
  __syncthreads();

  if (wid == 0) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const float v0 = acc[ni][mi][0] + s_red[0][ni][mi][lane][0] + s_red[1][ni][mi][lane][0] +
                         s_red[2][ni][mi][lane][0];
        const float v1 = acc[ni][mi][1] + s_red[0][ni][mi][lane][1] + s_red[1][ni][mi][lane][1] +
                         s_red[2][ni][mi][lane][1];
        const float v2 = acc[ni][mi][2] + s_red[0][ni][mi][lane][2] + s_red[1][ni][mi][lane][2] +
                         s_red[2][ni][mi][lane][2];
        const float v3 = acc[ni][mi][3] + s_red[0][ni][mi][lane][3] + s_red[1][ni][mi][lane][3] +
                         s_red[2][ni][mi][lane][3];
        const int m0 = mi * 8 + 2 * t;
        const int m1 = m0 + 1;
        if constexpr (kOutF32) {
          float* Yf = static_cast<float*>(Y);
          if (m0 < M) {
            if (live0[ni]) Yf[static_cast<int64_t>(m0) * ldy + row0[ni]] = v0;
            if (live1[ni]) Yf[static_cast<int64_t>(m0) * ldy + row1[ni]] = v2;
          }
          if (m1 < M) {
            if (live0[ni]) Yf[static_cast<int64_t>(m1) * ldy + row0[ni]] = v1;
            if (live1[ni]) Yf[static_cast<int64_t>(m1) * ldy + row1[ni]] = v3;
          }
        } else {
          __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y);
          if (m0 < M) {
            if (live0[ni]) Yb[static_cast<int64_t>(m0) * ldy + row0[ni]] = __float2bfloat16_rn(v0);
            if (live1[ni]) Yb[static_cast<int64_t>(m0) * ldy + row1[ni]] = __float2bfloat16_rn(v2);
          }
          if (m1 < M) {
            if (live0[ni]) Yb[static_cast<int64_t>(m1) * ldy + row0[ni]] = __float2bfloat16_rn(v1);
            if (live1[ni]) Yb[static_cast<int64_t>(m1) * ldy + row1[ni]] = __float2bfloat16_rn(v3);
          }
        }
      }
    }
  }
}

// 128B-coalesced uint4-burst FP8 E4M3 x FP8 E4M3 (UE8M0 1x32) TC GEMM for lm_head (fmt==3,
// M in [9, 64], N=32320, K=5120): zero shfl_u2_pair, 128B/row bursts -> ~220 GB/s vs ~120 GB/s.
template <int kBM, int kN2, bool kOutF32>
__global__ void __launch_bounds__(128, (kBM * kN2 <= 48) ? 4 : 3)
k_fp8_1x32_tc_gemm_coal128_sm120(const uint8_t* __restrict__ X_q8,
                                 const uint8_t* __restrict__ X_s8,
                                 const uint8_t* __restrict__ W_q8,
                                 const uint8_t* __restrict__ W_s8,
                                 void* __restrict__ Y, int64_t ldy,
                                 float* __restrict__ part_out, int M, int N, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 16 && kBM <= 64, "kBM must be 16..64 multiple of 8");
  constexpr int kMi = kBM / 8;

  __shared__ union {
    struct {
      uint32_t W[16 * kN2][33];
      uint8_t S[16 * kN2][4];
    } ld;
    float red[3][kN2][kMi][32][4];
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lr = tid >> 3;
  const int lc = tid & 7;

  const int n0 = static_cast<int>(blockIdx.x) * (kN2 * 16);
  const int nb = K >> 5;
  const int nb128 = K >> 7;
  const int split_k = static_cast<int>(gridDim.y);
  const int sk_id = static_cast<int>(blockIdx.y);
  const int bk_per = (nb128 + split_k - 1) / split_k;
  const int bk_start = sk_id * bk_per;
  const int bk_end = min(nb128, bk_start + bk_per);
  const int64_t w_stride_u4 = K >> 4;
  const int64_t x_stride_u32 = K >> 2;
  const uint4* w_base = reinterpret_cast<const uint4*>(W_q8);
  const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(X_q8);

  float acc[kN2][kMi][4] = {};

  for (int bk = bk_start; bk < bk_end; ++bk) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      const int rr = ni * 16 + lr;
      const int gr = n0 + rr;
      const bool live = (gr < N);
      const uint4 wv = live ? ld_global_nc_na_u4(w_base + static_cast<int64_t>(gr) * w_stride_u4 +
                                                 static_cast<int64_t>(bk) * 8 + lc)
                            : make_uint4(0u, 0u, 0u, 0u);
      smem.ld.W[rr][4 * lc + 0] = wv.x;
      smem.ld.W[rr][4 * lc + 1] = wv.y;
      smem.ld.W[rr][4 * lc + 2] = wv.z;
      smem.ld.W[rr][4 * lc + 3] = wv.w;
      if (lc < 4) {
        smem.ld.S[rr][lc] = live ? __ldg(W_s8 + static_cast<int64_t>(gr) * nb + bk * 4 + lc) : 127u;
      }
    }
    __syncthreads();

    const int b = bk * 4 + wid;
    uint32_t b0[kMi], b1[kMi], sb[kMi];
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const int xr = mi * 8 + g;
      if (xr < M) {
        const uint32_t* xp = x_u32 + static_cast<int64_t>(xr) * x_stride_u32 + b * 8;
        b0[mi] = __ldg(xp + t);
        b1[mi] = __ldg(xp + t + 4);
        sb[mi] = (t == 0) ? static_cast<uint32_t>(__ldg(X_s8 + static_cast<int64_t>(xr) * nb + b))
                          : 0u;
      } else {
        b0[mi] = 0u;
        b1[mi] = 0u;
        sb[mi] = 0u;
      }
    }
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      const int r0 = ni * 16 + g;
      const int r1 = r0 + 8;
      const uint32_t a0 = smem.ld.W[r0][wid * 8 + t];
      const uint32_t a2 = smem.ld.W[r0][wid * 8 + t + 4];
      const uint32_t a1 = smem.ld.W[r1][wid * 8 + t];
      const uint32_t a3 = smem.ld.W[r1][wid * 8 + t + 4];
      const uint32_t sa = (t == 0) ? static_cast<uint32_t>(smem.ld.S[r0][wid])
                                   : ((t == 1) ? static_cast<uint32_t>(smem.ld.S[r1][wid]) : 0u);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        sm120_mma_mxf8_1x_16832(acc[ni][mi], a0, a1, a2, a3, b0[mi], b1[mi], sa, sb[mi]);
      }
    }
    __syncthreads();
  }

  if (wid > 0) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        smem.red[wid - 1][ni][mi][lane][0] = acc[ni][mi][0];
        smem.red[wid - 1][ni][mi][lane][1] = acc[ni][mi][1];
        smem.red[wid - 1][ni][mi][lane][2] = acc[ni][mi][2];
        smem.red[wid - 1][ni][mi][lane][3] = acc[ni][mi][3];
      }
    }
  }
  __syncthreads();

  if (wid == 0) {
#pragma unroll
    for (int ni = 0; ni < kN2; ++ni) {
      const int row0 = n0 + ni * 16 + g;
      const int row1 = row0 + 8;
      const bool live0 = (row0 < N);
      const bool live1 = (row1 < N);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const float v0 = acc[ni][mi][0] + smem.red[0][ni][mi][lane][0] +
                         smem.red[1][ni][mi][lane][0] + smem.red[2][ni][mi][lane][0];
        const float v1 = acc[ni][mi][1] + smem.red[0][ni][mi][lane][1] +
                         smem.red[1][ni][mi][lane][1] + smem.red[2][ni][mi][lane][1];
        const float v2 = acc[ni][mi][2] + smem.red[0][ni][mi][lane][2] +
                         smem.red[1][ni][mi][lane][2] + smem.red[2][ni][mi][lane][2];
        const float v3 = acc[ni][mi][3] + smem.red[0][ni][mi][lane][3] +
                         smem.red[1][ni][mi][lane][3] + smem.red[2][ni][mi][lane][3];
        const int m0 = mi * 8 + 2 * t;
        const int m1 = m0 + 1;
        if constexpr (kOutF32) {
          const bool use_sk = (split_k > 1 && part_out != nullptr);
          float* Yf = use_sk ? (part_out + static_cast<int64_t>(sk_id) * M * N)
                             : static_cast<float*>(Y);
          const int64_t out_ld = use_sk ? static_cast<int64_t>(N) : ldy;
          if (m0 < M) {
            if (live0) Yf[static_cast<int64_t>(m0) * out_ld + row0] = v0;
            if (live1) Yf[static_cast<int64_t>(m0) * out_ld + row1] = v2;
          }
          if (m1 < M) {
            if (live0) Yf[static_cast<int64_t>(m1) * out_ld + row0] = v1;
            if (live1) Yf[static_cast<int64_t>(m1) * out_ld + row1] = v3;
          }
        } else {
          __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y);
          if (m0 < M) {
            if (live0) Yb[static_cast<int64_t>(m0) * ldy + row0] = __float2bfloat16_rn(v0);
            if (live1) Yb[static_cast<int64_t>(m0) * ldy + row1] = __float2bfloat16_rn(v2);
          }
          if (m1 < M) {
            if (live0) Yb[static_cast<int64_t>(m1) * ldy + row0] = __float2bfloat16_rn(v1);
            if (live1) Yb[static_cast<int64_t>(m1) * ldy + row1] = __float2bfloat16_rn(v3);
          }
        }
      }
    }
  }
}

// 128B-coalesced uint4-burst BF16 x BF16 -> FP32 Tensor Core GEMM for narrow-N MoE router gates:
// Zero shfl_u4_quad, 128B/row bursts (BK=64 BF16s) -> ~212 GB/s flat from M=8..32 (~18.5us/layer!).
template <int kBM>
__global__ void __launch_bounds__(128, (kBM <= 32) ? 4 : 2)
k_bf16_tc_gemm_f32_coal128(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                           const __nv_bfloat16* __restrict__ W, float* __restrict__ Y,
                           float* __restrict__ part_out, int M, int N, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 8 && kBM <= 48, "kBM must be 8..48 multiple of 8");
  constexpr int kMi = kBM / 8;

  __shared__ union {
    uint32_t W[16][33];  // 16 rows x 64 bf16 (32 u32 = 128B)
    float red[3][kMi][32][4];
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lr = tid >> 3;
  const int lc = tid & 7;

  const int n0 = static_cast<int>(blockIdx.x) * 16;
  const int nb64 = K >> 6;
  const int split_k = static_cast<int>(gridDim.y);
  const int sk_id = static_cast<int>(blockIdx.y);
  const int bk_per = (nb64 + split_k - 1) / split_k;
  const int bk_start = sk_id * bk_per;
  const int bk_end = min(nb64, bk_start + bk_per);
  const int64_t w_stride_u4 = K >> 3;
  const int64_t x_stride_u2 = ldx >> 2;
  const uint4* w_base = reinterpret_cast<const uint4*>(W);
  const uint2* x_u2 = reinterpret_cast<const uint2*>(X);

  float acc[kMi][4] = {};

  for (int bk = bk_start; bk < bk_end; ++bk) {
    const int gr = n0 + lr;
    const bool live = (gr < N);
    const uint4 wv = live ? ld_global_nc_na_u4(w_base + static_cast<int64_t>(gr) * w_stride_u4 +
                                               static_cast<int64_t>(bk) * 8 + lc)
                          : make_uint4(0u, 0u, 0u, 0u);
    smem.W[lr][4 * lc + 0] = wv.x;
    smem.W[lr][4 * lc + 1] = wv.y;
    smem.W[lr][4 * lc + 2] = wv.z;
    smem.W[lr][4 * lc + 3] = wv.w;
    __syncthreads();

    const int c0 = wid * 8 + t * 2;
    const uint32_t a0 = smem.W[g][c0];
    const uint32_t a2 = smem.W[g][c0 + 1];
    const uint32_t a1 = smem.W[g + 8][c0];
    const uint32_t a3 = smem.W[g + 8][c0 + 1];
    const int64_t x_off = static_cast<int64_t>(bk) * 16 + wid * 4 + t;
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const int xr = mi * 8 + g;
      const uint2 xv =
          (xr < M) ? __ldg(x_u2 + static_cast<int64_t>(xr) * x_stride_u2 + x_off) : make_uint2(0u, 0u);
      mma_bf16_16816(acc[mi], a0, a1, a2, a3, xv.x, xv.y);
    }
    __syncthreads();
  }

  if (wid > 0) {
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      smem.red[wid - 1][mi][lane][0] = acc[mi][0];
      smem.red[wid - 1][mi][lane][1] = acc[mi][1];
      smem.red[wid - 1][mi][lane][2] = acc[mi][2];
      smem.red[wid - 1][mi][lane][3] = acc[mi][3];
    }
  }
  __syncthreads();

  if (wid == 0) {
    const int row0 = n0 + g;
    const int row1 = row0 + 8;
    const bool live0 = (row0 < N);
    const bool live1 = (row1 < N);
    const int64_t sk_base = static_cast<int64_t>(sk_id) * M * N;
    float* dst = (split_k > 1) ? (part_out + sk_base) : Y;
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const float v0 = acc[mi][0] + smem.red[0][mi][lane][0] + smem.red[1][mi][lane][0] +
                       smem.red[2][mi][lane][0];
      const float v1 = acc[mi][1] + smem.red[0][mi][lane][1] + smem.red[1][mi][lane][1] +
                       smem.red[2][mi][lane][1];
      const float v2 = acc[mi][2] + smem.red[0][mi][lane][2] + smem.red[1][mi][lane][2] +
                       smem.red[2][mi][lane][2];
      const float v3 = acc[mi][3] + smem.red[0][mi][lane][3] + smem.red[1][mi][lane][3] +
                       smem.red[2][mi][lane][3];
      const int m0 = mi * 8 + 2 * t;
      const int m1 = m0 + 1;
      if (m0 < M) {
        if (live0) dst[static_cast<int64_t>(m0) * N + row0] = v0;
        if (live1) dst[static_cast<int64_t>(m0) * N + row1] = v2;
      }
      if (m1 < M) {
        if (live0) dst[static_cast<int64_t>(m1) * N + row0] = v1;
        if (live1) dst[static_cast<int64_t>(m1) * N + row1] = v3;
      }
    }
  }
}

// High-occupancy split-K BF16 x BF16 -> FP32 Tensor Core GEMM for narrow-N MoE router gates
// (M <= 48, N = 384, K = 5120): 24 N-tiles x split_k=4 = 96 CTAs saturating all 48 GB10 SMs with
// 32B-coalesced streaming weight loads (L1::no_allocate) and 100% exact BF16->FP32 accumulation.
template <int kBM>
__global__ void __launch_bounds__(128, (kBM <= 32) ? 4 : 2)
k_bf16_tc_gemm_f32_sk(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                      const __nv_bfloat16* __restrict__ W, float* __restrict__ Y,
                      float* __restrict__ part_out, int M, int N, int K) {
  static_assert((kBM % 8) == 0 && kBM >= 8 && kBM <= 48, "kBM must be 8..48 multiple of 8");
  constexpr int kMi = kBM / 8;

  __shared__ float s_red[3][kMi][32][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int row0 = static_cast<int>(blockIdx.x) * 16 + g;
  const int row1 = row0 + 8;
  const bool live0 = (row0 < N);
  const bool live1 = (row1 < N);

  const int split_k = static_cast<int>(gridDim.y);
  const int sk_id = static_cast<int>(blockIdx.y);
  const bool vec16_ok = ((K & 31) == 0) && ((ldx & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(X) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(W) & 15u) == 0);

  float acc[kMi][4] = {};

  if (vec16_ok) {
    const int nb32 = K >> 5;
    const int b_per = (nb32 + split_k - 1) / split_k;
    const int b_start = sk_id * b_per;
    const int b_end = min(nb32, b_start + b_per);
    const int64_t w_stride_u4 = K >> 3;
    const int64_t x_stride_u4 = ldx >> 3;
    const uint4* w_r0 = reinterpret_cast<const uint4*>(W) +
                        static_cast<int64_t>(live0 ? row0 : 0) * w_stride_u4;
    const uint4* w_r1 = reinterpret_cast<const uint4*>(W) +
                        static_cast<int64_t>(live1 ? row1 : 0) * w_stride_u4;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);

    for (int b = b_start + wid; b < b_end; b += 4) {
      const int64_t kb = static_cast<int64_t>(b) * 4 + t;
      const uint4 u0 = live0 ? ld_global_nc_na_u4(w_r0 + kb) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 u1 = live1 ? ld_global_nc_na_u4(w_r1 + kb) : make_uint4(0u, 0u, 0u, 0u);
      uint32_t a00, a20, a01, a21, a10, a30, a11, a31;
      shfl_u4_quad(u0, t, a00, a20, a01, a21);
      shfl_u4_quad(u1, t, a10, a30, a11, a31);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const int xr = mi * 8 + g;
        const uint4 xu = (xr < M) ? __ldg(x_u4 + static_cast<int64_t>(xr) * x_stride_u4 + kb)
                                  : make_uint4(0u, 0u, 0u, 0u);
        uint32_t b00, b10, b01, b11;
        shfl_u4_quad(xu, t, b00, b10, b01, b11);
        mma_bf16_16816(acc[mi], a00, a10, a20, a30, b00, b10);
        mma_bf16_16816(acc[mi], a01, a11, a21, a31, b01, b11);
      }
    }
  } else {
    const int nb16 = K >> 4;
    const int b_per = (nb16 + split_k - 1) / split_k;
    const int b_start = sk_id * b_per;
    const int b_end = min(nb16, b_start + b_per);
    const int64_t w_stride_u2 = K >> 2;
    const int64_t x_stride_u2 = ldx >> 2;
    const uint2* w_r0 = reinterpret_cast<const uint2*>(W) +
                        static_cast<int64_t>(live0 ? row0 : 0) * w_stride_u2;
    const uint2* w_r1 = reinterpret_cast<const uint2*>(W) +
                        static_cast<int64_t>(live1 ? row1 : 0) * w_stride_u2;
    const uint2* x_u2 = reinterpret_cast<const uint2*>(X);

    for (int b = b_start + wid; b < b_end; b += 4) {
      const int64_t kb = static_cast<int64_t>(b) * 4 + t;
      const uint2 u0 = live0 ? ld_global_nc_na_u2(w_r0 + kb) : make_uint2(0u, 0u);
      const uint2 u1 = live1 ? ld_global_nc_na_u2(w_r1 + kb) : make_uint2(0u, 0u);
      uint32_t a0, a1, a2, a3;
      shfl_u2_pair(u0, lane, a0, a2);
      shfl_u2_pair(u1, lane, a1, a3);
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const int xr = mi * 8 + g;
        const uint2 xu =
            (xr < M) ? __ldg(x_u2 + static_cast<int64_t>(xr) * x_stride_u2 + kb)
                     : make_uint2(0u, 0u);
        uint32_t b0, b1;
        shfl_u2_pair(xu, lane, b0, b1);
        mma_bf16_16816(acc[mi], a0, a1, a2, a3, b0, b1);
      }
    }
  }

  if (wid > 0) {
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      s_red[wid - 1][mi][lane][0] = acc[mi][0];
      s_red[wid - 1][mi][lane][1] = acc[mi][1];
      s_red[wid - 1][mi][lane][2] = acc[mi][2];
      s_red[wid - 1][mi][lane][3] = acc[mi][3];
    }
  }
  __syncthreads();

  if (wid == 0) {
    const int64_t sk_base = static_cast<int64_t>(sk_id) * M * N;
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const float v0 = acc[mi][0] + s_red[0][mi][lane][0] + s_red[1][mi][lane][0] +
                       s_red[2][mi][lane][0];
      const float v1 = acc[mi][1] + s_red[0][mi][lane][1] + s_red[1][mi][lane][1] +
                       s_red[2][mi][lane][1];
      const float v2 = acc[mi][2] + s_red[0][mi][lane][2] + s_red[1][mi][lane][2] +
                       s_red[2][mi][lane][2];
      const float v3 = acc[mi][3] + s_red[0][mi][lane][3] + s_red[1][mi][lane][3] +
                       s_red[2][mi][lane][3];
      const int m0 = mi * 8 + 2 * t;
      const int m1 = m0 + 1;
      float* dst = (split_k > 1) ? (part_out + sk_base) : Y;
      if (m0 < M) {
        if (live0) dst[static_cast<int64_t>(m0) * N + row0] = v0;
        if (live1) dst[static_cast<int64_t>(m0) * N + row1] = v2;
      }
      if (m1 < M) {
        if (live0) dst[static_cast<int64_t>(m1) * N + row0] = v1;
        if (live1) dst[static_cast<int64_t>(m1) * N + row1] = v3;
      }
    }
  }
}

void launch_fp8_1x32_tc_gemm_sm120(const uint8_t* X_q8, const uint8_t* X_s8, const uint8_t* W_q8,
                                   const uint8_t* W_s8, void* Y, int64_t ldy, bool y_f32, size_t m,
                                   int N, int K, cudaStream_t cu_s,
                                   float* sk_buf = nullptr, size_t sk_cap = 0) {
  const int M = static_cast<int>(m);
  const uint32_t g16 = static_cast<uint32_t>((N + 15) / 16);
  const uint32_t g32 = static_cast<uint32_t>((N + 31) / 32);
  const bool use_coal128 = dsv41_dec_coal128_enabled() && ((K & 127) == 0) &&
                           ((reinterpret_cast<uintptr_t>(W_q8) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(X_q8) & 3u) == 0);
  if (use_coal128) {
    if (y_f32) {
      int split_k = 1;
      if (sk_buf != nullptr && g16 < 192u && (K >> 7) >= 8) {
        const int want = (192 + static_cast<int>(g16) - 1) / static_cast<int>(g16);
        const size_t mn = m * static_cast<size_t>(N);
        const int max_by_cap = (mn > 0) ? static_cast<int>(sk_cap / mn) : 1;
        const int max_by_k = std::max(1, (K >> 7) / 4);
        split_k = std::min({want, max_by_cap, max_by_k, 8});
        if (split_k < 1) split_k = 1;
      }
      if (split_k > 1) {
        dim3 gsk(g16, static_cast<uint32_t>(split_k));
        if (M <= 16)
          k_fp8_1x32_tc_gemm_coal128_sm120<16, 1, true><<<gsk, 128, 0, cu_s>>>(
              X_q8, X_s8, W_q8, W_s8, Y, ldy, sk_buf, M, N, K);
        else if (M <= 24)
          k_fp8_1x32_tc_gemm_coal128_sm120<24, 1, true><<<gsk, 128, 0, cu_s>>>(
              X_q8, X_s8, W_q8, W_s8, Y, ldy, sk_buf, M, N, K);
        else if (M <= 32)
          k_fp8_1x32_tc_gemm_coal128_sm120<32, 1, true><<<gsk, 128, 0, cu_s>>>(
              X_q8, X_s8, W_q8, W_s8, Y, ldy, sk_buf, M, N, K);
        else if (M <= 48)
          k_fp8_1x32_tc_gemm_coal128_sm120<48, 1, true><<<gsk, 128, 0, cu_s>>>(
              X_q8, X_s8, W_q8, W_s8, Y, ldy, sk_buf, M, N, K);
        else
          k_fp8_1x32_tc_gemm_coal128_sm120<64, 1, true><<<gsk, 128, 0, cu_s>>>(
              X_q8, X_s8, W_q8, W_s8, Y, ldy, sk_buf, M, N, K);
        const uint32_t rg = static_cast<uint32_t>((M * N + 255) / 256);
        k_mxfp4_sk_reduce<true, false><<<rg, 256, 0, cu_s>>>(sk_buf, Y, ldy, M, N, split_k);
        return;
      }
      if (M <= 16)
        k_fp8_1x32_tc_gemm_coal128_sm120<16, 1, true><<<g16, 128, 0, cu_s>>>(
            X_q8, X_s8, W_q8, W_s8, Y, ldy, nullptr, M, N, K);
      else if (M <= 24)
        k_fp8_1x32_tc_gemm_coal128_sm120<24, 1, true><<<g16, 128, 0, cu_s>>>(
            X_q8, X_s8, W_q8, W_s8, Y, ldy, nullptr, M, N, K);
      else if (M <= 32)
        k_fp8_1x32_tc_gemm_coal128_sm120<32, 2, true><<<g32, 128, 0, cu_s>>>(
            X_q8, X_s8, W_q8, W_s8, Y, ldy, nullptr, M, N, K);
      else if (M <= 48)
        k_fp8_1x32_tc_gemm_coal128_sm120<48, 2, true><<<g32, 128, 0, cu_s>>>(
            X_q8, X_s8, W_q8, W_s8, Y, ldy, nullptr, M, N, K);
      else
        k_fp8_1x32_tc_gemm_coal128_sm120<64, 2, true><<<g32, 128, 0, cu_s>>>(
            X_q8, X_s8, W_q8, W_s8, Y, ldy, nullptr, M, N, K);
    } else {
      if (M <= 16)
        k_fp8_1x32_tc_gemm_coal128_sm120<16, 1, false><<<g16, 128, 0, cu_s>>>(
            X_q8, X_s8, W_q8, W_s8, Y, ldy, nullptr, M, N, K);
      else if (M <= 24)
        k_fp8_1x32_tc_gemm_coal128_sm120<24, 1, false><<<g16, 128, 0, cu_s>>>(
            X_q8, X_s8, W_q8, W_s8, Y, ldy, nullptr, M, N, K);
      else if (M <= 32)
        k_fp8_1x32_tc_gemm_coal128_sm120<32, 2, false><<<g32, 128, 0, cu_s>>>(
            X_q8, X_s8, W_q8, W_s8, Y, ldy, nullptr, M, N, K);
      else if (M <= 48)
        k_fp8_1x32_tc_gemm_coal128_sm120<48, 2, false><<<g32, 128, 0, cu_s>>>(
            X_q8, X_s8, W_q8, W_s8, Y, ldy, nullptr, M, N, K);
      else
        k_fp8_1x32_tc_gemm_coal128_sm120<64, 2, false><<<g32, 128, 0, cu_s>>>(
            X_q8, X_s8, W_q8, W_s8, Y, ldy, nullptr, M, N, K);
    }
    return;
  }
  if (y_f32) {
    if (M <= 16)
      k_fp8_1x32_tc_gemm_sm120<16, 1, true><<<g16, 128, 0, cu_s>>>(X_q8, X_s8, W_q8, W_s8, Y, ldy,
                                                                   M, N, K);
    else if (M <= 24)
      k_fp8_1x32_tc_gemm_sm120<24, 1, true><<<g16, 128, 0, cu_s>>>(X_q8, X_s8, W_q8, W_s8, Y, ldy,
                                                                   M, N, K);
    else if (M <= 32)
      k_fp8_1x32_tc_gemm_sm120<32, 2, true><<<g32, 128, 0, cu_s>>>(X_q8, X_s8, W_q8, W_s8, Y, ldy,
                                                                   M, N, K);
    else if (M <= 48)
      k_fp8_1x32_tc_gemm_sm120<48, 2, true><<<g32, 128, 0, cu_s>>>(X_q8, X_s8, W_q8, W_s8, Y, ldy,
                                                                   M, N, K);
    else
      k_fp8_1x32_tc_gemm_sm120<64, 2, true><<<g32, 128, 0, cu_s>>>(X_q8, X_s8, W_q8, W_s8, Y, ldy,
                                                                   M, N, K);
  } else {
    if (M <= 16)
      k_fp8_1x32_tc_gemm_sm120<16, 1, false><<<g16, 128, 0, cu_s>>>(X_q8, X_s8, W_q8, W_s8, Y, ldy,
                                                                    M, N, K);
    else if (M <= 24)
      k_fp8_1x32_tc_gemm_sm120<24, 1, false><<<g16, 128, 0, cu_s>>>(X_q8, X_s8, W_q8, W_s8, Y, ldy,
                                                                    M, N, K);
    else if (M <= 32)
      k_fp8_1x32_tc_gemm_sm120<32, 2, false><<<g32, 128, 0, cu_s>>>(X_q8, X_s8, W_q8, W_s8, Y, ldy,
                                                                    M, N, K);
    else if (M <= 48)
      k_fp8_1x32_tc_gemm_sm120<48, 2, false><<<g32, 128, 0, cu_s>>>(X_q8, X_s8, W_q8, W_s8, Y, ldy,
                                                                    M, N, K);
    else
      k_fp8_1x32_tc_gemm_sm120<64, 2, false><<<g32, 128, 0, cu_s>>>(X_q8, X_s8, W_q8, W_s8, Y, ldy,
                                                                    M, N, K);
  }
}

void launch_mxfp4_f16s_tc_gemm(const __nv_bfloat16* X, int64_t ldx, const uint8_t* W,
                               const __half* S, void* Y, int64_t ldy, int y_f32, size_t m, int N,
                               int K, cudaStream_t cu_s,
                               float* sk_buf = nullptr, size_t sk_cap = 0) {
  static const bool use_sk = [] {
    const char* e = std::getenv("BLACKFOLD_DSV41_DEC_TC_SK");
    return !e || e[0] != '0';
  }();
  const int M = static_cast<int>(m);
  if (use_sk && (K >= 256)) {
    if (y_f32)
      dispatch_mxfp4_f16s_tc_gemm_sk<true, false>(X, ldx, W, S, Y, ldy, M, N, K, cu_s, sk_buf,
                                                  sk_cap);
    else
      dispatch_mxfp4_f16s_tc_gemm_sk<false, false>(X, ldx, W, S, Y, ldy, M, N, K, cu_s, sk_buf,
                                                   sk_cap);
    return;
  }
  const uint32_t grid = static_cast<uint32_t>((N + 63) / 64);
  if (y_f32) {
    if (M <= 16)
      k_mxfp4_f16s_tc_gemm<16, true, false><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, M, N, K);
    else if (M <= 32)
      k_mxfp4_f16s_tc_gemm<32, true, false><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, M, N, K);
    else if (M <= 48)
      k_mxfp4_f16s_tc_gemm<48, true, false><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, M, N, K);
    else
      k_mxfp4_f16s_tc_gemm<64, true, false><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, M, N, K);
  } else {
    if (M <= 16)
      k_mxfp4_f16s_tc_gemm<16, false, false><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, M, N, K);
    else if (M <= 32)
      k_mxfp4_f16s_tc_gemm<32, false, false><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, M, N, K);
    else if (M <= 48)
      k_mxfp4_f16s_tc_gemm<48, false, false><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, M, N, K);
    else
      k_mxfp4_f16s_tc_gemm<64, false, false><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, M, N, K);
  }
}

void launch_mxfp4_f16s_gemv_mr(const __nv_bfloat16* X, int64_t ldx, const uint8_t* W,
                               const __half* S, void* Y, int64_t ldy, int y_f32, size_t m, int N,
                               int K, cudaStream_t cu_s) {
  const bool use_s16 = (K <= 2048) && ((K & 31) == 0) && ((ldx & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(W) & 15u) == 0) &&
                       ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const uint32_t grid = static_cast<uint32_t>(use_s16 ? ((N + 7) / 8) : ((N + 3) / 4));
  for (size_t m0 = 0; m0 < m;) {
    const size_t rem = m - m0;
    const size_t cm = (rem >= 16) ? 16 : std::min<size_t>(8, rem);
    const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * ldx;
    void* ym = y_f32 ? static_cast<void*>(reinterpret_cast<float*>(Y) + static_cast<int64_t>(m0) * ldy)
                     : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(Y) +
                                          static_cast<int64_t>(m0) * ldy);
    if (use_s16) {
      switch (cm) {
        case 1: k_mxfp4_f16s_gemv_mr_s16<1><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 2: k_mxfp4_f16s_gemv_mr_s16<2><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 3: k_mxfp4_f16s_gemv_mr_s16<3><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 4: k_mxfp4_f16s_gemv_mr_s16<4><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 5: k_mxfp4_f16s_gemv_mr_s16<5><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 6: k_mxfp4_f16s_gemv_mr_s16<6><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 7: k_mxfp4_f16s_gemv_mr_s16<7><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 8: k_mxfp4_f16s_gemv_mr_s16<8><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        default: k_mxfp4_f16s_gemv_mr_s16<16><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      }
    } else {
      switch (cm) {
        case 1: k_mxfp4_f16s_gemv_mr<1><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 2: k_mxfp4_f16s_gemv_mr<2><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 3: k_mxfp4_f16s_gemv_mr<3><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 4: k_mxfp4_f16s_gemv_mr<4><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 5: k_mxfp4_f16s_gemv_mr<5><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 6: k_mxfp4_f16s_gemv_mr<6><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 7: k_mxfp4_f16s_gemv_mr<7><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        case 8: k_mxfp4_f16s_gemv_mr<8><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
        default: k_mxfp4_f16s_gemv_mr<16><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      }
    }
    m0 += cm;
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

// Quantize BF16 [R, K] -> MXFP8 (E4M3 [R, K] + UE8M0 1x32 [R, K/32]).
// 8 threads per 32-element block, 16 blocks (512 elems) per 128-thread CTA.
__global__ void __launch_bounds__(128)
k_quant_bf16_to_fp8_1x32(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                         uint32_t* __restrict__ out_q8_u32, uint8_t* __restrict__ out_s8,
                         int R, int K) {
  const int r = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x) * 16 + (static_cast<int>(threadIdx.x) >> 3);
  const int sub = static_cast<int>(threadIdx.x) & 7;
  const int nblk = K >> 5;
  if (r >= R || blk >= nblk) return;

  const __nv_bfloat16* xp = X + static_cast<int64_t>(r) * ldx + blk * 32 + sub * 4;
  float f0, f1, f2, f3;
  if ((reinterpret_cast<uintptr_t>(xp) & 7u) == 0) {
    const uint2 u = *reinterpret_cast<const uint2*>(xp);
    f0 = bf16_lo_to_f32(u.x);
    f1 = bf16_hi_to_f32(u.x);
    f2 = bf16_lo_to_f32(u.y);
    f3 = bf16_hi_to_f32(u.y);
  } else {
    f0 = __bfloat162float(xp[0]);
    f1 = __bfloat162float(xp[1]);
    f2 = __bfloat162float(xp[2]);
    f3 = __bfloat162float(xp[3]);
  }
  float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
  const uint32_t sub8_mask = 0xFFu << (static_cast<int>(threadIdx.x) & 24);
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 1, 8));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 2, 8));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 4, 8));

  uint8_t sc_u8;
  float inv_sc;
  if (am == 0.0f) {
    sc_u8 = 127u;
    inv_sc = 0.0f;
  } else {
    const uint32_t bits = __float_as_uint(am * (1.0f / 448.0f));
    int exp = static_cast<int>((bits + 0x007FFFFFu) >> 23);
    exp = max(1, min(254, exp));
    sc_u8 = static_cast<uint8_t>(exp);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
  }
  const uint16_t p0 = cvt_f32x2_e4m3x2(f0 * inv_sc, f1 * inv_sc);
  const uint16_t p1 = cvt_f32x2_e4m3x2(f2 * inv_sc, f3 * inv_sc);
  out_q8_u32[static_cast<int64_t>(r) * (K >> 2) + blk * 8 + sub] =
      static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  if (sub == 0) {
    out_s8[static_cast<int64_t>(r) * nblk + blk] = sc_u8;
  }
}

// Multi-row vectorized FP8 (E4M3 + per-row 1x32 UE8M0) GEMV for fmt==3 (e.g. lm_head).
template <int kM>
__global__ void __launch_bounds__(128)
k_fp8_1x32_gemv_mr(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                   const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                   void* __restrict__ Y, int64_t ldy, int y_f32, int N, int K) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row_n = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row_n >= N) return;

  const uint8_t* wrow = W + static_cast<int64_t>(row_n) * K;
  const int kb = K >> 5;
  const uint8_t* srow = S + static_cast<int64_t>(row_n) * kb;

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  const int n16 = K >> 4;
  const uint4* w16 = reinterpret_cast<const uint4*>(wrow);
  for (int v = lane; v < n16; v += 32) {
    const float sc = ue8m0_to_f32(__ldg(srow + (v >> 1)));
    const uint4 wpk = __ldg(w16 + v);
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

// 1-CTA-per-row 4-warp FP8 (E4M3 + 1x32 UE8M0) -> FP32 GEMV for small-N decode routers
// (e.g. N=384, K=5120, M=1..8): 384 CTAs saturate all 48 SMs on GB10 in 1 single kernel launch
// (zero X quant, zero split-K reduce; ~0.51 ms / 40 layers vs ~1.35 ms 3-kernel FP8 TC path).
template <int kM>
__global__ void __launch_bounds__(128)
k_fp8_1x32_gemv_1row_4w(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                        float* __restrict__ Y, int64_t ldy, int N, int K) {
  const int row_n = static_cast<int>(blockIdx.x);
  if (row_n >= N) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row_n) * K);
  const uint8_t* srow = S + static_cast<int64_t>(row_n) * (K >> 5);
  const int n16 = K >> 4;

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  for (int v = tid; v < n16; v += 128) {
    const float sc = ue8m0_to_f32(__ldg(srow + (v >> 1)));
    const uint4 wpk = __ldg(w16 + v);
    float wf[8];
    unpack_fp8x4(wpk.x, sc, wf + 0);
    unpack_fp8x4(wpk.y, sc, wf + 4);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 xv0 =
          __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * ldx) + 2 * v);
      acc[m] = dot_bf16x8_f32(xv0, wf, acc[m]);
    }
    unpack_fp8x4(wpk.z, sc, wf + 0);
    unpack_fp8x4(wpk.w, sc, wf + 4);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 xv1 =
          __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * ldx) + 2 * v + 1);
      acc[m] = dot_bf16x8_f32(xv1, wf, acc[m]);
    }
  }

  __shared__ float smem[4][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = warp_sum(acc[m]);
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < kM; ++m) smem[wid][m] = acc[m];
  }
  __syncthreads();
  if (tid < kM) {
    Y[static_cast<int64_t>(tid) * ldy + row_n] =
        smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
  }
}

// 2D-tiled 1-CTA-per-(row, 8-token-tile) FP8 (E4M3 + 1x32 UE8M0) -> FP32 GEMV for batched decode
// routers (M=9..32, N=384, K=5120): shares the ~2 MB weight matrix in L2 across M-tiles and avoids
// the 3-kernel FP8 TC overhead (0.78..1.51 ms vs 1.50..2.15 ms / 40 layers on GB10).
template <int kM, bool kFullTile>
__global__ void __launch_bounds__(128)
k_fp8_1x32_gemv_1row_4w_tiled(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                              const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                              float* __restrict__ Y, int64_t ldy, int M, int N, int K) {
  const int row_n = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * kM;
  if (row_n >= N || m0 >= M) return;
  const int cm = kFullTile ? kM : ((M - m0 < kM) ? (M - m0) : kM);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(row_n) * K);
  const uint8_t* srow = S + static_cast<int64_t>(row_n) * (K >> 5);
  const int n16 = K >> 4;

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  for (int v = tid; v < n16; v += 128) {
    const float sc = ue8m0_to_f32(__ldg(srow + (v >> 1)));
    const uint4 wpk = __ldg(w16 + v);
    float wf[8];
    unpack_fp8x4(wpk.x, sc, wf + 0);
    unpack_fp8x4(wpk.y, sc, wf + 4);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      if (kFullTile || m < cm) {
        const uint4 xv0 =
            __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * ldx) + 2 * v);
        acc[m] = dot_bf16x8_f32(xv0, wf, acc[m]);
      }
    }
    unpack_fp8x4(wpk.z, sc, wf + 0);
    unpack_fp8x4(wpk.w, sc, wf + 4);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      if (kFullTile || m < cm) {
        const uint4 xv1 = __ldg(
            reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * ldx) + 2 * v + 1);
        acc[m] = dot_bf16x8_f32(xv1, wf, acc[m]);
      }
    }
  }

  __shared__ float smem[4][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = warp_sum(acc[m]);
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < kM; ++m) smem[wid][m] = acc[m];
  }
  __syncthreads();
  if (tid < cm) {
    Y[static_cast<int64_t>(m0 + tid) * ldy + row_n] =
        smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
  }
}

void launch_fp8_1x32_gemv_1row_4w_tiled(const __nv_bfloat16* X, int64_t ldx, const uint8_t* W,
                                        const uint8_t* S, float* Y, int64_t ldy, size_t m, int N,
                                        int K, cudaStream_t cu_s) {
  dim3 grid(static_cast<uint32_t>(N), static_cast<uint32_t>((m + 7) / 8));
  if ((m & 7u) == 0u) {
    k_fp8_1x32_gemv_1row_4w_tiled<8, true><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy,
                                                                   static_cast<int>(m), N, K);
  } else {
    k_fp8_1x32_gemv_1row_4w_tiled<8, false><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy,
                                                                    static_cast<int>(m), N, K);
  }
}

void launch_fp8_1x32_gemv_1row_4w(const __nv_bfloat16* X, int64_t ldx, const uint8_t* W,
                                  const uint8_t* S, float* Y, int64_t ldy, size_t m, int N, int K,
                                  cudaStream_t cu_s) {
  const uint32_t grid = static_cast<uint32_t>(N);
  switch (m) {
    case 1: k_fp8_1x32_gemv_1row_4w<1><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, N, K); break;
    case 2: k_fp8_1x32_gemv_1row_4w<2><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, N, K); break;
    case 3: k_fp8_1x32_gemv_1row_4w<3><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, N, K); break;
    case 4: k_fp8_1x32_gemv_1row_4w<4><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, N, K); break;
    case 5: k_fp8_1x32_gemv_1row_4w<5><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, N, K); break;
    case 6: k_fp8_1x32_gemv_1row_4w<6><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, N, K); break;
    case 7: k_fp8_1x32_gemv_1row_4w<7><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, N, K); break;
    default: k_fp8_1x32_gemv_1row_4w<8><<<grid, 128, 0, cu_s>>>(X, ldx, W, S, Y, ldy, N, K); break;
  }
}

void launch_fp8_1x32_gemv_mr(const __nv_bfloat16* X, int64_t ldx, const uint8_t* W,
                             const uint8_t* S, void* Y, int64_t ldy, int y_f32, size_t m, int N,
                             int K, cudaStream_t cu_s) {
  const uint32_t grid = static_cast<uint32_t>((N + 3) / 4);
  for (size_t m0 = 0; m0 < m; m0 += 8) {
    const size_t cm = std::min<size_t>(8, m - m0);
    const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * ldx;
    void* ym = y_f32 ? static_cast<void*>(reinterpret_cast<float*>(Y) + static_cast<int64_t>(m0) * ldy)
                     : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(Y) +
                                          static_cast<int64_t>(m0) * ldy);
    switch (cm) {
      case 1: k_fp8_1x32_gemv_mr<1><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 2: k_fp8_1x32_gemv_mr<2><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 3: k_fp8_1x32_gemv_mr<3><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 4: k_fp8_1x32_gemv_mr<4><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 5: k_fp8_1x32_gemv_mr<5><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 6: k_fp8_1x32_gemv_mr<6><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      case 7: k_fp8_1x32_gemv_mr<7><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
      default: k_fp8_1x32_gemv_mr<8><<<grid, 128, 0, cu_s>>>(xm, ldx, W, S, ym, ldy, y_f32, N, K); break;
    }
  }
}

__global__ void __launch_bounds__(256)
k_unpack_fp8_1x32_bf16_vec(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                           __nv_bfloat16* __restrict__ out, int N, int K) {
  const int k16 = K >> 4;
  const int kb = K >> 5;
  const int v = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
  const int n = static_cast<int>(blockIdx.y) * 8 + static_cast<int>(threadIdx.y);
  if (v >= k16 || n >= N) return;
  const float sc = ue8m0_to_f32(S[static_cast<int64_t>(n) * kb + (v >> 1)]);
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

// Exact normalized 32-point Walsh-Hadamard transform across a 32-lane warp (H_32^T H_32 = I_32).
__device__ __forceinline__ float fwht32_warp(float v) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const float partner = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    v = (lane & mask) ? (partner - v) : (v + partner);
  }
  return v * 0.17677669529663688f;  // rsqrtf(32.0f)
}

// 2-candidate UE8M0 MSE MXFP4 quantizer for a 32-element block across 32 warp lanes (1 elem/lane).
// Outputs coalesced packed uint32_t words on lanes 0..3 and the chosen UE8M0 scale on all lanes.
__device__ __forceinline__ void quantize_mxfp4_ue8m0_warp(float v, uint32_t& out_w_pack,
                                                          uint8_t& out_s8) {
  float am = fabsf(v);
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));

  uint32_t nib = 0u;
  uint8_t sc_u8 = 127u;
  if (am > 0.0f && isfinite(am)) {
    const uint32_t bits = __float_as_uint(am * (1.0f / 6.0f));
    int exp0 = static_cast<int>((bits + 0x007FFFFFu) >> 23);
    exp0 = max(1, min(254, exp0));
    const float s0 = __uint_as_float(static_cast<uint32_t>(exp0) << 23);
    const float inv0 = __uint_as_float(static_cast<uint32_t>(254 - exp0) << 23);
    float q0 = 0.0f;
    const uint32_t nib0 = f32_to_e2m1_nib_and_val(v * inv0, q0);
    int best_exp = exp0;
    uint32_t best_nib = nib0;
    if (exp0 > 1) {
      const float d0 = v - q0 * s0;
      float mse0 = d0 * d0;
      mse0 += __shfl_xor_sync(0xFFFFFFFFu, mse0, 1);
      mse0 += __shfl_xor_sync(0xFFFFFFFFu, mse0, 2);
      mse0 += __shfl_xor_sync(0xFFFFFFFFu, mse0, 4);
      mse0 += __shfl_xor_sync(0xFFFFFFFFu, mse0, 8);
      mse0 += __shfl_xor_sync(0xFFFFFFFFu, mse0, 16);

      const int exp1 = exp0 - 1;
      const float s1 = __uint_as_float(static_cast<uint32_t>(exp1) << 23);
      const float inv1 = __uint_as_float(static_cast<uint32_t>(254 - exp1) << 23);
      float q1 = 0.0f;
      const uint32_t nib1 = f32_to_e2m1_nib_and_val(v * inv1, q1);
      const float d1 = v - q1 * s1;
      float mse1 = d1 * d1;
      mse1 += __shfl_xor_sync(0xFFFFFFFFu, mse1, 1);
      mse1 += __shfl_xor_sync(0xFFFFFFFFu, mse1, 2);
      mse1 += __shfl_xor_sync(0xFFFFFFFFu, mse1, 4);
      mse1 += __shfl_xor_sync(0xFFFFFFFFu, mse1, 8);
      mse1 += __shfl_xor_sync(0xFFFFFFFFu, mse1, 16);
      if (mse1 < mse0) {
        best_exp = exp1;
        best_nib = nib1;
      }
    }
    sc_u8 = static_cast<uint8_t>(best_exp);
    nib = best_nib;
  }
  const uint32_t n1 = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
  const uint32_t b0 = nib | (n1 << 4);
  const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
  const uint32_t h0 = b0 | (b1 << 8);
  const uint32_t h1 = __shfl_down_sync(0xFFFFFFFFu, h0, 4);
  const uint32_t w0 = h0 | (h1 << 16);
  out_w_pack = __shfl_sync(0xFFFFFFFFu, w0, (static_cast<int>(threadIdx.x) & 3) * 8);
  out_s8 = sc_u8;
}

// Startup quantizer: FP8 E4M3 + 32x32 UE8M0 [N, K] -> H_32-rotated E2M1 [N, K/2] + UE8M0 [N, K/32].
// Uses 2-candidate UE8M0 MSE (one-time startup cost, zero serving overhead).
// 1 warp (32 threads) per 32-element K-block, 4 warps (128 threads) per CTA.
__global__ void __launch_bounds__(128)
k_quant_fp8_32x32_to_mxfp4_h32_ue8m0(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                     uint32_t* __restrict__ out_q4_u32,
                                     uint8_t* __restrict__ out_s8, int N, int K) {
  const int row = static_cast<int>(blockIdx.y);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk = static_cast<int>(blockIdx.x) * 4 + warp;
  const int nblk = K >> 5;
  if (row >= N || blk >= nblk) return;

  const float sc_fp8 = ue8m0_to_f32(__ldg(S + static_cast<int64_t>(row >> 5) * nblk + blk));
  const float val = e4m3_to_f32(W[static_cast<int64_t>(row) * K + blk * 32 + lane]) * sc_fp8;
  const float rot = fwht32_warp(val);
  uint32_t w_pack = 0u;
  uint8_t sc_u8 = 127u;
  quantize_mxfp4_ue8m0_warp(rot, w_pack, sc_u8);
  if (lane < 4) {
    out_q4_u32[static_cast<int64_t>(row) * (K >> 3) + blk * 4 + lane] = w_pack;
  }
  if (lane == 0) {
    out_s8[static_cast<int64_t>(row) * nblk + blk] = sc_u8;
  }
}

// Fast 1-pass prefill activation quantizer: BF16 [R, K] -> H_32-rotated E2M1 [R, K/2] + UE8M0 [R, K/32].
// 1 warp (32 threads) per 32-element K-block, 8 warps (256 threads) per CTA, hardware sm120_cvt_f32x2_e2m1x2,
// single 16B coalesced uint4 store per block.
__global__ void __launch_bounds__(256)
k_quant_bf16_to_mxfp4_h32(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                          uint32_t* __restrict__ out_q4_u32, uint8_t* __restrict__ out_s8, int R,
                          int K) {
  const int row = static_cast<int>(blockIdx.y);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk = static_cast<int>(blockIdx.x) * 8 + warp;
  const int nblk = K >> 5;
  if (row >= R || blk >= nblk) return;

  const float val = __bfloat162float(X[static_cast<int64_t>(row) * ldx + blk * 32 + lane]);
  const float rot = fwht32_warp(val);
  float am = fabsf(rot);
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));

  uint8_t sc_u8 = 127u;
  float inv_sc = 0.0f;
  if (am > 0.0f && isfinite(am)) {
    const uint32_t bits = __float_as_uint(am * (1.0f / 6.0f));
    int exp = static_cast<int>((bits + 0x007FFFFFu) >> 23);
    exp = max(1, min(254, exp));
    sc_u8 = static_cast<uint8_t>(exp);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
  }

  const float scaled = rot * inv_sc;
  const float partner = __shfl_down_sync(0xFFFFFFFFu, scaled, 1);
  const uint32_t b0 = static_cast<uint32_t>(sm120_cvt_f32x2_e2m1x2(scaled, partner));
  const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
  const uint32_t h0 = b0 | (b1 << 8);
  const uint32_t h1 = __shfl_down_sync(0xFFFFFFFFu, h0, 4);
  const uint32_t w0 = h0 | (h1 << 16);
  const uint32_t q1 = __shfl_sync(0xFFFFFFFFu, w0, 8);
  const uint32_t q2 = __shfl_sync(0xFFFFFFFFu, w0, 16);
  const uint32_t q3 = __shfl_sync(0xFFFFFFFFu, w0, 24);
  if (lane == 0) {
    reinterpret_cast<uint4*>(out_q4_u32 + static_cast<int64_t>(row) * (K >> 3))[blk] =
        make_uint4(w0, q1, q2, q3);
    out_s8[static_cast<int64_t>(row) * nblk + blk] = sc_u8;
  }
}

// Alignment-safe & tail-safe 4-byte scale preload (both ks=0 and ks=1 UE8M0 pairs for BK=128).
__device__ __forceinline__ uint32_t load_s4_safe(const uint8_t* row_ptr, int s_col0, int s_stride) {
  if (row_ptr == nullptr || s_col0 >= s_stride) return 0u;
  const bool full4 = (s_col0 + 3 < s_stride);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr + s_col0);
  if (full4 && ((addr & 3u) == 0u)) {
    return __ldg(reinterpret_cast<const uint32_t*>(row_ptr + s_col0));
  }
  const uint32_t lo =
      static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(row_ptr + s_col0)));
  const uint32_t hi =
      full4 ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(row_ptr + s_col0 + 2)))
            : 0u;
  return lo | (hi << 16);
}

// Fast vectorized 4-thread-per-block (8 BF16/thread) 32-point FWHT + MXFP4 quantizer.
// Exact bit-for-bit butterfly equivalence to fwht32_warp: 3 intra-thread stages (1,2,4) +
// 2 cross-thread stages (8,16 via sub4 shfl_xor_sync), full 128B coalesced loads/stores.
__device__ __forceinline__ void fwht32_sub4(float (&v)[8], int sub, uint32_t sub4_mask) {
  {
    float a0 = v[0] + v[1], b0 = v[0] - v[1]; v[0] = a0; v[1] = b0;
    float a1 = v[2] + v[3], b1 = v[2] - v[3]; v[2] = a1; v[3] = b1;
    float a2 = v[4] + v[5], b2 = v[4] - v[5]; v[4] = a2; v[5] = b2;
    float a3 = v[6] + v[7], b3 = v[6] - v[7]; v[6] = a3; v[7] = b3;
  }
  {
    float a0 = v[0] + v[2], b0 = v[0] - v[2]; v[0] = a0; v[2] = b0;
    float a1 = v[1] + v[3], b1 = v[1] - v[3]; v[1] = a1; v[3] = b1;
    float a2 = v[4] + v[6], b2 = v[4] - v[6]; v[4] = a2; v[6] = b2;
    float a3 = v[5] + v[7], b3 = v[5] - v[7]; v[5] = a3; v[7] = b3;
  }
  {
    float a0 = v[0] + v[4], b0 = v[0] - v[4]; v[0] = a0; v[4] = b0;
    float a1 = v[1] + v[5], b1 = v[1] - v[5]; v[1] = a1; v[5] = b1;
    float a2 = v[2] + v[6], b2 = v[2] - v[6]; v[2] = a2; v[6] = b2;
    float a3 = v[3] + v[7], b3 = v[3] - v[7]; v[3] = a3; v[7] = b3;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float p = __shfl_xor_sync(sub4_mask, v[i], 1, 4);
    v[i] = (sub & 1) ? (p - v[i]) : (v[i] + p);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float p = __shfl_xor_sync(sub4_mask, v[i], 2, 4);
    v[i] = (sub & 2) ? (p - v[i]) : (v[i] + p);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= 0.17677669529663688f;
}

__device__ __forceinline__ void quant_e2m1_sub4(const float (&v)[8], uint32_t sub4_mask,
                                                uint32_t& out_w_u32, uint8_t& out_sc_u8) {
  float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  am = fmaxf(am, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
  am = fmaxf(am, __shfl_xor_sync(sub4_mask, am, 1, 4));
  am = fmaxf(am, __shfl_xor_sync(sub4_mask, am, 2, 4));

  uint8_t sc_u8 = 127u;
  float inv_sc = 0.0f;
  if (am > 0.0f && isfinite(am)) {
    const uint32_t bits = __float_as_uint(am * (1.0f / 6.0f));
    int exp = static_cast<int>((bits + 0x007FFFFFu) >> 23);
    exp = max(1, min(254, exp));
    sc_u8 = static_cast<uint8_t>(exp);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
  }
  const uint32_t b0 = static_cast<uint32_t>(sm120_cvt_f32x2_e2m1x2(v[0] * inv_sc, v[1] * inv_sc));
  const uint32_t b1 = static_cast<uint32_t>(sm120_cvt_f32x2_e2m1x2(v[2] * inv_sc, v[3] * inv_sc));
  const uint32_t b2 = static_cast<uint32_t>(sm120_cvt_f32x2_e2m1x2(v[4] * inv_sc, v[5] * inv_sc));
  const uint32_t b3 = static_cast<uint32_t>(sm120_cvt_f32x2_e2m1x2(v[6] * inv_sc, v[7] * inv_sc));
  out_w_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  out_sc_u8 = sc_u8;
}

template <bool kEmitRaw, bool kEmitH32>
__global__ void __launch_bounds__(256)
k_quant_bf16_to_mxfp4_vec4(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                           uint32_t* __restrict__ out_raw_q4_u32,
                           uint8_t* __restrict__ out_raw_s8,
                           uint32_t* __restrict__ out_h32_q4_u32,
                           uint8_t* __restrict__ out_h32_s8, int R, int K) {
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int blk = static_cast<int>(blockIdx.x) * 64 + (tid >> 2);
  const int sub = tid & 3;
  const int nblk = K >> 5;
  if (row >= R || blk >= nblk) return;

  const uint32_t sub4_mask = 0xFu << (tid & 28);
  const uint4 xv = reinterpret_cast<const uint4*>(
      X + static_cast<int64_t>(row) * ldx)[static_cast<int64_t>(blk) * 4 + sub];
  float v[8];
  v[0] = bf16_lo_to_f32(xv.x);
  v[1] = bf16_hi_to_f32(xv.x);
  v[2] = bf16_lo_to_f32(xv.y);
  v[3] = bf16_hi_to_f32(xv.y);
  v[4] = bf16_lo_to_f32(xv.z);
  v[5] = bf16_hi_to_f32(xv.z);
  v[6] = bf16_lo_to_f32(xv.w);
  v[7] = bf16_hi_to_f32(xv.w);

  const int64_t q4_off = static_cast<int64_t>(row) * (K >> 3) + static_cast<int64_t>(blk) * 4 + sub;
  const int64_t s8_off = static_cast<int64_t>(row) * nblk + blk;

  if constexpr (kEmitRaw) {
    uint32_t w_raw = 0u;
    uint8_t sc_raw = 127u;
    quant_e2m1_sub4(v, sub4_mask, w_raw, sc_raw);
    out_raw_q4_u32[q4_off] = w_raw;
    if (sub == 0) out_raw_s8[s8_off] = sc_raw;
  }
  if constexpr (kEmitH32) {
    fwht32_sub4(v, sub, sub4_mask);
    uint32_t w_rot = 0u;
    uint8_t sc_rot = 127u;
    quant_e2m1_sub4(v, sub4_mask, w_rot, sc_rot);
    out_h32_q4_u32[q4_off] = w_rot;
    if (sub == 0) out_h32_s8[s8_off] = sc_rot;
  }
}

void launch_quant_bf16_to_mxfp4_h32(const __nv_bfloat16* X, int64_t ldx, uint32_t* out_q4_u32,
                                    uint8_t* out_s8, size_t R, int K, cudaStream_t cu_s) {
  const size_t nblk = static_cast<size_t>(K >> 5);
  const bool vec_ok =
      ((ldx & 7) == 0) && ((K & 31) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  constexpr size_t kMaxRowSlice = 65504;
  if (vec_ok) {
    const uint32_t gx = static_cast<uint32_t>((nblk + 63) / 64);
    for (size_t r0 = 0; r0 < R; r0 += kMaxRowSlice) {
      const size_t cr = std::min(kMaxRowSlice, R - r0);
      dim3 g(gx, static_cast<uint32_t>(cr));
      k_quant_bf16_to_mxfp4_vec4<false, true><<<g, 256, 0, cu_s>>>(
          X + static_cast<int64_t>(r0) * ldx, ldx, nullptr, nullptr,
          out_q4_u32 + r0 * static_cast<size_t>(K >> 3), out_s8 + r0 * nblk, static_cast<int>(cr),
          K);
    }
  } else {
    const uint32_t gx = static_cast<uint32_t>((nblk + 7) / 8);
    for (size_t r0 = 0; r0 < R; r0 += kMaxRowSlice) {
      const size_t cr = std::min(kMaxRowSlice, R - r0);
      dim3 g(gx, static_cast<uint32_t>(cr));
      k_quant_bf16_to_mxfp4_h32<<<g, 256, 0, cu_s>>>(
          X + static_cast<int64_t>(r0) * ldx, ldx, out_q4_u32 + r0 * static_cast<size_t>(K >> 3),
          out_s8 + r0 * nblk, static_cast<int>(cr), K);
    }
  }
}

// Native Blackwell SM120a/SM121a MXFP4xMXFP4 (E2M1 x E2M1, UE8M0 1x32) Prefill Dense GEMM:
//   Y[M, N] = X_q4[M, K] @ W_q4[N, K]^T (+ Y if kAccum).
// 8 warps (256 threads), BM=128 x BN=128 x BK=128 (2 MMA waves/barrier = 32 m16n8k64/warp/barrier),
// 3-stage cp.async.cg (48 KB dynamic SMEM + 0 B static -> 2 CTAs/SM on SM121a),
// 2-bit XOR-swizzled 16B SMEM (c ^ ((r >> 1) & 3)), preloaded ldmatrix_x4_b16 (W) & ldmatrix_x2_b16 (X),
// L2 CTA swizzle, zero SMEM bank conflicts, clean K % 128 == 64 tail zero-pad (e.g. K=576).
union Mxfp4GemmSmem {
  struct {
    uint8_t W[3][128][64];  // 24576 B (XOR-swizzled 16B chunks: c ^ ((r >> 1) & 3))
    uint8_t X[3][128][64];  // 24576 B
  } pipe;                   // 49152 B = 48 KB dynamic SMEM -> 2 CTAs/SM
  uint16_t out_bf16[128 * 128];
  float out_f32[32 * 128];
};

template <bool kOutF32, bool kAccum>
__global__ void __launch_bounds__(256, 2)
k_mxfp4_gemm_sm120(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Sw,
                   const uint8_t* __restrict__ X, const uint8_t* __restrict__ Sx,
                   void* __restrict__ Y, int64_t ldy, int M, int N, int K) {
  extern __shared__ __align__(128) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<Mxfp4GemmSmem*>(raw_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int wn = wid & 1;   // 0..1 -> 64 output cols each (4 x 16)
  const int wm = wid >> 1;  // 0..3 -> 32 token rows each (4 x 8)

  // L2-friendly CTA swizzle along M/N
  const int gx = static_cast<int>(gridDim.x);
  constexpr int kGroupM = 8;
  const int bid = static_cast<int>(blockIdx.y) * gx + static_cast<int>(blockIdx.x);
  const int tiles_in_grp = kGroupM * gx;
  const int grp_id = bid / tiles_in_grp;
  const int first_m = grp_id * kGroupM;
  const int rem_m = min(kGroupM, static_cast<int>(gridDim.y) - first_m);
  const int in_grp = bid % tiles_in_grp;
  const int bm = first_m + (in_grp % rem_m);
  const int bn = in_grp / rem_m;

  const int m0 = bm * 128;
  const int n0 = bn * 128;
  const int nb32 = K >> 5;
  const int nb128 = (K + 127) >> 7;
  const int64_t row_bytes = K >> 1;

  // 256 threads load 128 rows x 4 16B chunks (= 64B = 128 E2M1 elems) -> 2 rows/thread
  const int ld_r = tid >> 2;  // 0..63
  const int ld_c = tid & 3;   // 0..3
  const int swz_c0 = ld_c ^ ((ld_r >> 1) & 3);
  const int swz_c1 = ld_c ^ (((ld_r + 64) >> 1) & 3);
  const uint8_t* w_ptr0 =
      (n0 + ld_r < N) ? (W + static_cast<int64_t>(n0 + ld_r) * row_bytes + ld_c * 16) : nullptr;
  const uint8_t* w_ptr1 =
      (n0 + ld_r + 64 < N) ? (W + static_cast<int64_t>(n0 + ld_r + 64) * row_bytes + ld_c * 16)
                           : nullptr;
  const uint8_t* x_ptr0 =
      (m0 + ld_r < M) ? (X + static_cast<int64_t>(m0 + ld_r) * row_bytes + ld_c * 16) : nullptr;
  const uint8_t* x_ptr1 =
      (m0 + ld_r + 64 < M) ? (X + static_cast<int64_t>(m0 + ld_r + 64) * row_bytes + ld_c * 16)
                           : nullptr;

  auto issue_cp = [&](int b128, int st) {
    const int b_off = b128 * 64;
    const bool in_k = (b128 * 128 + ld_c * 32 < K);
    if (w_ptr0 != nullptr && in_k) {
      cp_async16_cg(&smem.pipe.W[st][ld_r][swz_c0 * 16], w_ptr0 + b_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.W[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (w_ptr1 != nullptr && in_k) {
      cp_async16_cg(&smem.pipe.W[st][ld_r + 64][swz_c1 * 16], w_ptr1 + b_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.W[st][ld_r + 64][swz_c1 * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (x_ptr0 != nullptr && in_k) {
      cp_async16_cg(&smem.pipe.X[st][ld_r][swz_c0 * 16], x_ptr0 + b_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.X[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (x_ptr1 != nullptr && in_k) {
      cp_async16_cg(&smem.pipe.X[st][ld_r + 64][swz_c1 * 16], x_ptr1 + b_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.X[st][ld_r + 64][swz_c1 * 16]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit_grp();
  };

  // Bank-conflict-free 2-bit XOR ldmatrix lane mappings (identical to k_mxfp8_32x32_gemm_sm120)
  const int a_rmod = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_cmod = (lane >> 4) & 1;
  const int b_rmod = lane & 7;
  const int b_cmod = (lane >> 3) & 1;

  // Precompute per-lane scale row pointers (t4<=1 for Sw, t4==0 for Sx; nb32 is always even -> 2B aligned)
  const uint8_t* sw_row_ptr[4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int gn = n0 + wn * 64 + ni * 16 + gid + (t4 == 1 ? 8 : 0);
    sw_row_ptr[ni] = (t4 <= 1 && gn < N) ? (Sw + static_cast<int64_t>(gn) * nb32) : nullptr;
  }
  const uint8_t* sx_row_ptr[4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int gm = m0 + wm * 32 + mi * 8 + gid;
    sx_row_ptr[mi] = (t4 == 0 && gm < M) ? (Sx + static_cast<int64_t>(gm) * nb32) : nullptr;
  }

  float acc[4][4][4] = {};
  issue_cp(0, 0);
  if (nb128 > 1) issue_cp(1, 1);

  for (int b128 = 0; b128 < nb128; ++b128) {
    const int cur = b128 % 3;
    if (b128 + 1 < nb128) {
      cp_async_wait_grp<1>();
    } else {
      cp_async_wait_grp<0>();
    }
    __syncthreads();

    if (b128 + 2 < nb128) {
      issue_cp(b128 + 2, (b128 + 2) % 3);
    }

    const int s_col0 = b128 * 4;
    uint32_t sa_p[4], sb_p[4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) sa_p[ni] = load_s4_safe(sw_row_ptr[ni], s_col0, nb32);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) sb_p[mi] = load_s4_safe(sx_row_ptr[mi], s_col0, nb32);

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int s_col = s_col0 + ks * 2;
      if (ks == 1 && s_col >= nb32) break;

      uint32_t b0[4], b1[4], sb[4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int mr = wm * 32 + mi * 8 + b_rmod;
        const int swz = (ks * 2 + b_cmod) ^ ((mr >> 1) & 3);
        ldmatrix_x2_b16(b0[mi], b1[mi], &smem.pipe.X[cur][mr][swz * 16]);
        sb[mi] = (ks == 0) ? (sb_p[mi] & 0xFFFFu) : (sb_p[mi] >> 16);
      }
      uint32_t a0[4], a1[4], a2[4], a3[4], sa[4];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int nr = wn * 64 + ni * 16 + a_rmod;
        const int swz = (ks * 2 + a_cmod) ^ ((nr >> 1) & 3);
        ldmatrix_x4_b16(a0[ni], a1[ni], a2[ni], a3[ni], &smem.pipe.W[cur][nr][swz * 16]);
        sa[ni] = (ks == 0) ? (sa_p[ni] & 0xFFFFu) : (sa_p[ni] >> 16);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          sm120_mma_mxf4_2x_16864(acc[ni][mi], a0[ni], a1[ni], a2[ni], a3[ni], b0[mi], b1[mi],
                                  sa[ni], sb[mi]);
        }
      }
    }
  }
  __syncthreads();

  if constexpr (!kOutF32 && !kAccum) {
    uint16_t* sOut = smem.out_bf16;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int nr0 = wn * 64 + ni * 16 + gid;
      const int nr1 = nr0 + 8;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int mr0 = wm * 32 + mi * 8 + 2 * t4;
        const int mr1 = mr0 + 1;
        sOut[mr0 * 128 + nr0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][0]));
        sOut[mr1 * 128 + nr0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][1]));
        sOut[mr0 * 128 + nr1] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][2]));
        sOut[mr1 * 128 + nr1] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][3]));
      }
    }
    __syncthreads();
    auto* Yb = reinterpret_cast<__nv_bfloat16*>(Y);
    const bool fast_vec = ((ldy & 7) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0) &&
                          (n0 + 128 <= N);
    const int sr = tid >> 4;
    const int sc4 = tid & 15;
    if (fast_vec) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = sr + i * 16;
        if (m0 + r < M) {
          reinterpret_cast<uint4*>(Yb + static_cast<int64_t>(m0 + r) * ldy)[(n0 >> 3) + sc4] =
              reinterpret_cast<const uint4*>(sOut + r * 128)[sc4];
        }
      }
    } else {
      const int c0 = sc4 * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = sr + i * 16;
        if (m0 + r < M) {
          uint16_t* dst = reinterpret_cast<uint16_t*>(Yb + static_cast<int64_t>(m0 + r) * ldy);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            if (n0 + c0 + k < N) dst[n0 + c0 + k] = sOut[r * 128 + c0 + k];
          }
        }
      }
    }
  } else if constexpr (!kOutF32 && kAccum) {
    auto* Yb = reinterpret_cast<__nv_bfloat16*>(Y);
    float* sOutF = smem.out_f32;
    const int sr = tid >> 4;   // 0..15 (16 rows at a time, 2 passes per 32-row wg)
    const int sc8 = tid & 15;  // 0..15 (16 x 8 BF16s = 128 cols)
    const bool fast_vec = ((ldy & 7) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0) &&
                          (n0 + 128 <= N);
    auto pack2 = [](float a, float b) -> uint32_t {
      const __nv_bfloat162_raw raw = __nv_bfloat162_raw(__floats2bfloat162_rn(a, b));
      return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
    };
    for (int wg = 0; wg < 4; ++wg) {
      if (wm == wg) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int nr0 = wn * 64 + ni * 16 + gid;
          const int nr1 = nr0 + 8;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int mr0 = mi * 8 + 2 * t4;
            const int mr1 = mr0 + 1;
            sOutF[mr0 * 128 + nr0] = acc[ni][mi][0];
            sOutF[mr1 * 128 + nr0] = acc[ni][mi][1];
            sOutF[mr0 * 128 + nr1] = acc[ni][mi][2];
            sOutF[mr1 * 128 + nr1] = acc[ni][mi][3];
          }
        }
      }
      __syncthreads();
      const int m_base = m0 + wg * 32;
      if (fast_vec) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = sr + i * 16;
          if (m_base + r < M) {
            const float* src_f = sOutF + r * 128 + sc8 * 8;
            uint4* dst =
                reinterpret_cast<uint4*>(Yb + static_cast<int64_t>(m_base + r) * ldy) +
                (n0 >> 3) + sc8;
            const uint4 prev = *dst;
            *dst = make_uint4(
                pack2(bf16_lo_to_f32(prev.x) + src_f[0], bf16_hi_to_f32(prev.x) + src_f[1]),
                pack2(bf16_lo_to_f32(prev.y) + src_f[2], bf16_hi_to_f32(prev.y) + src_f[3]),
                pack2(bf16_lo_to_f32(prev.z) + src_f[4], bf16_hi_to_f32(prev.z) + src_f[5]),
                pack2(bf16_lo_to_f32(prev.w) + src_f[6], bf16_hi_to_f32(prev.w) + src_f[7]));
          }
        }
      } else {
        const int c0 = sc8 * 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = sr + i * 16;
          if (m_base + r < M) {
            __nv_bfloat16* dst = Yb + static_cast<int64_t>(m_base + r) * ldy;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              if (n0 + c0 + k < N) {
                dst[n0 + c0 + k] = __float2bfloat16_rn(__bfloat162float(dst[n0 + c0 + k]) +
                                                       sOutF[r * 128 + c0 + k]);
              }
            }
          }
        }
      }
      if (wg + 1 < 4) __syncthreads();
    }
  } else {
    auto* Yf = reinterpret_cast<float*>(Y);
    float* sOutF = smem.out_f32;
    const int sr = tid >> 5;   // 0..7
    const int sc4 = tid & 31;  // 0..31 (32 float4 = 128 floats)
    const bool fast_vec = ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0) &&
                          (n0 + 128 <= N);
    for (int wg = 0; wg < 4; ++wg) {
      if (wm == wg) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int nr0 = wn * 64 + ni * 16 + gid;
          const int nr1 = nr0 + 8;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int mr0 = mi * 8 + 2 * t4;
            const int mr1 = mr0 + 1;
            sOutF[mr0 * 128 + nr0] = acc[ni][mi][0];
            sOutF[mr1 * 128 + nr0] = acc[ni][mi][1];
            sOutF[mr0 * 128 + nr1] = acc[ni][mi][2];
            sOutF[mr1 * 128 + nr1] = acc[ni][mi][3];
          }
        }
      }
      __syncthreads();
      const int m_base = m0 + wg * 32;
      if (fast_vec) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = sr + i * 8;
          if (m_base + r < M) {
            float4 v = reinterpret_cast<const float4*>(sOutF + r * 128)[sc4];
            float4* dst =
                reinterpret_cast<float4*>(Yf + static_cast<int64_t>(m_base + r) * ldy) +
                (n0 >> 2) + sc4;
            if constexpr (kAccum) {
              float4 prev = *dst;
              v.x += prev.x;
              v.y += prev.y;
              v.z += prev.z;
              v.w += prev.w;
            }
            *dst = v;
          }
        }
      } else {
        const int c0 = sc4 * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = sr + i * 8;
          if (m_base + r < M) {
            float* dst = Yf + static_cast<int64_t>(m_base + r) * ldy;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              if (n0 + c0 + k < N) {
                if constexpr (kAccum)
                  dst[n0 + c0 + k] += sOutF[r * 128 + c0 + k];
                else
                  dst[n0 + c0 + k] = sOutF[r * 128 + c0 + k];
              }
            }
          }
        }
      }
      if (wg + 1 < 4) __syncthreads();
    }
  }
}

// Native Blackwell SM120a/SM121a MXFP8 (E4M3 x E4M3, 32x32 W UE8M0, 1x32 X UE8M0) GEMM:
//   Y[M, N] = X_q8[M, K] @ W_fp8[N, K]^T (+ Y if kAccum).
// 8 warps (256 threads), BM=128 x BN=128 x BK=64, 3-stage cp.async (48 KB dyn smem -> 2 CTAs/SM on SM121a) + ldmatrix!
union Mxfp8GemmSmem {
  struct {
    uint8_t W[3][128][64];
    uint8_t X[3][128][64];
  } pipe;
  uint16_t out_bf16[128 * 128];
  float out_f32[32 * 128];
};

template <bool kOutF32, bool kAccum>
__global__ void __launch_bounds__(256, 2)
k_mxfp8_32x32_gemm_sm120(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Sw,
                         const uint8_t* __restrict__ X, const uint8_t* __restrict__ Sx,
                         void* __restrict__ Y, int64_t ldy, int M, int N, int K) {
  extern __shared__ __align__(128) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<Mxfp8GemmSmem*>(raw_smem);
  __shared__ uint8_t sSw[3][4][2];
  __shared__ uint8_t sSx[3][128][2];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int wn = wid & 1;
  const int wm = wid >> 1;

  // L2-friendly CTA swizzle along M/N
  const int gx = static_cast<int>(gridDim.x);
  constexpr int kGroupM = 8;
  const int bid = static_cast<int>(blockIdx.y) * gx + static_cast<int>(blockIdx.x);
  const int tiles_in_grp = kGroupM * gx;
  const int grp_id = bid / tiles_in_grp;
  const int first_m = grp_id * kGroupM;
  const int rem_m = min(kGroupM, static_cast<int>(gridDim.y) - first_m);
  const int in_grp = bid % tiles_in_grp;
  const int bm = first_m + (in_grp % rem_m);
  const int bn = in_grp / rem_m;

  const int m0 = bm * 128;
  const int n0 = bn * 128;
  const int nb32 = K >> 5;
  const int nb64 = K >> 6;

  const int ld_r = tid >> 2;
  const int ld_c = tid & 3;
  const int swz_c0 = ld_c ^ ((ld_r >> 1) & 3);
  const int swz_c1 = ld_c ^ (((ld_r + 64) >> 1) & 3);
  const uint8_t* w_ptr0 =
      (n0 + ld_r < N) ? (W + static_cast<size_t>(n0 + ld_r) * K + ld_c * 16) : nullptr;
  const uint8_t* w_ptr1 =
      (n0 + ld_r + 64 < N) ? (W + static_cast<size_t>(n0 + ld_r + 64) * K + ld_c * 16) : nullptr;
  const uint8_t* x_ptr0 =
      (m0 + ld_r < M) ? (X + static_cast<size_t>(m0 + ld_r) * K + ld_c * 16) : nullptr;
  const uint8_t* x_ptr1 =
      (m0 + ld_r + 64 < M) ? (X + static_cast<size_t>(m0 + ld_r + 64) * K + ld_c * 16) : nullptr;

  const int sw_nb = tid >> 1;
  const int sw_ks = tid & 1;
  const int gnb = (n0 >> 5) + sw_nb;
  const uint8_t* sw_ptr =
      (tid < 8 && gnb * 32 < N) ? (Sw + static_cast<size_t>(gnb) * nb32 + sw_ks) : nullptr;

  const int sx_mr = tid >> 1;
  const int sx_ks = tid & 1;
  const uint8_t* sx_ptr =
      (m0 + sx_mr < M) ? (Sx + static_cast<size_t>(m0 + sx_mr) * nb32 + sx_ks) : nullptr;

  auto issue_cp = [&](int b64, int st) {
    const int k_off = b64 * 64;
    if (w_ptr0 != nullptr) {
      cp_async16_cg(&smem.pipe.W[st][ld_r][swz_c0 * 16], w_ptr0 + k_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.W[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (w_ptr1 != nullptr) {
      cp_async16_cg(&smem.pipe.W[st][ld_r + 64][swz_c1 * 16], w_ptr1 + k_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.W[st][ld_r + 64][swz_c1 * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (x_ptr0 != nullptr) {
      cp_async16_cg(&smem.pipe.X[st][ld_r][swz_c0 * 16], x_ptr0 + k_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.X[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (x_ptr1 != nullptr) {
      cp_async16_cg(&smem.pipe.X[st][ld_r + 64][swz_c1 * 16], x_ptr1 + k_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.X[st][ld_r + 64][swz_c1 * 16]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit_grp();
  };

  auto load_sw = [&](int b64) -> uint8_t {
    return (sw_ptr != nullptr) ? __ldg(sw_ptr + b64 * 2) : 127u;
  };
  auto load_sx = [&](int b64) -> uint8_t {
    return (sx_ptr != nullptr) ? __ldg(sx_ptr + b64 * 2) : 127u;
  };
  auto store_scales = [&](int st, uint8_t v_sw, uint8_t v_sx) {
    if (tid < 8) sSw[st][sw_nb][sw_ks] = v_sw;
    sSx[st][sx_mr][sx_ks] = v_sx;
  };

  const int a_rmod = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_cmod = (lane >> 4) & 1;
  const int b_rmod = lane & 7;
  const int b_cmod = (lane >> 3) & 1;

  float acc[4][4][4] = {};
  issue_cp(0, 0);
  uint8_t p_sw0 = load_sw(0);
  uint8_t p_sx0 = load_sx(0);
  uint8_t p_sw1 = 127u, p_sx1 = 127u;
  if (nb64 > 1) {
    issue_cp(1, 1);
    p_sw1 = load_sw(1);
    p_sx1 = load_sx(1);
  }
  store_scales(0, p_sw0, p_sx0);
  if (nb64 > 1) store_scales(1, p_sw1, p_sx1);

  for (int b64 = 0; b64 < nb64; ++b64) {
    const int cur = b64 % 3;
    if (b64 + 1 < nb64) {
      cp_async_wait_grp<1>();
    } else {
      cp_async_wait_grp<0>();
    }
    __syncthreads();

    const bool has_next2 = (b64 + 2 < nb64);
    const int nxt2 = (b64 + 2) % 3;
    uint8_t reg_sw = 127u, reg_sx = 127u;
    if (has_next2) {
      issue_cp(b64 + 2, nxt2);
      reg_sw = load_sw(b64 + 2);
      reg_sx = load_sx(b64 + 2);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t b0[4], b1[4], sb[4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int mr = wm * 32 + mi * 8 + b_rmod;
        const int swz = (ks * 2 + b_cmod) ^ ((mr >> 1) & 3);
        ldmatrix_x2_b16(b0[mi], b1[mi], &smem.pipe.X[cur][mr][swz * 16]);
        sb[mi] = (t4 == 0) ? static_cast<uint32_t>(sSx[cur][wm * 32 + mi * 8 + gid][ks]) : 0u;
      }
      const uint32_t sa0 = (t4 <= 1) ? static_cast<uint32_t>(sSw[cur][wn * 2 + 0][ks]) : 0u;
      const uint32_t sa1 = (t4 <= 1) ? static_cast<uint32_t>(sSw[cur][wn * 2 + 1][ks]) : 0u;
      uint32_t a0[4], a1[4], a2[4], a3[4];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int nr = wn * 64 + ni * 16 + a_rmod;
        const int swz = (ks * 2 + a_cmod) ^ ((nr >> 1) & 3);
        ldmatrix_x4_b16(a0[ni], a1[ni], a2[ni], a3[ni], &smem.pipe.W[cur][nr][swz * 16]);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const uint32_t sa = (ni < 2) ? sa0 : sa1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          sm120_mma_mxf8_1x_16832(acc[ni][mi], a0[ni], a1[ni], a2[ni], a3[ni], b0[mi], b1[mi], sa,
                                  sb[mi]);
        }
      }
    }

    if (has_next2) {
      store_scales(nxt2, reg_sw, reg_sx);
    }
  }
  __syncthreads();

  if constexpr (!kOutF32 && !kAccum) {
    uint16_t* sOut = smem.out_bf16;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int nr0 = wn * 64 + ni * 16 + gid;
      const int nr1 = nr0 + 8;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int mr0 = wm * 32 + mi * 8 + 2 * t4;
        const int mr1 = mr0 + 1;
        sOut[mr0 * 128 + nr0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][0]));
        sOut[mr1 * 128 + nr0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][1]));
        sOut[mr0 * 128 + nr1] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][2]));
        sOut[mr1 * 128 + nr1] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][3]));
      }
    }
    __syncthreads();
    auto* Yb = reinterpret_cast<__nv_bfloat16*>(Y);
    const bool fast_vec = ((ldy & 7) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0) &&
                          (n0 + 128 <= N);
    const int sr = tid >> 4;
    const int sc4 = tid & 15;
    if (fast_vec) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = sr + i * 16;
        if (m0 + r < M) {
          reinterpret_cast<uint4*>(Yb + static_cast<int64_t>(m0 + r) * ldy)[(n0 >> 3) + sc4] =
              reinterpret_cast<const uint4*>(sOut + r * 128)[sc4];
        }
      }
    } else {
      const int c0 = sc4 * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = sr + i * 16;
        if (m0 + r < M) {
          uint16_t* dst = reinterpret_cast<uint16_t*>(Yb + static_cast<int64_t>(m0 + r) * ldy);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            if (n0 + c0 + k < N) dst[n0 + c0 + k] = sOut[r * 128 + c0 + k];
          }
        }
      }
    }
  } else if constexpr (!kOutF32 && kAccum) {
    auto* Yb = reinterpret_cast<__nv_bfloat16*>(Y);
    float* sOutF = smem.out_f32;
    const int sr = tid >> 4;   // 0..15 (16 rows at a time, 2 passes per 32-row wg)
    const int sc8 = tid & 15;  // 0..15 (16 x 8 BF16s = 128 cols)
    const bool fast_vec = ((ldy & 7) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0) &&
                          (n0 + 128 <= N);
    auto pack2 = [](float a, float b) -> uint32_t {
      const __nv_bfloat162_raw raw = __nv_bfloat162_raw(__floats2bfloat162_rn(a, b));
      return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
    };
    for (int wg = 0; wg < 4; ++wg) {
      if (wm == wg) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int nr0 = wn * 64 + ni * 16 + gid;
          const int nr1 = nr0 + 8;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int mr0 = mi * 8 + 2 * t4;
            const int mr1 = mr0 + 1;
            sOutF[mr0 * 128 + nr0] = acc[ni][mi][0];
            sOutF[mr1 * 128 + nr0] = acc[ni][mi][1];
            sOutF[mr0 * 128 + nr1] = acc[ni][mi][2];
            sOutF[mr1 * 128 + nr1] = acc[ni][mi][3];
          }
        }
      }
      __syncthreads();
      const int m_base = m0 + wg * 32;
      if (fast_vec) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = sr + i * 16;
          if (m_base + r < M) {
            const float* src_f = sOutF + r * 128 + sc8 * 8;
            uint4* dst =
                reinterpret_cast<uint4*>(Yb + static_cast<int64_t>(m_base + r) * ldy) +
                (n0 >> 3) + sc8;
            const uint4 prev = *dst;
            *dst = make_uint4(
                pack2(bf16_lo_to_f32(prev.x) + src_f[0], bf16_hi_to_f32(prev.x) + src_f[1]),
                pack2(bf16_lo_to_f32(prev.y) + src_f[2], bf16_hi_to_f32(prev.y) + src_f[3]),
                pack2(bf16_lo_to_f32(prev.z) + src_f[4], bf16_hi_to_f32(prev.z) + src_f[5]),
                pack2(bf16_lo_to_f32(prev.w) + src_f[6], bf16_hi_to_f32(prev.w) + src_f[7]));
          }
        }
      } else {
        const int c0 = sc8 * 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = sr + i * 16;
          if (m_base + r < M) {
            __nv_bfloat16* dst = Yb + static_cast<int64_t>(m_base + r) * ldy;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              if (n0 + c0 + k < N) {
                dst[n0 + c0 + k] = __float2bfloat16_rn(__bfloat162float(dst[n0 + c0 + k]) +
                                                       sOutF[r * 128 + c0 + k]);
              }
            }
          }
        }
      }
      if (wg + 1 < 4) __syncthreads();
    }
  } else {
    auto* Yf = reinterpret_cast<float*>(Y);
    float* sOutF = smem.out_f32;
    const int sr = tid >> 5;   // 0..7
    const int sc4 = tid & 31;  // 0..31 (32 float4 = 128 floats)
    const bool fast_vec = ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0) &&
                          (n0 + 128 <= N);
    for (int wg = 0; wg < 4; ++wg) {
      if (wm == wg) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int nr0 = wn * 64 + ni * 16 + gid;
          const int nr1 = nr0 + 8;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int mr0 = mi * 8 + 2 * t4;
            const int mr1 = mr0 + 1;
            sOutF[mr0 * 128 + nr0] = acc[ni][mi][0];
            sOutF[mr1 * 128 + nr0] = acc[ni][mi][1];
            sOutF[mr0 * 128 + nr1] = acc[ni][mi][2];
            sOutF[mr1 * 128 + nr1] = acc[ni][mi][3];
          }
        }
      }
      __syncthreads();
      const int m_base = m0 + wg * 32;
      if (fast_vec) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = sr + i * 8;
          if (m_base + r < M) {
            float4 v = reinterpret_cast<const float4*>(sOutF + r * 128)[sc4];
            float4* dst =
                reinterpret_cast<float4*>(Yf + static_cast<int64_t>(m_base + r) * ldy) +
                (n0 >> 2) + sc4;
            if constexpr (kAccum) {
              float4 prev = *dst;
              v.x += prev.x; v.y += prev.y; v.z += prev.z; v.w += prev.w;
            }
            *dst = v;
          }
        }
      } else {
        const int c0 = sc4 * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = sr + i * 8;
          if (m_base + r < M) {
            float* dst = Yf + static_cast<int64_t>(m_base + r) * ldy;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              if (n0 + c0 + k < N) {
                if constexpr (kAccum) dst[n0 + c0 + k] += sOutF[r * 128 + c0 + k];
                else dst[n0 + c0 + k] = sOutF[r * 128 + c0 + k];
              }
            }
          }
        }
      }
      __syncthreads();
    }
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
      const uint4 wv = __ldg(w4 + i);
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

  for (int r = tid; r < R; r += 256) {
    const int32_t* prow = pick + static_cast<int64_t>(r) * slots;
    for (int s = 0; s < top_k; ++s) {
      const int e = prow[s];
      if (e >= 0 && e < n_routed) {
        atomicAdd(&s_cnt[e], 1);
      }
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

  for (int r = tid; r < R; r += 256) {
    const int32_t* prow = pick + static_cast<int64_t>(r) * slots;
    const int32_t pair_base = r * top_k;
    for (int s = 0; s < top_k; ++s) {
      const int e = prow[s];
      if (e >= 0 && e < n_routed) {
        const int pos = atomicAdd(&s_run[e], 1);
        sorted_pair[pos] = pair_base + s;
      }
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
  if (lane < nb) {
    uint8_t s1_cur = ld_global_cs_u8(s1_b + lane);
    uint8_t s3_cur = ld_global_cs_u8(s3_b + lane);
    uint4 pk1_cur = ld_global_nc_na_u4(w1_16 + lane);
    uint4 pk3_cur = ld_global_nc_na_u4(w3_16 + lane);
    for (int b = lane; b < nb; b += 32) {
      const int b_next = b + 32;
      uint8_t s1_nxt = 0u, s3_nxt = 0u;
      uint4 pk1_nxt{}, pk3_nxt{};
      if (b_next < nb) {
        s1_nxt = ld_global_cs_u8(s1_b + b_next);
        s3_nxt = ld_global_cs_u8(s3_b + b_next);
        pk1_nxt = ld_global_nc_na_u4(w1_16 + b_next);
        pk3_nxt = ld_global_nc_na_u4(w3_16 + b_next);
      }
      const float sc1 = ue8m0_to_f32(s1_cur);
      const float sc3 = ue8m0_to_f32(s3_cur);
      const uint32_t w1w[4] = {pk1_cur.x, pk1_cur.y, pk1_cur.z, pk1_cur.w};
      const uint32_t w3w[4] = {pk3_cur.x, pk3_cur.y, pk3_cur.z, pk3_cur.w};
      s1_cur = s1_nxt;
      s3_cur = s3_nxt;
      pk1_cur = pk1_nxt;
      pk3_cur = pk3_nxt;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    if (x_vec16) {
      __half2 bg2 = __float2half2_rn(0.0f);
      __half2 bu2 = __float2half2_rn(0.0f);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 xv = x8[b * 4 + q];
        const __half2 xh0 = __float22half2_rn(make_float2(bf16_lo_to_f32(xv.x), bf16_hi_to_f32(xv.x)));
        const __half2 xh1 = __float22half2_rn(make_float2(bf16_lo_to_f32(xv.y), bf16_hi_to_f32(xv.y)));
        const __half2 xh2 = __float22half2_rn(make_float2(bf16_lo_to_f32(xv.z), bf16_hi_to_f32(xv.z)));
        const __half2 xh3 = __float22half2_rn(make_float2(bf16_lo_to_f32(xv.w), bf16_hi_to_f32(xv.w)));
        const uint32_t p1 = w1w[q], p3 = w3w[q];
        bg2 = __hfma2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p1 & 0xFFu), __NV_E2M1)), xh0, bg2);
        bg2 = __hfma2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p1 >> 8) & 0xFFu), __NV_E2M1)), xh1, bg2);
        bg2 = __hfma2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p1 >> 16) & 0xFFu), __NV_E2M1)), xh2, bg2);
        bg2 = __hfma2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p1 >> 24) & 0xFFu), __NV_E2M1)), xh3, bg2);
        bu2 = __hfma2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p3 & 0xFFu), __NV_E2M1)), xh0, bu2);
        bu2 = __hfma2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p3 >> 8) & 0xFFu), __NV_E2M1)), xh1, bu2);
        bu2 = __hfma2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p3 >> 16) & 0xFFu), __NV_E2M1)), xh2, bu2);
        bu2 = __hfma2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p3 >> 24) & 0xFFu), __NV_E2M1)), xh3, bu2);
      }
      const float2 fg = __half22float2(bg2);
      const float2 fu = __half22float2(bu2);
      g = fmaf(fg.x + fg.y, sc1, g);
      u = fmaf(fu.x + fu.y, sc3, u);
      continue;
    }
#endif
    float w1f[8], w3f[8];
    float bg = 0.0f, bu = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8_unscaled(w1w[q], w1f);
      unpack_e2m1x8_unscaled(w3w[q], w3f);
      if (x_vec16) {
        const uint4 xv = x8[b * 4 + q];
        const float x0 = bf16_lo_to_f32(xv.x);
        const float x1 = bf16_hi_to_f32(xv.x);
        const float x2 = bf16_lo_to_f32(xv.y);
        const float x3 = bf16_hi_to_f32(xv.y);
        const float x4 = bf16_lo_to_f32(xv.z);
        const float x5 = bf16_hi_to_f32(xv.z);
        const float x6 = bf16_lo_to_f32(xv.w);
        const float x7 = bf16_hi_to_f32(xv.w);
        bg = fmaf(w1f[0], x0, fmaf(w1f[1], x1, fmaf(w1f[2], x2, fmaf(w1f[3], x3,
             fmaf(w1f[4], x4, fmaf(w1f[5], x5, fmaf(w1f[6], x6, fmaf(w1f[7], x7, bg))))))));
        bu = fmaf(w3f[0], x0, fmaf(w3f[1], x1, fmaf(w3f[2], x2, fmaf(w3f[3], x3,
             fmaf(w3f[4], x4, fmaf(w3f[5], x5, fmaf(w3f[6], x6, fmaf(w3f[7], x7, bu))))))));
      } else {
        const __nv_bfloat16* xp = xrow + b * 32 + q * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float xf = __bfloat162float(xp[k]);
          bg = fmaf(w1f[k], xf, bg);
          bu = fmaf(w3f[k], xf, bu);
        }
      }
    }
    g = fmaf(bg, sc1, g);
    u = fmaf(bu, sc3, u);
    }
  }
  g = warp_sum(g);
  u = warp_sum(u);
  if (lane == 0) {
    const float val = swiglu_f32(g, u, swiglu_limit) * wts[r * slots + s];
    act_out[static_cast<int64_t>(rs) * width + j] = __float2bfloat16_rn(val);
  }
}

template <int kSubW>
__global__ void __launch_bounds__(128)
k_mxfp4_moe_w2_accum_sub(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                         const __nv_bfloat16* __restrict__ act_in,
                         const int32_t* __restrict__ pick,
                         float* __restrict__ out_f32,
                         int R, int slots, int top_k, int n_routed, int width, int hidden) {
  constexpr int kRowsPerBlk = 128 / kSubW;
  const int tid = static_cast<int>(threadIdx.x);
  const int row_in_blk = tid / kSubW;
  const int sub = tid & (kSubW - 1);
  const int h = static_cast<int>(blockIdx.x) * kRowsPerBlk + row_in_blk;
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
  if (sub < nb) {
    uint8_t s2_cur = ld_global_cs_u8(s2_b + sub);
    uint4 pk2_cur = ld_global_nc_na_u4(w2_16 + sub);
    for (int b = sub; b < nb; b += kSubW) {
      const int b_next = b + kSubW;
      uint8_t s2_nxt = 0u;
      uint4 pk2_nxt{};
      if (b_next < nb) {
        s2_nxt = ld_global_cs_u8(s2_b + b_next);
        pk2_nxt = ld_global_nc_na_u4(w2_16 + b_next);
      }
      const float sc2 = ue8m0_to_f32(s2_cur);
      const uint32_t w2w[4] = {pk2_cur.x, pk2_cur.y, pk2_cur.z, pk2_cur.w};
      s2_cur = s2_nxt;
      pk2_cur = pk2_nxt;
    float w2f[8];
    float ba = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8_unscaled(w2w[q], w2f);
      if (a_vec16) {
        ba = dot_bf16x8_f32(a8[b * 4 + q], w2f, ba);
      } else {
        const __nv_bfloat16* ap = arow + b * 32 + q * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) ba = fmaf(w2f[k], __bfloat162float(ap[k]), ba);
      }
    }
    acc = fmaf(ba, sc2, acc);
    }
  }
  const float val = (kSubW == 4) ? sub_sum_4(acc)
                                 : ((kSubW == 8) ? sub_sum_8(acc) : warp_sum(acc));
  if (sub == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float* dst = &out_f32[static_cast<int64_t>(r) * hidden + h];
    asm volatile("red.global.add.f32 [%0], %1;" : : "l"(dst), "f"(val) : "memory");
#else
    atomicAdd(&out_f32[static_cast<int64_t>(r) * hidden + h], val);
#endif
  }
}

// Register-specialized inner loop for grouped MXFP4 decode W1+W3+SwiGLU (zero local-mem spills).
__global__ void __launch_bounds__(256)
k_bf16_to_f16_rows(const __nv_bfloat16* __restrict__ X, int64_t ldx, __half* __restrict__ Y,
                   int R, int K) {
  const int r = static_cast<int>(blockIdx.y);
  const int c8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int k8 = K >> 3;
  if (r >= R || c8 >= k8) return;
  const uint4 xv = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(r) * ldx)[c8];
  auto cvt2 = [](uint32_t u) -> uint32_t {
    const float a = fmaxf(-65504.0f, fminf(65504.0f, bf16_lo_to_f32(u)));
    const float b = fmaxf(-65504.0f, fminf(65504.0f, bf16_hi_to_f32(u)));
    const __half2 h = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h);
  };
  reinterpret_cast<uint4*>(Y + static_cast<int64_t>(r) * K)[c8] =
      make_uint4(cvt2(xv.x), cvt2(xv.y), cvt2(xv.z), cvt2(xv.w));
}

template <int kC, bool kIoF16 = false>
__device__ __forceinline__ void decode_w13_body(
    const uint4* __restrict__ w1_16, const uint4* __restrict__ w3_16,
    const uint8_t* __restrict__ s1_b, const uint8_t* __restrict__ s3_b,
    const void* __restrict__ X_raw, int64_t x_stride, bool x_vec16,
    const int32_t* s_r, const int32_t* s_rs, const float* s_wt,
    void* __restrict__ act_out_raw, int count, int nb, int width, int j,
    float swiglu_limit, int lane) {
  using InT = typename std::conditional<kIoF16, __half, __nv_bfloat16>::type;
  const InT* X = reinterpret_cast<const InT*>(X_raw);
  const InT* xptrs[kC];
#pragma unroll
  for (int m = 0; m < kC; ++m) {
    xptrs[m] = (m < count) ? (X + static_cast<int64_t>(s_r[m]) * x_stride) : X;
  }

  float g_acc[kC];
  float u_acc[kC];
#pragma unroll
  for (int m = 0; m < kC; ++m) {
    g_acc[m] = 0.0f;
    u_acc[m] = 0.0f;
  }

  if (lane < nb) {
    uint8_t s1_cur = ld_global_cs_u8(s1_b + lane);
    uint8_t s3_cur = ld_global_cs_u8(s3_b + lane);
    uint4 pk1_cur = ld_global_nc_na_u4(w1_16 + lane);
    uint4 pk3_cur = ld_global_nc_na_u4(w3_16 + lane);
    for (int b = lane; b < nb; b += 32) {
      const int b_next = b + 32;
      uint8_t s1_nxt = 0u, s3_nxt = 0u;
      uint4 pk1_nxt{}, pk3_nxt{};
      if (b_next < nb) {
        s1_nxt = ld_global_cs_u8(s1_b + b_next);
        s3_nxt = ld_global_cs_u8(s3_b + b_next);
        pk1_nxt = ld_global_nc_na_u4(w1_16 + b_next);
        pk3_nxt = ld_global_nc_na_u4(w3_16 + b_next);
      }
      const float sc1 = ue8m0_to_f32(s1_cur);
      const float sc3 = ue8m0_to_f32(s3_cur);
      const uint32_t w1w[4] = {pk1_cur.x, pk1_cur.y, pk1_cur.z, pk1_cur.w};
      const uint32_t w3w[4] = {pk3_cur.x, pk3_cur.y, pk3_cur.z, pk3_cur.w};
      s1_cur = s1_nxt;
      s3_cur = s3_nxt;
      pk1_cur = pk1_nxt;
      pk3_cur = pk3_nxt;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    if (x_vec16) {
      __half2 bg2[kC];
      __half2 bu2[kC];
#pragma unroll
      for (int m = 0; m < kC; ++m) {
        bg2[m] = __float2half2_rn(0.0f);
        bu2[m] = __float2half2_rn(0.0f);
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t p1 = w1w[q], p3 = w3w[q];
        const __half2 w1h0 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p1 & 0xFFu), __NV_E2M1));
        const __half2 w1h1 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p1 >> 8) & 0xFFu), __NV_E2M1));
        const __half2 w1h2 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p1 >> 16) & 0xFFu), __NV_E2M1));
        const __half2 w1h3 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p1 >> 24) & 0xFFu), __NV_E2M1));
        const __half2 w3h0 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p3 & 0xFFu), __NV_E2M1));
        const __half2 w3h1 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p3 >> 8) & 0xFFu), __NV_E2M1));
        const __half2 w3h2 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p3 >> 16) & 0xFFu), __NV_E2M1));
        const __half2 w3h3 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p3 >> 24) & 0xFFu), __NV_E2M1));
#pragma unroll
        for (int m = 0; m < kC; ++m) {
          if (m < count) {
            const uint4 xv = reinterpret_cast<const uint4*>(xptrs[m])[b * 4 + q];
            __half2 xh0, xh1, xh2, xh3;
            if constexpr (kIoF16) {
              xh0 = *reinterpret_cast<const __half2*>(&xv.x);
              xh1 = *reinterpret_cast<const __half2*>(&xv.y);
              xh2 = *reinterpret_cast<const __half2*>(&xv.z);
              xh3 = *reinterpret_cast<const __half2*>(&xv.w);
            } else {
              xh0 = __float22half2_rn(make_float2(bf16_lo_to_f32(xv.x), bf16_hi_to_f32(xv.x)));
              xh1 = __float22half2_rn(make_float2(bf16_lo_to_f32(xv.y), bf16_hi_to_f32(xv.y)));
              xh2 = __float22half2_rn(make_float2(bf16_lo_to_f32(xv.z), bf16_hi_to_f32(xv.z)));
              xh3 = __float22half2_rn(make_float2(bf16_lo_to_f32(xv.w), bf16_hi_to_f32(xv.w)));
            }
            bg2[m] = __hfma2(w1h0, xh0, bg2[m]);
            bg2[m] = __hfma2(w1h1, xh1, bg2[m]);
            bg2[m] = __hfma2(w1h2, xh2, bg2[m]);
            bg2[m] = __hfma2(w1h3, xh3, bg2[m]);
            bu2[m] = __hfma2(w3h0, xh0, bu2[m]);
            bu2[m] = __hfma2(w3h1, xh1, bu2[m]);
            bu2[m] = __hfma2(w3h2, xh2, bu2[m]);
            bu2[m] = __hfma2(w3h3, xh3, bu2[m]);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < kC; ++m) {
        if (m < count) {
          const float2 fg = __half22float2(bg2[m]);
          const float2 fu = __half22float2(bu2[m]);
          g_acc[m] = fmaf(fg.x + fg.y, sc1, g_acc[m]);
          u_acc[m] = fmaf(fu.x + fu.y, sc3, u_acc[m]);
        }
      }
      continue;
    }
#endif
    if constexpr (!kIoF16) {
      float w1f[8], w3f[8];
      float bg[kC] = {};
      float bu[kC] = {};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        unpack_e2m1x8_unscaled(w1w[q], w1f);
        unpack_e2m1x8_unscaled(w3w[q], w3f);
#pragma unroll
        for (int m = 0; m < kC; ++m) {
          if (m < count) {
            if (x_vec16) {
              const uint4 xv = reinterpret_cast<const uint4*>(xptrs[m])[b * 4 + q];
              const float x0 = bf16_lo_to_f32(xv.x);
              const float x1 = bf16_hi_to_f32(xv.x);
              const float x2 = bf16_lo_to_f32(xv.y);
              const float x3 = bf16_hi_to_f32(xv.y);
              const float x4 = bf16_lo_to_f32(xv.z);
              const float x5 = bf16_hi_to_f32(xv.z);
              const float x6 = bf16_lo_to_f32(xv.w);
              const float x7 = bf16_hi_to_f32(xv.w);
              bg[m] = fmaf(w1f[0], x0, fmaf(w1f[1], x1, fmaf(w1f[2], x2, fmaf(w1f[3], x3,
                      fmaf(w1f[4], x4, fmaf(w1f[5], x5, fmaf(w1f[6], x6, fmaf(w1f[7], x7, bg[m]))))))));
              bu[m] = fmaf(w3f[0], x0, fmaf(w3f[1], x1, fmaf(w3f[2], x2, fmaf(w3f[3], x3,
                      fmaf(w3f[4], x4, fmaf(w3f[5], x5, fmaf(w3f[6], x6, fmaf(w3f[7], x7, bu[m]))))))));
            } else {
              const __nv_bfloat16* xp = xptrs[m] + b * 32 + q * 8;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const float xf = __bfloat162float(xp[k]);
                bg[m] = fmaf(w1f[k], xf, bg[m]);
                bu[m] = fmaf(w3f[k], xf, bu[m]);
              }
            }
          }
        }
      }
#pragma unroll
      for (int m = 0; m < kC; ++m) {
        if (m < count) {
          g_acc[m] = fmaf(bg[m], sc1, g_acc[m]);
          u_acc[m] = fmaf(bu[m], sc3, u_acc[m]);
        }
      }
    }
    }
  }

#pragma unroll
  for (int m = 0; m < kC; ++m) {
    if (m < count) {
      const float g = warp_sum(g_acc[m]);
      const float u = warp_sum(u_acc[m]);
      if (lane == 0) {
        const float val = swiglu_f32(g, u, swiglu_limit) * s_wt[m];
        if constexpr (kIoF16) {
          const float vc = fmaxf(-65504.0f, fminf(65504.0f, val));
          reinterpret_cast<__half*>(act_out_raw)[static_cast<int64_t>(s_rs[m]) * width + j] =
              __float2half_rn(vc);
        } else {
          reinterpret_cast<__nv_bfloat16*>(act_out_raw)[static_cast<int64_t>(s_rs[m]) * width + j] =
              __float2bfloat16_rn(val);
        }
      }
    }
  }
}

template <int kC, int kSubW, bool kInputF16 = false>
__device__ __forceinline__ void decode_w2_body(
    const uint4* __restrict__ w2_16, const uint8_t* __restrict__ s2_b,
    const void* __restrict__ act_in_raw, bool a_vec16,
    const int32_t* s_r, const int32_t* s_rs,
    float* __restrict__ out_f32, int count, int nb, int width, int hidden, int h, int sub) {
  using ActT = typename std::conditional<kInputF16, __half, __nv_bfloat16>::type;
  const ActT* act_in = reinterpret_cast<const ActT*>(act_in_raw);
  const ActT* aptrs[kC];
#pragma unroll
  for (int m = 0; m < kC; ++m) {
    aptrs[m] = (m < count) ? (act_in + static_cast<int64_t>(s_rs[m]) * width) : act_in;
  }

  float acc[kC];
#pragma unroll
  for (int m = 0; m < kC; ++m) acc[m] = 0.0f;

  if (sub < nb) {
    uint8_t s2_cur = ld_global_cs_u8(s2_b + sub);
    uint4 pk2_cur = ld_global_nc_na_u4(w2_16 + sub);
    for (int b = sub; b < nb; b += kSubW) {
      const int b_next = b + kSubW;
      uint8_t s2_nxt = 0u;
      uint4 pk2_nxt{};
      if (b_next < nb) {
        s2_nxt = ld_global_cs_u8(s2_b + b_next);
        pk2_nxt = ld_global_nc_na_u4(w2_16 + b_next);
      }
      const float sc2 = ue8m0_to_f32(s2_cur);
      const uint32_t w2w[4] = {pk2_cur.x, pk2_cur.y, pk2_cur.z, pk2_cur.w};
      s2_cur = s2_nxt;
      pk2_cur = pk2_nxt;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    if (a_vec16) {
      __half2 ba2[kC];
#pragma unroll
      for (int m = 0; m < kC; ++m) ba2[m] = __float2half2_rn(0.0f);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t p2 = w2w[q];
        const __half2 w2h0 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(
            static_cast<__nv_fp4x2_storage_t>(p2 & 0xFFu), __NV_E2M1));
        const __half2 w2h1 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(
            static_cast<__nv_fp4x2_storage_t>((p2 >> 8) & 0xFFu), __NV_E2M1));
        const __half2 w2h2 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(
            static_cast<__nv_fp4x2_storage_t>((p2 >> 16) & 0xFFu), __NV_E2M1));
        const __half2 w2h3 = static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(
            static_cast<__nv_fp4x2_storage_t>((p2 >> 24) & 0xFFu), __NV_E2M1));
#pragma unroll
        for (int m = 0; m < kC; ++m) {
          if (m < count) {
            const uint4 av = reinterpret_cast<const uint4*>(aptrs[m])[b * 4 + q];
            __half2 ah0, ah1, ah2, ah3;
            if constexpr (kInputF16) {
              ah0 = *reinterpret_cast<const __half2*>(&av.x);
              ah1 = *reinterpret_cast<const __half2*>(&av.y);
              ah2 = *reinterpret_cast<const __half2*>(&av.z);
              ah3 = *reinterpret_cast<const __half2*>(&av.w);
            } else {
              ah0 = __float22half2_rn(make_float2(bf16_lo_to_f32(av.x), bf16_hi_to_f32(av.x)));
              ah1 = __float22half2_rn(make_float2(bf16_lo_to_f32(av.y), bf16_hi_to_f32(av.y)));
              ah2 = __float22half2_rn(make_float2(bf16_lo_to_f32(av.z), bf16_hi_to_f32(av.z)));
              ah3 = __float22half2_rn(make_float2(bf16_lo_to_f32(av.w), bf16_hi_to_f32(av.w)));
            }
            ba2[m] = __hfma2(w2h0, ah0, ba2[m]);
            ba2[m] = __hfma2(w2h1, ah1, ba2[m]);
            ba2[m] = __hfma2(w2h2, ah2, ba2[m]);
            ba2[m] = __hfma2(w2h3, ah3, ba2[m]);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < kC; ++m) {
        if (m < count) {
          const float2 fa = __half22float2(ba2[m]);
          acc[m] = fmaf(fa.x + fa.y, sc2, acc[m]);
        }
      }
      continue;
    }
#endif
    if constexpr (!kInputF16) {
      float w2f[8];
      float ba[kC] = {};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        unpack_e2m1x8_unscaled(w2w[q], w2f);
#pragma unroll
        for (int m = 0; m < kC; ++m) {
          if (m < count) {
            if (a_vec16) {
              ba[m] = dot_bf16x8_f32(reinterpret_cast<const uint4*>(aptrs[m])[b * 4 + q], w2f,
                                     ba[m]);
            } else {
              const __nv_bfloat16* ap = aptrs[m] + b * 32 + q * 8;
#pragma unroll
              for (int k = 0; k < 8; ++k) ba[m] = fmaf(w2f[k], __bfloat162float(ap[k]), ba[m]);
            }
          }
        }
      }
#pragma unroll
      for (int m = 0; m < kC; ++m) {
        if (m < count) acc[m] = fmaf(ba[m], sc2, acc[m]);
      }
    }
    }
  }

#pragma unroll
  for (int m = 0; m < kC; ++m) {
    if (m < count) {
      const float val = (kSubW == 4) ? sub_sum_4(acc[m])
                                     : ((kSubW == 8) ? sub_sum_8(acc[m]) : warp_sum(acc[m]));
      if (sub == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        float* dst = &out_f32[static_cast<int64_t>(s_r[m]) * hidden + h];
        asm volatile("red.global.add.f32 [%0], %1;" : : "l"(dst), "f"(val) : "memory");
#else
        atomicAdd(&out_f32[static_cast<int64_t>(s_r[m]) * hidden + h], val);
#endif
      }
    }
  }
}

// 4B. Decode / Verify Unique-Expert Grouped MXFP4 (2 <= R <= 63):
// Streams each unique expert's weights ONCE across all tokens in the tile.
// Specialized by kMaxC: kMaxC=4 (R<=8 -> 6/8 CTAs/SM high occupancy), kMaxC=8 (R>8 -> 4 CTAs/SM).
template <int kMaxC, bool kIoF16 = false>
__global__ void __launch_bounds__(128)
k_mxfp4_decode_w13_swiglu(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
                          const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
                          const void* __restrict__ X, int64_t x_stride,
                          const float* __restrict__ wts,
                          const int32_t* __restrict__ sorted_pair,
                          const MoeTile* __restrict__ tiles,
                          const int32_t* __restrict__ num_tiles,
                          void* __restrict__ act_out,
                          int slots, int top_k, int width, int hidden, float swiglu_limit) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  __shared__ int32_t s_r[kMaxC];
  __shared__ int32_t s_rs[kMaxC];
  __shared__ float s_wt[kMaxC];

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
  const bool x_vec16 =
      kIoF16 ? true : (((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0));

  if (count == 1) {
    decode_w13_body<1, kIoF16>(w1_16, w3_16, s1_b, s3_b, X, x_stride, x_vec16, s_r, s_rs, s_wt,
                               act_out, 1, nb, width, j, swiglu_limit, lane);
  } else if (count == 2) {
    decode_w13_body<2, kIoF16>(w1_16, w3_16, s1_b, s3_b, X, x_stride, x_vec16, s_r, s_rs, s_wt,
                               act_out, 2, nb, width, j, swiglu_limit, lane);
  } else if constexpr (kMaxC <= 4) {
    decode_w13_body<4, kIoF16>(w1_16, w3_16, s1_b, s3_b, X, x_stride, x_vec16, s_r, s_rs, s_wt,
                               act_out, count, nb, width, j, swiglu_limit, lane);
  } else {
    if (count <= 4) {
      decode_w13_body<4, kIoF16>(w1_16, w3_16, s1_b, s3_b, X, x_stride, x_vec16, s_r, s_rs, s_wt,
                                 act_out, count, nb, width, j, swiglu_limit, lane);
    } else {
      decode_w13_body<kMaxC, kIoF16>(w1_16, w3_16, s1_b, s3_b, X, x_stride, x_vec16, s_r, s_rs,
                                     s_wt, act_out, count, nb, width, j, swiglu_limit, lane);
    }
  }
}

template <int kSubW, int kMaxC, bool kInputF16 = false>
__global__ void __launch_bounds__(128)
k_mxfp4_decode_w2_accum(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                        const void* __restrict__ act_in,
                        const int32_t* __restrict__ sorted_pair,
                        const MoeTile* __restrict__ tiles,
                        const int32_t* __restrict__ num_tiles,
                        float* __restrict__ out_f32,
                        int top_k, int width, int hidden) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  __shared__ int32_t s_r[kMaxC];
  __shared__ int32_t s_rs[kMaxC];

  const MoeTile tl = tiles[tile_idx];
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < count) {
    const int rs = sorted_pair[tl.start + tid];
    s_rs[tid] = rs;
    s_r[tid] = rs / top_k;
  }
  __syncthreads();

  constexpr int kRowsPerBlk = 128 / kSubW;
  const int row_in_blk = tid / kSubW;
  const int sub = tid & (kSubW - 1);
  const int h = static_cast<int>(blockIdx.x) * kRowsPerBlk + row_in_blk;
  if (h >= hidden) return;

  const int e = tl.exp_id;
  const int64_t row_idx = static_cast<int64_t>(e) * hidden + h;
  const int64_t w_off = row_idx * (width >> 1);
  const int64_t s_off = row_idx * (width >> 5);

  const int nb = width >> 5;
  const uint4* w2_16 = reinterpret_cast<const uint4*>(W2 + w_off);
  const uint8_t* s2_b = S2 + s_off;
  const bool a_vec16 = kInputF16 ? true : ((reinterpret_cast<uintptr_t>(act_in) & 15u) == 0);

  if (count == 1) {
    decode_w2_body<1, kSubW, kInputF16>(w2_16, s2_b, act_in, a_vec16, s_r, s_rs, out_f32, 1, nb,
                                        width, hidden, h, sub);
  } else if (count == 2) {
    decode_w2_body<2, kSubW, kInputF16>(w2_16, s2_b, act_in, a_vec16, s_r, s_rs, out_f32, 2, nb,
                                        width, hidden, h, sub);
  } else if constexpr (kMaxC <= 4) {
    decode_w2_body<4, kSubW, kInputF16>(w2_16, s2_b, act_in, a_vec16, s_r, s_rs, out_f32, count, nb,
                                        width, hidden, h, sub);
  } else {
    if (count <= 4) {
      decode_w2_body<4, kSubW, kInputF16>(w2_16, s2_b, act_in, a_vec16, s_r, s_rs, out_f32, count,
                                          nb, width, hidden, h, sub);
    } else {
      decode_w2_body<kMaxC, kSubW, kInputF16>(w2_16, s2_b, act_in, a_vec16, s_r, s_rs, out_f32,
                                              count, nb, width, hidden, h, sub);
    }
  }
}

// ============================================================================
// 4D. Native Blackwell SM120a/SM121a W4A4 MXFP4 Tensor Core Prefill MoE (BM=256)
//     Uses mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64 (UE8M0 1x32)
//     - W13: BM=256 x BN=32 x BK=64, 3-stage cp.async.cg + XOR-swizzled ldmatrix, 34.9 KB SMEM
//     - W2:  BM=256 x BN=64 x BK=64, 3-stage cp.async.cg + XOR-swizzled ldmatrix, ZERO atomics
//     At 8K-16K chunks, BM=256 streams each expert's W1+W3+W2 from LPDDR5X ONLY ONCE!
// ============================================================================

// Fast 1-pass quantize BF16 [R, K] -> MXFP4 (E2M1 [R, K/2] + UE8M0 1x32 [R, K/32]).
// 8 threads per 32-element block, 16 blocks (512 elems) per 128-thread CTA, hardware sm120_cvt_f32x2_e2m1x2.
__global__ void __launch_bounds__(128)
k_quant_bf16_to_mxfp4(const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                      uint16_t* __restrict__ out_q4_u16, uint8_t* __restrict__ out_s8,
                      int R, int K) {
  const int r = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x) * 16 + (static_cast<int>(threadIdx.x) >> 3);
  const int sub = static_cast<int>(threadIdx.x) & 7;
  const int nblk = K >> 5;
  if (r >= R || blk >= nblk) return;

  const __nv_bfloat16* xp = X + static_cast<int64_t>(r) * x_stride + blk * 32 + sub * 4;
  float f0, f1, f2, f3;
  if ((reinterpret_cast<uintptr_t>(xp) & 7u) == 0) {
    const uint2 u = *reinterpret_cast<const uint2*>(xp);
    f0 = bf16_lo_to_f32(u.x);
    f1 = bf16_hi_to_f32(u.x);
    f2 = bf16_lo_to_f32(u.y);
    f3 = bf16_hi_to_f32(u.y);
  } else {
    f0 = __bfloat162float(xp[0]);
    f1 = __bfloat162float(xp[1]);
    f2 = __bfloat162float(xp[2]);
    f3 = __bfloat162float(xp[3]);
  }
  float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
  const uint32_t sub8_mask = 0xFFu << (static_cast<int>(threadIdx.x) & 24);
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 1, 8));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 2, 8));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 4, 8));

  uint8_t sc_u8 = 127u;
  float inv_sc = 0.0f;
  if (am > 0.0f && isfinite(am)) {
    const uint32_t bits = __float_as_uint(am * (1.0f / 6.0f));
    int exp = static_cast<int>((bits + 0x007FFFFFu) >> 23);
    exp = max(1, min(254, exp));
    sc_u8 = static_cast<uint8_t>(exp);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
  }
  const uint8_t b0 = sm120_cvt_f32x2_e2m1x2(f0 * inv_sc, f1 * inv_sc);
  const uint8_t b1 = sm120_cvt_f32x2_e2m1x2(f2 * inv_sc, f3 * inv_sc);
  out_q4_u16[static_cast<int64_t>(r) * (K >> 2) + blk * 8 + sub] =
      static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
  if (sub == 0) {
    out_s8[static_cast<int64_t>(r) * nblk + blk] = sc_u8;
  }
}

// 3-stage cp.async.cg SM121a W4A4 (MXFP4 x MXFP4) W1/W3 + fused SwiGLU*wt + fast 1-pass MXFP4 epilogue.
// BM=128 x BN=64 x BK=128 (2 MMA waves/barrier = 32 m16n8k64/warp/barrier), 256 threads (8 warps),
// 48 KB dynamic SMEM + 512 B static s_r (= 49,664 B <= 50,176 B -> 2 CTAs/SM on SM121a),
// 2-bit XOR-swizzled ldmatrix_x4_b16 (W1/W3) & ldmatrix_x2_b16 (X), clean K % 128 == 64 tail pad.
union W4A4W13Smem {
  struct {
    uint8_t X[3][kW4A4BM][64];   // 24576 B (XOR-swizzled: c ^ ((r >> 1) & 3))
    uint8_t W1[3][kW4A4BN][64];  // 12288 B
    uint8_t W3[3][kW4A4BN][64];  // 12288 B
  } pipe;                        // 49152 B = 48 KB dynamic SMEM
  float out_f32[kW4A4BM][65];    // 33280 B (single-pass epilogue, fits inside 48 KB pipe union!)
};

// Single-pass dual quantizer: reads X_bf16 ONCE via uint4 to emit BOTH raw MXFP4 (routed W13)
// AND H32-rotated MXFP4 (shared W13), eliminating an entire 168 MB DRAM read of X in experts()!
void launch_quant_bf16_to_mxfp4_dual(const __nv_bfloat16* X, int64_t ldx, uint32_t* out_raw_q4_u32,
                                     uint8_t* out_raw_s8, uint32_t* out_h32_q4_u32,
                                     uint8_t* out_h32_s8, size_t R, int K, cudaStream_t cu_s) {
  const size_t nblk = static_cast<size_t>(K >> 5);
  const bool vec_ok =
      ((ldx & 7) == 0) && ((K & 31) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  if (vec_ok) {
    const uint32_t gx = static_cast<uint32_t>((nblk + 63) / 64);
    constexpr size_t kMaxRowSlice = 65504;
    for (size_t r0 = 0; r0 < R; r0 += kMaxRowSlice) {
      const size_t cr = std::min(kMaxRowSlice, R - r0);
      dim3 g(gx, static_cast<uint32_t>(cr));
      k_quant_bf16_to_mxfp4_vec4<true, true><<<g, 256, 0, cu_s>>>(
          X + static_cast<int64_t>(r0) * ldx, ldx,
          out_raw_q4_u32 + r0 * static_cast<size_t>(K >> 3), out_raw_s8 + r0 * nblk,
          out_h32_q4_u32 + r0 * static_cast<size_t>(K >> 3), out_h32_s8 + r0 * nblk,
          static_cast<int>(cr), K);
    }
  } else {
    launch_quant_bf16_to_mxfp4_h32(X, ldx, out_h32_q4_u32, out_h32_s8, R, K, cu_s);
    const uint32_t gx = static_cast<uint32_t>((nblk + 15) / 16);
    dim3 qg_x(gx, static_cast<uint32_t>(R));
    k_quant_bf16_to_mxfp4<<<qg_x, 128, 0, cu_s>>>(
        X, ldx, reinterpret_cast<uint16_t*>(out_raw_q4_u32), out_raw_s8, static_cast<int>(R), K);
  }
}

// Fused Shared Expert W1+W3+SwiGLU+H32-FWHT+MXFP4 Prefill Kernel (SM121a):
// BM=128 x BN=64 x BK=128, 256T, 3-stage cp.async.cg, 48 KB dynamic SMEM (W4A4W13Smem -> 2 CTAs/SM).
__global__ void __launch_bounds__(256, 2)
k_mxfp4_shared_w13_swiglu_h32(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
                              const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
                              const uint8_t* __restrict__ X_q4, const uint8_t* __restrict__ X_s8,
                              uint32_t* __restrict__ out_a_q4_u32,
                              uint8_t* __restrict__ out_a_s8,
                              int R, int width, int hidden, float swiglu_limit) {
  extern __shared__ __align__(128) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<W4A4W13Smem*>(raw_smem);

  const int n0 = static_cast<int>(blockIdx.x) * kW4A4BN;
  const int m0 = static_cast<int>(blockIdx.y) * kW4A4BM;
  if (m0 >= R || n0 >= width) return;
  const int count = min(kW4A4BM, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int nb128 = (hidden + 127) >> 7;
  const int64_t w_row_bytes = hidden >> 1;
  const int64_t s_stride = hidden >> 5;

  const int ld_r = tid >> 2;  // 0..63
  const int ld_c = tid & 3;   // 0..3
  const int swz_c0 = ld_c ^ ((ld_r >> 1) & 3);
  const int swz_c1 = ld_c ^ (((ld_r + 64) >> 1) & 3);
  const int gr0 = m0 + ld_r;
  const int gr1 = m0 + ld_r + 64;
  const uint8_t* x_ptr0 =
      (gr0 < R) ? (X_q4 + static_cast<int64_t>(gr0) * w_row_bytes + ld_c * 16) : nullptr;
  const uint8_t* x_ptr1 =
      (gr1 < R) ? (X_q4 + static_cast<int64_t>(gr1) * w_row_bytes + ld_c * 16) : nullptr;

  const int g_wrow = n0 + ld_r;
  const uint8_t* w1_ptr =
      (g_wrow < width) ? (W1 + static_cast<int64_t>(g_wrow) * w_row_bytes + ld_c * 16) : nullptr;
  const uint8_t* w3_ptr =
      (g_wrow < width) ? (W3 + static_cast<int64_t>(g_wrow) * w_row_bytes + ld_c * 16) : nullptr;

  auto issue_cp = [&](int b128, int st) {
    const int b_off = b128 * 64;
    const bool in_k = (b128 * 128 + ld_c * 32 < hidden);
    if (x_ptr0 != nullptr && in_k) {
      cp_async16_cg(&smem.pipe.X[st][ld_r][swz_c0 * 16], x_ptr0 + b_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.X[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (x_ptr1 != nullptr && in_k) {
      cp_async16_cg(&smem.pipe.X[st][ld_r + 64][swz_c1 * 16], x_ptr1 + b_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.X[st][ld_r + 64][swz_c1 * 16]) = make_uint4(0, 0, 0, 0);
    }
    const uint64_t w_evict_hint = l2_evict_first_desc();
    if (w1_ptr != nullptr && in_k) {
      cp_async16_cg_hint(&smem.pipe.W1[st][ld_r][swz_c0 * 16], w1_ptr + b_off, w_evict_hint);
      cp_async16_cg_hint(&smem.pipe.W3[st][ld_r][swz_c0 * 16], w3_ptr + b_off, w_evict_hint);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.W1[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&smem.pipe.W3[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit_grp();
  };

  const int wid = tid >> 5;
  const int wn = wid & 3;
  const int wm = wid >> 2;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int a_rmod = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_cmod = (lane >> 4) & 1;
  const int w_a_row = wn * 16 + a_rmod;
  const int b_rmod = lane & 7;
  const int b_cmod = (lane >> 3) & 1;

  const int r0_loc = wn * 16 + gid;
  const int r1_loc = r0_loc + 8;
  const int m_wbase = wm * 64;
  const int my_cnt = max(0, min(64, count - m_wbase));
  const int n_mi = (my_cnt + 7) >> 3;
  const int max_n_mi = (min(64, count) + 7) >> 3;

  const int g_wt = n0 + wn * 16 + gid + (t4 == 1 ? 8 : 0);
  const uint8_t* s1_row_ptr =
      (t4 <= 1 && g_wt < width) ? (S1 + static_cast<int64_t>(g_wt) * s_stride) : nullptr;
  const uint8_t* s3_row_ptr =
      (t4 <= 1 && g_wt < width) ? (S3 + static_cast<int64_t>(g_wt) * s_stride) : nullptr;

  const uint8_t* xs_row_ptr[8];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    const int rx = m0 + m_wbase + mi * 8 + gid;
    xs_row_ptr[mi] = (t4 == 0 && rx < R) ? (X_s8 + static_cast<int64_t>(rx) * s_stride) : nullptr;
  }

  float g_acc[8][4] = {};
  float u_acc[8][4] = {};

  issue_cp(0, 0);
  if (nb128 > 1) issue_cp(1, 1);

  for (int b128 = 0; b128 < nb128; ++b128) {
    const int cur = b128 % 3;
    if (b128 + 1 < nb128) {
      cp_async_wait_grp<1>();
    } else {
      cp_async_wait_grp<0>();
    }
    __syncthreads();

    if (b128 + 2 < nb128) {
      issue_cp(b128 + 2, (b128 + 2) % 3);
    }

    if (n_mi > 0) {
      const int s_col0 = b128 * 4;
      const uint32_t sa1_p = load_s4_safe(s1_row_ptr, s_col0, static_cast<int>(s_stride));
      const uint32_t sa3_p = load_s4_safe(s3_row_ptr, s_col0, static_cast<int>(s_stride));
      uint32_t sb_p[8];
#pragma unroll
      for (int mi = 0; mi < 8; ++mi) {
        sb_p[mi] = (mi < n_mi) ? load_s4_safe(xs_row_ptr[mi], s_col0, static_cast<int>(s_stride))
                               : 0u;
      }

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int s_col = s_col0 + ks * 2;
        if (ks == 1 && s_col >= s_stride) break;

        const int swz_wa = (ks * 2 + a_cmod) ^ ((w_a_row >> 1) & 3);
        uint32_t a1_0, a1_1, a1_2, a1_3;
        uint32_t a3_0, a3_1, a3_2, a3_3;
        ldmatrix_x4_b16(a1_0, a1_1, a1_2, a1_3, &smem.pipe.W1[cur][w_a_row][swz_wa * 16]);
        ldmatrix_x4_b16(a3_0, a3_1, a3_2, a3_3, &smem.pipe.W3[cur][w_a_row][swz_wa * 16]);
        const uint32_t sa1 = (ks == 0) ? (sa1_p & 0xFFFFu) : (sa1_p >> 16);
        const uint32_t sa3 = (ks == 0) ? (sa3_p & 0xFFFFu) : (sa3_p >> 16);

#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
          if (n_mi != 8 && mi >= n_mi) break;
          const int mr = m_wbase + mi * 8 + b_rmod;
          uint32_t b0, b1;
          ldmatrix_x2_b16(b0, b1,
                          &smem.pipe.X[cur][mr][((ks * 2 + b_cmod) ^ ((mr >> 1) & 3)) * 16]);
          const uint32_t sb = (ks == 0) ? (sb_p[mi] & 0xFFFFu) : (sb_p[mi] >> 16);
          sm120_mma_mxf4_2x_16864(g_acc[mi], a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, sb);
          sm120_mma_mxf4_2x_16864(u_acc[mi], a3_0, a3_1, a3_2, a3_3, b0, b1, sa3, sb);
        }
      }
    }
  }

  // Fused SwiGLU + exact 32-lane fwht32_warp + 1-pass hardware MXFP4 epilogue via smem.out_f32[16][65].
  const int n_blk_w = width >> 5;
  const int64_t q4_row_u32 = width >> 3;

#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    if (mi >= max_n_mi) break;
    __syncthreads();
    if (mi < n_mi) {
      smem.out_f32[wm * 8 + 2 * t4][r0_loc] = swiglu_f32(g_acc[mi][0], u_acc[mi][0], swiglu_limit);
      smem.out_f32[wm * 8 + 2 * t4 + 1][r0_loc] =
          swiglu_f32(g_acc[mi][1], u_acc[mi][1], swiglu_limit);
      smem.out_f32[wm * 8 + 2 * t4][r1_loc] = swiglu_f32(g_acc[mi][2], u_acc[mi][2], swiglu_limit);
      smem.out_f32[wm * 8 + 2 * t4 + 1][r1_loc] =
          swiglu_f32(g_acc[mi][3], u_acc[mi][3], swiglu_limit);
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int bidx = pass * 8 + wid;
      const int q_ml = bidx >> 1;
      const int q_blk = bidx & 1;
      const int mg = m0 + ((q_ml < 8) ? (mi * 8 + q_ml) : (64 + mi * 8 + (q_ml - 8)));
      const int g_blk = (n0 >> 5) + q_blk;
      if (mg < R && g_blk < n_blk_w) {
        const float val = smem.out_f32[q_ml][q_blk * 32 + lane];
        const float rot = fwht32_warp(val);
        float am = fabsf(rot);
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));

        uint8_t sc_u8 = 127u;
        float inv_sc = 0.0f;
        if (am > 0.0f && isfinite(am)) {
          const uint32_t bits = __float_as_uint(am * (1.0f / 6.0f));
          int exp = static_cast<int>((bits + 0x007FFFFFu) >> 23);
          exp = max(1, min(254, exp));
          sc_u8 = static_cast<uint8_t>(exp);
          inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
        }
        const float scaled = rot * inv_sc;
        const float partner = __shfl_down_sync(0xFFFFFFFFu, scaled, 1);
        const uint32_t b0 = static_cast<uint32_t>(sm120_cvt_f32x2_e2m1x2(scaled, partner));
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t h0 = b0 | (b1 << 8);
        const uint32_t h1 = __shfl_down_sync(0xFFFFFFFFu, h0, 4);
        const uint32_t w0 = h0 | (h1 << 16);
        const uint32_t q1 = __shfl_sync(0xFFFFFFFFu, w0, 8);
        const uint32_t q2 = __shfl_sync(0xFFFFFFFFu, w0, 16);
        const uint32_t q3 = __shfl_sync(0xFFFFFFFFu, w0, 24);
        if (lane == 0) {
          reinterpret_cast<uint4*>(out_a_q4_u32 + static_cast<int64_t>(mg) * q4_row_u32)[g_blk] =
              make_uint4(w0, q1, q2, q3);
          out_a_s8[static_cast<int64_t>(mg) * n_blk_w + g_blk] = sc_u8;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256, 2)
k_mxfp4_prefill_w4a4_w13_swiglu(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
                                const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
                                const uint8_t* __restrict__ X_q4, const uint8_t* __restrict__ X_s8,
                                const float* __restrict__ wts,
                                const int32_t* __restrict__ sorted_pair,
                                const MoeTile* __restrict__ tiles,
                                const int32_t* __restrict__ num_tiles,
                                uint16_t* __restrict__ out_a_q4_u16,
                                uint8_t* __restrict__ out_a_s8,
                                int slots, int top_k, int width, int hidden, float swiglu_limit) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  extern __shared__ __align__(128) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<W4A4W13Smem*>(raw_smem);
  __shared__ int32_t s_r[kW4A4BM];  // 512 B (total SMEM = 49,664 B -> 2 CTAs/SM)

  const MoeTile tl = tiles[tile_idx];
  const int e = tl.exp_id;
  const int total_count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);

  const int n0 = static_cast<int>(blockIdx.x) * kW4A4BN;
  const int nb128 = (hidden + 127) >> 7;
  const int64_t w_row_bytes = hidden >> 1;
  const int64_t s_stride = hidden >> 5;

  const int ld_r = tid >> 2;  // 0..63
  const int ld_c = tid & 3;   // 0..3
  const int swz_c0 = ld_c ^ ((ld_r >> 1) & 3);
  const int swz_c1 = ld_c ^ (((ld_r + 64) >> 1) & 3);

  const int g_wrow = n0 + ld_r;
  const int64_t w_idx = static_cast<int64_t>(e) * width + g_wrow;
  const uint8_t* w1_ptr =
      (g_wrow < width) ? (W1 + w_idx * w_row_bytes + ld_c * 16) : nullptr;
  const uint8_t* w3_ptr =
      (g_wrow < width) ? (W3 + w_idx * w_row_bytes + ld_c * 16) : nullptr;

  const int wid = tid >> 5;
  const int wn = wid & 3;
  const int wm = wid >> 2;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int a_rmod = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_cmod = (lane >> 4) & 1;
  const int w_a_row = wn * 16 + a_rmod;
  const int b_rmod = lane & 7;
  const int b_cmod = (lane >> 3) & 1;

  const int r0_loc = wn * 16 + gid;
  const int r1_loc = r0_loc + 8;
  const int m_wbase = wm * 64;

  const int g_wt = n0 + wn * 16 + gid + (t4 == 1 ? 8 : 0);
  const int64_t ws_row_idx = static_cast<int64_t>(e) * width + g_wt;
  const uint8_t* s1_row_ptr =
      (t4 <= 1 && g_wt < width) ? (S1 + ws_row_idx * s_stride) : nullptr;
  const uint8_t* s3_row_ptr =
      (t4 <= 1 && g_wt < width) ? (S3 + ws_row_idx * s_stride) : nullptr;

  const int q_ml = tid >> 4;
  const int q_blk = (tid >> 3) & 1;
  const int q_sub = tid & 7;
  const int g_blk = (n0 >> 5) + q_blk;
  const int n_blk_w = width >> 5;
  const uint32_t sub8_mask = 0xFFu << (tid & 24);

  for (int m_sub = 0; m_sub < total_count; m_sub += kW4A4BM) {
    if (m_sub > 0) __syncthreads();
    const int sub_start = tl.start + m_sub;
    const int count = min(kW4A4BM, total_count - m_sub);

    if (tid < kW4A4BM) {
      s_r[tid] = (tid < count) ? (sorted_pair[sub_start + tid] / top_k) : -1;
    }
    __syncthreads();

    const int my_r0 = s_r[ld_r];
    const int my_r1 = s_r[ld_r + 64];
    const uint8_t* x_ptr0 =
        (my_r0 >= 0) ? (X_q4 + static_cast<int64_t>(my_r0) * w_row_bytes + ld_c * 16) : nullptr;
    const uint8_t* x_ptr1 =
        (my_r1 >= 0) ? (X_q4 + static_cast<int64_t>(my_r1) * w_row_bytes + ld_c * 16) : nullptr;

    auto issue_cp = [&](int b128, int st) {
      const int b_off = b128 * 64;
      const bool in_k = (b128 * 128 + ld_c * 32 < hidden);
      if (x_ptr0 != nullptr && in_k) {
        cp_async16_cg(&smem.pipe.X[st][ld_r][swz_c0 * 16], x_ptr0 + b_off);
      } else {
        *reinterpret_cast<uint4*>(&smem.pipe.X[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
      }
      if (x_ptr1 != nullptr && in_k) {
        cp_async16_cg(&smem.pipe.X[st][ld_r + 64][swz_c1 * 16], x_ptr1 + b_off);
      } else {
        *reinterpret_cast<uint4*>(&smem.pipe.X[st][ld_r + 64][swz_c1 * 16]) =
            make_uint4(0, 0, 0, 0);
      }
      const uint64_t w_evict_hint =
          (m_sub + kW4A4BM >= total_count) ? l2_evict_first_desc() : 0ull;
      if (w1_ptr != nullptr && in_k) {
        cp_async16_cg_hint(&smem.pipe.W1[st][ld_r][swz_c0 * 16], w1_ptr + b_off, w_evict_hint);
        cp_async16_cg_hint(&smem.pipe.W3[st][ld_r][swz_c0 * 16], w3_ptr + b_off, w_evict_hint);
      } else {
        *reinterpret_cast<uint4*>(&smem.pipe.W1[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&smem.pipe.W3[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
      }
      cp_async_commit_grp();
    };

    const int my_cnt = max(0, min(64, count - m_wbase));
    const int n_mi = (my_cnt + 7) >> 3;
    const int max_n_mi = (min(64, count) + 7) >> 3;

    float g_acc[8][4] = {};
    float u_acc[8][4] = {};

    issue_cp(0, 0);
    if (nb128 > 1) issue_cp(1, 1);

    for (int b128 = 0; b128 < nb128; ++b128) {
      const int cur = b128 % 3;
      if (b128 + 1 < nb128) {
        cp_async_wait_grp<1>();
      } else {
        cp_async_wait_grp<0>();
      }
      __syncthreads();

      if (b128 + 2 < nb128) {
        issue_cp(b128 + 2, (b128 + 2) % 3);
      }

      if (n_mi > 0) {
        const int s_col0 = b128 * 4;
        const uint32_t sa1_p = load_s4_safe(s1_row_ptr, s_col0, static_cast<int>(s_stride));
        const uint32_t sa3_p = load_s4_safe(s3_row_ptr, s_col0, static_cast<int>(s_stride));
        uint32_t sb_p[8];
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
          if (t4 == 0 && mi < n_mi) {
            const int rx = s_r[m_wbase + mi * 8 + gid];
            sb_p[mi] = (rx >= 0) ? load_s4_safe(X_s8 + static_cast<int64_t>(rx) * s_stride,
                                                s_col0, static_cast<int>(s_stride))
                                 : 0u;
          } else {
            sb_p[mi] = 0u;
          }
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int s_col = s_col0 + ks * 2;
          if (ks == 1 && s_col >= s_stride) break;

          const int swz_wa = (ks * 2 + a_cmod) ^ ((w_a_row >> 1) & 3);
          uint32_t a1_0, a1_1, a1_2, a1_3;
          uint32_t a3_0, a3_1, a3_2, a3_3;
          ldmatrix_x4_b16(a1_0, a1_1, a1_2, a1_3, &smem.pipe.W1[cur][w_a_row][swz_wa * 16]);
          ldmatrix_x4_b16(a3_0, a3_1, a3_2, a3_3, &smem.pipe.W3[cur][w_a_row][swz_wa * 16]);
          const uint32_t sa1 = (ks == 0) ? (sa1_p & 0xFFFFu) : (sa1_p >> 16);
          const uint32_t sa3 = (ks == 0) ? (sa3_p & 0xFFFFu) : (sa3_p >> 16);

          if (n_mi == 8) {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
              const int mr = m_wbase + mi * 8 + b_rmod;
              uint32_t b0, b1;
              ldmatrix_x2_b16(b0, b1,
                              &smem.pipe.X[cur][mr][((ks * 2 + b_cmod) ^ ((mr >> 1) & 3)) * 16]);
              const uint32_t sb = (ks == 0) ? (sb_p[mi] & 0xFFFFu) : (sb_p[mi] >> 16);
              sm120_mma_mxf4_2x_16864(g_acc[mi], a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, sb);
              sm120_mma_mxf4_2x_16864(u_acc[mi], a3_0, a3_1, a3_2, a3_3, b0, b1, sa3, sb);
            }
          } else {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
              if (mi >= n_mi) break;
              const int mr = m_wbase + mi * 8 + b_rmod;
              uint32_t b0, b1;
              ldmatrix_x2_b16(b0, b1,
                              &smem.pipe.X[cur][mr][((ks * 2 + b_cmod) ^ ((mr >> 1) & 3)) * 16]);
              const uint32_t sb = (ks == 0) ? (sb_p[mi] & 0xFFFFu) : (sb_p[mi] >> 16);
              sm120_mma_mxf4_2x_16864(g_acc[mi], a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, sb);
              sm120_mma_mxf4_2x_16864(u_acc[mi], a3_0, a3_1, a3_2, a3_3, b0, b1, sa3, sb);
            }
          }
        }
      }
    }

    __syncthreads();
    if (n_mi > 0) {
#pragma unroll
      for (int mi = 0; mi < 8; ++mi) {
        if (mi >= n_mi) break;
        const int m0 = m_wbase + mi * 8 + 2 * t4;
        const int m1 = m0 + 1;
        float wt0 = 0.0f;
        float wt1 = 0.0f;
        if (m0 < count) {
          const int rs0 = sorted_pair[sub_start + m0];
          const int r0 = s_r[m0];
          wt0 = wts[r0 * slots + (rs0 - r0 * top_k)];
        }
        if (m1 < count) {
          const int rs1 = sorted_pair[sub_start + m1];
          const int r1 = s_r[m1];
          wt1 = wts[r1 * slots + (rs1 - r1 * top_k)];
        }
        smem.out_f32[m0][r0_loc] =
            swiglu_f32(g_acc[mi][0], u_acc[mi][0], swiglu_limit) * wt0;
        smem.out_f32[m1][r0_loc] =
            swiglu_f32(g_acc[mi][1], u_acc[mi][1], swiglu_limit) * wt1;
        smem.out_f32[m0][r1_loc] =
            swiglu_f32(g_acc[mi][2], u_acc[mi][2], swiglu_limit) * wt0;
        smem.out_f32[m1][r1_loc] =
            swiglu_f32(g_acc[mi][3], u_acc[mi][3], swiglu_limit) * wt1;
      }
    }
    __syncthreads();
    if (g_blk < n_blk_w) {
      const int c0 = q_blk * 32 + q_sub * 4;
      for (int rb = 0; rb < count; rb += 16) {
        const int mg = rb + q_ml;
        if (mg < count) {
          const float f0 = smem.out_f32[mg][c0 + 0];
          const float f1 = smem.out_f32[mg][c0 + 1];
          const float f2 = smem.out_f32[mg][c0 + 2];
          const float f3 = smem.out_f32[mg][c0 + 3];
          float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
          am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 1, 8));
          am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 2, 8));
          am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 4, 8));
          uint8_t sc_u8 = 127u;
          float inv_sc = 0.0f;
          if (am > 0.0f && isfinite(am)) {
            const uint32_t bits = __float_as_uint(am * (1.0f / 6.0f));
            int exp = static_cast<int>((bits + 0x007FFFFFu) >> 23);
            exp = max(1, min(254, exp));
            sc_u8 = static_cast<uint8_t>(exp);
            inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
          }
          const uint8_t b0 = sm120_cvt_f32x2_e2m1x2(f0 * inv_sc, f1 * inv_sc);
          const uint8_t b1 = sm120_cvt_f32x2_e2m1x2(f2 * inv_sc, f3 * inv_sc);
          const int64_t spos = static_cast<int64_t>(sub_start + mg);
          out_a_q4_u16[spos * (width >> 2) + g_blk * 8 + q_sub] =
              static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
          if (q_sub == 0) {
            out_a_s8[spos * n_blk_w + g_blk] = sc_u8;
          }
        }
      }
    }
  }
}

// 3-stage zero-atomic SM121a W4A4 (MXFP4 x MXFP4) W2 pair output kernel:
//   BM=128 x BN=128 x BK=128 (2 MMA waves/barrier = 32 m16n8k64/warp/barrier), 256 threads (8 warps),
//   48 KB dynamic SMEM + 512 B static s_rs (= 49,664 B <= 50,176 B -> 2 CTAs/SM on SM121a),
//   2-bit XOR-swizzled preloaded ldmatrix_x4_b16 (W2) & ldmatrix_x2_b16 (A),
//   clean K % 128 == 64 tail pad (e.g. width=576!).
//   Writes symmetric-INT8+FP32-scale (kOutFp8=true) or BF16 (kOutFp8=false) pair buffer
//   matching k_moe_reduce_pairs_fp8_f32 / k_moe_reduce_pairs_f32 (ZERO memset, ZERO atomicAdd).
union W4A4W2PairSmem {
  struct {
    uint8_t A[3][kW4A4BM][64];     // 24576 B (XOR-swizzled: c ^ ((r >> 1) & 3))
    uint8_t W2[3][kW4A4W2BN][64];  // 24576 B
  } pipe;                          // 49152 B = 48 KB dynamic SMEM
  uint16_t out_bf16[kW4A4BM][136]; // 34816 B
  float out_f32[32][132];          // 16896 B
};

template <bool kOutFp8 = true>
__global__ void __launch_bounds__(256, 2)
k_mxfp4_prefill_w4a4_w2_pair(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                             const uint8_t* __restrict__ A_q4, const uint8_t* __restrict__ A_s8,
                             const int32_t* __restrict__ sorted_pair,
                             const MoeTile* __restrict__ tiles,
                             const int32_t* __restrict__ num_tiles,
                             void* __restrict__ w2_pair_out,
                             float* __restrict__ w2_pair_s32,
                             int width, int hidden) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  extern __shared__ __align__(128) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<W4A4W2PairSmem*>(raw_smem);
  __shared__ int32_t s_rs[kW4A4BM];  // 512 B (total SMEM = 49,664 B -> 2 CTAs/SM)

  const MoeTile tl = tiles[tile_idx];
  const int e = tl.exp_id;
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);

  if (tid < kW4A4BM) {
    s_rs[tid] = (tid < count) ? sorted_pair[tl.start + tid] : -1;
  }
  __syncthreads();

  const int n0 = static_cast<int>(blockIdx.x) * kW4A4W2BN;
  const int nb128 = (width + 127) >> 7;
  const int64_t w_row_bytes = width >> 1;
  const int64_t s_stride = width >> 5;

  // 256 threads load A[128][64B] and W2[128][64B] (2 rows/thread each)
  const int ld_r = tid >> 2;  // 0..63
  const int ld_c = tid & 3;   // 0..3
  const int swz_c0 = ld_c ^ ((ld_r >> 1) & 3);
  const int swz_c1 = ld_c ^ (((ld_r + 64) >> 1) & 3);
  const uint8_t* a_ptr0 =
      (ld_r < count) ? (A_q4 + static_cast<int64_t>(tl.start + ld_r) * w_row_bytes + ld_c * 16)
                     : nullptr;
  const uint8_t* a_ptr1 =
      (ld_r + 64 < count)
          ? (A_q4 + static_cast<int64_t>(tl.start + ld_r + 64) * w_row_bytes + ld_c * 16)
          : nullptr;

  const int g_wrow0 = n0 + ld_r;
  const int g_wrow1 = g_wrow0 + 64;
  const uint8_t* w_ptr0 =
      (g_wrow0 < hidden)
          ? (W2 + (static_cast<int64_t>(e) * hidden + g_wrow0) * w_row_bytes + ld_c * 16)
          : nullptr;
  const uint8_t* w_ptr1 =
      (g_wrow1 < hidden)
          ? (W2 + (static_cast<int64_t>(e) * hidden + g_wrow1) * w_row_bytes + ld_c * 16)
          : nullptr;

  auto issue_cp = [&](int b128, int st) {
    const int b_off = b128 * 64;
    const bool in_k = (b128 * 128 + ld_c * 32 < width);
    if (a_ptr0 != nullptr && in_k) {
      cp_async16_cg(&smem.pipe.A[st][ld_r][swz_c0 * 16], a_ptr0 + b_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.A[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (a_ptr1 != nullptr && in_k) {
      cp_async16_cg(&smem.pipe.A[st][ld_r + 64][swz_c1 * 16], a_ptr1 + b_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.A[st][ld_r + 64][swz_c1 * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (w_ptr0 != nullptr && in_k) {
      cp_async16_cg(&smem.pipe.W2[st][ld_r][swz_c0 * 16], w_ptr0 + b_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.W2[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (w_ptr1 != nullptr && in_k) {
      cp_async16_cg(&smem.pipe.W2[st][ld_r + 64][swz_c1 * 16], w_ptr1 + b_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.W2[st][ld_r + 64][swz_c1 * 16]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit_grp();
  };

  const int wid = tid >> 5;
  const int wn = wid & 1;   // 0..1 -> 64 output cols each (4 x 16 = 64, total BN = 128)
  const int wm = wid >> 1;  // 0..3 -> 32 tokens each (4 x 8 = 32, total BM = 128)
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int a_rmod = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_cmod = (lane >> 4) & 1;
  const int b_rmod = lane & 7;
  const int b_cmod = (lane >> 3) & 1;

  const int m_wbase = wm * 32;
  const int my_cnt = max(0, min(32, count - m_wbase));
  const int n_mi = (my_cnt + 7) >> 3;

  const uint8_t* s2_row_ptr[4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int gn = n0 + wn * 64 + ni * 16 + gid + (t4 == 1 ? 8 : 0);
    s2_row_ptr[ni] =
        (t4 <= 1 && gn < hidden)
            ? (S2 + (static_cast<int64_t>(e) * hidden + gn) * s_stride)
            : nullptr;
  }
  const uint8_t* as_row_ptr[4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r_loc = m_wbase + mi * 8 + gid;
    as_row_ptr[mi] =
        (t4 == 0 && r_loc < count)
            ? (A_s8 + static_cast<int64_t>(tl.start + r_loc) * s_stride)
            : nullptr;
  }

  float acc[4][4][4] = {};

  issue_cp(0, 0);
  if (nb128 > 1) issue_cp(1, 1);

  for (int b128 = 0; b128 < nb128; ++b128) {
    const int cur = b128 % 3;
    if (b128 + 1 < nb128) {
      cp_async_wait_grp<1>();
    } else {
      cp_async_wait_grp<0>();
    }
    __syncthreads();

    if (b128 + 2 < nb128) {
      issue_cp(b128 + 2, (b128 + 2) % 3);
    }

    if (n_mi > 0) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int s_col = b128 * 4 + ks * 2;
        if (ks == 1 && s_col >= s_stride) break;

        uint32_t b0[4], b1[4], sb[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (n_mi == 4 || mi < n_mi) {
            const int mr = m_wbase + mi * 8 + b_rmod;
            const int swz = (ks * 2 + b_cmod) ^ ((mr >> 1) & 3);
            ldmatrix_x2_b16(b0[mi], b1[mi], &smem.pipe.A[cur][mr][swz * 16]);
            sb[mi] = (as_row_ptr[mi] != nullptr)
                         ? static_cast<uint32_t>(
                               __ldg(reinterpret_cast<const uint16_t*>(as_row_ptr[mi] + s_col)))
                         : 0u;
          }
        }
        uint32_t a0[4], a1[4], a2[4], a3[4], sa[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int nr = wn * 64 + ni * 16 + a_rmod;
          const int swz = (ks * 2 + a_cmod) ^ ((nr >> 1) & 3);
          ldmatrix_x4_b16(a0[ni], a1[ni], a2[ni], a3[ni], &smem.pipe.W2[cur][nr][swz * 16]);
          sa[ni] = (s2_row_ptr[ni] != nullptr)
                       ? static_cast<uint32_t>(
                             __ldg(reinterpret_cast<const uint16_t*>(s2_row_ptr[ni] + s_col)))
                       : 0u;
        }
        if (n_mi == 4) {
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              sm120_mma_mxf4_2x_16864(acc[ni][mi], a0[ni], a1[ni], a2[ni], a3[ni], b0[mi], b1[mi],
                                      sa[ni], sb[mi]);
            }
          }
        } else {
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              if (mi < n_mi) {
                sm120_mma_mxf4_2x_16864(acc[ni][mi], a0[ni], a1[ni], a2[ni], a3[ni], b0[mi],
                                        b1[mi], sa[ni], sb[mi]);
              }
            }
          }
        }
      }
    }
  }
  __syncthreads();

  if constexpr (kOutFp8) {
    // Coalesced symmetric-INT8 + exact FP32 1x32 scale pair epilogue matching k_moe_reduce_pairs_fp8_f32
    uint32_t* out_q8_u32 = reinterpret_cast<uint32_t*>(w2_pair_out);
    const int q_r0 = tid >> 5;
    const int q_blk = (tid >> 3) & 3;
    const int q_sub = tid & 7;
    const int g_blk = (n0 >> 5) + q_blk;
    const int n_blk_h = hidden >> 5;
    const uint32_t sub8_mask = 0xFFu << (tid & 24);

    for (int wg = 0; wg < 4; ++wg) {
      const int wg_base = wg * 32;
      if (wg_base >= count) break;
      if (wm == wg && n_mi > 0) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int nr0 = wn * 64 + ni * 16 + gid;
          const int nr1 = nr0 + 8;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi < n_mi) {
              const int mr0 = mi * 8 + 2 * t4;
              const int mr1 = mr0 + 1;
              smem.out_f32[mr0][nr0] = acc[ni][mi][0];
              smem.out_f32[mr1][nr0] = acc[ni][mi][1];
              smem.out_f32[mr0][nr1] = acc[ni][mi][2];
              smem.out_f32[mr1][nr1] = acc[ni][mi][3];
            }
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r_in_wg = q_r0 + i * 8;
        const int r_loc = wg_base + r_in_wg;
        if (r_loc < count && g_blk < n_blk_h) {
          const int c0 = q_blk * 32 + q_sub * 4;
          const float f0 = smem.out_f32[r_in_wg][c0 + 0];
          const float f1 = smem.out_f32[r_in_wg][c0 + 1];
          const float f2 = smem.out_f32[r_in_wg][c0 + 2];
          const float f3 = smem.out_f32[r_in_wg][c0 + 3];
          float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
          am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 1, 8));
          am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 2, 8));
          am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 4, 8));
          float sc_f = 0.0f;
          float inv_sc = 0.0f;
          if (am > 0.0f) {
            sc_f = am * (1.0f / 127.0f);
            inv_sc = 127.0f / am;
          }
          const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_sc)));
          const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_sc)));
          const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_sc)));
          const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_sc)));
          const uint32_t pk =
              (static_cast<uint32_t>(q0) & 0xFFu) |
              ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
              ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
              ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
          const int64_t rs = static_cast<int64_t>(s_rs[r_loc]);
          out_q8_u32[rs * (hidden >> 2) + g_blk * 8 + q_sub] = pk;
          if (q_sub == 0) {
            w2_pair_s32[rs * n_blk_h + g_blk] = sc_f;
          }
        }
      }
      if (wg + 1 < 4) __syncthreads();
    }
    return;
  } else {
    // Coalesced BF16 pair epilogue matching k_moe_reduce_pairs_f32
    __nv_bfloat16* w2_pair_bf16 = reinterpret_cast<__nv_bfloat16*>(w2_pair_out);
    if (n_mi > 0) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int nr0 = wn * 64 + ni * 16 + gid;
        const int nr1 = nr0 + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi < n_mi) {
            const int mr0 = m_wbase + mi * 8 + 2 * t4;
            const int mr1 = mr0 + 1;
            smem.out_bf16[mr0][nr0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][0]));
            smem.out_bf16[mr1][nr0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][1]));
            smem.out_bf16[mr0][nr1] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][2]));
            smem.out_bf16[mr1][nr1] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][3]));
          }
        }
      }
    }
    __syncthreads();

    const int sr = tid >> 4;
    const int sc8 = tid & 15;
    const bool fast_vec = ((hidden & 7) == 0) && (n0 + 128 <= hidden);
    if (fast_vec) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r_loc = sr + i * 16;
        if (r_loc < count) {
          const int rs = s_rs[r_loc];
          reinterpret_cast<uint4*>(w2_pair_bf16 + static_cast<int64_t>(rs) * hidden)[(n0 >> 3) + sc8] =
              reinterpret_cast<const uint4*>(&smem.out_bf16[r_loc][0])[sc8];
        }
      }
    } else {
      const int c0 = sc8 * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r_loc = sr + i * 16;
        if (r_loc < count) {
          const int rs = s_rs[r_loc];
          uint16_t* dst =
              reinterpret_cast<uint16_t*>(w2_pair_bf16 + static_cast<int64_t>(rs) * hidden);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            if (n0 + c0 + k < hidden) dst[n0 + c0 + k] = smem.out_bf16[r_loc][c0 + k];
          }
        }
      }
    }
  }
}

// 3-stage L2-resident direct-accumulate SM121a W4A4 (MXFP4 x MXFP4) W2 BF16 kernel:
//   Templated over kColGroup in {1, 2, 4}: each CTA loops over kColGroup consecutive 128-col
//   slices, reusing the 36 KB A_q4 tile L1-hot across all kColGroup iterations (4x fewer A_q4
//   DRAM reads at kColGroup=4 while keeping 512-col out_bf16 slice 16.0 MiB <= 24 MiB GB10 L2!).
//   Grid: (max_tiles, n_col_groups) -> blockIdx.x = tile_idx varies fastest so all tiles for
//   one kColGroup*128-col slice execute back-to-back, keeping out_bf16[:, n0:n0+cg*128]
//   (8-16 MiB <= 24 MiB GB10 L2) 100% L2-resident under red.global.add.noftz.bf16x2!
//   Uses native SM90+/SM120 red.global.add.noftz.bf16x2 coalesced 128B cache-line writes.
static_assert(sizeof(W4A4W2PairSmem) + 2 * kW4A4BM * sizeof(int32_t) <= 50176,
              "W4A4 W2 direct SMEM must fit 2 CTAs/SM on SM121a");

template <int kColGroup>
__global__ void __launch_bounds__(256, 2)
k_mxfp4_prefill_w4a4_w2_direct_bf16(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                                    const uint8_t* __restrict__ A_q4,
                                    const uint8_t* __restrict__ A_s8,
                                    const int32_t* __restrict__ sorted_pair,
                                    const MoeTile* __restrict__ tiles,
                                    const int32_t* __restrict__ num_tiles,
                                    __nv_bfloat16* __restrict__ out_bf16,
                                    int top_k, int width, int hidden) {
  const int tile_idx = static_cast<int>(blockIdx.x);
  if (tile_idx >= *num_tiles) return;

  extern __shared__ __align__(128) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<W4A4W2PairSmem*>(raw_smem);
  __shared__ int32_t s_r[kW4A4BM];   // 512 B (total SMEM = 49,664 B -> 2 CTAs/SM)

  const MoeTile tl = tiles[tile_idx];
  const int e = tl.exp_id;
  const int total_count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);

  const int n0_base = static_cast<int>(blockIdx.y) * (kColGroup * kW4A4W2BN);
  const int nb128 = (width + 127) >> 7;
  const int64_t w_row_bytes = width >> 1;
  const int64_t s_stride = width >> 5;

  const int ld_r = tid >> 2;  // 0..63
  const int ld_c = tid & 3;   // 0..3
  const int swz_c0 = ld_c ^ ((ld_r >> 1) & 3);
  const int swz_c1 = ld_c ^ (((ld_r + 64) >> 1) & 3);

  const int wid = tid >> 5;
  const int wn = wid & 1;
  const int wm = wid >> 1;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int a_rmod = (lane & 7) + ((lane & 8) ? 8 : 0);
  const int a_cmod = (lane >> 4) & 1;
  const int b_rmod = lane & 7;
  const int b_cmod = (lane >> 3) & 1;

  const int m_wbase = wm * 32;
  const int er = tid >> 6;    // 0..3
  const int col2 = tid & 63;  // 0..63 (covers 128 BF16 cols)

  // Outer loop over col-group `cg`, inner loop over `m_sub`: keeps the 36 KB W2 weight tile
  // 100% L2-resident across all m_sub chunks of the same expert when mgroup > 128!
  for (int cg = 0; cg < kColGroup; ++cg) {
    const int n0 = n0_base + cg * kW4A4W2BN;
    if (n0 >= hidden) break;

    const int g_wrow0 = n0 + ld_r;
    const int g_wrow1 = g_wrow0 + 64;
    const uint8_t* w_ptr0 =
        (g_wrow0 < hidden)
            ? (W2 + (static_cast<int64_t>(e) * hidden + g_wrow0) * w_row_bytes + ld_c * 16)
            : nullptr;
    const uint8_t* w_ptr1 =
        (g_wrow1 < hidden)
            ? (W2 + (static_cast<int64_t>(e) * hidden + g_wrow1) * w_row_bytes + ld_c * 16)
            : nullptr;

    const int gn_base = n0 + wn * 64 + gid + (t4 == 1 ? 8 : 0);
    const uint8_t* s2_base_ptr =
        (t4 <= 1) ? (S2 + (static_cast<int64_t>(e) * hidden + gn_base) * s_stride) : nullptr;

    for (int m_sub = 0; m_sub < total_count; m_sub += kW4A4BM) {
      if (cg > 0 || m_sub > 0) __syncthreads();
      const int sub_start = tl.start + m_sub;
      const int count = min(kW4A4BM, total_count - m_sub);

      if (cg == 0 || total_count > kW4A4BM) {
        if (tid < kW4A4BM) {
          const int rs = (tid < count) ? sorted_pair[sub_start + tid] : -1;
          s_r[tid] = (rs >= 0) ? (rs / top_k) : -1;
        }
        __syncthreads();
      }

      const uint8_t* a_ptr0 =
          (ld_r < count) ? (A_q4 + static_cast<int64_t>(sub_start + ld_r) * w_row_bytes + ld_c * 16)
                         : nullptr;
      const uint8_t* a_ptr1 =
          (ld_r + 64 < count)
              ? (A_q4 + static_cast<int64_t>(sub_start + ld_r + 64) * w_row_bytes + ld_c * 16)
              : nullptr;

      const int my_cnt = max(0, min(32, count - m_wbase));
      const int n_mi = (my_cnt + 7) >> 3;
      const uint8_t* as_base_ptr =
          (t4 == 0) ? (A_s8 + static_cast<int64_t>(sub_start + m_wbase + gid) * s_stride) : nullptr;

      auto issue_cp = [&](int b128, int st) {
        const int b_off = b128 * 64;
        const bool in_k = (b128 * 128 + ld_c * 32 < width);
        const uint64_t a_evict_hint = (cg == kColGroup - 1) ? l2_evict_first_desc() : 0ull;
        if (a_ptr0 != nullptr && in_k) {
          cp_async16_cg_hint(&smem.pipe.A[st][ld_r][swz_c0 * 16], a_ptr0 + b_off, a_evict_hint);
        } else {
          *reinterpret_cast<uint4*>(&smem.pipe.A[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
        }
        if (a_ptr1 != nullptr && in_k) {
          cp_async16_cg_hint(&smem.pipe.A[st][ld_r + 64][swz_c1 * 16], a_ptr1 + b_off,
                             a_evict_hint);
        } else {
          *reinterpret_cast<uint4*>(&smem.pipe.A[st][ld_r + 64][swz_c1 * 16]) =
              make_uint4(0, 0, 0, 0);
        }
        const uint64_t w_evict_hint =
            (m_sub + kW4A4BM >= total_count) ? l2_evict_first_desc() : 0ull;
        if (w_ptr0 != nullptr && in_k) {
          cp_async16_cg_hint(&smem.pipe.W2[st][ld_r][swz_c0 * 16], w_ptr0 + b_off, w_evict_hint);
        } else {
          *reinterpret_cast<uint4*>(&smem.pipe.W2[st][ld_r][swz_c0 * 16]) = make_uint4(0, 0, 0, 0);
        }
        if (w_ptr1 != nullptr && in_k) {
          cp_async16_cg_hint(&smem.pipe.W2[st][ld_r + 64][swz_c1 * 16], w_ptr1 + b_off,
                             w_evict_hint);
        } else {
          *reinterpret_cast<uint4*>(&smem.pipe.W2[st][ld_r + 64][swz_c1 * 16]) =
              make_uint4(0, 0, 0, 0);
        }
        cp_async_commit_grp();
      };

      float acc[4][4][4] = {};

      issue_cp(0, 0);
      if (nb128 > 1) issue_cp(1, 1);

      for (int b128 = 0; b128 < nb128; ++b128) {
        const int cur = b128 % 3;
        if (b128 + 1 < nb128) {
          cp_async_wait_grp<1>();
        } else {
          cp_async_wait_grp<0>();
        }
        __syncthreads();

        if (b128 + 2 < nb128) {
          issue_cp(b128 + 2, (b128 + 2) % 3);
        }

        if (n_mi > 0) {
          const int s_col0 = b128 * 4;
          uint32_t sb_p[4], sa_p[4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int r_loc = m_wbase + mi * 8 + gid;
            sb_p[mi] = (as_base_ptr != nullptr && (n_mi == 4 || mi < n_mi) && r_loc < count)
                           ? load_s4_safe(as_base_ptr + static_cast<int64_t>(mi * 8) * s_stride,
                                          s_col0, static_cast<int>(s_stride))
                           : 0u;
          }
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            sa_p[ni] = (s2_base_ptr != nullptr && (gn_base + ni * 16) < hidden)
                           ? load_s4_safe(s2_base_ptr + static_cast<int64_t>(ni * 16) * s_stride,
                                          s_col0, static_cast<int>(s_stride))
                           : 0u;
          }

#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int s_col = s_col0 + ks * 2;
            if (ks == 1 && s_col >= s_stride) break;

            uint32_t b0[4], b1[4], sb[4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              if (n_mi == 4 || mi < n_mi) {
                const int mr = m_wbase + mi * 8 + b_rmod;
                const int swz = (ks * 2 + b_cmod) ^ ((mr >> 1) & 3);
                ldmatrix_x2_b16(b0[mi], b1[mi], &smem.pipe.A[cur][mr][swz * 16]);
                sb[mi] = (ks == 0) ? (sb_p[mi] & 0xFFFFu) : (sb_p[mi] >> 16);
              }
            }
            if (n_mi == 4) {
#pragma unroll
              for (int ni = 0; ni < 4; ++ni) {
                const int nr = wn * 64 + ni * 16 + a_rmod;
                const int swz = (ks * 2 + a_cmod) ^ ((nr >> 1) & 3);
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_b16(a0, a1, a2, a3, &smem.pipe.W2[cur][nr][swz * 16]);
                const uint32_t sa = (ks == 0) ? (sa_p[ni] & 0xFFFFu) : (sa_p[ni] >> 16);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                  sm120_mma_mxf4_2x_16864(acc[ni][mi], a0, a1, a2, a3, b0[mi], b1[mi], sa, sb[mi]);
                }
              }
            } else {
#pragma unroll
              for (int ni = 0; ni < 4; ++ni) {
                const int nr = wn * 64 + ni * 16 + a_rmod;
                const int swz = (ks * 2 + a_cmod) ^ ((nr >> 1) & 3);
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_b16(a0, a1, a2, a3, &smem.pipe.W2[cur][nr][swz * 16]);
                const uint32_t sa = (ks == 0) ? (sa_p[ni] & 0xFFFFu) : (sa_p[ni] >> 16);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                  if (mi < n_mi) {
                    sm120_mma_mxf4_2x_16864(acc[ni][mi], a0, a1, a2, a3, b0[mi], b1[mi], sa,
                                            sb[mi]);
                  }
                }
              }
            }
          }
        }
      }
      __syncthreads();

      // Stage acc -> smem.out_bf16
      if (n_mi > 0) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int nr0 = wn * 64 + ni * 16 + gid;
          const int nr1 = nr0 + 8;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi < n_mi) {
              const int mr0 = m_wbase + mi * 8 + 2 * t4;
              const int mr1 = mr0 + 1;
              smem.out_bf16[mr0][nr0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][0]));
              smem.out_bf16[mr1][nr0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][1]));
              smem.out_bf16[mr0][nr1] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][2]));
              smem.out_bf16[mr1][nr1] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][3]));
            }
          }
        }
      }
      __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
      if (((hidden & 7) == 0) && ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0)) {
        const int er16 = tid >> 4;   // 0..15 (16 rows per step)
        const int col8 = tid & 15;   // 0..15 (covers 128 BF16 cols = 16 x 16B)
        const int c_off8 = n0 + col8 * 8;
        if (c_off8 + 7 < hidden) {
          for (int rb = 0; rb < count; rb += 16) {
            const int r_loc = rb + er16;
            if (r_loc < count) {
              const int r_tok = s_r[r_loc];
              if (r_tok >= 0) {
                const uint4 val =
                    *reinterpret_cast<const uint4*>(&smem.out_bf16[r_loc][col8 * 8]);
                uint4* dst_ptr = reinterpret_cast<uint4*>(
                    out_bf16 + static_cast<int64_t>(r_tok) * hidden + c_off8);
                asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                             :
                             : "l"(dst_ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                             : "memory");
              }
            }
          }
        }
      } else
#endif
      {
        const int c_off = n0 + col2 * 2;
        if (c_off + 1 < hidden) {
          for (int rb = 0; rb < count; rb += 4) {
            const int r_loc = rb + er;
            if (r_loc < count) {
              const int r_tok = s_r[r_loc];
              if (r_tok >= 0) {
                const uint32_t val_u32 =
                    *reinterpret_cast<const uint32_t*>(&smem.out_bf16[r_loc][col2 * 2]);
                __nv_bfloat162* dst_ptr = reinterpret_cast<__nv_bfloat162*>(
                    out_bf16 + static_cast<int64_t>(r_tok) * hidden + c_off);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" : : "l"(dst_ptr), "r"(val_u32)
                             : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                __nv_bfloat162 v2;
                memcpy(&v2, &val_u32, sizeof(v2));
                atomicAdd(dst_ptr, v2);
#else
                (void)dst_ptr;
                (void)val_u32;
#endif
              }
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// 4E. Native Blackwell SM120a/SM121a W4A8 (MXFP4 Weights x MXFP8 Activations) Prefill MoE
//     Uses mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.e2m1.e4m3
//     - 2-stage cp.async.cg staging of BOTH weights AND activations in SMEM (zero __ldg stalls!)
//     - W13: BM=128 x BN=64 x BK=64, fused SwiGLU*wt + MXFP8 (E4M3 + UE8M0 1x32) epilogue
//     - W2:  BM=128 x BN=128 x BK=64, ZERO atomics -> coalesced uint4 BF16 pair buffer
//     - Reduce: coalesced BF16 pair reduction writing out_f32 directly (skips cudaMemsetAsync!)
// ============================================================================

__global__ void __launch_bounds__(256, 2)
k_mxfp4_prefill_w4a8_w13_swiglu(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
                                const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
                                const uint8_t* __restrict__ X_q8, const uint8_t* __restrict__ X_s8,
                                const float* __restrict__ wts,
                                const int32_t* __restrict__ sorted_pair,
                                const MoeTile* __restrict__ tiles,
                                const int32_t* __restrict__ num_tiles,
                                uint32_t* __restrict__ out_a_q8_u32,
                                uint8_t* __restrict__ out_a_s8,
                                int slots, int top_k, int width, int hidden, float swiglu_limit) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  __shared__ int32_t s_r[kW4A8BM];
  __shared__ int32_t s_rs[kW4A8BM];
  __shared__ float s_wt[kW4A8BM];
  __shared__ alignas(128) union {
    struct {
      uint8_t X[3][kW4A8BM][64];        // 24576 B (3-stage XOR-swizzled 16B chunks for ldmatrix_x2)
      uint32_t W1[3][kW4A8W13BN][12];   // 9216 B (32B E2M1 data + 16B pad -> 0 bank conflicts)
      uint32_t W3[3][kW4A8W13BN][12];   // 9216 B
      uint8_t Xs[3][kW4A8BM][2];        // 768 B
      uint8_t S1[3][kW4A8W13BN][2];     // 384 B
      uint8_t S3[3][kW4A8W13BN][2];     // 384 B
    } pipe;
    float out_f32[16][65];              // 4160 B
  } smem;

  const MoeTile tl = tiles[tile_idx];
  const int e = tl.exp_id;
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);

  if (tid < kW4A8BM) {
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

  const int n0 = static_cast<int>(blockIdx.x) * kW4A8W13BN;
  const int nb64 = hidden >> 6;
  const int64_t w_row_bytes = hidden >> 1;
  const int64_t s_stride = hidden >> 5;

  // Activation cp.async descriptors: 256 threads load 128 rows x 4 uint4 (2 rows/thread)
  const int ld_xm = tid >> 2;  // 0..63
  const int ld_xc = tid & 3;   // 0..3
  const int swz_x = ld_xc ^ ((ld_xm >> 1) & 3);
  const int r0_x = s_r[ld_xm];
  const int r1_x = s_r[ld_xm + 64];
  const uint8_t* x_ptr0 =
      (r0_x >= 0) ? (X_q8 + static_cast<int64_t>(r0_x) * hidden + ld_xc * 16) : nullptr;
  const uint8_t* x_ptr1 =
      (r1_x >= 0) ? (X_q8 + static_cast<int64_t>(r1_x) * hidden + ld_xc * 16) : nullptr;

  // Activation scale descriptor: 256 threads load 128 rows x 2 scales (1 byte/thread)
  const int xs_m = tid >> 1;   // 0..127
  const int xs_k = tid & 1;    // 0..1
  const int r_xs = s_r[xs_m];
  const uint8_t* xs_ptr =
      (r_xs >= 0) ? (X_s8 + static_cast<int64_t>(r_xs) * s_stride + xs_k) : nullptr;

  // Weight cp.async + scale descriptors: tid 0..127 -> W1/S1, tid 128..255 -> W3/S3
  const bool is_w3 = (tid >= 128);
  const int ld_wr = (tid & 127) >> 1;  // 0..63
  const int ld_wc = tid & 1;           // 0..1 (16B chunk = 32 E2M1 nibbles = 1 scale block)
  const int g_wrow = n0 + ld_wr;
  const int64_t w_idx = static_cast<int64_t>(e) * width + g_wrow;
  const uint8_t* w_ptr =
      (g_wrow < width) ? ((is_w3 ? W3 : W1) + w_idx * w_row_bytes + ld_wc * 16) : nullptr;
  const uint8_t* ws_ptr =
      (g_wrow < width) ? ((is_w3 ? S3 : S1) + w_idx * s_stride + ld_wc) : nullptr;

  auto issue_cp = [&](int b64, int st) {
    const int k_off = b64 * 64;
    if (x_ptr0 != nullptr) {
      cp_async16_cg(&smem.pipe.X[st][ld_xm][swz_x * 16], x_ptr0 + k_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.X[st][ld_xm][swz_x * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (x_ptr1 != nullptr) {
      cp_async16_cg(&smem.pipe.X[st][ld_xm + 64][swz_x * 16], x_ptr1 + k_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.X[st][ld_xm + 64][swz_x * 16]) = make_uint4(0, 0, 0, 0);
    }
    void* dst_w = is_w3 ? static_cast<void*>(&smem.pipe.W3[st][ld_wr][ld_wc * 4])
                        : static_cast<void*>(&smem.pipe.W1[st][ld_wr][ld_wc * 4]);
    if (w_ptr != nullptr) {
      cp_async16_cg(dst_w, w_ptr + b64 * 32);
    } else {
      *reinterpret_cast<uint4*>(dst_w) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit_grp();
  };
  auto load_xs = [&](int b64) -> uint8_t {
    return (xs_ptr != nullptr) ? __ldg(xs_ptr + b64 * 2) : 127u;
  };
  auto load_ws = [&](int b64) -> uint8_t {
    return (ws_ptr != nullptr) ? __ldg(ws_ptr + b64 * 2) : 127u;
  };
  auto store_scales = [&](int st, uint8_t v_xs, uint8_t v_ws) {
    smem.pipe.Xs[st][xs_m][xs_k] = v_xs;
    if (is_w3) {
      smem.pipe.S3[st][ld_wr][ld_wc] = v_ws;
    } else {
      smem.pipe.S1[st][ld_wr][ld_wc] = v_ws;
    }
  };

  const int wid = tid >> 5;
  const int wn = wid & 3;    // 0..3 -> 64 output cols (4 x 16)
  const int wm = wid >> 2;   // 0..1 -> 64 tokens each (total BM = 128)
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int t4_w = t4 >> 1;
  const bool t4_half = (t4 & 1) != 0;
  const int b_rmod = lane & 7;
  const int b_cmod = (lane >> 3) & 1;

  const int r0_loc = wn * 16 + gid;
  const int r1_loc = r0_loc + 8;
  const int m_wbase = wm * 64;
  const int my_cnt = max(0, min(64, count - m_wbase));
  const int n_mi = (my_cnt + 7) >> 3;
  const int max_n_mi = (min(64, count) + 7) >> 3;

  float g_acc[8][4] = {};
  float u_acc[8][4] = {};

  issue_cp(0, 0);
  uint8_t p_xs0 = load_xs(0), p_ws0 = load_ws(0);
  uint8_t p_xs1 = 127u, p_ws1 = 127u;
  if (nb64 > 1) {
    issue_cp(1, 1);
    p_xs1 = load_xs(1);
    p_ws1 = load_ws(1);
  }
  store_scales(0, p_xs0, p_ws0);
  if (nb64 > 1) store_scales(1, p_xs1, p_ws1);

  for (int b64 = 0; b64 < nb64; ++b64) {
    const int cur = b64 % 3;
    if (b64 + 1 < nb64) {
      cp_async_wait_grp<1>();
    } else {
      cp_async_wait_grp<0>();
    }
    __syncthreads();

    const bool has_next2 = (b64 + 2 < nb64);
    const int nxt2 = (b64 + 2) % 3;
    uint8_t reg_xs = 127u, reg_ws = 127u;
    if (has_next2) {
      issue_cp(b64 + 2, nxt2);
      reg_xs = load_xs(b64 + 2);
      reg_ws = load_ws(b64 + 2);
    }

    if (n_mi == 8) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int w_k0 = ks * 4 + t4_w;
        const int w_k1 = w_k0 + 2;
        const uint32_t a1_0 = unpack_e2m1x4_to_b8(smem.pipe.W1[cur][r0_loc][w_k0], t4_half);
        const uint32_t a1_1 = unpack_e2m1x4_to_b8(smem.pipe.W1[cur][r1_loc][w_k0], t4_half);
        const uint32_t a1_2 = unpack_e2m1x4_to_b8(smem.pipe.W1[cur][r0_loc][w_k1], t4_half);
        const uint32_t a1_3 = unpack_e2m1x4_to_b8(smem.pipe.W1[cur][r1_loc][w_k1], t4_half);
        const uint32_t sa1 =
            (t4 == 0) ? static_cast<uint32_t>(smem.pipe.S1[cur][r0_loc][ks])
                      : ((t4 == 1) ? static_cast<uint32_t>(smem.pipe.S1[cur][r1_loc][ks]) : 0u);

        const uint32_t a3_0 = unpack_e2m1x4_to_b8(smem.pipe.W3[cur][r0_loc][w_k0], t4_half);
        const uint32_t a3_1 = unpack_e2m1x4_to_b8(smem.pipe.W3[cur][r1_loc][w_k0], t4_half);
        const uint32_t a3_2 = unpack_e2m1x4_to_b8(smem.pipe.W3[cur][r0_loc][w_k1], t4_half);
        const uint32_t a3_3 = unpack_e2m1x4_to_b8(smem.pipe.W3[cur][r1_loc][w_k1], t4_half);
        const uint32_t sa3 =
            (t4 == 0) ? static_cast<uint32_t>(smem.pipe.S3[cur][r0_loc][ks])
                      : ((t4 == 1) ? static_cast<uint32_t>(smem.pipe.S3[cur][r1_loc][ks]) : 0u);

        uint32_t b0_c, b1_c, sb_c;
        {
          const int mr_ld = m_wbase + b_rmod;
          const int swz = (ks * 2 + b_cmod) ^ ((mr_ld >> 1) & 3);
          ldmatrix_x2_b16(b0_c, b1_c, &smem.pipe.X[cur][mr_ld][swz * 16]);
          sb_c = (t4 == 0) ? static_cast<uint32_t>(smem.pipe.Xs[cur][m_wbase + gid][ks]) : 0u;
        }
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
          uint32_t b0_n = 0u, b1_n = 0u, sb_n = 0u;
          if (mi + 1 < 8) {
            const int mr_ld = m_wbase + (mi + 1) * 8 + b_rmod;
            const int swz = (ks * 2 + b_cmod) ^ ((mr_ld >> 1) & 3);
            ldmatrix_x2_b16(b0_n, b1_n, &smem.pipe.X[cur][mr_ld][swz * 16]);
            sb_n = (t4 == 0)
                       ? static_cast<uint32_t>(smem.pipe.Xs[cur][m_wbase + (mi + 1) * 8 + gid][ks])
                       : 0u;
          }
          sm120_mma_mxf4f8_1x_16832(g_acc[mi], a1_0, a1_1, a1_2, a1_3, b0_c, b1_c, sa1, sb_c);
          sm120_mma_mxf4f8_1x_16832(u_acc[mi], a3_0, a3_1, a3_2, a3_3, b0_c, b1_c, sa3, sb_c);
          b0_c = b0_n;
          b1_c = b1_n;
          sb_c = sb_n;
        }
      }
    } else if (n_mi > 0) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int w_k0 = ks * 4 + t4_w;
        const int w_k1 = w_k0 + 2;
        const uint32_t a1_0 = unpack_e2m1x4_to_b8(smem.pipe.W1[cur][r0_loc][w_k0], t4_half);
        const uint32_t a1_1 = unpack_e2m1x4_to_b8(smem.pipe.W1[cur][r1_loc][w_k0], t4_half);
        const uint32_t a1_2 = unpack_e2m1x4_to_b8(smem.pipe.W1[cur][r0_loc][w_k1], t4_half);
        const uint32_t a1_3 = unpack_e2m1x4_to_b8(smem.pipe.W1[cur][r1_loc][w_k1], t4_half);
        const uint32_t sa1 =
            (t4 == 0) ? static_cast<uint32_t>(smem.pipe.S1[cur][r0_loc][ks])
                      : ((t4 == 1) ? static_cast<uint32_t>(smem.pipe.S1[cur][r1_loc][ks]) : 0u);

        const uint32_t a3_0 = unpack_e2m1x4_to_b8(smem.pipe.W3[cur][r0_loc][w_k0], t4_half);
        const uint32_t a3_1 = unpack_e2m1x4_to_b8(smem.pipe.W3[cur][r1_loc][w_k0], t4_half);
        const uint32_t a3_2 = unpack_e2m1x4_to_b8(smem.pipe.W3[cur][r0_loc][w_k1], t4_half);
        const uint32_t a3_3 = unpack_e2m1x4_to_b8(smem.pipe.W3[cur][r1_loc][w_k1], t4_half);
        const uint32_t sa3 =
            (t4 == 0) ? static_cast<uint32_t>(smem.pipe.S3[cur][r0_loc][ks])
                      : ((t4 == 1) ? static_cast<uint32_t>(smem.pipe.S3[cur][r1_loc][ks]) : 0u);

#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
          if (mi >= n_mi) break;
          const int mr_ld = m_wbase + mi * 8 + b_rmod;
          const int swz = (ks * 2 + b_cmod) ^ ((mr_ld >> 1) & 3);
          uint32_t b0, b1;
          ldmatrix_x2_b16(b0, b1, &smem.pipe.X[cur][mr_ld][swz * 16]);
          const uint32_t sb =
              (t4 == 0) ? static_cast<uint32_t>(smem.pipe.Xs[cur][m_wbase + mi * 8 + gid][ks]) : 0u;
          sm120_mma_mxf4f8_1x_16832(g_acc[mi], a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, sb);
          sm120_mma_mxf4f8_1x_16832(u_acc[mi], a3_0, a3_1, a3_2, a3_3, b0, b1, sa3, sb);
        }
      }
    }

    if (has_next2) {
      store_scales(nxt2, reg_xs, reg_ws);
    }
  }

  // Fused SwiGLU * wt + MXFP8 (E4M3 + UE8M0 1x32) epilogue reusing smem.out_f32[16][65].
  const int q_ml = tid >> 4;          // 0..15 (8 from wm=0, 8 from wm=1)
  const int q_blk = (tid >> 3) & 1;   // 0..1 (two 32-elem blocks per 64 cols)
  const int q_sub = tid & 7;          // 0..7 (8 threads x 4 elems = 32 elems)
  const int g_blk = (n0 >> 5) + q_blk;
  const int n_blk_w = width >> 5;

#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    if (mi >= max_n_mi) break;
    const int m0 = m_wbase + mi * 8 + 2 * t4;
    const int m1 = m0 + 1;
    const float wt0 = (m0 < count) ? s_wt[m0] : 0.0f;
    const float wt1 = (m1 < count) ? s_wt[m1] : 0.0f;
    __syncthreads();
    if (mi < n_mi) {
      smem.out_f32[wm * 8 + 2 * t4][r0_loc] =
          swiglu_f32(g_acc[mi][0], u_acc[mi][0], swiglu_limit) * wt0;
      smem.out_f32[wm * 8 + 2 * t4 + 1][r0_loc] =
          swiglu_f32(g_acc[mi][1], u_acc[mi][1], swiglu_limit) * wt1;
      smem.out_f32[wm * 8 + 2 * t4][r1_loc] =
          swiglu_f32(g_acc[mi][2], u_acc[mi][2], swiglu_limit) * wt0;
      smem.out_f32[wm * 8 + 2 * t4 + 1][r1_loc] =
          swiglu_f32(g_acc[mi][3], u_acc[mi][3], swiglu_limit) * wt1;
    }
    __syncthreads();
    const int mg = (q_ml < 8) ? (mi * 8 + q_ml) : (64 + mi * 8 + (q_ml - 8));
    if (mg < count && g_blk < n_blk_w) {
      const int c0 = q_blk * 32 + q_sub * 4;
      const float f0 = smem.out_f32[q_ml][c0 + 0];
      const float f1 = smem.out_f32[q_ml][c0 + 1];
      const float f2 = smem.out_f32[q_ml][c0 + 2];
      const float f3 = smem.out_f32[q_ml][c0 + 3];
      float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
      const uint32_t sub8_mask = 0xFFu << (tid & 24);
      am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 1, 8));
      am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 2, 8));
      am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 4, 8));
      uint8_t sc_u8;
      float inv_sc;
      if (am == 0.0f) {
        sc_u8 = 127u;
        inv_sc = 0.0f;
      } else {
        const uint32_t bits = __float_as_uint(am * (1.0f / 448.0f));
        int exp = static_cast<int>((bits + 0x007FFFFFu) >> 23);
        exp = max(1, min(254, exp));
        sc_u8 = static_cast<uint8_t>(exp);
        inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
      }
      const uint16_t p0 = cvt_f32x2_e4m3x2(f0 * inv_sc, f1 * inv_sc);
      const uint16_t p1 = cvt_f32x2_e4m3x2(f2 * inv_sc, f3 * inv_sc);
      const int64_t rs = static_cast<int64_t>(s_rs[mg]);
      out_a_q8_u32[rs * (width >> 2) + g_blk * 8 + q_sub] =
          static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      if (q_sub == 0) {
        out_a_s8[rs * n_blk_w + g_blk] = sc_u8;
      }
    }
  }
}

template <bool kOutFp8 = false>
__global__ void __launch_bounds__(256, 2)
k_mxfp4_prefill_w4a8_w2_pair(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                             const uint8_t* __restrict__ A_q8, const uint8_t* __restrict__ A_s8,
                             const int32_t* __restrict__ sorted_pair,
                             const MoeTile* __restrict__ tiles,
                             const int32_t* __restrict__ num_tiles,
                             void* __restrict__ w2_pair_out,
                             float* __restrict__ w2_pair_s32,
                             int width, int hidden) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  __shared__ int32_t s_rs[kW4A8BM];
  __shared__ alignas(128) union {
    struct {
      uint8_t A[3][kW4A8BM][64];        // 24576 B (3-stage XOR-swizzled 16B chunks for ldmatrix_x2)
      uint32_t W2[3][kW4A8W2BN][12];    // 18432 B (32B E2M1 data + 16B pad -> 0 bank conflicts)
      uint8_t As[3][kW4A8BM][2];        // 768 B
      uint8_t S2[3][kW4A8W2BN][2];      // 768 B
    } pipe;
    uint16_t out_bf16[kW4A8BM][136];    // 34816 B (17*16B stride -> 0 bank conflicts + 16B aligned)
    float out_f32[32][132];             // 16896 B (4 passes x 32 rows for FP8 1x32 epilogue)
  } smem;

  const MoeTile tl = tiles[tile_idx];
  const int e = tl.exp_id;
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);

  if (tid < kW4A8BM) {
    s_rs[tid] = (tid < count) ? sorted_pair[tl.start + tid] : -1;
  }
  __syncthreads();

  const int n0 = static_cast<int>(blockIdx.x) * kW4A8W2BN;
  const int nb64 = width >> 6;
  const int64_t w_row_bytes = width >> 1;
  const int64_t s_stride = width >> 5;

  // Activation cp.async descriptors: 256 threads load 128 rows x 4 uint4 (2 rows/thread)
  const int ld_am = tid >> 2;  // 0..63
  const int ld_ac = tid & 3;   // 0..3
  const int swz_a = ld_ac ^ ((ld_am >> 1) & 3);
  const int rs0 = s_rs[ld_am];
  const int rs1 = s_rs[ld_am + 64];
  const uint8_t* a_ptr0 =
      (rs0 >= 0) ? (A_q8 + static_cast<int64_t>(rs0) * width + ld_ac * 16) : nullptr;
  const uint8_t* a_ptr1 =
      (rs1 >= 0) ? (A_q8 + static_cast<int64_t>(rs1) * width + ld_ac * 16) : nullptr;

  // Activation scale descriptor: 256 threads load 128 rows x 2 scales
  const int as_m = tid >> 1;   // 0..127
  const int as_k = tid & 1;    // 0..1
  const int rs_as = s_rs[as_m];
  const uint8_t* as_ptr =
      (rs_as >= 0) ? (A_s8 + static_cast<int64_t>(rs_as) * s_stride + as_k) : nullptr;

  // Weight cp.async + scale descriptors: 256 threads load 128 rows x 2 uint4 (1 chunk/thread)
  const int ld_wr = tid >> 1;  // 0..127
  const int ld_wc = tid & 1;   // 0..1
  const int g_wrow = n0 + ld_wr;
  const int64_t w_idx = static_cast<int64_t>(e) * hidden + g_wrow;
  const uint8_t* w_ptr =
      (g_wrow < hidden) ? (W2 + w_idx * w_row_bytes + ld_wc * 16) : nullptr;
  const uint8_t* ws_ptr =
      (g_wrow < hidden) ? (S2 + w_idx * s_stride + ld_wc) : nullptr;

  auto issue_cp = [&](int b64, int st) {
    const int k_off = b64 * 64;
    if (a_ptr0 != nullptr) {
      cp_async16_cg(&smem.pipe.A[st][ld_am][swz_a * 16], a_ptr0 + k_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.A[st][ld_am][swz_a * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (a_ptr1 != nullptr) {
      cp_async16_cg(&smem.pipe.A[st][ld_am + 64][swz_a * 16], a_ptr1 + k_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.A[st][ld_am + 64][swz_a * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (w_ptr != nullptr) {
      cp_async16_cg(&smem.pipe.W2[st][ld_wr][ld_wc * 4], w_ptr + b64 * 32);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.W2[st][ld_wr][ld_wc * 4]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit_grp();
  };
  auto load_as = [&](int b64) -> uint8_t {
    return (as_ptr != nullptr) ? __ldg(as_ptr + b64 * 2) : 127u;
  };
  auto load_ws = [&](int b64) -> uint8_t {
    return (ws_ptr != nullptr) ? __ldg(ws_ptr + b64 * 2) : 127u;
  };
  auto store_scales = [&](int st, uint8_t v_as, uint8_t v_ws) {
    smem.pipe.As[st][as_m][as_k] = v_as;
    smem.pipe.S2[st][ld_wr][ld_wc] = v_ws;
  };

  const int wid = tid >> 5;
  const int wn = wid & 1;    // 0..1 -> 64 output cols each (4 x 16 = 64, total BN = 128)
  const int wm = wid >> 1;   // 0..3 -> 32 tokens each (4 x 8 = 32, total BM = 128)
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int t4_w = t4 >> 1;
  const bool t4_half = (t4 & 1) != 0;
  const int b_rmod = lane & 7;
  const int b_cmod = (lane >> 3) & 1;

  const int m_wbase = wm * 32;
  const int my_cnt = max(0, min(32, count - m_wbase));
  const int n_mi = (my_cnt + 7) >> 3;

  float acc[4][4][4] = {};

  issue_cp(0, 0);
  uint8_t p_as0 = load_as(0), p_ws0 = load_ws(0);
  uint8_t p_as1 = 127u, p_ws1 = 127u;
  if (nb64 > 1) {
    issue_cp(1, 1);
    p_as1 = load_as(1);
    p_ws1 = load_ws(1);
  }
  store_scales(0, p_as0, p_ws0);
  if (nb64 > 1) store_scales(1, p_as1, p_ws1);

  for (int b64 = 0; b64 < nb64; ++b64) {
    const int cur = b64 % 3;
    if (b64 + 1 < nb64) {
      cp_async_wait_grp<1>();
    } else {
      cp_async_wait_grp<0>();
    }
    __syncthreads();

    const bool has_next2 = (b64 + 2 < nb64);
    const int nxt2 = (b64 + 2) % 3;
    uint8_t reg_as = 127u, reg_ws = 127u;
    if (has_next2) {
      issue_cp(b64 + 2, nxt2);
      reg_as = load_as(b64 + 2);
      reg_ws = load_ws(b64 + 2);
    }

    if (n_mi == 4) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t b0[4], b1[4], sb[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int mr_ld = m_wbase + mi * 8 + b_rmod;
          const int swz = (ks * 2 + b_cmod) ^ ((mr_ld >> 1) & 3);
          ldmatrix_x2_b16(b0[mi], b1[mi], &smem.pipe.A[cur][mr_ld][swz * 16]);
          sb[mi] =
              (t4 == 0) ? static_cast<uint32_t>(smem.pipe.As[cur][m_wbase + mi * 8 + gid][ks]) : 0u;
        }
        const int w_k0 = ks * 4 + t4_w;
        const int w_k1 = w_k0 + 2;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int r0_loc = wn * 64 + ni * 16 + gid;
          const int r1_loc = r0_loc + 8;
          const uint32_t a0 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r0_loc][w_k0], t4_half);
          const uint32_t a1 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r1_loc][w_k0], t4_half);
          const uint32_t a2 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r0_loc][w_k1], t4_half);
          const uint32_t a3 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r1_loc][w_k1], t4_half);
          const uint32_t sa =
              (t4 == 0) ? static_cast<uint32_t>(smem.pipe.S2[cur][r0_loc][ks])
                        : ((t4 == 1) ? static_cast<uint32_t>(smem.pipe.S2[cur][r1_loc][ks]) : 0u);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            sm120_mma_mxf4f8_1x_16832(acc[ni][mi], a0, a1, a2, a3, b0[mi], b1[mi], sa, sb[mi]);
          }
        }
      }
    } else if (n_mi > 0) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t b0[4], b1[4], sb[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi < n_mi) {
            const int mr_ld = m_wbase + mi * 8 + b_rmod;
            const int swz = (ks * 2 + b_cmod) ^ ((mr_ld >> 1) & 3);
            ldmatrix_x2_b16(b0[mi], b1[mi], &smem.pipe.A[cur][mr_ld][swz * 16]);
            sb[mi] =
                (t4 == 0) ? static_cast<uint32_t>(smem.pipe.As[cur][m_wbase + mi * 8 + gid][ks]) : 0u;
          }
        }
        const int w_k0 = ks * 4 + t4_w;
        const int w_k1 = w_k0 + 2;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int r0_loc = wn * 64 + ni * 16 + gid;
          const int r1_loc = r0_loc + 8;
          const uint32_t a0 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r0_loc][w_k0], t4_half);
          const uint32_t a1 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r1_loc][w_k0], t4_half);
          const uint32_t a2 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r0_loc][w_k1], t4_half);
          const uint32_t a3 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r1_loc][w_k1], t4_half);
          const uint32_t sa =
              (t4 == 0) ? static_cast<uint32_t>(smem.pipe.S2[cur][r0_loc][ks])
                        : ((t4 == 1) ? static_cast<uint32_t>(smem.pipe.S2[cur][r1_loc][ks]) : 0u);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi < n_mi) {
              sm120_mma_mxf4f8_1x_16832(acc[ni][mi], a0, a1, a2, a3, b0[mi], b1[mi], sa, sb[mi]);
            }
          }
        }
      }
    }

    if (has_next2) {
      store_scales(nxt2, reg_as, reg_ws);
    }
  }
  __syncthreads();

  if constexpr (kOutFp8) {
    // Coalesced FP8 E4M3 + UE8M0 1x32 pair epilogue (halves DRAM traffic vs BF16 pair buffer!)
    uint32_t* out_q8_u32 = reinterpret_cast<uint32_t*>(w2_pair_out);
    const int q_r0 = tid >> 5;       // 0..7 (8 rows in parallel)
    const int q_blk = (tid >> 3) & 3;  // 0..3 (four 32-elem blocks across 128 cols)
    const int q_sub = tid & 7;         // 0..7 (8 threads x 4 elems = 32 elems)
    const int g_blk = (n0 >> 5) + q_blk;
    const int n_blk_h = hidden >> 5;
    const uint32_t sub8_mask = 0xFFu << (tid & 24);

    for (int wg = 0; wg < 4; ++wg) {
      const int wg_base = wg * 32;
      if (wg_base >= count) break;
      if (wm == wg && n_mi > 0) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int nr0 = wn * 64 + ni * 16 + gid;
          const int nr1 = nr0 + 8;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi < n_mi) {
              const int mr0 = mi * 8 + 2 * t4;
              const int mr1 = mr0 + 1;
              smem.out_f32[mr0][nr0] = acc[ni][mi][0];
              smem.out_f32[mr1][nr0] = acc[ni][mi][1];
              smem.out_f32[mr0][nr1] = acc[ni][mi][2];
              smem.out_f32[mr1][nr1] = acc[ni][mi][3];
            }
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r_in_wg = q_r0 + i * 8;
        const int r_loc = wg_base + r_in_wg;
        if (r_loc < count && g_blk < n_blk_h) {
          const int c0 = q_blk * 32 + q_sub * 4;
          const float f0 = smem.out_f32[r_in_wg][c0 + 0];
          const float f1 = smem.out_f32[r_in_wg][c0 + 1];
          const float f2 = smem.out_f32[r_in_wg][c0 + 2];
          const float f3 = smem.out_f32[r_in_wg][c0 + 3];
          float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
          am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 1, 8));
          am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 2, 8));
          am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 4, 8));
          float sc_f = 0.0f;
          float inv_sc = 0.0f;
          if (am > 0.0f) {
            sc_f = am * (1.0f / 127.0f);
            inv_sc = 127.0f / am;
          }
          const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_sc)));
          const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_sc)));
          const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_sc)));
          const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_sc)));
          const uint32_t pk =
              (static_cast<uint32_t>(q0) & 0xFFu) |
              ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
              ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
              ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
          const int64_t rs = static_cast<int64_t>(s_rs[r_loc]);
          out_q8_u32[rs * (hidden >> 2) + g_blk * 8 + q_sub] = pk;
          if (q_sub == 0) {
            w2_pair_s32[rs * n_blk_h + g_blk] = sc_f;
          }
        }
      }
      if (wg + 1 < 4) __syncthreads();
    }
    return;
  }

  // Coalesced BF16 pair epilogue: ZERO atomicAdd!
  __nv_bfloat16* w2_pair_bf16 = reinterpret_cast<__nv_bfloat16*>(w2_pair_out);
  if (n_mi > 0) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int nr0 = wn * 64 + ni * 16 + gid;
      const int nr1 = nr0 + 8;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < n_mi) {
          const int mr0 = m_wbase + mi * 8 + 2 * t4;
          const int mr1 = mr0 + 1;
          smem.out_bf16[mr0][nr0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][0]));
          smem.out_bf16[mr1][nr0] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][1]));
          smem.out_bf16[mr0][nr1] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][2]));
          smem.out_bf16[mr1][nr1] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[ni][mi][3]));
        }
      }
    }
  }
  __syncthreads();

  const int sr = tid >> 4;   // 0..15 (16 rows at a time)
  const int sc8 = tid & 15;  // 0..15 (16 x 8 BF16 = 128 cols = 256B = 2 full cache lines!)
  const bool fast_vec = ((hidden & 7) == 0) && (n0 + 128 <= hidden);
  if (fast_vec) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_loc = sr + i * 16;
      if (r_loc < count) {
        const int rs = s_rs[r_loc];
        reinterpret_cast<uint4*>(w2_pair_bf16 + static_cast<int64_t>(rs) * hidden)[(n0 >> 3) + sc8] =
            reinterpret_cast<const uint4*>(&smem.out_bf16[r_loc][0])[sc8];
      }
    }
  } else {
    const int c0 = sc8 * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_loc = sr + i * 16;
      if (r_loc < count) {
        const int rs = s_rs[r_loc];
        uint16_t* dst =
            reinterpret_cast<uint16_t*>(w2_pair_bf16 + static_cast<int64_t>(rs) * hidden);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          if (n0 + c0 + k < hidden) dst[n0 + c0 + k] = smem.out_bf16[r_loc][c0 + k];
        }
      }
    }
  }
}

// L2-Banded Direct-Accumulate W4A8 W2 kernel:
// Same 2-stage cp.async.cg + SM120a/SM121a kind::mxf8f6f4 m16n8k32 body as
// k_mxfp4_prefill_w4a8_w2_pair, but accumulates FP32 directly into L2-warm out_f32[r, h]
// via 4 passes of 32-row bank-conflict-free smem staging + 100% coalesced warp-wide atomicAdd
// (eliminating the 1.07 GB w2_pair_bf16 DRAM write + k_moe_reduce_pairs_f32 read).
__global__ void __launch_bounds__(256, 2)
k_mxfp4_prefill_w4a8_w2_direct(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                               const uint8_t* __restrict__ A_q8, const uint8_t* __restrict__ A_s8,
                               const int32_t* __restrict__ sorted_pair,
                               const MoeTile* __restrict__ tiles,
                               const int32_t* __restrict__ num_tiles,
                               float* __restrict__ out_f32,
                               int top_k, int width, int hidden) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  __shared__ int32_t s_rs[kW4A8BM];
  __shared__ int32_t s_r[kW4A8BM];
  __shared__ alignas(128) union {
    struct {
      uint8_t A[2][kW4A8BM][64];        // 16384 B (XOR-swizzled 16B chunks for ldmatrix_x2)
      uint32_t W2[2][kW4A8W2BN][12];    // 12288 B (32B E2M1 data + 16B pad -> 0 bank conflicts)
      uint8_t As[2][kW4A8BM][2];        // 512 B
      uint8_t S2[2][kW4A8W2BN][2];      // 512 B
    } pipe;
    float out_f32[32][132];             // 16896 B (4 passes x 32 rows; stride 132 -> 0 bank conflicts)
  } smem;

  const MoeTile tl = tiles[tile_idx];
  const int e = tl.exp_id;
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);

  if (tid < kW4A8BM) {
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

  const int n0 = static_cast<int>(blockIdx.x) * kW4A8W2BN;
  const int nb64 = width >> 6;
  const int64_t w_row_bytes = width >> 1;
  const int64_t s_stride = width >> 5;

  // Activation cp.async descriptors: 256 threads load 128 rows x 4 uint4 (2 rows/thread)
  const int ld_am = tid >> 2;  // 0..63
  const int ld_ac = tid & 3;   // 0..3
  const int swz_a = ld_ac ^ ((ld_am >> 1) & 3);
  const int rs0 = s_rs[ld_am];
  const int rs1 = s_rs[ld_am + 64];
  const uint8_t* a_ptr0 =
      (rs0 >= 0) ? (A_q8 + static_cast<int64_t>(rs0) * width + ld_ac * 16) : nullptr;
  const uint8_t* a_ptr1 =
      (rs1 >= 0) ? (A_q8 + static_cast<int64_t>(rs1) * width + ld_ac * 16) : nullptr;

  // Activation scale descriptor: 256 threads load 128 rows x 2 scales
  const int as_m = tid >> 1;   // 0..127
  const int as_k = tid & 1;    // 0..1
  const int rs_as = s_rs[as_m];
  const uint8_t* as_ptr =
      (rs_as >= 0) ? (A_s8 + static_cast<int64_t>(rs_as) * s_stride + as_k) : nullptr;

  // Weight cp.async + scale descriptors: 256 threads load 128 rows x 2 uint4 (1 chunk/thread)
  const int ld_wr = tid >> 1;  // 0..127
  const int ld_wc = tid & 1;   // 0..1
  const int g_wrow = n0 + ld_wr;
  const int64_t w_idx = static_cast<int64_t>(e) * hidden + g_wrow;
  const uint8_t* w_ptr =
      (g_wrow < hidden) ? (W2 + w_idx * w_row_bytes + ld_wc * 16) : nullptr;
  const uint8_t* ws_ptr =
      (g_wrow < hidden) ? (S2 + w_idx * s_stride + ld_wc) : nullptr;

  auto issue_stage = [&](int b64, int st) {
    const int k_off = b64 * 64;
    if (a_ptr0 != nullptr) {
      cp_async16_cg(&smem.pipe.A[st][ld_am][swz_a * 16], a_ptr0 + k_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.A[st][ld_am][swz_a * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (a_ptr1 != nullptr) {
      cp_async16_cg(&smem.pipe.A[st][ld_am + 64][swz_a * 16], a_ptr1 + k_off);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.A[st][ld_am + 64][swz_a * 16]) = make_uint4(0, 0, 0, 0);
    }
    if (w_ptr != nullptr) {
      cp_async16_cg(&smem.pipe.W2[st][ld_wr][ld_wc * 4], w_ptr + b64 * 32);
    } else {
      *reinterpret_cast<uint4*>(&smem.pipe.W2[st][ld_wr][ld_wc * 4]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit_grp();

    smem.pipe.As[st][as_m][as_k] = (as_ptr != nullptr) ? __ldg(as_ptr + b64 * 2) : 127u;
    smem.pipe.S2[st][ld_wr][ld_wc] = (ws_ptr != nullptr) ? __ldg(ws_ptr + b64 * 2) : 127u;
  };

  const int wid = tid >> 5;
  const int wn = wid & 1;    // 0..1 -> 64 output cols each (4 x 16 = 64, total BN = 128)
  const int wm = wid >> 1;   // 0..3 -> 32 tokens each (4 x 8 = 32, total BM = 128)
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int t4_w = t4 >> 1;
  const bool t4_half = (t4 & 1) != 0;
  const int b_rmod = lane & 7;
  const int b_cmod = (lane >> 3) & 1;

  const int m_wbase = wm * 32;
  const int my_cnt = max(0, min(32, count - m_wbase));
  const int n_mi = (my_cnt + 7) >> 3;

  float acc[4][4][4] = {};

  issue_stage(0, 0);
  for (int b64 = 0; b64 < nb64; ++b64) {
    const int cur = b64 & 1;
    const int nxt = cur ^ 1;
    if (b64 + 1 < nb64) {
      issue_stage(b64 + 1, nxt);
      cp_async_wait_grp<1>();
    } else {
      cp_async_wait_grp<0>();
    }
    __syncthreads();

    if (n_mi > 0) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t b0[4], b1[4], sb[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi < n_mi) {
            const int mr_ld = m_wbase + mi * 8 + b_rmod;
            const int swz = (ks * 2 + b_cmod) ^ ((mr_ld >> 1) & 3);
            ldmatrix_x2_b16(b0[mi], b1[mi], &smem.pipe.A[cur][mr_ld][swz * 16]);
            sb[mi] =
                (t4 == 0) ? static_cast<uint32_t>(smem.pipe.As[cur][m_wbase + mi * 8 + gid][ks]) : 0u;
          }
        }
        const int w_k0 = ks * 4 + t4_w;
        const int w_k1 = w_k0 + 2;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int r0_loc = wn * 64 + ni * 16 + gid;
          const int r1_loc = r0_loc + 8;
          const uint32_t a0 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r0_loc][w_k0], t4_half);
          const uint32_t a1 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r1_loc][w_k0], t4_half);
          const uint32_t a2 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r0_loc][w_k1], t4_half);
          const uint32_t a3 = unpack_e2m1x4_to_b8(smem.pipe.W2[cur][r1_loc][w_k1], t4_half);
          const uint32_t sa =
              (t4 == 0) ? static_cast<uint32_t>(smem.pipe.S2[cur][r0_loc][ks])
                        : ((t4 == 1) ? static_cast<uint32_t>(smem.pipe.S2[cur][r1_loc][ks]) : 0u);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi < n_mi) {
              sm120_mma_mxf4f8_1x_16832(acc[ni][mi], a0, a1, a2, a3, b0[mi], b1[mi], sa, sb[mi]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Coalesced FP32 direct-accumulate epilogue (4 passes x 32 rows):
  //   - Staging into smem.out_f32[32][132] has 0 bank conflicts on both write and read.
  //   - 256 threads issue 2 rows x 128 consecutive cols (8 full 128B cache lines) per step
  //     with 100% coalesced warp-wide atomicAdd and zero intra-warp serialization.
  const int sr = tid >> 7;      // 0..1 (2 rows in parallel across 8 warps)
  const int c_out = tid & 127;  // 0..127 (4 warps x 32 consecutive floats per row)
  const int h_col = n0 + c_out;
  const bool h_live = (h_col < hidden);

  for (int wg = 0; wg < 4; ++wg) {
    const int wg_base = wg * 32;
    if (wg_base >= count) break;
    if (wm == wg && n_mi > 0) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int nr0 = wn * 64 + ni * 16 + gid;
        const int nr1 = nr0 + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi < n_mi) {
            const int mr0 = mi * 8 + 2 * t4;
            const int mr1 = mr0 + 1;
            smem.out_f32[mr0][nr0] = acc[ni][mi][0];
            smem.out_f32[mr1][nr0] = acc[ni][mi][1];
            smem.out_f32[mr0][nr1] = acc[ni][mi][2];
            smem.out_f32[mr1][nr1] = acc[ni][mi][3];
          }
        }
      }
    }
    __syncthreads();
    if (h_live) {
#pragma unroll 4
      for (int i = 0; i < 16; ++i) {
        const int r_in_wg = sr + i * 2;
        const int r_loc = wg_base + r_in_wg;
        if (r_loc < count) {
          const int r_tok = s_r[r_loc];
          atomicAdd(&out_f32[static_cast<int64_t>(r_tok) * hidden + h_col],
                    smem.out_f32[r_in_wg][c_out]);
        }
      }
    }
    if (wg + 1 < 4) __syncthreads();
  }
}

// Coalesced top_k pair reducer: sums w2_pair_bf16[(r*top_k + s), h] -> out[r, h] (FP32 or BF16).
// Grid: ((hidden/8 + 127) / 128, R), Block: 128 (each thread reduces 8 consecutive elements).
template <bool kOutF32>
__global__ void __launch_bounds__(128)
k_moe_reduce_pairs(const __nv_bfloat16* __restrict__ w2_pair_bf16,
                   const int32_t* __restrict__ pick,
                   void* __restrict__ out,
                   int R, int slots, int top_k, int n_routed, int hidden) {
  const int r = static_cast<int>(blockIdx.y);
  const int h8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  const int n8 = hidden >> 3;
  if (r >= R) return;

  __shared__ uint8_t s_valid[32];
  if (static_cast<int>(threadIdx.x) < top_k && static_cast<int>(threadIdx.x) < 32) {
    const int e = pick[static_cast<int64_t>(r) * slots + static_cast<int>(threadIdx.x)];
    s_valid[threadIdx.x] = (e >= 0 && e < n_routed) ? 1u : 0u;
  }
  __syncthreads();
  if (h8 >= n8) return;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const uint4* base = reinterpret_cast<const uint4*>(
      w2_pair_bf16 + static_cast<int64_t>(r) * top_k * hidden);
  for (int s = 0; s < top_k; ++s) {
    const bool valid =
        (s < 32) ? (s_valid[s] != 0u)
                 : ([&]() {
                     const int e = pick[static_cast<int64_t>(r) * slots + s];
                     return e >= 0 && e < n_routed;
                   }());
    if (valid) {
      const uint4 v = __ldg(base + static_cast<int64_t>(s) * n8 + h8);
      a0 += bf16_lo_to_f32(v.x);
      a1 += bf16_hi_to_f32(v.x);
      a2 += bf16_lo_to_f32(v.y);
      a3 += bf16_hi_to_f32(v.y);
      a4 += bf16_lo_to_f32(v.z);
      a5 += bf16_hi_to_f32(v.z);
      a6 += bf16_lo_to_f32(v.w);
      a7 += bf16_hi_to_f32(v.w);
    }
  }
  if constexpr (kOutF32) {
    float4* dst = reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<int64_t>(r) * hidden);
    dst[2 * h8 + 0] = make_float4(a0, a1, a2, a3);
    dst[2 * h8 + 1] = make_float4(a4, a5, a6, a7);
  } else {
    auto pack2 = [](float x, float y) -> uint32_t {
      const __nv_bfloat162_raw raw = __nv_bfloat162_raw(__floats2bfloat162_rn(x, y));
      return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
    };
    uint4* dst = reinterpret_cast<uint4*>(
        static_cast<__nv_bfloat16*>(out) + static_cast<int64_t>(r) * hidden);
    dst[h8] = make_uint4(pack2(a0, a1), pack2(a2, a3), pack2(a4, a5), pack2(a6, a7));
  }
}

// Coalesced top_k FP8 (symmetric-INT8 + exact FP32 1x32 scale) pair reducer: sums -> out[r, h].
// Grid: ((hidden/16 + 127) / 128, R), Block: 128 (each thread reduces 16 consecutive elements).
template <bool kOutF32>
__global__ void __launch_bounds__(128)
k_moe_reduce_pairs_fp8(const uint8_t* __restrict__ w2_pair_q8,
                       const float* __restrict__ w2_pair_s32,
                       const int32_t* __restrict__ pick,
                       void* __restrict__ out,
                       int R, int slots, int top_k, int n_routed, int hidden) {
  const int r = static_cast<int>(blockIdx.y);
  const int h16 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  const int n16 = hidden >> 4;
  const int nb32 = hidden >> 5;
  if (r >= R) return;

  __shared__ uint8_t s_valid[32];
  if (static_cast<int>(threadIdx.x) < top_k && static_cast<int>(threadIdx.x) < 32) {
    const int e = pick[static_cast<int64_t>(r) * slots + static_cast<int>(threadIdx.x)];
    s_valid[threadIdx.x] = (e >= 0 && e < n_routed) ? 1u : 0u;
  }
  __syncthreads();
  if (h16 >= n16) return;

  float a[16] = {};
  const uint4* base_q = reinterpret_cast<const uint4*>(
      w2_pair_q8 + static_cast<int64_t>(r) * top_k * hidden);
  const float* base_s = w2_pair_s32 + static_cast<int64_t>(r) * top_k * nb32;
  for (int s = 0; s < top_k; ++s) {
    const bool valid =
        (s < 32) ? (s_valid[s] != 0u)
                 : ([&]() {
                     const int e = pick[static_cast<int64_t>(r) * slots + s];
                     return e >= 0 && e < n_routed;
                   }());
    if (valid) {
      const float sc = __ldg(base_s + static_cast<int64_t>(s) * nb32 + (h16 >> 1));
      const uint4 v = __ldg(base_q + static_cast<int64_t>(s) * n16 + h16);
      auto acc4 = [&](uint32_t w, float* dst_a) {
        dst_a[0] = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), sc, dst_a[0]);
        dst_a[1] = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), sc, dst_a[1]);
        dst_a[2] = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), sc, dst_a[2]);
        dst_a[3] = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), sc, dst_a[3]);
      };
      acc4(v.x, a + 0);
      acc4(v.y, a + 4);
      acc4(v.z, a + 8);
      acc4(v.w, a + 12);
    }
  }
  if constexpr (kOutF32) {
    float4* dst = reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<int64_t>(r) * hidden);
    dst[4 * h16 + 0] = make_float4(a[0], a[1], a[2], a[3]);
    dst[4 * h16 + 1] = make_float4(a[4], a[5], a[6], a[7]);
    dst[4 * h16 + 2] = make_float4(a[8], a[9], a[10], a[11]);
    dst[4 * h16 + 3] = make_float4(a[12], a[13], a[14], a[15]);
  } else {
    auto pack2 = [](float x, float y) -> uint32_t {
      const __nv_bfloat162_raw raw = __nv_bfloat162_raw(__floats2bfloat162_rn(x, y));
      return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
    };
    uint4* dst = reinterpret_cast<uint4*>(
        static_cast<__nv_bfloat16*>(out) + static_cast<int64_t>(r) * hidden);
    dst[2 * h16 + 0] =
        make_uint4(pack2(a[0], a[1]), pack2(a[2], a[3]), pack2(a[4], a[5]), pack2(a[6], a[7]));
    dst[2 * h16 + 1] =
        make_uint4(pack2(a[8], a[9]), pack2(a[10], a[11]), pack2(a[12], a[13]), pack2(a[14], a[15]));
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

// Compact Batched Decode Tensor-Core Grouped MXFP4 MoE (BM=16 x BN=64 x BK=32, 128 threads):
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for R in [tc_moe_min_r, 63] (C4/C8
// batched decode). Processes up to 16 tokens per expert tile (avoiding kDecodeTileM=8 splits on
// hot experts) and skips the 2nd M-wave when count <= 8. 100% CUDA-graph-safe.
__global__ void __launch_bounds__(128, 2)
k_mxfp4_batched_tc_w13_swiglu(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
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

  __shared__ int32_t s_r[kBatchedTcBM];
  __shared__ int32_t s_rs[kBatchedTcBM];
  __shared__ float s_wt[kBatchedTcBM];
  __shared__ uint32_t s_X[kBatchedTcBM][33];

  const MoeTile tl = tiles[tile_idx];
  const int e = tl.exp_id;
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);

  if (tid < kBatchedTcBM) {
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
  const int nb_p = nb >> 1;
  const int64_t w_stride_u32 = hidden >> 3;
  const int64_t w_stride_u2 = hidden >> 4;
  const int64_t s_stride = nb;
  const bool w_aligned8 = ((reinterpret_cast<uintptr_t>(W1) & 7u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W3) & 7u) == 0) && ((hidden & 63) == 0);

  const int64_t idx0 = static_cast<int64_t>(e) * width + (live0 ? row0 : 0);
  const int64_t idx1 = static_cast<int64_t>(e) * width + (live1 ? row1 : 0);
  const uint32_t* w1_r0 = reinterpret_cast<const uint32_t*>(W1) + idx0 * w_stride_u32;
  const uint32_t* w1_r1 = reinterpret_cast<const uint32_t*>(W1) + idx1 * w_stride_u32;
  const uint2* w1_u2_0 = reinterpret_cast<const uint2*>(W1) + idx0 * w_stride_u2;
  const uint2* w1_u2_1 = reinterpret_cast<const uint2*>(W1) + idx1 * w_stride_u2;
  const uint8_t* s1_r0 = S1 + idx0 * s_stride;
  const uint8_t* s1_r1 = S1 + idx1 * s_stride;
  const uint32_t* w3_r0 = reinterpret_cast<const uint32_t*>(W3) + idx0 * w_stride_u32;
  const uint32_t* w3_r1 = reinterpret_cast<const uint32_t*>(W3) + idx1 * w_stride_u32;
  const uint2* w3_u2_0 = reinterpret_cast<const uint2*>(W3) + idx0 * w_stride_u2;
  const uint2* w3_u2_1 = reinterpret_cast<const uint2*>(W3) + idx1 * w_stride_u2;
  const uint8_t* s3_r0 = S3 + idx0 * s_stride;
  const uint8_t* s3_r1 = S3 + idx1 * s_stride;

  const int ld_m = tid >> 3;
  const int ld_c = tid & 7;
  const int my_r = s_r[ld_m];
  const bool x_vec16 = ((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const __nv_bfloat16* x_row_ptr =
      (my_r >= 0) ? (X + static_cast<int64_t>(my_r) * x_stride) : nullptr;
  const bool two_m = (count > 8);
  const bool ld_needed = two_m || (ld_m < 8);

  float g_acc[2][4] = {};
  float u_acc[2][4] = {};

  auto mma_blk = [&](int col_off, uint32_t pk1_0, uint32_t pk1_1, float sc1_0, float sc1_1,
                     uint32_t pk3_0, uint32_t pk3_1, float sc3_0, float sc3_1) {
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

      const int col0 = col_off + 4 * t + ks * 2;
      const int col1 = col0 + 1;
      mma_bf16_16816(g_acc[0], a1_0, a1_1, a1_2, a1_3, s_X[g][col0], s_X[g][col1]);
      mma_bf16_16816(u_acc[0], a3_0, a3_1, a3_2, a3_3, s_X[g][col0], s_X[g][col1]);
      if (two_m) {
        mma_bf16_16816(g_acc[1], a1_0, a1_1, a1_2, a1_3, s_X[8 + g][col0], s_X[8 + g][col1]);
        mma_bf16_16816(u_acc[1], a3_0, a3_1, a3_2, a3_3, s_X[8 + g][col0], s_X[8 + g][col1]);
      }
    }
  };

  for (int bp = 0; bp < nb_p; ++bp) {
    const int b0 = bp * 2;
    if (ld_needed) {
      if (x_row_ptr != nullptr) {
        if (x_vec16) {
          const uint4 xv = reinterpret_cast<const uint4*>(x_row_ptr + b0 * 32)[ld_c];
          s_X[ld_m][4 * ld_c + 0] = xv.x;
          s_X[ld_m][4 * ld_c + 1] = xv.y;
          s_X[ld_m][4 * ld_c + 2] = xv.z;
          s_X[ld_m][4 * ld_c + 3] = xv.w;
        } else {
          const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_row_ptr + b0 * 32 + ld_c * 8);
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
    }
    __syncthreads();

    uint32_t pk1_0e, pk1_0o, pk1_1e, pk1_1o, pk3_0e, pk3_0o, pk3_1e, pk3_1o;
    if (w_aligned8) {
      const uint2 u1_0 = live0 ? ld_global_nc_na_u2(w1_u2_0 + bp * 4 + t) : make_uint2(0u, 0u);
      const uint2 u1_1 = live1 ? ld_global_nc_na_u2(w1_u2_1 + bp * 4 + t) : make_uint2(0u, 0u);
      const uint2 u3_0 = live0 ? ld_global_nc_na_u2(w3_u2_0 + bp * 4 + t) : make_uint2(0u, 0u);
      const uint2 u3_1 = live1 ? ld_global_nc_na_u2(w3_u2_1 + bp * 4 + t) : make_uint2(0u, 0u);
      shfl_u2_pair(u1_0, lane, pk1_0e, pk1_0o);
      shfl_u2_pair(u1_1, lane, pk1_1e, pk1_1o);
      shfl_u2_pair(u3_0, lane, pk3_0e, pk3_0o);
      shfl_u2_pair(u3_1, lane, pk3_1e, pk3_1o);
    } else {
      pk1_0e = live0 ? ld_global_nc_na_u32(w1_r0 + b0 * 4 + t) : 0u;
      pk1_0o = live0 ? ld_global_nc_na_u32(w1_r0 + (b0 + 1) * 4 + t) : 0u;
      pk1_1e = live1 ? ld_global_nc_na_u32(w1_r1 + b0 * 4 + t) : 0u;
      pk1_1o = live1 ? ld_global_nc_na_u32(w1_r1 + (b0 + 1) * 4 + t) : 0u;
      pk3_0e = live0 ? ld_global_nc_na_u32(w3_r0 + b0 * 4 + t) : 0u;
      pk3_0o = live0 ? ld_global_nc_na_u32(w3_r0 + (b0 + 1) * 4 + t) : 0u;
      pk3_1e = live1 ? ld_global_nc_na_u32(w3_r1 + b0 * 4 + t) : 0u;
      pk3_1o = live1 ? ld_global_nc_na_u32(w3_r1 + (b0 + 1) * 4 + t) : 0u;
    }
    const float sc1_0e = live0 ? ue8m0_to_f32(ld_global_cs_u8(s1_r0 + b0)) : 0.0f;
    const float sc1_0o = live0 ? ue8m0_to_f32(ld_global_cs_u8(s1_r0 + b0 + 1)) : 0.0f;
    const float sc1_1e = live1 ? ue8m0_to_f32(ld_global_cs_u8(s1_r1 + b0)) : 0.0f;
    const float sc1_1o = live1 ? ue8m0_to_f32(ld_global_cs_u8(s1_r1 + b0 + 1)) : 0.0f;
    const float sc3_0e = live0 ? ue8m0_to_f32(ld_global_cs_u8(s3_r0 + b0)) : 0.0f;
    const float sc3_0o = live0 ? ue8m0_to_f32(ld_global_cs_u8(s3_r0 + b0 + 1)) : 0.0f;
    const float sc3_1e = live1 ? ue8m0_to_f32(ld_global_cs_u8(s3_r1 + b0)) : 0.0f;
    const float sc3_1o = live1 ? ue8m0_to_f32(ld_global_cs_u8(s3_r1 + b0 + 1)) : 0.0f;

    mma_blk(0, pk1_0e, pk1_1e, sc1_0e, sc1_1e, pk3_0e, pk3_1e, sc3_0e, sc3_1e);
    mma_blk(16, pk1_0o, pk1_1o, sc1_0o, sc1_1o, pk3_0o, pk3_1o, sc3_0o, sc3_1o);
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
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
k_mxfp4_batched_tc_w2_accum(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                            const __nv_bfloat16* __restrict__ act_in,
                            const int32_t* __restrict__ sorted_pair,
                            const MoeTile* __restrict__ tiles,
                            const int32_t* __restrict__ num_tiles,
                            float* __restrict__ out_f32,
                            int top_k, int width, int hidden) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *num_tiles) return;

  __shared__ int32_t s_r[kBatchedTcBM];
  __shared__ int32_t s_rs[kBatchedTcBM];
  __shared__ uint32_t s_A[kBatchedTcBM][33];

  const MoeTile tl = tiles[tile_idx];
  const int e = tl.exp_id;
  const int count = tl.count;
  const int tid = static_cast<int>(threadIdx.x);

  if (tid < kBatchedTcBM) {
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
  const int nb_p = nb >> 1;
  const int64_t w_stride_u32 = width >> 3;
  const int64_t w_stride_u2 = width >> 4;
  const int64_t s_stride = nb;
  const bool w_aligned8 = ((reinterpret_cast<uintptr_t>(W2) & 7u) == 0) && ((width & 63) == 0);

  const int64_t idx0 = static_cast<int64_t>(e) * hidden + (live0 ? row0 : 0);
  const int64_t idx1 = static_cast<int64_t>(e) * hidden + (live1 ? row1 : 0);
  const uint32_t* w2_r0 = reinterpret_cast<const uint32_t*>(W2) + idx0 * w_stride_u32;
  const uint32_t* w2_r1 = reinterpret_cast<const uint32_t*>(W2) + idx1 * w_stride_u32;
  const uint2* w2_u2_0 = reinterpret_cast<const uint2*>(W2) + idx0 * w_stride_u2;
  const uint2* w2_u2_1 = reinterpret_cast<const uint2*>(W2) + idx1 * w_stride_u2;
  const uint8_t* s2_r0 = S2 + idx0 * s_stride;
  const uint8_t* s2_r1 = S2 + idx1 * s_stride;

  const int ld_m = tid >> 3;
  const int ld_c = tid & 7;
  const int my_rs = s_rs[ld_m];
  const bool a_vec16 = ((reinterpret_cast<uintptr_t>(act_in) & 15u) == 0);
  const __nv_bfloat16* a_row_ptr =
      (my_rs >= 0) ? (act_in + static_cast<int64_t>(my_rs) * width) : nullptr;
  const bool two_m = (count > 8);
  const bool ld_needed = two_m || (ld_m < 8);

  float d_acc[2][4] = {};

  auto mma_blk2 = [&](int col_off, uint32_t pk2_0, uint32_t pk2_1, float sc2_0, float sc2_1) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int sh0 = ks * 16;
      const int sh1 = sh0 + 8;
      const uint32_t a2_0 = e2m1_byte_to_bf16x2((pk2_0 >> sh0) & 0xFFu, sc2_0);
      const uint32_t a2_1 = e2m1_byte_to_bf16x2((pk2_1 >> sh0) & 0xFFu, sc2_1);
      const uint32_t a2_2 = e2m1_byte_to_bf16x2((pk2_0 >> sh1) & 0xFFu, sc2_0);
      const uint32_t a2_3 = e2m1_byte_to_bf16x2((pk2_1 >> sh1) & 0xFFu, sc2_1);

      const int col0 = col_off + 4 * t + ks * 2;
      const int col1 = col0 + 1;
      mma_bf16_16816(d_acc[0], a2_0, a2_1, a2_2, a2_3, s_A[g][col0], s_A[g][col1]);
      if (two_m) {
        mma_bf16_16816(d_acc[1], a2_0, a2_1, a2_2, a2_3, s_A[8 + g][col0], s_A[8 + g][col1]);
      }
    }
  };

  for (int bp = 0; bp < nb_p; ++bp) {
    const int b0 = bp * 2;
    if (ld_needed) {
      if (a_row_ptr != nullptr) {
        if (a_vec16) {
          const uint4 av = reinterpret_cast<const uint4*>(a_row_ptr + b0 * 32)[ld_c];
          s_A[ld_m][4 * ld_c + 0] = av.x;
          s_A[ld_m][4 * ld_c + 1] = av.y;
          s_A[ld_m][4 * ld_c + 2] = av.z;
          s_A[ld_m][4 * ld_c + 3] = av.w;
        } else {
          const uint16_t* ap = reinterpret_cast<const uint16_t*>(a_row_ptr + b0 * 32 + ld_c * 8);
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
    }
    __syncthreads();

    uint32_t pk2_0e, pk2_0o, pk2_1e, pk2_1o;
    if (w_aligned8) {
      const uint2 u2_0 = live0 ? ld_global_nc_na_u2(w2_u2_0 + bp * 4 + t) : make_uint2(0u, 0u);
      const uint2 u2_1 = live1 ? ld_global_nc_na_u2(w2_u2_1 + bp * 4 + t) : make_uint2(0u, 0u);
      shfl_u2_pair(u2_0, lane, pk2_0e, pk2_0o);
      shfl_u2_pair(u2_1, lane, pk2_1e, pk2_1o);
    } else {
      pk2_0e = live0 ? ld_global_nc_na_u32(w2_r0 + b0 * 4 + t) : 0u;
      pk2_0o = live0 ? ld_global_nc_na_u32(w2_r0 + (b0 + 1) * 4 + t) : 0u;
      pk2_1e = live1 ? ld_global_nc_na_u32(w2_r1 + b0 * 4 + t) : 0u;
      pk2_1o = live1 ? ld_global_nc_na_u32(w2_r1 + (b0 + 1) * 4 + t) : 0u;
    }
    const float sc2_0e = live0 ? ue8m0_to_f32(ld_global_cs_u8(s2_r0 + b0)) : 0.0f;
    const float sc2_0o = live0 ? ue8m0_to_f32(ld_global_cs_u8(s2_r0 + b0 + 1)) : 0.0f;
    const float sc2_1e = live1 ? ue8m0_to_f32(ld_global_cs_u8(s2_r1 + b0)) : 0.0f;
    const float sc2_1o = live1 ? ue8m0_to_f32(ld_global_cs_u8(s2_r1 + b0 + 1)) : 0.0f;

    mma_blk2(0, pk2_0e, pk2_1e, sc2_0e, sc2_1e);
    mma_blk2(16, pk2_0o, pk2_1o, sc2_0o, sc2_1o);
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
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

template <int kR>
__global__ void __launch_bounds__(128)
k_fp8_shared_w2_accum_mr_s8(const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
                            const __nv_bfloat16* __restrict__ act_in,
                            float* __restrict__ out_f32,
                            int width, int hidden) {
  const int h = static_cast<int>(blockIdx.x) * 16 + (static_cast<int>(threadIdx.x) >> 3);
  const int sub = static_cast<int>(threadIdx.x) & 7;
  if (h >= hidden) return;

  const int kb = (width + 31) >> 5;
  const uint8_t* w2r = W2 + static_cast<int64_t>(h) * width;
  const uint8_t* s2r = S2 + static_cast<int64_t>(h >> 5) * kb;

  float acc[kR];
#pragma unroll
  for (int m = 0; m < kR; ++m) acc[m] = 0.0f;

  const int n16 = width >> 4;
  const uint4* w2_16 = reinterpret_cast<const uint4*>(w2r);
  for (int v = sub; v < n16; v += 8) {
    const float sc2 = ue8m0_to_f32(__ldg(s2r + (v >> 1)));
    const uint4 w2pk = __ldg(w2_16 + v);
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

#pragma unroll
  for (int m = 0; m < kR; ++m) {
    const float v = sub_sum_8(acc[m]);
    if (sub == 0) out_f32[static_cast<int64_t>(m) * hidden + h] += v;
  }
}

void launch_fp8_shared_mr(const Dsv41Experts& ex, const __nv_bfloat16* X, int64_t x_stride,
                          __nv_bfloat16* shared_act, float* out_f32, size_t r, int width,
                          int hidden, float swiglu_limit, cudaStream_t cu_s) {
  const uint32_t g1 = static_cast<uint32_t>((width + 3) / 4);
  const auto* w1 = reinterpret_cast<const uint8_t*>(ex.sh_w1.words);
  const auto* s1 = reinterpret_cast<const uint8_t*>(ex.sh_w1.scales);
  const auto* w3 = reinterpret_cast<const uint8_t*>(ex.sh_w3.words);
  const auto* s3 = reinterpret_cast<const uint8_t*>(ex.sh_w3.scales);
  const auto* w2 = reinterpret_cast<const uint8_t*>(ex.sh_w2.words);
  const auto* s2 = reinterpret_cast<const uint8_t*>(ex.sh_w2.scales);
  const bool use_w2_s8 = (width <= 1024) && ((width & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(w2) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(shared_act) & 15u) == 0);
  const uint32_t g2 = static_cast<uint32_t>(use_w2_s8 ? ((hidden + 15) / 16) : ((hidden + 3) / 4));

  for (size_t r0 = 0; r0 < r; r0 += 8) {
    const size_t cr = std::min<size_t>(8, r - r0);
    const __nv_bfloat16* xr = X + static_cast<int64_t>(r0) * x_stride;
    __nv_bfloat16* ar = shared_act + static_cast<int64_t>(r0) * width;
    float* outr = out_f32 + static_cast<int64_t>(r0) * hidden;
#define LAUNCH_SH_PAIR(K) \
    k_fp8_shared_w13_swiglu_mr<K><<<g1, 128, 0, cu_s>>>(w1, s1, w3, s3, xr, x_stride, ar, width, hidden, swiglu_limit); \
    if (use_w2_s8) k_fp8_shared_w2_accum_mr_s8<K><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden); \
    else k_fp8_shared_w2_accum_mr<K><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden);
    switch (cr) {
      case 1: LAUNCH_SH_PAIR(1); break;
      case 2: LAUNCH_SH_PAIR(2); break;
      case 3: LAUNCH_SH_PAIR(3); break;
      case 4: LAUNCH_SH_PAIR(4); break;
      case 5: LAUNCH_SH_PAIR(5); break;
      case 6: LAUNCH_SH_PAIR(6); break;
      case 7: LAUNCH_SH_PAIR(7); break;
      default: LAUNCH_SH_PAIR(8); break;
    }
#undef LAUNCH_SH_PAIR
  }
}

// ============================================================================
// 5b. Shared Expert 4.5-bpw FP16-Scale MXFP4 Decode Fast-Path (R <= 64)
// ============================================================================

template <int kR>
__global__ void __launch_bounds__(128)
k_mxfp4_f16s_shared_w13_swiglu_mr(const uint8_t* __restrict__ W1, const __half* __restrict__ S1,
                                  const uint8_t* __restrict__ W3, const __half* __restrict__ S3,
                                  const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                                  __nv_bfloat16* __restrict__ act_out,
                                  int width, int hidden, float swiglu_limit) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int j = static_cast<int>(blockIdx.x) * 4 + warp;
  if (j >= width) return;

  const int nb = hidden >> 5;
  const uint8_t* w1r = W1 + static_cast<int64_t>(j) * (hidden >> 1);
  const uint8_t* w3r = W3 + static_cast<int64_t>(j) * (hidden >> 1);
  const __half* s1r = S1 + static_cast<int64_t>(j) * nb;
  const __half* s3r = S3 + static_cast<int64_t>(j) * nb;

  float g_acc[kR], u_acc[kR];
#pragma unroll
  for (int m = 0; m < kR; ++m) {
    g_acc[m] = 0.0f;
    u_acc[m] = 0.0f;
  }

  const bool w_vec16 = ((reinterpret_cast<uintptr_t>(W1) & 15u) == 0) &&
                       ((reinterpret_cast<uintptr_t>(W3) & 15u) == 0);
  const bool x_vec16 = ((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const uint4* w1_16 = reinterpret_cast<const uint4*>(w1r);
  const uint4* w3_16 = reinterpret_cast<const uint4*>(w3r);

  for (int b = lane; b < nb; b += 32) {
    const float sc1 = __half2float(__ldg(s1r + b));
    const float sc3 = __half2float(__ldg(s3r + b));
    uint32_t w1w[4], w3w[4];
    if (w_vec16) {
      const uint4 pk1 = __ldg(w1_16 + b);
      const uint4 pk3 = __ldg(w3_16 + b);
      w1w[0] = pk1.x; w1w[1] = pk1.y; w1w[2] = pk1.z; w1w[3] = pk1.w;
      w3w[0] = pk3.x; w3w[1] = pk3.y; w3w[2] = pk3.z; w3w[3] = pk3.w;
    } else {
      const uint8_t* b1 = w1r + b * 16;
      const uint8_t* b3 = w3r + b * 16;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        w1w[q] = static_cast<uint32_t>(b1[q * 4 + 0]) | (static_cast<uint32_t>(b1[q * 4 + 1]) << 8) |
                 (static_cast<uint32_t>(b1[q * 4 + 2]) << 16) |
                 (static_cast<uint32_t>(b1[q * 4 + 3]) << 24);
        w3w[q] = static_cast<uint32_t>(b3[q * 4 + 0]) | (static_cast<uint32_t>(b3[q * 4 + 1]) << 8) |
                 (static_cast<uint32_t>(b3[q * 4 + 2]) << 16) |
                 (static_cast<uint32_t>(b3[q * 4 + 3]) << 24);
      }
    }
    float w1f[8], w3f[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8(w1w[q], sc1, w1f);
      unpack_e2m1x8(w3w[q], sc3, w3f);
#pragma unroll
      for (int m = 0; m < kR; ++m) {
        if (x_vec16) {
          const uint4 xv =
              reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * x_stride)[b * 4 + q];
          g_acc[m] = dot_bf16x8_f32(xv, w1f, g_acc[m]);
          u_acc[m] = dot_bf16x8_f32(xv, w3f, u_acc[m]);
        } else {
          const __nv_bfloat16* xp = X + static_cast<int64_t>(m) * x_stride + b * 32 + q * 8;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float xv = __bfloat162float(xp[k]);
            g_acc[m] = fmaf(w1f[k], xv, g_acc[m]);
            u_acc[m] = fmaf(w3f[k], xv, u_acc[m]);
          }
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

template <int kR, bool kAccum = true>
__global__ void __launch_bounds__(128)
k_mxfp4_f16s_shared_w2_accum_mr(const uint8_t* __restrict__ W2, const __half* __restrict__ S2,
                                const __nv_bfloat16* __restrict__ act_in,
                                float* __restrict__ out_f32, int width, int hidden) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int h = static_cast<int>(blockIdx.x) * 4 + warp;
  if (h >= hidden) return;

  const int nb = width >> 5;
  const uint8_t* w2r = W2 + static_cast<int64_t>(h) * (width >> 1);
  const __half* s2r = S2 + static_cast<int64_t>(h) * nb;

  float acc[kR];
#pragma unroll
  for (int m = 0; m < kR; ++m) acc[m] = 0.0f;

  const bool w_vec16 = ((reinterpret_cast<uintptr_t>(W2) & 15u) == 0);
  const bool a_vec16 = ((reinterpret_cast<uintptr_t>(act_in) & 15u) == 0);
  const uint4* w2_16 = reinterpret_cast<const uint4*>(w2r);

  for (int b = lane; b < nb; b += 32) {
    const float sc2 = __half2float(__ldg(s2r + b));
    uint32_t w2w[4];
    if (w_vec16) {
      const uint4 pk2 = __ldg(w2_16 + b);
      w2w[0] = pk2.x; w2w[1] = pk2.y; w2w[2] = pk2.z; w2w[3] = pk2.w;
    } else {
      const uint8_t* b2 = w2r + b * 16;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        w2w[q] = static_cast<uint32_t>(b2[q * 4 + 0]) | (static_cast<uint32_t>(b2[q * 4 + 1]) << 8) |
                 (static_cast<uint32_t>(b2[q * 4 + 2]) << 16) |
                 (static_cast<uint32_t>(b2[q * 4 + 3]) << 24);
      }
    }
    float w2f[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8(w2w[q], sc2, w2f);
#pragma unroll
      for (int m = 0; m < kR; ++m) {
        if (a_vec16) {
          const uint4 av =
              reinterpret_cast<const uint4*>(act_in + static_cast<int64_t>(m) * width)[b * 4 + q];
          acc[m] = dot_bf16x8_f32(av, w2f, acc[m]);
        } else {
          const __nv_bfloat16* ap = act_in + static_cast<int64_t>(m) * width + b * 32 + q * 8;
#pragma unroll
          for (int k = 0; k < 8; ++k) acc[m] = fmaf(w2f[k], __bfloat162float(ap[k]), acc[m]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kR; ++m) {
    const float v = warp_sum(acc[m]);
    if (lane == 0) {
      if constexpr (kAccum) {
        out_f32[static_cast<int64_t>(m) * hidden + h] += v;
      } else {
        out_f32[static_cast<int64_t>(m) * hidden + h] = v;
      }
    }
  }
}

template <int kR, bool kAccum = true>
__global__ void __launch_bounds__(128)
k_mxfp4_f16s_shared_w2_accum_mr_s8(const uint8_t* __restrict__ W2, const __half* __restrict__ S2,
                                   const __nv_bfloat16* __restrict__ act_in,
                                   float* __restrict__ out_f32, int width, int hidden) {
  const int h = static_cast<int>(blockIdx.x) * 16 + (static_cast<int>(threadIdx.x) >> 3);
  const int sub = static_cast<int>(threadIdx.x) & 7;
  if (h >= hidden) return;

  const int nb = width >> 5;
  const uint4* w2_16 = reinterpret_cast<const uint4*>(W2 + static_cast<int64_t>(h) * (width >> 1));
  const __half* s2r = S2 + static_cast<int64_t>(h) * nb;

  float acc[kR];
#pragma unroll
  for (int m = 0; m < kR; ++m) acc[m] = 0.0f;

  for (int b = sub; b < nb; b += 8) {
    const float sc2 = __half2float(__ldg(s2r + b));
    const uint4 pk2 = __ldg(w2_16 + b);
    const uint32_t w2w[4] = {pk2.x, pk2.y, pk2.z, pk2.w};
    float w2f[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_e2m1x8(w2w[q], sc2, w2f);
#pragma unroll
      for (int m = 0; m < kR; ++m) {
        const uint4 av =
            reinterpret_cast<const uint4*>(act_in + static_cast<int64_t>(m) * width)[b * 4 + q];
        acc[m] = dot_bf16x8_f32(av, w2f, acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kR; ++m) {
    const float v = sub_sum_8(acc[m]);
    if (sub == 0) {
      if constexpr (kAccum) {
        out_f32[static_cast<int64_t>(m) * hidden + h] += v;
      } else {
        out_f32[static_cast<int64_t>(m) * hidden + h] = v;
      }
    }
  }
}

// Blackwell Tensor-Core m16n8k16 W4A16 (4.5-bpw FP16-scale) Shared Expert Fused W1+W3+SwiGLU:
// Reads X[M, hidden] ONCE for both W1 and W3, outputs BF16 shared_act[M, width].
template <int kBM>
__global__ void __launch_bounds__(128, 2)
k_mxfp4_f16s_shared_tc_w13_swiglu(const uint8_t* __restrict__ W1, const __half* __restrict__ S1,
                                  const uint8_t* __restrict__ W3, const __half* __restrict__ S3,
                                  const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                                  __nv_bfloat16* __restrict__ act_out,
                                  int M, int width, int hidden, float swiglu_limit) {
  static_assert((kBM % 8) == 0 && kBM >= 16 && kBM <= 64, "kBM must be 16, 32, 48, or 64");
  constexpr int kMi = kBM / 8;
  constexpr int kXChunks = kBM * 4;

  __shared__ uint32_t s_X[kBM][17];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n0 = static_cast<int>(blockIdx.x) * 64;
  const int row0 = n0 + wid * 16 + g;
  const int row1 = row0 + 8;
  const bool live0 = (row0 < width);
  const bool live1 = (row1 < width);

  const int nb = hidden >> 5;
  const int64_t w_stride_u32 = hidden >> 3;
  const int64_t r0_i = live0 ? row0 : 0;
  const int64_t r1_i = live1 ? row1 : 0;
  const uint32_t* w1_r0 = reinterpret_cast<const uint32_t*>(W1) + r0_i * w_stride_u32;
  const uint32_t* w1_r1 = reinterpret_cast<const uint32_t*>(W1) + r1_i * w_stride_u32;
  const __half* s1_r0 = S1 + r0_i * nb;
  const __half* s1_r1 = S1 + r1_i * nb;
  const uint32_t* w3_r0 = reinterpret_cast<const uint32_t*>(W3) + r0_i * w_stride_u32;
  const uint32_t* w3_r1 = reinterpret_cast<const uint32_t*>(W3) + r1_i * w_stride_u32;
  const __half* s3_r0 = S3 + r0_i * nb;
  const __half* s3_r1 = S3 + r1_i * nb;
  const bool x_vec16 = ((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);

  float g_acc[kMi][4] = {};
  float u_acc[kMi][4] = {};

  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int idx = tid; idx < kXChunks; idx += 128) {
      const int lm = idx >> 2;
      const int lc = idx & 3;
      if (lm < M) {
        const __nv_bfloat16* xrow = X + static_cast<int64_t>(lm) * x_stride + b * 32;
        if (x_vec16) {
          const uint4 xv = reinterpret_cast<const uint4*>(xrow)[lc];
          s_X[lm][4 * lc + 0] = xv.x;
          s_X[lm][4 * lc + 1] = xv.y;
          s_X[lm][4 * lc + 2] = xv.z;
          s_X[lm][4 * lc + 3] = xv.w;
        } else {
          const uint16_t* xp = reinterpret_cast<const uint16_t*>(xrow + lc * 8);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            s_X[lm][4 * lc + q] =
                static_cast<uint32_t>(xp[2 * q]) | (static_cast<uint32_t>(xp[2 * q + 1]) << 16);
          }
        }
      } else {
        s_X[lm][4 * lc + 0] = 0u;
        s_X[lm][4 * lc + 1] = 0u;
        s_X[lm][4 * lc + 2] = 0u;
        s_X[lm][4 * lc + 3] = 0u;
      }
    }
    __syncthreads();

    const uint32_t pk1_0 = live0 ? __ldg(w1_r0 + b * 4 + t) : 0u;
    const uint32_t pk1_1 = live1 ? __ldg(w1_r1 + b * 4 + t) : 0u;
    const float sc1_0 = live0 ? __half2float(__ldg(s1_r0 + b)) : 0.0f;
    const float sc1_1 = live1 ? __half2float(__ldg(s1_r1 + b)) : 0.0f;
    const uint32_t pk3_0 = live0 ? __ldg(w3_r0 + b * 4 + t) : 0u;
    const uint32_t pk3_1 = live1 ? __ldg(w3_r1 + b * 4 + t) : 0u;
    const float sc3_0 = live0 ? __half2float(__ldg(s3_r0 + b)) : 0.0f;
    const float sc3_1 = live1 ? __half2float(__ldg(s3_r1 + b)) : 0.0f;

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
      for (int mi = 0; mi < kMi; ++mi) {
        const uint32_t b0 = s_X[mi * 8 + g][col0];
        const uint32_t b1 = s_X[mi * 8 + g][col1];
        mma_bf16_16816(g_acc[mi], a1_0, a1_1, a1_2, a1_3, b0, b1);
        mma_bf16_16816(u_acc[mi], a3_0, a3_1, a3_2, a3_3, b0, b1);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < kMi; ++mi) {
    const int m0 = mi * 8 + 2 * t;
    const int m1 = m0 + 1;
    if (m0 < M) {
      if (live0)
        act_out[static_cast<int64_t>(m0) * width + row0] =
            __float2bfloat16_rn(swiglu_f32(g_acc[mi][0], u_acc[mi][0], swiglu_limit));
      if (live1)
        act_out[static_cast<int64_t>(m0) * width + row1] =
            __float2bfloat16_rn(swiglu_f32(g_acc[mi][2], u_acc[mi][2], swiglu_limit));
    }
    if (m1 < M) {
      if (live0)
        act_out[static_cast<int64_t>(m1) * width + row0] =
            __float2bfloat16_rn(swiglu_f32(g_acc[mi][1], u_acc[mi][1], swiglu_limit));
      if (live1)
        act_out[static_cast<int64_t>(m1) * width + row1] =
            __float2bfloat16_rn(swiglu_f32(g_acc[mi][3], u_acc[mi][3], swiglu_limit));
    }
  }
}

// Zero-barrier L2-resident 4-warp Split-K Blackwell TC Shared Expert Fused W1+W3+SwiGLU:
//   BN = 16 per CTA + optional CTA-level Split-K (gridDim.y > 1) -> 144 CTAs on TP=4 W=576!
//   Reads L2-resident X[M, hidden] ONCE for both W1 and W3 with ZERO __syncthreads() in K-loop.
template <int kBM>
__global__ void __launch_bounds__(128, (kBM <= 32) ? 4 : 2)
k_mxfp4_f16s_shared_tc_w13_swiglu_sk(const uint8_t* __restrict__ W1, const __half* __restrict__ S1,
                                     const uint8_t* __restrict__ W3, const __half* __restrict__ S3,
                                     const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                                     __nv_bfloat16* __restrict__ act_out,
                                     float* __restrict__ part_g, float* __restrict__ part_u,
                                     int M, int width, int hidden, float swiglu_limit) {
  static_assert((kBM % 8) == 0 && kBM >= 8 && kBM <= 64, "kBM must be 8..64 multiple of 8");
  constexpr int kMi = kBM / 8;

  __shared__ float s_red[3][2][kMi][32][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n0 = static_cast<int>(blockIdx.x) * 16;
  const int row0 = n0 + g;
  const int row1 = row0 + 8;
  const bool live0 = (row0 < width);
  const bool live1 = (row1 < width);

  const int nb = hidden >> 5;
  const int nb_pairs = nb >> 1;
  const int split_k = static_cast<int>(gridDim.y);
  const int sk_id = static_cast<int>(blockIdx.y);
  const int bp_per = (nb_pairs + split_k - 1) / split_k;
  const int bp_start = sk_id * bp_per;
  const int bp_end = min(nb_pairs, bp_start + bp_per);
  const int64_t w_stride_u32 = hidden >> 3;
  const int64_t w_stride_u2 = hidden >> 4;
  const int64_t r0_i = live0 ? row0 : 0;
  const int64_t r1_i = live1 ? row1 : 0;
  const uint32_t* w1_r0 = reinterpret_cast<const uint32_t*>(W1) + r0_i * w_stride_u32;
  const uint32_t* w1_r1 = reinterpret_cast<const uint32_t*>(W1) + r1_i * w_stride_u32;
  const __half* s1_r0 = S1 + r0_i * nb;
  const __half* s1_r1 = S1 + r1_i * nb;
  const uint32_t* w3_r0 = reinterpret_cast<const uint32_t*>(W3) + r0_i * w_stride_u32;
  const uint32_t* w3_r1 = reinterpret_cast<const uint32_t*>(W3) + r1_i * w_stride_u32;
  const __half* s3_r0 = S3 + r0_i * nb;
  const __half* s3_r1 = S3 + r1_i * nb;
  const bool w_aligned8 = ((reinterpret_cast<uintptr_t>(W1) & 7u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W3) & 7u) == 0) && ((hidden & 15) == 0);
  const bool s_aligned4 = ((reinterpret_cast<uintptr_t>(S1) & 3u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(S3) & 3u) == 0) && ((nb & 1) == 0);
  const bool x_vec16 = ((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const bool x_vec8 = ((x_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(X) & 7u) == 0);

  float g_acc[kMi][4] = {};
  float u_acc[kMi][4] = {};

  auto run_block = [&](int b, uint32_t pk1_0, uint32_t pk1_1, float sc1_0, float sc1_1,
                       uint32_t pk3_0, uint32_t pk3_1, float sc3_0, float sc3_1) {
    const uint32_t a1_00 = e2m1_byte_to_bf16x2(pk1_0 & 0xFFu, sc1_0);
    const uint32_t a1_10 = e2m1_byte_to_bf16x2(pk1_1 & 0xFFu, sc1_1);
    const uint32_t a1_20 = e2m1_byte_to_bf16x2((pk1_0 >> 8) & 0xFFu, sc1_0);
    const uint32_t a1_30 = e2m1_byte_to_bf16x2((pk1_1 >> 8) & 0xFFu, sc1_1);
    const uint32_t a3_00 = e2m1_byte_to_bf16x2(pk3_0 & 0xFFu, sc3_0);
    const uint32_t a3_10 = e2m1_byte_to_bf16x2(pk3_1 & 0xFFu, sc3_1);
    const uint32_t a3_20 = e2m1_byte_to_bf16x2((pk3_0 >> 8) & 0xFFu, sc3_0);
    const uint32_t a3_30 = e2m1_byte_to_bf16x2((pk3_1 >> 8) & 0xFFu, sc3_1);
    const uint32_t a1_01 = e2m1_byte_to_bf16x2((pk1_0 >> 16) & 0xFFu, sc1_0);
    const uint32_t a1_11 = e2m1_byte_to_bf16x2((pk1_1 >> 16) & 0xFFu, sc1_1);
    const uint32_t a1_21 = e2m1_byte_to_bf16x2((pk1_0 >> 24) & 0xFFu, sc1_0);
    const uint32_t a1_31 = e2m1_byte_to_bf16x2((pk1_1 >> 24) & 0xFFu, sc1_1);
    const uint32_t a3_01 = e2m1_byte_to_bf16x2((pk3_0 >> 16) & 0xFFu, sc3_0);
    const uint32_t a3_11 = e2m1_byte_to_bf16x2((pk3_1 >> 16) & 0xFFu, sc3_1);
    const uint32_t a3_21 = e2m1_byte_to_bf16x2((pk3_0 >> 24) & 0xFFu, sc3_0);
    const uint32_t a3_31 = e2m1_byte_to_bf16x2((pk3_1 >> 24) & 0xFFu, sc3_1);
    const int x_col0 = b * 32 + 8 * t;
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      const int xr = mi * 8 + g;
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (xr < M) {
        const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * x_stride + x_col0;
        if (x_vec16) {
          xv = __ldg(reinterpret_cast<const uint4*>(xp));
        } else if (x_vec8) {
          const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
          const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
          xv = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
          const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
          xv.x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                 (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
          xv.y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                 (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
          xv.z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                 (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
          xv.w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                 (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
        }
      }
      mma_bf16_16816(g_acc[mi], a1_00, a1_10, a1_20, a1_30, xv.x, xv.y);
      mma_bf16_16816(u_acc[mi], a3_00, a3_10, a3_20, a3_30, xv.x, xv.y);
      mma_bf16_16816(g_acc[mi], a1_01, a1_11, a1_21, a1_31, xv.z, xv.w);
      mma_bf16_16816(u_acc[mi], a3_01, a3_11, a3_21, a3_31, xv.z, xv.w);
    }
  };

  for (int bp = bp_start + wid; bp < bp_end; bp += 4) {
    const int b0 = bp * 2;
    uint32_t pk1_0e, pk1_0o, pk1_1e, pk1_1o;
    uint32_t pk3_0e, pk3_0o, pk3_1e, pk3_1o;
    float sc1_0e, sc1_0o, sc1_1e, sc1_1o;
    float sc3_0e, sc3_0o, sc3_1e, sc3_1o;
    if (w_aligned8) {
      const uint2* w1_u2_0 = reinterpret_cast<const uint2*>(W1) + r0_i * w_stride_u2;
      const uint2* w1_u2_1 = reinterpret_cast<const uint2*>(W1) + r1_i * w_stride_u2;
      const uint2* w3_u2_0 = reinterpret_cast<const uint2*>(W3) + r0_i * w_stride_u2;
      const uint2* w3_u2_1 = reinterpret_cast<const uint2*>(W3) + r1_i * w_stride_u2;
      const uint2 u1_0 = live0 ? ld_global_nc_na_u2(w1_u2_0 + bp * 4 + t) : make_uint2(0u, 0u);
      const uint2 u1_1 = live1 ? ld_global_nc_na_u2(w1_u2_1 + bp * 4 + t) : make_uint2(0u, 0u);
      const uint2 u3_0 = live0 ? ld_global_nc_na_u2(w3_u2_0 + bp * 4 + t) : make_uint2(0u, 0u);
      const uint2 u3_1 = live1 ? ld_global_nc_na_u2(w3_u2_1 + bp * 4 + t) : make_uint2(0u, 0u);
      shfl_u2_pair(u1_0, lane, pk1_0e, pk1_0o);
      shfl_u2_pair(u1_1, lane, pk1_1e, pk1_1o);
      shfl_u2_pair(u3_0, lane, pk3_0e, pk3_0o);
      shfl_u2_pair(u3_1, lane, pk3_1e, pk3_1o);
    } else {
      pk1_0e = live0 ? ld_global_nc_na_u32(w1_r0 + b0 * 4 + t) : 0u;
      pk1_0o = live0 ? ld_global_nc_na_u32(w1_r0 + (b0 + 1) * 4 + t) : 0u;
      pk1_1e = live1 ? ld_global_nc_na_u32(w1_r1 + b0 * 4 + t) : 0u;
      pk1_1o = live1 ? ld_global_nc_na_u32(w1_r1 + (b0 + 1) * 4 + t) : 0u;
      pk3_0e = live0 ? ld_global_nc_na_u32(w3_r0 + b0 * 4 + t) : 0u;
      pk3_0o = live0 ? ld_global_nc_na_u32(w3_r0 + (b0 + 1) * 4 + t) : 0u;
      pk3_1e = live1 ? ld_global_nc_na_u32(w3_r1 + b0 * 4 + t) : 0u;
      pk3_1o = live1 ? ld_global_nc_na_u32(w3_r1 + (b0 + 1) * 4 + t) : 0u;
    }
    if (s_aligned4) {
      const __half2 h1_0 = live0 ? __ldg(reinterpret_cast<const __half2*>(s1_r0) + bp)
                                 : __float2half2_rn(0.0f);
      const __half2 h1_1 = live1 ? __ldg(reinterpret_cast<const __half2*>(s1_r1) + bp)
                                 : __float2half2_rn(0.0f);
      const __half2 h3_0 = live0 ? __ldg(reinterpret_cast<const __half2*>(s3_r0) + bp)
                                 : __float2half2_rn(0.0f);
      const __half2 h3_1 = live1 ? __ldg(reinterpret_cast<const __half2*>(s3_r1) + bp)
                                 : __float2half2_rn(0.0f);
      sc1_0e = __low2float(h1_0); sc1_0o = __high2float(h1_0);
      sc1_1e = __low2float(h1_1); sc1_1o = __high2float(h1_1);
      sc3_0e = __low2float(h3_0); sc3_0o = __high2float(h3_0);
      sc3_1e = __low2float(h3_1); sc3_1o = __high2float(h3_1);
    } else {
      sc1_0e = live0 ? __half2float(__ldg(s1_r0 + b0)) : 0.0f;
      sc1_0o = live0 ? __half2float(__ldg(s1_r0 + b0 + 1)) : 0.0f;
      sc1_1e = live1 ? __half2float(__ldg(s1_r1 + b0)) : 0.0f;
      sc1_1o = live1 ? __half2float(__ldg(s1_r1 + b0 + 1)) : 0.0f;
      sc3_0e = live0 ? __half2float(__ldg(s3_r0 + b0)) : 0.0f;
      sc3_0o = live0 ? __half2float(__ldg(s3_r0 + b0 + 1)) : 0.0f;
      sc3_1e = live1 ? __half2float(__ldg(s3_r1 + b0)) : 0.0f;
      sc3_1o = live1 ? __half2float(__ldg(s3_r1 + b0 + 1)) : 0.0f;
    }
    run_block(b0, pk1_0e, pk1_1e, sc1_0e, sc1_1e, pk3_0e, pk3_1e, sc3_0e, sc3_1e);
    run_block(b0 + 1, pk1_0o, pk1_1o, sc1_0o, sc1_1o, pk3_0o, pk3_1o, sc3_0o, sc3_1o);
  }
  if ((nb & 1) != 0 && sk_id == split_k - 1 && wid == 0) {
    const int b = nb - 1;
    const uint32_t pk1_0 = live0 ? ld_global_nc_na_u32(w1_r0 + b * 4 + t) : 0u;
    const uint32_t pk1_1 = live1 ? ld_global_nc_na_u32(w1_r1 + b * 4 + t) : 0u;
    const float sc1_0 = live0 ? __half2float(__ldg(s1_r0 + b)) : 0.0f;
    const float sc1_1 = live1 ? __half2float(__ldg(s1_r1 + b)) : 0.0f;
    const uint32_t pk3_0 = live0 ? ld_global_nc_na_u32(w3_r0 + b * 4 + t) : 0u;
    const uint32_t pk3_1 = live1 ? ld_global_nc_na_u32(w3_r1 + b * 4 + t) : 0u;
    const float sc3_0 = live0 ? __half2float(__ldg(s3_r0 + b)) : 0.0f;
    const float sc3_1 = live1 ? __half2float(__ldg(s3_r1 + b)) : 0.0f;
    run_block(b, pk1_0, pk1_1, sc1_0, sc1_1, pk3_0, pk3_1, sc3_0, sc3_1);
  }

  if (wid > 0) {
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        s_red[wid - 1][0][mi][lane][q] = g_acc[mi][q];
        s_red[wid - 1][1][mi][lane][q] = u_acc[mi][q];
      }
    }
  }
  __syncthreads();

  if (wid == 0) {
    const int64_t sk_base = static_cast<int64_t>(sk_id) * M * width;
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      float gv[4], uv[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        gv[q] = g_acc[mi][q] + s_red[0][0][mi][lane][q] + s_red[1][0][mi][lane][q] +
                s_red[2][0][mi][lane][q];
        uv[q] = u_acc[mi][q] + s_red[0][1][mi][lane][q] + s_red[1][1][mi][lane][q] +
                s_red[2][1][mi][lane][q];
      }
      const int m0 = mi * 8 + 2 * t;
      const int m1 = m0 + 1;
      if (part_g != nullptr) {
        if (m0 < M) {
          if (live0) {
            part_g[sk_base + static_cast<int64_t>(m0) * width + row0] = gv[0];
            part_u[sk_base + static_cast<int64_t>(m0) * width + row0] = uv[0];
          }
          if (live1) {
            part_g[sk_base + static_cast<int64_t>(m0) * width + row1] = gv[2];
            part_u[sk_base + static_cast<int64_t>(m0) * width + row1] = uv[2];
          }
        }
        if (m1 < M) {
          if (live0) {
            part_g[sk_base + static_cast<int64_t>(m1) * width + row0] = gv[1];
            part_u[sk_base + static_cast<int64_t>(m1) * width + row0] = uv[1];
          }
          if (live1) {
            part_g[sk_base + static_cast<int64_t>(m1) * width + row1] = gv[3];
            part_u[sk_base + static_cast<int64_t>(m1) * width + row1] = uv[3];
          }
        }
      } else {
        if (m0 < M) {
          if (live0)
            act_out[static_cast<int64_t>(m0) * width + row0] =
                __float2bfloat16_rn(swiglu_f32(gv[0], uv[0], swiglu_limit));
          if (live1)
            act_out[static_cast<int64_t>(m0) * width + row1] =
                __float2bfloat16_rn(swiglu_f32(gv[2], uv[2], swiglu_limit));
        }
        if (m1 < M) {
          if (live0)
            act_out[static_cast<int64_t>(m1) * width + row0] =
                __float2bfloat16_rn(swiglu_f32(gv[1], uv[1], swiglu_limit));
          if (live1)
            act_out[static_cast<int64_t>(m1) * width + row1] =
                __float2bfloat16_rn(swiglu_f32(gv[3], uv[3], swiglu_limit));
        }
      }
    }
  }
}

// 128B-coalesced uint4-burst Shared Expert Fused W1+W3+SwiGLU (BN=16, BK=256).
template <int kBM>
__global__ void __launch_bounds__(128, (kBM <= 32) ? 4 : 2)
k_mxfp4_f16s_shared_tc_w13_swiglu_coal128(const uint8_t* __restrict__ W1,
                                          const __half* __restrict__ S1,
                                          const uint8_t* __restrict__ W3,
                                          const __half* __restrict__ S3,
                                          const __nv_bfloat16* __restrict__ X, int64_t x_stride,
                                          __nv_bfloat16* __restrict__ act_out,
                                          float* __restrict__ part_g, float* __restrict__ part_u,
                                          int M, int width, int hidden, float swiglu_limit) {
  static_assert((kBM % 8) == 0 && kBM >= 8 && kBM <= 64, "kBM must be 8..64 multiple of 8");
  constexpr int kMi = kBM / 8;

  __shared__ union {
    struct {
      uint32_t W1[16][33];
      uint32_t W3[16][33];
      __half S1[16][8];
      __half S3[16][8];
    } ld;
    float red[3][2][kMi][32][4];
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lr = tid >> 3;
  const int lc = tid & 7;

  const int n0 = static_cast<int>(blockIdx.x) * 16;
  const int nb = hidden >> 5;
  const int nb256 = hidden >> 8;
  const int split_k = static_cast<int>(gridDim.y);
  const int sk_id = static_cast<int>(blockIdx.y);
  const int bk_per = (nb256 + split_k - 1) / split_k;
  const int bk_start = sk_id * bk_per;
  const int bk_end = min(nb256, bk_start + bk_per);
  const int64_t w_stride_u4 = hidden >> 5;
  const uint4* w1_base = reinterpret_cast<const uint4*>(W1);
  const uint4* w3_base = reinterpret_cast<const uint4*>(W3);
  const bool x_vec16 = ((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  const bool x_vec8 = ((x_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(X) & 7u) == 0);

  float g_acc[kMi][4] = {};
  float u_acc[kMi][4] = {};

  for (int bk = bk_start; bk < bk_end; ++bk) {
    const int gr = n0 + lr;
    const bool live = (gr < width);
    const int64_t woff = static_cast<int64_t>(gr) * w_stride_u4 + static_cast<int64_t>(bk) * 8 + lc;
    const uint4 wv1 = live ? ld_global_nc_na_u4(w1_base + woff) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wv3 = live ? ld_global_nc_na_u4(w3_base + woff) : make_uint4(0u, 0u, 0u, 0u);
    smem.ld.W1[lr][4 * lc + 0] = wv1.x;
    smem.ld.W1[lr][4 * lc + 1] = wv1.y;
    smem.ld.W1[lr][4 * lc + 2] = wv1.z;
    smem.ld.W1[lr][4 * lc + 3] = wv1.w;
    smem.ld.W3[lr][4 * lc + 0] = wv3.x;
    smem.ld.W3[lr][4 * lc + 1] = wv3.y;
    smem.ld.W3[lr][4 * lc + 2] = wv3.z;
    smem.ld.W3[lr][4 * lc + 3] = wv3.w;
    const int64_t soff = static_cast<int64_t>(gr) * nb + bk * 8 + lc;
    smem.ld.S1[lr][lc] = live ? __ldg(S1 + soff) : __float2half(0.0f);
    smem.ld.S3[lr][lc] = live ? __ldg(S3 + soff) : __float2half(0.0f);
    __syncthreads();

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int sb = wid * 2 + sub;
      const int b = bk * 8 + sb;
      const uint32_t pk1_0 = smem.ld.W1[g][sb * 4 + t];
      const uint32_t pk1_1 = smem.ld.W1[g + 8][sb * 4 + t];
      const float sc1_0 = __half2float(smem.ld.S1[g][sb]);
      const float sc1_1 = __half2float(smem.ld.S1[g + 8][sb]);
      const uint32_t pk3_0 = smem.ld.W3[g][sb * 4 + t];
      const uint32_t pk3_1 = smem.ld.W3[g + 8][sb * 4 + t];
      const float sc3_0 = __half2float(smem.ld.S3[g][sb]);
      const float sc3_1 = __half2float(smem.ld.S3[g + 8][sb]);
      const uint32_t a1_00 = e2m1_byte_to_bf16x2(pk1_0 & 0xFFu, sc1_0);
      const uint32_t a1_10 = e2m1_byte_to_bf16x2(pk1_1 & 0xFFu, sc1_1);
      const uint32_t a1_20 = e2m1_byte_to_bf16x2((pk1_0 >> 8) & 0xFFu, sc1_0);
      const uint32_t a1_30 = e2m1_byte_to_bf16x2((pk1_1 >> 8) & 0xFFu, sc1_1);
      const uint32_t a3_00 = e2m1_byte_to_bf16x2(pk3_0 & 0xFFu, sc3_0);
      const uint32_t a3_10 = e2m1_byte_to_bf16x2(pk3_1 & 0xFFu, sc3_1);
      const uint32_t a3_20 = e2m1_byte_to_bf16x2((pk3_0 >> 8) & 0xFFu, sc3_0);
      const uint32_t a3_30 = e2m1_byte_to_bf16x2((pk3_1 >> 8) & 0xFFu, sc3_1);
      const uint32_t a1_01 = e2m1_byte_to_bf16x2((pk1_0 >> 16) & 0xFFu, sc1_0);
      const uint32_t a1_11 = e2m1_byte_to_bf16x2((pk1_1 >> 16) & 0xFFu, sc1_1);
      const uint32_t a1_21 = e2m1_byte_to_bf16x2((pk1_0 >> 24) & 0xFFu, sc1_0);
      const uint32_t a1_31 = e2m1_byte_to_bf16x2((pk1_1 >> 24) & 0xFFu, sc1_1);
      const uint32_t a3_01 = e2m1_byte_to_bf16x2((pk3_0 >> 16) & 0xFFu, sc3_0);
      const uint32_t a3_11 = e2m1_byte_to_bf16x2((pk3_1 >> 16) & 0xFFu, sc3_1);
      const uint32_t a3_21 = e2m1_byte_to_bf16x2((pk3_0 >> 24) & 0xFFu, sc3_0);
      const uint32_t a3_31 = e2m1_byte_to_bf16x2((pk3_1 >> 24) & 0xFFu, sc3_1);
      const int x_col0 = b * 32 + 8 * t;
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        const int xr = mi * 8 + g;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (xr < M) {
          const __nv_bfloat16* xp = X + static_cast<int64_t>(xr) * x_stride + x_col0;
          if (x_vec16) {
            xv = __ldg(reinterpret_cast<const uint4*>(xp));
          } else if (x_vec8) {
            const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xp));
            const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xp + 4));
            xv = make_uint4(lo.x, lo.y, hi.x, hi.y);
          } else {
            const uint16_t* u16 = reinterpret_cast<const uint16_t*>(xp);
            xv.x = static_cast<uint32_t>(__ldg(u16 + 0)) |
                   (static_cast<uint32_t>(__ldg(u16 + 1)) << 16);
            xv.y = static_cast<uint32_t>(__ldg(u16 + 2)) |
                   (static_cast<uint32_t>(__ldg(u16 + 3)) << 16);
            xv.z = static_cast<uint32_t>(__ldg(u16 + 4)) |
                   (static_cast<uint32_t>(__ldg(u16 + 5)) << 16);
            xv.w = static_cast<uint32_t>(__ldg(u16 + 6)) |
                   (static_cast<uint32_t>(__ldg(u16 + 7)) << 16);
          }
        }
        mma_bf16_16816(g_acc[mi], a1_00, a1_10, a1_20, a1_30, xv.x, xv.y);
        mma_bf16_16816(u_acc[mi], a3_00, a3_10, a3_20, a3_30, xv.x, xv.y);
        mma_bf16_16816(g_acc[mi], a1_01, a1_11, a1_21, a1_31, xv.z, xv.w);
        mma_bf16_16816(u_acc[mi], a3_01, a3_11, a3_21, a3_31, xv.z, xv.w);
      }
    }
    __syncthreads();
  }

  if (wid > 0) {
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      smem.red[wid - 1][0][mi][lane][0] = g_acc[mi][0];
      smem.red[wid - 1][0][mi][lane][1] = g_acc[mi][1];
      smem.red[wid - 1][0][mi][lane][2] = g_acc[mi][2];
      smem.red[wid - 1][0][mi][lane][3] = g_acc[mi][3];
      smem.red[wid - 1][1][mi][lane][0] = u_acc[mi][0];
      smem.red[wid - 1][1][mi][lane][1] = u_acc[mi][1];
      smem.red[wid - 1][1][mi][lane][2] = u_acc[mi][2];
      smem.red[wid - 1][1][mi][lane][3] = u_acc[mi][3];
    }
  }
  __syncthreads();

  if (wid == 0) {
    const int row0 = n0 + g;
    const int row1 = row0 + 8;
    const bool live0 = (row0 < width);
    const bool live1 = (row1 < width);
    const int64_t sk_base = static_cast<int64_t>(sk_id) * M * width;
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
      float gv[4], uv[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        gv[q] = g_acc[mi][q] + smem.red[0][0][mi][lane][q] + smem.red[1][0][mi][lane][q] +
                smem.red[2][0][mi][lane][q];
        uv[q] = u_acc[mi][q] + smem.red[0][1][mi][lane][q] + smem.red[1][1][mi][lane][q] +
                smem.red[2][1][mi][lane][q];
      }
      const int m0 = mi * 8 + 2 * t;
      const int m1 = m0 + 1;
      if (part_g != nullptr) {
        if (m0 < M) {
          if (live0) {
            part_g[sk_base + static_cast<int64_t>(m0) * width + row0] = gv[0];
            part_u[sk_base + static_cast<int64_t>(m0) * width + row0] = uv[0];
          }
          if (live1) {
            part_g[sk_base + static_cast<int64_t>(m0) * width + row1] = gv[2];
            part_u[sk_base + static_cast<int64_t>(m0) * width + row1] = uv[2];
          }
        }
        if (m1 < M) {
          if (live0) {
            part_g[sk_base + static_cast<int64_t>(m1) * width + row0] = gv[1];
            part_u[sk_base + static_cast<int64_t>(m1) * width + row0] = uv[1];
          }
          if (live1) {
            part_g[sk_base + static_cast<int64_t>(m1) * width + row1] = gv[3];
            part_u[sk_base + static_cast<int64_t>(m1) * width + row1] = uv[3];
          }
        }
      } else {
        if (m0 < M) {
          if (live0)
            act_out[static_cast<int64_t>(m0) * width + row0] =
                __float2bfloat16_rn(swiglu_f32(gv[0], uv[0], swiglu_limit));
          if (live1)
            act_out[static_cast<int64_t>(m0) * width + row1] =
                __float2bfloat16_rn(swiglu_f32(gv[2], uv[2], swiglu_limit));
        }
        if (m1 < M) {
          if (live0)
            act_out[static_cast<int64_t>(m1) * width + row0] =
                __float2bfloat16_rn(swiglu_f32(gv[1], uv[1], swiglu_limit));
          if (live1)
            act_out[static_cast<int64_t>(m1) * width + row1] =
                __float2bfloat16_rn(swiglu_f32(gv[3], uv[3], swiglu_limit));
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256)
k_mxfp4_sk_reduce_swiglu(const float* __restrict__ part_g, const float* __restrict__ part_u,
                         __nv_bfloat16* __restrict__ act_out, int M, int width, int split_k,
                         float swiglu_limit) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int total = M * width;
  if (idx >= total) return;
  float g = 0.0f, u = 0.0f;
  const int64_t stride = total;
  for (int s = 0; s < split_k; ++s) {
    g += part_g[static_cast<int64_t>(s) * stride + idx];
    u += part_u[static_cast<int64_t>(s) * stride + idx];
  }
  act_out[idx] = __float2bfloat16_rn(swiglu_f32(g, u, swiglu_limit));
}

void launch_mxfp4_f16s_shared_tc(const Dsv41Experts& ex, const __nv_bfloat16* X, int64_t x_stride,
                                 __nv_bfloat16* shared_act, float* out_f32, size_t r, int width,
                                 int hidden, float swiglu_limit, cudaStream_t cu_s,
                                 float* sk_buf = nullptr, size_t sk_cap = 0,
                                 bool k_accum = true) {
  const auto* w1 = reinterpret_cast<const uint8_t*>(ex.sh_w1.fp4_words);
  const auto* s1 = reinterpret_cast<const __half*>(ex.sh_w1.fp4_scales);
  const auto* w3 = reinterpret_cast<const uint8_t*>(ex.sh_w3.fp4_words);
  const auto* s3 = reinterpret_cast<const __half*>(ex.sh_w3.fp4_scales);
  const auto* w2 = reinterpret_cast<const uint8_t*>(ex.sh_w2.fp4_words);
  const auto* s2 = reinterpret_cast<const __half*>(ex.sh_w2.fp4_scales);
  static const bool use_sk = [] {
    const char* e = std::getenv("BLACKFOLD_DSV41_DEC_TC_SK");
    return !e || e[0] != '0';
  }();
  const int M = static_cast<int>(r);
  if (use_sk && (hidden >= 256)) {
    const int g1_x = (width + 15) / 16;
    const int split_k = (sk_buf != nullptr)
                            ? choose_dec_tc_cta_split_k(g1_x, hidden >> 5, M, width, sk_cap, 2)
                            : 1;
    float* pg = (split_k > 1) ? sk_buf : nullptr;
    float* pu = (split_k > 1) ? (sk_buf + static_cast<size_t>(split_k) * M * width) : nullptr;
    dim3 g1_sk(static_cast<uint32_t>(g1_x), static_cast<uint32_t>(split_k));
    const bool use_sh_coal128 = dsv41_dec_coal128_enabled() && ((hidden & 255) == 0) &&
                                ((reinterpret_cast<uintptr_t>(w1) & 15u) == 0) &&
                                ((reinterpret_cast<uintptr_t>(w3) & 15u) == 0);
    if (use_sh_coal128) {
      if (M <= 8)
        k_mxfp4_f16s_shared_tc_w13_swiglu_coal128<8><<<g1_sk, 128, 0, cu_s>>>(
            w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
      else if (M <= 16)
        k_mxfp4_f16s_shared_tc_w13_swiglu_coal128<16><<<g1_sk, 128, 0, cu_s>>>(
            w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
      else if (M <= 24)
        k_mxfp4_f16s_shared_tc_w13_swiglu_coal128<24><<<g1_sk, 128, 0, cu_s>>>(
            w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
      else if (M <= 32)
        k_mxfp4_f16s_shared_tc_w13_swiglu_coal128<32><<<g1_sk, 128, 0, cu_s>>>(
            w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
      else if (M <= 48)
        k_mxfp4_f16s_shared_tc_w13_swiglu_coal128<48><<<g1_sk, 128, 0, cu_s>>>(
            w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
      else
        k_mxfp4_f16s_shared_tc_w13_swiglu_coal128<64><<<g1_sk, 128, 0, cu_s>>>(
            w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
    } else if (M <= 8)
      k_mxfp4_f16s_shared_tc_w13_swiglu_sk<8><<<g1_sk, 128, 0, cu_s>>>(
          w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
    else if (M <= 16)
      k_mxfp4_f16s_shared_tc_w13_swiglu_sk<16><<<g1_sk, 128, 0, cu_s>>>(
          w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
    else if (M <= 24)
      k_mxfp4_f16s_shared_tc_w13_swiglu_sk<24><<<g1_sk, 128, 0, cu_s>>>(
          w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
    else if (M <= 32)
      k_mxfp4_f16s_shared_tc_w13_swiglu_sk<32><<<g1_sk, 128, 0, cu_s>>>(
          w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
    else if (M <= 48)
      k_mxfp4_f16s_shared_tc_w13_swiglu_sk<48><<<g1_sk, 128, 0, cu_s>>>(
          w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
    else
      k_mxfp4_f16s_shared_tc_w13_swiglu_sk<64><<<g1_sk, 128, 0, cu_s>>>(
          w1, s1, w3, s3, X, x_stride, shared_act, pg, pu, M, width, hidden, swiglu_limit);
    if (split_k > 1) {
      const uint32_t rg = static_cast<uint32_t>((M * width + 255) / 256);
      k_mxfp4_sk_reduce_swiglu<<<rg, 256, 0, cu_s>>>(pg, pu, shared_act, M, width, split_k,
                                                     swiglu_limit);
    }
  } else {
    const uint32_t g1 = static_cast<uint32_t>((width + 63) / 64);
    if (M <= 16)
      k_mxfp4_f16s_shared_tc_w13_swiglu<16><<<g1, 128, 0, cu_s>>>(
          w1, s1, w3, s3, X, x_stride, shared_act, M, width, hidden, swiglu_limit);
    else if (M <= 32)
      k_mxfp4_f16s_shared_tc_w13_swiglu<32><<<g1, 128, 0, cu_s>>>(
          w1, s1, w3, s3, X, x_stride, shared_act, M, width, hidden, swiglu_limit);
    else if (M <= 48)
      k_mxfp4_f16s_shared_tc_w13_swiglu<48><<<g1, 128, 0, cu_s>>>(
          w1, s1, w3, s3, X, x_stride, shared_act, M, width, hidden, swiglu_limit);
    else
      k_mxfp4_f16s_shared_tc_w13_swiglu<64><<<g1, 128, 0, cu_s>>>(
          w1, s1, w3, s3, X, x_stride, shared_act, M, width, hidden, swiglu_limit);
  }
  const uint32_t g2 = static_cast<uint32_t>((hidden + 63) / 64);
  if (use_sk && (width >= 256)) {
    if (k_accum) {
      dispatch_mxfp4_f16s_tc_gemm_sk<true, true>(
          shared_act, static_cast<int64_t>(width), w2, s2, out_f32, static_cast<int64_t>(hidden), M,
          hidden, width, cu_s, sk_buf, sk_cap);
    } else {
      dispatch_mxfp4_f16s_tc_gemm_sk<true, false>(
          shared_act, static_cast<int64_t>(width), w2, s2, out_f32, static_cast<int64_t>(hidden), M,
          hidden, width, cu_s, sk_buf, sk_cap);
    }
  } else if (k_accum) {
    if (M <= 16)
      k_mxfp4_f16s_tc_gemm<16, true, true><<<g2, 128, 0, cu_s>>>(
          shared_act, static_cast<int64_t>(width), w2, s2, out_f32, static_cast<int64_t>(hidden), M,
          hidden, width);
    else if (M <= 32)
      k_mxfp4_f16s_tc_gemm<32, true, true><<<g2, 128, 0, cu_s>>>(
          shared_act, static_cast<int64_t>(width), w2, s2, out_f32, static_cast<int64_t>(hidden), M,
          hidden, width);
    else if (M <= 48)
      k_mxfp4_f16s_tc_gemm<48, true, true><<<g2, 128, 0, cu_s>>>(
          shared_act, static_cast<int64_t>(width), w2, s2, out_f32, static_cast<int64_t>(hidden), M,
          hidden, width);
    else
      k_mxfp4_f16s_tc_gemm<64, true, true><<<g2, 128, 0, cu_s>>>(
          shared_act, static_cast<int64_t>(width), w2, s2, out_f32, static_cast<int64_t>(hidden), M,
          hidden, width);
  } else {
    if (M <= 16)
      k_mxfp4_f16s_tc_gemm<16, true, false><<<g2, 128, 0, cu_s>>>(
          shared_act, static_cast<int64_t>(width), w2, s2, out_f32, static_cast<int64_t>(hidden), M,
          hidden, width);
    else if (M <= 32)
      k_mxfp4_f16s_tc_gemm<32, true, false><<<g2, 128, 0, cu_s>>>(
          shared_act, static_cast<int64_t>(width), w2, s2, out_f32, static_cast<int64_t>(hidden), M,
          hidden, width);
    else if (M <= 48)
      k_mxfp4_f16s_tc_gemm<48, true, false><<<g2, 128, 0, cu_s>>>(
          shared_act, static_cast<int64_t>(width), w2, s2, out_f32, static_cast<int64_t>(hidden), M,
          hidden, width);
    else
      k_mxfp4_f16s_tc_gemm<64, true, false><<<g2, 128, 0, cu_s>>>(
          shared_act, static_cast<int64_t>(width), w2, s2, out_f32, static_cast<int64_t>(hidden), M,
          hidden, width);
  }
}

void launch_mxfp4_f16s_shared_mr(const Dsv41Experts& ex, const __nv_bfloat16* X, int64_t x_stride,
                                 __nv_bfloat16* shared_act, float* out_f32, size_t r, int width,
                                 int hidden, float swiglu_limit, cudaStream_t cu_s,
                                 bool k_accum = true) {
  const uint32_t g1 = static_cast<uint32_t>((width + 3) / 4);
  const auto* w1 = reinterpret_cast<const uint8_t*>(ex.sh_w1.fp4_words);
  const auto* s1 = reinterpret_cast<const __half*>(ex.sh_w1.fp4_scales);
  const auto* w3 = reinterpret_cast<const uint8_t*>(ex.sh_w3.fp4_words);
  const auto* s3 = reinterpret_cast<const __half*>(ex.sh_w3.fp4_scales);
  const auto* w2 = reinterpret_cast<const uint8_t*>(ex.sh_w2.fp4_words);
  const auto* s2 = reinterpret_cast<const __half*>(ex.sh_w2.fp4_scales);
  const bool use_w2_s8 = (width <= 1024) && ((width & 31) == 0) &&
                         ((reinterpret_cast<uintptr_t>(w2) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(shared_act) & 15u) == 0);
  const uint32_t g2 = static_cast<uint32_t>(use_w2_s8 ? ((hidden + 15) / 16) : ((hidden + 3) / 4));

  for (size_t r0 = 0; r0 < r;) {
    const size_t rem = r - r0;
    const size_t cr = (rem >= 16) ? 16 : std::min<size_t>(8, rem);
    const __nv_bfloat16* xr = X + static_cast<int64_t>(r0) * x_stride;
    __nv_bfloat16* ar = shared_act + static_cast<int64_t>(r0) * width;
    float* outr = out_f32 + static_cast<int64_t>(r0) * hidden;
#define LAUNCH_MXFP4_SH_PAIR(K) \
    k_mxfp4_f16s_shared_w13_swiglu_mr<K><<<g1, 128, 0, cu_s>>>(w1, s1, w3, s3, xr, x_stride, ar, width, hidden, swiglu_limit); \
    if (k_accum) { \
      if (use_w2_s8) k_mxfp4_f16s_shared_w2_accum_mr_s8<K, true><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden); \
      else k_mxfp4_f16s_shared_w2_accum_mr<K, true><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden); \
    } else { \
      if (use_w2_s8) k_mxfp4_f16s_shared_w2_accum_mr_s8<K, false><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden); \
      else k_mxfp4_f16s_shared_w2_accum_mr<K, false><<<g2, 128, 0, cu_s>>>(w2, s2, ar, outr, width, hidden); \
    }
    switch (cr) {
      case 1: LAUNCH_MXFP4_SH_PAIR(1); break;
      case 2: LAUNCH_MXFP4_SH_PAIR(2); break;
      case 3: LAUNCH_MXFP4_SH_PAIR(3); break;
      case 4: LAUNCH_MXFP4_SH_PAIR(4); break;
      case 5: LAUNCH_MXFP4_SH_PAIR(5); break;
      case 6: LAUNCH_MXFP4_SH_PAIR(6); break;
      case 7: LAUNCH_MXFP4_SH_PAIR(7); break;
      case 8: LAUNCH_MXFP4_SH_PAIR(8); break;
      default: LAUNCH_MXFP4_SH_PAIR(16); break;
    }
#undef LAUNCH_MXFP4_SH_PAIR
    r0 += cr;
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

// cuBLASLt VEC16_UE4M3 128x4 swizzle index for (row, kb) where kb = k / 16.
__device__ __host__ __forceinline__ size_t nvfp4_sf_offset(int row, int kb, int K_blocks_pad4) {
  const size_t tile_r = static_cast<size_t>(row >> 7);
  const size_t tile_k = static_cast<size_t>(kb >> 2);
  const size_t r4 = static_cast<size_t>((row >> 5) & 3);
  const size_t r32 = static_cast<size_t>(row & 31);
  const size_t k4 = static_cast<size_t>(kb & 3);
  return ((tile_r * static_cast<size_t>(K_blocks_pad4 >> 2) + tile_k) << 9) + (r32 << 4) +
         (r4 << 2) + k4;
}

// Load-time FP8 E4M3 + 32x32 UE8M0 [N, K] -> NVFP4 E2M1 [N, K/2] + 128x4-swizzled UE4M3 scales.
__global__ void __launch_bounds__(128)
k_quant_fp8_32x32_to_nvfp4_ue4m3(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                 uint8_t* __restrict__ Q4, uint8_t* __restrict__ SF,
                                 int N, int K, int K_blocks_pad4) {
  const int row = static_cast<int>(blockIdx.y);
  const int kb = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 4);
  const int lane = static_cast<int>(threadIdx.x) & 15;
  const int kb_max = K >> 4;
  if (row >= N || kb >= kb_max) return;
  const unsigned mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
  const int ks = K >> 5;
  const float bsc = ue8m0_to_f32(S[static_cast<int64_t>(row >> 5) * ks + (kb >> 1)]);
  const uint8_t raw = W[static_cast<int64_t>(row) * K + kb * 16 + lane];
  const float v = __half2float(__nv_cvt_fp8_to_halfraw(raw, __NV_E4M3)) * bsc;
  float am = fabsf(v);
  am = fmaxf(am, __shfl_xor_sync(mask, am, 1, 16));
  am = fmaxf(am, __shfl_xor_sync(mask, am, 2, 16));
  am = fmaxf(am, __shfl_xor_sync(mask, am, 4, 16));
  am = fmaxf(am, __shfl_xor_sync(mask, am, 8, 16));
  float sc_f = fminf(am * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sc_raw = __nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
  const float sc_q = __half2float(__nv_cvt_fp8_to_halfraw(sc_raw, __NV_E4M3));
  const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
  const float q = v * inv_sc;
  const float q_hi = __shfl_down_sync(mask, q, 1, 16);
  if ((lane & 1) == 0) {
    const __nv_fp4x2_storage_t p =
        __nv_cvt_float2_to_fp4x2(make_float2(q, q_hi), __NV_E2M1, cudaRoundNearest);
    Q4[static_cast<int64_t>(row) * (K >> 1) + kb * 8 + (lane >> 1)] = static_cast<uint8_t>(p);
  }
  if (lane == 0) {
    SF[nvfp4_sf_offset(row, kb, K_blocks_pad4)] = static_cast<uint8_t>(sc_raw);
  }
}

// Fast vectorized BF16 [M, K] -> NVFP4 E2M1 [M, K/2] + 128x4-swizzled UE4M3 scales.
// Each thread loads 8 BF16s (16B uint4); 2 adjacent threads cooperate on 16-elem block via 1 shfl.
__global__ void __launch_bounds__(256)
k_quant_bf16_to_nvfp4_vec(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                          uint32_t* __restrict__ Q4_u32, uint8_t* __restrict__ SF,
                          int M, int K, int K_blocks_pad4) {
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int kb = static_cast<int>(blockIdx.x) * 128 + (tid >> 1);
  const int half_blk = tid & 1;
  const int kb_max = K >> 4;
  if (row >= M || kb >= kb_max) return;
  const uint4 xv =
      reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * ldx)[kb * 2 + half_blk];
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
  float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                   fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1, 2));
  const float sc_f = fminf(am * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sc_raw = __nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
  const float sc_q = __half2float(__nv_cvt_fp8_to_halfraw(sc_raw, __NV_E4M3));
  const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
  const uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f0.x * inv_sc, f0.y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f1.x * inv_sc, f1.y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f2.x * inv_sc, f2.y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f3.x * inv_sc, f3.y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint32_t packed = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                          (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
  Q4_u32[static_cast<int64_t>(row) * (K >> 3) + kb * 2 + half_blk] = packed;
  if (half_blk == 0) {
    SF[nvfp4_sf_offset(row, kb, K_blocks_pad4)] = static_cast<uint8_t>(sc_raw);
  }
}

__global__ void __launch_bounds__(128)
k_quant_bf16_to_nvfp4_scalar(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                             uint8_t* __restrict__ Q4, uint8_t* __restrict__ SF,
                             int M, int K, int K_blocks_pad4) {
  const int row = static_cast<int>(blockIdx.y);
  const int kb = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 4);
  const int lane = static_cast<int>(threadIdx.x) & 15;
  const int kb_max = K >> 4;
  if (row >= M || kb >= kb_max) return;
  const unsigned mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
  const float v = __bfloat162float(X[static_cast<int64_t>(row) * ldx + kb * 16 + lane]);
  float am = fabsf(v);
  am = fmaxf(am, __shfl_xor_sync(mask, am, 1, 16));
  am = fmaxf(am, __shfl_xor_sync(mask, am, 2, 16));
  am = fmaxf(am, __shfl_xor_sync(mask, am, 4, 16));
  am = fmaxf(am, __shfl_xor_sync(mask, am, 8, 16));
  const float sc_f = fminf(am * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sc_raw = __nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
  const float sc_q = __half2float(__nv_cvt_fp8_to_halfraw(sc_raw, __NV_E4M3));
  const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
  const float q = v * inv_sc;
  const float q_hi = __shfl_down_sync(mask, q, 1, 16);
  if ((lane & 1) == 0) {
    const __nv_fp4x2_storage_t p =
        __nv_cvt_float2_to_fp4x2(make_float2(q, q_hi), __NV_E2M1, cudaRoundNearest);
    Q4[static_cast<int64_t>(row) * (K >> 1) + kb * 8 + (lane >> 1)] = static_cast<uint8_t>(p);
  }
  if (lane == 0) {
    SF[nvfp4_sf_offset(row, kb, K_blocks_pad4)] = static_cast<uint8_t>(sc_raw);
  }
}

__global__ void __launch_bounds__(256)
k_quant_bf16_to_nvfp4_vec_band(const __nv_bfloat16* __restrict__ X, int64_t ldx,
                               uint32_t* __restrict__ Q4_u32, uint8_t* __restrict__ SF,
                               int M, int K, int K_blocks_pad4, int sp_n, int sub_sp_n,
                               int band_off) {
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int kb = static_cast<int>(blockIdx.x) * 128 + (tid >> 1);
  const int half_blk = tid & 1;
  const int kb_max = K >> 4;
  if (row >= M || kb >= kb_max) return;
  const int peer = row / sub_sp_n;
  const int local_r = row - peer * sub_sp_n;
  const int src_row = peer * sp_n + band_off + local_r;
  const uint4 xv =
      reinterpret_cast<const uint4*>(X + static_cast<int64_t>(src_row) * ldx)[kb * 2 + half_blk];
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
  float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                   fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1, 2));
  const float sc_f = fminf(am * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sc_raw = __nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
  const float sc_q = __half2float(__nv_cvt_fp8_to_halfraw(sc_raw, __NV_E4M3));
  const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
  const uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f0.x * inv_sc, f0.y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f1.x * inv_sc, f1.y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f2.x * inv_sc, f2.y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f3.x * inv_sc, f3.y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint32_t packed = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                          (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
  Q4_u32[static_cast<int64_t>(row) * (K >> 3) + kb * 2 + half_blk] = packed;
  if (half_blk == 0) {
    SF[nvfp4_sf_offset(row, kb, K_blocks_pad4)] = static_cast<uint8_t>(sc_raw);
  }
}

void launch_quant_bf16_to_nvfp4(const __nv_bfloat16* X, int64_t ldx, uint8_t* Q4, uint8_t* SF,
                                size_t M, int K, cudaStream_t cu_s) {
  const int kb_pad4 = (((K >> 4) + 3) / 4) * 4;
  const bool fast_vec = ((K & 15) == 0) && ((ldx & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(X) & 15u) == 0);
  if (fast_vec) {
    dim3 g(static_cast<uint32_t>(((K >> 4) + 127) / 128), static_cast<uint32_t>(M));
    k_quant_bf16_to_nvfp4_vec<<<g, 256, 0, cu_s>>>(
        X, ldx, reinterpret_cast<uint32_t*>(Q4), SF, static_cast<int>(M), K, kb_pad4);
  } else {
    dim3 g(static_cast<uint32_t>(((K >> 4) + 7) / 8), static_cast<uint32_t>(M));
    k_quant_bf16_to_nvfp4_scalar<<<g, 128, 0, cu_s>>>(X, ldx, Q4, SF, static_cast<int>(M), K,
                                                      kb_pad4);
  }
}

// Fast vectorized fused SwiGLU(G_bf16, U_bf16) -> NVFP4 E2M1 [M, K/2] + 128x4-swizzled UE4M3 SF.
__global__ void __launch_bounds__(256)
k_swiglu_bf16_to_nvfp4_vec(const __nv_bfloat16* __restrict__ G,
                           const __nv_bfloat16* __restrict__ U,
                           uint32_t* __restrict__ Q4_u32, uint8_t* __restrict__ SF,
                           int M, int K, int K_blocks_pad4, float swiglu_limit) {
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int kb = static_cast<int>(blockIdx.x) * 128 + (tid >> 1);
  const int half_blk = tid & 1;
  const int kb_max = K >> 4;
  if (row >= M || kb >= kb_max) return;
  const int64_t row_off = static_cast<int64_t>(row) * K;
  const uint4 gv = reinterpret_cast<const uint4*>(G + row_off)[kb * 2 + half_blk];
  const uint4 uv = reinterpret_cast<const uint4*>(U + row_off)[kb * 2 + half_blk];
  const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
  const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
  const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.z));
  const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.w));
  const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
  const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
  const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.z));
  const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.w));
  const float f0x = swiglu_f32(g0.x, u0.x, swiglu_limit);
  const float f0y = swiglu_f32(g0.y, u0.y, swiglu_limit);
  const float f1x = swiglu_f32(g1.x, u1.x, swiglu_limit);
  const float f1y = swiglu_f32(g1.y, u1.y, swiglu_limit);
  const float f2x = swiglu_f32(g2.x, u2.x, swiglu_limit);
  const float f2y = swiglu_f32(g2.y, u2.y, swiglu_limit);
  const float f3x = swiglu_f32(g3.x, u3.x, swiglu_limit);
  const float f3y = swiglu_f32(g3.y, u3.y, swiglu_limit);
  float am = fmaxf(fmaxf(fmaxf(fabsf(f0x), fabsf(f0y)), fmaxf(fabsf(f1x), fabsf(f1y))),
                   fmaxf(fmaxf(fabsf(f2x), fabsf(f2y)), fmaxf(fabsf(f3x), fabsf(f3y))));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1, 2));
  const float sc_f = fminf(am * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sc_raw = __nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
  const float sc_q = __half2float(__nv_cvt_fp8_to_halfraw(sc_raw, __NV_E4M3));
  const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
  const uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f0x * inv_sc, f0y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f1x * inv_sc, f1y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f2x * inv_sc, f2y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
      make_float2(f3x * inv_sc, f3y * inv_sc), __NV_E2M1, cudaRoundNearest));
  const uint32_t packed = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                          (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
  Q4_u32[static_cast<int64_t>(row) * (K >> 3) + kb * 2 + half_blk] = packed;
  if (half_blk == 0) {
    SF[nvfp4_sf_offset(row, kb, K_blocks_pad4)] = static_cast<uint8_t>(sc_raw);
  }
}

void launch_swiglu_bf16_to_nvfp4(const __nv_bfloat16* G, const __nv_bfloat16* U, uint8_t* Q4,
                                 uint8_t* SF, size_t M, int K, float swiglu_limit,
                                 cudaStream_t cu_s) {
  const int kb_pad4 = (((K >> 4) + 3) / 4) * 4;
  dim3 g(static_cast<uint32_t>(((K >> 4) + 127) / 128), static_cast<uint32_t>(M));
  k_swiglu_bf16_to_nvfp4_vec<<<g, 256, 0, cu_s>>>(
      G, U, reinterpret_cast<uint32_t*>(Q4), SF, static_cast<int>(M), K, kb_pad4, swiglu_limit);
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

  // W4A4 prefill activation quantization scratch (X_q4/X_s8, H32 X_q4/X_s8, and disjoint A_q4/A_s8)
  uint32_t* w4a4_q4 = nullptr;
  size_t w4a4_q4_cap = 0;
  uint8_t* w4a4_s8 = nullptr;
  size_t w4a4_s8_cap = 0;
  uint32_t* w4a4_h32_q4 = nullptr;
  size_t w4a4_h32_q4_cap = 0;
  uint8_t* w4a4_h32_s8 = nullptr;
  size_t w4a4_h32_s8_cap = 0;
  uint32_t* w4a4_a_q4 = nullptr;
  size_t w4a4_a_q4_cap = 0;
  uint8_t* w4a4_a_s8 = nullptr;
  size_t w4a4_a_s8_cap = 0;

  // W4A8 prefill scratch (A_q8/A_s8 + coalesced zero-atomic W2 pair BF16 buffer)
  uint8_t* w4a8_a_q8 = nullptr;
  size_t w4a8_a_q8_cap = 0;
  uint8_t* w4a8_a_s8 = nullptr;
  size_t w4a8_a_s8_cap = 0;
  __nv_bfloat16* w2_pair_bf16 = nullptr;
  size_t w2_pair_bf16_cap = 0;

  // MXFP8 prefill activation quantization scratch (X_q8, X_s8)
  uint8_t* mxfp8_x_q8 = nullptr;
  size_t mxfp8_x_q8_cap = 0;
  uint8_t* mxfp8_x_s8 = nullptr;
  size_t mxfp8_x_s8_cap = 0;

  // cuBLASLt NVFP4 prefill activation scratch + workspace + heuristic cache
  uint8_t* nvfp4_q4 = nullptr;
  size_t nvfp4_q4_cap = 0;
  uint8_t* nvfp4_sf = nullptr;
  size_t nvfp4_sf_cap = 0;
  void* lt_ws = nullptr;
  static constexpr size_t kLtWsBytes = 32ull << 20;
  struct LtAlgoEntry {
    cublasLtMatmulAlgo_t algo{};
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    bool ok = false;
  };
  std::unordered_map<uint64_t, LtAlgoEntry> lt_algos;

  // Activation quantization cache tracking to prevent cross-format or stale reuse_x_q8 mismatches
  enum class QuantCacheKind : uint8_t { None = 0, Mxfp8 = 1, Mxfp4H32 = 2, Nvfp4 = 3 };
  QuantCacheKind last_quant_kind = QuantCacheKind::None;
  uint64_t last_quant_x = 0;
  size_t last_quant_ldx = 0;
  size_t last_quant_m = 0;
  size_t last_quant_k = 0;
  cudaStream_t last_quant_stream = nullptr;

  // Single-use dual (raw + H32) or (raw + NVFP4) pre-quant cache populated by fused HC-Pre
  bool dual_quant_valid = false;
  bool dual_nv_valid = false;
  uint64_t dual_quant_x = 0;
  size_t dual_quant_ldx = 0;
  size_t dual_quant_m = 0;
  size_t dual_quant_k = 0;
  cudaStream_t dual_quant_stream = nullptr;

  void reset_quant_cache() {
    last_quant_kind = QuantCacheKind::None;
    last_quant_x = 0;
    last_quant_ldx = 0;
    last_quant_m = 0;
    last_quant_k = 0;
    last_quant_stream = nullptr;
    dual_quant_valid = false;
    dual_nv_valid = false;
    dual_quant_x = 0;
    dual_quant_ldx = 0;
    dual_quant_m = 0;
    dual_quant_k = 0;
    dual_quant_stream = nullptr;
  }

  void* blas_ws = nullptr;
  static constexpr size_t kBlasWsBytes = 4ull << 20;

  void free_all() {
    reset_quant_cache();
    if (sorted_pair) { cudaFree(sorted_pair); sorted_pair = nullptr; sorted_pair_cap = 0; }
    if (tiles) { cudaFree(tiles); tiles = nullptr; tiles_cap = 0; }
    if (num_tiles) { cudaFree(num_tiles); num_tiles = nullptr; }
    if (sh_gu_f32) { cudaFree(sh_gu_f32); sh_gu_f32 = nullptr; sh_gu_cap = 0; }
    if (sh_w_bf16) { cudaFree(sh_w_bf16); sh_w_bf16 = nullptr; sh_w_cap = 0; }
    if (w4a4_q4) { cudaFree(w4a4_q4); w4a4_q4 = nullptr; w4a4_q4_cap = 0; }
    if (w4a4_s8) { cudaFree(w4a4_s8); w4a4_s8 = nullptr; w4a4_s8_cap = 0; }
    if (w4a4_h32_q4) { cudaFree(w4a4_h32_q4); w4a4_h32_q4 = nullptr; w4a4_h32_q4_cap = 0; }
    if (w4a4_h32_s8) { cudaFree(w4a4_h32_s8); w4a4_h32_s8 = nullptr; w4a4_h32_s8_cap = 0; }
    if (w4a4_a_q4) { cudaFree(w4a4_a_q4); w4a4_a_q4 = nullptr; w4a4_a_q4_cap = 0; }
    if (w4a4_a_s8) { cudaFree(w4a4_a_s8); w4a4_a_s8 = nullptr; w4a4_a_s8_cap = 0; }
    if (w4a8_a_q8) { cudaFree(w4a8_a_q8); w4a8_a_q8 = nullptr; w4a8_a_q8_cap = 0; }
    if (w4a8_a_s8) { cudaFree(w4a8_a_s8); w4a8_a_s8 = nullptr; w4a8_a_s8_cap = 0; }
    if (w2_pair_bf16) { cudaFree(w2_pair_bf16); w2_pair_bf16 = nullptr; w2_pair_bf16_cap = 0; }
    if (mxfp8_x_q8) { cudaFree(mxfp8_x_q8); mxfp8_x_q8 = nullptr; mxfp8_x_q8_cap = 0; }
    if (mxfp8_x_s8) { cudaFree(mxfp8_x_s8); mxfp8_x_s8 = nullptr; mxfp8_x_s8_cap = 0; }
    if (nvfp4_q4) { cudaFree(nvfp4_q4); nvfp4_q4 = nullptr; nvfp4_q4_cap = 0; }
    if (nvfp4_sf) { cudaFree(nvfp4_sf); nvfp4_sf = nullptr; nvfp4_sf_cap = 0; }
    if (lt_ws) { cudaFree(lt_ws); lt_ws = nullptr; }
    for (auto& kv : lt_algos) {
      if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
      if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
      if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
      if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
    }
    lt_algos.clear();
    if (blas_ws) { cudaFree(blas_ws); blas_ws = nullptr; }
  }

  bool ensure_nvfp4(size_t q4_bytes, size_t sf_bytes, cudaStream_t cu_s) {
    if (!lt_ws) {
      if (is_capturing(cu_s)) return false;
      if (cudaMalloc(&lt_ws, kLtWsBytes) != cudaSuccess) return false;
    }
    if (q4_bytes > nvfp4_q4_cap) {
      if (is_capturing(cu_s)) return false;
      reset_quant_cache();
      if (nvfp4_q4) { cudaFree(nvfp4_q4); nvfp4_q4 = nullptr; nvfp4_q4_cap = 0; }
      if (cudaMalloc(&nvfp4_q4, q4_bytes) != cudaSuccess) return false;
      nvfp4_q4_cap = q4_bytes;
    }
    if (sf_bytes > nvfp4_sf_cap) {
      if (is_capturing(cu_s)) return false;
      reset_quant_cache();
      if (nvfp4_sf) { cudaFree(nvfp4_sf); nvfp4_sf = nullptr; nvfp4_sf_cap = 0; }
      if (cudaMalloc(&nvfp4_sf, sf_bytes) != cudaSuccess) return false;
      nvfp4_sf_cap = sf_bytes;
    }
    return true;
  }

  bool ensure_w2_pair(size_t pair_bf16_elems, cudaStream_t cu_s) {
    if (pair_bf16_elems > w2_pair_bf16_cap) {
      if (is_capturing(cu_s)) return false;
      if (w2_pair_bf16) { cudaFree(w2_pair_bf16); w2_pair_bf16 = nullptr; w2_pair_bf16_cap = 0; }
      if (cudaMalloc(&w2_pair_bf16, pair_bf16_elems * sizeof(__nv_bfloat16)) != cudaSuccess)
        return false;
      w2_pair_bf16_cap = pair_bf16_elems;
    }
    return true;
  }

  bool ensure_w4a8(size_t a_q8_bytes, size_t a_s8_bytes, size_t pair_bf16_elems,
                   cudaStream_t cu_s) {
    if (a_q8_bytes > w4a8_a_q8_cap) {
      if (is_capturing(cu_s)) return false;
      if (w4a8_a_q8) { cudaFree(w4a8_a_q8); w4a8_a_q8 = nullptr; w4a8_a_q8_cap = 0; }
      if (cudaMalloc(&w4a8_a_q8, a_q8_bytes) != cudaSuccess) return false;
      w4a8_a_q8_cap = a_q8_bytes;
    }
    if (a_s8_bytes > w4a8_a_s8_cap) {
      if (is_capturing(cu_s)) return false;
      if (w4a8_a_s8) { cudaFree(w4a8_a_s8); w4a8_a_s8 = nullptr; w4a8_a_s8_cap = 0; }
      if (cudaMalloc(&w4a8_a_s8, a_s8_bytes) != cudaSuccess) return false;
      w4a8_a_s8_cap = a_s8_bytes;
    }
    return ensure_w2_pair(pair_bf16_elems, cu_s);
  }

  bool ensure_w4a4(size_t x_q4_u32, size_t x_s8, size_t a_q4_u32, size_t a_s8, cudaStream_t cu_s) {
    if (x_q4_u32 > w4a4_q4_cap) {
      if (is_capturing(cu_s)) return false;
      reset_quant_cache();
      if (w4a4_q4) { cudaFree(w4a4_q4); w4a4_q4 = nullptr; w4a4_q4_cap = 0; }
      if (cudaMalloc(&w4a4_q4, x_q4_u32 * sizeof(uint32_t)) != cudaSuccess) return false;
      w4a4_q4_cap = x_q4_u32;
    }
    if (x_s8 > w4a4_s8_cap) {
      if (is_capturing(cu_s)) return false;
      reset_quant_cache();
      if (w4a4_s8) { cudaFree(w4a4_s8); w4a4_s8 = nullptr; w4a4_s8_cap = 0; }
      if (cudaMalloc(&w4a4_s8, x_s8) != cudaSuccess) return false;
      w4a4_s8_cap = x_s8;
    }
    if (a_q4_u32 > w4a4_a_q4_cap) {
      if (is_capturing(cu_s)) return false;
      if (w4a4_a_q4) { cudaFree(w4a4_a_q4); w4a4_a_q4 = nullptr; w4a4_a_q4_cap = 0; }
      if (cudaMalloc(&w4a4_a_q4, a_q4_u32 * sizeof(uint32_t)) != cudaSuccess) return false;
      w4a4_a_q4_cap = a_q4_u32;
    }
    if (a_s8 > w4a4_a_s8_cap) {
      if (is_capturing(cu_s)) return false;
      if (w4a4_a_s8) { cudaFree(w4a4_a_s8); w4a4_a_s8 = nullptr; w4a4_a_s8_cap = 0; }
      if (cudaMalloc(&w4a4_a_s8, a_s8) != cudaSuccess) return false;
      w4a4_a_s8_cap = a_s8;
    }
    return true;
  }

  bool ensure_w4a4_h32(size_t x_q4_u32, size_t x_s8, cudaStream_t cu_s) {
    if (x_q4_u32 > w4a4_h32_q4_cap) {
      if (is_capturing(cu_s)) return false;
      dual_quant_valid = false;
      if (w4a4_h32_q4) { cudaFree(w4a4_h32_q4); w4a4_h32_q4 = nullptr; w4a4_h32_q4_cap = 0; }
      if (cudaMalloc(&w4a4_h32_q4, x_q4_u32 * sizeof(uint32_t)) != cudaSuccess) return false;
      w4a4_h32_q4_cap = x_q4_u32;
    }
    if (x_s8 > w4a4_h32_s8_cap) {
      if (is_capturing(cu_s)) return false;
      dual_quant_valid = false;
      if (w4a4_h32_s8) { cudaFree(w4a4_h32_s8); w4a4_h32_s8 = nullptr; w4a4_h32_s8_cap = 0; }
      if (cudaMalloc(&w4a4_h32_s8, x_s8) != cudaSuccess) return false;
      w4a4_h32_s8_cap = x_s8;
    }
    return true;
  }

  bool ensure_mxfp8(size_t q8_bytes, size_t s8_bytes, cudaStream_t cu_s) {
    if (q8_bytes > mxfp8_x_q8_cap) {
      if (is_capturing(cu_s)) return false;
      reset_quant_cache();
      if (mxfp8_x_q8) { cudaFree(mxfp8_x_q8); mxfp8_x_q8 = nullptr; mxfp8_x_q8_cap = 0; }
      if (cudaMalloc(&mxfp8_x_q8, q8_bytes) != cudaSuccess) return false;
      mxfp8_x_q8_cap = q8_bytes;
    }
    if (s8_bytes > mxfp8_x_s8_cap) {
      if (is_capturing(cu_s)) return false;
      reset_quant_cache();
      if (mxfp8_x_s8) { cudaFree(mxfp8_x_s8); mxfp8_x_s8 = nullptr; mxfp8_x_s8_cap = 0; }
      if (cudaMalloc(&mxfp8_x_s8, s8_bytes) != cudaSuccess) return false;
      mxfp8_x_s8_cap = s8_bytes;
    }
    return true;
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
      const size_t cap = std::max<size_t>(floats_need, 64ull * 5120ull * 2ull);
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
  cublasLtHandle_t lth = nullptr;
  if (cublasLtCreate(&lth) == CUBLAS_STATUS_SUCCESS) {
    cublas_lt_ = lth;
  }

  ws_ = new MoeWorkspace();
  // Pre-allocate small grouping, shared-expert, and cuBLAS workspace buffers for R <= 32 so
  // decode/verify CUDA graphs never trigger cudaMalloc during graph capture.
  if (cudaMalloc(&ws_->blas_ws, MoeWorkspace::kBlasWsBytes) != cudaSuccess ||
      cublasSetWorkspace(h, ws_->blas_ws, MoeWorkspace::kBlasWsBytes) != CUBLAS_STATUS_SUCCESS ||
      !ws_->ensure_grouping(256, 256, nullptr) ||
      !ws_->ensure_sh_gu(128ull * 2304ull * 2ull, nullptr)) {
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
  if (cublas_lt_) {
    cublasLtDestroy(cublas_lt_);
    cublas_lt_ = nullptr;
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
  // Cover tile_m=4 (r <= 16) and tile_m=kDecodeTileM (8, r <= 64) so CUDA graph capture never
  // fails regardless of BLACKFOLD_DSV41_TC_MOE_MIN_R.
  const size_t r_c4 = std::min<size_t>(max_r, 16);
  const size_t p_c4 = r_c4 * top_k;
  const size_t u_c4 = (n_routed > 0) ? std::min<size_t>(p_c4, n_routed) : p_c4;
  const size_t t_c4 = (p_c4 + u_c4 * 3u) / 4u;
  const size_t r_dec = std::min<size_t>(max_r, 64);
  const size_t p_dec = r_dec * top_k;
  const size_t u_dec = (n_routed > 0) ? std::min<size_t>(p_dec, n_routed) : p_dec;
  const size_t t_dec = (p_dec + u_dec * static_cast<size_t>(kDecodeTileM - 1)) /
                       static_cast<size_t>(kDecodeTileM);
  const size_t t_pre =
      (p_max + max_u * static_cast<size_t>(kPrefillBM - 1)) / static_cast<size_t>(kPrefillBM);
  const size_t tiles_need = std::max(std::max(t_dec, t_c4), t_pre);
  if (!ws_->ensure_grouping(p_max, tiles_need, nullptr)) {
    err = "Dsv41NativeKernels::reserve grouping allocation failed";
    return false;
  }
  if (hidden >= 64 && width >= 64) {
    const size_t max_hw = std::max(hidden, width);
    if (!ws_->ensure_mxfp8(max_r * max_hw, max_r * (max_hw >> 5), nullptr)) {
      err = "Dsv41NativeKernels::reserve MXFP8 scratch allocation failed";
      return false;
    }
    if (dsv41_prefill_dense_fp4_enabled() && max_r >= 128) {
      if (!ws_->ensure_w4a4(max_r * (max_hw >> 3), max_r * (max_hw >> 5), 0, 0, nullptr)) {
        err = "Dsv41NativeKernels::reserve prefill dense FP4 scratch allocation failed";
        return false;
      }
    }
    if (max_r >= 256) {
      if (dsv41_prefill_w4a4_enabled()) {
        if (!ws_->ensure_w4a4(max_r * (max_hw >> 3), max_r * (max_hw >> 5),
                              p_max * (width >> 3), p_max * (width >> 5), nullptr) ||
            !ws_->ensure_w4a4_h32(max_r * (max_hw >> 3), max_r * (max_hw >> 5), nullptr) ||
            !ws_->ensure_w2_pair(p_max * hidden, nullptr)) {
          err = "Dsv41NativeKernels::reserve W4A4 scratch allocation failed";
          return false;
        }
      } else if (dsv41_w4a8_direct_enabled()) {
        const size_t band_cfg = dsv41_w4a8_band_m();
        const size_t band_r = (band_cfg == 0 || band_cfg >= max_r) ? max_r : band_cfg;
        const size_t band_p = band_r * top_k;
        if (!ws_->ensure_w4a8(band_p * width, band_p * (width >> 5), 0, nullptr)) {
          err = "Dsv41NativeKernels::reserve W4A8 direct scratch allocation failed";
          return false;
        }
      } else {
        if (!ws_->ensure_w4a8(p_max * width, p_max * (width >> 5), p_max * hidden, nullptr)) {
          err = "Dsv41NativeKernels::reserve W4A8 scratch allocation failed";
          return false;
        }
      }
    }
  }
  if (top_k < 4 && width > 0) {
    if (!ws_->ensure_sh_gu(max_r * width * 2ull, nullptr)) {
      err = "Dsv41NativeKernels::reserve shared-expert buffer allocation failed";
      return false;
    }
  }
  return true;
}

bool Dsv41NativeKernels::quantize_bf16_to_fp8_1x32(Stream stream, uint64_t w_bf16,
                                                   uint64_t out_fp8, uint64_t out_s8, size_t n,
                                                   size_t k, std::string& err) {
  if (n == 0 || k == 0) return true;
  if ((k & 31) != 0) {
    err = "quantize_bf16_to_fp8_1x32 requires K divisible by 32";
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  dim3 g(static_cast<uint32_t>(((k >> 5) + 15) / 16), static_cast<uint32_t>(n));
  k_quant_bf16_to_fp8_1x32<<<g, 128, 0, cu_s>>>(
      reinterpret_cast<const __nv_bfloat16*>(w_bf16), static_cast<int64_t>(k),
      reinterpret_cast<uint32_t*>(out_fp8), reinterpret_cast<uint8_t*>(out_s8),
      static_cast<int>(n), static_cast<int>(k));
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in quantize_bf16_to_fp8_1x32: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_f16s(Stream stream, uint64_t w_fp8,
                                                          uint64_t s_ue8m0, uint64_t out_q4,
                                                          uint64_t out_f16s, size_t n, size_t k,
                                                          std::string& err) {
  if (n == 0 || k == 0) return true;
  if ((k & 31) != 0) {
    err = "quantize_fp8_32x32_to_mxfp4_f16s requires K divisible by 32";
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const size_t k_blk = k >> 5;
  const uint32_t gx = static_cast<uint32_t>((k_blk + 15) / 16);
  constexpr size_t kMaxRowSlice = 65504;  // multiple of 32 for 32x32 UE8M0 scale row offset
  for (size_t n0 = 0; n0 < n; n0 += kMaxRowSlice) {
    const size_t cn = std::min(kMaxRowSlice, n - n0);
    dim3 g(gx, static_cast<uint32_t>(cn));
    k_quant_fp8_32x32_to_mxfp4_f16s<false><<<g, 128, 0, cu_s>>>(
        reinterpret_cast<const uint8_t*>(w_fp8) + n0 * k,
        reinterpret_cast<const uint8_t*>(s_ue8m0) + (n0 >> 5) * k_blk,
        reinterpret_cast<uint16_t*>(out_q4) + n0 * (k >> 2),
        reinterpret_cast<__half*>(out_f16s) + n0 * k_blk, static_cast<int>(cn),
        static_cast<int>(k));
  }
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in quantize_fp8_32x32_to_mxfp4_f16s: ") +
          cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool Dsv41NativeKernels::quantize_bf16_to_mxfp4_f16s(Stream stream, uint64_t w_bf16,
                                                     uint64_t out_q4, uint64_t out_f16s, size_t n,
                                                     size_t k, std::string& err) {
  if (n == 0 || k == 0) return true;
  if ((k & 31) != 0) {
    err = "quantize_bf16_to_mxfp4_f16s requires K divisible by 32";
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const size_t k_blk = k >> 5;
  const uint32_t gx = static_cast<uint32_t>((k_blk + 15) / 16);
  constexpr size_t kMaxRowSlice = 65504;
  for (size_t n0 = 0; n0 < n; n0 += kMaxRowSlice) {
    const size_t cn = std::min(kMaxRowSlice, n - n0);
    dim3 g(gx, static_cast<uint32_t>(cn));
    k_quant_fp8_32x32_to_mxfp4_f16s<true><<<g, 128, 0, cu_s>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16) + n0 * k, nullptr,
        reinterpret_cast<uint16_t*>(out_q4) + n0 * (k >> 2),
        reinterpret_cast<__half*>(out_f16s) + n0 * k_blk, static_cast<int>(cn),
        static_cast<int>(k));
  }
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in quantize_bf16_to_mxfp4_f16s: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(Stream stream, uint64_t w_fp8,
                                                               uint64_t s_ue8m0, uint64_t out_q4,
                                                               uint64_t out_s8, size_t n, size_t k,
                                                               std::string& err) {
  if (n == 0 || k == 0) return true;
  if ((k & 31) != 0) {
    err = "quantize_fp8_32x32_to_mxfp4_h32_ue8m0 requires K divisible by 32";
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const size_t k_blk = k >> 5;
  const uint32_t gx = static_cast<uint32_t>((k_blk + 3) / 4);
  constexpr size_t kMaxRowSlice = 65504;  // multiple of 32 for 32x32 UE8M0 scale row offset
  for (size_t n0 = 0; n0 < n; n0 += kMaxRowSlice) {
    const size_t cn = std::min(kMaxRowSlice, n - n0);
    dim3 g(gx, static_cast<uint32_t>(cn));
    k_quant_fp8_32x32_to_mxfp4_h32_ue8m0<<<g, 128, 0, cu_s>>>(
        reinterpret_cast<const uint8_t*>(w_fp8) + n0 * k,
        reinterpret_cast<const uint8_t*>(s_ue8m0) + (n0 >> 5) * k_blk,
        reinterpret_cast<uint32_t*>(out_q4) + n0 * (k >> 3),
        reinterpret_cast<uint8_t*>(out_s8) + n0 * k_blk, static_cast<int>(cn),
        static_cast<int>(k));
  }
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in quantize_fp8_32x32_to_mxfp4_h32_ue8m0: ") +
          cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool Dsv41NativeKernels::quantize_bf16_to_mxfp4_h32(Stream stream, uint64_t x_bf16, size_t ldx,
                                                    uint64_t out_q4, uint64_t out_s8, size_t r,
                                                    size_t k, std::string& err) {
  if (r == 0 || k == 0) return true;
  if ((k & 31) != 0) {
    err = "quantize_bf16_to_mxfp4_h32 requires K divisible by 32";
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  launch_quant_bf16_to_mxfp4_h32(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                 static_cast<int64_t>(ldx), reinterpret_cast<uint32_t*>(out_q4),
                                 reinterpret_cast<uint8_t*>(out_s8), r, static_cast<int>(k), cu_s);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in quantize_bf16_to_mxfp4_h32: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool Dsv41NativeKernels::quantize_bf16_to_mxfp4_dual(Stream stream, uint64_t x_bf16, size_t ldx,
                                                     uint64_t out_raw_q4, uint64_t out_raw_s8,
                                                     uint64_t out_h32_q4, uint64_t out_h32_s8,
                                                     size_t r, size_t k, std::string& err) {
  if (r == 0 || k == 0) return true;
  if ((k & 31) != 0) {
    err = "quantize_bf16_to_mxfp4_dual requires K divisible by 32";
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  launch_quant_bf16_to_mxfp4_dual(
      reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(ldx),
      reinterpret_cast<uint32_t*>(out_raw_q4), reinterpret_cast<uint8_t*>(out_raw_s8),
      reinterpret_cast<uint32_t*>(out_h32_q4), reinterpret_cast<uint8_t*>(out_h32_s8), r,
      static_cast<int>(k), cu_s);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in quantize_bf16_to_mxfp4_dual: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

inline void launch_mxfp4_shared_w13_swiglu_h32(
    dim3 grid, cudaStream_t stream, const uint8_t* W1, const uint8_t* S1, const uint8_t* W3,
    const uint8_t* S3, const uint8_t* X_q4, const uint8_t* X_s8, uint32_t* out_a_q4_u32,
    uint8_t* out_a_s8, int R, int width, int hidden, float swiglu_limit) {
  static const bool smem_ok = [] {
    cudaFuncSetAttribute(k_mxfp4_shared_w13_swiglu_h32,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(W4A4W13Smem)));
    return true;
  }();
  (void)smem_ok;
  k_mxfp4_shared_w13_swiglu_h32<<<grid, 256, sizeof(W4A4W13Smem), stream>>>(
      W1, S1, W3, S3, X_q4, X_s8, out_a_q4_u32, out_a_s8, R, width, hidden, swiglu_limit);
}

template <bool kOutF32, bool kAccum>
inline void launch_mxfp4_gemm_sm120(dim3 grid, cudaStream_t stream,
                                    const uint8_t* W, const uint8_t* Sw,
                                    const uint8_t* X, const uint8_t* Sx,
                                    void* Y, int64_t ldy, int M, int N, int K) {
  static const bool smem_ok = [] {
    cudaFuncSetAttribute(k_mxfp4_gemm_sm120<kOutF32, kAccum>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Mxfp4GemmSmem)));
    return true;
  }();
  (void)smem_ok;
  k_mxfp4_gemm_sm120<kOutF32, kAccum><<<grid, 256, sizeof(Mxfp4GemmSmem), stream>>>(
      W, Sw, X, Sx, Y, ldy, M, N, K);
}

inline void launch_mxfp4_prefill_w4a4_w13_swiglu(
    dim3 grid, cudaStream_t stream,
    const uint8_t* W1, const uint8_t* S1, const uint8_t* W3, const uint8_t* S3,
    const uint8_t* X_q4, const uint8_t* X_s8, const float* wts,
    const int32_t* sorted_pair, const MoeTile* tiles, const int32_t* num_tiles,
    uint16_t* out_a_q4_u16, uint8_t* out_a_s8,
    int slots, int top_k, int width, int hidden, float swiglu_limit) {
  static const bool smem_ok = [] {
    cudaFuncSetAttribute(k_mxfp4_prefill_w4a4_w13_swiglu,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(W4A4W13Smem)));
    return true;
  }();
  (void)smem_ok;
  k_mxfp4_prefill_w4a4_w13_swiglu<<<grid, 256, sizeof(W4A4W13Smem), stream>>>(
      W1, S1, W3, S3, X_q4, X_s8, wts, sorted_pair, tiles, num_tiles,
      out_a_q4_u16, out_a_s8, slots, top_k, width, hidden, swiglu_limit);
}

template <bool kOutFp8>
inline void launch_mxfp4_prefill_w4a4_w2_pair(
    dim3 grid, cudaStream_t stream,
    const uint8_t* W2, const uint8_t* S2, const uint8_t* A_q4, const uint8_t* A_s8,
    const int32_t* sorted_pair, const MoeTile* tiles, const int32_t* num_tiles,
    void* w2_pair_out, float* w2_pair_s32, int width, int hidden) {
  static const bool smem_ok = [] {
    cudaFuncSetAttribute(k_mxfp4_prefill_w4a4_w2_pair<kOutFp8>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(W4A4W2PairSmem)));
    return true;
  }();
  (void)smem_ok;
  k_mxfp4_prefill_w4a4_w2_pair<kOutFp8><<<grid, 256, sizeof(W4A4W2PairSmem), stream>>>(
      W2, S2, A_q4, A_s8, sorted_pair, tiles, num_tiles, w2_pair_out, w2_pair_s32, width, hidden);
}

template <int kColGroup>
inline void launch_mxfp4_prefill_w4a4_w2_direct_bf16(
    dim3 grid, cudaStream_t stream,
    const uint8_t* W2, const uint8_t* S2, const uint8_t* A_q4, const uint8_t* A_s8,
    const int32_t* sorted_pair, const MoeTile* tiles, const int32_t* num_tiles,
    __nv_bfloat16* out_bf16, int top_k, int width, int hidden) {
  static const bool smem_ok = [] {
    cudaFuncSetAttribute(k_mxfp4_prefill_w4a4_w2_direct_bf16<kColGroup>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(W4A4W2PairSmem)));
    return true;
  }();
  (void)smem_ok;
  k_mxfp4_prefill_w4a4_w2_direct_bf16<kColGroup><<<grid, 256, sizeof(W4A4W2PairSmem), stream>>>(
      W2, S2, A_q4, A_s8, sorted_pair, tiles, num_tiles, out_bf16, top_k, width, hidden);
}

template <bool kOutF32, bool kAccum>
inline void launch_mxfp8_32x32_gemm_sm120(dim3 grid, cudaStream_t stream,
                                          const uint8_t* W, const uint8_t* Sw,
                                          const uint8_t* X, const uint8_t* Sx,
                                          void* Y, int64_t ldy, int M, int N, int K) {
  static const bool smem_ok = [] {
    cudaFuncSetAttribute(k_mxfp8_32x32_gemm_sm120<kOutF32, kAccum>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(sizeof(Mxfp8GemmSmem)));
    return true;
  }();
  (void)smem_ok;
  k_mxfp8_32x32_gemm_sm120<kOutF32, kAccum><<<grid, 256, sizeof(Mxfp8GemmSmem), stream>>>(
      W, Sw, X, Sx, Y, ldy, M, N, K);
}

bool Dsv41NativeKernels::quantize_fp8_32x32_to_nvfp4_ue4m3(Stream stream, uint64_t w_fp8,
                                                           uint64_t s_ue8m0, uint64_t out_q4,
                                                           uint64_t out_sf, size_t n, size_t k,
                                                           std::string& err) {
  if (n == 0 || k == 0) return true;
  if ((k & 31) != 0) {
    err = "quantize_fp8_32x32_to_nvfp4_ue4m3 requires k % 32 == 0";
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const int kb_pad4 = static_cast<int>((((k >> 4) + 3) / 4) * 4);
  const size_t n_pad128 = ((n + 127) / 128) * 128;
  const size_t sf_bytes = n_pad128 * static_cast<size_t>(kb_pad4);
  if (cudaMemsetAsync(reinterpret_cast<void*>(out_sf), 0, sf_bytes, cu_s) != cudaSuccess) {
    err = "cudaMemsetAsync failed in quantize_fp8_32x32_to_nvfp4_ue4m3";
    return false;
  }
  dim3 g(static_cast<uint32_t>(((k >> 4) + 7) / 8), static_cast<uint32_t>(n));
  k_quant_fp8_32x32_to_nvfp4_ue4m3<<<g, 128, 0, cu_s>>>(
      reinterpret_cast<const uint8_t*>(w_fp8), reinterpret_cast<const uint8_t*>(s_ue8m0),
      reinterpret_cast<uint8_t*>(out_q4), reinterpret_cast<uint8_t*>(out_sf), static_cast<int>(n),
      static_cast<int>(k), kb_pad4);
  const cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in quantize_fp8_32x32_to_nvfp4_ue4m3: ") +
          cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool Dsv41NativeKernels::quantize_bf16_to_nvfp4(Stream stream, uint64_t x_bf16, size_t ldx,
                                                uint64_t out_q4, uint64_t out_sf, size_t m,
                                                size_t k, std::string& err) {
  if (m == 0 || k == 0) return true;
  if ((k & 15u) != 0u || ldx < k) {
    err = "quantize_bf16_to_nvfp4 requires K multiple of 16 and ldx >= K";
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const size_t m_pad128 = ((m + 127) / 128) * 128;
  const int kb_pad4 = static_cast<int>((((k >> 4) + 3) / 4) * 4);
  if ((m & 127u) != 0u || (k & 63u) != 0u) {
    if (cudaMemsetAsync(reinterpret_cast<void*>(out_sf), 0,
                        m_pad128 * static_cast<size_t>(kb_pad4), cu_s) != cudaSuccess) {
      err = "cudaMemsetAsync failed in quantize_bf16_to_nvfp4";
      return false;
    }
  }
  launch_quant_bf16_to_nvfp4(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                             static_cast<int64_t>(ldx), reinterpret_cast<uint8_t*>(out_q4),
                             reinterpret_cast<uint8_t*>(out_sf), m, static_cast<int>(k), cu_s);
  const cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in quantize_bf16_to_nvfp4: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

static bool dsv41_lt_autotune_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("BLACKFOLD_DSV41_LT_AUTOTUNE");
    return !e || e[0] != '0';
  }();
  return on;
}

static void dsv41_select_best_lt_algo(cublasLtHandle_t lt, cublasLtMatmulDesc_t desc,
                                      cublasLtMatrixLayout_t lA, cublasLtMatrixLayout_t lB,
                                      cublasLtMatrixLayout_t lC, const void* w_words,
                                      const void* x_q4, void* y_bf16, void* lt_ws, size_t wsb,
                                      cudaStream_t cu_s, uint32_t m, uint32_t n, uint32_t k,
                                      cublasLtMatmulAlgo_t& out_algo, bool& out_ok) {
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb,
                                       sizeof(wsb));
  constexpr int kMaxHeur = 12;
  cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
  int ret = 0;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(cu_s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
  const int req_n = (dsv41_lt_autotune_enabled() && m >= 512 && !capturing) ? kMaxHeur : 1;
  if (cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, req_n, heurs, &ret) ==
          CUBLAS_STATUS_SUCCESS &&
      ret > 0) {
    out_algo = heurs[0].algo;
    out_ok = true;
    if (req_n > 1 && ret > 1) {
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
        const float alpha = 1.0f, beta = 0.0f;
        float best_ms = 1e30f;
        float ms0 = -1.0f;
        int best_idx = 0;
        for (int i = 0; i < ret; ++i) {
          if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
          if (cublasLtMatmul(lt, desc, &alpha, w_words, lA, x_q4, lB, &beta, y_bf16, lC, y_bf16, lC,
                             &heurs[i].algo, lt_ws, wsb, cu_s) != CUBLAS_STATUS_SUCCESS) {
            continue;
          }
          cudaEventRecord(ev0, cu_s);
          const bool ok_run =
              cublasLtMatmul(lt, desc, &alpha, w_words, lA, x_q4, lB, &beta, y_bf16, lC, y_bf16, lC,
                             &heurs[i].algo, lt_ws, wsb, cu_s) == CUBLAS_STATUS_SUCCESS;
          cudaEventRecord(ev1, cu_s);
          if (!ok_run || cudaEventSynchronize(ev1) != cudaSuccess) continue;
          float ms = 0.0f;
          cudaEventElapsedTime(&ms, ev0, ev1);
          if (i == 0) ms0 = ms;
          if (ms > 0.0f && ms < best_ms) {
            best_ms = ms;
            best_idx = i;
          }
        }
        out_algo = heurs[best_idx].algo;
        static const bool log_at = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_LT_AUTOTUNE_LOG");
          return e && e[0] == '1';
        }();
        if (log_at) {
          std::fprintf(stderr, "DSV41_LT_AUTOTUNE(m=%u n=%u k=%u): best=%d/%d ms0=%.3f best=%.3f\n",
                       m, n, k, best_idx, ret, ms0, best_ms);
        }
      }
      if (ev0) cudaEventDestroy(ev0);
      if (ev1) cudaEventDestroy(ev1);
    }
  }
  cublasLtMatmulPreferenceDestroy(pref);
}

bool Dsv41NativeKernels::linear(Stream stream, const Dsv41Linear& l, uint64_t x_bf16, size_t ldx,
                                uint64_t y, size_t ldy, Exl3DType y_dtype, size_t m,
                                uint64_t ws_w_bf16, const Exl3RopeOut* rope,
                                std::string& err, bool reuse_x_q8) const {
  if (m == 0 || l.n == 0 || l.k == 0) return true;
  const bool y_f32 = (y_dtype == Exl3DType::F32);
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);

  static const bool mxfp8_env_on = [] {
    const char* e = std::getenv("BLACKFOLD_DSV41_MXFP8");
    return !e || e[0] != '0';
  }();
  const bool prefill_dense_fp4_on = dsv41_prefill_dense_fp4_enabled();
  const bool use_mxfp4_dec = !g_force_exact_moe && (l.fp4_words != 0) && (l.fp4_scales != 0) &&
                             (m <= 64) && ((l.k & 31) == 0);
  const size_t nv_m_pad128 = ((m + 127) / 128) * 128;
  const size_t nv_kb_pad4 = (((static_cast<size_t>(l.k) >> 4) + 3) / 4) * 4;
  bool use_nvfp4_prefill =
      !use_mxfp4_dec && !g_force_exact_moe && !y_f32 && dsv41_prefill_nvfp4_enabled() &&
      (cublas_lt_ != nullptr) && (l.nvfp4_words != 0) && (l.nvfp4_scales != 0) && (m >= 128) &&
      ((m & 15) == 0) && ((l.k & 63) == 0) && ((l.n & 31) == 0) && ((ldy & 15) == 0) &&
      (ws_ != nullptr) && dsv41_device_is_sm120() &&
      ws_->ensure_nvfp4(m * static_cast<size_t>(l.k >> 1), nv_m_pad128 * nv_kb_pad4, cu_s);
  if (use_nvfp4_prefill) {
    const uint64_t akey = (static_cast<uint64_t>(m & 0xFFFFu) << 48) ^
                          (static_cast<uint64_t>(l.n & 0xFFFFu) << 32) ^
                          (static_cast<uint64_t>(l.k & 0xFFFFu) << 16) ^
                          static_cast<uint64_t>(ldy & 0xFFFFu);
    auto it = ws_->lt_algos.find(akey);
    const void* a_sf = reinterpret_cast<const void*>(l.nvfp4_scales);
    const void* b_sf = reinterpret_cast<const void*>(ws_->nvfp4_sf);
    if (it == ws_->lt_algos.end()) {
      MoeWorkspace::LtAlgoEntry entry{};
      cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
      cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
      bool lt_ok =
          cublasLtMatmulDescCreate(&entry.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
              CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                         sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                         sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm,
                                         sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm,
                                         sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf,
                                         sizeof(a_sf)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf,
                                         sizeof(b_sf)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&entry.lA, CUDA_R_4F_E2M1, l.k, l.n, l.k) ==
              CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&entry.lB, CUDA_R_4F_E2M1, l.k, m, l.k) ==
              CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&entry.lC, CUDA_R_16BF, l.n, m, static_cast<int64_t>(ldy)) ==
              CUBLAS_STATUS_SUCCESS;
      const bool can_reuse_early =
          reuse_x_q8 && ws_->last_quant_kind == MoeWorkspace::QuantCacheKind::Nvfp4 &&
          ws_->last_quant_x == x_bf16 && ws_->last_quant_ldx == ldx && ws_->last_quant_m == m &&
          ws_->last_quant_k == l.k && ws_->last_quant_stream == cu_s;
      if (lt_ok && !can_reuse_early && dsv41_lt_autotune_enabled() && m >= 512 &&
          !MoeWorkspace::is_capturing(cu_s)) {
        if ((m & 127u) != 0) {
          cudaMemsetAsync(ws_->nvfp4_sf, 0, nv_m_pad128 * nv_kb_pad4, cu_s);
        }
        launch_quant_bf16_to_nvfp4(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                   static_cast<int64_t>(ldx), ws_->nvfp4_q4, ws_->nvfp4_sf, m,
                                   static_cast<int>(l.k), cu_s);
        ws_->last_quant_kind = MoeWorkspace::QuantCacheKind::Nvfp4;
        ws_->last_quant_x = x_bf16;
        ws_->last_quant_ldx = ldx;
        ws_->last_quant_m = m;
        ws_->last_quant_k = l.k;
        ws_->last_quant_stream = cu_s;
      }
      if (lt_ok) {
        dsv41_select_best_lt_algo(
            cublas_lt_, entry.desc, entry.lA, entry.lB, entry.lC,
            reinterpret_cast<const void*>(l.nvfp4_words), ws_->nvfp4_q4,
            reinterpret_cast<void*>(y), ws_->lt_ws, MoeWorkspace::kLtWsBytes, cu_s,
            static_cast<uint32_t>(m), static_cast<uint32_t>(l.n), static_cast<uint32_t>(l.k),
            entry.algo, entry.ok);
      }
      if (!entry.ok) {
        if (entry.lC) { cublasLtMatrixLayoutDestroy(entry.lC); entry.lC = nullptr; }
        if (entry.lB) { cublasLtMatrixLayoutDestroy(entry.lB); entry.lB = nullptr; }
        if (entry.lA) { cublasLtMatrixLayoutDestroy(entry.lA); entry.lA = nullptr; }
        if (entry.desc) { cublasLtMatmulDescDestroy(entry.desc); entry.desc = nullptr; }
      }
      it = ws_->lt_algos.emplace(akey, entry).first;
    }
    const auto& entry = it->second;
    if (entry.ok) {
      const bool can_reuse = reuse_x_q8 &&
                             ws_->last_quant_kind == MoeWorkspace::QuantCacheKind::Nvfp4 &&
                             ws_->last_quant_x == x_bf16 && ws_->last_quant_ldx == ldx &&
                             ws_->last_quant_m == m && ws_->last_quant_k == l.k &&
                             ws_->last_quant_stream == cu_s;
      if (!can_reuse) {
        if ((m & 127u) != 0) {
          cudaMemsetAsync(ws_->nvfp4_sf, 0, nv_m_pad128 * nv_kb_pad4, cu_s);
        }
        launch_quant_bf16_to_nvfp4(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                   static_cast<int64_t>(ldx), ws_->nvfp4_q4, ws_->nvfp4_sf, m,
                                   static_cast<int>(l.k), cu_s);
        ws_->last_quant_kind = MoeWorkspace::QuantCacheKind::Nvfp4;
        ws_->last_quant_x = x_bf16;
        ws_->last_quant_ldx = ldx;
        ws_->last_quant_m = m;
        ws_->last_quant_k = l.k;
        ws_->last_quant_stream = cu_s;
      }
      cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf,
                                     sizeof(a_sf));
      cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf,
                                     sizeof(b_sf));
      const float alpha = 1.0f, beta = 0.0f;
      cublasStatus_t st = cublasLtMatmul(
          cublas_lt_, entry.desc, &alpha, reinterpret_cast<const void*>(l.nvfp4_words), entry.lA,
          ws_->nvfp4_q4, entry.lB, &beta, reinterpret_cast<void*>(y), entry.lC,
          reinterpret_cast<void*>(y), entry.lC, &entry.algo, ws_->lt_ws, MoeWorkspace::kLtWsBytes,
          cu_s);
      if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasLtMatmul(NVFP4) failed in Dsv41NativeKernels::linear";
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
        err = std::string("CUDA error in Dsv41NativeKernels::linear(NVFP4): ") +
              cudaGetErrorString(ce);
        return false;
      }
      return true;
    }
    use_nvfp4_prefill = false;
  }
  const bool use_mxfp4_prefill =
      !use_mxfp4_dec && !g_force_exact_moe && prefill_dense_fp4_on &&
      (l.pf4_words != 0) && (l.pf4_scales != 0) && (m >= 128) && ((l.k & 63) == 0) &&
      ((l.n & 31) == 0) && (ws_ != nullptr) && dsv41_device_is_sm120() &&
      ws_->ensure_w4a4(m * static_cast<size_t>(l.k >> 3),
                       m * static_cast<size_t>(l.k >> 5), 0, 0, cu_s);
  const bool use_mxfp8 = !use_mxfp4_dec && !use_mxfp4_prefill && !g_force_exact_moe &&
                         mxfp8_env_on && (l.fmt == 1) && (m >= 128) && ((l.k & 63) == 0) &&
                         ((l.n & 31) == 0) && (ws_ != nullptr) && dsv41_device_is_sm120() &&
                         ws_->ensure_mxfp8(m * static_cast<size_t>(l.k),
                                           m * static_cast<size_t>(l.k >> 5), cu_s);
  const bool use_cublas =
      !use_mxfp4_dec && !use_mxfp4_prefill && !use_mxfp8 && (cublas_ != nullptr) &&
      ((l.fmt == 2 && m > 12) || (l.fmt == 1 && m > 32 && ws_w_bf16 != 0));
  if (use_mxfp4_dec) {
    if (ws_ && !reuse_x_q8) ws_->reset_quant_cache();
    const bool use_mxfp4_dec_tc =
        dsv41_dec_dense_tc_enabled() && (m >= static_cast<size_t>(dsv41_dec_dense_tc_min_m())) &&
        (m <= 64) && ((l.n & 31) == 0) && ((l.k & 31) == 0) && dsv41_device_is_sm120();
    if (use_mxfp4_dec_tc) {
      if (ws_) ws_->ensure_sh_gu(64ull * 5120ull * 2ull, cu_s);
      launch_mxfp4_f16s_tc_gemm(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                static_cast<int64_t>(ldx),
                                reinterpret_cast<const uint8_t*>(l.fp4_words),
                                reinterpret_cast<const __half*>(l.fp4_scales),
                                reinterpret_cast<void*>(y), static_cast<int64_t>(ldy),
                                y_f32 ? 1 : 0, m, static_cast<int>(l.n), static_cast<int>(l.k),
                                cu_s, ws_ ? ws_->sh_gu_f32 : nullptr,
                                ws_ ? ws_->sh_gu_cap : 0);
    } else {
      launch_mxfp4_f16s_gemv_mr(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                static_cast<int64_t>(ldx),
                                reinterpret_cast<const uint8_t*>(l.fp4_words),
                                reinterpret_cast<const __half*>(l.fp4_scales),
                                reinterpret_cast<void*>(y), static_cast<int64_t>(ldy),
                                y_f32 ? 1 : 0, m, static_cast<int>(l.n), static_cast<int>(l.k),
                                cu_s);
    }
  } else if (use_mxfp4_prefill) {
    const bool can_reuse = reuse_x_q8 &&
                           ws_->last_quant_kind == MoeWorkspace::QuantCacheKind::Mxfp4H32 &&
                           ws_->last_quant_x == x_bf16 && ws_->last_quant_ldx == ldx &&
                           ws_->last_quant_m == m && ws_->last_quant_k == l.k &&
                           ws_->last_quant_stream == cu_s;
    if (!can_reuse) {
      launch_quant_bf16_to_mxfp4_h32(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                     static_cast<int64_t>(ldx), ws_->w4a4_q4, ws_->w4a4_s8, m,
                                     static_cast<int>(l.k), cu_s);
      ws_->last_quant_kind = MoeWorkspace::QuantCacheKind::Mxfp4H32;
      ws_->last_quant_x = x_bf16;
      ws_->last_quant_ldx = ldx;
      ws_->last_quant_m = m;
      ws_->last_quant_k = l.k;
      ws_->last_quant_stream = cu_s;
    }
    dim3 gg(static_cast<uint32_t>((l.n + 127) / 128), static_cast<uint32_t>((m + 127) / 128));
    if (y_f32) {
      launch_mxfp4_gemm_sm120<true, false>(
          gg, cu_s,
          reinterpret_cast<const uint8_t*>(l.pf4_words),
          reinterpret_cast<const uint8_t*>(l.pf4_scales),
          reinterpret_cast<const uint8_t*>(ws_->w4a4_q4), ws_->w4a4_s8,
          reinterpret_cast<void*>(y), static_cast<int64_t>(ldy), static_cast<int>(m),
          static_cast<int>(l.n), static_cast<int>(l.k));
    } else {
      launch_mxfp4_gemm_sm120<false, false>(
          gg, cu_s,
          reinterpret_cast<const uint8_t*>(l.pf4_words),
          reinterpret_cast<const uint8_t*>(l.pf4_scales),
          reinterpret_cast<const uint8_t*>(ws_->w4a4_q4), ws_->w4a4_s8,
          reinterpret_cast<void*>(y), static_cast<int64_t>(ldy), static_cast<int>(m),
          static_cast<int>(l.n), static_cast<int>(l.k));
    }
  } else if (use_mxfp8) {
    const bool can_reuse = reuse_x_q8 &&
                           ws_->last_quant_kind == MoeWorkspace::QuantCacheKind::Mxfp8 &&
                           ws_->last_quant_x == x_bf16 && ws_->last_quant_ldx == ldx &&
                           ws_->last_quant_m == m && ws_->last_quant_k == l.k &&
                           ws_->last_quant_stream == cu_s;
    if (!can_reuse) {
      dim3 qg(static_cast<uint32_t>(((l.k >> 5) + 15) / 16), static_cast<uint32_t>(m));
      k_quant_bf16_to_fp8_1x32<<<qg, 128, 0, cu_s>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(ldx),
          reinterpret_cast<uint32_t*>(ws_->mxfp8_x_q8), ws_->mxfp8_x_s8, static_cast<int>(m),
          static_cast<int>(l.k));
      ws_->last_quant_kind = MoeWorkspace::QuantCacheKind::Mxfp8;
      ws_->last_quant_x = x_bf16;
      ws_->last_quant_ldx = ldx;
      ws_->last_quant_m = m;
      ws_->last_quant_k = l.k;
      ws_->last_quant_stream = cu_s;
    }
    dim3 gg(static_cast<uint32_t>((l.n + 127) / 128), static_cast<uint32_t>((m + 127) / 128));
    if (y_f32) {
      launch_mxfp8_32x32_gemm_sm120<true, false>(
          gg, cu_s,
          reinterpret_cast<const uint8_t*>(l.words), reinterpret_cast<const uint8_t*>(l.scales),
          ws_->mxfp8_x_q8, ws_->mxfp8_x_s8, reinterpret_cast<void*>(y), static_cast<int64_t>(ldy),
          static_cast<int>(m), static_cast<int>(l.n), static_cast<int>(l.k));
    } else {
      launch_mxfp8_32x32_gemm_sm120<false, false>(
          gg, cu_s,
          reinterpret_cast<const uint8_t*>(l.words), reinterpret_cast<const uint8_t*>(l.scales),
          ws_->mxfp8_x_q8, ws_->mxfp8_x_s8, reinterpret_cast<void*>(y), static_cast<int64_t>(ldy),
          static_cast<int>(m), static_cast<int>(l.n), static_cast<int>(l.k));
    }
  } else if (use_cublas) {
    if (ws_ && !reuse_x_q8) ws_->reset_quant_cache();
    uint64_t w_bf16 = l.words;
    if (l.fmt == 1) {
      launch_unpack_fp8_32x32_bf16(l.words, l.scales, ws_w_bf16, static_cast<int>(l.n),
                                   static_cast<int>(l.k), cu_s);
      w_bf16 = ws_w_bf16;
    } else if (l.fmt == 3) {
      dim3 ugrid(static_cast<uint32_t>(((l.k >> 4) + 31) / 32),
                 static_cast<uint32_t>((l.n + 7) / 8));
      dim3 ublk(32, 8);
      k_unpack_fp8_1x32_bf16_vec<<<ugrid, ublk, 0, cu_s>>>(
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
    if (ws_ && !reuse_x_q8) ws_->reset_quant_cache();
    launch_fp8_gemv_mr(reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(ldx),
                       reinterpret_cast<const uint8_t*>(l.words),
                       reinterpret_cast<const uint8_t*>(l.scales), reinterpret_cast<void*>(y),
                       static_cast<int64_t>(ldy), y_f32 ? 1 : 0, m, static_cast<int>(l.n),
                       static_cast<int>(l.k), cu_s);
  } else if (l.fmt == 2) {
    if (ws_ && !reuse_x_q8) ws_->reset_quant_cache();
    launch_bf16_gemv_mr(reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(ldx),
                        reinterpret_cast<const __nv_bfloat16*>(l.words), reinterpret_cast<void*>(y),
                        static_cast<int64_t>(ldy), y_f32 ? 1 : 0, m, static_cast<int>(l.n),
                        static_cast<int>(l.k), cu_s);
  } else if (l.fmt == 3) {
    if (ws_ && !reuse_x_q8) ws_->reset_quant_cache();
    if (y_f32 && l.n <= 1024 && m >= 1 && m <= 8 && ((l.k & 31) == 0)) {
      launch_fp8_1x32_gemv_1row_4w(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                   static_cast<int64_t>(ldx),
                                   reinterpret_cast<const uint8_t*>(l.words),
                                   reinterpret_cast<const uint8_t*>(l.scales),
                                   reinterpret_cast<float*>(y), static_cast<int64_t>(ldy), m,
                                   static_cast<int>(l.n), static_cast<int>(l.k), cu_s);
    } else if (y_f32 && l.n <= 1024 && m >= 9 && m <= 32 && ((l.k & 31) == 0)) {
      launch_fp8_1x32_gemv_1row_4w_tiled(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                         static_cast<int64_t>(ldx),
                                         reinterpret_cast<const uint8_t*>(l.words),
                                         reinterpret_cast<const uint8_t*>(l.scales),
                                         reinterpret_cast<float*>(y), static_cast<int64_t>(ldy), m,
                                         static_cast<int>(l.n), static_cast<int>(l.k), cu_s);
    } else if (!g_force_exact_moe && m >= 9u && m <= 64 && ((l.k & 31) == 0) &&
               (ws_ != nullptr) && dsv41_device_is_sm120() &&
               ws_->ensure_mxfp8(m * static_cast<size_t>(l.k), m * static_cast<size_t>(l.k >> 5),
                                 cu_s)) {
      dim3 qg(static_cast<uint32_t>(((l.k >> 5) + 15) / 16), static_cast<uint32_t>(m));
      k_quant_bf16_to_fp8_1x32<<<qg, 128, 0, cu_s>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(ldx),
          reinterpret_cast<uint32_t*>(ws_->mxfp8_x_q8), ws_->mxfp8_x_s8, static_cast<int>(m),
          static_cast<int>(l.k));
      launch_fp8_1x32_tc_gemm_sm120(ws_->mxfp8_x_q8, ws_->mxfp8_x_s8,
                                    reinterpret_cast<const uint8_t*>(l.words),
                                    reinterpret_cast<const uint8_t*>(l.scales),
                                    reinterpret_cast<void*>(y), static_cast<int64_t>(ldy), y_f32, m,
                                    static_cast<int>(l.n), static_cast<int>(l.k), cu_s,
                                    ws_ ? ws_->sh_gu_f32 : nullptr,
                                    ws_ ? ws_->sh_gu_cap : 0);
    } else {
      launch_fp8_1x32_gemv_mr(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                              static_cast<int64_t>(ldx), reinterpret_cast<const uint8_t*>(l.words),
                              reinterpret_cast<const uint8_t*>(l.scales),
                              reinterpret_cast<void*>(y), static_cast<int64_t>(ldy), y_f32 ? 1 : 0,
                              m, static_cast<int>(l.n), static_cast<int>(l.k), cu_s);
    }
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

bool Dsv41NativeKernels::supports_bf16_experts_out(const Dsv41Experts& ex, size_t r) noexcept {
  if (!ex.is_native || g_force_exact_moe || r < dsv41_w4a4_min_r() || !dsv41_device_is_sm120())
    return false;
  const int n_routed = static_cast<int>(ex.count - 1u);
  if (n_routed <= 0 || n_routed > kMaxGroupedExperts) return false;
  if ((ex.dims & 63u) != 0 || (ex.width & 63u) != 0) return false;
  static const bool w4a8_env_on = [] {
    const char* e = std::getenv("BLACKFOLD_DSV41_W4A8");
    return !e || e[0] != '0';
  }();
  if (!dsv41_prefill_w4a4_enabled() && !w4a8_env_on) return false;
  if (ex.sh_w1.present()) {
    const bool has_pf4_sh =
        dsv41_prefill_dense_fp4_enabled() && ex.sh_w1.pf4_words != 0 && ex.sh_w1.pf4_scales != 0 &&
        ex.sh_w3.pf4_words != 0 && ex.sh_w3.pf4_scales != 0 && ex.sh_w2.pf4_words != 0 &&
        ex.sh_w2.pf4_scales != 0;
    static const bool mxfp8_sh_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_MXFP8");
      return !e || e[0] != '0';
    }();
    if (!has_pf4_sh && !mxfp8_sh_on) return false;
  }
  return true;
}

bool Dsv41NativeKernels::prepare_fused_hc_quant(Stream stream, size_t rows, size_t d,
                                                bool need_h32, bool need_raw,
                                                uint32_t** out_h32_q4, uint8_t** out_h32_s8,
                                                uint32_t** out_raw_q4, uint8_t** out_raw_s8) const {
  if (out_h32_q4) *out_h32_q4 = nullptr;
  if (out_h32_s8) *out_h32_s8 = nullptr;
  if (out_raw_q4) *out_raw_q4 = nullptr;
  if (out_raw_s8) *out_raw_s8 = nullptr;
  if (ws_) ws_->reset_quant_cache();
  if (!ws_ || g_force_exact_moe || !dsv41_hc_fused_quant_enabled() || !dsv41_device_is_sm120() ||
      rows < 128 || d == 0 || (d & 31u) != 0u || (!need_h32 && !need_raw)) {
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const size_t q4_u32 = rows * (d >> 3);
  const size_t s8_b = rows * (d >> 5);
  if (need_raw) {
    if (!ws_->ensure_w4a4(q4_u32, s8_b, 0, 0, cu_s)) return false;
    if (need_h32 && !ws_->ensure_w4a4_h32(q4_u32, s8_b, cu_s)) return false;
    if (out_raw_q4) *out_raw_q4 = ws_->w4a4_q4;
    if (out_raw_s8) *out_raw_s8 = ws_->w4a4_s8;
    if (need_h32) {
      if (out_h32_q4) *out_h32_q4 = ws_->w4a4_h32_q4;
      if (out_h32_s8) *out_h32_s8 = ws_->w4a4_h32_s8;
    }
    return true;
  }
  // H32-only (for amix -> linear() wq_a/wkv): store directly in w4a4_q4/w4a4_s8
  if (!ws_->ensure_w4a4(q4_u32, s8_b, 0, 0, cu_s)) return false;
  if (out_h32_q4) *out_h32_q4 = ws_->w4a4_q4;
  if (out_h32_s8) *out_h32_s8 = ws_->w4a4_s8;
  return true;
}

void Dsv41NativeKernels::mark_fused_hc_quant(Stream stream, uint64_t x_bf16, size_t rows, size_t d,
                                             bool has_h32, bool has_raw) const {
  if (!ws_) return;
  ws_->reset_quant_cache();
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  if (has_h32 && !has_raw) {
    ws_->last_quant_kind = MoeWorkspace::QuantCacheKind::Mxfp4H32;
    ws_->last_quant_x = x_bf16;
    ws_->last_quant_ldx = d;
    ws_->last_quant_m = rows;
    ws_->last_quant_k = d;
    ws_->last_quant_stream = cu_s;
  } else if (has_h32 && has_raw) {
    ws_->dual_quant_valid = true;
    ws_->dual_quant_x = x_bf16;
    ws_->dual_quant_ldx = d;
    ws_->dual_quant_m = rows;
    ws_->dual_quant_k = d;
    ws_->dual_quant_stream = cu_s;
  }
}

bool Dsv41NativeKernels::prepare_fused_hc_nvfp4(Stream stream, size_t rows, size_t d,
                                                uint8_t** out_nv_q4, uint8_t** out_nv_sf) const {
  if (out_nv_q4) *out_nv_q4 = nullptr;
  if (out_nv_sf) *out_nv_sf = nullptr;
  if (ws_) ws_->reset_quant_cache();
  if (!ws_ || !cublas_lt_ || g_force_exact_moe || !dsv41_hc_fused_nvfp4_enabled() ||
      !dsv41_prefill_nvfp4_enabled() || !dsv41_device_is_sm120() || rows < 512 ||
      (rows & 127u) != 0u || d == 0 || (d & 63u) != 0u) {
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const size_t q4_bytes = rows * (d >> 1);
  const size_t sf_bytes = rows * (d >> 4);
  if (!ws_->ensure_nvfp4(q4_bytes, sf_bytes, cu_s)) return false;
  if (out_nv_q4) *out_nv_q4 = ws_->nvfp4_q4;
  if (out_nv_sf) *out_nv_sf = ws_->nvfp4_sf;
  return true;
}

void Dsv41NativeKernels::mark_fused_hc_nvfp4(Stream stream, uint64_t x_bf16, size_t rows,
                                             size_t d) const {
  if (!ws_) return;
  ws_->reset_quant_cache();
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  ws_->last_quant_kind = MoeWorkspace::QuantCacheKind::Nvfp4;
  ws_->last_quant_x = x_bf16;
  ws_->last_quant_ldx = d;
  ws_->last_quant_m = rows;
  ws_->last_quant_k = d;
  ws_->last_quant_stream = cu_s;
}

bool Dsv41NativeKernels::linear_nvfp4_prequant(Stream stream, const Dsv41Linear& l, uint64_t x_q4,
                                               uint64_t x_sf, uint64_t y, size_t ldy, size_t m,
                                               std::string& err) const {
  if (m == 0 || l.n == 0 || l.k == 0) return true;
  if (g_force_exact_moe || !dsv41_prefill_nvfp4_enabled() || !cublas_lt_ || !ws_ ||
      l.nvfp4_words == 0 || l.nvfp4_scales == 0 || x_q4 == 0 || x_sf == 0 || m < 128 ||
      ((m & 15u) != 0) || ((l.k & 63u) != 0) || ((l.n & 31u) != 0) || ((ldy & 15u) != 0) ||
      !dsv41_device_is_sm120()) {
    err = "linear_nvfp4_prequant preconditions not met";
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const uint64_t akey = (static_cast<uint64_t>(m & 0xFFFFu) << 48) ^
                        (static_cast<uint64_t>(l.n & 0xFFFFu) << 32) ^
                        (static_cast<uint64_t>(l.k & 0xFFFFu) << 16) ^
                        static_cast<uint64_t>(ldy & 0xFFFFu);
  auto it = ws_->lt_algos.find(akey);
  const void* a_sf = reinterpret_cast<const void*>(l.nvfp4_scales);
  const void* b_sf = reinterpret_cast<const void*>(x_sf);
  if (it == ws_->lt_algos.end()) {
    MoeWorkspace::LtAlgoEntry entry{};
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    bool lt_ok =
        cublasLtMatmulDescCreate(&entry.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                       sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                       sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm,
                                       sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm,
                                       sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf,
                                       sizeof(a_sf)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf,
                                       sizeof(b_sf)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&entry.lA, CUDA_R_4F_E2M1, l.k, l.n, l.k) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&entry.lB, CUDA_R_4F_E2M1, l.k, m, l.k) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&entry.lC, CUDA_R_16BF, l.n, m, static_cast<int64_t>(ldy)) ==
            CUBLAS_STATUS_SUCCESS;
    if (lt_ok) {
      dsv41_select_best_lt_algo(
          cublas_lt_, entry.desc, entry.lA, entry.lB, entry.lC,
          reinterpret_cast<const void*>(l.nvfp4_words), reinterpret_cast<const void*>(x_q4),
          reinterpret_cast<void*>(y), ws_->lt_ws, MoeWorkspace::kLtWsBytes, cu_s,
          static_cast<uint32_t>(m), static_cast<uint32_t>(l.n), static_cast<uint32_t>(l.k),
          entry.algo, entry.ok);
    }
    if (!entry.ok) {
      if (entry.lC) { cublasLtMatrixLayoutDestroy(entry.lC); entry.lC = nullptr; }
      if (entry.lB) { cublasLtMatrixLayoutDestroy(entry.lB); entry.lB = nullptr; }
      if (entry.lA) { cublasLtMatrixLayoutDestroy(entry.lA); entry.lA = nullptr; }
      if (entry.desc) { cublasLtMatmulDescDestroy(entry.desc); entry.desc = nullptr; }
    }
    it = ws_->lt_algos.emplace(akey, entry).first;
  }
  const auto& entry = it->second;
  if (!entry.ok) {
    err = "cublasLtMatmul(NVFP4 prequant) algo selection failed";
    return false;
  }
  cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf,
                                 sizeof(a_sf));
  cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf,
                                 sizeof(b_sf));
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      cublas_lt_, entry.desc, &alpha, reinterpret_cast<const void*>(l.nvfp4_words), entry.lA,
      reinterpret_cast<const void*>(x_q4), entry.lB, &beta, reinterpret_cast<void*>(y), entry.lC,
      reinterpret_cast<void*>(y), entry.lC, &entry.algo, ws_->lt_ws, MoeWorkspace::kLtWsBytes,
      cu_s);
  if (st != CUBLAS_STATUS_SUCCESS) {
    err = "cublasLtMatmul(NVFP4 prequant) failed";
    return false;
  }
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    err = std::string("CUDA error in linear_nvfp4_prequant: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool Dsv41NativeKernels::quantize_bf16_band_to_cached_nvfp4(Stream stream, uint64_t x_bf16,
                                                            size_t ldx, size_t k, size_t sp_n,
                                                            size_t sub_sp_n, size_t band_idx,
                                                            size_t world) const {
  if (!ws_ || !cublas_lt_ || g_force_exact_moe || !dsv41_prefill_nvfp4_enabled() ||
      !dsv41_device_is_sm120() || sub_sp_n == 0 || sp_n == 0 || world == 0 ||
      ((k & 63u) != 0) || ((ldx & 7u) != 0) || ((x_bf16 & 15u) != 0)) {
    return false;
  }
  const size_t m = world * sub_sp_n;
  if (m < 128 || ((m & 15u) != 0)) return false;
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const size_t nv_m_pad128 = ((m + 127) / 128) * 128;
  const size_t nv_kb_pad4 = (((k >> 4) + 3) / 4) * 4;
  if (!ws_->ensure_nvfp4(m * (k >> 1), nv_m_pad128 * nv_kb_pad4, cu_s)) return false;
  if ((m & 127u) != 0) {
    cudaMemsetAsync(ws_->nvfp4_sf, 0, nv_m_pad128 * nv_kb_pad4, cu_s);
  }
  dim3 g(static_cast<uint32_t>(((k >> 4) + 127) / 128), static_cast<uint32_t>(m));
  k_quant_bf16_to_nvfp4_vec_band<<<g, 256, 0, cu_s>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(ldx),
      reinterpret_cast<uint32_t*>(ws_->nvfp4_q4), ws_->nvfp4_sf, static_cast<int>(m),
      static_cast<int>(k), static_cast<int>(nv_kb_pad4), static_cast<int>(sp_n),
      static_cast<int>(sub_sp_n), static_cast<int>(band_idx * sub_sp_n));
  ws_->reset_quant_cache();
  ws_->last_quant_kind = MoeWorkspace::QuantCacheKind::Nvfp4;
  ws_->last_quant_x = x_bf16;
  ws_->last_quant_ldx = ldx;
  ws_->last_quant_m = m;
  ws_->last_quant_k = k;
  ws_->last_quant_stream = cu_s;
  return true;
}

bool Dsv41NativeKernels::prepare_fused_hc_raw_and_nvfp4(Stream stream, size_t rows, size_t d,
                                                        uint32_t** out_raw_q4,
                                                        uint8_t** out_raw_s8,
                                                        uint8_t** out_nv_q4,
                                                        uint8_t** out_nv_sf) const {
  if (out_raw_q4) *out_raw_q4 = nullptr;
  if (out_raw_s8) *out_raw_s8 = nullptr;
  if (out_nv_q4) *out_nv_q4 = nullptr;
  if (out_nv_sf) *out_nv_sf = nullptr;
  if (ws_) ws_->reset_quant_cache();
  if (!ws_ || !cublas_lt_ || g_force_exact_moe || !dsv41_hc_fused_quant_enabled() ||
      !dsv41_hc_fused_nvfp4_enabled() || !dsv41_prefill_nvfp4_enabled() ||
      !dsv41_shared_nvfp4_enabled() || !dsv41_device_is_sm120() || rows < 512 || d == 0 ||
      (d & 63u) != 0u) {
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const size_t raw_q4_u32 = rows * (d >> 3);
  const size_t raw_s8_b = rows * (d >> 5);
  const size_t r_lt = (rows + 15u) & ~15u;
  const size_t nv_m_pad128 = (r_lt + 127u) & ~127u;
  const size_t nv_kb_pad4 = (((d >> 4) + 3u) / 4u) * 4u;
  const size_t nv_q4_b = r_lt * (d >> 1);
  const size_t nv_sf_b = nv_m_pad128 * nv_kb_pad4;
  if (!ws_->ensure_w4a4(raw_q4_u32, raw_s8_b, 0, 0, cu_s) ||
      !ws_->ensure_nvfp4(nv_q4_b, nv_sf_b, cu_s)) {
    return false;
  }
  if (r_lt > rows) {
    cudaMemsetAsync(ws_->nvfp4_q4 + rows * (d >> 1), 0, (r_lt - rows) * (d >> 1), cu_s);
  }
  if ((rows & 127u) != 0u) {
    const size_t last_tile_off = (rows >> 7) * 128ull * nv_kb_pad4;
    cudaMemsetAsync(ws_->nvfp4_sf + last_tile_off, 0, 128ull * nv_kb_pad4, cu_s);
  }
  if (out_raw_q4) *out_raw_q4 = ws_->w4a4_q4;
  if (out_raw_s8) *out_raw_s8 = ws_->w4a4_s8;
  if (out_nv_q4) *out_nv_q4 = ws_->nvfp4_q4;
  if (out_nv_sf) *out_nv_sf = ws_->nvfp4_sf;
  return true;
}

void Dsv41NativeKernels::mark_fused_hc_raw_and_nvfp4(Stream stream, uint64_t x_bf16, size_t rows,
                                                     size_t d) const {
  if (!ws_) return;
  ws_->reset_quant_cache();
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  ws_->dual_nv_valid = true;
  ws_->dual_quant_x = x_bf16;
  ws_->dual_quant_ldx = d;
  ws_->dual_quant_m = rows;
  ws_->dual_quant_k = d;
  ws_->dual_quant_stream = cu_s;
}

void Dsv41NativeKernels::invalidate_quant_cache() const {
  if (ws_) ws_->reset_quant_cache();
}

bool Dsv41NativeKernels::linear_wo_a_batched(Stream stream, const Dsv41Linear* ls, size_t groups,
                                             uint64_t x_bf16, size_t ldx, size_t x_group_stride,
                                             uint64_t y_bf16, size_t ldy, size_t m) const {
  if (g_force_exact_moe || !dsv41_dec_dense_tc_enabled() || !dsv41_device_is_sm120()) return false;
  if (groups == 0 || groups > 8 || m < static_cast<size_t>(dsv41_dec_dense_tc_min_m()) || m > 64) {
    return false;
  }
  const uint32_t n = ls[0].n;
  const uint32_t k = ls[0].k;
  if (n == 0 || k == 0 || (n & 15u) != 0 || (k & 31u) != 0) return false;
  WoAGroupPtrs ptrs{};
  for (size_t g = 0; g < groups; ++g) {
    if (!ls[g].present() || ls[g].fp4_words == 0 || ls[g].fp4_scales == 0 || ls[g].n != n ||
        ls[g].k != k) {
      return false;
    }
    ptrs.w[g] = reinterpret_cast<const uint8_t*>(ls[g].fp4_words);
    ptrs.s[g] = reinterpret_cast<const __half*>(ls[g].fp4_scales);
  }
  cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
  if (ws_) ws_->reset_quant_cache();
  const int M = static_cast<int>(m);
  const int N = static_cast<int>(n);
  const int K = static_cast<int>(k);
  dim3 grid(static_cast<uint32_t>((N + 15) / 16), 1u, static_cast<uint32_t>(groups));
  const auto* X = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
  auto* Y = reinterpret_cast<__nv_bfloat16*>(y_bf16);
  bool all_w_aligned16 = ((K & 255) == 0);
  for (size_t g = 0; g < groups && all_w_aligned16; ++g) {
    if ((ls[g].fp4_words & 15u) != 0) all_w_aligned16 = false;
  }
  if (dsv41_dec_coal128_enabled() && all_w_aligned16) {
    static const int woa_sk_want = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_WOA_SPLIT_K"); e && e[0]) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 1 && v <= 8) return static_cast<int>(v);
      }
      return 6;  // 16 N-tiles * 2 groups * 6 = 192 CTAs (exact 4 CTAs/SM on 48 GB10 SMs)
    }();
    int split_k = 1;
    const size_t total_n = groups * static_cast<size_t>(N);
    if (woa_sk_want > 1 && ws_ != nullptr && ws_->sh_gu_f32 != nullptr && (K >> 8) >= 4) {
      const size_t mn = m * total_n;
      const int max_by_cap = (mn > 0) ? static_cast<int>(ws_->sh_gu_cap / mn) : 1;
      const int max_by_k = std::max(1, (K >> 8) / 2);
      split_k = std::min({woa_sk_want, max_by_cap, max_by_k});
      if (split_k < 1) split_k = 1;
    }
    dim3 gsk(static_cast<uint32_t>((N + 15) / 16), static_cast<uint32_t>(split_k),
             static_cast<uint32_t>(groups));
    float* part_arg = (split_k > 1) ? ws_->sh_gu_f32 : nullptr;
    if (M <= 8)
      k_mxfp4_f16s_tc_gemm_batched_bf16_coal128<8><<<gsk, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
          static_cast<int64_t>(ldy), part_arg, M, N, K);
    else if (M <= 16)
      k_mxfp4_f16s_tc_gemm_batched_bf16_coal128<16><<<gsk, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
          static_cast<int64_t>(ldy), part_arg, M, N, K);
    else if (M <= 24)
      k_mxfp4_f16s_tc_gemm_batched_bf16_coal128<24><<<gsk, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
          static_cast<int64_t>(ldy), part_arg, M, N, K);
    else if (M <= 32)
      k_mxfp4_f16s_tc_gemm_batched_bf16_coal128<32><<<gsk, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
          static_cast<int64_t>(ldy), part_arg, M, N, K);
    else if (M <= 48)
      k_mxfp4_f16s_tc_gemm_batched_bf16_coal128<48><<<gsk, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
          static_cast<int64_t>(ldy), part_arg, M, N, K);
    else
      k_mxfp4_f16s_tc_gemm_batched_bf16_coal128<64><<<gsk, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
          static_cast<int64_t>(ldy), part_arg, M, N, K);
    if (split_k > 1) {
      const uint32_t rg = static_cast<uint32_t>((M * static_cast<int>(total_n) + 255) / 256);
      k_mxfp4_sk_reduce<false, false><<<rg, 256, 0, cu_s>>>(
          part_arg, Y, static_cast<int64_t>(ldy), M, static_cast<int>(total_n), split_k);
    }
    return cudaGetLastError() == cudaSuccess;
  }
  if (M <= 8)
    k_mxfp4_f16s_tc_gemm_batched_bf16<8><<<grid, 128, 0, cu_s>>>(
        X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
        static_cast<int64_t>(ldy), M, N, K);
  else if (M <= 16)
    k_mxfp4_f16s_tc_gemm_batched_bf16<16><<<grid, 128, 0, cu_s>>>(
        X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
        static_cast<int64_t>(ldy), M, N, K);
  else if (M <= 24)
    k_mxfp4_f16s_tc_gemm_batched_bf16<24><<<grid, 128, 0, cu_s>>>(
        X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
        static_cast<int64_t>(ldy), M, N, K);
  else if (M <= 32)
    k_mxfp4_f16s_tc_gemm_batched_bf16<32><<<grid, 128, 0, cu_s>>>(
        X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
        static_cast<int64_t>(ldy), M, N, K);
  else if (M <= 48)
    k_mxfp4_f16s_tc_gemm_batched_bf16<48><<<grid, 128, 0, cu_s>>>(
        X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
        static_cast<int64_t>(ldy), M, N, K);
  else
    k_mxfp4_f16s_tc_gemm_batched_bf16<64><<<grid, 128, 0, cu_s>>>(
        X, static_cast<int64_t>(ldx), static_cast<int64_t>(x_group_stride), ptrs, Y,
        static_cast<int64_t>(ldy), M, N, K);
  return cudaGetLastError() == cudaSuccess;
}

bool Dsv41NativeKernels::linear_attn_in_batched(Stream stream, const Dsv41Linear* ls,
                                                const uint64_t* ys, const size_t* ldys,
                                                const Exl3DType* dtypes, size_t ncalls,
                                                uint64_t x_bf16, size_t ldx, size_t m) const {
  if (g_force_exact_moe || !dsv41_dec_dense_tc_enabled() || !dsv41_device_is_sm120()) return false;
  if (ncalls < 2 || ncalls > 4 || m < static_cast<size_t>(dsv41_dec_dense_tc_min_m()) || m > 64) {
    return false;
  }
  const uint32_t k = ls[0].k;
  if (k == 0 || (k & 31u) != 0) return false;
  const int M = static_cast<int>(m);
  const int K = static_cast<int>(k);
  AttnInGroupDesc desc{};
  desc.ncalls = static_cast<int>(ncalls);
  bool coal_ok = dsv41_dec_coal128_enabled() && ((k & 255u) == 0);
  bool all_n32 = true;
  uint32_t total_n = 0;
  for (size_t i = 0; i < ncalls; ++i) {
    if (!ls[i].present() || ls[i].fp4_words == 0 || ls[i].fp4_scales == 0 || ls[i].k != k ||
        ls[i].n == 0 || (ls[i].n & 15u) != 0) {
      return false;
    }
    if ((ls[i].fp4_words & 15u) != 0) coal_ok = false;
    if ((ls[i].n & 31u) != 0) all_n32 = false;
    total_n += ls[i].n;
  }
  // Only use BN=32 when total_n >= 3072 (>= 96 CTAs -> >= 2 CTAs/SM on 48 GB10 SMs) so narrow
  // wq_a+wkv (total_n=1792) doesn't drop to 56 CTAs (83%-idle Wave 2 tail on C4/C8!).
  const bool use_coal_bn32 = coal_ok && all_n32 && (M >= 17 && M <= 32) && (total_n >= 3072u);
  const int tile_n = use_coal_bn32 ? 32 : 16;
  int total_blks = 0;
  for (size_t i = 0; i < ncalls; ++i) {
    desc.w[i] = reinterpret_cast<const uint8_t*>(ls[i].fp4_words);
    desc.s[i] = reinterpret_cast<const __half*>(ls[i].fp4_scales);
    desc.y[i] = reinterpret_cast<void*>(ys[i]);
    desc.ldy[i] = static_cast<int64_t>(ldys[i]);
    desc.n[i] = static_cast<int>(ls[i].n);
    desc.out_f32[i] = (dtypes[i] == Exl3DType::F32) ? 1u : 0u;
    desc.blk_off[i] = total_blks;
    total_blks += static_cast<int>((ls[i].n + static_cast<uint32_t>(tile_n - 1)) /
                                   static_cast<uint32_t>(tile_n));
  }
  desc.blk_off[ncalls] = total_blks;
  if (total_blks <= 0) return false;
  cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
  if (ws_) ws_->reset_quant_cache();
  const auto* X = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
  const uint32_t grid = static_cast<uint32_t>(total_blks);
  if (use_coal_bn32) {
    if (M <= 8)
      k_mxfp4_f16s_tc_gemm_attn_in_coal128<8, 2><<<grid, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), desc, M, K);
    else if (M <= 16)
      k_mxfp4_f16s_tc_gemm_attn_in_coal128<16, 2><<<grid, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), desc, M, K);
    else if (M <= 24)
      k_mxfp4_f16s_tc_gemm_attn_in_coal128<24, 2><<<grid, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), desc, M, K);
    else
      k_mxfp4_f16s_tc_gemm_attn_in_coal128<32, 2><<<grid, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), desc, M, K);
    return cudaGetLastError() == cudaSuccess;
  }
  if (coal_ok) {
    if (M <= 8)
      k_mxfp4_f16s_tc_gemm_attn_in_coal128<8, 1><<<grid, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), desc, M, K);
    else if (M <= 16)
      k_mxfp4_f16s_tc_gemm_attn_in_coal128<16, 1><<<grid, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), desc, M, K);
    else if (M <= 24)
      k_mxfp4_f16s_tc_gemm_attn_in_coal128<24, 1><<<grid, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), desc, M, K);
    else if (M <= 32)
      k_mxfp4_f16s_tc_gemm_attn_in_coal128<32, 1><<<grid, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), desc, M, K);
    else if (M <= 48)
      k_mxfp4_f16s_tc_gemm_attn_in_coal128<48, 1><<<grid, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), desc, M, K);
    else
      k_mxfp4_f16s_tc_gemm_attn_in_coal128<64, 1><<<grid, 128, 0, cu_s>>>(
          X, static_cast<int64_t>(ldx), desc, M, K);
    return cudaGetLastError() == cudaSuccess;
  }
  if (M <= 8)
    k_mxfp4_f16s_tc_gemm_attn_in<8, 1><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), desc,
                                                               M, K);
  else if (M <= 16)
    k_mxfp4_f16s_tc_gemm_attn_in<16, 1><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), desc,
                                                                M, K);
  else if (M <= 24)
    k_mxfp4_f16s_tc_gemm_attn_in<24, 1><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), desc,
                                                                M, K);
  else if (M <= 32)
    k_mxfp4_f16s_tc_gemm_attn_in<32, 1><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), desc,
                                                                M, K);
  else if (M <= 48)
    k_mxfp4_f16s_tc_gemm_attn_in<48, 1><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), desc,
                                                                M, K);
  else
    k_mxfp4_f16s_tc_gemm_attn_in<64, 1><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), desc,
                                                                M, K);
  return cudaGetLastError() == cudaSuccess;
}

bool Dsv41NativeKernels::bf16_tc_gemm_f32(Stream stream, uint64_t x_bf16, size_t ldx,
                                          uint64_t w_bf16, uint64_t y_f32, size_t m, size_t n,
                                          size_t k) const {
  if (!dsv41_device_is_sm120() || m == 0 || m > 48 || n == 0 || k < 64) return false;
  if ((k & 15u) != 0 || (ldx & 3u) != 0 || (x_bf16 & 7u) != 0 || (w_bf16 & 7u) != 0) return false;
  cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
  const int M = static_cast<int>(m);
  const int N = static_cast<int>(n);
  const int K = static_cast<int>(k);
  const int n_tiles = (N + 15) / 16;
  int split_k = 1;
  if (ws_ != nullptr && ws_->sh_gu_f32 != nullptr && n_tiles < 192) {
    const int want = (192 + n_tiles - 1) / n_tiles;  // target >= 192 CTAs (4 CTAs/SM on 48 SMs)
    const size_t mn = m * n;
    const int max_by_cap = (mn > 0) ? static_cast<int>(ws_->sh_gu_cap / mn) : 1;
    const int max_by_k = std::max(1, (K >> 5) / 8);
    split_k = std::min({want, max_by_cap, max_by_k, 8});
    if (split_k < 1) split_k = 1;
  }
  const auto* X = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
  const auto* W = reinterpret_cast<const __nv_bfloat16*>(w_bf16);
  auto* Y = reinterpret_cast<float*>(y_f32);
  float* part_arg = (split_k > 1) ? ws_->sh_gu_f32 : nullptr;
  dim3 grid(static_cast<uint32_t>(n_tiles), static_cast<uint32_t>(split_k));
  const bool use_bf16_coal128 =
      dsv41_dec_coal128_enabled() && ((K & 63) == 0) && ((w_bf16 & 15u) == 0);
  if (use_bf16_coal128) {
    if (M <= 8)
      k_bf16_tc_gemm_f32_coal128<8><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), W, Y,
                                                            part_arg, M, N, K);
    else if (M <= 16)
      k_bf16_tc_gemm_f32_coal128<16><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), W, Y,
                                                             part_arg, M, N, K);
    else if (M <= 24)
      k_bf16_tc_gemm_f32_coal128<24><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), W, Y,
                                                             part_arg, M, N, K);
    else if (M <= 32)
      k_bf16_tc_gemm_f32_coal128<32><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), W, Y,
                                                             part_arg, M, N, K);
    else
      k_bf16_tc_gemm_f32_coal128<48><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), W, Y,
                                                             part_arg, M, N, K);
  } else if (M <= 8)
    k_bf16_tc_gemm_f32_sk<8><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), W, Y, part_arg,
                                                     M, N, K);
  else if (M <= 16)
    k_bf16_tc_gemm_f32_sk<16><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), W, Y, part_arg,
                                                      M, N, K);
  else if (M <= 24)
    k_bf16_tc_gemm_f32_sk<24><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), W, Y, part_arg,
                                                      M, N, K);
  else if (M <= 32)
    k_bf16_tc_gemm_f32_sk<32><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), W, Y, part_arg,
                                                      M, N, K);
  else
    k_bf16_tc_gemm_f32_sk<48><<<grid, 128, 0, cu_s>>>(X, static_cast<int64_t>(ldx), W, Y, part_arg,
                                                      M, N, K);
  if (split_k > 1) {
    const uint32_t rg = static_cast<uint32_t>((M * N + 255) / 256);
    k_mxfp4_sk_reduce<true, false><<<rg, 256, 0, cu_s>>>(part_arg, Y, static_cast<int64_t>(N), M, N,
                                                         split_k);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool Dsv41NativeKernels::experts(Stream stream, const Dsv41Experts& ex, uint64_t x_bf16,
                                 size_t x_stride, uint64_t pick_i32, uint64_t wts_f32,
                                 uint64_t out_f32, uint64_t scratch_bf16, size_t r, size_t slots,
                                 float swiglu_limit, std::string& err,
                                 uint64_t ws_w_bf16, bool out_bf16, bool pad16_out_ok) const {
  if (!ex.is_native) {
    err = "Dsv41NativeKernels::experts called on non-native Dsv41Experts";
    return false;
  }
  if (r == 0) return true;
  if (out_bf16 && !supports_bf16_experts_out(ex, r)) {
    err = "Dsv41NativeKernels::experts(out_bf16=true) called on unsupported shape/mode";
    return false;
  }
  const auto cu_s = reinterpret_cast<cudaStream_t>(stream);
  const int n_routed = static_cast<int>(ex.count - 1u);
  const int top_k = static_cast<int>(slots > 1 ? (slots - 1) : slots);
  const int width = static_cast<int>(ex.width);
  const int hidden = static_cast<int>(ex.dims);
  bool prequant_dual = false;
  bool prequant_dual_nv = false;
  size_t prequant_row_off = 0;
  if (ws_ != nullptr && !g_force_exact_moe && (ws_->dual_quant_valid || ws_->dual_nv_valid) &&
      ws_->dual_quant_ldx == x_stride && ws_->dual_quant_k == static_cast<size_t>(hidden) &&
      ws_->dual_quant_stream == cu_s && (ws_->w4a4_q4 != nullptr) && (ws_->w4a4_s8 != nullptr) &&
      x_bf16 >= ws_->dual_quant_x) {
    const uint64_t row_bytes = static_cast<uint64_t>(x_stride) * 2ull;
    const uint64_t delta = x_bf16 - ws_->dual_quant_x;
    if (row_bytes > 0 && (delta % row_bytes) == 0) {
      const size_t r0 = static_cast<size_t>(delta / row_bytes);
      if (r0 + r <= ws_->dual_quant_m) {
        if (ws_->dual_quant_valid && (ws_->w4a4_h32_q4 != nullptr) &&
            (ws_->w4a4_h32_s8 != nullptr)) {
          prequant_dual = true;
          prequant_row_off = r0;
        } else if (ws_->dual_nv_valid && r0 == 0 && r == ws_->dual_quant_m &&
                   (ws_->nvfp4_q4 != nullptr) && (ws_->nvfp4_sf != nullptr)) {
          prequant_dual_nv = true;
          prequant_row_off = 0;
        }
      }
    }
  }
  const uint32_t* pre_q4_ptr = (prequant_dual || prequant_dual_nv) ? ws_->w4a4_q4 : nullptr;
  const uint8_t* pre_s8_ptr = (prequant_dual || prequant_dual_nv) ? ws_->w4a4_s8 : nullptr;
  const uint32_t* pre_h32_q4_ptr = prequant_dual ? ws_->w4a4_h32_q4 : nullptr;
  const uint8_t* pre_h32_s8_ptr = prequant_dual ? ws_->w4a4_h32_s8 : nullptr;
  const uint8_t* pre_nv_q4_ptr = prequant_dual_nv ? ws_->nvfp4_q4 : nullptr;
  const uint8_t* pre_nv_sf_ptr = prequant_dual_nv ? ws_->nvfp4_sf : nullptr;
  const bool keep_dual_cache =
      prequant_dual && (prequant_row_off + r < ws_->dual_quant_m);
  if (ws_ && !keep_dual_cache) ws_->reset_quant_cache();

  const uint64_t routed_act = scratch_bf16;
  const uint64_t shared_act =
      scratch_bf16 + static_cast<uint64_t>(r) * static_cast<uint64_t>(top_k) *
                         static_cast<uint64_t>(width) * 2ull;

  // 1 & 2. Routed MXFP4 experts
  const size_t P = r * static_cast<size_t>(top_k);
  const bool can_group = (r > 1) && (ws_ != nullptr) && (n_routed > 0) &&
                         (n_routed <= kMaxGroupedExperts) && ((hidden & 31) == 0) &&
                         ((width & 31) == 0) && (P > 0);

  static const bool w4a8_env_on = [] {
    const char* e = std::getenv("BLACKFOLD_DSV41_W4A8");
    return !e || e[0] != '0';
  }();
  static const bool w2_fp8_on = [] {
    const char* e = std::getenv("BLACKFOLD_DSV41_W2_FP8");
    return !e || e[0] != '0';
  }();
  const bool prefill_w4a4_on = dsv41_prefill_w4a4_enabled();
  const bool want_w4a4 = can_group && !g_force_exact_moe && prefill_w4a4_on &&
                         (r >= dsv41_w4a4_min_r()) && ((hidden & 63) == 0) &&
                         ((width & 63) == 0) && dsv41_device_is_sm120();
  const bool want_w4a8 = can_group && !g_force_exact_moe && w4a8_env_on && (r >= 256) &&
                         ((hidden & 63) == 0) && ((width & 63) == 0) && dsv41_device_is_sm120();

  bool ran_grouped = false;
  bool ran_w4a8 = false;
  bool out_initialized = false;
  bool shared_done = false;

  // Cycle 7 Pillar 1: L2-resident direct-accumulate W4A4 BF16 MoE (default when out_bf16=true):
  // Run Shared Expert FIRST with kAccum=false (zero RMW, zero memset) -> then routed W13 -> routed
  // W2 direct BF16 reduction with L2-swizzled grid (max_tiles, hidden/128), skipping 566 MB pair_q8
  // + k_moe_reduce_pairs_fp8 completely!
  const bool want_w2_direct_bf16 =
      want_w4a4 && out_bf16 && dsv41_w2_direct_bf16_enabled() && ((hidden & 127) == 0) &&
      ((width & 63) == 0);
  if (want_w2_direct_bf16) {
    const int mgroup = dsv41_moe_l2_mgroup();
    const size_t max_u = std::min<size_t>(P, static_cast<size_t>(n_routed));
    const size_t max_tiles =
        (P + max_u * static_cast<size_t>(mgroup - 1)) / static_cast<size_t>(mgroup);
    const size_t max_hw = static_cast<size_t>(std::max(hidden, width));
    const size_t x_q4_need = r * static_cast<size_t>(max_hw >> 3);
    const size_t x_s8_need = r * static_cast<size_t>(max_hw >> 5);
    const size_t a_q4_need = P * static_cast<size_t>(width >> 3);
    const size_t a_s8_need = P * static_cast<size_t>(width >> 5);

    bool direct_ready = (max_tiles > 0 && max_tiles <= 65535 &&
                         ws_->ensure_grouping(P, max_tiles, cu_s) &&
                         ws_->ensure_w4a4(x_q4_need, x_s8_need, a_q4_need, a_s8_need, cu_s));
    if (direct_ready) {
      const bool do_subprof = dsv41_moe_subprof_enabled() && !MoeWorkspace::is_capturing(cu_s);
      cudaEvent_t sp_ev[6]{};
      if (do_subprof) {
        for (int i = 0; i < 6; ++i) cudaEventCreate(&sp_ev[i]);
      }
      bool raw_x_quantized = false;
      bool ran_fused_shared_flow = false;
      const uint32_t* routed_x_q4_ptr = ws_->w4a4_q4;
      const uint8_t* routed_x_s8_ptr = ws_->w4a4_s8;
      if (ex.sh_w1.present()) {
        const size_t r_lt = ((r & 15u) == 0u) ? r : ((r + 15u) & ~15u);
        const size_t nv_m_pad128 = ((r_lt + 127) / 128) * 128;
        const size_t nv_kb_max_pad4 = (((max_hw >> 4) + 3) / 4) * 4;
        const bool dual_nv_hit =
            prequant_dual_nv && ((r_lt == r) || pad16_out_ok) && (ws_->w4a4_q4 == pre_q4_ptr) &&
            (ws_->w4a4_s8 == pre_s8_ptr) && (ws_->nvfp4_q4 == pre_nv_q4_ptr) &&
            (ws_->nvfp4_sf == pre_nv_sf_ptr);
        const bool can_nvfp4_shared =
            (dual_nv_hit || !prequant_dual) && dsv41_prefill_nvfp4_enabled() &&
            dsv41_shared_nvfp4_enabled() && (cublas_lt_ != nullptr) &&
            ex.sh_w1.nvfp4_words != 0 && ex.sh_w1.nvfp4_scales != 0 &&
            ex.sh_w3.nvfp4_words != 0 && ex.sh_w3.nvfp4_scales != 0 &&
            ex.sh_w2.nvfp4_words != 0 && ex.sh_w2.nvfp4_scales != 0 &&
            (r >= 128) && (((r & 15) == 0) || pad16_out_ok) && ((hidden & 63) == 0) &&
            ((width & 31) == 0) && (top_k >= 2) &&
            ws_->ensure_nvfp4(r_lt * (max_hw >> 1), nv_m_pad128 * nv_kb_max_pad4, cu_s);
        const bool can_fused_shared =
            !can_nvfp4_shared &&
            dsv41_prefill_dense_fp4_enabled() && dsv41_fused_shared_pf_enabled() &&
            ex.sh_w1.pf4_words != 0 && ex.sh_w1.pf4_scales != 0 &&
            ex.sh_w3.pf4_words != 0 && ex.sh_w3.pf4_scales != 0 &&
            ex.sh_w2.pf4_words != 0 && ex.sh_w2.pf4_scales != 0 &&
            ((hidden & 63) == 0) && ((width & 63) == 0) &&
            ws_->ensure_w4a4_h32(x_q4_need, x_s8_need, cu_s);
        if (can_nvfp4_shared) {
          if (do_subprof) cudaEventRecord(sp_ev[0], cu_s);
          k_mxfp4_group_experts<<<1, 256, 0, cu_s>>>(
              reinterpret_cast<const int32_t*>(pick_i32), static_cast<int>(r),
              static_cast<int>(slots), top_k, n_routed, mgroup,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles);
          if (do_subprof) cudaEventRecord(sp_ev[1], cu_s);

          const bool hit_now =
              dual_nv_hit && (ws_->w4a4_q4 == pre_q4_ptr) && (ws_->w4a4_s8 == pre_s8_ptr) &&
              (ws_->nvfp4_q4 == pre_nv_q4_ptr) && (ws_->nvfp4_sf == pre_nv_sf_ptr);
          if (!hit_now) {
            if (ws_) ws_->reset_quant_cache();
            dim3 qg_x(static_cast<uint32_t>(((hidden >> 5) + 15) / 16), static_cast<uint32_t>(r));
            k_quant_bf16_to_mxfp4<<<qg_x, 128, 0, cu_s>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
                reinterpret_cast<uint16_t*>(ws_->w4a4_q4), ws_->w4a4_s8, static_cast<int>(r),
                hidden);
            if ((r_lt & 127u) != 0 || r_lt > r) {
              const size_t nv_kb_h = (((static_cast<size_t>(hidden) >> 4) + 3) / 4) * 4;
              cudaMemsetAsync(ws_->nvfp4_sf, 0, nv_m_pad128 * nv_kb_h, cu_s);
              if (r_lt > r) {
                cudaMemsetAsync(ws_->nvfp4_q4 + r * static_cast<size_t>(hidden >> 1), 0,
                                (r_lt - r) * static_cast<size_t>(hidden >> 1), cu_s);
              }
            }
            launch_quant_bf16_to_nvfp4(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                       static_cast<int64_t>(x_stride), ws_->nvfp4_q4, ws_->nvfp4_sf,
                                       r, hidden, cu_s);
          }
          routed_x_q4_ptr = ws_->w4a4_q4;
          routed_x_s8_ptr = ws_->w4a4_s8;
          if (do_subprof) cudaEventRecord(sp_ev[2], cu_s);

          const uint64_t sh_g_bf16 = scratch_bf16;
          const uint64_t sh_u_bf16 =
              scratch_bf16 + static_cast<uint64_t>(r_lt) * static_cast<uint64_t>(width) * 2ull;
          auto run_lt_nvfp4 = [&](uint64_t w_words, uint64_t w_scales, uint32_t nn, uint32_t kk,
                                  uint64_t y_bf16, size_t ldy) -> bool {
            const uint64_t akey = (static_cast<uint64_t>(r_lt & 0xFFFFu) << 48) ^
                                  (static_cast<uint64_t>(nn & 0xFFFFu) << 32) ^
                                  (static_cast<uint64_t>(kk & 0xFFFFu) << 16) ^
                                  static_cast<uint64_t>(ldy & 0xFFFFu);
            auto it = ws_->lt_algos.find(akey);
            const void* a_sf = reinterpret_cast<const void*>(w_scales);
            const void* b_sf = reinterpret_cast<const void*>(ws_->nvfp4_sf);
            if (it == ws_->lt_algos.end()) {
              MoeWorkspace::LtAlgoEntry entry{};
              cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
              cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
              bool lt_ok =
                  cublasLtMatmulDescCreate(&entry.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
                      CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                                 sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                                 sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                                 &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                                 &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                 &a_sf, sizeof(a_sf)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                 &b_sf, sizeof(b_sf)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&entry.lA, CUDA_R_4F_E2M1, kk, nn, kk) ==
                      CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&entry.lB, CUDA_R_4F_E2M1, kk, r_lt, kk) ==
                      CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&entry.lC, CUDA_R_16BF, nn, r_lt,
                                             static_cast<int64_t>(ldy)) == CUBLAS_STATUS_SUCCESS;
              if (lt_ok) {
                dsv41_select_best_lt_algo(
                    cublas_lt_, entry.desc, entry.lA, entry.lB, entry.lC,
                    reinterpret_cast<const void*>(w_words), ws_->nvfp4_q4,
                    reinterpret_cast<void*>(y_bf16), ws_->lt_ws, MoeWorkspace::kLtWsBytes, cu_s,
                    static_cast<uint32_t>(r_lt), nn, kk, entry.algo, entry.ok);
              }
              if (!entry.ok) {
                if (entry.lC) { cublasLtMatrixLayoutDestroy(entry.lC); entry.lC = nullptr; }
                if (entry.lB) { cublasLtMatrixLayoutDestroy(entry.lB); entry.lB = nullptr; }
                if (entry.lA) { cublasLtMatrixLayoutDestroy(entry.lA); entry.lA = nullptr; }
                if (entry.desc) { cublasLtMatmulDescDestroy(entry.desc); entry.desc = nullptr; }
              }
              it = ws_->lt_algos.emplace(akey, entry).first;
            }
            const auto& entry = it->second;
            if (!entry.ok) return false;
            cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf,
                                           sizeof(a_sf));
            cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf,
                                           sizeof(b_sf));
            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasLtMatmul(
                cublas_lt_, entry.desc, &alpha, reinterpret_cast<const void*>(w_words), entry.lA,
                ws_->nvfp4_q4, entry.lB, &beta, reinterpret_cast<void*>(y_bf16), entry.lC,
                reinterpret_cast<void*>(y_bf16), entry.lC, &entry.algo, ws_->lt_ws,
                MoeWorkspace::kLtWsBytes, cu_s);
            if (st != CUBLAS_STATUS_SUCCESS) {
              err = "cublasLtMatmul(NVFP4) failed in shared expert";
              return false;
            }
            return true;
          };
          bool nv_sh_ok =
              run_lt_nvfp4(ex.sh_w1.nvfp4_words, ex.sh_w1.nvfp4_scales,
                           static_cast<uint32_t>(width), static_cast<uint32_t>(hidden), sh_g_bf16,
                           static_cast<size_t>(width)) &&
              run_lt_nvfp4(ex.sh_w3.nvfp4_words, ex.sh_w3.nvfp4_scales,
                           static_cast<uint32_t>(width), static_cast<uint32_t>(hidden), sh_u_bf16,
                           static_cast<size_t>(width));
          if (nv_sh_ok) {
            if ((r_lt & 127u) != 0 || r_lt > r) {
              const size_t nv_kb_w = (((static_cast<size_t>(width) >> 4) + 3) / 4) * 4;
              cudaMemsetAsync(ws_->nvfp4_sf, 0, nv_m_pad128 * nv_kb_w, cu_s);
              if (r_lt > r) {
                cudaMemsetAsync(ws_->nvfp4_q4 + r * static_cast<size_t>(width >> 1), 0,
                                (r_lt - r) * static_cast<size_t>(width >> 1), cu_s);
              }
            }
            launch_swiglu_bf16_to_nvfp4(reinterpret_cast<const __nv_bfloat16*>(sh_g_bf16),
                                        reinterpret_cast<const __nv_bfloat16*>(sh_u_bf16),
                                        ws_->nvfp4_q4, ws_->nvfp4_sf, r, width, swiglu_limit, cu_s);
            nv_sh_ok = run_lt_nvfp4(ex.sh_w2.nvfp4_words, ex.sh_w2.nvfp4_scales,
                                    static_cast<uint32_t>(hidden), static_cast<uint32_t>(width),
                                    out_f32, static_cast<size_t>(hidden));
          }
          if (!nv_sh_ok) {
            if (do_subprof) {
              for (int i = 0; i < 6; ++i) cudaEventDestroy(sp_ev[i]);
            }
            if (err.empty()) err = "Shared expert cuBLASLt NVFP4 failed";
            return false;
          }
          if (do_subprof) cudaEventRecord(sp_ev[3], cu_s);

          raw_x_quantized = true;
          ran_fused_shared_flow = true;
          shared_done = true;
          out_initialized = true;
        } else if (can_fused_shared) {
          // Single-pass dual quant emits BOTH raw MXFP4 (routed W13) & H32 MXFP4 (shared W13)!
          if (do_subprof) cudaEventRecord(sp_ev[0], cu_s);
          k_mxfp4_group_experts<<<1, 256, 0, cu_s>>>(
              reinterpret_cast<const int32_t*>(pick_i32), static_cast<int>(r),
              static_cast<int>(slots), top_k, n_routed, mgroup,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles);
          if (do_subprof) cudaEventRecord(sp_ev[1], cu_s);

          const bool dual_cache_hit =
              prequant_dual && (ws_->w4a4_q4 == pre_q4_ptr) && (ws_->w4a4_s8 == pre_s8_ptr) &&
              (ws_->w4a4_h32_q4 == pre_h32_q4_ptr) && (ws_->w4a4_h32_s8 == pre_h32_s8_ptr);
          const uint32_t* sh_h32_q4_ptr = ws_->w4a4_h32_q4;
          const uint8_t* sh_h32_s8_ptr = ws_->w4a4_h32_s8;
          if (dual_cache_hit) {
            routed_x_q4_ptr = pre_q4_ptr + prequant_row_off * static_cast<size_t>(hidden >> 3);
            routed_x_s8_ptr = pre_s8_ptr + prequant_row_off * static_cast<size_t>(hidden >> 5);
            sh_h32_q4_ptr = pre_h32_q4_ptr + prequant_row_off * static_cast<size_t>(hidden >> 3);
            sh_h32_s8_ptr = pre_h32_s8_ptr + prequant_row_off * static_cast<size_t>(hidden >> 5);
          } else {
            if (ws_) ws_->reset_quant_cache();
            launch_quant_bf16_to_mxfp4_dual(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
                ws_->w4a4_q4, ws_->w4a4_s8, ws_->w4a4_h32_q4, ws_->w4a4_h32_s8, r, hidden, cu_s);
            routed_x_q4_ptr = ws_->w4a4_q4;
            routed_x_s8_ptr = ws_->w4a4_s8;
            sh_h32_q4_ptr = ws_->w4a4_h32_q4;
            sh_h32_s8_ptr = ws_->w4a4_h32_s8;
          }
          if (do_subprof) cudaEventRecord(sp_ev[2], cu_s);

          dim3 g13s(static_cast<uint32_t>((width + kW4A4BN - 1) / kW4A4BN),
                    static_cast<uint32_t>((r + kW4A4BM - 1) / kW4A4BM));
          launch_mxfp4_shared_w13_swiglu_h32(
              g13s, cu_s,
              reinterpret_cast<const uint8_t*>(ex.sh_w1.pf4_words),
              reinterpret_cast<const uint8_t*>(ex.sh_w1.pf4_scales),
              reinterpret_cast<const uint8_t*>(ex.sh_w3.pf4_words),
              reinterpret_cast<const uint8_t*>(ex.sh_w3.pf4_scales),
              reinterpret_cast<const uint8_t*>(sh_h32_q4_ptr), sh_h32_s8_ptr,
              ws_->w4a4_a_q4, ws_->w4a4_a_s8, static_cast<int>(r), width, hidden, swiglu_limit);
          dim3 g2s(static_cast<uint32_t>((hidden + 127) / 128),
                   static_cast<uint32_t>((r + 127) / 128));
          launch_mxfp4_gemm_sm120<false, false>(
              g2s, cu_s,
              reinterpret_cast<const uint8_t*>(ex.sh_w2.pf4_words),
              reinterpret_cast<const uint8_t*>(ex.sh_w2.pf4_scales),
              reinterpret_cast<const uint8_t*>(ws_->w4a4_a_q4), ws_->w4a4_a_s8,
              reinterpret_cast<void*>(out_f32), static_cast<int64_t>(hidden), static_cast<int>(r),
              hidden, width);
          if (do_subprof) cudaEventRecord(sp_ev[3], cu_s);

          raw_x_quantized = true;
          ran_fused_shared_flow = true;
          shared_done = true;
          out_initialized = true;
        } else {
        if (do_subprof) cudaEventRecord(sp_ev[0], cu_s);
        float* sh_g = nullptr;
        float* sh_u = nullptr;
        const size_t rw = r * static_cast<size_t>(width);
        if (top_k >= 4 && ((scratch_bf16 & 3ull) == 0)) {
          sh_g = reinterpret_cast<float*>(scratch_bf16);
          sh_u = reinterpret_cast<float*>(scratch_bf16 + static_cast<uint64_t>(rw) * 4ull);
        } else {
          float* gu = ws_->ensure_sh_gu(rw * 2ull, cu_s);
          if (gu != nullptr) {
            sh_g = gu;
            sh_u = gu + rw;
          }
        }
        static const bool mxfp8_sh_on = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_MXFP8");
          return !e || e[0] != '0';
        }();
        const bool use_mxfp4_sh_first =
            (sh_g != nullptr && sh_u != nullptr) && dsv41_prefill_dense_fp4_enabled() &&
            ex.sh_w1.pf4_words != 0 && ex.sh_w1.pf4_scales != 0 &&
            ex.sh_w3.pf4_words != 0 && ex.sh_w3.pf4_scales != 0 &&
            ex.sh_w2.pf4_words != 0 && ex.sh_w2.pf4_scales != 0;
        const bool use_mxfp8_sh_first =
            !use_mxfp4_sh_first && (sh_g != nullptr && sh_u != nullptr) && mxfp8_sh_on &&
            ws_->ensure_mxfp8(r * max_hw, r * (max_hw >> 5), cu_s);
        if (use_mxfp4_sh_first) {
          launch_quant_bf16_to_mxfp4_h32(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                         static_cast<int64_t>(x_stride), ws_->w4a4_q4,
                                         ws_->w4a4_s8, r, hidden, cu_s);
          dim3 g13(static_cast<uint32_t>((width + 127) / 128),
                   static_cast<uint32_t>((r + 127) / 128));
          launch_mxfp4_gemm_sm120<true, false>(
              g13, cu_s,
              reinterpret_cast<const uint8_t*>(ex.sh_w1.pf4_words),
              reinterpret_cast<const uint8_t*>(ex.sh_w1.pf4_scales),
              reinterpret_cast<const uint8_t*>(ws_->w4a4_q4), ws_->w4a4_s8,
              sh_g, static_cast<int64_t>(width), static_cast<int>(r), width, hidden);
          launch_mxfp4_gemm_sm120<true, false>(
              g13, cu_s,
              reinterpret_cast<const uint8_t*>(ex.sh_w3.pf4_words),
              reinterpret_cast<const uint8_t*>(ex.sh_w3.pf4_scales),
              reinterpret_cast<const uint8_t*>(ws_->w4a4_q4), ws_->w4a4_s8,
              sh_u, static_cast<int64_t>(width), static_cast<int>(r), width, hidden);

          const uint32_t sblk = static_cast<uint32_t>(std::min<size_t>((rw + 255) / 256, 65535));
          k_swiglu_f32_to_bf16<<<sblk, 256, 0, cu_s>>>(
              sh_g, sh_u, reinterpret_cast<__nv_bfloat16*>(shared_act),
              static_cast<int64_t>(rw), swiglu_limit);

          launch_quant_bf16_to_mxfp4_h32(reinterpret_cast<const __nv_bfloat16*>(shared_act),
                                         static_cast<int64_t>(width), ws_->w4a4_q4, ws_->w4a4_s8,
                                         r, width, cu_s);
          dim3 g2s(static_cast<uint32_t>((hidden + 127) / 128),
                   static_cast<uint32_t>((r + 127) / 128));
          launch_mxfp4_gemm_sm120<false, false>(
              g2s, cu_s,
              reinterpret_cast<const uint8_t*>(ex.sh_w2.pf4_words),
              reinterpret_cast<const uint8_t*>(ex.sh_w2.pf4_scales),
              reinterpret_cast<const uint8_t*>(ws_->w4a4_q4), ws_->w4a4_s8,
              reinterpret_cast<void*>(out_f32), static_cast<int64_t>(hidden), static_cast<int>(r),
              hidden, width);
          shared_done = true;
          out_initialized = true;
        } else if (use_mxfp8_sh_first) {
          dim3 qg_x(static_cast<uint32_t>(((hidden >> 5) + 15) / 16), static_cast<uint32_t>(r));
          k_quant_bf16_to_fp8_1x32<<<qg_x, 128, 0, cu_s>>>(
              reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
              reinterpret_cast<uint32_t*>(ws_->mxfp8_x_q8), ws_->mxfp8_x_s8, static_cast<int>(r),
              hidden);
          dim3 g13(static_cast<uint32_t>((width + 127) / 128),
                   static_cast<uint32_t>((r + 127) / 128));
          launch_mxfp8_32x32_gemm_sm120<true, false>(
              g13, cu_s,
              reinterpret_cast<const uint8_t*>(ex.sh_w1.words),
              reinterpret_cast<const uint8_t*>(ex.sh_w1.scales), ws_->mxfp8_x_q8, ws_->mxfp8_x_s8,
              sh_g, static_cast<int64_t>(width), static_cast<int>(r), width, hidden);
          launch_mxfp8_32x32_gemm_sm120<true, false>(
              g13, cu_s,
              reinterpret_cast<const uint8_t*>(ex.sh_w3.words),
              reinterpret_cast<const uint8_t*>(ex.sh_w3.scales), ws_->mxfp8_x_q8, ws_->mxfp8_x_s8,
              sh_u, static_cast<int64_t>(width), static_cast<int>(r), width, hidden);

          const uint32_t sblk = static_cast<uint32_t>(std::min<size_t>((rw + 255) / 256, 65535));
          k_swiglu_f32_to_bf16<<<sblk, 256, 0, cu_s>>>(
              sh_g, sh_u, reinterpret_cast<__nv_bfloat16*>(shared_act),
              static_cast<int64_t>(rw), swiglu_limit);

          dim3 qg_a(static_cast<uint32_t>(((width >> 5) + 15) / 16), static_cast<uint32_t>(r));
          k_quant_bf16_to_fp8_1x32<<<qg_a, 128, 0, cu_s>>>(
              reinterpret_cast<const __nv_bfloat16*>(shared_act), static_cast<int64_t>(width),
              reinterpret_cast<uint32_t*>(ws_->mxfp8_x_q8), ws_->mxfp8_x_s8, static_cast<int>(r),
              width);
          dim3 g2s(static_cast<uint32_t>((hidden + 127) / 128),
                   static_cast<uint32_t>((r + 127) / 128));
          launch_mxfp8_32x32_gemm_sm120<false, false>(
              g2s, cu_s,
              reinterpret_cast<const uint8_t*>(ex.sh_w2.words),
              reinterpret_cast<const uint8_t*>(ex.sh_w2.scales), ws_->mxfp8_x_q8, ws_->mxfp8_x_s8,
              reinterpret_cast<void*>(out_f32), static_cast<int64_t>(hidden), static_cast<int>(r),
              hidden, width);
          shared_done = true;
          out_initialized = true;
        }
        }
      } else {
        if (do_subprof) cudaEventRecord(sp_ev[0], cu_s);
        cudaError_t me = cudaMemsetAsync(reinterpret_cast<void*>(out_f32), 0,
                                         r * static_cast<size_t>(hidden) * sizeof(__nv_bfloat16),
                                         cu_s);
        if (me != cudaSuccess) {
          if (do_subprof) {
            for (int i = 0; i < 6; ++i) cudaEventDestroy(sp_ev[i]);
          }
          err = std::string("cudaMemsetAsync failed in Dsv41NativeKernels::experts (W2 direct): ") +
                cudaGetErrorString(me);
          return false;
        }
        shared_done = true;
        out_initialized = true;
      }

      if (shared_done) {
        if (!ran_fused_shared_flow) {
          if (do_subprof) cudaEventRecord(sp_ev[1], cu_s);
          k_mxfp4_group_experts<<<1, 256, 0, cu_s>>>(
              reinterpret_cast<const int32_t*>(pick_i32), static_cast<int>(r),
              static_cast<int>(slots), top_k, n_routed, mgroup,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles);
          if (do_subprof) cudaEventRecord(sp_ev[2], cu_s);

          if (!raw_x_quantized) {
            if (ws_) ws_->reset_quant_cache();
            dim3 qg_x(static_cast<uint32_t>(((hidden >> 5) + 15) / 16), static_cast<uint32_t>(r));
            k_quant_bf16_to_mxfp4<<<qg_x, 128, 0, cu_s>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
                reinterpret_cast<uint16_t*>(ws_->w4a4_q4), ws_->w4a4_s8, static_cast<int>(r),
                hidden);
            routed_x_q4_ptr = ws_->w4a4_q4;
            routed_x_s8_ptr = ws_->w4a4_s8;
          }
          if (do_subprof) cudaEventRecord(sp_ev[3], cu_s);
        }

        dim3 g1(static_cast<uint32_t>((width + kW4A4BN - 1) / kW4A4BN),
                static_cast<uint32_t>(max_tiles));
        launch_mxfp4_prefill_w4a4_w13_swiglu(
            g1, cu_s,
            reinterpret_cast<const uint8_t*>(ex.mxfp4_w1),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_s1),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_w3),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_s3),
            reinterpret_cast<const uint8_t*>(routed_x_q4_ptr), routed_x_s8_ptr,
            reinterpret_cast<const float*>(wts_f32),
            ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
            reinterpret_cast<uint16_t*>(ws_->w4a4_a_q4), ws_->w4a4_a_s8,
            static_cast<int>(slots), top_k, width, hidden, swiglu_limit);
        if (do_subprof) cudaEventRecord(sp_ev[4], cu_s);

        // Grid (max_tiles, n_col_groups): blockIdx.x=tile_idx varies fastest so all tiles for one
        // kColGroup*128-col slice run back-to-back, keeping out_bf16 slice 100% L2-resident!
        const int cg = dsv41_w2_col_group(hidden, n_routed);
        const int cg_cols = cg * kW4A4W2BN;
        dim3 g2(static_cast<uint32_t>(max_tiles),
                static_cast<uint32_t>((hidden + cg_cols - 1) / cg_cols));
        if (cg == 8) {
          launch_mxfp4_prefill_w4a4_w2_direct_bf16<8>(
              g2, cu_s,
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
              reinterpret_cast<const uint8_t*>(ws_->w4a4_a_q4), ws_->w4a4_a_s8,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<__nv_bfloat16*>(out_f32), top_k, width, hidden);
        } else if (cg == 4) {
          launch_mxfp4_prefill_w4a4_w2_direct_bf16<4>(
              g2, cu_s,
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
              reinterpret_cast<const uint8_t*>(ws_->w4a4_a_q4), ws_->w4a4_a_s8,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<__nv_bfloat16*>(out_f32), top_k, width, hidden);
        } else if (cg == 2) {
          launch_mxfp4_prefill_w4a4_w2_direct_bf16<2>(
              g2, cu_s,
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
              reinterpret_cast<const uint8_t*>(ws_->w4a4_a_q4), ws_->w4a4_a_s8,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<__nv_bfloat16*>(out_f32), top_k, width, hidden);
        } else {
          launch_mxfp4_prefill_w4a4_w2_direct_bf16<1>(
              g2, cu_s,
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
              reinterpret_cast<const uint8_t*>(ws_->w4a4_a_q4), ws_->w4a4_a_s8,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<__nv_bfloat16*>(out_f32), top_k, width, hidden);
        }
        if (do_subprof) {
          cudaEventRecord(sp_ev[5], cu_s);
          cudaEventSynchronize(sp_ev[5]);
          float ms01 = 0, ms12 = 0, ms23 = 0, ms34 = 0, ms45 = 0;
          cudaEventElapsedTime(&ms01, sp_ev[0], sp_ev[1]);
          cudaEventElapsedTime(&ms12, sp_ev[1], sp_ev[2]);
          cudaEventElapsedTime(&ms23, sp_ev[2], sp_ev[3]);
          cudaEventElapsedTime(&ms34, sp_ev[3], sp_ev[4]);
          cudaEventElapsedTime(&ms45, sp_ev[4], sp_ev[5]);
          if (ran_fused_shared_flow) {
            // Order: 0->1 group, 1->2 dual_quant_x, 2->3 fused_shared+sh_w2, 3->4 w13, 4->5 w2
            g_moe_subprof.group_ms += ms01;
            g_moe_subprof.quant_x_ms += ms12;
            g_moe_subprof.shared_ms += ms23;
          } else {
            // Order: 0->1 shared, 1->2 group, 2->3 quant_x, 3->4 w13, 4->5 w2
            g_moe_subprof.shared_ms += ms01;
            g_moe_subprof.group_ms += ms12;
            g_moe_subprof.quant_x_ms += ms23;
          }
          g_moe_subprof.w13_swiglu_ms += ms34;
          g_moe_subprof.w2_direct_ms += ms45;
          g_moe_subprof.calls += 1;
        }

        ran_grouped = true;
      }
      if (do_subprof) {
        for (int i = 0; i < 6; ++i) cudaEventDestroy(sp_ev[i]);
      }
    }
  }

  // 3-stage zero-atomic SM121a W4A4 (MXFP4 x MXFP4) routed MoE (fallback when W2 direct disabled/FP32)
  if (!ran_grouped && ws_) ws_->reset_quant_cache();
  if (!ran_grouped && want_w4a4) {
    const size_t max_u = std::min<size_t>(P, static_cast<size_t>(n_routed));
    const size_t max_tiles =
        (P + max_u * static_cast<size_t>(kW4A4BM - 1)) / static_cast<size_t>(kW4A4BM);
    const size_t x_q4_need = r * static_cast<size_t>(hidden >> 3);
    const size_t x_s8_need = r * static_cast<size_t>(hidden >> 5);
    const size_t a_q4_need = P * static_cast<size_t>(width >> 3);
    const size_t a_s8_need = P * static_cast<size_t>(width >> 5);
    if (max_tiles > 0 && max_tiles <= 65535 &&
        ws_->ensure_grouping(P, max_tiles, cu_s) &&
        ws_->ensure_w4a4(x_q4_need, x_s8_need, a_q4_need, a_s8_need, cu_s) &&
        ws_->ensure_w2_pair(P * static_cast<size_t>(hidden), cu_s)) {
      k_mxfp4_group_experts<<<1, 256, 0, cu_s>>>(
          reinterpret_cast<const int32_t*>(pick_i32), static_cast<int>(r),
          static_cast<int>(slots), top_k, n_routed, kW4A4BM,
          ws_->sorted_pair, ws_->tiles, ws_->num_tiles);

      dim3 qg_x(static_cast<uint32_t>(((hidden >> 5) + 15) / 16), static_cast<uint32_t>(r));
      k_quant_bf16_to_mxfp4<<<qg_x, 128, 0, cu_s>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
          reinterpret_cast<uint16_t*>(ws_->w4a4_q4), ws_->w4a4_s8, static_cast<int>(r), hidden);

      dim3 g1(static_cast<uint32_t>((width + kW4A4BN - 1) / kW4A4BN),
              static_cast<uint32_t>(max_tiles));
      launch_mxfp4_prefill_w4a4_w13_swiglu(
          g1, cu_s,
          reinterpret_cast<const uint8_t*>(ex.mxfp4_w1),
          reinterpret_cast<const uint8_t*>(ex.mxfp4_s1),
          reinterpret_cast<const uint8_t*>(ex.mxfp4_w3),
          reinterpret_cast<const uint8_t*>(ex.mxfp4_s3),
          reinterpret_cast<const uint8_t*>(ws_->w4a4_q4), ws_->w4a4_s8,
          reinterpret_cast<const float*>(wts_f32),
          ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
          reinterpret_cast<uint16_t*>(ws_->w4a4_a_q4), ws_->w4a4_a_s8,
          static_cast<int>(slots), top_k, width, hidden, swiglu_limit);

      dim3 g2(static_cast<uint32_t>((hidden + kW4A4W2BN - 1) / kW4A4W2BN),
              static_cast<uint32_t>(max_tiles));
      if (w2_fp8_on && ((hidden & 31) == 0)) {
        uint8_t* pair_q8 = reinterpret_cast<uint8_t*>(ws_->w2_pair_bf16);
        float* pair_s32 = reinterpret_cast<float*>(pair_q8 + P * static_cast<size_t>(hidden));
        launch_mxfp4_prefill_w4a4_w2_pair<true>(
            g2, cu_s,
            reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
            reinterpret_cast<const uint8_t*>(ws_->w4a4_a_q4), ws_->w4a4_a_s8,
            ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
            pair_q8, pair_s32, width, hidden);

        dim3 g_red(static_cast<uint32_t>(((hidden >> 4) + 127) / 128), static_cast<uint32_t>(r));
        if (out_bf16) {
          k_moe_reduce_pairs_fp8<false><<<g_red, 128, 0, cu_s>>>(
              pair_q8, pair_s32, reinterpret_cast<const int32_t*>(pick_i32),
              reinterpret_cast<void*>(out_f32), static_cast<int>(r), static_cast<int>(slots),
              top_k, n_routed, hidden);
        } else {
          k_moe_reduce_pairs_fp8<true><<<g_red, 128, 0, cu_s>>>(
              pair_q8, pair_s32, reinterpret_cast<const int32_t*>(pick_i32),
              reinterpret_cast<void*>(out_f32), static_cast<int>(r), static_cast<int>(slots),
              top_k, n_routed, hidden);
        }
      } else {
        launch_mxfp4_prefill_w4a4_w2_pair<false>(
            g2, cu_s,
            reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
            reinterpret_cast<const uint8_t*>(ws_->w4a4_a_q4), ws_->w4a4_a_s8,
            ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
            ws_->w2_pair_bf16, nullptr, width, hidden);

        dim3 g_red(static_cast<uint32_t>(((hidden >> 3) + 127) / 128), static_cast<uint32_t>(r));
        if (out_bf16) {
          k_moe_reduce_pairs<false><<<g_red, 128, 0, cu_s>>>(
              ws_->w2_pair_bf16, reinterpret_cast<const int32_t*>(pick_i32),
              reinterpret_cast<void*>(out_f32), static_cast<int>(r), static_cast<int>(slots),
              top_k, n_routed, hidden);
        } else {
          k_moe_reduce_pairs<true><<<g_red, 128, 0, cu_s>>>(
              ws_->w2_pair_bf16, reinterpret_cast<const int32_t*>(pick_i32),
              reinterpret_cast<void*>(out_f32), static_cast<int>(r), static_cast<int>(slots),
              top_k, n_routed, hidden);
        }
      }

      ran_grouped = true;
      out_initialized = true;
    }
  }

  if (!ran_grouped && want_w4a8) {
    const bool w4a8_direct = !out_bf16 && dsv41_w4a8_direct_enabled();
    const size_t max_hw = static_cast<size_t>(std::max(hidden, width));
    if (w4a8_direct) {
      const size_t band_cfg = dsv41_w4a8_band_m();
      const size_t band_m = (band_cfg == 0 || band_cfg >= r) ? r : band_cfg;
      const size_t band_P = band_m * static_cast<size_t>(top_k);
      const size_t max_u = std::min<size_t>(band_P, static_cast<size_t>(n_routed));
      const size_t max_tiles =
          (band_P + max_u * static_cast<size_t>(kW4A8BM - 1)) / static_cast<size_t>(kW4A8BM);
      if (max_tiles > 0 && max_tiles <= 65535 &&
          ws_->ensure_grouping(band_P, max_tiles, cu_s) &&
          ws_->ensure_mxfp8(r * max_hw, r * (max_hw >> 5), cu_s) &&
          ws_->ensure_w4a8(band_P * static_cast<size_t>(width),
                           band_P * static_cast<size_t>(width >> 5), 0, cu_s)) {
        // Quantize all r rows ONCE into ws_->mxfp8_x_q8 so the shared FP8 expert reuses them.
        dim3 qg_x(static_cast<uint32_t>(((hidden >> 5) + 15) / 16), static_cast<uint32_t>(r));
        k_quant_bf16_to_fp8_1x32<<<qg_x, 128, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
            reinterpret_cast<uint32_t*>(ws_->mxfp8_x_q8), ws_->mxfp8_x_s8, static_cast<int>(r),
            hidden);

        for (size_t r0 = 0; r0 < r; r0 += band_m) {
          const size_t cr = std::min<size_t>(band_m, r - r0);
          const size_t cP = cr * static_cast<size_t>(top_k);
          const size_t cu = std::min<size_t>(cP, static_cast<size_t>(n_routed));
          const size_t c_tiles =
              (cP + cu * static_cast<size_t>(kW4A8BM - 1)) / static_cast<size_t>(kW4A8BM);

          const uint64_t pick_off =
              pick_i32 + static_cast<uint64_t>(r0) * static_cast<uint64_t>(slots) * 4ull;
          const uint64_t wts_off =
              wts_f32 + static_cast<uint64_t>(r0) * static_cast<uint64_t>(slots) * 4ull;
          const uint64_t out_off =
              out_f32 + static_cast<uint64_t>(r0) * static_cast<uint64_t>(hidden) * 4ull;
          const uint8_t* x_q8_off = ws_->mxfp8_x_q8 + r0 * static_cast<size_t>(hidden);
          const uint8_t* x_s8_off = ws_->mxfp8_x_s8 + r0 * static_cast<size_t>(hidden >> 5);

          cudaError_t me = cudaMemsetAsync(reinterpret_cast<void*>(out_off), 0,
                                           cr * static_cast<size_t>(hidden) * sizeof(float), cu_s);
          if (me != cudaSuccess) {
            err = std::string("cudaMemsetAsync failed in Dsv41NativeKernels::experts (W4A8 band): ") +
                  cudaGetErrorString(me);
            return false;
          }

          k_mxfp4_group_experts<<<1, 256, 0, cu_s>>>(
              reinterpret_cast<const int32_t*>(pick_off), static_cast<int>(cr),
              static_cast<int>(slots), top_k, n_routed, kW4A8BM,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles);

          dim3 g1(static_cast<uint32_t>((width + kW4A8W13BN - 1) / kW4A8W13BN),
                  static_cast<uint32_t>(c_tiles));
          k_mxfp4_prefill_w4a8_w13_swiglu<<<g1, 256, 0, cu_s>>>(
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w1),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s1),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w3),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s3),
              x_q8_off, x_s8_off,
              reinterpret_cast<const float*>(wts_off),
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<uint32_t*>(ws_->w4a8_a_q8), ws_->w4a8_a_s8,
              static_cast<int>(slots), top_k, width, hidden, swiglu_limit);

          dim3 g2(static_cast<uint32_t>((hidden + kW4A8W2BN - 1) / kW4A8W2BN),
                  static_cast<uint32_t>(c_tiles));
          k_mxfp4_prefill_w4a8_w2_direct<<<g2, 256, 0, cu_s>>>(
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
              ws_->w4a8_a_q8, ws_->w4a8_a_s8,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<float*>(out_off), top_k, width, hidden);
        }

        ran_grouped = true;
        ran_w4a8 = true;
        out_initialized = true;
      }
    } else {
      const size_t max_u = std::min<size_t>(P, static_cast<size_t>(n_routed));
      const size_t max_tiles =
          (P + max_u * static_cast<size_t>(kW4A8BM - 1)) / static_cast<size_t>(kW4A8BM);
      if (max_tiles > 0 && max_tiles <= 65535 &&
          ws_->ensure_grouping(P, max_tiles, cu_s) &&
          ws_->ensure_mxfp8(r * max_hw, r * (max_hw >> 5), cu_s) &&
          ws_->ensure_w4a8(P * static_cast<size_t>(width), P * static_cast<size_t>(width >> 5),
                           P * static_cast<size_t>(hidden), cu_s)) {
        k_mxfp4_group_experts<<<1, 256, 0, cu_s>>>(
            reinterpret_cast<const int32_t*>(pick_i32), static_cast<int>(r),
            static_cast<int>(slots), top_k, n_routed, kW4A8BM,
            ws_->sorted_pair, ws_->tiles, ws_->num_tiles);

        dim3 qg_x(static_cast<uint32_t>(((hidden >> 5) + 15) / 16), static_cast<uint32_t>(r));
        k_quant_bf16_to_fp8_1x32<<<qg_x, 128, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
            reinterpret_cast<uint32_t*>(ws_->mxfp8_x_q8), ws_->mxfp8_x_s8, static_cast<int>(r),
            hidden);

        dim3 g1(static_cast<uint32_t>((width + kW4A8W13BN - 1) / kW4A8W13BN),
                static_cast<uint32_t>(max_tiles));
        k_mxfp4_prefill_w4a8_w13_swiglu<<<g1, 256, 0, cu_s>>>(
            reinterpret_cast<const uint8_t*>(ex.mxfp4_w1),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_s1),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_w3),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_s3),
            ws_->mxfp8_x_q8, ws_->mxfp8_x_s8,
            reinterpret_cast<const float*>(wts_f32),
            ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
            reinterpret_cast<uint32_t*>(ws_->w4a8_a_q8), ws_->w4a8_a_s8,
            static_cast<int>(slots), top_k, width, hidden, swiglu_limit);

        dim3 g2(static_cast<uint32_t>((hidden + kW4A8W2BN - 1) / kW4A8W2BN),
                static_cast<uint32_t>(max_tiles));
        if (w2_fp8_on && ((hidden & 31) == 0)) {
          uint8_t* pair_q8 = reinterpret_cast<uint8_t*>(ws_->w2_pair_bf16);
          float* pair_s32 = reinterpret_cast<float*>(pair_q8 + P * static_cast<size_t>(hidden));
          k_mxfp4_prefill_w4a8_w2_pair<true><<<g2, 256, 0, cu_s>>>(
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
              ws_->w4a8_a_q8, ws_->w4a8_a_s8,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              pair_q8, pair_s32, width, hidden);

          dim3 g_red(static_cast<uint32_t>(((hidden >> 4) + 127) / 128), static_cast<uint32_t>(r));
          if (out_bf16) {
            k_moe_reduce_pairs_fp8<false><<<g_red, 128, 0, cu_s>>>(
                pair_q8, pair_s32, reinterpret_cast<const int32_t*>(pick_i32),
                reinterpret_cast<void*>(out_f32), static_cast<int>(r), static_cast<int>(slots),
                top_k, n_routed, hidden);
          } else {
            k_moe_reduce_pairs_fp8<true><<<g_red, 128, 0, cu_s>>>(
                pair_q8, pair_s32, reinterpret_cast<const int32_t*>(pick_i32),
                reinterpret_cast<void*>(out_f32), static_cast<int>(r), static_cast<int>(slots),
                top_k, n_routed, hidden);
          }
        } else {
          k_mxfp4_prefill_w4a8_w2_pair<false><<<g2, 256, 0, cu_s>>>(
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
              ws_->w4a8_a_q8, ws_->w4a8_a_s8,
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              ws_->w2_pair_bf16, nullptr, width, hidden);

          dim3 g_red(static_cast<uint32_t>(((hidden >> 3) + 127) / 128), static_cast<uint32_t>(r));
          if (out_bf16) {
            k_moe_reduce_pairs<false><<<g_red, 128, 0, cu_s>>>(
                ws_->w2_pair_bf16, reinterpret_cast<const int32_t*>(pick_i32),
                reinterpret_cast<void*>(out_f32), static_cast<int>(r), static_cast<int>(slots),
                top_k, n_routed, hidden);
          } else {
            k_moe_reduce_pairs<true><<<g_red, 128, 0, cu_s>>>(
                ws_->w2_pair_bf16, reinterpret_cast<const int32_t*>(pick_i32),
                reinterpret_cast<void*>(out_f32), static_cast<int>(r), static_cast<int>(slots),
                top_k, n_routed, hidden);
          }
        }

        ran_grouped = true;
        ran_w4a8 = true;
        out_initialized = true;
      }
    }
  }

  if (out_bf16 && !out_initialized) {
    err = "Dsv41NativeKernels::experts(out_bf16=true) could not run W4A4/W4A8 pair-reduce path";
    return false;
  }

  if (!out_initialized && !out_bf16 && ex.sh_w1.present() && !shared_done) {
    static const bool sh_first_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SH_FIRST");
      return !e || e[0] != '0';
    }();
    const bool use_mxfp4_sh_first_dec =
        sh_first_on && !g_force_exact_moe && ex.sh_w1.fp4_words != 0 && ex.sh_w1.fp4_scales != 0 &&
        ex.sh_w3.fp4_words != 0 && ex.sh_w3.fp4_scales != 0 &&
        ex.sh_w2.fp4_words != 0 && ex.sh_w2.fp4_scales != 0 &&
        (r <= 64) && ((hidden & 31) == 0) && ((width & 31) == 0);
    if (use_mxfp4_sh_first_dec) {
      const bool use_mxfp4_sh_tc =
          dsv41_dec_dense_tc_enabled() && (r >= 6) && (r <= 64) && (width >= 256) &&
          ((width & 31) == 0) && ((hidden & 31) == 0) && dsv41_device_is_sm120();
      if (use_mxfp4_sh_tc) {
        launch_mxfp4_f16s_shared_tc(ex, reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                    static_cast<int64_t>(x_stride),
                                    reinterpret_cast<__nv_bfloat16*>(shared_act),
                                    reinterpret_cast<float*>(out_f32), r, width, hidden,
                                    swiglu_limit, cu_s, ws_ ? ws_->sh_gu_f32 : nullptr,
                                    ws_ ? ws_->sh_gu_cap : 0, /*k_accum=*/false);
      } else {
        launch_mxfp4_f16s_shared_mr(ex, reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                    static_cast<int64_t>(x_stride),
                                    reinterpret_cast<__nv_bfloat16*>(shared_act),
                                    reinterpret_cast<float*>(out_f32), r, width, hidden,
                                    swiglu_limit, cu_s, /*k_accum=*/false);
      }
      shared_done = true;
      out_initialized = true;
    }
  }

  if (!out_initialized) {
    cudaError_t me = cudaMemsetAsync(reinterpret_cast<void*>(out_f32), 0,
                                     r * static_cast<size_t>(hidden) * sizeof(float), cu_s);
    if (me != cudaSuccess) {
      err = std::string("cudaMemsetAsync failed in Dsv41NativeKernels::experts: ") +
            cudaGetErrorString(me);
      return false;
    }
  }

  if (!ran_grouped && can_group) {
    const bool use_tc_prefill = (r >= 64);
    const bool use_batched_tc =
        !use_tc_prefill && !g_force_exact_moe &&
        (r >= static_cast<size_t>(dsv41_tc_moe_min_r())) && dsv41_device_is_sm120();
    static const size_t small_dec_tile_max_r = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_SMALL_DEC_TILE_MAX_R"); e && e[0]) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 0 && v <= 16) return static_cast<size_t>(v);
      }
      return size_t(4);  // R=5..8 uses kDecodeTileM=8 to avoid reading hot experts twice
    }();
    const bool use_small_dec_tile =
        !use_tc_prefill && !use_batched_tc && (r <= small_dec_tile_max_r);
    const int tile_m = use_tc_prefill
                           ? kPrefillBM
                           : (use_batched_tc ? kBatchedTcBM : (use_small_dec_tile ? 4 : kDecodeTileM));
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
        } else if (use_batched_tc) {
          dim3 g1(static_cast<uint32_t>((width + kPrefillBN - 1) / kPrefillBN),
                  static_cast<uint32_t>(max_tiles));
          k_mxfp4_batched_tc_w13_swiglu<<<g1, 128, 0, cu_s>>>(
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
          k_mxfp4_batched_tc_w2_accum<<<g2, 128, 0, cu_s>>>(
              reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
              reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
              reinterpret_cast<const __nv_bfloat16*>(routed_act),
              ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
              reinterpret_cast<float*>(out_f32), top_k, width, hidden);
        } else {
          static const bool moe_dec_f16_on = [] {
            const char* e = std::getenv("BLACKFOLD_DSV41_MOE_DEC_F16");
            return !e || e[0] != '0';
          }();
          const bool use_dec_f16 =
              moe_dec_f16_on && !g_force_exact_moe && dsv41_device_is_sm120() &&
              ((hidden & 7) == 0) && ((x_stride & 7) == 0) && ((x_bf16 & 15u) == 0) &&
              ((routed_act & 15u) == 0) && (ws_->mxfp8_x_q8 != nullptr) &&
              (ws_->mxfp8_x_q8_cap >= r * static_cast<size_t>(hidden) * sizeof(__half));
          const void* x_in_ptr = reinterpret_cast<const void*>(x_bf16);
          int64_t x_in_ld = static_cast<int64_t>(x_stride);
          if (use_dec_f16) {
            dim3 gcvt(static_cast<uint32_t>(((hidden >> 3) + 255) / 256),
                      static_cast<uint32_t>(r));
            k_bf16_to_f16_rows<<<gcvt, 256, 0, cu_s>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
                reinterpret_cast<__half*>(ws_->mxfp8_x_q8), static_cast<int>(r), hidden);
            x_in_ptr = reinterpret_cast<const void*>(ws_->mxfp8_x_q8);
            x_in_ld = static_cast<int64_t>(hidden);
          }
          dim3 g1(static_cast<uint32_t>((width + 3) / 4), static_cast<uint32_t>(max_tiles));
          static const int w2_subw_cfg = [] {
            if (const char* e = std::getenv("BLACKFOLD_DSV41_W2_SUBW"); e && e[0]) {
              const long v = std::strtol(e, nullptr, 10);
              if (v == 4 || v == 8 || v == 32) return static_cast<int>(v);
            }
            return 8;  // 8 threads/row -> 128B full cache-line burst per subwarp on width=576
          }();
          auto run_dec_moe = [&](auto tag_small, auto tag_f16) {
            constexpr int kMC = decltype(tag_small)::value;
            constexpr bool kF16 = decltype(tag_f16)::value;
            k_mxfp4_decode_w13_swiglu<kMC, kF16><<<g1, 128, 0, cu_s>>>(
                reinterpret_cast<const uint8_t*>(ex.mxfp4_w1),
                reinterpret_cast<const uint8_t*>(ex.mxfp4_s1),
                reinterpret_cast<const uint8_t*>(ex.mxfp4_w3),
                reinterpret_cast<const uint8_t*>(ex.mxfp4_s3),
                x_in_ptr, x_in_ld, reinterpret_cast<const float*>(wts_f32),
                ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
                reinterpret_cast<void*>(routed_act),
                static_cast<int>(slots), top_k, width, hidden, swiglu_limit);
            if ((width >> 5) <= 12 || (w2_subw_cfg == 4 && (width >> 5) <= 20)) {
              dim3 g2(static_cast<uint32_t>((hidden + 31) / 32), static_cast<uint32_t>(max_tiles));
              k_mxfp4_decode_w2_accum<4, kMC, kF16><<<g2, 128, 0, cu_s>>>(
                  reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
                  reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
                  reinterpret_cast<const void*>(routed_act),
                  ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
                  reinterpret_cast<float*>(out_f32), top_k, width, hidden);
            } else if ((width >> 5) <= 32 && w2_subw_cfg != 32) {
              dim3 g2(static_cast<uint32_t>((hidden + 15) / 16), static_cast<uint32_t>(max_tiles));
              k_mxfp4_decode_w2_accum<8, kMC, kF16><<<g2, 128, 0, cu_s>>>(
                  reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
                  reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
                  reinterpret_cast<const void*>(routed_act),
                  ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
                  reinterpret_cast<float*>(out_f32), top_k, width, hidden);
            } else {
              dim3 g2(static_cast<uint32_t>((hidden + 3) / 4), static_cast<uint32_t>(max_tiles));
              k_mxfp4_decode_w2_accum<32, kMC, kF16><<<g2, 128, 0, cu_s>>>(
                  reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
                  reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
                  reinterpret_cast<const void*>(routed_act),
                  ws_->sorted_pair, ws_->tiles, ws_->num_tiles,
                  reinterpret_cast<float*>(out_f32), top_k, width, hidden);
            }
          };
          if (use_small_dec_tile) {
            if (use_dec_f16) run_dec_moe(std::integral_constant<int, 4>{}, std::true_type{});
            else run_dec_moe(std::integral_constant<int, 4>{}, std::false_type{});
          } else {
            if (use_dec_f16) run_dec_moe(std::integral_constant<int, kDecodeTileM>{}, std::true_type{});
            else run_dec_moe(std::integral_constant<int, kDecodeTileM>{}, std::false_type{});
          }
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

      static const int w2_subw_cfg = [] {
        if (const char* e = std::getenv("BLACKFOLD_DSV41_W2_SUBW"); e && e[0]) {
          const long v = std::strtol(e, nullptr, 10);
          if (v == 4 || v == 8 || v == 32) return static_cast<int>(v);
        }
        return 4;
      }();
      if ((width >> 5) <= 12 || (w2_subw_cfg == 4 && (width >> 5) <= 20)) {
        dim3 g2(static_cast<uint32_t>((hidden + 31) / 32), static_cast<uint32_t>(cP));
        k_mxfp4_moe_w2_accum_sub<4><<<g2, 128, 0, cu_s>>>(
            reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
            reinterpret_cast<const __nv_bfloat16*>(act_off),
            reinterpret_cast<const int32_t*>(pick_off),
            reinterpret_cast<float*>(out_off),
            static_cast<int>(cr), static_cast<int>(slots), top_k, n_routed, width, hidden);
      } else if ((width >> 5) <= 32 && w2_subw_cfg != 32) {
        dim3 g2(static_cast<uint32_t>((hidden + 15) / 16), static_cast<uint32_t>(cP));
        k_mxfp4_moe_w2_accum_sub<8><<<g2, 128, 0, cu_s>>>(
            reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
            reinterpret_cast<const __nv_bfloat16*>(act_off),
            reinterpret_cast<const int32_t*>(pick_off),
            reinterpret_cast<float*>(out_off),
            static_cast<int>(cr), static_cast<int>(slots), top_k, n_routed, width, hidden);
      } else {
        dim3 g2(static_cast<uint32_t>((hidden + 3) / 4), static_cast<uint32_t>(cP));
        k_mxfp4_moe_w2_accum_sub<32><<<g2, 128, 0, cu_s>>>(
            reinterpret_cast<const uint8_t*>(ex.mxfp4_w2),
            reinterpret_cast<const uint8_t*>(ex.mxfp4_s2),
            reinterpret_cast<const __nv_bfloat16*>(act_off),
            reinterpret_cast<const int32_t*>(pick_off),
            reinterpret_cast<float*>(out_off),
            static_cast<int>(cr), static_cast<int>(slots), top_k, n_routed, width, hidden);
      }
    }
  }

  // 3. Shared expert: 4.5-bpw FP16-scale MXFP4 decode fast-path (R <= 64), else FP8 32x32
  if (ex.sh_w1.present() && !shared_done) {
    const bool use_mxfp4_sh_dec =
        !g_force_exact_moe && ex.sh_w1.fp4_words != 0 && ex.sh_w1.fp4_scales != 0 &&
        ex.sh_w3.fp4_words != 0 && ex.sh_w3.fp4_scales != 0 &&
        ex.sh_w2.fp4_words != 0 && ex.sh_w2.fp4_scales != 0 &&
        (r <= 64) && ((hidden & 31) == 0) && ((width & 31) == 0);
    if (use_mxfp4_sh_dec) {
      const bool use_mxfp4_sh_tc =
          dsv41_dec_dense_tc_enabled() && (r >= 6) && (r <= 64) && (width >= 256) &&
          ((width & 31) == 0) && ((hidden & 31) == 0) && dsv41_device_is_sm120();
      if (use_mxfp4_sh_tc) {
        launch_mxfp4_f16s_shared_tc(ex, reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                    static_cast<int64_t>(x_stride),
                                    reinterpret_cast<__nv_bfloat16*>(shared_act),
                                    reinterpret_cast<float*>(out_f32), r, width, hidden,
                                    swiglu_limit, cu_s, ws_ ? ws_->sh_gu_f32 : nullptr,
                                    ws_ ? ws_->sh_gu_cap : 0);
      } else {
        launch_mxfp4_f16s_shared_mr(ex, reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                    static_cast<int64_t>(x_stride),
                                    reinterpret_cast<__nv_bfloat16*>(shared_act),
                                    reinterpret_cast<float*>(out_f32), r, width, hidden,
                                    swiglu_limit, cu_s);
      }
    } else {
    bool ran_cublas_shared = false;
    if (r > 32 && cublas_ != nullptr) {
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

      if (sh_g != nullptr && sh_u != nullptr) {
        static const bool mxfp8_sh_on = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_MXFP8");
          return !e || e[0] != '0';
        }();
        const size_t max_hw = static_cast<size_t>(std::max(hidden, width));
        const bool use_mxfp4_sh_prefill =
            !g_force_exact_moe && dsv41_prefill_dense_fp4_enabled() &&
            ex.sh_w1.pf4_words != 0 && ex.sh_w1.pf4_scales != 0 &&
            ex.sh_w3.pf4_words != 0 && ex.sh_w3.pf4_scales != 0 &&
            ex.sh_w2.pf4_words != 0 && ex.sh_w2.pf4_scales != 0 &&
            (r >= 128) && ((hidden & 63) == 0) && ((width & 63) == 0) &&
            (ws_ != nullptr) && dsv41_device_is_sm120() &&
            ws_->ensure_w4a4(r * (max_hw >> 3), r * (max_hw >> 5), 0, 0, cu_s);
        const bool use_mxfp8_sh =
            !use_mxfp4_sh_prefill && !g_force_exact_moe && mxfp8_sh_on && (r >= 128) &&
            ((hidden & 63) == 0) && ((width & 63) == 0) && (ws_ != nullptr) &&
            dsv41_device_is_sm120() &&
            ws_->ensure_mxfp8(r * max_hw, r * (max_hw >> 5), cu_s);
        if (use_mxfp4_sh_prefill) {
          const bool use_fused_sh_fp32 =
              dsv41_fused_shared_pf_enabled() &&
              ws_->ensure_w4a4(r * (max_hw >> 3), r * (max_hw >> 5),
                               r * static_cast<size_t>(width >> 3),
                               r * static_cast<size_t>(width >> 5), cu_s);
          launch_quant_bf16_to_mxfp4_h32(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                         static_cast<int64_t>(x_stride), ws_->w4a4_q4,
                                         ws_->w4a4_s8, r, hidden, cu_s);
          const uint8_t* sh_a_q4 = nullptr;
          const uint8_t* sh_a_s8 = nullptr;
          if (use_fused_sh_fp32) {
            dim3 g13s(static_cast<uint32_t>((width + kW4A4BN - 1) / kW4A4BN),
                      static_cast<uint32_t>((r + kW4A4BM - 1) / kW4A4BM));
            launch_mxfp4_shared_w13_swiglu_h32(
                g13s, cu_s,
                reinterpret_cast<const uint8_t*>(ex.sh_w1.pf4_words),
                reinterpret_cast<const uint8_t*>(ex.sh_w1.pf4_scales),
                reinterpret_cast<const uint8_t*>(ex.sh_w3.pf4_words),
                reinterpret_cast<const uint8_t*>(ex.sh_w3.pf4_scales),
                reinterpret_cast<const uint8_t*>(ws_->w4a4_q4), ws_->w4a4_s8,
                ws_->w4a4_a_q4, ws_->w4a4_a_s8, static_cast<int>(r), width, hidden, swiglu_limit);
            sh_a_q4 = reinterpret_cast<const uint8_t*>(ws_->w4a4_a_q4);
            sh_a_s8 = ws_->w4a4_a_s8;
          } else {
            dim3 g13(static_cast<uint32_t>((width + 127) / 128),
                     static_cast<uint32_t>((r + 127) / 128));
            launch_mxfp4_gemm_sm120<true, false>(
                g13, cu_s,
                reinterpret_cast<const uint8_t*>(ex.sh_w1.pf4_words),
                reinterpret_cast<const uint8_t*>(ex.sh_w1.pf4_scales),
                reinterpret_cast<const uint8_t*>(ws_->w4a4_q4), ws_->w4a4_s8,
                sh_g, static_cast<int64_t>(width), static_cast<int>(r), width, hidden);
            launch_mxfp4_gemm_sm120<true, false>(
                g13, cu_s,
                reinterpret_cast<const uint8_t*>(ex.sh_w3.pf4_words),
                reinterpret_cast<const uint8_t*>(ex.sh_w3.pf4_scales),
                reinterpret_cast<const uint8_t*>(ws_->w4a4_q4), ws_->w4a4_s8,
                sh_u, static_cast<int64_t>(width), static_cast<int>(r), width, hidden);

            const uint32_t sblk = static_cast<uint32_t>(std::min<size_t>((rw + 255) / 256, 65535));
            k_swiglu_f32_to_bf16<<<sblk, 256, 0, cu_s>>>(
                sh_g, sh_u, reinterpret_cast<__nv_bfloat16*>(shared_act),
                static_cast<int64_t>(rw), swiglu_limit);

            launch_quant_bf16_to_mxfp4_h32(reinterpret_cast<const __nv_bfloat16*>(shared_act),
                                           static_cast<int64_t>(width), ws_->w4a4_q4, ws_->w4a4_s8,
                                           r, width, cu_s);
            sh_a_q4 = reinterpret_cast<const uint8_t*>(ws_->w4a4_q4);
            sh_a_s8 = ws_->w4a4_s8;
          }
          dim3 g2(static_cast<uint32_t>((hidden + 127) / 128),
                  static_cast<uint32_t>((r + 127) / 128));
          if (out_bf16) {
            launch_mxfp4_gemm_sm120<false, true>(
                g2, cu_s,
                reinterpret_cast<const uint8_t*>(ex.sh_w2.pf4_words),
                reinterpret_cast<const uint8_t*>(ex.sh_w2.pf4_scales),
                sh_a_q4, sh_a_s8,
                reinterpret_cast<void*>(out_f32), static_cast<int64_t>(hidden), static_cast<int>(r),
                hidden, width);
          } else {
            launch_mxfp4_gemm_sm120<true, true>(
                g2, cu_s,
                reinterpret_cast<const uint8_t*>(ex.sh_w2.pf4_words),
                reinterpret_cast<const uint8_t*>(ex.sh_w2.pf4_scales),
                sh_a_q4, sh_a_s8,
                reinterpret_cast<void*>(out_f32), static_cast<int64_t>(hidden), static_cast<int>(r),
                hidden, width);
          }
          ran_cublas_shared = true;
        } else if (use_mxfp8_sh) {
          if (!ran_w4a8) {
            dim3 qg_x(static_cast<uint32_t>(((hidden >> 5) + 15) / 16), static_cast<uint32_t>(r));
            k_quant_bf16_to_fp8_1x32<<<qg_x, 128, 0, cu_s>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int64_t>(x_stride),
                reinterpret_cast<uint32_t*>(ws_->mxfp8_x_q8), ws_->mxfp8_x_s8, static_cast<int>(r),
                hidden);
          }
          dim3 g13(static_cast<uint32_t>((width + 127) / 128), static_cast<uint32_t>((r + 127) / 128));
          launch_mxfp8_32x32_gemm_sm120<true, false>(
              g13, cu_s,
              reinterpret_cast<const uint8_t*>(ex.sh_w1.words),
              reinterpret_cast<const uint8_t*>(ex.sh_w1.scales), ws_->mxfp8_x_q8, ws_->mxfp8_x_s8,
              sh_g, static_cast<int64_t>(width), static_cast<int>(r), width, hidden);
          launch_mxfp8_32x32_gemm_sm120<true, false>(
              g13, cu_s,
              reinterpret_cast<const uint8_t*>(ex.sh_w3.words),
              reinterpret_cast<const uint8_t*>(ex.sh_w3.scales), ws_->mxfp8_x_q8, ws_->mxfp8_x_s8,
              sh_u, static_cast<int64_t>(width), static_cast<int>(r), width, hidden);

          const uint32_t sblk = static_cast<uint32_t>(std::min<size_t>((rw + 255) / 256, 65535));
          k_swiglu_f32_to_bf16<<<sblk, 256, 0, cu_s>>>(
              sh_g, sh_u, reinterpret_cast<__nv_bfloat16*>(shared_act),
              static_cast<int64_t>(rw), swiglu_limit);

          dim3 qg_a(static_cast<uint32_t>(((width >> 5) + 15) / 16), static_cast<uint32_t>(r));
          k_quant_bf16_to_fp8_1x32<<<qg_a, 128, 0, cu_s>>>(
              reinterpret_cast<const __nv_bfloat16*>(shared_act), static_cast<int64_t>(width),
              reinterpret_cast<uint32_t*>(ws_->mxfp8_x_q8), ws_->mxfp8_x_s8, static_cast<int>(r),
              width);
          dim3 g2(static_cast<uint32_t>((hidden + 127) / 128), static_cast<uint32_t>((r + 127) / 128));
          if (out_bf16) {
            launch_mxfp8_32x32_gemm_sm120<false, true>(
                g2, cu_s,
                reinterpret_cast<const uint8_t*>(ex.sh_w2.words),
                reinterpret_cast<const uint8_t*>(ex.sh_w2.scales), ws_->mxfp8_x_q8, ws_->mxfp8_x_s8,
                reinterpret_cast<void*>(out_f32), static_cast<int64_t>(hidden), static_cast<int>(r),
                hidden, width);
          } else {
            launch_mxfp8_32x32_gemm_sm120<true, true>(
                g2, cu_s,
                reinterpret_cast<const uint8_t*>(ex.sh_w2.words),
                reinterpret_cast<const uint8_t*>(ex.sh_w2.scales), ws_->mxfp8_x_q8, ws_->mxfp8_x_s8,
                reinterpret_cast<void*>(out_f32), static_cast<int64_t>(hidden), static_cast<int>(r),
                hidden, width);
          }
          ran_cublas_shared = true;
        } else if (out_bf16) {
          err = "Dsv41NativeKernels::experts(out_bf16=true) requires MXFP4 or MXFP8 shared expert";
          return false;
        } else if (eff_ws_w != 0) {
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
    }

    if (!ran_cublas_shared) {
      if (out_bf16) {
        err = "Dsv41NativeKernels::experts(out_bf16=true) could not run MXFP4/MXFP8 shared expert";
        return false;
      }
      launch_fp8_shared_mr(ex, reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                           static_cast<int64_t>(x_stride),
                           reinterpret_cast<__nv_bfloat16*>(shared_act),
                           reinterpret_cast<float*>(out_f32), r, width, hidden, swiglu_limit,
                           cu_s);
    }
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
