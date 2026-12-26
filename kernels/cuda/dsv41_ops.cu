// Exact Blackwell CUDA helper kernels for DeepSeek-V4.1 (ops.zig + exact.zig).
#include "blackfold/dsv41_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace bf::dsv41 {
namespace {

uint32_t blk_cap(size_t count, size_t threads) {
  return static_cast<uint32_t>(std::min<size_t>((count + threads - 1) / threads, 65535));
}

size_t last_pow2(size_t n) {
  if (n == 0) return 0;
  size_t p = 1;
  while ((p << 1) <= n) p <<= 1;
  return p;
}

size_t rms_lanes(size_t d, size_t rows) {
  const size_t dim0 = d / 4;
  const size_t d0 = (dim0 < 512) ? last_pow2(dim0) : 512;
  const size_t d1 = (rows < 512) ? last_pow2(rows) : 512;
  const size_t bw = std::min<size_t>(d0, 32);
  const size_t bh = std::min<size_t>(d1, 512 / bw);
  return std::min<size_t>(d0, 512 / bh);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* in, float* out, uint64_t n) {
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += uint64_t(gridDim.x) * blockDim.x)
    out[i] = __bfloat162float(in[i]);
}

__global__ void k_f16_to_f32(const __half* in, float* out, uint64_t n) {
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += uint64_t(gridDim.x) * blockDim.x)
    out[i] = __half2float(in[i]);
}

__global__ void k_f16_to_bf16(const __half* in, __nv_bfloat16* out, uint64_t n) {
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += uint64_t(gridDim.x) * blockDim.x)
    out[i] = __float2bfloat16_rn(__half2float(in[i]));
}

__global__ void k_f32_to_bf16(const float* in, __nv_bfloat16* out, uint64_t n) {
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += uint64_t(gridDim.x) * blockDim.x)
    out[i] = __float2bfloat16_rn(in[i]);
}

__global__ void k_add2_bf16(const float* g0, const float* g1, __nv_bfloat16* out, uint64_t n) {
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += uint64_t(gridDim.x) * blockDim.x)
    out[i] = __float2bfloat16_rn(__fadd_rn(g0[i], g1[i]));
}

__global__ void k_copy_rows16(const uint4* src, uint64_t sld, uint4* dst, uint64_t dld,
                              uint64_t n16) {
  const uint64_t r = blockIdx.y;
  const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n16) dst[r * dld + i] = src[r * sld + i];
}

__global__ void k_copy_rows_bytes(const uint8_t* src, uint64_t sld, uint8_t* dst, uint64_t dld,
                                  uint64_t bytes) {
  const uint64_t r = blockIdx.x;
  for (uint64_t j = threadIdx.x; j < bytes; j += blockDim.x) dst[r * dld + j] = src[r * sld + j];
}

__global__ void k_scatter_rows(const uint8_t* src, int64_t sld, const int64_t* idx, uint8_t* dst,
                               int64_t dld, int64_t bytes, int rows) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const uint8_t* s = src + int64_t(r) * sld;
  uint8_t* d = dst + idx[r] * dld;
  if ((((uintptr_t)s | (uintptr_t)d | (uintptr_t)bytes) & 15) == 0) {
    const auto* s4 = reinterpret_cast<const uint4*>(s);
    auto* d4 = reinterpret_cast<uint4*>(d);
    for (int64_t j = threadIdx.x; j < bytes / 16; j += blockDim.x) d4[j] = s4[j];
  } else {
    for (int64_t j = threadIdx.x; j < bytes; j += blockDim.x) d[j] = s[j];
  }
}

__global__ void k_gather_rows(const uint8_t* src, int64_t sld, const int64_t* idx, uint8_t* dst,
                              int64_t dld, int64_t bytes, int rows) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const uint8_t* s = src + idx[r] * sld;
  uint8_t* d = dst + int64_t(r) * dld;
  if ((((uintptr_t)s | (uintptr_t)d | (uintptr_t)bytes) & 15) == 0) {
    const auto* s4 = reinterpret_cast<const uint4*>(s);
    auto* d4 = reinterpret_cast<uint4*>(d);
    for (int64_t j = threadIdx.x; j < bytes / 16; j += blockDim.x) d4[j] = s4[j];
  } else {
    for (int64_t j = threadIdx.x; j < bytes; j += blockDim.x) d[j] = s[j];
  }
}

__device__ __forceinline__ unsigned long long score_key(float x, int j) {
  if (isnan(x)) x = __int_as_float(0xFF800000u);  // Quarantine NaN to -Inf (below all finite scores)
  unsigned int bits = __float_as_uint(x);
  if (bits == 0x80000000u) bits = 0u;
  const int sb = static_cast<int>(bits);
  const int ordered = (sb < 0) ? (sb ^ 0x7FFFFFFF) : sb;
  const unsigned long long key = (static_cast<unsigned long long>(static_cast<long long>(ordered)) << 32) |
                                 static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<unsigned int>(j));
  return key ^ 0x8000000000000000ull;
}

__global__ void __launch_bounds__(1024) k_topk_i64(const long long* keys, long long ks, int n,
                                                   int k, long long* top) {
  __shared__ unsigned int hist[256];
  __shared__ unsigned long long prefix_s, mask_s;
  __shared__ int want_s, count_s, done_s;
  const long long* row = keys + static_cast<long long>(blockIdx.x) * ks;
  long long* out = top + static_cast<long long>(blockIdx.x) * k;
  if (threadIdx.x == 0) {
    prefix_s = 0;
    mask_s = 0;
    want_s = k;
    count_s = 0;
    done_s = 0;
  }
  __syncthreads();
  for (int d = 7; d >= 0; --d) {
    for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    const unsigned long long prefix = prefix_s, mask = mask_s;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const unsigned long long u = static_cast<unsigned long long>(row[i]) ^ 0x8000000000000000ull;
      if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int want = want_s;
      int b = 255;
      for (; b > 0; --b) {
        if (static_cast<int>(hist[b]) >= want) break;
        want -= static_cast<int>(hist[b]);
      }
      prefix_s = prefix | (static_cast<unsigned long long>(b) << (8 * d));
      mask_s = mask | (0xffull << (8 * d));
      if (static_cast<int>(hist[b]) == want) {
        done_s = 1;
      }
      want_s = want;
    }
    __syncthreads();
    if (done_s) break;
  }
  const unsigned long long kth = prefix_s;
  if (done_s) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const unsigned long long u = static_cast<unsigned long long>(row[i]) ^ 0x8000000000000000ull;
      if (u >= kth) {
        const int at = atomicAdd(&count_s, 1);
        if (at < k) out[at] = row[i];
      }
    }
    return;
  }
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const unsigned long long u = static_cast<unsigned long long>(row[i]) ^ 0x8000000000000000ull;
    if (u > kth) out[atomicAdd(&count_s, 1)] = row[i];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const unsigned long long u = static_cast<unsigned long long>(row[i]) ^ 0x8000000000000000ull;
    if (u == kth) {
      const int at = atomicAdd(&count_s, 1);
      if (at < k) out[at] = row[i];
    }
  }
}

__global__ void __launch_bounds__(1024) k_topk_indices(const float* score, long long ss, int n,
                                                       int k, const long long* vis,
                                                       long long* out) {
  __shared__ unsigned int hist[256];
  __shared__ unsigned long long prefix_s, mask_s;
  __shared__ int want_s, count_s, done_s;
  __shared__ long long cols[2048];
  const float* row = score + static_cast<long long>(blockIdx.x) * ss;
  if (threadIdx.x == 0) {
    prefix_s = 0;
    mask_s = 0;
    want_s = k;
    count_s = 0;
    done_s = 0;
  }
  __syncthreads();
  for (int d = 7; d >= 0; --d) {
    for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    const unsigned long long prefix = prefix_s, mask = mask_s;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const unsigned long long u = score_key(row[i], i);
      if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int want = want_s;
      int b = 255;
      for (; b > 0; --b) {
        if (static_cast<int>(hist[b]) >= want) break;
        want -= static_cast<int>(hist[b]);
      }
      prefix_s = prefix | (static_cast<unsigned long long>(b) << (8 * d));
      mask_s = mask | (0xffull << (8 * d));
      if (static_cast<int>(hist[b]) == want) {
        done_s = 1;
      }
      want_s = want;
    }
    __syncthreads();
    if (done_s) break;
  }
  const unsigned long long kth = prefix_s;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    if (score_key(row[i], i) >= kth) {
      const int at = atomicAdd(&count_s, 1);
      if (at < k) cols[at] = i;
    }
  }
  int p = 1;
  while (p < k) p <<= 1;
  for (int i = k + threadIdx.x; i < p; i += blockDim.x) cols[i] = 0x7FFFFFFFFFFFFFFFll;
  for (int size = 2; size <= p; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      __syncthreads();
      for (int i = threadIdx.x; i < p; i += blockDim.x) {
        const int j = i ^ stride;
        if (j > i) {
          const bool up = (i & size) == 0;
          const long long a = cols[i], b = cols[j];
          if ((a > b) == up) {
            cols[i] = b;
            cols[j] = a;
          }
        }
      }
    }
  }
  __syncthreads();
  const long long v = vis[blockIdx.x];
  long long* o = out + static_cast<long long>(blockIdx.x) * k;
  for (int i = threadIdx.x; i < k; i += blockDim.x) o[i] = (cols[i] < v) ? cols[i] : -1;
}

__global__ void k_iota_vis(const long long* vis, long long* out, int nb) {
  const int r = blockIdx.y;
  const long long v = vis[r];
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nb; j += gridDim.x * blockDim.x) {
    out[static_cast<long long>(r) * nb + j] = (j < v) ? static_cast<long long>(j) : -1;
  }
}

__global__ void k_cand_fast(const float* score, long long ss, int nb, int bsize,
                            const long long* vis, uint8_t* out, long long os) {
  const int r = blockIdx.y;
  const long long t = vis[r] - 1;
  const long long last = (t >= 0) ? (t / bsize) : -((-t + bsize - 1) / bsize);
  for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
    const float* s = score + static_cast<long long>(r) * ss + static_cast<long long>(b) * bsize;
    bool nan = false, above = false;
    for (int j = 0; j < bsize; ++j) {
      const float x = s[j];
      if (x != x) nan = true;
      else if (x > -__int_as_float(0x7f800000)) above = true;
    }
    out[static_cast<long long>(r) * os + b] = static_cast<uint8_t>((!nan && above) || b == last);
  }
}

__global__ void k_block_max(const float* score, long long ss, int width, int bsize,
                            const long long* vis, float* out, long long os, int nb) {
  const int r = blockIdx.y;
  const long long t = vis[r] - 1;
  const long long last = (t >= 0) ? (t / bsize) : -((-t + bsize - 1) / bsize);
  const float ninf = -__int_as_float(0x7f800000);
  for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
    const float* s = score + static_cast<long long>(r) * ss + static_cast<long long>(b) * bsize;
    float m = ninf;
    bool nan = false;
    for (int j = 0; j < bsize && b * bsize + j < width; ++j) {
      const float x = s[j];
      if (x != x) nan = true;
      else if (x > m) m = x;
    }
    float v = nan ? __int_as_float(0x7fc00000) : m;
    if (b == last) v = __int_as_float(0x7f800000);
    out[static_cast<long long>(r) * os + b] = v;
  }
}

__global__ void k_pool_pick(const float* bmax, long long bs, int nb, const long long* idx, int k,
                            uint8_t* mask, long long ms, int* cblk) {
  const int r = blockIdx.x;
  const float ninf = -__int_as_float(0x7f800000);
  if (mask != nullptr) {
    for (int b = threadIdx.x; b < nb; b += blockDim.x) mask[static_cast<long long>(r) * ms + b] = 0;
    __syncthreads();
  }
  for (int j = threadIdx.x; j < k; j += blockDim.x) {
    const long long c = idx[static_cast<long long>(r) * k + j];
    const bool ok = bmax[static_cast<long long>(r) * bs + c] > ninf;
    if (mask != nullptr && ok) mask[static_cast<long long>(r) * ms + c] = 1;
    if (cblk != nullptr) cblk[static_cast<long long>(r) * k + j] = ok ? static_cast<int>(c) : -1;
  }
}

__global__ void k_apply_pool(float* score, long long ss, int width, int bsize, const uint8_t* mask,
                             long long ms) {
  const int r = blockIdx.y;
  const float ninf = -__int_as_float(0x7f800000);
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x) {
    if (!mask[static_cast<long long>(r) * ms + j / bsize])
      score[static_cast<long long>(r) * ss + j] = ninf;
  }
}

__global__ void __launch_bounds__(1024) k_argmax_rows_f32(const float* logits, uint64_t ld, int n,
                                                          uint32_t* out) {
  const float* row = logits + uint64_t(blockIdx.x) * ld;
  const float ninf = -__int_as_float(0x7f800000);
  float bv = ninf;
  int bi = 0x7fffffff;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = row[i];
    if (v == v && (v > bv || (v == bv && i < bi))) {
      bv = v;
      bi = i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
    const int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float sv[32];
  __shared__ int si[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (warp != 0) return;
  const int nw = (blockDim.x + 31) >> 5;
  bv = (lane < nw) ? sv[lane] : ninf;
  bi = (lane < nw) ? si[lane] : 0x7fffffff;
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
    const int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    const float f0 = row[0];
    out[blockIdx.x] = (f0 != f0 || bi == 0x7fffffff) ? 0u : static_cast<uint32_t>(bi);
  }
}

__global__ void __launch_bounds__(256)
k_row_target_logprob_f32(const float* __restrict__ logits, uint64_t ld, int vocab,
                         const int32_t* __restrict__ targets, float* __restrict__ out_lp) {
  const int r = static_cast<int>(blockIdx.x);
  const float* row = logits + static_cast<uint64_t>(r) * ld;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  constexpr int kNumWarps = 8;  // 256 / 32

  // Pass 1: exact max across [0, vocab)
  float local_max = -__int_as_float(0x7f800000);
  for (int i = tid; i < vocab; i += blockDim.x) {
    const float v = row[i];
    if (v > local_max) local_max = v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, local_max, off);
    if (ov > local_max) local_max = ov;
  }
  __shared__ float smax[kNumWarps];
  if (lane == 0) smax[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float m = (lane < kNumWarps) ? smax[lane] : -__int_as_float(0x7f800000);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float om = __shfl_down_sync(0xffffffffu, m, off);
      if (om > m) m = om;
    }
    if (lane == 0) smax[0] = m;
  }
  __syncthreads();
  const float max_v = smax[0];

  // Pass 2: double-precision sum_{i=0..vocab-1} exp(double(logits[r*ld + i] - max_v))
  double local_sum = 0.0;
  for (int i = tid; i < vocab; i += blockDim.x) {
    local_sum += exp(static_cast<double>(row[i] - max_v));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
  }
  __shared__ double ssum[kNumWarps];
  if (lane == 0) ssum[warp] = local_sum;
  __syncthreads();
  if (warp == 0) {
    double s = (lane < kNumWarps) ? ssum[lane] : 0.0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
      const int32_t t = targets[r];
      if (t >= 0 && t < vocab) {
        const double lse = static_cast<double>(max_v) + log(s);
        out_lp[r] = static_cast<float>(static_cast<double>(row[t]) - lse);
      } else {
        out_lp[r] = -100.0f;
      }
    }
  }
}

__global__ void k_exact_rms_norm(const __nv_bfloat16* x, long long ldx, const __nv_bfloat16* w,
                                 __nv_bfloat16* out, long long ldo, int rows, int D, float factor,
                                 float eps) {
  extern __shared__ float shared[];
  __shared__ float rs[64];
  const int L = blockDim.x;
  const int lane = threadIdx.x;
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const bool live = row < rows;
  const __nv_bfloat16* xr = x + static_cast<long long>(live ? row : 0) * ldx;
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  if (live) {
    for (int idx = lane; idx * 4 + 3 < D; idx += L) {
      const float a = __bfloat162float(xr[idx * 4 + 0]);
      const float b = __bfloat162float(xr[idx * 4 + 1]);
      const float c = __bfloat162float(xr[idx * 4 + 2]);
      const float d = __bfloat162float(xr[idx * 4 + 3]);
      acc0 = __fadd_rn(acc0, __fmul_rn(a, a));
      acc1 = __fadd_rn(acc1, __fmul_rn(b, b));
      acc2 = __fadd_rn(acc2, __fmul_rn(c, c));
      acc3 = __fadd_rn(acc3, __fmul_rn(d, d));
    }
  }
  float v = __fadd_rn(__fadd_rn(__fadd_rn(acc0, acc1), acc2), acc3);
  int dim_x = L;
  if (L > 32) {
    const int base = threadIdx.x + threadIdx.y * L;
    shared[base] = v;
    for (int offset = L / 2; offset >= 32; offset >>= 1) {
      __syncthreads();
      if (lane < offset && lane + offset < L) {
        v = __fadd_rn(v, shared[base + offset]);
        shared[base] = v;
      }
    }
    dim_x = 32;
  }
  __syncthreads();
  for (int offset = dim_x >> 1; offset > 0; offset >>= 1)
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, offset));
  if (lane == 0) rs[threadIdx.y] = rsqrtf(__fadd_rn(__fmul_rn(v, factor), eps));
  __syncthreads();
  if (!live) return;
  const float r = rs[threadIdx.y];
  __nv_bfloat16* o = out + static_cast<long long>(row) * ldo;
  for (int j = lane; j < D; j += L) {
    const float y = __fmul_rn(__bfloat162float(xr[j]), r);
    o[j] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(w[j]), y));
  }
}

__global__ void k_exact_compress2(const float* kv, const float* score, __nv_bfloat16* out, int G,
                                  int C) {
  const long long n = static_cast<long long>(G) * C;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const long long g = i / C, c = i % C;
    const float s0 = score[(g * 2) * C + c];
    const float s1 = score[(g * 2 + 1) * C + c];
    float m = -3.402823466e+38f;
    m = (m < s0) ? s0 : m;
    m = (m < s1) ? s1 : m;
    float sum = 0.f;
    sum = __fadd_rn(sum, expf(__fsub_rn(s0, m)));
    sum = __fadd_rn(sum, expf(__fsub_rn(s1, m)));
    const float p0 = __fdiv_rn(expf(__fsub_rn(s0, m)), sum);
    const float p1 = __fdiv_rn(expf(__fsub_rn(s1, m)), sum);
    const float y0 = __fmul_rn(kv[(g * 2) * C + c], p0);
    const float y1 = __fmul_rn(kv[(g * 2 + 1) * C + c], p1);
    float t = __fadd_rn(__fadd_rn(0.f, y0), __fadd_rn(0.f, y1));
    out[i] = __float2bfloat16_rn(t);
  }
}

__global__ void k_exact_rope(__nv_bfloat16* x, long long ldx, int off, const float* cos_t,
                             const float* sin_t, const long long* pos, int n, int half,
                             int inverse) {
  const long long total = static_cast<long long>(n) * half;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const long long r = i / half, k = i % half;
    __nv_bfloat16* p = x + r * ldx + off + 2 * k;
    const float a = __bfloat162float(p[0]);
    const float b = __bfloat162float(p[1]);
    const long long t = pos[r] * half + k;
    const float c = cos_t[t];
    const float d = inverse ? -sin_t[t] : sin_t[t];
    p[0] = __float2bfloat16_rn(__fmaf_rn(a, c, -__fmul_rn(b, d)));
    p[1] = __float2bfloat16_rn(__fmaf_rn(b, c, __fmul_rn(a, d)));
  }
}

__global__ void k_exact_bf16_scale(const float* in, __nv_bfloat16* out, uint64_t count, float s) {
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += uint64_t(gridDim.x) * blockDim.x)
    out[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(__float2bfloat16_rn(in[i])), s));
}

__global__ void k_exact_hc_mean4(const __nv_bfloat16* h, __nv_bfloat16* out, long long os, int rows,
                                 int D) {
  const long long total = static_cast<long long>(rows) * D;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const long long r = i / D, d = i % D;
    const __nv_bfloat16* x = h + r * 4 * D + d;
    const float a0 = __bfloat162float(x[0]);
    const float a1 = __bfloat162float(x[D]);
    const float a2 = __bfloat162float(x[2 * D]);
    const float a3 = __bfloat162float(x[3 * D]);
    const float s = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
    out[r * os + d] = __float2bfloat16_rn(__fmul_rn(s, 0.25f));
  }
}

}  // namespace

int launch_bf16_to_f32(uint64_t in_bf16, uint64_t out_f32, size_t count, Stream stream) {
  if (count == 0) return 0;
  k_bf16_to_f32<<<blk_cap(count, 256), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(in_bf16), reinterpret_cast<float*>(out_f32), count);
  return static_cast<int>(cudaGetLastError());
}

int launch_f16_to_f32(uint64_t in_f16, uint64_t out_f32, size_t count, Stream stream) {
  if (count == 0) return 0;
  k_f16_to_f32<<<blk_cap(count, 256), 256, 0, stream>>>(
      reinterpret_cast<const __half*>(in_f16), reinterpret_cast<float*>(out_f32), count);
  return static_cast<int>(cudaGetLastError());
}

int launch_f16_to_bf16(uint64_t in_f16, uint64_t out_bf16, size_t count, Stream stream) {
  if (count == 0) return 0;
  k_f16_to_bf16<<<blk_cap(count, 256), 256, 0, stream>>>(
      reinterpret_cast<const __half*>(in_f16), reinterpret_cast<__nv_bfloat16*>(out_bf16), count);
  return static_cast<int>(cudaGetLastError());
}

int launch_f32_to_bf16(uint64_t in_f32, uint64_t out_bf16, size_t count, Stream stream) {
  if (count == 0) return 0;
  k_f32_to_bf16<<<blk_cap(count, 256), 256, 0, stream>>>(
      reinterpret_cast<const float*>(in_f32), reinterpret_cast<__nv_bfloat16*>(out_bf16), count);
  return static_cast<int>(cudaGetLastError());
}

int launch_add2_bf16(uint64_t g0_f32, uint64_t g1_f32, uint64_t out_bf16, size_t count,
                     Stream stream) {
  if (count == 0) return 0;
  k_add2_bf16<<<blk_cap(count, 256), 256, 0, stream>>>(
      reinterpret_cast<const float*>(g0_f32), reinterpret_cast<const float*>(g1_f32),
      reinterpret_cast<__nv_bfloat16*>(out_bf16), count);
  return static_cast<int>(cudaGetLastError());
}

int launch_copy_rows(uint64_t src, size_t src_ld_bytes, uint64_t dst, size_t dst_ld_bytes,
                     size_t row_bytes, size_t rows, Stream stream) {
  if (rows == 0 || row_bytes == 0) return 0;
  if (((src | dst | src_ld_bytes | dst_ld_bytes | row_bytes) & 15) == 0 && rows <= 65535) {
    dim3 g(blk_cap(row_bytes / 16, 256), static_cast<uint32_t>(rows), 1);
    k_copy_rows16<<<g, 256, 0, stream>>>(reinterpret_cast<const uint4*>(src), src_ld_bytes / 16,
                                         reinterpret_cast<uint4*>(dst), dst_ld_bytes / 16,
                                         row_bytes / 16);
  } else {
    k_copy_rows_bytes<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(src), src_ld_bytes, reinterpret_cast<uint8_t*>(dst),
        dst_ld_bytes, row_bytes);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_scatter_rows(uint64_t src, size_t src_ld_bytes, uint64_t idx_i64, uint64_t dst,
                        size_t dst_ld_bytes, size_t row_bytes, size_t rows, Stream stream) {
  if (rows == 0) return 0;
  k_scatter_rows<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(src), static_cast<int64_t>(src_ld_bytes),
      reinterpret_cast<const int64_t*>(idx_i64), reinterpret_cast<uint8_t*>(dst),
      static_cast<int64_t>(dst_ld_bytes), static_cast<int64_t>(row_bytes), static_cast<int>(rows));
  return static_cast<int>(cudaGetLastError());
}

int launch_gather_rows(uint64_t src, size_t src_ld_bytes, uint64_t idx_i64, uint64_t dst,
                       size_t dst_ld_bytes, size_t row_bytes, size_t rows, Stream stream) {
  if (rows == 0) return 0;
  k_gather_rows<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(src), static_cast<int64_t>(src_ld_bytes),
      reinterpret_cast<const int64_t*>(idx_i64), reinterpret_cast<uint8_t*>(dst),
      static_cast<int64_t>(dst_ld_bytes), static_cast<int64_t>(row_bytes), static_cast<int>(rows));
  return static_cast<int>(cudaGetLastError());
}

int launch_topk_i64(uint64_t keys_i64, size_t ks, size_t rows, size_t n, size_t k, uint64_t top_i64,
                    Stream stream) {
  if (rows == 0) return 0;
  k_topk_i64<<<static_cast<uint32_t>(rows), 1024, 0, stream>>>(
      reinterpret_cast<const long long*>(keys_i64), static_cast<long long>(ks), static_cast<int>(n),
      static_cast<int>(k), reinterpret_cast<long long*>(top_i64));
  return static_cast<int>(cudaGetLastError());
}

int launch_topk_indices(uint64_t score_f32, size_t ss, size_t rows, size_t n, size_t k,
                        uint64_t vis_i64, uint64_t out_i64, Stream stream) {
  if (rows == 0) return 0;
  k_topk_indices<<<static_cast<uint32_t>(rows), 1024, 0, stream>>>(
      reinterpret_cast<const float*>(score_f32), static_cast<long long>(ss), static_cast<int>(n),
      static_cast<int>(k), reinterpret_cast<const long long*>(vis_i64),
      reinterpret_cast<long long*>(out_i64));
  return static_cast<int>(cudaGetLastError());
}

int launch_iota_vis(uint64_t vis_i64, uint64_t out_i64, size_t nb, size_t rows, Stream stream) {
  if (rows == 0 || nb == 0) return 0;
  dim3 g(blk_cap(nb, 256), static_cast<uint32_t>(rows), 1);
  k_iota_vis<<<g, 256, 0, stream>>>(reinterpret_cast<const long long*>(vis_i64),
                                    reinterpret_cast<long long*>(out_i64), static_cast<int>(nb));
  return static_cast<int>(cudaGetLastError());
}

int launch_cand_fast(uint64_t score_f32, size_t ss, size_t nb, size_t bsize, uint64_t vis_i64,
                     uint64_t out_u8, size_t os, size_t rows, Stream stream) {
  if (rows == 0) return 0;
  dim3 g(blk_cap(nb, 256), static_cast<uint32_t>(rows), 1);
  k_cand_fast<<<g, 256, 0, stream>>>(
      reinterpret_cast<const float*>(score_f32), static_cast<long long>(ss), static_cast<int>(nb),
      static_cast<int>(bsize), reinterpret_cast<const long long*>(vis_i64),
      reinterpret_cast<uint8_t*>(out_u8), static_cast<long long>(os));
  return static_cast<int>(cudaGetLastError());
}

int launch_block_max(uint64_t score_f32, size_t ss, size_t width, size_t bsize, uint64_t vis_i64,
                     uint64_t out_f32, size_t os, size_t rows, Stream stream) {
  if (rows == 0) return 0;
  const size_t nb = (width + bsize - 1) / bsize;
  dim3 g(blk_cap(nb, 256), static_cast<uint32_t>(rows), 1);
  k_block_max<<<g, 256, 0, stream>>>(
      reinterpret_cast<const float*>(score_f32), static_cast<long long>(ss),
      static_cast<int>(width), static_cast<int>(bsize), reinterpret_cast<const long long*>(vis_i64),
      reinterpret_cast<float*>(out_f32), static_cast<long long>(os), static_cast<int>(nb));
  return static_cast<int>(cudaGetLastError());
}

int launch_pool_pick(uint64_t bmax_f32, size_t bs, size_t nb, uint64_t idx_i64, size_t k,
                     uint64_t mask_u8, size_t ms, uint64_t cblk_i32, size_t rows, Stream stream) {
  if (rows == 0) return 0;
  k_pool_pick<<<static_cast<uint32_t>(rows), 1024, 0, stream>>>(
      reinterpret_cast<const float*>(bmax_f32), static_cast<long long>(bs), static_cast<int>(nb),
      reinterpret_cast<const long long*>(idx_i64), static_cast<int>(k),
      reinterpret_cast<uint8_t*>(mask_u8), static_cast<long long>(ms),
      reinterpret_cast<int*>(cblk_i32));
  return static_cast<int>(cudaGetLastError());
}

int launch_apply_pool(uint64_t score_f32, size_t ss, size_t width, size_t bsize, uint64_t mask_u8,
                      size_t ms, size_t rows, Stream stream) {
  if (rows == 0) return 0;
  dim3 g(blk_cap(width, 256), static_cast<uint32_t>(rows), 1);
  k_apply_pool<<<g, 256, 0, stream>>>(
      reinterpret_cast<float*>(score_f32), static_cast<long long>(ss), static_cast<int>(width),
      static_cast<int>(bsize), reinterpret_cast<const uint8_t*>(mask_u8), static_cast<long long>(ms));
  return static_cast<int>(cudaGetLastError());
}

int launch_argmax_rows_f32(uint64_t logits_f32, size_t ld, size_t n, size_t rows, uint64_t out_u32,
                           Stream stream) {
  if (rows == 0 || n == 0) return 0;
  k_argmax_rows_f32<<<static_cast<uint32_t>(rows), 1024, 0, stream>>>(
      reinterpret_cast<const float*>(logits_f32), ld, static_cast<int>(n),
      reinterpret_cast<uint32_t*>(out_u32));
  return static_cast<int>(cudaGetLastError());
}

int launch_row_target_logprob_f32(uint64_t logits_f32, size_t ld, size_t vocab,
                                  const uint64_t targets_i32, uint64_t out_lp_f32, size_t rows,
                                  Stream stream) {
  if (rows == 0 || vocab == 0) return 0;
  k_row_target_logprob_f32<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      reinterpret_cast<const float*>(logits_f32), static_cast<uint64_t>(ld),
      static_cast<int>(vocab), reinterpret_cast<const int32_t*>(targets_i32),
      reinterpret_cast<float*>(out_lp_f32));
  return static_cast<int>(cudaGetLastError());
}

int launch_exact_rms_norm(uint64_t x_bf16, size_t ldx, uint64_t w_bf16, uint64_t out_bf16,
                          size_t ldo, size_t rows, size_t d, float eps, Stream stream) {
  if (rows == 0) return 0;
  const size_t lanes = rms_lanes(d, rows);
  const size_t h = std::max<size_t>(1, std::min<size_t>(512 / lanes, 64));
  const float factor = static_cast<float>(rows) / static_cast<float>(rows * d);
  const size_t smem = (lanes > 32) ? (lanes * h * 4) : 0;
  dim3 g(static_cast<uint32_t>((rows + h - 1) / h), 1, 1);
  dim3 b(static_cast<uint32_t>(lanes), static_cast<uint32_t>(h), 1);
  k_exact_rms_norm<<<g, b, smem, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<long long>(ldx),
      reinterpret_cast<const __nv_bfloat16*>(w_bf16), reinterpret_cast<__nv_bfloat16*>(out_bf16),
      static_cast<long long>(ldo), static_cast<int>(rows), static_cast<int>(d), factor, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_exact_compress2(uint64_t kv_f32, uint64_t score_f32, uint64_t out_bf16, size_t g,
                           size_t c, Stream stream) {
  if (g == 0) return 0;
  k_exact_compress2<<<std::min<uint32_t>(4096, blk_cap(g * c, 256)), 256, 0, stream>>>(
      reinterpret_cast<const float*>(kv_f32), reinterpret_cast<const float*>(score_f32),
      reinterpret_cast<__nv_bfloat16*>(out_bf16), static_cast<int>(g), static_cast<int>(c));
  return static_cast<int>(cudaGetLastError());
}

int launch_exact_rope(uint64_t x_bf16, size_t ldx, size_t off, uint64_t cos_f32, uint64_t sin_f32,
                      uint64_t pos_i64, size_t n, size_t half, bool inverse, Stream stream) {
  if (n == 0) return 0;
  k_exact_rope<<<std::min<uint32_t>(4096, blk_cap(n * half, 256)), 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(x_bf16), static_cast<long long>(ldx), static_cast<int>(off),
      reinterpret_cast<const float*>(cos_f32), reinterpret_cast<const float*>(sin_f32),
      reinterpret_cast<const long long*>(pos_i64), static_cast<int>(n), static_cast<int>(half),
      inverse ? 1 : 0);
  return static_cast<int>(cudaGetLastError());
}

int launch_exact_bf16_scale(uint64_t in_f32, uint64_t out_bf16, size_t count, float scale,
                            Stream stream) {
  if (count == 0) return 0;
  k_exact_bf16_scale<<<blk_cap(count, 256), 256, 0, stream>>>(
      reinterpret_cast<const float*>(in_f32), reinterpret_cast<__nv_bfloat16*>(out_bf16), count,
      scale);
  return static_cast<int>(cudaGetLastError());
}

int launch_exact_hc_mean4(uint64_t h_bf16, uint64_t out_bf16, size_t os, size_t rows, size_t d,
                          Stream stream) {
  if (rows == 0) return 0;
  k_exact_hc_mean4<<<std::min<uint32_t>(4096, blk_cap(rows * d, 256)), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(h_bf16), reinterpret_cast<__nv_bfloat16*>(out_bf16),
      static_cast<long long>(os), static_cast<int>(rows), static_cast<int>(d));
  return static_cast<int>(cudaGetLastError());
}

__global__ void __launch_bounds__(128)
    k_l2_prefetch(L2PrefetchArgs a, long long delay_ns, long long wave_ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const long long chunk = 8 << 10;
  if (delay_ns > 0) {
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (;;) {
      unsigned long long t;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      if (t - t0 >= static_cast<unsigned long long>(delay_ns)) break;
      __nanosleep(500);
    }
  }
  long long end[16];
  long long total = 0;
  for (int t = 0; t < a.n; ++t) {
    total += (static_cast<long long>((a.bytes[t] / 16) * 16) + chunk - 1) / chunk;
    end[t] = total;
  }
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  int r = 0;
  unsigned long long t0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  long long wave = 0;
  for (long long c = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       c - threadIdx.x < total; c += stride) {
    if (wave_ns > 0) {
      __syncthreads();
      if (threadIdx.x == 0) {
        for (;;) {
          unsigned long long t;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
          if (t - t0 >= static_cast<unsigned long long>(wave * wave_ns)) break;
          __nanosleep(256);
        }
      }
      __syncthreads();
      ++wave;
    }
    if (c >= total) continue;
    while (c >= end[r]) ++r;
    const long long off = (c - (r ? end[r - 1] : 0)) * chunk;
    const long long left = static_cast<long long>((a.bytes[r] / 16) * 16) - off;
    const unsigned size = static_cast<unsigned>(left < chunk ? left : chunk);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a.ptr[r] + off), "r"(size)
                 : "memory");
  }
#else
  (void)a;
  (void)delay_ns;
  (void)wave_ns;
#endif
}

int launch_l2_prefetch(const L2PrefetchArgs& args, Stream stream) {
  if (args.n <= 0) return 0;
  constexpr long long kDelayNs = 3000;
  constexpr long long kWaveNs = 4559;  // 128 * 8192 / 230 GB/s
  k_l2_prefetch<<<1, 128, 0, stream>>>(args, kDelayNs, kWaveNs);
  return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Multi-rank WORLD-agnostic TP=2/4/8 CUDA kernels (for native TP=4 support)
// ============================================================================

template <bool SumBf16>
__global__ void __launch_bounds__(256)
k_hc_post_sum_vec4(const std::conditional_t<SumBf16, uint2, float4>* __restrict__ G4,
                   const uint2* __restrict__ X4, uint2* __restrict__ XOUT4,
                   const float* __restrict__ POST, const float* __restrict__ COMB, int rows,
                   int d4) {
  const int r = static_cast<int>(blockIdx.y);
  const int j4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows || j4 >= d4) return;

  float gv[4];
  if constexpr (SumBf16) {
    const uint2 g = G4[static_cast<size_t>(r) * d4 + j4];
    gv[0] = __uint_as_float(g.x << 16);
    gv[1] = __uint_as_float(g.x & 0xFFFF0000u);
    gv[2] = __uint_as_float(g.y << 16);
    gv[3] = __uint_as_float(g.y & 0xFFFF0000u);
  } else {
    const float4 g = G4[static_cast<size_t>(r) * d4 + j4];
    gv[0] = g.x;
    gv[1] = g.y;
    gv[2] = g.z;
    gv[3] = g.w;
  }
  const size_t base_x = static_cast<size_t>(r) * 4 * d4 + j4;
  const uint2 u0 = X4[base_x + 0 * d4];
  const uint2 u1 = X4[base_x + 1 * d4];
  const uint2 u2 = X4[base_x + 2 * d4];
  const uint2 u3 = X4[base_x + 3 * d4];

  const float x0[4] = {__uint_as_float(u0.x << 16), __uint_as_float(u0.x & 0xFFFF0000u),
                       __uint_as_float(u0.y << 16), __uint_as_float(u0.y & 0xFFFF0000u)};
  const float x1[4] = {__uint_as_float(u1.x << 16), __uint_as_float(u1.x & 0xFFFF0000u),
                       __uint_as_float(u1.y << 16), __uint_as_float(u1.y & 0xFFFF0000u)};
  const float x2[4] = {__uint_as_float(u2.x << 16), __uint_as_float(u2.x & 0xFFFF0000u),
                       __uint_as_float(u2.y << 16), __uint_as_float(u2.y & 0xFFFF0000u)};
  const float x3[4] = {__uint_as_float(u3.x << 16), __uint_as_float(u3.x & 0xFFFF0000u),
                       __uint_as_float(u3.y << 16), __uint_as_float(u3.y & 0xFFFF0000u)};

  const float* p = POST + static_cast<size_t>(r) * 4;
  const float* c = COMB + static_cast<size_t>(r) * 16;
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    const float po = p[o];
    const float c0 = c[0 * 4 + o], c1 = c[1 * 4 + o], c2 = c[2 * 4 + o], c3 = c[3 * 4 + o];
    float y[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      y[k] = po * gv[k] + c0 * x0[k] + c1 * x1[k] + c2 * x2[k] + c3 * x3[k];
    }
    const __nv_bfloat162_raw a = __nv_bfloat162_raw(__floats2bfloat162_rn(y[0], y[1]));
    const __nv_bfloat162_raw b = __nv_bfloat162_raw(__floats2bfloat162_rn(y[2], y[3]));
    XOUT4[base_x + o * d4] =
        make_uint2(static_cast<uint32_t>(a.x) | (static_cast<uint32_t>(a.y) << 16),
                   static_cast<uint32_t>(b.x) | (static_cast<uint32_t>(b.y) << 16));
  }
}

__global__ void __launch_bounds__(256)
k_hc_post_bf16_scalar(const __nv_bfloat16* __restrict__ G, const __nv_bfloat16* __restrict__ X,
                      __nv_bfloat16* __restrict__ XOUT, const float* __restrict__ POST,
                      const float* __restrict__ COMB, int rows, int d) {
  const int r = static_cast<int>(blockIdx.y);
  const int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows || j >= d) return;

  const float sum_g = __bfloat162float(G[static_cast<size_t>(r) * d + j]);
  const size_t base_x = static_cast<size_t>(r) * 4 * d + j;
  const float x0 = __bfloat162float(X[base_x + 0 * d]);
  const float x1 = __bfloat162float(X[base_x + 1 * d]);
  const float x2 = __bfloat162float(X[base_x + 2 * d]);
  const float x3 = __bfloat162float(X[base_x + 3 * d]);

  const float* p = POST + static_cast<size_t>(r) * 4;
  const float* c = COMB + static_cast<size_t>(r) * 16;
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    const float y = p[o] * sum_g + c[0 * 4 + o] * x0 + c[1 * 4 + o] * x1 + c[2 * 4 + o] * x2 +
                    c[3 * 4 + o] * x3;
    XOUT[base_x + o * d] = __float2bfloat16_rn(y);
  }
}

__global__ void __launch_bounds__(256)
k_hc_post_world(const float* __restrict__ G, size_t rs, const __nv_bfloat16* __restrict__ X,
                __nv_bfloat16* __restrict__ XOUT, const float* __restrict__ POST,
                const float* __restrict__ COMB, int world, int rows, int d) {
  const int r = static_cast<int>(blockIdx.y);
  const int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows || j >= d) return;

  float sum_g = 0.0f;
  const size_t base_g = static_cast<size_t>(r) * d + j;
  for (int w = 0; w < world; ++w) {
    sum_g += G[static_cast<size_t>(w) * rs + base_g];
  }

  const size_t base_x = static_cast<size_t>(r) * 4 * d + j;
  const float x0 = __bfloat162float(X[base_x + 0 * d]);
  const float x1 = __bfloat162float(X[base_x + 1 * d]);
  const float x2 = __bfloat162float(X[base_x + 2 * d]);
  const float x3 = __bfloat162float(X[base_x + 3 * d]);

  const float* p = POST + static_cast<size_t>(r) * 4;
  const float* c = COMB + static_cast<size_t>(r) * 16;  // [hc_in, hc_out]
  // Exact match to model.py: y[hc_out] = post[hc_out]*sum_g + sum_{hc_in} comb[hc_in, hc_out]*x[hc_in]
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    const float y = p[o] * sum_g + c[0 * 4 + o] * x0 + c[1 * 4 + o] * x1 + c[2 * 4 + o] * x2 +
                    c[3 * 4 + o] * x3;
    XOUT[base_x + o * d] = __float2bfloat16_rn(y);
  }
}

int launch_hc_post_world(uint64_t gathered_f32, uint64_t h_bf16, uint64_t post_f32,
                         uint64_t comb_f32, uint64_t out_bf16, size_t world, size_t rows,
                         size_t d, Stream stream) {
  if (world == 1 && (d & 3u) == 0 && (gathered_f32 & 15u) == 0 && (h_bf16 & 7u) == 0 &&
      (out_bf16 & 7u) == 0) {
    const int d4 = static_cast<int>(d / 4);
    dim3 grid(static_cast<uint32_t>((d4 + 255) / 256), static_cast<uint32_t>(rows));
    k_hc_post_sum_vec4<false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(gathered_f32), reinterpret_cast<const uint2*>(h_bf16),
        reinterpret_cast<uint2*>(out_bf16), reinterpret_cast<const float*>(post_f32),
        reinterpret_cast<const float*>(comb_f32), static_cast<int>(rows), d4);
    return static_cast<int>(cudaGetLastError());
  }
  dim3 grid(static_cast<uint32_t>((d + 255) / 256), static_cast<uint32_t>(rows));
  k_hc_post_world<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const float*>(gathered_f32), rows * d,
      reinterpret_cast<const __nv_bfloat16*>(h_bf16),
      reinterpret_cast<__nv_bfloat16*>(out_bf16), reinterpret_cast<const float*>(post_f32),
      reinterpret_cast<const float*>(comb_f32), static_cast<int>(world), static_cast<int>(rows),
      static_cast<int>(d));
  return static_cast<int>(cudaGetLastError());
}

int launch_hc_post_bf16(uint64_t summed_bf16, uint64_t h_bf16, uint64_t post_f32,
                        uint64_t comb_f32, uint64_t out_bf16, size_t rows, size_t d,
                        Stream stream) {
  if (rows == 0 || d == 0) return 0;
  if ((d & 3u) == 0 && (summed_bf16 & 7u) == 0 && (h_bf16 & 7u) == 0 && (out_bf16 & 7u) == 0) {
    const int d4 = static_cast<int>(d / 4);
    dim3 grid(static_cast<uint32_t>((d4 + 255) / 256), static_cast<uint32_t>(rows));
    k_hc_post_sum_vec4<true><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(summed_bf16), reinterpret_cast<const uint2*>(h_bf16),
        reinterpret_cast<uint2*>(out_bf16), reinterpret_cast<const float*>(post_f32),
        reinterpret_cast<const float*>(comb_f32), static_cast<int>(rows), d4);
    return static_cast<int>(cudaGetLastError());
  }
  dim3 grid(static_cast<uint32_t>((d + 255) / 256), static_cast<uint32_t>(rows));
  k_hc_post_bf16_scalar<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(summed_bf16),
      reinterpret_cast<const __nv_bfloat16*>(h_bf16),
      reinterpret_cast<__nv_bfloat16*>(out_bf16), reinterpret_cast<const float*>(post_f32),
      reinterpret_cast<const float*>(comb_f32), static_cast<int>(rows), static_cast<int>(d));
  return static_cast<int>(cudaGetLastError());
}

__global__ void __launch_bounds__(256)
k_hc_post_sum_sq_vec4(const float4* __restrict__ G4, const uint2* __restrict__ X4,
                      uint2* __restrict__ XOUT4, const float* __restrict__ POST,
                      const float* __restrict__ COMB, float* __restrict__ PART,
                      int rows, int d4) {
  const int r = static_cast<int>(blockIdx.y);
  const int j4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  float sq = 0.0f;
  if (r < rows && j4 < d4) {
    const float4 g = G4[static_cast<size_t>(r) * d4 + j4];
    const size_t base_x = static_cast<size_t>(r) * 4 * d4 + j4;
    const uint2 u0 = X4[base_x + 0 * d4];
    const uint2 u1 = X4[base_x + 1 * d4];
    const uint2 u2 = X4[base_x + 2 * d4];
    const uint2 u3 = X4[base_x + 3 * d4];

    const float x0[4] = {__uint_as_float(u0.x << 16), __uint_as_float(u0.x & 0xFFFF0000u),
                         __uint_as_float(u0.y << 16), __uint_as_float(u0.y & 0xFFFF0000u)};
    const float x1[4] = {__uint_as_float(u1.x << 16), __uint_as_float(u1.x & 0xFFFF0000u),
                         __uint_as_float(u1.y << 16), __uint_as_float(u1.y & 0xFFFF0000u)};
    const float x2[4] = {__uint_as_float(u2.x << 16), __uint_as_float(u2.x & 0xFFFF0000u),
                         __uint_as_float(u2.y << 16), __uint_as_float(u2.y & 0xFFFF0000u)};
    const float x3[4] = {__uint_as_float(u3.x << 16), __uint_as_float(u3.x & 0xFFFF0000u),
                         __uint_as_float(u3.y << 16), __uint_as_float(u3.y & 0xFFFF0000u)};
    const float gv[4] = {g.x, g.y, g.z, g.w};

    const float* p = POST + static_cast<size_t>(r) * 4;
    const float* c = COMB + static_cast<size_t>(r) * 16;
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      const float po = p[o];
      const float c0 = c[0 * 4 + o], c1 = c[1 * 4 + o], c2 = c[2 * 4 + o], c3 = c[3 * 4 + o];
      float y[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        y[k] = po * gv[k] + c0 * x0[k] + c1 * x1[k] + c2 * x2[k] + c3 * x3[k];
      }
      const __nv_bfloat162_raw a = __nv_bfloat162_raw(__floats2bfloat162_rn(y[0], y[1]));
      const __nv_bfloat162_raw b = __nv_bfloat162_raw(__floats2bfloat162_rn(y[2], y[3]));
      const uint2 out_u =
          make_uint2(static_cast<uint32_t>(a.x) | (static_cast<uint32_t>(a.y) << 16),
                     static_cast<uint32_t>(b.x) | (static_cast<uint32_t>(b.y) << 16));
      XOUT4[base_x + o * d4] = out_u;
      const float b0 = __uint_as_float(out_u.x << 16);
      const float b1 = __uint_as_float(out_u.x & 0xFFFF0000u);
      const float b2 = __uint_as_float(out_u.y << 16);
      const float b3 = __uint_as_float(out_u.y & 0xFFFF0000u);
      sq = fmaf(b0, b0, sq);
      sq = fmaf(b1, b1, sq);
      sq = fmaf(b2, b2, sq);
      sq = fmaf(b3, b3, sq);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  if ((threadIdx.x & 31) == 0 && r < rows) {
    atomicAdd(&PART[static_cast<size_t>(r) * 1280 + 24], sq);
  }
}

__global__ void __launch_bounds__(256)
k_row_sum_sq_bf16_vec4(const uint2* __restrict__ X4, float* __restrict__ PART,
                       int rows, int wide4) {
  const int r = static_cast<int>(blockIdx.y);
  const int j4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  float sq = 0.0f;
  if (r < rows && j4 < wide4) {
    const uint2 u = X4[static_cast<size_t>(r) * wide4 + j4];
    const float b0 = __uint_as_float(u.x << 16);
    const float b1 = __uint_as_float(u.x & 0xFFFF0000u);
    const float b2 = __uint_as_float(u.y << 16);
    const float b3 = __uint_as_float(u.y & 0xFFFF0000u);
    sq = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, b3 * b3)));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  if ((threadIdx.x & 31) == 0 && r < rows) {
    atomicAdd(&PART[static_cast<size_t>(r) * 1280 + 24], sq);
  }
}

int launch_hc_post_sum_sq(uint64_t summed_f32, uint64_t h_bf16, uint64_t post_f32,
                          uint64_t comb_f32, uint64_t out_bf16, uint64_t part_f32, size_t rows,
                          size_t d, Stream stream) {
  const int d4 = static_cast<int>(d / 4);
  dim3 grid(static_cast<uint32_t>((d4 + 255) / 256), static_cast<uint32_t>(rows));
  k_hc_post_sum_sq_vec4<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const float4*>(summed_f32), reinterpret_cast<const uint2*>(h_bf16),
      reinterpret_cast<uint2*>(out_bf16), reinterpret_cast<const float*>(post_f32),
      reinterpret_cast<const float*>(comb_f32), reinterpret_cast<float*>(part_f32),
      static_cast<int>(rows), d4);
  return static_cast<int>(cudaGetLastError());
}

int launch_row_sum_sq_bf16(uint64_t h_bf16, uint64_t part_f32, size_t rows, size_t wide,
                           Stream stream) {
  const int wide4 = static_cast<int>(wide / 4);
  dim3 grid(static_cast<uint32_t>((wide4 + 255) / 256), static_cast<uint32_t>(rows));
  k_row_sum_sq_bf16_vec4<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint2*>(h_bf16), reinterpret_cast<float*>(part_f32),
      static_cast<int>(rows), wide4);
  return static_cast<int>(cudaGetLastError());
}

__global__ void __launch_bounds__(256)
k_zero_part_sq(float* __restrict__ PART, int rows) {
  const int r = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r < rows) PART[static_cast<size_t>(r) * 1280 + 24] = 0.0f;
}

int launch_zero_part_sq(uint64_t part_f32, size_t rows, Stream stream) {
  if (rows == 0) return 0;
  k_zero_part_sq<<<static_cast<uint32_t>((rows + 255) / 256), 256, 0, stream>>>(
      reinterpret_cast<float*>(part_f32), static_cast<int>(rows));
  return static_cast<int>(cudaGetLastError());
}

__global__ void __launch_bounds__(256)
k_sum_world_bf16(const float* __restrict__ G, __nv_bfloat16* __restrict__ out, uint64_t count,
                 int world) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
    float s = 0.0f;
    for (int w = 0; w < world; ++w) s += G[static_cast<uint64_t>(w) * count + i];
    out[i] = __float2bfloat16_rn(s);
  }
}

int launch_sum_world_bf16(uint64_t gathered_f32, uint64_t out_bf16, size_t count, size_t world,
                          Stream stream) {
  k_sum_world_bf16<<<blk_cap(count, 256), 256, 0, stream>>>(
      reinterpret_cast<const float*>(gathered_f32), reinterpret_cast<__nv_bfloat16*>(out_bf16),
      static_cast<uint64_t>(count), static_cast<int>(world));
  return static_cast<int>(cudaGetLastError());
}

// Each rank w sends [n_rows, 4] floats (value, float(token_id), pad, pad) in gathered_f32.
__global__ void k_pick_world(const float* __restrict__ G, int n_rows, int world,
                             int64_t* __restrict__ out, int o_stride) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= n_rows || threadIdx.x != 0) return;
  float best_v = -1e38f;
  int32_t best_id = 0;
  for (int w = 0; w < world; ++w) {
    const int off = (w * n_rows + r) * 4;
    const float v = G[off];
    const int32_t id = static_cast<int32_t>(G[off + 1]);
    if (w == 0 || v > best_v || (v == best_v && id < best_id)) {
      best_v = v;
      best_id = id;
    }
  }
  out[static_cast<size_t>(r) * o_stride] = static_cast<int64_t>(best_id);
}

int launch_pick_world(uint64_t gathered_f32, size_t n_rows, size_t world, uint64_t out_i64,
                      size_t o_stride, Stream stream) {
  k_pick_world<<<static_cast<uint32_t>(n_rows), 1, 0, stream>>>(
      reinterpret_cast<const float*>(gathered_f32), static_cast<int>(n_rows),
      static_cast<int>(world), reinterpret_cast<int64_t*>(out_i64), static_cast<int>(o_stride));
  return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Single-pass Fused HC Prefill (Tensor Core m16n8k16 + Sinkhorn-Knopp)
// ============================================================================

namespace {

__device__ __forceinline__ uint32_t hc_pack_bf16x2(float a, float b) {
  const __nv_bfloat162_raw r = __nv_bfloat162_raw(__floats2bfloat162_rn(a, b));
  return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

__device__ __forceinline__ float hc_bf16_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float hc_bf16_hi(uint32_t u) {
  return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float hc_sq_u4(uint4 u) {
  const float f0 = hc_bf16_lo(u.x), f1 = hc_bf16_hi(u.x);
  const float f2 = hc_bf16_lo(u.y), f3 = hc_bf16_hi(u.y);
  const float f4 = hc_bf16_lo(u.z), f5 = hc_bf16_hi(u.z);
  const float f6 = hc_bf16_lo(u.w), f7 = hc_bf16_hi(u.w);
  float s0 = fmaf(f0, f0, f1 * f1);
  float s1 = fmaf(f2, f2, f3 * f3);
  float s2 = fmaf(f4, f4, f5 * f5);
  float s3 = fmaf(f6, f6, f7 * f7);
  return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ void hc_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Compute 1 output stream o from u0..u3 + g_lo/g_hi in BF16x8 (uint4).
__device__ __forceinline__ uint4 hc_compute_stream_u4(
    uint4 u0, uint4 u1, uint4 u2, uint4 u3, float4 g_lo, float4 g_hi,
    float po, float m0, float m1, float m2, float m3) {
  const uint32_t px = hc_pack_bf16x2(
      po * g_lo.x + m0 * hc_bf16_lo(u0.x) + m1 * hc_bf16_lo(u1.x) +
          m2 * hc_bf16_lo(u2.x) + m3 * hc_bf16_lo(u3.x),
      po * g_lo.y + m0 * hc_bf16_hi(u0.x) + m1 * hc_bf16_hi(u1.x) +
          m2 * hc_bf16_hi(u2.x) + m3 * hc_bf16_hi(u3.x));
  const uint32_t py = hc_pack_bf16x2(
      po * g_lo.z + m0 * hc_bf16_lo(u0.y) + m1 * hc_bf16_lo(u1.y) +
          m2 * hc_bf16_lo(u2.y) + m3 * hc_bf16_lo(u3.y),
      po * g_lo.w + m0 * hc_bf16_hi(u0.y) + m1 * hc_bf16_hi(u1.y) +
          m2 * hc_bf16_hi(u2.y) + m3 * hc_bf16_hi(u3.y));
  const uint32_t pz = hc_pack_bf16x2(
      po * g_hi.x + m0 * hc_bf16_lo(u0.z) + m1 * hc_bf16_lo(u1.z) +
          m2 * hc_bf16_lo(u2.z) + m3 * hc_bf16_lo(u3.z),
      po * g_hi.y + m0 * hc_bf16_hi(u0.z) + m1 * hc_bf16_hi(u1.z) +
          m2 * hc_bf16_hi(u2.z) + m3 * hc_bf16_hi(u3.z));
  const uint32_t pw = hc_pack_bf16x2(
      po * g_hi.z + m0 * hc_bf16_lo(u0.w) + m1 * hc_bf16_lo(u1.w) +
          m2 * hc_bf16_lo(u2.w) + m3 * hc_bf16_lo(u3.w),
      po * g_hi.w + m0 * hc_bf16_hi(u0.w) + m1 * hc_bf16_hi(u1.w) +
          m2 * hc_bf16_hi(u2.w) + m3 * hc_bf16_hi(u3.w));
  return make_uint4(px, py, pz, pw);
}

__device__ __forceinline__ uint4 hc_apply_rmsnorm_u4(uint4 y_u4, uint4 nw_u4, float rinv) {
  const float x0 = hc_bf16_lo(y_u4.x) * rinv;
  const float x1 = hc_bf16_hi(y_u4.x) * rinv;
  const float x2 = hc_bf16_lo(y_u4.y) * rinv;
  const float x3 = hc_bf16_hi(y_u4.y) * rinv;
  const float x4 = hc_bf16_lo(y_u4.z) * rinv;
  const float x5 = hc_bf16_hi(y_u4.z) * rinv;
  const float x6 = hc_bf16_lo(y_u4.w) * rinv;
  const float x7 = hc_bf16_hi(y_u4.w) * rinv;
  return make_uint4(
      hc_pack_bf16x2(x0 * hc_bf16_lo(nw_u4.x), x1 * hc_bf16_hi(nw_u4.x)),
      hc_pack_bf16x2(x2 * hc_bf16_lo(nw_u4.y), x3 * hc_bf16_hi(nw_u4.y)),
      hc_pack_bf16x2(x4 * hc_bf16_lo(nw_u4.z), x5 * hc_bf16_hi(nw_u4.z)),
      hc_pack_bf16x2(x6 * hc_bf16_lo(nw_u4.w), x7 * hc_bf16_hi(nw_u4.w)));
}

// Kernel 1 (fast coalesced Tensor Core path):
// 8 rows/CTA, 512 threads (16 warps, 2 warps/row = 512B full-warp contiguous DRAM bursts),
// __ldcs/__stcs streaming hints to keep W_hc_bf16 (983 KB) 100% L2-resident,
// dynamic SMEM = s_y[8][d8] (80 KB for D=5120) + s_h[2][8][64] (16 KB) = 96 KB,
// zero register spills (STACK:0 LOCAL:0).
template <bool HasPosted, bool PostedBf16>
__global__ void __launch_bounds__(512, 1)
k_hc_fused_pre_tc_b8(const uint4* __restrict__ h_in8, uint4* __restrict__ h_out8,
                     const void* __restrict__ posted_ptr, const uint4* __restrict__ w_hc8,
                     const float* __restrict__ pre_in, const float* __restrict__ post_in,
                     const float* __restrict__ comb_in, const uint4* __restrict__ norm_w8,
                     uint4* __restrict__ x_out8, float* __restrict__ proj_sq,
                     size_t rows, size_t d, float eps) {
  extern __shared__ uint4 dyn[];
  const size_t d8 = d >> 3;
  const size_t wide8 = d8 * 4;
  uint4* s_y = dyn;                // 8 * d8 uint4s (80 KB for D=5120)
  uint4* s_h = dyn + 8 * d8;       // 2 * 8 * 64 uint4s = 16 KB (reused for proj24 reduction)
  __shared__ float s_xsq[8][2];
  __shared__ float s_ssq[8][2];
  __shared__ float s_rinv[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;       // 0..15
  const int lane = tid & 31;       // 0..31
  const int gid = lane >> 2;       // 0..7
  const int t4 = lane & 3;         // 0..3
  const int my_rl = warp >> 1;     // 0..7 (row within CTA for load/store phase)
  const int my_sub = warp & 1;     // 0..1 (half of 64-uint4 tile)
  const size_t base_row = static_cast<size_t>(blockIdx.x) * 8;
  const size_t my_row = base_row + static_cast<size_t>(my_rl);
  const bool my_valid = (my_row < rows);

  float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
  float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
  float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
  float sum_sq = 0.0f, x_sq = 0.0f;

  const int n_steps = static_cast<int>((d8 + 63) / 64);
  for (int s = 0; s < n_steps; ++s) {
    const size_t col8 = static_cast<size_t>(s) * 64 + static_cast<size_t>(my_sub) * 32 +
                        static_cast<size_t>(lane);
    const bool vc = (col8 < d8);
    const size_t bx = my_row * 4 * d8 + col8;

    float4 g_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g_hi = g_lo;
    uint4 u0 = make_uint4(0, 0, 0, 0), u1 = u0, u2 = u0, u3 = u0;
    if constexpr (HasPosted) {
      if (my_valid && vc) {
        if constexpr (PostedBf16) {
          const uint4 g8 = __ldcs(&static_cast<const uint4*>(posted_ptr)[my_row * d8 + col8]);
          g_lo = make_float4(hc_bf16_lo(g8.x), hc_bf16_hi(g8.x), hc_bf16_lo(g8.y),
                             hc_bf16_hi(g8.y));
          g_hi = make_float4(hc_bf16_lo(g8.z), hc_bf16_hi(g8.z), hc_bf16_lo(g8.w),
                             hc_bf16_hi(g8.w));
        } else {
          const auto* posted4 = static_cast<const float4*>(posted_ptr);
          g_lo = __ldcs(&posted4[my_row * (d8 * 2) + col8 * 2]);
          g_hi = __ldcs(&posted4[my_row * (d8 * 2) + col8 * 2 + 1]);
        }
        u0 = __ldcs(&h_in8[bx + 0 * d8]);
        u1 = __ldcs(&h_in8[bx + 1 * d8]);
        u2 = __ldcs(&h_in8[bx + 2 * d8]);
        u3 = __ldcs(&h_in8[bx + 3 * d8]);
      }
    }

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;

    // Streams o = 0, 1
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      uint4 hn = make_uint4(0, 0, 0, 0);
      if (my_valid && vc) {
        if constexpr (HasPosted) {
          hn = hc_compute_stream_u4(
              u0, u1, u2, u3, g_lo, g_hi, __ldg(&post_in[my_row * 4 + o]),
              __ldg(&comb_in[my_row * 16 + 0 * 4 + o]), __ldg(&comb_in[my_row * 16 + 1 * 4 + o]),
              __ldg(&comb_in[my_row * 16 + 2 * 4 + o]), __ldg(&comb_in[my_row * 16 + 3 * 4 + o]));
          __stcs(&h_out8[bx + static_cast<size_t>(o) * d8], hn);
        } else {
          hn = __ldcs(&h_in8[bx + static_cast<size_t>(o) * d8]);
        }
        sum_sq += hc_sq_u4(hn);
        const float pr = __ldg(&pre_in[my_row * 4 + o]);
        y0 = fmaf(pr, hc_bf16_lo(hn.x), y0);
        y1 = fmaf(pr, hc_bf16_hi(hn.x), y1);
        y2 = fmaf(pr, hc_bf16_lo(hn.y), y2);
        y3 = fmaf(pr, hc_bf16_hi(hn.y), y3);
        y4 = fmaf(pr, hc_bf16_lo(hn.z), y4);
        y5 = fmaf(pr, hc_bf16_hi(hn.z), y5);
        y6 = fmaf(pr, hc_bf16_lo(hn.w), y6);
        y7 = fmaf(pr, hc_bf16_hi(hn.w), y7);
      }
      s_h[(o * 8 + my_rl) * 64 + my_sub * 32 + lane] = hn;
    }
    __syncthreads();

    const size_t w_col8 = static_cast<size_t>(s) * 64 + static_cast<size_t>(warp) * 4 +
                          static_cast<size_t>(t4);
    if (w_col8 < d8) {
#pragma unroll
      for (int o = 0; o < 2; ++o) {
        const uint4 a = s_h[(o * 8 + gid) * 64 + warp * 4 + t4];
        const size_t w_off = static_cast<size_t>(o) * d8 + w_col8;
        const uint4 w0 = __ldg(&w_hc8[static_cast<size_t>(0 + gid) * wide8 + w_off]);
        hc_mma_m16n8k16_bf16(c00, c01, c02, c03, a.x, 0u, a.y, 0u, w0.x, w0.y);
        hc_mma_m16n8k16_bf16(c00, c01, c02, c03, a.z, 0u, a.w, 0u, w0.z, w0.w);
        const uint4 w1 = __ldg(&w_hc8[static_cast<size_t>(8 + gid) * wide8 + w_off]);
        hc_mma_m16n8k16_bf16(c10, c11, c12, c13, a.x, 0u, a.y, 0u, w1.x, w1.y);
        hc_mma_m16n8k16_bf16(c10, c11, c12, c13, a.z, 0u, a.w, 0u, w1.z, w1.w);
        const uint4 w2 = __ldg(&w_hc8[static_cast<size_t>(16 + gid) * wide8 + w_off]);
        hc_mma_m16n8k16_bf16(c20, c21, c22, c23, a.x, 0u, a.y, 0u, w2.x, w2.y);
        hc_mma_m16n8k16_bf16(c20, c21, c22, c23, a.z, 0u, a.w, 0u, w2.z, w2.w);
      }
    }
    __syncthreads();

    // Streams o = 2, 3
#pragma unroll
    for (int o = 2; o < 4; ++o) {
      uint4 hn = make_uint4(0, 0, 0, 0);
      if (my_valid && vc) {
        if constexpr (HasPosted) {
          hn = hc_compute_stream_u4(
              u0, u1, u2, u3, g_lo, g_hi, __ldg(&post_in[my_row * 4 + o]),
              __ldg(&comb_in[my_row * 16 + 0 * 4 + o]), __ldg(&comb_in[my_row * 16 + 1 * 4 + o]),
              __ldg(&comb_in[my_row * 16 + 2 * 4 + o]), __ldg(&comb_in[my_row * 16 + 3 * 4 + o]));
          __stcs(&h_out8[bx + static_cast<size_t>(o) * d8], hn);
        } else {
          hn = __ldcs(&h_in8[bx + static_cast<size_t>(o) * d8]);
        }
        sum_sq += hc_sq_u4(hn);
        const float pr = __ldg(&pre_in[my_row * 4 + o]);
        y0 = fmaf(pr, hc_bf16_lo(hn.x), y0);
        y1 = fmaf(pr, hc_bf16_hi(hn.x), y1);
        y2 = fmaf(pr, hc_bf16_lo(hn.y), y2);
        y3 = fmaf(pr, hc_bf16_hi(hn.y), y3);
        y4 = fmaf(pr, hc_bf16_lo(hn.z), y4);
        y5 = fmaf(pr, hc_bf16_hi(hn.z), y5);
        y6 = fmaf(pr, hc_bf16_lo(hn.w), y6);
        y7 = fmaf(pr, hc_bf16_hi(hn.w), y7);
      }
      s_h[((o - 2) * 8 + my_rl) * 64 + my_sub * 32 + lane] = hn;
    }
    if (my_valid && vc) {
      const uint4 y_u4 = make_uint4(hc_pack_bf16x2(y0, y1), hc_pack_bf16x2(y2, y3),
                                    hc_pack_bf16x2(y4, y5), hc_pack_bf16x2(y6, y7));
      x_sq += hc_sq_u4(y_u4);
      s_y[static_cast<size_t>(my_rl) * d8 + col8] = y_u4;
    }
    __syncthreads();

    if (w_col8 < d8) {
#pragma unroll
      for (int o = 2; o < 4; ++o) {
        const uint4 a = s_h[((o - 2) * 8 + gid) * 64 + warp * 4 + t4];
        const size_t w_off = static_cast<size_t>(o) * d8 + w_col8;
        const uint4 w0 = __ldg(&w_hc8[static_cast<size_t>(0 + gid) * wide8 + w_off]);
        hc_mma_m16n8k16_bf16(c00, c01, c02, c03, a.x, 0u, a.y, 0u, w0.x, w0.y);
        hc_mma_m16n8k16_bf16(c00, c01, c02, c03, a.z, 0u, a.w, 0u, w0.z, w0.w);
        const uint4 w1 = __ldg(&w_hc8[static_cast<size_t>(8 + gid) * wide8 + w_off]);
        hc_mma_m16n8k16_bf16(c10, c11, c12, c13, a.x, 0u, a.y, 0u, w1.x, w1.y);
        hc_mma_m16n8k16_bf16(c10, c11, c12, c13, a.z, 0u, a.w, 0u, w1.z, w1.w);
        const uint4 w2 = __ldg(&w_hc8[static_cast<size_t>(16 + gid) * wide8 + w_off]);
        hc_mma_m16n8k16_bf16(c20, c21, c22, c23, a.x, 0u, a.y, 0u, w2.x, w2.y);
        hc_mma_m16n8k16_bf16(c20, c21, c22, c23, a.z, 0u, a.w, 0u, w2.z, w2.w);
      }
    }
    __syncthreads();
  }

  // Phase 2: Reduce x_sq & sum_sq per warp, and stage proj24 partials in s_h (12.2 KB <= 16 KB).
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    x_sq += __shfl_xor_sync(0xFFFFFFFFu, x_sq, off);
    sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
  }
  if (lane == 0) {
    s_xsq[my_rl][my_sub] = x_sq;
    s_ssq[my_rl][my_sub] = sum_sq;
  }
  float* s_red = reinterpret_cast<float*>(s_h);
  const int b0 = (warp * 8 + gid) * 24;
  s_red[b0 + 0 + 2 * t4] = c00;
  s_red[b0 + 0 + 2 * t4 + 1] = c01;
  s_red[b0 + 8 + 2 * t4] = c10;
  s_red[b0 + 8 + 2 * t4 + 1] = c11;
  s_red[b0 + 16 + 2 * t4] = c20;
  s_red[b0 + 16 + 2 * t4 + 1] = c21;
  __syncthreads();

  if (tid < 8) {
    s_rinv[tid] = rsqrtf((s_xsq[tid][0] + s_xsq[tid][1]) * (1.0f / static_cast<float>(d)) + eps);
    const size_t r = base_row + static_cast<size_t>(tid);
    if (r < rows) proj_sq[r * 32 + 24] = s_ssq[tid][0] + s_ssq[tid][1];
  }
  if (tid < 192) {
    const int rl = tid / 24;
    const int cl = tid - rl * 24;
    const size_t r = base_row + static_cast<size_t>(rl);
    if (r < rows) {
      float acc = 0.0f;
#pragma unroll
      for (int w = 0; w < 16; ++w) acc += s_red[(w * 8 + rl) * 24 + cl];
      proj_sq[r * 32 + cl] = acc;
    }
  }
  __syncthreads();

  // Phase 3: Write RMSNorm(y, norm_w, eps) -> x_out with full-warp 512B coalesced streaming stores.
  if (my_valid) {
    const float rinv = s_rinv[my_rl];
    for (int s = 0; s < n_steps; ++s) {
      const size_t col8 = static_cast<size_t>(s) * 64 + static_cast<size_t>(my_sub) * 32 +
                          static_cast<size_t>(lane);
      if (col8 < d8) {
        const uint4 nw = __ldg(&norm_w8[col8]);
        const uint4 y_u4 = s_y[static_cast<size_t>(my_rl) * d8 + col8];
        __stcs(&x_out8[my_row * d8 + col8], hc_apply_rmsnorm_u4(y_u4, nw, rinv));
      }
    }
  }
}

// Generic fallback Kernel 1 for arbitrary D (1 row per CTA, 256 threads).
template <bool HasPosted, bool PostedBf16>
__global__ void __launch_bounds__(256)
k_hc_fused_pre_generic(const __nv_bfloat16* __restrict__ h_in, __nv_bfloat16* __restrict__ h_out,
                       const void* __restrict__ posted_ptr, const __nv_bfloat16* __restrict__ w_hc,
                       const float* __restrict__ pre_in, const float* __restrict__ post_in,
                       const float* __restrict__ comb_in, const __nv_bfloat16* __restrict__ norm_w,
                       __nv_bfloat16* __restrict__ x_out, float* __restrict__ proj_sq,
                       size_t rows, size_t d, float eps) {
  __shared__ float s_red[8][26];
  const size_t r = static_cast<size_t>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t wide = 4 * d;

  const float pr[4] = {pre_in[r * 4 + 0], pre_in[r * 4 + 1], pre_in[r * 4 + 2], pre_in[r * 4 + 3]};
  float po[4] = {}, cm[16] = {};
  if constexpr (HasPosted) {
    for (int k = 0; k < 4; ++k) po[k] = post_in[r * 4 + k];
    for (int k = 0; k < 16; ++k) cm[k] = comb_in[r * 16 + k];
  }

  float p_acc[24] = {};
  float sum_sq = 0.0f;
  float x_sq = 0.0f;

  for (size_t j = static_cast<size_t>(tid); j < d; j += 256) {
    const size_t base_x = r * wide + j;
    float hv[4];
    if constexpr (HasPosted) {
      const float gv =
          PostedBf16
              ? __bfloat162float(static_cast<const __nv_bfloat16*>(posted_ptr)[r * d + j])
              : static_cast<const float*>(posted_ptr)[r * d + j];
      const float x0 = __bfloat162float(h_in[base_x + 0 * d]);
      const float x1 = __bfloat162float(h_in[base_x + 1 * d]);
      const float x2 = __bfloat162float(h_in[base_x + 2 * d]);
      const float x3 = __bfloat162float(h_in[base_x + 3 * d]);
#pragma unroll
      for (int o = 0; o < 4; ++o) {
        const float y = po[o] * gv + cm[0 * 4 + o] * x0 + cm[1 * 4 + o] * x1 +
                        cm[2 * 4 + o] * x2 + cm[3 * 4 + o] * x3;
        const __nv_bfloat16 hb = __float2bfloat16_rn(y);
        h_out[base_x + o * d] = hb;
        hv[o] = __bfloat162float(hb);
      }
    } else {
#pragma unroll
      for (int o = 0; o < 4; ++o) hv[o] = __bfloat162float(h_in[base_x + o * d]);
    }
    float y_sum = 0.0f;
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      sum_sq = fmaf(hv[o], hv[o], sum_sq);
      y_sum = fmaf(pr[o], hv[o], y_sum);
      const size_t w_col = static_cast<size_t>(o) * d + j;
      for (int p = 0; p < 24; ++p) {
        p_acc[p] = fmaf(hv[o], __bfloat162float(__ldg(&w_hc[static_cast<size_t>(p) * wide + w_col])),
                        p_acc[p]);
      }
    }
    const __nv_bfloat16 yb = __float2bfloat16_rn(y_sum);
    x_out[r * d + j] = yb;
    const float yf = __bfloat162float(yb);
    x_sq = fmaf(yf, yf, x_sq);
  }

  for (int p = 0; p < 24; ++p) {
    float v = p_acc[p];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) s_red[warp][p] = v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    x_sq += __shfl_down_sync(0xFFFFFFFFu, x_sq, off);
  }
  if (lane == 0) {
    s_red[warp][24] = sum_sq;
    s_red[warp][25] = x_sq;
  }
  __syncthreads();

  if (tid < 25) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w][tid];
    proj_sq[r * 32 + tid] = tot;
  }
  if (tid == 25) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w][25];
    s_red[0][25] = rsqrtf(tot * (1.0f / static_cast<float>(d)) + eps);
  }
  __syncthreads();

  const float rinv = s_red[0][25];
  for (size_t j = static_cast<size_t>(tid); j < d; j += 256) {
    const float yf = __bfloat162float(x_out[r * d + j]);
    const float nw = __bfloat162float(__ldg(&norm_w[j]));
    x_out[r * d + j] = __float2bfloat16_rn(yf * rinv * nw);
  }
}

// Kernel 2: Sinkhorn-Knopp + HC coefficients from [rows, proj_stride] FP32 (1 warp per row).
__global__ void __launch_bounds__(256)
k_hc_sinkhorn(const float* __restrict__ proj_sq, size_t proj_stride,
              const float* __restrict__ base, const float* __restrict__ scale,
              float* __restrict__ pre_out, float* __restrict__ post_out,
              float* __restrict__ comb_out, size_t rows, size_t d, int hc_iters,
              float eps, float hc_eps) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const size_t r = static_cast<size_t>(blockIdx.x) * 8 + static_cast<size_t>(warp);
  if (r >= rows) return;

  const float* row_p = proj_sq + r * proj_stride;
  const float val = (lane < 25) ? row_p[lane] : 0.0f;
  const float ss = __shfl_sync(0xFFFFFFFFu, val, 24);
  const float inv_wide = 1.0f / static_cast<float>(4 * d);
  const float rinv = rsqrtf(fmaf(ss, inv_wide, eps));
  const float mix = val * rinv;

  const int k = lane & 3;
  const int idx = lane & 15;
  const float m_pre = __shfl_sync(0xFFFFFFFFu, mix, k);
  const float m_post = __shfl_sync(0xFFFFFFFFu, mix, 4 + k);
  const float m_comb = __shfl_sync(0xFFFFFFFFu, mix, 8 + idx);

  const float s0 = __ldg(&scale[0]);
  const float s1 = __ldg(&scale[1]);
  const float s2 = __ldg(&scale[2]);
  const float b_pre = __ldg(&base[k]);
  const float b_post = __ldg(&base[4 + k]);
  const float b_comb = __ldg(&base[8 + idx]);

  const float pre_logit = fmaf(m_pre, s0, b_pre);
  const float post_logit = fmaf(m_post, s1, b_post);
  const float pr = hc_eps + (1.0f / (1.0f + expf(-pre_logit)));
  const float po = 2.0f * (1.0f / (1.0f + expf(-post_logit)));

  const float cl = fmaf(m_comb, s2, b_comb);
  float cmax = fmaxf(cl, __shfl_xor_sync(0xFFFFFFFFu, cl, 2));
  cmax = fmaxf(cmax, __shfl_xor_sync(0xFFFFFFFFu, cmax, 1));
  const float ce = expf(cl - cmax);

  auto row4 = [](float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v + __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  };
  auto col4 = [](float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v + __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  };

  float cm = (ce / row4(ce)) + hc_eps;
  cm = cm / (col4(cm) + hc_eps);
  for (int it = 1; it < hc_iters; ++it) {
    cm = cm / (row4(cm) + hc_eps);
    cm = cm / (col4(cm) + hc_eps);
  }

  if (lane < 4) {
    pre_out[r * 4 + lane] = pr;
    post_out[r * 4 + lane] = po;
  }
  if (lane < 16) {
    comb_out[r * 16 + lane] = cm;
  }
}

template <bool HasPosted, bool PostedBf16>
int launch_hc_fused_b8_impl(uint64_t h_in_bf16, uint64_t h_out_bf16, uint64_t posted_ptr,
                            uint64_t w_hc_bf16, uint64_t pre_in_f32, uint64_t post_in_f32,
                            uint64_t comb_in_f32, uint64_t norm_w_bf16, uint64_t x_out_bf16,
                            uint64_t ws_f32, size_t rows, size_t d, float eps, Stream stream) {
  const size_t d8 = d >> 3;
  const size_t dyn_smem = (8 * d8 + 1024) * sizeof(uint4);
  static size_t configured_smem = 49152;
  if (dyn_smem > configured_smem) {
    cudaError_t attr_err = cudaFuncSetAttribute(
        k_hc_fused_pre_tc_b8<HasPosted, PostedBf16>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_smem));
    if (attr_err != cudaSuccess) return static_cast<int>(attr_err);
    configured_smem = dyn_smem;
  }
  const uint32_t grid = static_cast<uint32_t>((rows + 7) / 8);
  k_hc_fused_pre_tc_b8<HasPosted, PostedBf16><<<grid, 512, dyn_smem, stream>>>(
      reinterpret_cast<const uint4*>(h_in_bf16), reinterpret_cast<uint4*>(h_out_bf16),
      reinterpret_cast<const void*>(posted_ptr), reinterpret_cast<const uint4*>(w_hc_bf16),
      reinterpret_cast<const float*>(pre_in_f32), reinterpret_cast<const float*>(post_in_f32),
      reinterpret_cast<const float*>(comb_in_f32), reinterpret_cast<const uint4*>(norm_w_bf16),
      reinterpret_cast<uint4*>(x_out_bf16), reinterpret_cast<float*>(ws_f32), rows, d, eps);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

int launch_hc_sinkhorn(uint64_t proj_sq_f32, size_t proj_stride, uint64_t hc_base_f32,
                       uint64_t hc_scale_f32, uint64_t pre_out_f32, uint64_t post_out_f32,
                       uint64_t comb_out_f32, size_t rows, size_t d, int hc_iters, float eps,
                       float hc_eps, Stream stream) {
  if (rows == 0) return 0;
  const uint32_t grid = static_cast<uint32_t>((rows + 7) / 8);
  k_hc_sinkhorn<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const float*>(proj_sq_f32), proj_stride,
      reinterpret_cast<const float*>(hc_base_f32), reinterpret_cast<const float*>(hc_scale_f32),
      reinterpret_cast<float*>(pre_out_f32), reinterpret_cast<float*>(post_out_f32),
      reinterpret_cast<float*>(comb_out_f32), rows, d, hc_iters, eps, hc_eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc_fused_pre_tc(uint64_t h_in_bf16, uint64_t h_out_bf16, bool has_posted,
                           uint64_t posted_ptr, uint64_t w_hc_bf16, uint64_t hc_scale_f32,
                           uint64_t hc_base_f32, uint64_t pre_in_f32, uint64_t post_in_f32,
                           uint64_t comb_in_f32, uint64_t norm_w_bf16, uint64_t x_out_bf16,
                           uint64_t pre_out_f32, uint64_t post_out_f32, uint64_t comb_out_f32,
                           uint64_t ws_f32, size_t rows, size_t d, int hc_iters, float eps,
                           float hc_eps, Stream stream, bool posted_bf16) {
  if (rows == 0) return 0;
  const bool aligned16 =
      ((d & 7u) == 0) && ((h_in_bf16 & 15u) == 0) && ((w_hc_bf16 & 15u) == 0) &&
      ((norm_w_bf16 & 15u) == 0) && ((x_out_bf16 & 15u) == 0) &&
      (!has_posted || (((h_out_bf16 & 15u) == 0) && ((posted_ptr & 15u) == 0)));

  static const size_t max_optin_smem = []() -> size_t {
    int dev = 0, val = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
        val > 0) {
      return static_cast<size_t>(val);
    }
    return 49152;
  }();
  const size_t req_dyn_smem = (8 * (d >> 3) + 1024) * sizeof(uint4);

  int rc = 0;
  if (aligned16 && d > 0 && d <= 5120 && req_dyn_smem + 2048 <= max_optin_smem) {
    if (has_posted) {
      rc = posted_bf16
               ? launch_hc_fused_b8_impl<true, true>(
                     h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32,
                     comb_in_f32, norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream)
               : launch_hc_fused_b8_impl<true, false>(
                     h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32,
                     comb_in_f32, norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream);
    } else {
      rc = launch_hc_fused_b8_impl<false, false>(
          h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32, comb_in_f32,
          norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream);
    }
  } else {
    if (has_posted) {
      if (posted_bf16) {
        k_hc_fused_pre_generic<true, true><<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(h_in_bf16),
            reinterpret_cast<__nv_bfloat16*>(h_out_bf16),
            reinterpret_cast<const void*>(posted_ptr),
            reinterpret_cast<const __nv_bfloat16*>(w_hc_bf16),
            reinterpret_cast<const float*>(pre_in_f32), reinterpret_cast<const float*>(post_in_f32),
            reinterpret_cast<const float*>(comb_in_f32),
            reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(x_out_bf16), reinterpret_cast<float*>(ws_f32), rows, d,
            eps);
      } else {
        k_hc_fused_pre_generic<true, false><<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(h_in_bf16),
            reinterpret_cast<__nv_bfloat16*>(h_out_bf16),
            reinterpret_cast<const void*>(posted_ptr),
            reinterpret_cast<const __nv_bfloat16*>(w_hc_bf16),
            reinterpret_cast<const float*>(pre_in_f32), reinterpret_cast<const float*>(post_in_f32),
            reinterpret_cast<const float*>(comb_in_f32),
            reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(x_out_bf16), reinterpret_cast<float*>(ws_f32), rows, d,
            eps);
      }
    } else {
      k_hc_fused_pre_generic<false, false><<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(h_in_bf16),
          reinterpret_cast<__nv_bfloat16*>(h_out_bf16),
          reinterpret_cast<const void*>(posted_ptr),
          reinterpret_cast<const __nv_bfloat16*>(w_hc_bf16),
          reinterpret_cast<const float*>(pre_in_f32), reinterpret_cast<const float*>(post_in_f32),
          reinterpret_cast<const float*>(comb_in_f32),
          reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
          reinterpret_cast<__nv_bfloat16*>(x_out_bf16), reinterpret_cast<float*>(ws_f32), rows, d,
          eps);
    }
    rc = static_cast<int>(cudaGetLastError());
  }
  if (rc != 0) return rc;
  return launch_hc_sinkhorn(ws_f32, 32, hc_base_f32, hc_scale_f32, pre_out_f32, post_out_f32,
                            comb_out_f32, rows, d, hc_iters, eps, hc_eps, stream);
}

namespace {

__global__ void k_fill_iota_step_i64(int64_t* out, int64_t start, int64_t step, uint64_t n) {
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += uint64_t(gridDim.x) * blockDim.x) {
    out[i] = start + static_cast<int64_t>(i) * step;
  }
}

__global__ void k_fill_ring_idx_i64(int64_t* out, int64_t start, int64_t mod_n, uint64_t n) {
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += uint64_t(gridDim.x) * blockDim.x) {
    out[i] = (start + static_cast<int64_t>(i)) % mod_n;
  }
}

__device__ __forceinline__ uint8_t ops_cvt_f32x2_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint32_t out;
  asm("{\n\t.reg .b8 tmp;\n\tcvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n\tcvt.u32.u8 %0, tmp;\n\t}"
      : "=r"(out)
      : "f"(a), "f"(b));
  return static_cast<uint8_t>(out);
#else
  (void)a;
  (void)b;
  return 0u;
#endif
}

__device__ __forceinline__ void ops_mma_mxf4_2x_16864(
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

__device__ __forceinline__ int64_t ops_pack_score_key(float x, int j) {
  if (isnan(x)) x = __int_as_float(0xFF800000u);
  uint32_t bits = __float_as_uint(x);
  if (bits == 0x80000000u) bits = 0u;
  int32_t sb = static_cast<int32_t>(bits);
  int32_t ordered = (sb < 0) ? (sb ^ 0x7FFFFFFF) : sb;
  uint64_t key = (static_cast<uint64_t>(static_cast<int64_t>(ordered)) << 32) |
                 static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(j));
  return static_cast<int64_t>(key);
}

__global__ void __launch_bounds__(256)
k_repack_idx_k_mxfp4(const uint8_t* __restrict__ K_in, uint8_t* __restrict__ K_out, int N) {
  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
  const int k = tid >> 5;
  const int j = tid & 31;
  if (k >= N) return;
  const uint8_t* src = K_in + static_cast<int64_t>(k) * 64;
  uint8_t* dst = K_out + static_cast<int64_t>(k) * 64;
  const uint8_t b0 = src[2 * j];
  const uint8_t b1 = src[2 * j + 1];
  dst[j] = (b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4);
  dst[j + 32] = (b0 >> 4) | (b1 & 0xF0u);
}

__global__ void __launch_bounds__(256)
k_quant_idx_q_mxfp4(const __nv_bfloat16* __restrict__ Q, uint16_t* __restrict__ Q_q4,
                    uint8_t* __restrict__ Q_s8, int total_heads) {
  const int h_idx = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk = lane >> 3;
  const int sub = lane & 7;
  if (h_idx >= total_heads) return;

  const uint2 u =
      *reinterpret_cast<const uint2*>(Q + static_cast<int64_t>(h_idx) * 128 + blk * 32 + sub * 4);
  const float f0 = __uint_as_float(u.x << 16);
  const float f1 = __uint_as_float(u.x & 0xFFFF0000u);
  const float f2 = __uint_as_float(u.y << 16);
  const float f3 = __uint_as_float(u.y & 0xFFFF0000u);
  float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
  const uint32_t sub8_mask = 0xFFu << (lane & 24);
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 1, 8));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 2, 8));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 4, 8));

  uint8_t sc_u8;
  float inv_sc;
  if (am == 0.0f) {
    sc_u8 = 127u;
    inv_sc = 0.0f;
  } else {
    const uint32_t bits = __float_as_uint(am * (1.0f / 6.0f));
    int exp = static_cast<int>((bits + 0x007FFFFFu) >> 23);
    exp = max(1, min(254, exp));
    sc_u8 = static_cast<uint8_t>(exp);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
  }
  const uint8_t b0 = ops_cvt_f32x2_e2m1x2(f0 * inv_sc, f1 * inv_sc);
  const uint8_t b1 = ops_cvt_f32x2_e2m1x2(f2 * inv_sc, f3 * inv_sc);
  Q_q4[static_cast<int64_t>(h_idx) * 32 + blk * 8 + sub] =
      static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
  if (sub == 0) Q_s8[static_cast<int64_t>(h_idx) * 4 + blk] = sc_u8;
}

template <bool kKeys, bool kTmax>
__global__ void __launch_bounds__(128, 6)
k_mxfp4_index_score_sm120(const uint32_t* __restrict__ Q_q4, const uint8_t* __restrict__ Q_s8,
                          const uint32_t* __restrict__ K_q4, const uint32_t* __restrict__ K_s32,
                          const __nv_bfloat16* __restrict__ Wt, const int64_t* __restrict__ VIS,
                          void* __restrict__ OUT, int64_t* __restrict__ TMAX,
                          int rows, int n, int nt) {
  const int k_tile = static_cast<int>(blockIdx.x);
  const int k0 = k_tile * 64;
  const int r_base = static_cast<int>(blockIdx.y) * 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int r = r_base + wid;
  const int64_t vis_r = (r < rows) ? VIS[r] : 0;

  __shared__ int64_t s_vis[4];
  if (tid < 4) s_vis[tid] = (r_base + tid < rows) ? VIS[r_base + tid] : 0;
  __syncthreads();
  const int64_t vis_max = max(max(s_vis[0], s_vis[1]), max(s_vis[2], s_vis[3]));
  const float ninf = __int_as_float(0xFF800000u);
  if (k0 >= vis_max) {
    if (r < rows) {
      if constexpr (kKeys) {
        int64_t* o_row = reinterpret_cast<int64_t*>(OUT) + static_cast<int64_t>(r) * n;
        const int c0 = k0 + lane;
        const int c1 = k0 + lane + 32;
        const int64_t k_ninf0 = ops_pack_score_key(ninf, c0);
        const int64_t k_ninf1 = ops_pack_score_key(ninf, c1);
        if (c0 < n) o_row[c0] = k_ninf0;
        if (c1 < n) o_row[c1] = k_ninf1;
        if constexpr (kTmax) {
          if (lane == 0) TMAX[static_cast<int64_t>(r) * nt + k_tile] = k_ninf0;
        }
      } else {
        float* o_row = reinterpret_cast<float*>(OUT) + static_cast<int64_t>(r) * n;
        if (k0 + lane < n) o_row[k0 + lane] = ninf;
        if (k0 + lane + 32 < n) o_row[k0 + lane + 32] = ninf;
      }
    }
    return;
  }

  __shared__ uint32_t sK[64][16];
  __shared__ uint32_t sKs[64];
  __shared__ float sScore[4][64];
  {
    const int kr = tid >> 1;
    const int kh = tid & 1;
    const int gk = k0 + kr;
    if (gk < n) {
      const uint4* src = reinterpret_cast<const uint4*>(K_q4 + static_cast<int64_t>(gk) * 16);
      reinterpret_cast<uint4*>(&sK[kr][kh * 8])[0] = __ldg(src + kh * 2 + 0);
      reinterpret_cast<uint4*>(&sK[kr][kh * 8])[1] = __ldg(src + kh * 2 + 1);
      if (kh == 0) sKs[kr] = __ldg(K_s32 + gk);
    } else {
      reinterpret_cast<uint4*>(&sK[kr][kh * 8])[0] = make_uint4(0, 0, 0, 0);
      reinterpret_cast<uint4*>(&sK[kr][kh * 8])[1] = make_uint4(0, 0, 0, 0);
      if (kh == 0) sKs[kr] = 0x7F7F7F7Fu;
    }
  }
  __syncthreads();

  if (r >= rows) return;

  if (k0 >= vis_r) {
    if constexpr (kKeys) {
      int64_t* o_row = reinterpret_cast<int64_t*>(OUT) + static_cast<int64_t>(r) * n;
      const int c0 = k0 + lane, c1 = k0 + lane + 32;
      const int64_t k0v = ops_pack_score_key(ninf, c0);
      if (c0 < n) o_row[c0] = k0v;
      if (c1 < n) o_row[c1] = ops_pack_score_key(ninf, c1);
      if constexpr (kTmax) {
        if (lane == 0) TMAX[static_cast<int64_t>(r) * nt + k_tile] = k0v;
      }
    } else {
      float* o_row = reinterpret_cast<float*>(OUT) + static_cast<int64_t>(r) * n;
      if (k0 + lane < n) o_row[k0 + lane] = ninf;
      if (k0 + lane + 32 < n) o_row[k0 + lane + 32] = ninf;
    }
    return;
  }

  const uint32_t* qr = Q_q4 + static_cast<int64_t>(r) * 32 * 16;
  const uint32_t* qsr = reinterpret_cast<const uint32_t*>(Q_s8 + static_cast<int64_t>(r) * 32 * 4);
  const __nv_bfloat16* wr = Wt + static_cast<int64_t>(r) * 32;

  const int h0 = gid, h1 = gid + 8, h2 = gid + 16, h3 = gid + 24;
  const uint32_t a0_lo0 = __ldg(qr + h0 * 16 + t4);
  const uint32_t a0_lo1 = __ldg(qr + h1 * 16 + t4);
  const uint32_t a0_lo2 = __ldg(qr + h0 * 16 + 4 + t4);
  const uint32_t a0_lo3 = __ldg(qr + h1 * 16 + 4 + t4);
  const uint32_t a0_hi0 = __ldg(qr + h0 * 16 + 8 + t4);
  const uint32_t a0_hi1 = __ldg(qr + h1 * 16 + 8 + t4);
  const uint32_t a0_hi2 = __ldg(qr + h0 * 16 + 12 + t4);
  const uint32_t a0_hi3 = __ldg(qr + h1 * 16 + 12 + t4);

  const uint32_t a1_lo0 = __ldg(qr + h2 * 16 + t4);
  const uint32_t a1_lo1 = __ldg(qr + h3 * 16 + t4);
  const uint32_t a1_lo2 = __ldg(qr + h2 * 16 + 4 + t4);
  const uint32_t a1_lo3 = __ldg(qr + h3 * 16 + 4 + t4);
  const uint32_t a1_hi0 = __ldg(qr + h2 * 16 + 8 + t4);
  const uint32_t a1_hi1 = __ldg(qr + h3 * 16 + 8 + t4);
  const uint32_t a1_hi2 = __ldg(qr + h2 * 16 + 12 + t4);
  const uint32_t a1_hi3 = __ldg(qr + h3 * 16 + 12 + t4);

  uint32_t sa0_lo = 0u, sa0_hi = 0u, sa1_lo = 0u, sa1_hi = 0u;
  if (t4 == 0) {
    uint32_t s = __ldg(qsr + h0); sa0_lo = s & 0xFFFFu; sa0_hi = s >> 16;
    s = __ldg(qsr + h2);          sa1_lo = s & 0xFFFFu; sa1_hi = s >> 16;
  } else if (t4 == 1) {
    uint32_t s = __ldg(qsr + h1); sa0_lo = s & 0xFFFFu; sa0_hi = s >> 16;
    s = __ldg(qsr + h3);          sa1_lo = s & 0xFFFFu; sa1_hi = s >> 16;
  }
  const float w0 = __bfloat162float(__ldg(wr + h0));
  const float w1 = __bfloat162float(__ldg(wr + h1));
  const float w2 = __bfloat162float(__ldg(wr + h2));
  const float w3 = __bfloat162float(__ldg(wr + h3));

#pragma unroll
  for (int ki = 0; ki < 8; ++ki) {
    const int kr = ki * 8 + gid;
    const uint32_t b_lo0 = sK[kr][t4];
    const uint32_t b_lo1 = sK[kr][4 + t4];
    const uint32_t b_hi0 = sK[kr][8 + t4];
    const uint32_t b_hi1 = sK[kr][12 + t4];
    const uint32_t ks_all = sKs[kr];
    const uint32_t sb_lo = (t4 == 0) ? (ks_all & 0xFFFFu) : 0u;
    const uint32_t sb_hi = (t4 == 0) ? (ks_all >> 16) : 0u;

    float d0[4] = {};
    float d1[4] = {};
    ops_mma_mxf4_2x_16864(d0, a0_lo0, a0_lo1, a0_lo2, a0_lo3, b_lo0, b_lo1, sa0_lo, sb_lo);
    ops_mma_mxf4_2x_16864(d0, a0_hi0, a0_hi1, a0_hi2, a0_hi3, b_hi0, b_hi1, sa0_hi, sb_hi);
    ops_mma_mxf4_2x_16864(d1, a1_lo0, a1_lo1, a1_lo2, a1_lo3, b_lo0, b_lo1, sa1_lo, sb_lo);
    ops_mma_mxf4_2x_16864(d1, a1_hi0, a1_hi1, a1_hi2, a1_hi3, b_hi0, b_hi1, sa1_hi, sb_hi);

    float s0 = w0 * fmaxf(d0[0], 0.0f) + w1 * fmaxf(d0[2], 0.0f) +
               w2 * fmaxf(d1[0], 0.0f) + w3 * fmaxf(d1[2], 0.0f);
    float s1 = w0 * fmaxf(d0[1], 0.0f) + w1 * fmaxf(d0[3], 0.0f) +
               w2 * fmaxf(d1[1], 0.0f) + w3 * fmaxf(d1[3], 0.0f);
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
    if (gid == 0) {
      sScore[wid][ki * 8 + 2 * t4] = s0;
      sScore[wid][ki * 8 + 2 * t4 + 1] = s1;
    }
  }
  __syncwarp();

  const int c0 = k0 + lane;
  const int c1 = k0 + lane + 32;
  const float v0 = (c0 < vis_r && c0 < n) ? sScore[wid][lane] : ninf;
  const float v1 = (c1 < vis_r && c1 < n) ? sScore[wid][lane + 32] : ninf;
  if constexpr (kKeys) {
    int64_t* o_row = reinterpret_cast<int64_t*>(OUT) + static_cast<int64_t>(r) * n;
    const int64_t k0v = (c0 < n) ? ops_pack_score_key(v0, c0) : (-9223372036854775807LL - 1LL);
    const int64_t k1v = (c1 < n) ? ops_pack_score_key(v1, c1) : (-9223372036854775807LL - 1LL);
    if (c0 < n) o_row[c0] = k0v;
    if (c1 < n) o_row[c1] = k1v;
    if constexpr (kTmax) {
      int64_t mx = max(k0v, k1v);
      mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
      mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
      mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
      mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
      mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
      if (lane == 0) TMAX[static_cast<int64_t>(r) * nt + k_tile] = mx;
    }
  } else {
    float* o_row = reinterpret_cast<float*>(OUT) + static_cast<int64_t>(r) * n;
    if (c0 < n) o_row[c0] = v0;
    if (c1 < n) o_row[c1] = v1;
  }
}

__global__ void __launch_bounds__(128)
k_oea_prune_pick(int32_t* __restrict__ pick, float* __restrict__ wts, int rows, int slots,
                 int top_k, int min_k, float cum_thresh, int renorm) {
  const int r =
      static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= rows) return;
  if (top_k <= 0 || top_k > 16 || top_k > slots) return;
  const int eff_min_k = (min_k < 1) ? 1 : ((min_k > top_k) ? top_k : min_k);

  int32_t* prow = pick + static_cast<int64_t>(r) * slots;
  float* wrow = wts + static_cast<int64_t>(r) * slots;

  int32_t idx[16];
  float val[16];
  int n_valid = 0;
  float w_tot = 0.0f;
  for (int s = 0; s < top_k; ++s) {
    const int32_t e = prow[s];
    const float w = wrow[s];
    if (e >= 0) {
      idx[n_valid] = s;
      val[n_valid] = w;
      w_tot += w;
      ++n_valid;
    }
  }
  if (n_valid <= eff_min_k || !(w_tot > 0.0f)) return;

  // Insertion sort descending by weight (stable tie-break on slot index).
  for (int i = 1; i < n_valid; ++i) {
    const int32_t ki = idx[i];
    const float kv = val[i];
    int j = i - 1;
    while (j >= 0 && (val[j] < kv || (val[j] == kv && idx[j] > ki))) {
      idx[j + 1] = idx[j];
      val[j + 1] = val[j];
      --j;
    }
    idx[j + 1] = ki;
    val[j + 1] = kv;
  }

  const float target = cum_thresh * w_tot;
  float cum_w = 0.0f;
  int kept = 0;
  for (int i = 0; i < n_valid; ++i) {
    cum_w += val[i];
    ++kept;
    if (kept >= eff_min_k && cum_w >= target) break;
  }

  if (kept >= n_valid) return;

  for (int i = kept; i < n_valid; ++i) {
    const int s = idx[i];
    prow[s] = -1;
    wrow[s] = 0.0f;
  }
  if (renorm && cum_w > 0.0f && w_tot > 0.0f) {
    const float scale = w_tot / cum_w;
    for (int i = 0; i < kept; ++i) {
      const int s = idx[i];
      wrow[s] = val[i] * scale;
    }
  }
}

__device__ __forceinline__ float sa_e4m3fn_to_f32(uint8_t b) {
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

__device__ __forceinline__ uint32_t sa_pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162_raw r = __nv_bfloat162_raw(__floats2bfloat162_rn(lo, hi));
  return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

__device__ __forceinline__ uint32_t sa_e2m1_pair_to_bf16x2(uint32_t pair_byte, float sc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const float2 f = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(pair_byte & 0xFFu),
                                 __NV_E2M1)));
  return sa_pack_bf16x2(f.x * sc, f.y * sc);
#else
  static constexpr float kLut[16] = {
       0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return sa_pack_bf16x2(kLut[pair_byte & 15u] * sc, kLut[(pair_byte >> 4) & 15u] * sc);
#endif
}

__device__ __forceinline__ void sa_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
#else
  (void)smem_ptr;
  r0 = 0u;
  r1 = 0u;
#endif
}

__device__ __forceinline__ void sa_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1,
                                                     const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
#else
  (void)smem_ptr;
  r0 = 0u;
  r1 = 0u;
#endif
}

__device__ __forceinline__ void sa_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void sa_cp_async16_cg(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(addr), "l"(gmem_ptr));
#else
  *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void sa_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void sa_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// 45,696 bytes <= 50,176 bytes -> guarantees 2 CTAs/SM on SM120a/SM121a while adding
// double-buffered cp.async.cg FP4 codes/scales prefetch + non-aliasing s_part / p_bf16.
struct alignas(128) SparseAttnPrefillSmem {
  uint4 s_kv[32][64];                  // 32,768 B (XOR-swizzled: c8 ^ (row & 7))
  alignas(16) uint8_t s_fp4[32][256];  //  8,192 B (cp.async.cg FP4 codes prefetch)
  alignas(16) uint8_t s_sc[32][32];    //  1,024 B (cp.async.cg E4M3FN scales prefetch)
  float s_part[16][32];                //  2,048 B (shared atomicAdd across 8 warps)
  __nv_bfloat16 p_bf16[16][32];        //  1,024 B (disjoint from s_part -> 1 fewer barrier!)
  float m[16];                         //     64 B
  float l[16];                         //     64 B
  float alpha[16];                     //     64 B
  int64_t s_cidx_next[32];             //    256 B
  uint8_t s_kvalid[32];                //     32 B
  uint8_t s_kvalid_next[32];           //     32 B
  int32_t s_any_valid_next;            //      4 B
};
static_assert(sizeof(SparseAttnPrefillSmem) <= 50176,
              "SparseAttnPrefillSmem must fit 2 CTAs/SM on SM121a");

// Native 8-warp Split-D Tensor-Core Sparse Attention Prefill + Fused Inverse RoPE:
//   - Grid: dim3(rows), Block: 256 threads (8 warps), 1 query token per CTA.
//   - hl = 16, hd = 512 (warp w owns dims [w*64, w*64+63]), rd_dim = 64 (Warp 7 = dims 448..511),
//     window = 128 (4 x BN=32 tiles), optional compressed FP4 KV (split-half E2M1 + E4M3FN 1x16).
//   - Cycle 8 upgrades: shared-atomic s_part[16][32] disjoint from p_bf16 (eliminates union
//     barrier), double-buffered cp.async.cg FP4 prefetch overlapped behind TC MMA, and exp2f.
__global__ void __launch_bounds__(256, 2)
k_dsv41_sparse_attn_prefill_sm120(
    const __nv_bfloat16* __restrict__ Q, const uint4* __restrict__ WSRC,
    const int64_t* __restrict__ WLO, const uint8_t* __restrict__ COMP_CODES,
    const uint8_t* __restrict__ COMP_SCALES, const int64_t* __restrict__ IDX,
    const int64_t* __restrict__ POS, const float* __restrict__ SINK,
    const float* __restrict__ COS, const float* __restrict__ SIN,
    __nv_bfloat16* __restrict__ OUT, float scale, int rows, int h_stride, int wsrc_rows,
    int n_idx) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;

  extern __shared__ uint8_t dyn_smem_raw[];
  auto& smem = *reinterpret_cast<SparseAttnPrefillSmem*>(dyn_smem_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;   // 0..7 -> dims [wid*64, wid*64 + 63]
  const int lane = tid & 31;
  const int gid = lane >> 2;  // 0..7
  const int t4 = lane & 3;    // 0..3

  const int64_t q_pos = __ldg(POS + r);
  const int64_t wlo = __ldg(WLO);
  const float ninf = __int_as_float(0xFF800000u);
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = scale * kLog2E;

  if (tid < 16) {
    const float sk = (SINK != nullptr) ? __ldg(SINK + tid) : ninf;
    smem.m[tid] = (sk > -1e30f) ? (sk * kLog2E) : ninf;
    smem.l[tid] = (sk > -1e30f) ? 1.0f : 0.0f;
  }
  // Zero s_part[16][32] once (each subsequent tile resets s_part in-place right after reading it).
  smem.s_part[wid * 2 + 0][lane] = 0.0f;
  smem.s_part[wid * 2 + 1][lane] = 0.0f;
  __syncthreads();

  // Load Q[r, 0..15, wid*64 .. wid*64+63] into registers as 4 x m16n8k16 A-fragments.
  uint32_t q_frag[4][4];
  {
    const __nv_bfloat16* q_row =
        Q + static_cast<int64_t>(r) * static_cast<int64_t>(h_stride) * 512;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int d_base = wid * 64 + k16 * 16;
      q_frag[k16][0] =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 2 * t4));
      q_frag[k16][1] =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 2 * t4));
      q_frag[k16][2] =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 8 + 2 * t4));
      q_frag[k16][3] =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 8 + 2 * t4));
    }
  }

  // Output accumulator O[16, 64] held in registers: 8 x n8 tiles x 4 floats/thread.
  float o_acc[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    o_acc[ni][0] = 0.0f;
    o_acc[ni][1] = 0.0f;
    o_acc[ni][2] = 0.0f;
    o_acc[ni][3] = 0.0f;
  }

  const auto process_kv_tile = [&]() {
    // 1. QK^T: S_part[16, 32] = sum_w Q[16, 64] @ K_tile[32, 64]^T via m16n8k16 BF16 Tensor Cores.
    float s_acc[4][4];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
      s_acc[ki][0] = 0.0f;
      s_acc[ki][1] = 0.0f;
      s_acc[ki][2] = 0.0f;
      s_acc[ki][3] = 0.0f;
    }

#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
      const int r_ld = ki * 8 + (lane & 7);
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16) {
        const int c_ld = wid * 8 + k16 * 2 + ((lane >> 3) & 1);
        uint32_t b0, b1;
        sa_ldmatrix_x2(b0, b1, &smem.s_kv[r_ld][c_ld ^ (r_ld & 7)]);
        sa_mma_m16n8k16_bf16(s_acc[ki][0], s_acc[ki][1], s_acc[ki][2], s_acc[ki][3],
                             q_frag[k16][0], q_frag[k16][1], q_frag[k16][2], q_frag[k16][3], b0,
                             b1);
      }
    }

    // Stagger ki order by warp id to minimize shared-memory atomic contention.
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int ki = (ks + wid) & 3;
      const int c0 = ki * 8 + 2 * t4;
      atomicAdd(&smem.s_part[gid][c0], s_acc[ki][0]);
      atomicAdd(&smem.s_part[gid][c0 + 1], s_acc[ki][1]);
      atomicAdd(&smem.s_part[gid + 8][c0], s_acc[ki][2]);
      atomicAdd(&smem.s_part[gid + 8][c0 + 1], s_acc[ki][3]);
    }
    __syncthreads();

    // 2. Online softmax (hardware exp2f) across 8 warps: warp wid owns heads (wid*2, wid*2+1).
    //    Resets smem.s_part[h][lane] = 0.0f immediately after reading and writes disjoint p_bf16.
    const bool k_valid = (smem.s_kvalid[lane] != 0u);
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int h = wid * 2 + hi;
      const float sum = smem.s_part[h][lane];
      smem.s_part[h][lane] = 0.0f;
      const float sc = k_valid ? (sum * scale_log2e) : ninf;

      float row_max = sc;
      row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 16));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 8));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 4));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 1));

      const float m_old = smem.m[h];
      const float m_new = fmaxf(m_old, row_max);
      const float p = (k_valid && m_new > -1e30f) ? exp2f(sc - m_new) : 0.0f;
      float p_sum = p;
      p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, 16);
      p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, 8);
      p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, 4);
      p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, 2);
      p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, 1);

      const float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2f(m_old - m_new) : 0.0f;
      if (lane == 0) {
        smem.alpha[h] = alpha;
        smem.m[h] = m_new;
        smem.l[h] = smem.l[h] * alpha + p_sum;
      }
      smem.p_bf16[h][lane] = __float2bfloat16_rn(p);
    }
    __syncthreads();

    // 3. Rescale O and accumulate PV: O[16, 64] += P[16, 32] @ V_tile[32, 64].
    const float a0 = smem.alpha[gid];
    const float a1 = smem.alpha[gid + 8];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      o_acc[ni][0] *= a0;
      o_acc[ni][1] *= a0;
      o_acc[ni][2] *= a1;
      o_acc[ni][3] *= a1;
    }

    const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(&smem.p_bf16[0][0]);
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
      const uint32_t pa0 = p_u32[gid * 16 + k16 * 8 + t4];
      const uint32_t pa1 = p_u32[(gid + 8) * 16 + k16 * 8 + t4];
      const uint32_t pa2 = p_u32[gid * 16 + k16 * 8 + 4 + t4];
      const uint32_t pa3 = p_u32[(gid + 8) * 16 + k16 * 8 + 4 + t4];
      const int v_row = k16 * 16 + (lane & 15);
      const int v_swz_mask = v_row & 7;
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int c8 = wid * 8 + ni;
        uint32_t b0, b1;
        sa_ldmatrix_x2_trans(b0, b1, &smem.s_kv[v_row][c8 ^ v_swz_mask]);
        sa_mma_m16n8k16_bf16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3], pa0, pa1, pa2,
                             pa3, b0, b1);
      }
    }
    __syncthreads();  // Finish reading smem.s_kv and smem.s_kvalid before next tile overwrites them.
  };

  // Phase B helper: scan forward for next non-empty compressed FP4 block and issue cp.async.cg
  // into disjoint prefetch buffers (s_fp4, s_sc, s_cidx_next, s_kvalid_next) so global gather
  // latency overlaps completely behind process_kv_tile().
  const bool has_comp =
      (n_idx > 0 && COMP_CODES != nullptr && COMP_SCALES != nullptr && IDX != nullptr);
  const int64_t* idx_row = has_comp ? (IDX + static_cast<int64_t>(r) * n_idx) : nullptr;
  const int n_cblk = has_comp ? ((n_idx + 31) >> 5) : 0;

  const auto find_and_prefetch_fp4 = [&](int start_cb) -> int {
    for (int cb = start_cb; cb < n_cblk; ++cb) {
      if (tid < 32) {
        const int ci = cb * 32 + tid;
        const int64_t cidx = (ci < n_idx) ? __ldg(idx_row + ci) : -1;
        smem.s_cidx_next[tid] = cidx;
        const bool valid = (cidx >= 0);
        smem.s_kvalid_next[tid] = valid ? 1u : 0u;
        const int any = __any_sync(0xFFFFFFFFu, valid ? 1 : 0);
        if (tid == 0) smem.s_any_valid_next = any;
      }
      __syncthreads();
      if (smem.s_any_valid_next == 0) {
        __syncthreads();
        continue;
      }

      // 256 threads x 2 passes = 512 x 16B = 8,192 B for COMP_CODES
      const int fp_r0 = tid >> 4;   // 0..15
      const int fp_c16 = tid & 15;  // 0..15
      const int64_t cidx0 = smem.s_cidx_next[fp_r0];
      if (cidx0 >= 0) {
        sa_cp_async16_cg(&smem.s_fp4[fp_r0][fp_c16 * 16],
                         COMP_CODES + cidx0 * 256 + fp_c16 * 16);
      } else {
        *reinterpret_cast<uint4*>(&smem.s_fp4[fp_r0][fp_c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
      }
      const int64_t cidx1 = smem.s_cidx_next[fp_r0 + 16];
      if (cidx1 >= 0) {
        sa_cp_async16_cg(&smem.s_fp4[fp_r0 + 16][fp_c16 * 16],
                         COMP_CODES + cidx1 * 256 + fp_c16 * 16);
      } else {
        *reinterpret_cast<uint4*>(&smem.s_fp4[fp_r0 + 16][fp_c16 * 16]) =
            make_uint4(0u, 0u, 0u, 0u);
      }
      // 64 threads = 64 x 16B = 1,024 B for COMP_SCALES
      if (tid < 64) {
        const int sc_r = tid >> 1;  // 0..31
        const int sc_h = tid & 1;   // 0..1
        const int64_t sc_cidx = smem.s_cidx_next[sc_r];
        if (sc_cidx >= 0) {
          sa_cp_async16_cg(&smem.s_sc[sc_r][sc_h * 16],
                           COMP_SCALES + sc_cidx * 32 + sc_h * 16);
        } else {
          *reinterpret_cast<uint4*>(&smem.s_sc[sc_r][sc_h * 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      sa_cp_async_commit();
      return cb;
    }
    return -1;
  };

  // Phase A: Causal Sliding Window (WIN = 128, up to 4 x BN=32 tiles).
  const int64_t win_floor = q_pos - 127;
  const int64_t k_start = (wlo > win_floor) ? wlo : win_floor;
  const int n_win = (q_pos >= k_start) ? static_cast<int>(q_pos - k_start + 1) : 0;
  const int n_wblk = (n_win + 31) >> 5;
  const int w_row_base = tid >> 6;  // 0..3
  const int w_c8 = tid & 63;        // 0..63
  int cur_cb = -1;
  bool started_comp_prefetch = false;

  for (int wb = 0; wb < n_wblk; ++wb) {
    if (tid < 32) {
      const int64_t kp = k_start + static_cast<int64_t>(wb * 32 + tid);
      const int64_t src_row = kp - wlo;
      const bool valid = (kp <= q_pos) && (src_row >= 0) && (src_row < wsrc_rows);
      smem.s_kvalid[tid] = valid ? 1u : 0u;
    }
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
      const int j = rr * 4 + w_row_base;
      const int64_t kp = k_start + static_cast<int64_t>(wb * 32 + j);
      const int64_t src_row = kp - wlo;
      const bool valid = (kp <= q_pos) && (src_row >= 0) && (src_row < wsrc_rows);
      smem.s_kv[j][w_c8 ^ (j & 7)] =
          valid ? __ldg(WSRC + src_row * 64 + w_c8) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    // Overlap the FIRST compressed FP4 tile prefetch behind the LAST window tile's TC MMA!
    if (has_comp && wb + 1 == n_wblk) {
      cur_cb = find_and_prefetch_fp4(0);
      started_comp_prefetch = true;
    }
    process_kv_tile();
  }

  // Phase B: Software-Pipelined Compressed FP4 KV (split-half E2M1 [n_comp, 256] + E4M3FN [n_comp, 32]).
  if (has_comp) {
    if (!started_comp_prefetch) {
      cur_cb = find_and_prefetch_fp4(0);
    }
    const int u_r0 = tid >> 4;   // 0..15
    const int u_g16 = tid & 15;  // 0..15 (16B = 16 lo dims + 16 hi dims = 2 uint4s each)

    while (cur_cb >= 0) {
      sa_cp_async_wait_all();
      __syncthreads();

      if (tid < 32) {
        smem.s_kvalid[tid] = smem.s_kvalid_next[tid];
      }
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int j = p * 16 + u_r0;
        const int swz_m = j & 7;
        const int c8_lo = u_g16 * 2;
        const int c8_hi = 32 + u_g16 * 2;
        if (smem.s_kvalid_next[j] != 0u) {
          const uint4 raw16 = *reinterpret_cast<const uint4*>(&smem.s_fp4[j][u_g16 * 16]);
          const float sc_lo = sa_e4m3fn_to_f32(smem.s_sc[j][u_g16]);
          const float sc_hi = sa_e4m3fn_to_f32(smem.s_sc[j][16 + u_g16]);

          const uint32_t w0 = raw16.x;
          const uint32_t w1 = raw16.y;
          const uint32_t w2 = raw16.z;
          const uint32_t w3 = raw16.w;

          const uint4 v_lo0 = make_uint4(
              sa_e2m1_pair_to_bf16x2((w0 & 0x0Fu) | (((w0 >> 8) & 0x0Fu) << 4), sc_lo),
              sa_e2m1_pair_to_bf16x2(((w0 >> 16) & 0x0Fu) | (((w0 >> 24) & 0x0Fu) << 4), sc_lo),
              sa_e2m1_pair_to_bf16x2((w1 & 0x0Fu) | (((w1 >> 8) & 0x0Fu) << 4), sc_lo),
              sa_e2m1_pair_to_bf16x2(((w1 >> 16) & 0x0Fu) | (((w1 >> 24) & 0x0Fu) << 4), sc_lo));
          const uint4 v_lo1 = make_uint4(
              sa_e2m1_pair_to_bf16x2((w2 & 0x0Fu) | (((w2 >> 8) & 0x0Fu) << 4), sc_lo),
              sa_e2m1_pair_to_bf16x2(((w2 >> 16) & 0x0Fu) | (((w2 >> 24) & 0x0Fu) << 4), sc_lo),
              sa_e2m1_pair_to_bf16x2((w3 & 0x0Fu) | (((w3 >> 8) & 0x0Fu) << 4), sc_lo),
              sa_e2m1_pair_to_bf16x2(((w3 >> 16) & 0x0Fu) | (((w3 >> 24) & 0x0Fu) << 4), sc_lo));

          const uint4 v_hi0 = make_uint4(
              sa_e2m1_pair_to_bf16x2(((w0 >> 4) & 0x0Fu) | ((w0 >> 8) & 0xF0u), sc_hi),
              sa_e2m1_pair_to_bf16x2(((w0 >> 20) & 0x0Fu) | ((w0 >> 24) & 0xF0u), sc_hi),
              sa_e2m1_pair_to_bf16x2(((w1 >> 4) & 0x0Fu) | ((w1 >> 8) & 0xF0u), sc_hi),
              sa_e2m1_pair_to_bf16x2(((w1 >> 20) & 0x0Fu) | ((w1 >> 24) & 0xF0u), sc_hi));
          const uint4 v_hi1 = make_uint4(
              sa_e2m1_pair_to_bf16x2(((w2 >> 4) & 0x0Fu) | ((w2 >> 8) & 0xF0u), sc_hi),
              sa_e2m1_pair_to_bf16x2(((w2 >> 20) & 0x0Fu) | ((w2 >> 24) & 0xF0u), sc_hi),
              sa_e2m1_pair_to_bf16x2(((w3 >> 4) & 0x0Fu) | ((w3 >> 8) & 0xF0u), sc_hi),
              sa_e2m1_pair_to_bf16x2(((w3 >> 20) & 0x0Fu) | ((w3 >> 24) & 0xF0u), sc_hi));

          smem.s_kv[j][(c8_lo + 0) ^ swz_m] = v_lo0;
          smem.s_kv[j][(c8_lo + 1) ^ swz_m] = v_lo1;
          smem.s_kv[j][(c8_hi + 0) ^ swz_m] = v_hi0;
          smem.s_kv[j][(c8_hi + 1) ^ swz_m] = v_hi1;
        } else {
          smem.s_kv[j][(c8_lo + 0) ^ swz_m] = make_uint4(0u, 0u, 0u, 0u);
          smem.s_kv[j][(c8_lo + 1) ^ swz_m] = make_uint4(0u, 0u, 0u, 0u);
          smem.s_kv[j][(c8_hi + 0) ^ swz_m] = make_uint4(0u, 0u, 0u, 0u);
          smem.s_kv[j][(c8_hi + 1) ^ swz_m] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();  // Done reading s_fp4/s_sc/s_kvalid_next and writing s_kv/s_kvalid.

      const int next_cb = find_and_prefetch_fp4(cur_cb + 1);
      process_kv_tile();
      cur_cb = next_cb;
    }
  }

  // Epilogue: Normalize by 1/l, apply fused inverse RoPE on Warp 7 (dims 448..511), store BF16.
  const float inv_l0 = (smem.l[gid] > 0.0f) ? (1.0f / smem.l[gid]) : 0.0f;
  const float inv_l1 = (smem.l[gid + 8] > 0.0f) ? (1.0f / smem.l[gid + 8]) : 0.0f;
  __nv_bfloat16* out_row =
      OUT + static_cast<int64_t>(r) * static_cast<int64_t>(h_stride) * 512;
  const bool do_inv_rope = (wid == 7) && (COS != nullptr) && (SIN != nullptr);

#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    float v0 = o_acc[ni][0] * inv_l0;
    float v1 = o_acc[ni][1] * inv_l0;
    float v2 = o_acc[ni][2] * inv_l1;
    float v3 = o_acc[ni][3] * inv_l1;
    if (do_inv_rope) {
      const int64_t t = q_pos * 32 + static_cast<int64_t>(ni * 4 + t4);
      const float c = __ldg(COS + t);
      const float s = -__ldg(SIN + t);  // inverse = true
      const float r0 = fmaf(v0, c, -v1 * s);
      const float r1 = fmaf(v1, c, v0 * s);
      const float r2 = fmaf(v2, c, -v3 * s);
      const float r3 = fmaf(v3, c, v2 * s);
      v0 = r0;
      v1 = r1;
      v2 = r2;
      v3 = r3;
    }
    const int d_col = wid * 64 + ni * 8 + 2 * t4;
    *reinterpret_cast<uint32_t*>(out_row + gid * 512 + d_col) = sa_pack_bf16x2(v0, v1);
    *reinterpret_cast<uint32_t*>(out_row + (gid + 8) * 512 + d_col) = sa_pack_bf16x2(v2, v3);
  }
}

}  // namespace

int launch_fill_iota_step_i64(uint64_t out_i64, int64_t start, int64_t step, size_t n,
                              Stream stream) {
  if (n == 0) return 0;
  k_fill_iota_step_i64<<<blk_cap(n, 256), 256, 0, stream>>>(
      reinterpret_cast<int64_t*>(out_i64), start, step, static_cast<uint64_t>(n));
  return static_cast<int>(cudaGetLastError());
}

int launch_fill_ring_idx_i64(uint64_t out_i64, int64_t start, int64_t mod_n, size_t n,
                             Stream stream) {
  if (n == 0 || mod_n <= 0) return 0;
  k_fill_ring_idx_i64<<<blk_cap(n, 256), 256, 0, stream>>>(
      reinterpret_cast<int64_t*>(out_i64), start, mod_n, static_cast<uint64_t>(n));
  return static_cast<int>(cudaGetLastError());
}

bool dsv41_ops_device_is_sm120() {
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

int launch_repack_idx_k_mxfp4(uint64_t k_codes_u8, uint64_t k_mxfp4_out_u8, size_t n_keys,
                              Stream stream) {
  if (n_keys == 0) return 0;
  const uint32_t grid = static_cast<uint32_t>((n_keys * 32 + 255) / 256);
  k_repack_idx_k_mxfp4<<<grid, 256, 0, stream>>>(reinterpret_cast<const uint8_t*>(k_codes_u8),
                                                 reinterpret_cast<uint8_t*>(k_mxfp4_out_u8),
                                                 static_cast<int>(n_keys));
  return static_cast<int>(cudaGetLastError());
}

int launch_mxfp4_index_score_sm120(uint64_t q_bf16, uint64_t k_mxfp4_u8, uint64_t k_scales_u8,
                                   uint64_t wt_bf16, uint64_t vis_i64, uint64_t out_buf,
                                   uint64_t tmax_i64, uint64_t scratch_q4_u8,
                                   uint64_t scratch_qs_u8, size_t rows, size_t n_keys,
                                   bool keyed, bool has_tmax, Stream stream) {
  if (rows == 0 || n_keys == 0) return 0;
  const int total_heads = static_cast<int>(rows * 32);
  k_quant_idx_q_mxfp4<<<static_cast<uint32_t>((total_heads + 7) / 8), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16), reinterpret_cast<uint16_t*>(scratch_q4_u8),
      reinterpret_cast<uint8_t*>(scratch_qs_u8), total_heads);
  const int nt = static_cast<int>((n_keys + 63) / 64);
  dim3 grid(static_cast<uint32_t>(nt), static_cast<uint32_t>((rows + 3) / 4));
  if (keyed && has_tmax) {
    k_mxfp4_index_score_sm120<true, true><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(scratch_q4_u8),
        reinterpret_cast<const uint8_t*>(scratch_qs_u8),
        reinterpret_cast<const uint32_t*>(k_mxfp4_u8),
        reinterpret_cast<const uint32_t*>(k_scales_u8),
        reinterpret_cast<const __nv_bfloat16*>(wt_bf16),
        reinterpret_cast<const int64_t*>(vis_i64), reinterpret_cast<void*>(out_buf),
        reinterpret_cast<int64_t*>(tmax_i64), static_cast<int>(rows), static_cast<int>(n_keys), nt);
  } else if (keyed) {
    k_mxfp4_index_score_sm120<true, false><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(scratch_q4_u8),
        reinterpret_cast<const uint8_t*>(scratch_qs_u8),
        reinterpret_cast<const uint32_t*>(k_mxfp4_u8),
        reinterpret_cast<const uint32_t*>(k_scales_u8),
        reinterpret_cast<const __nv_bfloat16*>(wt_bf16),
        reinterpret_cast<const int64_t*>(vis_i64), reinterpret_cast<void*>(out_buf), nullptr,
        static_cast<int>(rows), static_cast<int>(n_keys), nt);
  } else {
    k_mxfp4_index_score_sm120<false, false><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(scratch_q4_u8),
        reinterpret_cast<const uint8_t*>(scratch_qs_u8),
        reinterpret_cast<const uint32_t*>(k_mxfp4_u8),
        reinterpret_cast<const uint32_t*>(k_scales_u8),
        reinterpret_cast<const __nv_bfloat16*>(wt_bf16),
        reinterpret_cast<const int64_t*>(vis_i64), reinterpret_cast<void*>(out_buf), nullptr,
        static_cast<int>(rows), static_cast<int>(n_keys), nt);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_oea_prune_pick(uint64_t pick_i32, uint64_t wts_f32, size_t rows, size_t slots,
                          size_t top_k, int min_k, float cum_thresh, bool renorm, Stream stream) {
  if (rows == 0 || top_k == 0 || top_k > slots || top_k > 16) return 0;
  constexpr uint32_t kThreads = 64;
  const uint32_t grid = static_cast<uint32_t>((rows + kThreads - 1) / kThreads);
  k_oea_prune_pick<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<int32_t*>(pick_i32), reinterpret_cast<float*>(wts_f32),
      static_cast<int>(rows), static_cast<int>(slots), static_cast<int>(top_k), min_k, cum_thresh,
      renorm ? 1 : 0);
  return static_cast<int>(cudaGetLastError());
}

int launch_dsv41_sparse_attn_prefill_sm120(
    uint64_t q_bf16, uint64_t wsrc_bf16, uint64_t wlo_i64, uint64_t comp_codes_u8,
    uint64_t comp_scales_u8, uint64_t idx_i64, uint64_t pos_i64, uint64_t sink_f32,
    uint64_t cos_f32, uint64_t sin_f32, uint64_t out_bf16, float scale, size_t rows,
    size_t h_stride, size_t wsrc_rows, size_t n_idx, Stream stream) {
  if (rows == 0) return 0;
  static int configured_dev[64] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
  if (dev >= 64 || configured_dev[dev] == 0) {
    const cudaError_t attr_rc = cudaFuncSetAttribute(
        k_dsv41_sparse_attn_prefill_sm120, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(SparseAttnPrefillSmem)));
    if (attr_rc != cudaSuccess) return static_cast<int>(attr_rc);
    if (dev < 64) configured_dev[dev] = 1;
  }
  k_dsv41_sparse_attn_prefill_sm120<<<static_cast<uint32_t>(rows), 256,
                                      sizeof(SparseAttnPrefillSmem), stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16), reinterpret_cast<const uint4*>(wsrc_bf16),
      reinterpret_cast<const int64_t*>(wlo_i64), reinterpret_cast<const uint8_t*>(comp_codes_u8),
      reinterpret_cast<const uint8_t*>(comp_scales_u8), reinterpret_cast<const int64_t*>(idx_i64),
      reinterpret_cast<const int64_t*>(pos_i64), reinterpret_cast<const float*>(sink_f32),
      reinterpret_cast<const float*>(cos_f32), reinterpret_cast<const float*>(sin_f32),
      reinterpret_cast<__nv_bfloat16*>(out_bf16), scale, static_cast<int>(rows),
      static_cast<int>(h_stride), static_cast<int>(wsrc_rows), static_cast<int>(n_idx));
  return static_cast<int>(cudaGetLastError());
}

}  // namespace bf::dsv41
