// Exact Blackwell CUDA helper kernels for DeepSeek-V4.1 (ops.zig + exact.zig).
#include "blackfold/dsv41_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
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

__global__ void k_scatter_pair_rows_f32(const float* __restrict__ src0,
                                        const float* __restrict__ src1,
                                        const int64_t* __restrict__ idx, float* __restrict__ dst0,
                                        float* __restrict__ dst1, int elems, int rows) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int64_t dst_row = idx[r];
  const int n4 = elems >> 2;
  const auto* s0 = reinterpret_cast<const float4*>(src0 + static_cast<int64_t>(r) * elems);
  const auto* s1 = reinterpret_cast<const float4*>(src1 + static_cast<int64_t>(r) * elems);
  auto* d0 = reinterpret_cast<float4*>(dst0 + dst_row * elems);
  auto* d1 = reinterpret_cast<float4*>(dst1 + dst_row * elems);
  for (int j = threadIdx.x; j < n4; j += blockDim.x) {
    d0[j] = s0[j];
    d1[j] = s1[j];
  }
}

// Fused gather(raw_kv, raw_score) + exact_compress2 + rmsnorm for ratio==2 decode compressor.
// Eliminates 4 intermediate kernel launches and rd.kvg / rd.sg / rd.lat2 DRAM traffic.
__global__ void k_gather_compress2_rmsnorm(const float* __restrict__ raw_kv,
                                           const float* __restrict__ raw_score,
                                           const int64_t* __restrict__ gi,
                                           const __nv_bfloat16* __restrict__ norm_w,
                                           __nv_bfloat16* __restrict__ out, int rows, int hd,
                                           float eps) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int64_t r0 = gi[r * 2];
  const int64_t r1 = gi[r * 2 + 1];
  const float* kv0 = raw_kv + r0 * hd;
  const float* kv1 = raw_kv + r1 * hd;
  const float* sc0 = raw_score + r0 * hd;
  const float* sc1 = raw_score + r1 * hd;

  float vals[4];
  int nv = 0;
  float sq = 0.0f;
  for (int c = tid; c < hd; c += 256) {
    const float s0 = sc0[c];
    const float s1 = sc1[c];
    const float m = fmaxf(s0, s1);
    const float e0 = expf(__fsub_rn(s0, m));
    const float e1 = expf(__fsub_rn(s1, m));
    const float sum = __fadd_rn(e0, e1);
    const float y = __fadd_rn(__fmul_rn(kv0[c], __fdiv_rn(e0, sum)),
                              __fmul_rn(kv1[c], __fdiv_rn(e1, sum)));
    // Match exact_compress2 BF16 intermediate quantization before RMSNorm.
    const float yb = __bfloat162float(__float2bfloat16_rn(y));
    vals[nv++] = yb;
    sq = __fadd_rn(sq, __fmul_rn(yb, yb));
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    sq = __fadd_rn(sq, __shfl_down_sync(0xffffffffu, sq, off));
  }
  __shared__ float wsum[8];
  if (lane == 0) wsum[warp] = sq;
  __syncthreads();
  float tot = (tid < 8) ? wsum[tid] : 0.0f;
  if (warp == 0) {
    for (int off = 4; off > 0; off >>= 1) {
      tot = __fadd_rn(tot, __shfl_down_sync(0xffffffffu, tot, off));
    }
    if (lane == 0) wsum[0] = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / static_cast<float>(hd)), eps));
  }
  __syncthreads();
  const float inv = wsum[0];
  __nv_bfloat16* o = out + static_cast<int64_t>(r) * hd;
  int idx = 0;
  for (int c = tid; c < hd; c += 256) {
    const float y = __fmul_rn(vals[idx++], inv);
    o[c] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(norm_w[c]), y));
  }
}

// Fused parallel Q-RMSNorm + KV-RMSNorm-RoPE-RingStore for decode attention (grid=(2, R), 256t).
// blockIdx.x == 0: RMSNorm(qa[r, 0..q_dim)) -> qr[r, 0..q_dim)
// blockIdx.x == 1: RMSNorm(ykv[r, 0..hd)) + BF16 round + tail RoPE -> kout[r] & ring[slots[r]]
__global__ void __launch_bounds__(256)
k_q_kv_norm_rope(const __nv_bfloat16* __restrict__ qa, const __nv_bfloat16* __restrict__ q_norm,
                 __nv_bfloat16* __restrict__ qr, int q_dim,
                 const __nv_bfloat16* __restrict__ ykv, const __nv_bfloat16* __restrict__ kv_norm,
                 const float* __restrict__ cos_t, const float* __restrict__ sin_t,
                 const int64_t* __restrict__ pos, __nv_bfloat16* __restrict__ ring,
                 int64_t ring_total_rows, const int64_t* __restrict__ slots,
                 __nv_bfloat16* __restrict__ kout, int hd, int rd_dim, int rows, float eps) {
  const int r = static_cast<int>(blockIdx.y);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float wsum[8];

  if (blockIdx.x == 0) {
    const __nv_bfloat16* x = qa + static_cast<int64_t>(r) * q_dim;
    __nv_bfloat16* o = qr + static_cast<int64_t>(r) * q_dim;
    float sq = 0.0f;
    for (int c = tid; c < q_dim; c += 256) {
      const float v = __bfloat162float(x[c]);
      sq = __fadd_rn(sq, __fmul_rn(v, v));
    }
    for (int off = 16; off > 0; off >>= 1) sq = __fadd_rn(sq, __shfl_down_sync(0xffffffffu, sq, off));
    if (lane == 0) wsum[warp] = sq;
    __syncthreads();
    float tot = (tid < 8) ? wsum[tid] : 0.0f;
    if (warp == 0) {
      for (int off = 4; off > 0; off >>= 1) tot = __fadd_rn(tot, __shfl_down_sync(0xffffffffu, tot, off));
      if (lane == 0) wsum[0] = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / static_cast<float>(q_dim)), eps));
    }
    __syncthreads();
    const float inv = wsum[0];
    for (int c = tid; c < q_dim; c += 256) {
      const float y = __fmul_rn(__bfloat162float(x[c]), inv);
      o[c] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(q_norm[c]), y));
    }
    return;
  }

  // blockIdx.x == 1: KV RMSNorm + RoPE + RingStore (hd <= 1024)
  const __nv_bfloat16* x = ykv + static_cast<int64_t>(r) * hd;
  __shared__ __nv_bfloat16 s_kv[1024];
  float sq = 0.0f;
  for (int c = tid; c < hd; c += 256) {
    const float v = __bfloat162float(x[c]);
    sq = __fadd_rn(sq, __fmul_rn(v, v));
  }
  for (int off = 16; off > 0; off >>= 1) sq = __fadd_rn(sq, __shfl_down_sync(0xffffffffu, sq, off));
  if (lane == 0) wsum[warp] = sq;
  __syncthreads();
  float tot = (tid < 8) ? wsum[tid] : 0.0f;
  if (warp == 0) {
    for (int off = 4; off > 0; off >>= 1) tot = __fadd_rn(tot, __shfl_down_sync(0xffffffffu, tot, off));
    if (lane == 0) wsum[0] = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / static_cast<float>(hd)), eps));
  }
  __syncthreads();
  const float inv = wsum[0];
  for (int c = tid; c < hd; c += 256) {
    const float y = __fmul_rn(__bfloat162float(x[c]), inv);
    s_kv[c] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(kv_norm[c]), y));
  }
  __syncthreads();
  const int half = rd_dim >> 1;
  if (tid < half) {
    const int off = hd - rd_dim + 2 * tid;
    const float a = __bfloat162float(s_kv[off]);
    const float b = __bfloat162float(s_kv[off + 1]);
    const int64_t tp = pos[r] * half + tid;
    const float cs = cos_t[tp];
    const float sn = sin_t[tp];
    s_kv[off] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(a, cs), __fmul_rn(b, sn)));
    s_kv[off + 1] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(a, sn), __fmul_rn(b, cs)));
  }
  __syncthreads();
  __nv_bfloat16* ko = kout + static_cast<int64_t>(r) * hd;
  const int64_t sl = slots[r];
  __nv_bfloat16* ro = (sl >= 0 && sl < ring_total_rows) ? (ring + sl * hd) : nullptr;
  for (int c = tid; c < hd; c += 256) {
    const __nv_bfloat16 v = s_kv[c];
    ko[c] = v;
    if (ro != nullptr) ro[c] = v;
  }
}

__global__ void __launch_bounds__(256)
k_rope_heads_bf16(__nv_bfloat16* __restrict__ X, int64_t h_stride, const float* __restrict__ cos_t,
                  const float* __restrict__ sin_t, const int64_t* __restrict__ pos, int rows, int h,
                  int hd, int rd_dim, int inverse) {
  const int r = static_cast<int>(blockIdx.y);
  const int hi = static_cast<int>(blockIdx.x);
  const int half = rd_dim >> 1;
  const int j = static_cast<int>(threadIdx.x);
  if (r >= rows || hi >= h || j >= half) return;
  const int64_t tp = pos[r] * half + j;
  const float cs = cos_t[tp];
  const float sn = inverse ? -sin_t[tp] : sin_t[tp];
  __nv_bfloat16* p = X + (static_cast<int64_t>(r) * h_stride + hi) * hd + (hd - rd_dim) + 2 * j;
  const float a = __bfloat162float(p[0]);
  const float b = __bfloat162float(p[1]);
  p[0] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(a, cs), __fmul_rn(b, sn)));
  p[1] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(a, sn), __fmul_rn(b, cs)));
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

// Fast 6-pass 11-bit radix top-k over unsigned 64-bit keys (with optional causal `vis` row cap).
// Early-exits as soon as the k-th bucket is exact (typically 2 passes vs 8 in 8-bit radix),
// skips histogram entirely when n_eff <= k, and uses 512 threads/block (8 KB smem) for high occupancy.
__global__ void __launch_bounds__(512, 2)
    k_topk_i64(const long long* __restrict__ keys, long long ks, int n, int k,
               const long long* __restrict__ vis, long long* __restrict__ top) {
  __shared__ unsigned int hist[2048];
  __shared__ unsigned int chunk_sums[32];
  __shared__ unsigned long long prefix_s, mask_s;
  __shared__ int want_s, count_s, done_s;
  const long long* row = keys + static_cast<long long>(blockIdx.x) * ks;
  long long* out = top + static_cast<long long>(blockIdx.x) * k;

  int n_eff = n;
  if (vis != nullptr) {
    const long long v = vis[blockIdx.x];
    if (v < static_cast<long long>(n_eff)) n_eff = (v > 0) ? static_cast<int>(v) : 0;
  }
  if (n_eff <= k) {
    const int lim = (k < n) ? k : n;
    for (int i = threadIdx.x; i < lim; i += blockDim.x) out[i] = row[i];
    return;
  }

  if (threadIdx.x == 0) {
    prefix_s = 0;
    mask_s = 0;
    want_s = k;
    count_s = 0;
    done_s = 0;
  }
  __syncthreads();

  constexpr int kShifts[6] = {53, 42, 31, 20, 10, 0};
  constexpr unsigned long long kMasks[6] = {2047ull, 2047ull, 2047ull, 2047ull, 1023ull, 1023ull};
  constexpr int kBins[6] = {2048, 2048, 2048, 2048, 1024, 1024};

  for (int p = 0; p < 6; ++p) {
    const int nbins = kBins[p];
    const int sh = kShifts[p];
    const unsigned long long bm = kMasks[p];
    for (int b = threadIdx.x; b < nbins; b += blockDim.x) hist[b] = 0u;
    __syncthreads();

    const unsigned long long prefix = prefix_s, mask = mask_s;
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) {
      const unsigned long long u = static_cast<unsigned long long>(row[i]) ^ 0x8000000000000000ull;
      if ((u & mask) == prefix) atomicAdd(&hist[(u >> sh) & bm], 1u);
    }
    __syncthreads();

    // Parallel chunk reduction (32 chunks of 64 or 32 bins) so thread 0 scans <= 64 bins.
    const int chunk_sz = nbins >> 5;
    if (threadIdx.x < 32) {
      unsigned int s = 0;
      const int base = threadIdx.x * chunk_sz;
      for (int j = 0; j < chunk_sz; ++j) s += hist[base + j];
      chunk_sums[threadIdx.x] = s;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      int want = want_s;
      int ch = 31;
      for (; ch > 0; --ch) {
        const int cs = static_cast<int>(chunk_sums[ch]);
        if (cs >= want) break;
        want -= cs;
      }
      int b = (ch + 1) * chunk_sz - 1;
      const int b_lo = ch * chunk_sz;
      for (; b > b_lo; --b) {
        const int hb = static_cast<int>(hist[b]);
        if (hb >= want) break;
        want -= hb;
      }
      prefix_s = prefix | (static_cast<unsigned long long>(b) << sh);
      mask_s = mask | (bm << sh);
      if (static_cast<int>(hist[b]) == want) done_s = 1;
      want_s = want;
    }
    __syncthreads();
    if (done_s) break;
  }

  const unsigned long long kth = prefix_s;
  if (done_s) {
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) {
      const unsigned long long u = static_cast<unsigned long long>(row[i]) ^ 0x8000000000000000ull;
      if (u >= kth) {
        const int at = atomicAdd(&count_s, 1);
        if (at < k) out[at] = row[i];
      }
    }
    return;
  }
  for (int i = threadIdx.x; i < n_eff; i += blockDim.x) {
    const unsigned long long u = static_cast<unsigned long long>(row[i]) ^ 0x8000000000000000ull;
    if (u > kth) out[atomicAdd(&count_s, 1)] = row[i];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < n_eff; i += blockDim.x) {
    const unsigned long long u = static_cast<unsigned long long>(row[i]) ^ 0x8000000000000000ull;
    if (u == kth) {
      const int at = atomicAdd(&count_s, 1);
      if (at < k) out[at] = row[i];
    }
  }
}

__global__ void __launch_bounds__(512, 2)
    k_topk_indices(const float* __restrict__ score, long long ss, int n, int k,
                   const long long* __restrict__ vis, long long* __restrict__ out) {
  __shared__ unsigned int hist[2048];
  __shared__ unsigned int chunk_sums[32];
  __shared__ unsigned long long prefix_s, mask_s;
  __shared__ int want_s, count_s, done_s;
  __shared__ long long cols[2048];
  const float* row = score + static_cast<long long>(blockIdx.x) * ss;
  const long long v = vis[blockIdx.x];
  long long* o = out + static_cast<long long>(blockIdx.x) * k;

  int n_eff = (v < static_cast<long long>(n)) ? static_cast<int>(v) : n;
  if (n_eff < 0) n_eff = 0;
  if (n_eff <= k) {
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
      o[i] = (i < n_eff) ? static_cast<long long>(i) : -1ll;
    }
    return;
  }

  if (threadIdx.x == 0) {
    prefix_s = 0;
    mask_s = 0;
    want_s = k;
    count_s = 0;
    done_s = 0;
  }
  __syncthreads();

  constexpr int kShifts[6] = {53, 42, 31, 20, 10, 0};
  constexpr unsigned long long kMasks[6] = {2047ull, 2047ull, 2047ull, 2047ull, 1023ull, 1023ull};
  constexpr int kBins[6] = {2048, 2048, 2048, 2048, 1024, 1024};

  for (int p = 0; p < 6; ++p) {
    const int nbins = kBins[p];
    const int sh = kShifts[p];
    const unsigned long long bm = kMasks[p];
    for (int b = threadIdx.x; b < nbins; b += blockDim.x) hist[b] = 0u;
    __syncthreads();

    const unsigned long long prefix = prefix_s, mask = mask_s;
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) {
      const unsigned long long u = score_key(row[i], i);
      if ((u & mask) == prefix) atomicAdd(&hist[(u >> sh) & bm], 1u);
    }
    __syncthreads();

    const int chunk_sz = nbins >> 5;
    if (threadIdx.x < 32) {
      unsigned int s = 0;
      const int base = threadIdx.x * chunk_sz;
      for (int j = 0; j < chunk_sz; ++j) s += hist[base + j];
      chunk_sums[threadIdx.x] = s;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      int want = want_s;
      int ch = 31;
      for (; ch > 0; --ch) {
        const int cs = static_cast<int>(chunk_sums[ch]);
        if (cs >= want) break;
        want -= cs;
      }
      int b = (ch + 1) * chunk_sz - 1;
      const int b_lo = ch * chunk_sz;
      for (; b > b_lo; --b) {
        const int hb = static_cast<int>(hist[b]);
        if (hb >= want) break;
        want -= hb;
      }
      prefix_s = prefix | (static_cast<unsigned long long>(b) << sh);
      mask_s = mask | (bm << sh);
      if (static_cast<int>(hist[b]) == want) done_s = 1;
      want_s = want;
    }
    __syncthreads();
    if (done_s) break;
  }

  const unsigned long long kth = prefix_s;
  if (done_s) {
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) {
      if (score_key(row[i], i) >= kth) {
        const int at = atomicAdd(&count_s, 1);
        if (at < k) cols[at] = i;
      }
    }
  } else {
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) {
      if (score_key(row[i], i) > kth) {
        const int at = atomicAdd(&count_s, 1);
        if (at < k) cols[at] = i;
      }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) {
      if (score_key(row[i], i) == kth) {
        const int at = atomicAdd(&count_s, 1);
        if (at < k) cols[at] = i;
      }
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
  for (int i = threadIdx.x; i < k; i += blockDim.x) o[i] = (cols[i] < v) ? cols[i] : -1;
}

__global__ void __launch_bounds__(512, 2)
    k_topk_finish_i64(const long long* __restrict__ top, const long long* __restrict__ vis,
                      long long* __restrict__ out, int k) {
  __shared__ long long cols[1024];
  const int r = static_cast<int>(blockIdx.x);
  const long long v = vis[r];
  const long long* in_row = top + static_cast<long long>(r) * k;
  long long* o = out + static_cast<long long>(r) * k;

  int p = 1;
  while (p < k) p <<= 1;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    const unsigned int col =
        0xFFFFFFFFu - static_cast<unsigned int>(static_cast<unsigned long long>(in_row[i]) & 0xFFFFFFFFull);
    const long long c = static_cast<long long>(col);
    cols[i] = (c < v) ? c : 0x7FFFFFFFFFFFFFFFll;
  }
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
  for (int i = threadIdx.x; i < k; i += blockDim.x) o[i] = (cols[i] < v) ? cols[i] : -1ll;
}

__global__ void __launch_bounds__(256)
    k_gather_tiles_i64(const long long* __restrict__ keys, long long ks,
                       const long long* __restrict__ tpos, long long* __restrict__ cand,
                       int n, int k) {
  const int r = static_cast<int>(blockIdx.y);
  const int t = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 6);
  const int j = static_cast<int>(threadIdx.x) & 63;
  if (t >= k) return;
  const long long col = tpos[static_cast<long long>(r) * k + t];
  const long long base = (col >= 0) ? (col & ~63ll) : -1ll;
  const long long idx = base + j;
  const long long val = (base >= 0 && idx < static_cast<long long>(n))
                            ? keys[static_cast<long long>(r) * ks + idx]
                            : (-9223372036854775807ll - 1ll);
  cand[(static_cast<long long>(r) * k + t) * 64ll + j] = val;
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

__global__ void __launch_bounds__(1024)
k_local_argmax_rows_f32(const float* __restrict__ logits, uint64_t ld, int n,
                        float* __restrict__ out_pair) {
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
    const uint32_t out_i = (bi == 0x7fffffff) ? 0x7fffffffu : static_cast<uint32_t>(bi);
    out_pair[blockIdx.x * 2 + 0] = (bi == 0x7fffffff) ? ninf : bv;
    out_pair[blockIdx.x * 2 + 1] = __uint_as_float(out_i);
  }
}

__device__ __forceinline__ float dot_bf16_u4_f32(const uint4& a, const uint4& b, float acc) {
  auto d2 = [](uint32_t u, uint32_t v, float s) -> float {
    const float a0 = __uint_as_float((u & 0xFFFFu) << 16);
    const float a1 = __uint_as_float(u & 0xFFFF0000u);
    const float b0 = __uint_as_float((v & 0xFFFFu) << 16);
    const float b1 = __uint_as_float(v & 0xFFFF0000u);
    return fmaf(a1, b1, fmaf(a0, b0, s));
  };
  acc = d2(a.x, b.x, acc);
  acc = d2(a.y, b.y, acc);
  acc = d2(a.z, b.z, acc);
  acc = d2(a.w, b.w, acc);
  return acc;
}

__global__ void __launch_bounds__(1024)
k_local_argmax_refine_bf16(const float* __restrict__ logits, uint64_t ld, int n,
                           const __nv_bfloat16* __restrict__ x_bf16, uint64_t ldx,
                           const __nv_bfloat16* __restrict__ w_bf16, int d,
                           float* __restrict__ out_pair) {
  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* row = logits + uint64_t(r) * ld;
  const float ninf = -__int_as_float(0x7f800000);

  // Stage 1: Each thread finds its top-2 across stride-1024; each of 32 warps extracts top-2 (64 cands).
  float bv1 = ninf, bv2 = ninf;
  int bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int i = tid; i < n; i += 1024) {
    const float v = row[i];
    if (v != v) continue;
    if (v > bv1 || (v == bv1 && i < bi1)) {
      bv2 = bv1;
      bi2 = bi1;
      bv1 = v;
      bi1 = i;
    } else if (v > bv2 || (v == bv2 && i < bi2)) {
      bv2 = v;
      bi2 = i;
    }
  }
  float wv = bv1;
  int wi = bi1;
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
    const int oi = __shfl_down_sync(0xffffffffu, wi, off);
    if (ov > wv || (ov == wv && oi < wi)) {
      wv = ov;
      wi = oi;
    }
  }
  const int best1_i = __shfl_sync(0xffffffffu, wi, 0);
  __shared__ int scand[64];
  __shared__ float sval[64];
  if (lane == 0) scand[warp] = best1_i;

  float wv2 = (bi1 == best1_i) ? bv2 : bv1;
  int wi2 = (bi1 == best1_i) ? bi2 : bi1;
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, wv2, off);
    const int oi = __shfl_down_sync(0xffffffffu, wi2, off);
    if (ov > wv2 || (ov == wv2 && oi < wi2)) {
      wv2 = ov;
      wi2 = oi;
    }
  }
  if (lane == 0) scand[32 + warp] = wi2;

  // Load x_bf16[r, 0..d-1] into SMEM once (d <= 8192 -> <= 1024 uint4s = 16 KB).
  __shared__ uint4 sx[1024];
  const int d8 = d >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16 + uint64_t(r) * ldx);
  for (int k = tid; k < d8; k += 1024) sx[k] = x4[k];
  __syncthreads();

  // Stage 2: Exact FP32 dot product of 64 candidates against BF16 lm_head (2 passes x 32 warps).
  for (int pass = 0; pass < 2; ++pass) {
    const int cid = pass * 32 + warp;
    const int idx = scand[cid];
    if (idx >= 0 && idx < n) {
      const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + uint64_t(idx) * d);
      float acc = 0.0f;
      for (int k = lane; k < d8; k += 32) {
        acc = dot_bf16_u4_f32(sx[k], w4[k], acc);
      }
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
      }
      if (lane == 0) sval[cid] = acc;
    } else {
      if (lane == 0) sval[cid] = ninf;
    }
  }
  __syncthreads();

  // Stage 3: Warp 0 reduces all 64 exact BF16 candidate logits.
  if (warp != 0) return;
  float fv = sval[lane];
  int fi = scand[lane];
  const float fv2 = sval[32 + lane];
  const int fi2 = scand[32 + lane];
  if (fi2 < n && (fv2 > fv || (fv2 == fv && fi2 < fi))) {
    fv = fv2;
    fi = fi2;
  }
  if (fi >= n) {
    fv = ninf;
    fi = 0x7fffffff;
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, fv, off);
    const int oi = __shfl_down_sync(0xffffffffu, fi, off);
    if (ov > fv || (ov == fv && oi < fi)) {
      fv = ov;
      fi = oi;
    }
  }
  if (lane == 0) {
    const uint32_t out_i = (fi == 0x7fffffff) ? 0x7fffffffu : static_cast<uint32_t>(fi);
    out_pair[r * 2 + 0] = (fi == 0x7fffffff) ? ninf : fv;
    out_pair[r * 2 + 1] = __uint_as_float(out_i);
  }
}

__global__ void __launch_bounds__(1024)
k_local_argmax_refine_bf16_relax(const float* __restrict__ logits, uint64_t ld, int n,
                                 const __nv_bfloat16* __restrict__ x_bf16, uint64_t ldx,
                                 const __nv_bfloat16* __restrict__ w_bf16, int d,
                                 uint32_t rank, const int32_t* __restrict__ relax_drafts,
                                 float* __restrict__ out_quad) {
  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* row = logits + uint64_t(r) * ld;
  const float ninf = -__int_as_float(0x7f800000);

  // Stage 1: Each thread finds top-2 across stride-1024; 32 warps extract top-64 candidates.
  float bv1 = ninf, bv2 = ninf;
  int bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int i = tid; i < n; i += 1024) {
    const float v = row[i];
    if (v != v) continue;
    if (v > bv1 || (v == bv1 && i < bi1)) {
      bv2 = bv1;
      bi2 = bi1;
      bv1 = v;
      bi1 = i;
    } else if (v > bv2 || (v == bv2 && i < bi2)) {
      bv2 = v;
      bi2 = i;
    }
  }
  float wv = bv1;
  int wi = bi1;
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
    const int oi = __shfl_down_sync(0xffffffffu, wi, off);
    if (ov > wv || (ov == wv && oi < wi)) {
      wv = ov;
      wi = oi;
    }
  }
  const int best1_i = __shfl_sync(0xffffffffu, wi, 0);
  __shared__ int scand[64];
  __shared__ float sval[64];
  __shared__ float s_wsum[32];
  __shared__ float s_best_v;
  __shared__ int s_best_i;
  __shared__ float s_draft_v;
  if (lane == 0) scand[warp] = best1_i;

  float wv2 = (bi1 == best1_i) ? bv2 : bv1;
  int wi2 = (bi1 == best1_i) ? bi2 : bi1;
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, wv2, off);
    const int oi = __shfl_down_sync(0xffffffffu, wi2, off);
    if (ov > wv2 || (ov == wv2 && oi < wi2)) {
      wv2 = ov;
      wi2 = oi;
    }
  }
  if (lane == 0) scand[32 + warp] = wi2;

  __shared__ uint4 sx[1024];
  const int d8 = d >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16 + uint64_t(r) * ldx);
  for (int k = tid; k < d8; k += 1024) sx[k] = x4[k];
  __syncthreads();

  // Stage 2: Exact FP32 dot product of 64 candidates against BF16 lm_head.
  for (int pass = 0; pass < 2; ++pass) {
    const int cid = pass * 32 + warp;
    const int idx = scand[cid];
    if (idx >= 0 && idx < n) {
      const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + uint64_t(idx) * d);
      float acc = 0.0f;
      for (int k = lane; k < d8; k += 32) acc = dot_bf16_u4_f32(sx[k], w4[k], acc);
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
      if (lane == 0) sval[cid] = acc;
    } else {
      if (lane == 0) sval[cid] = ninf;
    }
  }
  // Exact BF16 dot product for the drafted token if owned by this rank's vocab shard.
  if (warp == 0) {
    const int32_t d_glob = (relax_drafts != nullptr) ? relax_drafts[r] : -1;
    const int64_t d_loc = static_cast<int64_t>(d_glob) - static_cast<int64_t>(rank) * n;
    if (d_glob >= 0 && d_loc >= 0 && d_loc < n) {
      const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + uint64_t(d_loc) * d);
      float acc = 0.0f;
      for (int k = lane; k < d8; k += 32) acc = dot_bf16_u4_f32(sx[k], w4[k], acc);
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
      if (lane == 0) s_draft_v = acc;
    } else {
      if (lane == 0) s_draft_v = ninf;
    }
  }
  __syncthreads();

  // Stage 3: Warp 0 reduces all 64 exact BF16 candidate logits.
  if (warp == 0) {
    float fv = sval[lane];
    int fi = scand[lane];
    const float fv2 = sval[32 + lane];
    const int fi2 = scand[32 + lane];
    if (fi2 < n && (fv2 > fv || (fv2 == fv && fi2 < fi))) {
      fv = fv2;
      fi = fi2;
    }
    if (fi >= n) {
      fv = ninf;
      fi = 0x7fffffff;
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, fv, off);
      const int oi = __shfl_down_sync(0xffffffffu, fi, off);
      if (ov > fv || (ov == fv && oi < fi)) {
        fv = ov;
        fi = oi;
      }
    }
    if (lane == 0) {
      s_best_v = (fi == 0x7fffffff) ? ninf : fv;
      s_best_i = fi;
    }
  }
  __syncthreads();

  // Stage 4: Fast L2-hot local sum_exp centered at s_best_v (skipped if no relaxation candidate).
  const int32_t d_glob = (relax_drafts != nullptr) ? relax_drafts[r] : -1;
  float loc_z = 1.0f;
  if (d_glob >= 0 && s_best_v > -1e20f) {
    const float mref = s_best_v;
    float psum = 0.0f;
    for (int i = tid; i < n; i += 1024) {
      const float v = row[i];
      if (v == v && v > mref - 20.0f) {
        psum += expf(fminf(v - mref, 0.0f));
      }
    }
    for (int off = 16; off > 0; off >>= 1) psum += __shfl_down_sync(0xffffffffu, psum, off);
    if (lane == 0) s_wsum[warp] = psum;
    __syncthreads();
    if (warp == 0) {
      float z = s_wsum[lane];
      for (int off = 16; off > 0; off >>= 1) z += __shfl_down_sync(0xffffffffu, z, off);
      if (lane == 0) loc_z = fmaxf(z, 1.0f);
    }
  }
  if (tid == 0) {
    const uint32_t out_i = (s_best_i == 0x7fffffff) ? 0x7fffffffu : static_cast<uint32_t>(s_best_i);
    out_quad[r * 4 + 0] = s_best_v;
    out_quad[r * 4 + 1] = __uint_as_float(out_i);
    out_quad[r * 4 + 2] = s_draft_v;
    out_quad[r * 4 + 3] = loc_z;
  }
}

__global__ void __launch_bounds__(256)
k_pack_route_u32(const int32_t* __restrict__ pick, const float* __restrict__ wts,
                 uint32_t* __restrict__ out_u32, size_t count) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint16_t p16 = static_cast<uint16_t>(static_cast<int16_t>(pick[i]));
  const uint16_t w16 = __bfloat16_as_ushort(__float2bfloat16_rn(wts[i]));
  out_u32[i] = (static_cast<uint32_t>(w16) << 16) | static_cast<uint32_t>(p16);
}

__global__ void __launch_bounds__(256)
k_unpack_route_u32(const uint32_t* __restrict__ in_u32, int32_t* __restrict__ pick,
                   float* __restrict__ wts, size_t count) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint32_t v = in_u32[i];
  pick[i] = static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
  wts[i] = __uint_as_float(v & 0xFFFF0000u);
}

__global__ void __launch_bounds__(64)
k_reduce_sharded_argmax_f32(const float* __restrict__ gathered_pairs, int rows,
                            size_t rank_stride_f32, int world, uint32_t shard_n,
                            uint32_t* __restrict__ out_u32) {
  const int r = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (r >= rows) return;
  const float ninf = -__int_as_float(0x7f800000);
  float bv = ninf;
  uint32_t best_global = 0x7fffffffu;
  for (int k = 0; k < world; ++k) {
    const size_t off = static_cast<size_t>(k) * rank_stride_f32 + static_cast<size_t>(r) * 2u;
    const float v = gathered_pairs[off + 0];
    const uint32_t li = __float_as_uint(gathered_pairs[off + 1]);
    if (li == 0x7fffffffu || v != v) continue;
    const uint32_t gi = static_cast<uint32_t>(k) * shard_n + li;
    if (v > bv || (v == bv && gi < best_global)) {
      bv = v;
      best_global = gi;
    }
  }
  out_u32[r] = (best_global == 0x7fffffffu) ? 0u : best_global;
}

__global__ void __launch_bounds__(64)
k_reduce_sharded_argmax_relax_f32(const float* __restrict__ gathered_quads, int rows,
                                  size_t rank_stride_f32, int world, uint32_t shard_n,
                                  const int32_t* __restrict__ relax_drafts, float relax_margin,
                                  float relax_p_min, float relax_ratio_min,
                                  uint32_t* __restrict__ out_u32) {
  const int r = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (r >= rows) return;
  const float ninf = -__int_as_float(0x7f800000);
  float bv = ninf;
  uint32_t best_global = 0x7fffffffu;
  float draft_v = ninf;
  for (int k = 0; k < world; ++k) {
    const size_t off = static_cast<size_t>(k) * rank_stride_f32 + static_cast<size_t>(r) * 4u;
    const float v = gathered_quads[off + 0];
    const uint32_t li = __float_as_uint(gathered_quads[off + 1]);
    const float dv = gathered_quads[off + 2];
    if (dv == dv && dv > draft_v) draft_v = dv;
    if (li == 0x7fffffffu || v != v) continue;
    const uint32_t gi = static_cast<uint32_t>(k) * shard_n + li;
    if (v > bv || (v == bv && gi < best_global)) {
      bv = v;
      best_global = gi;
    }
  }
  uint32_t picked = (best_global == 0x7fffffffu) ? 0u : best_global;
  const int32_t d_glob = (relax_drafts != nullptr) ? relax_drafts[r] : -1;
  // Never override control/special tokens (BOS=0, EOS=1, PAD=2, <think>, </think>, <｜DSML｜>, >=128800).
  if (relax_margin > 0.0f && picked >= 3u && picked < 128800u && d_glob >= 3 && d_glob < 128800 &&
      static_cast<uint32_t>(d_glob) != picked && draft_v > -1e20f && bv > -1e20f) {
    const float diff = bv - draft_v;
    if (diff <= relax_margin) {
      const float ratio = expf(-fmaxf(diff, 0.0f));
      if (ratio >= relax_ratio_min) {
        float glob_z = 0.0f;
        for (int k = 0; k < world; ++k) {
          const size_t off = static_cast<size_t>(k) * rank_stride_f32 + static_cast<size_t>(r) * 4u;
          const float lv = gathered_quads[off + 0];
          const float lz = gathered_quads[off + 3];
          if (lv > bv - 20.0f && lz == lz && lz > 0.0f) {
            glob_z += lz * expf(fminf(lv - bv, 0.0f));
          }
        }
        const float p_d = ratio / fmaxf(glob_z, 1.0f);
        if (p_d >= relax_p_min) {
          picked = static_cast<uint32_t>(d_glob);
        }
      }
    }
  }
  out_u32[r] = picked;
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

int launch_scatter_pair_rows_f32(uint64_t src0, uint64_t src1, uint64_t idx_i64, uint64_t dst0,
                                 uint64_t dst1, size_t elems_per_row, size_t rows, Stream stream) {
  if (rows == 0) return 0;
  k_scatter_pair_rows_f32<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      reinterpret_cast<const float*>(src0), reinterpret_cast<const float*>(src1),
      reinterpret_cast<const int64_t*>(idx_i64), reinterpret_cast<float*>(dst0),
      reinterpret_cast<float*>(dst1), static_cast<int>(elems_per_row), static_cast<int>(rows));
  return static_cast<int>(cudaGetLastError());
}

int launch_gather_compress2_rmsnorm(uint64_t raw_kv_f32, uint64_t raw_score_f32, uint64_t gi_i64,
                                    uint64_t norm_w_bf16, uint64_t out_bf16, size_t rows,
                                    size_t hd, float eps, Stream stream) {
  if (rows == 0) return 0;
  k_gather_compress2_rmsnorm<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
      reinterpret_cast<const float*>(raw_kv_f32), reinterpret_cast<const float*>(raw_score_f32),
      reinterpret_cast<const int64_t*>(gi_i64), reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
      reinterpret_cast<__nv_bfloat16*>(out_bf16), static_cast<int>(rows), static_cast<int>(hd),
      eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_q_kv_norm_rope(uint64_t qa_bf16, uint64_t q_norm_bf16, uint64_t qr_bf16, size_t q_dim,
                          uint64_t ykv_bf16, uint64_t kv_norm_bf16, uint64_t cos_f32,
                          uint64_t sin_f32, uint64_t pos_i64, uint64_t ring_bf16,
                          size_t ring_total_rows, uint64_t slots_i64, uint64_t kout_bf16,
                          size_t hd, size_t rd_dim, size_t rows, float eps, Stream stream) {
  if (rows == 0) return 0;
  dim3 grid(2u, static_cast<uint32_t>(rows));
  k_q_kv_norm_rope<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(qa_bf16),
      reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
      reinterpret_cast<__nv_bfloat16*>(qr_bf16), static_cast<int>(q_dim),
      reinterpret_cast<const __nv_bfloat16*>(ykv_bf16),
      reinterpret_cast<const __nv_bfloat16*>(kv_norm_bf16),
      reinterpret_cast<const float*>(cos_f32), reinterpret_cast<const float*>(sin_f32),
      reinterpret_cast<const int64_t*>(pos_i64), reinterpret_cast<__nv_bfloat16*>(ring_bf16),
      static_cast<int64_t>(ring_total_rows), reinterpret_cast<const int64_t*>(slots_i64),
      reinterpret_cast<__nv_bfloat16*>(kout_bf16), static_cast<int>(hd), static_cast<int>(rd_dim),
      static_cast<int>(rows), eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_rope_heads_bf16(uint64_t x_bf16, size_t h_stride, uint64_t cos_f32, uint64_t sin_f32,
                           uint64_t pos_i64, size_t rows, size_t h, size_t hd, size_t rd_dim,
                           bool inverse, Stream stream) {
  if (rows == 0 || h == 0 || rd_dim == 0) return 0;
  const uint32_t half = static_cast<uint32_t>(rd_dim >> 1);
  const uint32_t threads = (half <= 32u) ? 32u : std::min<uint32_t>(256u, ((half + 31u) / 32u) * 32u);
  dim3 grid(static_cast<uint32_t>(h), static_cast<uint32_t>(rows));
  k_rope_heads_bf16<<<grid, threads, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(x_bf16), static_cast<int64_t>(h_stride),
      reinterpret_cast<const float*>(cos_f32), reinterpret_cast<const float*>(sin_f32),
      reinterpret_cast<const int64_t*>(pos_i64), static_cast<int>(rows), static_cast<int>(h),
      static_cast<int>(hd), static_cast<int>(rd_dim), inverse ? 1 : 0);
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
                    Stream stream, uint64_t vis_i64) {
  if (rows == 0) return 0;
  k_topk_i64<<<static_cast<uint32_t>(rows), 512, 0, stream>>>(
      reinterpret_cast<const long long*>(keys_i64), static_cast<long long>(ks), static_cast<int>(n),
      static_cast<int>(k), reinterpret_cast<const long long*>(vis_i64),
      reinterpret_cast<long long*>(top_i64));
  return static_cast<int>(cudaGetLastError());
}

int launch_topk_finish_i64(uint64_t top_i64, uint64_t vis_i64, uint64_t out_i64, size_t rows,
                           size_t k, Stream stream) {
  if (rows == 0 || k == 0) return 0;
  if (k > 1024) return static_cast<int>(cudaErrorInvalidValue);
  k_topk_finish_i64<<<static_cast<uint32_t>(rows), 512, 0, stream>>>(
      reinterpret_cast<const long long*>(top_i64), reinterpret_cast<const long long*>(vis_i64),
      reinterpret_cast<long long*>(out_i64), static_cast<int>(k));
  return static_cast<int>(cudaGetLastError());
}

int launch_gather_tiles_i64(uint64_t keys_i64, size_t ks, uint64_t tpos_i64, uint64_t cand_i64,
                            size_t rows, size_t n, size_t k, Stream stream) {
  if (rows == 0 || k == 0) return 0;
  dim3 grid(static_cast<uint32_t>((k + 3) / 4), static_cast<uint32_t>(rows), 1u);
  k_gather_tiles_i64<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const long long*>(keys_i64), static_cast<long long>(ks),
      reinterpret_cast<const long long*>(tpos_i64), reinterpret_cast<long long*>(cand_i64),
      static_cast<int>(n), static_cast<int>(k));
  return static_cast<int>(cudaGetLastError());
}

int launch_topk_indices(uint64_t score_f32, size_t ss, size_t rows, size_t n, size_t k,
                        uint64_t vis_i64, uint64_t out_i64, Stream stream) {
  if (rows == 0) return 0;
  k_topk_indices<<<static_cast<uint32_t>(rows), 512, 0, stream>>>(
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

int launch_local_argmax_rows_f32(uint64_t logits_f32, size_t ld, size_t n, size_t rows,
                                 uint64_t out_pair_f32, Stream stream) {
  if (rows == 0 || n == 0) return 0;
  k_local_argmax_rows_f32<<<static_cast<uint32_t>(rows), 1024, 0, stream>>>(
      reinterpret_cast<const float*>(logits_f32), ld, static_cast<int>(n),
      reinterpret_cast<float*>(out_pair_f32));
  return static_cast<int>(cudaGetLastError());
}

int launch_local_argmax_refine_bf16(uint64_t logits_f32, size_t ld, size_t n,
                                    uint64_t x_bf16, size_t ldx, uint64_t head_bf16, size_t d,
                                    size_t rows, uint64_t out_pair_f32, Stream stream) {
  if (rows == 0 || n == 0) return 0;
  if ((d & 7u) != 0 || d > 8192u) {
    return launch_local_argmax_rows_f32(logits_f32, ld, n, rows, out_pair_f32, stream);
  }
  k_local_argmax_refine_bf16<<<static_cast<uint32_t>(rows), 1024, 0, stream>>>(
      reinterpret_cast<const float*>(logits_f32), ld, static_cast<int>(n),
      reinterpret_cast<const __nv_bfloat16*>(x_bf16), ldx,
      reinterpret_cast<const __nv_bfloat16*>(head_bf16), static_cast<int>(d),
      reinterpret_cast<float*>(out_pair_f32));
  return static_cast<int>(cudaGetLastError());
}

int launch_local_argmax_refine_bf16_relax(uint64_t logits_f32, size_t ld, size_t n,
                                          uint64_t x_bf16, size_t ldx, uint64_t head_bf16, size_t d,
                                          size_t rows, uint32_t rank, uint64_t relax_drafts_i32,
                                          uint64_t out_quad_f32, Stream stream) {
  if (rows == 0 || n == 0) return 0;
  k_local_argmax_refine_bf16_relax<<<static_cast<uint32_t>(rows), 1024, 0, stream>>>(
      reinterpret_cast<const float*>(logits_f32), ld, static_cast<int>(n),
      reinterpret_cast<const __nv_bfloat16*>(x_bf16), ldx,
      reinterpret_cast<const __nv_bfloat16*>(head_bf16), static_cast<int>(d), rank,
      reinterpret_cast<const int32_t*>(relax_drafts_i32), reinterpret_cast<float*>(out_quad_f32));
  return static_cast<int>(cudaGetLastError());
}

int launch_reduce_sharded_argmax_relax_f32(uint64_t gathered_quads_f32, size_t rows,
                                           size_t rank_stride_f32, size_t world, size_t shard_n,
                                           uint64_t relax_drafts_i32, float relax_margin,
                                           float relax_p_min, float relax_ratio_min,
                                           uint64_t out_u32, Stream stream) {
  if (rows == 0 || world == 0) return 0;
  const uint32_t grid = static_cast<uint32_t>((rows + 63) / 64);
  k_reduce_sharded_argmax_relax_f32<<<grid, 64, 0, stream>>>(
      reinterpret_cast<const float*>(gathered_quads_f32), static_cast<int>(rows), rank_stride_f32,
      static_cast<int>(world), static_cast<uint32_t>(shard_n),
      reinterpret_cast<const int32_t*>(relax_drafts_i32), relax_margin, relax_p_min,
      relax_ratio_min, reinterpret_cast<uint32_t*>(out_u32));
  return static_cast<int>(cudaGetLastError());
}

int launch_pack_route_u32(uint64_t pick_i32, uint64_t wts_f32, uint64_t out_u32, size_t count,
                          Stream stream) {
  if (count == 0) return 0;
  const uint32_t grid = static_cast<uint32_t>((count + 255u) / 256u);
  k_pack_route_u32<<<grid, 256, 0, stream>>>(reinterpret_cast<const int32_t*>(pick_i32),
                                             reinterpret_cast<const float*>(wts_f32),
                                             reinterpret_cast<uint32_t*>(out_u32), count);
  return static_cast<int>(cudaGetLastError());
}

int launch_unpack_route_u32(uint64_t in_u32, uint64_t pick_i32, uint64_t wts_f32, size_t count,
                            Stream stream) {
  if (count == 0) return 0;
  const uint32_t grid = static_cast<uint32_t>((count + 255u) / 256u);
  k_unpack_route_u32<<<grid, 256, 0, stream>>>(reinterpret_cast<const uint32_t*>(in_u32),
                                               reinterpret_cast<int32_t*>(pick_i32),
                                               reinterpret_cast<float*>(wts_f32), count);
  return static_cast<int>(cudaGetLastError());
}

int launch_reduce_sharded_argmax_f32(uint64_t gathered_pairs_f32, size_t rows,
                                     size_t rank_stride_f32, size_t world, size_t shard_n,
                                     uint64_t out_u32, Stream stream) {
  if (rows == 0 || world == 0) return 0;
  const uint32_t grid = static_cast<uint32_t>((rows + 63) / 64);
  k_reduce_sharded_argmax_f32<<<grid, 64, 0, stream>>>(
      reinterpret_cast<const float*>(gathered_pairs_f32), static_cast<int>(rows), rank_stride_f32,
      static_cast<int>(world), static_cast<uint32_t>(shard_n),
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

__device__ __forceinline__ uint8_t hc_sm120_cvt_f32x2_e2m1x2(float a, float b) {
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

__device__ __forceinline__ void hc_fwht32_sub4(float (&v)[8], int sub, uint32_t sub4_mask) {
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

__device__ __forceinline__ void hc_quant_e2m1_sub4(const float (&v)[8], uint32_t sub4_mask,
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
  const uint32_t b0 = static_cast<uint32_t>(hc_sm120_cvt_f32x2_e2m1x2(v[0] * inv_sc, v[1] * inv_sc));
  const uint32_t b1 = static_cast<uint32_t>(hc_sm120_cvt_f32x2_e2m1x2(v[2] * inv_sc, v[3] * inv_sc));
  const uint32_t b2 = static_cast<uint32_t>(hc_sm120_cvt_f32x2_e2m1x2(v[4] * inv_sc, v[5] * inv_sc));
  const uint32_t b3 = static_cast<uint32_t>(hc_sm120_cvt_f32x2_e2m1x2(v[6] * inv_sc, v[7] * inv_sc));
  out_w_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  out_sc_u8 = sc_u8;
}

// cuBLASLt VEC16_UE4M3 128x4 swizzle index for (row, kb) where kb = k / 16.
__device__ __host__ __forceinline__ size_t hc_nvfp4_sf_offset(int row, int kb, int K_blocks_pad4) {
  const size_t tile_r = static_cast<size_t>(row >> 7);
  const size_t tile_k = static_cast<size_t>(kb >> 2);
  const size_t r4 = static_cast<size_t>((row >> 5) & 3);
  const size_t r32 = static_cast<size_t>(row & 31);
  const size_t k4 = static_cast<size_t>(kb & 3);
  return ((tile_r * static_cast<size_t>(K_blocks_pad4 >> 2) + tile_k) << 9) + (r32 << 4) +
         (r4 << 2) + k4;
}

// Kernel 1 (fast coalesced Tensor Core path):
// 8 rows/CTA, 512 threads (16 warps, 2 warps/row = 512B full-warp contiguous DRAM bursts),
// __ldcs/__stcs streaming hints to keep W_hc_bf16 (983 KB) 100% L2-resident,
// dynamic SMEM = s_y[8][d8] (80 KB for D=5120) + s_h[2][8][64] (16 KB) = 96 KB,
// optionally fuses Phase 3 H32/Raw MXFP4 or NVFP4 (VEC16_UE4M3) quantization directly from
// registers.
template <bool HasPosted, bool PostedBf16, bool EmitH32 = false, bool EmitRaw = false,
          bool EmitNvfp4 = false>
__global__ void __launch_bounds__(512, 1)
k_hc_fused_pre_tc_b8(const uint4* __restrict__ h_in8, uint4* __restrict__ h_out8,
                     const void* __restrict__ posted_ptr, const uint4* __restrict__ w_hc8,
                     const float* __restrict__ pre_in, const float* __restrict__ post_in,
                     const float* __restrict__ comb_in, const uint4* __restrict__ norm_w8,
                     uint4* __restrict__ x_out8, float* __restrict__ proj_sq,
                     size_t rows, size_t d, float eps,
                     uint32_t* __restrict__ x_h32_q4 = nullptr,
                     uint8_t* __restrict__ x_h32_s8 = nullptr,
                     uint32_t* __restrict__ x_raw_q4 = nullptr,
                     uint8_t* __restrict__ x_raw_s8 = nullptr,
                     uint8_t* __restrict__ x_nv_q4 = nullptr,
                     uint8_t* __restrict__ x_nv_sf = nullptr,
                     size_t nv_row_offset = 0) {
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

  // Phase 3: Write RMSNorm(y, norm_w, eps) -> x_out with full-warp 512B coalesced streaming stores,
  // and optionally fuse bit-exact 4-thread-per-block Raw and/or H32 MXFP4 quantization in registers.
  if (my_valid) {
    const float rinv = s_rinv[my_rl];
    const int sub = lane & 3;
    const uint32_t sub4_mask = 0xFu << (lane & 28);
    const size_t nblk = d >> 5;
    for (int s = 0; s < n_steps; ++s) {
      const size_t col8 = static_cast<size_t>(s) * 64 + static_cast<size_t>(my_sub) * 32 +
                          static_cast<size_t>(lane);
      if (col8 < d8) {
        const uint4 nw = __ldg(&norm_w8[col8]);
        const uint4 y_u4 = s_y[static_cast<size_t>(my_rl) * d8 + col8];
        const uint4 x_u4 = hc_apply_rmsnorm_u4(y_u4, nw, rinv);
        __stcs(&x_out8[my_row * d8 + col8], x_u4);
        if constexpr (EmitH32 || EmitRaw) {
          float v[8];
          v[0] = hc_bf16_lo(x_u4.x);
          v[1] = hc_bf16_hi(x_u4.x);
          v[2] = hc_bf16_lo(x_u4.y);
          v[3] = hc_bf16_hi(x_u4.y);
          v[4] = hc_bf16_lo(x_u4.z);
          v[5] = hc_bf16_hi(x_u4.z);
          v[6] = hc_bf16_lo(x_u4.w);
          v[7] = hc_bf16_hi(x_u4.w);
          const size_t q4_off = my_row * d8 + col8;
          const size_t s8_off = my_row * nblk + (col8 >> 2);
          if constexpr (EmitRaw) {
            uint32_t w_raw = 0u;
            uint8_t sc_raw = 127u;
            hc_quant_e2m1_sub4(v, sub4_mask, w_raw, sc_raw);
            x_raw_q4[q4_off] = w_raw;
            if (sub == 0) x_raw_s8[s8_off] = sc_raw;
          }
          if constexpr (EmitH32) {
            hc_fwht32_sub4(v, sub, sub4_mask);
            uint32_t w_rot = 0u;
            uint8_t sc_rot = 127u;
            hc_quant_e2m1_sub4(v, sub4_mask, w_rot, sc_rot);
            x_h32_q4[q4_off] = w_rot;
            if (sub == 0) x_h32_s8[s8_off] = sc_rot;
          }
        }
        if constexpr (EmitNvfp4) {
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_u4.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_u4.y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_u4.z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_u4.w));
          float am = fmaxf(
              fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
              fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
          const int sub2 = lane & 1;
          const uint32_t sub2_mask = 0x3u << (lane & 30);
          am = fmaxf(am, __shfl_xor_sync(sub2_mask, am, 1, 2));
          const float sc_f = fminf(am * (1.0f / 6.0f), 448.0f);
          const __nv_fp8_storage_t sc_raw =
              __nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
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
                                  (static_cast<uint32_t>(b2) << 16) |
                                  (static_cast<uint32_t>(b3) << 24);
          const size_t nv_row = nv_row_offset + my_row;
          reinterpret_cast<uint32_t*>(x_nv_q4)[nv_row * d8 + col8] = packed;
          if (sub2 == 0) {
            const int kb_pad4 = static_cast<int>((((d >> 4) + 3) / 4) * 4);
            x_nv_sf[hc_nvfp4_sf_offset(static_cast<int>(nv_row), static_cast<int>(col8 >> 1),
                                       kb_pad4)] = static_cast<uint8_t>(sc_raw);
          }
        }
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

template <bool HasPosted, bool PostedBf16, bool EmitH32, bool EmitRaw, bool EmitNvfp4 = false>
int launch_hc_fused_b8_impl(uint64_t h_in_bf16, uint64_t h_out_bf16, uint64_t posted_ptr,
                            uint64_t w_hc_bf16, uint64_t pre_in_f32, uint64_t post_in_f32,
                            uint64_t comb_in_f32, uint64_t norm_w_bf16, uint64_t x_out_bf16,
                            uint64_t ws_f32, size_t rows, size_t d, float eps, Stream stream,
                            uint32_t* x_h32_q4, uint8_t* x_h32_s8, uint32_t* x_raw_q4,
                            uint8_t* x_raw_s8, uint8_t* x_nv_q4 = nullptr,
                            uint8_t* x_nv_sf = nullptr, size_t nv_row_offset = 0) {
  const size_t d8 = d >> 3;
  const size_t dyn_smem = (8 * d8 + 1024) * sizeof(uint4);
  static size_t configured_smem = 49152;
  if (dyn_smem > configured_smem) {
    cudaError_t attr_err = cudaFuncSetAttribute(
        k_hc_fused_pre_tc_b8<HasPosted, PostedBf16, EmitH32, EmitRaw, EmitNvfp4>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_smem));
    if (attr_err != cudaSuccess) return static_cast<int>(attr_err);
    configured_smem = dyn_smem;
  }
  const uint32_t grid = static_cast<uint32_t>((rows + 7) / 8);
  k_hc_fused_pre_tc_b8<HasPosted, PostedBf16, EmitH32, EmitRaw, EmitNvfp4>
      <<<grid, 512, dyn_smem, stream>>>(
          reinterpret_cast<const uint4*>(h_in_bf16), reinterpret_cast<uint4*>(h_out_bf16),
          reinterpret_cast<const void*>(posted_ptr), reinterpret_cast<const uint4*>(w_hc_bf16),
          reinterpret_cast<const float*>(pre_in_f32), reinterpret_cast<const float*>(post_in_f32),
          reinterpret_cast<const float*>(comb_in_f32), reinterpret_cast<const uint4*>(norm_w_bf16),
          reinterpret_cast<uint4*>(x_out_bf16), reinterpret_cast<float*>(ws_f32), rows, d, eps,
          x_h32_q4, x_h32_s8, x_raw_q4, x_raw_s8, x_nv_q4, x_nv_sf, nv_row_offset);
  return static_cast<int>(cudaGetLastError());
}

template <bool HasPosted, bool PostedBf16>
int dispatch_hc_fused_b8_quant(uint64_t h_in_bf16, uint64_t h_out_bf16, uint64_t posted_ptr,
                               uint64_t w_hc_bf16, uint64_t pre_in_f32, uint64_t post_in_f32,
                               uint64_t comb_in_f32, uint64_t norm_w_bf16, uint64_t x_out_bf16,
                               uint64_t ws_f32, size_t rows, size_t d, float eps, Stream stream,
                               bool want_h32, bool want_raw, bool want_nvfp4, uint32_t* x_h32_q4,
                               uint8_t* x_h32_s8, uint32_t* x_raw_q4, uint8_t* x_raw_s8,
                               uint8_t* x_nv_q4, uint8_t* x_nv_sf, size_t nv_row_offset) {
  if (want_nvfp4 && want_raw) {
    return launch_hc_fused_b8_impl<HasPosted, PostedBf16, false, true, true>(
        h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32, comb_in_f32,
        norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream, nullptr, nullptr, x_raw_q4,
        x_raw_s8, x_nv_q4, x_nv_sf, nv_row_offset);
  }
  if (want_nvfp4) {
    return launch_hc_fused_b8_impl<HasPosted, PostedBf16, false, false, true>(
        h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32, comb_in_f32,
        norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream, nullptr, nullptr, nullptr, nullptr,
        x_nv_q4, x_nv_sf, nv_row_offset);
  }
  if (want_h32 && want_raw) {
    return launch_hc_fused_b8_impl<HasPosted, PostedBf16, true, true, false>(
        h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32, comb_in_f32,
        norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream, x_h32_q4, x_h32_s8, x_raw_q4,
        x_raw_s8);
  }
  if (want_h32) {
    return launch_hc_fused_b8_impl<HasPosted, PostedBf16, true, false, false>(
        h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32, comb_in_f32,
        norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream, x_h32_q4, x_h32_s8, nullptr,
        nullptr);
  }
  if (want_raw) {
    return launch_hc_fused_b8_impl<HasPosted, PostedBf16, false, true, false>(
        h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32, comb_in_f32,
        norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream, nullptr, nullptr, x_raw_q4,
        x_raw_s8);
  }
  return launch_hc_fused_b8_impl<HasPosted, PostedBf16, false, false, false>(
      h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32, comb_in_f32,
      norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream, nullptr, nullptr, nullptr, nullptr);
}

size_t hc_fused_max_optin_smem() {
  static const size_t val_cached = []() -> size_t {
    int dev = 0, val = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
        val > 0) {
      return static_cast<size_t>(val);
    }
    return 49152;
  }();
  return val_cached;
}

// Wave G18: 0-ULP 1-kernel fused decode HC-post + RMSNorm (replaces launch_hc_post_world +
// Triton _hc_finish_s(deferred=true) on the main stream, saving 80 launches + 80 h_out DRAM reads
// per decode step).
template <bool World1, int kMaxIters>
__global__ void __launch_bounds__(320)
k_hc_post_and_rmsnorm_bf16(const float4* __restrict__ G4, size_t rs4,
                           const uint4* __restrict__ h_in8, const float* __restrict__ post_in,
                           const float* __restrict__ comb_in, uint4* __restrict__ h_out8,
                           const float* __restrict__ pre_in, const uint4* __restrict__ norm_w8,
                           uint4* __restrict__ out8, int world, float eps, int rows, int d) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int d8 = d >> 3;
  const int d4 = d >> 2;

  const float* p_row = post_in + static_cast<size_t>(r) * 4;
  const float* c_row = comb_in + static_cast<size_t>(r) * 16;
  const float* pr_row = pre_in + static_cast<size_t>(r) * 4;
  const float po0 = __ldg(p_row + 0);
  const float po1 = __ldg(p_row + 1);
  const float po2 = __ldg(p_row + 2);
  const float po3 = __ldg(p_row + 3);
  const float pr0 = __ldg(pr_row + 0);
  const float pr1 = __ldg(pr_row + 1);
  const float pr2 = __ldg(pr_row + 2);
  const float pr3 = __ldg(pr_row + 3);

  const float c00 = __ldg(c_row + 0), c10 = __ldg(c_row + 4), c20 = __ldg(c_row + 8),
              c30 = __ldg(c_row + 12);
  const float c01 = __ldg(c_row + 1), c11 = __ldg(c_row + 5), c21 = __ldg(c_row + 9),
              c31 = __ldg(c_row + 13);
  const float c02 = __ldg(c_row + 2), c12 = __ldg(c_row + 6), c22 = __ldg(c_row + 10),
              c32 = __ldg(c_row + 14);
  const float c03 = __ldg(c_row + 3), c13 = __ldg(c_row + 7), c23 = __ldg(c_row + 11),
              c33 = __ldg(c_row + 15);

  float y_reg[kMaxIters][8];
  float x_sq = 0.0f;
  const size_t row_g4 = static_cast<size_t>(r) * static_cast<size_t>(d4);
  const size_t row_h8 = static_cast<size_t>(r) * 4 * static_cast<size_t>(d8);

#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int j8 = it * 320 + tid;
    if (j8 < d8) {
      float4 g_lo, g_hi;
      const size_t g_off = row_g4 + static_cast<size_t>(j8) * 2;
      if constexpr (World1) {
        g_lo = __ldg(G4 + g_off);
        g_hi = __ldg(G4 + g_off + 1);
      } else {
        g_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int w = 0; w < world; ++w) {
          const float4 t_lo = __ldg(G4 + static_cast<size_t>(w) * rs4 + g_off);
          const float4 t_hi = __ldg(G4 + static_cast<size_t>(w) * rs4 + g_off + 1);
          g_lo.x += t_lo.x;
          g_lo.y += t_lo.y;
          g_lo.z += t_lo.z;
          g_lo.w += t_lo.w;
          g_hi.x += t_hi.x;
          g_hi.y += t_hi.y;
          g_hi.z += t_hi.z;
          g_hi.w += t_hi.w;
        }
      }

      const size_t bx = row_h8 + static_cast<size_t>(j8);
      const uint4 u0 = h_in8[bx + 0 * static_cast<size_t>(d8)];
      const uint4 u1 = h_in8[bx + 1 * static_cast<size_t>(d8)];
      const uint4 u2 = h_in8[bx + 2 * static_cast<size_t>(d8)];
      const uint4 u3 = h_in8[bx + 3 * static_cast<size_t>(d8)];

      const uint4 hn0 = hc_compute_stream_u4(u0, u1, u2, u3, g_lo, g_hi, po0, c00, c10, c20, c30);
      const uint4 hn1 = hc_compute_stream_u4(u0, u1, u2, u3, g_lo, g_hi, po1, c01, c11, c21, c31);
      const uint4 hn2 = hc_compute_stream_u4(u0, u1, u2, u3, g_lo, g_hi, po2, c02, c12, c22, c32);
      const uint4 hn3 = hc_compute_stream_u4(u0, u1, u2, u3, g_lo, g_hi, po3, c03, c13, c23, c33);

      // Normal L2-allocating stores keep h_out hot in L2 for side_stream's hc_mix_part.
      h_out8[bx + 0 * static_cast<size_t>(d8)] = hn0;
      h_out8[bx + 1 * static_cast<size_t>(d8)] = hn1;
      h_out8[bx + 2 * static_cast<size_t>(d8)] = hn2;
      h_out8[bx + 3 * static_cast<size_t>(d8)] = hn3;

      float y0 = pr0 * hc_bf16_lo(hn0.x);
      float y1 = pr0 * hc_bf16_hi(hn0.x);
      float y2 = pr0 * hc_bf16_lo(hn0.y);
      float y3 = pr0 * hc_bf16_hi(hn0.y);
      float y4 = pr0 * hc_bf16_lo(hn0.z);
      float y5 = pr0 * hc_bf16_hi(hn0.z);
      float y6 = pr0 * hc_bf16_lo(hn0.w);
      float y7 = pr0 * hc_bf16_hi(hn0.w);

      y0 = fmaf(pr1, hc_bf16_lo(hn1.x), y0);
      y1 = fmaf(pr1, hc_bf16_hi(hn1.x), y1);
      y2 = fmaf(pr1, hc_bf16_lo(hn1.y), y2);
      y3 = fmaf(pr1, hc_bf16_hi(hn1.y), y3);
      y4 = fmaf(pr1, hc_bf16_lo(hn1.z), y4);
      y5 = fmaf(pr1, hc_bf16_hi(hn1.z), y5);
      y6 = fmaf(pr1, hc_bf16_lo(hn1.w), y6);
      y7 = fmaf(pr1, hc_bf16_hi(hn1.w), y7);

      y0 = fmaf(pr2, hc_bf16_lo(hn2.x), y0);
      y1 = fmaf(pr2, hc_bf16_hi(hn2.x), y1);
      y2 = fmaf(pr2, hc_bf16_lo(hn2.y), y2);
      y3 = fmaf(pr2, hc_bf16_hi(hn2.y), y3);
      y4 = fmaf(pr2, hc_bf16_lo(hn2.z), y4);
      y5 = fmaf(pr2, hc_bf16_hi(hn2.z), y5);
      y6 = fmaf(pr2, hc_bf16_lo(hn2.w), y6);
      y7 = fmaf(pr2, hc_bf16_hi(hn2.w), y7);

      y0 = fmaf(pr3, hc_bf16_lo(hn3.x), y0);
      y1 = fmaf(pr3, hc_bf16_hi(hn3.x), y1);
      y2 = fmaf(pr3, hc_bf16_lo(hn3.y), y2);
      y3 = fmaf(pr3, hc_bf16_hi(hn3.y), y3);
      y4 = fmaf(pr3, hc_bf16_lo(hn3.z), y4);
      y5 = fmaf(pr3, hc_bf16_hi(hn3.z), y5);
      y6 = fmaf(pr3, hc_bf16_lo(hn3.w), y6);
      y7 = fmaf(pr3, hc_bf16_hi(hn3.w), y7);

      y_reg[it][0] = y0;
      y_reg[it][1] = y1;
      y_reg[it][2] = y2;
      y_reg[it][3] = y3;
      y_reg[it][4] = y4;
      y_reg[it][5] = y5;
      y_reg[it][6] = y6;
      y_reg[it][7] = y7;

      x_sq = fmaf(y0, y0, x_sq);
      x_sq = fmaf(y1, y1, x_sq);
      x_sq = fmaf(y2, y2, x_sq);
      x_sq = fmaf(y3, y3, x_sq);
      x_sq = fmaf(y4, y4, x_sq);
      x_sq = fmaf(y5, y5, x_sq);
      x_sq = fmaf(y6, y6, x_sq);
      x_sq = fmaf(y7, y7, x_sq);
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    x_sq += __shfl_xor_sync(0xFFFFFFFFu, x_sq, off);
  }
  __shared__ float s_wsq[10];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) s_wsq[wid] = x_sq;
  __syncthreads();

  float tot_sq = (lane < 10) ? s_wsq[lane] : 0.0f;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    tot_sq += __shfl_xor_sync(0xFFFFFFFFu, tot_sq, off);
  }
  const float rinv = rsqrtf(tot_sq * (1.0f / static_cast<float>(d)) + eps);

  const size_t row_out8 = static_cast<size_t>(r) * static_cast<size_t>(d8);
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int j8 = it * 320 + tid;
    if (j8 < d8) {
      const uint4 nw = __ldg(norm_w8 + j8);
      const uint32_t ox = hc_pack_bf16x2((y_reg[it][0] * rinv) * hc_bf16_lo(nw.x),
                                         (y_reg[it][1] * rinv) * hc_bf16_hi(nw.x));
      const uint32_t oy = hc_pack_bf16x2((y_reg[it][2] * rinv) * hc_bf16_lo(nw.y),
                                         (y_reg[it][3] * rinv) * hc_bf16_hi(nw.y));
      const uint32_t oz = hc_pack_bf16x2((y_reg[it][4] * rinv) * hc_bf16_lo(nw.z),
                                         (y_reg[it][5] * rinv) * hc_bf16_hi(nw.z));
      const uint32_t ow = hc_pack_bf16x2((y_reg[it][6] * rinv) * hc_bf16_lo(nw.w),
                                         (y_reg[it][7] * rinv) * hc_bf16_hi(nw.w));
      out8[row_out8 + static_cast<size_t>(j8)] = make_uint4(ox, oy, oz, ow);
    }
  }
}

}  // namespace

int launch_hc_post_and_rmsnorm_bf16(uint64_t gathered_f32, uint64_t h_bf16, uint64_t post_f32,
                                    uint64_t comb_f32, uint64_t h_out_bf16, uint64_t pre_in_f32,
                                    uint64_t norm_w_bf16, uint64_t out_bf16, size_t world,
                                    float eps, size_t rows, size_t d, Stream stream) {
  if (rows == 0 || d == 0) return 0;
  if ((d & 7u) != 0u || d > 8192u || world == 0u || (gathered_f32 & 15u) != 0u ||
      (h_bf16 & 15u) != 0u || (h_out_bf16 & 15u) != 0u || (norm_w_bf16 & 15u) != 0u ||
      (out_bf16 & 15u) != 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t rs4 = (rows * d) >> 2;
  const uint32_t grid = static_cast<uint32_t>(rows);
  const auto* G4 = reinterpret_cast<const float4*>(gathered_f32);
  const auto* h_in8 = reinterpret_cast<const uint4*>(h_bf16);
  const auto* post_in = reinterpret_cast<const float*>(post_f32);
  const auto* comb_in = reinterpret_cast<const float*>(comb_f32);
  auto* h_out8 = reinterpret_cast<uint4*>(h_out_bf16);
  const auto* pre_in = reinterpret_cast<const float*>(pre_in_f32);
  const auto* norm_w8 = reinterpret_cast<const uint4*>(norm_w_bf16);
  auto* out8 = reinterpret_cast<uint4*>(out_bf16);
  if (d <= 5120u) {
    if (world == 1u) {
      k_hc_post_and_rmsnorm_bf16<true, 2><<<grid, 320, 0, stream>>>(
          G4, rs4, h_in8, post_in, comb_in, h_out8, pre_in, norm_w8, out8, 1, eps,
          static_cast<int>(rows), static_cast<int>(d));
    } else {
      k_hc_post_and_rmsnorm_bf16<false, 2><<<grid, 320, 0, stream>>>(
          G4, rs4, h_in8, post_in, comb_in, h_out8, pre_in, norm_w8, out8,
          static_cast<int>(world), eps, static_cast<int>(rows), static_cast<int>(d));
    }
  } else {
    if (world == 1u) {
      k_hc_post_and_rmsnorm_bf16<true, 4><<<grid, 320, 0, stream>>>(
          G4, rs4, h_in8, post_in, comb_in, h_out8, pre_in, norm_w8, out8, 1, eps,
          static_cast<int>(rows), static_cast<int>(d));
    } else {
      k_hc_post_and_rmsnorm_bf16<false, 4><<<grid, 320, 0, stream>>>(
          G4, rs4, h_in8, post_in, comb_in, h_out8, pre_in, norm_w8, out8,
          static_cast<int>(world), eps, static_cast<int>(rows), static_cast<int>(d));
    }
  }
  return static_cast<int>(cudaGetLastError());
}

bool hc_fused_pre_tc_supports_quant(size_t rows, size_t d, uint64_t h_in_bf16, uint64_t h_out_bf16,
                                    bool has_posted, uint64_t posted_ptr, uint64_t w_hc_bf16,
                                    uint64_t norm_w_bf16, uint64_t x_out_bf16) {
  if (rows < 128 || d == 0 || d > 5120 || (d & 31u) != 0u || !dsv41_ops_device_is_sm120()) {
    return false;
  }
  const bool aligned16 =
      ((h_in_bf16 & 15u) == 0) && ((w_hc_bf16 & 15u) == 0) && ((norm_w_bf16 & 15u) == 0) &&
      ((x_out_bf16 & 15u) == 0) &&
      (!has_posted || (((h_out_bf16 & 15u) == 0) && ((posted_ptr & 15u) == 0)));
  if (!aligned16) return false;
  const size_t req_dyn_smem = (8 * (d >> 3) + 1024) * sizeof(uint4);
  return (req_dyn_smem + 2048 <= hc_fused_max_optin_smem());
}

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
                           float hc_eps, Stream stream, bool posted_bf16, uint32_t* x_h32_q4,
                           uint8_t* x_h32_s8, uint32_t* x_raw_q4, uint8_t* x_raw_s8,
                           uint8_t* x_nv_q4, uint8_t* x_nv_sf, size_t nv_row_offset) {
  if (rows == 0) return 0;
  const bool want_h32 = (x_h32_q4 != nullptr && x_h32_s8 != nullptr);
  const bool want_raw = (x_raw_q4 != nullptr && x_raw_s8 != nullptr);
  const bool want_nvfp4 = (x_nv_q4 != nullptr && x_nv_sf != nullptr);
  const bool aligned16 =
      ((d & 7u) == 0) && ((h_in_bf16 & 15u) == 0) && ((w_hc_bf16 & 15u) == 0) &&
      ((norm_w_bf16 & 15u) == 0) && ((x_out_bf16 & 15u) == 0) &&
      (!has_posted || (((h_out_bf16 & 15u) == 0) && ((posted_ptr & 15u) == 0)));

  const size_t req_dyn_smem = (8 * (d >> 3) + 1024) * sizeof(uint4);
  const bool can_b8 =
      aligned16 && d > 0 && d <= 5120 && (req_dyn_smem + 2048 <= hc_fused_max_optin_smem());
  if ((want_h32 || want_raw) && (!can_b8 || (d & 31u) != 0u || !dsv41_ops_device_is_sm120())) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (want_nvfp4 &&
      (want_h32 || !can_b8 || (d & 63u) != 0u ||
       (reinterpret_cast<uintptr_t>(x_nv_q4) & 3u) != 0u || !dsv41_ops_device_is_sm120())) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  int rc = 0;
  if (can_b8) {
    if (has_posted) {
      rc = posted_bf16
               ? dispatch_hc_fused_b8_quant<true, true>(
                     h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32,
                     comb_in_f32, norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream, want_h32,
                     want_raw, want_nvfp4, x_h32_q4, x_h32_s8, x_raw_q4, x_raw_s8, x_nv_q4,
                     x_nv_sf, nv_row_offset)
               : dispatch_hc_fused_b8_quant<true, false>(
                     h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32,
                     comb_in_f32, norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream, want_h32,
                     want_raw, want_nvfp4, x_h32_q4, x_h32_s8, x_raw_q4, x_raw_s8, x_nv_q4,
                     x_nv_sf, nv_row_offset);
    } else {
      rc = dispatch_hc_fused_b8_quant<false, false>(
          h_in_bf16, h_out_bf16, posted_ptr, w_hc_bf16, pre_in_f32, post_in_f32, comb_in_f32,
          norm_w_bf16, x_out_bf16, ws_f32, rows, d, eps, stream, want_h32, want_raw, want_nvfp4,
          x_h32_q4, x_h32_s8, x_raw_q4, x_raw_s8, x_nv_q4, x_nv_sf, nv_row_offset);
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
                          int rows, int n, int nt, int k_tiles_per_cta) {
  const int k_tile0 = static_cast<int>(blockIdx.x) * k_tiles_per_cta;
  const int k_tile_end = min(nt, k_tile0 + k_tiles_per_cta);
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
  if (k_tile0 * 64 >= vis_max) {
    if (r < rows) {
      for (int k_tile = k_tile0; k_tile < k_tile_end; ++k_tile) {
        const int k0 = k_tile * 64;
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
    }
    return;
  }

  // Load this warp's Q_q4 / Q_s8 / Wt ONCE into registers and reuse across k_tiles_per_cta K-tiles!
  uint32_t a0_lo0 = 0u, a0_lo1 = 0u, a0_lo2 = 0u, a0_lo3 = 0u;
  uint32_t a0_hi0 = 0u, a0_hi1 = 0u, a0_hi2 = 0u, a0_hi3 = 0u;
  uint32_t a1_lo0 = 0u, a1_lo1 = 0u, a1_lo2 = 0u, a1_lo3 = 0u;
  uint32_t a1_hi0 = 0u, a1_hi1 = 0u, a1_hi2 = 0u, a1_hi3 = 0u;
  uint32_t sa0_lo = 0u, sa0_hi = 0u, sa1_lo = 0u, sa1_hi = 0u;
  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
  if (r < rows) {
    const uint32_t* qr = Q_q4 + static_cast<int64_t>(r) * 32 * 16;
    const uint32_t* qsr = reinterpret_cast<const uint32_t*>(Q_s8 + static_cast<int64_t>(r) * 32 * 4);
    const __nv_bfloat16* wr = Wt + static_cast<int64_t>(r) * 32;

    const int h0 = gid, h1 = gid + 8, h2 = gid + 16, h3 = gid + 24;
    a0_lo0 = __ldg(qr + h0 * 16 + t4);
    a0_lo1 = __ldg(qr + h1 * 16 + t4);
    a0_lo2 = __ldg(qr + h0 * 16 + 4 + t4);
    a0_lo3 = __ldg(qr + h1 * 16 + 4 + t4);
    a0_hi0 = __ldg(qr + h0 * 16 + 8 + t4);
    a0_hi1 = __ldg(qr + h1 * 16 + 8 + t4);
    a0_hi2 = __ldg(qr + h0 * 16 + 12 + t4);
    a0_hi3 = __ldg(qr + h1 * 16 + 12 + t4);

    a1_lo0 = __ldg(qr + h2 * 16 + t4);
    a1_lo1 = __ldg(qr + h3 * 16 + t4);
    a1_lo2 = __ldg(qr + h2 * 16 + 4 + t4);
    a1_lo3 = __ldg(qr + h3 * 16 + 4 + t4);
    a1_hi0 = __ldg(qr + h2 * 16 + 8 + t4);
    a1_hi1 = __ldg(qr + h3 * 16 + 8 + t4);
    a1_hi2 = __ldg(qr + h2 * 16 + 12 + t4);
    a1_hi3 = __ldg(qr + h3 * 16 + 12 + t4);

    if (t4 == 0) {
      uint32_t s = __ldg(qsr + h0); sa0_lo = s & 0xFFFFu; sa0_hi = s >> 16;
      s = __ldg(qsr + h2);          sa1_lo = s & 0xFFFFu; sa1_hi = s >> 16;
    } else if (t4 == 1) {
      uint32_t s = __ldg(qsr + h1); sa0_lo = s & 0xFFFFu; sa0_hi = s >> 16;
      s = __ldg(qsr + h3);          sa1_lo = s & 0xFFFFu; sa1_hi = s >> 16;
    }
    w0 = __bfloat162float(__ldg(wr + h0));
    w1 = __bfloat162float(__ldg(wr + h1));
    w2 = __bfloat162float(__ldg(wr + h2));
    w3 = __bfloat162float(__ldg(wr + h3));
  }

  __shared__ uint32_t sK[64][16];
  __shared__ uint32_t sKs[64];
  __shared__ float sScore[4][64];

  for (int k_tile = k_tile0; k_tile < k_tile_end; ++k_tile) {
    const int k0 = k_tile * 64;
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
      continue;
    }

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

    if (r < rows) {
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
      } else {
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
    }
    __syncthreads();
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

// Fused native DSV41 sqrtsoftplus router + bias-steered top-k + norm/scale + in-register OEA prune.
// One 128-thread CTA per row (handles up to 512 experts, 4 experts/thread in registers).
__global__ void __launch_bounds__(128)
k_dsv41_route_topk_oea(const float* __restrict__ logits, const float* __restrict__ bias,
                       const float* __restrict__ bias_vl, const uint8_t* __restrict__ image_mask,
                       int32_t* __restrict__ pick, float* __restrict__ wts,
                       int rows, int n_experts, int top_k, int slots, int32_t shared_id,
                       float routed_scaling, int oea_min_k, float oea_thresh, int oea_renorm,
                       float rel_thresh) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows || top_k <= 0 || top_k > 16 || top_k > slots) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float ninf = -__int_as_float(0x7f800000);

  const float* row_bias =
      (image_mask != nullptr && bias_vl != nullptr && image_mask[r] != 0) ? bias_vl : bias;
  const float* lrow = logits + static_cast<int64_t>(r) * n_experts;
  float my_score[4];
  float my_biased[4];
  int my_eid[4];
  int my_cnt = 0;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int e = tid + c * 128;
    if (e < n_experts) {
      const float x = lrow[e];
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      const float s = sqrtf(fmaxf(sp, 0.0f));
      my_score[c] = s;
      my_biased[c] = s + row_bias[e];
      my_eid[c] = e;
      ++my_cnt;
    } else {
      my_score[c] = 0.0f;
      my_biased[c] = ninf;
      my_eid[c] = 0x7fffffff;
    }
  }

  __shared__ float s_wv[4];
  __shared__ float s_ws[4];
  __shared__ int s_we[4];
  __shared__ int s_pick_e;

  int32_t top_e[16];
  float top_s[16];

  for (int k = 0; k < top_k; ++k) {
    float bv = ninf;
    float bs = 0.0f;
    int be = 0x7fffffff;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (c < my_cnt) {
        const float v = my_biased[c];
        const int e = my_eid[c];
        if (v > bv || (v == bv && e < be)) {
          bv = v;
          bs = my_score[c];
          be = e;
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, off);
      const float os = __shfl_down_sync(0xffffffffu, bs, off);
      const int oe = __shfl_down_sync(0xffffffffu, be, off);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        bs = os;
        be = oe;
      }
    }
    if (lane == 0) {
      s_wv[warp] = bv;
      s_ws[warp] = bs;
      s_we[warp] = be;
    }
    __syncthreads();
    if (tid == 0) {
      float gv = s_wv[0];
      float gs = s_ws[0];
      int ge = s_we[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (s_wv[w] > gv || (s_wv[w] == gv && s_we[w] < ge)) {
          gv = s_wv[w];
          gs = s_ws[w];
          ge = s_we[w];
        }
      }
      top_e[k] = ge;
      top_s[k] = gs;
      s_pick_e = ge;
    }
    __syncthreads();
    const int chosen = s_pick_e;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (my_eid[c] == chosen) {
        my_biased[c] = ninf;
      }
    }
  }

  if (tid != 0) return;

  float sum_s = 0.0f;
  for (int k = 0; k < top_k; ++k) sum_s += top_s[k];
  const float inv = (top_k > 1) ? (routed_scaling / (sum_s + 1e-20f)) : routed_scaling;
  float top_w[16];
  float w_tot = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    top_w[k] = top_s[k] * inv;
    w_tot += top_w[k];
  }

  int32_t* prow = pick + static_cast<int64_t>(r) * slots;
  float* wrow = wts + static_cast<int64_t>(r) * slots;
  for (int k = 0; k < top_k; ++k) {
    prow[k] = top_e[k];
    wrow[k] = top_w[k];
  }
  for (int k = top_k; k < slots; ++k) {
    prow[k] = shared_id;
    wrow[k] = 1.0f;
  }

  const int eff_min_k = (oea_min_k < 1) ? 1 : ((oea_min_k > top_k) ? top_k : oea_min_k);
  const bool do_cum = (oea_thresh > 0.0f && oea_thresh < 1.0f);
  const bool do_rel = (rel_thresh > 0.0f && rel_thresh < 1.0f);
  if ((do_cum || do_rel) && eff_min_k < top_k && w_tot > 0.0f) {
    int32_t idx[16];
    float val[16];
    for (int k = 0; k < top_k; ++k) {
      idx[k] = k;
      val[k] = top_w[k];
    }
    for (int i = 1; i < top_k; ++i) {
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
    const float target = do_cum ? (oea_thresh * w_tot) : (2.0f * w_tot);
    const float min_val = do_rel ? (rel_thresh * val[0]) : -1.0f;
    float cum_w = 0.0f;
    int kept = 0;
    for (int i = 0; i < top_k; ++i) {
      if (kept >= eff_min_k && do_rel && val[i] < min_val) break;
      cum_w += val[i];
      ++kept;
      if (kept >= eff_min_k && do_cum && cum_w >= target) break;
    }
    if (kept < top_k) {
      for (int i = kept; i < top_k; ++i) {
        const int s = idx[i];
        prow[s] = -1;
        wrow[s] = 0.0f;
      }
      if (oea_renorm && cum_w > 0.0f) {
        const float rscale = w_tot / cum_w;
        for (int i = 0; i < kept; ++i) {
          const int s = idx[i];
          wrow[s] = val[i] * rscale;
        }
      }
    }
  }
}

__device__ __forceinline__ __half2 sa_e4m3_to_h2(uint8_t s) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  return __half2half2(static_cast<__half>(
      __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s), __NV_E4M3)));
#else
  const uint32_t u = s;
  const uint32_t abs_u = u & 0x7Fu;
  float f = 0.0f;
  if (abs_u != 0x7Fu) {
    const uint32_t sign = (u & 0x80u) << 24;
    const uint32_t exp = abs_u >> 3;
    const uint32_t man = abs_u & 7u;
    f = (exp == 0u) ? __uint_as_float(sign | __float_as_uint(static_cast<float>(man) * (1.0f / 512.0f)))
                    : __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
  }
  return __half2half2(__float2half_rn(f));
#endif
}

__device__ __forceinline__ uint32_t sa_pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162_raw r = __nv_bfloat162_raw(__floats2bfloat162_rn(lo, hi));
  return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

__device__ __forceinline__ uint32_t sa_e2m1_pair_to_f16x2_u32(uint32_t pair_byte, __half2 sc_h2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const __half2 h = __hmul2(static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(
                                static_cast<__nv_fp4x2_storage_t>(pair_byte & 0xFFu), __NV_E2M1)),
                            sc_h2);
  const __half2_raw r = static_cast<__half2_raw>(h);
  return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
#else
  static constexpr float kLut[16] = {
       0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  const float sc = __half2float(__low2half(sc_h2));
  const __half2_raw r =
      __half2_raw(__floats2half2_rn(kLut[pair_byte & 15u] * sc, kLut[(pair_byte >> 4) & 15u] * sc));
  return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
#endif
}

__device__ __forceinline__ uint32_t sa_bf16x2_to_f16x2_u32(uint32_t bf2) {
  const float lo = fminf(fmaxf(__uint_as_float(bf2 << 16), -65504.0f), 65504.0f);
  const float hi = fminf(fmaxf(__uint_as_float(bf2 & 0xFFFF0000u), -65504.0f), 65504.0f);
  const __half2_raw r = __half2_raw(__floats2half2_rn(lo, hi));
  return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

__device__ __forceinline__ void sa_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// 2x-rate SM120a/SM121a FP16-accumulate MMA (107 vs 53.5 TFLOPS on GB10 48 SMs).
__device__ __forceinline__ void sa_mma_m16n8k16_f16_acc(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d01), "+r"(d23)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d01; (void)d23;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ int sa_spart_h2_swz(int h, int pair) {
  return pair ^ (((h >> 1) & 3) << 2);
}

// 42,496 B << 50,176 B -> 2 CTAs/SM with DISJOINT p_f16 (eliminates 1 __syncthreads() per tile!).
struct alignas(128) SparseAttnPrefillSmemF16 {
  uint4 s_kv[32][64];            // 32,768 B (FP16 KV, XOR-swizzled)
  uint32_t s_part_h2[8][16][16]; //  8,192 B (half2 partial QK^T, zero bank conflicts)
  __half p_f16[16][32];          //  1,024 B (disjoint from s_part_h2)
  float m[16];                   //     64 B
  float l[16];                   //     64 B
  float alpha[16];               //     64 B
  int32_t s_cidx[2][32];         //    256 B
  uint32_t s_kvalid_mask[2];     //      8 B
  int32_t s_any_valid[2];        //      8 B
};
static_assert(sizeof(SparseAttnPrefillSmemF16) <= 50176,
              "SparseAttnPrefillSmemF16 must fit 2 CTAs/SM on SM121a");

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

__device__ __forceinline__ void sa_cp_async16_ca(void* smem_ptr, const void* glob_ptr,
                                                 int src_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(addr), "l"(glob_ptr), "r"(src_size)
               : "memory");
#else
  if (src_size == 16) {
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(glob_ptr);
  } else {
    *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
  }
#endif
}

__device__ __forceinline__ void sa_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void sa_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void sa_bar_sync_256(int bar_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("bar.sync %0, 256;\n" : : "r"(bar_id) : "memory");
#else
  (void)bar_id;
  __syncthreads();
#endif
}

__device__ __forceinline__ size_t sa_nvfp4_sf_offset(int row, int kb, int K_blocks_pad4) {
  const size_t tile_r = static_cast<size_t>(row >> 7);
  const size_t tile_k = static_cast<size_t>(kb >> 2);
  const size_t r4 = static_cast<size_t>((row >> 5) & 3);
  const size_t r32 = static_cast<size_t>(row & 31);
  const size_t k4 = static_cast<size_t>(kb & 3);
  return ((tile_r * static_cast<size_t>(K_blocks_pad4 >> 2) + tile_k) << 9) + (r32 << 4) +
         (r4 << 2) + k4;
}

__device__ __forceinline__ void sa_quant16_quad_nvfp4(float v0a, float v1a, float v0b, float v1b,
                                                      int lane, uint32_t& w_lo, uint32_t& w_hi,
                                                      uint8_t& sc_raw) {
  float am = fmaxf(fmaxf(fabsf(v0a), fabsf(v1a)), fmaxf(fabsf(v0b), fabsf(v1b)));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2, 4));
  const float sc_f = fminf(am * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sr = __nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
  const float sc_q = __half2float(__nv_cvt_fp8_to_halfraw(sr, __NV_E4M3));
  const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
  const uint32_t b_lo = static_cast<uint32_t>(__nv_cvt_float2_to_fp4x2(
                            make_float2(v0a * inv_sc, v1a * inv_sc), __NV_E2M1, cudaRoundNearest)) &
                        0xFFu;
  const uint32_t b_hi = static_cast<uint32_t>(__nv_cvt_float2_to_fp4x2(
                            make_float2(v0b * inv_sc, v1b * inv_sc), __NV_E2M1, cudaRoundNearest)) &
                        0xFFu;
  const int base = lane & ~3;
  w_lo = __shfl_sync(0xFFFFFFFFu, b_lo, base + 0) |
         (__shfl_sync(0xFFFFFFFFu, b_lo, base + 1) << 8) |
         (__shfl_sync(0xFFFFFFFFu, b_lo, base + 2) << 16) |
         (__shfl_sync(0xFFFFFFFFu, b_lo, base + 3) << 24);
  w_hi = __shfl_sync(0xFFFFFFFFu, b_hi, base + 0) |
         (__shfl_sync(0xFFFFFFFFu, b_hi, base + 1) << 8) |
         (__shfl_sync(0xFFFFFFFFu, b_hi, base + 2) << 16) |
         (__shfl_sync(0xFFFFFFFFu, b_hi, base + 3) << 24);
  sc_raw = static_cast<uint8_t>(sr);
}

__global__ void __launch_bounds__(256)
k_convert_bf16_to_f16_vec(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_u4) return;
  uint4 v = __ldg(src + i);
  v.x = sa_bf16x2_to_f16x2_u32(v.x);
  v.y = sa_bf16x2_to_f16x2_u32(v.y);
  v.z = sa_bf16x2_to_f16x2_u32(v.z);
  v.w = sa_bf16x2_to_f16x2_u32(v.w);
  dst[i] = v;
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

// Bank-conflict-free bijection on col in [0..31] for s_part[w][h][col]:
// Maps all 32 lanes (gid=0..7, t4=0..3) to 32 distinct SMEM banks on both write and read!
__device__ __forceinline__ int sa_spart_swz(int h, int col) {
  return col ^ ((h & 3) << 3) ^ ((h >> 2) & 1);
}

// 49,664 bytes <= 50,176 bytes -> guarantees 2 CTAs/SM on SM120a/SM121a.
struct alignas(128) SparseAttnPrefillSmem {
  uint4 s_kv[32][64];          // 32,768 B (XOR-swizzled: c8 ^ (row & 7), zero bank conflicts)
  union {
    float s_part[8][16][32];       // 16,384 B (8 warps x 16 heads x 32 keys, XOR-swizzled)
    __nv_bfloat16 p_bf16[16][32];  //  1,024 B (Phase A BF16)
    __half p_f16[16][32];          //  1,024 B (Phase B FP16)
  } u;
  float m[16];                 //  64 B
  float l[16];                 //  64 B
  float alpha[16];             //  64 B
  int32_t s_cidx[2][32];       // 256 B (double-buffered for pipelined Phase B gather)
  uint32_t s_kvalid_mask[2];   //   8 B (bitmask over 32 keys)
  int32_t s_any_valid[2];      //   8 B
};
static_assert(sizeof(SparseAttnPrefillSmem) <= 50176,
              "SparseAttnPrefillSmem must fit 2 CTAs/SM on SM121a");

// Native 8-warp Split-D Tensor-Core Sparse Attention Prefill + Fused Inverse RoPE:
//   - Grid: dim3(rows), Block: 256 threads (8 warps), 1 query token per CTA.
//   - hl = 16, hd = 512 (warp w owns dims [w*64, w*64+63]), rd_dim = 64 (Warp 7 = dims 448..511),
//     window = 128 (4 x BN=32 tiles), optional compressed FP4 KV (split-half E2M1 + E4M3FN 1x16).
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
    // 1. QK^T: S_part[16, 32] = Q[16, 64] @ K_tile[32, 64]^T via m16n8k16 BF16 Tensor Cores.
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

#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
      const int c0 = ki * 8 + 2 * t4;
      smem.u.s_part[wid][gid][sa_spart_swz(gid, c0)] = s_acc[ki][0];
      smem.u.s_part[wid][gid][sa_spart_swz(gid, c0 + 1)] = s_acc[ki][1];
      smem.u.s_part[wid][gid + 8][sa_spart_swz(gid + 8, c0)] = s_acc[ki][2];
      smem.u.s_part[wid][gid + 8][sa_spart_swz(gid + 8, c0 + 1)] = s_acc[ki][3];
    }
    __syncthreads();

    // 2. Online softmax across 8 warps: warp wid reduces heads (wid*2, wid*2+1), lane = key 0..31.
    const bool k_valid = ((smem.s_kvalid_mask[0] >> lane) & 1u) != 0u;
    __nv_bfloat16 p_reg[2];
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int h = wid * 2 + hi;
      float sc = ninf;
      if (k_valid) {
        const int c_swz = sa_spart_swz(h, lane);
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += smem.u.s_part[w][h][c_swz];
        sc = sum * scale_log2e;
      }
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
      p_reg[hi] = __float2bfloat16_rn(p);
    }
    __syncthreads();  // Finish reading smem.u.s_part before writing smem.u.p_bf16.

    smem.u.p_bf16[wid * 2 + 0][lane] = p_reg[0];
    smem.u.p_bf16[wid * 2 + 1][lane] = p_reg[1];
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

    const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(&smem.u.p_bf16[0][0]);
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
    __syncthreads();  // Finish reading smem.s_kv before next tile overwrites it.
  };

  // Phase A: Causal Sliding Window (WIN = 128, up to 4 x BN=32 tiles).
  const int64_t win_floor = q_pos - 127;
  const int64_t k_start = (wlo > win_floor) ? wlo : win_floor;
  const int n_win = (q_pos >= k_start) ? static_cast<int>(q_pos - k_start + 1) : 0;
  const int n_wblk = (n_win + 31) >> 5;
  const int w_row_base = tid >> 6;  // 0..3
  const int w_c8 = tid & 63;        // 0..63

  for (int wb = 0; wb < n_wblk; ++wb) {
    if (tid < 32) {
      const int64_t kp = k_start + static_cast<int64_t>(wb * 32 + tid);
      const int64_t src_row = kp - wlo;
      const bool valid = (kp <= q_pos) && (src_row >= 0) && (src_row < wsrc_rows);
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, valid ? 1 : 0);
      if (tid == 0) smem.s_kvalid_mask[0] = mask;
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
    process_kv_tile();
  }

  // Phase B: Compressed FP4 KV (split-half E2M1 nibbles [n_comp, 256] + E4M3FN scales [n_comp, 32]).
  // Hardware E4M3->FP16 scale decode + hardware FP4->FP16 (cvt+hmul2) + m16n8k16.f16 TC +
  // pipelined next-tile cidx/COMP_CODES gather overlapped behind QK^T/PV Tensor Core MMAs!
  if (n_idx > 0 && COMP_CODES != nullptr && COMP_SCALES != nullptr && IDX != nullptr) {
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      q_frag[k16][0] = sa_bf16x2_to_f16x2_u32(q_frag[k16][0]);
      q_frag[k16][1] = sa_bf16x2_to_f16x2_u32(q_frag[k16][1]);
      q_frag[k16][2] = sa_bf16x2_to_f16x2_u32(q_frag[k16][2]);
      q_frag[k16][3] = sa_bf16x2_to_f16x2_u32(q_frag[k16][3]);
    }

    const int64_t* idx_row = IDX + static_cast<int64_t>(r) * n_idx;
    const int n_cblk = (n_idx + 31) >> 5;
    const int c_row_base = tid >> 5;  // 0..7
    const int c_g = tid & 31;         // 0..31 (8 bytes -> 8 lo dims + 8 hi dims)

    auto load_cidx_slot = [&](int cb, int slot) {
      if (tid < 32) {
        const int ci = cb * 32 + tid;
        const int64_t cidx = (ci < n_idx) ? __ldg(idx_row + ci) : -1;
        smem.s_cidx[slot][tid] = static_cast<int32_t>(cidx);
        const bool valid = (cidx >= 0);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, valid ? 1 : 0);
        if (tid == 0) {
          smem.s_kvalid_mask[slot] = mask;
          smem.s_any_valid[slot] = (mask != 0u) ? 1 : 0;
        }
      }
    };

    load_cidx_slot(0, 0);
    __syncthreads();

    uint2 raw8_cur[4];
    uint8_t sc_lo_cur[4], sc_hi_cur[4];
    bool valid_cur[4];
    if (smem.s_any_valid[0] != 0) {
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int j = rr * 8 + c_row_base;
        const int64_t cidx = smem.s_cidx[0][j];
        valid_cur[rr] = (cidx >= 0);
        if (cidx >= 0) {
          raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
              COMP_CODES + cidx * 256 + static_cast<int64_t>(c_g) * 8));
          sc_lo_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
          sc_hi_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
        }
      }
    }

    for (int cb = 0; cb < n_cblk; ++cb) {
      const int cur = cb & 1;
      const int nxt = cur ^ 1;
      const bool has_next = (cb + 1 < n_cblk);
      if (has_next) load_cidx_slot(cb + 1, nxt);

      if (smem.s_any_valid[cur] == 0) {
        __syncthreads();
        if (has_next && smem.s_any_valid[nxt] != 0) {
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            const int j = rr * 8 + c_row_base;
            const int64_t cidx = smem.s_cidx[nxt][j];
            valid_cur[rr] = (cidx >= 0);
            if (cidx >= 0) {
              raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
                  COMP_CODES + cidx * 256 + static_cast<int64_t>(c_g) * 8));
              sc_lo_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
              sc_hi_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
            }
          }
        }
        continue;
      }

#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int j = rr * 8 + c_row_base;
        if (valid_cur[rr]) {
          const __half2 sc_lo_h2 = sa_e4m3_to_h2(sc_lo_cur[rr]);
          const __half2 sc_hi_h2 = sa_e4m3_to_h2(sc_hi_cur[rr]);
          const uint32_t w0 = raw8_cur[rr].x;
          const uint32_t w1 = raw8_cur[rr].y;
          const uint32_t w0_lo = (w0 & 0x000F000Fu) | ((w0 >> 4) & 0x00F000F0u);
          const uint32_t w1_lo = (w1 & 0x000F000Fu) | ((w1 >> 4) & 0x00F000F0u);
          const uint32_t w0_hi = ((w0 >> 4) & 0x000F000Fu) | ((w0 >> 8) & 0x00F000F0u);
          const uint32_t w1_hi = ((w1 >> 4) & 0x000F000Fu) | ((w1 >> 8) & 0x00F000F0u);

          const uint4 v_lo = make_uint4(
              sa_e2m1_pair_to_f16x2_u32(w0_lo, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w0_lo >> 16, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_lo, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_lo >> 16, sc_lo_h2));
          const uint4 v_hi = make_uint4(
              sa_e2m1_pair_to_f16x2_u32(w0_hi, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w0_hi >> 16, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_hi, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_hi >> 16, sc_hi_h2));

          smem.s_kv[j][c_g ^ (j & 7)] = v_lo;
          smem.s_kv[j][(32 + c_g) ^ (j & 7)] = v_hi;
        } else {
          smem.s_kv[j][c_g ^ (j & 7)] = make_uint4(0u, 0u, 0u, 0u);
          smem.s_kv[j][(32 + c_g) ^ (j & 7)] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      if (has_next && smem.s_any_valid[nxt] != 0) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const int j = rr * 8 + c_row_base;
          const int64_t cidx = smem.s_cidx[nxt][j];
          valid_cur[rr] = (cidx >= 0);
          if (cidx >= 0) {
            raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
                COMP_CODES + cidx * 256 + static_cast<int64_t>(c_g) * 8));
            sc_lo_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
            sc_hi_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
          }
        }
      }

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
          sa_mma_m16n8k16_f16(s_acc[ki][0], s_acc[ki][1], s_acc[ki][2], s_acc[ki][3],
                              q_frag[k16][0], q_frag[k16][1], q_frag[k16][2], q_frag[k16][3], b0,
                              b1);
        }
      }
#pragma unroll
      for (int ki = 0; ki < 4; ++ki) {
        const int c0 = ki * 8 + 2 * t4;
        smem.u.s_part[wid][gid][sa_spart_swz(gid, c0)] = s_acc[ki][0];
        smem.u.s_part[wid][gid][sa_spart_swz(gid, c0 + 1)] = s_acc[ki][1];
        smem.u.s_part[wid][gid + 8][sa_spart_swz(gid + 8, c0)] = s_acc[ki][2];
        smem.u.s_part[wid][gid + 8][sa_spart_swz(gid + 8, c0 + 1)] = s_acc[ki][3];
      }
      __syncthreads();

      const bool k_valid = ((smem.s_kvalid_mask[cur] >> lane) & 1u) != 0u;
      __half p_reg[2];
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int h = wid * 2 + hi;
        float sc = ninf;
        if (k_valid) {
          const int c_swz = sa_spart_swz(h, lane);
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum += smem.u.s_part[w][h][c_swz];
          sc = sum * scale_log2e;
        }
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
        p_reg[hi] = __float2half_rn(p);
      }
      __syncthreads();

      smem.u.p_f16[wid * 2 + 0][lane] = p_reg[0];
      smem.u.p_f16[wid * 2 + 1][lane] = p_reg[1];
      __syncthreads();

      const float a0 = smem.alpha[gid];
      const float a1 = smem.alpha[gid + 8];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] *= a0;
        o_acc[ni][1] *= a0;
        o_acc[ni][2] *= a1;
        o_acc[ni][3] *= a1;
      }

      const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(&smem.u.p_f16[0][0]);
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
          sa_mma_m16n8k16_f16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3], pa0, pa1,
                              pa2, pa3, b0, b1);
        }
      }
      __syncthreads();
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

// 2x-rate FP16-accumulate Blackwell SM121a Sparse Attention Prefill (Q pre-scaled by 0.125 = 2^-3
// for zero overflow & zero mantissa loss; FP32 online softmax & FP32 O accumulator across tiles;
// disjoint p_f16 eliminates 1 __syncthreads() per tile).
__global__ void __launch_bounds__(256, 2)
k_dsv41_sparse_attn_prefill_f16acc_sm120(
    const __nv_bfloat16* __restrict__ Q, const uint4* __restrict__ WSRC,
    const uint4* __restrict__ WSRC_F16, const int64_t* __restrict__ WLO,
    const uint8_t* __restrict__ COMP_CODES, const uint8_t* __restrict__ COMP_SCALES,
    const int64_t* __restrict__ IDX, const int64_t* __restrict__ POS,
    const float* __restrict__ SINK, const float* __restrict__ COS,
    const float* __restrict__ SIN, __nv_bfloat16* __restrict__ OUT,
    uint32_t* __restrict__ OUT_Q4_u32, uint8_t* __restrict__ OUT_SF, float scale, int rows,
    int h_stride, int out_h_stride, int wsrc_rows, int n_idx, int fuse_q_rope, int out_groups,
    int out_nv_rows) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;

  extern __shared__ uint8_t dyn_smem_raw[];
  auto& smem = *reinterpret_cast<SparseAttnPrefillSmemF16*>(dyn_smem_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int64_t q_pos = __ldg(POS + r);
  const int64_t wlo = __ldg(WLO);
  const float ninf = __int_as_float(0xFF800000u);
  constexpr float kLog2E = 1.4426950408889634074f;
  // Q is pre-scaled by 0.125 (2^-3, exact exponent shift) so QK^T partial dot products over 64
  // dims stay ~9x below FP16 max (65504); multiply back by 8.0 in FP32 during softmax.
  const float scale_log2e_x8 = scale * kLog2E * 8.0f;

  if (tid < 16) {
    const float sk = (SINK != nullptr) ? __ldg(SINK + tid) : ninf;
    smem.m[tid] = (sk > -1e30f) ? (sk * kLog2E) : ninf;
    smem.l[tid] = (sk > -1e30f) ? 1.0f : 0.0f;
  }
  __syncthreads();

  const __half2 q_prescale = __float2half2_rn(0.125f);
  auto bf2_to_f16_scaled = [&](uint32_t bf2) -> uint32_t {
    const uint32_t h2u = sa_bf16x2_to_f16x2_u32(bf2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&h2u), q_prescale);
    return *reinterpret_cast<const uint32_t*>(&h2);
  };
  auto bf2_rope_to_f16_scaled = [&](uint32_t bf2, float cs, float sn) -> uint32_t {
    const float a = __uint_as_float(bf2 << 16);
    const float b = __uint_as_float(bf2 & 0xFFFF0000u);
    const float r0 = fminf(fmaxf(fmaf(a, cs, -b * sn) * 0.125f, -65504.0f), 65504.0f);
    const float r1 = fminf(fmaxf(fmaf(b, cs, a * sn) * 0.125f, -65504.0f), 65504.0f);
    const __half2_raw hr = __half2_raw(__floats2half2_rn(r0, r1));
    return static_cast<uint32_t>(hr.x) | (static_cast<uint32_t>(hr.y) << 16);
  };

  uint32_t q_frag[4][4];
  {
    const __nv_bfloat16* q_row =
        Q + static_cast<int64_t>(r) * static_cast<int64_t>(h_stride) * 512;
    const bool do_fwd_q_rope =
        (fuse_q_rope != 0) && (wid == 7) && (COS != nullptr) && (SIN != nullptr);
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int d_base = wid * 64 + k16 * 16;
      const uint32_t raw0 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 2 * t4));
      const uint32_t raw1 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 2 * t4));
      const uint32_t raw2 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 8 + 2 * t4));
      const uint32_t raw3 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 8 + 2 * t4));
      if (do_fwd_q_rope) {
        const int64_t t0 = q_pos * 32 + static_cast<int64_t>(k16 * 8 + t4);
        const int64_t t1 = t0 + 4;
        const float c0 = __ldg(COS + t0);
        const float s0 = __ldg(SIN + t0);
        const float c1 = __ldg(COS + t1);
        const float s1 = __ldg(SIN + t1);
        q_frag[k16][0] = bf2_rope_to_f16_scaled(raw0, c0, s0);
        q_frag[k16][1] = bf2_rope_to_f16_scaled(raw1, c0, s0);
        q_frag[k16][2] = bf2_rope_to_f16_scaled(raw2, c1, s1);
        q_frag[k16][3] = bf2_rope_to_f16_scaled(raw3, c1, s1);
      } else {
        q_frag[k16][0] = bf2_to_f16_scaled(raw0);
        q_frag[k16][1] = bf2_to_f16_scaled(raw1);
        q_frag[k16][2] = bf2_to_f16_scaled(raw2);
        q_frag[k16][3] = bf2_to_f16_scaled(raw3);
      }
    }
  }

  float o_acc[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    o_acc[ni][0] = 0.0f;
    o_acc[ni][1] = 0.0f;
    o_acc[ni][2] = 0.0f;
    o_acc[ni][3] = 0.0f;
  }

  const auto run_tile_f16 = [&](int mask_slot) {
    uint32_t s_acc[4][2];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
      s_acc[ki][0] = 0u;
      s_acc[ki][1] = 0u;
    }
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
      const int r_ld = ki * 8 + (lane & 7);
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16) {
        const int c_ld = wid * 8 + k16 * 2 + ((lane >> 3) & 1);
        uint32_t b0, b1;
        sa_ldmatrix_x2(b0, b1, &smem.s_kv[r_ld][c_ld ^ (r_ld & 7)]);
        sa_mma_m16n8k16_f16_acc(s_acc[ki][0], s_acc[ki][1], q_frag[k16][0], q_frag[k16][1],
                                q_frag[k16][2], q_frag[k16][3], b0, b1);
      }
    }
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
      const int pair = ki * 4 + t4;
      smem.s_part_h2[wid][gid][sa_spart_h2_swz(gid, pair)] = s_acc[ki][0];
      smem.s_part_h2[wid][gid + 8][sa_spart_h2_swz(gid + 8, pair)] = s_acc[ki][1];
    }
    __syncthreads();

    const bool k_valid = ((smem.s_kvalid_mask[mask_slot] >> lane) & 1u) != 0u;
    const int r_pair = lane >> 1;
    const int r_hi = lane & 1;
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int h = wid * 2 + hi;
      float sc = ninf;
      if (k_valid) {
        const int p_swz = sa_spart_h2_swz(h, r_pair);
        const uint32_t u0 = smem.s_part_h2[0][h][p_swz];
        const uint32_t u1 = smem.s_part_h2[1][h][p_swz];
        const uint32_t u2 = smem.s_part_h2[2][h][p_swz];
        const uint32_t u3 = smem.s_part_h2[3][h][p_swz];
        const uint32_t u4 = smem.s_part_h2[4][h][p_swz];
        const uint32_t u5 = smem.s_part_h2[5][h][p_swz];
        const uint32_t u6 = smem.s_part_h2[6][h][p_swz];
        const uint32_t u7 = smem.s_part_h2[7][h][p_swz];
        const __half2 h01 = __hadd2(*reinterpret_cast<const __half2*>(&u0),
                                    *reinterpret_cast<const __half2*>(&u1));
        const __half2 h23 = __hadd2(*reinterpret_cast<const __half2*>(&u2),
                                    *reinterpret_cast<const __half2*>(&u3));
        const __half2 h45 = __hadd2(*reinterpret_cast<const __half2*>(&u4),
                                    *reinterpret_cast<const __half2*>(&u5));
        const __half2 h67 = __hadd2(*reinterpret_cast<const __half2*>(&u6),
                                    *reinterpret_cast<const __half2*>(&u7));
        const __half2 h03 = __hadd2(h01, h23);
        const __half2 h47 = __hadd2(h45, h67);
        const float2 f03 = __half22float2(h03);
        const float2 f47 = __half22float2(h47);
        const float sum = r_hi ? (f03.y + f47.y) : (f03.x + f47.x);
        sc = sum * scale_log2e_x8;
      }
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
      // p_f16 is disjoint from s_part_h2 -> write immediately with zero extra __syncthreads()!
      smem.p_f16[h][lane] = __float2half_rn(p);
    }
    __syncthreads();

    const float a0 = smem.alpha[gid];
    const float a1 = smem.alpha[gid + 8];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      o_acc[ni][0] *= a0;
      o_acc[ni][1] *= a0;
      o_acc[ni][2] *= a1;
      o_acc[ni][3] *= a1;
    }

    uint32_t dO[8][2];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      dO[ni][0] = 0u;
      dO[ni][1] = 0u;
    }
    const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(&smem.p_f16[0][0]);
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
        sa_mma_m16n8k16_f16_acc(dO[ni][0], dO[ni][1], pa0, pa1, pa2, pa3, b0, b1);
      }
    }
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dO[ni][0]));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dO[ni][1]));
      o_acc[ni][0] += f01.x;
      o_acc[ni][1] += f01.y;
      o_acc[ni][2] += f23.x;
      o_acc[ni][3] += f23.y;
    }
    __syncthreads();
  };

  // Phase A: Causal Sliding Window (WIN = 128, up to 4 x BN=32 tiles).
  const int64_t win_floor = q_pos - 127;
  const int64_t k_start = (wlo > win_floor) ? wlo : win_floor;
  const int n_win = (q_pos >= k_start) ? static_cast<int>(q_pos - k_start + 1) : 0;
  const int n_wblk = (n_win + 31) >> 5;
  const int w_row_base = tid >> 6;
  const int w_c8 = tid & 63;

  if (WSRC_F16 != nullptr) {
    const bool full_win =
        (n_win == 128) && (k_start >= wlo) && ((q_pos - wlo) < static_cast<int64_t>(wsrc_rows));
    if (full_win) {
      if (tid == 0) smem.s_kvalid_mask[0] = 0xFFFFFFFFu;
      const int64_t sr0 = k_start - wlo;
      for (int wb = 0; wb < 4; ++wb) {
        const int64_t base_sr = sr0 + static_cast<int64_t>(wb * 32);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          const int j = rr * 4 + w_row_base;
          sa_cp_async16_ca(&smem.s_kv[j][w_c8 ^ (j & 7)],
                           WSRC_F16 + (base_sr + j) * 64 + w_c8, 16);
        }
        sa_cp_async_commit();
        sa_cp_async_wait0();
        __syncthreads();
        run_tile_f16(0);
      }
    } else {
      for (int wb = 0; wb < n_wblk; ++wb) {
        if (tid < 32) {
          const int64_t kp = k_start + static_cast<int64_t>(wb * 32 + tid);
          const int64_t src_row = kp - wlo;
          const bool valid = (kp <= q_pos) && (src_row >= 0) && (src_row < wsrc_rows);
          const uint32_t mask = __ballot_sync(0xFFFFFFFFu, valid ? 1 : 0);
          if (tid == 0) smem.s_kvalid_mask[0] = mask;
        }
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          const int j = rr * 4 + w_row_base;
          const int64_t kp = k_start + static_cast<int64_t>(wb * 32 + j);
          const int64_t src_row = kp - wlo;
          const bool valid = (kp <= q_pos) && (src_row >= 0) && (src_row < wsrc_rows);
          const uint4* src_ptr = valid ? (WSRC_F16 + src_row * 64 + w_c8) : WSRC_F16;
          sa_cp_async16_ca(&smem.s_kv[j][w_c8 ^ (j & 7)], src_ptr, valid ? 16 : 0);
        }
        sa_cp_async_commit();
        sa_cp_async_wait0();
        __syncthreads();
        run_tile_f16(0);
      }
    }
  } else {
    for (int wb = 0; wb < n_wblk; ++wb) {
      if (tid < 32) {
        const int64_t kp = k_start + static_cast<int64_t>(wb * 32 + tid);
        const int64_t src_row = kp - wlo;
        const bool valid = (kp <= q_pos) && (src_row >= 0) && (src_row < wsrc_rows);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, valid ? 1 : 0);
        if (tid == 0) smem.s_kvalid_mask[0] = mask;
      }
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        const int j = rr * 4 + w_row_base;
        const int64_t kp = k_start + static_cast<int64_t>(wb * 32 + j);
        const int64_t src_row = kp - wlo;
        const bool valid = (kp <= q_pos) && (src_row >= 0) && (src_row < wsrc_rows);
        uint4 wv = valid ? __ldg(WSRC + src_row * 64 + w_c8) : make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
          wv.x = sa_bf16x2_to_f16x2_u32(wv.x);
          wv.y = sa_bf16x2_to_f16x2_u32(wv.y);
          wv.z = sa_bf16x2_to_f16x2_u32(wv.z);
          wv.w = sa_bf16x2_to_f16x2_u32(wv.w);
        }
        smem.s_kv[j][w_c8 ^ (j & 7)] = wv;
      }
      __syncthreads();
      run_tile_f16(0);
    }
  }

  // Phase B: Compressed FP4 KV (pipelined next-tile cidx/COMP_CODES gather + 2x FP16-acc TC).
  if (n_idx > 0 && COMP_CODES != nullptr && COMP_SCALES != nullptr && IDX != nullptr) {
    const int64_t* idx_row = IDX + static_cast<int64_t>(r) * n_idx;
    const int n_cblk = (n_idx + 31) >> 5;
    const int c_row_base = tid >> 5;
    const int c_g = tid & 31;

    auto load_cidx_slot = [&](int cb, int slot) {
      if (tid < 32) {
        const int ci = cb * 32 + tid;
        const int64_t cidx = (ci < n_idx) ? __ldg(idx_row + ci) : -1;
        smem.s_cidx[slot][tid] = static_cast<int32_t>(cidx);
        const bool valid = (cidx >= 0);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, valid ? 1 : 0);
        if (tid == 0) {
          smem.s_kvalid_mask[slot] = mask;
          smem.s_any_valid[slot] = (mask != 0u) ? 1 : 0;
        }
      }
    };

    load_cidx_slot(0, 0);
    __syncthreads();

    uint2 raw8_cur[4];
    uint8_t sc_lo_cur[4], sc_hi_cur[4];
    bool valid_cur[4];
    if (smem.s_any_valid[0] != 0) {
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int j = rr * 8 + c_row_base;
        const int64_t cidx = smem.s_cidx[0][j];
        valid_cur[rr] = (cidx >= 0);
        if (cidx >= 0) {
          raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
              COMP_CODES + cidx * 256 + static_cast<int64_t>(c_g) * 8));
          sc_lo_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
          sc_hi_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
        }
      }
    }

    for (int cb = 0; cb < n_cblk; ++cb) {
      const int cur = cb & 1;
      const int nxt = cur ^ 1;
      const bool has_next = (cb + 1 < n_cblk);
      if (has_next) load_cidx_slot(cb + 1, nxt);

      if (smem.s_any_valid[cur] == 0) {
        __syncthreads();
        if (has_next && smem.s_any_valid[nxt] != 0) {
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            const int j = rr * 8 + c_row_base;
            const int64_t cidx = smem.s_cidx[nxt][j];
            valid_cur[rr] = (cidx >= 0);
            if (cidx >= 0) {
              raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
                  COMP_CODES + cidx * 256 + static_cast<int64_t>(c_g) * 8));
              sc_lo_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
              sc_hi_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
            }
          }
        }
        continue;
      }

#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int j = rr * 8 + c_row_base;
        if (valid_cur[rr]) {
          const __half2 sc_lo_h2 = sa_e4m3_to_h2(sc_lo_cur[rr]);
          const __half2 sc_hi_h2 = sa_e4m3_to_h2(sc_hi_cur[rr]);
          const uint32_t w0 = raw8_cur[rr].x;
          const uint32_t w1 = raw8_cur[rr].y;
          const uint32_t w0_lo = (w0 & 0x000F000Fu) | ((w0 >> 4) & 0x00F000F0u);
          const uint32_t w1_lo = (w1 & 0x000F000Fu) | ((w1 >> 4) & 0x00F000F0u);
          const uint32_t w0_hi = ((w0 >> 4) & 0x000F000Fu) | ((w0 >> 8) & 0x00F000F0u);
          const uint32_t w1_hi = ((w1 >> 4) & 0x000F000Fu) | ((w1 >> 8) & 0x00F000F0u);

          const uint4 v_lo = make_uint4(
              sa_e2m1_pair_to_f16x2_u32(w0_lo, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w0_lo >> 16, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_lo, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_lo >> 16, sc_lo_h2));
          const uint4 v_hi = make_uint4(
              sa_e2m1_pair_to_f16x2_u32(w0_hi, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w0_hi >> 16, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_hi, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_hi >> 16, sc_hi_h2));

          smem.s_kv[j][c_g ^ (j & 7)] = v_lo;
          smem.s_kv[j][(32 + c_g) ^ (j & 7)] = v_hi;
        } else {
          smem.s_kv[j][c_g ^ (j & 7)] = make_uint4(0u, 0u, 0u, 0u);
          smem.s_kv[j][(32 + c_g) ^ (j & 7)] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      if (has_next && smem.s_any_valid[nxt] != 0) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const int j = rr * 8 + c_row_base;
          const int64_t cidx = smem.s_cidx[nxt][j];
          valid_cur[rr] = (cidx >= 0);
          if (cidx >= 0) {
            raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
                COMP_CODES + cidx * 256 + static_cast<int64_t>(c_g) * 8));
            sc_lo_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
            sc_hi_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
          }
        }
      }

      run_tile_f16(cur);
    }
  }

  const float inv_l0 = (smem.l[gid] > 0.0f) ? (1.0f / smem.l[gid]) : 0.0f;
  const float inv_l1 = (smem.l[gid + 8] > 0.0f) ? (1.0f / smem.l[gid + 8]) : 0.0f;
  const bool do_inv_rope = (wid == 7) && (COS != nullptr) && (SIN != nullptr);

  if (OUT_Q4_u32 != nullptr && OUT_SF != nullptr) {
    const int g0 = (out_groups == 2) ? 0 : (gid >> 2);
    const int g1 = (out_groups == 2) ? 1 : ((gid + 8) >> 2);
    const int lh = (out_groups == 2) ? gid : (gid & 3);
    const int kb_pad4 = (out_groups == 2) ? 256 : 128;
    const size_t q4_row_u32 = static_cast<size_t>(kb_pad4) * 2ull;
    const size_t q4_group_u32 = static_cast<size_t>(out_nv_rows) * q4_row_u32;
    const size_t sf_group_bytes =
        (static_cast<size_t>(out_nv_rows + 127) & ~127ull) * static_cast<size_t>(kb_pad4);
    uint32_t sf4_0 = 0u;
    uint32_t sf4_1 = 0u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int ni0 = p * 2;
      const int ni1 = ni0 + 1;
      float v0a = o_acc[ni0][0] * inv_l0;
      float v1a = o_acc[ni0][1] * inv_l0;
      float v2a = o_acc[ni0][2] * inv_l1;
      float v3a = o_acc[ni0][3] * inv_l1;
      float v0b = o_acc[ni1][0] * inv_l0;
      float v1b = o_acc[ni1][1] * inv_l0;
      float v2b = o_acc[ni1][2] * inv_l1;
      float v3b = o_acc[ni1][3] * inv_l1;
      if (do_inv_rope) {
        const int64_t ta = q_pos * 32 + static_cast<int64_t>(ni0 * 4 + t4);
        const float ca = __ldg(COS + ta);
        const float sa = -__ldg(SIN + ta);
        const float r0a = fmaf(v0a, ca, -v1a * sa);
        const float r1a = fmaf(v1a, ca, v0a * sa);
        const float r2a = fmaf(v2a, ca, -v3a * sa);
        const float r3a = fmaf(v3a, ca, v2a * sa);
        v0a = r0a; v1a = r1a; v2a = r2a; v3a = r3a;

        const int64_t tb = ta + 4;
        const float cb = __ldg(COS + tb);
        const float sb = -__ldg(SIN + tb);
        const float r0b = fmaf(v0b, cb, -v1b * sb);
        const float r1b = fmaf(v1b, cb, v0b * sb);
        const float r2b = fmaf(v2b, cb, -v3b * sb);
        const float r3b = fmaf(v3b, cb, v2b * sb);
        v0b = r0b; v1b = r1b; v2b = r2b; v3b = r3b;
      }
      uint32_t w_lo0, w_hi0, w_lo1, w_hi1;
      uint8_t sc0, sc1;
      sa_quant16_quad_nvfp4(v0a, v1a, v0b, v1b, lane, w_lo0, w_hi0, sc0);
      sa_quant16_quad_nvfp4(v2a, v3a, v2b, v3b, lane, w_lo1, w_hi1, sc1);
      if (t4 == 0) {
        const int kb = lh * 32 + wid * 4 + p;
        *reinterpret_cast<uint2*>(OUT_Q4_u32 + static_cast<size_t>(g0) * q4_group_u32 +
                                  static_cast<size_t>(r) * q4_row_u32 + kb * 2) =
            make_uint2(w_lo0, w_hi0);
        *reinterpret_cast<uint2*>(OUT_Q4_u32 + static_cast<size_t>(g1) * q4_group_u32 +
                                  static_cast<size_t>(r) * q4_row_u32 + kb * 2) =
            make_uint2(w_lo1, w_hi1);
        sf4_0 |= (static_cast<uint32_t>(sc0) << (p * 8));
        sf4_1 |= (static_cast<uint32_t>(sc1) << (p * 8));
      }
    }
    if (t4 == 0) {
      const int kb_base = lh * 32 + wid * 4;
      const size_t sf_off = sa_nvfp4_sf_offset(r, kb_base, kb_pad4);
      *reinterpret_cast<uint32_t*>(OUT_SF + static_cast<size_t>(g0) * sf_group_bytes + sf_off) =
          sf4_0;
      *reinterpret_cast<uint32_t*>(OUT_SF + static_cast<size_t>(g1) * sf_group_bytes + sf_off) =
          sf4_1;
    }
  } else {
    __nv_bfloat16* out_row =
        OUT + static_cast<int64_t>(r) * static_cast<int64_t>(out_h_stride) * 512;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      float v0 = o_acc[ni][0] * inv_l0;
      float v1 = o_acc[ni][1] * inv_l0;
      float v2 = o_acc[ni][2] * inv_l1;
      float v3 = o_acc[ni][3] * inv_l1;
      if (do_inv_rope) {
        const int64_t t = q_pos * 32 + static_cast<int64_t>(ni * 4 + t4);
        const float c = __ldg(COS + t);
        const float s = -__ldg(SIN + t);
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
}

// 8-warp Split-D Blackwell SM120a/SM121a Sparse Attention Decode (1-pass + tile-balanced Split-K):
//   - Same exact 2x FP16-acc MMA + FP32 online softmax + FP32 O accumulator + fused inverse RoPE
//     as k_dsv41_sparse_attn_prefill_f16acc_sm120, adapted for per-row ring-buffer window (WBASE[r]
//     + mod(kp, ring_rows)) and per-row compressed FP4 KV (CBASE[r] + IDX[r, ci]).
//   - When n_splits == 1 (R >= 16 or window-only): single-pass directly to BF16 OUT with fused inv-RoPE.
//   - When n_splits > 1 (R = 2..15): tile-balanced splits across window + compressed tiles writing
//     (m, l, unnormalized O) into PM/PL/PO, followed by k_dsv41_sparse_attn_decode_merge_rope_sm120.
__global__ void __launch_bounds__(256, 2)
k_dsv41_sparse_attn_decode_f16acc_sm120(
    const __nv_bfloat16* __restrict__ Q, const uint4* __restrict__ RING,
    const int64_t* __restrict__ WLO, const int64_t* __restrict__ WBASE,
    const uint8_t* __restrict__ COMP_CODES, const uint8_t* __restrict__ COMP_SCALES,
    const int64_t* __restrict__ CBASE, const int64_t* __restrict__ IDX,
    const int64_t* __restrict__ POS, const float* __restrict__ SINK,
    const float* __restrict__ COS, const float* __restrict__ SIN,
    __nv_bfloat16* __restrict__ OUT, float* __restrict__ PM, float* __restrict__ PL,
    float* __restrict__ PO, float scale, int rows, int h_stride, int ring_rows, int n_idx,
    int n_splits, int fuse_q_rope) {
  const int r = static_cast<int>(blockIdx.x);
  const int sp = static_cast<int>(blockIdx.y);
  if (r >= rows || sp >= n_splits) return;

  extern __shared__ uint8_t dyn_smem_raw[];
  auto& smem = *reinterpret_cast<SparseAttnPrefillSmemF16*>(dyn_smem_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int64_t q_pos = __ldg(POS + r);
  const int64_t wlo = __ldg(WLO);
  const int64_t wbase = __ldg(WBASE + r);
  const int64_t cbase = (CBASE != nullptr) ? __ldg(CBASE + r) : 0;
  const int64_t rrows = static_cast<int64_t>(ring_rows);
  const float ninf = __int_as_float(0xFF800000u);
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e_x8 = scale * kLog2E * 8.0f;

  if (tid < 16) {
    const float sk = (sp == 0 && SINK != nullptr) ? __ldg(SINK + tid) : ninf;
    smem.m[tid] = (sk > -1e30f) ? (sk * kLog2E) : ninf;
    smem.l[tid] = (sk > -1e30f) ? 1.0f : 0.0f;
  }
  __syncthreads();

  const __half2 q_prescale = __float2half2_rn(0.125f);
  auto bf2_to_f16_scaled = [&](uint32_t bf2) -> uint32_t {
    const uint32_t h2u = sa_bf16x2_to_f16x2_u32(bf2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&h2u), q_prescale);
    return *reinterpret_cast<const uint32_t*>(&h2);
  };
  auto bf2_rope_to_f16_scaled = [&](uint32_t bf2, float cs, float sn) -> uint32_t {
    const float a = __uint_as_float(bf2 << 16);
    const float b = __uint_as_float(bf2 & 0xFFFF0000u);
    const float r0 = fmaf(a, cs, -b * sn) * 0.125f;
    const float r1 = fmaf(b, cs, a * sn) * 0.125f;
    const __half2_raw hr = __half2_raw(__floats2half2_rn(r0, r1));
    return static_cast<uint32_t>(hr.x) | (static_cast<uint32_t>(hr.y) << 16);
  };

  uint32_t q_frag[4][4];
  {
    const __nv_bfloat16* q_row =
        Q + static_cast<int64_t>(r) * static_cast<int64_t>(h_stride) * 512;
    const bool do_fwd_q_rope =
        (fuse_q_rope != 0) && (wid == 7) && (COS != nullptr) && (SIN != nullptr);
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int d_base = wid * 64 + k16 * 16;
      const uint32_t raw0 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 2 * t4));
      const uint32_t raw1 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 2 * t4));
      const uint32_t raw2 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 8 + 2 * t4));
      const uint32_t raw3 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 8 + 2 * t4));
      if (do_fwd_q_rope) {
        const int64_t t0 = q_pos * 32 + static_cast<int64_t>(k16 * 8 + t4);
        const int64_t t1 = t0 + 4;
        const float c0 = __ldg(COS + t0);
        const float s0 = __ldg(SIN + t0);
        const float c1 = __ldg(COS + t1);
        const float s1 = __ldg(SIN + t1);
        q_frag[k16][0] = bf2_rope_to_f16_scaled(raw0, c0, s0);
        q_frag[k16][1] = bf2_rope_to_f16_scaled(raw1, c0, s0);
        q_frag[k16][2] = bf2_rope_to_f16_scaled(raw2, c1, s1);
        q_frag[k16][3] = bf2_rope_to_f16_scaled(raw3, c1, s1);
      } else {
        q_frag[k16][0] = bf2_to_f16_scaled(raw0);
        q_frag[k16][1] = bf2_to_f16_scaled(raw1);
        q_frag[k16][2] = bf2_to_f16_scaled(raw2);
        q_frag[k16][3] = bf2_to_f16_scaled(raw3);
      }
    }
  }

  float o_acc[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    o_acc[ni][0] = 0.0f;
    o_acc[ni][1] = 0.0f;
    o_acc[ni][2] = 0.0f;
    o_acc[ni][3] = 0.0f;
  }

  const auto run_tile_f16 = [&](int mask_slot) {
    uint32_t s_acc[4][2];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
      s_acc[ki][0] = 0u;
      s_acc[ki][1] = 0u;
    }
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
      const int r_ld = ki * 8 + (lane & 7);
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16) {
        const int c_ld = wid * 8 + k16 * 2 + ((lane >> 3) & 1);
        uint32_t b0, b1;
        sa_ldmatrix_x2(b0, b1, &smem.s_kv[r_ld][c_ld ^ (r_ld & 7)]);
        sa_mma_m16n8k16_f16_acc(s_acc[ki][0], s_acc[ki][1], q_frag[k16][0], q_frag[k16][1],
                                q_frag[k16][2], q_frag[k16][3], b0, b1);
      }
    }
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
      const int pair = ki * 4 + t4;
      smem.s_part_h2[wid][gid][sa_spart_h2_swz(gid, pair)] = s_acc[ki][0];
      smem.s_part_h2[wid][gid + 8][sa_spart_h2_swz(gid + 8, pair)] = s_acc[ki][1];
    }
    __syncthreads();

    const bool k_valid = ((smem.s_kvalid_mask[mask_slot] >> lane) & 1u) != 0u;
    const int r_pair = lane >> 1;
    const int r_hi = lane & 1;
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int h = wid * 2 + hi;
      float sc = ninf;
      if (k_valid) {
        const int p_swz = sa_spart_h2_swz(h, r_pair);
        const uint32_t u0 = smem.s_part_h2[0][h][p_swz];
        const uint32_t u1 = smem.s_part_h2[1][h][p_swz];
        const uint32_t u2 = smem.s_part_h2[2][h][p_swz];
        const uint32_t u3 = smem.s_part_h2[3][h][p_swz];
        const uint32_t u4 = smem.s_part_h2[4][h][p_swz];
        const uint32_t u5 = smem.s_part_h2[5][h][p_swz];
        const uint32_t u6 = smem.s_part_h2[6][h][p_swz];
        const uint32_t u7 = smem.s_part_h2[7][h][p_swz];
        const __half2 h01 = __hadd2(*reinterpret_cast<const __half2*>(&u0),
                                    *reinterpret_cast<const __half2*>(&u1));
        const __half2 h23 = __hadd2(*reinterpret_cast<const __half2*>(&u2),
                                    *reinterpret_cast<const __half2*>(&u3));
        const __half2 h45 = __hadd2(*reinterpret_cast<const __half2*>(&u4),
                                    *reinterpret_cast<const __half2*>(&u5));
        const __half2 h67 = __hadd2(*reinterpret_cast<const __half2*>(&u6),
                                    *reinterpret_cast<const __half2*>(&u7));
        const __half2 h03 = __hadd2(h01, h23);
        const __half2 h47 = __hadd2(h45, h67);
        const float2 f03 = __half22float2(h03);
        const float2 f47 = __half22float2(h47);
        const float sum = r_hi ? (f03.y + f47.y) : (f03.x + f47.x);
        sc = sum * scale_log2e_x8;
      }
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
      smem.p_f16[h][lane] = __float2half_rn(p);
    }
    __syncthreads();

    const float a0 = smem.alpha[gid];
    const float a1 = smem.alpha[gid + 8];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      o_acc[ni][0] *= a0;
      o_acc[ni][1] *= a0;
      o_acc[ni][2] *= a1;
      o_acc[ni][3] *= a1;
    }

    uint32_t dO[8][2];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      dO[ni][0] = 0u;
      dO[ni][1] = 0u;
    }
    const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(&smem.p_f16[0][0]);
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
        sa_mma_m16n8k16_f16_acc(dO[ni][0], dO[ni][1], pa0, pa1, pa2, pa3, b0, b1);
      }
    }
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dO[ni][0]));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dO[ni][1]));
      o_acc[ni][0] += f01.x;
      o_acc[ni][1] += f01.y;
      o_acc[ni][2] += f23.x;
      o_acc[ni][3] += f23.y;
    }
    __syncthreads();
  };

  // Phase A + Phase B tile-balanced split partitioning across [0, n_wblk + n_cblk).
  const int64_t win_floor = q_pos - 127;
  const int64_t k_start = (wlo > win_floor) ? wlo : win_floor;
  const int n_win = (q_pos >= k_start) ? static_cast<int>(q_pos - k_start + 1) : 0;
  const int n_wblk = (n_win + 31) >> 5;
  const bool has_comp = (n_idx > 0 && COMP_CODES != nullptr && COMP_SCALES != nullptr &&
                         IDX != nullptr);
  const int n_cblk = has_comp ? ((n_idx + 31) >> 5) : 0;
  int wb_lo = 0, wb_hi = n_wblk, cb_lo = 0, cb_hi = n_cblk;
  if (n_splits > 1) {
    const int tot_t = n_wblk + n_cblk;
    const int t_lo = (tot_t * sp) / n_splits;
    const int t_hi = (tot_t * (sp + 1)) / n_splits;
    wb_lo = (t_lo < n_wblk) ? t_lo : n_wblk;
    wb_hi = (t_hi < n_wblk) ? t_hi : n_wblk;
    cb_lo = (t_lo > n_wblk) ? (t_lo - n_wblk) : 0;
    cb_hi = (t_hi > n_wblk) ? (t_hi - n_wblk) : 0;
  }
  const int w_row_base = tid >> 6;
  const int w_c8 = tid & 63;

  for (int wb = wb_lo; wb < wb_hi; ++wb) {
    if (tid < 32) {
      const int64_t kp = k_start + static_cast<int64_t>(wb * 32 + tid);
      const bool valid = (kp >= wlo) && (kp <= q_pos);
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, valid ? 1 : 0);
      if (tid == 0) smem.s_kvalid_mask[0] = mask;
    }
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
      const int j = rr * 4 + w_row_base;
      const int64_t kp = k_start + static_cast<int64_t>(wb * 32 + j);
      const bool valid = (kp >= wlo) && (kp <= q_pos);
      int64_t mod_k = valid ? (kp % rrows) : 0;
      if (mod_k < 0) mod_k += rrows;
      const int64_t src_row = wbase + mod_k;
      uint4 wv = valid ? __ldg(RING + src_row * 64 + w_c8) : make_uint4(0u, 0u, 0u, 0u);
      if (valid) {
        wv.x = sa_bf16x2_to_f16x2_u32(wv.x);
        wv.y = sa_bf16x2_to_f16x2_u32(wv.y);
        wv.z = sa_bf16x2_to_f16x2_u32(wv.z);
        wv.w = sa_bf16x2_to_f16x2_u32(wv.w);
      }
      smem.s_kv[j][w_c8 ^ (j & 7)] = wv;
    }
    __syncthreads();
    run_tile_f16(0);
  }

  // Phase B: Compressed FP4 KV (pipelined next-tile cidx/COMP_CODES gather + cbase offset).
  if (cb_lo < cb_hi) {
    const int64_t* idx_row = IDX + static_cast<int64_t>(r) * n_idx;
    const int c_row_base = tid >> 5;
    const int c_g = tid & 31;

    auto load_cidx_slot = [&](int cb, int slot) {
      if (tid < 32) {
        const int ci = cb * 32 + tid;
        const int64_t raw_cidx = (ci < n_idx) ? __ldg(idx_row + ci) : -1;
        smem.s_cidx[slot][tid] = (raw_cidx >= 0) ? static_cast<int32_t>(raw_cidx) : -1;
        const bool valid = (raw_cidx >= 0);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, valid ? 1 : 0);
        if (tid == 0) {
          smem.s_kvalid_mask[slot] = mask;
          smem.s_any_valid[slot] = (mask != 0u) ? 1 : 0;
        }
      }
    };

    const int init_slot = cb_lo & 1;
    load_cidx_slot(cb_lo, init_slot);
    __syncthreads();

    uint2 raw8_cur[4];
    uint8_t sc_lo_cur[4], sc_hi_cur[4];
    bool valid_cur[4];
    if (smem.s_any_valid[init_slot] != 0) {
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int j = rr * 8 + c_row_base;
        const int32_t raw_c = smem.s_cidx[init_slot][j];
        valid_cur[rr] = (raw_c >= 0);
        if (raw_c >= 0) {
          const int64_t eff_cidx = cbase + static_cast<int64_t>(raw_c);
          raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
              COMP_CODES + eff_cidx * 256 + static_cast<int64_t>(c_g) * 8));
          sc_lo_cur[rr] = __ldg(COMP_SCALES + eff_cidx * 32 + (c_g >> 1));
          sc_hi_cur[rr] = __ldg(COMP_SCALES + eff_cidx * 32 + 16 + (c_g >> 1));
        }
      }
    }

    for (int cb = cb_lo; cb < cb_hi; ++cb) {
      const int cur = cb & 1;
      const int nxt = cur ^ 1;
      const bool has_next = (cb + 1 < cb_hi);
      if (has_next) load_cidx_slot(cb + 1, nxt);

      if (smem.s_any_valid[cur] == 0) {
        __syncthreads();
        if (has_next && smem.s_any_valid[nxt] != 0) {
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            const int j = rr * 8 + c_row_base;
            const int32_t raw_c = smem.s_cidx[nxt][j];
            valid_cur[rr] = (raw_c >= 0);
            if (raw_c >= 0) {
              const int64_t eff_cidx = cbase + static_cast<int64_t>(raw_c);
              raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
                  COMP_CODES + eff_cidx * 256 + static_cast<int64_t>(c_g) * 8));
              sc_lo_cur[rr] = __ldg(COMP_SCALES + eff_cidx * 32 + (c_g >> 1));
              sc_hi_cur[rr] = __ldg(COMP_SCALES + eff_cidx * 32 + 16 + (c_g >> 1));
            }
          }
        }
        continue;
      }

#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int j = rr * 8 + c_row_base;
        if (valid_cur[rr]) {
          const __half2 sc_lo_h2 = sa_e4m3_to_h2(sc_lo_cur[rr]);
          const __half2 sc_hi_h2 = sa_e4m3_to_h2(sc_hi_cur[rr]);
          const uint32_t w0 = raw8_cur[rr].x;
          const uint32_t w1 = raw8_cur[rr].y;
          const uint32_t w0_lo = (w0 & 0x000F000Fu) | ((w0 >> 4) & 0x00F000F0u);
          const uint32_t w1_lo = (w1 & 0x000F000Fu) | ((w1 >> 4) & 0x00F000F0u);
          const uint32_t w0_hi = ((w0 >> 4) & 0x000F000Fu) | ((w0 >> 8) & 0x00F000F0u);
          const uint32_t w1_hi = ((w1 >> 4) & 0x000F000Fu) | ((w1 >> 8) & 0x00F000F0u);

          const uint4 v_lo = make_uint4(
              sa_e2m1_pair_to_f16x2_u32(w0_lo, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w0_lo >> 16, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_lo, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_lo >> 16, sc_lo_h2));
          const uint4 v_hi = make_uint4(
              sa_e2m1_pair_to_f16x2_u32(w0_hi, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w0_hi >> 16, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_hi, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_hi >> 16, sc_hi_h2));

          smem.s_kv[j][c_g ^ (j & 7)] = v_lo;
          smem.s_kv[j][(32 + c_g) ^ (j & 7)] = v_hi;
        } else {
          smem.s_kv[j][c_g ^ (j & 7)] = make_uint4(0u, 0u, 0u, 0u);
          smem.s_kv[j][(32 + c_g) ^ (j & 7)] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      if (has_next && smem.s_any_valid[nxt] != 0) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const int j = rr * 8 + c_row_base;
          const int32_t raw_c = smem.s_cidx[nxt][j];
          valid_cur[rr] = (raw_c >= 0);
          if (raw_c >= 0) {
            const int64_t eff_cidx = cbase + static_cast<int64_t>(raw_c);
            raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
                COMP_CODES + eff_cidx * 256 + static_cast<int64_t>(c_g) * 8));
            sc_lo_cur[rr] = __ldg(COMP_SCALES + eff_cidx * 32 + (c_g >> 1));
            sc_hi_cur[rr] = __ldg(COMP_SCALES + eff_cidx * 32 + 16 + (c_g >> 1));
          }
        }
      }

      run_tile_f16(cur);
    }
  }

  if (n_splits > 1) {
    const size_t sp_base = static_cast<size_t>(r * n_splits + sp) * 16ull;
    if (tid < 16) {
      PM[sp_base + tid] = smem.m[tid];
      PL[sp_base + tid] = smem.l[tid];
    }
    float* po0 = PO + (sp_base + gid) * 512ull;
    float* po1 = PO + (sp_base + gid + 8) * 512ull;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int d_col = wid * 64 + ni * 8 + 2 * t4;
      *reinterpret_cast<float2*>(po0 + d_col) = make_float2(o_acc[ni][0], o_acc[ni][1]);
      *reinterpret_cast<float2*>(po1 + d_col) = make_float2(o_acc[ni][2], o_acc[ni][3]);
    }
    return;
  }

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
      const float s = -__ldg(SIN + t);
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

// Fast fused merge + inverse RoPE epilogue for Split-K SM120a/SM121a Decode Sparse Attention.
// Grid: (rows, 16 heads), 256 threads/CTA (1 pair of dims [2*t, 2*t+1] per thread).
__global__ void __launch_bounds__(256)
k_dsv41_sparse_attn_decode_merge_rope_sm120(
    const float* __restrict__ PM, const float* __restrict__ PL, const float* __restrict__ PO,
    const int64_t* __restrict__ POS, const float* __restrict__ COS, const float* __restrict__ SIN,
    __nv_bfloat16* __restrict__ OUT, int rows, int h_stride, int n_splits) {
  const int r = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int t = static_cast<int>(threadIdx.x);
  if (r >= rows || h >= 16) return;

  float ms[8], ls[8];
  float m_max = __int_as_float(0xFF800000u);
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (s < n_splits) {
      const size_t idx = static_cast<size_t>(r * n_splits + s) * 16ull + static_cast<size_t>(h);
      ms[s] = __ldg(PM + idx);
      ls[s] = __ldg(PL + idx);
      if (ls[s] > 0.0f && ms[s] > m_max) m_max = ms[s];
    } else {
      ms[s] = __int_as_float(0xFF800000u);
      ls[s] = 0.0f;
    }
  }

  float ws[8];
  float l_tot = 0.0f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (s < n_splits && ls[s] > 0.0f && m_max > -1e30f) {
      const float w = exp2f(ms[s] - m_max);
      ws[s] = w;
      l_tot += ls[s] * w;
    } else {
      ws[s] = 0.0f;
    }
  }

  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  float v0 = 0.0f, v1 = 0.0f;
  const int d2 = t * 2;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (s < n_splits && ws[s] > 0.0f) {
      const size_t base =
          (static_cast<size_t>(r * n_splits + s) * 16ull + static_cast<size_t>(h)) * 512ull;
      const float2 po = __ldg(reinterpret_cast<const float2*>(PO + base + d2));
      v0 = fmaf(po.x, ws[s], v0);
      v1 = fmaf(po.y, ws[s], v1);
    }
  }
  v0 *= inv_l;
  v1 *= inv_l;

  if (t >= 224 && COS != nullptr && SIN != nullptr) {
    const int64_t tp = __ldg(POS + r) * 32 + static_cast<int64_t>(t - 224);
    const float c = __ldg(COS + tp);
    const float sn = -__ldg(SIN + tp);
    const float r0 = fmaf(v0, c, -v1 * sn);
    const float r1 = fmaf(v1, c, v0 * sn);
    v0 = r0;
    v1 = r1;
  }

  __nv_bfloat16* out_row =
      OUT + (static_cast<int64_t>(r) * static_cast<int64_t>(h_stride) + h) * 512;
  *reinterpret_cast<uint32_t*>(out_row + d2) = sa_pack_bf16x2(v0, v1);
}

// Fused Multi-Query M_q = 4, BN = 16, 2x FP16-acc Blackwell SM121a Sparse Attention Prefill:
//   - Handles BOTH Phase A (Causal Sliding Window, WIN=128) AND Phase B (Compressed FP4 KV,
//     n_idx <= 512) in a single 512-thread CTA (1 CTA/SM, 16 warps = 4 queries x 4 dim-slices).
//   - Phase A shares each 16-row WSRC tile across 4 consecutive queries (~3.8x fewer WSRC L2
//     reads & BF16->FP16 conversions).
//   - Phase B builds an exact in-SMEM deduplicated union of IDX[r0..r0+3] (4096-slot lock-free
//     hash table overlaid on s_kv/s_part), grouping shared keys first and single-query keys by
//     query index so inactive query warps skip single-query tiles completely.
//   - Exact per-query masking, FP32 online softmax, FP32 O accumulator, 2x FP16-acc MMA rate,
//     and disjoint p_f16 (zero extra CTA barrier). Fits standard 48 KB SMEM (37,888 B)!
struct alignas(128) SparseAttnMq4F16Smem {
  union {
    struct {
      uint4 s_kv[16][64];               // 16,384 B (FP16, XOR-swizzled c8 ^ (r & 7))
      uint32_t s_part_h2[4][4][16][8];  //  8,192 B ([qi][dw][h][pair])
      __half p_f16[4][16][16];          //  2,048 B ([qi][h][k], disjoint from s_part_h2)
    } attn;
    struct {
      int32_t ht_key[4096];             // 16,384 B (Phase B dedup hash table keys)
      uint32_t ht_qmask_p[512];         //  2,048 B (8 x 4-bit qmasks per uint32)
    } ht;
  } u;                                  // 26,624 B
  uint32_t s_q_hi[16][7][4][32];        // 57,344 B (k16=1..7 Q frags, 0-bank-conflict LDS -> STACK:0!)
  int32_t u_cidx[2048];                 //  8,192 B
  uint8_t u_qmask[2048];                //  2,048 B
  float m[4][16];                       //    256 B
  float l[4][16];                       //    256 B
  float alpha[4][16];                   //    256 B
  int64_t s_q_pos[4];                   //     32 B
  uint32_t s_kvalid_mask[4];            //     16 B
  uint8_t s_q_active[4];                //      4 B
  int32_t u_count;                      //      4 B
};
static_assert(sizeof(SparseAttnMq4F16Smem) <= 99 * 1024,
              "SparseAttnMq4F16Smem must fit 99 KB SM121a dynamic SMEM (1 CTA/SM)");

__global__ void __launch_bounds__(512, 1)
k_dsv41_sparse_attn_prefill_mq4_f16acc_sm120(
    const __nv_bfloat16* __restrict__ Q, const uint4* __restrict__ WSRC,
    const int64_t* __restrict__ WLO, const uint8_t* __restrict__ COMP_CODES,
    const uint8_t* __restrict__ COMP_SCALES, const int64_t* __restrict__ IDX,
    const int64_t* __restrict__ POS, const float* __restrict__ SINK,
    const float* __restrict__ COS, const float* __restrict__ SIN,
    __nv_bfloat16* __restrict__ OUT, float scale, int rows, int h_stride, int wsrc_rows,
    int n_idx) {
  const int r0 = static_cast<int>(blockIdx.x) * 4;
  if (r0 >= rows) return;

  extern __shared__ uint8_t mq4_smem_raw[];
  auto& smem = *reinterpret_cast<SparseAttnMq4F16Smem*>(mq4_smem_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;   // 0..15
  const int lane = tid & 31;  // 0..31
  const int qi = wid >> 2;    // 0..3 (query in CTA)
  const int dw = wid & 3;     // 0..3 (128-dim slice)
  const int gid = lane >> 2;  // 0..7
  const int t4 = lane & 3;    // 0..3
  const int half_w = lane >> 4;
  const int k_lane = lane & 15;

  const float ninf = __int_as_float(0xFF800000u);
  constexpr float kLog2E = 1.4426950408889634074f;

  if (tid < 4) {
    const int rr = r0 + tid;
    const bool act = (rr < rows);
    smem.s_q_active[tid] = act ? 1u : 0u;
    smem.s_q_pos[tid] = act ? __ldg(POS + rr) : __ldg(POS + r0);
  }
  if (tid < 64) {
    const int q_i = tid >> 4;
    const int h_i = tid & 15;
    const float sk = (SINK != nullptr) ? __ldg(SINK + h_i) : ninf;
    smem.m[q_i][h_i] = (sk > -1e30f) ? (sk * kLog2E) : ninf;
    smem.l[q_i][h_i] = (sk > -1e30f) ? 1.0f : 0.0f;
  }
  __syncthreads();

  const bool q_active = (smem.s_q_active[qi] != 0u);

  const __half2 q_prescale = __float2half2_rn(0.125f);
  auto bf2_to_f16_scaled = [&](uint32_t bf2) -> uint32_t {
    const uint32_t h2u = sa_bf16x2_to_f16x2_u32(bf2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&h2u), q_prescale);
    return *reinterpret_cast<const uint32_t*>(&h2);
  };

  uint32_t q_frag[4];
  if (q_active) {
    const __nv_bfloat16* q_row =
        Q + static_cast<int64_t>(r0 + qi) * static_cast<int64_t>(h_stride) * 512;
#pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      const int d_base = dw * 128 + k16 * 16;
      const uint32_t q0 = bf2_to_f16_scaled(
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 2 * t4)));
      const uint32_t q1 = bf2_to_f16_scaled(
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 2 * t4)));
      const uint32_t q2 = bf2_to_f16_scaled(
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 8 + 2 * t4)));
      const uint32_t q3 = bf2_to_f16_scaled(
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 8 + 2 * t4)));
      if (k16 == 0) {
        q_frag[0] = q0;
        q_frag[1] = q1;
        q_frag[2] = q2;
        q_frag[3] = q3;
      } else {
        smem.s_q_hi[wid][k16 - 1][0][lane] = q0;
        smem.s_q_hi[wid][k16 - 1][1][lane] = q1;
        smem.s_q_hi[wid][k16 - 1][2][lane] = q2;
        smem.s_q_hi[wid][k16 - 1][3][lane] = q3;
      }
    }
  } else {
    q_frag[0] = 0u;
    q_frag[1] = 0u;
    q_frag[2] = 0u;
    q_frag[3] = 0u;
  }

  float o_acc[16][4];
#pragma unroll
  for (int ni = 0; ni < 16; ++ni) {
    o_acc[ni][0] = 0.0f;
    o_acc[ni][1] = 0.0f;
    o_acc[ni][2] = 0.0f;
    o_acc[ni][3] = 0.0f;
  }

  const auto run_tile_f16 = [&]() {
    const uint32_t my_mask = smem.s_kvalid_mask[qi];
    const bool my_tile_active = q_active && (my_mask != 0u);

    if (my_tile_active) {
      uint32_t s_acc[2][2];
      s_acc[0][0] = 0u;
      s_acc[0][1] = 0u;
      s_acc[1][0] = 0u;
      s_acc[1][1] = 0u;
#pragma unroll 1
      for (int k16 = 0; k16 < 8; ++k16) {
        const uint32_t q0 = (k16 == 0) ? q_frag[0] : smem.s_q_hi[wid][k16 - 1][0][lane];
        const uint32_t q1 = (k16 == 0) ? q_frag[1] : smem.s_q_hi[wid][k16 - 1][1][lane];
        const uint32_t q2 = (k16 == 0) ? q_frag[2] : smem.s_q_hi[wid][k16 - 1][2][lane];
        const uint32_t q3 = (k16 == 0) ? q_frag[3] : smem.s_q_hi[wid][k16 - 1][3][lane];
        const int c_ld = dw * 16 + k16 * 2 + ((lane >> 3) & 1);
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
          const int r_ld = ki * 8 + (lane & 7);
          uint32_t b0, b1;
          sa_ldmatrix_x2(b0, b1, &smem.u.attn.s_kv[r_ld][c_ld ^ (r_ld & 7)]);
          sa_mma_m16n8k16_f16_acc(s_acc[ki][0], s_acc[ki][1], q0, q1, q2, q3, b0, b1);
        }
      }
#pragma unroll
      for (int ki = 0; ki < 2; ++ki) {
        const int pair = ki * 4 + t4;
        smem.u.attn.s_part_h2[qi][dw][gid][pair] = s_acc[ki][0];
        smem.u.attn.s_part_h2[qi][dw][gid + 8][pair] = s_acc[ki][1];
      }
      asm volatile("bar.sync %0, 128;" : : "r"(qi + 1) : "memory");
    }

    if (my_tile_active) {
      const bool k_valid = ((my_mask >> k_lane) & 1u) != 0u;
      const int r_pair = k_lane >> 1;
      const int r_hi = k_lane & 1;
      const uint32_t sub16_mask = (half_w == 0) ? 0x0000FFFFu : 0xFFFF0000u;
      const float scale_log2e_x8 = scale * (kLog2E * 8.0f);
#pragma unroll
      for (int p2 = 0; p2 < 2; ++p2) {
        const int h = dw * 4 + p2 * 2 + half_w;
        float sc = ninf;
        if (k_valid) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t h2u = smem.u.attn.s_part_h2[qi][w][h][r_pair];
            const uint16_t raw16 = static_cast<uint16_t>(r_hi ? (h2u >> 16) : (h2u & 0xFFFFu));
            sum += __half2float(__ushort_as_half(raw16));
          }
          sc = sum * scale_log2e_x8;
        }
        float row_max = sc;
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 8, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 4, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 2, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 1, 16));

        const float m_old = smem.m[qi][h];
        const float m_new = fmaxf(m_old, row_max);
        const float p = (k_valid && m_new > -1e30f) ? exp2f(sc - m_new) : 0.0f;
        float p_sum = p;
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 8, 16);
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 4, 16);
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 2, 16);
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 1, 16);

        const float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2f(m_old - m_new) : 0.0f;
        if (k_lane == 0) {
          smem.alpha[qi][h] = alpha;
          smem.m[qi][h] = m_new;
          smem.l[qi][h] = smem.l[qi][h] * alpha + p_sum;
        }
        // p_f16 is disjoint from s_part_h2 -> zero extra CTA barrier!
        smem.u.attn.p_f16[qi][h][k_lane] = __float2half_rn(p);
      }
      asm volatile("bar.sync %0, 128;" : : "r"(qi + 1) : "memory");
    }

    if (my_tile_active) {
      const float a0 = smem.alpha[qi][gid];
      const float a1 = smem.alpha[qi][gid + 8];
      const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(&smem.u.attn.p_f16[qi][0][0]);
      const uint32_t pa0 = p_u32[gid * 8 + t4];
      const uint32_t pa1 = p_u32[(gid + 8) * 8 + t4];
      const uint32_t pa2 = p_u32[gid * 8 + 4 + t4];
      const uint32_t pa3 = p_u32[(gid + 8) * 8 + 4 + t4];
      const int v_row = lane & 15;
      const int v_swz_mask = v_row & 7;
#pragma unroll
      for (int ni = 0; ni < 16; ++ni) {
        const int c8 = dw * 16 + ni;
        uint32_t b0, b1;
        sa_ldmatrix_x2_trans(b0, b1, &smem.u.attn.s_kv[v_row][c8 ^ v_swz_mask]);
        uint32_t d0 = 0u, d1 = 0u;
        sa_mma_m16n8k16_f16_acc(d0, d1, pa0, pa1, pa2, pa3, b0, b1);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
        o_acc[ni][0] = fmaf(o_acc[ni][0], a0, f01.x);
        o_acc[ni][1] = fmaf(o_acc[ni][1], a0, f01.y);
        o_acc[ni][2] = fmaf(o_acc[ni][2], a1, f23.x);
        o_acc[ni][3] = fmaf(o_acc[ni][3], a1, f23.y);
      }
    }
    __syncthreads();
  };

  // Phase A: Causal Sliding Window (WIN = 128, shared WSRC tiles across 4 queries, BF16->FP16).
  {
    const int64_t wlo = __ldg(WLO);
    const int ld_r0 = tid >> 6;  // 0..7
    const int ld_c8 = tid & 63;  // 0..63
    const auto run_win_tile = [&](int64_t tile_k0, int64_t tile_k_end, int only_qi) {
      if (tid < 16) {
        const int64_t kp = tile_k0 + static_cast<int64_t>(tid);
        const int64_t sr = kp - wlo;
        const bool ok = (kp <= tile_k_end) && (sr >= 0) && (sr < wsrc_rows);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int64_t qp = smem.s_q_pos[q];
          const bool qok = ok && (smem.s_q_active[q] != 0u) && (only_qi < 0 || only_qi == q) &&
                           (kp >= qp - 127) && (kp <= qp);
          const uint32_t m16 = __ballot_sync(0x0000FFFFu, qok ? 1 : 0);
          if (tid == 0) smem.s_kvalid_mask[q] = m16;
        }
      }
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int j = rr * 8 + ld_r0;
        const int64_t kp = tile_k0 + static_cast<int64_t>(j);
        const int64_t sr = kp - wlo;
        const bool ok = (kp <= tile_k_end) && (sr >= 0) && (sr < wsrc_rows);
        uint4 wv = ok ? __ldg(WSRC + sr * 64 + ld_c8) : make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
          wv.x = sa_bf16x2_to_f16x2_u32(wv.x);
          wv.y = sa_bf16x2_to_f16x2_u32(wv.y);
          wv.z = sa_bf16x2_to_f16x2_u32(wv.z);
          wv.w = sa_bf16x2_to_f16x2_u32(wv.w);
        }
        smem.u.attn.s_kv[j][ld_c8 ^ (j & 7)] = wv;
      }
      __syncthreads();
      run_tile_f16();
    };

    int64_t min_k_start = (smem.s_q_pos[0] - 127 > wlo) ? (smem.s_q_pos[0] - 127) : wlo;
    int64_t max_q_pos = smem.s_q_pos[0];
#pragma unroll
    for (int q = 1; q < 4; ++q) {
      if (smem.s_q_active[q] != 0u) {
        const int64_t qp = smem.s_q_pos[q];
        const int64_t ks = (qp - 127 > wlo) ? (qp - 127) : wlo;
        if (ks < min_k_start) min_k_start = ks;
        if (qp > max_q_pos) max_q_pos = qp;
      }
    }
    const int64_t span = (max_q_pos >= min_k_start) ? (max_q_pos - min_k_start + 1) : 0;
    if (span > 0 && span <= 192) {
      const int n_tiles = static_cast<int>((span + 15) >> 4);
      for (int wb = 0; wb < n_tiles; ++wb) {
        run_win_tile(min_k_start + static_cast<int64_t>(wb * 16), max_q_pos, -1);
      }
    } else if (span > 192) {
      for (int aq = 0; aq < 4; ++aq) {
        if (smem.s_q_active[aq] == 0u) continue;
        const int64_t qp = smem.s_q_pos[aq];
        const int64_t ks = (qp - 127 > wlo) ? (qp - 127) : wlo;
        if (qp < ks) continue;
        const int n_tiles = static_cast<int>((qp - ks + 1 + 15) >> 4);
        for (int wb = 0; wb < n_tiles; ++wb) {
          run_win_tile(ks + static_cast<int64_t>(wb * 16), qp, aq);
        }
      }
    }
  }

  // Phase B: Deduplicated-Union Compressed FP4 KV (n_idx <= 512).
  if (n_idx > 0 && COMP_CODES != nullptr && COMP_SCALES != nullptr && IDX != nullptr) {
    // 1. Clear temporary 4096-slot hash table (overlaid on smem.u.attn).
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem.u.ht.ht_key[i * 512 + tid] = -1;
    }
    smem.u.ht.ht_qmask_p[tid] = 0u;
    if (tid == 0) smem.u_count = 0;
    __syncthreads();

    // 2. Insert all valid IDX[r0+q, 0..n_idx-1] across q = 0..3 with lock-free linear probing.
    if (tid < n_idx) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (smem.s_q_active[q] != 0u) {
          const int64_t raw_k = __ldg(IDX + static_cast<int64_t>(r0 + q) * n_idx + tid);
          if (raw_k >= 0) {
            const int32_t key = static_cast<int32_t>(raw_k);
            uint32_t slot = (static_cast<uint32_t>(key) * 2654435761u) & 4095u;
            while (true) {
              const int32_t prev = atomicCAS(&smem.u.ht.ht_key[slot], -1, key);
              if (prev == -1 || prev == key) break;
              slot = (slot + 1u) & 4095u;
            }
            atomicOr(&smem.u.ht.ht_qmask_p[slot >> 3], (1u << q) << ((slot & 7u) * 4u));
          }
        }
      }
    }
    __syncthreads();

    // 3. Compact into (u_cidx, u_qmask): shared keys (popc >= 2) first, then single-query buckets
    //    grouped by q = 0..3 so inactive query warps skip single-query tiles completely.
#pragma unroll 1
    for (int bk = 0; bk < 5; ++bk) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int s = i * 512 + tid;
        const int32_t k = smem.u.ht.ht_key[s];
        const uint32_t qm =
            (k >= 0) ? ((smem.u.ht.ht_qmask_p[s >> 3] >> ((s & 7u) * 4u)) & 0xFu) : 0u;
        const bool match =
            (bk == 0) ? ((qm & (qm - 1u)) != 0u) : (qm == (1u << (bk - 1)));
        const uint32_t bm = __ballot_sync(0xFFFFFFFFu, match ? 1 : 0);
        if (bm != 0u) {
          int base = 0;
          if (lane == 0) base = atomicAdd(&smem.u_count, __popc(bm));
          base = __shfl_sync(0xFFFFFFFFu, base, 0);
          if (match) {
            const int pos = base + __popc(bm & ((1u << lane) - 1u));
            smem.u_cidx[pos] = k;
            smem.u_qmask[pos] = static_cast<uint8_t>(qm);
          }
        }
      }
    }
    __syncthreads();

    // 4. Stream deduplicated FP4 tiles (BN = 16, 1 warp = 1 KV row, software-prefetched next tile).
    const int u_count = smem.u_count;
    const int n_cblk = (u_count + 15) >> 4;
    const int c_row = tid >> 5;  // 0..15
    const int c_g = tid & 31;    // 0..31

    uint2 raw8_cur = make_uint2(0u, 0u);
    uint8_t sc_lo_cur = 0u, sc_hi_cur = 0u;
    bool valid_cur = false;
    if (n_cblk > 0 && c_row < u_count) {
      const int64_t cidx = static_cast<int64_t>(smem.u_cidx[c_row]);
      valid_cur = true;
      raw8_cur = __ldg(reinterpret_cast<const uint2*>(COMP_CODES + cidx * 256 +
                                                      static_cast<int64_t>(c_g) * 8));
      sc_lo_cur = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
      sc_hi_cur = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
    }

    for (int cb = 0; cb < n_cblk; ++cb) {
      if (tid < 16) {
        const int ui = cb * 16 + tid;
        const uint8_t qm = (ui < u_count) ? smem.u_qmask[ui] : 0u;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint32_t m16 = __ballot_sync(0x0000FFFFu, ((qm & (1u << q)) != 0u) ? 1 : 0);
          if (tid == 0) smem.s_kvalid_mask[q] = m16;
        }
      }
      if (valid_cur) {
        const __half2 sc_lo_h2 = sa_e4m3_to_h2(sc_lo_cur);
        const __half2 sc_hi_h2 = sa_e4m3_to_h2(sc_hi_cur);
        const uint32_t w0 = raw8_cur.x;
        const uint32_t w1 = raw8_cur.y;
        const uint32_t w0_lo = (w0 & 0x000F000Fu) | ((w0 >> 4) & 0x00F000F0u);
        const uint32_t w1_lo = (w1 & 0x000F000Fu) | ((w1 >> 4) & 0x00F000F0u);
        const uint32_t w0_hi = ((w0 >> 4) & 0x000F000Fu) | ((w0 >> 8) & 0x00F000F0u);
        const uint32_t w1_hi = ((w1 >> 4) & 0x000F000Fu) | ((w1 >> 8) & 0x00F000F0u);

        const uint4 v_lo = make_uint4(
            sa_e2m1_pair_to_f16x2_u32(w0_lo, sc_lo_h2),
            sa_e2m1_pair_to_f16x2_u32(w0_lo >> 16, sc_lo_h2),
            sa_e2m1_pair_to_f16x2_u32(w1_lo, sc_lo_h2),
            sa_e2m1_pair_to_f16x2_u32(w1_lo >> 16, sc_lo_h2));
        const uint4 v_hi = make_uint4(
            sa_e2m1_pair_to_f16x2_u32(w0_hi, sc_hi_h2),
            sa_e2m1_pair_to_f16x2_u32(w0_hi >> 16, sc_hi_h2),
            sa_e2m1_pair_to_f16x2_u32(w1_hi, sc_hi_h2),
            sa_e2m1_pair_to_f16x2_u32(w1_hi >> 16, sc_hi_h2));

        smem.u.attn.s_kv[c_row][c_g ^ (c_row & 7)] = v_lo;
        smem.u.attn.s_kv[c_row][(32 + c_g) ^ (c_row & 7)] = v_hi;
      } else {
        smem.u.attn.s_kv[c_row][c_g ^ (c_row & 7)] = make_uint4(0u, 0u, 0u, 0u);
        smem.u.attn.s_kv[c_row][(32 + c_g) ^ (c_row & 7)] = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

      // Software-prefetch next tile while run_tile_f16 executes MMAs on current s_kv.
      if (cb + 1 < n_cblk) {
        const int nxt_ui = (cb + 1) * 16 + c_row;
        valid_cur = (nxt_ui < u_count);
        if (valid_cur) {
          const int64_t cidx = static_cast<int64_t>(smem.u_cidx[nxt_ui]);
          raw8_cur = __ldg(reinterpret_cast<const uint2*>(COMP_CODES + cidx * 256 +
                                                          static_cast<int64_t>(c_g) * 8));
          sc_lo_cur = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
          sc_hi_cur = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
        }
      }

      run_tile_f16();
    }
  }

  // Epilogue: Normalize by 1/l and apply exact interleaved inverse RoPE on dims 448..511.
  if (q_active) {
    const int64_t my_q_pos = smem.s_q_pos[qi];
    const float inv_l0 = (smem.l[qi][gid] > 0.0f) ? (1.0f / smem.l[qi][gid]) : 0.0f;
    const float inv_l1 = (smem.l[qi][gid + 8] > 0.0f) ? (1.0f / smem.l[qi][gid + 8]) : 0.0f;
    __nv_bfloat16* out_row =
        OUT + static_cast<int64_t>(r0 + qi) * static_cast<int64_t>(h_stride) * 512;
    const bool do_inv_rope = (dw == 3) && (COS != nullptr) && (SIN != nullptr);

#pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
      float v0 = o_acc[ni][0] * inv_l0;
      float v1 = o_acc[ni][1] * inv_l0;
      float v2 = o_acc[ni][2] * inv_l1;
      float v3 = o_acc[ni][3] * inv_l1;
      if (do_inv_rope && ni >= 8) {
        const int64_t t = my_q_pos * 32 + static_cast<int64_t>((ni - 8) * 4 + t4);
        const float c = __ldg(COS + t);
        const float s = -__ldg(SIN + t);
        const float r0_v = fmaf(v0, c, -v1 * s);
        const float r1_v = fmaf(v1, c, v0 * s);
        const float r2_v = fmaf(v2, c, -v3 * s);
        const float r3_v = fmaf(v3, c, v2 * s);
        v0 = r0_v;
        v1 = r1_v;
        v2 = r2_v;
        v3 = r3_v;
      }
      const int d_col = dw * 128 + ni * 8 + 2 * t4;
      *reinterpret_cast<uint32_t*>(out_row + gid * 512 + d_col) = sa_pack_bf16x2(v0, v1);
      *reinterpret_cast<uint32_t*>(out_row + (gid + 8) * 512 + d_col) = sa_pack_bf16x2(v2, v3);
    }
  }
}

// Multi-Query M_q = 4, BN = 16, 512-thread Sliding-Window Sparse Attention Prefill (n_idx == 0):
//   - Shares each 16-row WSRC tile across 4 consecutive queries -> ~3.8x fewer WSRC DRAM reads!
//   - 16 warps = 4 queries (qi = wid >> 2) x 4 dim-slices/query (dw = wid & 3, 128 dims/warp).
//   - SMEM = 33,824 B <= 49,152 B; zero shared atomics; exact interleaved inverse RoPE on dims 448..511.
struct alignas(128) SparseAttnWinMq4Smem {
  uint4 s_kv[16][64];  // 16,384 B (XOR-swizzled: c8 ^ (r & 7))
  union {
    float s_part[4][4][16][16];       // 16,384 B ([qi][dw][h][k])
    __nv_bfloat16 p_bf16[4][16][16];  //  2,048 B ([qi][h][k])
  } u;
  float m[4][16];         // 256 B
  float l[4][16];         // 256 B
  float alpha[4][16];     // 256 B
  int64_t s_kp[16];       // 128 B
  int64_t s_q_pos[4];     //  32 B
  uint8_t s_row_ok[16];   //  16 B
  uint8_t s_q_active[4];  //   4 B
};
static_assert(sizeof(SparseAttnWinMq4Smem) <= 49152,
              "SparseAttnWinMq4Smem must fit standard 48 KB SMEM");

inline bool dsv41_sa_win_mq4_enabled() {
  static const bool v = []() {
    const char* e = std::getenv("BLACKFOLD_DSV41_SA_WIN_MQ4");
    return !e || e[0] != '0';
  }();
  return v;
}

__global__ void __launch_bounds__(512, 1)
k_dsv41_sparse_attn_prefill_win_mq4_sm120(
    const __nv_bfloat16* __restrict__ Q, const uint4* __restrict__ WSRC,
    const int64_t* __restrict__ WLO, const int64_t* __restrict__ POS,
    const float* __restrict__ SINK, const float* __restrict__ COS,
    const float* __restrict__ SIN, __nv_bfloat16* __restrict__ OUT, float scale, int rows,
    int h_stride, int wsrc_rows) {
  const int r0 = static_cast<int>(blockIdx.x) * 4;
  if (r0 >= rows) return;

  __shared__ SparseAttnWinMq4Smem smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;   // 0..15
  const int lane = tid & 31;  // 0..31
  const int qi = wid >> 2;    // 0..3 (query in CTA)
  const int dw = wid & 3;     // 0..3 (128-dim slice: [dw*128 .. dw*128+127])
  const int gid = lane >> 2;  // 0..7
  const int t4 = lane & 3;    // 0..3

  const int64_t wlo = __ldg(WLO);
  const float ninf = __int_as_float(0xFF800000u);
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = scale * kLog2E;

  if (tid < 4) {
    const int rr = r0 + tid;
    const bool act = (rr < rows);
    smem.s_q_active[tid] = act ? 1u : 0u;
    smem.s_q_pos[tid] = act ? __ldg(POS + rr) : __ldg(POS + r0);
  }
  if (tid < 64) {
    const int q_i = tid >> 4;
    const int h_i = tid & 15;
    const float sk = (SINK != nullptr) ? __ldg(SINK + h_i) : ninf;
    smem.m[q_i][h_i] = (sk > -1e30f) ? (sk * kLog2E) : ninf;
    smem.l[q_i][h_i] = (sk > -1e30f) ? 1.0f : 0.0f;
  }
  __syncthreads();

  const bool q_active = (smem.s_q_active[qi] != 0u);
  const int64_t my_q_pos = smem.s_q_pos[qi];
  const int64_t my_win_floor = my_q_pos - 127;

  // Load Q[r0 + qi, 0..15, dw*128 .. dw*128+127] into 8 x m16n8k16 A-fragments (32 regs).
  uint32_t q_frag[8][4];
  if (q_active) {
    const __nv_bfloat16* q_row =
        Q + static_cast<int64_t>(r0 + qi) * static_cast<int64_t>(h_stride) * 512;
#pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      const int d_base = dw * 128 + k16 * 16;
      q_frag[k16][0] =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 2 * t4));
      q_frag[k16][1] =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 2 * t4));
      q_frag[k16][2] =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 8 + 2 * t4));
      q_frag[k16][3] =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 8 + 2 * t4));
    }
  } else {
#pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      q_frag[k16][0] = 0u;
      q_frag[k16][1] = 0u;
      q_frag[k16][2] = 0u;
      q_frag[k16][3] = 0u;
    }
  }

  // Output accumulator O[16, 128] in registers: 16 x n8 tiles x 4 floats (64 regs).
  float o_acc[16][4];
#pragma unroll
  for (int ni = 0; ni < 16; ++ni) {
    o_acc[ni][0] = 0.0f;
    o_acc[ni][1] = 0.0f;
    o_acc[ni][2] = 0.0f;
    o_acc[ni][3] = 0.0f;
  }

  const int ld_r0 = tid >> 6;  // 0..7
  const int ld_c8 = tid & 63;  // 0..63
  const int half_w = lane >> 4;
  const int k_lane = lane & 15;
  const uint32_t sub16_mask = (half_w == 0) ? 0x0000FFFFu : 0xFFFF0000u;

  const auto run_tile = [&](int64_t tile_k0, int64_t tile_k_end, int only_qi) {
    if (tid < 16) {
      const int64_t kp = tile_k0 + static_cast<int64_t>(tid);
      const int64_t sr = kp - wlo;
      const bool ok = (kp <= tile_k_end) && (sr >= 0) && (sr < wsrc_rows);
      smem.s_kp[tid] = kp;
      smem.s_row_ok[tid] = ok ? 1u : 0u;
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int j = rr * 8 + ld_r0;
      const int64_t kp = tile_k0 + static_cast<int64_t>(j);
      const int64_t sr = kp - wlo;
      const bool ok = (kp <= tile_k_end) && (sr >= 0) && (sr < wsrc_rows);
      smem.s_kv[j][ld_c8 ^ (j & 7)] =
          ok ? __ldg(WSRC + sr * 64 + ld_c8) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 1. QK^T: S_part[qi][dw][16, 16] = Q[16, 128] @ K[16, 128]^T
    float s_acc[2][4];
    s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f;
    s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;

    const bool my_tile_active = q_active && (only_qi < 0 || only_qi == qi);
    if (my_tile_active) {
#pragma unroll
      for (int ki = 0; ki < 2; ++ki) {
        const int r_ld = ki * 8 + (lane & 7);
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          const int c_ld = dw * 16 + k16 * 2 + ((lane >> 3) & 1);
          uint32_t b0, b1;
          sa_ldmatrix_x2(b0, b1, &smem.s_kv[r_ld][c_ld ^ (r_ld & 7)]);
          sa_mma_m16n8k16_bf16(s_acc[ki][0], s_acc[ki][1], s_acc[ki][2], s_acc[ki][3],
                               q_frag[k16][0], q_frag[k16][1], q_frag[k16][2], q_frag[k16][3], b0,
                               b1);
        }
      }
#pragma unroll
      for (int ki = 0; ki < 2; ++ki) {
        smem.u.s_part[qi][dw][gid][ki * 8 + 2 * t4] = s_acc[ki][0];
        smem.u.s_part[qi][dw][gid][ki * 8 + 2 * t4 + 1] = s_acc[ki][1];
        smem.u.s_part[qi][dw][gid + 8][ki * 8 + 2 * t4] = s_acc[ki][2];
        smem.u.s_part[qi][dw][gid + 8][ki * 8 + 2 * t4 + 1] = s_acc[ki][3];
      }
    }
    __syncthreads();

    // 2. Online softmax: each warp (qi, dw) processes 4 heads in 2 passes x 2 half-warps (16 keys).
    const int64_t kp = smem.s_kp[k_lane];
    const bool k_valid =
        my_tile_active && (smem.s_row_ok[k_lane] != 0u) && (kp >= my_win_floor) && (kp <= my_q_pos);
    __nv_bfloat16 p_reg[2];
    p_reg[0] = __float2bfloat16_rn(0.0f);
    p_reg[1] = __float2bfloat16_rn(0.0f);

    if (my_tile_active) {
#pragma unroll
      for (int p2 = 0; p2 < 2; ++p2) {
        const int h = dw * 4 + p2 * 2 + half_w;
        float sc = ninf;
        if (k_valid) {
          const float sum = smem.u.s_part[qi][0][h][k_lane] + smem.u.s_part[qi][1][h][k_lane] +
                            smem.u.s_part[qi][2][h][k_lane] + smem.u.s_part[qi][3][h][k_lane];
          sc = sum * scale_log2e;
        }
        float row_max = sc;
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 8, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 4, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 2, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 1, 16));

        const float m_old = smem.m[qi][h];
        const float m_new = fmaxf(m_old, row_max);
        const float p = (k_valid && m_new > -1e30f) ? exp2f(sc - m_new) : 0.0f;
        float p_sum = p;
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 8, 16);
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 4, 16);
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 2, 16);
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 1, 16);

        const float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2f(m_old - m_new) : 0.0f;
        if (k_lane == 0) {
          smem.alpha[qi][h] = alpha;
          smem.m[qi][h] = m_new;
          smem.l[qi][h] = smem.l[qi][h] * alpha + p_sum;
        }
        p_reg[p2] = __float2bfloat16_rn(p);
      }
    }
    __syncthreads();

    if (my_tile_active) {
      smem.u.p_bf16[qi][dw * 4 + 0 + half_w][k_lane] = p_reg[0];
      smem.u.p_bf16[qi][dw * 4 + 2 + half_w][k_lane] = p_reg[1];
    }
    __syncthreads();

    // 3. Rescale O and accumulate PV: O[16, 128] += P[16, 16] @ V[16, 128] (single k16 step!).
    if (my_tile_active) {
      const float a0 = smem.alpha[qi][gid];
      const float a1 = smem.alpha[qi][gid + 8];
#pragma unroll
      for (int ni = 0; ni < 16; ++ni) {
        o_acc[ni][0] *= a0;
        o_acc[ni][1] *= a0;
        o_acc[ni][2] *= a1;
        o_acc[ni][3] *= a1;
      }
      const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(&smem.u.p_bf16[qi][0][0]);
      const uint32_t pa0 = p_u32[gid * 8 + t4];
      const uint32_t pa1 = p_u32[(gid + 8) * 8 + t4];
      const uint32_t pa2 = p_u32[gid * 8 + 4 + t4];
      const uint32_t pa3 = p_u32[(gid + 8) * 8 + 4 + t4];
      const int v_row = lane & 15;
      const int v_swz_mask = v_row & 7;
#pragma unroll
      for (int ni = 0; ni < 16; ++ni) {
        const int c8 = dw * 16 + ni;
        uint32_t b0, b1;
        sa_ldmatrix_x2_trans(b0, b1, &smem.s_kv[v_row][c8 ^ v_swz_mask]);
        sa_mma_m16n8k16_bf16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3], pa0, pa1, pa2,
                             pa3, b0, b1);
      }
    }
    __syncthreads();
  };

  // Compute uniform window span across active queries in this CTA.
  int64_t min_k_start = (smem.s_q_pos[0] - 127 > wlo) ? (smem.s_q_pos[0] - 127) : wlo;
  int64_t max_q_pos = smem.s_q_pos[0];
#pragma unroll
  for (int q = 1; q < 4; ++q) {
    if (smem.s_q_active[q] != 0u) {
      const int64_t qp = smem.s_q_pos[q];
      const int64_t ks = (qp - 127 > wlo) ? (qp - 127) : wlo;
      if (ks < min_k_start) min_k_start = ks;
      if (qp > max_q_pos) max_q_pos = qp;
    }
  }
  const int64_t span = (max_q_pos >= min_k_start) ? (max_q_pos - min_k_start + 1) : 0;

  if (span > 0 && span <= 192) {
    const int n_tiles = static_cast<int>((span + 15) >> 4);
    for (int wb = 0; wb < n_tiles; ++wb) {
      run_tile(min_k_start + static_cast<int64_t>(wb * 16), max_q_pos, -1);
    }
  } else if (span > 192) {
    // Non-contiguous POS fallback: process each active query's own [k_start, q_pos] window cleanly.
    for (int aq = 0; aq < 4; ++aq) {
      if (smem.s_q_active[aq] == 0u) continue;
      const int64_t qp = smem.s_q_pos[aq];
      const int64_t ks = (qp - 127 > wlo) ? (qp - 127) : wlo;
      if (qp < ks) continue;
      const int n_tiles = static_cast<int>((qp - ks + 1 + 15) >> 4);
      for (int wb = 0; wb < n_tiles; ++wb) {
        run_tile(ks + static_cast<int64_t>(wb * 16), qp, aq);
      }
    }
  }

  // Epilogue: Normalize by 1/l, apply exact interleaved inverse RoPE on dims 448..511 (dw==3, ni>=8).
  if (q_active) {
    const float inv_l0 = (smem.l[qi][gid] > 0.0f) ? (1.0f / smem.l[qi][gid]) : 0.0f;
    const float inv_l1 = (smem.l[qi][gid + 8] > 0.0f) ? (1.0f / smem.l[qi][gid + 8]) : 0.0f;
    __nv_bfloat16* out_row =
        OUT + static_cast<int64_t>(r0 + qi) * static_cast<int64_t>(h_stride) * 512;
    const bool do_inv_rope = (dw == 3) && (COS != nullptr) && (SIN != nullptr);

#pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
      float v0 = o_acc[ni][0] * inv_l0;
      float v1 = o_acc[ni][1] * inv_l0;
      float v2 = o_acc[ni][2] * inv_l1;
      float v3 = o_acc[ni][3] * inv_l1;
      if (do_inv_rope && ni >= 8) {
        const int64_t t = my_q_pos * 32 + static_cast<int64_t>((ni - 8) * 4 + t4);
        const float c = __ldg(COS + t);
        const float s = -__ldg(SIN + t);  // inverse = true
        const float r0_v = fmaf(v0, c, -v1 * s);
        const float r1_v = fmaf(v1, c, v0 * s);
        const float r2_v = fmaf(v2, c, -v3 * s);
        const float r3_v = fmaf(v3, c, v2 * s);
        v0 = r0_v;
        v1 = r1_v;
        v2 = r2_v;
        v3 = r3_v;
      }
      const int d_col = dw * 128 + ni * 8 + 2 * t4;
      *reinterpret_cast<uint32_t*>(out_row + gid * 512 + d_col) = sa_pack_bf16x2(v0, v1);
      *reinterpret_cast<uint32_t*>(out_row + (gid + 8) * 512 + d_col) = sa_pack_bf16x2(v2, v3);
    }
  }
}

// 2x-rate FP16-accumulate M_q = 4, BN = 16 Sliding-Window Sparse Attention Prefill (n_idx == 0):
//   - Pre-converted WSRC_F16 + cp.async.ca direct L2->SMEM loads (zero BF16->FP16 ALU!).
//   - 2x Tensor Core throughput (FP16-acc MMA), disjoint p_f16 (3 barriers/tile vs 4).
//   - Optional fused forward Q-RoPE + optional fused 4-group NVFP4 output directly into ch.o!
struct alignas(128) SparseAttnWinMq4F16Smem {
  uint4 s_kv[16][64];               // 16,384 B (FP16 KV, XOR-swizzled)
  uint32_t s_part_h2[4][4][16][8];  //  8,192 B ([qi][dw][h][k_pair], half2)
  __half p_f16[4][16][16];          //  2,048 B (disjoint from s_part_h2!)
  float m[4][16];                   //    256 B
  float l[4][16];                   //    256 B
  float alpha[4][16];               //    256 B
  int64_t s_kp[16];                 //    128 B
  int64_t s_q_pos[4];               //     32 B
  uint8_t s_row_ok[16];             //     16 B
  uint8_t s_q_active[4];            //      4 B
};
static_assert(sizeof(SparseAttnWinMq4F16Smem) <= 49152,
              "SparseAttnWinMq4F16Smem must fit standard 48 KB SMEM");

__global__ void __launch_bounds__(512, 1)
k_dsv41_sparse_attn_prefill_win_mq4_f16acc_sm120(
    const __nv_bfloat16* __restrict__ Q, const uint4* __restrict__ WSRC_F16,
    const int64_t* __restrict__ WLO, const int64_t* __restrict__ POS,
    const float* __restrict__ SINK, const float* __restrict__ COS,
    const float* __restrict__ SIN, __nv_bfloat16* __restrict__ OUT,
    uint32_t* __restrict__ OUT_Q4_u32, uint8_t* __restrict__ OUT_SF, float scale, int rows,
    int h_stride, int out_h_stride, int wsrc_rows, int fuse_q_rope, int out_groups,
    int out_nv_rows) {
  const int r0 = static_cast<int>(blockIdx.x) * 4;
  if (r0 >= rows) return;

  __shared__ SparseAttnWinMq4F16Smem smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;   // 0..15
  const int lane = tid & 31;  // 0..31
  const int qi = wid >> 2;    // 0..3
  const int dw = wid & 3;     // 0..3 (128 dims/warp)
  const int gid = lane >> 2;  // 0..7
  const int t4 = lane & 3;    // 0..3

  const int64_t wlo = __ldg(WLO);
  const float ninf = __int_as_float(0xFF800000u);
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e_x8 = scale * kLog2E * 8.0f;

  if (tid < 4) {
    const int rr = r0 + tid;
    const bool act = (rr < rows);
    smem.s_q_active[tid] = act ? 1u : 0u;
    smem.s_q_pos[tid] = act ? __ldg(POS + rr) : __ldg(POS + r0);
  }
  if (tid < 64) {
    const int q_i = tid >> 4;
    const int h_i = tid & 15;
    const float sk = (SINK != nullptr) ? __ldg(SINK + h_i) : ninf;
    smem.m[q_i][h_i] = (sk > -1e30f) ? (sk * kLog2E) : ninf;
    smem.l[q_i][h_i] = (sk > -1e30f) ? 1.0f : 0.0f;
  }
  __syncthreads();

  const bool q_active = (smem.s_q_active[qi] != 0u);
  const int64_t my_q_pos = smem.s_q_pos[qi];
  const int64_t my_win_floor = my_q_pos - 127;

  const __half2 q_prescale = __float2half2_rn(0.125f);
  auto bf2_to_f16_scaled = [&](uint32_t bf2) -> uint32_t {
    const uint32_t h2u = sa_bf16x2_to_f16x2_u32(bf2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&h2u), q_prescale);
    return *reinterpret_cast<const uint32_t*>(&h2);
  };
  auto bf2_rope_to_f16_scaled = [&](uint32_t bf2, float cs, float sn) -> uint32_t {
    const float a = __uint_as_float(bf2 << 16);
    const float b = __uint_as_float(bf2 & 0xFFFF0000u);
    const float r0_v = fminf(fmaxf(fmaf(a, cs, -b * sn) * 0.125f, -65504.0f), 65504.0f);
    const float r1_v = fminf(fmaxf(fmaf(b, cs, a * sn) * 0.125f, -65504.0f), 65504.0f);
    const __half2_raw hr = __half2_raw(__floats2half2_rn(r0_v, r1_v));
    return static_cast<uint32_t>(hr.x) | (static_cast<uint32_t>(hr.y) << 16);
  };

  uint32_t q_frag[8][4];
  if (q_active) {
    const __nv_bfloat16* q_row =
        Q + static_cast<int64_t>(r0 + qi) * static_cast<int64_t>(h_stride) * 512;
    const bool do_fwd_q_rope =
        (fuse_q_rope != 0) && (dw == 3) && (COS != nullptr) && (SIN != nullptr);
#pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      const int d_base = dw * 128 + k16 * 16;
      const uint32_t raw0 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 2 * t4));
      const uint32_t raw1 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 2 * t4));
      const uint32_t raw2 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 8 + 2 * t4));
      const uint32_t raw3 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 8 + 2 * t4));
      if (do_fwd_q_rope && k16 >= 4) {
        const int64_t t0 = my_q_pos * 32 + static_cast<int64_t>((k16 - 4) * 8 + t4);
        const int64_t t1 = t0 + 4;
        const float c0 = __ldg(COS + t0);
        const float s0 = __ldg(SIN + t0);
        const float c1 = __ldg(COS + t1);
        const float s1 = __ldg(SIN + t1);
        q_frag[k16][0] = bf2_rope_to_f16_scaled(raw0, c0, s0);
        q_frag[k16][1] = bf2_rope_to_f16_scaled(raw1, c0, s0);
        q_frag[k16][2] = bf2_rope_to_f16_scaled(raw2, c1, s1);
        q_frag[k16][3] = bf2_rope_to_f16_scaled(raw3, c1, s1);
      } else {
        q_frag[k16][0] = bf2_to_f16_scaled(raw0);
        q_frag[k16][1] = bf2_to_f16_scaled(raw1);
        q_frag[k16][2] = bf2_to_f16_scaled(raw2);
        q_frag[k16][3] = bf2_to_f16_scaled(raw3);
      }
    }
  } else {
#pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      q_frag[k16][0] = 0u;
      q_frag[k16][1] = 0u;
      q_frag[k16][2] = 0u;
      q_frag[k16][3] = 0u;
    }
  }

  float o_acc[16][4];
#pragma unroll
  for (int ni = 0; ni < 16; ++ni) {
    o_acc[ni][0] = 0.0f;
    o_acc[ni][1] = 0.0f;
    o_acc[ni][2] = 0.0f;
    o_acc[ni][3] = 0.0f;
  }

  const int ld_r0 = tid >> 6;  // 0..7
  const int ld_c8 = tid & 63;  // 0..63
  const int half_w = lane >> 4;
  const int k_lane = lane & 15;
  const int k_pair = k_lane >> 1;
  const int k_hi = k_lane & 1;
  const uint32_t sub16_mask = (half_w == 0) ? 0x0000FFFFu : 0xFFFF0000u;

  const auto run_tile_f16 = [&](int64_t tile_k0, int64_t tile_k_end, int only_qi) {
    if (tid < 16) {
      const int64_t kp = tile_k0 + static_cast<int64_t>(tid);
      const int64_t sr = kp - wlo;
      const bool ok = (kp <= tile_k_end) && (sr >= 0) && (sr < wsrc_rows);
      smem.s_kp[tid] = kp;
      smem.s_row_ok[tid] = ok ? 1u : 0u;
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int j = rr * 8 + ld_r0;
      const int64_t kp = tile_k0 + static_cast<int64_t>(j);
      const int64_t sr = kp - wlo;
      const bool ok = (kp <= tile_k_end) && (sr >= 0) && (sr < wsrc_rows);
      const uint4* src_ptr = ok ? (WSRC_F16 + sr * 64 + ld_c8) : WSRC_F16;
      sa_cp_async16_ca(&smem.s_kv[j][ld_c8 ^ (j & 7)], src_ptr, ok ? 16 : 0);
    }
    sa_cp_async_commit();
    sa_cp_async_wait0();
    __syncthreads();

    uint32_t s_acc[2][2];
    s_acc[0][0] = 0u; s_acc[0][1] = 0u;
    s_acc[1][0] = 0u; s_acc[1][1] = 0u;

    const bool my_tile_active = q_active && (only_qi < 0 || only_qi == qi);
    if (my_tile_active) {
#pragma unroll
      for (int ki = 0; ki < 2; ++ki) {
        const int r_ld = ki * 8 + (lane & 7);
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          const int c_ld = dw * 16 + k16 * 2 + ((lane >> 3) & 1);
          uint32_t b0, b1;
          sa_ldmatrix_x2(b0, b1, &smem.s_kv[r_ld][c_ld ^ (r_ld & 7)]);
          sa_mma_m16n8k16_f16_acc(s_acc[ki][0], s_acc[ki][1], q_frag[k16][0], q_frag[k16][1],
                                  q_frag[k16][2], q_frag[k16][3], b0, b1);
        }
      }
#pragma unroll
      for (int ki = 0; ki < 2; ++ki) {
        const int pair = ki * 4 + t4;
        smem.s_part_h2[qi][dw][gid][pair] = s_acc[ki][0];
        smem.s_part_h2[qi][dw][gid + 8][pair] = s_acc[ki][1];
      }
    }
    __syncthreads();

    const int64_t kp = smem.s_kp[k_lane];
    const bool k_valid =
        my_tile_active && (smem.s_row_ok[k_lane] != 0u) && (kp >= my_win_floor) && (kp <= my_q_pos);

    if (my_tile_active) {
#pragma unroll
      for (int p2 = 0; p2 < 2; ++p2) {
        const int h = dw * 4 + p2 * 2 + half_w;
        float sc = ninf;
        if (k_valid) {
          const uint32_t u0 = smem.s_part_h2[qi][0][h][k_pair];
          const uint32_t u1 = smem.s_part_h2[qi][1][h][k_pair];
          const uint32_t u2 = smem.s_part_h2[qi][2][h][k_pair];
          const uint32_t u3 = smem.s_part_h2[qi][3][h][k_pair];
          const __half2 h01 = __hadd2(*reinterpret_cast<const __half2*>(&u0),
                                      *reinterpret_cast<const __half2*>(&u1));
          const __half2 h23 = __hadd2(*reinterpret_cast<const __half2*>(&u2),
                                      *reinterpret_cast<const __half2*>(&u3));
          const float2 f01 = __half22float2(h01);
          const float2 f23 = __half22float2(h23);
          const float sum = k_hi ? (f01.y + f23.y) : (f01.x + f23.x);
          sc = sum * scale_log2e_x8;
        }
        float row_max = sc;
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 8, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 4, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 2, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(sub16_mask, row_max, 1, 16));

        const float m_old = smem.m[qi][h];
        const float m_new = fmaxf(m_old, row_max);
        const float p = (k_valid && m_new > -1e30f) ? exp2f(sc - m_new) : 0.0f;
        float p_sum = p;
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 8, 16);
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 4, 16);
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 2, 16);
        p_sum += __shfl_xor_sync(sub16_mask, p_sum, 1, 16);

        const float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2f(m_old - m_new) : 0.0f;
        if (k_lane == 0) {
          smem.alpha[qi][h] = alpha;
          smem.m[qi][h] = m_new;
          smem.l[qi][h] = smem.l[qi][h] * alpha + p_sum;
        }
        smem.p_f16[qi][h][k_lane] = __float2half_rn(p);
      }
    }
    __syncthreads();

    if (my_tile_active) {
      const float a0 = smem.alpha[qi][gid];
      const float a1 = smem.alpha[qi][gid + 8];
      const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(&smem.p_f16[qi][0][0]);
      const uint32_t pa0 = p_u32[gid * 8 + t4];
      const uint32_t pa1 = p_u32[(gid + 8) * 8 + t4];
      const uint32_t pa2 = p_u32[gid * 8 + 4 + t4];
      const uint32_t pa3 = p_u32[(gid + 8) * 8 + 4 + t4];
      const int v_row = lane & 15;
      const int v_swz_mask = v_row & 7;
#pragma unroll
      for (int ni = 0; ni < 16; ++ni) {
        const int c8 = dw * 16 + ni;
        uint32_t b0, b1;
        sa_ldmatrix_x2_trans(b0, b1, &smem.s_kv[v_row][c8 ^ v_swz_mask]);
        uint32_t d01 = 0u, d23 = 0u;
        sa_mma_m16n8k16_f16_acc(d01, d23, pa0, pa1, pa2, pa3, b0, b1);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&d01));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&d23));
        o_acc[ni][0] = fmaf(o_acc[ni][0], a0, f01.x);
        o_acc[ni][1] = fmaf(o_acc[ni][1], a0, f01.y);
        o_acc[ni][2] = fmaf(o_acc[ni][2], a1, f23.x);
        o_acc[ni][3] = fmaf(o_acc[ni][3], a1, f23.y);
      }
    }
    __syncthreads();
  };

  int64_t min_k_start = (smem.s_q_pos[0] - 127 > wlo) ? (smem.s_q_pos[0] - 127) : wlo;
  int64_t max_q_pos = smem.s_q_pos[0];
#pragma unroll
  for (int q = 1; q < 4; ++q) {
    if (smem.s_q_active[q] != 0u) {
      const int64_t qp = smem.s_q_pos[q];
      const int64_t ks = (qp - 127 > wlo) ? (qp - 127) : wlo;
      if (ks < min_k_start) min_k_start = ks;
      if (qp > max_q_pos) max_q_pos = qp;
    }
  }
  const int64_t span = (max_q_pos >= min_k_start) ? (max_q_pos - min_k_start + 1) : 0;

  if (span > 0 && span <= 192) {
    const int n_tiles = static_cast<int>((span + 15) >> 4);
    for (int wb = 0; wb < n_tiles; ++wb) {
      run_tile_f16(min_k_start + static_cast<int64_t>(wb * 16), max_q_pos, -1);
    }
  } else if (span > 192) {
    for (int aq = 0; aq < 4; ++aq) {
      if (smem.s_q_active[aq] == 0u) continue;
      const int64_t qp = smem.s_q_pos[aq];
      const int64_t ks = (qp - 127 > wlo) ? (qp - 127) : wlo;
      if (qp < ks) continue;
      const int n_tiles = static_cast<int>((qp - ks + 1 + 15) >> 4);
      for (int wb = 0; wb < n_tiles; ++wb) {
        run_tile_f16(ks + static_cast<int64_t>(wb * 16), qp, aq);
      }
    }
  }

  if (q_active) {
    const int r = r0 + qi;
    const float inv_l0 = (smem.l[qi][gid] > 0.0f) ? (1.0f / smem.l[qi][gid]) : 0.0f;
    const float inv_l1 = (smem.l[qi][gid + 8] > 0.0f) ? (1.0f / smem.l[qi][gid + 8]) : 0.0f;
    const bool do_inv_rope = (dw == 3) && (COS != nullptr) && (SIN != nullptr);

    if (OUT_Q4_u32 != nullptr && OUT_SF != nullptr) {
      const int g0 = (out_groups == 2) ? 0 : (gid >> 2);
      const int g1 = (out_groups == 2) ? 1 : ((gid + 8) >> 2);
      const int lh = (out_groups == 2) ? gid : (gid & 3);
      const int kb_pad4 = (out_groups == 2) ? 256 : 128;
      const size_t q4_row_u32 = static_cast<size_t>(kb_pad4) * 2ull;
      const size_t q4_group_u32 = static_cast<size_t>(out_nv_rows) * q4_row_u32;
      const size_t sf_group_bytes =
          (static_cast<size_t>(out_nv_rows + 127) & ~127ull) * static_cast<size_t>(kb_pad4);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t sf4_0 = 0u;
        uint32_t sf4_1 = 0u;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int p_tot = half * 4 + p;
          const int ni0 = p_tot * 2;
          const int ni1 = ni0 + 1;
          float v0a = o_acc[ni0][0] * inv_l0;
          float v1a = o_acc[ni0][1] * inv_l0;
          float v2a = o_acc[ni0][2] * inv_l1;
          float v3a = o_acc[ni0][3] * inv_l1;
          float v0b = o_acc[ni1][0] * inv_l0;
          float v1b = o_acc[ni1][1] * inv_l0;
          float v2b = o_acc[ni1][2] * inv_l1;
          float v3b = o_acc[ni1][3] * inv_l1;
          if (do_inv_rope && half == 1) {
            const int64_t ta = my_q_pos * 32 + static_cast<int64_t>((ni0 - 8) * 4 + t4);
            const float ca = __ldg(COS + ta);
            const float sa = -__ldg(SIN + ta);
            const float r0a = fmaf(v0a, ca, -v1a * sa);
            const float r1a = fmaf(v1a, ca, v0a * sa);
            const float r2a = fmaf(v2a, ca, -v3a * sa);
            const float r3a = fmaf(v3a, ca, v2a * sa);
            v0a = r0a; v1a = r1a; v2a = r2a; v3a = r3a;

            const int64_t tb = ta + 4;
            const float cb = __ldg(COS + tb);
            const float sb = -__ldg(SIN + tb);
            const float r0b = fmaf(v0b, cb, -v1b * sb);
            const float r1b = fmaf(v1b, cb, v0b * sb);
            const float r2b = fmaf(v2b, cb, -v3b * sb);
            const float r3b = fmaf(v3b, cb, v2b * sb);
            v0b = r0b; v1b = r1b; v2b = r2b; v3b = r3b;
          }
          uint32_t w_lo0, w_hi0, w_lo1, w_hi1;
          uint8_t sc0, sc1;
          sa_quant16_quad_nvfp4(v0a, v1a, v0b, v1b, lane, w_lo0, w_hi0, sc0);
          sa_quant16_quad_nvfp4(v2a, v3a, v2b, v3b, lane, w_lo1, w_hi1, sc1);
          if (t4 == 0) {
            const int kb = lh * 32 + dw * 8 + p_tot;
            *reinterpret_cast<uint2*>(OUT_Q4_u32 + static_cast<size_t>(g0) * q4_group_u32 +
                                      static_cast<size_t>(r) * q4_row_u32 + kb * 2) =
                make_uint2(w_lo0, w_hi0);
            *reinterpret_cast<uint2*>(OUT_Q4_u32 + static_cast<size_t>(g1) * q4_group_u32 +
                                      static_cast<size_t>(r) * q4_row_u32 + kb * 2) =
                make_uint2(w_lo1, w_hi1);
            sf4_0 |= (static_cast<uint32_t>(sc0) << (p * 8));
            sf4_1 |= (static_cast<uint32_t>(sc1) << (p * 8));
          }
        }
        if (t4 == 0) {
          const int kb_base = lh * 32 + dw * 8 + half * 4;
          const size_t sf_off = sa_nvfp4_sf_offset(r, kb_base, kb_pad4);
          *reinterpret_cast<uint32_t*>(OUT_SF + static_cast<size_t>(g0) * sf_group_bytes + sf_off) =
              sf4_0;
          *reinterpret_cast<uint32_t*>(OUT_SF + static_cast<size_t>(g1) * sf_group_bytes + sf_off) =
              sf4_1;
        }
      }
    } else {
      __nv_bfloat16* out_row =
          OUT + static_cast<int64_t>(r) * static_cast<int64_t>(out_h_stride) * 512;
#pragma unroll
      for (int ni = 0; ni < 16; ++ni) {
        float v0 = o_acc[ni][0] * inv_l0;
        float v1 = o_acc[ni][1] * inv_l0;
        float v2 = o_acc[ni][2] * inv_l1;
        float v3 = o_acc[ni][3] * inv_l1;
        if (do_inv_rope && ni >= 8) {
          const int64_t t = my_q_pos * 32 + static_cast<int64_t>((ni - 8) * 4 + t4);
          const float c = __ldg(COS + t);
          const float s = -__ldg(SIN + t);
          const float r0_v = fmaf(v0, c, -v1 * s);
          const float r1_v = fmaf(v1, c, v0 * s);
          const float r2_v = fmaf(v2, c, -v3 * s);
          const float r3_v = fmaf(v3, c, v2 * s);
          v0 = r0_v; v1 = r1_v; v2 = r2_v; v3 = r3_v;
        }
        const int d_col = dw * 128 + ni * 8 + 2 * t4;
        *reinterpret_cast<uint32_t*>(out_row + gid * 512 + d_col) = sa_pack_bf16x2(v0, v1);
        *reinterpret_cast<uint32_t*>(out_row + (gid + 8) * 512 + d_col) = sa_pack_bf16x2(v2, v3);
      }
    }
  }
}

// Zero-Register-Spill M_q = 2 (512t = 2 queries x 8 warps/query) Shared-Window + Independent
// Per-Query Named-Barrier (bar.sync qi+1, 256) 2x FP16-acc Sparse Attention Prefill (n_idx > 0):
//   - Identical per-thread register footprint to M_q=1 f16acc (q_frag[4][4] + o_acc[8][4] ~ 72
//     regs << 128 regs -> ZERO local memory spills!).
//   - Identical 16 warps/SM saturation (1 CTA/SM x 512 threads = 16 warps/SM, 85.0 KB SMEM).
//   - Phase A shares BN=32 WSRC tiles across 2 consecutive queries (5 tiles/2 queries = 2.5
//     tiles/query vs 4.0 in M_q=1 -> -37.5% L2 read bandwidth on the 608 GB/s L2 wall!).
//   - Phase B overlays s_kv_b[2][32][64] so each query runs full BN=32 software-pipelined FP4
//     attention completely independently with hardware named barriers bar.sync (qi+1), 256.
//   - Supports fused Q-RoPE + fused 2/4-group NVFP4 epilogue (including padded out_nv_rows).
struct alignas(128) SparseAttnMq2F16Smem {
  union {
    uint4 s_kv_a[32][64];            // 32,768 B (Phase A: shared 32-row FP16 window)
    uint4 s_kv_b[2][32][64];         // 65,536 B (Phase B: per-query 32-row FP16 compressed KV)
  } kv;
  uint32_t s_part_h2[2][8][16][16];  // 16,384 B ([qi][wid][h][pair], XOR-swizzled half2)
  __half p_f16[2][16][32];           //  2,048 B (disjoint from s_part_h2!)
  float m[2][16];                    //    128 B
  float l[2][16];                    //    128 B
  float alpha[2][16];                //    128 B
  int64_t s_kp[32];                  //    256 B
  int64_t s_q_pos[2];                //     16 B
  uint8_t s_row_ok[32];              //     32 B
  uint8_t s_q_active[2];             //      2 B
  int32_t s_cidx[2][2][32];          //    512 B (double-buffered per-query compressed indices)
  uint32_t s_kvalid_mask[2][2];      //     16 B
  int32_t s_any_valid[2][2];         //     16 B
};
static_assert(sizeof(SparseAttnMq2F16Smem) <= 101376,
              "SparseAttnMq2F16Smem must fit 100 KB dynamic SMEM on SM121a");

__global__ void __launch_bounds__(512, 1)
k_dsv41_sparse_attn_prefill_mq2_f16acc_sm120(
    const __nv_bfloat16* __restrict__ Q, const uint4* __restrict__ WSRC,
    const uint4* __restrict__ WSRC_F16, const int64_t* __restrict__ WLO,
    const uint8_t* __restrict__ COMP_CODES, const uint8_t* __restrict__ COMP_SCALES,
    const int64_t* __restrict__ IDX, const int64_t* __restrict__ POS,
    const float* __restrict__ SINK, const float* __restrict__ COS,
    const float* __restrict__ SIN, __nv_bfloat16* __restrict__ OUT,
    uint32_t* __restrict__ OUT_Q4_u32, uint8_t* __restrict__ OUT_SF, float scale, int rows,
    int h_stride, int out_h_stride, int wsrc_rows, int n_idx, int fuse_q_rope, int out_groups,
    int out_nv_rows) {
  const int r0 = static_cast<int>(blockIdx.x) * 2;
  if (r0 >= rows) return;

  extern __shared__ uint8_t dyn_smem_raw[];
  auto& smem = *reinterpret_cast<SparseAttnMq2F16Smem*>(dyn_smem_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int qi = tid >> 8;     // 0..1 (query in CTA)
  const int ltid = tid & 255;  // 0..255 within query qi
  const int wid = ltid >> 5;   // 0..7 (64 dims/warp, identical to M_q=1 f16acc!)
  const int lane = ltid & 31;  // 0..31
  const int gid = lane >> 2;   // 0..7
  const int t4 = lane & 3;     // 0..3

  const int64_t wlo = __ldg(WLO);
  const float ninf = __int_as_float(0xFF800000u);
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e_x8 = scale * kLog2E * 8.0f;

  if (tid < 2) {
    const int rr = r0 + tid;
    const bool act = (rr < rows);
    smem.s_q_active[tid] = act ? 1u : 0u;
    smem.s_q_pos[tid] = act ? __ldg(POS + rr) : __ldg(POS + r0);
  }
  if (tid < 32) {
    const int q_i = tid >> 4;
    const int h_i = tid & 15;
    const float sk = (SINK != nullptr) ? __ldg(SINK + h_i) : ninf;
    smem.m[q_i][h_i] = (sk > -1e30f) ? (sk * kLog2E) : ninf;
    smem.l[q_i][h_i] = (sk > -1e30f) ? 1.0f : 0.0f;
  }
  __syncthreads();

  const bool q_active = (smem.s_q_active[qi] != 0u);
  const int64_t my_q_pos = smem.s_q_pos[qi];
  const int64_t my_win_floor = my_q_pos - 127;

  const __half2 q_prescale = __float2half2_rn(0.125f);
  auto bf2_to_f16_scaled = [&](uint32_t bf2) -> uint32_t {
    const uint32_t h2u = sa_bf16x2_to_f16x2_u32(bf2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&h2u), q_prescale);
    return *reinterpret_cast<const uint32_t*>(&h2);
  };
  auto bf2_rope_to_f16_scaled = [&](uint32_t bf2, float cs, float sn) -> uint32_t {
    const float a = __uint_as_float(bf2 << 16);
    const float b = __uint_as_float(bf2 & 0xFFFF0000u);
    const float r0_v = fminf(fmaxf(fmaf(a, cs, -b * sn) * 0.125f, -65504.0f), 65504.0f);
    const float r1_v = fminf(fmaxf(fmaf(b, cs, a * sn) * 0.125f, -65504.0f), 65504.0f);
    const __half2_raw hr = __half2_raw(__floats2half2_rn(r0_v, r1_v));
    return static_cast<uint32_t>(hr.x) | (static_cast<uint32_t>(hr.y) << 16);
  };

  uint32_t q_frag[4][4];
  if (q_active) {
    const __nv_bfloat16* q_row =
        Q + static_cast<int64_t>(r0 + qi) * static_cast<int64_t>(h_stride) * 512;
    const bool do_fwd_q_rope =
        (fuse_q_rope != 0) && (wid == 7) && (COS != nullptr) && (SIN != nullptr);
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int d_base = wid * 64 + k16 * 16;
      const uint32_t raw0 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 2 * t4));
      const uint32_t raw1 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 2 * t4));
      const uint32_t raw2 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + gid * 512 + d_base + 8 + 2 * t4));
      const uint32_t raw3 =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + (gid + 8) * 512 + d_base + 8 + 2 * t4));
      if (do_fwd_q_rope) {
        const int64_t t0 = my_q_pos * 32 + static_cast<int64_t>(k16 * 8 + t4);
        const int64_t t1 = t0 + 4;
        const float c0 = __ldg(COS + t0);
        const float s0 = __ldg(SIN + t0);
        const float c1 = __ldg(COS + t1);
        const float s1 = __ldg(SIN + t1);
        q_frag[k16][0] = bf2_rope_to_f16_scaled(raw0, c0, s0);
        q_frag[k16][1] = bf2_rope_to_f16_scaled(raw1, c0, s0);
        q_frag[k16][2] = bf2_rope_to_f16_scaled(raw2, c1, s1);
        q_frag[k16][3] = bf2_rope_to_f16_scaled(raw3, c1, s1);
      } else {
        q_frag[k16][0] = bf2_to_f16_scaled(raw0);
        q_frag[k16][1] = bf2_to_f16_scaled(raw1);
        q_frag[k16][2] = bf2_to_f16_scaled(raw2);
        q_frag[k16][3] = bf2_to_f16_scaled(raw3);
      }
    }
  } else {
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      q_frag[k16][0] = 0u;
      q_frag[k16][1] = 0u;
      q_frag[k16][2] = 0u;
      q_frag[k16][3] = 0u;
    }
  }

  float o_acc[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    o_acc[ni][0] = 0.0f;
    o_acc[ni][1] = 0.0f;
    o_acc[ni][2] = 0.0f;
    o_acc[ni][3] = 0.0f;
  }

  const int ld_r0 = tid >> 6;  // 0..7
  const int ld_c8 = tid & 63;  // 0..63
  const int r_pair = lane >> 1;
  const int r_hi = lane & 1;

  // Phase A: Shared BN=32 Sliding Window across both queries r0 and r0+1.
  const auto run_win_tile = [&](int64_t tile_k0, int64_t tile_k_end, int only_qi) {
    if (tid < 32) {
      const int64_t kp = tile_k0 + static_cast<int64_t>(tid);
      const int64_t sr = kp - wlo;
      const bool ok = (kp <= tile_k_end) && (sr >= 0) && (sr < wsrc_rows);
      smem.s_kp[tid] = kp;
      smem.s_row_ok[tid] = ok ? 1u : 0u;
    }
    if (WSRC_F16 != nullptr) {
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int j = rr * 8 + ld_r0;
        const int64_t kp = tile_k0 + static_cast<int64_t>(j);
        const int64_t sr = kp - wlo;
        const bool ok = (kp <= tile_k_end) && (sr >= 0) && (sr < wsrc_rows);
        const uint4* src_ptr = ok ? (WSRC_F16 + sr * 64 + ld_c8) : WSRC_F16;
        sa_cp_async16_ca(&smem.kv.s_kv_a[j][ld_c8 ^ (j & 7)], src_ptr, ok ? 16 : 0);
      }
      sa_cp_async_commit();
      sa_cp_async_wait0();
    } else {
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int j = rr * 8 + ld_r0;
        const int64_t kp = tile_k0 + static_cast<int64_t>(j);
        const int64_t sr = kp - wlo;
        const bool ok = (kp <= tile_k_end) && (sr >= 0) && (sr < wsrc_rows);
        uint4 wv = ok ? __ldg(WSRC + sr * 64 + ld_c8) : make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
          wv.x = sa_bf16x2_to_f16x2_u32(wv.x);
          wv.y = sa_bf16x2_to_f16x2_u32(wv.y);
          wv.z = sa_bf16x2_to_f16x2_u32(wv.z);
          wv.w = sa_bf16x2_to_f16x2_u32(wv.w);
        }
        smem.kv.s_kv_a[j][ld_c8 ^ (j & 7)] = wv;
      }
    }
    __syncthreads();

    const bool my_tile_active = q_active && (only_qi < 0 || only_qi == qi);
    if (my_tile_active) {
      uint32_t s_acc[4][2];
#pragma unroll
      for (int ki = 0; ki < 4; ++ki) {
        s_acc[ki][0] = 0u;
        s_acc[ki][1] = 0u;
      }
#pragma unroll
      for (int ki = 0; ki < 4; ++ki) {
        const int r_ld = ki * 8 + (lane & 7);
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
          const int c_ld = wid * 8 + k16 * 2 + ((lane >> 3) & 1);
          uint32_t b0, b1;
          sa_ldmatrix_x2(b0, b1, &smem.kv.s_kv_a[r_ld][c_ld ^ (r_ld & 7)]);
          sa_mma_m16n8k16_f16_acc(s_acc[ki][0], s_acc[ki][1], q_frag[k16][0], q_frag[k16][1],
                                  q_frag[k16][2], q_frag[k16][3], b0, b1);
        }
      }
#pragma unroll
      for (int ki = 0; ki < 4; ++ki) {
        const int pair = ki * 4 + t4;
        smem.s_part_h2[qi][wid][gid][sa_spart_h2_swz(gid, pair)] = s_acc[ki][0];
        smem.s_part_h2[qi][wid][gid + 8][sa_spart_h2_swz(gid + 8, pair)] = s_acc[ki][1];
      }
    }
    __syncthreads();

    if (my_tile_active) {
      const int64_t kp = smem.s_kp[lane];
      const bool k_valid =
          (smem.s_row_ok[lane] != 0u) && (kp >= my_win_floor) && (kp <= my_q_pos);
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int h = wid * 2 + hi;
        float sc = ninf;
        if (k_valid) {
          const int p_swz = sa_spart_h2_swz(h, r_pair);
          const uint32_t u0 = smem.s_part_h2[qi][0][h][p_swz];
          const uint32_t u1 = smem.s_part_h2[qi][1][h][p_swz];
          const uint32_t u2 = smem.s_part_h2[qi][2][h][p_swz];
          const uint32_t u3 = smem.s_part_h2[qi][3][h][p_swz];
          const uint32_t u4 = smem.s_part_h2[qi][4][h][p_swz];
          const uint32_t u5 = smem.s_part_h2[qi][5][h][p_swz];
          const uint32_t u6 = smem.s_part_h2[qi][6][h][p_swz];
          const uint32_t u7 = smem.s_part_h2[qi][7][h][p_swz];
          const __half2 h01 = __hadd2(*reinterpret_cast<const __half2*>(&u0),
                                      *reinterpret_cast<const __half2*>(&u1));
          const __half2 h23 = __hadd2(*reinterpret_cast<const __half2*>(&u2),
                                      *reinterpret_cast<const __half2*>(&u3));
          const __half2 h45 = __hadd2(*reinterpret_cast<const __half2*>(&u4),
                                      *reinterpret_cast<const __half2*>(&u5));
          const __half2 h67 = __hadd2(*reinterpret_cast<const __half2*>(&u6),
                                      *reinterpret_cast<const __half2*>(&u7));
          const __half2 h03 = __hadd2(h01, h23);
          const __half2 h47 = __hadd2(h45, h67);
          const float2 f03 = __half22float2(h03);
          const float2 f47 = __half22float2(h47);
          const float sum = r_hi ? (f03.y + f47.y) : (f03.x + f47.x);
          sc = sum * scale_log2e_x8;
        }
        float row_max = sc;
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 8));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 4));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 1));

        const float m_old = smem.m[qi][h];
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
          smem.alpha[qi][h] = alpha;
          smem.m[qi][h] = m_new;
          smem.l[qi][h] = smem.l[qi][h] * alpha + p_sum;
        }
        smem.p_f16[qi][h][lane] = __float2half_rn(p);
      }
    }
    __syncthreads();

    if (my_tile_active) {
      const float a0 = smem.alpha[qi][gid];
      const float a1 = smem.alpha[qi][gid + 8];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] *= a0;
        o_acc[ni][1] *= a0;
        o_acc[ni][2] *= a1;
        o_acc[ni][3] *= a1;
      }
      uint32_t dO[8][2];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        dO[ni][0] = 0u;
        dO[ni][1] = 0u;
      }
      const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(&smem.p_f16[qi][0][0]);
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
          sa_ldmatrix_x2_trans(b0, b1, &smem.kv.s_kv_a[v_row][c8 ^ v_swz_mask]);
          sa_mma_m16n8k16_f16_acc(dO[ni][0], dO[ni][1], pa0, pa1, pa2, pa3, b0, b1);
        }
      }
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dO[ni][0]));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dO[ni][1]));
        o_acc[ni][0] += f01.x;
        o_acc[ni][1] += f01.y;
        o_acc[ni][2] += f23.x;
        o_acc[ni][3] += f23.y;
      }
    }
    __syncthreads();
  };

  int64_t min_k_start = (smem.s_q_pos[0] - 127 > wlo) ? (smem.s_q_pos[0] - 127) : wlo;
  int64_t max_q_pos = smem.s_q_pos[0];
  if (smem.s_q_active[1] != 0u) {
    const int64_t qp = smem.s_q_pos[1];
    const int64_t ks = (qp - 127 > wlo) ? (qp - 127) : wlo;
    if (ks < min_k_start) min_k_start = ks;
    if (qp > max_q_pos) max_q_pos = qp;
  }
  const int64_t span = (max_q_pos >= min_k_start) ? (max_q_pos - min_k_start + 1) : 0;

  if (span > 0 && span <= 192) {
    const int n_tiles = static_cast<int>((span + 31) >> 5);
    for (int wb = 0; wb < n_tiles; ++wb) {
      run_win_tile(min_k_start + static_cast<int64_t>(wb * 32), max_q_pos, -1);
    }
  } else if (span > 192) {
    for (int aq = 0; aq < 2; ++aq) {
      if (smem.s_q_active[aq] == 0u) continue;
      const int64_t qp = smem.s_q_pos[aq];
      const int64_t ks = (qp - 127 > wlo) ? (qp - 127) : wlo;
      if (qp < ks) continue;
      const int n_tiles = static_cast<int>((qp - ks + 1 + 31) >> 5);
      for (int wb = 0; wb < n_tiles; ++wb) {
        run_win_tile(ks + static_cast<int64_t>(wb * 32), qp, aq);
      }
    }
  }

  // Ensure both queries finished reading kv.s_kv_a before Phase B overlays kv.s_kv_b!
  __syncthreads();

  // Phase B: Per-query independent software-pipelined BN=32 FP4 KV with bar.sync (qi+1), 256!
  if (q_active && n_idx > 0 && COMP_CODES != nullptr && COMP_SCALES != nullptr && IDX != nullptr) {
    const int bar_id = qi + 1;
    const int r = r0 + qi;
    const int64_t* idx_row = IDX + static_cast<int64_t>(r) * n_idx;
    const int n_cblk = (n_idx + 31) >> 5;
    const int c_row_base = ltid >> 5;  // 0..7
    const int c_g = ltid & 31;         // 0..31

    auto load_cidx_slot = [&](int cb, int slot) {
      if (ltid < 32) {
        const int ci = cb * 32 + ltid;
        const int64_t cidx = (ci < n_idx) ? __ldg(idx_row + ci) : -1;
        smem.s_cidx[qi][slot][ltid] = static_cast<int32_t>(cidx);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, (cidx >= 0) ? 1 : 0);
        if (ltid == 0) {
          smem.s_kvalid_mask[qi][slot] = mask;
          smem.s_any_valid[qi][slot] = (mask != 0u) ? 1 : 0;
        }
      }
    };

    load_cidx_slot(0, 0);
    sa_bar_sync_256(bar_id);

    uint2 raw8_cur[4];
    uint8_t sc_lo_cur[4], sc_hi_cur[4];
    bool valid_cur[4];
    if (smem.s_any_valid[qi][0] != 0) {
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int j = rr * 8 + c_row_base;
        const int64_t cidx = smem.s_cidx[qi][0][j];
        valid_cur[rr] = (cidx >= 0);
        if (cidx >= 0) {
          raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
              COMP_CODES + cidx * 256 + static_cast<int64_t>(c_g) * 8));
          sc_lo_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
          sc_hi_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
        }
      }
    }

    for (int cb = 0; cb < n_cblk; ++cb) {
      const int cur = cb & 1;
      const int nxt = cur ^ 1;
      const bool has_next = (cb + 1 < n_cblk);
      if (has_next) load_cidx_slot(cb + 1, nxt);

      if (smem.s_any_valid[qi][cur] == 0) {
        sa_bar_sync_256(bar_id);
        if (has_next && smem.s_any_valid[qi][nxt] != 0) {
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            const int j = rr * 8 + c_row_base;
            const int64_t cidx = smem.s_cidx[qi][nxt][j];
            valid_cur[rr] = (cidx >= 0);
            if (cidx >= 0) {
              raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
                  COMP_CODES + cidx * 256 + static_cast<int64_t>(c_g) * 8));
              sc_lo_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
              sc_hi_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
            }
          }
        }
        continue;
      }

#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int j = rr * 8 + c_row_base;
        if (valid_cur[rr]) {
          const __half2 sc_lo_h2 = sa_e4m3_to_h2(sc_lo_cur[rr]);
          const __half2 sc_hi_h2 = sa_e4m3_to_h2(sc_hi_cur[rr]);
          const uint32_t w0 = raw8_cur[rr].x;
          const uint32_t w1 = raw8_cur[rr].y;
          const uint32_t w0_lo = (w0 & 0x000F000Fu) | ((w0 >> 4) & 0x00F000F0u);
          const uint32_t w1_lo = (w1 & 0x000F000Fu) | ((w1 >> 4) & 0x00F000F0u);
          const uint32_t w0_hi = ((w0 >> 4) & 0x000F000Fu) | ((w0 >> 8) & 0x00F000F0u);
          const uint32_t w1_hi = ((w1 >> 4) & 0x000F000Fu) | ((w1 >> 8) & 0x00F000F0u);

          const uint4 v_lo = make_uint4(
              sa_e2m1_pair_to_f16x2_u32(w0_lo, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w0_lo >> 16, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_lo, sc_lo_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_lo >> 16, sc_lo_h2));
          const uint4 v_hi = make_uint4(
              sa_e2m1_pair_to_f16x2_u32(w0_hi, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w0_hi >> 16, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_hi, sc_hi_h2),
              sa_e2m1_pair_to_f16x2_u32(w1_hi >> 16, sc_hi_h2));

          smem.kv.s_kv_b[qi][j][c_g ^ (j & 7)] = v_lo;
          smem.kv.s_kv_b[qi][j][(32 + c_g) ^ (j & 7)] = v_hi;
        } else {
          smem.kv.s_kv_b[qi][j][c_g ^ (j & 7)] = make_uint4(0u, 0u, 0u, 0u);
          smem.kv.s_kv_b[qi][j][(32 + c_g) ^ (j & 7)] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      sa_bar_sync_256(bar_id);

      if (has_next && smem.s_any_valid[qi][nxt] != 0) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const int j = rr * 8 + c_row_base;
          const int64_t cidx = smem.s_cidx[qi][nxt][j];
          valid_cur[rr] = (cidx >= 0);
          if (cidx >= 0) {
            raw8_cur[rr] = __ldg(reinterpret_cast<const uint2*>(
                COMP_CODES + cidx * 256 + static_cast<int64_t>(c_g) * 8));
            sc_lo_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + (c_g >> 1));
            sc_hi_cur[rr] = __ldg(COMP_SCALES + cidx * 32 + 16 + (c_g >> 1));
          }
        }
      }

      uint32_t s_acc[4][2];
#pragma unroll
      for (int ki = 0; ki < 4; ++ki) {
        s_acc[ki][0] = 0u;
        s_acc[ki][1] = 0u;
      }
#pragma unroll
      for (int ki = 0; ki < 4; ++ki) {
        const int r_ld = ki * 8 + (lane & 7);
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
          const int c_ld = wid * 8 + k16 * 2 + ((lane >> 3) & 1);
          uint32_t b0, b1;
          sa_ldmatrix_x2(b0, b1, &smem.kv.s_kv_b[qi][r_ld][c_ld ^ (r_ld & 7)]);
          sa_mma_m16n8k16_f16_acc(s_acc[ki][0], s_acc[ki][1], q_frag[k16][0], q_frag[k16][1],
                                  q_frag[k16][2], q_frag[k16][3], b0, b1);
        }
      }
#pragma unroll
      for (int ki = 0; ki < 4; ++ki) {
        const int pair = ki * 4 + t4;
        smem.s_part_h2[qi][wid][gid][sa_spart_h2_swz(gid, pair)] = s_acc[ki][0];
        smem.s_part_h2[qi][wid][gid + 8][sa_spart_h2_swz(gid + 8, pair)] = s_acc[ki][1];
      }
      sa_bar_sync_256(bar_id);

      const bool k_valid = ((smem.s_kvalid_mask[qi][cur] >> lane) & 1u) != 0u;
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int h = wid * 2 + hi;
        float sc = ninf;
        if (k_valid) {
          const int p_swz = sa_spart_h2_swz(h, r_pair);
          const uint32_t u0 = smem.s_part_h2[qi][0][h][p_swz];
          const uint32_t u1 = smem.s_part_h2[qi][1][h][p_swz];
          const uint32_t u2 = smem.s_part_h2[qi][2][h][p_swz];
          const uint32_t u3 = smem.s_part_h2[qi][3][h][p_swz];
          const uint32_t u4 = smem.s_part_h2[qi][4][h][p_swz];
          const uint32_t u5 = smem.s_part_h2[qi][5][h][p_swz];
          const uint32_t u6 = smem.s_part_h2[qi][6][h][p_swz];
          const uint32_t u7 = smem.s_part_h2[qi][7][h][p_swz];
          const __half2 h01 = __hadd2(*reinterpret_cast<const __half2*>(&u0),
                                      *reinterpret_cast<const __half2*>(&u1));
          const __half2 h23 = __hadd2(*reinterpret_cast<const __half2*>(&u2),
                                      *reinterpret_cast<const __half2*>(&u3));
          const __half2 h45 = __hadd2(*reinterpret_cast<const __half2*>(&u4),
                                      *reinterpret_cast<const __half2*>(&u5));
          const __half2 h67 = __hadd2(*reinterpret_cast<const __half2*>(&u6),
                                      *reinterpret_cast<const __half2*>(&u7));
          const __half2 h03 = __hadd2(h01, h23);
          const __half2 h47 = __hadd2(h45, h67);
          const float2 f03 = __half22float2(h03);
          const float2 f47 = __half22float2(h47);
          const float sum = r_hi ? (f03.y + f47.y) : (f03.x + f47.x);
          sc = sum * scale_log2e_x8;
        }
        float row_max = sc;
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 16));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 8));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 4));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 1));

        const float m_old = smem.m[qi][h];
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
          smem.alpha[qi][h] = alpha;
          smem.m[qi][h] = m_new;
          smem.l[qi][h] = smem.l[qi][h] * alpha + p_sum;
        }
        smem.p_f16[qi][h][lane] = __float2half_rn(p);
      }
      sa_bar_sync_256(bar_id);

      const float a0 = smem.alpha[qi][gid];
      const float a1 = smem.alpha[qi][gid + 8];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] *= a0;
        o_acc[ni][1] *= a0;
        o_acc[ni][2] *= a1;
        o_acc[ni][3] *= a1;
      }
      uint32_t dO[8][2];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        dO[ni][0] = 0u;
        dO[ni][1] = 0u;
      }
      const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(&smem.p_f16[qi][0][0]);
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
          sa_ldmatrix_x2_trans(b0, b1, &smem.kv.s_kv_b[qi][v_row][c8 ^ v_swz_mask]);
          sa_mma_m16n8k16_f16_acc(dO[ni][0], dO[ni][1], pa0, pa1, pa2, pa3, b0, b1);
        }
      }
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dO[ni][0]));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&dO[ni][1]));
        o_acc[ni][0] += f01.x;
        o_acc[ni][1] += f01.y;
        o_acc[ni][2] += f23.x;
        o_acc[ni][3] += f23.y;
      }
      sa_bar_sync_256(bar_id);
    }
  }

  if (q_active) {
    const int r = r0 + qi;
    const float inv_l0 = (smem.l[qi][gid] > 0.0f) ? (1.0f / smem.l[qi][gid]) : 0.0f;
    const float inv_l1 = (smem.l[qi][gid + 8] > 0.0f) ? (1.0f / smem.l[qi][gid + 8]) : 0.0f;
    const bool do_inv_rope = (wid == 7) && (COS != nullptr) && (SIN != nullptr);

    if (OUT_Q4_u32 != nullptr && OUT_SF != nullptr) {
      const int g0 = (out_groups == 2) ? 0 : (gid >> 2);
      const int g1 = (out_groups == 2) ? 1 : ((gid + 8) >> 2);
      const int lh = (out_groups == 2) ? gid : (gid & 3);
      const int kb_pad4 = (out_groups == 2) ? 256 : 128;
      const size_t q4_row_u32 = static_cast<size_t>(kb_pad4) * 2ull;
      const size_t q4_group_u32 = static_cast<size_t>(out_nv_rows) * q4_row_u32;
      const size_t sf_group_bytes =
          (static_cast<size_t>(out_nv_rows + 127) & ~127ull) * static_cast<size_t>(kb_pad4);
      uint32_t sf4_0 = 0u;
      uint32_t sf4_1 = 0u;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int ni0 = p * 2;
        const int ni1 = ni0 + 1;
        float v0a = o_acc[ni0][0] * inv_l0;
        float v1a = o_acc[ni0][1] * inv_l0;
        float v2a = o_acc[ni0][2] * inv_l1;
        float v3a = o_acc[ni0][3] * inv_l1;
        float v0b = o_acc[ni1][0] * inv_l0;
        float v1b = o_acc[ni1][1] * inv_l0;
        float v2b = o_acc[ni1][2] * inv_l1;
        float v3b = o_acc[ni1][3] * inv_l1;
        if (do_inv_rope) {
          const int64_t ta = my_q_pos * 32 + static_cast<int64_t>(ni0 * 4 + t4);
          const float ca = __ldg(COS + ta);
          const float sa = -__ldg(SIN + ta);
          const float r0a = fmaf(v0a, ca, -v1a * sa);
          const float r1a = fmaf(v1a, ca, v0a * sa);
          const float r2a = fmaf(v2a, ca, -v3a * sa);
          const float r3a = fmaf(v3a, ca, v2a * sa);
          v0a = r0a; v1a = r1a; v2a = r2a; v3a = r3a;

          const int64_t tb = ta + 4;
          const float cb = __ldg(COS + tb);
          const float sb = -__ldg(SIN + tb);
          const float r0b = fmaf(v0b, cb, -v1b * sb);
          const float r1b = fmaf(v1b, cb, v0b * sb);
          const float r2b = fmaf(v2b, cb, -v3b * sb);
          const float r3b = fmaf(v3b, cb, v2b * sb);
          v0b = r0b; v1b = r1b; v2b = r2b; v3b = r3b;
        }
        uint32_t w_lo0, w_hi0, w_lo1, w_hi1;
        uint8_t sc0, sc1;
        sa_quant16_quad_nvfp4(v0a, v1a, v0b, v1b, lane, w_lo0, w_hi0, sc0);
        sa_quant16_quad_nvfp4(v2a, v3a, v2b, v3b, lane, w_lo1, w_hi1, sc1);
        if (t4 == 0) {
          const int kb = lh * 32 + wid * 4 + p;
          *reinterpret_cast<uint2*>(OUT_Q4_u32 + static_cast<size_t>(g0) * q4_group_u32 +
                                    static_cast<size_t>(r) * q4_row_u32 + kb * 2) =
              make_uint2(w_lo0, w_hi0);
          *reinterpret_cast<uint2*>(OUT_Q4_u32 + static_cast<size_t>(g1) * q4_group_u32 +
                                    static_cast<size_t>(r) * q4_row_u32 + kb * 2) =
              make_uint2(w_lo1, w_hi1);
          sf4_0 |= (static_cast<uint32_t>(sc0) << (p * 8));
          sf4_1 |= (static_cast<uint32_t>(sc1) << (p * 8));
        }
      }
      if (t4 == 0) {
        const int kb_base = lh * 32 + wid * 4;
        const size_t sf_off = sa_nvfp4_sf_offset(r, kb_base, kb_pad4);
        *reinterpret_cast<uint32_t*>(OUT_SF + static_cast<size_t>(g0) * sf_group_bytes + sf_off) =
            sf4_0;
        *reinterpret_cast<uint32_t*>(OUT_SF + static_cast<size_t>(g1) * sf_group_bytes + sf_off) =
            sf4_1;
      }
    } else {
      __nv_bfloat16* out_row =
          OUT + static_cast<int64_t>(r) * static_cast<int64_t>(out_h_stride) * 512;
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        float v0 = o_acc[ni][0] * inv_l0;
        float v1 = o_acc[ni][1] * inv_l0;
        float v2 = o_acc[ni][2] * inv_l1;
        float v3 = o_acc[ni][3] * inv_l1;
        if (do_inv_rope) {
          const int64_t t = my_q_pos * 32 + static_cast<int64_t>(ni * 4 + t4);
          const float c = __ldg(COS + t);
          const float s = -__ldg(SIN + t);
          const float r0_v = fmaf(v0, c, -v1 * s);
          const float r1_v = fmaf(v1, c, v0 * s);
          const float r2_v = fmaf(v2, c, -v3 * s);
          const float r3_v = fmaf(v3, c, v2 * s);
          v0 = r0_v; v1 = r1_v; v2 = r2_v; v3 = r3_v;
        }
        const int d_col = wid * 64 + ni * 8 + 2 * t4;
        *reinterpret_cast<uint32_t*>(out_row + gid * 512 + d_col) = sa_pack_bf16x2(v0, v1);
        *reinterpret_cast<uint32_t*>(out_row + (gid + 8) * 512 + d_col) = sa_pack_bf16x2(v2, v3);
      }
    }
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
  const int row_groups = static_cast<int>((rows + 3) / 4);
  const int k_tiles_per_cta =
      (nt >= 128 && row_groups >= 16) ? 8 : ((nt >= 32 && row_groups >= 16) ? 4 : 1);
  const int gx = (nt + k_tiles_per_cta - 1) / k_tiles_per_cta;
  dim3 grid(static_cast<uint32_t>(gx), static_cast<uint32_t>(row_groups));
  if (keyed && has_tmax) {
    k_mxfp4_index_score_sm120<true, true><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(scratch_q4_u8),
        reinterpret_cast<const uint8_t*>(scratch_qs_u8),
        reinterpret_cast<const uint32_t*>(k_mxfp4_u8),
        reinterpret_cast<const uint32_t*>(k_scales_u8),
        reinterpret_cast<const __nv_bfloat16*>(wt_bf16),
        reinterpret_cast<const int64_t*>(vis_i64), reinterpret_cast<void*>(out_buf),
        reinterpret_cast<int64_t*>(tmax_i64), static_cast<int>(rows), static_cast<int>(n_keys), nt,
        k_tiles_per_cta);
  } else if (keyed) {
    k_mxfp4_index_score_sm120<true, false><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(scratch_q4_u8),
        reinterpret_cast<const uint8_t*>(scratch_qs_u8),
        reinterpret_cast<const uint32_t*>(k_mxfp4_u8),
        reinterpret_cast<const uint32_t*>(k_scales_u8),
        reinterpret_cast<const __nv_bfloat16*>(wt_bf16),
        reinterpret_cast<const int64_t*>(vis_i64), reinterpret_cast<void*>(out_buf), nullptr,
        static_cast<int>(rows), static_cast<int>(n_keys), nt, k_tiles_per_cta);
  } else {
    k_mxfp4_index_score_sm120<false, false><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(scratch_q4_u8),
        reinterpret_cast<const uint8_t*>(scratch_qs_u8),
        reinterpret_cast<const uint32_t*>(k_mxfp4_u8),
        reinterpret_cast<const uint32_t*>(k_scales_u8),
        reinterpret_cast<const __nv_bfloat16*>(wt_bf16),
        reinterpret_cast<const int64_t*>(vis_i64), reinterpret_cast<void*>(out_buf), nullptr,
        static_cast<int>(rows), static_cast<int>(n_keys), nt, k_tiles_per_cta);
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

__global__ void __launch_bounds__(256)
k_dsv41_inject_image_embeds(__nv_bfloat16* __restrict__ h,
                            const __nv_bfloat16* __restrict__ span_embeds, size_t dst_row0,
                            size_t span_rows, size_t hidden, size_t hc) {
  const size_t r = static_cast<size_t>(blockIdx.x);
  if (r >= span_rows) return;
  const __nv_bfloat16* src = span_embeds + r * hidden;
  __nv_bfloat16* dst_base = h + (dst_row0 + r) * hc * hidden;
  for (size_t d = threadIdx.x; d < hidden; d += 256) {
    const __nv_bfloat16 v = src[d];
    for (size_t s = 0; s < hc; ++s) {
      dst_base[s * hidden + d] = v;
    }
  }
}

__global__ void __launch_bounds__(256)
k_dsv41_prune_singleton_experts(int32_t* __restrict__ pick, float* __restrict__ wts,
                                int rows, int slots, int top_k, int n_experts,
                                float singleton_rel, int renorm) {
  __shared__ int32_t s_cnt[512];
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < n_experts; e += 256) s_cnt[e] = 0;
  __syncthreads();
  const int total = rows * top_k;
  for (int idx = tid; idx < total; idx += 256) {
    const int r = idx / top_k;
    const int k = idx % top_k;
    const int32_t e = pick[r * slots + k];
    if (e >= 0 && e < n_experts) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  if (tid < rows) {
    int32_t* rp = pick + tid * slots;
    float* rw = wts + tid * slots;
    float w_max = -1.0f;
    float w_second = -1.0f;
    int best_k = -1;
    int second_k = -1;
    float w_old = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      const int32_t e = rp[k];
      if (e >= 0 && e < n_experts) {
        const float w = rw[k];
        w_old += w;
        if (w > w_max) {
          w_second = w_max;
          second_k = best_k;
          w_max = w;
          best_k = k;
        } else if (w > w_second) {
          w_second = w;
          second_k = k;
        }
      }
    }
    if (best_k >= 0 && w_max > 0.0f) {
      const float cut = singleton_rel * w_max;
      float w_new = 0.0f;
      int dropped = 0;
      for (int k = 0; k < top_k; ++k) {
        const int32_t e = rp[k];
        if (e < 0 || e >= n_experts) continue;
        const float w = rw[k];
        // Always preserve top-2 experts per row (min_k >= 2) to prevent 1-expert collapse.
        if (k != best_k && k != second_k && s_cnt[e] == 1 && w < cut) {
          rp[k] = -1;
          rw[k] = 0.0f;
          ++dropped;
        } else {
          w_new += w;
        }
      }
      if (dropped > 0 && renorm != 0 && w_new > 1e-12f && w_old > 0.0f) {
        const float scale = w_old / w_new;
        for (int k = 0; k < top_k; ++k) {
          if (rp[k] >= 0 && rp[k] < n_experts) rw[k] *= scale;
        }
      }
    }
  }
}

int launch_dsv41_route_topk_oea(uint64_t logits_f32, uint64_t bias_f32, uint64_t pick_i32,
                                uint64_t wts_f32, size_t rows, size_t n_experts, size_t top_k,
                                size_t slots, int32_t shared_id, float routed_scaling,
                                int oea_min_k, float oea_thresh, bool oea_renorm, Stream stream,
                                uint64_t bias_vl_f32, uint64_t image_mask_u8, float rel_thresh) {
  if (rows == 0 || n_experts == 0 || n_experts > 512 || top_k == 0 || top_k > 16 || top_k > slots)
    return 0;
  k_dsv41_route_topk_oea<<<static_cast<uint32_t>(rows), 128, 0, stream>>>(
      reinterpret_cast<const float*>(logits_f32), reinterpret_cast<const float*>(bias_f32),
      reinterpret_cast<const float*>(bias_vl_f32), reinterpret_cast<const uint8_t*>(image_mask_u8),
      reinterpret_cast<int32_t*>(pick_i32), reinterpret_cast<float*>(wts_f32),
      static_cast<int>(rows), static_cast<int>(n_experts), static_cast<int>(top_k),
      static_cast<int>(slots), shared_id, routed_scaling, oea_min_k, oea_thresh,
      oea_renorm ? 1 : 0, rel_thresh);
  return static_cast<int>(cudaGetLastError());
}

int launch_dsv41_prune_singleton_experts(uint64_t pick_i32, uint64_t wts_f32, size_t rows,
                                         size_t slots, size_t top_k, size_t n_experts,
                                         float singleton_rel, bool renorm, Stream stream) {
  if (rows < 2 || rows > 256 || n_experts == 0 || n_experts > 512 || top_k < 2 || top_k > 16 ||
      top_k > slots || singleton_rel <= 0.0f) {
    return 0;
  }
  k_dsv41_prune_singleton_experts<<<1, 256, 0, stream>>>(
      reinterpret_cast<int32_t*>(pick_i32), reinterpret_cast<float*>(wts_f32),
      static_cast<int>(rows), static_cast<int>(slots), static_cast<int>(top_k),
      static_cast<int>(n_experts), singleton_rel, renorm ? 1 : 0);
  return static_cast<int>(cudaGetLastError());
}

template <int kMaxK>
__global__ void __launch_bounds__(256)
k_dsv41_batch_oea_select_t(int32_t* __restrict__ pick, float* __restrict__ wts,
                           int rows, int slots, int top_k, int n_experts,
                           int min_k, float free_rel, float shared_rel, float sing_keep_rel,
                           int renorm) {
  __shared__ int32_t s_top1[512];
  __shared__ int32_t s_all[512];
  __shared__ int32_t s_active[512];
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < n_experts; e += 256) {
    s_top1[e] = 0;
    s_all[e] = 0;
    s_active[e] = 0;
  }
  __syncthreads();

  int32_t my_e[kMaxK];
  float my_w[kMaxK];
  uint32_t keep_mask = 0u;
  int best_k = -1;
  float w_max = -1.0f;
  float w_old = 0.0f;

  // Pass 1: Load row picks, find top-1 (by weight), and populate s_top1 & s_all counts.
  if (tid < rows) {
    const int32_t* rp = pick + tid * slots;
    const float* rw = wts + tid * slots;
#pragma unroll
    for (int k = 0; k < kMaxK; ++k) {
      if (k < top_k) {
        const int32_t e = rp[k];
        const float w = (e >= 0 && e < n_experts) ? rw[k] : 0.0f;
        my_e[k] = e;
        my_w[k] = w;
        if (e >= 0 && e < n_experts) {
          w_old += w;
          atomicAdd(&s_all[e], 1);
          if (w > w_max) {
            w_max = w;
            best_k = k;
          }
        }
      } else {
        my_e[k] = -1;
        my_w[k] = 0.0f;
      }
    }
    if (best_k >= 0) {
      keep_mask |= (1u << best_k);
      int32_t be = -1;
#pragma unroll
      for (int k = 0; k < kMaxK; ++k) {
        if (k == best_k) be = my_e[k];
      }
      if (be >= 0 && be < n_experts) {
        atomicAdd(&s_top1[be], 1);
        atomicAdd(&s_active[be], 1);
      }
    }
  }
  __syncthreads();

  // Pass 2: Piggyback on s_top1 experts for FREE, then promote shared (s_all >= 2) experts before
  // paying for singletons, guaranteeing >= min_k active experts per row.
  if (tid < rows && best_k >= 0 && w_max > 0.0f) {
    int kept = 1;
    const float free_cut = free_rel * w_max;
    const float shared_cut = shared_rel * w_max;
    const float sing_cut = sing_keep_rel * w_max;

#pragma unroll
    for (int k = 0; k < kMaxK; ++k) {
      if (k < top_k && ((keep_mask & (1u << k)) == 0u)) {
        const int32_t e = my_e[k];
        if (e >= 0 && e < n_experts && s_top1[e] > 0 && my_w[k] >= free_cut) {
          keep_mask |= (1u << k);
          ++kept;
        }
      }
    }

    while (kept < min_k) {
      int pick_k = -1;
      int32_t pick_e = -1;
      float pick_w = -1.0f;
#pragma unroll
      for (int k = 0; k < kMaxK; ++k) {
        if (k < top_k && ((keep_mask & (1u << k)) == 0u)) {
          const int32_t e = my_e[k];
          if (e >= 0 && e < n_experts && s_all[e] >= 2 && my_w[k] >= shared_cut && my_w[k] > pick_w) {
            pick_w = my_w[k];
            pick_k = k;
            pick_e = e;
          }
        }
      }
      if (pick_k < 0) {
#pragma unroll
        for (int k = 0; k < kMaxK; ++k) {
          if (k < top_k && ((keep_mask & (1u << k)) == 0u)) {
            const int32_t e = my_e[k];
            if (e >= 0 && e < n_experts && my_w[k] > pick_w) {
              pick_w = my_w[k];
              pick_k = k;
              pick_e = e;
            }
          }
        }
      }
      if (pick_k < 0) break;
      keep_mask |= (1u << pick_k);
      ++kept;
      if (pick_e >= 0 && pick_e < n_experts) atomicAdd(&s_active[pick_e], 1);
    }

    if (sing_keep_rel > 0.0f && sing_keep_rel < 1.0f) {
#pragma unroll
      for (int k = 0; k < kMaxK; ++k) {
        if (k < top_k && ((keep_mask & (1u << k)) == 0u)) {
          const int32_t e = my_e[k];
          if (e >= 0 && e < n_experts && my_w[k] >= sing_cut) {
            keep_mask |= (1u << k);
            ++kept;
            atomicAdd(&s_active[e], 1);
          }
        }
      }
    }
  }
  __syncthreads();

  // Pass 3: Second-pass FREE piggyback on any expert promoted in Pass 2, then write & renorm.
  if (tid < rows && best_k >= 0 && w_max > 0.0f) {
    const float free_cut = free_rel * w_max;
    float w_new = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxK; ++k) {
      if (k < top_k) {
        const int32_t e = my_e[k];
        if (((keep_mask & (1u << k)) == 0u) && e >= 0 && e < n_experts && s_active[e] > 0 &&
            my_w[k] >= free_cut) {
          keep_mask |= (1u << k);
        }
        if ((keep_mask & (1u << k)) != 0u) w_new += my_w[k];
      }
    }
    const float scale = (renorm != 0 && w_new > 1e-12f && w_old > 0.0f) ? (w_old / w_new) : 1.0f;
    int32_t* rp = pick + tid * slots;
    float* rw = wts + tid * slots;
#pragma unroll
    for (int k = 0; k < kMaxK; ++k) {
      if (k < top_k) {
        if ((keep_mask & (1u << k)) != 0u) {
          rw[k] = my_w[k] * scale;
        } else {
          rp[k] = -1;
          rw[k] = 0.0f;
        }
      }
    }
  }
}

int launch_dsv41_batch_oea_select(uint64_t pick_i32, uint64_t wts_f32, size_t rows, size_t slots,
                                  size_t top_k, size_t n_experts, int min_k, float free_rel,
                                  float shared_rel, float sing_keep_rel, bool renorm,
                                  Stream stream) {
  if (rows < 2 || rows > 256 || n_experts == 0 || n_experts > 512 || top_k < 2 || top_k > 16 ||
      top_k > slots) {
    return 0;
  }
  const int eff_min_k =
      (min_k < 1) ? 1 : ((min_k > static_cast<int>(top_k)) ? static_cast<int>(top_k) : min_k);
  if (top_k <= 6) {
    k_dsv41_batch_oea_select_t<6><<<1, 256, 0, stream>>>(
        reinterpret_cast<int32_t*>(pick_i32), reinterpret_cast<float*>(wts_f32),
        static_cast<int>(rows), static_cast<int>(slots), static_cast<int>(top_k),
        static_cast<int>(n_experts), eff_min_k, free_rel, shared_rel, sing_keep_rel,
        renorm ? 1 : 0);
  } else {
    k_dsv41_batch_oea_select_t<16><<<1, 256, 0, stream>>>(
        reinterpret_cast<int32_t*>(pick_i32), reinterpret_cast<float*>(wts_f32),
        static_cast<int>(rows), static_cast<int>(slots), static_cast<int>(top_k),
        static_cast<int>(n_experts), eff_min_k, free_rel, shared_rel, sing_keep_rel,
        renorm ? 1 : 0);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_dsv41_inject_image_embeds(uint64_t h_bf16, uint64_t span_embeds_bf16, size_t dst_row0,
                                     size_t span_rows, size_t hidden, size_t hc, Stream stream) {
  if (span_rows == 0 || hidden == 0 || hc == 0) return 0;
  k_dsv41_inject_image_embeds<<<static_cast<uint32_t>(span_rows), 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(h_bf16),
      reinterpret_cast<const __nv_bfloat16*>(span_embeds_bf16), dst_row0, span_rows, hidden, hc);
  return static_cast<int>(cudaGetLastError());
}

int launch_convert_bf16_to_f16(uint64_t src_bf16, uint64_t dst_f16, size_t n_elems, Stream stream) {
  if (n_elems == 0) return 0;
  const size_t n_u4 = n_elems >> 3;
  if (n_u4 == 0) return 0;
  const uint32_t grid = static_cast<uint32_t>((n_u4 + 255) / 256);
  k_convert_bf16_to_f16_vec<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(src_bf16), reinterpret_cast<uint4*>(dst_f16), n_u4);
  return static_cast<int>(cudaGetLastError());
}

int launch_dsv41_sparse_attn_prefill_sm120(
    uint64_t q_bf16, uint64_t wsrc_bf16, uint64_t wlo_i64, uint64_t comp_codes_u8,
    uint64_t comp_scales_u8, uint64_t idx_i64, uint64_t pos_i64, uint64_t sink_f32,
    uint64_t cos_f32, uint64_t sin_f32, uint64_t out_bf16, float scale, size_t rows,
    size_t h_stride, size_t wsrc_rows, size_t n_idx, Stream stream, bool fuse_q_rope,
    uint64_t out_nvfp4_q4, uint64_t out_nvfp4_sf, uint64_t wsrc_f16, size_t out_h_stride,
    size_t out_groups, size_t out_nv_rows) {
  if (rows == 0) return 0;
  const size_t eff_out_h_stride = (out_h_stride > 0) ? out_h_stride : h_stride;
  const int eff_out_groups = (out_groups == 4) ? 4 : 2;
  const int eff_out_nv_rows = static_cast<int>((out_nv_rows >= rows) ? out_nv_rows : rows);
  const bool want_fused_out = (out_nvfp4_q4 != 0 && out_nvfp4_sf != 0);
  if (n_idx == 0 && rows >= 4 && dsv41_sa_win_mq4_enabled()) {
    const uint32_t grid = static_cast<uint32_t>((rows + 3) / 4);
    if (wsrc_f16 != 0) {
      k_dsv41_sparse_attn_prefill_win_mq4_f16acc_sm120<<<grid, 512, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(q_bf16), reinterpret_cast<const uint4*>(wsrc_f16),
          reinterpret_cast<const int64_t*>(wlo_i64), reinterpret_cast<const int64_t*>(pos_i64),
          reinterpret_cast<const float*>(sink_f32), reinterpret_cast<const float*>(cos_f32),
          reinterpret_cast<const float*>(sin_f32), reinterpret_cast<__nv_bfloat16*>(out_bf16),
          want_fused_out ? reinterpret_cast<uint32_t*>(out_nvfp4_q4) : nullptr,
          want_fused_out ? reinterpret_cast<uint8_t*>(out_nvfp4_sf) : nullptr, scale,
          static_cast<int>(rows), static_cast<int>(h_stride), static_cast<int>(eff_out_h_stride),
          static_cast<int>(wsrc_rows), fuse_q_rope ? 1 : 0, eff_out_groups, eff_out_nv_rows);
      return static_cast<int>(cudaGetLastError());
    }
    if (!fuse_q_rope && !want_fused_out && eff_out_h_stride == h_stride) {
      k_dsv41_sparse_attn_prefill_win_mq4_sm120<<<grid, 512, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(q_bf16), reinterpret_cast<const uint4*>(wsrc_bf16),
          reinterpret_cast<const int64_t*>(wlo_i64), reinterpret_cast<const int64_t*>(pos_i64),
          reinterpret_cast<const float*>(sink_f32), reinterpret_cast<const float*>(cos_f32),
          reinterpret_cast<const float*>(sin_f32), reinterpret_cast<__nv_bfloat16*>(out_bf16), scale,
          static_cast<int>(rows), static_cast<int>(h_stride), static_cast<int>(wsrc_rows));
      return static_cast<int>(cudaGetLastError());
    }
  }
  static const bool sa_mq2_on = []() {
    const char* e = std::getenv("BLACKFOLD_DSV41_SA_MQ2");
    return e != nullptr && e[0] == '1';
  }();
  if (sa_mq2_on && rows >= 2 && n_idx > 0) {
    static int configured_dev_mq2[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
    if (dev >= 64 || configured_dev_mq2[dev] == 0) {
      const cudaError_t attr_rc = cudaFuncSetAttribute(
          k_dsv41_sparse_attn_prefill_mq2_f16acc_sm120,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(SparseAttnMq2F16Smem)));
      if (attr_rc != cudaSuccess) return static_cast<int>(attr_rc);
      if (dev < 64) configured_dev_mq2[dev] = 1;
    }
    const uint32_t grid = static_cast<uint32_t>((rows + 1) / 2);
    k_dsv41_sparse_attn_prefill_mq2_f16acc_sm120<<<grid, 512, sizeof(SparseAttnMq2F16Smem),
                                                   stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16), reinterpret_cast<const uint4*>(wsrc_bf16),
        (wsrc_f16 != 0) ? reinterpret_cast<const uint4*>(wsrc_f16) : nullptr,
        reinterpret_cast<const int64_t*>(wlo_i64), reinterpret_cast<const uint8_t*>(comp_codes_u8),
        reinterpret_cast<const uint8_t*>(comp_scales_u8), reinterpret_cast<const int64_t*>(idx_i64),
        reinterpret_cast<const int64_t*>(pos_i64), reinterpret_cast<const float*>(sink_f32),
        reinterpret_cast<const float*>(cos_f32), reinterpret_cast<const float*>(sin_f32),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        want_fused_out ? reinterpret_cast<uint32_t*>(out_nvfp4_q4) : nullptr,
        want_fused_out ? reinterpret_cast<uint8_t*>(out_nvfp4_sf) : nullptr, scale,
        static_cast<int>(rows), static_cast<int>(h_stride), static_cast<int>(eff_out_h_stride),
        static_cast<int>(wsrc_rows), static_cast<int>(n_idx), fuse_q_rope ? 1 : 0, eff_out_groups,
        eff_out_nv_rows);
    return static_cast<int>(cudaGetLastError());
  }
  static const bool sa_mq4_on = []() {
    const char* e = std::getenv("BLACKFOLD_DSV41_SA_MQ4");
    return e != nullptr && e[0] == '1';
  }();
  if (sa_mq4_on && !fuse_q_rope && !want_fused_out && eff_out_h_stride == h_stride && rows >= 4 &&
      n_idx > 0 && n_idx <= 512) {
    static int configured_dev_mq4[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
    if (dev >= 64 || configured_dev_mq4[dev] == 0) {
      const cudaError_t attr_rc = cudaFuncSetAttribute(
          k_dsv41_sparse_attn_prefill_mq4_f16acc_sm120, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(SparseAttnMq4F16Smem)));
      if (attr_rc != cudaSuccess) return static_cast<int>(attr_rc);
      if (dev < 64) configured_dev_mq4[dev] = 1;
    }
    const uint32_t grid = static_cast<uint32_t>((rows + 3) / 4);
    k_dsv41_sparse_attn_prefill_mq4_f16acc_sm120<<<grid, 512, sizeof(SparseAttnMq4F16Smem),
                                                   stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16), reinterpret_cast<const uint4*>(wsrc_bf16),
        reinterpret_cast<const int64_t*>(wlo_i64), reinterpret_cast<const uint8_t*>(comp_codes_u8),
        reinterpret_cast<const uint8_t*>(comp_scales_u8), reinterpret_cast<const int64_t*>(idx_i64),
        reinterpret_cast<const int64_t*>(pos_i64), reinterpret_cast<const float*>(sink_f32),
        reinterpret_cast<const float*>(cos_f32), reinterpret_cast<const float*>(sin_f32),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), scale, static_cast<int>(rows),
        static_cast<int>(h_stride), static_cast<int>(wsrc_rows), static_cast<int>(n_idx));
    return static_cast<int>(cudaGetLastError());
  }
  static const bool sa_f16_acc = []() {
    const char* e = std::getenv("BLACKFOLD_DSV41_SA_F16_ACC");
    return !e || (e[0] != '0' && e[0] != 'f' && e[0] != 'F');
  }();
  if (sa_f16_acc || fuse_q_rope || want_fused_out || eff_out_h_stride != h_stride) {
    static int configured_dev_f16[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
    if (dev >= 64 || configured_dev_f16[dev] == 0) {
      const cudaError_t attr_rc = cudaFuncSetAttribute(
          k_dsv41_sparse_attn_prefill_f16acc_sm120, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(SparseAttnPrefillSmemF16)));
      if (attr_rc != cudaSuccess) return static_cast<int>(attr_rc);
      if (dev < 64) configured_dev_f16[dev] = 1;
    }
    k_dsv41_sparse_attn_prefill_f16acc_sm120<<<static_cast<uint32_t>(rows), 256,
                                               sizeof(SparseAttnPrefillSmemF16), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16), reinterpret_cast<const uint4*>(wsrc_bf16),
        (wsrc_f16 != 0) ? reinterpret_cast<const uint4*>(wsrc_f16) : nullptr,
        reinterpret_cast<const int64_t*>(wlo_i64), reinterpret_cast<const uint8_t*>(comp_codes_u8),
        reinterpret_cast<const uint8_t*>(comp_scales_u8), reinterpret_cast<const int64_t*>(idx_i64),
        reinterpret_cast<const int64_t*>(pos_i64), reinterpret_cast<const float*>(sink_f32),
        reinterpret_cast<const float*>(cos_f32), reinterpret_cast<const float*>(sin_f32),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        want_fused_out ? reinterpret_cast<uint32_t*>(out_nvfp4_q4) : nullptr,
        want_fused_out ? reinterpret_cast<uint8_t*>(out_nvfp4_sf) : nullptr, scale,
        static_cast<int>(rows), static_cast<int>(h_stride), static_cast<int>(eff_out_h_stride),
        static_cast<int>(wsrc_rows), static_cast<int>(n_idx), fuse_q_rope ? 1 : 0, eff_out_groups,
        eff_out_nv_rows);
    return static_cast<int>(cudaGetLastError());
  }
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

int init_dsv41_sparse_attn_decode_sm120() {
  static int configured_dev_dec[64] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
  if (dev < 64 && configured_dev_dec[dev] != 0) return 0;
  const cudaError_t attr_rc = cudaFuncSetAttribute(
      k_dsv41_sparse_attn_decode_f16acc_sm120, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(sizeof(SparseAttnPrefillSmemF16)));
  if (attr_rc != cudaSuccess) return static_cast<int>(attr_rc);
  if (dev < 64) configured_dev_dec[dev] = 1;
  return 0;
}

int launch_dsv41_sparse_attn_decode_sm120(
    uint64_t q_bf16, uint64_t ring_bf16, uint64_t wlo_i64, uint64_t wbase_i64,
    uint64_t comp_codes_u8, uint64_t comp_scales_u8, uint64_t cbase_i64, uint64_t idx_i64,
    uint64_t pos_i64, uint64_t sink_f32, uint64_t cos_f32, uint64_t sin_f32, uint64_t out_bf16,
    float scale, size_t rows, size_t h_stride, size_t ring_rows, size_t n_idx, Stream stream,
    uint64_t pm_f32, uint64_t pl_f32, uint64_t po_f32, size_t n_splits, bool fuse_q_rope) {
  if (rows == 0) return 0;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
      cap_st == cudaStreamCaptureStatusNone) {
    const int init_rc = init_dsv41_sparse_attn_decode_sm120();
    if (init_rc != 0) return init_rc;
  }
  const int eff_splits =
      (n_splits > 1 && pm_f32 != 0 && pl_f32 != 0 && po_f32 != 0)
          ? static_cast<int>((n_splits > 8) ? 8 : n_splits)
          : 1;
  dim3 grid(static_cast<uint32_t>(rows), static_cast<uint32_t>(eff_splits));
  k_dsv41_sparse_attn_decode_f16acc_sm120<<<grid, 256, sizeof(SparseAttnPrefillSmemF16),
                                            stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16), reinterpret_cast<const uint4*>(ring_bf16),
      reinterpret_cast<const int64_t*>(wlo_i64), reinterpret_cast<const int64_t*>(wbase_i64),
      reinterpret_cast<const uint8_t*>(comp_codes_u8),
      reinterpret_cast<const uint8_t*>(comp_scales_u8),
      reinterpret_cast<const int64_t*>(cbase_i64), reinterpret_cast<const int64_t*>(idx_i64),
      reinterpret_cast<const int64_t*>(pos_i64), reinterpret_cast<const float*>(sink_f32),
      reinterpret_cast<const float*>(cos_f32), reinterpret_cast<const float*>(sin_f32),
      reinterpret_cast<__nv_bfloat16*>(out_bf16),
      (eff_splits > 1) ? reinterpret_cast<float*>(pm_f32) : nullptr,
      (eff_splits > 1) ? reinterpret_cast<float*>(pl_f32) : nullptr,
      (eff_splits > 1) ? reinterpret_cast<float*>(po_f32) : nullptr, scale, static_cast<int>(rows),
      static_cast<int>(h_stride), static_cast<int>(ring_rows), static_cast<int>(n_idx),
      eff_splits, fuse_q_rope ? 1 : 0);
  if (eff_splits > 1) {
    dim3 mgrid(static_cast<uint32_t>(rows), 16u);
    k_dsv41_sparse_attn_decode_merge_rope_sm120<<<mgrid, 256, 0, stream>>>(
        reinterpret_cast<const float*>(pm_f32), reinterpret_cast<const float*>(pl_f32),
        reinterpret_cast<const float*>(po_f32), reinterpret_cast<const int64_t*>(pos_i64),
        reinterpret_cast<const float*>(cos_f32), reinterpret_cast<const float*>(sin_f32),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), static_cast<int>(rows),
        static_cast<int>(h_stride), eff_splits);
  }
  return static_cast<int>(cudaGetLastError());
}

namespace {

__global__ void k_pack_i64_to_u16(const int64_t* __restrict__ src, uint16_t* __restrict__ dst,
                                  uint64_t n) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const int64_t v = src[i];
    dst[i] = (v >= 0 && v < 65535) ? static_cast<uint16_t>(v) : static_cast<uint16_t>(0xFFFFu);
  }
}

__global__ void k_unpack_u16_to_i64(const uint16_t* __restrict__ src, int64_t* __restrict__ dst,
                                    uint64_t n) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const uint16_t v = src[i];
    dst[i] = (v == 0xFFFFu) ? static_cast<int64_t>(-1) : static_cast<int64_t>(v);
  }
}

__global__ void k_pack_i64_to_i32(const int64_t* __restrict__ src, int32_t* __restrict__ dst,
                                  uint64_t n) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    dst[i] = static_cast<int32_t>(src[i]);
  }
}

__global__ void k_unpack_i32_to_i64(const int32_t* __restrict__ src, int64_t* __restrict__ dst,
                                    uint64_t n) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    dst[i] = static_cast<int64_t>(src[i]);
  }
}

}  // namespace

int launch_pack_i64_to_u16(uint64_t src_i64, uint64_t dst_u16, size_t n, Stream stream) {
  if (n == 0) return 0;
  k_pack_i64_to_u16<<<blk_cap(n, 256), 256, 0, stream>>>(
      reinterpret_cast<const int64_t*>(src_i64), reinterpret_cast<uint16_t*>(dst_u16),
      static_cast<uint64_t>(n));
  return static_cast<int>(cudaGetLastError());
}

int launch_unpack_u16_to_i64(uint64_t src_u16, uint64_t dst_i64, size_t n, Stream stream) {
  if (n == 0) return 0;
  k_unpack_u16_to_i64<<<blk_cap(n, 256), 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(src_u16), reinterpret_cast<int64_t*>(dst_i64),
      static_cast<uint64_t>(n));
  return static_cast<int>(cudaGetLastError());
}

int launch_pack_i64_to_i32(uint64_t src_i64, uint64_t dst_i32, size_t n, Stream stream) {
  if (n == 0) return 0;
  k_pack_i64_to_i32<<<blk_cap(n, 256), 256, 0, stream>>>(
      reinterpret_cast<const int64_t*>(src_i64), reinterpret_cast<int32_t*>(dst_i32),
      static_cast<uint64_t>(n));
  return static_cast<int>(cudaGetLastError());
}

int launch_unpack_i32_to_i64(uint64_t src_i32, uint64_t dst_i64, size_t n, Stream stream) {
  if (n == 0) return 0;
  k_unpack_i32_to_i64<<<blk_cap(n, 256), 256, 0, stream>>>(
      reinterpret_cast<const int32_t*>(src_i32), reinterpret_cast<int64_t*>(dst_i64),
      static_cast<uint64_t>(n));
  return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Lossless B=1 2-Branch Speculative Tree Verification Kernels
// ============================================================================
namespace {

__global__ void k_mask_logit_dev_f32(float* __restrict__ logits, int64_t n_cols, int64_t rank,
                                     const int64_t* __restrict__ tok_ptr, float* __restrict__ saved,
                                     int restore) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int64_t tok = *tok_ptr;
  const int64_t lo = rank * n_cols;
  if (tok >= lo && tok < lo + n_cols) {
    const int64_t idx = tok - lo;
    if (restore == 0) {
      *saved = logits[idx];
      logits[idx] = -1e30f;
    } else {
      logits[idx] = *saved;
    }
  }
}

__device__ __forceinline__ int64_t dev_mod_pos(int64_t a, int64_t m) {
  const int64_t r = a % m;
  return (r < 0) ? (r + m) : r;
}

// Exact FP32 online-softmax 4-split sparse attention for k_alt (1..2) alt-branch rows (hd=512).
// Part grid: dim3(hl, k_alt, kTreeSplits=4) = 64 CTAs on GB10 for full SM saturation!
constexpr int kTreeAttnSplits = 4;

__global__ void __launch_bounds__(256)
k_dsv41_decode_tree_alt_attn_part(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ RING,
    const uint8_t* __restrict__ COMP_CODES, const uint8_t* __restrict__ COMP_SCALES,
    const int64_t* __restrict__ IDX, const int64_t* __restrict__ TREE_META,
    float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO,
    float scale, int hl, int h_stride, int window, int ring_rows, int n_idx, int ratio) {
  const int h = static_cast<int>(blockIdx.x);
  const int a = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  __shared__ float s_q[512];
  __shared__ float s_wm[8];
  __shared__ float s_wl[8];
  __shared__ float s_wo[8][512];

  const int64_t base_pos = TREE_META[0];
  const int64_t alt_ring_base = TREE_META[1];
  const int64_t wbase = TREE_META[2];
  const int64_t cbase = (ratio == 1) ? TREE_META[3] : TREE_META[4];
  const int64_t cscratch = (ratio == 1) ? TREE_META[5] : TREE_META[6];
  const int64_t q_pos = base_pos + 1 + a;

  const __nv_bfloat16* q_ptr =
      Q + (static_cast<int64_t>(a) * h_stride + static_cast<int64_t>(h)) * 512;
  for (int i = tid; i < 512; i += 256) {
    s_q[i] = __bfloat162float(q_ptr[i]);
  }
  __syncthreads();

  float ql[8], qh[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ql[k] = s_q[lane * 8 + k];
    qh[k] = s_q[256 + lane * 8 + k];
  }

  float m_w = -1e30f;
  float l_w = 0.0f;
  float ol[8] = {}, oh[8] = {};

  auto accum_kv = [&](const float kl[8], const float kh[8]) {
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      dot = fmaf(ql[k], kl[k], dot);
      dot = fmaf(qh[k], kh[k], dot);
    }
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
    const float sc = dot * scale;
    const float m_new = fmaxf(m_w, sc);
    const float alpha = (m_w > -1e29f) ? __expf(m_w - m_new) : 0.0f;
    const float p = __expf(sc - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ol[k] = fmaf(p, kl[k], ol[k] * alpha);
      oh[k] = fmaf(p, kh[k], oh[k] * alpha);
    }
  };

  auto load_ring_and_accum = [&](int64_t ring_slot) {
    const uint4* rptr = reinterpret_cast<const uint4*>(RING + ring_slot * 512);
    const uint4 vlo = __ldg(rptr + lane);
    const uint4 vhi = __ldg(rptr + 32 + lane);
    float kl[8], kh[8];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vlo.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vlo.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vlo.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vlo.w));
    kl[0] = f0.x; kl[1] = f0.y; kl[2] = f1.x; kl[3] = f1.y;
    kl[4] = f2.x; kl[5] = f2.y; kl[6] = f3.x; kl[7] = f3.y;
    const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vhi.x));
    const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vhi.y));
    const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vhi.z));
    const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vhi.w));
    kh[0] = g0.x; kh[1] = g0.y; kh[2] = g1.x; kh[3] = g1.y;
    kh[4] = g2.x; kh[5] = g2.y; kh[6] = g3.x; kh[7] = g3.y;
    accum_kv(kl, kh);
  };

  // 1. Sliding window past keys: striped across (sp, wid) = 32 warps total
  const int64_t win_start = max(int64_t(0), q_pos - static_cast<int64_t>(window - 1));
  const int n_past = (base_pos >= win_start) ? static_cast<int>(base_pos - win_start + 1) : 0;
  const int n_alt_keys = a + 1;
  const int n_win_total = n_past + n_alt_keys;
  for (int i = sp * 8 + wid; i < n_win_total; i += kTreeAttnSplits * 8) {
    int64_t slot = 0;
    if (i < n_past) {
      const int64_t kp = win_start + i;
      slot = wbase + dev_mod_pos(kp, ring_rows);
    } else {
      const int aj = i - n_past;
      slot = wbase + dev_mod_pos(alt_ring_base + aj, ring_rows);
    }
    load_ring_and_accum(slot);
  }

  // 2. Compressed FP4 KV keys: striped across (sp, wid) = 32 warps total
  if (ratio != 0 && n_idx > 0 && COMP_CODES != nullptr && COMP_SCALES != nullptr &&
      IDX != nullptr) {
    const int64_t* idx_row = IDX + static_cast<int64_t>(a) * n_idx;
    for (int ci = sp * 8 + wid; ci < n_idx; ci += kTreeAttnSplits * 8) {
      const int64_t cidx = __ldg(idx_row + ci);
      if (cidx < 0) continue;
      int64_t eff_cidx = cbase + cidx;
      if (ratio == 1) {
        if (cidx == base_pos + 1) eff_cidx = cbase + cscratch + 0;
        else if (cidx == base_pos + 2) eff_cidx = cbase + cscratch + 1;
      } else if (ratio == 2) {
        if ((base_pos & 1) == 0) {
          if (cidx == (base_pos >> 1)) eff_cidx = cbase + cscratch + 0;
        } else {
          if (cidx == ((base_pos + 1) >> 1)) eff_cidx = cbase + cscratch + 1;
        }
      }
      const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
          COMP_CODES + eff_cidx * 256 + static_cast<int64_t>(lane) * 8));
      const uint8_t sc_lo = __ldg(COMP_SCALES + eff_cidx * 32 + (lane >> 1));
      const uint8_t sc_hi = __ldg(COMP_SCALES + eff_cidx * 32 + 16 + (lane >> 1));
      const __half2 sc_lo_h2 = sa_e4m3_to_h2(sc_lo);
      const __half2 sc_hi_h2 = sa_e4m3_to_h2(sc_hi);
      const uint32_t w0 = raw8.x;
      const uint32_t w1 = raw8.y;
      const uint32_t w0_lo = (w0 & 0x000F000Fu) | ((w0 >> 4) & 0x00F000F0u);
      const uint32_t w1_lo = (w1 & 0x000F000Fu) | ((w1 >> 4) & 0x00F000F0u);
      const uint32_t w0_hi = ((w0 >> 4) & 0x000F000Fu) | ((w0 >> 8) & 0x00F000F0u);
      const uint32_t w1_hi = ((w1 >> 4) & 0x000F000Fu) | ((w1 >> 8) & 0x00F000F0u);

      const uint32_t p0 = sa_e2m1_pair_to_f16x2_u32(w0_lo, sc_lo_h2);
      const uint32_t p1 = sa_e2m1_pair_to_f16x2_u32(w0_lo >> 16, sc_lo_h2);
      const uint32_t p2 = sa_e2m1_pair_to_f16x2_u32(w1_lo, sc_lo_h2);
      const uint32_t p3 = sa_e2m1_pair_to_f16x2_u32(w1_lo >> 16, sc_lo_h2);
      const uint32_t q0 = sa_e2m1_pair_to_f16x2_u32(w0_hi, sc_hi_h2);
      const uint32_t q1 = sa_e2m1_pair_to_f16x2_u32(w0_hi >> 16, sc_hi_h2);
      const uint32_t q2 = sa_e2m1_pair_to_f16x2_u32(w1_hi, sc_hi_h2);
      const uint32_t q3 = sa_e2m1_pair_to_f16x2_u32(w1_hi >> 16, sc_hi_h2);

      float kl[8], kh[8];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&p2));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&p3));
      kl[0] = f0.x; kl[1] = f0.y; kl[2] = f1.x; kl[3] = f1.y;
      kl[4] = f2.x; kl[5] = f2.y; kl[6] = f3.x; kl[7] = f3.y;
      const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&q0));
      const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&q1));
      const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&q2));
      const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&q3));
      kh[0] = g0.x; kh[1] = g0.y; kh[2] = g1.x; kh[3] = g1.y;
      kh[4] = g2.x; kh[5] = g2.y; kh[6] = g3.x; kh[7] = g3.y;
      accum_kv(kl, kh);
    }
  }

  // Merge 8 warps within this split -> write split partial (PM, PL, PO)
  if (lane == 0) {
    s_wm[wid] = m_w;
    s_wl[wid] = l_w;
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    s_wo[wid][lane * 8 + k] = ol[k];
    s_wo[wid][256 + lane * 8 + k] = oh[k];
  }
  __syncthreads();

  float m_sp = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_wl[w] > 0.0f) m_sp = fmaxf(m_sp, s_wm[w]);
  }
  float l_sp = 0.0f;
  float ww[8];
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    ww[w] = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - m_sp) : 0.0f;
    l_sp += s_wl[w] * ww[w];
  }

  const int64_t sp_idx =
      ((static_cast<int64_t>(a) * h_stride + static_cast<int64_t>(h)) * kTreeAttnSplits) + sp;
  if (tid == 0) {
    PM[sp_idx] = m_sp;
    PL[sp_idx] = l_sp;
  }
  float* po_ptr = PO + sp_idx * 512;
  for (int i = tid; i < 512; i += 256) {
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) acc = fmaf(ww[w], s_wo[w][i], acc);
    po_ptr[i] = acc;
  }
}

__global__ void __launch_bounds__(256)
k_dsv41_decode_tree_alt_attn_merge(const float* __restrict__ PM, const float* __restrict__ PL,
                                   const float* __restrict__ PO, const float* __restrict__ SINK,
                                   __nv_bfloat16* __restrict__ OUT, int h_stride) {
  const int h = static_cast<int>(blockIdx.x);
  const int a = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t base =
      (static_cast<int64_t>(a) * h_stride + static_cast<int64_t>(h)) * kTreeAttnSplits;
  const float sk = (SINK != nullptr) ? __ldg(SINK + h) : -1e30f;
  float m_all = sk;
  float pm[kTreeAttnSplits], pl[kTreeAttnSplits];
#pragma unroll
  for (int sp = 0; sp < kTreeAttnSplits; ++sp) {
    pm[sp] = PM[base + sp];
    pl[sp] = PL[base + sp];
    if (pl[sp] > 0.0f) m_all = fmaxf(m_all, pm[sp]);
  }
  float l_all = (sk > -1e29f) ? __expf(sk - m_all) : 0.0f;
  float ww[kTreeAttnSplits];
#pragma unroll
  for (int sp = 0; sp < kTreeAttnSplits; ++sp) {
    ww[sp] = (pl[sp] > 0.0f) ? __expf(pm[sp] - m_all) : 0.0f;
    l_all += pl[sp] * ww[sp];
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  __nv_bfloat16* out_ptr =
      OUT + (static_cast<int64_t>(a) * h_stride + static_cast<int64_t>(h)) * 512;
  for (int i = tid; i < 512; i += 256) {
    float acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kTreeAttnSplits; ++sp) {
      acc = fmaf(ww[sp], PO[(base + sp) * 512 + i], acc);
    }
    out_ptr[i] = __float2bfloat16_rn(acc * inv_l);
  }
}

__global__ void __launch_bounds__(256)
k_dsv41_commit_alt_kv(const AltCommitLayer* __restrict__ layers, int n_layers, int accepted_alt,
                      int64_t base_pos, int64_t alt_ring_base, int64_t wbase, int64_t ring_rows,
                      int64_t cbase1, int64_t cbase2, int64_t cscratch1, int64_t cscratch2,
                      int64_t rbase, int64_t raw_rows, int hd, int id) {
  const int li = static_cast<int>(blockIdx.x);
  const int aj = static_cast<int>(blockIdx.y);
  if (li >= n_layers || aj >= accepted_alt) return;
  const int tid = static_cast<int>(threadIdx.x);
  const AltCommitLayer L = layers[li];
  const int64_t dst_pos = base_pos + 1 + aj;

  // 1. Copy ring row [hd bf16 = 2*hd bytes]
  if (L.ring) {
    const int64_t src_slot = wbase + dev_mod_pos(alt_ring_base + aj, ring_rows);
    const int64_t dst_slot = wbase + dev_mod_pos(dst_pos, ring_rows);
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(L.ring) + src_slot * (hd >> 1);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(L.ring) + dst_slot * (hd >> 1);
    for (int i = tid; i < (hd >> 1); i += 256) dst_u32[i] = src_u32[i];
  }

  // 2. Copy raw_kv & raw_score for ratio == 2 compressor layers
  if (L.ratio == 2 && L.has_comp && L.raw_kv && L.raw_score) {
    const int64_t src_r = rbase + dev_mod_pos(alt_ring_base + aj, raw_rows);
    const int64_t dst_r = rbase + dev_mod_pos(dst_pos, raw_rows);
    const float* skv = reinterpret_cast<const float*>(L.raw_kv) + src_r * hd;
    float* dkv = reinterpret_cast<float*>(L.raw_kv) + dst_r * hd;
    const float* ssc = reinterpret_cast<const float*>(L.raw_score) + src_r * hd;
    float* dsc = reinterpret_cast<float*>(L.raw_score) + dst_r * hd;
    for (int i = tid; i < hd; i += 256) {
      dkv[i] = skv[i];
      dsc[i] = ssc[i];
    }
  }

  // 3. Copy comp_codes / comp_scales / idx_codes / idx_scales when this alt row completed a group
  if (L.has_comp && L.ratio > 0) {
    bool do_copy = false;
    int64_t src_c = 0, dst_c = 0;
    if (L.ratio == 1) {
      do_copy = true;
      src_c = cbase1 + cscratch1 + aj;
      dst_c = cbase1 + dst_pos;
    } else if (L.ratio == 2 && ((dst_pos + 1) & 1) == 0) {
      do_copy = true;
      src_c = cbase2 + cscratch2 + aj;
      dst_c = cbase2 + (dst_pos >> 1);
    }
    if (do_copy) {
      if (L.comp_codes) {
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(L.comp_codes) + src_c * (hd >> 1);
        uint8_t* dc = reinterpret_cast<uint8_t*>(L.comp_codes) + dst_c * (hd >> 1);
        for (int i = tid; i < (hd >> 1); i += 256) dc[i] = sc[i];
      }
      if (L.comp_scales) {
        const uint8_t* ss = reinterpret_cast<const uint8_t*>(L.comp_scales) + src_c * (hd >> 4);
        uint8_t* ds = reinterpret_cast<uint8_t*>(L.comp_scales) + dst_c * (hd >> 4);
        for (int i = tid; i < (hd >> 4); i += 256) ds[i] = ss[i];
      }
      if (L.has_idx && L.idx_codes) {
        const uint8_t* si = reinterpret_cast<const uint8_t*>(L.idx_codes) + src_c * (id >> 1);
        uint8_t* di = reinterpret_cast<uint8_t*>(L.idx_codes) + dst_c * (id >> 1);
        for (int i = tid; i < (id >> 1); i += 256) di[i] = si[i];
      }
      if (L.has_idx && L.idx_scales) {
        const uint8_t* sis = reinterpret_cast<const uint8_t*>(L.idx_scales) + src_c * (id >> 5);
        uint8_t* dis = reinterpret_cast<uint8_t*>(L.idx_scales) + dst_c * (id >> 5);
        for (int i = tid; i < (id >> 5); i += 256) dis[i] = sis[i];
      }
    }
  }
}

__global__ void __launch_bounds__(256)
k_dsv41_draft_conf_dot_bf16(const __nv_bfloat16* __restrict__ xc,
                            const __nv_bfloat16* __restrict__ markov_embed,
                            const int64_t* __restrict__ out_toks,
                            const float* __restrict__ confw, float* __restrict__ conf,
                            int N, int steps, int n_stride, int ts, int d, int mrank) {
  const int idx = static_cast<int>(blockIdx.x);
  if (idx >= N * steps) return;
  const int s = idx / steps;
  const int j = idx - s * steps;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const __nv_bfloat16* x_row =
      xc + static_cast<int64_t>(s * n_stride + j) * static_cast<int64_t>(d);
  const int64_t tok = out_toks[static_cast<int64_t>(s) * ts + j];
  const __nv_bfloat16* e_row = markov_embed + tok * static_cast<int64_t>(mrank);
  const float* cw_e = confw + d;

  float acc = 0.0f;
  for (int c = tid; c < d; c += 256) {
    acc = fmaf(__bfloat162float(x_row[c]), confw[c], acc);
  }
  for (int c = tid; c < mrank; c += 256) {
    acc = fmaf(__bfloat162float(e_row[c]), cw_e[c], acc);
  }

  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  }
  __shared__ float wsum[8];
  if (lane == 0) wsum[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    float tot = (tid < 8) ? wsum[tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
    }
    if (lane == 0) conf[idx] = tot;
  }
}

}  // namespace

int launch_dsv41_draft_conf_dot_bf16(uint64_t xc_bf16, uint64_t markov_embed_bf16,
                                     uint64_t out_toks_i64, uint64_t confw_f32, uint64_t conf_f32,
                                     size_t N, size_t steps, size_t n_stride, size_t ts, size_t d,
                                     size_t mrank, Stream stream) {
  const size_t total = N * steps;
  if (total == 0) return 0;
  k_dsv41_draft_conf_dot_bf16<<<static_cast<uint32_t>(total), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(xc_bf16),
      reinterpret_cast<const __nv_bfloat16*>(markov_embed_bf16),
      reinterpret_cast<const int64_t*>(out_toks_i64), reinterpret_cast<const float*>(confw_f32),
      reinterpret_cast<float*>(conf_f32), static_cast<int>(N), static_cast<int>(steps),
      static_cast<int>(n_stride), static_cast<int>(ts), static_cast<int>(d),
      static_cast<int>(mrank));
  return static_cast<int>(cudaGetLastError());
}

int launch_mask_logit_dev_f32(uint64_t logits_f32, size_t n_cols, size_t rank, uint64_t tok_dev_i64,
                              uint64_t saved_f32, int restore, Stream stream) {
  k_mask_logit_dev_f32<<<1, 1, 0, stream>>>(
      reinterpret_cast<float*>(logits_f32), static_cast<int64_t>(n_cols),
      static_cast<int64_t>(rank), reinterpret_cast<const int64_t*>(tok_dev_i64),
      reinterpret_cast<float*>(saved_f32), restore);
  return static_cast<int>(cudaGetLastError());
}

int launch_dsv41_decode_tree_alt_attn(
    uint64_t q_bf16, uint64_t out_bf16, uint64_t ring_bf16, uint64_t comp_codes_u8,
    uint64_t comp_scales_u8, uint64_t idx_i64, uint64_t sink_f32, uint64_t tree_meta_i64,
    uint64_t pm_f32, uint64_t pl_f32, uint64_t po_f32, float scale, size_t k_alt, size_t hl,
    size_t h_stride, size_t hd, size_t window, size_t ring_rows, size_t n_idx, int ratio,
    Stream stream) {
  if (k_alt == 0 || hl == 0 || hd != 512) return 0;
  dim3 part_grid(static_cast<uint32_t>(hl), static_cast<uint32_t>(k_alt),
                 static_cast<uint32_t>(kTreeAttnSplits));
  k_dsv41_decode_tree_alt_attn_part<<<part_grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16),
      reinterpret_cast<const __nv_bfloat16*>(ring_bf16),
      reinterpret_cast<const uint8_t*>(comp_codes_u8),
      reinterpret_cast<const uint8_t*>(comp_scales_u8),
      reinterpret_cast<const int64_t*>(idx_i64), reinterpret_cast<const int64_t*>(tree_meta_i64),
      reinterpret_cast<float*>(pm_f32), reinterpret_cast<float*>(pl_f32),
      reinterpret_cast<float*>(po_f32), scale, static_cast<int>(hl), static_cast<int>(h_stride),
      static_cast<int>(window), static_cast<int>(ring_rows), static_cast<int>(n_idx), ratio);
  dim3 merge_grid(static_cast<uint32_t>(hl), static_cast<uint32_t>(k_alt));
  k_dsv41_decode_tree_alt_attn_merge<<<merge_grid, 256, 0, stream>>>(
      reinterpret_cast<const float*>(pm_f32), reinterpret_cast<const float*>(pl_f32),
      reinterpret_cast<const float*>(po_f32), reinterpret_cast<const float*>(sink_f32),
      reinterpret_cast<__nv_bfloat16*>(out_bf16), static_cast<int>(h_stride));
  return static_cast<int>(cudaGetLastError());
}

int launch_dsv41_commit_alt_kv(uint64_t layers_dev, size_t n_layers, size_t accepted_alt,
                               int64_t base_pos, int64_t alt_ring_base, int64_t wbase,
                               int64_t ring_rows, int64_t cbase1, int64_t cbase2,
                               int64_t cscratch1, int64_t cscratch2, int64_t rbase,
                               int64_t raw_rows, size_t hd, size_t id, Stream stream) {
  if (n_layers == 0 || accepted_alt == 0) return 0;
  dim3 grid(static_cast<uint32_t>(n_layers), static_cast<uint32_t>(accepted_alt));
  k_dsv41_commit_alt_kv<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const AltCommitLayer*>(layers_dev), static_cast<int>(n_layers),
      static_cast<int>(accepted_alt), base_pos, alt_ring_base, wbase, ring_rows, cbase1, cbase2,
      cscratch1, cscratch2, rbase, raw_rows, static_cast<int>(hd), static_cast<int>(id));
  return static_cast<int>(cudaGetLastError());
}

}  // namespace bf::dsv41
