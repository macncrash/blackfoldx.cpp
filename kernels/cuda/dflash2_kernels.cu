// Qwen4-35B-A3B-DFlash2 drafter kernels for Blackwell (sm_120a / sm_121a), CUDA 13.0.
//
// Ported from TensorFold's Inkling 2 DFlash2 kernels (zig/kernels/cuda/inkling2/dflash2.cu) with
// the same BF16 rounding points, generalised to Qwen4's geometry (16 q heads / 2 kv heads, any
// GQA group of 1..8), a causal draft block, device-resident positions / counts (CUDA Graph
// capturable) and explicit round-to-nearest FP32 intrinsics throughout.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

#include "blackfold/dflash2.hpp"
#include "qwen4_ops.cuh"

namespace bf::dflash2 {
namespace {

using namespace bf::qwen4::dev;

constexpr int kInvalid = static_cast<int>(cudaErrorInvalidValue);
constexpr int kHD = 128;        // head_dim (fixed by the drafter)
constexpr int kHalf = kHD / 2;  // NeoX rotate-half split
constexpr int kChunk = 128;     // keys per split-K chunk of the sliding attention
constexpr int kPart = kHD + 4;  // partial record: 128 accumulators, max, total (16-byte rows)
constexpr int kTopK = 16;
constexpr int kTopkThreads = 512;
constexpr unsigned kNoId = 0xffffffffu;

inline int last_error() { return static_cast<int>(cudaGetLastError()); }
inline unsigned blocks_for(long long n, int threads) { return static_cast<unsigned>((n + threads - 1) / threads); }

__device__ __forceinline__ float neg_inf() { return -__int_as_float(0x7f800000); }

// =============================================================================================
// RMSNorm (plain weights)
// =============================================================================================
__global__ void __launch_bounds__(256) rmsnorm_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                                      uint16_t* __restrict__ out, int width, float eps) {
  __shared__ float scratch[32];
  const long long row = static_cast<long long>(blockIdx.x) * width;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    const float v = bf2f(x[row + i]);
    ss = __fmaf_rn(v, v, ss);
  }
  ss = block_sum_serial(ss, scratch);
  const float rinv = rms_scale(ss, width, eps);
  for (int i = threadIdx.x; i < width; i += blockDim.x)
    out[row + i] = f2bf(__fmul_rn(bf2f(w[i]), rbf(__fmul_rn(bf2f(x[row + i]), rinv))));
}

// =============================================================================================
// Grouped dynamic convolution (tf_ink2_df2_conv + optional residual)
// =============================================================================================
__global__ void __launch_bounds__(256) grouped_conv_kernel(const uint16_t* __restrict__ x,
                                                           const uint16_t* __restrict__ dyn,
                                                           const uint16_t* __restrict__ base, const uint16_t* residual,
                                                           uint16_t* out, int width, int block, int groups, int side) {
  const int r = blockIdx.y;
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= width) return;
  const int group = ch / (width / groups);
  const uint16_t* d = dyn + static_cast<long long>(r) * 4 * groups + side * 2 * groups;
  const float c0 = rbf(__fadd_rn(bf2f(base[static_cast<long long>(side) * 2 * width + ch]), bf2f(d[group])));
  const float c1 = rbf(__fadd_rn(bf2f(base[static_cast<long long>(side * 2 + 1) * width + ch]), bf2f(d[groups + group])));
  const long long at = static_cast<long long>(r) * width + ch;
  float y = rbf(__fmul_rn(c0, bf2f(x[at])));
  if (r % block >= 1) y = rbf(__fadd_rn(y, rbf(__fmul_rn(c1, bf2f(x[at - width])))));
  if (residual) y = rbf(__fadd_rn(y, bf2f(residual[at])));
  out[at] = f2bf(y);
}

// =============================================================================================
// Per-head RMSNorm + NeoX RoPE (one warp, head_dim 128)
// =============================================================================================
__device__ __forceinline__ void head_norm_rope(const uint16_t* __restrict__ src, const uint16_t* __restrict__ w,
                                               int pos, float eps, float theta, uint16_t* __restrict__ dst,
                                               float* nrm) {
  const int lane = threadIdx.x & 31;
  float v[4], ss = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = bf2f(src[lane + 32 * j]);
    ss = __fmaf_rn(v[j], v[j], ss);
  }
  const float inv = rms_scale(warp_sum(ss), kHD, eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    nrm[d] = rbf(__fmul_rn(bf2f(w[d]), rbf(__fmul_rn(v[j], inv))));
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j, i = d % kHalf;
    const float angle =
        __fdiv_rn(static_cast<float>(pos), powf(theta, __fdiv_rn(static_cast<float>(2 * i), static_cast<float>(kHD))));
    const float c = rbf(cosf(angle)), s = rbf(sinf(angle));
    const float rot = d < kHalf ? -nrm[d + kHalf] : nrm[d - kHalf];
    dst[d] = f2bf(__fadd_rn(rbf(__fmul_rn(nrm[d], c)), rbf(__fmul_rn(rot, s))));
  }
  __syncwarp();
}

__device__ __forceinline__ void copy_head(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = src[lane + 32 * j];
}

// One warp per (kv head, row).
__global__ void __launch_bounds__(32) ctx_kv_kernel(const uint16_t* __restrict__ kr, const uint16_t* __restrict__ vr,
                                                    const uint16_t* __restrict__ kw, uint16_t* __restrict__ k_ring,
                                                    uint16_t* __restrict__ v_ring, const int32_t* __restrict__ dpos0,
                                                    int pos0_host, const int32_t* __restrict__ drows, int KVH, int ring,
                                                    float eps, float theta) {
  __shared__ float nrm[kHD];
  const int head = blockIdx.x, row = blockIdx.y;
  if (drows && row >= *drows) return;
  const int pos = (dpos0 ? *dpos0 : pos0_host) + row;
  if (pos < 0) return;
  const long long slot = pos % ring;
  const long long src = (static_cast<long long>(row) * KVH + head) * kHD;
  const long long dst = (slot * KVH + head) * kHD;
  head_norm_rope(kr + src, kw, pos, eps, theta, k_ring + dst, nrm);
  copy_head(vr + src, v_ring + dst);
}

// One warp per (q head | kv head, row).
__global__ void __launch_bounds__(32) block_qkv_kernel(const uint16_t* __restrict__ qr, const uint16_t* __restrict__ kr,
                                                       const uint16_t* __restrict__ vr, const uint16_t* __restrict__ qw,
                                                       const uint16_t* __restrict__ kw, uint16_t* __restrict__ q,
                                                       uint16_t* __restrict__ kb, uint16_t* __restrict__ vb,
                                                       const int32_t* __restrict__ danchor, int QH, int KVH, float eps,
                                                       float theta) {
  __shared__ float nrm[kHD];
  const int unit = blockIdx.x, row = blockIdx.y;
  const int pos = *danchor + row;
  if (unit < QH) {
    const long long off = (static_cast<long long>(row) * QH + unit) * kHD;
    head_norm_rope(qr + off, qw, pos, eps, theta, q + off, nrm);
    return;
  }
  const long long off = (static_cast<long long>(row) * KVH + (unit - QH)) * kHD;
  head_norm_rope(kr + off, kw, pos, eps, theta, kb + off, nrm);
  copy_head(vr + off, vb + off);
}

// =============================================================================================
// Sliding-window block GQA (split-K online softmax + merge)
// =============================================================================================
struct SlideGeom {
  int ctx_end, from, retained, keys;
};

// Context window shared by the attend and merge kernels (read from the device each launch).
__device__ __forceinline__ SlideGeom slide_geom(const int32_t* dctx, int block, int window, int ring) {
  SlideGeom g;
  g.ctx_end = max(*dctx, 0);
  const int lo = g.ctx_end > ring - 1 ? g.ctx_end - (ring - 1) : 0;
  const int win_lo = g.ctx_end + 1 > window ? g.ctx_end + 1 - window : 0;  // row 0's window start
  g.from = max(lo, win_lo);
  g.retained = g.ctx_end - g.from;  // <= min(window, ring) - 1
  g.keys = g.retained + block;      // virtual keys: retained context, then the block
  return g;
}

// One warp per (kv head, row, 128-key chunk); the G query heads of the kv head share each K / V
// row.  Lane l scores key base + l over all 128 dims, then owns output dims 4l .. 4l + 3.
template <int G>
__global__ void __launch_bounds__(32) gqa_attend_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kb,
                                                        const uint16_t* __restrict__ vb,
                                                        const uint16_t* __restrict__ k_ring,
                                                        const uint16_t* __restrict__ v_ring, float* __restrict__ part,
                                                        const int32_t* __restrict__ dctx, int block, int KVH,
                                                        int window, int ring, int chunks_max, int causal, float scale) {
  __shared__ float qs[G * kHD];
  const int kh = blockIdx.x, row = blockIdx.y, chunk = blockIdx.z, lane = threadIdx.x;
  const SlideGeom geo = slide_geom(dctx, block, window, ring);
  if (chunk * kChunk >= geo.keys) return;  // the merge pass skips this chunk too
  const int QH = KVH * G;
  const int pos_q = geo.ctx_end + row;
  const int row_lo = max(geo.from, pos_q + 1 > window ? pos_q + 1 - window : 0);
  const uint16_t* qr = q + (static_cast<long long>(row) * QH + kh * G) * kHD;
  for (int i = lane; i < G * kHD; i += 32) qs[i] = bf2f(qr[i]);
  __syncwarp();
  const bool kvec = aligned_to(k_ring, 16) && aligned_to(kb, 16);
  const bool vvec = aligned_to(v_ring, 8) && aligned_to(vb, 8);

  float acc[G][4], mx[G], tot[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    mx[g] = neg_inf();
    tot[g] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
  }
  const int first = chunk * kChunk, last = min(geo.keys, first + kChunk);
  for (int base = first; base < last; base += 32) {
    const int key = base + lane;
    const bool in_range = key < last, is_ctx = key < geo.retained;
    bool live = false;
    if (in_range) live = is_ctx ? geo.from + key >= row_lo : (!causal || key - geo.retained <= row);
    long long off = 0;
    float dot[G];
#pragma unroll
    for (int g = 0; g < G; ++g) dot[g] = 0.0f;
    if (live) {
      const long long krow = is_ctx ? (geo.from + key) % ring : key - geo.retained;
      off = (krow * KVH + kh) * kHD;
      const uint16_t* kp = (is_ctx ? k_ring : kb) + off;
#pragma unroll 4
      for (int c = 0; c < kHD / 8; ++c) {
        float kf[8];
        load_bf16x8(kp + c * 8, kvec, kf);
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
          for (int i = 0; i < 8; ++i) dot[g] = __fmaf_rn(qs[g * kHD + c * 8 + i], kf[i], dot[g]);
      }
    }
    float p[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const float score = live ? __fmul_rn(dot[g], scale) : neg_inf();
      const float next = fmaxf(mx[g], warp_max(score));
      const float old_w = mx[g] == neg_inf() ? 0.0f : expf(__fsub_rn(mx[g], next));
      p[g] = live ? expf(__fsub_rn(score, next)) : 0.0f;
      tot[g] = __fmaf_rn(tot[g], old_w, warp_sum(p[g]));
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[g][i] = __fmul_rn(acc[g][i], old_w);
      mx[g] = next;
    }
    const int count = min(32, last - base);
    for (int j = 0; j < count; ++j) {
      const bool seen = __shfl_sync(kFull, static_cast<int>(live), j) != 0;
      const long long voff = __shfl_sync(kFull, off, j);
      if (!seen) continue;  // warp-uniform
      const uint16_t* vp = (base + j < geo.retained ? v_ring : vb) + voff + lane * 4;
      float xv[4];
      if (vvec) {
        const uint2 raw = *reinterpret_cast<const uint2*>(vp);
        xv[0] = __uint_as_float(raw.x << 16);
        xv[1] = __uint_as_float(raw.x & 0xffff0000u);
        xv[2] = __uint_as_float(raw.y << 16);
        xv[3] = __uint_as_float(raw.y & 0xffff0000u);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[i] = bf2f(vp[i]);
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const float wgt = __shfl_sync(kFull, p[g], j);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = __fmaf_rn(wgt, xv[i], acc[g][i]);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float* o = part + ((((static_cast<long long>(row) * KVH + kh) * chunks_max + chunk) * G + g) * kPart);
    *reinterpret_cast<float4*>(o + lane * 4) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
    if (lane == 0) {
      o[kHD] = mx[g];
      o[kHD + 1] = tot[g];
    }
  }
}

// One warp per (q head, row): merges the live chunks in chunk order.
__global__ void __launch_bounds__(32) gqa_merge_kernel(const float* __restrict__ part, uint16_t* __restrict__ out,
                                                       const int32_t* __restrict__ dctx, int block, int QH, int KVH,
                                                       int window, int ring, int chunks_max) {
  const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
  const SlideGeom geo = slide_geom(dctx, block, window, ring);
  const int chunks = (geo.keys + kChunk - 1) / kChunk;
  const int G = QH / KVH, kh = head / G, g = head % G;
  const float* first = part + (((static_cast<long long>(row) * KVH + kh) * chunks_max) * G + g) * kPart;
  const long long step = static_cast<long long>(G) * kPart;
  float m = neg_inf();
  for (int c = 0; c < chunks; ++c) m = fmaxf(m, first[c * step + kHD]);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, total = 0.0f;
  for (int c = 0; c < chunks; ++c) {
    const float* p = first + c * step;
    if (p[kHD] == neg_inf()) continue;  // no live key in this chunk for this row
    const float w = expf(__fsub_rn(p[kHD], m));
    total = __fmaf_rn(p[kHD + 1], w, total);
    const float4 v = *reinterpret_cast<const float4*>(p + lane * 4);
    acc[0] = __fmaf_rn(v.x, w, acc[0]);
    acc[1] = __fmaf_rn(v.y, w, acc[1]);
    acc[2] = __fmaf_rn(v.z, w, acc[2]);
    acc[3] = __fmaf_rn(v.w, w, acc[3]);
  }
  uint16_t* o = out + (static_cast<long long>(row) * QH + head) * kHD + lane * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] = total == 0.0f ? uint16_t(0) : f2bf(__fdiv_rn(acc[i], total));
}

// =============================================================================================
// SwiGLU
// =============================================================================================
__global__ void __launch_bounds__(256) silu_mul_kernel(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
                                                       uint16_t* __restrict__ out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float g = bf2f(gate[i]);
  const float e = expf(-fabsf(g));
  const float y = __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
  const float s = g < 0.0f ? __fmul_rn(e, y) : y;
  out[i] = f2bf(__fmul_rn(rbf(__fmul_rn(g, s)), bf2f(up[i])));
}

// =============================================================================================
// Top-16 (tf_ink2_df2_topk16): per-thread sorted lists, then k rounds of a block tournament.
// =============================================================================================
__device__ __forceinline__ bool beats(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

__global__ void __launch_bounds__(kTopkThreads) topk16_kernel(const uint16_t* __restrict__ logits,
                                                              const uint32_t* __restrict__ shortlist,
                                                              float* __restrict__ vals, uint32_t* __restrict__ ids,
                                                              int width, int k) {
  __shared__ float hv[kTopkThreads];
  __shared__ int hi[kTopkThreads], ht[kTopkThreads];
  __shared__ int nonfinite;
  const int row = blockIdx.x, t = threadIdx.x;
  const uint16_t* x = logits + static_cast<long long>(row) * width;
  if (t == 0) nonfinite = 0;
  __syncthreads();
  float v[kTopK];
  int id[kTopK];
#pragma unroll
  for (int j = 0; j < kTopK; ++j) {
    v[j] = neg_inf();
    id[j] = 0x7fffffff;
  }
  for (int tok = t; tok < width; tok += kTopkThreads) {
    const uint16_t raw = x[tok];
    if ((raw & 0x7f80u) == 0x7f80u) {  // Inf / NaN
      nonfinite = 1;
      continue;
    }
    const float score = bf2f(raw);
    if (!beats(score, tok, v[kTopK - 1], id[kTopK - 1])) continue;
    int j = kTopK - 1;
    while (j > 0 && beats(score, tok, v[j - 1], id[j - 1])) {
      v[j] = v[j - 1];
      id[j] = id[j - 1];
      --j;
    }
    v[j] = score;
    id[j] = tok;
  }
  __syncthreads();
  float* vo = vals + static_cast<long long>(row) * k;
  uint32_t* io = ids + static_cast<long long>(row) * k;
  if (nonfinite) {
    if (t < k) {
      vo[t] = neg_inf();
      io[t] = kNoId;
    }
    return;
  }
  int ptr = 0;
  for (int pick = 0; pick < k; ++pick) {
    hv[t] = ptr < kTopK ? v[ptr] : neg_inf();
    hi[t] = ptr < kTopK ? id[ptr] : 0x7fffffff;
    ht[t] = t;
    __syncthreads();
#pragma unroll
    for (int o = kTopkThreads / 2; o > 0; o >>= 1) {
      if (t < o && beats(hv[t + o], hi[t + o], hv[t], hi[t])) {
        hv[t] = hv[t + o];
        hi[t] = hi[t + o];
        ht[t] = ht[t + o];
      }
      __syncthreads();
    }
    if (t == 0) {
      const int local = hi[0];
      const bool have = local != 0x7fffffff;
      vo[pick] = have ? hv[0] : neg_inf();
      io[pick] = !have ? kNoId : (shortlist ? shortlist[local] : static_cast<uint32_t>(local));
    }
    const int won = ht[0];
    __syncthreads();
    if (t == won) ++ptr;
  }
}

// =============================================================================================
// Selector walk (tf_ink2_df2_walk) and draft-id helpers
// =============================================================================================
__global__ void __launch_bounds__(1024) selector_walk_kernel(const float* __restrict__ uv,
                                                             const uint32_t* __restrict__ ui,
                                                             const uint16_t* __restrict__ h,
                                                             const uint16_t* __restrict__ A,
                                                             const uint16_t* __restrict__ B,
                                                             const int32_t* __restrict__ anchor,
                                                             int32_t* __restrict__ seq, int slots, int rank, int top,
                                                             int vocab, float softcap) {
  __shared__ float part[32][kTopK];
  __shared__ int prev;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (A == nullptr) {  // v1 / greedy: the unary argmax of each slot
    if (t == 0) {
      seq[0] = *anchor;
      for (int e = 0; e < slots; ++e) {
        const uint32_t c = ui[static_cast<long long>(e) * top];
        seq[1 + e] = c < static_cast<uint32_t>(vocab) ? static_cast<int32_t>(c) : -1;
      }
    }
    return;
  }
  if (t == 0) {
    prev = *anchor;
    seq[0] = prev;
  }
  __syncthreads();
  for (int e = 0; e < slots; ++e) {
    const int p = prev;
    if (p < 0 || p >= vocab) {  // uniform: every thread read the same prev
      if (t == 0) seq[1 + e] = -1;
      continue;
    }
    const float ah = rbf(__fmul_rn(bf2f(A[static_cast<long long>(p) * rank + t]),
                                   bf2f(h[static_cast<long long>(e) * rank + t])));
    for (int c = 0; c < top; ++c) {
      const uint32_t cand = ui[static_cast<long long>(e) * top + c];
      const float bv = cand < static_cast<uint32_t>(vocab) ? bf2f(B[static_cast<long long>(cand) * rank + t]) : 0.0f;
      const float s = warp_sum(__fmul_rn(ah, bv));
      if (lane == 0) part[warp][c] = s;
    }
    __syncthreads();
    if (t == 0) {
      float best = neg_inf();
      int best_id = -1;
      for (int c = 0; c < top; ++c) {
        const uint32_t cand = ui[static_cast<long long>(e) * top + c];
        if (cand >= static_cast<uint32_t>(vocab)) continue;
        float s = uv[static_cast<long long>(e) * top + c];
        for (int w = 0; w < rank / 32; ++w) s = __fadd_rn(s, part[w][c]);
        if (softcap > 0.0f) s = __fmul_rn(softcap, tanhf(__fdiv_rn(s, softcap)));
        if (isfinite(s) && s > best) {
          best = s;
          best_id = static_cast<int>(cand);
        }
      }
      prev = best_id;
      seq[1 + e] = best_id;
    }
    __syncthreads();
  }
}

__global__ void prepare_draft_ids_kernel(const int32_t* __restrict__ anchor, int32_t* __restrict__ ids, int block,
                                         int32_t mask) {
  for (int i = threadIdx.x; i < block; i += blockDim.x) ids[i] = i == 0 ? *anchor : mask;
}

inline int chunks_for_window(int block_size, int window_size) {
  return (window_size - 1 + block_size + kChunk - 1) / kChunk;
}

template <int G>
cudaError_t launch_attend(dim3 grid, cudaStream_t stream, const uint16_t* q, const uint16_t* k_blk,
                          const uint16_t* v_blk, const uint16_t* k_ring, const uint16_t* v_ring, float* part,
                          const int32_t* d_ctx_end, int block, int kv_heads, int window, int ring, int chunks_max,
                          int causal, float scale) {
  gqa_attend_kernel<G><<<grid, 32, 0, stream>>>(q, k_blk, v_blk, k_ring, v_ring, part, d_ctx_end, block, kv_heads,
                                                window, ring, chunks_max, causal, scale);
  return cudaGetLastError();
}

}  // namespace

// =============================================================================================
// Launchers
// =============================================================================================
int launch_rmsnorm(const uint16_t* x, const uint16_t* weight, uint16_t* out, int rows, int width, float eps,
                   Stream stream) {
  if (!x || !weight || !out || rows <= 0 || width <= 0) return kInvalid;
  rmsnorm_kernel<<<rows, 256, 0, stream>>>(x, weight, out, width, eps);
  return last_error();
}

int launch_grouped_conv(const uint16_t* x, const uint16_t* dyn, const uint16_t* base, const uint16_t* residual,
                        uint16_t* out, int rows, int width, int block, int groups, int side, Stream stream) {
  if (!x || !dyn || !base || !out || rows <= 0 || width <= 0 || block <= 0 || groups <= 0 || (width % groups) != 0 ||
      (side != 0 && side != 1))
    return kInvalid;
  grouped_conv_kernel<<<dim3(blocks_for(width, 256), rows), 256, 0, stream>>>(x, dyn, base, residual, out, width, block,
                                                                              groups, side);
  return last_error();
}

int launch_ctx_kv_append(const uint16_t* k_raw, const uint16_t* v_raw, const uint16_t* k_norm_w, uint16_t* k_ring,
                         uint16_t* v_ring, const int32_t* d_pos0, int pos0_host, const int32_t* d_rows, int rows,
                         int kv_heads, int head_dim, int ring_size, float eps, float theta, Stream stream) {
  if (!k_raw || !v_raw || !k_norm_w || !k_ring || !v_ring || rows <= 0 || kv_heads <= 0 || head_dim != kHD ||
      ring_size <= 0)
    return kInvalid;
  if (!d_pos0 && pos0_host < 0) return kInvalid;
  ctx_kv_kernel<<<dim3(kv_heads, rows), 32, 0, stream>>>(k_raw, v_raw, k_norm_w, k_ring, v_ring, d_pos0, pos0_host,
                                                         d_rows, kv_heads, ring_size, eps, theta);
  return last_error();
}

int launch_ctx_kv_append(const uint16_t* k_raw, const uint16_t* v_raw, const uint16_t* k_norm_w, uint16_t* k_ring,
                         uint16_t* v_ring, const int32_t* d_pos0, int rows, int kv_heads, int head_dim, int ring_size,
                         float eps, float theta, Stream stream) {
  if (!d_pos0) return kInvalid;
  return launch_ctx_kv_append(k_raw, v_raw, k_norm_w, k_ring, v_ring, d_pos0, 0, nullptr, rows, kv_heads, head_dim,
                              ring_size, eps, theta, stream);
}

int launch_block_qkv_prep(const uint16_t* q_raw, const uint16_t* k_raw, const uint16_t* v_raw,
                          const uint16_t* q_norm_w, const uint16_t* k_norm_w, uint16_t* q_out, uint16_t* k_blk,
                          uint16_t* v_blk, const int32_t* d_anchor_pos, int block_size, int q_heads, int kv_heads,
                          int head_dim, float eps, float theta, Stream stream) {
  if (!q_raw || !k_raw || !v_raw || !q_norm_w || !k_norm_w || !q_out || !k_blk || !v_blk || !d_anchor_pos)
    return kInvalid;
  if (block_size <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim != kHD) return kInvalid;
  block_qkv_kernel<<<dim3(q_heads + kv_heads, block_size), 32, 0, stream>>>(
      q_raw, k_raw, v_raw, q_norm_w, k_norm_w, q_out, k_blk, v_blk, d_anchor_pos, q_heads, kv_heads, eps, theta);
  return last_error();
}

size_t sliding_gqa_partial_bytes(int block_size, int q_heads, int kv_heads, int head_dim, int window_size) {
  if (block_size <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim != kHD || window_size <= 0) return 0;
  return static_cast<size_t>(block_size) * q_heads * chunks_for_window(block_size, window_size) * kPart *
         sizeof(float);
}

int launch_sliding_gqa(const uint16_t* q, const uint16_t* k_blk, const uint16_t* v_blk, const uint16_t* k_ring,
                       const uint16_t* v_ring, uint16_t* out, float* partial_buf, const int32_t* d_ctx_end,
                       int block_size, int q_heads, int kv_heads, int head_dim, int window_size, int ring_size,
                       int is_causal, Stream stream) {
  if (!q || !k_blk || !v_blk || !k_ring || !v_ring || !out || !partial_buf || !d_ctx_end) return kInvalid;
  if (block_size <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0 || head_dim != kHD ||
      window_size <= 0 || ring_size <= 0)
    return kInvalid;
  if ((reinterpret_cast<uintptr_t>(partial_buf) & 15u) != 0) return kInvalid;
  const int G = q_heads / kv_heads;
  const int chunks_max = chunks_for_window(block_size, window_size);
  // Retained context never exceeds min(window, ring) - 1 keys, so later chunks are never live.
  const int span = (window_size < ring_size ? window_size : ring_size) - 1 + block_size;
  const int chunks = (span + kChunk - 1) / kChunk < chunks_max ? (span + kChunk - 1) / kChunk : chunks_max;
  const dim3 grid(kv_heads, block_size, chunks);
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  cudaError_t err;
  switch (G) {
    case 1: err = launch_attend<1>(grid, stream, q, k_blk, v_blk, k_ring, v_ring, partial_buf, d_ctx_end, block_size,
                                   kv_heads, window_size, ring_size, chunks_max, is_causal, scale); break;
    case 2: err = launch_attend<2>(grid, stream, q, k_blk, v_blk, k_ring, v_ring, partial_buf, d_ctx_end, block_size,
                                   kv_heads, window_size, ring_size, chunks_max, is_causal, scale); break;
    case 4: err = launch_attend<4>(grid, stream, q, k_blk, v_blk, k_ring, v_ring, partial_buf, d_ctx_end, block_size,
                                   kv_heads, window_size, ring_size, chunks_max, is_causal, scale); break;
    case 8: err = launch_attend<8>(grid, stream, q, k_blk, v_blk, k_ring, v_ring, partial_buf, d_ctx_end, block_size,
                                   kv_heads, window_size, ring_size, chunks_max, is_causal, scale); break;
    default: return kInvalid;
  }
  if (err != cudaSuccess) return static_cast<int>(err);
  gqa_merge_kernel<<<dim3(q_heads, block_size), 32, 0, stream>>>(partial_buf, out, d_ctx_end, block_size, q_heads,
                                                                 kv_heads, window_size, ring_size, chunks_max);
  return last_error();
}

int launch_silu_mul(const uint16_t* gate, const uint16_t* up, uint16_t* out, int count, Stream stream) {
  if (!gate || !up || !out || count <= 0) return kInvalid;
  silu_mul_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(gate, up, out, count);
  return last_error();
}

int launch_topk16_bf16(const uint16_t* logits, const uint32_t* shortlist_ids, float* out_vals, uint32_t* out_ids,
                       int rows, int width, int k, Stream stream) {
  if (!logits || !out_vals || !out_ids || rows <= 0 || width <= 0 || k <= 0 || k > kTopK) return kInvalid;
  topk16_kernel<<<rows, kTopkThreads, 0, stream>>>(logits, shortlist_ids, out_vals, out_ids, width, k);
  return last_error();
}

int launch_selector_walk(const float* unary_vals, const uint32_t* unary_ids, const uint16_t* h_sel,
                         const uint16_t* pred_codebook, const uint16_t* succ_codebook, const int32_t* d_anchor,
                         int32_t* d_draft_tokens, int slots, int rank, int top_k, int vocab, float softcap,
                         Stream stream) {
  if (!unary_ids || !d_anchor || !d_draft_tokens || slots < 0 || top_k <= 0 || top_k > kTopK || vocab <= 0)
    return kInvalid;
  if (pred_codebook) {
    if (!unary_vals || !h_sel || !succ_codebook || rank <= 0 || (rank % 32) != 0 || rank > 1024) return kInvalid;
  }
  const int threads = pred_codebook ? rank : 32;
  selector_walk_kernel<<<1, threads, 0, stream>>>(unary_vals, unary_ids, h_sel, pred_codebook, succ_codebook, d_anchor,
                                                  d_draft_tokens, slots, rank, top_k, vocab, softcap);
  return last_error();
}

int launch_prepare_draft_ids(const int32_t* d_anchor, int32_t* d_block_ids, int block_size, int32_t mask_token_id,
                             Stream stream) {
  if (!d_anchor || !d_block_ids || block_size <= 0) return kInvalid;
  prepare_draft_ids_kernel<<<1, 32, 0, stream>>>(d_anchor, d_block_ids, block_size, mask_token_id);
  return last_error();
}

}  // namespace bf::dflash2
