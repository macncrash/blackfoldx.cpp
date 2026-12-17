// Qwen4-35B-A3B layer kernels for Blackwell (sm_120a / sm_121a), CUDA 13.0.
//
// Embedding, hyper-connections, Gated DeltaNet, indexed sparse attention (QSA), per-layer n-gram
// embedding (PLE), MoE routing + NVFP4 experts (unique-expert grouped for rows > 1), greedy argmax,
// and the speculative verify / commit helpers (read-only GDN / PLE verify, device-count commits,
// device-position QSA verify, tap capture, greedy acceptance).  HC / GDN / PLE / MoE-route /
// MoE-mix arithmetic is ported op-for-op from TensorFold's verified Qwen4 kernels; every row of a
// multi-row launch runs exactly the arithmetic of a one-row launch.
#include <algorithm>

#include "blackfold/qwen4_kernels.hpp"
#include "qwen4_ops.cuh"

namespace bf::qwen4 {
namespace {

using namespace dev;

constexpr int kInvalid = static_cast<int>(cudaErrorInvalidValue);

inline int last_error() { return static_cast<int>(cudaGetLastError()); }

inline unsigned blocks_for(long long n, int threads) { return static_cast<unsigned>((n + threads - 1) / threads); }

// Carves 256-byte aligned regions out of a workspace (or just measures when base is null).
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
// Embedding
// =============================================================================================
__global__ void __launch_bounds__(256) embed_kernel(const int32_t* __restrict__ tokens,
                                                    const uint16_t* __restrict__ table, uint16_t* __restrict__ out,
                                                    int hidden, int streams, int vocab) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= hidden) return;
  const int tok = tokens[r];
  const uint16_t v = (tok >= 0 && tok < vocab) ? table[static_cast<long long>(tok) * hidden + d] : uint16_t(0);
  for (int s = 0; s < streams; ++s) out[(static_cast<long long>(r) * streams + s) * hidden + d] = v;
}

// =============================================================================================
// Hyper-connections
// =============================================================================================
__global__ void __launch_bounds__(512) rmsnorm_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                                      uint16_t* __restrict__ y, int width, float eps, int centered) {
  __shared__ float scratch[32];
  const long long row = static_cast<long long>(blockIdx.x) * width;
  float ss = 0.0f;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    const float v = bf2f(x[row + d]);
    ss = __fmaf_rn(v, v, ss);
  }
  ss = block_sum_serial(ss, scratch);
  const float rinv = rms_scale(ss, width, eps);
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    const float n = __fmul_rn(bf2f(x[row + d]), rinv);
    float o;
    if (!w) o = n;
    else if (centered) o = __fmul_rn(n, __fadd_rn(1.0f, bf2f(w[d])));
    else o = __fmul_rn(rbf(n), bf2f(w[d]));
    y[row + d] = f2bf(o);
  }
}

// Per-stream HC RMSNorm, one CTA per (row, stream).  Thread t owns the 8-element chunks t,
// t + blockDim, ... (16-byte loads / stores when aligned, the same elements and order otherwise)
// and elements past the last whole chunk go to thread (d - tail_start) % blockDim, so the sum
// order depends only on `hidden`.  PDL: waits for the producer before reading x.
constexpr int kHcNormThreads = 256;

__device__ __forceinline__ float hc_norm_out(float xv, float rinv, const uint16_t* w, long long wi, int centered) {
  const float n = __fmul_rn(xv, rinv);
  if (!w) return n;
  if (centered) return __fmul_rn(n, __fadd_rn(1.0f, bf2f(w[wi])));
  return __fmul_rn(rbf(n), bf2f(w[wi]));
}

__global__ void __launch_bounds__(kHcNormThreads) rmsnorm_streams_kernel(const uint16_t* __restrict__ x,
                                                                         const uint16_t* __restrict__ w,
                                                                         uint16_t* __restrict__ y, int hidden,
                                                                         int streams, float eps, int centered) {
  __shared__ float scratch[32];
  const int r = blockIdx.x;
  const int s = blockIdx.y;
  const long long base = (static_cast<long long>(r) * streams + s) * hidden;
  const long long wbase = static_cast<long long>(s) * hidden;
  const uint16_t* xr = x + base;
  const uint16_t* wr = w ? w + wbase : nullptr;
  uint16_t* yr = y + base;
  const int nch = hidden >> 3, tail0 = nch << 3;
  const bool xv = aligned_to(xr, 16), yv = aligned_to(yr, 16), wv = wr && aligned_to(wr, 16);
  pdl_wait();
  pdl_trigger();
  float ss = 0.0f;
  for (int c = threadIdx.x; c < nch; c += blockDim.x) {
    float f[8];
    load_bf16x8(xr + 8 * c, xv, f);
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = __fmaf_rn(f[i], f[i], ss);
  }
  for (int d = tail0 + threadIdx.x; d < hidden; d += blockDim.x) {
    const float v = bf2f(xr[d]);
    ss = __fmaf_rn(v, v, ss);
  }
  ss = block_sum_serial(ss, scratch);
  const float rinv = rms_scale(ss, hidden, eps);
  for (int c = threadIdx.x; c < nch; c += blockDim.x) {
    float f[8];
    load_bf16x8(xr + 8 * c, xv, f);
    uint16_t o[8];
    if (wr && wv) {
      float wf[8];
      load_bf16x8(wr + 8 * c, true, wf);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float n = __fmul_rn(f[i], rinv);
        o[i] = f2bf(centered ? __fmul_rn(n, __fadd_rn(1.0f, wf[i])) : __fmul_rn(rbf(n), wf[i]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) o[i] = f2bf(hc_norm_out(f[i], rinv, wr, 8 * c + i, centered));
    }
    if (yv) {
      uint4 u;
      u.x = uint32_t(o[0]) | (uint32_t(o[1]) << 16);
      u.y = uint32_t(o[2]) | (uint32_t(o[3]) << 16);
      u.z = uint32_t(o[4]) | (uint32_t(o[5]) << 16);
      u.w = uint32_t(o[6]) | (uint32_t(o[7]) << 16);
      *reinterpret_cast<uint4*>(yr + 8 * c) = u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) yr[8 * c + i] = o[i];
    }
  }
  for (int d = tail0 + threadIdx.x; d < hidden; d += blockDim.x)
    yr[d] = f2bf(hc_norm_out(bf2f(xr[d]), rinv, wr, d, centered));
}

// tf_hc_activation.
__global__ void __launch_bounds__(256) hc_act_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                                                     long long count, int streams, int injection) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float divided = rbf(__fdiv_rn(bf2f(x[i]), static_cast<float>(streams)));
  const float value = injection ? __fmul_rn(2.0f, rbf(hc_sigmoid(divided))) : hc_silu(divided);
  y[i] = f2bf(value);
}

__global__ void __launch_bounds__(256) hc_mix_kernel(const uint16_t* __restrict__ h, const uint16_t* __restrict__ coef,
                                                     uint16_t* __restrict__ out, int hidden, int streams) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= hidden) return;
  float acc = 0.0f;
  for (int s = 0; s < streams; ++s)
    acc = __fmaf_rn(bf2f(coef[r * streams + s]), bf2f(h[(static_cast<long long>(r) * streams + s) * hidden + d]),
                    acc);
  out[static_cast<long long>(r) * hidden + d] = f2bf(acc);
}

__device__ __forceinline__ float hc_gate_term(float up, float nv) { return rbf(__fmul_rn(rbf(hc_sigmoid(up)), nv)); }

// Scalar form (any alignment / hidden).  PDL aware.
__global__ void __launch_bounds__(256) hc_mix_gated_kernel(const uint16_t* __restrict__ normed,
                                                           const uint16_t* __restrict__ up,
                                                           uint16_t* __restrict__ out, int hidden, int streams) {
  pdl_wait();
  pdl_trigger();
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= hidden) return;
  const long long row = static_cast<long long>(r) * streams * hidden;
  float total = 0.0f;
  for (int s = 0; s < streams; ++s) {
    const long long at = row + static_cast<long long>(s) * hidden + d;
    total = __fadd_rn(total, hc_gate_term(bf2f(up[at]), bf2f(normed[at])));
  }
  out[static_cast<long long>(r) * hidden + d] = f2bf(rbf(__fdiv_rn(total, static_cast<float>(streams))));
}

// Vector form: 8 consecutive d per thread, 16-byte loads / stores (hidden % 8 == 0, all three
// buffers 16-byte aligned).  Element arithmetic identical to the scalar form.
__global__ void __launch_bounds__(256) hc_mix_gated_vec_kernel(const uint16_t* __restrict__ normed,
                                                               const uint16_t* __restrict__ up,
                                                               uint16_t* __restrict__ out, int hidden, int streams) {
  pdl_wait();
  pdl_trigger();
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= (hidden >> 3)) return;
  const long long row = static_cast<long long>(r) * streams * hidden;
  float total[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) total[i] = 0.0f;
  for (int s = 0; s < streams; ++s) {
    const long long at = row + static_cast<long long>(s) * hidden + 8 * c;
    float uf[8], nf[8];
    unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(up + at)), uf);
    unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(normed + at)), nf);
#pragma unroll
    for (int i = 0; i < 8; ++i) total[i] = __fadd_rn(total[i], hc_gate_term(uf[i], nf[i]));
  }
  uint16_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = f2bf(rbf(__fdiv_rn(total[i], static_cast<float>(streams))));
  uint4 u;
  u.x = uint32_t(o[0]) | (uint32_t(o[1]) << 16);
  u.y = uint32_t(o[2]) | (uint32_t(o[3]) << 16);
  u.z = uint32_t(o[4]) | (uint32_t(o[5]) << 16);
  u.w = uint32_t(o[6]) | (uint32_t(o[7]) << 16);
  *reinterpret_cast<uint4*>(out + static_cast<long long>(r) * hidden + 8 * c) = u;
}

// tf_hc_branch.
__global__ void __launch_bounds__(256) hc_writeback_kernel(const uint16_t* h, const uint16_t* __restrict__ branch,
                                                           const uint16_t* __restrict__ inject, uint16_t* h_out,
                                                           long long count, int hidden, int streams, int round_mid) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const long long row = i / (static_cast<long long>(hidden) * streams);
  const long long d = i % hidden, s = (i / hidden) % streams;
  const float x = bf2f(branch[row * hidden + d]), g = bf2f(inject[row * streams + s]), residual = bf2f(h[i]);
  h_out[i] = f2bf(round_mid ? __fadd_rn(residual, rbf(__fmul_rn(x, g))) : __fmaf_rn(x, g, residual));
}

// =============================================================================================
// Gated DeltaNet — one value head per block (qwen4_gdn_chain), no FMA contraction.
// =============================================================================================
constexpr int DK = 128, DV = 128, TAPS = 4;

__device__ __forceinline__ float gdn_sigmoid(float x) {
  const float e = expf(-fabsf(x));
  return __fdiv_rn(x < 0.0f ? e : 1.0f, __fadd_rn(1.0f, e));
}
__device__ __forceinline__ float gdn_silu(float x) {
  const float e = expf(-fabsf(x));
  return __fdiv_rn(x < 0.0f ? __fmul_rn(x, e) : x, __fadd_rn(1.0f, e));
}
__device__ __forceinline__ float gdn_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ void gdn_update(float (&s)[4][4], const float (&kk)[4], const float* vrow, int warp,
                                           float g, float beta) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float kv = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s[j][i] = __fmul_rn(s[j][i], g);
      kv = __fadd_rn(kv, __fmul_rn(s[j][i], kk[i]));
    }
    kv = warp_sum(kv);
    const float delta = __fmul_rn(__fsub_rn(vrow[warp * 4 + j], kv), beta);
#pragma unroll
    for (int i = 0; i < 4; ++i) s[j][i] = __fadd_rn(s[j][i], __fmul_rn(kk[i], delta));
  }
}

// kCommit == false: step / verify (state_in -> outputs; state_out may be null for a read-only
// verify).  kCommit == true: state-only replay of the first clamp(*drows, 0, rows) rows (no q, no
// output); every value that feeds the state is computed exactly as in the step path.
template <bool kCommit>
__global__ void __launch_bounds__(1024)
    gdn_kernel(const uint16_t* __restrict__ qkv, const uint16_t* __restrict__ zp, const uint16_t* __restrict__ bp,
               const uint16_t* __restrict__ ap, const uint16_t* __restrict__ cs, const void* __restrict__ cw,
               const float* __restrict__ a_log, const float* __restrict__ dt_bias, const void* __restrict__ norm_w,
               float eps, int rows, const int32_t* __restrict__ drows, uint16_t* __restrict__ out,
               const float* state_in, float* state_out, float* __restrict__ state_hist, int NK, int NV,
               int gate_sigmoid, int flags, uint16_t* const* tails_tab, float* const* states_tab) {
  if constexpr (kCommit) {
    const int acc = *drows;
    rows = acc < 0 ? 0 : (acc > rows ? rows : acc);
  }
  const int C = 2 * NK * DK + NV * DV;
  if (tails_tab != nullptr) {  // multi-slot decode: slot = blockIdx.y, one row, its own tail / state
    const int slot = blockIdx.y;
    qkv += static_cast<size_t>(slot) * C;
    zp += static_cast<size_t>(slot) * NV * DV;
    bp += static_cast<size_t>(slot) * NV;
    ap += static_cast<size_t>(slot) * NV;
    out += static_cast<size_t>(slot) * NV * DV;
    cs = tails_tab[slot];
    state_in = states_tab[slot];
    state_out = states_tab[slot];
    rows = 1;
  }
  const int hv = blockIdx.x, hk = hv / (NV / NK);
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  __shared__ float qs[DK], ks[DK], vs[DV], ys[DV];
  __shared__ float gates[2], rinv;
  int c = -1;
  if (t < DK) c = kCommit ? -1 : hk * DK + t;  // commit: q is not needed for the state
  else if (t < 2 * DK) c = NK * DK + hk * DK + (t - DK);
  else if (t < 2 * DK + DV) c = 2 * NK * DK + hv * DV + (t - 2 * DK);
  const size_t sbase = static_cast<size_t>(hv) * DV * DK;
  const size_t hist_stride = static_cast<size_t>(NV) * DV * DK;
  float s[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) s[j][i] = state_in[sbase + static_cast<size_t>(warp * 4 + j) * DK + lane * 4 + i];

  for (int r = 0; r < rows; ++r) {
    if (c >= 0) {
      float acc = 0.0f;
#pragma unroll
      for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float x = at < TAPS - 1 ? bf2f(cs[static_cast<size_t>(at) * C + c])
                                      : bf2f(qkv[static_cast<size_t>(at - (TAPS - 1)) * C + c]);
        const float wv = (flags & 1) ? static_cast<const float*>(cw)[c * TAPS + tap]
                                     : bf2f(static_cast<const uint16_t*>(cw)[c * TAPS + tap]);
        acc = __fadd_rn(acc, __fmul_rn(wv, x));
      }
      const float conv = (flags & 8) ? rbf(acc) : acc;
      const float act = rbf(gdn_silu(conv));
      if (t < DK) qs[t] = act;
      else if (t < 2 * DK) ks[t - DK] = act;
      else vs[t - 2 * DK] = act;
    }
    __syncthreads();
    if (warp < 2 && !(kCommit && warp == 0)) {
      float* xv = warp == 0 ? qs : ks;
      float v4[4], ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v4[i] = xv[lane * 4 + i];
        ss = __fadd_rn(ss, __fmul_rn(v4[i], v4[i]));
      }
      ss = warp_sum(ss);
      float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
      if (warp == 0) inv = __fmul_rn(inv, __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(DK))));
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) xv[lane * 4 + i] = __fmul_rn(v4[i], inv);
    } else if (warp == 2 && lane == 0) {
      const float bv = bf2f(bp[static_cast<size_t>(r) * NV + hv]);
      const float av = bf2f(ap[static_cast<size_t>(r) * NV + hv]);
      gates[0] = expf(-__fmul_rn(expf(a_log[hv]), gdn_softplus(__fadd_rn(av, dt_bias[hv]))));
      gates[1] = rbf(gdn_sigmoid(bv));
    }
    __syncthreads();
    const float g = gates[0], beta = gates[1];
    float kk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) kk[i] = ks[lane * 4 + i];
    gdn_update(s, kk, vs, warp, g, beta);
    if constexpr (!kCommit) {  // output (the commit replay only needs the state)
      float qq[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) qq[i] = qs[lane * 4 + i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o = __fadd_rn(o, __fmul_rn(s[j][i], qq[i]));
        o = warp_sum(o);
        if (lane == 0) ys[warp * 4 + j] = rbf(o);
      }
      __syncthreads();
      if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float yv = ys[lane * 4 + i];
          ss = __fadd_rn(ss, __fmul_rn(yv, yv));
        }
        ss = warp_sum(ss);
        if (lane == 0) rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(DV)), eps)));
      }
      __syncthreads();
      if (t < DV) {
        const float nw =
            (flags & 2) ? static_cast<const float*>(norm_w)[t] : bf2f(static_cast<const uint16_t*>(norm_w)[t]);
        const float weighted = __fmul_rn(rbf(__fmul_rn(ys[t], rinv)), nw);
        const float yn = (flags & 4) ? weighted : rbf(weighted);
        const float zv = bf2f(zp[static_cast<size_t>(r) * NV * DV + hv * DV + t]);
        const float o = rbf(__fmul_rn(yn, gate_sigmoid ? gdn_sigmoid(zv) : gdn_silu(zv)));
        out[static_cast<size_t>(r) * NV * DV + hv * DV + t] = f2bf(o);
      }
      if (state_hist != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i)
            state_hist[static_cast<size_t>(r) * hist_stride + sbase + static_cast<size_t>(warp * 4 + j) * DK + lane * 4 +
                       i] = s[j][i];
      }
    }
    __syncthreads();  // ks / vs / gates / ys are rewritten by the next row
  }
  if (state_out == nullptr) return;  // read-only verify
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) state_out[sbase + static_cast<size_t>(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
}

// Advances the conv tail by `rows` inputs; each thread owns one channel.
// drows (optional): the row count is clamp(*drows, 0, rows) (verify commit).
__global__ void __launch_bounds__(256) gdn_conv_tail_kernel(const uint16_t* __restrict__ qkv, uint16_t* tail, int rows,
                                                            int C, const int32_t* __restrict__ drows,
                                                            uint16_t* const* tails_tab) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  if (tails_tab) {  // multi-slot decode: slot = blockIdx.y advances its own tail by one row
    qkv += static_cast<size_t>(blockIdx.y) * C;
    tail = tails_tab[blockIdx.y];
    rows = 1;
  }
  if (drows) {
    const int acc = *drows;
    rows = acc < 0 ? 0 : (acc > rows ? rows : acc);
  }
  uint16_t old[TAPS - 1], nv[TAPS - 1];
#pragma unroll
  for (int i = 0; i < TAPS - 1; ++i) old[i] = tail[static_cast<size_t>(i) * C + c];
#pragma unroll
  for (int i = 0; i < TAPS - 1; ++i) {
    const int src = rows + i;
    nv[i] = src < TAPS - 1 ? old[src] : qkv[static_cast<size_t>(src - (TAPS - 1)) * C + c];
  }
#pragma unroll
  for (int i = 0; i < TAPS - 1; ++i) tail[static_cast<size_t>(i) * C + c] = nv[i];
}

// =============================================================================================
// Chunked (WY) Gated DeltaNet prefill, chunk = 64 tokens (see launch_gdn_prefill).
//   1. gdn_pf_chunk_kernel (chunks, NV): for one chunk and value head, conv1d + SiLU + L2 norm of
//      q / k and v, log decay and beta for the chunk's rows (gdn_kernel's arithmetic), then
//      A = strictly-lower beta_t exp(G_t - G_s) k_t.k_s, the decayed intra-chunk scores P, and the
//      forward substitution (I + A) [W | U] = [beta exp(G) K | beta V] (one thread per column).
//      Every chunk is independent, so this runs fully parallel.
//   2. gdn_pf_scan_kernel (128 / 32, NV): the sequential pass over chunks with a 32 x 128 state
//      slice per CTA (value rows are independent in the delta rule); the four slices of a head are
//      adjacent in launch order so they share the head's operands in L2.
//   3. gdn_pf_out_kernel (rows, NV): output RMSNorm + gate (as gdn_kernel), then the conv tail.
// =============================================================================================
constexpr int kPfC = 64;          // chunk length
constexpr int kPfThreads = 512;      // chunk kernel: 16 warps (one CTA per SM)
constexpr int kPfScanThreads = 256;  // scan kernel
constexpr int kPfVs = 32;         // value rows per scan CTA
constexpr int kPfLdT = kPfC + 4;  // k-major [DK][kPfLdT] smem row stride (16-byte aligned rows)

// Workspace (FP32).  cb = chunk * NV + hv (per value head), kb = chunk * NK + hk (per key head).
struct GdnPfWs {
  float* W;     // [cb][DK][C]       W^T
  float* U;     // [cb][C][DV]
  float* P;     // [cb][C(s)][C(t)]  (q_t . k_s) exp(G_t - G_s) for s <= t, else 0
  float* dec;   // [cb][2][C]        exp(G_t), exp(G_L - G_t)
  float* eL;    // [cb]              exp(G_L)
  float* QT;    // [kb][DK][C]       normed q (1/sqrt(DK) folded in), k-major
  float* K;     // [kb][C][DK]       normed k, token-major
  float* o;     // [rows, NV, DV]
};

GdnPfWs gdn_pf_carve(void* base, size_t* bytes, int rows, int NK, int NV) {
  Carver cv{static_cast<char*>(base)};
  const size_t R = static_cast<size_t>(rows), nc = static_cast<size_t>((rows + kPfC - 1) / kPfC);
  const size_t vb = nc * NV * kPfC, kb = nc * NK * kPfC;
  GdnPfWs w;
  w.W = cv.take<float>(vb * DK);
  w.U = cv.take<float>(vb * DV);
  w.P = cv.take<float>(vb * kPfC);
  w.dec = cv.take<float>(vb * 2);
  w.eL = cv.take<float>(nc * NV);
  w.QT = cv.take<float>(kb * DK);
  w.K = cv.take<float>(kb * DK);
  w.o = cv.take<float>(R * NV * DV);
  if (bytes) *bytes = cv.off;
  return w;
}

__device__ __forceinline__ float4 ld4s(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void fma4x4(float (&acc)[4][4], const float4 a, const float4 b) {
  const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
}

struct GdnPfArgs {
  const uint16_t* qkv;
  const uint16_t* b;
  const uint16_t* a;
  const uint16_t* cs;  // conv tail (before this launch)
  const void* cw;
  const float* a_log;
  const float* dt_bias;
  int rows, NK, NV, flags;
};

// conv1d + SiLU of 4 consecutive channels (chan0 .. chan0+3, smem rows c0 .. c0+3 of X, k-major)
// for rows r0 .. r0 + NR - 1 of the chunk (absolute row t0 + r), sliding the 4-tap window; rows
// >= cc are zero.  kNorm: then the L2 norm of the 128-channel row over the warp (gdn_kernel's
// order: per-lane ((v0^2 + v1^2) + v2^2) + v3^2, xor butterfly), times 1/sqrt(DK) when scale_q.
template <int NR, bool kNorm>
__device__ __forceinline__ void pf_conv_rows(const GdnPfArgs& ar, float* X, int chan0, int c0, int t0, int r0,
                                             int cc, int C, bool scale_q) {
  float w[4][TAPS];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap)
      w[i][tap] = (ar.flags & 1) ? static_cast<const float*>(ar.cw)[(chan0 + i) * TAPS + tap]
                                 : bf2f(static_cast<const uint16_t*>(ar.cw)[(chan0 + i) * TAPS + tap]);
  // Inputs for absolute rows t0 + r0 - 3 .. t0 + r0 + NR - 1 (conv tail for negative rows).
  float in[NR + TAPS - 1][4];
#pragma unroll
  for (int j = 0; j < NR + TAPS - 1; ++j) {
    const int at = t0 + r0 + j;  // index into (tail ++ qkv): at < 3 -> tail row at
    const bool live = r0 + j - (TAPS - 1) < cc;
    const uint16_t* src = at < TAPS - 1 ? ar.cs + static_cast<size_t>(at) * C
                                        : ar.qkv + static_cast<size_t>(at - (TAPS - 1)) * C;
    if (live) {
      const uint2 u = *reinterpret_cast<const uint2*>(src + chan0);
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
  for (int r = 0; r < NR; ++r) {
    const int t = r0 + r;
    float v4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float acc = 0.0f;
#pragma unroll
      for (int tap = 0; tap < TAPS; ++tap) acc = __fadd_rn(acc, __fmul_rn(w[i][tap], in[r + tap][i]));
      const float conv = (ar.flags & 8) ? rbf(acc) : acc;
      v4[i] = t < cc ? rbf(gdn_silu(conv)) : 0.0f;
    }
    if constexpr (kNorm) {
      if (t < cc) {  // warp-uniform
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = __fadd_rn(ss, __fmul_rn(v4[i], v4[i]));
        ss = warp_sum(ss);
        float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
        if (scale_q) inv = __fmul_rn(inv, __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(DK))));
#pragma unroll
        for (int i = 0; i < 4; ++i) v4[i] = __fmul_rn(v4[i], inv);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) X[(c0 + i) * kPfLdT + t] = v4[i];
  }
}

// Dynamic smem: K^T, Q^T [DK][kPfLdT], A [C][C + 1], G / beta / exp(G) [C].
constexpr size_t kPfChunkSmem = sizeof(float) * (2 * DK * kPfLdT + kPfC * (kPfC + 1) + 3 * kPfC);

__global__ void __launch_bounds__(kPfThreads) gdn_pf_chunk_kernel(GdnPfArgs ar, GdnPfWs ws) {
  extern __shared__ __align__(16) float sm[];
  float* KT = sm;
  float* QT = KT + DK * kPfLdT;
  float* A = QT + DK * kPfLdT;
  float* G = A + kPfC * (kPfC + 1);
  float* bet = G + kPfC;
  float* eg = bet + kPfC;
  const int NK = ar.NK, NV = ar.NV, rows = ar.rows;
  const int C = 2 * NK * DK + NV * DV;
  const int ch = blockIdx.x, hv = blockIdx.y, ratio = NV / NK, hk = hv / ratio, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int t0 = ch * kPfC, cc = min(kPfC, rows - t0);
  // 1. conv + SiLU + L2 norm of q / k for the chunk's rows, exactly as gdn_kernel: a warp owns
  //    one of {q, k} and kPfRowsPerWarp consecutive rows; lane l owns channels 4l .. 4l+3, keeps
  //    their tap weights in registers and slides the conv window down the rows.
  {
    constexpr int kWarps = kPfThreads / 32;
    constexpr int kRowsPerWarp = 2 * kPfC / kWarps;  // q and k rows split over the warps
    const int isk = warp & 1, r0 = (warp >> 1) * kRowsPerWarp;
    float* X = isk ? KT : QT;
    const int chan0 = (isk ? NK * DK : 0) + hk * DK + lane * 4;
    pf_conv_rows<kRowsPerWarp, true>(ar, X, chan0, lane * 4, t0, r0, cc, C, isk == 0);
  }
  if (tid < kPfC) {
    const bool live = tid < cc;
    float gam = 0.0f, bt = 0.0f;  // padding rows: no decay, beta 0 (exactly neutral)
    if (live) {
      const size_t at = static_cast<size_t>(t0 + tid) * NV + hv;
      const float bv = bf2f(ar.b[at]), av = bf2f(ar.a[at]);
      gam = -__fmul_rn(expf(ar.a_log[hv]), gdn_softplus(__fadd_rn(av, ar.dt_bias[hv])));
      bt = rbf(gdn_sigmoid(bv));
    }
    G[tid] = gam;
    bet[tid] = bt;
  }
  __syncthreads();
  if (tid == 0) {  // inclusive prefix sum of the log decay, fixed order
    float acc = 0.0f;
    for (int t = 0; t < kPfC; ++t) {
      acc = __fadd_rn(acc, G[t]);
      G[t] = acc;
    }
  }
  __syncthreads();
  if (tid < kPfC) eg[tid] = expf(G[tid]);
  const size_t cb = static_cast<size_t>(ch) * NV + hv;
  // 2. A and P^T, one 4 (t) x 2 (s) tile per thread.
  {
    const int tq = (tid & 15) * 4, sq = (tid >> 4) * 2;
    float* PT = ws.P + cb * kPfC * kPfC;
    if (sq <= tq + 3) {
      float ak[4][2] = {}, aq[4][2] = {};
#pragma unroll 4
      for (int k = 0; k < DK; ++k) {
        const float4 kt = ld4s(KT + k * kPfLdT + tq), qt = ld4s(QT + k * kPfLdT + tq);
        const float2 ks = *reinterpret_cast<const float2*>(KT + k * kPfLdT + sq);
        const float kv[4] = {kt.x, kt.y, kt.z, kt.w}, qv[4] = {qt.x, qt.y, qt.z, qt.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ak[i][0] = fmaf(kv[i], ks.x, ak[i][0]);
          ak[i][1] = fmaf(kv[i], ks.y, ak[i][1]);
          aq[i][0] = fmaf(qv[i], ks.x, aq[i][0]);
          aq[i][1] = fmaf(qv[i], ks.y, aq[i][1]);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int t = tq + i, s2 = sq + j;
          const float dec = s2 <= t ? expf(G[t] - G[s2]) : 0.0f;
          A[t * (kPfC + 1) + s2] = s2 < t ? bet[t] * dec * ak[i][j] : 0.0f;
          PT[s2 * kPfC + t] = aq[i][j] * dec;
        }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          A[(tq + i) * (kPfC + 1) + sq + j] = 0.0f;
          PT[(sq + j) * kPfC + tq + i] = 0.0f;
        }
    }
  }
  // 3. Per-head decays; Q^T / K once per key head (by its first value head).
  const float gl = G[kPfC - 1];
  if (tid < kPfC) {
    ws.dec[cb * 2 * kPfC + tid] = eg[tid];
    ws.dec[cb * 2 * kPfC + kPfC + tid] = expf(gl - G[tid]);
  }
  if (tid == 0) ws.eL[cb] = expf(gl);
  if (hv % ratio == 0) {
    const size_t kb = static_cast<size_t>(ch) * NK + hk;
    float* qt = ws.QT + kb * DK * kPfC;
    float* kn = ws.K + kb * kPfC * DK;
    for (int i = tid; i < kPfC * DK; i += kPfThreads) {
      qt[i] = QT[(i / kPfC) * kPfLdT + (i % kPfC)];
      kn[i] = KT[(i % DK) * kPfLdT + (i / DK)];
    }
  }
  __syncthreads();
  // 4. V (conv + SiLU) into the Q^T buffer, k-major.
  float* VT = QT;
  {
    constexpr int kRowsPerWarp = kPfC / (kPfThreads / 32);
    pf_conv_rows<kRowsPerWarp, false>(ar, VT, 2 * NK * DK + hv * DV + lane * 4, lane * 4, t0, warp * kRowsPerWarp,
                                      cc, C, false);
  }
  __syncthreads();
  // 5. Forward substitution for column `tid` of [beta exp(G) K | beta V].
  if (tid < DK + DV) {
    float x[kPfC];
    const bool kcol = tid < DK;
    const int col = kcol ? tid : tid - DK;
    const float* src = (kcol ? KT : VT) + col * kPfLdT;
#pragma unroll
    for (int t4 = 0; t4 < kPfC; t4 += 4) {
      const float4 v4 = ld4s(src + t4);
      const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int t = t4 + u;
        const float* arow = A + t * (kPfC + 1);
        float p[4] = {kcol ? bet[t] * eg[t] * vv[u] : bet[t] * vv[u], 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s2 = 0; s2 < t; ++s2) p[s2 & 3] = fmaf(-arow[s2], x[s2], p[s2 & 3]);
        x[t] = (p[0] + p[1]) + (p[2] + p[3]);
      }
    }
    if (kcol) {
      float4* dst = reinterpret_cast<float4*>(ws.W + cb * kPfC * DK + static_cast<size_t>(col) * kPfC);
#pragma unroll
      for (int t = 0; t < kPfC / 4; ++t) dst[t] = make_float4(x[4 * t], x[4 * t + 1], x[4 * t + 2], x[4 * t + 3]);
    } else {
      float* dst = ws.U + cb * kPfC * DV + col;
#pragma unroll
      for (int t = 0; t < kPfC; ++t) dst[t * DV] = x[t];
    }
  }
}

// Dynamic smem: S^T [DK][kPfVs], two stage buffers [C * DK], Vn [C][kPfVs], decays [2][C].
constexpr size_t kPfScanSmem = sizeof(float) * (DK * kPfVs + 2 * kPfC * DK + kPfC * kPfVs + 2 * kPfC);

// Stage i of the scan: chunk i / 3, operand W^T (per value head), Q^T, K (per key head).
__device__ __forceinline__ void pf_issue(float* dst, const GdnPfWs& ws, int NK, int NV, int hv, int stage) {
  const int ch = stage / 3, which = stage % 3;
  const float* src;
  if (which == 0) src = ws.W + (static_cast<size_t>(ch) * NV + hv) * kPfC * DK;
  else src = (which == 1 ? ws.QT : ws.K) + (static_cast<size_t>(ch) * NK + hv / (NV / NK)) * kPfC * DK;
#pragma unroll
  for (int i = 0; i < kPfC * DK / 4 / kPfScanThreads; ++i) {
    const int e = (i * kPfScanThreads + threadIdx.x) * 4;
    cp_async16(dst + e, src + e);
  }
  cp_async_commit();
}

__global__ void __launch_bounds__(kPfScanThreads) gdn_pf_scan_kernel(GdnPfWs ws, float* state, int rows, int NK,
                                                                 int NV) {
  extern __shared__ __align__(16) float sm[];
  float* ST = sm;                      // ST[k * kPfVs + j] = S[jb + j][k]
  float* const Bf0 = ST + DK * kPfVs;  // stage buffer b at Bf0 + b * kPfC * DK
  float* Vn = Bf0 + 2 * kPfC * DK;     // Vn[t * kPfVs + j]
  float* dc = Vn + kPfC * kPfVs;       // exp(G_t), exp(G_L - G_t) of the current chunk
  const int jb = blockIdx.x * kPfVs, hv = blockIdx.y, tid = threadIdx.x;
  const int nchunks = (rows + kPfC - 1) / kPfC, nstages = 3 * nchunks;
  pf_issue(Bf0, ws, NK, NV, hv, 0);
  float* st = state + static_cast<size_t>(hv) * DV * DK;
  for (int i = tid; i < kPfVs * DK; i += kPfScanThreads) {
    const int jj = i / DK, k = i % DK;
    ST[k * kPfVs + jj] = st[static_cast<size_t>(jb + jj) * DK + k];
  }
  // Tiles: (t, j) outputs 4 x 2 per thread; S update 4 (k) x 4 (j) per thread.
  const int tq = (tid & 15) * 4, jq = (tid >> 4) * 2;
  const int kq = (tid & 31) * 4, jr = (tid >> 5) * 4;
  for (int stage = 0; stage < nstages; ++stage) {
    const int ch = stage / 3, which = stage % 3;
    const int t0 = ch * kPfC, cc = min(kPfC, rows - t0);
    const size_t cb = static_cast<size_t>(ch) * NV + hv;
    if (which == 0 && tid < 2 * kPfC) dc[tid] = __ldg(ws.dec + cb * 2 * kPfC + tid);  // read after the barrier
    if (stage + 1 < nstages) {
      pf_issue(Bf0 + ((stage + 1) & 1) * kPfC * DK, ws, NK, NV, hv, stage + 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();  // stage data (and the previous stage's Vn / S writes) visible to all
    const float* Buf = Bf0 + (stage & 1) * kPfC * DK;
    if (which == 0) {  // V_new = U - W S^T
      float acc[4][2] = {};
#pragma unroll 8
      for (int k = 0; k < DK; ++k) {
        const float4 w4 = ld4s(Buf + k * kPfC + tq);
        const float2 s2 = *reinterpret_cast<const float2*>(ST + k * kPfVs + jq);
        const float wv[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[i][0] = fmaf(wv[i], s2.x, acc[i][0]);
          acc[i][1] = fmaf(wv[i], s2.y, acc[i][1]);
        }
      }
      const float* U = ws.U + cb * kPfC * DV;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 u2 = __ldg(reinterpret_cast<const float2*>(U + (tq + i) * DV + jb + jq));
        *reinterpret_cast<float2*>(Vn + (tq + i) * kPfVs + jq) = make_float2(u2.x - acc[i][0], u2.y - acc[i][1]);
      }
    } else if (which == 1) {  // O = exp(G) (Q S^T) + P V_new
      float acc[4][2] = {};
#pragma unroll 8
      for (int k = 0; k < DK; ++k) {
        const float4 q4 = ld4s(Buf + k * kPfC + tq);
        const float2 s2 = *reinterpret_cast<const float2*>(ST + k * kPfVs + jq);
        const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[i][0] = fmaf(qv[i], s2.x, acc[i][0]);
          acc[i][1] = fmaf(qv[i], s2.y, acc[i][1]);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[i][0] *= dc[tq + i];
        acc[i][1] *= dc[tq + i];
      }
      const float4* PT = reinterpret_cast<const float4*>(ws.P + cb * kPfC * kPfC + tq);
#pragma unroll 8
      for (int s2i = 0; s2i < kPfC; ++s2i) {
        const float4 p4 = __ldg(PT + s2i * (kPfC / 4));
        const float2 v2 = *reinterpret_cast<const float2*>(Vn + s2i * kPfVs + jq);
        const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[i][0] = fmaf(pv[i], v2.x, acc[i][0]);
          acc[i][1] = fmaf(pv[i], v2.y, acc[i][1]);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (tq + i < cc) {
          float* dst = ws.o + (static_cast<size_t>(t0 + tq + i) * NV + hv) * DV + jb + jq;
          *reinterpret_cast<float2*>(dst) = make_float2(acc[i][0], acc[i][1]);
        }
      }
    } else {  // S <- exp(G_L) S + V_new^T (exp(G_L - G) K)
      float acc[4][4] = {};
#pragma unroll 8
      for (int s2i = 0; s2i < kPfC; ++s2i) {
        const float d = dc[kPfC + s2i];
        float4 v4 = ld4s(Vn + s2i * kPfVs + jr);
        v4 = make_float4(v4.x * d, v4.y * d, v4.z * d, v4.w * d);
        fma4x4(acc, ld4s(Buf + s2i * DK + kq), v4);
      }
      const float el = __ldg(ws.eL + cb);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float4* p = reinterpret_cast<float4*>(ST + (kq + i) * kPfVs + jr);
        const float4 o4 = *p;
        *p = make_float4(fmaf(el, o4.x, acc[i][0]), fmaf(el, o4.y, acc[i][1]), fmaf(el, o4.z, acc[i][2]),
                         fmaf(el, o4.w, acc[i][3]));
      }
    }
    __syncthreads();  // everyone is done with Bf[stage & 1] (and dc) before they are refilled
  }
  for (int i = tid; i < kPfVs * DK; i += kPfScanThreads) {
    const int jj = i / DK, k = i % DK;
    st[static_cast<size_t>(jb + jj) * DK + k] = ST[k * kPfVs + jj];
  }
}

// gdn_kernel's output stage: ys = bf16(o), RMSNorm over DV, weight, gate.
__global__ void __launch_bounds__(DV) gdn_pf_out_kernel(const float* __restrict__ o, const uint16_t* __restrict__ zp,
                                                        const void* __restrict__ norm_w, float eps,
                                                        uint16_t* __restrict__ out, int NV, int gate_sigmoid,
                                                        int flags) {
  __shared__ float ys[DV];
  __shared__ float rinv;
  const int r = blockIdx.x, hv = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const size_t at = static_cast<size_t>(r) * NV * DV + static_cast<size_t>(hv) * DV + t;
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
    if (lane == 0) rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(DV)), eps)));
  }
  __syncthreads();
  const float nw = (flags & 2) ? static_cast<const float*>(norm_w)[t] : bf2f(static_cast<const uint16_t*>(norm_w)[t]);
  const float weighted = __fmul_rn(rbf(__fmul_rn(ys[t], rinv)), nw);
  const float yn = (flags & 4) ? weighted : rbf(weighted);
  const float zv = bf2f(zp[at]);
  out[at] = f2bf(rbf(__fmul_rn(yn, gate_sigmoid ? gdn_sigmoid(zv) : gdn_silu(zv))));
}

// =============================================================================================
// QSA (indexed sparse attention)
// =============================================================================================
constexpr int kQsaMaxHeadDim = 512;
constexpr int kQsaMaxIndexDim = 256;

struct QsaWs {
  uint16_t* qn;    // [rows, heads, D]
  uint16_t* iq;    // [rows, index_heads, ID]
  float* scores;   // [rows, max_blocks]
  int32_t* sel;    // [rows, budget]
  int32_t* cnt;    // [rows]
  float* probs;    // [rows, heads, max_attend]
};

inline int qsa_max_blocks(int max_ctx, const QsaConfig& c) {
  return c.budget > 0 ? (max_ctx + c.compress_ratio - 1) / c.compress_ratio : 1;
}
inline int qsa_max_attend(int max_ctx, const QsaConfig& c) { return c.budget > 0 ? c.budget : max_ctx; }

QsaWs qsa_carve(void* base, size_t* bytes, int rows, int max_ctx, const QsaConfig& c) {
  Carver cv{static_cast<char*>(base)};
  QsaWs w;
  w.qn = cv.take<uint16_t>(static_cast<size_t>(rows) * c.heads * c.head_dim);
  w.iq = cv.take<uint16_t>(static_cast<size_t>(rows) * (c.index_heads > 0 ? c.index_heads : 1) * c.index_head_dim);
  w.scores = cv.take<float>(static_cast<size_t>(rows) * qsa_max_blocks(max_ctx, c));
  w.sel = cv.take<int32_t>(static_cast<size_t>(rows) * (c.budget > 0 ? c.budget : 1));
  w.cnt = cv.take<int32_t>(static_cast<size_t>(rows));
  w.probs = cv.take<float>(static_cast<size_t>(rows) * c.heads * qsa_max_attend(max_ctx, c));
  if (bytes) *bytes = cv.off;
  return w;
}

struct QsaPrepArgs {
  const uint16_t* q_gate;
  const uint16_t* k_new;
  const uint16_t* v_new;
  const uint16_t* index_qk;
  const uint16_t* q_norm_w;
  const uint16_t* k_norm_w;
  const uint16_t* iq_norm_w;
  const uint16_t* ik_norm_w;
  uint16_t* k_cache;
  uint16_t* v_cache;
  uint16_t* ik_cache;
  uint16_t* qn;
  uint16_t* iq;
  const int32_t* dpos;  // when set, the step position is *dpos (graph decode) instead of pos0
  const int32_t* mrope_pos;     // optional [rows, 3] (t, h, w) for interleaved 3D mRoPE prefill
  const int32_t* d_rope_delta;  // optional device scalar added to pos for post-image decode RoPE
  // Multi-slot decode (kc_tab != nullptr): row r uses the caches kc_tab[r] / vc_tab[r] / ikc_tab[r]
  // at position dpos[r].
  uint16_t* const* kc_tab;
  uint16_t* const* vc_tab;
  uint16_t* const* ikc_tab;
  int pos0, max_ctx;
  int H, KV, D, rot, IH, ID;
  float theta, eps;
  int centered;
};

// Absolute position of row r: pos0 + r, or *dpos + r for device-position (graph) launches.
__device__ __forceinline__ int qsa_pos(const int32_t* dpos, int pos0, int r) { return (dpos ? *dpos : pos0) + r; }
// batched: dpos is a per-row position array (multi-slot decode).
__device__ __forceinline__ int qsa_row_pos(const int32_t* dpos, int pos0, int r, int batched) {
  return batched ? dpos[r] : qsa_pos(dpos, pos0, r);
}

__device__ __forceinline__ float qsa_norm_apply(float x, float rinv, const uint16_t* w, int d, int centered) {
  const float n = __fmul_rn(x, rinv);
  if (!w) return rbf(n);
  if (centered) return rbf(__fmul_rn(n, __fadd_rn(1.0f, bf2f(w[d]))));
  return rbf(__fmul_rn(rbf(n), bf2f(w[d])));
}

// One block per (slot, row): slots = q heads, k heads, v heads, indexer q heads, indexer k.
__global__ void __launch_bounds__(256) qsa_prep_kernel(QsaPrepArgs a) {
  __shared__ float sm[kQsaMaxHeadDim];
  __shared__ float scratch[32];
  const int slot = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const bool batched = a.kc_tab != nullptr;
  const int pos = qsa_row_pos(a.dpos, a.pos0, r, batched);
  if (pos < 0 || pos >= a.max_ctx) return;  // device-position launch out of range: write nothing
  uint16_t* const k_cache = batched ? a.kc_tab[r] : a.k_cache;
  uint16_t* const v_cache = batched ? a.vc_tab[r] : a.v_cache;
  uint16_t* const ik_cache = batched ? (a.ikc_tab ? a.ikc_tab[r] : nullptr) : a.ik_cache;
  const uint16_t* src;
  const uint16_t* nw = nullptr;
  uint16_t* dst;
  int width = a.D;
  bool norm = true, rope = false;
  if (slot < a.H) {
    src = a.q_gate + (static_cast<long long>(r) * a.H + slot) * 2 * a.D;
    nw = a.q_norm_w;
    dst = a.qn + (static_cast<long long>(r) * a.H + slot) * a.D;
    rope = true;
  } else if (slot < a.H + a.KV) {
    const int kvh = slot - a.H;
    src = a.k_new + (static_cast<long long>(r) * a.KV + kvh) * a.D;
    nw = a.k_norm_w;
    dst = k_cache + (static_cast<long long>(kvh) * a.max_ctx + pos) * a.D;
    rope = true;
  } else if (slot < a.H + 2 * a.KV) {
    const int kvh = slot - a.H - a.KV;
    src = a.v_new + (static_cast<long long>(r) * a.KV + kvh) * a.D;
    dst = v_cache + (static_cast<long long>(kvh) * a.max_ctx + pos) * a.D;
    norm = false;
  } else if (slot < a.H + 2 * a.KV + a.IH) {
    const int ih = slot - a.H - 2 * a.KV;
    src = a.index_qk + (static_cast<long long>(r) * (a.IH + 1) + ih) * a.ID;
    nw = a.iq_norm_w;
    dst = a.iq + (static_cast<long long>(r) * a.IH + ih) * a.ID;
    width = a.ID;
  } else {
    src = a.index_qk + (static_cast<long long>(r) * (a.IH + 1) + a.IH) * a.ID;
    nw = a.ik_norm_w;
    dst = ik_cache + static_cast<long long>(pos) * a.ID;
    width = a.ID;
  }
  if (!norm) {
    for (int d = t; d < width; d += blockDim.x) dst[d] = src[d];
    return;
  }
  float ss = 0.0f;
  for (int d = t; d < width; d += blockDim.x) {
    const float v = bf2f(src[d]);
    ss = __fmaf_rn(v, v, ss);
  }
  ss = block_sum_serial(ss, scratch);
  const float rinv = rms_scale(ss, width, a.eps);
  for (int d = t; d < width; d += blockDim.x) sm[d] = qsa_norm_apply(bf2f(src[d]), rinv, nw, d, a.centered);
  __syncthreads();
  const int half = a.rot / 2;
  const int32_t rope_delta = a.d_rope_delta ? *a.d_rope_delta : 0;
  for (int d = t; d < width; d += blockDim.x) {
    float y = sm[d];
    if (rope && d < a.rot) {
      const int i = d < half ? d : d - half;
      const int32_t rpos = a.mrope_pos ? a.mrope_pos[r * 3 + (i % 3)] : (pos + rope_delta);
      const float inv_freq = __fdiv_rn(1.0f, powf(a.theta, __fdiv_rn(static_cast<float>(2 * i), static_cast<float>(a.rot))));
      const float ang = __fmul_rn(static_cast<float>(rpos), inv_freq);
      const float cv = rbf(cosf(ang)), sv = rbf(sinf(ang));
      const float partner = d < half ? -sm[d + half] : sm[d - half];
      y = rbf(__fadd_rn(rbf(__fmul_rn(y, cv)), rbf(__fmul_rn(partner, sv))));
    }
    dst[d] = f2bf(y);
  }
}

__device__ __forceinline__ bool qsa_dense(int pos, int budget) { return budget <= 0 || pos + 1 <= budget; }

// One warp per (indexer block, row).
__global__ void __launch_bounds__(256) qsa_score_kernel(const uint16_t* __restrict__ iq, const uint16_t* __restrict__ ikc,
                                                        float* __restrict__ scores, int max_blocks,
                                                        const int32_t* __restrict__ dpos, int pos0, int max_ctx,
                                                        int budget, int C, int IH, int ID,
                                                        const uint16_t* const* ikc_tab) {
  const int r = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pos = qsa_row_pos(dpos, pos0, r, ikc_tab != nullptr);
  if (ikc_tab) ikc = ikc_tab[r];
  if (pos < 0 || pos >= max_ctx || qsa_dense(pos, budget)) return;
  const int nb = pos / C + 1;
  const int b = blockIdx.x * 8 + warp;
  if (b >= nb) return;
  constexpr int kPer = kQsaMaxIndexDim / 32;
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

// Larger score -> larger key; NaN -> 0 (lowest); +0 == -0.
__device__ __forceinline__ uint32_t order_key(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0u;
  if ((u & 0x7fffffffu) == 0u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive block scan of ints (blockDim.x a multiple of 32, <= 1024).
__device__ __forceinline__ int block_excl_scan(int v, int* wsum, int& total) {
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

// Exact top-(budget / C) block selection by 4-pass radix select; ties -> lower block index.
__global__ void __launch_bounds__(1024) qsa_select_kernel(const float* __restrict__ scores, int max_blocks,
                                                          int32_t* __restrict__ sel, int32_t* __restrict__ cnt,
                                                          const int32_t* __restrict__ dpos, int pos0, int max_ctx,
                                                          int budget, int C, int batched) {
  __shared__ unsigned hist[256];
  __shared__ int wsum[32];
  __shared__ unsigned s_prefix, s_mask;
  __shared__ int s_need;
  const int r = blockIdx.x, tid = threadIdx.x;
  const int pos = qsa_row_pos(dpos, pos0, r, batched);
  if (pos < 0 || pos >= max_ctx) {
    if (tid == 0) cnt[r] = 0;
    return;
  }
  if (qsa_dense(pos, budget)) {
    if (tid == 0) cnt[r] = pos + 1;
    return;
  }
  const int nb = pos / C + 1, K = budget / C;
  const float* sc = scores + static_cast<long long>(r) * max_blocks;
  auto key_of = [&](int b) -> uint32_t { return b == nb - 1 ? 0xffffffffu : order_key(sc[b]); };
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
    const uint32_t k = b < nb ? key_of(b) : 0u;
    const int eq = (b < nb && k == T) ? 1 : 0;
    int tot_eq = 0, tot_sel = 0;
    const int eq_rank = carry_eq + block_excl_scan(eq, wsum, tot_eq);
    const int s = (b < nb && (k > T || (eq && eq_rank < take_eq))) ? 1 : 0;
    const int idx = carry_sel + block_excl_scan(s, wsum, tot_sel);
    if (s) {
      for (int i = 0; i < C; ++i) {
        const int tok = b * C + i;
        out[idx * C + i] = tok <= pos ? tok : -1;
      }
    }
    carry_eq += tot_eq;
    carry_sel += tot_sel;
  }
  // The block holding pos is the last selected one; only its tail can be past pos.
  if (tid == 0) cnt[r] = (K - 1) * C + pos % C + 1;
}

// One block per (head, row): scores -> softmax -> P·V, then the sigmoid output gate.
__global__ void __launch_bounds__(256) qsa_attn_kernel(const uint16_t* __restrict__ qn, const uint16_t* __restrict__ q_gate,
                                                       const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                                                       const int32_t* __restrict__ sel, const int32_t* __restrict__ cnt,
                                                       float* probs, uint16_t* __restrict__ out,
                                                       const int32_t* __restrict__ dpos, int pos0, int max_ctx,
                                                       int budget, int max_attend, int H, int KV, int D,
                                                       uint16_t* const* kc_tab, uint16_t* const* vc_tab) {
  __shared__ float qs[kQsaMaxHeadDim];
  __shared__ float scratch[32];
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int warps = blockDim.x >> 5;
  const int pos = qsa_row_pos(dpos, pos0, r, kc_tab != nullptr);
  if (kc_tab) {
    kc = kc_tab[r];
    vc = vc_tab[r];
  }
  if (pos < 0 || pos >= max_ctx) {
    for (int d = t; d < D; d += blockDim.x) out[(static_cast<long long>(r) * H + h) * D + d] = 0;
    return;
  }
  const bool dense = qsa_dense(pos, budget);
  const int n = dense ? pos + 1 : cnt[r];
  const int32_t* tl = sel + static_cast<long long>(r) * (budget > 0 ? budget : 1);
  for (int d = t; d < D; d += blockDim.x) qs[d] = bf2f(qn[(static_cast<long long>(r) * H + h) * D + d]);
  __syncthreads();
  const int kvh = h / (H / KV);
  const uint16_t* kb = kc + static_cast<long long>(kvh) * max_ctx * D;
  const uint16_t* vb = vc + static_cast<long long>(kvh) * max_ctx * D;
  float* pr = probs + (static_cast<long long>(r) * H + h) * max_attend;
  const float scale = __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(D)));
  float lmax = -__int_as_float(0x7f800000);
  for (int j = warp; j < n; j += warps) {
    const int tok = dense ? j : tl[j];
    const uint16_t* krow = kb + static_cast<long long>(tok) * D;
    const bool vec = aligned_to(krow, 16);
    float dot = 0.0f;
    for (int d = lane * 8; d < D; d += 256) {
      float kf[8];
      load_bf16x8(krow + d, vec, kf);
#pragma unroll
      for (int i = 0; i < 8; ++i) dot = __fmaf_rn(qs[d + i], kf[i], dot);
    }
    dot = warp_sum(dot);
    const float sv = __fmul_rn(dot, scale);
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
  const long long grow = static_cast<long long>(r) * H * 2 * D + static_cast<long long>(h) * 2 * D + D;
  for (int d = t; d < D; d += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < n; ++j) {
      const int tok = dense ? j : tl[j];
      acc = __fmaf_rn(pr[j], bf2f(vb[static_cast<long long>(tok) * D + d]), acc);
    }
    const float o = rbf(__fdiv_rn(acc, total));
    const float sg = rbf(hc_sigmoid(bf2f(q_gate[grow + d])));
    out[(static_cast<long long>(r) * H + h) * D + d] = f2bf(__fmul_rn(o, sg));
  }
}

// =============================================================================================
// PLE
// =============================================================================================
__global__ void __launch_bounds__(128) ple_gather_kernel(const int32_t* __restrict__ ngram, PleTable tb,
                                                         uint16_t* __restrict__ emb) {
  __shared__ long long s_index;
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  if (t == 0) {
    int n = tb.head_order[h];
    n = n < 1 ? 1 : (n > tb.max_n ? tb.max_n : n);
    unsigned long long mix = 0ull;
    for (int i = 0; i < n; ++i)
      mix ^= static_cast<unsigned long long>(static_cast<long long>(ngram[static_cast<long long>(r) * tb.max_n + i])) *
             static_cast<unsigned long long>(tb.multipliers[i]);
    const long long v = tb.vocab_sizes[h];
    long long rem = static_cast<long long>(mix) % v;
    if (rem < 0) rem += v;
    s_index = tb.offsets[h] + rem;
  }
  __syncthreads();
  const long long index = s_index;
  const long long shard = index / tb.rows_per_shard, row = index - shard * tb.rows_per_shard;
  uint16_t* dst = emb + (static_cast<long long>(r) * tb.heads + h) * tb.head_dim;
  const bool ok = index >= 0 && shard < tb.n_shards;
  const uint8_t* w = ok ? tb.shard_weight[shard] + row * (tb.head_dim / 2) : nullptr;
  const uint8_t* s = ok ? tb.shard_scale[shard] + row * (tb.head_dim / 16) : nullptr;
  const float gs = ok ? tb.shard_global_scale[shard] : 0.0f;
  for (int d = t; d < tb.head_dim; d += blockDim.x) {
    if (!ok) {
      dst[d] = 0;
      continue;
    }
    const uint32_t code = (static_cast<uint32_t>(w[d >> 1]) >> ((d & 1) * 4)) & 15u;
    const float v = __fmul_rn(__fmul_rn(fp4_to_f(code), e4m3_to_f(s[d >> 4])), gs);
    dst[d] = f2bf(v);
  }
}

// qwen4_ple_gate with separate key / value buffers.
__global__ void __launch_bounds__(512) ple_gate_kernel(const uint16_t* __restrict__ KEYS, const uint16_t* __restrict__ VALS,
                                                       const uint16_t* __restrict__ H, const float* __restrict__ NK,
                                                       const float* __restrict__ NQ, uint16_t* __restrict__ GATED,
                                                       float* __restrict__ PSS, float eps, int D, int S) {
  __shared__ float scratch[32];
  const int r = blockIdx.x;
  const float fd = static_cast<float>(D);
  for (int s = 0; s < S; ++s) {
    const long long row = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D;
    float kss = 0.0f, qss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      const float kv = bf2f(KEYS[row + d]), hv = bf2f(H[row + d]);
      kss = __fmaf_rn(kv, kv, kss);
      qss = __fmaf_rn(hv, hv, qss);
    }
    kss = block_sum_serial(kss, scratch);
    qss = block_sum_serial(qss, scratch);
    const float krinv = rms_scale(kss, D, eps);
    const float qrinv = rms_scale(qss, D, eps);
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      const float kn = rbf(__fmul_rn(__fmul_rn(bf2f(KEYS[row + d]), krinv), NK[s * D + d]));
      const float qn = rbf(__fmul_rn(__fmul_rn(bf2f(H[row + d]), qrinv), NQ[s * D + d]));
      dot = __fadd_rn(dot, rbf(__fmul_rn(kn, qn)));
    }
    dot = block_sum_serial(dot, scratch);
    float gate = rbf(__fdiv_rn(rbf(dot), __fsqrt_rn(fd)));
    const float mag = __fsqrt_rn(fmaxf(fabsf(gate), 1e-6f));
    gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
    const float sg = bsig(gate);
    float gss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      const float gv = rbf(__fmul_rn(sg, bf2f(VALS[static_cast<long long>(r) * D + d])));
      GATED[row + d] = f2bf(gv);
      gss = __fmaf_rn(gv, gv, gss);
    }
    gss = block_sum_serial(gss, scratch);
    if (threadIdx.x == 0) PSS[static_cast<long long>(r) * S + s] = gss;
  }
}

// qwen4_ple_conv.
__global__ void __launch_bounds__(256) ple_conv_kernel(const uint16_t* __restrict__ GATED, const float* __restrict__ PSS,
                                                       const float* __restrict__ NC, const uint16_t* __restrict__ TAIL,
                                                       const float* __restrict__ CW, const uint16_t* Hin, uint16_t* HOUT,
                                                       uint16_t* __restrict__ NROW, float eps, int D, int S, int taps,
                                                       int dil, uint16_t* const* tail_tab) {
  int r = blockIdx.y;
  const int w = S * D, nt = (taps - 1) * dil;
  if (tail_tab) {  // multi-slot decode: slot r is a one-row launch on its own tail
    const long long off = static_cast<long long>(r) * w;
    GATED += off;
    PSS += static_cast<long long>(r) * S;
    TAIL = tail_tab[r];
    Hin += off;
    HOUT += off;
    NROW += off;
    r = 0;
  }
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= w) return;
  const int s = e / D;
  const float fd = static_cast<float>(D);
  float acc = 0.0f;
  for (int t = 0; t < taps; ++t) {
    const int at = r + t * dil;
    float xv;
    if (at < nt) {
      xv = bf2f(TAIL[static_cast<long long>(at) * w + e]);
    } else {
      const int rr = at - nt;
      const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[rr * S + s], fd), eps)));
      xv = rbf(__fmul_rn(__fmul_rn(bf2f(GATED[static_cast<long long>(rr) * w + e]), rinv), NC[e]));
    }
    acc = __fmaf_rn(CW[static_cast<long long>(e) * taps + t], xv, acc);
  }
  const float act = bsilu(rbf(acc));
  const long long at = static_cast<long long>(r) * w + e;
  const float g = bf2f(GATED[at]);
  const float ple = rbf(__fadd_rn(g, act));
  HOUT[at] = f2bf(__fadd_rn(bf2f(Hin[at]), ple));
  const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[r * S + s], fd), eps)));
  NROW[at] = f2bf(__fmul_rn(__fmul_rn(g, rinv), NC[e]));
}

// tail[i] = (tail ++ nrow)[rows + i]; ascending i never overwrites a still-needed entry.
// Commit form (drows set): rows = clamp(*drows, 0, rows), and when hist is set, thread 0 also
// pushes tokens[0 .. rows-1] into the 2-token PLE history (ple_decode_prep_kernel's update).
__global__ void __launch_bounds__(256) ple_tail_kernel(const uint16_t* __restrict__ NROW, uint16_t* TAIL, int rows,
                                                       int w, int nt, const int32_t* __restrict__ drows,
                                                       const int32_t* __restrict__ tokens, int32_t* __restrict__ hist,
                                                       uint16_t* const* tail_tab = nullptr) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (tail_tab) {  // multi-slot decode: slot blockIdx.y shifts its own tail by one row
    NROW += static_cast<long long>(blockIdx.y) * w;
    TAIL = tail_tab[blockIdx.y];
    rows = 1;
  }
  if (drows) {
    const int acc = *drows;
    rows = acc < 0 ? 0 : (acc > rows ? rows : acc);
  }
  if (hist && e == 0) {
    for (int i = 0; i < rows; ++i) {
      hist[0] = hist[1];
      hist[1] = tokens[i];
    }
  }
  if (e >= w) return;
  for (int i = 0; i < nt; ++i) {
    const int src = rows + i;
    TAIL[static_cast<long long>(i) * w + e] =
        src < nt ? TAIL[static_cast<long long>(src) * w + e] : NROW[static_cast<long long>(src - nt) * w + e];
  }
}

// =============================================================================================
// MoE
// =============================================================================================
constexpr int kMaxTopK = 8;

// Router ordering key of a BF16 logit: larger value -> larger key, NaN above everything, -0 == +0
// (the order of q4_route's sequential insertion: v > values[j] || (isnan(v) && !isnan(values[j]))).
__device__ __forceinline__ uint32_t route_key(uint32_t u) {
  if ((u & 0x7fffu) > 0x7f80u) return 0x10000u;
  if ((u & 0x7fffu) == 0u) u = 0u;
  return (u & 0x8000u) ? (~u & 0x7fffu) : (u | 0x8000u);
}

// q4_route with a runtime top_k: one warp per row.  Round j picks the largest packed
// (key, ~index) strictly below round j-1's winner, so ties go to the lower expert exactly as in
// the sequential insertion sort; lane 0 then runs the original softmax arithmetic.
__global__ void __launch_bounds__(32) moe_route_kernel(const uint16_t* __restrict__ logits, int32_t* __restrict__ picks,
                                                       uint16_t* __restrict__ weights, int E, int top_k,
                                                       uint32_t* __restrict__ nonfinite_flag) {
  const int row = blockIdx.x, lane = threadIdx.x;
  const uint16_t* lr = logits + static_cast<long long>(row) * E;
  const bool quarantine = (nonfinite_flag != nullptr);
  bool lane_nonfinite = false;
  if (quarantine) {
    for (int i = lane; i < E; i += kWarp) {
      if ((lr[i] & 0x7f80u) == 0x7f80u) lane_nonfinite = true;
    }
  }
  const bool row_nonfinite = quarantine && (__any_sync(kFull, lane_nonfinite) != 0);
  if (row_nonfinite && lane == 0) atomicAdd(nonfinite_flag, 1u);

  int ids[kMaxTopK];
  unsigned long long last = ~0ull;
  for (int j = 0; j < top_k; ++j) {
    unsigned long long best = 0ull;
    for (int i = lane; i < E; i += kWarp) {
      const uint16_t raw = lr[i];
      const uint32_t rk = (quarantine && (raw & 0x7f80u) == 0x7f80u) ? 0u : route_key(raw);
      const unsigned long long packed = (static_cast<unsigned long long>(rk) << 32) |
                                        static_cast<unsigned long long>(0xffffffffu - static_cast<uint32_t>(i));
      if (packed < last && packed > best) best = packed;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const unsigned long long other = __shfl_xor_sync(kFull, best, o);
      best = other > best ? other : best;
    }
    ids[j] = static_cast<int>(0xffffffffu - static_cast<uint32_t>(best & 0xffffffffull));
    last = best;
  }
  if (lane != 0) return;
  float values[kMaxTopK];
  bool deg = false;
  for (int j = 0; j < top_k; ++j) {
    if (ids[j] < 0 || ids[j] >= E) ids[j] = j % E;
    values[j] = bf2f(lr[ids[j]]);
    if (quarantine && !isfinite(values[j])) deg = true;
  }
  if (quarantine && deg) {
    const uint16_t u = f2bf(1.0f / static_cast<float>(top_k));
    for (int j = 0; j < top_k; ++j) {
      picks[row * top_k + j] = ids[j];
      weights[row * top_k + j] = u;
    }
    return;
  }
  const float hi = values[0];
  float sum = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    values[j] = expf(__fsub_rn(values[j], hi));
    sum = __fadd_rn(sum, values[j]);
  }
  if (quarantine && (!isfinite(sum) || !(sum > 0.0f))) {
    const uint16_t u = f2bf(1.0f / static_cast<float>(top_k));
    for (int j = 0; j < top_k; ++j) {
      picks[row * top_k + j] = ids[j];
      weights[row * top_k + j] = u;
    }
    return;
  }
  for (int j = 0; j < top_k; ++j) {
    picks[row * top_k + j] = ids[j];
    weights[row * top_k + j] = f2bf(__fdiv_rn(values[j], sum));
  }
}

constexpr int kMoeThreads = 256;
constexpr int kMoeGateUpCols = kMoeThreads / kWarp;  // one warp per intermediate column
constexpr int kMoeDownGroup = 8;                      // lanes per hidden column in moe_down
constexpr int kMoeDownCols = kMoeThreads / kMoeDownGroup;

// One warp per (intermediate column, row-slot): NVFP4 gate & up streamed together (2 x 16 B per
// lane per chunk), x staged in shared memory once per CTA, SwiGLU in FP32, BF16 out.
__global__ void __launch_bounds__(kMoeThreads) moe_gate_up_kernel(const uint16_t* __restrict__ x,
                                                                  const int32_t* __restrict__ picks, ExpertTable tb,
                                                                  uint16_t* __restrict__ hbuf, int top_k, int hidden,
                                                                  int inter, int use_smem) {
  extern __shared__ uint4 smem_x4[];
  pdl_wait();
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int slot = blockIdx.y, r = slot / top_k;
  const int e = picks[slot];
  const bool ok = e >= 0 && e < tb.num_experts;
  const uint16_t* xg = x + static_cast<long long>(r) * hidden;
  const uint16_t* xr[1] = {xg};
  bool xvec = aligned_to(xg, 16) && (hidden & 7) == 0;
  if (use_smem && ok) {  // ok is uniform over the CTA
    uint16_t* sx = reinterpret_cast<uint16_t*>(smem_x4);
    stage_rows(sx, xg, hidden, 1, hidden);
    xr[0] = sx;
    xvec = true;
  }
  const int n = blockIdx.x * kMoeGateUpCols + warp;
  if (n >= inter) return;
  uint16_t* dst = hbuf + static_cast<long long>(slot) * inter + n;
  if (!ok) {
    if (lane == 0) *dst = 0;
    return;
  }
  const long long wrow = hidden / 2, srow = hidden / 16;
  const uint8_t* const w[2] = {tb.gate_w[e] + n * wrow, tb.up_w[e] + n * wrow};
  const uint8_t* const sc[2] = {tb.gate_s[e] + n * srow, tb.up_s[e] + n * srow};
  float acc[2][1] = {{0.0f}, {0.0f}};
  row_dot<kNVFP4, 1, 2, kWarp, 2>(xr, xvec, w, sc, hidden, lane, acc);
  const float gv = __fmul_rn(group_sum<kWarp>(acc[0][0]), tb.gate_gs[e]);
  const float uv = __fmul_rn(group_sum<kWarp>(acc[1][0]), tb.up_gs[e]);
  if (lane == 0) *dst = f2bf(__fmul_rn(hc_silu(gv), uv));
}

// kMoeDownGroup lanes per (hidden column, row-slot): K = inter is short (512 -> 16 chunks), so a
// quarter warp gives each lane 2 chunks of 16 B; the row-slot's hbuf row is staged in shared
// memory once per CTA and the 8-lane butterfly order is fixed.
__global__ void __launch_bounds__(kMoeThreads) moe_down_kernel(const uint16_t* __restrict__ hbuf,
                                                               const int32_t* __restrict__ picks, ExpertTable tb,
                                                               uint16_t* __restrict__ eout, int hidden, int inter,
                                                               int use_smem) {
  extern __shared__ uint4 smem_x4[];
  pdl_wait();
  pdl_trigger();
  const int slot = blockIdx.y;
  const int e = picks[slot];
  const bool ok = e >= 0 && e < tb.num_experts;
  const uint16_t* hg = hbuf + static_cast<long long>(slot) * inter;
  const uint16_t* xr[1] = {hg};
  bool xvec = aligned_to(hg, 16) && (inter & 7) == 0;
  if (use_smem && ok) {
    uint16_t* sx = reinterpret_cast<uint16_t*>(smem_x4);
    stage_rows(sx, hg, inter, 1, inter);
    xr[0] = sx;
    xvec = true;
  }
  const int n = blockIdx.x * kMoeDownCols + static_cast<int>(threadIdx.x) / kMoeDownGroup;
  const int sub = threadIdx.x & (kMoeDownGroup - 1);
  float acc[1][1] = {{0.0f}};
  if (ok && n < hidden) {
    const uint8_t* const w[1] = {tb.down_w[e] + static_cast<long long>(n) * (inter / 2)};
    const uint8_t* const sc[1] = {tb.down_s[e] + static_cast<long long>(n) * (inter / 16)};
    row_dot<kNVFP4, 1, 1, kMoeDownGroup, 2>(xr, xvec, w, sc, inter, sub, acc);
  }
  const float sum = group_sum<kMoeDownGroup>(acc[0][0]);  // every lane takes part in the shuffles
  if (sub == 0 && n < hidden)
    eout[static_cast<long long>(slot) * hidden + n] = ok ? f2bf(__fmul_rn(sum, tb.down_gs[e])) : uint16_t(0);
}

// ---------------------------------------------------------------------------------------------
// Unique-expert grouped MoE (rows > 1).
//
// moe_group_kernel turns picks [P = rows * top_k] into a worklist grouped by expert (ascending
// expert id, out-of-range ids collected in one trailing group with expert -1; pairs inside a
// group in ascending slot order):
//   uniq[u]                 expert of group u         (u < *num_unique)
//   offsets[u] .. [u + 1]   the group's range in pair_slot
//   pair_slot[i]            slot = row * top_k + j
// The expert kernels are launched on a fixed grid (y = min(P, E + 1)); CTAs past *num_unique
// return at once, so nothing depends on host-visible counts (CUDA Graph capturable).  Each CTA
// streams its expert's weights once for up to kMoeGroupRows rows at a time.  row_dot is batch
// invariant (same lane -> chunk map, same G, same FP32 order), so every slot gets exactly the
// bits of the one-row kernels above.
// ---------------------------------------------------------------------------------------------
constexpr int kMoeGroupRows = 4;
constexpr int kMoeGroupThreads = 256;
constexpr int kMoeMaxExperts = 4096;  // shared-memory histogram bound

__global__ void __launch_bounds__(kMoeGroupThreads) moe_group_kernel(const int32_t* __restrict__ picks, int P, int E,
                                                                     int32_t* __restrict__ uniq,
                                                                     int32_t* __restrict__ offsets,
                                                                     int32_t* __restrict__ pair_slot,
                                                                     int32_t* __restrict__ num_unique) {
  extern __shared__ int smem_group[];
  int* s_cnt = smem_group;          // [E + 1] pairs per bucket (bucket E: invalid expert)
  int* s_run = smem_group + E + 1;  // [E + 1] next free position of each bucket
  __shared__ int wsum[32];
  __shared__ int s_keys[kMoeGroupThreads];
  const int tid = threadIdx.x, nb = E + 1;
  auto key_of = [&](int i) {
    const int e = picks[i];
    return (e >= 0 && e < E) ? e : E;
  };
  for (int b = tid; b < nb; b += blockDim.x) s_cnt[b] = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) atomicAdd(&s_cnt[key_of(i)], 1);
  __syncthreads();
  // Bucket offsets and dense group ranks (two block scans per 256 buckets).
  int carry_off = 0, carry_u = 0;
  for (int base = 0; base < nb; base += blockDim.x) {
    const int b = base + tid;
    const int c = b < nb ? s_cnt[b] : 0;
    int tot_off = 0, tot_u = 0;
    const int off = carry_off + block_excl_scan(c, wsum, tot_off);
    const int u = carry_u + block_excl_scan(c > 0 ? 1 : 0, wsum, tot_u);
    if (b < nb) {
      s_run[b] = off;
      if (c > 0) {
        uniq[u] = b == E ? -1 : b;
        offsets[u] = off;
      }
    }
    carry_off += tot_off;
    carry_u += tot_u;
  }
  if (tid == 0) {
    *num_unique = carry_u;
    offsets[carry_u] = P;
  }
  __syncthreads();
  // Stable placement, one tile of blockDim pairs at a time: rank among earlier same-key pairs.
  for (int base = 0; base < P; base += blockDim.x) {
    const int i = base + tid;
    const int k = i < P ? key_of(i) : -1;
    s_keys[tid] = k;
    __syncthreads();
    int rank = 0;
    bool last = k >= 0;
    if (k >= 0) {
      const int n = min(static_cast<int>(blockDim.x), P - base);
      for (int j = 0; j < n; ++j) {
        const int kj = s_keys[j];
        if (kj == k) {
          if (j < tid) ++rank;
          else if (j > tid) last = false;
        }
      }
      pair_slot[s_run[k] + rank] = i;
    }
    __syncthreads();
    if (last) s_run[k] += rank + 1;  // exactly one thread per key in the tile
    __syncthreads();
  }
}

// Copies the activation rows rowsel[0 .. m-1] (each k BF16, row stride k) into shared memory with
// row stride ldk = (k + 7) & ~7.  Ends with __syncthreads.
__device__ __forceinline__ void stage_rows_sel(uint16_t* sx, const uint16_t* x, const int (&rowsel)[kMoeGroupRows],
                                               int m, int k) {
  const int ldk = (k + 7) & ~7;
  if (aligned_to(x, 16) && (k & 7) == 0) {
    const int per = k >> 3;
    for (int i = threadIdx.x; i < m * per; i += blockDim.x) {
      const int r = i / per, c = i - r * per;
      *reinterpret_cast<uint4*>(sx + static_cast<long long>(r) * ldk + c * 8) =
          *reinterpret_cast<const uint4*>(x + static_cast<long long>(rowsel[r]) * k + c * 8);
    }
  } else {
    for (int i = threadIdx.x; i < m * k; i += blockDim.x) {
      const int r = i / k, c = i - r * k;
      sx[static_cast<long long>(r) * ldk + c] = x[static_cast<long long>(rowsel[r]) * k + c];
    }
  }
  __syncthreads();
}

// Loads the next group chunk: slots / activation rows, row pointers (global or staged), and the
// staging itself.  All threads of the CTA must call it.
struct MoeChunk {
  int m;
  int slot[kMoeGroupRows];
  const uint16_t* xr[kMoeGroupRows];
  bool xvec;
};

__device__ __forceinline__ void moe_load_chunk(MoeChunk& ch, const int32_t* __restrict__ pair_slot, int at, int end,
                                               const uint16_t* x, int k, int row_div, bool staged, uint16_t* sx) {
  ch.m = min(kMoeGroupRows, end - at);
  int rowsel[kMoeGroupRows];
#pragma unroll
  for (int j = 0; j < kMoeGroupRows; ++j) {
    ch.slot[j] = pair_slot[at + (j < ch.m ? j : ch.m - 1)];
    rowsel[j] = ch.slot[j] / row_div;
  }
  if (staged) {
    __syncthreads();  // the previous chunk's rows may still be read
    stage_rows_sel(sx, x, rowsel, ch.m, k);
    const int ldk = (k + 7) & ~7;
#pragma unroll
    for (int j = 0; j < kMoeGroupRows; ++j) ch.xr[j] = sx + static_cast<long long>(j < ch.m ? j : ch.m - 1) * ldk;
    ch.xvec = true;
  } else {
#pragma unroll
    for (int j = 0; j < kMoeGroupRows; ++j) ch.xr[j] = x + static_cast<long long>(rowsel[j]) * k;
    ch.xvec = aligned_to(x, 16) && (k & 7) == 0;
  }
}

template <int MR>
__device__ __forceinline__ void moe_gate_up_rows(const MoeChunk& ch, const uint8_t* const (&w)[2],
                                                 const uint8_t* const (&sc)[2], int hidden, int lane, float ggs,
                                                 float ugs, uint16_t* hbuf, int inter, int n) {
  const uint16_t* xr[MR];
#pragma unroll
  for (int j = 0; j < MR; ++j) xr[j] = ch.xr[j];
  float acc[2][MR];
#pragma unroll
  for (int j = 0; j < MR; ++j) acc[0][j] = acc[1][j] = 0.0f;
  constexpr int kUnroll = (MR >= 4 ? 1 : 2);
  row_dot<kNVFP4, MR, 2, kWarp, kUnroll>(xr, ch.xvec, w, sc, hidden, lane, acc);
#pragma unroll
  for (int j = 0; j < MR; ++j) {
    const float gv = __fmul_rn(group_sum<kWarp>(acc[0][j]), ggs);
    const float uv = __fmul_rn(group_sum<kWarp>(acc[1][j]), ugs);
    if (lane == 0 && j < ch.m) hbuf[static_cast<long long>(ch.slot[j]) * inter + n] = f2bf(__fmul_rn(hc_silu(gv), uv));
  }
}

__global__ void __launch_bounds__(kMoeThreads) moe_gate_up_grouped_kernel(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ uniq, const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_slot, const int32_t* __restrict__ num_unique, ExpertTable tb,
    uint16_t* __restrict__ hbuf, int top_k, int hidden, int inter, int use_smem) {
  extern __shared__ uint4 smem_x4[];
  pdl_wait();
  pdl_trigger();
  const int u = blockIdx.y;
  if (u >= *num_unique) return;  // uniform over the CTA
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int e = uniq[u];
  const bool ok = e >= 0 && e < tb.num_experts;
  const int beg = offsets[u], end = offsets[u + 1];
  const int n = blockIdx.x * kMoeGateUpCols + warp;
  const bool active = n < inter;  // warp-uniform
  const long long wrow = hidden / 2, srow = hidden / 16;
  const uint8_t* const w[2] = {ok && active ? tb.gate_w[e] + n * wrow : nullptr,
                               ok && active ? tb.up_w[e] + n * wrow : nullptr};
  const uint8_t* const sc[2] = {ok && active ? tb.gate_s[e] + n * srow : nullptr,
                                ok && active ? tb.up_s[e] + n * srow : nullptr};
  const float ggs = ok ? tb.gate_gs[e] : 0.0f, ugs = ok ? tb.up_gs[e] : 0.0f;
  for (int at = beg; at < end; at += kMoeGroupRows) {
    MoeChunk ch;
    moe_load_chunk(ch, pair_slot, at, end, x, hidden, top_k, use_smem && ok, reinterpret_cast<uint16_t*>(smem_x4));
    if (!active) continue;
    if (!ok) {
      if (lane == 0)
        for (int j = 0; j < ch.m; ++j) hbuf[static_cast<long long>(ch.slot[j]) * inter + n] = 0;
      continue;
    }
    if (ch.m == 1) moe_gate_up_rows<1>(ch, w, sc, hidden, lane, ggs, ugs, hbuf, inter, n);
    else if (ch.m == 2) moe_gate_up_rows<2>(ch, w, sc, hidden, lane, ggs, ugs, hbuf, inter, n);
    else moe_gate_up_rows<4>(ch, w, sc, hidden, lane, ggs, ugs, hbuf, inter, n);
  }
}

template <int MR>
__device__ __forceinline__ void moe_down_rows(const MoeChunk& ch, const uint8_t* const (&w)[1],
                                              const uint8_t* const (&sc)[1], bool live, int inter, int sub, float dgs,
                                              uint16_t* eout, int hidden, int n) {
  const uint16_t* xr[MR];
#pragma unroll
  for (int j = 0; j < MR; ++j) xr[j] = ch.xr[j];
  float acc[1][MR];
#pragma unroll
  for (int j = 0; j < MR; ++j) acc[0][j] = 0.0f;
  constexpr int kUnroll = (MR >= 4 ? 1 : 2);
  if (live) row_dot<kNVFP4, MR, 1, kMoeDownGroup, kUnroll>(xr, ch.xvec, w, sc, inter, sub, acc);
#pragma unroll
  for (int j = 0; j < MR; ++j) {
    const float sum = group_sum<kMoeDownGroup>(acc[0][j]);  // every lane takes part in the shuffles
    if (sub == 0 && n < hidden && j < ch.m)
      eout[static_cast<long long>(ch.slot[j]) * hidden + n] = live ? f2bf(__fmul_rn(sum, dgs)) : uint16_t(0);
  }
}

__global__ void __launch_bounds__(kMoeThreads) moe_down_grouped_kernel(
    const uint16_t* __restrict__ hbuf, const int32_t* __restrict__ uniq, const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pair_slot, const int32_t* __restrict__ num_unique, ExpertTable tb,
    uint16_t* __restrict__ eout, int hidden, int inter, int use_smem) {
  extern __shared__ uint4 smem_x4[];
  pdl_wait();
  pdl_trigger();
  const int u = blockIdx.y;
  if (u >= *num_unique) return;
  const int e = uniq[u];
  const bool ok = e >= 0 && e < tb.num_experts;
  const int beg = offsets[u], end = offsets[u + 1];
  const int n = blockIdx.x * kMoeDownCols + static_cast<int>(threadIdx.x) / kMoeDownGroup;
  const int sub = threadIdx.x & (kMoeDownGroup - 1);
  const bool live = ok && n < hidden;
  const uint8_t* const w[1] = {live ? tb.down_w[e] + static_cast<long long>(n) * (inter / 2) : nullptr};
  const uint8_t* const sc[1] = {live ? tb.down_s[e] + static_cast<long long>(n) * (inter / 16) : nullptr};
  const float dgs = ok ? tb.down_gs[e] : 0.0f;
  for (int at = beg; at < end; at += kMoeGroupRows) {
    MoeChunk ch;
    // hbuf rows are indexed by slot directly (row_div = 1).
    moe_load_chunk(ch, pair_slot, at, end, hbuf, inter, 1, use_smem && ok, reinterpret_cast<uint16_t*>(smem_x4));
    if (ch.m == 1) moe_down_rows<1>(ch, w, sc, live, inter, sub, dgs, eout, hidden, n);
    else if (ch.m == 2) moe_down_rows<2>(ch, w, sc, live, inter, sub, dgs, eout, hidden, n);
    else moe_down_rows<4>(ch, w, sc, live, inter, sub, dgs, eout, hidden, n);
  }
}

// ---------------------------------------------------------------------------------------------
// Tensor-core NVFP4 experts (m16n8k16, see qwen4_ops.cuh), used for rows == 1 and rows > 1 alike.
//
// A CTA (kMoeGuWarps / kMoeDnWarps warps) owns one 16-column output tile of one expert and up to
// kMoeTcRows (row, expert) pairs at a time (the mma N dimension).  The warps split K = hidden (gate/up) or
// K = inter (down) round-robin by 128-element segment and are summed in warp order, so a pair's
// output depends only on its own activation row and the expert, never on which pairs share the
// chunk or on the grid shape:
//   rows == 1 : grid.y = slot, one pair per CTA (pair index == slot, expert = picks[slot]);
//   rows  > 1 : grid.y = unique-expert group (moe_group_kernel worklist), up to 8 pairs per pass.
// Both run the same tc_tile_dot / tc_reduce_warps / epilogue, so rows = W is bit-identical to W
// one-row launches.  Gate and up share each activation fragment (NMAT = 2).
// ---------------------------------------------------------------------------------------------
// Measured on GB10 (DRAM-streamed experts, top-8, 2048 x 512): 8 gate/up warps and 4 down warps,
// one segment in flight each, one 16-column tile per CTA.
constexpr int kMoeGuWarps = 8;  // gate/up: warps per CTA splitting K = hidden
constexpr int kMoeDnWarps = 4;  // down: warps per CTA splitting K = inter
constexpr int kMoeTcRows = 8;
constexpr int kMoeGuUnroll = 1;  // gate/up segments in flight per warp
constexpr int kMoeDnTiles = 1;   // 16-column tiles per down CTA (NMAT of the down tile)
constexpr int kMoeDnUnroll = 1;  // down segments in flight per warp

// Expert, pair range and the pair -> slot map of this CTA.  grouped == (pair_slot != nullptr).
struct MoeTcWork {
  int e, beg, end;
  bool grouped, live;
};

__device__ __forceinline__ MoeTcWork moe_tc_work(const int32_t* __restrict__ picks, const int32_t* __restrict__ uniq,
                                                 const int32_t* __restrict__ offsets,
                                                 const int32_t* __restrict__ pair_slot,
                                                 const int32_t* __restrict__ num_unique) {
  MoeTcWork wk;
  wk.grouped = pair_slot != nullptr;
  if (wk.grouped) {
    const int u = blockIdx.y;
    wk.live = u < *num_unique;
    wk.e = wk.live ? uniq[u] : -1;
    wk.beg = wk.live ? offsets[u] : 0;
    wk.end = wk.live ? offsets[u + 1] : 0;
  } else {
    wk.live = true;
    wk.beg = blockIdx.y;
    wk.end = wk.beg + 1;
    wk.e = picks[wk.beg];
  }
  return wk;
}

__global__ void __launch_bounds__(kMoeGuWarps * kWarp) moe_gate_up_tc_kernel(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ picks, const int32_t* __restrict__ uniq,
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ pair_slot, const int32_t* __restrict__ num_unique,
    ExpertTable tb, uint16_t* __restrict__ hbuf, int top_k, int hidden, int inter) {
  __shared__ float red[kMoeGuWarps * 8 * kWarp];
  pdl_wait();
  pdl_trigger();
  const MoeTcWork wk = moe_tc_work(picks, uniq, offsets, pair_slot, num_unique);
  if (!wk.live) return;  // uniform over the CTA
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 16;
  const bool ok = wk.e >= 0 && wk.e < tb.num_experts;
  const long long wrow = hidden / 2, srow = hidden / 16;
  TcRows<2> rw;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int n = n0 + g + 8 * h;
    const bool in = ok && n < inter;
    rw.w[0][h] = in ? tb.gate_w[wk.e] + n * wrow : nullptr;
    rw.w[1][h] = in ? tb.up_w[wk.e] + n * wrow : nullptr;
    rw.s[0][h] = in ? tb.gate_s[wk.e] + n * srow : nullptr;
    rw.s[1][h] = in ? tb.up_s[wk.e] + n * srow : nullptr;
  }
  const float ggs = ok ? tb.gate_gs[wk.e] : 0.0f, ugs = ok ? tb.up_gs[wk.e] : 0.0f;
  const bool xvec = aligned_to(x, 16);
  for (int at = wk.beg; at < wk.end; at += kMoeTcRows) {
    const int m = min(kMoeTcRows, wk.end - at);
    if (!ok) {
      for (int i = threadIdx.x; i < m * 16; i += blockDim.x) {
        const int j = i >> 4, n = n0 + (i & 15);
        const int slot = wk.grouped ? pair_slot[at + j] : at + j;
        if (n < inter) hbuf[static_cast<long long>(slot) * inter + n] = 0;
      }
      continue;
    }
    const uint16_t* xrow = nullptr;
    if (g < m) {
      const int slot = wk.grouped ? pair_slot[at + g] : at + g;
      xrow = x + static_cast<long long>(slot / top_k) * hidden;
    }
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    tc_tile_dot<kNVFP4, 2, kMoeGuUnroll>(rw, xrow, xvec, hidden, warp, kMoeGuWarps, t, acc);
    float v[8] = {acc[0][0], acc[0][1], acc[0][2], acc[0][3], acc[1][0], acc[1][1], acc[1][2], acc[1][3]};
    tc_reduce_warps<8>(v, red, warp, lane, kMoeGuWarps);
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int n = n0 + g + 8 * (i >> 1), j = 2 * t + (i & 1);
        if (n < inter && j < m) {
          const int slot = wk.grouped ? pair_slot[at + j] : at + j;
          const float gv = __fmul_rn(v[i], ggs);
          const float uv = __fmul_rn(v[4 + i], ugs);
          hbuf[static_cast<long long>(slot) * inter + n] = f2bf(__fmul_rn(hc_silu(gv), uv));
        }
      }
    }
  }
}

// Down: each CTA owns kMoeDnTiles adjacent 16-column tiles (NMAT = kMoeDnTiles row blocks of the
// same expert sharing every activation fragment).
__global__ void __launch_bounds__(kMoeDnWarps * kWarp) moe_down_tc_kernel(
    const uint16_t* __restrict__ hbuf, const int32_t* __restrict__ picks, const int32_t* __restrict__ uniq,
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ pair_slot, const int32_t* __restrict__ num_unique,
    ExpertTable tb, uint16_t* __restrict__ eout, int hidden, int inter) {
  constexpr int NT = kMoeDnTiles;
  __shared__ float red[kMoeDnWarps * 4 * NT * kWarp];
  pdl_wait();
  pdl_trigger();
  const MoeTcWork wk = moe_tc_work(picks, uniq, offsets, pair_slot, num_unique);
  if (!wk.live) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 16 * NT;
  const bool ok = wk.e >= 0 && wk.e < tb.num_experts;
  const long long wrow = inter / 2, srow = inter / 16;
  TcRows<NT> rw;
#pragma unroll
  for (int q = 0; q < NT; ++q) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = n0 + 16 * q + g + 8 * h;
      const bool in = ok && n < hidden;
      rw.w[q][h] = in ? tb.down_w[wk.e] + n * wrow : nullptr;
      rw.s[q][h] = in ? tb.down_s[wk.e] + n * srow : nullptr;
    }
  }
  const float dgs = ok ? tb.down_gs[wk.e] : 0.0f;
  const bool xvec = aligned_to(hbuf, 16);
  for (int at = wk.beg; at < wk.end; at += kMoeTcRows) {
    const int m = min(kMoeTcRows, wk.end - at);
    if (!ok) {
      for (int i = threadIdx.x; i < m * 16 * NT; i += blockDim.x) {
        const int j = i / (16 * NT), n = n0 + i % (16 * NT);
        const int slot = wk.grouped ? pair_slot[at + j] : at + j;
        if (n < hidden) eout[static_cast<long long>(slot) * hidden + n] = 0;
      }
      continue;
    }
    const uint16_t* xrow = nullptr;
    if (g < m) {
      const int slot = wk.grouped ? pair_slot[at + g] : at + g;
      xrow = hbuf + static_cast<long long>(slot) * inter;  // hbuf rows are indexed by slot
    }
    float acc[NT][4];
#pragma unroll
    for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.0f;
    tc_tile_dot<kNVFP4, NT, kMoeDnUnroll>(rw, xrow, xvec, inter, warp, kMoeDnWarps, t, acc);
    float v[4 * NT];
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i) v[4 * q + i] = acc[q][i];
    tc_reduce_warps<4 * NT>(v, red, warp, lane, kMoeDnWarps);
    if (warp == 0) {
#pragma unroll
      for (int q = 0; q < NT; ++q) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int n = n0 + 16 * q + g + 8 * (i >> 1), j = 2 * t + (i & 1);
          if (n < hidden && j < m) {
            const int slot = wk.grouped ? pair_slot[at + j] : at + j;
            eout[static_cast<long long>(slot) * hidden + n] = f2bf(__fmul_rn(v[4 * q + i], dgs));
          }
        }
      }
    }
  }
}

// qwen4_dense_act: bf16(bf16(silu(gate)) * up).
__global__ void __launch_bounds__(256) dense_act_kernel(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
                                                        uint16_t* __restrict__ out, long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  out[i] = f2bf(__fmul_rn(rbf(hc_silu(bf2f(gate[i]))), bf2f(up[i])));
}

// q4_mix with a runtime top_k; shared / sgate may be null (no shared expert).
__global__ void __launch_bounds__(128) moe_mix_kernel(const uint16_t* __restrict__ experts,
                                                      const uint16_t* __restrict__ weights,
                                                      const uint16_t* __restrict__ shared,
                                                      const uint16_t* __restrict__ sgate, uint16_t* __restrict__ out,
                                                      int d, int top_k) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
  if (x >= d) return;
  float sum = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    const long long slot = static_cast<long long>(row) * top_k + j;
    const float product = __fmul_rn(bf2f(experts[slot * d + x]), bf2f(weights[slot]));
    sum = __fadd_rn(sum, rbf(product));
  }
  const long long i = static_cast<long long>(row) * d + x;
  float value = rbf(sum);
  if (shared) {
    const float g = rbf(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-bf2f(sgate[row])))));
    const float gated = rbf(__fmul_rn(bf2f(shared[i]), g));
    value = __fadd_rn(value, gated);
  }
  out[i] = f2bf(value);
}

struct MoeWs {
  uint16_t* h;      // [rows*top_k, inter]
  uint16_t* eo;     // [rows*top_k, hidden]
  uint16_t* sg;     // [rows, shared_inter]
  uint16_t* su;     // [rows, shared_inter]
  uint16_t* sa;     // [rows, shared_inter]
  uint16_t* so;     // [rows, hidden]
  uint16_t* sgate;  // [rows]
  int32_t* g_uniq;     // [rows*top_k]      grouped path (rows > 1) worklist
  int32_t* g_offsets;  // [rows*top_k + 1]
  int32_t* g_slots;    // [rows*top_k]
  int32_t* g_count;    // [1]
};

MoeWs moe_carve(void* base, size_t* bytes, int rows, int hidden, int inter, int shared_inter, int top_k) {
  Carver cv{static_cast<char*>(base)};
  MoeWs w;
  const size_t slots = static_cast<size_t>(rows) * top_k;
  w.h = cv.take<uint16_t>(slots * inter);
  w.eo = cv.take<uint16_t>(slots * hidden);
  w.sg = cv.take<uint16_t>(static_cast<size_t>(rows) * shared_inter);
  w.su = cv.take<uint16_t>(static_cast<size_t>(rows) * shared_inter);
  w.sa = cv.take<uint16_t>(static_cast<size_t>(rows) * shared_inter);
  w.so = cv.take<uint16_t>(static_cast<size_t>(rows) * hidden);
  w.sgate = cv.take<uint16_t>(static_cast<size_t>(rows));
  w.g_uniq = cv.take<int32_t>(slots);
  w.g_offsets = cv.take<int32_t>(slots + 1);
  w.g_slots = cv.take<int32_t>(slots);
  w.g_count = cv.take<int32_t>(1);
  if (bytes) *bytes = cv.off;
  return w;
}

// =============================================================================================
// Argmax
// =============================================================================================
__device__ __forceinline__ uint32_t bf16_order_key(uint32_t u) {
  if ((u & 0x7fffu) > 0x7f80u) return 0x10000u;  // NaN above everything
  if ((u & 0x7fffu) == 0u) u = 0u;              // -0 == +0
  return (u & 0x8000u) ? (~u & 0x7fffu) : (u | 0x8000u);
}

__global__ void __launch_bounds__(1024) argmax_kernel(const uint16_t* __restrict__ logits, int32_t* __restrict__ ids,
                                                      int vocab) {
  __shared__ unsigned long long sbest[32];
  const int r = blockIdx.x;
  const uint16_t* row = logits + static_cast<long long>(r) * vocab;
  unsigned long long best = 0ull;
  for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
    const unsigned long long packed = (static_cast<unsigned long long>(bf16_order_key(row[i])) << 32) |
                                      static_cast<unsigned long long>(0xffffffffu - static_cast<uint32_t>(i));
    best = packed > best ? packed : best;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long other = __shfl_xor_sync(kFull, best, o);
    best = other > best ? other : best;
  }
  if ((threadIdx.x & 31) == 0) sbest[threadIdx.x >> 5] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long b = 0ull;
    for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) b = sbest[w] > b ? sbest[w] : b;
    ids[r] = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(b & 0xffffffffull));
  }
}

}  // namespace

// =============================================================================================
// Launchers
// =============================================================================================
int launch_embed_lookup(const int32_t* tokens, const uint16_t* table, uint16_t* out, int rows, int hidden,
                        int streams, int vocab, Stream stream) {
  if (!tokens || !table || !out || rows <= 0 || hidden <= 0 || streams <= 0 || vocab <= 0) return kInvalid;
  embed_kernel<<<dim3(blocks_for(hidden, 256), rows), 256, 0, stream>>>(tokens, table, out, hidden, streams, vocab);
  return last_error();
}

int launch_hc_norm(const uint16_t* x, const uint16_t* w, uint16_t* y, int rows, int width, float eps, int centered,
                   Stream stream) {
  if (!x || !y || rows <= 0 || width <= 0) return kInvalid;
  rmsnorm_kernel<<<rows, 512, 0, stream>>>(x, w, y, width, eps, centered);
  return last_error();
}

int launch_hc_norm_streams(const uint16_t* x, const uint16_t* w, uint16_t* y, int rows, int hidden, int streams,
                           float eps, int centered, Stream stream) {
  if (!x || !y || rows <= 0 || hidden <= 0 || streams <= 0) return kInvalid;
  const cudaError_t e = launch_maybe_pdl(rmsnorm_streams_kernel, dim3(rows, streams), dim3(kHcNormThreads), 0, stream,
                                         x, w, y, hidden, streams, eps, centered);
  return e != cudaSuccess ? static_cast<int>(e) : last_error();
}

int launch_hc_act(const uint16_t* x, uint16_t* y, long long count, int streams, int injection, Stream stream) {
  if (!x || !y || count <= 0 || streams <= 0) return kInvalid;
  hc_act_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(x, y, count, streams, injection);
  return last_error();
}

int launch_hc_mix(const uint16_t* h, const uint16_t* coef, uint16_t* out, int rows, int hidden, int streams,
                  Stream stream) {
  if (!h || !coef || !out || rows <= 0 || hidden <= 0 || streams <= 0) return kInvalid;
  hc_mix_kernel<<<dim3(blocks_for(hidden, 256), rows), 256, 0, stream>>>(h, coef, out, hidden, streams);
  return last_error();
}

int launch_hc_mix_gated(const uint16_t* normed, const uint16_t* up, uint16_t* out, int rows, int hidden, int streams,
                        Stream stream) {
  if (!normed || !up || !out || rows <= 0 || hidden <= 0 || streams <= 0) return kInvalid;
  cudaError_t e;
  if ((hidden & 7) == 0 && (reinterpret_cast<uintptr_t>(normed) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(up) & 15u) == 0 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
    e = launch_maybe_pdl(hc_mix_gated_vec_kernel, dim3(blocks_for(hidden / 8, 256), rows), dim3(256), 0, stream, normed,
                         up, out, hidden, streams);
  } else {
    e = launch_maybe_pdl(hc_mix_gated_kernel, dim3(blocks_for(hidden, 256), rows), dim3(256), 0, stream, normed, up,
                         out, hidden, streams);
  }
  return e != cudaSuccess ? static_cast<int>(e) : last_error();
}

int launch_hc_writeback(const uint16_t* h, const uint16_t* branch, const uint16_t* inject, uint16_t* h_out,
                        int rows, int hidden, int streams, int round_mid, Stream stream) {
  if (!h || !branch || !inject || !h_out || rows <= 0 || hidden <= 0 || streams <= 0) return kInvalid;
  const long long count = static_cast<long long>(rows) * streams * hidden;
  hc_writeback_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(h, branch, inject, h_out, count, hidden, streams,
                                                                  round_mid);
  return last_error();
}

int launch_gdn_step(const uint16_t* qkv, const uint16_t* z, const uint16_t* b, const uint16_t* a,
                    uint16_t* conv_tail, const void* conv_w, const float* a_log, const float* dt_bias,
                    const void* norm_w, float eps, float* state, float* state_hist, uint16_t* out, int rows,
                    int num_k_heads, int num_v_heads, int gate_sigmoid, int flags, Stream stream) {
  if (!qkv || !z || !b || !a || !conv_tail || !conv_w || !a_log || !dt_bias || !norm_w || !state || !out)
    return kInvalid;
  if (rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0) return kInvalid;
  const int C = 2 * num_k_heads * DK + num_v_heads * DV;
  gdn_kernel<false><<<num_v_heads, 1024, 0, stream>>>(qkv, z, b, a, conv_tail, conv_w, a_log, dt_bias, norm_w, eps,
                                                      rows, nullptr, out, state, state, state_hist, num_k_heads,
                                                      num_v_heads, gate_sigmoid, flags, nullptr, nullptr);
  gdn_conv_tail_kernel<<<blocks_for(C, 256), 256, 0, stream>>>(qkv, conv_tail, rows, C, nullptr, nullptr);
  return last_error();
}

int launch_gdn_verify(const uint16_t* qkv, const uint16_t* z, const uint16_t* b, const uint16_t* a,
                      const uint16_t* conv_tail, const void* conv_w, const float* a_log, const float* dt_bias,
                      const void* norm_w, float eps, const float* state_in, uint16_t* out, int rows,
                      int num_k_heads, int num_v_heads, int gate_sigmoid, int flags, Stream stream) {
  if (!qkv || !z || !b || !a || !conv_tail || !conv_w || !a_log || !dt_bias || !norm_w || !state_in || !out)
    return kInvalid;
  if (rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0) return kInvalid;
  gdn_kernel<false><<<num_v_heads, 1024, 0, stream>>>(qkv, z, b, a, conv_tail, conv_w, a_log, dt_bias, norm_w, eps,
                                                      rows, nullptr, out, state_in, nullptr, nullptr, num_k_heads,
                                                      num_v_heads, gate_sigmoid, flags, nullptr, nullptr);
  return last_error();
}

int launch_gdn_commit(const uint16_t* qkv, const uint16_t* b, const uint16_t* a, uint16_t* conv_tail,
                      const void* conv_w, const float* a_log, const float* dt_bias, float* state,
                      const int32_t* d_accepted, int max_rows, int num_k_heads, int num_v_heads, int flags,
                      Stream stream) {
  if (!qkv || !b || !a || !conv_tail || !conv_w || !a_log || !dt_bias || !state || !d_accepted) return kInvalid;
  if (max_rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0) return kInvalid;
  const int C = 2 * num_k_heads * DK + num_v_heads * DV;
  gdn_kernel<true><<<num_v_heads, 1024, 0, stream>>>(qkv, nullptr, b, a, conv_tail, conv_w, a_log, dt_bias, nullptr,
                                                     0.0f, max_rows, d_accepted, nullptr, state, state, nullptr,
                                                     num_k_heads, num_v_heads, 1, flags, nullptr, nullptr);
  gdn_conv_tail_kernel<<<blocks_for(C, 256), 256, 0, stream>>>(qkv, conv_tail, max_rows, C, d_accepted, nullptr);
  return last_error();
}

size_t gdn_prefill_workspace_bytes(int rows, int num_k_heads, int num_v_heads) {
  if (rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0) return 0;
  size_t bytes = 0;
  gdn_pf_carve(nullptr, &bytes, rows, num_k_heads, num_v_heads);
  return bytes;
}

int launch_gdn_prefill(const uint16_t* qkv, const uint16_t* z, const uint16_t* b, const uint16_t* a,
                       uint16_t* conv_tail, const void* conv_w, const float* a_log, const float* dt_bias,
                       const void* norm_w, float eps, float* state, uint16_t* out, void* workspace, int rows,
                       int num_k_heads, int num_v_heads, int gate_sigmoid, int flags, Stream stream) {
  if (!qkv || !z || !b || !a || !conv_tail || !conv_w || !a_log || !dt_bias || !norm_w || !state || !out ||
      !workspace)
    return kInvalid;
  if (rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0) return kInvalid;
  if ((reinterpret_cast<uintptr_t>(workspace) & 255u) != 0) return kInvalid;
  // The chunk kernel reads 4 BF16 channels (8 bytes) at a time from qkv and conv_tail.
  if ((reinterpret_cast<uintptr_t>(qkv) & 7u) != 0 || (reinterpret_cast<uintptr_t>(conv_tail) & 7u) != 0)
    return kInvalid;
  const int NK = num_k_heads, NV = num_v_heads;
  const int C = 2 * NK * DK + NV * DV;
  const int nchunks = (rows + kPfC - 1) / kPfC;
  static bool smem_ok = [] {
    return cudaFuncSetAttribute(gdn_pf_chunk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(kPfChunkSmem)) == cudaSuccess &&
           cudaFuncSetAttribute(gdn_pf_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(kPfScanSmem)) == cudaSuccess;
  }();
  if (!smem_ok) return static_cast<int>(cudaErrorInvalidConfiguration);
  GdnPfWs ws = gdn_pf_carve(workspace, nullptr, rows, NK, NV);
  GdnPfArgs ar{qkv, b, a, conv_tail, conv_w, a_log, dt_bias, rows, NK, NV, flags};
  gdn_pf_chunk_kernel<<<dim3(nchunks, NV), kPfThreads, kPfChunkSmem, stream>>>(ar, ws);
  gdn_conv_tail_kernel<<<blocks_for(C, 256), 256, 0, stream>>>(qkv, conv_tail, rows, C, nullptr, nullptr);
  gdn_pf_scan_kernel<<<dim3(DV / kPfVs, NV), kPfScanThreads, kPfScanSmem, stream>>>(ws, state, rows, NK, NV);
  gdn_pf_out_kernel<<<dim3(rows, NV), DV, 0, stream>>>(ws.o, z, norm_w, eps, out, NV, gate_sigmoid, flags);
  return last_error();
}

int launch_gdn_step_batched(const uint16_t* qkv, const uint16_t* z, const uint16_t* b, const uint16_t* a,
                            uint16_t* const* conv_tails, const void* conv_w, const float* a_log,
                            const float* dt_bias, const void* norm_w, float eps, float* const* states, uint16_t* out,
                            int batch, int num_k_heads, int num_v_heads, int gate_sigmoid, int flags, Stream stream) {
  if (!qkv || !z || !b || !a || !conv_tails || !conv_w || !a_log || !dt_bias || !norm_w || !states || !out)
    return kInvalid;
  if (batch <= 0 || batch > 65535 || num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0)
    return kInvalid;
  const int C = 2 * num_k_heads * DK + num_v_heads * DV;
  gdn_kernel<false><<<dim3(num_v_heads, batch), 1024, 0, stream>>>(
      qkv, z, b, a, nullptr, conv_w, a_log, dt_bias, norm_w, eps, 1, nullptr, out, nullptr, nullptr, nullptr,
      num_k_heads, num_v_heads, gate_sigmoid, flags, conv_tails, states);
  gdn_conv_tail_kernel<<<dim3(blocks_for(C, 256), batch), 256, 0, stream>>>(qkv, nullptr, 1, C, nullptr, conv_tails);
  return last_error();
}

size_t qsa_workspace_bytes(int rows, int max_ctx, const QsaConfig& cfg) {
  size_t bytes = 0;
  qsa_carve(nullptr, &bytes, rows, max_ctx, cfg);
  return bytes;
}

namespace {
// Shared body of launch_qsa_step / launch_qsa_decode_devpos (dpos == nullptr: host pos0).
int qsa_launch(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new, const uint16_t* index_qk,
               const uint16_t* q_norm_w, const uint16_t* k_norm_w, const uint16_t* idx_q_norm_w,
               const uint16_t* idx_k_norm_w, uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache, uint16_t* out,
               int32_t* sel_tok_out, int32_t* sel_cnt_out, void* workspace, int rows, int pos0, const int32_t* dpos,
               int max_ctx, const QsaConfig& c, Stream stream, uint16_t* const* kc_tab = nullptr,
               uint16_t* const* vc_tab = nullptr, uint16_t* const* ikc_tab = nullptr,
               const int32_t* mrope_pos = nullptr, const int32_t* d_rope_delta = nullptr,
               int active_max_pos = -1) {
  const bool batched = kc_tab != nullptr;
  if (batched && (!vc_tab || !dpos)) return kInvalid;
  if (!q_gate || !k_new || !v_new || !out || !workspace) return kInvalid;
  if (!batched && (!k_cache || !v_cache)) return kInvalid;
  if (rows <= 0 || max_ctx <= 0) return kInvalid;
  if (!dpos && (pos0 < 0 || pos0 + rows > max_ctx)) return kInvalid;
  if (c.heads <= 0 || c.kv_heads <= 0 || (c.heads % c.kv_heads) != 0) return kInvalid;
  if (c.head_dim <= 0 || c.head_dim > kQsaMaxHeadDim || (c.head_dim % 8) != 0) return kInvalid;
  if (c.rotary_dim < 0 || c.rotary_dim > c.head_dim || (c.rotary_dim % 2) != 0) return kInvalid;
  const bool sparse = c.budget > 0;
  if (sparse) {
    if (!index_qk || (batched ? !ikc_tab : !idx_k_cache) || c.index_heads <= 0 || c.index_head_dim <= 0 ||
        c.index_head_dim > kQsaMaxIndexDim || c.compress_ratio <= 0 || (c.budget % c.compress_ratio) != 0 ||
        c.budget < c.compress_ratio)
      return kInvalid;
  }
  QsaWs ws = qsa_carve(workspace, nullptr, rows, max_ctx, c);
  int32_t* sel = sel_tok_out ? sel_tok_out : ws.sel;
  int32_t* cnt = sel_cnt_out ? sel_cnt_out : ws.cnt;

  QsaPrepArgs pa{};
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
  pa.ik_cache = idx_k_cache;
  pa.qn = ws.qn;
  pa.iq = ws.iq;
  pa.dpos = dpos;
  pa.mrope_pos = mrope_pos;
  pa.d_rope_delta = d_rope_delta;
  pa.kc_tab = kc_tab;
  pa.vc_tab = vc_tab;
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
  qsa_prep_kernel<<<dim3(slots, rows), 256, 0, stream>>>(pa);

  // Graph-captured devpos launches size from max_ctx; batched/host-pos launches trim to active blocks.
  const int max_blocks = qsa_max_blocks(max_ctx, c);
  if (sparse && !(active_max_pos >= 0 && active_max_pos + 1 <= c.budget)) {
    const int score_blocks =
        (active_max_pos >= 0)
            ? std::max(1, std::min(max_blocks, active_max_pos / c.compress_ratio + 1))
            : (dpos ? max_blocks
                    : std::max(1, std::min(max_blocks, (pos0 + rows + c.compress_ratio - 1) / c.compress_ratio)));
    qsa_score_kernel<<<dim3(blocks_for(score_blocks, 8), rows), 256, 0, stream>>>(
        ws.iq, idx_k_cache, ws.scores, max_blocks, dpos, pos0, max_ctx, c.budget, c.compress_ratio, c.index_heads,
        c.index_head_dim, ikc_tab);
  }
  qsa_select_kernel<<<rows, 1024, 0, stream>>>(ws.scores, max_blocks, sel, cnt, dpos, pos0, max_ctx, c.budget,
                                               sparse ? c.compress_ratio : 1, batched ? 1 : 0);
  qsa_attn_kernel<<<dim3(c.heads, rows), 256, 0, stream>>>(ws.qn, q_gate, k_cache, v_cache, sel, cnt, ws.probs, out,
                                                           dpos, pos0, max_ctx, c.budget, qsa_max_attend(max_ctx, c),
                                                           c.heads, c.kv_heads, c.head_dim, kc_tab, vc_tab);
  return last_error();
}

// Decode-state helpers (single thread).
__global__ void ple_decode_prep_kernel(const int32_t* __restrict__ token, int32_t* __restrict__ hist,
                                       int32_t* __restrict__ ngram, int32_t eos) {
  const int32_t tok = *token;
  ngram[0] = tok;
  bool cut = false;
  for (int j = 1; j < 3; ++j) {
    const int32_t old = hist[2 - j];
    ngram[j] = cut ? eos : old;
    cut = cut || old == eos;
  }
  hist[0] = hist[1];
  hist[1] = tok;
}

__global__ void advance_pos_kernel(int32_t* pos, int32_t delta) { *pos += delta; }

__global__ void copy_token_kernel(const int32_t* __restrict__ src, int32_t* __restrict__ dst) { *dst = *src; }

__global__ void advance_pos_dev_kernel(int32_t* pos, const int32_t* delta) { *pos += *delta; }

// Thread r: the n-grams ple_decode_prep_kernel would produce for tokens[r] after tokens[0 .. r-1]
// were pushed into the history; the history itself is only read.
__global__ void __launch_bounds__(128) ple_verify_prep_kernel(const int32_t* __restrict__ tokens,
                                                              const int32_t* __restrict__ hist,
                                                              int32_t* __restrict__ ngram, int rows, int32_t eos) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  ngram[r * 3] = tokens[r];
  bool cut = false;
  for (int j = 1; j < 3; ++j) {
    const int at = r - j;  // index into tokens; -1 / -2 fall back to hist[1] / hist[0]
    const int32_t old = at >= 0 ? tokens[at] : hist[2 + at];
    ngram[r * 3 + j] = cut ? eos : old;
    cut = cut || old == eos;
  }
}

// Greedy acceptance: the longest prefix where the target's argmax agrees with the next draft.
__global__ void spec_accept_greedy_kernel(const int32_t* __restrict__ draft, const int32_t* __restrict__ target,
                                          int32_t* __restrict__ count, int32_t* __restrict__ accepted,
                                          int32_t* __restrict__ next_anchor, int block) {
  int k = 0;
  while (k < block - 1 && target[k] == draft[k + 1]) ++k;
  for (int i = 0; i <= k; ++i) accepted[i] = target[i];
  *count = k + 1;
  *next_anchor = target[k];
}

__global__ void __launch_bounds__(256) tap_copy_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ taps,
                                                       int hidden, int num_taps, int tap_idx) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= hidden) return;
  taps[(static_cast<long long>(r) * num_taps + tap_idx) * hidden + d] = src[static_cast<long long>(r) * hidden + d];
}

__global__ void __launch_bounds__(256) tap_mean_kernel(const uint16_t* __restrict__ h, uint16_t* __restrict__ taps,
                                                       int hidden, int streams, int num_taps, int tap_idx) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= hidden) return;
  float sum = 0.0f;
  for (int s = 0; s < streams; ++s)
    sum = __fadd_rn(sum, bf2f(h[(static_cast<long long>(r) * streams + s) * hidden + d]));
  taps[(static_cast<long long>(r) * num_taps + tap_idx) * hidden + d] =
      f2bf(__fdiv_rn(sum, static_cast<float>(streams)));
}
__global__ void __launch_bounds__(256) inject_vision_embeds_kernel(
    const int32_t* __restrict__ vis_slot_idx, const uint16_t* __restrict__ vis_embeds,
    uint16_t* __restrict__ h_out, int rows, int hidden, int streams) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows || d >= hidden) return;
  const int32_t slot = vis_slot_idx[r];
  if (slot < 0) return;
  const uint16_t v = vis_embeds[static_cast<long long>(slot) * hidden + d];
  for (int s = 0; s < streams; ++s) {
    h_out[(static_cast<long long>(r) * streams + s) * hidden + d] = v;
  }
}
}  // namespace

int launch_inject_vision_embeds(const int32_t* vis_slot_idx, const uint16_t* vis_embeds, uint16_t* h_out,
                                int rows, int hidden, int streams, Stream stream) {
  if (!vis_slot_idx || !vis_embeds || !h_out || rows <= 0 || hidden <= 0 || streams <= 0) return kInvalid;
  inject_vision_embeds_kernel<<<dim3(blocks_for(hidden, 256), rows), 256, 0, stream>>>(
      vis_slot_idx, vis_embeds, h_out, rows, hidden, streams);
  return last_error();
}

int launch_qsa_step(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new, const uint16_t* index_qk,
                    const uint16_t* q_norm_w, const uint16_t* k_norm_w, const uint16_t* idx_q_norm_w,
                    const uint16_t* idx_k_norm_w, uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache,
                    uint16_t* out, int32_t* sel_tok_out, int32_t* sel_cnt_out, void* workspace, int rows, int pos0,
                    int max_ctx, const QsaConfig& c, Stream stream,
                    const int32_t* mrope_pos, const int32_t* d_rope_delta) {
  return qsa_launch(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w, k_cache, v_cache,
                    idx_k_cache, out, sel_tok_out, sel_cnt_out, workspace, rows, pos0, nullptr, max_ctx, c, stream,
                    nullptr, nullptr, nullptr, mrope_pos, d_rope_delta);
}

int launch_qsa_decode_devpos(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                             const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                             const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint16_t* k_cache,
                             uint16_t* v_cache, uint16_t* idx_k_cache, uint16_t* out, void* workspace,
                             const int32_t* d_pos, int max_ctx, const QsaConfig& c, Stream stream,
                             const int32_t* d_rope_delta) {
  if (!d_pos) return kInvalid;
  return qsa_launch(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w, k_cache, v_cache,
                    idx_k_cache, out, nullptr, nullptr, workspace, 1, 0, d_pos, max_ctx, c, stream,
                    nullptr, nullptr, nullptr, nullptr, d_rope_delta);
}

int launch_qsa_verify_devpos(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                             const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                             const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w, uint16_t* k_cache,
                             uint16_t* v_cache, uint16_t* idx_k_cache, uint16_t* out, void* workspace,
                             const int32_t* d_pos, int rows, int max_ctx, const QsaConfig& c, Stream stream,
                             const int32_t* d_rope_delta) {
  if (!d_pos || rows <= 0) return kInvalid;
  return qsa_launch(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w, k_cache, v_cache,
                    idx_k_cache, out, nullptr, nullptr, workspace, rows, 0, d_pos, max_ctx, c, stream,
                    nullptr, nullptr, nullptr, nullptr, d_rope_delta);
}

int launch_qsa_decode_batched(const uint16_t* q_gate, const uint16_t* k_new, const uint16_t* v_new,
                              const uint16_t* index_qk, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                              const uint16_t* idx_q_norm_w, const uint16_t* idx_k_norm_w,
                              uint16_t* const* k_caches, uint16_t* const* v_caches, uint16_t* const* idx_k_caches,
                              uint16_t* out, void* workspace, const int32_t* d_positions, int batch, int max_ctx,
                              const QsaConfig& c, Stream stream, int active_max_pos) {
  if (!d_positions || !k_caches || !v_caches || batch <= 0 || batch > 65535) return kInvalid;
  return qsa_launch(q_gate, k_new, v_new, index_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w, nullptr, nullptr,
                    nullptr, out, nullptr, nullptr, workspace, batch, 0, d_positions, max_ctx, c, stream, k_caches,
                    v_caches, idx_k_caches, nullptr, nullptr, active_max_pos);
}

int launch_ple_verify_prep(const int32_t* d_tokens, const int32_t* d_ple_hist2, int32_t* d_ngram_out, int rows,
                           int32_t eos_id, Stream stream) {
  if (!d_tokens || !d_ple_hist2 || !d_ngram_out || rows <= 0) return kInvalid;
  ple_verify_prep_kernel<<<blocks_for(rows, 128), 128, 0, stream>>>(d_tokens, d_ple_hist2, d_ngram_out, rows, eos_id);
  return last_error();
}

int launch_spec_accept_greedy(const int32_t* d_draft_tokens, const int32_t* d_target_argmax,
                              int32_t* d_accepted_count, int32_t* d_accepted_tokens, int32_t* d_next_anchor,
                              int block_size, Stream stream) {
  if (!d_draft_tokens || !d_target_argmax || !d_accepted_count || !d_accepted_tokens || !d_next_anchor ||
      block_size <= 0)
    return kInvalid;
  spec_accept_greedy_kernel<<<1, 1, 0, stream>>>(d_draft_tokens, d_target_argmax, d_accepted_count,
                                                 d_accepted_tokens, d_next_anchor, block_size);
  return last_error();
}

int launch_advance_pos_dev(int32_t* d_pos, const int32_t* d_delta, Stream stream) {
  if (!d_pos || !d_delta) return kInvalid;
  advance_pos_dev_kernel<<<1, 1, 0, stream>>>(d_pos, d_delta);
  return last_error();
}

int launch_tap_copy_slot(const uint16_t* src, uint16_t* taps_out, int rows, int hidden, int num_taps, int tap_idx,
                         Stream stream) {
  if (!src || !taps_out || rows <= 0 || hidden <= 0 || num_taps <= 0 || tap_idx < 0 || tap_idx >= num_taps)
    return kInvalid;
  tap_copy_kernel<<<dim3(blocks_for(hidden, 256), rows), 256, 0, stream>>>(src, taps_out, hidden, num_taps, tap_idx);
  return last_error();
}

int launch_tap_mean_streams_slot(const uint16_t* h_streams, uint16_t* taps_out, int rows, int hidden, int streams,
                                 int num_taps, int tap_idx, Stream stream) {
  if (!h_streams || !taps_out || rows <= 0 || hidden <= 0 || streams <= 0 || num_taps <= 0 || tap_idx < 0 ||
      tap_idx >= num_taps)
    return kInvalid;
  tap_mean_kernel<<<dim3(blocks_for(hidden, 256), rows), 256, 0, stream>>>(h_streams, taps_out, hidden, streams,
                                                                           num_taps, tap_idx);
  return last_error();
}

int launch_ple_decode_prep(const int32_t* d_token, int32_t* d_ple_hist2, int32_t* d_ngram_out, int32_t eos_id,
                           Stream stream) {
  if (!d_token || !d_ple_hist2 || !d_ngram_out) return kInvalid;
  ple_decode_prep_kernel<<<1, 1, 0, stream>>>(d_token, d_ple_hist2, d_ngram_out, eos_id);
  return last_error();
}

int launch_advance_pos(int32_t* d_pos, int32_t delta, Stream stream) {
  if (!d_pos) return kInvalid;
  advance_pos_kernel<<<1, 1, 0, stream>>>(d_pos, delta);
  return last_error();
}

int launch_copy_token(const int32_t* src, int32_t* dst, Stream stream) {
  if (!src || !dst) return kInvalid;
  copy_token_kernel<<<1, 1, 0, stream>>>(src, dst);
  return last_error();
}

int launch_ple_gather(const int32_t* ngram_tokens, const PleTable& t, uint16_t* emb, int rows, Stream stream) {
  if (!ngram_tokens || !emb || rows <= 0 || !t.shard_weight || !t.shard_scale || !t.shard_global_scale ||
      !t.multipliers || !t.offsets || !t.vocab_sizes || !t.head_order || t.heads <= 0 || t.head_dim <= 0 ||
      (t.head_dim % 16) != 0 || t.max_n <= 0 || t.n_shards <= 0 || t.rows_per_shard <= 0)
    return kInvalid;
  ple_gather_kernel<<<dim3(t.heads, rows), 128, 0, stream>>>(ngram_tokens, t, emb);
  return last_error();
}

namespace {
struct PleMixWs {
  uint16_t* gated;
  float* pss;
  uint16_t* nrow;
};
PleMixWs ple_mix_carve(Carver& cv, int rows, int streams, int hidden) {
  PleMixWs w;
  const size_t wide = static_cast<size_t>(rows) * streams * hidden;
  w.gated = cv.take<uint16_t>(wide);
  w.pss = cv.take<float>(static_cast<size_t>(rows) * streams);
  w.nrow = cv.take<uint16_t>(wide);
  return w;
}
}  // namespace

size_t ple_mix_workspace_bytes(int rows, int streams, int hidden) {
  Carver cv{nullptr};
  ple_mix_carve(cv, rows, streams, hidden);
  return cv.off;
}

int launch_ple_mix(const uint16_t* keys, const uint16_t* vals, const uint16_t* h, const float* norm_key,
                   const float* norm_query, const float* norm_conv, const float* conv_w, uint16_t* tail,
                   uint16_t* h_out, void* workspace, float eps, int rows, int streams, int hidden, int taps,
                   int dilation, Stream stream) {
  if (!keys || !vals || !h || !norm_key || !norm_query || !norm_conv || !conv_w || !h_out || !workspace)
    return kInvalid;
  if (rows <= 0 || streams <= 0 || hidden <= 0 || taps <= 0 || dilation <= 0) return kInvalid;
  const int nt = (taps - 1) * dilation;
  if (nt > 0 && !tail) return kInvalid;
  Carver cv{static_cast<char*>(workspace)};
  PleMixWs ws = ple_mix_carve(cv, rows, streams, hidden);
  const int w = streams * hidden;
  ple_gate_kernel<<<rows, 512, 0, stream>>>(keys, vals, h, norm_key, norm_query, ws.gated, ws.pss, eps, hidden, streams);
  ple_conv_kernel<<<dim3(blocks_for(w, 256), rows), 256, 0, stream>>>(ws.gated, ws.pss, norm_conv, tail, conv_w, h,
                                                                      h_out, ws.nrow, eps, hidden, streams, taps,
                                                                      dilation, nullptr);
  if (nt > 0)
    ple_tail_kernel<<<blocks_for(w, 256), 256, 0, stream>>>(ws.nrow, tail, rows, w, nt, nullptr, nullptr, nullptr);
  return last_error();
}

int launch_ple_mix_readonly(const uint16_t* keys, const uint16_t* vals, const uint16_t* h, const float* norm_key,
                            const float* norm_query, const float* norm_conv, const float* conv_w,
                            const uint16_t* tail_in, uint16_t* norm_gated_out, uint16_t* h_out, void* workspace,
                            float eps, int rows, int streams, int hidden, int taps, int dilation, Stream stream) {
  if (!keys || !vals || !h || !norm_key || !norm_query || !norm_conv || !conv_w || !norm_gated_out || !h_out ||
      !workspace)
    return kInvalid;
  if (rows <= 0 || streams <= 0 || hidden <= 0 || taps <= 0 || dilation <= 0) return kInvalid;
  const int nt = (taps - 1) * dilation;
  if (nt > 0 && !tail_in) return kInvalid;
  Carver cv{static_cast<char*>(workspace)};
  PleMixWs ws = ple_mix_carve(cv, rows, streams, hidden);
  const int w = streams * hidden;
  ple_gate_kernel<<<rows, 512, 0, stream>>>(keys, vals, h, norm_key, norm_query, ws.gated, ws.pss, eps, hidden, streams);
  ple_conv_kernel<<<dim3(blocks_for(w, 256), rows), 256, 0, stream>>>(ws.gated, ws.pss, norm_conv, tail_in, conv_w, h,
                                                                      h_out, norm_gated_out, eps, hidden, streams, taps,
                                                                      dilation, nullptr);
  return last_error();
}

int launch_ple_commit(const int32_t* d_tokens, const uint16_t* norm_gated, const int32_t* d_accepted,
                      int32_t* d_ple_hist2, uint16_t* tail, int max_rows, int streams, int hidden, int taps,
                      int dilation, Stream stream) {
  if (!d_tokens || !norm_gated || !d_accepted || !d_ple_hist2) return kInvalid;
  if (max_rows <= 0 || streams <= 0 || hidden <= 0 || taps <= 0 || dilation <= 0) return kInvalid;
  const int nt = (taps - 1) * dilation;
  if (nt > 0 && !tail) return kInvalid;
  const int w = streams * hidden;
  // nt == 0: only the history advances (one thread is enough).
  const unsigned grid = nt > 0 ? blocks_for(w, 256) : 1u;
  ple_tail_kernel<<<grid, 256, 0, stream>>>(norm_gated, tail, max_rows, nt > 0 ? w : 0, nt, d_accepted, d_tokens,
                                            d_ple_hist2);
  return last_error();
}

size_t ple_step_workspace_bytes(int rows, int streams, int hidden, int emb_dim) {
  Carver cv{nullptr};
  cv.take<uint16_t>(static_cast<size_t>(rows) * emb_dim);
  cv.take<uint16_t>(static_cast<size_t>(rows) * streams * hidden);
  cv.take<uint16_t>(static_cast<size_t>(rows) * hidden);
  cv.take<char>(ple_mix_workspace_bytes(rows, streams, hidden));
  return cv.off;
}

int launch_ple_step(const int32_t* ngram_tokens, const PleTable& table, const Weight& key_proj,
                    const Weight& value_proj, const uint16_t* h, const float* norm_key, const float* norm_query,
                    const float* norm_conv, const float* conv_w, uint16_t* tail, uint16_t* h_out, void* workspace,
                    float eps, int rows, int streams, int hidden, int taps, int dilation, Stream stream) {
  if (!workspace || rows <= 0) return kInvalid;
  const int emb_dim = table.heads * table.head_dim;
  Carver cv{static_cast<char*>(workspace)};
  uint16_t* emb = cv.take<uint16_t>(static_cast<size_t>(rows) * emb_dim);
  uint16_t* keys = cv.take<uint16_t>(static_cast<size_t>(rows) * streams * hidden);
  uint16_t* vals = cv.take<uint16_t>(static_cast<size_t>(rows) * hidden);
  void* mix_ws = cv.take<char>(ple_mix_workspace_bytes(rows, streams, hidden));
  int err = launch_ple_gather(ngram_tokens, table, emb, rows, stream);
  if (err) return err;
  err = launch_gemv(key_proj, emb, keys, nullptr, rows, streams * hidden, emb_dim, stream);
  if (err) return err;
  err = launch_gemv(value_proj, emb, vals, nullptr, rows, hidden, emb_dim, stream);
  if (err) return err;
  return launch_ple_mix(keys, vals, h, norm_key, norm_query, norm_conv, conv_w, tail, h_out, mix_ws, eps, rows,
                        streams, hidden, taps, dilation, stream);
}

int launch_ple_step_batched(const int32_t* ngram_tokens, const PleTable& table, const Weight& key_proj,
                            const Weight& value_proj, const uint16_t* h, const float* norm_key,
                            const float* norm_query, const float* norm_conv, const float* conv_w,
                            uint16_t* const* tails, uint16_t* h_out, void* workspace, float eps, int batch,
                            int streams, int hidden, int taps, int dilation, Stream stream) {
  if (!workspace || !h || !norm_key || !norm_query || !norm_conv || !conv_w || !h_out) return kInvalid;
  if (batch <= 0 || batch > 65535 || streams <= 0 || hidden <= 0 || taps <= 0 || dilation <= 0) return kInvalid;
  const int nt = (taps - 1) * dilation;
  if (nt > 0 && !tails) return kInvalid;
  const int emb_dim = table.heads * table.head_dim;
  Carver cv{static_cast<char*>(workspace)};
  uint16_t* emb = cv.take<uint16_t>(static_cast<size_t>(batch) * emb_dim);
  uint16_t* keys = cv.take<uint16_t>(static_cast<size_t>(batch) * streams * hidden);
  uint16_t* vals = cv.take<uint16_t>(static_cast<size_t>(batch) * hidden);
  void* mix_ws = cv.take<char>(ple_mix_workspace_bytes(batch, streams, hidden));
  // Gather / GEMVs are row-independent (bit-identical to one-row launches).
  int err = launch_ple_gather(ngram_tokens, table, emb, batch, stream);
  if (err) return err;
  err = launch_gemv(key_proj, emb, keys, nullptr, batch, streams * hidden, emb_dim, stream);
  if (err) return err;
  err = launch_gemv(value_proj, emb, vals, nullptr, batch, hidden, emb_dim, stream);
  if (err) return err;
  Carver mc{static_cast<char*>(mix_ws)};
  PleMixWs ws = ple_mix_carve(mc, batch, streams, hidden);
  const int w = streams * hidden;
  ple_gate_kernel<<<batch, 512, 0, stream>>>(keys, vals, h, norm_key, norm_query, ws.gated, ws.pss, eps, hidden,
                                             streams);
  // nt == 0: the tail is never read; the per-slot table may then be null.
  ple_conv_kernel<<<dim3(blocks_for(w, 256), batch), 256, 0, stream>>>(
      ws.gated, ws.pss, norm_conv, nullptr, conv_w, h, h_out, ws.nrow, eps, hidden, streams, taps, dilation,
      nt > 0 ? tails : nullptr);
  if (nt > 0)
    ple_tail_kernel<<<dim3(blocks_for(w, 256), batch), 256, 0, stream>>>(ws.nrow, nullptr, 1, w, nt, nullptr, nullptr,
                                                                       nullptr, tails);
  return last_error();
}

int launch_moe_route(const uint16_t* logits, int32_t* picks, uint16_t* weights, int rows, int n_experts, int top_k,
                     Stream stream, uint32_t* nonfinite_flag) {
  if (!logits || !picks || !weights || rows <= 0 || n_experts <= 0 || top_k <= 0 || top_k > kMaxTopK ||
      top_k > n_experts)
    return kInvalid;
  moe_route_kernel<<<rows, 32, 0, stream>>>(logits, picks, weights, n_experts, top_k, nonfinite_flag);
  return last_error();
}

size_t moe_workspace_bytes(int rows, int hidden, int inter, int shared_inter, int top_k) {
  size_t bytes = 0;
  moe_carve(nullptr, &bytes, rows, hidden, inter, shared_inter, top_k);
  return bytes;
}

int launch_moe_nvfp4_forward(const uint16_t* x, const int32_t* picks, const uint16_t* weights,
                             const ExpertTable& experts, const Weight& shared_gate, const Weight& shared_up,
                             const Weight& shared_down, const Weight& shared_expert_gate, uint16_t* out,
                             void* workspace, int rows, int hidden, int inter, int shared_inter, int top_k,
                             Stream stream) {
  if (!x || !picks || !weights || !out || !workspace || rows <= 0 || top_k <= 0 || top_k > kMaxTopK) return kInvalid;
  if (hidden <= 0 || inter <= 0 || (hidden % 16) != 0 || (inter % 16) != 0) return kInvalid;
  if (!experts.gate_w || !experts.gate_s || !experts.gate_gs || !experts.up_w || !experts.up_s || !experts.up_gs ||
      !experts.down_w || !experts.down_s || !experts.down_gs)
    return kInvalid;
  const bool has_shared = shared_gate.weight != nullptr;
  if (has_shared && (!shared_up.weight || !shared_down.weight || !shared_expert_gate.weight || shared_inter <= 0))
    return kInvalid;
  if (rows > 1 && (experts.num_experts <= 0 || experts.num_experts > kMoeMaxExperts)) return kInvalid;
  MoeWs ws = moe_carve(workspace, nullptr, rows, hidden, inter, has_shared ? shared_inter : 0, top_k);
  const unsigned slots = static_cast<unsigned>(rows * top_k);
  int err;
  // Tensor-core experts whenever every NVFP4 row is 16-byte aligned (hidden, inter % 32 == 0); the
  // choice depends on the shapes only, so rows == 1 and rows > 1 always take the same path.
  const bool tc = tc_enabled() && (hidden % 32) == 0 && (inter % 32) == 0;
  if (tc && rows == 1) {
    const unsigned gu_tiles = blocks_for(inter, 16), dn_tiles = blocks_for(hidden, 16 * kMoeDnTiles);
    const int32_t* none = nullptr;
    err = static_cast<int>(launch_maybe_pdl(moe_gate_up_tc_kernel, dim3(gu_tiles, slots), dim3(kMoeGuWarps * kWarp), 0u,
                                            stream, x, picks, none, none, none, none, experts, ws.h, top_k, hidden,
                                            inter));
    if (err) return err;
    err = static_cast<int>(launch_maybe_pdl(moe_down_tc_kernel, dim3(dn_tiles, slots), dim3(kMoeDnWarps * kWarp), 0u, stream,
                                            static_cast<const uint16_t*>(ws.h), picks, none, none, none, none, experts,
                                            ws.eo, hidden, inter));
    if (err) return err;
  } else if (tc) {
    const int E = experts.num_experts;
    const size_t grp_smem = static_cast<size_t>(2) * (E + 1) * sizeof(int);
    moe_group_kernel<<<1, kMoeGroupThreads, grp_smem, stream>>>(picks, static_cast<int>(slots), E, ws.g_uniq,
                                                                ws.g_offsets, ws.g_slots, ws.g_count);
    if ((err = last_error())) return err;
    const unsigned groups = std::min(slots, static_cast<unsigned>(E + 1));
    const unsigned gu_tiles = blocks_for(inter, 16), dn_tiles = blocks_for(hidden, 16 * kMoeDnTiles);
    const int32_t* no_picks = nullptr;
    err = static_cast<int>(launch_maybe_pdl(
        moe_gate_up_tc_kernel, dim3(gu_tiles, groups), dim3(kMoeGuWarps * kWarp), 0u, stream, x, no_picks,
        static_cast<const int32_t*>(ws.g_uniq), static_cast<const int32_t*>(ws.g_offsets),
        static_cast<const int32_t*>(ws.g_slots), static_cast<const int32_t*>(ws.g_count), experts, ws.h, top_k,
        hidden, inter));
    if (err) return err;
    err = static_cast<int>(launch_maybe_pdl(
        moe_down_tc_kernel, dim3(dn_tiles, groups), dim3(kMoeDnWarps * kWarp), 0u, stream,
        static_cast<const uint16_t*>(ws.h), no_picks, static_cast<const int32_t*>(ws.g_uniq),
        static_cast<const int32_t*>(ws.g_offsets), static_cast<const int32_t*>(ws.g_slots),
        static_cast<const int32_t*>(ws.g_count), experts, ws.eo, hidden, inter));
    if (err) return err;
  } else if (rows == 1) {
    const size_t gu_smem = static_cast<size_t>((hidden + 7) & ~7) * 2, dn_smem = static_cast<size_t>((inter + 7) & ~7) * 2;
    const int gu_use = gu_smem <= static_cast<size_t>(kMaxSmemX) ? 1 : 0;
    const int dn_use = dn_smem <= static_cast<size_t>(kMaxSmemX) ? 1 : 0;
    err = static_cast<int>(launch_maybe_pdl(moe_gate_up_kernel, dim3(blocks_for(inter, kMoeGateUpCols), slots),
                                            dim3(kMoeThreads), gu_use ? gu_smem : 0u, stream, x, picks, experts, ws.h,
                                            top_k, hidden, inter, gu_use));
    if (err) return err;
    err = static_cast<int>(launch_maybe_pdl(moe_down_kernel, dim3(blocks_for(hidden, kMoeDownCols), slots),
                                            dim3(kMoeThreads), dn_use ? dn_smem : 0u, stream,
                                            static_cast<const uint16_t*>(ws.h), picks, experts, ws.eo, hidden, inter,
                                            dn_use));
    if (err) return err;
  } else {
    // Unique-expert grouping on the device; the expert grids are sized from P and E only.
    const int E = experts.num_experts;
    const size_t grp_smem = static_cast<size_t>(2) * (E + 1) * sizeof(int);
    moe_group_kernel<<<1, kMoeGroupThreads, grp_smem, stream>>>(picks, static_cast<int>(slots), E, ws.g_uniq,
                                                                ws.g_offsets, ws.g_slots, ws.g_count);
    if ((err = last_error())) return err;
    const unsigned groups = std::min(slots, static_cast<unsigned>(E + 1));
    const size_t gu_smem = static_cast<size_t>(kMoeGroupRows) * ((hidden + 7) & ~7) * 2;
    const size_t dn_smem = static_cast<size_t>(kMoeGroupRows) * ((inter + 7) & ~7) * 2;
    const int gu_use = gu_smem <= static_cast<size_t>(kMaxSmemX) ? 1 : 0;
    const int dn_use = dn_smem <= static_cast<size_t>(kMaxSmemX) ? 1 : 0;
    err = static_cast<int>(launch_maybe_pdl(
        moe_gate_up_grouped_kernel, dim3(blocks_for(inter, kMoeGateUpCols), groups), dim3(kMoeThreads),
        gu_use ? gu_smem : 0u, stream, x, static_cast<const int32_t*>(ws.g_uniq),
        static_cast<const int32_t*>(ws.g_offsets), static_cast<const int32_t*>(ws.g_slots),
        static_cast<const int32_t*>(ws.g_count), experts, ws.h, top_k, hidden, inter, gu_use));
    if (err) return err;
    err = static_cast<int>(launch_maybe_pdl(
        moe_down_grouped_kernel, dim3(blocks_for(hidden, kMoeDownCols), groups), dim3(kMoeThreads),
        dn_use ? dn_smem : 0u, stream, static_cast<const uint16_t*>(ws.h), static_cast<const int32_t*>(ws.g_uniq),
        static_cast<const int32_t*>(ws.g_offsets), static_cast<const int32_t*>(ws.g_slots),
        static_cast<const int32_t*>(ws.g_count), experts, ws.eo, hidden, inter, dn_use));
    if (err) return err;
  }
  err = last_error();
  if (err) return err;
  if (has_shared) {
    if ((err = launch_gemv(shared_gate, x, ws.sg, nullptr, rows, shared_inter, hidden, stream))) return err;
    if ((err = launch_gemv(shared_up, x, ws.su, nullptr, rows, shared_inter, hidden, stream))) return err;
    const long long count = static_cast<long long>(rows) * shared_inter;
    dense_act_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(ws.sg, ws.su, ws.sa, count);
    if ((err = last_error())) return err;
    if ((err = launch_gemv(shared_down, ws.sa, ws.so, nullptr, rows, hidden, shared_inter, stream))) return err;
    if ((err = launch_gemv(shared_expert_gate, x, ws.sgate, nullptr, rows, 1, hidden, stream))) return err;
  }
  moe_mix_kernel<<<dim3(blocks_for(hidden, 128), rows), 128, 0, stream>>>(
      ws.eo, weights, has_shared ? ws.so : nullptr, has_shared ? ws.sgate : nullptr, out, hidden, top_k);
  return last_error();
}

int launch_argmax_bf16(const uint16_t* logits, int32_t* ids, int rows, int vocab, Stream stream) {
  if (!logits || !ids || rows <= 0 || vocab <= 0) return kInvalid;
  argmax_kernel<<<rows, 1024, 0, stream>>>(logits, ids, vocab);
  return last_error();
}

}  // namespace bf::qwen4
