// Inkling 2's DSpark drafter: tap mix, q/k norm + RoPE into the draft caches, block attention, the Markov head.
#include <cstdint>
#include <cuda_bf16.h>

#include "common/dspark_pick.cuh"
#include "common/reduce.cuh"

namespace ink2d {

constexpr int kD = 128;
constexpr int kMaxQ = 48;
constexpr int kKT = 32;
constexpr int kChunk = 1024;
constexpr int kMaxRows = 8;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }

// One sum over the block in a fixed order: warp shuffles, then warp 0 over the warps' partials.
__device__ __forceinline__ float blockSum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = tf_common::warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const float t = lane < nw ? sh[lane] : 0.0f;
    return __shfl_sync(0xffffffffu, tf_common::warp_sum(t), 0);
}

}  // namespace ink2d

// out[row] = RMSNorm(sum_t alpha[t] * taps[row][t]) * w, the mix in fp32 in tap order (vLLM's mix_rmsnorm).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_dsp_mix(const uint16_t* __restrict__ taps, const float* __restrict__ alpha,
                                                                  const uint16_t* __restrict__ w, uint16_t* __restrict__ out,
                                                                  int taps_n, int C, float eps) {
    using namespace ink2d;
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    const uint16_t* x = taps + row * taps_n * C;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float m = 0.0f;
        for (int t = 0; t < taps_n; ++t) m += bf(x[t * C + c]) * alpha[t];
        ss += m * m;
    }
    const float r = rsqrtf(blockSum(ss, sh) / C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float m = 0.0f;
        for (int t = 0; t < taps_n; ++t) m += bf(x[t * C + c]) * alpha[t];
        out[row * C + c] = tobf(m * r * bf(w[c]));
    }
}

// Unlike core's add-norms: resid stays bf16 (+= fp32 partials in rank order); out = RMSNorm of the unrounded sum * w.
extern "C" __global__ void __launch_bounds__(512) tf_ink2_dsp_addnorm(uint16_t* __restrict__ resid, const float* __restrict__ parts,
                                                                      int nparts, long long part_stride, const uint16_t* __restrict__ w,
                                                                      uint16_t* __restrict__ out, int C, float eps) {
    using namespace ink2d;
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float s = 0.0f;
        for (int p = 0; p < nparts; ++p) s += parts[p * part_stride + row * C + c];
        const float v = bf(resid[row * C + c]) + s;
        ss += v * v;
    }
    const float r = rsqrtf(blockSum(ss, sh) / C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float s = 0.0f;
        for (int p = 0; p < nparts; ++p) s += parts[p * part_stride + row * C + c];
        const float v = bf(resid[row * C + c]) + s;
        if (nparts > 0) resid[row * C + c] = tobf(v);
        out[row * C + c] = tobf(v * r * bf(w[c]));
    }
}

struct QkArgs {
    const uint16_t* x;  // bf16 [rows][ld]: q heads, then key heads, then value heads (128 wide each)
    const uint16_t* qw;
    const uint16_t* kw;
    uint16_t* q;   // bf16 [rows][hq][128]
    uint16_t* kc;  // bf16 [ring][hk][128]
    uint16_t* vc;
    long long ld;
    int hq, hk, ring, pos0;
    float eps, theta;
};

// Per (row, head): RMSNorm * weight rounded to bf16, then neox RoPE at pos0 + row; key and value heads to the caches.
extern "C" __global__ void __launch_bounds__(64) tf_ink2_dsp_qk(QkArgs a) {
    using namespace ink2d;
    __shared__ float sh[32];
    const int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const bool isq = h < a.hq;
    const uint16_t* x = a.x + row * a.ld + static_cast<long long>(h) * kD;
    const float x0 = ink2d::bf(x[i]), x1 = ink2d::bf(x[i + 64]);
    const float inv = 1.0f / sqrtf(blockSum(x0 * x0 + x1 * x1, sh) / kD + a.eps);
    const uint16_t* w = isq ? a.qw : a.kw;
    const float y0 = bfr(x0 * inv * ink2d::bf(w[i])), y1 = bfr(x1 * inv * ink2d::bf(w[i + 64]));
    const int pos = a.pos0 + row;
    const float f = static_cast<float>(pos) * (1.0f / powf(a.theta, static_cast<float>(2 * i) / kD));
    const float co = cosf(f), si = sinf(f);
    const uint16_t o0 = tobf(y0 * co - y1 * si), o1 = tobf(y1 * co + y0 * si);
    if (isq) {
        uint16_t* q = a.q + (static_cast<size_t>(row) * a.hq + h) * kD;
        q[i] = o0;
        q[i + 64] = o1;
        return;
    }
    const int j = h - a.hq;
    const size_t at = (static_cast<size_t>(pos % a.ring) * a.hk + j) * kD;
    a.kc[at + i] = o0;
    a.kc[at + i + 64] = o1;
    const uint16_t* v = a.x + row * a.ld + static_cast<long long>(a.hq + a.hk + j) * kD;
    a.vc[at + i] = v[i];
    a.vc[at + i + 64] = v[i + 64];
}

struct AttnArgs {
    const uint16_t* q;  // bf16 [T][hq][128]
    const uint16_t* kc;  // bf16 [ring][hk][128]
    const uint16_t* vc;
    float* po;   // fp32 [chunks][T * hq][128]: unnormalised sums
    float* pml;  // fp32 [chunks][T * hq][2]: max, total
    int T, hq, hk, ring, lo, hi, c0;
    float scale;
};

// A block's rows against keys [lo, hi], unmasked (the block sees itself whole); a 1,024-key chunk and key head a block.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_attn(AttnArgs a) {
    using namespace ink2d;
    __shared__ float sq[kMaxQ][kD];
    __shared__ uint16_t sk[kKT][kD + 8];
    __shared__ uint16_t sv[kKT][kD];
    __shared__ float sp[kMaxQ][kKT];
    __shared__ float sm[kMaxQ], sl[kMaxQ], sa[kMaxQ];
    const int j = blockIdx.y, c = a.c0 + blockIdx.x, tid = threadIdx.x;
    const int g = a.hq / a.hk, nq = a.T * g, nqt = a.T * a.hq;
    const int k0 = max(a.lo, c * kChunk), k1 = min(a.hi + 1, (c + 1) * kChunk);
    for (int idx = tid; idx < nq * kD; idx += blockDim.x) {
        const int qi = idx / kD, d = idx % kD;
        sq[qi][d] = ink2d::bf(a.q[(static_cast<size_t>(qi / g) * a.hq + j * g + qi % g) * kD + d]);
    }
    for (int qi = tid; qi < nq; qi += blockDim.x) {
        sm[qi] = -INFINITY;
        sl[qi] = 0.0f;
    }
    const int d = tid & (kD - 1), half = tid >> 7;
    float o[kMaxQ / 2];
    for (int r = 0; r < kMaxQ / 2; ++r) o[r] = 0.0f;
    __syncthreads();
    for (int kt = k0; kt < k1; kt += kKT) {
        const int nk = min(kKT, k1 - kt);
        for (int idx = tid; idx < nk * kD; idx += blockDim.x) {
            const int kk = idx / kD, dd = idx % kD;
            const size_t at = (static_cast<size_t>((kt + kk) % a.ring) * a.hk + j) * kD + dd;
            sk[kk][dd] = a.kc[at];
            sv[kk][dd] = a.vc[at];
        }
        __syncthreads();
        for (int idx = tid; idx < nq * kKT; idx += blockDim.x) {
            const int qi = idx / kKT, kk = idx % kKT;
            float s = -INFINITY;
            if (kk < nk) {
                s = 0.0f;
                for (int dd = 0; dd < kD; ++dd) s += sq[qi][dd] * ink2d::bf(sk[kk][dd]);
                s *= a.scale;
            }
            sp[qi][kk] = s;
        }
        __syncthreads();
        for (int qi = tid; qi < nq; qi += blockDim.x) {
            float mx = sm[qi];
            for (int kk = 0; kk < nk; ++kk) mx = fmaxf(mx, sp[qi][kk]);
            const float al = expf(sm[qi] - mx);
            float sum = 0.0f;
            for (int kk = 0; kk < nk; ++kk) {
                const float p = expf(sp[qi][kk] - mx);
                sp[qi][kk] = p;
                sum += p;
            }
            sl[qi] = sl[qi] * al + sum;
            sm[qi] = mx;
            sa[qi] = al;
        }
        __syncthreads();
        for (int r = 0; r < kMaxQ / 2; ++r) {
            const int qi = half * (kMaxQ / 2) + r;
            if (qi >= nq) break;
            float acc = o[r] * sa[qi];
            for (int kk = 0; kk < nk; ++kk) acc += sp[qi][kk] * ink2d::bf(sv[kk][d]);
            o[r] = acc;
        }
        __syncthreads();
    }
    for (int r = 0; r < kMaxQ / 2; ++r) {
        const int qi = half * (kMaxQ / 2) + r;
        if (qi >= nq) break;
        const size_t rh = static_cast<size_t>(blockIdx.x) * nqt + (qi / g) * a.hq + j * g + qi % g;
        a.po[rh * kD + d] = o[r];
        if (d == 0) {
            a.pml[rh * 2] = sm[qi];
            a.pml[rh * 2 + 1] = sl[qi];
        }
    }
}

// Each (row, head)'s chunks folded in order: out bf16 [T][hq][128].
extern "C" __global__ void __launch_bounds__(128) tf_ink2_dsp_merge(const float* __restrict__ po, const float* __restrict__ pml,
                                                                    int chunks, int nqt, uint16_t* __restrict__ out) {
    using namespace ink2d;
    const size_t rh = blockIdx.x;
    const int d = threadIdx.x;
    float mx = -INFINITY;
    for (int c = 0; c < chunks; ++c) mx = fmaxf(mx, pml[(c * nqt + rh) * 2]);
    float l = 0.0f, acc = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float m = pml[(c * nqt + rh) * 2];
        const float wt = m == -INFINITY ? 0.0f : expf(m - mx);
        l += pml[(c * nqt + rh) * 2 + 1] * wt;
        acc += po[(c * nqt + rh) * kD + d] * wt;
    }
    out[rh * kD + d] = tobf(acc / l);
}

// The Markov head's context: out fp32 [rows][3R] = bias + rnn_proj[:, 2R:] . [hidden_row, f_rnn], a warp an output.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_ctx(const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ frnn,
                                                                  const uint16_t* __restrict__ W, const uint16_t* __restrict__ bias,
                                                                  float* __restrict__ out, int rows, int C, int R) {
    using namespace ink2d;
    const int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (o >= 3 * R) return;
    const uint16_t* w = W + static_cast<size_t>(o) * (2 * R + 2 * C) + 2 * R;
    float acc[kMaxRows];
    for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;
    for (int k = lane; k < 2 * C; k += 32) {
        const float wk = bf(w[k]);
        if (k < C) {
            for (int r = 0; r < kMaxRows; ++r)
                if (r < rows) acc[r] += wk * bf(hidden[static_cast<size_t>(r) * C + k]);
        } else {
            const float f = wk * bf(frnn[k - C]);
            for (int r = 0; r < kMaxRows; ++r) acc[r] += f;
        }
    }
    for (int r = 0; r < kMaxRows; ++r) {
        const float s = tf_common::warp_sum(acc[r]);
        if (lane == 0 && r < rows) out[static_cast<size_t>(r) * 3 * R + o] = s + bf(bias[o]);
    }
}

// One recurrence step (one block, R threads): raw = ctx + rnn_proj[:, :2R] . [state, w1[prev]]; gated as the bf16 ops.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_rnn(const float* __restrict__ ctx, const uint16_t* __restrict__ W,
                                                                  const uint16_t* __restrict__ w1, const int* __restrict__ walk, int j,
                                                                  uint16_t* __restrict__ state, uint16_t* __restrict__ latent, int R, int C) {
    using namespace ink2d;
    __shared__ float in[512];
    __shared__ float raw[768];
    const int c = threadIdx.x, lane = c & 31, wp = c >> 5, nw = blockDim.x >> 5;
    const size_t prev = static_cast<size_t>(walk[j]);
    in[c] = bf(state[c]);
    in[R + c] = bf(w1[prev * R + c]);
    __syncthreads();
    const int ld = 2 * R + 2 * C;
    for (int o = wp; o < 3 * R; o += nw) {
        float s = 0.0f;
        for (int k = lane; k < 2 * R; k += 32) s += bf(W[static_cast<size_t>(o) * ld + k]) * in[k];
        s = tf_common::warp_sum(s);
        if (lane == 0) raw[o] = s + ctx[o];
    }
    __syncthreads();
    const float gate = bfr(1.0f / (1.0f + expf(-bfr(raw[c]))));
    const float cand = bfr(tanhf(bfr(raw[R + c])));
    const float keep = bfr(gate * in[c]);
    const float upd = bfr(bfr(1.0f - gate) * cand);
    state[c] = tobf(keep + upd);
    latent[c] = tobf(tanhf(bfr(raw[2 * R + c])));
}

// A step's logits over this rank's vocabulary: softcap(bf16(base + bf16(fold_bias + fold . latent))), -inf past valid.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_vocab(const uint16_t* __restrict__ base, const uint16_t* __restrict__ latent,
                                                                    const uint16_t* __restrict__ fold, const uint16_t* __restrict__ fbias,
                                                                    float cap, int valid, int nv, float* __restrict__ out) {
    using namespace ink2d;
    const int v = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= nv) return;
    const uint16_t* f = fold + static_cast<size_t>(v) * 256;
    float s = 0.0f;
    for (int k = lane; k < 256; k += 32) s += bf(latent[k]) * bf(f[k]);
    s = tf_common::warp_sum(s);
    if (lane != 0) return;
    const float b = bfr(s + bf(fbias[v]));
    const float x = bfr(bf(base[v]) + b);
    out[v] = v < valid ? bfr(tanhf(x / cap) * cap) : -INFINITY;
}

// tf_ink2_dsp_vocab for `rows` streams at once (base rows base_ld apart): each fold row read once, sums as its order.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_vocab_rows(const uint16_t* __restrict__ base, long long base_ld,
                                                                         const uint16_t* __restrict__ latent,
                                                                         const uint16_t* __restrict__ fold,
                                                                         const uint16_t* __restrict__ fbias, float cap, int valid,
                                                                         int nv, int rows, float* __restrict__ out) {
    using namespace ink2d;
    const int v = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= nv) return;
    const uint16_t* f = fold + static_cast<size_t>(v) * 256;
    float w[8];
    for (int q = 0; q < 8; ++q) w[q] = bf(f[lane + 32 * q]);
    const float fb = bf(fbias[v]);
    for (int r = 0; r < rows; ++r) {
        const uint16_t* lt = latent + static_cast<size_t>(r) * 256;
        float s = 0.0f;
        for (int q = 0; q < 8; ++q) s += bf(lt[lane + 32 * q]) * w[q];
        s = tf_common::warp_sum(s);
        if (lane == 0) {
            const float b = bfr(s + fb);
            const float x = bfr(bf(base[r * base_ld + v]) + b);
            out[static_cast<size_t>(r) * nv + v] = v < valid ? bfr(tanhf(x / cap) * cap) : -INFINITY;
        }
    }
}

// tf_ink2_dsp_pick_merge for `rows` streams, a block a stream: rank q's pick of row r at (q * rows + r) * 16 bytes.
extern "C" __global__ void tf_ink2_dsp_pick_rows(const unsigned char* __restrict__ picks, int world, int rows,
                                                 int* __restrict__ walk, int T, int j) {
    const int r = blockIdx.x;
    tf_common::dspark_pick<0x7fffffff>(picks + (size_t)r * 16, world, rows * 16, walk + (size_t)r * T, j);
}

// The ranks' (value, id) picks to walk[j + 1]: MiniMax M3's merge, with 0x7fffffff when no value beats -Inf.
extern "C" __global__ void tf_ink2_dsp_pick_merge(const unsigned char* __restrict__ picks, int world, int stride,
                                                  int* __restrict__ walk, int j) {
    tf_common::dspark_pick<0x7fffffff>(picks, world, stride, walk, j);
}

// Mini-only bridge: copy a target visit row into its interleaved four-tap block.
extern "C" __global__ void tf_ink2_mini_tap(const uint16_t* src, uint16_t* taps, int rows, int channel, int width) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < width) taps[(static_cast<size_t>(row) * 4 + channel) * width + col] =
        src[static_cast<size_t>(row) * width + col];
}

// Mini's hidden_out cannot use DSpark's vocabulary fold: its output goes through the target unembedding.
extern "C" __global__ void tf_ink2_mini_hidden(const uint16_t* y, long long ystride,
                                               const uint16_t* latent, const uint16_t* w,
                                               const uint16_t* bias, uint16_t* out, int width, int rank) {
    const int stream = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < width; c += gridDim.x * blockDim.x) {
        float v = ink2d::bf(y[static_cast<size_t>(stream) * ystride + c]) + ink2d::bf(bias[c]);
        for (int r = 0; r < rank; ++r)
            v += ink2d::bf(w[static_cast<size_t>(c) * rank + r]) *
                 ink2d::bf(latent[static_cast<size_t>(stream) * rank + r]);
        out[static_cast<size_t>(stream) * width + c] = ink2d::tobf(v);
    }
}

#include "inkling2/dspark_many.cuh"
#include "blackfold/inkling2_kernels.hpp"
#include <cuda_fp16.h>

static __global__ void __launch_bounds__(256)
bf_ink2_quantize_q4_g32(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst_q4,
                        __half* __restrict__ dst_sc, int rows, int cols) {
    const int n_groups = cols >> 5;
    const int g_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g_idx >= rows * n_groups) return;
    const int row = g_idx / n_groups;
    const int g = g_idx % n_groups;
    const size_t base = static_cast<size_t>(row) * cols + (g << 5);
    const float v = ink2d::bf(src[base + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = amax > 0.0f ? (amax / 7.0f) : 0.0f;
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-7, min(7, q)) + 8;  // stored in [1..15], centered at 8
    const int partner = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) {
        dst_q4[(base >> 1) + (lane >> 1)] = static_cast<uint8_t>((q & 0xF) | ((partner & 0xF) << 4));
    }
    if (lane == 0) {
        dst_sc[static_cast<size_t>(row) * n_groups + g] = __float2half(scale);
    }
}

// Fast 1-row Q4 group-32 GEMV for DSpark draft unembed: 8 warps/block = 8 vocab rows/block.
static __global__ void __launch_bounds__(256)
bf_ink2_dsp_unembed_q4(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w_q4,
                       const __half* __restrict__ w_sc, float* __restrict__ out,
                       int vocab, int cols) {
    __shared__ float sx[2304];
    for (int c = threadIdx.x; c < cols; c += blockDim.x) sx[c] = ink2d::bf(x[c]);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * 8 + warp;
    if (v >= vocab) return;

    const int n_groups = cols >> 5;
    const uint8_t* wrow = w_q4 + static_cast<size_t>(v) * (cols >> 1);
    const __half* srow = w_sc + static_cast<size_t>(v) * n_groups;

    float acc = 0.0f;
    // Each lane processes 2 elements (1 packed byte) across 2 groups per step? Even simpler:
    // lane 0..15 handles even group g, lane 16..31 handles group g+1 (2 groups = 64 elems per iter)!
    const int half_lane = lane & 15;
    const int g_off = lane >> 4;  // 0 or 1
    for (int g = 0; g < n_groups; g += 2) {
        const int gg = g + g_off;
        if (gg < n_groups) {
            const float sc = __half2float(srow[gg]);
            const uint8_t b = wrow[(gg << 4) + half_lane];
            const float q0 = static_cast<float>(static_cast<int>(b & 0xF) - 8);
            const float q1 = static_cast<float>(static_cast<int>(b >> 4) - 8);
            const int c0 = (gg << 5) + (half_lane << 1);
            acc += sc * (q0 * sx[c0] + q1 * sx[c0 + 1]);
        }
    }
    acc = tf_common::warp_sum(acc);
    if (lane == 0) out[v] = acc;
}

static __global__ void __launch_bounds__(256)
bf_ink2_dsp_silu(const uint16_t* __restrict__ gu, uint16_t* __restrict__ out,
                 int rows, int inter) {
    const int row = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || c >= inter) return;
    const size_t base = static_cast<size_t>(row) * (2 * inter);
    const float g = ink2d::bf(gu[base + c]);
    const float u = ink2d::bf(gu[base + inter + c]);
    const float s = g / (1.0f + expf(-g));
    out[static_cast<size_t>(row) * inter + c] = ink2d::tobf(s * u);
}

static __global__ void __launch_bounds__(256)
bf_ink2_dsp_fill_mask(const uint16_t* __restrict__ mask, uint16_t* __restrict__ dst,
                      int n_rows, int width) {
    const int row = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n_rows && c < width) {
        dst[static_cast<size_t>(row) * width + c] = mask[c];
    }
}

// Device-pos variant of tf_ink2_dsp_qk for zero-recapture CUDA Graph execution.
extern "C" __global__ void __launch_bounds__(64)
tf_ink2_dsp_qk_dev(QkArgs a, const int* __restrict__ pos_dev) {
    using namespace ink2d;
    __shared__ float sh[32];
    const int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const bool isq = h < a.hq;
    const uint16_t* x = a.x + row * a.ld + static_cast<long long>(h) * kD;
    const float x0 = ink2d::bf(x[i]), x1 = ink2d::bf(x[i + 64]);
    const float inv = 1.0f / sqrtf(blockSum(x0 * x0 + x1 * x1, sh) / kD + a.eps);
    const uint16_t* w = isq ? a.qw : a.kw;
    const float y0 = bfr(x0 * inv * ink2d::bf(w[i])), y1 = bfr(x1 * inv * ink2d::bf(w[i + 64]));
    const int pos = (*pos_dev) + row;
    const float f = static_cast<float>(pos) * (1.0f / powf(a.theta, static_cast<float>(2 * i) / kD));
    const float co = cosf(f), si = sinf(f);
    const uint16_t o0 = tobf(y0 * co - y1 * si), o1 = tobf(y1 * co + y0 * si);
    if (isq) {
        uint16_t* q = a.q + (static_cast<size_t>(row) * a.hq + h) * kD;
        q[i] = o0;
        q[i + 64] = o1;
        return;
    }
    const int j = h - a.hq;
    const size_t at = (static_cast<size_t>(pos % a.ring) * a.hk + j) * kD;
    a.kc[at + i] = o0;
    a.kc[at + i + 64] = o1;
    const uint16_t* v = a.x + row * a.ld + static_cast<long long>(a.hq + a.hk + j) * kD;
    a.vc[at + i] = v[i];
    a.vc[at + i + 64] = v[i + 64];
}

// Device-pos variant of tf_ink2_dsp_attn for CUDA Graph execution across context buckets.
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_dsp_attn_dev(AttnArgs a, const int* __restrict__ pos_dev, int win) {
    using namespace ink2d;
    const int p = *pos_dev;
    const int hi = p + a.T - 1;
    const int lo = (p + a.T > win) ? (p + a.T - win) : 0;
    const int c0 = lo / kChunk;
    const int actual_chunks = hi / kChunk - c0 + 1;
    if (static_cast<int>(blockIdx.x) >= actual_chunks) return;

    __shared__ float sq[kMaxQ][kD];
    __shared__ uint16_t sk[kKT][kD + 8];
    __shared__ uint16_t sv[kKT][kD];
    __shared__ float sp[kMaxQ][kKT];
    __shared__ float sm[kMaxQ], sl[kMaxQ], sa[kMaxQ];
    const int j = blockIdx.y, c = c0 + blockIdx.x, tid = threadIdx.x;
    const int g = a.hq / a.hk, nq = a.T * g, nqt = a.T * a.hq;
    const int k0 = max(lo, c * kChunk), k1 = min(hi + 1, (c + 1) * kChunk);
    for (int idx = tid; idx < nq * kD; idx += blockDim.x) {
        const int qi = idx / kD, d = idx % kD;
        sq[qi][d] = ink2d::bf(a.q[(static_cast<size_t>(qi / g) * a.hq + j * g + qi % g) * kD + d]);
    }
    for (int qi = tid; qi < nq; qi += blockDim.x) {
        sm[qi] = -INFINITY;
        sl[qi] = 0.0f;
    }
    const int d = tid & (kD - 1), half = tid >> 7;
    float o[kMaxQ / 2];
    for (int r = 0; r < kMaxQ / 2; ++r) o[r] = 0.0f;
    __syncthreads();
    for (int kt = k0; kt < k1; kt += kKT) {
        const int nk = min(kKT, k1 - kt);
        for (int idx = tid; idx < nk * kD; idx += blockDim.x) {
            const int kk = idx / kD, dd = idx % kD;
            const size_t at = (static_cast<size_t>((kt + kk) % a.ring) * a.hk + j) * kD + dd;
            sk[kk][dd] = a.kc[at];
            sv[kk][dd] = a.vc[at];
        }
        __syncthreads();
        for (int idx = tid; idx < nq * kKT; idx += blockDim.x) {
            const int qi = idx / kKT, kk = idx % kKT;
            float s = -INFINITY;
            if (kk < nk) {
                s = 0.0f;
                for (int dd = 0; dd < kD; ++dd) s += sq[qi][dd] * ink2d::bf(sk[kk][dd]);
                s *= a.scale;
            }
            sp[qi][kk] = s;
        }
        __syncthreads();
        for (int qi = tid; qi < nq; qi += blockDim.x) {
            float mx = sm[qi];
            for (int kk = 0; kk < nk; ++kk) mx = fmaxf(mx, sp[qi][kk]);
            const float al = expf(sm[qi] - mx);
            float sum = 0.0f;
            for (int kk = 0; kk < nk; ++kk) {
                const float p_w = expf(sp[qi][kk] - mx);
                sp[qi][kk] = p_w;
                sum += p_w;
            }
            sl[qi] = sl[qi] * al + sum;
            sm[qi] = mx;
            sa[qi] = al;
        }
        __syncthreads();
        for (int r = 0; r < kMaxQ / 2; ++r) {
            const int qi = half * (kMaxQ / 2) + r;
            if (qi >= nq) break;
            float acc = o[r] * sa[qi];
            for (int kk = 0; kk < nk; ++kk) acc += sp[qi][kk] * ink2d::bf(sv[kk][d]);
            o[r] = acc;
        }
        __syncthreads();
    }
    for (int r = 0; r < kMaxQ / 2; ++r) {
        const int qi = half * (kMaxQ / 2) + r;
        if (qi >= nq) break;
        const size_t rh = static_cast<size_t>(blockIdx.x) * nqt + (qi / g) * a.hq + j * g + qi % g;
        a.po[rh * kD + d] = o[r];
        if (d == 0) {
            a.pml[rh * 2] = sm[qi];
            a.pml[rh * 2 + 1] = sl[qi];
        }
    }
}

// Device-pos variant of tf_ink2_dsp_merge folding only active chunks [0, actual_chunks).
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_dsp_merge_dev(const float* __restrict__ po, const float* __restrict__ pml,
                      const int* __restrict__ pos_dev, int T, int win, int nqt,
                      uint16_t* __restrict__ out) {
    using namespace ink2d;
    const int p = *pos_dev;
    const int hi = p + T - 1;
    const int lo = (p + T > win) ? (p + T - win) : 0;
    const int chunks = hi / kChunk - (lo / kChunk) + 1;
    const size_t rh = blockIdx.x;
    const int d = threadIdx.x;
    float mx = -INFINITY;
    for (int c = 0; c < chunks; ++c) mx = fmaxf(mx, pml[(c * nqt + rh) * 2]);
    float l = 0.0f, acc = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float m = pml[(c * nqt + rh) * 2];
        const float wt = m == -INFINITY ? 0.0f : expf(m - mx);
        l += pml[(c * nqt + rh) * 2 + 1] * wt;
        acc += po[(c * nqt + rh) * kD + d] * wt;
    }
    out[rh * kD + d] = tobf(acc / l);
}

namespace bf::inkling2 {

void launch_mini_tap(uint64_t src_bf16, uint64_t taps_bf16, uint32_t rows, uint32_t channel,
                     uint32_t width, Stream s) {
    if (rows == 0 || width == 0) return;
    tf_ink2_mini_tap<<<dim3((width + 255u) / 256u, rows), dim3(256), 0, s>>>(
        reinterpret_cast<const uint16_t*>(src_bf16), reinterpret_cast<uint16_t*>(taps_bf16),
        static_cast<int>(rows), static_cast<int>(channel), static_cast<int>(width));
}

void launch_dsp_mix(uint64_t taps_bf16, uint64_t alpha_f32, uint64_t w_bf16, uint64_t out_bf16,
                    uint32_t rows, uint32_t taps_n, uint32_t c, float eps, Stream s) {
    if (rows == 0) return;
    tf_ink2_dsp_mix<<<dim3(rows), dim3(512), 0, s>>>(
        reinterpret_cast<const uint16_t*>(taps_bf16), reinterpret_cast<const float*>(alpha_f32),
        reinterpret_cast<const uint16_t*>(w_bf16), reinterpret_cast<uint16_t*>(out_bf16),
        static_cast<int>(taps_n), static_cast<int>(c), eps);
}

void launch_dsp_addnorm(uint64_t resid_bf16, uint64_t parts_f32, int32_t nparts,
                        int64_t part_stride, uint64_t w_bf16, uint64_t out_bf16,
                        uint32_t rows, uint32_t c, float eps, Stream s) {
    if (rows == 0) return;
    tf_ink2_dsp_addnorm<<<dim3(rows), dim3(512), 0, s>>>(
        reinterpret_cast<uint16_t*>(resid_bf16), reinterpret_cast<const float*>(parts_f32),
        nparts, static_cast<long long>(part_stride),
        reinterpret_cast<const uint16_t*>(w_bf16), reinterpret_cast<uint16_t*>(out_bf16),
        static_cast<int>(c), eps);
}

void launch_dsp_qk(uint64_t x_bf16, uint64_t qw_bf16, uint64_t kw_bf16, uint64_t q_bf16,
                   uint64_t kc_bf16, uint64_t vc_bf16, int64_t ld, uint32_t rows,
                   int32_t hq, int32_t hk, int32_t ring, int32_t pos0, float eps,
                   float theta, Stream s) {
    if (rows == 0) return;
    QkArgs a{};
    a.x = reinterpret_cast<const uint16_t*>(x_bf16);
    a.qw = reinterpret_cast<const uint16_t*>(qw_bf16);
    a.kw = reinterpret_cast<const uint16_t*>(kw_bf16);
    a.q = reinterpret_cast<uint16_t*>(q_bf16);
    a.kc = reinterpret_cast<uint16_t*>(kc_bf16);
    a.vc = reinterpret_cast<uint16_t*>(vc_bf16);
    a.ld = static_cast<long long>(ld);
    a.hq = hq;
    a.hk = hk;
    a.ring = ring;
    a.pos0 = pos0;
    a.eps = eps;
    a.theta = theta;
    tf_ink2_dsp_qk<<<dim3(rows, static_cast<uint32_t>(hq + hk)), dim3(64), 0, s>>>(a);
}

void launch_dsp_qk_dev(uint64_t x_bf16, uint64_t qw_bf16, uint64_t kw_bf16, uint64_t q_bf16,
                       uint64_t kc_bf16, uint64_t vc_bf16, int64_t ld, uint32_t rows,
                       int32_t hq, int32_t hk, int32_t ring, uint64_t pos_dev, float eps,
                       float theta, Stream s) {
    if (rows == 0) return;
    QkArgs a{};
    a.x = reinterpret_cast<const uint16_t*>(x_bf16);
    a.qw = reinterpret_cast<const uint16_t*>(qw_bf16);
    a.kw = reinterpret_cast<const uint16_t*>(kw_bf16);
    a.q = reinterpret_cast<uint16_t*>(q_bf16);
    a.kc = reinterpret_cast<uint16_t*>(kc_bf16);
    a.vc = reinterpret_cast<uint16_t*>(vc_bf16);
    a.ld = static_cast<long long>(ld);
    a.hq = hq;
    a.hk = hk;
    a.ring = ring;
    a.pos0 = 0;
    a.eps = eps;
    a.theta = theta;
    tf_ink2_dsp_qk_dev<<<dim3(rows, static_cast<uint32_t>(hq + hk)), dim3(64), 0, s>>>(
        a, reinterpret_cast<const int*>(pos_dev));
}

void launch_dsp_attend(uint64_t q_bf16, uint64_t kc_bf16, uint64_t vc_bf16,
                       uint64_t po_f32, uint64_t pml_f32, uint64_t out_bf16,
                       int32_t T, int32_t hq, int32_t hk, int32_t ring,
                       int32_t lo, int32_t hi, float scale, Stream s) {
    const int32_t c0 = lo / ink2d::kChunk;
    const int32_t n_chunks = hi / ink2d::kChunk - c0 + 1;
    AttnArgs a{};
    a.q = reinterpret_cast<const uint16_t*>(q_bf16);
    a.kc = reinterpret_cast<const uint16_t*>(kc_bf16);
    a.vc = reinterpret_cast<const uint16_t*>(vc_bf16);
    a.po = reinterpret_cast<float*>(po_f32);
    a.pml = reinterpret_cast<float*>(pml_f32);
    a.T = T;
    a.hq = hq;
    a.hk = hk;
    a.ring = ring;
    a.lo = lo;
    a.hi = hi;
    a.c0 = c0;
    a.scale = scale;
    tf_ink2_dsp_attn<<<dim3(static_cast<uint32_t>(n_chunks), static_cast<uint32_t>(hk)), dim3(256), 0, s>>>(a);
    tf_ink2_dsp_merge<<<dim3(static_cast<uint32_t>(T * hq)), dim3(128), 0, s>>>(
        reinterpret_cast<const float*>(po_f32), reinterpret_cast<const float*>(pml_f32),
        n_chunks, T * hq, reinterpret_cast<uint16_t*>(out_bf16));
}

void launch_dsp_attend_dev(uint64_t q_bf16, uint64_t kc_bf16, uint64_t vc_bf16,
                           uint64_t po_f32, uint64_t pml_f32, uint64_t out_bf16,
                           int32_t T, int32_t hq, int32_t hk, int32_t ring,
                           uint64_t pos_dev, int32_t win, int32_t grid_chunks,
                           float scale, Stream s) {
    if (grid_chunks <= 0) return;
    AttnArgs a{};
    a.q = reinterpret_cast<const uint16_t*>(q_bf16);
    a.kc = reinterpret_cast<const uint16_t*>(kc_bf16);
    a.vc = reinterpret_cast<const uint16_t*>(vc_bf16);
    a.po = reinterpret_cast<float*>(po_f32);
    a.pml = reinterpret_cast<float*>(pml_f32);
    a.T = T;
    a.hq = hq;
    a.hk = hk;
    a.ring = ring;
    a.lo = 0;
    a.hi = 0;
    a.c0 = 0;
    a.scale = scale;
    tf_ink2_dsp_attn_dev<<<dim3(static_cast<uint32_t>(grid_chunks), static_cast<uint32_t>(hk)), dim3(256), 0, s>>>(
        a, reinterpret_cast<const int*>(pos_dev), win);
    tf_ink2_dsp_merge_dev<<<dim3(static_cast<uint32_t>(T * hq)), dim3(128), 0, s>>>(
        reinterpret_cast<const float*>(po_f32), reinterpret_cast<const float*>(pml_f32),
        reinterpret_cast<const int*>(pos_dev), T, win, T * hq,
        reinterpret_cast<uint16_t*>(out_bf16));
}

void launch_dsp_fill_mask(uint64_t mask_bf16, uint64_t dst_bf16, uint32_t n_rows,
                          uint32_t width, Stream s) {
    if (n_rows == 0 || width == 0) return;
    bf_ink2_dsp_fill_mask<<<dim3((width + 255u) / 256u, n_rows), dim3(256), 0, s>>>(
        reinterpret_cast<const uint16_t*>(mask_bf16), reinterpret_cast<uint16_t*>(dst_bf16),
        static_cast<int>(n_rows), static_cast<int>(width));
}

void launch_dsp_silu(uint64_t gu_bf16, uint64_t out_bf16, uint32_t rows, uint32_t inter,
                     Stream s) {
    if (rows == 0 || inter == 0) return;
    bf_ink2_dsp_silu<<<dim3((inter + 255u) / 256u, rows), dim3(256), 0, s>>>(
        reinterpret_cast<const uint16_t*>(gu_bf16), reinterpret_cast<uint16_t*>(out_bf16),
        static_cast<int>(rows), static_cast<int>(inter));
}

void launch_dsp_ctx(uint64_t hidden_bf16, uint64_t frnn_bf16, uint64_t w_bf16,
                    uint64_t bias_bf16, uint64_t out_f32, uint32_t rows, uint32_t c,
                    uint32_t r, Stream s) {
    tf_ink2_dsp_ctx<<<dim3((3u * r + 7u) / 8u), dim3(256), 0, s>>>(
        reinterpret_cast<const uint16_t*>(hidden_bf16),
        reinterpret_cast<const uint16_t*>(frnn_bf16),
        reinterpret_cast<const uint16_t*>(w_bf16),
        reinterpret_cast<const uint16_t*>(bias_bf16),
        reinterpret_cast<float*>(out_f32),
        static_cast<int>(rows), static_cast<int>(c), static_cast<int>(r));
}

void launch_dsp_rnn(uint64_t ctx_f32, uint64_t w_bf16, uint64_t w1_bf16, uint64_t walk_i32,
                    int32_t step_j, uint64_t state_bf16, uint64_t latent_bf16,
                    uint32_t r, uint32_t c, Stream s) {
    tf_ink2_dsp_rnn<<<dim3(1), dim3(r), 0, s>>>(
        reinterpret_cast<const float*>(ctx_f32), reinterpret_cast<const uint16_t*>(w_bf16),
        reinterpret_cast<const uint16_t*>(w1_bf16), reinterpret_cast<const int*>(walk_i32),
        step_j, reinterpret_cast<uint16_t*>(state_bf16),
        reinterpret_cast<uint16_t*>(latent_bf16), static_cast<int>(r), static_cast<int>(c));
}

void launch_mini_hidden(uint64_t y_bf16, int64_t y_stride, uint64_t latent_bf16,
                        uint64_t w_bf16, uint64_t bias_bf16, uint64_t out_bf16,
                        uint32_t width, uint32_t rank, Stream s) {
    tf_ink2_mini_hidden<<<dim3((width + 255u) / 256u, 1), dim3(256), 0, s>>>(
        reinterpret_cast<const uint16_t*>(y_bf16), static_cast<long long>(y_stride),
        reinterpret_cast<const uint16_t*>(latent_bf16),
        reinterpret_cast<const uint16_t*>(w_bf16),
        reinterpret_cast<const uint16_t*>(bias_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        static_cast<int>(width), static_cast<int>(rank));
}

void launch_quantize_q4_g32(uint64_t src_bf16, uint64_t dst_q4, uint64_t dst_scales_f16,
                            uint32_t rows, uint32_t cols, Stream s) {
    const uint32_t n_groups = rows * (cols / 32u);
    bf_ink2_quantize_q4_g32<<<dim3((n_groups + 7u) / 8u), dim3(256), 0, s>>>(
        reinterpret_cast<const uint16_t*>(src_bf16), reinterpret_cast<uint8_t*>(dst_q4),
        reinterpret_cast<__half*>(dst_scales_f16), static_cast<int>(rows), static_cast<int>(cols));
}

void launch_dsp_unembed_q4(uint64_t x_bf16, uint64_t w_q4, uint64_t w_scales_f16,
                           uint64_t out_f32, uint32_t vocab, uint32_t cols, Stream s) {
    bf_ink2_dsp_unembed_q4<<<dim3((vocab + 7u) / 8u), dim3(256), 0, s>>>(
        reinterpret_cast<const uint16_t*>(x_bf16), reinterpret_cast<const uint8_t*>(w_q4),
        reinterpret_cast<const __half*>(w_scales_f16), reinterpret_cast<float*>(out_f32),
        static_cast<int>(vocab), static_cast<int>(cols));
}

}  // namespace bf::inkling2
