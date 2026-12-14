// DFlash2 drafter kernels (ours, after z-lab/dflash, MIT): taps, norms+rope, convs, SwiGLU, ring and block attention.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "glm_pdl.cuh"

namespace {
constexpr int D = 4096;
constexpr int HD = 128;
constexpr int KVH = 8;
constexpr int QH = 32;
constexpr int KVW = KVH * HD;  // 1024
constexpr int WIN = 2048;      // the sliding window (and the ring's slots)
constexpr int BLOCK = 8;
constexpr int GROUP = 16;  // channels sharing one dynamic tap weight
constexpr int GROUPS = D / GROUP;
constexpr int CH = 16;  // key chunks of the chunked attention (df_attn_part: a block a kv head and chunk)

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 tobf(float x) { return __float2bfloat16_rn(x); }

// The ring of one layer: K then V, [WIN][KVW] each, layers one after another.
__device__ __forceinline__ __nv_bfloat16* ringK(uint64_t base, int layer) {
    return reinterpret_cast<__nv_bfloat16*>(base) + (long long)layer * 2 * WIN * KVW;
}
__device__ __forceinline__ __nv_bfloat16* ringV(uint64_t base, int layer) { return ringK(base, layer) + (long long)WIN * KVW; }

// Qwen3's per-head RMSNorm then rotate-half RoPE of one head (64 threads: dims d and d + 64), in place or to out.
__device__ __forceinline__ void normRope(const __nv_bfloat16* x, const __nv_bfloat16* w, float eps, long long pos, float theta,
                                         __nv_bfloat16* out, float* red) {
    const int d = threadIdx.x;  // 0..63
    const float a = bf(x[d]), b = bf(x[d + 64]);
    float s = a * a + b * b;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    const float rinv = rsqrtf((red[0] + red[1]) / HD + eps);
    __syncthreads();
    const float na = bf(tobf(bf(w[d]) * bf(tobf(a * rinv))));
    const float nb = bf(tobf(bf(w[d + 64]) * bf(tobf(b * rinv))));
    const float inv = powf(theta, -(float)(2 * d) / HD);
    const float ang = (float)pos * inv;
    const float c = cosf(ang), sn = sinf(ang);
    out[d] = tobf(na * c - nb * sn);
    out[d + 64] = tobf(nb * c + na * sn);
}
}  // namespace

// A target layer's residual, its 4 streams' mean (TF_GLM_DFLASH2_TAP=s0: stream 0), into column block ``slot``.
extern "C" __global__ void df_tap(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int slot, int mode) {
    glm_pdl::enter();
    const int r = blockIdx.x;
    const __nv_bfloat16* xr = x + (long long)r * 4 * D;
    __nv_bfloat16* o = out + (long long)r * 5 * D + (long long)slot * D;
    for (int d = blockIdx.y * 1024 + threadIdx.x; d < (blockIdx.y + 1) * 1024; d += blockDim.x) {
        if (mode == 1) {
            o[d] = xr[d];
            continue;
        }
        const float a = ((bf(xr[d]) + bf(xr[D + d])) + bf(xr[2 * D + d])) + bf(xr[3 * D + d]);
        o[d] = tobf(a / 4.0f);
    }
}

// The block's queries (fused qkv, stride ldq) normed and rotated at pos[r] into q, keys into kb, values into vb.
extern "C" __global__ void df_block_qkv(const __nv_bfloat16* __restrict__ qkv, int ldq, const __nv_bfloat16* __restrict__ qn,
                                        const __nv_bfloat16* __restrict__ kn, const int* __restrict__ pos, float eps, float theta,
                                        __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ kb, __nv_bfloat16* __restrict__ vb) {
    glm_pdl::enter();
    __shared__ float red[2];
    const int r = blockIdx.x, h = blockIdx.y;
    const __nv_bfloat16* row = qkv + (long long)r * ldq;
    if (h < QH) {
        normRope(row + h * HD, qn, eps, pos[r], theta, q + (long long)r * QH * HD + h * HD, red);
    } else {
        const int kh = h - QH;
        normRope(row + QH * HD + kh * HD, kn, eps, pos[r], theta, kb + (long long)r * KVW + kh * HD, red);
        const __nv_bfloat16* v = row + QH * HD + KVW + kh * HD;
        __nv_bfloat16* vo = vb + (long long)r * KVW + kh * HD;
        vo[threadIdx.x] = v[threadIdx.x];
        vo[threadIdx.x + 64] = v[threadIdx.x + 64];
    }
}

// Context rows' keys and values (k | v) normed, rotated at pos[r], into rings[r] at slot pos % WIN of ``layer``.
extern "C" __global__ void df_ctx_kv(const __nv_bfloat16* __restrict__ kv, const __nv_bfloat16* __restrict__ kn,
                                     const long long* __restrict__ pos, const uint64_t* __restrict__ rings, int layer, float eps,
                                     float theta) {
    glm_pdl::enter();
    __shared__ float red[2];
    const int r = blockIdx.x, kh = blockIdx.y;
    const long long p = pos[r];
    const int slot = (int)(p % WIN);
    const __nv_bfloat16* row = kv + (long long)r * 2 * KVW;
    normRope(row + kh * HD, kn, eps, p, theta, ringK(rings[r], layer) + (long long)slot * KVW + kh * HD, red);
    __nv_bfloat16* vo = ringV(rings[r], layer) + (long long)slot * KVW + kh * HD;
    vo[threadIdx.x] = row[KVW + kh * HD + threadIdx.x];
    vo[threadIdx.x + 64] = row[KVW + kh * HD + threadIdx.x + 64];
}

// Two-tap dynamic causal conv over a block: y[t] = sum_o (base[o] + dyn[t][o][c / 16]) * z[t - o]; add or store.
extern "C" __global__ void df_conv(const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ dyn, int which,
                                   const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ out, int add) {
    glm_pdl::enter();
    const int r = blockIdx.x, t = r % BLOCK;
    const __nv_bfloat16* dr = dyn + (long long)r * 4 * GROUPS + which * 2 * GROUPS;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x) {
        const int g = c / GROUP;
        float y = (bf(base[c]) + bf(dr[g])) * bf(z[(long long)r * D + c]);
        if (t > 0) y += (bf(base[D + c]) + bf(dr[GROUPS + g])) * bf(z[(long long)(r - 1) * D + c]);
        __nv_bfloat16* o = out + (long long)r * D + c;
        *o = add ? tobf(bf(*o) + bf(tobf(y))) : tobf(y);
    }
}

// SwiGLU over [gate | up] rows (width F each): bf16(bf16(silu(g)) * u). grid (R, ceil(F / 1024)), 256 threads.
extern "C" __global__ void df_swiglu(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ out, int F) {
    glm_pdl::enter();
    const int r = blockIdx.x;
    const __nv_bfloat16* g = gu + (long long)r * 2 * F;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024 && c < F; c += blockDim.x) {
        const float x = bf(g[c]);
        const float s = bf(tobf(x / (1.0f + expf(-x))));
        out[(long long)r * F + c] = tobf(s * bf(g[F + c]));
    }
}

// Each block's 8 rows attend to their ring's window (max(from, p - 2047) .. start - 1) and all 8 block keys.
extern "C" __global__ void __launch_bounds__(256) df_attn(const __nv_bfloat16* q, const __nv_bfloat16* kb,
                                                          const __nv_bfloat16* vb, const uint64_t* rings,
                                                          const long long* starts, const long long* froms,
                                                          int layer, float scale, __nv_bfloat16* __restrict__ o) {
    glm_pdl::enter();
    const int s = blockIdx.x, kh = blockIdx.y;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = s * BLOCK + j;
    const long long start = starts[s], p = start + j;
    long long lo = p - (WIN - 1);
    if (lo < froms[s]) lo = froms[s];
    if (lo < 0) lo = 0;
    float qv[4][4], m[4], l[4], acc[4][4];
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* qh = q + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        for (int i = 0; i < 4; ++i) qv[h][i] = bf(qh[i]) * scale;
        m[h] = -INFINITY;
        l[h] = 0.f;
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.f;
    }
    const __nv_bfloat16* K = ringK(rings[s], layer);
    const __nv_bfloat16* V = ringV(rings[s], layer);
    const long long n_ctx = start > lo ? start - lo : 0;
    for (long long n = 0; n < n_ctx + BLOCK; ++n) {
        const __nv_bfloat16 *kr, *vr;
        if (n < n_ctx) {
            const int slot = (int)((lo + n) % WIN);
            kr = K + (long long)slot * KVW + kh * HD + lane * 4;
            vr = V + (long long)slot * KVW + kh * HD + lane * 4;
        } else {
            const long long rb = (long long)s * BLOCK + (n - n_ctx);
            kr = kb + rb * KVW + kh * HD + lane * 4;
            vr = vb + rb * KVW + kh * HD + lane * 4;
        }
        float kf[4], vf[4];
        for (int i = 0; i < 4; ++i) {
            kf[i] = bf(kr[i]);
            vf[i] = bf(vr[i]);
        }
        for (int h = 0; h < 4; ++h) {
            float d = qv[h][0] * kf[0] + qv[h][1] * kf[1] + qv[h][2] * kf[2] + qv[h][3] * kf[3];
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            const float mn = fmaxf(m[h], d);
            const float corr = __expf(m[h] - mn), pe = __expf(d - mn);
            l[h] = l[h] * corr + pe;
            for (int i = 0; i < 4; ++i) acc[h][i] = acc[h][i] * corr + pe * vf[i];
            m[h] = mn;
        }
    }
    for (int h = 0; h < 4; ++h) {
        __nv_bfloat16* oh = o + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        const float inv = 1.0f / l[h];
        for (int i = 0; i < 4; ++i) oh[i] = tobf(acc[h][i] * inv);
    }
}

// df_attn split over CH key chunks (running max, sum, fp32 output), merged by df_attn_merge: not latency-bound.
extern "C" __global__ void __launch_bounds__(256) df_attn_part(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kb,
        const __nv_bfloat16* __restrict__ vb, const uint64_t* __restrict__ rings, const long long* __restrict__ starts,
        const long long* __restrict__ froms, int layer, float scale, float* __restrict__ pm, float* __restrict__ pl,
        float* __restrict__ pacc) {
    glm_pdl::enter();
    const int s = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = s * BLOCK + j;
    const long long start = starts[s], p = start + j;
    long long lo = p - (WIN - 1);
    if (lo < froms[s]) lo = froms[s];
    if (lo < 0) lo = 0;
    const long long n_ctx = start > lo ? start - lo : 0;
    const long long T = n_ctx + BLOCK, L = (T + CH - 1) / CH;
    const long long n0 = (long long)c * L, n1 = n0 + L < T ? n0 + L : T;
    float qv[4][4], m[4], l[4], acc[4][4];
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* qh = q + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        for (int i = 0; i < 4; ++i) qv[h][i] = bf(qh[i]) * scale;
        m[h] = -INFINITY;
        l[h] = 0.f;
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.f;
    }
    const __nv_bfloat16* K = ringK(rings[s], layer);
    const __nv_bfloat16* V = ringV(rings[s], layer);
    for (long long n = n0; n < n1; ++n) {
        const __nv_bfloat16 *kr, *vr;
        if (n < n_ctx) {
            const int slot = (int)((lo + n) % WIN);
            kr = K + (long long)slot * KVW + kh * HD + lane * 4;
            vr = V + (long long)slot * KVW + kh * HD + lane * 4;
        } else {
            const long long rb = (long long)s * BLOCK + (n - n_ctx);
            kr = kb + rb * KVW + kh * HD + lane * 4;
            vr = vb + rb * KVW + kh * HD + lane * 4;
        }
        float kf[4], vf[4];
        for (int i = 0; i < 4; ++i) {
            kf[i] = bf(kr[i]);
            vf[i] = bf(vr[i]);
        }
        for (int h = 0; h < 4; ++h) {
            float d = qv[h][0] * kf[0] + qv[h][1] * kf[1] + qv[h][2] * kf[2] + qv[h][3] * kf[3];
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            const float mn = fmaxf(m[h], d);
            const float corr = __expf(m[h] - mn), pe = __expf(d - mn);
            l[h] = l[h] * corr + pe;
            for (int i = 0; i < 4; ++i) acc[h][i] = acc[h][i] * corr + pe * vf[i];
            m[h] = mn;
        }
    }
    for (int h = 0; h < 4; ++h) {
        const long long at = ((long long)r * QH + kh * 4 + h) * CH + c;
        float* pa = pacc + at * HD + lane * 4;
        for (int i = 0; i < 4; ++i) pa[i] = acc[h][i];
        if (lane == 0) {
            pm[at] = m[h];   // -inf with l = 0 for a chunk past the row's keys: the merge weighs it 0
            pl[at] = l[h];
        }
    }
}

// The chunks' partials of row r, head h into o[r][h] (bf16). grid (R, QH), 128 threads (a thread a dim).
extern "C" __global__ void df_attn_merge(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                         __nv_bfloat16* __restrict__ o) {
    glm_pdl::enter();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const long long base = ((long long)r * QH + h) * CH;
    float m = -INFINITY;
    for (int c = 0; c < CH; ++c) m = fmaxf(m, pm[base + c]);
    float l = 0.f, a = 0.f;
    for (int c = 0; c < CH; ++c) {
        const float w = __expf(pm[base + c] - m);
        l += pl[base + c] * w;
        a += pacc[(base + c) * HD + d] * w;
    }
    o[(long long)r * QH * HD + h * HD + d] = tobf(a / l);
}

// x += y (bf16 rows of D). grid (R, D / 1024), 256 threads.
extern "C" __global__ void df_add(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x)
        x[r * D + c] = tobf(bf(x[r * D + c]) + bf(y[r * D + c]));
}

// The split down's fp32 partials g[world][R][D] summed in rank order into bf16 out[R][D] (grid (R, D / 1024)).
extern "C" __global__ void df_sumn(const float* __restrict__ g, __nv_bfloat16* __restrict__ out, int R, int world) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x) {
        const long long i = r * D + c;
        float s = g[i];
        for (int k = 1; k < world; ++k) s += g[(long long)k * R * D + i];
        out[i] = tobf(s);
    }
}

// A rank's 16 largest logits a head row as global ids and fp32 values: per-chunk part, then merge; ties keep low id.
namespace {
constexpr int CHUNK_COLS = 4096;
constexpr int TOP = 16;

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// The block's best (value, index) of sv/si [n] (256 threads), the winner's slot cleared to -inf.
__device__ void takeBest(float* sv, int* si, int n, float* rv, int* ri, float* outv, int* outi) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bs = -1;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        if (better(sv[j], si[j], bv, bi)) { bv = sv[j]; bi = si[j]; bs = j; }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o), os = __shfl_xor_sync(0xffffffffu, bs, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
    }
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { rv[w] = bv; ri[w] = bi; ri[8 + w] = bs; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = 0;
        for (int k = 1; k < (int)(blockDim.x >> 5); ++k)
            if (better(rv[k], ri[k], rv[best], ri[best])) best = k;
        *outv = rv[best];
        *outi = ri[best];
        if (ri[8 + best] >= 0) sv[ri[8 + best]] = -INFINITY;
    }
    __syncthreads();
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256) df_top16_part(const __nv_bfloat16* __restrict__ logits, int cols, int offset,
                                                                float* __restrict__ pv, int* __restrict__ pi) {
    glm_pdl::enter();
    __shared__ float sv[CHUNK_COLS];
    __shared__ int si[CHUNK_COLS];
    __shared__ float rv[8];
    __shared__ int ri[16];
    const int r = blockIdx.x, c0 = blockIdx.y * CHUNK_COLS;
    const int n = min(CHUNK_COLS, cols - c0);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = bf(logits[(long long)r * cols + c0 + j]);
        si[j] = offset + c0 + j;
    }
    __syncthreads();
    const long long base = ((long long)r * gridDim.y + blockIdx.y) * TOP;
    for (int t = 0; t < TOP; ++t) takeBest(sv, si, n, rv, ri, pv + base + t, pi + base + t);
}

extern "C" __global__ void __launch_bounds__(256) df_top16_merge(const float* __restrict__ pv, const int* __restrict__ pi, int chunks,
                                                                 int* __restrict__ out) {
    glm_pdl::enter();
    __shared__ float sv[64 * TOP];
    __shared__ int si[64 * TOP];
    __shared__ float rv[8];
    __shared__ int ri[16];
    __shared__ float ov[TOP];
    __shared__ int oi[TOP];
    const int r = blockIdx.x, n = chunks * TOP;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = pv[(long long)r * n + j];
        si[j] = pi[(long long)r * n + j];
    }
    __syncthreads();
    for (int t = 0; t < TOP; ++t) takeBest(sv, si, n, rv, ri, ov + t, oi + t);
    if (threadIdx.x < TOP) {
        out[r * 2 * TOP + threadIdx.x] = oi[threadIdx.x];
        out[r * 2 * TOP + TOP + threadIdx.x] = __float_as_int(ov[threadIdx.x]);
    }
}

// A row's sums over each 64-column group (qmm's xs for a 4-bit linear's input), fp32 [rows][k / 64].
extern "C" __global__ void df_gsum(const __nv_bfloat16* __restrict__ x, int ldx, int k, float* __restrict__ xs) {
    glm_pdl::enter();
    const int r = blockIdx.x, groups = k / 64;
    const __nv_bfloat16* xr = x + (long long)r * ldx;
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        float s = 0.f;
        for (int i = 0; i < 64; ++i) s += bf(xr[g * 64 + i]);
        xs[(long long)r * groups + g] = s;
    }
}

// Asymmetric group-32 Q4 quantizer for BF16 [N, K] (K multiple of 256).
// grid(N, K / 256), block(256) = 8 warps = 8 groups of 32 elements.
extern "C" __global__ void bf_df_quantize_q4_g32(const __nv_bfloat16* __restrict__ src,
                                                 uint8_t* __restrict__ dst_q,
                                                 half* __restrict__ dst_s,
                                                 half* __restrict__ dst_b, int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.y * 8 + warp;
    const int k = g * 32 + lane;
    if (k >= K) return;
    const float v = __bfloat162float(src[(size_t)row * K + k]);
    float mn = v, mx = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const float span = mx - mn;
    const float scale = span > 0.0f ? (span / 15.0f) : 0.0f;
    const float inv = span > 0.0f ? (15.0f / span) : 0.0f;
    int q = __float2int_rn((v - mn) * inv);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    const int q_odd = __shfl_down_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) {
        dst_q[(size_t)row * (K / 2) + g * 16 + (lane >> 1)] = static_cast<uint8_t>((q & 0xF) | ((q_odd & 0xF) << 4));
    }
    if (lane == 0) {
        dst_s[(size_t)row * (K / 32) + g] = __float2half(scale);
        dst_b[(size_t)row * (K / 32) + g] = __float2half(mn);
    }
}

// Fast multi-row (M <= 8) Q4 group-32 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T.
// Reads each Q4 weight once across all M rows with 128-byte coalesced warp loads.
// grid(ceil(N / 8)), block(256).
template <int MAX_M>
__global__ void bf_df_q4_gemm_kernel(const __nv_bfloat16* __restrict__ X,
                                     const uint8_t* __restrict__ Wq,
                                     const half* __restrict__ Ws,
                                     const half* __restrict__ Wb,
                                     void* __restrict__ Y, int M, int N, int K, int out_f32) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const uint32_t* wq_row = reinterpret_cast<const uint32_t*>(Wq + (size_t)n * (K / 2));
    const half* ws_row = Ws + (size_t)n * (K / 32);
    const half* wb_row = Wb + (size_t)n * (K / 32);

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int g_in_warp = lane >> 2;  // 0..7
    const int sub = lane & 3;         // 0..3 (8 elements per sub-word)
    for (int k_base = 0; k_base < K; k_base += 256) {
        const int g = (k_base >> 5) + g_in_warp;
        const int k0 = g * 32 + sub * 8;
        const uint32_t word = wq_row[g * 4 + sub];
        const float s = __half2float(ws_row[g]);
        const float b = __half2float(wb_row[g]);
        float w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] = fmaf(static_cast<float>((word >> (j * 4)) & 0xFu), s, b);
        }
        for (int m = 0; m < M; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)m * K + k0);
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            float sum = acc[m];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum = fmaf(__bfloat162float(xb[j]), w[j], sum);
            }
            acc[m] = sum;
        }
    }
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            if (out_f32) {
                reinterpret_cast<float*>(Y)[(size_t)m * N + n] = v;
            } else {
                reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + n] = __float2bfloat16_rn(v);
            }
        }
    }
}

#include "blackfold/glm5_kernels.hpp"

namespace bf::glm5 {

static inline uint32_t df_cdiv(size_t a, size_t b) {
    return static_cast<uint32_t>((a + b - 1u) / b);
}

void launch_df_tap(uint64_t x, uint64_t out, int32_t slot, uint32_t rows, Stream s) {
    df_tap<<<dim3(rows, 4u), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out),
        static_cast<int>(slot), 0);
}

void launch_df_ctx_kv(uint64_t kv, uint64_t kn, uint64_t pos_i64, uint64_t rings_u64,
                      int32_t layer, uint32_t n_rows, float eps, float theta, Stream s) {
    df_ctx_kv<<<dim3(n_rows, 8u), dim3(64), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv), reinterpret_cast<const __nv_bfloat16*>(kn),
        reinterpret_cast<const long long*>(pos_i64), reinterpret_cast<const uint64_t*>(rings_u64),
        static_cast<int>(layer), eps, theta);
}

void launch_df_conv(uint64_t z, uint64_t dyn, int32_t which, uint64_t base, uint64_t out,
                    bool add, uint32_t m_rows, Stream s) {
    df_conv<<<dim3(m_rows, 4u), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(z), reinterpret_cast<const __nv_bfloat16*>(dyn),
        static_cast<int>(which), reinterpret_cast<const __nv_bfloat16*>(base),
        reinterpret_cast<__nv_bfloat16*>(out), add ? 1 : 0);
}

void launch_df_block_qkv(uint64_t qkv, int32_t ldq, uint64_t qn, uint64_t kn, uint64_t bpos_i32,
                         float eps, float theta, uint64_t q, uint64_t kb, uint64_t vb,
                         uint32_t m_rows, Stream s) {
    df_block_qkv<<<dim3(m_rows, 40u), dim3(64), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv), static_cast<int>(ldq),
        reinterpret_cast<const __nv_bfloat16*>(qn), reinterpret_cast<const __nv_bfloat16*>(kn),
        reinterpret_cast<const int*>(bpos_i32), eps, theta,
        reinterpret_cast<__nv_bfloat16*>(q), reinterpret_cast<__nv_bfloat16*>(kb),
        reinterpret_cast<__nv_bfloat16*>(vb));
}

void launch_df_attn(uint64_t q, uint64_t kb, uint64_t vb, uint64_t rings_u64, uint64_t starts_i64,
                    uint64_t froms_i64, int32_t layer, float scale, uint64_t pm, uint64_t pl,
                    uint64_t pacc, uint64_t out, uint32_t n_streams, Stream s) {
    const uint32_t m_rows = n_streams * 8u;
    df_attn_part<<<dim3(n_streams, 8u, 16u), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(q), reinterpret_cast<const __nv_bfloat16*>(kb),
        reinterpret_cast<const __nv_bfloat16*>(vb), reinterpret_cast<const uint64_t*>(rings_u64),
        reinterpret_cast<const long long*>(starts_i64), reinterpret_cast<const long long*>(froms_i64),
        static_cast<int>(layer), scale, reinterpret_cast<float*>(pm), reinterpret_cast<float*>(pl),
        reinterpret_cast<float*>(pacc));
    df_attn_merge<<<dim3(m_rows, 32u), dim3(128), 0, s>>>(
        reinterpret_cast<const float*>(pm), reinterpret_cast<const float*>(pl),
        reinterpret_cast<const float*>(pacc), reinterpret_cast<__nv_bfloat16*>(out));
}

void launch_df_swiglu(uint64_t gu, uint64_t out, uint32_t m_rows, uint32_t ff, Stream s) {
    df_swiglu<<<dim3(m_rows, df_cdiv(ff, 1024u)), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu), reinterpret_cast<__nv_bfloat16*>(out),
        static_cast<int>(ff));
}

void launch_df_sumn(uint64_t g_f32, uint64_t out_bf16, uint32_t m_rows, uint32_t world, Stream s) {
    df_sumn<<<dim3(m_rows, 4u), dim3(256), 0, s>>>(
        reinterpret_cast<const float*>(g_f32), reinterpret_cast<__nv_bfloat16*>(out_bf16),
        static_cast<int>(m_rows), static_cast<int>(world));
}

void launch_df_top16(uint64_t logits_bf16, uint32_t m_rows, uint32_t cols, uint32_t offset,
                     uint64_t pv, uint64_t pi, uint64_t out_i32, Stream s) {
    const uint32_t chunks = df_cdiv(cols, 4096u);
    df_top16_part<<<dim3(m_rows, chunks), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16), static_cast<int>(cols),
        static_cast<int>(offset), reinterpret_cast<float*>(pv), reinterpret_cast<int*>(pi));
    df_top16_merge<<<dim3(m_rows), dim3(256), 0, s>>>(
        reinterpret_cast<const float*>(pv), reinterpret_cast<const int*>(pi),
        static_cast<int>(chunks), reinterpret_cast<int*>(out_i32));
}

void launch_df_quantize_q4(uint64_t src_bf16, uint64_t dst_q, uint64_t dst_s, uint64_t dst_b,
                           uint32_t n, uint32_t k, Stream s) {
    bf_df_quantize_q4_g32<<<dim3(n, df_cdiv(k, 256u)), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), reinterpret_cast<uint8_t*>(dst_q),
        reinterpret_cast<half*>(dst_s), reinterpret_cast<half*>(dst_b),
        static_cast<int>(n), static_cast<int>(k));
}

void launch_df_q4_gemm(uint64_t x_bf16, uint64_t wq, uint64_t ws, uint64_t wb, uint64_t y_out,
                       uint32_t m, uint32_t n, uint32_t k, bool out_f32, Stream s) {
    // Runs in slices of up to 8 rows.
    for (uint32_t r0 = 0; r0 < m; r0 += 8u) {
        const uint32_t mr = (m - r0 > 8u) ? 8u : (m - r0);
        const uint64_t xr = x_bf16 + static_cast<uint64_t>(r0) * k * 2u;
        const uint64_t yr = y_out + static_cast<uint64_t>(r0) * n * (out_f32 ? 4u : 2u);
        bf_df_q4_gemm_kernel<8><<<dim3(df_cdiv(n, 8u)), dim3(256), 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(xr), reinterpret_cast<const uint8_t*>(wq),
            reinterpret_cast<const half*>(ws), reinterpret_cast<const half*>(wb),
            reinterpret_cast<void*>(yr), static_cast<int>(mr), static_cast<int>(n),
            static_cast<int>(k), out_f32 ? 1 : 0);
    }
}

}  // namespace bf::glm5
