// Inkling 2 glue: embedding, block attention-residual mix, row dots, router top-k, short convs.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include "exl3_decode.cuh"

namespace ink2o {

constexpr int kMaxBlocks = 8;
constexpr int kMaxQueries = 3;
constexpr int kConvTaps = 4;
constexpr int kMixCache = 10;  // tf_ink2_mix holds a row of up to kMixCache x blockDim columns in registers

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }
__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Sums of N values over the block in a fixed order: warp shuffles, then warp 0 over the warps' partials.
template <int N>
__device__ __forceinline__ void blockSums(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = 0; i < N; ++i) v[i] = warpSum(v[i]);
    __syncthreads();
    if (lane == 0)
        for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        float t = lane < nw ? sh[i * 32 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warpSum(t), 0);
    }
}

}  // namespace ink2o

using namespace ink2o;

// Per row: the embedding row times rsqrt(mean square + eps) times the norm weight, one bf16 round (embed_norm).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_embed(const int* __restrict__ ids, const uint16_t* __restrict__ table,
                                                               const uint16_t* __restrict__ w, uint16_t* __restrict__ out,
                                                               int C, float eps) {
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    const uint16_t* e = table + static_cast<size_t>(ids[row]) * C;
    float s[1] = {0.0f};
    for (int c = threadIdx.x; c < C; c += blockDim.x) s[0] += bf(e[c]) * bf(e[c]);
    blockSums<1>(s, sh);
    const float r = rsqrtf(s[0] / C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) out[row * C + c] = tobf(bf(w[c]) * (bf(e[c]) * r));
}

#include "mix.cuh"

extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix(const MixArgs a) { mixRow(a); }

// Up to three independent mixes of the same row count (a message site's roles), each block one row of role z.
struct MixRoles {
    MixArgs a[kMaxQueries];
};

extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_roles(const MixRoles r) { mixRow(r.a[blockIdx.z]); }

// Wide calls (prompt chunks, wide verifies): the block-by-block mix, which hides its loads behind other rows.
extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_rows(const MixArgs a) {
    __shared__ float sh[32 * (1 + kMaxQueries)];
    __shared__ float wts[kMaxQueries][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1;
    auto entry = [&](int j, int c) -> float {
        if (j < a.n_blocks) return bf(a.blocks[j][row * C + c]);
        return a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                              : static_cast<const float*>(a.partial)[row * C + c];
    };
    if (a.query) {
        for (int j = 0; j < n; ++j) {
            float ss[1] = {0.0f};
            for (int c = threadIdx.x; c < C; c += blockDim.x) { const float x = entry(j, c); ss[0] += x * x; }
            blockSums<1>(ss, sh); if (threadIdx.x == 0) rr[j] = rsqrtf(ss[0] / C + 1e-6f);
        }
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            float dots[kMaxQueries] = {0.0f, 0.0f, 0.0f};
            for (int c = threadIdx.x; c < C; c += blockDim.x) {
                const float normalized = entry(j, c) * rr[j]; for (int q = 0; q < a.nq; ++q)
                    dots[q] += a.query[static_cast<size_t>(q) * C + c] * normalized;
            }
            blockSums<kMaxQueries>(dots, sh);
            if (threadIdx.x == 0) for (int q = 0; q < a.nq; ++q) wts[q][j] = dots[q] * rsqrtf(static_cast<float>(C));
        }
        __syncthreads();
        if (threadIdx.x < a.nq) {
            float* l = wts[threadIdx.x];
            float m = -INFINITY, t = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) t += expf(l[j] - m);
            for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / t;
        }
        __syncthreads();
    }
    for (int q = 0; q < a.nq; ++q) {
        float s[1] = {0.0f};
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float h = 0.0f;
            if (a.query)
                for (int j = 0; j < n; ++j) h += wts[q][j] * (entry(j, c) * rr[j]);
            else
                h = entry(a.n_blocks, c);
            s[0] += h * h;
        }
        blockSums<1>(s, sh);
        const float r = rsqrtf(s[0] / C + a.eps);
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float h = 0.0f;
            if (a.query)
                for (int j = 0; j < n; ++j) h += wts[q][j] * (entry(j, c) * rr[j]);
            else
                h = entry(a.n_blocks, c);
            o[c] = tobf(bf(a.norm[q][c]) * (h * r));
        }
    }
}

// out[row, j] = x[row, :] . W[j, :] in fp32 (bf16 inputs), a warp an output; act 1 takes the sigmoid; bf16 or fp32 out.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W,
                                                                void* __restrict__ out, int J, int C, int out_bf16, int act) {
    const int lane = threadIdx.x & 31, j = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (j >= J) return;
    const size_t row = blockIdx.x;
    const uint16_t* xr = x + row * C;
    const uint16_t* wr = W + static_cast<size_t>(j) * C;
    float s = 0.0f;
    for (int c = lane; c < C; c += 32) s += bf(xr[c]) * bf(wr[c]);
    s = warpSum(s);
    if (lane != 0) return;
    if (act == 1) s = 1.0f / (1.0f + expf(-s));
    if (out_bf16)
        static_cast<uint16_t*>(out)[row * J + j] = tobf(s);
    else
        static_cast<float*>(out)[row * J + j] = s;
}

// Router picks per row: top-K of score + bias (ties to the lower id), weights score / sum(scores) * scale (fp32).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_topk(const float* __restrict__ scores, const float* __restrict__ bias,
                                                              int* __restrict__ pick, float* __restrict__ wts, int E, int K,
                                                              float scale) {
    __shared__ float bv[16];
    __shared__ int bi[16];
    __shared__ float chosen[32];
    __shared__ int chosen_id[32];
    const size_t row = blockIdx.x;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float sel[8];
    const int per = (E + blockDim.x - 1) / blockDim.x;
    for (int i = 0; i < per && i < 8; ++i) {
        const int e = threadIdx.x + i * blockDim.x;
        sel[i] = e < E ? scores[row * E + e] + bias[e] : -INFINITY;
    }
    for (int k = 0; k < K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
        for (int i = 0; i < per && i < 8; ++i) {
            const int e = threadIdx.x + i * blockDim.x;
            if (e < E && (sel[i] > v || (sel[i] == v && e < id))) { v = sel[i]; id = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { bv[w] = v; bi[w] = id; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = bv[0];
            int mi = bi[0];
            for (int i = 1; i < nw; ++i)
                if (bv[i] > m || (bv[i] == m && bi[i] < mi)) { m = bv[i]; mi = bi[i]; }
            chosen_id[k] = mi;
            chosen[k] = scores[row * E + mi];
        }
        __syncthreads();
        const int got = chosen_id[k];
        if (got % blockDim.x == static_cast<int>(threadIdx.x)) sel[got / blockDim.x] = -INFINITY;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int k = 0; k < K; ++k) t += chosen[k];
        for (int k = 0; k < K; ++k) {
            pick[row * K + k] = chosen_id[k];
            wts[row * K + k] = chosen[k] / (t + 1e-20f) * scale;
        }
    }
}

// Short causal conv over a stream's rows (4 taps, last 3 inputs in `state`): static [C][4] or dynamic [4][C] + dyn.
struct ConvArgs {
    const void* x;          // [rows, C]: fp32 (`parts` rank partials, part_stride apart, added in rank order) or bf16
    float* state;           // fp32 [3, C], oldest first
    const uint16_t* w;      // bf16 taps
    const float* dyn;       // fp32 [rows, heads * 4] or null
    const uint16_t* base;   // bf16 [rows, C] (mode 1, null: zero)
    float* resid;           // fp32 [rows, C] (modes 1 and 2)
    uint16_t* out;          // bf16 [rows, C] (modes 0 and 2)
    const int4* segs;       // per stream (blockIdx.y): row0, rows, state slot; null: one stream, all rows
    float* hist;            // fp32 [rows, C]: each row's input as the state keeps it (null: none)
    long long part_stride;
    long long state_stride;  // elements between the streams' states
    int parts, x_bf16, round_in, heads, C, rows, mode;  // mode 0: out = y; 1: resid = base + bf16(y); 2: resid + bf16(y)
};

// Rows in blocks of 32 (z), each from its three prior inputs recomputed (same bits); block 0 owns the state.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_conv(const ConvArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int C = a.C, r0 = blockIdx.z * 32, hd = a.dyn ? c / (C / a.heads) : 0;
    const int4 sg = a.segs ? a.segs[blockIdx.y] : make_int4(0, a.rows, 0, 0);
    if (c >= C || r0 >= sg.y) return;
    float* state = a.state + sg.z * a.state_stride;
    const auto input = [&](int t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        float x = a.x_bf16 ? bf(static_cast<const uint16_t*>(a.x)[at]) : static_cast<const float*>(a.x)[at];
        for (int r = 1; r < a.parts; ++r) x += static_cast<const float*>(a.x)[at + r * a.part_stride];
        return a.round_in ? bfr(x) : x;
    };
    const int t0 = sg.x + r0, t1 = sg.x + min(sg.y, r0 + 32), end = sg.x + sg.y;
    float h0 = r0 == 0 ? state[c] : input(t0 - 3), h1 = r0 == 0 ? state[C + c] : input(t0 - 2);
    float h2 = r0 == 0 ? state[2 * C + c] : input(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = input(t);
        float y;
        if (a.hist) a.hist[at] = x;
        if (a.dyn) {
            const float* d = a.dyn + (static_cast<size_t>(t) * a.heads + hd) * kConvTaps;
            y = (bf(a.w[c]) + d[0]) * x + (bf(a.w[C + c]) + d[1]) * h2;
            y += (bf(a.w[2 * C + c]) + d[2]) * h1;
            y += (bf(a.w[3 * C + c]) + d[3]) * h0;
            y = (y + x) / 3.0f;
        } else {
            const uint16_t* w = a.w + static_cast<size_t>(c) * kConvTaps;
            y = bf(w[0]) * h0 + bf(w[1]) * h1;
            y += bf(w[2]) * h2;
            y += bf(w[3]) * x;
            y = (y + x) / 2.2360679774997896f;
        }
        if (a.mode == 0) a.out[at] = tobf(y);
        else if (a.mode == 1) a.resid[at] = (a.base ? bf(a.base[at]) : 0.0f) + bfr(y);
        else a.out[at] = tobf(a.resid[at] + bfr(y));
        h0 = h1, h1 = h2, h2 = x;
    }
    if (r0 != 0) return;
    const bool last = t1 == end;  // else the stream's last three inputs, recomputed
    state[c] = last ? h0 : input(end - 3);
    state[C + c] = last ? h1 : input(end - 2);
    state[2 * C + c] = last ? h2 : input(end - 1);
}

// A conv site of every slot: slot 0's state, its C, and byte offsets of its rows in a hist and in a slot's backup.
struct RewindSite {
    float* state;
    long long hist, backup;
    int C, pad;
};

// A window keeps its first n rows: each site's state becomes the last 3 of (backup's 3 inputs, rows' inputs from hist).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_conv_rewind(const RewindSite* __restrict__ sites, const char* backup,
                                                                      const char* hist, int slot, int row0, int n) {
    const RewindSite s = sites[blockIdx.y];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= s.C) return;
    const int C = s.C;
    const float* b = reinterpret_cast<const float*>(backup + s.backup);
    const float* x = reinterpret_cast<const float*>(hist + s.hist) + static_cast<size_t>(row0) * C;
    float* st = s.state + static_cast<size_t>(slot) * 3 * C;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = n - 3 + k;
        st[k * C + c] = i < 0 ? b[(3 + i) * C + c] : x[static_cast<size_t>(i) * C + c];
    }
}

// The final logit softcap in place: x = tanh(x / cap) * cap.
extern "C" __global__ void tf_ink2_softcap(float* __restrict__ x, long long n, float cap) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

namespace ink2o {

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

}  // namespace ink2o

// Each row's greedy pick over its first n fp32 columns: the largest value, the lowest id among equals, plus base.
extern "C" __global__ void __launch_bounds__(1024) tf_ink2_top1(const float* __restrict__ x, long long stride, int n,
                                                                int base, float* __restrict__ val, int* __restrict__ id) {
    using namespace ink2o;
    __shared__ float sv[32];
    __shared__ int si[32];
    const float* r = x + static_cast<size_t>(blockIdx.x) * stride;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (better(r[i], i, bv, bi)) {
            bv = r[i];
            bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = blockDim.x >> 5;
    bv = lane < nw ? sv[lane] : -INFINITY;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        val[blockIdx.x] = bv;
        id[blockIdx.x] = (bi == 0x7fffffff ? 0 : bi) + base;
    }
}

namespace ink2r {

// sample.cu's keys, unchanged: a draft raced with them lands on the token a keyed draw at that position would take
__device__ __forceinline__ unsigned long long mix(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float race_uniform(unsigned long long seed, unsigned pos, unsigned id) {
    unsigned long long x = mix(seed + 0x9E3779B97F4A7C15ull);
    x = mix(x ^ (static_cast<unsigned long long>(pos) * 0xD1B54A32D192ED03ull));
    x = mix(x ^ static_cast<unsigned long long>(id));
    const float u = (static_cast<float>(static_cast<unsigned>(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(u, __uint_as_float(0x3F7FFFFFu));
}

}  // namespace ink2r

// One fp32 row's Gumbel race at `pos` under sample.cu's keys (ids base + i): the best score and its id.
extern "C" __global__ void __launch_bounds__(1024) tf_ink2_race1(const float* __restrict__ x, int n, int base,
                                                                 unsigned long long seed, float inv_t, unsigned pos,
                                                                 float* __restrict__ val, int* __restrict__ id) {
    using namespace ink2o;
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = bfr(x[i]) * inv_t - logf(-logf(ink2r::race_uniform(seed, pos, static_cast<unsigned>(base + i))));
        if (better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    bv = lane < static_cast<int>(blockDim.x >> 5) ? sv[lane] : -INFINITY;
    bi = lane < static_cast<int>(blockDim.x >> 5) ? si[lane] : 0x7fffffff;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        val[0] = bv;
        id[0] = (bi == 0x7fffffff ? 0 : bi) + base;
    }
}

// fp32 logits rows into bf16 whole rows at column col0: the first n columns rounded, the rest of `width` -inf.
extern "C" __global__ void tf_ink2_tobf(const float* __restrict__ x, long long stride, int n, uint16_t* __restrict__ out,
                                        long long out_stride, long long col0, int width) {
    using namespace ink2o;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const size_t row = blockIdx.y;
    out[row * out_stride + col0 + i] = i < n ? tobf(x[row * stride + i]) : static_cast<uint16_t>(0xff80u);
}

// A link step's words (header and ids) written to the device buffer every rank broadcasts from.
struct Ink2Words {
    unsigned w[96];
};

extern "C" __global__ void tf_ink2_put_words(unsigned* __restrict__ dst, int n, const Ink2Words words) {
    const int i = threadIdx.x;
    if (i < n) dst[i] = words.w[i];
}


#include "blackfold/inkling2_kernels.hpp"
#include <cstring>

namespace {

__global__ void bf_ink2_filter_local_picks(int32_t* __restrict__ pick, size_t count,
                                           int32_t e_start, int32_t e_count) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int32_t e = pick[i];
    const int32_t loc = e - e_start;
    pick[i] = (loc >= 0 && loc < e_count) ? loc : -1;
}

__global__ void bf_ink2_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst,
                                    size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = ink2o::bf(src[i]);
}

__global__ void bf_ink2_reduce_ranks_f32_to_bf16(const float* __restrict__ gathered,
                                                 uint16_t* __restrict__ dst, size_t count,
                                                 uint32_t world) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sum = 0.0f;
    for (uint32_t r = 0; r < world; ++r) {
        sum += gathered[static_cast<size_t>(r) * count + i];
    }
    dst[i] = ink2o::tobf(sum);
}

}  // namespace

namespace bf::inkling2 {

void launch_rowdot_tiles_f32(uint64_t x, uint64_t w, uint64_t out, uint32_t rows, uint32_t j,
                             uint32_t c, bool sigmoid, Stream s);
void launch_rowdot_tiles_bf16(uint64_t x, uint64_t w, uint64_t out, uint32_t rows, uint32_t j,
                              uint32_t c, bool sigmoid, Stream s);

static_assert(sizeof(MixArgsPod) == sizeof(MixArgs), "MixArgsPod size mismatch");
static_assert(sizeof(ConvArgsPod) == sizeof(ConvArgs), "ConvArgsPod size mismatch");
static_assert(sizeof(RewindSitePod) == sizeof(RewindSite), "RewindSitePod size mismatch");

void launch_embed(uint64_t ids, uint64_t table, uint64_t norm, uint64_t out,
                  uint32_t rows, uint32_t c, float eps, Stream s) {
    tf_ink2_embed<<<dim3(rows), dim3(256), 0, s>>>(
        reinterpret_cast<const int*>(ids), reinterpret_cast<const uint16_t*>(table),
        reinterpret_cast<const uint16_t*>(norm), reinterpret_cast<uint16_t*>(out),
        static_cast<int>(c), eps);
}

void launch_mix(const MixArgsPod& a, Stream s) {
    MixArgs ma{};
    std::memcpy(&ma, &a, sizeof(ma));
    if (a.rows <= 16) {
        tf_ink2_mix<<<dim3(static_cast<uint32_t>(a.rows)), dim3(512), 0, s>>>(ma);
    } else {
        tf_ink2_mix_rows<<<dim3(static_cast<uint32_t>(a.rows)), dim3(512), 0, s>>>(ma);
    }
}

void launch_mix_roles(const MixArgsPod roles[3], uint32_t n_roles, Stream s) {
    if (n_roles == 0) return;
    if (roles[0].rows > 16) {
        for (uint32_t i = 0; i < n_roles; ++i) launch_mix(roles[i], s);
        return;
    }
    MixRoles mr{};
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t src = i < n_roles ? i : (n_roles - 1);
        std::memcpy(&mr.a[i], &roles[src], sizeof(MixArgs));
    }
    tf_ink2_mix_roles<<<dim3(static_cast<uint32_t>(roles[0].rows), 1, n_roles), dim3(512), 0, s>>>(mr);
}

void launch_rowdot(uint64_t x, uint64_t w, uint64_t out, uint32_t rows, uint32_t j,
                   uint32_t c, bool out_bf16, bool sigmoid, Stream s) {
    const bool aligned = (c % 128u == 0u) && ((x & 15ull) == 0ull) && ((w & 15ull) == 0ull);
    const bool use_tiled = aligned && (rows >= 2u && j >= 16u);
    if (use_tiled) {
        if (out_bf16) {
            launch_rowdot_tiles_bf16(x, w, out, rows, j, c, sigmoid, s);
        } else {
            launch_rowdot_tiles_f32(x, w, out, rows, j, c, sigmoid, s);
        }
        return;
    }
    tf_ink2_rowdot<<<dim3(rows, (j + 7u) / 8u), dim3(256), 0, s>>>(
        reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(w),
        reinterpret_cast<void*>(out), static_cast<int>(j), static_cast<int>(c),
        out_bf16 ? 1 : 0, sigmoid ? 1 : 0);
}

void launch_topk(uint64_t scores, uint64_t bias, uint64_t pick, uint64_t wts,
                 uint32_t rows, uint32_t experts, uint32_t topk, float scale, Stream s) {
    tf_ink2_topk<<<dim3(rows), dim3(512), 0, s>>>(
        reinterpret_cast<const float*>(scores), reinterpret_cast<const float*>(bias),
        reinterpret_cast<int*>(pick), reinterpret_cast<float*>(wts),
        static_cast<int>(experts), static_cast<int>(topk), scale);
}

void launch_conv(const ConvArgsPod& a, uint32_t streams, Stream s) {
    ConvArgs ca{};
    std::memcpy(&ca, &a, sizeof(ca));
    const uint32_t gx = (static_cast<uint32_t>(a.c) + 127u) / 128u;
    const uint32_t gz = (static_cast<uint32_t>(a.rows) + 31u) / 32u;
    tf_ink2_conv<<<dim3(gx, streams, gz), dim3(128), 0, s>>>(ca);
}

static __global__ void __launch_bounds__(128)
bf_ink2_conv_backup(const RewindSite* __restrict__ sites, char* __restrict__ backup) {
    const RewindSite s = sites[blockIdx.y];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= s.C) return;
    const int C = s.C;
    float* b = reinterpret_cast<float*>(backup + s.backup);
    const float* st = s.state;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        b[k * C + c] = st[k * C + c];
    }
}

void launch_conv_backup(uint64_t sites_dev, uint64_t backup_dev, uint32_t n_sites,
                        uint32_t max_c, Stream s) {
    if (n_sites == 0 || max_c == 0) return;
    bf_ink2_conv_backup<<<dim3((max_c + 127u) / 128u, n_sites), dim3(128), 0, s>>>(
        reinterpret_cast<const RewindSite*>(sites_dev), reinterpret_cast<char*>(backup_dev));
}

void launch_conv_rewind(uint64_t sites_dev, uint64_t backup_dev, uint64_t hist_dev,
                        uint32_t n_sites, uint32_t max_c, int32_t slot, int32_t row0,
                        int32_t n_keep, Stream s) {
    if (n_sites == 0 || max_c == 0) return;
    tf_ink2_conv_rewind<<<dim3((max_c + 127u) / 128u, n_sites), dim3(128), 0, s>>>(
        reinterpret_cast<const RewindSite*>(sites_dev), reinterpret_cast<const char*>(backup_dev),
        reinterpret_cast<const char*>(hist_dev), slot, row0, n_keep);
}

void launch_softcap(uint64_t x, size_t n, float cap, Stream s) {
    if (n == 0) return;
    tf_ink2_softcap<<<dim3(static_cast<uint32_t>((n + 255u) / 256u)), dim3(256), 0, s>>>(
        reinterpret_cast<float*>(x), static_cast<long long>(n), cap);
}

void launch_top1(uint64_t x, uint32_t rows, size_t stride, uint32_t n, uint32_t base,
                 uint64_t out_val, uint64_t out_id, Stream s) {
    tf_ink2_top1<<<dim3(rows), dim3(1024), 0, s>>>(
        reinterpret_cast<const float*>(x), static_cast<long long>(stride),
        static_cast<int>(n), static_cast<int>(base),
        reinterpret_cast<float*>(out_val), reinterpret_cast<int*>(out_id));
}

void launch_filter_local_picks(uint64_t pick_i32, size_t count, int32_t e_start,
                               int32_t e_count, Stream s) {
    if (count == 0) return;
    bf_ink2_filter_local_picks<<<dim3(static_cast<uint32_t>((count + 255u) / 256u)), dim3(256), 0, s>>>(
        reinterpret_cast<int32_t*>(pick_i32), count, e_start, e_count);
}

void launch_bf16_to_f32(uint64_t src_bf16, uint64_t dst_f32, size_t n, Stream s) {
    if (n == 0) return;
    bf_ink2_bf16_to_f32<<<dim3(static_cast<uint32_t>((n + 255u) / 256u)), dim3(256), 0, s>>>(
        reinterpret_cast<const uint16_t*>(src_bf16), reinterpret_cast<float*>(dst_f32), n);
}

void launch_reduce_ranks_f32_to_bf16(uint64_t gathered_f32, uint64_t dst_bf16,
                                     size_t count, uint32_t world, Stream s) {
    if (count == 0) return;
    bf_ink2_reduce_ranks_f32_to_bf16<<<dim3(static_cast<uint32_t>((count + 255u) / 256u)), dim3(256), 0, s>>>(
        reinterpret_cast<const float*>(gathered_f32), reinterpret_cast<uint16_t*>(dst_bf16),
        count, world);
}

static __global__ void __launch_bounds__(256)
bf_ink2_quantize_q8_row(const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ dst,
                        float* __restrict__ scales, int cols) {
    const int r = blockIdx.x;
    const __nv_bfloat16* sr = src + static_cast<int64_t>(r) * cols;
    int8_t* dr = dst + static_cast<int64_t>(r) * cols;
    float amax = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 256) {
        const float v = fabsf(__bfloat162float(sr[c]));
        if (v > amax) amax = v;
    }
    __shared__ float sm[8];
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, sm[i]);
        const float sc = (m > 0.0f) ? (m / 127.0f) : 1.0f;
        scales[r] = sc;
        sm[0] = (m > 0.0f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv = sm[0];
    for (int c = threadIdx.x; c < cols; c += 256) {
        const int q = __float2int_rn(__bfloat162float(sr[c]) * inv);
        dr[c] = static_cast<int8_t>(max(-127, min(127, q)));
    }
}

static __global__ void __launch_bounds__(256)
bf_ink2_dequant_q8_row_to_bf16(const int8_t* __restrict__ src, const float* __restrict__ scales,
                               __nv_bfloat16* __restrict__ dst, int rows, int cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / cols);
    dst[idx] = __float2bfloat16_rn(static_cast<float>(src[idx]) * scales[r]);
}

// 4 warps per block, 1 warp computes 1 output row of [N, K] for each input row in [0..rows).
static __global__ void __launch_bounds__(128)
bf_ink2_rowdot_q8_row(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w,
                      const float* __restrict__ scales, __nv_bfloat16* __restrict__ out,
                      int rows, int n, int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_row = blockIdx.x * 4 + warp;
    const int tok = blockIdx.y;
    if (out_row >= n || tok >= rows) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(tok) * k;
    const int8_t* wr = w + static_cast<int64_t>(out_row) * k;
    float acc = 0.0f;
    int c = lane * 8;
    for (; c + 7 < k; c += 256) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xr + c);
        const uint2 wv = *reinterpret_cast<const uint2*>(wr + c);
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = fmaf(__bfloat162float(xb[j]), static_cast<float>(wb[j]), acc);
        }
    }
    for (int rem = (k & ~7) + lane; rem < k; rem += 32) {
        acc = fmaf(__bfloat162float(xr[rem]), static_cast<float>(wr[rem]), acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        out[static_cast<int64_t>(tok) * n + out_row] = __float2bfloat16_rn(acc * scales[out_row]);
    }
}

void launch_quantize_q8_row(uint64_t src_bf16, uint64_t dst_i8, uint64_t dst_scales_f32,
                            uint32_t rows, uint32_t cols, Stream s) {
    if (rows == 0 || cols == 0) return;
    bf_ink2_quantize_q8_row<<<dim3(rows), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), reinterpret_cast<int8_t*>(dst_i8),
        reinterpret_cast<float*>(dst_scales_f32), static_cast<int>(cols));
}

void launch_dequant_q8_row_to_bf16(uint64_t src_i8, uint64_t src_scales_f32, uint64_t dst_bf16,
                                   uint32_t rows, uint32_t cols, Stream s) {
    const size_t total = static_cast<size_t>(rows) * cols;
    if (total == 0) return;
    bf_ink2_dequant_q8_row_to_bf16<<<dim3(static_cast<uint32_t>((total + 255u) / 256u)), dim3(256), 0, s>>>(
        reinterpret_cast<const int8_t*>(src_i8), reinterpret_cast<const float*>(src_scales_f32),
        reinterpret_cast<__nv_bfloat16*>(dst_bf16), static_cast<int>(rows), static_cast<int>(cols));
}

void launch_rowdot_q8_row(uint64_t x_bf16, uint64_t w_i8, uint64_t w_scales_f32, uint64_t out_bf16,
                          uint32_t rows, uint32_t n, uint32_t k, Stream s) {
    if (rows == 0 || n == 0 || k == 0) return;
    bf_ink2_rowdot_q8_row<<<dim3((n + 3u) / 4u, rows), dim3(128), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<const int8_t*>(w_i8),
        reinterpret_cast<const float*>(w_scales_f32), reinterpret_cast<__nv_bfloat16*>(out_bf16),
        static_cast<int>(rows), static_cast<int>(n), static_cast<int>(k));
}

}  // namespace bf::inkling2
