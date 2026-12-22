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

}  // namespace bf::inkling2

namespace {

__device__ __forceinline__ int bf_ink2_quant_i8(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return q;
}

__device__ __forceinline__ uint32_t bf_ink2_pack_i8x4(int a, int b, int c, int d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(b))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d))) << 24);
}

__device__ __forceinline__ void bf_ink2_unpack_i8x4(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
    f0 = static_cast<float>(static_cast<int>(static_cast<int8_t>(w & 0xFFu)));
    f1 = static_cast<float>(static_cast<int>(static_cast<int8_t>((w >> 8) & 0xFFu)));
    f2 = static_cast<float>(static_cast<int>(static_cast<int8_t>((w >> 16) & 0xFFu)));
    f3 = static_cast<float>(static_cast<int>(static_cast<int8_t>((w >> 24) & 0xFFu)));
}

// 8 warps per block, 1 warp per row: vectorized BF16 -> symmetric per-row INT8 + FP32 scale.
__global__ void __launch_bounds__(256)
bf_ink2_quantize_q8_row(const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ dst,
                        float* __restrict__ scales, int rows, int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const __nv_bfloat16* sr = src + static_cast<size_t>(r) * cols;
    int8_t* dr = dst + static_cast<size_t>(r) * cols;
    const bool vec8 = ((cols & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dr) & 7u) == 0u);

    float amax = 0.0f;
    if (vec8) {
        const int nvec = cols >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(sr);
        for (int i = lane; i < nvec; i += 32) {
            const uint4 u = sv[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p[j]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            amax = fmaxf(amax, fabsf(__bfloat162float(sr[c])));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    constexpr float kMinAmax = 1e-30f;
    const bool nonzero = (amax >= kMinAmax && amax < 3.4e38f);
    const float sc = nonzero ? (amax / 127.0f) : 1.0f;
    const float inv = nonzero ? (127.0f / amax) : 0.0f;
    if (lane == 0) scales[r] = sc;

    if (vec8) {
        const int nvec = cols >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(sr);
        uint2* dv = reinterpret_cast<uint2*>(dr);
        for (int i = lane; i < nvec; i += 32) {
            const uint4 u = sv[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            const float2 f0 = __bfloat1622float2(p[0]);
            const float2 f1 = __bfloat1622float2(p[1]);
            const float2 f2 = __bfloat1622float2(p[2]);
            const float2 f3 = __bfloat1622float2(p[3]);
            const uint32_t lo = bf_ink2_pack_i8x4(bf_ink2_quant_i8(f0.x, inv), bf_ink2_quant_i8(f0.y, inv),
                                                  bf_ink2_quant_i8(f1.x, inv), bf_ink2_quant_i8(f1.y, inv));
            const uint32_t hi = bf_ink2_pack_i8x4(bf_ink2_quant_i8(f2.x, inv), bf_ink2_quant_i8(f2.y, inv),
                                                  bf_ink2_quant_i8(f3.x, inv), bf_ink2_quant_i8(f3.y, inv));
            dv[i] = make_uint2(lo, hi);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            dr[c] = static_cast<int8_t>(bf_ink2_quant_i8(__bfloat162float(sr[c]), inv));
        }
    }
}

// 8 warps per block, 1 warp per row: vectorized 16-byte INT8 -> BF16 dequant for prefill cuBLAS GEMM.
__global__ void __launch_bounds__(256)
bf_ink2_dequant_q8_row_to_bf16(const int8_t* __restrict__ src, const float* __restrict__ scales,
                               __nv_bfloat16* __restrict__ dst, int rows, int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const float sc = __ldg(scales + r);
    const int8_t* sr = src + static_cast<size_t>(r) * cols;
    __nv_bfloat16* dr = dst + static_cast<size_t>(r) * cols;
    const bool vec16 = ((cols & 15) == 0) &&
                       ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(dr) & 15u) == 0u);
    if (vec16) {
        const int nvec = cols >> 4;
        const uint4* sv = reinterpret_cast<const uint4*>(sr);
        uint4* dv = reinterpret_cast<uint4*>(dr);
        for (int vi = lane; vi < nvec; vi += 32) {
            const uint4 wq = __ldg(sv + vi);
            float wf[16];
            bf_ink2_unpack_i8x4(wq.x, wf[0], wf[1], wf[2], wf[3]);
            bf_ink2_unpack_i8x4(wq.y, wf[4], wf[5], wf[6], wf[7]);
            bf_ink2_unpack_i8x4(wq.z, wf[8], wf[9], wf[10], wf[11]);
            bf_ink2_unpack_i8x4(wq.w, wf[12], wf[13], wf[14], wf[15]);
            uint4 o0, o1;
            __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
            __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                p0[j] = __floats2bfloat162_rn(wf[j * 2 + 0] * sc, wf[j * 2 + 1] * sc);
                p1[j] = __floats2bfloat162_rn(wf[8 + j * 2 + 0] * sc, wf[8 + j * 2 + 1] * sc);
            }
            dv[vi * 2 + 0] = o0;
            dv[vi * 2 + 1] = o1;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            dr[c] = __float2bfloat16_rn(static_cast<float>(static_cast<int>(sr[c])) * sc);
        }
    }
}

// Vectorized 16-byte multi-row Q8_ROW GEMV sharing each uint4 INT8 weight load across TM = 1..8 rows.
template <int TM, bool OUT_BF16>
__global__ void __launch_bounds__(256)
bf_ink2_rowdot_q8_row_tm(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w,
                         const float* __restrict__ scales, void* __restrict__ out,
                         int n, int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_row = blockIdx.x * 8 + warp;
    if (out_row >= n) return;

    const int8_t* wr = w + static_cast<size_t>(out_row) * k;
    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    const bool vec16 = ((k & 15) == 0) &&
                       ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u);
    if (vec16) {
        const int nvec = k >> 4;
        const uint4* wv = reinterpret_cast<const uint4*>(wr);
        for (int vi = lane; vi < nvec; vi += 32) {
            const uint4 wq = __ldg(wv + vi);
            float wf[16];
            bf_ink2_unpack_i8x4(wq.x, wf[0], wf[1], wf[2], wf[3]);
            bf_ink2_unpack_i8x4(wq.y, wf[4], wf[5], wf[6], wf[7]);
            bf_ink2_unpack_i8x4(wq.z, wf[8], wf[9], wf[10], wf[11]);
            bf_ink2_unpack_i8x4(wq.w, wf[12], wf[13], wf[14], wf[15]);
            const int k0 = vi << 4;
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * k + k0);
                const uint4 x0 = xp[0];
                const uint4 x1 = xp[1];
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float s = acc[m];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f0 = __bfloat1622float2(b0[j]);
                    s = fmaf(f0.x, wf[j * 2 + 0], s);
                    s = fmaf(f0.y, wf[j * 2 + 1], s);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f1 = __bfloat1622float2(b1[j]);
                    s = fmaf(f1.x, wf[8 + j * 2 + 0], s);
                    s = fmaf(f1.y, wf[8 + j * 2 + 1], s);
                }
                acc[m] = s;
            }
        }
    } else {
        for (int c = lane; c < k; c += 32) {
            const float wval = static_cast<float>(static_cast<int>(wr[c]));
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                acc[m] = fmaf(__bfloat162float(x[static_cast<size_t>(m) * k + c]), wval, acc[m]);
            }
        }
    }

    const float sc = __ldg(scales + out_row);
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            const float res = v * sc;
            if constexpr (OUT_BF16) {
                reinterpret_cast<__nv_bfloat16*>(out)[static_cast<size_t>(m) * n + out_row] =
                    __float2bfloat16_rn(res);
            } else {
                reinterpret_cast<float*>(out)[static_cast<size_t>(m) * n + out_row] = res;
            }
        }
    }
}

template <bool OUT_BF16>
inline void dispatch_rowdot_q8_row_tm(const __nv_bfloat16* x, const int8_t* w,
                                      const float* scales, void* out,
                                      uint32_t m, uint32_t n, uint32_t k, cudaStream_t s) {
    const dim3 grid((n + 7u) / 8u);
    const dim3 block(256u);
    const int ni = static_cast<int>(n);
    const int ki = static_cast<int>(k);
    switch (m) {
        case 1: bf_ink2_rowdot_q8_row_tm<1, OUT_BF16><<<grid, block, 0, s>>>(x, w, scales, out, ni, ki); break;
        case 2: bf_ink2_rowdot_q8_row_tm<2, OUT_BF16><<<grid, block, 0, s>>>(x, w, scales, out, ni, ki); break;
        case 3: bf_ink2_rowdot_q8_row_tm<3, OUT_BF16><<<grid, block, 0, s>>>(x, w, scales, out, ni, ki); break;
        case 4: bf_ink2_rowdot_q8_row_tm<4, OUT_BF16><<<grid, block, 0, s>>>(x, w, scales, out, ni, ki); break;
        case 5: bf_ink2_rowdot_q8_row_tm<5, OUT_BF16><<<grid, block, 0, s>>>(x, w, scales, out, ni, ki); break;
        case 6: bf_ink2_rowdot_q8_row_tm<6, OUT_BF16><<<grid, block, 0, s>>>(x, w, scales, out, ni, ki); break;
        case 7: bf_ink2_rowdot_q8_row_tm<7, OUT_BF16><<<grid, block, 0, s>>>(x, w, scales, out, ni, ki); break;
        case 8: bf_ink2_rowdot_q8_row_tm<8, OUT_BF16><<<grid, block, 0, s>>>(x, w, scales, out, ni, ki); break;
        default: return;
    }
}

}  // namespace

namespace bf::inkling2 {

void launch_quantize_q8_row(uint64_t src_bf16, uint64_t dst_i8, uint64_t dst_scales_f32,
                            uint32_t rows, uint32_t cols, Stream s) {
    if (rows == 0 || cols == 0) return;
    bf_ink2_quantize_q8_row<<<dim3((rows + 7u) / 8u), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), reinterpret_cast<int8_t*>(dst_i8),
        reinterpret_cast<float*>(dst_scales_f32), static_cast<int>(rows), static_cast<int>(cols));
}

void launch_dequant_q8_row_to_bf16(uint64_t src_i8, uint64_t src_scales_f32, uint64_t dst_bf16,
                                   uint32_t rows, uint32_t cols, Stream s) {
    if (rows == 0 || cols == 0) return;
    bf_ink2_dequant_q8_row_to_bf16<<<dim3((rows + 7u) / 8u), dim3(256), 0, s>>>(
        reinterpret_cast<const int8_t*>(src_i8), reinterpret_cast<const float*>(src_scales_f32),
        reinterpret_cast<__nv_bfloat16*>(dst_bf16), static_cast<int>(rows), static_cast<int>(cols));
}

void launch_rowdot_q8_row(uint64_t x_bf16, uint64_t w_i8, uint64_t w_scales_f32, uint64_t out,
                          uint32_t rows, uint32_t n, uint32_t k, bool out_bf16, Stream s) {
    if (rows == 0 || n == 0 || k == 0) return;
    const size_t out_elem = out_bf16 ? sizeof(uint16_t) : sizeof(float);
    for (uint32_t r0 = 0; r0 < rows; r0 += 8u) {
        const uint32_t mr = (rows - r0 > 8u) ? 8u : (rows - r0);
        const auto* xr = reinterpret_cast<const __nv_bfloat16*>(
            x_bf16 + static_cast<uint64_t>(r0) * k * sizeof(uint16_t));
        auto* yr = reinterpret_cast<void*>(
            out + static_cast<uint64_t>(r0) * n * out_elem);
        const auto* wr = reinterpret_cast<const int8_t*>(w_i8);
        const auto* sr = reinterpret_cast<const float*>(w_scales_f32);
        if (out_bf16) {
            dispatch_rowdot_q8_row_tm<true>(xr, wr, sr, yr, mr, n, k, s);
        } else {
            dispatch_rowdot_q8_row_tm<false>(xr, wr, sr, yr, mr, n, k, s);
        }
    }
}

}  // namespace bf::inkling2
