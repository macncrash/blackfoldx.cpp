// Own kernels where the Python family used torch ops (integer work, copies, rounding), with the same bits.

#include <cuda_bf16.h>
#include <stdint.h>
#include "glm_pdl.cuh"

constexpr long long PAGE = 512;  // rows a KV page holds

// sparse.select_tokens' assembly, a block a row: K pools' `pool` tokens, then the tail; on pages each token's row.
extern "C" __global__ void tf_glm_dsa_tokens(const long long* pools, const int* pos, int K,
                                             int* __restrict__ tokens, int* __restrict__ counts,
                                             const int* pt, long long page_rows, int pool) {
    glm_pdl::enter();
    const int r = blockIdx.x;
    const long long q = static_cast<long long>(*pos) + r;
    const long long npool = (q + 1) / pool;
    const int width = pool * K + pool - 1;
    int* row = tokens + static_cast<long long>(r) * width;
    auto at = [&](long long t) { return static_cast<int>(pt ? pt[t / PAGE] * page_rows + t % PAGE : t); };
    for (int i = threadIdx.x; i < pool * K; i += blockDim.x)
        row[i] = at(pools[static_cast<long long>(r) * K + i / pool] * pool + i % pool);
    if (threadIdx.x < pool - 1) {
        const long long t = npool * pool + threadIdx.x;
        row[pool * K + threadIdx.x] = t <= q ? at(t) : -1;
    }
    if (threadIdx.x == 0) {
        int tail = 0;
        for (int t = 0; t < pool - 1; ++t) tail += npool * pool + t <= q;
        counts[r] = npool > K ? pool * K + tail : 0;
    }
}

// pos_dev + a (sparse.select_tokens' at = pos_dev + a for a row block past the first): one int32 on the device.
extern "C" __global__ void tf_glm_add_i32(const int* __restrict__ x, int a, int* __restrict__ out) {
    glm_pdl::enter();
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = *x + a;
}

// forward.shared_expert's b.ey[:, slot].copy_(b.sy): fp32 rows into slot `slot`, as is or bf16 round-to-nearest-even.
extern "C" __global__ void tf_glm_put_slot(const float* __restrict__ src, void* __restrict__ dst, int rows, int d,
                                           int slots, int slot, int bf16) {
    glm_pdl::enter();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(rows) * d) return;
    const long long r = i / d, c = i % d;
    const long long at = (r * slots + slot) * d + c;
    if (bf16) reinterpret_cast<__nv_bfloat16*>(dst)[at] = __float2bfloat16_rn(src[i]);
    else reinterpret_cast<float*>(dst)[at] = src[i];
}

// A strided destination's copy_ (Fp4Linear's out= column slice): `rows` rows of row_bytes between pitches, as is.
extern "C" __global__ void tf_glm_copy_rows(const unsigned char* __restrict__ src, long long src_pitch,
                                            unsigned char* __restrict__ dst, long long dst_pitch, int rows,
                                            int row_bytes) {
    glm_pdl::enter();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(rows) * row_bytes) return;
    const long long r = i / row_bytes, c = i % row_bytes;
    dst[r * dst_pitch + c] = src[r * src_pitch + c];
}

// TF_GLM_KV_HOST mark: each picked row (first counts[r] of tokens [rows][width]) gets a slot; slot_of -1 if unseen.
extern "C" __global__ void tf_glm_kvh_mark(const int* __restrict__ tokens, const int* __restrict__ counts, int width,
                                           long long total, int* slot_of, int* list, int* n, int cap,
                                           volatile int* over) {
    glm_pdl::enter();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    if (static_cast<int>(i % width) >= counts[i / width]) return;
    const int t = tokens[i];
    if (t < 0 || atomicCAS(slot_of + t, -1, -2) != -1) return;
    const int s = atomicAdd(n, 1);
    if (s < cap) {
        list[s] = t;
        slot_of[t] = s;
    } else {
        slot_of[t] = -1;  // past the slots: left unseen, and the call flagged in host memory (Gather.check reads it)
        *over = 1;
    }
}

// copy: slot s gets row list[s] (row_vec 16-byte words a row), one warp a row.
extern "C" __global__ void tf_glm_kvh_copy(const uint4* lc, const int* list,
                                           const int* n, uint4* __restrict__ slots, int row_vec, int cap) {
    glm_pdl::enter();
    const long long s = static_cast<long long>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (s >= min(*n, cap)) return;
    const long long t = list[s];
    for (int j = threadIdx.x % 32; j < row_vec; j += 32) slots[s * row_vec + j] = lc[t * row_vec + j];
}

// remap: the call's token lists name slots instead of rows (same order, so the attention sums are unchanged).
extern "C" __global__ void tf_glm_kvh_remap(int* tokens, const int* __restrict__ counts, int width, long long total,
                                            const int* __restrict__ slot_of) {
    glm_pdl::enter();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    if (static_cast<int>(i % width) >= counts[i / width]) return;
    const int t = tokens[i];
    if (t >= 0) tokens[i] = slot_of[t];
}

// reset: the rows this call marked are unseen again.
extern "C" __global__ void tf_glm_kvh_reset(const int* list, const int* n, int* slot_of, int cap) {
    glm_pdl::enter();
    const long long s = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s < min(*n, cap)) slot_of[list[s]] = -1;
}

// rows: a sequence's rows 0 .. *pos + rows (at most max_rows) into slots in position order, through its page table.
extern "C" __global__ void tf_glm_kvh_rows(const uint4* lc, const int* pt, long long page_rows,
                                           const int* pos, int rows, uint4* __restrict__ slots, int row_vec,
                                           int max_rows) {
    glm_pdl::enter();
    const long long s = static_cast<long long>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (s >= min(static_cast<long long>(*pos) + rows, static_cast<long long>(max_rows))) return;
    const long long t = pt ? pt[s / PAGE] * page_rows + s % PAGE : s;
    for (int j = threadIdx.x % 32; j < row_vec; j += 32) slots[s * row_vec + j] = lc[t * row_vec + j];
}

// prev_mark: prev_of[row] = its slot in the layer's row cache, except rows this call writes (rejected drafts' rows).
extern "C" __global__ void tf_glm_kvh_prev_mark(const int* prev_rows, const int* prev_n,
                                                int* prev_of, const int* pt, long long page_rows,
                                                const int* pos, int rows) {
    glm_pdl::enter();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *prev_n) return;
    const int t = prev_rows[i];
    for (int r = 0; r < rows; ++r) {
        const long long q = static_cast<long long>(*pos) + r;
        if (pt[q / PAGE] * page_rows + q % PAGE == t) return;
    }
    prev_of[t] = i;
}

// copy_cached: as copy, from the layer's cache where the row is there, else from host memory.
extern "C" __global__ void tf_glm_kvh_copy_cached(const uint4* lc, const int* list,
                                                  const int* n, uint4* __restrict__ slots, int row_vec,
                                                  int cap, const int* prev_of,
                                                  const uint4* cache) {
    glm_pdl::enter();
    const long long s = static_cast<long long>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (s >= min(*n, cap)) return;
    const long long t = list[s];
    const int p = prev_of[t];
    const uint4* src = p >= 0 ? cache + static_cast<long long>(p) * row_vec : lc + t * row_vec;
    for (int j = threadIdx.x % 32; j < row_vec; j += 32) slots[s * row_vec + j] = src[j];
}

// keep: the call's gathered rows become the layer's cache (the first cache_rows of them), one warp a row.
extern "C" __global__ void tf_glm_kvh_keep(const uint4* slots, const int* list,
                                           const int* n, uint4* __restrict__ cache, int* prev_rows,
                                           int* prev_n, int row_vec, int cache_rows) {
    glm_pdl::enter();
    const long long s = static_cast<long long>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const int m = min(*n, cache_rows);
    if (s == 0 && threadIdx.x == 0) *prev_n = m;
    if (s >= m) return;
    if (threadIdx.x % 32 == 0) prev_rows[s] = list[s];
    for (int j = threadIdx.x % 32; j < row_vec; j += 32) cache[s * row_vec + j] = slots[s * row_vec + j];
}

// unmark: the previous call's rows (old_rows, old_n) and this call's (list, n) are unseen again.
extern "C" __global__ void tf_glm_kvh_unmark(const int* old_rows, const int* old_n,
                                             int* prev_of, const int* list, const int* n,
                                             int* slot_of, int cap) {
    glm_pdl::enter();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < *old_n) prev_of[old_rows[i]] = -1;
    if (i < min(*n, cap)) slot_of[list[i]] = -1;
}

// ---------------------------------------------------------------------------------------------------------------
// Online W8A16 (per-row symmetric INT8) dense linear quantization, multi-row GEMV (M=1..8), and prefill dequant.
// ---------------------------------------------------------------------------------------------------------------

namespace {

__device__ __forceinline__ int bf_quant_i8(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return q;
}

__device__ __forceinline__ uint32_t bf_pack_i8x4(int a, int b, int c, int d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(b))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d))) << 24);
}

__device__ __forceinline__ void bf_unpack_i8x4(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
    f0 = static_cast<float>(static_cast<int>(static_cast<int8_t>(w & 0xFFu)));
    f1 = static_cast<float>(static_cast<int>(static_cast<int8_t>((w >> 8) & 0xFFu)));
    f2 = static_cast<float>(static_cast<int>(static_cast<int8_t>((w >> 16) & 0xFFu)));
    f3 = static_cast<float>(static_cast<int>(static_cast<int8_t>((w >> 24) & 0xFFu)));
}

// One warp per row, 8 warps per block: [N, K] BF16 -> [N, K] int8 + [N] fp32 scale (amax / 127).
__global__ void __launch_bounds__(256)
bf_glm5_quantize_w8a16_rowwise(const __nv_bfloat16* __restrict__ src,
                               int8_t* __restrict__ dst_q,
                               float* __restrict__ dst_scale,
                               int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const __nv_bfloat16* sr = src + static_cast<size_t>(row) * K;
    int8_t* qr = dst_q + static_cast<size_t>(row) * K;
    const bool vec8 = ((K & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(qr) & 7u) == 0u);

    float amax = 0.0f;
    if (vec8) {
        const int nvec = K >> 3;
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
        for (int k = lane; k < K; k += 32) {
            amax = fmaxf(amax, fabsf(__bfloat162float(sr[k])));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }

    constexpr float kMinAmax = 1e-30f;
    const bool nonzero = (amax >= kMinAmax && amax < 3.4e38f);
    const float scale = nonzero ? (amax / 127.0f) : 1.0f;
    const float inv_scale = nonzero ? (127.0f / amax) : 0.0f;
    if (lane == 0) dst_scale[row] = scale;

    if (vec8) {
        const int nvec = K >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(sr);
        uint2* qv = reinterpret_cast<uint2*>(qr);
        for (int i = lane; i < nvec; i += 32) {
            const uint4 u = sv[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            const float2 f0 = __bfloat1622float2(p[0]);
            const float2 f1 = __bfloat1622float2(p[1]);
            const float2 f2 = __bfloat1622float2(p[2]);
            const float2 f3 = __bfloat1622float2(p[3]);
            const uint32_t lo = bf_pack_i8x4(bf_quant_i8(f0.x, inv_scale), bf_quant_i8(f0.y, inv_scale),
                                             bf_quant_i8(f1.x, inv_scale), bf_quant_i8(f1.y, inv_scale));
            const uint32_t hi = bf_pack_i8x4(bf_quant_i8(f2.x, inv_scale), bf_quant_i8(f2.y, inv_scale),
                                             bf_quant_i8(f3.x, inv_scale), bf_quant_i8(f3.y, inv_scale));
            qv[i] = make_uint2(lo, hi);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            qr[k] = static_cast<int8_t>(bf_quant_i8(__bfloat162float(sr[k]), inv_scale));
        }
    }
}

// Vectorized 16-byte W8A16 GEMV sharing each int4 weight load across TM = 1..8 rows in registers.
// Uses wait-only PDL (enter_weights) so dependent kernels wait for full grid completion before reading Y.
template <int TM, bool OUT_F32>
__global__ void __launch_bounds__(256)
bf_glm5_gemv_w8a16_bf16_kernel(const __nv_bfloat16* X, int ldx,
                               const int8_t* __restrict__ W,
                               const float* __restrict__ scale,
                               void* __restrict__ Y,
                               int N, int K) {
    glm_pdl::enter_weights();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const int8_t* wr = W + static_cast<size_t>(n) * K;
    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    const bool vec16 = ((K & 15) == 0) && ((ldx & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u);

    if (vec16) {
        const int nvec = K >> 4;
        const uint4* wv = reinterpret_cast<const uint4*>(wr);
        for (int vi = lane; vi < nvec; vi += 32) {
            const uint4 wq = __ldg(wv + vi);
            float wf[16];
            bf_unpack_i8x4(wq.x, wf[0], wf[1], wf[2], wf[3]);
            bf_unpack_i8x4(wq.y, wf[4], wf[5], wf[6], wf[7]);
            bf_unpack_i8x4(wq.z, wf[8], wf[9], wf[10], wf[11]);
            bf_unpack_i8x4(wq.w, wf[12], wf[13], wf[14], wf[15]);

            const int k0 = vi << 4;
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * ldx + k0);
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
        for (int k = lane; k < K; k += 32) {
            const float wval = static_cast<float>(static_cast<int>(wr[k]));
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                acc[m] = fmaf(__bfloat162float(X[static_cast<size_t>(m) * ldx + k]), wval, acc[m]);
            }
        }
    }

    const float sc = __ldg(scale + n);
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, o);
        }
        if (lane == 0) {
            const float res = v * sc;
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(Y)[static_cast<size_t>(m) * N + n] = res;
            } else {
                reinterpret_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(res);
            }
        }
    }
}

// Fast vectorized W8A16 -> BF16 unpack for prefill cuBLAS Tensor-Core GEMM (wide rows: K % 16 == 0, K >= 2048).
__global__ void __launch_bounds__(256)
bf_glm5_dequant_w8a16_wide(const int8_t* __restrict__ src_q,
                           const float* __restrict__ src_scale,
                           __nv_bfloat16* __restrict__ dst_bf16,
                           int N, int K) {
    glm_pdl::enter_weights();
    const int row = blockIdx.x;
    if (row >= N) return;
    const int nvec = K >> 4;
    const int vi = blockIdx.y * 256 + threadIdx.x;
    if (vi >= nvec) return;

    const float sc = __ldg(src_scale + row);
    const uint4 wq = __ldg(reinterpret_cast<const uint4*>(src_q + static_cast<size_t>(row) * K) + vi);
    float wf[16];
    bf_unpack_i8x4(wq.x, wf[0], wf[1], wf[2], wf[3]);
    bf_unpack_i8x4(wq.y, wf[4], wf[5], wf[6], wf[7]);
    bf_unpack_i8x4(wq.z, wf[8], wf[9], wf[10], wf[11]);
    bf_unpack_i8x4(wq.w, wf[12], wf[13], wf[14], wf[15]);

    uint4 o0, o1;
    __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        p0[j] = __floats2bfloat162_rn(wf[j * 2 + 0] * sc, wf[j * 2 + 1] * sc);
        p1[j] = __floats2bfloat162_rn(wf[8 + j * 2 + 0] * sc, wf[8 + j * 2 + 1] * sc);
    }
    uint4* dst_v = reinterpret_cast<uint4*>(dst_bf16 + static_cast<size_t>(row) * K);
    dst_v[vi * 2 + 0] = o0;
    dst_v[vi * 2 + 1] = o1;
}

// Warp-per-row W8A16 -> BF16 unpack for narrower or unaligned K.
__global__ void __launch_bounds__(256)
bf_glm5_dequant_w8a16_warp(const int8_t* __restrict__ src_q,
                           const float* __restrict__ src_scale,
                           __nv_bfloat16* __restrict__ dst_bf16,
                           int N, int K) {
    glm_pdl::enter_weights();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const float sc = __ldg(src_scale + row);
    const int8_t* qr = src_q + static_cast<size_t>(row) * K;
    __nv_bfloat16* dr = dst_bf16 + static_cast<size_t>(row) * K;
    const bool vec16 = ((K & 15) == 0) &&
                       ((reinterpret_cast<uintptr_t>(qr) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(dr) & 15u) == 0u);
    if (vec16) {
        const int nvec = K >> 4;
        const uint4* qv = reinterpret_cast<const uint4*>(qr);
        uint4* dv = reinterpret_cast<uint4*>(dr);
        for (int vi = lane; vi < nvec; vi += 32) {
            const uint4 wq = __ldg(qv + vi);
            float wf[16];
            bf_unpack_i8x4(wq.x, wf[0], wf[1], wf[2], wf[3]);
            bf_unpack_i8x4(wq.y, wf[4], wf[5], wf[6], wf[7]);
            bf_unpack_i8x4(wq.z, wf[8], wf[9], wf[10], wf[11]);
            bf_unpack_i8x4(wq.w, wf[12], wf[13], wf[14], wf[15]);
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
        for (int k = lane; k < K; k += 32) {
            dr[k] = __float2bfloat16_rn(static_cast<float>(static_cast<int>(qr[k])) * sc);
        }
    }
}

template <bool OUT_F32>
static inline void dispatch_gemv_w8a16_m(const __nv_bfloat16* x, int ldx, const int8_t* w,
                                         const float* scale, void* y, uint32_t m, uint32_t n,
                                         uint32_t k, cudaStream_t s) {
    const dim3 grid((n + 7u) / 8u);
    const dim3 block(256u);
    const int ni = static_cast<int>(n);
    const int ki = static_cast<int>(k);
    switch (m) {
        case 1: bf_glm5_gemv_w8a16_bf16_kernel<1, OUT_F32><<<grid, block, 0, s>>>(x, ldx, w, scale, y, ni, ki); break;
        case 2: bf_glm5_gemv_w8a16_bf16_kernel<2, OUT_F32><<<grid, block, 0, s>>>(x, ldx, w, scale, y, ni, ki); break;
        case 3: bf_glm5_gemv_w8a16_bf16_kernel<3, OUT_F32><<<grid, block, 0, s>>>(x, ldx, w, scale, y, ni, ki); break;
        case 4: bf_glm5_gemv_w8a16_bf16_kernel<4, OUT_F32><<<grid, block, 0, s>>>(x, ldx, w, scale, y, ni, ki); break;
        case 5: bf_glm5_gemv_w8a16_bf16_kernel<5, OUT_F32><<<grid, block, 0, s>>>(x, ldx, w, scale, y, ni, ki); break;
        case 6: bf_glm5_gemv_w8a16_bf16_kernel<6, OUT_F32><<<grid, block, 0, s>>>(x, ldx, w, scale, y, ni, ki); break;
        case 7: bf_glm5_gemv_w8a16_bf16_kernel<7, OUT_F32><<<grid, block, 0, s>>>(x, ldx, w, scale, y, ni, ki); break;
        case 8: bf_glm5_gemv_w8a16_bf16_kernel<8, OUT_F32><<<grid, block, 0, s>>>(x, ldx, w, scale, y, ni, ki); break;
        default: return;
    }
}

}  // namespace

#include "blackfold/glm5_kernels.hpp"

namespace bf::glm5 {

void launch_add_i32(uint64_t x_dev, int32_t a, uint64_t out_dev, Stream s) {
    tf_glm_add_i32<<<dim3(1), dim3(32), 0, s>>>(
        reinterpret_cast<const int*>(x_dev), a, reinterpret_cast<int*>(out_dev));
}

void launch_add_i32_internal(uint64_t x_dev, int32_t a, uint64_t out_dev, Stream s) {
    launch_add_i32(x_dev, a, out_dev, s);
}

void launch_dsa_tokens_internal(uint64_t pools_dev, uint64_t pos_dev, int32_t topk_pools,
                                uint64_t tokens_out, uint64_t counts_out, int32_t pool,
                                uint32_t rows, Stream s) {
    tf_glm_dsa_tokens<<<dim3(rows), dim3(256), 0, s>>>(
        reinterpret_cast<const long long*>(pools_dev), reinterpret_cast<const int*>(pos_dev),
        topk_pools, reinterpret_cast<int*>(tokens_out), reinterpret_cast<int*>(counts_out),
        nullptr, 0, pool);
}

void launch_quantize_bf16_to_w8a16_rowwise(uint64_t src_bf16, uint64_t dst_q_i8,
                                           uint64_t dst_scale_f32, uint32_t n, uint32_t k,
                                           Stream s) {
    if (n == 0 || k == 0) return;
    bf_glm5_quantize_w8a16_rowwise<<<dim3((n + 7u) / 8u), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<int8_t*>(dst_q_i8),
        reinterpret_cast<float*>(dst_scale_f32),
        static_cast<int>(n), static_cast<int>(k));
}

void launch_gemv_w8a16_bf16(uint64_t x_bf16, uint32_t ldx, uint64_t w_q_i8,
                            uint64_t w_scale_f32, uint64_t y_out, uint32_t m, uint32_t n,
                            uint32_t k, bool out_f32, Stream s) {
    if (m == 0 || n == 0 || k == 0) return;
    const size_t y_elem = out_f32 ? 4u : 2u;
    for (uint32_t r0 = 0; r0 < m; r0 += 8u) {
        const uint32_t mr = (m - r0 > 8u) ? 8u : (m - r0);
        const auto* xr = reinterpret_cast<const __nv_bfloat16*>(
            x_bf16 + static_cast<uint64_t>(r0) * ldx * 2u);
        auto* yr = reinterpret_cast<void*>(
            y_out + static_cast<uint64_t>(r0) * n * y_elem);
        const auto* wr = reinterpret_cast<const int8_t*>(w_q_i8);
        const auto* sr = reinterpret_cast<const float*>(w_scale_f32);
        if (out_f32) {
            dispatch_gemv_w8a16_m<true>(xr, static_cast<int>(ldx), wr, sr, yr, mr, n, k, s);
        } else {
            dispatch_gemv_w8a16_m<false>(xr, static_cast<int>(ldx), wr, sr, yr, mr, n, k, s);
        }
    }
}

void launch_dequant_w8a16_to_bf16(uint64_t src_q_i8, uint64_t src_scale_f32,
                                  uint64_t dst_bf16, uint32_t n, uint32_t k, Stream s) {
    if (n == 0 || k == 0) return;
    const bool aligned16 = ((k & 15u) == 0u) && ((src_q_i8 & 15u) == 0u) && ((dst_bf16 & 15u) == 0u);
    if (aligned16 && k >= 2048u) {
        const uint32_t nvec = k >> 4;
        const dim3 grid(n, (nvec + 255u) / 256u);
        bf_glm5_dequant_w8a16_wide<<<grid, dim3(256), 0, s>>>(
            reinterpret_cast<const int8_t*>(src_q_i8),
            reinterpret_cast<const float*>(src_scale_f32),
            reinterpret_cast<__nv_bfloat16*>(dst_bf16),
            static_cast<int>(n), static_cast<int>(k));
    } else {
        bf_glm5_dequant_w8a16_warp<<<dim3((n + 7u) / 8u), dim3(256), 0, s>>>(
            reinterpret_cast<const int8_t*>(src_q_i8),
            reinterpret_cast<const float*>(src_scale_f32),
            reinterpret_cast<__nv_bfloat16*>(dst_bf16),
            static_cast<int>(n), static_cast<int>(k));
    }
}

}  // namespace bf::glm5
