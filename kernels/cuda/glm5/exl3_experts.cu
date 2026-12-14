// EXL3 routed experts: grouping, grouped GEMMs, epilogues; port of tensorfold's experts.cu (ExLlamaV3, Turboderp).

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "exl3_decode.cuh"
#include "exl3_plan.cuh"
#include "exl3_grouped.cuh"

// ---------------------------------------------------------------------------------------------------------------

// sm_120 and sm_121 read a warp's next k tile ahead, bit-equal (contract_exl3_grouped.zig); older SMs keep main's loop.
#if __CUDA_ARCH__ >= 1200
constexpr int GROUPED_LOAD = tf_exl3::AHEAD;
#else
constexpr int GROUPED_LOAD = tf_exl3::PLAIN;
#endif

// Defined before the others: nvcc 13.3 then leaves tf_exl3_grouped_2's sm_12x SASS as it was.
extern "C" __global__ void tf_exl3_grouped_wide_2(tf_exl3::GroupedArgs a) {  // mul1, 64 columns by 32 members
    tf_exl3::grouped_body<2, 4, 4, GROUPED_LOAD, 2>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void tf_exl3_grouped_0(tf_exl3::GroupedArgs a) {  // 3inst, any width
    tf_exl3::grouped_body<0, 8, 4, GROUPED_LOAD>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void tf_exl3_grouped_1(tf_exl3::GroupedArgs a) {  // mcg, any width
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void tf_exl3_grouped_2(tf_exl3::GroupedArgs a) {  // mul1, any width (RED-SNOW's experts)
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

namespace tf_exl3 {

// Grouping in one block: distinct experts (< E) in id order, members row * 32 + slot in row order, -1 after the last.
constexpr int GROUP_THREADS = 1024;
constexpr int GROUP_PER_THREAD = 4;

struct GroupArgs {
    const int* pick; // int32 [rows * slots]
    int* uids; // int32 [nexp_max]
    int* ucount; // int32 [1]
    int* members; // int32 [nexp_max, maxm]
    int rows, slots, experts, maxm;
};

extern "C" __global__ void __launch_bounds__(GROUP_THREADS) tf_exl3_group(const GroupArgs a) {
    extern __shared__ int sh_pick[];
    __shared__ int warp_tot[GROUP_THREADS / 32];
    const int n = a.rows * a.slots;
    for (int i = threadIdx.x; i < n; i += GROUP_THREADS) sh_pick[i] = a.pick[i];
    __syncthreads();
    int cnt[GROUP_PER_THREAD];
    int used = 0;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        int c = 0;
        if (e < a.experts)
            for (int i = 0; i < n; ++i) c += sh_pick[i] == e;
        cnt[q] = c;
        used += c > 0;
    }
    // exclusive scan of `used` over threads
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int v = warp_tot[lane];
        int s = v;
        for (int o = 1; o < 32; o <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v; // exclusive per warp
        if (lane == 31) a.ucount[0] = s;
    }
    __syncthreads();
    int place = warp_tot[warp] + inc - used;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        if (cnt[q] == 0) continue;
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        a.uids[place] = e;
        int j = 0;
        for (int i = 0; i < n && j < a.maxm; ++i)
            if (sh_pick[i] == e) a.members[place * a.maxm + j++] = (i / a.slots) * 32 + (i % a.slots);
        for (; j < a.maxm; ++j) a.members[place * a.maxm + j] = -1;
        ++place;
    }
}

// Program (slot, 128-block of K, matrix): Xh = fp16((x * suh) @ H) for gate and up of every routed slot (pick < E).
struct RotInArgs {
    const void* x; // bf16 or fp16 [rows, x_stride]
    int x_stride;
    int x_dtype; // 0: fp16, 1: bf16 (exl3.zig DType)
    const int* pick; // int32 [rows * slots]
    const half* suh0; // fp16 [E, K], gate
    const half* suh1; // fp16 [E, K], up
    half* out0; // fp16 [P, K]
    half* out1;
    int k, slots, experts;
};

extern "C" __global__ void tf_exl3_experts_rot_in(const RotInArgs a) {
    const int p = blockIdx.x, blk = blockIdx.y, mat = blockIdx.z;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    const int lane = threadIdx.x;
    const int row = p / a.slots;
    const half* suh = (mat ? a.suh1 : a.suh0) + (size_t)e * a.k + blk * 128 + 4 * lane;
    const uint16_t* xr = reinterpret_cast<const uint16_t*>(a.x) + (size_t)row * a.x_stride + blk * 128 + 4 * lane;
    float v[4];
    if (a.x_dtype == 1) {
        const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(xr);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xv[j]) * __half2float(suh[j]);
    } else {
        const half* xv = reinterpret_cast<const half*>(xr);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __half2float(xv[j]) * __half2float(suh[j]);
    }
    fwht128(v, lane);
    half* o = (mat ? a.out1 : a.out0) + (size_t)p * a.k + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// Program (slot, 128-block of the width): splits summed in order, rotated, * svh, SwiGLU (0: bf16, 1: fp32), then Xd.
struct GateUpArgs {
    const float* z; // [(mat * sk + split) * P + p] * N + col
    const int* pick; // int32 [P]
    const half* svh_g; // fp16 [E, N]
    const half* svh_u; // fp16 [E, N]
    const half* suh_d; // fp16 [E, N]
    half* xd; // fp16 [P, N]
    int p, n, sk, experts;
    float limit;
    int act_mode;
};

// The gate and up splits of pair p summed in order and rotated back (before the scales).
__device__ __forceinline__ void gateup_sums(const GateUpArgs& a, int p, int n, int lane, float (&gv)[4],
                                            float (&uv)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sg = 0.f, su = 0.f;
        for (int s = 0; s < a.sk; ++s) {
            sg += a.z[((size_t)(0 * a.sk + s) * a.p + p) * a.n + n + j];
            su += a.z[((size_t)(1 * a.sk + s) * a.p + p) * a.n + n + j];
        }
        gv[j] = sg;
        uv[j] = su;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
}

// The activations rotated into the down projection's inputs.
__device__ __forceinline__ void gateup_store(const GateUpArgs& a, int p, int n, int lane, float (&v)[4]) {
    fwht128(v, lane);
    half* o = a.xd + (size_t)p * a.n + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

extern "C" __global__ void tf_exl3_gateup_epilogue(const GateUpArgs a) {
    const int p = blockIdx.x, blk = blockIdx.y;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    const int lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
    gateup_sums(a, p, n, lane, gv, uv);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if (a.act_mode == 0) {
            float gg = bf16r(gv[j] * HAD_SCALE * __half2float(a.svh_g[(size_t)e * a.n + n + j]));
            float uu = bf16r(uv[j] * HAD_SCALE * __half2float(a.svh_u[(size_t)e * a.n + n + j]));
            if (a.limit > 0) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
            act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        } else {
            float gg = gv[j] * HAD_SCALE * __half2float(a.svh_g[(size_t)e * a.n + n + j]);
            float uu = uv[j] * HAD_SCALE * __half2float(a.svh_u[(size_t)e * a.n + n + j]);
            if (a.limit > 0) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
            act = gg / (1.f + expf(-gg)) * uu;
        }
        v[j] = act * __half2float(a.suh_d[(size_t)e * a.n + n + j]);
    }
    gateup_store(a, p, n, lane, v);
}

// act_mode 3, Inkling 2's softcapped SwiGLU: gate_cap tanh(g / gate_cap) sigmoid(g) up_cap tanh(u / up_cap), fp32.
struct CappedArgs {
    GateUpArgs g;
    float gate_cap, up_cap;
};

extern "C" __global__ void tf_exl3_gateup_capped(const CappedArgs c) {
    const GateUpArgs& a = c.g;
    const int p = blockIdx.x, blk = blockIdx.y;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    const int lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
    gateup_sums(a, p, n, lane, gv, uv);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = gv[j] * HAD_SCALE * __half2float(a.svh_g[(size_t)e * a.n + n + j]);
        const float u = uv[j] * HAD_SCALE * __half2float(a.svh_u[(size_t)e * a.n + n + j]);
        // Each product and the sum round on their own: core's flags would otherwise fuse them into FMAs.
        const float gs = __fmul_rn(__fmul_rn(c.gate_cap, tanhf(g / c.gate_cap)), 1.f / __fadd_rn(1.f, expf(-g)));
        const float act = __fmul_rn(__fmul_rn(gs, c.up_cap), tanhf(u / c.up_cap));
        v[j] = __fmul_rn(act, __half2float(a.suh_d[(size_t)e * a.n + n + j]));
    }
    gateup_store(a, p, n, lane, v);
}

// Program (member row, 128-block of the width): down epilogue and combine in one launch, the same bits as the two.
struct DownArgs {
    const float* z; // [split * P + p] * D + col
    const int* pick; // int32 [P]
    const half* svh_d; // fp16 [E, D]
    float* y; // fp32 [P, D]
    const float* wts; // fp32 [rows, slots]
    float* out; // fp32 [rows, D]
    int p, d, sk, experts, slots;
};

extern "C" __global__ void tf_exl3_down_combine(const DownArgs a) {
    __shared__ float4 part[32][32]; // [slot][lane]: the slot's 4 outputs of the lane
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    const int p = r * a.slots + k;
    const int e = a.pick[p];
    float o[4];
    if (e >= 0 && e < a.experts) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.f;
            for (int q = 0; q < a.sk; ++q) s += a.z[((size_t)q * a.p + p) * a.d + n + j];
            v[j] = s;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = v[j] * HAD_SCALE * __half2float(a.svh_d[(size_t)e * a.d + n + j]);
            a.y[(size_t)p * a.d + n + j] = o[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = a.y[(size_t)p * a.d + n + j];
    }
    if (!a.wts) return; // runSlots reads the same post-rotation per-slot FP32 outputs without reducing them.
    part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (k != 0) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < a.slots; ++q) {
        const float w = a.wts[r * a.slots + q];
        const float4 u = part[q][lane];
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) a.out[(size_t)r * a.d + n + j] = acc[j];
}

}  // namespace tf_exl3

extern "C" __global__ void tf_exl3_plan_rotate(const PlanStage a) {
    const int it = blockIdx.x, blk = blockIdx.y, mat = blockIdx.z;
    if (it >= a.counts[0]) return;
    const int e = a.items[3 * it], first = a.items[3 * it + 1], count = a.items[3 * it + 2];
    if (e == a.skip) return;
    const int lane = threadIdx.x;
    const half* su = (mat ? a.su1 : a.su0) + (size_t)e * a.k + blk * 128 + 4 * lane;
    for (int j = 0; j < count; ++j) {
        const int p = a.members[first + j], row = a.slots ? p / a.slots : p;
        const __nv_bfloat16* x = a.x + (size_t)row * a.stride + blk * 128 + 4 * lane;
        float v[4];
        for (int q = 0; q < 4; ++q) v[q] = __bfloat162float(x[q]) * __half2float(su[q]);
        tf_exl3::fwht128(v, lane);
        half* out = (mat ? a.x1 : a.x0) + (size_t)p * a.k + blk * 128 + 4 * lane;
        for (int q = 0; q < 4; ++q) out[q] = __float2half_rn(v[q] * tf_exl3::HAD_SCALE);
    }
}

extern "C" __global__ void tf_exl3_plan_finish(const PlanStage a) { tf_exl3::plan_finish<tf_exl3::FINISH_SERVED>(a); }
extern "C" __global__ void tf_exl3_plan_finish_after(const PlanStage a) { tf_exl3::plan_finish<tf_exl3::FINISH_SERVED, true>(a); }

// Transposed fp32 prompt accumulators in the shared EXL3 module; decode kernels above stay unchanged.
#include "exl3_prompt.cuh"
using namespace tf_exl3_prompt;
extern "C" __global__ void tf_exl3_prompt_rotate(const __nv_bfloat16* __restrict__ x, int x_stride, const half* __restrict__ suh,
        half* __restrict__ out, int K) {
    const int row = blockIdx.x, blk = blockIdx.y;
    const int lane = threadIdx.x;
    const half* sh = suh + blk * 128 + 4 * lane;
    const __nv_bfloat16* xr = x + (size_t)row * x_stride + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(sh[j]);
    fwht128(v, lane);
    half* o = out + (size_t)row * K + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// Gate and up of one width K2 (8: 4 bits, 6: 3 bits), the shared expert skipped before any payload read.
template <int K2>
__device__ __forceinline__ void prompt_gu(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {

    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;

    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<K2>()];   // one buffer for either instantiation
    __shared__ int rows_sh[TPM];
    if (xdiv > 1) tgateup<TPM, K2>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
    else tgateup<2 * TPM, K2>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, limit, act_mode, smem_raw, rows_sh);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    prompt_gu<8>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, skip);
}

// The same at 3 bits: gate and up both 3-bit mcg (tile_words<6>: 96-byte tiles), the arguments tf_exl3_prompt_gu's.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k6(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    prompt_gu<6>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, skip);
}

// Block (256 model-width columns, item): y[row][slot][:] = the down epilogue of the item's pairs (this rank's share).
template <int K2>
__device__ __forceinline__ void prompt_down(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {

    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<K2>()];
    __shared__ int rows_sh[TPM];
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TMT][TNB][4];
    tmain<1, TPM, K2>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Ed, DN_ES, warp * TMT * 16, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int n = cb * 256 + blk * 128 + 4 * lane;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = Ed[(size_t)i * DN_ES + blk * 128 + 4 * lane + j];
                fwht128(v, lane);
                float* o = y + (size_t)p * D + n;
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(svh_d[(size_t)e * D + n + j]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {
    prompt_down<8>(Xd, Td, items, counts, members, svh_d, y, K, D, skip);
}

// The same at 3 bits (3-bit mcg down), the arguments tf_exl3_prompt_down's.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k6(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {
    prompt_down<6>(Xd, Td, items, counts, members, svh_d, y, K, D, skip);
}

// Mixed widths (a K2 an expert: full GLM-5.3's EXL3): one launch a width over every item, the others' items left alone.
template <int K2>
__device__ __forceinline__ bool other_width(const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ k2, int skip) {
    const int item = blockIdx.y;
    if (item >= counts[0]) return false;
    const int e = items[3 * item];
    return e != skip && k2[e] != K2;   // the shared expert's id has no width: its guard comes first
}

// Gate and up of the layer's 2-bit experts (tf_exl3_prompt_gu's arguments, then each expert's width).
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_m4(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip, const int* __restrict__ k2) {
    if (!other_width<4>(items, counts, k2, skip)) prompt_gu<4>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, skip);
}

// Gate and up of the layer's 3-bit experts (tf_exl3_prompt_gu's arguments, then each expert's width).
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_m6(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip, const int* __restrict__ k2) {
    if (!other_width<6>(items, counts, k2, skip)) prompt_gu<6>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, skip);
}

// Gate and up of the layer's 4-bit experts (tf_exl3_prompt_gu's arguments, then each expert's width).
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_m8(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip, const int* __restrict__ k2) {
    if (!other_width<8>(items, counts, k2, skip)) prompt_gu<8>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, skip);
}

// Down of the layer's 2-bit experts (tf_exl3_prompt_down's arguments, then each expert's width).
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_m4(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip, const int* __restrict__ k2) {
    if (!other_width<4>(items, counts, k2, skip)) prompt_down<4>(Xd, Td, items, counts, members, svh_d, y, K, D, skip);
}

// Down of the layer's 3-bit experts (tf_exl3_prompt_down's arguments, then each expert's width).
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_m6(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip, const int* __restrict__ k2) {
    if (!other_width<6>(items, counts, k2, skip)) prompt_down<6>(Xd, Td, items, counts, members, svh_d, y, K, D, skip);
}

// Down of the layer's 4-bit experts (tf_exl3_prompt_down's arguments, then each expert's width).
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_m8(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip, const int* __restrict__ k2) {
    if (!other_width<8>(items, counts, k2, skip)) prompt_down<8>(Xd, Td, items, counts, members, svh_d, y, K, D, skip);
}

#include "blackfold/glm5_kernels.hpp"
#include <algorithm>

// Build 64-member prompt items (e, first, count) and flat slot members[0..pairs-1] in one block.
static __global__ void __launch_bounds__(512)
    bf_exl3_build_items(const int* __restrict__ picks, int pairs, int experts, int tile,
                        int* __restrict__ items, int* __restrict__ counts, int* __restrict__ members) {
    __shared__ int ecnt[512];
    __shared__ int eoff[512];
    __shared__ int ecur[512];
    __shared__ int eitm[512];
    const int tid = threadIdx.x;
    if (tid < experts) ecnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < pairs; i += blockDim.x) {
        const int e = picks[i];
        if (e >= 0 && e < experts) atomicAdd(&ecnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int off = 0;
        int it = 0;
        for (int e = 0; e < experts; ++e) {
            const int c = ecnt[e];
            eoff[e] = off;
            ecur[e] = off;
            eitm[e] = it;
            off += c;
            if (c > 0) it += (c + tile - 1) / tile;
        }
        counts[0] = it;
    }
    __syncthreads();
    for (int i = tid; i < pairs; i += blockDim.x) {
        const int e = picks[i];
        if (e >= 0 && e < experts) {
            const int pos = atomicAdd(&ecur[e], 1);
            members[pos] = i;
        }
    }
    if (tid < experts) {
        const int c = ecnt[tid];
        if (c > 0) {
            const int n_it = (c + tile - 1) / tile;
            const int base_off = eoff[tid];
            const int base_it = eitm[tid];
            for (int t = 0; t < n_it; ++t) {
                const int idx = base_it + t;
                const int cnt = (t + 1 < n_it) ? tile : (c - t * tile);
                items[3 * idx + 0] = tid;
                items[3 * idx + 1] = base_off + t * tile;
                items[3 * idx + 2] = cnt;
            }
        }
    }
}

namespace bf::glm5 {

static inline size_t align256_exl3(size_t n) { return (n + 255u) & ~size_t(255u); }

static inline uint32_t exl3_plan_sk(uint32_t k, uint32_t n, bool gateup, uint32_t rows) {
    if (rows >= 64u) return 1u;
    const uint32_t cands[3] = {gateup ? 4u : 1u, 2u, 1u};
    for (uint32_t sk : cands) {
        if ((k % (16u * sk * 4u) == 0u) && (n % 128u == 0u)) return sk;
    }
    return 1u;
}

static inline size_t exl3_scratch_for_rows(uint32_t rows, uint32_t slots, uint32_t experts,
                                           uint32_t dims, uint32_t width) {
    const uint32_t g_sk = exl3_plan_sk(dims, width, true, rows);
    const uint32_t d_sk = exl3_plan_sk(width, dims, false, rows);
    const size_t p = static_cast<size_t>(rows) * slots;
    const size_t maxu = std::min<size_t>(p, experts);
    const size_t max_items = static_cast<size_t>(experts) + (p + 63u) / 64u;
    const size_t grouped_sz =
           align256_exl3(p * dims * 2u) +
           align256_exl3(p * dims * 2u) +
           align256_exl3(p * width * 2u) +
           align256_exl3(std::max<size_t>(2u * g_sk * width, d_sk * dims) * p * 4u) +
           align256_exl3(maxu * 4u) +
           256u +
           align256_exl3(maxu * rows * 4u);
    const size_t prompt_sz =
           align256_exl3(p * dims * 2u) +
           align256_exl3(p * dims * 2u) +
           align256_exl3(p * width * 2u) +
           align256_exl3(max_items * 3u * 4u) +
           256u +
           align256_exl3(p * 4u);
    return std::max(grouped_sz, prompt_sz);
}

size_t exl3_moe_scratch_bytes(uint32_t max_rows, uint32_t slots, uint32_t experts,
                              uint32_t dims, uint32_t width) {
    const size_t a = exl3_scratch_for_rows(max_rows, slots, experts, dims, width);
    const size_t b = exl3_scratch_for_rows(std::min<uint32_t>(max_rows, 32u), slots, experts, dims, width);
    return std::max(a, b);
}

void init_exl3_kernel_attrs() {
    cudaFuncSetAttribute(tf_exl3::tf_exl3_group, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
}

void launch_exl3_moe_slots(const Exl3LayerPod& l, uint64_t x_bf16, uint32_t x_stride,
                           uint64_t flat_picks_i32, uint32_t rows, uint32_t slots,
                           uint64_t scratch_base, uint64_t y_out_f32, Stream s) {
    const uint32_t d = l.dims;
    const uint32_t w = l.width;
    const size_t p = static_cast<size_t>(rows) * slots;

    // Fast transposed prompt path for prefill chunks (rows >= 32, mcg 2/3/4-bit experts).
    constexpr uint32_t kPromptBuiltMask = (1u << 4) | (1u << 6) | (1u << 8);
    const bool prompt_ok = (rows >= 32u) && (l.experts <= 512u) &&
                           (d % 256u == 0u) && (w % 128u == 0u) &&
                           (l.gu_k2_mask != 0u) && ((l.gu_k2_mask & ~kPromptBuiltMask) == 0u) &&
                           (l.down_k2_mask != 0u) && ((l.down_k2_mask & ~kPromptBuiltMask) == 0u);
    if (prompt_ok) {
        const size_t max_items = std::min<size_t>(static_cast<size_t>(l.experts) + (p + 63u) / 64u, p);
        uint64_t at = scratch_base;
        auto take = [&](size_t bytes) {
            uint64_t r = at;
            at += align256_exl3(bytes);
            return r;
        };
        const uint64_t xg = take(l.shared_input ? (static_cast<size_t>(rows) * d * 2u) : (p * d * 2u));
        const uint64_t xu = l.shared_input ? xg : take(p * d * 2u);
        const uint64_t xd = take(p * w * 2u);
        const uint64_t items = take(max_items * 3u * 4u);
        const uint64_t counts = take(4u);
        const uint64_t members = take(p * 4u);

        bf_exl3_build_items<<<dim3(1), dim3(512), 0, s>>>(
            reinterpret_cast<const int*>(flat_picks_i32), static_cast<int>(p),
            static_cast<int>(l.experts), 64, reinterpret_cast<int*>(items),
            reinterpret_cast<int*>(counts), reinterpret_cast<int*>(members));

        if (l.shared_input) {
            tf_exl3_prompt_rotate<<<dim3(rows, d / 128u, 1u), dim3(32), 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), static_cast<int>(x_stride),
                reinterpret_cast<const half*>(l.suh_g), reinterpret_cast<half*>(xg),
                static_cast<int>(d));
        } else {
            tf_exl3::RotInArgs ra{};
            ra.x = reinterpret_cast<const void*>(x_bf16);
            ra.x_stride = static_cast<int>(x_stride);
            ra.x_dtype = 1;
            ra.pick = reinterpret_cast<const int*>(flat_picks_i32);
            ra.suh0 = reinterpret_cast<const half*>(l.suh_g);
            ra.suh1 = reinterpret_cast<const half*>(l.suh_u);
            ra.out0 = reinterpret_cast<half*>(xg);
            ra.out1 = reinterpret_cast<half*>(xu);
            ra.k = static_cast<int>(d);
            ra.slots = static_cast<int>(slots);
            ra.experts = static_cast<int>(l.experts);
            tf_exl3::tf_exl3_experts_rot_in<<<dim3(static_cast<uint32_t>(p), d / 128u, 2u), dim3(32), 0, s>>>(ra);
        }

        const int xdiv = l.shared_input ? static_cast<int>(slots) : 1;
        const dim3 gu_grid(w / 128u, static_cast<uint32_t>(max_items), 1u);
        if (l.gu_k2_mask == (1u << 8)) {
            tf_exl3_prompt_gu<<<gu_grid, dim3(256), 0, s>>>(
                reinterpret_cast<const half*>(xg), reinterpret_cast<const half*>(xu),
                reinterpret_cast<const uint64_t*>(l.gate_ptrs), reinterpret_cast<const uint64_t*>(l.up_ptrs),
                reinterpret_cast<const int*>(items), reinterpret_cast<const int*>(counts),
                reinterpret_cast<const int*>(members), reinterpret_cast<const half*>(l.svh_g),
                reinterpret_cast<const half*>(l.svh_u), reinterpret_cast<const half*>(l.suh_d),
                reinterpret_cast<half*>(xd), static_cast<int>(d), static_cast<int>(w), xdiv,
                l.limit, 0, -1);
        } else if (l.gu_k2_mask == (1u << 6)) {
            tf_exl3_prompt_gu_k6<<<gu_grid, dim3(256), 0, s>>>(
                reinterpret_cast<const half*>(xg), reinterpret_cast<const half*>(xu),
                reinterpret_cast<const uint64_t*>(l.gate_ptrs), reinterpret_cast<const uint64_t*>(l.up_ptrs),
                reinterpret_cast<const int*>(items), reinterpret_cast<const int*>(counts),
                reinterpret_cast<const int*>(members), reinterpret_cast<const half*>(l.svh_g),
                reinterpret_cast<const half*>(l.svh_u), reinterpret_cast<const half*>(l.suh_d),
                reinterpret_cast<half*>(xd), static_cast<int>(d), static_cast<int>(w), xdiv,
                l.limit, 0, -1);
        } else {
            if (l.gu_k2_mask & (1u << 4)) {
                tf_exl3_prompt_gu_m4<<<gu_grid, dim3(256), 0, s>>>(
                    reinterpret_cast<const half*>(xg), reinterpret_cast<const half*>(xu),
                    reinterpret_cast<const uint64_t*>(l.gate_ptrs), reinterpret_cast<const uint64_t*>(l.up_ptrs),
                    reinterpret_cast<const int*>(items), reinterpret_cast<const int*>(counts),
                    reinterpret_cast<const int*>(members), reinterpret_cast<const half*>(l.svh_g),
                    reinterpret_cast<const half*>(l.svh_u), reinterpret_cast<const half*>(l.suh_d),
                    reinterpret_cast<half*>(xd), static_cast<int>(d), static_cast<int>(w), xdiv,
                    l.limit, 0, -1, reinterpret_cast<const int*>(l.gate_k2));
            }
            if (l.gu_k2_mask & (1u << 6)) {
                tf_exl3_prompt_gu_m6<<<gu_grid, dim3(256), 0, s>>>(
                    reinterpret_cast<const half*>(xg), reinterpret_cast<const half*>(xu),
                    reinterpret_cast<const uint64_t*>(l.gate_ptrs), reinterpret_cast<const uint64_t*>(l.up_ptrs),
                    reinterpret_cast<const int*>(items), reinterpret_cast<const int*>(counts),
                    reinterpret_cast<const int*>(members), reinterpret_cast<const half*>(l.svh_g),
                    reinterpret_cast<const half*>(l.svh_u), reinterpret_cast<const half*>(l.suh_d),
                    reinterpret_cast<half*>(xd), static_cast<int>(d), static_cast<int>(w), xdiv,
                    l.limit, 0, -1, reinterpret_cast<const int*>(l.gate_k2));
            }
            if (l.gu_k2_mask & (1u << 8)) {
                tf_exl3_prompt_gu_m8<<<gu_grid, dim3(256), 0, s>>>(
                    reinterpret_cast<const half*>(xg), reinterpret_cast<const half*>(xu),
                    reinterpret_cast<const uint64_t*>(l.gate_ptrs), reinterpret_cast<const uint64_t*>(l.up_ptrs),
                    reinterpret_cast<const int*>(items), reinterpret_cast<const int*>(counts),
                    reinterpret_cast<const int*>(members), reinterpret_cast<const half*>(l.svh_g),
                    reinterpret_cast<const half*>(l.svh_u), reinterpret_cast<const half*>(l.suh_d),
                    reinterpret_cast<half*>(xd), static_cast<int>(d), static_cast<int>(w), xdiv,
                    l.limit, 0, -1, reinterpret_cast<const int*>(l.gate_k2));
            }
        }

        const dim3 dn_grid(d / 256u, static_cast<uint32_t>(max_items), 1u);
        if (l.down_k2_mask == (1u << 8)) {
            tf_exl3_prompt_down<<<dn_grid, dim3(256), 0, s>>>(
                reinterpret_cast<const half*>(xd), reinterpret_cast<const uint64_t*>(l.down_ptrs),
                reinterpret_cast<const int*>(items), reinterpret_cast<const int*>(counts),
                reinterpret_cast<const int*>(members), reinterpret_cast<const half*>(l.svh_d),
                reinterpret_cast<float*>(y_out_f32), static_cast<int>(w), static_cast<int>(d), -1);
        } else if (l.down_k2_mask == (1u << 6)) {
            tf_exl3_prompt_down_k6<<<dn_grid, dim3(256), 0, s>>>(
                reinterpret_cast<const half*>(xd), reinterpret_cast<const uint64_t*>(l.down_ptrs),
                reinterpret_cast<const int*>(items), reinterpret_cast<const int*>(counts),
                reinterpret_cast<const int*>(members), reinterpret_cast<const half*>(l.svh_d),
                reinterpret_cast<float*>(y_out_f32), static_cast<int>(w), static_cast<int>(d), -1);
        } else {
            if (l.down_k2_mask & (1u << 4)) {
                tf_exl3_prompt_down_m4<<<dn_grid, dim3(256), 0, s>>>(
                    reinterpret_cast<const half*>(xd), reinterpret_cast<const uint64_t*>(l.down_ptrs),
                    reinterpret_cast<const int*>(items), reinterpret_cast<const int*>(counts),
                    reinterpret_cast<const int*>(members), reinterpret_cast<const half*>(l.svh_d),
                    reinterpret_cast<float*>(y_out_f32), static_cast<int>(w), static_cast<int>(d), -1,
                    reinterpret_cast<const int*>(l.down_k2));
            }
            if (l.down_k2_mask & (1u << 6)) {
                tf_exl3_prompt_down_m6<<<dn_grid, dim3(256), 0, s>>>(
                    reinterpret_cast<const half*>(xd), reinterpret_cast<const uint64_t*>(l.down_ptrs),
                    reinterpret_cast<const int*>(items), reinterpret_cast<const int*>(counts),
                    reinterpret_cast<const int*>(members), reinterpret_cast<const half*>(l.svh_d),
                    reinterpret_cast<float*>(y_out_f32), static_cast<int>(w), static_cast<int>(d), -1,
                    reinterpret_cast<const int*>(l.down_k2));
            }
            if (l.down_k2_mask & (1u << 8)) {
                tf_exl3_prompt_down_m8<<<dn_grid, dim3(256), 0, s>>>(
                    reinterpret_cast<const half*>(xd), reinterpret_cast<const uint64_t*>(l.down_ptrs),
                    reinterpret_cast<const int*>(items), reinterpret_cast<const int*>(counts),
                    reinterpret_cast<const int*>(members), reinterpret_cast<const half*>(l.svh_d),
                    reinterpret_cast<float*>(y_out_f32), static_cast<int>(w), static_cast<int>(d), -1,
                    reinterpret_cast<const int*>(l.down_k2));
            }
        }
        return;
    }

    const uint32_t g_sk = exl3_plan_sk(d, w, true, rows);
    const uint32_t d_sk = exl3_plan_sk(w, d, false, rows);
    const size_t maxu = std::min<size_t>(p, l.experts);
    const uint32_t mt = (rows + 15u) / 16u;

    uint64_t at = scratch_base;
    auto take = [&](size_t bytes) {
        uint64_t r = at;
        at += align256_exl3(bytes);
        return r;
    };
    const uint64_t xg = take(p * d * 2u);
    const uint64_t xu = take(p * d * 2u);
    const uint64_t xd = take(p * w * 2u);
    const uint64_t z = take(std::max<size_t>(2u * g_sk * w, d_sk * d) * p * 4u);
    const uint64_t uids = take(maxu * 4u);
    const uint64_t ucount = take(4u);
    const uint64_t members = take(maxu * rows * 4u);

    tf_exl3::GroupArgs ga{};
    ga.pick = reinterpret_cast<const int*>(flat_picks_i32);
    ga.uids = reinterpret_cast<int*>(uids);
    ga.ucount = reinterpret_cast<int*>(ucount);
    ga.members = reinterpret_cast<int*>(members);
    ga.rows = static_cast<int>(rows);
    ga.slots = static_cast<int>(slots);
    ga.experts = static_cast<int>(l.experts);
    ga.maxm = static_cast<int>(rows);
    tf_exl3::tf_exl3_group<<<dim3(1), dim3(1024), static_cast<size_t>(p * 4u), s>>>(ga);

    tf_exl3::RotInArgs ra{};
    ra.x = reinterpret_cast<const void*>(x_bf16);
    ra.x_stride = static_cast<int>(x_stride);
    ra.x_dtype = 1;  // BF16
    ra.pick = reinterpret_cast<const int*>(flat_picks_i32);
    ra.suh0 = reinterpret_cast<const half*>(l.suh_g);
    ra.suh1 = reinterpret_cast<const half*>(l.suh_u);
    ra.out0 = reinterpret_cast<half*>(xg);
    ra.out1 = reinterpret_cast<half*>(xu);
    ra.k = static_cast<int>(d);
    ra.slots = static_cast<int>(slots);
    ra.experts = static_cast<int>(l.experts);
    tf_exl3::tf_exl3_experts_rot_in<<<dim3(static_cast<uint32_t>(p), d / 128u, 2u), dim3(32), 0, s>>>(ra);

    tf_exl3::GroupedArgs g_args{};
    g_args.x0 = reinterpret_cast<const half*>(xg);
    g_args.x1 = reinterpret_cast<const half*>(xu);
    g_args.tp0 = reinterpret_cast<const long long*>(l.gate_ptrs);
    g_args.tp1 = reinterpret_cast<const long long*>(l.up_ptrs);
    g_args.k2_0 = reinterpret_cast<const int*>(l.gate_k2);
    g_args.k2_1 = reinterpret_cast<const int*>(l.up_k2);
    g_args.uids = reinterpret_cast<const int*>(uids);
    g_args.ucount = reinterpret_cast<const int*>(ucount);
    g_args.members = reinterpret_cast<const int*>(members);
    g_args.z = reinterpret_cast<float*>(z);
    g_args.k = static_cast<int>(d);
    g_args.n = static_cast<int>(w);
    g_args.p = static_cast<int>(p);
    g_args.sk = static_cast<int>(g_sk);
    g_args.maxm = static_cast<int>(rows);
    g_args.slots = static_cast<int>(slots);
    g_args.nexp_max = static_cast<int>(maxu);
    g_args.mats = 2;
    g_args.ns = 0;
    g_args.standard = 0;
    g_args.skip = -1;
    tf_exl3_grouped_1<<<dim3(static_cast<uint32_t>(maxu), w / 128u, 2u * g_sk * mt), dim3(128), 0, s>>>(g_args);

    tf_exl3::GateUpArgs ea{};
    ea.z = reinterpret_cast<const float*>(z);
    ea.pick = reinterpret_cast<const int*>(flat_picks_i32);
    ea.svh_g = reinterpret_cast<const half*>(l.svh_g);
    ea.svh_u = reinterpret_cast<const half*>(l.svh_u);
    ea.suh_d = reinterpret_cast<const half*>(l.suh_d);
    ea.xd = reinterpret_cast<half*>(xd);
    ea.p = static_cast<int>(p);
    ea.n = static_cast<int>(w);
    ea.sk = static_cast<int>(g_sk);
    ea.experts = static_cast<int>(l.experts);
    ea.limit = l.limit;
    ea.act_mode = 0;  // GLM BF16 roundings
    tf_exl3::tf_exl3_gateup_epilogue<<<dim3(static_cast<uint32_t>(p), w / 128u), dim3(32), 0, s>>>(ea);

    tf_exl3::GroupedArgs d_args{};
    d_args.x0 = reinterpret_cast<const half*>(xd);
    d_args.x1 = reinterpret_cast<const half*>(xd);
    d_args.tp0 = reinterpret_cast<const long long*>(l.down_ptrs);
    d_args.tp1 = reinterpret_cast<const long long*>(l.down_ptrs);
    d_args.k2_0 = reinterpret_cast<const int*>(l.down_k2);
    d_args.k2_1 = reinterpret_cast<const int*>(l.down_k2);
    d_args.uids = reinterpret_cast<const int*>(uids);
    d_args.ucount = reinterpret_cast<const int*>(ucount);
    d_args.members = reinterpret_cast<const int*>(members);
    d_args.z = reinterpret_cast<float*>(z);
    d_args.k = static_cast<int>(w);
    d_args.n = static_cast<int>(d);
    d_args.p = static_cast<int>(p);
    d_args.sk = static_cast<int>(d_sk);
    d_args.maxm = static_cast<int>(rows);
    d_args.slots = static_cast<int>(slots);
    d_args.nexp_max = static_cast<int>(maxu);
    d_args.mats = 1;
    d_args.ns = 0;
    d_args.standard = 0;
    d_args.skip = -1;
    tf_exl3_grouped_1<<<dim3(static_cast<uint32_t>(maxu), d / 128u, d_sk * mt), dim3(128), 0, s>>>(d_args);

    tf_exl3::DownArgs ca{};
    ca.z = reinterpret_cast<const float*>(z);
    ca.pick = reinterpret_cast<const int*>(flat_picks_i32);
    ca.svh_d = reinterpret_cast<const half*>(l.svh_d);
    ca.y = reinterpret_cast<float*>(y_out_f32);
    ca.wts = nullptr;  // per-slot FP32 outputs, combined with shared expert via launch_combine_tail
    ca.out = nullptr;
    ca.p = static_cast<int>(p);
    ca.d = static_cast<int>(d);
    ca.sk = static_cast<int>(d_sk);
    ca.experts = static_cast<int>(l.experts);
    ca.slots = static_cast<int>(slots);
    tf_exl3::tf_exl3_down_combine<<<dim3(rows, d / 128u), dim3(32u * slots), 0, s>>>(ca);
}

}  // namespace bf::glm5
