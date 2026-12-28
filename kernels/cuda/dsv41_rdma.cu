// Device half of Blackfold's one-hop RoCEv2 RDMA AllGather ring (GB10 coherent memory + SM120/121 PDL).
// CUDA Graph capturable: stages local FP32 partial into a registered host ring slot, rings doorbell
// for the P-core libibverbs proxy thread, copies own slice early during RDMA flight, then waits for
// peer arrival flags and streams peer data out with unrolled __ldcv loads.
#include "blackfold/dsv41_rdma.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace bf::dsv41 {
namespace {

constexpr int kStageThreads = 512;
constexpr int kCollectThreads = 256;

__device__ __forceinline__ uint2 pack_f4_to_bf16x4(float4 v) {
  const __nv_bfloat162_raw a = __nv_bfloat162_raw(__floats2bfloat162_rn(v.x, v.y));
  const __nv_bfloat162_raw b = __nv_bfloat162_raw(__floats2bfloat162_rn(v.z, v.w));
  return make_uint2(static_cast<uint32_t>(a.x) | (static_cast<uint32_t>(a.y) << 16),
                    static_cast<uint32_t>(b.x) | (static_cast<uint32_t>(b.y) << 16));
}

__device__ __forceinline__ float4 unpack_bf16x4_to_f4(uint2 u) {
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                     __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}

// 1x32 block-scaled FP8 E4M3 + UE8M0 wire helpers (requires (shard_n4 % 8) == 0).
// Wire layout per (slot, peer):
//   [0 .. shard_n4 * 4)                      : packed E4M3 bytes (uint32_t per float4, 16B aligned)
//   [shard_n4 * 4 .. shard_n4 * 4 + n_blocks): UE8M0 scale bytes (uint8_t per 32-elem block)
__device__ __forceinline__ uint64_t fp8_wire_bytes(int shard_n4) {
  const uint64_t raw =
      static_cast<uint64_t>(shard_n4) * 4ull + static_cast<uint64_t>(shard_n4 >> 3);
  return (raw + 15ull) & ~15ull;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t sc) {
  return __uint_as_float(static_cast<uint32_t>(sc) << 23);
}

__device__ __forceinline__ uint32_t pack_f4_to_fp8x4(float4 v, float inv_sc) {
  const uint16_t lo = static_cast<uint16_t>(
      __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv_sc, v.y * inv_sc), __NV_SATFINITE,
                               __NV_E4M3));
  const uint16_t hi = static_cast<uint16_t>(
      __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv_sc, v.w * inv_sc), __NV_SATFINITE,
                               __NV_E4M3));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float4 unpack_fp8x4_to_f4(uint32_t word, float sc) {
  const float2 lo = __half22float2(__half2(
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word & 0xFFFFu), __NV_E4M3)));
  const float2 hi = __half22float2(__half2(
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word >> 16), __NV_E4M3)));
  return make_float4(lo.x * sc, lo.y * sc, hi.x * sc, hi.y * sc);
}

// 8 consecutive threads cooperate on one 32-element block (blk = i >> 3, t = threadIdx.x & 7).
// Caller MUST ensure (shard_n4 % 8) == 0 and loop stride is a multiple of 8 so all 8 lanes enter
// and exit together.
__device__ __forceinline__ void pack_and_store_fp8_block(float4 v, int i, uint32_t* out_q8,
                                                         uint8_t* out_s8) {
  const int t = threadIdx.x & 7;
  const int blk = i >> 3;
  const unsigned sub_mask = 0xFFu << (threadIdx.x & 24);
  float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  am = fmaxf(am, __shfl_xor_sync(sub_mask, am, 1, 8));
  am = fmaxf(am, __shfl_xor_sync(sub_mask, am, 2, 8));
  am = fmaxf(am, __shfl_xor_sync(sub_mask, am, 4, 8));
  uint8_t sc_u8;
  float inv_sc;
  if (am == 0.0f) {
    sc_u8 = 127u;
    inv_sc = 0.0f;
  } else {
    const uint32_t bits = __float_as_uint(am * (1.0f / 448.0f));
    const int exp = max(1, min(254, static_cast<int>((bits + 0x007FFFFFu) >> 23)));
    sc_u8 = static_cast<uint8_t>(exp);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
  }
  out_q8[blk * 8 + t] = pack_f4_to_fp8x4(v, inv_sc);
  if (t == 0) {
    out_s8[blk] = sc_u8;
  }
}

__device__ __forceinline__ float4 load_and_unpack_fp8_f4(const uint32_t* in_q8,
                                                         const uint8_t* in_s8, int i) {
  const int t = threadIdx.x & 7;
  const int blk = i >> 3;
  const unsigned sub_mask = 0xFFu << (threadIdx.x & 24);
  const uint32_t word = __ldcv(in_q8 + i);
  uint32_t sc_u32 = (t == 0) ? static_cast<uint32_t>(__ldcv(in_s8 + blk)) : 0u;
  sc_u32 = __shfl_sync(sub_mask, sc_u32, 0, 8);
  return unpack_fp8x4_to_f4(word, ue8m0_to_f32(static_cast<uint8_t>(sc_u32)));
}

__device__ __forceinline__ uint64_t load_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void store_sys(uint64_t* p, uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void store_relaxed_sys(uint64_t* p, uint64_t v) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t now_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void rdma_spin_pause(uint32_t iter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  if (iter > 4u) {
    __nanosleep(64u);
  }
#else
  (void)iter;
#endif
}

__device__ __forceinline__ void pdl_enter(int pdl) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#else
  (void)pdl;
#endif
}

__global__ void __launch_bounds__(kStageThreads)
    dsv41_rdma_stage_kernel(const float4* __restrict__ src, int n4, char* send_ring,
                            uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent,
                            uint64_t* seq, int rank, int world, int slots, uint64_t max_bytes,
                            uint64_t* probe, const uint64_t* abort_word, uint32_t* staged,
                            int fence_mode, float4* __restrict__ own_dst, int own_row4,
                            long long own_stride4, int pdl, int wire_mode) {
  __shared__ uint64_t s_seq;
  __shared__ int s_last;
  pdl_enter(pdl);
  const uint64_t t0 = now_ns();
  const uint64_t wire_bytes =
      (wire_mode == 2)
          ? (((static_cast<uint64_t>(n4) * 4ull + static_cast<uint64_t>(n4 >> 3)) + 15ull) &
             ~15ull)
          : (static_cast<uint64_t>(n4) * (wire_mode == 1 ? 8ull : 16ull));
  if (threadIdx.x == 0) {
    const uint64_t q = *seq + 1;
    const int slot = static_cast<int>(q % slots);
    if (q > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i) {
        if ((i & 255u) == 0 && load_sys(abort_word)) break;
        rdma_spin_pause(i);
      }
    }
    s_seq = q;
    if (fence_mode && blockIdx.x == 0) {
      store_relaxed_sys(sizes + slot, wire_bytes);
    }
  }
  __syncthreads();
  const uint64_t q = s_seq;
  const int slot = static_cast<int>(q % slots);
  char* slot_dst = send_ring + (static_cast<size_t>(slot) * world + rank) * max_bytes;
  if (wire_mode == 2) {
    auto* out_q8 = reinterpret_cast<uint32_t*>(slot_dst);
    auto* out_s8 = reinterpret_cast<uint8_t*>(slot_dst + static_cast<size_t>(n4) * 4ull);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
      pack_and_store_fp8_block(src[i], i, out_q8, out_s8);
    }
  } else if (wire_mode == 1) {
    auto* dst = reinterpret_cast<uint2*>(slot_dst);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
      dst[i] = pack_f4_to_bf16x4(src[i]);
    }
  } else {
    auto* dst = reinterpret_cast<float4*>(slot_dst);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
      dst[i] = src[i];
    }
  }
  if (fence_mode) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  } else {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_last) {
    __threadfence_system();
    *staged = 0;
    *seq = q;
    if (fence_mode) {
      store_relaxed_sys(doorbell, q);
    } else {
      store_sys(sizes + slot, wire_bytes);
      store_sys(doorbell, q);
    }
    if (probe) {
      probe[0] += now_ns() - t0;
      probe[4] = now_ns();
    }
  }
  if (own_dst) {
    if (s_last) __syncthreads();
    if (own_stride4 == own_row4) {
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        own_dst[i] = src[i];
      }
    } else {
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const int r = i / own_row4;
        own_dst[static_cast<size_t>(r) * own_stride4 + (i - r * own_row4)] = src[i];
      }
    }
  }
}

__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_collect_kernel(const float4* __restrict__ own, float4* __restrict__ dst, int n4,
                              long long dst_stride4, const char* recv_ring, const uint64_t* flags,
                              const uint64_t* seq, int rank, int world, int slots,
                              uint64_t max_bytes, uint64_t* probe, const uint64_t* abort_word,
                              int skip_own, int unroll, int pdl) {
  pdl_enter(pdl);
  const uint64_t q = *seq;
  const int slot = static_cast<int>(q % slots);
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot) * world + threadIdx.x) < q;
         ++i) {
      if ((i & 255u) == 0 && load_sys(abort_word)) break;
      rdma_spin_pause(i);
    }
  }
  __syncthreads();
  const uint64_t t2 = now_ns();
  const size_t p_stride = (dst_stride4 > 0) ? static_cast<size_t>(dst_stride4) : static_cast<size_t>(n4);
  for (int p = 0; p < world; ++p) {
    float4* out = dst + static_cast<size_t>(p) * p_stride;
    if (p == rank) {
      if (skip_own) continue;
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        out[i] = own[i];
      }
    } else {
      const auto* in = reinterpret_cast<const float4*>(
          recv_ring + (static_cast<size_t>(slot) * world + p) * max_bytes);
      if (unroll) {
        const int stride = gridDim.x * blockDim.x;
        for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < n4; b += 4 * stride) {
          float4 v[4];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            if (b + u * stride < n4) v[u] = __ldcv(in + b + u * stride);
          }
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            if (b + u * stride < n4) out[b + u * stride] = v[u];
          }
        }
      } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
          out[i] = __ldcv(in + i);
        }
      }
    }
  }
  if (probe && blockIdx.x == 0) {
    __syncthreads();
    if (threadIdx.x == 0) {
      probe[1] += t2 - probe[4];
      probe[2] += now_ns() - t2;
      probe[3] += 1;
    }
  }
}

__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_collect_sum_kernel(const float4* __restrict__ own, float4* __restrict__ dst, int n4,
                                  const char* recv_ring, const uint64_t* flags, const uint64_t* seq,
                                  int rank, int world, int slots, uint64_t max_bytes,
                                  uint64_t* probe, const uint64_t* abort_word, int pdl,
                                  int wire_mode) {
  pdl_enter(pdl);
  const uint64_t q = *seq;
  const int slot = static_cast<int>(q % slots);
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot) * world + threadIdx.x) < q;
         ++i) {
      if ((i & 255u) == 0 && load_sys(abort_word)) break;
      rdma_spin_pause(i);
    }
  }
  __syncthreads();
  const uint64_t t2 = now_ns();
  const int stride = gridDim.x * blockDim.x;
  if (wire_mode == 2) {
    const size_t s8_off = static_cast<size_t>(n4) * 4ull;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
      float4 acc = own[i];
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        const char* base = recv_ring + (static_cast<size_t>(slot) * world + p) * max_bytes;
        const float4 v = load_and_unpack_fp8_f4(
            reinterpret_cast<const uint32_t*>(base),
            reinterpret_cast<const uint8_t*>(base + s8_off), i);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
      }
      dst[i] = acc;
    }
  } else if (wire_mode == 1) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
      float4 acc = own[i];
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        const auto* in = reinterpret_cast<const uint2*>(
            recv_ring + (static_cast<size_t>(slot) * world + p) * max_bytes);
        const float4 v = unpack_bf16x4_to_f4(__ldcv(in + i));
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
      }
      dst[i] = acc;
    }
  } else {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
      float4 acc = own[i];
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        const auto* in = reinterpret_cast<const float4*>(
            recv_ring + (static_cast<size_t>(slot) * world + p) * max_bytes);
        const float4 v = __ldcv(in + i);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
      }
      dst[i] = acc;
    }
  }
  if (probe && blockIdx.x == 0) {
    __syncthreads();
    if (threadIdx.x == 0) {
      probe[1] += t2 - probe[4];
      probe[2] += now_ns() - t2;
      probe[3] += 1;
    }
  }
}

// Phase 1 of 2-phase RS+AG: pack each peer p's shard (src + p * shard_n4) as BF16 into
// send_ring[(slot * world + p) * max_bytes], set kRdmaScatterFlag in sizes[slot], ring doorbell.
// When IoBf16 == true, src is BF16 (uint2 = 4 BF16s = 8B) instead of FP32 (float4 = 16B).
template <bool IoBf16>
__global__ void __launch_bounds__(kStageThreads)
    dsv41_rdma_rs_stage_bf16_kernel(
        const std::conditional_t<IoBf16, uint2, float4>* __restrict__ src, int shard_n4,
        char* send_ring, uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent, uint64_t* seq,
        int rank, int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
        uint32_t* staged, int fence_mode, int pdl) {
  using IoT = std::conditional_t<IoBf16, uint2, float4>;
  __shared__ uint64_t s_seq;
  __shared__ int s_last;
  pdl_enter(pdl);
  const uint64_t wire_meta = kRdmaScatterFlag | (static_cast<uint64_t>(shard_n4) * 8ull);
  if (threadIdx.x == 0) {
    const uint64_t q = *seq + 1;
    const int slot = static_cast<int>(q % slots);
    if (q > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i) {
        if ((i & 255u) == 0 && load_sys(abort_word)) break;
        rdma_spin_pause(i);
      }
    }
    s_seq = q;
    if (fence_mode && blockIdx.x == 0) {
      store_relaxed_sys(sizes + slot, wire_meta);
    }
  }
  __syncthreads();
  const uint64_t q = s_seq;
  const int slot = static_cast<int>(q % slots);
  const int stride = gridDim.x * blockDim.x;
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    const IoT* s_in = src + static_cast<size_t>(p) * shard_n4;
    auto* s_out = reinterpret_cast<uint2*>(
        send_ring + (static_cast<size_t>(slot) * world + p) * max_bytes);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
      if constexpr (IoBf16) {
        s_out[i] = s_in[i];
      } else {
        s_out[i] = pack_f4_to_bf16x4(s_in[i]);
      }
    }
  }
  if (fence_mode) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  } else {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_last) {
    __threadfence_system();
    *staged = 0;
    *seq = q;
    if (fence_mode) {
      store_relaxed_sys(doorbell, q);
    } else {
      store_sys(sizes + slot, wire_meta);
      store_sys(doorbell, q);
    }
  }
}

// Fused Phase 1 Collect-Reduce + Phase 2 AllGather Stage:
// Waits for RS arrival (q1 = *seq - rs_lag), reduces own shard + all peers' shards in FP32 ->
// writes dst[rank], simultaneously packs reduced shard as BF16 into send_ring[slot2, rank],
// rings doorbell (q2 = *seq + 1)!
template <bool IoBf16>
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_rs_collect_ag_stage_bf16_kernel(
        const std::conditional_t<IoBf16, uint2, float4>* __restrict__ src,
        std::conditional_t<IoBf16, uint2, float4>* __restrict__ dst, int shard_n4,
        const char* recv_ring, char* send_ring, const uint64_t* flags, uint64_t* sizes,
        uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank, int world, int slots,
        uint64_t max_bytes, const uint64_t* abort_word, uint32_t* staged, int fence_mode, int pdl,
        int rs_lag) {
  using IoT = std::conditional_t<IoBf16, uint2, float4>;
  __shared__ uint64_t s_q1;
  __shared__ uint64_t s_q2;
  __shared__ int s_last;
  pdl_enter(pdl);
  if (threadIdx.x == 0) {
    const uint64_t cur_seq = *seq;
    const uint64_t q1 = cur_seq - static_cast<uint64_t>(rs_lag);
    const uint64_t q2 = cur_seq + 1;
    const int slot2 = static_cast<int>(q2 % slots);
    if (q2 > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot2) + slots < q2; ++i) {
        if ((i & 255u) == 0 && load_sys(abort_word)) break;
        rdma_spin_pause(i);
      }
    }
    s_q1 = q1;
    s_q2 = q2;
    if (fence_mode && blockIdx.x == 0) {
      store_relaxed_sys(sizes + slot2, static_cast<uint64_t>(shard_n4) * 8ull);
    }
  }
  __syncthreads();
  const uint64_t q1 = s_q1;
  const uint64_t q2 = s_q2;
  const int slot1 = static_cast<int>(q1 % slots);
  const int slot2 = static_cast<int>(q2 % slots);
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot1) * world + threadIdx.x) < q1;
         ++i) {
      if ((i & 255u) == 0 && load_sys(abort_word)) break;
      rdma_spin_pause(i);
    }
  }
  __syncthreads();

  const IoT* own_in = src + static_cast<size_t>(rank) * shard_n4;
  IoT* own_out = dst + static_cast<size_t>(rank) * shard_n4;
  auto* ag_send = reinterpret_cast<uint2*>(
      send_ring + (static_cast<size_t>(slot2) * world + rank) * max_bytes);
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
    float4 acc;
    if constexpr (IoBf16) {
      acc = unpack_bf16x4_to_f4(own_in[i]);
    } else {
      acc = own_in[i];
    }
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      const auto* in = reinterpret_cast<const uint2*>(
          recv_ring + (static_cast<size_t>(slot1) * world + p) * max_bytes);
      const float4 v = unpack_bf16x4_to_f4(__ldcv(in + i));
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    const uint2 packed = pack_f4_to_bf16x4(acc);
    if constexpr (IoBf16) {
      own_out[i] = packed;
    } else {
      own_out[i] = acc;
    }
    ag_send[i] = packed;
  }

  if (fence_mode) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  } else {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_last) {
    __threadfence_system();
    *staged = 0;
    *seq = q2;
    if (fence_mode) {
      store_relaxed_sys(doorbell, q2);
    } else {
      store_sys(sizes + slot2, static_cast<uint64_t>(shard_n4) * 8ull);
      store_sys(doorbell, q2);
    }
  }
}

// Phase 2 Collect: unpack peers' reduced shards (BF16) -> dst[p * peer_stride_n4] (FP32 or BF16).
template <bool IoBf16>
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_ag_collect_bf16_kernel(
        std::conditional_t<IoBf16, uint2, float4>* __restrict__ dst, int shard_n4,
        size_t peer_stride_n4, const char* recv_ring, const uint64_t* flags, const uint64_t* seq,
        int rank, int world, int slots, uint64_t max_bytes, const uint64_t* abort_word, int pdl,
        int ag_lag) {
  using IoT = std::conditional_t<IoBf16, uint2, float4>;
  pdl_enter(pdl);
  const uint64_t q2 = *seq - static_cast<uint64_t>(ag_lag);
  const int slot2 = static_cast<int>(q2 % slots);
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot2) * world + threadIdx.x) < q2;
         ++i) {
      if ((i & 255u) == 0 && load_sys(abort_word)) break;
      rdma_spin_pause(i);
    }
  }
  __syncthreads();
  const int stride = gridDim.x * blockDim.x;
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    const auto* in = reinterpret_cast<const uint2*>(
        recv_ring + (static_cast<size_t>(slot2) * world + p) * max_bytes);
    IoT* out = dst + static_cast<size_t>(p) * peer_stride_n4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
      const uint2 raw = __ldcv(in + i);
      if constexpr (IoBf16) {
        out[i] = raw;
      } else {
        out[i] = unpack_bf16x4_to_f4(raw);
      }
    }
  }
}

// Phase 1 of 2-phase RS+AG (FP8 E4M3 1x32 block-scaled wire):
// Packs each peer p's shard (src + p * shard_n4) into send_ring[(slot * world + p) * max_bytes],
// sets kRdmaScatterFlag in sizes[slot], rings doorbell. Requires (shard_n4 % 8) == 0.
template <bool IoBf16>
__global__ void __launch_bounds__(kStageThreads)
    dsv41_rdma_rs_stage_fp8_kernel(
        const std::conditional_t<IoBf16, uint2, float4>* __restrict__ src, int shard_n4,
        size_t peer_stride_n4, char* send_ring, uint64_t* sizes, uint64_t* doorbell,
        const uint64_t* sent, uint64_t* seq, int rank, int world, int slots, uint64_t max_bytes,
        const uint64_t* abort_word, uint32_t* staged, int fence_mode, int pdl) {
  using IoT = std::conditional_t<IoBf16, uint2, float4>;
  __shared__ uint64_t s_seq;
  __shared__ int s_last;
  pdl_enter(pdl);
  const uint64_t wire_meta = kRdmaScatterFlag | fp8_wire_bytes(shard_n4);
  if (threadIdx.x == 0) {
    const uint64_t q = *seq + 1;
    const int slot = static_cast<int>(q % slots);
    if (q > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i) {
        if ((i & 255u) == 0 && load_sys(abort_word)) break;
        rdma_spin_pause(i);
      }
    }
    s_seq = q;
    if (fence_mode && blockIdx.x == 0) {
      store_relaxed_sys(sizes + slot, wire_meta);
    }
  }
  __syncthreads();
  const uint64_t q = s_seq;
  const int slot = static_cast<int>(q % slots);
  const int stride = gridDim.x * blockDim.x;
  const size_t scale_off = static_cast<size_t>(shard_n4) * 4ull;
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    const IoT* s_in = src + static_cast<size_t>(p) * peer_stride_n4;
    char* s_base = send_ring + (static_cast<size_t>(slot) * world + p) * max_bytes;
    auto* out_q8 = reinterpret_cast<uint32_t*>(s_base);
    auto* out_s8 = reinterpret_cast<uint8_t*>(s_base + scale_off);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
      float4 v;
      if constexpr (IoBf16) {
        v = unpack_bf16x4_to_f4(s_in[i]);
      } else {
        v = s_in[i];
      }
      pack_and_store_fp8_block(v, i, out_q8, out_s8);
    }
  }
  if (fence_mode) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  } else {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_last) {
    __threadfence_system();
    *staged = 0;
    *seq = q;
    if (fence_mode) {
      store_relaxed_sys(doorbell, q);
    } else {
      store_sys(sizes + slot, wire_meta);
      store_sys(doorbell, q);
    }
  }
}

// Fused Phase 1 Collect-Reduce + Phase 2 AllGather Stage (FP8 E4M3 1x32 block-scaled wire):
// Waits for RS arrival (q1 = *seq - rs_lag), unpacks + reduces own shard & peers' shards in FP32
// -> writes dst[rank], packs reduced shard as 1x32 FP8 into send_ring[slot2, rank], rings doorbell
// (q2 = *seq + 1). Requires (shard_n4 % 8) == 0.
template <bool IoBf16>
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_rs_collect_ag_stage_fp8_kernel(
        const std::conditional_t<IoBf16, uint2, float4>* __restrict__ src,
        std::conditional_t<IoBf16, uint2, float4>* __restrict__ dst, int shard_n4,
        const char* recv_ring, char* send_ring, const uint64_t* flags, uint64_t* sizes,
        uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank, int world, int slots,
        uint64_t max_bytes, const uint64_t* abort_word, uint32_t* staged, int fence_mode, int pdl,
        int rs_lag) {
  using IoT = std::conditional_t<IoBf16, uint2, float4>;
  __shared__ uint64_t s_q1;
  __shared__ uint64_t s_q2;
  __shared__ int s_last;
  pdl_enter(pdl);
  const uint64_t wire_bytes = fp8_wire_bytes(shard_n4);
  if (threadIdx.x == 0) {
    const uint64_t cur_seq = *seq;
    const uint64_t q1 = cur_seq - static_cast<uint64_t>(rs_lag);
    const uint64_t q2 = cur_seq + 1;
    const int slot2 = static_cast<int>(q2 % slots);
    if (q2 > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot2) + slots < q2; ++i) {
        if ((i & 255u) == 0 && load_sys(abort_word)) break;
        rdma_spin_pause(i);
      }
    }
    s_q1 = q1;
    s_q2 = q2;
    if (fence_mode && blockIdx.x == 0) {
      store_relaxed_sys(sizes + slot2, wire_bytes);
    }
  }
  __syncthreads();
  const uint64_t q1 = s_q1;
  const uint64_t q2 = s_q2;
  const int slot1 = static_cast<int>(q1 % slots);
  const int slot2 = static_cast<int>(q2 % slots);
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot1) * world + threadIdx.x) < q1;
         ++i) {
      if ((i & 255u) == 0 && load_sys(abort_word)) break;
      rdma_spin_pause(i);
    }
  }
  __syncthreads();

  const IoT* own_in = src + static_cast<size_t>(rank) * shard_n4;
  IoT* own_out = dst + static_cast<size_t>(rank) * shard_n4;
  const size_t scale_off = static_cast<size_t>(shard_n4) * 4ull;
  char* ag_base = send_ring + (static_cast<size_t>(slot2) * world + rank) * max_bytes;
  auto* ag_q8 = reinterpret_cast<uint32_t*>(ag_base);
  auto* ag_s8 = reinterpret_cast<uint8_t*>(ag_base + scale_off);
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
    float4 acc;
    if constexpr (IoBf16) {
      acc = unpack_bf16x4_to_f4(own_in[i]);
    } else {
      acc = own_in[i];
    }
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      const char* in_base = recv_ring + (static_cast<size_t>(slot1) * world + p) * max_bytes;
      const float4 v = load_and_unpack_fp8_f4(
          reinterpret_cast<const uint32_t*>(in_base),
          reinterpret_cast<const uint8_t*>(in_base + scale_off), i);
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    if constexpr (IoBf16) {
      own_out[i] = pack_f4_to_bf16x4(acc);
    } else {
      own_out[i] = acc;
    }
    pack_and_store_fp8_block(acc, i, ag_q8, ag_s8);
  }

  if (fence_mode) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  } else {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_last) {
    __threadfence_system();
    *staged = 0;
    *seq = q2;
    if (fence_mode) {
      store_relaxed_sys(doorbell, q2);
    } else {
      store_sys(sizes + slot2, wire_bytes);
      store_sys(doorbell, q2);
    }
  }
}

// Phase 2 Collect (FP8 E4M3 1x32 block-scaled wire):
// Unpacks peers' reduced shards -> dst[p * peer_stride_n4] (FP32 or BF16). Requires (shard_n4%8)==0.
template <bool IoBf16>
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_ag_collect_fp8_kernel(
        std::conditional_t<IoBf16, uint2, float4>* __restrict__ dst, int shard_n4,
        size_t peer_stride_n4, const char* recv_ring, const uint64_t* flags, const uint64_t* seq,
        int rank, int world, int slots, uint64_t max_bytes, const uint64_t* abort_word, int pdl,
        int ag_lag) {
  using IoT = std::conditional_t<IoBf16, uint2, float4>;
  pdl_enter(pdl);
  const uint64_t q2 = *seq - static_cast<uint64_t>(ag_lag);
  const int slot2 = static_cast<int>(q2 % slots);
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot2) * world + threadIdx.x) < q2;
         ++i) {
      if ((i & 255u) == 0 && load_sys(abort_word)) break;
      rdma_spin_pause(i);
    }
  }
  __syncthreads();
  const int stride = gridDim.x * blockDim.x;
  const size_t scale_off = static_cast<size_t>(shard_n4) * 4ull;
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    const char* in_base = recv_ring + (static_cast<size_t>(slot2) * world + p) * max_bytes;
    const auto* in_q8 = reinterpret_cast<const uint32_t*>(in_base);
    const auto* in_s8 = reinterpret_cast<const uint8_t*>(in_base + scale_off);
    IoT* out = dst + static_cast<size_t>(p) * peer_stride_n4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
      const float4 v = load_and_unpack_fp8_f4(in_q8, in_s8, i);
      if constexpr (IoBf16) {
        out[i] = pack_f4_to_bf16x4(v);
      } else {
        out[i] = v;
      }
    }
  }
}

// Standalone Reduce-Scatter Collect (FP8 1x32 wire) for Sequence-Parallel prefill:
// Reduces src[rank * peer_stride_n4 + i] + sum_{p != rank} recv[slot, p, i] -> dst_shard[i].
// Does NOT touch *seq, send_ring, or doorbell.
template <bool IoBf16>
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_rs_collect_fp8_kernel(
        const std::conditional_t<IoBf16, uint2, float4>* __restrict__ src,
        std::conditional_t<IoBf16, uint2, float4>* __restrict__ dst_shard, int shard_n4,
        size_t peer_stride_n4, const char* recv_ring, const uint64_t* flags, const uint64_t* seq,
        int rank, int world, int slots, uint64_t max_bytes, const uint64_t* abort_word, int pdl,
        int rs_lag) {
  using IoT = std::conditional_t<IoBf16, uint2, float4>;
  pdl_enter(pdl);
  const uint64_t q1 = *seq - static_cast<uint64_t>(rs_lag);
  const int slot1 = static_cast<int>(q1 % slots);
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot1) * world + threadIdx.x) < q1;
         ++i) {
      if ((i & 255u) == 0 && load_sys(abort_word)) break;
      rdma_spin_pause(i);
    }
  }
  __syncthreads();
  const IoT* own_in = src + static_cast<size_t>(rank) * peer_stride_n4;
  const size_t scale_off = static_cast<size_t>(shard_n4) * 4ull;
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
    float4 acc;
    if constexpr (IoBf16) {
      acc = unpack_bf16x4_to_f4(own_in[i]);
    } else {
      acc = own_in[i];
    }
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      const char* in_base = recv_ring + (static_cast<size_t>(slot1) * world + p) * max_bytes;
      const float4 v = load_and_unpack_fp8_f4(
          reinterpret_cast<const uint32_t*>(in_base),
          reinterpret_cast<const uint8_t*>(in_base + scale_off), i);
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    if constexpr (IoBf16) {
      dst_shard[i] = pack_f4_to_bf16x4(acc);
    } else {
      dst_shard[i] = acc;
    }
  }
}

// Standalone All-Gather Stage (FP8 1x32 wire or exact BF16 wire) for Sequence-Parallel prefill:
// Packs src_shard[0..shard_n4) into send_ring[slot, rank] (broadcasts to all peers, no scatter
// flag) and copies own_dst[i] = src_shard[i] when own_dst != nullptr && own_dst != src_shard.
template <bool IoBf16, bool Fp8Wire>
__global__ void __launch_bounds__(kStageThreads)
    dsv41_rdma_ag_stage_kernel(
        const std::conditional_t<IoBf16, uint2, float4>* __restrict__ src_shard,
        std::conditional_t<IoBf16, uint2, float4>* __restrict__ own_dst, int shard_n4,
        char* send_ring, uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent, uint64_t* seq,
        int rank, int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
        uint32_t* staged, int fence_mode, int pdl) {
  using IoT = std::conditional_t<IoBf16, uint2, float4>;
  __shared__ uint64_t s_seq;
  __shared__ int s_last;
  pdl_enter(pdl);
  const uint64_t wire_bytes =
      Fp8Wire ? fp8_wire_bytes(shard_n4) : (static_cast<uint64_t>(shard_n4) * 8ull);
  if (threadIdx.x == 0) {
    const uint64_t q = *seq + 1;
    const int slot = static_cast<int>(q % slots);
    if (q > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i) {
        if ((i & 255u) == 0 && load_sys(abort_word)) break;
        rdma_spin_pause(i);
      }
    }
    s_seq = q;
    if (fence_mode && blockIdx.x == 0) {
      store_relaxed_sys(sizes + slot, wire_bytes);
    }
  }
  __syncthreads();
  const uint64_t q = s_seq;
  const int slot = static_cast<int>(q % slots);
  const int stride = gridDim.x * blockDim.x;
  char* ag_base = send_ring + (static_cast<size_t>(slot) * world + rank) * max_bytes;
  const bool copy_own = (own_dst != nullptr) && (own_dst != src_shard);
  if constexpr (Fp8Wire) {
    const size_t scale_off = static_cast<size_t>(shard_n4) * 4ull;
    auto* ag_q8 = reinterpret_cast<uint32_t*>(ag_base);
    auto* ag_s8 = reinterpret_cast<uint8_t*>(ag_base + scale_off);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
      const IoT raw = src_shard[i];
      if (copy_own) own_dst[i] = raw;
      float4 v;
      if constexpr (IoBf16) {
        v = unpack_bf16x4_to_f4(raw);
      } else {
        v = raw;
      }
      pack_and_store_fp8_block(v, i, ag_q8, ag_s8);
    }
  } else {
    auto* ag_bf16 = reinterpret_cast<uint2*>(ag_base);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
      const IoT raw = src_shard[i];
      if (copy_own) own_dst[i] = raw;
      if constexpr (IoBf16) {
        ag_bf16[i] = raw;
      } else {
        ag_bf16[i] = pack_f4_to_bf16x4(raw);
      }
    }
  }
  if (fence_mode) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  } else {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      s_last = (atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_last) {
    __threadfence_system();
    *staged = 0;
    *seq = q;
    if (fence_mode) {
      store_relaxed_sys(doorbell, q);
    } else {
      store_sys(sizes + slot, wire_bytes);
      store_sys(doorbell, q);
    }
  }
}

}  // namespace

int launch_rdma_stage(const void* src, int n4, void* send_ring, uint64_t* sizes, uint64_t* doorbell,
                      const uint64_t* sent, uint64_t* seq, int rank, int world, int slots,
                      uint64_t max_bytes, uint64_t* probe, const uint64_t* abort_word,
                      uint32_t* staged, int fence_mode, void* own_dst, int own_row4,
                      int64_t own_stride4, int stage_blocks, bool pdl, Stream stream,
                      int wire_mode) {
  const int blocks = std::clamp((n4 + 1023) / 1024, 1, std::max(1, stage_blocks));
  int pdl_i = pdl ? 1 : 0;
  long long stride4_ll = static_cast<long long>(own_stride4);
  if (pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(blocks), 1, 1);
    cfg.blockDim = dim3(kStageThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaError_t ce = cudaLaunchKernelEx(
        &cfg, dsv41_rdma_stage_kernel, static_cast<const float4*>(src), n4,
        static_cast<char*>(send_ring), sizes, doorbell, sent, seq, rank, world, slots, max_bytes,
        probe, abort_word, staged, fence_mode, static_cast<float4*>(own_dst), own_row4, stride4_ll,
        pdl_i, wire_mode);
    return static_cast<int>(ce);
  }
  dsv41_rdma_stage_kernel<<<blocks, kStageThreads, 0, stream>>>(
      static_cast<const float4*>(src), n4, static_cast<char*>(send_ring), sizes, doorbell, sent,
      seq, rank, world, slots, max_bytes, probe, abort_word, staged, fence_mode,
      static_cast<float4*>(own_dst), own_row4, stride4_ll, pdl_i, wire_mode);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_collect(const void* own, void* dst, int n4, const void* recv_ring,
                        const uint64_t* flags, const uint64_t* seq, int rank, int world, int slots,
                        uint64_t max_bytes, uint64_t* probe, const uint64_t* abort_word,
                        int skip_own, int unroll, uint32_t collect_blocks, uint32_t collect_grain,
                        bool pdl, Stream stream, int64_t dst_stride4) {
  const uint64_t per = static_cast<uint64_t>(kCollectThreads) * std::max<uint32_t>(1, collect_grain);
  const uint64_t raw_b = (static_cast<uint64_t>(n4) * world + per - 1) / per;
  const int blocks =
      static_cast<int>(std::clamp<uint64_t>(raw_b, 1, std::max<uint32_t>(1, collect_blocks)));
  int pdl_i = pdl ? 1 : 0;
  long long dstride_ll = static_cast<long long>(dst_stride4);
  if (pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(blocks), 1, 1);
    cfg.blockDim = dim3(kCollectThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaError_t ce = cudaLaunchKernelEx(
        &cfg, dsv41_rdma_collect_kernel, static_cast<const float4*>(own),
        static_cast<float4*>(dst), n4, dstride_ll, static_cast<const char*>(recv_ring), flags, seq,
        rank, world, slots, max_bytes, probe, abort_word, skip_own, unroll, pdl_i);
    return static_cast<int>(ce);
  }
  dsv41_rdma_collect_kernel<<<blocks, kCollectThreads, 0, stream>>>(
      static_cast<const float4*>(own), static_cast<float4*>(dst), n4, dstride_ll,
      static_cast<const char*>(recv_ring), flags, seq, rank, world, slots, max_bytes, probe,
      abort_word, skip_own, unroll, pdl_i);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_collect_sum(const void* own, void* dst, int n4, const void* recv_ring,
                            const uint64_t* flags, const uint64_t* seq, int rank, int world,
                            int slots, uint64_t max_bytes, uint64_t* probe,
                            const uint64_t* abort_word, int unroll, uint32_t collect_blocks,
                            uint32_t collect_grain, bool pdl, Stream stream, int wire_mode) {
  (void)unroll;
  const uint64_t per = static_cast<uint64_t>(kCollectThreads) * std::max<uint32_t>(1, collect_grain);
  const uint64_t raw_b = (static_cast<uint64_t>(n4) + per - 1) / per;
  const int blocks =
      static_cast<int>(std::clamp<uint64_t>(raw_b, 1, std::max<uint32_t>(1, collect_blocks)));
  int pdl_i = pdl ? 1 : 0;
  if (pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(blocks), 1, 1);
    cfg.blockDim = dim3(kCollectThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaError_t ce = cudaLaunchKernelEx(
        &cfg, dsv41_rdma_collect_sum_kernel, static_cast<const float4*>(own),
        static_cast<float4*>(dst), n4, static_cast<const char*>(recv_ring), flags, seq, rank, world,
        slots, max_bytes, probe, abort_word, pdl_i, wire_mode);
    return static_cast<int>(ce);
  }
  dsv41_rdma_collect_sum_kernel<<<blocks, kCollectThreads, 0, stream>>>(
      static_cast<const float4*>(own), static_cast<float4*>(dst), n4,
      static_cast<const char*>(recv_ring), flags, seq, rank, world, slots, max_bytes, probe,
      abort_word, pdl_i, wire_mode);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_rs_stage_bf16(const void* src, int shard_n4, void* send_ring, uint64_t* sizes,
                              uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank,
                              int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
                              uint32_t* staged, int fence_mode, int stage_blocks, bool pdl,
                              Stream stream, bool io_bf16) {
  const int blocks = std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, stage_blocks));
  int pdl_i = pdl ? 1 : 0;
  if (io_bf16) {
    dsv41_rdma_rs_stage_bf16_kernel<true><<<blocks, kStageThreads, 0, stream>>>(
        static_cast<const uint2*>(src), shard_n4, static_cast<char*>(send_ring), sizes, doorbell,
        sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i);
  } else {
    dsv41_rdma_rs_stage_bf16_kernel<false><<<blocks, kStageThreads, 0, stream>>>(
        static_cast<const float4*>(src), shard_n4, static_cast<char*>(send_ring), sizes, doorbell,
        sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_rs_collect_ag_stage_bf16(const void* src, void* dst, int shard_n4,
                                         const void* recv_ring, void* send_ring,
                                         const uint64_t* flags, uint64_t* sizes,
                                         uint64_t* doorbell, const uint64_t* sent, uint64_t* seq,
                                         int rank, int world, int slots, uint64_t max_bytes,
                                         const uint64_t* abort_word, uint32_t* staged,
                                         int fence_mode, uint32_t blocks_cap, bool pdl,
                                         Stream stream, int rs_lag, bool io_bf16) {
  const int blocks =
      std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, static_cast<int>(blocks_cap)));
  int pdl_i = pdl ? 1 : 0;
  if (io_bf16) {
    dsv41_rdma_rs_collect_ag_stage_bf16_kernel<true><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<const uint2*>(src), static_cast<uint2*>(dst), shard_n4,
        static_cast<const char*>(recv_ring), static_cast<char*>(send_ring), flags, sizes, doorbell,
        sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i, rs_lag);
  } else {
    dsv41_rdma_rs_collect_ag_stage_bf16_kernel<false><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<const float4*>(src), static_cast<float4*>(dst), shard_n4,
        static_cast<const char*>(recv_ring), static_cast<char*>(send_ring), flags, sizes, doorbell,
        sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i, rs_lag);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_ag_collect_bf16(void* dst, int shard_n4, const void* recv_ring,
                                const uint64_t* flags, const uint64_t* seq, int rank, int world,
                                int slots, uint64_t max_bytes, const uint64_t* abort_word,
                                uint32_t collect_blocks, uint32_t collect_grain, bool pdl,
                                Stream stream, int ag_lag, bool io_bf16, size_t peer_stride_n4) {
  const size_t pstride = (peer_stride_n4 > 0) ? peer_stride_n4 : static_cast<size_t>(shard_n4);
  const uint64_t per = static_cast<uint64_t>(kCollectThreads) * std::max<uint32_t>(1, collect_grain);
  const uint64_t raw_b = (static_cast<uint64_t>(shard_n4) + per - 1) / per;
  const int blocks =
      static_cast<int>(std::clamp<uint64_t>(raw_b, 1, std::max<uint32_t>(1, collect_blocks)));
  int pdl_i = pdl ? 1 : 0;
  if (io_bf16) {
    dsv41_rdma_ag_collect_bf16_kernel<true><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<uint2*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
        seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag);
  } else {
    dsv41_rdma_ag_collect_bf16_kernel<false><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<float4*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
        seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_rs_stage_fp8(const void* src, int shard_n4, void* send_ring, uint64_t* sizes,
                             uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank,
                             int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
                             uint32_t* staged, int fence_mode, int stage_blocks, bool pdl,
                             Stream stream, bool io_bf16, size_t peer_stride_n4) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const size_t pstride = (peer_stride_n4 > 0) ? peer_stride_n4 : static_cast<size_t>(shard_n4);
  const int blocks = std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, stage_blocks));
  int pdl_i = pdl ? 1 : 0;
  if (io_bf16) {
    dsv41_rdma_rs_stage_fp8_kernel<true><<<blocks, kStageThreads, 0, stream>>>(
        static_cast<const uint2*>(src), shard_n4, pstride, static_cast<char*>(send_ring), sizes,
        doorbell, sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i);
  } else {
    dsv41_rdma_rs_stage_fp8_kernel<false><<<blocks, kStageThreads, 0, stream>>>(
        static_cast<const float4*>(src), shard_n4, pstride, static_cast<char*>(send_ring), sizes,
        doorbell, sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_rs_collect_ag_stage_fp8(const void* src, void* dst, int shard_n4,
                                        const void* recv_ring, void* send_ring,
                                        const uint64_t* flags, uint64_t* sizes,
                                        uint64_t* doorbell, const uint64_t* sent, uint64_t* seq,
                                        int rank, int world, int slots, uint64_t max_bytes,
                                        const uint64_t* abort_word, uint32_t* staged,
                                        int fence_mode, uint32_t blocks_cap, bool pdl,
                                        Stream stream, int rs_lag, bool io_bf16) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const int blocks =
      std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, static_cast<int>(blocks_cap)));
  int pdl_i = pdl ? 1 : 0;
  if (io_bf16) {
    dsv41_rdma_rs_collect_ag_stage_fp8_kernel<true><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<const uint2*>(src), static_cast<uint2*>(dst), shard_n4,
        static_cast<const char*>(recv_ring), static_cast<char*>(send_ring), flags, sizes, doorbell,
        sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i, rs_lag);
  } else {
    dsv41_rdma_rs_collect_ag_stage_fp8_kernel<false><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<const float4*>(src), static_cast<float4*>(dst), shard_n4,
        static_cast<const char*>(recv_ring), static_cast<char*>(send_ring), flags, sizes, doorbell,
        sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i, rs_lag);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_ag_collect_fp8(void* dst, int shard_n4, const void* recv_ring,
                               const uint64_t* flags, const uint64_t* seq, int rank, int world,
                               int slots, uint64_t max_bytes, const uint64_t* abort_word,
                               uint32_t collect_blocks, uint32_t collect_grain, bool pdl,
                               Stream stream, int ag_lag, bool io_bf16, size_t peer_stride_n4) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const size_t pstride = (peer_stride_n4 > 0) ? peer_stride_n4 : static_cast<size_t>(shard_n4);
  const uint64_t per = static_cast<uint64_t>(kCollectThreads) * std::max<uint32_t>(1, collect_grain);
  const uint64_t raw_b = (static_cast<uint64_t>(shard_n4) + per - 1) / per;
  const int blocks =
      static_cast<int>(std::clamp<uint64_t>(raw_b, 1, std::max<uint32_t>(1, collect_blocks)));
  int pdl_i = pdl ? 1 : 0;
  if (io_bf16) {
    dsv41_rdma_ag_collect_fp8_kernel<true><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<uint2*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
        seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag);
  } else {
    dsv41_rdma_ag_collect_fp8_kernel<false><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<float4*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
        seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_rs_collect_fp8(const void* src, void* dst_shard, int shard_n4,
                               const void* recv_ring, const uint64_t* flags, const uint64_t* seq,
                               int rank, int world, int slots, uint64_t max_bytes,
                               const uint64_t* abort_word, uint32_t blocks_cap, bool pdl,
                               Stream stream, int rs_lag, bool io_bf16, size_t peer_stride_n4) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const size_t pstride = (peer_stride_n4 > 0) ? peer_stride_n4 : static_cast<size_t>(shard_n4);
  const int blocks =
      std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, static_cast<int>(blocks_cap)));
  int pdl_i = pdl ? 1 : 0;
  if (io_bf16) {
    dsv41_rdma_rs_collect_fp8_kernel<true><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<const uint2*>(src), static_cast<uint2*>(dst_shard), shard_n4, pstride,
        static_cast<const char*>(recv_ring), flags, seq, rank, world, slots, max_bytes, abort_word,
        pdl_i, rs_lag);
  } else {
    dsv41_rdma_rs_collect_fp8_kernel<false><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<const float4*>(src), static_cast<float4*>(dst_shard), shard_n4, pstride,
        static_cast<const char*>(recv_ring), flags, seq, rank, world, slots, max_bytes, abort_word,
        pdl_i, rs_lag);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_ag_stage_fp8(const void* src_shard, void* own_dst, int shard_n4, void* send_ring,
                             uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent,
                             uint64_t* seq, int rank, int world, int slots, uint64_t max_bytes,
                             const uint64_t* abort_word, uint32_t* staged, int fence_mode,
                             int stage_blocks, bool pdl, Stream stream, bool io_bf16) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const int blocks = std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, stage_blocks));
  int pdl_i = pdl ? 1 : 0;
  if (io_bf16) {
    dsv41_rdma_ag_stage_kernel<true, true><<<blocks, kStageThreads, 0, stream>>>(
        static_cast<const uint2*>(src_shard), static_cast<uint2*>(own_dst), shard_n4,
        static_cast<char*>(send_ring), sizes, doorbell, sent, seq, rank, world, slots, max_bytes,
        abort_word, staged, fence_mode, pdl_i);
  } else {
    dsv41_rdma_ag_stage_kernel<false, true><<<blocks, kStageThreads, 0, stream>>>(
        static_cast<const float4*>(src_shard), static_cast<float4*>(own_dst), shard_n4,
        static_cast<char*>(send_ring), sizes, doorbell, sent, seq, rank, world, slots, max_bytes,
        abort_word, staged, fence_mode, pdl_i);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_ag_stage_bf16(const void* src_shard, void* own_dst, int shard_n4, void* send_ring,
                              uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent,
                              uint64_t* seq, int rank, int world, int slots, uint64_t max_bytes,
                              const uint64_t* abort_word, uint32_t* staged, int fence_mode,
                              int stage_blocks, bool pdl, Stream stream, bool io_bf16) {
  if (shard_n4 <= 0 || (shard_n4 & 1) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const int blocks = std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, stage_blocks));
  int pdl_i = pdl ? 1 : 0;
  if (io_bf16) {
    dsv41_rdma_ag_stage_kernel<true, false><<<blocks, kStageThreads, 0, stream>>>(
        static_cast<const uint2*>(src_shard), static_cast<uint2*>(own_dst), shard_n4,
        static_cast<char*>(send_ring), sizes, doorbell, sent, seq, rank, world, slots, max_bytes,
        abort_word, staged, fence_mode, pdl_i);
  } else {
    dsv41_rdma_ag_stage_kernel<false, false><<<blocks, kStageThreads, 0, stream>>>(
        static_cast<const float4*>(src_shard), static_cast<float4*>(own_dst), shard_n4,
        static_cast<char*>(send_ring), sizes, doorbell, sent, seq, rank, world, slots, max_bytes,
        abort_word, staged, fence_mode, pdl_i);
  }
  return static_cast<int>(cudaGetLastError());
}

}  // namespace bf::dsv41
