// Device half of Blackfold's one-hop RoCEv2 RDMA AllGather ring (GB10 coherent memory + SM120/121 PDL).
// CUDA Graph capturable: stages local FP32 partial into a registered host ring slot, rings doorbell
// for the P-core libibverbs proxy thread, copies own slice early during RDMA flight, then waits for
// peer arrival flags and streams peer data out with unrolled __ldcv loads.
#include "blackfold/dsv41_rdma.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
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

// 1-CTA fused small AllGather (Markov draft picks, sharded argmax gathers <= 16 KB).
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_gather_fused_kernel(const float4* __restrict__ src, float4* __restrict__ dst, int n4,
                                   char* send_ring, const char* recv_ring, uint64_t* sizes,
                                   uint64_t* doorbell, const uint64_t* sent, const uint64_t* flags,
                                   uint64_t* seq, int rank, int world, int slots,
                                   uint64_t max_bytes, const uint64_t* abort_word, int pdl,
                                   int single_rail) {
  __shared__ uint64_t s_seq;
  pdl_enter(pdl);
  const uint64_t wire_bytes = static_cast<uint64_t>(n4) * 16ull;
  const uint64_t meta_sz = wire_bytes | (single_rail ? kRdmaSingleRailFlag : 0ull);
  if (threadIdx.x == 0) {
    const uint64_t q = *seq + 1;
    const int slot = static_cast<int>(q % slots);
    if (q > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i) {
        if ((i & 255u) == 0 && load_sys(abort_word)) break;
        if (i > 16u) rdma_spin_pause(i);
      }
    }
    s_seq = q;
    store_relaxed_sys(sizes + slot, meta_sz);
  }
  __syncthreads();
  const uint64_t q = s_seq;
  const int slot = static_cast<int>(q % slots);
  auto* slot_dst = reinterpret_cast<float4*>(
      send_ring + (static_cast<size_t>(slot) * world + rank) * max_bytes);
  float4* own_out = dst + static_cast<size_t>(rank) * n4;
  for (int i = threadIdx.x; i < n4; i += kCollectThreads) {
    const float4 v = src[i];
    slot_dst[i] = v;
    own_out[i] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    *seq = q;
    store_relaxed_sys(doorbell, q);
  }
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot) * world + threadIdx.x) < q;
         ++i) {
      if ((i & 255u) == 0 && load_sys(abort_word)) break;
      if (i > 16u) rdma_spin_pause(i);
    }
  }
  __syncthreads();
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    const auto* in = reinterpret_cast<const float4*>(
        recv_ring + (static_cast<size_t>(slot) * world + p) * max_bytes);
    float4* out = dst + static_cast<size_t>(p) * n4;
    for (int i = threadIdx.x; i < n4; i += kCollectThreads) {
      out[i] = __ldcv(in + i);
    }
  }
}

// 1-kernel fused vectorized FP8-1x32 decode AllReduce (stage + doorbell + wait + sum in 1 launch).
// Uses <= 32 co-resident CTAs on GB10, 16-elem/thread uint4 hostReg transactions (1 warp shuffle
// per 32-elem block), and caches own src in registers when n4 <= blocks * 1024 (all B=1 R<=25!).
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_reduce_sum_fused_fp8_kernel(const float4* __restrict__ src, float4* __restrict__ dst,
                                           int n4, char* send_ring, const char* recv_ring,
                                           uint64_t* sizes, uint64_t* doorbell,
                                           const uint64_t* sent, const uint64_t* flags,
                                           uint64_t* seq, int rank, int world, int slots,
                                           uint64_t max_bytes, const uint64_t* abort_word,
                                           uint32_t* staged, int single_rail) {
  __shared__ uint64_t s_seq;
  __shared__ int s_last;
  const int n_half = n4 >> 2;  // Guaranteed even since (n4 & 7) == 0.
  const size_t scale_off = static_cast<size_t>(n4) * 4ull;
  const uint64_t wire_bytes = fp8_wire_bytes(n4);
  const uint64_t meta_sz = wire_bytes | (single_rail ? kRdmaSingleRailFlag : 0ull);
  if (threadIdx.x == 0) {
    const uint64_t q = *seq + 1;
    const int slot = static_cast<int>(q % slots);
    if (q > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i) {
        if ((i & 255u) == 0 && load_sys(abort_word)) break;
        if (i > 16u) rdma_spin_pause(i);
      }
    }
    s_seq = q;
    if (blockIdx.x == 0) {
      store_relaxed_sys(sizes + slot, meta_sz);
    }
  }
  __syncthreads();
  const uint64_t q = s_seq;
  const int slot = static_cast<int>(q % slots);
  char* slot_dst = send_ring + (static_cast<size_t>(slot) * world + rank) * max_bytes;
  auto* out_q8_u4 = reinterpret_cast<uint4*>(slot_dst);
  auto* out_s8 = reinterpret_cast<uint8_t*>(slot_dst + scale_off);

  const int total_threads = gridDim.x * blockDim.x;
  const int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
  const bool single_pass = (n_half <= total_threads);

  float4 r0, r1, r2, r3;
  if (single_pass) {
    if (tid_global < n_half) {
      const int i4 = tid_global << 2;
      r0 = src[i4];
      r1 = src[i4 + 1];
      r2 = src[i4 + 2];
      r3 = src[i4 + 3];
      const float am0 = fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r0.z), fabsf(r0.w)));
      const float am1 = fmaxf(fmaxf(fabsf(r1.x), fabsf(r1.y)), fmaxf(fabsf(r1.z), fabsf(r1.w)));
      const float am2 = fmaxf(fmaxf(fabsf(r2.x), fabsf(r2.y)), fmaxf(fabsf(r2.z), fabsf(r2.w)));
      const float am3 = fmaxf(fmaxf(fabsf(r3.x), fabsf(r3.y)), fmaxf(fabsf(r3.z), fabsf(r3.w)));
      float am = fmaxf(fmaxf(am0, am1), fmaxf(am2, am3));
      const unsigned m = __activemask();
      am = fmaxf(am, __shfl_xor_sync(m, am, 1));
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
      out_q8_u4[tid_global] = make_uint4(
          pack_f4_to_fp8x4(r0, inv_sc), pack_f4_to_fp8x4(r1, inv_sc),
          pack_f4_to_fp8x4(r2, inv_sc), pack_f4_to_fp8x4(r3, inv_sc));
      if ((threadIdx.x & 1) == 0) {
        out_s8[tid_global >> 1] = sc_u8;
      }
    }
  } else {
    for (int h = tid_global; h < n_half; h += total_threads) {
      const int i4 = h << 2;
      const float4 v0 = src[i4];
      const float4 v1 = src[i4 + 1];
      const float4 v2 = src[i4 + 2];
      const float4 v3 = src[i4 + 3];
      const float am0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
      const float am1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
      const float am2 = fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w)));
      const float am3 = fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)));
      float am = fmaxf(fmaxf(am0, am1), fmaxf(am2, am3));
      const unsigned m = __activemask();
      am = fmaxf(am, __shfl_xor_sync(m, am, 1));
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
      out_q8_u4[h] = make_uint4(pack_f4_to_fp8x4(v0, inv_sc), pack_f4_to_fp8x4(v1, inv_sc),
                                pack_f4_to_fp8x4(v2, inv_sc), pack_f4_to_fp8x4(v3, inv_sc));
      if ((threadIdx.x & 1) == 0) {
        out_s8[h >> 1] = sc_u8;
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    s_last = (gridDim.x == 1) ? 1 : ((atomicAdd(staged, 1u) == gridDim.x - 1u) ? 1 : 0);
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_last) {
    __threadfence_system();
    if (gridDim.x > 1) *staged = 0;
    *seq = q;
    store_sys(doorbell, q);
  }

  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot) * world + threadIdx.x) < q;
         ++i) {
      if ((i & 255u) == 0 && load_sys(abort_word)) break;
      if (i > 16u) rdma_spin_pause(i);
    }
  }
  __syncthreads();

  if (single_pass) {
    if (tid_global < n_half) {
      const unsigned m = __activemask();
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        const char* base = recv_ring + (static_cast<size_t>(slot) * world + p) * max_bytes;
        const auto* in_q8_u4 = reinterpret_cast<const uint4*>(base);
        const auto* in_s8 = reinterpret_cast<const uint8_t*>(base + scale_off);
        const uint4 q4 = __ldcv(in_q8_u4 + tid_global);
        uint32_t sc_u32 = ((threadIdx.x & 1) == 0)
                              ? static_cast<uint32_t>(__ldcv(in_s8 + (tid_global >> 1)))
                              : 0u;
        const uint32_t sc_peer = __shfl_xor_sync(m, sc_u32, 1);
        if (threadIdx.x & 1) sc_u32 = sc_peer;
        const float sc = ue8m0_to_f32(static_cast<uint8_t>(sc_u32));
        const float4 v0 = unpack_fp8x4_to_f4(q4.x, sc);
        const float4 v1 = unpack_fp8x4_to_f4(q4.y, sc);
        const float4 v2 = unpack_fp8x4_to_f4(q4.z, sc);
        const float4 v3 = unpack_fp8x4_to_f4(q4.w, sc);
        r0.x += v0.x; r0.y += v0.y; r0.z += v0.z; r0.w += v0.w;
        r1.x += v1.x; r1.y += v1.y; r1.z += v1.z; r1.w += v1.w;
        r2.x += v2.x; r2.y += v2.y; r2.z += v2.z; r2.w += v2.w;
        r3.x += v3.x; r3.y += v3.y; r3.z += v3.z; r3.w += v3.w;
      }
      const int i4 = tid_global << 2;
      dst[i4] = r0;
      dst[i4 + 1] = r1;
      dst[i4 + 2] = r2;
      dst[i4 + 3] = r3;
    }
  } else {
    for (int h = tid_global; h < n_half; h += total_threads) {
      const int i4 = h << 2;
      float4 a0 = src[i4];
      float4 a1 = src[i4 + 1];
      float4 a2 = src[i4 + 2];
      float4 a3 = src[i4 + 3];
      const unsigned m = __activemask();
      for (int p = 0; p < world; ++p) {
        if (p == rank) continue;
        const char* base = recv_ring + (static_cast<size_t>(slot) * world + p) * max_bytes;
        const auto* in_q8_u4 = reinterpret_cast<const uint4*>(base);
        const auto* in_s8 = reinterpret_cast<const uint8_t*>(base + scale_off);
        const uint4 q4 = __ldcv(in_q8_u4 + h);
        uint32_t sc_u32 =
            ((threadIdx.x & 1) == 0) ? static_cast<uint32_t>(__ldcv(in_s8 + (h >> 1))) : 0u;
        const uint32_t sc_peer = __shfl_xor_sync(m, sc_u32, 1);
        if (threadIdx.x & 1) sc_u32 = sc_peer;
        const float sc = ue8m0_to_f32(static_cast<uint8_t>(sc_u32));
        const float4 v0 = unpack_fp8x4_to_f4(q4.x, sc);
        const float4 v1 = unpack_fp8x4_to_f4(q4.y, sc);
        const float4 v2 = unpack_fp8x4_to_f4(q4.z, sc);
        const float4 v3 = unpack_fp8x4_to_f4(q4.w, sc);
        a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
        a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
        a2.x += v2.x; a2.y += v2.y; a2.z += v2.z; a2.w += v2.w;
        a3.x += v3.x; a3.y += v3.y; a3.z += v3.z; a3.w += v3.w;
      }
      dst[i4] = a0;
      dst[i4 + 1] = a1;
      dst[i4 + 2] = a2;
      dst[i4 + 3] = a3;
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

__device__ __forceinline__ uint8_t rdma_sm120_cvt_f32x2_e2m1x2(float a, float b) {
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

__device__ __forceinline__ size_t rdma_nvfp4_sf_offset(int row, int kb, int K_blocks_pad4) {
  const size_t tile_r = static_cast<size_t>(row >> 7);
  const size_t tile_k = static_cast<size_t>(kb >> 2);
  const size_t r4 = static_cast<size_t>((row >> 5) & 3);
  const size_t r32 = static_cast<size_t>(row & 31);
  const size_t k4 = static_cast<size_t>(kb & 3);
  return ((tile_r * static_cast<size_t>(K_blocks_pad4 >> 2) + tile_k) << 9) + (r32 << 4) +
         (r4 << 2) + k4;
}

__device__ __forceinline__ void rdma_quant_e2m1_sub8(float v0, float v1, float v2, float v3,
                                                     uint32_t sub8_mask, uint16_t& out_u16,
                                                     uint8_t& out_sc) {
  float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 1, 8));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 2, 8));
  am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 4, 8));
  uint8_t sc_u8 = 127u;
  float inv_sc = 0.0f;
  if (am > 0.0f && isfinite(am)) {
    const uint32_t bits = __float_as_uint(am * (1.0f / 6.0f));
    const int exp = max(1, min(254, static_cast<int>((bits + 0x007FFFFFu) >> 23)));
    sc_u8 = static_cast<uint8_t>(exp);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
  }
  const uint8_t b0 = rdma_sm120_cvt_f32x2_e2m1x2(v0 * inv_sc, v1 * inv_sc);
  const uint8_t b1 = rdma_sm120_cvt_f32x2_e2m1x2(v2 * inv_sc, v3 * inv_sc);
  out_u16 = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
  out_sc = sc_u8;
}

// Phase 2 Collect (FP8 E4M3 1x32 block-scaled wire):
// Unpacks peers' reduced shards -> dst[p * peer_stride_n4] (FP32 or BF16), and optionally fuses
// QuantMode=1 (Dual MXFP4 Raw+H32) or QuantMode=2 (NVFP4 VEC16_UE4M3) directly from registers.
template <bool IoBf16, int QuantMode = 0>
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_ag_collect_fp8_kernel(
        std::conditional_t<IoBf16, uint2, float4>* __restrict__ dst, int shard_n4,
        size_t peer_stride_n4, const char* recv_ring, const uint64_t* flags, const uint64_t* seq,
        int rank, int world, int slots, uint64_t max_bytes, const uint64_t* abort_word, int pdl,
        int ag_lag, RdmaAgQuantOut q_out) {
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
  const int t8 = static_cast<int>(threadIdx.x) & 7;
  const uint32_t sub8_mask = 0xFFu << (static_cast<int>(threadIdx.x) & 24);
  const int t4 = static_cast<int>(threadIdx.x) & 3;
  const uint32_t sub4_mask = 0xFu << (static_cast<int>(threadIdx.x) & 28);
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    const char* in_base = recv_ring + (static_cast<size_t>(slot2) * world + p) * max_bytes;
    const auto* in_q8 = reinterpret_cast<const uint32_t*>(in_base);
    const auto* in_s8 = reinterpret_cast<const uint8_t*>(in_base + scale_off);
    IoT* out = dst + static_cast<size_t>(p) * peer_stride_n4;
    const size_t p_g4_base = static_cast<size_t>(p) * peer_stride_n4 + q_out.stripe_off4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
      const float4 v = load_and_unpack_fp8_f4(in_q8, in_s8, i);
      if constexpr (IoBf16) {
        if constexpr (QuantMode == 1 || QuantMode == 3) {
          if (!q_out.skip_bf16_dst) out[i] = pack_f4_to_bf16x4(v);
        } else {
          out[i] = pack_f4_to_bf16x4(v);
        }
      } else {
        out[i] = v;
      }
      if constexpr (QuantMode == 1) {
        const size_t g4 = p_g4_base + static_cast<size_t>(i);
        uint16_t raw_u16 = 0u, h32_u16 = 0u;
        uint8_t raw_sc = 127u, h32_sc = 127u;
        rdma_quant_e2m1_sub8(v.x, v.y, v.z, v.w, sub8_mask, raw_u16, raw_sc);
        float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
        float h0 = a0 + a2, h1 = a1 + a3, h2 = a0 - a2, h3 = a1 - a3;
        {
          const float o0 = __shfl_xor_sync(sub8_mask, h0, 1, 8);
          const float o1 = __shfl_xor_sync(sub8_mask, h1, 1, 8);
          const float o2 = __shfl_xor_sync(sub8_mask, h2, 1, 8);
          const float o3 = __shfl_xor_sync(sub8_mask, h3, 1, 8);
          if (t8 & 1) { h0 = o0 - h0; h1 = o1 - h1; h2 = o2 - h2; h3 = o3 - h3; }
          else { h0 += o0; h1 += o1; h2 += o2; h3 += o3; }
        }
        {
          const float o0 = __shfl_xor_sync(sub8_mask, h0, 2, 8);
          const float o1 = __shfl_xor_sync(sub8_mask, h1, 2, 8);
          const float o2 = __shfl_xor_sync(sub8_mask, h2, 2, 8);
          const float o3 = __shfl_xor_sync(sub8_mask, h3, 2, 8);
          if (t8 & 2) { h0 = o0 - h0; h1 = o1 - h1; h2 = o2 - h2; h3 = o3 - h3; }
          else { h0 += o0; h1 += o1; h2 += o2; h3 += o3; }
        }
        {
          const float o0 = __shfl_xor_sync(sub8_mask, h0, 4, 8);
          const float o1 = __shfl_xor_sync(sub8_mask, h1, 4, 8);
          const float o2 = __shfl_xor_sync(sub8_mask, h2, 4, 8);
          const float o3 = __shfl_xor_sync(sub8_mask, h3, 4, 8);
          if (t8 & 4) { h0 = o0 - h0; h1 = o1 - h1; h2 = o2 - h2; h3 = o3 - h3; }
          else { h0 += o0; h1 += o1; h2 += o2; h3 += o3; }
        }
        h0 *= 0.17677669529663688f;
        h1 *= 0.17677669529663688f;
        h2 *= 0.17677669529663688f;
        h3 *= 0.17677669529663688f;
        rdma_quant_e2m1_sub8(h0, h1, h2, h3, sub8_mask, h32_u16, h32_sc);
        if (g4 < q_out.valid_n4) {
          q_out.raw_q4_u16[g4] = raw_u16;
          q_out.h32_q4_u16[g4] = h32_u16;
          if (t8 == 0) {
            q_out.raw_s8[g4 >> 3] = raw_sc;
            q_out.h32_s8[g4 >> 3] = h32_sc;
          }
        }
      } else if constexpr (QuantMode == 2 || QuantMode == 3) {
        const size_t g4 = p_g4_base + static_cast<size_t>(i);
        if constexpr (QuantMode == 3) {
          uint16_t raw_u16 = 0u;
          uint8_t raw_sc = 127u;
          rdma_quant_e2m1_sub8(v.x, v.y, v.z, v.w, sub8_mask, raw_u16, raw_sc);
          if (g4 < q_out.valid_n4) {
            q_out.raw_q4_u16[g4] = raw_u16;
            if (t8 == 0) q_out.raw_s8[g4 >> 3] = raw_sc;
          }
        }
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(sub4_mask, am, 1, 4));
        am = fmaxf(am, __shfl_xor_sync(sub4_mask, am, 2, 4));
        const float sc_f = fminf(am * (1.0f / 6.0f), 448.0f);
        const __nv_fp8_storage_t sc_raw =
            __nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
        const float sc_q = __half2float(__nv_cvt_fp8_to_halfraw(sc_raw, __NV_E4M3));
        const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        const uint8_t b0 = rdma_sm120_cvt_f32x2_e2m1x2(v.x * inv_sc, v.y * inv_sc);
        const uint8_t b1 = rdma_sm120_cvt_f32x2_e2m1x2(v.z * inv_sc, v.w * inv_sc);
        if (g4 < q_out.valid_n4) {
          q_out.nv_q4_u16[g4] = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
          if (t4 == 0) {
            const size_t row = g4 / q_out.d4;
            const size_t kb = (g4 - row * q_out.d4) >> 2;
            q_out.nv_sf[rdma_nvfp4_sf_offset(static_cast<int>(row), static_cast<int>(kb),
                                             q_out.kb_pad4)] = static_cast<uint8_t>(sc_raw);
          }
        }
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

__device__ __forceinline__ uint64_t nvfp4_wire_bytes(int shard_n4) {
  return ((static_cast<uint64_t>(shard_n4) * 2ull + static_cast<uint64_t>(shard_n4 >> 2)) + 15ull) &
         ~15ull;
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 1200)
__device__ __forceinline__ float rdma_e2m1_nib_to_f32(uint32_t nib) {
  const uint32_t mag = nib & 7u;
  float v = 0.0f;
  if (mag == 1u) v = 0.5f;
  else if (mag == 2u) v = 1.0f;
  else if (mag == 3u) v = 1.5f;
  else if (mag == 4u) v = 2.0f;
  else if (mag == 5u) v = 3.0f;
  else if (mag == 6u) v = 4.0f;
  else if (mag == 7u) v = 6.0f;
  return (nib & 8u) ? -v : v;
}
#endif

__device__ __forceinline__ float4 rdma_unpack_e2m1x4_scaled(uint16_t q4, float sc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const float2 f0 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(q4 & 0xFFu), __NV_E2M1)));
  const float2 f1 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q4 >> 8) & 0xFFu), __NV_E2M1)));
  return make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
#else
  return make_float4(rdma_e2m1_nib_to_f32(q4 & 15u) * sc,
                     rdma_e2m1_nib_to_f32((q4 >> 4) & 15u) * sc,
                     rdma_e2m1_nib_to_f32((q4 >> 8) & 15u) * sc,
                     rdma_e2m1_nib_to_f32((q4 >> 12) & 15u) * sc);
#endif
}

__device__ __forceinline__ uint64_t int6_scale_off(int shard_n4) {
  return (static_cast<uint64_t>(shard_n4) * 3ull + 15ull) & ~15ull;
}

__device__ __forceinline__ uint64_t int6_wire_bytes(int shard_n4) {
  return (int6_scale_off(shard_n4) + static_cast<uint64_t>(shard_n4 >> 2) + 15ull) & ~15ull;
}

// Standalone Reduce-Scatter Stage (INT6 1x32 + FP16 scale wire, 0.8125 B/elem, ~36 dB SNR).
__global__ void __launch_bounds__(kStageThreads)
    dsv41_rdma_rs_stage_int6_kernel(const uint2* __restrict__ src, int shard_n4,
                                    size_t peer_stride_n4, char* send_ring, uint64_t* sizes,
                                    uint64_t* doorbell, const uint64_t* sent, uint64_t* seq,
                                    int rank, int world, int slots, uint64_t max_bytes,
                                    const uint64_t* abort_word, uint32_t* staged, int fence_mode,
                                    int pdl) {
  __shared__ uint64_t s_seq;
  __shared__ int s_last;
  pdl_enter(pdl);
  const uint64_t wire_bytes = int6_wire_bytes(shard_n4);
  const uint64_t wire_meta = kRdmaScatterFlag | wire_bytes;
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
  const size_t scale_off = static_cast<size_t>(int6_scale_off(shard_n4));
  const int t8 = static_cast<int>(threadIdx.x) & 7;
  const int t4 = static_cast<int>(threadIdx.x) & 3;
  const uint32_t sub8_mask = 0xFFu << (static_cast<int>(threadIdx.x) & 24);
  const uint32_t sub4_mask = 0xFu << (static_cast<int>(threadIdx.x) & 28);
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    const uint2* s_in = src + static_cast<size_t>(p) * peer_stride_n4;
    char* s_base = send_ring + (static_cast<size_t>(slot) * world + p) * max_bytes;
    auto* out_u32 = reinterpret_cast<uint32_t*>(s_base);
    auto* out_s16 = reinterpret_cast<__half*>(s_base + scale_off);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
      const float4 v = unpack_bf16x4_to_f4(s_in[i]);
      float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 1, 8));
      am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 2, 8));
      am = fmaxf(am, __shfl_xor_sync(sub8_mask, am, 4, 8));
      const __half sc_h = __float2half_rn(fminf(am * (1.0f / 31.0f), 65504.0f));
      const float sc_q = __half2float(sc_h);
      const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
      const uint32_t q0 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v.x * inv_sc))) + 32);
      const uint32_t q1 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v.y * inv_sc))) + 32);
      const uint32_t q2 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v.z * inv_sc))) + 32);
      const uint32_t q3 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v.w * inv_sc))) + 32);
      const uint32_t pk = q0 | (q1 << 6) | (q2 << 12) | (q3 << 18);
      const uint32_t p0 = __shfl_sync(sub4_mask, pk, 0, 4);
      const uint32_t p1 = __shfl_sync(sub4_mask, pk, 1, 4);
      const uint32_t p2 = __shfl_sync(sub4_mask, pk, 2, 4);
      const uint32_t p3 = __shfl_sync(sub4_mask, pk, 3, 4);
      uint32_t* dst3 = out_u32 + (i >> 2) * 3;
      if (t4 == 0) {
        dst3[0] = p0 | (p1 << 24);
      } else if (t4 == 1) {
        dst3[1] = (p1 >> 8) | (p2 << 16);
      } else if (t4 == 2) {
        dst3[2] = (p2 >> 16) | (p3 << 8);
      }
      if (t8 == 0) {
        out_s16[i >> 3] = sc_h;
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

// Standalone Reduce-Scatter Collect (INT6 1x32 + FP16 scale wire).
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_rs_collect_int6_kernel(const uint2* __restrict__ src, uint2* __restrict__ dst_shard,
                                      int shard_n4, size_t peer_stride_n4, const char* recv_ring,
                                      const uint64_t* flags, const uint64_t* seq, int rank,
                                      int world, int slots, uint64_t max_bytes,
                                      const uint64_t* abort_word, int pdl, int rs_lag) {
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
  const uint2* own_in = src + static_cast<size_t>(rank) * peer_stride_n4;
  const size_t scale_off = static_cast<size_t>(int6_scale_off(shard_n4));
  const int stride = gridDim.x * blockDim.x;
  const int t8 = static_cast<int>(threadIdx.x) & 7;
  const int t4 = static_cast<int>(threadIdx.x) & 3;
  const uint32_t sub8_mask = 0xFFu << (static_cast<int>(threadIdx.x) & 24);
  const uint32_t sub4_mask = 0xFu << (static_cast<int>(threadIdx.x) & 28);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
    float4 acc = unpack_bf16x4_to_f4(own_in[i]);
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      const char* in_base = recv_ring + (static_cast<size_t>(slot1) * world + p) * max_bytes;
      const auto* in_u32 = reinterpret_cast<const uint32_t*>(in_base) + (i >> 2) * 3;
      const auto* in_s16 = reinterpret_cast<const uint16_t*>(in_base + scale_off);
      const uint32_t w_mine = (t4 < 3) ? __ldcv(in_u32 + t4) : 0u;
      const uint32_t w0 = __shfl_sync(sub4_mask, w_mine, 0, 4);
      const uint32_t w1 = __shfl_sync(sub4_mask, w_mine, 1, 4);
      const uint32_t w2 = __shfl_sync(sub4_mask, w_mine, 2, 4);
      uint32_t pk;
      if (t4 == 0) {
        pk = w0 & 0xFFFFFFu;
      } else if (t4 == 1) {
        pk = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
      } else if (t4 == 2) {
        pk = (w1 >> 16) | ((w2 & 0xFFu) << 16);
      } else {
        pk = (w2 >> 8) & 0xFFFFFFu;
      }
      const uint32_t sc_raw = (t8 == 0) ? static_cast<uint32_t>(__ldcv(in_s16 + (i >> 3))) : 0u;
      const uint16_t sc_u16 = static_cast<uint16_t>(__shfl_sync(sub8_mask, sc_raw, 0, 8));
      const float sc = __half2float(__ushort_as_half(sc_u16));
      acc.x += static_cast<float>(static_cast<int>(pk & 63u) - 32) * sc;
      acc.y += static_cast<float>(static_cast<int>((pk >> 6) & 63u) - 32) * sc;
      acc.z += static_cast<float>(static_cast<int>((pk >> 12) & 63u) - 32) * sc;
      acc.w += static_cast<float>(static_cast<int>((pk >> 18) & 63u) - 32) * sc;
    }
    dst_shard[i] = pack_f4_to_bf16x4(acc);
  }
}

// Helper: pack 16 BF16 elements (2 x uint4) into 1 NVFP4 block (uint2 = 8B E2M1 + uint8_t UE4M3).
// Zero warp shuffles; 100% coalesced 16B loads and 8B/1B stores on GB10 hostReg UMA.
__device__ __forceinline__ void rdma_pack_bf16x16_to_nvfp4(uint4 lo8, uint4 hi8, uint2& out_q4,
                                                           uint8_t& out_sc) {
  const float4 v0 = unpack_bf16x4_to_f4(make_uint2(lo8.x, lo8.y));
  const float4 v1 = unpack_bf16x4_to_f4(make_uint2(lo8.z, lo8.w));
  const float4 v2 = unpack_bf16x4_to_f4(make_uint2(hi8.x, hi8.y));
  const float4 v3 = unpack_bf16x4_to_f4(make_uint2(hi8.z, hi8.w));
  float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
  am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
  am = fmaxf(am, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
  am = fmaxf(am, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
  const float sc_f = fminf(am * (1.0f / 6.0f), 448.0f);
  const __nv_fp8_storage_t sc_raw = __nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3);
  const float sc_q = __half2float(__nv_cvt_fp8_to_halfraw(sc_raw, __NV_E4M3));
  const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
  const uint32_t b0 = rdma_sm120_cvt_f32x2_e2m1x2(v0.x * inv_sc, v0.y * inv_sc);
  const uint32_t b1 = rdma_sm120_cvt_f32x2_e2m1x2(v0.z * inv_sc, v0.w * inv_sc);
  const uint32_t b2 = rdma_sm120_cvt_f32x2_e2m1x2(v1.x * inv_sc, v1.y * inv_sc);
  const uint32_t b3 = rdma_sm120_cvt_f32x2_e2m1x2(v1.z * inv_sc, v1.w * inv_sc);
  const uint32_t b4 = rdma_sm120_cvt_f32x2_e2m1x2(v2.x * inv_sc, v2.y * inv_sc);
  const uint32_t b5 = rdma_sm120_cvt_f32x2_e2m1x2(v2.z * inv_sc, v2.w * inv_sc);
  const uint32_t b6 = rdma_sm120_cvt_f32x2_e2m1x2(v3.x * inv_sc, v3.y * inv_sc);
  const uint32_t b7 = rdma_sm120_cvt_f32x2_e2m1x2(v3.z * inv_sc, v3.w * inv_sc);
  out_q4 = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                      b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
  out_sc = static_cast<uint8_t>(sc_raw);
}

// Standalone Reduce-Scatter Stage (1x16 NVFP4 E2M1 + UE4M3 wire, 0.5625 B/elem).
// Vectorized 16-elem/thread (uint4 BF16 loads, uint2 8B E2M1 + coalesced uint8_t scale stores).
__global__ void __launch_bounds__(kStageThreads)
    dsv41_rdma_rs_stage_nvfp4_kernel(const uint2* __restrict__ src, int shard_n4,
                                     size_t peer_stride_n4, char* send_ring, uint64_t* sizes,
                                     uint64_t* doorbell, const uint64_t* sent, uint64_t* seq,
                                     int rank, int world, int slots, uint64_t max_bytes,
                                     const uint64_t* abort_word, uint32_t* staged, int fence_mode,
                                     int pdl) {
  __shared__ uint64_t s_seq;
  __shared__ int s_last;
  pdl_enter(pdl);
  const uint64_t wire_bytes = nvfp4_wire_bytes(shard_n4);
  const uint64_t wire_meta = kRdmaScatterFlag | wire_bytes;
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
  const int nb16 = shard_n4 >> 2;
  const size_t scale_off = static_cast<size_t>(shard_n4) * 2ull;
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    const uint4* s_in4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(p) * peer_stride_n4);
    char* s_base = send_ring + (static_cast<size_t>(slot) * world + p) * max_bytes;
    auto* out_q4 = reinterpret_cast<uint2*>(s_base);
    auto* out_s8 = reinterpret_cast<uint8_t*>(s_base + scale_off);
    for (int blk = blockIdx.x * blockDim.x + threadIdx.x; blk < nb16; blk += stride) {
      const uint4 lo8 = s_in4[2 * blk + 0];
      const uint4 hi8 = s_in4[2 * blk + 1];
      uint2 q4_8b;
      uint8_t sc_raw;
      rdma_pack_bf16x16_to_nvfp4(lo8, hi8, q4_8b, sc_raw);
      out_q4[blk] = q4_8b;
      out_s8[blk] = sc_raw;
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

// Standalone Reduce-Scatter Collect (1x16 NVFP4 E2M1 + UE4M3 wire).
// Vectorized 16-elem/thread: uint2 __ldcv reads from hostReg UMA (223 GB/s vs 83 GB/s uint16!).
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_rs_collect_nvfp4_kernel(const uint2* __restrict__ src, uint2* __restrict__ dst_shard,
                                       int shard_n4, size_t peer_stride_n4, const char* recv_ring,
                                       const uint64_t* flags, const uint64_t* seq, int rank,
                                       int world, int slots, uint64_t max_bytes,
                                       const uint64_t* abort_word, int pdl, int rs_lag) {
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
  const uint4* own_in4 =
      reinterpret_cast<const uint4*>(src + static_cast<size_t>(rank) * peer_stride_n4);
  uint4* dst4 = reinterpret_cast<uint4*>(dst_shard);
  const size_t scale_off = static_cast<size_t>(shard_n4) * 2ull;
  const int stride = gridDim.x * blockDim.x;
  const int nb16 = shard_n4 >> 2;
  for (int blk = blockIdx.x * blockDim.x + threadIdx.x; blk < nb16; blk += stride) {
    const uint4 lo8 = own_in4[2 * blk + 0];
    const uint4 hi8 = own_in4[2 * blk + 1];
    float4 a0 = unpack_bf16x4_to_f4(make_uint2(lo8.x, lo8.y));
    float4 a1 = unpack_bf16x4_to_f4(make_uint2(lo8.z, lo8.w));
    float4 a2 = unpack_bf16x4_to_f4(make_uint2(hi8.x, hi8.y));
    float4 a3 = unpack_bf16x4_to_f4(make_uint2(hi8.z, hi8.w));
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      const char* in_base = recv_ring + (static_cast<size_t>(slot1) * world + p) * max_bytes;
      const uint2 q4_8b = __ldcv(reinterpret_cast<const uint2*>(in_base) + blk);
      const uint8_t sc_raw = __ldcv(reinterpret_cast<const uint8_t*>(in_base + scale_off) + blk);
      const float sc_q =
          __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sc_raw), __NV_E4M3));
      const float4 v0 = rdma_unpack_e2m1x4_scaled(static_cast<uint16_t>(q4_8b.x & 0xFFFFu), sc_q);
      const float4 v1 = rdma_unpack_e2m1x4_scaled(static_cast<uint16_t>(q4_8b.x >> 16), sc_q);
      const float4 v2 = rdma_unpack_e2m1x4_scaled(static_cast<uint16_t>(q4_8b.y & 0xFFFFu), sc_q);
      const float4 v3 = rdma_unpack_e2m1x4_scaled(static_cast<uint16_t>(q4_8b.y >> 16), sc_q);
      a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
      a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
      a2.x += v2.x; a2.y += v2.y; a2.z += v2.z; a2.w += v2.w;
      a3.x += v3.x; a3.y += v3.y; a3.z += v3.z; a3.w += v3.w;
    }
    const uint2 p0 = pack_f4_to_bf16x4(a0);
    const uint2 p1 = pack_f4_to_bf16x4(a1);
    const uint2 p2 = pack_f4_to_bf16x4(a2);
    const uint2 p3 = pack_f4_to_bf16x4(a3);
    dst4[2 * blk + 0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    dst4[2 * blk + 1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
  }
}

// Standalone All-Gather Stage (1x16 NVFP4 E2M1 + UE4M3 wire, 0.5625 B/elem):
// Vectorized 16-elem/thread (uint4 BF16 loads, uint2 8B E2M1 + coalesced uint8_t scale stores).
__global__ void __launch_bounds__(kStageThreads)
    dsv41_rdma_ag_stage_nvfp4_kernel(const uint2* __restrict__ src_shard,
                                     uint2* __restrict__ own_dst, int shard_n4, char* send_ring,
                                     uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent,
                                     uint64_t* seq, int rank, int world, int slots,
                                     uint64_t max_bytes, const uint64_t* abort_word,
                                     uint32_t* staged, int fence_mode, int pdl) {
  __shared__ uint64_t s_seq;
  __shared__ int s_last;
  pdl_enter(pdl);
  const uint64_t wire_bytes = nvfp4_wire_bytes(shard_n4);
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
  const int nb16 = shard_n4 >> 2;
  char* ag_base = send_ring + (static_cast<size_t>(slot) * world + rank) * max_bytes;
  const size_t scale_off = static_cast<size_t>(shard_n4) * 2ull;
  auto* ag_q4 = reinterpret_cast<uint2*>(ag_base);
  auto* ag_s8 = reinterpret_cast<uint8_t*>(ag_base + scale_off);
  const bool copy_own = (own_dst != nullptr) && (own_dst != src_shard);
  const uint4* src4 = reinterpret_cast<const uint4*>(src_shard);
  uint4* own4 = reinterpret_cast<uint4*>(own_dst);
  for (int blk = blockIdx.x * blockDim.x + threadIdx.x; blk < nb16; blk += stride) {
    const uint4 lo8 = src4[2 * blk + 0];
    const uint4 hi8 = src4[2 * blk + 1];
    if (copy_own) {
      own4[2 * blk + 0] = lo8;
      own4[2 * blk + 1] = hi8;
    }
    uint2 q4_8b;
    uint8_t sc_raw;
    rdma_pack_bf16x16_to_nvfp4(lo8, hi8, q4_8b, sc_raw);
    ag_q4[blk] = q4_8b;
    ag_s8[blk] = sc_raw;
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

// Standalone All-Gather Collect (1x16 NVFP4 E2M1 + UE4M3 wire):
// QuantMode == 0: unpack NVFP4 -> BF16 dst (vectorized 16-elem/thread uint2 __ldcv + uint4 store)
// QuantMode == 1: unpack NVFP4 -> BF16 dst + fused Dual-MXFP4 (Raw + H32) from registers
// QuantMode == 2: direct zero-requant copy wire NVFP4 -> nv_q4 + swizzled nv_sf + BF16 dst (16-elem/thread)
// QuantMode == 3: fused Raw-MXFP4 (1x32) + direct NVFP4 copy (16-elem/thread, 2-thread amax shuffle!)
template <int QuantMode = 0>
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_ag_collect_nvfp4_kernel(uint2* __restrict__ dst, int shard_n4, size_t peer_stride_n4,
                                       const char* recv_ring, const uint64_t* flags,
                                       const uint64_t* seq, int rank, int world, int slots,
                                       uint64_t max_bytes, const uint64_t* abort_word, int pdl,
                                       int ag_lag, RdmaAgQuantOut q_out) {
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
  const size_t scale_off = static_cast<size_t>(shard_n4) * 2ull;
  if constexpr (QuantMode == 1) {
    const int t8 = static_cast<int>(threadIdx.x) & 7;
    const uint32_t sub8_mask = 0xFFu << (static_cast<int>(threadIdx.x) & 24);
    const int t4 = static_cast<int>(threadIdx.x) & 3;
    const uint32_t sub4_mask = 0xFu << (static_cast<int>(threadIdx.x) & 28);
    for (int p = 0; p < world; ++p) {
      if (p == rank) continue;
      const char* in_base = recv_ring + (static_cast<size_t>(slot2) * world + p) * max_bytes;
      const auto* in_q4 = reinterpret_cast<const uint16_t*>(in_base);
      const auto* in_s8 = reinterpret_cast<const uint8_t*>(in_base + scale_off);
      uint2* out = dst + static_cast<size_t>(p) * peer_stride_n4;
      const size_t p_g4_base = static_cast<size_t>(p) * peer_stride_n4 + q_out.stripe_off4;
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
        const uint16_t q4 = __ldcv(in_q4 + i);
        uint32_t sc_u32 = (t4 == 0) ? static_cast<uint32_t>(__ldcv(in_s8 + (i >> 2))) : 0u;
        sc_u32 = __shfl_sync(sub4_mask, sc_u32, 0, 4);
        const uint8_t sc_raw = static_cast<uint8_t>(sc_u32);
        const float sc_q = __half2float(
            __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sc_raw), __NV_E4M3));
        const float4 v = rdma_unpack_e2m1x4_scaled(q4, sc_q);
        if (!q_out.skip_bf16_dst) out[i] = pack_f4_to_bf16x4(v);
        const size_t g4 = p_g4_base + static_cast<size_t>(i);
        uint16_t raw_u16 = 0u, h32_u16 = 0u;
        uint8_t raw_sc = 127u, h32_sc = 127u;
        rdma_quant_e2m1_sub8(v.x, v.y, v.z, v.w, sub8_mask, raw_u16, raw_sc);
        float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
        float h0 = a0 + a2, h1 = a1 + a3, h2 = a0 - a2, h3 = a1 - a3;
        {
          const float o0 = __shfl_xor_sync(sub8_mask, h0, 1, 8);
          const float o1 = __shfl_xor_sync(sub8_mask, h1, 1, 8);
          const float o2 = __shfl_xor_sync(sub8_mask, h2, 1, 8);
          const float o3 = __shfl_xor_sync(sub8_mask, h3, 1, 8);
          if (t8 & 1) { h0 = o0 - h0; h1 = o1 - h1; h2 = o2 - h2; h3 = o3 - h3; }
          else { h0 += o0; h1 += o1; h2 += o2; h3 += o3; }
        }
        {
          const float o0 = __shfl_xor_sync(sub8_mask, h0, 2, 8);
          const float o1 = __shfl_xor_sync(sub8_mask, h1, 2, 8);
          const float o2 = __shfl_xor_sync(sub8_mask, h2, 2, 8);
          const float o3 = __shfl_xor_sync(sub8_mask, h3, 2, 8);
          if (t8 & 2) { h0 = o0 - h0; h1 = o1 - h1; h2 = o2 - h2; h3 = o3 - h3; }
          else { h0 += o0; h1 += o1; h2 += o2; h3 += o3; }
        }
        {
          const float o0 = __shfl_xor_sync(sub8_mask, h0, 4, 8);
          const float o1 = __shfl_xor_sync(sub8_mask, h1, 4, 8);
          const float o2 = __shfl_xor_sync(sub8_mask, h2, 4, 8);
          const float o3 = __shfl_xor_sync(sub8_mask, h3, 4, 8);
          if (t8 & 4) { h0 = o0 - h0; h1 = o1 - h1; h2 = o2 - h2; h3 = o3 - h3; }
          else { h0 += o0; h1 += o1; h2 += o2; h3 += o3; }
        }
        h0 *= 0.17677669529663688f;
        h1 *= 0.17677669529663688f;
        h2 *= 0.17677669529663688f;
        h3 *= 0.17677669529663688f;
        rdma_quant_e2m1_sub8(h0, h1, h2, h3, sub8_mask, h32_u16, h32_sc);
        if (g4 < q_out.valid_n4) {
          q_out.raw_q4_u16[g4] = raw_u16;
          q_out.h32_q4_u16[g4] = h32_u16;
          if (t8 == 0) {
            q_out.raw_s8[g4 >> 3] = raw_sc;
            q_out.h32_s8[g4 >> 3] = h32_sc;
          }
        }
      }
    }
    return;
  }

  // Vectorized 16-elem/thread path for QuantMode in {0, 2, 3}:
  // 2.67x faster hostReg UMA reads (uint2 __ldcv = 223 GB/s vs uint16 = 83 GB/s) + 8B/16B writes!
  const int nb16 = shard_n4 >> 2;
  const uint32_t d16_u32 = static_cast<uint32_t>(q_out.d4 >> 2);
  const size_t valid_n16 = q_out.valid_n4 >> 2;
  const int t2 = static_cast<int>(threadIdx.x) & 1;
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    const char* in_base = recv_ring + (static_cast<size_t>(slot2) * world + p) * max_bytes;
    const auto* in_q4 = reinterpret_cast<const uint2*>(in_base);
    const auto* in_s8 = reinterpret_cast<const uint8_t*>(in_base + scale_off);
    uint4* out4 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(p) * peer_stride_n4);
    const size_t p_g16_base = (static_cast<size_t>(p) * peer_stride_n4 + q_out.stripe_off4) >> 2;
    auto* raw_q4_u2 = reinterpret_cast<uint2*>(q_out.raw_q4_u16);
    auto* nv_q4_u2 = reinterpret_cast<uint2*>(q_out.nv_q4_u16);
    for (int blk = blockIdx.x * blockDim.x + threadIdx.x; blk < nb16; blk += stride) {
      const uint2 q4_8b = __ldcv(in_q4 + blk);
      const uint8_t sc_raw = __ldcv(in_s8 + blk);
      const bool need_unpack =
          (QuantMode == 0) || (QuantMode == 2) || (QuantMode == 3);
      if constexpr (QuantMode == 0 || QuantMode == 2 || QuantMode == 3) {
        (void)need_unpack;
        const float sc_q = __half2float(
            __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sc_raw), __NV_E4M3));
        const float4 v0 = rdma_unpack_e2m1x4_scaled(static_cast<uint16_t>(q4_8b.x & 0xFFFFu), sc_q);
        const float4 v1 = rdma_unpack_e2m1x4_scaled(static_cast<uint16_t>(q4_8b.x >> 16), sc_q);
        const float4 v2 = rdma_unpack_e2m1x4_scaled(static_cast<uint16_t>(q4_8b.y & 0xFFFFu), sc_q);
        const float4 v3 = rdma_unpack_e2m1x4_scaled(static_cast<uint16_t>(q4_8b.y >> 16), sc_q);
        if constexpr (QuantMode == 3) {
          if (!q_out.skip_bf16_dst) {
            const uint2 p0 = pack_f4_to_bf16x4(v0);
            const uint2 p1 = pack_f4_to_bf16x4(v1);
            const uint2 p2 = pack_f4_to_bf16x4(v2);
            const uint2 p3 = pack_f4_to_bf16x4(v3);
            out4[2 * blk + 0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            out4[2 * blk + 1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
          }
          float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
          am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
          am = fmaxf(am, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
          am = fmaxf(am, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
          const uint32_t amask = __activemask();
          am = fmaxf(am, __shfl_xor_sync(amask, am, 1, 2));
          uint8_t raw_sc = 127u;
          float inv_sc = 0.0f;
          if (am > 0.0f && isfinite(am)) {
            const uint32_t bits = __float_as_uint(am * (1.0f / 6.0f));
            int exp = static_cast<int>((bits + 0x007FFFFFu) >> 23);
            exp = max(1, min(254, exp));
            raw_sc = static_cast<uint8_t>(exp);
            inv_sc = __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
          }
          const uint32_t b0 = rdma_sm120_cvt_f32x2_e2m1x2(v0.x * inv_sc, v0.y * inv_sc);
          const uint32_t b1 = rdma_sm120_cvt_f32x2_e2m1x2(v0.z * inv_sc, v0.w * inv_sc);
          const uint32_t b2 = rdma_sm120_cvt_f32x2_e2m1x2(v1.x * inv_sc, v1.y * inv_sc);
          const uint32_t b3 = rdma_sm120_cvt_f32x2_e2m1x2(v1.z * inv_sc, v1.w * inv_sc);
          const uint32_t b4 = rdma_sm120_cvt_f32x2_e2m1x2(v2.x * inv_sc, v2.y * inv_sc);
          const uint32_t b5 = rdma_sm120_cvt_f32x2_e2m1x2(v2.z * inv_sc, v2.w * inv_sc);
          const uint32_t b6 = rdma_sm120_cvt_f32x2_e2m1x2(v3.x * inv_sc, v3.y * inv_sc);
          const uint32_t b7 = rdma_sm120_cvt_f32x2_e2m1x2(v3.z * inv_sc, v3.w * inv_sc);
          const size_t g16 = p_g16_base + static_cast<size_t>(blk);
          if (g16 < valid_n16) {
            raw_q4_u2[g16] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                        b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
            if (t2 == 0) q_out.raw_s8[g16 >> 1] = raw_sc;
            nv_q4_u2[g16] = q4_8b;
            const uint32_t g16_u32 = static_cast<uint32_t>(g16);
            const uint32_t row = g16_u32 / d16_u32;
            const uint32_t kb = g16_u32 - row * d16_u32;
            q_out.nv_sf[rdma_nvfp4_sf_offset(static_cast<int>(row), static_cast<int>(kb),
                                             q_out.kb_pad4)] = sc_raw;
          }
        } else {
          const uint2 p0 = pack_f4_to_bf16x4(v0);
          const uint2 p1 = pack_f4_to_bf16x4(v1);
          const uint2 p2 = pack_f4_to_bf16x4(v2);
          const uint2 p3 = pack_f4_to_bf16x4(v3);
          out4[2 * blk + 0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
          out4[2 * blk + 1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
          if constexpr (QuantMode == 2) {
            const size_t g16 = p_g16_base + static_cast<size_t>(blk);
            if (g16 < valid_n16) {
              nv_q4_u2[g16] = q4_8b;
              const uint32_t g16_u32 = static_cast<uint32_t>(g16);
              const uint32_t row = g16_u32 / d16_u32;
              const uint32_t kb = g16_u32 - row * d16_u32;
              q_out.nv_sf[rdma_nvfp4_sf_offset(static_cast<int>(row), static_cast<int>(kb),
                                               q_out.kb_pad4)] = sc_raw;
            }
          }
        }
      }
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

int launch_rdma_gather_fused(const void* src, void* dst, int n4, void* send_ring,
                             const void* recv_ring, uint64_t* sizes, uint64_t* doorbell,
                             const uint64_t* sent, const uint64_t* flags, uint64_t* seq, int rank,
                             int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
                             bool pdl, Stream stream, bool single_rail) {
  int pdl_i = pdl ? 1 : 0;
  dsv41_rdma_gather_fused_kernel<<<1, kCollectThreads, 0, stream>>>(
      static_cast<const float4*>(src), static_cast<float4*>(dst), n4, static_cast<char*>(send_ring),
      static_cast<const char*>(recv_ring), sizes, doorbell, sent, flags, seq, rank, world, slots,
      max_bytes, abort_word, pdl_i, single_rail ? 1 : 0);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_reduce_sum_fused_fp8(const void* src, void* dst, int n4, void* send_ring,
                                     const void* recv_ring, uint64_t* sizes, uint64_t* doorbell,
                                     const uint64_t* sent, const uint64_t* flags, uint64_t* seq,
                                     int rank, int world, int slots, uint64_t max_bytes,
                                     const uint64_t* abort_word, uint32_t* staged, bool pdl,
                                     Stream stream, bool single_rail) {
  (void)pdl;
  if (n4 <= 0 || (n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const int n_half = n4 >> 2;
  const int blocks = std::clamp((n_half + kCollectThreads - 1) / kCollectThreads, 1, 32);
  dsv41_rdma_reduce_sum_fused_fp8_kernel<<<blocks, kCollectThreads, 0, stream>>>(
      static_cast<const float4*>(src), static_cast<float4*>(dst), n4, static_cast<char*>(send_ring),
      static_cast<const char*>(recv_ring), sizes, doorbell, sent, flags, seq, rank, world, slots,
      max_bytes, abort_word, staged, single_rail ? 1 : 0);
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
                               Stream stream, int ag_lag, bool io_bf16, size_t peer_stride_n4,
                               const RdmaAgQuantOut* quant_out) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const size_t pstride = (peer_stride_n4 > 0) ? peer_stride_n4 : static_cast<size_t>(shard_n4);
  const uint64_t per = static_cast<uint64_t>(kCollectThreads) * std::max<uint32_t>(1, collect_grain);
  const uint64_t raw_b = (static_cast<uint64_t>(shard_n4) + per - 1) / per;
  const int blocks =
      static_cast<int>(std::clamp<uint64_t>(raw_b, 1, std::max<uint32_t>(1, collect_blocks)));
  int pdl_i = pdl ? 1 : 0;
  RdmaAgQuantOut qo{};
  int qmode = 0;
  if (quant_out && io_bf16) {
    qo = *quant_out;
    if (qo.raw_q4_u16 && qo.raw_s8 && qo.nv_q4_u16 && qo.nv_sf && qo.d4 > 0 && qo.kb_pad4 > 0) {
      qmode = 3;
    } else if (qo.raw_q4_u16 && qo.raw_s8 && qo.h32_q4_u16 && qo.h32_s8) {
      qmode = 1;
    } else if (qo.nv_q4_u16 && qo.nv_sf && qo.d4 > 0 && qo.kb_pad4 > 0) {
      qmode = 2;
    }
  }
  if (io_bf16) {
    if (qmode == 3) {
      dsv41_rdma_ag_collect_fp8_kernel<true, 3><<<blocks, kCollectThreads, 0, stream>>>(
          static_cast<uint2*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
          seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag, qo);
    } else if (qmode == 1) {
      dsv41_rdma_ag_collect_fp8_kernel<true, 1><<<blocks, kCollectThreads, 0, stream>>>(
          static_cast<uint2*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
          seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag, qo);
    } else if (qmode == 2) {
      dsv41_rdma_ag_collect_fp8_kernel<true, 2><<<blocks, kCollectThreads, 0, stream>>>(
          static_cast<uint2*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
          seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag, qo);
    } else {
      dsv41_rdma_ag_collect_fp8_kernel<true, 0><<<blocks, kCollectThreads, 0, stream>>>(
          static_cast<uint2*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
          seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag, qo);
    }
  } else {
    dsv41_rdma_ag_collect_fp8_kernel<false, 0><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<float4*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
        seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag, qo);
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

int launch_rdma_rs_stage_int6(const void* src, int shard_n4, void* send_ring, uint64_t* sizes,
                              uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank,
                              int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
                              uint32_t* staged, int fence_mode, int stage_blocks, bool pdl,
                              Stream stream, size_t peer_stride_n4) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const size_t pstride = (peer_stride_n4 > 0) ? peer_stride_n4 : static_cast<size_t>(shard_n4);
  const int blocks = std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, stage_blocks));
  int pdl_i = pdl ? 1 : 0;
  dsv41_rdma_rs_stage_int6_kernel<<<blocks, kStageThreads, 0, stream>>>(
      static_cast<const uint2*>(src), shard_n4, pstride, static_cast<char*>(send_ring), sizes,
      doorbell, sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_rs_collect_int6(const void* src, void* dst_shard, int shard_n4,
                                const void* recv_ring, const uint64_t* flags, const uint64_t* seq,
                                int rank, int world, int slots, uint64_t max_bytes,
                                const uint64_t* abort_word, uint32_t blocks_cap, bool pdl,
                                Stream stream, int rs_lag, size_t peer_stride_n4) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const size_t pstride = (peer_stride_n4 > 0) ? peer_stride_n4 : static_cast<size_t>(shard_n4);
  const int blocks =
      std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, static_cast<int>(blocks_cap)));
  int pdl_i = pdl ? 1 : 0;
  dsv41_rdma_rs_collect_int6_kernel<<<blocks, kCollectThreads, 0, stream>>>(
      static_cast<const uint2*>(src), static_cast<uint2*>(dst_shard), shard_n4, pstride,
      static_cast<const char*>(recv_ring), flags, seq, rank, world, slots, max_bytes, abort_word,
      pdl_i, rs_lag);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_rs_stage_nvfp4(const void* src, int shard_n4, void* send_ring, uint64_t* sizes,
                               uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank,
                               int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
                               uint32_t* staged, int fence_mode, int stage_blocks, bool pdl,
                               Stream stream, size_t peer_stride_n4) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const size_t pstride = (peer_stride_n4 > 0) ? peer_stride_n4 : static_cast<size_t>(shard_n4);
  const int blocks = std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, stage_blocks));
  int pdl_i = pdl ? 1 : 0;
  dsv41_rdma_rs_stage_nvfp4_kernel<<<blocks, kStageThreads, 0, stream>>>(
      static_cast<const uint2*>(src), shard_n4, pstride, static_cast<char*>(send_ring), sizes,
      doorbell, sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_rs_collect_nvfp4(const void* src, void* dst_shard, int shard_n4,
                                 const void* recv_ring, const uint64_t* flags, const uint64_t* seq,
                                 int rank, int world, int slots, uint64_t max_bytes,
                                 const uint64_t* abort_word, uint32_t blocks_cap, bool pdl,
                                 Stream stream, int rs_lag, size_t peer_stride_n4) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const size_t pstride = (peer_stride_n4 > 0) ? peer_stride_n4 : static_cast<size_t>(shard_n4);
  const int blocks =
      std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, static_cast<int>(blocks_cap)));
  int pdl_i = pdl ? 1 : 0;
  dsv41_rdma_rs_collect_nvfp4_kernel<<<blocks, kCollectThreads, 0, stream>>>(
      static_cast<const uint2*>(src), static_cast<uint2*>(dst_shard), shard_n4, pstride,
      static_cast<const char*>(recv_ring), flags, seq, rank, world, slots, max_bytes, abort_word,
      pdl_i, rs_lag);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_ag_stage_nvfp4(const void* src_shard, void* own_dst, int shard_n4, void* send_ring,
                               uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent,
                               uint64_t* seq, int rank, int world, int slots, uint64_t max_bytes,
                               const uint64_t* abort_word, uint32_t* staged, int fence_mode,
                               int stage_blocks, bool pdl, Stream stream) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const int blocks = std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, stage_blocks));
  int pdl_i = pdl ? 1 : 0;
  dsv41_rdma_ag_stage_nvfp4_kernel<<<blocks, kStageThreads, 0, stream>>>(
      static_cast<const uint2*>(src_shard), static_cast<uint2*>(own_dst), shard_n4,
      static_cast<char*>(send_ring), sizes, doorbell, sent, seq, rank, world, slots, max_bytes,
      abort_word, staged, fence_mode, pdl_i);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_ag_collect_nvfp4(void* dst, int shard_n4, const void* recv_ring,
                                 const uint64_t* flags, const uint64_t* seq, int rank, int world,
                                 int slots, uint64_t max_bytes, const uint64_t* abort_word,
                                 uint32_t collect_blocks, uint32_t collect_grain, bool pdl,
                                 Stream stream, int ag_lag, size_t peer_stride_n4,
                                 const RdmaAgQuantOut* quant_out) {
  if (shard_n4 <= 0 || (shard_n4 & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const size_t pstride = (peer_stride_n4 > 0) ? peer_stride_n4 : static_cast<size_t>(shard_n4);
  const uint64_t per = static_cast<uint64_t>(kCollectThreads) * std::max<uint32_t>(1, collect_grain);
  const uint64_t raw_b = (static_cast<uint64_t>(shard_n4) + per - 1) / per;
  const int blocks =
      static_cast<int>(std::clamp<uint64_t>(raw_b, 1, std::max<uint32_t>(1, collect_blocks)));
  int pdl_i = pdl ? 1 : 0;
  RdmaAgQuantOut qo{};
  int qmode = 0;
  if (quant_out) {
    qo = *quant_out;
    if (qo.raw_q4_u16 && qo.raw_s8 && qo.nv_q4_u16 && qo.nv_sf && qo.d4 > 0 && qo.kb_pad4 > 0) {
      qmode = 3;
    } else if (qo.raw_q4_u16 && qo.raw_s8 && qo.h32_q4_u16 && qo.h32_s8) {
      qmode = 1;
    } else if (qo.nv_q4_u16 && qo.nv_sf && qo.d4 > 0 && qo.kb_pad4 > 0) {
      qmode = 2;
    }
  }
  if (qmode == 3) {
    dsv41_rdma_ag_collect_nvfp4_kernel<3><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<uint2*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
        seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag, qo);
  } else if (qmode == 1) {
    dsv41_rdma_ag_collect_nvfp4_kernel<1><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<uint2*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
        seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag, qo);
  } else if (qmode == 2) {
    dsv41_rdma_ag_collect_nvfp4_kernel<2><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<uint2*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
        seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag, qo);
  } else {
    dsv41_rdma_ag_collect_nvfp4_kernel<0><<<blocks, kCollectThreads, 0, stream>>>(
        static_cast<uint2*>(dst), shard_n4, pstride, static_cast<const char*>(recv_ring), flags,
        seq, rank, world, slots, max_bytes, abort_word, pdl_i, ag_lag, qo);
  }
  return static_cast<int>(cudaGetLastError());
}

}  // namespace bf::dsv41
