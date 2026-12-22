// Device half of Blackfold's one-hop RoCEv2 RDMA AllGather ring (GB10 coherent memory + SM120/121 PDL).
// CUDA Graph capturable: stages local FP32 partial into a registered host ring slot, rings doorbell
// for the P-core libibverbs proxy thread, copies own slice early during RDMA flight, then waits for
// peer arrival flags and streams peer data out with unrolled __ldcv loads.
#include "blackfold/dsv41_rdma.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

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
                            long long own_stride4, int pdl, int bf16_wire) {
  __shared__ uint64_t s_seq;
  __shared__ int s_last;
  pdl_enter(pdl);
  const uint64_t t0 = now_ns();
  const uint64_t wire_bytes = static_cast<uint64_t>(n4) * (bf16_wire ? 8ull : 16ull);
  if (threadIdx.x == 0) {
    const uint64_t q = *seq + 1;
    const int slot = static_cast<int>(q % slots);
    if (q > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i) {
        if ((i & 1023u) == 0 && load_sys(abort_word)) break;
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
  if (bf16_wire) {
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
      if ((i & 1023u) == 0 && load_sys(abort_word)) break;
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
                                  int bf16_wire) {
  pdl_enter(pdl);
  const uint64_t q = *seq;
  const int slot = static_cast<int>(q % slots);
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot) * world + threadIdx.x) < q;
         ++i) {
      if ((i & 1023u) == 0 && load_sys(abort_word)) break;
    }
  }
  __syncthreads();
  const uint64_t t2 = now_ns();
  const int stride = gridDim.x * blockDim.x;
  if (bf16_wire) {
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
__global__ void __launch_bounds__(kStageThreads)
    dsv41_rdma_rs_stage_bf16_kernel(const float4* __restrict__ src, int shard_n4, char* send_ring,
                                    uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent,
                                    uint64_t* seq, int rank, int world, int slots,
                                    uint64_t max_bytes, const uint64_t* abort_word,
                                    uint32_t* staged, int fence_mode, int pdl) {
  __shared__ uint64_t s_seq;
  __shared__ int s_last;
  pdl_enter(pdl);
  const uint64_t wire_meta = kRdmaScatterFlag | (static_cast<uint64_t>(shard_n4) * 8ull);
  if (threadIdx.x == 0) {
    const uint64_t q = *seq + 1;
    const int slot = static_cast<int>(q % slots);
    if (q > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot) + slots < q; ++i) {
        if ((i & 1023u) == 0 && load_sys(abort_word)) break;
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
    const float4* s_in = src + static_cast<size_t>(p) * shard_n4;
    auto* s_out = reinterpret_cast<uint2*>(
        send_ring + (static_cast<size_t>(slot) * world + p) * max_bytes);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
      s_out[i] = pack_f4_to_bf16x4(s_in[i]);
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
// Waits for RS arrival (q1), reduces own shard + all peers' shards in FP32 -> writes dst[rank],
// simultaneously packs reduced shard as BF16 into send_ring[slot2, rank], rings doorbell (q2)!
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_rs_collect_ag_stage_bf16_kernel(
        const float4* __restrict__ src, float4* __restrict__ dst, int shard_n4,
        const char* recv_ring, char* send_ring, const uint64_t* flags, uint64_t* sizes,
        uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank, int world, int slots,
        uint64_t max_bytes, const uint64_t* abort_word, uint32_t* staged, int fence_mode, int pdl) {
  __shared__ uint64_t s_q1;
  __shared__ int s_last;
  pdl_enter(pdl);
  if (threadIdx.x == 0) {
    const uint64_t q1 = *seq;
    const uint64_t q2 = q1 + 1;
    const int slot2 = static_cast<int>(q2 % slots);
    if (q2 > static_cast<uint64_t>(slots)) {
      for (uint32_t i = 1; load_sys(sent + slot2) + slots < q2; ++i) {
        if ((i & 1023u) == 0 && load_sys(abort_word)) break;
      }
    }
    s_q1 = q1;
    if (fence_mode && blockIdx.x == 0) {
      store_relaxed_sys(sizes + slot2, static_cast<uint64_t>(shard_n4) * 8ull);
    }
  }
  __syncthreads();
  const uint64_t q1 = s_q1;
  const uint64_t q2 = q1 + 1;
  const int slot1 = static_cast<int>(q1 % slots);
  const int slot2 = static_cast<int>(q2 % slots);
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot1) * world + threadIdx.x) < q1;
         ++i) {
      if ((i & 1023u) == 0 && load_sys(abort_word)) break;
    }
  }
  __syncthreads();

  const float4* own_in = src + static_cast<size_t>(rank) * shard_n4;
  float4* own_out = dst + static_cast<size_t>(rank) * shard_n4;
  auto* ag_send = reinterpret_cast<uint2*>(
      send_ring + (static_cast<size_t>(slot2) * world + rank) * max_bytes);
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
    float4 acc = own_in[i];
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
    own_out[i] = acc;
    ag_send[i] = pack_f4_to_bf16x4(acc);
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

// Phase 2 Collect: unpack peers' reduced shards (BF16) -> FP32 directly into dst[p * shard_n4].
__global__ void __launch_bounds__(kCollectThreads)
    dsv41_rdma_ag_collect_bf16_kernel(float4* __restrict__ dst, int shard_n4,
                                      const char* recv_ring, const uint64_t* flags,
                                      const uint64_t* seq, int rank, int world, int slots,
                                      uint64_t max_bytes, const uint64_t* abort_word, int pdl) {
  pdl_enter(pdl);
  const uint64_t q2 = *seq;
  const int slot2 = static_cast<int>(q2 % slots);
  if (threadIdx.x < world && threadIdx.x != rank) {
    for (uint32_t i = 1; load_sys(flags + static_cast<size_t>(slot2) * world + threadIdx.x) < q2;
         ++i) {
      if ((i & 1023u) == 0 && load_sys(abort_word)) break;
    }
  }
  __syncthreads();
  const int stride = gridDim.x * blockDim.x;
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    const auto* in = reinterpret_cast<const uint2*>(
        recv_ring + (static_cast<size_t>(slot2) * world + p) * max_bytes);
    float4* out = dst + static_cast<size_t>(p) * shard_n4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_n4; i += stride) {
      out[i] = unpack_bf16x4_to_f4(__ldcv(in + i));
    }
  }
}

}  // namespace

int launch_rdma_stage(const void* src, int n4, void* send_ring, uint64_t* sizes, uint64_t* doorbell,
                      const uint64_t* sent, uint64_t* seq, int rank, int world, int slots,
                      uint64_t max_bytes, uint64_t* probe, const uint64_t* abort_word,
                      uint32_t* staged, int fence_mode, void* own_dst, int own_row4,
                      int64_t own_stride4, int stage_blocks, bool pdl, Stream stream,
                      bool bf16_wire) {
  const int blocks = std::clamp((n4 + 1023) / 1024, 1, std::max(1, stage_blocks));
  int pdl_i = pdl ? 1 : 0;
  int bf16_i = bf16_wire ? 1 : 0;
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
        pdl_i, bf16_i);
    return static_cast<int>(ce);
  }
  dsv41_rdma_stage_kernel<<<blocks, kStageThreads, 0, stream>>>(
      static_cast<const float4*>(src), n4, static_cast<char*>(send_ring), sizes, doorbell, sent,
      seq, rank, world, slots, max_bytes, probe, abort_word, staged, fence_mode,
      static_cast<float4*>(own_dst), own_row4, stride4_ll, pdl_i, bf16_i);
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
                            uint32_t collect_grain, bool pdl, Stream stream, bool bf16_wire) {
  (void)unroll;
  const uint64_t per = static_cast<uint64_t>(kCollectThreads) * std::max<uint32_t>(1, collect_grain);
  const uint64_t raw_b = (static_cast<uint64_t>(n4) + per - 1) / per;
  const int blocks =
      static_cast<int>(std::clamp<uint64_t>(raw_b, 1, std::max<uint32_t>(1, collect_blocks)));
  int pdl_i = pdl ? 1 : 0;
  int bf16_i = bf16_wire ? 1 : 0;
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
        slots, max_bytes, probe, abort_word, pdl_i, bf16_i);
    return static_cast<int>(ce);
  }
  dsv41_rdma_collect_sum_kernel<<<blocks, kCollectThreads, 0, stream>>>(
      static_cast<const float4*>(own), static_cast<float4*>(dst), n4,
      static_cast<const char*>(recv_ring), flags, seq, rank, world, slots, max_bytes, probe,
      abort_word, pdl_i, bf16_i);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_rs_stage_bf16(const void* src, int shard_n4, void* send_ring, uint64_t* sizes,
                              uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank,
                              int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
                              uint32_t* staged, int fence_mode, int stage_blocks, bool pdl,
                              Stream stream) {
  const int blocks = std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, stage_blocks));
  int pdl_i = pdl ? 1 : 0;
  dsv41_rdma_rs_stage_bf16_kernel<<<blocks, kStageThreads, 0, stream>>>(
      static_cast<const float4*>(src), shard_n4, static_cast<char*>(send_ring), sizes, doorbell,
      sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_rs_collect_ag_stage_bf16(const void* src, void* dst, int shard_n4,
                                         const void* recv_ring, void* send_ring,
                                         const uint64_t* flags, uint64_t* sizes,
                                         uint64_t* doorbell, const uint64_t* sent, uint64_t* seq,
                                         int rank, int world, int slots, uint64_t max_bytes,
                                         const uint64_t* abort_word, uint32_t* staged,
                                         int fence_mode, uint32_t blocks_cap, bool pdl,
                                         Stream stream) {
  const int blocks =
      std::clamp((shard_n4 + 1023) / 1024, 1, std::max(1, static_cast<int>(blocks_cap)));
  int pdl_i = pdl ? 1 : 0;
  dsv41_rdma_rs_collect_ag_stage_bf16_kernel<<<blocks, kCollectThreads, 0, stream>>>(
      static_cast<const float4*>(src), static_cast<float4*>(dst), shard_n4,
      static_cast<const char*>(recv_ring), static_cast<char*>(send_ring), flags, sizes, doorbell,
      sent, seq, rank, world, slots, max_bytes, abort_word, staged, fence_mode, pdl_i);
  return static_cast<int>(cudaGetLastError());
}

int launch_rdma_ag_collect_bf16(void* dst, int shard_n4, const void* recv_ring,
                                const uint64_t* flags, const uint64_t* seq, int rank, int world,
                                int slots, uint64_t max_bytes, const uint64_t* abort_word,
                                uint32_t collect_blocks, uint32_t collect_grain, bool pdl,
                                Stream stream) {
  const uint64_t per = static_cast<uint64_t>(kCollectThreads) * std::max<uint32_t>(1, collect_grain);
  const uint64_t raw_b = (static_cast<uint64_t>(shard_n4) + per - 1) / per;
  const int blocks =
      static_cast<int>(std::clamp<uint64_t>(raw_b, 1, std::max<uint32_t>(1, collect_blocks)));
  int pdl_i = pdl ? 1 : 0;
  dsv41_rdma_ag_collect_bf16_kernel<<<blocks, kCollectThreads, 0, stream>>>(
      static_cast<float4*>(dst), shard_n4, static_cast<const char*>(recv_ring), flags, seq, rank,
      world, slots, max_bytes, abort_word, pdl_i);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace bf::dsv41
