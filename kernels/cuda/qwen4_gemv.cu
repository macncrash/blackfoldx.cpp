// Multi-row warp GEMV for Qwen4 dense projections: BF16, MXFP8 (OCP MX, UE8M0 group 32),
// ModelOpt NVFP4 (E4M3 group 16 + FP32 global scale) and W8A16 (INT8 + FP32 row scale).
//
// Default path (gemv_tc_kernel): mma.sync m16n8k16 BF16 tensor-core tiles of 16 output columns x 8
// activation rows with a deterministic in-CTA + thread-block-cluster split of K (see below and the
// fragment notes in qwen4_ops.cuh).  Shapes it does not cover (K % 16 != 0, NVFP4 / MXFP8 K % 32
// != 0, unaligned weights) and BLACKFOLD_TC=0 use the scalar warp kernel below.
//
// Scalar layout (sm_120a / sm_121a): one warp per output column, grid-stride over columns with
// a grid sized to the resident CTA count; every lane streams 16-byte weight chunks
// (ld.global.nc.L1::no_allocate, kGemvUnroll chunks in flight) and reads the activation rows from
// shared memory, staged once per CTA.  Weight lines for the first column are prefetched to L2
// before the programmatic-dependent-launch wait.  Batch invariant: see row_dot in qwen4_ops.cuh.
#include <cooperative_groups.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "blackfold/qwen4_kernels.hpp"
#include "qwen4_ops.cuh"

namespace bf::qwen4 {
namespace {

using namespace dev;
namespace cg = cooperative_groups;

constexpr int kGemvWarps = 8;
constexpr int kGemvThreads = kGemvWarps * kWarp;
constexpr int kGemvUnroll = 4;

template <int FMT, int MR>
__global__ void __launch_bounds__(kGemvThreads)
    gemv_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
                const float* __restrict__ row_scale, float global_scale, uint16_t* __restrict__ y,
                float* __restrict__ y_f32, int rows, int N, int K, int use_smem) {
  extern __shared__ uint4 smem_x4[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nstride = static_cast<int>(gridDim.x) * kGemvWarps;
  const int r0 = blockIdx.y * MR;
  const int mr = min(MR, rows - r0);
  const long long wrow = weight_row_bytes(FMT, K), srow = scale_row_bytes(FMT, K);
  int n = blockIdx.x * kGemvWarps + warp;

  // Weights never depend on upstream kernels: start pulling this warp's first row into L2.
  if (n < N) {
    for (long long b = static_cast<long long>(lane) * 128; b < wrow; b += 32 * 128) prefetch_l2(w + n * wrow + b);
  }
  pdl_wait();
  pdl_trigger();

  const uint16_t* xb = x + static_cast<long long>(r0) * K;
  const uint16_t* xr[MR];
  bool xvec;
  if (use_smem) {
    uint16_t* sx = reinterpret_cast<uint16_t*>(smem_x4);
    const int ldk = (K + 7) & ~7;
    stage_rows(sx, xb, K, mr, K);
#pragma unroll
    for (int m = 0; m < MR; ++m) xr[m] = sx + static_cast<long long>(m < mr ? m : mr - 1) * ldk;
    xvec = true;
  } else {
#pragma unroll
    for (int m = 0; m < MR; ++m) xr[m] = xb + static_cast<long long>(m < mr ? m : mr - 1) * K;
    xvec = aligned_to(xb, 16) && (K & 7) == 0;
  }

  for (; n < N; n += nstride) {
    float acc[1][MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) acc[0][m] = 0.0f;
    const uint8_t* const wr[1] = {w + n * wrow};
    const uint8_t* const sr[1] = {s ? s + n * srow : nullptr};
    constexpr int kUnroll = (MR >= 8 ? 2 : kGemvUnroll);
    row_dot<FMT, MR, 1, kWarp, kUnroll>(xr, xvec, wr, sr, K, lane, acc);
#pragma unroll
    for (int m = 0; m < MR; ++m) acc[0][m] = group_sum<kWarp>(acc[0][m]);
    if constexpr (FMT == kNVFP4) {
#pragma unroll
      for (int m = 0; m < MR; ++m) acc[0][m] = __fmul_rn(acc[0][m], global_scale);
    } else if constexpr (FMT == kW8A16) {
      const float rs = __ldg(row_scale + n);
#pragma unroll
      for (int m = 0; m < MR; ++m) acc[0][m] = __fmul_rn(acc[0][m], rs);
    }
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        if (m < mr) {
          const long long at = static_cast<long long>(r0 + m) * N + n;
          y[at] = f2bf(acc[0][m]);
          if (y_f32) y_f32[at] = acc[0][m];
        }
      }
    }
  }
}

// Resident CTAs per SM for one kernel instance at a given dynamic shared memory size.
template <int FMT, int MR>
int gemv_ctas_per_sm(size_t smem_bytes) {
  static std::atomic<int> cached[3]{{0}, {0}, {0}};
  const int b = (smem_bytes == 0) ? 0 : (smem_bytes <= 16384 ? 1 : 2);
  int v = cached[b].load(std::memory_order_relaxed);
  if (v > 0) return v;
  const size_t q = (b == 0) ? 0u : (b == 1 ? 16384u : static_cast<size_t>(kMaxSmemX));
  int occ = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gemv_kernel<FMT, MR>, kGemvThreads, q) !=
          cudaSuccess ||
      occ <= 0)
    occ = 2;
  cached[b].store(occ, std::memory_order_relaxed);
  return occ;
}

template <int FMT, int MR>
int gemv_launch(const uint16_t* x, const uint8_t* w, const uint8_t* s, const float* rs, float gs, uint16_t* y,
                float* yf, int rows, int n, int k, Stream stream) {
  const long long stage = static_cast<long long>(MR) * ((k + 7) & ~7) * 2;
  const int use_smem = stage <= kMaxSmemX ? 1 : 0;
  const size_t smem = use_smem ? static_cast<size_t>(stage) : 0u;
  const long long need = (n + kGemvWarps - 1) / kGemvWarps;
  const long long cap = static_cast<long long>(sm_count()) * gemv_ctas_per_sm<FMT, MR>(smem);
  const dim3 grid(static_cast<unsigned>(need < cap ? need : cap), static_cast<unsigned>((rows + MR - 1) / MR));
  return static_cast<int>(launch_maybe_pdl(gemv_kernel<FMT, MR>, grid, dim3(kGemvThreads),
                                           smem, stream, x, w, s, rs, gs, y,
                                           yf, rows, n, k, use_smem));
}

// ---------------------------------------------------------------------------------------------
// Tensor-core GEMV (see the m16n8k16 notes in qwen4_ops.cuh).
//
// Grid (tiles = ceil(N / 16), SK, ceil(rows / 8)); CTA = kTcWarps warps on one 16-column tile and
// one group of 8 activation rows.  The K segments are dealt round-robin to the SK * kTcWarps warps
// of a tile (warp q of CTA rank r takes segments r * kTcWarps + q + i * SK * kTcWarps), the warps
// of a CTA are summed in warp order through shared memory, and when SK > 1 the SK CTAs of a tile
// form one thread-block cluster whose rank-0 CTA sums the ranks in order through distributed
// shared memory.  SK is a function of (N, K, SM count) only.  No global scratch, no extra kernel,
// CUDA Graph capturable.
// ---------------------------------------------------------------------------------------------
constexpr int kTcWarps = 8;
constexpr int kTcThreads = kTcWarps * kWarp;
constexpr int kTcRows = 8;  // activation rows per CTA (mma N)

// Segments in flight per warp (U): NVFP4 always 2; the 1- and 2-byte formats take 4 when K has more
// than 16 segments, else 2 (fewer registers, more resident CTAs for short-K shapes).  A function of
// (FMT, K) only.  Measured on GB10 with DRAM-streamed weights.
template <int FMT>
int tc_unroll(int k) {
  if (FMT == kNVFP4) return 2;
  return (k + TcGeom<FMT>::seg_k - 1) / TcGeom<FMT>::seg_k > 16 ? 4 : 2;
}

template <int FMT, int U>
__global__ void __launch_bounds__(kTcThreads)
    gemv_tc_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
                   const float* __restrict__ row_scale, float global_scale, uint16_t* __restrict__ y,
                   float* __restrict__ y_f32, int rows, int N, int K) {
  using G = TcGeom<FMT>;
  __shared__ float red[kTcWarps * 4 * kWarp];
  __shared__ float cl[4 * kWarp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 16;
  const int sk = static_cast<int>(gridDim.y), rank = blockIdx.y;
  const int r0 = blockIdx.z * kTcRows;
  const long long wrow = weight_row_bytes(FMT, K), srow = scale_row_bytes(FMT, K);
  TcRows<1> rw;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int n = n0 + g + 8 * h;
    rw.w[0][h] = n < N ? w + static_cast<long long>(n) * wrow : nullptr;
    rw.s[0][h] = (n < N && s) ? s + static_cast<long long>(n) * srow : nullptr;
  }
  const int seg0 = rank * kTcWarps + warp, sstep = sk * kTcWarps;

  // Weights never depend on upstream kernels: pull every chunk this lane will stream (and its
  // scale bytes) toward L2 before the dependency wait, so the DRAM latency overlaps the producer.
  {
    const int nseg = (K + G::seg_k - 1) / G::seg_k;
    for (int seg = seg0, i = 0; seg < nseg && i < 16; seg += sstep, ++i) {
      const int kc = seg * G::seg_k + t * G::lane_k;
      if (kc >= K) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (rw.w[0][h]) prefetch_l2(rw.w[0][h] + G::wbytes(kc));
        if (FMT == kMXFP8 || FMT == kNVFP4) {
          if (t == 0 && rw.s[0][h]) prefetch_l2(rw.s[0][h] + (FMT == kMXFP8 ? kc >> 5 : kc >> 4));
        }
      }
    }
  }
  pdl_wait();
  pdl_trigger();

  const int r = r0 + g;
  const uint16_t* xrow = r < rows ? x + static_cast<long long>(r) * K : nullptr;
  float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  tc_tile_dot<FMT, 1, U>(rw, xrow, aligned_to(x, 16), K, seg0, sstep, t, acc);
  float v[4] = {acc[0][0], acc[0][1], acc[0][2], acc[0][3]};
  tc_reduce_warps<4>(v, red, warp, lane, kTcWarps);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (sk > 1) {  // uniform over the grid
    cg::cluster_group cluster = cg::this_cluster();
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) cl[i * kWarp + lane] = v[i];
    }
    cluster.sync();
    if (rank == 0 && warp == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float sum = cl[i * kWarp + lane];
        for (int q = 1; q < sk; ++q) sum = __fadd_rn(sum, cluster.map_shared_rank(cl, q)[i * kWarp + lane]);
        v[i] = sum;
      }
    }
    cluster.sync();  // remote shared memory stays alive until rank 0 has read it
  }
#else
  (void)cl;
#endif
  if (rank != 0 || warp != 0) return;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int n = n0 + g + 8 * (i >> 1);
    const int rr = r0 + 2 * t + (i & 1);
    if (n < N && rr < rows) {
      float val = v[i];
      if constexpr (FMT == kNVFP4) {
        val = __fmul_rn(val, global_scale);
      } else if constexpr (FMT == kW8A16) {
        val = __fmul_rn(val, __ldg(row_scale + n));
      }
      const long long at = static_cast<long long>(rr) * N + n;
      y[at] = f2bf(val);
      if (y_f32) y_f32[at] = val;
    }
  }
}

// Largest cluster size (<= 8, power of two) the device can schedule for gemv_tc_kernel; 1 when
// clusters are unavailable.  Cached per process; the value does not depend on any launch shape.
int tc_max_cluster() {
  static std::atomic<int> cached{0};
  int v = cached.load(std::memory_order_relaxed);
  if (v > 0) return v;
  v = 1;
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9) {
    for (int c = 8; c >= 2; c >>= 1) {
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(1, static_cast<unsigned>(c), 1);
      cfg.blockDim = dim3(kTcThreads);
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeClusterDimension;
      attr[0].val.clusterDim.x = 1;
      attr[0].val.clusterDim.y = static_cast<unsigned>(c);
      attr[0].val.clusterDim.z = 1;
      cfg.attrs = attr;
      cfg.numAttrs = 1;
      int clusters = 0;
      if (cudaOccupancyMaxActiveClusters(&clusters, gemv_tc_kernel<kW8A16, 4>, &cfg) == cudaSuccess && clusters > 0) {
        v = c;
        break;
      }
    }
    (void)cudaGetLastError();  // a failed query must not leak into the caller's error state
  }
  cached.store(v, std::memory_order_relaxed);
  return v;
}

// Split-K factor, a function of (FMT, N, K, SM count) only.  Split only when a warp of an
// unsplit tile would need more than two load batches (nseg > 2 * kTcWarps * U); then take the
// smallest power of two SK that brings every warp down to one batch, bounded by the cluster limit
// and by tiles * SK <= 4/3 * SMs.  Measured on GB10 (DRAM-streamed weights): beyond that, cluster
// scheduling and the cross-CTA barrier cost more than the extra parallelism returns.
template <int FMT>
int tc_split(int n, int k) {
  const int batch = kTcWarps * tc_unroll<FMT>(k);  // segments per CTA per load batch
  const long long tiles = (static_cast<long long>(n) + 15) / 16;
  const int nseg = (k + TcGeom<FMT>::seg_k - 1) / TcGeom<FMT>::seg_k;
  if (nseg <= 2 * batch) return 1;
  const int sms = sm_count();
  const long long limit = sms + sms / 3;
  const int cap = tc_max_cluster();
  int sk = 1;
  while (sk * 2 <= cap && tiles * sk * 2 <= limit && nseg > batch * sk) sk *= 2;
  return sk;
}

// Shapes the tensor-core path handles: K % 16 == 0 (NVFP4 / MXFP8: K % 32, so every weight row is
// 16-byte aligned) and a 16-byte aligned weight base.  Fixed per weight, never per row count.
template <int FMT>
bool tc_supported(const uint8_t* w, int k) {
  if (!tc_enabled()) return false;
  if ((k % 16) != 0) return false;
  if ((FMT == kNVFP4 || FMT == kMXFP8) && (k % 32) != 0) return false;
  return (reinterpret_cast<uintptr_t>(w) & 15u) == 0;
}

template <int FMT>
int gemv_tc_launch(const uint16_t* x, const uint8_t* w, const uint8_t* s, const float* rs, float gs, uint16_t* y,
                   float* yf, int rows, int n, int k, Stream stream) {
  const long long tiles = (n + 15) / 16, zb = (rows + kTcRows - 1) / kTcRows;
  if (tiles > 0x7fffffffLL || zb > 65535) return static_cast<int>(cudaErrorInvalidValue);
  const int sk = tc_split<FMT>(n, k);
  const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(sk), static_cast<unsigned>(zb));
  void (*kernel)(const uint16_t*, const uint8_t*, const uint8_t*, const float*, float, uint16_t*, float*, int, int,
                 int) = gemv_tc_kernel<FMT, 2>;
  if constexpr (FMT != kNVFP4) {
    if (tc_unroll<FMT>(k) == 4) kernel = gemv_tc_kernel<FMT, 4>;
  }
  return static_cast<int>(launch_cluster_maybe_pdl(kernel, grid, dim3(kTcThreads), static_cast<unsigned>(sk), stream,
                                                   x, w, s, rs, gs, y, yf, rows, n, k));
}

template <int FMT>
int gemv_dispatch(const uint16_t* x, const uint8_t* w, const uint8_t* s, const float* rs, float gs, uint16_t* y,
                  float* yf, int rows, int n, int k, Stream stream) {
  if (rows <= 0 || n <= 0 || k <= 0 || !x || !w || !y) return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kMXFP8 && ((k % 32) != 0 || !s)) return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kNVFP4 && ((k % 16) != 0 || !s)) return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kW8A16 && !rs) return static_cast<int>(cudaErrorInvalidValue);
  int err;
  if (tc_supported<FMT>(w, k)) err = gemv_tc_launch<FMT>(x, w, s, rs, gs, y, yf, rows, n, k, stream);
  else if (rows == 1) err = gemv_launch<FMT, 1>(x, w, s, rs, gs, y, yf, rows, n, k, stream);
  else if (rows <= 4) err = gemv_launch<FMT, 4>(x, w, s, rs, gs, y, yf, rows, n, k, stream);
  else err = gemv_launch<FMT, 8>(x, w, s, rs, gs, y, yf, rows, n, k, stream);
  return err ? err : static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------
// Fused Multi-Output Tensor-Core GEMV (up to 4 outputs sharing x [rows, K]).
// ---------------------------------------------------------------------------------------------
constexpr int kMaxMultiGemv = 4;

struct MultiGemvDesc {
  const uint8_t* w;
  const uint8_t* s;
  const float* row_scale;
  float global_scale;
  uint16_t* y;
  int N;
  int tile_start;
};

struct MultiGemvArgs {
  MultiGemvDesc desc[kMaxMultiGemv];
  int count;
};

template <int FMT, int U>
__global__ void __launch_bounds__(kTcThreads)
    gemv_tc_multi_kernel(const uint16_t* __restrict__ x, MultiGemvArgs args, int rows, int K) {
  using G = TcGeom<FMT>;
  __shared__ float red[kTcWarps * 4 * kWarp];
  __shared__ float cl[4 * kWarp];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = static_cast<int>(blockIdx.x);
  int o = 0;
#pragma unroll
  for (int i = 1; i < kMaxMultiGemv; ++i) {
    if (i < args.count && tile >= args.desc[i].tile_start) o = i;
  }
  const MultiGemvDesc& d = args.desc[o];
  const int n0 = (tile - d.tile_start) * 16;
  const int N = d.N;
  const int sk = static_cast<int>(gridDim.y), rank = blockIdx.y;
  const int r0 = blockIdx.z * kTcRows;
  const long long wrow = weight_row_bytes(FMT, K), srow = scale_row_bytes(FMT, K);
  TcRows<1> rw;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int n = n0 + g + 8 * h;
    rw.w[0][h] = n < N ? d.w + static_cast<long long>(n) * wrow : nullptr;
    rw.s[0][h] = (n < N && d.s) ? d.s + static_cast<long long>(n) * srow : nullptr;
  }
  const int seg0 = rank * kTcWarps + warp, sstep = sk * kTcWarps;

  {
    const int nseg = (K + G::seg_k - 1) / G::seg_k;
    for (int seg = seg0, i = 0; seg < nseg && i < 16; seg += sstep, ++i) {
      const int kc = seg * G::seg_k + t * G::lane_k;
      if (kc >= K) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (rw.w[0][h]) prefetch_l2(rw.w[0][h] + G::wbytes(kc));
        if (FMT == kMXFP8 || FMT == kNVFP4) {
          if (t == 0 && rw.s[0][h]) prefetch_l2(rw.s[0][h] + (FMT == kMXFP8 ? kc >> 5 : kc >> 4));
        }
      }
    }
  }
  pdl_wait();
  pdl_trigger();

  const int r = r0 + g;
  const uint16_t* xrow = r < rows ? x + static_cast<long long>(r) * K : nullptr;
  float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  tc_tile_dot<FMT, 1, U>(rw, xrow, aligned_to(x, 16), K, seg0, sstep, t, acc);
  float v[4] = {acc[0][0], acc[0][1], acc[0][2], acc[0][3]};
  tc_reduce_warps<4>(v, red, warp, lane, kTcWarps);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (sk > 1) {
    cg::cluster_group cluster = cg::this_cluster();
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) cl[i * kWarp + lane] = v[i];
    }
    cluster.sync();
    if (rank == 0 && warp == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float sum = cl[i * kWarp + lane];
        for (int q = 1; q < sk; ++q) sum = __fadd_rn(sum, cluster.map_shared_rank(cl, q)[i * kWarp + lane]);
        v[i] = sum;
      }
    }
    cluster.sync();
  }
#else
  (void)cl;
#endif
  if (rank != 0 || warp != 0) return;

  uint16_t* y = d.y;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int n = n0 + g + 8 * (i >> 1);
    const int rr = r0 + 2 * t + (i & 1);
    if (n < N && rr < rows) {
      float val = v[i];
      if constexpr (FMT == kNVFP4) {
        val = __fmul_rn(val, d.global_scale);
      } else if constexpr (FMT == kW8A16) {
        val = __fmul_rn(val, __ldg(d.row_scale + n));
      }
      y[static_cast<long long>(rr) * N + n] = f2bf(val);
    }
  }
}

template <int FMT>
int gemv_tc_multi_launch(const uint16_t* x, const MultiGemvOutput* outs, const int* idxs, int gcount, int rows, int k,
                         Stream stream) {
  // Pass 1: validate all descriptors up front before launching or falling back.
  bool all_tc = true;
  for (int i = 0; i < gcount; ++i) {
    const MultiGemvOutput& mo = outs[idxs[i]];
    const Weight& w = *mo.w;
    if (!mo.y || !w.weight || mo.n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (FMT == kMXFP8 && ((k % 32) != 0 || !w.scale)) return static_cast<int>(cudaErrorInvalidValue);
    if (FMT == kNVFP4 && ((k % 16) != 0 || !w.scale)) return static_cast<int>(cudaErrorInvalidValue);
    if (FMT == kW8A16 && !w.row_scale) return static_cast<int>(cudaErrorInvalidValue);
    if (!tc_supported<FMT>(static_cast<const uint8_t*>(w.weight), k)) all_tc = false;
  }
  if (!all_tc) {
    for (int j = 0; j < gcount; ++j) {
      const MultiGemvOutput& mj = outs[idxs[j]];
      const int rc = launch_gemv(*mj.w, x, mj.y, nullptr, rows, mj.n, k, stream);
      if (rc != 0) return rc;
    }
    return 0;
  }

  MultiGemvArgs args{};
  args.count = gcount;
  long long total_tiles = 0;
  for (int i = 0; i < gcount; ++i) {
    const MultiGemvOutput& mo = outs[idxs[i]];
    const Weight& w = *mo.w;
    const long long tcnt = (static_cast<long long>(mo.n) + 15) / 16;
    if (total_tiles + tcnt > 0x7fffffffLL) return static_cast<int>(cudaErrorInvalidValue);
    args.desc[i].w = static_cast<const uint8_t*>(w.weight);
    args.desc[i].s = w.scale;
    args.desc[i].row_scale = w.row_scale;
    args.desc[i].global_scale = w.global_scale;
    args.desc[i].y = mo.y;
    args.desc[i].N = mo.n;
    args.desc[i].tile_start = static_cast<int>(total_tiles);
    total_tiles += tcnt;
  }
  const long long zb = (static_cast<long long>(rows) + kTcRows - 1) / kTcRows;
  if (zb > 65535) return static_cast<int>(cudaErrorInvalidValue);
  const int n_eff = total_tiles > (0x7ffffff0LL / 16) ? 0x7ffffff0 : static_cast<int>(total_tiles * 16);
  const int sk = tc_split<FMT>(n_eff, k);
  const dim3 grid(static_cast<unsigned>(total_tiles), static_cast<unsigned>(sk), static_cast<unsigned>(zb));
  void (*kernel)(const uint16_t*, MultiGemvArgs, int, int) = gemv_tc_multi_kernel<FMT, 2>;
  if constexpr (FMT != kNVFP4) {
    if (tc_unroll<FMT>(k) == 4) kernel = gemv_tc_multi_kernel<FMT, 4>;
  }
  const int err = static_cast<int>(launch_cluster_maybe_pdl(kernel, grid, dim3(kTcThreads), static_cast<unsigned>(sk),
                                                            stream, x, args, rows, k));
  return err ? err : static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------
// Fused HC Up-Projection + Gated Stream Pre-Mix (eliminates [rows, streams*hidden] d_hc_up).
// One warp computes all `streams` dots for a 16-column d-tile x 8 activation rows using
// mma.sync.m16n8k16 with zero K-split, zero inter-warp sync, and zero shared memory.
// Batch invariant: every warp executes identical seg0=0, sstep=1 dot accumulation regardless of rows.
// ---------------------------------------------------------------------------------------------
template <int FMT>
__global__ void __launch_bounds__(128)
    hc_up_mix_gated_tc_kernel(const uint16_t* __restrict__ hc_low, const uint8_t* __restrict__ w,
                              const uint8_t* __restrict__ s_ptr, const float* __restrict__ row_scale,
                              float global_scale, const uint16_t* __restrict__ normed, uint16_t* __restrict__ out,
                              int rows, int hidden, int streams, int lr) {
  using G = TcGeom<FMT>;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int d0 = static_cast<int>(blockIdx.x) * 16;
  const int warps_per_cta = static_cast<int>(blockDim.x >> 5);
  const int r0 = (static_cast<int>(blockIdx.y) * warps_per_cta + warp) * kTcRows;
  const long long wrow = weight_row_bytes(FMT, lr), srow = scale_row_bytes(FMT, lr);

  // Prefetch stream 0 (and stream 1) weight rows to L2 while upstream hc_act_low drains.
  if (warp == 0) {
    const int nseg = (lr + G::seg_k - 1) / G::seg_k;
    const int pref_s = streams < 2 ? streams : 2;
    for (int s = 0; s < pref_s; ++s) {
      const long long s_off = static_cast<long long>(s) * hidden;
      for (int seg = 0; seg < nseg && seg < 8; ++seg) {
        const int kc = seg * G::seg_k + t * G::lane_k;
        if (kc >= lr) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int d = d0 + g + 8 * h;
          if (d < hidden) {
            const long long row_idx = s_off + d;
            prefetch_l2(w + row_idx * wrow + G::wbytes(kc));
            if ((FMT == kMXFP8 || FMT == kNVFP4) && t == 0 && s_ptr) {
              prefetch_l2(s_ptr + row_idx * srow + (FMT == kMXFP8 ? kc >> 5 : kc >> 4));
            }
          }
        }
      }
    }
  }
  pdl_wait();
  pdl_trigger();

  if (r0 >= rows) return;

  const int r = r0 + g;
  const uint16_t* xrow = r < rows ? hc_low + static_cast<long long>(r) * lr : nullptr;
  const bool xvec = aligned_to(hc_low, 16);

  float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int s = 0; s < streams; ++s) {
    const long long s_off = static_cast<long long>(s) * hidden;
    TcRows<1> rw;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int d = d0 + g + 8 * h;
      const long long row_idx = s_off + d;
      rw.w[0][h] = d < hidden ? w + row_idx * wrow : nullptr;
      rw.s[0][h] = (d < hidden && s_ptr) ? s_ptr + row_idx * srow : nullptr;
    }
    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    tc_tile_dot<FMT, 1, 2>(rw, xrow, xvec, lr, /*seg0=*/0, /*sstep=*/1, t, acc);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = d0 + g + 8 * (i >> 1);
      const int rr = r0 + 2 * t + (i & 1);
      if (d < hidden && rr < rows) {
        float val = acc[0][i];
        if constexpr (FMT == kNVFP4) {
          val = __fmul_rn(val, global_scale);
        } else if constexpr (FMT == kW8A16) {
          val = __fmul_rn(val, __ldg(row_scale + s_off + d));
        }
        const float up_bf = rbf(val);
        const float nv = bf2f(__ldg(normed + (static_cast<long long>(rr) * streams + s) * hidden + d));
        total[i] = __fadd_rn(total[i], rbf(__fmul_rn(rbf(hc_sigmoid(up_bf)), nv)));
      }
    }
  }

  const float fstreams = static_cast<float>(streams);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = d0 + g + 8 * (i >> 1);
    const int rr = r0 + 2 * t + (i & 1);
    if (d < hidden && rr < rows) {
      out[static_cast<long long>(rr) * hidden + d] = f2bf(rbf(__fdiv_rn(total[i], fstreams)));
    }
  }
}

template <int FMT>
int hc_up_mix_gated_dispatch(const Weight& hc_up, const uint16_t* hc_low, const uint16_t* normed, uint16_t* out,
                             int rows, int hidden, int streams, int lr, Stream stream) {
  const auto* wp = static_cast<const uint8_t*>(hc_up.weight);
  if (!wp || !hc_low || !normed || !out || rows <= 0 || hidden <= 0 || streams <= 0 || lr <= 0)
    return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kMXFP8 && !hc_up.scale) return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kNVFP4 && !hc_up.scale) return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kW8A16 && !hc_up.row_scale) return static_cast<int>(cudaErrorInvalidValue);
  if (!tc_supported<FMT>(wp, lr)) return static_cast<int>(cudaErrorNotSupported);

  const int w_cta = (rows <= 8) ? 1 : (rows <= 16 ? 2 : 4);
  const long long gx = (static_cast<long long>(hidden) + 15) / 16;
  const long long gy = (static_cast<long long>(rows) + static_cast<long long>(w_cta) * kTcRows - 1) /
                       (static_cast<long long>(w_cta) * kTcRows);
  if (gx > 0x7fffffffLL || gy > 65535) return static_cast<int>(cudaErrorInvalidValue);

  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  const dim3 block(static_cast<unsigned>(w_cta * kWarp));
  const int err = static_cast<int>(launch_maybe_pdl(hc_up_mix_gated_tc_kernel<FMT>, grid, block, 0, stream, hc_low, wp,
                                                    hc_up.scale, hc_up.row_scale, hc_up.global_scale, normed, out, rows,
                                                    hidden, streams, lr));
  return err ? err : static_cast<int>(cudaGetLastError());
}

// One warp per row: row_scale = max|w| / 127, q = clamp(rint(w / row_scale)).
__global__ void __launch_bounds__(256) quantize_w8a16_kernel(const uint16_t* __restrict__ w, int8_t* __restrict__ q,
                                                             float* __restrict__ row_scale, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (n >= N) return;
  const uint16_t* wr = w + static_cast<long long>(n) * K;
  float amax = 0.0f;
  for (int k = lane; k < K; k += kWarp) amax = fmaxf(amax, fabsf(bf2f(wr[k])));
  amax = warp_max(amax);
  const float scale = amax > 0.0f ? __fdiv_rn(amax, 127.0f) : 1.0f;
  int8_t* qr = q + static_cast<long long>(n) * K;
  for (int k = lane; k < K; k += kWarp) {
    const float v = rintf(__fdiv_rn(bf2f(wr[k]), scale));
    qr[k] = static_cast<int8_t>(static_cast<int>(fminf(fmaxf(v, -127.0f), 127.0f)));
  }
  if (lane == 0) row_scale[n] = scale;
}

// ---------------------------------------------------------------------------------------------
// Online NVFP4 quantization.
// ---------------------------------------------------------------------------------------------
constexpr int kQThreads = 256;

// Block-wide max of a non-negative value, folded into *d_amax with one atomicMax per warp (the
// float bit pattern of a non-negative float orders like an unsigned integer).
__device__ __forceinline__ void amax_commit(float v, float* d_amax) {
  v = warp_max(v);
  if ((threadIdx.x & 31) == 0 && v > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(d_amax), __float_as_uint(v));
}

// |x| with NaN mapped to 0 (fmaxf(NaN, 0) == 0).
__device__ __forceinline__ float abs_or_zero(float x) { return fmaxf(fabsf(x), 0.0f); }

__global__ void __launch_bounds__(kQThreads) amax_bf16_kernel(const uint16_t* __restrict__ w, float* d_amax,
                                                              long long count) {
  const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long nthr = static_cast<long long>(gridDim.x) * blockDim.x;
  float m = 0.0f;
  const bool vec = aligned_to(w, 16);
  const long long nvec = vec ? count / 8 : 0;
  for (long long c = tid; c < nvec; c += nthr) {
    float f[8];
    unpack_bf16x8(ld_stream16(w + c * 8), f);
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, abs_or_zero(f[i]));
  }
  for (long long i = nvec * 8 + tid; i < count; i += nthr) m = fmaxf(m, abs_or_zero(bf2f(__ldg(w + i))));
  amax_commit(m, d_amax);
}

// One 16-byte chunk (16 E4M3 values inside one 32-element UE8M0 block) per step.
__global__ void __launch_bounds__(kQThreads) amax_mxfp8_kernel(const uint8_t* __restrict__ w,
                                                               const uint8_t* __restrict__ s, float* d_amax,
                                                               long long count) {
  const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long nthr = static_cast<long long>(gridDim.x) * blockDim.x;
  const bool vec = aligned_to(w, 16);
  float m = 0.0f;
  for (long long c = tid; c < count / 16; c += nthr) {
    const uint4 v = ld_chunk(w + c * 16, 16, vec);
    const float sc = ue8m0_to_f(__ldg(s + ((c * 16) >> 5)));
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    float bm = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 p = e4m3x2_to_f2(words[i >> 1] >> (16 * (i & 1)));
      bm = fmaxf(bm, fmaxf(abs_or_zero(p.x), abs_or_zero(p.y)));
    }
    m = fmaxf(m, __fmul_rn(bm, sc));
  }
  amax_commit(m, d_amax);
}

// Encodes 16 values (one NVFP4 block) -> 8 packed bytes (low nibble = even element) + E4M3 scale.
__device__ __forceinline__ void nvfp4_encode16(const float (&v)[16], float gs, uint2& packed, uint8_t& scode) {
  float bm = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) bm = fmaxf(bm, abs_or_zero(v[i]));
  const uint32_t code = f_to_e4m3(__fdiv_rn(bm, __fmul_rn(6.0f, gs)));
  scode = static_cast<uint8_t>(code);
  const float denom = __fmul_rn(e4m3_to_f(code), gs);
  uint32_t word[2] = {0u, 0u};
  if (denom > 0.0f && denom == denom) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint32_t mag = e2m1_mag_code(__fdiv_rn(fabsf(v[i]), denom));
      const uint32_t nib = mag | ((mag != 0u && v[i] < 0.0f) ? 8u : 0u);
      word[i >> 3] |= nib << (4 * (i & 7));
    }
  }
  packed = make_uint2(word[0], word[1]);
}

// One thread per 16-element block of the flattened [n, k] matrix (k % 16 == 0, so a block never
// straddles rows and block b owns q bytes 8b .. 8b+7 and scale byte b).
__global__ void __launch_bounds__(kQThreads) quantize_nvfp4_bf16_kernel(const uint16_t* __restrict__ w,
                                                                        uint8_t* __restrict__ q,
                                                                        uint8_t* __restrict__ scale, float gs,
                                                                        long long nblocks) {
  const long long b = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  const uint16_t* src = w + b * 16;
  float v[16];
  float h0[8], h1[8];
  const bool vec = aligned_to(w, 16);
  load_bf16x8(src, vec, h0);
  load_bf16x8(src + 8, vec, h1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = h0[i];
    v[8 + i] = h1[i];
  }
  uint2 packed;
  uint8_t sc;
  nvfp4_encode16(v, gs, packed, sc);
  if (aligned_to(q, 8)) {
    *reinterpret_cast<uint2*>(q + b * 8) = packed;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) q[b * 8 + i] = static_cast<uint8_t>(((i < 4 ? packed.x : packed.y) >> (8 * (i & 3))) & 0xffu);
  }
  scale[b] = sc;
}

__global__ void __launch_bounds__(kQThreads) quantize_nvfp4_mxfp8_kernel(const uint8_t* __restrict__ w,
                                                                         const uint8_t* __restrict__ s,
                                                                         uint8_t* __restrict__ q,
                                                                         uint8_t* __restrict__ scale, float gs,
                                                                         long long nblocks) {
  const long long b = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  const uint4 raw = ld_chunk(w + b * 16, 16, aligned_to(w, 16));
  const float sx = ue8m0_to_f(__ldg(s + (b >> 1)));
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  float v[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 p = e4m3x2_to_f2(words[i >> 1] >> (16 * (i & 1)));
    v[2 * i] = __fmul_rn(p.x, sx);
    v[2 * i + 1] = __fmul_rn(p.y, sx);
  }
  uint2 packed;
  uint8_t sc;
  nvfp4_encode16(v, gs, packed, sc);
  if (aligned_to(q, 8)) {
    *reinterpret_cast<uint2*>(q + b * 8) = packed;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) q[b * 8 + i] = static_cast<uint8_t>(((i < 4 ? packed.x : packed.y) >> (8 * (i & 3))) & 0xffu);
  }
  scale[b] = sc;
}

inline unsigned stream_grid(long long work, int threads) {
  const long long need = (work + threads - 1) / threads;
  const long long cap = static_cast<long long>(sm_count()) * 8;
  return static_cast<unsigned>(need < 1 ? 1 : (need < cap ? need : cap));
}

// ---------------------------------------------------------------------------------------------
// Fused HC injection GEMV + activation (see launch_hc_fused_inject_act).
// Grid (rows, sk) with a (1, sk, 1) cluster; CTA rank r owns the 8-element chunks of
// [r * span, (r + 1) * span) of the width; thread i of a CTA takes chunks i, i + 128, ... and
// accumulates them in increasing k with fmaf; warps are combined in warp order, ranks in rank
// order.  sk and span depend on (width, device) only.
// ---------------------------------------------------------------------------------------------
constexpr int kHcInjThreads = 128;
constexpr int kHcInjWarps = kHcInjThreads / kWarp;
constexpr int kHcMaxStreams = 8;

__global__ void __launch_bounds__(kHcInjThreads)
    hc_inject_act_kernel(const uint16_t* __restrict__ normed, const uint16_t* __restrict__ wi,
                         uint16_t* __restrict__ out, int width, int streams, int span) {
  __shared__ float red[kHcInjWarps * kHcMaxStreams];
  __shared__ float cl[kHcMaxStreams];
  const int r = blockIdx.x, rank = blockIdx.y, sk = static_cast<int>(gridDim.y);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int k0 = rank * span, k1 = min(width, k0 + span);
  const bool wvec = aligned_to(wi, 16) && (width & 7) == 0;
  // Weights never depend on upstream kernels.
  for (int s = 0; s < streams; ++s)
    for (int k = k0 + tid * 64; k < k1; k += kHcInjThreads * 64) prefetch_l2(wi + static_cast<long long>(s) * width + k);
  pdl_wait();
  pdl_trigger();
  const uint16_t* xr = normed + static_cast<long long>(r) * width;
  const bool xvec = aligned_to(normed, 16) && (width & 7) == 0;
  float acc[kHcMaxStreams];
#pragma unroll
  for (int s = 0; s < kHcMaxStreams; ++s) acc[s] = 0.0f;
  for (int k = k0 + tid * 8; k < k1; k += kHcInjThreads * 8) {
    const int nk = min(8, k1 - k);
    float xf[8];
    if (nk == 8) {
      load_x8(xr + k, xvec, xf);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) xf[i] = i < nk ? bf2f(xr[k + i]) : 0.0f;
    }
#pragma unroll
    for (int s = 0; s < kHcMaxStreams; ++s) {
      if (s < streams) {
        const uint16_t* wr = wi + static_cast<long long>(s) * width + k;
        float wf[8];
        if (nk == 8) {
          load_bf16x8(wr, wvec, wf);
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) wf[i] = i < nk ? bf2f(__ldg(wr + i)) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[s] = fmaf(xf[i], wf[i], acc[s]);
      }
    }
  }
#pragma unroll
  for (int s = 0; s < kHcMaxStreams; ++s) {
    const float v = warp_sum(acc[s]);
    if (lane == 0) red[warp * kHcMaxStreams + s] = v;
  }
  __syncthreads();
  float part = 0.0f;
  if (tid < streams) {
    part = red[tid];
    for (int w = 1; w < kHcInjWarps; ++w) part = __fadd_rn(part, red[w * kHcMaxStreams + tid]);
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (sk > 1) {  // uniform over the grid
    cg::cluster_group cluster = cg::this_cluster();
    if (tid < streams) cl[tid] = part;
    cluster.sync();
    if (rank == 0 && tid < streams) {
      float sum = cl[tid];
      for (int q = 1; q < sk; ++q) sum = __fadd_rn(sum, cluster.map_shared_rank(cl, q)[tid]);
      part = sum;
    }
    cluster.sync();
  }
#else
  (void)cl;
  (void)sk;
#endif
  if (rank != 0 || tid >= streams) return;
  const float raw = bf2f(f2bf(part));  // the BF16 GEMV output
  const float divided = rbf(__fdiv_rn(raw, static_cast<float>(streams)));
  out[static_cast<long long>(r) * streams + tid] = f2bf(__fmul_rn(2.0f, rbf(hc_sigmoid(divided))));
}

std::atomic<int> g_pdl_state{-1};  // -1 unknown, 0 off, 1 on

}  // namespace

void set_pdl_enabled(bool enabled) { g_pdl_state.store(enabled ? 1 : 0, std::memory_order_relaxed); }

bool pdl_enabled() {
  int st = g_pdl_state.load(std::memory_order_relaxed);
  if (st < 0) {
    int dev = 0, major = 0;
    const char* env = std::getenv("BLACKFOLD_PDL");
    const bool env_off = env && env[0] == '0';
    const bool ok = cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
    st = (!env_off && ok && major >= 9) ? 1 : 0;
    int expected = -1;
    if (!g_pdl_state.compare_exchange_strong(expected, st, std::memory_order_relaxed)) st = expected;
  }
  return st == 1;
}

int launch_gemv_bf16(const uint16_t* x, const uint16_t* w, uint16_t* y, float* y_f32, int rows, int n, int k,
                     Stream stream) {
  return gemv_dispatch<kBF16>(x, reinterpret_cast<const uint8_t*>(w), nullptr, nullptr, 1.0f, y, y_f32, rows, n, k,
                              stream);
}

int launch_gemv_mxfp8(const uint16_t* x, const uint8_t* w, const uint8_t* scale, uint16_t* y, float* y_f32,
                      int rows, int n, int k, Stream stream) {
  return gemv_dispatch<kMXFP8>(x, w, scale, nullptr, 1.0f, y, y_f32, rows, n, k, stream);
}

int launch_gemv_nvfp4(const uint16_t* x, const uint8_t* w, const uint8_t* scale, float global_scale, uint16_t* y,
                      float* y_f32, int rows, int n, int k, Stream stream) {
  return gemv_dispatch<kNVFP4>(x, w, scale, nullptr, global_scale, y, y_f32, rows, n, k, stream);
}

int launch_gemv_w8a16(const uint16_t* x, const int8_t* w, const float* row_scale, uint16_t* y, float* y_f32,
                      int rows, int n, int k, Stream stream) {
  return gemv_dispatch<kW8A16>(x, reinterpret_cast<const uint8_t*>(w), nullptr, row_scale, 1.0f, y, y_f32, rows, n, k,
                               stream);
}

int launch_gemv(const Weight& w, const uint16_t* x, uint16_t* y, float* y_f32, int rows, int n, int k,
                Stream stream) {
  switch (w.format) {
    case WeightFormat::BF16:
      return launch_gemv_bf16(x, static_cast<const uint16_t*>(w.weight), y, y_f32, rows, n, k, stream);
    case WeightFormat::MXFP8:
      return launch_gemv_mxfp8(x, static_cast<const uint8_t*>(w.weight), w.scale, y, y_f32, rows, n, k, stream);
    case WeightFormat::NVFP4:
      return launch_gemv_nvfp4(x, static_cast<const uint8_t*>(w.weight), w.scale, w.global_scale, y, y_f32, rows, n,
                               k, stream);
    case WeightFormat::W8A16:
      return launch_gemv_w8a16(x, static_cast<const int8_t*>(w.weight), w.row_scale, y, y_f32, rows, n, k, stream);
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

int launch_gemv_multi(const uint16_t* x, const MultiGemvOutput* outs, int count, int rows, int k, Stream stream) {
  if (!x || !outs || count <= 0 || count > kMaxMultiGemv || rows <= 0 || k <= 0)
    return static_cast<int>(cudaErrorInvalidValue);
  for (int i = 0; i < count; ++i) {
    if (!outs[i].w || !outs[i].y || outs[i].n <= 0) return static_cast<int>(cudaErrorInvalidValue);
  }
  static const bool disable_multi = [] {
    const char* env = std::getenv("BLACKFOLD_NO_MULTI_GEMV");
    return env && env[0] == '1';
  }();
  if (count == 1 || disable_multi || !tc_enabled()) {
    for (int i = 0; i < count; ++i) {
      const int rc = launch_gemv(*outs[i].w, x, outs[i].y, nullptr, rows, outs[i].n, k, stream);
      if (rc != 0) return rc;
    }
    return 0;
  }

  // Group outputs sharing the same WeightFormat into one fused tensor-core launch each.
  bool handled[kMaxMultiGemv] = {false, false, false, false};
  for (int i = 0; i < count; ++i) {
    if (handled[i]) continue;
    const WeightFormat fmt = outs[i].w->format;
    int group[kMaxMultiGemv];
    int gcount = 0;
    for (int j = i; j < count; ++j) {
      if (!handled[j] && outs[j].w->format == fmt) {
        group[gcount++] = j;
        handled[j] = true;
      }
    }
    if (gcount == 1) {
      const MultiGemvOutput& mo = outs[group[0]];
      const int rc = launch_gemv(*mo.w, x, mo.y, nullptr, rows, mo.n, k, stream);
      if (rc != 0) return rc;
      continue;
    }
    int rc = static_cast<int>(cudaErrorInvalidValue);
    switch (fmt) {
      case WeightFormat::BF16:
        rc = gemv_tc_multi_launch<kBF16>(x, outs, group, gcount, rows, k, stream);
        break;
      case WeightFormat::MXFP8:
        rc = gemv_tc_multi_launch<kMXFP8>(x, outs, group, gcount, rows, k, stream);
        break;
      case WeightFormat::NVFP4:
        rc = gemv_tc_multi_launch<kNVFP4>(x, outs, group, gcount, rows, k, stream);
        break;
      case WeightFormat::W8A16:
        rc = gemv_tc_multi_launch<kW8A16>(x, outs, group, gcount, rows, k, stream);
        break;
    }
    if (rc != 0) return rc;
  }
  return 0;
}

bool can_hc_up_mix_gated(const Weight& hc_up, int lr) {
  static const bool disable_fuse_hc = [] {
    const char* env = std::getenv("BLACKFOLD_NO_FUSE_HC");
    return env && env[0] == '1';
  }();
  if (disable_fuse_hc || !hc_up.weight || lr <= 0) return false;
  const auto* wp = static_cast<const uint8_t*>(hc_up.weight);
  switch (hc_up.format) {
    case WeightFormat::BF16:
      return tc_supported<kBF16>(wp, lr);
    case WeightFormat::MXFP8:
      return hc_up.scale != nullptr && tc_supported<kMXFP8>(wp, lr);
    case WeightFormat::NVFP4:
      return hc_up.scale != nullptr && tc_supported<kNVFP4>(wp, lr);
    case WeightFormat::W8A16:
      return hc_up.row_scale != nullptr && tc_supported<kW8A16>(wp, lr);
  }
  return false;
}

int launch_hc_up_mix_gated(const Weight& hc_up, const uint16_t* hc_low, const uint16_t* normed, uint16_t* out,
                           int rows, int hidden, int streams, int lr, Stream stream) {
  switch (hc_up.format) {
    case WeightFormat::BF16:
      return hc_up_mix_gated_dispatch<kBF16>(hc_up, hc_low, normed, out, rows, hidden, streams, lr, stream);
    case WeightFormat::MXFP8:
      return hc_up_mix_gated_dispatch<kMXFP8>(hc_up, hc_low, normed, out, rows, hidden, streams, lr, stream);
    case WeightFormat::NVFP4:
      return hc_up_mix_gated_dispatch<kNVFP4>(hc_up, hc_low, normed, out, rows, hidden, streams, lr, stream);
    case WeightFormat::W8A16:
      return hc_up_mix_gated_dispatch<kW8A16>(hc_up, hc_low, normed, out, rows, hidden, streams, lr, stream);
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

int launch_quantize_w8a16(const uint16_t* w, int8_t* q, float* row_scale, int n, int k, Stream stream) {
  if (!w || !q || !row_scale || n <= 0 || k <= 0) return static_cast<int>(cudaErrorInvalidValue);
  quantize_w8a16_kernel<<<static_cast<unsigned>((n + 7) / 8), 256, 0, stream>>>(w, q, row_scale, n, k);
  return static_cast<int>(cudaGetLastError());
}

int launch_amax_bf16(const uint16_t* w, float* d_amax, long long count, Stream stream) {
  if (!w || !d_amax || count <= 0) return static_cast<int>(cudaErrorInvalidValue);
  amax_bf16_kernel<<<stream_grid((count + 7) / 8, kQThreads), kQThreads, 0, stream>>>(w, d_amax, count);
  return static_cast<int>(cudaGetLastError());
}

int launch_amax_mxfp8(const uint8_t* w, const uint8_t* scale, float* d_amax, int n, int k, Stream stream) {
  if (!w || !scale || !d_amax || n <= 0 || k <= 0 || (k % 32) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const long long count = static_cast<long long>(n) * k;
  amax_mxfp8_kernel<<<stream_grid(count / 16, kQThreads), kQThreads, 0, stream>>>(w, scale, d_amax, count);
  return static_cast<int>(cudaGetLastError());
}

int launch_quantize_nvfp4_bf16(const uint16_t* w, uint8_t* q, uint8_t* scale, float global_scale, int n, int k,
                               Stream stream) {
  if (!w || !q || !scale || n <= 0 || k <= 0 || (k % 16) != 0 || !(global_scale > 0.0f))
    return static_cast<int>(cudaErrorInvalidValue);
  const long long nb = static_cast<long long>(n) * (k / 16);
  quantize_nvfp4_bf16_kernel<<<static_cast<unsigned>((nb + kQThreads - 1) / kQThreads), kQThreads, 0, stream>>>(
      w, q, scale, global_scale, nb);
  return static_cast<int>(cudaGetLastError());
}

int launch_quantize_nvfp4_mxfp8(const uint8_t* w_fp8, const uint8_t* s_ue8m0, uint8_t* q, uint8_t* scale,
                                float global_scale, int n, int k, Stream stream) {
  if (!w_fp8 || !s_ue8m0 || !q || !scale || n <= 0 || k <= 0 || (k % 32) != 0 || !(global_scale > 0.0f))
    return static_cast<int>(cudaErrorInvalidValue);
  const long long nb = static_cast<long long>(n) * (k / 16);
  quantize_nvfp4_mxfp8_kernel<<<static_cast<unsigned>((nb + kQThreads - 1) / kQThreads), kQThreads, 0, stream>>>(
      w_fp8, s_ue8m0, q, scale, global_scale, nb);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc_fused_inject_act(const uint16_t* normed, const uint16_t* inject_w_bf16, uint16_t* inj_out, int rows,
                               int width, int streams, Stream stream) {
  if (!normed || !inject_w_bf16 || !inj_out || rows <= 0 || width <= 0 || streams <= 0 || streams > kHcMaxStreams)
    return static_cast<int>(cudaErrorInvalidValue);
  // Split: ~1024 elements (one 8-wide chunk per thread) per CTA, capped by the cluster limit.
  int sk = 1;
  const int cap = tc_max_cluster();
  while (sk * 2 <= cap && static_cast<long long>(width) > static_cast<long long>(sk) * kHcInjThreads * 8) sk *= 2;
  const int span = (((width + sk - 1) / sk) + 7) & ~7;
  return static_cast<int>(launch_cluster_maybe_pdl(hc_inject_act_kernel, dim3(static_cast<unsigned>(rows),
                                                                               static_cast<unsigned>(sk)),
                                                   dim3(kHcInjThreads), static_cast<unsigned>(sk), stream, normed,
                                                   inject_w_bf16, inj_out, width, streams, span));
}

}  // namespace bf::qwen4
