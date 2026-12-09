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
  const long long tiles = (n + 15) / 16;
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

int launch_quantize_w8a16(const uint16_t* w, int8_t* q, float* row_scale, int n, int k, Stream stream) {
  if (!w || !q || !row_scale || n <= 0 || k <= 0) return static_cast<int>(cudaErrorInvalidValue);
  quantize_w8a16_kernel<<<static_cast<unsigned>((n + 7) / 8), 256, 0, stream>>>(w, q, row_scale, n, k);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace bf::qwen4
