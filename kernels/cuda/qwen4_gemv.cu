// Multi-row warp GEMV for Qwen4 dense projections: BF16, MXFP8 (OCP MX, UE8M0 group 32),
// ModelOpt NVFP4 (E4M3 group 16 + FP32 global scale) and W8A16 (INT8 + FP32 row scale).
//
// Bandwidth layout (sm_120a / sm_121a): one warp per output column, grid-stride over columns with
// a grid sized to the resident CTA count; every lane streams 16-byte weight chunks
// (ld.global.nc.L1::no_allocate, kGemvUnroll chunks in flight) and reads the activation rows from
// shared memory, staged once per CTA.  Weight lines for the first column are prefetched to L2
// before the programmatic-dependent-launch wait.  Batch invariant: see row_dot in qwen4_ops.cuh.
#include <atomic>
#include <cstdlib>

#include "blackfold/qwen4_kernels.hpp"
#include "qwen4_ops.cuh"

namespace bf::qwen4 {
namespace {

using namespace dev;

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
    row_dot<FMT, MR, 1, kWarp, kGemvUnroll>(xr, xvec, wr, sr, K, lane, acc);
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

// Resident CTAs per SM for one kernel instance at the largest activation stage (cached).
template <int FMT, int MR>
int gemv_ctas_per_sm() {
  static std::atomic<int> cached{0};
  int v = cached.load(std::memory_order_relaxed);
  if (v > 0) return v;
  int occ = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gemv_kernel<FMT, MR>, kGemvThreads, kMaxSmemX) !=
          cudaSuccess ||
      occ <= 0)
    occ = 2;
  cached.store(occ, std::memory_order_relaxed);
  return occ;
}

template <int FMT, int MR>
int gemv_launch(const uint16_t* x, const uint8_t* w, const uint8_t* s, const float* rs, float gs, uint16_t* y,
                float* yf, int rows, int n, int k, Stream stream) {
  const long long stage = static_cast<long long>(MR) * ((k + 7) & ~7) * 2;
  const int use_smem = stage <= kMaxSmemX ? 1 : 0;
  const long long need = (n + kGemvWarps - 1) / kGemvWarps;
  const long long cap = static_cast<long long>(sm_count()) * gemv_ctas_per_sm<FMT, MR>();
  const dim3 grid(static_cast<unsigned>(need < cap ? need : cap), static_cast<unsigned>((rows + MR - 1) / MR));
  return static_cast<int>(launch_maybe_pdl(gemv_kernel<FMT, MR>, grid, dim3(kGemvThreads),
                                           use_smem ? static_cast<size_t>(stage) : 0u, stream, x, w, s, rs, gs, y,
                                           yf, rows, n, k, use_smem));
}

template <int FMT>
int gemv_dispatch(const uint16_t* x, const uint8_t* w, const uint8_t* s, const float* rs, float gs, uint16_t* y,
                  float* yf, int rows, int n, int k, Stream stream) {
  if (rows <= 0 || n <= 0 || k <= 0 || !x || !w || !y) return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kMXFP8 && ((k % 32) != 0 || !s)) return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kNVFP4 && ((k % 16) != 0 || !s)) return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kW8A16 && !rs) return static_cast<int>(cudaErrorInvalidValue);
  int err;
  if (rows == 1) err = gemv_launch<FMT, 1>(x, w, s, rs, gs, y, yf, rows, n, k, stream);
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
