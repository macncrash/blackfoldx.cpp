// Multi-row warp GEMV for Qwen4 dense projections: BF16, MXFP8 (OCP MX, UE8M0 group 32) and
// ModelOpt NVFP4 (E4M3 group 16 + FP32 global scale).  Batch invariant: see warp_dot.
#include "blackfold/qwen4_kernels.hpp"
#include "qwen4_ops.cuh"

namespace bf::qwen4 {
namespace {

using namespace dev;

constexpr int kGemvWarps = 8;
constexpr int kGemvThreads = kGemvWarps * kWarp;

template <int FMT, int MR>
__global__ void __launch_bounds__(kGemvThreads)
    gemv_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
                float global_scale, uint16_t* __restrict__ y, float* __restrict__ y_f32, int rows, int N, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * kGemvWarps + warp;
  if (n >= N) return;  // whole warp exits together
  const int r0 = blockIdx.y * MR;
  const int mr = min(MR, rows - r0);
  const long long wrow = weight_row_bytes(FMT, K), srow = scale_row_bytes(FMT, K);
  float acc[MR];
#pragma unroll
  for (int m = 0; m < MR; ++m) acc[m] = 0.0f;
  warp_dot<FMT, MR>(x + static_cast<long long>(r0) * K, K, mr, w + n * wrow, s ? s + n * srow : nullptr, K, lane,
                    acc);
  if constexpr (FMT == kNVFP4) {
#pragma unroll
    for (int m = 0; m < MR; ++m) acc[m] = __fmul_rn(acc[m], global_scale);
  }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < MR; ++m) {
      if (m < mr) {
        const long long at = static_cast<long long>(r0 + m) * N + n;
        y[at] = f2bf(acc[m]);
        if (y_f32) y_f32[at] = acc[m];
      }
    }
  }
}

template <int FMT, int MR>
void gemv_launch(const uint16_t* x, const uint8_t* w, const uint8_t* s, float gs, uint16_t* y, float* yf, int rows,
                 int n, int k, Stream stream) {
  const dim3 grid(static_cast<unsigned>((n + kGemvWarps - 1) / kGemvWarps), static_cast<unsigned>((rows + MR - 1) / MR));
  gemv_kernel<FMT, MR><<<grid, kGemvThreads, 0, stream>>>(x, w, s, gs, y, yf, rows, n, k);
}

template <int FMT>
int gemv_dispatch(const uint16_t* x, const uint8_t* w, const uint8_t* s, float gs, uint16_t* y, float* yf, int rows,
                  int n, int k, Stream stream) {
  if (rows <= 0 || n <= 0 || k <= 0 || !x || !w || !y) return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kMXFP8 && ((k % 32) != 0 || !s)) return static_cast<int>(cudaErrorInvalidValue);
  if (FMT == kNVFP4 && ((k % 16) != 0 || !s)) return static_cast<int>(cudaErrorInvalidValue);
  if (rows == 1) gemv_launch<FMT, 1>(x, w, s, gs, y, yf, rows, n, k, stream);
  else if (rows <= 4) gemv_launch<FMT, 4>(x, w, s, gs, y, yf, rows, n, k, stream);
  else gemv_launch<FMT, 8>(x, w, s, gs, y, yf, rows, n, k, stream);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

int launch_gemv_bf16(const uint16_t* x, const uint16_t* w, uint16_t* y, float* y_f32, int rows, int n, int k,
                     Stream stream) {
  return gemv_dispatch<kBF16>(x, reinterpret_cast<const uint8_t*>(w), nullptr, 1.0f, y, y_f32, rows, n, k, stream);
}

int launch_gemv_mxfp8(const uint16_t* x, const uint8_t* w, const uint8_t* scale, uint16_t* y, float* y_f32,
                      int rows, int n, int k, Stream stream) {
  return gemv_dispatch<kMXFP8>(x, w, scale, 1.0f, y, y_f32, rows, n, k, stream);
}

int launch_gemv_nvfp4(const uint16_t* x, const uint8_t* w, const uint8_t* scale, float global_scale, uint16_t* y,
                      float* y_f32, int rows, int n, int k, Stream stream) {
  return gemv_dispatch<kNVFP4>(x, w, scale, global_scale, y, y_f32, rows, n, k, stream);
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
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

}  // namespace bf::qwen4
