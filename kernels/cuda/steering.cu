// Zero-copy per-request activation / residual steering CUDA kernels.
// Places `rows * hc_streams` on `grid.x` (limit 2^31-1) so arbitrarily large prefill chunks
// never overflow `grid.y` (limit 65535).
#include "blackfold/steering.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace bf::qwen4 {
namespace {

__device__ __forceinline__ float steer_bf2f(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t steer_f2bf(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  return *reinterpret_cast<uint16_t*>(&b);
}

__global__ void __launch_bounds__(256) steering_add_bf16_kernel(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ vec, float scale, int hidden) {
  const long long rs = static_cast<long long>(blockIdx.x);
  uint16_t* row = h + rs * hidden;
  for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
    const float delta = scale * steer_bf2f(__ldg(vec + d));
    const float out = steer_bf2f(row[d]) + delta;
    row[d] = steer_f2bf(out);
  }
}

__global__ void __launch_bounds__(256) steering_add_batched_bf16_kernel(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ vec,
    const float* __restrict__ row_scales, int hidden, int hc_streams) {
  const long long rs = static_cast<long long>(blockIdx.x);
  const int r = static_cast<int>(rs / hc_streams);
  const float scale = __ldg(row_scales + r);
  if (scale == 0.0f || !isfinite(scale)) return;
  uint16_t* row = h + rs * hidden;
  for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
    const float delta = scale * steer_bf2f(__ldg(vec + d));
    const float out = steer_bf2f(row[d]) + delta;
    row[d] = steer_f2bf(out);
  }
}

}  // namespace

int launch_steering_add_bf16(uint16_t* h_inout, const uint16_t* vec_bf16, float scale, int rows,
                             int hidden, int hc_streams, Stream stream) {
  if (!vec_bf16 || scale == 0.0f || !std::isfinite(scale)) return 0;
  if (!h_inout || rows <= 0 || hidden <= 0 || hc_streams <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const long long nrs = static_cast<long long>(rows) * static_cast<long long>(hc_streams);
  if (nrs <= 0 || nrs > INT_MAX) return static_cast<int>(cudaErrorInvalidValue);
  steering_add_bf16_kernel<<<static_cast<unsigned>(nrs), 256, 0, stream>>>(
      h_inout, vec_bf16, scale, hidden);
  return static_cast<int>(cudaPeekAtLastError());
}

int launch_steering_add_batched_bf16(uint16_t* h_inout, const uint16_t* vec_bf16,
                                     const float* d_row_scales, int rows, int hidden,
                                     int hc_streams, Stream stream) {
  if (!vec_bf16 || !d_row_scales) return 0;
  if (!h_inout || rows <= 0 || hidden <= 0 || hc_streams <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const long long nrs = static_cast<long long>(rows) * static_cast<long long>(hc_streams);
  if (nrs <= 0 || nrs > INT_MAX) return static_cast<int>(cudaErrorInvalidValue);
  steering_add_batched_bf16_kernel<<<static_cast<unsigned>(nrs), 256, 0, stream>>>(
      h_inout, vec_bf16, d_row_scales, hidden, hc_streams);
  return static_cast<int>(cudaPeekAtLastError());
}

}  // namespace bf::qwen4
