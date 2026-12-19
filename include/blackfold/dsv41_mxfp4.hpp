#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "blackfold/dsv41_exl3.hpp"
#include "blackfold/dsv41_rank_cache.hpp"

struct cublasContext;

namespace bf::dsv41 {

// Native lossless DeepSeek-V4.1-Flash-1214 Blackwell CUDA kernels:
//   - FP8 (F8_E4M3 + F8_E8M0 32x32 block scales) linear (GEMV decode + cuBLAS BF16 prefill)
//   - BF16 linear (GEMV decode + cuBLAS BF16 prefill)
//   - MXFP4 (I8 E2M1 + F8_E8M0 1x32) routed MoE + FP8 32x32 shared expert (decode & prefill)
class Dsv41NativeKernels {
 public:
  Dsv41NativeKernels();
  ~Dsv41NativeKernels();
  Dsv41NativeKernels(const Dsv41NativeKernels&) = delete;
  Dsv41NativeKernels& operator=(const Dsv41NativeKernels&) = delete;

  bool init(std::string& err);
  void shutdown();

  // Single native linear: Y[m, n] = X[m, k] @ W[n, k]^T.
  // Supports l.fmt == 1 (FP8 32x32 UE8M0) and l.fmt == 2 (BF16).
  // When m > 8 and ws_w_bf16 != 0, unpacks FP8 -> BF16 into ws_w_bf16 and uses cuBLAS Tensor Cores.
  bool linear(Stream stream, const Dsv41Linear& l, uint64_t x_bf16, size_t ldx, uint64_t y,
              size_t ldy, Exl3DType y_dtype, size_t m, uint64_t ws_w_bf16,
              const Exl3RopeOut* rope, std::string& err) const;

  // Native MoE: routed MXFP4 (E_routed experts, width inter_dim) + shared FP8 32x32 expert.
  // Output `out_f32` is [r, hidden] FP32 (matching Dsv41Exl3Kernels exact contract).
  // `scratch_bf16` needs at least (r * (top_k + 1) * width) * 2 bytes.
  bool experts(Stream stream, const Dsv41Experts& ex, uint64_t x_bf16, size_t x_stride,
               uint64_t pick_i32, uint64_t wts_f32, uint64_t out_f32, uint64_t scratch_bf16,
               size_t r, size_t slots, float swiglu_limit, std::string& err) const;

 private:
  cublasContext* cublas_ = nullptr;
};

}  // namespace bf::dsv41
