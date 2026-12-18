#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "blackfold/qwen4_kernels.hpp"

namespace bf::exl3 {

// Model-agnostic EXL3 trellis-quantized linear projection descriptor.
// Each 16x16 tile of the double-Hadamard-rotated matrix (svh * H_128 * W * H_128 * suh)
// is packed at `bits` bits per weight (1..8 bpw) using a procedural shift-register trellis.
enum class CodebookKind : uint8_t {
  Mcg = 0,     // 32-bit LCG/MCG procedural Gaussian-like codebook (QTIP-style)
  Mul1 = 1,    // Multiplicative hash procedural codebook
  TriInst = 2, // 3-instruction fast procedural codebook
};

struct Exl3LinearView {
  const uint16_t* trellis = nullptr;  // Packed trellis stream: [out_dim/16, in_dim/16, 16 * bits] uint16
  const uint16_t* suh = nullptr;      // Input Hadamard sign/scale [in_dim] FP16 (or null -> +1)
  const uint16_t* svh = nullptr;      // Output Hadamard sign/scale [out_dim] FP16 (or null -> +1)
  int out_dim = 0;                    // N (multiple of 16; 128 for full 128-pt FWHT)
  int in_dim = 0;                     // K (multiple of 16; 128 for full 128-pt FWHT)
  int bits = 4;                       // 1..8 bpw
  float global_scale = 1.0f;          // Optional scalar multiplier
  CodebookKind codebook = CodebookKind::Mcg;
};

// Packed byte count for a single EXL3 trellis tensor [out_dim, in_dim] at `bits` bpw.
inline size_t trellis_bytes(int out_dim, int in_dim, int bits) {
  if (out_dim <= 0 || in_dim <= 0 || bits < 1 || bits > 8) return 0;
  return (static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim) * static_cast<size_t>(bits)) / 8u;
}

// Host-side procedural codebook lookup matching the device trellis decoder.
// Maps a 16-bit trellis state into a pair of approximately standard-normal FP32 weights.
inline void decode_procedural_pair(uint32_t state16, CodebookKind kind, float& w0, float& w1) {
  uint32_t h = state16 & 0xFFFFu;
  if (kind == CodebookKind::Mcg) {
    h = (h * 0x9E3779B1u + 0x85EBCA6Bu);
    h ^= (h >> 16);
  } else if (kind == CodebookKind::Mul1) {
    h = (h * 0x27D4EB2Du) ^ (h >> 15);
  } else {
    h = ((h ^ (h >> 7)) * 0x45D9F3Bu);
  }
  // Box-Muller-free Irwin-Hall (sum of 4 uniform nibbles -> approximate N(0,1), bounded [-2.6, 2.6]).
  auto u4_norm = [](uint32_t v) -> float {
    const int s = static_cast<int>((v & 0xFu) + ((v >> 4) & 0xFu) + ((v >> 8) & 0xFu) +
                                   ((v >> 12) & 0xFu)) -
                  30;  // mean 0, std ~ sqrt(4 * 255/12) = 9.22
    return static_cast<float>(s) * (1.0f / 9.219544457f);
  };
  w0 = u4_norm(h & 0xFFFFu);
  w1 = u4_norm((h >> 16) & 0xFFFFu);
}

#if defined(BLACKFOLD_HAS_CUDA) || defined(__CUDACC__)
// Apply in-place 128-point normalized FWHT with optional FP16 sign/scale vector `scale_fp16`
// to `rows` vectors of width `dim` (dim % 128 == 0).
int launch_fwht128_bf16(const uint16_t* src_bf16, const uint16_t* scale_fp16, uint16_t* dst_bf16,
                        int rows, int dim, qwen4::Stream stream);

// Clean-room reusable EXL3 trellis matmul: Y[M, N] = X_bf16[M, K] @ W_exl3[N, K]^T.
// Supports arbitrary M >= 1 (GEMV for M=1, batched GEMM for M>1) and 1..8 bpw.
int launch_exl3_linear_bf16(const uint16_t* x_bf16, const Exl3LinearView& w, uint16_t* y_bf16,
                            int rows, uint16_t* scratch_x_rot, qwen4::Stream stream);

// Clean-room GPU trellis quantizer (QTIP-style):
// 1. Applies double 128-pt FWHT (suh on K, svh on N) to BF16 weight matrix W[N, K].
// 2. Runs greedy/beam Viterbi trellis search per 16x16 tile at `bits` bpw.
// 3. Writes packed `trellis_out` + `suh_out` + `svh_out` + returns device MSE sum (optional).
int launch_trellis_quantize_bf16(const uint16_t* w_bf16, uint16_t* trellis_out, uint16_t* suh_out,
                                 uint16_t* svh_out, float* mse_out, int out_dim, int in_dim,
                                 int bits, CodebookKind codebook, qwen4::Stream stream);
#endif

}  // namespace bf::exl3
