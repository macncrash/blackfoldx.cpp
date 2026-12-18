#pragma once

#include <cstddef>
#include <cstdint>

#include "blackfold/qwen4_kernels.hpp"

namespace bf::kv {

// 4-bit Hadamard-rotated symmetric KV cache (`Q4_HAD`):
// - Each 32-element block of a head vector (or MLA latent) undergoes an orthogonal
//   32-point Fast Walsh-Hadamard Transform (FWHT, normalized by 1/sqrt(32)) via warp
//   shuffles to spread channel outliers into a near-Gaussian distribution.
// - Each transformed 32-element group is quantized to symmetric signed 4-bit integers
//   in [-7, +7], packed two nibbles per byte (16 bytes) + one FP16 group scale (2 bytes)
//   = 18 bytes per 32 elements (4.5 bits/element -> 3.56x smaller than BF16, 1.78x smaller than FP8).
// - Because H is orthogonal (H^T H = I):
//     (Q * H) . (K * H) == Q . K
//   So attention decode rotates Q ONCE per step and dots directly against packed K_rot
//   without ever inverse-rotating K; weighted V_rot accumulates in FP32 and runs ONE
//   inverse FWHT on the final output head vector.
constexpr int kQ4HadGroupSize = 32;
constexpr int kQ4HadPackedBytesPerGroup = 16;  // 32 * 4 bits

enum class KvQuantMode : int {
  Auto = -1,
  Bf16 = 0,
  Fp8 = 1,
  Q4Hadamard = 2,
};

inline const char* kv_quant_mode_name(KvQuantMode m) {
  switch (m) {
    case KvQuantMode::Auto:
      return "auto";
    case KvQuantMode::Bf16:
      return "bf16";
    case KvQuantMode::Fp8:
      return "fp8";
    case KvQuantMode::Q4Hadamard:
      return "q4";
  }
  return "auto";
}

// Compute packed storage sizes (in bytes) for `num_rows` vectors of width `dim` (dim % 32 == 0).
inline size_t q4_had_data_bytes(size_t num_rows, int dim) {
  return num_rows * static_cast<size_t>(dim / 2);
}

inline size_t q4_had_scale_bytes(size_t num_rows, int dim) {
  return num_rows * static_cast<size_t>(dim / kQ4HadGroupSize) * sizeof(uint16_t);
}

// CPU reference FWHT (32-pt normalized) + Q4_HAD pack/unpack (used for tests & non-CUDA builds).
void fwht_32_host(float x[32]);
void q4_had_pack_host(const float* src, int num_rows, int dim, uint8_t* dst_packed, uint16_t* dst_scales_fp16);
void q4_had_unpack_host(const uint8_t* src_packed, const uint16_t* src_scales_fp16, int num_rows, int dim,
                        float* dst);

#if defined(BLACKFOLD_HAS_CUDA) || defined(__CUDACC__)
// Pack `num_rows` BF16 vectors [num_rows, dim] (dim % 32 == 0) into Q4_HAD:
//   dst_packed: [num_rows, dim / 2] uint8_t
//   dst_scales: [num_rows, dim / 32] uint16_t (FP16)
int launch_kv_q4_had_pack_bf16(const uint16_t* src_bf16, uint8_t* dst_packed, uint16_t* dst_scales,
                               int num_rows, int dim, qwen4::Stream stream);

// Unpack `num_rows` Q4_HAD vectors back to BF16 [num_rows, dim] (applies inverse FWHT).
int launch_kv_q4_had_unpack_bf16(const uint8_t* src_packed, const uint16_t* src_scales, uint16_t* dst_bf16,
                                 int num_rows, int dim, qwen4::Stream stream);

// Fused Hadamard-domain GQA single-step decode attention over Q4_HAD KV cache:
//   q_bf16:    [q_heads, head_dim] BF16 (head_dim % 32 == 0, <= 256)
//   k_packed:  [kv_heads, max_ctx, head_dim / 2] uint8_t
//   k_scales:  [kv_heads, max_ctx, head_dim / 32] uint16_t (FP16)
//   v_packed:  [kv_heads, max_ctx, head_dim / 2] uint8_t
//   v_scales:  [kv_heads, max_ctx, head_dim / 32] uint16_t (FP16)
//   out_bf16:  [q_heads, head_dim] BF16
// Computes exact online-softmax attention in Hadamard space with ZERO per-token inverse FWHT!
int launch_kv_q4_had_decode_attend_bf16(const uint16_t* q_bf16, const uint8_t* k_packed,
                                        const uint16_t* k_scales, const uint8_t* v_packed,
                                        const uint16_t* v_scales, uint16_t* out_bf16, int q_heads,
                                        int kv_heads, int head_dim, int max_ctx, int seq_len,
                                        float attn_scale, qwen4::Stream stream);
#endif

}  // namespace bf::kv
