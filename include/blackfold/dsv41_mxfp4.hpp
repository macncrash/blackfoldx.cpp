#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "blackfold/dsv41_exl3.hpp"
#include "blackfold/dsv41_rank_cache.hpp"

struct cublasContext;
struct cublasLtContext;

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

  // Pre-allocates internal MoE grouping and shared-expert scratch buffers for up to `max_r` rows
  // so subsequent decode/verify CUDA Graph captures never trigger cudaMalloc.
  bool reserve(size_t max_r, size_t top_k, size_t n_routed, size_t width, size_t hidden,
               std::string& err);

  // Single native linear: Y[m, n] = X[m, k] @ W[n, k]^T.
  // Supports l.fmt == 1 (FP8 32x32 UE8M0) and l.fmt == 2 (BF16).
  // When m > 8 and ws_w_bf16 != 0, unpacks FP8 -> BF16 into ws_w_bf16 and uses cuBLAS Tensor Cores.
  bool linear(Stream stream, const Dsv41Linear& l, uint64_t x_bf16, size_t ldx, uint64_t y,
              size_t ldy, Exl3DType y_dtype, size_t m, uint64_t ws_w_bf16,
              const Exl3RopeOut* rope, std::string& err, bool reuse_x_q8 = false) const;

  // Execute cuBLASLt NVFP4 prefill GEMM directly from caller-supplied pre-quantized E2M1 [m, k/2]
  // + 128x4-swizzled VEC16_UE4M3 scale buffer (e.g. fused Sparse-Attention -> NVFP4 epilogue),
  // skipping standalone BF16->NVFP4 quantization and intermediate BF16 DRAM traffic.
  bool linear_nvfp4_prequant(Stream stream, const Dsv41Linear& l, uint64_t x_q4, uint64_t x_sf,
                             uint64_t y, size_t ldy, size_t m, std::string& err) const;

  // Fused multi-group decode-dense MXFP4 TC linear for wo_a[0..groups-1] (groups <= 8, BF16 out):
  // Launches all groups simultaneously in ONE kernel across gridDim.z = groups.
  // Returns true if executed on the fused path, false to cleanly fall back to per-group linear().
  bool linear_wo_a_batched(Stream stream, const Dsv41Linear* ls, size_t groups, uint64_t x_bf16,
                           size_t ldx, size_t x_group_stride, uint64_t y_bf16, size_t ldy,
                           size_t m) const;

  // Fused shared-X decode-dense MXFP4 TC linear for attn_in (wq_a + wkv + comp_wkv + comp_wgate,
  // up to 4 projections sharing identical X[m, k] with per-projection N, output ptr, ldy, dtype):
  // Replaces 4 small launches (+ split-K reductions) with ONE full-GPU kernel launch.
  // Returns true if executed on the fused path, false to cleanly fall back to grouped().
  bool linear_attn_in_batched(Stream stream, const Dsv41Linear* ls, const uint64_t* ys,
                              const size_t* ldys, const Exl3DType* dtypes, size_t ncalls,
                              uint64_t x_bf16, size_t ldx, size_t m) const;

  // High-occupancy split-K BF16 Tensor Core GEMM -> FP32 for narrow-N MoE routing gates
  // (M <= 48, N = 384, K = 5120): saturates all 48 SMs (96 CTAs) with 32B-coalesced streaming
  // loads, replacing Triton rowmm_gate (R <= 16) and low-occupancy cuBLAS (17 <= R <= 48).
  bool bf16_tc_gemm_f32(Stream stream, uint64_t x_bf16, size_t ldx, uint64_t w_bf16,
                        uint64_t y_f32, size_t m, size_t n, size_t k) const;

  // Native MoE: routed MXFP4 (E_routed experts, width inter_dim) + shared FP8 32x32 expert.
  // Output `out_f32` is [r, hidden] FP32 (or BF16 when `out_bf16 == true`, matching
  // `supports_bf16_experts_out(ex, r)`).
  // `scratch_bf16` needs at least (r * (top_k + 1) * width) * 2 bytes.
  // Optional `ws_w_bf16` (>= max(sh_w1, sh_w3, sh_w2) * 2 bytes) enables cuBLAS BF16 Tensor Cores
  // for the FP8 shared expert when r > 8.
  bool experts(Stream stream, const Dsv41Experts& ex, uint64_t x_bf16, size_t x_stride,
               uint64_t pick_i32, uint64_t wts_f32, uint64_t out_f32, uint64_t scratch_bf16,
               size_t r, size_t slots, float swiglu_limit, std::string& err,
               uint64_t ws_w_bf16 = 0, bool out_bf16 = false, bool pad16_out_ok = false) const;

  // Returns true iff `experts(..., out_bf16=true)` is supported for `(ex, r)` on the current GPU
  // and environment settings (SM120+, !force_exact_moe(), r >= 256, W4A4/W4A8 + MXFP4/MXFP8 sh).
  static bool supports_bf16_experts_out(const Dsv41Experts& ex, size_t r) noexcept;

  // Quantize BF16 [N, K] weight matrix to lossless-grade FP8 E4M3 + per-row 1x32 UE8M0 scales
  // (Dsv41Linear::fmt = 3). Used to halve lm_head bandwidth on decode + drafter passes.
  static bool quantize_bf16_to_fp8_1x32(Stream stream, uint64_t w_bf16, uint64_t out_fp8,
                                        uint64_t out_s8, size_t n, size_t k, std::string& err);

  // Quantize FP8 E4M3 + 32x32 UE8M0 [N, K] weight matrix to runtime 4.5-bpw FP16-scale MXFP4
  // (packed E2M1 [N, K/2] + __half 1x32 scales [N, K/32]) with 2-step MSE refinement for fast
  // decode-dense GEMV (original FP8 weights remain untouched for prefill and exact mode).
  static bool quantize_fp8_32x32_to_mxfp4_f16s(Stream stream, uint64_t w_fp8, uint64_t s_ue8m0,
                                               uint64_t out_q4, uint64_t out_f16s, size_t n,
                                               size_t k, std::string& err);

  // Quantize BF16 [N, K] weight matrix to runtime 4.5-bpw FP16-scale MXFP4 with 2-step MSE
  // refinement (used for DSpark speculative draft lm_head without touching target verify logits).
  static bool quantize_bf16_to_mxfp4_f16s(Stream stream, uint64_t w_bf16, uint64_t out_q4,
                                          uint64_t out_f16s, size_t n, size_t k, std::string& err);

  // Quantize FP8 E4M3 + 32x32 UE8M0 [N, K] weight matrix to runtime 4.25-bpw H_32 Walsh-Hadamard
  // rotated MXFP4 (packed E2M1 [N, K/2] + UE8M0 1x32 scales [N, K/32]) with 2-candidate MSE
  // scale selection for fast SM121a prefill dense MXFP4xMXFP4 GEMM (original FP8 untouched).
  static bool quantize_fp8_32x32_to_mxfp4_h32_ue8m0(Stream stream, uint64_t w_fp8, uint64_t s_ue8m0,
                                                    uint64_t out_q4, uint64_t out_s8, size_t n,
                                                    size_t k, std::string& err);

  // Quantize FP8 E4M3 + 32x32 UE8M0 [N, K] weight matrix to cuBLASLt NVFP4 (packed E2M1 [N, K/2]
  // + 128x4-swizzled VEC16_UE4M3 scales [N_pad128, K/16_pad4]) for 260-340 TFLOPS prefill dense.
  static bool quantize_fp8_32x32_to_nvfp4_ue4m3(Stream stream, uint64_t w_fp8, uint64_t s_ue8m0,
                                                uint64_t out_q4, uint64_t out_sf, size_t n,
                                                size_t k, std::string& err);

  // Fast vectorized BF16 [R, K] -> H_32-rotated MXFP4 (and single-pass dual raw + H_32 MXFP4).
  static bool quantize_bf16_to_mxfp4_h32(Stream stream, uint64_t x_bf16, size_t ldx,
                                         uint64_t out_q4, uint64_t out_s8, size_t r, size_t k,
                                         std::string& err);
  static bool quantize_bf16_to_mxfp4_dual(Stream stream, uint64_t x_bf16, size_t ldx,
                                          uint64_t out_raw_q4, uint64_t out_raw_s8,
                                          uint64_t out_h32_q4, uint64_t out_h32_s8, size_t r,
                                          size_t k, std::string& err);

  // Fast vectorized BF16 [M, K] -> cuBLASLt NVFP4 (packed E2M1 [M, K/2] + 128x4-swizzled
  // VEC16_UE4M3 scales [M_pad128, K/16_pad4]).
  static bool quantize_bf16_to_nvfp4(Stream stream, uint64_t x_bf16, size_t ldx, uint64_t out_q4,
                                     uint64_t out_sf, size_t m, size_t k, std::string& err);

  // Fused HC-Pre -> H32/Raw MXFP4 & NVFP4 workspace provisioning & cache tagging:
  // - prepare_fused_hc_quant ensures workspace buffers for fused HC-Pre quantization and outputs
  //   device pointers (H32 -> w4a4_q4/s8 when !need_raw; Raw -> w4a4_q4/s8 & H32 -> w4a4_h32_q4/s8
  //   when need_raw). Returns false cleanly if disabled, exact mode, capturing with insufficient cap,
  //   or unsupported shapes.
  // - mark_fused_hc_quant tags the workspace cache so the immediately following linear()/experts()
  //   on (x_bf16, ldx=d, rows, d, stream) skips standalone quantization.
  // - prepare_fused_hc_nvfp4 / mark_fused_hc_nvfp4 provision & tag workspace buffers for fused
  //   HC-Pre -> cuBLASLt NVFP4 (VEC16_UE4M3), gated to rows >= 512 && (rows & 127) == 0 &&
  //   (d & 63) == 0 so nvfp4_sf needs zero tail memset and aligns cleanly on 128-row swizzle tiles.
  // - invalidate_quant_cache clears all cached activation quant tags.
  bool prepare_fused_hc_quant(Stream stream, size_t rows, size_t d, bool need_h32, bool need_raw,
                              uint32_t** out_h32_q4, uint8_t** out_h32_s8, uint32_t** out_raw_q4,
                              uint8_t** out_raw_s8) const;
  void mark_fused_hc_quant(Stream stream, uint64_t x_bf16, size_t rows, size_t d, bool has_h32,
                           bool has_raw) const;
  bool prepare_fused_hc_nvfp4(Stream stream, size_t rows, size_t d, uint8_t** out_nv_q4,
                              uint8_t** out_nv_sf) const;
  void mark_fused_hc_nvfp4(Stream stream, uint64_t x_bf16, size_t rows, size_t d) const;
  // Quantize band `band_idx` across all `world` SP ranks from rank-major BF16 [world*sp_n, k]
  // directly into cached NVFP4 [world*sub_sp_n, k] with zero extra reorder traffic, so the
  // immediately following linear(reuse_x_q8=true) emits contiguous band rows for overlapped RS.
  bool quantize_bf16_band_to_cached_nvfp4(Stream stream, uint64_t x_bf16, size_t ldx, size_t k,
                                          size_t sp_n, size_t sub_sp_n, size_t band_idx,
                                          size_t world) const;
  bool prepare_fused_hc_raw_and_nvfp4(Stream stream, size_t rows, size_t d, uint32_t** out_raw_q4,
                                      uint8_t** out_raw_s8, uint8_t** out_nv_q4,
                                      uint8_t** out_nv_sf) const;
  void mark_fused_hc_raw_and_nvfp4(Stream stream, uint64_t x_bf16, size_t rows, size_t d) const;
  void invalidate_quant_cache() const;

  // Thread-local override to force exact BF16 TC MoE (skipping W4A8/W4A4 activations) during
  // teacher-forced prompt NLL evaluation.
  static void set_force_exact_moe(bool v) noexcept;
  static bool force_exact_moe() noexcept;

  // Optional zero-overhead sub-stage timing breakdown for W2-direct W4A4 prefill MoE.
  // Only active when env BLACKFOLD_DSV41_MOE_SUBPROF=1 is set and stream is not capturing.
  struct MoeSubprof {
    double shared_ms = 0.0;
    double group_ms = 0.0;
    double quant_x_ms = 0.0;
    double w13_swiglu_ms = 0.0;
    double w2_direct_ms = 0.0;
    uint64_t calls = 0;
  };
  static void reset_moe_subprof() noexcept;
  static MoeSubprof get_moe_subprof() noexcept;

 private:
  struct MoeWorkspace;
  cublasContext* cublas_ = nullptr;
  cublasLtContext* cublas_lt_ = nullptr;
  mutable MoeWorkspace* ws_ = nullptr;
};

}  // namespace bf::dsv41
