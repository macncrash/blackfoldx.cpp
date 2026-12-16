// Native Packed-NVFP4 LoRA Serving & Post-Training Kernels (zero BF16 base-weight unpacking).
//
// Operates directly on blackfold.cpp's row-major ModelOpt NVFP4 Weight layout
// (`w.weight [N, K/2]`, `w.scale [N, K/16]`, `w.global_scale`) without ever materializing
// a full 16-bit copy of the frozen base weights in VRAM:
//   1. Serving / Forward LoRA fusion: y += scale * (x @ A^T) @ B^T
//   2. Native Packed-NVFP4 Backward dX: dX = dY @ W_nvfp4 (on-the-fly SMEM/register dequant)
//   3. Exact FP32 LoRA Backward: dA, dB, and dX += scale * (dY @ B) @ A
//   4. Chunked Fused Cross-Entropy Loss + dH (never allocates [seq_len, vocab] FP32 logits)
//   5. Fused FP32 AdamW step with optional live BF16 inference-shadow sync (for on-policy RL)
//
// Like qwen4_prefill_kernels.hpp, this header requires no CUDA toolkit headers.
#pragma once

#include <cstddef>
#include <cstdint>

#include "blackfold/qwen4_kernels.hpp"

namespace bf::qwen4 {

struct LoraAdapterWeight {
  const uint16_t* a_bf16 = nullptr;  // [rank, in_features] BF16
  const uint16_t* b_bf16 = nullptr;  // [out_features, rank] BF16
  int rank = 0;
  int in_features = 0;
  int out_features = 0;
  float scale = 1.0f;  // typically lora_alpha / rank

  bool active() const noexcept {
    return a_bf16 != nullptr && b_bf16 != nullptr && rank > 0 && in_features > 0 &&
           out_features > 0 && scale != 0.0f;
  }
};

// Workspace for launch_lora_add_bf16: [max_rows, max_rank] FP32 intermediate.
size_t lora_forward_workspace_bytes(int max_rows, int max_rank);

// Fused in-place LoRA delta for serving & forward pass:
//   y_inout[rows, N] += lora.scale * ((x[rows, K] @ A[r, K]^T) @ B[N, r]^T)
// Safe when !lora.active() (no-op returning 0).
int launch_lora_add_bf16(const uint16_t* x, const LoraAdapterWeight& lora, uint16_t* y_inout,
                         void* workspace, int rows, Stream stream);

// Native Packed-NVFP4 backward input-gradient GEMM (ZERO BF16 weight unpacking in VRAM):
//   dx[rows, K] = dy[rows, N] @ dequant(w_nvfp4[N, K])
// Requires w_nvfp4.format == WeightFormat::NVFP4 and K % 16 == 0.
int launch_nvfp4_backward_dx_f32(const float* dy, const Weight& w_nvfp4, float* dx, int rows,
                                 int out_features, int in_features, Stream stream);

int launch_nvfp4_backward_dx_bf16(const uint16_t* dy, const Weight& w_nvfp4, float* dx, int rows,
                                  int out_features, int in_features, Stream stream);

// Exact FP32 LoRA backward: computes dA, dB (accumulated into da_acc / db_acc) and adds
// `scale * (dy @ B) @ A` into `dx_inout` (if dx_inout != nullptr).
// Workspace size: lora_backward_workspace_bytes(rows, rank).
size_t lora_backward_workspace_bytes(int max_rows, int max_rank);

int launch_lora_backward_f32(const float* x_f32, const float* dy_f32, const float* a_f32,
                             const float* b_f32, float scale, float* dx_inout, float* da_acc,
                             float* db_acc, void* workspace, int rows, int in_features,
                             int out_features, int rank, Stream stream);

// Chunked Fused Cross-Entropy Loss + dH over lm_head without allocating [total_rows, vocab]:
//   - For each row with targets[r] != ignore_index (and 0 <= targets[r] < vocab):
//       loss_sum += -log_softmax(logits[r])[targets[r]]
//       dLogits[r, v] = (softmax(logits[r, v]) - 1_{v == targets[r]}) * grad_scale
//   - Backprops dH[r, hidden] = dLogits[r, :] @ lm_head directly into `dh_out` (FP32).
//   - Supports NVFP4 (zero-unpack packed backward!) and BF16 lm_head weights.
size_t chunked_ce_workspace_bytes(int chunk_rows, int vocab, int hidden);

int launch_chunked_ce_loss_grad(const uint16_t* h_bf16, const Weight& lm_head,
                                const int32_t* targets, float* d_loss_sum, int32_t* d_valid_count,
                                float* dh_out, void* workspace, int total_rows, int chunk_rows,
                                int vocab, int hidden, float grad_scale, int ignore_index,
                                Stream stream);

// Fused FP32 AdamW step for LoRA adapter parameters, with optional live BF16 shadow sync
// (`param_bf16_shadow != nullptr`) for zero-copy on-policy RL serving + training in one process.
int launch_adamw_step_f32(float* param, const float* grad, float* exp_avg, float* exp_avg_sq,
                          uint16_t* param_bf16_shadow, size_t n, float lr, float beta1, float beta2,
                          float eps, float weight_decay, int step, Stream stream);

}  // namespace bf::qwen4
