#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bf::quant {

enum class TensorRole {
  NormOrBias = 0,     // Always keep FP16/BF16/FP32 (tiny, ultra-sensitive)
  EmbedOrHead,        // Token embedding / lm_head (keep >= 6 bpw or BF16)
  RouterOrGate,       // MoE router / gating projections (keep >= 8 bpw or BF16)
  AttentionProj,      // Q/K/V/O & MLA projections (high sensitivity, 4..6 bpw)
  SharedExpert,       // Always-active shared MoE expert (high sensitivity, 4..6 bpw)
  MtpDrafter,         // Speculative MTP / DFlash head (keep >= 4..6 bpw)
  DenseMlp,           // Dense FFN layers (3..5 bpw)
  RoutedExpert,       // Bulk sparse MoE experts (2..5 bpw continuous trellis)
};

const char* tensor_role_name(TensorRole r);

struct TensorPlanSpec {
  std::string name;
  uint64_t numel = 0;
  int layer_index = -1;     // -1 for global/non-layer tensors
  int total_layers = 0;
  TensorRole role = TensorRole::DenseMlp;
  double sensitivity = 1.0; // Relative Hessian/KL distortion sensitivity weight (>0)
  double min_bpw = 2.0;
  double max_bpw = 8.0;
  bool quantizable = true;  // False for norms/biases/1D tensors kept at 16 bpw
};

struct TensorBitAllocation {
  std::string name;
  TensorRole role = TensorRole::DenseMlp;
  uint64_t numel = 0;
  int layer_index = -1;
  double sensitivity = 1.0;
  double allocated_bpw = 4.0;   // Continuous or snapped target bitrate
  int snapped_bits = 4;         // Integer trellis bitrate (2..8) or 16 if unquantized
  uint64_t estimated_bytes = 0;
};

struct QuantPlanOptions {
  double target_gib = 100.0;        // Target total model weight footprint in GiB
  double kv_headroom_gib = 8.0;     // Reserved VRAM/UMA headroom for KV + scratch
  double min_expert_bpw = 2.0;      // Hard floor for routed experts
  double max_expert_bpw = 6.0;
  bool snap_integer_bits = false;   // If true, snap each quantizable tensor to integer [2..8] via DP
  double boundary_layer_boost = 1.6; // Boost sensitivity on first 2 & last 2 transformer layers
};

struct QuantPlanSummary {
  std::vector<TensorBitAllocation> tensors;
  uint64_t total_params = 0;
  uint64_t total_bytes = 0;
  uint64_t target_bytes = 0;
  double avg_bpw = 0.0;
  double predicted_rel_distortion = 0.0;
  bool fits_budget = false;
  std::string notes;
};

// Classify a Hugging Face tensor name into its architectural role & default sensitivity tier.
TensorPlanSpec classify_tensor_spec(const std::string& name, uint64_t numel, int ndim,
                                    int total_layers = 0, double boundary_boost = 1.6);

// SAGE-style sensitivity-guided mixed-precision bit-budget planner:
// Minimizes sum_i s_i * N_i * 2^{-2 * b_i} subject to sum_i N_i * b_i <= target_bits
// and min_bpw_i <= b_i <= max_bpw_i using exact water-filling (Lagrangian bisection),
// optionally followed by marginal-gain integer snapping onto {2, 3, 4, 5, 6, 8} bpw.
QuantPlanSummary plan_mixed_precision_budget(const std::vector<TensorPlanSpec>& specs,
                                             const QuantPlanOptions& opts);

// Inspect a local Hugging Face safetensors directory (single or sharded) and produce a full plan.
bool plan_model_directory(const std::string& model_dir, const QuantPlanOptions& opts,
                          QuantPlanSummary& out, std::string& err);

// Format plan summary as human-readable table or JSON recipe.
std::string format_plan_text(const QuantPlanSummary& plan, const std::string& label);
std::string format_plan_json(const QuantPlanSummary& plan, const std::string& label);

}  // namespace bf::quant
