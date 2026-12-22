// Pre-Load UMA / VRAM Memory Budget Planner for blackfold.cpp.
//
// Zero-GPU-dependency C++20 planner that inspects model weight footprints on disk
// and queries real OS available memory BEFORE any allocation, preventing Linux
// kswapd livelock / mid-load OOM on unified-memory SoCs (e.g., DGX Spark GB10
// 121 GiB UMA) and discrete Blackwell GPUs.
#pragma once

#include <cstdint>
#include <string>

namespace bf {

enum class PlanArch : uint8_t {
  Auto = 0,
  Qwen4,
  Glm5,
  Dsv41,
  Inkling2,
};

enum class PlanKvQuant : uint8_t {
  Auto = 0,
  Bf16,
  Fp8,
  Q4,
};

const char* plan_arch_name(PlanArch arch) noexcept;
bool parse_plan_arch(const std::string& s, PlanArch& out) noexcept;

const char* plan_kv_quant_name(PlanKvQuant q) noexcept;
bool parse_plan_kv_quant(const std::string& s, PlanKvQuant& out) noexcept;

// Queries real OS available memory in bytes without allocating:
//   - Linux: parses `MemAvailable:` from `/proc/meminfo` (fallback: MemFree+Buffers+Cached or sysconf).
//   - macOS: queries `host_statistics64(HOST_VM_INFO64)` (free + inactive + purgeable pages,
//            clamped to `hw.memsize`).
// Returns 0 if unavailable.
uint64_t query_host_available_bytes() noexcept;

struct MemoryPlanRequest {
  PlanArch arch = PlanArch::Auto;   // Auto detects from model_dir/config.json
  std::string model_dir;            // Checkpoint directory (config.json + *.safetensors)
  std::string cache_dir;            // Optional dsv41 rank cache dir (rank{r}of{w}-*.bin)
  std::string drafter_dir;          // Optional external drafter safetensors dir (e.g. DFlash2)

  int tp_world = 1;                 // Tensor-parallel world size (>= 1)
  int tp_rank = 0;                  // Tensor-parallel rank (0 .. tp_world - 1)
  int max_ctx = 32768;              // Maximum context length per slot
  int max_slots = 1;                // Concurrent KV/batch slots

  PlanKvQuant kv_quant = PlanKvQuant::Auto;  // Auto picks architecture default

  // Architecture-specific weight/component transforms:
  bool nvfp4_dense = false;         // qwen4: online NVFP4 weight quantization
  bool w4a16_dense = false;         // qwen4: online W4A16 dense projection quantization
  bool w8a16_dense = false;         // glm5: online W8A16 dense linear quant (-3.75 GiB/rank)
  bool q8_attn = false;             // inkling2: online Q8 attention quant (-3.8 GiB/rank)
  bool unified_memory = true;       // true for UMA (GB10); false for discrete GPU VRAM
  bool ple_in_vram = false;         // qwen4: keep PLE in discrete VRAM (always counted on UMA)
  bool load_vision = false;         // qwen4: ViT vision tower (~0.83 GiB)
  bool load_drafter = false;        // qwen4 DFlash2 (~0.75 GiB) / inkling2 DSpark (~0.9 GiB)

  // Override available memory (bytes). When 0, calls query_host_available_bytes().
  uint64_t available_bytes_override = 0;
  // Override runtime reserve (bytes). When 0, uses arch default (4 GiB qwen4/glm5/dsv41, 3 GiB inkling2).
  uint64_t reserve_bytes_override = 0;
};

struct MemoryPlanResult {
  PlanArch resolved_arch = PlanArch::Auto;
  PlanKvQuant resolved_kv_quant = PlanKvQuant::Bf16;

  uint64_t disk_weight_bytes = 0;
  uint64_t drafter_bytes = 0;
  uint64_t vision_bytes = 0;

  uint64_t weight_bytes = 0;
  uint64_t kv_bytes = 0;
  uint64_t scratch_bytes = 0;
  uint64_t reserve_bytes = 0;
  uint64_t total_required_bytes = 0;
  uint64_t available_bytes = 0;
  int64_t headroom_bytes = 0;       // signed: available_bytes - total_required_bytes
  bool fits = false;

  // Per-slot KV breakdown (useful for diagnostics & recommendation math)
  uint64_t kv_bytes_per_token = 0;
  uint64_t kv_fixed_bytes_per_slot = 0;

  // Actionable fallback parameters computed when !fits (0 / Auto when not applicable)
  int recommended_max_ctx = 0;
  int recommended_max_slots = 0;
  PlanKvQuant recommended_kv_quant = PlanKvQuant::Auto;

  std::string recommendation;
  std::string error;

  // Concise, readable multi-line table for `--plan-mem` dry-run and startup logging.
  std::string format_human_report() const;
};

// Inspects on-disk checkpoint metadata/sizes and computes the pre-load memory plan.
MemoryPlanResult plan_model_memory(const MemoryPlanRequest& req);

}  // namespace bf
