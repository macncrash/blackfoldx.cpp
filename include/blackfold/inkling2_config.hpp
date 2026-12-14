#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bf::inkling2 {

inline constexpr uint32_t kHeadDim = 128;
inline constexpr uint32_t kDRel = 16;
inline constexpr uint32_t kRelExtent = 1024;
inline constexpr uint32_t kGlobalEvery = 6;
inline constexpr uint32_t kConvTaps = 4;
inline constexpr uint32_t kMaxBlocks = 8;
inline constexpr uint32_t kMaxLayers = 128;
inline constexpr uint32_t kMaxVisits = 512;
inline constexpr uint32_t kLoopRank = 64;

inline bool is_global_layer(uint32_t layer_idx) {
  return ((layer_idx + 1u) % kGlobalEvery) == 0u;
}

enum class ExpertPrecision : uint8_t {
  Nvfp4 = 0,
  Mxfp8 = 1,
  Nf3G32 = 2,
};

struct VisionConfig {
  bool enabled = false;
  uint32_t hidden_size = 1024;
  uint32_t num_hidden_layers = 23;
  uint32_t num_attention_heads = 16;
  uint32_t native_patch_size = 20;
  uint32_t adapter_merge_size = 2;
  uint32_t projection_hidden_dim = 4096;
  uint32_t posemb_grid_size = 32;
  float layer_norm_eps = 1e-5f;
};

struct HeadsConfig {
  uint32_t q = 0;
  uint32_t kv = 0;
  uint32_t dim = kHeadDim;
};

struct LoopConfig {
  bool enabled = false;
  uint32_t core_start = 0;
  uint32_t core_end = 0;
  uint32_t passes = 1;
  uint32_t gate_rank = kLoopRank;
  bool is_varloop = false;
};

struct MtpConfig {
  bool enabled = false;
  uint32_t hidden_size = 0;
  uint32_t num_hidden_layers = 0;
  uint32_t num_attention_heads = 0;
  uint32_t num_key_value_heads = 0;
  uint32_t head_dim = kHeadDim;
  uint32_t intermediate_size = 0;
  uint32_t sliding_window_size = 1024;
  uint32_t block_size = 8;
  uint32_t markov_rank = 256;
  float rope_theta = 1000000.0f;
  float rms_norm_eps = 1e-6f;
  std::vector<uint32_t> local_layer_ids;
  std::vector<uint32_t> target_layer_ids;
};

struct Inkling2Config {
  std::string model_type;  // "inkling2" or "inkling2_loop"
  uint32_t hidden_size = 0;
  uint32_t num_hidden_layers = 0;
  uint32_t vocab_size = 201024;
  uint32_t unpadded_vocab_size = 200058;
  uint32_t eos_token_id = 200006;

  HeadsConfig local_heads{};
  HeadsConfig global_heads{};
  uint32_t sliding_window_size = 1024;
  uint32_t d_rel = kDRel;
  uint32_t rel_extent = kRelExtent;
  uint32_t log_scaling_n_floor = 8192;
  float log_scaling_alpha = 0.1f;
  float rms_norm_eps = 1e-6f;
  float qk_l2_clip_threshold = 22.627417f;
  float rel_l2_clip_threshold = 8.0f;
  uint32_t n_layers_per_attn_res_block = 6;
  uint32_t n_routed_experts = 0;
  uint32_t num_experts_per_tok = 8;
  uint32_t intermediate_size = 0;
  float route_scale = 8.0f;
  float mlp_gate_softcap = 4.0f;
  float mlp_up_softcap = 25.0f;
  float final_logit_softcapping = 30.0f;
  uint32_t model_max_length = 1048576;

  LoopConfig loop{};
  MtpConfig mtp{};
  VisionConfig vision{};

  bool is_loop() const { return loop.enabled; }

  uint32_t visit_count() const {
    if (!loop.enabled) return num_hidden_layers;
    return num_hidden_layers + (loop.passes - 1u) * (loop.core_end - loop.core_start);
  }

  HeadsConfig heads_for(uint32_t layer) const {
    return is_global_layer(layer) ? global_heads : local_heads;
  }

  uint32_t extent_for(uint32_t layer) const {
    return is_global_layer(layer) ? rel_extent : sliding_window_size;
  }
};

struct LayerPlan {
  bool is_global = false;
  HeadsConfig heads{};
  uint32_t extent = kRelExtent;
  bool boundary = false;
  uint32_t blocks_in = 0;
  uint8_t attn_queries = 0;
  ExpertPrecision precision = ExpertPrecision::Nvfp4;
};

struct VisitPlan {
  uint32_t layer = 0;
  uint32_t pass = 0;  // 0 outside core, 1..passes inside core
  uint32_t cache_slot = 0;
  bool has_messages = false;
};

struct Plan {
  std::vector<LayerPlan> layers;
  std::vector<VisitPlan> visits;
};

struct VisitCacheSlot {
  uint64_t kv_offset = 0;
  uint64_t kv_bytes = 0;
  uint64_t conv_offset = 0;
  uint64_t conv_bytes = 0;
  uint32_t ring = 0;
};

struct CacheLayout {
  std::vector<VisitCacheSlot> slots;
  uint64_t total_bytes = 0;
  uint64_t conv_base_offset = 0;
  uint32_t kv_heads_local = 0;
};

bool load_inkling2_config(const std::string& model_dir, Inkling2Config& out, std::string& err);
Plan build_plan(const Inkling2Config& cfg, const std::vector<ExpertPrecision>& precisions);
CacheLayout build_cache_layout(const Inkling2Config& cfg, const Plan& plan, uint32_t max_ctx,
                               uint32_t max_prompt_rows, uint32_t kv_heads_local);

}  // namespace bf::inkling2
