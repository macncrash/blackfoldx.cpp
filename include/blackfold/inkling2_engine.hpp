#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "blackfold/inkling2_config.hpp"
#include "blackfold/inkling2_vision.hpp"
#include "blackfold/kv_quant_hadamard.hpp"

namespace bf::inkling2 {

struct Inkling2EngineOptions {
  std::string model_dir;
  int device_id = 0;
  uint32_t max_ctx = 32768;
  uint32_t max_prompt_rows = 512;  // chunk size for prefill (<= 2048)
  uint32_t rank = 0;
  uint32_t world = 1;
  std::string tp_master = "127.0.0.1";
  uint16_t tp_port = 29630;
  std::vector<std::string> rdma_devices;
  bool use_nccl = false;
  bool q8_attn = false;
  bool q8_unembed = false;
  bf::kv::KvQuantMode kv_quant = bf::kv::KvQuantMode::Bf16;
  bool use_vision = true;
  uint32_t vision_max_tokens = kVisionDefaultMaxTokens;
  bool use_graphs = true;
  bool use_dspark = true;
  bool dual_sam = true;
  std::string spec_mode = "auto";  // "auto" | "dspark" | "copy" | "none"
  uint32_t draft_depth = 4;        // DSpark speculative lookahead (1..7)
  bool adaptive_draft = true;      // EWMA adaptive DSpark depth (2..6/7)
  bool prefix_cache = true;
  uint32_t max_batch_slots = 4;  // Concurrent KV slots for continuous batched decode (1..16)
};

struct Inkling2GenerateParams {
  int max_tokens = 256;
  float temperature = 0.0f;
  float top_p = 0.95f;
  int top_k = 0;
  uint64_t seed = 42;
  std::vector<int32_t> stop_token_ids;
};

struct Inkling2GenerateStats {
  size_t prompt_tokens = 0;
  size_t generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double total_ms = 0.0;
  bool hit_eos = false;
  size_t draft_rounds = 0;
  size_t draft_accepted = 0;
  size_t dual_sam_rounds = 0;
  size_t dual_sam_accepted = 0;
  size_t prefix_cache_hit_tokens = 0;
};

using TokenCallback = std::function<bool(int32_t token_id)>;
using TickCallback = std::function<bool()>;

class Inkling2Engine {
 public:
  Inkling2Engine();
  ~Inkling2Engine();
  Inkling2Engine(const Inkling2Engine&) = delete;
  Inkling2Engine& operator=(const Inkling2Engine&) = delete;

  bool load(const Inkling2EngineOptions& opts, std::string& err);
  void unload();

  const Inkling2Config& config() const;
  uint32_t rank() const;
  uint32_t world() const;
  bool is_loaded() const;
  bool has_vision() const;

  // Encode PNG/JPEG/BMP bytes on rank 0 using Inkling-2's BF16 vision tower.
  bool encode_image(const uint8_t* data, size_t len, EncodedInkling2Image& out, std::string& err);

  // Format chat prompt using Inkling-2's official <|message_*|> template.
  static std::string format_chat_prompt(const std::string& system_prompt,
                                        const std::string& user_prompt,
                                        double reasoning_effort = 0.0);

  bool generate(const std::vector<int32_t>& prompt_ids, const Inkling2GenerateParams& params,
                std::vector<int32_t>& out_tokens, Inkling2GenerateStats& stats,
                const TokenCallback& on_token, std::string& err,
                const TickCallback& on_tick = nullptr);

  // Multimodal generate: prompt_ids contains kImageTokenId (200054) placeholders whose
  // embeddings are replaced by vis_embeds_bf16 ([total_image_tokens, hidden_size] BF16).
  bool generate_multimodal(const std::vector<int32_t>& prompt_ids,
                           const std::vector<uint16_t>& vis_embeds_bf16,
                           const Inkling2GenerateParams& params,
                           std::vector<int32_t>& out_tokens, Inkling2GenerateStats& stats,
                           const TokenCallback& on_token, std::string& err,
                           const TickCallback& on_tick = nullptr);

  // Dump last-token hidden states across all layers (pre-MLP AttnRes-mixed, post-layer partial,
  // and final AttnRes-mixed hidden before unembed) as FP32 vectors on rank 0.
  bool dump_prompt_hiddens(const std::vector<int32_t>& prompt_ids,
                           std::vector<float>& out_pre_mlp,
                           std::vector<float>& out_post_layer,
                           std::vector<float>& out_final,
                           std::string& err);

  // Exact teacher-forced continuation log-probabilities & top-K distributions on rank 0.
  // For each position t in [0, target_ids.size()), computes exact log P(v | prompt, target[0..t-1]):
  //   - out_target_logp[t] = log P(target_ids[t])
  //   - out_entropy[t]     = -sum_v P(v) log P(v)
  //   - out_top_ids[t], out_top_logp[t]: top-K (id, log P) if top_k > 0
  //   - out_query_logp[t]: log P(v) for each v in query_ids[t] (when query_ids.size() == target_ids.size())
  bool eval_teacher_forced_logits(const std::vector<int32_t>& prompt_ids,
                                  const std::vector<int32_t>& target_ids,
                                  const std::vector<std::vector<int32_t>>& query_ids,
                                  std::vector<float>& out_target_logp,
                                  std::vector<float>& out_entropy,
                                  std::vector<std::vector<int32_t>>& out_top_ids,
                                  std::vector<std::vector<float>>& out_top_logp,
                                  std::vector<std::vector<float>>& out_query_logp,
                                  int top_k,
                                  std::string& err);

  // Follower loop for world > 1 (ranks 1..world-1).
  bool run_follower_loop(std::string& err);
  void send_shutdown();

  // Multi-slot continuous-batching API (for bf::SessionPool on world == 1):
  // Global KV rings are partitioned zero-copy across `max_batch_slots()` slots, while
  // sliding-window KV rings and 4-tap conv states are replicated per slot.
  int max_batch_slots() const noexcept;
  uint32_t slot_max_ctx() const noexcept;
  bool begin_prefill_slot(int slot_id, const std::vector<int32_t>& prompt_ids,
                          int& start_offset, std::string& err);
  bool step_prefill_slot(int slot_id, const std::vector<int32_t>& prompt_ids,
                         const Inkling2GenerateParams& params, int& offset, bool& done,
                         int32_t& first_token, std::string& err);
  bool decode_batch_slots(const std::vector<int>& slot_ids,
                          const std::vector<int32_t>& input_tokens,
                          const std::vector<Inkling2GenerateParams>& params,
                          std::vector<int32_t>& out_tokens,
                          std::string& err);
  bool supports_single_slot_spec() const noexcept;
  bool decode_single_slot_spec(int slot_id, int32_t input_token,
                               const Inkling2GenerateParams& params, int max_steps,
                               int32_t eos_id, int32_t im_end_id,
                               std::vector<int32_t>& out_tokens,
                               std::string& err);
  void release_slot(int slot_id);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf::inkling2
