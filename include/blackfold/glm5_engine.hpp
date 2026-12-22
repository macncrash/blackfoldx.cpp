#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "blackfold/glm5_config.hpp"

namespace bf::glm5 {

struct Glm5EngineOptions {
  std::string model_dir;
  std::string drafter_dir;  // optional GLM-5.3-Flash-DFlash2 directory
  uint32_t max_ctx = 1048576;
  uint32_t max_prompt_rows = 256;
  uint32_t rank = 0;
  uint32_t world = 2;
  std::string tp_master = "127.0.0.1";
  uint16_t tp_port = 29640;
  std::vector<std::string> rdma_devices;
  int device_id = 0;
  bool use_nccl = false;
  bool fp8_kv = true;
  bool use_graphs = true;
  bool prefix_cache = true;
  bool w8a16_dense = true;
  std::string spec_mode = "auto";  // "auto" | "dflash" | "copy" | "none"
  bool dual_sam = true;
  int dual_sam_min_match = 8;
};

struct Glm5GenerateParams {
  int max_tokens = 256;
  float temperature = 0.0f;
  float top_p = 0.95f;
  int top_k = 0;
  uint64_t seed = 42;
  std::vector<int32_t> stop_token_ids;
};

struct Glm5GenerateStats {
  size_t prompt_tokens = 0;
  size_t generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double total_ms = 0.0;
  bool hit_eos = false;
  size_t prefix_cache_hit_tokens = 0;
  size_t dual_sam_rounds = 0;
  size_t dual_sam_accepted = 0;
};

using TokenCallback = std::function<bool(int32_t token_id)>;
using TickCallback = std::function<bool()>;

class Glm5Engine {
 public:
  Glm5Engine();
  ~Glm5Engine();
  Glm5Engine(const Glm5Engine&) = delete;
  Glm5Engine& operator=(const Glm5Engine&) = delete;

  bool load(const Glm5EngineOptions& opts, std::string& err);
  void unload();

  const Glm5Config& config() const;
  uint32_t rank() const;
  uint32_t world() const;
  bool is_loaded() const;

  static std::string format_chat_prompt(const std::string& system_prompt,
                                        const std::string& user_prompt,
                                        bool enable_thinking = false);

  bool generate(const std::vector<int32_t>& prompt_ids, const Glm5GenerateParams& params,
                std::vector<int32_t>& out_tokens, Glm5GenerateStats& stats,
                const TokenCallback& on_token, std::string& err,
                const TickCallback& on_tick = nullptr);

  bool dump_prompt_hiddens(const std::vector<int32_t>& prompt_ids,
                           std::vector<float>& layer_hiddens,
                           std::vector<float>& final_hidden,
                           std::string& err);

  bool eval_teacher_forced_logits(const std::vector<int32_t>& tokens, uint32_t prompt_len,
                                  uint32_t topk, std::vector<int32_t>& out_ids,
                                  std::vector<float>& out_vals, std::vector<float>& out_lse,
                                  std::vector<float>& out_target_lp, std::string& err);

  bool run_follower_loop(std::string& err);
  void send_shutdown();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf::glm5
