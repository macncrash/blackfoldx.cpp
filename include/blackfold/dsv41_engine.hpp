#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "blackfold/dsv41_config.hpp"

namespace bf::dsv41 {

struct Dsv41EngineOptions {
  std::string model_dir;        // contains config.json
  std::string cache_dir;        // contains rank{r}of{w}-*.bin
  std::string kit_dir;          // contains aot/, cubins/, rope-*.f32, engram.json
  std::string engram_dir;       // contains engram safetensors
  std::string token_map_path;   // dsv41_token_map.json
  std::vector<std::string> rdma_devices;  // e.g. {"rocep1s0f1", "roceP2p1s0f1"}
  std::string master_host = "127.0.0.1";
  uint16_t master_port = 29620;
  uint32_t rank = 0;
  uint32_t world = 2;
  size_t pool_cap = 65536;
  bool use_dspark = true;
  bool use_graphs = true;
  bool use_side_stream = true;
  bool prefix_cache = true;
};

struct Dsv41GenerateParams {
  int max_tokens = 256;
  float temperature = 0.0f;
  float top_p = 0.95f;
  int top_k = 0;
  uint64_t seed = 42;
  std::vector<int32_t> stop_token_ids;
};

struct Dsv41GenerateStats {
  size_t prompt_tokens = 0;
  size_t generated_tokens = 0;
  size_t verify_rounds = 0;
  size_t draft_accepted = 0;
  size_t draft_proposed = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double total_ms = 0.0;
  bool hit_eos = false;
  size_t prefix_cache_hit_tokens = 0;
};

using TokenCallback = std::function<bool(int32_t token_id)>;
using TickCallback = std::function<bool()>;

class DeepSeekV41Engine {
 public:
  DeepSeekV41Engine();
  ~DeepSeekV41Engine();
  DeepSeekV41Engine(const DeepSeekV41Engine&) = delete;
  DeepSeekV41Engine& operator=(const DeepSeekV41Engine&) = delete;

  bool load(const Dsv41EngineOptions& opts, std::string& err);
  void unload();

  const Dsv41Config& config() const;
  uint32_t rank() const;
  uint32_t world() const;
  uint32_t num_rdma_rails() const;
  bool is_loaded() const;

  // Rank 0 only: runs full prefill + speculative DSpark decode loop in lockstep with followers.
  bool generate(const std::vector<int32_t>& prompt_ids, const Dsv41GenerateParams& params,
                std::vector<int32_t>& out_tokens, Dsv41GenerateStats& stats,
                const TokenCallback& on_token, std::string& err,
                const TickCallback& on_tick = nullptr);

  // Rank 0 only: runs lockstep prefill on `prompt_ids` and returns last-token collapsed hidden
  // states after each layer ([layers * hidden] FP32) and final collapse_norm output ([hidden] FP32).
  bool dump_prompt_hiddens(const std::vector<int32_t>& prompt_ids,
                           std::vector<float>& out_layer_hiddens,
                           std::vector<float>& out_final_hidden, std::string& err);

  // Rank 0 only: teacher-forced exact logits evaluation over continuation tokens
  // `tokens[prompt_len .. tokens.size())`. Returns per-position top-K `(id, logit)`,
  // exact `logsumexp`, and exact `target_logprob` across full vocab.
  bool eval_teacher_forced_logits(const std::vector<int32_t>& tokens, size_t prompt_len,
                                  uint32_t topk, std::vector<int32_t>& out_ids,
                                  std::vector<float>& out_vals, std::vector<float>& out_logsumexp,
                                  std::vector<float>& out_target_logprob, std::string& err);

  // Follower ranks (1..world-1): blocks serving lockstep commands from Rank 0.
  bool run_follower_loop(std::string& err);

  // Rank 0 only: sends CMD_SHUTDOWN to followers.
  void send_shutdown();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf::dsv41
