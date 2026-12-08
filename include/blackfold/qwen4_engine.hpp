#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bf {

struct Qwen4EngineOptions {
  int max_ctx = 8192;            // KV cache capacity (tokens)
  int max_batch_rows = 64;       // Max rows per prefill chunk
  bool pin_pcores = true;        // Pin host thread to GB10 X925 P-cores (5-9,15-19)
  int override_top_k = 0;        // 0 = use config.json num_experts_per_tok (4 or 8)
  bool quantize_w8a16 = true;    // Online BF16 -> W8A16 INT8 for lm_head, HC, shared, routers
  bool use_cuda_graph = true;    // Capture entire 40-layer W=1 decode step into one CUDA Graph
  bool zero_copy_ple = true;     // Register mmap'd PLE shards read-only on GB10 unified memory
};

struct Qwen4Stats {
  double load_ms = 0.0;
  double graph_capture_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int prompt_tokens = 0;
  int generated_tokens = 0;
  size_t device_weight_bytes = 0;
  size_t device_kv_bytes = 0;
  bool ple_zero_copy_active = false;
  bool cuda_graph_active = false;
};

class Qwen4Engine {
 public:
  Qwen4Engine();
  ~Qwen4Engine();
  Qwen4Engine(const Qwen4Engine&) = delete;
  Qwen4Engine& operator=(const Qwen4Engine&) = delete;

  bool load(const std::string& model_dir, const Qwen4EngineOptions& opts, std::string& err);
  void reset();

  // Feed a prompt (token IDs), returning the greedy next token ID after the last prompt token.
  bool prefill(const std::vector<uint32_t>& tokens, uint32_t& next_token, std::string& err);

  // Feed one token ID, returning the next greedy token ID.
  bool decode_step(uint32_t token_id, uint32_t& next_token, std::string& err);

  // Convenience greedy generation loop calling on_token(token_id) as each token is produced.
  bool generate_greedy(const std::vector<uint32_t>& prompt_tokens, int max_new_tokens,
                       const std::function<bool(uint32_t)>& on_token,
                       std::vector<uint32_t>& generated, std::string& err);

  const Qwen4Stats& stats() const;
  int vocab_size() const;
  int eos_token_id() const;
  int top_k() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf
