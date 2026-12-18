#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace bf {

enum class DType : uint8_t {
  Unknown,
  BF16,
  F16,
  F32,
  F64,
  I32,
  I64,
  I16,
  U16,
  U8,
  I8,
  F8_E4M3,
};

struct TensorView {
  std::string name;
  DType dtype = DType::Unknown;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t nbytes = 0;
};

// Fields read from config.json, including a Qwen4 `text_config` wrapper.
struct RuntimeModelConfig {
  int64_t hidden_size = 0;
  int64_t vocab_size = 0;
  int64_t num_hidden_layers = 0;
  int64_t num_attention_heads = 0;
  int64_t num_key_value_heads = 0;
  int64_t head_dim = 0;
  int64_t linear_num_key_heads = 0;
  int64_t linear_num_value_heads = 0;
  int64_t linear_key_head_dim = 0;
  int64_t linear_value_head_dim = 0;
  int64_t linear_conv_kernel_dim = 0;
  int64_t hc_count = 0;
  int64_t hc_lowrank = 0;
  int64_t indexer_n_heads = 0;
  int64_t indexer_kv_heads = 0;
  int64_t indexer_head_dim = 0;
  int64_t indexer_budget = 0;
  int64_t indexer_compress_ratio = 0;
  int64_t num_experts = 0;
  int64_t num_experts_per_tok = 0;
  int64_t moe_intermediate_size = 0;
  int64_t shared_expert_intermediate_size = 0;
  double rms_norm_eps = 0;
  double rope_theta = 0;
  double partial_rotary_factor = 0;
  int64_t eos_token_id = -1;
  int64_t bos_token_id = -1;
  std::vector<int64_t> ple_layer_ids;
  int64_t ple_conv_kernel_size = 0;
  int64_t ngram_size = 0;
  int64_t heads_per_ngram = 0;
  int64_t split_ngram_parts = 0;
  std::vector<std::string> layer_types;
};

// Page-aligned mmap of one safetensors shard. `base` is valid until the
// owning SafetensorsStore is destroyed (cudaHostRegister read-only on GB10).
struct MappedShard {
  std::string filename;
  const void* base = nullptr;
  size_t len = 0;
};

// Memory-maps a single .safetensors file or a sharded directory
// (model.safetensors.index.json + model-*-of-*.safetensors). Move-only.
class SafetensorsStore {
 public:
  SafetensorsStore();
  ~SafetensorsStore();
  SafetensorsStore(SafetensorsStore&&) noexcept;
  SafetensorsStore& operator=(SafetensorsStore&&) noexcept;
  SafetensorsStore(const SafetensorsStore&) = delete;
  SafetensorsStore& operator=(const SafetensorsStore&) = delete;

  bool open(const std::string& dir_or_file, std::string& err);

  const TensorView* find(std::string_view name) const;
  std::vector<const TensorView*> all_tensors() const;
  size_t tensor_count() const;
  size_t shard_count() const;
  const RuntimeModelConfig& config() const;
  std::vector<MappedShard> mapped_shards() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf
