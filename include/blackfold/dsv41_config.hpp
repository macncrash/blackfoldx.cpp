#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bf::dsv41 {

constexpr int kMaxLayers = 48;

struct Dsv41Config {
  int layers = 40;
  int draft_layers = 3;
  int hidden = 5120;
  int vocab = 129280;
  int heads = 64;
  int head_dim = 512;
  int rope_dim = 64;
  int q_lora = 1280;
  int o_lora = 1024;
  int o_groups = 8;
  int window = 128;
  int experts = 384;
  int top_k = 6;
  int expert_width = 2304;
  int shared_experts = 1;
  float routed_scaling = 1.5f;
  float swiglu_limit = 10.0f;
  float eps = 1e-20f;

  std::array<uint8_t, kMaxLayers> ratios{};
  std::vector<int> kv_sources;
  std::vector<int> index_sources;
  int index_heads = 32;
  int index_head_dim = 128;
  int index_topk = 512;
  int candidate_source = 20;
  int candidate_blocks = 2048;
  int candidate_block = 8;

  int hc = 4;
  int hc_iters = 20;
  float hc_eps = 1e-6f;

  std::vector<int> engram_layers;
  std::array<uint64_t, 2> engram_rows{0, 0};
  int engram_heads = 8;
  int engram_head_dim = 256;
  int engram_ngram = 4;
  int engram_vocab = 16000000;
  uint32_t engram_pad = 2;
  int engram_compressed_vocab = 99092;

  int dspark_block = 5;
  uint32_t dspark_noise = 128799;
  std::vector<int> dspark_taps;
  int markov_rank = 256;
  int draft_experts = 128;
  int draft_top_k = 3;

  int max_position = 1048576;
  uint32_t bos = 0;
  uint32_t eos = 1;
  int32_t image_token_id = 129264;

  bool has_kv_source(int layer) const {
    for (int v : kv_sources)
      if (v == layer) return true;
    return false;
  }
  bool has_index_source(int layer) const {
    for (int v : index_sources)
      if (v == layer) return true;
    return false;
  }
  bool has_engram(int layer) const {
    for (int v : engram_layers)
      if (v == layer) return true;
    return false;
  }
  int engram_slot(int layer) const {
    for (size_t i = 0; i < engram_layers.size(); ++i)
      if (engram_layers[i] == layer) return static_cast<int>(i);
    return -1;
  }
  int kv_source_slot(int layer) const {
    for (size_t i = 0; i < kv_sources.size(); ++i)
      if (kv_sources[i] == layer) return static_cast<int>(i);
    return -1;
  }
  int active_kv_source(int layer) const {
    int best = -1;
    for (int v : kv_sources) {
      if (v <= layer) best = v;
    }
    return best;
  }
  int active_index_source(int layer) const {
    int best = -1;
    for (int v : index_sources) {
      if (v <= layer) best = v;
    }
    return best;
  }
};

struct Dsv41Split {
  uint32_t rank = 0;
  uint32_t world = 2;

  int heads(const Dsv41Config& c) const { return c.heads / static_cast<int>(world); }
  int groups(const Dsv41Config& c) const { return c.o_groups / static_cast<int>(world); }
  int inter(const Dsv41Config& c) const { return c.expert_width / static_cast<int>(world); }
  int vocab(const Dsv41Config& c) const { return c.vocab / static_cast<int>(world); }
  int engram_cols_per_rank(const Dsv41Config& c) const {
    return (c.engram_ngram - 1) * c.engram_heads / static_cast<int>(world);
  }
  int engram_rows(const Dsv41Config& c) const {
    return engram_cols_per_rank(c) * c.engram_head_dim;
  }

  std::pair<int, int> range(int per) const {
    return {static_cast<int>(rank) * per, static_cast<int>(rank + 1) * per};
  }
  std::pair<int, int> wq_b_cols(const Dsv41Config& c) const { return range(heads(c) * c.head_dim); }
  std::pair<int, int> head_span(const Dsv41Config& c) const {
    return {static_cast<int>(rank) * heads(c), heads(c)};
  }
  std::pair<int, int> wo_a_groups(const Dsv41Config& c) const {
    return {static_cast<int>(rank) * groups(c), groups(c)};
  }
  std::pair<int, int> wo_b_rows(const Dsv41Config& c) const { return range(groups(c) * c.o_lora); }
  std::pair<int, int> expert_half(const Dsv41Config& c) const { return range(inter(c)); }
  std::pair<int, int> engram_row_range(const Dsv41Config& c) const { return range(engram_rows(c)); }
  std::pair<int, int> head_cols(const Dsv41Config& c) const { return range(vocab(c)); }
};

bool load_dsv41_config(const std::string& model_dir, Dsv41Config& out, std::string& err);

}  // namespace bf::dsv41
