#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bf::glm5 {

struct Glm5Config {
  std::string model_type = "glm5_next";
  uint32_t hidden_size = 4096;
  uint32_t num_hidden_layers = 45;
  uint32_t vocab_size = 154880;
  float rms_norm_eps = 1e-5f;

  uint32_t first_k_dense_replace = 3;
  uint32_t intermediate_size = 12288;
  uint32_t n_routed_experts = 288;
  uint32_t n_shared_experts = 1;
  uint32_t num_experts_per_tok = 8;
  uint32_t moe_intermediate_size = 2048;
  float routed_scaling_factor = 2.5f;
  bool norm_topk_prob = true;
  float swiglu_limit = 10.0f;

  // KDA linear attention
  uint32_t kda_num_heads = 64;
  uint32_t kda_head_dim = 128;
  uint32_t kda_conv_kernel = 4;
  float kda_gate_lower_bound = -5.0f;

  // MLA + DSA sparse attention
  uint32_t mla_num_heads = 64;
  uint32_t q_lora_rank = 1536;
  uint32_t kv_lora_rank = 512;
  uint32_t qk_nope_head_dim = 256;
  uint32_t qk_rope_head_dim = 0;
  uint32_t v_head_dim = 256;
  uint32_t index_n_heads = 32;
  uint32_t index_head_dim = 128;
  uint32_t index_topk = 2048;
  uint32_t index_kpool = 4;

  // Hyper-Connections (MHC)
  uint32_t hc_mult = 4;
  float hc_eps = 1e-6f;
  uint32_t hc_sinkhorn_iters = 20;

  // Per-layer flags (true = MLA/DSA, false = KDA linear attention)
  std::vector<bool> is_mla;
  std::vector<int32_t> eos_token_ids = {154820, 154827, 154829};

  bool is_exl3 = true;

  uint32_t key_width() const { return index_topk + index_kpool - 1u; }
  uint32_t topk_pools() const { return index_topk / index_kpool; }
  uint32_t num_kda_layers() const {
    uint32_t n = 0;
    for (bool m : is_mla) if (!m) ++n;
    return n;
  }
  uint32_t num_mla_layers() const {
    uint32_t n = 0;
    for (bool m : is_mla) if (m) ++n;
    return n;
  }
};

bool load_glm5_config(const std::string& model_dir, Glm5Config& out, std::string& err);

}  // namespace bf::glm5
