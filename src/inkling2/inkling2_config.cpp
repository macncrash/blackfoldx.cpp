#include "blackfold/inkling2_config.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string_view>

namespace bf::inkling2 {
namespace {

struct JsonCursor {
  std::string_view s;
  size_t i = 0;

  void skip_ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }
  char peek() {
    skip_ws();
    return i < s.size() ? s[i] : '\0';
  }
  bool consume(char c) {
    skip_ws();
    if (i < s.size() && s[i] == c) {
      ++i;
      return true;
    }
    return false;
  }
  bool parse_string(std::string& out) {
    skip_ws();
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (c == '\\' && i < s.size()) {
        char e = s[i++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }
  bool parse_number(double& out) {
    skip_ws();
    size_t start = i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '.' ||
                            s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
      ++i;
    }
    if (i == start) return false;
    std::string tmp(s.substr(start, i - start));
    char* end = nullptr;
    out = std::strtod(tmp.c_str(), &end);
    return end == tmp.c_str() + tmp.size();
  }
  bool parse_bool(bool& out) {
    skip_ws();
    if (s.compare(i, 4, "true") == 0) {
      i += 4;
      out = true;
      return true;
    }
    if (s.compare(i, 5, "false") == 0) {
      i += 5;
      out = false;
      return true;
    }
    return false;
  }
  bool parse_u32_array(std::vector<uint32_t>& out) {
    out.clear();
    if (!consume('[')) return false;
    if (peek() == ']') {
      consume(']');
      return true;
    }
    while (true) {
      double v = 0;
      if (!parse_number(v)) return false;
      out.push_back(static_cast<uint32_t>(v));
      if (consume(',')) continue;
      return consume(']');
    }
  }
  bool skip_value() {
    char c = peek();
    if (c == '"') {
      std::string dummy;
      return parse_string(dummy);
    }
    if (c == '{') {
      consume('{');
      if (peek() == '}') return consume('}');
      while (true) {
        std::string k;
        if (!parse_string(k) || !consume(':') || !skip_value()) return false;
        if (consume(',')) continue;
        return consume('}');
      }
    }
    if (c == '[') {
      consume('[');
      if (peek() == ']') return consume(']');
      while (true) {
        if (!skip_value()) return false;
        if (consume(',')) continue;
        return consume(']');
      }
    }
    if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
    if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
    if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
    double d = 0;
    return parse_number(d);
  }
};

bool parse_loop_obj(JsonCursor& cur, LoopConfig& lp) {
  if (!cur.consume('{')) return false;
  lp.enabled = true;
  if (cur.peek() == '}') return cur.consume('}');
  while (true) {
    std::string k;
    if (!cur.parse_string(k) || !cur.consume(':')) return false;
    double num = 0;
    bool b = false;
    if (k == "core_start" && cur.parse_number(num)) {
      lp.core_start = static_cast<uint32_t>(num);
    } else if (k == "core_end" && cur.parse_number(num)) {
      lp.core_end = static_cast<uint32_t>(num);
    } else if (k == "num_passes" && cur.parse_number(num)) {
      lp.passes = static_cast<uint32_t>(num);
    } else if (k == "gate_rank" && cur.parse_number(num)) {
      lp.gate_rank = static_cast<uint32_t>(num);
    } else if (k == "is_varloop" && cur.parse_bool(b)) {
      lp.is_varloop = b;
    } else {
      if (!cur.skip_value()) return false;
    }
    if (cur.consume(',')) continue;
    return cur.consume('}');
  }
}

bool parse_vision_obj(JsonCursor& cur, VisionConfig& v) {
  if (cur.peek() == 'n') return cur.skip_value();
  if (!cur.consume('{')) return false;
  v.enabled = true;
  if (cur.peek() == '}') return cur.consume('}');
  while (true) {
    std::string k;
    if (!cur.parse_string(k) || !cur.consume(':')) return false;
    double num = 0;
    if (k == "hidden_size" && cur.parse_number(num)) {
      v.hidden_size = static_cast<uint32_t>(num);
    } else if (k == "num_hidden_layers" && cur.parse_number(num)) {
      v.num_hidden_layers = static_cast<uint32_t>(num);
    } else if (k == "num_attention_heads" && cur.parse_number(num)) {
      v.num_attention_heads = static_cast<uint32_t>(num);
    } else if (k == "native_patch_size" && cur.parse_number(num)) {
      v.native_patch_size = static_cast<uint32_t>(num);
    } else if (k == "adapter_merge_size" && cur.parse_number(num)) {
      v.adapter_merge_size = static_cast<uint32_t>(num);
    } else if (k == "projection_hidden_dim" && cur.parse_number(num)) {
      v.projection_hidden_dim = static_cast<uint32_t>(num);
    } else if (k == "posemb_grid_size" && cur.parse_number(num)) {
      v.posemb_grid_size = static_cast<uint32_t>(num);
    } else if (k == "layer_norm_eps" && cur.parse_number(num)) {
      v.layer_norm_eps = static_cast<float>(num);
    } else {
      if (!cur.skip_value()) return false;
    }
    if (cur.consume(',')) continue;
    return cur.consume('}');
  }
}

bool parse_mtp_obj(JsonCursor& cur, MtpConfig& mtp) {
  if (cur.peek() == 'n') return cur.skip_value();
  if (!cur.consume('{')) return false;
  mtp.enabled = true;
  if (cur.peek() == '}') return cur.consume('}');
  while (true) {
    std::string k;
    if (!cur.parse_string(k) || !cur.consume(':')) return false;
    double num = 0;
    if (k == "hidden_size" && cur.parse_number(num)) {
      mtp.hidden_size = static_cast<uint32_t>(num);
    } else if (k == "num_hidden_layers" && cur.parse_number(num)) {
      mtp.num_hidden_layers = static_cast<uint32_t>(num);
    } else if (k == "num_attention_heads" && cur.parse_number(num)) {
      mtp.num_attention_heads = static_cast<uint32_t>(num);
    } else if (k == "num_key_value_heads" && cur.parse_number(num)) {
      mtp.num_key_value_heads = static_cast<uint32_t>(num);
    } else if (k == "head_dim" && cur.parse_number(num)) {
      mtp.head_dim = static_cast<uint32_t>(num);
    } else if (k == "intermediate_size" && cur.parse_number(num)) {
      mtp.intermediate_size = static_cast<uint32_t>(num);
    } else if (k == "sliding_window_size" && cur.parse_number(num)) {
      mtp.sliding_window_size = static_cast<uint32_t>(num);
    } else if (k == "block_size" && cur.parse_number(num)) {
      mtp.block_size = static_cast<uint32_t>(num);
    } else if (k == "markov_rank" && cur.parse_number(num)) {
      mtp.markov_rank = static_cast<uint32_t>(num);
    } else if (k == "rope_theta" && cur.parse_number(num)) {
      mtp.rope_theta = static_cast<float>(num);
    } else if (k == "rms_norm_eps" && cur.parse_number(num)) {
      mtp.rms_norm_eps = static_cast<float>(num);
    } else if (k == "local_layer_ids") {
      if (!cur.parse_u32_array(mtp.local_layer_ids)) return false;
    } else if (k == "target_layer_ids") {
      if (!cur.parse_u32_array(mtp.target_layer_ids)) return false;
    } else {
      if (!cur.skip_value()) return false;
    }
    if (cur.consume(',')) continue;
    return cur.consume('}');
  }
}

bool parse_text_obj(JsonCursor& cur, Inkling2Config& out) {
  if (!cur.consume('{')) return false;
  if (cur.peek() == '}') return cur.consume('}');
  while (true) {
    std::string k;
    if (!cur.parse_string(k) || !cur.consume(':')) return false;
    double num = 0;
    if (k == "hidden_size" && cur.parse_number(num)) {
      out.hidden_size = static_cast<uint32_t>(num);
    } else if (k == "num_hidden_layers" && cur.parse_number(num)) {
      out.num_hidden_layers = static_cast<uint32_t>(num);
    } else if (k == "vocab_size" && cur.parse_number(num)) {
      out.vocab_size = static_cast<uint32_t>(num);
    } else if (k == "unpadded_vocab_size" && cur.parse_number(num)) {
      out.unpadded_vocab_size = static_cast<uint32_t>(num);
    } else if (k == "num_attention_heads" && cur.parse_number(num)) {
      out.global_heads.q = static_cast<uint32_t>(num);
    } else if (k == "num_key_value_heads" && cur.parse_number(num)) {
      out.global_heads.kv = static_cast<uint32_t>(num);
    } else if (k == "head_dim" && cur.parse_number(num)) {
      out.global_heads.dim = static_cast<uint32_t>(num);
    } else if (k == "swa_num_attention_heads" && cur.parse_number(num)) {
      out.local_heads.q = static_cast<uint32_t>(num);
    } else if (k == "swa_num_key_value_heads" && cur.parse_number(num)) {
      out.local_heads.kv = static_cast<uint32_t>(num);
    } else if (k == "swa_head_dim" && cur.parse_number(num)) {
      out.local_heads.dim = static_cast<uint32_t>(num);
    } else if (k == "sliding_window_size" && cur.parse_number(num)) {
      out.sliding_window_size = static_cast<uint32_t>(num);
    } else if (k == "d_rel" && cur.parse_number(num)) {
      out.d_rel = static_cast<uint32_t>(num);
    } else if (k == "rel_extent" && cur.parse_number(num)) {
      out.rel_extent = static_cast<uint32_t>(num);
    } else if (k == "log_scaling_n_floor" && cur.parse_number(num)) {
      out.log_scaling_n_floor = static_cast<uint32_t>(num);
    } else if (k == "log_scaling_alpha" && cur.parse_number(num)) {
      out.log_scaling_alpha = static_cast<float>(num);
    } else if (k == "rms_norm_eps" && cur.parse_number(num)) {
      out.rms_norm_eps = static_cast<float>(num);
    } else if (k == "qk_l2_clip_threshold" && cur.parse_number(num)) {
      out.qk_l2_clip_threshold = static_cast<float>(num);
    } else if (k == "rel_l2_clip_threshold" && cur.parse_number(num)) {
      out.rel_l2_clip_threshold = static_cast<float>(num);
    } else if (k == "n_layers_per_attn_res_block" && cur.parse_number(num)) {
      out.n_layers_per_attn_res_block = static_cast<uint32_t>(num);
    } else if (k == "n_routed_experts" && cur.parse_number(num)) {
      out.n_routed_experts = static_cast<uint32_t>(num);
    } else if (k == "num_experts_per_tok" && cur.parse_number(num)) {
      out.num_experts_per_tok = static_cast<uint32_t>(num);
    } else if (k == "intermediate_size" && cur.parse_number(num)) {
      out.intermediate_size = static_cast<uint32_t>(num);
    } else if (k == "route_scale" && cur.parse_number(num)) {
      out.route_scale = static_cast<float>(num);
    } else if (k == "mlp_gate_softcap" && cur.parse_number(num)) {
      out.mlp_gate_softcap = static_cast<float>(num);
    } else if (k == "mlp_up_softcap" && cur.parse_number(num)) {
      out.mlp_up_softcap = static_cast<float>(num);
    } else if (k == "final_logit_softcapping" && cur.parse_number(num)) {
      out.final_logit_softcapping = static_cast<float>(num);
    } else if (k == "model_max_length" && cur.parse_number(num)) {
      out.model_max_length = static_cast<uint32_t>(num);
    } else if (k == "loop_config") {
      if (cur.peek() == 'n') {
        if (!cur.skip_value()) return false;
      } else if (!parse_loop_obj(cur, out.loop)) {
        return false;
      }
    } else {
      if (!cur.skip_value()) return false;
    }
    if (cur.consume(',')) continue;
    return cur.consume('}');
  }
}

uint32_t align_up_u32(uint32_t v, uint32_t a) {
  return ((v + a - 1u) / a) * a;
}

}  // namespace

bool load_inkling2_config(const std::string& model_dir, Inkling2Config& out, std::string& err) {
  out = Inkling2Config{};
  const std::string path = model_dir + "/config.json";
  std::ifstream in(path);
  if (!in) {
    err = "cannot open " + path;
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string body = ss.str();

  JsonCursor cur{body, 0};
  if (!cur.consume('{')) {
    err = "config.json is not a JSON object";
    return false;
  }
  bool saw_text = false;
  while (cur.peek() != '}') {
    std::string k;
    if (!cur.parse_string(k) || !cur.consume(':')) {
      err = "malformed config.json";
      return false;
    }
    double num = 0;
    if (k == "model_type") {
      if (!cur.parse_string(out.model_type)) {
        err = "bad model_type";
        return false;
      }
    } else if (k == "eos_token_id" && cur.parse_number(num)) {
      out.eos_token_id = static_cast<uint32_t>(num);
    } else if (k == "text_config") {
      if (!parse_text_obj(cur, out)) {
        err = "failed to parse text_config";
        return false;
      }
      saw_text = true;
    } else if (k == "vision_config") {
      if (!parse_vision_obj(cur, out.vision)) {
        err = "failed to parse vision_config";
        return false;
      }
    } else if (k == "mtp_config") {
      if (!parse_mtp_obj(cur, out.mtp)) {
        err = "failed to parse mtp_config";
        return false;
      }
    } else {
      if (!cur.skip_value()) {
        err = "failed to skip key " + k;
        return false;
      }
    }
    if (!cur.consume(',')) break;
  }
  if (!saw_text) {
    err = "config.json missing text_config";
    return false;
  }
  if (out.local_heads.q == 0) out.local_heads = out.global_heads;
  if (out.hidden_size == 0 || out.num_hidden_layers == 0 || out.n_routed_experts == 0) {
    err = "incomplete Inkling-2 text_config dimensions";
    return false;
  }
  if (out.loop.enabled && out.loop.is_varloop) {
    err = "variable-loop Inkling-2 checkpoints are not supported";
    return false;
  }
  return true;
}

Plan build_plan(const Inkling2Config& cfg, const std::vector<ExpertPrecision>& precisions) {
  Plan p;
  p.layers.resize(cfg.num_hidden_layers);
  for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
    LayerPlan lp{};
    lp.is_global = is_global_layer(i);
    lp.heads = cfg.heads_for(i);
    lp.extent = cfg.extent_for(i);
    lp.boundary = (i % cfg.n_layers_per_attn_res_block) == 0u;
    lp.blocks_in = (i + cfg.n_layers_per_attn_res_block - 1u) / cfg.n_layers_per_attn_res_block;
    lp.attn_queries = (i == 0u) ? 0u : (lp.is_global ? 3u : 1u);
    lp.precision = (i < precisions.size()) ? precisions[i] : ExpertPrecision::Nvfp4;
    p.layers[i] = lp;
  }

  auto push_visit = [&](uint32_t layer, uint32_t pass) {
    VisitPlan v{};
    v.layer = layer;
    v.pass = pass;
    v.cache_slot = static_cast<uint32_t>(p.visits.size());
    v.has_messages = cfg.loop.enabled && (pass >= 2u);
    p.visits.push_back(v);
  };

  if (cfg.loop.enabled) {
    for (uint32_t i = 0; i < cfg.loop.core_start; ++i) push_visit(i, 0);
    for (uint32_t pass = 1; pass <= cfg.loop.passes; ++pass) {
      for (uint32_t i = cfg.loop.core_start; i < cfg.loop.core_end; ++i) push_visit(i, pass);
    }
    for (uint32_t i = cfg.loop.core_end; i < cfg.num_hidden_layers; ++i) push_visit(i, 0);
  } else {
    for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) push_visit(i, 0);
  }
  return p;
}

CacheLayout build_cache_layout(const Inkling2Config& cfg, const Plan& plan, uint32_t max_ctx,
                               uint32_t max_prompt_rows, uint32_t kv_heads_local) {
  CacheLayout out;
  out.kv_heads_local = kv_heads_local;
  out.slots.resize(plan.visits.size());
  const uint64_t kv_width = static_cast<uint64_t>(kv_heads_local) * kHeadDim;
  const uint64_t conv_values = 3ull * (2ull * kv_width + 2ull * cfg.hidden_size);
  const uint64_t conv_bytes = conv_values * sizeof(float);

  uint64_t off = 0;
  for (size_t i = 0; i < plan.visits.size(); ++i) {
    const auto& lp = plan.layers[plan.visits[i].layer];
    const uint32_t rows = std::min(max_prompt_rows, max_ctx);
    const uint32_t ring = lp.is_global
                              ? align_up_u32(max_ctx, 64u)
                              : align_up_u32(cfg.sliding_window_size + rows - 1u, 64u);
    const uint64_t kv_bytes =
        static_cast<uint64_t>(ring) * 2ull * kv_width * sizeof(uint16_t);
    out.slots[i].kv_offset = off;
    out.slots[i].kv_bytes = kv_bytes;
    out.slots[i].ring = ring;
    out.slots[i].conv_bytes = conv_bytes;
    off += kv_bytes;
  }
  out.conv_base_offset = off;
  for (auto& s : out.slots) {
    s.conv_offset = off;
    off += s.conv_bytes;
  }
  out.total_bytes = off;
  return out;
}

}  // namespace bf::inkling2
