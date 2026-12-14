#include "blackfold/glm5_config.hpp"

#include <cstdlib>
#include <fstream>
#include <sstream>

namespace bf::glm5 {
namespace {

bool extract_section(const std::string& json, const std::string& key, std::string& out) {
  const std::string needle = "\"" + key + "\"";
  size_t p = json.find(needle);
  if (p == std::string::npos) return false;
  p = json.find('{', p + needle.size());
  if (p == std::string::npos) return false;
  int depth = 0;
  bool in_str = false;
  for (size_t i = p; i < json.size(); ++i) {
    char c = json[i];
    if (c == '"' && (i == 0 || json[i - 1] != '\\')) in_str = !in_str;
    if (in_str) continue;
    if (c == '{') ++depth;
    else if (c == '}') {
      --depth;
      if (depth == 0) {
        out = json.substr(p, i - p + 1);
        return true;
      }
    }
  }
  return false;
}

bool find_num(const std::string& s, const std::string& key, double& out) {
  const std::string needle = "\"" + key + "\"";
  size_t p = s.find(needle);
  if (p == std::string::npos) return false;
  p = s.find(':', p + needle.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
  char* end = nullptr;
  const double v = std::strtod(s.c_str() + p, &end);
  if (end == s.c_str() + p) return false;
  out = v;
  return true;
}

bool find_bool(const std::string& s, const std::string& key, bool& out) {
  const std::string needle = "\"" + key + "\"";
  size_t p = s.find(needle);
  if (p == std::string::npos) return false;
  p = s.find(':', p + needle.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
  if (s.compare(p, 4, "true") == 0) { out = true; return true; }
  if (s.compare(p, 5, "false") == 0) { out = false; return true; }
  return false;
}

bool find_string_array(const std::string& s, const std::string& key, std::vector<std::string>& out) {
  out.clear();
  const std::string needle = "\"" + key + "\"";
  size_t p = s.find(needle);
  if (p == std::string::npos) return false;
  p = s.find('[', p + needle.size());
  if (p == std::string::npos) return false;
  const size_t e = s.find(']', p + 1);
  if (e == std::string::npos) return false;
  size_t i = p + 1;
  while (i < e) {
    size_t q0 = s.find('"', i);
    if (q0 == std::string::npos || q0 >= e) break;
    size_t q1 = s.find('"', q0 + 1);
    if (q1 == std::string::npos || q1 >= e) break;
    out.push_back(s.substr(q0 + 1, q1 - q0 - 1));
    i = q1 + 1;
  }
  return !out.empty();
}

bool find_int_array(const std::string& s, const std::string& key, std::vector<int32_t>& out) {
  out.clear();
  const std::string needle = "\"" + key + "\"";
  size_t p = s.find(needle);
  if (p == std::string::npos) return false;
  p = s.find('[', p + needle.size());
  if (p == std::string::npos) return false;
  const size_t e = s.find(']', p + 1);
  if (e == std::string::npos) return false;
  size_t i = p + 1;
  while (i < e) {
    while (i < e && (s[i] == ' ' || s[i] == ',' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    if (i >= e) break;
    char* end = nullptr;
    long v = std::strtol(s.c_str() + i, &end, 10);
    if (end == s.c_str() + i) break;
    out.push_back(static_cast<int32_t>(v));
    i = static_cast<size_t>(end - s.c_str());
  }
  return !out.empty();
}

}  // namespace

bool load_glm5_config(const std::string& model_dir, Glm5Config& out, std::string& err) {
  const std::string path = model_dir + "/config.json";
  std::ifstream ifs(path);
  if (!ifs) {
    err = "cannot open " + path;
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string raw = oss.str();

  std::string tc = raw;
  std::string extracted;
  if (extract_section(raw, "text_config", extracted)) tc = extracted;

  double v = 0;
  if (find_num(tc, "hidden_size", v)) out.hidden_size = static_cast<uint32_t>(v);
  if (find_num(tc, "num_hidden_layers", v)) out.num_hidden_layers = static_cast<uint32_t>(v);
  if (find_num(tc, "vocab_size", v)) out.vocab_size = static_cast<uint32_t>(v);
  if (find_num(tc, "rms_norm_eps", v)) out.rms_norm_eps = static_cast<float>(v);
  if (find_num(tc, "first_k_dense_replace", v)) out.first_k_dense_replace = static_cast<uint32_t>(v);
  if (find_num(tc, "intermediate_size", v)) out.intermediate_size = static_cast<uint32_t>(v);
  if (find_num(tc, "n_routed_experts", v)) out.n_routed_experts = static_cast<uint32_t>(v);
  if (find_num(tc, "n_shared_experts", v)) out.n_shared_experts = static_cast<uint32_t>(v);
  if (find_num(tc, "num_experts_per_tok", v)) out.num_experts_per_tok = static_cast<uint32_t>(v);
  if (find_num(tc, "moe_intermediate_size", v)) out.moe_intermediate_size = static_cast<uint32_t>(v);
  if (find_num(tc, "routed_scaling_factor", v)) out.routed_scaling_factor = static_cast<float>(v);
  find_bool(tc, "norm_topk_prob", out.norm_topk_prob);
  if (find_num(tc, "swiglu_limit", v)) out.swiglu_limit = static_cast<float>(v);
  if (find_num(tc, "num_attention_heads", v)) out.mla_num_heads = static_cast<uint32_t>(v);
  if (find_num(tc, "q_lora_rank", v)) out.q_lora_rank = static_cast<uint32_t>(v);
  if (find_num(tc, "kv_lora_rank", v)) out.kv_lora_rank = static_cast<uint32_t>(v);
  if (find_num(tc, "qk_nope_head_dim", v)) out.qk_nope_head_dim = static_cast<uint32_t>(v);
  if (find_num(tc, "qk_rope_head_dim", v)) out.qk_rope_head_dim = static_cast<uint32_t>(v);
  if (find_num(tc, "v_head_dim", v)) out.v_head_dim = static_cast<uint32_t>(v);
  if (find_num(tc, "index_n_heads", v)) out.index_n_heads = static_cast<uint32_t>(v);
  if (find_num(tc, "index_head_dim", v)) out.index_head_dim = static_cast<uint32_t>(v);
  if (find_num(tc, "index_topk", v)) out.index_topk = static_cast<uint32_t>(v);
  if (find_num(tc, "index_kpool", v)) out.index_kpool = static_cast<uint32_t>(v);
  if (find_num(tc, "hc_mult", v)) out.hc_mult = static_cast<uint32_t>(v);
  if (find_num(tc, "hc_eps", v)) out.hc_eps = static_cast<float>(v);
  if (find_num(tc, "hc_sinkhorn_iters", v)) out.hc_sinkhorn_iters = static_cast<uint32_t>(v);

  std::string lac;
  if (extract_section(tc, "linear_attn_config", lac)) {
    if (find_num(lac, "num_heads", v)) out.kda_num_heads = static_cast<uint32_t>(v);
    if (find_num(lac, "head_dim", v)) out.kda_head_dim = static_cast<uint32_t>(v);
    if (find_num(lac, "short_conv_kernel_size", v)) out.kda_conv_kernel = static_cast<uint32_t>(v);
    if (find_num(lac, "gate_lower_bound", v)) out.kda_gate_lower_bound = static_cast<float>(v);
  }

  std::vector<std::string> ltypes;
  if (find_string_array(tc, "layer_types", ltypes) && ltypes.size() == out.num_hidden_layers) {
    out.is_mla.resize(out.num_hidden_layers, false);
    for (size_t i = 0; i < ltypes.size(); ++i) {
      out.is_mla[i] = (ltypes[i] != "linear_attention");
    }
  } else {
    out.is_mla.assign(out.num_hidden_layers, false);
    for (uint32_t i = 3; i < out.num_hidden_layers; i += 4) out.is_mla[i] = true;
  }

  std::vector<int32_t> eos;
  if (find_int_array(tc, "eos_token_id", eos)) out.eos_token_ids = std::move(eos);
  out.is_exl3 = (raw.find("\"exl3\"") != std::string::npos);
  return true;
}

}  // namespace bf::glm5
