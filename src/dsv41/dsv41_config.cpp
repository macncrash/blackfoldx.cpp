#include "blackfold/dsv41_config.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace bf::dsv41 {
namespace {

// Minimal recursive-descent JSON extractor (zero external dependencies).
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
        if (e == 'n') out.push_back('\n');
        else if (e == 't') out.push_back('\t');
        else if (e == 'r') out.push_back('\r');
        else out.push_back(e);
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
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    if (i < s.size() && s[i] == '.') {
      ++i;
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i == start) return false;
    std::string tmp(s.substr(start, i - start));
    out = std::strtod(tmp.c_str(), nullptr);
    return true;
  }
  bool parse_i64(int64_t& out) {
    double d = 0;
    if (!parse_number(d)) return false;
    out = static_cast<int64_t>(d);
    return true;
  }
  bool skip_value() {
    char c = peek();
    if (c == '"') {
      std::string dummy;
      return parse_string(dummy);
    }
    if (c == '{' || c == '[') {
      char open = c;
      char close = (c == '{') ? '}' : ']';
      ++i;
      int depth = 1;
      while (i < s.size() && depth > 0) {
        if (s[i] == '"') {
          std::string dummy;
          if (!parse_string(dummy)) return false;
          continue;
        }
        if (s[i] == open) ++depth;
        else if (s[i] == close) --depth;
        ++i;
      }
      return depth == 0;
    }
    if (c == '-' || c == '+' || std::isdigit(static_cast<unsigned char>(c))) {
      double d = 0;
      return parse_number(d);
    }
    if (s.compare(i, 4, "true") == 0) {
      i += 4;
      return true;
    }
    if (s.compare(i, 5, "false") == 0) {
      i += 5;
      return true;
    }
    if (s.compare(i, 4, "null") == 0) {
      i += 4;
      return true;
    }
    return false;
  }
  bool parse_int_array(std::vector<int64_t>& out) {
    out.clear();
    if (!consume('[')) return false;
    if (consume(']')) return true;
    while (true) {
      int64_t v = 0;
      if (!parse_i64(v)) return false;
      out.push_back(v);
      if (consume(',')) continue;
      return consume(']');
    }
  }
};

bool parse_text_config(JsonCursor& c, Dsv41Config& out) {
  if (!c.consume('{')) return false;
  if (c.consume('}')) return true;
  while (true) {
    std::string k;
    if (!c.parse_string(k) || !c.consume(':')) return false;
    int64_t iv = 0;
    double dv = 0.0;
    std::vector<int64_t> arr;
    if (k == "num_hidden_layers" && c.parse_i64(iv)) out.layers = static_cast<int>(iv);
    else if (k == "num_nextn_predict_layers" && c.parse_i64(iv)) out.draft_layers = static_cast<int>(iv);
    else if (k == "hidden_size" && c.parse_i64(iv)) out.hidden = static_cast<int>(iv);
    else if (k == "vocab_size" && c.parse_i64(iv)) out.vocab = static_cast<int>(iv);
    else if (k == "num_attention_heads" && c.parse_i64(iv)) out.heads = static_cast<int>(iv);
    else if (k == "head_dim" && c.parse_i64(iv)) out.head_dim = static_cast<int>(iv);
    else if (k == "qk_rope_head_dim" && c.parse_i64(iv)) out.rope_dim = static_cast<int>(iv);
    else if (k == "q_lora_rank" && c.parse_i64(iv)) out.q_lora = static_cast<int>(iv);
    else if (k == "o_lora_rank" && c.parse_i64(iv)) out.o_lora = static_cast<int>(iv);
    else if (k == "o_groups" && c.parse_i64(iv)) out.o_groups = static_cast<int>(iv);
    else if (k == "sliding_window" && c.parse_i64(iv)) out.window = static_cast<int>(iv);
    else if (k == "n_routed_experts" && c.parse_i64(iv)) out.experts = static_cast<int>(iv);
    else if (k == "num_experts_per_tok" && c.parse_i64(iv)) out.top_k = static_cast<int>(iv);
    else if (k == "moe_intermediate_size" && c.parse_i64(iv)) out.expert_width = static_cast<int>(iv);
    else if (k == "n_shared_experts" && c.parse_i64(iv)) out.shared_experts = static_cast<int>(iv);
    else if (k == "routed_scaling_factor" && c.parse_number(dv)) out.routed_scaling = static_cast<float>(dv);
    else if (k == "swiglu_limit" && c.parse_number(dv)) out.swiglu_limit = static_cast<float>(dv);
    else if (k == "rms_norm_eps" && c.parse_number(dv)) out.eps = static_cast<float>(dv);
    else if (k == "index_n_heads" && c.parse_i64(iv)) out.index_heads = static_cast<int>(iv);
    else if (k == "index_head_dim" && c.parse_i64(iv)) out.index_head_dim = static_cast<int>(iv);
    else if (k == "index_topk" && c.parse_i64(iv)) out.index_topk = static_cast<int>(iv);
    else if (k == "candidate_source_layer_id" && c.parse_i64(iv)) out.candidate_source = static_cast<int>(iv);
    else if (k == "candidate_topk_blocks" && c.parse_i64(iv)) out.candidate_blocks = static_cast<int>(iv);
    else if (k == "candidate_block_size" && c.parse_i64(iv)) out.candidate_block = static_cast<int>(iv);
    else if (k == "hc_mult" && c.parse_i64(iv)) out.hc = static_cast<int>(iv);
    else if (k == "hc_sinkhorn_iters" && c.parse_i64(iv)) out.hc_iters = static_cast<int>(iv);
    else if (k == "hc_eps" && c.parse_number(dv)) out.hc_eps = static_cast<float>(dv);
    else if (k == "engram_n_heads" && c.parse_i64(iv)) out.engram_heads = static_cast<int>(iv);
    else if (k == "engram_head_dim" && c.parse_i64(iv)) out.engram_head_dim = static_cast<int>(iv);
    else if (k == "engram_max_ngram_size" && c.parse_i64(iv)) out.engram_ngram = static_cast<int>(iv);
    else if (k == "engram_vocab_size" && c.parse_i64(iv)) out.engram_vocab = static_cast<int>(iv);
    else if (k == "engram_pad_token_id" && c.parse_i64(iv)) out.engram_pad = static_cast<uint32_t>(iv);
    else if (k == "engram_compressed_vocab_size" && c.parse_i64(iv)) out.engram_compressed_vocab = static_cast<int>(iv);
    else if (k == "dspark_block_size" && c.parse_i64(iv)) out.dspark_block = static_cast<int>(iv);
    else if (k == "dspark_noise_token_id" && c.parse_i64(iv)) out.dspark_noise = static_cast<uint32_t>(iv);
    else if (k == "dspark_markov_rank" && c.parse_i64(iv)) out.markov_rank = static_cast<int>(iv);
    else if (k == "dspark_n_routed_experts" && c.parse_i64(iv)) out.draft_experts = static_cast<int>(iv);
    else if (k == "dspark_num_experts_per_tok" && c.parse_i64(iv)) out.draft_top_k = static_cast<int>(iv);
    else if (k == "max_position_embeddings" && c.parse_i64(iv)) out.max_position = static_cast<int>(iv);
    else if (k == "kv_source_layer_ids" && c.parse_int_array(arr)) {
      out.kv_sources.clear();
      for (int64_t x : arr) out.kv_sources.push_back(static_cast<int>(x));
    } else if (k == "index_source_layer_ids" && c.parse_int_array(arr)) {
      out.index_sources.clear();
      for (int64_t x : arr) out.index_sources.push_back(static_cast<int>(x));
    } else if (k == "engram_layer_ids" && c.parse_int_array(arr)) {
      out.engram_layers.clear();
      for (int64_t x : arr) out.engram_layers.push_back(static_cast<int>(x));
    } else if (k == "engram_num_embeddings" && c.parse_int_array(arr)) {
      for (size_t j = 0; j < arr.size() && j < 2; ++j) out.engram_rows[j] = static_cast<uint64_t>(arr[j]);
    } else if (k == "dspark_target_layer_ids" && c.parse_int_array(arr)) {
      out.dspark_taps.clear();
      for (int64_t x : arr) out.dspark_taps.push_back(static_cast<int>(x));
    } else if (k == "compress_ratios" && c.parse_int_array(arr)) {
      for (size_t j = 0; j < arr.size() && j < kMaxLayers; ++j) {
        out.ratios[j] = static_cast<uint8_t>(arr[j]);
      }
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.consume(',')) continue;
    return c.consume('}');
  }
}

}  // namespace

bool load_dsv41_config(const std::string& model_dir, Dsv41Config& out, std::string& err) {
  const std::string path = model_dir + "/config.json";
  std::ifstream f(path);
  if (!f) {
    err = "cannot open " + path;
    return false;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();

  JsonCursor c{text, 0};
  if (!c.consume('{')) {
    err = "invalid JSON in " + path;
    return false;
  }
  std::string model_type;
  bool got_text = false;
  if (!c.consume('}')) {
    while (true) {
      std::string k;
      if (!c.parse_string(k) || !c.consume(':')) {
        err = "malformed config.json";
        return false;
      }
      int64_t iv = 0;
      if (k == "model_type" && c.peek() == '"') {
        if (!c.parse_string(model_type)) return false;
      } else if (k == "bos_token_id" && c.parse_i64(iv)) {
        out.bos = static_cast<uint32_t>(iv);
      } else if (k == "eos_token_id" && c.parse_i64(iv)) {
        out.eos = static_cast<uint32_t>(iv);
      } else if (k == "text_config" && c.peek() == '{') {
        if (!parse_text_config(c, out)) {
          err = "failed parsing text_config in " + path;
          return false;
        }
        got_text = true;
      } else if (!c.skip_value()) {
        err = "failed skipping field " + k;
        return false;
      }
      if (c.consume(',')) continue;
      if (!c.consume('}')) {
        err = "unterminated top-level object in " + path;
        return false;
      }
      break;
    }
  }
  if (!got_text) {
    // Try parsing top-level directly if no text_config wrapper
    JsonCursor c2{text, 0};
    parse_text_config(c2, out);
  }
  if (model_type != "deepseek_v41") {
    err = "expected model_type deepseek_v41, got: " + model_type;
    return false;
  }
  if (out.layers != 40 || out.hidden != 5120 || out.vocab != 129280 || out.heads != 64 ||
      out.head_dim != 512 || out.experts != 384) {
    err = "unexpected DeepSeek-V4.1 checkpoint dimensions";
    return false;
  }
  return true;
}

}  // namespace bf::dsv41
