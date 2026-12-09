#include "blackfold/dflash2_loader.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include <sys/stat.h>

namespace bf {
namespace {

struct Num {
  bool is_float = false;
  bool neg = false;
  uint64_t u = 0;
  double d = 0;

  double as_f64() const {
    if (!is_float) return neg ? -static_cast<double>(u) : static_cast<double>(u);
    return neg ? -d : d;
  }
};

double pow10i(int exp) {
  if (exp == 0) return 1.0;
  const bool neg = exp < 0;
  if (neg) exp = -exp;
  double result = 1.0;
  double base = 10.0;
  while (exp > 0) {
    if (exp & 1) result *= base;
    base *= base;
    exp >>= 1;
  }
  return neg ? 1.0 / result : result;
}

struct Cursor {
  std::string_view s;
  size_t i = 0;
  std::string* err = nullptr;

  bool fail(const char* msg) {
    if (err != nullptr && err->empty()) *err = std::string("config.json at ") + std::to_string(i) + ": " + msg;
    return false;
  }

  void skip_ws() {
    while (i < s.size()) {
      const char c = s[i];
      if (c != ' ' && c != '\n' && c != '\r' && c != '\t') break;
      ++i;
    }
  }

  char peek() {
    skip_ws();
    return i < s.size() ? s[i] : '\0';
  }

  bool consume(char ch) {
    skip_ws();
    if (i < s.size() && s[i] == ch) {
      ++i;
      return true;
    }
    return fail("expected delimiter");
  }

  bool skip_string() {
    skip_ws();
    if (i >= s.size() || s[i] != '"') return fail("expected string");
    ++i;
    while (i < s.size()) {
      const char c = s[i++];
      if (c == '\\') {
        if (i >= s.size()) return fail("truncated escape");
        ++i;
        continue;
      }
      if (c == '"') return true;
    }
    return fail("unterminated string");
  }

  bool skip_container(char open, char close) {
    skip_ws();
    if (i >= s.size() || s[i] != open) return fail("expected container");
    int depth = 1;
    ++i;
    while (i < s.size() && depth > 0) {
      const char c = s[i];
      if (c == '"') {
        if (!skip_string()) return false;
        continue;
      }
      ++i;
      if (c == open) {
        ++depth;
      } else if (c == close) {
        --depth;
      }
    }
    if (depth != 0) return fail("unbalanced container");
    return true;
  }

  bool skip_number() {
    skip_ws();
    size_t j = i;
    if (j < s.size() && (s[j] == '-' || s[j] == '+')) ++j;
    bool any = false;
    while (j < s.size() && s[j] >= '0' && s[j] <= '9') {
      any = true;
      ++j;
    }
    if (j < s.size() && s[j] == '.') {
      ++j;
      while (j < s.size() && s[j] >= '0' && s[j] <= '9') {
        any = true;
        ++j;
      }
    }
    if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
      size_t k = j + 1;
      if (k < s.size() && (s[k] == '+' || s[k] == '-')) ++k;
      bool exp_digit = false;
      while (k < s.size() && s[k] >= '0' && s[k] <= '9') {
        exp_digit = true;
        ++k;
      }
      if (exp_digit) j = k;
    }
    if (!any) return fail("expected number");
    i = j;
    return true;
  }

  bool skip_value() {
    const char c = peek();
    if (c == '"') return skip_string();
    if (c == '{') return skip_container('{', '}');
    if (c == '[') return skip_container('[', ']');
    if (c == 't') {
      if (s.compare(i, 4, "true") != 0) return fail("expected true");
      i += 4;
      return true;
    }
    if (c == 'f') {
      if (s.compare(i, 5, "false") != 0) return fail("expected false");
      i += 5;
      return true;
    }
    if (c == 'n') {
      if (s.compare(i, 4, "null") != 0) return fail("expected null");
      i += 4;
      return true;
    }
    if (c == '-' || c == '+' || (c >= '0' && c <= '9')) return skip_number();
    return fail("expected value");
  }

  static int hex_val(char h) {
    if (h >= '0' && h <= '9') return h - '0';
    if (h >= 'a' && h <= 'f') return h - 'a' + 10;
    if (h >= 'A' && h <= 'F') return h - 'A' + 10;
    return -1;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (i >= s.size() || s[i] != '"') return fail("expected string");
    ++i;
    out.clear();
    while (i < s.size()) {
      const char c = s[i++];
      if (c == '"') return true;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (i >= s.size()) return fail("truncated escape");
      const char e = s[i++];
      switch (e) {
        case '"':
        case '\\':
        case '/':
          out.push_back(e);
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          if (i + 4 > s.size()) return fail("truncated \\u escape");
          uint32_t cp = 0;
          for (int k = 0; k < 4; ++k) {
            const int v = hex_val(s[i++]);
            if (v < 0) return fail("bad \\u escape");
            cp = (cp << 4) | static_cast<uint32_t>(v);
          }
          if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
          } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          } else {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          }
          break;
        }
        default:
          return fail("bad escape");
      }
    }
    return fail("unterminated string");
  }

  bool parse_number(Num& num) {
    skip_ws();
    num = Num{};
    if (i < s.size() && s[i] == '-') {
      num.neg = true;
      ++i;
    }
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("expected number");
    uint64_t acc = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      const uint64_t digit = static_cast<uint64_t>(s[i] - '0');
      if (acc > (UINT64_MAX - digit) / 10u) return fail("number overflow");
      acc = acc * 10u + digit;
      ++i;
    }
    double val = static_cast<double>(acc);
    if (i < s.size() && s[i] == '.') {
      num.is_float = true;
      ++i;
      double place = 0.1;
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        val += static_cast<double>(s[i] - '0') * place;
        place *= 0.1;
        ++i;
      }
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      num.is_float = true;
      ++i;
      int exp_sign = 1;
      if (i < s.size() && s[i] == '-') {
        exp_sign = -1;
        ++i;
      } else if (i < s.size() && s[i] == '+') {
        ++i;
      }
      if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad exponent");
      int exp = 0;
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        exp = exp * 10 + (s[i] - '0');
        ++i;
      }
      val *= pow10i(exp_sign * exp);
    }
    num.u = acc;
    num.d = val;
    return true;
  }

  bool parse_bool(bool& out) {
    const char c = peek();
    if (c == 't') {
      if (s.compare(i, 4, "true") != 0) return fail("expected true");
      i += 4;
      out = true;
      return true;
    }
    if (c == 'f') {
      if (s.compare(i, 5, "false") != 0) return fail("expected false");
      i += 5;
      out = false;
      return true;
    }
    return fail("expected bool");
  }

  int next_object_field(std::string& key) {
    skip_ws();
    if (i < s.size() && s[i] == '}') {
      ++i;
      return 0;
    }
    if (!parse_string(key) || !consume(':')) return -1;
    return 1;
  }

  int object_sep() {
    skip_ws();
    if (i < s.size() && s[i] == ',') {
      ++i;
      return 1;
    }
    if (i < s.size() && s[i] == '}') {
      ++i;
      return 0;
    }
    fail("expected ',' or '}'");
    return -1;
  }
};

bool num_to_int(const Num& num, int& out, std::string& err) {
  const double d = num.as_f64();
  if (d < static_cast<double>(INT32_MIN) || d > static_cast<double>(INT32_MAX)) {
    err = "config integer out of range";
    return false;
  }
  if (num.is_float) {
    const double r = std::round(d);
    if (std::fabs(d - r) > 1e-6) {
      err = "config field is not an integer";
      return false;
    }
    out = static_cast<int>(r);
    return true;
  }
  if (num.neg) {
    if (num.u > static_cast<uint64_t>(INT32_MAX)) {
      err = "config integer out of range";
      return false;
    }
    out = -static_cast<int>(num.u);
    return true;
  }
  if (num.u > static_cast<uint64_t>(INT32_MAX)) {
    err = "config integer out of range";
    return false;
  }
  out = static_cast<int>(num.u);
  return true;
}

bool assign_numeric(DFlash2Config& cfg, const std::string& key, const Num& num, std::string& err) {
  auto put_int = [&](int& dst) {
    int v = 0;
    if (!num_to_int(num, v, err)) return false;
    dst = v;
    return true;
  };
  if (key == "hidden_size") return put_int(cfg.hidden_size);
  if (key == "intermediate_size") return put_int(cfg.intermediate_size);
  if (key == "num_hidden_layers") return put_int(cfg.num_hidden_layers);
  if (key == "vocab_size") return put_int(cfg.vocab_size);
  if (key == "num_attention_heads") return put_int(cfg.num_attention_heads);
  if (key == "num_key_value_heads") return put_int(cfg.num_key_value_heads);
  if (key == "head_dim") return put_int(cfg.head_dim);
  if (key == "sliding_window") return put_int(cfg.sliding_window);
  if (key == "block_size") return put_int(cfg.block_size);
  if (key == "mask_token_id") return put_int(cfg.mask_token_id);
  if (key == "conv_group_size") return put_int(cfg.conv_group_size);
  if (key == "conv_kernel_size") return put_int(cfg.conv_kernel_size);
  if (key == "selector_rank") return put_int(cfg.selector_rank);
  if (key == "selector_top_k") return put_int(cfg.selector_top_k);
  if (key == "rms_norm_eps") {
    cfg.rms_norm_eps = static_cast<float>(num.as_f64());
    return true;
  }
  if (key == "rope_theta") {
    cfg.rope_theta = static_cast<float>(num.as_f64());
    return true;
  }
  if (key == "final_logit_softcapping") {
    cfg.final_logit_softcapping = static_cast<float>(num.as_f64());
    return true;
  }
  return true;
}

bool parse_object(Cursor& c, DFlash2Config& cfg, int depth);

bool parse_i32_array(Cursor& c, std::vector<int>& out) {
  if (!c.consume('[')) return false;
  out.clear();
  c.skip_ws();
  if (c.i < c.s.size() && c.s[c.i] == ']') {
    ++c.i;
    return true;
  }
  while (true) {
    Num num;
    int v = 0;
    if (!c.parse_number(num) || !num_to_int(num, v, *c.err)) return false;
    out.push_back(v);
    c.skip_ws();
    if (c.i < c.s.size() && c.s[c.i] == ',') {
      ++c.i;
      c.skip_ws();
      if (c.i < c.s.size() && c.s[c.i] == ']') {
        ++c.i;
        break;
      }
      continue;
    }
    if (c.i < c.s.size() && c.s[c.i] == ']') {
      ++c.i;
      break;
    }
    return c.fail("expected ',' or ']'");
  }
  return true;
}

bool parse_value(Cursor& c, DFlash2Config& cfg, const std::string& key, int depth) {
  const char p = c.peek();
  if (p == 'n') return c.skip_value();
  if (p == '{') {
    if (key == "rope_parameters" || key == "rope_scaling") return c.skip_value();
    return parse_object(c, cfg, depth + 1);
  }
  if (p == '[') {
    if (key == "target_layer_ids") return parse_i32_array(c, cfg.target_layer_ids);
    return c.skip_value();
  }
  if (p == 't' || p == 'f') {
    bool b = false;
    if (!c.parse_bool(b)) return false;
    if (key == "is_causal") cfg.is_causal = b;
    return true;
  }
  if (p == '"' ) return c.skip_value();
  if (p == '-' || p == '+' || (p >= '0' && p <= '9')) {
    Num num;
    if (!c.parse_number(num)) return false;
    return assign_numeric(cfg, key, num, *c.err);
  }
  return c.fail("expected value");
}

bool parse_object(Cursor& c, DFlash2Config& cfg, int depth) {
  if (depth > 64) return c.fail("config nesting too deep");
  if (!c.consume('{')) return false;
  while (true) {
    std::string key;
    const int step = c.next_object_field(key);
    if (step == 0) break;
    if (step < 0) return false;
    if (!parse_value(c, cfg, key, depth)) return false;
    const int sep = c.object_sep();
    if (sep < 0) return false;
    if (sep == 0) break;
  }
  return true;
}

bool read_file(const std::string& path, std::string& out, std::string& err) {
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in) {
    err = "open " + path + " failed";
    return false;
  }
  in.seekg(0, std::ios::end);
  const std::streamoff n = in.tellg();
  if (n < 0) {
    err = "stat " + path + " failed";
    return false;
  }
  in.seekg(0, std::ios::beg);
  out.resize(static_cast<size_t>(n));
  if (n > 0) in.read(out.data(), n);
  if (!in) {
    err = "read " + path + " failed";
    return false;
  }
  return true;
}

bool is_reg(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string strip_slash(std::string path) {
  while (path.size() > 1 && path.back() == '/') path.pop_back();
  return path;
}

void add_layer_tensors(std::vector<std::string>& names, int layer) {
  const std::string p = "layers." + std::to_string(layer) + ".";
  static const char* kSuffix[] = {
      "input_layernorm.weight",
      "post_attention_layernorm.weight",
      "attention_conv.base_kernel",
      "attention_conv.kernel_projection.weight",
      "mlp_conv.base_kernel",
      "mlp_conv.kernel_projection.weight",
      "self_attn.q_proj.weight",
      "self_attn.k_proj.weight",
      "self_attn.v_proj.weight",
      "self_attn.o_proj.weight",
      "self_attn.q_norm.weight",
      "self_attn.k_norm.weight",
      "mlp.gate_proj.weight",
      "mlp.up_proj.weight",
      "mlp.down_proj.weight",
  };
  for (const char* s : kSuffix) names.push_back(p + s);
}

bool ends_with_ci(const std::string& s, const char* suf) {
  const size_t n = std::strlen(suf);
  if (s.size() < n) return false;
  for (size_t i = 0; i < n; ++i) {
    unsigned char a = static_cast<unsigned char>(s[s.size() - n + i]);
    unsigned char b = static_cast<unsigned char>(suf[i]);
    if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
    if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b - 'A' + 'a');
    if (a != b) return false;
  }
  return true;
}

bool text_shortlist(const std::string& path, int vocab_size, std::vector<uint32_t>& ids,
                    std::unordered_set<uint32_t>& seen, int shortlist_size, std::string& err) {
  std::string buf;
  if (!read_file(path, buf, err)) return false;
  const char* p = buf.data();
  const char* end = p + buf.size();
  auto skip_quoted = [&](const char*& q) -> bool {
    if (q >= end || *q != '"') return false;
    ++q;
    while (q < end) {
      if (*q == '\\') {
        q += (q + 1 < end) ? 2 : 1;
        continue;
      }
      if (*q == '"') {
        ++q;
        return true;
      }
      ++q;
    }
    err = "unterminated string in shortlist file";
    return false;
  };
  while (p < end) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == ',' || c == '[' || c == ']' || c == '{' ||
        c == '}' || c == ':') {
      ++p;
      continue;
    }
    if (c == '"') {
      if (!skip_quoted(p)) return false;
      continue;
    }
    if (c == '-' || c < '0' || c > '9') {
      err = "bad token id in " + path;
      return false;
    }
    uint64_t v = 0;
    const auto res = std::from_chars(p, end, v);
    if (res.ec != std::errc{}) {
      err = "bad token id in " + path;
      return false;
    }
    p = res.ptr;
    if (v >= static_cast<uint64_t>(vocab_size)) {
      err = "shortlist id " + std::to_string(v) + " is >= vocab_size";
      return false;
    }
    const auto id = static_cast<uint32_t>(v);
    if (seen.insert(id).second) {
      ids.push_back(id);
      if (static_cast<int>(ids.size()) == shortlist_size) return true;
    }
  }
  return true;
}

bool binary_shortlist(const std::string& path, int vocab_size, std::vector<uint32_t>& ids,
                      std::unordered_set<uint32_t>& seen, int shortlist_size, std::string& err) {
  std::string buf;
  if (!read_file(path, buf, err)) return false;
  if (buf.size() % 4 != 0) {
    err = "shortlist file length is not a multiple of 4: " + path;
    return false;
  }
  for (size_t off = 0; off < buf.size(); off += 4) {
    const auto* b = reinterpret_cast<const unsigned char*>(buf.data() + off);
    const uint32_t id = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
                        (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    if (id >= static_cast<uint32_t>(vocab_size)) {
      err = "shortlist id " + std::to_string(id) + " is >= vocab_size";
      return false;
    }
    if (seen.insert(id).second) {
      ids.push_back(id);
      if (static_cast<int>(ids.size()) == shortlist_size) return true;
    }
  }
  return true;
}

void pad_shortlist(std::vector<uint32_t>& ids, std::unordered_set<uint32_t>& seen, int vocab_size,
                   int shortlist_size, std::string& err) {
  uint32_t id = 0;
  while (static_cast<int>(ids.size()) < shortlist_size) {
    if (id >= static_cast<uint32_t>(vocab_size)) {
      err = "not enough token ids to fill shortlist";
      ids.clear();
      return;
    }
    if (seen.insert(id).second) ids.push_back(id);
    ++id;
  }
}

}  // namespace

bool validate_dflash2_config(const DFlash2Config& cfg, std::string& err) {
  if (cfg.hidden_size <= 0) {
    err = "hidden_size must be > 0";
    return false;
  }
  if (cfg.head_dim <= 0) {
    err = "head_dim must be > 0";
    return false;
  }
  if (cfg.num_key_value_heads <= 0 || (cfg.num_attention_heads % cfg.num_key_value_heads) != 0) {
    err = "num_attention_heads must be divisible by num_key_value_heads";
    return false;
  }
  if (cfg.conv_group_size <= 0 || (cfg.hidden_size % cfg.conv_group_size) != 0) {
    err = "conv_group_size must be > 0 and divide hidden_size";
    return false;
  }
  if (cfg.block_size < 2 || cfg.block_size > 16) {
    err = "block_size must be in [2, 16]";
    return false;
  }
  if (cfg.target_layer_ids.empty()) {
    err = "target_layer_ids must be non-empty";
    return false;
  }
  return true;
}

bool load_dflash2_config(const std::string& drafter_dir, DFlash2Config& out, std::string& err) {
  err.clear();
  const std::string path = strip_slash(drafter_dir) + "/config.json";
  std::string buf;
  if (!read_file(path, buf, err)) return false;
  if (buf.size() >= 3 && static_cast<unsigned char>(buf[0]) == 0xEF &&
      static_cast<unsigned char>(buf[1]) == 0xBB && static_cast<unsigned char>(buf[2]) == 0xBF) {
    buf.erase(0, 3);
  }
  DFlash2Config cfg;
  Cursor c;
  c.s = buf;
  c.err = &err;
  if (!parse_object(c, cfg, 0)) {
    if (err.empty()) err = "config.json parse failed";
    return false;
  }
  c.skip_ws();
  if (c.i != c.s.size()) {
    err = "config.json at " + std::to_string(c.i) + ": trailing junk";
    return false;
  }
  if (!validate_dflash2_config(cfg, err)) return false;
  out = std::move(cfg);
  return true;
}

bool DFlash2ModelFiles::open(const std::string& drafter_dir, std::string& err) {
  const std::string dir = strip_slash(drafter_dir);
  if (!load_dflash2_config(dir, cfg, err)) return false;
  const std::string index = dir + "/model.safetensors.index.json";
  const std::string single = dir + "/model.safetensors";
  if (is_reg(index)) return store.open(dir, err);
  if (is_reg(single)) return store.open(single, err);
  err = "no model.safetensors or model.safetensors.index.json in " + dir;
  return false;
}

const TensorMeta* DFlash2ModelFiles::find_tensor(const std::string& suffix) const {
  if (const TensorMeta* t = store.find(suffix)) return t;
  if (suffix.rfind("model.", 0) == 0) return nullptr;
  return store.find("model." + suffix);
}

bool DFlash2ModelFiles::validate_tensors(std::string& err) const {
  if (cfg.num_hidden_layers < 0 || cfg.num_hidden_layers > 128) {
    err = "num_hidden_layers out of range";
    return false;
  }
  std::vector<std::string> names;
  names.reserve(static_cast<size_t>(6 + 15 * cfg.num_hidden_layers));
  static const char* kRoot[] = {
      "fc.weight",
      "hidden_norm.weight",
      "norm.weight",
      "candidate_selector.hidden_projection.weight",
      "candidate_selector.predecessor_codebook",
      "candidate_selector.successor_codebook",
  };
  for (const char* n : kRoot) names.emplace_back(n);
  for (int i = 0; i < cfg.num_hidden_layers; ++i) add_layer_tensors(names, i);
  for (const std::string& name : names) {
    const TensorMeta* t = find_tensor(name);
    if (t == nullptr && name.find("codebook") != std::string::npos) t = find_tensor(name + ".weight");
    if (t == nullptr) {
      err = "missing DFlash2 tensor: " + name;
      return false;
    }
    if (t->dtype != DType::BF16) {
      err = "expected BF16 DFlash2 tensor: " + name;
      return false;
    }
  }
  err.clear();
  return true;
}

std::vector<uint32_t> build_draft_shortlist_ids(int vocab_size, int shortlist_size,
                                                const std::string& optional_shortlist_file, std::string& err) {
  err.clear();
  if (shortlist_size <= 0 || shortlist_size >= vocab_size) return {};

  if (!optional_shortlist_file.empty()) {
    std::vector<uint32_t> ids;
    ids.reserve(static_cast<size_t>(shortlist_size));
    std::unordered_set<uint32_t> seen;
    seen.reserve(static_cast<size_t>(shortlist_size) * 2);
    const bool text = ends_with_ci(optional_shortlist_file, ".txt") || ends_with_ci(optional_shortlist_file, ".json");
    const bool ok = text ? text_shortlist(optional_shortlist_file, vocab_size, ids, seen, shortlist_size, err)
                         : binary_shortlist(optional_shortlist_file, vocab_size, ids, seen, shortlist_size, err);
    if (!ok) return {};
    if (static_cast<int>(ids.size()) < shortlist_size) pad_shortlist(ids, seen, vocab_size, shortlist_size, err);
    if (!err.empty()) return {};
    return ids;
  }

  // Frequency prefix, then a 512-id tail of the vocabulary so ChatML/EOS ids
  // 248044, 248045, 248046 land in a 65536-wide Qwen4 shortlist.
  constexpr int kTail = 512;
  const int tail = shortlist_size > kTail ? kTail : 0;
  const int head = shortlist_size - tail;
  const int special_lo = vocab_size - tail;
  std::vector<uint32_t> ids;
  ids.reserve(static_cast<size_t>(shortlist_size));
  for (int i = 0; i < head; ++i) ids.push_back(static_cast<uint32_t>(i));
  for (int i = 0; i < tail; ++i) ids.push_back(static_cast<uint32_t>(special_lo + i));
  if (static_cast<int>(ids.size()) != shortlist_size) {
    err = "internal shortlist size mismatch";
    return {};
  }
  return ids;
}

}  // namespace bf
