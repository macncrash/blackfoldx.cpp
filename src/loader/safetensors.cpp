#include "blackfold/safetensors.hpp"

#include <cerrno>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bf {
namespace {

struct SvHash {
  using is_transparent = void;
  size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
};

struct SvEq {
  using is_transparent = void;
  bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
};

struct Shard {
  std::string path;
  int fd = -1;
  void* map = nullptr;
  size_t len = 0;

  Shard() = default;
  Shard(const Shard&) = delete;
  Shard& operator=(const Shard&) = delete;
  Shard(Shard&& o) noexcept : path(std::move(o.path)), fd(o.fd), map(o.map), len(o.len) {
    o.fd = -1;
    o.map = nullptr;
    o.len = 0;
  }
  Shard& operator=(Shard&& o) noexcept {
    if (this != &o) {
      release();
      path = std::move(o.path);
      fd = o.fd;
      map = o.map;
      len = o.len;
      o.fd = -1;
      o.map = nullptr;
      o.len = 0;
    }
    return *this;
  }
  ~Shard() { release(); }

  void release() noexcept {
    if (map != nullptr && map != MAP_FAILED) {
      ::munmap(map, len);
    }
    if (fd >= 0) {
      ::close(fd);
    }
    map = nullptr;
    fd = -1;
    len = 0;
  }
};

struct Num {
  bool is_float = false;
  bool neg = false;
  uint64_t u = 0;
  double d = 0;

  int64_t as_i64() const {
    if (!is_float) {
      if (neg) {
        return u > static_cast<uint64_t>(INT64_MAX) ? INT64_MIN : -static_cast<int64_t>(u);
      }
      return static_cast<int64_t>(u);
    }
    return static_cast<int64_t>(neg ? -d : d);
  }

  double as_f64() const {
    if (!is_float) {
      return neg ? -static_cast<double>(u) : static_cast<double>(u);
    }
    return neg ? -d : d;
  }
};

double pow10i(int exp) {
  if (exp == 0) {
    return 1.0;
  }
  bool neg = exp < 0;
  if (neg) {
    exp = -exp;
  }
  double result = 1.0;
  double base = 10.0;
  while (exp > 0) {
    if (exp & 1) {
      result *= base;
    }
    base *= base;
    exp >>= 1;
  }
  return neg ? 1.0 / result : result;
}

struct Cursor {
  std::string_view s;
  size_t i = 0;
  std::string* err = nullptr;
  const char* what = "json";

  bool fail(const char* msg) {
    if (err != nullptr && err->empty()) {
      *err = std::string(what) + " at " + std::to_string(i) + ": " + msg;
    }
    return false;
  }

  void skip_ws() {
    while (i < s.size()) {
      char c = s[i];
      if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
        break;
      }
      ++i;
    }
  }

  char peek() {
    skip_ws();
    return i < s.size() ? s[i] : '\0';
  }

  bool try_consume(char ch) {
    skip_ws();
    if (i < s.size() && s[i] == ch) {
      ++i;
      return true;
    }
    return false;
  }

  bool consume(char ch) {
    if (!try_consume(ch)) {
      return fail("expected delimiter");
    }
    return true;
  }

  bool skip_string() {
    skip_ws();
    if (i >= s.size() || s[i] != '"') {
      return fail("expected string");
    }
    ++i;
    while (i < s.size()) {
      char c = s[i++];
      if (c == '\\') {
        if (i >= s.size()) {
          return fail("truncated escape");
        }
        ++i;
        continue;
      }
      if (c == '"') {
        return true;
      }
    }
    return fail("unterminated string");
  }

  bool skip_container(char open, char close) {
    if (i >= s.size() || s[i] != open) {
      return fail("expected container");
    }
    int depth = 1;
    ++i;
    while (i < s.size() && depth > 0) {
      char c = s[i];
      if (c == '"') {
        if (!skip_string()) {
          return false;
        }
        continue;
      }
      ++i;
      if (c == open) {
        ++depth;
      } else if (c == close) {
        --depth;
      }
    }
    if (depth != 0) {
      return fail("unbalanced container");
    }
    return true;
  }

  bool skip_number() {
    skip_ws();
    size_t j = i;
    if (j < s.size() && s[j] == '-') {
      ++j;
    }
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
      if (k < s.size() && (s[k] == '+' || s[k] == '-')) {
        ++k;
      }
      bool exp_digit = false;
      while (k < s.size() && s[k] >= '0' && s[k] <= '9') {
        exp_digit = true;
        ++k;
      }
      if (exp_digit) {
        j = k;
      }
    }
    if (!any) {
      return fail("expected number");
    }
    i = j;
    return true;
  }

  bool skip_value() {
    char c = peek();
    if (c == '"') {
      return skip_string();
    }
    if (c == '{') {
      return skip_container('{', '}');
    }
    if (c == '[') {
      return skip_container('[', ']');
    }
    if (c == 't') {
      if (s.compare(i, 4, "true") != 0) {
        return fail("expected true");
      }
      i += 4;
      return true;
    }
    if (c == 'f') {
      if (s.compare(i, 5, "false") != 0) {
        return fail("expected false");
      }
      i += 5;
      return true;
    }
    if (c == 'n') {
      if (s.compare(i, 4, "null") != 0) {
        return fail("expected null");
      }
      i += 4;
      return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return skip_number();
    }
    return fail("expected value");
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80u) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  static int hex_val(char h) {
    if (h >= '0' && h <= '9') {
      return h - '0';
    }
    if (h >= 'a' && h <= 'f') {
      return h - 'a' + 10;
    }
    if (h >= 'A' && h <= 'F') {
      return h - 'A' + 10;
    }
    return -1;
  }

  bool read_u4(uint32_t& cp) {
    if (i + 4 > s.size()) {
      return fail("truncated \\u escape");
    }
    cp = 0;
    for (int k = 0; k < 4; ++k) {
      int v = hex_val(s[i++]);
      if (v < 0) {
        return fail("bad \\u escape");
      }
      cp = (cp << 4) | static_cast<uint32_t>(v);
    }
    return true;
  }

  // Fast path: view into the source when the string has no escapes.
  bool parse_string_ref(std::string_view& out, std::string& storage) {
    skip_ws();
    if (i >= s.size() || s[i] != '"') {
      return fail("expected string");
    }
    ++i;
    size_t start = i;
    while (i < s.size()) {
      char c = s[i];
      if (c == '\\') {
        return decode_escaped_string(start, out, storage);
      }
      if (c == '"') {
        out = s.substr(start, i - start);
        ++i;
        return true;
      }
      ++i;
    }
    return fail("unterminated string");
  }

  bool decode_escaped_string(size_t start, std::string_view& out, std::string& storage) {
    i = start;
    storage.clear();
    storage.reserve(32);
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') {
        out = storage;
        return true;
      }
      if (c != '\\') {
        storage.push_back(c);
        continue;
      }
      if (i >= s.size()) {
        return fail("truncated escape");
      }
      char e = s[i++];
      switch (e) {
        case '"':
        case '\\':
        case '/':
          storage.push_back(e);
          break;
        case 'b':
          storage.push_back('\b');
          break;
        case 'f':
          storage.push_back('\f');
          break;
        case 'n':
          storage.push_back('\n');
          break;
        case 'r':
          storage.push_back('\r');
          break;
        case 't':
          storage.push_back('\t');
          break;
        case 'u': {
          uint32_t cp = 0;
          if (!read_u4(cp)) {
            return false;
          }
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') {
              return fail("bad surrogate pair");
            }
            i += 2;
            uint32_t lo = 0;
            if (!read_u4(lo) || lo < 0xDC00u || lo > 0xDFFFu) {
              return fail("bad surrogate pair");
            }
            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
          }
          append_utf8(storage, cp);
          break;
        }
        default:
          return fail("bad escape");
      }
    }
    return fail("unterminated string");
  }

  bool parse_string(std::string& out) {
    std::string_view view;
    std::string storage;
    if (!parse_string_ref(view, storage)) {
      return false;
    }
    if (view.data() == storage.data()) {
      out = std::move(storage);
    } else {
      out.assign(view.data(), view.size());
    }
    return true;
  }

  bool parse_number(Num& num) {
    skip_ws();
    num = Num{};
    if (i < s.size() && s[i] == '-') {
      num.neg = true;
      ++i;
    }
    if (i >= s.size() || s[i] < '0' || s[i] > '9') {
      return fail("expected number");
    }
    uint64_t acc = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      uint64_t digit = static_cast<uint64_t>(s[i] - '0');
      if (acc > (UINT64_MAX - digit) / 10u) {
        return fail("number overflow");
      }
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
      if (i >= s.size() || s[i] < '0' || s[i] > '9') {
        return fail("bad exponent");
      }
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

  // 1 = field, 0 = end of object, -1 = error. `}` is consumed on end.
  int next_object_field(std::string& key) {
    skip_ws();
    if (i < s.size() && s[i] == '}') {
      ++i;
      return 0;
    }
    if (!parse_string(key) || !consume(':')) {
      return -1;
    }
    return 1;
  }

  // 1 = another field follows, 0 = end (`}` consumed), -1 = error.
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

bool read_all(const std::string& path, std::string& out, std::string& err) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    err = "open " + path + ": " + std::strerror(errno);
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    err = "fstat " + path + ": " + std::strerror(errno);
    ::close(fd);
    return false;
  }
  if (st.st_size < 0) {
    err = "bad size " + path;
    ::close(fd);
    return false;
  }
  out.resize(static_cast<size_t>(st.st_size));
  size_t off = 0;
  while (off < out.size()) {
    ssize_t n = ::read(fd, out.data() + off, out.size() - off);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      err = "read " + path + ": " + std::strerror(errno);
      ::close(fd);
      return false;
    }
    if (n == 0) {
      break;
    }
    off += static_cast<size_t>(n);
  }
  ::close(fd);
  out.resize(off);
  return true;
}

uint64_t load_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(p[i]) << (8 * i);
  }
  return v;
}

bool is_reg(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

DType parse_dtype(std::string_view s) {
  if (s == "BF16") return DType::BF16;
  if (s == "F16") return DType::F16;
  if (s == "F32") return DType::F32;
  if (s == "F64") return DType::F64;
  if (s == "I32") return DType::I32;
  if (s == "I64") return DType::I64;
  if (s == "I16") return DType::I16;
  if (s == "U16") return DType::U16;
  if (s == "U8") return DType::U8;
  if (s == "I8") return DType::I8;
  if (s == "F8_E4M3" || s == "F8_E4M3FN") return DType::F8_E4M3;
  return DType::Unknown;
}

struct TensorMeta {
  DType dtype = DType::Unknown;
  std::vector<int64_t> shape;
  uint64_t begin = 0;
  uint64_t end = 0;
  bool has_offsets = false;
};

bool parse_i64_array(Cursor& c, std::vector<int64_t>& out) {
  if (!c.consume('[')) {
    return false;
  }
  c.skip_ws();
  if (c.try_consume(']')) {
    return true;
  }
  while (true) {
    Num num;
    if (!c.parse_number(num)) {
      return false;
    }
    out.push_back(num.as_i64());
    c.skip_ws();
    if (c.try_consume(',')) {
      c.skip_ws();
      if (c.try_consume(']')) {
        break;
      }
      continue;
    }
    if (!c.consume(']')) {
      return false;
    }
    break;
  }
  return true;
}

bool parse_tensor_object(Cursor& c, TensorMeta& meta) {
  if (!c.consume('{')) {
    return false;
  }
  while (true) {
    std::string key;
    int step = c.next_object_field(key);
    if (step == 0) {
      break;
    }
    if (step < 0) {
      return false;
    }
    if (key == "dtype") {
      std::string dt;
      if (!c.parse_string(dt)) {
        return false;
      }
      meta.dtype = parse_dtype(dt);
    } else if (key == "shape") {
      if (!parse_i64_array(c, meta.shape)) {
        return false;
      }
    } else if (key == "data_offsets") {
      std::vector<int64_t> offs;
      if (!parse_i64_array(c, offs) || offs.size() < 2 || offs[0] < 0 || offs[1] < 0) {
        return c.fail("bad data_offsets");
      }
      meta.begin = static_cast<uint64_t>(offs[0]);
      meta.end = static_cast<uint64_t>(offs[1]);
      meta.has_offsets = true;
    } else if (!c.skip_value()) {
      return false;
    }
    int sep = c.object_sep();
    if (sep < 0) {
      return false;
    }
    if (sep == 0) {
      break;
    }
  }
  return true;
}

bool assign_config_field(RuntimeModelConfig& cfg, std::string_view key, const Num& num) {
  int64_t v = num.as_i64();
  double d = num.as_f64();
  if (key == "hidden_size") cfg.hidden_size = v;
  else if (key == "vocab_size") cfg.vocab_size = v;
  else if (key == "num_hidden_layers") cfg.num_hidden_layers = v;
  else if (key == "num_attention_heads") cfg.num_attention_heads = v;
  else if (key == "num_key_value_heads") cfg.num_key_value_heads = v;
  else if (key == "head_dim") cfg.head_dim = v;
  else if (key == "linear_num_key_heads") cfg.linear_num_key_heads = v;
  else if (key == "linear_num_value_heads") cfg.linear_num_value_heads = v;
  else if (key == "linear_key_head_dim") cfg.linear_key_head_dim = v;
  else if (key == "linear_value_head_dim") cfg.linear_value_head_dim = v;
  else if (key == "linear_conv_kernel_dim") cfg.linear_conv_kernel_dim = v;
  else if (key == "hc_count") cfg.hc_count = v;
  else if (key == "hc_lowrank") cfg.hc_lowrank = v;
  else if (key == "indexer_n_heads") cfg.indexer_n_heads = v;
  else if (key == "indexer_kv_heads") cfg.indexer_kv_heads = v;
  else if (key == "indexer_head_dim") cfg.indexer_head_dim = v;
  else if (key == "indexer_budget") cfg.indexer_budget = v;
  else if (key == "indexer_compress_ratio") cfg.indexer_compress_ratio = v;
  else if (key == "num_experts") cfg.num_experts = v;
  else if (key == "num_experts_per_tok" || key == "num_experts_per_token") cfg.num_experts_per_tok = v;
  else if (key == "moe_intermediate_size") cfg.moe_intermediate_size = v;
  else if (key == "shared_expert_intermediate_size") cfg.shared_expert_intermediate_size = v;
  else if (key == "ple_conv_kernel_size") cfg.ple_conv_kernel_size = v;
  else if (key == "ngram_size") cfg.ngram_size = v;
  else if (key == "heads_per_ngram") cfg.heads_per_ngram = v;
  else if (key == "split_ngram_parts") cfg.split_ngram_parts = v;
  else if (key == "eos_token_id") cfg.eos_token_id = v;
  else if (key == "bos_token_id") cfg.bos_token_id = v;
  else if (key == "rms_norm_eps") cfg.rms_norm_eps = d;
  else if (key == "rope_theta") cfg.rope_theta = d;
  else if (key == "partial_rotary_factor") cfg.partial_rotary_factor = d;
  else return false;
  return true;
}

bool parse_string_array(Cursor& c, std::vector<std::string>& out) {
  if (!c.consume('[')) {
    return false;
  }
  out.clear();
  c.skip_ws();
  if (c.try_consume(']')) {
    return true;
  }
  while (true) {
    std::string item;
    if (!c.parse_string(item)) {
      return false;
    }
    out.push_back(std::move(item));
    c.skip_ws();
    if (c.try_consume(',')) {
      c.skip_ws();
      if (c.try_consume(']')) {
        break;
      }
      continue;
    }
    if (!c.consume(']')) {
      return false;
    }
    break;
  }
  return true;
}

bool parse_config_object(Cursor& c, RuntimeModelConfig& cfg, int depth);

bool parse_config_value(Cursor& c, RuntimeModelConfig& cfg, const std::string& key, int depth) {
  char p = c.peek();
  if (p == '{') {
    if (key == "vision_config" || key == "mtp" || key == "quantization" ||
        key == "quantization_config") {
      return c.skip_value();
    }
    return parse_config_object(c, cfg, depth + 1);
  }
  if (p == 'n') {
    return c.skip_value();
  }
  if (p == '[') {
    if (key == "layer_types") {
      return parse_string_array(c, cfg.layer_types);
    }
    if (key == "ple_layer_ids" || key == "eos_token_id" || key == "bos_token_id") {
      std::vector<int64_t> arr;
      if (!parse_i64_array(c, arr)) {
        return false;
      }
      if (key == "ple_layer_ids") {
        cfg.ple_layer_ids = std::move(arr);
      } else if (!arr.empty()) {
        if (key == "eos_token_id") {
          cfg.eos_token_id = arr[0];
        } else {
          cfg.bos_token_id = arr[0];
        }
      }
      return true;
    }
    return c.skip_value();
  }
  if (p == '-' || (p >= '0' && p <= '9')) {
    Num num;
    if (!c.parse_number(num)) {
      return false;
    }
    if (key == "ple_layer_ids") {
      cfg.ple_layer_ids = {num.as_i64()};
      return true;
    }
    assign_config_field(cfg, key, num);
    return true;
  }
  return c.skip_value();
}

bool parse_config_object(Cursor& c, RuntimeModelConfig& cfg, int depth) {
  if (depth > 64) {
    return c.fail("config nesting too deep");
  }
  if (!c.consume('{')) {
    return false;
  }
  while (true) {
    std::string key;
    int step = c.next_object_field(key);
    if (step == 0) {
      break;
    }
    if (step < 0) {
      return false;
    }
    if (!parse_config_value(c, cfg, key, depth)) {
      return false;
    }
    int sep = c.object_sep();
    if (sep < 0) {
      return false;
    }
    if (sep == 0) {
      break;
    }
  }
  return true;
}

bool parse_config_json(std::string_view json, RuntimeModelConfig& cfg, std::string& err) {
  Cursor c;
  c.s = json;
  c.err = &err;
  c.what = "config.json";
  if (!parse_config_object(c, cfg, 0)) {
    if (err.empty()) {
      err = "config.json parse failed";
    }
    return false;
  }
  return true;
}

bool parse_index(std::string_view json, std::vector<std::string>& files, std::string& err) {
  Cursor c;
  c.s = json;
  c.err = &err;
  c.what = "index.json";
  if (!c.consume('{')) {
    return false;
  }
  bool saw_map = false;
  std::unordered_set<std::string, SvHash, SvEq> seen;
  seen.reserve(16);
  while (true) {
    std::string key;
    int step = c.next_object_field(key);
    if (step == 0) {
      break;
    }
    if (step < 0) {
      return false;
    }
    if (key == "weight_map") {
      saw_map = true;
      if (!c.consume('{')) {
        return false;
      }
      while (true) {
        c.skip_ws();
        if (c.i < c.s.size() && c.s[c.i] == '}') {
          ++c.i;
          break;
        }
        if (!c.skip_string() || !c.consume(':')) {
          return false;
        }
        std::string storage;
        std::string_view shard;
        if (!c.parse_string_ref(shard, storage)) {
          return false;
        }
        if (!seen.contains(shard)) {
          seen.emplace(shard);
          files.emplace_back(shard);
        }
        int sep = c.object_sep();
        if (sep < 0) {
          return false;
        }
        if (sep == 0) {
          break;
        }
      }
    } else if (!c.skip_value()) {
      return false;
    }
    int sep = c.object_sep();
    if (sep < 0) {
      return false;
    }
    if (sep == 0) {
      break;
    }
  }
  if (!saw_map) {
    err = "index.json missing weight_map";
    return false;
  }
  return true;
}

}  // namespace

struct SafetensorsStore::Impl {
  std::vector<Shard> shards;
  std::unordered_map<std::string, TensorView, SvHash, SvEq> tensors;
  RuntimeModelConfig config;

  bool map_shard(const std::string& path, std::string& err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      err = "open " + path + ": " + std::strerror(errno);
      return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      err = "fstat " + path + ": " + std::strerror(errno);
      ::close(fd);
      return false;
    }
    if (st.st_size < 8) {
      err = "safetensors too small: " + path;
      ::close(fd);
      return false;
    }
    size_t len = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
      int e = errno;
      ::close(fd);
      err = "mmap " + path + ": " + std::strerror(e);
      return false;
    }
#if defined(MADV_SEQUENTIAL)
    ::madvise(p, len, MADV_SEQUENTIAL);
#endif
    Shard shard;
    shard.path = path;
    shard.fd = fd;
    shard.map = p;
    shard.len = len;
    shards.push_back(std::move(shard));
    return true;
  }

  bool parse_header(size_t shard_index, std::string& err) {
    Shard& shard = shards[shard_index];
    const auto* bytes = static_cast<const uint8_t*>(shard.map);
    uint64_t header_size = load_u64_le(bytes);
    if (header_size > shard.len - 8) {
      err = "safetensors header size exceeds file";
      return false;
    }
    std::string_view header(reinterpret_cast<const char*>(bytes) + 8, static_cast<size_t>(header_size));
    const uint8_t* data_base = bytes + 8 + header_size;
    uint64_t data_len = static_cast<uint64_t>(shard.len - 8) - header_size;

    Cursor c;
    c.s = header;
    c.err = &err;
    c.what = "safetensors header";
    if (!c.consume('{')) {
      return false;
    }
    if (tensors.size() + header_size / 32 > tensors.size()) {
      tensors.reserve(tensors.size() + static_cast<size_t>(header_size / 32) + 8);
    }
    while (true) {
      std::string name;
      int step = c.next_object_field(name);
      if (step == 0) {
        break;
      }
      if (step < 0) {
        return false;
      }
      char p = c.peek();
      if (p != '{') {
        if (!c.skip_value()) {
          return false;
        }
      } else {
        TensorMeta meta;
        if (!parse_tensor_object(c, meta)) {
          return false;
        }
        if (meta.has_offsets && name != "__metadata__") {
          if (meta.begin > meta.end || meta.end > data_len) {
            err = "tensor data_offsets out of range: " + name;
            return false;
          }
          TensorView tv;
          tv.dtype = meta.dtype;
          tv.shape = std::move(meta.shape);
          tv.nbytes = static_cast<size_t>(meta.end - meta.begin);
          tv.data = data_base + meta.begin;
          auto it = tensors.find(name);
          if (it == tensors.end()) {
            it = tensors.emplace(name, TensorView{}).first;
          }
          tv.name = it->first;
          it->second = std::move(tv);
        }
      }
      int sep = c.object_sep();
      if (sep < 0) {
        return false;
      }
      if (sep == 0) {
        break;
      }
    }
    return true;
  }

  bool load_config_at(const std::string& path, std::string& err) {
    std::string buf;
    if (!read_all(path, buf, err)) {
      return false;
    }
    return parse_config_json(buf, config, err);
  }

  bool maybe_config(const std::string& dir, std::string& err) {
    std::string cfg = dir + "/config.json";
    if (!is_reg(cfg)) {
      return true;
    }
    return load_config_at(cfg, err);
  }

  bool load_file(const std::string& path, std::string& err) {
    if (!map_shard(path, err)) {
      return false;
    }
    tensors.reserve(1024);
    if (!parse_header(0, err)) {
      return false;
    }
    auto slash = path.rfind('/');
    std::string dir = slash == std::string::npos ? std::string(".") : path.substr(0, slash);
    return maybe_config(dir, err);
  }

  bool load_dir(const std::string& dir, std::string& err) {
    std::string index_path = dir + "/model.safetensors.index.json";
    std::string index_buf;
    if (!read_all(index_path, index_buf, err)) {
      return false;
    }
    std::vector<std::string> names;
    if (!parse_index(index_buf, names, err)) {
      return false;
    }
    if (names.empty()) {
      err = "index.json weight_map is empty";
      return false;
    }
    tensors.reserve(131072);
    for (const std::string& name : names) {
      std::string sp = (!name.empty() && name[0] == '/') ? name : dir + "/" + name;
      if (!map_shard(sp, err)) {
        return false;
      }
      if (!parse_header(shards.size() - 1, err)) {
        return false;
      }
    }
    return maybe_config(dir, err);
  }

  bool load(const std::string& path_in, std::string& err) {
    std::string path = path_in;
    while (path.size() > 1 && path.back() == '/') {
      path.pop_back();
    }
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) {
      err = "stat " + path + ": " + std::strerror(errno);
      return false;
    }
    if (S_ISDIR(st.st_mode)) {
      return load_dir(path, err);
    }
    if (!S_ISREG(st.st_mode)) {
      err = "not a file or directory: " + path;
      return false;
    }
    return load_file(path, err);
  }
};

SafetensorsStore::SafetensorsStore() = default;
SafetensorsStore::~SafetensorsStore() = default;
SafetensorsStore::SafetensorsStore(SafetensorsStore&&) noexcept = default;
SafetensorsStore& SafetensorsStore::operator=(SafetensorsStore&&) noexcept = default;

bool SafetensorsStore::open(const std::string& dir_or_file, std::string& err) {
  err.clear();
  auto impl = std::make_unique<Impl>();
  if (!impl->load(dir_or_file, err)) {
    return false;
  }
  impl_ = std::move(impl);
  return true;
}

const TensorView* SafetensorsStore::find(std::string_view name) const {
  if (!impl_) {
    return nullptr;
  }
  auto it = impl_->tensors.find(name);
  if (it == impl_->tensors.end()) {
    return nullptr;
  }
  return &it->second;
}

std::vector<const TensorView*> SafetensorsStore::all_tensors() const {
  std::vector<const TensorView*> out;
  if (!impl_) return out;
  out.reserve(impl_->tensors.size());
  for (const auto& kv : impl_->tensors) {
    out.push_back(&kv.second);
  }
  return out;
}

size_t SafetensorsStore::tensor_count() const {
  return impl_ ? impl_->tensors.size() : 0;
}

size_t SafetensorsStore::shard_count() const {
  return impl_ ? impl_->shards.size() : 0;
}

const RuntimeModelConfig& SafetensorsStore::config() const {
  static const RuntimeModelConfig kEmpty;
  return impl_ ? impl_->config : kEmpty;
}

std::vector<MappedShard> SafetensorsStore::mapped_shards() const {
  std::vector<MappedShard> out;
  if (!impl_) {
    return out;
  }
  out.reserve(impl_->shards.size());
  for (const Shard& shard : impl_->shards) {
    MappedShard mapped;
    mapped.filename = shard.path;
    mapped.base = shard.map;
    mapped.len = shard.len;
    out.push_back(std::move(mapped));
  }
  return out;
}

}  // namespace bf
