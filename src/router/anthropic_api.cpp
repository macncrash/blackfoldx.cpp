#include "blackfold/anthropic_api.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace bf {
namespace {

constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kToolOpen = "<tool_call>";
constexpr std::string_view kToolClose = "</tool_call>";

struct DsmlBlockTag {
  std::string_view open;
  std::string_view close;
};

constexpr DsmlBlockTag kDsmlBlockTags[] = {
    {"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>", "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>"},
    {"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>",
     "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>"},
    {"<dsml:calls>", "</dsml:calls>"},
    {"<dsml:function_calls>", "</dsml:function_calls>"},
};

bool is_ascii_ws(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

std::string_view trim_ascii_ws(std::string_view s) noexcept {
  size_t b = 0;
  while (b < s.size() && is_ascii_ws(s[b])) ++b;
  size_t e = s.size();
  while (e > b && is_ascii_ws(s[e - 1])) --e;
  return s.substr(b, e - b);
}

bool is_proper_prefix(std::string_view candidate, std::string_view target) noexcept {
  return candidate.size() < target.size() && target.substr(0, candidate.size()) == candidate;
}

// Strict RFC 8259 JSON recursive-descent cursor with depth limiting.
struct JsonCursor {
  static constexpr int kMaxDepth = 128;

  std::string_view s;
  size_t i = 0;
  std::string* err = nullptr;

  bool fail(const char* msg) {
    if (err != nullptr && err->empty()) {
      *err = std::string(msg) + " at " + std::to_string(i);
    }
    return false;
  }

  void skip_ws() noexcept {
    while (i < s.size() && is_ascii_ws(s[i])) ++i;
  }

  char peek() noexcept {
    skip_ws();
    return i < s.size() ? s[i] : '\0';
  }

  bool try_consume(char ch) noexcept {
    skip_ws();
    if (i < s.size() && s[i] == ch) {
      ++i;
      return true;
    }
    return false;
  }

  bool consume(char ch) {
    if (!try_consume(ch)) return fail("expected delimiter");
    return true;
  }

  static int hex_val(char h) noexcept {
    if (h >= '0' && h <= '9') return h - '0';
    if (h >= 'a' && h <= 'f') return h - 'a' + 10;
    if (h >= 'A' && h <= 'F') return h - 'A' + 10;
    return -1;
  }

  bool read_u4(uint32_t& cp) {
    if (i + 4 > s.size()) return fail("truncated \\u escape");
    cp = 0;
    for (int k = 0; k < 4; ++k) {
      const int v = hex_val(s[i++]);
      if (v < 0) return fail("bad \\u escape");
      cp = (cp << 4) | static_cast<uint32_t>(v);
    }
    return true;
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

  bool parse_string(std::string& out) {
    skip_ws();
    if (i >= s.size() || s[i] != '"') return fail("expected string");
    ++i;
    out.clear();
    while (i < s.size()) {
      const unsigned char uc = static_cast<unsigned char>(s[i++]);
      if (uc == '"') return true;
      if (uc < 0x20u) return fail("unescaped control character in string");
      if (uc != '\\') {
        out.push_back(static_cast<char>(uc));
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
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!read_u4(cp)) return false;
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
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            return fail("unpaired low surrogate");
          }
          append_utf8(out, cp);
          break;
        }
        default:
          return fail("bad escape");
      }
    }
    return fail("unterminated string");
  }

  bool skip_string() {
    skip_ws();
    if (i >= s.size() || s[i] != '"') return fail("expected string");
    ++i;
    while (i < s.size()) {
      const unsigned char uc = static_cast<unsigned char>(s[i++]);
      if (uc == '"') return true;
      if (uc < 0x20u) return fail("unescaped control character in string");
      if (uc == '\\') {
        if (i >= s.size()) return fail("truncated escape");
        const char e = s[i++];
        switch (e) {
          case '"':
          case '\\':
          case '/':
          case 'b':
          case 'f':
          case 'n':
          case 'r':
          case 't':
            break;
          case 'u': {
            uint32_t cp = 0;
            if (!read_u4(cp)) return false;
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') {
                return fail("bad surrogate pair");
              }
              i += 2;
              uint32_t lo = 0;
              if (!read_u4(lo) || lo < 0xDC00u || lo > 0xDFFFu) {
                return fail("bad surrogate pair");
              }
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              return fail("unpaired low surrogate");
            }
            break;
          }
          default:
            return fail("bad escape");
        }
      }
    }
    return fail("unterminated string");
  }

  // Validates an RFC 8259 number slice and advances `i`.
  bool scan_number(std::string_view& slice) {
    skip_ws();
    const size_t start = i;
    size_t j = i;
    if (j < s.size() && s[j] == '-') ++j;
    if (j >= s.size()) return fail("expected number");
    if (s[j] == '0') {
      ++j;
      if (j < s.size() && s[j] >= '0' && s[j] <= '9') {
        return fail("leading zero in number");
      }
    } else if (s[j] >= '1' && s[j] <= '9') {
      while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
    } else {
      return fail("expected number");
    }
    if (j < s.size() && s[j] == '.') {
      ++j;
      if (j >= s.size() || s[j] < '0' || s[j] > '9') return fail("bad fraction");
      while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
    }
    if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
      ++j;
      if (j < s.size() && (s[j] == '+' || s[j] == '-')) ++j;
      if (j >= s.size() || s[j] < '0' || s[j] > '9') return fail("bad exponent");
      while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
    }
    slice = s.substr(start, j - start);
    i = j;
    return true;
  }

  bool skip_number() {
    std::string_view slice;
    return scan_number(slice);
  }

  bool parse_double(double& out) {
    std::string_view slice;
    if (!scan_number(slice)) return false;
    std::string tmp(slice);
    char* end = nullptr;
    const double v = std::strtod(tmp.c_str(), &end);
    if (end != tmp.c_str() + tmp.size() || !std::isfinite(v)) {
      return fail("number out of range");
    }
    out = v;
    return true;
  }

  bool parse_i64(int64_t& out) {
    std::string_view slice;
    if (!scan_number(slice)) return false;
    // If fractional or exponent present, parse via double and check integral range.
    if (slice.find('.') != std::string_view::npos ||
        slice.find('e') != std::string_view::npos ||
        slice.find('E') != std::string_view::npos) {
      std::string tmp(slice);
      char* end = nullptr;
      const double v = std::strtod(tmp.c_str(), &end);
      if (end != tmp.c_str() + tmp.size() || !std::isfinite(v)) {
        return fail("number out of range");
      }
      if (v < static_cast<double>(INT64_MIN) || v >= 9223372036854775808.0) {
        return fail("integer overflow");
      }
      out = static_cast<int64_t>(v);
      return true;
    }
    size_t pos = 0;
    bool neg = false;
    if (slice[pos] == '-') {
      neg = true;
      ++pos;
    }
    uint64_t acc = 0;
    const uint64_t limit = neg ? (static_cast<uint64_t>(INT64_MAX) + 1u)
                               : static_cast<uint64_t>(INT64_MAX);
    while (pos < slice.size()) {
      const uint64_t d = static_cast<uint64_t>(slice[pos++] - '0');
      if (acc > (limit - d) / 10u) return fail("integer overflow");
      acc = acc * 10u + d;
    }
    if (neg) {
      if (acc == static_cast<uint64_t>(INT64_MAX) + 1u) {
        out = INT64_MIN;
      } else {
        out = -static_cast<int64_t>(acc);
      }
    } else {
      out = static_cast<int64_t>(acc);
    }
    return true;
  }

  bool skip_literal(const char* lit, size_t n) {
    skip_ws();
    if (s.compare(i, n, lit) != 0) return fail("expected literal");
    const size_t j = i + n;
    if (j < s.size()) {
      const unsigned char c = static_cast<unsigned char>(s[j]);
      if (std::isalnum(c) || c == '_') return fail("expected literal");
    }
    i = j;
    return true;
  }

  bool parse_bool(bool& out) {
    skip_ws();
    if (s.compare(i, 4, "true") == 0) {
      if (i + 4 < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i + 4]);
        if (std::isalnum(c) || c == '_') return fail("expected bool");
      }
      i += 4;
      out = true;
      return true;
    }
    if (s.compare(i, 5, "false") == 0) {
      if (i + 5 < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i + 5]);
        if (std::isalnum(c) || c == '_') return fail("expected bool");
      }
      i += 5;
      out = false;
      return true;
    }
    return fail("expected bool");
  }

  bool skip_value(int depth = 0) {
    if (depth > kMaxDepth) return fail("nesting too deep");
    const char c = peek();
    if (c == '"') return skip_string();
    if (c == '{') {
      ++i;
      if (try_consume('}')) return true;
      while (true) {
        if (!skip_string()) return false;
        if (!consume(':')) return false;
        if (!skip_value(depth + 1)) return false;
        if (try_consume(',')) continue;
        return consume('}');
      }
    }
    if (c == '[') {
      ++i;
      if (try_consume(']')) return true;
      while (true) {
        if (!skip_value(depth + 1)) return false;
        if (try_consume(',')) continue;
        return consume(']');
      }
    }
    if (c == 't') return skip_literal("true", 4);
    if (c == 'f') return skip_literal("false", 5);
    if (c == 'n') return skip_literal("null", 4);
    if (c == '-' || (c >= '0' && c <= '9')) return skip_number();
    return fail("expected value");
  }

  bool capture_raw_value(std::string& raw_out) {
    skip_ws();
    const size_t start = i;
    if (!skip_value(0)) return false;
    raw_out.assign(s.substr(start, i - start));
    return true;
  }

  bool at_end() noexcept {
    skip_ws();
    return i == s.size();
  }
};

bool is_valid_json_value(std::string_view sv) {
  JsonCursor c;
  c.s = sv;
  return c.skip_value() && c.at_end();
}

bool is_valid_json_object(std::string_view sv) {
  JsonCursor c;
  c.s = sv;
  if (c.peek() != '{') return false;
  return c.skip_value() && c.at_end();
}

// Re-escapes unescaped control characters (< 0x20, e.g. raw \n, \r, \t) inside
// JSON string literals so LLM-emitted JSON tool calls still parse strictly.
std::string sanitize_json_tool_body(std::string_view in) {
  std::string out;
  out.reserve(in.size() + 16);
  bool in_str = false;
  bool esc = false;
  for (size_t i = 0; i < in.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(in[i]);
    if (!in_str) {
      out.push_back(static_cast<char>(c));
      if (c == '"') in_str = true;
      continue;
    }
    if (esc) {
      out.push_back(static_cast<char>(c));
      esc = false;
      continue;
    }
    if (c == '\\') {
      out.push_back('\\');
      esc = true;
      continue;
    }
    if (c == '"') {
      out.push_back('"');
      in_str = false;
      continue;
    }
    if (c < 0x20u) {
      switch (c) {
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default: {
          constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[c >> 4]);
          out.push_back(kHex[c & 0x0Fu]);
          break;
        }
      }
      continue;
    }
    out.push_back(static_cast<char>(c));
  }
  return out;
}

// Parse JSON-format tool call: `{"name": "...", "arguments": {...}}`
// (accepts `"args"` for Inkling-2 and `"parameters"` alias, stringified JSON
// object for arguments, `null`/omitted -> `"{}"`, and falls back to collecting
// extra top-level keys if no explicit arguments/args/parameters object is present).
bool parse_json_tool_call_strict(std::string_view body,
                                 std::string& name_out,
                                 std::string& args_json_out) {
  JsonCursor c;
  c.s = body;
  if (!c.consume('{')) return false;

  std::string name;
  bool has_name = false;
  std::string args_raw;
  bool has_args = false;
  std::string short_args_raw;
  bool has_short_args = false;
  std::string params_raw;
  bool has_params = false;
  std::string extra_json = "{";
  bool has_extra = false;

  if (!c.try_consume('}')) {
    while (true) {
      std::string key;
      if (!c.parse_string(key) || !c.consume(':')) return false;
      if (key == "name") {
        if (!c.parse_string(name)) return false;
        has_name = true;
      } else if (key == "arguments" || key == "args" || key == "parameters") {
        const char p = c.peek();
        std::string parsed_args;
        if (p == '{') {
          if (!c.capture_raw_value(parsed_args)) return false;
        } else if (p == '"') {
          std::string encoded;
          if (!c.parse_string(encoded)) return false;
          const std::string_view trimmed = trim_ascii_ws(encoded);
          if (trimmed.empty()) {
            parsed_args = "{}";
          } else if (is_valid_json_object(trimmed)) {
            parsed_args.assign(trimmed);
          } else {
            const std::string sanitized = sanitize_json_tool_body(trimmed);
            if (is_valid_json_object(sanitized)) {
              parsed_args = sanitized;
            } else {
              return false;
            }
          }
        } else if (p == 'n') {
          if (!c.skip_literal("null", 4)) return false;
          parsed_args = "{}";
        } else {
          return false;
        }
        if (key == "arguments") {
          args_raw = std::move(parsed_args);
          has_args = true;
        } else if (key == "args") {
          short_args_raw = std::move(parsed_args);
          has_short_args = true;
        } else {
          params_raw = std::move(parsed_args);
          has_params = true;
        }
      } else {
        std::string raw_val;
        if (!c.capture_raw_value(raw_val)) return false;
        if (key != "type" && key != "id" && key != "index") {
          if (has_extra) extra_json.push_back(',');
          extra_json.push_back('"');
          extra_json += anthropic::json_escape(key);
          extra_json += "\":";
          extra_json += raw_val;
          has_extra = true;
        }
      }
      if (c.try_consume(',')) continue;
      if (!c.consume('}')) return false;
      break;
    }
  }

  if (!c.at_end()) return false;
  if (!has_name || name.empty()) return false;

  name_out = std::move(name);
  if (has_args) {
    args_json_out = std::move(args_raw);
  } else if (has_short_args) {
    args_json_out = std::move(short_args_raw);
  } else if (has_params) {
    args_json_out = std::move(params_raw);
  } else if (has_extra) {
    extra_json.push_back('}');
    args_json_out = std::move(extra_json);
  } else {
    args_json_out = "{}";
  }
  return true;
}

bool parse_json_tool_call(std::string_view body,
                          std::string& name_out,
                          std::string& args_json_out) {
  if (parse_json_tool_call_strict(body, name_out, args_json_out)) return true;
  const std::string sanitized = sanitize_json_tool_body(body);
  if (sanitized != body && parse_json_tool_call_strict(sanitized, name_out, args_json_out)) {
    return true;
  }
  // Recover from a single stray trailing `}` occasionally emitted by models.
  const std::string_view trimmed = trim_ascii_ws(sanitized);
  if (trimmed.size() >= 4 && trimmed[trimmed.size() - 1] == '}' &&
      trimmed[trimmed.size() - 2] == '}') {
    const std::string_view stripped = trimmed.substr(0, trimmed.size() - 1);
    if (parse_json_tool_call_strict(stripped, name_out, args_json_out)) return true;
  }
  return false;
}

// Parse Qwen XML-format tool call:
// `<function=name><parameter=k1>v1</parameter><parameter=k2>v2</parameter></function>`
bool parse_xml_tool_call(std::string_view body,
                         std::string& name_out,
                         std::string& args_json_out) {
  constexpr std::string_view kFuncOpen = "<function=";
  constexpr std::string_view kFuncClose = "</function>";
  constexpr std::string_view kParamOpen = "<parameter=";
  constexpr std::string_view kParamClose = "</parameter>";

  const std::string_view trimmed = trim_ascii_ws(body);
  if (trimmed.size() < kFuncOpen.size() + kFuncClose.size() + 2) return false;
  if (trimmed.substr(0, kFuncOpen.size()) != kFuncOpen) return false;
  if (trimmed.substr(trimmed.size() - kFuncClose.size()) != kFuncClose) return false;

  const size_t gt = trimmed.find('>', kFuncOpen.size());
  if (gt == std::string_view::npos) return false;
  const size_t func_close_pos = trimmed.size() - kFuncClose.size();
  if (gt >= func_close_pos) return false;

  const std::string_view func_name = trim_ascii_ws(trimmed.substr(kFuncOpen.size(), gt - kFuncOpen.size()));
  if (func_name.empty() || func_name.find('<') != std::string_view::npos) return false;

  const std::string_view inner = trimmed.substr(gt + 1, func_close_pos - (gt + 1));
  std::string json = "{";
  bool first = true;
  size_t pos = 0;

  while (pos < inner.size()) {
    while (pos < inner.size() && is_ascii_ws(inner[pos])) ++pos;
    if (pos >= inner.size()) break;
    if (inner.substr(pos, kParamOpen.size()) != kParamOpen) return false;

    const size_t name_start = pos + kParamOpen.size();
    const size_t pgt = inner.find('>', name_start);
    if (pgt == std::string_view::npos) return false;

    const std::string_view param_name = trim_ascii_ws(inner.substr(name_start, pgt - name_start));
    if (param_name.empty() || param_name.find('<') != std::string_view::npos) return false;

    const size_t val_start = pgt + 1;
    const size_t pend = inner.find(kParamClose, val_start);
    if (pend == std::string_view::npos) return false;

    std::string_view raw_val = inner.substr(val_start, pend - val_start);
    // Strip at most one leading and one trailing newline added by pretty-printed XML.
    if (!raw_val.empty() && raw_val.front() == '\r') raw_val.remove_prefix(1);
    if (!raw_val.empty() && raw_val.front() == '\n') raw_val.remove_prefix(1);
    if (!raw_val.empty() && raw_val.back() == '\n') raw_val.remove_suffix(1);
    if (!raw_val.empty() && raw_val.back() == '\r') raw_val.remove_suffix(1);

    if (!first) json.push_back(',');
    first = false;
    json.push_back('"');
    json += anthropic::json_escape(param_name);
    json += "\":";

    const std::string_view tv = trim_ascii_ws(raw_val);
    const bool looks_structured_or_scalar =
        !tv.empty() &&
        (tv == "true" || tv == "false" || tv == "null" ||
         tv.front() == '{' || tv.front() == '[' ||
         tv.front() == '-' || (tv.front() >= '0' && tv.front() <= '9'));
    if (looks_structured_or_scalar && is_valid_json_value(tv)) {
      json.append(tv);
    } else {
      json.push_back('"');
      json += anthropic::json_escape(raw_val);
      json.push_back('"');
    }

    pos = pend + kParamClose.size();
  }

  json.push_back('}');
  name_out.assign(func_name);
  args_json_out = std::move(json);
  return true;
}

// Parse GLM-5 XML-format tool call:
// `func_name<arg_key>k1</arg_key><arg_value>v1</arg_value>...`
bool parse_glm5_xml_tool_call(std::string_view body,
                              std::string& name_out,
                              std::string& args_json_out) {
  constexpr std::string_view kKeyOpen = "<arg_key>";
  constexpr std::string_view kKeyClose = "</arg_key>";
  constexpr std::string_view kValOpen = "<arg_value>";
  constexpr std::string_view kValClose = "</arg_value>";

  const std::string_view trimmed = trim_ascii_ws(body);
  if (trimmed.empty() || trimmed.front() == '{' || trimmed.front() == '<') return false;

  const size_t first_key = trimmed.find(kKeyOpen);
  const std::string_view func_name = trim_ascii_ws(
      first_key == std::string_view::npos ? trimmed : trimmed.substr(0, first_key));
  if (func_name.empty()) return false;
  for (char c : func_name) {
    if (is_ascii_ws(c) || c == '<' || c == '>' || c == '{' || c == '}' || c == '"') return false;
  }

  // Require at least one <arg_key> or bare single identifier (no spaces/tags)
  std::string json = "{";
  bool first = true;
  if (first_key != std::string_view::npos) {
    size_t pos = first_key;
    while (pos < trimmed.size()) {
      while (pos < trimmed.size() && is_ascii_ws(trimmed[pos])) ++pos;
      if (pos >= trimmed.size()) break;
      if (trimmed.substr(pos, kKeyOpen.size()) != kKeyOpen) return false;
      const size_t ks = pos + kKeyOpen.size();
      const size_t ke = trimmed.find(kKeyClose, ks);
      if (ke == std::string_view::npos) return false;
      const std::string_view param_name = trim_ascii_ws(trimmed.substr(ks, ke - ks));
      if (param_name.empty()) return false;

      pos = ke + kKeyClose.size();
      while (pos < trimmed.size() && is_ascii_ws(trimmed[pos])) ++pos;
      if (trimmed.substr(pos, kValOpen.size()) != kValOpen) return false;
      const size_t vs = pos + kValOpen.size();
      const size_t ve = trimmed.find(kValClose, vs);
      if (ve == std::string_view::npos) return false;

      std::string_view raw_val = trimmed.substr(vs, ve - vs);
      if (!raw_val.empty() && raw_val.front() == '\r') raw_val.remove_prefix(1);
      if (!raw_val.empty() && raw_val.front() == '\n') raw_val.remove_prefix(1);
      if (!raw_val.empty() && raw_val.back() == '\n') raw_val.remove_suffix(1);
      if (!raw_val.empty() && raw_val.back() == '\r') raw_val.remove_suffix(1);

      if (!first) json.push_back(',');
      first = false;
      json.push_back('"');
      json += anthropic::json_escape(param_name);
      json += "\":";

      const std::string_view tv = trim_ascii_ws(raw_val);
      const bool looks_structured_or_scalar =
          !tv.empty() &&
          (tv == "true" || tv == "false" || tv == "null" ||
           tv.front() == '{' || tv.front() == '[' ||
           tv.front() == '-' || (tv.front() >= '0' && tv.front() <= '9'));
      if (looks_structured_or_scalar && is_valid_json_value(tv)) {
        json.append(tv);
      } else {
        json.push_back('"');
        json += anthropic::json_escape(raw_val);
        json.push_back('"');
      }

      pos = ve + kValClose.size();
    }
  }

  json.push_back('}');
  name_out.assign(func_name);
  args_json_out = std::move(json);
  return true;
}

bool extract_xml_attr(std::string_view attrs, std::string_view key, std::string& val_out) {
  size_t pos = 0;
  while (pos < attrs.size()) {
    while (pos < attrs.size() && is_ascii_ws(attrs[pos])) ++pos;
    if (pos >= attrs.size()) break;
    const size_t kstart = pos;
    while (pos < attrs.size() && !is_ascii_ws(attrs[pos]) && attrs[pos] != '=') ++pos;
    const std::string_view k = attrs.substr(kstart, pos - kstart);
    while (pos < attrs.size() && is_ascii_ws(attrs[pos])) ++pos;
    if (pos >= attrs.size() || attrs[pos] != '=') {
      while (pos < attrs.size() && !is_ascii_ws(attrs[pos])) ++pos;
      continue;
    }
    ++pos;
    while (pos < attrs.size() && is_ascii_ws(attrs[pos])) ++pos;
    if (pos >= attrs.size()) break;
    std::string_view v;
    if (attrs[pos] == '"' || attrs[pos] == '\'') {
      const char q = attrs[pos++];
      const size_t vstart = pos;
      while (pos < attrs.size() && attrs[pos] != q) ++pos;
      v = attrs.substr(vstart, pos - vstart);
      if (pos < attrs.size() && attrs[pos] == q) ++pos;
    } else {
      const size_t vstart = pos;
      while (pos < attrs.size() && !is_ascii_ws(attrs[pos])) ++pos;
      v = attrs.substr(vstart, pos - vstart);
    }
    if (k == key) {
      val_out.assign(v);
      return true;
    }
  }
  return false;
}

// Parse DeepSeek-V4.1 / V3.2 DSML `<｜DSML｜ calls>` body containing one or more:
//   <｜DSML｜ invoke name="fn">
//   <｜DSML｜ parameter name="k" string="true|false">val</｜DSML｜ parameter>
//   </｜DSML｜ invoke>
// Also supports `<｜DSML｜invoke ...>` (no space) and `<dsml:invoke ...>` variants.
bool parse_dsml_tool_calls(std::string_view body,
                           std::vector<std::pair<std::string, std::string>>& calls_out) {
  calls_out.clear();
  struct TagPair {
    std::string_view open_prefix;
    std::string_view close_tag;
  };
  constexpr TagPair kInvokeTags[] = {
      {"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke", "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke>"},
      {"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke", "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke>"},
      {"<dsml:invoke", "</dsml:invoke>"},
  };
  constexpr TagPair kParamTags[] = {
      {"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter",
       "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter>"},
      {"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter",
       "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter>"},
      {"<dsml:parameter", "</dsml:parameter>"},
  };

  auto find_next = [](std::string_view s, size_t from, const TagPair* tags, size_t ntags,
                      size_t& matched_idx) -> size_t {
    size_t best = std::string_view::npos;
    for (size_t i = 0; i < ntags; ++i) {
      const size_t p = s.find(tags[i].open_prefix, from);
      if (p != std::string_view::npos && p < best) {
        const size_t after = p + tags[i].open_prefix.size();
        if (after < s.size() && (is_ascii_ws(s[after]) || s[after] == '>')) {
          best = p;
          matched_idx = i;
        }
      }
    }
    return best;
  };

  size_t pos = 0;
  while (pos < body.size()) {
    size_t inv_idx = 0;
    const size_t inv_pos = find_next(body, pos, kInvokeTags, 3, inv_idx);
    if (inv_pos == std::string_view::npos) break;

    const auto& itag = kInvokeTags[inv_idx];
    const size_t attr_start = inv_pos + itag.open_prefix.size();
    const size_t gt = body.find('>', attr_start);
    if (gt == std::string_view::npos) break;

    const size_t inv_end = body.find(itag.close_tag, gt + 1);
    if (inv_end == std::string_view::npos) break;

    std::string fn_name;
    if (!extract_xml_attr(body.substr(attr_start, gt - attr_start), "name", fn_name) ||
        fn_name.empty()) {
      pos = inv_end + itag.close_tag.size();
      continue;
    }

    const std::string_view inner = body.substr(gt + 1, inv_end - (gt + 1));
    std::string json = "{";
    bool first = true;
    size_t ppos = 0;
    while (ppos < inner.size()) {
      size_t pidx = 0;
      const size_t pstart = find_next(inner, ppos, kParamTags, 3, pidx);
      if (pstart == std::string_view::npos) break;
      const auto& ptag = kParamTags[pidx];
      const size_t pattr_start = pstart + ptag.open_prefix.size();
      const size_t pgt = inner.find('>', pattr_start);
      if (pgt == std::string_view::npos) break;
      const size_t pend = inner.find(ptag.close_tag, pgt + 1);
      if (pend == std::string_view::npos) break;

      const std::string_view pattrs = inner.substr(pattr_start, pgt - pattr_start);
      std::string pname;
      if (extract_xml_attr(pattrs, "name", pname) && !pname.empty()) {
        std::string str_flag;
        const bool has_str_flag = extract_xml_attr(pattrs, "string", str_flag);
        const std::string_view raw_val = inner.substr(pgt + 1, pend - (pgt + 1));

        if (!first) json.push_back(',');
        first = false;
        json.push_back('"');
        json += anthropic::json_escape(pname);
        json += "\":";

        if (has_str_flag && str_flag == "true") {
          json.push_back('"');
          json += anthropic::json_escape(raw_val);
          json.push_back('"');
        } else if (has_str_flag && str_flag == "false") {
          const std::string_view tv = trim_ascii_ws(raw_val);
          if (!tv.empty() && is_valid_json_value(tv)) {
            json.append(tv);
          } else {
            json.push_back('"');
            json += anthropic::json_escape(raw_val);
            json.push_back('"');
          }
        } else {
          const std::string_view tv = trim_ascii_ws(raw_val);
          const bool looks_structured =
              !tv.empty() &&
              (tv == "true" || tv == "false" || tv == "null" || tv.front() == '{' ||
               tv.front() == '[' || tv.front() == '-' ||
               (tv.front() >= '0' && tv.front() <= '9'));
          if (looks_structured && is_valid_json_value(tv)) {
            json.append(tv);
          } else {
            json.push_back('"');
            json += anthropic::json_escape(raw_val);
            json.push_back('"');
          }
        }
      }
      ppos = pend + ptag.close_tag.size();
    }
    json.push_back('}');
    calls_out.emplace_back(std::move(fn_name), std::move(json));
    pos = inv_end + itag.close_tag.size();
  }
  return !calls_out.empty();
}

std::string sse_frame(std::string_view event_type, std::string_view json_data) {
  std::string out;
  out.reserve(event_type.size() + json_data.size() + 20);
  out += "event: ";
  out += event_type;
  out += "\ndata: ";
  out += json_data;
  out += "\n\n";
  return out;
}

std::string resolve_stop_reason(std::string_view override_reason, bool has_tool_use) {
  if (!override_reason.empty() && override_reason != "end_turn") {
    return std::string(override_reason);
  }
  return has_tool_use ? "tool_use" : "end_turn";
}

// Parse Anthropic image `source` object: `{"type":"base64","media_type":"...","data":"..."}`.
bool parse_image_source(JsonCursor& c,
                        std::string& media_type,
                        std::vector<uint8_t>& bytes_out) {
  if (!c.consume('{')) return false;
  std::string src_type;
  std::string data_b64;
  if (!c.try_consume('}')) {
    while (true) {
      std::string key;
      if (!c.parse_string(key) || !c.consume(':')) return false;
      if (key == "type") {
        if (!c.parse_string(src_type)) return false;
      } else if (key == "media_type") {
        if (!c.parse_string(media_type)) return false;
      } else if (key == "data") {
        if (!c.parse_string(data_b64)) return false;
      } else {
        if (!c.skip_value()) return false;
      }
      if (c.try_consume(',')) continue;
      if (!c.consume('}')) return false;
      break;
    }
  }
  if (src_type == "base64") {
    if (data_b64.empty() || !anthropic::decode_base64(data_b64, bytes_out)) {
      return c.fail("invalid base64 image data");
    }
  }
  return true;
}

// Parse `tool_result.content` (either a string or an array of text/image blocks).
bool parse_tool_result_content(JsonCursor& c,
                               std::string& text_out,
                               std::vector<std::vector<uint8_t>>& images) {
  const char p = c.peek();
  if (p == '"') {
    return c.parse_string(text_out);
  }
  if (p == 'n') {
    return c.skip_literal("null", 4);
  }
  if (p != '[') return c.fail("expected string or array for tool_result content");
  if (!c.consume('[')) return false;
  if (c.try_consume(']')) return true;

  while (true) {
    if (!c.consume('{')) return false;
    std::string btype;
    std::string btext;
    std::string media_type;
    std::vector<uint8_t> img_bytes;
    if (!c.try_consume('}')) {
      while (true) {
        std::string key;
        if (!c.parse_string(key) || !c.consume(':')) return false;
        if (key == "type") {
          if (!c.parse_string(btype)) return false;
        } else if (key == "text") {
          if (!c.parse_string(btext)) return false;
        } else if (key == "source" && c.peek() == '{') {
          if (!parse_image_source(c, media_type, img_bytes)) return false;
        } else {
          if (!c.skip_value()) return false;
        }
        if (c.try_consume(',')) continue;
        if (!c.consume('}')) return false;
        break;
      }
    }
    if (btype == "text" && !btext.empty()) {
      if (!text_out.empty()) text_out.push_back('\n');
      text_out += btext;
    } else if (btype == "image" && !img_bytes.empty()) {
      images.push_back(std::move(img_bytes));
      if (!text_out.empty()) text_out.push_back('\n');
      text_out += anthropic::kImageMarker;
    }
    if (c.try_consume(',')) continue;
    return c.consume(']');
  }
}

bool parse_content_block(JsonCursor& c,
                         anthropic::ContentBlock& blk,
                         std::vector<std::vector<uint8_t>>& images,
                         bool& keep_block) {
  keep_block = true;
  if (!c.consume('{')) return false;
  blk = anthropic::ContentBlock{};
  blk.input_json = "{}";
  bool has_type = false;

  if (!c.try_consume('}')) {
    while (true) {
      std::string key;
      if (!c.parse_string(key) || !c.consume(':')) return false;
      if (key == "type") {
        if (!c.parse_string(blk.type)) return false;
        has_type = true;
      } else if (key == "text") {
        if (!c.parse_string(blk.text)) return false;
      } else if (key == "thinking") {
        if (!c.parse_string(blk.thinking)) return false;
      } else if (key == "signature") {
        if (!c.parse_string(blk.signature)) return false;
      } else if (key == "id") {
        if (!c.parse_string(blk.id)) return false;
      } else if (key == "name") {
        if (!c.parse_string(blk.name)) return false;
      } else if (key == "input") {
        if (c.peek() == '{') {
          if (!c.capture_raw_value(blk.input_json)) return false;
        } else if (c.peek() == 'n') {
          if (!c.skip_literal("null", 4)) return false;
          blk.input_json = "{}";
        } else {
          return c.fail("expected object for tool_use input");
        }
      } else if (key == "tool_use_id") {
        if (!c.parse_string(blk.tool_use_id)) return false;
      } else if (key == "is_error") {
        if (!c.parse_bool(blk.is_error)) return false;
      } else if (key == "content") {
        if (!parse_tool_result_content(c, blk.text, images)) return false;
      } else if (key == "source" && c.peek() == '{') {
        if (!parse_image_source(c, blk.media_type, blk.image_bytes)) return false;
      } else {
        if (!c.skip_value()) return false;
      }
      if (c.try_consume(',')) continue;
      if (!c.consume('}')) return false;
      break;
    }
  }

  if (!has_type || blk.type.empty()) return c.fail("content block missing type");
  if (blk.type == "redacted_thinking") {
    keep_block = false;
    return true;
  }
  if (blk.type == "image" && !blk.image_bytes.empty()) {
    images.push_back(blk.image_bytes);
  }
  return true;
}

bool parse_anthropic_message(JsonCursor& c,
                             anthropic::Message& msg,
                             std::vector<std::vector<uint8_t>>& images) {
  if (!c.consume('{')) return false;
  msg = anthropic::Message{};
  bool has_role = false;
  bool has_content = false;

  if (!c.try_consume('}')) {
    while (true) {
      std::string key;
      if (!c.parse_string(key) || !c.consume(':')) return false;
      if (key == "role") {
        if (!c.parse_string(msg.role)) return false;
        has_role = true;
      } else if (key == "content") {
        has_content = true;
        const char p = c.peek();
        if (p == '"') {
          anthropic::ContentBlock blk;
          blk.type = "text";
          if (!c.parse_string(blk.text)) return false;
          msg.content.push_back(std::move(blk));
        } else if (p == '[') {
          if (!c.consume('[')) return false;
          if (!c.try_consume(']')) {
            while (true) {
              anthropic::ContentBlock blk;
              bool keep = true;
              if (!parse_content_block(c, blk, images, keep)) return false;
              if (keep) msg.content.push_back(std::move(blk));
              if (c.try_consume(',')) continue;
              if (!c.consume(']')) return false;
              break;
            }
          }
        } else {
          return c.fail("expected string or array for message content");
        }
      } else {
        if (!c.skip_value()) return false;
      }
      if (c.try_consume(',')) continue;
      if (!c.consume('}')) return false;
      break;
    }
  }

  if (!has_role || (msg.role != "user" && msg.role != "assistant")) {
    return c.fail("invalid or missing message role");
  }
  if (!has_content) return c.fail("missing message content");
  return true;
}

bool parse_system_field(JsonCursor& c, std::string& system_out) {
  system_out.clear();
  const char p = c.peek();
  if (p == '"') {
    return c.parse_string(system_out);
  }
  if (p == 'n') {
    return c.skip_literal("null", 4);
  }
  if (p != '[') return c.fail("expected string or array for system");
  if (!c.consume('[')) return false;
  if (c.try_consume(']')) return true;

  while (true) {
    if (!c.consume('{')) return false;
    std::string btype;
    std::string btext;
    if (!c.try_consume('}')) {
      while (true) {
        std::string key;
        if (!c.parse_string(key) || !c.consume(':')) return false;
        if (key == "type") {
          if (!c.parse_string(btype)) return false;
        } else if (key == "text") {
          if (!c.parse_string(btext)) return false;
        } else {
          if (!c.skip_value()) return false;
        }
        if (c.try_consume(',')) continue;
        if (!c.consume('}')) return false;
        break;
      }
    }
    if ((btype.empty() || btype == "text") && !btext.empty()) {
      if (!system_out.empty()) system_out += "\n\n";
      system_out += btext;
    }
    if (c.try_consume(',')) continue;
    return c.consume(']');
  }
}

bool parse_tools_array(JsonCursor& c, std::vector<anthropic::ToolDefinition>& tools_out) {
  tools_out.clear();
  if (!c.consume('[')) return false;
  if (c.try_consume(']')) return true;

  while (true) {
    if (!c.consume('{')) return false;
    anthropic::ToolDefinition td;
    td.input_schema_json = "{}";
    if (!c.try_consume('}')) {
      while (true) {
        std::string key;
        if (!c.parse_string(key) || !c.consume(':')) return false;
        if (key == "name") {
          if (!c.parse_string(td.name)) return false;
        } else if (key == "description") {
          if (c.peek() == 'n') {
            if (!c.skip_literal("null", 4)) return false;
          } else {
            if (!c.parse_string(td.description)) return false;
          }
        } else if (key == "input_schema") {
          if (c.peek() == '{') {
            if (!c.capture_raw_value(td.input_schema_json)) return false;
          } else if (c.peek() == 'n') {
            if (!c.skip_literal("null", 4)) return false;
            td.input_schema_json = "{}";
          } else {
            return c.fail("expected object for tool input_schema");
          }
        } else {
          if (!c.skip_value()) return false;
        }
        if (c.try_consume(',')) continue;
        if (!c.consume('}')) return false;
        break;
      }
    }
    if (td.name.empty()) return c.fail("tool missing name");
    tools_out.push_back(std::move(td));
    if (c.try_consume(',')) continue;
    return c.consume(']');
  }
}

bool parse_tool_choice(JsonCursor& c, anthropic::ToolChoice& tc) {
  const char p = c.peek();
  if (p == '"') {
    return c.parse_string(tc.type);
  }
  if (p == 'n') {
    return c.skip_literal("null", 4);
  }
  if (!c.consume('{')) return false;
  if (c.try_consume('}')) return true;
  while (true) {
    std::string key;
    if (!c.parse_string(key) || !c.consume(':')) return false;
    if (key == "type") {
      if (!c.parse_string(tc.type)) return false;
    } else if (key == "name") {
      if (!c.parse_string(tc.name)) return false;
    } else if (key == "disable_parallel_tool_use") {
      if (!c.parse_bool(tc.disable_parallel_tool_use)) return false;
    } else {
      if (!c.skip_value()) return false;
    }
    if (c.try_consume(',')) continue;
    return c.consume('}');
  }
}

bool parse_thinking_config(JsonCursor& c, anthropic::ThinkingConfig& cfg) {
  const char p = c.peek();
  if (p == 'n') return c.skip_literal("null", 4);
  if (!c.consume('{')) return false;
  std::string type_str;
  if (!c.try_consume('}')) {
    while (true) {
      std::string key;
      if (!c.parse_string(key) || !c.consume(':')) return false;
      if (key == "type") {
        if (!c.parse_string(type_str)) return false;
      } else if (key == "budget_tokens") {
        if (!c.parse_i64(cfg.budget_tokens)) return false;
      } else {
        if (!c.skip_value()) return false;
      }
      if (c.try_consume(',')) continue;
      if (!c.consume('}')) return false;
      break;
    }
  }
  if (type_str == "enabled" || type_str == "adaptive") {
    cfg.enabled = true;
  } else if (type_str == "disabled") {
    cfg.enabled = false;
  } else if (!type_str.empty()) {
    return c.fail("unknown thinking.type");
  }
  return true;
}

bool parse_string_array(JsonCursor& c, std::vector<std::string>& out) {
  out.clear();
  if (!c.consume('[')) return false;
  if (c.try_consume(']')) return true;
  while (true) {
    std::string item;
    if (!c.parse_string(item)) return false;
    out.push_back(std::move(item));
    if (c.try_consume(',')) continue;
    return c.consume(']');
  }
}

bool try_parse_tool_call_body(std::string_view body,
                              std::string& name_out,
                              std::string& args_json_out) {
  const std::string_view trimmed = trim_ascii_ws(body);
  if (trimmed.empty()) return false;
  if (trimmed.front() == '{') {
    return parse_json_tool_call(trimmed, name_out, args_json_out);
  }
  if (trimmed.front() == '<') {
    return parse_xml_tool_call(trimmed, name_out, args_json_out);
  }
  return parse_glm5_xml_tool_call(trimmed, name_out, args_json_out);
}

}  // namespace

// ============================================================================
// Utf8StreamBuffer
// ============================================================================

std::string Utf8StreamBuffer::feed(std::string_view chunk) {
  if (chunk.empty()) return {};
  std::string work;
  if (!pending_.empty()) {
    work.reserve(pending_.size() + chunk.size());
    work.append(pending_);
    work.append(chunk);
    pending_.clear();
  } else {
    work.assign(chunk);
  }

  const size_t n = work.size();
  const size_t min_i = (n > 3) ? (n - 3) : 0;
  size_t hold_from = n;
  for (size_t i = n; i > min_i; --i) {
    const unsigned char b = static_cast<unsigned char>(work[i - 1]);
    if ((b & 0x80u) == 0u) {
      break;
    }
    if ((b & 0xC0u) == 0x80u) {
      continue;
    }
    size_t expected = 0;
    if (b >= 0xC2u && b <= 0xDFu) {
      expected = 2;
    } else if (b >= 0xE0u && b <= 0xEFu) {
      expected = 3;
    } else if (b >= 0xF0u && b <= 0xF4u) {
      expected = 4;
    } else {
      break;
    }
    const size_t avail = n - (i - 1);
    if (avail < expected) {
      hold_from = i - 1;
    }
    break;
  }

  if (hold_from < n) {
    pending_.assign(work.data() + hold_from, n - hold_from);
    work.resize(hold_from);
  }
  // Guarantee valid UTF-8 output (replace any stray/truncated byte sequences with U+FFFD so
  // strict JSON/SSE clients never fail with UnicodeDecodeError).
  std::string clean;
  bool dirty = false;
  size_t pos = 0;
  const size_t wn = work.size();
  while (pos < wn) {
    const unsigned char c0 = static_cast<unsigned char>(work[pos]);
    size_t seq_len = 0;
    bool ok = false;
    if (c0 < 0x80u) {
      seq_len = 1;
      ok = true;
    } else if (c0 >= 0xC2u && c0 <= 0xDFu && pos + 1 < wn) {
      const unsigned char c1 = static_cast<unsigned char>(work[pos + 1]);
      if ((c1 & 0xC0u) == 0x80u) {
        seq_len = 2;
        ok = true;
      }
    } else if (c0 >= 0xE0u && c0 <= 0xEFu && pos + 2 < wn) {
      const unsigned char c1 = static_cast<unsigned char>(work[pos + 1]);
      const unsigned char c2 = static_cast<unsigned char>(work[pos + 2]);
      if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u &&
          !(c0 == 0xE0u && c1 < 0xA0u) && !(c0 == 0xEDu && c1 >= 0xA0u)) {
        seq_len = 3;
        ok = true;
      }
    } else if (c0 >= 0xF0u && c0 <= 0xF4u && pos + 3 < wn) {
      const unsigned char c1 = static_cast<unsigned char>(work[pos + 1]);
      const unsigned char c2 = static_cast<unsigned char>(work[pos + 2]);
      const unsigned char c3 = static_cast<unsigned char>(work[pos + 3]);
      if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u &&
          !(c0 == 0xF0u && c1 < 0x90u) && !(c0 == 0xF4u && c1 >= 0x90u)) {
        seq_len = 4;
        ok = true;
      }
    }
    if (ok) {
      if (dirty) clean.append(work.data() + pos, seq_len);
      pos += seq_len;
    } else {
      if (!dirty) {
        dirty = true;
        clean.reserve(wn + 8);
        clean.append(work.data(), pos);
      }
      clean.append("\xEF\xBF\xBD", 3);
      ++pos;
    }
  }
  return dirty ? clean : work;
}

std::string Utf8StreamBuffer::finish() {
  if (pending_.empty()) return {};
  pending_.clear();
  return std::string("\xEF\xBF\xBD", 3);
}

// ============================================================================
// StreamTagParser
// ============================================================================

StreamTagParser::StreamTagParser(bool initial_in_think,
                                 std::string tool_id_prefix,
                                 bool parse_tool_calls)
    : state_(initial_in_think ? State::InThink : State::Normal),
      parse_tool_calls_(parse_tool_calls),
      tool_id_prefix_(std::move(tool_id_prefix)) {}

void StreamTagParser::reset_tool_scan_state() noexcept {
  tool_mode_decided_ = false;
  tool_is_json_ = false;
  tool_is_dsml_ = false;
  tool_json_in_string_ = false;
  tool_json_escape_ = false;
  tool_json_depth_ = 0;
  tool_scan_pos_ = 0;
  tool_open_tag_ = {};
  tool_close_tag_ = {};
}

void StreamTagParser::reset(bool initial_in_think) {
  state_ = initial_in_think ? State::InThink : State::Normal;
  just_closed_block_ = false;
  reset_tool_scan_state();
  carry_.clear();
  pending_ws_.clear();
  tool_buf_.clear();
  tool_seq_ = 0;
}

std::string StreamTagParser::next_tool_id() {
  ++tool_seq_;
  return tool_id_prefix_ + std::to_string(tool_seq_);
}

void StreamTagParser::emit_text(std::vector<StreamEvent>& out, std::string_view text) {
  if (text.empty()) return;
  if (!out.empty() && out.back().type == StreamEventType::TextDelta) {
    out.back().text.append(text);
    return;
  }
  StreamEvent ev;
  ev.type = StreamEventType::TextDelta;
  ev.text.assign(text);
  out.push_back(std::move(ev));
}

void StreamTagParser::emit_thinking(std::vector<StreamEvent>& out, std::string_view text) {
  if (text.empty()) return;
  if (!out.empty() && out.back().type == StreamEventType::ThinkingDelta) {
    out.back().text.append(text);
    return;
  }
  StreamEvent ev;
  ev.type = StreamEventType::ThinkingDelta;
  ev.text.assign(text);
  out.push_back(std::move(ev));
}

void StreamTagParser::flush_pending_ws(std::vector<StreamEvent>& out) {
  if (!pending_ws_.empty()) {
    emit_text(out, pending_ws_);
    pending_ws_.clear();
  }
  just_closed_block_ = false;
}

void StreamTagParser::handle_completed_tool_call(std::vector<StreamEvent>& out,
                                                 std::string_view body) {
  std::string name;
  std::string args_json;
  if (try_parse_tool_call_body(body, name, args_json)) {
    // Discard inter-block whitespace since this was a valid tool call.
    pending_ws_.clear();
    just_closed_block_ = true;
    StreamEvent ev;
    ev.type = StreamEventType::ToolCall;
    ev.id = next_tool_id();
    ev.name = std::move(name);
    ev.arguments_json = std::move(args_json);
    out.push_back(std::move(ev));
    return;
  }

  // Malformed tool_call payload: fall back cleanly to TextDelta without losing text.
  flush_pending_ws(out);
  std::string fallback;
  fallback.reserve(kToolOpen.size() + body.size() + kToolClose.size());
  fallback.append(kToolOpen);
  fallback.append(body);
  fallback.append(kToolClose);
  emit_text(out, fallback);
}

void StreamTagParser::handle_completed_dsml_calls(std::vector<StreamEvent>& out,
                                                  std::string_view open_tag,
                                                  std::string_view close_tag,
                                                  std::string_view body) {
  std::vector<std::pair<std::string, std::string>> calls;
  if (parse_dsml_tool_calls(body, calls)) {
    pending_ws_.clear();
    just_closed_block_ = true;
    for (auto& kv : calls) {
      StreamEvent ev;
      ev.type = StreamEventType::ToolCall;
      ev.id = next_tool_id();
      ev.name = std::move(kv.first);
      ev.arguments_json = std::move(kv.second);
      out.push_back(std::move(ev));
    }
    return;
  }

  flush_pending_ws(out);
  std::string fallback;
  fallback.reserve(open_tag.size() + body.size() + close_tag.size());
  fallback.append(open_tag);
  fallback.append(body);
  fallback.append(close_tag);
  emit_text(out, fallback);
}

std::vector<StreamEvent> StreamTagParser::feed(std::string_view chunk) {
  std::vector<StreamEvent> out;
  if (chunk.empty()) return out;

  std::string work;
  if (!carry_.empty()) {
    work.reserve(carry_.size() + chunk.size());
    work.append(carry_);
    work.append(chunk);
    carry_.clear();
  } else {
    work.assign(chunk);
  }

  size_t pos = 0;
  while (pos < work.size()) {
    if (state_ == State::Normal) {
      const size_t lt = work.find('<', pos);
      const size_t text_end = (lt == std::string::npos) ? work.size() : lt;

      if (text_end > pos) {
        std::string_view seg(work.data() + pos, text_end - pos);
        if (just_closed_block_) {
          size_t ws_end = 0;
          while (ws_end < seg.size() && is_ascii_ws(seg[ws_end])) ++ws_end;
          if (ws_end == seg.size()) {
            pending_ws_.append(seg);
            if (pending_ws_.size() > kMaxPendingWsBytes) {
              flush_pending_ws(out);
            }
          } else {
            pending_ws_.append(seg.substr(0, ws_end));
            flush_pending_ws(out);
            emit_text(out, seg.substr(ws_end));
          }
        } else {
          emit_text(out, seg);
        }
        pos = text_end;
      }

      if (pos >= work.size()) break;

      // work[pos] == '<'
      const std::string_view rem(work.data() + pos, work.size() - pos);
      if (rem.size() >= kThinkOpen.size() &&
          rem.substr(0, kThinkOpen.size()) == kThinkOpen) {
        pending_ws_.clear();
        just_closed_block_ = false;
        state_ = State::InThink;
        pos += kThinkOpen.size();
        continue;
      }
      if (parse_tool_calls_ && rem.size() >= kToolOpen.size() &&
          rem.substr(0, kToolOpen.size()) == kToolOpen) {
        // Keep pending_ws_ intact until tool_call succeeds (or flush on fallback).
        just_closed_block_ = false;
        state_ = State::InToolCall;
        tool_buf_.clear();
        reset_tool_scan_state();
        tool_open_tag_ = kToolOpen;
        tool_close_tag_ = kToolClose;
        pos += kToolOpen.size();
        continue;
      }
      if (parse_tool_calls_) {
        bool matched_dsml = false;
        for (const auto& dt : kDsmlBlockTags) {
          if (rem.size() >= dt.open.size() && rem.substr(0, dt.open.size()) == dt.open) {
            just_closed_block_ = false;
            state_ = State::InToolCall;
            tool_buf_.clear();
            reset_tool_scan_state();
            tool_is_dsml_ = true;
            tool_open_tag_ = dt.open;
            tool_close_tag_ = dt.close;
            pos += dt.open.size();
            matched_dsml = true;
            break;
          }
        }
        if (matched_dsml) continue;
      }
      bool partial_tag = is_proper_prefix(rem, kThinkOpen);
      if (!partial_tag && parse_tool_calls_) {
        partial_tag = is_proper_prefix(rem, kToolOpen);
        for (const auto& dt : kDsmlBlockTags) {
          if (partial_tag) break;
          if (is_proper_prefix(rem, dt.open)) partial_tag = true;
        }
      }
      if (partial_tag) {
        carry_.assign(rem);
        break;
      }

      // Not a tag or prefix of a tag: emit '<' as literal text.
      flush_pending_ws(out);
      emit_text(out, "<");
      ++pos;
    } else if (state_ == State::InThink) {
      const size_t lt = work.find('<', pos);
      const size_t text_end = (lt == std::string::npos) ? work.size() : lt;
      if (text_end > pos) {
        emit_thinking(out, std::string_view(work.data() + pos, text_end - pos));
        pos = text_end;
      }
      if (pos >= work.size()) break;

      const std::string_view rem(work.data() + pos, work.size() - pos);
      if (rem.size() >= kThinkClose.size() &&
          rem.substr(0, kThinkClose.size()) == kThinkClose) {
        state_ = State::Normal;
        just_closed_block_ = true;
        pos += kThinkClose.size();
        continue;
      }
      if (is_proper_prefix(rem, kThinkClose)) {
        carry_.assign(rem);
        break;
      }

      emit_thinking(out, "<");
      ++pos;
    } else {
      // State::InToolCall
      const size_t prev_len = tool_buf_.size();
      tool_buf_.append(work.data() + pos, work.size() - pos);
      pos = work.size();

      const std::string_view close_tag =
          tool_close_tag_.empty() ? kToolClose : tool_close_tag_;
      const std::string_view open_tag =
          tool_open_tag_.empty() ? kToolOpen : tool_open_tag_;

      size_t close_pos = std::string::npos;
      if (tool_is_dsml_) {
        const size_t search_from =
            prev_len >= (close_tag.size() - 1) ? (prev_len - (close_tag.size() - 1)) : 0;
        close_pos = tool_buf_.find(close_tag, search_from);
      } else {
        if (!tool_mode_decided_) {
          while (tool_scan_pos_ < tool_buf_.size() && is_ascii_ws(tool_buf_[tool_scan_pos_])) {
            ++tool_scan_pos_;
          }
          if (tool_scan_pos_ < tool_buf_.size()) {
            tool_mode_decided_ = true;
            tool_is_json_ = (tool_buf_[tool_scan_pos_] == '{');
          }
        }

        if (tool_mode_decided_ && tool_is_json_) {
          // Track JSON string/escape/brace state so a literal `</tool_call>`
          // inside a JSON string argument never closes the tool call early.
          while (tool_scan_pos_ < tool_buf_.size()) {
            if (tool_json_in_string_) {
              const char c = tool_buf_[tool_scan_pos_++];
              if (tool_json_escape_) {
                tool_json_escape_ = false;
              } else if (c == '\\') {
                tool_json_escape_ = true;
              } else if (c == '"') {
                tool_json_in_string_ = false;
              }
              continue;
            }
            const char c = tool_buf_[tool_scan_pos_];
            if (c == '<') {
              const std::string_view rem(tool_buf_.data() + tool_scan_pos_,
                                         tool_buf_.size() - tool_scan_pos_);
              if (rem.size() >= kToolClose.size() &&
                  rem.substr(0, kToolClose.size()) == kToolClose) {
                close_pos = tool_scan_pos_;
                break;
              }
              if (is_proper_prefix(rem, kToolClose)) {
                break;
              }
            } else if (c == '"') {
              tool_json_in_string_ = true;
            } else if (c == '{') {
              ++tool_json_depth_;
            } else if (c == '}') {
              if (tool_json_depth_ > 0) --tool_json_depth_;
            }
            ++tool_scan_pos_;
          }
        } else {
          const size_t search_from =
              prev_len >= (kToolClose.size() - 1) ? (prev_len - (kToolClose.size() - 1)) : 0;
          close_pos = tool_buf_.find(kToolClose, search_from);
        }
      }

      if (close_pos != std::string::npos) {
        const bool was_dsml = tool_is_dsml_;
        std::string body = tool_buf_.substr(0, close_pos);
        std::string tail = tool_buf_.substr(close_pos + close_tag.size());
        tool_buf_.clear();
        reset_tool_scan_state();
        state_ = State::Normal;
        if (was_dsml) {
          handle_completed_dsml_calls(out, open_tag, close_tag, body);
        } else {
          handle_completed_tool_call(out, body);
        }
        if (!tail.empty()) {
          work = std::move(tail);
          pos = 0;
        }
      } else if (tool_buf_.size() > kMaxToolBufferBytes) {
        // Safety valve against runaway unclosed tool block.
        flush_pending_ws(out);
        emit_text(out, open_tag);
        emit_text(out, tool_buf_);
        tool_buf_.clear();
        reset_tool_scan_state();
        state_ = State::Normal;
      }
    }
  }

  return out;
}

std::vector<StreamEvent> StreamTagParser::finish() {
  std::vector<StreamEvent> out;
  if (state_ == State::Normal) {
    if (!carry_.empty()) {
      flush_pending_ws(out);
      emit_text(out, carry_);
      carry_.clear();
    } else {
      pending_ws_.clear();
      just_closed_block_ = false;
    }
  } else if (state_ == State::InThink) {
    if (!carry_.empty()) {
      emit_thinking(out, carry_);
      carry_.clear();
    }
    state_ = State::Normal;
  } else if (state_ == State::InToolCall) {
    const bool was_dsml = tool_is_dsml_;
    const std::string_view open_tag =
        tool_open_tag_.empty() ? kToolOpen : tool_open_tag_;
    std::string body = std::move(tool_buf_);
    body.append(carry_);
    tool_buf_.clear();
    carry_.clear();
    reset_tool_scan_state();
    state_ = State::Normal;

    if (was_dsml) {
      std::vector<std::pair<std::string, std::string>> calls;
      if (parse_dsml_tool_calls(body, calls)) {
        pending_ws_.clear();
        just_closed_block_ = true;
        for (auto& kv : calls) {
          StreamEvent ev;
          ev.type = StreamEventType::ToolCall;
          ev.id = next_tool_id();
          ev.name = std::move(kv.first);
          ev.arguments_json = std::move(kv.second);
          out.push_back(std::move(ev));
        }
      } else {
        flush_pending_ws(out);
        std::string fallback;
        fallback.reserve(open_tag.size() + body.size());
        fallback.append(open_tag);
        fallback.append(body);
        emit_text(out, fallback);
      }
    } else {
      std::string name;
      std::string args_json;
      if (try_parse_tool_call_body(body, name, args_json)) {
        pending_ws_.clear();
        just_closed_block_ = true;
        StreamEvent ev;
        ev.type = StreamEventType::ToolCall;
        ev.id = next_tool_id();
        ev.name = std::move(name);
        ev.arguments_json = std::move(args_json);
        out.push_back(std::move(ev));
      } else {
        flush_pending_ws(out);
        std::string fallback;
        fallback.reserve(kToolOpen.size() + body.size());
        fallback.append(kToolOpen);
        fallback.append(body);
        emit_text(out, fallback);
      }
    }
  }
  return out;
}

// ============================================================================
// bf::anthropic
// ============================================================================

namespace anthropic {

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[c >> 4]);
          out.push_back(kHex[c & 0x0Fu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

bool decode_base64(std::string_view in, std::vector<uint8_t>& out) {
  static constexpr int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
  out.clear();
  out.reserve((in.size() * 3) / 4 + 4);
  uint32_t acc = 0;
  int bits = 0;
  bool saw_pad = false;
  for (unsigned char ch : in) {
    if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
    if (ch == '=') {
      saw_pad = true;
      continue;
    }
    if (saw_pad) return false;
    const int8_t v = kDec[ch];
    if (v < 0) return false;
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  return !out.empty();
}

SamplingWireHeader AnthropicRequest::to_sampling_header() const noexcept {
  SamplingWireHeader h{};
  if (has_temperature && std::isfinite(temperature) && temperature > 0.0f) {
    h.temperature = std::min(temperature, 10.0f);
  }
  if (has_top_p && std::isfinite(top_p) && top_p > 0.0f && top_p <= 1.0f) {
    h.top_p = top_p;
  }
  if (has_top_k && top_k > 0) {
    h.top_k = top_k;
  }
  return h;
}

bool parse_messages_request(std::string_view json_body,
                            AnthropicRequest& out,
                            std::string& err) {
  out = AnthropicRequest{};
  err.clear();

  JsonCursor c;
  c.s = json_body;
  c.err = &err;

  if (!c.consume('{')) return false;
  bool has_messages = false;

  if (!c.try_consume('}')) {
    while (true) {
      std::string key;
      if (!c.parse_string(key) || !c.consume(':')) return false;

      if (key == "model") {
        if (!c.parse_string(out.model)) return false;
      } else if (key == "max_tokens") {
        int64_t v = 0;
        if (!c.parse_i64(v)) return false;
        if (v <= 0) return c.fail("max_tokens must be positive");
        out.max_tokens = v;
        out.has_max_tokens = true;
      } else if (key == "stream") {
        if (!c.parse_bool(out.stream)) return false;
      } else if (key == "temperature") {
        if (c.peek() == 'n') {
          if (!c.skip_literal("null", 4)) return false;
        } else {
          double v = 0.0;
          if (!c.parse_double(v)) return false;
          out.temperature = static_cast<float>(v);
          out.has_temperature = true;
        }
      } else if (key == "top_p") {
        if (c.peek() == 'n') {
          if (!c.skip_literal("null", 4)) return false;
        } else {
          double v = 0.0;
          if (!c.parse_double(v)) return false;
          out.top_p = static_cast<float>(v);
          out.has_top_p = true;
        }
      } else if (key == "top_k") {
        if (c.peek() == 'n') {
          if (!c.skip_literal("null", 4)) return false;
        } else {
          int64_t v = 0;
          if (!c.parse_i64(v)) return false;
          if (v < 0) v = 0;
          if (v > INT32_MAX) v = INT32_MAX;
          out.top_k = static_cast<int32_t>(v);
          out.has_top_k = true;
        }
      } else if (key == "stop_sequences") {
        if (c.peek() == 'n') {
          if (!c.skip_literal("null", 4)) return false;
        } else {
          if (!parse_string_array(c, out.stop_sequences)) return false;
        }
      } else if (key == "system") {
        if (!parse_system_field(c, out.system)) return false;
      } else if (key == "messages") {
        if (!c.consume('[')) return false;
        has_messages = true;
        if (!c.try_consume(']')) {
          while (true) {
            Message msg;
            if (!parse_anthropic_message(c, msg, out.images)) return false;
            out.messages.push_back(std::move(msg));
            if (c.try_consume(',')) continue;
            if (!c.consume(']')) return false;
            break;
          }
        }
      } else if (key == "tools") {
        if (c.peek() == 'n') {
          if (!c.skip_literal("null", 4)) return false;
        } else {
          if (!parse_tools_array(c, out.tools)) return false;
        }
      } else if (key == "tool_choice") {
        if (!parse_tool_choice(c, out.tool_choice)) return false;
      } else if (key == "thinking") {
        if (!parse_thinking_config(c, out.thinking)) return false;
      } else {
        if (!c.skip_value()) return false;
      }

      if (c.try_consume(',')) continue;
      if (!c.consume('}')) return false;
      break;
    }
  }

  if (!c.at_end()) return c.fail("trailing data");
  if (!has_messages || out.messages.empty()) {
    err = "messages must be a non-empty array";
    return false;
  }
  return true;
}

std::string build_qwen4_prompt(const AnthropicRequest& req, bool* starts_in_think) {
  std::string sys = req.system;

  if (!req.tools.empty() && req.tool_choice.type != "none") {
    if (!sys.empty()) sys += "\n\n";
    sys +=
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n";
    for (const ToolDefinition& td : req.tools) {
      sys += "{\"type\": \"function\", \"function\": {\"name\": \"";
      sys += json_escape(td.name);
      sys += "\", \"description\": \"";
      sys += json_escape(td.description);
      sys += "\", \"parameters\": ";
      sys += td.input_schema_json.empty() ? "{}" : td.input_schema_json;
      sys += "}}\n";
    }
    sys +=
        "</tools>\n\n"
        "For each function call, return a json object with function name and "
        "arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        "</tool_call>";

    if (req.tool_choice.type == "any") {
      sys += "\n\nYou MUST call at least one of the provided tools.";
    } else if (req.tool_choice.type == "tool" && !req.tool_choice.name.empty()) {
      sys += "\n\nYou MUST call the tool named \"";
      sys += req.tool_choice.name;
      sys += "\".";
    }
  }

  std::string out;
  out.reserve(sys.size() + 256);

  if (!sys.empty()) {
    out += "<|im_start|>system\n";
    out += sys;
    out += "<|im_end|>\n";
  }

  for (const Message& m : req.messages) {
    out += "<|im_start|>";
    out += m.role;
    out += "\n";

    std::string body;
    if (m.role == "user") {
      for (const ContentBlock& blk : m.content) {
        if (blk.type == "text") {
          if (!body.empty() && !blk.text.empty()) body.push_back('\n');
          body += blk.text;
        } else if (blk.type == "image") {
          if (!blk.image_bytes.empty()) {
            if (!body.empty()) body.push_back('\n');
            body += kImageMarker;
          }
        } else if (blk.type == "tool_result") {
          if (!body.empty()) body.push_back('\n');
          body += "<tool_response>\n";
          if (blk.is_error) body += "[ERROR] ";
          body += blk.text;
          body += "\n</tool_response>";
        }
      }
    } else {
      // assistant turn
      for (const ContentBlock& blk : m.content) {
        if (blk.type == "thinking") {
          if (!blk.thinking.empty()) {
            body += "<think>\n";
            body += blk.thinking;
            body += "\n</think>\n";
          }
        } else if (blk.type == "text") {
          body += blk.text;
        } else if (blk.type == "tool_use") {
          if (!body.empty() && body.back() != '\n') body.push_back('\n');
          body += "<tool_call>\n{\"name\": \"";
          body += json_escape(blk.name);
          body += "\", \"arguments\": ";
          body += blk.input_json.empty() ? "{}" : blk.input_json;
          body += "}\n</tool_call>";
        }
      }
    }

    out += body;
    out += "<|im_end|>\n";
  }

  out += "<|im_start|>assistant\n";
  if (req.thinking.enabled) {
    out += "<think>\n";
    if (starts_in_think != nullptr) *starts_in_think = true;
  } else {
    out += "<think>\n\n</think>\n\n";
    if (starts_in_think != nullptr) *starts_in_think = false;
  }
  return out;
}

// ============================================================================
// AnthropicSseEncoder
// ============================================================================

AnthropicSseEncoder::AnthropicSseEncoder(std::string msg_id,
                                         std::string model,
                                         int input_tokens)
    : msg_id_(std::move(msg_id)),
      model_(std::move(model)),
      input_tokens_(input_tokens < 0 ? 0 : input_tokens) {}

std::string AnthropicSseEncoder::make_thinking_signature(int block_index) const {
  return "bf_sig_" + msg_id_ + "_" + std::to_string(block_index);
}

void AnthropicSseEncoder::append_start_if_needed(std::string& out) {
  if (started_) return;
  started_ = true;
  std::string data;
  data.reserve(160 + msg_id_.size() + model_.size());
  data += "{\"type\":\"message_start\",\"message\":{\"id\":\"";
  data += json_escape(msg_id_);
  data += "\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"";
  data += json_escape(model_);
  data += "\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":";
  data += std::to_string(input_tokens_);
  data += ",\"output_tokens\":0}}}";
  out += sse_frame("message_start", data);
}

void AnthropicSseEncoder::close_open_block(std::string& out) {
  if (open_block_ == OpenBlock::None) return;
  if (open_block_ == OpenBlock::Thinking) {
    std::string sig_data = "{\"type\":\"content_block_delta\",\"index\":";
    sig_data += std::to_string(current_index_);
    sig_data += ",\"delta\":{\"type\":\"signature_delta\",\"signature\":\"";
    sig_data += json_escape(make_thinking_signature(current_index_));
    sig_data += "\"}}";
    out += sse_frame("content_block_delta", sig_data);
  }
  std::string stop_data = "{\"type\":\"content_block_stop\",\"index\":";
  stop_data += std::to_string(current_index_);
  stop_data += "}";
  out += sse_frame("content_block_stop", stop_data);
  open_block_ = OpenBlock::None;
  current_index_ = -1;
}

std::string AnthropicSseEncoder::start() {
  std::string out;
  append_start_if_needed(out);
  return out;
}

std::string AnthropicSseEncoder::push_event(const StreamEvent& ev) {
  std::string out;
  if (finished_) return out;
  append_start_if_needed(out);

  switch (ev.type) {
    case StreamEventType::ThinkingDelta: {
      if (ev.text.empty()) return out;
      if (open_block_ != OpenBlock::Thinking) {
        close_open_block(out);
        current_index_ = next_index_++;
        open_block_ = OpenBlock::Thinking;
        std::string start_data = "{\"type\":\"content_block_start\",\"index\":";
        start_data += std::to_string(current_index_);
        start_data += ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}";
        out += sse_frame("content_block_start", start_data);
      }
      std::string delta_data = "{\"type\":\"content_block_delta\",\"index\":";
      delta_data += std::to_string(current_index_);
      delta_data += ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"";
      delta_data += json_escape(ev.text);
      delta_data += "\"}}";
      out += sse_frame("content_block_delta", delta_data);
      break;
    }

    case StreamEventType::TextDelta: {
      if (ev.text.empty()) return out;
      if (open_block_ != OpenBlock::Text) {
        close_open_block(out);
        current_index_ = next_index_++;
        open_block_ = OpenBlock::Text;
        std::string start_data = "{\"type\":\"content_block_start\",\"index\":";
        start_data += std::to_string(current_index_);
        start_data += ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}";
        out += sse_frame("content_block_start", start_data);
      }
      std::string delta_data = "{\"type\":\"content_block_delta\",\"index\":";
      delta_data += std::to_string(current_index_);
      delta_data += ",\"delta\":{\"type\":\"text_delta\",\"text\":\"";
      delta_data += json_escape(ev.text);
      delta_data += "\"}}";
      out += sse_frame("content_block_delta", delta_data);
      break;
    }

    case StreamEventType::ToolCall: {
      close_open_block(out);
      const int idx = next_index_++;
      has_tool_use_ = true;

      std::string start_data = "{\"type\":\"content_block_start\",\"index\":";
      start_data += std::to_string(idx);
      start_data += ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"";
      start_data += json_escape(ev.id);
      start_data += "\",\"name\":\"";
      start_data += json_escape(ev.name);
      start_data += "\",\"input\":{}}}";
      out += sse_frame("content_block_start", start_data);

      const std::string_view args = ev.arguments_json.empty() ? std::string_view("{}")
                                                              : std::string_view(ev.arguments_json);
      std::string delta_data = "{\"type\":\"content_block_delta\",\"index\":";
      delta_data += std::to_string(idx);
      delta_data += ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"";
      delta_data += json_escape(args);
      delta_data += "\"}}";
      out += sse_frame("content_block_delta", delta_data);

      std::string stop_data = "{\"type\":\"content_block_stop\",\"index\":";
      stop_data += std::to_string(idx);
      stop_data += "}";
      out += sse_frame("content_block_stop", stop_data);
      break;
    }

    case StreamEventType::ToolCallStart: {
      close_open_block(out);
      current_index_ = next_index_++;
      open_block_ = OpenBlock::ToolUse;
      has_tool_use_ = true;

      std::string start_data = "{\"type\":\"content_block_start\",\"index\":";
      start_data += std::to_string(current_index_);
      start_data += ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"";
      start_data += json_escape(ev.id);
      start_data += "\",\"name\":\"";
      start_data += json_escape(ev.name);
      start_data += "\",\"input\":{}}}";
      out += sse_frame("content_block_start", start_data);
      break;
    }

    case StreamEventType::ToolCallArgsDelta: {
      if (open_block_ != OpenBlock::ToolUse || ev.text.empty()) return out;
      std::string delta_data = "{\"type\":\"content_block_delta\",\"index\":";
      delta_data += std::to_string(current_index_);
      delta_data += ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"";
      delta_data += json_escape(ev.text);
      delta_data += "\"}}";
      out += sse_frame("content_block_delta", delta_data);
      break;
    }

    case StreamEventType::ToolCallEnd: {
      if (open_block_ == OpenBlock::ToolUse) {
        close_open_block(out);
      }
      break;
    }
  }

  return out;
}

std::string AnthropicSseEncoder::push_events(const std::vector<StreamEvent>& events) {
  std::string out;
  for (const StreamEvent& ev : events) {
    out += push_event(ev);
  }
  return out;
}

std::string AnthropicSseEncoder::finish(int output_tokens,
                                        std::string_view stop_reason_override,
                                        std::string_view stop_sequence) {
  std::string out;
  if (finished_) return out;
  append_start_if_needed(out);
  close_open_block(out);
  finished_ = true;

  const int clamped_out = output_tokens < 0 ? 0 : output_tokens;
  const std::string stop_reason = resolve_stop_reason(stop_reason_override, has_tool_use_);

  std::string delta_data = "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"";
  delta_data += json_escape(stop_reason);
  delta_data += "\",\"stop_sequence\":";
  if (stop_sequence.empty()) {
    delta_data += "null";
  } else {
    delta_data.push_back('"');
    delta_data += json_escape(stop_sequence);
    delta_data.push_back('"');
  }
  delta_data += "},\"usage\":{\"output_tokens\":";
  delta_data += std::to_string(clamped_out);
  delta_data += "}}";
  out += sse_frame("message_delta", delta_data);
  out += sse_frame("message_stop", "{\"type\":\"message_stop\"}");
  return out;
}

std::string AnthropicSseEncoder::ping() const {
  return sse_frame("ping", "{\"type\":\"ping\"}");
}

std::string AnthropicSseEncoder::error_event(std::string_view error_type,
                                             std::string_view message) const {
  return sse_frame("error", format_error_response(error_type, message));
}

// ============================================================================
// Non-streaming Responses, /count_tokens, /tokenize, OpenAI Tool Helpers
// ============================================================================

std::string format_messages_response(std::string_view msg_id,
                                     std::string_view model,
                                     const std::vector<StreamEvent>& events,
                                     int input_tokens,
                                     int output_tokens,
                                     std::string_view stop_reason_override,
                                     std::string_view stop_sequence) {
  struct MergedBlock {
    enum class Kind { Thinking, Text, ToolUse } kind = Kind::Text;
    std::string text;
    std::string id;
    std::string name;
    std::string input_json;
  };

  std::vector<MergedBlock> blocks;
  bool has_tool_use = false;
  bool open_inc_tool = false;

  for (const StreamEvent& ev : events) {
    switch (ev.type) {
      case StreamEventType::ThinkingDelta:
        if (ev.text.empty()) break;
        open_inc_tool = false;
        if (!blocks.empty() && blocks.back().kind == MergedBlock::Kind::Thinking) {
          blocks.back().text += ev.text;
        } else {
          blocks.push_back({MergedBlock::Kind::Thinking, ev.text, {}, {}, {}});
        }
        break;
      case StreamEventType::TextDelta:
        if (ev.text.empty()) break;
        open_inc_tool = false;
        if (!blocks.empty() && blocks.back().kind == MergedBlock::Kind::Text) {
          blocks.back().text += ev.text;
        } else {
          blocks.push_back({MergedBlock::Kind::Text, ev.text, {}, {}, {}});
        }
        break;
      case StreamEventType::ToolCall:
        open_inc_tool = false;
        has_tool_use = true;
        blocks.push_back({MergedBlock::Kind::ToolUse,
                          {},
                          ev.id,
                          ev.name,
                          ev.arguments_json.empty() ? "{}" : ev.arguments_json});
        break;
      case StreamEventType::ToolCallStart:
        open_inc_tool = true;
        has_tool_use = true;
        blocks.push_back({MergedBlock::Kind::ToolUse, {}, ev.id, ev.name, {}});
        break;
      case StreamEventType::ToolCallArgsDelta:
        if (open_inc_tool && !blocks.empty() &&
            blocks.back().kind == MergedBlock::Kind::ToolUse) {
          blocks.back().input_json += ev.text;
        }
        break;
      case StreamEventType::ToolCallEnd:
        open_inc_tool = false;
        break;
    }
  }

  const int in_tok = input_tokens < 0 ? 0 : input_tokens;
  const int out_tok = output_tokens < 0 ? 0 : output_tokens;
  const std::string stop_reason = resolve_stop_reason(stop_reason_override, has_tool_use);

  std::string out;
  out.reserve(256);
  out += "{\"id\":\"";
  out += json_escape(msg_id);
  out += "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"";
  out += json_escape(model);
  out += "\",\"content\":[";

  for (size_t i = 0; i < blocks.size(); ++i) {
    if (i != 0) out.push_back(',');
    const MergedBlock& b = blocks[i];
    if (b.kind == MergedBlock::Kind::Thinking) {
      out += "{\"type\":\"thinking\",\"thinking\":\"";
      out += json_escape(b.text);
      out += "\",\"signature\":\"bf_sig_";
      out += json_escape(msg_id);
      out.push_back('_');
      out += std::to_string(i);
      out += "\"}";
    } else if (b.kind == MergedBlock::Kind::Text) {
      out += "{\"type\":\"text\",\"text\":\"";
      out += json_escape(b.text);
      out += "\"}";
    } else {
      const std::string_view input =
          (!b.input_json.empty() && is_valid_json_object(b.input_json))
              ? std::string_view(b.input_json)
              : std::string_view("{}");
      out += "{\"type\":\"tool_use\",\"id\":\"";
      out += json_escape(b.id);
      out += "\",\"name\":\"";
      out += json_escape(b.name);
      out += "\",\"input\":";
      out += input;
      out.push_back('}');
    }
  }

  out += "],\"stop_reason\":\"";
  out += json_escape(stop_reason);
  out += "\",\"stop_sequence\":";
  if (stop_sequence.empty()) {
    out += "null";
  } else {
    out.push_back('"');
    out += json_escape(stop_sequence);
    out.push_back('"');
  }
  out += ",\"usage\":{\"input_tokens\":";
  out += std::to_string(in_tok);
  out += ",\"output_tokens\":";
  out += std::to_string(out_tok);
  out += "}}";
  return out;
}

std::string format_count_tokens_response(int input_tokens) {
  const int n = input_tokens < 0 ? 0 : input_tokens;
  return "{\"input_tokens\":" + std::to_string(n) + "}";
}

std::string format_error_response(std::string_view error_type,
                                  std::string_view message) {
  std::string out = "{\"type\":\"error\",\"error\":{\"type\":\"";
  out += json_escape(error_type.empty() ? std::string_view("invalid_request_error") : error_type);
  out += "\",\"message\":\"";
  out += json_escape(message);
  out += "\"}}";
  return out;
}

bool parse_tokenize_request(std::string_view json_body,
                            std::string& text_out,
                            std::string& err) {
  text_out.clear();
  err.clear();
  JsonCursor c;
  c.s = json_body;
  c.err = &err;
  if (!c.consume('{')) return false;
  bool found = false;
  if (!c.try_consume('}')) {
    while (true) {
      std::string key;
      if (!c.parse_string(key) || !c.consume(':')) return false;
      if (key == "content" || key == "text" || key == "prompt") {
        if (!c.parse_string(text_out)) return false;
        found = true;
      } else {
        if (!c.skip_value()) return false;
      }
      if (c.try_consume(',')) continue;
      if (!c.consume('}')) return false;
      break;
    }
  }
  if (!c.at_end()) return c.fail("trailing data");
  if (!found) {
    err = "missing content/text/prompt field";
    return false;
  }
  return true;
}

std::string format_tokenize_response(const std::vector<int32_t>& tokens) {
  std::string out;
  out.reserve(32 + tokens.size() * 7);
  out += "{\"tokens\":[";
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (i != 0) out.push_back(',');
    out += std::to_string(tokens[i]);
  }
  out += "],\"count\":";
  out += std::to_string(tokens.size());
  out.push_back('}');
  return out;
}

int estimate_token_count(std::string_view text) noexcept {
  if (text.empty()) return 0;
  const size_t est = (text.size() + 3u) / 4u;
  if (est > static_cast<size_t>(INT_MAX)) return INT_MAX;
  return static_cast<int>(est);
}

std::string format_openai_tool_call_delta(int tool_index,
                                          std::string_view id,
                                          std::string_view name,
                                          std::string_view arguments_json) {
  std::string out;
  out.reserve(96 + id.size() + name.size() + arguments_json.size());
  out += "{\"tool_calls\":[{\"index\":";
  out += std::to_string(tool_index < 0 ? 0 : tool_index);
  if (!id.empty()) {
    out += ",\"id\":\"";
    out += json_escape(id);
    out += "\",\"type\":\"function\"";
  }
  out += ",\"function\":{";
  bool need_comma = false;
  if (!name.empty()) {
    out += "\"name\":\"";
    out += json_escape(name);
    out.push_back('"');
    need_comma = true;
  }
  if (need_comma) out.push_back(',');
  out += "\"arguments\":\"";
  out += json_escape(arguments_json);
  out += "\"}}]}";
  return out;
}

std::string format_openai_tool_calls_array(const std::vector<StreamEvent>& events) {
  std::string out = "[";
  bool first = true;
  for (const StreamEvent& ev : events) {
    if (ev.type != StreamEventType::ToolCall) continue;
    if (!first) out.push_back(',');
    first = false;
    const std::string_view args =
        ev.arguments_json.empty() ? std::string_view("{}") : std::string_view(ev.arguments_json);
    out += "{\"id\":\"";
    out += json_escape(ev.id);
    out += "\",\"type\":\"function\",\"function\":{\"name\":\"";
    out += json_escape(ev.name);
    out += "\",\"arguments\":\"";
    out += json_escape(args);
    out += "\"}}";
  }
  out.push_back(']');
  return out;
}

}  // namespace anthropic
}  // namespace bf
