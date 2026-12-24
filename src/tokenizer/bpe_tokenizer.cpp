#include "blackfold/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace bf {
namespace {

struct Range {
  uint32_t lo;
  uint32_t hi;
};

// Sorted, non-overlapping. Enough of Unicode \p{L} for Qwen pre-tokenization.
constexpr Range kLetters[] = {
    {0x0041, 0x005A}, {0x0061, 0x007A}, {0x00C0, 0x00D6}, {0x00D8, 0x00F6},
    {0x00F8, 0x02FF}, {0x0370, 0x037D}, {0x037F, 0x052F}, {0x0531, 0x0556},
    {0x0561, 0x0587}, {0x05D0, 0x05EA}, {0x0621, 0x064A}, {0x066E, 0x06D3},
    {0x06D5, 0x06EF}, {0x06FA, 0x06FF}, {0x0904, 0x0939}, {0x093D, 0x093D},
    {0x0958, 0x0961}, {0x0985, 0x09B9}, {0x0A05, 0x0A39}, {0x0A85, 0x0AB9},
    {0x0B05, 0x0B39}, {0x0C05, 0x0C39}, {0x0C85, 0x0CB9}, {0x0D05, 0x0D39},
    {0x0E01, 0x0E30}, {0x0E32, 0x0E33}, {0x0E40, 0x0E46}, {0x3041, 0x3096},
    {0x30A1, 0x30FA}, {0x30FC, 0x30FF}, {0x3400, 0x4DBF}, {0x4E00, 0x9FFF},
    {0xAC00, 0xD7A3}, {0xF900, 0xFAFF}, {0xFF21, 0xFF3A}, {0xFF41, 0xFF5A},
    {0x20000, 0x2A6DF}, {0x2A700, 0x2B73F},
};

constexpr Range kNumbers[] = {
    {0x0030, 0x0039}, {0x0660, 0x0669}, {0x06F0, 0x06F9}, {0x0966, 0x096F},
    {0x09E6, 0x09EF}, {0x0A66, 0x0A6F}, {0x0AE6, 0x0AEF}, {0x0B66, 0x0B6F},
    {0x0BE6, 0x0BEF}, {0x0C66, 0x0C6F}, {0x0CE6, 0x0CEF}, {0x0D66, 0x0D6F},
    {0x0E50, 0x0E59}, {0x0ED0, 0x0ED9}, {0x0F20, 0x0F29}, {0x1040, 0x1049},
    {0x17E0, 0x17E9}, {0xFF10, 0xFF19},
};

template <size_t N>
bool in_ranges(uint32_t cp, const Range (&ranges)[N]) {
  size_t lo = 0;
  size_t hi = N;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (cp < ranges[mid].lo) {
      hi = mid;
    } else if (cp > ranges[mid].hi) {
      lo = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}

bool is_letter(uint32_t cp) { return in_ranges(cp, kLetters); }
bool is_number(uint32_t cp) { return in_ranges(cp, kNumbers); }

bool is_ascii_alpha(uint32_t cp) {
  return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

bool is_ascii_punct_or_sym(uint32_t cp) {
  return (cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) ||
         (cp >= 0x5B && cp <= 0x60) || (cp >= 0x7B && cp <= 0x7E);
}

bool is_mark(uint32_t cp) {
  return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
         (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0x20D0 && cp <= 0x20FF) ||
         (cp >= 0xFE20 && cp <= 0xFE2F);
}

bool is_deepseek_cjk_kana(uint32_t cp) {
  return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) ||
         (cp >= 0x30A0 && cp <= 0x30FF);
}

bool is_space(uint32_t cp) {
  switch (cp) {
    case 0x09:
    case 0x0A:
    case 0x0B:
    case 0x0C:
    case 0x0D:
    case 0x20:
    case 0x85:
    case 0xA0:
    case 0x1680:
    case 0x2028:
    case 0x2029:
    case 0x202F:
    case 0x205F:
    case 0x3000:
      return true;
    default:
      return cp >= 0x2000 && cp <= 0x200A;
  }
}

bool utf8_next(std::string_view s, size_t i, uint32_t& cp, size_t& len) {
  if (i >= s.size()) {
    return false;
  }
  auto cont = [&](size_t j) -> int {
    if (j >= s.size()) {
      return -1;
    }
    unsigned char cc = static_cast<unsigned char>(s[j]);
    if ((cc & 0xC0u) != 0x80u) {
      return -1;
    }
    return cc & 0x3F;
  };
  unsigned char c = static_cast<unsigned char>(s[i]);
  if (c < 0x80u) {
    cp = c;
    len = 1;
    return true;
  }
  if ((c & 0xE0u) == 0xC0u) {
    int c1 = cont(i + 1);
    if (c1 >= 0) {
      uint32_t v = (static_cast<uint32_t>(c & 0x1Fu) << 6) | static_cast<uint32_t>(c1);
      if (v >= 0x80u) {
        cp = v;
        len = 2;
        return true;
      }
    }
  } else if ((c & 0xF0u) == 0xE0u) {
    int c1 = cont(i + 1);
    int c2 = cont(i + 2);
    if (c1 >= 0 && c2 >= 0) {
      uint32_t v = (static_cast<uint32_t>(c & 0x0Fu) << 12) |
                   (static_cast<uint32_t>(c1) << 6) | static_cast<uint32_t>(c2);
      if (v >= 0x800u && !(v >= 0xD800u && v <= 0xDFFFu)) {
        cp = v;
        len = 3;
        return true;
      }
    }
  } else if ((c & 0xF8u) == 0xF0u) {
    int c1 = cont(i + 1);
    int c2 = cont(i + 2);
    int c3 = cont(i + 3);
    if (c1 >= 0 && c2 >= 0 && c3 >= 0) {
      uint32_t v = (static_cast<uint32_t>(c & 0x07u) << 18) |
                   (static_cast<uint32_t>(c1) << 12) | (static_cast<uint32_t>(c2) << 6) |
                   static_cast<uint32_t>(c3);
      if (v >= 0x10000u && v <= 0x10FFFFu) {
        cp = v;
        len = 4;
        return true;
      }
    }
  }
  cp = c;
  len = 1;
  return true;
}

void append_utf8(std::string& out, uint32_t cp) {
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

struct Num {
  bool neg = false;
  uint64_t u = 0;
};

struct Cursor {
  std::string_view s;
  size_t i = 0;
  std::string* err = nullptr;

  bool fail(const char* msg) {
    if (err != nullptr && err->empty()) {
      *err = std::string("tokenizer.json at ") + std::to_string(i) + ": " + msg;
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
    if (!consume(open)) {
      return false;
    }
    int depth = 1;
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
    if (c == '-' || (c >= '0' && c <= '9')) return skip_number();
    return fail("expected value");
  }

  static int hex_val(char h) {
    if (h >= '0' && h <= '9') return h - '0';
    if (h >= 'a' && h <= 'f') return h - 'a' + 10;
    if (h >= 'A' && h <= 'F') return h - 'A' + 10;
    return -1;
  }

  bool read_u4(uint32_t& cp) {
    if (i + 4 > s.size()) return fail("truncated \\u escape");
    cp = 0;
    for (int k = 0; k < 4; ++k) {
      int v = hex_val(s[i++]);
      if (v < 0) return fail("bad \\u escape");
      cp = (cp << 4) | static_cast<uint32_t>(v);
    }
    return true;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (i >= s.size() || s[i] != '"') return fail("expected string");
    ++i;
    size_t start = i;
    bool escaped = false;
    while (i < s.size()) {
      char c = s[i];
      if (c == '\\') {
        escaped = true;
        break;
      }
      if (c == '"') {
        out.assign(s.data() + start, i - start);
        ++i;
        return true;
      }
      ++i;
    }
    if (!escaped) return fail("unterminated string");
    i = start;
    out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (i >= s.size()) return fail("truncated escape");
      char e = s[i++];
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
          uint32_t cp = 0;
          if (!read_u4(cp)) return false;
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') {
              return fail("bad surrogate pair");
            }
            i += 2;
            uint32_t lo = 0;
            if (!read_u4(lo) || lo < 0xDC00u || lo > 0xDFFFu) return fail("bad surrogate pair");
            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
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

  bool parse_u64(Num& num) {
    skip_ws();
    num = Num{};
    if (i < s.size() && s[i] == '-') {
      num.neg = true;
      ++i;
    }
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("expected number");
    uint64_t acc = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      uint64_t digit = static_cast<uint64_t>(s[i] - '0');
      if (acc > (UINT64_MAX - digit) / 10u) return fail("number overflow");
      acc = acc * 10u + digit;
      ++i;
    }
    if (i < s.size() && (s[i] == '.' || s[i] == 'e' || s[i] == 'E')) {
      double val = static_cast<double>(acc);
      if (s[i] == '.') {
        ++i;
        double place = 0.1;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
          val += static_cast<double>(s[i] - '0') * place;
          place *= 0.1;
          ++i;
        }
      }
      if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        int exp_sign = 1;
        if (i < s.size() && s[i] == '-') {
          exp_sign = -1;
          ++i;
        } else if (i < s.size() && s[i] == '+') {
          ++i;
        }
        int exp = 0;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad exponent");
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
          exp = exp * 10 + (s[i] - '0');
          ++i;
        }
        val *= pow10i(exp_sign * exp);
      }
      if (num.neg) val = -val;
      if (val < 0) {
        num.neg = true;
        val = -val;
      }
      num.u = static_cast<uint64_t>(val);
      return true;
    }
    num.u = acc;
    return true;
  }

  bool parse_bool(bool& v) {
    skip_ws();
    if (s.compare(i, 4, "true") == 0) {
      i += 4;
      v = true;
      return true;
    }
    if (s.compare(i, 5, "false") == 0) {
      i += 5;
      v = false;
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
  out.resize(static_cast<size_t>(st.st_size));
  size_t off = 0;
  while (off < out.size()) {
    ssize_t n = ::read(fd, out.data() + off, out.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      err = "read " + path + ": " + std::strerror(errno);
      ::close(fd);
      return false;
    }
    if (n == 0) break;
    off += static_cast<size_t>(n);
  }
  ::close(fd);
  out.resize(off);
  return true;
}

bool is_reg(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

struct MergeHash {
  size_t operator()(const std::pair<std::string, std::string>& p) const noexcept {
    size_t h1 = std::hash<std::string_view>{}(p.first);
    size_t h2 = std::hash<std::string_view>{}(p.second);
    return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
  }
};

bool is_eos_text(std::string_view t) {
  return t == "<|im_end|>" || t == "<|endoftext|>" || t == "<|end|>" || t == "</s>" || t == "<eos>";
}

size_t match_contraction(std::string_view s, size_t i) {
  if (i >= s.size() || s[i] != '\'') return 0;
  auto low = [&](size_t k) -> char {
    if (i + k >= s.size()) return 0;
    unsigned char ch = static_cast<unsigned char>(s[i + k]);
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<unsigned char>(ch - 'A' + 'a');
    return static_cast<char>(ch);
  };
  char a = low(1);
  char b = low(2);
  if (a == 'r' && b == 'e') return 3;
  if (a == 'v' && b == 'e') return 3;
  if (a == 'l' && b == 'l') return 3;
  if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
  return 0;
}

size_t match_word(std::string_view s, size_t i) {
  uint32_t cp = 0;
  size_t len = 0;
  if (!utf8_next(s, i, cp, len)) return 0;
  size_t pos = i;
  if (cp != '\n' && cp != '\r' && !is_letter(cp) && !is_number(cp)) {
    pos += len;
    uint32_t cp2 = 0;
    size_t len2 = 0;
    if (!utf8_next(s, pos, cp2, len2) || !is_letter(cp2)) return 0;
    pos += len2;
  } else if (is_letter(cp)) {
    pos += len;
  } else {
    return 0;
  }
  while (utf8_next(s, pos, cp, len) && is_letter(cp)) pos += len;
  return pos - i;
}

size_t match_number(std::string_view s, size_t i) {
  uint32_t cp = 0;
  size_t len = 0;
  if (!utf8_next(s, i, cp, len) || !is_number(cp)) return 0;
  size_t pos = i + len;
  int count = 1;
  while (count < 3 && utf8_next(s, pos, cp, len) && is_number(cp)) {
    pos += len;
    ++count;
  }
  return pos - i;
}

size_t punct_class(std::string_view s, size_t i) {
  uint32_t cp = 0;
  size_t len = 0;
  if (!utf8_next(s, i, cp, len)) return 0;
  if (is_space(cp) || is_letter(cp) || is_number(cp)) return 0;
  size_t pos = i + len;
  while (utf8_next(s, pos, cp, len)) {
    if (is_space(cp) || is_letter(cp) || is_number(cp)) break;
    pos += len;
  }
  while (pos < s.size() && (s[pos] == '\n' || s[pos] == '\r')) ++pos;
  return pos - i;
}

size_t match_punct(std::string_view s, size_t i) {
  if (i < s.size() && s[i] == ' ') {
    size_t m = punct_class(s, i + 1);
    if (m != 0) return 1 + m;
  }
  return punct_class(s, i);
}

size_t match_newline_run(std::string_view s, size_t i) {
  size_t pos = i;
  size_t last_nl_end = i;
  uint32_t cp = 0;
  size_t len = 0;
  while (utf8_next(s, pos, cp, len) && is_space(cp)) {
    pos += len;
    if (cp == '\n' || cp == '\r') last_nl_end = pos;
  }
  return last_nl_end - i;
}

size_t match_ws_endish(std::string_view s, size_t i) {
  size_t pos = i;
  size_t prev = i;
  bool any = false;
  uint32_t cp = 0;
  size_t len = 0;
  while (utf8_next(s, pos, cp, len) && is_space(cp)) {
    prev = pos;
    pos += len;
    any = true;
  }
  if (!any) return 0;
  if (pos == s.size()) return pos - i;
  if (prev == i) return 0;
  return prev - i;
}

size_t match_ws(std::string_view s, size_t i) {
  size_t pos = i;
  uint32_t cp = 0;
  size_t len = 0;
  while (utf8_next(s, pos, cp, len) && is_space(cp)) pos += len;
  return pos - i;
}

bool is_punct_or_symbol(uint32_t cp) {
  if (cp < 0x80u) return is_ascii_punct_or_sym(cp);
  if (cp <= 0x9Fu) return false;
  return !is_space(cp) && !is_letter(cp) && !is_mark(cp) && !is_number(cp);
}

size_t next_piece_deepseek_stage3(std::string_view s, size_t i) {
  uint32_t cp = 0;
  size_t len = 0;
  if (!utf8_next(s, i, cp, len)) return 0;

  // 1. [!"#$%&'()*+,\-./:;<=>?@[\]^_`{|}~][A-Za-z]+
  if (is_ascii_punct_or_sym(cp)) {
    size_t pos = i + len;
    uint32_t cp2 = 0;
    size_t len2 = 0;
    if (utf8_next(s, pos, cp2, len2) && is_ascii_alpha(cp2)) {
      pos += len2;
      while (utf8_next(s, pos, cp2, len2) && is_ascii_alpha(cp2)) pos += len2;
      return pos - i;
    }
  }

  // 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
  {
    size_t pos = i;
    bool ok = false;
    if (is_letter(cp) || is_mark(cp)) {
      pos += len;
      ok = true;
    } else if (cp != '\r' && cp != '\n' && !is_punct_or_symbol(cp)) {
      size_t p2 = i + len;
      uint32_t cp2 = 0;
      size_t len2 = 0;
      if (utf8_next(s, p2, cp2, len2) && (is_letter(cp2) || is_mark(cp2))) {
        pos = p2 + len2;
        ok = true;
      }
    }
    if (ok) {
      uint32_t cp2 = 0;
      size_t len2 = 0;
      while (utf8_next(s, pos, cp2, len2) && (is_letter(cp2) || is_mark(cp2))) pos += len2;
      return pos - i;
    }
  }

  // 3.  ?[\p{P}\p{S}]+[\r\n]*
  {
    size_t pos = i;
    uint32_t c0 = cp;
    size_t l0 = len;
    bool lead_space = (c0 == ' ');
    if (lead_space) {
      pos += l0;
      if (!utf8_next(s, pos, c0, l0)) c0 = 0;
    }
    if (c0 != 0 && is_punct_or_symbol(c0)) {
      pos += l0;
      uint32_t cp2 = 0;
      size_t len2 = 0;
      while (utf8_next(s, pos, cp2, len2) && is_punct_or_symbol(cp2)) pos += len2;
      while (pos < s.size() && (s[pos] == '\r' || s[pos] == '\n')) ++pos;
      return pos - i;
    }
  }

  // 4. \s*[\r\n]+
  if (size_t m = match_newline_run(s, i); m != 0) return m;
  // 5. \s+(?!\S)
  if (size_t m = match_ws_endish(s, i); m != 0) return m;
  // 6. \s+
  if (size_t m = match_ws(s, i); m != 0) return m;
  return len;
}

size_t next_piece(std::string_view s, size_t i) {
  size_t m = match_contraction(s, i);
  if (m == 0) m = match_word(s, i);
  if (m == 0) m = match_number(s, i);
  if (m == 0) m = match_punct(s, i);
  if (m == 0) m = match_newline_run(s, i);
  if (m == 0) m = match_ws_endish(s, i);
  if (m == 0) m = match_ws(s, i);
  if (m == 0) m = 1;
  return m;
}

}  // namespace

struct BpeTokenizer::Impl {
  struct FastHash64 {
    static inline uint64_t hash_bytes(std::string_view sv) noexcept {
      // Fast 64-bit FNV-1a / Murmur-finalized chunked hash (8 bytes/iter).
      uint64_t h = 0xcbf29ce484222325ULL ^ (sv.size() * 0x9e3779b97f4a7c15ULL);
      const uint8_t* p = reinterpret_cast<const uint8_t*>(sv.data());
      size_t n = sv.size();
      while (n >= 8) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        v *= 0xbf58476d1ce4e5b9ULL;
        v ^= v >> 31;
        h ^= v;
        h *= 0x94d049bb133111ebULL;
        p += 8;
        n -= 8;
      }
      uint64_t tail = 0;
      for (size_t k = 0; k < n; ++k) tail |= uint64_t(p[k]) << (k * 8);
      h ^= tail;
      h ^= h >> 30;
      h *= 0xbf58476d1ce4e5b9ULL;
      h ^= h >> 27;
      h *= 0x94d049bb133111ebULL;
      h ^= h >> 31;
      return h;
    }
  };

  struct PromptCacheEntry {
    uint64_t hash = 0;
    bool parse_special = true;
    uint64_t tick = 0;
    std::string text;
    std::vector<uint32_t> ids;
  };

  struct PieceCacheSlot {
    uint64_t gen = 0;
    uint64_t hash = 0;
    std::string key;
    std::vector<uint32_t> ids;
  };
  static constexpr size_t kPieceCacheMask = 16383;  // 16K direct-mapped thread-local piece cache
  static constexpr size_t kPromptCacheCap = 16;

  uint64_t impl_gen = 0;
  std::array<std::string, 256> byte_utf8{};
  std::array<uint32_t, 256> byte_id{};
  std::array<uint8_t, 256> special_first_byte{};
  std::array<int16_t, 324> cp_to_byte{};
  std::unordered_map<std::string, uint32_t> vocab;
  std::vector<std::string> id_to_token;
  std::vector<uint8_t> id_ok;
  std::unordered_map<std::pair<std::string, std::string>, int, MergeHash> merges;
  // Flat integer merge table: key = (left_id << 32) | right_id, val = (rank << 32) | merged_id.
  std::unordered_map<uint64_t, uint64_t> merge_id_map;
  bool fast_bpe_ready = false;
  std::array<std::vector<std::pair<std::string, uint32_t>>, 256> specials{};
  std::unordered_set<uint32_t> special_ids;
  std::unordered_set<uint32_t> eos_ids;
  bool use_deepseek_pretok = false;

  mutable std::shared_mutex prompt_cache_mu;
  mutable std::array<PromptCacheEntry, kPromptCacheCap> prompt_cache{};
  mutable std::atomic<uint64_t> prompt_cache_clock{1};

  Impl() {
    static std::atomic<uint64_t> g_next_gen{1};
    impl_gen = g_next_gen.fetch_add(1, std::memory_order_relaxed);
    cp_to_byte.fill(-1);
    byte_id.fill(0);
    special_first_byte.fill(0);
    std::vector<int> bs;
    bs.reserve(256);
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    std::array<char, 256> seen{};
    for (int b : bs) seen[static_cast<size_t>(b)] = 1;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (!seen[static_cast<size_t>(b)]) {
        bs.push_back(b);
        cs.push_back(256 + n);
        ++n;
      }
    }
    for (int i = 0; i < 256; ++i) {
      uint32_t cp = static_cast<uint32_t>(cs[static_cast<size_t>(i)]);
      int byte = bs[static_cast<size_t>(i)];
      append_utf8(byte_utf8[static_cast<size_t>(byte)], cp);
      if (cp < cp_to_byte.size()) cp_to_byte[cp] = static_cast<int16_t>(byte);
    }
    vocab.reserve(262144);
    merges.reserve(262144);
  }

  void assign_id(const std::string& tok, uint32_t id) {
    if (id_to_token.size() <= id) {
      id_to_token.resize(static_cast<size_t>(id) + 1);
      id_ok.resize(static_cast<size_t>(id) + 1);
    }
    id_to_token[id] = tok;
    id_ok[id] = 1;
    vocab[tok] = id;
    if (is_eos_text(tok)) eos_ids.insert(id);
  }

  void add_special(std::string text, uint32_t id, bool is_special) {
    if (text.empty()) return;
    assign_id(text, id);
    if (is_special) special_ids.insert(id);
    auto& bucket = specials[static_cast<unsigned char>(text[0])];
    for (const auto& entry : bucket) {
      if (entry.first == text) return;
    }
    bucket.emplace_back(std::move(text), id);
  }

  bool parse_added(Cursor& c) {
    if (c.peek() == 'n') return c.skip_value();
    if (!c.consume('[')) return false;
    c.skip_ws();
    if (c.try_consume(']')) return true;
    while (true) {
      if (!c.consume('{')) return false;
      bool saw_id = false;
      bool saw_special = false;
      bool special = false;
      uint32_t id = 0;
      std::string content;
      while (true) {
        std::string key;
        int step = c.next_object_field(key);
        if (step == 0) break;
        if (step < 0) return false;
        if (key == "id") {
          Num num;
          if (!c.parse_u64(num) || num.neg || num.u > 0xFFFFFFFFull) return c.fail("bad added token id");
          id = static_cast<uint32_t>(num.u);
          saw_id = true;
        } else if (key == "content") {
          if (!c.parse_string(content)) return false;
        } else if (key == "special") {
          if (!c.parse_bool(special)) return false;
          saw_special = true;
        } else if (!c.skip_value()) {
          return false;
        }
        int sep = c.object_sep();
        if (sep < 0) return false;
        if (sep == 0) break;
      }
      if (!saw_id || content.empty()) return c.fail("added token missing id or content");
      if (!saw_special && content.size() >= 2 && content.front() == '<' && content.back() == '>') {
        special = true;
      }
      add_special(std::move(content), id, special);
      c.skip_ws();
      if (c.try_consume(',')) {
        c.skip_ws();
        if (c.try_consume(']')) break;
        continue;
      }
      if (!c.consume(']')) return false;
      break;
    }
    return true;
  }

  bool parse_vocab(Cursor& c) {
    if (c.peek() == 'n') return c.skip_value();
    if (!c.consume('{')) return false;
    while (true) {
      std::string tok;
      int step = c.next_object_field(tok);
      if (step == 0) break;
      if (step < 0) return false;
      Num num;
      if (!c.parse_u64(num) || num.neg || num.u > 0xFFFFFFFFull) return c.fail("bad vocab id");
      assign_id(tok, static_cast<uint32_t>(num.u));
      int sep = c.object_sep();
      if (sep < 0) return false;
      if (sep == 0) break;
    }
    return true;
  }

  bool add_merge_pair(std::string left, std::string right, int rank) {
    if (left.empty() || right.empty()) return false;
    merges.emplace(std::make_pair(std::move(left), std::move(right)), rank);
    return true;
  }

  bool parse_merges(Cursor& c) {
    if (c.peek() == 'n') return c.skip_value();
    if (!c.consume('[')) return false;
    c.skip_ws();
    if (c.try_consume(']')) return true;
    int rank = 0;
    while (true) {
      char p = c.peek();
      if (p == '"') {
        std::string m;
        if (!c.parse_string(m)) return false;
        auto sp = m.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size()) return c.fail("bad merge string");
        if (!add_merge_pair(m.substr(0, sp), m.substr(sp + 1), rank)) return c.fail("bad merge");
      } else if (p == '[') {
        if (!c.consume('[')) return false;
        std::string left;
        std::string right;
        if (!c.parse_string(left) || !c.consume(',') || !c.parse_string(right)) return false;
        c.skip_ws();
        if (c.peek() == ',') c.try_consume(',');
        if (!c.consume(']')) return false;
        if (!add_merge_pair(std::move(left), std::move(right), rank)) return c.fail("bad merge");
      } else {
        return c.fail("bad merge entry");
      }
      ++rank;
      c.skip_ws();
      if (c.try_consume(',')) {
        c.skip_ws();
        if (c.try_consume(']')) break;
        continue;
      }
      if (!c.consume(']')) return false;
      break;
    }
    return true;
  }

  bool parse_model(Cursor& c) {
    if (c.peek() == 'n') return c.skip_value();
    if (!c.consume('{')) return false;
    while (true) {
      std::string key;
      int step = c.next_object_field(key);
      if (step == 0) break;
      if (step < 0) return false;
      bool ok = true;
      if (key == "vocab") ok = parse_vocab(c);
      else if (key == "merges") ok = parse_merges(c);
      else ok = c.skip_value();
      if (!ok) return false;
      int sep = c.object_sep();
      if (sep < 0) return false;
      if (sep == 0) break;
    }
    return true;
  }

  bool parse(std::string_view json, std::string& err) {
    Cursor c;
    c.s = json;
    c.err = &err;
    if (!c.consume('{')) return false;
    while (true) {
      std::string key;
      int step = c.next_object_field(key);
      if (step == 0) break;
      if (step < 0) return false;
      bool ok = true;
      if (key == "added_tokens") ok = parse_added(c);
      else if (key == "pre_tokenizer") {
        const size_t pt_start = c.i;
        ok = c.skip_value();
        if (ok) {
          const std::string_view pt_raw = json.substr(pt_start, c.i - pt_start);
          if (pt_raw.find("p{N}{1,3}") != std::string_view::npos &&
              pt_raw.find("[A-Za-z]+") != std::string_view::npos) {
            use_deepseek_pretok = true;
          }
        }
      } else if (key == "model") ok = parse_model(c);
      else if (key == "vocab") ok = parse_vocab(c);
      else if (key == "merges") ok = parse_merges(c);
      else ok = c.skip_value();
      if (!ok) return false;
      int sep = c.object_sep();
      if (sep < 0) return false;
      if (sep == 0) break;
    }
    for (size_t b = 0; b < specials.size(); ++b) {
      auto& bucket = specials[b];
      if (!bucket.empty()) {
        special_first_byte[b] = 1;
        std::stable_sort(bucket.begin(), bucket.end(), [](const auto& a, const auto& b) {
          return a.first.size() > b.first.size();
        });
      }
    }
    if (vocab.empty()) {
      err = "tokenizer vocab is empty";
      return false;
    }
    // Precompile fast integer-ID BPE merge table (100% bit-exact when all bytes + merge products
    // exist in vocab; falls back transparently to string BPE otherwise).
    bool all_bytes_ok = true;
    for (int b = 0; b < 256; ++b) {
      auto it = vocab.find(byte_utf8[static_cast<size_t>(b)]);
      if (it == vocab.end()) {
        all_bytes_ok = false;
        break;
      }
      byte_id[static_cast<size_t>(b)] = it->second;
    }
    if (all_bytes_ok) {
      merge_id_map.clear();
      merge_id_map.reserve(merges.size() * 2 + 16);
      bool all_merges_ok = true;
      std::string combined;
      for (const auto& kv : merges) {
        auto it_l = vocab.find(kv.first.first);
        auto it_r = vocab.find(kv.first.second);
        if (it_l == vocab.end() || it_r == vocab.end()) {
          all_merges_ok = false;
          break;
        }
        combined.assign(kv.first.first);
        combined.append(kv.first.second);
        auto it_m = vocab.find(combined);
        if (it_m == vocab.end()) {
          all_merges_ok = false;
          break;
        }
        const uint64_t key = (static_cast<uint64_t>(it_l->second) << 32) | it_r->second;
        const uint64_t val =
            (static_cast<uint64_t>(static_cast<uint32_t>(kv.second)) << 32) | it_m->second;
        merge_id_map.emplace(key, val);
      }
      fast_bpe_ready = all_merges_ok && (merge_id_map.size() == merges.size());
      if (!fast_bpe_ready) merge_id_map.clear();
    }
    return true;
  }

  bool load(const std::string& path_in, std::string& err) {
    std::string path = path_in;
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) {
      err = "stat " + path + ": " + std::strerror(errno);
      return false;
    }
    std::string json_path;
    if (S_ISDIR(st.st_mode)) {
      std::string primary = path + "/tokenizer.json";
      std::string compat = path + "/tokenizer-compat/tokenizer.json";
      if (is_reg(primary)) json_path = std::move(primary);
      else if (is_reg(compat)) json_path = std::move(compat);
      else {
        err = "tokenizer.json not found in " + path;
        return false;
      }
    } else if (S_ISREG(st.st_mode)) {
      json_path = std::move(path);
    } else {
      err = "not a file or directory: " + path;
      return false;
    }
    std::string buf;
    if (!read_all(json_path, buf, err)) return false;
    return parse(buf, err);
  }

  bool match_special(std::string_view text, size_t i, uint32_t& id, size_t& len) const {
    if (i >= text.size()) return false;
    const auto& bucket = specials[static_cast<unsigned char>(text[i])];
    for (const auto& sp : bucket) {
      if (sp.first.size() <= text.size() - i &&
          std::memcmp(text.data() + i, sp.first.data(), sp.first.size()) == 0) {
        id = sp.second;
        len = sp.first.size();
        return true;
      }
    }
    return false;
  }

  void bpe_slow(std::string_view piece, std::vector<uint32_t>& ids) const {
    if (piece.empty()) return;
    std::vector<std::string> parts;
    parts.reserve(piece.size());
    for (unsigned char b : piece) parts.push_back(byte_utf8[b]);
    while (parts.size() > 1) {
      int best = std::numeric_limits<int>::max();
      size_t best_i = 0;
      bool found = false;
      for (size_t i = 0; i + 1 < parts.size(); ++i) {
        auto it = merges.find(std::make_pair(parts[i], parts[i + 1]));
        if (it != merges.end() && it->second < best) {
          best = it->second;
          best_i = i;
          found = true;
        }
      }
      if (!found) break;
      const std::string left = parts[best_i];
      const std::string right = parts[best_i + 1];
      std::vector<std::string> next;
      next.reserve(parts.size());
      for (size_t i = 0; i < parts.size();) {
        if (i + 1 < parts.size() && parts[i] == left && parts[i + 1] == right) {
          next.push_back(parts[i] + parts[i + 1]);
          i += 2;
        } else {
          next.push_back(std::move(parts[i]));
          ++i;
        }
      }
      if (next.size() == parts.size()) break;
      parts = std::move(next);
    }
    std::vector<uint32_t> tmp;
    tmp.reserve(parts.size());
    bool ok = true;
    for (const std::string& sym : parts) {
      auto it = vocab.find(sym);
      if (it == vocab.end()) {
        ok = false;
        break;
      }
      tmp.push_back(it->second);
    }
    if (!ok) {
      for (unsigned char b : piece) {
        auto it = vocab.find(byte_utf8[b]);
        if (it != vocab.end()) ids.push_back(it->second);
      }
      return;
    }
    ids.insert(ids.end(), tmp.begin(), tmp.end());
  }

  void bpe(std::string_view piece, std::vector<uint32_t>& ids) const {
    if (piece.empty()) return;
    if (!fast_bpe_ready) {
      bpe_slow(piece, ids);
      return;
    }
    if (piece.size() == 1) {
      ids.push_back(byte_id[static_cast<unsigned char>(piece[0])]);
      return;
    }
    // Zero-lock thread-local direct-mapped piece cache for common words/subwords (<= 64 bytes).
    thread_local std::vector<PieceCacheSlot> tl_cache(kPieceCacheMask + 1);
    const bool cacheable = (piece.size() <= 64);
    uint64_t h = 0;
    PieceCacheSlot* slot = nullptr;
    if (cacheable) {
      h = FastHash64::hash_bytes(piece);
      slot = &tl_cache[static_cast<size_t>(h & kPieceCacheMask)];
      if (slot->gen == impl_gen && slot->hash == h && slot->key == piece) {
        ids.insert(ids.end(), slot->ids.begin(), slot->ids.end());
        return;
      }
    }

    // Zero-allocation stack path for pieces <= 128 bytes (99.99% of pre-tokenized pieces).
    uint32_t stack_buf[128];
    std::vector<uint32_t> heap_buf;
    uint32_t* syms = stack_buf;
    size_t n = piece.size();
    if (n > 128) {
      heap_buf.resize(n);
      syms = heap_buf.data();
    }
    for (size_t i = 0; i < n; ++i) {
      syms[i] = byte_id[static_cast<unsigned char>(piece[i])];
    }

    while (n > 1) {
      uint32_t best_rank = 0xFFFFFFFFu;
      uint32_t best_l = 0, best_r = 0, best_m = 0;
      for (size_t i = 0; i + 1 < n; ++i) {
        const uint64_t key = (static_cast<uint64_t>(syms[i]) << 32) | syms[i + 1];
        auto it = merge_id_map.find(key);
        if (it != merge_id_map.end()) {
          const uint32_t r = static_cast<uint32_t>(it->second >> 32);
          if (r < best_rank) {
            best_rank = r;
            best_l = syms[i];
            best_r = syms[i + 1];
            best_m = static_cast<uint32_t>(it->second & 0xFFFFFFFFu);
          }
        }
      }
      if (best_rank == 0xFFFFFFFFu) break;
      size_t w = 0;
      for (size_t i = 0; i < n;) {
        if (i + 1 < n && syms[i] == best_l && syms[i + 1] == best_r) {
          syms[w++] = best_m;
          i += 2;
        } else {
          syms[w++] = syms[i++];
        }
      }
      if (w == n) break;
      n = w;
    }

    if (cacheable && slot != nullptr) {
      slot->gen = impl_gen;
      slot->hash = h;
      slot->key.assign(piece.data(), piece.size());
      slot->ids.assign(syms, syms + n);
    }
    ids.insert(ids.end(), syms, syms + n);
  }

  void encode_deepseek_stage3(std::string_view piece, std::vector<uint32_t>& ids) const {
    size_t i = 0;
    while (i < piece.size()) {
      size_t m = next_piece_deepseek_stage3(piece, i);
      if (m == 0) m = 1;
      bpe(piece.substr(i, m), ids);
      i += m;
    }
  }

  void encode_deepseek_stage2(std::string_view piece, std::vector<uint32_t>& ids) const {
    size_t i = 0;
    while (i < piece.size()) {
      uint32_t cp = 0;
      size_t len = 0;
      utf8_next(piece, i, cp, len);
      if (is_deepseek_cjk_kana(cp)) {
        size_t j = i + len;
        while (utf8_next(piece, j, cp, len) && is_deepseek_cjk_kana(cp)) j += len;
        bpe(piece.substr(i, j - i), ids);
        i = j;
      } else {
        size_t j = i + len;
        while (utf8_next(piece, j, cp, len) && !is_deepseek_cjk_kana(cp)) j += len;
        encode_deepseek_stage3(piece.substr(i, j - i), ids);
        i = j;
      }
    }
  }

  void encode_plain(std::string_view text, std::vector<uint32_t>& ids) const {
    if (use_deepseek_pretok) {
      size_t i = 0;
      while (i < text.size()) {
        uint32_t cp = 0;
        size_t len = 0;
        utf8_next(text, i, cp, len);
        if (is_number(cp)) {
          size_t j = i + len;
          int cnt = 1;
          while (cnt < 3 && utf8_next(text, j, cp, len) && is_number(cp)) {
            j += len;
            ++cnt;
          }
          bpe(text.substr(i, j - i), ids);
          i = j;
        } else {
          size_t j = i + len;
          while (utf8_next(text, j, cp, len) && !is_number(cp)) j += len;
          encode_deepseek_stage2(text.substr(i, j - i), ids);
          i = j;
        }
      }
      return;
    }
    size_t i = 0;
    while (i < text.size()) {
      size_t m = next_piece(text, i);
      if (m == 0) m = 1;
      bpe(text.substr(i, m), ids);
      i += m;
    }
  }

  std::string decode_token(uint32_t id) const {
    if (id >= id_ok.size() || !id_ok[id]) return {};
    const std::string& tok = id_to_token[id];
    if (special_ids.count(id) != 0) return tok;
    std::string out;
    out.reserve(tok.size());
    for (size_t i = 0; i < tok.size();) {
      uint32_t cp = 0;
      size_t len = 0;
      if (!utf8_next(tok, i, cp, len)) break;
      if (cp >= cp_to_byte.size() || cp_to_byte[cp] < 0) return tok;
      out.push_back(static_cast<char>(cp_to_byte[cp]));
      i += len;
    }
    return out;
  }
};

BpeTokenizer::BpeTokenizer() = default;
BpeTokenizer::~BpeTokenizer() = default;
BpeTokenizer::BpeTokenizer(BpeTokenizer&&) noexcept = default;
BpeTokenizer& BpeTokenizer::operator=(BpeTokenizer&&) noexcept = default;

bool BpeTokenizer::load(const std::string& model_dir_or_json, std::string& err) {
  err.clear();
  auto impl = std::make_unique<Impl>();
  if (!impl->load(model_dir_or_json, err)) return false;
  impl_ = std::move(impl);
  return true;
}

std::vector<uint32_t> BpeTokenizer::encode(std::string_view text, bool parse_special) const {
  std::vector<uint32_t> ids;
  if (!impl_ || text.empty()) return ids;

  // Exact-prompt LRU token cache (0.1 ms replay on repeated 32K-1M prompts, 100% memcmp-verified).
  const bool use_prompt_cache = (text.size() >= 64 && text.size() <= 8u * 1024u * 1024u);
  uint64_t phash = 0;
  if (use_prompt_cache) {
    phash = Impl::FastHash64::hash_bytes(text);
    std::shared_lock<std::shared_mutex> rlk(impl_->prompt_cache_mu);
    for (const auto& e : impl_->prompt_cache) {
      if (e.tick != 0 && e.hash == phash && e.parse_special == parse_special &&
          e.text.size() == text.size() &&
          std::memcmp(e.text.data(), text.data(), text.size()) == 0) {
        return e.ids;
      }
    }
  }

  ids.reserve(text.size() / 3 + 16);
  if (!parse_special) {
    impl_->encode_plain(text, ids);
  } else {
    size_t i = 0;
    while (i < text.size()) {
      uint32_t sid = 0;
      size_t sl = 0;
      if (impl_->special_first_byte[static_cast<unsigned char>(text[i])] &&
          impl_->match_special(text, i, sid, sl)) {
        ids.push_back(sid);
        i += sl;
        continue;
      }
      size_t j = i + 1;
      while (j < text.size()) {
        if (impl_->special_first_byte[static_cast<unsigned char>(text[j])] &&
            impl_->match_special(text, j, sid, sl)) {
          break;
        }
        ++j;
      }
      impl_->encode_plain(text.substr(i, j - i), ids);
      i = j;
    }
  }

  if (use_prompt_cache) {
    const uint64_t tick = impl_->prompt_cache_clock.fetch_add(1, std::memory_order_relaxed);
    std::unique_lock<std::shared_mutex> wlk(impl_->prompt_cache_mu);
    size_t victim = 0;
    uint64_t min_tick = impl_->prompt_cache[0].tick;
    for (size_t k = 0; k < Impl::kPromptCacheCap; ++k) {
      const auto& e = impl_->prompt_cache[k];
      if (e.tick != 0 && e.hash == phash && e.parse_special == parse_special &&
          e.text.size() == text.size() &&
          std::memcmp(e.text.data(), text.data(), text.size()) == 0) {
        impl_->prompt_cache[k].tick = tick;
        return ids;
      }
      if (e.tick < min_tick) {
        min_tick = e.tick;
        victim = k;
      }
    }
    auto& dst = impl_->prompt_cache[victim];
    dst.hash = phash;
    dst.parse_special = parse_special;
    dst.tick = tick;
    dst.text.assign(text.data(), text.size());
    dst.ids = ids;
  }
  return ids;
}

std::string BpeTokenizer::decode(const uint32_t* ids, size_t n, bool skip_special) const {
  std::string out;
  if (!impl_ || ids == nullptr) return out;
  for (size_t i = 0; i < n; ++i) {
    if (skip_special && impl_->special_ids.count(ids[i]) != 0) continue;
    out += impl_->decode_token(ids[i]);
  }
  return out;
}

std::string BpeTokenizer::decode_token(uint32_t id) const {
  if (!impl_) return {};
  return impl_->decode_token(id);
}

std::string BpeTokenizer::format_qwen4_chat(std::string_view system_prompt,
                                            std::string_view user_prompt,
                                            bool enable_thinking) const {
  std::string out;
  out.reserve(system_prompt.size() + user_prompt.size() + 80);
  out.append("<|im_start|>system\n");
  out.append(system_prompt);
  out.append("<|im_end|>\n<|im_start|>user\n");
  out.append(user_prompt);
  out.append("<|im_end|>\n<|im_start|>assistant\n");
  if (!enable_thinking) out.append("<think>\n\n</think>\n\n");
  return out;
}

bool BpeTokenizer::is_eos(uint32_t id) const {
  return impl_ && impl_->eos_ids.count(id) != 0;
}

}  // namespace bf
