// Blackfold router: OpenAI HTTP/SSE front door onto bf_transport workers.
// Sticky owner is session_hash % healthy (X-Session-Id, else the formatted prompt).
// --spillover-slots N (default 0 = strict sticky) may move an overloaded owner
// to the least-loaded healthy worker. --routing least-loaded ignores affinity.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "blackfold/anthropic_api.hpp"
#include "blackfold/pcore_pin.hpp"
#include "blackfold/steering.hpp"
#include "blackfold/transport.hpp"
#include "blackfold/wire.hpp"

namespace {

enum class Routing { Sticky, LeastLoaded };
enum class ChatTemplate { Auto, Qwen4, DeepSeek, Inkling2, Glm5 };

struct RouterOptions {
  std::string model_name = "Qwen4-35B-A3B";
  Routing routing = Routing::Sticky;
  ChatTemplate chat_template = ChatTemplate::Auto;
  uint32_t spillover_slots = 0;  // 0 = strict sticky, no overload spill
  uint32_t max_model_len = 0;    // 0 = omitted from /v1/models
  std::vector<bf::SteeringAliasSpec> steering_aliases;
};

RouterOptions g_opt;

bool lookup_steering_alias(const std::string& model, bf::SteeringWireHeader& out) {
  for (const auto& spec : g_opt.steering_aliases) {
    if (spec.alias == model && spec.scale != 0.0f) {
      out.scale = spec.scale;
      out.profile_id = spec.profile_id;
      return true;
    }
  }
  return false;
}

// One bf_transport socket is one in-flight request: the worker reads a REQ and
// streams TOKEN/EOS before accepting the next frame on that connection.
// A small idle pool lets hundreds of HTTP/SSE clients stay in flight without
// serializing on a single worker socket or stalling accept().
struct WorkerEndpoint {
  std::string host;
  uint16_t port = 9110;
  std::string addr;

  std::atomic<bool> healthy{true};
  std::atomic<uint64_t> active_slots{0};
  std::atomic<uint64_t> routed_requests{0};

  std::mutex stat_mu;
  double ewma_tps = 0;

  std::mutex pool_mu;
  std::vector<bf::TcpTransport> idle;
  static constexpr size_t kMaxIdle = 32;

  std::mutex probe_mu;
  bf::TcpTransport probe{-1};

  WorkerEndpoint(std::string h, uint16_t p) : host(std::move(h)), port(p) {
    addr = host + ":" + std::to_string(port);
  }

  static bf::TcpTuneOptions req_tcp_opts() {
    bf::TcpTuneOptions o{};
    o.io_timeout_ms = 300000;
    return o;
  }

  static bool idle_socket_alive(const bf::TcpTransport& c) {
    if (!c.is_open()) return false;
    pollfd pfd{};
    pfd.fd = c.fd();
    pfd.events = POLLIN | POLLHUP | POLLERR;
    const int rc = ::poll(&pfd, 1, 0);
    // An idle bf_transport connection should have no pending bytes or EOF/RST.
    return rc == 0;
  }

  bf::TcpTransport checkout() {
    {
      std::lock_guard<std::mutex> lock(pool_mu);
      while (!idle.empty()) {
        bf::TcpTransport c = std::move(idle.back());
        idle.pop_back();
        if (idle_socket_alive(c)) return c;
      }
    }
    return bf::TcpTransport::connect(host, port, req_tcp_opts());
  }

  void checkin(bf::TcpTransport c) {
    if (!c.is_open()) return;
    std::lock_guard<std::mutex> lock(pool_mu);
    if (idle.size() >= kMaxIdle) return;
    idle.push_back(std::move(c));
  }
};

std::string make_boot_nonce() {
  std::random_device rd;
  uint32_t v = rd();
  const uint64_t now = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  v ^= static_cast<uint32_t>(now ^ (now >> 32));
  v ^= static_cast<uint32_t>(::getpid()) * 2654435761u;
  char buf[9];
  std::snprintf(buf, sizeof(buf), "%08x", v);
  return std::string(buf, 8);
}

const std::string& boot_nonce() {
  static const std::string kNonce = make_boot_nonce();
  return kNonce;
}

std::atomic<uint64_t> g_req_id{1};
std::atomic<uint64_t> g_total{0};
std::atomic<uint64_t> g_active{0};
std::atomic<uint64_t> g_completed{0};
std::atomic<uint64_t> g_failed{0};
std::mutex g_route_mu;

struct TtftRing {
  mutable std::mutex mu;
  std::array<double, 512> samples{};
  size_t count = 0;
  size_t next = 0;

  void push(double ms) {
    if (!(ms >= 0.0) || ms > 1.0e9) return;
    std::lock_guard<std::mutex> lock(mu);
    samples[next] = ms;
    next = (next + 1) % samples.size();
    if (count < samples.size()) ++count;
  }

  void percentiles(double& p50, double& p99) const {
    std::lock_guard<std::mutex> lock(mu);
    if (count == 0) {
      p50 = 0;
      p99 = 0;
      return;
    }
    std::vector<double> v(count);
    for (size_t i = 0; i < count; ++i) v[i] = samples[i];
    std::sort(v.begin(), v.end());
    auto at = [&](double q) {
      size_t idx = static_cast<size_t>(std::ceil(q * static_cast<double>(v.size())));
      if (idx == 0) idx = 1;
      --idx;
      if (idx >= v.size()) idx = v.size() - 1;
      return v[idx];
    };
    p50 = at(0.50);
    p99 = at(0.99);
  }
};

TtftRing g_ttft;

void note_ewma(WorkerEndpoint& w, double tps) {
  if (!(tps >= 0.0) || tps > 1.0e9) return;
  std::lock_guard<std::mutex> lock(w.stat_mu);
  if (w.ewma_tps == 0.0) {
    w.ewma_tps = tps;
  } else {
    w.ewma_tps = tps * 0.2 + w.ewma_tps * 0.8;
  }
}

// Decrements the admission taken in admit_worker(). Destructor counts a failure
// if the request never reached finish().
struct Admission {
  WorkerEndpoint* w = nullptr;
  bool settled = false;

  explicit Admission(WorkerEndpoint* worker) : w(worker) {}
  Admission(const Admission&) = delete;
  Admission& operator=(const Admission&) = delete;

  void finish(bool ok) {
    if (settled || w == nullptr) return;
    settled = true;
    w->active_slots.fetch_sub(1, std::memory_order_relaxed);
    g_active.fetch_sub(1, std::memory_order_relaxed);
    if (ok) {
      g_completed.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_failed.fetch_add(1, std::memory_order_relaxed);
    }
  }

  ~Admission() {
    if (!settled) finish(false);
  }
};

struct Recycle {
  WorkerEndpoint* w = nullptr;
  bf::TcpTransport* conn = nullptr;
  bool reuse = false;

  ~Recycle() {
    if (reuse && w != nullptr && conn != nullptr) w->checkin(std::move(*conn));
  }
};

struct OpenAiToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::string tool_call_id;
  std::string name;
  std::vector<OpenAiToolCall> tool_calls;
};

struct ChatRequest {
  std::string model;
  bool stream = false;
  bool enable_thinking = false;
  bool has_enable_thinking = false;
  std::string reasoning_effort;
  bool has_max_tokens = false;
  bool has_messages = false;
  int64_t max_tokens = 256;
  float temperature = 0.0f;
  bool has_temperature = false;
  float top_p = 1.0f;
  bool has_top_p = false;
  int32_t top_k = 0;
  bool has_top_k = false;
  float presence_penalty = 0.0f;
  bool has_presence_penalty = false;
  uint64_t seed = 0;
  bool has_seed = false;
  std::vector<std::string> stop_sequences;
  std::vector<bf::anthropic::ToolDefinition> tools;
  std::string tool_choice_type = "auto";
  std::string tool_choice_name;
  std::vector<ChatMessage> messages;
  std::vector<std::vector<uint8_t>> images;
  std::optional<std::string> prompt;
  std::optional<std::string> content;
  std::vector<uint32_t> prompt_ids;
  bool has_prompt_ids = false;
  bool echo = false;
  int logprobs = 0;
  int prompt_logprobs = -1;
  bool ignore_eos = false;
};

constexpr const char* kImageMarker = "<|blackfold_image|>";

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
  for (unsigned char ch : in) {
    if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
    if (ch == '=') break;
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

bool append_data_url_image(std::string_view url, std::vector<std::vector<uint8_t>>& images) {
  const auto comma = url.find(',');
  if (comma == std::string_view::npos) return false;
  const std::string_view meta = url.substr(0, comma);
  if (meta.find("base64") == std::string_view::npos) return false;
  std::vector<uint8_t> bytes;
  if (!decode_base64(url.substr(comma + 1), bytes)) return false;
  images.push_back(std::move(bytes));
  return true;
}

bool write_all(int fd, const char* buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, buf + off, len - off, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool send_http(int fd, int status, const std::string& ct, const std::string& body) {
  const char* text = (status == 200) ? "OK"
                     : (status == 400) ? "Bad Request"
                     : (status == 404) ? "Not Found"
                     : (status == 413) ? "Payload Too Large"
                     : (status == 502) ? "Bad Gateway"
                                       : "Service Unavailable";
  std::ostringstream out;
  out << "HTTP/1.1 " << status << " " << text << "\r\n"
      << "Content-Type: " << ct << "\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << body;
  const std::string s = out.str();
  return write_all(fd, s.data(), s.size());
}

std::string json_escape(const std::string& s) {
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

std::string lower_copy(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

struct Cursor {
  std::string_view s;
  size_t i = 0;
  std::string* err = nullptr;

  bool fail(const char* msg) {
    if (err != nullptr && err->empty()) {
      *err = std::string(msg) + " at " + std::to_string(i);
    }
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

  bool try_consume(char ch) {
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
          }
          append_utf8(out, cp);
          break;
        }
        default: return fail("bad escape");
      }
    }
    return fail("unterminated string");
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
      if (c == open) ++depth;
      else if (c == close) --depth;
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

  bool skip_value() {
    const char c = peek();
    if (c == '"') return skip_string();
    if (c == '{') return skip_container('{', '}');
    if (c == '[') return skip_container('[', ']');
    if (c == 't') return skip_literal("true", 4);
    if (c == 'f') return skip_literal("false", 5);
    if (c == 'n') return skip_literal("null", 4);
    if (c == '-' || c == '+' || (c >= '0' && c <= '9')) return skip_number();
    return fail("expected value");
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
    return fail("expected bool");
  }

  bool parse_i64(int64_t& out) {
    skip_ws();
    bool neg = false;
    if (i < s.size() && s[i] == '-') {
      neg = true;
      ++i;
    } else if (i < s.size() && s[i] == '+') {
      ++i;
    }
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("expected number");
    int64_t acc = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      const int digit = s[i] - '0';
      if (acc > (INT64_MAX - digit) / 10) return fail("number overflow");
      acc = acc * 10 + digit;
      ++i;
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad exponent");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    out = neg ? -acc : acc;
    return true;
  }

  bool parse_double(double& out) {
    skip_ws();
    const size_t start = i;
    if (!skip_number()) return false;
    std::string tmp(s.substr(start, i - start));
    char* end = nullptr;
    const double v = std::strtod(tmp.c_str(), &end);
    if (end != tmp.c_str() + tmp.size() || !std::isfinite(v)) {
      return fail("number out of range");
    }
    out = v;
    return true;
  }

  bool capture_raw_value(std::string& out) {
    skip_ws();
    const size_t start = i;
    if (!skip_value()) return false;
    out.assign(s.substr(start, i - start));
    return true;
  }
};

bool parse_image_url_object(Cursor& c, std::string& url_out) {
  if (!c.consume('{')) return false;
  if (c.try_consume('}')) return true;
  while (true) {
    std::string key;
    if (!c.parse_string(key) || !c.consume(':')) return false;
    if (key == "url" && c.peek() == '"') {
      if (!c.parse_string(url_out)) return false;
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.try_consume(',')) {
      if (c.try_consume('}')) return true;
      continue;
    }
    return c.consume('}');
  }
}

bool parse_text_part(Cursor& c, std::string& out, std::vector<std::vector<uint8_t>>& images) {
  if (!c.consume('{')) return false;
  if (c.try_consume('}')) return true;
  std::string text_part;
  std::string img_url;
  while (true) {
    std::string key;
    if (!c.parse_string(key) || !c.consume(':')) return false;
    if (key == "text" || key == "content") {
      if (c.peek() == '"') {
        std::string part;
        if (!c.parse_string(part)) return false;
        text_part += part;
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "image_url") {
      if (c.peek() == '{') {
        if (!parse_image_url_object(c, img_url)) return false;
      } else if (c.peek() == '"') {
        if (!c.parse_string(img_url)) return false;
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "url" && c.peek() == '"') {
      if (!c.parse_string(img_url)) return false;
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.try_consume(',')) {
      if (c.try_consume('}')) break;
      continue;
    }
    if (!c.consume('}')) return false;
    break;
  }
  if (!img_url.empty()) {
    if (append_data_url_image(img_url, images)) {
      out += kImageMarker;
    }
  }
  if (!text_part.empty()) {
    out += text_part;
  }
  return true;
}

bool parse_content_value(Cursor& c, std::string& out, std::vector<std::vector<uint8_t>>& images) {
  const char p = c.peek();
  if (p == '"') return c.parse_string(out);
  if (p == 'n') return c.skip_value();
  if (p != '[') return c.skip_value();
  if (!c.consume('[')) return false;
  if (c.try_consume(']')) return true;
  while (true) {
    const char q = c.peek();
    if (q == '"') {
      std::string part;
      if (!c.parse_string(part)) return false;
      out += part;
    } else if (q == '{') {
      if (!parse_text_part(c, out, images)) return false;
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.try_consume(',')) {
      if (c.try_consume(']')) return true;
      continue;
    }
    return c.consume(']');
  }
}

bool parse_openai_tool_call_args(Cursor& c, std::string& args_out) {
  const char p = c.peek();
  if (p == '"') {
    std::string raw;
    if (!c.parse_string(raw)) return false;
    size_t b = 0;
    while (b < raw.size() && (raw[b] == ' ' || raw[b] == '\t' || raw[b] == '\r' || raw[b] == '\n')) {
      ++b;
    }
    size_t e = raw.size();
    while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\r' || raw[e - 1] == '\n')) {
      --e;
    }
    const std::string_view trimmed(raw.data() + b, e - b);
    if (trimmed.empty()) {
      args_out = "{}";
    } else if (trimmed.front() == '{' && trimmed.back() == '}') {
      args_out.assign(trimmed);
    } else {
      args_out = "\"" + bf::anthropic::json_escape(trimmed) + "\"";
    }
    return true;
  }
  if (p == '{') {
    return c.capture_raw_value(args_out);
  }
  if (p == 'n') {
    if (!c.skip_value()) return false;
    args_out = "{}";
    return true;
  }
  return c.skip_value();
}

bool parse_openai_message_tool_calls(Cursor& c, std::vector<OpenAiToolCall>& out) {
  const char p = c.peek();
  if (p == 'n') return c.skip_value();
  if (p != '[') return c.skip_value();
  if (!c.consume('[')) return false;
  if (c.try_consume(']')) return true;
  while (true) {
    if (!c.consume('{')) return false;
    OpenAiToolCall tc;
    tc.arguments_json = "{}";
    if (!c.try_consume('}')) {
      while (true) {
        std::string key;
        if (!c.parse_string(key) || !c.consume(':')) return false;
        if (key == "id" && c.peek() == '"') {
          if (!c.parse_string(tc.id)) return false;
        } else if (key == "name" && c.peek() == '"') {
          if (!c.parse_string(tc.name)) return false;
        } else if (key == "arguments") {
          if (!parse_openai_tool_call_args(c, tc.arguments_json)) return false;
        } else if (key == "function" && c.peek() == '{') {
          if (!c.consume('{')) return false;
          if (!c.try_consume('}')) {
            while (true) {
              std::string fkey;
              if (!c.parse_string(fkey) || !c.consume(':')) return false;
              if (fkey == "name" && c.peek() == '"') {
                if (!c.parse_string(tc.name)) return false;
              } else if (fkey == "arguments") {
                if (!parse_openai_tool_call_args(c, tc.arguments_json)) return false;
              } else if (!c.skip_value()) {
                return false;
              }
              if (c.try_consume(',')) {
                if (c.try_consume('}')) break;
                continue;
              }
              if (!c.consume('}')) return false;
              break;
            }
          }
        } else if (!c.skip_value()) {
          return false;
        }
        if (c.try_consume(',')) {
          if (c.try_consume('}')) break;
          continue;
        }
        if (!c.consume('}')) return false;
        break;
      }
    }
    if (!tc.name.empty()) {
      out.push_back(std::move(tc));
    }
    if (c.try_consume(',')) {
      if (c.try_consume(']')) return true;
      continue;
    }
    return c.consume(']');
  }
}

bool parse_message_object(Cursor& c, ChatMessage& msg, std::vector<std::vector<uint8_t>>& images) {
  if (!c.consume('{')) return false;
  if (c.try_consume('}')) return true;
  while (true) {
    std::string key;
    if (!c.parse_string(key) || !c.consume(':')) return false;
    if (key == "role") {
      if (!c.parse_string(msg.role)) return false;
    } else if (key == "content") {
      if (!parse_content_value(c, msg.content, images)) return false;
    } else if (key == "reasoning_content" || key == "thinking") {
      if (c.peek() == '"') {
        std::string rc;
        if (!c.parse_string(rc)) return false;
        if (key == "reasoning_content" || msg.reasoning_content.empty()) {
          msg.reasoning_content = std::move(rc);
        }
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "tool_calls") {
      if (!parse_openai_message_tool_calls(c, msg.tool_calls)) return false;
    } else if (key == "tool_call_id") {
      if (c.peek() == '"') {
        if (!c.parse_string(msg.tool_call_id)) return false;
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "name") {
      if (c.peek() == '"') {
        if (!c.parse_string(msg.name)) return false;
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.try_consume(',')) {
      if (c.try_consume('}')) return true;
      continue;
    }
    return c.consume('}');
  }
}

bool parse_messages(Cursor& c, std::vector<ChatMessage>& out,
                    std::vector<std::vector<uint8_t>>& images) {
  if (!c.consume('[')) return false;
  out.clear();
  if (c.try_consume(']')) return true;
  while (true) {
    ChatMessage msg;
    if (!parse_message_object(c, msg, images)) return false;
    out.push_back(std::move(msg));
    if (c.try_consume(',')) {
      if (c.try_consume(']')) return true;
      continue;
    }
    return c.consume(']');
  }
}

bool parse_reasoning_effort_value(Cursor& c, std::string& out) {
  const char p = c.peek();
  if (p == 'n') return c.skip_value();
  if (p == '"') return c.parse_string(out);
  if (p == '-' || (p >= '0' && p <= '9')) {
    int64_t v = 0;
    if (!c.parse_i64(v)) return false;
    out = std::to_string(v);
    return true;
  }
  return c.skip_value();
}

bool parse_chat_template_kwargs(Cursor& c, ChatRequest& req) {
  if (!c.consume('{')) return false;
  if (c.try_consume('}')) return true;
  while (true) {
    std::string key;
    if (!c.parse_string(key) || !c.consume(':')) return false;
    if (key == "enable_thinking" || key == "thinking") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else {
        if (!c.parse_bool(req.enable_thinking)) return false;
        req.has_enable_thinking = true;
      }
    } else if (key == "thinking_mode") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else if (c.peek() == '"') {
        std::string mode;
        if (!c.parse_string(mode)) return false;
        const std::string lm = lower_copy(mode);
        if (lm == "chat") {
          req.enable_thinking = false;
          req.has_enable_thinking = true;
        } else if (lm == "thinking") {
          req.enable_thinking = true;
          req.has_enable_thinking = true;
        }
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "reasoning_effort") {
      if (!parse_reasoning_effort_value(c, req.reasoning_effort)) return false;
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.try_consume(',')) {
      if (c.try_consume('}')) return true;
      continue;
    }
    return c.consume('}');
  }
}

bool parse_stop_sequences(Cursor& c, std::vector<std::string>& out) {
  const char p = c.peek();
  if (p == 'n') return c.skip_value();
  if (p == '"') {
    std::string s;
    if (!c.parse_string(s)) return false;
    out.clear();
    if (!s.empty()) out.push_back(std::move(s));
    return true;
  }
  if (p != '[') return c.skip_value();
  if (!c.consume('[')) return false;
  out.clear();
  if (c.try_consume(']')) return true;
  while (true) {
    if (c.peek() == '"') {
      std::string s;
      if (!c.parse_string(s)) return false;
      if (!s.empty()) out.push_back(std::move(s));
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.try_consume(',')) {
      if (c.try_consume(']')) return true;
      continue;
    }
    return c.consume(']');
  }
}

bool parse_openai_tool_function(Cursor& c, bf::anthropic::ToolDefinition& td) {
  if (!c.consume('{')) return false;
  if (c.try_consume('}')) return true;
  while (true) {
    std::string key;
    if (!c.parse_string(key) || !c.consume(':')) return false;
    if (key == "name") {
      if (!c.parse_string(td.name)) return false;
    } else if (key == "description") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else if (!c.parse_string(td.description)) {
        return false;
      }
    } else if (key == "parameters" || key == "input_schema") {
      if (c.peek() == '{') {
        if (!c.capture_raw_value(td.input_schema_json)) return false;
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.try_consume(',')) {
      if (c.try_consume('}')) return true;
      continue;
    }
    return c.consume('}');
  }
}

bool parse_openai_tools(Cursor& c, std::vector<bf::anthropic::ToolDefinition>& tools_out) {
  if (!c.consume('[')) return false;
  tools_out.clear();
  if (c.try_consume(']')) return true;
  while (true) {
    if (!c.consume('{')) return false;
    bf::anthropic::ToolDefinition td;
    td.input_schema_json = "{}";
    if (!c.try_consume('}')) {
      while (true) {
        std::string key;
        if (!c.parse_string(key) || !c.consume(':')) return false;
        if (key == "function" && c.peek() == '{') {
          if (!parse_openai_tool_function(c, td)) return false;
        } else if (key == "name") {
          if (!c.parse_string(td.name)) return false;
        } else if (key == "description") {
          if (c.peek() == 'n') {
            if (!c.skip_value()) return false;
          } else if (!c.parse_string(td.description)) {
            return false;
          }
        } else if (key == "parameters" || key == "input_schema") {
          if (c.peek() == '{') {
            if (!c.capture_raw_value(td.input_schema_json)) return false;
          } else if (!c.skip_value()) {
            return false;
          }
        } else if (!c.skip_value()) {
          return false;
        }
        if (c.try_consume(',')) {
          if (c.try_consume('}')) break;
          continue;
        }
        if (!c.consume('}')) return false;
        break;
      }
    }
    if (!td.name.empty()) {
      tools_out.push_back(std::move(td));
    }
    if (c.try_consume(',')) {
      if (c.try_consume(']')) return true;
      continue;
    }
    return c.consume(']');
  }
}

bool parse_openai_tool_choice(Cursor& c, std::string& type_out, std::string& name_out) {
  const char p = c.peek();
  if (p == '"') return c.parse_string(type_out);
  if (p == 'n') return c.skip_value();
  if (!c.consume('{')) return false;
  if (c.try_consume('}')) return true;
  while (true) {
    std::string key;
    if (!c.parse_string(key) || !c.consume(':')) return false;
    if (key == "type") {
      if (!c.parse_string(type_out)) return false;
    } else if (key == "name") {
      if (!c.parse_string(name_out)) return false;
    } else if (key == "function" && c.peek() == '{') {
      if (!c.consume('{')) return false;
      if (!c.try_consume('}')) {
        while (true) {
          std::string fkey;
          if (!c.parse_string(fkey) || !c.consume(':')) return false;
          if (fkey == "name") {
            if (!c.parse_string(name_out)) return false;
          } else if (!c.skip_value()) {
            return false;
          }
          if (c.try_consume(',')) {
            if (c.try_consume('}')) break;
            continue;
          }
          if (!c.consume('}')) return false;
          break;
        }
      }
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.try_consume(',')) {
      if (c.try_consume('}')) return true;
      continue;
    }
    return c.consume('}');
  }
}

bool parse_top_object(Cursor& c, ChatRequest& req) {
  if (!c.consume('{')) return false;
  if (c.try_consume('}')) return true;
  while (true) {
    std::string key;
    if (!c.parse_string(key) || !c.consume(':')) return false;
    if (key == "model") {
      if (!c.parse_string(req.model)) return false;
    } else if (key == "stream") {
      if (!c.parse_bool(req.stream)) return false;
    } else if (key == "max_tokens" || key == "max_completion_tokens") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else {
        int64_t val = 0;
        if (!c.parse_i64(val)) return false;
        if (!req.has_max_tokens || key == "max_tokens") {
          req.max_tokens = val;
          req.has_max_tokens = true;
        }
      }
    } else if (key == "temperature") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else {
        double v = 0.0;
        if (!c.parse_double(v)) return false;
        req.temperature = static_cast<float>(v);
        req.has_temperature = true;
      }
    } else if (key == "top_p") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else {
        double v = 0.0;
        if (!c.parse_double(v)) return false;
        req.top_p = static_cast<float>(v);
        req.has_top_p = true;
      }
    } else if (key == "top_k") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else {
        int64_t v = 0;
        if (!c.parse_i64(v)) return false;
        if (v < 0) v = 0;
        if (v > INT32_MAX) v = INT32_MAX;
        req.top_k = static_cast<int32_t>(v);
        req.has_top_k = true;
      }
    } else if (key == "presence_penalty") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else {
        double v = 0.0;
        if (!c.parse_double(v)) return false;
        req.presence_penalty = static_cast<float>(v);
        req.has_presence_penalty = true;
      }
    } else if (key == "seed") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else {
        int64_t v = 0;
        if (!c.parse_i64(v)) return false;
        req.seed = static_cast<uint64_t>(v);
        req.has_seed = true;
      }
    } else if (key == "stop") {
      if (!parse_stop_sequences(c, req.stop_sequences)) return false;
    } else if (key == "reasoning_effort") {
      if (!parse_reasoning_effort_value(c, req.reasoning_effort)) return false;
    } else if (key == "thinking") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else if (c.peek() == 't' || c.peek() == 'f') {
        if (!c.parse_bool(req.enable_thinking)) return false;
        req.has_enable_thinking = true;
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "thinking_mode") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else if (c.peek() == '"') {
        std::string mode;
        if (!c.parse_string(mode)) return false;
        const std::string lm = lower_copy(mode);
        if (lm == "chat") {
          req.enable_thinking = false;
          req.has_enable_thinking = true;
        } else if (lm == "thinking") {
          req.enable_thinking = true;
          req.has_enable_thinking = true;
        }
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "tools") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else if (c.peek() == '[') {
        if (!parse_openai_tools(c, req.tools)) return false;
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "functions") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else if (c.peek() == '[') {
        std::vector<bf::anthropic::ToolDefinition> legacy;
        if (!parse_openai_tools(c, legacy)) return false;
        if (req.tools.empty()) req.tools = std::move(legacy);
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "tool_choice" || key == "function_call") {
      std::string tc_type = "auto";
      std::string tc_name;
      if (!parse_openai_tool_choice(c, tc_type, tc_name)) return false;
      if (key == "tool_choice" || req.tool_choice_type == "auto") {
        req.tool_choice_type = std::move(tc_type);
        req.tool_choice_name = std::move(tc_name);
        if (key == "function_call" && !req.tool_choice_name.empty() &&
            req.tool_choice_type == "auto") {
          req.tool_choice_type = "function";
        }
      }
    } else if (key == "enable_thinking") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else {
        if (!c.parse_bool(req.enable_thinking)) return false;
        req.has_enable_thinking = true;
      }
    } else if (key == "chat_template_kwargs") {
      if (c.peek() == '{') {
        if (!parse_chat_template_kwargs(c, req)) return false;
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "echo") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else if (!c.parse_bool(req.echo)) {
        return false;
      }
    } else if (key == "logprobs") {
      const char p = c.peek();
      if (p == 'n') {
        if (!c.skip_value()) return false;
      } else if (p == 't' || p == 'f') {
        bool b = false;
        if (!c.parse_bool(b)) return false;
        req.logprobs = b ? 1 : 0;
      } else {
        int64_t v = 0;
        if (!c.parse_i64(v)) return false;
        req.logprobs = static_cast<int>(std::clamp<int64_t>(v, 0, INT32_MAX));
      }
    } else if (key == "prompt_logprobs") {
      const char p = c.peek();
      if (p == 'n') {
        if (!c.skip_value()) return false;
        req.prompt_logprobs = -1;
      } else if (p == 't' || p == 'f') {
        bool b = false;
        if (!c.parse_bool(b)) return false;
        req.prompt_logprobs = b ? 0 : -1;
      } else {
        int64_t v = 0;
        if (!c.parse_i64(v)) return false;
        req.prompt_logprobs = static_cast<int>(std::clamp<int64_t>(v, -1, INT32_MAX));
      }
    } else if (key == "ignore_eos") {
      if (c.peek() == 'n') {
        if (!c.skip_value()) return false;
      } else if (!c.parse_bool(req.ignore_eos)) {
        return false;
      }
    } else if (key == "messages") {
      const char p = c.peek();
      if (p == 'n') {
        if (!c.skip_value()) return false;
      } else {
        if (!parse_messages(c, req.messages, req.images)) return false;
        req.has_messages = true;
      }
    } else if (key == "prompt") {
      const char p = c.peek();
      if (p == '"') {
        std::string value;
        if (!c.parse_string(value)) return false;
        req.prompt = std::move(value);
        req.has_prompt_ids = false;
        req.prompt_ids.clear();
      } else if (p == '[') {
        if (!c.consume('[')) return false;
        if (c.try_consume(']')) {
          req.prompt = std::string();
        } else {
          const char q = c.peek();
          if (q >= '0' && q <= '9') {
            req.prompt_ids.clear();
            req.has_prompt_ids = true;
            req.prompt.reset();
            const size_t est = std::min<size_t>((c.s.size() - c.i) / 4u + 16u, 1048576u);
            req.prompt_ids.reserve(est);
            while (true) {
              int64_t val = 0;
              if (!c.parse_i64(val)) return false;
              if (val < 0 || val > static_cast<int64_t>(UINT32_MAX)) {
                return c.fail("prompt token id out of range");
              }
              req.prompt_ids.push_back(static_cast<uint32_t>(val));
              if (c.try_consume(',')) {
                if (c.try_consume(']')) break;
                continue;
              }
              if (!c.consume(']')) return false;
              break;
            }
          } else if (q == '"') {
            std::string joined;
            bool first = true;
            while (true) {
              if (c.peek() == '"') {
                std::string part;
                if (!c.parse_string(part)) return false;
                if (!first) joined.push_back('\n');
                joined += part;
                first = false;
              } else if (!c.skip_value()) {
                return false;
              }
              if (c.try_consume(',')) {
                if (c.try_consume(']')) break;
                continue;
              }
              if (!c.consume(']')) return false;
              break;
            }
            req.prompt = std::move(joined);
            req.has_prompt_ids = false;
            req.prompt_ids.clear();
          } else {
            while (true) {
              if (!c.skip_value()) return false;
              if (c.try_consume(',')) {
                if (c.try_consume(']')) break;
                continue;
              }
              if (!c.consume(']')) return false;
              break;
            }
          }
        }
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (key == "content") {
      std::string value;
      if (c.peek() == '"') {
        if (!c.parse_string(value)) return false;
        req.content = std::move(value);
      } else if (!c.skip_value()) {
        return false;
      }
    } else if (!c.skip_value()) {
      return false;
    }
    if (c.try_consume(',')) {
      if (c.try_consume('}')) return true;
      continue;
    }
    return c.consume('}');
  }
}

bool parse_chat_request(std::string_view json, ChatRequest& req, std::string& err) {
  Cursor c;
  c.s = json;
  c.err = &err;
  if (!parse_top_object(c, req)) return false;
  c.skip_ws();
  if (c.i != c.s.size()) return c.fail("trailing data");
  if (!req.has_enable_thinking && !req.reasoning_effort.empty()) {
    const std::string eff = lower_copy(req.reasoning_effort);
    if (eff == "none" || eff == "off" || eff == "disabled" || eff == "0") {
      req.enable_thinking = false;
    } else {
      req.enable_thinking = true;
    }
  }
  return true;
}

bool is_system_role(const std::string& role) {
  return role == "system" || role == "developer";
}

void append_tool_calls_xml(std::string& out, const ChatMessage& m) {
  for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
    const OpenAiToolCall& tc = m.tool_calls[ti];
    if ((!m.content.empty() || ti > 0) && !out.empty() && out.back() != '\n') {
      out.push_back('\n');
    }
    out.append("<tool_call>\n{\"name\": \"");
    out.append(bf::anthropic::json_escape(tc.name));
    out.append("\", \"arguments\": ");
    out.append(tc.arguments_json.empty() ? "{}" : tc.arguments_json);
    out.append("}\n</tool_call>");
  }
}

std::string build_qwen4_tools_block(const std::vector<bf::anthropic::ToolDefinition>& tools,
                                    const std::string& tool_choice_type,
                                    const std::string& tool_choice_name) {
  std::string s;
  s += "# Tools\n\n"
       "You may call one or more functions to assist with the user query.\n\n"
       "You are provided with function signatures within <tools></tools> XML tags:\n"
       "<tools>\n";
  for (const auto& td : tools) {
    s += "{\"type\": \"function\", \"function\": {\"name\": \"";
    s += bf::anthropic::json_escape(td.name);
    s += "\", \"description\": \"";
    s += bf::anthropic::json_escape(td.description);
    s += "\", \"parameters\": ";
    s += td.input_schema_json.empty() ? "{}" : td.input_schema_json;
    s += "}}\n";
  }
  s += "</tools>\n\n"
       "For each function call, return a json object with function name and "
       "arguments within <tool_call></tool_call> XML tags:\n"
       "<tool_call>\n"
       "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
       "</tool_call>";
  if (tool_choice_type == "required" || tool_choice_type == "any") {
    s += "\n\nYou MUST call at least one of the provided tools.";
  } else if ((tool_choice_type == "function" || tool_choice_type == "tool") &&
             !tool_choice_name.empty()) {
    s += "\n\nYou MUST call the tool named \"" + tool_choice_name + "\".";
  }
  return s;
}

std::string format_qwen4_chatml(const std::vector<ChatMessage>& messages, bool enable_thinking,
                                const std::vector<bf::anthropic::ToolDefinition>& tools,
                                const std::string& tool_choice_type,
                                const std::string& tool_choice_name) {
  const bool inject_tools = !tools.empty() && tool_choice_type != "none";
  const std::string tools_block =
      inject_tools ? build_qwen4_tools_block(tools, tool_choice_type, tool_choice_name)
                   : std::string();

  std::string out;
  size_t bytes = 64 + tools_block.size();
  for (const ChatMessage& m : messages) {
    bytes += m.role.size() + m.content.size() + 32;
    for (const OpenAiToolCall& tc : m.tool_calls) {
      bytes += tc.name.size() + tc.arguments_json.size() + 64;
    }
  }
  out.reserve(bytes);

  bool injected = false;
  if (inject_tools && (messages.empty() || !is_system_role(messages.front().role))) {
    out.append("<|im_start|>system\n");
    out.append(tools_block);
    out.append("<|im_end|>\n");
    injected = true;
  }

  for (size_t idx = 0; idx < messages.size(); ++idx) {
    const ChatMessage& m = messages[idx];
    if (m.role == "tool") {
      out.append("<|im_start|>user\n<tool_response>\n");
      out.append(m.content);
      out.append("\n</tool_response><|im_end|>\n");
      continue;
    }
    const bool sys = is_system_role(m.role);
    out.append("<|im_start|>");
    out.append(sys ? "system" : m.role);
    out.append("\n");
    out.append(m.content);
    if (m.role == "assistant" && !m.tool_calls.empty()) {
      append_tool_calls_xml(out, m);
    }
    if (inject_tools && !injected && idx == 0 && sys) {
      if (!m.content.empty()) out.append("\n\n");
      out.append(tools_block);
      injected = true;
    }
    out.append("<|im_end|>\n");
  }
  out.append("<|im_start|>assistant\n");
  if (!enable_thinking) out.append("<think>\n\n</think>\n\n");
  return out;
}

std::string deepseek_effort_budget(const std::string& reasoning_effort) {
  std::string eff = lower_copy(reasoning_effort);
  while (!eff.empty() && std::isspace(static_cast<unsigned char>(eff.front()))) eff.erase(eff.begin());
  while (!eff.empty() && std::isspace(static_cast<unsigned char>(eff.back()))) eff.pop_back();
  if (eff == "minimal" || eff == "low") return "50";
  if (eff == "max") return "100";
  if (eff == "none" || eff == "medium" || eff == "high" || eff == "xhigh") return "75";
  if (!eff.empty()) {
    bool all_digits = true;
    for (char ch : eff) {
      if (ch < '0' || ch > '9') {
        all_digits = false;
        break;
      }
    }
    if (all_digits && eff.size() <= 4) {
      const long v = std::strtol(eff.c_str(), nullptr, 10);
      if (v >= 1 && v <= 100) return std::to_string(v);
    }
  }
  return "75";
}

std::string build_deepseek_tools_block(const std::vector<bf::anthropic::ToolDefinition>& tools,
                                       const std::string& tool_choice_type,
                                       const std::string& tool_choice_name) {
  std::string s;
  s += "## Tools\n\n"
       "You have access to a set of tools to help answer the user's question. You can invoke "
       "tools by writing a \"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>\" block like the "
       "following:\n\n"
       "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>\n"
       "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke name=\"$TOOL_NAME\">\n"
       "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter name=\"$PARAMETER_NAME\" "
       "string=\"true|false\">$PARAMETER_VALUE</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter>\n"
       "...\n"
       "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke>\n"
       "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke name=\"$TOOL_NAME2\">\n"
       "...\n"
       "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke>\n"
       "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>\n\n"
       "String parameters should be specified as is and set `string=\"true\"`. For all other "
       "types (numbers, booleans, arrays, objects), pass the value in JSON format and set "
       "`string=\"false\"`.\n\n"
       "If thinking_mode is enabled (triggered by <think>), you MUST output your complete "
       "reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
       "Otherwise, output directly after </think> with tool calls or final response.\n\n"
       "### Available Tool Schemas\n\n";
  for (size_t i = 0; i < tools.size(); ++i) {
    const auto& td = tools[i];
    if (i > 0) s.push_back('\n');
    s += "{\"name\":\"";
    s += bf::anthropic::json_escape(td.name);
    s += "\",\"description\":\"";
    s += bf::anthropic::json_escape(td.description);
    s += "\",\"parameters\":";
    s += td.input_schema_json.empty() ? "{}" : td.input_schema_json;
    s += "}";
  }
  s += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke "
       "tool calls.\n";
  if (tool_choice_type == "required" || tool_choice_type == "any") {
    s += "\n\nYou MUST call at least one of the provided tools.";
  } else if ((tool_choice_type == "function" || tool_choice_type == "tool") &&
             !tool_choice_name.empty()) {
    s += "\n\nYou MUST call the tool named \"" + tool_choice_name + "\".";
  }
  return s;
}

void append_dsml_tool_calls(std::string& out, const ChatMessage& m) {
  if (m.tool_calls.empty()) return;
  out.append("\n\n<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>\n");
  for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
    const OpenAiToolCall& tc = m.tool_calls[ti];
    if (ti > 0) out.push_back('\n');
    out.append("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke name=\"");
    out.append(tc.name);
    out.append("\">\n");

    const std::string& args = tc.arguments_json;
    Cursor c;
    c.s = args;
    c.i = 0;
    if (c.try_consume('{') && !c.try_consume('}')) {
      while (true) {
        std::string key;
        if (!c.parse_string(key) || !c.try_consume(':')) break;
        c.skip_ws();
        bool is_str = false;
        std::string val;
        if (c.i < c.s.size() && c.s[c.i] == '"') {
          is_str = true;
          if (!c.parse_string(val)) break;
        } else {
          const size_t vs = c.i;
          if (!c.skip_value()) break;
          val.assign(c.s.substr(vs, c.i - vs));
        }
        out.append("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter name=\"");
        out.append(key);
        out.append("\" string=\"");
        out.append(is_str ? "true" : "false");
        out.append("\">");
        out.append(val);
        out.append("</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter>\n");
        if (c.try_consume(',')) continue;
        c.try_consume('}');
        break;
      }
    }
    out.append("</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke>");
  }
  out.append("\n</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>");
}

std::string format_deepseek_chat(const std::vector<ChatMessage>& messages, bool enable_thinking,
                                 const std::vector<bf::anthropic::ToolDefinition>& tools,
                                 const std::string& tool_choice_type,
                                 const std::string& tool_choice_name,
                                 const std::string& reasoning_effort) {
  const bool inject_tools = !tools.empty() && tool_choice_type != "none";
  const std::string tools_block =
      inject_tools ? build_deepseek_tools_block(tools, tool_choice_type, tool_choice_name)
                   : std::string();
  const bool has_leading_sys = !messages.empty() && is_system_role(messages.front().role);

  const bool effective_drop = !inject_tools;
  size_t last_user = 0;
  bool has_last_user = false;
  for (size_t i = has_leading_sys ? 1 : 0; i < messages.size(); ++i) {
    const auto& mi = messages[i];
    if (mi.role == "user" || is_system_role(mi.role)) {
      last_user = i;
      has_last_user = true;
    }
  }

  std::string out = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
  if (enable_thinking || has_leading_sys || inject_tools) {
    out.append("<\xEF\xBD\x9C" "System\xEF\xBD\x9C>");
    if (enable_thinking) {
      out.append("Reasoning Effort: ");
      out.append(deepseek_effort_budget(reasoning_effort));
      out.append(" (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
    }
    if (has_leading_sys) {
      out.append(messages.front().content);
    }
    if (inject_tools) {
      if (has_leading_sys && !messages.front().content.empty()) out.append("\n\n");
      out.append(tools_block);
    }
  }

  std::vector<std::string> last_tool_ids;
  size_t idx = has_leading_sys ? 1 : 0;
  while (idx < messages.size()) {
    const ChatMessage& m = messages[idx];
    if (m.role == "tool") {
      size_t end_t = idx;
      while (end_t < messages.size() && messages[end_t].role == "tool") ++end_t;
      std::vector<size_t> order;
      order.reserve(end_t - idx);
      for (size_t k = idx; k < end_t; ++k) order.push_back(k);
      if (order.size() > 1 && !last_tool_ids.empty()) {
        auto rank_of = [&](size_t mi) -> size_t {
          const std::string& tid = messages[mi].tool_call_id;
          if (!tid.empty()) {
            for (size_t r = 0; r < last_tool_ids.size(); ++r) {
              if (last_tool_ids[r] == tid) return r;
            }
          }
          return last_tool_ids.size() + mi;
        };
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return rank_of(a) < rank_of(b); });
      }
      out.append("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>");
      for (size_t oi = 0; oi < order.size(); ++oi) {
        if (oi > 0) out.append("\n\n");
        out.append("<tool_result>");
        out.append(messages[order[oi]].content);
        out.append("</tool_result>");
      }
      idx = end_t;
      continue;
    }
    if (m.role == "assistant") {
      const bool keep_think =
          enable_thinking && (!effective_drop || (has_last_user && idx > last_user));
      out.append("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>");
      if (keep_think) {
        out.append("<think>");
        out.append(m.reasoning_content);
        out.append("</think>");
      } else {
        out.append("</think>");
      }
      out.append(m.content);
      last_tool_ids.clear();
      if (!m.tool_calls.empty()) {
        for (const auto& tc : m.tool_calls) last_tool_ids.push_back(tc.id);
        append_dsml_tool_calls(out, m);
      }
      out.append("<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>");
    } else {
      out.append("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>");
      out.append(m.content);
    }
    ++idx;
  }
  out.append("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>");
  out.append(enable_thinking ? "<think>" : "</think>");
  return out;
}

std::string inkling2_effort_str(bool enable_thinking, const std::string& reasoning_effort) {
  if (!enable_thinking) return "0";
  const std::string eff = lower_copy(reasoning_effort);
  if (eff == "none") return "0";
  if (eff == "minimal") return "0.1";
  if (eff == "low") return "0.2";
  if (eff == "medium") return "0.7";
  if (eff == "high") return "0.9";
  if (eff == "xhigh" || eff == "max") return "0.99";
  return "0.9";
}

std::string build_inkling2_tool_declare(const std::vector<bf::anthropic::ToolDefinition>& tools) {
  std::string out = "<|message_system|>tool_declare<|content_xml|>[";
  for (size_t i = 0; i < tools.size(); ++i) {
    const auto& td = tools[i];
    if (i > 0) out.push_back(',');
    out += "{\"description\":\"";
    out += bf::anthropic::json_escape(td.description);
    out += "\",\"name\":\"";
    out += bf::anthropic::json_escape(td.name);
    out += "\",\"parameters\":";
    out += td.input_schema_json.empty() ? "{}" : td.input_schema_json;
    out += ",\"type\":\"function\"}";
  }
  out += "]<|end_message|>";
  return out;
}

std::string format_inkling2_chat(const std::vector<ChatMessage>& msgs, bool enable_thinking,
                                 const std::vector<bf::anthropic::ToolDefinition>& tools,
                                 const std::string& tool_choice_type,
                                 const std::string& tool_choice_name,
                                 const std::string& reasoning_effort) {
  const bool inject_tools = !tools.empty() && tool_choice_type != "none";

  std::string out;
  if (inject_tools) {
    out.append(build_inkling2_tool_declare(tools));
    if (tool_choice_type == "required" || tool_choice_type == "any") {
      out.append("<|message_system|><|content_text|>You MUST call at least one of the declared "
                 "tools.<|end_message|>");
    } else if ((tool_choice_type == "function" || tool_choice_type == "tool") &&
               !tool_choice_name.empty()) {
      out.append("<|message_system|><|content_text|>You MUST call the tool named \"");
      out.append(tool_choice_name);
      out.append("\".<|end_message|>");
    }
  }

  bool effort_emitted = false;
  auto emit_effort = [&]() {
    out.append("<|message_system|><|content_text|>Thinking effort level: ");
    out.append(inkling2_effort_str(enable_thinking, reasoning_effort));
    out.append("<|end_message|>");
    effort_emitted = true;
  };
  auto resolve_tool_name = [&](size_t up_to, const ChatMessage& tm) -> std::string {
    if (!tm.name.empty()) return tm.name;
    if (!tm.tool_call_id.empty()) {
      for (size_t k = up_to; k > 0; --k) {
        const auto& prev = msgs[k - 1];
        if (prev.role == "assistant") {
          for (const auto& tc : prev.tool_calls) {
            if (tc.id == tm.tool_call_id && !tc.name.empty()) return tc.name;
          }
        }
      }
    }
    return {};
  };

  for (size_t idx = 0; idx < msgs.size(); ++idx) {
    const ChatMessage& m = msgs[idx];
    if (!effort_emitted && !is_system_role(m.role)) emit_effort();
    if (is_system_role(m.role)) {
      out.append("<|message_system|><|content_text|>");
      out.append(m.content);
      out.append("<|end_message|>");
    } else if (m.role == "assistant") {
      if (!m.content.empty() || m.tool_calls.empty()) {
        out.append("<|message_model|><|content_text|>");
        out.append(m.content);
        out.append("<|end_message|>");
      }
      for (const auto& tc : m.tool_calls) {
        out.append("<|message_model|>");
        out.append(tc.name);
        out.append("<|content_invoke_tool_json|>{\"name\":\"");
        out.append(bf::anthropic::json_escape(tc.name));
        out.append("\",\"args\":");
        out.append(tc.arguments_json.empty() ? "{}" : tc.arguments_json);
        out.append("}<|end_message|>");
      }
      out.append("<|content_model_end_sampling|>");
    } else if (m.role == "tool") {
      out.append("<|message_tool|>");
      out.append(resolve_tool_name(idx, m));
      out.append("<|content_text|>");
      out.append(m.content);
      out.append("<|end_message|>");
    } else {
      const std::string_view marker(kImageMarker);
      if (m.content.find(marker) != std::string::npos) {
        size_t pos = 0;
        while (pos < m.content.size()) {
          const size_t hit = m.content.find(marker, pos);
          if (hit == std::string::npos) {
            const std::string seg = m.content.substr(pos);
            if (!seg.empty()) {
              out.append("<|message_user|><|content_text|>");
              out.append(seg);
              out.append("<|end_message|>");
            }
            break;
          }
          if (hit > pos) {
            out.append("<|message_user|><|content_text|>");
            out.append(m.content, pos, hit - pos);
            out.append("<|end_message|>");
          }
          out.append("<|message_user|><|content_image|>");
          out.append(kImageMarker);
          out.append("<|end_message|>");
          pos = hit + marker.size();
        }
      } else {
        out.append("<|message_user|><|content_text|>");
        out.append(m.content);
        out.append("<|end_message|>");
      }
    }
  }
  if (!effort_emitted) emit_effort();
  if (!enable_thinking && !inject_tools) {
    out.append("<|message_model|><|content_text|>");
  }
  return out;
}

std::string glm5_effort_str(const std::string& reasoning_effort) {
  const std::string eff = lower_copy(reasoning_effort);
  if (eff == "minimal" || eff == "low") return "Low";
  if (eff == "medium") return "Medium";
  if (eff == "high") return "High";
  return "Max";
}

std::string build_glm5_tools_block(const std::vector<bf::anthropic::ToolDefinition>& tools,
                                   const std::string& tool_choice_type,
                                   const std::string& tool_choice_name) {
  std::string s;
  s += "\n# Tools\n\n"
       "You may call one or more functions to assist with the user query.\n\n"
       "You are provided with function signatures within <tools></tools> XML tags:\n"
       "<tools>\n";
  for (const auto& td : tools) {
    s += "{\"name\": \"";
    s += bf::anthropic::json_escape(td.name);
    s += "\", \"description\": \"";
    s += bf::anthropic::json_escape(td.description);
    s += "\", \"parameters\": ";
    s += td.input_schema_json.empty() ? "{}" : td.input_schema_json;
    s += "}\n";
  }
  s += "</tools>\n\n"
       "For each function call, output the function name and arguments within the following XML format:\n"
       "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
       "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>";
  if (tool_choice_type == "required" || tool_choice_type == "any") {
    s += "\n\nYou MUST call at least one of the provided tools.";
  } else if ((tool_choice_type == "function" || tool_choice_type == "tool") &&
             !tool_choice_name.empty()) {
    s += "\n\nYou MUST call the tool named \"" + tool_choice_name + "\".";
  }
  return s;
}

std::string format_glm5_chat(const std::vector<ChatMessage>& messages, bool enable_thinking,
                             const std::vector<bf::anthropic::ToolDefinition>& tools,
                             const std::string& tool_choice_type,
                             const std::string& tool_choice_name,
                             const std::string& reasoning_effort) {
  const bool inject_tools = !tools.empty() && tool_choice_type != "none";

  std::string out = "[gMASK]<sop><|system|>Reasoning Effort: " + glm5_effort_str(reasoning_effort);
  if (inject_tools) {
    out.append("<|system|>");
    out.append(build_glm5_tools_block(tools, tool_choice_type, tool_choice_name));
  }
  for (size_t idx = 0; idx < messages.size(); ++idx) {
    const auto& m = messages[idx];
    if (is_system_role(m.role)) {
      out.append("<|system|>");
      out.append(m.content);
    } else if (m.role == "assistant") {
      out.append("<|assistant|><think></think>");
      out.append(m.content);
      if (!m.tool_calls.empty()) {
        append_tool_calls_xml(out, m);
      }
    } else if (m.role == "tool") {
      out.append("<|observation|><tool_response>");
      out.append(m.content);
      out.append("</tool_response>");
    } else {
      out.append("<|user|>");
      out.append(m.content);
    }
  }
  out.append("<|assistant|><think>");
  if (!enable_thinking) {
    out.append("</think>");
  }
  return out;
}

bool use_glm5_template() {
  if (g_opt.chat_template == ChatTemplate::Glm5) return true;
  if (g_opt.chat_template != ChatTemplate::Auto) return false;
  const std::string low = lower_copy(g_opt.model_name);
  return low.find("glm") != std::string::npos;
}

bool use_inkling2_template() {
  if (g_opt.chat_template == ChatTemplate::Inkling2) return true;
  if (g_opt.chat_template != ChatTemplate::Auto) return false;
  const std::string low = lower_copy(g_opt.model_name);
  return low.find("inkling") != std::string::npos;
}

bool use_deepseek_template() {
  if (g_opt.chat_template == ChatTemplate::DeepSeek) return true;
  if (g_opt.chat_template != ChatTemplate::Auto) return false;
  const std::string low = lower_copy(g_opt.model_name);
  return low.find("deepseek") != std::string::npos || low.find("dsv4") != std::string::npos;
}

std::string prompt_from_request(const ChatRequest& req) {
  if (req.has_messages) {
    if (use_glm5_template()) {
      return format_glm5_chat(req.messages, req.enable_thinking, req.tools, req.tool_choice_type,
                              req.tool_choice_name, req.reasoning_effort);
    }
    if (use_inkling2_template()) {
      return format_inkling2_chat(req.messages, req.enable_thinking, req.tools,
                                  req.tool_choice_type, req.tool_choice_name,
                                  req.reasoning_effort);
    }
    if (use_deepseek_template()) {
      return format_deepseek_chat(req.messages, req.enable_thinking, req.tools,
                                  req.tool_choice_type, req.tool_choice_name,
                                  req.reasoning_effort);
    }
    return format_qwen4_chatml(req.messages, req.enable_thinking, req.tools, req.tool_choice_type,
                               req.tool_choice_name);
  }
  if (req.prompt.has_value()) return *req.prompt;
  if (req.content.has_value()) return *req.content;
  return {};
}

std::string prompt_from_anthropic_request(const bf::anthropic::AnthropicRequest& areq,
                                          bool* starts_in_think) {
  if (!use_glm5_template() && !use_inkling2_template() && !use_deepseek_template()) {
    return bf::anthropic::build_qwen4_prompt(areq, starts_in_think);
  }
  ChatRequest creq;
  creq.has_messages = true;
  creq.enable_thinking = areq.thinking.enabled;
  creq.tools = areq.tools;
  creq.tool_choice_type = areq.tool_choice.type;
  creq.tool_choice_name = areq.tool_choice.name;
  if (!areq.system.empty()) {
    ChatMessage sys;
    sys.role = "system";
    sys.content = areq.system;
    creq.messages.push_back(std::move(sys));
  }
  for (const auto& m : areq.messages) {
    if (m.role == "user") {
      std::string user_text;
      auto flush_user = [&]() {
        if (!user_text.empty()) {
          ChatMessage cm;
          cm.role = "user";
          cm.content = std::move(user_text);
          user_text.clear();
          creq.messages.push_back(std::move(cm));
        }
      };
      for (const auto& blk : m.content) {
        if (blk.type == "text") {
          if (!user_text.empty() && !blk.text.empty()) user_text.push_back('\n');
          user_text += blk.text;
        } else if (blk.type == "image" && !blk.image_bytes.empty()) {
          if (!user_text.empty()) user_text.push_back('\n');
          user_text += kImageMarker;
        } else if (blk.type == "tool_result") {
          flush_user();
          ChatMessage tm;
          tm.role = "tool";
          tm.tool_call_id = blk.tool_use_id;
          tm.content = blk.is_error ? ("[ERROR] " + blk.text) : blk.text;
          creq.messages.push_back(std::move(tm));
        }
      }
      flush_user();
    } else {
      ChatMessage am;
      am.role = "assistant";
      for (const auto& blk : m.content) {
        if (blk.type == "text") {
          am.content += blk.text;
        } else if (blk.type == "tool_use") {
          OpenAiToolCall tc;
          tc.id = blk.id;
          tc.name = blk.name;
          tc.arguments_json = blk.input_json.empty() ? "{}" : blk.input_json;
          am.tool_calls.push_back(std::move(tc));
        }
      }
      creq.messages.push_back(std::move(am));
    }
  }
  if (starts_in_think != nullptr) {
    *starts_in_think =
        areq.thinking.enabled && (use_glm5_template() || use_deepseek_template());
  }
  return prompt_from_request(creq);
}

uint32_t request_max_tokens(const ChatRequest& req) {
  if (!req.has_max_tokens || req.max_tokens <= 0) return 4096u;
  if (req.max_tokens > static_cast<int64_t>(UINT32_MAX)) return UINT32_MAX;
  return static_cast<uint32_t>(req.max_tokens);
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
  std::map<std::string, std::string> headers;
};

bool read_http(int fd, HttpRequest& req) {
  std::string buf;
  char chunk[4096];
  size_t hend = std::string::npos;
  while (hend == std::string::npos) {
    const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
    if (n <= 0) return false;
    buf.append(chunk, static_cast<size_t>(n));
    hend = buf.find("\r\n\r\n");
    if (buf.size() > (1u << 20)) return false;
  }
  std::istringstream head(buf.substr(0, hend));
  std::string line;
  std::getline(head, line);
  {
    std::istringstream first(line);
    first >> req.method >> req.path;
  }
  const auto cut = req.path.find_first_of("?#");
  if (cut != std::string::npos) req.path.resize(cut);
  while (std::getline(head, line) && !line.empty() && line != "\r") {
    auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string k = lower_copy(line.substr(0, colon));
    std::string v = line.substr(colon + 1);
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
    while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ' || v.back() == '\t')) {
      v.pop_back();
    }
    req.headers[std::move(k)] = std::move(v);
  }
  size_t clen = 0;
  if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
    try {
      clen = static_cast<size_t>(std::stoull(it->second));
    } catch (...) {
      return false;
    }
  }
  if (clen > (64u << 20)) return false;
  if (auto it = req.headers.find("expect"); it != req.headers.end()) {
    if (lower_copy(it->second).find("100-continue") != std::string::npos) {
      static constexpr char kCont[] = "HTTP/1.1 100 Continue\r\n\r\n";
      (void)::send(fd, kCont, sizeof(kCont) - 1, 0);
    }
  }
  const size_t bstart = hend + 4;
  if (bstart + clen > buf.capacity()) {
    buf.reserve(bstart + clen);
  }
  while (buf.size() - bstart < clen) {
    const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
    if (n <= 0) return false;
    buf.append(chunk, static_cast<size_t>(n));
  }
  req.body = buf.substr(bstart, clen);
  return true;
}

std::string header_get(const HttpRequest& req, const std::string& key) {
  auto it = req.headers.find(key);
  if (it == req.headers.end()) return {};
  return it->second;
}

std::string fmt_double(double v) {
  if (!(v >= 0.0) || v > 1.0e15) v = 0.0;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.3f", v);
  return buf;
}

std::string metrics_json(std::vector<std::unique_ptr<WorkerEndpoint>>& workers) {
  double p50 = 0;
  double p99 = 0;
  g_ttft.percentiles(p50, p99);
  std::ostringstream o;
  o << "{\"total_requests\":" << g_total.load(std::memory_order_relaxed)
    << ",\"active_requests\":" << g_active.load(std::memory_order_relaxed)
    << ",\"completed_requests\":" << g_completed.load(std::memory_order_relaxed)
    << ",\"failed_requests\":" << g_failed.load(std::memory_order_relaxed)
    << ",\"workers\":[";
  for (size_t i = 0; i < workers.size(); ++i) {
    if (i != 0) o << ',';
    WorkerEndpoint& w = *workers[i];
    double ewma = 0;
    {
      std::lock_guard<std::mutex> lock(w.stat_mu);
      ewma = w.ewma_tps;
    }
    o << "{\"addr\":\"" << json_escape(w.addr) << "\""
      << ",\"healthy\":" << (w.healthy.load(std::memory_order_relaxed) ? "true" : "false")
      << ",\"active_slots\":" << w.active_slots.load(std::memory_order_relaxed)
      << ",\"ewma_tps\":" << fmt_double(ewma)
      << ",\"routed_requests\":" << w.routed_requests.load(std::memory_order_relaxed) << "}";
  }
  o << "],\"ttft_p50_ms\":" << fmt_double(p50) << ",\"ttft_p99_ms\":" << fmt_double(p99) << "}";
  return o.str();
}

// Picks a worker and reserves one active slot. session_hash % healthy_workers
// when every worker is healthy is the same index as session_hash % N.
WorkerEndpoint* admit_worker(std::vector<std::unique_ptr<WorkerEndpoint>>& workers, uint32_t shash) {
  std::lock_guard<std::mutex> lock(g_route_mu);
  if (workers.empty()) return nullptr;

  std::vector<size_t> ids;
  ids.reserve(workers.size());
  for (size_t i = 0; i < workers.size(); ++i) {
    if (workers[i]->healthy.load(std::memory_order_relaxed)) ids.push_back(i);
  }
  if (ids.empty()) {
    for (size_t i = 0; i < workers.size(); ++i) ids.push_back(i);
  }

  auto less_loaded = [&](size_t a, size_t b) {
    const uint64_t as = workers[a]->active_slots.load(std::memory_order_relaxed);
    const uint64_t bs = workers[b]->active_slots.load(std::memory_order_relaxed);
    if (as != bs) return as < bs;
    const uint64_t ar = workers[a]->routed_requests.load(std::memory_order_relaxed);
    const uint64_t br = workers[b]->routed_requests.load(std::memory_order_relaxed);
    if (ar != br) return ar < br;
    return a < b;
  };

  size_t chosen = ids[0];
  if (g_opt.routing == Routing::LeastLoaded) {
    for (size_t i : ids) {
      if (less_loaded(i, chosen)) chosen = i;
    }
  } else {
    const size_t sticky = ids[bf::pick_worker(shash, ids.size())];
    chosen = sticky;
    const uint64_t sticky_slots = workers[sticky]->active_slots.load(std::memory_order_relaxed);
    if (g_opt.spillover_slots > 0 && sticky_slots >= g_opt.spillover_slots) {
      size_t least = ids[0];
      for (size_t i : ids) {
        if (less_loaded(i, least)) least = i;
      }
      const uint64_t least_slots = workers[least]->active_slots.load(std::memory_order_relaxed);
      if (least_slots < sticky_slots) chosen = least;
    }
  }

  WorkerEndpoint* w = workers[chosen].get();
  w->active_slots.fetch_add(1, std::memory_order_relaxed);
  w->routed_requests.fetch_add(1, std::memory_order_relaxed);
  g_total.fetch_add(1, std::memory_order_relaxed);
  g_active.fetch_add(1, std::memory_order_relaxed);
  return w;
}

void probe_heartbeat(WorkerEndpoint& w) {
  std::lock_guard<std::mutex> lock(w.probe_mu);
  if (!w.probe.is_open()) {
    w.probe = bf::TcpTransport::connect(w.host, w.port);
    if (!w.probe.is_open()) return;
  }
  bf::FrameHeader hdr{};
  hdr.opcode = bf::Opcode::Heartbeat;
  hdr.flags = bf::wire_flags::kHeartbeat;
  if (!w.probe.send_frame(hdr, nullptr, 0)) {
    w.probe.close();
    return;
  }
  bf::Frame frame;
  if (!w.probe.recv_frame(frame)) {
    w.probe.close();
    return;
  }
  if (frame.header.opcode != bf::Opcode::Heartbeat || frame.payload.size() < 8) return;
  w.healthy.store(true, std::memory_order_relaxed);
  const uint32_t tps_x10 = bf::read_u32_le(frame.payload.data() + 4);
  note_ewma(w, static_cast<double>(tps_x10) / 10.0);
}

void heartbeat_loop(std::vector<std::unique_ptr<WorkerEndpoint>>& workers) {
  while (true) {
    for (auto& w : workers) probe_heartbeat(*w);
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}

bool append_worker(std::vector<std::unique_ptr<WorkerEndpoint>>& workers, const std::string& spec) {
  std::string host;
  uint16_t port = 9110;
  const auto colon = spec.rfind(':');
  if (colon == std::string::npos) {
    host = spec;
  } else {
    host = spec.substr(0, colon);
    port = static_cast<uint16_t>(std::atoi(spec.c_str() + colon + 1));
  }
  if (host.empty() || port == 0) return false;
  workers.push_back(std::make_unique<WorkerEndpoint>(std::move(host), port));
  return true;
}

bool load_workers_file(const std::string& path, std::vector<std::unique_ptr<WorkerEndpoint>>& workers) {
  std::ifstream in(path);
  if (!in) {
    std::cerr << "blackfold-router: cannot read workers file " << path << "\n";
    return false;
  }
  std::string line;
  int lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    const auto hash = line.find('#');
    if (hash != std::string::npos) line.erase(hash);
    size_t b = 0;
    while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
    size_t e = line.size();
    while (e > b && std::isspace(static_cast<unsigned char>(line[e - 1]))) --e;
    if (e <= b) continue;
    if (!append_worker(workers, line.substr(b, e - b))) {
      std::cerr << "blackfold-router: bad worker spec " << path << ":" << lineno << "\n";
      return false;
    }
  }
  return true;
}

void raise_nofile() {
  rlimit rl{};
  if (::getrlimit(RLIMIT_NOFILE, &rl) != 0) return;
  rlim_t want = 65536;
  if (rl.rlim_max != RLIM_INFINITY && want > rl.rlim_max) want = rl.rlim_max;
  if (rl.rlim_cur >= want) return;
  rl.rlim_cur = want;
  if (::setrlimit(RLIMIT_NOFILE, &rl) != 0) {
    std::perror("blackfold-router setrlimit(NOFILE)");
  }
}

void build_req_payload(const std::string& prompt,
                       const std::vector<std::vector<uint8_t>>& images,
                       uint32_t max_tokens,
                       bool enable_thinking,
                       const bf::SamplingWireHeader* sampling,
                       const bf::SteeringWireHeader* steering,
                       std::vector<uint8_t>& frame_buf,
                       const uint8_t*& payload_ptr,
                       size_t& payload_len) {
  const size_t samp_bytes = (sampling != nullptr) ? bf::kSamplingHeaderBytes : 0u;
  const size_t steer_bytes = (steering != nullptr) ? bf::kSteeringHeaderBytes : 0u;
  const size_t prefix_bytes = samp_bytes + steer_bytes;
  if (prefix_bytes == 0u && images.empty()) {
    payload_ptr = reinterpret_cast<const uint8_t*>(prompt.data());
    payload_len = prompt.size();
    return;
  }
  if (images.empty()) {
    frame_buf.resize(prefix_bytes + prompt.size());
    size_t off = 0;
    if (sampling != nullptr) {
      const auto sh = bf::encode_sampling_header(*sampling);
      std::memcpy(frame_buf.data() + off, sh.data(), sh.size());
      off += sh.size();
    }
    if (steering != nullptr) {
      const auto st = bf::encode_steering_header(*steering);
      std::memcpy(frame_buf.data() + off, st.data(), st.size());
      off += st.size();
    }
    if (!prompt.empty()) {
      std::memcpy(frame_buf.data() + off, prompt.data(), prompt.size());
    }
    payload_ptr = frame_buf.data();
    payload_len = frame_buf.size();
    return;
  }
  size_t total = prefix_bytes + 16 + prompt.size();
  for (const auto& img : images) total += 4 + img.size();
  frame_buf.resize(total);
  size_t off = 0;
  if (sampling != nullptr) {
    const auto sh = bf::encode_sampling_header(*sampling);
    std::memcpy(frame_buf.data() + off, sh.data(), sh.size());
    off += sh.size();
  }
  if (steering != nullptr) {
    const auto st = bf::encode_steering_header(*steering);
    std::memcpy(frame_buf.data() + off, st.data(), st.size());
    off += st.size();
  }
  uint8_t* p = frame_buf.data() + off;
  p[0] = 'B';
  p[1] = 'F';
  p[2] = 'R';
  p[3] = '2';
  bf::write_u32_le(p + 4, max_tokens);
  bf::write_u16_le(p + 8, enable_thinking ? bf::wire_flags::kReasoning : 0);
  bf::write_u16_le(p + 10, static_cast<uint16_t>(images.size()));
  bf::write_u32_le(p + 12, static_cast<uint32_t>(prompt.size()));
  off += 16;
  if (!prompt.empty()) {
    std::memcpy(frame_buf.data() + off, prompt.data(), prompt.size());
    off += prompt.size();
  }
  for (const auto& img : images) {
    bf::write_u32_le(frame_buf.data() + off, static_cast<uint32_t>(img.size()));
    off += 4;
    if (!img.empty()) {
      std::memcpy(frame_buf.data() + off, img.data(), img.size());
      off += img.size();
    }
  }
  payload_ptr = frame_buf.data();
  payload_len = frame_buf.size();
}

void build_token_ids_req_payload(const std::vector<uint32_t>& prompt_ids,
                                 const bf::SamplingWireHeader* sampling,
                                 const bf::SteeringWireHeader* steering,
                                 std::vector<uint8_t>& frame_buf,
                                 const uint8_t*& payload_ptr,
                                 size_t& payload_len) {
  const size_t samp_bytes = (sampling != nullptr) ? bf::kSamplingHeaderBytes : 0u;
  const size_t steer_bytes = (steering != nullptr) ? bf::kSteeringHeaderBytes : 0u;
  const size_t ids_bytes = prompt_ids.size() * 4u;
  frame_buf.resize(samp_bytes + steer_bytes + ids_bytes);
  size_t off = 0;
  if (sampling != nullptr) {
    const auto sh = bf::encode_sampling_header(*sampling);
    std::memcpy(frame_buf.data() + off, sh.data(), sh.size());
    off += sh.size();
  }
  if (steering != nullptr) {
    const auto st = bf::encode_steering_header(*steering);
    std::memcpy(frame_buf.data() + off, st.data(), st.size());
    off += st.size();
  }
  for (uint32_t id : prompt_ids) {
    bf::write_u32_le(frame_buf.data() + off, id);
    off += 4u;
  }
  payload_ptr = frame_buf.data();
  payload_len = frame_buf.size();
}

std::string format_usage_json(unsigned long long prompt_tokens,
                              unsigned long long completion_tokens,
                              bool has_cached_tokens,
                              unsigned long long cached_tokens) {
  const unsigned long long total = prompt_tokens + completion_tokens;
  std::string s = ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
                  ",\"completion_tokens\":" + std::to_string(completion_tokens) +
                  ",\"total_tokens\":" + std::to_string(total);
  if (has_cached_tokens) {
    s += ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tokens) + "}";
  }
  s += "}";
  return s;
}

class StopSequenceFilter {
 public:
  explicit StopSequenceFilter(const std::vector<std::string>& stops) {
    for (const std::string& s : stops) {
      if (!s.empty()) stops_.push_back(s);
    }
  }

  bool active() const noexcept { return !stops_.empty(); }
  bool stopped() const noexcept { return stopped_; }
  const std::string& matched() const noexcept { return matched_; }

  std::vector<bf::StreamEvent> push(const std::vector<bf::StreamEvent>& in) {
    if (!active()) return in;
    std::vector<bf::StreamEvent> out;
    for (const bf::StreamEvent& ev : in) {
      if (stopped_) break;
      if (ev.type != bf::StreamEventType::TextDelta) {
        flush_hold(out);
        out.push_back(ev);
        continue;
      }
      hold_.append(ev.text);
      size_t best_pos = std::string::npos;
      size_t best_idx = 0;
      for (size_t i = 0; i < stops_.size(); ++i) {
        const size_t p = hold_.find(stops_[i]);
        if (p != std::string::npos &&
            (best_pos == std::string::npos || p < best_pos ||
             (p == best_pos && stops_[i].size() > stops_[best_idx].size()))) {
          best_pos = p;
          best_idx = i;
        }
      }
      if (best_pos != std::string::npos) {
        if (best_pos > 0) emit_text(out, hold_.substr(0, best_pos));
        matched_ = stops_[best_idx];
        stopped_ = true;
        hold_.clear();
        break;
      }
      size_t keep = 0;
      for (const std::string& st : stops_) {
        const size_t max_k = std::min(hold_.size(), st.size() - 1);
        for (size_t k = max_k; k > keep; --k) {
          if (hold_.compare(hold_.size() - k, k, st, 0, k) == 0) {
            keep = k;
            break;
          }
        }
      }
      if (hold_.size() > keep) {
        const size_t emit_len = hold_.size() - keep;
        emit_text(out, hold_.substr(0, emit_len));
        hold_.erase(0, emit_len);
      }
    }
    return out;
  }

  std::vector<bf::StreamEvent> flush() {
    std::vector<bf::StreamEvent> out;
    if (!stopped_) flush_hold(out);
    return out;
  }

 private:
  static void emit_text(std::vector<bf::StreamEvent>& out, std::string text) {
    if (text.empty()) return;
    if (!out.empty() && out.back().type == bf::StreamEventType::TextDelta) {
      out.back().text += text;
      return;
    }
    bf::StreamEvent ev;
    ev.type = bf::StreamEventType::TextDelta;
    ev.text = std::move(text);
    out.push_back(std::move(ev));
  }

  void flush_hold(std::vector<bf::StreamEvent>& out) {
    if (!hold_.empty()) {
      emit_text(out, std::move(hold_));
      hold_.clear();
    }
  }

  std::vector<std::string> stops_;
  std::string hold_;
  std::string matched_;
  bool stopped_ = false;
};

void send_cancel_frame(bf::TcpTransport& conn, uint64_t rid) {
  bf::FrameHeader cancel{};
  cancel.opcode = bf::Opcode::Cancel;
  cancel.flags = bf::wire_flags::kCancel;
  cancel.req_id = rid;
  conn.send_frame(cancel, nullptr, 0);
}

void handle_anthropic_messages(int fd, const HttpRequest& req,
                               std::vector<std::unique_ptr<WorkerEndpoint>>& workers) {
  bf::anthropic::AnthropicRequest areq;
  std::string perr;
  if (!bf::anthropic::parse_messages_request(req.body, areq, perr)) {
    send_http(fd, 400, "application/json",
              bf::anthropic::format_error_response("invalid_request_error",
                                                   perr.empty() ? "invalid request" : perr));
    ::close(fd);
    return;
  }
  if (workers.empty()) {
    g_total.fetch_add(1, std::memory_order_relaxed);
    g_failed.fetch_add(1, std::memory_order_relaxed);
    send_http(fd, 503, "application/json",
              bf::anthropic::format_error_response("overloaded_error", "no workers available"));
    ::close(fd);
    return;
  }

  bool starts_in_think = false;
  const std::string prompt = prompt_from_anthropic_request(areq, &starts_in_think);
  const bf::SamplingWireHeader sampling = areq.to_sampling_header();
  const bool has_sampling =
      (sampling.temperature > 0.0f || sampling.top_p < 1.0f || sampling.top_k > 0 ||
       sampling.presence_penalty != 0.0f || sampling.seed != 0);
  const std::string model = areq.model.empty() ? g_opt.model_name : areq.model;
  const uint32_t max_tokens =
      (areq.has_max_tokens && areq.max_tokens > 0)
          ? static_cast<uint32_t>(std::min<int64_t>(areq.max_tokens, UINT32_MAX))
          : 4096u;

  bf::SteeringWireHeader steering{};
  const bool has_steering = lookup_steering_alias(model, steering);
  std::vector<uint8_t> frame_buf;
  const uint8_t* payload_ptr = nullptr;
  size_t payload_len = 0;
  build_req_payload(prompt, areq.images, max_tokens, areq.thinking.enabled,
                    has_sampling ? &sampling : nullptr, has_steering ? &steering : nullptr,
                    frame_buf, payload_ptr, payload_len);
  if (payload_len > bf::kMaxFramePayloadBytes) {
    send_http(fd, 413, "application/json",
              bf::anthropic::format_error_response(
                  "request_too_large", "request payload exceeds 16 MiB wire limit"));
    ::close(fd);
    return;
  }

  const std::string session_hdr = header_get(req, "x-session-id");
  const std::string session_key = !session_hdr.empty()
                                      ? session_hdr
                                      : prompt.substr(0, std::min<size_t>(prompt.size(), 256));
  uint32_t shash = bf::session_hash_fnv1a(session_key);
  if (has_steering) shash ^= (0x9E3779B9u ^ (steering.profile_id + 1u));
  WorkerEndpoint* worker = admit_worker(workers, shash);
  if (worker == nullptr) {
    g_total.fetch_add(1, std::memory_order_relaxed);
    g_failed.fetch_add(1, std::memory_order_relaxed);
    send_http(fd, 503, "application/json",
              bf::anthropic::format_error_response("overloaded_error", "no workers available"));
    ::close(fd);
    return;
  }
  Admission acct(worker);

  const uint64_t rid = g_req_id.fetch_add(1, std::memory_order_relaxed);
  const std::string msg_id = "msg_bf_" + boot_nonce() + "_" + std::to_string(rid);
  const std::string tool_prefix = "toolu_bf_" + boot_nonce() + "_" + std::to_string(rid) + "_";
  const int input_tokens = bf::anthropic::estimate_token_count(prompt);

  bf::FrameHeader hdr{};
  hdr.opcode = bf::Opcode::Req;
  hdr.flags = bf::wire_flags::kText;
  if (areq.thinking.enabled) {
    hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kReasoning);
  }
  if (has_sampling) {
    hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kSampling);
  }
  if (has_steering) {
    hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kSteering);
  }
  hdr.req_id = rid;
  hdr.session_hash = shash;
  hdr.seq = max_tokens;
  hdr.deadline_ms = 200;

  const auto t0 = std::chrono::steady_clock::now();
  bf::TcpTransport conn = worker->checkout();
  Recycle recycle;
  recycle.w = worker;
  recycle.conn = &conn;

  auto record_ttft = [&](bool have_first, std::chrono::steady_clock::time_point t_first) {
    if (!have_first) return;
    const double ms = std::chrono::duration<double, std::milli>(t_first - t0).count();
    g_ttft.push(ms);
  };

  if (!conn.is_open() || !conn.send_frame(hdr, payload_ptr, payload_len)) {
    conn = bf::TcpTransport::connect(worker->host, worker->port, WorkerEndpoint::req_tcp_opts());
    if (!conn.is_open() || !conn.send_frame(hdr, payload_ptr, payload_len)) {
      worker->healthy.store(false, std::memory_order_relaxed);
      send_http(fd, 503, "application/json",
                bf::anthropic::format_error_response("overloaded_error", "worker unavailable"));
      ::close(fd);
      return;
    }
  }
  worker->healthy.store(true, std::memory_order_relaxed);

  const bool parse_tools = !areq.tools.empty() && areq.tool_choice.type != "none";
  bf::Utf8StreamBuffer utf8_buf;
  bf::StreamTagParser parser(starts_in_think, tool_prefix, parse_tools);
  StopSequenceFilter stop_filter(areq.stop_sequences);

  if (areq.stream) {
    bf::anthropic::AnthropicSseEncoder sse(msg_id, model, input_tokens);
    const std::string sse_head =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nConnection: close\r\n\r\n" +
        sse.start();
    if (!write_all(fd, sse_head.data(), sse_head.size())) {
      send_cancel_frame(conn, rid);
      ::close(fd);
      return;
    }

    unsigned long long output_tokens = 0;
    bool client_ok = true;
    bool synced = false;
    bool saw_err = false;
    bool have_first = false;
    auto t_first = t0;
    bf::Frame frame;
    while (conn.recv_frame(frame)) {
      if (frame.header.opcode == bf::Opcode::Tick) {
        const std::string ping_sse = sse.ping();
        if (!write_all(fd, ping_sse.data(), ping_sse.size())) {
          client_ok = false;
          send_cancel_frame(conn, rid);
          break;
        }
        continue;
      }
      if (frame.header.opcode == bf::Opcode::Token) {
        if (!have_first) {
          t_first = std::chrono::steady_clock::now();
          have_first = true;
        }
        ++output_tokens;
        const std::string_view piece(reinterpret_cast<const char*>(frame.payload.data()),
                                     frame.payload.size());
        const std::string utf8_ready = utf8_buf.feed(piece);
        if (!utf8_ready.empty()) {
          const auto evs = stop_filter.push(parser.feed(utf8_ready));
          const std::string out_sse = sse.push_events(evs);
          if (!out_sse.empty() && !write_all(fd, out_sse.data(), out_sse.size())) {
            client_ok = false;
            send_cancel_frame(conn, rid);
            break;
          }
          if (stop_filter.stopped()) {
            send_cancel_frame(conn, rid);
            break;
          }
        }
      } else if (frame.header.opcode == bf::Opcode::Eos) {
        synced = true;
        break;
      } else if (frame.header.opcode == bf::Opcode::Err) {
        saw_err = true;
        synced = true;
        const std::string msg(reinterpret_cast<const char*>(frame.payload.data()),
                              frame.payload.size());
        const std::string err_sse =
            sse.error_event("api_error", msg.empty() ? "worker error" : msg);
        write_all(fd, err_sse.data(), err_sse.size());
        break;
      } else {
        break;
      }
    }

    if (client_ok && !saw_err) {
      if (!synced && !stop_filter.stopped()) {
        saw_err = true;
        const std::string err_sse =
            sse.error_event("api_error", "worker disconnected or timed out");
        write_all(fd, err_sse.data(), err_sse.size());
      } else {
        if (!stop_filter.stopped()) {
          std::string tail_sse;
          const std::string utf8_tail = utf8_buf.finish();
          if (!utf8_tail.empty()) {
            tail_sse += sse.push_events(stop_filter.push(parser.feed(utf8_tail)));
          }
          if (!stop_filter.stopped()) {
            const auto tail1 = stop_filter.push(parser.finish());
            tail_sse += sse.push_events(tail1);
            const auto tail2 = stop_filter.flush();
            tail_sse += sse.push_events(tail2);
          }
          if (!tail_sse.empty()) {
            client_ok = write_all(fd, tail_sse.data(), tail_sse.size());
          }
        }
        if (client_ok) {
          std::string_view stop_reason;
          std::string_view stop_seq;
          if (stop_filter.stopped()) {
            stop_reason = "stop_sequence";
            stop_seq = stop_filter.matched();
          } else if (output_tokens >= static_cast<unsigned long long>(max_tokens)) {
            stop_reason = "max_tokens";
          }
          const std::string fin =
              sse.finish(static_cast<int>(output_tokens), stop_reason, stop_seq);
          write_all(fd, fin.data(), fin.size());
        }
      }
    }
    record_ttft(have_first, t_first);
    recycle.reuse = synced && !stop_filter.stopped() && conn.is_open() && client_ok;
    acct.finish(!saw_err && (synced || stop_filter.stopped()));
    ::close(fd);
    return;
  }

  std::vector<bf::StreamEvent> all_events;
  std::string err_msg;
  bool failed = false;
  bool synced = false;
  bool have_first = false;
  auto t_first = t0;
  unsigned long long output_tokens = 0;
  bf::Frame frame;
  while (conn.recv_frame(frame)) {
    if (frame.header.opcode == bf::Opcode::Tick) continue;
    if (frame.header.opcode == bf::Opcode::Token) {
      if (!have_first) {
        t_first = std::chrono::steady_clock::now();
        have_first = true;
      }
      ++output_tokens;
      const std::string_view piece(reinterpret_cast<const char*>(frame.payload.data()),
                                   frame.payload.size());
      const std::string utf8_ready = utf8_buf.feed(piece);
      if (!utf8_ready.empty()) {
        auto evs = stop_filter.push(parser.feed(utf8_ready));
        all_events.insert(all_events.end(), std::make_move_iterator(evs.begin()),
                          std::make_move_iterator(evs.end()));
        if (stop_filter.stopped()) {
          send_cancel_frame(conn, rid);
          break;
        }
      }
    } else if (frame.header.opcode == bf::Opcode::Eos) {
      synced = true;
      break;
    } else if (frame.header.opcode == bf::Opcode::Err) {
      failed = true;
      synced = true;
      err_msg.assign(reinterpret_cast<const char*>(frame.payload.data()), frame.payload.size());
      break;
    } else {
      break;
    }
  }
  record_ttft(have_first, t_first);
  recycle.reuse = synced && !stop_filter.stopped() && conn.is_open();
  if (failed || (!synced && !stop_filter.stopped())) {
    send_http(fd, 502, "application/json",
              bf::anthropic::format_error_response(
                  "api_error",
                  err_msg.empty()
                      ? (failed ? "worker error" : "worker disconnected or timed out")
                      : err_msg));
    acct.finish(false);
    ::close(fd);
    return;
  }
  if (!stop_filter.stopped()) {
    const std::string utf8_tail = utf8_buf.finish();
    if (!utf8_tail.empty()) {
      auto tail0 = stop_filter.push(parser.feed(utf8_tail));
      all_events.insert(all_events.end(), std::make_move_iterator(tail0.begin()),
                        std::make_move_iterator(tail0.end()));
    }
    if (!stop_filter.stopped()) {
      auto tail1 = stop_filter.push(parser.finish());
      all_events.insert(all_events.end(), std::make_move_iterator(tail1.begin()),
                        std::make_move_iterator(tail1.end()));
      auto tail2 = stop_filter.flush();
      all_events.insert(all_events.end(), std::make_move_iterator(tail2.begin()),
                        std::make_move_iterator(tail2.end()));
    }
  }
  std::string_view stop_reason;
  std::string_view stop_seq;
  if (stop_filter.stopped()) {
    stop_reason = "stop_sequence";
    stop_seq = stop_filter.matched();
  } else if (output_tokens >= static_cast<unsigned long long>(max_tokens)) {
    stop_reason = "max_tokens";
  }
  const std::string resp = bf::anthropic::format_messages_response(
      msg_id, model, all_events, input_tokens, static_cast<int>(output_tokens), stop_reason,
      stop_seq);
  send_http(fd, 200, "application/json", resp);
  acct.finish(true);
  ::close(fd);
}

void handle_openai_completions(int fd, const HttpRequest& req,
                               std::vector<std::unique_ptr<WorkerEndpoint>>& workers) {
  ChatRequest creq;
  std::string perr;
  if (!parse_chat_request(req.body, creq, perr)) {
    send_http(fd, 400, "application/json",
              "{\"error\":\"" + json_escape(perr.empty() ? "bad json" : perr) + "\"}");
    ::close(fd);
    return;
  }
  if (workers.empty()) {
    g_total.fetch_add(1, std::memory_order_relaxed);
    g_failed.fetch_add(1, std::memory_order_relaxed);
    send_http(fd, 503, "application/json", "{\"error\":\"no workers\"}");
    ::close(fd);
    return;
  }

  const std::string model = creq.model.empty() ? g_opt.model_name : creq.model;
  const std::string prompt =
      creq.prompt.has_value() ? *creq.prompt
                              : (creq.content.has_value() ? *creq.content : std::string());
  if (creq.has_prompt_ids && creq.prompt_ids.empty()) {
    send_http(fd, 400, "application/json", "{\"error\":\"empty prompt\"}");
    ::close(fd);
    return;
  }
  const uint32_t max_tokens = request_max_tokens(creq);
  const bool want_prompt_logprobs =
      (creq.echo && creq.logprobs > 0) || (creq.prompt_logprobs >= 0);

  bf::SamplingWireHeader sampling{};
  if (creq.has_temperature && std::isfinite(creq.temperature) && creq.temperature > 0.0f) {
    sampling.temperature = std::min(creq.temperature, 10.0f);
  }
  if (creq.has_top_p && std::isfinite(creq.top_p) && creq.top_p > 0.0f && creq.top_p <= 1.0f) {
    sampling.top_p = creq.top_p;
  }
  if (creq.has_top_k && creq.top_k > 0) {
    sampling.top_k = creq.top_k;
  }
  if (creq.has_presence_penalty && std::isfinite(creq.presence_penalty)) {
    sampling.presence_penalty = std::clamp(creq.presence_penalty, -2.0f, 2.0f);
  }
  if (creq.has_seed) {
    sampling.seed = creq.seed;
  }
  const bool has_sampling = (sampling.temperature > 0.0f || sampling.presence_penalty != 0.0f ||
                             sampling.seed != 0);

  bf::SteeringWireHeader steering{};
  const bool has_steering = lookup_steering_alias(model, steering);
  std::vector<uint8_t> frame_buf;
  const uint8_t* payload_ptr = nullptr;
  size_t payload_len = 0;
  if (creq.has_prompt_ids) {
    build_token_ids_req_payload(creq.prompt_ids, has_sampling ? &sampling : nullptr,
                                has_steering ? &steering : nullptr, frame_buf, payload_ptr,
                                payload_len);
  } else {
    build_req_payload(prompt, creq.images, max_tokens, creq.enable_thinking,
                      has_sampling ? &sampling : nullptr, has_steering ? &steering : nullptr,
                      frame_buf, payload_ptr, payload_len);
  }
  if (payload_len > bf::kMaxFramePayloadBytes) {
    send_http(fd, 413, "application/json",
              "{\"error\":\"request payload exceeds 16 MiB wire limit\"}");
    ::close(fd);
    return;
  }

  const std::string session_hdr = header_get(req, "x-session-id");
  uint32_t shash = 0;
  if (!session_hdr.empty()) {
    shash = bf::session_hash_fnv1a(session_hdr);
  } else if (creq.has_prompt_ids) {
    const size_t n_hash = std::min<size_t>(256u, creq.prompt_ids.size());
    std::vector<uint8_t> key_bytes(n_hash * 4u);
    for (size_t i = 0; i < n_hash; ++i) {
      bf::write_u32_le(key_bytes.data() + i * 4u, creq.prompt_ids[i]);
    }
    shash = bf::session_hash_fnv1a(
        std::string_view(reinterpret_cast<const char*>(key_bytes.data()), key_bytes.size()));
  } else {
    shash = bf::session_hash_fnv1a(prompt.substr(0, std::min<size_t>(prompt.size(), 256)));
  }
  if (has_steering) shash ^= (0x9E3779B9u ^ (steering.profile_id + 1u));
  WorkerEndpoint* worker = admit_worker(workers, shash);
  if (worker == nullptr) {
    g_total.fetch_add(1, std::memory_order_relaxed);
    g_failed.fetch_add(1, std::memory_order_relaxed);
    send_http(fd, 503, "application/json", "{\"error\":\"no workers\"}");
    ::close(fd);
    return;
  }
  Admission acct(worker);

  const uint64_t rid = g_req_id.fetch_add(1, std::memory_order_relaxed);
  const auto created = std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::system_clock::now().time_since_epoch())
                           .count();
  const auto est_prompt_tokens =
      creq.has_prompt_ids ? static_cast<unsigned long long>(creq.prompt_ids.size())
                          : static_cast<unsigned long long>(prompt.size() / 4);

  bf::FrameHeader hdr{};
  hdr.opcode = bf::Opcode::Req;
  hdr.flags = creq.has_prompt_ids ? bf::wire_flags::kNone : bf::wire_flags::kText;
  if (has_sampling) hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kSampling);
  if (has_steering) hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kSteering);
  if (creq.ignore_eos) hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kIgnoreEos);
  if (want_prompt_logprobs) {
    hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kPromptLogprobs);
  }
  hdr.req_id = rid;
  hdr.session_hash = shash;
  hdr.seq = max_tokens;
  hdr.deadline_ms = 200;

  const auto t0 = std::chrono::steady_clock::now();
  bf::TcpTransport conn = worker->checkout();
  Recycle recycle;
  recycle.w = worker;
  recycle.conn = &conn;

  if (!conn.is_open() || !conn.send_frame(hdr, payload_ptr, payload_len)) {
    conn = bf::TcpTransport::connect(worker->host, worker->port, WorkerEndpoint::req_tcp_opts());
    if (!conn.is_open() || !conn.send_frame(hdr, payload_ptr, payload_len)) {
      worker->healthy.store(false, std::memory_order_relaxed);
      send_http(fd, 503, "application/json", "{\"error\":\"worker unavailable\"}");
      ::close(fd);
      return;
    }
  }
  worker->healthy.store(true, std::memory_order_relaxed);

  const std::string id = "cmpl-bf-" + boot_nonce() + "-" + std::to_string(rid);
  const std::string created_s = std::to_string(created);

  if (want_prompt_logprobs) {
    std::vector<float> prompt_lps;
    std::string err_msg;
    bool failed = false;
    bool synced = false;
    bool have_first = false;
    auto t_first = t0;
    bf::EosStatsWirePayload eos_stats{};
    bool has_eos_stats = false;
    bf::Frame frame;
    while (conn.recv_frame(frame)) {
      if (frame.header.opcode == bf::Opcode::Tick) continue;
      if (frame.header.opcode == bf::Opcode::Token) {
        if (!have_first) {
          t_first = std::chrono::steady_clock::now();
          have_first = true;
        }
        if ((frame.header.flags & bf::wire_flags::kPromptLogprobs) != 0) {
          if (frame.payload.size() % 4u != 0u) {
            failed = true;
            err_msg = "malformed prompt logprobs payload";
            break;
          }
          const size_t n_floats = frame.payload.size() / 4u;
          const size_t old_n = prompt_lps.size();
          prompt_lps.resize(old_n + n_floats);
          for (size_t i = 0; i < n_floats; ++i) {
            prompt_lps[old_n + i] = bf::read_f32_le(frame.payload.data() + i * 4u);
          }
        }
      } else if (frame.header.opcode == bf::Opcode::Eos) {
        synced = true;
        has_eos_stats =
            bf::decode_eos_stats(frame.payload.data(), frame.payload.size(), eos_stats);
        break;
      } else if (frame.header.opcode == bf::Opcode::Err) {
        failed = true;
        synced = true;
        err_msg.assign(reinterpret_cast<const char*>(frame.payload.data()), frame.payload.size());
        break;
      } else {
        break;
      }
    }
    if (have_first) {
      g_ttft.push(std::chrono::duration<double, std::milli>(t_first - t0).count());
    }
    recycle.reuse = synced && conn.is_open();
    if (failed || !synced) {
      send_http(fd, 502, "application/json",
                "{\"error\":\"" +
                    json_escape(err_msg.empty()
                                    ? (failed ? "worker error" : "worker disconnected or timed out")
                                    : err_msg) +
                    "\"}");
      acct.finish(false);
      ::close(fd);
      return;
    }
    if (prompt_lps.empty()) {
      send_http(fd, 502, "application/json",
                "{\"error\":\"worker returned empty prompt logprobs\"}");
      acct.finish(false);
      ::close(fd);
      return;
    }

    const size_t n_lp = prompt_lps.size();
    std::string resp;
    resp.reserve(256u + n_lp * 40u);
    resp += "{\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" + created_s +
            ",\"model\":\"" + json_escape(model) +
            "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"length\"";

    char fbuf[48];
    if (creq.echo) {
      resp += ",\"logprobs\":{\"tokens\":[";
      for (size_t i = 0; i < n_lp; ++i) {
        if (i != 0) resp.push_back(',');
        resp += "\"\"";
      }
      resp += "],\"token_logprobs\":[";
      for (size_t i = 0; i < n_lp; ++i) {
        if (i != 0) resp.push_back(',');
        const float v = prompt_lps[i];
        if (!std::isfinite(v)) {
          resp += "null";
        } else {
          const int len = std::snprintf(fbuf, sizeof(fbuf), "%.6f", static_cast<double>(v));
          resp.append(fbuf, static_cast<size_t>(std::max(0, len)));
        }
      }
      resp += "],\"top_logprobs\":null,\"text_offset\":[";
      for (size_t i = 0; i < n_lp; ++i) {
        if (i != 0) resp.push_back(',');
        resp += std::to_string(i);
      }
      resp += "]}";
    }
    if (creq.prompt_logprobs >= 0) {
      resp += ",\"prompt_logprobs\":[";
      for (size_t i = 0; i < n_lp; ++i) {
        if (i != 0) resp.push_back(',');
        const float v = prompt_lps[i];
        if (!std::isfinite(v)) {
          resp += "null";
        } else {
          resp += "{\"0\":{\"logprob\":";
          const int len = std::snprintf(fbuf, sizeof(fbuf), "%.6f", static_cast<double>(v));
          resp.append(fbuf, static_cast<size_t>(std::max(0, len)));
          resp += "}}";
        }
      }
      resp += "]";
    }

    const unsigned long long pt = has_eos_stats ? eos_stats.prompt_tokens
                                                : static_cast<unsigned long long>(n_lp);
    const unsigned long long ct = has_eos_stats ? eos_stats.completion_tokens : 0ull;
    const unsigned long long cached = has_eos_stats ? eos_stats.cached_tokens : 0ull;
    resp += "}]" + format_usage_json(pt, ct, true, cached) + "}";
    send_http(fd, 200, "application/json", resp);
    acct.finish(true);
    ::close(fd);
    return;
  }

  bf::Utf8StreamBuffer utf8_buf;
  StopSequenceFilter stop_filter(creq.stop_sequences);

  auto wrap_text_ev = [](std::string s) {
    std::vector<bf::StreamEvent> evs;
    if (!s.empty()) {
      bf::StreamEvent ev;
      ev.type = bf::StreamEventType::TextDelta;
      ev.text = std::move(s);
      evs.push_back(std::move(ev));
    }
    return evs;
  };

  auto decode_token_frame = [&](const bf::Frame& f) -> std::string {
    if ((f.header.flags & bf::wire_flags::kText) != 0) {
      const std::string_view piece(reinterpret_cast<const char*>(f.payload.data()),
                                   f.payload.size());
      return utf8_buf.feed(piece);
    }
    if (f.payload.size() >= 4u) {
      const uint32_t tid = bf::read_u32_le(f.payload.data());
      return std::to_string(tid);
    }
    return {};
  };

  if (creq.stream) {
    const std::string sse_head =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
    bool sse_started = false;
    bool client_ok = true;
    auto ensure_sse = [&]() -> bool {
      if (sse_started) return true;
      sse_started = true;
      if (!write_all(fd, sse_head.data(), sse_head.size())) {
        client_ok = false;
        return false;
      }
      return true;
    };
    auto emit_text = [&](const std::vector<bf::StreamEvent>& evs) {
      for (const auto& ev : evs) {
        if (ev.type != bf::StreamEventType::TextDelta || ev.text.empty()) continue;
        if (!ensure_sse()) return false;
        const std::string chunk =
            "data: {\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" +
            created_s + ",\"model\":\"" + json_escape(model) +
            "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(ev.text) +
            "\",\"finish_reason\":null}]}\n\n";
        if (!write_all(fd, chunk.data(), chunk.size())) {
          client_ok = false;
          return false;
        }
      }
      return true;
    };

    unsigned long long chunks = 0;
    bool synced = false;
    bool saw_err = false;
    bool have_first = false;
    auto t_first = t0;
    bf::EosStatsWirePayload eos_stats{};
    bool has_eos_stats = false;
    bf::Frame frame;
    while (conn.recv_frame(frame)) {
      if (frame.header.opcode == bf::Opcode::Tick) {
        if (!ensure_sse()) {
          send_cancel_frame(conn, rid);
          break;
        }
        static constexpr char kPing[] = ": ping\n\n";
        if (!write_all(fd, kPing, sizeof(kPing) - 1)) {
          client_ok = false;
          send_cancel_frame(conn, rid);
          break;
        }
        continue;
      }
      if (frame.header.opcode == bf::Opcode::Token) {
        if (!have_first) {
          t_first = std::chrono::steady_clock::now();
          have_first = true;
        }
        const std::string utf8_ready = decode_token_frame(frame);
        ++chunks;
        if (!utf8_ready.empty()) {
          const auto evs = stop_filter.push(wrap_text_ev(utf8_ready));
          if (!emit_text(evs)) {
            send_cancel_frame(conn, rid);
            break;
          }
          if (stop_filter.stopped()) {
            send_cancel_frame(conn, rid);
            break;
          }
        }
      } else if (frame.header.opcode == bf::Opcode::Eos) {
        synced = true;
        has_eos_stats =
            bf::decode_eos_stats(frame.payload.data(), frame.payload.size(), eos_stats);
        break;
      } else if (frame.header.opcode == bf::Opcode::Err) {
        saw_err = true;
        synced = true;
        const std::string msg(reinterpret_cast<const char*>(frame.payload.data()),
                              frame.payload.size());
        if (!sse_started) {
          send_http(fd, 502, "application/json",
                    "{\"error\":\"" + json_escape(msg.empty() ? "worker error" : msg) + "\"}");
        } else {
          const std::string err_chunk = "data: {\"error\":\"" + json_escape(msg) + "\"}\n\n";
          write_all(fd, err_chunk.data(), err_chunk.size());
        }
        break;
      } else {
        break;
      }
    }
    if (client_ok && !saw_err && (synced || stop_filter.stopped())) {
      if (ensure_sse()) {
        if (!stop_filter.stopped()) {
          const std::string tail = utf8_buf.finish();
          if (!tail.empty()) emit_text(stop_filter.push(wrap_text_ev(tail)));
          if (!stop_filter.stopped()) emit_text(stop_filter.flush());
        }
        if (client_ok) {
          const unsigned long long pt = has_eos_stats ? eos_stats.prompt_tokens : est_prompt_tokens;
          const unsigned long long ct = has_eos_stats ? eos_stats.completion_tokens : chunks;
          const char* fr = (!stop_filter.stopped() && ct >= max_tokens) ? "length" : "stop";
          const std::string fin =
              "data: {\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" +
              created_s + ",\"model\":\"" + json_escape(model) +
              "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + fr + "\"}]" +
              format_usage_json(pt, ct, has_eos_stats, eos_stats.cached_tokens) + "}\n\n";
          write_all(fd, fin.data(), fin.size());
          static constexpr char kDone[] = "data: [DONE]\n\n";
          write_all(fd, kDone, sizeof(kDone) - 1);
        }
      }
    }
    if (have_first) {
      g_ttft.push(std::chrono::duration<double, std::milli>(t_first - t0).count());
    }
    recycle.reuse = synced && !stop_filter.stopped() && conn.is_open() && client_ok;
    acct.finish(!saw_err && (synced || stop_filter.stopped()));
    ::close(fd);
    return;
  }

  std::string out_text;
  std::string err_msg;
  bool failed = false;
  bool synced = false;
  bool have_first = false;
  auto t_first = t0;
  unsigned long long chunks = 0;
  bf::EosStatsWirePayload eos_stats{};
  bool has_eos_stats = false;
  bf::Frame frame;
  while (conn.recv_frame(frame)) {
    if (frame.header.opcode == bf::Opcode::Tick) continue;
    if (frame.header.opcode == bf::Opcode::Token) {
      if (!have_first) {
        t_first = std::chrono::steady_clock::now();
        have_first = true;
      }
      const std::string utf8_ready = decode_token_frame(frame);
      ++chunks;
      if (!utf8_ready.empty()) {
        for (const auto& ev : stop_filter.push(wrap_text_ev(utf8_ready))) {
          if (ev.type == bf::StreamEventType::TextDelta) out_text += ev.text;
        }
        if (stop_filter.stopped()) {
          send_cancel_frame(conn, rid);
          break;
        }
      }
    } else if (frame.header.opcode == bf::Opcode::Eos) {
      synced = true;
      has_eos_stats =
          bf::decode_eos_stats(frame.payload.data(), frame.payload.size(), eos_stats);
      break;
    } else if (frame.header.opcode == bf::Opcode::Err) {
      failed = true;
      synced = true;
      err_msg.assign(reinterpret_cast<const char*>(frame.payload.data()), frame.payload.size());
      break;
    } else {
      break;
    }
  }
  if (have_first) {
    g_ttft.push(std::chrono::duration<double, std::milli>(t_first - t0).count());
  }
  recycle.reuse = synced && !stop_filter.stopped() && conn.is_open();
  if (failed || (!synced && !stop_filter.stopped())) {
    send_http(fd, 502, "application/json",
              "{\"error\":\"" +
                  json_escape(err_msg.empty()
                                  ? (failed ? "worker error" : "worker disconnected or timed out")
                                  : err_msg) +
                  "\"}");
    acct.finish(false);
    ::close(fd);
    return;
  }
  if (!stop_filter.stopped()) {
    const std::string tail = utf8_buf.finish();
    if (!tail.empty()) {
      for (const auto& ev : stop_filter.push(wrap_text_ev(tail))) {
        if (ev.type == bf::StreamEventType::TextDelta) out_text += ev.text;
      }
    }
    if (!stop_filter.stopped()) {
      for (const auto& ev : stop_filter.flush()) {
        if (ev.type == bf::StreamEventType::TextDelta) out_text += ev.text;
      }
    }
  }
  const unsigned long long pt = has_eos_stats ? eos_stats.prompt_tokens : est_prompt_tokens;
  const unsigned long long ct = has_eos_stats ? eos_stats.completion_tokens : chunks;
  const char* fr = (!stop_filter.stopped() && ct >= max_tokens) ? "length" : "stop";
  const std::string resp = "{\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" +
                           created_s + ",\"model\":\"" + json_escape(model) +
                           "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(out_text) +
                           "\",\"finish_reason\":\"" + fr + "\"}]" +
                           format_usage_json(pt, ct, has_eos_stats, eos_stats.cached_tokens) + "}";
  send_http(fd, 200, "application/json", resp);
  acct.finish(true);
  ::close(fd);
}

void handle_client(int fd, std::vector<std::unique_ptr<WorkerEndpoint>>& workers) {
  bf::pin_to_gb10_pcores(false);
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  // Bound a stalled peer so 300 live clients cannot pin a thread or an fd forever.
  timeval tv{};
  tv.tv_sec = 600;
  tv.tv_usec = 0;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  HttpRequest req;
  if (!read_http(fd, req)) {
    ::close(fd);
    return;
  }

  if (req.path == "/health") {
    const std::string body = "{\"status\":\"ok\",\"workers\":" + std::to_string(workers.size()) +
                             ",\"transport\":\"bf_transport_v1\"}";
    send_http(fd, 200, "application/json", body);
    ::close(fd);
    return;
  }

  if (req.path == "/ready") {
    size_t healthy = 0;
    for (const auto& w : workers) {
      if (w->healthy.load(std::memory_order_relaxed)) ++healthy;
    }
    const bool ready = healthy > 0;
    const std::string body = std::string("{\"ready\":") + (ready ? "true" : "false") +
                             ",\"workers\":" + std::to_string(workers.size()) +
                             ",\"healthy_workers\":" + std::to_string(healthy) + "}";
    send_http(fd, ready ? 200 : 503, "application/json", body);
    ::close(fd);
    return;
  }

  if (req.path == "/v1/models") {
    const auto created = std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::system_clock::now().time_since_epoch())
                             .count();
    auto append_model_obj = [&](const std::string& id, bool first) {
      std::string s = first ? "" : ",";
      s += "{\"id\":\"" + json_escape(id) + "\",\"object\":\"model\",\"created\":" +
           std::to_string(created) + ",\"owned_by\":\"blackfold\"";
      if (g_opt.max_model_len > 0) {
        s += ",\"max_model_len\":" + std::to_string(g_opt.max_model_len);
      }
      s += "}";
      return s;
    };
    std::string body = "{\"object\":\"list\",\"data\":[" + append_model_obj(g_opt.model_name, true);
    for (const auto& sa : g_opt.steering_aliases) {
      body += append_model_obj(sa.alias, false);
    }
    body += "]}";
    send_http(fd, 200, "application/json", body);
    ::close(fd);
    return;
  }

  if (req.path == "/metrics") {
    send_http(fd, 200, "application/json", metrics_json(workers));
    ::close(fd);
    return;
  }

  if (req.path == "/v1/messages") {
    handle_anthropic_messages(fd, req, workers);
    return;
  }

  if (req.path == "/v1/messages/count_tokens") {
    bf::anthropic::AnthropicRequest areq;
    std::string perr;
    if (!bf::anthropic::parse_messages_request(req.body, areq, perr)) {
      send_http(fd, 400, "application/json",
                bf::anthropic::format_error_response("invalid_request_error",
                                                     perr.empty() ? "invalid request" : perr));
      ::close(fd);
      return;
    }
    const std::string prompt = prompt_from_anthropic_request(areq, nullptr);
    send_http(fd, 200, "application/json",
              bf::anthropic::format_count_tokens_response(
                  bf::anthropic::estimate_token_count(prompt)));
    ::close(fd);
    return;
  }

  if (req.path == "/tokenize") {
    std::string text;
    std::string perr;
    if (!bf::anthropic::parse_tokenize_request(req.body, text, perr)) {
      send_http(fd, 400, "application/json",
                bf::anthropic::format_error_response("invalid_request_error",
                                                     perr.empty() ? "invalid request" : perr));
      ::close(fd);
      return;
    }
    std::vector<int32_t> tokens;
    bool tokenized_by_worker = false;
    if (!workers.empty() && text.size() <= bf::kMaxFramePayloadBytes) {
      WorkerEndpoint* worker = workers[0].get();
      for (const auto& w : workers) {
        if (w->healthy.load(std::memory_order_relaxed)) {
          worker = w.get();
          break;
        }
      }
      bf::FrameHeader hdr{};
      hdr.opcode = bf::Opcode::Req;
      hdr.flags = static_cast<uint16_t>(bf::wire_flags::kText | bf::wire_flags::kTokenize);
      hdr.req_id = g_req_id.fetch_add(1, std::memory_order_relaxed);
      hdr.session_hash = bf::session_hash_fnv1a(text.substr(0, std::min<size_t>(text.size(), 64)));
      bf::TcpTransport conn = worker->checkout();
      Recycle recycle;
      recycle.w = worker;
      recycle.conn = &conn;
      bool sent = conn.is_open() &&
                  conn.send_frame(hdr, reinterpret_cast<const uint8_t*>(text.data()), text.size());
      if (!sent) {
        conn = bf::TcpTransport::connect(worker->host, worker->port, WorkerEndpoint::req_tcp_opts());
        sent = conn.is_open() &&
               conn.send_frame(hdr, reinterpret_cast<const uint8_t*>(text.data()), text.size());
      }
      if (sent) {
        bf::Frame frame;
        while (conn.recv_frame(frame)) {
          if (frame.header.opcode == bf::Opcode::Token) {
            const size_t n_ids = frame.payload.size() / 4u;
            tokens.reserve(tokens.size() + n_ids);
            for (size_t i = 0; i < n_ids; ++i) {
              tokens.push_back(static_cast<int32_t>(bf::read_u32_le(frame.payload.data() + i * 4u)));
            }
          } else if (frame.header.opcode == bf::Opcode::Eos) {
            tokenized_by_worker = true;
            recycle.reuse = true;
            break;
          } else if (frame.header.opcode == bf::Opcode::Err) {
            recycle.reuse = true;
            break;
          }
        }
      }
    }
    if (!tokenized_by_worker) {
      const int n = bf::anthropic::estimate_token_count(text);
      tokens.clear();
      tokens.reserve(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        const size_t off = static_cast<size_t>(i) * 4u;
        const size_t len = std::min<size_t>(4u, text.size() - off);
        const uint32_t h = bf::session_hash_fnv1a(std::string_view(text.data() + off, len));
        tokens.push_back(static_cast<int32_t>(100u + (h % 60000u)));
      }
    }
    send_http(fd, 200, "application/json", bf::anthropic::format_tokenize_response(tokens));
    ::close(fd);
    return;
  }

  if (req.path == "/v1/completions") {
    handle_openai_completions(fd, req, workers);
    return;
  }

  if (req.path != "/v1/chat/completions") {
    send_http(fd, 404, "application/json", "{\"error\":\"not found\"}");
    ::close(fd);
    return;
  }

  ChatRequest chat;
  std::string perr;
  if (!parse_chat_request(req.body, chat, perr)) {
    send_http(fd, 400, "application/json",
              "{\"error\":\"" + json_escape(perr.empty() ? "bad json" : perr) + "\"}");
    ::close(fd);
    return;
  }
  if (workers.empty()) {
    g_total.fetch_add(1, std::memory_order_relaxed);
    g_failed.fetch_add(1, std::memory_order_relaxed);
    send_http(fd, 503, "application/json", "{\"error\":\"no workers\"}");
    ::close(fd);
    return;
  }

  const std::string model = chat.model.empty() ? g_opt.model_name : chat.model;
  const std::string prompt = prompt_from_request(chat);
  const uint32_t max_tokens = request_max_tokens(chat);
  const bool stream = chat.stream;

  bf::SamplingWireHeader sampling{};
  if (chat.has_temperature && std::isfinite(chat.temperature) && chat.temperature > 0.0f) {
    sampling.temperature = std::min(chat.temperature, 10.0f);
  }
  if (chat.has_top_p && std::isfinite(chat.top_p) && chat.top_p > 0.0f && chat.top_p <= 1.0f) {
    sampling.top_p = chat.top_p;
  }
  if (chat.has_top_k && chat.top_k > 0) {
    sampling.top_k = chat.top_k;
  }
  if (chat.has_presence_penalty && std::isfinite(chat.presence_penalty)) {
    sampling.presence_penalty = std::clamp(chat.presence_penalty, -2.0f, 2.0f);
  }
  if (chat.has_seed) {
    sampling.seed = chat.seed;
  }
  const bool has_sampling = (sampling.temperature > 0.0f || sampling.presence_penalty != 0.0f ||
                             sampling.seed != 0);

  bf::SteeringWireHeader steering{};
  const bool has_steering = lookup_steering_alias(model, steering);
  std::vector<uint8_t> frame_buf;
  const uint8_t* payload_ptr = nullptr;
  size_t payload_len = 0;
  build_req_payload(prompt, chat.images, max_tokens, chat.enable_thinking,
                    has_sampling ? &sampling : nullptr, has_steering ? &steering : nullptr,
                    frame_buf, payload_ptr, payload_len);
  if (payload_len > bf::kMaxFramePayloadBytes) {
    send_http(fd, 413, "application/json",
              "{\"error\":\"request payload exceeds 16 MiB wire limit\"}");
    ::close(fd);
    return;
  }

  const std::string session_hdr = header_get(req, "x-session-id");
  const std::string session_key = !session_hdr.empty()
                                      ? session_hdr
                                      : prompt.substr(0, std::min<size_t>(prompt.size(), 256));
  uint32_t shash = bf::session_hash_fnv1a(session_key);
  if (has_steering) shash ^= (0x9E3779B9u ^ (steering.profile_id + 1u));
  WorkerEndpoint* worker = admit_worker(workers, shash);
  if (worker == nullptr) {
    g_total.fetch_add(1, std::memory_order_relaxed);
    g_failed.fetch_add(1, std::memory_order_relaxed);
    send_http(fd, 503, "application/json", "{\"error\":\"no workers\"}");
    ::close(fd);
    return;
  }
  Admission acct(worker);

  const uint64_t rid = g_req_id.fetch_add(1, std::memory_order_relaxed);
  const auto created = std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::system_clock::now().time_since_epoch())
                           .count();
  const auto prompt_tokens = static_cast<unsigned long long>(prompt.size() / 4);

  bf::FrameHeader hdr{};
  hdr.opcode = bf::Opcode::Req;
  hdr.flags = bf::wire_flags::kText;
  if (chat.enable_thinking) hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kReasoning);
  if (has_sampling) hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kSampling);
  if (has_steering) hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kSteering);
  if (chat.ignore_eos) hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kIgnoreEos);
  hdr.req_id = rid;
  hdr.session_hash = shash;
  hdr.seq = max_tokens;
  hdr.deadline_ms = 200;

  const auto t0 = std::chrono::steady_clock::now();
  bf::TcpTransport conn = worker->checkout();
  Recycle recycle;
  recycle.w = worker;
  recycle.conn = &conn;

  auto record_ttft = [&](bool have_first, std::chrono::steady_clock::time_point t_first) {
    if (!have_first) return;
    const double ms = std::chrono::duration<double, std::milli>(t_first - t0).count();
    g_ttft.push(ms);
  };

  if (!conn.is_open() || !conn.send_frame(hdr, payload_ptr, payload_len)) {
    conn = bf::TcpTransport::connect(worker->host, worker->port, WorkerEndpoint::req_tcp_opts());
    if (!conn.is_open() || !conn.send_frame(hdr, payload_ptr, payload_len)) {
      worker->healthy.store(false, std::memory_order_relaxed);
      send_http(fd, 503, "application/json", "{\"error\":\"worker unavailable\"}");
      ::close(fd);
      return;
    }
  }
  worker->healthy.store(true, std::memory_order_relaxed);

  const std::string id = "bf-" + boot_nonce() + "-" + std::to_string(rid);
  const std::string tool_prefix = "call_bf_" + boot_nonce() + "_" + std::to_string(rid) + "_";
  const std::string created_s = std::to_string(created);

  const bool has_tools = !chat.tools.empty() && chat.tool_choice_type != "none";
  const bool use_tag_parser = has_tools || chat.enable_thinking ||
                              use_deepseek_template() || use_inkling2_template() ||
                              use_glm5_template();
  const bool starts_in_think =
      chat.enable_thinking && (use_glm5_template() || use_deepseek_template());
  bf::Utf8StreamBuffer utf8_buf;
  bf::StreamTagParser parser(starts_in_think, tool_prefix, has_tools);
  StopSequenceFilter stop_filter(chat.stop_sequences);
  auto to_events = [&](const std::string& text) {
    if (use_tag_parser) return stop_filter.push(parser.feed(text));
    std::vector<bf::StreamEvent> evs;
    if (!text.empty()) {
      bf::StreamEvent ev;
      ev.type = bf::StreamEventType::TextDelta;
      ev.text = text;
      evs.push_back(std::move(ev));
    }
    return stop_filter.push(evs);
  };

  if (stream) {
    const std::string role_chunk =
        "data: {\"id\":\"" + id +
        "\",\"object\":\"chat.completion.chunk\",\"created\":" + created_s + ",\"model\":\"" +
        json_escape(model) +
        "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
    const std::string sse_head =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nConnection: close\r\n\r\n" +
        role_chunk;
    bool sse_started = false;
    bool client_ok = true;
    auto ensure_sse_started = [&]() -> bool {
      if (sse_started) return true;
      sse_started = true;
      if (!write_all(fd, sse_head.data(), sse_head.size())) {
        client_ok = false;
        return false;
      }
      return true;
    };
    unsigned long long chunks = 0;
    int tool_idx = 0;
    bool saw_tool_call = false;
    bool synced = false;
    bool saw_err = false;
    bool have_first = false;
    auto t_first = t0;
    bf::EosStatsWirePayload eos_stats{};
    bool has_eos_stats = false;

    auto emit_openai_raw_text = [&](const std::string& text) {
      if (text.empty()) return true;
      if (!ensure_sse_started()) return false;
      const std::string chunk =
          "data: {\"id\":\"" + id +
          "\",\"object\":\"chat.completion.chunk\",\"created\":" + created_s + ",\"model\":\"" +
          json_escape(model) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
          json_escape(text) + "\"},\"finish_reason\":null}]}\n\n";
      if (!write_all(fd, chunk.data(), chunk.size())) {
        client_ok = false;
        return false;
      }
      return true;
    };

    auto emit_openai_events = [&](const std::vector<bf::StreamEvent>& evs) {
      for (const bf::StreamEvent& ev : evs) {
        std::string delta_json;
        if (ev.type == bf::StreamEventType::TextDelta) {
          delta_json = "{\"content\":\"" + json_escape(ev.text) + "\"}";
        } else if (ev.type == bf::StreamEventType::ThinkingDelta) {
          delta_json = "{\"reasoning_content\":\"" + json_escape(ev.text) + "\"}";
        } else if (ev.type == bf::StreamEventType::ToolCall) {
          saw_tool_call = true;
          delta_json = bf::anthropic::format_openai_tool_call_delta(
              tool_idx++, ev.id, ev.name, ev.arguments_json);
        } else {
          continue;
        }
        if (!ensure_sse_started()) return false;
        const std::string chunk =
            "data: {\"id\":\"" + id +
            "\",\"object\":\"chat.completion.chunk\",\"created\":" + created_s + ",\"model\":\"" +
            json_escape(model) + "\",\"choices\":[{\"index\":0,\"delta\":" + delta_json +
            ",\"finish_reason\":null}]}\n\n";
        if (!write_all(fd, chunk.data(), chunk.size())) {
          client_ok = false;
          return false;
        }
      }
      return true;
    };

    bf::Frame frame;
    while (conn.recv_frame(frame)) {
      if (frame.header.opcode == bf::Opcode::Tick) {
        if (!ensure_sse_started()) {
          send_cancel_frame(conn, rid);
          break;
        }
        static constexpr char kPing[] = ": ping\n\n";
        if (!write_all(fd, kPing, sizeof(kPing) - 1)) {
          client_ok = false;
          send_cancel_frame(conn, rid);
          break;
        }
        continue;
      }
      if (frame.header.opcode == bf::Opcode::Token) {
        if (!have_first) {
          t_first = std::chrono::steady_clock::now();
          have_first = true;
        }
        if (!ensure_sse_started()) {
          send_cancel_frame(conn, rid);
          break;
        }
        const std::string_view piece(reinterpret_cast<const char*>(frame.payload.data()),
                                     frame.payload.size());
        const std::string utf8_ready = utf8_buf.feed(piece);
        ++chunks;
        if (!utf8_ready.empty()) {
          const bool ok = (use_tag_parser || stop_filter.active())
                              ? emit_openai_events(to_events(utf8_ready))
                              : emit_openai_raw_text(utf8_ready);
          if (!ok) {
            send_cancel_frame(conn, rid);
            break;
          }
          if (stop_filter.stopped()) {
            send_cancel_frame(conn, rid);
            break;
          }
        }
      } else if (frame.header.opcode == bf::Opcode::Eos) {
        synced = true;
        has_eos_stats =
            bf::decode_eos_stats(frame.payload.data(), frame.payload.size(), eos_stats);
        break;
      } else if (frame.header.opcode == bf::Opcode::Err) {
        saw_err = true;
        synced = true;
        const std::string msg(reinterpret_cast<const char*>(frame.payload.data()),
                              frame.payload.size());
        std::cerr << "blackfold-router: worker error (prompt_bytes=" << prompt.size()
                  << "): " << (msg.empty() ? "worker error" : msg) << "\n";
        if (!sse_started) {
          const bool is_ctx =
              msg.find("pool_cap") != std::string::npos ||
              msg.find("max_ctx") != std::string::npos ||
              msg.find("context") != std::string::npos ||
              msg.find("exceeds") != std::string::npos;
          const int code = is_ctx ? 400 : 502;
          const char* etype = is_ctx ? "invalid_request_error" : "server_error";
          const char* ecode = is_ctx ? "context_length_exceeded" : "worker_error";
          send_http(fd, code, "application/json",
                    "{\"error\":{\"message\":\"" +
                        json_escape(msg.empty() ? "worker error" : msg) + "\",\"type\":\"" +
                        etype + "\",\"code\":\"" + ecode + "\"}}");
        } else {
          const std::string chunk =
              "data: {\"error\":\"" + json_escape(msg) + "\"}\n\n";
          write_all(fd, chunk.data(), chunk.size());
        }
        break;
      } else {
        break;
      }
    }
    if (client_ok) {
      if (saw_err || (!synced && !stop_filter.stopped())) {
        if (!saw_err) {
          std::cerr << "blackfold-router: worker disconnected or timed out (prompt_bytes="
                    << prompt.size() << ")\n";
          if (!sse_started) {
            send_http(fd, 504, "application/json",
                      "{\"error\":{\"message\":\"worker disconnected or timed out\","
                      "\"type\":\"server_error\",\"code\":\"worker_timeout\"}}");
          } else {
            const std::string err_chunk =
                "data: {\"error\":\"worker disconnected or timed out\"}\n\n";
            write_all(fd, err_chunk.data(), err_chunk.size());
          }
        }
      } else {
        if (!ensure_sse_started()) {
          client_ok = false;
        }
        if (client_ok && !stop_filter.stopped()) {
          const std::string utf8_tail = utf8_buf.finish();
          if (!utf8_tail.empty()) {
            if (use_tag_parser || stop_filter.active()) {
              emit_openai_events(to_events(utf8_tail));
            } else {
              emit_openai_raw_text(utf8_tail);
            }
          }
          if (client_ok && !stop_filter.stopped() && use_tag_parser) {
            emit_openai_events(stop_filter.push(parser.finish()));
          }
          if (client_ok && !stop_filter.stopped() && stop_filter.active()) {
            emit_openai_events(stop_filter.flush());
          }
        }
        if (client_ok) {
          const unsigned long long pt = has_eos_stats ? eos_stats.prompt_tokens : prompt_tokens;
          const unsigned long long ct = has_eos_stats ? eos_stats.completion_tokens : chunks;
          const char* finish_reason =
              saw_tool_call
                  ? "tool_calls"
                  : ((!stop_filter.stopped() && ct >= max_tokens) ? "length" : "stop");
          const std::string final_chunk =
              "data: {\"id\":\"" + id +
              "\",\"object\":\"chat.completion.chunk\",\"created\":" + created_s + ",\"model\":\"" +
              json_escape(model) + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
              finish_reason + "\"}]" +
              format_usage_json(pt, ct, has_eos_stats, eos_stats.cached_tokens) + "}\n\n";
          write_all(fd, final_chunk.data(), final_chunk.size());
          const std::string done = "data: [DONE]\n\n";
          write_all(fd, done.data(), done.size());
        }
      }
    }
    record_ttft(have_first, t_first);
    recycle.reuse = synced && !stop_filter.stopped() && conn.is_open() && client_ok;
    acct.finish(!saw_err && (synced || stop_filter.stopped()));
    ::close(fd);
    return;
  }

  std::vector<bf::StreamEvent> all_events;
  std::string raw_text;
  std::string err_msg;
  bool failed = false;
  bool synced = false;
  bool have_first = false;
  auto t_first = t0;
  unsigned long long chunks = 0;
  bf::EosStatsWirePayload eos_stats{};
  bool has_eos_stats = false;
  bf::Frame frame;
  while (conn.recv_frame(frame)) {
    if (frame.header.opcode == bf::Opcode::Tick) continue;
    if (frame.header.opcode == bf::Opcode::Token) {
      if (!have_first) {
        t_first = std::chrono::steady_clock::now();
        have_first = true;
      }
      const std::string_view piece(reinterpret_cast<const char*>(frame.payload.data()),
                                   frame.payload.size());
      const std::string utf8_ready = utf8_buf.feed(piece);
      ++chunks;
      if (!utf8_ready.empty()) {
        if (use_tag_parser || stop_filter.active()) {
          auto evs = to_events(utf8_ready);
          all_events.insert(all_events.end(), std::make_move_iterator(evs.begin()),
                            std::make_move_iterator(evs.end()));
          if (stop_filter.stopped()) {
            send_cancel_frame(conn, rid);
            break;
          }
        } else {
          raw_text += utf8_ready;
        }
      }
    } else if (frame.header.opcode == bf::Opcode::Eos) {
      synced = true;
      has_eos_stats =
          bf::decode_eos_stats(frame.payload.data(), frame.payload.size(), eos_stats);
      break;
    } else if (frame.header.opcode == bf::Opcode::Err) {
      failed = true;
      synced = true;
      err_msg.assign(reinterpret_cast<const char*>(frame.payload.data()), frame.payload.size());
      break;
    } else {
      break;
    }
  }
  record_ttft(have_first, t_first);
  recycle.reuse = synced && !stop_filter.stopped() && conn.is_open();
  if (failed || (!synced && !stop_filter.stopped())) {
    send_http(fd, 502, "application/json",
              "{\"error\":\"" +
                  json_escape(err_msg.empty()
                                  ? (failed ? "worker error" : "worker disconnected or timed out")
                                  : err_msg) +
                  "\"}");
    acct.finish(false);
    ::close(fd);
    return;
  }
  if (!stop_filter.stopped()) {
    const std::string utf8_tail = utf8_buf.finish();
    if (!utf8_tail.empty()) {
      if (use_tag_parser || stop_filter.active()) {
        auto tail0 = to_events(utf8_tail);
        all_events.insert(all_events.end(), std::make_move_iterator(tail0.begin()),
                          std::make_move_iterator(tail0.end()));
      } else {
        raw_text += utf8_tail;
      }
    }
    if (!stop_filter.stopped() && use_tag_parser) {
      auto tail = stop_filter.push(parser.finish());
      all_events.insert(all_events.end(), std::make_move_iterator(tail.begin()),
                        std::make_move_iterator(tail.end()));
    }
    if (!stop_filter.stopped() && stop_filter.active()) {
      auto tail2 = stop_filter.flush();
      all_events.insert(all_events.end(), std::make_move_iterator(tail2.begin()),
                        std::make_move_iterator(tail2.end()));
    }
  }

  std::string full_text;
  std::string full_reasoning;
  bool has_tool_calls = false;
  if (use_tag_parser || stop_filter.active()) {
    for (const bf::StreamEvent& ev : all_events) {
      if (ev.type == bf::StreamEventType::TextDelta) {
        full_text += ev.text;
      } else if (ev.type == bf::StreamEventType::ThinkingDelta) {
        full_reasoning += ev.text;
      } else if (ev.type == bf::StreamEventType::ToolCall) {
        has_tool_calls = true;
      }
    }
  } else {
    full_text = std::move(raw_text);
  }

  std::string msg_json = "{\"role\":\"assistant\"";
  if (!full_reasoning.empty()) {
    msg_json += ",\"reasoning_content\":\"" + json_escape(full_reasoning) + "\"";
  }
  if (has_tool_calls && full_text.empty()) {
    msg_json += ",\"content\":null";
  } else {
    msg_json += ",\"content\":\"" + json_escape(full_text) + "\"";
  }
  if (has_tool_calls) {
    msg_json += ",\"tool_calls\":" + bf::anthropic::format_openai_tool_calls_array(all_events);
  }
  msg_json += "}";

  const unsigned long long pt = has_eos_stats ? eos_stats.prompt_tokens : prompt_tokens;
  const unsigned long long ct = has_eos_stats ? eos_stats.completion_tokens : chunks;
  const char* finish_reason =
      has_tool_calls
          ? "tool_calls"
          : ((!stop_filter.stopped() && ct >= max_tokens) ? "length" : "stop");
  const std::string resp = "{\"id\":\"" + id +
                           "\",\"object\":\"chat.completion\",\"created\":" + created_s +
                           ",\"model\":\"" + json_escape(model) +
                           "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                           ",\"finish_reason\":\"" + finish_reason + "\"}]" +
                           format_usage_json(pt, ct, has_eos_stats, eos_stats.cached_tokens) + "}";
  send_http(fd, 200, "application/json", resp);
  acct.finish(true);
  ::close(fd);
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);
  bf::pin_to_gb10_pcores(false);
  raise_nofile();
  (void)boot_nonce();

  std::string bind_host = "127.0.0.1";
  uint16_t port = 8200;
  std::vector<std::unique_ptr<WorkerEndpoint>> workers;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--bind" && i + 1 < argc) {
      bind_host = argv[++i];
    } else if (a == "--port" && i + 1 < argc) {
      port = static_cast<uint16_t>(std::atoi(argv[++i]));
    } else if (a == "--model-name" && i + 1 < argc) {
      g_opt.model_name = argv[++i];
    } else if (a == "--steering-alias" && i + 1 < argc) {
      bf::SteeringAliasSpec spec;
      if (!bf::parse_steering_alias_spec(argv[++i], spec)) {
        std::cerr << "blackfold-router: bad --steering-alias (expected ALIAS or ALIAS=SCALE)\n";
        return 2;
      }
      if (spec.alias == g_opt.model_name) {
        std::cerr << "blackfold-router: --steering-alias cannot match --model-name\n";
        return 2;
      }
      for (const auto& ex : g_opt.steering_aliases) {
        if (ex.alias == spec.alias) {
          std::cerr << "blackfold-router: duplicate --steering-alias '" << spec.alias << "'\n";
          return 2;
        }
      }
      spec.profile_id = static_cast<uint32_t>(g_opt.steering_aliases.size());
      g_opt.steering_aliases.push_back(std::move(spec));
    } else if (a == "--max-model-len" && i + 1 < argc) {
      const long v = std::strtol(argv[++i], nullptr, 10);
      if (v > 0 && v <= INT32_MAX) g_opt.max_model_len = static_cast<uint32_t>(v);
    } else if (a == "--chat-template" && i + 1 < argc) {
      const std::string ct = argv[++i];
      if (ct == "qwen4") g_opt.chat_template = ChatTemplate::Qwen4;
      else if (ct == "deepseek") g_opt.chat_template = ChatTemplate::DeepSeek;
      else if (ct == "inkling2") g_opt.chat_template = ChatTemplate::Inkling2;
      else if (ct == "glm5") g_opt.chat_template = ChatTemplate::Glm5;
      else if (ct == "auto") g_opt.chat_template = ChatTemplate::Auto;
      else {
        std::cerr << "blackfold-router: --chat-template must be auto|qwen4|deepseek|inkling2|glm5\n";
        return 2;
      }
    } else if (a == "--worker" && i + 1 < argc) {
      if (!append_worker(workers, argv[++i])) {
        std::cerr << "blackfold-router: bad --worker spec\n";
        return 2;
      }
    } else if (a == "--workers-file" && i + 1 < argc) {
      if (!load_workers_file(argv[++i], workers)) return 2;
    } else if (a == "--routing" && i + 1 < argc) {
      const std::string mode = argv[++i];
      if (mode == "sticky") {
        g_opt.routing = Routing::Sticky;
      } else if (mode == "least-loaded") {
        g_opt.routing = Routing::LeastLoaded;
      } else {
        std::cerr << "blackfold-router: --routing must be sticky|least-loaded\n";
        return 2;
      }
    } else if (a == "--spillover-slots" && i + 1 < argc) {
      const char* p = argv[++i];
      char* end = nullptr;
      const long v = std::strtol(p, &end, 10);
      if (end == p || *end != '\0' || v < 0 || v > 1000000L) {
        std::cerr << "blackfold-router: bad --spillover-slots\n";
        return 2;
      }
      g_opt.spillover_slots = static_cast<uint32_t>(v);
    } else if (a == "-h" || a == "--help") {
      std::cerr << "usage: blackfold-router [--bind 127.0.0.1] [--port 8200]\n"
                   "         [--model-name NAME]\n"
                   "         [--worker host:port ...] [--workers-file PATH]\n"
                   "         [--routing sticky|least-loaded] [--spillover-slots N]\n"
                   "\n"
                   "  sticky (default): session_hash % healthy workers.\n"
                   "  --spillover-slots 0 (default) is strict sticky.\n"
                   "  N>0 spills to the least-loaded healthy worker when the sticky\n"
                   "  worker's active_slots >= N and another worker has fewer slots.\n"
                   "  least-loaded: minimum (active_slots, routed_requests).\n";
      return 0;
    }
  }
  if (workers.empty()) {
    workers.push_back(std::make_unique<WorkerEndpoint>("127.0.0.1", 9110));
  }

  const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (sfd < 0) return 1;
  int one = 1;
  ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
    std::cerr << "blackfold-router: bad bind host " << bind_host << "\n";
    return 1;
  }
  if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("blackfold-router bind");
    return 1;
  }
  // 4096 so a 1000-2000 client burst is queued instead of reset while threads start.
  if (::listen(sfd, 4096) < 0) {
    std::perror("blackfold-router listen");
    return 1;
  }

  sockaddr_in bound{};
  socklen_t blen = sizeof(bound);
  if (::getsockname(sfd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
    port = ntohs(bound.sin_port);
  }

  std::cerr << "blackfold-router M0 listening on " << bind_host << ":" << port << " ("
            << workers.size() << " worker(s), routing="
            << (g_opt.routing == Routing::Sticky ? "sticky" : "least-loaded")
            << ", spillover_slots=" << g_opt.spillover_slots << ")\n";
  try {
    std::thread(heartbeat_loop, std::ref(workers)).detach();
  } catch (const std::exception&) {
    std::cerr << "blackfold-router: heartbeat thread failed to start\n";
  }
  while (true) {
    sockaddr_in peer{};
    socklen_t len = sizeof(peer);
    const int cfd = ::accept(sfd, reinterpret_cast<sockaddr*>(&peer), &len);
    if (cfd < 0) {
      if (errno == EINTR) continue;
      continue;
    }
    // Hand the client off immediately so accept keeps up with 300+ SSE peers.
    try {
      std::thread(handle_client, cfd, std::ref(workers)).detach();
    } catch (const std::exception&) {
      ::close(cfd);
    }
  }
}
