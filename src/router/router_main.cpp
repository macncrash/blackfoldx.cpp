// Blackfold router: OpenAI HTTP/SSE front door onto bf_transport workers.
// Sticky owner is session_hash % N (X-Session-Id, else the formatted prompt).

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "blackfold/pcore_pin.hpp"
#include "blackfold/transport.hpp"
#include "blackfold/wire.hpp"

namespace {

struct WorkerEndpoint {
  std::string host;
  uint16_t port = 9110;
  std::mutex mu;
  bf::TcpTransport conn{-1};

  WorkerEndpoint(std::string h, uint16_t p) : host(std::move(h)), port(p) {}

  bool ensure_connected() {
    if (conn.is_open()) return true;
    conn = bf::TcpTransport::connect(host, port);
    return conn.is_open();
  }
};

struct RouterOptions {
  std::string model_name = "Qwen4-35B-A3B";
};

RouterOptions g_opt;
std::atomic<uint64_t> g_req_id{1};

struct ChatMessage {
  std::string role;
  std::string content;
};

struct ChatRequest {
  std::string model;
  bool stream = false;
  bool enable_thinking = false;
  bool has_max_tokens = false;
  bool has_messages = false;
  int64_t max_tokens = 256;
  std::vector<ChatMessage> messages;
  std::optional<std::string> prompt;
  std::optional<std::string> content;
};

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
};

bool parse_text_part(Cursor& c, std::string& out) {
  if (!c.consume('{')) return false;
  if (c.try_consume('}')) return true;
  while (true) {
    std::string key;
    if (!c.parse_string(key) || !c.consume(':')) return false;
    if (key == "text" || key == "content") {
      if (c.peek() == '"') {
        std::string part;
        if (!c.parse_string(part)) return false;
        out += part;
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

bool parse_content_value(Cursor& c, std::string& out) {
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
      if (!parse_text_part(c, out)) return false;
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

bool parse_message_object(Cursor& c, ChatMessage& msg) {
  if (!c.consume('{')) return false;
  if (c.try_consume('}')) return true;
  while (true) {
    std::string key;
    if (!c.parse_string(key) || !c.consume(':')) return false;
    if (key == "role") {
      if (!c.parse_string(msg.role)) return false;
    } else if (key == "content") {
      if (!parse_content_value(c, msg.content)) return false;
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

bool parse_messages(Cursor& c, std::vector<ChatMessage>& out) {
  if (!c.consume('[')) return false;
  out.clear();
  if (c.try_consume(']')) return true;
  while (true) {
    ChatMessage msg;
    if (!parse_message_object(c, msg)) return false;
    out.push_back(std::move(msg));
    if (c.try_consume(',')) {
      if (c.try_consume(']')) return true;
      continue;
    }
    return c.consume(']');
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
    } else if (key == "max_tokens") {
      if (!c.parse_i64(req.max_tokens)) return false;
      req.has_max_tokens = true;
    } else if (key == "enable_thinking") {
      if (!c.parse_bool(req.enable_thinking)) return false;
    } else if (key == "messages") {
      const char p = c.peek();
      if (p == 'n') {
        if (!c.skip_value()) return false;
      } else {
        if (!parse_messages(c, req.messages)) return false;
        req.has_messages = true;
      }
    } else if (key == "prompt") {
      std::string value;
      if (c.peek() == '"') {
        if (!c.parse_string(value)) return false;
        req.prompt = std::move(value);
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
  return true;
}

std::string format_qwen4_chatml(const std::vector<ChatMessage>& messages, bool enable_thinking) {
  std::string out;
  size_t bytes = 64;
  for (const ChatMessage& m : messages) bytes += m.role.size() + m.content.size() + 32;
  out.reserve(bytes);
  for (const ChatMessage& m : messages) {
    out.append("<|im_start|>");
    out.append(m.role);
    out.append("\n");
    out.append(m.content);
    out.append("<|im_end|>\n");
  }
  out.append("<|im_start|>assistant\n");
  if (!enable_thinking) out.append("<think>\n\n</think>\n\n");
  return out;
}

std::string prompt_from_request(const ChatRequest& req) {
  if (req.has_messages) return format_qwen4_chatml(req.messages, req.enable_thinking);
  if (req.prompt.has_value()) return *req.prompt;
  if (req.content.has_value()) return *req.content;
  return {};
}

uint32_t request_max_tokens(const ChatRequest& req) {
  if (!req.has_max_tokens || req.max_tokens <= 0) return 256u;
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
  if (clen > (16u << 20)) return false;
  const size_t bstart = hend + 4;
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

void handle_client(int fd, std::vector<std::unique_ptr<WorkerEndpoint>>& workers) {
  bf::pin_to_gb10_pcores(false);
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif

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

  if (req.path == "/v1/models") {
    const std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" +
                             json_escape(g_opt.model_name) +
                             "\",\"object\":\"model\",\"owned_by\":\"blackfold\"}]}";
    send_http(fd, 200, "application/json", body);
    ::close(fd);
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
    send_http(fd, 503, "application/json", "{\"error\":\"no workers\"}");
    ::close(fd);
    return;
  }

  const std::string model = chat.model.empty() ? g_opt.model_name : chat.model;
  const std::string prompt = prompt_from_request(chat);
  const uint32_t max_tokens = request_max_tokens(chat);
  const bool stream = chat.stream;

  const std::string session_hdr = header_get(req, "x-session-id");
  const std::string session_key = !session_hdr.empty()
                                      ? session_hdr
                                      : prompt.substr(0, std::min<size_t>(prompt.size(), 256));
  const uint32_t shash = bf::session_hash_fnv1a(session_key);
  const size_t widx = bf::pick_worker(shash, workers.size());
  auto& worker = *workers[widx];

  const uint64_t rid = g_req_id.fetch_add(1, std::memory_order_relaxed);
  const auto created = std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::system_clock::now().time_since_epoch())
                           .count();
  const auto prompt_tokens = static_cast<unsigned long long>(prompt.size() / 4);

  bf::FrameHeader hdr{};
  hdr.opcode = bf::Opcode::Req;
  hdr.flags = bf::wire_flags::kText;
  if (chat.enable_thinking) hdr.flags = static_cast<uint16_t>(hdr.flags | bf::wire_flags::kReasoning);
  hdr.req_id = rid;
  hdr.session_hash = shash;
  hdr.seq = max_tokens;
  hdr.deadline_ms = 200;

  std::lock_guard<std::mutex> lock(worker.mu);
  if (!worker.ensure_connected() ||
      !worker.conn.send_frame(hdr, reinterpret_cast<const uint8_t*>(prompt.data()), prompt.size())) {
    send_http(fd, 503, "application/json", "{\"error\":\"worker unavailable\"}");
    ::close(fd);
    return;
  }

  const std::string id = "bf-" + std::to_string(rid);
  const std::string created_s = std::to_string(created);

  auto usage_json = [&](unsigned long long completion) {
    const unsigned long long total = prompt_tokens + completion;
    return std::string(",\"usage\":{\"prompt_tokens\":") + std::to_string(prompt_tokens) +
           ",\"completion_tokens\":" + std::to_string(completion) +
           ",\"total_tokens\":" + std::to_string(total) + "}";
  };

  if (stream) {
    const std::string sse_head =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if (!write_all(fd, sse_head.data(), sse_head.size())) {
      ::close(fd);
      return;
    }
    unsigned long long chunks = 0;
    bool client_ok = true;
    bf::Frame frame;
    while (worker.conn.recv_frame(frame)) {
      if (frame.header.opcode == bf::Opcode::Tick) continue;
      if (frame.header.opcode == bf::Opcode::Token) {
        const std::string delta(reinterpret_cast<const char*>(frame.payload.data()),
                                frame.payload.size());
        const std::string chunk =
            "data: {\"id\":\"" + id +
            "\",\"object\":\"chat.completion.chunk\",\"created\":" + created_s + ",\"model\":\"" +
            json_escape(model) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
            json_escape(delta) + "\"},\"finish_reason\":null}]}\n\n";
        if (!write_all(fd, chunk.data(), chunk.size())) {
          client_ok = false;
          bf::FrameHeader cancel{};
          cancel.opcode = bf::Opcode::Cancel;
          cancel.flags = bf::wire_flags::kCancel;
          cancel.req_id = rid;
          worker.conn.send_frame(cancel, nullptr, 0);
          break;
        }
        ++chunks;
      } else if (frame.header.opcode == bf::Opcode::Eos) {
        break;
      } else if (frame.header.opcode == bf::Opcode::Err) {
        const std::string msg(reinterpret_cast<const char*>(frame.payload.data()),
                              frame.payload.size());
        const std::string chunk =
            "data: {\"error\":\"" + json_escape(msg) + "\"}\n\n";
        write_all(fd, chunk.data(), chunk.size());
        break;
      } else {
        break;
      }
    }
    if (client_ok) {
      const std::string final_chunk =
          "data: {\"id\":\"" + id +
          "\",\"object\":\"chat.completion.chunk\",\"created\":" + created_s + ",\"model\":\"" +
          json_escape(model) +
          "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]" +
          usage_json(chunks) + "}\n\n";
      write_all(fd, final_chunk.data(), final_chunk.size());
      const std::string done = "data: [DONE]\n\n";
      write_all(fd, done.data(), done.size());
    }
    ::close(fd);
    return;
  }

  std::string full;
  std::string err_msg;
  bool failed = false;
  unsigned long long chunks = 0;
  bf::Frame frame;
  while (worker.conn.recv_frame(frame)) {
    if (frame.header.opcode == bf::Opcode::Tick) continue;
    if (frame.header.opcode == bf::Opcode::Token) {
      full.append(reinterpret_cast<const char*>(frame.payload.data()), frame.payload.size());
      ++chunks;
    } else if (frame.header.opcode == bf::Opcode::Eos) {
      break;
    } else if (frame.header.opcode == bf::Opcode::Err) {
      failed = true;
      err_msg.assign(reinterpret_cast<const char*>(frame.payload.data()), frame.payload.size());
      break;
    } else {
      break;
    }
  }
  if (failed && full.empty()) {
    send_http(fd, 502, "application/json",
              "{\"error\":\"" + json_escape(err_msg.empty() ? "worker error" : err_msg) + "\"}");
    ::close(fd);
    return;
  }
  const std::string resp = "{\"id\":\"" + id +
                           "\",\"object\":\"chat.completion\",\"created\":" + created_s +
                           ",\"model\":\"" + json_escape(model) +
                           "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                           "\"content\":\"" +
                           json_escape(full) + "\"},\"finish_reason\":\"stop\"}]" +
                           usage_json(chunks) + "}";
  send_http(fd, 200, "application/json", resp);
  ::close(fd);
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);
  bf::pin_to_gb10_pcores(false);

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
    } else if (a == "--worker" && i + 1 < argc) {
      const std::string spec = argv[++i];
      const auto colon = spec.rfind(':');
      if (colon == std::string::npos) {
        workers.push_back(std::make_unique<WorkerEndpoint>(spec, 9110));
      } else {
        workers.push_back(std::make_unique<WorkerEndpoint>(
            spec.substr(0, colon), static_cast<uint16_t>(std::atoi(spec.c_str() + colon + 1))));
      }
    } else if (a == "-h" || a == "--help") {
      std::cerr << "usage: blackfold-router [--bind 127.0.0.1] [--port 8200] "
                   "[--model-name NAME] [--worker host:port ...]\n";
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
  if (::listen(sfd, 64) < 0) {
    std::perror("blackfold-router listen");
    return 1;
  }

  sockaddr_in bound{};
  socklen_t blen = sizeof(bound);
  if (::getsockname(sfd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
    port = ntohs(bound.sin_port);
  }

  std::cerr << "blackfold-router M0 listening on " << bind_host << ":" << port << " ("
            << workers.size() << " worker(s))\n";
  while (true) {
    sockaddr_in peer{};
    socklen_t len = sizeof(peer);
    const int cfd = ::accept(sfd, reinterpret_cast<sockaddr*>(&peer), &len);
    if (cfd < 0) continue;
    std::thread(handle_client, cfd, std::ref(workers)).detach();
  }
}
