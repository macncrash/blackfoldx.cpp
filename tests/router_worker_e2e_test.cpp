// End-to-end OpenAI HTTP/SSE check against live blackfold-worker + blackfold-router.
// Spawns both on ephemeral ports and tears the children down on the way out.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <poll.h>

namespace {

struct Child {
  pid_t pid = -1;
  int log_fd = -1;
  std::string log;

  Child() = default;
  Child(const Child&) = delete;
  Child& operator=(const Child&) = delete;
  ~Child() { stop(); }

  void drain() {
    if (log_fd < 0) return;
    const int flags = ::fcntl(log_fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(log_fd, F_SETFL, flags | O_NONBLOCK);
    char buf[1024];
    while (true) {
      const ssize_t n = ::read(log_fd, buf, sizeof(buf));
      if (n > 0) {
        log.append(buf, static_cast<size_t>(n));
        continue;
      }
      break;
    }
  }

  void stop() noexcept {
    if (pid > 0) {
      ::kill(pid, SIGTERM);
      for (int i = 0; i < 50; ++i) {
        int status = 0;
        if (::waitpid(pid, &status, WNOHANG) == pid) {
          pid = -1;
          break;
        }
        ::usleep(20 * 1000);
      }
      if (pid > 0) {
        ::kill(pid, SIGKILL);
        ::waitpid(pid, nullptr, 0);
        pid = -1;
      }
    }
    if (log_fd >= 0) {
      drain();
      ::close(log_fd);
      log_fd = -1;
    }
  }
};

Child g_worker;
Child g_router;

void print_logs() {
  g_worker.drain();
  g_router.drain();
  if (!g_worker.log.empty()) {
    std::fprintf(stderr, "--- worker log ---\n%s\n", g_worker.log.c_str());
  }
  if (!g_router.log.empty()) {
    std::fprintf(stderr, "--- router log ---\n%s\n", g_router.log.c_str());
  }
}

#define BF_REQUIRE(cond)                                                                 \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "REQUIRE FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
      print_logs();                                                                      \
      g_worker.stop();                                                                   \
      g_router.stop();                                                                   \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(static_cast<char>(c)); break;
    }
  }
  return out;
}

std::string expected_chatml() {
  const std::string system = "You are a test.";
  const std::string user = "Say \"hi\"\nnow";
  std::string out;
  out.append("<|im_start|>system\n");
  out.append(system);
  out.append("<|im_end|>\n<|im_start|>user\n");
  out.append(user);
  out.append("<|im_end|>\n<|im_start|>assistant\n");
  out.append("<think>\n\n</think>\n\n");
  return out;
}

std::string expected_chatml_with_noop_tool() {
  const std::string system =
      "You are a test.\n\n"
      "# Tools\n\n"
      "You may call one or more functions to assist with the user query.\n\n"
      "You are provided with function signatures within <tools></tools> XML tags:\n"
      "<tools>\n"
      "{\"type\": \"function\", \"function\": {\"name\": \"noop\", \"description\": \"\", "
      "\"parameters\": {\"type\":\"object\",\"properties\":{}}}}\n"
      "</tools>\n\n"
      "For each function call, return a json object with function name and "
      "arguments within <tool_call></tool_call> XML tags:\n"
      "<tool_call>\n"
      "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
      "</tool_call>";
  const std::string user = "Say \"hi\"\nnow";
  std::string out;
  out.append("<|im_start|>system\n");
  out.append(system);
  out.append("<|im_end|>\n<|im_start|>user\n");
  out.append(user);
  out.append("<|im_end|>\n<|im_start|>assistant\n");
  out.append("<think>\n\n</think>\n\n");
  return out;
}

std::string chat_body(bool stream) {
  const std::string user = "Say \"hi\"\nnow";
  std::ostringstream o;
  o << "{"
    << "\"model\":\"Qwen4-35B-A3B\","
    << "\"stream\":" << (stream ? "true" : "false") << ","
    << "\"max_tokens\":32,"
    << "\"enable_thinking\":false,"
    << "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"noop\","
    << "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}],"
    << "\"messages\":["
    << "{\"role\":\"system\",\"content\":\"You are a test.\"},"
    << "{\"role\":\"user\",\"content\":\"" << json_escape(user) << "\"}"
    << "]}";
  return o.str();
}

std::string chat_body_sampled(bool stream) {
  const std::string user = "Say \"hi\"\nnow";
  std::ostringstream o;
  o << "{"
    << "\"model\":\"Qwen4-35B-A3B\","
    << "\"stream\":" << (stream ? "true" : "false") << ","
    << "\"max_tokens\":32,"
    << "\"enable_thinking\":false,"
    << "\"temperature\":0.6,"
    << "\"top_p\":0.95,"
    << "\"top_k\":20,"
    << "\"seed\":42,"
    << "\"messages\":["
    << "{\"role\":\"system\",\"content\":\"You are a test.\"},"
    << "{\"role\":\"user\",\"content\":\"" << json_escape(user) << "\"}"
    << "]}";
  return o.str();
}

std::string anthropic_messages_body(bool stream, const std::string& stop_seq = {}) {
  std::ostringstream o;
  o << "{"
    << "\"model\":\"Qwen4-35B-A3B\","
    << "\"max_tokens\":64,"
    << "\"stream\":" << (stream ? "true" : "false") << ","
    << "\"temperature\":0.6,"
    << "\"top_p\":0.95,"
    << "\"top_k\":20,"
    << "\"system\":\"You are a test.\",";
  if (!stop_seq.empty()) {
    o << "\"stop_sequences\":[\"" << json_escape(stop_seq) << "\"],";
  }
  o << "\"messages\":[{\"role\":\"user\",\"content\":\"Say \\\"hi\\\"\\nnow\"}]}";
  return o.str();
}

pid_t spawn_child(const std::vector<std::string>& args, int& read_fd) {
  int fds[2];
  if (::pipe(fds) != 0) return -1;
  ::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
  ::fcntl(fds[1], F_SETFD, FD_CLOEXEC);
  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(fds[0]);
    ::close(fds[1]);
    return -1;
  }
  if (pid == 0) {
    ::dup2(fds[1], STDOUT_FILENO);
    ::dup2(fds[1], STDERR_FILENO);
    ::close(fds[0]);
    ::close(fds[1]);
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const std::string& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);
    ::execv(args[0].c_str(), argv.data());
    std::perror("execv");
    _exit(127);
  }
  ::close(fds[1]);
  read_fd = fds[0];
  return pid;
}

bool parse_listen_port(const std::string& log, uint16_t& port) {
  const auto key = log.rfind("listening on ");
  if (key == std::string::npos) return false;
  const auto eol = log.find('\n', key);
  if (eol == std::string::npos) return false;
  const auto colon = log.rfind(':', eol);
  if (colon == std::string::npos || colon < key) return false;
  const int p = std::atoi(log.c_str() + colon + 1);
  if (p <= 0 || p > 65535) return false;
  port = static_cast<uint16_t>(p);
  return true;
}

bool wait_for_port(Child& child, uint16_t& port) {
  int waited = 0;
  while (waited < 5000) {
    int status = 0;
    if (child.pid > 0 && ::waitpid(child.pid, &status, WNOHANG) == child.pid) {
      child.pid = -1;
      child.drain();
      return false;
    }
    if (child.log_fd >= 0) {
      pollfd pfd{};
      pfd.fd = child.log_fd;
      pfd.events = POLLIN;
      if (::poll(&pfd, 1, 50) > 0) {
        char buf[1024];
        const ssize_t n = ::read(child.log_fd, buf, sizeof(buf));
        if (n > 0) child.log.append(buf, static_cast<size_t>(n));
      }
    } else {
      ::usleep(50 * 1000);
    }
    waited += 50;
    if (parse_listen_port(child.log, port)) return true;
  }
  child.drain();
  return false;
}

int connect_local(uint16_t port) {
  for (int attempt = 0; attempt < 40; ++attempt) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
      ::close(fd);
      return -1;
    }
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      int one = 1;
      ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
      ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
      timeval tv{};
      tv.tv_sec = 5;
      tv.tv_usec = 0;
      ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
      return fd;
    }
    ::close(fd);
    ::usleep(50 * 1000);
  }
  return -1;
}

std::optional<size_t> header_content_length(const std::string& head) {
  std::string lower = head;
  for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  const auto pos = lower.find("content-length:");
  if (pos == std::string::npos) return std::nullopt;
  size_t i = pos + std::strlen("content-length:");
  while (i < lower.size() && (lower[i] == ' ' || lower[i] == '\t')) ++i;
  if (i >= lower.size() || lower[i] < '0' || lower[i] > '9') return std::nullopt;
  char* end = nullptr;
  const unsigned long long n = std::strtoull(lower.c_str() + i, &end, 10);
  if (end == lower.c_str() + i) return std::nullopt;
  return static_cast<size_t>(n);
}

std::string http_exchange(uint16_t port, const std::string& raw) {
  const int fd = connect_local(port);
  if (fd < 0) return {};
  size_t off = 0;
  while (off < raw.size()) {
    const ssize_t n = ::send(fd, raw.data() + off, raw.size() - off, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return {};
    }
    if (n == 0) {
      ::close(fd);
      return {};
    }
    off += static_cast<size_t>(n);
  }
  std::string buf;
  char tmp[8192];
  while (true) {
    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    buf.append(tmp, static_cast<size_t>(n));
    const auto hend = buf.find("\r\n\r\n");
    if (hend == std::string::npos) {
      if (buf.size() > (1u << 20)) break;
      continue;
    }
    if (const auto clen = header_content_length(buf.substr(0, hend))) {
      if (buf.size() >= hend + 4 + *clen) break;
    } else if (buf.find("data: [DONE]") != std::string::npos ||
               buf.find("event: message_stop\n") != std::string::npos) {
      break;
    }
    if (buf.size() > (8u << 20)) break;
  }
  ::close(fd);
  return buf;
}

int http_status(const std::string& resp) {
  if (resp.compare(0, 5, "HTTP/") != 0) return 0;
  const auto sp = resp.find(' ');
  if (sp == std::string::npos) return 0;
  return std::atoi(resp.c_str() + sp + 1);
}

std::string http_body(const std::string& resp) {
  const auto p = resp.find("\r\n\r\n");
  if (p == std::string::npos) return {};
  return resp.substr(p + 4);
}

bool parse_json_string_at(const std::string& s, size_t& i, std::string& out) {
  if (i >= s.size() || s[i] != '"') return false;
  ++i;
  out.clear();
  while (i < s.size()) {
    const char c = s[i++];
    if (c == '"') return true;
    if (c != '\\') {
      out.push_back(c);
      continue;
    }
    if (i >= s.size()) return false;
    const char e = s[i++];
    if (e == 'n') out.push_back('\n');
    else if (e == 'r') out.push_back('\r');
    else if (e == 't') out.push_back('\t');
    else if (e == 'u') {
      if (i + 4 > s.size()) return false;
      i += 4;
    } else {
      out.push_back(e);
    }
  }
  return false;
}

bool json_string_field(const std::string& s, const std::string& key, std::string& out) {
  const std::string needle = "\"" + key + "\"";
  size_t pos = 0;
  while ((pos = s.find(needle, pos)) != std::string::npos) {
    size_t i = pos + needle.size();
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    if (i >= s.size() || s[i] != ':') {
      pos += needle.size();
      continue;
    }
    ++i;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    if (i < s.size() && s[i] == '"') return parse_json_string_at(s, i, out);
    pos += needle.size();
  }
  return false;
}

std::optional<unsigned long long> json_uint_last(const std::string& s, const char* key) {
  const std::string needle = std::string("\"") + key + "\":";
  const auto pos = s.rfind(needle);
  if (pos == std::string::npos) return std::nullopt;
  size_t i = pos + needle.size();
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  if (i >= s.size() || s[i] < '0' || s[i] > '9') return std::nullopt;
  char* end = nullptr;
  const unsigned long long n = std::strtoull(s.c_str() + i, &end, 10);
  if (end == s.c_str() + i) return std::nullopt;
  return n;
}

std::string assemble_sse(const std::string& body, bool& saw_done, bool& saw_stop) {
  saw_done = body.find("data: [DONE]\n\n") != std::string::npos;
  saw_stop = false;
  std::string out;
  size_t i = 0;
  while (i < body.size()) {
    size_t eol = body.find('\n', i);
    if (eol == std::string::npos) eol = body.size();
    std::string line = body.substr(i, eol - i);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    i = eol < body.size() ? eol + 1 : body.size();
    if (line.rfind("data:", 0) != 0) continue;
    std::string data = line.substr(5);
    if (!data.empty() && data.front() == ' ') data.erase(data.begin());
    if (data == "[DONE]") continue;
    if (data.find("\"finish_reason\":\"stop\"") != std::string::npos) saw_stop = true;
    std::string piece;
    if (json_string_field(data, "content", piece)) out += piece;
  }
  return out;
}

std::string assemble_anthropic_sse(const std::string& body,
                                   bool& saw_start,
                                   bool& saw_delta,
                                   bool& saw_stop,
                                   std::string& stop_reason_out) {
  saw_start = false;
  saw_delta = false;
  saw_stop = false;
  stop_reason_out.clear();
  std::string out;
  std::string cur_event;
  size_t i = 0;
  while (i < body.size()) {
    size_t eol = body.find('\n', i);
    if (eol == std::string::npos) eol = body.size();
    std::string line = body.substr(i, eol - i);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    i = eol < body.size() ? eol + 1 : body.size();
    if (line.empty()) {
      cur_event.clear();
      continue;
    }
    if (line.rfind("event:", 0) == 0) {
      cur_event = line.substr(6);
      if (!cur_event.empty() && cur_event.front() == ' ') cur_event.erase(cur_event.begin());
      continue;
    }
    if (line.rfind("data:", 0) != 0) continue;
    std::string data = line.substr(5);
    if (!data.empty() && data.front() == ' ') data.erase(data.begin());
    if (cur_event == "message_start") {
      saw_start = true;
    } else if (cur_event == "content_block_delta") {
      saw_delta = true;
      std::string piece;
      if (json_string_field(data, "text", piece)) out += piece;
    } else if (cur_event == "message_delta") {
      json_string_field(data, "stop_reason", stop_reason_out);
    } else if (cur_event == "message_stop") {
      saw_stop = true;
    }
  }
  return out;
}

std::string http_get(uint16_t port, const std::string& path) {
  std::ostringstream req;
  req << "GET " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1\r\n"
      << "Connection: close\r\n\r\n";
  return http_exchange(port, req.str());
}

std::string http_post_json(uint16_t port, const std::string& path, const std::string& body) {
  std::ostringstream req;
  req << "POST " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1\r\n"
      << "Content-Type: application/json\r\n"
      << "X-Session-Id: e2e-session\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << body;
  return http_exchange(port, req.str());
}

void check_usage(const std::string& body, const std::string& content, size_t prompt_bytes) {
  const auto prompt_tokens = json_uint_last(body, "prompt_tokens");
  const auto completion_tokens = json_uint_last(body, "completion_tokens");
  const auto total_tokens = json_uint_last(body, "total_tokens");
  BF_REQUIRE(prompt_tokens.has_value());
  BF_REQUIRE(completion_tokens.has_value());
  BF_REQUIRE(total_tokens.has_value());
  BF_REQUIRE(*prompt_tokens == prompt_bytes / 4);
  const unsigned long long expect_chunks = (content.size() + 11ull) / 12ull;
  BF_REQUIRE(*completion_tokens == expect_chunks);
  BF_REQUIRE(*total_tokens == *prompt_tokens + *completion_tokens);
  BF_REQUIRE(expect_chunks > 0);
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);

  std::string worker_bin;
  std::string router_bin;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--worker-bin" && i + 1 < argc) {
      worker_bin = argv[++i];
    } else if (a == "--router-bin" && i + 1 < argc) {
      router_bin = argv[++i];
    } else if (a == "-h" || a == "--help") {
      std::fprintf(stderr,
                   "usage: router_worker_e2e_test --worker-bin PATH --router-bin PATH\n");
      return 0;
    }
  }
  if (worker_bin.empty() || router_bin.empty()) {
    std::fprintf(stderr, "usage: router_worker_e2e_test --worker-bin PATH --router-bin PATH\n");
    return 2;
  }

  int worker_log = -1;
  g_worker.pid = spawn_child({worker_bin, "--bind", "127.0.0.1", "--port", "0"}, worker_log);
  g_worker.log_fd = worker_log;
  BF_REQUIRE(g_worker.pid > 0);

  uint16_t worker_port = 0;
  BF_REQUIRE(wait_for_port(g_worker, worker_port));

  int router_log = -1;
  g_router.pid = spawn_child(
      {router_bin, "--bind", "127.0.0.1", "--port", "0", "--model-name", "blackfold-e2e-model",
       "--worker", "127.0.0.1:" + std::to_string(worker_port)},
      router_log);
  g_router.log_fd = router_log;
  BF_REQUIRE(g_router.pid > 0);

  uint16_t router_port = 0;
  BF_REQUIRE(wait_for_port(g_router, router_port));

  const std::string health = http_get(router_port, "/health");
  BF_REQUIRE(http_status(health) == 200);
  const std::string health_body = http_body(health);
  BF_REQUIRE(health_body.find("\"status\":\"ok\"") != std::string::npos);
  BF_REQUIRE(health_body.find("\"workers\":1") != std::string::npos);

  const std::string models = http_get(router_port, "/v1/models");
  BF_REQUIRE(http_status(models) == 200);
  const std::string models_body = http_body(models);
  BF_REQUIRE(models_body.find("\"id\":\"blackfold-e2e-model\"") != std::string::npos);
  BF_REQUIRE(models_body.find("\"object\":\"list\"") != std::string::npos);

  const std::string expect_plain = expected_chatml();
  const std::string expect_tools = expected_chatml_with_noop_tool();
  const std::string marker_tools = "received " + std::to_string(expect_tools.size()) + " bytes";

  const std::string plain = http_post_json(router_port, "/v1/chat/completions", chat_body(false));
  BF_REQUIRE(http_status(plain) == 200);
  const std::string plain_body = http_body(plain);
  BF_REQUIRE(plain_body.find("\"object\":\"chat.completion\"") != std::string::npos);
  BF_REQUIRE(plain_body.find("\"created\":") != std::string::npos);
  BF_REQUIRE(plain_body.find("\"finish_reason\":\"stop\"") != std::string::npos);
  BF_REQUIRE(plain_body.find("\"model\":\"Qwen4-35B-A3B\"") != std::string::npos);
  std::string plain_content;
  BF_REQUIRE(json_string_field(plain_body, "content", plain_content));
  BF_REQUIRE(plain_content.find("Blackfold M0") != std::string::npos);
  BF_REQUIRE(plain_content.find(marker_tools) != std::string::npos);
  check_usage(plain_body, plain_content, expect_tools.size());

  const std::string streamed = http_post_json(router_port, "/v1/chat/completions", chat_body(true));
  BF_REQUIRE(http_status(streamed) == 200);
  BF_REQUIRE(streamed.find("text/event-stream") != std::string::npos);
  const std::string sse = http_body(streamed);
  BF_REQUIRE(sse.find("\"delta\":{\"role\":\"assistant\"}") != std::string::npos);
  BF_REQUIRE(sse.find("data: [DONE]\n\n") != std::string::npos);
  const auto stop_at = sse.find("\"finish_reason\":\"stop\"");
  const auto done_at = sse.find("data: [DONE]\n\n");
  BF_REQUIRE(stop_at != std::string::npos && done_at != std::string::npos && stop_at < done_at);
  bool saw_done = false;
  bool saw_stop = false;
  const std::string assembled = assemble_sse(sse, saw_done, saw_stop);
  BF_REQUIRE(saw_done);
  BF_REQUIRE(saw_stop);
  BF_REQUIRE(assembled == plain_content);
  BF_REQUIRE(sse.find("\"object\":\"chat.completion.chunk\"") != std::string::npos);
  check_usage(sse, assembled, expect_tools.size());

  // OpenAI /v1/chat/completions with sampling params (wire_flags::kSampling round-trip).
  const std::string marker_plain = "received " + std::to_string(expect_plain.size()) + " bytes";
  const std::string sampled =
      http_post_json(router_port, "/v1/chat/completions", chat_body_sampled(false));
  BF_REQUIRE(http_status(sampled) == 200);
  const std::string sampled_body = http_body(sampled);
  BF_REQUIRE(sampled_body.find("\"finish_reason\":\"stop\"") != std::string::npos);
  std::string sampled_content;
  BF_REQUIRE(json_string_field(sampled_body, "content", sampled_content));
  BF_REQUIRE(sampled_content.find("Blackfold M0") != std::string::npos);
  BF_REQUIRE(sampled_content.find(marker_plain) != std::string::npos);
  check_usage(sampled_body, sampled_content, expect_plain.size());

  const std::string sampled_sse_resp =
      http_post_json(router_port, "/v1/chat/completions", chat_body_sampled(true));
  BF_REQUIRE(http_status(sampled_sse_resp) == 200);
  bool samp_done = false;
  bool samp_stop = false;
  const std::string samp_assembled = assemble_sse(http_body(sampled_sse_resp), samp_done, samp_stop);
  BF_REQUIRE(samp_done);
  BF_REQUIRE(samp_stop);
  BF_REQUIRE(samp_assembled == sampled_content);

  // Anthropic POST /v1/messages (non-streaming JSON).
  const std::string msg_plain =
      http_post_json(router_port, "/v1/messages", anthropic_messages_body(false));
  BF_REQUIRE(http_status(msg_plain) == 200);
  const std::string msg_plain_body = http_body(msg_plain);
  BF_REQUIRE(msg_plain_body.find("\"type\":\"message\"") != std::string::npos);
  BF_REQUIRE(msg_plain_body.find("\"role\":\"assistant\"") != std::string::npos);
  BF_REQUIRE(msg_plain_body.find("\"stop_reason\":\"end_turn\"") != std::string::npos);
  std::string msg_plain_text;
  BF_REQUIRE(json_string_field(msg_plain_body, "text", msg_plain_text));
  BF_REQUIRE(msg_plain_text.find("Blackfold M0") != std::string::npos);
  BF_REQUIRE(msg_plain_text.find(marker_plain) != std::string::npos);

  // Anthropic POST /v1/messages (streaming SSE).
  const std::string msg_stream =
      http_post_json(router_port, "/v1/messages", anthropic_messages_body(true));
  BF_REQUIRE(http_status(msg_stream) == 200);
  BF_REQUIRE(msg_stream.find("text/event-stream") != std::string::npos);
  const std::string msg_sse = http_body(msg_stream);
  const auto ms_start = msg_sse.find("event: message_start\n");
  const auto ms_delta = msg_sse.find("event: content_block_delta\n");
  const auto ms_stop = msg_sse.find("event: message_stop\n");
  BF_REQUIRE(ms_start != std::string::npos);
  BF_REQUIRE(ms_delta != std::string::npos);
  BF_REQUIRE(ms_stop != std::string::npos);
  BF_REQUIRE(ms_start < ms_delta && ms_delta < ms_stop);
  bool anth_start = false;
  bool anth_delta = false;
  bool anth_stop = false;
  std::string anth_stop_reason;
  const std::string anth_assembled =
      assemble_anthropic_sse(msg_sse, anth_start, anth_delta, anth_stop, anth_stop_reason);
  BF_REQUIRE(anth_start);
  BF_REQUIRE(anth_delta);
  BF_REQUIRE(anth_stop);
  BF_REQUIRE(anth_stop_reason == "end_turn");
  BF_REQUIRE(anth_assembled == msg_plain_text);

  // Anthropic POST /v1/messages with stop_sequences (streaming SSE).
  const std::string msg_stopseq =
      http_post_json(router_port, "/v1/messages", anthropic_messages_body(true, "bytes."));
  BF_REQUIRE(http_status(msg_stopseq) == 200);
  bool ss_start = false;
  bool ss_delta = false;
  bool ss_stop = false;
  std::string ss_reason;
  const std::string ss_text =
      assemble_anthropic_sse(http_body(msg_stopseq), ss_start, ss_delta, ss_stop, ss_reason);
  BF_REQUIRE(ss_start && ss_delta && ss_stop);
  BF_REQUIRE(ss_reason == "stop_sequence");
  BF_REQUIRE(ss_text.find("bytes.") == std::string::npos);
  BF_REQUIRE(ss_text.find("received ") != std::string::npos);

  // Anthropic POST /v1/messages invalid request -> HTTP 400 error JSON.
  const std::string msg_bad = http_post_json(router_port, "/v1/messages", "{\"model\":\"x\"}");
  BF_REQUIRE(http_status(msg_bad) == 400);
  BF_REQUIRE(http_body(msg_bad).find("\"invalid_request_error\"") != std::string::npos);

  // Anthropic POST /v1/messages/count_tokens.
  const std::string count_resp =
      http_post_json(router_port, "/v1/messages/count_tokens", anthropic_messages_body(false));
  BF_REQUIRE(http_status(count_resp) == 200);
  const auto counted = json_uint_last(http_body(count_resp), "input_tokens");
  BF_REQUIRE(counted.has_value());
  BF_REQUIRE(*counted == (expect_plain.size() + 3u) / 4u);

  // POST /tokenize.
  const std::string tok_resp =
      http_post_json(router_port, "/tokenize", "{\"content\":\"hello blackfold world\"}");
  BF_REQUIRE(http_status(tok_resp) == 200);
  const std::string tok_body = http_body(tok_resp);
  BF_REQUIRE(tok_body.find("\"tokens\":[") != std::string::npos);
  const auto tok_count = json_uint_last(tok_body, "count");
  BF_REQUIRE(tok_count.has_value());
  BF_REQUIRE(*tok_count == (std::strlen("hello blackfold world") + 3u) / 4u);

  // Distinct message IDs across sequential Anthropic & OpenAI requests (boot nonce + monotonic rid).
  const std::string msg_seq1 =
      http_post_json(router_port, "/v1/messages", anthropic_messages_body(false));
  const std::string msg_seq2 =
      http_post_json(router_port, "/v1/messages", anthropic_messages_body(false));
  BF_REQUIRE(http_status(msg_seq1) == 200 && http_status(msg_seq2) == 200);
  std::string msg_id1, msg_id2;
  BF_REQUIRE(json_string_field(http_body(msg_seq1), "id", msg_id1));
  BF_REQUIRE(json_string_field(http_body(msg_seq2), "id", msg_id2));
  BF_REQUIRE(msg_id1 != msg_id2);
  BF_REQUIRE(msg_id1.rfind("msg_bf_", 0) == 0);
  BF_REQUIRE(msg_id2.rfind("msg_bf_", 0) == 0);
  // Expect `msg_bf_<8-hex>_<rid>`: at least two underscores after `msg_bf_`.
  BF_REQUIRE(msg_id1.find('_', 7) != std::string::npos);
  BF_REQUIRE(msg_id2.find('_', 7) != std::string::npos);

  const std::string oai_seq1 =
      http_post_json(router_port, "/v1/chat/completions", chat_body_sampled(false));
  const std::string oai_seq2 =
      http_post_json(router_port, "/v1/chat/completions", chat_body_sampled(false));
  BF_REQUIRE(http_status(oai_seq1) == 200 && http_status(oai_seq2) == 200);
  std::string oai_id1, oai_id2;
  BF_REQUIRE(json_string_field(http_body(oai_seq1), "id", oai_id1));
  BF_REQUIRE(json_string_field(http_body(oai_seq2), "id", oai_id2));
  BF_REQUIRE(oai_id1 != oai_id2);

  // OpenAI multi-turn history with assistant `tool_calls` + `role:"tool"` renders `<tool_call>` + `<tool_response>`.
  {
    const std::string mt_req =
        R"json({"model":"Qwen4-35B-A3B","stream":false,"max_tokens":32,"enable_thinking":false,"messages":[)json"
        R"json({"role":"user","content":"List files"},)json"
        R"json({"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"cmd\":\"ls\"}"}}]},)json"
        R"json({"role":"tool","tool_call_id":"call_1","content":"README.md"}]})json";
    const std::string expect_mt =
        "<|im_start|>user\nList files<|im_end|>\n"
        "<|im_start|>assistant\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"cmd\":\"ls\"}}\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nREADME.md\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const std::string mt_resp = http_post_json(router_port, "/v1/chat/completions", mt_req);
    BF_REQUIRE(http_status(mt_resp) == 200);
    std::string mt_content;
    BF_REQUIRE(json_string_field(http_body(mt_resp), "content", mt_content));
    BF_REQUIRE(mt_content.find("received " + std::to_string(expect_mt.size()) + " bytes") !=
               std::string::npos);
  }

  // Oversized >16 MiB request must return HTTP 413 without ejecting the healthy worker.
  {
    const std::string big_text(16u * 1024u * 1024u + 1024u, 'A');
    const std::string big_anth =
        "{\"model\":\"Qwen4-35B-A3B\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"" +
        big_text + "\"}]}";
    const std::string r413_anth = http_post_json(router_port, "/v1/messages", big_anth);
    BF_REQUIRE(http_status(r413_anth) == 413);
    BF_REQUIRE(http_body(r413_anth).find("\"request_too_large\"") != std::string::npos);

    const std::string big_oai =
        "{\"model\":\"Qwen4-35B-A3B\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"" +
        big_text + "\"}]}";
    const std::string r413_oai = http_post_json(router_port, "/v1/chat/completions", big_oai);
    BF_REQUIRE(http_status(r413_oai) == 413);

    // Worker must still be marked healthy in /metrics AND serve the very next request with 200!
    const std::string metrics = http_get(router_port, "/metrics");
    BF_REQUIRE(http_status(metrics) == 200);
    BF_REQUIRE(http_body(metrics).find("\"healthy\":true") != std::string::npos);

    const std::string after_413 =
        http_post_json(router_port, "/v1/messages", anthropic_messages_body(false));
    BF_REQUIRE(http_status(after_413) == 200);
  }

  // OpenAI GET /ready and GET /v1/models (created field).
  {
    const std::string ready_resp = http_get(router_port, "/ready");
    BF_REQUIRE(http_status(ready_resp) == 200);
    BF_REQUIRE(http_body(ready_resp).find("\"ready\":true") != std::string::npos);

    const std::string models_resp = http_get(router_port, "/v1/models");
    BF_REQUIRE(http_status(models_resp) == 200);
    BF_REQUIRE(http_body(models_resp).find("\"created\":") != std::string::npos);
  }

  // OpenAI POST /v1/chat/completions with `stop` sequence (non-stream + stream).
  {
    const std::string stop_req_ns =
        R"json({"model":"Qwen4-35B-A3B","stream":false,"max_tokens":64,"stop":["bytes."],"messages":[{"role":"user","content":"Hi"}]})json";
    const std::string stop_resp_ns = http_post_json(router_port, "/v1/chat/completions", stop_req_ns);
    BF_REQUIRE(http_status(stop_resp_ns) == 200);
    std::string stop_content;
    BF_REQUIRE(json_string_field(http_body(stop_resp_ns), "content", stop_content));
    BF_REQUIRE(stop_content.find("received ") != std::string::npos);
    BF_REQUIRE(stop_content.find("bytes.") == std::string::npos);
    BF_REQUIRE(http_body(stop_resp_ns).find("\"finish_reason\":\"stop\"") != std::string::npos);

    const std::string stop_req_s =
        R"json({"model":"Qwen4-35B-A3B","stream":true,"max_tokens":64,"stop":"bytes.","messages":[{"role":"user","content":"Hi"}]})json";
    const std::string stop_resp_s = http_post_json(router_port, "/v1/chat/completions", stop_req_s);
    BF_REQUIRE(http_status(stop_resp_s) == 200);
    bool s_done = false, s_stop = false;
    const std::string s_text = assemble_sse(http_body(stop_resp_s), s_done, s_stop);
    BF_REQUIRE(s_done && s_stop);
    BF_REQUIRE(s_text.find("received ") != std::string::npos);
    BF_REQUIRE(s_text.find("bytes.") == std::string::npos);
  }

  // Legacy POST /v1/completions (non-stream + stream + stop).
  {
    const std::string c_req =
        R"json({"model":"Qwen4-35B-A3B","prompt":"Hello world","max_tokens":32,"stop":["bytes."],"stream":false})json";
    const std::string c_resp = http_post_json(router_port, "/v1/completions", c_req);
    BF_REQUIRE(http_status(c_resp) == 200);
    const std::string c_body = http_body(c_resp);
    BF_REQUIRE(c_body.find("\"object\":\"text_completion\"") != std::string::npos);
    std::string c_text;
    BF_REQUIRE(json_string_field(c_body, "text", c_text));
    BF_REQUIRE(c_text.find("received 11 ") != std::string::npos);
    BF_REQUIRE(c_text.find("bytes.") == std::string::npos);

    const std::string cs_req =
        R"json({"model":"Qwen4-35B-A3B","prompt":"Hello world","max_tokens":32,"stream":true})json";
    const std::string cs_resp = http_post_json(router_port, "/v1/completions", cs_req);
    BF_REQUIRE(http_status(cs_resp) == 200);
    BF_REQUIRE(http_body(cs_resp).find("data: [DONE]") != std::string::npos);
    BF_REQUIRE(http_body(cs_resp).find("\"object\":\"text_completion\"") != std::string::npos);
  }

  // SparkModelBench parity: /v1/completions with integer token-ID array + prompt_tokens_details.cached_tokens.
  {
    const std::string tid_req =
        R"json({"model":"Qwen4-35B-A3B","prompt":[100,101,102,103,104,105,106,107,108,109,110,111],"max_tokens":1,"temperature":0})json";
    const std::string tid_resp = http_post_json(router_port, "/v1/completions", tid_req);
    BF_REQUIRE(http_status(tid_resp) == 200);
    const std::string tid_body = http_body(tid_resp);
    BF_REQUIRE(tid_body.find("\"object\":\"text_completion\"") != std::string::npos);
    BF_REQUIRE(tid_body.find("\"prompt_tokens_details\":{\"cached_tokens\":0}") != std::string::npos);
    const auto pt = json_uint_last(tid_body, "prompt_tokens");
    const auto ct = json_uint_last(tid_body, "completion_tokens");
    BF_REQUIRE(pt.has_value() && *pt == 12u);
    BF_REQUIRE(ct.has_value() && *ct == 1u);

    // Streaming token-ID /v1/completions
    const std::string tid_sreq =
        R"json({"model":"Qwen4-35B-A3B","prompt":[100,101,102,103,104,105],"max_tokens":2,"temperature":0,"stream":true})json";
    const std::string tid_sresp = http_post_json(router_port, "/v1/completions", tid_sreq);
    BF_REQUIRE(http_status(tid_sresp) == 200);
    const std::string tid_sbody = http_body(tid_sresp);
    BF_REQUIRE(tid_sbody.find("data: [DONE]") != std::string::npos);
    BF_REQUIRE(tid_sbody.find("\"prompt_tokens_details\":{\"cached_tokens\":0}") != std::string::npos);
    const auto spt = json_uint_last(tid_sbody, "prompt_tokens");
    const auto sct = json_uint_last(tid_sbody, "completion_tokens");
    BF_REQUIRE(spt.has_value() && *spt == 6u);
    BF_REQUIRE(sct.has_value() && *sct == 2u);
  }

  // SparkModelBench parity: /v1/completions prompt logprobs (echo=true+logprobs=1 AND prompt_logprobs=0).
  {
    const std::string echo_req =
        R"json({"model":"Qwen4-35B-A3B","prompt":"The quick brown fox jumps over the lazy dog.","max_tokens":1,"temperature":0,"echo":true,"logprobs":1})json";
    const std::string echo_resp = http_post_json(router_port, "/v1/completions", echo_req);
    BF_REQUIRE(http_status(echo_resp) == 200);
    const std::string echo_body = http_body(echo_resp);
    BF_REQUIRE(echo_body.find("\"finish_reason\":\"length\"") != std::string::npos);
    BF_REQUIRE(echo_body.find("\"logprobs\":{") != std::string::npos);
    BF_REQUIRE(echo_body.find("\"token_logprobs\":[null,-1.") != std::string::npos);
    BF_REQUIRE(echo_body.find("\"prompt_tokens_details\":{\"cached_tokens\":0}") != std::string::npos);

    const std::string plp_req =
        R"json({"model":"Qwen4-35B-A3B","prompt":"The quick brown fox jumps over the lazy dog.","max_tokens":1,"temperature":0,"prompt_logprobs":0})json";
    const std::string plp_resp = http_post_json(router_port, "/v1/completions", plp_req);
    BF_REQUIRE(http_status(plp_resp) == 200);
    const std::string plp_body = http_body(plp_resp);
    BF_REQUIRE(plp_body.find("\"prompt_logprobs\":[null,{\"0\":{\"logprob\":-1.") != std::string::npos);
  }

  // SparkModelBench parity: /v1/chat/completions SSE with ignore_eos=true + chat_template_kwargs.
  {
    const std::string ign_req =
        R"json({"model":"Qwen4-35B-A3B","stream":true,"stream_options":{"include_usage":true},"max_tokens":24,"ignore_eos":true,"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"Count to 5"}]})json";
    const std::string ign_resp = http_post_json(router_port, "/v1/chat/completions", ign_req);
    BF_REQUIRE(http_status(ign_resp) == 200);
    const std::string ign_body = http_body(ign_resp);
    BF_REQUIRE(ign_body.find("data: [DONE]") != std::string::npos);
    BF_REQUIRE(ign_body.find("\"prompt_tokens_details\":{\"cached_tokens\":0}") != std::string::npos);
    const auto ct = json_uint_last(ign_body, "completion_tokens");
    BF_REQUIRE(ct.has_value() && *ct == 24u);
  }

  // Legacy OpenAI `functions` + `role:"developer"` injects tools properly.
  {
    const std::string fn_req =
        R"json({"model":"Qwen4-35B-A3B","stream":false,"max_tokens":32,"enable_thinking":false,)json"
        R"json("functions":[{"name":"noop","parameters":{"type":"object","properties":{}}}],)json"
        R"json("messages":[{"role":"developer","content":"You are a test."},{"role":"user","content":"Say \"hi\"\nnow"}]})json";
    const std::string fn_resp = http_post_json(router_port, "/v1/chat/completions", fn_req);
    BF_REQUIRE(http_status(fn_resp) == 200);
    std::string fn_content;
    BF_REQUIRE(json_string_field(http_body(fn_resp), "content", fn_content));
    BF_REQUIRE(fn_content.find("received " + std::to_string(expect_tools.size()) + " bytes") !=
               std::string::npos);
  }

  // Verify GLM-5 and Inkling-2 templates inject OpenAI `tools` + `reasoning_effort` (never silently dropped).
  for (const char* tmpl : {"glm5", "inkling2"}) {
    Child r2;
    const std::vector<std::string> r2_args = {
        router_bin, "--bind", "127.0.0.1", "--port", "0",
        "--chat-template", tmpl, "--max-model-len", "131072",
        "--worker", "127.0.0.1:" + std::to_string(worker_port),
    };
    r2.pid = spawn_child(r2_args, r2.log_fd);
    BF_REQUIRE(r2.pid > 0);
    uint16_t r2_port = 0;
    BF_REQUIRE(wait_for_port(r2, r2_port));

    const std::string m2 = http_get(r2_port, "/v1/models");
    BF_REQUIRE(http_status(m2) == 200);
    BF_REQUIRE(http_body(m2).find("\"max_model_len\":131072") != std::string::npos);

    const std::string no_tools_req =
        R"json({"model":"test","stream":false,"max_tokens":32,"reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]})json";
    const std::string with_tools_req =
        R"json({"model":"test","stream":false,"max_tokens":32,"reasoning_effort":"none","tools":[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"messages":[{"role":"user","content":"hi"}]})json";
    const std::string resp_no = http_post_json(r2_port, "/v1/chat/completions", no_tools_req);
    const std::string resp_yes = http_post_json(r2_port, "/v1/chat/completions", with_tools_req);
    BF_REQUIRE(http_status(resp_no) == 200 && http_status(resp_yes) == 200);
    std::string c_no, c_yes;
    BF_REQUIRE(json_string_field(http_body(resp_no), "content", c_no));
    BF_REQUIRE(json_string_field(http_body(resp_yes), "content", c_yes));
    // Prompt with tools MUST be substantially larger than prompt without tools!
    auto extract_bytes = [](const std::string& s) -> size_t {
      const auto p = s.find("received ");
      if (p == std::string::npos) return 0;
      return static_cast<size_t>(std::strtoull(s.c_str() + p + 9, nullptr, 10));
    };
    BF_REQUIRE(extract_bytes(c_no) > 0u);
    BF_REQUIRE(extract_bytes(c_yes) > extract_bytes(c_no) + 150u);

    // Also verify `reasoning_effort:"low"` enables thinking mode (on glm5 -> reasoning_content).
    if (std::strcmp(tmpl, "glm5") == 0) {
      const std::string think_req =
          R"json({"model":"test","stream":false,"max_tokens":32,"reasoning_effort":"low","messages":[{"role":"user","content":"hi"}]})json";
      const std::string resp_think = http_post_json(r2_port, "/v1/chat/completions", think_req);
      BF_REQUIRE(http_status(resp_think) == 200);
      std::string rc;
      BF_REQUIRE(json_string_field(http_body(resp_think), "reasoning_content", rc));
      BF_REQUIRE(extract_bytes(rc) > 0u);
    }
    r2.stop();
  }

  g_worker.stop();
  g_router.stop();
  BF_REQUIRE(g_worker.pid < 0);
  BF_REQUIRE(g_router.pid < 0);

  std::printf("router_worker_e2e_test: PASS (worker=%u router=%u prompt=%zu tools_prompt=%zu)\n",
              static_cast<unsigned>(worker_port), static_cast<unsigned>(router_port),
              expect_plain.size(), expect_tools.size());
  return 0;
}
