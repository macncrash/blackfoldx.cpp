// Blackfold M0 Router: OpenAI-compatible HTTP/SSE front door translating
// directly onto bf_transport persistent binary TCP workers with O(1) sticky
// session_hash % N routing.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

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

std::atomic<uint64_t> g_req_id{1};

bool write_all(int fd, const char* buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, buf + off, len - off, 0);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool send_http(int fd, int status, const std::string& ct, const std::string& body) {
  const char* text = (status == 200) ? "OK" : (status == 400 ? "Bad Request" :
                     (status == 404 ? "Not Found" : "Service Unavailable"));
  std::ostringstream out;
  out << "HTTP/1.1 " << status << " " << text << "\r\n"
      << "Content-Type: " << ct << "\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << body;
  std::string s = out.str();
  return write_all(fd, s.data(), s.size());
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out += c;
    }
  }
  return out;
}

std::optional<std::string> json_string_field(const std::string& body, const std::string& key) {
  std::string needle = "\"" + key + "\"";
  auto pos = body.find(needle);
  if (pos == std::string::npos) return std::nullopt;
  pos = body.find(':', pos + needle.size());
  if (pos == std::string::npos) return std::nullopt;
  ++pos;
  while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) ++pos;
  if (pos >= body.size() || body[pos] != '"') return std::nullopt;
  ++pos;
  std::string out;
  while (pos < body.size() && body[pos] != '"') {
    if (body[pos] == '\\' && pos + 1 < body.size()) {
      ++pos;
      out += (body[pos] == 'n') ? '\n' : body[pos];
    } else {
      out += body[pos];
    }
    ++pos;
  }
  return out;
}

bool json_bool_field(const std::string& body, const std::string& key, bool def) {
  std::string needle = "\"" + key + "\"";
  auto pos = body.find(needle);
  if (pos == std::string::npos) return def;
  pos = body.find(':', pos + needle.size());
  if (pos == std::string::npos) return def;
  ++pos;
  while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) ++pos;
  if (body.compare(pos, 4, "true") == 0) return true;
  if (body.compare(pos, 5, "false") == 0) return false;
  return def;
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
    ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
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
  while (std::getline(head, line) && !line.empty() && line != "\r") {
    auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string k = line.substr(0, colon);
    std::string v = line.substr(colon + 1);
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
    while (!v.empty() && (v.back() == '\r' || v.back() == '\n')) v.pop_back();
    req.headers[k] = v;
  }
  size_t clen = 0;
  if (auto it = req.headers.find("Content-Length"); it != req.headers.end()) {
    clen = std::stoul(it->second);
  }
  size_t bstart = hend + 4;
  while (buf.size() - bstart < clen) {
    ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
    if (n <= 0) return false;
    buf.append(chunk, static_cast<size_t>(n));
  }
  req.body = buf.substr(bstart, clen);
  return true;
}

void handle_client(int fd, std::vector<std::unique_ptr<WorkerEndpoint>>& workers) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

  HttpRequest req;
  if (!read_http(fd, req)) {
    ::close(fd);
    return;
  }

  if (req.path == "/health") {
    send_http(fd, 200, "application/json",
              "{\"status\":\"ok\",\"transport\":\"bf_transport_v1\"}");
    ::close(fd);
    return;
  }

  if (req.path == "/v1/models") {
    send_http(fd, 200, "application/json",
              "{\"object\":\"list\",\"data\":[{\"id\":\"Qwen4-35B-A3B\","
              "\"object\":\"model\",\"owned_by\":\"blackfold\"}]}");
    ::close(fd);
    return;
  }

  if (req.path != "/v1/chat/completions") {
    send_http(fd, 404, "application/json", "{\"error\":\"not found\"}");
    ::close(fd);
    return;
  }

  std::string model = json_string_field(req.body, "model").value_or("Qwen4-35B-A3B");
  std::string prompt = json_string_field(req.body, "content")
                           .value_or(json_string_field(req.body, "prompt").value_or(""));
  bool stream = json_bool_field(req.body, "stream", false);

  // Stateless O(1) sticky routing: X-Session-Id header or prompt prefix hash.
  std::string session_key = req.headers.count("X-Session-Id")
                                ? req.headers["X-Session-Id"]
                                : prompt.substr(0, std::min<size_t>(prompt.size(), 256));
  uint32_t shash = bf::session_hash_fnv1a(session_key);
  size_t widx = bf::pick_worker(shash, workers.size());
  auto& worker = *workers[widx];

  uint64_t rid = g_req_id.fetch_add(1, std::memory_order_relaxed);
  bf::FrameHeader hdr{};
  hdr.opcode = bf::Opcode::Req;
  hdr.flags = bf::wire_flags::kText;
  hdr.req_id = rid;
  hdr.session_hash = shash;
  hdr.deadline_ms = 200;

  std::lock_guard<std::mutex> lock(worker.mu);
  if (!worker.ensure_connected() ||
      !worker.conn.send_frame(hdr, reinterpret_cast<const uint8_t*>(prompt.data()),
                              prompt.size())) {
    send_http(fd, 503, "application/json", "{\"error\":\"worker unavailable\"}");
    ::close(fd);
    return;
  }

  if (stream) {
    const std::string sse_head =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if (!write_all(fd, sse_head.data(), sse_head.size())) {
      ::close(fd);
      return;
    }
    bf::Frame frame;
    while (worker.conn.recv_frame(frame)) {
      if (frame.header.opcode == bf::Opcode::Tick) continue;
      if (frame.header.opcode == bf::Opcode::Token) {
        std::string delta(reinterpret_cast<const char*>(frame.payload.data()),
                          frame.payload.size());
        std::string chunk =
            "data: {\"id\":\"bf-" + std::to_string(rid) +
            "\",\"object\":\"chat.completion.chunk\",\"model\":\"" + json_escape(model) +
            "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(delta) +
            "\"}}]}\n\n";
        if (!write_all(fd, chunk.data(), chunk.size())) {
          bf::FrameHeader cancel{};
          cancel.opcode = bf::Opcode::Cancel;
          cancel.flags = bf::wire_flags::kCancel;
          cancel.req_id = rid;
          worker.conn.send_frame(cancel, nullptr, 0);
          break;
        }
      } else if (frame.header.opcode == bf::Opcode::Eos) {
        const std::string done = "data: [DONE]\n\n";
        write_all(fd, done.data(), done.size());
        break;
      } else {
        break;
      }
    }
    ::close(fd);
    return;
  }

  std::string full;
  bf::Frame frame;
  while (worker.conn.recv_frame(frame)) {
    if (frame.header.opcode == bf::Opcode::Token) {
      full.append(reinterpret_cast<const char*>(frame.payload.data()), frame.payload.size());
    } else if (frame.header.opcode == bf::Opcode::Eos ||
               frame.header.opcode == bf::Opcode::Err) {
      break;
    }
  }
  std::string resp =
      "{\"id\":\"bf-" + std::to_string(rid) +
      "\",\"object\":\"chat.completion\",\"model\":\"" + json_escape(model) +
      "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
      json_escape(full) + "\"},\"finish_reason\":\"stop\"}]}";
  send_http(fd, 200, "application/json", resp);
  ::close(fd);
}

}  // namespace

int main(int argc, char** argv) {
  std::string bind_host = "127.0.0.1";
  uint16_t port = 8200;
  std::vector<std::unique_ptr<WorkerEndpoint>> workers;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bind" && i + 1 < argc) {
      bind_host = argv[++i];
    } else if (a == "--port" && i + 1 < argc) {
      port = static_cast<uint16_t>(std::atoi(argv[++i]));
    } else if (a == "--worker" && i + 1 < argc) {
      std::string spec = argv[++i];
      auto colon = spec.rfind(':');
      if (colon == std::string::npos) {
        workers.push_back(std::make_unique<WorkerEndpoint>(spec, 9110));
      } else {
        workers.push_back(std::make_unique<WorkerEndpoint>(
            spec.substr(0, colon), static_cast<uint16_t>(std::atoi(spec.c_str() + colon + 1))));
      }
    } else if (a == "-h" || a == "--help") {
      std::cerr << "usage: blackfold-router [--bind 127.0.0.1] [--port 8200] "
                   "[--worker host:port ...]\n";
      return 0;
    }
  }
  if (workers.empty()) {
    workers.push_back(std::make_unique<WorkerEndpoint>("127.0.0.1", 9110));
  }

  int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (sfd < 0) return 1;
  int one = 1;
  ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) return 1;
  if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) return 1;
  if (::listen(sfd, 64) < 0) return 1;

  std::cerr << "blackfold-router M0 listening on " << bind_host << ":" << port
            << " (" << workers.size() << " worker(s))\n";
  while (true) {
    sockaddr_in peer{};
    socklen_t len = sizeof(peer);
    int cfd = ::accept(sfd, reinterpret_cast<sockaddr*>(&peer), &len);
    if (cfd < 0) continue;
    std::thread(handle_client, cfd, std::ref(workers)).detach();
  }
}
