// blackfold-doctor: Zero-touch read-only pre-flight hardware, RDMA, model, and endpoint checker.
// Prints structured PASS / WARN / FAIL diagnostics with actionable fix commands (or --json).
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "blackfold/host_resources.hpp"

#ifdef BLACKFOLD_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace {

enum class Severity { Pass, Warn, Fail };

struct CheckResult {
  std::string category;
  std::string name;
  Severity sev = Severity::Pass;
  std::string detail;
  std::string fix;
};

std::string sanitize_ascii_preview(const std::string& s, size_t max_len) {
  std::string out;
  out.reserve(std::min(s.size(), max_len));
  for (size_t i = 0; i < s.size() && out.size() < max_len; ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 0x20 && c < 0x7F) {
      out.push_back(static_cast<char>(c));
    } else if (c == '\n' || c == '\r' || c == '\t') {
      out.push_back(' ');
    }
  }
  return out;
}

std::string json_esc(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20 || c >= 0x7F) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", c);
      out += buf;
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

const char* sev_str(Severity s) {
  switch (s) {
    case Severity::Pass: return "PASS";
    case Severity::Warn: return "WARN";
    case Severity::Fail: return "FAIL";
  }
  return "PASS";
}

#ifdef __linux__
std::string read_small_file(const std::string& path) {
  std::ifstream f(path);
  if (!f.is_open()) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  std::string s = ss.str();
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  return s;
}
#endif

void check_host(std::vector<CheckResult>& out) {
  const size_t ram_bytes = bf::detect_host_ram_bytes();
  const double ram_gib = static_cast<double>(ram_bytes) / (1024.0 * 1024.0 * 1024.0);
  const int threads = bf::detect_cpu_threads();
  const long page_sz = ::sysconf(_SC_PAGESIZE);
  const size_t kv_slots = bf::auto_kv_checkpoint_slots(ram_bytes);

  char buf[256];
  std::snprintf(buf, sizeof(buf), "%.1f GiB RAM, %d CPU threads, %ld B page size, auto_kv_slots=%zu",
                ram_gib, threads, page_sz, kv_slots);
  out.push_back({"host", "cpu_ram", ram_bytes > 0 ? Severity::Pass : Severity::Warn, buf, ""});

  rlimit rl{};
  if (::getrlimit(RLIMIT_NOFILE, &rl) == 0) {
    const bool ok = (rl.rlim_cur >= 8192 || rl.rlim_cur == RLIM_INFINITY);
    std::snprintf(buf, sizeof(buf), "RLIMIT_NOFILE soft=%llu hard=%llu",
                  static_cast<unsigned long long>(rl.rlim_cur),
                  static_cast<unsigned long long>(rl.rlim_max));
    out.push_back({"host", "nofile", ok ? Severity::Pass : Severity::Warn, buf,
                   ok ? "" : "ulimit -n 65536 (or LimitNOFILE=65536 in systemd unit)"});
  }

#ifdef __linux__
  const std::string wm = read_small_file("/proc/sys/vm/watermark_boost_factor");
  if (!wm.empty()) {
    const bool ok = (wm == "0");
    out.push_back({"host", "vm_watermark_boost", ok ? Severity::Pass : Severity::Warn,
                   "vm.watermark_boost_factor=" + wm,
                   ok ? "" : "sudo sysctl -w vm.watermark_boost_factor=0"});
  }
  const std::string thp = read_small_file("/sys/kernel/mm/transparent_hugepage/enabled");
  if (!thp.empty()) {
    out.push_back({"host", "transparent_hugepage", Severity::Pass, "THP=" + thp, ""});
  }
#endif
}

void check_cuda(std::vector<CheckResult>& out) {
#ifdef BLACKFOLD_HAS_CUDA
  int count = 0;
  cudaError_t ce = cudaGetDeviceCount(&count);
  if (ce != cudaSuccess || count <= 0) {
    out.push_back({"cuda", "devices", Severity::Fail,
                   std::string("no CUDA devices: ") + cudaGetErrorString(ce),
                   "verify nvidia-smi and CUDA 12.8+/13.x driver installation"});
    return;
  }
  int drv = 0, rt = 0;
  cudaDriverGetVersion(&drv);
  cudaRuntimeGetVersion(&rt);
  char vbuf[128];
  std::snprintf(vbuf, sizeof(vbuf), "%d GPU(s), driver=%d.%d runtime=%d.%d", count, drv / 1000,
                (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10);
  out.push_back({"cuda", "runtime", Severity::Pass, vbuf, ""});

  const size_t host_ram = bf::detect_host_ram_bytes();
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
    bf::GpuProfile gp;
    gp.cc_major = p.major;
    gp.cc_minor = p.minor;
    gp.sm_count = p.multiProcessorCount;
    gp.l2_bytes = p.l2CacheSize;
    gp.vram_bytes = p.totalGlobalMem;
    gp.integrated = (p.integrated != 0);

    size_t cache_b = 0, cache_n = 0;
    bf::auto_prefix_cache_budget(host_ram, gp, cache_b, cache_n);
    const int chunk = bf::auto_prefill_chunk(gp, 131072);
    const int gdn_mc = bf::auto_gdn_macro_chunks(gp.l2_bytes);

    char gbuf[384];
    std::snprintf(
        gbuf, sizeof(gbuf),
        "%s (sm_%d%d, %d SMs, %.1f MiB L2, %.1f GiB %s) -> auto prefill_chunk=%d, gdn_wave=%d, "
        "prefix_cache=%.1f GiB (%zu entries)",
        p.name, p.major, p.minor, p.multiProcessorCount,
        static_cast<double>(p.l2CacheSize) / (1024.0 * 1024.0),
        static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
        gp.integrated ? "unified" : "VRAM", chunk, gdn_mc,
        static_cast<double>(cache_b) / (1024.0 * 1024.0 * 1024.0), cache_n);
    const bool blackwell = (p.major >= 12);
    out.push_back({"cuda", "gpu" + std::to_string(i), blackwell ? Severity::Pass : Severity::Warn,
                   gbuf,
                   blackwell ? "" : "blackfold CUDA kernels target Blackwell SM120a/SM121a"});
  }
#else
  out.push_back({"cuda", "backend", Severity::Pass,
                 "built without CUDA (router/CPU build - normal on macOS)", ""});
#endif
}

void check_rdma(std::vector<CheckResult>& out) {
#ifdef __linux__
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path ib_root("/sys/class/infiniband");
  if (!fs::is_directory(ib_root, ec)) {
    out.push_back({"rdma", "infiniband", Severity::Pass,
                   "no /sys/class/infiniband devices (single-node / TCP mode)", ""});
    return;
  }
  int total = 0, active = 0;
  for (const auto& entry : fs::directory_iterator(ib_root, ec)) {
    if (ec) break;
    const std::string dev = entry.path().filename().string();
    const fs::path ports_dir = entry.path() / "ports";
    std::error_code pec;
    if (!fs::is_directory(ports_dir, pec)) continue;
    for (const auto& port_ent : fs::directory_iterator(ports_dir, pec)) {
      if (pec) break;
      const std::string pnum = port_ent.path().filename().string();
      const std::string pdir = port_ent.path().string();
      const std::string state = read_small_file(pdir + "/state");
      const std::string rate = read_small_file(pdir + "/rate");
      const std::string layer = read_small_file(pdir + "/link_layer");
      const std::string phys = read_small_file(pdir + "/phys_state");
      if (state.empty()) continue;
      ++total;
      const bool is_active = (state.find("ACTIVE") != std::string::npos);
      if (is_active) ++active;
      out.push_back({"rdma", dev + ":" + pnum, is_active ? Severity::Pass : Severity::Warn,
                     "state=" + state + " phys=" + phys + " rate=" + rate + " layer=" + layer,
                     is_active ? "" : ("check QSFP cable / link up on " + dev + " port " + pnum)});
    }
  }
  if (total == 0) {
    out.push_back({"rdma", "infiniband", Severity::Pass, "no RDMA ports present", ""});
  } else if (active == 0) {
    out.push_back({"rdma", "rails_summary", Severity::Warn,
                   "0/" + std::to_string(total) + " RDMA rails ACTIVE",
                   "bring up RoCE interfaces before starting TP=2/TP=4 workers"});
  }
#else
  (void)out;
#endif
}

void check_model_dir(const std::string& dir, std::vector<CheckResult>& out) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) {
    out.push_back({"model", dir, Severity::Fail, "directory does not exist or is unreadable",
                   "verify --model path"});
    return;
  }
  const bool has_cfg = fs::is_regular_file(fs::path(dir) / "config.json", ec);
  const bool has_tok = fs::is_regular_file(fs::path(dir) / "tokenizer.json", ec) ||
                       fs::is_regular_file(fs::path(dir) / "tokenizer.model", ec);
  size_t shards = 0;
  uint64_t total_bytes = 0;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    if (ec) break;
    std::error_code fec;
    if (e.is_regular_file(fec) && e.path().extension() == ".safetensors") {
      ++shards;
      const auto fsz = e.file_size(fec);
      if (!fec) total_bytes += fsz;
    }
  }
  char buf[256];
  std::snprintf(buf, sizeof(buf), "config.json=%s tokenizer=%s safetensors=%zu (%.2f GiB)",
                has_cfg ? "yes" : "NO", has_tok ? "yes" : "NO", shards,
                static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0));
  const bool ok = has_cfg && has_tok && shards > 0;
  out.push_back({"model", dir, ok ? Severity::Pass : Severity::Fail, buf,
                 ok ? "" : "re-download or check incomplete HuggingFace snapshot"});
}

bool parse_host_port(const std::string& spec, std::string& host, uint16_t& port) {
  std::string port_s;
  if (!spec.empty() && spec.front() == '[') {
    const size_t rb = spec.find(']');
    if (rb == std::string::npos || rb + 2 >= spec.size() || spec[rb + 1] != ':') return false;
    host = spec.substr(1, rb - 1);
    port_s = spec.substr(rb + 2);
  } else {
    const size_t colon = spec.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) return false;
    host = spec.substr(0, colon);
    port_s = spec.substr(colon + 1);
  }
  char* end = nullptr;
  const long p = std::strtol(port_s.c_str(), &end, 10);
  if (end == port_s.c_str() || *end != '\0' || p < 1 || p > 65535) return false;
  port = static_cast<uint16_t>(p);
  return !host.empty();
}

bool http_get_simple(const std::string& host, uint16_t port, const std::string& path,
                     int& http_code, std::string& body_out, double& ms_out, std::string& err) {
  auto t0 = std::chrono::steady_clock::now();
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_s = std::to_string(port);
  if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
    err = "DNS/host resolution failed for " + host;
    return false;
  }
  int fd = -1;
  for (addrinfo* rp = res; rp; rp = rp->ai_next) {
    fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (fd < 0) continue;
    timeval tv{};
    tv.tv_sec = 3;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) break;
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);
  if (fd < 0) {
    err = "TCP connect failed to " + host + ":" + port_s;
    return false;
  }
  const std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + host + ":" + port_s +
                          "\r\nConnection: close\r\n\r\n";
#ifdef MSG_NOSIGNAL
  const int send_flags = MSG_NOSIGNAL;
#else
  const int send_flags = 0;
#endif
  if (::send(fd, req.data(), req.size(), send_flags) < 0) {
    ::close(fd);
    err = "HTTP send failed";
    return false;
  }
  std::string resp;
  char tmp[4096];
  ssize_t n = 0;
  while ((n = ::recv(fd, tmp, sizeof(tmp), 0)) > 0) {
    resp.append(tmp, static_cast<size_t>(n));
    if (resp.size() > 65536) break;
  }
  ::close(fd);
  ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const size_t sp1 = resp.find(' ');
  if (sp1 == std::string::npos) {
    err = "malformed HTTP response";
    return false;
  }
  http_code = std::atoi(resp.c_str() + sp1 + 1);
  const size_t hdr_end = resp.find("\r\n\r\n");
  body_out = (hdr_end != std::string::npos) ? resp.substr(hdr_end + 4) : "";
  return true;
}

void check_probe(const std::string& hostport, std::vector<CheckResult>& out) {
  std::string host;
  uint16_t port = 0;
  if (!parse_host_port(hostport, host, port)) {
    out.push_back({"endpoint", hostport, Severity::Fail,
                   "expected HOST:PORT (or [IPv6]:PORT) with port 1..65535", ""});
    return;
  }

  int code = 0;
  std::string body, err;
  double ms = 0.0;
  if (!http_get_simple(host, port, "/health", code, body, ms, err)) {
    out.push_back({"endpoint", hostport + "/health", Severity::Fail, err,
                   "verify blackfold-router service is running on " + hostport});
    return;
  }
  char buf[256];
  std::snprintf(buf, sizeof(buf), "HTTP %d (%.1f ms) %s", code, ms,
                sanitize_ascii_preview(body, 120).c_str());
  out.push_back({"endpoint", hostport + "/health", code == 200 ? Severity::Pass : Severity::Fail,
                 buf, code == 200 ? "" : "check worker health & journalctl logs"});

  int mcode = 0;
  std::string mbody, merr;
  double mms = 0.0;
  if (http_get_simple(host, port, "/v1/models", mcode, mbody, mms, merr) && mcode == 200) {
    out.push_back({"endpoint", hostport + "/v1/models", Severity::Pass,
                   sanitize_ascii_preview(mbody, 200), ""});
  } else {
    out.push_back({"endpoint", hostport + "/v1/models", Severity::Warn,
                   merr.empty() ? ("HTTP " + std::to_string(mcode)) : merr,
                   "verify router exposes OpenAI /v1/models"});
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);
  bool json = false;
  bool strict = false;
  std::vector<std::string> model_dirs;
  std::vector<std::string> probes;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--json") {
      json = true;
    } else if (a == "--strict") {
      strict = true;
    } else if (a == "--model" && i + 1 < argc) {
      model_dirs.emplace_back(argv[++i]);
    } else if (a == "--probe" && i + 1 < argc) {
      probes.emplace_back(argv[++i]);
    } else if (a == "-h" || a == "--help") {
      std::cout << "usage: blackfold-doctor [--json] [--strict] [--model DIR ...] "
                   "[--probe HOST:PORT ...]\n";
      return 0;
    } else {
      std::cerr << "blackfold-doctor: unknown or incomplete option: " << a << "\n";
      return 2;
    }
  }

  std::vector<CheckResult> results;
  check_host(results);
  check_cuda(results);
  check_rdma(results);
  for (const auto& m : model_dirs) check_model_dir(m, results);
  for (const auto& p : probes) check_probe(p, results);

  int n_pass = 0, n_warn = 0, n_fail = 0;
  for (const auto& r : results) {
    if (r.sev == Severity::Pass) ++n_pass;
    else if (r.sev == Severity::Warn) ++n_warn;
    else ++n_fail;
  }

  if (json) {
    std::cout << "{\"pass\":" << n_pass << ",\"warn\":" << n_warn << ",\"fail\":" << n_fail
              << ",\"checks\":[";
    for (size_t i = 0; i < results.size(); ++i) {
      const auto& r = results[i];
      if (i > 0) std::cout << ",";
      std::cout << "{\"category\":\"" << json_esc(r.category) << "\",\"name\":\""
                << json_esc(r.name) << "\",\"status\":\"" << sev_str(r.sev) << "\",\"detail\":\""
                << json_esc(r.detail) << "\"";
      if (!r.fix.empty()) std::cout << ",\"fix\":\"" << json_esc(r.fix) << "\"";
      std::cout << "}";
    }
    std::cout << "]}\n";
  } else {
    std::cout << "blackfold-doctor summary: " << n_pass << " pass, " << n_warn << " warn, "
              << n_fail << " fail\n";
    for (const auto& r : results) {
      std::cout << "  [" << sev_str(r.sev) << "] " << r.category << "." << r.name << ": "
                << r.detail << "\n";
      if (!r.fix.empty()) {
        std::cout << "         fix: " << r.fix << "\n";
      }
    }
  }

  if (n_fail > 0 || (strict && n_warn > 0)) return 1;
  return 0;
}
