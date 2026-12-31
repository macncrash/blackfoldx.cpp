#include "blackfold/dsv41_rdma.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "blackfold/pcore_pin.hpp"

#ifdef BLACKFOLD_HAS_CUDA
#include <cuda_runtime.h>
#endif

#if defined(__linux__) && defined(BLACKFOLD_HAS_IBVERBS)
#include <infiniband/verbs.h>
#endif

namespace bf::dsv41 {

namespace {
std::atomic<bool> g_tp_stop{false};
}  // namespace

void request_tp_stop() noexcept { g_tp_stop.store(true, std::memory_order_release); }
bool tp_stop_requested() noexcept { return g_tp_stop.load(std::memory_order_acquire); }

namespace {

bool set_tcp_opts(int fd) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_BUSY_POLL
  int busy_us = 50;
  ::setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &busy_us, sizeof(busy_us));
#endif
  return true;
}

}  // namespace

Dsv41Link::~Dsv41Link() { close(); }

void Dsv41Link::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool Dsv41Link::open(const std::string& master_host, uint16_t port, uint32_t rank,
                     std::string& err) {
  close();
  if (rank == 0) {
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
      err = std::string("socket failed: ") + std::strerror(errno);
      return false;
    }
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (master_host.empty() || master_host == "0.0.0.0") {
      addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, master_host.c_str(), &addr.sin_addr) != 1) {
      ::close(lfd);
      err = "invalid master bind host: " + master_host;
      return false;
    }
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
      err = std::string("bind failed: ") + std::strerror(errno);
      ::close(lfd);
      return false;
    }
    if (::listen(lfd, 4) < 0) {
      err = std::string("listen failed: ") + std::strerror(errno);
      ::close(lfd);
      return false;
    }
    sockaddr_in peer{};
    socklen_t plen = sizeof(peer);
    int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&peer), &plen);
    ::close(lfd);
    if (cfd < 0) {
      err = std::string("accept failed: ") + std::strerror(errno);
      return false;
    }
    set_tcp_opts(cfd);
    fd_ = cfd;
    return true;
  }

  // Rank 1 retries connecting while Rank 0 loads weights or starts listener.
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, master_host.c_str(), &addr.sin_addr) != 1) {
    err = "invalid master host: " + master_host;
    return false;
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
  while (std::chrono::steady_clock::now() < deadline) {
    int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (cfd < 0) {
      err = std::string("socket failed: ") + std::strerror(errno);
      return false;
    }
    if (::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      set_tcp_opts(cfd);
      fd_ = cfd;
      return true;
    }
    ::close(cfd);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  err = "timed out connecting to TP master " + master_host + ":" + std::to_string(port);
  return false;
}

bool Dsv41Link::send_all(const void* data, size_t len, std::string& err) {
  if (fd_ < 0) {
    err = "link not open";
    return false;
  }
  const auto* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd_, p + off, len - off, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      err = std::string("link send failed: ") + std::strerror(errno);
      return false;
    }
    if (n == 0) {
      err = "link peer closed during send";
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

bool Dsv41Link::recv_all(void* data, size_t len, std::string& err) {
  if (fd_ < 0) {
    err = "link not open";
    return false;
  }
  auto* p = static_cast<uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::recv(fd_, p + off, len - off, 0);
    if (n < 0) {
      if (errno == EINTR) {
        if (tp_stop_requested()) {
          err = "link recv interrupted by stop signal";
          return false;
        }
        continue;
      }
      err = std::string("link recv failed: ") + std::strerror(errno);
      return false;
    }
    if (n == 0) {
      err = "link peer closed during recv";
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

bool Dsv41Link::send_msg(const void* data, size_t len, std::string& err) {
  uint32_t hdr = static_cast<uint32_t>(len);
  if (!send_all(&hdr, sizeof(hdr), err)) return false;
  if (len > 0 && !send_all(data, len, err)) return false;
  return true;
}

bool Dsv41Link::recv_msg(std::vector<uint8_t>& out, std::string& err) {
  uint32_t hdr = 0;
  if (!recv_all(&hdr, sizeof(hdr), err)) return false;
  out.resize(hdr);
  if (hdr > 0 && !recv_all(out.data(), hdr, err)) return false;
  return true;
}

namespace {

bool fd_send_all(int fd, const void* data, size_t len, std::string& err) {
  const auto* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, p + off, len - off, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      err = std::string("mesh send failed: ") + std::strerror(errno);
      return false;
    }
    if (n == 0) {
      err = "mesh peer closed during send";
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

bool fd_recv_all(int fd, void* data, size_t len, std::string& err) {
  static const int spin_ms = [] {
    if (const char* e = std::getenv("BLACKFOLD_DSV41_CTRL_SPIN_MS"); e && e[0]) {
      const long v = std::strtol(e, nullptr, 10);
      if (v >= 0 && v <= 500) return static_cast<int>(v);
    }
    return 45;
  }();
  using Clock = std::chrono::steady_clock;
  thread_local Clock::time_point last_rx{};
  auto* p = static_cast<uint8_t*>(data);
  size_t off = 0;
  if (spin_ms > 0 && len > 0 && last_rx.time_since_epoch().count() != 0) {
    const auto now0 = Clock::now();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now0 - last_rx).count();
    if (elapsed_ms < spin_ms) {
      const auto deadline = now0 + std::chrono::milliseconds(spin_ms - elapsed_ms);
      while (off < len) {
        ssize_t n = ::recv(fd, p + off, len - off, MSG_DONTWAIT);
        if (n > 0) {
          off += static_cast<size_t>(n);
          continue;
        }
        if (n == 0) {
          err = "mesh peer closed during recv";
          return false;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          if (tp_stop_requested()) {
            err = "mesh recv interrupted by stop signal";
            return false;
          }
          if (Clock::now() >= deadline) break;
#if defined(__aarch64__)
          asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
          asm volatile("pause" ::: "memory");
#endif
          continue;
        }
        if (errno == EINTR) {
          if (tp_stop_requested()) {
            err = "mesh recv interrupted by stop signal";
            return false;
          }
          continue;
        }
        err = std::string("mesh recv failed: ") + std::strerror(errno);
        return false;
      }
    }
  }
  while (off < len) {
    ssize_t n = ::recv(fd, p + off, len - off, 0);
    if (n < 0) {
      if (errno == EINTR) {
        if (tp_stop_requested()) {
          err = "mesh recv interrupted by stop signal";
          return false;
        }
        continue;
      }
      err = std::string("mesh recv failed: ") + std::strerror(errno);
      return false;
    }
    if (n == 0) {
      err = "mesh peer closed during recv";
      return false;
    }
    off += static_cast<size_t>(n);
  }
  last_rx = Clock::now();
#ifdef TCP_QUICKACK
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
  return true;
}

}  // namespace

Dsv41MeshLink::~Dsv41MeshLink() { close(); }

void Dsv41MeshLink::close() {
  if (master_fd_ >= 0) {
    ::close(master_fd_);
    master_fd_ = -1;
  }
  for (int fd : follower_fds_) {
    if (fd >= 0) ::close(fd);
  }
  follower_fds_.clear();
  open_ = false;
}

bool Dsv41MeshLink::open(const std::string& master_host, uint16_t port, uint32_t rank,
                         uint32_t world, std::string& err) {
  close();
  if (world < 2 || world > 8 || rank >= world) {
    err = "Dsv41MeshLink requires 2 <= world <= 8 and rank < world";
    return false;
  }
  rank_ = rank;
  world_ = world;

  if (rank == 0) {
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
      err = std::string("mesh socket failed: ") + std::strerror(errno);
      return false;
    }
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (master_host.empty() || master_host == "0.0.0.0") {
      addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, master_host.c_str(), &addr.sin_addr) != 1) {
      ::close(lfd);
      err = "invalid mesh master bind host: " + master_host;
      return false;
    }
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
      err = std::string("mesh bind failed: ") + std::strerror(errno);
      ::close(lfd);
      return false;
    }
    if (::listen(lfd, 16) < 0) {
      err = std::string("mesh listen failed: ") + std::strerror(errno);
      ::close(lfd);
      return false;
    }
    follower_fds_.assign(world, -1);
    uint32_t connected = 0;
    while (connected < world - 1u) {
      sockaddr_in peer{};
      socklen_t plen = sizeof(peer);
      int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&peer), &plen);
      if (cfd < 0) {
        if (errno == EINTR) continue;
        ::close(lfd);
        close();
        err = std::string("mesh accept failed: ") + std::strerror(errno);
        return false;
      }
      set_tcp_opts(cfd);
      uint32_t peer_rank = 0;
      if (!fd_recv_all(cfd, &peer_rank, sizeof(peer_rank), err) || peer_rank == 0 ||
          peer_rank >= world || follower_fds_[peer_rank] >= 0) {
        ::close(cfd);
        ::close(lfd);
        close();
        if (err.empty()) err = "invalid or duplicate follower rank";
        return false;
      }
      follower_fds_[peer_rank] = cfd;
      ++connected;
    }
    ::close(lfd);
    open_ = true;
    return true;
  }

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, master_host.c_str(), &addr.sin_addr) != 1) {
    err = "invalid mesh master host: " + master_host;
    return false;
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
  while (std::chrono::steady_clock::now() < deadline) {
    int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (cfd < 0) {
      err = std::string("mesh socket failed: ") + std::strerror(errno);
      return false;
    }
    if (::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      set_tcp_opts(cfd);
      if (!fd_send_all(cfd, &rank, sizeof(rank), err)) {
        ::close(cfd);
        return false;
      }
      master_fd_ = cfd;
      open_ = true;
      return true;
    }
    ::close(cfd);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  err = "timed out connecting to mesh master " + master_host + ":" + std::to_string(port);
  return false;
}

bool Dsv41MeshLink::broadcast(void* data, size_t len, std::string& err) {
  if (!open_) {
    err = "mesh link not open";
    return false;
  }
  if (rank_ == 0) {
    // Non-blocking first-pass fan-out so all followers receive small control packets concurrently
    // instead of waiting on sequential blocking send() calls.
    const auto* p = static_cast<const uint8_t*>(data);
    size_t sent[8]{};
    for (uint32_t p_idx = 1; p_idx < world_; ++p_idx) {
      if (len == 0) continue;
      ssize_t n = ::send(follower_fds_[p_idx], p, len, MSG_NOSIGNAL | MSG_DONTWAIT);
      if (n > 0) {
        sent[p_idx] = static_cast<size_t>(n);
      } else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
        err = std::string("mesh send failed: ") + std::strerror(errno);
        return false;
      }
    }
    for (uint32_t p_idx = 1; p_idx < world_; ++p_idx) {
      if (sent[p_idx] < len) {
        if (!fd_send_all(follower_fds_[p_idx], p + sent[p_idx], len - sent[p_idx], err)) {
          return false;
        }
      }
    }
    return true;
  }
  return fd_recv_all(master_fd_, data, len, err);
}

bool Dsv41MeshLink::all_gather(const void* local_in, void* all_out, size_t elem_bytes,
                               std::string& err) {
  if (!open_) {
    err = "mesh link not open";
    return false;
  }
  auto* dst = static_cast<uint8_t*>(all_out);
  if (rank_ == 0) {
    std::memcpy(dst, local_in, elem_bytes);
    for (uint32_t p = 1; p < world_; ++p) {
      if (!fd_recv_all(follower_fds_[p], dst + p * elem_bytes, elem_bytes, err)) return false;
    }
    for (uint32_t p = 1; p < world_; ++p) {
      if (!fd_send_all(follower_fds_[p], dst, world_ * elem_bytes, err)) return false;
    }
    return true;
  }
  if (!fd_send_all(master_fd_, local_in, elem_bytes, err)) return false;
  return fd_recv_all(master_fd_, dst, world_ * elem_bytes, err);
}

bool Dsv41MeshLink::barrier(std::string& err) {
  uint32_t tok = 0xBF420000u + rank_;
  uint32_t all[8]{};
  return all_gather(&tok, all, sizeof(tok), err);
}

#if defined(__linux__) && defined(BLACKFOLD_HAS_IBVERBS) && defined(BLACKFOLD_HAS_CUDA)

namespace {

constexpr int kMaxRails = 4;
constexpr int kMaxRanks = 8;
constexpr int kMaxSlots = 16;
constexpr int kMaxQpsPerPeer = static_cast<int>(rdma_detail::kMaxQpsPerPeer);
constexpr int kRecvDepth = 256;
constexpr int kSendDepth = 512;
constexpr int kCqDepth = 8192;

struct PeerExchangeInfo {
  uint32_t devices = 0;
  uint32_t qps_per_peer = 1;
  uint32_t qpn[kMaxRails][kMaxQpsPerPeer]{};
  uint32_t psn[kMaxRails][kMaxQpsPerPeer]{};
  uint32_t rkey[kMaxRails]{};
  uint8_t gid[kMaxRails][16]{};
  int32_t active_mtu[kMaxRails]{};
  uint64_t recv_addr = 0;
};

struct CoherentHostBuf {
  uint8_t* host = nullptr;
  void* dev = nullptr;
  size_t len = 0;

  ~CoherentHostBuf() { free_buf(); }

  bool alloc(size_t bytes, std::string& err) {
    free_buf();
    size_t n = (bytes + 65535ull) & ~65535ull;
    void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      err = std::string("mmap failed: ") + std::strerror(errno);
      return false;
    }
#ifdef MADV_HUGEPAGE
    if (n >= (2ull << 20)) {
      ::madvise(p, n, MADV_HUGEPAGE);
    }
#endif
    std::memset(p, 0, n);
    ::mlock(p, n);
    cudaError_t ce = cudaHostRegister(p, n, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (ce != cudaSuccess) {
      ::munmap(p, n);
      err = std::string("cudaHostRegister failed: ") + cudaGetErrorString(ce);
      return false;
    }
    void* dptr = nullptr;
    ce = cudaHostGetDevicePointer(&dptr, p, 0);
    if (ce != cudaSuccess) {
      cudaHostUnregister(p);
      ::munmap(p, n);
      err = std::string("cudaHostGetDevicePointer failed: ") + cudaGetErrorString(ce);
      return false;
    }
    host = static_cast<uint8_t*>(p);
    dev = dptr;
    len = n;
    return true;
  }

  void free_buf() {
    if (host) {
      cudaHostUnregister(host);
      ::munmap(host, len);
      host = nullptr;
      dev = nullptr;
      len = 0;
    }
  }
};

// Auto-detect the best RoCE v2 GID index on an HCA:
// Prefer IPv4-mapped RoCE v2 (0000:...:ffff:xxxx:xxxx), else fall back to link-local IPv6 RoCE v2.
int detect_roce_v2_gid(const std::string& dev_name) {
  int fallback_v2 = -1;
  for (int i = 0; i < 16; ++i) {
    std::string type_path =
        "/sys/class/infiniband/" + dev_name + "/ports/1/gid_attrs/types/" + std::to_string(i);
    std::string gid_path =
        "/sys/class/infiniband/" + dev_name + "/ports/1/gids/" + std::to_string(i);
    std::ifstream tf(type_path);
    std::ifstream gf(gid_path);
    if (!tf || !gf) continue;
    std::string tline, gline;
    std::getline(tf, tline);
    std::getline(gf, gline);
    if (tline.find("RoCE v2") == std::string::npos) continue;
    if (gline.find("0000:0000:0000:0000:0000:0000:0000:0000") == 0) continue;
    if (gline.find("0000:0000:0000:0000:0000:ffff:") == 0) {
      return i;  // IPv4 RoCE v2
    }
    if (fallback_v2 < 0) fallback_v2 = i;
  }
  return fallback_v2 >= 0 ? fallback_v2 : 1;
}

struct NicRail {
  std::string name;
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_mr* mr_send = nullptr;
  ibv_mr* mr_recv = nullptr;
  ibv_gid gid{};
  int gid_index = 1;
  ibv_mtu active_mtu = IBV_MTU_4096;
  uint32_t max_inline = 256;
  ibv_qp* qps[kMaxRanks][kMaxQpsPerPeer]{};
  uint32_t psns[kMaxRanks][kMaxQpsPerPeer]{};
};

}  // namespace

struct Dsv41RdmaRing::Impl {
  RdmaSettings cfg;
  uint32_t rank = 0;
  uint32_t world = 2;
  uint32_t nd = 0;
  uint32_t nqp = 1;

  CoherentHostBuf send_buf;
  CoherentHostBuf recv_buf;
  CoherentHostBuf meta_buf;
  void* d_scalars = nullptr;  // [80] bytes: [0]=seq(u64), [8]=staged(u32), [16..79]=probe(8*u64)

  NicRail nics[kMaxRails];
  PeerExchangeInfo peers[kMaxRanks];

  // Dedicated per-rail P-core proxy threads + lock-free per-slot cross-rail completion tracking
  // (seq_cst avoids ARM64 store-load reordering between rail threads).
  std::thread proxy_threads[kMaxRails];
  uint32_t proxy_thread_count = 0;
  alignas(64) std::atomic<uint64_t> rail_slot_recv[kMaxRanks][kMaxSlots][kMaxRails]{};
  alignas(64) std::atomic<uint64_t> rail_send_done[kMaxSlots][kMaxRails]{};
  std::atomic<bool> running{false};
  std::atomic<bool> failed{false};
  std::mutex err_mu;
  std::string fail_msg;

  // Chunked staging buffer for oversized (> max_bytes) prefill gathers
  uint64_t* flags() { return reinterpret_cast<uint64_t*>(meta_buf.host); }
  uint64_t* doorbell() { return flags() + static_cast<size_t>(cfg.slots) * world; }
  uint64_t* sizes() { return doorbell() + 1; }
  uint64_t* sent() { return sizes() + cfg.slots; }
  uint64_t* abort_word() { return sent() + cfg.slots; }

  uint64_t* meta_dev(const void* hptr) {
    const size_t off = static_cast<const uint8_t*>(hptr) - meta_buf.host;
    return reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(meta_buf.dev) + off);
  }

  void set_fail(const std::string& msg) {
    if (!failed.exchange(true, std::memory_order_acq_rel)) {
      std::lock_guard<std::mutex> lk(err_mu);
      fail_msg = msg;
    }
    __atomic_store_n(abort_word(), 1ull, __ATOMIC_RELEASE);
  }

  static bool post_recv(ibv_qp* qp, uint32_t peer, uint32_t qp_idx) {
    ibv_recv_wr wr{};
    wr.wr_id = (static_cast<uint64_t>(peer) << 8) | static_cast<uint64_t>(qp_idx);
    ibv_recv_wr* bad = nullptr;
    return ibv_post_recv(qp, &wr, &bad) == 0;
  }

  static bool post_write_imm(ibv_qp* qp, void* local_addr, uint32_t len, uint32_t lkey,
                             uint64_t remote_addr, uint32_t rkey, uint64_t wr_id,
                             uint32_t imm_be, uint32_t max_inline = 0) {
    ibv_sge sge{};
    sge.addr = reinterpret_cast<uintptr_t>(local_addr);
    sge.length = len;
    sge.lkey = lkey;
    ibv_send_wr wr{};
    wr.wr_id = wr_id;
    wr.sg_list = &sge;
    wr.num_sge = (len > 0) ? 1 : 0;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.send_flags = IBV_SEND_SIGNALED | ((len > 0 && len <= max_inline) ? IBV_SEND_INLINE : 0u);
    wr.imm_data = imm_be;
    wr.wr.rdma.remote_addr = remote_addr;
    wr.wr.rdma.rkey = rkey;
    ibv_send_wr* bad = nullptr;
    return ibv_post_send(qp, &wr, &bad) == 0;
  }

  bool open_nic(const std::string& dev_name, NicRail& nic, std::string& err) {
    int num_devs = 0;
    ibv_device** list = ibv_get_device_list(&num_devs);
    if (!list || num_devs <= 0) {
      err = "ibv_get_device_list returned no RDMA devices";
      return false;
    }
    ibv_device* found = nullptr;
    for (int i = 0; i < num_devs; ++i) {
      if (dev_name == ibv_get_device_name(list[i])) {
        found = list[i];
        break;
      }
    }
    if (!found) {
      ibv_free_device_list(list);
      err = "RDMA device not found: " + dev_name;
      return false;
    }
    nic.name = dev_name;
    nic.ctx = ibv_open_device(found);
    ibv_free_device_list(list);
    if (!nic.ctx) {
      err = "ibv_open_device failed for " + dev_name;
      return false;
    }
    ibv_port_attr pattr{};
    if (ibv_query_port(nic.ctx, 1, &pattr) != 0) {
      err = "ibv_query_port failed for " + dev_name;
      return false;
    }
    if (pattr.state != IBV_PORT_ACTIVE) {
      err = "RDMA port 1 is not active on " + dev_name;
      return false;
    }
    nic.active_mtu = pattr.active_mtu;
    nic.gid_index = (cfg.gid_index >= 0) ? cfg.gid_index : detect_roce_v2_gid(dev_name);
    if (ibv_query_gid(nic.ctx, 1, nic.gid_index, &nic.gid) != 0) {
      err = "ibv_query_gid failed for " + dev_name + " gid_index=" + std::to_string(nic.gid_index);
      return false;
    }
    nic.pd = ibv_alloc_pd(nic.ctx);
    nic.cq = ibv_create_cq(nic.ctx, kCqDepth, nullptr, nullptr, 0);
    if (!nic.pd || !nic.cq) {
      err = "ibv_alloc_pd/ibv_create_cq failed for " + dev_name;
      return false;
    }
    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
#ifdef IBV_ACCESS_RELAXED_ORDERING
    access |= IBV_ACCESS_RELAXED_ORDERING;
#endif
    nic.mr_send = ibv_reg_mr(nic.pd, send_buf.host, send_buf.len, access);
    nic.mr_recv = ibv_reg_mr(nic.pd, recv_buf.host, recv_buf.len, access);
#ifdef IBV_ACCESS_RELAXED_ORDERING
    if (!nic.mr_send || !nic.mr_recv) {
      if (nic.mr_send) { ibv_dereg_mr(nic.mr_send); nic.mr_send = nullptr; }
      if (nic.mr_recv) { ibv_dereg_mr(nic.mr_recv); nic.mr_recv = nullptr; }
      const int fallback_access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
      nic.mr_send = ibv_reg_mr(nic.pd, send_buf.host, send_buf.len, fallback_access);
      nic.mr_recv = ibv_reg_mr(nic.pd, recv_buf.host, recv_buf.len, fallback_access);
    }
#endif
    if (!nic.mr_send || !nic.mr_recv) {
      err = "ibv_reg_mr failed for " + dev_name + " (check LimitMEMLOCK=infinity)";
      return false;
    }
    for (uint32_t p = 0; p < world; ++p) {
      if (p == rank) continue;
      for (uint32_t qi = 0; qi < nqp; ++qi) {
        ibv_qp_init_attr qia{};
        qia.send_cq = nic.cq;
        qia.recv_cq = nic.cq;
        qia.qp_type = IBV_QPT_RC;
        qia.cap.max_send_wr = kSendDepth;
        qia.cap.max_recv_wr = kRecvDepth;
        qia.cap.max_send_sge = 1;
        qia.cap.max_recv_sge = 1;
        qia.cap.max_inline_data = 256;
        ibv_qp* qp = ibv_create_qp(nic.pd, &qia);
        if (!qp) {
          qia.cap.max_inline_data = 0;
          qp = ibv_create_qp(nic.pd, &qia);
        }
        if (!qp) {
          err = "ibv_create_qp failed on " + dev_name;
          return false;
        }
        nic.max_inline = std::min(nic.max_inline, qia.cap.max_inline_data);
        nic.qps[p][qi] = qp;
        ibv_qp_attr qa{};
        qa.qp_state = IBV_QPS_INIT;
        qa.pkey_index = 0;
        qa.port_num = 1;
        qa.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(qp, &qa,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) !=
            0) {
          err = "ibv_modify_qp(INIT) failed on " + dev_name;
          return false;
        }
        for (int r = 0; r < kRecvDepth; ++r) {
          if (!post_recv(qp, p, qi)) {
            err = "initial ibv_post_recv failed on " + dev_name;
            return false;
          }
        }
        nic.psns[p][qi] = ((qp->qp_num * 2654435761u) ^ (qi * 0x9E3779B9u)) & 0xFFFFFFu;
      }
    }
    return true;
  }

  void close_nic(NicRail& nic) {
    for (uint32_t p = 0; p < world; ++p) {
      for (uint32_t qi = 0; qi < kMaxQpsPerPeer; ++qi) {
        if (nic.qps[p][qi]) {
          ibv_destroy_qp(nic.qps[p][qi]);
          nic.qps[p][qi] = nullptr;
        }
      }
    }
    if (nic.mr_recv) ibv_dereg_mr(nic.mr_recv);
    if (nic.mr_send) ibv_dereg_mr(nic.mr_send);
    if (nic.cq) ibv_destroy_cq(nic.cq);
    if (nic.pd) ibv_dealloc_pd(nic.pd);
    if (nic.ctx) ibv_close_device(nic.ctx);
    nic = NicRail{};
  }

  void reset_proxy_state() {
    for (int p = 0; p < kMaxRanks; ++p) {
      for (int sl = 0; sl < kMaxSlots; ++sl) {
        for (int d = 0; d < kMaxRails; ++d) {
          rail_slot_recv[p][sl][d].store(0, std::memory_order_relaxed);
        }
      }
    }
    for (int sl = 0; sl < kMaxSlots; ++sl) {
      for (int d = 0; d < kMaxRails; ++d) {
        rail_send_done[sl][d].store(0, std::memory_order_relaxed);
      }
    }
  }

  void start_proxy_threads() {
    reset_proxy_state();
    running.store(true, std::memory_order_release);
    proxy_thread_count = nd;
    for (uint32_t d = 0; d < nd; ++d) {
      proxy_threads[d] = std::thread(&Impl::proxy_loop_rail, this, d);
    }
  }

  void proxy_loop_rail(uint32_t d) {
    bf::pin_to_gb10_pcores(false);
    const uint32_t min_credits = (world - 1u) * nqp * 2u;
    const uint32_t eff_credits =
        std::max<uint32_t>(min_credits, cfg.credit_window > 0 ? cfg.credit_window : 64u);
    uint64_t send_seq[kMaxSlots]{};
    uint32_t send_done[kMaxSlots]{};
    uint64_t recv_ref_q[kMaxRanks]{};
    uint64_t slot_recv_q[kMaxRanks][kMaxSlots]{};
    uint8_t slot_recv_mask[kMaxRanks][kMaxSlots]{};
    uint64_t posted = 0;
    uint32_t in_flight_sends = 0;
    ibv_wc wc[64];
    // Adaptive spin-then-park: hot zero-latency polling for 10 ms after any RDMA/doorbell activity
    // (zero added latency during active decode/prefill and well below RNR timer), then parks at
    // 250 us sleep when genuinely idle so idle TP workers use ~0.2% CPU instead of 100%.
    uint32_t idle_spins = 0;
    auto last_active = std::chrono::steady_clock::now();
    constexpr auto kHotWindow = std::chrono::milliseconds(10);

    while (running.load(std::memory_order_relaxed) && !tp_stop_requested()) {
      bool did_work = false;
      const uint64_t ring = __atomic_load_n(doorbell(), __ATOMIC_ACQUIRE);
      while (posted < ring) {
        const uint64_t q = posted + 1;
        const size_t slot = static_cast<size_t>(q % cfg.slots);
        const uint64_t raw_sz = __atomic_load_n(sizes() + slot, __ATOMIC_ACQUIRE);
        const bool is_scatter = (raw_sz & kRdmaScatterFlag) != 0;
        const bool is_single_rail = (raw_sz & kRdmaSingleRailFlag) != 0;
        const uint64_t nbytes = raw_sz & ~(kRdmaScatterFlag | kRdmaSingleRailFlag);
        if (is_single_rail && d > 0) {
          posted = q;
          continue;
        }
        auto [rail_off, rail_len] = is_single_rail
                                        ? std::pair<uint64_t, uint64_t>{0ull, nbytes}
                                        : rdma_detail::split_part_16(nbytes, nd, d);
        const uint32_t k_qps =
            is_single_rail ? 1u
                           : rdma_detail::select_active_qps(rail_len, nqp, cfg.qp_stripe_min_bytes);
        const uint32_t need_wrs = (world - 1u) * k_qps;
        // Credit-windowed pacing: drain CQ before exceeding bounded in-flight WQEs per rail.
        if (in_flight_sends > 0 && in_flight_sends + need_wrs > eff_credits) {
          break;
        }
        did_work = true;
        const uint64_t send_wr_id =
            (q << 5) | (is_single_rail ? 0x10ull : 0ull) | static_cast<uint64_t>(k_qps);
        const uint32_t imm_k = (k_qps & 0x7u) | (is_single_rail ? 0x8u : 0u);
        const uint32_t imm_be = htonl(rdma_detail::encode_imm_host(q, imm_k));
        // Interleave QP outer loop x circulant peer inner loop to spread ECMP flows and prevent
        // 3-to-1 switch incast bursts on 4-rank RoCEv2 meshes.
        for (uint32_t qi = 0; qi < k_qps; ++qi) {
          auto [sub_off, sub_len] = rdma_detail::split_part_16(rail_len, k_qps, qi);
          const uint64_t off = rail_off + sub_off;
          for (uint32_t step = 1; step < world; ++step) {
            const uint32_t p = (rank + step) % world;
            const size_t src_sub = is_scatter ? p : rank;
            uint8_t* local =
                send_buf.host + (slot * world + src_sub) * cfg.max_bytes + off;
            const uint64_t rem =
                peers[p].recv_addr + (slot * world + rank) * cfg.max_bytes + off;
            if (!post_write_imm(nics[d].qps[p][qi], local, static_cast<uint32_t>(sub_len),
                                nics[d].mr_send->lkey, rem, peers[p].rkey[d], send_wr_id,
                                imm_be, nics[d].max_inline)) {
              set_fail("ibv_post_send failed on " + nics[d].name);
              return;
            }
          }
        }
        in_flight_sends += need_wrs;
        posted = q;
      }

      const int k = ibv_poll_cq(nics[d].cq, 64, wc);
      if (k < 0) {
        set_fail("ibv_poll_cq failed on " + nics[d].name);
        return;
      }
      if (k > 0) did_work = true;
      for (int i = 0; i < k; ++i) {
        if (wc[i].status != IBV_WC_SUCCESS) {
          set_fail(std::string("RDMA WC error on ") + nics[d].name + ": " +
                   ibv_wc_status_str(wc[i].status));
          return;
        }
        if (wc[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
          const uint32_t p = static_cast<uint32_t>(wc[i].wr_id >> 8);
          const uint32_t qi = static_cast<uint32_t>(wc[i].wr_id & 0xFFu);
          if (p >= world || qi >= nqp || !nics[d].qps[p][qi]) {
            set_fail("received RDMA imm with invalid recv wr_id");
            return;
          }
          auto [q, raw_k_qps] = rdma_detail::decode_imm_host(recv_ref_q[p], ntohl(wc[i].imm_data));
          const bool sr_flag = (raw_k_qps & 0x8u) != 0u;
          const uint32_t k_qps = raw_k_qps & 0x7u;
          if (k_qps == 0 || k_qps > nqp || qi >= k_qps) {
            set_fail("received RDMA imm with invalid k_qps");
            return;
          }
          if (q > recv_ref_q[p]) recv_ref_q[p] = q;
          const size_t sl = static_cast<size_t>(q % cfg.slots);
          if (slot_recv_q[p][sl] != q) {
            slot_recv_q[p][sl] = q;
            slot_recv_mask[p][sl] = 0;
          }
          slot_recv_mask[p][sl] |= static_cast<uint8_t>(1u << qi);
          const uint8_t need_mask = static_cast<uint8_t>((1u << k_qps) - 1u);
          if (slot_recv_mask[p][sl] == need_mask) {
            uint64_t min_q = q;
            if (!sr_flag && nd > 1) {
              rail_slot_recv[p][sl][d].store(q, std::memory_order_seq_cst);
              for (uint32_t j = 0; j < nd; ++j) {
                if (j != d) {
                  min_q = std::min(min_q, rail_slot_recv[p][sl][j].load(std::memory_order_seq_cst));
                }
              }
            }
            if (min_q >= q) {
              uint64_t* fl = flags() + sl * world + p;
              uint64_t cur = __atomic_load_n(fl, __ATOMIC_ACQUIRE);
              while (cur < min_q) {
                if (__atomic_compare_exchange_n(fl, &cur, min_q, true, __ATOMIC_RELEASE,
                                                __ATOMIC_ACQUIRE)) {
                  break;
                }
              }
            }
          }
          if (!post_recv(nics[d].qps[p][qi], p, qi)) {
            set_fail("ibv_post_recv refill failed");
            return;
          }
        } else {
          if (in_flight_sends > 0) --in_flight_sends;
          const uint64_t q = wc[i].wr_id >> 5;
          const bool sr_flag = ((wc[i].wr_id >> 4) & 1ull) != 0ull;
          const uint32_t k_qps = static_cast<uint32_t>(wc[i].wr_id & 0xFu);
          const uint32_t need_rail = (world - 1u) * (k_qps > 0 ? k_qps : 1u);
          const size_t sl = static_cast<size_t>(q % cfg.slots);
          if (send_seq[sl] != q) {
            send_seq[sl] = q;
            send_done[sl] = 0;
          }
          if (++send_done[sl] == need_rail) {
            uint64_t min_s = q;
            if (!sr_flag && nd > 1) {
              rail_send_done[sl][d].store(q, std::memory_order_seq_cst);
              for (uint32_t j = 0; j < nd; ++j) {
                if (j != d) {
                  min_s = std::min(min_s, rail_send_done[sl][j].load(std::memory_order_seq_cst));
                }
              }
            }
            if (min_s >= q) {
              uint64_t* sp = sent() + sl;
              uint64_t prev = __atomic_load_n(sp, __ATOMIC_ACQUIRE);
              while (prev < min_s) {
                if (__atomic_compare_exchange_n(sp, &prev, min_s, true, __ATOMIC_RELEASE,
                                                __ATOMIC_ACQUIRE)) {
                  break;
                }
              }
            }
          }
        }
      }

      if (did_work) {
        idle_spins = 0;
        last_active = std::chrono::steady_clock::now();
      } else {
        ++idle_spins;
        if ((idle_spins & 255u) == 0u &&
            (std::chrono::steady_clock::now() - last_active) >= kHotWindow) {
          std::this_thread::sleep_for(std::chrono::microseconds(250));
        } else {
#if defined(__aarch64__)
          asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
          __builtin_ia32_pause();
#endif
        }
      }
    }
    if (tp_stop_requested()) {
      __atomic_store_n(abort_word(), 1ull, __ATOMIC_RELEASE);
    }
  }

  bool init_and_connect(Dsv41Link& link, uint32_t r, uint32_t w, const RdmaSettings& s,
                        std::string& err) {
    if (w != 2 || r >= w || s.devices.empty() || s.devices.size() > kMaxRails) {
      err = "invalid TP2 RDMA configuration";
      return false;
    }
    cfg = s;
    rank = r;
    world = w;
    nd = static_cast<uint32_t>(s.devices.size());
    nqp = std::clamp<uint32_t>(s.qps_per_peer, 1u, static_cast<uint32_t>(kMaxQpsPerPeer));
    cfg.qps_per_peer = nqp;

    if (!send_buf.alloc(cfg.slots * world * cfg.max_bytes, err)) return false;
    if (!recv_buf.alloc(cfg.slots * world * cfg.max_bytes, err)) return false;
    const size_t meta_words = static_cast<size_t>(cfg.slots) * world + 1 + 2 * cfg.slots + 1;
    if (!meta_buf.alloc(meta_words * sizeof(uint64_t), err)) return false;

    cudaError_t ce = cudaMalloc(&d_scalars, 80);
    if (ce != cudaSuccess) {
      err = std::string("cudaMalloc(d_scalars) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    cudaMemset(d_scalars, 0, 80);

    for (uint32_t d = 0; d < nd; ++d) {
      if (!open_nic(cfg.devices[d], nics[d], err)) return false;
    }

    const uint32_t peer = 1u - rank;
    PeerExchangeInfo local_info{};
    local_info.devices = nd;
    local_info.qps_per_peer = nqp;
    local_info.recv_addr = reinterpret_cast<uint64_t>(recv_buf.host);
    for (uint32_t d = 0; d < nd; ++d) {
      for (uint32_t qi = 0; qi < nqp; ++qi) {
        local_info.qpn[d][qi] = nics[d].qps[peer][qi]->qp_num;
        local_info.psn[d][qi] = nics[d].psns[peer][qi];
      }
      local_info.rkey[d] = nics[d].mr_recv->rkey;
      std::memcpy(local_info.gid[d], nics[d].gid.raw, 16);
      local_info.active_mtu[d] = static_cast<int32_t>(nics[d].active_mtu);
    }

    PeerExchangeInfo remote_info{};
    if (rank == 0) {
      if (!link.send_all(&local_info, sizeof(local_info), err) ||
          !link.recv_all(&remote_info, sizeof(remote_info), err)) {
        return false;
      }
    } else {
      if (!link.recv_all(&remote_info, sizeof(remote_info), err) ||
          !link.send_all(&local_info, sizeof(local_info), err)) {
        return false;
      }
    }
    if (remote_info.devices != nd) {
      err = "RDMA rail count mismatch between rank 0 and rank 1";
      return false;
    }
    if (remote_info.qps_per_peer != nqp) {
      err = "RDMA qps_per_peer mismatch between rank 0 and rank 1";
      return false;
    }
    peers[peer] = remote_info;

    for (uint32_t d = 0; d < nd; ++d) {
      ibv_mtu mtu = static_cast<ibv_mtu>(
          std::min<int32_t>(static_cast<int32_t>(nics[d].active_mtu), remote_info.active_mtu[d]));
      std::fprintf(stderr,
                   "blackfold-rdma: rank=%u rail=%u (%s) qps=%u gid_index=%d path_mtu=%d\n", rank,
                   d, nics[d].name.c_str(), nqp, nics[d].gid_index, static_cast<int>(mtu));
      for (uint32_t qi = 0; qi < nqp; ++qi) {
        ibv_qp_attr rtr{};
        rtr.qp_state = IBV_QPS_RTR;
        rtr.path_mtu = mtu;
        rtr.dest_qp_num = remote_info.qpn[d][qi];
        rtr.rq_psn = remote_info.psn[d][qi];
        rtr.max_dest_rd_atomic = 1;
        rtr.min_rnr_timer = 12;
        rtr.ah_attr.is_global = 1;
        rtr.ah_attr.port_num = 1;
        rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(nics[d].gid_index);
        rtr.ah_attr.grh.hop_limit = 64;
        std::memcpy(rtr.ah_attr.grh.dgid.raw, remote_info.gid[d], 16);
        if (ibv_modify_qp(nics[d].qps[peer][qi], &rtr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) !=
            0) {
          err = "ibv_modify_qp(RTR) failed on " + nics[d].name;
          return false;
        }
        ibv_qp_attr rts{};
        rts.qp_state = IBV_QPS_RTS;
        rts.timeout = 14;
        rts.retry_cnt = 7;
        rts.rnr_retry = 7;
        rts.sq_psn = nics[d].psns[peer][qi];
        rts.max_rd_atomic = 1;
        if (ibv_modify_qp(nics[d].qps[peer][qi], &rts,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                              IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
          err = "ibv_modify_qp(RTS) failed on " + nics[d].name;
          return false;
        }
      }
    }

    // Barrier over TCP link so both ranks are RTS before any RDMA write starts.
    uint32_t ready = 0xBF410001u, peer_ready = 0;
    if (rank == 0) {
      if (!link.send_all(&ready, 4, err) || !link.recv_all(&peer_ready, 4, err)) return false;
    } else {
      if (!link.recv_all(&peer_ready, 4, err) || !link.send_all(&ready, 4, err)) return false;
    }

    start_proxy_threads();
    return true;
  }

  bool init_and_connect_mesh(Dsv41MeshLink& link, uint32_t r, uint32_t w, const RdmaSettings& s,
                             std::string& err) {
    if (w < 2 || w > kMaxRanks || r >= w || s.devices.empty() || s.devices.size() > kMaxRails) {
      err = "invalid mesh RDMA configuration";
      return false;
    }
    cfg = s;
    rank = r;
    world = w;
    nd = static_cast<uint32_t>(s.devices.size());
    nqp = std::clamp<uint32_t>(s.qps_per_peer, 1u, static_cast<uint32_t>(kMaxQpsPerPeer));
    cfg.qps_per_peer = nqp;

    if (!send_buf.alloc(cfg.slots * world * cfg.max_bytes, err)) return false;
    if (!recv_buf.alloc(cfg.slots * world * cfg.max_bytes, err)) return false;
    const size_t meta_words = static_cast<size_t>(cfg.slots) * world + 1 + 2 * cfg.slots + 1;
    if (!meta_buf.alloc(meta_words * sizeof(uint64_t), err)) return false;

    cudaError_t ce = cudaMalloc(&d_scalars, 80);
    if (ce != cudaSuccess) {
      err = std::string("cudaMalloc(d_scalars) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    cudaMemset(d_scalars, 0, 80);

    for (uint32_t d = 0; d < nd; ++d) {
      if (!open_nic(cfg.devices[d], nics[d], err)) return false;
    }

    // Exchange full [world][world] peer QP info so every pair (r, p, qi) gets its exact QPN/PSN.
    struct MeshRankInfo {
      uint32_t devices = 0;
      uint32_t qps_per_peer = 1;
      uint64_t recv_addr = 0;
      uint32_t rkey[kMaxRails]{};
      uint8_t gid[kMaxRails][16]{};
      int32_t active_mtu[kMaxRails]{};
      uint32_t qpn[kMaxRanks][kMaxRails][kMaxQpsPerPeer]{};
      uint32_t psn[kMaxRanks][kMaxRails][kMaxQpsPerPeer]{};
    };

    MeshRankInfo local{};
    local.devices = nd;
    local.qps_per_peer = nqp;
    local.recv_addr = reinterpret_cast<uint64_t>(recv_buf.host);
    for (uint32_t d = 0; d < nd; ++d) {
      local.rkey[d] = nics[d].mr_recv->rkey;
      std::memcpy(local.gid[d], nics[d].gid.raw, 16);
      local.active_mtu[d] = static_cast<int32_t>(nics[d].active_mtu);
      for (uint32_t p = 0; p < world; ++p) {
        if (p == rank) continue;
        for (uint32_t qi = 0; qi < nqp; ++qi) {
          local.qpn[p][d][qi] = nics[d].qps[p][qi]->qp_num;
          local.psn[p][d][qi] = nics[d].psns[p][qi];
        }
      }
    }

    std::vector<MeshRankInfo> all(world);
    if (!link.all_gather(&local, all.data(), sizeof(MeshRankInfo), err)) return false;

    for (uint32_t p = 0; p < world; ++p) {
      if (p == rank) continue;
      if (all[p].devices != nd) {
        err = "RDMA rail count mismatch with rank " + std::to_string(p);
        return false;
      }
      if (all[p].qps_per_peer != nqp) {
        err = "RDMA qps_per_peer mismatch with rank " + std::to_string(p);
        return false;
      }
      PeerExchangeInfo& pi = peers[p];
      pi.devices = all[p].devices;
      pi.qps_per_peer = all[p].qps_per_peer;
      pi.recv_addr = all[p].recv_addr;
      for (uint32_t d = 0; d < nd; ++d) {
        pi.rkey[d] = all[p].rkey[d];
        std::memcpy(pi.gid[d], all[p].gid[d], 16);
        pi.active_mtu[d] = all[p].active_mtu[d];

        ibv_mtu mtu = static_cast<ibv_mtu>(
            std::min<int32_t>(static_cast<int32_t>(nics[d].active_mtu), pi.active_mtu[d]));
        for (uint32_t qi = 0; qi < nqp; ++qi) {
          pi.qpn[d][qi] = all[p].qpn[rank][d][qi];
          pi.psn[d][qi] = all[p].psn[rank][d][qi];
          ibv_qp_attr rtr{};
          rtr.qp_state = IBV_QPS_RTR;
          rtr.path_mtu = mtu;
          rtr.dest_qp_num = pi.qpn[d][qi];
          rtr.rq_psn = pi.psn[d][qi];
          rtr.max_dest_rd_atomic = 1;
          rtr.min_rnr_timer = 12;
          rtr.ah_attr.is_global = 1;
          rtr.ah_attr.port_num = 1;
          rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(nics[d].gid_index);
          rtr.ah_attr.grh.hop_limit = 64;
          std::memcpy(rtr.ah_attr.grh.dgid.raw, pi.gid[d], 16);
          if (ibv_modify_qp(nics[d].qps[p][qi], &rtr,
                            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) !=
              0) {
            err = "ibv_modify_qp(RTR) failed on " + nics[d].name + " peer=" + std::to_string(p);
            return false;
          }
          ibv_qp_attr rts{};
          rts.qp_state = IBV_QPS_RTS;
          rts.timeout = 14;
          rts.retry_cnt = 7;
          rts.rnr_retry = 7;
          rts.sq_psn = nics[d].psns[p][qi];
          rts.max_rd_atomic = 1;
          if (ibv_modify_qp(nics[d].qps[p][qi], &rts,
                            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            err = "ibv_modify_qp(RTS) failed on " + nics[d].name + " peer=" + std::to_string(p);
            return false;
          }
        }
      }
      std::fprintf(stderr,
                   "blackfold-rdma-mesh: rank=%u/%u connected peer=%u (%u rails x %u qps/peer)\n",
                   rank, world, p, nd, nqp);
    }

    if (!link.barrier(err)) return false;
    start_proxy_threads();
    return true;
  }

  void shutdown() {
    if (running.exchange(false, std::memory_order_acq_rel)) {
      for (uint32_t d = 0; d < proxy_thread_count; ++d) {
        if (proxy_threads[d].joinable()) proxy_threads[d].join();
      }
      proxy_thread_count = 0;
    }
    for (uint32_t d = 0; d < nd; ++d) close_nic(nics[d]);
    nd = 0;
    if (d_scalars) {
      cudaFree(d_scalars);
      d_scalars = nullptr;
    }
    meta_buf.free_buf();
    recv_buf.free_buf();
    send_buf.free_buf();
  }

  static size_t fused_gather_max_n4() {
    static const size_t v = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_FUSED_GATHER_MAX_N4"); e && e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 0) return static_cast<size_t>(p);
      }
      return size_t(1024);  // <= 16 KiB tiny AllGathers (Markov picks, sharded argmax)
    }();
    return v;
  }

  static size_t single_rail_max_bytes() {
    static const size_t v = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_1RAIL_MAX"); e && e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 0) return static_cast<size_t>(p);
      }
      return size_t(256);  // <= 256 B inline-sized gathers use rail 0 only (zero cross-rail sync)
    }();
    return v;
  }

  bool gather_one_slot(uint64_t src_dev, uint64_t dst_dev, uint32_t n4, int64_t dst_stride4,
                       Stream stream, std::string& err) {
    if (failed.load(std::memory_order_acquire)) {
      err = "RDMA ring failed: " + fail_msg;
      return false;
    }
    auto* d_seq = static_cast<uint64_t*>(d_scalars);
    if (dst_stride4 == 0 && n4 <= fused_gather_max_n4()) {
      const uint64_t wbytes = static_cast<uint64_t>(n4) * 16ull;
      const bool sr = (wbytes <= single_rail_max_bytes());
      int rc = launch_rdma_gather_fused(
          reinterpret_cast<const void*>(src_dev), reinterpret_cast<void*>(dst_dev),
          static_cast<int>(n4), send_buf.dev, recv_buf.dev, meta_dev(sizes()),
          meta_dev(doorbell()), meta_dev(sent()), meta_dev(flags()), d_seq,
          static_cast<int>(rank), static_cast<int>(world), static_cast<int>(cfg.slots),
          cfg.max_bytes, meta_dev(abort_word()), cfg.pdl, stream, sr);
      if (rc != 0) {
        err = "launch_rdma_gather_fused failed (rc=" + std::to_string(rc) + ")";
        return false;
      }
      return true;
    }
    const int64_t p_stride4 = (dst_stride4 > 0) ? dst_stride4 : static_cast<int64_t>(n4);
    void* own_dst = cfg.own_early
                        ? reinterpret_cast<void*>(dst_dev + static_cast<uint64_t>(rank) *
                                                                static_cast<uint64_t>(p_stride4) *
                                                                16ull)
                        : nullptr;
    auto* d_staged = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(d_scalars) + 8);
    int rc = launch_rdma_stage(
        reinterpret_cast<const void*>(src_dev), static_cast<int>(n4), send_buf.dev,
        meta_dev(sizes()), meta_dev(doorbell()), meta_dev(sent()), d_seq, static_cast<int>(rank),
        static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes, nullptr,
        meta_dev(abort_word()), d_staged, cfg.fence ? 1 : 0, own_dst, static_cast<int>(n4),
        static_cast<int64_t>(n4), static_cast<int>(cfg.stage_blocks), cfg.pdl, stream, false);
    if (rc != 0) {
      err = "launch_rdma_stage failed (rc=" + std::to_string(rc) + ")";
      return false;
    }
    rc = launch_rdma_collect(
        reinterpret_cast<const void*>(src_dev), reinterpret_cast<void*>(dst_dev),
        static_cast<int>(n4), recv_buf.dev, meta_dev(flags()), d_seq, static_cast<int>(rank),
        static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes, nullptr,
        meta_dev(abort_word()), cfg.own_early ? 1 : 0, cfg.unroll ? 1 : 0, cfg.collect_blocks,
        cfg.collect_grain, cfg.pdl, stream, dst_stride4);
    if (rc != 0) {
      err = "launch_rdma_collect failed (rc=" + std::to_string(rc) + ")";
      return false;
    }
    return true;
  }

  bool reduce_sum_one_slot(uint64_t src_dev, uint64_t dst_dev, uint32_t n4, int wire_mode,
                           Stream stream, std::string& err, bool overlap_mode = false) {
    if (failed.load(std::memory_order_acquire)) {
      err = "RDMA ring failed: " + fail_msg;
      return false;
    }
    auto* d_seq = static_cast<uint64_t*>(d_scalars);
    auto* d_staged = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(d_scalars) + 8);
    static const bool fused_sum_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_FUSED_SUM");
      return !e || e[0] != '0';
    }();
    static const size_t single_rail_sum_max = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_1RAIL_SUM_MAX"); e && e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 0) return static_cast<size_t>(p);
      }
      return size_t(131072);
    }();
    if (fused_sum_on && !overlap_mode && wire_mode == 2 && ((n4 & 7u) == 0u) && n4 <= 61440u) {
      const uint64_t wbytes =
          ((static_cast<uint64_t>(n4) * 4ull + static_cast<uint64_t>(n4 >> 3)) + 15ull) & ~15ull;
      const bool sr = (wbytes <= single_rail_sum_max);
      int rc = launch_rdma_reduce_sum_fused_fp8(
          reinterpret_cast<const void*>(src_dev), reinterpret_cast<void*>(dst_dev),
          static_cast<int>(n4), send_buf.dev, recv_buf.dev, meta_dev(sizes()),
          meta_dev(doorbell()), meta_dev(sent()), meta_dev(flags()), d_seq,
          static_cast<int>(rank), static_cast<int>(world), static_cast<int>(cfg.slots),
          cfg.max_bytes, meta_dev(abort_word()), d_staged, cfg.pdl, stream, sr);
      if (rc != 0) {
        err = "launch_rdma_reduce_sum_fused_fp8 failed (rc=" + std::to_string(rc) + ")";
        return false;
      }
      return true;
    }
    const uint32_t st_blocks =
        overlap_mode ? std::max<uint32_t>(1u, std::min(cfg.stage_blocks, cfg.overlap_blocks))
                     : cfg.stage_blocks;
    const uint32_t co_blocks =
        overlap_mode ? std::max<uint32_t>(1u, std::min(cfg.collect_blocks, cfg.overlap_blocks))
                     : cfg.collect_blocks;
    int rc = launch_rdma_stage(
        reinterpret_cast<const void*>(src_dev), static_cast<int>(n4), send_buf.dev,
        meta_dev(sizes()), meta_dev(doorbell()), meta_dev(sent()), d_seq, static_cast<int>(rank),
        static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes, nullptr,
        meta_dev(abort_word()), d_staged, cfg.fence ? 1 : 0, nullptr, static_cast<int>(n4),
        static_cast<int64_t>(n4), static_cast<int>(st_blocks), cfg.pdl, stream, wire_mode);
    if (rc != 0) {
      err = "launch_rdma_stage(sum) failed (rc=" + std::to_string(rc) + ")";
      return false;
    }
    rc = launch_rdma_collect_sum(
        reinterpret_cast<const void*>(src_dev), reinterpret_cast<void*>(dst_dev),
        static_cast<int>(n4), recv_buf.dev, meta_dev(flags()), d_seq, static_cast<int>(rank),
        static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes, nullptr,
        meta_dev(abort_word()), cfg.unroll ? 1 : 0, co_blocks, cfg.collect_grain, cfg.pdl, stream,
        wire_mode);
    if (rc != 0) {
      err = "launch_rdma_collect_sum failed (rc=" + std::to_string(rc) + ")";
      return false;
    }
    return true;
  }

  bool all_gather_f32(uint64_t src_dev, uint64_t dst_dev, size_t count_f32, Stream stream,
                      std::string& err) {
    if (count_f32 == 0) return true;
    if ((count_f32 & 3u) != 0) {
      err = "all_gather_f32 requires count_f32 multiple of 4";
      return false;
    }
    const size_t total_bytes = count_f32 * sizeof(float);
    if (total_bytes <= cfg.max_bytes) {
      return gather_one_slot(src_dev, dst_dev, static_cast<uint32_t>(count_f32 / 4), 0, stream,
                             err);
    }

    // Large prefill buffer: pipeline directly into strided [world, total_bytes] with ZERO
    // cudaMalloc/cudaFree/cudaMemcpyAsync/cudaStreamSynchronize!
    const size_t chunk_max = (cfg.max_bytes / 16ull) * 16ull;
    const int64_t total_n4 = static_cast<int64_t>(count_f32 / 4);
    for (size_t off = 0; off < total_bytes; off += chunk_max) {
      const size_t cbytes = std::min(chunk_max, total_bytes - off);
      if (!gather_one_slot(src_dev + off, dst_dev + off, static_cast<uint32_t>(cbytes / 16),
                           total_n4, stream, err)) {
        return false;
      }
    }
    return true;
  }

  bool all_reduce_sum_impl(uint64_t src_dev, uint64_t dst_dev, size_t count_elems, Stream stream,
                           std::string& err, bool allow_bf16_wire, bool io_bf16,
                           bool overlap_mode) {
    if (count_elems == 0) return true;
    if ((count_elems & 3u) != 0) {
      err = io_bf16 ? "all_reduce_sum_bf16 requires count_elems multiple of 4"
                    : "all_reduce_sum_f32 requires count_f32 multiple of 4";
      return false;
    }
    const uint32_t eff_stage_blocks =
        overlap_mode ? std::max<uint32_t>(1u, std::min(cfg.stage_blocks, cfg.overlap_blocks))
                     : cfg.stage_blocks;
    const uint32_t eff_collect_blocks =
        overlap_mode ? std::max<uint32_t>(1u, std::min(cfg.collect_blocks, cfg.overlap_blocks))
                     : cfg.collect_blocks;
    static const bool bf16_env_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_BF16");
      return !e || e[0] != '0';
    }();
    static const bool fp8_env_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_FP8");
      return !e || e[0] != '0';
    }();
    static const bool fp8_dec_env_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_DEC_FP8");
      return !e || e[0] != '0';
    }();
    static const size_t bf16_min_elems = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_BF16_MIN_ELEMS"); e && e[0]) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 0) return static_cast<size_t>(v);
      }
      return size_t(5120);  // R >= 1 (all decode steps use 1-hop FP8/BF16 wire!)
    }();
    const bool use_bf16 =
        io_bf16 ? ((count_elems & 7u) == 0)
                : (allow_bf16_wire && bf16_env_on && (count_elems >= bf16_min_elems) &&
                   ((count_elems & 7u) == 0));
    const size_t wire_per_f4 = use_bf16 ? 8ull : 16ull;
    const size_t elem_bytes_per_4 = io_bf16 ? 8ull : 16ull;
    const size_t max_n4 = ((cfg.max_bytes / wire_per_f4) / 2ull) * 2ull;  // even n4 -> 16B aligned
    const size_t total_n4 = count_elems / 4;
    const bool use_fp8_rs_ag = use_bf16 && fp8_env_on && world >= 4 && (count_elems >= 65536) &&
                               ((total_n4 % (static_cast<size_t>(world) * 8ull)) == 0);
    // 2-phase Reduce-Scatter + All-Gather for large prefill payloads (>= 524288 elems on FP32 I/O):
    // Keep ALL decode & batch-spec verify batches (R <= 48, <= 245760 elems) on 1-hop FP8-1x32
    // wire so R=26..48 avoids paying a 2nd RDMA hop latency (~3-4 ms/step saved at R=32..48!).
    static const size_t rs_ag_min_f32_elems = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_RSAG_MIN_ELEMS"); e && e[0]) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 0) return static_cast<size_t>(v);
      }
      return size_t(524288);
    }();
    const size_t shard_align = use_fp8_rs_ag ? 8ull : 2ull;
    const size_t blk_align = static_cast<size_t>(world) * shard_align;
    const bool rs_ag_eligible =
        use_bf16 && world >= 4 && (io_bf16 || count_elems >= rs_ag_min_f32_elems) &&
        (io_bf16 ? ((total_n4 % blk_align) == 0) : ((total_n4 % world) == 0));
    if (rs_ag_eligible) {
      static const size_t env_stripe_bytes = [] {
        if (const char* kb_s = std::getenv("BLACKFOLD_DSV41_RDMA_STRIPE_KB"); kb_s && kb_s[0]) {
          const long kb = std::strtol(kb_s, nullptr, 10);
          if (kb <= 0) return size_t(0);
          return static_cast<size_t>(kb) << 10;
        }
        const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_STRIPE_MB");
        if (!e || !e[0]) return size_t(2ull << 20);  // default 2 MiB/shard (finer GPU/RoCEv2 pipeline)
        const long mb = std::strtol(e, nullptr, 10);
        if (mb <= 0) return size_t(0);  // 0 = disable micro-stripe pipelining (use max_bytes)
        return static_cast<size_t>(mb) << 20;
      }();
      const size_t eff_slot_bytes =
          (cfg.slots >= 6 && env_stripe_bytes > 0)
              ? std::min(cfg.max_bytes, env_stripe_bytes)
              : cfg.max_bytes;
      // FP8 wire bytes for shard_n4 = 8*B: ((33*B + 15) & ~15) <= eff_slot_bytes
      // <=> 33*B <= (eff_slot_bytes & ~15).
      const size_t max_shard_n4 =
          use_fp8_rs_ag ? (((eff_slot_bytes & ~size_t(15)) / 33ull) * 8ull)
                        : (((eff_slot_bytes / 8ull) / 2ull) * 2ull);  // even n4 -> 16B aligned
      const size_t max_block_n4 = max_shard_n4 * world;
      if (max_shard_n4 >= shard_align) {
        if (failed.load(std::memory_order_acquire)) {
          err = "RDMA ring failed: " + fail_msg;
          return false;
        }
        auto* d_seq = static_cast<uint64_t*>(d_scalars);
        auto* d_staged = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(d_scalars) + 8);
        struct Stripe {
          size_t off_bytes;
          int shard_n4;
        };
        std::vector<Stripe> stripes;
        size_t off4 = 0;
        while (off4 < total_n4) {
          size_t rem4 = total_n4 - off4;
          size_t blk4 = std::min(rem4, max_block_n4);
          blk4 = (blk4 / blk_align) * blk_align;
          if (blk4 == 0) break;
          stripes.push_back({off4 * elem_bytes_per_4, static_cast<int>(blk4 / world)});
          off4 += blk4;
        }

        auto do_rs_stage = [&](const Stripe& st) -> bool {
          int rc = use_fp8_rs_ag
                       ? launch_rdma_rs_stage_fp8(
                             reinterpret_cast<const void*>(src_dev + st.off_bytes), st.shard_n4,
                             send_buf.dev, meta_dev(sizes()), meta_dev(doorbell()),
                             meta_dev(sent()), d_seq, static_cast<int>(rank),
                             static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes,
                             meta_dev(abort_word()), d_staged, cfg.fence ? 1 : 0,
                             static_cast<int>(eff_stage_blocks), cfg.pdl, stream, io_bf16)
                       : launch_rdma_rs_stage_bf16(
                             reinterpret_cast<const void*>(src_dev + st.off_bytes), st.shard_n4,
                             send_buf.dev, meta_dev(sizes()), meta_dev(doorbell()),
                             meta_dev(sent()), d_seq, static_cast<int>(rank),
                             static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes,
                             meta_dev(abort_word()), d_staged, cfg.fence ? 1 : 0,
                             static_cast<int>(eff_stage_blocks), cfg.pdl, stream, io_bf16);
          if (rc != 0) {
            err = std::string(use_fp8_rs_ag ? "launch_rdma_rs_stage_fp8"
                                            : "launch_rdma_rs_stage_bf16") +
                  " failed (rc=" + std::to_string(rc) + ")";
            return false;
          }
          return true;
        };
        auto do_rs_collect_ag_stage = [&](const Stripe& st, int rs_lag) -> bool {
          int rc = use_fp8_rs_ag
                       ? launch_rdma_rs_collect_ag_stage_fp8(
                             reinterpret_cast<const void*>(src_dev + st.off_bytes),
                             reinterpret_cast<void*>(dst_dev + st.off_bytes), st.shard_n4,
                             recv_buf.dev, send_buf.dev, meta_dev(flags()), meta_dev(sizes()),
                             meta_dev(doorbell()), meta_dev(sent()), d_seq, static_cast<int>(rank),
                             static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes,
                             meta_dev(abort_word()), d_staged, cfg.fence ? 1 : 0,
                             eff_collect_blocks, cfg.pdl, stream, rs_lag, io_bf16)
                       : launch_rdma_rs_collect_ag_stage_bf16(
                             reinterpret_cast<const void*>(src_dev + st.off_bytes),
                             reinterpret_cast<void*>(dst_dev + st.off_bytes), st.shard_n4,
                             recv_buf.dev, send_buf.dev, meta_dev(flags()), meta_dev(sizes()),
                             meta_dev(doorbell()), meta_dev(sent()), d_seq, static_cast<int>(rank),
                             static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes,
                             meta_dev(abort_word()), d_staged, cfg.fence ? 1 : 0,
                             eff_collect_blocks, cfg.pdl, stream, rs_lag, io_bf16);
          if (rc != 0) {
            err = std::string(use_fp8_rs_ag ? "launch_rdma_rs_collect_ag_stage_fp8"
                                            : "launch_rdma_rs_collect_ag_stage_bf16") +
                  " failed (rc=" + std::to_string(rc) + ")";
            return false;
          }
          return true;
        };
        auto do_ag_collect = [&](const Stripe& st, int ag_lag) -> bool {
          int rc = use_fp8_rs_ag
                       ? launch_rdma_ag_collect_fp8(
                             reinterpret_cast<void*>(dst_dev + st.off_bytes), st.shard_n4,
                             recv_buf.dev, meta_dev(flags()), d_seq, static_cast<int>(rank),
                             static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes,
                             meta_dev(abort_word()), eff_collect_blocks, cfg.collect_grain,
                             cfg.pdl, stream, ag_lag, io_bf16)
                       : launch_rdma_ag_collect_bf16(
                             reinterpret_cast<void*>(dst_dev + st.off_bytes), st.shard_n4,
                             recv_buf.dev, meta_dev(flags()), d_seq, static_cast<int>(rank),
                             static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes,
                             meta_dev(abort_word()), eff_collect_blocks, cfg.collect_grain,
                             cfg.pdl, stream, ag_lag, io_bf16);
          if (rc != 0) {
            err = std::string(use_fp8_rs_ag ? "launch_rdma_ag_collect_fp8"
                                            : "launch_rdma_ag_collect_bf16") +
                  " failed (rc=" + std::to_string(rc) + ")";
            return false;
          }
          return true;
        };

        const size_t S = stripes.size();
        if (S == 1 || cfg.slots < 6 || env_stripe_bytes == 0) {
          for (size_t k = 0; k < S; ++k) {
            if (!do_rs_stage(stripes[k])) return false;
            if (!do_rs_collect_ag_stage(stripes[k], 0)) return false;
            if (!do_ag_collect(stripes[k], 0)) return false;
          }
        } else if (S >= 2) {
          // Pipelined wave schedule (overlaps GPU pack/reduce/unpack with dual-rail RS+AG):
          if (!do_rs_stage(stripes[0])) return false;
          if (!do_rs_stage(stripes[1])) return false;
          if (!do_rs_collect_ag_stage(stripes[0], 1)) return false;
          for (size_t k = 2; k < S; ++k) {
            if (!do_rs_stage(stripes[k])) return false;
            if (!do_ag_collect(stripes[k - 2], 1)) return false;
            if (!do_rs_collect_ag_stage(stripes[k - 1], 2)) return false;
          }
          if (!do_ag_collect(stripes[S - 2], 0)) return false;
          if (!do_rs_collect_ag_stage(stripes[S - 1], 1)) return false;
          if (!do_ag_collect(stripes[S - 1], 0)) return false;
        }
        if (off4 == total_n4) return true;
        if (io_bf16) {
          err = "all_reduce_sum_bf16 had unaligned tail after RS+AG";
          return false;
        }
        // Tail fallback for any remainder not divisible by (world * 2)
        if (off4 < total_n4) {
          for (; off4 < total_n4; off4 += max_n4) {
            const size_t cn4 = std::min(max_n4, total_n4 - off4);
            const size_t off_bytes = off4 * 16ull;
            if (!reduce_sum_one_slot(src_dev + off_bytes, dst_dev + off_bytes,
                                     static_cast<uint32_t>(cn4), use_bf16, stream, err,
                                     overlap_mode)) {
              return false;
            }
          }
          return true;
        }
      }
    }
    if (io_bf16) {
      err = "all_reduce_sum_bf16 requires world >= 4 and RS+AG-aligned count_elems";
      return false;
    }
    // 1-hop FP8-1x32 wire for decode all-reduce (2x less bytes than BF16, zero extra hop!)
    const bool use_fp8_1hop = use_bf16 && fp8_env_on && fp8_dec_env_on && ((total_n4 & 7u) == 0);
    const int wire_mode_1hop = use_fp8_1hop ? 2 : (use_bf16 ? 1 : 0);
    const size_t max_n4_1hop =
        use_fp8_1hop ? (((cfg.max_bytes & ~size_t(15)) / 33ull) * 8ull) : max_n4;
    if (total_n4 <= max_n4_1hop) {
      return reduce_sum_one_slot(src_dev, dst_dev, static_cast<uint32_t>(total_n4), wire_mode_1hop,
                                 stream, err, overlap_mode);
    }
    // Pipeline across ring slots directly into dst_dev + off (zero malloc, zero host sync).
    for (size_t off4 = 0; off4 < total_n4; off4 += max_n4_1hop) {
      const size_t cn4 = std::min(max_n4_1hop, total_n4 - off4);
      const size_t off_bytes = off4 * 16ull;
      if (!reduce_sum_one_slot(src_dev + off_bytes, dst_dev + off_bytes,
                               static_cast<uint32_t>(cn4), wire_mode_1hop, stream, err,
                               overlap_mode)) {
        return false;
      }
    }
    return true;
  }

  bool all_reduce_sum_f32(uint64_t src_dev, uint64_t dst_dev, size_t count_f32, Stream stream,
                          std::string& err, bool allow_bf16_wire, bool overlap_mode) {
    return all_reduce_sum_impl(src_dev, dst_dev, count_f32, stream, err, allow_bf16_wire,
                               /*io_bf16=*/false, overlap_mode);
  }

  bool all_reduce_sum_bf16(uint64_t src_bf16, uint64_t dst_bf16, size_t count_elems, Stream stream,
                           std::string& err, bool overlap_mode) {
    return all_reduce_sum_impl(src_bf16, dst_bf16, count_elems, stream, err,
                               /*allow_bf16_wire=*/true, /*io_bf16=*/true, overlap_mode);
  }

  static size_t prefill_stripe_bytes() {
    static const size_t v = [] {
      if (const char* kb_s = std::getenv("BLACKFOLD_DSV41_RDMA_STRIPE_KB"); kb_s && kb_s[0]) {
        const long kb = std::strtol(kb_s, nullptr, 10);
        if (kb <= 0) return size_t(0);
        return static_cast<size_t>(kb) << 10;
      }
      const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_STRIPE_MB");
      if (!e || !e[0]) return size_t(2ull << 20);
      const long mb = std::strtol(e, nullptr, 10);
      if (mb <= 0) return size_t(0);
      return static_cast<size_t>(mb) << 20;
    }();
    return v;
  }

  static size_t prefill_pipeline_lag(size_t num_stripes, uint32_t slots) {
    if (num_stripes <= 1 || slots < 4) return 0;
    // Proven race-free upper bound: while we collect(j), peers can have received at most j + L
    // and therefore advance up to stage(j + 2*L + 1). Requiring 2*L + 1 < slots guarantees
    // recv_ring[slot(j)] can never be overwritten even across consecutive collectives.
    const size_t safe_max = static_cast<size_t>((slots - 2u) / 2u);
    static const size_t env_lag = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_LAG"); e && e[0]) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 0) return static_cast<size_t>(v);
      }
      return size_t(3);  // default deep pipeline (4 stripes in flight on 8-slot ring)
    }();
    return std::min({num_stripes - 1, safe_max, env_lag});
  }

  bool reduce_scatter_sum_bf16(uint64_t src_bf16, uint64_t dst_shard_bf16, size_t shard_elems,
                               Stream stream, std::string& err, bool overlap_mode,
                               int rs_wire_mode = 0, size_t peer_stride_elems = 0) {
    if (shard_elems == 0) return true;
    if (world < 2 || (shard_elems & 31u) != 0) {
      err = "reduce_scatter_sum_bf16 requires world >= 2 and shard_elems multiple of 32";
      return false;
    }
    if (peer_stride_elems != 0 && ((peer_stride_elems & 3u) != 0 || peer_stride_elems < shard_elems)) {
      err = "reduce_scatter_sum_bf16 invalid peer_stride_elems";
      return false;
    }
    if (failed.load(std::memory_order_acquire)) {
      err = "RDMA ring failed: " + fail_msg;
      return false;
    }
    const uint32_t eff_stage_blocks =
        overlap_mode ? std::max<uint32_t>(1u, std::min(cfg.stage_blocks, cfg.overlap_blocks))
                     : cfg.stage_blocks;
    const uint32_t eff_collect_blocks =
        overlap_mode ? std::max<uint32_t>(1u, std::min(cfg.collect_blocks, cfg.overlap_blocks))
                     : cfg.collect_blocks;
    const size_t total_shard_n4 = shard_elems / 4;
    const size_t eff_peer_stride_n4 =
        (peer_stride_elems > 0) ? (peer_stride_elems / 4) : total_shard_n4;
    const size_t env_stripe_bytes = prefill_stripe_bytes();
    const size_t eff_slot_bytes =
        (cfg.slots >= 6 && env_stripe_bytes > 0) ? std::min(cfg.max_bytes, env_stripe_bytes)
                                                 : cfg.max_bytes;
    const size_t max_st_n4 =
        (rs_wire_mode == 2)
            ? (((eff_slot_bytes - 16ull) / 18ull) * 8ull)
            : ((rs_wire_mode == 1) ? (((eff_slot_bytes - 32ull) / 26ull) * 8ull)
                                   : (((eff_slot_bytes & ~size_t(15)) / 33ull) * 8ull));
    if (max_st_n4 < 8) {
      err = "reduce_scatter_sum_bf16 slot too small";
      return false;
    }
    struct Stripe {
      size_t off_bytes;
      int n4;
    };
    std::vector<Stripe> stripes;
    for (size_t off4 = 0; off4 < total_shard_n4;) {
      size_t blk4 = std::min(total_shard_n4 - off4, max_st_n4);
      blk4 = (blk4 / 8ull) * 8ull;
      stripes.push_back({off4 * 8ull, static_cast<int>(blk4)});
      off4 += blk4;
    }
    auto* d_seq = static_cast<uint64_t*>(d_scalars);
    auto* d_staged = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(d_scalars) + 8);
    auto do_stage = [&](const Stripe& st) -> bool {
      const void* src_p = reinterpret_cast<const void*>(src_bf16 + st.off_bytes);
      int rc =
          (rs_wire_mode == 2)
              ? launch_rdma_rs_stage_nvfp4(src_p, st.n4, send_buf.dev, meta_dev(sizes()),
                                           meta_dev(doorbell()), meta_dev(sent()), d_seq,
                                           static_cast<int>(rank), static_cast<int>(world),
                                           static_cast<int>(cfg.slots), cfg.max_bytes,
                                           meta_dev(abort_word()), d_staged, cfg.fence ? 1 : 0,
                                           static_cast<int>(eff_stage_blocks), cfg.pdl, stream,
                                           eff_peer_stride_n4)
              : ((rs_wire_mode == 1)
                     ? launch_rdma_rs_stage_int6(src_p, st.n4, send_buf.dev, meta_dev(sizes()),
                                                 meta_dev(doorbell()), meta_dev(sent()), d_seq,
                                                 static_cast<int>(rank), static_cast<int>(world),
                                                 static_cast<int>(cfg.slots), cfg.max_bytes,
                                                 meta_dev(abort_word()), d_staged,
                                                 cfg.fence ? 1 : 0,
                                                 static_cast<int>(eff_stage_blocks), cfg.pdl,
                                                 stream, eff_peer_stride_n4)
                     : launch_rdma_rs_stage_fp8(src_p, st.n4, send_buf.dev, meta_dev(sizes()),
                                                meta_dev(doorbell()), meta_dev(sent()), d_seq,
                                                static_cast<int>(rank), static_cast<int>(world),
                                                static_cast<int>(cfg.slots), cfg.max_bytes,
                                                meta_dev(abort_word()), d_staged,
                                                cfg.fence ? 1 : 0,
                                                static_cast<int>(eff_stage_blocks), cfg.pdl,
                                                stream, /*io_bf16=*/true, eff_peer_stride_n4));
      if (rc != 0) {
        err = "launch_rdma_rs_stage(RS) failed (rc=" + std::to_string(rc) + ")";
        return false;
      }
      return true;
    };
    auto do_collect = [&](const Stripe& st, int rs_lag) -> bool {
      const void* src_p = reinterpret_cast<const void*>(src_bf16 + st.off_bytes);
      void* dst_p = reinterpret_cast<void*>(dst_shard_bf16 + st.off_bytes);
      int rc =
          (rs_wire_mode == 2)
              ? launch_rdma_rs_collect_nvfp4(src_p, dst_p, st.n4, recv_buf.dev, meta_dev(flags()),
                                             d_seq, static_cast<int>(rank), static_cast<int>(world),
                                             static_cast<int>(cfg.slots), cfg.max_bytes,
                                             meta_dev(abort_word()), eff_collect_blocks, cfg.pdl,
                                             stream, rs_lag, eff_peer_stride_n4)
              : ((rs_wire_mode == 1)
                     ? launch_rdma_rs_collect_int6(src_p, dst_p, st.n4, recv_buf.dev,
                                                   meta_dev(flags()), d_seq, static_cast<int>(rank),
                                                   static_cast<int>(world),
                                                   static_cast<int>(cfg.slots), cfg.max_bytes,
                                                   meta_dev(abort_word()), eff_collect_blocks,
                                                   cfg.pdl, stream, rs_lag, eff_peer_stride_n4)
                     : launch_rdma_rs_collect_fp8(src_p, dst_p, st.n4, recv_buf.dev,
                                                  meta_dev(flags()), d_seq, static_cast<int>(rank),
                                                  static_cast<int>(world),
                                                  static_cast<int>(cfg.slots), cfg.max_bytes,
                                                  meta_dev(abort_word()), eff_collect_blocks,
                                                  cfg.pdl, stream, rs_lag, /*io_bf16=*/true,
                                                  eff_peer_stride_n4));
      if (rc != 0) {
        err = "launch_rdma_rs_collect_fp8(RS) failed (rc=" + std::to_string(rc) + ")";
        return false;
      }
      return true;
    };
    const size_t S = stripes.size();
    const size_t L = (env_stripe_bytes == 0) ? 0 : prefill_pipeline_lag(S, cfg.slots);
    if (S == 1 || L == 0) {
      for (size_t k = 0; k < S; ++k) {
        if (!do_stage(stripes[k])) return false;
        if (!do_collect(stripes[k], 0)) return false;
      }
    } else {
      for (size_t k = 0; k <= L; ++k) {
        if (!do_stage(stripes[k])) return false;
      }
      for (size_t k = L + 1; k < S; ++k) {
        if (!do_collect(stripes[k - L - 1], static_cast<int>(L))) return false;
        if (!do_stage(stripes[k])) return false;
      }
      for (size_t r = L + 1; r-- > 0;) {
        if (!do_collect(stripes[S - 1 - r], static_cast<int>(r))) return false;
      }
    }
    return true;
  }

  bool all_gather_bf16(uint64_t src_shard_bf16, uint64_t dst_bf16, size_t shard_elems,
                       Stream stream, std::string& err, bool overlap_mode, bool fp8_wire,
                       const RdmaAgQuantOut* quant_out = nullptr, bool nvfp4_wire = false,
                       size_t peer_stride_elems = 0) {
    if (shard_elems == 0) return true;
    if (world < 2) {
      err = "all_gather_bf16 requires world >= 2";
      return false;
    }
    const size_t align_elems = (nvfp4_wire || fp8_wire) ? 32ull : 8ull;
    if ((shard_elems % align_elems) != 0) {
      err = (nvfp4_wire || fp8_wire) ? "all_gather_bf16(fp8/nvfp4) requires shard_elems multiple of 32"
                                     : "all_gather_bf16(bf16) requires shard_elems multiple of 8";
      return false;
    }
    if (failed.load(std::memory_order_acquire)) {
      err = "RDMA ring failed: " + fail_msg;
      return false;
    }
    const uint32_t eff_stage_blocks =
        overlap_mode ? std::max<uint32_t>(1u, std::min(cfg.stage_blocks, cfg.overlap_blocks))
                     : cfg.stage_blocks;
    const uint32_t eff_collect_blocks =
        overlap_mode ? std::max<uint32_t>(1u, std::min(cfg.collect_blocks, cfg.overlap_blocks))
                     : cfg.collect_blocks;
    const size_t total_shard_n4 = shard_elems / 4;
    const size_t env_stripe_bytes = prefill_stripe_bytes();
    const size_t eff_slot_bytes =
        (cfg.slots >= 6 && env_stripe_bytes > 0) ? std::min(cfg.max_bytes, env_stripe_bytes)
                                                 : cfg.max_bytes;
    const size_t st_align = (nvfp4_wire || fp8_wire) ? 8ull : 2ull;
    const size_t max_st_n4 =
        nvfp4_wire ? (((eff_slot_bytes - 16ull) / 18ull) * 8ull)
                   : (fp8_wire ? (((eff_slot_bytes & ~size_t(15)) / 33ull) * 8ull)
                               : (((eff_slot_bytes / 8ull) / 2ull) * 2ull));
    if (max_st_n4 < st_align) {
      err = "all_gather_bf16 slot too small";
      return false;
    }
    struct Stripe {
      size_t off_bytes;
      int n4;
    };
    std::vector<Stripe> stripes;
    for (size_t off4 = 0; off4 < total_shard_n4;) {
      size_t blk4 = std::min(total_shard_n4 - off4, max_st_n4);
      blk4 = (blk4 / st_align) * st_align;
      stripes.push_back({off4 * 8ull, static_cast<int>(blk4)});
      off4 += blk4;
    }
    auto* d_seq = static_cast<uint64_t*>(d_scalars);
    auto* d_staged = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(d_scalars) + 8);
    const size_t pstride_n4 =
        (peer_stride_elems > 0) ? (peer_stride_elems / 4ull) : total_shard_n4;
    const size_t own_rank_off = static_cast<size_t>(rank) * pstride_n4 * 8ull;
    auto do_stage = [&](const Stripe& st) -> bool {
      const void* src_p = reinterpret_cast<const void*>(src_shard_bf16 + st.off_bytes);
      void* own_p = reinterpret_cast<void*>(dst_bf16 + own_rank_off + st.off_bytes);
      int rc =
          nvfp4_wire
              ? launch_rdma_ag_stage_nvfp4(src_p, own_p, st.n4, send_buf.dev, meta_dev(sizes()),
                                           meta_dev(doorbell()), meta_dev(sent()), d_seq,
                                           static_cast<int>(rank), static_cast<int>(world),
                                           static_cast<int>(cfg.slots), cfg.max_bytes,
                                           meta_dev(abort_word()), d_staged, cfg.fence ? 1 : 0,
                                           static_cast<int>(eff_stage_blocks), cfg.pdl, stream)
              : (fp8_wire
                     ? launch_rdma_ag_stage_fp8(src_p, own_p, st.n4, send_buf.dev,
                                                meta_dev(sizes()), meta_dev(doorbell()),
                                                meta_dev(sent()), d_seq, static_cast<int>(rank),
                                                static_cast<int>(world),
                                                static_cast<int>(cfg.slots), cfg.max_bytes,
                                                meta_dev(abort_word()), d_staged,
                                                cfg.fence ? 1 : 0,
                                                static_cast<int>(eff_stage_blocks), cfg.pdl, stream,
                                                /*io_bf16=*/true)
                     : launch_rdma_ag_stage_bf16(src_p, own_p, st.n4, send_buf.dev,
                                                 meta_dev(sizes()), meta_dev(doorbell()),
                                                 meta_dev(sent()), d_seq, static_cast<int>(rank),
                                                 static_cast<int>(world),
                                                 static_cast<int>(cfg.slots), cfg.max_bytes,
                                                 meta_dev(abort_word()), d_staged,
                                                 cfg.fence ? 1 : 0,
                                                 static_cast<int>(eff_stage_blocks), cfg.pdl,
                                                 stream, /*io_bf16=*/true));
      if (rc != 0) {
        err = "launch_rdma_ag_stage failed (rc=" + std::to_string(rc) + ")";
        return false;
      }
      return true;
    };
    auto do_collect = [&](const Stripe& st, int ag_lag) -> bool {
      void* dst_p = reinterpret_cast<void*>(dst_bf16 + st.off_bytes);
      RdmaAgQuantOut q_st{};
      const RdmaAgQuantOut* q_ptr = nullptr;
      if ((nvfp4_wire || fp8_wire) && quant_out != nullptr) {
        q_st = *quant_out;
        q_st.stripe_off4 = quant_out->stripe_off4 + (st.off_bytes / 8ull);
        q_ptr = &q_st;
      }
      int rc =
          nvfp4_wire
              ? launch_rdma_ag_collect_nvfp4(
                    dst_p, st.n4, recv_buf.dev, meta_dev(flags()), d_seq, static_cast<int>(rank),
                    static_cast<int>(world), static_cast<int>(cfg.slots), cfg.max_bytes,
                    meta_dev(abort_word()), eff_collect_blocks, cfg.collect_grain, cfg.pdl, stream,
                    ag_lag, pstride_n4, q_ptr)
              : (fp8_wire
                     ? launch_rdma_ag_collect_fp8(
                           dst_p, st.n4, recv_buf.dev, meta_dev(flags()), d_seq,
                           static_cast<int>(rank), static_cast<int>(world),
                           static_cast<int>(cfg.slots), cfg.max_bytes, meta_dev(abort_word()),
                           eff_collect_blocks, cfg.collect_grain, cfg.pdl, stream, ag_lag,
                           /*io_bf16=*/true, pstride_n4, q_ptr)
                     : launch_rdma_ag_collect_bf16(
                           dst_p, st.n4, recv_buf.dev, meta_dev(flags()), d_seq,
                           static_cast<int>(rank), static_cast<int>(world),
                           static_cast<int>(cfg.slots), cfg.max_bytes, meta_dev(abort_word()),
                           eff_collect_blocks, cfg.collect_grain, cfg.pdl, stream, ag_lag,
                           /*io_bf16=*/true, pstride_n4));
      if (rc != 0) {
        err = "launch_rdma_ag_collect failed (rc=" + std::to_string(rc) + ")";
        return false;
      }
      return true;
    };
    const size_t S = stripes.size();
    const size_t L = (env_stripe_bytes == 0) ? 0 : prefill_pipeline_lag(S, cfg.slots);
    if (S == 1 || L == 0) {
      for (size_t k = 0; k < S; ++k) {
        if (!do_stage(stripes[k])) return false;
        if (!do_collect(stripes[k], 0)) return false;
      }
    } else {
      for (size_t k = 0; k <= L; ++k) {
        if (!do_stage(stripes[k])) return false;
      }
      for (size_t k = L + 1; k < S; ++k) {
        if (!do_collect(stripes[k - L - 1], static_cast<int>(L))) return false;
        if (!do_stage(stripes[k])) return false;
      }
      for (size_t r = L + 1; r-- > 0;) {
        if (!do_collect(stripes[S - 1 - r], static_cast<int>(r))) return false;
      }
    }
    return true;
  }
};

#else  // Stub when built without Linux + libibverbs + CUDA (e.g. macOS CPU build)

struct Dsv41RdmaRing::Impl {
  RdmaSettings cfg;
  bool init_and_connect(Dsv41Link&, uint32_t, uint32_t, const RdmaSettings&, std::string& err) {
    err = "Dsv41RdmaRing requires Linux + CUDA + libibverbs";
    return false;
  }
  bool init_and_connect_mesh(Dsv41MeshLink&, uint32_t, uint32_t, const RdmaSettings&,
                             std::string& err) {
    err = "Dsv41RdmaRing requires Linux + CUDA + libibverbs";
    return false;
  }
  void shutdown() {}
  void set_fail(const std::string&) {}
  bool all_gather_f32(uint64_t, uint64_t, size_t, Stream, std::string& err) {
    err = "Dsv41RdmaRing unavailable";
    return false;
  }
  bool all_reduce_sum_f32(uint64_t, uint64_t, size_t, Stream, std::string& err, bool, bool) {
    err = "Dsv41RdmaRing unavailable";
    return false;
  }
  bool all_reduce_sum_bf16(uint64_t, uint64_t, size_t, Stream, std::string& err, bool) {
    err = "Dsv41RdmaRing unavailable";
    return false;
  }
  bool reduce_scatter_sum_bf16(uint64_t, uint64_t, size_t, Stream, std::string& err, bool, int,
                               size_t) {
    err = "Dsv41RdmaRing unavailable";
    return false;
  }
  bool all_gather_bf16(uint64_t, uint64_t, size_t, Stream, std::string& err, bool, bool,
                       const RdmaAgQuantOut*, bool, size_t = 0) {
    err = "Dsv41RdmaRing unavailable";
    return false;
  }
  std::atomic<bool> failed{false};
  std::string fail_msg;
  uint32_t nd = 0;
  uint32_t nqp = 1;
};

#endif

Dsv41RdmaRing::Dsv41RdmaRing() : impl_(std::make_unique<Impl>()) {}
Dsv41RdmaRing::~Dsv41RdmaRing() { shutdown(); }

bool Dsv41RdmaRing::init_and_connect(Dsv41Link& link, uint32_t rank, uint32_t world,
                                     const RdmaSettings& cfg, std::string& err) {
  return impl_->init_and_connect(link, rank, world, cfg, err);
}

bool Dsv41RdmaRing::init_and_connect_mesh(Dsv41MeshLink& link, uint32_t rank, uint32_t world,
                                          const RdmaSettings& cfg, std::string& err) {
  return impl_->init_and_connect_mesh(link, rank, world, cfg, err);
}

void Dsv41RdmaRing::shutdown() { impl_->shutdown(); }
void Dsv41RdmaRing::abort(const std::string& reason) { impl_->set_fail(reason); }
bool Dsv41RdmaRing::failed() const { return impl_->failed.load(std::memory_order_acquire); }
std::string Dsv41RdmaRing::failure_reason() const { return impl_->fail_msg; }
bool Dsv41RdmaRing::all_gather_f32(uint64_t src_dev, uint64_t dst_dev, size_t count_f32,
                                   Stream stream, std::string& err) {
  return impl_->all_gather_f32(src_dev, dst_dev, count_f32, stream, err);
}
bool Dsv41RdmaRing::all_reduce_sum_f32(uint64_t src_dev, uint64_t dst_dev, size_t count_f32,
                                       Stream stream, std::string& err, bool allow_bf16_wire,
                                       bool overlap_mode) {
  return impl_->all_reduce_sum_f32(src_dev, dst_dev, count_f32, stream, err, allow_bf16_wire,
                                   overlap_mode);
}
bool Dsv41RdmaRing::all_reduce_sum_bf16(uint64_t src_bf16, uint64_t dst_bf16, size_t count_elems,
                                        Stream stream, std::string& err, bool overlap_mode) {
  return impl_->all_reduce_sum_bf16(src_bf16, dst_bf16, count_elems, stream, err, overlap_mode);
}
bool Dsv41RdmaRing::reduce_scatter_sum_bf16(uint64_t src_bf16, uint64_t dst_shard_bf16,
                                            size_t shard_elems, Stream stream, std::string& err,
                                            bool overlap_mode, int rs_wire_mode,
                                            size_t peer_stride_elems) {
  return impl_->reduce_scatter_sum_bf16(src_bf16, dst_shard_bf16, shard_elems, stream, err,
                                        overlap_mode, rs_wire_mode, peer_stride_elems);
}
bool Dsv41RdmaRing::all_gather_bf16(uint64_t src_shard_bf16, uint64_t dst_bf16, size_t shard_elems,
                                    Stream stream, std::string& err, bool overlap_mode,
                                    bool fp8_wire, const RdmaAgQuantOut* quant_out,
                                    bool nvfp4_wire, size_t peer_stride_elems) {
  return impl_->all_gather_bf16(src_shard_bf16, dst_bf16, shard_elems, stream, err, overlap_mode,
                                fp8_wire, quant_out, nvfp4_wire, peer_stride_elems);
}
uint32_t Dsv41RdmaRing::num_rails() const { return impl_->nd; }
uint32_t Dsv41RdmaRing::qps_per_peer() const { return impl_->nqp; }
size_t Dsv41RdmaRing::max_slot_bytes() const { return impl_->cfg.max_bytes; }

}  // namespace bf::dsv41
