#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "blackfold/wire.hpp"

namespace bf {

struct Frame {
  FrameHeader header;
  std::vector<uint8_t> payload;
};

struct TcpTuneOptions {
  bool nodelay = true;
  bool quickack = true;     // Linux TCP_QUICKACK
  int busy_poll_us = 50;    // Linux SO_BUSY_POLL (0 disables)
  int io_timeout_ms = 5000; // Per-read/write timeout; torn write retires socket
};

// Pluggable worker<->router byte transport (Phase 0: tuned TCP; future: io_uring / RoCE).
class Transport {
 public:
  virtual ~Transport() = default;
  virtual bool send_frame(const FrameHeader& hdr, const uint8_t* payload, size_t len) = 0;
  virtual bool recv_frame(Frame& out) = 0;
  virtual void close() = 0;
  virtual bool is_open() const = 0;
};

// Persistent binary TCP transport with torn-write retirement semantics.
class TcpTransport final : public Transport {
 public:
  explicit TcpTransport(int fd, TcpTuneOptions opts = {});
  ~TcpTransport() override;

  TcpTransport(const TcpTransport&) = delete;
  TcpTransport& operator=(const TcpTransport&) = delete;
  TcpTransport(TcpTransport&& other) noexcept;
  TcpTransport& operator=(TcpTransport&& other) noexcept;

  static TcpTransport connect(const std::string& host, uint16_t port,
                              TcpTuneOptions opts = {});

  bool send_frame(const FrameHeader& hdr, const uint8_t* payload, size_t len) override;
  bool recv_frame(Frame& out) override;
  void close() override;
  bool is_open() const override { return fd_ >= 0; }
  int fd() const { return fd_; }

 private:
  void apply_tuning();
  bool write_exact(const uint8_t* buf, size_t len);
  bool read_exact(uint8_t* buf, size_t len);

  int fd_ = -1;
  TcpTuneOptions opts_{};
};

class TcpListener {
 public:
  TcpListener() = default;
  ~TcpListener();

  TcpListener(const TcpListener&) = delete;
  TcpListener& operator=(const TcpListener&) = delete;

  bool bind_and_listen(const std::string& bind_host, uint16_t port, int backlog = 2048);
  TcpTransport accept(TcpTuneOptions opts = {}) const;
  uint16_t bound_port() const { return bound_port_; }
  int fd() const { return fd_; }
  void close();

 private:
  int fd_ = -1;
  uint16_t bound_port_ = 0;
};

}  // namespace bf
