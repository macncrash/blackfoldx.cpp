#include "blackfold/transport.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>

namespace bf {

TcpTransport::TcpTransport(int fd, TcpTuneOptions opts) : fd_(fd), opts_(opts) {
  if (fd_ >= 0) apply_tuning();
}

TcpTransport::~TcpTransport() { close(); }

TcpTransport::TcpTransport(TcpTransport&& other) noexcept
    : fd_(other.fd_), opts_(other.opts_) {
  other.fd_ = -1;
}

TcpTransport& TcpTransport::operator=(TcpTransport&& other) noexcept {
  if (this != &other) {
    close();
    fd_ = other.fd_;
    opts_ = other.opts_;
    other.fd_ = -1;
  }
  return *this;
}

void TcpTransport::apply_tuning() {
  if (fd_ < 0) return;
  int one = 1;
  if (opts_.nodelay) {
    ::setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  }
#ifdef __linux__
  if (opts_.quickack) {
    ::setsockopt(fd_, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
  }
  if (opts_.busy_poll_us > 0) {
    ::setsockopt(fd_, SOL_SOCKET, SO_BUSY_POLL, &opts_.busy_poll_us, sizeof(opts_.busy_poll_us));
  }
#endif
  if (opts_.io_timeout_ms > 0) {
    timeval tv{};
    tv.tv_sec = opts_.io_timeout_ms / 1000;
    tv.tv_usec = (opts_.io_timeout_ms % 1000) * 1000;
    ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  }
}

TcpTransport TcpTransport::connect(const std::string& host, uint16_t port,
                                   TcpTuneOptions opts) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;

  addrinfo* res = nullptr;
  std::string port_str = std::to_string(port);
  if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
    return TcpTransport(-1, opts);
  }

  int fd = -1;
  for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
    fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (fd < 0) continue;
    if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) {
      break;
    }
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);
  return TcpTransport(fd, opts);
}

bool TcpTransport::write_exact(const uint8_t* buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags = MSG_NOSIGNAL;
#endif
    ssize_t n = ::send(fd_, buf + off, len - off, flags);
    if (n < 0) {
      if (errno == EINTR) continue;
      // Torn write: retire connection immediately; never reuse.
      close();
      return false;
    }
    if (n == 0) {
      close();
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

bool TcpTransport::read_exact(uint8_t* buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::recv(fd_, buf + off, len - off, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      close();
      return false;
    }
    if (n == 0) {
      close();
      return false;
    }
    off += static_cast<size_t>(n);
  }
#ifdef __linux__
  if (opts_.quickack && fd_ >= 0) {
    int one = 1;
    ::setsockopt(fd_, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
  }
#endif
  return true;
}

bool TcpTransport::send_frame(const FrameHeader& hdr_in, const uint8_t* payload, size_t len) {
  if (fd_ < 0 || len > kMaxFramePayloadBytes) return false;
  FrameHeader hdr = hdr_in;
  hdr.magic = kWireMagic;
  hdr.version = kWireVersion;
  hdr.payload_len = static_cast<uint32_t>(len);
  auto raw_hdr = encode_header(hdr);

  if (len == 0 || payload == nullptr) {
    return write_exact(raw_hdr.data(), raw_hdr.size());
  }

  // Single writev syscall avoids splitting header + small token payload into two TCP segments.
  iovec iov[2];
  iov[0].iov_base = raw_hdr.data();
  iov[0].iov_len = raw_hdr.size();
  iov[1].iov_base = const_cast<uint8_t*>(payload);
  iov[1].iov_len = len;

  size_t total = raw_hdr.size() + len;
  size_t sent = 0;
  while (sent < total) {
    iovec cur[2];
    int iovcnt = 0;
    if (sent < iov[0].iov_len) {
      cur[0].iov_base = static_cast<uint8_t*>(iov[0].iov_base) + sent;
      cur[0].iov_len = iov[0].iov_len - sent;
      cur[1] = iov[1];
      iovcnt = 2;
    } else {
      size_t p_off = sent - iov[0].iov_len;
      cur[0].iov_base = static_cast<uint8_t*>(iov[1].iov_base) + p_off;
      cur[0].iov_len = iov[1].iov_len - p_off;
      iovcnt = 1;
    }
    ssize_t n = ::writev(fd_, cur, iovcnt);
    if (n < 0) {
      if (errno == EINTR) continue;
      close();
      return false;
    }
    if (n == 0) {
      close();
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool TcpTransport::recv_frame(Frame& out) {
  if (fd_ < 0) return false;
  uint8_t raw_hdr[kFrameHeaderBytes];
  if (!read_exact(raw_hdr, kFrameHeaderBytes)) return false;
  if (!decode_header(raw_hdr, out.header)) {
    close();
    return false;
  }
  out.payload.resize(out.header.payload_len);
  if (out.header.payload_len > 0) {
    if (!read_exact(out.payload.data(), out.header.payload_len)) return false;
  }
  return true;
}

void TcpTransport::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

TcpListener::~TcpListener() { close(); }

bool TcpListener::bind_and_listen(const std::string& bind_host, uint16_t port, int backlog) {
  close();
  fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd_ < 0) return false;

  int one = 1;
  ::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
    close();
    return false;
  }
  if (::bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    close();
    return false;
  }
  if (::listen(fd_, backlog) < 0) {
    close();
    return false;
  }

  sockaddr_in actual{};
  socklen_t len = sizeof(actual);
  if (::getsockname(fd_, reinterpret_cast<sockaddr*>(&actual), &len) == 0) {
    bound_port_ = ntohs(actual.sin_port);
  } else {
    bound_port_ = port;
  }
  return true;
}

TcpTransport TcpListener::accept(TcpTuneOptions opts) const {
  if (fd_ < 0) return TcpTransport(-1, opts);
  sockaddr_in peer{};
  socklen_t len = sizeof(peer);
  int cfd = ::accept(fd_, reinterpret_cast<sockaddr*>(&peer), &len);
  return TcpTransport(cfd, opts);
}

void TcpListener::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  bound_port_ = 0;
}

}  // namespace bf
