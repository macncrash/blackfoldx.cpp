// Transport robustness test: a peer that dribbles a frame one byte at a time,
// and a peer that sends a malformed header, must both be handled without
// hangs, crashes, or silent acceptance.
//
// This is the class of bug that bites in production: a slow or hostile peer
// on the binary bus. Run under ASan/UBSan.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "blackfold/transport.hpp"
#include "blackfold/wire.hpp"

namespace {

int failures = 0;

void check(bool cond, const char* what) {
  if (cond) return;
  ++failures;
  std::fprintf(stderr, "FAIL: %s\n", what);
}

// Bind a listener on an ephemeral port and return its port.
uint16_t bind_ephemeral(bf::TcpListener& listener) {
  check(listener.bind_and_listen("127.0.0.1", 0), "bind_and_listen");
  return listener.bound_port();
}

// Test 1: byte-at-a-time delivery. The receiver must reassemble the frame
// exactly, proving read_exact loops correctly across partial reads.
void test_dribble() {
  bf::TcpListener listener;
  const uint16_t port = bind_ephemeral(listener);
  check(port != 0, "ephemeral port assigned");

  const std::vector<uint8_t> payload = {0xde, 0xad, 0xbe, 0xef, 0x00, 0x01, 0x02, 0x03};

  std::thread server([&] {
    bf::TcpTransport conn = listener.accept();
    check(conn.is_open(), "server accept");
    bf::FrameHeader h{};
    h.opcode = bf::Opcode::Token;
    h.req_id = 7;
    auto raw = bf::encode_header(h);
    raw[28] = static_cast<uint8_t>(payload.size());  // payload_len low byte
    // Dribble header + payload one byte at a time.
    for (uint8_t b : raw) {
      ::send(conn.fd(), &b, 1, MSG_NOSIGNAL);
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    for (uint8_t b : payload) {
      ::send(conn.fd(), &b, 1, MSG_NOSIGNAL);
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });

  bf::TcpTransport client = bf::TcpTransport::connect("127.0.0.1", port);
  check(client.is_open(), "client connect");
  bf::Frame frame;
  check(client.recv_frame(frame), "recv_frame after dribble");
  check(frame.header.opcode == bf::Opcode::Token, "opcode preserved");
  check(frame.header.req_id == 7, "req_id preserved");
  check(frame.payload == payload, "payload reassembled exactly");

  server.join();
}

// Test 2: malformed header. recv_frame must return false and close, not
// return garbage or hang.
void test_malformed_header() {
  bf::TcpListener listener;
  const uint16_t port = bind_ephemeral(listener);

  std::thread server([&] {
    bf::TcpTransport conn = listener.accept();
    std::vector<uint8_t> junk(bf::kFrameHeaderBytes, 0xAA);
    ::send(conn.fd(), junk.data(), junk.size(), MSG_NOSIGNAL);
  });

  bf::TcpTransport client = bf::TcpTransport::connect("127.0.0.1", port);
  check(client.is_open(), "client connect (malformed)");
  bf::Frame frame;
  check(!client.recv_frame(frame), "malformed header rejected");
  check(!client.is_open(), "socket closed after malformed header");

  server.join();
}

// Test 3: oversized payload_len must be rejected before allocation.
// payload_len is bytes 28..31; set it just above the 16 MiB cap.
void test_oversized_payload() {
  bf::TcpListener listener;
  const uint16_t port = bind_ephemeral(listener);

  std::thread server([&] {
    bf::TcpTransport conn = listener.accept();
    bf::FrameHeader h{};
    h.opcode = bf::Opcode::Token;
    auto raw = bf::encode_header(h);
    const uint32_t too_big = bf::kMaxFramePayloadBytes + 1;
    raw[28] = static_cast<uint8_t>(too_big & 0xFF);
    raw[29] = static_cast<uint8_t>((too_big >> 8) & 0xFF);
    raw[30] = static_cast<uint8_t>((too_big >> 16) & 0xFF);
    raw[31] = static_cast<uint8_t>((too_big >> 24) & 0xFF);
    ::send(conn.fd(), raw.data(), raw.size(), MSG_NOSIGNAL);
  });

  bf::TcpTransport client = bf::TcpTransport::connect("127.0.0.1", port);
  bf::Frame frame;
  check(!client.recv_frame(frame), "oversized payload rejected");
  check(!client.is_open(), "socket closed after oversized payload");

  server.join();
}

// Test 4: peer closes mid-frame. Must return false, not hang.
void test_peer_close_midframe() {
  bf::TcpListener listener;
  const uint16_t port = bind_ephemeral(listener);

  std::thread server([&] {
    bf::TcpTransport conn = listener.accept();
    bf::FrameHeader h{};
    h.opcode = bf::Opcode::Token;
    auto raw = bf::encode_header(h);
    raw[28] = 100;  // claims 100 payload bytes
    ::send(conn.fd(), raw.data(), raw.size(), MSG_NOSIGNAL);
    ::shutdown(conn.fd(), SHUT_WR);
  });

  bf::TcpTransport client = bf::TcpTransport::connect("127.0.0.1", port);
  bf::Frame frame;
  check(!client.recv_frame(frame), "mid-frame close detected");
  check(!client.is_open(), "socket closed after mid-frame close");

  server.join();
}

}  // namespace

int main() {
  test_dribble();
  test_malformed_header();
  test_oversized_payload();
  test_peer_close_midframe();

  if (failures) {
    std::fprintf(stderr, "%d transport failures\n", failures);
    return 1;
  }
  std::printf("transport_robustness_test: ok\n");
  return 0;
}
