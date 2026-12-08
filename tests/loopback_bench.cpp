// M0 loopback microsecond probe for bf_transport (persistent binary TCP).
// Measures RTT for REQ -> 16 binary u32 TOKEN frames + EOS on localhost.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "blackfold/transport.hpp"
#include "blackfold/wire.hpp"

#define BF_REQUIRE(cond)                                                        \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "REQUIRE FAILED at %s:%d: %s\n", __FILE__, __LINE__, \
                   #cond);                                                      \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

int main(int argc, char** argv) {
  int iters = 500;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--iters" && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
    }
  }

  bf::TcpListener listener;
  BF_REQUIRE(listener.bind_and_listen("127.0.0.1", 0));
  uint16_t port = listener.bound_port();

  std::thread server([&]() {
    bf::TcpTransport conn = listener.accept();
    BF_REQUIRE(conn.is_open());
    bf::Frame req;
    while (conn.recv_frame(req)) {
      if (req.header.opcode == bf::Opcode::Cancel) break;
      constexpr uint32_t kTokens = 16;
      for (uint32_t t = 0; t < kTokens; ++t) {
        uint8_t body[12]{};
        bf::write_u32_le(body + 0, 42u + t);
        bf::write_u64_le(body + 4, bf::steady_now_ns());
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.req_id = req.header.req_id;
        tok.seq = t;
        if (!conn.send_frame(tok, body, sizeof(body))) return;
      }
      bf::FrameHeader eos{};
      eos.opcode = bf::Opcode::Eos;
      eos.flags = bf::wire_flags::kEos;
      eos.req_id = req.header.req_id;
      eos.seq = kTokens;
      if (!conn.send_frame(eos, nullptr, 0)) return;
    }
  });

  bf::TcpTransport client = bf::TcpTransport::connect("127.0.0.1", port);
  BF_REQUIRE(client.is_open());

  std::vector<double> first_tok_us;
  std::vector<double> per_tok_us;
  first_tok_us.reserve(static_cast<size_t>(iters));
  per_tok_us.reserve(static_cast<size_t>(iters) * 16);

  uint8_t prompt_ids[64]{};  // 16 u32 token IDs
  bf::Frame frame;

  for (int i = 0; i < iters; ++i) {
    bf::FrameHeader req{};
    req.opcode = bf::Opcode::Req;
    req.req_id = static_cast<uint64_t>(i + 1);
    req.session_hash = bf::session_hash_fnv1a("bench-session");

    uint64_t t0 = bf::steady_now_ns();
    BF_REQUIRE(client.send_frame(req, prompt_ids, sizeof(prompt_ids)));

    uint32_t seen = 0;
    while (client.recv_frame(frame)) {
      uint64_t t_now = bf::steady_now_ns();
      if (frame.header.opcode == bf::Opcode::Token) {
        if (seen == 0) {
          first_tok_us.push_back(static_cast<double>(t_now - t0) / 1000.0);
        }
        uint64_t t_ready = bf::read_u64_le(frame.payload.data() + 4);
        per_tok_us.push_back(static_cast<double>(t_now - t_ready) / 1000.0);
        ++seen;
      } else if (frame.header.opcode == bf::Opcode::Eos) {
        break;
      }
    }
    BF_REQUIRE(seen == 16);
  }

  bf::FrameHeader stop{};
  stop.opcode = bf::Opcode::Cancel;
  client.send_frame(stop, nullptr, 0);
  client.close();
  server.join();

  std::sort(first_tok_us.begin(), first_tok_us.end());
  std::sort(per_tok_us.begin(), per_tok_us.end());
  auto pct = [](const std::vector<double>& v, double p) {
    size_t idx = static_cast<size_t>(p * static_cast<double>(v.size() - 1));
    return v[idx];
  };

  std::printf(
      "loopback_bench (%d rounds x 16 tok): first-token p50=%.1f us p99=%.1f us | "
      "worker->router token hop p50=%.1f us p99=%.1f us\n",
      iters, pct(first_tok_us, 0.50), pct(first_tok_us, 0.99),
      pct(per_tok_us, 0.50), pct(per_tok_us, 0.99));
  return 0;
}
