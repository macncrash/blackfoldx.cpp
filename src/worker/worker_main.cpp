// Blackfold M0 Worker: speaks bf_transport binary framing over persistent TCP.
// Replaces HTTP/JSON on the worker hop. M1 swaps FixtureGenerator for the
// Blackwell SM120a/SM121a Qwen4-35B-A3B CUDA graph engine.

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "blackfold/qwen4_config.hpp"
#include "blackfold/transport.hpp"
#include "blackfold/wire.hpp"

namespace {

std::atomic<bool> g_stop{false};

void handle_signal(int) { g_stop.store(true, std::memory_order_relaxed); }

void serve_router_conn(bf::TcpTransport conn) {
  bf::Frame req;
  while (!g_stop.load(std::memory_order_relaxed) && conn.recv_frame(req)) {
    const auto op = req.header.opcode;
    if (op == bf::Opcode::Heartbeat) {
      // Reply with heartbeat payload: [u32 active_slots][u32 ewma_tps_x10]
      uint8_t hb[8]{};
      bf::write_u32_le(hb + 0, 0u);
      bf::write_u32_le(hb + 4, 2000u);  // 200.0 tok/s fixture placeholder
      bf::FrameHeader resp{};
      resp.opcode = bf::Opcode::Heartbeat;
      resp.flags = bf::wire_flags::kHeartbeat;
      resp.req_id = req.header.req_id;
      if (!conn.send_frame(resp, hb, sizeof(hb))) break;
      continue;
    }

    if (op == bf::Opcode::Cancel) {
      // In M2/M3 this sets the mapped pinned cancel_flag for the active CUDA Graph WHILE node.
      continue;
    }

    if (op != bf::Opcode::Req) {
      const char* msg = "unsupported opcode";
      bf::FrameHeader err{};
      err.opcode = bf::Opcode::Err;
      err.req_id = req.header.req_id;
      if (!conn.send_frame(err, reinterpret_cast<const uint8_t*>(msg), std::strlen(msg))) break;
      continue;
    }

    // M0 deterministic stream: emit token chunks with zero buffering.
    const bool is_text = (req.header.flags & bf::wire_flags::kText) != 0;
    const bool is_delta = (req.header.flags & bf::wire_flags::kDelta) != 0;

    if (is_text) {
      const std::string reply =
          "Blackfold M0 (Qwen4-35B-A3B target, " +
          std::to_string(bf::Qwen4_35B_A3B_Config::kNumLayers) + "L / " +
          std::to_string(bf::Qwen4_35B_A3B_Config::kNumExperts) + "E) " +
          (is_delta ? "[DELTA] " : "") + "received " + std::to_string(req.payload.size()) +
          " bytes.";
      uint32_t seq = 0;
      constexpr size_t kChunk = 12;
      for (size_t off = 0; off < reply.size(); off += kChunk) {
        size_t n = std::min(kChunk, reply.size() - off);
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.flags = bf::wire_flags::kText;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(reply.data() + off), n)) {
          return;
        }
      }
      bf::FrameHeader eos{};
      eos.opcode = bf::Opcode::Eos;
      eos.flags = bf::wire_flags::kEos;
      eos.req_id = req.header.req_id;
      eos.session_hash = req.header.session_hash;
      eos.seq = seq;
      if (!conn.send_frame(eos, nullptr, 0)) return;
    } else {
      // Binary u32 token-ID fast path (native benchmark harness).
      constexpr uint32_t kTokens = 16;
      for (uint32_t i = 0; i < kTokens; ++i) {
        uint8_t body[12]{};
        bf::write_u32_le(body + 0, 1000u + i);           // token_id
        bf::write_u64_le(body + 4, bf::steady_now_ns()); // t_token_ready_ns
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = i;
        if (!conn.send_frame(tok, body, sizeof(body))) return;
      }
      bf::FrameHeader eos{};
      eos.opcode = bf::Opcode::Eos;
      eos.flags = bf::wire_flags::kEos;
      eos.req_id = req.header.req_id;
      eos.session_hash = req.header.session_hash;
      eos.seq = kTokens;
      if (!conn.send_frame(eos, nullptr, 0)) return;
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  std::string bind_host = "127.0.0.1";
  uint16_t port = 9110;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bind" && i + 1 < argc) {
      bind_host = argv[++i];
    } else if (a == "--port" && i + 1 < argc) {
      port = static_cast<uint16_t>(std::atoi(argv[++i]));
    } else if (a == "-h" || a == "--help") {
      std::cerr << "usage: blackfold-worker [--bind 127.0.0.1] [--port 9110]\n";
      return 0;
    }
  }

  bf::TcpListener listener;
  if (!listener.bind_and_listen(bind_host, port)) {
    std::cerr << "blackfold-worker: failed to bind " << bind_host << ":" << port << "\n";
    return 1;
  }
  std::cerr << "blackfold-worker M0 listening on " << bind_host << ":" << listener.bound_port()
            << " (bf_transport v" << static_cast<int>(bf::kWireVersion) << ")\n";

  while (!g_stop.load(std::memory_order_relaxed)) {
    bf::TcpTransport conn = listener.accept();
    if (!conn.is_open()) continue;
    std::thread(serve_router_conn, std::move(conn)).detach();
  }
  return 0;
}
