// Blackfold worker: bf_transport over persistent TCP.
// Without --model (or without a CUDA build) this is the M0 fixture stream.
// With BLACKFOLD_HAS_CUDA and --model DIR, Qwen4Engine is loaded once and
// every generated token is flushed immediately as an Opcode::Token frame.

#include <atomic>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef BLACKFOLD_HAS_ENGINE
#include <poll.h>
#include <sys/socket.h>
#endif
#include <signal.h>
#include <sys/resource.h>

#include "blackfold/mem_planner.hpp"
#include "blackfold/pcore_pin.hpp"
#include "blackfold/qwen4_config.hpp"
#include "blackfold/transport.hpp"
#include "blackfold/wire.hpp"

#ifdef BLACKFOLD_HAS_ENGINE
#include <memory>
#include <mutex>

#include "blackfold/qwen4_engine.hpp"
#include "blackfold/session_pool.hpp"
#include "blackfold/tokenizer.hpp"
#ifdef BLACKFOLD_HAS_CUDA
#include "blackfold/dsv41_engine.hpp"
#include "blackfold/dsv41_rdma.hpp"
#include "blackfold/glm5_engine.hpp"
#include "blackfold/inkling2_engine.hpp"
#endif
#endif

namespace {

std::atomic<bool> g_stop{false};
std::atomic<uint32_t> g_active_slots{0};
std::atomic<uint32_t> g_ewma_tps_x10{2000};  // 200.0 tok/s until a real decode lands

struct WorkerOptions {
  std::string arch = "qwen4";  // qwen4 | dsv41
  std::string bind_host = "127.0.0.1";
  uint16_t port = 9110;
  std::string model_dir;
  std::string drafter_dir;
  int draft_block = 0;
  int shortlist_size = 65536;
  std::string tap_mode = "hc_mix_next";
  int max_ctx = 8192;
  bool max_ctx_explicit = false;
  int prefill_chunk = 0;  // 0 = auto (8192 on RTX PRO 6000 / high-SM Blackwell, 2048 on GB10)
  int upload_threads = 0; // 0 = auto (up to 32 on discrete workstations, 8 on GB10)
  int top_k = 0;
  int moe_gpu_layers = -1;
  bool zero_copy_ple = false;
  bool enable_vision = true;
  bool thinking = false;
  bool w4a16_dense = false;
  bool w8a16_dense = true;
  bool adaptive_w = true;
  bool use_mxf4_prefill = true;
  int kv_quant_mode = -1;  // -1 = auto (glm5 defaults fp8), 0 = bf16, 1 = fp8, 2 = q4
  bool lm_head_2pass = false;
  bool lm_head_pca32 = false;
  bool dual_sam = true;
  int dual_sam_min_match = 6;
  int dual_sam_max_k = 64;
  bool prefix_cache = true;
  size_t prefix_cache_gb = 0;  // 0 = auto (up to 25% of host RAM / 64 GiB on discrete GPUs)
  std::string snap_dir;
  int snap_min_tokens = 1024;
  std::string lora_dir;
  std::string steering_path;
  int max_slots = 0;  // 0 = auto (4 for single-rank inkling2, 1 for qwen4 unless set)
  int max_queued = 1024;
  int device_id = 0;
  // Multi-node TP/EP options (dsv41 defaults world=2, inkling2 defaults world=1)
  uint32_t tp_rank = 0;
  uint32_t tp_world = 0;
  std::string tp_master = "127.0.0.1";
  uint16_t tp_port = 29620;
  std::string cache_dir;
  std::string kit_dir;
  std::string engram_dir;
  std::string token_map_path;
  std::string rdma_devices;
  size_t pool_cap = 32768;
  bool use_dspark = true;
  bool use_graphs = true;
  bool use_side = true;
  bool use_nccl = false;
  bool q8_attn = false;
  bool q8_unembed = false;
  bool adaptive_draft = true;
  bool use_vision = true;
  std::string spec_mode = "auto";  // auto | dspark | dflash | copy | none
  bool plan_mem = false;
  bool strict_mem = false;
};

void handle_signal(int) {
  g_stop.store(true, std::memory_order_release);
#ifdef BLACKFOLD_HAS_CUDA
  bf::dsv41::request_tp_stop();
#endif
}

#ifdef BLACKFOLD_HAS_CUDA
bool is_fatal_tp_peer_error(const std::string& err) {
  return err.find("link send failed") != std::string::npos ||
         err.find("link recv failed") != std::string::npos ||
         err.find("link peer closed") != std::string::npos ||
         err.find("mesh send failed") != std::string::npos ||
         err.find("mesh recv failed") != std::string::npos ||
         err.find("mesh peer closed") != std::string::npos ||
         err.find("RDMA ring failed") != std::string::npos ||
         err.find("RDMA WC error") != std::string::npos ||
         err.find("RDMA timeout") != std::string::npos;
}
#endif

void install_signals() {
  struct sigaction sa {};
  sa.sa_handler = handle_signal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;  // no SA_RESTART: accept wakes so SIGTERM can exit
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  std::signal(SIGPIPE, SIG_IGN);
}

void raise_nofile() {
  rlimit rl{};
  if (::getrlimit(RLIMIT_NOFILE, &rl) != 0) return;
  rlim_t want = 65536;
  if (rl.rlim_max != RLIM_INFINITY && want > rl.rlim_max) want = rl.rlim_max;
  if (rl.rlim_cur >= want) return;
  rl.rlim_cur = want;
  (void)::setrlimit(RLIMIT_NOFILE, &rl);
}

bool send_err(bf::TcpTransport& conn, const bf::Frame& req, const std::string& msg) {
  bf::FrameHeader err{};
  err.opcode = bf::Opcode::Err;
  err.req_id = req.header.req_id;
  err.session_hash = req.header.session_hash;
  return conn.send_frame(err, reinterpret_cast<const uint8_t*>(msg.data()), msg.size());
}

struct PayloadSlice {
  const uint8_t* data = nullptr;
  size_t size = 0;
  bf::SamplingWireHeader sampling{};
  bool has_sampling = false;
  bf::SteeringWireHeader steering{};
  bool has_steering = false;
};

bool strip_sampling_prefix(const bf::Frame& req, PayloadSlice& out) {
  out.data = req.payload.data();
  out.size = req.payload.size();
  out.sampling = bf::SamplingWireHeader{};
  out.has_sampling = false;
  out.steering = bf::SteeringWireHeader{};
  out.has_steering = false;
  if ((req.header.flags & bf::wire_flags::kSampling) != 0) {
    if (!bf::decode_sampling_header(out.data, out.size, out.sampling)) {
      return false;
    }
    out.data += bf::kSamplingHeaderBytes;
    out.size -= bf::kSamplingHeaderBytes;
    out.has_sampling = true;
  }
  if ((req.header.flags & bf::wire_flags::kSteering) != 0) {
    if (!bf::decode_steering_header(out.data, out.size, out.steering)) {
      return false;
    }
    out.data += bf::kSteeringHeaderBytes;
    out.size -= bf::kSteeringHeaderBytes;
    out.has_steering = true;
  }
  return true;
}

bool serve_fixture(bf::TcpTransport& conn, const bf::Frame& req) {
  const bool is_text = (req.header.flags & bf::wire_flags::kText) != 0;
  const bool is_delta = (req.header.flags & bf::wire_flags::kDelta) != 0;
  const bool ignore_eos = (req.header.flags & bf::wire_flags::kIgnoreEos) != 0;
  const bool want_prompt_logprobs = (req.header.flags & bf::wire_flags::kPromptLogprobs) != 0;
  PayloadSlice slice;
  if (!strip_sampling_prefix(req, slice)) {
    send_err(conn, req, "truncated sampling header");
    return conn.is_open();
  }

  if (want_prompt_logprobs) {
    uint32_t n_tok = 0;
    if (is_text) {
      n_tok = std::max<uint32_t>(2u, static_cast<uint32_t>((slice.size + 3u) / 4u));
    } else {
      if (slice.size % 4u != 0u) {
        send_err(conn, req, "token payload is not a multiple of 4");
        return conn.is_open();
      }
      n_tok = static_cast<uint32_t>(slice.size / 4u);
      if (n_tok == 0u) {
        send_err(conn, req, "empty prompt");
        return conn.is_open();
      }
    }
    std::vector<uint8_t> lp_bytes(static_cast<size_t>(n_tok) * 4u);
    bf::write_f32_le(lp_bytes.data(), std::numeric_limits<float>::quiet_NaN());
    for (uint32_t i = 1u; i < n_tok; ++i) {
      const float lp = -1.25f - 0.01f * static_cast<float>(i % 10u);
      bf::write_f32_le(lp_bytes.data() + static_cast<size_t>(i) * 4u, lp);
    }
    bf::FrameHeader tok{};
    tok.opcode = bf::Opcode::Token;
    tok.flags = bf::wire_flags::kPromptLogprobs;
    tok.req_id = req.header.req_id;
    tok.session_hash = req.header.session_hash;
    tok.seq = 0u;
    if (!conn.send_frame(tok, lp_bytes.data(), lp_bytes.size())) return false;
    bf::FrameHeader eos{};
    eos.opcode = bf::Opcode::Eos;
    eos.flags = bf::wire_flags::kEos;
    eos.req_id = req.header.req_id;
    eos.session_hash = req.header.session_hash;
    eos.seq = 0u;
    const auto eos_raw = bf::encode_eos_stats(bf::EosStatsWirePayload{n_tok, 0u, 0u});
    return conn.send_frame(eos, eos_raw.data(), eos_raw.size());
  }

  if (is_text) {
    const std::string reply =
        "Blackfold M0 (Qwen4-35B-A3B target, " +
        std::to_string(bf::Qwen4_35B_A3B_Config::kNumLayers) + "L / " +
        std::to_string(bf::Qwen4_35B_A3B_Config::kNumExperts) + "E) " +
        (is_delta ? "[DELTA] " : "") + "received " + std::to_string(slice.size) +
        " bytes.";
    uint32_t seq = 0;
    constexpr size_t kChunk = 12;
    const uint32_t max_tok = req.header.seq;
    for (size_t off = 0; off < reply.size(); off += kChunk) {
      const size_t n = std::min(kChunk, reply.size() - off);
      bf::FrameHeader tok{};
      tok.opcode = bf::Opcode::Token;
      tok.flags = bf::wire_flags::kText;
      tok.req_id = req.header.req_id;
      tok.session_hash = req.header.session_hash;
      tok.seq = seq++;
      if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(reply.data() + off), n)) {
        return false;
      }
      if (ignore_eos && max_tok > 0u && seq >= max_tok) break;
    }
    if (ignore_eos && max_tok > 0u && max_tok <= 4096u) {
      while (seq < max_tok) {
        static constexpr char kPad[] = " .";
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.flags = bf::wire_flags::kText;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(kPad), sizeof(kPad) - 1)) {
          return false;
        }
      }
    }
    bf::FrameHeader eos{};
    eos.opcode = bf::Opcode::Eos;
    eos.flags = bf::wire_flags::kEos;
    eos.req_id = req.header.req_id;
    eos.session_hash = req.header.session_hash;
    eos.seq = seq;
    const auto eos_raw = bf::encode_eos_stats(
        bf::EosStatsWirePayload{static_cast<uint32_t>(slice.size / 4u), 0u, seq});
    return conn.send_frame(eos, eos_raw.data(), eos_raw.size());
  }

  if (slice.size % 4u != 0u) {
    send_err(conn, req, "token payload is not a multiple of 4");
    return conn.is_open();
  }
  const uint32_t prompt_toks = static_cast<uint32_t>(slice.size / 4u);
  if (prompt_toks == 0u) {
    send_err(conn, req, "empty prompt");
    return conn.is_open();
  }
  const uint32_t n_tokens =
      (req.header.seq > 0u && req.header.seq <= 4096u)
          ? (ignore_eos ? req.header.seq : std::min<uint32_t>(req.header.seq, 16u))
          : 16u;
  for (uint32_t i = 0; i < n_tokens; ++i) {
    uint8_t body[12]{};
    bf::write_u32_le(body + 0, 1000u + i);
    bf::write_u64_le(body + 4, bf::steady_now_ns());
    bf::FrameHeader tok{};
    tok.opcode = bf::Opcode::Token;
    tok.req_id = req.header.req_id;
    tok.session_hash = req.header.session_hash;
    tok.seq = i;
    if (!conn.send_frame(tok, body, sizeof(body))) return false;
  }
  bf::FrameHeader eos{};
  eos.opcode = bf::Opcode::Eos;
  eos.flags = bf::wire_flags::kEos;
  eos.req_id = req.header.req_id;
  eos.session_hash = req.header.session_hash;
  eos.seq = n_tokens;
  const auto eos_raw =
      bf::encode_eos_stats(bf::EosStatsWirePayload{prompt_toks, 0u, n_tokens});
  return conn.send_frame(eos, eos_raw.data(), eos_raw.size());
}

#ifdef BLACKFOLD_HAS_ENGINE

std::atomic<bool> g_ewma_seeded{false};

void note_ewma_tps(double tps) {
  if (!(tps >= 0.0) || tps > 1.0e9) return;
  const auto sample = static_cast<uint32_t>(tps * 10.0 + 0.5);
  const uint32_t prev = g_ewma_tps_x10.load(std::memory_order_relaxed);
  const bool seeded = g_ewma_seeded.load(std::memory_order_relaxed);
  const uint32_t next = seeded ? (sample * 2u + prev * 8u) / 10u : sample;
  g_ewma_tps_x10.store(next, std::memory_order_relaxed);
  g_ewma_seeded.store(true, std::memory_order_relaxed);
}

struct SlotGuard {
  explicit SlotGuard(std::atomic<uint32_t>& n) : n_(n) {
    n_.fetch_add(1, std::memory_order_relaxed);
  }
  ~SlotGuard() { n_.fetch_sub(1, std::memory_order_relaxed); }
  SlotGuard(const SlotGuard&) = delete;
  SlotGuard& operator=(const SlotGuard&) = delete;
  std::atomic<uint32_t>& n_;
};

bool consume_cancel(bf::TcpTransport& conn) {
  if (!conn.is_open()) return true;
  pollfd pfd{};
  pfd.fd = conn.fd();
  pfd.events = POLLIN;
  const int prc = ::poll(&pfd, 1, 0);
  if (prc <= 0) return false;
  if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) return true;
  uint8_t hdr[bf::kFrameHeaderBytes];
  const ssize_t n = ::recv(conn.fd(), hdr, sizeof(hdr), MSG_PEEK | MSG_DONTWAIT);
  if (n == 0) return true;  // Peer closed / EOF: cancel abandoned request immediately.
  if (n < 0) {
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return false;
    return true;
  }
  if (n < static_cast<ssize_t>(sizeof(hdr))) return false;
  bf::FrameHeader h{};
  if (!bf::decode_header(hdr, h)) return false;
  if (h.opcode != bf::Opcode::Cancel || h.payload_len != 0) return false;
  uint8_t discard[bf::kFrameHeaderBytes];
  const ssize_t got = ::recv(conn.fd(), discard, sizeof(discard), MSG_DONTWAIT);
  return got <= 0 || got == static_cast<ssize_t>(sizeof(discard));
}

bool acquire_gpu_lock_with_ticks(std::unique_lock<std::mutex>& lock,
                                 bf::TcpTransport& conn,
                                 const bf::Frame& req,
                                 bool& dropped) {
  auto last_tick = std::chrono::steady_clock::now();
  uint32_t tick_seq = 0;
  while (!lock.try_lock()) {
    if (g_stop.load(std::memory_order_acquire) || consume_cancel(conn)) {
      dropped = true;
      return false;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - last_tick >= std::chrono::seconds(2)) {
      bf::FrameHeader tick{};
      tick.opcode = bf::Opcode::Tick;
      tick.req_id = req.header.req_id;
      tick.session_hash = req.header.session_hash;
      tick.seq = tick_seq++;
      if (!conn.send_frame(tick, nullptr, 0)) {
        dropped = true;
        return false;
      }
      last_tick = now;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  return true;
}

int clamp_max_tokens(uint32_t raw) {
  if (raw == 0) return 4096;
  if (raw > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
    return std::numeric_limits<int>::max();
  }
  return static_cast<int>(raw);
}

struct GpuRuntime {
  bf::BpeTokenizer tok;
  bf::Qwen4Engine engine;
  std::unique_ptr<bf::IBatchedModelBackend> custom_backend;
  std::unique_ptr<bf::SessionPool> session_pool;
#ifdef BLACKFOLD_HAS_CUDA
  bf::dsv41::DeepSeekV41Engine dsv41_engine;
  bf::inkling2::Inkling2Engine inkling2_engine;
  bf::glm5::Glm5Engine glm5_engine;
#endif
  std::mutex mu;
  uint32_t eos_token_id = 248044u;
  bool cli_thinking = false;
  bool is_dsv41 = false;
  bool is_inkling2 = false;
  bool is_glm5 = false;
  bool ready = false;
};

#ifdef BLACKFOLD_HAS_CUDA
class Inkling2BatchedBackend final : public bf::IBatchedModelBackend {
 public:
  explicit Inkling2BatchedBackend(bf::inkling2::Inkling2Engine& eng) : eng_(eng) {}

  int max_slots() const noexcept override { return eng_.max_batch_slots(); }
  bool supports_chunked_prefill() const noexcept override { return true; }
  int max_ctx() const noexcept override { return static_cast<int>(eng_.slot_max_ctx()); }

  bool prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                    const bf::SamplingParams& sampling, uint32_t& first_token,
                    std::string& err) override {
    int offset = 0;
    if (!begin_prefill_slot(slot_id, prompt_tokens, offset, err)) return false;
    bool done = false;
    while (!done) {
      if (!step_prefill_slot(slot_id, prompt_tokens, sampling, offset, done, first_token, err)) {
        return false;
      }
    }
    return true;
  }

  bool begin_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                          int& start_offset, std::string& err) override {
    std::vector<int32_t> p32(prompt_tokens.size());
    for (size_t i = 0; i < prompt_tokens.size(); ++i) p32[i] = static_cast<int32_t>(prompt_tokens[i]);
    return eng_.begin_prefill_slot(slot_id, p32, start_offset, err);
  }

  bool step_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                         const bf::SamplingParams& sampling, int& offset, bool& done,
                         uint32_t& first_token, std::string& err) override {
    std::vector<int32_t> p32(prompt_tokens.size());
    for (size_t i = 0; i < prompt_tokens.size(); ++i) p32[i] = static_cast<int32_t>(prompt_tokens[i]);
    bf::inkling2::Inkling2GenerateParams gp;
    gp.temperature = sampling.temperature;
    gp.top_p = sampling.top_p;
    gp.top_k = sampling.top_k;
    gp.seed = sampling.seed != 0 ? sampling.seed : 42ull;
    int32_t tok32 = 0;
    if (!eng_.step_prefill_slot(slot_id, p32, gp, offset, done, tok32, err)) return false;
    first_token = static_cast<uint32_t>(tok32);
    return true;
  }

  bool decode_batch(const std::vector<int>& slot_ids,
                    const std::vector<uint32_t>& input_tokens,
                    const std::vector<bf::SamplingParams>& samplings,
                    std::vector<uint32_t>& out_tokens,
                    std::string& err) override {
    std::vector<int32_t> in32(input_tokens.size());
    std::vector<bf::inkling2::Inkling2GenerateParams> gps(samplings.size());
    for (size_t i = 0; i < input_tokens.size(); ++i) {
      in32[i] = static_cast<int32_t>(input_tokens[i]);
      gps[i].temperature = samplings[i].temperature;
      gps[i].top_p = samplings[i].top_p;
      gps[i].top_k = samplings[i].top_k;
      gps[i].seed = samplings[i].seed != 0 ? samplings[i].seed : 42ull;
    }
    std::vector<int32_t> out32;
    if (!eng_.decode_batch_slots(slot_ids, in32, gps, out32, err)) return false;
    out_tokens.resize(out32.size());
    for (size_t i = 0; i < out32.size(); ++i) out_tokens[i] = static_cast<uint32_t>(out32[i]);
    return true;
  }

  bool supports_single_slot_spec() const noexcept override {
    return eng_.supports_single_slot_spec();
  }

  bool decode_single_slot_spec(int slot_id, uint32_t input_token,
                               const bf::SamplingParams& sampling, int max_steps,
                               uint32_t eos_token_id, uint32_t im_end_token_id,
                               std::vector<uint32_t>& out_tokens,
                               std::string& err) override {
    bf::inkling2::Inkling2GenerateParams gp;
    gp.temperature = sampling.temperature;
    gp.top_p = sampling.top_p;
    gp.top_k = sampling.top_k;
    gp.seed = sampling.seed != 0 ? sampling.seed : 42ull;
    std::vector<int32_t> out32;
    if (!eng_.decode_single_slot_spec(slot_id, static_cast<int32_t>(input_token), gp, max_steps,
                                      static_cast<int32_t>(eos_token_id),
                                      static_cast<int32_t>(im_end_token_id), out32, err)) {
      return false;
    }
    out_tokens.resize(out32.size());
    for (size_t i = 0; i < out32.size(); ++i) out_tokens[i] = static_cast<uint32_t>(out32[i]);
    return true;
  }

  void release_slot(int slot_id) override { eng_.release_slot(slot_id); }

 private:
  bf::inkling2::Inkling2Engine& eng_;
};

class Dsv41BatchedBackend final : public bf::IBatchedModelBackend {
 public:
  explicit Dsv41BatchedBackend(bf::dsv41::DeepSeekV41Engine& eng) : eng_(eng) {}

  int max_slots() const noexcept override { return eng_.max_batch_slots(); }
  bool supports_chunked_prefill() const noexcept override { return true; }
  bool supports_batched_short_prefill() const noexcept override {
    return eng_.supports_batched_short_prefill();
  }
  int max_ctx() const noexcept override { return static_cast<int>(eng_.slot_max_ctx()); }

  bool prefill_short_batch(const std::vector<int>& slot_ids,
                           const std::vector<const std::vector<uint32_t>*>& prompts,
                           const std::vector<bf::SamplingParams>& samplings,
                           std::vector<uint32_t>& first_tokens,
                           std::string& err) override {
    const size_t B = slot_ids.size();
    std::vector<std::vector<int32_t>> p32(B);
    std::vector<bf::dsv41::Dsv41GenerateParams> gps(B);
    const int32_t eos = static_cast<int32_t>(eng_.config().eos);
    for (size_t i = 0; i < B; ++i) {
      const auto& src = *prompts[i];
      p32[i].resize(src.size());
      for (size_t j = 0; j < src.size(); ++j) p32[i][j] = static_cast<int32_t>(src[j]);
      gps[i].temperature = samplings[i].temperature;
      gps[i].top_p = samplings[i].top_p;
      gps[i].top_k = samplings[i].top_k;
      gps[i].seed = samplings[i].seed != 0 ? samplings[i].seed : 42ull;
      gps[i].stop_token_ids = {eos};
    }
    std::vector<int32_t> out32;
    if (!eng_.prefill_short_batch(slot_ids, p32, gps, out32, err)) return false;
    first_tokens.resize(out32.size());
    for (size_t i = 0; i < out32.size(); ++i) first_tokens[i] = static_cast<uint32_t>(out32[i]);
    return true;
  }

  bool prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                    const bf::SamplingParams& sampling, uint32_t& first_token,
                    std::string& err) override {
    int offset = 0;
    if (!begin_prefill_slot(slot_id, prompt_tokens, offset, err)) return false;
    bool done = false;
    while (!done) {
      if (!step_prefill_slot(slot_id, prompt_tokens, sampling, offset, done, first_token, err)) {
        return false;
      }
    }
    return true;
  }

  bool begin_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                          int& start_offset, std::string& err) override {
    std::vector<int32_t> p32(prompt_tokens.size());
    for (size_t i = 0; i < prompt_tokens.size(); ++i) p32[i] = static_cast<int32_t>(prompt_tokens[i]);
    return eng_.begin_prefill_slot(slot_id, p32, start_offset, err);
  }

  bool step_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                         const bf::SamplingParams& sampling, int& offset, bool& done,
                         uint32_t& first_token, std::string& err) override {
    std::vector<int32_t> p32(prompt_tokens.size());
    for (size_t i = 0; i < prompt_tokens.size(); ++i) p32[i] = static_cast<int32_t>(prompt_tokens[i]);
    bf::dsv41::Dsv41GenerateParams gp;
    gp.temperature = sampling.temperature;
    gp.top_p = sampling.top_p;
    gp.top_k = sampling.top_k;
    gp.seed = sampling.seed != 0 ? sampling.seed : 42ull;
    gp.stop_token_ids = {static_cast<int32_t>(eng_.config().eos)};
    int32_t tok32 = 0;
    if (!eng_.step_prefill_slot(slot_id, p32, gp, offset, done, tok32, err)) return false;
    first_token = static_cast<uint32_t>(tok32);
    return true;
  }

  bool decode_batch(const std::vector<int>& slot_ids,
                    const std::vector<uint32_t>& input_tokens,
                    const std::vector<bf::SamplingParams>& samplings,
                    std::vector<uint32_t>& out_tokens,
                    std::string& err) override {
    std::vector<int32_t> in32(input_tokens.size());
    std::vector<bf::dsv41::Dsv41GenerateParams> gps(samplings.size());
    const int32_t eos = static_cast<int32_t>(eng_.config().eos);
    for (size_t i = 0; i < input_tokens.size(); ++i) {
      in32[i] = static_cast<int32_t>(input_tokens[i]);
      gps[i].temperature = samplings[i].temperature;
      gps[i].top_p = samplings[i].top_p;
      gps[i].top_k = samplings[i].top_k;
      gps[i].seed = samplings[i].seed != 0 ? samplings[i].seed : 42ull;
      gps[i].stop_token_ids = {eos};
    }
    std::vector<int32_t> out32;
    if (!eng_.decode_batch_slots(slot_ids, in32, gps, out32, err)) return false;
    out_tokens.resize(out32.size());
    for (size_t i = 0; i < out32.size(); ++i) out_tokens[i] = static_cast<uint32_t>(out32[i]);
    return true;
  }

  bool supports_single_slot_spec() const noexcept override {
    return eng_.supports_single_slot_spec();
  }

  bool supports_multi_slot_spec() const noexcept override {
    return eng_.supports_multi_slot_spec();
  }

  bool decode_single_slot_spec(int slot_id, uint32_t input_token,
                               const bf::SamplingParams& sampling, int max_steps,
                               uint32_t eos_token_id, uint32_t im_end_token_id,
                               std::vector<uint32_t>& out_tokens,
                               std::string& err) override {
    bf::dsv41::Dsv41GenerateParams gp;
    gp.temperature = sampling.temperature;
    gp.top_p = sampling.top_p;
    gp.top_k = sampling.top_k;
    gp.seed = sampling.seed != 0 ? sampling.seed : 42ull;
    if (eos_token_id == UINT32_MAX && im_end_token_id == UINT32_MAX) {
      gp.ignore_eos = true;
      gp.stop_token_ids.clear();
    } else {
      gp.ignore_eos = false;
      gp.stop_token_ids = {static_cast<int32_t>(eos_token_id)};
      if (im_end_token_id != eos_token_id) {
        gp.stop_token_ids.push_back(static_cast<int32_t>(im_end_token_id));
      }
    }
    std::vector<int32_t> out32;
    if (!eng_.decode_single_slot_spec(slot_id, static_cast<int32_t>(input_token), gp, max_steps,
                                      out32, err)) {
      return false;
    }
    out_tokens.resize(out32.size());
    for (size_t i = 0; i < out32.size(); ++i) out_tokens[i] = static_cast<uint32_t>(out32[i]);
    return true;
  }

  bool decode_batch_spec(const std::vector<int>& slot_ids,
                         const std::vector<uint32_t>& input_tokens,
                         const std::vector<bf::SamplingParams>& samplings,
                         const std::vector<int>& max_steps,
                         const std::vector<bool>& ignore_eos,
                         uint32_t eos_token_id, uint32_t im_end_token_id,
                         std::vector<std::vector<uint32_t>>& out_tokens,
                         std::string& err) override {
    const size_t B = slot_ids.size();
    std::vector<int32_t> in32(B);
    std::vector<bf::dsv41::Dsv41GenerateParams> gps(B);
    for (size_t i = 0; i < B; ++i) {
      in32[i] = static_cast<int32_t>(input_tokens[i]);
      gps[i].temperature = samplings[i].temperature;
      gps[i].top_p = samplings[i].top_p;
      gps[i].top_k = samplings[i].top_k;
      gps[i].seed = samplings[i].seed != 0 ? samplings[i].seed : 42ull;
      const bool ign = (i < ignore_eos.size()) && ignore_eos[i];
      gps[i].ignore_eos = ign;
      if (!ign) {
        gps[i].stop_token_ids = {static_cast<int32_t>(eos_token_id)};
        if (im_end_token_id != eos_token_id) {
          gps[i].stop_token_ids.push_back(static_cast<int32_t>(im_end_token_id));
        }
      }
    }
    std::vector<std::vector<int32_t>> out32;
    if (!eng_.decode_batch_slots_spec(slot_ids, in32, gps, max_steps, out32, err)) {
      return false;
    }
    out_tokens.resize(out32.size());
    for (size_t i = 0; i < out32.size(); ++i) {
      out_tokens[i].resize(out32[i].size());
      for (size_t j = 0; j < out32[i].size(); ++j) {
        out_tokens[i][j] = static_cast<uint32_t>(out32[i][j]);
      }
    }
    return true;
  }

  void release_slot(int slot_id) override { eng_.release_slot(slot_id); }

 private:
  bf::dsv41::DeepSeekV41Engine& eng_;
};
#endif

GpuRuntime& gpu() {
  static GpuRuntime g;
  return g;
}

struct TextReq {
  std::string text;
  int max_tokens = 256;
  bool thinking = false;
  std::vector<std::vector<uint8_t>> images;
};

// Optional kText prefix:
//   'B','F','R','1' | u32le max_tokens | u16le flags | u16le reserved | text
//   'B','F','R','2' | u32le max_tokens | u16le flags | u16le num_images | u32le text_len | text | [u32le len | img]...
// max_tokens 0 keeps FrameHeader::seq (itself 0 means 256). kReasoning enables thinking.
TextReq decode_text_request(const bf::Frame& req, const uint8_t* p, size_t n,
                            bool cli_thinking) {
  TextReq out;
  out.thinking = cli_thinking || (req.header.flags & bf::wire_flags::kReasoning) != 0;
  uint32_t mt = req.header.seq;
  std::string_view body(reinterpret_cast<const char*>(p), n);
  if (n >= 16 && p[0] == 'B' && p[1] == 'F' && p[2] == 'R' && p[3] == '2') {
    const uint32_t pref = bf::read_u32_le(p + 4);
    const uint16_t fl = bf::read_u16_le(p + 8);
    const uint16_t nimg = bf::read_u16_le(p + 10);
    const uint32_t tlen = bf::read_u32_le(p + 12);
    if (pref > 0) mt = pref;
    if ((fl & bf::wire_flags::kReasoning) != 0) out.thinking = true;
    if (16u + static_cast<size_t>(tlen) <= n) {
      body = std::string_view(reinterpret_cast<const char*>(p + 16), tlen);
      size_t off = 16u + static_cast<size_t>(tlen);
      out.images.reserve(nimg);
      for (uint16_t i = 0; i < nimg && off + 4 <= n; ++i) {
        const uint32_t ilen = bf::read_u32_le(p + off);
        off += 4;
        if (off + ilen > n) break;
        out.images.emplace_back(p + off, p + off + ilen);
        off += ilen;
      }
    }
  } else if (n >= 12 && p[0] == 'B' && p[1] == 'F' && p[2] == 'R' && p[3] == '1') {
    const uint32_t pref = bf::read_u32_le(p + 4);
    const uint16_t fl = bf::read_u16_le(p + 8);
    if (pref > 0) mt = pref;
    if ((fl & bf::wire_flags::kReasoning) != 0) out.thinking = true;
    body = std::string_view(reinterpret_cast<const char*>(p + 12), n - 12);
  }
  out.max_tokens = clamp_max_tokens(mt);
  out.text.assign(body.data(), body.size());
  if (!out.thinking && out.text.find("<think>") == std::string::npos &&
      out.text.find("<|im_start|>assistant") != std::string::npos) {
    out.text.append("<think>\n\n</think>\n\n");
  }
  return out;
}

bool serve_engine(bf::TcpTransport& conn, const bf::Frame& req) {
  const bool is_text = (req.header.flags & bf::wire_flags::kText) != 0;
  PayloadSlice slice;
  if (!strip_sampling_prefix(req, slice)) {
    send_err(conn, req, "truncated sampling header");
    return conn.is_open();
  }
  bf::SamplingParams sp{};
  if (slice.has_sampling) {
    sp.temperature = slice.sampling.temperature;
    sp.top_p = slice.sampling.top_p;
    sp.top_k = slice.sampling.top_k;
    sp.presence_penalty = slice.sampling.presence_penalty;
    sp.seed = slice.sampling.seed;
  }
  if (slice.has_steering && slice.steering.scale != 0.0f) {
    if (gpu().engine.stats().steering_layers_loaded == 0) {
      send_err(conn, req, "steering requested but worker has no --steering vectors loaded");
      return conn.is_open();
    }
    if (slice.steering.profile_id != 0) {
      send_err(conn, req, "unsupported steering profile_id");
      return conn.is_open();
    }
    sp.steering_scale = slice.steering.scale;
  }
  const bool use_sampling = (sp.temperature > 0.0f || sp.steering_scale != 0.0f);

  std::vector<uint32_t> ids;
  TextReq text;
  int max_tokens = 256;
  bool is_multimodal = false;
  if (is_text) {
    text = decode_text_request(req, slice.data, slice.size, gpu().cli_thinking);
    max_tokens = text.max_tokens;
    if (!text.images.empty()) {
      is_multimodal = true;
    } else {
      ids = gpu().tok.encode(text.text, true);
    }
  } else {
    max_tokens = clamp_max_tokens(req.header.seq);
    if (slice.size % 4 != 0) {
      send_err(conn, req, "token payload is not a multiple of 4");
      return conn.is_open();
    }
    ids.resize(slice.size / 4);
    for (size_t i = 0; i < ids.size(); ++i) {
      ids[i] = bf::read_u32_le(slice.data + i * 4);
    }
  }
  if (!is_multimodal && ids.empty()) {
    send_err(conn, req, "empty prompt");
    return conn.is_open();
  }

  const bool ignore_eos = (req.header.flags & bf::wire_flags::kIgnoreEos) != 0;
  if (gpu().session_pool != nullptr && !is_multimodal) {
    SlotGuard slot(g_active_slots);
    const uint32_t prompt_tok_count = static_cast<uint32_t>(ids.size());
    bf::BatchedPrefillRequest breq{};
    breq.prompt_tokens = std::move(ids);
    breq.max_new_tokens = max_tokens;
    breq.sampling = sp;
    breq.eos_token_id = gpu().eos_token_id;
    breq.ignore_eos = ignore_eos;

    uint32_t seq = 0;
    uint32_t tick_seq = 0;
    bool dropped = false;
    bf::SessionCallbacks cb{};
    cb.on_token = [&](uint32_t tid) -> bool {
      if (g_stop.load(std::memory_order_acquire) || consume_cancel(conn)) {
        return false;
      }
      if (is_text) {
        if (!ignore_eos && gpu().tok.is_eos(tid)) return true;
        const std::string piece = gpu().tok.decode_token(tid);
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.flags = bf::wire_flags::kText;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(piece.data()),
                             piece.size())) {
          dropped = true;
          return false;
        }
      } else {
        uint8_t body[12]{};
        bf::write_u32_le(body + 0, tid);
        bf::write_u64_le(body + 4, bf::steady_now_ns());
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, body, sizeof(body))) {
          dropped = true;
          return false;
        }
      }
      return true;
    };
    cb.on_tick = [&]() -> bool {
      bf::FrameHeader tick{};
      tick.opcode = bf::Opcode::Tick;
      tick.req_id = req.header.req_id;
      tick.session_hash = req.header.session_hash;
      tick.seq = tick_seq++;
      if (!conn.send_frame(tick, nullptr, 0)) {
        dropped = true;
        return false;
      }
      return true;
    };
    cb.is_cancelled = [&]() -> bool {
      return g_stop.load(std::memory_order_acquire) || consume_cancel(conn);
    };

    const bf::SessionResult res = gpu().session_pool->run(breq, cb);
    if (res.ok && res.generated_tokens.size() > 1 && res.decode_ms > 0.0) {
      const double tps =
          (static_cast<double>(res.generated_tokens.size()) - 1.0) * 1000.0 / res.decode_ms;
      note_ewma_tps(tps);
    }

    if (dropped || !conn.is_open() || g_stop.load(std::memory_order_acquire)) {
      return false;
    }
    if (!res.ok && !res.cancelled) {
      send_err(conn, req, res.err.empty() ? "generation failed" : res.err);
      return conn.is_open();
    }
    bf::FrameHeader eos{};
    eos.opcode = bf::Opcode::Eos;
    eos.flags = bf::wire_flags::kEos;
    eos.req_id = req.header.req_id;
    eos.session_hash = req.header.session_hash;
    eos.seq = seq;
    const auto eos_raw = bf::encode_eos_stats(bf::EosStatsWirePayload{
        prompt_tok_count, static_cast<uint32_t>(std::max(0, res.cached_prefix_tokens)), seq});
    return conn.send_frame(eos, eos_raw.data(), eos_raw.size());
  }

  bool dropped = false;
  std::string err;
  std::vector<uint32_t> generated;
  bool gen_ok = false;

  uint32_t seq = 0;
  auto on_token = [&](uint32_t tid) {
    if (g_stop.load(std::memory_order_acquire) || consume_cancel(conn)) return false;
    if (is_text) {
      if (gpu().tok.is_eos(tid)) return true;
      const std::string piece = gpu().tok.decode_token(tid);
      bf::FrameHeader tok{};
      tok.opcode = bf::Opcode::Token;
      tok.flags = bf::wire_flags::kText;
      tok.req_id = req.header.req_id;
      tok.session_hash = req.header.session_hash;
      tok.seq = seq++;
      if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(piece.data()),
                           piece.size())) {
        dropped = true;
        return false;
      }
    } else {
      uint8_t body[12]{};
      bf::write_u32_le(body + 0, tid);
      bf::write_u64_le(body + 4, bf::steady_now_ns());
      bf::FrameHeader tok{};
      tok.opcode = bf::Opcode::Token;
      tok.req_id = req.header.req_id;
      tok.session_hash = req.header.session_hash;
      tok.seq = seq++;
      if (!conn.send_frame(tok, body, sizeof(body))) {
        dropped = true;
        return false;
      }
    }
    return true;
  };

  auto run_multimodal_on_engine = [&]() {
    if (!gpu().engine.has_vision()) {
      err = "vision encoder not loaded on worker";
      gen_ok = false;
      return;
    }
    constexpr uint32_t kVisionStart = 248053u;
    constexpr uint32_t kVisionEnd = 248054u;
    constexpr uint32_t kImagePad = 248056u;
    constexpr std::string_view kMarker = "<|blackfold_image|>";

    std::vector<bf::EncodedImage> encoded(text.images.size());
    bool enc_ok = true;
    for (size_t i = 0; i < text.images.size(); ++i) {
      if (!gpu().engine.encode_image(text.images[i].data(), text.images[i].size(), encoded[i],
                                     err)) {
        enc_ok = false;
        break;
      }
    }
    if (!enc_ok) return;

    std::vector<uint32_t> mm_ids;
    std::vector<int32_t> vis_slot_idx;
    std::vector<int32_t> mrope_pos_3d;
    std::vector<uint16_t> all_vis_embeds;
    int32_t cur_pos = 0;
    int32_t vis_slot = 0;

    auto push_text_seg = [&](const std::string& seg) {
      if (seg.empty()) return;
      auto toks = gpu().tok.encode(seg, true);
      for (uint32_t t : toks) {
        mm_ids.push_back(t);
        vis_slot_idx.push_back(-1);
        mrope_pos_3d.push_back(cur_pos);
        mrope_pos_3d.push_back(cur_pos);
        mrope_pos_3d.push_back(cur_pos);
        ++cur_pos;
      }
    };

    auto push_image = [&](const bf::EncodedImage& enc) {
      mm_ids.push_back(kVisionStart);
      vis_slot_idx.push_back(-1);
      mrope_pos_3d.push_back(cur_pos);
      mrope_pos_3d.push_back(cur_pos);
      mrope_pos_3d.push_back(cur_pos);
      ++cur_pos;

      all_vis_embeds.insert(all_vis_embeds.end(), enc.embeds_bf16.begin(),
                            enc.embeds_bf16.end());
      const int32_t p0 = cur_pos;
      for (int r = 0; r < enc.merged_h; ++r) {
        for (int c = 0; c < enc.merged_w; ++c) {
          mm_ids.push_back(kImagePad);
          vis_slot_idx.push_back(vis_slot++);
          mrope_pos_3d.push_back(p0);
          mrope_pos_3d.push_back(p0 + r);
          mrope_pos_3d.push_back(p0 + c);
        }
      }
      cur_pos = p0 + std::max(enc.merged_h, enc.merged_w);

      mm_ids.push_back(kVisionEnd);
      vis_slot_idx.push_back(-1);
      mrope_pos_3d.push_back(cur_pos);
      mrope_pos_3d.push_back(cur_pos);
      mrope_pos_3d.push_back(cur_pos);
      ++cur_pos;
    };

    size_t search_from = 0;
    size_t img_idx = 0;
    while (search_from < text.text.size()) {
      const size_t hit = text.text.find(kMarker, search_from);
      if (hit == std::string::npos) {
        push_text_seg(text.text.substr(search_from));
        break;
      }
      push_text_seg(text.text.substr(search_from, hit - search_from));
      if (img_idx < encoded.size()) {
        push_image(encoded[img_idx++]);
      }
      search_from = hit + kMarker.size();
    }
    while (img_idx < encoded.size()) {
      push_image(encoded[img_idx++]);
    }

    if (mm_ids.empty()) {
      err = "empty multimodal prompt";
      gen_ok = false;
      return;
    }
    const int32_t rope_delta = cur_pos - static_cast<int32_t>(mm_ids.size());
    if (use_sampling) {
      gen_ok = gpu().engine.generate_sampled_multimodal(
          mm_ids, vis_slot_idx, all_vis_embeds, mrope_pos_3d, rope_delta, max_tokens, sp,
          on_token, generated, err);
    } else {
      gen_ok = gpu().engine.generate_greedy_multimodal(
          mm_ids, vis_slot_idx, all_vis_embeds, mrope_pos_3d, rope_delta, max_tokens,
          on_token, generated, err);
    }
  };

  if (gpu().session_pool != nullptr) {
    // Multimodal request with active SessionPool: drain all active decoding slots to 0 and
    // execute exclusively on the scheduler thread so gpu().engine is NEVER touched outside
    // the pool.
    const bool ran_exclusive = gpu().session_pool->run_exclusive([&]() {
      SlotGuard slot(g_active_slots);
      gpu().engine.reset();
      run_multimodal_on_engine();
      if (gen_ok) {
        const bf::Qwen4Stats& st = gpu().engine.stats();
        if (st.generated_tokens > 1 && st.decode_ms > 0.0) {
          const double tps =
              (static_cast<double>(st.generated_tokens) - 1.0) * 1000.0 / st.decode_ms;
          note_ewma_tps(tps);
        }
      }
      if (!gen_ok) {
        gpu().engine.reset();
      } else if (auto* backend = gpu().engine.batched_backend()) {
        backend->release_slot(0);
      }
    });
    if (!ran_exclusive) {
      gen_ok = false;
      err = "session pool stopped";
    }
  } else {
    std::unique_lock<std::mutex> lock(gpu().mu, std::defer_lock);
    if (!acquire_gpu_lock_with_ticks(lock, conn, req, dropped)) {
      return false;
    }
    SlotGuard slot(g_active_slots);
    gpu().engine.reset();

    if (is_multimodal) {
      run_multimodal_on_engine();
    } else {
      if (use_sampling) {
        gen_ok = gpu().engine.generate_sampled(ids, max_tokens, sp, on_token, generated, err);
      } else {
        gen_ok = gpu().engine.generate_greedy(ids, max_tokens, on_token, generated, err);
      }
    }
    if (gen_ok) {
      const bf::Qwen4Stats& st = gpu().engine.stats();
      if (st.generated_tokens > 1 && st.decode_ms > 0.0) {
        const double tps = (static_cast<double>(st.generated_tokens) - 1.0) * 1000.0 / st.decode_ms;
        note_ewma_tps(tps);
      }
    }
  }

  if (dropped || !conn.is_open() || g_stop.load(std::memory_order_acquire)) return false;
  if (!gen_ok) {
    send_err(conn, req, err.empty() ? "generation failed" : err);
    return conn.is_open();
  }
  bf::FrameHeader eos{};
  eos.opcode = bf::Opcode::Eos;
  eos.flags = bf::wire_flags::kEos;
  eos.req_id = req.header.req_id;
  eos.session_hash = req.header.session_hash;
  eos.seq = static_cast<uint32_t>(generated.size());
  return conn.send_frame(eos, nullptr, 0);
}

#ifdef BLACKFOLD_HAS_CUDA
bool serve_dsv41(bf::TcpTransport& conn, const bf::Frame& req) {
  const bool is_text = (req.header.flags & bf::wire_flags::kText) != 0;
  const bool ignore_eos = (req.header.flags & bf::wire_flags::kIgnoreEos) != 0;
  const bool want_prompt_logprobs = (req.header.flags & bf::wire_flags::kPromptLogprobs) != 0;
  PayloadSlice slice;
  if (!strip_sampling_prefix(req, slice)) {
    send_err(conn, req, "truncated sampling header");
    return conn.is_open();
  }
  if (slice.has_steering && slice.steering.scale != 0.0f) {
    send_err(conn, req, "per-request steering not loaded on dsv41 worker");
    return conn.is_open();
  }
  std::vector<uint32_t> u_ids;
  std::string mm_text;
  std::vector<std::vector<uint8_t>> mm_raw_images;
  int max_tokens = 4096;
  if (is_text) {
    TextReq text = decode_text_request(req, slice.data, slice.size, gpu().cli_thinking);
    max_tokens = text.max_tokens;
    if (!text.images.empty()) {
      if (!gpu().dsv41_engine.has_vision()) {
        send_err(conn, req, "DeepSeek-V4.1 vision tower is not loaded on worker");
        return conn.is_open();
      }
      mm_text = std::move(text.text);
      mm_raw_images = std::move(text.images);
    } else {
      u_ids = gpu().tok.encode(text.text, true);
    }
  } else {
    max_tokens = clamp_max_tokens(req.header.seq);
    if (slice.size % 4 != 0) {
      send_err(conn, req, "token payload is not a multiple of 4");
      return conn.is_open();
    }
    u_ids.resize(slice.size / 4);
    for (size_t i = 0; i < u_ids.size(); ++i) {
      u_ids[i] = bf::read_u32_le(slice.data + i * 4);
    }
  }
  const bool is_multimodal = !mm_raw_images.empty();
  if (!is_multimodal && u_ids.empty()) {
    send_err(conn, req, "empty prompt");
    return conn.is_open();
  }
  const uint32_t vocab_limit = static_cast<uint32_t>(gpu().dsv41_engine.config().vocab);
  std::vector<int32_t> p_ids;
  p_ids.reserve(u_ids.size());
  for (uint32_t id : u_ids) {
    if (vocab_limit > 0 && id >= vocab_limit) {
      send_err(conn, req, "token_id out of vocab range");
      return conn.is_open();
    }
    p_ids.push_back(static_cast<int32_t>(id));
  }
  uint32_t prompt_tok_count = static_cast<uint32_t>(p_ids.size());

  bool dropped = false;
  if (want_prompt_logprobs) {
    std::vector<float> lps;
    std::string lp_err;
    bool lp_ok = false;
    uint32_t tick_seq = 0;
    std::mutex conn_mu;
    auto send_lp_tick = [&]() -> bool {
      std::lock_guard<std::mutex> lk(conn_mu);
      if (dropped || !conn.is_open() || g_stop.load(std::memory_order_acquire) ||
          consume_cancel(conn)) {
        dropped = true;
        return false;
      }
      bf::FrameHeader tick{};
      tick.opcode = bf::Opcode::Tick;
      tick.req_id = req.header.req_id;
      tick.session_hash = req.header.session_hash;
      tick.seq = tick_seq++;
      if (!conn.send_frame(tick, nullptr, 0)) {
        dropped = true;
        return false;
      }
      return true;
    };
    if (gpu().session_pool) {
      std::atomic<bool> started{false};
      std::atomic<bool> stop_waiter{false};
      std::mutex wait_mu;
      std::condition_variable wait_cv;
      std::thread tick_waiter([&]() {
        std::unique_lock<std::mutex> lk(wait_mu);
        while (!stop_waiter.load(std::memory_order_acquire) &&
               !started.load(std::memory_order_acquire)) {
          if (wait_cv.wait_for(lk, std::chrono::seconds(2), [&]() {
                return stop_waiter.load(std::memory_order_acquire) ||
                       started.load(std::memory_order_acquire);
              })) {
            break;
          }
          if (!send_lp_tick()) break;
        }
      });
      auto run_prompt_lp = [&]() {
        {
          std::lock_guard<std::mutex> lk(wait_mu);
          started.store(true, std::memory_order_release);
        }
        wait_cv.notify_all();
        (void)send_lp_tick();
        SlotGuard slot(g_active_slots);
        lp_ok = gpu().dsv41_engine.eval_prompt_logprobs(p_ids, lps, lp_err, send_lp_tick);
      };
      const bool ran = gpu().session_pool->run_exclusive(run_prompt_lp);
      {
        std::lock_guard<std::mutex> lk(wait_mu);
        stop_waiter.store(true, std::memory_order_release);
      }
      wait_cv.notify_all();
      if (tick_waiter.joinable()) tick_waiter.join();
      if (!ran) {
        lp_err = "dsv41 session pool stopped";
        lp_ok = false;
      }
    } else {
      std::unique_lock<std::mutex> lock(gpu().mu, std::defer_lock);
      if (!acquire_gpu_lock_with_ticks(lock, conn, req, dropped)) {
        return false;
      }
      (void)send_lp_tick();
      SlotGuard slot(g_active_slots);
      lp_ok = gpu().dsv41_engine.eval_prompt_logprobs(p_ids, lps, lp_err, send_lp_tick);
    }
    if (dropped || !conn.is_open()) return false;
    if (!lp_ok) {
      send_err(conn, req, lp_err.empty() ? "dsv41 eval_prompt_logprobs failed" : lp_err);
      if (is_fatal_tp_peer_error(lp_err)) {
        std::cerr << "blackfold-worker: fatal dsv41 TP peer error (" << lp_err
                  << "); requesting exit for systemd recovery\n";
        g_stop.store(true, std::memory_order_release);
        bf::dsv41::request_tp_stop();
        ::raise(SIGTERM);
        return false;
      }
      return conn.is_open();
    }
    std::vector<uint8_t> lp_bytes(lps.size() * 4u);
    for (size_t i = 0; i < lps.size(); ++i) {
      bf::write_f32_le(lp_bytes.data() + i * 4u, lps[i]);
    }
    bf::FrameHeader tok{};
    tok.opcode = bf::Opcode::Token;
    tok.flags = bf::wire_flags::kPromptLogprobs;
    tok.req_id = req.header.req_id;
    tok.session_hash = req.header.session_hash;
    tok.seq = 0u;
    if (!conn.send_frame(tok, lp_bytes.data(), lp_bytes.size())) return false;
    bf::FrameHeader eos{};
    eos.opcode = bf::Opcode::Eos;
    eos.flags = bf::wire_flags::kEos;
    eos.req_id = req.header.req_id;
    eos.session_hash = req.header.session_hash;
    eos.seq = 0u;
    const auto eos_raw =
        bf::encode_eos_stats(bf::EosStatsWirePayload{prompt_tok_count, 0u, 0u});
    return conn.send_frame(eos, eos_raw.data(), eos_raw.size());
  }

  std::string err;
  std::vector<int32_t> generated;
  bf::dsv41::Dsv41GenerateStats st;
  bool gen_ok = false;

  const uint32_t eos_tid = gpu().dsv41_engine.config().eos;
  const size_t slot_lim = gpu().dsv41_engine.slot_max_ctx();
  if (!is_multimodal && gpu().session_pool && slot_lim > 0 &&
      p_ids.size() + static_cast<size_t>(std::max(1, max_tokens)) <= slot_lim) {
    SlotGuard slot(g_active_slots);
    bf::BatchedPrefillRequest breq;
    breq.prompt_tokens = u_ids;
    breq.max_new_tokens = max_tokens;
    if (slice.has_sampling) {
      breq.sampling.temperature = slice.sampling.temperature;
      breq.sampling.top_p = slice.sampling.top_p;
      breq.sampling.top_k = slice.sampling.top_k;
      breq.sampling.seed = slice.sampling.seed;
    }
    breq.eos_token_id = eos_tid;
    breq.im_end_token_id = eos_tid;
    breq.ignore_eos = ignore_eos;

    uint32_t seq = 0;
    uint32_t tick_seq = 0;
    bf::SessionCallbacks scb;
    scb.on_token = [&](uint32_t tid) -> bool {
      if (consume_cancel(conn)) {
        dropped = true;
        return false;
      }
      if (!ignore_eos && tid == eos_tid) return true;
      if (is_text) {
        const std::string piece = gpu().tok.decode_token(tid);
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.flags = bf::wire_flags::kText;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(piece.data()), piece.size())) {
          dropped = true;
          return false;
        }
      } else {
        uint8_t body[12]{};
        bf::write_u32_le(body + 0, tid);
        bf::write_u64_le(body + 4, bf::steady_now_ns());
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, body, sizeof(body))) {
          dropped = true;
          return false;
        }
      }
      return true;
    };
    scb.on_tick = [&]() -> bool {
      if (dropped || !conn.is_open() || g_stop.load(std::memory_order_acquire) ||
          consume_cancel(conn)) {
        dropped = true;
        return false;
      }
      bf::FrameHeader tick{};
      tick.opcode = bf::Opcode::Tick;
      tick.req_id = req.header.req_id;
      tick.session_hash = req.header.session_hash;
      tick.seq = tick_seq++;
      if (!conn.send_frame(tick, nullptr, 0)) {
        dropped = true;
        return false;
      }
      return true;
    };
    scb.is_cancelled = [&]() -> bool {
      return dropped || !conn.is_open() || g_stop.load(std::memory_order_acquire) ||
             consume_cancel(conn);
    };

    const bf::SessionResult sres = gpu().session_pool->run(breq, scb);
    if (sres.cancelled || dropped || !conn.is_open()) return false;
    if (!sres.ok) {
      send_err(conn, req, sres.err.empty() ? "dsv41 generation failed" : sres.err);
      if (is_fatal_tp_peer_error(sres.err)) {
        std::cerr << "blackfold-worker: fatal dsv41 TP peer error (" << sres.err
                  << "); requesting exit for systemd recovery\n";
        g_stop.store(true, std::memory_order_release);
        bf::dsv41::request_tp_stop();
        ::raise(SIGTERM);
        return false;
      }
      return conn.is_open();
    }
    if (sres.generated_tokens.size() > 1 && sres.decode_ms > 0.0) {
      note_ewma_tps((static_cast<double>(sres.generated_tokens.size()) - 1.0) * 1000.0 /
                    sres.decode_ms);
    }
    bf::FrameHeader eos{};
    eos.opcode = bf::Opcode::Eos;
    eos.flags = bf::wire_flags::kEos;
    eos.req_id = req.header.req_id;
    eos.session_hash = req.header.session_hash;
    eos.seq = seq;
    const auto eos_raw = bf::encode_eos_stats(bf::EosStatsWirePayload{
        prompt_tok_count, static_cast<uint32_t>(std::max(0, sres.cached_prefix_tokens)), seq});
    return conn.send_frame(eos, eos_raw.data(), eos_raw.size());
  }

  uint32_t direct_seq = 0;
  auto run_dsv41_direct = [&]() {
    SlotGuard slot(g_active_slots);
    uint32_t seq = 0;
    auto on_token = [&](int32_t tid32) -> bool {
      if (consume_cancel(conn)) return false;
      const uint32_t tid = static_cast<uint32_t>(tid32);
      if (is_text) {
        const std::string piece = gpu().tok.decode_token(tid);
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.flags = bf::wire_flags::kText;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(piece.data()), piece.size())) {
          dropped = true;
          return false;
        }
      } else {
        uint8_t body[12]{};
        bf::write_u32_le(body + 0, tid);
        bf::write_u64_le(body + 4, bf::steady_now_ns());
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, body, sizeof(body))) {
          dropped = true;
          return false;
        }
      }
      return true;
    };

    uint32_t tick_seq = 0;
    auto on_tick = [&]() -> bool {
      if (dropped || !conn.is_open() || g_stop.load(std::memory_order_acquire) ||
          consume_cancel(conn)) {
        dropped = true;
        return false;
      }
      bf::FrameHeader tick{};
      tick.opcode = bf::Opcode::Tick;
      tick.req_id = req.header.req_id;
      tick.session_hash = req.header.session_hash;
      tick.seq = tick_seq++;
      if (!conn.send_frame(tick, nullptr, 0)) {
        dropped = true;
        return false;
      }
      return true;
    };

    bf::dsv41::Dsv41GenerateParams gp;
    gp.max_tokens = max_tokens;
    gp.temperature = slice.has_sampling ? slice.sampling.temperature : 0.0f;
    if (slice.has_sampling) {
      gp.top_p = slice.sampling.top_p;
      gp.top_k = slice.sampling.top_k;
      if (slice.sampling.seed != 0) gp.seed = slice.sampling.seed;
    }
    gp.ignore_eos = ignore_eos;
    if (ignore_eos) {
      gp.stop_token_ids.clear();
    } else {
      gp.stop_token_ids = {static_cast<int32_t>(eos_tid)};
    }
    if (is_multimodal) {
      std::vector<bf::dsv41::Dsv41ImageSpan> mm_spans;
      const std::string marker = "<|blackfold_image|>";
      const std::string user_tag = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
      const std::string spec_prefix = "<\xEF\xBD\x9C";
      auto ends_with = [](const std::string& s, const std::string& suf) {
        return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
      };
      auto starts_with = [](const std::string& s, const std::string& pre) {
        return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
      };

      std::vector<std::string> segs;
      size_t pos = 0;
      while (true) {
        const size_t hit = mm_text.find(marker, pos);
        if (hit == std::string::npos) {
          segs.push_back(mm_text.substr(pos));
          break;
        }
        segs.push_back(mm_text.substr(pos, hit - pos));
        pos = hit + marker.size();
      }

      const int32_t img_tid = gpu().dsv41_engine.config().image_token_id;
      size_t img_idx = 0;
      p_ids.clear();
      for (size_t si = 0; si < segs.size(); ++si) {
        std::string piece = segs[si];
        if (si > 0 && !piece.empty() && !starts_with(piece, "\n\n") &&
            !starts_with(piece, spec_prefix) && !starts_with(piece, "</tool_result>")) {
          piece = "\n\n" + piece;
        }
        if (si + 1 < segs.size() && !piece.empty() && !ends_with(piece, "\n\n") &&
            !ends_with(piece, user_tag) && !ends_with(piece, "<tool_result>")) {
          piece += "\n\n";
        }
        if (!piece.empty()) {
          auto toks = gpu().tok.encode(piece, p_ids.empty());
          for (uint32_t t : toks) p_ids.push_back(static_cast<int32_t>(t));
        }
        if (si + 1 < segs.size() && img_idx < mm_raw_images.size()) {
          bf::dsv41::EncodedDsv41Image enc;
          if (!gpu().dsv41_engine.encode_image(mm_raw_images[img_idx].data(),
                                               mm_raw_images[img_idx].size(), enc, err)) {
            gen_ok = false;
            return;
          }
          bf::dsv41::Dsv41ImageSpan sp;
          sp.start = static_cast<uint32_t>(p_ids.size());
          sp.num_tokens = static_cast<uint32_t>(enc.num_tokens);
          sp.embeds_bf16 = std::move(enc.embeds_bf16);
          mm_spans.push_back(std::move(sp));
          p_ids.insert(p_ids.end(), static_cast<size_t>(enc.num_tokens), img_tid);
          ++img_idx;
        }
      }
      while (img_idx < mm_raw_images.size()) {
        bf::dsv41::EncodedDsv41Image enc;
        if (!gpu().dsv41_engine.encode_image(mm_raw_images[img_idx].data(),
                                             mm_raw_images[img_idx].size(), enc, err)) {
          gen_ok = false;
          return;
        }
        bf::dsv41::Dsv41ImageSpan sp;
        sp.start = static_cast<uint32_t>(p_ids.size());
        sp.num_tokens = static_cast<uint32_t>(enc.num_tokens);
        sp.embeds_bf16 = std::move(enc.embeds_bf16);
        mm_spans.push_back(std::move(sp));
        p_ids.insert(p_ids.end(), static_cast<size_t>(enc.num_tokens), img_tid);
        ++img_idx;
      }
      if (p_ids.empty()) {
        err = "empty multimodal prompt";
        gen_ok = false;
        return;
      }
      prompt_tok_count = static_cast<uint32_t>(p_ids.size());
      gen_ok = gpu().dsv41_engine.generate_multimodal(p_ids, mm_spans, gp, generated, st, on_token,
                                                      err, on_tick);
    } else {
      gen_ok = gpu().dsv41_engine.generate(p_ids, gp, generated, st, on_token, err, on_tick);
    }
    direct_seq = seq;
    if (gen_ok && st.generated_tokens > 1 && st.decode_ms > 0.0) {
      note_ewma_tps((static_cast<double>(st.generated_tokens) - 1.0) * 1000.0 / st.decode_ms);
    }
  };

  if (gpu().session_pool) {
    if (!gpu().session_pool->run_exclusive(run_dsv41_direct)) {
      err = "dsv41 session pool stopped";
      gen_ok = false;
    }
  } else {
    std::unique_lock<std::mutex> lock(gpu().mu, std::defer_lock);
    if (!acquire_gpu_lock_with_ticks(lock, conn, req, dropped)) {
      return false;
    }
    run_dsv41_direct();
  }
  if (dropped || !conn.is_open()) return false;
  if (!gen_ok) {
    send_err(conn, req, err.empty() ? "dsv41 generation failed" : err);
    if (is_fatal_tp_peer_error(err)) {
      std::cerr << "blackfold-worker: fatal dsv41 TP peer error (" << err
                << "); requesting exit for systemd recovery\n";
      g_stop.store(true, std::memory_order_release);
      bf::dsv41::request_tp_stop();
      ::raise(SIGTERM);
      return false;
    }
    return conn.is_open();
  }
  bf::FrameHeader eos{};
  eos.opcode = bf::Opcode::Eos;
  eos.flags = bf::wire_flags::kEos;
  eos.req_id = req.header.req_id;
  eos.session_hash = req.header.session_hash;
  eos.seq = direct_seq;
  const auto eos_raw = bf::encode_eos_stats(bf::EosStatsWirePayload{
      prompt_tok_count, static_cast<uint32_t>(st.prefix_cache_hit_tokens), direct_seq});
  return conn.send_frame(eos, eos_raw.data(), eos_raw.size());
}

// Translates Inkling-2 native channel tokens into standard `<think>...</think>` and
// `<tool_call>...</tool_call>` markers for StreamTagParser in blackfold-router.
struct Inkling2TokenDecoder {
  enum class Channel { None, Header, Thinking, Text, ToolJson, ToolText };
  Channel ch = Channel::None;
  std::string header_buf;

  std::string close_open_tag() {
    if (ch == Channel::Thinking) {
      ch = Channel::None;
      return "</think>";
    }
    if (ch == Channel::ToolJson || ch == Channel::ToolText) {
      ch = Channel::None;
      return "</tool_call>";
    }
    ch = Channel::None;
    header_buf.clear();
    return {};
  }

  std::string feed(uint32_t tid, uint32_t eos_tid, const bf::BpeTokenizer& tok) {
    if (tid == eos_tid || tid == 199999u) {
      return close_open_tag();
    }
    if (tid == 200001u) {  // <|message_model|>
      std::string out = close_open_tag();
      ch = Channel::Header;
      header_buf.clear();
      return out;
    }
    if (tid == 200008u) {  // <|content_thinking|>
      std::string out = close_open_tag();
      ch = Channel::Thinking;
      out += "<think>";
      return out;
    }
    if (tid == 200004u) {  // <|content_text|>
      std::string out = close_open_tag();
      ch = Channel::Text;
      return out;
    }
    if (tid == 200049u || tid == 200057u) {  // <|content_invoke_tool_json|>, <|content_invoke_tool_text|>
      std::string out = close_open_tag();
      ch = (tid == 200049u) ? Channel::ToolJson : Channel::ToolText;
      out += "<tool_call>";
      return out;
    }
    if (tid == 200010u) {  // <|end_message|>
      return close_open_tag();
    }
    std::string piece = tok.decode_token(tid);
    if (ch == Channel::Header) {
      // Buffer tool/role header name between <|message_model|> and <|content_*|>.
      header_buf += piece;
      if (header_buf.size() > 128u) {
        ch = Channel::Text;
        std::string flushed = std::move(header_buf);
        header_buf.clear();
        return flushed;
      }
      return {};
    }
    return piece;
  }

  std::string finish() { return close_open_tag(); }
};

bool serve_inkling2(bf::TcpTransport& conn, const bf::Frame& req) {
  const bool is_text = (req.header.flags & bf::wire_flags::kText) != 0;
  PayloadSlice slice;
  if (!strip_sampling_prefix(req, slice)) {
    send_err(conn, req, "malformed sampling payload");
    return conn.is_open();
  }
  if (slice.has_steering && slice.steering.scale != 0.0f) {
    send_err(conn, req, "per-request steering not loaded on inkling2 worker");
    return conn.is_open();
  }
  int max_tokens = req.header.seq > 0 ? static_cast<int>(req.header.seq) : 256;
  TextReq text;
  std::vector<int32_t> p_ids;
  if (is_text) {
    text = decode_text_request(req, slice.data, slice.size, gpu().cli_thinking);
    max_tokens = text.max_tokens;
  } else {
    max_tokens = clamp_max_tokens(req.header.seq);
    if (slice.size % 4 != 0) {
      send_err(conn, req, "token payload is not a multiple of 4");
      return conn.is_open();
    }
    p_ids.resize(slice.size / 4);
    for (size_t i = 0; i < p_ids.size(); ++i) {
      p_ids[i] = static_cast<int32_t>(bf::read_u32_le(slice.data + i * 4));
    }
  }
  const bool is_multimodal = is_text && !text.images.empty();
  if (is_text && !is_multimodal) {
    const auto u_ids = gpu().tok.encode(text.text, true);
    if (u_ids.empty()) {
      send_err(conn, req, "empty prompt");
      return conn.is_open();
    }
    p_ids.reserve(u_ids.size());
    for (uint32_t id : u_ids) p_ids.push_back(static_cast<int32_t>(id));
  } else if (!is_text && p_ids.empty()) {
    send_err(conn, req, "empty prompt");
    return conn.is_open();
  }

  bool dropped = false;
  std::string err;
  std::vector<int32_t> generated;
  bf::inkling2::Inkling2GenerateStats st;
  bool gen_ok = false;

  // Continuous-batching fast path via SessionPool (normal text within slot_max_ctx).
  const uint32_t slot_lim = gpu().inkling2_engine.slot_max_ctx();
  if (gpu().session_pool && !is_multimodal && slot_lim > 0u &&
      p_ids.size() + static_cast<size_t>(std::max(1, max_tokens)) <= slot_lim) {
    SlotGuard slot(g_active_slots);
    bf::BatchedPrefillRequest breq;
    breq.prompt_tokens.resize(p_ids.size());
    for (size_t i = 0; i < p_ids.size(); ++i) breq.prompt_tokens[i] = static_cast<uint32_t>(p_ids[i]);
    breq.max_new_tokens = max_tokens;
    if (slice.has_sampling) {
      breq.sampling.temperature = slice.sampling.temperature;
      breq.sampling.top_p = slice.sampling.top_p;
      breq.sampling.top_k = slice.sampling.top_k;
      breq.sampling.seed = slice.sampling.seed;
    }
    breq.eos_token_id = gpu().inkling2_engine.config().eos_token_id;
    breq.im_end_token_id = 199999u;

    uint32_t seq = 0;
    uint32_t tick_seq = 0;
    Inkling2TokenDecoder ink_dec;
    bf::SessionCallbacks scb;
    scb.on_token = [&](uint32_t tid) -> bool {
      if (consume_cancel(conn)) {
        dropped = true;
        return false;
      }
      if (is_text) {
        const std::string piece = ink_dec.feed(tid, breq.eos_token_id, gpu().tok);
        if (piece.empty()) return true;
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.flags = bf::wire_flags::kText;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(piece.data()), piece.size())) {
          dropped = true;
          return false;
        }
      } else {
        uint8_t body[12]{};
        bf::write_u32_le(body + 0, tid);
        bf::write_u64_le(body + 4, bf::steady_now_ns());
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, body, sizeof(body))) {
          dropped = true;
          return false;
        }
      }
      return true;
    };
    scb.on_tick = [&]() -> bool {
      if (dropped || !conn.is_open() || g_stop.load(std::memory_order_acquire) ||
          consume_cancel(conn)) {
        dropped = true;
        return false;
      }
      bf::FrameHeader tick{};
      tick.opcode = bf::Opcode::Tick;
      tick.req_id = req.header.req_id;
      tick.session_hash = req.header.session_hash;
      tick.seq = tick_seq++;
      if (!conn.send_frame(tick, nullptr, 0)) {
        dropped = true;
        return false;
      }
      return true;
    };
    scb.is_cancelled = [&]() -> bool {
      return dropped || !conn.is_open() || g_stop.load(std::memory_order_acquire) ||
             consume_cancel(conn);
    };

    const bf::SessionResult sres = gpu().session_pool->run(breq, scb);
    if (sres.cancelled || dropped || !conn.is_open()) return false;
    if (!sres.ok) {
      send_err(conn, req, sres.err.empty() ? "inkling2 batched generation failed" : sres.err);
      return conn.is_open();
    }
    if (sres.generated_tokens.size() > 1 && sres.decode_ms > 0.0) {
      note_ewma_tps((static_cast<double>(sres.generated_tokens.size()) - 1.0) * 1000.0 /
                    sres.decode_ms);
    }
    if (is_text) {
      const std::string tail = ink_dec.finish();
      if (!tail.empty()) {
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.flags = bf::wire_flags::kText;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(tail.data()), tail.size())) {
          return false;
        }
      }
    }
    bf::FrameHeader eos{};
    eos.opcode = bf::Opcode::Eos;
    eos.flags = bf::wire_flags::kEos;
    eos.req_id = req.header.req_id;
    eos.session_hash = req.header.session_hash;
    eos.seq = static_cast<uint32_t>(sres.generated_tokens.size());
    return conn.send_frame(eos, nullptr, 0);
  }

  auto run_exclusive_inkling2 = [&]() {
    std::unique_lock<std::mutex> lock(gpu().mu, std::defer_lock);
    if (!acquire_gpu_lock_with_ticks(lock, conn, req, dropped)) {
      dropped = true;
      return;
    }
    SlotGuard slot(g_active_slots);

    std::vector<uint16_t> all_vis_embeds;
    if (is_multimodal) {
      if (!gpu().inkling2_engine.has_vision()) {
        err = "Inkling-2 vision tower is not loaded on this worker";
        gen_ok = false;
      } else {
        std::vector<bf::inkling2::EncodedInkling2Image> encoded(text.images.size());
        bool enc_ok = true;
        for (size_t i = 0; i < text.images.size(); ++i) {
          if (!gpu().inkling2_engine.encode_image(text.images[i].data(), text.images[i].size(),
                                                  encoded[i], err)) {
            enc_ok = false;
            break;
          }
        }
        if (enc_ok) {
          constexpr std::string_view kMarker = "<|blackfold_image|>";
          auto push_seg = [&](const std::string& seg) {
            if (seg.empty()) return;
            const auto toks = gpu().tok.encode(seg, true);
            for (uint32_t t : toks) p_ids.push_back(static_cast<int32_t>(t));
          };
          auto push_img = [&](const bf::inkling2::EncodedInkling2Image& enc) {
            all_vis_embeds.insert(all_vis_embeds.end(), enc.embeds_bf16.begin(),
                                  enc.embeds_bf16.end());
            const uint32_t n_toks = enc.tokens();
            for (uint32_t k = 0; k < n_toks; ++k) {
              p_ids.push_back(bf::inkling2::kImageTokenId);
            }
          };
          size_t search_from = 0;
          size_t img_idx = 0;
          while (search_from < text.text.size()) {
            const size_t hit = text.text.find(kMarker, search_from);
            if (hit == std::string::npos) {
              push_seg(text.text.substr(search_from));
              break;
            }
            push_seg(text.text.substr(search_from, hit - search_from));
            if (img_idx < encoded.size()) push_img(encoded[img_idx++]);
            search_from = hit + kMarker.size();
          }
          while (img_idx < encoded.size()) push_img(encoded[img_idx++]);
        }
        if (!enc_ok || p_ids.empty()) {
          if (err.empty()) err = "empty multimodal prompt";
          gen_ok = false;
        }
      }
    }

    if (err.empty()) {
      uint32_t seq = 0;
      Inkling2TokenDecoder ink_dec;
      const uint32_t ink_eos =
          static_cast<uint32_t>(gpu().inkling2_engine.config().eos_token_id);
      auto on_token = [&](int32_t tid32) -> bool {
        if (consume_cancel(conn)) return false;
        const uint32_t tid = static_cast<uint32_t>(tid32);
        if (is_text) {
          const std::string piece = ink_dec.feed(tid, ink_eos, gpu().tok);
          if (piece.empty()) return true;
          bf::FrameHeader tok{};
          tok.opcode = bf::Opcode::Token;
          tok.flags = bf::wire_flags::kText;
          tok.req_id = req.header.req_id;
          tok.session_hash = req.header.session_hash;
          tok.seq = seq++;
          if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(piece.data()), piece.size())) {
            dropped = true;
            return false;
          }
        } else {
          uint8_t body[12]{};
          bf::write_u32_le(body + 0, tid);
          bf::write_u64_le(body + 4, bf::steady_now_ns());
          bf::FrameHeader tok{};
          tok.opcode = bf::Opcode::Token;
          tok.req_id = req.header.req_id;
          tok.session_hash = req.header.session_hash;
          tok.seq = seq++;
          if (!conn.send_frame(tok, body, sizeof(body))) {
            dropped = true;
            return false;
          }
        }
        return true;
      };

      uint32_t tick_seq = 0;
      auto on_tick = [&]() -> bool {
        if (dropped || !conn.is_open() || g_stop.load(std::memory_order_acquire) ||
            consume_cancel(conn)) {
          dropped = true;
          return false;
        }
        bf::FrameHeader tick{};
        tick.opcode = bf::Opcode::Tick;
        tick.req_id = req.header.req_id;
        tick.session_hash = req.header.session_hash;
        tick.seq = tick_seq++;
        if (!conn.send_frame(tick, nullptr, 0)) {
          dropped = true;
          return false;
        }
        return true;
      };

      bf::inkling2::Inkling2GenerateParams gp;
      gp.max_tokens = max_tokens;
      gp.temperature = slice.has_sampling ? slice.sampling.temperature : 0.0f;
      gp.top_p = slice.has_sampling ? slice.sampling.top_p : 0.95f;
      gp.top_k = slice.has_sampling ? slice.sampling.top_k : 0;
      gp.seed = (slice.has_sampling && slice.sampling.seed != 0) ? slice.sampling.seed : 42ull;
      gp.stop_token_ids = {static_cast<int32_t>(gpu().inkling2_engine.config().eos_token_id), 199999};
      if (is_multimodal) {
        gen_ok = gpu().inkling2_engine.generate_multimodal(p_ids, all_vis_embeds, gp, generated, st,
                                                           on_token, err, on_tick);
      } else {
        gen_ok = gpu().inkling2_engine.generate(p_ids, gp, generated, st, on_token, err, on_tick);
      }
      if (gen_ok && is_text && !dropped) {
        const std::string tail = ink_dec.finish();
        if (!tail.empty()) {
          bf::FrameHeader tok{};
          tok.opcode = bf::Opcode::Token;
          tok.flags = bf::wire_flags::kText;
          tok.req_id = req.header.req_id;
          tok.session_hash = req.header.session_hash;
          tok.seq = seq++;
          if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(tail.data()), tail.size())) {
            dropped = true;
          }
        }
      }
      if (gen_ok && st.generated_tokens > 1 && st.decode_ms > 0.0) {
        note_ewma_tps((static_cast<double>(st.generated_tokens) - 1.0) * 1000.0 / st.decode_ms);
      }
    }
  };
  if (gpu().session_pool) {
    if (!gpu().session_pool->run_exclusive(run_exclusive_inkling2)) {
      send_err(conn, req, "inkling2 session pool stopped");
      return conn.is_open();
    }
  } else {
    run_exclusive_inkling2();
  }
  if (dropped || !conn.is_open()) return false;
  if (!gen_ok) {
    send_err(conn, req, err.empty() ? "inkling2 generation failed" : err);
    return conn.is_open();
  }
  bf::FrameHeader eos{};
  eos.opcode = bf::Opcode::Eos;
  eos.flags = bf::wire_flags::kEos;
  eos.req_id = req.header.req_id;
  eos.session_hash = req.header.session_hash;
  eos.seq = static_cast<uint32_t>(generated.size());
  return conn.send_frame(eos, nullptr, 0);
}

bool serve_glm5(bf::TcpTransport& conn, const bf::Frame& req) {
  const bool is_text = (req.header.flags & bf::wire_flags::kText) != 0;
  const int max_tokens = req.header.seq > 0 ? static_cast<int>(req.header.seq) : 256;
  PayloadSlice slice;
  if (!strip_sampling_prefix(req, slice)) {
    send_err(conn, req, "malformed sampling payload");
    return conn.is_open();
  }
  if (slice.has_steering && slice.steering.scale != 0.0f) {
    send_err(conn, req, "per-request steering not loaded on glm5 worker");
    return conn.is_open();
  }
  const std::string_view prompt_sv(reinterpret_cast<const char*>(slice.data), slice.size);
  const auto u_ids = gpu().tok.encode(prompt_sv, true);
  if (u_ids.empty()) {
    send_err(conn, req, "empty prompt");
    return conn.is_open();
  }
  const uint32_t vocab_limit = static_cast<uint32_t>(gpu().dsv41_engine.config().vocab);
  std::vector<int32_t> p_ids;
  p_ids.reserve(u_ids.size());
  for (uint32_t id : u_ids) {
    if (vocab_limit > 0 && id >= vocab_limit) {
      send_err(conn, req, "token_id out of vocab range");
      return conn.is_open();
    }
    p_ids.push_back(static_cast<int32_t>(id));
  }

  bool dropped = false;
  std::string err;
  std::vector<int32_t> generated;
  bf::glm5::Glm5GenerateStats st;
  bool gen_ok = false;
  {
    std::unique_lock<std::mutex> lock(gpu().mu, std::defer_lock);
    if (!acquire_gpu_lock_with_ticks(lock, conn, req, dropped)) {
      return false;
    }
    SlotGuard slot(g_active_slots);
    uint32_t seq = 0;
    auto on_token = [&](int32_t tid32) -> bool {
      if (consume_cancel(conn)) return false;
      const uint32_t tid = static_cast<uint32_t>(tid32);
      if (is_text) {
        const std::string piece = gpu().tok.decode_token(tid);
        if (piece.empty()) return true;
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.flags = bf::wire_flags::kText;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, reinterpret_cast<const uint8_t*>(piece.data()), piece.size())) {
          dropped = true;
          return false;
        }
      } else {
        uint8_t body[12]{};
        bf::write_u32_le(body + 0, tid);
        bf::write_u64_le(body + 4, bf::steady_now_ns());
        bf::FrameHeader tok{};
        tok.opcode = bf::Opcode::Token;
        tok.req_id = req.header.req_id;
        tok.session_hash = req.header.session_hash;
        tok.seq = seq++;
        if (!conn.send_frame(tok, body, sizeof(body))) {
          dropped = true;
          return false;
        }
      }
      return true;
    };

    uint32_t tick_seq = 0;
    auto on_tick = [&]() -> bool {
      if (dropped || !conn.is_open() || g_stop.load(std::memory_order_acquire) ||
          consume_cancel(conn)) {
        dropped = true;
        return false;
      }
      bf::FrameHeader tick{};
      tick.opcode = bf::Opcode::Tick;
      tick.req_id = req.header.req_id;
      tick.session_hash = req.header.session_hash;
      tick.seq = tick_seq++;
      if (!conn.send_frame(tick, nullptr, 0)) {
        dropped = true;
        return false;
      }
      return true;
    };

    bf::glm5::Glm5GenerateParams gp;
    gp.max_tokens = max_tokens;
    gp.temperature = slice.has_sampling ? slice.sampling.temperature : 0.0f;
    gp.top_p = slice.has_sampling ? slice.sampling.top_p : 0.95f;
    gp.top_k = slice.has_sampling ? slice.sampling.top_k : 0;
    gp.seed = (slice.has_sampling && slice.sampling.seed != 0) ? slice.sampling.seed : 42ull;
    gen_ok = gpu().glm5_engine.generate(p_ids, gp, generated, st, on_token, err, on_tick);
    if (gen_ok && st.generated_tokens > 1 && st.decode_ms > 0.0) {
      note_ewma_tps((static_cast<double>(st.generated_tokens) - 1.0) * 1000.0 / st.decode_ms);
    }
  }
  if (dropped || !conn.is_open()) return false;
  if (!gen_ok) {
    send_err(conn, req, err.empty() ? "glm5 generation failed" : err);
    if (is_fatal_tp_peer_error(err)) {
      std::cerr << "blackfold-worker: fatal glm5 TP peer error (" << err
                << "); requesting exit for systemd recovery\n";
      g_stop.store(true, std::memory_order_release);
      bf::dsv41::request_tp_stop();
      ::raise(SIGTERM);
      return false;
    }
    return conn.is_open();
  }
  bf::FrameHeader eos{};
  eos.opcode = bf::Opcode::Eos;
  eos.flags = bf::wire_flags::kEos;
  eos.req_id = req.header.req_id;
  eos.session_hash = req.header.session_hash;
  eos.seq = static_cast<uint32_t>(generated.size());
  return conn.send_frame(eos, nullptr, 0);
}
#endif

bool load_engine(const WorkerOptions& opt) {
  std::string err;
#ifdef BLACKFOLD_HAS_CUDA
  if (opt.arch == "dsv41") {
    if (opt.kv_quant_mode == 2) {
      std::cerr << "blackfold-worker: --kv-quant q4 is not yet supported on --arch dsv41 "
                   "(currently supported on: inkling2; dsv41 uses native FP8/BF16 MLA KV)\n";
      return false;
    }
    bf::dsv41::Dsv41EngineOptions dopt;
    dopt.model_dir = opt.model_dir;
    dopt.cache_dir = opt.cache_dir;
    dopt.kit_dir = opt.kit_dir;
    dopt.engram_dir = opt.engram_dir;
    dopt.token_map_path = opt.token_map_path;
    dopt.master_host = opt.tp_master;
    dopt.master_port = opt.tp_port;
    dopt.rank = opt.tp_rank;
    dopt.world = opt.tp_world > 0 ? opt.tp_world : 2u;
    dopt.pool_cap = opt.pool_cap;
    dopt.max_batch_slots = (opt.max_slots > 0) ? static_cast<uint32_t>(opt.max_slots) : 8u;
    dopt.use_dspark = opt.use_dspark;
    dopt.spec_mode = opt.spec_mode;
    dopt.dual_sam = opt.dual_sam;
    dopt.dual_sam_min_match = opt.dual_sam_min_match;
    dopt.use_graphs = opt.use_graphs;
    dopt.use_side_stream = opt.use_side;
    dopt.prefix_cache = opt.prefix_cache;
    size_t pos = 0;
    while (pos < opt.rdma_devices.size()) {
      size_t c = opt.rdma_devices.find(',', pos);
      std::string dev = (c == std::string::npos) ? opt.rdma_devices.substr(pos)
                                                 : opt.rdma_devices.substr(pos, c - pos);
      if (!dev.empty()) dopt.rdma_devices.push_back(dev);
      if (c == std::string::npos) break;
      pos = c + 1;
    }
    if (opt.tp_rank == 0) {
      if (!gpu().tok.load(opt.model_dir, err)) {
        std::cerr << "blackfold-worker: tokenizer: " << err << "\n";
        return false;
      }
    }
    if (!gpu().dsv41_engine.load(dopt, err)) {
      std::cerr << "blackfold-worker: dsv41 engine: " << err << "\n";
      return false;
    }
    if (opt.tp_rank == 0 && gpu().dsv41_engine.max_batch_slots() > 1) {
      gpu().custom_backend = std::make_unique<Dsv41BatchedBackend>(gpu().dsv41_engine);
      bf::SessionPoolOptions popts;
      popts.max_active_slots = gpu().dsv41_engine.max_batch_slots();
      popts.max_queued_requests = std::max(1, opt.max_queued);
      gpu().session_pool = std::make_unique<bf::SessionPool>(*gpu().custom_backend, popts);
      std::cerr << "blackfold-worker: dsv41 SessionPool active (max_slots="
                << gpu().session_pool->max_active_slots()
                << ", slot_max_ctx=" << gpu().dsv41_engine.slot_max_ctx() << ")\n";
    }
    gpu().cli_thinking = opt.thinking;
    gpu().is_dsv41 = true;
    gpu().ready = true;
    return true;
  }
  if (opt.arch == "inkling2") {
    if (opt.kv_quant_mode == 1) {
      std::cerr << "blackfold-worker: --kv-quant fp8 is not supported on --arch inkling2 "
                   "(supported: bf16, q4)\n";
      return false;
    }
    bf::inkling2::Inkling2EngineOptions iopt;
    iopt.model_dir = opt.model_dir;
    iopt.device_id = opt.device_id;
    iopt.max_ctx = opt.max_ctx > 0 ? static_cast<uint32_t>(opt.max_ctx) : 32768u;
    iopt.max_prompt_rows = opt.prefill_chunk > 0 ? std::min<uint32_t>(static_cast<uint32_t>(opt.prefill_chunk), 2048u) : 512u;
    iopt.tp_master = opt.tp_master;
    iopt.tp_port = opt.tp_port;
    iopt.rank = opt.tp_rank;
    iopt.world = opt.tp_world > 0 ? opt.tp_world : 1u;
    iopt.use_nccl = opt.use_nccl;
    iopt.q8_attn = opt.q8_attn;
    iopt.q8_unembed = opt.q8_unembed;
    iopt.kv_quant = (opt.kv_quant_mode == 2) ? bf::kv::KvQuantMode::Q4Hadamard
                                             : bf::kv::KvQuantMode::Bf16;
    iopt.use_vision = opt.use_vision;
    iopt.use_graphs = opt.use_graphs;
    iopt.use_dspark = opt.use_dspark;
    iopt.spec_mode = opt.spec_mode;
    iopt.dual_sam = opt.dual_sam;
    iopt.adaptive_draft = opt.adaptive_draft;
    iopt.prefix_cache = opt.prefix_cache;
    iopt.max_batch_slots =
        (iopt.world <= 1u)
            ? static_cast<uint32_t>(opt.max_slots > 0 ? opt.max_slots : 4)
            : 1u;
    if (opt.draft_block > 0 && opt.draft_block <= 7) {
      iopt.draft_depth = static_cast<uint32_t>(opt.draft_block);
    }
    size_t pos = 0;
    while (pos < opt.rdma_devices.size()) {
      size_t c = opt.rdma_devices.find(',', pos);
      std::string dev = (c == std::string::npos) ? opt.rdma_devices.substr(pos)
                                                 : opt.rdma_devices.substr(pos, c - pos);
      if (!dev.empty()) iopt.rdma_devices.push_back(dev);
      if (c == std::string::npos) break;
      pos = c + 1;
    }
    if (opt.tp_rank == 0) {
      if (!gpu().tok.load(opt.model_dir, err)) {
        std::cerr << "blackfold-worker: tokenizer: " << err << "\n";
        return false;
      }
    }
    if (!gpu().inkling2_engine.load(iopt, err)) {
      std::cerr << "blackfold-worker: inkling2 engine: " << err << "\n";
      return false;
    }
    if (gpu().inkling2_engine.max_batch_slots() > 1) {
      gpu().custom_backend = std::make_unique<Inkling2BatchedBackend>(gpu().inkling2_engine);
      bf::SessionPoolOptions popts;
      popts.max_active_slots = gpu().inkling2_engine.max_batch_slots();
      popts.max_queued_requests = std::max(1, opt.max_queued);
      gpu().session_pool = std::make_unique<bf::SessionPool>(*gpu().custom_backend, popts);
      std::cerr << "blackfold-worker: inkling2 SessionPool active (max_slots="
                << gpu().session_pool->max_active_slots()
                << ", slot_max_ctx=" << gpu().inkling2_engine.slot_max_ctx() << ")\n";
    }
    gpu().cli_thinking = opt.thinking;
    gpu().is_inkling2 = true;
    gpu().ready = true;
    return true;
  }
  if (opt.arch == "glm5") {
    if (opt.kv_quant_mode == 2) {
      std::cerr << "blackfold-worker: --kv-quant q4 is not yet supported on --arch glm5 "
                   "(currently supported on: inkling2; use --kv-quant fp8 or bf16 for glm5)\n";
      return false;
    }
    bf::glm5::Glm5EngineOptions gopt;
    gopt.model_dir = opt.model_dir;
    gopt.drafter_dir = opt.drafter_dir;
    gopt.max_ctx = opt.max_ctx > 0 ? static_cast<uint32_t>(opt.max_ctx) : 1048576u;
    gopt.max_prompt_rows = opt.prefill_chunk > 0 ? std::min<uint32_t>(static_cast<uint32_t>(opt.prefill_chunk), 1024u) : 1024u;
    gopt.tp_master = opt.tp_master;
    gopt.tp_port = opt.tp_port;
    gopt.rank = opt.tp_rank;
    gopt.world = opt.tp_world > 0 ? opt.tp_world : 2u;
    // Preserve GLM-5's FP8 KV cache default unless `--bf16-kv` / `--kv-quant bf16` is explicitly set.
    gopt.device_id = opt.device_id;
    gopt.use_nccl = opt.use_nccl;
    gopt.fp8_kv = (opt.kv_quant_mode != 0);
    gopt.w8a16_dense = opt.w8a16_dense;
    gopt.spec_mode = opt.spec_mode;
    gopt.dual_sam = opt.dual_sam;
    gopt.dual_sam_min_match = opt.dual_sam_min_match;
    gopt.use_graphs = opt.use_graphs;
    gopt.prefix_cache = opt.prefix_cache;
    size_t pos = 0;
    while (pos < opt.rdma_devices.size()) {
      size_t c = opt.rdma_devices.find(',', pos);
      std::string dev = (c == std::string::npos) ? opt.rdma_devices.substr(pos)
                                                 : opt.rdma_devices.substr(pos, c - pos);
      if (!dev.empty()) gopt.rdma_devices.push_back(dev);
      if (c == std::string::npos) break;
      pos = c + 1;
    }
    if (opt.tp_rank == 0) {
      if (!gpu().tok.load(opt.model_dir, err)) {
        std::cerr << "blackfold-worker: tokenizer: " << err << "\n";
        return false;
      }
    }
    if (!gpu().glm5_engine.load(gopt, err)) {
      std::cerr << "blackfold-worker: glm5 engine: " << err << "\n";
      return false;
    }
    gpu().cli_thinking = opt.thinking;
    gpu().is_glm5 = true;
    gpu().ready = true;
    return true;
  }
#endif
  if (opt.kv_quant_mode == 2) {
    std::cerr << "blackfold-worker: --kv-quant q4 is not yet supported on --arch " << opt.arch
                 << " (currently supported on: inkling2; use --kv-quant fp8 or bf16 for "
                 << opt.arch << ")\n";
    return false;
  }
  if (!gpu().tok.load(opt.model_dir, err)) {
    std::cerr << "blackfold-worker: tokenizer: " << err << "\n";
    return false;
  }
  bf::Qwen4EngineOptions eopt;
  eopt.max_ctx = opt.max_ctx > 0 ? opt.max_ctx : 8192;
  eopt.max_batch_rows = opt.prefill_chunk;
  eopt.upload_threads = opt.upload_threads;
  eopt.override_top_k = opt.top_k;
  eopt.moe_gpu_layers = opt.moe_gpu_layers;
  eopt.zero_copy_ple = opt.zero_copy_ple;
  eopt.enable_vision = opt.enable_vision;
  eopt.pin_pcores = true;
  eopt.drafter_dir = (opt.spec_mode == "none" || opt.spec_mode == "copy") ? std::string() : opt.drafter_dir;
  eopt.draft_block_size = opt.draft_block;
  eopt.draft_shortlist_size = opt.shortlist_size;
  eopt.tap_mode = opt.tap_mode;
  eopt.quantize_w4a16_dense = opt.w4a16_dense;
  eopt.quantize_w4a16_draft = opt.w4a16_dense;
  eopt.adaptive_w = opt.adaptive_w;
  eopt.use_mxf4_prefill = opt.use_mxf4_prefill;
  eopt.fp8_kv = (opt.kv_quant_mode == 1);
  eopt.lm_head_2pass = opt.lm_head_2pass;
  eopt.lm_head_pca32 = opt.lm_head_pca32;
  eopt.dual_sam = (opt.spec_mode == "none" || opt.spec_mode == "dflash") ? false : opt.dual_sam;
  eopt.dual_sam_min_match = opt.dual_sam_min_match;
  eopt.dual_sam_max_k = opt.dual_sam_max_k;
  eopt.prefix_cache = opt.prefix_cache;
  if (opt.prefix_cache_gb > 0) {
    eopt.prefix_cache_max_bytes = opt.prefix_cache_gb * (size_t{1} << 30);
    eopt.prefix_cache_max_entries = std::max<size_t>(32, opt.prefix_cache_gb * 4);
  }
  eopt.snap_dir = opt.snap_dir;
  eopt.snap_min_tokens = opt.snap_min_tokens;
  eopt.lora_dir = opt.lora_dir;
  eopt.steering_path = opt.steering_path;
  eopt.max_slots = std::clamp(opt.max_slots > 0 ? opt.max_slots : 1, 1, 64);
  eopt.device_id = opt.device_id;
  if (!gpu().engine.load(opt.model_dir, eopt, err)) {
    std::cerr << "blackfold-worker: engine: " << err << "\n";
    return false;
  }
  const int eos_id = gpu().engine.eos_token_id();
  gpu().eos_token_id = eos_id > 0 ? static_cast<uint32_t>(eos_id) : 248044u;
  if (auto* backend = gpu().engine.batched_backend();
      backend != nullptr && eopt.max_slots > 1) {
    bf::SessionPoolOptions popts;
    popts.max_active_slots = eopt.max_slots;
    popts.max_queued_requests = std::clamp(opt.max_queued, 1, 16384);
    gpu().session_pool = std::make_unique<bf::SessionPool>(*backend, popts);
  }
  gpu().cli_thinking = opt.thinking;
  gpu().ready = true;
  const bf::Qwen4Stats& st = gpu().engine.stats();
  const double gib =
      static_cast<double>(st.device_weight_bytes) / (1024.0 * 1024.0 * 1024.0);
  const int active_max_slots = gpu().session_pool ? gpu().session_pool->max_active_slots()
                                                  : gpu().engine.max_slots();
  std::cerr << "blackfold-worker ready | load " << (st.load_ms / 1000.0) << " s | weights " << gib
            << " GiB | top_k=" << gpu().engine.top_k() << " | max_ctx=" << eopt.max_ctx
            << " | prefill_chunk=" << st.effective_prefill_chunk
            << " | max_slots=" << active_max_slots
            << " | dflash2=" << (st.dflash2_active ? 1 : 0)
            << " | spec_graph=" << (st.spec_graph_active ? 1 : 0)
            << " | vision=" << (st.vision_active ? 1 : 0)
            << " | thinking=" << (opt.thinking ? 1 : 0)
            << " | fp8_kv=" << (st.fp8_kv_active ? 1 : 0)
            << " | lm_pca32=" << (st.lm_pca32_active ? 1 : 0)
            << " | lm_2pass=" << (st.lm_2pass_active ? 1 : 0)
            << " | mxf4_prefill=" << (st.mxf4_prefill_active ? 1 : 0)
            << " | qsa_tc=" << (st.qsa_tc_prefill_active ? 1 : 0)
            << " | dual_sam=" << (eopt.dual_sam ? 1 : 0);
  if (st.prefix_cache_budget_bytes > 0) {
    std::cerr << " | prefix_cache_gib="
              << (static_cast<double>(st.prefix_cache_budget_bytes) / (1024.0 * 1024.0 * 1024.0));
  }
  if (!eopt.snap_dir.empty()) {
    std::cerr << " | snap_dir=" << eopt.snap_dir;
  }
  if (st.lora_adapters_loaded > 0) {
    std::cerr << " | lora=" << st.lora_adapters_loaded;
  }
  if (st.steering_layers_loaded > 0) {
    std::cerr << " | steering=" << st.steering_layers_loaded;
  }
  std::cerr << "\n";
  return true;
}

#endif  // BLACKFOLD_HAS_ENGINE

void serve_router_conn(bf::TcpTransport conn) {
  bf::pin_to_gb10_pcores(true);
  raise_nofile();
  bf::Frame req;
  while (!g_stop.load(std::memory_order_acquire) && conn.recv_frame(req)) {
    const auto op = req.header.opcode;
    if (op == bf::Opcode::Heartbeat) {
      uint8_t hb[8]{};
      bf::write_u32_le(hb + 0, g_active_slots.load(std::memory_order_relaxed));
      bf::write_u32_le(hb + 4, g_ewma_tps_x10.load(std::memory_order_relaxed));
      bf::FrameHeader resp{};
      resp.opcode = bf::Opcode::Heartbeat;
      resp.flags = bf::wire_flags::kHeartbeat;
      resp.req_id = req.header.req_id;
      if (!conn.send_frame(resp, hb, sizeof(hb))) break;
      continue;
    }
    if (op == bf::Opcode::Cancel) {
      continue;
    }
    if (op != bf::Opcode::Req) {
      if (!send_err(conn, req, "unsupported opcode")) break;
      continue;
    }
    if ((req.header.flags & bf::wire_flags::kTokenize) != 0) {
      const std::string_view text(reinterpret_cast<const char*>(req.payload.data()),
                                  req.payload.size());
      std::vector<uint32_t> ids;
#ifdef BLACKFOLD_HAS_ENGINE
      if (gpu().ready) {
        ids = gpu().tok.encode(text, false);
      } else
#endif
      {
        const size_t n = std::max<size_t>(1u, (text.size() + 3u) / 4u);
        ids.reserve(n);
        for (size_t i = 0; i < n; ++i) {
          const size_t off = i * 4u;
          const size_t len = off < text.size() ? std::min<size_t>(4u, text.size() - off) : 0u;
          const uint32_t h = bf::session_hash_fnv1a(text.substr(off, len));
          ids.push_back(100u + (h % 60000u));
        }
      }
      std::vector<uint8_t> raw(ids.size() * 4u);
      for (size_t i = 0; i < ids.size(); ++i) bf::write_u32_le(raw.data() + i * 4u, ids[i]);
      bf::FrameHeader tok{};
      tok.opcode = bf::Opcode::Token;
      tok.flags = bf::wire_flags::kTokenize;
      tok.req_id = req.header.req_id;
      tok.session_hash = req.header.session_hash;
      tok.seq = 0;
      if (!conn.send_frame(tok, raw.data(), raw.size())) break;
      bf::FrameHeader eos{};
      eos.opcode = bf::Opcode::Eos;
      eos.flags = bf::wire_flags::kEos;
      eos.req_id = req.header.req_id;
      eos.session_hash = req.header.session_hash;
      eos.seq = static_cast<uint32_t>(ids.size());
      if (!conn.send_frame(eos, nullptr, 0)) break;
      continue;
    }
#ifdef BLACKFOLD_HAS_ENGINE
    if (gpu().ready) {
#ifdef BLACKFOLD_HAS_CUDA
      if (gpu().is_dsv41) {
        if (!serve_dsv41(conn, req)) return;
        continue;
      }
      if (gpu().is_inkling2) {
        if (!serve_inkling2(conn, req)) return;
        continue;
      }
      if (gpu().is_glm5) {
        if (!serve_glm5(conn, req)) return;
        continue;
      }
#endif
      if (!serve_engine(conn, req)) return;
      continue;
    }
#endif
    if (!serve_fixture(conn, req)) return;
  }
}

}  // namespace

int main(int argc, char** argv) {
  install_signals();

  WorkerOptions opt;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--arch" && i + 1 < argc) {
      opt.arch = argv[++i];
    } else if (a == "--bind" && i + 1 < argc) {
      opt.bind_host = argv[++i];
    } else if (a == "--port" && i + 1 < argc) {
      opt.port = static_cast<uint16_t>(std::atoi(argv[++i]));
    } else if (a == "--model" && i + 1 < argc) {
      opt.model_dir = argv[++i];
    } else if (a == "--drafter" && i + 1 < argc) {
      opt.drafter_dir = argv[++i];
    } else if (a == "--draft-block" && i + 1 < argc) {
      opt.draft_block = std::atoi(argv[++i]);
    } else if (a == "--shortlist" && i + 1 < argc) {
      opt.shortlist_size = std::atoi(argv[++i]);
    } else if (a == "--tap-mode" && i + 1 < argc) {
      opt.tap_mode = argv[++i];
    } else if (a == "--max-ctx" && i + 1 < argc) {
      opt.max_ctx = std::atoi(argv[++i]);
      opt.max_ctx_explicit = true;
    } else if (a == "--prefill-chunk" && i + 1 < argc) {
      opt.prefill_chunk = std::atoi(argv[++i]);
    } else if (a == "--upload-threads" && i + 1 < argc) {
      opt.upload_threads = std::atoi(argv[++i]);
    } else if (a == "--top-k" && i + 1 < argc) {
      opt.top_k = std::atoi(argv[++i]);
    } else if (a == "--moe-gpu-layers" && i + 1 < argc) {
      opt.moe_gpu_layers = std::atoi(argv[++i]);
    } else if (a == "--zero-copy-ple") {
      opt.zero_copy_ple = true;
    } else if (a == "--no-vision") {
      opt.enable_vision = false;
      opt.use_vision = false;
    } else if (a == "--thinking") {
      opt.thinking = true;
    } else if (a == "--w4a16-dense") {
      opt.w4a16_dense = true;
    } else if (a == "--w8a16-dense") {
      opt.w8a16_dense = true;
    } else if (a == "--no-w8a16-dense") {
      opt.w8a16_dense = false;
    } else if (a == "--no-adaptive-w") {
      opt.adaptive_w = false;
    } else if (a == "--fp8-kv") {
      opt.kv_quant_mode = 1;
    } else if (a == "--bf16-kv") {
      opt.kv_quant_mode = 0;
    } else if (a == "--kv-quant" && i + 1 < argc) {
      const std::string qm = argv[++i];
      if (qm == "bf16") {
        opt.kv_quant_mode = 0;
      } else if (qm == "fp8") {
        opt.kv_quant_mode = 1;
      } else if (qm == "q4" || qm == "q4_had") {
        opt.kv_quant_mode = 2;
      } else if (qm == "auto") {
        opt.kv_quant_mode = -1;
      } else {
        std::cerr << "blackfold-worker: unknown --kv-quant mode '" << qm
                  << "' (expected auto|bf16|fp8|q4)\n";
        return 2;
      }
    } else if (a == "--lm-2pass") {
      opt.lm_head_2pass = true;
    } else if (a == "--lm-pca32") {
      opt.lm_head_pca32 = true;
    } else if (a == "--no-dual-sam") {
      opt.dual_sam = false;
    } else if (a == "--dual-sam-min-match" && i + 1 < argc) {
      opt.dual_sam_min_match = std::atoi(argv[++i]);
    } else if (a == "--dual-sam-max-k" && i + 1 < argc) {
      opt.dual_sam_max_k = std::atoi(argv[++i]);
    } else if (a == "--no-mxf4-prefill") {
      opt.use_mxf4_prefill = false;
    } else if (a == "--no-prefix-cache") {
      opt.prefix_cache = false;
    } else if (a == "--prefix-cache-gb" && i + 1 < argc) {
      opt.prefix_cache_gb = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (a == "--snap-dir" && i + 1 < argc) {
      opt.snap_dir = argv[++i];
    } else if (a == "--snap-min-tokens" && i + 1 < argc) {
      opt.snap_min_tokens = std::atoi(argv[++i]);
    } else if (a == "--lora" && i + 1 < argc) {
      opt.lora_dir = argv[++i];
    } else if (a == "--steering" && i + 1 < argc) {
      opt.steering_path = argv[++i];
    } else if (a == "--max-slots" && i + 1 < argc) {
      opt.max_slots = std::atoi(argv[++i]);
    } else if (a == "--max-queued" && i + 1 < argc) {
      opt.max_queued = std::atoi(argv[++i]);
    } else if (a == "--device" && i + 1 < argc) {
      opt.device_id = std::atoi(argv[++i]);
    } else if (a == "--tp-rank" && i + 1 < argc) {
      opt.tp_rank = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--tp-world" && i + 1 < argc) {
      opt.tp_world = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--tp-master" && i + 1 < argc) {
      opt.tp_master = argv[++i];
    } else if (a == "--tp-port" && i + 1 < argc) {
      opt.tp_port = static_cast<uint16_t>(std::atoi(argv[++i]));
    } else if (a == "--cache-dir" && i + 1 < argc) {
      opt.cache_dir = argv[++i];
    } else if (a == "--kit-dir" && i + 1 < argc) {
      opt.kit_dir = argv[++i];
    } else if (a == "--engram-dir" && i + 1 < argc) {
      opt.engram_dir = argv[++i];
    } else if (a == "--token-map" && i + 1 < argc) {
      opt.token_map_path = argv[++i];
    } else if (a == "--rdma" && i + 1 < argc) {
      opt.rdma_devices = argv[++i];
    } else if (a == "--pool-cap" && i + 1 < argc) {
      opt.pool_cap = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (a == "--no-dspark") {
      opt.use_dspark = false;
    } else if (a == "--no-graphs") {
      opt.use_graphs = false;
    } else if (a == "--no-side") {
      opt.use_side = false;
    } else if (a == "--use-nccl") {
      opt.use_nccl = true;
    } else if (a == "--q8-attn") {
      opt.q8_attn = true;
    } else if (a == "--q8-unembed") {
      opt.q8_unembed = true;
    } else if (a == "--no-adaptive-draft") {
      opt.adaptive_draft = false;
    } else if (a == "--spec") {
      if (i + 1 >= argc) {
        std::cerr << "blackfold-worker: --spec requires an argument (auto|dspark|dflash|copy|none)\n";
        return 2;
      }
      opt.spec_mode = argv[++i];
      if (opt.spec_mode != "auto" && opt.spec_mode != "dspark" && opt.spec_mode != "dflash" &&
          opt.spec_mode != "copy" && opt.spec_mode != "none") {
        std::cerr << "blackfold-worker: unknown --spec mode '" << opt.spec_mode
                  << "' (expected auto|dspark|dflash|copy|none)\n";
        return 2;
      }
    } else if (a == "--plan-mem") {
      opt.plan_mem = true;
    } else if (a == "--strict-mem") {
      opt.strict_mem = true;
    } else if (a == "-h" || a == "--help") {
      std::cerr << "usage: blackfold-worker [--bind 127.0.0.1] [--port 9110] "
                   "[--model DIR] [--drafter DIR] [--draft-block 8] [--shortlist 65536] "
                   "[--tap-mode hc_mix_next] [--w4a16-dense] "
                   "[--w8a16-dense|--no-w8a16-dense (glm5 dense INT8, default ON)] [--no-adaptive-w] "
                   "[--q8-attn] [--q8-unembed] [--no-adaptive-draft] [--spec auto|dspark|dflash|copy|none] "
                   "[--plan-mem] [--strict-mem] "
                   "[--max-ctx 8192] [--prefill-chunk 0] [--upload-threads 0] [--top-k 0] [--thinking] "
                   "[--fp8-kv] [--bf16-kv] [--kv-quant auto|bf16|fp8|q4] [--lm-pca32] [--lm-2pass] [--no-dual-sam] [--dual-sam-min-match 6] "
                   "[--dual-sam-max-k 64] [--no-mxf4-prefill] [--no-prefix-cache] [--prefix-cache-gb 0] "
                   "[--snap-dir PATH] [--snap-min-tokens 1024] [--max-slots 1] [--max-queued 1024] [--device 0]\n";
      return 0;
    }
  }
  if (opt.device_id == 0) {
    if (const char* env_dev = std::getenv("BLACKFOLD_DEVICE"); env_dev && *env_dev) {
      opt.device_id = std::atoi(env_dev);
    }
  }

  if ((opt.spec_mode == "dflash" && (opt.arch == "dsv41" || opt.arch == "inkling2")) ||
      (opt.spec_mode == "dspark" && (opt.arch == "glm5" || opt.arch == "qwen4"))) {
    std::cerr << "blackfold-worker: --spec " << opt.spec_mode
              << " is not compatible with --arch " << opt.arch << "\n";
    return 2;
  }

  if (opt.plan_mem && opt.model_dir.empty()) {
    std::cerr << "blackfold-worker: --plan-mem requires --model DIR\n";
    return 2;
  }

  if (!opt.model_dir.empty() && (opt.plan_mem || opt.strict_mem)) {
    bf::MemoryPlanRequest mreq;
    (void)bf::parse_plan_arch(opt.arch, mreq.arch);
    const bool spec_no_draft = (opt.spec_mode == "none" || opt.spec_mode == "copy");
    mreq.model_dir = opt.model_dir;
    mreq.cache_dir = opt.cache_dir;
    mreq.drafter_dir = spec_no_draft ? std::string() : opt.drafter_dir;
    mreq.tp_world = static_cast<int>(opt.tp_world > 0 ? opt.tp_world : (opt.arch == "glm5" || opt.arch == "dsv41" ? 2u : 1u));
    mreq.tp_rank = static_cast<int>(opt.tp_rank);
    if (opt.arch == "dsv41") {
      mreq.max_ctx = static_cast<int>(opt.pool_cap);
    } else if (opt.max_ctx_explicit) {
      mreq.max_ctx = opt.max_ctx;
    } else if (opt.arch == "glm5") {
      mreq.max_ctx = 1048576;
    } else if (opt.arch == "inkling2") {
      mreq.max_ctx = 32768;
    } else {
      mreq.max_ctx = opt.max_ctx;
    }
    mreq.max_slots = opt.max_slots > 0 ? opt.max_slots : (opt.arch == "inkling2" && mreq.tp_world == 1 ? 4 : 1);
    mreq.kv_quant = (opt.kv_quant_mode == 0) ? bf::PlanKvQuant::Bf16
                    : (opt.kv_quant_mode == 1) ? bf::PlanKvQuant::Fp8
                    : (opt.kv_quant_mode == 2) ? bf::PlanKvQuant::Q4
                                               : bf::PlanKvQuant::Auto;
    mreq.w4a16_dense = opt.w4a16_dense;
    mreq.w8a16_dense = opt.w8a16_dense;
    mreq.q8_attn = opt.q8_attn;
    mreq.load_vision = opt.use_vision && opt.enable_vision;
    mreq.load_drafter = !spec_no_draft &&
                        ((opt.arch == "dsv41" || opt.arch == "inkling2") ? opt.use_dspark
                                                                         : !opt.drafter_dir.empty());
    const bf::MemoryPlanResult mres = bf::plan_model_memory(mreq);
    std::cerr << mres.format_human_report();
    if (opt.plan_mem) {
      return mres.fits ? 0 : 1;
    }
    if (opt.strict_mem && !mres.fits) {
      std::cerr << "blackfold-worker: aborting before GPU allocation (--strict-mem)\n";
      return 1;
    }
  }

  bf::pin_to_gb10_pcores(true);
  raise_nofile();

  bool engine_ready = false;
#ifdef BLACKFOLD_HAS_ENGINE
  if (!opt.model_dir.empty()) {
    if (!load_engine(opt)) return 1;
    engine_ready = true;
#ifdef BLACKFOLD_HAS_CUDA
    if (gpu().is_dsv41 && opt.tp_rank != 0) {
      std::string err;
      std::cerr << "blackfold-worker dsv41 rank " << opt.tp_rank << " entering follower loop\n";
      if (!gpu().dsv41_engine.run_follower_loop(err)) {
        if (g_stop.load(std::memory_order_acquire)) {
          std::cerr << "blackfold-worker dsv41 follower exiting cleanly on stop signal\n";
          return 0;
        }
        std::cerr << "blackfold-worker dsv41 follower stopped: " << err << "\n";
        return 1;
      }
      return 0;
    }
    if (gpu().is_inkling2 && opt.tp_rank != 0) {
      std::string err;
      std::cerr << "blackfold-worker inkling2 rank " << opt.tp_rank << " entering follower loop\n";
      if (!gpu().inkling2_engine.run_follower_loop(err)) {
        if (g_stop.load(std::memory_order_acquire)) {
          std::cerr << "blackfold-worker inkling2 follower exiting cleanly on stop signal\n";
          return 0;
        }
        std::cerr << "blackfold-worker inkling2 follower stopped: " << err << "\n";
        return 1;
      }
      return 0;
    }
    if (gpu().is_glm5 && opt.tp_rank != 0) {
      std::string err;
      std::cerr << "blackfold-worker glm5 rank " << opt.tp_rank << " entering follower loop\n";
      if (!gpu().glm5_engine.run_follower_loop(err)) {
        if (g_stop.load(std::memory_order_acquire)) {
          std::cerr << "blackfold-worker glm5 follower exiting cleanly on stop signal\n";
          return 0;
        }
        std::cerr << "blackfold-worker glm5 follower stopped: " << err << "\n";
        return 1;
      }
      return 0;
    }
#endif
  }
#else
  if (!opt.model_dir.empty()) {
    std::cerr << "blackfold-worker: built without CUDA/XPU engine; --model ignored, M0 fixture mode\n";
  }
#endif

  bf::TcpListener listener;
  if (!listener.bind_and_listen(opt.bind_host, opt.port)) {
    std::cerr << "blackfold-worker: failed to bind " << opt.bind_host << ":" << opt.port << "\n";
    return 1;
  }
  std::cerr << "blackfold-worker " << (engine_ready ? "M3" : "M0") << " listening on "
            << opt.bind_host << ":" << listener.bound_port() << " (bf_transport v"
            << static_cast<int>(bf::kWireVersion) << ")\n";

  bf::TcpTuneOptions accept_opts{};
  accept_opts.io_timeout_ms = 0;  // persistent pooled router connections may sit idle between requests
  while (!g_stop.load(std::memory_order_acquire)) {
    bf::TcpTransport conn = listener.accept(accept_opts);
    if (!conn.is_open()) {
      if (g_stop.load(std::memory_order_acquire)) break;
      continue;
    }
    try {
      std::thread(serve_router_conn, std::move(conn)).detach();
    } catch (const std::exception&) {
      conn.close();
    }
  }
#ifdef BLACKFOLD_HAS_ENGINE
  if (gpu().session_pool) {
    gpu().session_pool->stop();
  }
#ifdef BLACKFOLD_HAS_CUDA
  if (gpu().is_dsv41) gpu().dsv41_engine.send_shutdown();
  if (gpu().is_inkling2) gpu().inkling2_engine.send_shutdown();
  if (gpu().is_glm5) gpu().glm5_engine.send_shutdown();
#endif
#endif
  return 0;
}
