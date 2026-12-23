#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace bf {

inline constexpr uint32_t kWireMagic = 0x42464C44u;  // "BFLD"
inline constexpr uint8_t kWireVersion = 1u;
inline constexpr size_t kFrameHeaderBytes = 32u;
inline constexpr uint32_t kMaxFramePayloadBytes = 16u * 1024u * 1024u;  // 16 MiB cap

enum class Opcode : uint8_t {
  Req = 1,
  Token = 2,
  Eos = 3,
  Cancel = 4,
  Heartbeat = 5,
  Err = 6,
  Tick = 7,
};

namespace wire_flags {
inline constexpr uint16_t kNone = 0u;
inline constexpr uint16_t kEos = 1u << 0;
inline constexpr uint16_t kCancel = 1u << 1;
inline constexpr uint16_t kHeartbeat = 1u << 2;
inline constexpr uint16_t kDelta = 1u << 3;      // Suffix-only turn reusing resident KV/GDN
inline constexpr uint16_t kText = 1u << 4;       // Payload is UTF-8 text (else packed u32 IDs)
inline constexpr uint16_t kReasoning = 1u << 5;  // Reasoning/thinking token delta
inline constexpr uint16_t kSampling = 1u << 6;        // Req payload prefixed with 24B SamplingWireHeader
inline constexpr uint16_t kSteering = 1u << 7;        // Req payload prefixed with 8B SteeringWireHeader (after Sampling)
inline constexpr uint16_t kPromptLogprobs = 1u << 8;  // Prompt teacher-forced logprobs mode / float32 payload
inline constexpr uint16_t kIgnoreEos = 1u << 9;       // Do not terminate generation on EOS/stop tokens
inline constexpr uint16_t kTokenize = 1u << 10;       // Tokenize UTF-8 text via worker BPE into u32 IDs
}  // namespace wire_flags

// Fixed 32-byte little-endian frame header.
struct FrameHeader {
  uint32_t magic = kWireMagic;
  uint8_t version = kWireVersion;
  Opcode opcode = Opcode::Req;
  uint16_t flags = wire_flags::kNone;
  uint64_t req_id = 0;
  uint32_t session_hash = 0;
  uint32_t seq = 0;
  uint32_t deadline_ms = 0;
  uint32_t payload_len = 0;
};

static_assert(sizeof(FrameHeader) == kFrameHeaderBytes, "FrameHeader must be 32 bytes");

inline void write_u16_le(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void write_u64_le(uint8_t* p, uint64_t v) noexcept {
  for (int i = 0; i < 8; ++i) {
    p[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
  }
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(p[i]) << (i * 8);
  }
  return v;
}

inline std::array<uint8_t, kFrameHeaderBytes> encode_header(const FrameHeader& h) noexcept {
  std::array<uint8_t, kFrameHeaderBytes> out{};
  write_u32_le(out.data() + 0, h.magic);
  out[4] = h.version;
  out[5] = static_cast<uint8_t>(h.opcode);
  write_u16_le(out.data() + 6, h.flags);
  write_u64_le(out.data() + 8, h.req_id);
  write_u32_le(out.data() + 16, h.session_hash);
  write_u32_le(out.data() + 20, h.seq);
  write_u32_le(out.data() + 24, h.deadline_ms);
  write_u32_le(out.data() + 28, h.payload_len);
  return out;
}

inline bool decode_header(const uint8_t* bytes, FrameHeader& out) noexcept {
  out.magic = read_u32_le(bytes + 0);
  out.version = bytes[4];
  out.opcode = static_cast<Opcode>(bytes[5]);
  out.flags = read_u16_le(bytes + 6);
  out.req_id = read_u64_le(bytes + 8);
  out.session_hash = read_u32_le(bytes + 16);
  out.seq = read_u32_le(bytes + 20);
  out.deadline_ms = read_u32_le(bytes + 24);
  out.payload_len = read_u32_le(bytes + 28);
  if (out.magic != kWireMagic || out.version != kWireVersion) return false;
  if (out.payload_len > kMaxFramePayloadBytes) return false;
  uint8_t op = static_cast<uint8_t>(out.opcode);
  return op >= static_cast<uint8_t>(Opcode::Req) && op <= static_cast<uint8_t>(Opcode::Tick);
}

inline constexpr size_t kSamplingHeaderBytes = 24u;

// Optional 24-byte little-endian sampling parameters prefix on Opcode::Req
// when wire_flags::kSampling is set. Followed immediately by text/token payload.
struct SamplingWireHeader {
  float temperature = 0.0f;       // <= 0.0f means greedy
  float top_p = 1.0f;             // (0, 1]
  int32_t top_k = 0;              // <= 0 means disabled
  float presence_penalty = 0.0f;  // 0.0f means disabled
  uint64_t seed = 0;              // 0 means default/deterministic
};

static_assert(sizeof(float) == 4, "IEEE-754 32-bit float required");

inline void write_f32_le(uint8_t* p, float v) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  write_u32_le(p, bits);
}

inline float read_f32_le(const uint8_t* p) noexcept {
  const uint32_t bits = read_u32_le(p);
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline std::array<uint8_t, kSamplingHeaderBytes> encode_sampling_header(
    const SamplingWireHeader& s) noexcept {
  std::array<uint8_t, kSamplingHeaderBytes> out{};
  write_f32_le(out.data() + 0, s.temperature);
  write_f32_le(out.data() + 4, s.top_p);
  write_u32_le(out.data() + 8, static_cast<uint32_t>(s.top_k));
  write_f32_le(out.data() + 12, s.presence_penalty);
  write_u64_le(out.data() + 16, s.seed);
  return out;
}

inline bool decode_sampling_header(const uint8_t* bytes, size_t len,
                                   SamplingWireHeader& out) noexcept {
  if (bytes == nullptr || len < kSamplingHeaderBytes) return false;
  float temp = read_f32_le(bytes + 0);
  if (!std::isfinite(temp) || temp <= 0.0f) {
    temp = 0.0f;
  } else if (temp > 10.0f) {
    temp = 10.0f;
  }

  float top_p = read_f32_le(bytes + 4);
  if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) {
    top_p = 1.0f;
  }

  int32_t top_k = static_cast<int32_t>(read_u32_le(bytes + 8));
  if (top_k < 0) top_k = 0;

  float pp = read_f32_le(bytes + 12);
  if (!std::isfinite(pp)) {
    pp = 0.0f;
  } else if (pp < -2.0f) {
    pp = -2.0f;
  } else if (pp > 2.0f) {
    pp = 2.0f;
  }

  const uint64_t seed = read_u64_le(bytes + 16);

  out.temperature = temp;
  out.top_p = top_p;
  out.top_k = top_k;
  out.presence_penalty = pp;
  out.seed = seed;
  return true;
}

inline constexpr size_t kSteeringHeaderBytes = 8u;

// Optional 8-byte little-endian per-request steering header on Opcode::Req when
// wire_flags::kSteering is set (placed immediately after SamplingWireHeader if kSampling is also set).
// Zero weight duplication: scale == 0.0f produces bit-exact stock model output.
struct SteeringWireHeader {
  float scale = 0.0f;       // multiplier applied to loaded steering vector (0.0 = stock)
  uint32_t profile_id = 0;  // optional steering profile selector (0 = default loaded vector)
};

inline std::array<uint8_t, kSteeringHeaderBytes> encode_steering_header(
    const SteeringWireHeader& s) noexcept {
  std::array<uint8_t, kSteeringHeaderBytes> out{};
  write_f32_le(out.data() + 0, s.scale);
  write_u32_le(out.data() + 4, s.profile_id);
  return out;
}

inline bool decode_steering_header(const uint8_t* bytes, size_t len,
                                   SteeringWireHeader& out) noexcept {
  if (bytes == nullptr || len < kSteeringHeaderBytes) return false;
  const float scale = read_f32_le(bytes + 0);
  if (!std::isfinite(scale)) return false;
  out.scale = (scale < -64.0f) ? -64.0f : ((scale > 64.0f) ? 64.0f : scale);
  out.profile_id = read_u32_le(bytes + 4);
  return true;
}

inline constexpr size_t kEosStatsBytes = 12u;

// Optional 12-byte little-endian token usage payload on Opcode::Eos.
// Backward-compatible with legacy 0-byte Opcode::Eos frames.
struct EosStatsWirePayload {
  uint32_t prompt_tokens = 0;
  uint32_t cached_tokens = 0;
  uint32_t completion_tokens = 0;
};

inline std::array<uint8_t, kEosStatsBytes> encode_eos_stats(
    const EosStatsWirePayload& s) noexcept {
  std::array<uint8_t, kEosStatsBytes> out{};
  write_u32_le(out.data() + 0, s.prompt_tokens);
  write_u32_le(out.data() + 4, s.cached_tokens);
  write_u32_le(out.data() + 8, s.completion_tokens);
  return out;
}

inline bool decode_eos_stats(const uint8_t* bytes, size_t len,
                             EosStatsWirePayload& out) noexcept {
  if (bytes == nullptr || len < kEosStatsBytes) return false;
  out.prompt_tokens = read_u32_le(bytes + 0);
  out.cached_tokens = read_u32_le(bytes + 4);
  out.completion_tokens = read_u32_le(bytes + 8);
  return true;
}

// Fast 32-bit FNV-1a session affinity hash (O(1) owner = (n == 1) ? 0 : hash % n).
inline uint32_t session_hash_fnv1a(std::string_view key) noexcept {
  uint32_t h = 2166136261u;
  for (unsigned char c : key) {
    h ^= c;
    h *= 16777619u;
  }
  return h == 0 ? 1u : h;
}

inline size_t pick_worker(uint32_t session_hash, size_t worker_count) noexcept {
  if (worker_count <= 1) return 0;
  return static_cast<size_t>(session_hash % worker_count);
}

inline uint64_t steady_now_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

}  // namespace bf
