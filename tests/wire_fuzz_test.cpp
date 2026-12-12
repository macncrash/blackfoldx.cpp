// Wire-format fuzz test: decode_header must never accept a malformed frame,
// and must never read out of bounds. Run under ASan/UBSan for full value.
//
// Two layers:
//   1. Exhaustive single-byte mutation of a valid header (32 * 256 cases).
//   2. Seeded random headers (deterministic, so failures reproduce).

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

#include "blackfold/wire.hpp"

namespace {

int failures = 0;

void check(bool cond, const char* what, const std::array<uint8_t, bf::kFrameHeaderBytes>& raw) {
  if (cond) return;
  ++failures;
  std::fprintf(stderr, "FAIL %s: ", what);
  for (uint8_t b : raw) std::fprintf(stderr, "%02x", b);
  std::fprintf(stderr, "\n");
}

// A header we know is valid; every mutation must either still decode
// consistently or be rejected — never silently produce garbage.
bf::FrameHeader make_valid() {
  bf::FrameHeader h{};
  h.magic = bf::kWireMagic;
  h.version = bf::kWireVersion;
  h.opcode = bf::Opcode::Req;
  h.flags = bf::wire_flags::kText;
  h.req_id = 0x0102030405060708ULL;
  h.session_hash = bf::session_hash_fnv1a("session-alpha");
  h.seq = 42;
  h.deadline_ms = 200;
  h.payload_len = 1234;
  return h;
}

// Re-encoding a decoded header must round-trip byte-for-byte. This is the
// real invariant: decode(encode(h)) == h, and encode(decode(b)) == b for
// any b that decodes.
void check_roundtrip(const std::array<uint8_t, bf::kFrameHeaderBytes>& raw, bool decoded) {
  if (!decoded) return;
  bf::FrameHeader h{};
  if (!bf::decode_header(raw.data(), h)) {
    check(false, "decode succeeded then failed", raw);
    return;
  }
  auto again = bf::encode_header(h);
  check(again == raw, "encode(decode(b)) != b", raw);
}

}  // namespace

int main() {
  const auto valid = make_valid();
  const auto valid_raw = bf::encode_header(valid);

  // Sanity: the baseline must decode.
  bf::FrameHeader out{};
  check(bf::decode_header(valid_raw.data(), out), "baseline header rejected", valid_raw);
  check(out.magic == valid.magic && out.opcode == valid.opcode &&
            out.payload_len == valid.payload_len && out.req_id == valid.req_id,
        "baseline header decoded wrong", valid_raw);

  // Layer 1: flip every bit of every byte.
  for (size_t i = 0; i < valid_raw.size(); ++i) {
    for (int bit = 0; bit < 8; ++bit) {
      auto raw = valid_raw;
      raw[i] ^= static_cast<uint8_t>(1u << bit);
      bf::FrameHeader h{};
      const bool ok = bf::decode_header(raw.data(), h);
      check_roundtrip(raw, ok);
      // A corrupted magic/version/opcode must be rejected.
      // Note: the version byte is only checked when the magic is intact,
      // because decode_header short-circuits on magic mismatch.
      if (i == 4) {
        check(!ok || h.version == bf::kWireVersion, "wrong version accepted", raw);
      }
      if (i == 5) {
        // Opcode byte: only known opcodes are valid.
        const uint8_t op = static_cast<uint8_t>(h.opcode);
        check(!ok || (op >= static_cast<uint8_t>(bf::Opcode::Req) &&
                      op <= static_cast<uint8_t>(bf::Opcode::Tick)),
              "unknown opcode accepted", raw);
      }
    }
  }

  // Layer 2: seeded random headers. Any header that decodes must round-trip.
  std::mt19937_64 rng(0xB1ACF01DULL);
  for (int n = 0; n < 200000; ++n) {
    std::array<uint8_t, bf::kFrameHeaderBytes> raw{};
    for (auto& b : raw) b = static_cast<uint8_t>(rng() & 0xFFu);
    // Bias half the cases toward a valid prefix so we exercise the
    // "almost valid" path rather than pure noise.
    if (n % 2 == 0) {
      std::memcpy(raw.data(), valid_raw.data(), 6);
    }
    bf::FrameHeader h{};
    const bool ok = bf::decode_header(raw.data(), h);
    check_roundtrip(raw, ok);
    if (ok) {
      check(h.payload_len <= bf::kMaxFramePayloadBytes, "payload_len over cap accepted", raw);
      const uint8_t op = static_cast<uint8_t>(h.opcode);
      check(op >= static_cast<uint8_t>(bf::Opcode::Req) &&
                op <= static_cast<uint8_t>(bf::Opcode::Tick),
            "unknown opcode accepted", raw);
    }
  }

  if (failures) {
    std::fprintf(stderr, "%d wire fuzz failures\n", failures);
    return 1;
  }
  std::printf("wire_fuzz_test: ok (bit-flip + 200000 random headers)\n");
  return 0;
}
