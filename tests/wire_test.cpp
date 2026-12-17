#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "blackfold/qwen4_config.hpp"
#include "blackfold/wire.hpp"

#define BF_CHECK(cond)                                                          \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__,   \
                   #cond);                                                      \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

int main() {
  // 1. Round-trip 32-byte wire header.
  bf::FrameHeader h{};
  h.opcode = bf::Opcode::Req;
  h.flags = bf::wire_flags::kDelta | bf::wire_flags::kText;
  h.req_id = 0x0102030405060708ULL;
  h.session_hash = bf::session_hash_fnv1a("session-alpha");
  h.seq = 42;
  h.deadline_ms = 200;
  h.payload_len = 1234;

  auto raw = bf::encode_header(h);
  bf::FrameHeader out{};
  BF_CHECK(bf::decode_header(raw.data(), out));
  BF_CHECK(out.magic == bf::kWireMagic);
  BF_CHECK(out.version == bf::kWireVersion);
  BF_CHECK(out.opcode == bf::Opcode::Req);
  BF_CHECK(out.flags == h.flags);
  BF_CHECK(out.req_id == h.req_id);
  BF_CHECK(out.session_hash == h.session_hash);
  BF_CHECK(out.seq == h.seq);
  BF_CHECK(out.deadline_ms == h.deadline_ms);
  BF_CHECK(out.payload_len == h.payload_len);

  // 2. Reject bad magic & oversized payload.
  auto bad = raw;
  bad[0] ^= 0xFFu;
  BF_CHECK(!bf::decode_header(bad.data(), out));

  bf::FrameHeader big = h;
  big.payload_len = bf::kMaxFramePayloadBytes + 1;
  auto big_raw = bf::encode_header(big);
  BF_CHECK(!bf::decode_header(big_raw.data(), out));

  // 3. Sticky worker routing (N=1 -> 0, N=2 -> deterministic even/odd).
  BF_CHECK(bf::pick_worker(h.session_hash, 1) == 0);
  size_t w0 = bf::pick_worker(h.session_hash, 2);
  BF_CHECK(w0 == 0 || w0 == 1);
  BF_CHECK(bf::pick_worker(h.session_hash, 2) == w0);

  // 4. Qwen4-35B-A3B geometry sanity.
  uint32_t gdn = 0, qsa = 0, ple = 0;
  for (uint32_t l = 0; l < bf::Qwen4_35B_A3B_Config::kNumLayers; ++l) {
    if (bf::Qwen4_35B_A3B_Config::layer_mixer(l) == bf::LayerMixer::GatedDeltaNet) ++gdn;
    else ++qsa;
    if (bf::Qwen4_35B_A3B_Config::has_ple(l)) ++ple;
  }
  BF_CHECK(gdn == 30 && qsa == 10 && ple == 1);
  BF_CHECK(bf::Qwen4_35B_A3B_Config::gdn_state_bytes() == 30ull * 32 * 128 * 128 * 4);

  // 5. Optional SteeringWireHeader round-trip, clamping, and NaN rejection.
  bf::SteeringWireHeader st_in{1.5f, 7u};
  auto st_raw = bf::encode_steering_header(st_in);
  bf::SteeringWireHeader st_out{};
  BF_CHECK(bf::decode_steering_header(st_raw.data(), st_raw.size(), st_out));
  BF_CHECK(st_out.scale == 1.5f && st_out.profile_id == 7u);
  bf::SteeringWireHeader st_big{999.0f, 1u};
  auto st_big_raw = bf::encode_steering_header(st_big);
  BF_CHECK(bf::decode_steering_header(st_big_raw.data(), st_big_raw.size(), st_out));
  BF_CHECK(st_out.scale == 64.0f);
  bf::SteeringWireHeader st_nan{std::nanf(""), 0u};
  auto st_nan_raw = bf::encode_steering_header(st_nan);
  BF_CHECK(!bf::decode_steering_header(st_nan_raw.data(), st_nan_raw.size(), st_out));

  std::printf("wire_test: PASS (header=%zuB, gdn_state=%.2f MiB)\n",
              bf::kFrameHeaderBytes,
              static_cast<double>(bf::Qwen4_35B_A3B_Config::gdn_state_bytes()) / (1024.0 * 1024.0));
  return 0;
}
