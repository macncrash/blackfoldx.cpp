#include "blackfold/kv_prefix_cache.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

namespace {

struct FakeRecurrentState {
  uint64_t hash = 0;
};

uint64_t advance_state(uint64_t state, const int32_t* tokens, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    state ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 0x9e3779b97f4a7c15ull;
    state = (state << 13) | (state >> 51);
    state *= 0xbf58476d1ce4e5b9ull;
  }
  return state;
}

void test_monotonic_and_stripped_think() {
  bf::KvPrefixTracker<FakeRecurrentState> cache(4);

  // Turn 1: 32-token prompt, generates 8 tokens (say 5 <think> + 3 tool_call)
  std::vector<int32_t> p1(32);
  for (int i = 0; i < 32; ++i) p1[i] = 100 + i;

  auto m1 = cache.match(p1.data(), p1.size(), 1, true, 0);
  CHECK(m1.kind == bf::KvPrefixMatch::Kind::None);
  CHECK(m1.resume_pos == 0);

  const size_t sp1 = bf::KvPrefixTracker<FakeRecurrentState>::pre_tail_pos(p1.size(), 1, 16);
  CHECK(sp1 == 31);
  cache.prepare_write_from(0, 0);
  uint32_t s_sp1 = cache.choose_checkpoint_slot(sp1);
  cache.upsert_checkpoint(s_sp1, sp1, true, 0).payload.hash = advance_state(0, p1.data(), sp1);
  uint32_t s_end1 = cache.choose_checkpoint_slot(p1.size());
  CHECK(s_end1 != s_sp1);
  cache.upsert_checkpoint(s_end1, p1.size(), true, 0).payload.hash =
      advance_state(0, p1.data(), p1.size());

  std::vector<int32_t> live1 = p1;
  for (int i = 0; i < 8; ++i) live1.push_back(500 + i);
  cache.set_live(live1.data(), live1.size(), true, 0);

  // Case A: Exact repeat of Turn 1 prompt -> must hit pre_tail (31), NOT 32!
  auto m_rep = cache.match(p1.data(), p1.size(), 1, true, 0);
  CHECK(m_rep.kind == bf::KvPrefixMatch::Kind::Checkpoint);
  CHECK(m_rep.resume_pos == 31);
  CHECK(m_rep.checkpoint_slot == s_sp1);

  // Case B: Turn 2 keeps Turn 1 output verbatim + appends tool output -> hits LiveInPlace (40)!
  std::vector<int32_t> p2_verbatim = live1;
  p2_verbatim.push_back(900);
  p2_verbatim.push_back(901);
  auto m_live = cache.match(p2_verbatim.data(), p2_verbatim.size(), 1, true, 0);
  CHECK(m_live.kind == bf::KvPrefixMatch::Kind::LiveInPlace);
  CHECK(m_live.resume_pos == 40);

  // Case C: Turn 2 strips <think> after Turn 1 prompt -> diverges at 32 -> hits Checkpoint (32)!
  std::vector<int32_t> p2_stripped = p1;
  p2_stripped.push_back(777);  // stripped thinking token differs from 500
  p2_stripped.push_back(778);
  auto m_strip = cache.match(p2_stripped.data(), p2_stripped.size(), 1, true, 0);
  CHECK(m_strip.kind == bf::KvPrefixMatch::Kind::Checkpoint);
  CHECK(m_strip.resume_pos == 32);
  CHECK(m_strip.checkpoint_slot == s_end1);
  const auto* ck = cache.find_slot(m_strip.checkpoint_slot);
  CHECK(ck != nullptr && ck->payload.hash == advance_state(0, p1.data(), 32));
}

void test_dsv41_even_alignment() {
  bf::KvPrefixTracker<FakeRecurrentState> cache(4);

  // Odd prompt length 35 with align = 2
  std::vector<int32_t> p_odd(35);
  for (int i = 0; i < 35; ++i) p_odd[i] = 10 + i;

  const size_t sp = bf::KvPrefixTracker<FakeRecurrentState>::pre_tail_pos(p_odd.size(), 2, 16);
  CHECK(sp == 34);  // even, leaves 1 tail token
  uint32_t s_sp = cache.choose_checkpoint_slot(sp);
  cache.upsert_checkpoint(s_sp, sp, true, 0);
  cache.set_live(p_odd.data(), 34, true, 0);  // aligned committed live len

  // Exact repeat of length 35 -> hits LiveInPlace at 34 (divisible by 2, < 35)
  auto m = cache.match(p_odd.data(), p_odd.size(), 2, true, 0);
  CHECK(m.resume_pos == 34);
  CHECK((m.resume_pos % 2) == 0);

  // Even prompt length 36 with align = 2 -> pre_tail_pos must be 34 (leaves 2 tail tokens)
  const size_t sp_even = bf::KvPrefixTracker<FakeRecurrentState>::pre_tail_pos(36, 2, 16);
  CHECK(sp_even == 34);
}

void test_branch_eviction_and_multimodal_digest() {
  bf::KvPrefixTracker<FakeRecurrentState> cache(4);

  // Simulate 6 turns growing a session so eviction triggers while preserving the root prefix.
  std::vector<int32_t> seq;
  for (int turn = 0; turn < 6; ++turn) {
    const size_t prev_len = seq.size();
    for (int j = 0; j < 20; ++j) seq.push_back(turn * 100 + j);
    auto m = cache.match(seq.data(), seq.size(), 1, false, 0);
    if (turn == 0) {
      CHECK(m.kind == bf::KvPrefixMatch::Kind::None);
    } else {
      CHECK(m.resume_pos == prev_len);
    }
    cache.prepare_write_from(m.resume_pos, 0);
    uint32_t slot = cache.choose_checkpoint_slot(seq.size());
    cache.upsert_checkpoint(slot, seq.size(), false, 0);
    cache.set_live(seq.data(), seq.size(), false, 0);
  }
  CHECK(cache.checkpoint_count() == 4);

  // Branch back to Turn 1's 20-token system prompt (earliest root checkpoint must have survived!)
  std::vector<int32_t> branched(seq.begin(), seq.begin() + 20);
  branched.push_back(99999);
  auto m_branch = cache.match(branched.data(), branched.size(), 1, false, 0);
  CHECK(m_branch.kind == bf::KvPrefixMatch::Kind::Checkpoint);
  CHECK(m_branch.resume_pos == 20);

  // Writing from 20 must prune all checkpoints strictly > 20!
  cache.prepare_write_from(20, 0);
  CHECK(cache.checkpoint_count() == 1);

  // Drafter gating: non-drafter checkpoint must NOT match when require_drafter=true
  auto m_nodf = cache.match(branched.data(), branched.size(), 1, /*require_drafter=*/true, 0);
  CHECK(m_nodf.kind == bf::KvPrefixMatch::Kind::None);

  // Multimodal digest gating: different image digest must NOT match!
  const uint16_t img_a[4] = {1, 2, 3, 4};
  const uint16_t img_b[4] = {1, 2, 3, 5};
  const uint64_t dig_a = bf::fnv1a_bytes(img_a, sizeof(img_a)) | 1ull;
  const uint64_t dig_b = bf::fnv1a_bytes(img_b, sizeof(img_b)) | 1ull;
  CHECK(dig_a != dig_b);
  cache.clear();
  cache.upsert_checkpoint(0, 20, true, dig_a);
  cache.set_live(branched.data(), 21, true, dig_a);
  auto m_same_img = cache.match(branched.data(), branched.size(), 1, true, dig_a);
  CHECK(m_same_img.kind == bf::KvPrefixMatch::Kind::Checkpoint && m_same_img.resume_pos == 20);
  auto m_diff_img = cache.match(branched.data(), branched.size(), 1, true, dig_b);
  CHECK(m_diff_img.kind == bf::KvPrefixMatch::Kind::None);
}

void test_simulated_bit_exact_state_machine() {
  // End-to-end simulation of append-only KV array + recurrent state across 5 tool turns
  // (including exact repeat, stripped <think>, and verbatim continuation), asserting 100%
  // bit-exact equivalence against cold prefill from token 0.
  bf::KvPrefixTracker<FakeRecurrentState> cache(4);
  std::vector<int32_t> vram_kv;
  uint64_t rec_state = 0;

  auto run_turn = [&](const std::vector<int32_t>& prompt, const std::vector<int32_t>& gen,
                      size_t expected_hit) {
    auto m = cache.match(prompt.data(), prompt.size(), 1, true, 0);
    CHECK(m.resume_pos == expected_hit);
    size_t start = 0;
    if (m.kind == bf::KvPrefixMatch::Kind::LiveInPlace) {
      start = m.resume_pos;
      cache.prepare_write_from(start, 0);
    } else if (m.kind == bf::KvPrefixMatch::Kind::Checkpoint) {
      const auto* ck = cache.find_slot(m.checkpoint_slot);
      CHECK(ck != nullptr);
      rec_state = ck->payload.hash;
      start = m.resume_pos;
      cache.prepare_write_from(start, 0);
    } else {
      rec_state = 0;
      vram_kv.clear();
      cache.prepare_write_from(0, 0);
    }

    // Incremental prefill [start .. prompt.size()) with pre-tail split
    const size_t sp = bf::KvPrefixTracker<FakeRecurrentState>::pre_tail_pos(prompt.size(), 1, 16);
    vram_kv.resize(prompt.size());
    for (size_t i = start; i < prompt.size(); ++i) {
      vram_kv[i] = prompt[i];
      rec_state = advance_state(rec_state, &prompt[i], 1);
      if (sp > start && i + 1 == sp) {
        uint32_t sl = cache.choose_checkpoint_slot(sp);
        cache.upsert_checkpoint(sl, sp, true, 0).payload.hash = rec_state;
      }
    }
    // Verify VRAM KV and recurrent state match a cold prefill from 0!
    CHECK(vram_kv == prompt);
    CHECK(rec_state == advance_state(0, prompt.data(), prompt.size()));

    // Save end-of-prefill checkpoint
    if (prompt.size() >= 16) {
      uint32_t sl = cache.choose_checkpoint_slot(prompt.size());
      cache.upsert_checkpoint(sl, prompt.size(), true, 0).payload.hash = rec_state;
    }

    // Simulate decode appending `gen` tokens
    std::vector<int32_t> live = prompt;
    for (int32_t tok : gen) {
      vram_kv.push_back(tok);
      rec_state = advance_state(rec_state, &tok, 1);
      live.push_back(tok);
    }
    cache.set_live(live.data(), live.size(), true, 0);
  };

  std::vector<int32_t> p1(24);
  for (int i = 0; i < 24; ++i) p1[i] = i + 1;
  run_turn(p1, {200, 201, 202}, /*expected_hit=*/0);

  // Turn 2: exact repeat of p1 -> hits pre_tail (23)
  run_turn(p1, {200, 201, 202}, /*expected_hit=*/23);

  // Turn 3: verbatim continuation of p1 + gen + tool result -> hits LiveInPlace (27)
  std::vector<int32_t> p3 = p1;
  p3.insert(p3.end(), {200, 201, 202, 300, 301, 302, 303});
  run_turn(p3, {400, 401}, /*expected_hit=*/27);

  // Turn 4: stripped <think> after p3 -> hits end-of-prefill checkpoint (31)
  std::vector<int32_t> p4 = p3;
  p4.insert(p4.end(), {499, 500, 501});
  run_turn(p4, {600}, /*expected_hit=*/31);
}

}  // namespace

int main() {
  test_monotonic_and_stripped_think();
  test_dsv41_even_alignment();
  test_branch_eviction_and_multimodal_digest();
  test_simulated_bit_exact_state_machine();
  std::cout << "kv_prefix_cache_test: ALL PASSED\n";
  return 0;
}
