#include "blackfold/dual_sam.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace bf {
namespace {

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
  uint64_t h = kFnvOffsetBasis;
  auto mix = [&](uint32_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= kFnvPrime;
  };
  mix(static_cast<uint32_t>(a));
  mix(static_cast<uint32_t>(b));
  mix(static_cast<uint32_t>(c));
  mix(static_cast<uint32_t>(d));
  return h;
}

// O(1) sampled fingerprint over at most 64 tokens (head 16 + 1/3 16 + 2/3 16 + tail 16 + len).
inline uint64_t sample_fingerprint(const int32_t* data, size_t len) noexcept {
  uint64_t h = kFnvOffsetBasis ^ static_cast<uint64_t>(len);
  h *= kFnvPrime;
  auto mix_range = [&](size_t start, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(data[start + i]));
      h *= kFnvPrime;
    }
  };
  if (len <= 64) {
    mix_range(0, len);
  } else {
    mix_range(0, 16);
    mix_range(len / 3, 16);
    mix_range((len * 2) / 3, 16);
    mix_range(len - 16, 16);
  }
  return h;
}

inline bool fast_windows_equal(const int32_t* a, const int32_t* b, size_t len) noexcept {
  if (len <= 64) {
    return len == 0 || std::memcmp(a, b, len * sizeof(int32_t)) == 0;
  }
  return std::memcmp(a, b, 16 * sizeof(int32_t)) == 0 &&
         std::memcmp(a + len / 3, b + len / 3, 16 * sizeof(int32_t)) == 0 &&
         std::memcmp(a + (len * 2) / 3, b + (len * 2) / 3, 16 * sizeof(int32_t)) == 0 &&
         std::memcmp(a + len - 16, b + len - 16, 16 * sizeof(int32_t)) == 0;
}

}  // namespace

void DualSamDrafter::SlotState::clear() {
  toks.clear();
  prev_same.clear();
  head4.clear();
  last_bound = 0;
  prefix_fingerprint = 0;
}

void DualSamDrafter::SlotState::append_range(const int32_t* src, size_t target_len) {
  const size_t start = toks.size();
  if (target_len <= start) {
    return;
  }
  if (target_len > toks.capacity()) {
    const size_t new_cap = std::max(target_len + 4096, toks.capacity() * 2);
    toks.reserve(new_cap);
    prev_same.reserve(new_cap);
  }
  toks.resize(target_len);
  prev_same.resize(target_len, -1);
  std::memcpy(toks.data() + start, src + start, (target_len - start) * sizeof(int32_t));

  if (start == 0 && target_len > 16) {
    head4.reserve(target_len + 4096);
  }

  const size_t i0 = std::max<size_t>(3, start);
  for (size_t i = i0; i < target_len; ++i) {
    const uint64_t k = hash4(toks[i - 3], toks[i - 2], toks[i - 1], toks[i]);
    auto [it, inserted] = head4.emplace(k, static_cast<int32_t>(i));
    if (inserted) {
      prev_same[i] = -1;
    } else {
      prev_same[i] = it->second;
      it->second = static_cast<int32_t>(i);
    }
  }
  prefix_fingerprint = sample_fingerprint(toks.data(), toks.size());
}

void DualSamDrafter::SlotState::sync_exact(const int32_t* src, int32_t target_len, int32_t bound) {
  const size_t want = static_cast<size_t>(target_len);
  const size_t cur = toks.size();

  bool is_prefix = (cur <= want);
  if (is_prefix && cur > 0) {
    if (std::memcmp(toks.data(), src, cur * sizeof(int32_t)) != 0) {
      is_prefix = false;
    }
  }
  if (!is_prefix) {
    clear();
  }
  append_range(src, want);
  last_bound = bound;
}

void DualSamDrafter::SlotState::sync_fast(const int32_t* hist, int32_t target_len, int32_t bound) {
  const size_t want = static_cast<size_t>(target_len);
  const size_t cur = toks.size();

  // O(1) hot-path check: when already indexed to the same bound/length, validate only
  // O(1) boundary/sampled windows + fingerprint (zero full-history memcmp!).
  if (cur > 0 && cur == want && bound > 0 && last_bound == bound) {
    if (sample_fingerprint(hist, cur) == prefix_fingerprint &&
        fast_windows_equal(toks.data(), hist, cur)) {
      return;
    }
    clear();
    append_range(hist, want);
    last_bound = bound;
    return;
  }

  bool is_prefix = (cur <= want);
  if (is_prefix && cur > 0) {
    if (sample_fingerprint(hist, cur) != prefix_fingerprint ||
        !fast_windows_equal(toks.data(), hist, cur)) {
      is_prefix = false;
    }
  }
  if (!is_prefix) {
    clear();
  }
  append_range(hist, want);
  last_bound = bound;
}

void DualSamDrafter::clear(int slot) {
  if (slot >= 0 && slot < kMaxSlots) {
    slots_[static_cast<size_t>(slot)].clear();
  }
}

void DualSamDrafter::clear_all() {
  for (auto& s : slots_) {
    s.clear();
  }
}

int32_t DualSamDrafter::indexed_length(int slot) const noexcept {
  if (slot < 0 || slot >= kMaxSlots) {
    return 0;
  }
  return static_cast<int32_t>(slots_[static_cast<size_t>(slot)].toks.size());
}

void DualSamDrafter::index_prompt(int slot, const int32_t* prompt, int32_t prompt_len) {
  if (slot < 0 || slot >= kMaxSlots) {
    return;
  }
  SlotState& s = slots_[static_cast<size_t>(slot)];
  if (prompt == nullptr || prompt_len <= 0 ||
      prompt_len == std::numeric_limits<int32_t>::max()) {
    s.clear();
    return;
  }
  s.sync_exact(prompt, prompt_len, prompt_len);
}

int32_t DualSamDrafter::query_from_tail(int slot,
                                        const int32_t* hist,
                                        int32_t hist_len,
                                        int32_t min_match,
                                        int32_t max_match,
                                        int32_t req_k,
                                        int32_t prompt_bound,
                                        int32_t* out_draft,
                                        DualSamQueryResult* out_res) const {
  if (out_res != nullptr) {
    *out_res = DualSamQueryResult{};
  }
  if (slot < 0 || slot >= kMaxSlots || hist == nullptr || out_draft == nullptr ||
      hist_len < 4 || req_k <= 0 ||
      hist_len == std::numeric_limits<int32_t>::max()) {
    return 0;
  }

  const int32_t eff_min = std::max<int32_t>(min_match, 4);
  const int32_t cap_match =
      (max_match > 0) ? max_match : std::max<int32_t>(64, eff_min);
  if (cap_match < eff_min) {
    return 0;
  }

  const SlotState& s = slots_[static_cast<size_t>(slot)];
  const int32_t indexed_len = static_cast<int32_t>(s.toks.size());
  if (indexed_len <= 3) {
    return 0;
  }

  const int32_t end_i = hist_len - 1;
  // Anti-loop guard: when prompt_bound > 0, restrict candidate match end positions
  // and continuation tokens strictly to indices < min(end_i, prompt_bound, indexed_len).
  const int32_t limit_pos =
      (prompt_bound > 0) ? std::min({end_i, prompt_bound, indexed_len})
                         : std::min(end_i, indexed_len);
  if (limit_pos <= 3) {
    return 0;
  }

  const uint64_t qk = hash4(hist[end_i - 3], hist[end_i - 2], hist[end_i - 1], hist[end_i]);
  const auto it = s.head4.find(qk);
  if (it == s.head4.end()) {
    return 0;
  }

  int32_t best_ml = 0;
  int32_t best_pos = -1;
  int32_t best_avail = 0;
  int32_t match_cnt = 0;

  // Walk reverse chain from newest occurrence backward with hard hop cap (kMaxScan)
  // to guarantee bounded < 20 us worst-case latency even on repetitive 1M+ token inputs.
  int32_t hops = 0;
  for (int32_t p = it->second; p >= 3 && hops < kMaxScan;
       p = s.prev_same[static_cast<size_t>(p)], ++hops) {
    if (p >= limit_pos) {
      continue;
    }
    // Verify exact 4-gram match (guard against 64-bit hash collisions).
    if (s.toks[static_cast<size_t>(p)] != hist[end_i] ||
        s.toks[static_cast<size_t>(p - 1)] != hist[end_i - 1] ||
        s.toks[static_cast<size_t>(p - 2)] != hist[end_i - 2] ||
        s.toks[static_cast<size_t>(p - 3)] != hist[end_i - 3]) {
      continue;
    }

    const int32_t avail = limit_pos - p - 1;
    if (avail < 1) {
      continue;
    }

    int32_t ml = 4;
    const int32_t max_back = std::min({cap_match, p + 1, end_i + 1});
    while (ml < max_back && s.toks[static_cast<size_t>(p - ml)] == hist[end_i - ml]) {
      ++ml;
    }

    ++match_cnt;
    const bool better =
        (ml > best_ml) ||
        (ml == best_ml && best_avail < req_k && avail > best_avail);
    if (better) {
      best_ml = ml;
      best_pos = p;
      best_avail = avail;
    }
  }

  if (best_ml < eff_min || best_pos < 0) {
    return 0;
  }

  const int32_t copy_n = std::min(req_k, best_avail);
  for (int32_t i = 0; i < copy_n; ++i) {
    out_draft[i] = s.toks[static_cast<size_t>(best_pos + 1 + i)];
  }

  if (out_res != nullptr) {
    out_res->match_len = best_ml;
    out_res->match_cnt = match_cnt;
    out_res->source = (prompt_bound > 0) ? 0 : 1;
    out_res->avail_len = best_avail;
    out_res->recommended_k = copy_n;
  }
  return copy_n;
}

int32_t DualSamDrafter::query_and_update(int slot,
                                         const int32_t* hist,
                                         int32_t hist_len,
                                         int32_t min_match,
                                         int32_t max_match,
                                         int32_t req_k,
                                         int32_t prompt_bound,
                                         int32_t* out_draft,
                                         DualSamQueryResult* out_res) {
  if (out_res != nullptr) {
    *out_res = DualSamQueryResult{};
  }
  if (slot < 0 || slot >= kMaxSlots || hist == nullptr || out_draft == nullptr ||
      hist_len < 4 || req_k <= 0 ||
      hist_len == std::numeric_limits<int32_t>::max()) {
    return 0;
  }

  const int32_t eff_min = std::max<int32_t>(min_match, 4);
  const int32_t cap_match =
      (max_match > 0) ? max_match : std::max<int32_t>(64, eff_min);
  if (cap_match < eff_min) {
    return 0;
  }

  // When prompt_bound > 0, index strictly [0, min(hist_len, prompt_bound)) so generated tokens
  // never pollute head4/prev_same or starve kMaxScan!
  const int32_t index_target =
      (prompt_bound > 0) ? std::min(hist_len, prompt_bound) : hist_len;
  SlotState& s = slots_[static_cast<size_t>(slot)];
  s.sync_fast(hist, index_target, prompt_bound);

  return query_from_tail(slot, hist, hist_len, min_match, max_match, req_k, prompt_bound,
                         out_draft, out_res);
}

}  // namespace bf
