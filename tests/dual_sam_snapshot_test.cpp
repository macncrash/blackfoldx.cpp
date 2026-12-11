#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "blackfold/dual_sam.hpp"
#include "blackfold/prefix_snapshot.hpp"

#define BF_CHECK(cond)                                                        \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, \
                   #cond);                                                    \
      return 1;                                                               \
    }                                                                         \
  } while (0)

namespace {

namespace fs = std::filesystem;

struct TempDir {
  fs::path path;

  explicit TempDir(const char* prefix) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    path = fs::temp_directory_path() /
           (std::string(prefix) + "_" + std::to_string(static_cast<long long>(::getpid())) +
            "_" + std::to_string(now));
    fs::create_directories(path);
  }

  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

bf::SnapshotCompatKey make_default_compat() {
  bf::SnapshotCompatKey k{};
  k.num_layers = 40;
  k.num_qsa_layers = 10;
  k.num_gdn_layers = 30;
  k.vocab_size = 248320;
  k.kv_heads = 2;
  k.head_dim = 256;
  k.idx_dim = 128;
  k.gdn_nv = 32;
  k.gdn_dk = 128;
  k.ple_tail_rows = 4;
  k.ple_width = 2048;
  k.flags = bf::snapshot_flags::kFp8Kv | bf::snapshot_flags::kHasDflash2 |
            bf::snapshot_flags::kW4A16Dense | bf::snapshot_flags::kHasPle;
  k.model_fingerprint = 0xDEADBEEF12345678ULL;
  return k;
}

std::vector<uint8_t> make_pattern(size_t n, uint8_t seed) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = static_cast<uint8_t>((i * 131u + seed * 17u + (i >> 8)) & 0xFFu);
  }
  return v;
}

std::shared_ptr<bf::PrefixStateBlob> make_blob(const std::vector<int32_t>& toks,
                                               uint8_t seed,
                                               size_t gdn_sz = 4096,
                                               size_t gconv_sz = 256,
                                               size_t pconv_sz = 128,
                                               size_t qsa_kv_sz = 2048,
                                               size_t qsa_idx_sz = 512,
                                               size_t df2_sz = 1024) {
  auto b = std::make_shared<bf::PrefixStateBlob>();
  b->tokens = toks;
  b->rope_delta = -7 + static_cast<int32_t>(seed);
  b->ple_hist[0] = 100 + static_cast<int32_t>(seed);
  b->ple_hist[1] = 200 + static_cast<int32_t>(seed);
  b->gdn_state = make_pattern(gdn_sz, static_cast<uint8_t>(seed + 1));
  b->gdn_conv_tail = make_pattern(gconv_sz, static_cast<uint8_t>(seed + 2));
  b->ple_conv_tail = make_pattern(pconv_sz, static_cast<uint8_t>(seed + 3));
  b->qsa_kv = make_pattern(qsa_kv_sz, static_cast<uint8_t>(seed + 4));
  b->qsa_idx_k = make_pattern(qsa_idx_sz, static_cast<uint8_t>(seed + 5));
  b->dflash2_ring = make_pattern(df2_sz, static_cast<uint8_t>(seed + 6));
  return b;
}

bool span_equals(std::span<const uint8_t> s, const std::vector<uint8_t>& v) {
  return s.size() == v.size() &&
         (v.empty() || std::memcmp(s.data(), v.data(), v.size()) == 0);
}

void write_le32_vec(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
  buf[off + 0] = static_cast<uint8_t>(v & 0xFFu);
  buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  buf[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  buf[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_le64_vec(std::vector<uint8_t>& buf, size_t off, uint64_t v) {
  write_le32_vec(buf, off, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
  write_le32_vec(buf, off + 4, static_cast<uint32_t>(v >> 32));
}

std::vector<uint8_t> read_file_bytes(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary | std::ios::ate);
  if (!ifs) return {};
  const auto sz = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> out(static_cast<size_t>(sz));
  if (sz > 0) {
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
  }
  return out;
}

bool write_file_bytes(const fs::path& p, const std::vector<uint8_t>& data) {
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  if (!ofs) return false;
  if (!data.empty()) {
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
  }
  return static_cast<bool>(ofs);
}

// ============================================================================
// Dual-SAM Tests
// ============================================================================

int test_dual_sam_bounds_and_basic() {
  bf::DualSamDrafter sam;
  int32_t draft[16] = {};
  bf::DualSamQueryResult res{};

  // Invalid inputs must return 0 and zero out_res safely.
  res.match_len = 99;
  BF_CHECK(sam.query_and_update(0, nullptr, 10, 4, 64, 4, 0, draft, &res) == 0);
  BF_CHECK(res.match_len == 0 && res.recommended_k == 0);

  const std::vector<int32_t> tiny = {1, 2, 3};
  BF_CHECK(sam.query_and_update(0, tiny.data(), 3, 4, 64, 4, 0, draft, &res) == 0);
  BF_CHECK(sam.query_and_update(-1, tiny.data(), 3, 4, 64, 4, 0, draft, &res) == 0);
  BF_CHECK(sam.query_and_update(bf::DualSamDrafter::kMaxSlots, tiny.data(), 3, 4, 64, 4, 0, draft, &res) == 0);
  BF_CHECK(sam.query_and_update(0, tiny.data(), 4, 4, 64, 0, 0, draft, &res) == 0);
  BF_CHECK(sam.query_and_update(0, tiny.data(), 4, 4, 64, -2, 0, draft, &res) == 0);
  BF_CHECK(sam.query_and_update(0, tiny.data(), 4, 4, 64, 4, 0, nullptr, &res) == 0);
  BF_CHECK(sam.query_and_update(0, tiny.data(), std::numeric_limits<int32_t>::max(), 4, 64, 4, 0, draft, &res) == 0);
  BF_CHECK(sam.indexed_length(-1) == 0);
  BF_CHECK(sam.indexed_length(bf::DualSamDrafter::kMaxSlots) == 0);

  // Basic suffix match + continuation draft.
  // Prompt: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19] (len 10)
  // Generated: [99, 10, 11, 12, 13]
  std::vector<int32_t> hist = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
                               99, 10, 11, 12, 13};
  const int32_t n = sam.query_and_update(0, hist.data(), static_cast<int32_t>(hist.size()),
                                         4, 64, 5, 10, draft, &res);
  BF_CHECK(n == 5);
  BF_CHECK(res.match_len == 4);
  BF_CHECK(res.match_cnt == 1);
  BF_CHECK(res.source == 0);
  BF_CHECK(res.avail_len == 6);  // tokens 14, 15, 16, 17, 18, 19
  BF_CHECK(res.recommended_k == 5);
  BF_CHECK(draft[0] == 14 && draft[1] == 15 && draft[2] == 16 && draft[3] == 17 && draft[4] == 18);
  // Prompt-only indexing: when prompt_bound == 10, only [0..10) is indexed (generated tokens excluded).
  BF_CHECK(sam.indexed_length(0) == 10);

  // Works with out_res == nullptr too; incremental append extends match_len to 5.
  hist.push_back(14);
  const int32_t n2 = sam.query_and_update(0, hist.data(), static_cast<int32_t>(hist.size()),
                                          4, 64, 8, 10, draft, nullptr);
  BF_CHECK(n2 == 5);  // remaining prompt tokens: 15, 16, 17, 18, 19
  BF_CHECK(draft[0] == 15 && draft[1] == 16 && draft[2] == 17 && draft[3] == 18 && draft[4] == 19);

  // max_match < min_match returns 0 cleanly.
  BF_CHECK(sam.query_and_update(0, hist.data(), static_cast<int32_t>(hist.size()),
                                6, 4, 4, 10, draft, &res) == 0);

  // History divergence (mutate early token): must auto-clear and rebuild without stale matches.
  std::vector<int32_t> diverged = {70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                                   99, 10, 11, 12, 13};
  BF_CHECK(sam.query_and_update(0, diverged.data(), static_cast<int32_t>(diverged.size()),
                                4, 64, 4, 10, draft, &res) == 0);
  diverged.insert(diverged.end(), {70, 71, 72, 73});
  const int32_t n3 = sam.query_and_update(0, diverged.data(), static_cast<int32_t>(diverged.size()),
                                          4, 64, 3, 10, draft, &res);
  BF_CHECK(n3 == 3);
  BF_CHECK(draft[0] == 74 && draft[1] == 75 && draft[2] == 76);

  return 0;
}

int test_dual_sam_slots_and_antiloop() {
  bf::DualSamDrafter sam;
  int32_t draft[16] = {};
  bf::DualSamQueryResult res{};

  // Slot isolation across 0, 17, 63.
  std::vector<int32_t> h0 = {1, 2, 3, 4, 5, 6, 90, 1, 2, 3, 4};
  std::vector<int32_t> h17 = {101, 102, 103, 104, 105, 106, 90, 101, 102, 103, 104};
  std::vector<int32_t> h63 = {201, 202, 203, 204, 205, 206, 90, 201, 202, 203, 204};

  BF_CHECK(sam.query_and_update(0, h0.data(), static_cast<int32_t>(h0.size()), 4, 64, 2, 6, draft, &res) == 2);
  BF_CHECK(draft[0] == 5 && draft[1] == 6);
  BF_CHECK(sam.query_and_update(17, h17.data(), static_cast<int32_t>(h17.size()), 4, 64, 2, 6, draft, &res) == 2);
  BF_CHECK(draft[0] == 105 && draft[1] == 106);
  BF_CHECK(sam.query_and_update(63, h63.data(), static_cast<int32_t>(h63.size()), 4, 64, 2, 6, draft, &res) == 2);
  BF_CHECK(draft[0] == 205 && draft[1] == 206);

  sam.clear(17);
  BF_CHECK(sam.indexed_length(0) == 6);
  BF_CHECK(sam.indexed_length(17) == 0);
  BF_CHECK(sam.indexed_length(63) == 6);

  sam.clear_all();
  BF_CHECK(sam.indexed_length(0) == 0 && sam.indexed_length(63) == 0);

  // Anti-loop guard test:
  // Prompt (len 10) has unique tokens [1000..1009].
  // Generated region (>= 10) repeats [50, 51, 52, 53, 54, 55] multiple times.
  std::vector<int32_t> loop_hist;
  for (int32_t i = 0; i < 10; ++i) loop_hist.push_back(1000 + i);
  for (int rep = 0; rep < 4; ++rep) {
    for (int32_t t = 50; t <= 55; ++t) loop_hist.push_back(t);
  }
  // End with [50, 51, 52, 53]
  loop_hist.insert(loop_hist.end(), {50, 51, 52, 53});

  // With prompt_bound = 10: MUST refuse to draft from generated tokens!
  BF_CHECK(sam.query_and_update(0, loop_hist.data(), static_cast<int32_t>(loop_hist.size()),
                                4, 64, 4, 10, draft, &res) == 0);

  // With prompt_bound = 0 (unbounded): allowed to match generated history, source == 1.
  const int32_t nu = sam.query_and_update(0, loop_hist.data(), static_cast<int32_t>(loop_hist.size()),
                                          4, 64, 4, 0, draft, &res);
  BF_CHECK(nu == 4);
  BF_CHECK(res.source == 1);
  BF_CHECK(draft[0] == 54 && draft[1] == 55 && draft[2] == 50 && draft[3] == 51);

  // Boundary check: match right at end of prompt must NOT leak generated token at index prompt_bound!
  // Prompt (len 6): [10, 11, 12, 13, 14, 15], Generated: [999, 12, 13, 14, 15]
  std::vector<int32_t> edge = {10, 11, 12, 13, 14, 15, 999, 12, 13, 14, 15};
  BF_CHECK(sam.query_and_update(1, edge.data(), static_cast<int32_t>(edge.size()),
                                4, 64, 4, 6, draft, &res) == 0);

  // Match ending 1 token before prompt_bound drafts ONLY that 1 prompt token (never 999!).
  std::vector<int32_t> edge2 = {10, 11, 12, 13, 14, 15, 999, 11, 12, 13, 14};
  const int32_t ne2 = sam.query_and_update(1, edge2.data(), static_cast<int32_t>(edge2.size()),
                                           4, 64, 4, 6, draft, &res);
  BF_CHECK(ne2 == 1);
  BF_CHECK(res.avail_len == 1);
  BF_CHECK(draft[0] == 15);

  return 0;
}

int test_dual_sam_100k_latency_and_no_eviction() {
  bf::DualSamDrafter sam;
  constexpr int32_t kPromptLen = 100000;
  std::vector<int32_t> hist;
  hist.reserve(kPromptLen + 1024);

  // Fill 100K tokens with a heavily repeated 4-gram [7, 8, 9, 10] every 40 tokens (2,500 copies!)
  // plus a unique needle at index 100..119 to prove zero bucket-cap eviction across 100K tokens.
  for (int32_t i = 0; i < kPromptLen; ++i) {
    if (i % 40 < 4) {
      hist.push_back(7 + (i % 40));
    } else {
      hist.push_back(1000 + ((i * 2654435761u) & 0xFFFF));
    }
  }
  // Embed unique 20-token needle at position 100.
  for (int32_t j = 0; j < 20; ++j) {
    hist[static_cast<size_t>(100 + j)] = 900000 + j;
  }

  // Initial sync of 100K prompt.
  int32_t draft[16] = {};
  bf::DualSamQueryResult res{};
  (void)sam.query_and_update(0, hist.data(), static_cast<int32_t>(hist.size()),
                             4, 64, 8, kPromptLen, draft, &res);
  BF_CHECK(sam.indexed_length(0) == kPromptLen);

  // Append first 8 tokens of early needle (at pos 100) and verify exact match after 100K tokens!
  for (int32_t j = 0; j < 8; ++j) {
    hist.push_back(900000 + j);
  }
  const int32_t n_needle = sam.query_and_update(0, hist.data(), static_cast<int32_t>(hist.size()),
                                                4, 64, 8, kPromptLen, draft, &res);
  BF_CHECK(n_needle == 8);
  BF_CHECK(res.match_len == 8);
  for (int32_t j = 0; j < 8; ++j) {
    BF_CHECK(draft[j] == 900000 + 8 + j);
  }

  // Benchmark 200 incremental queries hitting the 2,500x repeated 4-gram [7, 8, 9, 10]
  // to verify kMaxScan=512 keeps per-query latency tiny.
  constexpr int kIters = 200;
  std::vector<double> times_us;
  times_us.reserve(kIters);

  for (int iter = 0; iter < kIters; ++iter) {
    hist.push_back(500000 + iter);
    hist.push_back(7);
    hist.push_back(8);
    hist.push_back(9);
    hist.push_back(10);

    const auto t0 = std::chrono::steady_clock::now();
    const int32_t got = sam.query_and_update(0, hist.data(), static_cast<int32_t>(hist.size()),
                                             4, 64, 8, kPromptLen, draft, &res);
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    times_us.push_back(us);

    BF_CHECK(got == 8);
    BF_CHECK(res.source == 0);
    BF_CHECK(res.match_cnt <= bf::DualSamDrafter::kMaxScan);
  }

  std::sort(times_us.begin(), times_us.end());
  const double median_us = times_us[times_us.size() / 2];
  const double p95_us = times_us[(times_us.size() * 95) / 100];
  std::printf("  [dual_sam 100K repetitive] median=%.2f us, p95=%.2f us\n", median_us, p95_us);
  // Generous sanity bound for unoptimized/loaded machines; in -O2 this is typically < 20 us.
  BF_CHECK(median_us < 1000.0);

  return 0;
}

int test_dual_sam_prompt_only_no_starvation_and_o1_scaling() {
  bf::DualSamDrafter sam;
  int32_t draft[32] = {};
  bf::DualSamQueryResult res{};

  // 1. Prompt-only indexing & anti-starvation test:
  //    Prompt contains a target 8-gram [100..107] followed by continuation [200..215].
  //    Generated tokens repeat [100..107, 999, 998] 1,500 times (>> kMaxScan = 512!).
  //    Because prompt_bound > 0 indexes ONLY [0, prompt_bound), repetitive generated tokens
  //    must NEVER pollute head4/prev_same or starve the prompt hit!
  std::vector<int32_t> hist;
  for (int32_t i = 0; i < 64; ++i) hist.push_back(5000 + i);
  for (int32_t i = 0; i < 8; ++i) hist.push_back(100 + i);
  for (int32_t i = 0; i < 16; ++i) hist.push_back(200 + i);
  const int32_t prompt_len = static_cast<int32_t>(hist.size());

  for (int rep = 0; rep < bf::DualSamDrafter::kMaxScan * 3; ++rep) {
    for (int32_t i = 0; i < 8; ++i) hist.push_back(100 + i);
    hist.push_back(999);
    hist.push_back(998);
  }
  for (int32_t i = 0; i < 8; ++i) hist.push_back(100 + i);

  // Via backward-compatible query_and_update:
  const int32_t n1 = sam.query_and_update(0, hist.data(), static_cast<int32_t>(hist.size()),
                                          8, 64, 16, prompt_len, draft, &res);
  BF_CHECK(sam.indexed_length(0) == prompt_len);
  BF_CHECK(n1 == 16);
  BF_CHECK(res.match_len == 8);
  BF_CHECK(res.source == 0);
  for (int32_t i = 0; i < 16; ++i) {
    BF_CHECK(draft[i] == 200 + i);
  }

  // Via explicit index_prompt + O(1) query_from_tail (plus multi-turn extension + divergence):
  bf::DualSamDrafter sam2;
  sam2.index_prompt(0, hist.data(), prompt_len);
  BF_CHECK(sam2.indexed_length(0) == prompt_len);
  const int32_t n2 = sam2.query_from_tail(0, hist.data(), static_cast<int32_t>(hist.size()),
                                          8, 64, 16, prompt_len, draft, &res);
  BF_CHECK(n2 == 16 && res.match_len == 8 && draft[0] == 200 && draft[15] == 215);

  // Multi-turn extension: extend prompt by 32 tokens (O(delta) append).
  std::vector<int32_t> prompt_turn2(hist.begin(), hist.begin() + prompt_len);
  for (int32_t i = 0; i < 32; ++i) prompt_turn2.push_back(7000 + i);
  sam2.index_prompt(0, prompt_turn2.data(), static_cast<int32_t>(prompt_turn2.size()));
  BF_CHECK(sam2.indexed_length(0) == prompt_len + 32);

  // Querying a suffix from the newly extended turn-2 prompt must hit!
  std::vector<int32_t> hist_turn2 = prompt_turn2;
  hist_turn2.push_back(88888);
  for (int32_t i = 0; i < 8; ++i) hist_turn2.push_back(7000 + i);
  const int32_t n3 = sam2.query_from_tail(0, hist_turn2.data(), static_cast<int32_t>(hist_turn2.size()),
                                          8, 64, 8, static_cast<int32_t>(prompt_turn2.size()), draft, &res);
  BF_CHECK(n3 == 8 && res.match_len == 8 && draft[0] == 7008 && draft[7] == 7015);

  // 2. O(1) scaling test at 200K tokens:
  //    Both query_from_tail and query_and_update (prompt-bounded) must remain O(1) per decode step
  //    without scanning 200K tokens (800 KB) via full-history memcmp on every step!
  constexpr int32_t kLargePrompt = 200000;
  std::vector<int32_t> big_hist;
  big_hist.reserve(kLargePrompt + 1024);
  for (int32_t i = 0; i < kLargePrompt; ++i) {
    big_hist.push_back(10000 + static_cast<int32_t>((static_cast<uint32_t>(i) * 2654435761u) & 0xFFFFFu));
  }
  // Place unique 24-token match at index 50000
  for (int32_t j = 0; j < 24; ++j) {
    big_hist[static_cast<size_t>(50000 + j)] = 800000 + j;
  }

  bf::DualSamDrafter sam_big;
  sam_big.index_prompt(0, big_hist.data(), kLargePrompt);
  BF_CHECK(sam_big.indexed_length(0) == kLargePrompt);

  constexpr int kSteps = 200;
  std::vector<double> tail_us;
  std::vector<double> qau_us;
  tail_us.reserve(kSteps);
  qau_us.reserve(kSteps);

  for (int step = 0; step < kSteps; ++step) {
    big_hist.push_back(600000 + step);
    for (int32_t j = 0; j < 8; ++j) big_hist.push_back(800000 + j);

    const auto t0 = std::chrono::steady_clock::now();
    const int32_t kt = sam_big.query_from_tail(0, big_hist.data(), static_cast<int32_t>(big_hist.size()),
                                               8, 64, 16, kLargePrompt, draft, &res);
    const auto t1 = std::chrono::steady_clock::now();
    tail_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    BF_CHECK(kt == 16 && res.match_len == 8 && draft[0] == 800008 && draft[15] == 800023);

    const auto t2 = std::chrono::steady_clock::now();
    const int32_t kq = sam_big.query_and_update(0, big_hist.data(), static_cast<int32_t>(big_hist.size()),
                                                8, 64, 16, kLargePrompt, draft, &res);
    const auto t3 = std::chrono::steady_clock::now();
    qau_us.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count());
    BF_CHECK(kq == 16 && res.match_len == 8 && draft[0] == 800008 && draft[15] == 800023);
    BF_CHECK(sam_big.indexed_length(0) == kLargePrompt);
  }

  std::sort(tail_us.begin(), tail_us.end());
  std::sort(qau_us.begin(), qau_us.end());
  const double tail_med = tail_us[tail_us.size() / 2];
  const double qau_med = qau_us[qau_us.size() / 2];
  std::printf("  [dual_sam 200K O(1)] query_from_tail=%.2f us, query_and_update=%.2f us\n",
              tail_med, qau_med);
  BF_CHECK(tail_med < 200.0);
  BF_CHECK(qau_med < 200.0);

  return 0;
}

// ============================================================================
// PrefixSnapshotStore Tests
// ============================================================================

int test_compat_key_digest() {
  const auto base = make_default_compat();
  const auto copy = base;
  BF_CHECK(base == copy);
  BF_CHECK(base.digest() == copy.digest());

  // Every single field must affect digest() and operator==.
  auto check_diff = [&](auto mutator) -> bool {
    auto k = base;
    mutator(k);
    return !(k == base) && (k.digest() != base.digest());
  };

  BF_CHECK(check_diff([](auto& k) { k.num_layers ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.num_qsa_layers ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.num_gdn_layers ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.vocab_size ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.kv_heads ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.head_dim ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.idx_dim ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.gdn_nv ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.gdn_dk ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.ple_tail_rows ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.ple_width ^= 1u; }));
  BF_CHECK(check_diff([](auto& k) { k.flags ^= bf::snapshot_flags::kFp8Kv; }));
  BF_CHECK(check_diff([](auto& k) { k.flags ^= bf::snapshot_flags::kHasDflash2; }));
  BF_CHECK(check_diff([](auto& k) { k.flags ^= bf::snapshot_flags::kW4A16Dense; }));
  BF_CHECK(check_diff([](auto& k) { k.flags ^= bf::snapshot_flags::kHasPle; }));
  BF_CHECK(check_diff([](auto& k) { k.model_fingerprint ^= 1ULL; }));

  return 0;
}

int test_memory_lru_and_exact_len_guard() {
  bf::PrefixSnapshotOptions opts;
  opts.snap_dir.clear();  // memory-only
  opts.max_mem_entries = 3;
  opts.max_mem_bytes = 64 * 1024;  // 64 KiB

  bf::PrefixSnapshotStore store(opts);
  const auto compat = make_default_compat();

  auto make_toks = [](int32_t tag, size_t n) {
    std::vector<int32_t> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = tag * 10000 + static_cast<int32_t>(i);
    return t;
  };

  const auto tA = make_toks(1, 32);
  const auto tB = make_toks(2, 32);
  const auto tC = make_toks(3, 32);
  const auto tD = make_toks(4, 32);

  store.put_memory(compat, make_blob(tA, 1));
  store.put_memory(compat, make_blob(tB, 2));
  store.put_memory(compat, make_blob(tC, 3));
  BF_CHECK(store.stats().mem_entries == 3);

  // Exact length match rejected by default (need >= 1 trailing token).
  bf::PrefixSnapshotStore::RestoredView view;
  BF_CHECK(!store.find_longest_match(compat, tA.data(), static_cast<int32_t>(tA.size()), 1, view));
  BF_CHECK(!view.valid());

  // Allowed when allow_exact_len = true.
  BF_CHECK(store.find_longest_match(compat, tA.data(), static_cast<int32_t>(tA.size()), 1, view, true));
  BF_CHECK(view.valid() && view.matched_tokens == 32 && !view.from_disk);

  // Querying A promoted A to MRU; order is now [A, C, B].
  // Inserting D must evict B (the LRU), keeping A, C, D.
  store.put_memory(compat, make_blob(tD, 4));
  BF_CHECK(store.stats().mem_entries == 3);

  auto qA = tA; qA.push_back(777);
  auto qB = tB; qB.push_back(777);
  auto qC = tC; qC.push_back(777);
  auto qD = tD; qD.push_back(777);

  BF_CHECK(store.find_longest_match(compat, qA.data(), static_cast<int32_t>(qA.size()), 1, view));
  BF_CHECK(view.matched_tokens == 32 && view.rope_delta == -6);
  BF_CHECK(!store.find_longest_match(compat, qB.data(), static_cast<int32_t>(qB.size()), 1, view));
  BF_CHECK(store.find_longest_match(compat, qC.data(), static_cast<int32_t>(qC.size()), 1, view));
  BF_CHECK(store.find_longest_match(compat, qD.data(), static_cast<int32_t>(qD.size()), 1, view));

  // Byte budget eviction test: add a 40 KiB blob -> forces eviction until mem_bytes <= 64 KiB.
  const auto tBig = make_toks(5, 64);
  store.put_memory(compat, make_blob(tBig, 5, 40 * 1024, 0, 0, 0, 0, 0));
  BF_CHECK(store.stats().mem_bytes <= opts.max_mem_bytes);

  // Oversized single blob (> max_mem_bytes) must be safely ignored without breaking cache.
  const size_t before_entries = store.stats().mem_entries;
  const auto tHuge = make_toks(6, 64);
  store.put_memory(compat, make_blob(tHuge, 6, 128 * 1024, 0, 0, 0, 0, 0));
  BF_CHECK(store.stats().mem_entries == before_entries);

  // Deduplication: putting same (compat, tokens) twice does not increase entry count.
  store.put_memory(compat, make_blob(tBig, 9, 40 * 1024, 0, 0, 0, 0, 0));
  BF_CHECK(store.stats().mem_entries == before_entries);
  auto qBig = tBig; qBig.push_back(999);
  BF_CHECK(store.find_longest_match(compat, qBig.data(), static_cast<int32_t>(qBig.size()), 1, view));
  BF_CHECK(view.rope_delta == -7 + 9);  // updated blob

  return 0;
}

int test_async_save_and_cold_restart_restore() {
  TempDir tmp("bfsnap_cold");
  const auto compat = make_default_compat();

  std::vector<int32_t> full_prompt(1500);
  for (size_t i = 0; i < full_prompt.size(); ++i) {
    full_prompt[i] = 100 + static_cast<int32_t>(i * 3);
  }

  std::vector<int32_t> p64(full_prompt.begin(), full_prompt.begin() + 64);
  std::vector<int32_t> p256(full_prompt.begin(), full_prompt.begin() + 256);
  std::vector<int32_t> p1024(full_prompt.begin(), full_prompt.begin() + 1024);

  auto b64 = make_blob(p64, 11);
  auto b256 = make_blob(p256, 22);
  auto b1024 = make_blob(p1024, 33, 16384, 512, 256, 8192, 2048, 0);  // empty dflash2_ring

  {
    bf::PrefixSnapshotOptions opts;
    opts.snap_dir = tmp.path.string();
    bf::PrefixSnapshotStore store(opts);

    BF_CHECK(store.enqueue_save(compat, b64));
    BF_CHECK(store.enqueue_save(compat, b256));
    BF_CHECK(store.enqueue_save(compat, b1024));
    store.flush();

    const auto st = store.stats();
    BF_CHECK(st.disk_saves_completed == 3);
    BF_CHECK(st.disk_saves_failed == 0);
  }

  // Cold restart: fresh store with empty RAM pointing at same snap_dir.
  bf::PrefixSnapshotOptions opts2;
  opts2.snap_dir = tmp.path.string();
  bf::PrefixSnapshotStore cold_store(opts2);
  BF_CHECK(cold_store.stats().mem_entries == 0);

  // Must find longest match (1024) via zero-copy mmap.
  bf::PrefixSnapshotStore::RestoredView view;
  BF_CHECK(cold_store.find_longest_match(compat, full_prompt.data(),
                                         static_cast<int32_t>(full_prompt.size()), 32, view));
  BF_CHECK(view.valid());
  BF_CHECK(view.from_disk);
  BF_CHECK(view.matched_tokens == 1024);
  BF_CHECK(view.rope_delta == b1024->rope_delta);
  BF_CHECK(view.ple_hist[0] == b1024->ple_hist[0]);
  BF_CHECK(view.ple_hist[1] == b1024->ple_hist[1]);
  BF_CHECK(span_equals(view.gdn_state, b1024->gdn_state));
  BF_CHECK(span_equals(view.gdn_conv_tail, b1024->gdn_conv_tail));
  BF_CHECK(span_equals(view.ple_conv_tail, b1024->ple_conv_tail));
  BF_CHECK(span_equals(view.qsa_kv, b1024->qsa_kv));
  BF_CHECK(span_equals(view.qsa_idx_k, b1024->qsa_idx_k));
  BF_CHECK(view.dflash2_ring.empty());

  // Move construction & move assignment of RAII mmap RestoredView.
  bf::PrefixSnapshotStore::RestoredView moved(std::move(view));
  BF_CHECK(!view.valid());
  BF_CHECK(moved.valid() && moved.from_disk && moved.matched_tokens == 1024);
  BF_CHECK(span_equals(moved.gdn_state, b1024->gdn_state));

  bf::PrefixSnapshotStore::RestoredView moved2;
  moved2 = std::move(moved);
  BF_CHECK(!moved.valid());
  BF_CHECK(moved2.valid() && span_equals(moved2.qsa_kv, b1024->qsa_kv));

  // Querying a 500-token prompt should select the 256-token snapshot (not 1024, not 64).
  bf::PrefixSnapshotStore::RestoredView view256;
  BF_CHECK(cold_store.find_longest_match(compat, full_prompt.data(), 500, 32, view256));
  BF_CHECK(view256.from_disk && view256.matched_tokens == 256);
  BF_CHECK(span_equals(view256.dflash2_ring, b256->dflash2_ring));

  // Disk beats shorter memory entry: put 64-token in memory, query 1500 -> still gets 1024 from disk!
  cold_store.put_memory(compat, b64);
  bf::PrefixSnapshotStore::RestoredView view_best;
  BF_CHECK(cold_store.find_longest_match(compat, full_prompt.data(),
                                         static_cast<int32_t>(full_prompt.size()), 32, view_best));
  BF_CHECK(view_best.from_disk && view_best.matched_tokens == 1024);

  return 0;
}

int test_adversarial_corruption_and_collision() {
  TempDir tmp("bfsnap_adv");
  const auto compat = make_default_compat();

  std::vector<int32_t> prompt(200);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 500 + static_cast<int32_t>(i);
  std::vector<int32_t> prefix(prompt.begin(), prompt.begin() + 128);
  auto blob = make_blob(prefix, 42);

  // Write one clean snapshot to disk.
  {
    bf::PrefixSnapshotOptions opts;
    opts.snap_dir = tmp.path.string();
    bf::PrefixSnapshotStore store(opts);
    BF_CHECK(store.enqueue_save(compat, blob));
    store.flush();
  }

  // Locate the generated .bfsnap file.
  fs::path snap_file;
  for (const auto& entry : fs::directory_iterator(tmp.path)) {
    if (entry.path().extension() == ".bfsnap") {
      snap_file = entry.path();
      break;
    }
  }
  BF_CHECK(!snap_file.empty());
  const std::vector<uint8_t> clean_bytes = read_file_bytes(snap_file);
  BF_CHECK(clean_bytes.size() > bf::kSnapshotHeaderBytes + 128 * 4);

  auto try_load_dir = [&](const fs::path& dir, const bf::SnapshotCompatKey& k,
                          bf::PrefixSnapshotStore::RestoredView& v) -> bool {
    bf::PrefixSnapshotOptions o;
    o.snap_dir = dir.string();
    bf::PrefixSnapshotStore s(o);
    return s.find_longest_match(k, prompt.data(), static_cast<int32_t>(prompt.size()), 16, v);
  };

  // 1. Compat mismatch must fail cleanly.
  {
    auto wrong_compat = compat;
    wrong_compat.flags ^= bf::snapshot_flags::kFp8Kv;
    bf::PrefixSnapshotStore::RestoredView v;
    BF_CHECK(!try_load_dir(tmp.path, wrong_compat, v));
  }

  // 2. Single-bit flip in payload (gdn_state) must be rejected by payload_crc64.
  {
    TempDir d("bfsnap_corrupt_bit");
    auto bad = clean_bytes;
    bad[bf::kSnapshotHeaderBytes + 128 * 4 + 17] ^= 0x01u;
    BF_CHECK(write_file_bytes(d.path / "bfsnap_00000128_1111111111111111.bfsnap", bad));
    bf::PrefixSnapshotStore::RestoredView v;
    BF_CHECK(!try_load_dir(d.path, compat, v));
  }

  // 3. Truncated files (1 byte missing, mid-header, empty) must be rejected cleanly.
  {
    TempDir d("bfsnap_trunc");
    auto trunc1 = clean_bytes;
    trunc1.pop_back();
    BF_CHECK(write_file_bytes(d.path / "bfsnap_00000128_2222222222222222.bfsnap", trunc1));
    std::vector<uint8_t> mid_hdr(clean_bytes.begin(), clean_bytes.begin() + 32);
    BF_CHECK(write_file_bytes(d.path / "bfsnap_00000128_3333333333333333.bfsnap", mid_hdr));
    BF_CHECK(write_file_bytes(d.path / "bfsnap_00000128_4444444444444444.bfsnap", {}));
    bf::PrefixSnapshotStore::RestoredView v;
    BF_CHECK(!try_load_dir(d.path, compat, v));
  }

  // 4. Oversized file (1 extra trailing byte) must be rejected cleanly.
  {
    TempDir d("bfsnap_extra");
    auto extra = clean_bytes;
    extra.push_back(0xAAu);
    BF_CHECK(write_file_bytes(d.path / "bfsnap_00000128_5555555555555555.bfsnap", extra));
    bf::PrefixSnapshotStore::RestoredView v;
    BF_CHECK(!try_load_dir(d.path, compat, v));
  }

  // 5. Integer overflow attack in section size header field.
  {
    TempDir d("bfsnap_overflow");
    auto ovf = clean_bytes;
    write_le64_vec(ovf, 56, std::numeric_limits<uint64_t>::max());  // sz_gdn_state
    BF_CHECK(write_file_bytes(d.path / "bfsnap_00000128_6666666666666666.bfsnap", ovf));
    bf::PrefixSnapshotStore::RestoredView v;
    BF_CHECK(!try_load_dir(d.path, compat, v));
  }

  // 6. Header magic / version / reserved tampering.
  {
    TempDir d("bfsnap_hdr");
    auto bad_magic = clean_bytes;
    bad_magic[0] = 'X';
    BF_CHECK(write_file_bytes(d.path / "a.bfsnap", bad_magic));
    auto bad_ver = clean_bytes;
    write_le32_vec(bad_ver, 8, 99);
    BF_CHECK(write_file_bytes(d.path / "b.bfsnap", bad_ver));
    auto bad_rsv = clean_bytes;
    write_le32_vec(bad_rsv, 36, 1);
    BF_CHECK(write_file_bytes(d.path / "c.bfsnap", bad_rsv));
    bf::PrefixSnapshotStore::RestoredView v;
    BF_CHECK(!try_load_dir(d.path, compat, v));
  }

  // 7. Hash collision simulation:
  //    Craft a file that has the EXACT matching prefix_hash, compat_digest, num_tokens,
  //    AND a VALID recomputed payload_crc64 over mutated tokens!
  //    Must be REJECTED by exact memcmp! And a genuine shorter snapshot (64 tokens) must win.
  {
    TempDir d("bfsnap_collision");
    auto forged = clean_bytes;
    // Flip token #77 in the payload (making tokens differ from prompt[0..128)).
    const size_t tok_off = bf::kSnapshotHeaderBytes + 77 * sizeof(int32_t);
    forged[tok_off] ^= 0x55u;
    // Keep prefix_hash at offset 40 UNCHANGED (simulates exact 64-bit hash collision!).
    // Recompute payload_crc64 at offset 48 so CRC check would pass!
    const uint64_t forged_crc = bf::compute_payload_crc64(
        forged.data() + bf::kSnapshotHeaderBytes,
        forged.size() - bf::kSnapshotHeaderBytes);
    write_le64_vec(forged, 48, forged_crc);
    BF_CHECK(write_file_bytes(d.path / "bfsnap_00000128_aaaaaaaaaaaaaaaa.bfsnap", forged));

    // Alone: MUST fail (exact memcmp catches the forged collision!).
    bf::PrefixSnapshotStore::RestoredView v;
    BF_CHECK(!try_load_dir(d.path, compat, v));

    // Now add a genuine 64-token snapshot in the same dir: must skip forged 128 and load genuine 64!
    {
      bf::PrefixSnapshotOptions o;
      o.snap_dir = d.path.string();
      bf::PrefixSnapshotStore s(o);
      std::vector<int32_t> p64(prompt.begin(), prompt.begin() + 64);
      BF_CHECK(s.enqueue_save(compat, make_blob(p64, 77)));
      s.flush();
    }
    BF_CHECK(try_load_dir(d.path, compat, v));
    BF_CHECK(v.valid() && v.from_disk && v.matched_tokens == 64);
  }

  // 8. Symlink, non-regular directory named *.bfsnap, and hidden .tmp_*.bfsnap must all be ignored/rejected.
  {
    TempDir d("bfsnap_symlink");
    std::error_code ec;
    fs::create_symlink(snap_file, d.path / "bfsnap_00000128_7777777777777777.bfsnap", ec);
    BF_CHECK(!ec);
    fs::create_directory(d.path / "bfsnap_00000128_8888888888888888.bfsnap", ec);
    BF_CHECK(!ec);
    BF_CHECK(write_file_bytes(d.path / ".tmp_999_0.bfsnap", clean_bytes));

    bf::PrefixSnapshotStore::RestoredView v;
    BF_CHECK(!try_load_dir(d.path, compat, v));
  }

  return 0;
}

int test_disk_quota_and_queue_overload() {
  TempDir tmp("bfsnap_quota");
  const auto compat = make_default_compat();

  bf::PrefixSnapshotOptions opts;
  opts.snap_dir = tmp.path.string();
  opts.max_mem_entries = 1;
  opts.max_disk_bytes = 140 * 1024;  // ~2 files of ~65 KiB each
  opts.max_pending_saves = 2;

  bf::PrefixSnapshotStore store(opts);

  // Write 5 distinct snapshots sequentially with tiny spacing so mtime orders them cleanly.
  std::vector<std::vector<int32_t>> prefixes;
  for (int i = 0; i < 5; ++i) {
    std::vector<int32_t> p(100);
    for (size_t j = 0; j < p.size(); ++j) p[j] = i * 10000 + static_cast<int32_t>(j);
    prefixes.push_back(p);
    BF_CHECK(store.enqueue_save(compat, make_blob(p, static_cast<uint8_t>(i), 64 * 1024, 0, 0, 0, 0, 0)));
    store.flush();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  // Total disk size of remaining .bfsnap files must respect max_disk_bytes.
  uint64_t disk_bytes = 0;
  size_t file_cnt = 0;
  for (const auto& entry : fs::directory_iterator(tmp.path)) {
    if (entry.is_regular_file() && entry.path().extension() == ".bfsnap") {
      disk_bytes += entry.file_size();
      ++file_cnt;
    }
  }
  BF_CHECK(disk_bytes <= opts.max_disk_bytes);
  BF_CHECK(file_cnt == 2);
  BF_CHECK(store.stats().disk_evictions >= 3);

  // Oldest prefix (0) was evicted; newest prefix (4) must still restore from disk!
  store.clear_memory();
  bf::PrefixSnapshotStore::RestoredView v;
  auto q0 = prefixes[0]; q0.push_back(1);
  auto q4 = prefixes[4]; q4.push_back(1);
  BF_CHECK(!store.find_longest_match(compat, q0.data(), static_cast<int32_t>(q0.size()), 1, v));
  BF_CHECK(store.find_longest_match(compat, q4.data(), static_cast<int32_t>(q4.size()), 1, v));
  BF_CHECK(v.from_disk && v.matched_tokens == 100);

  return 0;
}

int test_50k_64mb_cold_restart_perf() {
  TempDir tmp("bfsnap_perf64m");
  const auto compat = make_default_compat();

  constexpr size_t kNumTokens = 50000;
  std::vector<int32_t> prompt(kNumTokens + 16);
  for (size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = static_cast<int32_t>((i * 2654435761u) & 0x3FFFFu);
  }
  std::vector<int32_t> prefix(prompt.begin(), prompt.begin() + kNumTokens);

  // 60 MiB GDN state + 4 MiB KV/idx/tails = ~64.2 MiB total snapshot!
  auto blob = make_blob(prefix, 99,
                        60ull * 1024ull * 1024ull,
                        256ull * 1024ull,
                        128ull * 1024ull,
                        3ull * 1024ull * 1024ull,
                        512ull * 1024ull,
                        256ull * 1024ull);

  {
    bf::PrefixSnapshotOptions opts;
    opts.snap_dir = tmp.path.string();
    bf::PrefixSnapshotStore store(opts);
    BF_CHECK(store.enqueue_save(compat, blob));
    store.flush();
    BF_CHECK(store.stats().disk_saves_completed == 1);
  }

  bf::PrefixSnapshotOptions cold_opts;
  cold_opts.snap_dir = tmp.path.string();
  bf::PrefixSnapshotStore cold_store(cold_opts);

  bf::PrefixSnapshotStore::RestoredView view;
  const auto t0 = std::chrono::steady_clock::now();
  const bool hit = cold_store.find_longest_match(compat, prompt.data(),
                                                 static_cast<int32_t>(prompt.size()), 1000, view);
  const auto t1 = std::chrono::steady_clock::now();
  const double restore_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  BF_CHECK(hit);
  BF_CHECK(view.from_disk);
  BF_CHECK(view.matched_tokens == static_cast<int32_t>(kNumTokens));
  BF_CHECK(view.gdn_state.size() == 60ull * 1024ull * 1024ull);
  BF_CHECK(view.gdn_state[0] == blob->gdn_state[0]);
  BF_CHECK(view.gdn_state.back() == blob->gdn_state.back());
  BF_CHECK(view.qsa_kv.size() == 3ull * 1024ull * 1024ull);

  std::printf("  [cold-restart 50K tokens / 64.2 MiB mmap+memcmp+crc64] %.2f ms\n", restore_ms);
  BF_CHECK(restore_ms < 250.0);

  return 0;
}

int test_snapshot_tmp_reap_and_mem_max_skip() {
  TempDir tmp("bfsnap_reap");
  const auto compat = make_default_compat();

  std::vector<int32_t> prompt(65);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 300 + static_cast<int32_t>(i);
  std::vector<int32_t> prefix64(prompt.begin(), prompt.begin() + 64);

  // Save one genuine snapshot to disk.
  {
    bf::PrefixSnapshotOptions opts;
    opts.snap_dir = tmp.path.string();
    bf::PrefixSnapshotStore store(opts);
    BF_CHECK(store.enqueue_save(compat, make_blob(prefix64, 5)));
    store.flush();
    BF_CHECK(store.stats().disk_saves_completed == 1);
  }

  // Plant leftover crashed .tmp_* files in snap_dir.
  const fs::path tmp1 = tmp.path / ".tmp_12345_0.bfsnap";
  const fs::path tmp2 = tmp.path / ".tmp_orphan_partial";
  BF_CHECK(write_file_bytes(tmp1, {1, 2, 3, 4}));
  BF_CHECK(write_file_bytes(tmp2, {5, 6, 7, 8}));
  BF_CHECK(fs::exists(tmp1) && fs::exists(tmp2));

  // Initializing a new store must reap leftover .tmp_* files while preserving valid .bfsnap files.
  bf::PrefixSnapshotOptions opts2;
  opts2.snap_dir = tmp.path.string();
  bf::PrefixSnapshotStore store2(opts2);
  BF_CHECK(!fs::exists(tmp1));
  BF_CHECK(!fs::exists(tmp2));

  // Valid snapshot still restores cleanly from disk.
  bf::PrefixSnapshotStore::RestoredView view;
  BF_CHECK(store2.find_longest_match(compat, prompt.data(), static_cast<int32_t>(prompt.size()), 16, view));
  BF_CHECK(view.valid() && view.from_disk && view.matched_tokens == 64);

  // When an in-memory entry already matches prompt_len - 1 (64 == 65 - 1, theoretical max),
  // find_longest_match returns the in-memory entry without scanning disk!
  store2.put_memory(compat, make_blob(prefix64, 9));
  bf::PrefixSnapshotStore::RestoredView mem_view;
  BF_CHECK(store2.find_longest_match(compat, prompt.data(), static_cast<int32_t>(prompt.size()), 16, mem_view));
  BF_CHECK(mem_view.valid() && !mem_view.from_disk && mem_view.matched_tokens == 64);
  BF_CHECK(mem_view.rope_delta == -7 + 9);

  return 0;
}

}  // namespace

int main() {
  if (test_dual_sam_bounds_and_basic() != 0) return 1;
  if (test_dual_sam_slots_and_antiloop() != 0) return 1;
  if (test_dual_sam_100k_latency_and_no_eviction() != 0) return 1;
  if (test_dual_sam_prompt_only_no_starvation_and_o1_scaling() != 0) return 1;
  if (test_compat_key_digest() != 0) return 1;
  if (test_memory_lru_and_exact_len_guard() != 0) return 1;
  if (test_async_save_and_cold_restart_restore() != 0) return 1;
  if (test_adversarial_corruption_and_collision() != 0) return 1;
  if (test_disk_quota_and_queue_overload() != 0) return 1;
  if (test_50k_64mb_cold_restart_perf() != 0) return 1;
  if (test_snapshot_tmp_reap_and_mem_max_skip() != 0) return 1;

  std::printf("dual_sam_snapshot_test: ALL PASS\n");
  return 0;
}
