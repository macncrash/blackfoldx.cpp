#pragma once

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace bf {

struct DualSamQueryResult {
  int32_t match_len = 0;      // Exact suffix match length in tokens (0 if no match)
  int32_t match_cnt = 0;      // Number of valid candidate 4-gram matches scanned
  int32_t source = 0;         // 0 = prompt-bounded match, 1 = unbounded history match
  int32_t avail_len = 0;      // Available continuation tokens after best match within bound
  int32_t recommended_k = 0;  // Number of draft tokens written to out_draft (<= req_k)
};

// Prompt-bounded Dual-SAM v2 suffix continuation drafter.
// Uses an intrusive 4-gram reverse chain per session slot:
// - Zero bucket-cap eviction across 1M+ token repositories
// - O(delta) incremental append when history extends the previous prefix
// - Automatic clear + rebuild when history diverges or shrinks
// - Bounded reverse-chain scan (kMaxScan hops) for guaranteed < 20 us latency
// - Anti-loop guard: when prompt_bound > 0, restricts match positions and drafted
//   continuations strictly to indices < min(end_i, prompt_bound)
class DualSamDrafter {
 public:
  static constexpr int kMaxSlots = 64;
  static constexpr int32_t kMaxScan = 512;

  DualSamDrafter() = default;
  ~DualSamDrafter() = default;

  DualSamDrafter(const DualSamDrafter&) = delete;
  DualSamDrafter& operator=(const DualSamDrafter&) = delete;
  DualSamDrafter(DualSamDrafter&&) noexcept = default;
  DualSamDrafter& operator=(DualSamDrafter&&) noexcept = default;

  void clear(int slot = 0);
  void clear_all();

  // Returns the number of tokens currently indexed in the given slot (0 if invalid slot).
  int32_t indexed_length(int slot = 0) const noexcept;

  // Indexes prompt[0..prompt_len) into the given slot once per request.
  // Performs an exact prefix check so multi-turn prompt extensions append in O(delta),
  // while diverged or shorter prompts cleanly clear and rebuild.
  void index_prompt(int slot, const int32_t* prompt, int32_t prompt_len);

  // Strictly O(1) tail query against an already-indexed slot (zero memcmp, zero indexing).
  // Matches the suffix of hist[0..hist_len) against the slot's indexed tokens, bounded to
  // indices < min(hist_len - 1, prompt_bound, indexed_length) when prompt_bound > 0.
  int32_t query_from_tail(int slot,
                          const int32_t* hist,
                          int32_t hist_len,
                          int32_t min_match,
                          int32_t max_match,
                          int32_t req_k,
                          int32_t prompt_bound,
                          int32_t* out_draft,
                          DualSamQueryResult* out_res = nullptr) const;

  // Synchronizes the slot's 4-gram index and drafts up to req_k continuation tokens into out_draft.
  // When prompt_bound > 0, indexes strictly [0, min(hist_len, prompt_bound)) so generated tokens
  // never pollute or starve kMaxScan, using an O(1) prefix-window check on subsequent steps.
  //
  // Parameters:
  //   slot         - Session slot in [0, kMaxSlots).
  //   hist         - Full token history buffer of length hist_len.
  //   hist_len     - Number of tokens in hist (must be >= 4).
  //   min_match    - Minimum required suffix match length (clamped to >= 4).
  //   max_match    - Maximum suffix match length to compare (<= 0 defaults to max(64, min_match)).
  //   req_k        - Maximum number of draft tokens requested (must be > 0).
  //   prompt_bound - Anti-loop guard: if > 0, strictly restricts indexed tokens, candidate match end
  //                  positions, and drafted continuation tokens to indices < min(hist_len - 1, prompt_bound).
  //                  If <= 0, searches all history indices < hist_len - 1.
  //   out_draft    - Output buffer with capacity >= req_k (must be non-null).
  //   out_res      - Optional detailed query metrics (zeroed on entry if non-null).
  //
  // Returns the number of draft tokens written to out_draft (in [0, req_k]; 0 if no match).
  int32_t query_and_update(int slot,
                           const int32_t* hist,
                           int32_t hist_len,
                           int32_t min_match,
                           int32_t max_match,
                           int32_t req_k,
                           int32_t prompt_bound,
                           int32_t* out_draft,
                           DualSamQueryResult* out_res = nullptr);

 private:
  struct SlotState {
    std::vector<int32_t> toks;
    std::vector<int32_t> prev_same;
    std::unordered_map<uint64_t, int32_t> head4;
    int32_t last_bound = 0;
    uint64_t prefix_fingerprint = 0;

    void clear();
    void append_range(const int32_t* src, size_t target_len);
    void sync_exact(const int32_t* src, int32_t target_len, int32_t bound);
    void sync_fast(const int32_t* hist, int32_t target_len, int32_t bound);
  };

  std::array<SlotState, kMaxSlots> slots_;
};

}  // namespace bf
