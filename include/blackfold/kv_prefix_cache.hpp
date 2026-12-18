#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bf {

// Lightweight metadata & decision helper for in-place KV prefix caching with
// bounded host-side recurrent/ring checkpoints (used by DeepSeek-V4.1, GLM-5.3,
// and Inkling-2 CUDA engines).
//
// Invariant maintained by every engine using this tracker:
//   - The append-only KV arrays in device VRAM are valid for tokens
//     `active_tokens[0 .. live_len - 1]`.
//   - Live device recurrent/conv/ring state matches `active_tokens[0 .. live_len - 1]`
//     when `live_valid` is true (and `live_len > 0`).
//   - Each stored checkpoint `i` (`0 <= i < checkpoints.size()`) holds a snapshot of
//     all non-append-only state (KDA/conv/sliding-ring/drafter-ring) at exact token
//     position `checkpoints[i].pos <= active_tokens.size()`, and `checkpoints[i].pos`
//     is guaranteed aligned to `align`.
//   - Whenever a new prompt resumes at `resume_pos` (writing fresh KV at positions
//     `>= resume_pos`), `prune_after(resume_pos)` discards any checkpoints with
//     `pos > resume_pos` and truncates `active_tokens` to `resume_pos`, preserving
//     strict mathematical exactness across arbitrarily many turns.

struct KvPrefixMatch {
  enum class Kind : uint8_t {
    None = 0,        // Cold start from position 0 (reset state)
    LiveInPlace = 1, // Resume directly at live device state (zero state restore)
    Checkpoint = 2,  // Restore host checkpoint `checkpoint_slot` and resume at `resume_pos`
  };

  Kind kind = Kind::None;
  size_t resume_pos = 0;       // Token index where incremental prefill starts (< prompt_len)
  uint32_t checkpoint_slot = 0; // Valid when kind == Kind::Checkpoint
};

template <typename Payload>
struct KvPrefixCheckpoint {
  uint32_t slot = 0;
  size_t pos = 0;
  uint64_t aux_digest = 0;
  bool drafter_valid = false;
  Payload payload{};
};

inline uint64_t fnv1a_bytes(const void* data, size_t nbytes, uint64_t seed = 14695981039346656037ull) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = seed;
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

template <typename Payload>
class KvPrefixTracker {
 public:
  explicit KvPrefixTracker(size_t max_checkpoints = 4)
      : max_checkpoints_(std::max<size_t>(1, max_checkpoints)) {}

  void set_max_checkpoints(size_t n) {
    max_checkpoints_ = std::max<size_t>(1, n);
  }
  size_t max_checkpoints() const noexcept { return max_checkpoints_; }

  void clear() {
    active_tokens_.clear();
    live_valid_ = false;
    live_drafter_valid_ = false;
    live_aux_digest_ = 0;
    checkpoints_.clear();
  }

  void invalidate_live_only() {
    live_valid_ = false;
    live_drafter_valid_ = false;
  }

  // Returns the longest common prefix length between `a` and `b`.
  static size_t common_prefix_len(const int32_t* a, size_t a_len,
                                  const int32_t* b, size_t b_len) {
    const size_t lim = std::min(a_len, b_len);
    size_t i = 0;
    while (i < lim && a[i] == b[i]) ++i;
    return i;
  }

  // Compute the best valid resume point for `prompt_ids[0..prompt_len-1]`.
  // Guarantees:
  //   - `resume_pos < prompt_len` (always leaves >= 1 tail token to compute final logits)
  //   - `resume_pos % align == 0`
  //   - `aux_digest` matches (e.g. vision embeddings digest, 0 for text-only)
  //   - if `require_drafter` is true, only matches states with valid drafter ring state.
  KvPrefixMatch match(const int32_t* prompt_ids, size_t prompt_len, size_t align = 1,
                      bool require_drafter = false, uint64_t aux_digest = 0) const {
    KvPrefixMatch best{};
    if (prompt_len <= 1 || active_tokens_.empty()) return best;
    const size_t step = std::max<size_t>(1, align);
    const size_t lcp = common_prefix_len(prompt_ids, prompt_len,
                                         active_tokens_.data(), active_tokens_.size());
    if (lcp == 0) return best;

    // Maximum strictly-less-than-prompt_len prefix position we are allowed to resume at.
    const size_t max_resume = prompt_len - 1;

    // 1. Live in-place state: usable if the entire live sequence is an exact prefix of
    //    `prompt_ids` (leaving >= 1 new token) and aligned.
    if (live_valid_ && live_aux_digest_ == aux_digest &&
        (!require_drafter || live_drafter_valid_)) {
      const size_t live_len = active_tokens_.size();
      if (live_len > 0 && live_len <= lcp && live_len <= max_resume && (live_len % step) == 0) {
        best.kind = KvPrefixMatch::Kind::LiveInPlace;
        best.resume_pos = live_len;
      }
    }

    // 2. Host checkpoints along the active VRAM KV sequence: pick the deepest valid one.
    for (const auto& ckpt : checkpoints_) {
      if (ckpt.pos == 0 || ckpt.pos > lcp || ckpt.pos > max_resume) continue;
      if ((ckpt.pos % step) != 0) continue;
      if (ckpt.aux_digest != aux_digest) continue;
      if (require_drafter && !ckpt.drafter_valid) continue;
      if (ckpt.pos > best.resume_pos) {
        best.kind = KvPrefixMatch::Kind::Checkpoint;
        best.resume_pos = ckpt.pos;
        best.checkpoint_slot = ckpt.slot;
      }
    }

    return best;
  }

  // Call right before overwriting device KV positions `>= resume_pos`.
  // Discards any checkpoints strictly beyond `resume_pos` and updates `active_tokens_`
  // to the preserved prefix `[0 .. resume_pos - 1]`.
  void prepare_write_from(size_t resume_pos, uint64_t aux_digest = 0) {
    if (resume_pos == 0) {
      clear();
      live_aux_digest_ = aux_digest;
      return;
    }
    if (resume_pos < active_tokens_.size()) {
      active_tokens_.resize(resume_pos);
    }
    checkpoints_.erase(
        std::remove_if(checkpoints_.begin(), checkpoints_.end(),
                       [resume_pos, aux_digest](const KvPrefixCheckpoint<Payload>& c) {
                         return c.pos > resume_pos || c.aux_digest != aux_digest;
                       }),
        checkpoints_.end());
    live_aux_digest_ = aux_digest;
    live_valid_ = false;
  }

  // Record that device KV + live state now hold `tokens[0 .. len - 1]`.
  void set_live(const int32_t* tokens, size_t len, bool drafter_valid, uint64_t aux_digest = 0) {
    active_tokens_.assign(tokens, tokens + len);
    live_valid_ = (len > 0);
    live_drafter_valid_ = drafter_valid;
    live_aux_digest_ = aux_digest;
  }

  // Reserve/select a slot index `0 .. max_checkpoints - 1` for saving a checkpoint at `pos`.
  // If a checkpoint already exists at `pos`, reuses its slot. Otherwise allocates a free slot,
  // or evicts the oldest middle checkpoint while preserving the earliest root/system checkpoint
  // (when `max_checkpoints >= 2`) so branching sessions keep their shared system prompt warm.
  uint32_t choose_checkpoint_slot(size_t pos) const {
    for (const auto& c : checkpoints_) {
      if (c.pos == pos) return c.slot;
    }
    for (uint32_t s = 0; s < static_cast<uint32_t>(max_checkpoints_); ++s) {
      bool used = false;
      for (const auto& c : checkpoints_) {
        if (c.slot == s) {
          used = true;
          break;
        }
      }
      if (!used) return s;
    }
    // Evict the smallest non-root checkpoint (index 1 if sorted by pos) when >= 2 checkpoints,
    // so both the earliest root prefix and the most recent turns survive.
    std::vector<size_t> order(checkpoints_.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [this](size_t a, size_t b) {
      return checkpoints_[a].pos < checkpoints_[b].pos;
    });
    const size_t victim = (order.size() >= 2) ? order[1] : order[0];
    return checkpoints_[victim].slot;
  }

  // Insert or replace a checkpoint in `slot` at `pos`.
  KvPrefixCheckpoint<Payload>& upsert_checkpoint(uint32_t slot, size_t pos, bool drafter_valid,
                                                 uint64_t aux_digest = 0) {
    for (auto& c : checkpoints_) {
      if (c.slot == slot) {
        c.pos = pos;
        c.drafter_valid = drafter_valid;
        c.aux_digest = aux_digest;
        return c;
      }
    }
    KvPrefixCheckpoint<Payload> fresh{};
    fresh.slot = slot;
    fresh.pos = pos;
    fresh.drafter_valid = drafter_valid;
    fresh.aux_digest = aux_digest;
    checkpoints_.push_back(std::move(fresh));
    return checkpoints_.back();
  }

  const KvPrefixCheckpoint<Payload>* find_slot(uint32_t slot) const {
    for (const auto& c : checkpoints_) {
      if (c.slot == slot) return &c;
    }
    return nullptr;
  }

  void erase_checkpoint_slot(uint32_t slot) {
    checkpoints_.erase(
        std::remove_if(checkpoints_.begin(), checkpoints_.end(),
                       [slot](const KvPrefixCheckpoint<Payload>& c) { return c.slot == slot; }),
        checkpoints_.end());
  }

  // Compute the optimal pre-tail checkpoint position for a prompt of length `prompt_len`
  // aligned to `align`, leaving 1..align tail tokens so an exact repeat of this prompt
  // still achieves a cache hit while recomputing only the final tail logits.
  // Returns 0 if the prompt is too short to split.
  static size_t pre_tail_pos(size_t prompt_len, size_t align = 1, size_t min_prefix = 16) {
    const size_t step = std::max<size_t>(1, align);
    if (prompt_len <= std::max(min_prefix, step)) return 0;
    const size_t p = ((prompt_len - 1) / step) * step;
    return (p >= min_prefix) ? p : 0;
  }

  size_t live_len() const { return live_valid_ ? active_tokens_.size() : 0; }
  size_t checkpoint_count() const { return checkpoints_.size(); }
  const std::vector<int32_t>& active_tokens() const { return active_tokens_; }

 private:
  size_t max_checkpoints_ = 4;
  std::vector<int32_t> active_tokens_;
  bool live_valid_ = false;
  bool live_drafter_valid_ = false;
  uint64_t live_aux_digest_ = 0;
  std::vector<KvPrefixCheckpoint<Payload>> checkpoints_;
};

}  // namespace bf
