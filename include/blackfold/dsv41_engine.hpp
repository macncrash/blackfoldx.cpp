#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "blackfold/dsv41_config.hpp"
#include "blackfold/dsv41_vision.hpp"

namespace bf::dsv41 {

struct Dsv41EngineOptions {
  std::string model_dir;        // contains config.json
  std::string cache_dir;        // contains rank{r}of{w}-*.bin
  std::string kit_dir;          // contains aot/, cubins/, rope-*.f32, engram.json
  std::string engram_dir;       // contains engram safetensors
  std::string token_map_path;   // dsv41_token_map.json
  std::vector<std::string> rdma_devices;  // e.g. {"rocep1s0f1", "roceP2p1s0f1"}
  std::string master_host = "127.0.0.1";
  uint16_t master_port = 29620;
  uint32_t rank = 0;
  uint32_t world = 2;
  size_t pool_cap = 65536;
  uint32_t max_batch_slots = 8;
  bool use_dspark = true;
  bool use_graphs = true;
  bool use_side_stream = true;
  bool prefix_cache = true;
  std::string spec_mode = "auto";  // "auto" | "dspark" | "copy" | "none"
  bool dual_sam = true;
  int dual_sam_min_match = 8;
};

struct Dsv41GenerateParams {
  int max_tokens = 256;
  float temperature = 0.0f;
  float top_p = 0.95f;
  int top_k = 0;
  uint64_t seed = 42;
  bool ignore_eos = false;
  std::vector<int32_t> stop_token_ids;
};

struct Dsv41GenerateStats {
  size_t prompt_tokens = 0;
  size_t generated_tokens = 0;
  size_t verify_rounds = 0;
  size_t draft_accepted = 0;
  size_t draft_proposed = 0;
  size_t dual_sam_rounds = 0;
  size_t dual_sam_accepted = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double total_ms = 0.0;
  bool hit_eos = false;
  size_t prefix_cache_hit_tokens = 0;
};

using TokenCallback = std::function<bool(int32_t token_id)>;
using TickCallback = std::function<bool()>;

class DeepSeekV41Engine {
 public:
  DeepSeekV41Engine();
  ~DeepSeekV41Engine();
  DeepSeekV41Engine(const DeepSeekV41Engine&) = delete;
  DeepSeekV41Engine& operator=(const DeepSeekV41Engine&) = delete;

  bool load(const Dsv41EngineOptions& opts, std::string& err);
  void unload();

  const Dsv41Config& config() const;
  uint32_t rank() const;
  uint32_t world() const;
  uint32_t num_rdma_rails() const;
  bool is_loaded() const;
  int max_batch_slots() const;
  size_t slot_max_ctx() const;
  bool supports_single_slot_spec() const;
  bool supports_multi_slot_spec() const;
  bool supports_batched_short_prefill() const;
  bool has_vision() const;

  // Rank 0 only: encodes raw PNG/JPEG/BMP/GIF/TGA bytes into [num_tokens, hidden] BF16 span.
  bool encode_image(const uint8_t* data, size_t len, EncodedDsv41Image& out, std::string& err);

  // Rank 0 only: runs full prefill + speculative DSpark decode loop in lockstep with followers.
  bool generate(const std::vector<int32_t>& prompt_ids, const Dsv41GenerateParams& params,
                std::vector<int32_t>& out_tokens, Dsv41GenerateStats& stats,
                const TokenCallback& on_token, std::string& err,
                const TickCallback& on_tick = nullptr);

  // Rank 0 only: multimodal prefill (broadcasts image span embeddings to TP followers) + decode.
  bool generate_multimodal(const std::vector<int32_t>& prompt_ids,
                           const std::vector<Dsv41ImageSpan>& image_spans,
                           const Dsv41GenerateParams& params, std::vector<int32_t>& out_tokens,
                           Dsv41GenerateStats& stats, const TokenCallback& on_token,
                           std::string& err, const TickCallback& on_tick = nullptr);

  // Rank 0 only: continuous-batching multi-slot interface (lockstep across all TP ranks).
  bool begin_prefill_slot(int slot_id, const std::vector<int32_t>& prompt_ids, int& start_offset,
                          std::string& err);
  bool step_prefill_slot(int slot_id, const std::vector<int32_t>& prompt_ids,
                         const Dsv41GenerateParams& params, int& offset, bool& done,
                         int32_t& first_token, std::string& err);
  bool prefill_short_batch(const std::vector<int>& slot_ids,
                           const std::vector<std::vector<int32_t>>& prompts,
                           const std::vector<Dsv41GenerateParams>& params,
                           std::vector<int32_t>& first_tokens, std::string& err);
  bool decode_batch_slots(const std::vector<int>& slot_ids,
                          const std::vector<int32_t>& input_tokens,
                          const std::vector<Dsv41GenerateParams>& params,
                          std::vector<int32_t>& out_tokens, std::string& err);
  bool decode_single_slot_spec(int slot_id, int32_t input_token, const Dsv41GenerateParams& params,
                               int max_steps, std::vector<int32_t>& out_tokens, std::string& err);
  bool decode_batch_slots_spec(const std::vector<int>& slot_ids,
                               const std::vector<int32_t>& input_tokens,
                               const std::vector<Dsv41GenerateParams>& params,
                               const std::vector<int>& max_steps,
                               std::vector<std::vector<int32_t>>& out_tokens, std::string& err);
  void release_slot(int slot_id);

  // Rank 0 only: fast GPU teacher-forced prompt logprobs over `tokens[0..N-1]`.
  // Returns `out_logprobs` of length `tokens.size()` with out_logprobs[0] = NaN
  // and out_logprobs[i] = log P(tokens[i] | tokens[0..i-1]) for i >= 1.
  bool eval_prompt_logprobs(const std::vector<int32_t>& tokens,
                            std::vector<float>& out_logprobs, std::string& err,
                            const TickCallback& on_tick = nullptr);

  // Rank 0 only: runs lockstep prefill on `prompt_ids` and returns last-token collapsed hidden
  // states after each layer ([layers * hidden] FP32) and final collapse_norm output ([hidden] FP32).
  bool dump_prompt_hiddens(const std::vector<int32_t>& prompt_ids,
                           std::vector<float>& out_layer_hiddens,
                           std::vector<float>& out_final_hidden, std::string& err);

  // Rank 0 only: teacher-forced exact logits evaluation over continuation tokens
  // `tokens[prompt_len .. tokens.size())`. Returns per-position top-K `(id, logit)`,
  // exact `logsumexp`, and exact `target_logprob` across full vocab.
  bool eval_teacher_forced_logits(const std::vector<int32_t>& tokens, size_t prompt_len,
                                  uint32_t topk, std::vector<int32_t>& out_ids,
                                  std::vector<float>& out_vals, std::vector<float>& out_logsumexp,
                                  std::vector<float>& out_target_logprob, std::string& err);

  // Follower ranks (1..world-1): blocks serving lockstep commands from Rank 0.
  bool run_follower_loop(std::string& err);

  // Rank 0 only: sends CMD_SHUTDOWN to followers.
  void send_shutdown();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Dynamically extrapolates a linear/YaRN RoPE (cos, sin) table from `avail_rows` to `target_rows`
// while preserving rows `[0, avail_rows)` bit-for-bit. Infers per-dimension angular frequency and
// magnitude directly from the authoritative prefix (with multi-anchor phase unwrapping for FP32
// precision) and verifies linearity across a dense stride of rows before synthesizing
// `[avail_rows, target_rows)`.
// Returns false (leaving rows beyond `avail_rows` unsynthesized) if the table is non-linear/invalid
// or has fewer than 3 rows.
inline bool dsv41_rope_extrapolate_check(std::vector<float>& cos_tbl, std::vector<float>& sin_tbl,
                                         size_t avail_rows, size_t target_rows, size_t half,
                                         double* out_max_verify_err = nullptr) {
  if (half == 0 || avail_rows < 3) return false;
  if (cos_tbl.size() < avail_rows * half || sin_tbl.size() < avail_rows * half) return false;
  if (target_rows <= avail_rows) {
    if (out_max_verify_err) *out_max_verify_err = 0.0;
    return true;
  }

  constexpr double kTwoPi = 6.283185307179586476925286766559;
  std::vector<double> freq(half, 0.0);
  std::vector<double> mag(half, 0.0);

  for (size_t j = 0; j < half; ++j) {
    const double c0 = static_cast<double>(cos_tbl[j]);
    const double s0 = static_cast<double>(sin_tbl[j]);
    const double m = std::hypot(c0, s0);
    if (!std::isfinite(m) || m < 1e-6 || std::fabs(s0) > 1e-4 * m || c0 < 0.0) {
      return false;
    }
    mag[j] = m;

    const double c1 = static_cast<double>(cos_tbl[half + j]);
    const double s1 = static_cast<double>(sin_tbl[half + j]);
    if (!std::isfinite(c1) || !std::isfinite(s1)) return false;
    double w = std::atan2(s1, c1);

    // Iteratively refine frequency via phase unwrapping across exponentially spaced anchors up to
    // avail_rows - 1, achieving ~1e-12 rad/pos accuracy when extrapolating to 2x-4x context.
    size_t p = 2;
    while (p < avail_rows) {
      const double cp = static_cast<double>(cos_tbl[p * half + j]);
      const double sp = static_cast<double>(sin_tbl[p * half + j]);
      if (!std::isfinite(cp) || !std::isfinite(sp)) return false;
      const double obs = std::atan2(sp, cp);
      const double pred = static_cast<double>(p) * w;
      const double delta = std::remainder(obs - pred, kTwoPi);
      w = (pred + delta) / static_cast<double>(p);
      if (p == avail_rows - 1) break;
      const size_t next_p = (p <= (avail_rows - 1) / 8) ? (p * 8) : (avail_rows - 1);
      p = (next_p > p) ? next_p : (avail_rows - 1);
    }
    freq[j] = w;
  }

  // Verify linearity densely across [0, avail_rows): every row for avail_rows <= 256, otherwise
  // {0, 1, 2, min(100, avail-1), avail-1} plus ~256 strided rows spanning the entire table.
  double max_err = 0.0;
  auto verify_row = [&](size_t p) -> bool {
    const double pd = static_cast<double>(p);
    for (size_t j = 0; j < half; ++j) {
      const double ang = pd * freq[j];
      const double ec =
          std::fabs(mag[j] * std::cos(ang) - static_cast<double>(cos_tbl[p * half + j]));
      const double es =
          std::fabs(mag[j] * std::sin(ang) - static_cast<double>(sin_tbl[p * half + j]));
      const double e = std::max(ec, es);
      const double scale_mag = std::max(1.0, mag[j]);
      const double tol =
          (p <= 256)
              ? 1e-4
              : std::min(5e-3 * scale_mag, std::max(1e-4, pd * std::fabs(freq[j]) * 2e-7 * scale_mag));
      if (!std::isfinite(e) || e >= tol) return false;
      if (e > max_err) max_err = e;
    }
    return true;
  };

  const size_t stride = std::max<size_t>(1, avail_rows / 256);
  for (size_t p = 0; p < avail_rows; p += stride) {
    if (!verify_row(p)) return false;
  }
  const size_t anchors[4] = {1, 2, std::min<size_t>(100, avail_rows - 1), avail_rows - 1};
  for (size_t p : anchors) {
    if (!verify_row(p)) return false;
  }
  if (out_max_verify_err) *out_max_verify_err = max_err;

  // Preserve [0, avail_rows) bit-for-bit and synthesize [avail_rows, target_rows).
  cos_tbl.resize(target_rows * half);
  sin_tbl.resize(target_rows * half);
  for (size_t p = avail_rows; p < target_rows; ++p) {
    const double pd = static_cast<double>(p);
    float* c_row = cos_tbl.data() + p * half;
    float* s_row = sin_tbl.data() + p * half;
    for (size_t j = 0; j < half; ++j) {
      const double ang = pd * freq[j];
      c_row[j] = static_cast<float>(mag[j] * std::cos(ang));
      s_row[j] = static_cast<float>(mag[j] * std::sin(ang));
    }
  }
  return true;
}

// Tracks the contiguous absorbed token span [span_start, absorbed) in a slot's DSpark draft
// pool ring. A slot is valid for drafting once it covers either all tokens from position 0
// (span_start == 0) or at least one full sliding attention window (absorbed - span_start >= window).
struct DpoolSpanState {
  bool has_span = false;
  size_t span_start = 0;
  size_t absorbed = 0;
  bool valid = false;

  void reset() noexcept {
    has_span = false;
    span_start = 0;
    absorbed = 0;
    valid = false;
  }

  void set_valid_prefix(size_t pos, size_t window) noexcept {
    (void)window;
    has_span = (pos > 0);
    span_start = 0;
    absorbed = pos;
    valid = (pos > 0);
  }

  void record_slot_absorb(size_t first, size_t end, size_t window) noexcept {
    if (end <= first) return;
    if (has_span && first >= span_start && first <= absorbed) {
      absorbed = end;
    } else {
      has_span = true;
      span_start = first;
      absorbed = end;
    }
    valid = (span_start == 0) || (absorbed - span_start >= window);
  }

  void record_batch_pos(size_t pos, size_t window) noexcept {
    record_slot_absorb(pos, pos + 1, window);
  }
};

// Tracks slot-0 exact terminal-logit cache state across all TP ranks in lockstep.
// `tokens` is only populated on rank 0; all scalar flags stay identical on every rank.
struct ExactHeadState {
  static constexpr uint32_t kModeLiveHit = 3u;
  static constexpr uint32_t kModeCkptHit = 4u;

  size_t len = 0;
  bool live_clean = false;
  bool ckpt_valid = false;
  bool dpool_valid = false;
  std::vector<int32_t> tokens;  // rank 0 only

  void invalidate() noexcept {
    len = 0;
    live_clean = false;
    ckpt_valid = false;
    dpool_valid = false;
    tokens.clear();
  }

  void record_prefill_complete(const int32_t* prompt_ids, size_t prompt_len, bool is_rank0,
                               bool dp_valid) {
    len = prompt_len;
    live_clean = (prompt_len > 0);
    ckpt_valid = false;
    dpool_valid = dp_valid;
    if (is_rank0 && prompt_ids && prompt_len > 0) {
      tokens.assign(prompt_ids, prompt_ids + prompt_len);
    } else if (is_rank0) {
      tokens.clear();
    }
  }

  // Returns kModeLiveHit (3), kModeCkptHit (4), or 0 (miss). Rank 0 only.
  uint32_t match_mode(const int32_t* prompt_ids, size_t prompt_len) const noexcept {
    if (prompt_len == 0 || prompt_len != len || tokens.size() != prompt_len) return 0u;
    if (!live_clean && !ckpt_valid) return 0u;
    if (!prompt_ids || !std::equal(tokens.begin(), tokens.end(), prompt_ids)) return 0u;
    return live_clean ? kModeLiveHit : kModeCkptHit;
  }

  // Called before slot 0's live KV state is modified past `len` by a decode step.
  // Returns true iff the caller should snapshot slot 0 into host checkpoint memory first.
  bool on_slot0_decode_start(bool prefix_cache_enabled) noexcept {
    if (!live_clean) return false;
    live_clean = false;
    return prefix_cache_enabled && !ckpt_valid && len > 0;
  }

  void mark_ckpt_saved() noexcept { ckpt_valid = (len > 0); }

  void on_ckpt_restored() noexcept { live_clean = (len > 0 && ckpt_valid); }

  void on_clear_tail(size_t from_pos) noexcept {
    if (from_pos < len) invalidate();
  }

  void on_other_slot_prefill(size_t slot_cap) noexcept {
    if (len > slot_cap) invalidate();
  }
};

}  // namespace bf::dsv41
