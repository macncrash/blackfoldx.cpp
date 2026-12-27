#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "blackfold/qwen4_engine.hpp"

namespace bf {

struct BatchedPrefillRequest {
  std::vector<uint32_t> prompt_tokens;
  int max_new_tokens = 256;
  SamplingParams sampling{};
  uint32_t eos_token_id = 248044;
  uint32_t im_end_token_id = 248046;
  bool ignore_eos = false;
};

class IBatchedModelBackend {
 public:
  virtual ~IBatchedModelBackend() = default;
  virtual int max_slots() const noexcept = 0;

  // Prefill prompt into `slot_id` and output the first generated token.
  virtual bool prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                            const SamplingParams& sampling, uint32_t& first_token,
                            std::string& err) = 0;

  // Optional chunked prefill interleaving: when true, SessionPool interleaves one prefill chunk
  // per decode_batch() step so long prompts never stall active decoding slots.
  virtual bool supports_chunked_prefill() const noexcept { return false; }

  // Reset `slot_id`, restore any cached prefix snapshot, and write `start_offset` (number of
  // matched prefix tokens already restored in [0, prompt_tokens.size() - 1]).
  virtual bool begin_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                                  int& start_offset, std::string& err) {
    (void)slot_id;
    (void)prompt_tokens;
    start_offset = 0;
    (void)err;
    return false;
  }

  // Advance chunked prefill for `slot_id` by one chunk starting at `offset`.
  // Updates `offset`; when `offset == prompt_tokens.size()`, sets `done = true` and `first_token`.
  virtual bool step_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                                 const SamplingParams& sampling, int& offset, bool& done,
                                 uint32_t& first_token, std::string& err) {
    (void)slot_id;
    (void)prompt_tokens;
    (void)sampling;
    (void)offset;
    done = true;
    first_token = 0;
    err = "chunked prefill not supported";
    return false;
  }

  // Optional batched short-prompt prefill: prefill B >= 2 short prompts simultaneously across
  // `slot_ids` in one shared forward pass (amortizing MoE/dense weights across all B prompts).
  // Returning true with `first_tokens.empty()` cleanly falls back to per-slot prefill.
  virtual bool supports_batched_short_prefill() const noexcept { return false; }
  virtual bool prefill_short_batch(const std::vector<int>& slot_ids,
                                   const std::vector<const std::vector<uint32_t>*>& prompts,
                                   const std::vector<SamplingParams>& samplings,
                                   std::vector<uint32_t>& first_tokens,
                                   std::string& err) {
    (void)slot_ids;
    (void)prompts;
    (void)samplings;
    first_tokens.clear();
    (void)err;
    return true;
  }

  // Execute ONE batched decode step across all `slot_ids` simultaneously.
  // `input_tokens[i]` is the last emitted token for `slot_ids[i]`; writes `out_tokens[i]`.
  // Returns false on fatal backend/GPU error (setting `err`).
  virtual bool decode_batch(const std::vector<int>& slot_ids,
                            const std::vector<uint32_t>& input_tokens,
                            const std::vector<SamplingParams>& samplings,
                            std::vector<uint32_t>& out_tokens,
                            std::string& err) = 0;

  // Optional single-slot speculative decoding fast-path (e.g. DFlash2 + Dual-SAM).
  // When true, SessionPool calls decode_single_slot_spec() whenever B == 1, no prefill is in
  // flight, no queued requests are waiting, and no exclusive tasks are pending.
  virtual bool supports_single_slot_spec() const noexcept { return false; }

  // Execute ONE speculative decoding round for `slot_id` starting from `input_token`,
  // writing 1..max_steps tokens into `out_tokens`.
  // Returning true with `out_tokens.empty()` cleanly falls back to normal decode_batch().
  // Returning false signals a fatal backend/GPU error (setting `err`).
  virtual bool decode_single_slot_spec(int slot_id, uint32_t input_token,
                                       const SamplingParams& sampling, int max_steps,
                                       uint32_t eos_token_id, uint32_t im_end_token_id,
                                       std::vector<uint32_t>& out_tokens, std::string& err) {
    (void)slot_id;
    (void)input_token;
    (void)sampling;
    (void)max_steps;
    (void)eos_token_id;
    (void)im_end_token_id;
    out_tokens.clear();
    (void)err;
    return true;
  }

  // Optional multi-slot speculative decoding fast-path for B >= 2 active decode slots.
  // Returning true with `out_tokens.empty()` cleanly falls back to decode_batch().
  virtual bool supports_multi_slot_spec() const noexcept { return false; }
  virtual bool decode_batch_spec(const std::vector<int>& slot_ids,
                                 const std::vector<uint32_t>& input_tokens,
                                 const std::vector<SamplingParams>& samplings,
                                 const std::vector<int>& max_steps,
                                 const std::vector<bool>& ignore_eos,
                                 uint32_t eos_token_id, uint32_t im_end_token_id,
                                 std::vector<std::vector<uint32_t>>& out_tokens,
                                 std::string& err) {
    (void)slot_ids;
    (void)input_tokens;
    (void)samplings;
    (void)max_steps;
    (void)ignore_eos;
    (void)eos_token_id;
    (void)im_end_token_id;
    out_tokens.clear();
    (void)err;
    return true;
  }

  // Reset/free KV/GDN/PLE state for `slot_id`.
  virtual void release_slot(int slot_id) = 0;

  // Maximum total context length (prompt + generated tokens). 0 = unknown/unlimited.
  virtual int max_ctx() const noexcept { return 0; }

  // Recover backend state (e.g. clear poisoned flag, reset stream/slots) after a fatal
  // decode_batch error once all active slots have been released.
  virtual bool recover(std::string& err) {
    (void)err;
    return true;
  }
};

struct SessionPoolOptions {
  int max_active_slots = 8;        // Clamped to backend.max_slots()
  int max_queued_requests = 256;   // Bounded backpressure: reject immediately if queue full
  int tick_interval_ms = 2000;     // Keepalive interval while queued or prefilling (<= 0 disables ticks)
  int max_prefills_per_step = 1;   // Admit at most N prefills per decode cycle for smooth ITL
};

struct SessionPoolStats {
  uint64_t active_slots = 0;
  uint64_t queued_requests = 0;
  uint64_t completed_requests = 0;
  uint64_t failed_requests = 0;
  uint64_t cancelled_requests = 0;
  uint64_t batched_decode_steps = 0;
  uint64_t batched_tokens_emitted = 0;
  uint64_t single_slot_spec_rounds = 0;
  uint64_t single_slot_spec_tokens = 0;
};

struct SessionCallbacks {
  // Return false to cancel the request immediately.
  std::function<bool(uint32_t token_id)> on_token;
  // Optional periodic keepalive while queued (return false to cancel).
  std::function<bool()> on_tick;
  // Optional fast non-blocking cancel check (e.g. poll() on socket).
  std::function<bool()> is_cancelled;
};

struct SessionResult {
  bool ok = false;
  bool cancelled = false;
  std::vector<uint32_t> generated_tokens;
  std::string err;
  double queue_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int cached_prefix_tokens = 0;
};

// Continuous-batching scheduler that multiplexes up to `max_active_slots` concurrent
// generation sessions onto a single dedicated backend/GPU scheduler thread while
// decoupling per-client token streaming onto each caller's own thread.
class SessionPool {
 public:
  explicit SessionPool(IBatchedModelBackend& backend, const SessionPoolOptions& opts = {});
  ~SessionPool();

  SessionPool(const SessionPool&) = delete;
  SessionPool& operator=(const SessionPool&) = delete;

  // Starts the scheduler thread if not already running (idempotent; constructor starts it).
  void start();

  // Stops the scheduler thread cleanly, waking all queued and active callers with
  // error "session pool stopped". Safe to call multiple times and from destructor.
  void stop();

  // Synchronous per-request entry point (called from worker connection threads).
  SessionResult run(const BatchedPrefillRequest& req, const SessionCallbacks& cb = {});

  // Pauses admitting new queued requests, drains all active decoding slots to 0, then
  // executes `fn()` exclusively on the scheduler thread before resuming normal batching.
  // Returns false if the pool is stopped before `fn()` runs.
  bool run_exclusive(std::function<void()> fn);

  // Thread-safe snapshot of current pool statistics.
  SessionPoolStats stats() const;

  // Effective maximum active slots (clamped to backend.max_slots()).
  int max_active_slots() const noexcept { return max_active_slots_; }

  // True while the scheduler thread is active and stop() has not been called.
  bool is_running() const noexcept;

 private:
  struct RequestState;
  struct ExclusiveTask;
  struct InFlightGuard;

  void scheduler_loop();
  void safe_release_slot(int slot_id) noexcept;
  void reap_cancelled_active(std::vector<std::shared_ptr<RequestState>>& active,
                             std::vector<int>& free_slots);
  void shutdown_drain(std::vector<std::shared_ptr<RequestState>>& active,
                      std::vector<int>& free_slots);

  IBatchedModelBackend& backend_;
  int max_active_slots_ = 0;
  int max_queued_requests_ = 256;
  int tick_interval_ms_ = 2000;
  int max_prefills_per_step_ = 1;

  // Lock ordering: join_mu_ -> pool_mu_ -> RequestState::mu / ExclusiveTask::mu (never reversed).
  // Backend calls and user callbacks are NEVER invoked while holding any mutex.
  mutable std::mutex join_mu_;
  mutable std::mutex pool_mu_;
  std::condition_variable pool_cv_;
  std::condition_variable drain_cv_;
  std::deque<std::shared_ptr<RequestState>> queue_;
  std::deque<std::shared_ptr<ExclusiveTask>> exclusive_queue_;
  size_t exclusive_waiters_ = 0;
  size_t in_flight_callers_ = 0;
  size_t active_count_ = 0;
  bool started_ = false;
  bool stopped_ = false;
  bool has_scheduler_tid_ = false;
  std::thread::id scheduler_tid_{};
  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  std::thread scheduler_thread_;

  std::atomic<uint64_t> completed_requests_{0};
  std::atomic<uint64_t> failed_requests_{0};
  std::atomic<uint64_t> cancelled_requests_{0};
  std::atomic<uint64_t> batched_decode_steps_{0};
  std::atomic<uint64_t> batched_tokens_emitted_{0};
  std::atomic<uint64_t> single_slot_spec_rounds_{0};
  std::atomic<uint64_t> single_slot_spec_tokens_{0};
};

}  // namespace bf
