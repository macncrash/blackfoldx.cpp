#include "blackfold/session_pool.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <utility>

#include "blackfold/pcore_pin.hpp"

namespace bf {

namespace {

using SteadyClock = std::chrono::steady_clock;

thread_local const SessionPool* t_caller_pool = nullptr;

double elapsed_ms(SteadyClock::time_point start) {
  const auto dt = SteadyClock::now() - start;
  return std::chrono::duration<double, std::milli>(dt).count();
}

// Keep `free_slots` sorted descending so `free_slots.back()` is always the lowest free slot ID
// (preferring slot 0 for DFlash2 CUDA Graph single-slot speculative decoding).
void return_free_slot(std::vector<int>& free_slots, int slot_id) {
  auto it = std::lower_bound(free_slots.begin(), free_slots.end(), slot_id, std::greater<int>());
  if (it != free_slots.end() && *it == slot_id) return;
  free_slots.insert(it, slot_id);
}

}  // namespace

struct SessionPool::RequestState {
  enum class Phase : uint8_t {
    Queued,
    Prefilling,
    Decoding,
    Finished,
  };

  BatchedPrefillRequest req;
  SteadyClock::time_point enqueue_time{};

  // Protected by pool_mu_:
  bool in_queue = false;

  // Set by caller thread (on cancel); polled by scheduler thread at every step boundary.
  std::atomic<bool> cancelled{false};

  // Protected by mu:
  std::mutex mu;
  std::condition_variable cv;
  Phase phase = Phase::Queued;
  std::deque<uint32_t> pending_tokens;
  bool done = false;
  bool ok = false;
  bool stopped_by_cancel = false;
  std::string err;
  double queue_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int cached_prefix_tokens = 0;

  // Scheduler-thread-only state (never accessed by caller thread):
  int slot_id = -1;
  int prefill_offset = 0;
  SteadyClock::time_point prefill_start_time{};
  uint32_t last_token = 0;
  int emitted_count = 0;
  SteadyClock::time_point decode_start_time{};
};

struct SessionPool::ExclusiveTask {
  std::function<void()> fn;
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  bool ok = false;
  std::exception_ptr eptr;
};

struct SessionPool::InFlightGuard {
  SessionPool* pool = nullptr;
  const SessionPool* prev_tls = nullptr;
  bool active = false;

  explicit InFlightGuard(SessionPool* p) : pool(p) {}

  bool enter() {
    std::lock_guard<std::mutex> plock(pool->pool_mu_);
    if (pool->stopped_) return false;
    ++pool->in_flight_callers_;
    active = true;
    prev_tls = t_caller_pool;
    t_caller_pool = pool;
    return true;
  }

  ~InFlightGuard() {
    if (!active) return;
    t_caller_pool = prev_tls;
    std::lock_guard<std::mutex> plock(pool->pool_mu_);
    if (--pool->in_flight_callers_ == 0) {
      pool->drain_cv_.notify_all();
    }
  }

  InFlightGuard(const InFlightGuard&) = delete;
  InFlightGuard& operator=(const InFlightGuard&) = delete;
};

SessionPool::SessionPool(IBatchedModelBackend& backend, const SessionPoolOptions& opts)
    : backend_(backend),
      max_queued_requests_(std::max(0, opts.max_queued_requests)),
      tick_interval_ms_(opts.tick_interval_ms),
      max_prefills_per_step_(std::max(1, opts.max_prefills_per_step)) {
  const int backend_slots = backend_.max_slots();
  if (backend_slots <= 0) {
    max_active_slots_ = 0;
  } else {
    max_active_slots_ = std::clamp(opts.max_active_slots, 1, backend_slots);
  }
  start();
}

SessionPool::~SessionPool() { stop(); }

void SessionPool::start() {
  std::lock_guard<std::mutex> jlock(join_mu_);
  std::lock_guard<std::mutex> plock(pool_mu_);
  if (started_ || stopped_) return;
  started_ = true;
  running_.store(true, std::memory_order_release);
  scheduler_thread_ = std::thread(&SessionPool::scheduler_loop, this);
}

void SessionPool::stop() {
  bool on_scheduler = false;
  {
    std::lock_guard<std::mutex> plock(pool_mu_);
    stopped_ = true;
    stop_requested_.store(true, std::memory_order_release);
    running_.store(false, std::memory_order_release);
    on_scheduler = (has_scheduler_tid_ && scheduler_tid_ == std::this_thread::get_id());
  }
  pool_cv_.notify_all();

  {
    std::lock_guard<std::mutex> jlock(join_mu_);
    if (scheduler_thread_.joinable() &&
        scheduler_thread_.get_id() != std::this_thread::get_id()) {
      scheduler_thread_.join();
    }
  }

  if (!on_scheduler && t_caller_pool != this) {
    std::unique_lock<std::mutex> plock(pool_mu_);
    drain_cv_.wait(plock, [&]() { return in_flight_callers_ == 0; });
  }
}

bool SessionPool::is_running() const noexcept {
  return running_.load(std::memory_order_acquire);
}

SessionPoolStats SessionPool::stats() const {
  SessionPoolStats s{};
  {
    std::lock_guard<std::mutex> plock(pool_mu_);
    s.active_slots = static_cast<uint64_t>(active_count_);
    s.queued_requests = static_cast<uint64_t>(queue_.size());
  }
  s.completed_requests = completed_requests_.load(std::memory_order_relaxed);
  s.failed_requests = failed_requests_.load(std::memory_order_relaxed);
  s.cancelled_requests = cancelled_requests_.load(std::memory_order_relaxed);
  s.batched_decode_steps = batched_decode_steps_.load(std::memory_order_relaxed);
  s.batched_tokens_emitted = batched_tokens_emitted_.load(std::memory_order_relaxed);
  s.single_slot_spec_rounds = single_slot_spec_rounds_.load(std::memory_order_relaxed);
  s.single_slot_spec_tokens = single_slot_spec_tokens_.load(std::memory_order_relaxed);
  return s;
}

SessionResult SessionPool::run(const BatchedPrefillRequest& req, const SessionCallbacks& cb) {
  SessionResult result{};
  InFlightGuard caller_guard(this);
  if (!caller_guard.enter()) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    result.ok = false;
    result.err = "session pool stopped";
    return result;
  }

  if (req.prompt_tokens.empty()) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    result.ok = false;
    result.err = "empty prompt";
    return result;
  }
  if (req.max_new_tokens < 0) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    result.ok = false;
    result.err = "negative max_new_tokens";
    return result;
  }
  if (cb.is_cancelled && cb.is_cancelled()) {
    cancelled_requests_.fetch_add(1, std::memory_order_relaxed);
    result.ok = false;
    result.cancelled = true;
    return result;
  }
  if (max_active_slots_ <= 0) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    result.ok = false;
    result.err = "backend has no available slots";
    return result;
  }

  int effective_max_new_tokens = req.max_new_tokens;
  const int max_ctx = backend_.max_ctx();
  if (max_ctx > 0) {
    if (req.prompt_tokens.size() >= static_cast<size_t>(max_ctx)) {
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      result.ok = false;
      result.err = "prompt length exceeds max_ctx";
      return result;
    }
    const int remaining_ctx = max_ctx - static_cast<int>(req.prompt_tokens.size());
    effective_max_new_tokens = std::min(effective_max_new_tokens, remaining_ctx);
  }

  if (effective_max_new_tokens == 0) {
    std::lock_guard<std::mutex> plock(pool_mu_);
    if (stopped_) {
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      result.ok = false;
      result.err = "session pool stopped";
      return result;
    }
    completed_requests_.fetch_add(1, std::memory_order_relaxed);
    result.ok = true;
    return result;
  }

  auto state = std::make_shared<RequestState>();
  state->req = req;
  state->req.max_new_tokens = effective_max_new_tokens;
  state->enqueue_time = SteadyClock::now();

  {
    std::lock_guard<std::mutex> plock(pool_mu_);
    if (stopped_) {
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      result.ok = false;
      result.err = "session pool stopped";
      return result;
    }
    const size_t total_capacity =
        static_cast<size_t>(max_active_slots_) + static_cast<size_t>(max_queued_requests_);
    if (active_count_ + queue_.size() >= total_capacity) {
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      result.ok = false;
      result.err = "session pool queue full";
      return result;
    }
    state->in_queue = true;
    queue_.push_back(state);
  }
  pool_cv_.notify_one();

  auto trigger_cancel = [&]() {
    state->cancelled.store(true, std::memory_order_release);
    // Fast path: if still queued, remove directly under pool_mu_ without waiting for GPU.
    {
      std::lock_guard<std::mutex> plock(pool_mu_);
      if (state->in_queue) {
        auto it = std::find(queue_.begin(), queue_.end(), state);
        if (it != queue_.end()) {
          queue_.erase(it);
        }
        state->in_queue = false;
        {
          std::lock_guard<std::mutex> rlock(state->mu);
          state->queue_ms = elapsed_ms(state->enqueue_time);
          state->phase = RequestState::Phase::Finished;
          state->done = true;
          state->stopped_by_cancel = true;
          state->ok = false;
        }
        return;
      }
    }
    pool_cv_.notify_one();
  };

  std::vector<uint32_t> batch;
  bool local_cancelled = false;
  const bool ticks_enabled = (tick_interval_ms_ > 0 && static_cast<bool>(cb.on_tick));
  const auto tick_period = std::chrono::milliseconds(std::max(1, tick_interval_ms_));
  auto next_tick = state->enqueue_time + tick_period;
  constexpr auto kCancelPollInterval = std::chrono::milliseconds(20);

  while (true) {
    batch.clear();
    bool is_done = false;
    RequestState::Phase cur_phase = RequestState::Phase::Queued;

    {
      std::unique_lock<std::mutex> rlock(state->mu);
      auto has_event = [&]() {
        return state->done || (!local_cancelled && !state->pending_tokens.empty());
      };

      if (!has_event()) {
        if (local_cancelled) {
          state->cv.wait(rlock, [&]() { return state->done; });
        } else {
          const bool need_tick =
              (ticks_enabled && (state->phase == RequestState::Phase::Queued ||
                                 state->phase == RequestState::Phase::Prefilling));
          const bool need_cancel_poll = static_cast<bool>(cb.is_cancelled);
          if (need_tick || need_cancel_poll) {
            const auto now = SteadyClock::now();
            auto deadline = now + kCancelPollInterval;
            if (need_tick && need_cancel_poll) {
              deadline = std::min(next_tick, now + kCancelPollInterval);
            } else if (need_tick) {
              deadline = next_tick;
            }
            state->cv.wait_until(rlock, deadline, has_event);
          } else {
            state->cv.wait(rlock, has_event);
          }
        }
      }

      if (!local_cancelled && !state->pending_tokens.empty()) {
        batch.assign(state->pending_tokens.begin(), state->pending_tokens.end());
        state->pending_tokens.clear();
      }
      cur_phase = state->phase;
      is_done = state->done;
    }

    // Deliver all pending tokens on caller thread with ZERO locks held.
    if (!local_cancelled && !batch.empty()) {
      for (uint32_t tok : batch) {
        if (cb.is_cancelled && cb.is_cancelled()) {
          local_cancelled = true;
          trigger_cancel();
          break;
        }
        result.generated_tokens.push_back(tok);
        if (cb.on_token && !cb.on_token(tok)) {
          local_cancelled = true;
          trigger_cancel();
          break;
        }
      }
    }

    if (is_done) {
      break;
    }

    if (local_cancelled) {
      continue;
    }

    if (cb.is_cancelled && cb.is_cancelled()) {
      local_cancelled = true;
      trigger_cancel();
      continue;
    }

    if (ticks_enabled && (cur_phase == RequestState::Phase::Queued ||
                          cur_phase == RequestState::Phase::Prefilling)) {
      const auto now = SteadyClock::now();
      if (now >= next_tick) {
        next_tick = now + tick_period;
        if (!cb.on_tick()) {
          local_cancelled = true;
          trigger_cancel();
          continue;
        }
      }
    }
  }

  {
    std::lock_guard<std::mutex> rlock(state->mu);
    result.queue_ms = state->queue_ms;
    result.prefill_ms = state->prefill_ms;
    result.decode_ms = state->decode_ms;
    result.cached_prefix_tokens = state->cached_prefix_tokens;
    if (state->done && !state->stopped_by_cancel && state->ok) {
      result.ok = true;
      result.cancelled = false;
      result.err.clear();
    } else if (local_cancelled || state->stopped_by_cancel) {
      result.ok = false;
      result.cancelled = true;
      result.err.clear();
    } else {
      result.ok = state->ok;
      result.cancelled = false;
      result.err = state->err;
    }
  }

  if (result.cancelled) {
    cancelled_requests_.fetch_add(1, std::memory_order_relaxed);
  } else if (result.ok) {
    completed_requests_.fetch_add(1, std::memory_order_relaxed);
  } else {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
  }
  return result;
}

bool SessionPool::run_exclusive(std::function<void()> fn) {
  InFlightGuard caller_guard(this);
  if (!caller_guard.enter()) {
    return false;
  }
  if (!fn) {
    return true;
  }

  auto task = std::make_shared<ExclusiveTask>();
  task->fn = std::move(fn);
  {
    std::unique_lock<std::mutex> plock(pool_mu_);
    if (stopped_) {
      return false;
    }
    if (has_scheduler_tid_ && scheduler_tid_ == std::this_thread::get_id()) {
      plock.unlock();
      task->fn();
      return true;
    }
    ++exclusive_waiters_;
    exclusive_queue_.push_back(task);
  }
  pool_cv_.notify_one();

  {
    std::unique_lock<std::mutex> tlock(task->mu);
    task->cv.wait(tlock, [&]() { return task->done; });
  }
  if (task->eptr) {
    std::rethrow_exception(task->eptr);
  }
  return task->ok;
}

void SessionPool::safe_release_slot(int slot_id) noexcept {
  try {
    backend_.release_slot(slot_id);
  } catch (...) {
  }
}

void SessionPool::reap_cancelled_active(std::vector<std::shared_ptr<RequestState>>& active,
                                        std::vector<int>& free_slots) {
  size_t write_idx = 0;
  size_t released = 0;
  for (size_t i = 0; i < active.size(); ++i) {
    auto& st = active[i];
    if (st->cancelled.load(std::memory_order_acquire)) {
      safe_release_slot(st->slot_id);
      return_free_slot(free_slots, st->slot_id);
      ++released;
      {
        std::lock_guard<std::mutex> rlock(st->mu);
        st->decode_ms = elapsed_ms(st->decode_start_time);
        st->phase = RequestState::Phase::Finished;
        st->done = true;
        st->stopped_by_cancel = true;
        st->ok = false;
      }
      st->cv.notify_one();
    } else {
      if (write_idx != i) {
        active[write_idx] = std::move(st);
      }
      ++write_idx;
    }
  }
  active.resize(write_idx);
  if (released > 0) {
    std::lock_guard<std::mutex> plock(pool_mu_);
    active_count_ -= released;
  }
}

void SessionPool::shutdown_drain(std::vector<std::shared_ptr<RequestState>>& active,
                                 std::vector<int>& free_slots) {
  for (auto& st : active) {
    safe_release_slot(st->slot_id);
    return_free_slot(free_slots, st->slot_id);
    const bool was_cancelled = st->cancelled.load(std::memory_order_acquire);
    {
      std::lock_guard<std::mutex> rlock(st->mu);
      st->decode_ms = elapsed_ms(st->decode_start_time);
      st->phase = RequestState::Phase::Finished;
      st->done = true;
      if (was_cancelled) {
        st->stopped_by_cancel = true;
        st->ok = false;
      } else {
        st->ok = false;
        st->err = "session pool stopped";
      }
    }
    st->cv.notify_one();
  }
  active.clear();

  std::deque<std::shared_ptr<RequestState>> remaining;
  std::deque<std::shared_ptr<ExclusiveTask>> remaining_excl;
  {
    std::lock_guard<std::mutex> plock(pool_mu_);
    active_count_ = 0;
    remaining.swap(queue_);
    for (auto& st : remaining) {
      st->in_queue = false;
    }
    remaining_excl.swap(exclusive_queue_);
    exclusive_waiters_ = 0;
  }

  for (auto& st : remaining) {
    const bool was_cancelled = st->cancelled.load(std::memory_order_acquire);
    {
      std::lock_guard<std::mutex> rlock(st->mu);
      st->queue_ms = elapsed_ms(st->enqueue_time);
      st->phase = RequestState::Phase::Finished;
      st->done = true;
      if (was_cancelled) {
        st->stopped_by_cancel = true;
        st->ok = false;
      } else {
        st->ok = false;
        st->err = "session pool stopped";
      }
    }
    st->cv.notify_one();
  }

  for (auto& task : remaining_excl) {
    {
      std::lock_guard<std::mutex> tlock(task->mu);
      task->ok = false;
      task->done = true;
    }
    task->cv.notify_one();
  }
}

void SessionPool::scheduler_loop() {
  bf::pin_to_gb10_pcores(false);
  {
    std::lock_guard<std::mutex> plock(pool_mu_);
    scheduler_tid_ = std::this_thread::get_id();
    has_scheduler_tid_ = true;
  }

  std::vector<int> free_slots;
  free_slots.reserve(static_cast<size_t>(std::max(0, max_active_slots_)));
  for (int s = max_active_slots_ - 1; s >= 0; --s) {
    free_slots.push_back(s);
  }

  std::vector<std::shared_ptr<RequestState>> active;
  active.reserve(static_cast<size_t>(std::max(0, max_active_slots_)));
  std::shared_ptr<RequestState> prefilling_req;
  const bool chunked_prefill = backend_.supports_chunked_prefill();

  auto release_prefilling = [&](bool cancelled, const std::string& perr) {
    if (!prefilling_req) return;
    auto st = std::move(prefilling_req);
    safe_release_slot(st->slot_id);
    return_free_slot(free_slots, st->slot_id);
    {
      std::lock_guard<std::mutex> plock(pool_mu_);
      if (active_count_ > 0) --active_count_;
    }
    const double p_ms = elapsed_ms(st->prefill_start_time);
    {
      std::lock_guard<std::mutex> rlock(st->mu);
      st->prefill_ms = p_ms;
      st->phase = RequestState::Phase::Finished;
      st->done = true;
      st->ok = false;
      if (cancelled) {
        st->stopped_by_cancel = true;
      } else {
        st->err = perr.empty() ? "chunked prefill failed" : perr;
      }
    }
    st->cv.notify_one();
  };

  // Reusable batch scratch buffers (zero steady-state heap allocations).
  std::vector<int> slot_ids;
  std::vector<uint32_t> input_tokens;
  std::vector<SamplingParams> samplings;
  std::vector<uint32_t> out_tokens;
  std::vector<uint32_t> spec_out;
  std::vector<int> batch_spec_max_steps;
  std::vector<bool> batch_spec_ignore_eos;
  std::vector<std::vector<uint32_t>> batch_spec_out;
  slot_ids.reserve(static_cast<size_t>(std::max(0, max_active_slots_)));
  input_tokens.reserve(static_cast<size_t>(std::max(0, max_active_slots_)));
  samplings.reserve(static_cast<size_t>(std::max(0, max_active_slots_)));
  out_tokens.reserve(static_cast<size_t>(std::max(0, max_active_slots_)));
  spec_out.reserve(64);
  batch_spec_max_steps.reserve(static_cast<size_t>(std::max(0, max_active_slots_)));
  batch_spec_ignore_eos.reserve(static_cast<size_t>(std::max(0, max_active_slots_)));
  batch_spec_out.reserve(static_cast<size_t>(std::max(0, max_active_slots_)));

  while (true) {
    if (stop_requested_.load(std::memory_order_acquire)) {
      if (prefilling_req) {
        release_prefilling(prefilling_req->cancelled.load(std::memory_order_acquire),
                           "session pool stopped");
      }
      shutdown_drain(active, free_slots);
      break;
    }

    reap_cancelled_active(active, free_slots);
    if (prefilling_req && prefilling_req->cancelled.load(std::memory_order_acquire)) {
      release_prefilling(/*cancelled=*/true, {});
    }

    // When all active and prefilling slots have drained to 0, service any exclusive GPU tasks
    // first, or wait for new work when idle.
    if (active.empty() && !prefilling_req) {
      std::shared_ptr<ExclusiveTask> excl_task;
      {
        std::unique_lock<std::mutex> plock(pool_mu_);
        pool_cv_.wait(plock, [&]() {
          return stopped_ || !exclusive_queue_.empty() || !queue_.empty();
        });
        if (stopped_) {
          plock.unlock();
          shutdown_drain(active, free_slots);
          break;
        }
        if (!exclusive_queue_.empty()) {
          excl_task = std::move(exclusive_queue_.front());
          exclusive_queue_.pop_front();
          if (exclusive_waiters_ > 0) --exclusive_waiters_;
        }
      }
      if (excl_task) {
        bool ok = false;
        std::exception_ptr eptr;
        try {
          excl_task->fn();
          ok = true;
        } catch (...) {
          eptr = std::current_exception();
          ok = false;
        }
        {
          std::lock_guard<std::mutex> tlock(excl_task->mu);
          excl_task->ok = ok;
          excl_task->eptr = eptr;
          excl_task->done = true;
        }
        excl_task->cv.notify_one();
        continue;
      }
    }

    // Multi-slot batched short-prompt prefill: whenever >= 2 short prompts (<= 128 tok each)
    // are queued together and >= 2 slots are free (whether idle or staggered after request #1),
    // prefill up to 8 of them in one shared forward pass so MoE/dense weights are read ONCE
    // instead of B times and all B slots enter lockstep decode together.
    bool did_short_batch = false;
    if (!prefilling_req && backend_.supports_batched_short_prefill() &&
        free_slots.size() >= 2 && !stop_requested_.load(std::memory_order_acquire)) {
      constexpr size_t kBatchShortMaxPromptLen = 512;
      constexpr size_t kBatchShortMaxTotalTokens = 4096;
      static const int coalesce_us = [] {
        if (const char* e = std::getenv("BLACKFOLD_SESSION_SHORT_COALESCE_US"); e && e[0]) {
          const long v = std::strtol(e, nullptr, 10);
          return (v > 0) ? static_cast<int>(std::min<long>(v, 15000)) : 0;
        }
        return 5000;  // 5ms idle micro-coalesce so simultaneous C=4/C=8 HTTP arrivals batch in 1 pass
      }();
      std::vector<std::shared_ptr<RequestState>> batch_reqs;
      {
        std::unique_lock<std::mutex> plock(pool_mu_);
        // When completely idle and 1+ short prompts have just arrived (but fewer than want_q),
        // wait briefly for concurrent HTTP requests in a burst to finish tokenizing & enqueueing
        // so all B slots enter a SINGLE batched prefill instead of splitting 1 + (B-1).
        if (coalesce_us > 0 && active.empty() && !stopped_ && exclusive_waiters_ == 0 &&
            !queue_.empty() && !queue_.front()->cancelled.load(std::memory_order_acquire)) {
          const size_t pl0 = queue_.front()->req.prompt_tokens.size();
          const size_t want_q = std::min<size_t>(free_slots.size(), 8);
          if (pl0 > 0 && pl0 <= kBatchShortMaxPromptLen && queue_.size() < want_q) {
            const int wait_us = (queue_.size() == 1) ? coalesce_us : std::min(coalesce_us, 1500);
            pool_cv_.wait_for(plock, std::chrono::microseconds(wait_us), [&]() {
              return stopped_ || exclusive_waiters_ > 0 || queue_.size() >= want_q;
            });
          }
        }
        if (!stopped_ && exclusive_waiters_ == 0 && queue_.size() >= 2) {
          // Count eligible contiguous short prompts at front of queue (skipping pre-cancelled).
          size_t avail = std::min<size_t>(free_slots.size(), 8);
          size_t total_tok = 0;
          size_t eligible = 0;
          for (const auto& q : queue_) {
            if (eligible >= avail) break;
            if (q->cancelled.load(std::memory_order_acquire)) continue;
            const size_t pl = q->req.prompt_tokens.size();
            if (pl == 0 || pl > kBatchShortMaxPromptLen ||
                total_tok + pl > kBatchShortMaxTotalTokens) {
              break;
            }
            total_tok += pl;
            ++eligible;
          }
          if (eligible >= 2) {
            batch_reqs.reserve(eligible);
            while (batch_reqs.size() < eligible && !queue_.empty()) {
              auto rq = std::move(queue_.front());
              queue_.pop_front();
              rq->in_queue = false;
              if (rq->cancelled.load(std::memory_order_acquire)) {
                {
                  std::lock_guard<std::mutex> rlock(rq->mu);
                  rq->queue_ms = elapsed_ms(rq->enqueue_time);
                  rq->phase = RequestState::Phase::Finished;
                  rq->done = true;
                  rq->stopped_by_cancel = true;
                  rq->ok = false;
                }
                rq->cv.notify_one();
                continue;
              }
              ++active_count_;
              batch_reqs.push_back(std::move(rq));
            }
          }
        }
      }
      if (batch_reqs.size() >= 2) {
        const size_t B = batch_reqs.size();
        std::vector<int> b_slots(B);
        std::vector<const std::vector<uint32_t>*> b_prompts(B);
        std::vector<SamplingParams> b_samplings(B);
        const auto t_bp = SteadyClock::now();
        for (size_t i = 0; i < B; ++i) {
          b_slots[i] = free_slots.back();
          free_slots.pop_back();
          batch_reqs[i]->slot_id = b_slots[i];
          batch_reqs[i]->prefill_offset = 0;
          batch_reqs[i]->prefill_start_time = t_bp;
          b_prompts[i] = &batch_reqs[i]->req.prompt_tokens;
          b_samplings[i] = batch_reqs[i]->req.sampling;
          const double q_ms = elapsed_ms(batch_reqs[i]->enqueue_time);
          {
            std::lock_guard<std::mutex> rlock(batch_reqs[i]->mu);
            batch_reqs[i]->queue_ms = q_ms;
            batch_reqs[i]->phase = RequestState::Phase::Prefilling;
          }
          batch_reqs[i]->cv.notify_one();
        }
        std::vector<uint32_t> first_tokens;
        std::string berr;
        bool bok = false;
        try {
          bok = backend_.prefill_short_batch(b_slots, b_prompts, b_samplings, first_tokens, berr);
        } catch (const std::exception& e) {
          bok = false;
          berr = std::string("prefill_short_batch exception: ") + e.what();
        } catch (...) {
          bok = false;
          berr = "prefill_short_batch unknown exception";
        }
        if (bok && first_tokens.empty()) {
          // Clean fallback: return slots & push requests back to front of queue_ in order.
          for (size_t i = 0; i < B; ++i) {
            return_free_slot(free_slots, b_slots[i]);
            batch_reqs[i]->slot_id = -1;
          }
          {
            std::lock_guard<std::mutex> plock(pool_mu_);
            for (size_t i = B; i > 0; --i) {
              if (active_count_ > 0) --active_count_;
              batch_reqs[i - 1]->in_queue = true;
              queue_.push_front(std::move(batch_reqs[i - 1]));
            }
          }
        } else if (!bok || first_tokens.size() != B) {
          const double p_ms = elapsed_ms(t_bp);
          const std::string msg =
              berr.empty() ? "prefill_short_batch failed" : berr;
          for (size_t i = 0; i < B; ++i) {
            safe_release_slot(b_slots[i]);
            return_free_slot(free_slots, b_slots[i]);
            {
              std::lock_guard<std::mutex> plock(pool_mu_);
              if (active_count_ > 0) --active_count_;
            }
            const bool was_c = batch_reqs[i]->cancelled.load(std::memory_order_acquire);
            {
              std::lock_guard<std::mutex> rlock(batch_reqs[i]->mu);
              batch_reqs[i]->prefill_ms = p_ms;
              batch_reqs[i]->phase = RequestState::Phase::Finished;
              batch_reqs[i]->done = true;
              batch_reqs[i]->ok = false;
              if (was_c) batch_reqs[i]->stopped_by_cancel = true;
              else batch_reqs[i]->err = msg;
            }
            batch_reqs[i]->cv.notify_one();
          }
          // Drain any existing active slots before recover() so backend invariant holds.
          for (auto& st : active) {
            safe_release_slot(st->slot_id);
            return_free_slot(free_slots, st->slot_id);
            {
              std::lock_guard<std::mutex> plock(pool_mu_);
              if (active_count_ > 0) --active_count_;
            }
            {
              std::lock_guard<std::mutex> rlock(st->mu);
              st->decode_ms = elapsed_ms(st->decode_start_time);
              st->phase = RequestState::Phase::Finished;
              st->done = true;
              st->ok = false;
              st->err = msg;
            }
            st->cv.notify_one();
          }
          active.clear();
          std::string rec_err;
          try { (void)backend_.recover(rec_err); } catch (...) {}
          did_short_batch = true;
        } else {
          const double p_ms = elapsed_ms(t_bp);
          for (size_t i = 0; i < B; ++i) {
            auto st = std::move(batch_reqs[i]);
            if (st->cancelled.load(std::memory_order_acquire)) {
              safe_release_slot(st->slot_id);
              return_free_slot(free_slots, st->slot_id);
              {
                std::lock_guard<std::mutex> plock(pool_mu_);
                if (active_count_ > 0) --active_count_;
              }
              {
                std::lock_guard<std::mutex> rlock(st->mu);
                st->prefill_ms = p_ms;
                st->phase = RequestState::Phase::Finished;
                st->done = true;
                st->stopped_by_cancel = true;
                st->ok = false;
              }
              st->cv.notify_one();
              continue;
            }
            st->prefill_offset = static_cast<int>(st->req.prompt_tokens.size());
            st->last_token = first_tokens[i];
            st->emitted_count = 1;
            const bool is_stop =
                !st->req.ignore_eos &&
                (first_tokens[i] == st->req.eos_token_id ||
                 first_tokens[i] == st->req.im_end_token_id);
            if (is_stop || st->emitted_count >= st->req.max_new_tokens) {
              safe_release_slot(st->slot_id);
              return_free_slot(free_slots, st->slot_id);
              {
                std::lock_guard<std::mutex> plock(pool_mu_);
                if (active_count_ > 0) --active_count_;
              }
              {
                std::lock_guard<std::mutex> rlock(st->mu);
                st->prefill_ms = p_ms;
                st->pending_tokens.push_back(first_tokens[i]);
                st->phase = RequestState::Phase::Finished;
                st->done = true;
                st->ok = true;
              }
              st->cv.notify_one();
            } else {
              st->decode_start_time = SteadyClock::now();
              {
                std::lock_guard<std::mutex> rlock(st->mu);
                st->prefill_ms = p_ms;
                st->pending_tokens.push_back(first_tokens[i]);
                st->phase = RequestState::Phase::Decoding;
              }
              st->cv.notify_one();
              active.push_back(std::move(st));
            }
          }
          did_short_batch = true;
        }
      }
    }

    if (did_short_batch) {
      // Newly prefilled slots enter decode immediately below.
    } else if (chunked_prefill) {
      // Interleaved chunked prefill: when active slots are decoding, execute at most ONE chunk
      // per decode cycle so active decoding slots never stall on long prompts. When starting
      // from idle (active.empty()), drain simultaneous short 1-chunk prefills back-to-back up to
      // a bounded budget so concurrent arrivals enter batched decode directly without a wasted
      // transient B=1 decode bubble.
      const bool was_idle = active.empty();
      const int idle_admit_limit =
          std::max(max_prefills_per_step_, std::min(max_active_slots_, 8));
      constexpr size_t kIdleShortPromptMaxTokens = 2048;
      constexpr size_t kIdleBurstTokenBudget = 8192;
      int chunks_run = 0;
      size_t idle_burst_tokens = 0;

      while (!stop_requested_.load(std::memory_order_acquire)) {
        if (!prefilling_req && !free_slots.empty()) {
          std::shared_ptr<RequestState> next_req;
          bool cancelled_before_admit = false;
          {
            std::lock_guard<std::mutex> plock(pool_mu_);
            if (!stopped_ && exclusive_waiters_ == 0 && !queue_.empty()) {
              const size_t next_plen = queue_.front()->req.prompt_tokens.size();
              const bool allow_admit =
                  (chunks_run == 0) ||
                  (was_idle && chunks_run < idle_admit_limit &&
                   (chunks_run < max_prefills_per_step_ ||
                    (next_plen <= kIdleShortPromptMaxTokens &&
                     idle_burst_tokens + next_plen <= kIdleBurstTokenBudget)));
              if (allow_admit) {
                next_req = std::move(queue_.front());
                queue_.pop_front();
                next_req->in_queue = false;
                cancelled_before_admit = next_req->cancelled.load(std::memory_order_acquire);
                if (!cancelled_before_admit) {
                  ++active_count_;
                }
              }
            }
          }
          if (next_req && cancelled_before_admit) {
            {
              std::lock_guard<std::mutex> rlock(next_req->mu);
              next_req->queue_ms = elapsed_ms(next_req->enqueue_time);
              next_req->phase = RequestState::Phase::Finished;
              next_req->done = true;
              next_req->stopped_by_cancel = true;
              next_req->ok = false;
            }
            next_req->cv.notify_one();
            continue;
          } else if (next_req) {
            const int slot_id = free_slots.back();
            free_slots.pop_back();
            next_req->slot_id = slot_id;
            next_req->prefill_offset = 0;
            next_req->prefill_start_time = SteadyClock::now();
            const double q_ms = elapsed_ms(next_req->enqueue_time);
            {
              std::lock_guard<std::mutex> rlock(next_req->mu);
              next_req->queue_ms = q_ms;
              next_req->phase = RequestState::Phase::Prefilling;
            }
            next_req->cv.notify_one();
            std::string berr;
            bool bok = false;
            try {
              bok = backend_.begin_prefill_slot(slot_id, next_req->req.prompt_tokens,
                                                next_req->prefill_offset, berr);
            } catch (const std::exception& e) {
              bok = false;
              berr = std::string("begin_prefill_slot exception: ") + e.what();
            } catch (...) {
              bok = false;
              berr = "begin_prefill_slot unknown exception";
            }
            if (!bok) {
              prefilling_req = std::move(next_req);
              release_prefilling(prefilling_req->cancelled.load(std::memory_order_acquire), berr);
              if (active.empty()) {
                std::string rec_err;
                try { (void)backend_.recover(rec_err); } catch (...) {}
              }
              break;
            } else {
              {
                std::lock_guard<std::mutex> rlock(next_req->mu);
                next_req->cached_prefix_tokens = std::max(0, next_req->prefill_offset);
              }
              prefilling_req = std::move(next_req);
            }
          }
        }

        if (!prefilling_req || stop_requested_.load(std::memory_order_acquire)) {
          break;
        }

        const int offset_before = prefilling_req->prefill_offset;
        uint32_t first_token = 0;
        bool chunk_done = false;
        std::string serr;
        bool sok = false;
        try {
          sok = backend_.step_prefill_slot(
              prefilling_req->slot_id, prefilling_req->req.prompt_tokens,
              prefilling_req->req.sampling, prefilling_req->prefill_offset, chunk_done,
              first_token, serr);
        } catch (const std::exception& e) {
          sok = false;
          serr = std::string("step_prefill_slot exception: ") + e.what();
        } catch (...) {
          sok = false;
          serr = "step_prefill_slot unknown exception";
        }
        ++chunks_run;
        if (prefilling_req && prefilling_req->prefill_offset > offset_before) {
          idle_burst_tokens +=
              static_cast<size_t>(prefilling_req->prefill_offset - offset_before);
        }
        if (!sok) {
          release_prefilling(prefilling_req->cancelled.load(std::memory_order_acquire), serr);
          if (active.empty()) {
            std::string rec_err;
            try { (void)backend_.recover(rec_err); } catch (...) {}
          }
          break;
        } else if (prefilling_req->cancelled.load(std::memory_order_acquire)) {
          release_prefilling(/*cancelled=*/true, {});
        } else if (chunk_done) {
          auto st = std::move(prefilling_req);
          const double p_ms = elapsed_ms(st->prefill_start_time);
          st->last_token = first_token;
          st->emitted_count = 1;
          const bool is_stop_tok =
              !st->req.ignore_eos &&
              (first_token == st->req.eos_token_id || first_token == st->req.im_end_token_id);
          const bool finished_on_first =
              is_stop_tok || (st->emitted_count >= st->req.max_new_tokens);
          if (finished_on_first) {
            safe_release_slot(st->slot_id);
            return_free_slot(free_slots, st->slot_id);
            {
              std::lock_guard<std::mutex> plock(pool_mu_);
              if (active_count_ > 0) --active_count_;
            }
            {
              std::lock_guard<std::mutex> rlock(st->mu);
              st->prefill_ms = p_ms;
              st->pending_tokens.push_back(first_token);
              st->phase = RequestState::Phase::Finished;
              st->done = true;
              st->ok = true;
            }
            st->cv.notify_one();
          } else {
            st->decode_start_time = SteadyClock::now();
            {
              std::lock_guard<std::mutex> rlock(st->mu);
              st->prefill_ms = p_ms;
              st->pending_tokens.push_back(first_token);
              st->phase = RequestState::Phase::Decoding;
            }
            st->cv.notify_one();
            active.push_back(std::move(st));
          }
        } else {
          break;
        }

        if (!was_idle || chunks_run >= idle_admit_limit) {
          break;
        }
      }
    } else {
    // Admit up to `max_prefills_per_step_` queued requests into free slots.
    // Pause admission while exclusive waiters are pending so active slots drain to 0.
    int prefills_done = 0;
    while (prefills_done < max_prefills_per_step_ && !free_slots.empty()) {
      if (stop_requested_.load(std::memory_order_acquire)) break;

      std::shared_ptr<RequestState> next_req;
      bool cancelled_before_admit = false;
      {
        std::lock_guard<std::mutex> plock(pool_mu_);
        if (stopped_ || exclusive_waiters_ > 0 || queue_.empty()) break;
        next_req = std::move(queue_.front());
        queue_.pop_front();
        next_req->in_queue = false;
        cancelled_before_admit = next_req->cancelled.load(std::memory_order_acquire);
        if (!cancelled_before_admit) {
          ++active_count_;
        }
      }

      if (cancelled_before_admit) {
        {
          std::lock_guard<std::mutex> rlock(next_req->mu);
          next_req->queue_ms = elapsed_ms(next_req->enqueue_time);
          next_req->phase = RequestState::Phase::Finished;
          next_req->done = true;
          next_req->stopped_by_cancel = true;
          next_req->ok = false;
        }
        next_req->cv.notify_one();
        continue;
      }

      if (next_req->cancelled.load(std::memory_order_acquire)) {
        {
          std::lock_guard<std::mutex> plock(pool_mu_);
          --active_count_;
        }
        {
          std::lock_guard<std::mutex> rlock(next_req->mu);
          next_req->queue_ms = elapsed_ms(next_req->enqueue_time);
          next_req->phase = RequestState::Phase::Finished;
          next_req->done = true;
          next_req->stopped_by_cancel = true;
          next_req->ok = false;
        }
        next_req->cv.notify_one();
        continue;
      }

      const int slot_id = free_slots.back();
      free_slots.pop_back();
      next_req->slot_id = slot_id;

      const double q_ms = elapsed_ms(next_req->enqueue_time);
      {
        std::lock_guard<std::mutex> rlock(next_req->mu);
        next_req->queue_ms = q_ms;
        next_req->phase = RequestState::Phase::Prefilling;
      }
      next_req->cv.notify_one();

      ++prefills_done;
      uint32_t first_token = 0;
      std::string prefill_err;
      const auto t_prefill = SteadyClock::now();
      bool prefill_ok = false;
      try {
        prefill_ok = backend_.prefill_slot(slot_id, next_req->req.prompt_tokens,
                                           next_req->req.sampling, first_token, prefill_err);
      } catch (const std::exception& e) {
        prefill_ok = false;
        prefill_err = std::string("prefill_slot exception: ") + e.what();
      } catch (...) {
        prefill_ok = false;
        prefill_err = "prefill_slot unknown exception";
      }
      const double p_ms = elapsed_ms(t_prefill);

      if (!prefill_ok) {
        safe_release_slot(slot_id);
        return_free_slot(free_slots, slot_id);
        {
          std::lock_guard<std::mutex> plock(pool_mu_);
          --active_count_;
        }
        if (active.empty()) {
          std::string rec_err;
          try {
            (void)backend_.recover(rec_err);
          } catch (...) {
          }
        }
        const bool was_cancelled = next_req->cancelled.load(std::memory_order_acquire);
        {
          std::lock_guard<std::mutex> rlock(next_req->mu);
          next_req->prefill_ms = p_ms;
          next_req->phase = RequestState::Phase::Finished;
          next_req->done = true;
          if (was_cancelled) {
            next_req->stopped_by_cancel = true;
            next_req->ok = false;
          } else {
            next_req->ok = false;
            next_req->err = prefill_err.empty() ? "prefill_slot failed" : prefill_err;
          }
        }
        next_req->cv.notify_one();
        continue;
      }

      if (next_req->cancelled.load(std::memory_order_acquire)) {
        safe_release_slot(slot_id);
        return_free_slot(free_slots, slot_id);
        {
          std::lock_guard<std::mutex> plock(pool_mu_);
          --active_count_;
        }
        {
          std::lock_guard<std::mutex> rlock(next_req->mu);
          next_req->prefill_ms = p_ms;
          next_req->phase = RequestState::Phase::Finished;
          next_req->done = true;
          next_req->stopped_by_cancel = true;
          next_req->ok = false;
        }
        next_req->cv.notify_one();
        continue;
      }

      next_req->last_token = first_token;
      next_req->emitted_count = 1;

      const bool is_stop_tok = !next_req->req.ignore_eos &&
                               (first_token == next_req->req.eos_token_id ||
                                first_token == next_req->req.im_end_token_id);
      const bool finished_on_first =
          is_stop_tok || (next_req->emitted_count >= next_req->req.max_new_tokens);

      if (finished_on_first) {
        safe_release_slot(slot_id);
        return_free_slot(free_slots, slot_id);
        {
          std::lock_guard<std::mutex> plock(pool_mu_);
          --active_count_;
        }
        {
          std::lock_guard<std::mutex> rlock(next_req->mu);
          next_req->prefill_ms = p_ms;
          next_req->pending_tokens.push_back(first_token);
          next_req->phase = RequestState::Phase::Finished;
          next_req->done = true;
          next_req->ok = true;
        }
        next_req->cv.notify_one();
      } else {
        next_req->decode_start_time = SteadyClock::now();
        {
          std::lock_guard<std::mutex> rlock(next_req->mu);
          next_req->prefill_ms = p_ms;
          next_req->pending_tokens.push_back(first_token);
          next_req->phase = RequestState::Phase::Decoding;
        }
        next_req->cv.notify_one();
        active.push_back(std::move(next_req));
      }
    }
    }

    if (stop_requested_.load(std::memory_order_acquire)) {
      if (prefilling_req) {
        release_prefilling(prefilling_req->cancelled.load(std::memory_order_acquire),
                           "session pool stopped");
      }
      shutdown_drain(active, free_slots);
      break;
    }

    // Reap any active slots cancelled during prefill before launching decode.
    reap_cancelled_active(active, free_slots);
    if (active.empty()) {
      continue;
    }

    // B == 1 Speculative Decoding Fast-Path (e.g. DFlash2 + Dual-SAM):
    // When only a single request is active, no prefill is in flight, no queued requests are
    // waiting, and no exclusive tasks are pending, execute a multi-token speculative round.
    if (active.size() == 1 && !prefilling_req && backend_.supports_single_slot_spec() &&
        !stop_requested_.load(std::memory_order_acquire)) {
      bool solo_eligible = false;
      {
        std::lock_guard<std::mutex> plock(pool_mu_);
        solo_eligible = (!stopped_ && queue_.empty() && exclusive_waiters_ == 0);
      }
      auto& st = active[0];
      const int remaining = st->req.max_new_tokens - st->emitted_count;
      if (solo_eligible && remaining >= 2) {
        spec_out.clear();
        std::string spec_err;
        bool spec_ok = false;
        try {
          const uint32_t eff_eos = st->req.ignore_eos ? UINT32_MAX : st->req.eos_token_id;
          const uint32_t eff_im_end = st->req.ignore_eos ? UINT32_MAX : st->req.im_end_token_id;
          spec_ok = backend_.decode_single_slot_spec(
              st->slot_id, st->last_token, st->req.sampling, remaining, eff_eos,
              eff_im_end, spec_out, spec_err);
        } catch (const std::exception& e) {
          spec_ok = false;
          spec_err = std::string("decode_single_slot_spec exception: ") + e.what();
        } catch (...) {
          spec_ok = false;
          spec_err = "decode_single_slot_spec unknown exception";
        }

        if (!spec_ok) {
          if (spec_err.empty()) {
            spec_err = "decode_single_slot_spec failed";
          }
          auto failed_st = std::move(active[0]);
          active.clear();
          safe_release_slot(failed_st->slot_id);
          return_free_slot(free_slots, failed_st->slot_id);
          {
            std::lock_guard<std::mutex> plock(pool_mu_);
            active_count_ = (active_count_ >= 1) ? (active_count_ - 1) : 0;
          }
          std::string rec_err;
          try {
            (void)backend_.recover(rec_err);
          } catch (...) {
          }
          const bool was_cancelled = failed_st->cancelled.load(std::memory_order_acquire);
          {
            std::lock_guard<std::mutex> rlock(failed_st->mu);
            failed_st->decode_ms = elapsed_ms(failed_st->decode_start_time);
            failed_st->phase = RequestState::Phase::Finished;
            failed_st->done = true;
            if (was_cancelled) {
              failed_st->stopped_by_cancel = true;
              failed_st->ok = false;
            } else {
              failed_st->ok = false;
              failed_st->err = spec_err;
            }
          }
          failed_st->cv.notify_one();
          continue;
        }

        if (!spec_out.empty()) {
          size_t emit_n = 0;
          bool hit_stop = false;
          for (uint32_t tok : spec_out) {
            if (static_cast<int>(emit_n) >= remaining) break;
            ++emit_n;
            if (!st->req.ignore_eos &&
                (tok == st->req.eos_token_id || tok == st->req.im_end_token_id)) {
              hit_stop = true;
              break;
            }
          }

          st->last_token = spec_out[emit_n - 1];
          st->emitted_count += static_cast<int>(emit_n);

          single_slot_spec_rounds_.fetch_add(1, std::memory_order_relaxed);
          single_slot_spec_tokens_.fetch_add(static_cast<uint64_t>(emit_n),
                                             std::memory_order_relaxed);

          const bool was_cancelled = st->cancelled.load(std::memory_order_acquire);
          const bool finished =
              was_cancelled || hit_stop || (st->emitted_count >= st->req.max_new_tokens);

          if (finished) {
            auto done_st = std::move(active[0]);
            active.clear();
            safe_release_slot(done_st->slot_id);
            return_free_slot(free_slots, done_st->slot_id);
            {
              std::lock_guard<std::mutex> plock(pool_mu_);
              if (active_count_ > 0) --active_count_;
            }
            {
              std::lock_guard<std::mutex> rlock(done_st->mu);
              if (!was_cancelled) {
                for (size_t k = 0; k < emit_n; ++k) {
                  done_st->pending_tokens.push_back(spec_out[k]);
                }
              }
              done_st->decode_ms = elapsed_ms(done_st->decode_start_time);
              done_st->phase = RequestState::Phase::Finished;
              done_st->done = true;
              if (was_cancelled) {
                done_st->stopped_by_cancel = true;
                done_st->ok = false;
              } else {
                done_st->ok = true;
              }
            }
            done_st->cv.notify_one();
          } else {
            {
              std::lock_guard<std::mutex> rlock(st->mu);
              for (size_t k = 0; k < emit_n; ++k) {
                st->pending_tokens.push_back(spec_out[k]);
              }
            }
            st->cv.notify_one();
          }
          continue;
        }
        // spec_out.empty(): clean fallback to decode_batch() below.
      }
    }

    // B >= 2 Multi-Slot Speculative Decoding Fast-Path:
    if (active.size() >= 2 && backend_.supports_multi_slot_spec() &&
        !stop_requested_.load(std::memory_order_acquire)) {
      slot_ids.clear();
      input_tokens.clear();
      samplings.clear();
      batch_spec_max_steps.clear();
      batch_spec_ignore_eos.clear();
      batch_spec_out.clear();
      const int max_ctx = backend_.max_ctx();
      for (const auto& st : active) {
        slot_ids.push_back(st->slot_id);
        input_tokens.push_back(st->last_token);
        samplings.push_back(st->req.sampling);
        const int rem_tok = std::max(1, st->req.max_new_tokens - st->emitted_count);
        int step_lim = rem_tok;
        if (max_ctx > 0) {
          const int cur_len = static_cast<int>(st->req.prompt_tokens.size()) + st->emitted_count;
          const int rem_ctx = std::max(1, max_ctx - cur_len);
          step_lim = std::min(step_lim, rem_ctx);
        }
        batch_spec_max_steps.push_back(step_lim);
        batch_spec_ignore_eos.push_back(st->req.ignore_eos);
      }

      std::string bspec_err;
      bool bspec_ok = false;
      try {
        bspec_ok = backend_.decode_batch_spec(
            slot_ids, input_tokens, samplings, batch_spec_max_steps, batch_spec_ignore_eos,
            active[0]->req.eos_token_id, active[0]->req.im_end_token_id, batch_spec_out,
            bspec_err);
      } catch (const std::exception& e) {
        bspec_ok = false;
        bspec_err = std::string("decode_batch_spec exception: ") + e.what();
      } catch (...) {
        bspec_ok = false;
        bspec_err = "decode_batch_spec unknown exception";
      }

      if (!bspec_ok || (!batch_spec_out.empty() && batch_spec_out.size() != slot_ids.size())) {
        if (bspec_err.empty()) {
          bspec_err = bspec_ok ? "decode_batch_spec returned mismatched slot count"
                               : "decode_batch_spec failed";
        }
        if (prefilling_req) {
          release_prefilling(prefilling_req->cancelled.load(std::memory_order_acquire), bspec_err);
        }
        std::vector<std::shared_ptr<RequestState>> failed_batch;
        failed_batch.swap(active);
        for (auto& st : failed_batch) {
          safe_release_slot(st->slot_id);
          return_free_slot(free_slots, st->slot_id);
        }
        const size_t rel = failed_batch.size();
        {
          std::lock_guard<std::mutex> plock(pool_mu_);
          active_count_ = (active_count_ >= rel) ? (active_count_ - rel) : 0;
        }
        std::string rec_err;
        try {
          (void)backend_.recover(rec_err);
        } catch (...) {
        }
        for (auto& st : failed_batch) {
          const bool was_cancelled = st->cancelled.load(std::memory_order_acquire);
          {
            std::lock_guard<std::mutex> rlock(st->mu);
            st->decode_ms = elapsed_ms(st->decode_start_time);
            st->phase = RequestState::Phase::Finished;
            st->done = true;
            if (was_cancelled) {
              st->stopped_by_cancel = true;
              st->ok = false;
            } else {
              st->ok = false;
              st->err = bspec_err;
            }
          }
          st->cv.notify_one();
        }
        continue;
      }

      if (!batch_spec_out.empty()) {
        size_t write_idx = 0;
        uint64_t step_emitted = 0;
        struct FinishedSpecEntry {
          std::shared_ptr<RequestState> st;
          std::vector<uint32_t> toks;
        };
        std::vector<FinishedSpecEntry> finished_spec;
        for (size_t i = 0; i < active.size(); ++i) {
          auto& st = active[i];
          const auto& slot_toks = batch_spec_out[i];
          const int remaining = st->req.max_new_tokens - st->emitted_count;
          size_t emit_n = 0;
          bool hit_stop = false;
          for (uint32_t tok : slot_toks) {
            if (static_cast<int>(emit_n) >= remaining) break;
            ++emit_n;
            if (!st->req.ignore_eos &&
                (tok == st->req.eos_token_id || tok == st->req.im_end_token_id)) {
              hit_stop = true;
              break;
            }
          }
          if (emit_n > 0) {
            st->last_token = slot_toks[emit_n - 1];
            st->emitted_count += static_cast<int>(emit_n);
            step_emitted += static_cast<uint64_t>(emit_n);
          }

          const bool was_cancelled = st->cancelled.load(std::memory_order_acquire);
          const bool finished =
              was_cancelled || hit_stop || (st->emitted_count >= st->req.max_new_tokens);
          if (finished) {
            safe_release_slot(st->slot_id);
            return_free_slot(free_slots, st->slot_id);
            FinishedSpecEntry entry;
            entry.st = std::move(st);
            if (!was_cancelled && emit_n > 0) {
              entry.toks.assign(slot_toks.begin(),
                                slot_toks.begin() + static_cast<std::ptrdiff_t>(emit_n));
            }
            finished_spec.push_back(std::move(entry));
          } else {
            if (emit_n > 0) {
              {
                std::lock_guard<std::mutex> rlock(st->mu);
                for (size_t k = 0; k < emit_n; ++k) {
                  st->pending_tokens.push_back(slot_toks[k]);
                }
              }
              st->cv.notify_one();
            }
            if (write_idx != i) {
              active[write_idx] = std::move(st);
            }
            ++write_idx;
          }
        }
        active.resize(write_idx);
        batched_decode_steps_.fetch_add(1, std::memory_order_relaxed);
        batched_tokens_emitted_.fetch_add(step_emitted, std::memory_order_relaxed);
        if (!finished_spec.empty()) {
          const size_t rel = finished_spec.size();
          {
            std::lock_guard<std::mutex> plock(pool_mu_);
            active_count_ = (active_count_ >= rel) ? (active_count_ - rel) : 0;
          }
          for (auto& entry : finished_spec) {
            auto& st = entry.st;
            const bool was_cancelled = st->cancelled.load(std::memory_order_acquire);
            {
              std::lock_guard<std::mutex> rlock(st->mu);
              if (!was_cancelled) {
                for (uint32_t t : entry.toks) {
                  st->pending_tokens.push_back(t);
                }
              }
              st->decode_ms = elapsed_ms(st->decode_start_time);
              st->phase = RequestState::Phase::Finished;
              st->done = true;
              if (was_cancelled) {
                st->stopped_by_cancel = true;
                st->ok = false;
              } else {
                st->ok = true;
              }
            }
            st->cv.notify_one();
          }
        }
        continue;
      }
      // batch_spec_out.empty(): clean fallback to decode_batch() below.
    }

    // Execute ONE batched decode step across all active slots simultaneously.
    slot_ids.clear();
    input_tokens.clear();
    samplings.clear();
    for (const auto& st : active) {
      slot_ids.push_back(st->slot_id);
      input_tokens.push_back(st->last_token);
      samplings.push_back(st->req.sampling);
    }

    out_tokens.assign(slot_ids.size(), 0);
    std::string batch_err;
    bool batch_ok = false;
    try {
      batch_ok = backend_.decode_batch(slot_ids, input_tokens, samplings, out_tokens, batch_err);
    } catch (const std::exception& e) {
      batch_ok = false;
      batch_err = std::string("decode_batch exception: ") + e.what();
    } catch (...) {
      batch_ok = false;
      batch_err = "decode_batch unknown exception";
    }

    if (!batch_ok || out_tokens.size() != slot_ids.size()) {
      if (batch_err.empty()) {
        batch_err = batch_ok ? "decode_batch returned mismatched token count"
                             : "decode_batch failed";
      }
      if (prefilling_req) {
        release_prefilling(prefilling_req->cancelled.load(std::memory_order_acquire), batch_err);
      }
      std::vector<std::shared_ptr<RequestState>> failed_batch;
      failed_batch.swap(active);
      for (auto& st : failed_batch) {
        safe_release_slot(st->slot_id);
        return_free_slot(free_slots, st->slot_id);
      }
      const size_t rel = failed_batch.size();
      {
        std::lock_guard<std::mutex> plock(pool_mu_);
        active_count_ = (active_count_ >= rel) ? (active_count_ - rel) : 0;
      }
      std::string rec_err;
      try {
        (void)backend_.recover(rec_err);
      } catch (...) {
      }
      for (auto& st : failed_batch) {
        const bool was_cancelled = st->cancelled.load(std::memory_order_acquire);
        {
          std::lock_guard<std::mutex> rlock(st->mu);
          st->decode_ms = elapsed_ms(st->decode_start_time);
          st->phase = RequestState::Phase::Finished;
          st->done = true;
          if (was_cancelled) {
            st->stopped_by_cancel = true;
            st->ok = false;
          } else {
            st->ok = false;
            st->err = batch_err;
          }
        }
        st->cv.notify_one();
      }
      continue;
    }

    batched_decode_steps_.fetch_add(1, std::memory_order_relaxed);
    batched_tokens_emitted_.fetch_add(static_cast<uint64_t>(slot_ids.size()),
                                      std::memory_order_relaxed);

    size_t write_idx = 0;
    std::vector<std::pair<std::shared_ptr<RequestState>, uint32_t>> finished_batch;
    for (size_t i = 0; i < active.size(); ++i) {
      auto& st = active[i];
      const uint32_t tok = out_tokens[i];
      st->last_token = tok;
      st->emitted_count += 1;

      const bool was_cancelled = st->cancelled.load(std::memory_order_acquire);
      const bool is_stop_tok =
          !st->req.ignore_eos &&
          (tok == st->req.eos_token_id || tok == st->req.im_end_token_id);
      const bool finished =
          was_cancelled || is_stop_tok || (st->emitted_count >= st->req.max_new_tokens);

      if (finished) {
        safe_release_slot(st->slot_id);
        return_free_slot(free_slots, st->slot_id);
        finished_batch.emplace_back(std::move(st), tok);
      } else {
        {
          std::lock_guard<std::mutex> rlock(st->mu);
          st->pending_tokens.push_back(tok);
        }
        st->cv.notify_one();
        if (write_idx != i) {
          active[write_idx] = std::move(st);
        }
        ++write_idx;
      }
    }
    active.resize(write_idx);
    if (!finished_batch.empty()) {
      const size_t rel = finished_batch.size();
      {
        std::lock_guard<std::mutex> plock(pool_mu_);
        active_count_ = (active_count_ >= rel) ? (active_count_ - rel) : 0;
      }
      for (auto& [st, tok] : finished_batch) {
        const bool was_cancelled = st->cancelled.load(std::memory_order_acquire);
        {
          std::lock_guard<std::mutex> rlock(st->mu);
          if (!was_cancelled) {
            st->pending_tokens.push_back(tok);
          }
          st->decode_ms = elapsed_ms(st->decode_start_time);
          st->phase = RequestState::Phase::Finished;
          st->done = true;
          if (was_cancelled) {
            st->stopped_by_cancel = true;
            st->ok = false;
          } else {
            st->ok = true;
          }
        }
        st->cv.notify_one();
      }
    }
  }
}

}  // namespace bf
