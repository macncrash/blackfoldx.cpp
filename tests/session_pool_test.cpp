#include "blackfold/dsv41_engine.hpp"
#include "blackfold/dsv41_engram.hpp"
#include "blackfold/dsv41_rdma.hpp"
#include "blackfold/session_pool.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                  \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

constexpr uint32_t kEosToken = 248044;
constexpr uint32_t kImEndToken = 248046;
constexpr uint32_t kSentinelFailPrefill = 999001;
constexpr uint32_t kSentinelImmediateEos = 999002;
constexpr uint32_t kSentinelImmediateImEnd = 999003;

// Deterministic token sequence generator shared by serial reference & mock backend.
// Produces token at step k (0-based, k=0 is first_token) from request seed & prompt hash.
uint32_t expected_token_at(const std::vector<uint32_t>& prompt, uint64_t seed, int step_idx,
                           int stop_after_steps = -1, uint32_t stop_tok = kEosToken) {
  if (!prompt.empty()) {
    if (prompt[0] == kSentinelImmediateEos && step_idx == 0) return kEosToken;
    if (prompt[0] == kSentinelImmediateImEnd && step_idx == 0) return kImEndToken;
  }
  if (stop_after_steps > 0 && step_idx == stop_after_steps - 1) {
    return stop_tok;
  }
  uint64_t h = 1469598103934665603ULL ^ seed;
  for (uint32_t t : prompt) {
    h ^= static_cast<uint64_t>(t);
    h *= 1099511628211ULL;
  }
  h ^= static_cast<uint64_t>(step_idx + 1) * 0x9e3779b97f4a7c15ULL;
  h ^= (h >> 33);
  h *= 0xff51afd7ed558ccdULL;
  h ^= (h >> 33);
  // Keep normal tokens in [100, 200000) so they never collide with EOS/im_end/sentinels.
  return 100u + static_cast<uint32_t>(h % 199900u);
}

std::vector<uint32_t> compute_serial_expected(const bf::BatchedPrefillRequest& req,
                                              int stop_after_steps = -1,
                                              uint32_t stop_tok = kEosToken) {
  std::vector<uint32_t> out;
  for (int i = 0; i < req.max_new_tokens; ++i) {
    const uint32_t t = expected_token_at(req.prompt_tokens, req.sampling.seed, i,
                                         stop_after_steps, stop_tok);
    out.push_back(t);
    if (t == req.eos_token_id || t == req.im_end_token_id) break;
  }
  return out;
}

struct MockSlotState {
  bool allocated = false;
  std::vector<uint32_t> prompt;
  uint64_t seed = 0;
  int step = 0;
  int pos = 0;
  int stop_after_steps = -1;
  uint32_t stop_tok = kEosToken;
  uint32_t last_emitted = 0;
};

class MockBatchedBackend final : public bf::IBatchedModelBackend {
 public:
  explicit MockBatchedBackend(int slots, int max_ctx_limit = 0)
      : max_slots_(slots), max_ctx_(max_ctx_limit), slots_(static_cast<size_t>(slots)) {}

  int max_slots() const noexcept override { return max_slots_; }
  int max_ctx() const noexcept override { return max_ctx_; }

  bool recover(std::string& err) override {
    (void)err;
    verify_scheduler_thread();
    const int active_now = in_backend_call_.fetch_add(1, std::memory_order_acq_rel);
    if (active_now != 0) violation_count_.fetch_add(1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (allocated_count_ != 0) {
        violation_count_.fetch_add(1, std::memory_order_relaxed);
      }
      poisoned_.store(false, std::memory_order_release);
      ++recover_calls_;
    }
    in_backend_call_.fetch_sub(1, std::memory_order_acq_rel);
    return true;
  }

  bool prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                    const bf::SamplingParams& sampling, uint32_t& first_token,
                    std::string& err) override {
    verify_scheduler_thread();
    CHECK(slot_id >= 0 && slot_id < max_slots_);

    const int overlap = in_backend_call_.fetch_add(1, std::memory_order_acq_rel);
    if (overlap != 0 || in_exclusive_.load(std::memory_order_acquire)) {
      violation_count_.fetch_add(1, std::memory_order_relaxed);
    }
    struct ScopeExit {
      std::atomic<int>& c;
      ~ScopeExit() { c.fetch_sub(1, std::memory_order_acq_rel); }
    } scope{in_backend_call_};

    const int delay_us = prefill_delay_us.load(std::memory_order_acquire);
    if (delay_us > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
    }

    wait_on_prefill_gate();

    if (throw_on_prefill.exchange(false, std::memory_order_acq_rel)) {
      throw std::bad_alloc();
    }

    {
      std::lock_guard<std::mutex> lk(mu_);
      if (poisoned_.load(std::memory_order_acquire)) {
        err = "backend poisoned";
        return false;
      }
      auto& s = slots_[static_cast<size_t>(slot_id)];
      if (s.allocated) {
        violation_count_.fetch_add(1, std::memory_order_relaxed);
        err = "double allocation of slot";
        return false;
      }
      if (max_ctx_ > 0 && static_cast<int>(prompt_tokens.size()) > max_ctx_) {
        violation_count_.fetch_add(1, std::memory_order_relaxed);
        err = "prompt exceeds max_ctx";
        return false;
      }
      s.allocated = true;
      ++allocated_count_;
      ++total_prefills_;
      if (allocated_count_ > max_allocated_slots_) {
        max_allocated_slots_ = allocated_count_;
      }

      if (!prompt_tokens.empty() && prompt_tokens[0] == kSentinelFailPrefill) {
        err = "simulated prefill OOM";
        return false;
      }

      s.prompt = prompt_tokens;
      s.seed = sampling.seed;
      s.step = 0;
      s.pos = static_cast<int>(prompt_tokens.size());
      // Optional convention: if prompt has >= 2 tokens and prompt[0] == 777777,
      // prompt[1] encodes stop_after_steps.
      if (prompt_tokens.size() >= 2 && prompt_tokens[0] == 777777u) {
        s.stop_after_steps = static_cast<int>(prompt_tokens[1]);
        s.stop_tok = (prompt_tokens.size() >= 3) ? prompt_tokens[2] : kEosToken;
      } else {
        s.stop_after_steps = -1;
        s.stop_tok = kEosToken;
      }

      first_token = expected_token_at(s.prompt, s.seed, 0, s.stop_after_steps, s.stop_tok);
      s.last_emitted = first_token;
      s.step = 1;
    }
    return true;
  }

  bool decode_batch(const std::vector<int>& slot_ids,
                    const std::vector<uint32_t>& input_tokens,
                    const std::vector<bf::SamplingParams>& samplings,
                    std::vector<uint32_t>& out_tokens,
                    std::string& err) override {
    verify_scheduler_thread();
    CHECK(!slot_ids.empty());
    CHECK(slot_ids.size() == input_tokens.size());
    CHECK(slot_ids.size() == samplings.size());

    const int overlap = in_backend_call_.fetch_add(1, std::memory_order_acq_rel);
    if (overlap != 0 || in_exclusive_.load(std::memory_order_acquire)) {
      violation_count_.fetch_add(1, std::memory_order_relaxed);
    }
    struct ScopeExit {
      std::atomic<int>& c;
      ~ScopeExit() { c.fetch_sub(1, std::memory_order_acq_rel); }
    } scope{in_backend_call_};

    const int delay_us = decode_delay_us.load(std::memory_order_acquire);
    if (delay_us > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
    }

    wait_on_decode_gate();

    if (throw_on_decode.exchange(false, std::memory_order_acq_rel)) {
      if (poison_on_decode_fail.load(std::memory_order_acquire)) {
        poisoned_.store(true, std::memory_order_release);
      }
      throw std::runtime_error("simulated decode_batch std::runtime_error");
    }

    std::lock_guard<std::mutex> lk(mu_);
    ++total_decode_batches_;

    if (poisoned_.load(std::memory_order_acquire)) {
      err = "backend poisoned";
      return false;
    }

    // Verify all slot_ids in this batch are unique, in bounds, currently allocated,
    // within max_ctx, and input_tokens[i] matches the exact last emitted token for slot_ids[i].
    std::set<int> seen;
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      const int sid = slot_ids[i];
      if (sid < 0 || sid >= max_slots_ || !seen.insert(sid).second) {
        violation_count_.fetch_add(1, std::memory_order_relaxed);
        err = "duplicate or invalid slot_id in decode_batch";
        return false;
      }
      const auto& s = slots_[static_cast<size_t>(sid)];
      if (!s.allocated) {
        violation_count_.fetch_add(1, std::memory_order_relaxed);
        err = "decode_batch on unallocated slot";
        return false;
      }
      if (max_ctx_ > 0 && s.pos + 1 > max_ctx_) {
        violation_count_.fetch_add(1, std::memory_order_relaxed);
        err = "decode_batch max_ctx exceeded";
        return false;
      }
      if (s.last_emitted != input_tokens[i]) {
        violation_count_.fetch_add(1, std::memory_order_relaxed);
        err = "input_token mismatch for slot";
        return false;
      }
      if (s.seed != samplings[i].seed) {
        violation_count_.fetch_add(1, std::memory_order_relaxed);
        err = "sampling mismatch for slot";
        return false;
      }
    }

    const int bs = static_cast<int>(slot_ids.size());
    if (bs > max_observed_batch_size_) {
      max_observed_batch_size_ = bs;
    }

    const int fail_at = fail_decode_on_call.load(std::memory_order_acquire);
    if (fail_at > 0 && static_cast<int>(total_decode_batches_) == fail_at) {
      fail_decode_on_call.store(0, std::memory_order_release);
      if (poison_on_decode_fail.load(std::memory_order_acquire)) {
        poisoned_.store(true, std::memory_order_release);
      }
      err = "simulated CUDA fatal batch error";
      return false;
    }

    out_tokens.resize(slot_ids.size());
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      auto& s = slots_[static_cast<size_t>(slot_ids[i])];
      const uint32_t next_tok =
          expected_token_at(s.prompt, s.seed, s.step, s.stop_after_steps, s.stop_tok);
      out_tokens[i] = next_tok;
      s.last_emitted = next_tok;
      s.step += 1;
      s.pos += 1;
    }
    return true;
  }

  void release_slot(int slot_id) override {
    verify_scheduler_thread();
    CHECK(slot_id >= 0 && slot_id < max_slots_);
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (!s.allocated) {
      // Allow release_slot after prefill_slot threw/poisoned before marking allocated.
      return;
    }
    s.allocated = false;
    s.prompt.clear();
    s.pos = 0;
    --allocated_count_;
    ++total_releases_;
    release_cv_.notify_all();
  }

  // Test controls
  std::atomic<int> prefill_delay_us{0};
  std::atomic<int> decode_delay_us{0};
  std::atomic<int> fail_decode_on_call{0};
  std::atomic<bool> poison_on_decode_fail{false};
  std::atomic<bool> throw_on_prefill{false};
  std::atomic<bool> throw_on_decode{false};
  std::atomic<int> in_backend_call_{0};
  std::atomic<bool> in_exclusive_{false};

  void set_decode_gate(bool blocked) {
    std::lock_guard<std::mutex> lk(gate_mu_);
    decode_gate_blocked_ = blocked;
    if (!blocked) gate_cv_.notify_all();
  }

  void set_prefill_gate(bool blocked) {
    std::lock_guard<std::mutex> lk(gate_mu_);
    prefill_gate_blocked_ = blocked;
    if (!blocked) gate_cv_.notify_all();
  }

  int max_observed_batch_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_observed_batch_size_;
  }
  int allocated_slots_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return allocated_count_;
  }
  uint64_t total_decode_batches() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_decode_batches_;
  }
  uint64_t total_prefills() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_prefills_;
  }
  uint64_t total_releases() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_releases_;
  }
  uint64_t recover_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return recover_calls_;
  }
  bool is_poisoned() const { return poisoned_.load(std::memory_order_acquire); }
  uint64_t violation_count() const {
    return violation_count_.load(std::memory_order_relaxed);
  }
  bool is_on_scheduler_thread() {
    std::lock_guard<std::mutex> lk(tid_mu_);
    return has_tid_ && sched_tid_ == std::this_thread::get_id();
  }

  bool wait_for_releases(uint64_t min_releases, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    return release_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                [&]() { return total_releases_ >= min_releases; });
  }

 private:
  void verify_scheduler_thread() {
    std::lock_guard<std::mutex> lk(tid_mu_);
    const auto me = std::this_thread::get_id();
    if (!has_tid_) {
      sched_tid_ = me;
      has_tid_ = true;
    } else if (sched_tid_ != me) {
      violation_count_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  void wait_on_decode_gate() {
    std::unique_lock<std::mutex> lk(gate_mu_);
    gate_cv_.wait(lk, [&]() { return !decode_gate_blocked_; });
  }

  void wait_on_prefill_gate() {
    std::unique_lock<std::mutex> lk(gate_mu_);
    gate_cv_.wait(lk, [&]() { return !prefill_gate_blocked_; });
  }

  int max_slots_ = 0;
  int max_ctx_ = 0;
  mutable std::mutex mu_;
  std::condition_variable release_cv_;
  std::vector<MockSlotState> slots_;
  int allocated_count_ = 0;
  int max_allocated_slots_ = 0;
  int max_observed_batch_size_ = 0;
  uint64_t total_decode_batches_ = 0;
  uint64_t total_prefills_ = 0;
  uint64_t total_releases_ = 0;
  uint64_t recover_calls_ = 0;
  std::atomic<bool> poisoned_{false};
  std::atomic<uint64_t> violation_count_{0};

  std::mutex tid_mu_;
  bool has_tid_ = false;
  std::thread::id sched_tid_{};

  std::mutex gate_mu_;
  std::condition_variable gate_cv_;
  bool decode_gate_blocked_ = false;
  bool prefill_gate_blocked_ = false;
};

// Simple reusable start barrier for deterministic concurrent bursts.
class StartLatch {
 public:
  explicit StartLatch(int count) : remaining_(count) {}
  void arrive_and_wait() {
    std::unique_lock<std::mutex> lk(mu_);
    if (--remaining_ == 0) {
      cv_.notify_all();
    } else {
      cv_.wait(lk, [&]() { return remaining_ == 0; });
    }
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  int remaining_ = 0;
};

void test_validation_and_edge_cases() {
  std::printf("[test] validation_and_edge_cases...\n");
  MockBatchedBackend backend(4);
  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 16;  // Should clamp to backend.max_slots() == 4
  bf::SessionPool pool(backend, opts);
  CHECK(pool.max_active_slots() == 4);
  CHECK(pool.is_running());

  // Empty prompt
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {};
    req.max_new_tokens = 10;
    auto res = pool.run(req);
    CHECK(!res.ok);
    CHECK(!res.cancelled);
    CHECK(!res.err.empty());
  }

  // Negative max_new_tokens
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {1, 2, 3};
    req.max_new_tokens = -5;
    auto res = pool.run(req);
    CHECK(!res.ok);
    CHECK(!res.cancelled);
    CHECK(!res.err.empty());
  }

  // max_new_tokens == 0
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {1, 2, 3};
    req.max_new_tokens = 0;
    int token_calls = 0;
    bf::SessionCallbacks cb{};
    cb.on_token = [&](uint32_t) {
      ++token_calls;
      return true;
    };
    auto res = pool.run(req, cb);
    CHECK(res.ok);
    CHECK(!res.cancelled);
    CHECK(res.generated_tokens.empty());
    CHECK(token_calls == 0);
  }

  // Already cancelled before submit
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {1, 2, 3};
    req.max_new_tokens = 10;
    bf::SessionCallbacks cb{};
    cb.is_cancelled = []() { return true; };
    auto res = pool.run(req, cb);
    CHECK(!res.ok);
    CHECK(res.cancelled);
  }

  CHECK(backend.total_prefills() == 0);
  CHECK(backend.total_decode_batches() == 0);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);

  auto st = pool.stats();
  CHECK(st.completed_requests == 1);
  CHECK(st.failed_requests == 2);
  CHECK(st.cancelled_requests == 1);
}

void test_immediate_eos_and_single_token() {
  std::printf("[test] immediate_eos_and_single_token...\n");
  MockBatchedBackend backend(4);
  bf::SessionPool pool(backend);

  // 1. Immediate EOS on first_token -> emitted once, zero decode_batch steps!
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {kSentinelImmediateEos, 42};
    req.max_new_tokens = 64;
    std::vector<uint32_t> streamed;
    bf::SessionCallbacks cb{};
    cb.on_token = [&](uint32_t t) {
      streamed.push_back(t);
      return true;
    };
    auto res = pool.run(req, cb);
    CHECK(res.ok);
    CHECK(!res.cancelled);
    CHECK(res.generated_tokens.size() == 1);
    CHECK(res.generated_tokens[0] == kEosToken);
    CHECK(streamed == res.generated_tokens);
  }

  // 2. Immediate <|im_end|> on first_token -> emitted once, zero decode_batch steps!
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {kSentinelImmediateImEnd, 99};
    req.max_new_tokens = 64;
    std::vector<uint32_t> streamed;
    bf::SessionCallbacks cb{};
    cb.on_token = [&](uint32_t t) {
      streamed.push_back(t);
      return true;
    };
    auto res = pool.run(req, cb);
    CHECK(res.ok);
    CHECK(!res.cancelled);
    CHECK(res.generated_tokens.size() == 1);
    CHECK(res.generated_tokens[0] == kImEndToken);
    CHECK(streamed == res.generated_tokens);
  }

  // 3. max_new_tokens == 1 -> emitted once, zero decode_batch steps!
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {10, 20, 30};
    req.max_new_tokens = 1;
    req.sampling.seed = 12345;
    auto expected = compute_serial_expected(req);
    auto res = pool.run(req);
    CHECK(res.ok);
    CHECK(res.generated_tokens == expected);
  }

  CHECK(backend.total_prefills() == 3);
  CHECK(backend.total_decode_batches() == 0);
  CHECK(backend.total_releases() == 3);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

void test_concurrent_batching_proof() {
  std::printf("[test] concurrent_batching_proof...\n");
  MockBatchedBackend backend(8);
  backend.prefill_delay_us.store(300, std::memory_order_release);
  backend.decode_delay_us.store(1500, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 8;
  opts.max_prefills_per_step = 1;
  bf::SessionPool pool(backend, opts);

  constexpr int kThreads = 8;
  StartLatch latch(kThreads);
  std::vector<std::thread> workers;
  std::vector<bf::SessionResult> results(kThreads);
  std::vector<std::vector<uint32_t>> expected(kThreads);
  std::vector<std::vector<uint32_t>> streamed(kThreads);

  for (int i = 0; i < kThreads; ++i) {
    workers.emplace_back([&, i]() {
      bf::BatchedPrefillRequest req{};
      req.prompt_tokens = {static_cast<uint32_t>(1000 + i), static_cast<uint32_t>(2000 + i)};
      req.max_new_tokens = 24;
      req.sampling.seed = static_cast<uint64_t>(700 + i);
      expected[static_cast<size_t>(i)] = compute_serial_expected(req);

      bf::SessionCallbacks cb{};
      cb.on_token = [&, i](uint32_t tok) {
        streamed[static_cast<size_t>(i)].push_back(tok);
        return true;
      };

      latch.arrive_and_wait();
      results[static_cast<size_t>(i)] = pool.run(req, cb);
    });
  }
  for (auto& t : workers) t.join();

  for (int i = 0; i < kThreads; ++i) {
    const auto idx = static_cast<size_t>(i);
    CHECK(results[idx].ok);
    CHECK(!results[idx].cancelled);
    CHECK(results[idx].generated_tokens == expected[idx]);
    CHECK(streamed[idx] == expected[idx]);
    CHECK(results[idx].prefill_ms >= 0.0);
    CHECK(results[idx].decode_ms >= 0.0);
  }

  const int max_bs = backend.max_observed_batch_size();
  std::printf("  max_observed_batch_size=%d (decode_batches=%llu)\n", max_bs,
              static_cast<unsigned long long>(backend.total_decode_batches()));
  CHECK(max_bs >= 4);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);

  auto st = pool.stats();
  CHECK(st.completed_requests == kThreads);
  CHECK(st.failed_requests == 0);
  CHECK(st.cancelled_requests == 0);
  CHECK(st.active_slots == 0);
  CHECK(st.queued_requests == 0);
  CHECK(st.batched_decode_steps == backend.total_decode_batches());
  CHECK(st.batched_tokens_emitted == kThreads * 23u);
}

void test_stress_16_threads_64_requests_8_slots() {
  std::printf("[test] stress_16_threads_64_requests_8_slots...\n");
  MockBatchedBackend backend(8);
  backend.prefill_delay_us.store(100, std::memory_order_release);
  backend.decode_delay_us.store(200, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 8;
  opts.max_queued_requests = 128;
  opts.max_prefills_per_step = 1;
  bf::SessionPool pool(backend, opts);

  constexpr int kThreads = 16;
  constexpr int kReqsPerThread = 4;
  constexpr int kTotalReqs = kThreads * kReqsPerThread;
  StartLatch latch(kThreads);

  std::atomic<int> verified_ok{0};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      latch.arrive_and_wait();
      for (int r = 0; r < kReqsPerThread; ++r) {
        const int req_idx = t * kReqsPerThread + r;
        bf::BatchedPrefillRequest req{};
        int stop_after = -1;
        uint32_t stop_tok = kEosToken;
        if (req_idx % 5 == 0) {
          // Early stop via EOS or im_end before max_new_tokens
          stop_after = 3 + (req_idx % 9);
          stop_tok = (req_idx % 10 == 0) ? kEosToken : kImEndToken;
          req.prompt_tokens = {777777u, static_cast<uint32_t>(stop_after), stop_tok,
                               static_cast<uint32_t>(req_idx)};
          req.max_new_tokens = 32;
        } else {
          req.prompt_tokens = {static_cast<uint32_t>(5000 + req_idx),
                               static_cast<uint32_t>(req_idx * 17 + 3)};
          req.max_new_tokens = 5 + (req_idx % 20);
        }
        req.sampling.seed = static_cast<uint64_t>(req_idx + 1);

        const auto expected = compute_serial_expected(req, stop_after, stop_tok);
        std::vector<uint32_t> streamed;
        bf::SessionCallbacks cb{};
        cb.on_token = [&](uint32_t tok) {
          streamed.push_back(tok);
          return true;
        };

        auto res = pool.run(req, cb);
        CHECK(res.ok);
        CHECK(!res.cancelled);
        CHECK(res.generated_tokens == expected);
        CHECK(streamed == expected);
        verified_ok.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& w : workers) w.join();

  CHECK(verified_ok.load() == kTotalReqs);
  CHECK(backend.max_observed_batch_size() >= 4);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);

  auto st = pool.stats();
  std::printf("  64/64 exact match, max_bs=%d, steps=%llu, tokens=%llu\n",
              backend.max_observed_batch_size(),
              static_cast<unsigned long long>(st.batched_decode_steps),
              static_cast<unsigned long long>(st.batched_tokens_emitted));
  CHECK(st.completed_requests == kTotalReqs);
  CHECK(st.failed_requests == 0);
  CHECK(st.cancelled_requests == 0);
  CHECK(st.active_slots == 0);
  CHECK(st.queued_requests == 0);
}

void test_mid_stream_cancellation() {
  std::printf("[test] mid_stream_cancellation...\n");
  MockBatchedBackend backend(8);
  backend.decode_delay_us.store(2000, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 8;
  opts.max_prefills_per_step = 4;
  bf::SessionPool pool(backend, opts);

  constexpr int kStreams = 8;
  StartLatch latch(kStreams);
  std::vector<std::thread> threads;
  std::vector<bf::SessionResult> results(kStreams);
  std::vector<std::vector<uint32_t>> expected(kStreams);
  std::vector<int> token_counts(kStreams, 0);

  for (int i = 0; i < kStreams; ++i) {
    threads.emplace_back([&, i]() {
      bf::BatchedPrefillRequest req{};
      req.prompt_tokens = {static_cast<uint32_t>(300 + i), 99};
      req.max_new_tokens = 30;
      req.sampling.seed = static_cast<uint64_t>(400 + i);
      expected[static_cast<size_t>(i)] = compute_serial_expected(req);

      std::atomic<bool> cancel_flag{false};
      bf::SessionCallbacks cb{};
      if (i == 0) {
        // Cancel via on_token returning false after exactly 3 tokens
        cb.on_token = [&, i](uint32_t) {
          int c = ++token_counts[static_cast<size_t>(i)];
          return c < 3;  // false on 3rd token
        };
      } else if (i == 1) {
        // Cancel via is_cancelled() after 4 tokens
        cb.on_token = [&, i](uint32_t) {
          int c = ++token_counts[static_cast<size_t>(i)];
          if (c >= 4) cancel_flag.store(true, std::memory_order_release);
          return true;
        };
        cb.is_cancelled = [&]() { return cancel_flag.load(std::memory_order_acquire); };
      } else {
        cb.on_token = [&, i](uint32_t) {
          ++token_counts[static_cast<size_t>(i)];
          return true;
        };
      }

      latch.arrive_and_wait();
      results[static_cast<size_t>(i)] = pool.run(req, cb);
    });
  }
  for (auto& t : threads) t.join();

  // Stream 0 cancelled after exactly 3 tokens
  CHECK(!results[0].ok);
  CHECK(results[0].cancelled);
  CHECK(token_counts[0] == 3);
  CHECK(results[0].generated_tokens.size() == 3);
  for (size_t k = 0; k < 3; ++k) {
    CHECK(results[0].generated_tokens[k] == expected[0][k]);
  }

  // Stream 1 cancelled via is_cancelled() after 4 tokens
  CHECK(!results[1].ok);
  CHECK(results[1].cancelled);
  CHECK(token_counts[1] == 4);
  CHECK(results[1].generated_tokens.size() == 4);

  // Streams 2..7 completely unaffected and exact
  for (int i = 2; i < kStreams; ++i) {
    const auto idx = static_cast<size_t>(i);
    CHECK(results[idx].ok);
    CHECK(!results[idx].cancelled);
    CHECK(results[idx].generated_tokens == expected[idx]);
  }

  auto st = pool.stats();
  CHECK(st.cancelled_requests == 2);
  CHECK(st.completed_requests == 6);
  CHECK(st.failed_requests == 0);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

void test_slow_client_does_not_stall_gpu() {
  std::printf("[test] slow_client_does_not_stall_gpu...\n");
  MockBatchedBackend backend(4);
  backend.decode_delay_us.store(1000, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 4;
  opts.max_prefills_per_step = 4;
  bf::SessionPool pool(backend, opts);

  bf::BatchedPrefillRequest slow_req{};
  slow_req.prompt_tokens = {11, 22};
  slow_req.max_new_tokens = 8;
  slow_req.sampling.seed = 1;
  const auto slow_expected = compute_serial_expected(slow_req);

  bf::BatchedPrefillRequest fast_req{};
  fast_req.prompt_tokens = {33, 44};
  fast_req.max_new_tokens = 12;
  fast_req.sampling.seed = 2;
  const auto fast_expected = compute_serial_expected(fast_req);

  std::atomic<bool> slow_first_token{false};
  bf::SessionResult slow_res{};
  auto t_start = std::chrono::steady_clock::now();

  std::thread slow_thread([&]() {
    bf::SessionCallbacks cb{};
    cb.on_token = [&](uint32_t) {
      slow_first_token.store(true, std::memory_order_release);
      // Simulate slow TCP socket taking 60ms per token (480ms total)
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
      return true;
    };
    slow_res = pool.run(slow_req, cb);
  });

  // Wait until slow client is actively blocked inside on_token
  while (!slow_first_token.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  // Launch fast client while slow client is sleeping inside on_token
  auto t_fast = std::chrono::steady_clock::now();
  auto fast_res = pool.run(fast_req);
  const double fast_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fast).count();

  CHECK(fast_res.ok);
  CHECK(fast_res.generated_tokens == fast_expected);
  // Fast client MUST finish far before slow client's ~480ms socket drain!
  std::printf("  fast_client_ms=%.1f while slow_client sleeps ~480ms\n", fast_ms);
  CHECK(fast_ms < 250.0);

  slow_thread.join();
  const double slow_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  CHECK(slow_res.ok);
  CHECK(slow_res.generated_tokens == slow_expected);
  CHECK(slow_ms >= 350.0);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

void test_queued_cancellation_and_ticks() {
  std::printf("[test] queued_cancellation_and_ticks...\n");
  MockBatchedBackend backend(2);
  backend.decode_delay_us.store(15000, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 2;
  opts.max_queued_requests = 16;
  opts.tick_interval_ms = 25;
  opts.max_prefills_per_step = 2;
  bf::SessionPool pool(backend, opts);

  // Occupy both slots with long requests (30 tokens * 15ms = ~450ms)
  bf::BatchedPrefillRequest long_req{};
  long_req.prompt_tokens = {10, 20};
  long_req.max_new_tokens = 25;
  long_req.sampling.seed = 77;
  const auto long_expected = compute_serial_expected(long_req);

  bf::SessionResult r0{}, r1{};
  std::thread t0([&]() { r0 = pool.run(long_req); });
  std::thread t1([&]() { r1 = pool.run(long_req); });

  // Wait until both slots are active
  for (int tries = 0; tries < 200; ++tries) {
    if (pool.stats().active_slots == 2) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(pool.stats().active_slots == 2);

  // Queued request C: cancels via on_tick returning false on 3rd tick
  std::atomic<int> c_ticks{0};
  bf::SessionResult rc{};
  std::thread tc([&]() {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {55, 66};
    req.max_new_tokens = 10;
    bf::SessionCallbacks cb{};
    cb.on_tick = [&]() {
      const int n = c_ticks.fetch_add(1, std::memory_order_relaxed) + 1;
      return n < 3;  // cancel on 3rd tick
    };
    rc = pool.run(req, cb);
  });

  // Queued request D: cancels via is_cancelled() after 2 ticks
  std::atomic<int> d_ticks{0};
  std::atomic<bool> d_cancel{false};
  bf::SessionResult rd{};
  std::thread td([&]() {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {77, 88};
    req.max_new_tokens = 10;
    bf::SessionCallbacks cb{};
    cb.on_tick = [&]() {
      const int n = d_ticks.fetch_add(1, std::memory_order_relaxed) + 1;
      if (n >= 2) d_cancel.store(true, std::memory_order_release);
      return true;
    };
    cb.is_cancelled = [&]() { return d_cancel.load(std::memory_order_acquire); };
    rd = pool.run(req, cb);
  });

  tc.join();
  td.join();

  CHECK(!rc.ok);
  CHECK(rc.cancelled);
  CHECK(c_ticks.load() == 3);
  CHECK(rc.generated_tokens.empty());

  CHECK(!rd.ok);
  CHECK(rd.cancelled);
  CHECK(d_ticks.load() >= 2);
  CHECK(rd.generated_tokens.empty());

  t0.join();
  t1.join();
  CHECK(r0.ok && r0.generated_tokens == long_expected);
  CHECK(r1.ok && r1.generated_tokens == long_expected);

  auto st = pool.stats();
  CHECK(st.completed_requests == 2);
  CHECK(st.cancelled_requests == 2);
  CHECK(st.failed_requests == 0);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

void test_queue_backpressure_rejection() {
  std::printf("[test] queue_backpressure_rejection...\n");
  MockBatchedBackend backend(2);
  backend.set_decode_gate(true);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 2;
  opts.max_queued_requests = 2;
  opts.max_prefills_per_step = 2;
  bf::SessionPool pool(backend, opts);

  bf::BatchedPrefillRequest req{};
  req.prompt_tokens = {1, 2, 3};
  req.max_new_tokens = 6;
  req.sampling.seed = 9;
  const auto expected = compute_serial_expected(req);

  // Fill 2 active slots + 2 queued slots = 4 total accepted
  std::vector<std::thread> accepted_threads;
  std::vector<bf::SessionResult> accepted_results(4);
  for (int i = 0; i < 4; ++i) {
    accepted_threads.emplace_back([&, i]() {
      accepted_results[static_cast<size_t>(i)] = pool.run(req);
    });
  }

  // Wait until all 4 are admitted (2 active + 2 queued)
  for (int tries = 0; tries < 400; ++tries) {
    auto st = pool.stats();
    if (st.active_slots + st.queued_requests == 4) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  {
    auto st = pool.stats();
    CHECK(st.active_slots + st.queued_requests == 4);
  }

  // Next 3 requests MUST be rejected immediately with backpressure error
  for (int i = 0; i < 3; ++i) {
    auto rej = pool.run(req);
    CHECK(!rej.ok);
    CHECK(!rej.cancelled);
    CHECK(rej.err == "session pool queue full");
  }

  // Unblock decode gate -> all 4 accepted requests finish cleanly
  backend.set_decode_gate(false);
  for (auto& t : accepted_threads) t.join();
  for (int i = 0; i < 4; ++i) {
    CHECK(accepted_results[static_cast<size_t>(i)].ok);
    CHECK(accepted_results[static_cast<size_t>(i)].generated_tokens == expected);
  }

  auto st = pool.stats();
  CHECK(st.completed_requests == 4);
  CHECK(st.failed_requests == 3);
  CHECK(st.cancelled_requests == 0);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

void test_isolated_prefill_failure() {
  std::printf("[test] isolated_prefill_failure...\n");
  MockBatchedBackend backend(8);
  backend.decode_delay_us.store(1000, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 8;
  opts.max_prefills_per_step = 2;
  bf::SessionPool pool(backend, opts);

  constexpr int kThreads = 8;
  StartLatch latch(kThreads);
  std::vector<std::thread> threads;
  std::vector<bf::SessionResult> results(kThreads);
  std::vector<std::vector<uint32_t>> expected(kThreads);

  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&, i]() {
      bf::BatchedPrefillRequest req{};
      if (i == 3) {
        req.prompt_tokens = {kSentinelFailPrefill, 1, 2};
      } else {
        req.prompt_tokens = {static_cast<uint32_t>(800 + i), 42};
      }
      req.max_new_tokens = 16;
      req.sampling.seed = static_cast<uint64_t>(50 + i);
      if (i != 3) {
        expected[static_cast<size_t>(i)] = compute_serial_expected(req);
      }

      latch.arrive_and_wait();
      results[static_cast<size_t>(i)] = pool.run(req);
    });
  }
  for (auto& t : threads) t.join();

  for (int i = 0; i < kThreads; ++i) {
    const auto idx = static_cast<size_t>(i);
    if (i == 3) {
      CHECK(!results[idx].ok);
      CHECK(!results[idx].cancelled);
      CHECK(results[idx].err == "simulated prefill OOM");
      CHECK(results[idx].generated_tokens.empty());
    } else {
      CHECK(results[idx].ok);
      CHECK(!results[idx].cancelled);
      CHECK(results[idx].generated_tokens == expected[idx]);
    }
  }

  // Verify pool and all slots remain completely healthy after the failed prefill
  bf::BatchedPrefillRequest followup{};
  followup.prompt_tokens = {900, 901};
  followup.max_new_tokens = 8;
  followup.sampling.seed = 123;
  auto res = pool.run(followup);
  CHECK(res.ok);
  CHECK(res.generated_tokens == compute_serial_expected(followup));

  auto st = pool.stats();
  CHECK(st.completed_requests == 8);
  CHECK(st.failed_requests == 1);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

void test_decode_batch_fatal_failure_and_recovery() {
  std::printf("[test] decode_batch_fatal_failure_and_recovery...\n");
  MockBatchedBackend backend(4);
  backend.decode_delay_us.store(1000, std::memory_order_release);
  backend.fail_decode_on_call.store(3, std::memory_order_release);
  backend.poison_on_decode_fail.store(true, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 4;
  opts.max_prefills_per_step = 4;
  bf::SessionPool pool(backend, opts);

  constexpr int kBatch = 4;
  StartLatch latch(kBatch);
  std::vector<std::thread> threads;
  std::vector<bf::SessionResult> results(kBatch);
  for (int i = 0; i < kBatch; ++i) {
    threads.emplace_back([&, i]() {
      bf::BatchedPrefillRequest req{};
      req.prompt_tokens = {static_cast<uint32_t>(600 + i), 7};
      req.max_new_tokens = 12;
      req.sampling.seed = static_cast<uint64_t>(i);
      latch.arrive_and_wait();
      results[static_cast<size_t>(i)] = pool.run(req);
    });
  }
  for (auto& t : threads) t.join();

  int failed_in_batch = 0;
  for (int i = 0; i < kBatch; ++i) {
    const auto idx = static_cast<size_t>(i);
    if (!results[idx].ok) {
      CHECK(!results[idx].cancelled);
      CHECK(results[idx].err == "simulated CUDA fatal batch error");
      ++failed_in_batch;
    }
  }
  CHECK(failed_in_batch >= 1);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.recover_calls() >= 1);
  CHECK(!backend.is_poisoned());

  // Verify pool stays 100% operational for subsequent concurrent requests!
  StartLatch latch2(kBatch);
  std::vector<std::thread> recovery_threads;
  std::vector<bf::SessionResult> recovery_results(kBatch);
  std::vector<std::vector<uint32_t>> recovery_expected(kBatch);
  for (int i = 0; i < kBatch; ++i) {
    recovery_threads.emplace_back([&, i]() {
      bf::BatchedPrefillRequest req{};
      req.prompt_tokens = {static_cast<uint32_t>(700 + i), 88};
      req.max_new_tokens = 10;
      req.sampling.seed = static_cast<uint64_t>(100 + i);
      recovery_expected[static_cast<size_t>(i)] = compute_serial_expected(req);
      latch2.arrive_and_wait();
      recovery_results[static_cast<size_t>(i)] = pool.run(req);
    });
  }
  for (auto& t : recovery_threads) t.join();

  for (int i = 0; i < kBatch; ++i) {
    const auto idx = static_cast<size_t>(i);
    CHECK(recovery_results[idx].ok);
    CHECK(recovery_results[idx].generated_tokens == recovery_expected[idx]);
  }
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

void test_clean_shutdown_while_in_flight() {
  std::printf("[test] clean_shutdown_while_in_flight...\n");
  MockBatchedBackend backend(2);
  backend.decode_delay_us.store(15000, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 2;
  opts.max_queued_requests = 16;
  opts.max_prefills_per_step = 2;
  bf::SessionPool pool(backend, opts);

  constexpr int kTotal = 6;  // 2 active + 4 queued
  std::vector<std::thread> threads;
  std::vector<bf::SessionResult> results(kTotal);
  for (int i = 0; i < kTotal; ++i) {
    threads.emplace_back([&, i]() {
      bf::BatchedPrefillRequest req{};
      req.prompt_tokens = {static_cast<uint32_t>(9000 + i), 1};
      req.max_new_tokens = 100;
      req.sampling.seed = static_cast<uint64_t>(i);
      results[static_cast<size_t>(i)] = pool.run(req);
    });
  }

  // Wait until 2 are active and 4 are queued
  for (int tries = 0; tries < 400; ++tries) {
    auto st = pool.stats();
    if (st.active_slots == 2 && st.queued_requests == 4) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  {
    auto st = pool.stats();
    CHECK(st.active_slots == 2);
    CHECK(st.queued_requests == 4);
  }

  // Stop pool while requests are actively decoding & queued
  pool.stop();
  pool.stop();  // Idempotent second stop
  CHECK(!pool.is_running());

  for (auto& t : threads) t.join();
  for (int i = 0; i < kTotal; ++i) {
    const auto idx = static_cast<size_t>(i);
    CHECK(!results[idx].ok);
    CHECK(!results[idx].cancelled);
    CHECK(results[idx].err == "session pool stopped");
  }

  // Submitting after stop must immediately fail with "session pool stopped"
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {1, 2};
    req.max_new_tokens = 5;
    auto res = pool.run(req);
    CHECK(!res.ok);
    CHECK(!res.cancelled);
    CHECK(res.err == "session pool stopped");
  }

  // Even max_new_tokens == 0 after stop must return "session pool stopped"
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {1, 2};
    req.max_new_tokens = 0;
    auto res = pool.run(req);
    CHECK(!res.ok);
    CHECK(res.err == "session pool stopped");
  }

  auto st = pool.stats();
  CHECK(st.active_slots == 0);
  CHECK(st.queued_requests == 0);
  CHECK(st.failed_requests == kTotal + 2);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

void test_run_exclusive_drains_and_resumes() {
  std::printf("[test] run_exclusive_drains_and_resumes...\n");
  MockBatchedBackend backend(4);
  backend.decode_delay_us.store(2000, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 4;
  opts.max_queued_requests = 32;
  opts.max_prefills_per_step = 4;
  bf::SessionPool pool(backend, opts);

  constexpr int kInitial = 8;  // 4 active + 4 queued
  std::vector<std::thread> req_threads;
  std::vector<bf::SessionResult> results(kInitial);
  std::vector<std::vector<uint32_t>> expected(kInitial);

  for (int i = 0; i < kInitial; ++i) {
    req_threads.emplace_back([&, i]() {
      bf::BatchedPrefillRequest req{};
      req.prompt_tokens = {static_cast<uint32_t>(4000 + i), 11, 22};
      req.max_new_tokens = 12;
      req.sampling.seed = static_cast<uint64_t>(200 + i);
      expected[static_cast<size_t>(i)] = compute_serial_expected(req);
      results[static_cast<size_t>(i)] = pool.run(req);
    });
  }

  // Wait until all 4 slots are active and requests are queued
  for (int tries = 0; tries < 400; ++tries) {
    auto st = pool.stats();
    if (st.active_slots == 4 && st.queued_requests >= 2) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(pool.stats().active_slots > 0);

  // Submit run_exclusive while slots are decoding and others are queued!
  std::atomic<bool> excl_ran{false};
  std::atomic<int> excl_active_slots_seen{-1};
  std::atomic<int> excl_overlap_seen{-1};
  std::atomic<bool> excl_on_sched{false};
  std::atomic<uint64_t> queued_during_excl{0};

  const bool excl_ok = pool.run_exclusive([&]() {
    backend.in_exclusive_.store(true, std::memory_order_release);
    excl_active_slots_seen.store(backend.allocated_slots_count(), std::memory_order_release);
    excl_overlap_seen.store(backend.in_backend_call_.load(std::memory_order_acquire),
                            std::memory_order_release);
    excl_on_sched.store(backend.is_on_scheduler_thread(), std::memory_order_release);
    queued_during_excl.store(pool.stats().queued_requests, std::memory_order_release);
    // Hold exclusive GPU ownership briefly to confirm no concurrent backend activity happens
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK(backend.allocated_slots_count() == 0);
    CHECK(backend.in_backend_call_.load(std::memory_order_acquire) == 0);
    excl_ran.store(true, std::memory_order_release);
    backend.in_exclusive_.store(false, std::memory_order_release);
  });

  CHECK(excl_ok);
  CHECK(excl_ran.load());
  CHECK(excl_active_slots_seen.load() == 0);
  CHECK(excl_overlap_seen.load() == 0);
  CHECK(excl_on_sched.load());

  for (auto& t : req_threads) t.join();
  for (int i = 0; i < kInitial; ++i) {
    const auto idx = static_cast<size_t>(i);
    CHECK(results[idx].ok);
    CHECK(!results[idx].cancelled);
    CHECK(results[idx].generated_tokens == expected[idx]);
  }
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);

  // After stop(), run_exclusive must return false and never execute fn.
  pool.stop();
  bool ran_after_stop = false;
  CHECK(!pool.run_exclusive([&]() { ran_after_stop = true; }));
  CHECK(!ran_after_stop);
}

void test_max_ctx_reject_and_clamp() {
  std::printf("[test] max_ctx_reject_and_clamp...\n");
  constexpr int kMaxCtx = 16;
  MockBatchedBackend backend(4, kMaxCtx);
  backend.decode_delay_us.store(1500, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 4;
  opts.max_prefills_per_step = 4;
  bf::SessionPool pool(backend, opts);

  constexpr int kReqs = 6;
  StartLatch latch(kReqs);
  std::vector<std::thread> threads;
  std::vector<bf::SessionResult> results(kReqs);
  std::vector<std::vector<uint32_t>> expected(kReqs);

  for (int i = 0; i < kReqs; ++i) {
    threads.emplace_back([&, i]() {
      bf::BatchedPrefillRequest req{};
      req.sampling.seed = static_cast<uint64_t>(300 + i);
      if (i == 0 || i == 1) {
        // Normal requests (len=4, max_new_tokens=8 -> total 12 <= 16)
        req.prompt_tokens = {10u + static_cast<uint32_t>(i), 20u, 30u, 40u};
        req.max_new_tokens = 8;
        expected[static_cast<size_t>(i)] = compute_serial_expected(req);
      } else if (i == 2) {
        // Prompt length == max_ctx -> rejected immediately, never hurts other slots
        req.prompt_tokens.assign(kMaxCtx, 55u);
        req.max_new_tokens = 10;
      } else if (i == 3) {
        // Prompt length > max_ctx -> rejected immediately, never hurts other slots
        req.prompt_tokens.assign(kMaxCtx + 5, 66u);
        req.max_new_tokens = 10;
      } else if (i == 4) {
        // Prompt len=12, max_new_tokens=100 -> clamped to 16 - 12 = 4 generated tokens
        req.prompt_tokens.assign(12, 77u);
        req.max_new_tokens = 100;
        bf::BatchedPrefillRequest clamped_req = req;
        clamped_req.max_new_tokens = 4;
        expected[static_cast<size_t>(i)] = compute_serial_expected(clamped_req);
      } else {
        // Prompt len=15, max_new_tokens=50 -> clamped to 16 - 15 = 1 generated token (prefill only)
        req.prompt_tokens.assign(15, 88u);
        req.max_new_tokens = 50;
        bf::BatchedPrefillRequest clamped_req = req;
        clamped_req.max_new_tokens = 1;
        expected[static_cast<size_t>(i)] = compute_serial_expected(clamped_req);
      }

      latch.arrive_and_wait();
      results[static_cast<size_t>(i)] = pool.run(req);
    });
  }
  for (auto& t : threads) t.join();

  CHECK(results[0].ok && results[0].generated_tokens == expected[0]);
  CHECK(results[1].ok && results[1].generated_tokens == expected[1]);

  CHECK(!results[2].ok && !results[2].cancelled &&
        results[2].err == "prompt length exceeds max_ctx");
  CHECK(!results[3].ok && !results[3].cancelled &&
        results[3].err == "prompt length exceeds max_ctx");

  CHECK(results[4].ok && results[4].generated_tokens.size() == 4 &&
        results[4].generated_tokens == expected[4]);
  CHECK(results[5].ok && results[5].generated_tokens.size() == 1 &&
        results[5].generated_tokens == expected[5]);

  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

void test_prefill_ticks_and_backend_exceptions() {
  std::printf("[test] prefill_ticks_and_backend_exceptions...\n");
  MockBatchedBackend backend(2);
  backend.prefill_delay_us.store(250000, std::memory_order_release);  // 250ms prefill
  backend.poison_on_decode_fail.store(true, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 2;
  opts.tick_interval_ms = 20;
  bf::SessionPool pool(backend, opts);

  // 1. Solo request enters Phase::Prefilling immediately and must still receive on_tick keepalives!
  {
    std::atomic<int> prefill_ticks{0};
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {1, 2, 3};
    req.max_new_tokens = 3;
    req.sampling.seed = 901;
    const auto expected = compute_serial_expected(req);

    bf::SessionCallbacks cb{};
    cb.on_tick = [&]() {
      prefill_ticks.fetch_add(1, std::memory_order_relaxed);
      return true;
    };
    auto res = pool.run(req, cb);
    CHECK(res.ok);
    CHECK(res.generated_tokens == expected);
    CHECK(prefill_ticks.load() >= 2);
  }

  backend.prefill_delay_us.store(0, std::memory_order_release);

  // 2. prefill_slot throwing std::bad_alloc fails only that request and keeps scheduler alive
  {
    backend.throw_on_prefill.store(true, std::memory_order_release);
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {5, 6};
    req.max_new_tokens = 4;
    auto res = pool.run(req);
    CHECK(!res.ok);
    CHECK(!res.cancelled);
    CHECK(res.err.find("prefill_slot exception") != std::string::npos);
  }

  // 3. decode_batch throwing std::runtime_error fails batch, calls recover(), and stays healthy
  {
    const uint64_t rec_before = backend.recover_calls();
    backend.throw_on_decode.store(true, std::memory_order_release);
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {7, 8};
    req.max_new_tokens = 4;
    auto res = pool.run(req);
    CHECK(!res.ok);
    CHECK(!res.cancelled);
    CHECK(res.err.find("decode_batch exception") != std::string::npos);
    CHECK(backend.recover_calls() > rec_before);
    CHECK(!backend.is_poisoned());
  }

  // 4. Subsequent request succeeds cleanly
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {9, 10};
    req.max_new_tokens = 5;
    req.sampling.seed = 902;
    auto res = pool.run(req);
    CHECK(res.ok);
    CHECK(res.generated_tokens == compute_serial_expected(req));
  }

  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

void test_stop_waits_for_in_flight_callers() {
  std::printf("[test] stop_waits_for_in_flight_callers...\n");
  MockBatchedBackend backend(2);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 2;
  opts.max_queued_requests = 16;
  opts.tick_interval_ms = 15;
  auto pool = std::make_unique<bf::SessionPool>(backend, opts);

  std::atomic<bool> in_excl_fn{false};
  std::atomic<bool> excl_done{false};
  std::thread excl_thread([&]() {
    (void)pool->run_exclusive([&]() {
      in_excl_fn.store(true, std::memory_order_release);
      // Hold scheduler thread briefly so main thread calls stop() while all callers are in-flight
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
    });
    excl_done.store(true, std::memory_order_release);
  });

  // Deterministically wait until run_exclusive is executing on scheduler thread
  for (int tries = 0; tries < 400; ++tries) {
    if (in_excl_fn.load(std::memory_order_acquire)) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(in_excl_fn.load(std::memory_order_acquire));

  constexpr int kRunCallers = 5;
  std::atomic<int> run_exited{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < kRunCallers; ++i) {
    threads.emplace_back([&, i]() {
      bf::BatchedPrefillRequest req{};
      req.prompt_tokens = {static_cast<uint32_t>(100 + i), 2};
      req.max_new_tokens = 40;
      bf::SessionCallbacks cb{};
      cb.on_tick = [&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        return true;
      };
      (void)pool->run(req, cb);
      run_exited.fetch_add(1, std::memory_order_release);
    });
  }

  // Deterministically wait until all 5 run() callers are queued inside pool->run()
  for (int tries = 0; tries < 400; ++tries) {
    if (pool->stats().queued_requests == kRunCallers) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(pool->stats().queued_requests == kRunCallers);

  // stop() MUST wait until every in-flight run() / run_exclusive() caller has exited
  // before destroying SessionPool (zero UAF even if caller threads are detached).
  pool->stop();
  pool.reset();

  excl_thread.join();
  for (auto& t : threads) t.join();
  CHECK(excl_done.load(std::memory_order_acquire));
  CHECK(run_exited.load(std::memory_order_acquire) == kRunCallers);
  CHECK(backend.allocated_slots_count() == 0);
  CHECK(backend.violation_count() == 0);
}

// ============================================================================
// 16. Chunked Prefill / Decode Interleaving (Zero-Stall ITL Proof + Cancel)
// ============================================================================
class ChunkedInterleaveBackend final : public bf::IBatchedModelBackend {
 public:
  explicit ChunkedInterleaveBackend(int slots, int chunk_size)
      : max_slots_(slots), chunk_size_(chunk_size), slots_(static_cast<size_t>(slots)) {}

  int max_slots() const noexcept override { return max_slots_; }
  bool supports_chunked_prefill() const noexcept override { return true; }

  bool prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                    const bf::SamplingParams& sampling, uint32_t& first_token,
                    std::string& err) override {
    int offset = 0;
    if (!begin_prefill_slot(slot_id, prompt_tokens, offset, err)) return false;
    bool done = false;
    while (!done) {
      if (!step_prefill_slot(slot_id, prompt_tokens, sampling, offset, done, first_token, err)) {
        return false;
      }
    }
    return true;
  }

  bool begin_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                          int& offset, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.allocated) {
      err = "double allocate in begin_prefill_slot";
      return false;
    }
    s.allocated = true;
    s.prompt = prompt_tokens;
    s.seed = 0;
    s.step = 0;
    s.pos = 0;
    ++allocated_;
    offset = 0;
    return true;
  }

  bool step_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                         const bf::SamplingParams& sampling, int& offset, bool& done,
                         uint32_t& first_token, std::string& err) override {
    (void)err;
    if (chunk_delay_us > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(chunk_delay_us));
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<size_t>(slot_id)];
    s.seed = sampling.seed;
    const int n = static_cast<int>(prompt_tokens.size());
    const int take = std::min(chunk_size_, n - offset);
    offset += take;
    s.pos = offset;
    timeline.push_back('P');
    done = (offset >= n);
    if (done) {
      first_token = expected_token_at(s.prompt, s.seed, 0);
      s.last_emitted = first_token;
      s.step = 1;
    }
    return true;
  }

  bool decode_batch(const std::vector<int>& slot_ids,
                    const std::vector<uint32_t>& input_tokens,
                    const std::vector<bf::SamplingParams>& samplings,
                    std::vector<uint32_t>& out_tokens, std::string& err) override {
    (void)samplings;
    (void)err;
    if (decode_delay_us > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(decode_delay_us));
    }
    std::lock_guard<std::mutex> lk(mu_);
    timeline.push_back('D');
    out_tokens.resize(slot_ids.size());
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      auto& s = slots_[static_cast<size_t>(slot_ids[i])];
      CHECK(s.allocated);
      CHECK(s.last_emitted == input_tokens[i]);
      const uint32_t tok = expected_token_at(s.prompt, s.seed, s.step);
      s.last_emitted = tok;
      ++s.step;
      ++s.pos;
      out_tokens[i] = tok;
    }
    return true;
  }

  void release_slot(int slot_id) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.allocated) {
      s.allocated = false;
      --allocated_;
    }
  }

  int allocated_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return allocated_;
  }

  std::string timeline_copy() const {
    std::lock_guard<std::mutex> lk(mu_);
    return timeline;
  }

  int chunk_delay_us = 2000;
  int decode_delay_us = 1000;

 private:
  int max_slots_;
  int chunk_size_;
  mutable std::mutex mu_;
  std::vector<MockSlotState> slots_;
  int allocated_ = 0;
  std::string timeline;
};

void test_chunked_prefill_interleaving() {
  std::printf("[TEST] chunked prefill / decode interleaving + mid-prefill cancel...\n");
  ChunkedInterleaveBackend backend(/*slots=*/4, /*chunk_size=*/16);
  bf::SessionPoolOptions opt;
  opt.max_active_slots = 4;
  opt.tick_interval_ms = 5;
  bf::SessionPool pool(backend, opt);

  // Start request A (short prompt, 24 decode tokens) so slot 0 is actively decoding.
  std::atomic<int> a_emitted{0};
  bf::BatchedPrefillRequest req_a{};
  req_a.prompt_tokens = {11, 22, 33, 44};
  req_a.max_new_tokens = 24;
  req_a.sampling.seed = 101;
  const auto exp_a = compute_serial_expected(req_a);

  std::vector<uint32_t> got_a;
  bf::SessionResult res_a;
  std::thread t_a([&]() {
    bf::SessionCallbacks cb{};
    cb.on_token = [&](uint32_t tok) {
      got_a.push_back(tok);
      a_emitted.fetch_add(1, std::memory_order_release);
      return true;
    };
    res_a = pool.run(req_a, cb);
  });

  // Wait until A has emitted >= 2 tokens (actively decoding).
  for (int i = 0; i < 500 && a_emitted.load(std::memory_order_acquire) < 2; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(a_emitted.load(std::memory_order_acquire) >= 2);

  // Submit request B with 96 prompt tokens (6 prefill chunks of 16).
  bf::BatchedPrefillRequest req_b{};
  req_b.prompt_tokens.resize(96);
  for (size_t i = 0; i < req_b.prompt_tokens.size(); ++i) {
    req_b.prompt_tokens[i] = static_cast<uint32_t>(500 + i);
  }
  req_b.max_new_tokens = 8;
  req_b.sampling.seed = 202;
  const auto exp_b = compute_serial_expected(req_b);

  std::vector<uint32_t> got_b;
  bf::SessionResult res_b;
  std::thread t_b([&]() {
    bf::SessionCallbacks cb{};
    cb.on_token = [&](uint32_t tok) {
      got_b.push_back(tok);
      return true;
    };
    res_b = pool.run(req_b, cb);
  });

  t_a.join();
  t_b.join();

  CHECK(res_a.ok && got_a == exp_a);
  CHECK(res_b.ok && got_b == exp_b);

  // Prove interleaving: there must be at least one 'D' strictly between two 'P' chunks!
  const std::string tl = backend.timeline_copy();
  const size_t first_b_p = tl.find('P', 1);  // after A's initial P
  const size_t last_p = tl.rfind('P');
  CHECK(first_b_p != std::string::npos && last_p > first_b_p);
  const size_t d_between = tl.find('D', first_b_p);
  CHECK(d_between != std::string::npos && d_between < last_p);

  // Also test mid-prefill cancellation via on_tick returning false.
  bf::BatchedPrefillRequest req_c{};
  req_c.prompt_tokens.resize(160);  // 10 chunks
  for (size_t i = 0; i < req_c.prompt_tokens.size(); ++i) {
    req_c.prompt_tokens[i] = static_cast<uint32_t>(900 + i);
  }
  req_c.max_new_tokens = 8;
  req_c.sampling.seed = 303;
  int ticks = 0;
  bf::SessionCallbacks cb_c{};
  cb_c.on_tick = [&]() {
    ++ticks;
    return ticks < 2;  // cancel mid-prefill
  };
  cb_c.on_token = [&](uint32_t) { return true; };
  const auto res_c = pool.run(req_c, cb_c);
  CHECK(res_c.cancelled);
  CHECK(backend.allocated_count() == 0);
  std::printf("  PASS (timeline=%s, mid-prefill cancel clean)\n", tl.c_str());
}

// ============================================================================
// 17. B==1 Speculative Fast-Path, Seamless B==1 <-> B==2 Transitions,
//     Mid-Burst EOS/Clamp, Fallback, Cancel, Fatal Recovery, & Slot-0 Preference
// ============================================================================
class SpeculativeMockBackend final : public bf::IBatchedModelBackend {
 public:
  explicit SpeculativeMockBackend(int slots, int spec_burst = 4, bool chunked = false,
                                  int chunk_size = 16)
      : max_slots_(slots),
        spec_burst_(spec_burst),
        chunked_(chunked),
        chunk_size_(chunk_size),
        slots_(static_cast<size_t>(slots)) {}

  int max_slots() const noexcept override { return max_slots_; }
  bool supports_chunked_prefill() const noexcept override { return chunked_; }
  bool supports_single_slot_spec() const noexcept override { return true; }

  bool prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                    const bf::SamplingParams& sampling, uint32_t& first_token,
                    std::string& err) override {
    int offset = 0;
    if (!begin_prefill_slot(slot_id, prompt_tokens, offset, err)) return false;
    bool done = false;
    while (!done) {
      if (!step_prefill_slot(slot_id, prompt_tokens, sampling, offset, done, first_token, err)) {
        return false;
      }
    }
    return true;
  }

  bool begin_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                          int& start_offset, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (poisoned_) {
      err = "spec backend poisoned";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.allocated) {
      err = "double allocate slot";
      return false;
    }
    s.allocated = true;
    s.prompt = prompt_tokens;
    s.seed = 0;
    s.step = 0;
    s.pos = 0;
    if (prompt_tokens.size() >= 2 && prompt_tokens[0] == 777777u) {
      s.stop_after_steps = static_cast<int>(prompt_tokens[1]);
      s.stop_tok = (prompt_tokens.size() >= 3) ? prompt_tokens[2] : kEosToken;
    } else {
      s.stop_after_steps = -1;
      s.stop_tok = kEosToken;
    }
    ++allocated_;
    allocated_slot_history_.push_back(slot_id);
    start_offset = 0;
    return true;
  }

  bool step_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                         const bf::SamplingParams& sampling, int& offset, bool& done,
                         uint32_t& first_token, std::string& err) override {
    (void)err;
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<size_t>(slot_id)];
    s.seed = sampling.seed;
    const int n = static_cast<int>(prompt_tokens.size());
    const int take = chunked_ ? std::min(chunk_size_, n - offset) : (n - offset);
    offset += take;
    s.pos = offset;
    events_.push_back("P" + std::to_string(slot_id));
    done = (offset >= n);
    if (done) {
      first_token = expected_token_at(s.prompt, s.seed, 0, s.stop_after_steps, s.stop_tok);
      s.last_emitted = first_token;
      s.step = 1;
    }
    return true;
  }

  bool decode_single_slot_spec(int slot_id, uint32_t input_token,
                               const bf::SamplingParams& sampling, int max_steps,
                               uint32_t eos_token_id, uint32_t im_end_token_id,
                               std::vector<uint32_t>& out_tokens, std::string& err) override {
    (void)eos_token_id;
    (void)im_end_token_id;
    const int delay = spec_delay_us.load(std::memory_order_acquire);
    if (delay > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(delay));
    }
    if (throw_on_spec.exchange(false, std::memory_order_acq_rel)) {
      std::lock_guard<std::mutex> lk(mu_);
      poisoned_ = true;
      throw std::runtime_error("simulated spec std::runtime_error");
    }

    std::lock_guard<std::mutex> lk(mu_);
    ++spec_calls_;
    if (poisoned_) {
      err = "spec backend poisoned";
      return false;
    }
    const int fail_at = fail_spec_on_call.load(std::memory_order_acquire);
    if (fail_at > 0 && static_cast<int>(spec_calls_) == fail_at) {
      fail_spec_on_call.store(0, std::memory_order_release);
      poisoned_ = true;
      err = "simulated spec CUDA error";
      return false;
    }

    auto& s = slots_[static_cast<size_t>(slot_id)];
    CHECK(s.allocated);
    CHECK(s.last_emitted == input_token);
    CHECK(s.seed == sampling.seed);

    if (force_fallback_empty.load(std::memory_order_acquire)) {
      out_tokens.clear();
      events_.push_back("F" + std::to_string(slot_id));
      return true;
    }

    // Optionally return extra tokens past max_steps or EOS to verify SessionPool clamps/truncates.
    const int extra = extra_overshoot_tokens.load(std::memory_order_acquire);
    const int count =
        (extra > 0) ? (std::min(spec_burst_, max_steps) + extra) : std::min(spec_burst_, max_steps);
    out_tokens.clear();
    out_tokens.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
      const uint32_t tok =
          expected_token_at(s.prompt, s.seed, s.step, s.stop_after_steps, s.stop_tok);
      out_tokens.push_back(tok);
      s.last_emitted = tok;
      ++s.step;
      ++s.pos;
    }
    events_.push_back("S" + std::to_string(slot_id));
    spec_cv_.notify_all();
    return true;
  }

  bool decode_batch(const std::vector<int>& slot_ids, const std::vector<uint32_t>& input_tokens,
                    const std::vector<bf::SamplingParams>& samplings,
                    std::vector<uint32_t>& out_tokens, std::string& err) override {
    const int delay = decode_delay_us.load(std::memory_order_acquire);
    if (delay > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(delay));
    }
    std::lock_guard<std::mutex> lk(mu_);
    ++batch_calls_;
    if (poisoned_) {
      err = "spec backend poisoned";
      return false;
    }
    const int fail_batch_at = fail_batch_on_call.load(std::memory_order_acquire);
    if (fail_batch_at > 0 && static_cast<int>(batch_calls_) == fail_batch_at) {
      fail_batch_on_call.store(0, std::memory_order_release);
      poisoned_ = true;
      err = "simulated batch CUDA error";
      return false;
    }
    const int bs = static_cast<int>(slot_ids.size());
    if (bs > max_batch_size_) max_batch_size_ = bs;
    events_.push_back("B" + std::to_string(bs));
    out_tokens.resize(slot_ids.size());
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      auto& s = slots_[static_cast<size_t>(slot_ids[i])];
      CHECK(s.allocated);
      CHECK(s.last_emitted == input_tokens[i]);
      CHECK(s.seed == samplings[i].seed);
      const uint32_t tok =
          expected_token_at(s.prompt, s.seed, s.step, s.stop_after_steps, s.stop_tok);
      out_tokens[i] = tok;
      s.last_emitted = tok;
      ++s.step;
      ++s.pos;
    }
    batch_cv_.notify_all();
    return true;
  }

  void release_slot(int slot_id) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.allocated) {
      s.allocated = false;
      s.prompt.clear();
      --allocated_;
    }
  }

  bool recover(std::string& err) override {
    (void)err;
    std::lock_guard<std::mutex> lk(mu_);
    CHECK(allocated_ == 0);
    poisoned_ = false;
    ++recover_calls_;
    return true;
  }

  bool wait_for_spec_calls(uint64_t n, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    return spec_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                             [&]() { return spec_calls_ >= n; });
  }

  bool wait_for_batch_size(int min_bs, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    return batch_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                              [&]() { return max_batch_size_ >= min_bs; });
  }

  uint64_t spec_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return spec_calls_;
  }
  uint64_t batch_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return batch_calls_;
  }
  uint64_t recover_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return recover_calls_;
  }
  int max_batch_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_batch_size_;
  }
  int allocated_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return allocated_;
  }
  std::vector<int> allocated_slot_history() const {
    std::lock_guard<std::mutex> lk(mu_);
    return allocated_slot_history_;
  }
  std::vector<std::string> events() const {
    std::lock_guard<std::mutex> lk(mu_);
    return events_;
  }

  std::atomic<int> spec_delay_us{0};
  std::atomic<int> decode_delay_us{0};
  std::atomic<bool> force_fallback_empty{false};
  std::atomic<int> extra_overshoot_tokens{0};
  std::atomic<int> fail_spec_on_call{0};
  std::atomic<int> fail_batch_on_call{0};
  std::atomic<bool> throw_on_spec{false};

 private:
  int max_slots_;
  int spec_burst_;
  bool chunked_;
  int chunk_size_;
  mutable std::mutex mu_;
  std::condition_variable spec_cv_;
  std::condition_variable batch_cv_;
  std::vector<MockSlotState> slots_;
  int allocated_ = 0;
  bool poisoned_ = false;
  uint64_t spec_calls_ = 0;
  uint64_t batch_calls_ = 0;
  uint64_t recover_calls_ = 0;
  int max_batch_size_ = 0;
  std::vector<int> allocated_slot_history_;
  std::vector<std::string> events_;
};

void test_single_slot_spec_burst_and_stats() {
  std::printf("[test] single_slot_spec_burst_and_stats...\n");
  SpeculativeMockBackend backend(/*slots=*/4, /*spec_burst=*/4);
  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 4;
  bf::SessionPool pool(backend, opts);

  // 1 (prefill) + 16 (4 bursts of 4) = 17 tokens -> 4 spec rounds, 0 decode_batch steps!
  bf::BatchedPrefillRequest req{};
  req.prompt_tokens = {10, 20, 30, 40};
  req.max_new_tokens = 17;
  req.sampling.seed = 42;
  const auto expected = compute_serial_expected(req);

  std::vector<uint32_t> streamed;
  bf::SessionCallbacks cb{};
  cb.on_token = [&](uint32_t tok) {
    streamed.push_back(tok);
    return true;
  };
  auto res = pool.run(req, cb);
  CHECK(res.ok);
  CHECK(!res.cancelled);
  CHECK(res.generated_tokens == expected);
  CHECK(streamed == expected);

  auto st = pool.stats();
  CHECK(st.single_slot_spec_rounds == 4);
  CHECK(st.single_slot_spec_tokens == 16);
  CHECK(st.batched_decode_steps == 0);
  CHECK(backend.spec_calls() == 4);
  CHECK(backend.batch_calls() == 0);
  CHECK(backend.allocated_count() == 0);

  // 1 (prefill) + 8 (2 bursts of 4) + 1 (remaining==1 falls to decode_batch) = 10 tokens.
  bf::BatchedPrefillRequest req2{};
  req2.prompt_tokens = {50, 60, 70};
  req2.max_new_tokens = 10;
  req2.sampling.seed = 43;
  auto res2 = pool.run(req2);
  CHECK(res2.ok);
  CHECK(res2.generated_tokens == compute_serial_expected(req2));

  st = pool.stats();
  CHECK(st.single_slot_spec_rounds == 6);
  CHECK(st.single_slot_spec_tokens == 24);
  CHECK(st.batched_decode_steps == 1);
  CHECK(st.batched_tokens_emitted == 1);
  CHECK(backend.allocated_count() == 0);
}

void test_single_slot_spec_seamless_transitions() {
  std::printf("[test] single_slot_spec_seamless_transitions...\n");
  SpeculativeMockBackend backend(/*slots=*/4, /*spec_burst=*/3);
  backend.spec_delay_us.store(4000, std::memory_order_release);
  backend.decode_delay_us.store(3000, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 4;
  bf::SessionPool pool(backend, opts);

  // Long solo request A starts in B==1 spec mode.
  bf::BatchedPrefillRequest req_a{};
  req_a.prompt_tokens = {100, 101, 102};
  req_a.max_new_tokens = 45;
  req_a.sampling.seed = 1001;
  const auto exp_a = compute_serial_expected(req_a);

  bf::SessionResult res_a{};
  std::thread t_a([&]() { res_a = pool.run(req_a); });

  // Wait until A has executed >= 2 B==1 spec rounds.
  CHECK(backend.wait_for_spec_calls(2, 2000));
  const uint64_t spec_before_b = backend.spec_calls();

  // Submit shorter request B while A is mid-stream -> must transition to B==2 decode_batch!
  bf::BatchedPrefillRequest req_b{};
  req_b.prompt_tokens = {200, 201, 202};
  req_b.max_new_tokens = 6;
  req_b.sampling.seed = 2002;
  const auto exp_b = compute_serial_expected(req_b);
  auto res_b = pool.run(req_b);
  CHECK(res_b.ok);
  CHECK(res_b.generated_tokens == exp_b);

  // Once B finishes, A should seamlessly resume B==1 spec mode until completion!
  t_a.join();
  CHECK(res_a.ok);
  CHECK(res_a.generated_tokens == exp_a);

  CHECK(backend.max_batch_size() >= 2);
  CHECK(backend.batch_calls() >= 5);
  CHECK(backend.spec_calls() > spec_before_b);  // Resumed spec after B finished!

  // Verify event timeline actually contains S0 -> ... -> B2 -> ... -> S0!
  const auto evs = backend.events();
  int seen_s_before_b2 = 0;
  int seen_b2 = 0;
  int seen_s_after_b2 = 0;
  for (const auto& e : evs) {
    if (e == "B2") {
      ++seen_b2;
    } else if (!e.empty() && e[0] == 'S') {
      if (seen_b2 == 0) {
        ++seen_s_before_b2;
      } else {
        ++seen_s_after_b2;
      }
    }
  }
  std::printf("  transitions: spec_before=%d, B2_steps=%d, spec_after=%d\n", seen_s_before_b2,
              seen_b2, seen_s_after_b2);
  CHECK(seen_s_before_b2 >= 2);
  CHECK(seen_b2 >= 4);
  CHECK(seen_s_after_b2 >= 1);
  CHECK(backend.allocated_count() == 0);
}

void test_single_slot_spec_eos_clamp_and_fallback() {
  std::printf("[test] single_slot_spec_eos_clamp_and_fallback...\n");
  SpeculativeMockBackend backend(/*slots=*/4, /*spec_burst=*/6);
  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 4;
  bf::SessionPool pool(backend, opts);

  // 1. Mid-burst EOS truncation: stop at step 4 (1 prefill + 3 inside 6-token burst)
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {777777u, 4u, kEosToken, 11u};
    req.max_new_tokens = 32;
    req.sampling.seed = 501;
    const auto expected = compute_serial_expected(req, /*stop_after_steps=*/4, kEosToken);
    CHECK(expected.size() == 4);
    CHECK(expected.back() == kEosToken);

    auto res = pool.run(req);
    CHECK(res.ok);
    CHECK(res.generated_tokens == expected);
    CHECK(pool.stats().single_slot_spec_tokens == 3);  // Only 3 emitted (not full burst of 6!)
  }

  // 2. Mid-burst <|im_end|> truncation: stop at step 5 (1 prefill + 4 inside 6-token burst)
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {777777u, 5u, kImEndToken, 22u};
    req.max_new_tokens = 32;
    req.sampling.seed = 502;
    const auto expected = compute_serial_expected(req, /*stop_after_steps=*/5, kImEndToken);
    CHECK(expected.size() == 5);
    CHECK(expected.back() == kImEndToken);

    auto res = pool.run(req);
    CHECK(res.ok);
    CHECK(res.generated_tokens == expected);
    CHECK(pool.stats().single_slot_spec_tokens == 7);  // 3 + 4
  }

  // 3. Backend overshoots max_new_tokens inside spec burst -> SessionPool MUST clamp strictly!
  {
    backend.extra_overshoot_tokens.store(5, std::memory_order_release);
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {81, 82, 83};
    req.max_new_tokens = 5;  // 1 prefill + 4 remaining, backend returns 9!
    req.sampling.seed = 503;
    const auto expected = compute_serial_expected(req);
    CHECK(expected.size() == 5);

    auto res = pool.run(req);
    backend.extra_overshoot_tokens.store(0, std::memory_order_release);
    CHECK(res.ok);
    CHECK(res.generated_tokens == expected);
    CHECK(pool.stats().single_slot_spec_tokens == 11);  // 7 + 4 (never 9!)
  }

  // 4. Clean fallback when decode_single_slot_spec returns true with empty out_tokens!
  {
    backend.force_fallback_empty.store(true, std::memory_order_release);
    const uint64_t spec_rounds_before = pool.stats().single_slot_spec_rounds;
    const uint64_t batch_steps_before = pool.stats().batched_decode_steps;

    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {91, 92, 93};
    req.max_new_tokens = 8;
    req.sampling.seed = 504;
    const auto expected = compute_serial_expected(req);

    auto res = pool.run(req);
    backend.force_fallback_empty.store(false, std::memory_order_release);
    CHECK(res.ok);
    CHECK(res.generated_tokens == expected);
    CHECK(pool.stats().single_slot_spec_rounds == spec_rounds_before);
    CHECK(pool.stats().batched_decode_steps == batch_steps_before + 7);
  }
  CHECK(backend.allocated_count() == 0);
}

void test_single_slot_spec_cancel_and_fatal_recovery() {
  std::printf("[test] single_slot_spec_cancel_and_fatal_recovery...\n");
  SpeculativeMockBackend backend(/*slots=*/4, /*spec_burst=*/4);
  backend.spec_delay_us.store(3000, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 4;
  bf::SessionPool pool(backend, opts);

  // 1. Mid-stream cancel via on_token returning false during speculative bursts.
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {301, 302};
    req.max_new_tokens = 40;
    req.sampling.seed = 601;
    const auto expected = compute_serial_expected(req);

    int seen = 0;
    bf::SessionCallbacks cb{};
    cb.on_token = [&](uint32_t) {
      ++seen;
      return seen < 6;  // cancel on 6th token (mid-burst!)
    };
    auto res = pool.run(req, cb);
    CHECK(!res.ok);
    CHECK(res.cancelled);
    CHECK(seen == 6);
    CHECK(res.generated_tokens.size() == 6);
    for (size_t i = 0; i < 6; ++i) CHECK(res.generated_tokens[i] == expected[i]);
  }

  backend.spec_delay_us.store(0, std::memory_order_release);

  // 2. Fatal error return from decode_single_slot_spec triggers recover() and pool stays healthy.
  {
    const uint64_t rec_before = backend.recover_calls();
    backend.fail_spec_on_call.store(static_cast<int>(backend.spec_calls() + 2),
                                    std::memory_order_release);
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {303, 304};
    req.max_new_tokens = 20;
    req.sampling.seed = 602;
    auto res = pool.run(req);
    CHECK(!res.ok);
    CHECK(!res.cancelled);
    CHECK(res.err == "simulated spec CUDA error");
    CHECK(backend.recover_calls() == rec_before + 1);
  }

  // 3. Exception thrown from decode_single_slot_spec triggers recover() and pool stays healthy.
  {
    const uint64_t rec_before = backend.recover_calls();
    backend.throw_on_spec.store(true, std::memory_order_release);
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {305, 306};
    req.max_new_tokens = 20;
    req.sampling.seed = 603;
    auto res = pool.run(req);
    CHECK(!res.ok);
    CHECK(!res.cancelled);
    CHECK(res.err.find("decode_single_slot_spec exception") != std::string::npos);
    CHECK(backend.recover_calls() == rec_before + 1);
  }

  // 4. Subsequent solo speculative request succeeds cleanly.
  {
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {307, 308};
    req.max_new_tokens = 13;
    req.sampling.seed = 604;
    auto res = pool.run(req);
    CHECK(res.ok);
    CHECK(res.generated_tokens == compute_serial_expected(req));
  }
  CHECK(backend.allocated_count() == 0);
}

void test_lowest_slot_id_preference_and_idle_burst() {
  std::printf("[test] lowest_slot_id_preference_and_idle_burst...\n");
  // Enable chunked prefill to test both lowest-slot-ID ordering AND simultaneous idle burst.
  SpeculativeMockBackend backend(/*slots=*/4, /*spec_burst=*/4, /*chunked=*/true,
                                 /*chunk_size=*/16);
  backend.decode_delay_us.store(3000, std::memory_order_release);

  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 4;
  opts.max_prefills_per_step = 1;
  bf::SessionPool pool(backend, opts);

  // Submit 2 concurrent requests at idle:
  //   Req 0 (short decode = 4 tokens -> finishes FIRST on slot 0)
  //   Req 1 (longer decode = 12 tokens -> finishes SECOND on slot 1)
  // Without descending free_slots maintenance, free_slots would end up [3, 2, 0, 1] and the
  // next solo request would erroneously get slot 1 instead of slot 0!
  StartLatch latch(2);
  bf::BatchedPrefillRequest req0{};
  req0.prompt_tokens = {11, 12, 13, 14};
  req0.max_new_tokens = 4;
  req0.sampling.seed = 701;

  bf::BatchedPrefillRequest req1{};
  req1.prompt_tokens = {21, 22, 23, 24};
  req1.max_new_tokens = 12;
  req1.sampling.seed = 702;

  bf::SessionResult r0{}, r1{};
  std::thread t0([&]() {
    latch.arrive_and_wait();
    r0 = pool.run(req0);
  });
  std::thread t1([&]() {
    latch.arrive_and_wait();
    r1 = pool.run(req1);
  });
  t0.join();
  t1.join();
  CHECK(r0.ok && r0.generated_tokens == compute_serial_expected(req0));
  CHECK(r1.ok && r1.generated_tokens == compute_serial_expected(req1));

  // Now submit a 3rd solo request after both slots 0 and 1 have been released out-of-order.
  bf::BatchedPrefillRequest req2{};
  req2.prompt_tokens = {31, 32, 33, 34};
  req2.max_new_tokens = 9;
  req2.sampling.seed = 703;
  auto r2 = pool.run(req2);
  CHECK(r2.ok && r2.generated_tokens == compute_serial_expected(req2));

  const auto hist = backend.allocated_slot_history();
  CHECK(hist.size() == 3);
  CHECK(hist[0] == 0);
  CHECK(hist[1] == 1);
  CHECK(hist[2] == 0);  // Must ALWAYS prefer lowest free slot ID (slot 0)!
  CHECK(backend.allocated_count() == 0);
}

void test_redteam_default_spec_fallback_failure_accounting_and_eos_release() {
  std::printf("[test] redteam_default_spec_fallback_failure_accounting_and_eos_release...\n");

  // 1. Default IBatchedModelBackend::decode_single_slot_spec() returns true with empty out_tokens
  //    (clean fallback to decode_batch, never triggers fatal recovery).
  {
    MockBatchedBackend base_backend(2);
    std::vector<uint32_t> out = {123, 456};
    std::string err = "unchanged";
    const bool ok = base_backend.decode_single_slot_spec(
        0, 42, bf::SamplingParams{}, 8, kEosToken, kImEndToken, out, err);
    CHECK(ok);
    CHECK(out.empty());
  }

  // 2. Fatal decode_batch while a concurrent chunked prefill is in flight:
  //    both active & prefilling requests fail cleanly, active_slots == 0, recover() runs once,
  //    and subsequent full-capacity concurrent requests never see duplicate slot IDs.
  {
    SpeculativeMockBackend backend(/*slots=*/2, /*spec_burst=*/4, /*chunked=*/true,
                                   /*chunk_size=*/8);
    backend.decode_delay_us.store(3000, std::memory_order_release);
    bf::SessionPoolOptions opts{};
    opts.max_active_slots = 2;
    bf::SessionPool pool(backend, opts);

    // Start req A (short prompt -> decoding on slot 0) with fallback to decode_batch.
    backend.force_fallback_empty.store(true, std::memory_order_release);
    backend.fail_batch_on_call.store(2, std::memory_order_release);

    bf::BatchedPrefillRequest req_a{};
    req_a.prompt_tokens = {1, 2, 3, 4};
    req_a.max_new_tokens = 12;
    req_a.sampling.seed = 801;

    // Long prompt req B (64 tokens = 8 chunks) arrives while A is decoding so prefilling_req is
    // non-null when decode_batch fails on call 2.
    bf::BatchedPrefillRequest req_b{};
    req_b.prompt_tokens.assign(64, 99u);
    req_b.max_new_tokens = 8;
    req_b.sampling.seed = 802;

    bf::SessionResult ra{}, rb{};
    std::thread ta([&]() { ra = pool.run(req_a); });
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::thread tb([&]() { rb = pool.run(req_b); });
    ta.join();
    tb.join();

    CHECK(!ra.ok && !ra.cancelled);
    CHECK(pool.stats().active_slots == 0);
    CHECK(backend.allocated_count() == 0);
    CHECK(backend.recover_calls() >= 1);

    // Follow-up full-capacity concurrent burst (2 slots) must succeed with zero double-allocs!
    backend.force_fallback_empty.store(false, std::memory_order_release);
    backend.decode_delay_us.store(1000, std::memory_order_release);
    StartLatch latch(2);
    bf::SessionResult r1{}, r2{};
    bf::BatchedPrefillRequest ok_req{};
    ok_req.prompt_tokens = {10, 20, 30, 40};
    ok_req.max_new_tokens = 8;
    ok_req.sampling.seed = 803;
    std::thread t1([&]() {
      latch.arrive_and_wait();
      r1 = pool.run(ok_req);
    });
    std::thread t2([&]() {
      latch.arrive_and_wait();
      r2 = pool.run(ok_req);
    });
    t1.join();
    t2.join();
    CHECK(r1.ok && r1.generated_tokens == compute_serial_expected(ok_req));
    CHECK(r2.ok && r2.generated_tokens == compute_serial_expected(ok_req));
    CHECK(pool.stats().active_slots == 0);
    CHECK(backend.allocated_count() == 0);
  }

  // 3. Mid-burst EOS immediately releases slot 0 and next solo request re-acquires slot 0 cleanly.
  {
    SpeculativeMockBackend backend(/*slots=*/4, /*spec_burst=*/6);
    bf::SessionPoolOptions opts{};
    opts.max_active_slots = 4;
    bf::SessionPool pool(backend, opts);

    bf::BatchedPrefillRequest eos_req{};
    eos_req.prompt_tokens = {777777u, 3u, kEosToken, 77u};
    eos_req.max_new_tokens = 24;
    eos_req.sampling.seed = 804;
    auto r_eos = pool.run(eos_req);
    CHECK(r_eos.ok);
    CHECK(r_eos.generated_tokens.size() == 3);
    CHECK(r_eos.generated_tokens.back() == kEosToken);
    CHECK(pool.stats().active_slots == 0);
    CHECK(backend.allocated_count() == 0);

    bf::BatchedPrefillRequest next_req{};
    next_req.prompt_tokens = {55, 56, 57, 58};
    next_req.max_new_tokens = 11;
    next_req.sampling.seed = 805;
    auto r_next = pool.run(next_req);
    CHECK(r_next.ok && r_next.generated_tokens == compute_serial_expected(next_req));
    const auto hist = backend.allocated_slot_history();
    CHECK(hist.size() == 2 && hist[0] == 0 && hist[1] == 0);
    CHECK(pool.stats().active_slots == 0);
    CHECK(backend.allocated_count() == 0);
  }
}

class MultiSlotSpecMockBackend final : public bf::IBatchedModelBackend {
 public:
  MultiSlotSpecMockBackend(int slots, int spec_burst, int cached_prefix = 0)
      : max_slots_(slots),
        spec_burst_(spec_burst),
        cached_prefix_(cached_prefix),
        slots_(static_cast<size_t>(slots)) {}

  int max_slots() const noexcept override { return max_slots_; }
  bool supports_chunked_prefill() const noexcept override { return true; }
  bool supports_single_slot_spec() const noexcept override { return true; }
  bool supports_multi_slot_spec() const noexcept override { return true; }

  bool prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                    const bf::SamplingParams& sampling, uint32_t& first_token,
                    std::string& err) override {
    int offset = 0;
    if (!begin_prefill_slot(slot_id, prompt_tokens, offset, err)) return false;
    bool done = false;
    while (!done) {
      if (!step_prefill_slot(slot_id, prompt_tokens, sampling, offset, done, first_token, err)) {
        return false;
      }
    }
    return true;
  }

  bool begin_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                          int& start_offset, std::string& err) override {
    (void)err;
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<size_t>(slot_id)];
    CHECK(!s.allocated);
    s.allocated = true;
    ++allocated_;
    s.prompt = prompt_tokens;
    s.step = 0;
    if (prompt_tokens.size() >= 2 && prompt_tokens[0] == 777777u) {
      s.stop_after_steps = static_cast<int>(prompt_tokens[1]);
      s.stop_tok = (prompt_tokens.size() >= 3) ? prompt_tokens[2] : kEosToken;
    } else {
      s.stop_after_steps = -1;
      s.stop_tok = kEosToken;
    }
    const int cap = std::max(0, static_cast<int>(prompt_tokens.size()) - 1);
    start_offset = std::min(cached_prefix_, cap);
    return true;
  }

  bool step_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                         const bf::SamplingParams& sampling, int& offset, bool& done,
                         uint32_t& first_token, std::string& err) override {
    (void)err;
    if (delay_us.load(std::memory_order_acquire) > 0) {
      std::this_thread::sleep_for(
          std::chrono::microseconds(delay_us.load(std::memory_order_acquire)));
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<size_t>(slot_id)];
    s.seed = sampling.seed;
    offset = static_cast<int>(prompt_tokens.size());
    done = true;
    first_token = expected_token_at(s.prompt, s.seed, 0, s.stop_after_steps, s.stop_tok);
    s.last_emitted = first_token;
    s.step = 1;
    return true;
  }

  bool decode_single_slot_spec(int slot_id, uint32_t input_token,
                               const bf::SamplingParams& sampling, int max_steps,
                               uint32_t eos_token_id, uint32_t im_end_token_id,
                               std::vector<uint32_t>& out_tokens, std::string& err) override {
    (void)sampling;
    (void)err;
    if (delay_us.load(std::memory_order_acquire) > 0) {
      std::this_thread::sleep_for(
          std::chrono::microseconds(delay_us.load(std::memory_order_acquire)));
    }
    std::lock_guard<std::mutex> lk(mu_);
    ++single_spec_calls_;
    last_single_spec_eos_ = eos_token_id;
    last_single_spec_im_end_ = im_end_token_id;
    auto& s = slots_[static_cast<size_t>(slot_id)];
    CHECK(s.allocated && s.last_emitted == input_token);
    out_tokens.clear();
    const int n = std::min(spec_burst_, max_steps);
    for (int k = 0; k < n; ++k) {
      const uint32_t tok =
          expected_token_at(s.prompt, s.seed, s.step, s.stop_after_steps, s.stop_tok);
      out_tokens.push_back(tok);
      s.last_emitted = tok;
      s.step += 1;
      if (tok == eos_token_id || tok == im_end_token_id) break;
    }
    return true;
  }

  bool decode_batch_spec(const std::vector<int>& slot_ids,
                         const std::vector<uint32_t>& input_tokens,
                         const std::vector<bf::SamplingParams>& samplings,
                         const std::vector<int>& max_steps,
                         const std::vector<bool>& ignore_eos,
                         uint32_t eos_token_id, uint32_t im_end_token_id,
                         std::vector<std::vector<uint32_t>>& out_tokens,
                         std::string& err) override {
    (void)samplings;
    (void)err;
    if (delay_us.load(std::memory_order_acquire) > 0) {
      std::this_thread::sleep_for(
          std::chrono::microseconds(delay_us.load(std::memory_order_acquire)));
    }
    std::lock_guard<std::mutex> lk(mu_);
    ++multi_spec_calls_;
    const size_t B = slot_ids.size();
    const int max_b = max_spec_batch_size.load(std::memory_order_acquire);
    if (force_multi_spec_fallback.load(std::memory_order_acquire) ||
        (max_b > 0 && static_cast<int>(B) > max_b)) {
      if (B >= 3) ++multi_spec_fallback_ge3_;
      out_tokens.clear();
      return true;
    }
    if (B == 2) ++multi_spec_applied_b2_;
    if (B == 4) ++multi_spec_applied_b4_;
    if (B == 8) ++multi_spec_applied_b8_;
    if (static_cast<int>(B) > max_observed_spec_b_) {
      max_observed_spec_b_ = static_cast<int>(B);
    }
    int burst_cap = spec_burst_;
    if (use_dspark_ladder.load(std::memory_order_acquire)) {
      // Mirrors dsv41_engine batch_spec_k_cap(B): B<=1->15, B==2->5, B<=4->3, B<=8->3, B>8->1
      const int k_cap = (B <= 1) ? 15 : (B == 2 ? 5 : (B <= 8 ? 3 : 1));
      CHECK(static_cast<int>(B) * (1 + k_cap) <= 32);
      burst_cap = std::min(burst_cap, 1 + k_cap);
    }
    out_tokens.assign(B, {});
    for (size_t i = 0; i < B; ++i) {
      auto& s = slots_[static_cast<size_t>(slot_ids[i])];
      CHECK(s.allocated && s.last_emitted == input_tokens[i]);
      const int n = std::min(burst_cap, max_steps[i]);
      const bool ign = (i < ignore_eos.size()) && ignore_eos[i];
      for (int k = 0; k < n; ++k) {
        const uint32_t tok =
            expected_token_at(s.prompt, s.seed, s.step, s.stop_after_steps, s.stop_tok);
        out_tokens[i].push_back(tok);
        s.last_emitted = tok;
        s.step += 1;
        if (!ign && (tok == eos_token_id || tok == im_end_token_id)) break;
      }
    }
    return true;
  }

  bool decode_batch(const std::vector<int>& slot_ids,
                    const std::vector<uint32_t>& input_tokens,
                    const std::vector<bf::SamplingParams>& samplings,
                    std::vector<uint32_t>& out_tokens,
                    std::string& err) override {
    (void)samplings;
    (void)err;
    if (delay_us.load(std::memory_order_acquire) > 0) {
      std::this_thread::sleep_for(
          std::chrono::microseconds(delay_us.load(std::memory_order_acquire)));
    }
    std::lock_guard<std::mutex> lk(mu_);
    ++decode_batch_calls_;
    if (slot_ids.size() >= 3) ++decode_batch_ge3_calls_;
    out_tokens.resize(slot_ids.size());
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      auto& s = slots_[static_cast<size_t>(slot_ids[i])];
      CHECK(s.allocated && s.last_emitted == input_tokens[i]);
      const uint32_t tok =
          expected_token_at(s.prompt, s.seed, s.step, s.stop_after_steps, s.stop_tok);
      out_tokens[i] = tok;
      s.last_emitted = tok;
      s.step += 1;
    }
    return true;
  }

  void release_slot(int slot_id) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<size_t>(slot_id)];
    if (s.allocated) {
      s.allocated = false;
      --allocated_;
    }
  }

  std::atomic<bool> force_multi_spec_fallback{false};
  std::atomic<bool> use_dspark_ladder{false};
  std::atomic<int> max_spec_batch_size{0};  // 0 = unlimited; >0 = fallback empty when B > max_b
  std::atomic<int> delay_us{0};

  uint64_t single_spec_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return single_spec_calls_;
  }
  uint64_t multi_spec_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return multi_spec_calls_;
  }
  uint64_t multi_spec_applied_b2() const {
    std::lock_guard<std::mutex> lk(mu_);
    return multi_spec_applied_b2_;
  }
  uint64_t multi_spec_applied_b4() const {
    std::lock_guard<std::mutex> lk(mu_);
    return multi_spec_applied_b4_;
  }
  uint64_t multi_spec_applied_b8() const {
    std::lock_guard<std::mutex> lk(mu_);
    return multi_spec_applied_b8_;
  }
  int max_observed_spec_b() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_observed_spec_b_;
  }
  uint64_t multi_spec_fallback_ge3() const {
    std::lock_guard<std::mutex> lk(mu_);
    return multi_spec_fallback_ge3_;
  }
  uint64_t decode_batch_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return decode_batch_calls_;
  }
  uint64_t decode_batch_ge3_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return decode_batch_ge3_calls_;
  }
  uint32_t last_single_spec_eos() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_single_spec_eos_;
  }
  uint32_t last_single_spec_im_end() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_single_spec_im_end_;
  }
  int allocated_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return allocated_;
  }

 private:
  int max_slots_ = 0;
  int spec_burst_ = 3;
  int cached_prefix_ = 0;
  mutable std::mutex mu_;
  std::vector<MockSlotState> slots_;
  int allocated_ = 0;
  uint64_t single_spec_calls_ = 0;
  uint64_t multi_spec_calls_ = 0;
  uint64_t multi_spec_applied_b2_ = 0;
  uint64_t multi_spec_applied_b4_ = 0;
  uint64_t multi_spec_applied_b8_ = 0;
  int max_observed_spec_b_ = 0;
  uint64_t multi_spec_fallback_ge3_ = 0;
  uint64_t decode_batch_calls_ = 0;
  uint64_t decode_batch_ge3_calls_ = 0;
  uint32_t last_single_spec_eos_ = 0;
  uint32_t last_single_spec_im_end_ = 0;
};

void test_ignore_eos_cached_prefix_and_multi_slot_spec() {
  std::printf("[test] ignore_eos_cached_prefix_and_multi_slot_spec...\n");

  // 1. Default IBatchedModelBackend::decode_batch_spec returns true with empty out_tokens.
  {
    MockBatchedBackend base(2);
    std::vector<std::vector<uint32_t>> out = {{1, 2}};
    std::string err;
    CHECK(!base.supports_multi_slot_spec());
    CHECK(base.decode_batch_spec({0, 1}, {10, 20}, {{}, {}}, {4, 4}, {false, true},
                                 kEosToken, kImEndToken, out, err));
    CHECK(out.empty());
  }

  // 2. ignore_eos on immediate EOS first_token (non-chunked MockBatchedBackend) continues to max_new_tokens.
  {
    MockBatchedBackend backend(2);
    bf::SessionPool pool(backend);
    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {kSentinelImmediateEos, 77};
    req.max_new_tokens = 8;
    req.ignore_eos = true;
    req.sampling.seed = 901;
    auto res = pool.run(req);
    CHECK(res.ok);
    CHECK(res.generated_tokens.size() == 8);
    CHECK(res.generated_tokens[0] == kEosToken);
    CHECK(backend.allocated_slots_count() == 0);
  }

  // 3. cached_prefix_tokens populated from begin_prefill_slot + single-slot spec passes UINT32_MAX when ignore_eos=true.
  {
    MultiSlotSpecMockBackend backend(/*slots=*/4, /*spec_burst=*/3, /*cached_prefix=*/5);
    bf::SessionPoolOptions opts{};
    opts.max_active_slots = 4;
    bf::SessionPool pool(backend, opts);

    bf::BatchedPrefillRequest req{};
    req.prompt_tokens = {777777u, 3u, kEosToken, 10u, 11u, 12u, 13u, 14u};
    req.max_new_tokens = 12;
    req.ignore_eos = true;
    req.sampling.seed = 902;
    auto res = pool.run(req);
    CHECK(res.ok);
    CHECK(res.cached_prefix_tokens == 5);
    CHECK(res.generated_tokens.size() == 12);
    CHECK(res.generated_tokens[2] == kEosToken);
    CHECK(backend.single_spec_calls() >= 1);
    CHECK(backend.last_single_spec_eos() == UINT32_MAX);
    CHECK(backend.last_single_spec_im_end() == UINT32_MAX);
    CHECK(backend.allocated_count() == 0);
  }

  // 4. Multi-slot decode_batch_spec (B >= 2): slot 0 ignores EOS -> 16 tokens, slot 1 honors EOS -> 4 tokens.
  {
    MultiSlotSpecMockBackend backend(/*slots=*/4, /*spec_burst=*/4, /*cached_prefix=*/3);
    backend.delay_us.store(1500, std::memory_order_release);
    bf::SessionPoolOptions opts{};
    opts.max_active_slots = 4;
    bf::SessionPool pool(backend, opts);

    bf::BatchedPrefillRequest req0{};
    req0.prompt_tokens = {777777u, 4u, kEosToken, 1u, 2u, 3u};
    req0.max_new_tokens = 16;
    req0.ignore_eos = true;
    req0.sampling.seed = 903;

    bf::BatchedPrefillRequest req1{};
    req1.prompt_tokens = {777777u, 4u, kEosToken, 4u, 5u, 6u};
    req1.max_new_tokens = 16;
    req1.ignore_eos = false;
    req1.sampling.seed = 904;

    StartLatch latch(2);
    bf::SessionResult r0{}, r1{};
    std::thread t0([&]() {
      latch.arrive_and_wait();
      r0 = pool.run(req0);
    });
    std::thread t1([&]() {
      latch.arrive_and_wait();
      r1 = pool.run(req1);
    });
    t0.join();
    t1.join();

    CHECK(r0.ok && r0.generated_tokens.size() == 16 && r0.generated_tokens[3] == kEosToken);
    CHECK(r0.cached_prefix_tokens == 3);
    CHECK(r1.ok && r1.generated_tokens.size() == 4 && r1.generated_tokens[3] == kEosToken);
    CHECK(r1.cached_prefix_tokens == 3);
    CHECK(backend.multi_spec_calls() >= 1);
    CHECK(backend.decode_batch_calls() == 0);
    CHECK(backend.allocated_count() == 0);
  }

  // 5. Multi-slot decode_batch_spec returning empty cleanly falls back to decode_batch!
  {
    MultiSlotSpecMockBackend backend(/*slots=*/4, /*spec_burst=*/4, /*cached_prefix=*/0);
    backend.force_multi_spec_fallback.store(true, std::memory_order_release);
    backend.delay_us.store(1500, std::memory_order_release);
    bf::SessionPoolOptions opts{};
    opts.max_active_slots = 4;
    bf::SessionPool pool(backend, opts);

    bf::BatchedPrefillRequest req0{};
    req0.prompt_tokens = {10, 20, 30};
    req0.max_new_tokens = 8;
    req0.sampling.seed = 905;

    bf::BatchedPrefillRequest req1{};
    req1.prompt_tokens = {40, 50, 60};
    req1.max_new_tokens = 8;
    req1.sampling.seed = 906;

    StartLatch latch(2);
    bf::SessionResult r0{}, r1{};
    std::thread t0([&]() {
      latch.arrive_and_wait();
      r0 = pool.run(req0);
    });
    std::thread t1([&]() {
      latch.arrive_and_wait();
      r1 = pool.run(req1);
    });
    t0.join();
    t1.join();

    CHECK(r0.ok && r0.generated_tokens == compute_serial_expected(req0));
    CHECK(r1.ok && r1.generated_tokens == compute_serial_expected(req1));
    CHECK(backend.multi_spec_calls() >= 1);
    CHECK(backend.decode_batch_calls() >= 1);
    CHECK(backend.allocated_count() == 0);
  }
}

void test_batch_spec_max_b2_and_ge3_fallback() {
  std::printf("[test] batch_spec_ladder_default_b8_and_env_overrides...\n");

  // 0. Policy invariants matching src/dsv41/dsv41_engine.cpp:
  //    kMaxDraftBlock=15, kRingExtra=16, kRoundMaxRows=32, default batch_spec_max_b=8,
  //    per-B ladder 1:15, 2:5, 4:3, 8:3, choose_k_single up to K=15, choose_k_batched
  //    monotonicity/gating, and prefetch_max_r default 4 with env overrides.
  {
    constexpr size_t kRingExtra = 16;
    constexpr size_t kRoundMaxRows = 32;
    constexpr size_t kMaxDraftBlock = 15;
    constexpr double kRoundMs[kMaxDraftBlock + 1] = {
        30.0, 35.2, 39.9, 44.9, 48.6, 52.1, 55.6, 59.1,
        62.6, 66.1, 69.6, 73.1, 76.6, 80.1, 83.6, 87.1,
    };
    constexpr double kDraftMs = 3.5;

    auto parse_env_size = [](const char* name, size_t def_val, size_t max_val) -> size_t {
      if (const char* e = std::getenv(name)) {
        char* end = nullptr;
        long parsed = std::strtol(e, &end, 10);
        if (end && end != e && parsed >= 0) {
          return static_cast<size_t>(std::min<long>(parsed, static_cast<long>(max_val)));
        }
      }
      return def_val;
    };
    auto batch_spec_max_b_live = [&]() -> size_t {
      return parse_env_size("BLACKFOLD_DSV41_BATCH_SPEC_MAX_B", 8, kRoundMaxRows);
    };
    auto batch_spec_k_cap_live = [&](size_t B) -> size_t {
      const size_t k_b4 = parse_env_size("BLACKFOLD_DSV41_BATCH_SPEC_K_B4", 3, kMaxDraftBlock);
      const size_t k_b8 = parse_env_size("BLACKFOLD_DSV41_BATCH_SPEC_K_B8", 3, kMaxDraftBlock);
      if (B <= 1) return kMaxDraftBlock;
      if (B == 2) return 5;
      if (B <= 4) return k_b4;
      if (B <= 8) return k_b8;
      return 1;
    };
    auto prefetch_max_r_live = [&]() -> size_t {
      return parse_env_size("BLACKFOLD_DSV41_PREFETCH_MAX_R", 4, kRoundMaxRows);
    };
    auto choose_k_single = [&](const float* conf, size_t kmax) -> size_t {
      const size_t limit = std::min<size_t>(kmax, kMaxDraftBlock);
      size_t best = 0;
      double best_v = -1.0;
      double surv = 1.0;
      double exp_toks = 1.0;
      for (size_t kk = 0; kk <= limit; ++kk) {
        if (kk > 0) {
          surv *= 1.0 / (1.0 + std::exp(-static_cast<double>(conf[kk - 1])));
          exp_toks += surv;
        }
        const double v = exp_toks / (kRoundMs[kk] + kDraftMs);
        if (v > best_v) {
          best = kk;
          best_v = v;
        }
      }
      return best;
    };
    auto choose_k_batched = [&](const float* conf, size_t kmax, size_t B) -> size_t {
      if (kmax == 0) return 0;
      if (B <= 1) return choose_k_single(conf, kmax);
      double verify_ms = 0.0;
      double row_ms = 0.0;
      double draft_ms = kDraftMs;
      if (B == 2) {
        verify_ms = 34.5;
        row_ms = 3.2;
        draft_ms = kDraftMs;
      } else if (B <= 4) {
        verify_ms = 42.0;
        row_ms = 4.8;
        draft_ms = kDraftMs;
      } else if (B <= 8) {
        verify_ms = 56.0;
        row_ms = 6.5;
        draft_ms = 2.0 * kDraftMs;
      } else {
        verify_ms = 56.0 + 3.5 * static_cast<double>(B - 8);
        row_ms = 6.5 + 0.5 * static_cast<double>(B - 8);
        draft_ms = static_cast<double>((B + 3) / 4) * kDraftMs;
      }
      const size_t limit = std::min<size_t>(kmax, kMaxDraftBlock);
      size_t best = 0;
      double best_v = 1.0 / verify_ms;
      double surv = 1.0;
      double exp_toks = 1.0;
      for (size_t kk = 1; kk <= limit; ++kk) {
        surv *= 1.0 / (1.0 + std::exp(-static_cast<double>(conf[kk - 1])));
        exp_toks += surv;
        const double v = exp_toks / (verify_ms + draft_ms + static_cast<double>(kk) * row_ms);
        if (v > best_v) {
          best = kk;
          best_v = v;
        }
      }
      return best;
    };

    // Save/restore env vars cleanly
    auto save_env = [](const char* k) -> std::pair<bool, std::string> {
      const char* v = std::getenv(k);
      return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string{});
    };
    auto restore_env = [](const char* k, const std::pair<bool, std::string>& prev) {
      if (prev.first) setenv(k, prev.second.c_str(), 1);
      else unsetenv(k);
    };
    const auto prev_max_b = save_env("BLACKFOLD_DSV41_BATCH_SPEC_MAX_B");
    const auto prev_k_b4 = save_env("BLACKFOLD_DSV41_BATCH_SPEC_K_B4");
    const auto prev_k_b8 = save_env("BLACKFOLD_DSV41_BATCH_SPEC_K_B8");
    const auto prev_pf = save_env("BLACKFOLD_DSV41_PREFETCH_MAX_R");
    unsetenv("BLACKFOLD_DSV41_BATCH_SPEC_MAX_B");
    unsetenv("BLACKFOLD_DSV41_BATCH_SPEC_K_B4");
    unsetenv("BLACKFOLD_DSV41_BATCH_SPEC_K_B8");
    unsetenv("BLACKFOLD_DSV41_PREFETCH_MAX_R");

    // Defaults & ladder safety
    CHECK(batch_spec_max_b_live() == 8);
    CHECK(batch_spec_k_cap_live(1) == 15);
    CHECK(batch_spec_k_cap_live(2) == 5);
    CHECK(batch_spec_k_cap_live(3) == 3);
    CHECK(batch_spec_k_cap_live(4) == 3);
    CHECK(batch_spec_k_cap_live(5) == 3);
    CHECK(batch_spec_k_cap_live(8) == 3);
    CHECK(batch_spec_k_cap_live(9) == 1);
    for (size_t B = 1; B <= 8; ++B) {
      const size_t kc = batch_spec_k_cap_live(B);
      CHECK(kc < kRingExtra);
      CHECK(B * (1 + kc) <= kRoundMaxRows);
    }
    CHECK(prefetch_max_r_live() == 4);

    // Env overrides
    setenv("BLACKFOLD_DSV41_BATCH_SPEC_MAX_B", "2", 1);
    CHECK(batch_spec_max_b_live() == 2);
    setenv("BLACKFOLD_DSV41_BATCH_SPEC_MAX_B", "4", 1);
    CHECK(batch_spec_max_b_live() == 4);
    setenv("BLACKFOLD_DSV41_BATCH_SPEC_MAX_B", "99", 1);
    CHECK(batch_spec_max_b_live() == kRoundMaxRows);
    setenv("BLACKFOLD_DSV41_BATCH_SPEC_K_B4", "0", 1);
    CHECK(batch_spec_k_cap_live(4) == 0);
    setenv("BLACKFOLD_DSV41_BATCH_SPEC_K_B8", "2", 1);
    CHECK(batch_spec_k_cap_live(8) == 2);
    setenv("BLACKFOLD_DSV41_PREFETCH_MAX_R", "0", 1);
    CHECK(prefetch_max_r_live() == 0);
    setenv("BLACKFOLD_DSV41_PREFETCH_MAX_R", "32", 1);
    CHECK(prefetch_max_r_live() == 32);

    restore_env("BLACKFOLD_DSV41_BATCH_SPEC_MAX_B", prev_max_b);
    restore_env("BLACKFOLD_DSV41_BATCH_SPEC_K_B4", prev_k_b4);
    restore_env("BLACKFOLD_DSV41_BATCH_SPEC_K_B8", prev_k_b8);
    restore_env("BLACKFOLD_DSV41_PREFETCH_MAX_R", prev_pf);

    // choose_k_single up to K=15
    float conf_hi[15], conf_lo[15], conf_mid[15];
    for (size_t i = 0; i < 15; ++i) {
      conf_hi[i] = 8.0f;
      conf_lo[i] = -8.0f;
      conf_mid[i] = 1.5f - 0.35f * static_cast<float>(i);
    }
    CHECK(choose_k_single(conf_lo, 15) == 0);
    CHECK(choose_k_single(conf_hi, 15) == 15);
    CHECK(choose_k_single(conf_hi, 20) == 15);  // clamped to kMaxDraftBlock
    CHECK(choose_k_single(conf_hi, 5) == 5);
    const size_t k_mid = choose_k_single(conf_mid, 15);
    CHECK(k_mid >= 2 && k_mid < 15);

    // choose_k_batched gating & monotonicity in confidence and B
    CHECK(choose_k_batched(conf_hi, 0, 4) == 0);
    CHECK(choose_k_batched(conf_hi, 15, 1) == 15);
    CHECK(choose_k_batched(conf_lo, 5, 2) == 0);
    CHECK(choose_k_batched(conf_lo, 3, 4) == 0);
    CHECK(choose_k_batched(conf_lo, 3, 8) == 0);
    CHECK(choose_k_batched(conf_hi, 5, 2) == 5);
    CHECK(choose_k_batched(conf_hi, 3, 4) == 3);
    CHECK(choose_k_batched(conf_hi, 3, 8) == 3);

    // Marginal confidence (-1.3 => p=0.214): accepted at B=2/4, gated off at B=8 (7ms draft cost!)
    const float conf_marg[3] = {-1.3f, -4.0f, -4.0f};
    CHECK(choose_k_batched(conf_marg, 3, 2) == 1);
    CHECK(choose_k_batched(conf_marg, 3, 4) == 1);
    CHECK(choose_k_batched(conf_marg, 3, 8) == 0);

    // Monotonicity sweep: higher conf never shrinks K; higher B never grows K
    const float levels[] = {-4.0f, -2.0f, -1.3f, -0.5f, 0.2f, 1.0f, 3.0f};
    for (size_t B : {size_t(2), size_t(4), size_t(8)}) {
      size_t prev_k = 0;
      for (float c : levels) {
        const float cf[5] = {c, c, c, c, c};
        const size_t k = choose_k_batched(cf, 5, B);
        CHECK(k >= prev_k);
        prev_k = k;
      }
    }
    for (float c : levels) {
      const float cf[5] = {c, c, c, c, c};
      const size_t k2 = choose_k_batched(cf, 5, 2);
      const size_t k4 = choose_k_batched(cf, 5, 4);
      const size_t k8 = choose_k_batched(cf, 5, 8);
      const size_t k9 = choose_k_batched(cf, 5, 9);
      CHECK(k2 >= k4 && k4 >= k8 && k8 >= k9);
    }
  }

  // 1. Default max_spec_batch_size == 8 with per-B ladder (B=8->4->2->1):
  //    SessionPool uses decode_batch_spec across all 8 concurrent slots with 0 fallback to
  //    decode_batch, exact outputs, and 0 dropped tokens.
  {
    MultiSlotSpecMockBackend backend(/*slots=*/8, /*spec_burst=*/16, /*cached_prefix=*/0);
    backend.max_spec_batch_size.store(8, std::memory_order_release);
    backend.use_dspark_ladder.store(true, std::memory_order_release);
    backend.delay_us.store(1500, std::memory_order_release);
    bf::SessionPoolOptions opts{};
    opts.max_active_slots = 8;
    opts.max_prefills_per_step = 8;
    bf::SessionPool pool(backend, opts);

    constexpr int kN = 8;
    const int kLens[kN] = {10, 14, 18, 22, 26, 30, 34, 42};
    std::vector<bf::BatchedPrefillRequest> reqs(kN);
    std::vector<std::vector<uint32_t>> expected(kN);
    std::vector<std::vector<uint32_t>> streamed(kN);
    std::vector<bf::SessionResult> results(kN);

    for (int i = 0; i < kN; ++i) {
      reqs[i].prompt_tokens = {static_cast<uint32_t>(1100 + i), static_cast<uint32_t>(1200 + i),
                               static_cast<uint32_t>(1300 + i)};
      reqs[i].max_new_tokens = kLens[i];
      reqs[i].sampling.seed = static_cast<uint64_t>(5000 + i);
      expected[i] = compute_serial_expected(reqs[i]);
    }

    StartLatch latch(kN);
    std::vector<std::thread> threads;
    for (int i = 0; i < kN; ++i) {
      threads.emplace_back([&, i]() {
        bf::SessionCallbacks cb{};
        cb.on_token = [&, i](uint32_t t) {
          streamed[static_cast<size_t>(i)].push_back(t);
          return true;
        };
        latch.arrive_and_wait();
        results[static_cast<size_t>(i)] = pool.run(reqs[static_cast<size_t>(i)], cb);
      });
    }
    for (auto& th : threads) th.join();

    for (int i = 0; i < kN; ++i) {
      const auto idx = static_cast<size_t>(i);
      CHECK(results[idx].ok && !results[idx].cancelled);
      CHECK(results[idx].generated_tokens == expected[idx]);
      CHECK(streamed[idx] == expected[idx]);
    }

    CHECK(backend.max_observed_spec_b() >= 4);
    CHECK(backend.decode_batch_calls() == 0);
    CHECK(backend.single_spec_calls() >= 1);
    CHECK(backend.allocated_count() == 0);
    auto st = pool.stats();
    CHECK(st.active_slots == 0 && st.failed_requests == 0 && st.completed_requests == kN);
  }

  // 2. Override max_spec_batch_size == 2 (BLACKFOLD_DSV41_BATCH_SPEC_MAX_B=2 A/B fallback):
  //    At B == 4 -> 3 -> 2 -> 1, decode_batch_spec returns true with empty out_tokens while
  //    B >= 3, so SessionPool cleanly falls back to decode_batch; once B drops to 2,
  //    SessionPool resumes using decode_batch_spec. All 4 streams must match serial reference
  //    exactly with 0 dropped tokens.
  {
    MultiSlotSpecMockBackend backend(/*slots=*/4, /*spec_burst=*/4, /*cached_prefix=*/0);
    backend.max_spec_batch_size.store(2, std::memory_order_release);
    backend.delay_us.store(1500, std::memory_order_release);
    bf::SessionPoolOptions opts{};
    opts.max_active_slots = 4;
    opts.max_prefills_per_step = 4;
    bf::SessionPool pool(backend, opts);

    constexpr int kN = 4;
    const int kLens[kN] = {8, 12, 22, 26};
    std::vector<bf::BatchedPrefillRequest> reqs(kN);
    std::vector<std::vector<uint32_t>> expected(kN);
    std::vector<std::vector<uint32_t>> streamed(kN);
    std::vector<bf::SessionResult> results(kN);

    for (int i = 0; i < kN; ++i) {
      reqs[i].prompt_tokens = {static_cast<uint32_t>(300 + i), static_cast<uint32_t>(400 + i),
                               static_cast<uint32_t>(500 + i)};
      reqs[i].max_new_tokens = kLens[i];
      reqs[i].sampling.seed = static_cast<uint64_t>(2000 + i);
      expected[i] = compute_serial_expected(reqs[i]);
    }

    StartLatch latch(kN);
    std::vector<std::thread> threads;
    for (int i = 0; i < kN; ++i) {
      threads.emplace_back([&, i]() {
        bf::SessionCallbacks cb{};
        cb.on_token = [&, i](uint32_t t) {
          streamed[static_cast<size_t>(i)].push_back(t);
          return true;
        };
        latch.arrive_and_wait();
        results[static_cast<size_t>(i)] = pool.run(reqs[static_cast<size_t>(i)], cb);
      });
    }
    for (auto& th : threads) th.join();

    for (int i = 0; i < kN; ++i) {
      const auto idx = static_cast<size_t>(i);
      CHECK(results[idx].ok && !results[idx].cancelled);
      CHECK(results[idx].generated_tokens == expected[idx]);
      CHECK(streamed[idx] == expected[idx]);
    }

    CHECK(backend.multi_spec_fallback_ge3() >= 1);
    CHECK(backend.decode_batch_ge3_calls() >= 1);
    CHECK(backend.multi_spec_applied_b2() >= 1);
    CHECK(backend.allocated_count() == 0);
    auto st = pool.stats();
    CHECK(st.active_slots == 0 && st.failed_requests == 0 && st.completed_requests == kN);
  }
}

void test_dpool_span_state_chunk_boundaries() {
  std::printf("[test] dpool_span_state_chunk_boundaries...\n");
  constexpr size_t kWindow = 128;

  // 1. 8192-straddling prompt: chunk 1 absorbs [8130, 8192) (62 < 128 -> not yet valid),
  //    chunk 2 absorbs [8192, 8258) (contiguous extension -> 128 tokens -> valid == true!).
  {
    bf::dsv41::DpoolSpanState st{};
    size_t dpool_absorbed = 0;
    st.record_slot_absorb(8130, 8192, kWindow);
    dpool_absorbed = st.valid ? st.absorbed : 0;
    CHECK(st.has_span);
    CHECK(st.span_start == 8130);
    CHECK(st.absorbed == 8192);
    CHECK(!st.valid);
    CHECK(dpool_absorbed == 0);

    st.record_slot_absorb(8192, 8258, kWindow);
    dpool_absorbed = st.valid ? st.absorbed : 0;
    CHECK(st.has_span);
    CHECK(st.span_start == 8130);
    CHECK(st.absorbed == 8258);
    CHECK(st.valid);
    CHECK(dpool_absorbed == 8258);

    // Speculative decode extends contiguously, and a rejected draft re-verifying at an earlier
    // position inside [span_start, absorbed] keeps valid == true!
    for (size_t p = 8258; p < 8263; ++p) {
      st.record_batch_pos(p, kWindow);
    }
    CHECK(st.valid && st.span_start == 8130 && st.absorbed == 8263);
    st.record_batch_pos(8260, kWindow);  // rejected draft at 8260 replaced
    CHECK(st.valid && st.span_start == 8130 && st.absorbed == 8261);
  }

  // 2. Non-contiguous gap: [8130, 8192) then [8200, 8250) -> stays valid == false!
  {
    bf::dsv41::DpoolSpanState st{};
    st.record_slot_absorb(8130, 8192, kWindow);
    CHECK(!st.valid);
    st.record_slot_absorb(8200, 8250, kWindow);
    CHECK(st.has_span);
    CHECK(st.span_start == 8200);
    CHECK(st.absorbed == 8250);
    CHECK(!st.valid);
  }

  // 3. Short prompt starting at 0: [0, 17) -> valid == true immediately!
  {
    bf::dsv41::DpoolSpanState st{};
    st.record_slot_absorb(0, 17, kWindow);
    CHECK(st.has_span);
    CHECK(st.span_start == 0);
    CHECK(st.absorbed == 17);
    CHECK(st.valid);
  }

  // 4. Invalidation on absorb_dpool == false followed by partial non-window absorb -> stays
  //    valid == false and synced dpool_absorbed == 0!
  {
    bf::dsv41::DpoolSpanState st{};
    st.set_valid_prefix(4096, kWindow);
    CHECK(st.valid && st.span_start == 0 && st.absorbed == 4096);

    st.reset();
    size_t dpool_absorbed = st.valid ? st.absorbed : 0;
    CHECK(!st.has_span && !st.valid && st.absorbed == 0 && dpool_absorbed == 0);

    st.record_slot_absorb(4096, 4150, kWindow);  // 54 < 128
    dpool_absorbed = st.valid ? st.absorbed : 0;
    CHECK(!st.valid && st.span_start == 4096 && st.absorbed == 4150 && dpool_absorbed == 0);

    st.record_batch_pos(4150, kWindow);  // 55 < 128
    dpool_absorbed = st.valid ? st.absorbed : 0;
    CHECK(!st.valid && st.span_start == 4096 && st.absorbed == 4151 && dpool_absorbed == 0);

    // Valid prefix resume with pos == 0 stays invalid.
    st.set_valid_prefix(0, kWindow);
    CHECK(!st.has_span && !st.valid && st.absorbed == 0);
  }
}

// Mock chunked backend that simulates slot-0 exact terminal-logit hits
// (begin_prefill_slot returns start_offset == prompt_tokens.size() and step_prefill_slot
// returns first_token immediately with 0 prefill chunks executed).
class ExactReplayChunkedMockBackend final : public bf::IBatchedModelBackend {
 public:
  explicit ExactReplayChunkedMockBackend(int slots) : slots_(static_cast<size_t>(slots)) {}

  int max_slots() const noexcept override { return static_cast<int>(slots_.size()); }
  bool supports_chunked_prefill() const noexcept override { return true; }

  bool prefill_slot(int, const std::vector<uint32_t>&, const bf::SamplingParams&, uint32_t&,
                    std::string& err) override {
    err = "unexpected non-chunked prefill_slot";
    return false;
  }

  bool begin_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                          int& start_offset, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) {
      err = "invalid slot_id";
      return false;
    }
    auto& s = slots_[static_cast<size_t>(slot_id)];
    s.allocated = true;
    s.prompt = prompt_tokens;
    s.step = 0;
    s.exact_hit = false;

    std::vector<int32_t> p32(prompt_tokens.size());
    for (size_t i = 0; i < prompt_tokens.size(); ++i) p32[i] = static_cast<int32_t>(prompt_tokens[i]);

    if (slot_id == 0) {
      const uint32_t mode = exact_.match_mode(p32.data(), p32.size());
      if (mode == bf::dsv41::ExactHeadState::kModeLiveHit) {
        s.exact_hit = true;
        start_offset = static_cast<int>(prompt_tokens.size());
        ++live_hits_;
        return true;
      }
      if (mode == bf::dsv41::ExactHeadState::kModeCkptHit) {
        exact_.on_ckpt_restored();
        s.exact_hit = true;
        start_offset = static_cast<int>(prompt_tokens.size());
        ++ckpt_hits_;
        return true;
      }
      exact_.invalidate();
    }
    start_offset = 0;
    return true;
  }

  bool step_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                         const bf::SamplingParams& sampling, int& offset, bool& done,
                         uint32_t& first_token, std::string& err) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto& s = slots_[static_cast<size_t>(slot_id)];
    s.seed = sampling.seed;
    if (slot_id == 0 && s.exact_hit && offset == static_cast<int>(prompt_tokens.size())) {
      first_token = expected_token_at(prompt_tokens, sampling.seed, 0);
      s.last_emitted = first_token;
      s.step = 1;
      s.exact_hit = false;
      done = true;
      return true;
    }
    if (offset >= static_cast<int>(prompt_tokens.size())) {
      err = "step_prefill_slot past end without exact_hit";
      return false;
    }
    ++prefill_chunks_executed_;
    const int next_off = std::min<int>(static_cast<int>(prompt_tokens.size()), offset + 4);
    offset = next_off;
    if (offset < static_cast<int>(prompt_tokens.size())) {
      done = false;
      first_token = 0;
      return true;
    }
    if (slot_id == 0) {
      std::vector<int32_t> p32(prompt_tokens.size());
      for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        p32[i] = static_cast<int32_t>(prompt_tokens[i]);
      }
      exact_.record_prefill_complete(p32.data(), p32.size(), true, true);
    }
    first_token = expected_token_at(prompt_tokens, sampling.seed, 0);
    s.last_emitted = first_token;
    s.step = 1;
    done = true;
    return true;
  }

  bool decode_batch(const std::vector<int>& slot_ids,
                    const std::vector<uint32_t>& input_tokens,
                    const std::vector<bf::SamplingParams>& samplings,
                    std::vector<uint32_t>& out_tokens,
                    std::string&) override {
    std::lock_guard<std::mutex> lk(mu_);
    out_tokens.resize(slot_ids.size());
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      const int sid = slot_ids[i];
      if (sid == 0 && exact_.on_slot0_decode_start(true)) {
        exact_.mark_ckpt_saved();
        ++ckpt_captures_;
      }
      auto& s = slots_[static_cast<size_t>(sid)];
      CHECK(s.last_emitted == input_tokens[i]);
      const uint32_t tok = expected_token_at(s.prompt, samplings[i].seed, s.step);
      s.last_emitted = tok;
      s.step += 1;
      out_tokens[i] = tok;
    }
    return true;
  }

  void release_slot(int slot_id) override {
    std::lock_guard<std::mutex> lk(mu_);
    slots_[static_cast<size_t>(slot_id)].allocated = false;
    slots_[static_cast<size_t>(slot_id)].exact_hit = false;
  }

  uint64_t prefill_chunks() const { return prefill_chunks_executed_; }
  uint64_t live_hits() const { return live_hits_; }
  uint64_t ckpt_hits() const { return ckpt_hits_; }
  uint64_t ckpt_captures() const { return ckpt_captures_; }

 private:
  struct Slot {
    bool allocated = false;
    bool exact_hit = false;
    std::vector<uint32_t> prompt;
    uint64_t seed = 0;
    int step = 0;
    uint32_t last_emitted = 0;
  };
  mutable std::mutex mu_;
  std::vector<Slot> slots_;
  bf::dsv41::ExactHeadState exact_;
  uint64_t prefill_chunks_executed_ = 0;
  uint64_t live_hits_ = 0;
  uint64_t ckpt_hits_ = 0;
  uint64_t ckpt_captures_ = 0;
};

void test_dsv41_exact_head_cache_and_rdma_settings() {
  std::printf("[test] dsv41_exact_head_cache_and_rdma_settings...\n");

  // 1. Verify RdmaSettings defaults (16 MiB/slot x 8 slots pipelined RS+AG stripes, 48 SMs,
  //    ps0cks multi-QP striping + overlap blocks) and multi-QP wire protocol helpers.
  {
    bf::dsv41::RdmaSettings rcfg{};
    CHECK(rcfg.max_bytes == 16777216ull);
    CHECK(rcfg.slots == 8u);
    CHECK(rcfg.qps_per_peer == 2u);
    CHECK(rcfg.qp_stripe_min_bytes == 65536ull);
    CHECK(rcfg.credit_window == 0u);
    CHECK(rcfg.overlap_blocks == 48u);
    CHECK(rcfg.stage_blocks == 48u);
    CHECK(rcfg.collect_blocks == 48u);

    // Multi-QP selection: small decode stays 1-QP; large prefill stripes across QPs.
    using namespace bf::dsv41::rdma_detail;
    CHECK(select_active_qps(0, 4, 65536) == 1u);
    CHECK(select_active_qps(20480, 2, 65536) == 1u);
    CHECK(select_active_qps(65535, 4, 65536) == 1u);
    CHECK(select_active_qps(65536, 2, 65536) == 2u);
    CHECK(select_active_qps(2097152, 4, 65536) == 4u);
    CHECK(select_active_qps(2097152, 1, 65536) == 1u);
    CHECK(select_active_qps(32, 4, 0) == 2u);  // capped by 16B alignment

    // 16B-aligned byte partitioning across rails & QPs covers [0, N) exactly with zero gaps.
    for (uint64_t total : {0ull, 16ull, 48ull, 65536ull, 2097152ull, 2162688ull, 4194320ull}) {
      for (uint32_t parts : {1u, 2u, 3u, 4u}) {
        uint64_t covered = 0;
        for (uint32_t i = 0; i < parts; ++i) {
          auto [off, len] = split_part_16(total, parts, i);
          CHECK(off == covered);
          if (i + 1 < parts) CHECK((len % 16ull) == 0);
          covered += len;
        }
        CHECK(covered == total);
      }
    }

    // 28-bit imm_data encoding/decoding: in-order, out-of-order across QPs, and wraparound.
    {
      auto [q1, k1] = decode_imm_host(0, encode_imm_host(1, 2));
      CHECK(q1 == 1 && k1 == 2);
      // Out-of-order: q=5 arrives on QP0 before q=4 arrives on QP1.
      auto [q5, k5] = decode_imm_host(3, encode_imm_host(5, 4));
      CHECK(q5 == 5 && k5 == 4);
      auto [q4, k4] = decode_imm_host(5, encode_imm_host(4, 4));
      CHECK(q4 == 4 && k4 == 4);
      // 28-bit boundary wraparound forward and backward.
      const uint64_t boundary = 1ull << kImmSeqBits;
      auto [qw_fwd, kw_fwd] = decode_imm_host(boundary - 2, encode_imm_host(boundary + 3, 2));
      CHECK(qw_fwd == boundary + 3 && kw_fwd == 2);
      auto [qw_bwd, kw_bwd] = decode_imm_host(boundary + 3, encode_imm_host(boundary - 1, 2));
      CHECK(qw_bwd == boundary - 1 && kw_bwd == 2);
    }

    // Uninitialized Engram zero-copy APIs reject cleanly without crashing.
    bf::dsv41::Dsv41Engram eng;
    int32_t seq[4] = {1, 2, 3, 4};
    uint16_t dst[16]{};
    size_t out_elems = 123;
    std::string err;
    CHECK(!eng.fetch_rows_into(1, seq, 4, 0, 4, dst, 16, out_elems, err));
    CHECK(!err.empty());
  }

  // 2. Unit-test ExactHeadState transitions directly (live hit, lazy ckpt capture, ckpt hit,
  //    tail-clear boundary, other-slot prefill boundary, invalidation).
  {
    bf::dsv41::ExactHeadState st{};
    const std::vector<int32_t> p1 = {10, 20, 30, 40, 50};
    const std::vector<int32_t> p2 = {10, 20, 30, 40, 99};
    CHECK(st.match_mode(p1.data(), p1.size()) == 0u);

    st.record_prefill_complete(p1.data(), p1.size(), /*is_rank0=*/true, /*dp_valid=*/true);
    CHECK(st.live_clean && !st.ckpt_valid && st.dpool_valid && st.len == 5);
    CHECK(st.match_mode(p1.data(), p1.size()) == bf::dsv41::ExactHeadState::kModeLiveHit);
    CHECK(st.match_mode(p2.data(), p2.size()) == 0u);

    // Other slot prefill with len <= slot_cap preserves exact cache; len > slot_cap invalidates.
    st.on_other_slot_prefill(/*slot_cap=*/16);
    CHECK(st.match_mode(p1.data(), p1.size()) == bf::dsv41::ExactHeadState::kModeLiveHit);

    // First decode step on slot 0 requests lazy checkpoint capture and clears live_clean.
    CHECK(st.on_slot0_decode_start(/*prefix_cache_enabled=*/true));
    CHECK(!st.live_clean && !st.ckpt_valid);
    st.mark_ckpt_saved();
    CHECK(st.ckpt_valid);
    CHECK(!st.on_slot0_decode_start(true));  // subsequent decode steps do not re-capture
    CHECK(st.match_mode(p1.data(), p1.size()) == bf::dsv41::ExactHeadState::kModeCkptHit);

    // clear_state_tail(from_pos == len) preserves exact checkpoint; from_pos < len invalidates.
    st.on_clear_tail(5);
    CHECK(st.match_mode(p1.data(), p1.size()) == bf::dsv41::ExactHeadState::kModeCkptHit);
    st.on_ckpt_restored();
    CHECK(st.live_clean && st.ckpt_valid);
    // Decode after restore does NOT trigger a redundant re-capture since ckpt_valid is true!
    CHECK(!st.on_slot0_decode_start(true));
    CHECK(!st.live_clean && st.ckpt_valid);

    st.on_clear_tail(4);
    CHECK(st.len == 0 && st.match_mode(p1.data(), p1.size()) == 0u);

    st.record_prefill_complete(p1.data(), p1.size(), true, false);
    st.on_other_slot_prefill(/*slot_cap=*/4);  // len=5 > slot_cap=4 -> invalidates!
    CHECK(st.len == 0 && st.match_mode(p1.data(), p1.size()) == 0u);
  }

  // 3. End-to-end SessionPool exact warm replay for max_new_tokens=1 (live hit) AND
  //    max_new_tokens=16 (ckpt hit + repeated ckpt hit with single lazy capture).
  {
    ExactReplayChunkedMockBackend backend(4);
    bf::SessionPoolOptions opts{};
    opts.max_active_slots = 4;
    bf::SessionPool pool(backend, opts);

    bf::BatchedPrefillRequest req1{};
    req1.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    req1.max_new_tokens = 1;
    req1.sampling.seed = 4242;

    // Cold request (max_new_tokens=1) -> runs 3 chunks (4+4+2)
    auto r1 = pool.run(req1);
    CHECK(r1.ok);
    CHECK(r1.cached_prefix_tokens == 0);
    CHECK(r1.generated_tokens == compute_serial_expected(req1));
    CHECK(backend.prefill_chunks() == 3);
    CHECK(backend.live_hits() == 0 && backend.ckpt_hits() == 0);

    // Exact warm replay (max_new_tokens=1) -> ExactLiveHit, 0 prefill chunks, cached=10!
    auto r2 = pool.run(req1);
    CHECK(r2.ok);
    CHECK(r2.cached_prefix_tokens == 10);
    CHECK(r2.generated_tokens == r1.generated_tokens);
    CHECK(backend.prefill_chunks() == 3);
    CHECK(backend.live_hits() == 1 && backend.ckpt_hits() == 0 && backend.ckpt_captures() == 0);

    // Exact warm replay with max_new_tokens=16 -> ExactLiveHit + 1 lazy ckpt capture on decode!
    bf::BatchedPrefillRequest req16 = req1;
    req16.max_new_tokens = 16;
    auto r3 = pool.run(req16);
    CHECK(r3.ok);
    CHECK(r3.cached_prefix_tokens == 10);
    CHECK(r3.generated_tokens == compute_serial_expected(req16));
    CHECK(backend.prefill_chunks() == 3);
    CHECK(backend.live_hits() == 2 && backend.ckpt_hits() == 0 && backend.ckpt_captures() == 1);

    // Second exact warm replay with max_new_tokens=16 -> ExactCkptHit, 0 prefill chunks,
    // NO redundant ckpt capture, bit-exact identical 16 tokens!
    auto r4 = pool.run(req16);
    CHECK(r4.ok);
    CHECK(r4.cached_prefix_tokens == 10);
    CHECK(r4.generated_tokens == r3.generated_tokens);
    CHECK(backend.prefill_chunks() == 3);
    CHECK(backend.live_hits() == 2 && backend.ckpt_hits() == 1 && backend.ckpt_captures() == 1);

    // Third exact warm replay with max_new_tokens=1 -> ExactCkptHit, bit-exact first token!
    auto r5 = pool.run(req1);
    CHECK(r5.ok);
    CHECK(r5.cached_prefix_tokens == 10);
    CHECK(r5.generated_tokens == r1.generated_tokens);
    CHECK(backend.prefill_chunks() == 3);
    CHECK(backend.ckpt_hits() == 2 && backend.ckpt_captures() == 1);
  }
}

class ShortBatchMockBackend final : public bf::IBatchedModelBackend {
 public:
  explicit ShortBatchMockBackend(int slots) : inner_(slots) {}

  int max_slots() const noexcept override { return inner_.max_slots(); }
  int max_ctx() const noexcept override { return inner_.max_ctx(); }
  bool supports_batched_short_prefill() const noexcept override { return true; }

  bool prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                    const bf::SamplingParams& sampling, uint32_t& first_token,
                    std::string& err) override {
    ++single_prefill_calls_;
    return inner_.prefill_slot(slot_id, prompt_tokens, sampling, first_token, err);
  }

  bool prefill_short_batch(const std::vector<int>& slot_ids,
                           const std::vector<const std::vector<uint32_t>*>& prompts,
                           const std::vector<bf::SamplingParams>& samplings,
                           std::vector<uint32_t>& first_tokens, std::string& err) override {
    CHECK(slot_ids.size() >= 2);
    CHECK(slot_ids.size() == prompts.size());
    CHECK(slot_ids.size() == samplings.size());
    ++short_batch_attempts_;
    first_tokens.clear();
    if (force_fallback.load(std::memory_order_acquire)) {
      return true;  // clean fallback to per-slot prefill
    }
    ++short_batch_successes_;
    const int bs = static_cast<int>(slot_ids.size());
    if (bs > max_short_batch_size_) max_short_batch_size_ = bs;
    first_tokens.resize(slot_ids.size());
    for (size_t i = 0; i < slot_ids.size(); ++i) {
      CHECK(prompts[i] != nullptr && prompts[i]->size() <= 512);
      if (!inner_.prefill_slot(slot_ids[i], *prompts[i], samplings[i], first_tokens[i], err)) {
        return false;
      }
    }
    return true;
  }

  bool decode_batch(const std::vector<int>& slot_ids, const std::vector<uint32_t>& input_tokens,
                    const std::vector<bf::SamplingParams>& samplings,
                    std::vector<uint32_t>& out_tokens, std::string& err) override {
    return inner_.decode_batch(slot_ids, input_tokens, samplings, out_tokens, err);
  }

  void release_slot(int slot_id) override { inner_.release_slot(slot_id); }
  bool recover(std::string& err) override { return inner_.recover(err); }

  std::atomic<bool> force_fallback{false};
  int short_batch_attempts() const { return short_batch_attempts_.load(); }
  int short_batch_successes() const { return short_batch_successes_.load(); }
  int max_short_batch_size() const { return max_short_batch_size_.load(); }
  int single_prefill_calls() const { return single_prefill_calls_.load(); }
  int allocated_slots_count() const { return inner_.allocated_slots_count(); }
  uint64_t violation_count() const { return inner_.violation_count(); }

 private:
  MockBatchedBackend inner_;
  std::atomic<int> short_batch_attempts_{0};
  std::atomic<int> short_batch_successes_{0};
  std::atomic<int> max_short_batch_size_{0};
  std::atomic<int> single_prefill_calls_{0};
};

void test_batched_short_prefill_and_fallback() {
  std::printf("[test] batched_short_prefill_and_fallback...\n");
  ShortBatchMockBackend backend(8);
  bf::SessionPoolOptions opts{};
  opts.max_active_slots = 8;
  bf::SessionPool pool(backend, opts);

  auto run_burst = [&](const std::vector<bf::BatchedPrefillRequest>& reqs) {
    const size_t n = reqs.size();
    std::vector<bf::SessionResult> results(n);
    std::vector<std::thread> threads;
    std::atomic<bool> gate_open{false};
    std::atomic<bool> in_exclusive{false};

    // Hold scheduler briefly inside run_exclusive so all caller threads queue together.
    std::thread holder([&]() {
      CHECK(pool.run_exclusive([&]() {
        in_exclusive.store(true, std::memory_order_release);
        while (!gate_open.load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      }));
    });
    while (!in_exclusive.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    for (size_t i = 0; i < n; ++i) {
      threads.emplace_back([&, i]() { results[i] = pool.run(reqs[i]); });
    }
    // Wait until all n requests are queued in the pool.
    for (int wait = 0; wait < 200 && pool.stats().queued_requests < n; ++wait) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(pool.stats().queued_requests == n);
    gate_open.store(true, std::memory_order_release);
    holder.join();
    for (auto& t : threads) t.join();
    return results;
  };

  // 1. 6-way short-prompt burst including immediate EOS and max_new_tokens==1.
  {
    std::vector<bf::BatchedPrefillRequest> reqs(6);
    for (size_t i = 0; i < 6; ++i) {
      reqs[i].prompt_tokens = {static_cast<uint32_t>(100 + i), static_cast<uint32_t>(200 + i),
                               static_cast<uint32_t>(300 + i)};
      reqs[i].max_new_tokens = 12;
      reqs[i].sampling.seed = 900 + i;
    }
    reqs[1].prompt_tokens = {kSentinelImmediateEos, 11, 12};
    reqs[2].max_new_tokens = 1;

    auto results = run_burst(reqs);
    for (size_t i = 0; i < 6; ++i) {
      CHECK(results[i].ok);
      CHECK(!results[i].cancelled);
      CHECK(results[i].generated_tokens == compute_serial_expected(reqs[i]));
    }
    CHECK(backend.short_batch_successes() == 1);
    CHECK(backend.max_short_batch_size() == 6);
    CHECK(backend.single_prefill_calls() == 0);
    CHECK(backend.allocated_slots_count() == 0);
    CHECK(backend.violation_count() == 0);
  }

  // 2. Clean fallback when prefill_short_batch returns true with empty first_tokens.
  {
    backend.force_fallback.store(true, std::memory_order_release);
    std::vector<bf::BatchedPrefillRequest> reqs(4);
    for (size_t i = 0; i < 4; ++i) {
      reqs[i].prompt_tokens = {static_cast<uint32_t>(500 + i), 77, 88};
      reqs[i].max_new_tokens = 8;
      reqs[i].sampling.seed = 1200 + i;
    }
    auto results = run_burst(reqs);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(results[i].ok);
      CHECK(results[i].generated_tokens == compute_serial_expected(reqs[i]));
    }
    CHECK(backend.short_batch_attempts() >= 2);
    CHECK(backend.short_batch_successes() == 1);
    CHECK(backend.single_prefill_calls() == 4);
    CHECK(backend.allocated_slots_count() == 0);
    CHECK(backend.violation_count() == 0);
    backend.force_fallback.store(false, std::memory_order_release);
  }

  // 3. Mid-length prompts (e.g. 200 tokens <= 512) ARE batched via prefill_short_batch.
  {
    std::vector<bf::BatchedPrefillRequest> reqs(4);
    for (size_t i = 0; i < 4; ++i) {
      reqs[i].prompt_tokens.assign(200, static_cast<uint32_t>(40 + i));
      reqs[i].max_new_tokens = 4;
      reqs[i].sampling.seed = 1400 + i;
    }
    const int before_succ = backend.short_batch_successes();
    auto results = run_burst(reqs);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(results[i].ok);
      CHECK(results[i].generated_tokens == compute_serial_expected(reqs[i]));
    }
    CHECK(backend.short_batch_successes() == before_succ + 1);
    CHECK(backend.allocated_slots_count() == 0);
    CHECK(backend.violation_count() == 0);
  }

  // 4. Long prompt (>512 tokens) at head of queue is NOT batched via prefill_short_batch.
  {
    std::vector<bf::BatchedPrefillRequest> reqs(2);
    reqs[0].prompt_tokens.assign(600, 42u);
    reqs[0].max_new_tokens = 4;
    reqs[0].sampling.seed = 1500;
    reqs[1].prompt_tokens = {10, 20, 30};
    reqs[1].max_new_tokens = 4;
    reqs[1].sampling.seed = 1501;
    const int before_succ = backend.short_batch_successes();
    auto results = run_burst(reqs);
    for (size_t i = 0; i < 2; ++i) {
      CHECK(results[i].ok);
      CHECK(results[i].generated_tokens == compute_serial_expected(reqs[i]));
    }
    CHECK(backend.short_batch_successes() == before_succ);
    CHECK(backend.allocated_slots_count() == 0);
    CHECK(backend.violation_count() == 0);
  }
}

}  // namespace

int main() {
  test_validation_and_edge_cases();
  test_immediate_eos_and_single_token();
  test_concurrent_batching_proof();
  test_stress_16_threads_64_requests_8_slots();
  test_mid_stream_cancellation();
  test_slow_client_does_not_stall_gpu();
  test_queued_cancellation_and_ticks();
  test_queue_backpressure_rejection();
  test_isolated_prefill_failure();
  test_decode_batch_fatal_failure_and_recovery();
  test_clean_shutdown_while_in_flight();
  test_run_exclusive_drains_and_resumes();
  test_max_ctx_reject_and_clamp();
  test_prefill_ticks_and_backend_exceptions();
  test_stop_waits_for_in_flight_callers();
  test_chunked_prefill_interleaving();
  test_single_slot_spec_burst_and_stats();
  test_single_slot_spec_seamless_transitions();
  test_single_slot_spec_eos_clamp_and_fallback();
  test_single_slot_spec_cancel_and_fatal_recovery();
  test_lowest_slot_id_preference_and_idle_burst();
  test_redteam_default_spec_fallback_failure_accounting_and_eos_release();
  test_ignore_eos_cached_prefix_and_multi_slot_spec();
  test_batch_spec_max_b2_and_ge3_fallback();
  test_dpool_span_state_chunk_boundaries();
  test_dsv41_exact_head_cache_and_rdma_settings();
  test_batched_short_prefill_and_fallback();

  std::printf("ALL SessionPool TESTS PASSED!\n");
  return 0;
}
