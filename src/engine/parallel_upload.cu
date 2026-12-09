#include "blackfold/parallel_upload.hpp"

#include <cuda_runtime.h>

#include "blackfold/pcore_pin.hpp"
#include "blackfold/qwen4_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__) && (defined(__aarch64__) || defined(__arm64__))
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace bf {
namespace {

constexpr int kDefaultThreads = 8;
constexpr int kMaxThreads = 16;
constexpr size_t kDefaultChunkBytes = 16ull * 1024ull * 1024ull;

std::string cuda_err(const char* what, cudaError_t ce) {
  const char* msg = cudaGetErrorString(ce);
  return std::string(what) + ": " + (msg != nullptr ? msg : "unknown");
}

// Round-robin a worker onto one GB10 Cortex-X925 P-core (CPUs 5-9, 15-19).
// Falls back to the full P-core mask, then to no affinity off GB10.
void pin_current_thread_to_pcores(int worker_index) noexcept {
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm64__))
  const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
  if (ncpu == 20) {
    static const int kPcores[10] = {5, 6, 7, 8, 9, 15, 16, 17, 18, 19};
    const int cpu = kPcores[worker_index % 10];
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set) == 0) return;
  }
#else
  (void)worker_index;
#endif
  pin_to_gb10_pcores(false);
}

struct CopyChunk {
  const uint8_t* src = nullptr;
  uint8_t* dst = nullptr;
  size_t bytes = 0;
};

struct QuantChunk {
  const uint8_t* host = nullptr;
  int8_t* q = nullptr;
  float* scale = nullptr;
  int rows = 0;
  int k = 0;
  size_t bytes = 0;
};

enum class BatchKind { Copy, Quant };

}  // namespace

struct ParallelUploader::Impl {
  struct Worker {
    std::thread thread;
    cudaStream_t stream = nullptr;
    void* pin[2] = {nullptr, nullptr};
    void* dev[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool in_flight[2] = {false, false};
  };

  std::mutex batch_mu;
  std::mutex mu;
  std::condition_variable cv_work;
  std::condition_variable cv_done;
  std::vector<Worker> workers;
  std::atomic<size_t> cursor{0};
  int remaining = 0;
  uint64_t epoch = 0;
  bool stop = false;
  const CopyChunk* copies = nullptr;
  size_t ncopies = 0;
  const QuantChunk* quants = nullptr;
  size_t nquants = 0;
  std::string error;
  size_t half = 0;

  ~Impl() { shutdown_unlocked(); }

  void free_worker(Worker& w) noexcept {
    if (w.stream != nullptr) {
      cudaStreamSynchronize(w.stream);
    }
    for (int s = 0; s < 2; ++s) {
      if (w.ev[s] != nullptr) cudaEventDestroy(w.ev[s]);
      if (w.pin[s] != nullptr) cudaFreeHost(w.pin[s]);
      if (w.dev[s] != nullptr) cudaFree(w.dev[s]);
      w.ev[s] = nullptr;
      w.pin[s] = nullptr;
      w.dev[s] = nullptr;
      w.in_flight[s] = false;
    }
    if (w.stream != nullptr) cudaStreamDestroy(w.stream);
    w.stream = nullptr;
  }

  void shutdown_unlocked() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_work.notify_all();
    for (Worker& w : workers) {
      if (w.thread.joinable()) w.thread.join();
    }
    for (Worker& w : workers) free_worker(w);
    workers.clear();
    stop = false;
    epoch = 0;
    remaining = 0;
    cursor.store(0, std::memory_order_relaxed);
    copies = nullptr;
    quants = nullptr;
    ncopies = 0;
    nquants = 0;
    error.clear();
    half = 0;
  }

  void shutdown() {
    std::lock_guard<std::mutex> batch(batch_mu);
    shutdown_unlocked();
  }

  bool alloc_worker(Worker& w, std::string& err) {
    cudaError_t ce = cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
      err = cuda_err("cudaStreamCreateWithFlags", ce);
      return false;
    }
    for (int s = 0; s < 2; ++s) {
      ce = cudaEventCreateWithFlags(&w.ev[s], cudaEventDisableTiming);
      if (ce != cudaSuccess) {
        err = cuda_err("cudaEventCreateWithFlags", ce);
        return false;
      }
      ce = cudaHostAlloc(&w.pin[s], half, cudaHostAllocDefault);
      if (ce != cudaSuccess) {
        err = cuda_err("cudaHostAlloc", ce);
        return false;
      }
      ce = cudaMalloc(&w.dev[s], half);
      if (ce != cudaSuccess) {
        err = cuda_err("cudaMalloc", ce);
        return false;
      }
    }
    return true;
  }

  bool init_unlocked(int threads_in, size_t chunk_in, std::string& err) {
    int threads = threads_in <= 0 ? kDefaultThreads : threads_in;
    if (threads < 1) threads = 1;
    if (threads > kMaxThreads) threads = kMaxThreads;
    size_t chunk = chunk_in == 0 ? kDefaultChunkBytes : chunk_in;
    if (chunk < 2) {
      err = "chunk_bytes must be 0 (default 16 MiB) or >= 2";
      return false;
    }
    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) {
      err = cuda_err("cudaSetDevice", ce);
      return false;
    }
    half = chunk / 2;
    workers.resize(static_cast<size_t>(threads));
    for (int i = 0; i < threads; ++i) {
      if (!alloc_worker(workers[static_cast<size_t>(i)], err)) {
        for (Worker& w : workers) free_worker(w);
        workers.clear();
        half = 0;
        return false;
      }
    }
    try {
      for (int i = 0; i < threads; ++i) {
        workers[static_cast<size_t>(i)].thread = std::thread([this, i] { thread_main(i); });
      }
    } catch (const std::exception& ex) {
      shutdown_unlocked();
      err = ex.what();
      return false;
    }
    return true;
  }

  // Double-buffer: memcpy into pin[slot] overlaps the previous slot's DMA/kernel.
  std::string pump(Worker& w, const CopyChunk* copies_local, size_t ncopy, const QuantChunk* quants_local,
                   size_t nquant) {
    const bool quant = quants_local != nullptr;
    const size_t n = quant ? nquant : ncopy;
    int slot = 0;
    while (true) {
      const size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
      if (i >= n) break;
      if (w.in_flight[slot]) {
        cudaError_t ce = cudaEventSynchronize(w.ev[slot]);
        if (ce != cudaSuccess) return cuda_err("cudaEventSynchronize", ce);
        w.in_flight[slot] = false;
      }
      void* pin = w.pin[slot];
      void* dev = w.dev[slot];
      cudaError_t ce = cudaSuccess;
      if (!quant) {
        const CopyChunk& c = copies_local[i];
        std::memcpy(pin, c.src, c.bytes);
        ce = cudaMemcpyAsync(c.dst, pin, c.bytes, cudaMemcpyHostToDevice, w.stream);
        if (ce != cudaSuccess) return cuda_err("cudaMemcpyAsync", ce);
      } else {
        const QuantChunk& c = quants_local[i];
        std::memcpy(pin, c.host, c.bytes);
        ce = cudaMemcpyAsync(dev, pin, c.bytes, cudaMemcpyHostToDevice, w.stream);
        if (ce != cudaSuccess) return cuda_err("cudaMemcpyAsync", ce);
        const int rc = qwen4::launch_quantize_w8a16(static_cast<const uint16_t*>(dev), c.q, c.scale, c.rows, c.k,
                                                    w.stream);
        if (rc != 0) {
          return std::string("launch_quantize_w8a16: ") +
                 cudaGetErrorString(static_cast<cudaError_t>(rc));
        }
      }
      ce = cudaEventRecord(w.ev[slot], w.stream);
      if (ce != cudaSuccess) return cuda_err("cudaEventRecord", ce);
      w.in_flight[slot] = true;
      slot ^= 1;
    }
    return {};
  }

  void thread_main(int index) {
    pin_current_thread_to_pcores(index);
    cudaSetDevice(0);
    Worker& self = workers[static_cast<size_t>(index)];
    uint64_t seen = 0;
    while (true) {
      const CopyChunk* copies_local = nullptr;
      const QuantChunk* quants_local = nullptr;
      size_t ncopy = 0;
      size_t nquant = 0;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_work.wait(lk, [&] { return stop || epoch != seen; });
        if (epoch == seen) return;
        seen = epoch;
        copies_local = copies;
        quants_local = quants;
        ncopy = ncopies;
        nquant = nquants;
      }
      cudaGetLastError();
      std::string local;
      try {
        local = pump(self, copies_local, ncopy, quants_local, nquant);
        cudaError_t ce = cudaStreamSynchronize(self.stream);
        if (ce != cudaSuccess && local.empty()) local = cuda_err("cudaStreamSynchronize", ce);
        // Both slots are idle after the stream sync. The next batch may reuse them.
        self.in_flight[0] = false;
        self.in_flight[1] = false;
      } catch (const std::exception& ex) {
        local = ex.what();
      } catch (...) {
        local = "worker failed";
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        if (!local.empty() && error.empty()) error = std::move(local);
        if (--remaining == 0) cv_done.notify_one();
      }
    }
  }

  bool run_batch(BatchKind batch_kind, const CopyChunk* copy_ptr, size_t ncopy, const QuantChunk* quant_ptr,
                 size_t nquant, std::string& err) {
    if (workers.empty()) {
      err = "ParallelUploader::init was not called";
      return false;
    }
    const size_t n = batch_kind == BatchKind::Copy ? ncopy : nquant;
    if (n == 0) {
      err.clear();
      return true;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      error.clear();
      cursor.store(0, std::memory_order_relaxed);
      copies = copy_ptr;
      ncopies = ncopy;
      quants = quant_ptr;
      nquants = nquant;
      remaining = static_cast<int>(workers.size());
      ++epoch;
    }
    cv_work.notify_all();
    {
      std::unique_lock<std::mutex> lk(mu);
      cv_done.wait(lk, [&] { return remaining == 0; });
      copies = nullptr;
      quants = nullptr;
      ncopies = 0;
      nquants = 0;
      if (!error.empty()) {
        err = error;
        return false;
      }
    }
    for (Worker& w : workers) {
      cudaError_t ce = cudaStreamSynchronize(w.stream);
      if (ce != cudaSuccess) {
        err = cuda_err("cudaStreamSynchronize", ce);
        return false;
      }
    }
    err.clear();
    return true;
  }
};

ParallelUploader::ParallelUploader() : impl_(std::make_unique<Impl>()) {}

ParallelUploader::~ParallelUploader() { shutdown(); }

ParallelUploader::ParallelUploader(ParallelUploader&&) noexcept = default;

ParallelUploader& ParallelUploader::operator=(ParallelUploader&&) noexcept = default;

bool ParallelUploader::init(int num_threads, size_t chunk_bytes, std::string& err) {
  if (!impl_) {
    err = "ParallelUploader is empty";
    return false;
  }
  std::lock_guard<std::mutex> batch(impl_->batch_mu);
  impl_->shutdown_unlocked();
  if (!impl_->init_unlocked(num_threads, chunk_bytes, err)) return false;
  err.clear();
  return true;
}

void ParallelUploader::shutdown() {
  if (impl_) impl_->shutdown();
}

bool ParallelUploader::upload_batch(const std::vector<UploadJob>& jobs, std::string& err) {
  if (!impl_) {
    err = "ParallelUploader is empty";
    return false;
  }
  std::lock_guard<std::mutex> batch(impl_->batch_mu);
  if (impl_->workers.empty() || impl_->half == 0) {
    err = "ParallelUploader::init was not called";
    return false;
  }
  std::vector<CopyChunk> chunks;
  chunks.reserve(jobs.size());
  for (size_t ji = 0; ji < jobs.size(); ++ji) {
    const UploadJob& job = jobs[ji];
    if (job.bytes == 0) continue;
    if (job.host_src == nullptr || job.dev_dst == nullptr) {
      err = "UploadJob " + std::to_string(ji) + " has a null pointer";
      return false;
    }
    const auto* src = static_cast<const uint8_t*>(job.host_src);
    auto* dst = static_cast<uint8_t*>(job.dev_dst);
    size_t off = 0;
    while (off < job.bytes) {
      const size_t n = std::min(impl_->half, job.bytes - off);
      CopyChunk c;
      c.src = src + off;
      c.dst = dst + off;
      c.bytes = n;
      chunks.push_back(c);
      off += n;
    }
  }
  return impl_->run_batch(BatchKind::Copy, chunks.data(), chunks.size(), nullptr, 0, err);
}

bool ParallelUploader::upload_and_quantize_w8a16_batch(const std::vector<QuantJob>& jobs, std::string& err) {
  if (!impl_) {
    err = "ParallelUploader is empty";
    return false;
  }
  std::lock_guard<std::mutex> batch(impl_->batch_mu);
  if (impl_->workers.empty() || impl_->half == 0) {
    err = "ParallelUploader::init was not called";
    return false;
  }
  std::vector<QuantChunk> chunks;
  for (size_t ji = 0; ji < jobs.size(); ++ji) {
    const QuantJob& job = jobs[ji];
    if (job.n < 0 || job.k < 0) {
      err = "QuantJob " + std::to_string(ji) + " has a negative dimension";
      return false;
    }
    if (job.n == 0 || job.k == 0) continue;
    if (job.bf16_host_src == nullptr || job.dev_q == nullptr || job.dev_row_scale == nullptr) {
      err = "QuantJob " + std::to_string(ji) + " is missing a pointer";
      return false;
    }
    const size_t row_bytes = static_cast<size_t>(job.k) * sizeof(uint16_t);
    if (row_bytes == 0 || row_bytes > impl_->half) {
      err = "QuantJob " + std::to_string(ji) + " row (" + std::to_string(row_bytes) +
            " bytes) exceeds the device staging buffer (" + std::to_string(impl_->half) + ")";
      return false;
    }
    size_t rows_fit = impl_->half / row_bytes;
    if (rows_fit > static_cast<size_t>(std::numeric_limits<int>::max())) {
      rows_fit = static_cast<size_t>(std::numeric_limits<int>::max());
    }
    const int rows_per = static_cast<int>(rows_fit);
    const auto* host = static_cast<const uint8_t*>(job.bf16_host_src);
    for (int row = 0; row < job.n;) {
      const int take = std::min(rows_per, job.n - row);
      QuantChunk c;
      c.host = host + static_cast<size_t>(row) * row_bytes;
      c.q = job.dev_q + static_cast<size_t>(row) * static_cast<size_t>(job.k);
      c.scale = job.dev_row_scale + row;
      c.rows = take;
      c.k = job.k;
      c.bytes = static_cast<size_t>(take) * row_bytes;
      chunks.push_back(c);
      row += take;
    }
  }
  return impl_->run_batch(BatchKind::Quant, nullptr, 0, chunks.data(), chunks.size(), err);
}

}  // namespace bf
