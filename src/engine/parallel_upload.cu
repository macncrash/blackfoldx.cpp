#include "blackfold/parallel_upload.hpp"

#include <cuda_runtime.h>

#include "blackfold/pcore_pin.hpp"
#include "blackfold/qwen4_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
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
constexpr int kMaxThreads = 32;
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

// Pass 1 of the NVFP4 path: max |w| over one host strip (CPU only).
struct AmaxChunk {
  const uint8_t* host = nullptr;   // BF16 values or E4M3 codes
  const uint8_t* scale = nullptr;  // MXFP8: UE8M0 per 32 elements of `host`
  size_t elems = 0;                // values in the strip (MXFP8: a multiple of 32)
  bool mxfp8 = false;
  float* out = nullptr;            // this chunk's result slot
};

// Pass 2 of the NVFP4 path: one row strip uploaded to the device stage and quantized.
struct Fp4Chunk {
  const uint8_t* host = nullptr;
  const uint8_t* host_scale = nullptr;  // MXFP8 only
  uint8_t* q = nullptr;
  uint8_t* scale = nullptr;
  float gs = 1.0f;
  int rows = 0;
  int k = 0;
  bool mxfp8 = false;
  size_t w_bytes = 0;  // weight bytes of the strip (stage offset 0)
  size_t s_off = 0;    // MXFP8 scale bytes start here in the stage (256-byte aligned)
  size_t s_bytes = 0;
};

enum class BatchKind { Copy, Quant, Amax, Fp4 };

struct Batch {
  BatchKind kind = BatchKind::Copy;
  const CopyChunk* copies = nullptr;
  const QuantChunk* quants = nullptr;
  const AmaxChunk* amaxes = nullptr;
  const Fp4Chunk* fp4s = nullptr;
  size_t n = 0;
};

// Exact host max |x| (NaN ignored), identical to the device amax kernels.
float host_amax_bf16(const uint16_t* p, size_t n) {
  uint32_t m = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t u = p[i] & 0x7fffu;
    if (u <= 0x7f80u && u > m) m = u;
  }
  const uint32_t bits = m << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

float host_bits_f(uint32_t bits) {
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// |E4M3| magnitude for codes 0..127 (0x7f, NaN -> 0).
const float* e4m3_mag_table() {
  static const std::vector<float> lut = [] {
    std::vector<float> t(128);
    for (uint32_t c = 0; c < 128; ++c) {
      const uint32_t e = (c >> 3) & 15u, m = c & 7u;
      if (c == 0x7fu) t[c] = 0.0f;
      else if (e == 0u) t[c] = static_cast<float>(m) * 0x1p-9f;
      else t[c] = host_bits_f(((e + 120u) << 23) | (m << 20));
    }
    return t;
  }();
  return lut.data();
}

float host_ue8m0(uint32_t u) {
  if (u == 255u) return 0.0f;
  if (u == 0u) return host_bits_f(0x00400000u);
  return host_bits_f(u << 23);
}

float host_amax_mxfp8(const uint8_t* w, const uint8_t* s, size_t elems) {
  const float* lut = e4m3_mag_table();
  float m = 0.0f;
  for (size_t b = 0; b < elems / 32; ++b) {
    float bm = 0.0f;
    const uint8_t* p = w + b * 32;
    for (int i = 0; i < 32; ++i) bm = std::max(bm, lut[p[i] & 0x7fu]);
    volatile float v = bm * host_ue8m0(s[b]);
    m = std::max(m, static_cast<float>(v));
  }
  return m;
}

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
  Batch batch;
  std::string error;
  size_t half = 0;
  int device_id = 0;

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
    batch = Batch{};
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
    size_t chunk = chunk_in == 0 ? (threads > 16 ? (8ull * 1024ull * 1024ull) : kDefaultChunkBytes) : chunk_in;
    if (chunk < 2) {
      err = "chunk_bytes must be 0 (default 16 MiB) or >= 2";
      return false;
    }
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaSuccess) {
      device_id = cur_dev;
    } else {
      device_id = 0;
    }
    cudaError_t ce = cudaSetDevice(device_id);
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
  std::string pump(Worker& w, const Batch& b) {
    int slot = 0;
    while (true) {
      const size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
      if (i >= b.n) break;
      if (b.kind == BatchKind::Amax) {  // CPU only
        const AmaxChunk& c = b.amaxes[i];
        *c.out = c.mxfp8 ? host_amax_mxfp8(c.host, c.scale, c.elems)
                         : host_amax_bf16(reinterpret_cast<const uint16_t*>(c.host), c.elems);
        continue;
      }
      if (w.in_flight[slot]) {
        cudaError_t ce = cudaEventSynchronize(w.ev[slot]);
        if (ce != cudaSuccess) return cuda_err("cudaEventSynchronize", ce);
        w.in_flight[slot] = false;
      }
      void* pin = w.pin[slot];
      void* dev = w.dev[slot];
      cudaError_t ce = cudaSuccess;
      if (b.kind == BatchKind::Copy) {
        const CopyChunk& c = b.copies[i];
        std::memcpy(pin, c.src, c.bytes);
        ce = cudaMemcpyAsync(c.dst, pin, c.bytes, cudaMemcpyHostToDevice, w.stream);
        if (ce != cudaSuccess) return cuda_err("cudaMemcpyAsync", ce);
      } else if (b.kind == BatchKind::Quant) {
        const QuantChunk& c = b.quants[i];
        std::memcpy(pin, c.host, c.bytes);
        ce = cudaMemcpyAsync(dev, pin, c.bytes, cudaMemcpyHostToDevice, w.stream);
        if (ce != cudaSuccess) return cuda_err("cudaMemcpyAsync", ce);
        const int rc = qwen4::launch_quantize_w8a16(static_cast<const uint16_t*>(dev), c.q, c.scale, c.rows, c.k,
                                                    w.stream);
        if (rc != 0) {
          return std::string("launch_quantize_w8a16: ") +
                 cudaGetErrorString(static_cast<cudaError_t>(rc));
        }
      } else {
        const Fp4Chunk& c = b.fp4s[i];
        auto* pb = static_cast<uint8_t*>(pin);
        auto* db = static_cast<uint8_t*>(dev);
        std::memcpy(pb, c.host, c.w_bytes);
        size_t total = c.w_bytes;
        if (c.mxfp8) {
          std::memcpy(pb + c.s_off, c.host_scale, c.s_bytes);
          total = c.s_off + c.s_bytes;
        }
        ce = cudaMemcpyAsync(dev, pin, total, cudaMemcpyHostToDevice, w.stream);
        if (ce != cudaSuccess) return cuda_err("cudaMemcpyAsync", ce);
        const int rc =
            c.mxfp8 ? qwen4::launch_quantize_nvfp4_mxfp8(db, db + c.s_off, c.q, c.scale, c.gs, c.rows, c.k, w.stream)
                    : qwen4::launch_quantize_nvfp4_bf16(reinterpret_cast<const uint16_t*>(db), c.q, c.scale, c.gs,
                                                        c.rows, c.k, w.stream);
        if (rc != 0) {
          return std::string("launch_quantize_nvfp4: ") + cudaGetErrorString(static_cast<cudaError_t>(rc));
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
    cudaSetDevice(device_id);
    Worker& self = workers[static_cast<size_t>(index)];
    uint64_t seen = 0;
    while (true) {
      Batch local_batch;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_work.wait(lk, [&] { return stop || epoch != seen; });
        if (epoch == seen) return;
        seen = epoch;
        local_batch = batch;
      }
      cudaGetLastError();
      std::string local;
      try {
        local = pump(self, local_batch);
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

  bool run_batch(const Batch& b, std::string& err) {
    if (workers.empty()) {
      err = "ParallelUploader::init was not called";
      return false;
    }
    if (b.n == 0) {
      err.clear();
      return true;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      error.clear();
      cursor.store(0, std::memory_order_relaxed);
      batch = b;
      remaining = static_cast<int>(workers.size());
      ++epoch;
    }
    cv_work.notify_all();
    {
      std::unique_lock<std::mutex> lk(mu);
      cv_done.wait(lk, [&] { return remaining == 0; });
      batch = Batch{};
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
  Batch b;
  b.kind = BatchKind::Copy;
  b.copies = chunks.data();
  b.n = chunks.size();
  return impl_->run_batch(b, err);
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
  Batch b;
  b.kind = BatchKind::Quant;
  b.quants = chunks.data();
  b.n = chunks.size();
  return impl_->run_batch(b, err);
}

bool ParallelUploader::upload_and_quantize_nvfp4_batch(const std::vector<Nvfp4QuantJob>& jobs, std::string& err) {
  if (!impl_) {
    err = "ParallelUploader is empty";
    return false;
  }
  std::lock_guard<std::mutex> batch(impl_->batch_mu);
  if (impl_->workers.empty() || impl_->half == 0) {
    err = "ParallelUploader::init was not called";
    return false;
  }
  constexpr size_t kAlign = 256;
  constexpr size_t kAmaxStripBytes = 4ull * 1024ull * 1024ull;  // CPU amax work unit
  const size_t half = impl_->half;

  // Validate and plan both passes.
  std::vector<AmaxChunk> amax_chunks;
  std::vector<size_t> amax_job;  // job index of each amax chunk
  std::vector<int> rows_per_strip(jobs.size(), 0);
  for (size_t ji = 0; ji < jobs.size(); ++ji) {
    const Nvfp4QuantJob& job = jobs[ji];
    const std::string tag = "Nvfp4QuantJob " + std::to_string(ji);
    if (job.n < 0 || job.k < 0) {
      err = tag + " has a negative dimension";
      return false;
    }
    if (job.n == 0 || job.k == 0) {
      if (job.out_global_scale) *job.out_global_scale = 1.0f;
      continue;
    }
    if (job.host_src == nullptr || job.dev_q == nullptr || job.dev_scale == nullptr ||
        job.out_global_scale == nullptr || (job.is_mxfp8 && job.host_scale == nullptr)) {
      err = tag + " is missing a pointer";
      return false;
    }
    if ((job.k % (job.is_mxfp8 ? 32 : 16)) != 0) {
      err = tag + ": k = " + std::to_string(job.k) + " is not a multiple of " + (job.is_mxfp8 ? "32" : "16");
      return false;
    }
    const size_t k = static_cast<size_t>(job.k);
    // Device stage per row: weights (+ MXFP8 scales after a 256-byte aligned split).
    const size_t w_row = job.is_mxfp8 ? k : k * sizeof(uint16_t);
    const size_t s_row = job.is_mxfp8 ? k / 32 : 0;
    const size_t need1 = job.is_mxfp8 ? w_row + kAlign + s_row : w_row;
    if (need1 > half) {
      err = tag + " row (" + std::to_string(need1) + " bytes) exceeds the device staging buffer (" +
            std::to_string(half) + ")";
      return false;
    }
    size_t fit = job.is_mxfp8 ? (half - kAlign) / (w_row + s_row) : half / w_row;
    if (fit > static_cast<size_t>(std::numeric_limits<int>::max())) fit = std::numeric_limits<int>::max();
    rows_per_strip[ji] = static_cast<int>(fit);

    // Pass-1 strips: whole rows, ~kAmaxStripBytes of weights each.
    const size_t arows = std::max<size_t>(1, kAmaxStripBytes / w_row);
    const auto* host = static_cast<const uint8_t*>(job.host_src);
    for (size_t row = 0; row < static_cast<size_t>(job.n);) {
      const size_t take = std::min(arows, static_cast<size_t>(job.n) - row);
      AmaxChunk c;
      c.host = host + row * w_row;
      c.scale = job.is_mxfp8 ? job.host_scale + row * s_row : nullptr;
      c.elems = take * k;
      c.mxfp8 = job.is_mxfp8;
      amax_chunks.push_back(c);
      amax_job.push_back(ji);
      row += take;
    }
  }

  // Pass 1: amax per strip on the CPU workers, reduced per job (max is order independent).
  std::vector<float> slots(amax_chunks.size(), 0.0f);
  for (size_t i = 0; i < amax_chunks.size(); ++i) amax_chunks[i].out = &slots[i];
  {
    Batch b;
    b.kind = BatchKind::Amax;
    b.amaxes = amax_chunks.data();
    b.n = amax_chunks.size();
    if (!impl_->run_batch(b, err)) return false;
  }
  std::vector<float> job_amax(jobs.size(), 0.0f);
  for (size_t i = 0; i < slots.size(); ++i) job_amax[amax_job[i]] = std::max(job_amax[amax_job[i]], slots[i]);
  std::vector<float> job_gs(jobs.size(), 1.0f);
  for (size_t ji = 0; ji < jobs.size(); ++ji) {
    const float amax = job_amax[ji];
    const float gs = amax > 0.0f && std::isfinite(amax) ? amax / (448.0f * 6.0f) : 1.0f;
    job_gs[ji] = gs > 0.0f ? gs : 1.0f;  // a subnormal-underflow amax must not give a zero scale
    if (jobs[ji].n > 0 && jobs[ji].k > 0) *jobs[ji].out_global_scale = job_gs[ji];
  }

  // Pass 2: upload + quantize row strips.
  std::vector<Fp4Chunk> chunks;
  for (size_t ji = 0; ji < jobs.size(); ++ji) {
    const Nvfp4QuantJob& job = jobs[ji];
    if (job.n == 0 || job.k == 0) continue;
    const size_t k = static_cast<size_t>(job.k);
    const size_t w_row = job.is_mxfp8 ? k : k * sizeof(uint16_t);
    const size_t s_row = job.is_mxfp8 ? k / 32 : 0;
    const auto* host = static_cast<const uint8_t*>(job.host_src);
    for (int row = 0; row < job.n;) {
      const int take = std::min(rows_per_strip[ji], job.n - row);
      Fp4Chunk c;
      c.host = host + static_cast<size_t>(row) * w_row;
      c.host_scale = job.is_mxfp8 ? job.host_scale + static_cast<size_t>(row) * s_row : nullptr;
      c.q = job.dev_q + static_cast<size_t>(row) * (k / 2);
      c.scale = job.dev_scale + static_cast<size_t>(row) * (k / 16);
      c.gs = job_gs[ji];
      c.rows = take;
      c.k = job.k;
      c.mxfp8 = job.is_mxfp8;
      c.w_bytes = static_cast<size_t>(take) * w_row;
      c.s_off = job.is_mxfp8 ? (c.w_bytes + kAlign - 1) / kAlign * kAlign : 0;
      c.s_bytes = static_cast<size_t>(take) * s_row;
      chunks.push_back(c);
      row += take;
    }
  }
  Batch b;
  b.kind = BatchKind::Fp4;
  b.fp4s = chunks.data();
  b.n = chunks.size();
  return impl_->run_batch(b, err);
}

}  // namespace bf
