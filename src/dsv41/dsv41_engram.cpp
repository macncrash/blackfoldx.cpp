#include "blackfold/dsv41_engram.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace bf::dsv41 {
namespace {

constexpr int kMaxEngramLayers = 2;
constexpr int kMaxNgram = 4;
constexpr int kMaxCols = 24;
constexpr size_t kAlign4K = 4096;
constexpr size_t kMaxCoalesceBytes = 16384;
constexpr uint32_t kUringDepth = 512;

uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) {
  return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % m);
}

uint64_t pow_mod(uint64_t base, uint64_t e, uint64_t m) {
  uint64_t r = 1;
  uint64_t b = base % m;
  while (e > 0) {
    if (e & 1u) r = mul_mod(r, b, m);
    b = mul_mod(b, b, m);
    e >>= 1;
  }
  return r;
}

bool is_prime(uint64_t n) {
  if (n < 2) return false;
  static constexpr uint64_t kBases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  for (uint64_t p : kBases) {
    if ((n % p) == 0) return n == p;
  }
  uint64_t d = n - 1;
  uint32_t r = 0;
  while ((d & 1u) == 0) {
    d >>= 1;
    ++r;
  }
  for (uint64_t a : kBases) {
    uint64_t x = pow_mod(a, d, n);
    if (x == 1 || x == n - 1) continue;
    bool comp = true;
    for (uint32_t i = 0; i + 1 < r; ++i) {
      x = mul_mod(x, x, n);
      if (x == n - 1) {
        comp = false;
        break;
      }
    }
    if (comp) return false;
  }
  return true;
}

float pow2_i32(int32_t e) {
  if (e >= 128) return std::numeric_limits<float>::infinity();
  if (e >= -126) {
    uint32_t u = static_cast<uint32_t>(e + 127) << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
  }
  if (e >= -149) {
    uint32_t u = 1u << static_cast<uint32_t>(e + 149);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
  }
  return 0.0f;
}

inline float ue8m0_fast(uint8_t s) {
  uint32_t u;
  if (s == 0xFFu) return std::numeric_limits<float>::infinity();
  if (s == 0u) {
    u = 0x00400000u;  // 2^-127
  } else {
    u = static_cast<uint32_t>(s) << 23;
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

float decode_e4m3(uint8_t b) {
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  if (exp == 15 && man == 7) return std::numeric_limits<float>::quiet_NaN();
  const float mag =
      (exp == 0) ? (static_cast<float>(man) * (1.0f / 512.0f))
                 : ((1.0f + static_cast<float>(man) * 0.125f) * pow2_i32(static_cast<int32_t>(exp) - 7));
  return sign * mag;
}

inline uint16_t f32_to_bf16_rn(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  uint32_t round = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + round) >> 16);
}

const std::array<float, 256>& e4m3_lut() {
  static const std::array<float, 256> lut = []() {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = decode_e4m3(static_cast<uint8_t>(i));
    return t;
  }();
  return lut;
}

void decode_fp8_row(const uint8_t* w, const uint8_t* s, uint16_t* out, size_t row_w) {
  const auto& lut = e4m3_lut();
  for (size_t i = 0; i < row_w; i += 32) {
    const float sc = ue8m0_fast(s[i >> 5]);
    const size_t end = std::min(row_w, i + 32);
    for (size_t j = i; j < end; ++j) {
      out[j] = f32_to_bf16_rn(lut[w[j]] * sc);
    }
  }
}

bool pread_all(int fd, void* dst, size_t len, uint64_t off) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < len) {
    ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

bool pread_direct(int fd, uint8_t* bounce, void* dst, size_t len, uint64_t off) {
  const uint64_t base = off & ~(kAlign4K - 1);
  const uint64_t end = (off + len + kAlign4K - 1) & ~(kAlign4K - 1);
  const size_t span = static_cast<size_t>(end - base);
  size_t done = 0;
  while (done < span) {
    ssize_t n = ::pread(fd, bounce + done, span - done, static_cast<off_t>(base + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) break;  // EOF on final partial 4K block
    done += static_cast<size_t>(n);
  }
  if (done < static_cast<size_t>(off - base) + len) return false;
  std::memcpy(dst, bounce + (off - base), len);
  return true;
}

uint64_t detect_mem_available_bytes() {
#if defined(__linux__)
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      uint64_t kb = 0;
      if (std::sscanf(line.c_str() + 13, "%llu", reinterpret_cast<unsigned long long*>(&kb)) == 1) {
        return kb * 1024ull;
      }
    }
  }
#endif
  return 0;
}

// Parse JSON integer array from file or substring
bool parse_int_list(std::string_view s, size_t& i, std::vector<int64_t>& out) {
  out.clear();
  auto ws = [&]() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  };
  ws();
  if (i >= s.size() || s[i] != '[') return false;
  ++i;
  ws();
  if (i < s.size() && s[i] == ']') {
    ++i;
    return true;
  }
  while (true) {
    ws();
    bool neg = false;
    if (i < s.size() && s[i] == '-') {
      neg = true;
      ++i;
    }
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    uint64_t acc = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
      acc = acc * 10 + static_cast<uint64_t>(s[i++] - '0');
    }
    out.push_back(neg ? -static_cast<int64_t>(acc) : static_cast<int64_t>(acc));
    ws();
    if (i < s.size() && s[i] == ',') {
      ++i;
      continue;
    }
    if (i < s.size() && s[i] == ']') {
      ++i;
      return true;
    }
    return false;
  }
}

struct TableDesc {
  int fd_w = -1;
  int fd_s = -1;
  int fd_wd = -1;
  int fd_sd = -1;
  uint64_t base_w = 0;
  uint64_t base_s = 0;
  size_t row_w = 0;
  size_t row_s = 0;
  uint64_t rows = 0;

  // Per-rank contiguous scale slice cached in RAM (eliminates 100% of scale NVMe reads).
  uint64_t scale_row_lo = 0;
  uint64_t scale_row_hi = 0;
  std::vector<uint8_t> scale_ram;

  // Fixed-size direct-mapped RAM cache for hot weight rows (256 B/row).
  uint64_t cache_mask = 0;
  uint32_t cache_shift = 0;
  std::vector<uint64_t> cache_tags;  // stored as (row_id + 1); 0 == empty
  std::vector<uint8_t> cache_w;
};

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
struct RawUring {
  int fd = -1;
  void* sq_ptr = MAP_FAILED;
  size_t sq_sz = 0;
  void* cq_ptr = MAP_FAILED;
  size_t cq_sz = 0;
  io_uring_sqe* sqes = nullptr;
  size_t sqes_sz = 0;

  uint32_t* sq_head = nullptr;
  uint32_t* sq_tail = nullptr;
  uint32_t* sq_ring_mask = nullptr;
  uint32_t* sq_array = nullptr;

  uint32_t* cq_head = nullptr;
  uint32_t* cq_tail = nullptr;
  uint32_t* cq_ring_mask = nullptr;
  io_uring_cqe* cqes = nullptr;

  uint8_t* bounce_pool = nullptr;  // kUringDepth * kMaxCoalesceBytes, 4K-aligned

  bool init(uint32_t depth) {
    shutdown();
    io_uring_params p{};
    int rfd = static_cast<int>(::syscall(__NR_io_uring_setup, depth, &p));
    if (rfd < 0) return false;
    fd = rfd;

    sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
      sq_sz = std::max(sq_sz, cq_sz);
      cq_sz = sq_sz;
    }
    sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                    IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
      shutdown();
      return false;
    }
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
      cq_ptr = sq_ptr;
    } else {
      cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                      IORING_OFF_CQ_RING);
      if (cq_ptr == MAP_FAILED) {
        shutdown();
        return false;
      }
    }
    sqes_sz = p.sq_entries * sizeof(io_uring_sqe);
    sqes = static_cast<io_uring_sqe*>(
        ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
               IORING_OFF_SQES));
    if (sqes == MAP_FAILED) {
      sqes = nullptr;
      shutdown();
      return false;
    }

    auto* sqb = static_cast<uint8_t*>(sq_ptr);
    auto* cqb = static_cast<uint8_t*>(cq_ptr);
    sq_head = reinterpret_cast<uint32_t*>(sqb + p.sq_off.head);
    sq_tail = reinterpret_cast<uint32_t*>(sqb + p.sq_off.tail);
    sq_ring_mask = reinterpret_cast<uint32_t*>(sqb + p.sq_off.ring_mask);
    sq_array = reinterpret_cast<uint32_t*>(sqb + p.sq_off.array);

    cq_head = reinterpret_cast<uint32_t*>(cqb + p.cq_off.head);
    cq_tail = reinterpret_cast<uint32_t*>(cqb + p.cq_off.tail);
    cq_ring_mask = reinterpret_cast<uint32_t*>(cqb + p.cq_off.ring_mask);
    cqes = reinterpret_cast<io_uring_cqe*>(cqb + p.cq_off.cqes);

    void* bp = nullptr;
    if (::posix_memalign(&bp, kAlign4K, static_cast<size_t>(depth) * kMaxCoalesceBytes) != 0 ||
        !bp) {
      shutdown();
      return false;
    }
    bounce_pool = static_cast<uint8_t*>(bp);
    return true;
  }

  void shutdown() {
    if (bounce_pool) {
      std::free(bounce_pool);
      bounce_pool = nullptr;
    }
    if (sqes) {
      ::munmap(sqes, sqes_sz);
      sqes = nullptr;
    }
    if (cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) {
      ::munmap(cq_ptr, cq_sz);
    }
    cq_ptr = MAP_FAILED;
    if (sq_ptr != MAP_FAILED) {
      ::munmap(sq_ptr, sq_sz);
      sq_ptr = MAP_FAILED;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }

  bool ready() const { return fd >= 0 && bounce_pool != nullptr; }
};
#endif

}  // namespace

struct Dsv41Engram::Impl {
  Dsv41Config cfg;
  Dsv41Split split;
  bool ready = false;

  int n_layers = 0;
  int cols_total = 0;
  int col_lo = 0;
  int col_count = 0;

  int64_t primes[kMaxEngramLayers][kMaxCols]{};
  int64_t offsets[kMaxEngramLayers][kMaxCols]{};
  int64_t mult[kMaxEngramLayers][kMaxNgram]{};
  std::vector<int32_t> token_map;
  int64_t pad_id = 0;

  std::vector<int> open_fds;
  std::unordered_map<int, TableDesc> tables;

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
  RawUring uring;
  RawUring uring2;
#endif

  // Persistent worker pool (for pread fallback + parallel FP8->BF16 decoding)
  std::vector<std::thread> workers;
  std::mutex mu;
  std::condition_variable cv_work;
  std::condition_variable cv_done;
  uint64_t gen = 0;
  bool stop = false;
  size_t active_workers = 0;

  struct ReadSpan {
    uint64_t page_off = 0;
    uint32_t page_len = 0;
    uint32_t first_u = 0;
    uint32_t count_u = 0;
    uint32_t need_end = 0;
  };

  struct UniqueMiss {
    uint64_t id = 0;
    uint64_t off_w = 0;
    uint32_t first_occ = 0;
    uint32_t occ_count = 0;
  };

  struct Job {
    enum Kind { kReadFallback = 0, kDecode = 1, kPrepSeq = 2 } kind = kReadFallback;
    TableDesc* tab = nullptr;
    const ReadSpan* spans = nullptr;
    const UniqueMiss* umiss = nullptr;
    const uint32_t* occ_idx = nullptr;
    size_t count = 0;
    uint8_t* out_w = nullptr;
    uint8_t* out_s = nullptr;
    uint16_t* out_bf16 = nullptr;
    const int64_t* req_ids = nullptr;
    int64_t* req_ids_out = nullptr;
    const int32_t* seq_ids = nullptr;
    size_t seq_len = 0;
    size_t seq_start = 0;
    int lslot = 0;
    std::atomic<size_t> next{0};
    std::atomic<size_t> finished{0};
    std::atomic<bool> failed{false};
  };
  Job* cur_job = nullptr;

  std::vector<int64_t> req_ids;
  uint64_t nfs_reads_since_evict = 0;
  std::vector<uint8_t> raw_w;
  std::vector<uint8_t> raw_s;

  // Scratch vectors reused across calls (zero per-call heap churn)
  struct MissEntry {
    uint64_t id;
    uint32_t idx;
  };
  std::vector<MissEntry> misses;
  std::vector<UniqueMiss> umisses;
  std::vector<uint32_t> occ_idx;
  std::vector<ReadSpan> spans;

  inline const uint8_t* lookup_scale_ram(const TableDesc& tab, uint64_t id) const {
    if (!tab.scale_ram.empty() && id >= tab.scale_row_lo && id < tab.scale_row_hi) {
      return tab.scale_ram.data() + (id - tab.scale_row_lo) * tab.row_s;
    }
    return nullptr;
  }

  inline size_t cache_slot(const TableDesc& tab, uint64_t id) const {
    return static_cast<size_t>((id * 0x9E3779B97F4A7C15ull) >> tab.cache_shift) & tab.cache_mask;
  }

  void worker_run_job(Job* j) {
    if (j->kind == Job::kPrepSeq) {
      const int lslot = j->lslot;
      const int ng = cfg.engram_ngram;
      const int nh = cfg.engram_heads;
      const int clo = col_lo;
      const int ccnt = col_count;
      const size_t tmap_sz = token_map.size();
      const int32_t* tmap = token_map.data();
      const int32_t* sids = j->seq_ids;
      const size_t slen = j->seq_len;
      const size_t sstart = j->seq_start;
      int64_t* out_ids = j->req_ids_out;
      constexpr size_t kChunk = 256;
      while (true) {
        const size_t r0 = j->next.fetch_add(kChunk, std::memory_order_relaxed);
        if (r0 >= j->count) return;
        const size_t r1 = std::min(j->count, r0 + kChunk);
        for (size_t r = r0; r < r1; ++r) {
          const size_t pos = sstart + r;
          int64_t toks[kMaxNgram]{};
          bool blocked = false;
          for (int shift = 0; shift < ng; ++shift) {
            const int32_t raw_id = (pos >= static_cast<size_t>(shift))
                                       ? sids[pos - shift]
                                       : (slen > 0 ? sids[0] : -1);
            const int64_t comp =
                (raw_id < 0 || raw_id == cfg.image_token_id ||
                 static_cast<size_t>(raw_id) >= tmap_sz)
                    ? -1
                    : tmap[raw_id];
            blocked = blocked || (pos < static_cast<size_t>(shift)) || (comp < 0);
            toks[shift] = blocked ? pad_id : comp;
          }
          uint64_t rolling =
              static_cast<uint64_t>(toks[0]) * static_cast<uint64_t>(mult[lslot][0]);
          for (int i = 1; i < ng; ++i) {
            rolling ^= static_cast<uint64_t>(toks[i]) * static_cast<uint64_t>(mult[lslot][i]);
            for (int h = 0; h < nh; ++h) {
              const int c = (i - 1) * nh + h;
              if (c < clo || c >= clo + ccnt) continue;
              const int64_t sroll = static_cast<int64_t>(rolling);
              const int64_t p = primes[lslot][c];
              int64_t mod = sroll % p;
              if (mod < 0) mod += p;
              out_ids[r * ccnt + (c - clo)] = mod + offsets[lslot][c];
            }
          }
        }
        if (j->finished.fetch_add(r1 - r0, std::memory_order_acq_rel) + (r1 - r0) >= j->count) {
          std::lock_guard<std::mutex> lk(mu);
          cv_done.notify_all();
        }
      }
    }
    if (j->kind == Job::kDecode) {
      const size_t row_w = j->tab->row_w;
      const size_t row_s = j->tab->row_s;
      const bool has_sram = !j->tab->scale_ram.empty();
      constexpr size_t kChunk = 64;
      while (true) {
        const size_t i0 = j->next.fetch_add(kChunk, std::memory_order_relaxed);
        if (i0 >= j->count) return;
        const size_t i1 = std::min(j->count, i0 + kChunk);
        for (size_t i = i0; i < i1; ++i) {
          const uint8_t* sptr =
              has_sram ? lookup_scale_ram(*j->tab, static_cast<uint64_t>(j->req_ids[i])) : nullptr;
          if (!sptr) sptr = j->out_s + i * row_s;
          decode_fp8_row(j->out_w + i * row_w, sptr, j->out_bf16 + i * row_w, row_w);
        }
        if (j->finished.fetch_add(i1 - i0, std::memory_order_acq_rel) + (i1 - i0) >= j->count) {
          std::lock_guard<std::mutex> lk(mu);
          cv_done.notify_all();
        }
      }
    }

    // Fallback multi-threaded pread for coalesced spans (weights + optional uncached scales)
    alignas(4096) uint8_t bounce[kMaxCoalesceBytes + kAlign4K];
    alignas(4096) uint8_t sbounce[3 * kAlign4K];
    const auto& tab = *j->tab;
    const bool need_scale = tab.scale_ram.empty();
    while (true) {
      const size_t si = j->next.fetch_add(1, std::memory_order_relaxed);
      if (si >= j->count) return;
      const ReadSpan& sp = j->spans[si];
      bool ok = false;
      if (tab.fd_wd >= 0) {
        size_t done = 0;
        while (done < sp.page_len) {
          ssize_t n = ::pread(tab.fd_wd, bounce + done, sp.page_len - done,
                              static_cast<off_t>(sp.page_off + done));
          if (n < 0) {
            if (errno == EINTR) continue;
            break;
          }
          if (n == 0) break;
          done += static_cast<size_t>(n);
        }
        ok = (done >= sp.need_end);
      } else {
        ok = pread_all(tab.fd_w, bounce, sp.need_end, sp.page_off);
      }
      if (!ok) {
        j->failed.store(true, std::memory_order_relaxed);
      } else {
        for (uint32_t k = 0; k < sp.count_u; ++k) {
          const UniqueMiss& um = j->umiss[sp.first_u + k];
          const uint8_t* src_w = bounce + (um.off_w - sp.page_off);
          uint8_t s_tmp[64];
          if (need_scale) {
            const uint64_t off_s = tab.base_s + um.id * tab.row_s;
            bool oks = (tab.fd_sd >= 0) ? pread_direct(tab.fd_sd, sbounce, s_tmp, tab.row_s, off_s)
                                        : pread_all(tab.fd_s, s_tmp, tab.row_s, off_s);
            if (!oks) {
              j->failed.store(true, std::memory_order_relaxed);
              continue;
            }
          }
          for (uint32_t o = 0; o < um.occ_count; ++o) {
            const uint32_t idx = j->occ_idx[um.first_occ + o];
            std::memcpy(j->out_w + static_cast<size_t>(idx) * tab.row_w, src_w, tab.row_w);
            if (need_scale) {
              std::memcpy(j->out_s + static_cast<size_t>(idx) * tab.row_s, s_tmp, tab.row_s);
            }
          }
        }
      }
      if (j->finished.fetch_add(1, std::memory_order_acq_rel) + 1 >= j->count) {
        std::lock_guard<std::mutex> lk(mu);
        cv_done.notify_all();
      }
    }
  }

  void run_pool_job(Job& job) {
    {
      std::lock_guard<std::mutex> lk(mu);
      cur_job = &job;
      ++gen;
      cv_work.notify_all();
    }
    worker_run_job(&job);
    {
      std::unique_lock<std::mutex> lk(mu);
      cv_done.wait(lk, [&]() {
        return job.finished.load(std::memory_order_acquire) >= job.count && active_workers == 0;
      });
      cur_job = nullptr;
    }
  }

  void worker_loop() {
    uint64_t seen = 0;
    while (true) {
      Job* j = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_work.wait(lk, [&]() { return stop || gen != seen; });
        if (stop) return;
        seen = gen;
        j = cur_job;
        if (j) ++active_workers;
      }
      if (j) {
        worker_run_job(j);
        std::lock_guard<std::mutex> lk(mu);
        --active_workers;
        cv_done.notify_all();
      }
    }
  }

  void shutdown() {
    if (!workers.empty()) {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
        cv_work.notify_all();
      }
      for (auto& th : workers) {
        if (th.joinable()) th.join();
      }
      workers.clear();
    }
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    uring2.shutdown();
    uring.shutdown();
#endif
    for (int fd : open_fds) {
      if (fd >= 0) ::close(fd);
    }
    open_fds.clear();
    tables.clear();
    ready = false;
  }

  bool load_engram_json(const std::string& path, std::string& err) {
    std::ifstream f(path);
    if (!f) {
      err = "cannot open " + path;
      return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();

    size_t pos = text.find("\"multipliers\"");
    if (pos == std::string::npos) {
      err = "missing multipliers in " + path;
      return false;
    }
    pos = text.find('[', pos);
    if (pos == std::string::npos) {
      err = "bad multipliers array in " + path;
      return false;
    }
    ++pos;
    for (int l = 0; l < n_layers; ++l) {
      std::vector<int64_t> row;
      if (!parse_int_list(text, pos, row) || static_cast<int>(row.size()) < cfg.engram_ngram) {
        err = "failed parsing engram multipliers row " + std::to_string(l);
        return false;
      }
      for (int j = 0; j < cfg.engram_ngram; ++j) mult[l][j] = row[j];
      while (pos < text.size() && (text[pos] == ' ' || text[pos] == ',' || text[pos] == '\n' ||
                                   text[pos] == '\r' || text[pos] == '\t'))
        ++pos;
    }
    return true;
  }

  bool load_token_map(const std::string& path, std::string& err) {
    std::ifstream f(path);
    if (!f) {
      err = "cannot open token map " + path;
      return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    size_t pos = text.find('[');
    if (pos == std::string::npos) {
      err = "token map is not a JSON array: " + path;
      return false;
    }
    std::vector<int64_t> raw;
    if (!parse_int_list(text, pos, raw) || raw.empty()) {
      err = "failed parsing token map: " + path;
      return false;
    }
    token_map.resize(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) token_map[i] = static_cast<int32_t>(raw[i]);
    if (cfg.engram_pad >= token_map.size()) {
      err = "engram_pad out of range for token map";
      return false;
    }
    pad_id = token_map[cfg.engram_pad];
    return true;
  }

  bool open_tables(const std::string& dir, std::string& err) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) {
      err = "cannot open engram_dir: " + dir;
      return false;
    }
    while (dirent* ent = ::readdir(d)) {
      std::string name(ent->d_name);
      if (name.size() < 12 || name.compare(name.size() - 12, 12, ".safetensors") != 0) continue;
      if (name[0] == '.') continue;
      const std::string path = dir + "/" + name;
      int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) continue;
      uint64_t hlen = 0;
      if (!pread_all(fd, &hlen, 8, 0) || hlen == 0 || hlen > (64ull << 20)) {
        ::close(fd);
        continue;
      }
      std::string hdr(static_cast<size_t>(hlen), '\0');
      if (!pread_all(fd, hdr.data(), static_cast<size_t>(hlen), 8)) {
        ::close(fd);
        continue;
      }
      bool used = false;
      int dfd = -1;
      for (int layer_id : cfg.engram_layers) {
        for (int which = 0; which < 2; ++which) {
          const std::string needle = "layers." + std::to_string(layer_id) + ".engram.embed." +
                                     (which == 0 ? "weight" : "scale");
          size_t kpos = hdr.find(needle);
          if (kpos == std::string::npos) continue;
          size_t obj = hdr.find('{', kpos);
          if (obj == std::string::npos) continue;
          size_t sh_pos = hdr.find("\"shape\"", obj);
          size_t of_pos = hdr.find("\"data_offsets\"", obj);
          if (sh_pos == std::string::npos || of_pos == std::string::npos) continue;
          size_t sp = hdr.find('[', sh_pos);
          size_t op = hdr.find('[', of_pos);
          std::vector<int64_t> sh, offs;
          if (!parse_int_list(hdr, sp, sh) || sh.size() != 2 ||
              !parse_int_list(hdr, op, offs) || offs.size() != 2)
            continue;
          if (!used) {
            used = true;
            open_fds.push_back(fd);
#ifdef O_DIRECT
            if (path.rfind("/mnt/", 0) != 0) {
              dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
              if (dfd >= 0) open_fds.push_back(dfd);
            }
#endif
          }
          auto& td = tables[layer_id];
          td.rows = static_cast<uint64_t>(sh[0]);
          if (which == 0) {
            td.fd_w = fd;
            td.fd_wd = dfd;
            td.base_w = 8 + hlen + static_cast<uint64_t>(offs[0]);
            td.row_w = static_cast<size_t>(sh[1]);
          } else {
            td.fd_s = fd;
            td.fd_sd = dfd;
            td.base_s = 8 + hlen + static_cast<uint64_t>(offs[0]);
            td.row_s = static_cast<size_t>(sh[1]);
          }
        }
      }
      if (!used) ::close(fd);
    }
    ::closedir(d);

    for (int lid : cfg.engram_layers) {
      auto it = tables.find(lid);
      if (it == tables.end() || it->second.fd_w < 0 || it->second.fd_s < 0) {
        err = "missing Engram weight/scale safetensors for layer " + std::to_string(lid);
        return false;
      }
    }
    return true;
  }

  void init_ram_caches() {
    const uint64_t avail = detect_mem_available_bytes();
    const char* env_sc = std::getenv("BLACKFOLD_ENGRAM_CACHE_SCALES");
    const bool want_scales = (!env_sc || env_sc[0] != '0');
    uint64_t total_scale_bytes = 0;
    for (int l = 0; l < n_layers; ++l) {
      const int lid = cfg.engram_layers[l];
      const auto& td = tables.at(lid);
      const uint64_t rlo = static_cast<uint64_t>(offsets[l][col_lo]);
      const uint64_t rhi = static_cast<uint64_t>(offsets[l][col_lo + col_count - 1] +
                                                 primes[l][col_lo + col_count - 1]);
      if (rhi <= td.rows && rhi > rlo) total_scale_bytes += (rhi - rlo) * td.row_s;
    }

    uint64_t budget_left = (avail > (8ull << 30)) ? (avail - (8ull << 30)) : 0;
    if (want_scales && total_scale_bytes > 0 &&
        (avail == 0 || total_scale_bytes <= budget_left)) {
      bool all_ok = true;
      for (int l = 0; l < n_layers; ++l) {
        const int lid = cfg.engram_layers[l];
        auto& td = tables.at(lid);
        const uint64_t rlo = static_cast<uint64_t>(offsets[l][col_lo]);
        const uint64_t rhi = static_cast<uint64_t>(offsets[l][col_lo + col_count - 1] +
                                                   primes[l][col_lo + col_count - 1]);
        if (rhi > td.rows || rhi <= rlo) continue;
        const size_t nbytes = static_cast<size_t>(rhi - rlo) * td.row_s;
        td.scale_ram.resize(nbytes);
        constexpr size_t kChunk = 16ull << 20;
        size_t off = 0;
        while (off < nbytes) {
          const size_t take = std::min(kChunk, nbytes - off);
          if (!pread_all(td.fd_s, td.scale_ram.data() + off, take,
                         td.base_s + rlo * td.row_s + off)) {
            td.scale_ram.clear();
            td.scale_ram.shrink_to_fit();
            all_ok = false;
            break;
          }
          off += take;
        }
        if (all_ok) {
          td.scale_row_lo = rlo;
          td.scale_row_hi = rhi;
#if defined(__linux__)
          ::posix_fadvise(td.fd_s, static_cast<off_t>(td.base_s + rlo * td.row_s),
                          static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
#endif
        }
      }
      if (all_ok) {
        if (budget_left >= total_scale_bytes) budget_left -= total_scale_bytes;
        std::fprintf(stderr, "blackfold-engram: cached %.1f MiB rank scale slice in RAM\n",
                     double(total_scale_bytes) / (1024.0 * 1024.0));
      }
    }

    // Direct-mapped weight row cache (default 2176 MiB per layer so 2^23 slots = 2048 MiB weights
    // + 64 MiB tags fits cleanly without rounding down to 2^22 = 1024 MiB, auto-capped by avail - 8 GiB)
    size_t per_layer_mb = 2176;
    if (const char* env_mb = std::getenv("BLACKFOLD_ENGRAM_CACHE_MB")) {
      long v = std::strtol(env_mb, nullptr, 10);
      if (v >= 0 && v <= 8192) per_layer_mb = static_cast<size_t>(v);
    }
    if (per_layer_mb > 0 && n_layers > 0) {
      size_t total_w_mb = per_layer_mb * static_cast<size_t>(n_layers);
      if (avail > 0 && (total_w_mb << 20) > budget_left) {
        per_layer_mb = static_cast<size_t>((budget_left >> 20) / static_cast<size_t>(n_layers));
      }
      for (int l = 0; l < n_layers; ++l) {
        auto& td = tables.at(cfg.engram_layers[l]);
        if (td.row_w == 0 || per_layer_mb < 16) continue;
        const size_t max_slots = (per_layer_mb << 20) / (td.row_w + sizeof(uint64_t));
        uint32_t bits = 10;
        while ((size_t(1) << (bits + 1)) <= max_slots && bits < 24) ++bits;
        const size_t nslots = size_t(1) << bits;
        td.cache_mask = nslots - 1;
        td.cache_shift = 64u - bits;
        td.cache_tags.assign(nslots, 0ull);
        td.cache_w.resize(nslots * td.row_w);
      }
      if (per_layer_mb >= 16) {
        std::fprintf(stderr,
                     "blackfold-engram: direct-mapped weight cache %.1f MiB/layer (%zu slots)\n",
                     double(tables.at(cfg.engram_layers[0]).cache_w.size()) / (1024.0 * 1024.0),
                     tables.at(cfg.engram_layers[0]).cache_tags.size());
      }
    }
  }

  bool init(const Dsv41Config& c, const Dsv41Split& s, const std::string& kit_dir,
            const std::string& engram_dir, const std::string& token_map_path, std::string& err) {
    shutdown();
    cfg = c;
    split = s;
    n_layers = static_cast<int>(cfg.engram_layers.size());
    if (n_layers == 0) return true;
    cols_total = (cfg.engram_ngram - 1) * cfg.engram_heads;
    col_count = cols_total / static_cast<int>(split.world);
    col_lo = static_cast<int>(split.rank) * col_count;

    std::vector<uint64_t> used;
    used.reserve(n_layers * cols_total);
    for (int l = 0; l < n_layers; ++l) {
      for (int o = 0; o < cfg.engram_ngram - 1; ++o) {
        uint64_t cur = static_cast<uint64_t>(cfg.engram_vocab) - 1;
        for (int h = 0; h < cfg.engram_heads; ++h) {
          ++cur;
          while (!is_prime(cur) || std::find(used.begin(), used.end(), cur) != used.end()) ++cur;
          used.push_back(cur);
          primes[l][o * cfg.engram_heads + h] = static_cast<int64_t>(cur);
        }
      }
      int64_t acc = 0;
      for (int k = 0; k < cols_total; ++k) {
        offsets[l][k] = acc;
        acc += primes[l][k];
      }
    }

    if (!load_engram_json(kit_dir + "/engram.json", err)) return false;
    if (!load_token_map(token_map_path, err)) return false;
    if (!open_tables(engram_dir, err)) return false;
    init_ram_caches();

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    const char* env_ur = std::getenv("BLACKFOLD_ENGRAM_IO_URING");
    if (!env_ur || env_ur[0] != '0') {
      if (uring.init(256)) {
        const bool dual = uring2.init(256);
        std::fprintf(stderr, "blackfold-engram: io_uring O_DIRECT async reader enabled (%s, QD=256)\n",
                     dual ? "2 rings" : "1 ring");
      }
    }
#endif

    stop = false;
    const size_t nthreads = 12;
    workers.reserve(nthreads);
    for (size_t i = 0; i < nthreads; ++i) {
      workers.emplace_back(&Impl::worker_loop, this);
    }
    ready = true;
    return true;
  }

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
  bool read_spans_uring_range(RawUring& ur, TableDesc& tab, bool need_scale, bool fill_cache,
                              size_t span_lo, size_t span_hi, std::string& err) {
    const int fd = (tab.fd_wd >= 0) ? tab.fd_wd : tab.fd_w;
    const uint32_t sq_mask = *ur.sq_ring_mask;
    const uint32_t cq_mask = *ur.cq_ring_mask;
    const uint32_t max_in = std::min<uint32_t>(kUringDepth, sq_mask + 1);

    // Free slot stack for bounce buffers
    uint32_t free_slots[kUringDepth];
    uint32_t n_free = max_in;
    for (uint32_t i = 0; i < max_in; ++i) free_slots[i] = max_in - 1 - i;

    struct InflightMeta {
      size_t span_idx = 0;
    };
    InflightMeta inflight[kUringDepth];
    alignas(4096) uint8_t sbounce[3 * kAlign4K];

    size_t next_span = span_lo;
    uint32_t active = 0;
    const bool has_wcache = fill_cache && !tab.cache_tags.empty();

    while (next_span < span_hi || active > 0) {
      uint32_t to_submit = 0;
      uint32_t tail = *ur.sq_tail;
      const uint32_t head = __atomic_load_n(ur.sq_head, __ATOMIC_ACQUIRE);
      while (next_span < span_hi && n_free > 0 && (tail - head) < max_in) {
        const uint32_t bslot = free_slots[--n_free];
        const ReadSpan& sp = spans[next_span];
        const uint32_t sq_idx = tail & sq_mask;
        io_uring_sqe& sqe = ur.sqes[sq_idx];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = IORING_OP_READ;
        sqe.fd = fd;
        sqe.off = sp.page_off;
        sqe.addr = reinterpret_cast<uint64_t>(ur.bounce_pool +
                                              static_cast<size_t>(bslot) * kMaxCoalesceBytes);
        sqe.len = sp.page_len;
        sqe.user_data = static_cast<uint64_t>(bslot);
        ur.sq_array[sq_idx] = sq_idx;
        inflight[bslot].span_idx = next_span;
        ++tail;
        ++next_span;
        ++to_submit;
        ++active;
      }
      if (to_submit > 0) {
        __atomic_store_n(ur.sq_tail, tail, __ATOMIC_RELEASE);
      }

      // Wait for at least 1 completion (or batch if pipeline is full)
      const uint32_t min_wait =
          (next_span >= span_hi) ? active : std::min<uint32_t>(active, 16u);
      long rc = ::syscall(__NR_io_uring_enter, ur.fd, to_submit, min_wait,
                          IORING_ENTER_GETEVENTS, nullptr, 0);
      if (rc < 0) {
        if (errno == EINTR) continue;
        err = "io_uring_enter failed: errno=" + std::to_string(errno);
        return false;
      }

      uint32_t c_head = *ur.cq_head;
      const uint32_t c_tail = __atomic_load_n(ur.cq_tail, __ATOMIC_ACQUIRE);
      while (c_head != c_tail) {
        const io_uring_cqe& cqe = ur.cqes[c_head & cq_mask];
        const uint32_t bslot = static_cast<uint32_t>(cqe.user_data);
        const ReadSpan& sp = spans[inflight[bslot].span_idx];
        uint8_t* bbuf = ur.bounce_pool + static_cast<size_t>(bslot) * kMaxCoalesceBytes;
        ++c_head;
        --active;

        bool span_ok = (cqe.res >= static_cast<int32_t>(sp.need_end));
        if (!span_ok) {
          // Defensive retry via blocking pread_all on regular fd
          span_ok = pread_all(tab.fd_w, bbuf, sp.need_end, sp.page_off);
        }
        if (!span_ok) {
          __atomic_store_n(ur.cq_head, c_head, __ATOMIC_RELEASE);
          err = "Engram io_uring read failed";
          return false;
        }

        for (uint32_t k = 0; k < sp.count_u; ++k) {
          const UniqueMiss& um = umisses[sp.first_u + k];
          const uint8_t* src_w = bbuf + (um.off_w - sp.page_off);
          if (has_wcache) {
            const size_t cs = cache_slot(tab, um.id);
            tab.cache_tags[cs] = um.id + 1ull;
            std::memcpy(tab.cache_w.data() + cs * tab.row_w, src_w, tab.row_w);
          }
          uint8_t s_tmp[64];
          if (need_scale) {
            const uint64_t off_s = tab.base_s + um.id * tab.row_s;
            bool oks = (tab.fd_sd >= 0) ? pread_direct(tab.fd_sd, sbounce, s_tmp, tab.row_s, off_s)
                                        : pread_all(tab.fd_s, s_tmp, tab.row_s, off_s);
            if (!oks) {
              __atomic_store_n(ur.cq_head, c_head, __ATOMIC_RELEASE);
              err = "Engram scale read failed";
              return false;
            }
          }
          for (uint32_t o = 0; o < um.occ_count; ++o) {
            const uint32_t idx = occ_idx[um.first_occ + o];
            std::memcpy(raw_w.data() + static_cast<size_t>(idx) * tab.row_w, src_w, tab.row_w);
            if (need_scale) {
              std::memcpy(raw_s.data() + static_cast<size_t>(idx) * tab.row_s, s_tmp, tab.row_s);
            }
          }
        }
        free_slots[n_free++] = bslot;
      }
      __atomic_store_n(ur.cq_head, c_head, __ATOMIC_RELEASE);
    }
    return true;
  }

  bool read_spans_uring(TableDesc& tab, bool need_scale, std::string& err) {
    const size_t total_spans = spans.size();
    if (uring2.ready() && total_spans >= 2048) {
      const size_t mid = total_spans >> 1;
      bool ok2 = true;
      std::string err2;
      std::thread t2([&]() {
        ok2 = read_spans_uring_range(uring2, tab, need_scale, /*fill_cache=*/false, mid,
                                     total_spans, err2);
      });
      const bool ok1 =
          read_spans_uring_range(uring, tab, need_scale, /*fill_cache=*/false, 0, mid, err);
      t2.join();
      if (!ok1) return false;
      if (!ok2) {
        err = err2;
        return false;
      }
      if (!tab.cache_tags.empty()) {
        for (const auto& um : umisses) {
          const uint32_t idx0 = occ_idx[um.first_occ];
          const size_t cs = cache_slot(tab, um.id);
          tab.cache_tags[cs] = um.id + 1ull;
          std::memcpy(tab.cache_w.data() + cs * tab.row_w,
                      raw_w.data() + static_cast<size_t>(idx0) * tab.row_w, tab.row_w);
        }
      }
      return true;
    }
    return read_spans_uring_range(uring, tab, need_scale, /*fill_cache=*/true, 0, total_spans, err);
  }
#endif

  bool fetch_req_ids_into(int layer_idx, size_t n, uint16_t* dst_bf16, size_t dst_cap,
                          size_t& out_elems, std::string& err) {
    auto& tab = tables.at(layer_idx);
    const size_t total_reads = n * static_cast<size_t>(col_count);
    const size_t need_elems = total_reads * tab.row_w;
    if (need_elems > dst_cap || (need_elems > 0 && dst_bf16 == nullptr)) {
      err = "Engram output buffer capacity too small";
      return false;
    }
    out_elems = need_elems;
    if (need_elems == 0) return true;

    raw_w.resize(total_reads * tab.row_w);
    const bool need_scale = tab.scale_ram.empty();
    if (need_scale) raw_s.resize(total_reads * tab.row_s);

    // 1. Direct-mapped RAM cache lookup
    misses.clear();
    const bool has_wcache = !tab.cache_tags.empty();
    for (size_t i = 0; i < total_reads; ++i) {
      const uint64_t id = static_cast<uint64_t>(req_ids[i]);
      if (id >= tab.rows) {
        err = "Engram row id out of range";
        return false;
      }
      if (has_wcache) {
        const size_t cs = cache_slot(tab, id);
        if (tab.cache_tags[cs] == id + 1ull) {
          std::memcpy(raw_w.data() + i * tab.row_w, tab.cache_w.data() + cs * tab.row_w, tab.row_w);
          if (need_scale) {
            alignas(4096) uint8_t sb[3 * kAlign4K];
            const uint64_t off_s = tab.base_s + id * tab.row_s;
            bool oks = (tab.fd_sd >= 0) ? pread_direct(tab.fd_sd, sb, raw_s.data() + i * tab.row_s,
                                                       tab.row_s, off_s)
                                        : pread_all(tab.fd_s, raw_s.data() + i * tab.row_s,
                                                    tab.row_s, off_s);
            if (!oks) {
              err = "Engram scale read failed";
              return false;
            }
          }
          continue;
        }
      }
      misses.push_back({id, static_cast<uint32_t>(i)});
    }

    // 2. Deduplicate, sort by file offset, coalesce 4KB pages, and fetch via io_uring or thread pool
    if (!misses.empty()) {
      std::sort(misses.begin(), misses.end(),
                [](const MissEntry& a, const MissEntry& b) { return a.id < b.id; });
      umisses.clear();
      occ_idx.clear();
      occ_idx.reserve(misses.size());
      for (size_t i = 0; i < misses.size();) {
        const uint64_t id = misses[i].id;
        const uint32_t first_occ = static_cast<uint32_t>(occ_idx.size());
        while (i < misses.size() && misses[i].id == id) {
          occ_idx.push_back(misses[i].idx);
          ++i;
        }
        const uint32_t cnt = static_cast<uint32_t>(occ_idx.size()) - first_occ;
        umisses.push_back({id, tab.base_w + id * tab.row_w, first_occ, cnt});
      }

      spans.clear();
      for (uint32_t u = 0; u < umisses.size();) {
        const uint64_t off0 = umisses[u].off_w;
        const uint64_t p0 = off0 & ~(kAlign4K - 1);
        uint64_t end_need = off0 + tab.row_w;
        uint64_t p1 = (end_need + kAlign4K - 1) & ~(kAlign4K - 1);
        const uint32_t first_u = u;
        ++u;
        while (u < umisses.size()) {
          const uint64_t noff = umisses[u].off_w;
          const uint64_t nend = noff + tab.row_w;
          const uint64_t np1 = (nend + kAlign4K - 1) & ~(kAlign4K - 1);
          // Coalesce if within the same 4KB page (or adjacent 4KB page up to kMaxCoalesceBytes)
          if (noff < p1 && (np1 - p0) <= kMaxCoalesceBytes) {
            end_need = std::max(end_need, nend);
            p1 = std::max(p1, np1);
            ++u;
          } else {
            break;
          }
        }
        spans.push_back({p0, static_cast<uint32_t>(p1 - p0), first_u, u - first_u,
                         static_cast<uint32_t>(end_need - p0)});
      }

      bool used_uring = false;
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
      if (uring.ready()) {
        used_uring = true;
        if (!read_spans_uring(tab, need_scale, err)) return false;
      }
#endif
      if (!used_uring) {
        Job job{};
        job.kind = Job::kReadFallback;
        job.tab = &tab;
        job.spans = spans.data();
        job.umiss = umisses.data();
        job.occ_idx = occ_idx.data();
        job.count = spans.size();
        job.out_w = raw_w.data();
        job.out_s = raw_s.data();
        run_pool_job(job);
        if (job.failed.load(std::memory_order_relaxed)) {
          err = "Engram NVMe pread failed";
          return false;
        }
        if (has_wcache) {
          for (const auto& um : umisses) {
            const uint32_t idx0 = occ_idx[um.first_occ];
            const size_t cs = cache_slot(tab, um.id);
            tab.cache_tags[cs] = um.id + 1ull;
            std::memcpy(tab.cache_w.data() + cs * tab.row_w,
                        raw_w.data() + static_cast<size_t>(idx0) * tab.row_w, tab.row_w);
          }
        }
      }

#if defined(__linux__)
      if (tab.fd_wd < 0) {
        nfs_reads_since_evict += spans.size();
        if (nfs_reads_since_evict >= 1024) {
          ::posix_fadvise(tab.fd_w, 0, 0, POSIX_FADV_DONTNEED);
          if (tab.fd_s != tab.fd_w) ::posix_fadvise(tab.fd_s, 0, 0, POSIX_FADV_DONTNEED);
          nfs_reads_since_evict = 0;
        }
      }
#endif
    }

    // 3. Decode FP8 -> BF16 directly into caller buffer (parallel across worker pool for large prefill chunks)
    if (total_reads >= 256 && !workers.empty()) {
      Job djob{};
      djob.kind = Job::kDecode;
      djob.tab = &tab;
      djob.count = total_reads;
      djob.out_w = raw_w.data();
      djob.out_s = raw_s.data();
      djob.out_bf16 = dst_bf16;
      djob.req_ids = req_ids.data();
      run_pool_job(djob);
    } else {
      const bool has_sram = !tab.scale_ram.empty();
      for (size_t i = 0; i < total_reads; ++i) {
        const uint8_t* sptr =
            has_sram ? lookup_scale_ram(tab, static_cast<uint64_t>(req_ids[i])) : nullptr;
        if (!sptr) sptr = raw_s.data() + i * tab.row_s;
        decode_fp8_row(raw_w.data() + i * tab.row_w, sptr, dst_bf16 + i * tab.row_w, tab.row_w);
      }
    }
    return true;
  }

  bool prepare_seq_req_ids(int layer_idx, const int32_t* seq_ids, size_t seq_len, size_t start,
                           size_t n, std::string& err) {
    if (!ready) {
      err = "Dsv41Engram not initialized";
      return false;
    }
    const int lslot = cfg.engram_slot(layer_idx);
    if (lslot < 0) {
      err = "invalid Engram layer: " + std::to_string(layer_idx);
      return false;
    }
    const size_t total_reads = n * static_cast<size_t>(col_count);
    req_ids.resize(total_reads);

    if (n >= 1024 && !workers.empty()) {
      Job pjob{};
      pjob.kind = Job::kPrepSeq;
      pjob.count = n;
      pjob.req_ids_out = req_ids.data();
      pjob.seq_ids = seq_ids;
      pjob.seq_len = seq_len;
      pjob.seq_start = start;
      pjob.lslot = lslot;
      run_pool_job(pjob);
      return true;
    }

    for (size_t r = 0; r < n; ++r) {
      const size_t pos = start + r;
      int64_t toks[kMaxNgram]{};
      bool blocked = false;
      for (int shift = 0; shift < cfg.engram_ngram; ++shift) {
        const int32_t raw_id = (pos >= static_cast<size_t>(shift))
                                   ? seq_ids[pos - shift]
                                   : (seq_len > 0 ? seq_ids[0] : -1);
        const int64_t comp =
            (raw_id < 0 || raw_id == cfg.image_token_id ||
             static_cast<size_t>(raw_id) >= token_map.size())
                ? -1
                : token_map[raw_id];
        blocked = blocked || (pos < static_cast<size_t>(shift)) || (comp < 0);
        toks[shift] = blocked ? pad_id : comp;
      }
      uint64_t rolling =
          static_cast<uint64_t>(toks[0]) * static_cast<uint64_t>(mult[lslot][0]);
      for (int i = 1; i < cfg.engram_ngram; ++i) {
        rolling ^= static_cast<uint64_t>(toks[i]) * static_cast<uint64_t>(mult[lslot][i]);
        for (int h = 0; h < cfg.engram_heads; ++h) {
          const int c = (i - 1) * cfg.engram_heads + h;
          if (c < col_lo || c >= col_lo + col_count) continue;
          const int64_t sroll = static_cast<int64_t>(rolling);
          const int64_t p = primes[lslot][c];
          int64_t mod = sroll % p;
          if (mod < 0) mod += p;
          req_ids[r * col_count + (c - col_lo)] = mod + offsets[lslot][c];
        }
      }
    }
    return true;
  }

  bool prepare_batch_req_ids(int layer_idx, const int32_t* tails, const int64_t* positions,
                             size_t n, std::string& err) {
    if (!ready) {
      err = "Dsv41Engram not initialized";
      return false;
    }
    const int lslot = cfg.engram_slot(layer_idx);
    if (lslot < 0) {
      err = "invalid Engram layer: " + std::to_string(layer_idx);
      return false;
    }
    const int ng = cfg.engram_ngram;
    const size_t total_reads = n * static_cast<size_t>(col_count);
    req_ids.resize(total_reads);

    for (size_t r = 0; r < n; ++r) {
      const int64_t pos = positions[r];
      int64_t toks[kMaxNgram]{};
      bool blocked = false;
      for (int shift = 0; shift < ng; ++shift) {
        const int32_t raw_id = tails[r * static_cast<size_t>(ng) + static_cast<size_t>(shift)];
        const int64_t comp =
            (raw_id < 0 || raw_id == cfg.image_token_id ||
             static_cast<size_t>(raw_id) >= token_map.size())
                ? -1
                : token_map[raw_id];
        blocked = blocked || (pos < static_cast<int64_t>(shift)) || (comp < 0);
        toks[shift] = blocked ? pad_id : comp;
      }
      uint64_t rolling =
          static_cast<uint64_t>(toks[0]) * static_cast<uint64_t>(mult[lslot][0]);
      for (int i = 1; i < ng; ++i) {
        rolling ^= static_cast<uint64_t>(toks[i]) * static_cast<uint64_t>(mult[lslot][i]);
        for (int h = 0; h < cfg.engram_heads; ++h) {
          const int c = (i - 1) * cfg.engram_heads + h;
          if (c < col_lo || c >= col_lo + col_count) continue;
          const int64_t sroll = static_cast<int64_t>(rolling);
          const int64_t p = primes[lslot][c];
          int64_t mod = sroll % p;
          if (mod < 0) mod += p;
          req_ids[r * col_count + (c - col_lo)] = mod + offsets[lslot][c];
        }
      }
    }
    return true;
  }

  bool fetch_rows_into(int layer_idx, const int32_t* seq_ids, size_t seq_len, size_t start,
                       size_t n, uint16_t* dst_bf16, size_t dst_cap, size_t& out_elems,
                       std::string& err) {
    if (!prepare_seq_req_ids(layer_idx, seq_ids, seq_len, start, n, err)) return false;
    if (!fetch_req_ids_into(layer_idx, n, dst_bf16, dst_cap, out_elems, err)) return false;
    // Image tokens receive zero Engram contribution (matches stock engram_mask = ~image_mask).
    const size_t row_elems = static_cast<size_t>(col_count) * tables.at(layer_idx).row_w;
    for (size_t r = 0; r < n; ++r) {
      if (seq_ids[start + r] == cfg.image_token_id) {
        std::memset(dst_bf16 + r * row_elems, 0, row_elems * sizeof(uint16_t));
      }
    }
    return true;
  }

  bool fetch_rows(int layer_idx, const int32_t* seq_ids, size_t seq_len, size_t start, size_t n,
                  std::vector<uint16_t>& out_bf16, std::string& err) {
    if (!prepare_seq_req_ids(layer_idx, seq_ids, seq_len, start, n, err)) return false;
    const auto& tab = tables.at(layer_idx);
    const size_t need = n * static_cast<size_t>(col_count) * tab.row_w;
    out_bf16.resize(need);
    size_t out_elems = 0;
    if (!fetch_req_ids_into(layer_idx, n, out_bf16.data(), out_bf16.size(), out_elems, err))
      return false;
    const size_t row_elems = static_cast<size_t>(col_count) * tab.row_w;
    for (size_t r = 0; r < n; ++r) {
      if (seq_ids[start + r] == cfg.image_token_id) {
        std::memset(out_bf16.data() + r * row_elems, 0, row_elems * sizeof(uint16_t));
      }
    }
    return true;
  }

  bool fetch_batch_rows_into(int layer_idx, const int32_t* tails, const int64_t* positions,
                             size_t n, uint16_t* dst_bf16, size_t dst_cap, size_t& out_elems,
                             std::string& err) {
    if (!prepare_batch_req_ids(layer_idx, tails, positions, n, err)) return false;
    return fetch_req_ids_into(layer_idx, n, dst_bf16, dst_cap, out_elems, err);
  }

  bool fetch_batch_rows(int layer_idx, const int32_t* tails, const int64_t* positions, size_t n,
                        std::vector<uint16_t>& out_bf16, std::string& err) {
    if (!prepare_batch_req_ids(layer_idx, tails, positions, n, err)) return false;
    const auto& tab = tables.at(layer_idx);
    const size_t need = n * static_cast<size_t>(col_count) * tab.row_w;
    out_bf16.resize(need);
    size_t out_elems = 0;
    return fetch_req_ids_into(layer_idx, n, out_bf16.data(), out_bf16.size(), out_elems, err);
  }
};

Dsv41Engram::Dsv41Engram() : impl_(std::make_unique<Impl>()) {}
Dsv41Engram::~Dsv41Engram() { shutdown(); }
bool Dsv41Engram::init(const Dsv41Config& c, const Dsv41Split& s, const std::string& k,
                       const std::string& e, const std::string& m, std::string& err) {
  return impl_->init(c, s, k, e, m, err);
}
void Dsv41Engram::shutdown() { impl_->shutdown(); }
bool Dsv41Engram::is_ready() const { return impl_->ready; }
bool Dsv41Engram::fetch_rows(int layer_idx, const int32_t* seq_ids, size_t seq_len, size_t start,
                             size_t n, std::vector<uint16_t>& out_bf16, std::string& err) {
  return impl_->fetch_rows(layer_idx, seq_ids, seq_len, start, n, out_bf16, err);
}
bool Dsv41Engram::fetch_rows_into(int layer_idx, const int32_t* seq_ids, size_t seq_len,
                                  size_t start, size_t n, uint16_t* dst_bf16, size_t dst_cap,
                                  size_t& out_elems, std::string& err) {
  return impl_->fetch_rows_into(layer_idx, seq_ids, seq_len, start, n, dst_bf16, dst_cap,
                                out_elems, err);
}
bool Dsv41Engram::fetch_batch_rows(int layer_idx, const int32_t* tails, const int64_t* positions,
                                   size_t n, std::vector<uint16_t>& out_bf16, std::string& err) {
  return impl_->fetch_batch_rows(layer_idx, tails, positions, n, out_bf16, err);
}
bool Dsv41Engram::fetch_batch_rows_into(int layer_idx, const int32_t* tails,
                                        const int64_t* positions, size_t n, uint16_t* dst_bf16,
                                        size_t dst_cap, size_t& out_elems, std::string& err) {
  return impl_->fetch_batch_rows_into(layer_idx, tails, positions, n, dst_bf16, dst_cap, out_elems,
                                      err);
}

}  // namespace bf::dsv41
