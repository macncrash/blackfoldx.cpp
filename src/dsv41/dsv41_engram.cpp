#include "blackfold/dsv41_engram.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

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

uint16_t f32_to_bf16_rn(float x) {
  if (std::isnan(x)) return 0x7FC0u;
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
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
    const float sc = pow2_i32(static_cast<int32_t>(s[i / 32]) - 127);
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
  constexpr uint64_t kA = 4096;
  const uint64_t base = off & ~(kA - 1);
  const uint64_t end = (off + len + kA - 1) & ~(kA - 1);
  const size_t span = static_cast<size_t>(end - base);
  if (!pread_all(fd, bounce, span, base)) return false;
  std::memcpy(dst, bounce + (off - base), len);
  return true;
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
};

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

  // Persistent reader thread pool
  std::vector<std::thread> workers;
  std::mutex mu;
  std::condition_variable cv_work;
  std::condition_variable cv_done;
  uint64_t gen = 0;
  bool stop = false;
  size_t active_workers = 0;

  struct Job {
    TableDesc tab;
    const int64_t* ids = nullptr;
    size_t count = 0;
    uint8_t* out_w = nullptr;
    uint8_t* out_s = nullptr;
    std::atomic<size_t> next{0};
    std::atomic<size_t> finished{0};
    std::atomic<bool> failed{false};
  };
  Job* cur_job = nullptr;

  std::vector<int64_t> hash_buf;
  std::vector<int64_t> req_ids;
  uint64_t nfs_reads_since_evict = 0;
  std::vector<uint8_t> raw_w;
  std::vector<uint8_t> raw_s;

  void worker_run_job(Job* j) {
    alignas(4096) uint8_t bounce[3 * 4096];
    while (true) {
      const size_t i = j->next.fetch_add(1, std::memory_order_relaxed);
      if (i >= j->count) return;
      const uint64_t id = static_cast<uint64_t>(j->ids[i]);
      if (id >= j->tab.rows) {
        j->failed.store(true, std::memory_order_relaxed);
      } else {
        uint8_t* w = j->out_w + i * j->tab.row_w;
        uint8_t* s = j->out_s + i * j->tab.row_s;
        bool ok_w = (j->tab.fd_wd >= 0)
                        ? pread_direct(j->tab.fd_wd, bounce, w, j->tab.row_w,
                                       j->tab.base_w + id * j->tab.row_w)
                        : pread_all(j->tab.fd_w, w, j->tab.row_w,
                                    j->tab.base_w + id * j->tab.row_w);
        bool ok_s = (j->tab.fd_sd >= 0)
                        ? pread_direct(j->tab.fd_sd, bounce, s, j->tab.row_s,
                                       j->tab.base_s + id * j->tab.row_s)
                        : pread_all(j->tab.fd_s, s, j->tab.row_s,
                                    j->tab.base_s + id * j->tab.row_s);
        if (!ok_w || !ok_s) j->failed.store(true, std::memory_order_relaxed);
      }
      if (j->finished.fetch_add(1, std::memory_order_acq_rel) + 1 == j->count) {
        std::lock_guard<std::mutex> lk(mu);
        cv_done.notify_all();
      }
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

    // Find "multipliers": [[...], [...]]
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
    ++pos;  // enter outer [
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
            // Use OS page cache on NFS (/mnt/...) so hot Engram rows cache in RAM instead of
            // issuing uncached 4KB network round-trips per token.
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

    // Compute primes & offsets (identical to engram.zig::primes)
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

    stop = false;
    const size_t nthreads = 12;
    workers.reserve(nthreads);
    for (size_t i = 0; i < nthreads; ++i) {
      workers.emplace_back(&Impl::worker_loop, this);
    }
    ready = true;
    return true;
  }

  bool fetch_rows(int layer_idx, const int32_t* seq_ids, size_t seq_len, size_t start, size_t n,
                  std::vector<uint16_t>& out_bf16, std::string& err) {
    if (!ready) {
      err = "Dsv41Engram not initialized";
      return false;
    }
    const int lslot = cfg.engram_slot(layer_idx);
    if (lslot < 0) {
      err = "invalid Engram layer: " + std::to_string(layer_idx);
      return false;
    }
    const auto& tab = tables.at(layer_idx);
    req_ids.resize(n * col_count);

    for (size_t r = 0; r < n; ++r) {
      const size_t pos = start + r;
      int64_t toks[kMaxNgram]{};
      bool blocked = false;
      for (int shift = 0; shift < cfg.engram_ngram; ++shift) {
        const int32_t raw_id = (pos >= static_cast<size_t>(shift))
                                   ? seq_ids[pos - shift]
                                   : (seq_len > 0 ? seq_ids[0] : -1);
        const int64_t comp =
            (raw_id < 0 || static_cast<size_t>(raw_id) >= token_map.size()) ? -1 : token_map[raw_id];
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

    const size_t total_reads = req_ids.size();
    raw_w.resize(total_reads * tab.row_w);
    raw_s.resize(total_reads * tab.row_s);

    Job job{};
    job.tab = tab;
    job.ids = req_ids.data();
    job.count = total_reads;
    job.out_w = raw_w.data();
    job.out_s = raw_s.data();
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
        return job.finished.load(std::memory_order_acquire) >= total_reads && active_workers == 0;
      });
      cur_job = nullptr;
    }
    if (job.failed.load(std::memory_order_relaxed)) {
      err = "Engram NVMe pread failed";
      return false;
    }
    // Prevent unbounded Linux page-cache growth on GB10 UMA when reading 190 GiB Engram over NFS.
#if defined(__linux__)
    if (tab.fd_wd < 0) {
      nfs_reads_since_evict += total_reads;
      if (nfs_reads_since_evict >= 1024) {
        ::posix_fadvise(tab.fd_w, 0, 0, POSIX_FADV_DONTNEED);
        if (tab.fd_s != tab.fd_w) ::posix_fadvise(tab.fd_s, 0, 0, POSIX_FADV_DONTNEED);
        nfs_reads_since_evict = 0;
      }
    }
#endif

    out_bf16.resize(total_reads * tab.row_w);
    for (size_t i = 0; i < total_reads; ++i) {
      decode_fp8_row(raw_w.data() + i * tab.row_w, raw_s.data() + i * tab.row_s,
                     out_bf16.data() + i * tab.row_w, tab.row_w);
    }
    return true;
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

}  // namespace bf::dsv41
