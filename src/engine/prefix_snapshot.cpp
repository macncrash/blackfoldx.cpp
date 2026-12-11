#include "blackfold/prefix_snapshot.hpp"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <utility>

namespace bf {
namespace {

constexpr uint64_t kXxhPrime1 = 11400714785074694791ULL;
constexpr uint64_t kXxhPrime2 = 14029467366897019727ULL;
constexpr uint64_t kXxhPrime3 = 1609587929392839161ULL;
constexpr uint64_t kXxhPrime4 = 9650029242287828579ULL;
constexpr uint64_t kXxhPrime5 = 2870177450012600261ULL;
constexpr uint64_t kChecksumSeed = 0x4246534E41503031ULL;  // "BFSNAP01"

inline uint32_t read_le32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_le64(const uint8_t* p) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
  } else {
    return static_cast<uint64_t>(read_le32(p)) |
           (static_cast<uint64_t>(read_le32(p + 4)) << 32);
  }
}

inline void write_le32(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void write_le64(uint8_t* p, uint64_t v) noexcept {
  write_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
  write_le32(p + 4, static_cast<uint32_t>(v >> 32));
}

inline uint64_t xxh64_round(uint64_t acc, uint64_t input) noexcept {
  acc += input * kXxhPrime2;
  acc = std::rotl(acc, 31);
  acc *= kXxhPrime1;
  return acc;
}

inline uint64_t xxh64_merge_round(uint64_t acc, uint64_t val) noexcept {
  val = xxh64_round(0, val);
  acc ^= val;
  acc = acc * kXxhPrime1 + kXxhPrime4;
  return acc;
}

inline uint64_t xxh64_avalanche(uint64_t h) noexcept {
  h ^= h >> 33;
  h *= kXxhPrime2;
  h ^= h >> 29;
  h *= kXxhPrime3;
  h ^= h >> 32;
  return h;
}

// Streaming 4-lane XXH64 checksum: invariant to chunk boundaries, ~20 GB/s on modern CPUs.
class StreamingChecksum64 {
 public:
  explicit StreamingChecksum64(uint64_t seed = kChecksumSeed) noexcept
      : seed_(seed),
        v1_(seed + kXxhPrime1 + kXxhPrime2),
        v2_(seed + kXxhPrime2),
        v3_(seed),
        v4_(seed - kXxhPrime1) {}

  void update(const void* data, size_t len) noexcept {
    if (len == 0 || data == nullptr) {
      return;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + len;
    total_len_ += static_cast<uint64_t>(len);

    if (buf_len_ > 0) {
      const size_t fill = std::min<size_t>(32 - buf_len_, len);
      std::memcpy(buf_ + buf_len_, p, fill);
      buf_len_ += fill;
      p += fill;
      if (buf_len_ == 32) {
        process_block(buf_);
        buf_len_ = 0;
      }
    }

    while (static_cast<size_t>(end - p) >= 32) {
      process_block(p);
      p += 32;
    }

    const size_t rem = static_cast<size_t>(end - p);
    if (rem > 0) {
      std::memcpy(buf_, p, rem);
      buf_len_ = rem;
    }
  }

  uint64_t finalize() const noexcept {
    uint64_t h = 0;
    if (total_len_ >= 32) {
      h = std::rotl(v1_, 1) + std::rotl(v2_, 7) + std::rotl(v3_, 12) + std::rotl(v4_, 18);
      h = xxh64_merge_round(h, v1_);
      h = xxh64_merge_round(h, v2_);
      h = xxh64_merge_round(h, v3_);
      h = xxh64_merge_round(h, v4_);
    } else {
      h = seed_ + kXxhPrime5;
    }

    h += total_len_;

    const uint8_t* p = buf_;
    const uint8_t* const end = buf_ + buf_len_;
    while (static_cast<size_t>(end - p) >= 8) {
      const uint64_t k1 = xxh64_round(0, read_le64(p));
      h ^= k1;
      h = std::rotl(h, 27) * kXxhPrime1 + kXxhPrime4;
      p += 8;
    }
    if (static_cast<size_t>(end - p) >= 4) {
      h ^= static_cast<uint64_t>(read_le32(p)) * kXxhPrime1;
      h = std::rotl(h, 23) * kXxhPrime2 + kXxhPrime3;
      p += 4;
    }
    while (p < end) {
      h ^= static_cast<uint64_t>(*p) * kXxhPrime5;
      h = std::rotl(h, 11) * kXxhPrime1;
      ++p;
    }
    return xxh64_avalanche(h);
  }

 private:
  void process_block(const uint8_t* p) noexcept {
    v1_ = xxh64_round(v1_, read_le64(p + 0));
    v2_ = xxh64_round(v2_, read_le64(p + 8));
    v3_ = xxh64_round(v3_, read_le64(p + 16));
    v4_ = xxh64_round(v4_, read_le64(p + 24));
  }

  uint64_t seed_;
  uint64_t v1_;
  uint64_t v2_;
  uint64_t v3_;
  uint64_t v4_;
  uint64_t total_len_ = 0;
  uint8_t buf_[32] = {};
  size_t buf_len_ = 0;
};

struct ParsedHeader {
  uint32_t version = 0;
  uint32_t num_tokens = 0;
  uint64_t compat_digest = 0;
  int32_t rope_delta = 0;
  int32_t ple_hist[2] = {0, 0};
  uint32_t reserved = 0;
  uint64_t prefix_hash = 0;
  uint64_t payload_crc64 = 0;
  uint64_t sz_gdn_state = 0;
  uint64_t sz_gdn_conv_tail = 0;
  uint64_t sz_ple_conv_tail = 0;
  uint64_t sz_qsa_kv = 0;
  uint64_t sz_qsa_idx_k = 0;
  uint64_t sz_dflash2_ring = 0;
};

void encode_header(const ParsedHeader& hdr, uint8_t out[kSnapshotHeaderBytes]) noexcept {
  std::memcpy(out, kSnapshotMagic, 8);
  write_le32(out + 8, hdr.version);
  write_le32(out + 12, hdr.num_tokens);
  write_le64(out + 16, hdr.compat_digest);
  write_le32(out + 24, static_cast<uint32_t>(hdr.rope_delta));
  write_le32(out + 28, static_cast<uint32_t>(hdr.ple_hist[0]));
  write_le32(out + 32, static_cast<uint32_t>(hdr.ple_hist[1]));
  write_le32(out + 36, hdr.reserved);
  write_le64(out + 40, hdr.prefix_hash);
  write_le64(out + 48, hdr.payload_crc64);
  write_le64(out + 56, hdr.sz_gdn_state);
  write_le64(out + 64, hdr.sz_gdn_conv_tail);
  write_le64(out + 72, hdr.sz_ple_conv_tail);
  write_le64(out + 80, hdr.sz_qsa_kv);
  write_le64(out + 88, hdr.sz_qsa_idx_k);
  write_le64(out + 96, hdr.sz_dflash2_ring);
}

bool decode_header(const uint8_t raw[kSnapshotHeaderBytes], ParsedHeader& hdr) noexcept {
  if (std::memcmp(raw, kSnapshotMagic, 8) != 0) {
    return false;
  }
  hdr.version = read_le32(raw + 8);
  hdr.num_tokens = read_le32(raw + 12);
  hdr.compat_digest = read_le64(raw + 16);
  hdr.rope_delta = static_cast<int32_t>(read_le32(raw + 24));
  hdr.ple_hist[0] = static_cast<int32_t>(read_le32(raw + 28));
  hdr.ple_hist[1] = static_cast<int32_t>(read_le32(raw + 32));
  hdr.reserved = read_le32(raw + 36);
  hdr.prefix_hash = read_le64(raw + 40);
  hdr.payload_crc64 = read_le64(raw + 48);
  hdr.sz_gdn_state = read_le64(raw + 56);
  hdr.sz_gdn_conv_tail = read_le64(raw + 64);
  hdr.sz_ple_conv_tail = read_le64(raw + 72);
  hdr.sz_qsa_kv = read_le64(raw + 80);
  hdr.sz_qsa_idx_k = read_le64(raw + 88);
  hdr.sz_dflash2_ring = read_le64(raw + 96);
  return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (b > std::numeric_limits<uint64_t>::max() - a) {
    return false;
  }
  out = a + b;
  return true;
}

bool compute_expected_file_size(const ParsedHeader& hdr, uint64_t& total_out) noexcept {
  uint64_t acc = static_cast<uint64_t>(kSnapshotHeaderBytes);
  const uint64_t sz_tokens = static_cast<uint64_t>(hdr.num_tokens) * sizeof(int32_t);
  const uint64_t parts[7] = {
      sz_tokens,
      hdr.sz_gdn_state,
      hdr.sz_gdn_conv_tail,
      hdr.sz_ple_conv_tail,
      hdr.sz_qsa_kv,
      hdr.sz_qsa_idx_k,
      hdr.sz_dflash2_ring,
  };
  for (uint64_t part : parts) {
    if (!checked_add_u64(acc, part, acc)) {
      return false;
    }
  }
  total_out = acc;
  return true;
}

bool write_all(int fd, const void* data, size_t len) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  size_t remaining = len;
  while (remaining > 0) {
    const ssize_t n = ::write(fd, p, remaining);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    p += static_cast<size_t>(n);
    remaining -= static_cast<size_t>(n);
  }
  return true;
}

bool pread_exact(int fd, void* data, size_t len, off_t offset) noexcept {
  auto* p = static_cast<uint8_t*>(data);
  size_t remaining = len;
  off_t cur_off = offset;
  while (remaining > 0) {
    const ssize_t n = ::pread(fd, p, remaining, cur_off);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    p += static_cast<size_t>(n);
    remaining -= static_cast<size_t>(n);
    cur_off += static_cast<off_t>(n);
  }
  return true;
}

bool write_tokens_le(int fd, const std::vector<int32_t>& tokens) noexcept {
  if (tokens.empty()) {
    return true;
  }
  if constexpr (std::endian::native == std::endian::little) {
    return write_all(fd, tokens.data(), tokens.size() * sizeof(int32_t));
  } else {
    std::array<uint8_t, 4096> buf{};
    size_t idx = 0;
    while (idx < tokens.size()) {
      const size_t chunk = std::min<size_t>(tokens.size() - idx, buf.size() / 4);
      for (size_t i = 0; i < chunk; ++i) {
        write_le32(buf.data() + i * 4, static_cast<uint32_t>(tokens[idx + i]));
      }
      if (!write_all(fd, buf.data(), chunk * 4)) {
        return false;
      }
      idx += chunk;
    }
    return true;
  }
}

void checksum_tokens_le(StreamingChecksum64& ck, const int32_t* tokens, size_t count) noexcept {
  if (count == 0 || tokens == nullptr) {
    return;
  }
  if constexpr (std::endian::native == std::endian::little) {
    ck.update(tokens, count * sizeof(int32_t));
  } else {
    std::array<uint8_t, 4096> buf{};
    size_t idx = 0;
    while (idx < count) {
      const size_t chunk = std::min<size_t>(count - idx, buf.size() / 4);
      for (size_t i = 0; i < chunk; ++i) {
        write_le32(buf.data() + i * 4, static_cast<uint32_t>(tokens[idx + i]));
      }
      ck.update(buf.data(), chunk * 4);
      idx += chunk;
    }
  }
}

bool tokens_equal_le(const uint8_t* raw_le, const int32_t* prompt_tokens, size_t count) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    return std::memcmp(raw_le, prompt_tokens, count * sizeof(int32_t)) == 0;
  } else {
    for (size_t i = 0; i < count; ++i) {
      const int32_t v = static_cast<int32_t>(read_le32(raw_le + i * 4));
      if (v != prompt_tokens[i]) {
        return false;
      }
    }
    return true;
  }
}

bool ends_with(const char* str, const char* suffix) noexcept {
  const size_t slen = std::strlen(str);
  const size_t suflen = std::strlen(suffix);
  return slen >= suflen && std::memcmp(str + slen - suflen, suffix, suflen) == 0;
}

int64_t stat_mtime_ns(const struct stat& st) noexcept {
#if defined(__APPLE__)
  return static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
         static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
  return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
         static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
}

std::span<const uint8_t> make_span_or_empty(const uint8_t* base, size_t len) noexcept {
  if (len == 0) {
    return {};
  }
  return std::span<const uint8_t>(base, len);
}

uint64_t mix_filename_hash(uint64_t prefix_hash, uint64_t compat_digest) noexcept {
  uint8_t buf[16];
  write_le64(buf, prefix_hash);
  write_le64(buf + 8, compat_digest);
  StreamingChecksum64 ck(0x9E3779B97F4A7C15ULL);
  ck.update(buf, sizeof(buf));
  return ck.finalize();
}

}  // namespace

uint64_t SnapshotCompatKey::digest() const noexcept {
  uint8_t buf[56];
  write_le32(buf + 0, num_layers);
  write_le32(buf + 4, num_qsa_layers);
  write_le32(buf + 8, num_gdn_layers);
  write_le32(buf + 12, vocab_size);
  write_le32(buf + 16, kv_heads);
  write_le32(buf + 20, head_dim);
  write_le32(buf + 24, idx_dim);
  write_le32(buf + 28, gdn_nv);
  write_le32(buf + 32, gdn_dk);
  write_le32(buf + 36, ple_tail_rows);
  write_le32(buf + 40, ple_width);
  write_le32(buf + 44, flags);
  write_le64(buf + 48, model_fingerprint);

  StreamingChecksum64 ck(0xC049A7D16E57ULL);
  ck.update(buf, sizeof(buf));
  return ck.finalize();
}

uint64_t compute_prefix_hash(const int32_t* tokens, size_t count) noexcept {
  StreamingChecksum64 ck(0x5052454649583031ULL);  // "PREFIX01"
  checksum_tokens_le(ck, tokens, count);
  return ck.finalize();
}

uint64_t compute_payload_crc64(const void* data, size_t len) noexcept {
  StreamingChecksum64 ck(kChecksumSeed);
  ck.update(data, len);
  return ck.finalize();
}

// ============================================================================
// RestoredView RAII
// ============================================================================

PrefixSnapshotStore::RestoredView::~RestoredView() {
  reset();
}

PrefixSnapshotStore::RestoredView::RestoredView(RestoredView&& other) noexcept
    : gdn_state(other.gdn_state),
      gdn_conv_tail(other.gdn_conv_tail),
      ple_conv_tail(other.ple_conv_tail),
      qsa_kv(other.qsa_kv),
      qsa_idx_k(other.qsa_idx_k),
      dflash2_ring(other.dflash2_ring),
      matched_tokens(other.matched_tokens),
      rope_delta(other.rope_delta),
      ple_hist{other.ple_hist[0], other.ple_hist[1]},
      from_disk(other.from_disk),
      mem_owner_(std::move(other.mem_owner_)),
      map_base_(other.map_base_),
      map_len_(other.map_len_),
      fd_(other.fd_) {
  other.gdn_state = {};
  other.gdn_conv_tail = {};
  other.ple_conv_tail = {};
  other.qsa_kv = {};
  other.qsa_idx_k = {};
  other.dflash2_ring = {};
  other.matched_tokens = 0;
  other.rope_delta = 0;
  other.ple_hist[0] = 0;
  other.ple_hist[1] = 0;
  other.from_disk = false;
  other.map_base_ = nullptr;
  other.map_len_ = 0;
  other.fd_ = -1;
}

PrefixSnapshotStore::RestoredView& PrefixSnapshotStore::RestoredView::operator=(
    RestoredView&& other) noexcept {
  if (this != &other) {
    reset();
    gdn_state = other.gdn_state;
    gdn_conv_tail = other.gdn_conv_tail;
    ple_conv_tail = other.ple_conv_tail;
    qsa_kv = other.qsa_kv;
    qsa_idx_k = other.qsa_idx_k;
    dflash2_ring = other.dflash2_ring;
    matched_tokens = other.matched_tokens;
    rope_delta = other.rope_delta;
    ple_hist[0] = other.ple_hist[0];
    ple_hist[1] = other.ple_hist[1];
    from_disk = other.from_disk;
    mem_owner_ = std::move(other.mem_owner_);
    map_base_ = other.map_base_;
    map_len_ = other.map_len_;
    fd_ = other.fd_;

    other.gdn_state = {};
    other.gdn_conv_tail = {};
    other.ple_conv_tail = {};
    other.qsa_kv = {};
    other.qsa_idx_k = {};
    other.dflash2_ring = {};
    other.matched_tokens = 0;
    other.rope_delta = 0;
    other.ple_hist[0] = 0;
    other.ple_hist[1] = 0;
    other.from_disk = false;
    other.map_base_ = nullptr;
    other.map_len_ = 0;
    other.fd_ = -1;
  }
  return *this;
}

void PrefixSnapshotStore::RestoredView::reset() noexcept {
  gdn_state = {};
  gdn_conv_tail = {};
  ple_conv_tail = {};
  qsa_kv = {};
  qsa_idx_k = {};
  dflash2_ring = {};
  matched_tokens = 0;
  rope_delta = 0;
  ple_hist[0] = 0;
  ple_hist[1] = 0;
  from_disk = false;

  mem_owner_.reset();
  if (map_base_ != nullptr && map_len_ > 0) {
    ::munmap(map_base_, map_len_);
  }
  map_base_ = nullptr;
  map_len_ = 0;
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

// ============================================================================
// PrefixSnapshotStore
// ============================================================================

PrefixSnapshotStore::PrefixSnapshotStore(PrefixSnapshotOptions opts)
    : opts_(std::move(opts)) {
  if (opts_.max_pending_saves == 0) {
    opts_.max_pending_saves = 1;
  }
  if (!opts_.snap_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(opts_.snap_dir, ec);
    reap_stale_tmp_files();
    writer_thread_ = std::thread(&PrefixSnapshotStore::writer_loop, this);
  }
}

void PrefixSnapshotStore::reap_stale_tmp_files() {
  if (opts_.snap_dir.empty()) {
    return;
  }
  DIR* dir = ::opendir(opts_.snap_dir.c_str());
  if (dir == nullptr) {
    return;
  }
  while (struct dirent* de = ::readdir(dir)) {
    if (std::strncmp(de->d_name, ".tmp_", 5) != 0) {
      continue;
    }
    const std::string full = opts_.snap_dir + "/" + de->d_name;
    struct stat st{};
    if (::lstat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
      (void)::unlink(full.c_str());
    }
  }
  ::closedir(dir);
}

PrefixSnapshotStore::~PrefixSnapshotStore() {
  if (writer_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(writer_mu_);
      stop_writer_ = true;
    }
    writer_cv_.notify_all();
    writer_thread_.join();
  }
}

void PrefixSnapshotStore::put_memory(const SnapshotCompatKey& compat,
                                     std::shared_ptr<const PrefixStateBlob> blob) {
  if (!blob || blob->tokens.empty()) {
    return;
  }
  if (blob->tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return;
  }
  if (opts_.max_mem_entries == 0) {
    return;
  }
  const size_t blob_bytes = blob->total_bytes();
  if (opts_.max_mem_bytes > 0 && blob_bytes > opts_.max_mem_bytes) {
    return;
  }

  const uint64_t phash = compute_prefix_hash(blob->tokens.data(), blob->tokens.size());

  std::lock_guard<std::mutex> lk(mem_mu_);

  // Deduplicate if an identical (compat, exact tokens) entry already exists.
  for (auto it = mem_lru_.begin(); it != mem_lru_.end(); ++it) {
    if (it->compat == compat &&
        it->prefix_hash == phash &&
        it->blob->tokens.size() == blob->tokens.size() &&
        std::memcmp(it->blob->tokens.data(), blob->tokens.data(),
                    blob->tokens.size() * sizeof(int32_t)) == 0) {
      mem_bytes_ -= it->bytes;
      mem_lru_.erase(it);
      break;
    }
  }

  // Evict LRU entries until entry-count and byte budgets can accommodate the new entry.
  while (!mem_lru_.empty() &&
         (mem_lru_.size() >= opts_.max_mem_entries ||
          (opts_.max_mem_bytes > 0 && mem_bytes_ + blob_bytes > opts_.max_mem_bytes))) {
    mem_bytes_ -= mem_lru_.back().bytes;
    mem_lru_.pop_back();
  }

  MemEntry entry;
  entry.compat = compat;
  entry.prefix_hash = phash;
  entry.bytes = blob_bytes;
  entry.blob = std::move(blob);

  mem_bytes_ += blob_bytes;
  mem_lru_.push_front(std::move(entry));
}

bool PrefixSnapshotStore::enqueue_save(const SnapshotCompatKey& compat,
                                       std::shared_ptr<const PrefixStateBlob> blob) {
  if (!blob || blob->tokens.empty()) {
    return false;
  }
  if (blob->tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }

  // Always cache in RAM immediately so subsequent queries get an instant hit.
  put_memory(compat, blob);

  if (opts_.snap_dir.empty()) {
    return false;
  }

  {
    std::lock_guard<std::mutex> lk(writer_mu_);
    if (stop_writer_) {
      return false;
    }
    while (save_queue_.size() >= opts_.max_pending_saves) {
      save_queue_.pop_front();
      saves_dropped_.fetch_add(1, std::memory_order_relaxed);
    }
    save_queue_.push_back(SaveJob{compat, std::move(blob)});
  }
  writer_cv_.notify_one();
  return true;
}

void PrefixSnapshotStore::flush() {
  if (!writer_thread_.joinable()) {
    return;
  }
  std::unique_lock<std::mutex> lk(writer_mu_);
  flush_cv_.wait(lk, [this]() { return save_queue_.empty() && !writer_busy_; });
}

void PrefixSnapshotStore::clear_memory() {
  std::lock_guard<std::mutex> lk(mem_mu_);
  mem_lru_.clear();
  mem_bytes_ = 0;
}

PrefixSnapshotStore::StoreStats PrefixSnapshotStore::stats() const {
  StoreStats st{};
  {
    std::lock_guard<std::mutex> lk(mem_mu_);
    st.mem_entries = mem_lru_.size();
    st.mem_bytes = mem_bytes_;
  }
  st.disk_saves_completed = saves_completed_.load(std::memory_order_relaxed);
  st.disk_saves_dropped = saves_dropped_.load(std::memory_order_relaxed);
  st.disk_saves_failed = saves_failed_.load(std::memory_order_relaxed);
  st.disk_evictions = disk_evictions_.load(std::memory_order_relaxed);
  return st;
}

void PrefixSnapshotStore::writer_loop() {
  while (true) {
    SaveJob job;
    {
      std::unique_lock<std::mutex> lk(writer_mu_);
      writer_cv_.wait(lk, [this]() { return stop_writer_ || !save_queue_.empty(); });
      if (save_queue_.empty()) {
        if (stop_writer_) {
          break;
        }
        continue;
      }
      job = std::move(save_queue_.front());
      save_queue_.pop_front();
      writer_busy_ = true;
    }

    std::string final_path;
    const bool ok = write_snapshot_file(job.compat, *job.blob, final_path);
    if (ok) {
      saves_completed_.fetch_add(1, std::memory_order_relaxed);
      if (opts_.max_disk_bytes > 0) {
        enforce_disk_quota(final_path);
      }
    } else {
      saves_failed_.fetch_add(1, std::memory_order_relaxed);
    }

    {
      std::lock_guard<std::mutex> lk(writer_mu_);
      writer_busy_ = false;
      if (save_queue_.empty()) {
        flush_cv_.notify_all();
      }
    }
  }
}

bool PrefixSnapshotStore::write_snapshot_file(const SnapshotCompatKey& compat,
                                              const PrefixStateBlob& blob,
                                              std::string& final_path_out) {
  if (opts_.snap_dir.empty() || blob.tokens.empty() ||
      blob.tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }

  std::error_code ec;
  std::filesystem::create_directories(opts_.snap_dir, ec);

  const uint64_t compat_digest = compat.digest();
  const uint64_t prefix_hash = compute_prefix_hash(blob.tokens.data(), blob.tokens.size());

  StreamingChecksum64 payload_ck(kChecksumSeed);
  checksum_tokens_le(payload_ck, blob.tokens.data(), blob.tokens.size());
  payload_ck.update(blob.gdn_state.data(), blob.gdn_state.size());
  payload_ck.update(blob.gdn_conv_tail.data(), blob.gdn_conv_tail.size());
  payload_ck.update(blob.ple_conv_tail.data(), blob.ple_conv_tail.size());
  payload_ck.update(blob.qsa_kv.data(), blob.qsa_kv.size());
  payload_ck.update(blob.qsa_idx_k.data(), blob.qsa_idx_k.size());
  payload_ck.update(blob.dflash2_ring.data(), blob.dflash2_ring.size());

  ParsedHeader hdr{};
  hdr.version = kSnapshotVersion;
  hdr.num_tokens = static_cast<uint32_t>(blob.tokens.size());
  hdr.compat_digest = compat_digest;
  hdr.rope_delta = blob.rope_delta;
  hdr.ple_hist[0] = blob.ple_hist[0];
  hdr.ple_hist[1] = blob.ple_hist[1];
  hdr.reserved = 0;
  hdr.prefix_hash = prefix_hash;
  hdr.payload_crc64 = payload_ck.finalize();
  hdr.sz_gdn_state = static_cast<uint64_t>(blob.gdn_state.size());
  hdr.sz_gdn_conv_tail = static_cast<uint64_t>(blob.gdn_conv_tail.size());
  hdr.sz_ple_conv_tail = static_cast<uint64_t>(blob.ple_conv_tail.size());
  hdr.sz_qsa_kv = static_cast<uint64_t>(blob.qsa_kv.size());
  hdr.sz_qsa_idx_k = static_cast<uint64_t>(blob.qsa_idx_k.size());
  hdr.sz_dflash2_ring = static_cast<uint64_t>(blob.dflash2_ring.size());

  uint8_t hdr_raw[kSnapshotHeaderBytes];
  encode_header(hdr, hdr_raw);

  const uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
  const long long pid = static_cast<long long>(::getpid());
  const uint64_t file_hash = mix_filename_hash(prefix_hash, compat_digest);

  char tmp_name[128];
  std::snprintf(tmp_name, sizeof(tmp_name), ".tmp_%lld_%llu.bfsnap",
                pid, static_cast<unsigned long long>(seq));
  char final_name[128];
  std::snprintf(final_name, sizeof(final_name), "bfsnap_%08u_%016llx.bfsnap",
                hdr.num_tokens, static_cast<unsigned long long>(file_hash));

  const std::string tmp_path = opts_.snap_dir + "/" + tmp_name;
  const std::string final_path = opts_.snap_dir + "/" + final_name;

  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0644);
  if (fd < 0) {
    return false;
  }

  bool ok = write_all(fd, hdr_raw, sizeof(hdr_raw)) &&
            write_tokens_le(fd, blob.tokens) &&
            write_all(fd, blob.gdn_state.data(), blob.gdn_state.size()) &&
            write_all(fd, blob.gdn_conv_tail.data(), blob.gdn_conv_tail.size()) &&
            write_all(fd, blob.ple_conv_tail.data(), blob.ple_conv_tail.size()) &&
            write_all(fd, blob.qsa_kv.data(), blob.qsa_kv.size()) &&
            write_all(fd, blob.qsa_idx_k.data(), blob.qsa_idx_k.size()) &&
            write_all(fd, blob.dflash2_ring.data(), blob.dflash2_ring.size());

  if (ok) {
    if (::fsync(fd) != 0) {
      ok = false;
    }
  }
  if (::close(fd) != 0) {
    ok = false;
  }

  if (!ok) {
    ::unlink(tmp_path.c_str());
    return false;
  }

  if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    return false;
  }

  // Best-effort parent directory fsync for crash durability of the rename.
  const int dir_fd = ::open(opts_.snap_dir.c_str(), O_RDONLY);
  if (dir_fd >= 0) {
    (void)::fsync(dir_fd);
    ::close(dir_fd);
  }

  final_path_out = final_path;
  return true;
}

void PrefixSnapshotStore::enforce_disk_quota(const std::string& keep_path) {
  if (opts_.snap_dir.empty() || opts_.max_disk_bytes == 0) {
    return;
  }

  DIR* dir = ::opendir(opts_.snap_dir.c_str());
  if (dir == nullptr) {
    return;
  }

  struct DiskFile {
    std::string path;
    uint64_t size = 0;
    int64_t mtime_ns = 0;
  };
  std::vector<DiskFile> files;
  uint64_t total_bytes = 0;

  while (struct dirent* de = ::readdir(dir)) {
    if (de->d_name[0] == '.') {
      continue;
    }
    if (!ends_with(de->d_name, ".bfsnap")) {
      continue;
    }
    const std::string full = opts_.snap_dir + "/" + de->d_name;
    struct stat st{};
    if (::lstat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
      continue;
    }
    const uint64_t fsz = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
    total_bytes += fsz;
    files.push_back(DiskFile{full, fsz, stat_mtime_ns(st)});
  }
  ::closedir(dir);

  if (total_bytes <= static_cast<uint64_t>(opts_.max_disk_bytes)) {
    return;
  }

  std::sort(files.begin(), files.end(), [](const DiskFile& a, const DiskFile& b) {
    if (a.mtime_ns != b.mtime_ns) {
      return a.mtime_ns < b.mtime_ns;  // oldest first
    }
    return a.path < b.path;
  });

  for (const auto& f : files) {
    if (total_bytes <= static_cast<uint64_t>(opts_.max_disk_bytes)) {
      break;
    }
    if (f.path == keep_path) {
      continue;
    }
    if (::unlink(f.path.c_str()) == 0) {
      total_bytes = (total_bytes >= f.size) ? (total_bytes - f.size) : 0ULL;
      disk_evictions_.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

bool PrefixSnapshotStore::find_longest_match(const SnapshotCompatKey& compat,
                                             const int32_t* prompt_tokens,
                                             int32_t prompt_len,
                                             int32_t min_match_tokens,
                                             RestoredView& out,
                                             bool allow_exact_len) const {
  out.reset();
  if (prompt_tokens == nullptr || prompt_len <= 0) {
    return false;
  }

  const int32_t max_allowed = allow_exact_len ? prompt_len : (prompt_len - 1);
  if (max_allowed <= 0) {
    return false;
  }
  const int32_t eff_min = std::max<int32_t>(min_match_tokens, 1);
  if (eff_min > max_allowed) {
    return false;
  }

  // 1. Check in-memory LRU cache first for the longest exact match.
  int32_t best_mem_tokens = 0;
  std::shared_ptr<const PrefixStateBlob> best_mem_blob;
  {
    std::lock_guard<std::mutex> lk(mem_mu_);
    auto best_it = mem_lru_.end();
    for (auto it = mem_lru_.begin(); it != mem_lru_.end(); ++it) {
      if (!(it->compat == compat)) {
        continue;
      }
      const int32_t ntok = static_cast<int32_t>(it->blob->tokens.size());
      if (ntok < eff_min || ntok > max_allowed || ntok <= best_mem_tokens) {
        continue;
      }
      if (std::memcmp(it->blob->tokens.data(), prompt_tokens,
                      static_cast<size_t>(ntok) * sizeof(int32_t)) == 0) {
        best_mem_tokens = ntok;
        best_it = it;
      }
    }
    if (best_it != mem_lru_.end()) {
      best_mem_blob = best_it->blob;
      // Promote matched entry to MRU front.
      if (best_it != mem_lru_.begin()) {
        mem_lru_.splice(mem_lru_.begin(), mem_lru_, best_it);
      }
    }
  }

  // 2. If persistent directory is configured and a strictly longer prefix could exist on disk
  //    (skipping disk scan completely when an in-memory entry already matches max_allowed, e.g.
  //    prompt_len - 1, the theoretical maximum), scan .bfsnap files and restore via zero-copy mmap.
  if (!opts_.snap_dir.empty() && best_mem_tokens < max_allowed) {
    const uint64_t want_compat = compat.digest();
    DIR* dir = ::opendir(opts_.snap_dir.c_str());
    if (dir != nullptr) {
      struct DiskCandidate {
        std::string path;
        uint64_t file_size = 0;
        ParsedHeader hdr{};
      };
      std::vector<DiskCandidate> cands;

      while (struct dirent* de = ::readdir(dir)) {
        if (de->d_name[0] == '.') {
          continue;
        }
        if (!ends_with(de->d_name, ".bfsnap")) {
          continue;
        }
        const std::string full = opts_.snap_dir + "/" + de->d_name;

        const int fd = ::open(full.c_str(), O_RDONLY | O_NOFOLLOW);
        if (fd < 0) {
          continue;  // Rejects symlinks (ELOOP) and unreadable files cleanly.
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            st.st_size < static_cast<off_t>(kSnapshotHeaderBytes)) {
          ::close(fd);
          continue;
        }
        uint8_t hdr_raw[kSnapshotHeaderBytes];
        if (!pread_exact(fd, hdr_raw, sizeof(hdr_raw), 0)) {
          ::close(fd);
          continue;
        }
        ::close(fd);

        ParsedHeader hdr{};
        if (!decode_header(hdr_raw, hdr)) {
          continue;
        }
        if (hdr.version != kSnapshotVersion || hdr.reserved != 0 ||
            hdr.compat_digest != want_compat) {
          continue;
        }
        if (hdr.num_tokens > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
          continue;
        }
        const int32_t ntok = static_cast<int32_t>(hdr.num_tokens);
        if (ntok < eff_min || ntok > max_allowed || ntok <= best_mem_tokens) {
          continue;
        }

        uint64_t expected_sz = 0;
        const uint64_t fsz = static_cast<uint64_t>(st.st_size);
        if (!compute_expected_file_size(hdr, expected_sz) ||
            expected_sz != fsz ||
            fsz > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
          continue;
        }

        cands.push_back(DiskCandidate{full, fsz, hdr});
      }
      ::closedir(dir);

      // Try longest candidates first so the first fully verified hit is optimal.
      std::sort(cands.begin(), cands.end(), [](const DiskCandidate& a, const DiskCandidate& b) {
        if (a.hdr.num_tokens != b.hdr.num_tokens) {
          return a.hdr.num_tokens > b.hdr.num_tokens;
        }
        return a.path < b.path;
      });

      for (const auto& cand : cands) {
        // Fast prefix hash check before mmap (never trusted alone; exact memcmp + CRC follow).
        const uint64_t phash = compute_prefix_hash(prompt_tokens, cand.hdr.num_tokens);
        if (phash != cand.hdr.prefix_hash) {
          continue;
        }

        const int fd = ::open(cand.path.c_str(), O_RDONLY | O_NOFOLLOW);
        if (fd < 0) {
          continue;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            st.st_size < static_cast<off_t>(kSnapshotHeaderBytes) ||
            static_cast<uint64_t>(st.st_size) != cand.file_size) {
          ::close(fd);
          continue;
        }

        const size_t map_len = static_cast<size_t>(st.st_size);
        void* map_base = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (map_base == MAP_FAILED) {
          continue;
        }

        (void)::madvise(map_base, map_len, MADV_SEQUENTIAL);
        const auto* base = static_cast<const uint8_t*>(map_base);

        // Re-validate header directly from the mapped bytes (guards against TOCTOU swaps).
        ParsedHeader mapped_hdr{};
        uint64_t expected_sz = 0;
        const bool hdr_ok =
            decode_header(base, mapped_hdr) &&
            mapped_hdr.version == kSnapshotVersion &&
            mapped_hdr.reserved == 0 &&
            mapped_hdr.compat_digest == want_compat &&
            mapped_hdr.num_tokens == cand.hdr.num_tokens &&
            mapped_hdr.prefix_hash == phash &&
            compute_expected_file_size(mapped_hdr, expected_sz) &&
            expected_sz == static_cast<uint64_t>(map_len);

        if (!hdr_ok) {
          ::munmap(map_base, map_len);
          continue;
        }

        const uint8_t* payload = base + kSnapshotHeaderBytes;
        const size_t payload_len = map_len - kSnapshotHeaderBytes;

        // Exact token-by-token verification (never trust filename or 64-bit hash alone!).
        if (!tokens_equal_le(payload, prompt_tokens, mapped_hdr.num_tokens)) {
          ::munmap(map_base, map_len);
          continue;
        }

        // Full 64-bit payload integrity checksum.
        if (opts_.verify_crc_on_load) {
          const uint64_t actual_crc = compute_payload_crc64(payload, payload_len);
          if (actual_crc != mapped_hdr.payload_crc64) {
            ::munmap(map_base, map_len);
            continue;
          }
        }

        // All integrity and exact-prefix checks passed: build zero-copy RestoredView!
        size_t off = kSnapshotHeaderBytes +
                     static_cast<size_t>(mapped_hdr.num_tokens) * sizeof(int32_t);
        out.gdn_state = make_span_or_empty(base + off, static_cast<size_t>(mapped_hdr.sz_gdn_state));
        off += static_cast<size_t>(mapped_hdr.sz_gdn_state);
        out.gdn_conv_tail = make_span_or_empty(base + off, static_cast<size_t>(mapped_hdr.sz_gdn_conv_tail));
        off += static_cast<size_t>(mapped_hdr.sz_gdn_conv_tail);
        out.ple_conv_tail = make_span_or_empty(base + off, static_cast<size_t>(mapped_hdr.sz_ple_conv_tail));
        off += static_cast<size_t>(mapped_hdr.sz_ple_conv_tail);
        out.qsa_kv = make_span_or_empty(base + off, static_cast<size_t>(mapped_hdr.sz_qsa_kv));
        off += static_cast<size_t>(mapped_hdr.sz_qsa_kv);
        out.qsa_idx_k = make_span_or_empty(base + off, static_cast<size_t>(mapped_hdr.sz_qsa_idx_k));
        off += static_cast<size_t>(mapped_hdr.sz_qsa_idx_k);
        out.dflash2_ring = make_span_or_empty(base + off, static_cast<size_t>(mapped_hdr.sz_dflash2_ring));

        out.matched_tokens = static_cast<int32_t>(mapped_hdr.num_tokens);
        out.rope_delta = mapped_hdr.rope_delta;
        out.ple_hist[0] = mapped_hdr.ple_hist[0];
        out.ple_hist[1] = mapped_hdr.ple_hist[1];
        out.from_disk = true;
        out.map_base_ = map_base;
        out.map_len_ = map_len;
        out.fd_ = -1;
        return true;
      }
    }
  }

  // 3. Fall back to in-memory LRU hit if found.
  if (best_mem_blob) {
    out.gdn_state = make_span_or_empty(best_mem_blob->gdn_state.data(), best_mem_blob->gdn_state.size());
    out.gdn_conv_tail = make_span_or_empty(best_mem_blob->gdn_conv_tail.data(), best_mem_blob->gdn_conv_tail.size());
    out.ple_conv_tail = make_span_or_empty(best_mem_blob->ple_conv_tail.data(), best_mem_blob->ple_conv_tail.size());
    out.qsa_kv = make_span_or_empty(best_mem_blob->qsa_kv.data(), best_mem_blob->qsa_kv.size());
    out.qsa_idx_k = make_span_or_empty(best_mem_blob->qsa_idx_k.data(), best_mem_blob->qsa_idx_k.size());
    out.dflash2_ring = make_span_or_empty(best_mem_blob->dflash2_ring.data(), best_mem_blob->dflash2_ring.size());
    out.matched_tokens = best_mem_tokens;
    out.rope_delta = best_mem_blob->rope_delta;
    out.ple_hist[0] = best_mem_blob->ple_hist[0];
    out.ple_hist[1] = best_mem_blob->ple_hist[1];
    out.from_disk = false;
    out.mem_owner_ = std::move(best_mem_blob);
    return true;
  }

  return false;
}

}  // namespace bf
