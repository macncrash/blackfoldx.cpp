#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace bf {

namespace snapshot_flags {
inline constexpr uint32_t kFp8Kv = 1u << 0;
inline constexpr uint32_t kHasDflash2 = 1u << 1;
inline constexpr uint32_t kW4A16Dense = 1u << 2;
inline constexpr uint32_t kHasPle = 1u << 3;
}  // namespace snapshot_flags

inline constexpr char kSnapshotMagic[8] = {'B', 'F', 'S', 'N', 'A', 'P', '0', '1'};
inline constexpr uint32_t kSnapshotVersion = 1;
inline constexpr size_t kSnapshotHeaderBytes = 104;

struct SnapshotCompatKey {
  uint32_t num_layers = 0;
  uint32_t num_qsa_layers = 0;
  uint32_t num_gdn_layers = 0;
  uint32_t vocab_size = 0;
  uint32_t kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t idx_dim = 0;
  uint32_t gdn_nv = 0;
  uint32_t gdn_dk = 0;
  uint32_t ple_tail_rows = 0;
  uint32_t ple_width = 0;
  uint32_t flags = 0;  // bit 0 = fp8_kv, bit 1 = has_dflash2, bit 2 = w4a16_dense, bit 3 = has_ple
  uint64_t model_fingerprint = 0;  // hash of model config / checkpoint identifier

  uint64_t digest() const noexcept;
  bool operator==(const SnapshotCompatKey& other) const noexcept = default;
};

struct PrefixStateBlob {
  std::vector<int32_t> tokens;
  int32_t rope_delta = 0;
  int32_t ple_hist[2] = {0, 0};

  // Raw byte sections (host buffers populated from D2H or loaded via mmap -> H2D).
  std::vector<uint8_t> gdn_state;      // all GDN layers' FP32 state concatenated
  std::vector<uint8_t> gdn_conv_tail;  // all GDN layers' conv_tail concatenated
  std::vector<uint8_t> ple_conv_tail;  // PLE dilated conv tail
  std::vector<uint8_t> qsa_kv;         // all QSA layers' K, V (and FP8 scales if fp8_kv) for [0..pos)
  std::vector<uint8_t> qsa_idx_k;      // all QSA layers' idx_k for [0..pos)
  std::vector<uint8_t> dflash2_ring;   // optional DFlash2 context KV ring

  size_t total_bytes() const noexcept {
    return tokens.size() * sizeof(int32_t) +
           gdn_state.size() +
           gdn_conv_tail.size() +
           ple_conv_tail.size() +
           qsa_kv.size() +
           qsa_idx_k.size() +
           dflash2_ring.size();
  }
};

// Fast deterministic 64-bit hashes used by the .bfsnap format.
uint64_t compute_prefix_hash(const int32_t* tokens, size_t count) noexcept;
uint64_t compute_payload_crc64(const void* data, size_t len) noexcept;

struct PrefixSnapshotOptions {
  std::string snap_dir;                                             // empty = memory-only
  size_t max_mem_entries = 8;                                       // in-memory LRU max entries
  size_t max_mem_bytes = 2ull * 1024ull * 1024ull * 1024ull;        // 2 GiB
  size_t max_disk_bytes = 16ull * 1024ull * 1024ull * 1024ull;      // 16 GiB (0 = unlimited)
  size_t max_pending_saves = 4;                                     // bounded async queue size
  bool verify_crc_on_load = true;                                   // verify payload_crc64 on disk load
};

class PrefixSnapshotStore {
 public:
  // Zero-copy restored snapshot view backed either by an in-memory shared_ptr
  // or an RAII read-only mmap of a persistent .bfsnap file.
  struct RestoredView {
    std::span<const uint8_t> gdn_state;
    std::span<const uint8_t> gdn_conv_tail;
    std::span<const uint8_t> ple_conv_tail;
    std::span<const uint8_t> qsa_kv;
    std::span<const uint8_t> qsa_idx_k;
    std::span<const uint8_t> dflash2_ring;

    int32_t matched_tokens = 0;
    int32_t rope_delta = 0;
    int32_t ple_hist[2] = {0, 0};
    bool from_disk = false;

    RestoredView() = default;
    ~RestoredView();

    RestoredView(const RestoredView&) = delete;
    RestoredView& operator=(const RestoredView&) = delete;
    RestoredView(RestoredView&& other) noexcept;
    RestoredView& operator=(RestoredView&& other) noexcept;

    void reset() noexcept;
    bool valid() const noexcept { return matched_tokens > 0; }

   private:
    friend class PrefixSnapshotStore;
    std::shared_ptr<const PrefixStateBlob> mem_owner_;
    void* map_base_ = nullptr;
    size_t map_len_ = 0;
    int fd_ = -1;
  };

  struct StoreStats {
    size_t mem_entries = 0;
    size_t mem_bytes = 0;
    uint64_t disk_saves_completed = 0;
    uint64_t disk_saves_dropped = 0;
    uint64_t disk_saves_failed = 0;
    uint64_t disk_evictions = 0;
  };

  explicit PrefixSnapshotStore(PrefixSnapshotOptions opts = {});
  ~PrefixSnapshotStore();

  PrefixSnapshotStore(const PrefixSnapshotStore&) = delete;
  PrefixSnapshotStore& operator=(const PrefixSnapshotStore&) = delete;
  PrefixSnapshotStore(PrefixSnapshotStore&&) = delete;
  PrefixSnapshotStore& operator=(PrefixSnapshotStore&&) = delete;

  // Inserts a snapshot into the in-memory LRU cache only (no disk I/O).
  void put_memory(const SnapshotCompatKey& compat,
                  std::shared_ptr<const PrefixStateBlob> blob);

  // Inserts into the in-memory LRU cache and enqueues an asynchronous atomic
  // write to snap_dir (if configured). Never blocks TTFT: if the pending write
  // queue is full, the oldest pending item is dropped.
  // Returns true if queued for disk persistence, false if memory-only or invalid.
  bool enqueue_save(const SnapshotCompatKey& compat,
                    std::shared_ptr<const PrefixStateBlob> blob);

  // Blocks until all currently queued async disk saves have completed and been
  // fsync'd + atomically renamed.
  void flush();

  // Evicts all in-memory LRU entries (does not delete on-disk .bfsnap files).
  void clear_memory();

  // Finds the longest valid cached prefix matching prompt_tokens[0..prompt_len).
  //
  // By default (allow_exact_len = false), strictly requires matched_tokens < prompt_len
  // so that at least 1 trailing prompt token remains to run forward and produce next-token
  // logits. Set allow_exact_len = true to permit matched_tokens == prompt_len.
  //
  // Security & integrity guarantees on disk restore:
  // - Rejects symlinks (O_NOFOLLOW), non-regular files, and truncated/oversized files
  // - Validates magic, version, compat_digest, overflow-checked section bounds
  // - Verifies exact memcmp of all matched tokens against prompt_tokens
  // - Verifies 64-bit payload checksum (when verify_crc_on_load is enabled)
  bool find_longest_match(const SnapshotCompatKey& compat,
                          const int32_t* prompt_tokens,
                          int32_t prompt_len,
                          int32_t min_match_tokens,
                          RestoredView& out,
                          bool allow_exact_len = false) const;

  StoreStats stats() const;
  const PrefixSnapshotOptions& options() const noexcept { return opts_; }

 private:
  struct MemEntry {
    SnapshotCompatKey compat;
    uint64_t prefix_hash = 0;
    size_t bytes = 0;
    std::shared_ptr<const PrefixStateBlob> blob;
  };

  struct SaveJob {
    SnapshotCompatKey compat;
    std::shared_ptr<const PrefixStateBlob> blob;
  };

  void reap_stale_tmp_files();
  void writer_loop();
  bool write_snapshot_file(const SnapshotCompatKey& compat,
                           const PrefixStateBlob& blob,
                           std::string& final_path_out);
  void enforce_disk_quota(const std::string& keep_path);

  PrefixSnapshotOptions opts_;

  // In-memory LRU state (front = MRU, back = LRU).
  mutable std::mutex mem_mu_;
  mutable std::list<MemEntry> mem_lru_;
  mutable size_t mem_bytes_ = 0;

  // Async background persistence state.
  std::mutex writer_mu_;
  std::condition_variable writer_cv_;
  std::condition_variable flush_cv_;
  std::deque<SaveJob> save_queue_;
  bool writer_busy_ = false;
  bool stop_writer_ = false;
  std::thread writer_thread_;

  std::atomic<uint64_t> tmp_seq_{0};
  std::atomic<uint64_t> saves_completed_{0};
  std::atomic<uint64_t> saves_dropped_{0};
  std::atomic<uint64_t> saves_failed_{0};
  std::atomic<uint64_t> disk_evictions_{0};
};

}  // namespace bf
