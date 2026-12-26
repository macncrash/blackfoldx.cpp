#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "blackfold/dsv41_config.hpp"

namespace bf::dsv41 {

// Disk-backed Engram lookup for DeepSeek-V4.1 (layers 1 and 14):
// Computes n-gram row hashes using kit/engram.json + dsv41_token_map.json, reads this rank's
// 12 hash columns per token from local NVMe safetensors via O_DIRECT multi-threaded pread pool,
// and decodes FP8 E4M3 * 2^(E8M0 - 127) -> BF16 [n_rows, 12 * 256].
class Dsv41Engram {
 public:
  Dsv41Engram();
  ~Dsv41Engram();
  Dsv41Engram(const Dsv41Engram&) = delete;
  Dsv41Engram& operator=(const Dsv41Engram&) = delete;

  bool init(const Dsv41Config& cfg, const Dsv41Split& split, const std::string& kit_dir,
            const std::string& engram_dir, const std::string& token_map_path, std::string& err);
  void shutdown();
  bool is_ready() const;

  // Fetches BF16 Engram rows for `seq_ids[start .. start + n - 1]` for `layer_idx` (1 or 14)
  // into `out_bf16` (size n * cols_per_rank * head_dim uint16_t).
  bool fetch_rows(int layer_idx, const int32_t* seq_ids, size_t seq_len, size_t start, size_t n,
                  std::vector<uint16_t>& out_bf16, std::string& err);

  // Zero-copy variant: decodes FP8->BF16 directly into caller-owned buffer `dst_bf16`
  // (e.g., pinned host memory) of capacity `dst_cap` uint16_t elements, writing `out_elems`.
  bool fetch_rows_into(int layer_idx, const int32_t* seq_ids, size_t seq_len, size_t start,
                       size_t n, uint16_t* dst_bf16, size_t dst_cap, size_t& out_elems,
                       std::string& err);

  // Batched variant for multi-slot continuous batching: fetches `n` independent rows whose
  // recent n-gram windows are packed into `tails[r * ngram + shift]` (token at `pos[r] - shift`,
  // or -1 if `pos[r] < shift`). All `n` rows are deduplicated and submitted in one io_uring batch.
  bool fetch_batch_rows(int layer_idx, const int32_t* tails, const int64_t* positions, size_t n,
                        std::vector<uint16_t>& out_bf16, std::string& err);

  // Zero-copy batched variant: decodes directly into caller-owned `dst_bf16`.
  bool fetch_batch_rows_into(int layer_idx, const int32_t* tails, const int64_t* positions,
                             size_t n, uint16_t* dst_bf16, size_t dst_cap, size_t& out_elems,
                             std::string& err);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf::dsv41
