// Multi-threaded pinned-staging H2D uploader.
// Never cudaHostRegister's file-backed mmap (cudaErrorNotSupported on GB10).
// Each worker owns a non-blocking stream and 2 x (chunk_bytes/2) pinned buffers
// so a large tensor is striped across all streams while memcpy overlaps DMA.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bf {

struct UploadJob {
  const void* host_src = nullptr;
  void* dev_dst = nullptr;
  size_t bytes = 0;
};

// One BF16 matrix [n, k] quantized on device to W8A16 (q[n, k] i8, row_scale[n] f32).
struct QuantJob {
  const void* bf16_host_src = nullptr;
  int8_t* dev_q = nullptr;
  float* dev_row_scale = nullptr;
  int n = 0;
  int k = 0;
};

class ParallelUploader {
 public:
  ParallelUploader();
  ~ParallelUploader();
  ParallelUploader(ParallelUploader&&) noexcept;
  ParallelUploader& operator=(ParallelUploader&&) noexcept;
  ParallelUploader(const ParallelUploader&) = delete;
  ParallelUploader& operator=(const ParallelUploader&) = delete;

  // num_threads <= 0 selects 8, then clamps to [1, 16].
  // chunk_bytes == 0 selects 16 MiB (2 x 8 MiB double buffers per worker).
  bool init(int num_threads, size_t chunk_bytes, std::string& err);

  // Splits every job into half-buffer stripes and copies them on all worker streams.
  bool upload_batch(const std::vector<UploadJob>& jobs, std::string& err);

  // Uploads BF16 and launches bf::qwen4::launch_quantize_w8a16 per worker stream.
  // Matrices taller than the device stage are sliced along rows (W8A16 is per-row).
  bool upload_and_quantize_w8a16_batch(const std::vector<QuantJob>& jobs, std::string& err);

  void shutdown();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf
