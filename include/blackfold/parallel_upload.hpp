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

// One BF16 or MXFP8 matrix [n, k] quantized on device to ModelOpt NVFP4
// (bf::qwen4::launch_quantize_nvfp4_bf16 / _mxfp8).  The FP32 global scale
// amax / (448 * 6) (1 when the matrix is all zero) is computed over the whole matrix before any
// strip is quantized and written to *out_global_scale (host memory).
// BF16 needs k % 16 == 0, MXFP8 k % 32 == 0.
struct Nvfp4QuantJob {
  bool is_mxfp8 = false;               // false = BF16 host_src, true = MXFP8 host_src + host_scale
  const void* host_src = nullptr;      // BF16 [n, k] or F8_E4M3 [n, k]
  const uint8_t* host_scale = nullptr; // MXFP8 UE8M0 [n, k/32] (null when !is_mxfp8)
  uint8_t* dev_q = nullptr;            // NVFP4 U8 [n, k/2]
  uint8_t* dev_scale = nullptr;        // E4M3 [n, k/16]
  float* out_global_scale = nullptr;   // host pointer receiving computed FP32 global_scale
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

  // num_threads <= 0 selects 8, then clamps to [1, 32].
  // chunk_bytes == 0 selects 16 MiB (8 MiB when num_threads > 16 to cap total staging <= 256 MiB).
  bool init(int num_threads, size_t chunk_bytes, std::string& err);

  // Splits every job into half-buffer stripes and copies them on all worker streams.
  bool upload_batch(const std::vector<UploadJob>& jobs, std::string& err);

  // Uploads BF16 and launches bf::qwen4::launch_quantize_w8a16 per worker stream.
  // Matrices taller than the device stage are sliced along rows (W8A16 is per-row).
  bool upload_and_quantize_w8a16_batch(const std::vector<QuantJob>& jobs, std::string& err);

  // Two passes over the worker pool: (1) per-strip max |w| on the CPU workers (exact, so the
  // result equals launch_amax_bf16 / launch_amax_mxfp8), reduced per job into the global scale;
  // (2) row strips uploaded through the pinned / device staging buffers and quantized with
  // launch_quantize_nvfp4_* on each worker stream (no full-size device temporary).
  bool upload_and_quantize_nvfp4_batch(const std::vector<Nvfp4QuantJob>& jobs, std::string& err);

  void shutdown();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf
