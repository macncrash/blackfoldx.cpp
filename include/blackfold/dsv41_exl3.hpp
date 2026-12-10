#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "blackfold/dsv41_rank_cache.hpp"

struct CUstream_st;

namespace bf::dsv41 {

using Stream = CUstream_st*;

enum class Exl3DType : int { F16 = 0, BF16 = 1, F32 = 2 };

struct Exl3RotOut {
  uint64_t suh = 0;
  uint64_t xh = 0;
  int64_t ldr = 0;
  uint32_t off = 0;
  bool active = false;
};

struct Exl3RopeOut {
  uint64_t cos = 0;
  uint64_t sin = 0;
  uint64_t pos = 0;
  uint32_t hd = 0;
  uint32_t rd = 0;
  bool active = false;
};

struct Exl3Call {
  Dsv41Linear layer;
  uint64_t x = 0;
  int64_t ldx = 0;
  Exl3DType x_dtype = Exl3DType::BF16;
  uint64_t xh = 0;
  uint64_t y = 0;
  int64_t ldy = 0;
  Exl3DType y_dtype = Exl3DType::BF16;
  uint64_t counters = 0;
  Exl3RotOut rot;
  Exl3RopeOut rope;
};

struct Exl3PromptScratch {
  size_t rows = 0;
  size_t slots = 0;
  uint64_t xg = 0;
  uint64_t xu = 0;
  uint64_t xd = 0;
  uint64_t z = 0;
  uint64_t no_y = 0;
  uint64_t ids = 0;
  uint64_t count = 0;
  uint64_t counts = 0;
  uint64_t members = 0;
  uint64_t work_gu = 0;
  uint64_t work_d = 0;

  static size_t prompt_z_floats(size_t d, size_t inter) {
    return std::max(2 * inter + d / 2, d);
  }
  static size_t list_len(size_t p, size_t maxu, size_t blk_rows) {
    return (p + maxu * (blk_rows - 1)) / blk_rows;
  }
  static size_t member_stride(size_t r) {
    return std::max<size_t>(32, ((r + 31) / 32) * 32);
  }
};

struct Exl3DecodeScratch {
  size_t rows = 0;
  size_t slots = 0;
  uint64_t xg = 0;
  uint64_t xu = 0;
  uint64_t xd = 0;
  uint64_t z = 0;
  uint64_t y = 0;
  uint64_t cnt_gu = 0;
  uint64_t cnt_d = 0;
  uint64_t epoch = 0;
  uint64_t ready = 0;
  uint64_t ready_cnt = 0;
  uint64_t ids = 0;
  uint64_t count = 0;
  uint64_t members = 0;
};

// Loads Apache-2.0 SM121 EXL3 cubins (linear.cubin, linear_grouped.cubin, experts.cubin,
// experts_cb.cubin) via CUDA Driver API + ELF64 symbol scanner.
class Dsv41Exl3Kernels {
 public:
  Dsv41Exl3Kernels();
  ~Dsv41Exl3Kernels();
  Dsv41Exl3Kernels(const Dsv41Exl3Kernels&) = delete;
  Dsv41Exl3Kernels& operator=(const Dsv41Exl3Kernels&) = delete;

  bool load(const std::string& kit_dir, std::string& err);
  void unload();

  // Compute plan (sk, wk) and required z_floats for grouped EXL3 linears
  static std::pair<uint32_t, uint32_t> linear_plan(size_t k, size_t n);
  static size_t linear_z_floats(const std::vector<Dsv41Linear>& layers, size_t m);

  // Grouped decode EXL3 linears (1..128 rows)
  bool rot_many(Stream stream, const Exl3Call* calls, size_t ncalls, size_t m, bool pdl,
                std::string& err) const;
  bool glinear(Stream stream, const Exl3Call* calls, size_t ncalls, size_t m, uint64_t z, bool pdl,
               bool discard, std::string& err) const;

  // Prefill EXL3 linear helpers (>128 rows): rot_in + unpack -> Triton Hadamard GEMM
  bool rot_in(Stream stream, uint64_t x, Exl3DType x_dtype, size_t ldx, uint64_t suh, uint64_t xh,
              size_t m, size_t kdim, std::string& err) const;
  bool unpack(Stream stream, const Dsv41Linear& l, uint64_t w_fp16_out, std::string& err) const;

  // Routed + shared EXL3 MoE experts
  bool experts_prompt(Stream stream, const Dsv41Experts& ex, const Exl3PromptScratch& sc,
                      uint64_t x, size_t x_stride, uint64_t pick, uint64_t wts, uint64_t out,
                      size_t r, float swiglu_limit, std::string& err) const;
  bool experts_decode(Stream stream, const Dsv41Experts& ex, const Exl3DecodeScratch& sc,
                      uint64_t x, size_t x_stride, uint64_t pick, uint64_t wts, uint64_t out,
                      size_t r, float swiglu_limit, std::string& err) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf::dsv41
