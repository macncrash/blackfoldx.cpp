#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "blackfold/dsv41_config.hpp"

namespace bf::dsv41 {

struct Dsv41Linear {
  uint64_t words = 0;   // EXL3 strips, or native FP8 [N, K] / BF16 [N, K]
  uint64_t scales = 0;  // native FP8 F8_E8M0 [N/32, K/32]
  uint64_t suh = 0;     // fp16 [K] (EXL3 only)
  uint64_t svh = 0;     // fp16 [N] (EXL3 only)
  uint32_t k = 0;
  uint32_t n = 0;
  uint32_t k2 = 0;
  uint32_t plan_n = 0;
  uint8_t fmt = 0;          // 0 = EXL3, 1 = FP8_32x32_UE8M0, 2 = BF16
  uint64_t fp4_words = 0;   // optional decode-FP4 shadow: E2M1 packed [N, K/2] (0.5 B/elem)
  uint64_t fp4_scales = 0;  // optional decode-FP4 shadow: __half 1x32 scales [N, K/32] (4.5 bpw)
  uint64_t pf4_words = 0;    // optional prefill-FP4 shadow: H_32-rotated E2M1 packed [N, K/2] (0.5 B/elem)
  uint64_t pf4_scales = 0;   // optional prefill-FP4 shadow: UE8M0 1x32 scales [N, K/32] (4.25 bpw)
  uint64_t nvfp4_words = 0;  // optional cuBLASLt NVFP4 shadow: E2M1 packed [N, K/2] (0.5 B/elem)
  uint64_t nvfp4_scales = 0; // optional cuBLASLt NVFP4 shadow: 128x4-swizzled UE4M3 1x16 scales (4.5 bpw)
  bool present() const { return words != 0; }
  bool is_native() const { return fmt != 0; }
};

struct Dsv41Experts {
  uint64_t trellis = 0;
  uint64_t gate_ptr = 0;
  uint64_t up_ptr = 0;
  uint64_t down_ptr = 0;
  uint64_t gate_k2 = 0;
  uint64_t up_k2 = 0;
  uint64_t down_k2 = 0;
  uint64_t suh_g = 0;
  uint64_t suh_u = 0;
  uint64_t svh_g = 0;
  uint64_t svh_u = 0;
  uint64_t suh_d = 0;
  uint64_t svh_d = 0;
  uint32_t count = 0;   // routed + 1 shared
  uint32_t dims = 0;    // hidden (5120)
  uint32_t width = 0;   // per-rank intermediate (1152)
  uint32_t k2_gu[2]{0, 0};
  uint32_t k2_d[2]{0, 0};
  uint32_t down_k = 0;
  uint32_t down_n = 0;
  uint64_t shared_gate[2]{0, 0};
  uint64_t shared_up[2]{0, 0};
  uint64_t shared_down[2]{0, 0};
  // Native lossless MXFP4 routed experts + FP8 32x32 shared expert:
  bool is_native = false;
  uint64_t mxfp4_w1 = 0;  // [E_routed, width, dims/2] I8
  uint64_t mxfp4_s1 = 0;  // [E_routed, width, dims/32] F8_E8M0
  uint64_t mxfp4_w3 = 0;  // [E_routed, width, dims/2] I8
  uint64_t mxfp4_s3 = 0;  // [E_routed, width, dims/32] F8_E8M0
  uint64_t mxfp4_w2 = 0;  // [E_routed, dims, width/2] I8
  uint64_t mxfp4_s2 = 0;  // [E_routed, dims, width/32] F8_E8M0
  Dsv41Linear sh_w1;
  Dsv41Linear sh_w3;
  Dsv41Linear sh_w2;
};

struct Dsv41LayerWeights {
  uint32_t idx = 0;
  uint8_t ratio = 0;
  uint64_t hc_attn[3]{0, 0, 0};  // fn [24, 4*D] f32, scale [3], base [24]
  uint64_t hc_ffn[3]{0, 0, 0};
  uint64_t attn_norm = 0;
  uint64_t ffn_norm = 0;
  Dsv41Linear wq_a;
  uint64_t q_norm = 0;
  Dsv41Linear wq_b;
  Dsv41Linear wkv;
  uint64_t kv_norm = 0;
  uint64_t sink = 0;          // [32] f32
  Dsv41Linear wo_a[4];        // 4 groups per rank
  uint32_t groups = 4;
  Dsv41Linear wo_b;
  Dsv41Linear comp_wkv;
  Dsv41Linear comp_wgate;
  uint64_t comp_norm = 0;
  Dsv41Linear idx_wq_b;
  uint64_t idx_proj = 0;      // [32, D] f32
  uint64_t idx_proj_h = 0;    // [32, D] f16
  Dsv41Linear idx_wk;
  uint64_t idx_k_norm = 0;
  uint64_t gate_w = 0;        // [E, D] f16
  uint64_t gate_b = 0;        // [E] f32
  Dsv41Experts experts;
  Dsv41Linear engram_wkv;
  uint64_t engram_qk = 0;     // [hc, D] f32 (q_weight * k_weight)
};

struct Dsv41DSparkWeights {
  std::vector<Dsv41LayerWeights> blocks;
  Dsv41Linear main_proj;
  uint64_t main_norm = 0;
  uint64_t norm = 0;
  uint64_t markov_embed = 0;
  uint64_t markov_head = 0;
  uint64_t conf = 0;
  bool present() const { return !blocks.empty(); }
};

struct Dsv41Weights {
  bool is_native = false;  // true for lossless TFDSMX01 (MXFP4 + FP8 32x32 + BF16)
  uint64_t embed = 0;
  uint64_t norm = 0;
  Dsv41Linear head;
  int vocab_lo = 0;
  int vocab_hi = 0;
  std::vector<Dsv41LayerWeights> layers;
  Dsv41DSparkWeights dspark;

  std::vector<void*> device_allocs;
  uint64_t total_bytes = 0;

  ~Dsv41Weights();
  Dsv41Weights() = default;
  Dsv41Weights(const Dsv41Weights&) = delete;
  Dsv41Weights& operator=(const Dsv41Weights&) = delete;
  void free_all();
};

// Loads rank `split.rank` of `split.world` directly from `cache_dir/rank{r}of{w}-*.bin`
// into CUDA device memory with O_DIRECT whole-span reads and strips() transform.
bool load_dsv41_weights(const std::string& cache_dir, const Dsv41Config& cfg,
                        const Dsv41Split& split, bool load_dspark, Dsv41Weights& out,
                        std::string& err);

}  // namespace bf::dsv41
