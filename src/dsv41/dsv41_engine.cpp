#include "blackfold/dsv41_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "blackfold/dsv41_aot.hpp"
#include "blackfold/dsv41_engram.hpp"
#include "blackfold/dsv41_exl3.hpp"
#include "blackfold/dsv41_mxfp4.hpp"
#include "blackfold/dsv41_ops.hpp"
#include "blackfold/dsv41_rank_cache.hpp"
#include "blackfold/dsv41_rdma.hpp"
#include "blackfold/dsv41_tri.hpp"
#include "blackfold/dual_sam.hpp"
#include "blackfold/host_resources.hpp"
#include "blackfold/kv_prefix_cache.hpp"
#include "blackfold/safetensors.hpp"

#ifdef BLACKFOLD_HAS_CUDA
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#endif

namespace bf::dsv41 {

namespace {

constexpr size_t kChunkRows = 16384;
constexpr size_t kRingExtra = 16;
constexpr size_t kRawRows = 64;
constexpr size_t kRoundMaxRows = 48;
constexpr size_t kBucketMin = 1024;
constexpr size_t kKeyElems = size_t(1) << 24;
constexpr size_t kPrunedRows = 512;
constexpr size_t kExactRows = 64;
constexpr size_t kMaxDraftStages = 4;
constexpr size_t kMaxDraftBlock = 15;
constexpr size_t kMaxDraftBatch = 8;
constexpr size_t kPickPad = 16;
static_assert(kMaxDraftBlock < kRingExtra, "kMaxDraftBlock must stay strictly below kRingExtra");
static_assert(kMaxDraftBlock <= kPickPad, "kMaxDraftBlock must fit within kPickPad");
static_assert(1 + kMaxDraftBlock <= kRoundMaxRows,
              "single-slot spec verify must fit in kRoundMaxRows");
constexpr size_t kBlasWorkspaceBytes = 32ull << 20;

// 256 frequent tokens cached for DSpark Markov loop (MIT, ExLlamaV3 calibration ranking).
constexpr int64_t kMarkovCachedTokens[256] = {
    14,   201,   270,   223,    16,     361,   528,   304,   294,   65,    305,    260,  438,   295,   344,   18,
    5230, 775,   1823,  28,     603,    362,   2280,  1137,  855,   29617, 271,    262,  339,   19,    343,   71315,
    1313, 905,   90,    582,    4,      682,   11,    66,    396,   366,   554,    21,   1507,  20,    412,   455,
    418,  1281,  10,    469,    3395,   1354,  290,   9,     513,   85,    377,    15,   30,    2366,  989,   3730,
    566,  32,    944,   31,     6248,   477,   436,   13,    12,    6666,  515,    1351, 877,   538,   200,   22,
    9952, 426,   411,   30781,  818,    1445,  13969, 17,    3682,  26,    93352,  23,   25,    29,    28029, 848,
    7854, 982,   69,    106130, 24,     6013,  759,   80,    61311, 1341,  67,     1018, 868,   734,   5832,  61,
    5,    4245,  4181,  509,    3,      2672,  1760,  27,    440,   46,    1915,   565,  1922,  33,    2272,  4216,
    63,   835,   1990,  26702,  588,    13587, 72,    28381, 2329,  1162,  116230, 7515, 70,    15136, 3964,  671,
    329,  1492,  267,   71,     778,    12006, 769,   1505,  611,   5395,  1718,   1698, 2852,  3006,  37,    68,
    4099, 15156, 7302,  87,     6407,   710,   2704,  3390,  1393,  1142,  342,    1082, 1780,  369,   345,   5224,
    979,  510,   11853, 84,     504,    17239, 47825, 1347,  3104,  50928, 5538,   2052, 13755, 6107,  334,   2606,
    3816, 3608,  834,   764,    105366, 790,   75,    754,   915,   56,    1117,   2613, 1017,  16617, 643,   47058,
    4941, 2292,  35,    990,    2310,   4757,  1178,  26495, 2161,  14235, 8201,   940,  1353,  16153, 10993, 9000,
    82,   58,    18691, 91,     36,     442,   20038, 1647,  79,    875,   1257,   86,   12124, 3316,  4731,  3767,
    792,  14239, 1009,  579,    6723,   53,    52,    11493, 793,   94,    29611,  8567, 2296,  782,   9405,  881,
};

constexpr double kRoundMs[kMaxDraftBlock + 1] = {
    13.40, 15.80, 17.40, 18.90, 20.30, 21.50, 22.70, 23.90,
    25.30, 26.80, 28.20, 29.60, 31.00, 32.40, 33.80, 35.20,
};
constexpr double kDraftMs = 1.85;

inline double est_batch_verify_ms(size_t r) {
  if (r <= 1) return 14.2;
  // Calibrated to GB10 Wave BJ/BL verify(R) curve with relative-weight OEA.
  return 14.2 + 2.95 * std::pow(static_cast<double>(r - 1), 0.78);
}

size_t choose_k_single(const float* conf, size_t kmax, double conf_pow = 1.0) {
  const size_t limit = std::min<size_t>(kmax, kMaxDraftBlock);
  size_t best = 0;
  double best_v = -1.0;
  double surv = 1.0;
  double exp_toks = 1.0;
  for (size_t kk = 0; kk <= limit; ++kk) {
    if (kk > 0) {
      double p = 1.0 / (1.0 + std::exp(-static_cast<double>(conf[kk - 1])));
      if (conf_pow != 1.0) p = std::pow(p, conf_pow);
      surv *= p;
      exp_toks += surv;
    }
    const double draft_ms = (kk <= 7) ? kDraftMs : (kDraftMs + 0.22 * static_cast<double>(kk - 7));
    const double v = exp_toks / (kRoundMs[kk] + draft_ms);
    if (v > best_v) {
      best = kk;
      best_v = v;
    }
  }
  return best;
}

size_t choose_k_batched(const float* conf, size_t kmax, size_t B) {
  if (kmax == 0) return 0;
  if (B <= 1) return choose_k_single(conf, kmax);
  double verify_ms = 0.0;
  double row_ms = 0.0;
  double draft_ms = kDraftMs;
  if (B == 2) {
    verify_ms = 34.5;
    row_ms = 3.2;
    draft_ms = kDraftMs;
  } else if (B <= 4) {
    verify_ms = 42.0;
    row_ms = 4.8;
    draft_ms = kDraftMs;
  } else if (B <= 8) {
    verify_ms = 56.0;
    row_ms = 6.2;
    draft_ms = kDraftMs;
  } else {
    verify_ms = 56.0 + 3.5 * static_cast<double>(B - 8);
    row_ms = 6.2 + 0.5 * static_cast<double>(B - 8);
    draft_ms = static_cast<double>((B + kMaxDraftBatch - 1) / kMaxDraftBatch) * kDraftMs;
  }
  const size_t limit = std::min<size_t>(kmax, kMaxDraftBlock);
  size_t best = 0;
  double best_v = 1.0 / verify_ms;  // kk == 0: 1-token unspeculated verify baseline
  double surv = 1.0;
  double exp_toks = 1.0;
  for (size_t kk = 1; kk <= limit; ++kk) {
    surv *= 1.0 / (1.0 + std::exp(-static_cast<double>(conf[kk - 1])));
    exp_toks += surv;
    const double v = exp_toks / (verify_ms + draft_ms + static_cast<double>(kk) * row_ms);
    if (v > best_v) {
      best = kk;
      best_v = v;
    }
  }
  return best;
}

size_t bucket_for(size_t n, size_t cap) {
  size_t b = kBucketMin;
  while (b < n) b *= 2;
  return std::min(b, std::max(cap, kBucketMin));
}

float attn_scale(size_t hd) { return static_cast<float>(std::pow(static_cast<double>(hd), -0.5)); }
float index_scale(size_t id, size_t ih) {
  return static_cast<float>(std::pow(static_cast<double>(id), -0.5) *
                            std::pow(static_cast<double>(ih), -0.5));
}

void build_hadamard_bf16(uint16_t out[128 * 128]) {
  for (size_t i = 0; i < 128; ++i) {
    for (size_t j = 0; j < 128; ++j) {
      out[i * 128 + j] = (__builtin_popcountll(i & j) & 1) ? 0xbf80u : 0x3f80u;
    }
  }
}

inline int64_t div_floor(int64_t a, int64_t b) {
  int64_t q = a / b;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) --q;
  return q;
}
inline int64_t mod_pos(int64_t a, int64_t b) {
  int64_t r = a % b;
  return (r < 0) ? (r + b) : r;
}

// Lockstep protocol opcodes between Rank 0 and Followers
enum : uint32_t {
  kCmdFillPrompt = 1,
  kCmdVerifyRound = 2,
  kCmdDraftPass = 3,
  kCmdShutdown = 4,
  kCmdDumpHiddens = 5,
  kCmdBeginPrefillSlot = 6,
  kCmdStepPrefillSlot = 7,
  kCmdBatchDecode = 8,
  kCmdVerifySlot = 9,
  kCmdEvalPromptLogprobs = 10,
  kCmdDraftBatch = 11,
  kCmdBatchSpecVerify = 12,
  kCmdPrefillShortBatch = 13,
  kCmdVerifyTreeSlot = 15,
  kCmdCommitAltKv = 16,
  kCmdFillPromptMm = 17,
};

struct ByteBuf {
  std::vector<uint8_t> data;
  template <typename T>
  void put(const T& v) {
    const size_t off = data.size();
    data.resize(off + sizeof(T));
    std::memcpy(data.data() + off, &v, sizeof(T));
  }
  void put_bytes(const void* p, size_t n) {
    const size_t off = data.size();
    data.resize(off + n);
    if (n) std::memcpy(data.data() + off, p, n);
  }
};

struct ByteReader {
  const uint8_t* p = nullptr;
  size_t len = 0;
  size_t off = 0;
  template <typename T>
  bool get(T& out) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&out, p + off, sizeof(T));
    off += sizeof(T);
    return true;
  }
  bool get_bytes(void* out, size_t n) {
    if (off + n > len) return false;
    if (n) std::memcpy(out, p + off, n);
    off += n;
    return true;
  }
};

}  // namespace

#ifdef BLACKFOLD_HAS_CUDA

namespace {

class DevArena {
 public:
  ~DevArena() { free_all(); }

  uint64_t take(size_t bytes, std::string& err) {
    if (bytes == 0) bytes = 256;
    const size_t aligned = (bytes + 255ull) & ~255ull;
    constexpr size_t kOwn = 64ull << 20;
    constexpr size_t kBlock = 256ull << 20;
    if (aligned >= kOwn) {
      void* p = nullptr;
      if (cudaMalloc(&p, aligned) != cudaSuccess) {
        err = "cudaMalloc(" + std::to_string(aligned) + ") failed";
        return 0;
      }
      blocks_.push_back({p, aligned});
      used_ += aligned;
      return reinterpret_cast<uint64_t>(p);
    }
    const size_t at = (cur_off_ + 255ull) & ~255ull;
    if (!cur_ptr_ || at + aligned > cur_len_) {
      void* p = nullptr;
      if (cudaMalloc(&p, kBlock) != cudaSuccess) {
        err = "cudaMalloc(256MiB arena block) failed";
        return 0;
      }
      blocks_.push_back({p, kBlock});
      cur_ptr_ = reinterpret_cast<uint64_t>(p);
      cur_len_ = kBlock;
      cur_off_ = aligned;
      used_ += aligned;
      return cur_ptr_;
    }
    cur_off_ = at + aligned;
    used_ += aligned;
    return cur_ptr_ + at;
  }

  void free_all() {
    for (auto& b : blocks_) {
      if (b.ptr) cudaFree(b.ptr);
    }
    blocks_.clear();
    cur_ptr_ = 0;
    cur_len_ = 0;
    cur_off_ = 0;
    used_ = 0;
  }

  size_t used_bytes() const { return used_; }

 private:
  struct Block {
    void* ptr = nullptr;
    size_t len = 0;
  };
  std::vector<Block> blocks_;
  uint64_t cur_ptr_ = 0;
  size_t cur_len_ = 0;
  size_t cur_off_ = 0;
  size_t used_ = 0;
};

struct RopePair {
  uint64_t cos = 0;
  uint64_t sin = 0;
};

struct PromptShared {
  int kv_layer = -1;
  int kk = -1;
  bool pool = false;
  bool vis_valid = false;
  size_t vis_start = 0;
  size_t vis_n = 0;
  size_t vis_r = 0;
  int vis_slot = 0;
};

enum GlueIdx : size_t {
  kWslot = 0,
  kWbase = 1,
  kCbase1 = 2,
  kCtarget1 = 3,
  kGpos1 = 4,
  kVis1 = 5,
  kCbase2 = 6,
  kCtarget2 = 7,
  kGpos2 = 8,
  kVis2 = 9,
  kRslot = 10,
  kGi = 11,
  kGlueCount = 13,  // gi takes 2 rows of max_rows
};

struct RoundCarry {
  uint64_t h = 0;
  uint64_t spare = 0;
  uint64_t pre = 0;
  uint64_t pre_f = 0;
  size_t ntap = 0;
  PromptShared sh;
  size_t kk = 0;
  bool has_cand = false;
  bool has_cblk = false;

  bool operator==(const RoundCarry& o) const {
    return h == o.h && spare == o.spare && pre == o.pre && pre_f == o.pre_f && ntap == o.ntap &&
           sh.kv_layer == o.sh.kv_layer && sh.kk == o.sh.kk && sh.pool == o.sh.pool &&
           kk == o.kk && has_cand == o.has_cand && has_cblk == o.has_cblk;
  }
};

struct RoundGraphKey {
  uint32_t rows = 0;
  uint64_t bucket = 0;
  uint32_t stretch = 0;
  bool greedy_argmax = false;
  uint8_t tree_k_alt = 0;
  uint8_t tree_alt_row0 = 0;
  bool is_batched = false;
  uint8_t decode_mode = 2;  // 0=EXACT(DSML/long), 1=THINK, 2=ANSWER
  bool operator<(const RoundGraphKey& o) const {
    if (rows != o.rows) return rows < o.rows;
    if (bucket != o.bucket) return bucket < o.bucket;
    if (stretch != o.stretch) return stretch < o.stretch;
    if (greedy_argmax != o.greedy_argmax) return greedy_argmax < o.greedy_argmax;
    if (tree_k_alt != o.tree_k_alt) return tree_k_alt < o.tree_k_alt;
    if (tree_alt_row0 != o.tree_alt_row0) return tree_alt_row0 < o.tree_alt_row0;
    if (is_batched != o.is_batched) return is_batched < o.is_batched;
    return decode_mode < o.decode_mode;
  }
};

struct RoundGraphEntry {
  cudaGraphExec_t exec = nullptr;
  RoundCarry start;
  RoundCarry end;
};

struct DraftGraphKey {
  uint32_t streams = 0;
  uint32_t steps = 0;
  bool operator<(const DraftGraphKey& o) const {
    if (streams != o.streams) return streams < o.streams;
    return steps < o.steps;
  }
};

// Prompt Chunk scratch buffers
struct ChunkBufs {
  static constexpr size_t kMaxOvBands = 8;
  size_t cap = kChunkRows;
  size_t n = 0;
  size_t start = 0;
  size_t total_seq_len = 0;
  bool pending = false;
  bool pending_bf16 = false;
  bool exact_query_chunk = false;
  bool sp_active = false;
  size_t sp_n = 0;
  size_t sp_r0 = 0;
  size_t sp_rows = 0;
  bool gm_ov_pending = false;
  size_t gm_ov_bands = 0;
  size_t gm_ov_r0[kMaxOvBands]{};
  size_t gm_ov_br[kMaxOvBands]{};

  uint64_t ids = 0, pos = 0, pos0 = 0;
  uint64_t h = 0, h_alt = 0, x = 0, part = 0, part_tc = 0;
  uint64_t pre = 0, pre_a = 0, pre_f = 0, post = 0, comb = 0;
  uint64_t qa = 0, y = 0, qr = 0, q = 0, wsrc = 0, wsrc_f16 = 0, wlo = 0, o = 0, u = 0, pa = 0, ga = 0;
  bool o_is_nvfp4 = false;
  size_t o_nv_rows = 0, o_nv_q4_grp = 0, o_nv_sf_grp = 0;
  uint64_t o_nv_q4 = 0, o_nv_sf = 0;
  uint64_t neg = 0, ring_idx = 0, rslot = 0, pm_ = 0, pl_ = 0, po_ = 0;
  uint64_t kvc = 0, scc = 0, lat = 0, lat2 = 0, ik = 0, groups = 0, gpos = 0, raw_idx = 0;
  uint64_t iq = 0, iq4 = 0, wl = 0, iw = 0, vis = 0, vis_blk = 0;
  size_t iq4_bytes = 0;
  uint64_t keys = 0, score = 0, tmax = 0, cidx = 0, ktop = 0, cidxp = 0;
  size_t max_comp = 0;
  uint64_t pool = 0, bmax = 0, pidx = 0, every = 0;
  size_t pool_ms = 0;
  tri::PrunedBufs pbufs;
  uint64_t logits = 0, pick = 0, wts = 0, pm = 0, gm = 0, gl = 0;
  Exl3PromptScratch xs;
  Exl3DecodeScratch xsd;
  uint64_t eb = 0, ek = 0, ekg = 0, kv = 0;
  uint64_t ws_xh = 0, ws_w = 0, ws_h = 0, blas_ws = 0;
  uint64_t gxh = 0, gz = 0;
  uint64_t taps = 0, head_x = 0, head_l = 0, head_g = 0;
  std::unordered_map<uint64_t, uint64_t> counters;
};

struct CompressedCaches {
  uint64_t comp_codes[kMaxLayers]{};
  uint64_t comp_scales[kMaxLayers]{};
  uint64_t idx_codes[kMaxLayers]{};
  uint64_t idx_scales[kMaxLayers]{};
  uint64_t raw_kv[kMaxLayers]{};
  uint64_t raw_score[kMaxLayers]{};
  size_t cap = 0;
};

struct RoundBufs {
  size_t r = 0;
  size_t bucket = 0;
  size_t kk = 0;
  bool has_cand = false;
  bool has_cblk = false;
  bool is_batched = false;
  uint8_t decode_mode = 2;
  uint8_t tree_k_alt = 0;
  uint8_t tree_alt_row0 = 0;
  uint64_t tree_meta = 0;
  uint64_t alt_commit_layers = 0;
  uint64_t relax_drafts = 0;

  uint64_t glue = 0, inputs = 0, ids = 0, pos = 0, zero = 0;
  uint64_t h = 0, h_alt = 0, x = 0, part = 0, part_tc = 0;
  uint64_t pre = 0, pre_a = 0, pre_f = 0, post = 0, comb = 0;
  uint64_t qa = 0, ykv = 0, ckv = 0, cgate = 0, qr = 0, kout = 0, xhq = 0;
  uint64_t q = 0, iq = 0, iq4 = 0, iw = 0;
  uint64_t keys = 0, score = 0, cand = 0, bmax = 0, pidx = 0, cblk = 0, cidx = 0, ktop = 0, tmax = 0;
  tri::PrunedBufs pbufs;
  uint64_t kvg = 0, sg = 0, lat2 = 0, lat = 0, ikp = 0, ik = 0;
  uint64_t o = 0, pm_ = 0, pl_ = 0, po_ = 0, xhwo = 0, xb = 0, u = 0, pa = 0, ga = 0;
  uint64_t gl = 0, pick = 0, mw = 0, pm = 0, gm = 0;
  uint64_t e_in = 0, ek = 0, ekg = 0, ekv = 0;
  uint64_t xc = 0, hl = 0, hg = 0, logits = 0, taps = 0;
  std::vector<uint64_t> wo_suh;

  cudaStream_t side_stream = nullptr;
  cudaEvent_t fork_ev = nullptr;
  cudaEvent_t join_ev = nullptr;
  bool side_out = false;

  cudaStream_t pf_stream = nullptr;
  cudaEvent_t pf_fork_ev = nullptr;
  cudaEvent_t pf_join_ev = nullptr;
  bool pf_out = false;

  uint64_t g(GlueIdx k) const { return glue + static_cast<uint64_t>(k) * kRoundMaxRows * 8ull; }
};

struct DraftPoolBufs {
  uint64_t rings[kMaxDraftStages]{};
  size_t stages = 0;
  size_t ring = 0;
  size_t hd = 0;
  size_t absorbed = 0;
};

struct DrafterBufs {
  size_t n = 5;
  int64_t noise = 128799;
  size_t topk = 3;
  size_t slots_moe = 4;
  size_t taps_w = 0;
  size_t max_rows = 20;  // 4 streams * 5

  uint64_t rows = 0, bidx = 0, wlo = 0;
  uint64_t h = 0, h_alt = 0, x = 0, part = 0, part_tc = 0;
  uint64_t pre = 0, pre_a = 0, pre_f = 0, post = 0, comb = 0;
  uint64_t qa = 0, ykv = 0, qr = 0, xhq = 0, q = 0, kvb = 0;
  uint64_t o = 0, pm_ = 0, pl_ = 0, po_ = 0, u = 0, xb = 0, pa = 0, ga = 0;
  uint64_t gl = 0, xf = 0, pick = 0, mw = 0, pm = 0, gm = 0;
  uint64_t gate_f[kMaxDraftStages]{};
  Exl3DecodeScratch xsd;
  uint64_t xc = 0, xn = 0, local = 0;
  tri::Markov mk;
  tri::MarkovScratch msc;
  uint64_t mg = 0, out = 0;
  uint64_t tree_s1 = 0, tree_s2 = 0, tree_saved_logit = 0, tree_alt_out = 0;
  uint64_t embs = 0, xcf = 0, ef = 0, conf_in = 0, confw = 0, conf = 0;
  uint64_t at = 0, ay = 0, ax = 0, ao = 0, apos = 0, arows = 0;
  uint64_t ak[kMaxDraftStages]{};

  uint64_t row(size_t i) const { return rows + i * max_rows * 8ull; }
};

}  // namespace

struct DeepSeekV41Engine::Impl {
  Dsv41EngineOptions opts;
  Dsv41Config cfg;
  Dsv41Split split;
  bool loaded = false;

  Dsv41Weights w;
  Dsv41AotSet aot;
  Dsv41Exl3Kernels exl3;
  Dsv41NativeKernels native;
  Dsv41Engram engram;
  Dsv41Link link;
  Dsv41MeshLink mesh_link;
  Dsv41RdmaRing rdma;
  uint64_t native_moe_scratch = 0;
  uint64_t native_dr_moe_scratch = 0;
  uint64_t hid_tmp_bf16 = 0;
  uint64_t hid_layers_f32 = 0;
  uint64_t hid_final_f32 = 0;
  uint64_t eval_targets_dev = 0;
  uint64_t eval_lp_dev = 0;
  uint64_t exact_head_g = 0;
  Dsv41Linear head_bf16{};
  Dsv41Linear head_draft{};
  bool dspark_batch_disabled = false;

  cudaStream_t stream = nullptr;
  cudaStream_t comm_stream = nullptr;
  cudaEvent_t ov_comp_ev[ChunkBufs::kMaxOvBands]{};
  cudaEvent_t ov_rdma_ev[ChunkBufs::kMaxOvBands]{};
  cublasHandle_t blas = nullptr;
  DevArena arena;

  RopePair plain_rope;
  RopePair comp_rope;
  void* rope_dev = nullptr;

  ChunkBufs ch;
  CompressedCaches caches;
  std::vector<uint64_t> rings;
  RoundBufs rd;
  DraftPoolBufs dpool;
  DrafterBufs dr;
  uint64_t amax_dev = 0;

  std::vector<uint64_t> hc_attn_bf16;
  std::vector<uint64_t> hc_ffn_bf16;
  std::vector<uint64_t> gate_w_bf16;
  std::vector<Dsv41Linear> gate_fp8;
  std::vector<uint64_t> idx_proj_bf16;

  // Native DeepSeek-V4.1-Flash vision tower (rank 0) + per-layer F32 gate.bias_vl (all ranks).
  Dsv41VisionEncoder vision;
  void* gate_b_vl_arena = nullptr;
  std::vector<uint64_t> gate_b_vl;
  void* mm_embed_dev = nullptr;
  size_t mm_embed_cap = 0;
  void* mm_mask_dev = nullptr;
  size_t mm_mask_cap = 0;

  std::map<RoundGraphKey, RoundGraphEntry> round_graphs;
  std::map<DraftGraphKey, cudaGraphExec_t> draft_graphs;
  std::map<std::pair<uint64_t, uint32_t>, cudaGraphExec_t> absorb_graphs;

  // Reusable host staging (pinned for zero-stall async HtoD/DtoH)
  std::vector<int64_t> host_pos;
  std::vector<int64_t> host_ids64;
  std::vector<uint16_t> engram_buf[2];
  std::vector<uint16_t> engram_dec_buf[2];
  std::vector<float> host_logits;

  int64_t* pin_glue = nullptr;
  int64_t* pin_inputs = nullptr;
  int64_t* pin_ids = nullptr;
  int64_t* pin_pos = nullptr;
  int64_t* pin_vis[2]{nullptr, nullptr};
  cudaEvent_t pin_chunk_ev = nullptr;
  bool pin_chunk_armed = false;
  cudaEvent_t pin_vis_ev[2]{nullptr, nullptr};
  bool pin_vis_armed[2]{false, false};
  size_t pin_chunk_cap = 0;
  uint16_t* pin_engram[2]{nullptr, nullptr};
  size_t pin_engram_elems = 0;
  size_t eng_job_out_elems[2]{0, 0};
  bool eng_job_in_pin[2]{false, false};
  cudaEvent_t eng_upload_ev[2]{nullptr, nullptr};
  bool eng_upload_armed[2]{false, false};
  // Dedicated tiny decode Engram pinned buffers (~0.6 MiB total) so interleaved C4 decode
  // steps never overwrite prefetched prefill chunk Engram buffers in pin_engram[0/1].
  uint16_t* pin_engram_dec[2]{nullptr, nullptr};
  size_t pin_engram_dec_elems = 0;
  size_t eng_dec_out_elems[2]{0, 0};
  bool eng_dec_in_pin[2]{false, false};
  cudaEvent_t eng_dec_upload_ev[2]{nullptr, nullptr};
  bool eng_dec_upload_armed[2]{false, false};
  int64_t* pin_dr_hv = nullptr;
  int64_t* pin_dr_hb = nullptr;
  int64_t* pin_dr_ho = nullptr;
  int64_t* pin_dr_apos = nullptr;
  int64_t* pin_dr_arows = nullptr;
  float* pin_dr_conf = nullptr;
  float* pin_dr_scores = nullptr;
  int64_t* pin_tree_meta = nullptr;
  uint32_t* pin_amax = nullptr;
  int32_t* pin_relax = nullptr;

  // Persistent background Engram prefetch worker (eliminates per-round thread spawns!)
  std::thread eng_thread;
  std::mutex eng_mu;
  std::condition_variable eng_cv_req;
  std::condition_variable eng_cv_done;
  bool eng_stop = false;
  bool eng_has_job = false;
  bool eng_job_done = true;
  bool eng_job_ok = true;
  int eng_job_layer = 0;
  int eng_job_slot = 0;
  bool eng_job_batched = false;
  bool eng_job_use_dec = false;
  const int32_t* eng_job_seq = nullptr;
  size_t eng_job_seq_len = 0;
  size_t eng_job_start = 0;
  size_t eng_job_R = 0;
  std::vector<int32_t> eng_job_tails;
  std::vector<int64_t> eng_job_positions;
  std::string eng_job_err;

  struct PrefillEngramPlan {
    bool in_flight = false;
    bool ready = false;
    int in_flight_seq_slot = -1;
    int in_flight_layer = -1;
    int in_flight_buf_slot = -1;
    size_t in_flight_start = 0;
    size_t in_flight_n = 0;
    int next_seq_slot = -1;
    size_t next_start = 0;
    size_t next_n = 0;
  };
  PrefillEngramPlan pf_eng_persist{};

  size_t dirty_pos = 0;  // tracks highest written cache position for slot 0 (legacy / full-ctx)
  uint32_t max_slots = 1;
  size_t slot_cap = 0;
  int dpool_owner_slot = -1;

  struct PrefixPayload {
    std::vector<uint8_t> rings;     // cfg.layers * (cfg.window + kRingExtra) * cfg.head_dim * 2
    std::vector<uint8_t> raw_kv;    // concatenated (raw_kv, raw_score) for ratio > 1 layers
    std::vector<uint8_t> dpool;     // dpool.stages * dpool.ring * dpool.hd * 2
    size_t dpool_absorbed = 0;
  };
  struct FillPlan {
    uint32_t mode = 0;        // 0 = cold reset, 1 = live in-place, 2 = restore checkpoint,
                              // 3 = exact live terminal-logit hit, 4 = exact ckpt terminal-logit hit
    uint32_t resume_pos = 0;
    uint32_t ckpt_slot = 0;
    uint32_t split_pos = 0;
    uint32_t split_slot = 0;
    uint32_t end_pos = 0;
    uint32_t end_slot = 0;
  };
  struct SlotState {
    bool active = false;
    bool prefilling = false;
    bool exact_head_hit = false;
    std::vector<int32_t> seq;
    size_t prompt_len = 0;
    size_t dirty_pos = 0;
    size_t prefill_replay = 0;
    FillPlan prefill_plan{};
    int sam_cooldown = 0;
    bool sam_indexed = false;
    bool dspark_hot = false;
    size_t answer_full_streak = 0;
    float ema_emit = 3.5f;
    bool in_think = false;
    int dsml_exact_rem = 0;
    bool exact_lock = false;
    size_t answer_start_pos = 0;
    size_t think_tokens = 0;
    size_t think_budget = 0;
    bool think_budget_init = false;
    DpoolSpanState dpool{};
    std::mt19937_64 rng{42};
    uint64_t rng_seed = 42;
    bool rng_seeded = false;
  };
  std::vector<SlotState> slots;
  bf::KvPrefixTracker<PrefixPayload> prefix_cache{4};
  ExactHeadState exact_head;
  PrefixPayload exact_head_ckpt;
  bf::DualSamDrafter dual_sam;  // Rank 0 only; prompt-bounded suffix drafter
  bf::DualSamDrafter gen_sam;   // Rank 0 only; output-history repetition drafter

  static constexpr int32_t kThinkOpenId = 128821;
  static constexpr int32_t kThinkCloseId = 128822;

  static bool is_dsml_token(int32_t tok) {
    return tok == 128825 || tok == 128840 || tok == 128841 || (tok >= 128806 && tok <= 128814);
  }

  static void reset_slot_think(SlotState& st) {
    st.in_think = (!st.seq.empty() && st.seq.back() == kThinkOpenId);
    st.answer_full_streak = 0;
    st.ema_emit = 3.5f;
    st.dsml_exact_rem = 0;
    st.exact_lock = false;
    st.answer_start_pos = st.seq.size();
    st.think_tokens = 0;
    st.think_budget = 0;
    st.think_budget_init = false;
  }

  static void note_slot_tokens(SlotState& st, const std::vector<int32_t>& toks) {
    for (int32_t t : toks) {
      if (t == kThinkOpenId) {
        st.in_think = true;
      } else if (t == kThinkCloseId) {
        st.in_think = false;
        st.answer_start_pos = st.seq.size();
      }
      if (is_dsml_token(t)) {
        st.dsml_exact_rem = 24;
      } else if (st.dsml_exact_rem > 0) {
        --st.dsml_exact_rem;
      }
    }
  }

  static uint8_t slot_decode_mode(const SlotState& st) {
    if (st.dsml_exact_rem > 0) return 0u;  // EXACT top-6 for DSML tags & tool-call headers
    if (st.in_think) return 1u;            // Tuned <think> mode
    return 2u;                             // Fast ANSWER mode outside <think> & DSML headers
  }

  static float relax_margin_cfg() {
    static const float v = [] {
      float def = 1.95f;  // Disclosed B=1 outside-<think> near-max draft acceptance
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RELAX_MARGIN")) {
        char* end = nullptr;
        float p = std::strtof(e, &end);
        if (end && end != e && std::isfinite(p) && p >= 0.0f) def = p;
      }
      return def;
    }();
    return v;
  }

  static float relax_p_min_cfg() {
    static const float v = [] {
      float def = 0.010f;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RELAX_P_MIN")) {
        char* end = nullptr;
        float p = std::strtof(e, &end);
        if (end && end != e && std::isfinite(p) && p >= 0.0f) def = p;
      }
      return def;
    }();
    return v;
  }

  static float relax_ratio_min_cfg() {
    static const float v = [] {
      float def = 0.07f;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RELAX_RATIO_MIN")) {
        char* end = nullptr;
        float p = std::strtof(e, &end);
        if (end && end != e && std::isfinite(p) && p >= 0.0f) def = p;
      }
      return def;
    }();
    return v;
  }

  static float batch_relax_margin_cfg() {
    static const float v = [] {
      float def = 2.00f;  // Batched B>=2 C4/CONC calibrated margin
      if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_RELAX_MARGIN")) {
        char* end = nullptr;
        float p = std::strtof(e, &end);
        if (end && end != e && std::isfinite(p) && p >= 0.0f) def = p;
      }
      return def;
    }();
    return v;
  }

  static float batch_relax_p_min_cfg() {
    static const float v = [] {
      float def = 0.008f;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_RELAX_P_MIN")) {
        char* end = nullptr;
        float p = std::strtof(e, &end);
        if (end && end != e && std::isfinite(p) && p >= 0.0f) def = p;
      }
      return def;
    }();
    return v;
  }

  static float batch_relax_ratio_min_cfg() {
    static const float v = [] {
      float def = 0.05f;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_RELAX_RATIO_MIN")) {
        char* end = nullptr;
        float p = std::strtof(e, &end);
        if (end && end != e && std::isfinite(p) && p >= 0.0f) def = p;
      }
      return def;
    }();
    return v;
  }

  static float think_relax_margin_cfg() {
    static const float v = [] {
      float def = 1.60f;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_RELAX_MARGIN")) {
        char* end = nullptr;
        float p = std::strtof(e, &end);
        if (end && end != e && std::isfinite(p) && p >= 0.0f) def = p;
      }
      return def;
    }();
    return v;
  }

  static float think_relax_p_min_cfg() {
    static const float v = [] {
      float def = 0.022f;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_RELAX_P_MIN")) {
        char* end = nullptr;
        float p = std::strtof(e, &end);
        if (end && end != e && std::isfinite(p) && p >= 0.0f) def = p;
      }
      return def;
    }();
    return v;
  }

  static float think_relax_ratio_min_cfg() {
    static const float v = [] {
      float def = 0.13f;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_RELAX_RATIO_MIN")) {
        char* end = nullptr;
        float p = std::strtof(e, &end);
        if (end && end != e && std::isfinite(p) && p >= 0.0f) def = p;
      }
      return def;
    }();
    return v;
  }

  static float effective_relax_margin(uint8_t decode_mode, bool is_batched) {
    if (decode_mode == 2u) return is_batched ? batch_relax_margin_cfg() : relax_margin_cfg();
    if (decode_mode == 1u) {
      if (is_batched && batch_relax_margin_cfg() > 0.0f) return batch_relax_margin_cfg();
      if (think_relax_margin_cfg() > 0.0f) return think_relax_margin_cfg();
    }
    return 0.0f;
  }

  static float effective_relax_p_min(uint8_t decode_mode, bool is_batched) {
    if (is_batched) return batch_relax_p_min_cfg();
    if (decode_mode == 1u && think_relax_margin_cfg() > 0.0f) {
      return think_relax_p_min_cfg();
    }
    return relax_p_min_cfg();
  }

  static float effective_relax_ratio_min(uint8_t decode_mode, bool is_batched) {
    if (is_batched) return batch_relax_ratio_min_cfg();
    if (decode_mode == 1u && think_relax_margin_cfg() > 0.0f) {
      return think_relax_ratio_min_cfg();
    }
    return relax_ratio_min_cfg();
  }

  static bool has_recent_repeat_4gram(const std::vector<int32_t>& seq, size_t end_pos,
                                      int32_t cand, size_t window = 2048, size_t min_pos = 0) {
    if (end_pos < 3 || end_pos > seq.size()) return false;
    // Also guard against immediate 1-token or 2-token stutter amplification (e.g. "the the", ",000,000").
    if (end_pos >= min_pos + 2 && seq[end_pos - 1] == cand && seq[end_pos - 2] == cand) {
      return true;
    }
    if (end_pos >= min_pos + 4 && seq[end_pos - 2] == seq[end_pos - 4] &&
        seq[end_pos - 1] == seq[end_pos - 3] && cand == seq[end_pos - 2]) {
      return true;
    }
    const int32_t a = seq[end_pos - 3];
    const int32_t b = seq[end_pos - 2];
    const int32_t c = seq[end_pos - 1];
    size_t lo = (end_pos > window + 3) ? (end_pos - window - 3) : 0;
    if (min_pos > lo) lo = min_pos;
    for (size_t i = lo; i + 3 < end_pos; ++i) {
      if (seq[i] == a && seq[i + 1] == b && seq[i + 2] == c && seq[i + 3] == cand) return true;
    }
    return false;
  }

  static bool detect_think_loop(const std::vector<int32_t>& seq, size_t prompt_len) {
    if (seq.size() < prompt_len + 256) return false;
    const size_t gen_len = seq.size() - prompt_len;
    const size_t end = seq.size();
    // 1. Exact 3x consecutive periodic cycle check (period 4..80 tokens).
    const size_t max_p = std::min<size_t>(80, gen_len / 3);
    for (size_t p = 4; p <= max_p; ++p) {
      bool match = true;
      for (size_t i = 1; i <= p; ++i) {
        const int32_t v = seq[end - i];
        if (seq[end - i - p] != v || seq[end - i - 2 * p] != v) {
          match = false;
          break;
        }
      }
      if (match) return true;
    }
    // 2. Repeated 6-gram saturation in the last 320 generated tokens (>= 5 occurrences).
    if (gen_len >= 320) {
      const size_t w0 = end - 320;
      const int32_t t0 = seq[end - 6], t1 = seq[end - 5], t2 = seq[end - 4];
      const int32_t t3 = seq[end - 3], t4 = seq[end - 2], t5 = seq[end - 1];
      int hits = 0;
      for (size_t pos = w0; pos + 6 <= end; ++pos) {
        if (seq[pos] == t0 && seq[pos + 1] == t1 && seq[pos + 2] == t2 &&
            seq[pos + 3] == t3 && seq[pos + 4] == t4 && seq[pos + 5] == t5) {
          if (++hits >= 5) return true;
        }
      }
    }
    return false;
  }

  static bool detect_exact_cycle4(const std::vector<int32_t>& seq, size_t prompt_len) {
    if (seq.size() < prompt_len + 256) return false;
    const size_t gen_len = seq.size() - prompt_len;
    const size_t end = seq.size();
    // Strict 4x back-to-back identical periodic cycle (period 4..80 tokens): zero false positives
    // on normal markdown/lists/JSON while catching runaway sentence repetition loops immediately.
    const size_t max_p = std::min<size_t>(80, gen_len / 4);
    for (size_t p = 4; p <= max_p; ++p) {
      bool match = true;
      for (size_t i = 1; i <= p; ++i) {
        const int32_t v = seq[end - i];
        if (seq[end - i - p] != v || seq[end - i - 2 * p] != v || seq[end - i - 3 * p] != v) {
          match = false;
          break;
        }
      }
      if (match) return true;
    }
    return false;
  }

  void apply_think_guard(SlotState& st, int32_t input_token, int max_steps,
                         const Dsv41GenerateParams& params,
                         std::vector<int32_t>& out_tokens) const {
    static const bool think_guard_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_THINK_GUARD");
      return !e || e[0] != '0';
    }();
    if (!think_guard_on || out_tokens.empty()) return;
    if (!st.in_think) {
      if (!st.exact_lock && detect_exact_cycle4(st.seq, st.prompt_len)) {
        st.exact_lock = true;
      }
      return;
    }
    if (input_token == kThinkCloseId) {
      st.in_think = false;
      return;
    }
    if (!st.think_budget_init) {
      st.think_budget_init = true;
      const int total_budget = max_steps + 1;
      if (total_budget >= 512 && total_budget <= 32768) {
        static const int cap_pct_override = [] {
          if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_CAP_PCT"); e && e[0]) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 0 && v <= 100) return static_cast<int>(v);
          }
          return -1;
        }();
        // Short-budget tasks (<=4096, e.g. 2048-token 2-hop lookups) get 92% thinking headroom
        // (~1884 tokens, leaving 164 tokens for the concise answer) so hard 2-hop needles finish;
        // large-budget multi-turn agentic tasks (>4096) cap at 50% (<=8192) to prevent runaway turns.
        const int cap_pct = (cap_pct_override >= 0) ? cap_pct_override
                                                    : ((total_budget <= 4096) ? 92 : 50);
        st.think_budget = (cap_pct > 0) ? static_cast<size_t>((total_budget * cap_pct) / 100) : 0;
      }
    }
    for (int32_t tok : out_tokens) {
      if (tok == kThinkCloseId) {
        st.in_think = false;
        return;
      }
      ++st.think_tokens;
    }
    const bool over_budget = (st.think_budget > 0 && st.think_tokens >= st.think_budget);
    const bool in_loop = (st.think_tokens >= 512 && detect_think_loop(st.seq, st.prompt_len));
    if (over_budget || in_loop) {
      // Replace next_pending (out_tokens.back(), not yet fed into KV cache) with </think> so the
      // model cleanly exits thinking on the next decode step with 100% exact KV consistency.
      const int32_t last_tok = out_tokens.back();
      if (!is_stop_token(last_tok, params)) {
        out_tokens.back() = kThinkCloseId;
        st.in_think = false;
        st.answer_start_pos = st.seq.size() + 1;
      }
    }
  }

  void clear_prefix_caches() {
    prefix_cache.clear();
    exact_head.invalidate();
  }

  size_t ring_rows_per_slot() const { return static_cast<size_t>(cfg.window) + kRingExtra; }
  size_t slot_wbase(int s) const { return static_cast<size_t>(s) * ring_rows_per_slot(); }
  size_t slot_dpool_wbase(int s) const { return static_cast<size_t>(s) * dpool.ring; }

  static size_t parse_env_size_clamped(const char* name, size_t def_val, size_t max_val) {
    if (const char* e = std::getenv(name)) {
      char* end = nullptr;
      long parsed = std::strtol(e, &end, 10);
      if (end && end != e && parsed >= 0) {
        return static_cast<size_t>(std::min<long>(parsed, static_cast<long>(max_val)));
      }
    }
    return def_val;
  }

  static size_t batch_spec_max_b() {
    static const size_t v =
        parse_env_size_clamped("BLACKFOLD_DSV41_BATCH_SPEC_MAX_B", 8, kRoundMaxRows);
    return v;
  }

  static size_t dspark_base_block(int cfg_block) {
    static const size_t v = [] (int def_blk) {
      const size_t fallback = static_cast<size_t>(
          std::clamp(std::max(def_blk, 7), 1, static_cast<int>(kMaxDraftBlock)));
      const size_t parsed = parse_env_size_clamped("BLACKFOLD_DSV41_DSPARK_BLOCK", fallback, kMaxDraftBlock);
      return std::max<size_t>(1, parsed);
    }(cfg_block);
    return v;
  }

  static size_t dspark_hot_block(int cfg_block) {
    static const size_t v = [] (int def_blk) {
      const size_t base = dspark_base_block(def_blk);
      const size_t parsed =
          parse_env_size_clamped("BLACKFOLD_DSV41_DSPARK_BLOCK_HOT", base, kMaxDraftBlock);
      return std::max<size_t>(base, parsed);
    }(cfg_block);
    return v;
  }

  static double relax_conf_pow_cfg() {
    static const double v = [] {
      double def = 0.52;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RELAX_CONF_POW")) {
        char* end = nullptr;
        double p = std::strtod(e, &end);
        if (end && end != e && std::isfinite(p) && p > 0.05 && p <= 1.0) def = p;
      }
      return def;
    }();
    return v;
  }

  static double think_relax_conf_pow_cfg() {
    static const double v = [] {
      double def = 0.56;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_RELAX_CONF_POW")) {
        char* end = nullptr;
        double p = std::strtod(e, &end);
        if (end && end != e && std::isfinite(p) && p > 0.05 && p <= 1.0) def = p;
      }
      return def;
    }();
    return v;
  }

  static double batch_relax_conf_pow_cfg() {
    static const double v = [] {
      double def = 0.55;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_RELAX_CONF_POW")) {
        char* end = nullptr;
        double p = std::strtod(e, &end);
        if (end && end != e && std::isfinite(p) && p > 0.05 && p <= 1.0) def = p;
      }
      return def;
    }();
    return v;
  }

  static size_t batch_spec_k_cap(size_t B) {
    const bool any_relax = (relax_margin_cfg() > 0.0f || think_relax_margin_cfg() > 0.0f);
    const size_t def_b2 = any_relax ? 7u : 5u;
    const size_t def_b4 = any_relax ? 7u : 5u;
    const size_t def_b8 = any_relax ? 6u : 4u;
    static const size_t k_b2 =
        parse_env_size_clamped("BLACKFOLD_DSV41_BATCH_SPEC_K_B2", def_b2, kMaxDraftBlock);
    static const size_t k_b4 =
        parse_env_size_clamped("BLACKFOLD_DSV41_BATCH_SPEC_K_B4", def_b4, kMaxDraftBlock);
    static const size_t k_b8 =
        parse_env_size_clamped("BLACKFOLD_DSV41_BATCH_SPEC_K_B8", def_b8, kMaxDraftBlock);
    if (B <= 1) return kMaxDraftBlock;
    if (B == 2) return k_b2;
    if (B <= 4) return k_b4;
    if (B <= 8) return k_b8;
    return 1;
  }

  static bool native_prefill_sa_enabled() {
    static const bool v = []() {
      const char* e = std::getenv("BLACKFOLD_DSV41_NATIVE_PREFILL_SA");
      return !e || (std::strcmp(e, "0") != 0 && std::strcmp(e, "false") != 0);
    }();
    return v;
  }

  static size_t prefetch_max_r() {
    static const size_t v =
        parse_env_size_clamped("BLACKFOLD_DSV41_PREFETCH_MAX_R", 48, kRoundMaxRows);
    return v;
  }

  void invalidate_slot_dpool(int s) {
    if (s >= 0 && static_cast<size_t>(s) < slots.size()) {
      slots[s].dpool.reset();
    }
    if (s == 0) {
      dpool.absorbed = 0;
    }
    if (dpool_owner_slot == s) {
      dpool_owner_slot = -1;
    }
  }
  uint64_t slot_dpool_ring_ptr(size_t j, int s) const {
    return dpool.rings[j] + slot_dpool_wbase(s) * dpool.hd * 2ull;
  }
  size_t slot_comp_stride(size_t r) const { return (r > 0) ? (slot_cap / r + 16) : 0; }
  size_t slot_cbase(int s, size_t r) const {
    return static_cast<size_t>(s) * slot_comp_stride(r);
  }
  size_t slot_raw_base(int s) const { return static_cast<size_t>(s) * kRawRows; }
  uint64_t slot_ring_ptr(int li, int s) const {
    return rings[li] + slot_wbase(s) * static_cast<size_t>(cfg.head_dim) * 2ull;
  }
  uint64_t slot_comp_codes_ptr(int li, int s) const {
    return caches.comp_codes[li] +
           slot_cbase(s, w.layers[li].ratio) * static_cast<size_t>(cfg.head_dim / 2);
  }
  uint64_t slot_comp_scales_ptr(int li, int s) const {
    return caches.comp_scales[li] +
           slot_cbase(s, w.layers[li].ratio) * static_cast<size_t>(cfg.head_dim / 16);
  }
  uint64_t slot_idx_codes_ptr(int li, int s) const {
    return caches.idx_codes[li] +
           slot_cbase(s, w.layers[li].ratio) * static_cast<size_t>(cfg.index_head_dim / 2);
  }
  uint64_t slot_idx_scales_ptr(int li, int s) const {
    return caches.idx_scales[li] +
           slot_cbase(s, w.layers[li].ratio) * static_cast<size_t>(cfg.index_head_dim / 32);
  }
  uint64_t slot_raw_kv_ptr(int li, int s) const {
    return caches.raw_kv[li] + slot_raw_base(s) * static_cast<size_t>(cfg.head_dim) * 4ull;
  }
  uint64_t slot_raw_score_ptr(int li, int s) const {
    return caches.raw_score[li] + slot_raw_base(s) * static_cast<size_t>(cfg.head_dim) * 4ull;
  }
  size_t active_slot_count() const {
    size_t c = 0;
    for (const auto& s : slots) {
      if (s.active || s.prefilling) ++c;
    }
    return c;
  }

  void start_engram_worker() {
    eng_stop = false;
    eng_has_job = false;
    eng_job_done = true;
    eng_thread = std::thread([this]() {
      while (true) {
        std::unique_lock<std::mutex> lk(eng_mu);
        eng_cv_req.wait(lk, [this]() { return eng_stop || eng_has_job; });
        if (eng_stop) break;
        const int layer = eng_job_layer;
        const int slot = eng_job_slot;
        const bool batched = eng_job_batched;
        const bool use_dec = eng_job_use_dec;
        const int32_t* seq = eng_job_seq;
        const size_t seq_len = eng_job_seq_len;
        const size_t start = eng_job_start;
        const size_t R = eng_job_R;
        eng_has_job = false;
        lk.unlock();

        std::string lerr;
        size_t out_elems = 0;
        const size_t need_elems = R * split.engram_rows(cfg);
        uint16_t* dst_pin = use_dec ? pin_engram_dec[slot] : pin_engram[slot];
        const size_t dst_cap = use_dec ? pin_engram_dec_elems : pin_engram_elems;
        auto& dst_vec = use_dec ? engram_dec_buf[slot] : engram_buf[slot];
        const bool direct_pin = (dst_pin != nullptr) && (need_elems <= dst_cap);
        bool ok = false;
        if (direct_pin) {
          ok = batched ? engram.fetch_batch_rows_into(layer, eng_job_tails.data(),
                                                      eng_job_positions.data(), R, dst_pin,
                                                      dst_cap, out_elems, lerr)
                       : engram.fetch_rows_into(layer, seq, seq_len, start, R, dst_pin, dst_cap,
                                                out_elems, lerr);
        } else {
          ok = batched ? engram.fetch_batch_rows(layer, eng_job_tails.data(),
                                                 eng_job_positions.data(), R, dst_vec, lerr)
                       : engram.fetch_rows(layer, seq, seq_len, start, R, dst_vec, lerr);
          out_elems = dst_vec.size();
        }

        lk.lock();
        if (use_dec) {
          eng_dec_out_elems[slot] = out_elems;
          eng_dec_in_pin[slot] = direct_pin;
        } else {
          eng_job_out_elems[slot] = out_elems;
          eng_job_in_pin[slot] = direct_pin;
        }
        eng_job_ok = ok;
        eng_job_err = std::move(lerr);
        eng_job_done = true;
        lk.unlock();
        eng_cv_done.notify_one();
      }
    });
  }

  void stop_engram_worker() {
    if (eng_thread.joinable()) {
      {
        std::lock_guard<std::mutex> lk(eng_mu);
        eng_stop = true;
      }
      eng_cv_req.notify_one();
      eng_thread.join();
    }
  }

  void kick_engram_job(int layer, int slot, const int32_t* seq, size_t seq_len, size_t start,
                       size_t R, bool use_dec_buf = false) {
    {
      std::lock_guard<std::mutex> lk(eng_mu);
      eng_job_layer = layer;
      eng_job_slot = slot;
      eng_job_batched = false;
      eng_job_use_dec = use_dec_buf;
      eng_job_seq = seq;
      eng_job_seq_len = seq_len;
      eng_job_start = start;
      eng_job_R = R;
      eng_job_done = false;
      eng_has_job = true;
    }
    eng_cv_req.notify_one();
  }

  void kick_engram_batch_job(int layer, int slot, const int32_t* tails, const int64_t* positions,
                             size_t R, bool use_dec_buf = false) {
    {
      std::lock_guard<std::mutex> lk(eng_mu);
      eng_job_layer = layer;
      eng_job_slot = slot;
      eng_job_batched = true;
      eng_job_use_dec = use_dec_buf;
      eng_job_R = R;
      eng_job_tails.assign(tails, tails + R * static_cast<size_t>(cfg.engram_ngram));
      eng_job_positions.assign(positions, positions + R);
      eng_job_done = false;
      eng_has_job = true;
    }
    eng_cv_req.notify_one();
  }

  bool wait_engram_job(std::string& err) {
    std::unique_lock<std::mutex> lk(eng_mu);
    eng_cv_done.wait(lk, [this]() { return eng_job_done; });
    if (!eng_job_ok) {
      err = eng_job_err;
      return false;
    }
    return true;
  }

  void drain_persistent_engram() {
    if (pf_eng_persist.in_flight) {
      std::string ign;
      wait_engram_job(ign);
      pf_eng_persist.in_flight = false;
    }
    pf_eng_persist = {};
  }

  // Wait for any in-flight persistent prefill Engram job to finish into pin_engram[0],
  // preserving the fetched chunk as ready=true so interleaved decode steps can use
  // pin_engram_dec[0/1] without discarding the prefetched prefill chunk!
  void wait_persistent_engram_keep_ready() {
    if (pf_eng_persist.in_flight) {
      std::string ign;
      const bool ok = wait_engram_job(ign);
      pf_eng_persist.in_flight = false;
      if (ok) {
        pf_eng_persist.ready = true;
      } else {
        pf_eng_persist = {};
      }
    }
  }

  void sync_persistent_engram_for_slots(const int* row_slots, size_t R) {
    if (!pf_eng_persist.in_flight && !pf_eng_persist.ready) return;
    bool touches_pf = false;
    for (size_t i = 0; i < R; ++i) {
      const int s = row_slots ? row_slots[i] : 0;
      if (s == pf_eng_persist.in_flight_seq_slot) {
        touches_pf = true;
        break;
      }
    }
    if (touches_pf) {
      drain_persistent_engram();
    } else {
      wait_persistent_engram_keep_ready();
    }
  }

  static size_t interleave_chunk_rows(size_t eff_chunk_rows) {
    size_t v = 16384;
    if (const char* e = std::getenv("BLACKFOLD_DSV41_INTERLEAVE_CHUNK")) {
      char* end = nullptr;
      long parsed = std::strtol(e, &end, 10);
      if (end && end != e && parsed > 0) {
        v = static_cast<size_t>(parsed);
      }
    }
    return std::clamp<size_t>(v, std::min<size_t>(256, eff_chunk_rows), eff_chunk_rows);
  }

  static bool prefill_bf16_ar_enabled() {
    static const bool on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_BF16_AR");
      return !e || e[0] != '0';
    }();
    return on;
  }

  static bool fused_hc_enabled() {
    static const bool on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_FUSED_HC");
      return !e || e[0] != '0';
    }();
    return on;
  }

  bool can_use_prefill_bf16_ar(size_t count_elems) const {
    if (!prefill_bf16_ar_enabled() || !fused_hc_enabled() || !use_rdma_sum() || split.world < 4) {
      return false;
    }
    if (Dsv41NativeKernels::force_exact_moe()) return false;
    return count_elems >= 65536 &&
           (count_elems % (static_cast<size_t>(split.world) * 32ull)) == 0;
  }

  tri::Ctx tctx(size_t decode_rows = tri::kDecodeRowsDefault) const {
    tri::Ctx t;
    t.set = &aot;
    t.stream = reinterpret_cast<Stream>(stream);
    t.pdl = true;
    t.decode_rows = decode_rows;
    return t;
  }

  Stream cu_stream() const { return reinterpret_cast<Stream>(stream); }
  Stream cu_comm_stream() const { return reinterpret_cast<Stream>(comm_stream); }

  static bool rdma_overlap_enabled() {
    static const bool on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_OVERLAP");
      return !e || e[0] != '0';
    }();
    return on;
  }

  static bool sp_prefill_enabled() {
    static const bool on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SP_PREFILL");
      return !e || e[0] != '0';
    }();
    return on;
  }

  static bool sp_ag_fp8_enabled() {
    static const bool on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SP_AG_FP8");
      return !e || e[0] != '0';
    }();
    return on;
  }

  static size_t rdma_overlap_sp_attn_bands() {
    static const size_t v = [] {
      size_t def = 2;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_SP_ATTN_OV_BANDS")) {
        char* end = nullptr;
        long p = std::strtol(e, &end, 10);
        if (end && end != e && p >= 1) def = static_cast<size_t>(p);
      }
      return std::clamp<size_t>(def, 1, ChunkBufs::kMaxOvBands);
    }();
    return v;
  }

  static size_t rdma_overlap_sp_gm_bands() {
    static const size_t v = [] {
      size_t def = 2;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_SP_GM_OV_BANDS")) {
        char* end = nullptr;
        long p = std::strtol(e, &end, 10);
        if (end && end != e && p >= 1) def = static_cast<size_t>(p);
      }
      return std::clamp<size_t>(def, 1, ChunkBufs::kMaxOvBands);
    }();
    return v;
  }

  static size_t rdma_overlap_attn_bands() {
    static const size_t v = [] {
      size_t def = 4;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_OVERLAP_ATTN_BANDS")) {
        char* end = nullptr;
        long p = std::strtol(e, &end, 10);
        if (end && end != e && p >= 1) def = static_cast<size_t>(p);
      }
      return std::clamp<size_t>(def, 1, ChunkBufs::kMaxOvBands);
    }();
    return v;
  }

  static size_t rdma_overlap_moe_bands() {
    static const size_t v = [] {
      size_t def = 1;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_OVERLAP_MOE_BANDS")) {
        char* end = nullptr;
        long p = std::strtol(e, &end, 10);
        if (end && end != e && p >= 1) def = static_cast<size_t>(p);
      }
      return std::clamp<size_t>(def, 1, ChunkBufs::kMaxOvBands);
    }();
    return v;
  }

  static bool rdma_overlap_gm_post_enabled() {
    static const bool on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_OVERLAP_GM_POST");
      return !e || e[0] != '0';
    }();
    return on;
  }

  static size_t rdma_overlap_gm_bands() {
    static const size_t v = [] {
      size_t def = 4;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_OVERLAP_GM_BANDS")) {
        char* end = nullptr;
        long p = std::strtol(e, &end, 10);
        if (end && end != e && p >= 1) def = static_cast<size_t>(p);
      }
      return std::clamp<size_t>(def, 1, ChunkBufs::kMaxOvBands);
    }();
    return v;
  }

  size_t compute_ov_bands(size_t n, size_t want_bands, size_t align_rows, size_t* r0_out,
                          size_t* br_out) const {
    if (want_bands < 2 || n < 2 * align_rows) return 0;
    const size_t k = std::min<size_t>({want_bands, ChunkBufs::kMaxOvBands, n / align_rows});
    if (k < 2) return 0;
    size_t prev = 0;
    for (size_t b = 0; b < k; ++b) {
      const size_t end = (b + 1 == k) ? n : (((n * (b + 1) / k) / align_rows) * align_rows);
      if (end <= prev) return 0;
      const size_t br = end - prev;
      if (br < align_rows || !can_use_prefill_bf16_ar(br * cfg.hidden)) return 0;
      r0_out[b] = prev;
      br_out[b] = br;
      prev = end;
    }
    return (prev == n) ? k : 0;
  }

  bool upload(uint64_t dst, const void* src, size_t bytes, std::string& err) const {
    const cudaError_t ce =
        cudaMemcpyAsync(reinterpret_cast<void*>(dst), src, bytes, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) {
      err = std::string("cudaMemcpyAsync(HtoD) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    return true;
  }

  bool memset8(uint64_t dst, int val, size_t bytes, std::string& err) const {
    const cudaError_t ce = cudaMemsetAsync(reinterpret_cast<void*>(dst), val, bytes, stream);
    if (ce != cudaSuccess) {
      err = std::string("cudaMemsetAsync failed: ") + cudaGetErrorString(ce);
      return false;
    }
    return true;
  }

  bool blas_xwT(uint64_t x, uint64_t w_mat, uint64_t out, size_t rows, size_t k, size_t n,
                std::string& err) const {
    const float one = 1.0f, zero = 0.0f;
    if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(rows),
                    static_cast<int>(k), &one, reinterpret_cast<const float*>(w_mat),
                    static_cast<int>(k), reinterpret_cast<const float*>(x), static_cast<int>(k),
                    &zero, reinterpret_cast<float*>(out), static_cast<int>(n)) !=
        CUBLAS_STATUS_SUCCESS) {
      err = "cublasSgemm(xwT) failed";
      return false;
    }
    return true;
  }

  bool blas_xv(uint64_t x, uint64_t v, uint64_t out, size_t rows, size_t k,
               std::string& err) const {
    const float one = 1.0f, zero = 0.0f;
    if (cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, 1, static_cast<int>(rows), static_cast<int>(k),
                    &one, reinterpret_cast<const float*>(v), 1, reinterpret_cast<const float*>(x),
                    static_cast<int>(k), &zero, reinterpret_cast<float*>(out), 1) !=
        CUBLAS_STATUS_SUCCESS) {
      err = "cublasSgemm(xv) failed";
      return false;
    }
    return true;
  }

  bool use_mesh() const { return split.world > 2; }

  std::vector<uint8_t> ctrl_tx_buf;

  bool send_ctrl_msg(const void* data, size_t len, std::string& err) {
    if (use_mesh()) {
      const uint32_t sz = static_cast<uint32_t>(len);
      ctrl_tx_buf.resize(sizeof(sz) + len);
      std::memcpy(ctrl_tx_buf.data(), &sz, sizeof(sz));
      if (len > 0) std::memcpy(ctrl_tx_buf.data() + sizeof(sz), data, len);
      return mesh_link.broadcast(ctrl_tx_buf.data(), ctrl_tx_buf.size(), err);
    }
    return link.send_msg(data, len, err);
  }

  bool recv_ctrl_msg(std::vector<uint8_t>& out, std::string& err) {
    if (use_mesh()) {
      uint32_t sz = 0;
      if (!mesh_link.broadcast(&sz, sizeof(sz), err)) return false;
      out.resize(sz);
      if (sz > 0 && !mesh_link.broadcast(out.data(), sz, err)) return false;
      return true;
    }
    return link.recv_msg(out, err);
  }

  bool gather_f32(uint64_t src, uint64_t dst, size_t count_f32, std::string& err) {
    return rdma.all_gather_f32(src, dst, count_f32, cu_stream(), err);
  }

  bool use_rdma_sum() const { return split.world > 2; }
  size_t posted_world() const { return use_rdma_sum() ? 1 : split.world; }

  bool reduce_sum_f32(uint64_t src, uint64_t dst, size_t count_f32, std::string& err,
                      bool allow_bf16_wire = false) {
    if (use_rdma_sum()) {
      return rdma.all_reduce_sum_f32(src, dst, count_f32, cu_stream(), err, allow_bf16_wire);
    }
    return rdma.all_gather_f32(src, dst, count_f32, cu_stream(), err);
  }

  bool counter_of(const Dsv41Linear& l, uint64_t& out, std::string& err) const {
    auto it = ch.counters.find(l.words);
    if (it == ch.counters.end()) {
      err = "missing split-K counter for EXL3 linear";
      return false;
    }
    out = it->second;
    return true;
  }

  bool grouped(size_t m, const Dsv41Linear* ls, const uint64_t* xs, const size_t* ldxs,
               const uint64_t* outs, const size_t* ldos, const Exl3DType* types, size_t ncalls,
               std::string& err) const {
    if (w.is_native) {
      for (size_t i = 0; i < ncalls; ++i) {
        if (!native.linear(cu_stream(), ls[i], xs[i], ldxs[i], outs[i], ldos[i], types[i], m,
                           ch.ws_w, nullptr, err))
          return false;
      }
      return true;
    }
    Exl3Call calls[8]{};
    size_t off = 0;
    for (size_t i = 0; i < ncalls; ++i) {
      uint64_t cnt = 0;
      if (!counter_of(ls[i], cnt, err)) return false;
      calls[i].layer = ls[i];
      calls[i].x = xs[i];
      calls[i].ldx = static_cast<int64_t>(ldxs[i]);
      calls[i].x_dtype = Exl3DType::BF16;
      calls[i].xh = ch.gxh + off * 2ull;
      calls[i].y = outs[i];
      calls[i].ldy = static_cast<int64_t>(ldos[i]);
      calls[i].y_dtype = types[i];
      calls[i].counters = cnt;
      off += m * ls[i].k;
    }
    if (!exl3.rot_many(cu_stream(), calls, ncalls, m, true, err)) return false;
    return exl3.glinear(cu_stream(), calls, ncalls, m, ch.gz, true, true, err);
  }

  bool grouped_rotated(size_t m, Exl3Call* calls, size_t ncalls, std::string& err) const {
    for (size_t i = 0; i < ncalls; ++i) {
      if (!counter_of(calls[i].layer, calls[i].counters, err)) return false;
    }
    return exl3.glinear(cu_stream(), calls, ncalls, m, ch.gz, true, true, err);
  }

  bool mm_rows(size_t m, const Dsv41Linear& l, uint64_t x, size_t ldx, uint64_t out, bool out_fp32,
               size_t os, std::string& err, bool reuse_x_q8 = false) const {
    if (w.is_native) {
      return native.linear(cu_stream(), l, x, ldx, out, os,
                           out_fp32 ? Exl3DType::F32 : Exl3DType::BF16, m, ch.ws_w, nullptr, err,
                           reuse_x_q8);
    }
    if (m > 128) {
      if (!exl3.rot_in(cu_stream(), x, Exl3DType::BF16, ldx, l.suh, ch.ws_xh, m, l.k, err))
        return false;
      if (!exl3.unpack(cu_stream(), l, ch.ws_w, err)) return false;
      return tri::prefill_gemm(tctx(), ch.ws_xh, ch.ws_w, ch.ws_h, l.svh, out, out_fp32, os, m, l.k,
                               l.n, err);
    }
    const Exl3DType dt = out_fp32 ? Exl3DType::F32 : Exl3DType::BF16;
    return grouped(m, &l, &x, &ldx, &out, &os, &dt, 1, err);
  }

  bool mm_chunk(const Dsv41Linear& l, uint64_t x, size_t ldx, uint64_t out, bool out_fp32,
                size_t os, std::string& err, bool reuse_x_q8 = false) const {
    size_t m_eff = ch.n;
    if (!out_fp32 && w.is_native && ch.n >= 113 && ((ch.n & 15u) != 0) &&
        l.nvfp4_words != 0 && l.nvfp4_scales != 0 && !Dsv41NativeKernels::force_exact_moe()) {
      const size_t m_pad16 = (ch.n + 15u) & ~15u;
      if (m_pad16 <= ch.cap) m_eff = m_pad16;
    }
    return mm_rows(m_eff, l, x, ldx, out, out_fp32, os, err, reuse_x_q8);
  }

  bool alloc_decode_scratch(const Dsv41Experts& ex, size_t slots, Exl3DecodeScratch& sc,
                            std::string& err) {
    const size_t rows = kExactRows;
    const size_t p = rows * slots;
    const size_t d = ex.dims, inter = ex.width, e = ex.count;
    const size_t maxu = std::min(p, e);
    // For D=5120, I=1152: cgu splits=4, cd splits=1 -> zrow = max(2*4*I, 1*D)
    const size_t gu_splits = (d % (16 * 4 * 4) == 0) ? 4 : ((d % (16 * 2 * 4) == 0) ? 2 : 1);
    const size_t zrow = std::max(2 * gu_splits * inter, d);
    sc.rows = rows;
    sc.slots = slots;
    const size_t sz[13] = {
        2 * p * d,
        2 * p * d,
        2 * p * inter,
        4 * zrow * p,
        4 * p * d,
        4 * maxu * std::max<size_t>(1, inter / 128),
        4 * rows * std::max<size_t>(1, d / 128),
        4,
        4 * std::max<size_t>(1, maxu),
        4 * std::max<size_t>(1, maxu),
        4 * maxu,
        4,
        4 * maxu * (((rows + 127) / 128) * 128),
    };
    uint64_t* fields[13] = {&sc.xg,     &sc.xu,  &sc.xd,    &sc.z,         &sc.y,
                            &sc.cnt_gu, &sc.cnt_d, &sc.epoch, &sc.ready,   &sc.ready_cnt,
                            &sc.ids,    &sc.count, &sc.members};
    for (int i = 0; i < 13; ++i) {
      *fields[i] = arena.take(sz[i], err);
      if (!*fields[i]) return false;
      if (!memset8(*fields[i], (i == 12) ? 0xff : 0, sz[i], err)) return false;
    }
    return true;
  }

  bool add_linear_counter(const Dsv41Linear& l, size_t& max_gk, size_t& max_gz, std::string& err) {
    if (!l.present()) return true;
    max_gk = std::max<size_t>(max_gk, l.k);
    max_gz = std::max<size_t>(max_gz, Dsv41Exl3Kernels::linear_z_floats({l}, 128));
    if (ch.counters.count(l.words)) return true;
    const size_t bytes = 8 * (l.n / 128) * 4;
    uint64_t ptr = arena.take(bytes, err);
    if (!ptr || !memset8(ptr, 0, bytes, err)) return false;
    ch.counters.emplace(l.words, ptr);
    return true;
  }

  bool add_layer_linears(const Dsv41LayerWeights& lay, size_t& max_gk, size_t& max_gz,
                         std::string& err) {
    max_gk = std::max<size_t>(max_gk, lay.wq_a.k + lay.wkv.k);
    max_gz = std::max<size_t>(max_gz, Dsv41Exl3Kernels::linear_z_floats({lay.wq_a, lay.wkv}, 128));
    size_t wo_k = 0;
    std::vector<Dsv41Linear> wos;
    for (uint32_t g = 0; g < lay.groups; ++g) {
      wo_k += lay.wo_a[g].k;
      wos.push_back(lay.wo_a[g]);
    }
    max_gk = std::max<size_t>(max_gk, wo_k);
    max_gz = std::max<size_t>(max_gz, Dsv41Exl3Kernels::linear_z_floats(wos, 128));
    if (lay.comp_wkv.present()) {
      std::vector<Dsv41Linear> grp = {lay.wq_a, lay.wkv, lay.comp_wkv};
      if (lay.comp_wgate.present()) grp.push_back(lay.comp_wgate);
      size_t gk = 0;
      for (auto& g : grp) gk += g.k;
      max_gk = std::max(max_gk, gk);
      max_gz = std::max(max_gz, Dsv41Exl3Kernels::linear_z_floats(grp, 128));
    }
    if (lay.idx_wq_b.present()) {
      max_gk = std::max<size_t>(max_gk, lay.wq_b.k + lay.idx_wq_b.k);
      max_gz =
          std::max<size_t>(max_gz, Dsv41Exl3Kernels::linear_z_floats({lay.wq_b, lay.idx_wq_b}, 128));
    }
    const Dsv41Linear all[] = {lay.wq_a,   lay.wkv,      lay.wq_b,      lay.wo_b,
                               lay.wo_a[0], lay.wo_a[1], lay.wo_a[2],   lay.wo_a[3],
                               lay.comp_wkv, lay.comp_wgate, lay.idx_wq_b, lay.idx_wk,
                               lay.engram_wkv};
    for (const auto& l : all) {
      if (!add_linear_counter(l, max_gk, max_gz, err)) return false;
    }
    return true;
  }

  void clear_graphs() {
    for (auto& [k, e] : round_graphs) {
      if (e.exec) cudaGraphExecDestroy(e.exec);
    }
    round_graphs.clear();
    for (auto& [k, g] : draft_graphs) {
      if (g) cudaGraphExecDestroy(g);
    }
    draft_graphs.clear();
    for (auto& [k, g] : absorb_graphs) {
      if (g) cudaGraphExecDestroy(g);
    }
    absorb_graphs.clear();
  }

  void unload() {
    drain_persistent_engram();
    stop_engram_worker();
    if (stream) cudaStreamSynchronize(stream);
    vision.unload();
    if (gate_b_vl_arena) { cudaFree(gate_b_vl_arena); gate_b_vl_arena = nullptr; }
    gate_b_vl.clear();
    if (mm_embed_dev) { cudaFree(mm_embed_dev); mm_embed_dev = nullptr; }
    mm_embed_cap = 0;
    if (mm_mask_dev) { cudaFree(mm_mask_dev); mm_mask_dev = nullptr; }
    mm_mask_cap = 0;
    clear_prefix_caches();
    exact_head_ckpt = {};
    dual_sam.clear_all();
    clear_graphs();
    auto free_pin = [](auto*& p) {
      if (p) { cudaFreeHost(p); p = nullptr; }
    };
    free_pin(pin_glue);
    free_pin(pin_inputs);
    free_pin(pin_ids);
    free_pin(pin_pos);
    free_pin(pin_vis[0]);
    free_pin(pin_vis[1]);
    if (pin_chunk_ev) { cudaEventDestroy(pin_chunk_ev); pin_chunk_ev = nullptr; }
    pin_chunk_armed = false;
    for (int i = 0; i < 2; ++i) {
      if (pin_vis_ev[i]) { cudaEventDestroy(pin_vis_ev[i]); pin_vis_ev[i] = nullptr; }
      pin_vis_armed[i] = false;
    }
    pin_chunk_cap = 0;
    free_pin(pin_engram[0]);
    free_pin(pin_engram[1]);
    for (int i = 0; i < 2; ++i) {
      if (eng_upload_ev[i]) { cudaEventDestroy(eng_upload_ev[i]); eng_upload_ev[i] = nullptr; }
      eng_upload_armed[i] = false;
    }
    free_pin(pin_engram_dec[0]);
    free_pin(pin_engram_dec[1]);
    pin_engram_dec_elems = 0;
    for (int i = 0; i < 2; ++i) {
      if (eng_dec_upload_ev[i]) {
        cudaEventDestroy(eng_dec_upload_ev[i]);
        eng_dec_upload_ev[i] = nullptr;
      }
      eng_dec_upload_armed[i] = false;
    }
    free_pin(pin_dr_hv);
    free_pin(pin_dr_hb);
    free_pin(pin_dr_ho);
    free_pin(pin_dr_apos);
    free_pin(pin_dr_arows);
    free_pin(pin_dr_conf);
    free_pin(pin_dr_scores);
    free_pin(pin_tree_meta);
    free_pin(pin_amax);
    free_pin(pin_relax);
    if (rd.pf_join_ev) { cudaEventDestroy(rd.pf_join_ev); rd.pf_join_ev = nullptr; }
    if (rd.pf_fork_ev) { cudaEventDestroy(rd.pf_fork_ev); rd.pf_fork_ev = nullptr; }
    if (rd.pf_stream) { cudaStreamDestroy(rd.pf_stream); rd.pf_stream = nullptr; }
    if (rd.join_ev) { cudaEventDestroy(rd.join_ev); rd.join_ev = nullptr; }
    if (rd.fork_ev) { cudaEventDestroy(rd.fork_ev); rd.fork_ev = nullptr; }
    if (rd.side_stream) { cudaStreamDestroy(rd.side_stream); rd.side_stream = nullptr; }
    for (size_t b = 0; b < ChunkBufs::kMaxOvBands; ++b) {
      if (ov_rdma_ev[b]) { cudaEventDestroy(ov_rdma_ev[b]); ov_rdma_ev[b] = nullptr; }
      if (ov_comp_ev[b]) { cudaEventDestroy(ov_comp_ev[b]); ov_comp_ev[b] = nullptr; }
    }
    if (comm_stream) { cudaStreamDestroy(comm_stream); comm_stream = nullptr; }
    if (blas) { cublasDestroy(blas); blas = nullptr; }
    if (rope_dev) { cudaFree(rope_dev); rope_dev = nullptr; }
    hc_attn_bf16.clear();
    hc_ffn_bf16.clear();
    gate_w_bf16.clear();
    gate_fp8.clear();
    idx_proj_bf16.clear();
    slots.clear();
    dpool_owner_slot = -1;
    arena.free_all();
    rdma.shutdown();
    mesh_link.close();
    link.close();
    engram.shutdown();
    native.shutdown();
    exl3.unload();
    aot.unload();
    w.free_all();
    native_moe_scratch = 0;
    native_dr_moe_scratch = 0;
    hid_tmp_bf16 = 0;
    hid_layers_f32 = 0;
    hid_final_f32 = 0;
    eval_targets_dev = 0;
    eval_lp_dev = 0;
    exact_head_g = 0;
    head_bf16 = {};
    head_draft = {};
    dspark_batch_disabled = false;
    if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    loaded = false;
  }

  bool clear_state_caches_slot(int slot_id, bool full_clear, bool clear_dpool, std::string& err) {
    drain_persistent_engram();
    if (slot_id <= 0) {
      exact_head.invalidate();
    }
    const size_t ring_bytes = ring_rows_per_slot() * cfg.head_dim * 2;
    if (slot_id < 0) {
      for (auto r : rings) {
        if (!memset8(r, 0, ring_bytes * max_slots, err)) return false;
      }
      for (int i = 0; i < cfg.layers; ++i) {
        if (!w.layers[i].comp_wkv.present()) continue;
        const size_t r = w.layers[i].ratio;
        const size_t rows = std::max(caches.cap / r + 2, max_slots * slot_comp_stride(r));
        if (!memset8(caches.comp_codes[i], 0, rows * cfg.head_dim / 2, err)) return false;
        if (!memset8(caches.comp_scales[i], 0, rows * cfg.head_dim / 16, err)) return false;
        if (w.layers[i].idx_wk.present()) {
          if (!memset8(caches.idx_codes[i], 0, rows * cfg.index_head_dim / 2, err)) return false;
          if (!memset8(caches.idx_scales[i], 127, rows * cfg.index_head_dim / 32, err))
            return false;
        }
        if (r > 1) {
          if (!memset8(caches.raw_kv[i], 0, max_slots * kRawRows * cfg.head_dim * 4, err))
            return false;
          if (!memset8(caches.raw_score[i], 0, max_slots * kRawRows * cfg.head_dim * 4, err))
            return false;
        }
      }
      dirty_pos = 0;
      for (auto& s : slots) s.dirty_pos = 0;
    } else {
      const size_t cap_lim = (slot_id == 0 && active_slot_count() <= 1) ? caches.cap : slot_cap;
      const size_t prev_dirty =
          (slot_id < static_cast<int>(slots.size())) ? slots[slot_id].dirty_pos : dirty_pos;
      const size_t limit_pos =
          full_clear ? cap_lim : std::min(cap_lim, std::max(prev_dirty, slot_id == 0 ? dirty_pos : 0) + 64);
      for (int i = 0; i < cfg.layers; ++i) {
        if (!memset8(slot_ring_ptr(i, slot_id), 0, ring_bytes, err)) return false;
      }
      for (int i = 0; i < cfg.layers; ++i) {
        if (!w.layers[i].comp_wkv.present()) continue;
        const size_t r = w.layers[i].ratio;
        const size_t rows = limit_pos / r + 2;
        if (!memset8(slot_comp_codes_ptr(i, slot_id), 0, rows * cfg.head_dim / 2, err)) return false;
        if (!memset8(slot_comp_scales_ptr(i, slot_id), 0, rows * cfg.head_dim / 16, err))
          return false;
        if (w.layers[i].idx_wk.present()) {
          if (!memset8(slot_idx_codes_ptr(i, slot_id), 0, rows * cfg.index_head_dim / 2, err))
            return false;
          if (!memset8(slot_idx_scales_ptr(i, slot_id), 127, rows * cfg.index_head_dim / 32, err))
            return false;
        }
        if (r > 1) {
          if (!memset8(slot_raw_kv_ptr(i, slot_id), 0, kRawRows * cfg.head_dim * 4, err))
            return false;
          if (!memset8(slot_raw_score_ptr(i, slot_id), 0, kRawRows * cfg.head_dim * 4, err))
            return false;
        }
      }
      if (slot_id < static_cast<int>(slots.size())) slots[slot_id].dirty_pos = 0;
      if (slot_id == 0) dirty_pos = 0;
    }
    if (clear_dpool && opts.use_dspark && w.dspark.present()) {
      const size_t pbytes = dpool.ring * dpool.hd * 2;
      if (slot_id < 0) {
        for (size_t j = 0; j < dpool.stages; ++j) {
          if (!memset8(dpool.rings[j], 0, pbytes * max_slots, err)) return false;
        }
        dpool.absorbed = 0;
        dpool_owner_slot = -1;
        for (auto& s : slots) {
          s.dpool.reset();
        }
      } else {
        for (size_t j = 0; j < dpool.stages; ++j) {
          if (!memset8(slot_dpool_ring_ptr(j, slot_id), 0, pbytes, err)) return false;
        }
        invalidate_slot_dpool(slot_id);
      }
    }
    return true;
  }

  bool clear_state_caches(bool full_clear, std::string& err) {
    return clear_state_caches_slot(full_clear ? -1 : 0, full_clear, true, err);
  }

  size_t prefix_align() const {
    size_t a = 1;
    for (int i = 0; i < cfg.layers; ++i) {
      if (w.layers[i].comp_wkv.present() && w.layers[i].ratio > 1) {
        const size_t r = w.layers[i].ratio;
        size_t x = a, y = r;
        while (y != 0) {
          const size_t t = x % y;
          x = y;
          y = t;
        }
        a = (a / x) * r;
      }
    }
    return a;
  }

  bool clear_state_tail(size_t from_pos, std::string& err) {
    exact_head.on_clear_tail(from_pos);
    if (from_pos == 0) return clear_state_caches(false, err);
    const size_t slot0_dirty = slots.empty() ? size_t(0) : slots[0].dirty_pos;
    const size_t cap_lim =
        (active_slot_count() > 1 || (max_slots > 1 && dirty_pos <= slot_cap && from_pos <= slot_cap))
            ? slot_cap
            : caches.cap;
    const size_t limit_pos = std::min(cap_lim, std::max({dirty_pos, slot0_dirty, from_pos}) + 64);
    for (int i = 0; i < cfg.layers; ++i) {
      if (!w.layers[i].comp_wkv.present()) continue;
      const size_t r = w.layers[i].ratio;
      const size_t start_row = from_pos / r;
      const size_t max_row = (cap_lim == slot_cap) ? slot_comp_stride(r) : (caches.cap / r + 2);
      const size_t end_row = std::min(max_row, limit_pos / r + 2);
      if (end_row <= start_row) continue;
      const size_t rows = end_row - start_row;
      if (!memset8(caches.comp_codes[i] + start_row * (cfg.head_dim / 2), 0,
                   rows * (cfg.head_dim / 2), err))
        return false;
      if (!memset8(caches.comp_scales[i] + start_row * (cfg.head_dim / 16), 0,
                   rows * (cfg.head_dim / 16), err))
        return false;
      if (w.layers[i].idx_wk.present()) {
        if (!memset8(caches.idx_codes[i] + start_row * (cfg.index_head_dim / 2), 0,
                     rows * (cfg.index_head_dim / 2), err))
          return false;
        if (!memset8(caches.idx_scales[i] + start_row * (cfg.index_head_dim / 32), 127,
                     rows * (cfg.index_head_dim / 32), err))
          return false;
      }
    }
    dirty_pos = from_pos;
    if (!slots.empty()) slots[0].dirty_pos = from_pos;
    return true;
  }

  bool capture_slot0_payload(PrefixPayload& p, bool save_dp, std::string& err) {
    const size_t ring_bytes = (cfg.window + kRingExtra) * cfg.head_dim * 2;
    p.rings.resize(static_cast<size_t>(cfg.layers) * ring_bytes);
    for (int i = 0; i < cfg.layers; ++i) {
      if (cudaMemcpyAsync(p.rings.data() + static_cast<size_t>(i) * ring_bytes,
                          reinterpret_cast<const void*>(rings[i]), ring_bytes,
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "dsv41 capture_slot0_payload rings D2H failed";
        return false;
      }
    }

    size_t n_raw_layers = 0;
    for (int i = 0; i < cfg.layers; ++i) {
      if (w.layers[i].comp_wkv.present() && w.layers[i].ratio > 1) ++n_raw_layers;
    }
    const size_t raw_bytes = kRawRows * cfg.head_dim * 4;
    p.raw_kv.resize(n_raw_layers * 2 * raw_bytes);
    size_t raw_idx = 0;
    for (int i = 0; i < cfg.layers; ++i) {
      if (!w.layers[i].comp_wkv.present() || w.layers[i].ratio <= 1) continue;
      uint8_t* dst0 = p.raw_kv.data() + (raw_idx * 2 + 0) * raw_bytes;
      uint8_t* dst1 = p.raw_kv.data() + (raw_idx * 2 + 1) * raw_bytes;
      if (cudaMemcpyAsync(dst0, reinterpret_cast<const void*>(caches.raw_kv[i]), raw_bytes,
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaMemcpyAsync(dst1, reinterpret_cast<const void*>(caches.raw_score[i]), raw_bytes,
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "dsv41 capture_slot0_payload raw_kv D2H failed";
        return false;
      }
      ++raw_idx;
    }

    if (save_dp && dpool.stages > 0) {
      const size_t pbytes = dpool.ring * dpool.hd * 2;
      p.dpool.resize(dpool.stages * pbytes);
      p.dpool_absorbed = dpool.absorbed;
      for (size_t j = 0; j < dpool.stages; ++j) {
        if (cudaMemcpyAsync(p.dpool.data() + j * pbytes,
                            reinterpret_cast<const void*>(dpool.rings[j]), pbytes,
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          err = "dsv41 capture_slot0_payload dpool D2H failed";
          return false;
        }
      }
    } else {
      p.dpool.clear();
      p.dpool_absorbed = 0;
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "dsv41 capture_slot0_payload sync failed";
      return false;
    }
    return true;
  }

  bool restore_slot0_payload(const PrefixPayload& p, std::string& err) {
    const size_t ring_bytes = (cfg.window + kRingExtra) * cfg.head_dim * 2;
    if (p.rings.size() != static_cast<size_t>(cfg.layers) * ring_bytes) {
      err = "dsv41 restore_slot0_payload rings size mismatch";
      return false;
    }
    for (int i = 0; i < cfg.layers; ++i) {
      if (cudaMemcpyAsync(reinterpret_cast<void*>(rings[i]),
                          p.rings.data() + static_cast<size_t>(i) * ring_bytes, ring_bytes,
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "dsv41 restore_slot0_payload rings H2D failed";
        return false;
      }
    }

    const size_t raw_bytes = kRawRows * cfg.head_dim * 4;
    size_t raw_idx = 0;
    for (int i = 0; i < cfg.layers; ++i) {
      if (!w.layers[i].comp_wkv.present() || w.layers[i].ratio <= 1) continue;
      const uint8_t* src0 = p.raw_kv.data() + (raw_idx * 2 + 0) * raw_bytes;
      const uint8_t* src1 = p.raw_kv.data() + (raw_idx * 2 + 1) * raw_bytes;
      if (cudaMemcpyAsync(reinterpret_cast<void*>(caches.raw_kv[i]), src0, raw_bytes,
                          cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(reinterpret_cast<void*>(caches.raw_score[i]), src1, raw_bytes,
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "dsv41 restore_slot0_payload raw_kv H2D failed";
        return false;
      }
      ++raw_idx;
    }

    bool restored_dpool = false;
    if (opts.use_dspark && w.dspark.present() && dpool.stages > 0 && !p.dpool.empty()) {
      const size_t pbytes = dpool.ring * dpool.hd * 2;
      if (p.dpool.size() == dpool.stages * pbytes) {
        for (size_t j = 0; j < dpool.stages; ++j) {
          if (cudaMemcpyAsync(reinterpret_cast<void*>(dpool.rings[j]),
                              p.dpool.data() + j * pbytes, pbytes,
                              cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "dsv41 restore_slot0_payload dpool H2D failed";
            return false;
          }
        }
        if (!slots.empty()) {
          slots[0].dpool.set_valid_prefix(p.dpool_absorbed, static_cast<size_t>(cfg.window));
        }
        dpool.absorbed = (!slots.empty() && slots[0].dpool.valid) ? slots[0].dpool.absorbed : 0;
        restored_dpool = slots.empty() || slots[0].dpool.valid;
      }
    }
    if (!restored_dpool) {
      invalidate_slot_dpool(0);
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "dsv41 restore_slot0_payload sync failed";
      return false;
    }
    return true;
  }

  bool save_prefix_checkpoint(uint32_t slot, size_t pos, std::string& err) {
    const bool save_dp =
        opts.use_dspark && w.dspark.present() && (slots.empty() || slots[0].dpool.valid);
    auto& ckpt = prefix_cache.upsert_checkpoint(slot, pos, save_dp, 0);
    return capture_slot0_payload(ckpt.payload, save_dp, err);
  }

  bool restore_prefix_checkpoint(uint32_t slot, std::string& err) {
    const auto* ckpt = prefix_cache.find_slot(slot);
    if (!ckpt) {
      err = "dsv41 missing prefix checkpoint slot";
      return false;
    }
    return restore_slot0_payload(ckpt->payload, err);
  }

  bool load(const Dsv41EngineOptions& o, std::string& err) {
    unload();
    opts = o;
    if (opts.spec_mode == "none" || opts.spec_mode == "copy") {
      opts.use_dspark = false;
    }
    split.rank = o.rank;
    split.world = o.world;

    if (!load_dsv41_config(o.model_dir, cfg, err)) return false;
    if (cudaSetDevice(0) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
      err = "CUDA stream init failed";
      return false;
    }
    {
      int prio_lo = 0, prio_hi = 0;
      cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
      if (cudaStreamCreateWithPriority(&comm_stream, cudaStreamNonBlocking, prio_hi) !=
          cudaSuccess) {
        err = "CUDA comm_stream init failed";
        return false;
      }
      for (size_t b = 0; b < ChunkBufs::kMaxOvBands; ++b) {
        if (cudaEventCreateWithFlags(&ov_comp_ev[b], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ov_rdma_ev[b], cudaEventDisableTiming) != cudaSuccess) {
          err = "CUDA overlap event init failed";
          return false;
        }
      }
    }

    // 1. Load 99 GB rank weights
    if (!load_dsv41_weights(o.cache_dir, cfg, split, opts.use_dspark, w, err)) return false;

    // 2. Open TCP control link + pure libibverbs RoCEv2 RDMA ring (zero NCCL!)
    RdmaSettings rcfg;
    rcfg.devices = o.rdma_devices;
    if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_MAX_BYTES")) {
      char* end = nullptr;
      unsigned long long parsed = std::strtoull(e, &end, 10);
      if (end && end != e && parsed >= (4ull << 20)) {
        rcfg.max_bytes =
            std::clamp<size_t>(static_cast<size_t>(parsed), 4ull << 20, 64ull << 20) & ~size_t(15);
      }
    }
    if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_QPS")) {
      char* end = nullptr;
      long parsed = std::strtol(e, &end, 10);
      if (end && end != e && parsed >= 1) {
        rcfg.qps_per_peer = std::clamp<uint32_t>(static_cast<uint32_t>(parsed), 1u,
                                                 rdma_detail::kMaxQpsPerPeer);
      }
    }
    if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_QP_MIN_BYTES")) {
      char* end = nullptr;
      unsigned long long parsed = std::strtoull(e, &end, 10);
      if (end && end != e) {
        rcfg.qp_stripe_min_bytes = static_cast<size_t>(parsed);
      }
    }
    if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_CREDITS")) {
      char* end = nullptr;
      long parsed = std::strtol(e, &end, 10);
      if (end && end != e && parsed >= 0) {
        rcfg.credit_window = static_cast<uint32_t>(parsed);
      }
    }
    if (const char* e = std::getenv("BLACKFOLD_DSV41_RDMA_OVERLAP_BLOCKS")) {
      char* end = nullptr;
      long parsed = std::strtol(e, &end, 10);
      if (end && end != e && parsed >= 1) {
        rcfg.overlap_blocks = std::clamp<uint32_t>(static_cast<uint32_t>(parsed), 1u, 48u);
      }
    }
    if (use_mesh()) {
      if (!mesh_link.open(o.master_host, o.master_port, o.rank, o.world, err)) return false;
      if (!rdma.init_and_connect_mesh(mesh_link, o.rank, o.world, rcfg, err)) return false;
    } else {
      if (!link.open(o.master_host, o.master_port, o.rank, err)) return false;
      if (!rdma.init_and_connect(link, o.rank, o.world, rcfg, err)) return false;
    }

    if (opts.pool_cap == 0) {
      err = "invalid pool_cap=0 in Dsv41EngineOptions";
      return false;
    }
    if (cfg.max_position > 0 && opts.pool_cap > static_cast<size_t>(cfg.max_position)) {
      opts.pool_cap = static_cast<size_t>(cfg.max_position);
    }
    size_t chunk_cap = (opts.pool_cap >= 131072) ? kChunkRows : std::min<size_t>(kChunkRows, 8192);
    if (const char* e = std::getenv("BLACKFOLD_DSV41_CHUNK_ROWS")) {
      long parsed = std::strtol(e, nullptr, 10);
      if (parsed >= 256 && parsed <= 32768) {
        chunk_cap = static_cast<size_t>(parsed);
      }
    }

    // 3. Load Triton AOT (197 cubins) + Native/EXL3 kernels + Engram NVMe reader
    if (!aot.load(o.kit_dir + "/aot", err)) return false;
    if (w.is_native) {
      if (!native.init(err)) return false;
      const size_t max_w = w.layers.empty() ? static_cast<size_t>(cfg.expert_width)
                                            : static_cast<size_t>(w.layers[0].experts.width);
      if (!native.reserve(chunk_cap, static_cast<size_t>(cfg.top_k),
                          static_cast<size_t>(cfg.experts), max_w, static_cast<size_t>(cfg.hidden),
                          err))
        return false;
    } else {
      if (!exl3.load(o.kit_dir, err)) return false;
    }
    if (!cfg.engram_layers.empty()) {
      if (!engram.init(cfg, split, o.kit_dir, o.engram_dir, o.token_map_path, err)) return false;
    }

    // 4. Load RoPE tables from kit_dir (dynamically extrapolate when pool_cap > kit avail_rows)
    if (cfg.rope_dim < 2 || (cfg.rope_dim & 1) != 0) {
      err = "invalid rope_dim in Dsv41Config: " + std::to_string(cfg.rope_dim);
      return false;
    }
    const size_t half = static_cast<size_t>(cfg.rope_dim) / 2;
    size_t rope_rows = opts.pool_cap + kRoundMaxRows + 1;
    const char* rfiles[4] = {"rope-plain-cos.f32", "rope-plain-sin.f32",
                             "rope-compressed-cos.f32", "rope-compressed-sin.f32"};
    size_t file_rows[4]{};
    for (int j = 0; j < 4; ++j) {
      std::ifstream tf(o.kit_dir + "/" + rfiles[j], std::ios::binary | std::ios::ate);
      if (!tf) {
        err = "missing RoPE table in kit_dir: " + o.kit_dir + "/" + rfiles[j];
        return false;
      }
      const auto sz = tf.tellg();
      if (sz <= 0) {
        err = "empty RoPE table in kit_dir: " + o.kit_dir + "/" + rfiles[j];
        return false;
      }
      file_rows[j] = static_cast<size_t>(sz) / (half * sizeof(float));
    }
    const size_t avail_plain = std::min(file_rows[0], file_rows[1]);
    const size_t avail_comp = std::min(file_rows[2], file_rows[3]);
    const size_t avail_min = std::min(avail_plain, avail_comp);
    if (avail_min == 0) {
      err = "RoPE table in kit_dir has 0 complete rows";
      return false;
    }

    auto read_rope_prefix = [&](int idx, size_t n_rows, std::vector<float>& dst) -> bool {
      dst.resize(n_rows * half);
      std::ifstream rf(o.kit_dir + "/" + rfiles[idx], std::ios::binary);
      const size_t bytes = n_rows * half * sizeof(float);
      if (!rf || !rf.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(bytes))) {
        err = std::string("failed reading RoPE table ") + rfiles[idx];
        return false;
      }
      return true;
    };

    const size_t read_plain = std::min(rope_rows, avail_plain);
    const size_t read_comp = std::min(rope_rows, avail_comp);
    std::vector<float> rtbl[4];
    if (!read_rope_prefix(0, read_plain, rtbl[0]) || !read_rope_prefix(1, read_plain, rtbl[1]) ||
        !read_rope_prefix(2, read_comp, rtbl[2]) || !read_rope_prefix(3, read_comp, rtbl[3])) {
      return false;
    }

    if (rope_rows > avail_plain || rope_rows > avail_comp) {
      double err_plain = 0.0, err_comp = 0.0;
      const bool ok_plain = (rope_rows <= avail_plain) ||
                            dsv41_rope_extrapolate_check(rtbl[0], rtbl[1], avail_plain, rope_rows,
                                                         half, &err_plain);
      const bool ok_comp = (rope_rows <= avail_comp) ||
                           dsv41_rope_extrapolate_check(rtbl[2], rtbl[3], avail_comp, rope_rows,
                                                        half, &err_comp);
      if (ok_plain && ok_comp) {
        std::fprintf(stderr,
                     "blackfold-dsv41: dynamically extrapolated RoPE tables from (%zu, %zu) -> %zu "
                     "rows (pool_cap=%zu, max_verify_err=%.2e)\n",
                     avail_plain, avail_comp, rope_rows, opts.pool_cap,
                     std::max(err_plain, err_comp));
      } else {
        const size_t old_cap = opts.pool_cap;
        rope_rows = avail_min;
        opts.pool_cap = (avail_min > kRoundMaxRows + 1) ? (avail_min - kRoundMaxRows - 1) : 0;
        if (cfg.max_position > 0 && opts.pool_cap > static_cast<size_t>(cfg.max_position)) {
          opts.pool_cap = static_cast<size_t>(cfg.max_position);
        }
        if (opts.pool_cap == 0) {
          err = "RoPE table in kit_dir is too short (" + std::to_string(avail_min) +
                " rows) and could not be extrapolated";
          return false;
        }
        for (int j = 0; j < 4; ++j) rtbl[j].resize(rope_rows * half);
        std::fprintf(stderr,
                     "blackfold-dsv41: WARNING non-linear RoPE table in kit_dir; clamping "
                     "pool_cap %zu -> %zu (avail_rows=%zu)\n",
                     old_cap, opts.pool_cap, avail_min);
      }
    }

    const size_t tbl_bytes = rope_rows * half * sizeof(float);
    if (cudaMalloc(&rope_dev, 4 * tbl_bytes) != cudaSuccess) {
      err = "cudaMalloc(rope) failed";
      return false;
    }
    for (int j = 0; j < 4; ++j) {
      if (cudaMemcpy(reinterpret_cast<uint8_t*>(rope_dev) + j * tbl_bytes, rtbl[j].data(),
                     tbl_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cudaMemcpy(rope) failed";
        return false;
      }
    }
    const uint64_t rbase = reinterpret_cast<uint64_t>(rope_dev);
    plain_rope = {rbase, rbase + tbl_bytes};
    comp_rope = {rbase + 2 * tbl_bytes, rbase + 3 * tbl_bytes};

    // 5. Allocate Chunk, Caches, Window Rings, Round, Drafter
    const size_t d = cfg.hidden;
    const size_t hc = cfg.hc;
    const size_t hd = cfg.head_dim;
    const size_t hl = split.heads(cfg);
    const size_t hl_stride = std::max<size_t>(hl, 32);
    const size_t sl = cfg.top_k + 1;
    const auto& l0 = w.layers[0];
    const size_t groups = l0.groups;
    const size_t o_lora = l0.wo_a[0].n;
    const size_t cap = chunk_cap;
    const size_t pool_cap = opts.pool_cap;

    auto take = [&](size_t bytes) -> uint64_t { return arena.take(bytes, err); };

    ch.cap = cap;
    ch.ids = take(cap * 8);
    ch.pos0 = take(cap * 8);
    ch.pos = ch.pos0;
    ch.h = take(cap * hc * d * 2);
    ch.h_alt = take(cap * hc * d * 2);
    ch.x = take(cap * d * 2);
    ch.part = take(cap * tri::kHcBlocks * 32 * 4);
    ch.part_tc = take(cap * tri::kHcBlocks * 32 * 4);
    if (!memset8(ch.part_tc, 0, cap * tri::kHcBlocks * 32 * 4, err)) return false;
    hc_attn_bf16.assign(cfg.layers, 0);
    hc_ffn_bf16.assign(cfg.layers, 0);
    gate_w_bf16.assign(cfg.layers, 0);
    gate_fp8.assign(cfg.layers, Dsv41Linear{});
    idx_proj_bf16.assign(cfg.layers, 0);
    static const bool fp8_router_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_FP8_ROUTER");
      return !e || e[0] != '0';
    }();
    for (int li = 0; li < cfg.layers; ++li) {
      const auto& lay = w.layers[li];
      if (lay.hc_attn[0]) {
        hc_attn_bf16[li] = take(24ull * 4 * d * 2);
        launch_f32_to_bf16(lay.hc_attn[0], hc_attn_bf16[li], 24ull * 4 * d, cu_stream());
      }
      if (lay.hc_ffn[0]) {
        hc_ffn_bf16[li] = take(24ull * 4 * d * 2);
        launch_f32_to_bf16(lay.hc_ffn[0], hc_ffn_bf16[li], 24ull * 4 * d, cu_stream());
      }
      if (lay.gate_w) {
        gate_w_bf16[li] = take(static_cast<size_t>(cfg.experts) * d * 2);
        launch_f16_to_bf16(lay.gate_w, gate_w_bf16[li], static_cast<size_t>(cfg.experts) * d,
                           cu_stream());
        if (fp8_router_on && w.is_native && (d & 31) == 0 && cfg.experts <= 512) {
          uint64_t g_fp8 = take(static_cast<size_t>(cfg.experts) * d);
          uint64_t g_s8 = take(static_cast<size_t>(cfg.experts) * (d >> 5));
          if (!g_fp8 || !g_s8) return false;
          if (!Dsv41NativeKernels::quantize_bf16_to_fp8_1x32(cu_stream(), gate_w_bf16[li], g_fp8,
                                                             g_s8, cfg.experts, d, err)) {
            return false;
          }
          Dsv41Linear gl{};
          gl.words = g_fp8;
          gl.scales = g_s8;
          gl.k = static_cast<uint32_t>(d);
          gl.n = static_cast<uint32_t>(cfg.experts);
          gl.fmt = 3;
          gate_fp8[li] = gl;
        }
      }
      if (lay.idx_proj) {
        idx_proj_bf16[li] = take(static_cast<size_t>(cfg.index_heads) * d * 2);
        launch_f32_to_bf16(lay.idx_proj, idx_proj_bf16[li],
                           static_cast<size_t>(cfg.index_heads) * d, cu_stream());
      }
    }
    // Preserve original BF16 lm_head weights (zero extra VRAM) for lossless cuBLAS eval_prompt_logprobs.
    head_bf16 = w.head;
    // Optional lossless-grade FP8 1x32 UE8M0 quantization of lm_head (halves decode/draft head BW)
    static const bool fp8_head_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_FP8_HEAD");
      return !e || e[0] != '0';
    }();
    if (fp8_head_on && w.is_native && w.head.present() && w.head.fmt == 2 && (w.head.k & 31) == 0) {
      uint64_t h_fp8 = take(static_cast<size_t>(w.head.n) * w.head.k);
      uint64_t h_s8 = take(static_cast<size_t>(w.head.n) * (w.head.k >> 5));
      if (!h_fp8 || !h_s8) return false;
      if (!Dsv41NativeKernels::quantize_bf16_to_fp8_1x32(cu_stream(), w.head.words, h_fp8, h_s8,
                                                         w.head.n, w.head.k, err)) {
        return false;
      }
      w.head.words = h_fp8;
      w.head.scales = h_s8;
      w.head.fmt = 3;
    }
    // Optional runtime 4.5-bpw FP16-scale MXFP4 lm_head shadow copy for DSpark drafter_body ONLY
    // (halves draft lm_head BW across B=1..8 with zero impact on target verify logits or NLL).
    static const bool draft_head_fp4_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_DRAFT_HEAD_FP4");
      return !e || e[0] != '0';
    }();
    if (draft_head_fp4_on && w.is_native && head_bf16.present() && head_bf16.fmt == 2 &&
        (head_bf16.k & 31) == 0 && (head_bf16.n & 31) == 0) {
      const size_t q4_bytes =
          static_cast<size_t>(head_bf16.n) * static_cast<size_t>(head_bf16.k >> 1);
      const size_t s16_bytes = static_cast<size_t>(head_bf16.n) *
                               static_cast<size_t>(head_bf16.k >> 5) * sizeof(uint16_t);
      const uint64_t q4 = take(q4_bytes);
      const uint64_t s16 = take(s16_bytes);
      if (!q4 || !s16) return false;
      if (!Dsv41NativeKernels::quantize_bf16_to_mxfp4_f16s(cu_stream(), head_bf16.words, q4, s16,
                                                           head_bf16.n, head_bf16.k, err)) {
        return false;
      }
      head_draft = w.head;
      head_draft.fp4_words = q4;
      head_draft.fp4_scales = s16;
    }
    // Optional runtime 4.5-bpw FP16-scale MXFP4 shadow weights for L2..L38 decode dense
    // (wo_a[0..groups-1], wo_b, sh_w1, sh_w3, sh_w2). Original FP8 weights remain untouched
    // for prefill (M > 64) and exact evaluation mode.
    static const bool decode_dense_fp4_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_DECODE_DENSE_FP4");
      return !e || e[0] != '0';
    }();
    if (decode_dense_fp4_on && w.is_native && cfg.layers >= 4) {
      size_t n_quant = 0;
      size_t bytes_quant = 0;
      auto quant_lin = [&](Dsv41Linear& lin) -> bool {
        if (!lin.present() || lin.fmt != 1 || (lin.k & 31) != 0) return true;
        const size_t q4_bytes = static_cast<size_t>(lin.n) * static_cast<size_t>(lin.k >> 1);
        const size_t s16_bytes =
            static_cast<size_t>(lin.n) * static_cast<size_t>(lin.k >> 5) * sizeof(uint16_t);
        const uint64_t q4 = take(q4_bytes);
        const uint64_t s16 = take(s16_bytes);
        if (!q4 || !s16) return false;
        if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_f16s(
                cu_stream(), lin.words, lin.scales, q4, s16, lin.n, lin.k, err)) {
          return false;
        }
        lin.fp4_words = q4;
        lin.fp4_scales = s16;
        ++n_quant;
        bytes_quant += q4_bytes + s16_bytes;
        return true;
      };
      static const bool decode_attn_fp4_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_DECODE_ATTN_FP4");
        return !e || e[0] != '0';
      }();
      static const bool decode_comp_fp4_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_DECODE_COMP_FP4");
        return !e || e[0] != '0';
      }();
      static const int decode_fp4_start = [] {
        int v = 2;
        if (const char* e = std::getenv("BLACKFOLD_DSV41_DECODE_FP4_START_LAYER")) {
          const long p = std::strtol(e, nullptr, 10);
          if (p >= 1 && p <= 10) v = static_cast<int>(p);
        }
        return v;
      }();
      for (int li = decode_fp4_start; li <= cfg.layers - 2; ++li) {
        auto& lay = w.layers[li];
        if (decode_attn_fp4_on) {
          if (!quant_lin(lay.wq_a)) return false;
          if (!quant_lin(lay.wkv)) return false;
          if (!quant_lin(lay.wq_b)) return false;
          if (!quant_lin(lay.idx_wq_b)) return false;
        }
        if (decode_comp_fp4_on) {
          if (!quant_lin(lay.comp_wkv)) return false;
          if (!quant_lin(lay.comp_wgate)) return false;
        }
        for (uint32_t g = 0; g < lay.groups && g < 4; ++g) {
          if (!quant_lin(lay.wo_a[g])) return false;
        }
        if (!quant_lin(lay.wo_b)) return false;
        if (lay.experts.is_native) {
          if (!quant_lin(lay.experts.sh_w1)) return false;
          if (!quant_lin(lay.experts.sh_w3)) return false;
          if (!quant_lin(lay.experts.sh_w2)) return false;
        }
      }
      if (w.dspark.present()) {
        for (auto& dlay : w.dspark.blocks) {
          if (decode_attn_fp4_on) {
            if (!quant_lin(dlay.wq_a)) return false;
            if (!quant_lin(dlay.wkv)) return false;
            if (!quant_lin(dlay.wq_b)) return false;
          }
          for (uint32_t g = 0; g < dlay.groups && g < 4; ++g) {
            if (!quant_lin(dlay.wo_a[g])) return false;
          }
          if (!quant_lin(dlay.wo_b)) return false;
          if (dlay.experts.is_native) {
            if (!quant_lin(dlay.experts.sh_w1)) return false;
            if (!quant_lin(dlay.experts.sh_w3)) return false;
            if (!quant_lin(dlay.experts.sh_w2)) return false;
          }
        }
      }
      if (split.rank == 0 && n_quant > 0) {
        std::fprintf(stderr,
                     "[dsv41] runtime decode-dense MXFP4 (4.5 bpw, L2..L%d): quantized %zu "
                     "matrices (%.1f MiB/rank)\n",
                     cfg.layers - 2, n_quant,
                     static_cast<double>(bytes_quant) / (1024.0 * 1024.0));
      }
    }
    // Runtime 4.25-bpw H_32 Walsh-Hadamard MXFP4 shadow weights for L2..L38 prefill dense GEMM
    // (Cycle 4: XOR-swizzled ldmatrix_x4/x2 + fast 1-pass H_32 quant -> default ON, opt-out via =0).
    static const bool prefill_dense_fp4_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_DENSE_FP4");
      return !e || e[0] != '0';
    }();
    if (prefill_dense_fp4_on && w.is_native && cfg.layers >= 4 && dsv41_ops_device_is_sm120()) {
      size_t n_pf4 = 0;
      size_t bytes_pf4 = 0;
      auto quant_pf4 = [&](Dsv41Linear& lin) -> bool {
        if (!lin.present() || lin.fmt != 1 || (lin.k & 63) != 0 || (lin.n & 31) != 0) return true;
        const size_t q4_bytes = static_cast<size_t>(lin.n) * static_cast<size_t>(lin.k >> 1);
        const size_t s8_bytes = static_cast<size_t>(lin.n) * static_cast<size_t>(lin.k >> 5);
        const uint64_t q4 = take(q4_bytes);
        const uint64_t s8 = take(s8_bytes);
        if (!q4 || !s8) return false;
        if (!Dsv41NativeKernels::quantize_fp8_32x32_to_mxfp4_h32_ue8m0(
                cu_stream(), lin.words, lin.scales, q4, s8, lin.n, lin.k, err)) {
          return false;
        }
        lin.pf4_words = q4;
        lin.pf4_scales = s8;
        ++n_pf4;
        bytes_pf4 += q4_bytes + s8_bytes;
        return true;
      };
      static const bool prefill_comp_fp4_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_COMP_FP4");
        return !e || e[0] != '0';
      }();
      for (int li = 2; li <= cfg.layers - 2; ++li) {
        auto& lay = w.layers[li];
        if (!quant_pf4(lay.wq_a)) return false;
        if (!quant_pf4(lay.wkv)) return false;
        if (!quant_pf4(lay.wq_b)) return false;
        if (!quant_pf4(lay.idx_wq_b)) return false;
        if (prefill_comp_fp4_on) {
          if (!quant_pf4(lay.comp_wkv)) return false;
          if (!quant_pf4(lay.comp_wgate)) return false;
        }
        for (uint32_t g = 0; g < lay.groups && g < 4; ++g) {
          if (!quant_pf4(lay.wo_a[g])) return false;
        }
        if (!quant_pf4(lay.wo_b)) return false;
        if (lay.experts.is_native) {
          if (!quant_pf4(lay.experts.sh_w1)) return false;
          if (!quant_pf4(lay.experts.sh_w3)) return false;
          if (!quant_pf4(lay.experts.sh_w2)) return false;
        }
      }
      if (split.rank == 0 && n_pf4 > 0) {
        std::fprintf(stderr,
                     "[dsv41] runtime prefill-dense MXFP4 H32 (4.25 bpw, L2..L%d): quantized %zu "
                     "matrices (%.1f MiB/rank)\n",
                     cfg.layers - 2, n_pf4,
                     static_cast<double>(bytes_pf4) / (1024.0 * 1024.0));
      }
    }
    // Runtime 4.5-bpw cuBLASLt NVFP4 (VEC16_UE4M3) shadow weights for L2..L38 prefill attention
    // dense GEMMs (260-340 TFLOPS on GB10 SM121a vs 185 TFLOPS H32 MXFP4; default ON, opt-out =0).
    static const bool prefill_nvfp4_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_NVFP4");
      return !e || e[0] != '0';
    }();
    if (prefill_nvfp4_on && w.is_native && cfg.layers >= 4 && dsv41_ops_device_is_sm120()) {
      size_t n_nv = 0;
      size_t bytes_nv = 0;
      auto quant_nv = [&](Dsv41Linear& lin) -> bool {
        if (!lin.present() || lin.fmt != 1 || (lin.k & 63) != 0 || (lin.n & 31) != 0) return true;
        const size_t q4_bytes = static_cast<size_t>(lin.n) * static_cast<size_t>(lin.k >> 1);
        const size_t n_pad128 = ((static_cast<size_t>(lin.n) + 127) / 128) * 128;
        const size_t kb_pad4 = (((static_cast<size_t>(lin.k) >> 4) + 3) / 4) * 4;
        const size_t sf_bytes = n_pad128 * kb_pad4;
        const uint64_t q4 = take(q4_bytes);
        const uint64_t sf = take(sf_bytes);
        if (!q4 || !sf) return false;
        if (!Dsv41NativeKernels::quantize_fp8_32x32_to_nvfp4_ue4m3(
                cu_stream(), lin.words, lin.scales, q4, sf, lin.n, lin.k, err)) {
          return false;
        }
        lin.nvfp4_words = q4;
        lin.nvfp4_scales = sf;
        ++n_nv;
        bytes_nv += q4_bytes + sf_bytes;
        return true;
      };
      static const int nvfp4_start = [] {
        int v = 1;
        if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_NVFP4_START_LAYER")) {
          const long p = std::strtol(e, nullptr, 10);
          if (p >= 1 && p <= 10) v = static_cast<int>(p);
        }
        return v;
      }();
      for (int li = nvfp4_start; li <= cfg.layers - 2; ++li) {
        auto& lay = w.layers[li];
        if (!quant_nv(lay.wq_a)) return false;
        if (!quant_nv(lay.wkv)) return false;
        if (!quant_nv(lay.wq_b)) return false;
        if (!quant_nv(lay.idx_wq_b)) return false;
        if (lay.ratio == 1 && lay.comp_wkv.present()) {
          if (!quant_nv(lay.comp_wkv)) return false;
        }
        for (uint32_t g = 0; g < lay.groups && g < 4; ++g) {
          if (!quant_nv(lay.wo_a[g])) return false;
        }
        if (!quant_nv(lay.wo_b)) return false;
        if (lay.experts.is_native) {
          if (!quant_nv(lay.experts.sh_w1)) return false;
          if (!quant_nv(lay.experts.sh_w3)) return false;
          if (!quant_nv(lay.experts.sh_w2)) return false;
        }
      }
      for (int li = 0; li < cfg.layers; ++li) {
        if (w.layers[li].engram_wkv.present()) {
          if (!quant_nv(w.layers[li].engram_wkv)) return false;
        }
      }
      if (split.rank == 0 && n_nv > 0) {
        std::fprintf(stderr,
                     "[dsv41] runtime prefill-dense cuBLASLt NVFP4 (4.5 bpw, L%d..L%d): quantized "
                     "%zu matrices (%.1f MiB/rank)\n",
                     nvfp4_start, cfg.layers - 2, n_nv,
                     static_cast<double>(bytes_nv) / (1024.0 * 1024.0));
      }
    }
    ch.pre = take(cap * hc * 4);
    ch.pre_a = take(cap * hc * 4);
    ch.pre_f = take(cap * hc * 4);
    ch.post = take(cap * hc * 4);
    ch.comb = take(cap * hc * hc * 4);
    ch.qa = take(cap * l0.wq_a.n * 2);
    ch.y = take(cap * hd * 2);
    ch.qr = take(cap * l0.wq_a.n * 2);
    ch.q = take(cap * hl_stride * hd * 2);
    ch.wsrc = take((cfg.window - 1 + cap) * hd * 2);
    ch.wsrc_f16 = take((cfg.window - 1 + cap) * hd * 2);
    ch.wlo = take(8);
    ch.o = take(cap * hl_stride * hd * 2);
    ch.u = take(cap * groups * o_lora * 2);
    ch.pa = take(cap * d * 4);
    ch.ga = take((use_rdma_sum() ? 1 : split.world) * cap * d * 4);
    ch.neg = take(cap * 8);
    ch.ring_idx = take((cfg.window + kRingExtra) * 8);
    ch.rslot = take(kRingExtra * 8);
    ch.pm_ = take(kRingExtra * hl_stride * tri::kAttnSplits * 4);
    ch.pl_ = take(kRingExtra * hl_stride * tri::kAttnSplits * 4);
    ch.po_ = take(kRingExtra * hl_stride * tri::kAttnSplits * hd * 4);
    ch.logits = take(cap * cfg.experts * 4);
    ch.pick = take(cap * sl * 4);
    ch.wts = take(cap * sl * 4);
    ch.pm = take(cap * d * 4);
    ch.gm = take((use_rdma_sum() ? 1 : split.world) * cap * d * 4);
    ch.gl = take(16 * (d / 256) * cfg.experts * 4);

    // Compressed chunk scratch
    size_t min_ratio = 0;
    for (const auto& lay : w.layers) {
      if (lay.ratio != 0 && (min_ratio == 0 || lay.ratio < min_ratio)) min_ratio = lay.ratio;
    }
    if (min_ratio != 0) {
      const size_t ih = cfg.index_heads * cfg.index_head_dim;
      ch.max_comp = pool_cap / min_ratio;
      ch.kvc = take(cap * hd * 4);
      ch.scc = take(cap * hd * 4);
      ch.lat = take(cap * hd * 2);
      ch.lat2 = take(cap * hd * 2);
      ch.ik = take(cap * cfg.index_head_dim * 2);
      ch.groups = take(cap * 8);
      ch.gpos = take(cap * 8);
      ch.raw_idx = take(kRawRows * 8);
      ch.iq = take(cap * ih * 2);
      ch.iq4_bytes = cap * ih * 2;
      ch.iq4 = take(ch.iq4_bytes);
      ch.wl = take(cap * cfg.index_heads * 4);
      ch.iw = take(cap * cfg.index_heads * 2);
      ch.vis = take(cap * 8);
      ch.vis_blk = take(cap * 8);
      const size_t ke = std::min(cap * ch.max_comp, kKeyElems);
      ch.keys = take(ke * 8);
      ch.score = take(ke * 4);
      ch.tmax = take((ke / tri::kIndexTile + cap) * 8);
      ch.cidx = take(cap * cfg.index_topk * 8);
      ch.ktop = take(cap * cfg.index_topk * 8);
      ch.cidxp = take(cap * (cfg.index_topk + 16) * 8);
      const size_t cb = cfg.candidate_block;
      ch.pool_ms = (ch.max_comp + cb - 1) / cb;
      if (ch.pool_ms > static_cast<size_t>(cfg.candidate_blocks)) {
        ch.pool = take(cap * ch.pool_ms);
        ch.bmax = take(std::max(16 * ch.pool_ms, kKeyElems / cb + cap) * 4);
        ch.pidx = take(std::min<size_t>(cap, 1024) * cfg.candidate_blocks * 8);
      }
      ch.every = take(cap * 8);
      std::vector<int64_t> ev(cap, tri::kEveryVis);
      if (!upload(ch.every, ev.data(), cap * 8, err)) return false;
      if (tri::prunes(ch.max_comp, cfg.index_topk)) {
        ch.pbufs.tpos = take(kPrunedRows * cfg.index_topk * 8);
        ch.pbufs.cand = take(kPrunedRows * cfg.index_topk * tri::kIndexTile * 8);
        ch.pbufs.every = ch.every;
      }
    }

    // Engram chunk scratch
    for (const auto& lay : w.layers) {
      if (!lay.engram_wkv.present()) continue;
      ch.eb = take(cap * lay.engram_wkv.k * 2);
      ch.ek = take(cap * lay.engram_wkv.n * 4);
      ch.ekg = take((use_rdma_sum() ? 1 : split.world) * cap * lay.engram_wkv.n * 4);
      ch.kv = take(cap * lay.engram_wkv.n * 2);
      break;
    }

    // Prompt experts scratch + decode experts scratch
    if (w.is_native) {
      const auto& ex = l0.experts;
      native_moe_scratch = take(cap * sl * ex.width * 2);
      if (!native_moe_scratch) return false;
    } else {
      const auto& ex = l0.experts;
      const size_t p = cap * sl;
      const size_t maxu = std::min<size_t>(p, ex.count);
      ch.xs.rows = cap;
      ch.xs.slots = sl;
      const size_t sz[11] = {
          2 * p * ex.dims,
          2 * p * ex.dims,
          2 * p * ex.width,
          4 * Exl3PromptScratch::prompt_z_floats(ex.dims, ex.width) * p,
          4,
          4 * maxu,
          4,
          4 * ex.count,
          4 * maxu * (((cap + 127) / 128) * 128),
          8 * Exl3PromptScratch::list_len(p, maxu, 64),
          8 * Exl3PromptScratch::list_len(p, maxu, 32),
      };
      uint64_t* flds[11] = {&ch.xs.xg,    &ch.xs.xu,      &ch.xs.xd,      &ch.xs.z,
                            &ch.xs.no_y,  &ch.xs.ids,     &ch.xs.count,   &ch.xs.counts,
                            &ch.xs.members, &ch.xs.work_gu, &ch.xs.work_d};
      for (int i = 0; i < 11; ++i) {
        *flds[i] = take(sz[i]);
        if (!*flds[i]) return false;
        if (i < 8) {
          if (!memset8(*flds[i], 0, sz[i], err)) return false;
        } else if (i == 8) {
          if (!memset8(*flds[i], 0xff, sz[i], err)) return false;
        }
      }
      if (!alloc_decode_scratch(ex, sl, ch.xsd, err)) return false;
    }

    // Prefill workspace + Hadamard + cuBLAS workspace
    size_t max_xk = 0, max_kn = 0;
    for (const auto& lay : w.layers) {
      const Dsv41Linear all[] = {lay.wq_a,   lay.wkv,      lay.wq_b,      lay.wo_b,
                                 lay.wo_a[0], lay.wo_a[1], lay.wo_a[2],   lay.wo_a[3],
                                 lay.comp_wkv, lay.comp_wgate, lay.idx_wq_b, lay.idx_wk,
                                 lay.engram_wkv, lay.experts.sh_w1, lay.experts.sh_w3,
                                 lay.experts.sh_w2};
      for (const auto& l : all) {
        if (!l.present()) continue;
        max_xk = std::max<size_t>(max_xk, l.k);
        max_kn = std::max<size_t>(max_kn, size_t(l.k) * l.n);
      }
    }
    if (opts.use_dspark && w.dspark.present()) {
      if (w.dspark.main_proj.present()) {
        max_kn = std::max<size_t>(max_kn, size_t(w.dspark.main_proj.k) * w.dspark.main_proj.n);
      }
      for (const auto& lay : w.dspark.blocks) {
        const Dsv41Linear dl[] = {lay.wq_a,   lay.wkv,      lay.wq_b,      lay.wo_b,
                                  lay.wo_a[0], lay.wo_a[1], lay.wo_a[2],   lay.wo_a[3],
                                  lay.experts.sh_w1, lay.experts.sh_w3, lay.experts.sh_w2};
        for (const auto& l : dl) {
          if (!l.present()) continue;
          max_kn = std::max<size_t>(max_kn, size_t(l.k) * l.n);
        }
      }
    }
    if (!w.is_native) {
      ch.ws_xh = take(cap * max_xk * 2);
    }
    ch.ws_w = take(max_kn * 2);
    ch.ws_h = take(128 * 128 * 2);
    ch.blas_ws = take(kBlasWorkspaceBytes);

    uint16_t had[128 * 128];
    build_hadamard_bf16(had);
    if (!upload(ch.ws_h, had, sizeof(had), err)) return false;
    if (!memset8(ch.neg, 0xff, cap * 8, err)) return false;

    // Split-K counters & grouped linear workspace (EXL3 only)
    size_t max_gk = 0, max_gz = 0;
    if (!w.is_native) {
      for (const auto& lay : w.layers) {
        if (!add_layer_linears(lay, max_gk, max_gz, err)) return false;
      }
      if (!add_linear_counter(w.head, max_gk, max_gz, err)) return false;
    }
    ch.head_x = take(d * 2);
    ch.head_l = take(w.head.n * 4);
    ch.head_g = take(split.world * w.head.n * 4);
    hid_tmp_bf16 = take(d * 2);
    hid_layers_f32 = take(static_cast<size_t>(cfg.layers) * d * 4);
    hid_final_f32 = take(d * 4);
    eval_targets_dev = take(cap * sizeof(int32_t));
    eval_lp_dev = take(cap * sizeof(float));
    exact_head_g = take(static_cast<size_t>(cfg.vocab) * sizeof(float));

    if (!w.is_native && opts.use_dspark && w.dspark.present()) {
      size_t kv_k = 0;
      std::vector<Dsv41Linear> kvs;
      for (const auto& lay : w.dspark.blocks) {
        if (!add_layer_linears(lay, max_gk, max_gz, err)) return false;
        kvs.push_back(lay.wkv);
        kv_k += lay.wkv.k;
      }
      max_gk = std::max(max_gk, kv_k);
      max_gz = std::max(max_gz, Dsv41Exl3Kernels::linear_z_floats(kvs, 128));
      if (!add_linear_counter(w.dspark.main_proj, max_gk, max_gz, err)) return false;
    }
    ch.taps = take(std::max<size_t>(cfg.dspark_taps.size(), 1) * cap * d * 2);
    if (!w.is_native) {
      ch.gxh = take(128 * max_gk * 2);
      ch.gz = take(std::max<size_t>(max_gz, 1) * 4);
    }

    // cuBLAS handle
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(blas, reinterpret_cast<void*>(ch.blas_ws), kBlasWorkspaceBytes) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS) {
      err = "cuBLAS init failed";
      return false;
    }

    // Compressed caches & window rings (multi-slot continuous batching)
    caches.cap = pool_cap;
    const size_t req_slots = std::clamp<size_t>(
        opts.max_batch_slots == 0 ? 1u : opts.max_batch_slots, 1u, kRoundMaxRows);
    const size_t p_align = std::max<size_t>(1024, prefix_align());
    if (req_slots > 1 && pool_cap >= req_slots * 4096) {
      max_slots = static_cast<uint32_t>(req_slots);
      slot_cap = (pool_cap / max_slots) / p_align * p_align;
    } else {
      max_slots = 1;
      slot_cap = pool_cap;
    }
    slots.assign(max_slots, SlotState{});
    dpool_owner_slot = -1;

    for (int i = 0; i < cfg.layers; ++i) {
      if (!w.layers[i].comp_wkv.present()) continue;
      const size_t r = w.layers[i].ratio;
      const size_t rows = std::max(pool_cap / r + 2, static_cast<size_t>(max_slots) * slot_comp_stride(r));
      caches.comp_codes[i] = take(rows * hd / 2);
      caches.comp_scales[i] = take(rows * hd / 16);
      if (w.layers[i].idx_wk.present()) {
        caches.idx_codes[i] = take(rows * cfg.index_head_dim / 2);
        caches.idx_scales[i] = take(rows * cfg.index_head_dim / 32);
      }
      if (r > 1) {
        caches.raw_kv[i] = take(static_cast<size_t>(max_slots) * kRawRows * hd * 4);
        caches.raw_score[i] = take(static_cast<size_t>(max_slots) * kRawRows * hd * 4);
      }
    }
    rings.resize(cfg.layers);
    const size_t ring_bytes = static_cast<size_t>(max_slots) * (cfg.window + kRingExtra) * hd * 2;
    for (int i = 0; i < cfg.layers; ++i) {
      rings[i] = take(ring_bytes);
      if (!rings[i]) return false;
    }

    // Round buffers
    {
      const size_t R = kRoundMaxRows;
      const size_t nb_max = bucket_for(pool_cap, pool_cap);
      rd.glue = take(kGlueCount * R * 8);
      rd.inputs = take(5 * R * 8);
      rd.zero = take(8);
      if (!memset8(rd.zero, 0, 8, err)) return false;
      rd.h = take(R * hc * d * 2);
      rd.h_alt = take(R * hc * d * 2);
      rd.x = take(R * d * 2);
      rd.part = take(R * tri::kHcBlocks * 32 * 4);
      rd.pre = take(R * hc * 4);
      rd.pre_a = take(R * hc * 4);
      rd.pre_f = take(R * hc * 4);
      rd.post = take(R * hc * 4);
      rd.comb = take(R * hc * hc * 4);
      rd.qa = take(R * cfg.q_lora * 2);
      rd.ykv = take(R * hd * 2);
      rd.ckv = take(R * hd * 4);
      rd.cgate = take(R * hd * 4);
      rd.qr = take(R * cfg.q_lora * 2);
      rd.kout = take(R * hd * 2);
      rd.xhq = take(2 * R * cfg.q_lora * 2);
      rd.q = take(R * hl_stride * hd * 2);
      rd.iq = take(R * cfg.index_heads * cfg.index_head_dim * 2);
      rd.iq4 = take(R * cfg.index_heads * cfg.index_head_dim * 2);
      rd.iw = take(R * cfg.index_heads * 2);
      rd.keys = take(R * nb_max * 8);
      rd.score = take(R * nb_max * 4);
      rd.cand = take(R * (nb_max / cfg.candidate_block + 1));
      rd.bmax = take(R * (nb_max / cfg.candidate_block + 1) * 4);
      rd.pidx = take(R * cfg.candidate_blocks * 8);
      rd.cblk = take(R * cfg.candidate_blocks * 4);
      rd.cidx = take(R * cfg.index_topk * 8);
      rd.ktop = take(R * cfg.index_topk * 8);
      rd.tmax = take(R * (nb_max / tri::kIndexTile + 1) * 8);
      rd.pbufs.tpos = take(R * cfg.index_topk * 8);
      rd.pbufs.cand = take(R * cfg.index_topk * tri::kIndexTile * 8);
      rd.pbufs.every = take(R * 8);
      std::vector<int64_t> ev(R, tri::kEveryVis);
      if (!upload(rd.pbufs.every, ev.data(), R * 8, err)) return false;
      rd.kvg = take(R * 2 * hd * 4);
      rd.sg = take(R * 2 * hd * 4);
      rd.lat2 = take(R * hd * 2);
      rd.lat = take(R * hd * 2);
      rd.ikp = take(R * cfg.index_head_dim * 2);
      rd.ik = take(R * cfg.index_head_dim * 2);
      rd.o = take(R * hl_stride * hd * 2);
      rd.pm_ = take(R * hl_stride * tri::kAttnSplits * 4);
      rd.pl_ = take(R * hl_stride * tri::kAttnSplits * 4);
      rd.po_ = take(R * hl_stride * tri::kAttnSplits * hd * 4);
      size_t wo_k = 0;
      for (uint32_t g = 0; g < groups; ++g) wo_k += l0.wo_a[g].k;
      rd.xhwo = take(R * wo_k * 2);
      rd.xb = take(R * l0.wo_b.k * 2);
      rd.u = take(R * groups * o_lora * 2);
      rd.pa = take(R * d * 4);
      rd.ga = take(split.world * R * d * 4);
      rd.gl = take(R * (d / 256) * cfg.experts * 4);
      rd.pick = take(R * sl * 4);
      rd.mw = take(R * sl * 4);
      rd.pm = take(R * d * 4);
      rd.gm = take(split.world * R * d * 4);
      for (const auto& lay : w.layers) {
        if (!lay.engram_wkv.present()) continue;
        rd.e_in = take(R * lay.engram_wkv.k * 2);
        rd.ek = take(R * lay.engram_wkv.n * 4);
        rd.ekg = take(split.world * R * lay.engram_wkv.n * 4);
        rd.ekv = take(R * lay.engram_wkv.n * 2);
        break;
      }
      rd.xc = take(R * d * 2);
      rd.hl = take(R * w.head.n * 4);
      rd.hg = take(split.world * R * w.head.n * 4);
      rd.logits = take(R * split.world * w.head.n * 4);
      rd.taps = take(R * std::max<size_t>(cfg.dspark_taps.size(), 1) * d * 2);
      rd.tree_meta = take(8 * 8);
      rd.alt_commit_layers = take(static_cast<size_t>(cfg.layers) * sizeof(AltCommitLayer));
      {
        std::vector<AltCommitLayer> h_acl(cfg.layers);
        for (int li = 0; li < cfg.layers; ++li) {
          h_acl[li].ring = rings[li];
          h_acl[li].comp_codes = caches.comp_codes[li];
          h_acl[li].comp_scales = caches.comp_scales[li];
          h_acl[li].idx_codes = caches.idx_codes[li];
          h_acl[li].idx_scales = caches.idx_scales[li];
          h_acl[li].raw_kv = caches.raw_kv[li];
          h_acl[li].raw_score = caches.raw_score[li];
          h_acl[li].ratio = w.layers[li].ratio;
          h_acl[li].has_comp = w.layers[li].comp_wkv.present() ? 1 : 0;
          h_acl[li].has_idx = w.layers[li].idx_wk.present() ? 1 : 0;
        }
        if (!upload(rd.alt_commit_layers, h_acl.data(),
                    h_acl.size() * sizeof(AltCommitLayer), err)) {
          return false;
        }
      }

      rd.wo_suh.resize(cfg.layers);
      if (!w.is_native) {
        for (int li = 0; li < cfg.layers; ++li) {
          size_t wk = 0;
          for (uint32_t g = 0; g < w.layers[li].groups; ++g) wk += w.layers[li].wo_a[g].k;
          uint64_t dst = take(wk * 2);
          size_t off = 0;
          for (uint32_t g = 0; g < w.layers[li].groups; ++g) {
            const auto& wo = w.layers[li].wo_a[g];
            cudaMemcpyAsync(reinterpret_cast<void*>(dst + off * 2),
                            reinterpret_cast<const void*>(wo.suh), wo.k * 2,
                            cudaMemcpyDeviceToDevice, stream);
            off += wo.k;
          }
          rd.wo_suh[li] = dst;
        }
      }

      if (cudaEventCreateWithFlags(&rd.fork_ev, cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&rd.join_ev, cudaEventDisableTiming) != cudaSuccess) {
        err = "cudaEventCreate failed";
        return false;
      }
      if (opts.use_side_stream) {
        if (cudaStreamCreateWithFlags(&rd.side_stream, cudaStreamNonBlocking) != cudaSuccess) {
          err = "side cudaStreamCreate failed";
          return false;
        }
      }
      if (cudaStreamCreateWithFlags(&rd.pf_stream, cudaStreamNonBlocking) != cudaSuccess ||
          cudaEventCreateWithFlags(&rd.pf_fork_ev, cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&rd.pf_join_ev, cudaEventDisableTiming) != cudaSuccess) {
        err = "prefetch stream/event create failed";
        return false;
      }
    }

    // DSpark Drafter + DraftPool
    if (opts.use_dspark && w.dspark.present()) {
      const auto& ds = w.dspark;
      dpool.stages = ds.blocks.size();
      dpool.ring = cfg.window + kRingExtra;
      dpool.hd = hd;
      for (size_t j = 0; j < dpool.stages; ++j) {
        dpool.rings[j] = take(static_cast<size_t>(max_slots) * dpool.ring * hd * 2);
      }

      const auto& b0 = ds.blocks[0];
      const size_t dhl = b0.wq_b.n / hd;
      const size_t dhl_stride = std::max<size_t>(dhl, 32);
      dr.n = kMaxDraftBlock;
      dr.max_rows = std::max<size_t>(64, kMaxDraftBlock);
      const size_t DR = dr.max_rows;
      dr.noise = cfg.dspark_noise;
      dr.topk = cfg.draft_top_k;
      dr.slots_moe = cfg.draft_top_k + 1;
      dr.taps_w = cfg.dspark_taps.size() * d;

      dr.rows = take(6 * DR * 8);
      dr.bidx = take(DR * kPickPad * 8);
      dr.wlo = take(8);
      if (!memset8(dr.wlo, 0, 8, err)) return false;
      dr.h = take(DR * hc * d * 2);
      dr.h_alt = take(DR * hc * d * 2);
      dr.x = take(DR * d * 2);
      dr.part = take(DR * tri::kHcBlocks * 32 * 4);
      dr.pre = take(DR * hc * 4);
      dr.pre_a = take(DR * hc * 4);
      dr.pre_f = take(DR * hc * 4);
      dr.post = take(DR * hc * 4);
      dr.comb = take(DR * hc * hc * 4);
      dr.qa = take(DR * b0.wq_a.n * 2);
      dr.ykv = take(DR * hd * 2);
      dr.qr = take(DR * b0.wq_a.n * 2);
      dr.xhq = take(DR * b0.wq_b.k * 2);
      dr.q = take(DR * dhl_stride * hd * 2);
      dr.kvb = take(DR * hd * 2);
      dr.o = take(DR * dhl_stride * hd * 2);
      dr.pm_ = take(DR * dhl_stride * tri::kAttnSplits * 4);
      dr.pl_ = take(DR * dhl_stride * tri::kAttnSplits * 4);
      dr.po_ = take(DR * dhl_stride * tri::kAttnSplits * hd * 4);
      dr.u = take(DR * b0.groups * b0.wo_a[0].n * 2);
      dr.xb = take(DR * b0.wo_b.k * 2);
      dr.pa = take(DR * d * 4);
      dr.ga = take(split.world * DR * d * 4);
      const size_t ne = b0.experts.count - 1;
      dr.gl = take(std::max<size_t>(16 * (d / 256), DR) * ne * 4);
      dr.xf = take(DR * d * 4);
      for (size_t j = 0; j < ds.blocks.size(); ++j) {
        dr.gate_f[j] = take(ne * d * 2);
        launch_f16_to_bf16(ds.blocks[j].gate_w, dr.gate_f[j], ne * d, cu_stream());
      }
      dr.pick = take(DR * dr.slots_moe * 4);
      dr.mw = take(DR * dr.slots_moe * 4);
      dr.pm = take(DR * d * 4);
      dr.gm = take(split.world * DR * d * 4);
      if (w.is_native) {
        native_dr_moe_scratch = take(DR * dr.slots_moe * b0.experts.width * 2);
        if (!native_dr_moe_scratch) return false;
      } else {
        if (!alloc_decode_scratch(b0.experts, dr.slots_moe, dr.xsd, err)) return false;
      }

      dr.xc = take(DR * d * 2);
      dr.xn = take(DR * d * 2);
      dr.local = take(DR * w.head.n * 4);

      // Markov bias cache (256 frequent tokens)
      uint64_t none_buf = take(cfg.vocab * 4);
      if (!memset8(none_buf, 0xff, cfg.vocab * 4, err)) return false;
      dr.mk.init(cfg, split, ds.markov_head, ds.markov_embed, none_buf);
      constexpr size_t kMkCache = 256;
      uint64_t tok_dev = take(kMkCache * 8);
      if (!upload(tok_dev, kMarkovCachedTokens, kMkCache * 8, err)) return false;
      uint64_t cache_dev = take(kMkCache * dr.mk.cols * 2);
      uint64_t slot_dev = take(cfg.vocab * 4);
      std::vector<int32_t> slot_host(cfg.vocab, -1);
      for (size_t j = 0; j < kMkCache; ++j) {
        if (kMarkovCachedTokens[j] >= 0 && kMarkovCachedTokens[j] < cfg.vocab)
          slot_host[kMarkovCachedTokens[j]] = static_cast<int32_t>(j);
      }
      if (!upload(slot_dev, slot_host.data(), cfg.vocab * 4, err)) return false;
      if (!dr.mk.fill(tctx(), tok_dev, kMkCache, cache_dev, slot_dev, err)) return false;

      const size_t mk_p = std::max(dr.mk.n_part, dr.mk.bp);
      dr.msc.pv = take(kMaxDraftBatch * mk_p * 4);
      dr.msc.pi = take(kMaxDraftBatch * mk_p * 4);
      dr.msc.send = take(kMaxDraftBatch * 4 * 4);
      dr.msc.stage = take(kMaxDraftBatch * dr.mk.cols * 2);
      if (!memset8(dr.msc.send, 0, kMaxDraftBatch * 4 * 4, err)) return false;
      dr.mg = take(split.world * kMaxDraftBatch * 4 * 4);
      dr.out = take(kMaxDraftBatch * (kMaxDraftBlock + 1) * 8);
      dr.tree_s1 = take(split.world * 4 * 4);
      dr.tree_s2 = take(split.world * 4 * 4);
      dr.tree_saved_logit = take(4);
      dr.tree_alt_out = take(2 * 8);

      const size_t mrank = cfg.markov_rank;
      dr.embs = take(DR * mrank * 2);
      dr.xcf = take(DR * d * 4);
      dr.ef = take(DR * mrank * 4);
      dr.conf_in = take(DR * (d + mrank) * 4);
      dr.confw = take((d + mrank) * 4);
      launch_f16_to_f32(ds.conf, dr.confw, d + mrank, cu_stream());
      dr.conf = take(DR * 4);

      const size_t ring_sz = cfg.window + kRingExtra;
      dr.at = take(ring_sz * dr.taps_w * 2);
      dr.ay = take(ring_sz * d * 2);
      dr.ax = take(ring_sz * d * 2);
      for (size_t j = 0; j < ds.blocks.size(); ++j) dr.ak[j] = take(ring_sz * hd * 2);
      dr.ao = take(ring_sz * hd * 2);
      dr.apos = take(ring_sz * 8);
      dr.arows = take(ring_sz * 8);
    }

    amax_dev = take(kRoundMaxRows * 4);
    rd.relax_drafts = take(kRoundMaxRows * 4);
    if (!err.empty()) return false;
    if (!memset8(rd.relax_drafts, 0xff, kRoundMaxRows * 4, err)) return false;
    if (!clear_state_caches(true, err)) return false;

    // Pinned host buffers for zero-stall per-round HtoD / DtoH copies
    cudaMallocHost(&pin_glue, kGlueCount * kRoundMaxRows * sizeof(int64_t));
    cudaMallocHost(&pin_inputs, 5 * kRoundMaxRows * sizeof(int64_t));
    pin_chunk_cap = cap;
    cudaMallocHost(&pin_ids, cap * sizeof(int64_t));
    cudaMallocHost(&pin_pos, cap * sizeof(int64_t));
    cudaMallocHost(&pin_vis[0], cap * sizeof(int64_t));
    cudaMallocHost(&pin_vis[1], cap * sizeof(int64_t));
    cudaEventCreateWithFlags(&pin_chunk_ev, cudaEventDisableTiming);
    pin_chunk_armed = false;
    cudaEventCreateWithFlags(&pin_vis_ev[0], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&pin_vis_ev[1], cudaEventDisableTiming);
    pin_vis_armed[0] = pin_vis_armed[1] = false;
    pin_engram_elems = cap * split.engram_rows(cfg);
    cudaMallocHost(&pin_engram[0], std::max<size_t>(pin_engram_elems, 16) * sizeof(uint16_t));
    cudaMallocHost(&pin_engram[1], std::max<size_t>(pin_engram_elems, 16) * sizeof(uint16_t));
    cudaEventCreateWithFlags(&eng_upload_ev[0], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&eng_upload_ev[1], cudaEventDisableTiming);
    eng_upload_armed[0] = eng_upload_armed[1] = false;
    pin_engram_dec_elems = kRoundMaxRows * split.engram_rows(cfg);
    cudaMallocHost(&pin_engram_dec[0],
                   std::max<size_t>(pin_engram_dec_elems, 16) * sizeof(uint16_t));
    cudaMallocHost(&pin_engram_dec[1],
                   std::max<size_t>(pin_engram_dec_elems, 16) * sizeof(uint16_t));
    cudaEventCreateWithFlags(&eng_dec_upload_ev[0], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&eng_dec_upload_ev[1], cudaEventDisableTiming);
    eng_dec_upload_armed[0] = eng_dec_upload_armed[1] = false;
    cudaMallocHost(&pin_dr_hv, 6 * dr.max_rows * sizeof(int64_t));
    cudaMallocHost(&pin_dr_hb, dr.max_rows * kPickPad * sizeof(int64_t));
    cudaMallocHost(&pin_dr_ho, kMaxDraftBatch * (kMaxDraftBlock + 1) * sizeof(int64_t));
    cudaMallocHost(&pin_dr_apos, kRoundMaxRows * sizeof(int64_t));
    cudaMallocHost(&pin_dr_arows, kRoundMaxRows * sizeof(int64_t));
    cudaMallocHost(&pin_dr_conf, kMaxDraftBatch * kMaxDraftBlock * sizeof(float));
    cudaMallocHost(&pin_dr_scores, 2 * split.world * 4 * sizeof(float));
    cudaMallocHost(&pin_tree_meta, 8 * sizeof(int64_t));
    cudaMallocHost(&pin_amax, kRoundMaxRows * sizeof(uint32_t));
    cudaMallocHost(&pin_relax, kRoundMaxRows * sizeof(int32_t));
    start_engram_worker();

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "initial CUDA sync failed";
      return false;
    }

    host_pos.resize(cap);
    host_ids64.resize(cap);
    host_logits.resize(kRoundMaxRows * cfg.vocab);
    // Pre-warm cuBLASLt NVFP4 heuristic autotuning for standard prefill chunk shapes (8192, 16384)
    // once at startup so the first cold prefill never pays one-time algorithm selection overhead.
    if (w.is_native && w.layers.size() > 2 && ch.cap >= 8192 && ch.x && ch.pa) {
      const auto& lay = w.layers[2];
      const size_t hl = split.heads(cfg);
      const size_t hl_stride = std::max<size_t>(hl, 32);
      const size_t uw = lay.groups * lay.wo_a[0].n;
      const size_t m_list[2] = {8192, 16384};
      std::string dummy_err;
      for (size_t m_pw : m_list) {
        if (m_pw > ch.cap) continue;
        const size_t sp_pw = m_pw / static_cast<size_t>(split.world);
        if (lay.wq_a.nvfp4_words) {
          (void)mm_rows(sp_pw / 2, lay.wq_a, ch.x, cfg.hidden, ch.qa, false, lay.wq_a.n, dummy_err);
          (void)mm_rows(sp_pw, lay.wq_a, ch.x, cfg.hidden, ch.qa, false, lay.wq_a.n, dummy_err);
        }
        if (lay.wkv.nvfp4_words) {
          (void)mm_rows(sp_pw / 2, lay.wkv, ch.x, cfg.hidden, ch.kv, false, cfg.head_dim,
                        dummy_err);
          (void)mm_rows(sp_pw, lay.wkv, ch.x, cfg.hidden, ch.kv, false, cfg.head_dim, dummy_err);
        }
        if (lay.wq_b.nvfp4_words) {
          (void)mm_rows(m_pw, lay.wq_b, ch.qr, lay.wq_a.n, ch.q, false, hl_stride * cfg.head_dim,
                        dummy_err);
          if (hl != hl_stride) {
            (void)mm_rows(m_pw, lay.wq_b, ch.qr, lay.wq_a.n, ch.q, false, hl * cfg.head_dim,
                          dummy_err);
          }
        }
        if (lay.idx_wq_b.nvfp4_words)
          (void)mm_rows(sp_pw, lay.idx_wq_b, ch.qr, lay.wq_a.n, ch.iq, false, lay.idx_wq_b.n,
                        dummy_err);
        if (lay.wo_a[0].nvfp4_words)
          (void)mm_rows(m_pw, lay.wo_a[0], ch.o, hl_stride * cfg.head_dim, ch.u, false, uw,
                        dummy_err);
        if (lay.wo_b.nvfp4_words) {
          (void)mm_rows(sp_pw / 2, lay.wo_b, ch.u, uw, ch.pa, false, cfg.hidden, dummy_err);
          (void)mm_rows(sp_pw, lay.wo_b, ch.u, uw, ch.pa, false, cfg.hidden, dummy_err);
          (void)mm_rows(m_pw, lay.wo_b, ch.u, uw, ch.pa, false, cfg.hidden, dummy_err);
        }
        if (lay.ratio == 1 && lay.comp_wkv.nvfp4_words)
          (void)mm_rows(sp_pw, lay.comp_wkv, ch.x, cfg.hidden, ch.lat2, false, cfg.head_dim,
                        dummy_err);
        if (ch.lat && ch.lat2 && lay.idx_wk.present())
          (void)mm_rows(sp_pw, lay.idx_wk, ch.lat, cfg.head_dim, ch.lat2, false,
                        cfg.index_head_dim, dummy_err);
        if (gate_w_bf16[2] && ch.logits)
          (void)blas_bf16_xwT_f32(ch.x, gate_w_bf16[2], ch.logits, sp_pw, cfg.hidden, cfg.experts,
                                  cfg.experts, dummy_err);
        if (lay.experts.sh_w1.nvfp4_words)
          (void)mm_rows(m_pw, lay.experts.sh_w1, ch.x, cfg.hidden, ch.pm, false,
                        lay.experts.sh_w1.n, dummy_err);
        if (lay.experts.sh_w2.nvfp4_words)
          (void)mm_rows(m_pw, lay.experts.sh_w2, ch.x, lay.experts.sh_w2.k, ch.pm, false,
                        cfg.hidden, dummy_err);
        if (w.layers.size() > 1 && w.layers[1].engram_wkv.nvfp4_words && ch.eb && ch.ek) {
          (void)mm_rows(sp_pw / 2, w.layers[1].engram_wkv, ch.eb, w.layers[1].engram_wkv.k, ch.ek,
                        false, w.layers[1].engram_wkv.n, dummy_err);
          (void)mm_rows(m_pw / 2, w.layers[1].engram_wkv, ch.eb, w.layers[1].engram_wkv.k, ch.ek,
                        false, w.layers[1].engram_wkv.n, dummy_err);
          (void)mm_rows(m_pw, w.layers[1].engram_wkv, ch.eb, w.layers[1].engram_wkv.k, ch.ek, false,
                        w.layers[1].engram_wkv.n, dummy_err);
        }
      }
      // Also pre-warm L20..L39 replay shape (M=128) & r==2 comp_wkv so first cold 8K chunk has zero stall
      if (lay.experts.sh_w1.nvfp4_words)
        (void)mm_rows(cfg.window, lay.experts.sh_w1, ch.x, cfg.hidden, ch.pm, false,
                      lay.experts.sh_w1.n, dummy_err);
      if (lay.experts.sh_w2.nvfp4_words)
        (void)mm_rows(cfg.window, lay.experts.sh_w2, ch.x, lay.experts.sh_w2.k, ch.pm, false,
                      cfg.hidden, dummy_err);
      if (ch.kvc) {
        for (int li = 0; li < cfg.layers; ++li) {
          if (w.layers[li].ratio == 2 && w.layers[li].comp_wkv.present()) {
            (void)mm_rows(4096, w.layers[li].comp_wkv, ch.x, cfg.hidden, ch.kvc, true, cfg.head_dim,
                          dummy_err);
            break;
          }
        }
      }
      native.invalidate_quant_cache();
      cudaStreamSynchronize(stream);
    }
    prefix_cache.set_max_checkpoints(bf::auto_kv_checkpoint_slots(bf::detect_host_ram_bytes()));
    if (!opts.model_dir.empty()) {
      bf::SafetensorsStore vis_store;
      std::string vis_err;
      if (vis_store.open(opts.model_dir, vis_err)) {
        if (split.rank == 0) {
          std::string ve;
          if (!vision.load(vis_store, cfg.hidden, ve)) {
            std::fprintf(stderr, "blackfold-dsv41: warning: vision load failed (%s)\n", ve.c_str());
          }
        }
        bool all_vl = (cfg.layers > 0);
        for (int li = 0; li < cfg.layers; ++li) {
          const bf::TensorView* tv =
              vis_store.find("layers." + std::to_string(li) + ".ffn.gate.bias_vl");
          if (!tv || tv->dtype != bf::DType::F32 ||
              tv->nbytes != static_cast<size_t>(cfg.experts) * sizeof(float)) {
            all_vl = false;
            break;
          }
        }
        if (all_vl) {
          const size_t stride = static_cast<size_t>(cfg.experts) * sizeof(float);
          const size_t total = static_cast<size_t>(cfg.layers) * stride;
          if (cudaMalloc(&gate_b_vl_arena, total) == cudaSuccess) {
            gate_b_vl.resize(cfg.layers, 0ull);
            for (int li = 0; li < cfg.layers; ++li) {
              const bf::TensorView* tv =
                  vis_store.find("layers." + std::to_string(li) + ".ffn.gate.bias_vl");
              auto* dst =
                  static_cast<uint8_t*>(gate_b_vl_arena) + static_cast<size_t>(li) * stride;
              cudaMemcpy(dst, tv->data, stride, cudaMemcpyHostToDevice);
              gate_b_vl[li] = reinterpret_cast<uint64_t>(dst);
            }
            if (split.rank == 0) {
              std::fprintf(stderr, "blackfold-dsv41: loaded %d layers gate.bias_vl (%.1f KiB)\n",
                           cfg.layers, double(total) / 1024.0);
            }
          }
        }
      }
    }
    loaded = true;
    std::fprintf(stderr,
                 "blackfold-dsv41: rank %u/%u READY | weights %.2f GiB | arena %.2f GiB | "
                 "rdma=%u rails x %u qps (max=%.1f MiB, ov=%d/%zu/%zu) | pool_cap=%zu | "
                 "chunk_cap=%zu | slots=%u (slot_cap=%zu) | dspark=%d | spec=%s | dual_sam=%d | "
                 "graphs=%d | side=%d\n",
                 split.rank, split.world, double(w.total_bytes) / (1024.0 * 1024.0 * 1024.0),
                 double(arena.used_bytes()) / (1024.0 * 1024.0 * 1024.0), rdma.num_rails(),
                 rdma.qps_per_peer(), double(rdma.max_slot_bytes()) / (1024.0 * 1024.0),
                 rdma_overlap_enabled() ? 1 : 0, rdma_overlap_attn_bands(),
                 rdma_overlap_moe_bands(), opts.pool_cap, ch.cap, max_slots, slot_cap,
                 opts.use_dspark ? 1 : 0, opts.spec_mode.c_str(), opts.dual_sam ? 1 : 0,
                 opts.use_graphs ? 1 : 0, opts.use_side_stream ? 1 : 0);
    return true;
  }

  // ==================== PROMPT PREFILL PATH ====================

  bool blas_bf16_xwT_f32(uint64_t x_bf16, uint64_t w_bf16, uint64_t out_f32, size_t rows, size_t k,
                         size_t n, size_t ldo, std::string& err) const {
    const float one = 1.0f, zero = 0.0f;
    if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(rows),
                     static_cast<int>(k), &one, reinterpret_cast<const void*>(w_bf16), CUDA_R_16BF,
                     static_cast<int>(k), reinterpret_cast<const void*>(x_bf16), CUDA_R_16BF,
                     static_cast<int>(k), &zero, reinterpret_cast<void*>(out_f32), CUDA_R_32F,
                     static_cast<int>(ldo), CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
      err = "cublasGemmEx(bf16_xwT_f32) failed";
      return false;
    }
    return true;
  }

  bool flush_pending_hc_post(std::string& err) {
    if (ch.gm_ov_pending) {
      if (ch.gm_ov_bands > 0) {
        cudaStreamWaitEvent(stream, ov_rdma_ev[ch.gm_ov_bands - 1], 0);
      }
      ch.gm_ov_pending = false;
      ch.gm_ov_bands = 0;
    }
    if (!ch.pending) return true;
    const size_t hc_rows = ch.sp_active ? ch.sp_rows : ch.n;
    if (hc_rows > 0) {
      if (ch.pending_bf16) {
        if (launch_hc_post_bf16(ch.gm, ch.h, ch.post, ch.comb, ch.h, hc_rows, cfg.hidden,
                                cu_stream()) != 0) {
          err = "launch_hc_post_bf16 failed";
          return false;
        }
      } else {
        if (!tri::hc_post(tctx(), ch.gm, ch.h, ch.post, ch.comb, ch.h, posted_world(), hc_rows,
                          cfg.hidden, err)) {
          return false;
        }
      }
    }
    ch.pending = false;
    ch.pending_bf16 = false;
    return true;
  }

  // Exit Sequence-Parallel (SP=world) state and materialize rows [first .. first + n_rem)
  // replicated at offset 0 of ch.h (BF16) and ch.pre (FP32) on every rank (lossless BF16/FP32).
  bool sp_exit_to_replicated(size_t first, size_t n_rem, std::string& err) {
    if (!ch.sp_active) return true;
    if (!flush_pending_hc_post(err)) return false;
    if (n_rem == 0) {
      ch.sp_active = false;
      ch.sp_n = 0;
      ch.sp_r0 = 0;
      ch.sp_rows = 0;
      return true;
    }
    const size_t row_h_elems = static_cast<size_t>(cfg.hc) * cfg.hidden;
    const size_t row_h_bytes = row_h_elems * 2ull;
    const size_t row_p_elems = static_cast<size_t>(cfg.hc);
    const size_t row_p_bytes = row_p_elems * 4ull;
    const size_t last_rank = static_cast<size_t>(split.world - 1);
    const size_t last_rank_r0 = last_rank * ch.sp_n;
    if (first >= last_rank_r0 && (first + n_rem <= ch.n) && (n_rem * split.world <= ch.cap) &&
        ((n_rem * row_h_elems) & 7u) == 0 && ((n_rem * row_p_elems) & 3u) == 0) {
      // Fast path (e.g. decoder tail n_rem <= 128): all surviving rows live on rank (world - 1).
      if (split.rank == last_rank) {
        const size_t loc = first - last_rank_r0;
        launch_copy_rows(ch.h + loc * row_h_bytes, row_h_bytes, ch.h_alt, row_h_bytes, row_h_bytes,
                         n_rem, cu_stream());
        launch_copy_rows(ch.pre + loc * row_p_bytes, row_p_bytes, ch.pre_f, row_p_bytes,
                         row_p_bytes, n_rem, cu_stream());
      }
      if (!rdma.all_gather_bf16(ch.h_alt, ch.h, n_rem * row_h_elems, cu_stream(), err,
                                /*overlap_mode=*/false, /*fp8_wire=*/false)) {
        return false;
      }
      launch_copy_rows(ch.h + last_rank * n_rem * row_h_bytes, row_h_bytes, ch.h_alt, row_h_bytes,
                       row_h_bytes, n_rem, cu_stream());
      std::swap(ch.h, ch.h_alt);
      if (!rdma.all_gather_f32(ch.pre_f, ch.pre, n_rem * row_p_elems, cu_stream(), err)) {
        return false;
      }
      launch_copy_rows(ch.pre + last_rank * n_rem * row_p_bytes, row_p_bytes, ch.pre_f,
                       row_p_bytes, row_p_bytes, n_rem, cu_stream());
      std::swap(ch.pre, ch.pre_f);
    } else {
      if (!rdma.all_gather_bf16(ch.h, ch.h_alt, ch.sp_n * row_h_elems, cu_stream(), err,
                                /*overlap_mode=*/false, /*fp8_wire=*/false)) {
        return false;
      }
      std::swap(ch.h, ch.h_alt);
      if (!rdma.all_gather_f32(ch.pre, ch.pre_f, ch.sp_n * row_p_elems, cu_stream(), err)) {
        return false;
      }
      std::swap(ch.pre, ch.pre_f);
      if (first > 0) {
        launch_copy_rows(ch.h + first * row_h_bytes, row_h_bytes, ch.h_alt, row_h_bytes,
                         row_h_bytes, n_rem, cu_stream());
        std::swap(ch.h, ch.h_alt);
        launch_copy_rows(ch.pre + first * row_p_bytes, row_p_bytes, ch.pre_f, row_p_bytes,
                         row_p_bytes, n_rem, cu_stream());
        std::swap(ch.pre, ch.pre_f);
      }
    }
    ch.sp_active = false;
    ch.sp_n = 0;
    ch.sp_r0 = 0;
    ch.sp_rows = 0;
    return true;
  }

  // Sequence-Parallel fused HC: computes rank's own ch.sp_rows slice directly into
  // ch.x + ch.sp_r0 * d * 2, then zero-copy All-Gathers ch.x across all ranks, optionally fusing
  // Dual-MXFP4 (fmix) or NVFP4 (amix) activation quantization into BOTH own SP-HC and peer AG!
  bool prompt_hc_pre_tc_sp(uint64_t& h_inout, uint64_t& h_alt_inout, bool has_posted,
                           uint64_t posted, const uint64_t hc_params[3], uint64_t hc_fn_bf16,
                           uint64_t pre_in, uint64_t norm_w, uint64_t pre_out, std::string& err,
                           bool want_dual_mxfp4 = false, bool want_nvfp4 = false,
                           bool* did_fused_quant = nullptr, bool skip_bf16_dst = false,
                           bool skip_ag = false, size_t ov_bands = 0,
                           bool defer_ag_wait = false,
                           const Dsv41LayerWeights* sp_amix_qk_lay = nullptr,
                           bool* did_qk_in = nullptr) {
    if (did_fused_quant) *did_fused_quant = false;
    if (did_qk_in) *did_qk_in = false;
    const size_t n = ch.n;
    const size_t d = cfg.hidden;
    const size_t wide = 4 * d;
    uint64_t fn_bf16 = hc_fn_bf16;
    if (!fn_bf16) {
      launch_f32_to_bf16(hc_params[0], ch.ws_w, 24 * wide, cu_stream());
      fn_bf16 = ch.ws_w;
    }
    const bool ag_fp8 = sp_ag_fp8_enabled();
    const uint64_t x_shard = ch.x + ch.sp_r0 * d * 2ull;
    // All ranks MUST agree on do_nv / do_dual / use_nvfp4_wire before rdma.all_gather_bf16;
    // using rank-local ch.sp_rows diverges on rank world-1 whenever its tail < 128 rows
    // (hc_fused_pre_tc_supports_quant requires rows >= 128), causing mixed NVFP4/FP8 wire!
    const size_t min_sp_rows =
        (n > static_cast<size_t>(split.world - 1) * ch.sp_n)
            ? (n - static_cast<size_t>(split.world - 1) * ch.sp_n)
            : 0;
    const size_t q_check_rows = skip_ag ? ch.sp_rows : min_sp_rows;
    const bool supports_q =
        (skip_ag || ag_fp8) && (q_check_rows > 0) && !Dsv41NativeKernels::force_exact_moe() &&
        hc_fused_pre_tc_supports_quant(q_check_rows, d, h_inout, h_alt_inout, has_posted, posted,
                                       fn_bf16, norm_w, x_shard);
    uint32_t* x_h32_q4 = nullptr;
    uint8_t* x_h32_s8 = nullptr;
    uint32_t* x_raw_q4 = nullptr;
    uint8_t* x_raw_s8 = nullptr;
    uint8_t* x_nv_q4 = nullptr;
    uint8_t* x_nv_sf = nullptr;
    if (skip_ag) {
      static const bool sp_amix_qk_ov_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_SP_AMIX_QK_OV");
        return e && e[0] == '1';
      }();
      const bool do_amix_qk_ov =
          sp_amix_qk_ov_on && (sp_amix_qk_lay != nullptr) && (did_qk_in != nullptr) &&
          (ov_bands >= 2) && (ch.sp_n % ov_bands == 0) && ((ch.sp_n / ov_bands) >= 512) &&
          (((ch.sp_n / ov_bands) & 127u) == 0);
      if (do_amix_qk_ov) {
        const auto& lay_qk = *sp_amix_qk_lay;
        const size_t sub_sp_n = ch.sp_n / ov_bands;
        const size_t qk = lay_qk.wq_a.n;
        const size_t hd = cfg.head_dim;
        const uint64_t qr_sh = ch.qr + ch.sp_r0 * qk * 2ull;
        const bool reuse_x_wkv = (lay_qk.wq_a.fmt == 1 && lay_qk.wkv.fmt == 1);
        for (size_t b = 0; b < ov_bands; ++b) {
          cudaStreamWaitEvent(stream, ov_rdma_ev[b], 0);
          const size_t off = b * sub_sp_n;
          const size_t sub_rows = (ch.sp_rows > off) ? std::min(sub_sp_n, ch.sp_rows - off) : 0;
          const uint64_t x_sub = x_shard + off * d * 2ull;
          const bool do_nv_b =
              want_nvfp4 && !want_dual_mxfp4 && !Dsv41NativeKernels::force_exact_moe() &&
              (sub_rows == sub_sp_n) && ((d & 63u) == 0) &&
              hc_fused_pre_tc_supports_quant(sub_sp_n, d, h_inout + off * wide * 2ull,
                                             h_alt_inout + off * wide * 2ull, has_posted,
                                             posted + off * d * 2ull, fn_bf16, norm_w, x_sub) &&
              native.prepare_fused_hc_nvfp4(cu_stream(), sub_sp_n, d, &x_nv_q4, &x_nv_sf);
          if (sub_rows > 0) {
            if (launch_hc_fused_pre_tc(
                    h_inout + off * wide * 2ull, h_alt_inout + off * wide * 2ull, has_posted,
                    posted + off * d * 2ull, fn_bf16, hc_params[1], hc_params[2],
                    pre_in + off * cfg.hc * 4ull, ch.post + off * cfg.hc * 4ull,
                    ch.comb + off * cfg.hc * cfg.hc * 4ull, norm_w, x_sub,
                    pre_out + off * cfg.hc * 4ull, ch.post + off * cfg.hc * 4ull,
                    ch.comb + off * cfg.hc * cfg.hc * 4ull, ch.part_tc, sub_rows, d, cfg.hc_iters,
                    cfg.eps, cfg.hc_eps, cu_stream(), /*posted_bf16=*/true, nullptr, nullptr,
                    nullptr, nullptr, do_nv_b ? x_nv_q4 : nullptr, do_nv_b ? x_nv_sf : nullptr,
                    /*nv_row_off=*/0) != 0) {
              if (b + 1 < ov_bands) cudaStreamWaitEvent(stream, ov_rdma_ev[ov_bands - 1], 0);
              native.invalidate_quant_cache();
              err = "launch_hc_fused_pre_tc(SP amix+qk banded) failed";
              return false;
            }
          }
          if (do_nv_b) {
            native.mark_fused_hc_nvfp4(cu_stream(), x_sub, sub_sp_n, d);
          } else {
            native.invalidate_quant_cache();
          }
          if (!mm_rows(sub_sp_n, lay_qk.wq_a, x_sub, d, ch.qa + off * qk * 2ull, false, qk, err,
                       do_nv_b) ||
              !mm_rows(sub_sp_n, lay_qk.wkv, x_sub, d, ch.y + off * hd * 2ull, false, hd, err,
                       reuse_x_wkv)) {
            if (b + 1 < ov_bands) cudaStreamWaitEvent(stream, ov_rdma_ev[ov_bands - 1], 0);
            native.invalidate_quant_cache();
            return false;
          }
          if (sub_rows > 0 &&
              !tri::rmsnorm(tctx(), ch.qa + off * qk * 2ull, qk, lay_qk.q_norm,
                            qr_sh + off * qk * 2ull, qk, cfg.eps, sub_rows, qk, err)) {
            if (b + 1 < ov_bands) cudaStreamWaitEvent(stream, ov_rdma_ev[ov_bands - 1], 0);
            native.invalidate_quant_cache();
            return false;
          }
        }
        if (has_posted) std::swap(h_inout, h_alt_inout);
        native.invalidate_quant_cache();
        *did_qk_in = true;
        return true;
      }
      const bool do_nv_sh = want_nvfp4 && !want_dual_mxfp4 && supports_q && (ch.sp_rows >= 512) &&
                            ((ch.sp_rows & 127u) == 0) && ((d & 63u) == 0) &&
                            native.prepare_fused_hc_nvfp4(cu_stream(), ch.sp_rows, d, &x_nv_q4,
                                                          &x_nv_sf);
      if (ov_bands >= 2 && (ch.sp_n % ov_bands == 0) &&
          (((ch.sp_n / ov_bands) & 127u) == 0)) {
        const size_t sub_sp_n = ch.sp_n / ov_bands;
        for (size_t b = 0; b < ov_bands; ++b) {
          cudaStreamWaitEvent(stream, ov_rdma_ev[b], 0);
          const size_t off = b * sub_sp_n;
          const size_t sub_rows = (ch.sp_rows > off) ? std::min(sub_sp_n, ch.sp_rows - off) : 0;
          if (sub_rows == 0) continue;
          if (launch_hc_fused_pre_tc(
                  h_inout + off * wide * 2ull, h_alt_inout + off * wide * 2ull, has_posted,
                  posted + off * d * 2ull, fn_bf16, hc_params[1], hc_params[2],
                  pre_in + off * cfg.hc * 4ull, ch.post + off * cfg.hc * 4ull,
                  ch.comb + off * cfg.hc * cfg.hc * 4ull, norm_w, x_shard + off * d * 2ull,
                  pre_out + off * cfg.hc * 4ull, ch.post + off * cfg.hc * 4ull,
                  ch.comb + off * cfg.hc * cfg.hc * 4ull, ch.part_tc, sub_rows, d, cfg.hc_iters,
                  cfg.eps, cfg.hc_eps, cu_stream(), /*posted_bf16=*/true, nullptr, nullptr, nullptr,
                  nullptr, do_nv_sh ? x_nv_q4 : nullptr, do_nv_sh ? x_nv_sf : nullptr,
                  do_nv_sh ? off : 0) != 0) {
            if (b + 1 < ov_bands) cudaStreamWaitEvent(stream, ov_rdma_ev[ov_bands - 1], 0);
            native.invalidate_quant_cache();
            err = "launch_hc_fused_pre_tc(SP skip_ag banded) failed";
            return false;
          }
        }
      } else {
        if (ov_bands > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[ov_bands - 1], 0);
        if (ch.sp_rows > 0) {
          if (launch_hc_fused_pre_tc(h_inout, h_alt_inout, has_posted, posted, fn_bf16,
                                     hc_params[1], hc_params[2], pre_in, ch.post, ch.comb, norm_w,
                                     x_shard, pre_out, ch.post, ch.comb, ch.part_tc, ch.sp_rows, d,
                                     cfg.hc_iters, cfg.eps, cfg.hc_eps, cu_stream(),
                                     /*posted_bf16=*/true, nullptr, nullptr, nullptr, nullptr,
                                     do_nv_sh ? x_nv_q4 : nullptr, do_nv_sh ? x_nv_sf : nullptr,
                                     /*nv_row_off=*/0) != 0) {
            native.invalidate_quant_cache();
            err = "launch_hc_fused_pre_tc(SP skip_ag) failed";
            return false;
          }
        }
      }
      if (has_posted) std::swap(h_inout, h_alt_inout);
      if (do_nv_sh) {
        native.mark_fused_hc_nvfp4(cu_stream(), x_shard, ch.sp_rows, d);
        if (did_fused_quant) *did_fused_quant = true;
      } else {
        native.invalidate_quant_cache();
      }
      return true;
    }
    const bool raw_nv_n_ok =
        (n >= 512) && ((ch.sp_n & 127u) == 0) && ((d & 63u) == 0) &&
        (((n & 127u) == 0) || (((n + 15u) & ~15u) <= ch.cap));
    const bool do_raw_nv =
        want_nvfp4 && want_dual_mxfp4 && supports_q && raw_nv_n_ok &&
        native.prepare_fused_hc_raw_and_nvfp4(cu_stream(), n, d, &x_raw_q4, &x_raw_s8, &x_nv_q4,
                                              &x_nv_sf);
    const bool do_nv = !do_raw_nv && want_nvfp4 && !want_dual_mxfp4 && supports_q && (n >= 512) &&
                       ((n & 127u) == 0) && ((ch.sp_n & 127u) == 0) && ((d & 63u) == 0) &&
                       native.prepare_fused_hc_nvfp4(cu_stream(), n, d, &x_nv_q4, &x_nv_sf);
    const bool do_dual =
        !do_raw_nv && !do_nv && want_dual_mxfp4 && supports_q &&
        native.prepare_fused_hc_quant(cu_stream(), n, d, true, true, &x_h32_q4, &x_h32_s8,
                                      &x_raw_q4, &x_raw_s8);
    RdmaAgQuantOut q_out{};
    const RdmaAgQuantOut* q_ptr = nullptr;
    if (do_raw_nv) {
      q_out.raw_q4_u16 = reinterpret_cast<uint16_t*>(x_raw_q4);
      q_out.raw_s8 = x_raw_s8;
      q_out.nv_q4_u16 = reinterpret_cast<uint16_t*>(x_nv_q4);
      q_out.nv_sf = x_nv_sf;
      q_out.valid_n4 = n * (d >> 2);
      q_out.d4 = d >> 2;
      q_out.kb_pad4 = static_cast<int>((((d >> 4) + 3) / 4) * 4);
      q_out.skip_bf16_dst = skip_bf16_dst;
      q_ptr = &q_out;
    } else if (do_dual) {
      q_out.raw_q4_u16 = reinterpret_cast<uint16_t*>(x_raw_q4);
      q_out.raw_s8 = x_raw_s8;
      q_out.h32_q4_u16 = reinterpret_cast<uint16_t*>(x_h32_q4);
      q_out.h32_s8 = x_h32_s8;
      q_out.valid_n4 = n * (d >> 2);
      q_out.d4 = d >> 2;
      q_out.skip_bf16_dst = skip_bf16_dst;
      q_ptr = &q_out;
    } else if (do_nv) {
      q_out.nv_q4_u16 = reinterpret_cast<uint16_t*>(x_nv_q4);
      q_out.nv_sf = x_nv_sf;
      q_out.valid_n4 = n * (d >> 2);
      q_out.d4 = d >> 2;
      q_out.kb_pad4 = static_cast<int>((((d >> 4) + 3) / 4) * 4);
      q_ptr = &q_out;
    }
    static const bool sp_ag_nvfp4_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SP_AG_NVFP4");
      return !e || e[0] != '0';
    }();
    const bool use_nvfp4_wire = ag_fp8 && sp_ag_nvfp4_on && (do_raw_nv || do_nv || do_dual);
    bool ag_done_in_bands = false;
    if (ov_bands >= 2 && (ch.sp_n % ov_bands == 0)) {
      const size_t sub_sp_n = ch.sp_n / ov_bands;
      const bool emit_nv = do_nv || do_raw_nv;
      static const bool banded_ag_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_BANDED_AG");
        return e && e[0] == '1';
      }();
      const bool do_banded_ag = banded_ag_on && defer_ag_wait && rdma_overlap_enabled() &&
                                (comm_stream != nullptr) && (((sub_sp_n * d) & 31u) == 0);
      for (size_t b = 0; b < ov_bands; ++b) {
        cudaStreamWaitEvent(stream, ov_rdma_ev[b], 0);
        const size_t off = b * sub_sp_n;
        const size_t sub_rows = (ch.sp_rows > off) ? std::min(sub_sp_n, ch.sp_rows - off) : 0;
        if (sub_rows > 0) {
          uint32_t* own_h32_q4 = do_dual ? (x_h32_q4 + (ch.sp_r0 + off) * (d >> 3)) : nullptr;
          uint8_t* own_h32_s8 = do_dual ? (x_h32_s8 + (ch.sp_r0 + off) * (d >> 5)) : nullptr;
          uint32_t* own_raw_q4 =
              (do_dual || do_raw_nv) ? (x_raw_q4 + (ch.sp_r0 + off) * (d >> 3)) : nullptr;
          uint8_t* own_raw_s8 =
              (do_dual || do_raw_nv) ? (x_raw_s8 + (ch.sp_r0 + off) * (d >> 5)) : nullptr;
          if (launch_hc_fused_pre_tc(
                  h_inout + off * wide * 2ull, h_alt_inout + off * wide * 2ull, has_posted,
                  posted + off * d * 2ull, fn_bf16, hc_params[1], hc_params[2],
                  pre_in + off * cfg.hc * 4ull, ch.post + off * cfg.hc * 4ull,
                  ch.comb + off * cfg.hc * cfg.hc * 4ull, norm_w, x_shard + off * d * 2ull,
                  pre_out + off * cfg.hc * 4ull, ch.post + off * cfg.hc * 4ull,
                  ch.comb + off * cfg.hc * cfg.hc * 4ull, ch.part_tc, sub_rows, d, cfg.hc_iters,
                  cfg.eps, cfg.hc_eps, cu_stream(), /*posted_bf16=*/true, own_h32_q4, own_h32_s8,
                  own_raw_q4, own_raw_s8, emit_nv ? x_nv_q4 : nullptr, emit_nv ? x_nv_sf : nullptr,
                  emit_nv ? (ch.sp_r0 + off) : 0) != 0) {
            if (b + 1 < ov_bands) cudaStreamWaitEvent(stream, ov_rdma_ev[ov_bands - 1], 0);
            native.invalidate_quant_cache();
            err = "launch_hc_fused_pre_tc(SP banded) failed";
            return false;
          }
        }
        if (do_banded_ag) {
          cudaEventRecord(ov_comp_ev[b], stream);
          cudaStreamWaitEvent(comm_stream, ov_comp_ev[b], 0);
          RdmaAgQuantOut q_band{};
          const RdmaAgQuantOut* qb_ptr = nullptr;
          if (q_ptr) {
            q_band = *q_ptr;
            q_band.stripe_off4 = off * (d >> 2);
            qb_ptr = &q_band;
          }
          if (!rdma.all_gather_bf16(x_shard + off * d * 2ull, ch.x + off * d * 2ull, sub_sp_n * d,
                                    cu_comm_stream(), err, /*overlap_mode=*/true, ag_fp8, qb_ptr,
                                    use_nvfp4_wire, /*peer_stride_elems=*/ch.sp_n * d)) {
            cudaStreamWaitEvent(stream, ov_comp_ev[b], 0);
            native.invalidate_quant_cache();
            return false;
          }
        }
      }
      if (do_banded_ag) {
        cudaEventRecord(ov_rdma_ev[0], comm_stream);
        ag_done_in_bands = true;
      }
    } else {
      if (ov_bands > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[ov_bands - 1], 0);
      if (ch.sp_rows > 0) {
        uint32_t* own_h32_q4 = do_dual ? (x_h32_q4 + ch.sp_r0 * (d >> 3)) : nullptr;
        uint8_t* own_h32_s8 = do_dual ? (x_h32_s8 + ch.sp_r0 * (d >> 5)) : nullptr;
        uint32_t* own_raw_q4 = (do_dual || do_raw_nv) ? (x_raw_q4 + ch.sp_r0 * (d >> 3)) : nullptr;
        uint8_t* own_raw_s8 = (do_dual || do_raw_nv) ? (x_raw_s8 + ch.sp_r0 * (d >> 5)) : nullptr;
        const bool emit_nv = do_nv || do_raw_nv;
        if (launch_hc_fused_pre_tc(h_inout, h_alt_inout, has_posted, posted, fn_bf16, hc_params[1],
                                   hc_params[2], pre_in, ch.post, ch.comb, norm_w, x_shard, pre_out,
                                   ch.post, ch.comb, ch.part_tc, ch.sp_rows, d, cfg.hc_iters,
                                   cfg.eps, cfg.hc_eps, cu_stream(), /*posted_bf16=*/true, own_h32_q4,
                                   own_h32_s8, own_raw_q4, own_raw_s8, emit_nv ? x_nv_q4 : nullptr,
                                   emit_nv ? x_nv_sf : nullptr, emit_nv ? ch.sp_r0 : 0) != 0) {
          native.invalidate_quant_cache();
          err = "launch_hc_fused_pre_tc(SP) failed";
          return false;
        }
      }
    }
    if (has_posted) std::swap(h_inout, h_alt_inout);
    if (ag_done_in_bands) {
      // Already queued banded AG on comm_stream and recorded ov_rdma_ev[0].
    } else if (defer_ag_wait && rdma_overlap_enabled() && comm_stream != nullptr) {
      cudaEventRecord(ov_comp_ev[0], stream);
      cudaStreamWaitEvent(comm_stream, ov_comp_ev[0], 0);
      if (!rdma.all_gather_bf16(x_shard, ch.x, ch.sp_n * d, cu_comm_stream(), err,
                                /*overlap_mode=*/false, ag_fp8, q_ptr, use_nvfp4_wire)) {
        cudaStreamWaitEvent(stream, ov_comp_ev[0], 0);
        native.invalidate_quant_cache();
        return false;
      }
      cudaEventRecord(ov_rdma_ev[0], comm_stream);
    } else {
      if (!rdma.all_gather_bf16(x_shard, ch.x, ch.sp_n * d, cu_stream(), err,
                                /*overlap_mode=*/false, ag_fp8, q_ptr, use_nvfp4_wire)) {
        native.invalidate_quant_cache();
        return false;
      }
    }
    if (do_raw_nv) {
      native.mark_fused_hc_raw_and_nvfp4(cu_stream(), ch.x, n, d);
      if (did_fused_quant) *did_fused_quant = true;
    } else if (do_nv) {
      native.mark_fused_hc_nvfp4(cu_stream(), ch.x, n, d);
      if (did_fused_quant) *did_fused_quant = true;
    } else if (do_dual) {
      native.mark_fused_hc_quant(cu_stream(), ch.x, n, d, true, true);
      if (did_fused_quant) *did_fused_quant = true;
    } else {
      native.invalidate_quant_cache();
    }
    return true;
  }

  bool prompt_hc_pre_tc_banded(uint64_t& h_inout, uint64_t& h_alt_inout, uint64_t posted,
                               const uint64_t hc_params[3], uint64_t hc_fn_bf16, uint64_t pre_in,
                               uint64_t norm_w, uint64_t pre_out, const size_t* r0s,
                               const size_t* brs, size_t n_bands, std::string& err,
                               bool want_h32_quant = false, bool want_raw_quant = false,
                               bool* did_fused_quant = nullptr, bool want_nvfp4_quant = false) {
    if (did_fused_quant) *did_fused_quant = false;
    const size_t n = ch.n;
    const size_t d = cfg.hidden;
    const size_t wide = 4 * d;
    if (!fused_hc_enabled() || n_bands == 0) {
      if (n_bands > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[n_bands - 1], 0);
      return prompt_hc_pre_tc(h_inout, h_alt_inout, true, posted, hc_params, hc_fn_bf16, pre_in,
                              norm_w, pre_out, err, /*posted_bf16=*/true, want_h32_quant,
                              want_raw_quant, did_fused_quant, want_nvfp4_quant);
    }
    uint64_t fn_bf16 = hc_fn_bf16;
    if (!fn_bf16) {
      launch_f32_to_bf16(hc_params[0], ch.ws_w, 24 * wide, cu_stream());
      fn_bf16 = ch.ws_w;
    }
    uint32_t* x_h32_q4 = nullptr;
    uint8_t* x_h32_s8 = nullptr;
    uint32_t* x_raw_q4 = nullptr;
    uint8_t* x_raw_s8 = nullptr;
    uint8_t* x_nv_q4 = nullptr;
    uint8_t* x_nv_sf = nullptr;
    bool can_nv = want_nvfp4_quant && !want_h32_quant && !want_raw_quant &&
                  !Dsv41NativeKernels::force_exact_moe() && (n >= 512) && ((n & 127u) == 0) &&
                  ((d & 63u) == 0);
    if (can_nv) {
      for (size_t b = 0; b < n_bands; ++b) {
        const size_t r0 = r0s[b];
        const size_t br = brs[b];
        if (((r0 & 127u) != 0) || ((br & 127u) != 0) ||
            !hc_fused_pre_tc_supports_quant(br, d, h_inout + r0 * wide * 2,
                                            h_alt_inout + r0 * wide * 2, true,
                                            posted + r0 * d * 2, fn_bf16, norm_w,
                                            ch.x + r0 * d * 2)) {
          can_nv = false;
          break;
        }
      }
    }
    const bool do_nv = can_nv && native.prepare_fused_hc_nvfp4(cu_stream(), n, d, &x_nv_q4,
                                                               &x_nv_sf);
    bool can_q =
        !do_nv && (want_h32_quant || want_raw_quant) && !Dsv41NativeKernels::force_exact_moe();
    if (can_q) {
      for (size_t b = 0; b < n_bands; ++b) {
        const size_t r0 = r0s[b];
        const size_t br = brs[b];
        if (!hc_fused_pre_tc_supports_quant(br, d, h_inout + r0 * wide * 2,
                                            h_alt_inout + r0 * wide * 2, true,
                                            posted + r0 * d * 2, fn_bf16, norm_w,
                                            ch.x + r0 * d * 2)) {
          can_q = false;
          break;
        }
      }
    }
    const bool do_q =
        can_q && native.prepare_fused_hc_quant(cu_stream(), n, d, want_h32_quant, want_raw_quant,
                                               &x_h32_q4, &x_h32_s8, &x_raw_q4, &x_raw_s8);
    for (size_t b = 0; b < n_bands; ++b) {
      cudaStreamWaitEvent(stream, ov_rdma_ev[b], 0);
      const size_t r0 = r0s[b];
      const size_t br = brs[b];
      uint32_t* b_h32_q4 = (do_q && x_h32_q4) ? (x_h32_q4 + r0 * (d >> 3)) : nullptr;
      uint8_t* b_h32_s8 = (do_q && x_h32_s8) ? (x_h32_s8 + r0 * (d >> 5)) : nullptr;
      uint32_t* b_raw_q4 = (do_q && x_raw_q4) ? (x_raw_q4 + r0 * (d >> 3)) : nullptr;
      uint8_t* b_raw_s8 = (do_q && x_raw_s8) ? (x_raw_s8 + r0 * (d >> 5)) : nullptr;
      if (launch_hc_fused_pre_tc(h_inout + r0 * wide * 2, h_alt_inout + r0 * wide * 2, true,
                                 posted + r0 * d * 2, fn_bf16, hc_params[1], hc_params[2],
                                 pre_in + r0 * cfg.hc * 4, ch.post + r0 * cfg.hc * 4,
                                 ch.comb + r0 * cfg.hc * cfg.hc * 4, norm_w, ch.x + r0 * d * 2,
                                 pre_out + r0 * cfg.hc * 4, ch.post + r0 * cfg.hc * 4,
                                 ch.comb + r0 * cfg.hc * cfg.hc * 4, ch.part_tc, br, d,
                                 cfg.hc_iters, cfg.eps, cfg.hc_eps, cu_stream(),
                                 /*posted_bf16=*/true, b_h32_q4, b_h32_s8, b_raw_q4, b_raw_s8,
                                 do_nv ? x_nv_q4 : nullptr, do_nv ? x_nv_sf : nullptr,
                                 do_nv ? r0 : 0) != 0) {
        if (b + 1 < n_bands) cudaStreamWaitEvent(stream, ov_rdma_ev[n_bands - 1], 0);
        native.invalidate_quant_cache();
        err = "launch_hc_fused_pre_tc(banded) failed";
        return false;
      }
    }
    if (do_nv) {
      native.mark_fused_hc_nvfp4(cu_stream(), ch.x, n, d);
      if (did_fused_quant) *did_fused_quant = true;
    } else if (do_q) {
      native.mark_fused_hc_quant(cu_stream(), ch.x, n, d, want_h32_quant, want_raw_quant);
      if (did_fused_quant) *did_fused_quant = true;
    } else {
      native.invalidate_quant_cache();
    }
    std::swap(h_inout, h_alt_inout);
    return true;
  }

  bool prompt_hc_pre_tc(uint64_t& h_inout, uint64_t& h_alt_inout, bool has_posted, uint64_t posted,
                        const uint64_t hc_params[3], uint64_t hc_fn_bf16, uint64_t pre_in,
                        uint64_t norm_w, uint64_t pre_out, std::string& err,
                        bool posted_bf16 = false, bool want_h32_quant = false,
                        bool want_raw_quant = false, bool* did_fused_quant = nullptr,
                        bool want_nvfp4_quant = false) {
    if (did_fused_quant) *did_fused_quant = false;
    const size_t n = ch.n;
    const size_t d = cfg.hidden;
    const size_t wide = 4 * d;
    const bool fused_hc_on = fused_hc_enabled();
    uint64_t fn_bf16 = hc_fn_bf16;
    if (!fn_bf16) {
      launch_f32_to_bf16(hc_params[0], ch.ws_w, 24 * wide, cu_stream());
      fn_bf16 = ch.ws_w;
    }
    if (fused_hc_on) {
      uint32_t* x_h32_q4 = nullptr;
      uint8_t* x_h32_s8 = nullptr;
      uint32_t* x_raw_q4 = nullptr;
      uint8_t* x_raw_s8 = nullptr;
      uint8_t* x_nv_q4 = nullptr;
      uint8_t* x_nv_sf = nullptr;
      const bool supports_q = hc_fused_pre_tc_supports_quant(
          n, d, h_inout, h_alt_inout, has_posted, posted, fn_bf16, norm_w, ch.x);
      const bool do_nv = want_nvfp4_quant && !want_h32_quant && !want_raw_quant &&
                         !Dsv41NativeKernels::force_exact_moe() && (n >= 512) &&
                         ((n & 127u) == 0) && ((d & 63u) == 0) && supports_q &&
                         native.prepare_fused_hc_nvfp4(cu_stream(), n, d, &x_nv_q4, &x_nv_sf);
      const bool do_q =
          !do_nv && (want_h32_quant || want_raw_quant) && !Dsv41NativeKernels::force_exact_moe() &&
          supports_q &&
          native.prepare_fused_hc_quant(cu_stream(), n, d, want_h32_quant, want_raw_quant,
                                        &x_h32_q4, &x_h32_s8, &x_raw_q4, &x_raw_s8);
      if (launch_hc_fused_pre_tc(h_inout, h_alt_inout, has_posted, posted, fn_bf16, hc_params[1],
                                 hc_params[2], pre_in, ch.post, ch.comb, norm_w, ch.x, pre_out,
                                 ch.post, ch.comb, ch.part_tc, n, d, cfg.hc_iters, cfg.eps,
                                 cfg.hc_eps, cu_stream(), posted_bf16,
                                 do_q ? x_h32_q4 : nullptr, do_q ? x_h32_s8 : nullptr,
                                 do_q ? x_raw_q4 : nullptr, do_q ? x_raw_s8 : nullptr,
                                 do_nv ? x_nv_q4 : nullptr, do_nv ? x_nv_sf : nullptr, 0) != 0) {
        native.invalidate_quant_cache();
        err = "launch_hc_fused_pre_tc failed";
        return false;
      }
      if (do_nv) {
        native.mark_fused_hc_nvfp4(cu_stream(), ch.x, n, d);
        if (did_fused_quant) *did_fused_quant = true;
      } else if (do_q) {
        native.mark_fused_hc_quant(cu_stream(), ch.x, n, d, want_h32_quant, want_raw_quant);
        if (did_fused_quant) *did_fused_quant = true;
      } else {
        native.invalidate_quant_cache();
      }
      if (has_posted) std::swap(h_inout, h_alt_inout);
      return true;
    }
    native.invalidate_quant_cache();
    if (has_posted && posted_bf16) {
      err = "prompt_hc_pre_tc(posted_bf16=true) requires BLACKFOLD_DSV41_FUSED_HC=1";
      return false;
    }
    if (launch_zero_part_sq(ch.part_tc, n, cu_stream()) != 0) {
      err = "launch_zero_part_sq failed";
      return false;
    }
    uint64_t src_h = h_inout;
    if (has_posted) {
      if (launch_hc_post_sum_sq(posted, h_inout, ch.post, ch.comb, h_alt_inout, ch.part_tc, n, d,
                                cu_stream()) != 0) {
        err = "launch_hc_post_sum_sq failed";
        return false;
      }
      std::swap(h_inout, h_alt_inout);
      src_h = h_inout;
    } else {
      if (launch_row_sum_sq_bf16(h_inout, ch.part_tc, n, wide, cu_stream()) != 0) {
        err = "launch_row_sum_sq_bf16 failed";
        return false;
      }
    }
    if (!blas_bf16_xwT_f32(src_h, fn_bf16, ch.part_tc, n, wide, 24, tri::kHcBlocks * 32, err)) {
      return false;
    }
    AotArg af[] = {AotArg::ptr("X", "*bf16", src_h),      AotArg::ptr("PART", "*fp32", ch.part_tc),
                   AotArg::ptr("BASE", "*fp32", hc_params[2]),
                   AotArg::ptr("SCALE", "*fp32", hc_params[1]),
                   AotArg::ptr("PRE_IN", "*fp32", pre_in), AotArg::ptr("NW", "*bf16", norm_w),
                   AotArg::ptr("OUT", "*bf16", ch.x),     AotArg::ptr("PRE_OUT", "*fp32", pre_out),
                   AotArg::ptr("POST", "*fp32", ch.post), AotArg::ptr("COMB", "*fp32", ch.comb),
                   AotArg::f32("eps", cfg.eps),           AotArg::f32("hc_eps", cfg.hc_eps)};
    AotConst cf[] = {AotConst::ci("D", d), AotConst::ci("NB", tri::kHcBlocks),
                     AotConst::ci("ITERS", cfg.hc_iters), AotConst::ci("BLOCK", 1024)};
    return tctx().run("_hc_finish", tri::u32(n), 1, 1, af, 12, cf, 4, err);
  }

  bool prompt_attn_mixes(int li, std::string& err, bool* fused_x_h32 = nullptr,
                         bool skip_sp_ag = false, bool* did_sp_qk_in = nullptr) {
    if (fused_x_h32) *fused_x_h32 = false;
    if (did_sp_qk_in) *did_sp_qk_in = false;
    const auto& lay = w.layers[li];
    if (ch.sp_active) {
      const bool had_pending = ch.pending;
      ch.pending = false;
      ch.pending_bf16 = false;
      const size_t sp_gm_ov_bands = ch.gm_ov_pending ? ch.gm_ov_bands : 0;
      ch.gm_ov_pending = false;
      ch.gm_ov_bands = 0;
      const bool want_nvfp4 = (fused_x_h32 != nullptr) && (lay.wq_a.nvfp4_words != 0) &&
                              (lay.wq_a.nvfp4_scales != 0) &&
                              (skip_sp_ag ? ((ch.sp_rows >= 512) && ((ch.sp_rows & 127u) == 0))
                                          : ((ch.n >= 512) && ((ch.n & 127u) == 0) &&
                                             ((ch.sp_n & 127u) == 0))) &&
                              ((cfg.hidden & 63u) == 0);
      return prompt_hc_pre_tc_sp(ch.h, ch.h_alt, had_pending, ch.gm, lay.hc_attn, hc_attn_bf16[li],
                                 ch.pre, lay.attn_norm, ch.pre_a, err, /*want_dual_mxfp4=*/false,
                                 want_nvfp4, fused_x_h32, /*skip_bf16_dst=*/false, skip_sp_ag,
                                 sp_gm_ov_bands, /*defer_ag_wait=*/false,
                                 (skip_sp_ag && did_sp_qk_in != nullptr) ? &lay : nullptr,
                                 did_sp_qk_in);
    }
    if (ch.gm_ov_pending) {
      const size_t bands = ch.gm_ov_bands;
      size_t r0s[ChunkBufs::kMaxOvBands]{};
      size_t brs[ChunkBufs::kMaxOvBands]{};
      for (size_t b = 0; b < bands; ++b) {
        r0s[b] = ch.gm_ov_r0[b];
        brs[b] = ch.gm_ov_br[b];
      }
      ch.gm_ov_pending = false;
      ch.gm_ov_bands = 0;
      if (use_rdma_sum() && ch.n >= 64 && ch.pending && ch.pending_bf16 && fused_hc_enabled()) {
        ch.pending = false;
        ch.pending_bf16 = false;
        const bool will_use_nvfp4 = (lay.wq_a.nvfp4_words != 0) && (lay.wq_a.nvfp4_scales != 0) &&
                                    (ch.n >= 512) && ((ch.n & 15) == 0);
        const bool want_nvfp4 = will_use_nvfp4 && (fused_x_h32 != nullptr) &&
                                ((ch.n & 127) == 0) && ((cfg.hidden & 63) == 0);
        const bool want_h32 =
            !will_use_nvfp4 && (fused_x_h32 != nullptr) && (ch.n > 128) &&
            (lay.wq_a.pf4_words != 0) && (lay.wq_a.pf4_scales != 0);
        return prompt_hc_pre_tc_banded(ch.h, ch.h_alt, ch.gm, lay.hc_attn, hc_attn_bf16[li],
                                       ch.pre, lay.attn_norm, ch.pre_a, r0s, brs, bands, err,
                                       want_h32, false, fused_x_h32, want_nvfp4);
      }
      if (bands > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[bands - 1], 0);
    }
    if (use_rdma_sum() && ch.n >= 64) {
      const bool had_pending = ch.pending;
      const bool had_bf16 = ch.pending_bf16;
      ch.pending = false;
      ch.pending_bf16 = false;
      const bool will_use_nvfp4 = (lay.wq_a.nvfp4_words != 0) && (lay.wq_a.nvfp4_scales != 0) &&
                                  (ch.n >= 512) && ((ch.n & 15) == 0);
      const bool want_nvfp4 = will_use_nvfp4 && (fused_x_h32 != nullptr) &&
                              ((ch.n & 127) == 0) && ((cfg.hidden & 63) == 0);
      const bool want_h32 =
          !will_use_nvfp4 && (fused_x_h32 != nullptr) && (ch.n > 128) &&
          (lay.wq_a.pf4_words != 0) && (lay.wq_a.pf4_scales != 0);
      return prompt_hc_pre_tc(ch.h, ch.h_alt, had_pending, ch.gm, lay.hc_attn, hc_attn_bf16[li],
                              ch.pre, lay.attn_norm, ch.pre_a, err, had_bf16, want_h32, false,
                              fused_x_h32, want_nvfp4);
    }
    native.invalidate_quant_cache();
    if (ch.pending) {
      if (ch.pending_bf16) {
        if (!flush_pending_hc_post(err)) return false;
        return tri::hc_pre(tctx(), ch.h, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre,
                           lay.attn_norm, cfg.eps, cfg.hc_eps, cfg.hc_iters, ch.x, ch.pre_a,
                           ch.post, ch.comb, ch.part, ch.n, cfg.hidden, err);
      }
      uint64_t src = 0;
      tri::Posted ps{ch.gm, posted_world(), ch.h_alt, true};
      if (!tri::hc_pre_pf(tctx(), ch.h, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre,
                          lay.attn_norm, cfg.eps, cfg.hc_eps, cfg.hc_iters, ch.x, ch.pre_a,
                          ch.post, ch.comb, ch.part, ps, ch.n, cfg.hidden, src, err))
        return false;
      std::swap(ch.h, ch.h_alt);
      ch.pending = false;
      ch.pending_bf16 = false;
    } else {
      if (!tri::hc_pre(tctx(), ch.h, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre,
                       lay.attn_norm, cfg.eps, cfg.hc_eps, cfg.hc_iters, ch.x, ch.pre_a, ch.post,
                       ch.comb, ch.part, ch.n, cfg.hidden, err))
        return false;
    }
    return true;
  }

  bool prompt_kv_source_update(int li, PromptShared& sh, int slot_id, std::string& err,
                               bool sp_shard = false) {
    const auto& lay = w.layers[li];
    const size_t n = ch.n, start = ch.start, hd = cfg.head_dim, rd_dim = cfg.rope_dim;
    const size_t r = lay.ratio;
    if (start % r != 0) {
      err = "prompt chunk start not divisible by compress ratio";
      return false;
    }
    if (sp_shard) {
      const size_t m_sh = ch.sp_rows;
      const uint64_t x_sh = ch.x + ch.sp_r0 * cfg.hidden * 2ull;
      const size_t full_sh = m_sh / r;
      const size_t full_sp = ch.sp_n / r;
      const size_t base_g = start / r;
      const size_t my_g = (start + ch.sp_r0) / r;
      if (r == 1) {
        if (!mm_rows(ch.sp_n, lay.comp_wkv, x_sh, cfg.hidden, ch.lat2, false, hd, err))
          return false;
        launch_exact_rms_norm(ch.lat2, hd, lay.comp_norm, ch.lat, hd, m_sh, hd, cfg.eps,
                              cu_stream());
      } else {
        if (!mm_rows(ch.sp_n, lay.comp_wkv, x_sh, cfg.hidden, ch.kvc, true, hd, err)) return false;
        const bool reuse_x = (lay.comp_wkv.fmt == 1 && lay.comp_wgate.fmt == 1);
        if (!mm_rows(ch.sp_n, lay.comp_wgate, x_sh, cfg.hidden, ch.scc, true, hd, err, reuse_x))
          return false;
        const size_t keep = kRawRows;
        launch_fill_ring_idx_i64(ch.raw_idx, static_cast<int64_t>(start + n - keep),
                                 static_cast<int64_t>(kRawRows), keep, cu_stream());
        if (!rdma.all_gather_f32(ch.kvc + (m_sh - keep) * hd * 4ull, ch.lat2, keep * hd,
                                 cu_stream(), err))
          return false;
        launch_scatter_rows(ch.lat2 + static_cast<uint64_t>(split.world - 1) * keep * hd * 4ull,
                            hd * 4, ch.raw_idx, slot_raw_kv_ptr(li, slot_id), hd * 4, hd * 4, keep,
                            cu_stream());
        if (!rdma.all_gather_f32(ch.scc + (m_sh - keep) * hd * 4ull, ch.lat2, keep * hd,
                                 cu_stream(), err))
          return false;
        launch_scatter_rows(ch.lat2 + static_cast<uint64_t>(split.world - 1) * keep * hd * 4ull,
                            hd * 4, ch.raw_idx, slot_raw_score_ptr(li, slot_id), hd * 4, hd * 4,
                            keep, cu_stream());
        launch_exact_compress2(ch.kvc, ch.scc, ch.lat2, full_sh, hd, cu_stream());
        launch_exact_rms_norm(ch.lat2, hd, lay.comp_norm, ch.lat, hd, full_sh, hd, cfg.eps,
                              cu_stream());
      }
      sh.kv_layer = li;
      launch_fill_iota_step_i64(ch.groups, static_cast<int64_t>(my_g), 1, full_sh, cu_stream());
      launch_fill_iota_step_i64(ch.gpos, static_cast<int64_t>(my_g * r), static_cast<int64_t>(r),
                                full_sh, cu_stream());
      if (lay.idx_wk.present()) {
        const size_t id = cfg.index_head_dim;
        if (!mm_rows(full_sh, lay.idx_wk, ch.lat, hd, ch.lat2, false, id, err)) return false;
        launch_exact_rms_norm(ch.lat2, id, lay.idx_k_norm, ch.ik, id, full_sh, id, cfg.eps,
                              cu_stream());
        launch_exact_rope(ch.ik, id, id - rd_dim, comp_rope.cos, comp_rope.sin, ch.gpos, full_sh,
                          rd_dim / 2, false, cu_stream());
        if (!tri::fp4_store(tctx(), ch.ik, id, slot_idx_codes_ptr(li, slot_id),
                            slot_idx_scales_ptr(li, slot_id), ch.groups, full_sh, id, 32, false,
                            err))
          return false;
        const size_t ic_row = id / 2;
        const size_t is_row = id / 32;
        if (!rdma.all_gather_f32(slot_idx_codes_ptr(li, slot_id) + my_g * ic_row,
                                 slot_idx_codes_ptr(li, slot_id) + base_g * ic_row,
                                 full_sp * ic_row / 4ull, cu_stream(), err))
          return false;
        if (!rdma.all_gather_f32(slot_idx_scales_ptr(li, slot_id) + my_g * is_row,
                                 slot_idx_scales_ptr(li, slot_id) + base_g * is_row,
                                 full_sp * is_row / 4ull, cu_stream(), err))
          return false;
      }
      launch_copy_rows(ch.lat, hd * 2, ch.lat2, hd * 2, hd * 2, full_sh, cu_stream());
      launch_exact_rope(ch.lat2, hd, hd - rd_dim, comp_rope.cos, comp_rope.sin, ch.gpos, full_sh,
                        rd_dim / 2, false, cu_stream());
      if (!tri::fp4_store(tctx(), ch.lat2, hd, slot_comp_codes_ptr(li, slot_id),
                          slot_comp_scales_ptr(li, slot_id), ch.groups, full_sh, hd, 16, true, err))
        return false;
      const size_t cc_row = hd / 2;
      const size_t cs_row = hd / 16;
      if (!rdma.all_gather_f32(slot_comp_codes_ptr(li, slot_id) + my_g * cc_row,
                               slot_comp_codes_ptr(li, slot_id) + base_g * cc_row,
                               full_sp * cc_row / 4ull, cu_stream(), err))
        return false;
      if (!rdma.all_gather_f32(slot_comp_scales_ptr(li, slot_id) + my_g * cs_row,
                               slot_comp_scales_ptr(li, slot_id) + base_g * cs_row,
                               full_sp * cs_row / 4ull, cu_stream(), err))
        return false;
      return true;
    }
    const size_t full = n / r;
    if (r == 1) {
      if (!mm_chunk(lay.comp_wkv, ch.x, cfg.hidden, ch.lat2, false, hd, err)) return false;
      launch_exact_rms_norm(ch.lat2, hd, lay.comp_norm, ch.lat, hd, n, hd, cfg.eps, cu_stream());
    } else {
      if (!mm_chunk(lay.comp_wkv, ch.x, cfg.hidden, ch.kvc, true, hd, err)) return false;
      const bool reuse_x = (lay.comp_wkv.fmt == 1 && lay.comp_wgate.fmt == 1);
      if (!mm_chunk(lay.comp_wgate, ch.x, cfg.hidden, ch.scc, true, hd, err, reuse_x)) return false;
      const size_t keep = std::min(n, kRawRows);
      launch_fill_ring_idx_i64(ch.raw_idx, static_cast<int64_t>(start + n - keep),
                               static_cast<int64_t>(kRawRows), keep, cu_stream());
      launch_scatter_rows(ch.kvc + (n - keep) * hd * 4, hd * 4, ch.raw_idx,
                          slot_raw_kv_ptr(li, slot_id), hd * 4, hd * 4, keep, cu_stream());
      launch_scatter_rows(ch.scc + (n - keep) * hd * 4, hd * 4, ch.raw_idx,
                          slot_raw_score_ptr(li, slot_id), hd * 4, hd * 4, keep, cu_stream());
      if (full == 0) {
        sh.kv_layer = li;
        return true;
      }
      launch_exact_compress2(ch.kvc, ch.scc, ch.lat2, full, hd, cu_stream());
      launch_exact_rms_norm(ch.lat2, hd, lay.comp_norm, ch.lat, hd, full, hd, cfg.eps, cu_stream());
    }
    sh.kv_layer = li;
    launch_fill_iota_step_i64(ch.groups, static_cast<int64_t>(start / r), 1, full, cu_stream());
    launch_fill_iota_step_i64(ch.gpos, static_cast<int64_t>((start / r) * r),
                              static_cast<int64_t>(r), full, cu_stream());
    if (lay.idx_wk.present()) {
      const size_t id = cfg.index_head_dim;
      if (!mm_rows(full, lay.idx_wk, ch.lat, hd, ch.lat2, false, id, err)) return false;
      launch_exact_rms_norm(ch.lat2, id, lay.idx_k_norm, ch.ik, id, full, id, cfg.eps, cu_stream());
      launch_exact_rope(ch.ik, id, id - rd_dim, comp_rope.cos, comp_rope.sin, ch.gpos, full,
                        rd_dim / 2, false, cu_stream());
      if (!tri::fp4_store(tctx(), ch.ik, id, slot_idx_codes_ptr(li, slot_id),
                          slot_idx_scales_ptr(li, slot_id), ch.groups, full, id, 32, false, err))
        return false;
    }
    launch_copy_rows(ch.lat, hd * 2, ch.lat2, hd * 2, hd * 2, full, cu_stream());
    launch_exact_rope(ch.lat2, hd, hd - rd_dim, comp_rope.cos, comp_rope.sin, ch.gpos, full,
                      rd_dim / 2, false, cu_stream());
    return tri::fp4_store(tctx(), ch.lat2, hd, slot_comp_codes_ptr(li, slot_id),
                          slot_comp_scales_ptr(li, slot_id), ch.groups, full, hd, 16, true, err);
  }

  bool prompt_indexer(int li, int src, size_t n_comp_end, const RopePair& rope, PromptShared& sh,
                      int slot_id, std::string& err, bool reuse_qr_q8 = false) {
    const auto& lay = w.layers[li];
    const size_t n = ch.n, ih = cfg.index_heads, id = cfg.index_head_dim;
    if (n_comp_end == 0) {
      sh.kk = 0;
      return true;
    }
    static const size_t pf_idx_topk = [] {
      size_t v = 160;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_IDX_TOPK"); e && e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 64 && p <= 512) v = static_cast<size_t>(p);
      }
      return v;
    }();
    static const size_t pf_idx_topk_long = [] {
      size_t v = 256;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_IDX_TOPK_LONG"); e && e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 64 && p <= 512) v = static_cast<size_t>(p);
      }
      return v;
    }();
    static const int pf_idx_min_layer = [] {
      int v = 2;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_IDX_MIN_LAYER"); e && e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 0 && p <= 40) v = static_cast<int>(p);
      }
      return v;
    }();
    static const size_t pf_idx_min_comp = [] {
      size_t v = 1024;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_IDX_MIN_COMP"); e && e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 0) v = static_cast<size_t>(p);
      }
      return v;
    }();
    static const size_t pf_idx_mid_topk = [] {
      size_t v = 160;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_IDX_MID_TOPK"); e && e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 64 && p <= 512) v = static_cast<size_t>(p);
      }
      return v;
    }();
    static const size_t pf_idx_long_mid_topk = [] {
      size_t v = 256;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_IDX_LONG_MID_TOPK"); e && e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 64 && p <= 512) v = static_cast<size_t>(p);
      }
      return v;
    }();
    static const int pf_idx_long_min_layer = [] {
      int v = 2;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_IDX_LONG_MIN_LAYER"); e && e[0]) {
        const long p = std::strtol(e, nullptr, 10);
        if (p >= 0 && p <= 40) v = static_cast<int>(p);
      }
      return v;
    }();
    const bool use_long_topk = ((ch.start + ch.n) > 65536ull) && (li >= pf_idx_long_min_layer);
    const bool use_long_mid_topk = use_long_topk && (li >= 4 && li <= 15);
    const bool use_mid_topk = !use_long_topk && (li >= 4 && li <= 15);
    const size_t target_topk =
        use_long_mid_topk
            ? std::max(pf_idx_topk, pf_idx_long_mid_topk)
            : (use_long_topk ? std::max(pf_idx_topk, pf_idx_topk_long)
                             : (use_mid_topk ? std::min(pf_idx_topk, pf_idx_mid_topk) : pf_idx_topk));
    const bool prune_idx = !Dsv41NativeKernels::force_exact_moe() && !ch.exact_query_chunk &&
                           (li < cfg.layers / 2) && (n > tri::kDecodeRowsDefault) &&
                           (li >= pf_idx_min_layer) && (n_comp_end >= pf_idx_min_comp) &&
                           (target_topk > 0 && target_topk < static_cast<size_t>(cfg.index_topk));
    const size_t eff_topk = prune_idx ? target_topk : static_cast<size_t>(cfg.index_topk);
    const size_t kk = std::min<size_t>(eff_topk, n_comp_end);
    static const bool sp_idx_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SP_IDX");
      return !e || e[0] != '0';
    }();
    const bool use_u16_pack = (n_comp_end < 65535ull);
    const size_t pack_elem_bytes = use_u16_pack ? 2ull : 4ull;
    const size_t iq_cap_bytes = ch.cap * ih * id * 2ull;
    const size_t sp_pack_shard_bytes = ch.sp_n * kk * pack_elem_bytes;
    const bool can_sp_idx =
        ch.sp_active && sp_idx_on && (n > tri::kDecodeRowsDefault) &&
        (ch.sp_n * split.world <= ch.cap) && (ch.sp_n * (split.world - 1) < n) &&
        (ch.sp_rows > 0) && ((sp_pack_shard_bytes & 15ull) == 0ull) &&
        (sp_pack_shard_bytes * split.world <= iq_cap_bytes);
    const size_t r_base = can_sp_idx ? ch.sp_r0 : 0;
    const size_t m_tot = can_sp_idx ? ch.sp_rows : n;

    if (can_sp_idx) {
      if (!mm_rows(ch.sp_n, lay.idx_wq_b, ch.qr + r_base * lay.wq_a.n * 2ull, lay.wq_a.n, ch.iq,
                   false, ih * id, err, /*reuse_x_q8=*/false))
        return false;
    } else {
      if (!mm_chunk(lay.idx_wq_b, ch.qr, lay.wq_a.n, ch.iq, false, ih * id, err, reuse_qr_q8))
        return false;
    }
    if (w.is_native && cfg.rope_dim <= 512) {
      if (launch_rope_heads_bf16(ch.iq, ih, rope.cos, rope.sin, ch.pos + r_base * 8ull, m_tot, ih,
                                 id, cfg.rope_dim, false, cu_stream()) != 0) {
        err = "launch_rope_heads_bf16(ch.iq) failed";
        return false;
      }
    } else if (!tri::rope_heads(tctx(), ch.iq, rope.cos, rope.sin, ch.pos + r_base * 8ull,
                                cfg.rope_dim, false, m_tot, ih, id, err)) {
      return false;
    }

    const bool has_pbufs = (ch.pbufs.tpos != 0 && ch.pbufs.cand != 0);
    const bool keyed =
        (li != cfg.candidate_source) && !(cfg.candidate_source < li) &&
        (kk == eff_topk) && (has_pbufs || !tri::prunes(n_comp_end, kk));
    size_t rb = std::max<size_t>(
        16, std::min(m_tot, (size_t(1) << 26) / (4 * std::max<size_t>(n_comp_end, 1))));
    if (keyed && rb > kPrunedRows) rb = kPrunedRows;
    const size_t cb = cfg.candidate_block;
    const size_t nbk = (n_comp_end + cb - 1) / cb;
    const bool pooled = !keyed && nbk > static_cast<size_t>(cfg.candidate_blocks);
    if (pooled && rb > 1024) rb = 1024;
    const size_t pk = std::min<size_t>(cfg.candidate_blocks, nbk);

    static const bool mxfp4_idx_env_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_MXFP4_IDX");
      return !e || e[0] != '0';
    }();
    const size_t q4_bytes = ((rb * ih * (id >> 1)) + 255ull) & ~255ull;
    const size_t qs_bytes = ((rb * ih * (id >> 5)) + 255ull) & ~255ull;
    const size_t k4_bytes = n_comp_end * (id >> 1);
    const bool use_mxfp4_idx = mxfp4_idx_env_on && dsv41_ops_device_is_sm120() &&
                               (n > tri::kDecodeRowsDefault) && (ih == 32) && (id == 128) &&
                               (q4_bytes + qs_bytes + k4_bytes <= ch.iq4_bytes);
    if (!use_mxfp4_idx) {
      if (!tri::fp4_qd_p2(tctx(), ch.iq, ch.iq4, m_tot * ih * id, err)) return false;
    }

    if (m_tot <= tri::kDecodeRowsDefault) {
      if (!tri::rowmm2(tctx(), ch.x + r_base * cfg.hidden * 2ull, cfg.hidden, lay.idx_proj_h, ch.wl,
                       m_tot, cfg.hidden, ih, err))
        return false;
    } else {
      uint64_t ip_bf16 = idx_proj_bf16[li];
      if (!ip_bf16) {
        launch_f32_to_bf16(lay.idx_proj, ch.ws_w, ih * cfg.hidden, cu_stream());
        ip_bf16 = ch.ws_w;
      }
      if (!blas_bf16_xwT_f32(ch.x + r_base * cfg.hidden * 2ull, ip_bf16, ch.wl,
                             can_sp_idx ? ch.sp_n : m_tot, cfg.hidden, ih, ih, err))
        return false;
    }
    launch_exact_bf16_scale(ch.wl, ch.iw, m_tot * ih, index_scale(id, ih), cu_stream());

    const uint64_t idx_c = slot_idx_codes_ptr(src, slot_id);
    const uint64_t idx_s = slot_idx_scales_ptr(src, slot_id);
    const uint64_t scr_q4 = ch.iq4;
    const uint64_t scr_qs = scr_q4 + q4_bytes;
    const uint64_t scr_k4 = scr_qs + qs_bytes;
    if (use_mxfp4_idx) {
      if (launch_repack_idx_k_mxfp4(idx_c, scr_k4, n_comp_end, cu_stream()) != 0) {
        err = "launch_repack_idx_k_mxfp4 failed";
        return false;
      }
    }

    uint64_t cur_vis_i64 = 0;
    auto topk_cb = [&](uint64_t keys, size_t ks, size_t rows, size_t nn, size_t k, uint64_t top) {
      // Only pass causal `vis` when running full-width topk (nn == n_comp_end), not pruned tile-max.
      const uint64_t v = (nn == n_comp_end) ? cur_vis_i64 : 0;
      return launch_topk_i64(keys, ks, rows, nn, k, top, cu_stream(), v) == 0;
    };

    for (size_t r0 = 0; r0 < m_tot; r0 += rb) {
      const size_t m = std::min(m_tot, r0 + rb) - r0;
      const size_t gr0 = r_base + r0;
      const uint64_t q = (use_mxfp4_idx ? ch.iq : ch.iq4) + r0 * ih * id * 2;
      const uint64_t wb = ch.iw + r0 * ih * 2;
      uint64_t vr = ch.vis + gr0 * 8;
      if (vr % 16 != 0) {
        launch_copy_rows(vr, m * 8, ch.vis_blk, m * 8, m * 8, 1, cu_stream());
        vr = ch.vis_blk;
      }
      cur_vis_i64 = vr;
      const uint64_t out = ch.cidx + gr0 * kk * 8;
      if (keyed) {
        if (use_mxfp4_idx) {
          if (launch_mxfp4_index_score_sm120(q, scr_k4, idx_s, wb, vr, ch.keys, ch.tmax, scr_q4,
                                             scr_qs, m, n_comp_end, true, true, cu_stream()) != 0) {
            err = "launch_mxfp4_index_score_sm120(keyed) failed";
            return false;
          }
        } else {
          if (!tri::index_score(tctx(), q, idx_c, idx_s, wb, vr, n_comp_end, ch.keys, 0, false,
                                true, ch.tmax, true, false, m, ih, id, err))
            return false;
        }
        if (kk == static_cast<size_t>(cfg.index_topk)) {
          if (!tri::topk_select_pruned(tctx(), ch.keys, n_comp_end, ch.tmax, kk, vr, out, ch.pbufs,
                                       ch.ktop, topk_cb, m, n_comp_end, err))
            return false;
        } else if (!tri::prunes(n_comp_end, kk)) {
          if (launch_topk_i64(ch.keys, n_comp_end, m, n_comp_end, kk, ch.ktop, cu_stream(), vr) !=
                  0 ||
              launch_topk_finish_i64(ch.ktop, vr, out, m, kk, cu_stream()) != 0) {
            err = "native pruned topk(direct) failed";
            return false;
          }
        } else {
          const size_t nt = (n_comp_end + tri::kIndexTile - 1) / tri::kIndexTile;
          if (launch_topk_i64(ch.tmax, nt, m, nt, kk, ch.ktop, cu_stream(), 0) != 0 ||
              launch_topk_finish_i64(ch.ktop, ch.pbufs.every, ch.pbufs.tpos, m, kk, cu_stream()) !=
                  0 ||
              launch_gather_tiles_i64(ch.keys, n_comp_end, ch.pbufs.tpos, ch.pbufs.cand, m,
                                      n_comp_end, kk, cu_stream()) != 0 ||
              launch_topk_i64(ch.pbufs.cand, kk * tri::kIndexTile, m, kk * tri::kIndexTile, kk,
                              ch.ktop, cu_stream(), 0) != 0 ||
              launch_topk_finish_i64(ch.ktop, vr, out, m, kk, cu_stream()) != 0) {
            err = "native pruned topk(2-stage) failed";
            return false;
          }
        }
      } else {
        if (use_mxfp4_idx) {
          if (launch_mxfp4_index_score_sm120(q, scr_k4, idx_s, wb, vr, ch.score, 0, scr_q4, scr_qs,
                                             m, n_comp_end, false, false, cu_stream()) != 0) {
            err = "launch_mxfp4_index_score_sm120(score) failed";
            return false;
          }
        } else {
          if (!tri::index_score(tctx(), q, idx_c, idx_s, wb, vr, n_comp_end, ch.score, 0, false,
                                false, 0, false, false, m, ih, id, err))
            return false;
        }
        const uint64_t mrows = ch.pool + gr0 * ch.pool_ms;
        if (pooled && li == cfg.candidate_source) {
          launch_block_max(ch.score, n_comp_end, n_comp_end, cb, vr, ch.bmax, nbk, m, cu_stream());
          launch_topk_indices(ch.bmax, nbk, m, nbk, pk, ch.every, ch.pidx, cu_stream());
          launch_pool_pick(ch.bmax, nbk, nbk, ch.pidx, pk, mrows, ch.pool_ms, 0, m, cu_stream());
        } else if (pooled && cfg.candidate_source < li) {
          launch_apply_pool(ch.score, n_comp_end, n_comp_end, cb, mrows, ch.pool_ms, m,
                            cu_stream());
        }
        launch_topk_indices(ch.score, n_comp_end, m, n_comp_end, kk, vr, out, cu_stream());
      }
    }
    if (can_sp_idx) {
      const uint64_t local_pack = ch.iq + static_cast<uint64_t>(split.rank) * sp_pack_shard_bytes;
      const uint64_t local_cidx = ch.cidx + r_base * kk * 8ull;
      if (use_u16_pack) {
        if (launch_pack_i64_to_u16(local_cidx, local_pack, m_tot * kk, cu_stream()) != 0) {
          err = "launch_pack_i64_to_u16 failed";
          return false;
        }
      } else {
        if (launch_pack_i64_to_i32(local_cidx, local_pack, m_tot * kk, cu_stream()) != 0) {
          err = "launch_pack_i64_to_i32 failed";
          return false;
        }
      }
      if (!rdma.all_gather_f32(local_pack, ch.iq, sp_pack_shard_bytes / 4ull, cu_stream(), err))
        return false;
      if (use_u16_pack) {
        if (launch_unpack_u16_to_i64(ch.iq, ch.cidx, n * kk, cu_stream()) != 0) {
          err = "launch_unpack_u16_to_i64 failed";
          return false;
        }
      } else {
        if (launch_unpack_i32_to_i64(ch.iq, ch.cidx, n * kk, cu_stream()) != 0) {
          err = "launch_unpack_i32_to_i64 failed";
          return false;
        }
      }
    }
    if (pooled && li == cfg.candidate_source) sh.pool = true;
    sh.kk = static_cast<int>(kk);
    return true;
  }

  struct AttnProfAccum {
    double in_ms = 0.0;
    double idx_ms = 0.0;
    double sa_ms = 0.0;
    double out_ms = 0.0;
  };

  bool prompt_attention(int li, size_t floor, bool kv_done, PromptShared& sh, int slot_id,
                        std::string& err, AttnProfAccum* attn_prof = nullptr,
                        bool out_bf16_pa = false, bool reuse_hc_x = false,
                        bool skip_out_proj = false, bool sp_attn_in = false,
                        bool skip_sp_qk_in = false) {
    using Clock = std::chrono::steady_clock;
    auto amark = [&](double& acc, auto&& fn) -> bool {
      if (!attn_prof) return fn();
      cudaStreamSynchronize(stream);
      const auto t0 = Clock::now();
      const bool ok = fn();
      cudaStreamSynchronize(stream);
      acc += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return ok;
    };
    const auto& lay = w.layers[li];
    const size_t n = ch.n, start = ch.start, hd = cfg.head_dim, rd_dim = cfg.rope_dim;
    const size_t hl = split.heads(cfg);
    const size_t hl_stride = std::max<size_t>(hl, 32);
    const RopePair rope = (lay.ratio != 0) ? comp_rope : plain_rope;
    const size_t ring_rows = cfg.window + kRingExtra;
    const uint64_t ring = slot_ring_ptr(li, slot_id);
    const size_t comp_end = (lay.ratio != 0) ? ((start + n) / lay.ratio) : 0;
    const size_t comp_kk = std::min<size_t>(cfg.index_topk, comp_end);
    // AOT RING=1 SPLITS=8 kernels exist only for NBLK in {4, 5, 20} (comp_kk == 0, <= 32, or >= topk).
    // For intermediate comp_kk (33..topk-1), route through ring_mode=false + one_split=true
    // (RING=0, SPLITS=1, FINAL=1), which has every power-of-2 NBLK variant {5, 6, 8, 12, 20}.
    // Use RING=1 SPLITS=8 only for single-token warm replay (n==1); multi-token short
    // suffix prefills (n=2..16) route through RING=0 SPLITS=1 (one_split) with padded cidx.
    const bool ring_mode =
        (n == 1) &&
        (lay.ratio == 0 || comp_kk <= 32 || comp_kk >= size_t(cfg.index_topk));
    const bool one_split = (!ring_mode && n <= tri::kDecodeRowsDefault);

    static const bool sa_fuse_qrope_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SA_FUSE_QROPE");
      return !e || e[0] != '0';
    }();
    static const bool sa_wsrc_f16_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SA_WSRC_F16");
      return !e || e[0] != '0';
    }();
    static const bool sa_fuse_nvfp4_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SA_FUSE_NVFP4");
      return !e || e[0] != '0';
    }();
    const bool use_native_sa_pre =
        native_prefill_sa_enabled() && !Dsv41NativeKernels::force_exact_moe() &&
        dsv41_ops_device_is_sm120() && !ring_mode && n > tri::kDecodeRowsDefault &&
        hl == 16 && hd == 512 && rd_dim == 64 && cfg.window == 128;
    const bool use_sa_qrope = use_native_sa_pre && sa_fuse_qrope_on && w.is_native;
    const size_t q_h_stride = use_sa_qrope ? hl : hl_stride;
    ch.o_is_nvfp4 = false;

    const size_t win_lo = (start >= size_t(cfg.window - 1)) ? (start - (cfg.window - 1)) : 0;
    const size_t lo = std::max(floor, win_lo);
    const size_t wsrc_rows = ring_mode ? ring_rows : (start - lo + n);
    const uint64_t kv = ch.wsrc + (start - lo) * hd * 2;
    if (!amark(attn_prof ? attn_prof->in_ms : dummy_prof_, [&]() -> bool {
          if (sp_attn_in) {
            const uint64_t x_sh = ch.x + ch.sp_r0 * cfg.hidden * 2ull;
            const uint64_t qr_sh = ch.qr + ch.sp_r0 * lay.wq_a.n * 2ull;
            const uint64_t kv_sh = kv + ch.sp_r0 * hd * 2ull;
            const size_t n_gemm =
                (((n + 15ull) & ~15ull) <= ch.cap) ? ((n + 15ull) & ~15ull) : n;
            if (!skip_sp_qk_in) {
              if (!mm_rows(ch.sp_n, lay.wq_a, x_sh, cfg.hidden, ch.qa, false, lay.wq_a.n, err,
                           reuse_hc_x))
                return false;
              const bool reuse_x = (lay.wq_a.fmt == 1 && lay.wkv.fmt == 1);
              if (!mm_rows(ch.sp_n, lay.wkv, x_sh, cfg.hidden, ch.y, false, hd, err, reuse_x))
                return false;
              if (!tri::rmsnorm(tctx(), ch.qa, lay.wq_a.n, lay.q_norm, qr_sh, lay.wq_a.n, cfg.eps,
                                ch.sp_rows, lay.wq_a.n, err))
                return false;
            }
            static const bool sp_qr_nvfp4_on = [] {
              const char* e = std::getenv("BLACKFOLD_DSV41_SP_QR_NVFP4");
              return !e || e[0] != '0';
            }();
            const bool ag_fp8 = sp_ag_fp8_enabled();
            const bool qr_nvfp4 = ag_fp8 && sp_qr_nvfp4_on &&
                                  !Dsv41NativeKernels::force_exact_moe() &&
                                  (li >= 2 && li <= cfg.layers - 2);
            const size_t qk = lay.wq_a.n;
            const bool ov_kv_ag = rdma_overlap_enabled() && (comm_stream != nullptr);
            // Overlap qr All-Gather on comm_stream behind kv_norm_rope on stream!
            if (ov_kv_ag) {
              cudaEventRecord(ov_comp_ev[1], stream);
              cudaStreamWaitEvent(comm_stream, ov_comp_ev[1], 0);
              if (!rdma.all_gather_bf16(qr_sh, ch.qr, ch.sp_n * qk, cu_comm_stream(), err,
                                        /*overlap_mode=*/false, ag_fp8, nullptr, qr_nvfp4)) {
                cudaStreamWaitEvent(stream, ov_comp_ev[1], 0);
                return false;
              }
              cudaEventRecord(ov_rdma_ev[1], comm_stream);
            }
            if (!tri::kv_norm_rope(tctx(), ch.y, lay.kv_norm, rope.cos, rope.sin,
                                   ch.pos + ch.sp_r0 * 8ull, ring, ring_rows, ch.neg, cfg.eps, true,
                                   rd_dim, kv_sh, ch.sp_rows, hd, err)) {
              if (ov_kv_ag) cudaStreamWaitEvent(stream, ov_rdma_ev[1], 0);
              return false;
            }
            if (ov_kv_ag) {
              cudaEventRecord(ov_comp_ev[0], stream);
              cudaStreamWaitEvent(comm_stream, ov_comp_ev[0], 0);
              if (!rdma.all_gather_bf16(kv_sh, kv, ch.sp_n * hd, cu_comm_stream(), err,
                                        /*overlap_mode=*/true, ag_fp8, nullptr,
                                        /*nvfp4_wire=*/false)) {
                cudaStreamWaitEvent(stream, ov_rdma_ev[1], 0);
                return false;
              }
              cudaEventRecord(ov_rdma_ev[0], comm_stream);
              cudaStreamWaitEvent(stream, ov_rdma_ev[1], 0);
            } else {
              if (!rdma.all_gather_bf16(qr_sh, ch.qr, ch.sp_n * qk, cu_stream(), err,
                                        /*overlap_mode=*/false, ag_fp8, nullptr, qr_nvfp4))
                return false;
              if (!rdma.all_gather_bf16(kv_sh, kv, ch.sp_n * hd, cu_stream(), err,
                                        /*overlap_mode=*/false, ag_fp8, nullptr,
                                        /*nvfp4_wire=*/false))
                return false;
            }
            if (!mm_rows(n_gemm, lay.wq_b, ch.qr, qk, ch.q, false, q_h_stride * hd, err)) {
              if (ov_kv_ag) cudaStreamWaitEvent(stream, ov_rdma_ev[0], 0);
              return false;
            }
            if (!use_sa_qrope) {
              if (w.is_native && rd_dim <= 512) {
                if (launch_rope_heads_bf16(ch.q, q_h_stride, rope.cos, rope.sin, ch.pos, n, hl, hd,
                                           rd_dim, false, cu_stream()) != 0) {
                  if (ov_kv_ag) cudaStreamWaitEvent(stream, ov_rdma_ev[0], 0);
                  err = "launch_rope_heads_bf16(ch.q) failed";
                  return false;
                }
              } else if (!tri::rope_heads(tctx(), ch.q, rope.cos, rope.sin, ch.pos, rd_dim, false, n,
                                          hl, hd, err, q_h_stride)) {
                if (ov_kv_ag) cudaStreamWaitEvent(stream, ov_rdma_ev[0], 0);
                return false;
              }
            }
            if (start > lo) {
              launch_fill_ring_idx_i64(ch.ring_idx, static_cast<int64_t>(lo),
                                       static_cast<int64_t>(ring_rows), start - lo, cu_stream());
              launch_gather_rows(ring, hd * 2, ch.ring_idx, ch.wsrc, hd * 2, hd * 2, start - lo,
                                 cu_stream());
            }
            launch_fill_iota_step_i64(ch.wlo, static_cast<int64_t>(lo), 0, 1, cu_stream());
            if (ov_kv_ag) cudaStreamWaitEvent(stream, ov_rdma_ev[0], 0);
            return true;
          }
          if (n > 128) {
            if (!mm_chunk(lay.wq_a, ch.x, cfg.hidden, ch.qa, false, lay.wq_a.n, err, reuse_hc_x))
              return false;
            const bool reuse_x = (lay.wq_a.fmt == 1 && lay.wkv.fmt == 1);
            if (!mm_chunk(lay.wkv, ch.x, cfg.hidden, ch.y, false, hd, err, reuse_x)) return false;
          } else {
            Dsv41Linear ls[2] = {lay.wq_a, lay.wkv};
            uint64_t xs[2] = {ch.x, ch.x};
            size_t ldxs[2] = {size_t(cfg.hidden), size_t(cfg.hidden)};
            uint64_t outs[2] = {ch.qa, ch.y};
            size_t ldos[2] = {lay.wq_a.n, hd};
            Exl3DType dts[2] = {Exl3DType::BF16, Exl3DType::BF16};
            if (!grouped(n, ls, xs, ldxs, outs, ldos, dts, 2, err)) return false;
          }
          if (!tri::rmsnorm(tctx(), ch.qa, lay.wq_a.n, lay.q_norm, ch.qr, lay.wq_a.n, cfg.eps, n,
                            lay.wq_a.n, err))
            return false;
          if (!mm_chunk(lay.wq_b, ch.qr, lay.wq_a.n, ch.q, false, q_h_stride * hd, err))
            return false;
          if (!use_sa_qrope) {
            if (w.is_native && rd_dim <= 512) {
              if (launch_rope_heads_bf16(ch.q, q_h_stride, rope.cos, rope.sin, ch.pos, n, hl, hd,
                                         rd_dim, false, cu_stream()) != 0) {
                err = "launch_rope_heads_bf16(ch.q) failed";
                return false;
              }
            } else if (!tri::rope_heads(tctx(), ch.q, rope.cos, rope.sin, ch.pos, rd_dim, false, n,
                                        hl, hd, err, q_h_stride)) {
              return false;
            }
          }

          if (ring_mode) {
            launch_fill_ring_idx_i64(ch.rslot, static_cast<int64_t>(start),
                                     static_cast<int64_t>(ring_rows), n, cu_stream());
            if (!tri::kv_norm_rope(tctx(), ch.y, lay.kv_norm, rope.cos, rope.sin, ch.pos, ring,
                                   ring_rows, ch.rslot, cfg.eps, true, rd_dim, ch.wsrc, n, hd, err))
              return false;
          } else if (start > lo) {
            launch_fill_ring_idx_i64(ch.ring_idx, static_cast<int64_t>(lo),
                                     static_cast<int64_t>(ring_rows), start - lo, cu_stream());
            launch_gather_rows(ring, hd * 2, ch.ring_idx, ch.wsrc, hd * 2, hd * 2, start - lo,
                               cu_stream());
          }
          const int64_t lo64 = ring_mode ? 0 : static_cast<int64_t>(lo);
          launch_fill_iota_step_i64(ch.wlo, lo64, 0, 1, cu_stream());
          if (!ring_mode) {
            if (!tri::kv_norm_rope(tctx(), ch.y, lay.kv_norm, rope.cos, rope.sin, ch.pos, ring,
                                   ring_rows, ch.neg, cfg.eps, true, rd_dim, kv, n, hd, err))
              return false;
          }
          return true;
        }))
      return false;

    tri::AttnComp comp{};
    size_t n_idx = 0;
    bool padded = false;
    if (lay.ratio != 0) {
      if (!amark(attn_prof ? attn_prof->idx_ms : dummy_prof_, [&]() -> bool {
            const size_t r = lay.ratio;
            bool kv_ran = false;
            if (lay.comp_wkv.present() && !kv_done) {
              if (!prompt_kv_source_update(li, sh, slot_id, err, sp_attn_in)) return false;
              kv_ran = true;
            }
            const int src = sh.kv_layer;
            const size_t n_comp_end = (start + n) / r;
            if (!sh.vis_valid || sh.vis_start != start || sh.vis_n != n || sh.vis_r != r) {
              const int vs = sh.vis_slot & 1;
              int64_t* dst_v = (pin_vis[vs] && n <= pin_chunk_cap) ? pin_vis[vs] : nullptr;
              if (dst_v != nullptr) {
                if (pin_vis_armed[vs] && pin_vis_ev[vs]) {
                  cudaEventSynchronize(pin_vis_ev[vs]);
                  pin_vis_armed[vs] = false;
                }
                for (size_t i = 0; i < n; ++i) dst_v[i] = static_cast<int64_t>((start + i + 1) / r);
                if (!upload(ch.vis, dst_v, n * 8, err)) return false;
                if (pin_vis_ev[vs]) {
                  cudaEventRecord(pin_vis_ev[vs], stream);
                  pin_vis_armed[vs] = true;
                }
                sh.vis_slot ^= 1;
              } else {
                std::vector<int64_t> vis_host(n);
                for (size_t i = 0; i < n; ++i)
                  vis_host[i] = static_cast<int64_t>((start + i + 1) / r);
                if (!upload(ch.vis, vis_host.data(), n * 8, err)) return false;
              }
              sh.vis_valid = true;
              sh.vis_start = start;
              sh.vis_n = n;
              sh.vis_r = r;
            }
            if (lay.idx_wq_b.present()) {
              const bool reuse_qr = (!kv_ran && lay.wq_b.fmt == 1 && lay.idx_wq_b.fmt == 1);
              if (!prompt_indexer(li, src, n_comp_end, rope, sh, slot_id, err, reuse_qr))
                return false;
            }
            const size_t kk = static_cast<size_t>(sh.kk);
            comp.kind = tri::AttnComp::Kind::Fp4;
            comp.codes = slot_comp_codes_ptr(src, slot_id);
            comp.scales = slot_comp_scales_ptr(src, slot_id);
            n_idx = kk;
            if (kk % 16 != 0 && (n > tri::kDecodeRowsDefault || one_split)) {
              const size_t kp = ((kk + 15) / 16) * 16;
              if (!memset8(ch.cidxp, 0xff, n * kp * 8, err)) return false;
              launch_copy_rows(ch.cidx, kk * 8, ch.cidxp, kp * 8, kk * 8, n, cu_stream());
              padded = true;
            }
            return true;
          }))
        return false;
    }

    if (!amark(attn_prof ? attn_prof->sa_ms : dummy_prof_, [&]() -> bool {
          const bool use_native_sa =
              use_native_sa_pre && (n_idx == 0 || comp.kind == tri::AttnComp::Kind::Fp4);
          if (use_native_sa) {
            uint64_t wsrc_f16_ptr = 0;
            if (sa_wsrc_f16_on && ch.wsrc_f16 != 0 && wsrc_rows > 0) {
              if (launch_convert_bf16_to_f16(ch.wsrc, ch.wsrc_f16, wsrc_rows * hd, cu_stream()) !=
                  0) {
                err = "launch_convert_bf16_to_f16(ch.wsrc) failed";
                return false;
              }
              wsrc_f16_ptr = ch.wsrc_f16;
            }
            const size_t n_woa_want =
                (skip_out_proj && ch.sp_active)
                    ? (ch.sp_n * split.world)
                    : ((ch.sp_active && (((n + 15ull) & ~15ull) <= ch.cap)) ? ((n + 15ull) & ~15ull)
                                                                            : n);
            const size_t gk_sa = (lay.groups > 0) ? (hl * hd / lay.groups) : 0;
            bool all_woa_nv =
                ((lay.groups == 2 && gk_sa == 4096) || (lay.groups == 4 && gk_sa == 2048));
            for (size_t g = 0; g < lay.groups && all_woa_nv; ++g) {
              if (lay.wo_a[g].nvfp4_words == 0 || lay.wo_a[g].nvfp4_scales == 0) all_woa_nv = false;
            }
            const bool use_sa_nvfp4 = sa_fuse_nvfp4_on && w.is_native && all_woa_nv &&
                                      (!skip_out_proj || ch.sp_active) && (n > 128) &&
                                      (n_woa_want >= 128) && ((n_woa_want & 15ull) == 0) &&
                                      (n <= n_woa_want);
            uint64_t out_q4 = 0, out_sf = 0;
            if (use_sa_nvfp4) {
              const size_t q4_row_bytes = gk_sa >> 1;
              const size_t q4_grp = n_woa_want * q4_row_bytes;
              const size_t sf_grp = ((n_woa_want + 127ull) & ~127ull) * (gk_sa >> 4);
              out_q4 = ch.o;
              out_sf = ch.o + static_cast<size_t>(lay.groups) * q4_grp;
              if (n < n_woa_want) {
                for (size_t g = 0; g < lay.groups; ++g) {
                  if (!memset8(out_q4 + g * q4_grp + n * q4_row_bytes, 0,
                               (n_woa_want - n) * q4_row_bytes, err))
                    return false;
                }
                if (!memset8(out_sf, 0, static_cast<size_t>(lay.groups) * sf_grp, err))
                  return false;
              } else if ((n_woa_want & 127ull) != 0) {
                if (!memset8(out_sf, 0, static_cast<size_t>(lay.groups) * sf_grp, err))
                  return false;
              }
              ch.o_is_nvfp4 = true;
              ch.o_nv_rows = n_woa_want;
              ch.o_nv_q4 = out_q4;
              ch.o_nv_sf = out_sf;
              ch.o_nv_q4_grp = q4_grp;
              ch.o_nv_sf_grp = sf_grp;
            }
            if (launch_dsv41_sparse_attn_prefill_sm120(
                    ch.q, ch.wsrc, ch.wlo, (n_idx > 0) ? comp.codes : 0,
                    (n_idx > 0) ? comp.scales : 0, (n_idx > 0) ? ch.cidx : 0, ch.pos, lay.sink,
                    rope.cos, rope.sin, ch.o, attn_scale(hd), n, q_h_stride, wsrc_rows, n_idx,
                    cu_stream(), use_sa_qrope, out_q4, out_sf, wsrc_f16_ptr, hl_stride,
                    lay.groups, n_woa_want) != 0) {
              err = "launch_dsv41_sparse_attn_prefill_sm120 failed";
              return false;
            }
          } else {
            tri::AttnParams ap{};
            ap.q = ch.q;
            ap.out = ch.o;
            ap.rows = n;
            ap.h = hl;
            ap.h_stride = hl_stride;
            ap.hd = hd;
            ap.sink = lay.sink;
            ap.wsrc = ring_mode ? ring : ch.wsrc;
            ap.wsrc_rows = wsrc_rows;
            ap.wlo = ch.wlo;
            ap.ring = ring_mode;
            ap.pm = ch.pm_;
            ap.pl = ch.pl_;
            ap.po = ch.po_;
            ap.comp = comp;
            ap.idx = n_idx > 0 ? (padded ? ch.cidxp : ch.cidx) : 0;
            ap.n_idx = n_idx;
            ap.pos = ch.pos;
            ap.scale = attn_scale(hd);
            ap.window = cfg.window;
            ap.one_split = one_split;
            if (!tri::sparse_attn(tctx(), ap, err)) return false;
            if (!tri::rope_heads(tctx(), ch.o, rope.cos, rope.sin, ch.pos, rd_dim, true, n, hl, hd,
                                 err, hl_stride))
              return false;
          }

          const size_t keep = ring_mode ? 0 : std::min(n, ring_rows);
          if (keep > 0) {
            launch_fill_ring_idx_i64(ch.ring_idx, static_cast<int64_t>(start + n - keep),
                                     static_cast<int64_t>(ring_rows), keep, cu_stream());
            launch_scatter_rows(kv + (n - keep) * hd * 2, hd * 2, ch.ring_idx, ring, hd * 2,
                                hd * 2, keep, cu_stream());
          }
          return true;
        }))
      return false;

    if (skip_out_proj) return true;

    return amark(attn_prof ? attn_prof->out_ms : dummy_prof_, [&]() -> bool {
      const size_t groups = lay.groups;
      const size_t gk = hl * hd / groups;
      const size_t uw = groups * lay.wo_a[0].n;
      const size_t n_gemm =
          (ch.sp_active && (((n + 15ull) & ~15ull) <= ch.cap)) ? ((n + 15ull) & ~15ull) : n;
      if (n > 128 || (ch.o_is_nvfp4 && ch.o_nv_rows == n_gemm)) {
        size_t col = 0;
        for (size_t g = 0; g < groups; ++g) {
          if (ch.o_is_nvfp4 && ch.o_nv_rows == n_gemm) {
            if (!native.linear_nvfp4_prequant(cu_stream(), lay.wo_a[g],
                                              ch.o_nv_q4 + g * ch.o_nv_q4_grp,
                                              ch.o_nv_sf + g * ch.o_nv_sf_grp,
                                              ch.u + col * 2, uw, n_gemm, err))
              return false;
          } else {
            if (!mm_rows(n_gemm, lay.wo_a[g], ch.o + g * gk * 2, hl_stride * hd, ch.u + col * 2,
                         false, uw, err))
              return false;
          }
          col += lay.wo_a[g].n;
        }
      } else {
        uint64_t xs[4], outs[4];
        size_t lds[4] = {hl_stride * hd, hl_stride * hd, hl_stride * hd, hl_stride * hd};
        size_t oss[4] = {uw, uw, uw, uw};
        Exl3DType dts[4] = {Exl3DType::BF16, Exl3DType::BF16, Exl3DType::BF16, Exl3DType::BF16};
        size_t col = 0;
        for (size_t g = 0; g < groups; ++g) {
          xs[g] = ch.o + g * gk * 2;
          outs[g] = ch.u + col * 2;
          col += lay.wo_a[g].n;
        }
        if (!grouped(n, lay.wo_a, xs, lds, outs, oss, dts, groups, err)) return false;
      }
      return mm_rows(n_gemm, lay.wo_b, ch.u, uw, ch.pa, !out_bf16_pa, cfg.hidden, err);
    });
  }

  double dummy_prof_ = 0.0;

  bool prompt_engram_apply(int li, const int32_t* seq, size_t seq_len, PrefillEngramPlan* pf_eng,
                           int seq_slot, std::string& err) {
    const auto& lay = w.layers[li];
    if (!lay.engram_wkv.present()) return true;
    const size_t n = ch.n;
    if (!flush_pending_hc_post(err)) return false;
    const int eslot = std::max(0, std::min(1, cfg.engram_slot(li)));
    const bool hit_persist =
        pf_eng && (pf_eng->in_flight || pf_eng->ready) &&
        pf_eng->in_flight_seq_slot == seq_slot && pf_eng->in_flight_layer == li &&
        pf_eng->in_flight_buf_slot == eslot && pf_eng->in_flight_start == ch.start &&
        pf_eng->in_flight_n == n;
    if (hit_persist) {
      if (pf_eng->in_flight) {
        if (!wait_engram_job(err)) return false;
        pf_eng->in_flight = false;
      }
      pf_eng->ready = false;
    } else {
      if (pf_eng && pf_eng->in_flight) {
        std::string ign;
        wait_engram_job(ign);
        pf_eng->in_flight = false;
      }
      if (pf_eng) pf_eng->ready = false;
      if (eng_upload_armed[eslot]) {
        cudaEventSynchronize(eng_upload_ev[eslot]);
        eng_upload_armed[eslot] = false;
      }
      const size_t need_elems = n * split.engram_rows(cfg);
      if (pin_engram[eslot] && need_elems <= pin_engram_elems) {
        size_t out_elems = 0;
        if (!engram.fetch_rows_into(li, seq, seq_len, ch.start, n, pin_engram[eslot],
                                    pin_engram_elems, out_elems, err))
          return false;
        eng_job_out_elems[eslot] = out_elems;
        eng_job_in_pin[eslot] = true;
      } else {
        if (!engram.fetch_rows(li, seq, seq_len, ch.start, n, engram_buf[eslot], err)) return false;
        eng_job_out_elems[eslot] = engram_buf[eslot].size();
        eng_job_in_pin[eslot] = false;
      }
    }
    const void* src_host = eng_job_in_pin[eslot]
                               ? static_cast<const void*>(pin_engram[eslot])
                               : static_cast<const void*>(engram_buf[eslot].data());
    if (!upload(ch.eb, src_host, eng_job_out_elems[eslot] * 2, err)) return false;
    if (eng_upload_ev[eslot]) {
      cudaEventRecord(eng_upload_ev[eslot], stream);
      eng_upload_armed[eslot] = true;
    }

    // Overlap the NEXT Engram layer (or next chunk's layer 1) behind GPU compute!
    if (pf_eng && !pf_eng->in_flight && !cfg.engram_layers.empty()) {
      int next_layer = -1;
      int next_slot = -1;
      int next_seq_slot = seq_slot;
      size_t nstart = 0, nn = 0;
      if (eslot + 1 < static_cast<int>(cfg.engram_layers.size())) {
        next_layer = cfg.engram_layers[eslot + 1];
        next_slot = eslot + 1;
        nstart = ch.start;
        nn = n;
      } else if (pf_eng->next_n > 0 && pf_eng->next_seq_slot == seq_slot) {
        next_layer = cfg.engram_layers[0];
        next_slot = 0;
        next_seq_slot = pf_eng->next_seq_slot;
        nstart = pf_eng->next_start;
        nn = pf_eng->next_n;
      }
      if (next_layer >= 0 && next_slot >= 0 && next_slot < 2) {
        if (eng_upload_armed[next_slot]) {
          cudaEventSynchronize(eng_upload_ev[next_slot]);
          eng_upload_armed[next_slot] = false;
        }
        kick_engram_job(next_layer, next_slot, seq, seq_len, nstart, nn);
        pf_eng->in_flight = true;
        pf_eng->ready = false;
        pf_eng->in_flight_seq_slot = next_seq_slot;
        pf_eng->in_flight_layer = next_layer;
        pf_eng->in_flight_buf_slot = next_slot;
        pf_eng->in_flight_start = nstart;
        pf_eng->in_flight_n = nn;
      }
    }

    const size_t en = lay.engram_wkv.n;
    const size_t n_gemm =
        (ch.sp_active && (((n + 15ull) & ~15ull) <= ch.cap)) ? ((n + 15ull) & ~15ull) : n;
    if (n_gemm > n) {
      if (!memset8(ch.eb + n * lay.engram_wkv.k * 2ull, 0,
                   (n_gemm - n) * lay.engram_wkv.k * 2ull, err)) {
        return false;
      }
    }
    static const int eng_rs_mode_cfg = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_SP_RS_MODE"); e && e[0]) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 0 && v <= 2) return static_cast<int>(v);
      }
      return 2;
    }();
    static const int eng_l1_rs_mode_cfg = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_ENG_L1_RS_MODE"); e && e[0]) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 0 && v <= 2) return static_cast<int>(v);
      }
      return 2;
    }();
    const int eng_rs_mode =
        Dsv41NativeKernels::force_exact_moe()
            ? 0
            : ((li >= 2 && li <= cfg.layers - 2)
                   ? eng_rs_mode_cfg
                   : (((!ch.exact_query_chunk || ch.n >= 4096) && li == 1) ? eng_l1_rs_mode_cfg
                                                                           : 0));
    static const bool eng_prof = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_PROFILE");
      return e && e[0] == '1';
    }();
    if (ch.sp_active && ((ch.sp_n * en) & 31u) == 0) {
      using EClock = std::chrono::steady_clock;
      double t_wkv = 0.0, t_rs = 0.0, t_gate = 0.0;
      auto emark = [&](double& acc, auto&& fn) -> bool {
        if (!eng_prof || split.rank != 0) return fn();
        cudaStreamSynchronize(stream);
        const auto t0 = EClock::now();
        const bool ok = fn();
        cudaStreamSynchronize(stream);
        acc = std::chrono::duration<double, std::milli>(EClock::now() - t0).count();
        return ok;
      };
      static const bool eng_ov_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_ENG_OV");
        return !e || e[0] != '0';
      }();
      const bool can_eng_ov =
          eng_ov_on && rdma_overlap_enabled() && (comm_stream != nullptr) && (ch.sp_n % 2 == 0) &&
          ((ch.sp_n / 2) >= 256) && (((ch.sp_n / 2) & 127u) == 0) &&
          ((((ch.sp_n / 2) * en) & 31u) == 0) && (n_gemm == ch.sp_n * split.world);
      if (can_eng_ov) {
        const size_t sub_sp_n = ch.sp_n / 2;
        const size_t ek_k = lay.engram_wkv.k;
        const size_t wide = static_cast<size_t>(cfg.hc) * cfg.hidden;
        if (!emark(t_wkv, [&]() -> bool {
              for (size_t b = 0; b < 2; ++b) {
                const uint64_t ek_band = ch.ek + b * split.world * sub_sp_n * en * 2ull;
                const uint64_t kv_band = ch.kv + b * sub_sp_n * en * 2ull;
                for (size_t r = 0; r < split.world; ++r) {
                  const size_t r0_src = r * ch.sp_n + b * sub_sp_n;
                  if (!mm_rows(sub_sp_n, lay.engram_wkv, ch.eb + r0_src * ek_k * 2ull, ek_k,
                               ek_band + r * sub_sp_n * en * 2ull, false, en, err)) {
                    if (b > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[b - 1], 0);
                    return false;
                  }
                }
                cudaEventRecord(ov_comp_ev[b], stream);
                cudaStreamWaitEvent(comm_stream, ov_comp_ev[b], 0);
                if (!rdma.reduce_scatter_sum_bf16(ek_band, kv_band, sub_sp_n * en,
                                                  cu_comm_stream(), err, /*overlap_mode=*/true,
                                                  eng_rs_mode)) {
                  cudaStreamWaitEvent(stream, ov_comp_ev[b], 0);
                  return false;
                }
                cudaEventRecord(ov_rdma_ev[b], comm_stream);
              }
              return true;
            }))
          return false;
        if (!emark(t_gate, [&]() -> bool {
              for (size_t b = 0; b < 2; ++b) {
                cudaStreamWaitEvent(stream, ov_rdma_ev[b], 0);
                const size_t off = b * sub_sp_n;
                const size_t sub_rows =
                    (ch.sp_rows > off) ? std::min(sub_sp_n, ch.sp_rows - off) : 0;
                if (sub_rows == 0) continue;
                if (!tri::engram_gate(tctx(), ch.h + off * wide * 2ull, ch.kv + off * en * 2ull,
                                      lay.engram_qk, ch.h_alt + off * wide * 2ull, cfg.eps,
                                      sub_rows, cfg.hidden, err)) {
                  if (b == 0) cudaStreamWaitEvent(stream, ov_rdma_ev[1], 0);
                  return false;
                }
              }
              return true;
            }))
          return false;
      } else {
        if (!emark(t_wkv, [&]() {
              return mm_rows(n_gemm, lay.engram_wkv, ch.eb, lay.engram_wkv.k, ch.ek, false, en, err);
            }))
          return false;
        if (!emark(t_rs, [&]() {
              return rdma.reduce_scatter_sum_bf16(ch.ek, ch.kv, ch.sp_n * en, cu_stream(), err, false,
                                                  eng_rs_mode);
            }))
          return false;
        if (ch.sp_rows > 0) {
          if (!emark(t_gate, [&]() {
                return tri::engram_gate(tctx(), ch.h, ch.kv, lay.engram_qk, ch.h_alt, cfg.eps,
                                        ch.sp_rows, cfg.hidden, err);
              }))
            return false;
        }
      }
      if (eng_prof && split.rank == 0) {
        std::fprintf(stderr,
                     "DSV41_ENG_SUB(L=%d n=%zu mode=%d): wkv=%.2fms rs=%.2fms gate=%.2fms\n",
                     li, n, eng_rs_mode, t_wkv, t_rs, t_gate);
      }
      std::swap(ch.h, ch.h_alt);
      return true;
    }
    const bool eng_bf16 = can_use_prefill_bf16_ar(n * en);
    if (eng_bf16) {
      if (!mm_chunk(lay.engram_wkv, ch.eb, lay.engram_wkv.k, ch.ek, false, en, err)) return false;
      if (!rdma.all_reduce_sum_bf16(ch.ek, ch.kv, n * en, cu_stream(), err)) return false;
    } else {
      if (!mm_chunk(lay.engram_wkv, ch.eb, lay.engram_wkv.k, ch.ek, true, en, err)) return false;
      if (!reduce_sum_f32(ch.ek, ch.ekg, n * en, err, true)) return false;
      if (use_rdma_sum()) {
        launch_f32_to_bf16(ch.ekg, ch.kv, n * en, cu_stream());
      } else if (split.world == 2) {
        launch_add2_bf16(ch.ekg, ch.ekg + n * en * 4, ch.kv, n * en, cu_stream());
      } else {
        launch_sum_world_bf16(ch.ekg, ch.kv, n * en, split.world, cu_stream());
      }
    }
    if (!tri::engram_gate(tctx(), ch.h, ch.kv, lay.engram_qk, ch.h_alt, cfg.eps, n, cfg.hidden,
                          err))
      return false;
    std::swap(ch.h, ch.h_alt);
    return true;
  }

  bool prompt_replay_cut(int li, size_t replay, PromptShared& sh, int slot_id, bool& keep_going,
                         std::string& err) {
    if (!prompt_attn_mixes(li, err)) return false;
    if (!prompt_kv_source_update(li, sh, slot_id, err)) return false;
    const size_t first = std::max(ch.start, replay) - ch.start;
    if (first >= ch.n) {
      ch.sp_active = false;
      ch.sp_n = 0;
      ch.sp_r0 = 0;
      ch.sp_rows = 0;
      keep_going = false;
      return true;
    }
    if (first > 0) {
      const size_t n = ch.n - first;
      if (ch.sp_active) {
        if (!sp_exit_to_replicated(first, n, err)) return false;
      } else {
        const size_t row_h = cfg.hc * cfg.hidden * 2;
        launch_copy_rows(ch.h + first * row_h, row_h, ch.h_alt, row_h, row_h, n, cu_stream());
        std::swap(ch.h, ch.h_alt);
        const size_t row_p = cfg.hc * 4;
        launch_copy_rows(ch.pre + first * row_p, row_p, ch.pre_f, row_p, row_p, n, cu_stream());
        std::swap(ch.pre, ch.pre_f);
      }
      ch.start += first;
      ch.n = n;
      ch.pos += first * 8;
    }
    keep_going = true;
    return true;
  }

  bool prompt_fill_chunk(const int32_t* seq, size_t seq_len, size_t start, size_t n, size_t replay,
                         bool& reached_head, std::string& err, bool capture_hiddens = false,
                         PrefillEngramPlan* pf_engram = nullptr, int slot_id = 0,
                         bool absorb_dpool = true, bool skip_final_head = false,
                         const std::vector<Dsv41ImageSpan>* mm_spans = nullptr) {
    using Clock = std::chrono::steady_clock;
    static const bool prof_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_PROFILE");
      return e && e[0] == '1';
    }();
    double pf_eng = 0, pf_amix = 0, pf_attn = 0, pf_ga = 0, pf_ga_wo = 0, pf_ga_fmix = 0,
           pf_fmix = 0, pf_route = 0, pf_exp = 0, pf_gm = 0, pf_tail = 0;
    if (prof_on && split.rank == 0) Dsv41NativeKernels::reset_moe_subprof();
    AttnProfAccum attn_prof{};
    AttnProfAccum* attn_prof_ptr = (prof_on && split.rank == 0) ? &attn_prof : nullptr;
    auto pmark = [&](double& acc, auto&& fn) -> bool {
      if (!prof_on || split.rank != 0) return fn();
      cudaStreamSynchronize(stream);
      auto t0 = Clock::now();
      bool ok = fn();
      cudaStreamSynchronize(stream);
      acc += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return ok;
    };
    const auto t_chunk0 = Clock::now();
    reached_head = false;
    ch.n = n;
    ch.start = start;
    ch.total_seq_len = seq_len;
    ch.pending = false;
    ch.pending_bf16 = false;
    ch.exact_query_chunk =
        (start + n >= seq_len) && ((n <= 4096) || (start > 0 && n <= 8192));
    ch.gm_ov_pending = false;
    ch.gm_ov_bands = 0;
    const bool use_pin_ip = (pin_ids && pin_pos && n <= pin_chunk_cap);
    if (use_pin_ip && pin_chunk_armed && pin_chunk_ev) {
      cudaEventSynchronize(pin_chunk_ev);
      pin_chunk_armed = false;
    }
    int64_t* ids_dst = use_pin_ip ? pin_ids : host_ids64.data();
    int64_t* pos_dst = use_pin_ip ? pin_pos : host_pos.data();
    for (size_t j = 0; j < n; ++j) {
      ids_dst[j] = seq[start + j];
      pos_dst[j] = static_cast<int64_t>(start + j);
    }
    if (!upload(ch.ids, ids_dst, n * 8, err)) return false;
    ch.pos = ch.pos0;
    if (!upload(ch.pos, pos_dst, n * 8, err)) return false;
    if (use_pin_ip && pin_chunk_ev) {
      cudaEventRecord(pin_chunk_ev, stream);
      pin_chunk_armed = true;
    }
    const bool has_mm_spans = (mm_spans != nullptr && !mm_spans->empty());
    bool has_mm_mask = false;
    ch.sp_active = false;
    ch.sp_n = 0;
    ch.sp_r0 = 0;
    ch.sp_rows = 0;
    if (!has_mm_spans && sp_prefill_enabled() && split.world >= 4 && use_rdma_sum() &&
        w.is_native && fused_hc_enabled() && !Dsv41NativeKernels::force_exact_moe() &&
        !capture_hiddens && n >= 512 && ((cfg.hidden & 31u) == 0) && ((cfg.hc & 3u) == 0)) {
      // Wave BC-1: Align sp_n to 256 (or 128) when padding <= 12.5% and every rank keeps >= 128
      // valid rows, enabling BOTH 2-band wo_b+ga_RS+fmix overlap AND fused cuBLASLt NVFP4 shared
      // expert on non-128-aligned real prompts (e.g. C4 n=15,463 -> sp_n=4096, needles n=9,595).
      const size_t w_sz = static_cast<size_t>(split.world);
      auto try_sp_align = [&](size_t align, size_t max_pad_div) -> size_t {
        const size_t cand = ((n + w_sz * align - 1ull) / (w_sz * align)) * align;
        const size_t pad_tot = cand * w_sz;
        if (pad_tot > ch.cap) return 0;
        if (cand * (w_sz - 1ull) + 128ull > n) return 0;
        if (max_pad_div > 0 && (pad_tot - n) * max_pad_div > n) return 0;
        return cand;
      };
      size_t sp_n = try_sp_align(256ull, 8ull);
      if (sp_n == 0) sp_n = try_sp_align(128ull, 8ull);
      if (sp_n == 0) {
        sp_n = ((n + w_sz * 16ull - 1ull) / (w_sz * 16ull)) * 16ull;
        if (sp_n * w_sz > ch.cap) {
          sp_n = ((n + w_sz * 8ull - 1ull) / (w_sz * 8ull)) * 8ull;
        }
      }
      const size_t n_pad = sp_n * split.world;
      bool all_bf16_exp = (n_pad <= ch.cap) && can_use_prefill_bf16_ar(n_pad * cfg.hidden);
      for (int li = 0; all_bf16_exp && li < cfg.layers; ++li) {
        if (!Dsv41NativeKernels::supports_bf16_experts_out(w.layers[li].experts, n)) {
          all_bf16_exp = false;
        }
      }
      if (all_bf16_exp) {
        ch.sp_active = true;
        ch.sp_n = sp_n;
        ch.sp_r0 = static_cast<size_t>(split.rank) * sp_n;
        ch.sp_rows = (n > ch.sp_r0) ? std::min(sp_n, n - ch.sp_r0) : 0;
        if (n_pad > n) {
          const size_t pad_rows = n_pad - n;
          const size_t hl_stride = std::max<size_t>(split.heads(cfg), 32);
          if (!memset8(ch.x + n * cfg.hidden * 2ull, 0, pad_rows * cfg.hidden * 2ull, err) ||
              !memset8(ch.qr + n * w.layers[0].wq_a.n * 2ull, 0,
                       pad_rows * w.layers[0].wq_a.n * 2ull, err) ||
              !memset8(ch.o + n * hl_stride * cfg.head_dim * 2ull, 0,
                       pad_rows * hl_stride * cfg.head_dim * 2ull, err) ||
              !memset8(ch.pa + n * cfg.hidden * 2ull, 0, pad_rows * cfg.hidden * 2ull, err) ||
              !memset8(ch.pm + n * cfg.hidden * 2ull, 0, pad_rows * cfg.hidden * 2ull, err)) {
            return false;
          }
          if (ch.ek) {
            for (const auto& lay : w.layers) {
              if (lay.engram_wkv.present()) {
                if (!memset8(ch.ek + n * lay.engram_wkv.n * 2ull, 0,
                             pad_rows * lay.engram_wkv.n * 2ull, err)) {
                  return false;
                }
                break;
              }
            }
          }
        }
      }
    }
    if (ch.sp_active) {
      if (ch.sp_rows > 0 &&
          !tri::embed_init(tctx(), w.embed, ch.ids + ch.sp_r0 * 8ull, ch.h, ch.pre, ch.sp_rows,
                           cfg.hidden, cfg.hc, err)) {
        return false;
      }
    } else {
      if (!tri::embed_init(tctx(), w.embed, ch.ids, ch.h, ch.pre, n, cfg.hidden, cfg.hc, err))
        return false;
      if (has_mm_spans) {
        std::vector<uint8_t> mm_mask_h(n, 0u);
        for (const auto& sp : *mm_spans) {
          const size_t sp_lo = static_cast<size_t>(sp.start);
          const size_t sp_hi = sp_lo + static_cast<size_t>(sp.num_tokens);
          const size_t ov_lo = std::max(start, sp_lo);
          const size_t ov_hi = std::min(start + n, sp_hi);
          if (ov_lo >= ov_hi) continue;
          has_mm_mask = true;
          const size_t copy_rows = ov_hi - ov_lo;
          const size_t src_row0 = ov_lo - sp_lo;
          const size_t dst_row0 = ov_lo - start;
          for (size_t r = dst_row0; r < dst_row0 + copy_rows; ++r) mm_mask_h[r] = 1u;
          const size_t bytes = copy_rows * static_cast<size_t>(cfg.hidden) * 2u;
          if (bytes > mm_embed_cap) {
            if (mm_embed_dev) {
              cudaFree(mm_embed_dev);
              mm_embed_dev = nullptr;
              mm_embed_cap = 0;
            }
            if (cudaMalloc(&mm_embed_dev, bytes) != cudaSuccess) {
              err = "cudaMalloc(mm_embed_dev) failed";
              return false;
            }
            mm_embed_cap = bytes;
          }
          if (cudaMemcpyAsync(mm_embed_dev,
                              sp.embeds_bf16.data() + src_row0 * static_cast<size_t>(cfg.hidden),
                              bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "cudaMemcpyAsync(mm_embed_dev) failed";
            return false;
          }
          if (launch_dsv41_inject_image_embeds(ch.h, reinterpret_cast<uint64_t>(mm_embed_dev),
                                               dst_row0, copy_rows, cfg.hidden, cfg.hc,
                                               cu_stream()) != 0) {
            err = "launch_dsv41_inject_image_embeds failed";
            return false;
          }
        }
        if (has_mm_mask) {
          if (n > mm_mask_cap) {
            if (mm_mask_dev) {
              cudaFree(mm_mask_dev);
              mm_mask_dev = nullptr;
              mm_mask_cap = 0;
            }
            if (cudaMalloc(&mm_mask_dev, n) != cudaSuccess) {
              err = "cudaMalloc(mm_mask_dev) failed";
              return false;
            }
            mm_mask_cap = n;
          }
          if (cudaMemcpyAsync(mm_mask_dev, mm_mask_h.data(), n, cudaMemcpyHostToDevice, stream) !=
              cudaSuccess) {
            err = "cudaMemcpyAsync(mm_mask_dev) failed";
            return false;
          }
        }
      }
    }

    PromptShared sh{};
    size_t floor = 0;
    int kv_done = -1;
    int ran_layers = 0;
    for (int li = 0; li < cfg.layers; ++li) {
      if (li == cfg.layers / 2) {
        bool keep = false;
        if (!prompt_replay_cut(li, replay, sh, slot_id, keep, err)) return false;
        if (!keep) {
          if (prof_on && split.rank == 0) {
            double tot = std::chrono::duration<double, std::milli>(Clock::now() - t_chunk0).count();
            const auto ms = Dsv41NativeKernels::get_moe_subprof();
            std::fprintf(stderr,
                         "DSV41_PREFILL_CHUNK(enc-only start=%zu n=%zu L=%d): total=%.1fms (%.0f tok/s) | "
                         "engram=%.1f amix=%.1f attn=%.1f(in=%.1f idx=%.1f sa=%.1f out=%.1f) "
                         "ga=%.1f(wo=%.1f fmix=%.1f) fmix=%.1f route=%.1f experts=%.1f gm=%.1f\n",
                         start, n, ran_layers, tot, n * 1000.0 / std::max(tot, 0.001),
                         pf_eng, pf_amix, pf_attn, attn_prof.in_ms, attn_prof.idx_ms,
                         attn_prof.sa_ms, attn_prof.out_ms, pf_ga, pf_ga_wo, pf_ga_fmix, pf_fmix,
                         pf_route, pf_exp, pf_gm);
            if (ms.calls > 0) {
              std::fprintf(stderr,
                           "DSV41_MOE_SUBPROF(enc-only calls=%zu): shared=%.1f group=%.1f quant=%.1f "
                           "w13=%.1f w2=%.1f\n",
                           ms.calls, ms.shared_ms, ms.group_ms, ms.quant_x_ms, ms.w13_swiglu_ms,
                           ms.w2_direct_ms);
            }
          }
          return true;  // encoder-only chunk done
        }
        floor = replay;
        kv_done = li;
      }
      ++ran_layers;
      if (w.layers[li].engram_wkv.present()) {
        if (!pmark(pf_eng, [&]() {
              return prompt_engram_apply(li, seq, seq_len, pf_engram, slot_id, err);
            }))
          return false;
      }
      if (absorb_dpool && opts.use_dspark && w.dspark.present()) {
        for (size_t j = 0; j < cfg.dspark_taps.size(); ++j) {
          if (cfg.dspark_taps[j] == li) {
            if (ch.sp_active && !sp_exit_to_replicated(0, ch.n, err)) return false;
            if (!flush_pending_hc_post(err)) return false;
            launch_exact_hc_mean4(ch.h, ch.taps + j * ch.cap * cfg.hidden * 2, cfg.hidden, ch.n,
                                  cfg.hidden, cu_stream());
          }
        }
      }
      static const bool sp_attn_in_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_SP_ATTN_IN");
        return !e || e[0] != '0';
      }();
      static const bool sp_idx_env_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_SP_IDX");
        return !e || e[0] != '0';
      }();
      const auto& lay_a = w.layers[li];
      const size_t r_a = lay_a.ratio;
      // Must be 100% rank-identical across all TP ranks (never depend on rank-local slot state
      // like active_slot_count(), since release_slot() only runs on rank 0).
      const size_t comp_lim_a =
          (r_a > 0) ? (((slot_id == 0 && seq_len > slot_cap) ? caches.cap : slot_cap) / r_a) : 0;
      const bool sp_attn_in =
          ch.sp_active && sp_attn_in_on && sp_idx_env_on && (ch.n >= 512) && (kv_done != li) &&
          (ch.sp_n * split.world <= ch.cap) && (ch.sp_n >= kRawRows) &&
          (ch.sp_n * (split.world - 1) + kRawRows <= ch.n) &&
          ((ch.sp_n * cfg.head_dim) % 32u == 0u) && ((ch.sp_n * lay_a.wq_a.n) % 32u == 0u) &&
          (r_a == 0 ||
           ((ch.start % r_a == 0) && (ch.sp_n % r_a == 0) &&
            (ch.start / r_a + (ch.sp_n / r_a) * split.world <= comp_lim_a) &&
            (!lay_a.idx_wk.present() ||
             ((((slot_cbase(slot_id, r_a) + ch.start / r_a) * (cfg.index_head_dim / 32)) &
               15ull) == 0ull))));
      bool hc_amix_h32 = false;
      bool did_sp_qk_in = false;
      if (!pmark(pf_amix, [&]() {
            return prompt_attn_mixes(li, err, &hc_amix_h32, sp_attn_in,
                                     sp_attn_in ? &did_sp_qk_in : nullptr);
          }))
        return false;
      const bool attn_bf16 =
          ch.sp_active || ((ch.n >= 64) && can_use_prefill_bf16_ar(ch.n * cfg.hidden));
      size_t attn_ov_r0[ChunkBufs::kMaxOvBands]{};
      size_t attn_ov_br[ChunkBufs::kMaxOvBands]{};
      const size_t attn_ov_k =
          (!ch.sp_active && rdma_overlap_enabled() && comm_stream != nullptr && attn_bf16 &&
           w.is_native && fused_hc_enabled() && use_rdma_sum() && ch.n > 128)
              ? compute_ov_bands(ch.n, rdma_overlap_attn_bands(), 256, attn_ov_r0, attn_ov_br)
              : 0;
      const size_t sp_attn_ov_want = rdma_overlap_sp_attn_bands();
      const size_t sp_attn_ov_k =
          (ch.sp_active && rdma_overlap_enabled() && comm_stream != nullptr && w.is_native &&
           fused_hc_enabled() && use_rdma_sum() && sp_attn_ov_want >= 2 &&
           (ch.sp_n * split.world <= ch.cap) && (ch.sp_n % sp_attn_ov_want == 0) &&
           ((ch.sp_n / sp_attn_ov_want) >= 256) &&
           (((ch.sp_n / sp_attn_ov_want) & 127u) == 0) &&
           ((((ch.sp_n / sp_attn_ov_want) * cfg.hidden) & 31u) == 0))
              ? sp_attn_ov_want
              : 0;
      if (!pmark(pf_attn, [&]() {
            return prompt_attention(li, floor, kv_done == li, sh, slot_id, err, attn_prof_ptr,
                                    attn_bf16, hc_amix_h32,
                                    /*skip_out_proj=*/(attn_ov_k >= 2 || sp_attn_ov_k >= 2),
                                    sp_attn_in, did_sp_qk_in);
          }))
        return false;
      static const bool sp_route_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_SP_ROUTE");
        return !e || e[0] != '0';
      }();
      const size_t sl_ffn = cfg.top_k + 1;
      const bool can_sp_route =
          ch.sp_active && sp_route_on && (ch.n > tri::kDecodeRowsDefault) &&
          (ch.sp_n * split.world <= ch.cap) && ((ch.sp_n * sl_ffn) % 4u == 0u);
      static const int sp_rs_mode = [] {
        if (const char* e = std::getenv("BLACKFOLD_DSV41_SP_RS_MODE"); e && e[0]) {
          const long v = std::strtol(e, nullptr, 10);
          if (v >= 0 && v <= 2) return static_cast<int>(v);
        }
        return 2;  // default NVFP4 1x16 RS (45.5% smaller wire, zero NLL drift) on L2..L38
      }();
      const int eff_rs_mode =
          (!Dsv41NativeKernels::force_exact_moe() && li >= 1 && li <= cfg.layers - 2) ? sp_rs_mode
                                                                                      : 0;
      bool ffn_ag_deferred = false;
      if (ch.sp_active && sp_attn_ov_k >= 2) {
        // Stream-overlapped SP=4 pipeline: wo_a+wo_b(band b, keeping 8MB ch.u L2-hot!) on `stream`
        // || ga Reduce-Scatter(band b-1) on `comm_stream` || SP FFN hc_pre_tc(band b) behind
        // ga RS(band K-1), followed by SP All-Gather!
        if (!pmark(pf_ga, [&]() -> bool {
              const auto& lay = w.layers[li];
              const size_t d = cfg.hidden;
              const size_t hd = cfg.head_dim;
              const size_t hl = split.heads(cfg);
              const size_t hl_stride = std::max<size_t>(hl, 32);
              const size_t groups = lay.groups;
              const size_t gk = hl * hd / groups;
              const size_t uw = groups * lay.wo_a[0].n;
              const size_t sub_sp_n = ch.sp_n / sp_attn_ov_k;
              const size_t n_sp_tot = ch.sp_n * split.world;
              const auto t_ga_wo0 = (prof_on && split.rank == 0) ? Clock::now() : Clock::time_point{};
              // Wave AV-1 / G17: Run wo_a[0..groups-1] ONCE at full M=n_sp_tot (consuming pre-quantized
              // NVFP4 directly from fused Sparse-Attention epilogue when ch.o_is_nvfp4 is active!),
              // then run banded wo_b overlapped with ga RS!
              {
                size_t col = 0;
                for (size_t g = 0; g < groups; ++g) {
                  if (ch.o_is_nvfp4 && ch.o_nv_rows == n_sp_tot) {
                    if (!native.linear_nvfp4_prequant(cu_stream(), lay.wo_a[g],
                                                      ch.o_nv_q4 + g * ch.o_nv_q4_grp,
                                                      ch.o_nv_sf + g * ch.o_nv_sf_grp,
                                                      ch.u + col * 2ull, uw, n_sp_tot, err))
                      return false;
                  } else {
                    if (!mm_rows(n_sp_tot, lay.wo_a[g], ch.o + g * gk * 2ull, hl_stride * hd,
                                 ch.u + col * 2ull, false, uw, err))
                      return false;
                  }
                  col += lay.wo_a[g].n;
                }
              }
              static const bool sp_wob_band_nv_on = [] {
                const char* e = std::getenv("BLACKFOLD_DSV41_SP_WOB_BAND_NV");
                return !e || e[0] != '0';
              }();
              static const bool sp_wob_full_on = [] {
                const char* e = std::getenv("BLACKFOLD_DSV41_SP_WOB_FULL");
                return !e || e[0] != '0';
              }();
              const bool use_wob_band_nv =
                  sp_wob_band_nv_on && (lay.wo_b.nvfp4_words != 0) &&
                  (lay.wo_b.nvfp4_scales != 0) && !Dsv41NativeKernels::force_exact_moe() &&
                  ((split.world * sub_sp_n) >= 512) && (((split.world * sub_sp_n) & 511u) == 0);
              if (use_wob_band_nv) {
                // Zero-overhead band-permuted NVFP4 wo_b: 1 saturated M=world*sub_sp_n GEMM per
                // band so ga RS(band 0) overlaps 100% behind wo_b(band 1) with L2-hot weights!
                const size_t band_m = split.world * sub_sp_n;
                for (size_t b = 0; b < sp_attn_ov_k; ++b) {
                  const uint64_t pa_band = ch.pa + b * band_m * d * 2ull;
                  const uint64_t ga_band = ch.ga + b * sub_sp_n * d * 2ull;
                  if (native.quantize_bf16_band_to_cached_nvfp4(cu_stream(), ch.u, uw, uw, ch.sp_n,
                                                                sub_sp_n, b, split.world)) {
                    if (!mm_rows(band_m, lay.wo_b, ch.u, uw, pa_band, false, d, err,
                                 /*reuse_x_q8=*/true)) {
                      if (b > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[b - 1], 0);
                      return false;
                    }
                  } else {
                    for (size_t r = 0; r < split.world; ++r) {
                      const size_t r0_src = r * ch.sp_n + b * sub_sp_n;
                      if (!mm_rows(sub_sp_n, lay.wo_b, ch.u + r0_src * uw * 2ull, uw,
                                   pa_band + r * sub_sp_n * d * 2ull, false, d, err)) {
                        if (b > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[b - 1], 0);
                        return false;
                      }
                    }
                  }
                  cudaEventRecord(ov_comp_ev[b], stream);
                  cudaStreamWaitEvent(comm_stream, ov_comp_ev[b], 0);
                  if (!rdma.reduce_scatter_sum_bf16(pa_band, ga_band, sub_sp_n * d,
                                                    cu_comm_stream(), err, /*overlap_mode=*/true,
                                                    eff_rs_mode)) {
                    cudaStreamWaitEvent(stream, ov_comp_ev[b], 0);
                    return false;
                  }
                  cudaEventRecord(ov_rdma_ev[b], comm_stream);
                }
              } else if (sp_wob_full_on) {
                // Single saturated M=n_sp_tot wo_b GEMM (reads wo_b weights ONCE instead of 8x!),
                // then fire banded ga RS on comm_stream with peer_stride=ch.sp_n*d so fmix overlaps!
                if (!mm_rows(n_sp_tot, lay.wo_b, ch.u, uw, ch.pa, false, d, err)) return false;
                cudaEventRecord(ov_comp_ev[0], stream);
                cudaStreamWaitEvent(comm_stream, ov_comp_ev[0], 0);
                const size_t peer_stride = ch.sp_n * d;
                for (size_t b = 0; b < sp_attn_ov_k; ++b) {
                  const size_t off_elems = b * sub_sp_n * d;
                  if (!rdma.reduce_scatter_sum_bf16(
                          ch.pa + off_elems * 2ull, ch.ga + off_elems * 2ull, sub_sp_n * d,
                          cu_comm_stream(), err, /*overlap_mode=*/true, eff_rs_mode, peer_stride)) {
                    if (b > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[b - 1], 0);
                    return false;
                  }
                  cudaEventRecord(ov_rdma_ev[b], comm_stream);
                }
              } else {
                for (size_t b = 0; b < sp_attn_ov_k; ++b) {
                  const uint64_t pa_band = ch.pa + b * split.world * sub_sp_n * d * 2ull;
                  const uint64_t ga_band = ch.ga + b * sub_sp_n * d * 2ull;
                  for (size_t r = 0; r < split.world; ++r) {
                    const size_t r0_src = r * ch.sp_n + b * sub_sp_n;
                    if (!mm_rows(sub_sp_n, lay.wo_b, ch.u + r0_src * uw * 2ull, uw,
                                 pa_band + r * sub_sp_n * d * 2ull, false, d, err)) {
                      if (b > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[b - 1], 0);
                      return false;
                    }
                  }
                  cudaEventRecord(ov_comp_ev[b], stream);
                  cudaStreamWaitEvent(comm_stream, ov_comp_ev[b], 0);
                  if (!rdma.reduce_scatter_sum_bf16(pa_band, ga_band, sub_sp_n * d,
                                                    cu_comm_stream(), err, /*overlap_mode=*/true,
                                                    eff_rs_mode)) {
                    cudaStreamWaitEvent(stream, ov_comp_ev[b], 0);
                    return false;
                  }
                  cudaEventRecord(ov_rdma_ev[b], comm_stream);
                }
              }
              if (prof_on && split.rank == 0) {
                cudaStreamSynchronize(stream);
                pf_ga_wo += std::chrono::duration<double, std::milli>(Clock::now() - t_ga_wo0).count();
              }
              const auto t_ga_fm0 = (prof_on && split.rank == 0) ? Clock::now() : Clock::time_point{};
              const bool want_ffn_dual =
                  (ch.n >= 128) && lay.experts.is_native && lay.experts.sh_w1.present() &&
                  (lay.experts.sh_w1.pf4_words != 0) && (lay.experts.sh_w1.pf4_scales != 0) &&
                  (lay.experts.sh_w3.pf4_words != 0) && (lay.experts.sh_w3.pf4_scales != 0) &&
                  (lay.experts.sh_w2.pf4_words != 0) && (lay.experts.sh_w2.pf4_scales != 0);
              static const bool shared_nvfp4_on = [] {
                const char* e = std::getenv("BLACKFOLD_DSV41_SHARED_NVFP4");
                return !e || e[0] != '0';
              }();
              const bool want_ffn_nv =
                  shared_nvfp4_on && want_ffn_dual && (ch.n >= 512) &&
                  (((ch.n & 127u) == 0) ||
                   (((ch.sp_n & 127u) == 0) && (((ch.n + 15u) & ~15u) <= ch.cap))) &&
                  (lay.experts.sh_w1.nvfp4_words != 0) && (lay.experts.sh_w1.nvfp4_scales != 0) &&
                  (lay.experts.sh_w3.nvfp4_words != 0) && (lay.experts.sh_w3.nvfp4_scales != 0) &&
                  (lay.experts.sh_w2.nvfp4_words != 0) && (lay.experts.sh_w2.nvfp4_scales != 0) &&
                  Dsv41NativeKernels::supports_bf16_experts_out(lay.experts, ch.n);
              const bool skip_x_bf16 =
                  can_sp_route && want_ffn_dual &&
                  Dsv41NativeKernels::supports_bf16_experts_out(lay.experts, ch.n);
              const bool want_defer_ag =
                  can_sp_route && rdma_overlap_enabled() && (comm_stream != nullptr);
              const bool fm_ok = prompt_hc_pre_tc_sp(
                  ch.h, ch.h_alt, true, ch.ga, lay.hc_ffn, hc_ffn_bf16[li], ch.pre_a, lay.ffn_norm,
                  ch.pre_f, err, want_ffn_dual, /*want_nvfp4=*/want_ffn_nv, nullptr, skip_x_bf16,
                  /*skip_ag=*/false, sp_attn_ov_k, want_defer_ag);
              if (fm_ok && want_defer_ag) ffn_ag_deferred = true;
              if (prof_on && split.rank == 0) {
                cudaStreamSynchronize(stream);
                pf_ga_fmix +=
                    std::chrono::duration<double, std::milli>(Clock::now() - t_ga_fm0).count();
              }
              return fm_ok;
            }))
          return false;
      } else if (ch.sp_active) {
        if (!pmark(pf_ga, [&]() {
              return rdma.reduce_scatter_sum_bf16(ch.pa, ch.ga, ch.sp_n * cfg.hidden, cu_stream(),
                                                  err, false, eff_rs_mode);
            }))
          return false;
        if (!pmark(pf_fmix, [&]() {
              const auto& lay = w.layers[li];
              const bool want_ffn_dual =
                  (ch.n >= 128) && lay.experts.is_native && lay.experts.sh_w1.present() &&
                  (lay.experts.sh_w1.pf4_words != 0) && (lay.experts.sh_w1.pf4_scales != 0) &&
                  (lay.experts.sh_w3.pf4_words != 0) && (lay.experts.sh_w3.pf4_scales != 0) &&
                  (lay.experts.sh_w2.pf4_words != 0) && (lay.experts.sh_w2.pf4_scales != 0);
              static const bool shared_nvfp4_on = [] {
                const char* e = std::getenv("BLACKFOLD_DSV41_SHARED_NVFP4");
                return !e || e[0] != '0';
              }();
              const bool want_ffn_nv =
                  shared_nvfp4_on && want_ffn_dual && (ch.n >= 512) &&
                  (((ch.n & 127u) == 0) ||
                   (((ch.sp_n & 127u) == 0) && (((ch.n + 15u) & ~15u) <= ch.cap))) &&
                  (lay.experts.sh_w1.nvfp4_words != 0) && (lay.experts.sh_w1.nvfp4_scales != 0) &&
                  (lay.experts.sh_w3.nvfp4_words != 0) && (lay.experts.sh_w3.nvfp4_scales != 0) &&
                  (lay.experts.sh_w2.nvfp4_words != 0) && (lay.experts.sh_w2.nvfp4_scales != 0) &&
                  Dsv41NativeKernels::supports_bf16_experts_out(lay.experts, ch.n);
              const bool skip_x_bf16 =
                  can_sp_route && want_ffn_dual &&
                  Dsv41NativeKernels::supports_bf16_experts_out(lay.experts, ch.n);
              return prompt_hc_pre_tc_sp(ch.h, ch.h_alt, true, ch.ga, lay.hc_ffn, hc_ffn_bf16[li],
                                         ch.pre_a, lay.ffn_norm, ch.pre_f, err, want_ffn_dual,
                                         /*want_nvfp4=*/want_ffn_nv, nullptr, skip_x_bf16,
                                         /*skip_ag=*/false, /*ov_bands=*/0, false);
            }))
          return false;
      } else if (attn_ov_k >= 2) {
        // Stream-overlapped pipeline: wo_a+wo_b(band b) on `stream` || ga RDMA(band b-1) on
        // high-priority `comm_stream` || FFN hc_pre_tc(band 0..K-2) behind ga(band K-1)!
        if (!pmark(pf_ga, [&]() -> bool {
              const auto& lay = w.layers[li];
              const size_t d = cfg.hidden;
              const size_t hd = cfg.head_dim;
              const size_t hl = split.heads(cfg);
              const size_t hl_stride = std::max<size_t>(hl, 32);
              const size_t groups = lay.groups;
              const size_t gk = hl * hd / groups;
              const size_t uw = groups * lay.wo_a[0].n;
              for (size_t b = 0; b < attn_ov_k; ++b) {
                const size_t r0 = attn_ov_r0[b];
                const size_t br = attn_ov_br[b];
                size_t col = 0;
                for (size_t g = 0; g < groups; ++g) {
                  // Reuse ch.u from offset 0 per band so [br, uw] stays hot in GB10 L2!
                  if (!mm_rows(br, lay.wo_a[g], ch.o + (r0 * hl_stride * hd + g * gk) * 2,
                               hl_stride * hd, ch.u + col * 2, false, uw, err)) {
                    if (b > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[b - 1], 0);
                    return false;
                  }
                  col += lay.wo_a[g].n;
                }
                if (!mm_rows(br, lay.wo_b, ch.u, uw, ch.pa + r0 * d * 2, false, d, err)) {
                  if (b > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[b - 1], 0);
                  return false;
                }
                cudaEventRecord(ov_comp_ev[b], stream);
                cudaStreamWaitEvent(comm_stream, ov_comp_ev[b], 0);
                if (!rdma.all_reduce_sum_bf16(ch.pa + r0 * d * 2, ch.ga + r0 * d * 2, br * d,
                                              cu_comm_stream(), err, /*overlap_mode=*/true)) {
                  cudaStreamWaitEvent(stream, ov_comp_ev[b], 0);
                  return false;
                }
                cudaEventRecord(ov_rdma_ev[b], comm_stream);
              }
              const bool want_ffn_dual =
                  (ch.n >= 128) && lay.experts.is_native && lay.experts.sh_w1.present() &&
                  (lay.experts.sh_w1.pf4_words != 0) && (lay.experts.sh_w1.pf4_scales != 0) &&
                  (lay.experts.sh_w3.pf4_words != 0) && (lay.experts.sh_w3.pf4_scales != 0) &&
                  (lay.experts.sh_w2.pf4_words != 0) && (lay.experts.sh_w2.pf4_scales != 0) &&
                  can_use_prefill_bf16_ar(ch.n * cfg.hidden) &&
                  Dsv41NativeKernels::supports_bf16_experts_out(lay.experts, ch.n);
              return prompt_hc_pre_tc_banded(ch.h, ch.h_alt, ch.ga, lay.hc_ffn, hc_ffn_bf16[li],
                                             ch.pre_a, lay.ffn_norm, ch.pre_f, attn_ov_r0,
                                             attn_ov_br, attn_ov_k, err, want_ffn_dual,
                                             want_ffn_dual);
            }))
          return false;
      } else {
        if (!pmark(pf_ga, [&]() {
              return attn_bf16
                         ? rdma.all_reduce_sum_bf16(ch.pa, ch.ga, ch.n * cfg.hidden, cu_stream(),
                                                    err)
                         : reduce_sum_f32(ch.pa, ch.ga, ch.n * cfg.hidden, err, true);
            }))
          return false;
        if (!pmark(pf_fmix, [&]() {
              const auto& lay = w.layers[li];
              if (use_rdma_sum() && ch.n >= 64) {
                const bool want_ffn_dual =
                    (ch.n >= 128) && lay.experts.is_native && lay.experts.sh_w1.present() &&
                    (lay.experts.sh_w1.pf4_words != 0) && (lay.experts.sh_w1.pf4_scales != 0) &&
                    (lay.experts.sh_w3.pf4_words != 0) && (lay.experts.sh_w3.pf4_scales != 0) &&
                    (lay.experts.sh_w2.pf4_words != 0) && (lay.experts.sh_w2.pf4_scales != 0) &&
                    can_use_prefill_bf16_ar(ch.n * cfg.hidden) &&
                    Dsv41NativeKernels::supports_bf16_experts_out(lay.experts, ch.n);
                return prompt_hc_pre_tc(ch.h, ch.h_alt, true, ch.ga, lay.hc_ffn, hc_ffn_bf16[li],
                                        ch.pre_a, lay.ffn_norm, ch.pre_f, err, attn_bf16,
                                        want_ffn_dual, want_ffn_dual);
              }
              native.invalidate_quant_cache();
              uint64_t src = 0;
              tri::Posted ps{ch.ga, posted_world(), ch.h_alt, true};
              if (!tri::hc_pre_pf(tctx(), ch.h, lay.hc_ffn[0], lay.hc_ffn[1], lay.hc_ffn[2],
                                  ch.pre_a, lay.ffn_norm, cfg.eps, cfg.hc_eps, cfg.hc_iters, ch.x,
                                  ch.pre_f, ch.post, ch.comb, ch.part, ps, ch.n, cfg.hidden, src,
                                  err))
                return false;
              std::swap(ch.h, ch.h_alt);
              return true;
            }))
          return false;
      }
      bool moe_bf16 = false;
      bool ran_moe_ov = false;
      {
        const auto& lay = w.layers[li];
        const size_t sl = cfg.top_k + 1;
        const size_t shared_id = lay.experts.count - 1;
        static const float prefill_oea_thresh = [] {
          float v = 0.48f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_OEA_THRESH")) {
            char* end = nullptr;
            float p = std::strtof(e, &end);
            if (end && end != e && std::isfinite(p)) v = p;
          }
          return v;
        }();
        static const int prefill_oea_min_k_raw = [] {
          int v = 2;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_OEA_MIN_K")) {
            char* end = nullptr;
            long p = std::strtol(e, &end, 10);
            if (end && end != e) v = static_cast<int>(p);
          }
          return v;
        }();
        static const float prefill_rel_thresh = [] {
          float v = 0.20f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_REL_THRESH")) {
            char* end = nullptr;
            float p = std::strtof(e, &end);
            if (end && end != e && std::isfinite(p)) v = p;
          }
          return v;
        }();
        static const float prefill_mid_thresh = [] {
          float v = 0.44f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_MID_OEA_THRESH")) {
            char* end = nullptr;
            float p = std::strtof(e, &end);
            if (end && end != e && std::isfinite(p)) v = p;
          }
          return v;
        }();
        static const int prefill_mid_min_k_raw = [] {
          int v = 2;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_MID_OEA_MIN_K")) {
            char* end = nullptr;
            long p = std::strtol(e, &end, 10);
            if (end && end != e) v = static_cast<int>(p);
          }
          return v;
        }();
        static const float prefill_mid_rel = [] {
          float v = 0.22f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_MID_OEA_REL")) {
            char* end = nullptr;
            float p = std::strtof(e, &end);
            if (end && end != e && std::isfinite(p)) v = p;
          }
          return v;
        }();
        static const bool prefill_oea_renorm = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_OEA_RENORM");
          return !e || e[0] != '0';
        }();
        const bool is_pf_long = (ch.total_seq_len > 65536ull);
        const int prefill_oea_min_k =
            std::clamp(is_pf_long ? std::max(prefill_oea_min_k_raw, 3) : prefill_oea_min_k_raw, 1,
                       std::max(1, cfg.top_k));
        const int prefill_mid_min_k =
            std::clamp(is_pf_long ? std::max(prefill_mid_min_k_raw, 3) : prefill_mid_min_k_raw, 1,
                       std::max(1, cfg.top_k));
        const float pf_outer_th = is_pf_long ? std::max(prefill_oea_thresh, 0.56f) : prefill_oea_thresh;
        const float pf_mid_th = is_pf_long ? std::max(prefill_mid_thresh, 0.54f) : prefill_mid_thresh;
        const float pf_outer_rel = is_pf_long ? std::min(prefill_rel_thresh, 0.14f) : prefill_rel_thresh;
        const float pf_mid_rel = is_pf_long ? std::min(prefill_mid_rel, 0.14f) : prefill_mid_rel;
        if (!pmark(pf_route, [&]() {
              const bool exact_now = Dsv41NativeKernels::force_exact_moe();
              static const bool replay_oea_on = [] {
                const char* e = std::getenv("BLACKFOLD_DSV41_REPLAY_OEA");
                return !e || e[0] != '0';
              }();
              const bool is_replay_oea = replay_oea_on && (li >= cfg.layers / 2) &&
                                         (li <= cfg.layers - 2) && (ch.n >= 64) && (ch.n < 512) &&
                                         (ch.total_seq_len >= 4096);
              const bool is_pf_mid =
                  !ch.exact_query_chunk && (ch.n >= 512) && (li >= 4) && (li <= 17);
              const float eff_oea_thresh =
                  ch.exact_query_chunk
                      ? ((ch.n >= 8192 || is_replay_oea) ? 0.62f : 0.0f)
                      : (is_pf_mid ? pf_mid_th
                                   : ((ch.n >= 512) ? pf_outer_th
                                                    : (is_replay_oea ? 0.54f : 0.0f)));
              const int eff_oea_min_k =
                  ch.exact_query_chunk
                      ? std::min(cfg.top_k, 3)
                      : (is_pf_mid
                             ? prefill_mid_min_k
                             : ((ch.n >= 512 || is_replay_oea) ? prefill_oea_min_k : cfg.top_k));
              const float eff_rel_thresh =
                  ch.exact_query_chunk
                      ? 0.0f
                      : (is_pf_mid ? pf_mid_rel
                                   : ((ch.n >= 512) ? pf_outer_rel
                                                    : (is_replay_oea ? 0.16f : 0.0f)));
              static const int prefill_oea_start = [] {
                int v = 2;
                if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_OEA_START_LAYER")) {
                  const long p = std::strtol(e, nullptr, 10);
                  if (p >= 1 && p <= 10) v = static_cast<int>(p);
                }
                return v;
              }();
              const int eff_start_li = (ch.n >= 8192 && !ch.exact_query_chunk) ? prefill_oea_start : 2;
              const bool do_oea = !exact_now && !has_mm_mask && lay.experts.is_native &&
                                  li >= eff_start_li && li <= cfg.layers - 2 &&
                                  (ch.n >= 512 || is_replay_oea) &&
                                  ((eff_oea_thresh > 0.0f && eff_oea_thresh < 1.0f) ||
                                   (eff_rel_thresh > 0.0f && eff_rel_thresh < 1.0f)) &&
                                  eff_oea_min_k < cfg.top_k;
              if (!has_mm_mask && ch.n <= tri::kDecodeRowsDefault) {
                size_t kc = 0;
                if (!tri::rowmm_gate(tctx(), ch.x, cfg.hidden, lay.gate_w, ch.gl, ch.n, cfg.hidden,
                                     cfg.experts, kc, err))
                  return false;
                if (!tri::route(tctx(), ch.gl, kc, lay.gate_b, cfg.top_k, cfg.routed_scaling,
                                shared_id, ch.pick, ch.wts, ch.n, cfg.experts, sl, err))
                  return false;
                if (do_oea) {
                  if (launch_oea_prune_pick(ch.pick, ch.wts, ch.n, sl,
                                            static_cast<size_t>(cfg.top_k), eff_oea_min_k,
                                            eff_oea_thresh, prefill_oea_renorm,
                                            cu_stream()) != 0) {
                    err = "launch_oea_prune_pick(prefill) failed";
                    return false;
                  }
                }
              } else if (can_sp_route) {
                uint64_t gw_bf16 = gate_w_bf16[li];
                if (!gw_bf16) {
                  launch_f16_to_bf16(lay.gate_w, ch.ws_w, cfg.experts * cfg.hidden, cu_stream());
                  gw_bf16 = ch.ws_w;
                }
                const uint64_t x_sh = ch.x + ch.sp_r0 * cfg.hidden * 2ull;
                const uint64_t pick_sh = ch.pick + ch.sp_r0 * sl * 4ull;
                const uint64_t wts_sh = ch.wts + ch.sp_r0 * sl * 4ull;
                if (ch.sp_rows > 0) {
                  if (!blas_bf16_xwT_f32(x_sh, gw_bf16, ch.logits, ch.sp_n, cfg.hidden,
                                         cfg.experts, cfg.experts, err)) {
                    if (ffn_ag_deferred) cudaStreamWaitEvent(stream, ov_rdma_ev[0], 0);
                    return false;
                  }
                  if (cfg.experts <= 512 && cfg.top_k <= 16) {
                    if (launch_dsv41_route_topk_oea(
                            ch.logits, lay.gate_b, pick_sh, wts_sh, ch.sp_rows,
                            static_cast<size_t>(cfg.experts), static_cast<size_t>(cfg.top_k), sl,
                            static_cast<int32_t>(shared_id), cfg.routed_scaling,
                            do_oea ? eff_oea_min_k : cfg.top_k,
                            do_oea ? eff_oea_thresh : 0.0f, prefill_oea_renorm,
                            cu_stream(), 0ull, 0ull,
                            do_oea ? eff_rel_thresh : 0.0f) != 0) {
                      if (ffn_ag_deferred) cudaStreamWaitEvent(stream, ov_rdma_ev[0], 0);
                      err = "launch_dsv41_route_topk_oea(SP) failed";
                      return false;
                    }
                  } else {
                    if (!tri::route(tctx(), ch.logits, 0, lay.gate_b, cfg.top_k, cfg.routed_scaling,
                                    shared_id, pick_sh, wts_sh, ch.sp_rows, cfg.experts, sl, err)) {
                      if (ffn_ag_deferred) cudaStreamWaitEvent(stream, ov_rdma_ev[0], 0);
                      return false;
                    }
                    if (do_oea) {
                      if (launch_oea_prune_pick(pick_sh, wts_sh, ch.sp_rows, sl,
                                                static_cast<size_t>(cfg.top_k), eff_oea_min_k,
                                                eff_oea_thresh, prefill_oea_renorm,
                                                cu_stream()) != 0) {
                        if (ffn_ag_deferred) cudaStreamWaitEvent(stream, ov_rdma_ev[0], 0);
                        err = "launch_oea_prune_pick(SP) failed";
                        return false;
                      }
                    }
                  }
                }
                if (ffn_ag_deferred) {
                  cudaStreamWaitEvent(stream, ov_rdma_ev[0], 0);
                  ffn_ag_deferred = false;
                }
                static const bool pack_route_ag_on = [] {
                  const char* e = std::getenv("BLACKFOLD_DSV41_PACK_ROUTE_AG");
                  return !e || e[0] != '0';
                }();
                if (pack_route_ag_on && cfg.experts <= 32000 &&
                    !Dsv41NativeKernels::force_exact_moe()) {
                  if (launch_pack_route_u32(pick_sh, wts_sh, pick_sh, ch.sp_n * sl, cu_stream()) !=
                      0) {
                    err = "launch_pack_route_u32 failed";
                    return false;
                  }
                  if (!rdma.all_gather_f32(pick_sh, ch.pick, ch.sp_n * sl, cu_stream(), err))
                    return false;
                  if (launch_unpack_route_u32(ch.pick, ch.pick, ch.wts, ch.sp_n * sl * split.world,
                                              cu_stream()) != 0) {
                    err = "launch_unpack_route_u32 failed";
                    return false;
                  }
                } else {
                  if (!rdma.all_gather_f32(ch.pick + ch.sp_r0 * sl * 4ull, ch.pick, ch.sp_n * sl,
                                           cu_stream(), err))
                    return false;
                  if (!rdma.all_gather_f32(ch.wts + ch.sp_r0 * sl * 4ull, ch.wts, ch.sp_n * sl,
                                           cu_stream(), err))
                    return false;
                }
              } else {
                uint64_t gw_bf16 = gate_w_bf16[li];
                if (!gw_bf16) {
                  launch_f16_to_bf16(lay.gate_w, ch.ws_w, cfg.experts * cfg.hidden, cu_stream());
                  gw_bf16 = ch.ws_w;
                }
                if (!blas_bf16_xwT_f32(ch.x, gw_bf16, ch.logits, ch.n, cfg.hidden, cfg.experts,
                                       cfg.experts, err))
                  return false;
                if (cfg.experts <= 512 && cfg.top_k <= 16) {
                  const uint64_t bvl =
                      (has_mm_mask && li < static_cast<int>(gate_b_vl.size())) ? gate_b_vl[li] : 0ull;
                  const uint64_t imask =
                      has_mm_mask ? reinterpret_cast<uint64_t>(mm_mask_dev) : 0ull;
                  if (launch_dsv41_route_topk_oea(
                          ch.logits, lay.gate_b, ch.pick, ch.wts, ch.n,
                          static_cast<size_t>(cfg.experts), static_cast<size_t>(cfg.top_k), sl,
                          static_cast<int32_t>(shared_id), cfg.routed_scaling,
                          do_oea ? eff_oea_min_k : cfg.top_k,
                          do_oea ? eff_oea_thresh : 0.0f, prefill_oea_renorm,
                          cu_stream(), bvl, imask,
                          do_oea ? eff_rel_thresh : 0.0f) != 0) {
                    err = "launch_dsv41_route_topk_oea(prefill) failed";
                    return false;
                  }
                } else {
                  if (!tri::route(tctx(), ch.logits, 0, lay.gate_b, cfg.top_k, cfg.routed_scaling,
                                  shared_id, ch.pick, ch.wts, ch.n, cfg.experts, sl, err))
                    return false;
                  if (do_oea) {
                    if (launch_oea_prune_pick(ch.pick, ch.wts, ch.n, sl,
                                              static_cast<size_t>(cfg.top_k), eff_oea_min_k,
                                              eff_oea_thresh, prefill_oea_renorm,
                                              cu_stream()) != 0) {
                      err = "launch_oea_prune_pick(prefill) failed";
                      return false;
                    }
                  }
                }
              }
              return true;
            }))
          return false;
        moe_bf16 = ch.sp_active ||
                   ((ch.n >= 128) && can_use_prefill_bf16_ar(ch.n * cfg.hidden) &&
                    Dsv41NativeKernels::supports_bf16_experts_out(lay.experts, ch.n));
        size_t moe_ov_r0[ChunkBufs::kMaxOvBands]{};
        size_t moe_ov_br[ChunkBufs::kMaxOvBands]{};
        size_t moe_ov_k = 0;
        if (!ch.sp_active && rdma_overlap_enabled() && comm_stream != nullptr && moe_bf16 &&
            lay.experts.is_native && rdma_overlap_moe_bands() >= 2) {
          moe_ov_k = compute_ov_bands(ch.n, rdma_overlap_moe_bands(), 256, moe_ov_r0, moe_ov_br);
          for (size_t b = 0; b < moe_ov_k; ++b) {
            if (!Dsv41NativeKernels::supports_bf16_experts_out(lay.experts, moe_ov_br[b])) {
              moe_ov_k = 0;
              break;
            }
          }
        }
        if (moe_ov_k >= 2) {
          // Stream-overlapped MoE: experts(band b) on `stream` || gm RDMA(band b-1) on
          // `comm_stream`, with tail gm(band M-1) overlapped behind next layer's amix!
          if (!pmark(pf_exp, [&]() -> bool {
                const size_t d = cfg.hidden;
                for (size_t b = 0; b < moe_ov_k; ++b) {
                  const size_t r0 = moe_ov_r0[b];
                  const size_t br = moe_ov_br[b];
                  if (!native.experts(cu_stream(), lay.experts, ch.x + r0 * d * 2, d,
                                      ch.pick + r0 * sl * 4, ch.wts + r0 * sl * 4,
                                      ch.pm + r0 * d * 2, native_moe_scratch, br, sl,
                                      cfg.swiglu_limit, err, ch.ws_w, /*out_bf16=*/true)) {
                    if (b > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[b - 1], 0);
                    native.invalidate_quant_cache();
                    return false;
                  }
                  cudaEventRecord(ov_comp_ev[b], stream);
                  cudaStreamWaitEvent(comm_stream, ov_comp_ev[b], 0);
                  if (!rdma.all_reduce_sum_bf16(ch.pm + r0 * d * 2, ch.gm + r0 * d * 2, br * d,
                                                cu_comm_stream(), err, /*overlap_mode=*/true)) {
                    cudaStreamWaitEvent(stream, ov_comp_ev[b], 0);
                    native.invalidate_quant_cache();
                    return false;
                  }
                  cudaEventRecord(ov_rdma_ev[b], comm_stream);
                }
                native.invalidate_quant_cache();
                return true;
              }))
            return false;
          ch.gm_ov_pending = true;
          ch.gm_ov_bands = moe_ov_k;
          for (size_t b = 0; b < moe_ov_k; ++b) {
            ch.gm_ov_r0[b] = moe_ov_r0[b];
            ch.gm_ov_br[b] = moe_ov_br[b];
          }
          ran_moe_ov = true;
        } else {
          if (!pmark(pf_exp, [&]() {
                if (lay.experts.is_native) {
                  const bool pad16_ok = (((ch.n + 15u) & ~15u) <= ch.cap);
                  return native.experts(cu_stream(), lay.experts, ch.x, cfg.hidden, ch.pick,
                                        ch.wts, ch.pm, native_moe_scratch, ch.n, sl,
                                        cfg.swiglu_limit, err, ch.ws_w, moe_bf16, pad16_ok);
                }
                if (ch.n < kExactRows) {
                  return exl3.experts_decode(cu_stream(), lay.experts, ch.xsd, ch.x, cfg.hidden,
                                             ch.pick, ch.wts, ch.pm, ch.n, cfg.swiglu_limit, err);
                }
                return exl3.experts_prompt(cu_stream(), lay.experts, ch.xs, ch.x, cfg.hidden,
                                           ch.pick, ch.wts, ch.pm, ch.n, cfg.swiglu_limit, err);
              }))
            return false;
        }
      }
      if (ch.sp_active) {
        bool next_is_tap = false;
        if (absorb_dpool && opts.use_dspark && w.dspark.present()) {
          for (size_t j = 0; j < cfg.dspark_taps.size(); ++j) {
            if (cfg.dspark_taps[j] == li + 1) next_is_tap = true;
          }
        }
        const size_t sp_gm_want = rdma_overlap_sp_gm_bands();
        const size_t sp_gm_ov_k =
            (rdma_overlap_enabled() && rdma_overlap_gm_post_enabled() && comm_stream != nullptr &&
             w.is_native && fused_hc_enabled() && use_rdma_sum() && !capture_hiddens &&
             (li + 1 < cfg.layers) && (li + 1 != cfg.layers / 2) &&
             !w.layers[li + 1].engram_wkv.present() && !next_is_tap && (sp_gm_want >= 2) &&
             (ch.n == ch.sp_n * split.world) && (ch.sp_n % sp_gm_want == 0) &&
             ((ch.sp_n / sp_gm_want) >= 256) && (((ch.sp_n / sp_gm_want) & 127u) == 0) &&
             ((((ch.sp_n / sp_gm_want) * cfg.hidden) & 31u) == 0))
                ? sp_gm_want
                : 0;
        if (sp_gm_ov_k >= 2) {
          if (!pmark(pf_gm, [&]() -> bool {
                const size_t d = cfg.hidden;
                const size_t sub_sp_n = ch.sp_n / sp_gm_ov_k;
                const size_t peer_stride = ch.sp_n * d;
                cudaEventRecord(ov_comp_ev[0], stream);
                cudaStreamWaitEvent(comm_stream, ov_comp_ev[0], 0);
                for (size_t b = 0; b < sp_gm_ov_k; ++b) {
                  const size_t off_elems = b * sub_sp_n * d;
                  if (!rdma.reduce_scatter_sum_bf16(
                          ch.pm + off_elems * 2ull, ch.gm + off_elems * 2ull, sub_sp_n * d,
                          cu_comm_stream(), err, /*overlap_mode=*/true, eff_rs_mode, peer_stride)) {
                    if (b > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[b - 1], 0);
                    return false;
                  }
                  cudaEventRecord(ov_rdma_ev[b], comm_stream);
                }
                ch.gm_ov_pending = true;
                ch.gm_ov_bands = sp_gm_ov_k;
                return true;
              }))
            return false;
        } else {
          if (!pmark(pf_gm, [&]() {
                return rdma.reduce_scatter_sum_bf16(ch.pm, ch.gm, ch.sp_n * cfg.hidden, cu_stream(),
                                                    err, false, eff_rs_mode);
              }))
            return false;
        }
      } else if (!ran_moe_ov) {
        size_t gm_r0[ChunkBufs::kMaxOvBands]{};
        size_t gm_br[ChunkBufs::kMaxOvBands]{};
        const size_t gm_post_k =
            (rdma_overlap_enabled() && rdma_overlap_gm_post_enabled() && comm_stream != nullptr &&
             moe_bf16 && w.is_native && fused_hc_enabled() && use_rdma_sum() && ch.n > 128 &&
             !capture_hiddens && (li + 1 < cfg.layers) &&
             !w.layers[li + 1].engram_wkv.present())
                ? compute_ov_bands(ch.n, rdma_overlap_gm_bands(), 256, gm_r0, gm_br)
                : 0;
        if (gm_post_k >= 2) {
          if (!pmark(pf_gm, [&]() -> bool {
                const size_t d = cfg.hidden;
                cudaEventRecord(ov_comp_ev[0], stream);
                cudaStreamWaitEvent(comm_stream, ov_comp_ev[0], 0);
                for (size_t b = 0; b < gm_post_k; ++b) {
                  const size_t r0 = gm_r0[b];
                  const size_t br = gm_br[b];
                  if (!rdma.all_reduce_sum_bf16(ch.pm + r0 * d * 2, ch.gm + r0 * d * 2, br * d,
                                                cu_comm_stream(), err, /*overlap_mode=*/true)) {
                    if (b > 0) cudaStreamWaitEvent(stream, ov_rdma_ev[b - 1], 0);
                    return false;
                  }
                  cudaEventRecord(ov_rdma_ev[b], comm_stream);
                }
                ch.gm_ov_pending = true;
                ch.gm_ov_bands = gm_post_k;
                for (size_t b = 0; b < gm_post_k; ++b) {
                  ch.gm_ov_r0[b] = gm_r0[b];
                  ch.gm_ov_br[b] = gm_br[b];
                }
                return true;
              }))
            return false;
        } else {
          if (!pmark(pf_gm, [&]() {
                return moe_bf16
                           ? rdma.all_reduce_sum_bf16(ch.pm, ch.gm, ch.n * cfg.hidden, cu_stream(),
                                                      err)
                           : reduce_sum_f32(ch.pm, ch.gm, ch.n * cfg.hidden, err, true);
              }))
            return false;
        }
      }
      std::swap(ch.pre, ch.pre_f);
      if (capture_hiddens) {
        ch.pending = true;
        ch.pending_bf16 = moe_bf16;
        if (!flush_pending_hc_post(err)) return false;
        const uint64_t lh = ch.h + (ch.n - 1) * cfg.hc * cfg.hidden * 2;
        const uint64_t lp = ch.pre + (ch.n - 1) * cfg.hc * 4;
        if (!tri::collapse(tctx(), lh, lp, hid_tmp_bf16, 1, cfg.hidden, err)) return false;
        launch_bf16_to_f32(hid_tmp_bf16, hid_layers_f32 + static_cast<size_t>(li) * cfg.hidden * 4,
                           cfg.hidden, cu_stream());
      } else {
        ch.pending = true;
        ch.pending_bf16 = moe_bf16;
      }
    }

    // Final head on last row
    if (!flush_pending_hc_post(err)) return false;
    if (skip_final_head) {
      if (ch.sp_active && !sp_exit_to_replicated(0, ch.n, err)) return false;
      reached_head = true;
      return true;
    }
    uint64_t last_h = ch.h + (ch.n - 1) * cfg.hc * cfg.hidden * 2;
    uint64_t last_pre = ch.pre + (ch.n - 1) * cfg.hc * 4;
    if (ch.sp_active) {
      if (!sp_exit_to_replicated(ch.n - 1, 1, err)) return false;
      last_h = ch.h;
      last_pre = ch.pre;
    }
    if (!tri::collapse_norm(tctx(), last_h, last_pre, w.norm, ch.head_x, cfg.eps, 1, cfg.hidden,
                            err))
      return false;
    if (capture_hiddens) {
      launch_bf16_to_f32(ch.head_x, hid_final_f32, cfg.hidden, cu_stream());
      reached_head = true;
      return true;
    }
    if (!mm_rows(1, w.head, ch.head_x, cfg.hidden, ch.head_l, true, w.head.n, err)) return false;
    if (!gather_f32(ch.head_l, ch.head_g, w.head.n, err)) return false;

    if (absorb_dpool && opts.use_dspark && w.dspark.present()) {
      const auto t_dr0 = Clock::now();
      const size_t dw = cfg.hidden;
      const size_t keep = std::min(ch.n, dpool.ring);
      const size_t skip = ch.n - keep;
      for (size_t j = 0; j < cfg.dspark_taps.size(); ++j) {
        launch_copy_rows(ch.taps + (j * ch.cap + skip) * dw * 2, dw * 2, dr.at + j * dw * 2,
                         dr.taps_w * 2, dw * 2, keep, cu_stream());
      }
      if (!drafter_absorb_slot(slot_id, dr.at, keep, ch.start + skip, err)) return false;
      dpool_owner_slot = slot_id;
      if (prof_on && split.rank == 0) {
        cudaStreamSynchronize(stream);
        pf_tail += std::chrono::duration<double, std::milli>(Clock::now() - t_dr0).count();
      }
    }
    if (prof_on && split.rank == 0) {
      cudaStreamSynchronize(stream);
      double tot = std::chrono::duration<double, std::milli>(Clock::now() - t_chunk0).count();
      const auto ms = Dsv41NativeKernels::get_moe_subprof();
      std::fprintf(stderr,
                   "DSV41_PREFILL_CHUNK(full start=%zu n=%zu L=%d): total=%.1fms (%.0f tok/s) | "
                   "engram=%.1f amix=%.1f attn=%.1f(in=%.1f idx=%.1f sa=%.1f out=%.1f) "
                   "ga=%.1f(wo=%.1f fmix=%.1f) fmix=%.1f route=%.1f experts=%.1f gm=%.1f tail=%.1f\n",
                   start, n, ran_layers, tot, n * 1000.0 / std::max(tot, 0.001),
                   pf_eng, pf_amix, pf_attn, attn_prof.in_ms, attn_prof.idx_ms, attn_prof.sa_ms,
                   attn_prof.out_ms, pf_ga, pf_ga_wo, pf_ga_fmix, pf_fmix, pf_route, pf_exp, pf_gm,
                   pf_tail);
      if (ms.calls > 0) {
        std::fprintf(stderr,
                     "DSV41_MOE_SUBPROF(full calls=%zu): shared=%.1f group=%.1f quant=%.1f "
                     "w13=%.1f w2=%.1f\n",
                     ms.calls, ms.shared_ms, ms.group_ms, ms.quant_x_ms, ms.w13_swiglu_ms,
                     ms.w2_direct_ms);
      }
    }
    reached_head = true;
    return true;
  }

  bool fill_prompt(const int32_t* seq, size_t seq_len, const FillPlan& plan, std::string& err,
                   const TickCallback& on_tick = nullptr, bool* cancelled_out = nullptr,
                   const std::vector<Dsv41ImageSpan>* mm_spans = nullptr) {
    drain_persistent_engram();
    if (seq_len == 0 || seq_len > opts.pool_cap) {
      err = "prompt length out of bounds";
      return false;
    }
    if (plan.mode == ExactHeadState::kModeLiveHit) {
      if (!exact_head.live_clean || exact_head.len != seq_len) {
        err = "dsv41 exact live terminal-logit cache mismatch in fill_prompt";
        clear_prefix_caches();
        return false;
      }
      if (opts.use_dspark && w.dspark.present()) {
        if (exact_head.dpool_valid) {
          if (!slots.empty()) {
            slots[0].dpool.set_valid_prefix(seq_len, static_cast<size_t>(cfg.window));
            dpool.absorbed = slots[0].dpool.valid ? slots[0].dpool.absorbed : 0;
          } else {
            dpool.absorbed = seq_len;
          }
          dpool_owner_slot = 0;
        } else {
          invalidate_slot_dpool(0);
        }
      }
      dirty_pos = std::max(dirty_pos, seq_len);
      if (!slots.empty()) slots[0].dirty_pos = std::max(slots[0].dirty_pos, seq_len);
      if (split.rank == 0) {
        if (cudaMemcpyAsync(reinterpret_cast<void*>(ch.head_g),
                            reinterpret_cast<const void*>(exact_head_g),
                            static_cast<size_t>(cfg.vocab) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
          err = "cudaMemcpyAsync(exact_head_g -> ch.head_g) failed";
          clear_prefix_caches();
          return false;
        }
      }
      return true;
    }
    if (plan.mode == ExactHeadState::kModeCkptHit) {
      if (!exact_head.ckpt_valid || exact_head.len != seq_len) {
        err = "dsv41 exact ckpt terminal-logit cache mismatch in fill_prompt";
        clear_prefix_caches();
        return false;
      }
      if (!restore_slot0_payload(exact_head_ckpt, err)) {
        clear_prefix_caches();
        return false;
      }
      if (!clear_state_tail(seq_len, err)) {
        clear_prefix_caches();
        return false;
      }
      prefix_cache.prepare_write_from(seq_len, 0);
      exact_head.on_ckpt_restored();
      if (opts.use_dspark && w.dspark.present() && (slots.empty() || slots[0].dpool.valid)) {
        dpool_owner_slot = 0;
      }
      if (split.rank == 0) {
        if (cudaMemcpyAsync(reinterpret_cast<void*>(ch.head_g),
                            reinterpret_cast<const void*>(exact_head_g),
                            static_cast<size_t>(cfg.vocab) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
          err = "cudaMemcpyAsync(exact_head_g -> ch.head_g ckpt) failed";
          clear_prefix_caches();
          return false;
        }
      }
      return true;
    }

    exact_head.invalidate();
    // fill_prompt is exclusive single-request slot-0 mode; clear any stale follower slot flags
    // (release_slot() only runs on rank 0) so cache clear/tail bounds stay rank-identical.
    for (size_t s = 1; s < slots.size(); ++s) {
      slots[s].active = false;
      slots[s].prefilling = false;
    }
    const size_t start_off = plan.resume_pos;
    if (plan.mode == 2u) {
      if (!restore_prefix_checkpoint(plan.ckpt_slot, err)) {
        clear_prefix_caches();
        return false;
      }
      if (!clear_state_tail(start_off, err)) {
        clear_prefix_caches();
        return false;
      }
      prefix_cache.prepare_write_from(start_off, 0);
    } else if (plan.mode == 1u && start_off > 0) {
      if (!clear_state_tail(start_off, err)) {
        clear_prefix_caches();
        return false;
      }
      prefix_cache.prepare_write_from(start_off, 0);
      if (opts.use_dspark && w.dspark.present() && !slots.empty()) {
        slots[0].dpool.set_valid_prefix(start_off, static_cast<size_t>(cfg.window));
        dpool.absorbed = slots[0].dpool.valid ? slots[0].dpool.absorbed : 0;
      }
    } else {
      if (!clear_state_caches(false, err)) {
        clear_prefix_caches();
        return false;
      }
      prefix_cache.prepare_write_from(0, 0);
    }
    dirty_pos = seq_len;
    if (!slots.empty()) slots[0].dirty_pos = seq_len;

    // Ensure rings[layers/2 .. layers-1] hold the full sliding window ending at `split_pos`
    // (when splitting for a pre-tail checkpoint) so any future prompt > `split_pos` is exact.
    const size_t replay_anchor =
        (plan.split_pos > 0 && plan.split_pos < seq_len) ? size_t(plan.split_pos) : seq_len;
    const size_t replay =
        (replay_anchor > size_t(cfg.window)) ? (replay_anchor - cfg.window) : 0;

    PrefillEngramPlan pf_eng{};
    struct EngramGuard {
      Impl* self;
      PrefillEngramPlan& plan;
      ~EngramGuard() {
        if (plan.in_flight) {
          std::string ign;
          self->wait_engram_job(ign);
          plan.in_flight = false;
        }
      }
    } eng_guard{this, pf_eng};

    const size_t eff_chunk_rows = ch.cap;
    auto next_chunk_len = [&](size_t s) -> size_t {
      if (s >= seq_len) return 0;
      size_t lim = seq_len;
      if (plan.split_pos > s && plan.split_pos < seq_len) lim = plan.split_pos;
      return std::min(eff_chunk_rows, lim - s);
    };

    if (!cfg.engram_layers.empty() && start_off < seq_len) {
      const size_t n0 = next_chunk_len(start_off);
      if (n0 > 0) {
        if (eng_upload_armed[0]) {
          cudaEventSynchronize(eng_upload_ev[0]);
          eng_upload_armed[0] = false;
        }
        kick_engram_job(cfg.engram_layers[0], 0, seq, seq_len, start_off, n0);
        pf_eng.in_flight = true;
        pf_eng.in_flight_seq_slot = 0;
        pf_eng.in_flight_layer = cfg.engram_layers[0];
        pf_eng.in_flight_buf_slot = 0;
        pf_eng.in_flight_start = start_off;
        pf_eng.in_flight_n = n0;
      }
    }

    auto last_tick = std::chrono::steady_clock::now();
    const size_t p_align = prefix_align();
    for (size_t start = start_off; start < seq_len; ) {
      const size_t n = next_chunk_len(start);
      const bool last_chunk = (start + n == seq_len);
      const bool hit_split = (plan.split_pos > start_off && start + n == plan.split_pos);
      const bool rings_ready =
          (start > 0) &&
          (start == start_off || replay == 0 || start >= replay + static_cast<size_t>(cfg.window));
      const bool has_mm = (mm_spans != nullptr && !mm_spans->empty());
      const bool use_fast_tail =
          !has_mm && rings_ready && (n <= kRingExtra) && (n <= kRoundMaxRows) &&
          ((start % p_align) == 0);
      if (use_fast_tail) {
        if (pf_eng.in_flight) {
          if (!wait_engram_job(err)) {
            clear_prefix_caches();
            return false;
          }
          pf_eng.in_flight = false;
        }
        int64_t rids[kRoundMaxRows]{};
        int64_t rpos[kRoundMaxRows]{};
        for (size_t j = 0; j < n; ++j) {
          rids[j] = seq[start + j];
          rpos[j] = static_cast<int64_t>(start + j);
        }
        if (!verify_round(seq, seq_len, rids, rpos, n, err, 0, 0, true, true,
                          /*greedy_argmax=*/false, /*decode_mode=*/0u)) {
          clear_prefix_caches();
          return false;
        }
        if (last_chunk) {
          if (cudaMemcpyAsync(reinterpret_cast<void*>(ch.head_g),
                              reinterpret_cast<const void*>(rd.logits +
                                                            (n - 1) * static_cast<size_t>(cfg.vocab) *
                                                                sizeof(float)),
                              static_cast<size_t>(cfg.vocab) * sizeof(float),
                              cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            err = "cudaMemcpyAsync(fast tail head_g) failed";
            clear_prefix_caches();
            return false;
          }
        }
      } else {
        pf_eng.next_seq_slot = 0;
        pf_eng.next_start = start + n;
        pf_eng.next_n = next_chunk_len(start + n);
        bool reached = false;
        if (!prompt_fill_chunk(seq, seq_len, start, n, replay, reached, err, false, &pf_eng, 0,
                               true, false, mm_spans)) {
          clear_prefix_caches();
          return false;
        }
      }
      start += n;
      if (hit_split) {
        if (!save_prefix_checkpoint(plan.split_slot, start, err)) {
          clear_prefix_caches();
          return false;
        }
      }
      if (!last_chunk) {
        bool cancelled = false;
        if (on_tick && split.rank == 0) {
          const auto now = std::chrono::steady_clock::now();
          if (now - last_tick >= std::chrono::seconds(2)) {
            if (!on_tick()) cancelled = true;
            last_tick = now;
          }
        }
        if (split.world > 1) {
          uint32_t flag = cancelled ? 1u : 0u;
          if (use_mesh()) {
            if (!mesh_link.broadcast(&flag, sizeof(flag), err)) {
              clear_prefix_caches();
              return false;
            }
            cancelled = (flag != 0u);
          } else if (split.rank == 0) {
            if (!link.send_all(&flag, sizeof(flag), err)) {
              clear_prefix_caches();
              return false;
            }
          } else {
            if (!link.recv_all(&flag, sizeof(flag), err)) {
              clear_prefix_caches();
              return false;
            }
            cancelled = (flag != 0u);
          }
        }
        if (cancelled) {
          clear_prefix_caches();
          if (cancelled_out != nullptr) *cancelled_out = true;
          return true;
        }
      }
    }
    if (plan.end_pos == seq_len && plan.end_pos > 0) {
      if (!save_prefix_checkpoint(plan.end_slot, plan.end_pos, err)) {
        clear_prefix_caches();
        return false;
      }
    }
    if (opts.prefix_cache && (mm_spans == nullptr || mm_spans->empty())) {
      if (split.rank == 0) {
        if (cudaMemcpyAsync(reinterpret_cast<void*>(exact_head_g),
                            reinterpret_cast<const void*>(ch.head_g),
                            static_cast<size_t>(cfg.vocab) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
          err = "cudaMemcpyAsync(ch.head_g -> exact_head_g in fill_prompt) failed";
          clear_prefix_caches();
          return false;
        }
      }
      const bool dp_ok = opts.use_dspark && w.dspark.present() &&
                         (slots.empty() ? (dpool.absorbed >= seq_len) : slots[0].dpool.valid);
      exact_head.record_prefill_complete(seq, seq_len, split.rank == 0, dp_ok);
    }
    return true;
  }

  // ==================== DECODE ROUND PATH (CUDA GRAPH CAPTURED) ====================

  static std::pair<uint64_t, uint64_t> linear_range(const Dsv41Linear& l) {
    if (!l.present()) return {0, 0};
    if (l.is_native()) {
      if (l.fp4_words != 0) {
        return {l.fp4_words, static_cast<uint64_t>(l.k) * l.n / 2ull};
      }
      return {l.words, static_cast<uint64_t>(l.k) * l.n * (l.fmt == 2 ? 2ull : 1ull)};
    }
    return {l.words, static_cast<uint64_t>(l.k) * l.n * l.k2 / 16};
  }

  void round_prefetch(const std::pair<uint64_t, uint64_t>* ranges, size_t n_ranges,
                      uint64_t budget, size_t R) {
    static const bool prefetch_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_PREFETCH");
      return !e || e[0] != '0';
    }();
    if (!prefetch_on || !rd.pf_stream || R > prefetch_max_r()) return;
    L2PrefetchArgs a{};
    uint64_t left = budget;
    for (size_t i = 0; i < n_ranges && a.n < 16 && left > 0; ++i) {
      if (ranges[i].second == 0) continue;
      const uint64_t take = std::min(ranges[i].second, left);
      a.ptr[a.n] = ranges[i].first;
      a.bytes[a.n] = take;
      ++a.n;
      left -= take;
    }
    if (a.n == 0) return;
    cudaEventRecord(rd.pf_fork_ev, stream);
    cudaStreamWaitEvent(rd.pf_stream, rd.pf_fork_ev, 0);
    launch_l2_prefetch(a, reinterpret_cast<Stream>(rd.pf_stream));
    cudaEventRecord(rd.pf_join_ev, rd.pf_stream);
    rd.pf_out = true;
  }

  bool round_join_prefetch(std::string& err) {
    if (!rd.pf_out) return true;
    if (cudaStreamWaitEvent(stream, rd.pf_join_ev, 0) != cudaSuccess) {
      err = "cudaStreamWaitEvent(pf_join_ev) failed";
      return false;
    }
    rd.pf_out = false;
    return true;
  }

  bool round_join_side(std::string& err) {
    if (!rd.side_out) return true;
    if (cudaStreamWaitEvent(stream, rd.join_ev, 0) != cudaSuccess) {
      err = "cudaStreamWaitEvent(join_ev) failed";
      return false;
    }
    rd.side_out = false;
    return true;
  }

  bool round_mix(uint64_t& h, uint64_t& spare, uint64_t& pending, const uint64_t params[3],
                 uint64_t pre_in, uint64_t norm, uint64_t pre_out, size_t R, std::string& err) {
    if (!round_join_side(err)) return false;
    tri::Sink sk{};
    sk.s = reinterpret_cast<Stream>(rd.side_stream ? rd.side_stream : stream);
    sk.fork_event = rd.fork_ev;
    sk.active = true;
    tri::Posted ps{};
    if (pending != 0) {
      ps.gathered = pending;
      ps.world = posted_world();
      ps.h_out = spare;
      ps.active = true;
    }
    uint64_t out_h = 0;
    if (!tri::hc_pre2(tctx(), h, params[0], params[1], params[2], pre_in, norm, cfg.eps, cfg.hc_eps,
                      cfg.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, ps, sk, R, cfg.hidden,
                      out_h, err))
      return false;
    if (rd.side_stream) {
      cudaEventRecord(rd.join_ev, rd.side_stream);
      rd.side_out = true;
    }
    if (pending != 0) {
      pending = 0;
      spare = h;
      h = out_h;
    }
    return true;
  }

  bool round_attention(int li, PromptShared& sh, std::string& err,
                       AttnProfAccum* attn_prof = nullptr) {
    using Clock = std::chrono::steady_clock;
    auto amark = [&](double& acc, auto&& fn) -> bool {
      if (!attn_prof) return fn();
      cudaStreamSynchronize(stream);
      auto t0 = Clock::now();
      bool ok = fn();
      cudaStreamSynchronize(stream);
      acc += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return ok;
    };
    const auto& lay = w.layers[li];
    const size_t R = rd.r, hd = cfg.head_dim, rd_dim = cfg.rope_dim, hl = split.heads(cfg);
    const size_t hl_stride = std::max<size_t>(hl, 32);
    const size_t ratio = lay.ratio;
    const RopePair rope = (ratio != 0) ? comp_rope : plain_rope;
    const uint64_t ring = rings[li];
    const size_t ring_rows = cfg.window + kRingExtra;
    const uint64_t pos = rd.pos;
    const tri::Ctx t = tctx(kRoundMaxRows);

    // 1. attn_in group
    if (!amark(attn_prof ? attn_prof->in_ms : dummy_prof_, [&]() -> bool {
      Dsv41Linear ls[4];
      uint64_t outs[4];
      size_t lds[4];
      Exl3DType dts[4];
      size_t ng = 0;
      ls[ng] = lay.wq_a; outs[ng] = rd.qa; lds[ng] = lay.wq_a.n; dts[ng] = Exl3DType::BF16; ++ng;
      ls[ng] = lay.wkv;  outs[ng] = rd.ykv; lds[ng] = hd;        dts[ng] = Exl3DType::BF16; ++ng;
      if (ratio != 0 && lay.comp_wkv.present()) {
        ls[ng] = lay.comp_wkv;
        outs[ng] = rd.ckv;
        lds[ng] = hd;
        dts[ng] = (ratio == 1) ? Exl3DType::BF16 : Exl3DType::F32;
        ++ng;
        if (lay.comp_wgate.present()) {
          ls[ng] = lay.comp_wgate;
          outs[ng] = rd.cgate;
          lds[ng] = hd;
          dts[ng] = Exl3DType::F32;
          ++ng;
        }
      }
      if (!w.is_native ||
          !native.linear_attn_in_batched(cu_stream(), ls, outs, lds, dts, ng, rd.x, cfg.hidden,
                                         R)) {
        uint64_t xs[4] = {rd.x, rd.x, rd.x, rd.x};
        size_t ldxs[4] = {size_t(cfg.hidden), size_t(cfg.hidden), size_t(cfg.hidden),
                          size_t(cfg.hidden)};
        if (!grouped(R, ls, xs, ldxs, outs, lds, dts, ng, err)) return false;
      }
      return true;
    }))
      return false;

    const bool has_idx = (ratio != 0 && lay.idx_wq_b.present());
    const size_t nb = (ratio != 0) ? (rd.bucket / ratio) : 0;
    const bool idx_all = has_idx && (li != cfg.candidate_source) && (nb <= size_t(cfg.index_topk));
    const bool need_iq = has_idx && !idx_all;

    // Pre-decide native SM121a decode sparse attention so forward Q-RoPE can fuse into SA Q-load
    // (eliminating 40 standalone launch_rope_heads_bf16(rd.q) launches + DRAM passes per round!).
    const size_t main_rows =
        (rd.tree_k_alt > 0) ? static_cast<size_t>(rd.tree_alt_row0) : R;
    static const size_t native_dec_sa_min_r = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_NATIVE_DEC_SA_MIN_R"); e && e[0]) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 0 && v <= 64) return static_cast<size_t>(v);
      }
      return size_t(16);
    }();
    static const size_t native_dec_sa_win_min_r = [] {
      if (const char* e = std::getenv("BLACKFOLD_DSV41_NATIVE_DEC_SA_WIN_MIN_R"); e && e[0]) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 0 && v <= 64) return static_cast<size_t>(v);
      }
      return size_t(4);
    }();
    static const bool native_dec_sa_split_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_NATIVE_DEC_SA_SPLIT");
      return !e || e[0] != '0';
    }();
    static const bool dec_sa_fuse_qrope_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_DEC_SA_FUSE_QROPE");
      return !e || e[0] != '0';
    }();
    const bool use_split_dec_sa =
        native_dec_sa_split_on && (ratio != 0) && (main_rows >= 2) &&
        (main_rows <= 24) && (rd.pm_ != 0) && (rd.pl_ != 0) && (rd.po_ != 0);
    const bool row_ok_dec_sa =
        (native_dec_sa_min_r > 0 && main_rows >= native_dec_sa_min_r) ||
        (ratio == 0 && native_dec_sa_win_min_r > 0 && main_rows >= native_dec_sa_win_min_r) ||
        use_split_dec_sa;
    const bool use_native_dec_sa =
        w.is_native && dsv41_ops_device_is_sm120() && row_ok_dec_sa && rd.tree_k_alt == 0 &&
        hl == 16 && hd == 512 && cfg.window == 128 && rd_dim == 64;
    const bool use_dec_sa_qrope = use_native_dec_sa && dec_sa_fuse_qrope_on;

    // 2. q_kv_norm + wq_b (+ idx_wq_b)
    const size_t ring_total_rows = ring_rows * static_cast<size_t>(max_slots);
    if (!amark(attn_prof ? attn_prof->in_ms : dummy_prof_, [&]() -> bool {
    if (w.is_native) {
      if (hd <= 1024 && rd_dim <= 512) {
        if (launch_q_kv_norm_rope(rd.qa, lay.q_norm, rd.qr, lay.wq_a.n, rd.ykv, lay.kv_norm,
                                  rope.cos, rope.sin, pos, ring, ring_total_rows, rd.g(kWslot),
                                  rd.kout, hd, rd_dim, R, cfg.eps, cu_stream()) != 0) {
          err = "launch_q_kv_norm_rope failed";
          return false;
        }
      } else {
        if (!tri::rmsnorm(t, rd.qa, lay.wq_a.n, lay.q_norm, rd.qr, lay.wq_a.n, cfg.eps, R,
                          lay.wq_a.n, err))
          return false;
        if (!tri::kv_norm_rope(t, rd.ykv, lay.kv_norm, rope.cos, rope.sin, pos, ring,
                               ring_total_rows, rd.g(kWslot), cfg.eps, true, rd_dim, rd.kout, R,
                               hd, err))
          return false;
      }
      bool did_fused_qb = false;
      if (need_iq && rd_dim <= 512 && lay.wq_b.present() && lay.idx_wq_b.present()) {
        const Dsv41Linear qls[2] = {lay.wq_b, lay.idx_wq_b};
        const uint64_t ys[2] = {rd.q, rd.iq};
        const size_t ldys[2] = {hl_stride * hd, lay.idx_wq_b.n};
        const Exl3DType dts[2] = {Exl3DType::BF16, Exl3DType::BF16};
        if (native.linear_attn_in_batched(cu_stream(), qls, ys, ldys, dts, 2, rd.qr, lay.wq_a.n,
                                          R)) {
          if (!use_dec_sa_qrope) {
            if (launch_rope_heads_bf16(rd.q, hl_stride, rope.cos, rope.sin, pos, R, hl, hd, rd_dim,
                                       false, cu_stream()) != 0) {
              err = "launch_rope_heads_bf16(rd.q) failed";
              return false;
            }
          }
          did_fused_qb = true;
        }
      }
      if (!did_fused_qb) {
        Exl3RopeOut qrope{rope.cos, rope.sin, pos, static_cast<uint32_t>(hd),
                          static_cast<uint32_t>(rd_dim), true};
        if (!native.linear(cu_stream(), lay.wq_b, rd.qr, lay.wq_a.n, rd.q, hl_stride * hd,
                           Exl3DType::BF16, R, ch.ws_w, use_dec_sa_qrope ? nullptr : &qrope, err))
          return false;
        if (need_iq) {
          if (!native.linear(cu_stream(), lay.idx_wq_b, rd.qr, lay.wq_a.n, rd.iq, lay.idx_wq_b.n,
                             Exl3DType::BF16, R, ch.ws_w, nullptr, err))
            return false;
        }
      }
    } else {
      tri::NormRot rot[2]{};
      Exl3Call calls[2]{};
      size_t nc = 0;
      const Dsv41Linear qls[2] = {lay.wq_b, need_iq ? lay.idx_wq_b : Dsv41Linear{}};
      const uint64_t outs[2] = {rd.q, rd.iq};
      for (int i = 0; i < 2; ++i) {
        if (!qls[i].present()) continue;
        const uint64_t xh = rd.xhq + nc * R * cfg.q_lora * 2;
        rot[nc] = {qls[i].suh, xh};
        calls[nc].layer = qls[i];
        calls[nc].x_dtype = Exl3DType::BF16;
        calls[nc].xh = xh;
        calls[nc].y = outs[i];
        calls[nc].ldy = static_cast<int64_t>(qls[i].n);
        calls[nc].y_dtype = Exl3DType::BF16;
        if (nc == 0) {
          calls[nc].rope = {rope.cos, rope.sin, pos, static_cast<uint32_t>(hd),
                            static_cast<uint32_t>(rd_dim), true};
        }
        ++nc;
      }
      if (!tri::q_kv_norm(t, rd.qa, lay.wq_a.n, lay.q_norm, cfg.eps, rot, nc, rd.ykv, lay.kv_norm,
                          rope.cos, rope.sin, pos, ring, ring_total_rows, rd.g(kWslot), true,
                          rd_dim, rd.qr, rd.kout, R, lay.wq_a.n, hd, err))
        return false;
      if (!grouped_rotated(R, calls, nc, err)) return false;
    }
    return true;
    }))
      return false;

    // Paced L2 prefetch: this layer's wo_a and wo_b behind q_proj (16 MiB budget)
    {
      std::pair<uint64_t, uint64_t> r[5]{};
      for (uint32_t g = 0; g < lay.groups; ++g) r[g] = linear_range(lay.wo_a[g]);
      r[4] = linear_range(lay.wo_b);
      round_prefetch(r, 5, 16ull << 20, R);
    }

    // 3. Compressor & indexer
    tri::AttnComp comp{};
    uint64_t cbase = 0;
    if (ratio != 0) {
      if (!amark(attn_prof ? attn_prof->idx_ms : dummy_prof_, [&]() -> bool {
      cbase = rd.g(ratio == 1 ? kCbase1 : kCbase2);
      if (lay.comp_wkv.present()) {
        if (ratio == 1) {
          if (!tri::rmsnorm(t, rd.ckv, hd, lay.comp_norm, rd.lat, hd, cfg.eps, R, hd, err))
            return false;
        } else if (hd <= 1024 && (hd & 3) == 0) {
          launch_scatter_pair_rows_f32(rd.ckv, rd.cgate, rd.g(kRslot), caches.raw_kv[li],
                                       caches.raw_score[li], hd, R, cu_stream());
          launch_gather_compress2_rmsnorm(caches.raw_kv[li], caches.raw_score[li], rd.g(kGi),
                                          lay.comp_norm, rd.lat, R, hd, cfg.eps, cu_stream());
        } else {
          launch_scatter_rows(rd.ckv, hd * 4, rd.g(kRslot), caches.raw_kv[li], hd * 4, hd * 4, R,
                              cu_stream());
          launch_scatter_rows(rd.cgate, hd * 4, rd.g(kRslot), caches.raw_score[li], hd * 4, hd * 4,
                              R, cu_stream());
          launch_gather_rows(caches.raw_kv[li], hd * 4, rd.g(kGi), rd.kvg, hd * 4, hd * 4, 2 * R,
                             cu_stream());
          launch_gather_rows(caches.raw_score[li], hd * 4, rd.g(kGi), rd.sg, hd * 4, hd * 4, 2 * R,
                             cu_stream());
          launch_exact_compress2(rd.kvg, rd.sg, rd.lat2, R, hd, cu_stream());
          if (!tri::rmsnorm(t, rd.lat2, hd, lay.comp_norm, rd.lat, hd, cfg.eps, R, hd, err))
            return false;
        }
        sh.kv_layer = li;
        const uint64_t ctarget = rd.g(ratio == 1 ? kCtarget1 : kCtarget2);
        const uint64_t gpos = rd.g(ratio == 1 ? kGpos1 : kGpos2);
        if (lay.idx_wk.present()) {
          const size_t id = cfg.index_head_dim;
          uint64_t x = rd.lat, out = rd.ikp;
          size_t ldx = hd, ldo = id;
          Exl3DType dt = Exl3DType::BF16;
          if (!grouped(R, &lay.idx_wk, &x, &ldx, &out, &ldo, &dt, 1, err)) return false;
          if (!tri::rmsnorm(t, rd.ikp, id, lay.idx_k_norm, rd.ik, id, cfg.eps, R, id, err))
            return false;
          if (w.is_native && rd_dim <= 512) {
            if (launch_rope_heads_bf16(rd.ik, 1, rope.cos, rope.sin, gpos, R, 1, id, rd_dim, false,
                                       cu_stream()) != 0) {
              err = "launch_rope_heads_bf16(rd.ik) failed";
              return false;
            }
          } else if (!tri::rope_heads(t, rd.ik, rope.cos, rope.sin, gpos, rd_dim, false, R, 1, id,
                                      err)) {
            return false;
          }
          if (!tri::fp4_store(t, rd.ik, id, caches.idx_codes[li], caches.idx_scales[li], ctarget, R,
                              id, 32, false, err))
            return false;
        }
        if (w.is_native && rd_dim <= 512) {
          if (launch_rope_heads_bf16(rd.lat, 1, rope.cos, rope.sin, gpos, R, 1, hd, rd_dim, false,
                                     cu_stream()) != 0) {
            err = "launch_rope_heads_bf16(rd.lat) failed";
            return false;
          }
        } else if (!tri::rope_heads(t, rd.lat, rope.cos, rope.sin, gpos, rd_dim, false, R, 1, hd,
                                    err)) {
          return false;
        }
        if (!tri::fp4_store(t, rd.lat, hd, caches.comp_codes[li], caches.comp_scales[li], ctarget,
                            R, hd, 16, true, err))
          return false;
      }

      const int src = sh.kv_layer;
      const uint64_t vis = rd.g(ratio == 1 ? kVis1 : kVis2);
      if (idx_all) {
        launch_iota_vis(vis, rd.cidx, nb, R, cu_stream());
        rd.kk = nb;
      } else if (lay.idx_wq_b.present()) {
        const size_t ih = cfg.index_heads, id = cfg.index_head_dim;
        if (w.is_native && rd_dim <= 512) {
          if (launch_rope_heads_bf16(rd.iq, ih, rope.cos, rope.sin, pos, R, ih, id, rd_dim, false,
                                     cu_stream()) != 0) {
            err = "launch_rope_heads_bf16(rd.iq) failed";
            return false;
          }
        } else if (!tri::rope_heads(t, rd.iq, rope.cos, rope.sin, pos, rd_dim, false, R, ih, id,
                                    err)) {
          return false;
        }
        if (!tri::fp4_qd_p2(t, rd.iq, rd.iq4, R * ih * id, err)) return false;
        if (!tri::rowmm_wts(t, rd.x, cfg.hidden, lay.idx_proj_h, index_scale(id, ih), rd.iw, R,
                            cfg.hidden, ih, err))
          return false;
        const size_t kk = std::min<size_t>(cfg.index_topk, nb);
        const bool after_src = cfg.candidate_source < li;
        auto topk_cb = [&](uint64_t keys, size_t ks, size_t rows, size_t nn, size_t k,
                           uint64_t top) {
          return launch_topk_i64(keys, ks, rows, nn, k, top, cu_stream()) == 0;
        };
        if (after_src && rd.has_cblk) {
          const size_t nblk = cfg.candidate_blocks;
          if (!tri::index_keys_cand(t, rd.iq4, caches.idx_codes[src], caches.idx_scales[src], rd.iw,
                                    vis, nb, rd.cblk, nblk, nblk, cfg.candidate_block, cbase, true,
                                    rd.keys, R, ih, id, err))
            return false;
          if (!tri::topk_select(t, rd.keys, nblk * cfg.candidate_block, kk, vis, rd.cidx, rd.ktop,
                                topk_cb, R, nblk * cfg.candidate_block, err))
            return false;
        } else if (li != cfg.candidate_source) {
          const bool has_cand = after_src && rd.has_cand;
          const size_t cstride = nb / cfg.candidate_block;
          if (nb > tri::kTopkFusedMax) {
            if (!tri::index_keys(t, rd.iq4, caches.idx_codes[src], caches.idx_scales[src], rd.iw,
                                 vis, nb, cbase, true, rd.cand, cstride, has_cand,
                                 cfg.candidate_block, rd.tmax, true, kk, rd.keys, R, ih, id, err))
              return false;
            if (!tri::topk_select_pruned(t, rd.keys, nb, rd.tmax, kk, vis, rd.cidx, rd.pbufs,
                                         rd.ktop, topk_cb, R, nb, err))
              return false;
          } else {
            if (!tri::index_keys(t, rd.iq4, caches.idx_codes[src], caches.idx_scales[src], rd.iw,
                                 vis, nb, cbase, true, rd.cand, cstride, has_cand,
                                 cfg.candidate_block, 0, false, kk, rd.keys, R, ih, id, err))
              return false;
            if (!tri::topk_select(t, rd.keys, nb, kk, vis, rd.cidx, rd.ktop, topk_cb, R, nb, err))
              return false;
          }
        } else {
          if (!tri::index_score(t, rd.iq4, caches.idx_codes[src], caches.idx_scales[src], rd.iw,
                                vis, nb, rd.score, cbase, true, false, 0, false, true, R, ih, id,
                                err))
            return false;
          const size_t cb = cfg.candidate_block;
          if (nb > size_t(cfg.candidate_blocks) * cb) {
            const size_t nbk = (nb + cb - 1) / cb;
            launch_block_max(rd.score, nb, nb, cb, vis, rd.bmax, nbk, R, cu_stream());
            launch_topk_indices(rd.bmax, nbk, R, nbk, cfg.candidate_blocks, rd.pbufs.every, rd.pidx,
                                cu_stream());
            launch_pool_pick(rd.bmax, nbk, nbk, rd.pidx, cfg.candidate_blocks, 0, 0, rd.cblk, R,
                             cu_stream());
            rd.has_cblk = true;
          } else {
            launch_cand_fast(rd.score, nb, nb / cb, cb, vis, rd.cand, nb / cb, R, cu_stream());
            rd.has_cand = true;
          }
          if (nb > tri::kTopkFusedMax) {
            if (!tri::score_keys(t, rd.score, rd.tmax, true, rd.keys, R, nb, err)) return false;
            if (!tri::topk_select_pruned(t, rd.keys, nb, rd.tmax, kk, vis, rd.cidx, rd.pbufs,
                                         rd.ktop, topk_cb, R, nb, err))
              return false;
          } else {
            if (!tri::score_keys(t, rd.score, 0, false, rd.keys, R, nb, err)) return false;
            if (!tri::topk_select(t, rd.keys, nb, kk, vis, rd.cidx, rd.ktop, topk_cb, R, nb, err))
              return false;
          }
        }
        rd.kk = kk;
      }
      comp.kind = tri::AttnComp::Kind::Fp4;
      comp.codes = caches.comp_codes[src];
      comp.scales = caches.comp_scales[src];
      return true;
      }))
        return false;
    }

    // 4. Sparse attention
    bool fused_o_rope = false;
    if (!amark(attn_prof ? attn_prof->sa_ms : dummy_prof_, [&]() -> bool {
    if (use_native_dec_sa) {
      const size_t dec_sa_splits =
          use_split_dec_sa
              ? ((main_rows <= 6)
                     ? size_t(8)
                     : ((main_rows <= 8)
                            ? size_t(6)
                            : ((main_rows <= 12) ? size_t(4)
                                                 : ((main_rows <= 16) ? size_t(3) : size_t(2)))))
              : size_t(1);
      if (launch_dsv41_sparse_attn_decode_sm120(
              rd.q, ring, rd.zero, rd.g(kWbase),
              (ratio != 0) ? comp.codes : 0ull, (ratio != 0) ? comp.scales : 0ull,
              (ratio != 0) ? cbase : 0ull, (ratio != 0) ? rd.cidx : 0ull, pos, lay.sink,
              rope.cos, rope.sin, rd.o, attn_scale(hd), main_rows, hl_stride, ring_rows,
              (ratio != 0) ? rd.kk : 0, cu_stream(),
              use_split_dec_sa ? rd.pm_ : 0ull, use_split_dec_sa ? rd.pl_ : 0ull,
              use_split_dec_sa ? rd.po_ : 0ull, dec_sa_splits, use_dec_sa_qrope) != 0) {
        err = "launch_dsv41_sparse_attn_decode_sm120 failed";
        return false;
      }
      fused_o_rope = true;
      return true;
    }
    tri::AttnParams ap{};
    ap.q = rd.q;
    ap.out = rd.o;
    ap.rows = main_rows;
    ap.h = hl;
    ap.h_stride = hl_stride;
    ap.hd = hd;
    ap.sink = lay.sink;
    ap.wsrc = ring;
    ap.wsrc_rows = ring_rows;
    ap.wlo = rd.zero;
    ap.ring = true;
    ap.comp = comp;
    ap.idx = (ratio != 0) ? rd.cidx : 0;
    ap.n_idx = (ratio != 0) ? rd.kk : 0;
    ap.pos = pos;
    ap.scale = attn_scale(hd);
    ap.window = cfg.window;
    ap.wbase = rd.g(kWbase);
    ap.cbase = cbase;
    ap.has_base = true;
    ap.ring_rows = ring_rows;
    if (!w.is_native) {
      ap.rot = {rope.cos, rope.sin, rd_dim, rd.wo_suh[li], rd.xhwo, lay.wo_a[0].k / hd, true};
    }
    ap.pm = rd.pm_;
    ap.pl = rd.pl_;
    ap.po = rd.po_;
    if (!tri::sparse_attn(t, ap, err)) return false;
    if (rd.tree_k_alt > 0) {
      const size_t a0 = static_cast<size_t>(rd.tree_alt_row0);
      const size_t k_alt = static_cast<size_t>(rd.tree_k_alt);
      const uint64_t q_alt = rd.q + a0 * hl_stride * hd * 2;
      const uint64_t out_alt = rd.o + a0 * hl_stride * hd * 2;
      const uint64_t idx_alt = (ratio != 0 && rd.kk > 0) ? (rd.cidx + a0 * rd.kk * 8) : 0;
      const uint64_t pm_alt = rd.pm_ + a0 * hl_stride * tri::kAttnSplits * 4;
      const uint64_t pl_alt = rd.pl_ + a0 * hl_stride * tri::kAttnSplits * 4;
      const uint64_t po_alt = rd.po_ + a0 * hl_stride * tri::kAttnSplits * hd * 4;
      if (launch_dsv41_decode_tree_alt_attn(
              q_alt, out_alt, ring, comp.codes, comp.scales, idx_alt, lay.sink, rd.tree_meta,
              pm_alt, pl_alt, po_alt, attn_scale(hd), k_alt, hl, hl_stride, hd, cfg.window,
              ring_rows, (ratio != 0) ? rd.kk : 0, ratio, cu_stream()) != 0) {
        err = "launch_dsv41_decode_tree_alt_attn failed";
        return false;
      }
    }
    return true;
    }))
      return false;

    // 5. wo_a -> wo_b
    if (!amark(attn_prof ? attn_prof->out_ms : dummy_prof_, [&]() -> bool {
    if (w.is_native) {
      if (!fused_o_rope) {
        if (rd_dim <= 512) {
          if (launch_rope_heads_bf16(rd.o, hl_stride, rope.cos, rope.sin, pos, R, hl, hd, rd_dim,
                                     true, cu_stream()) != 0) {
            err = "launch_rope_heads_bf16(rd.o) failed";
            return false;
          }
        } else if (!tri::rope_heads(t, rd.o, rope.cos, rope.sin, pos, rd_dim, true, R, hl, hd, err,
                                    hl_stride)) {
          return false;
        }
      }
      const size_t uw = lay.groups * lay.wo_a[0].n;
      const size_t gk = hl * hd / lay.groups;
      if (!native.linear_wo_a_batched(cu_stream(), lay.wo_a, lay.groups, rd.o, hl_stride * hd, gk,
                                      rd.u, uw, R)) {
        size_t col = 0;
        for (uint32_t g = 0; g < lay.groups; ++g) {
          if (!native.linear(cu_stream(), lay.wo_a[g], rd.o + g * gk * 2, hl_stride * hd,
                             rd.u + col * 2, uw, Exl3DType::BF16, R, ch.ws_w, nullptr, err))
            return false;
          col += lay.wo_a[g].n;
        }
      }
      if (!native.linear(cu_stream(), lay.wo_b, rd.u, uw, rd.pa, lay.wo_b.n, Exl3DType::F32, R,
                         ch.ws_w, nullptr, err))
        return false;
    } else {
      Exl3Call wcalls[4]{};
      const size_t uw = lay.groups * lay.wo_a[0].n;
      size_t col = 0, off = 0;
      for (uint32_t g = 0; g < lay.groups; ++g) {
        wcalls[g].layer = lay.wo_a[g];
        wcalls[g].x_dtype = Exl3DType::BF16;
        wcalls[g].xh = rd.xhwo + off * 2;
        wcalls[g].y = rd.u + col * 2;
        wcalls[g].ldy = static_cast<int64_t>(uw);
        wcalls[g].y_dtype = Exl3DType::BF16;
        wcalls[g].rot = {lay.wo_b.suh, rd.xb, static_cast<int64_t>(lay.wo_b.k),
                         static_cast<uint32_t>(col), true};
        col += lay.wo_a[g].n;
        off += R * lay.wo_a[g].k;
      }
      if (!grouped_rotated(R, wcalls, lay.groups, err)) return false;

      Exl3Call bcall{};
      bcall.layer = lay.wo_b;
      bcall.x_dtype = Exl3DType::BF16;
      bcall.xh = rd.xb;
      bcall.y = rd.pa;
      bcall.ldy = static_cast<int64_t>(lay.wo_b.n);
      bcall.y_dtype = Exl3DType::F32;
      if (!grouped_rotated(R, &bcall, 1, err)) return false;
    }
    return true;
    }))
      return false;

    // Paced L2 prefetch behind wo_b: ffn mix, router, shared expert (8 MiB budget)
    {
      const uint64_t hc_bytes = 24ull * cfg.hc * cfg.hidden * 4ull;
      static const size_t batch_fp8_route_max_r = [] {
        if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_FP8_ROUTE_MAX_R"); e && e[0]) {
          const long v = std::strtol(e, nullptr, 10);
          if (v >= 0) return static_cast<size_t>(v);
        }
        return size_t(48);
      }();
      static const bool pref_b1_fp8_route_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_B1_FP8_ROUTE");
        return !e || e[0] != '0';
      }();
      const bool pref_long_b1 = (!rd.is_batched) && (rd.bucket >= 32768);
      const bool pref_fp8_gate =
          w.is_native && (rd.is_batched || (pref_b1_fp8_route_on && !pref_long_b1 && R >= 2)) &&
          (R <= batch_fp8_route_max_r) && (li >= 2 && li <= cfg.layers - 2) &&
          (static_cast<size_t>(li) < gate_fp8.size()) && gate_fp8[li].present();
      const uint64_t gate_bytes =
          pref_fp8_gate ? (uint64_t(cfg.experts) * cfg.hidden)
                        : (uint64_t(cfg.experts) * cfg.hidden * 2ull);
      static const size_t route_coal_min_r = [] {
        if (const char* e = std::getenv("BLACKFOLD_DSV41_ROUTE_COAL_MIN_R"); e && e[0]) {
          const long v = std::strtol(e, nullptr, 10);
          if (v >= 1) return static_cast<size_t>(v);
        }
        return size_t(2);
      }();
      const uint64_t gate_pref_ptr =
          pref_fp8_gate
              ? gate_fp8[li].words
              : ((w.is_native && R >= route_coal_min_r && gate_w_bf16[li]) ? gate_w_bf16[li]
                                                                           : lay.gate_w);
      std::pair<uint64_t, uint64_t> r[5] = {
          {lay.hc_ffn[0], hc_bytes},
          {gate_pref_ptr, gate_bytes},
          lay.experts.is_native ? linear_range(lay.experts.sh_w1)
                                : std::pair<uint64_t, uint64_t>{lay.experts.shared_gate[0],
                                                                lay.experts.shared_gate[1]},
          lay.experts.is_native ? linear_range(lay.experts.sh_w3)
                                : std::pair<uint64_t, uint64_t>{lay.experts.shared_up[0],
                                                                lay.experts.shared_up[1]},
          lay.experts.is_native ? linear_range(lay.experts.sh_w2)
                                : std::pair<uint64_t, uint64_t>{lay.experts.shared_down[0],
                                                                lay.experts.shared_down[1]},
      };
      round_prefetch(r, 5, 8ull << 20, R);
    }
    return true;
  }

  bool round_stretch(RoundCarry& cy, int li, int end, bool greedy_argmax, std::string& err) {
    using Clock = std::chrono::steady_clock;
    static const bool dec_prof = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_DECODE_PROFILE");
      return e && e[0] == '1';
    }();
    double dp_eng = 0, dp_mix = 0, dp_attn = 0, dp_ga = 0, dp_route = 0, dp_exp = 0, dp_gm = 0,
           dp_head = 0;
    AttnProfAccum dec_ap{};
    AttnProfAccum* dec_ap_ptr = (dec_prof && split.rank == 0) ? &dec_ap : nullptr;
    auto dmark = [&](double& acc, auto&& fn) -> bool {
      if (!dec_prof || split.rank != 0) return fn();
      cudaStreamSynchronize(stream);
      auto t0 = Clock::now();
      bool ok = fn();
      cudaStreamSynchronize(stream);
      acc += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return ok;
    };
    const size_t R = rd.r, d = cfg.hidden;
    const tri::Ctx t = tctx();
    if (li == 0) {
      if (!tri::embed_init(t, w.embed, rd.ids, cy.h, cy.pre, R, d, cfg.hc, err)) return false;
    }
    PromptShared sh = cy.sh;
    uint64_t h = cy.h, spare = cy.spare, pre = cy.pre, pre_f = cy.pre_f;
    size_t ntap = cy.ntap;
    uint64_t pending = 0;

    for (int l = li; l < end; ++l) {
      const auto& lay = w.layers[l];
      if (lay.engram_wkv.present()) {
        if (!dmark(dp_eng, [&]() {
              if (pending != 0) {
                if (!tri::hc_post(t, pending, h, rd.post, rd.comb, h, posted_world(), R, d, err))
                  return false;
                pending = 0;
              }
              uint64_t x = rd.e_in, out = rd.ek;
              size_t ldx = lay.engram_wkv.k, ldo = lay.engram_wkv.n;
              Exl3DType dt = Exl3DType::F32;
              if (!grouped(R, &lay.engram_wkv, &x, &ldx, &out, &ldo, &dt, 1, err)) return false;
              const size_t en = lay.engram_wkv.n;
              if (!reduce_sum_f32(rd.ek, rd.ekg, R * en, err, true)) return false;
              if (use_rdma_sum()) {
                launch_f32_to_bf16(rd.ekg, rd.ekv, R * en, cu_stream());
              } else if (split.world == 2) {
                launch_add2_bf16(rd.ekg, rd.ekg + R * en * 4, rd.ekv, R * en, cu_stream());
              } else {
                launch_sum_world_bf16(rd.ekg, rd.ekv, R * en, split.world, cu_stream());
              }
              if (!tri::engram_gate(t, h, rd.ekv, lay.engram_qk, spare, cfg.eps, R, d, err))
                return false;
              std::swap(h, spare);
              return true;
            }))
          return false;
      }

      if (!dmark(dp_mix, [&]() {
            return round_mix(h, spare, pending, lay.hc_attn, pre, lay.attn_norm, rd.pre_a, R, err);
          }))
        return false;
      for (int tap_l : cfg.dspark_taps) {
        if (tap_l == l) {
          if (!tri::tap(t, h, rd.taps + ntap * d * 2, cfg.dspark_taps.size() * d, R, d, err))
            return false;
          ++ntap;
        }
      }
      static const bool dec_bf16_rdma = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_DECODE_BF16_RDMA");
        return !e || e[0] != '0';
      }();
      if (!dmark(dp_attn, [&]() { return round_attention(l, sh, err, dec_ap_ptr); })) return false;
      if (!dmark(dp_ga, [&]() { return reduce_sum_f32(rd.pa, rd.ga, R * d, err, dec_bf16_rdma); }))
        return false;
      pending = rd.ga;

      if (!dmark(dp_mix, [&]() {
            return round_mix(h, spare, pending, lay.hc_ffn, rd.pre_a, lay.ffn_norm, pre_f, R, err);
          }))
        return false;
      {
        const size_t sl = cfg.top_k + 1;
        size_t kc = 0;
        // Token-state- & concurrency-adaptive decode OEA + relative-weight tail pruning:
        // - mode 0 (inside <｜DSML｜> tool call) OR B=1 long (>=65K needles): EXACT top-6 (0.0).
        // - mode 1 (inside <think>): gentle OEA (0.58/k3, rel=0.14) for bulletproof Quality & tools.
        // - mode 2 (ANSWER outside <think> & DSML): aggressive OEA + rel pruning on outer & middle
        //   layers (B=1: 0.46/k2 rel=0.18, mid L6..L33: 0.40/k2 rel=0.20;
        //   B>=2: 0.38/k2 rel=0.18, mid L6..L33: 0.32/k2 rel=0.20).
        static const float oea_thresh_b1 = [] {
          float v = 0.44f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_OEA_THRESH")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const int oea_min_k_b1_raw = [] {
          int v = 2;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_OEA_MIN_K")) {
            char* end = nullptr;
            long parsed = std::strtol(e, &end, 10);
            if (end && end != e) v = static_cast<int>(parsed);
          }
          return v;
        }();
        static const float oea_rel_b1 = [] {
          float v = 0.18f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_OEA_REL")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const float oea_thresh_think = [] {
          float v = 0.56f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_OEA_THRESH")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const int oea_min_k_think_raw = [] {
          int v = 2;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_OEA_MIN_K")) {
            char* end = nullptr;
            long parsed = std::strtol(e, &end, 10);
            if (end && end != e) v = static_cast<int>(parsed);
          }
          return v;
        }();
        static const float oea_rel_think = [] {
          float v = 0.16f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_OEA_REL")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const float oea_thresh_think_mid = [] {
          float v = 0.50f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_MID_OEA_THRESH")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const float oea_rel_think_mid = [] {
          float v = 0.20f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_MID_OEA_REL")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const float oea_thresh_long = [] {
          float v = 0.0f;  // Exact top-6 MoE on long-context B=1 (>=65K) for bulletproof 24/24 needles
          if (const char* e = std::getenv("BLACKFOLD_DSV41_LONG_OEA_THRESH")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const int oea_min_k_long_raw = [] {
          int v = 3;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_LONG_OEA_MIN_K")) {
            char* end = nullptr;
            long parsed = std::strtol(e, &end, 10);
            if (end && end != e) v = static_cast<int>(parsed);
          }
          return v;
        }();
        static const float oea_thresh_batch = [] {
          float v = 0.40f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_OEA_THRESH")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const int oea_min_k_batch_raw = [] {
          int v = 2;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_OEA_MIN_K")) {
            char* end = nullptr;
            long parsed = std::strtol(e, &end, 10);
            if (end && end != e) v = static_cast<int>(parsed);
          }
          return v;
        }();
        static const float oea_rel_batch = [] {
          float v = 0.20f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_OEA_REL")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const bool oea_renorm = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_OEA_RENORM");
          return !e || e[0] != '0';
        }();
        static const float oea_thresh_b1_mid = [] {
          float v = 0.38f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_MID_OEA_THRESH")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const int oea_min_k_b1_mid_raw = [] {
          int v = 2;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_MID_OEA_MIN_K")) {
            char* end = nullptr;
            long parsed = std::strtol(e, &end, 10);
            if (end && end != e) v = static_cast<int>(parsed);
          }
          return v;
        }();
        static const float oea_rel_b1_mid = [] {
          float v = 0.22f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_MID_OEA_REL")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const float oea_thresh_batch_mid = [] {
          float v = 0.36f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_MID_OEA_THRESH")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const float oea_rel_batch_mid = [] {
          float v = 0.22f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_MID_OEA_REL")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const int oea_min_k_batch_mid_raw = [] {
          int v = 2;  // Keep >=2 experts on every layer to guarantee crisp non-repeating B>=2 prose
          if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_MID_OEA_MIN_K")) {
            char* end = nullptr;
            long parsed = std::strtol(e, &end, 10);
            if (end && end != e) v = static_cast<int>(parsed);
          }
          return v;
        }();
        static const int oea_min_k_think_mid_raw = [] {
          int v = 2;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_THINK_MID_OEA_MIN_K")) {
            char* end = nullptr;
            long parsed = std::strtol(e, &end, 10);
            if (end && end != e) v = static_cast<int>(parsed);
          }
          return v;
        }();
        const bool is_long_b1 = (!rd.is_batched && rd.bucket >= 32768);
        const bool is_exact_mode = (rd.decode_mode == 0u) || is_long_b1;
        // B>=2 (concurrency/C4) always uses fast batched OEA (unless DSML mode 0);
        // B=1 <think> uses its own tunable outer/mid OEA.
        const bool is_think_mode = (!rd.is_batched && !is_exact_mode && rd.decode_mode == 1u);
        const bool is_mid_think = (is_think_mode && l >= 6 && l <= 33 && oea_thresh_think_mid > 0.0f);
        const bool is_mid_b1 = (!rd.is_batched && !is_exact_mode && !is_think_mode &&
                                l >= 6 && l <= 33 && oea_thresh_b1_mid > 0.0f);
        const bool is_mid_batch = (rd.is_batched && !is_exact_mode && !is_think_mode &&
                                   l >= 6 && l <= 33 && oea_thresh_batch_mid > 0.0f);
        const float oea_thresh =
            is_exact_mode
                ? (is_long_b1 ? oea_thresh_long : 0.0f)
                : (is_think_mode
                       ? (is_mid_think ? oea_thresh_think_mid : oea_thresh_think)
                       : (rd.is_batched ? (is_mid_batch ? oea_thresh_batch_mid : oea_thresh_batch)
                                        : (is_mid_b1 ? oea_thresh_b1_mid : oea_thresh_b1)));
        const float oea_rel =
            is_exact_mode
                ? 0.0f
                : (is_think_mode
                       ? (is_mid_think ? oea_rel_think_mid : oea_rel_think)
                       : (rd.is_batched ? (is_mid_batch ? oea_rel_batch_mid : oea_rel_batch)
                                        : (is_mid_b1 ? oea_rel_b1_mid : oea_rel_b1)));
        const int oea_min_k = std::clamp(
            is_exact_mode
                ? (is_long_b1 ? oea_min_k_long_raw : cfg.top_k)
                : (is_think_mode
                       ? (is_mid_think ? oea_min_k_think_mid_raw : oea_min_k_think_raw)
                       : (rd.is_batched
                              ? (is_mid_batch ? oea_min_k_batch_mid_raw : oea_min_k_batch_raw)
                              : (is_mid_b1 ? oea_min_k_b1_mid_raw : oea_min_k_b1_raw))),
            1, std::max(1, cfg.top_k));
        if (!dmark(dp_route, [&]() {
              static const bool batch_coherent_oea_on = [] {
                const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_COHERENT_OEA");
                return !e || e[0] != '0';
              }();
              static const bool b1_coherent_oea_on = [] {
                const char* e = std::getenv("BLACKFOLD_DSV41_B1_COHERENT_OEA");
                return e && e[0] == '1';
              }();
              const bool is_boundary_l = (l < 2 || l > cfg.layers - 2);
              const bool use_coherent_oea =
                  !is_exact_mode && !Dsv41NativeKernels::force_exact_moe() &&
                  lay.experts.is_native && R >= 4 && R <= 256 && cfg.experts <= 512 &&
                  cfg.top_k <= 16 &&
                  ((rd.is_batched && batch_coherent_oea_on) ||
                   (!rd.is_batched && !is_think_mode && !is_boundary_l && b1_coherent_oea_on));
              const bool do_oea = !use_coherent_oea && lay.experts.is_native && l >= 2 &&
                                  l <= cfg.layers - 2 &&
                                  ((oea_thresh > 0.0f && oea_thresh < 1.0f) ||
                                   (oea_rel > 0.0f && oea_rel < 1.0f)) &&
                                  oea_min_k < cfg.top_k;
              static const size_t batch_fp8_route_max_r = [] {
                if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_FP8_ROUTE_MAX_R"); e && e[0]) {
                  const long v = std::strtol(e, nullptr, 10);
                  if (v >= 0) return static_cast<size_t>(v);
                }
                return size_t(48);
              }();
              static const bool b1_fp8_route_on = [] {
                const char* e = std::getenv("BLACKFOLD_DSV41_B1_FP8_ROUTE");
                return !e || e[0] != '0';
              }();
              const bool use_fp8_route =
                  !Dsv41NativeKernels::force_exact_moe() && w.is_native &&
                  (rd.is_batched || (b1_fp8_route_on && !is_long_b1 && R >= 2)) &&
                  (R <= batch_fp8_route_max_r) && (l >= 2 && l <= cfg.layers - 2) &&
                  (static_cast<size_t>(l) < gate_fp8.size()) && gate_fp8[l].present() &&
                  (cfg.experts <= 512) && (cfg.top_k <= 16);
              static const size_t route_coal_min_r = [] {
                if (const char* e = std::getenv("BLACKFOLD_DSV41_ROUTE_COAL_MIN_R"); e && e[0]) {
                  const long v = std::strtol(e, nullptr, 10);
                  if (v >= 1) return static_cast<size_t>(v);
                }
                return size_t(2);
              }();
              const bool use_tc_route = w.is_native && (R >= route_coal_min_r) &&
                                        (R <= 48) && (gate_w_bf16[l] != 0);
              if (use_fp8_route) {
                if (!native.linear(cu_stream(), gate_fp8[l], rd.x, d, rd.gl, cfg.experts,
                                   Exl3DType::F32, R, ch.ws_w, nullptr, err))
                  return false;
                if (launch_dsv41_route_topk_oea(
                        rd.gl, lay.gate_b, rd.pick, rd.mw, R, static_cast<size_t>(cfg.experts),
                        static_cast<size_t>(cfg.top_k), sl,
                        static_cast<int32_t>(lay.experts.count - 1), cfg.routed_scaling,
                        do_oea ? oea_min_k : cfg.top_k, do_oea ? oea_thresh : 0.0f, oea_renorm,
                        cu_stream(), 0ull, 0ull, do_oea ? oea_rel : 0.0f) != 0) {
                  err = "launch_dsv41_route_topk_oea(fp8) failed";
                  return false;
                }
              } else if (R <= tri::kDecodeRowsDefault && !use_tc_route) {
                if (!tri::rowmm_gate(t, rd.x, d, lay.gate_w, rd.gl, R, d, cfg.experts, kc, err))
                  return false;
                if (!tri::route(t, rd.gl, kc, lay.gate_b, cfg.top_k, cfg.routed_scaling,
                                lay.experts.count - 1, rd.pick, rd.mw, R, cfg.experts, sl, err))
                  return false;
                if (do_oea) {
                  if (launch_oea_prune_pick(rd.pick, rd.mw, R, sl, static_cast<size_t>(cfg.top_k),
                                            oea_min_k, oea_thresh, oea_renorm, cu_stream()) != 0) {
                    err = "launch_oea_prune_pick failed";
                    return false;
                  }
                }
              } else {
                uint64_t gw_bf16 = gate_w_bf16[l];
                if (!gw_bf16) {
                  launch_f16_to_bf16(lay.gate_w, ch.ws_w, cfg.experts * d, cu_stream());
                  gw_bf16 = ch.ws_w;
                }
                if (!(w.is_native && R <= 48 &&
                      native.bf16_tc_gemm_f32(cu_stream(), rd.x, d, gw_bf16, rd.gl, R,
                                              static_cast<size_t>(cfg.experts), d))) {
                  if (!blas_bf16_xwT_f32(rd.x, gw_bf16, rd.gl, R, d, cfg.experts, cfg.experts, err))
                    return false;
                }
                if (cfg.experts <= 512 && cfg.top_k <= 16) {
                  if (launch_dsv41_route_topk_oea(
                          rd.gl, lay.gate_b, rd.pick, rd.mw, R, static_cast<size_t>(cfg.experts),
                          static_cast<size_t>(cfg.top_k), sl,
                          static_cast<int32_t>(lay.experts.count - 1), cfg.routed_scaling,
                          do_oea ? oea_min_k : cfg.top_k, do_oea ? oea_thresh : 0.0f, oea_renorm,
                          cu_stream(), 0ull, 0ull, do_oea ? oea_rel : 0.0f) != 0) {
                    err = "launch_dsv41_route_topk_oea failed";
                    return false;
                  }
                } else {
                  if (!tri::route(t, rd.gl, 0, lay.gate_b, cfg.top_k, cfg.routed_scaling,
                                  lay.experts.count - 1, rd.pick, rd.mw, R, cfg.experts, sl, err))
                    return false;
                  if (do_oea) {
                    if (launch_oea_prune_pick(rd.pick, rd.mw, R, sl, static_cast<size_t>(cfg.top_k),
                                              oea_min_k, oea_thresh, oea_renorm, cu_stream()) != 0) {
                      err = "launch_oea_prune_pick failed";
                      return false;
                    }
                  }
                }
              }
              static const float sp_b1_out = [] {
                float v = 0.0f;
                if (const char* e = std::getenv("BLACKFOLD_DSV41_SINGLETON_B1_OUT")) {
                  char* end = nullptr;
                  float p = std::strtof(e, &end);
                  if (end && end != e && std::isfinite(p)) v = p;
                }
                return v;
              }();
              static const float sp_b1_mid = [] {
                float v = 0.0f;
                if (const char* e = std::getenv("BLACKFOLD_DSV41_SINGLETON_B1_MID")) {
                  char* end = nullptr;
                  float p = std::strtof(e, &end);
                  if (end && end != e && std::isfinite(p)) v = p;
                }
                return v;
              }();
              static const float sp_think_mid = [] {
                float v = 0.0f;
                if (const char* e = std::getenv("BLACKFOLD_DSV41_SINGLETON_THINK_MID")) {
                  char* end = nullptr;
                  float p = std::strtof(e, &end);
                  if (end && end != e && std::isfinite(p)) v = p;
                }
                return v;
              }();
              static const float sp_batch_out = [] {
                float v = 0.40f;
                if (const char* e = std::getenv("BLACKFOLD_DSV41_SINGLETON_BATCH_OUT")) {
                  char* end = nullptr;
                  float p = std::strtof(e, &end);
                  if (end && end != e && std::isfinite(p)) v = p;
                }
                return v;
              }();
              static const float sp_batch_mid = [] {
                float v = 0.50f;
                if (const char* e = std::getenv("BLACKFOLD_DSV41_SINGLETON_BATCH_MID")) {
                  char* end = nullptr;
                  float p = std::strtof(e, &end);
                  if (end && end != e && std::isfinite(p)) v = p;
                }
                return v;
              }();
              const bool is_mid_l = (l >= 6 && l <= 33);
              if (use_coherent_oea) {
                static const int coh_min_k_bnd = [] {
                  int v = 2;  // Boundary L0/L1/L39: >=2 experts/row (saves ~2.8ms/rnd, crisp)
                  if (const char* e = std::getenv("BLACKFOLD_DSV41_COHERENT_BND_MIN_K")) {
                    const long p = std::strtol(e, nullptr, 10);
                    if (p >= 1 && p <= 6) v = static_cast<int>(p);
                  }
                  return v;
                }();
                static const int coh_min_k_out = [] {
                  int v = 2;  // Outer L2..L5, L34..L38: >=2 experts/row for crisp non-repeating syntax
                  if (const char* e = std::getenv("BLACKFOLD_DSV41_COHERENT_OUT_MIN_K")) {
                    const long p = std::strtol(e, nullptr, 10);
                    if (p >= 1 && p <= 6) v = static_cast<int>(p);
                  }
                  return v;
                }();
                static const int coh_min_k_mid = [] {
                  int v = 1;  // Mid L6..L33: s_top1 free piggyback + strong-tie protection
                  if (const char* e = std::getenv("BLACKFOLD_DSV41_COHERENT_MID_MIN_K")) {
                    const long p = std::strtol(e, nullptr, 10);
                    if (p >= 1 && p <= 6) v = static_cast<int>(p);
                  }
                  return v;
                }();
                static const float coh_free_rel = [] {
                  float v = 0.14f;
                  if (const char* e = std::getenv("BLACKFOLD_DSV41_COHERENT_FREE_REL")) {
                    char* end = nullptr;
                    float p = std::strtof(e, &end);
                    if (end && end != e && std::isfinite(p)) v = p;
                  }
                  return v;
                }();
                static const float coh_shared_rel = [] {
                  float v = 0.18f;
                  if (const char* e = std::getenv("BLACKFOLD_DSV41_COHERENT_SHARED_REL")) {
                    char* end = nullptr;
                    float p = std::strtof(e, &end);
                    if (end && end != e && std::isfinite(p)) v = p;
                  }
                  return v;
                }();
                static const float coh_sing_bnd = [] {
                  float v = 0.88f;
                  if (const char* e = std::getenv("BLACKFOLD_DSV41_COHERENT_SING_BND")) {
                    char* end = nullptr;
                    float p = std::strtof(e, &end);
                    if (end && end != e && std::isfinite(p)) v = p;
                  }
                  return v;
                }();
                static const float coh_sing_out = [] {
                  float v = 0.90f;
                  if (const char* e = std::getenv("BLACKFOLD_DSV41_COHERENT_SING_OUT")) {
                    char* end = nullptr;
                    float p = std::strtof(e, &end);
                    if (end && end != e && std::isfinite(p)) v = p;
                  }
                  return v;
                }();
                static const float coh_sing_mid = [] {
                  float v = 0.94f;
                  if (const char* e = std::getenv("BLACKFOLD_DSV41_COHERENT_SING_MID")) {
                    char* end = nullptr;
                    float p = std::strtof(e, &end);
                    if (end && end != e && std::isfinite(p)) v = p;
                  }
                  return v;
                }();
                const int eff_coh_min_k =
                    is_boundary_l ? coh_min_k_bnd : (is_mid_l ? coh_min_k_mid : coh_min_k_out);
                const float eff_coh_sing =
                    is_boundary_l ? coh_sing_bnd : (is_mid_l ? coh_sing_mid : coh_sing_out);
                if (launch_dsv41_batch_oea_select(
                        rd.pick, rd.mw, R, sl, static_cast<size_t>(cfg.top_k),
                        static_cast<size_t>(cfg.experts), eff_coh_min_k, coh_free_rel,
                        coh_shared_rel, eff_coh_sing, oea_renorm, cu_stream()) != 0) {
                  err = "launch_dsv41_batch_oea_select failed";
                  return false;
                }
              } else {
                const float singleton_rel =
                    (is_exact_mode || Dsv41NativeKernels::force_exact_moe() || R < 2 ||
                     !lay.experts.is_native || l < 2 || l > cfg.layers - 2)
                        ? 0.0f
                        : (is_think_mode ? (is_mid_l ? sp_think_mid : 0.0f)
                                         : (rd.is_batched ? (is_mid_l ? sp_batch_mid : sp_batch_out)
                                                          : (is_mid_l ? sp_b1_mid : sp_b1_out)));
                if (singleton_rel > 0.0f) {
                  if (launch_dsv41_prune_singleton_experts(
                          rd.pick, rd.mw, R, sl, static_cast<size_t>(cfg.top_k),
                          static_cast<size_t>(cfg.experts), singleton_rel, oea_renorm,
                          cu_stream()) != 0) {
                    err = "launch_dsv41_prune_singleton_experts failed";
                    return false;
                  }
                }
              }
              return true;
            }))
          return false;
        if (!dmark(dp_exp, [&]() {
              if (lay.experts.is_native) {
                return native.experts(cu_stream(), lay.experts, rd.x, d, rd.pick, rd.mw, rd.pm,
                                      native_moe_scratch, R, sl, cfg.swiglu_limit, err, ch.ws_w);
              }
              return exl3.experts_decode(cu_stream(), lay.experts, ch.xsd, rd.x, d, rd.pick, rd.mw,
                                         rd.pm, R, cfg.swiglu_limit, err);
            }))
          return false;
        // Paced L2 prefetch behind experts: next layer's attention input linears (16 MiB) or Engram (4 MiB)
        if (l + 1 < cfg.layers) {
          const auto& nx = w.layers[l + 1];
          if (nx.engram_wkv.present()) {
            std::pair<uint64_t, uint64_t> r[1] = {linear_range(nx.engram_wkv)};
            round_prefetch(r, 1, 4ull << 20, R);
          } else {
            const uint64_t hc_bytes = 24ull * cfg.hc * cfg.hidden * 4ull;
            std::pair<uint64_t, uint64_t> r[6] = {
                {nx.hc_attn[0], hc_bytes},       linear_range(nx.wq_a),
                linear_range(nx.wkv),            linear_range(nx.comp_wkv),
                linear_range(nx.comp_wgate),     linear_range(nx.wq_b),
            };
            round_prefetch(r, 6, 16ull << 20, R);
          }
        } else {
          std::pair<uint64_t, uint64_t> r[1] = {linear_range(w.head)};
          round_prefetch(r, 1, 16ull << 20, R);
        }
      }
      if (!dmark(dp_gm, [&]() { return reduce_sum_f32(rd.pm, rd.gm, R * d, err, dec_bf16_rdma); }))
        return false;
      pending = rd.gm;
      std::swap(pre, pre_f);
    }

    if (!round_join_side(err)) return false;
    if (!round_join_prefetch(err)) return false;
    if (pending != 0) {
      if (!tri::hc_post(t, pending, h, rd.post, rd.comb, h, posted_world(), R, d, err))
        return false;
    }
    cy = {h, spare, pre, pre_f, ntap, sh, rd.kk, rd.has_cand, rd.has_cblk};
    if (end < cfg.layers) {
      if (dec_prof && split.rank == 0) {
        std::fprintf(stderr,
                     "DSV41_DEC_STRETCH(R=%zu L=%d..%d): eng=%.2f mix=%.2f "
                     "attn=%.2f(in=%.2f idx=%.2f sa=%.2f out=%.2f) ga=%.2f "
                     "route=%.2f exp=%.2f gm=%.2f\n",
                     R, li, end, dp_eng, dp_mix, dp_attn, dec_ap.in_ms, dec_ap.idx_ms,
                     dec_ap.sa_ms, dec_ap.out_ms, dp_ga, dp_route, dp_exp, dp_gm);
      }
      return true;
    }

    if (!dmark(dp_head, [&]() {
          if (!tri::collapse_norm(t, h, pre, w.norm, rd.xc, cfg.eps, R, d, err)) return false;
          static const bool head_screen_on = [] {
            const char* e = std::getenv("BLACKFOLD_DSV41_HEAD_SCREEN");
            return !e || e[0] != '0';
          }();
          const bool use_head_screen = head_screen_on && greedy_argmax && amax_dev != 0 &&
                                       split.world > 1 && R <= 64 && head_draft.present() &&
                                       head_draft.fp4_words != 0 && head_draft.fp4_scales != 0 &&
                                       head_bf16.present() && head_bf16.fmt == 2 &&
                                       !Dsv41NativeKernels::force_exact_moe();
          {
            const Dsv41Linear& head_lin =
                use_head_screen ? head_draft
                                : ((R > 64 && head_bf16.present()) ? head_bf16 : w.head);
            uint64_t x = rd.xc, out = rd.hl;
            size_t ldx = d, ldo = head_lin.n;
            Exl3DType dt = Exl3DType::F32;
            if (!grouped(R, &head_lin, &x, &ldx, &out, &ldo, &dt, 1, err)) return false;
          }
          if (greedy_argmax && amax_dev != 0) {
            if (split.world > 1) {
              const bool is_long_b1_head =
                  (!rd.is_batched && (rd.bucket >= 32768 ||
                                      (rd.bucket >= 16384 && rd.decode_mode == 1u)));
              const float r_margin =
                  is_long_b1_head ? 0.0f : effective_relax_margin(rd.decode_mode, rd.is_batched);
              const bool use_relax = use_head_screen && (r_margin > 0.0f) &&
                                     (rd.relax_drafts != 0) && ((d & 7u) == 0) && (d <= 8192u);
              if (use_relax) {
                if (launch_local_argmax_refine_bf16_relax(
                        rd.hl, w.head.n, w.head.n, rd.xc, d, head_bf16.words, d, R, split.rank,
                        rd.relax_drafts, rd.logits, cu_stream()) != 0) {
                  err = "launch_local_argmax_refine_bf16_relax failed";
                  return false;
                }
                const size_t quad_f32 = ((R * 4 + 3) / 4) * 4;
                if (!gather_f32(rd.logits, rd.hg, quad_f32, err)) return false;
                if (launch_reduce_sharded_argmax_relax_f32(
                        rd.hg, R, quad_f32, split.world, w.head.n, rd.relax_drafts, r_margin,
                        effective_relax_p_min(rd.decode_mode, rd.is_batched),
                        effective_relax_ratio_min(rd.decode_mode, rd.is_batched), amax_dev,
                        cu_stream()) != 0) {
                  err = "launch_reduce_sharded_argmax_relax_f32 failed";
                  return false;
                }
                return true;
              }
              if (use_head_screen) {
                if (launch_local_argmax_refine_bf16(rd.hl, w.head.n, w.head.n, rd.xc, d,
                                                    head_bf16.words, d, R, rd.logits,
                                                    cu_stream()) != 0) {
                  err = "launch_local_argmax_refine_bf16 failed";
                  return false;
                }
              } else {
                if (launch_local_argmax_rows_f32(rd.hl, w.head.n, w.head.n, R, rd.logits,
                                                 cu_stream()) != 0) {
                  err = "launch_local_argmax_rows_f32 failed";
                  return false;
                }
              }
              const size_t pair_f32 = ((R * 2 + 3) / 4) * 4;
              if (!gather_f32(rd.logits, rd.hg, pair_f32, err)) return false;
              if (launch_reduce_sharded_argmax_f32(rd.hg, R, pair_f32, split.world, w.head.n,
                                                   amax_dev, cu_stream()) != 0) {
                err = "launch_reduce_sharded_argmax_f32 failed";
                return false;
              }
            } else {
              if (launch_argmax_rows_f32(rd.hl, w.head.n, w.head.n, R, amax_dev, cu_stream()) != 0) {
                err = "launch_argmax_rows_f32(single) failed";
                return false;
              }
            }
            return true;
          }
          if (!gather_f32(rd.hl, rd.hg, R * w.head.n, err)) return false;
          const size_t hh = w.head.n;
          for (uint32_t k = 0; k < split.world; ++k) {
            launch_copy_rows(rd.hg + k * R * hh * 4, hh * 4, rd.logits + k * hh * 4,
                             split.world * hh * 4, hh * 4, R, cu_stream());
          }
          return true;
        }))
      return false;
    if (dec_prof && split.rank == 0) {
      std::fprintf(stderr,
                   "DSV41_DEC_STRETCH(R=%zu L=%d..%d): eng=%.2f mix=%.2f "
                   "attn=%.2f(in=%.2f idx=%.2f sa=%.2f out=%.2f) ga=%.2f "
                   "route=%.2f exp=%.2f gm=%.2f head=%.2f\n",
                   R, li, end, dp_eng, dp_mix, dp_attn, dec_ap.in_ms, dec_ap.idx_ms,
                   dec_ap.sa_ms, dec_ap.out_ms, dp_ga, dp_route, dp_exp, dp_gm, dp_head);
    }
    return true;
  }

  bool run_round_stretch_graphed(const RoundGraphKey& key, RoundCarry& cy, int li, int end,
                                 std::string& err) {
    static const bool dec_prof = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_DECODE_PROFILE");
      return e && e[0] == '1';
    }();
    if (!opts.use_graphs || dec_prof) return round_stretch(cy, li, end, key.greedy_argmax, err);
    auto it = round_graphs.find(key);
    if (it != round_graphs.end()) {
      if (!(it->second.start == cy)) {
        err = "round CUDA graph state mismatch";
        return false;
      }
      if (cudaGraphLaunch(it->second.exec, stream) != cudaSuccess) {
        err = "cudaGraphLaunch(round) failed";
        return false;
      }
      cy = it->second.end;
      rd.kk = cy.kk;
      rd.has_cand = cy.has_cand;
      rd.has_cblk = cy.has_cblk;
      return true;
    }
    const RoundCarry start_cy = cy;
    // Ensure SM120 decode sparse attention SMEM attribute is set BEFORE stream capture begins.
    if (w.is_native && dsv41_ops_device_is_sm120()) {
      init_dsv41_sparse_attn_decode_sm120();
    }
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
      err = "cudaStreamBeginCapture(round) failed";
      return false;
    }
    if (!round_stretch(cy, li, end, key.greedy_argmax, err)) {
      cudaGraph_t tmp = nullptr;
      cudaStreamEndCapture(stream, &tmp);
      if (tmp) cudaGraphDestroy(tmp);
      return false;
    }
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) {
      err = "cudaStreamEndCapture(round) failed";
      return false;
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
      cudaGraphDestroy(graph);
      err = "cudaGraphInstantiate(round) failed";
      return false;
    }
    cudaGraphDestroy(graph);
    round_graphs.emplace(key, RoundGraphEntry{exec, start_cy, cy});
    if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
      err = "cudaGraphLaunch(round first) failed";
      return false;
    }
    return true;
  }

  bool verify_round_core(const int32_t* seq, size_t seq_len, const int32_t* batch_tails,
                         const int* row_slots, const int64_t* row_ids, const int64_t* row_pos,
                         size_t R, bool full_ctx_slot0, bool absorb_dpool, std::string& err,
                         size_t seq_base_off = 0, bool greedy_argmax = false,
                         size_t tree_k_alt = 0, size_t tree_alt_row0 = 0,
                         uint8_t decode_mode = 2u, uint64_t relax_mask = 0ull) {
    if (R == 0 || R > kRoundMaxRows) {
      err = "bad round row count";
      return false;
    }
    // Preserve any prefetched prefill chunk in pin_engram[0] if none of the decoding slots
    // matches pf_eng_persist.in_flight_seq_slot (uses dedicated pin_engram_dec[0/1] below!).
    sync_persistent_engram_for_slots(row_slots, R);
    bool touches_slot0 = false;
    for (size_t i = 0; i < R; ++i) {
      const int s = row_slots ? row_slots[i] : 0;
      if (s == 0) {
        touches_slot0 = true;
        break;
      }
    }
    if (touches_slot0 && exact_head.on_slot0_decode_start(opts.prefix_cache)) {
      if (!capture_slot0_payload(exact_head_ckpt, exact_head.dpool_valid, err)) {
        exact_head.invalidate();
        return false;
      }
      exact_head.mark_ckpt_saved();
    }
    rd.r = R;
    size_t deepest = 0;
    for (size_t i = 0; i < R; ++i) {
      const size_t d_i = static_cast<size_t>(row_pos[i]) + 1;
      deepest = std::max(deepest, d_i);
      const int s = row_slots ? row_slots[i] : 0;
      if (s >= 0 && static_cast<size_t>(s) < slots.size()) {
        slots[s].dirty_pos = std::max(slots[s].dirty_pos, d_i);
      }
      if (s == 0) dirty_pos = std::max(dirty_pos, d_i);
    }
    const size_t bucket_cap = full_ctx_slot0 ? opts.pool_cap : slot_cap;
    rd.bucket = bucket_for(deepest, bucket_cap);
    rd.has_cand = false;
    rd.has_cblk = false;
    rd.kk = 0;
    rd.tree_k_alt = static_cast<uint8_t>(tree_k_alt);
    rd.tree_alt_row0 = static_cast<uint8_t>(tree_alt_row0);
    bool is_batched = false;
    if (row_slots && R >= 2) {
      const int s0 = row_slots[0];
      for (size_t i = 1; i < R; ++i) {
        if (row_slots[i] != s0) {
          is_batched = true;
          break;
        }
      }
    }
    rd.is_batched = is_batched;
    rd.decode_mode = decode_mode;
    const bool is_long_b1_v =
        (!is_batched && (rd.bucket >= 32768 || (rd.bucket >= 16384 && decode_mode == 1u)));
    if (greedy_argmax && !is_long_b1_v && effective_relax_margin(decode_mode, is_batched) > 0.0f &&
        rd.relax_drafts != 0 && pin_relax != nullptr) {
      for (size_t j = 0; j < R; ++j) {
        int32_t cand = -1;
        if ((relax_mask >> j) & 1ull) {
          if (tree_k_alt > 0) {
            if (j + 1 < tree_alt_row0) {
              cand = static_cast<int32_t>(row_ids[j + 1]);
            } else if (j >= tree_alt_row0 && j + 1 < R) {
              cand = static_cast<int32_t>(row_ids[j + 1]);
            }
          } else if (j + 1 < R) {
            const int s_cur = row_slots ? row_slots[j] : 0;
            const int s_nxt = row_slots ? row_slots[j + 1] : 0;
            if (s_cur == s_nxt) {
              cand = static_cast<int32_t>(row_ids[j + 1]);
            }
          }
        }
        pin_relax[j] = cand;
      }
      if (!upload(rd.relax_drafts, pin_relax, R * sizeof(int32_t), err)) return false;
    }

    // Kick off Layer 1 Engram fetch IMMEDIATELY into dedicated decode buffer pin_engram_dec[0]!
    const bool use_batch_eng = (batch_tails != nullptr);
    const size_t start_pos = use_batch_eng ? 0 : (static_cast<size_t>(row_pos[0]) - seq_base_off);
    bool job_in_flight = false;
    if (!cfg.engram_layers.empty() && cfg.engram_layers[0] > 0) {
      if (eng_dec_upload_armed[0]) {
        cudaEventSynchronize(eng_dec_upload_ev[0]);
        eng_dec_upload_armed[0] = false;
      }
      if (use_batch_eng) {
        kick_engram_batch_job(cfg.engram_layers[0], 0, batch_tails, row_pos, R, true);
      } else {
        kick_engram_job(cfg.engram_layers[0], 0, seq, seq_len, start_pos, R, true);
      }
      job_in_flight = true;
    }

    // Upload glue + inputs from pinned host memory (zero-stall async HtoD!)
    int64_t* hg = pin_glue;
    std::memset(hg, 0, kGlueCount * kRoundMaxRows * sizeof(int64_t));
    const int64_t rs = static_cast<int64_t>(ring_rows_per_slot());
    const int64_t raw = static_cast<int64_t>(kRawRows);
    const int64_t end_ext = static_cast<int64_t>(bucket_cap);
    for (size_t i = 0; i < R; ++i) {
      const int s = row_slots ? row_slots[i] : 0;
      const int64_t p = row_pos[i];
      const int64_t wb = static_cast<int64_t>(slot_wbase(s));
      const int64_t cb1 = static_cast<int64_t>(slot_cbase(s, 1));
      const int64_t cb2 = static_cast<int64_t>(slot_cbase(s, 2));
      const int64_t rb = static_cast<int64_t>(slot_raw_base(s));
      hg[kWbase * kRoundMaxRows + i] = wb;
      hg[kWslot * kRoundMaxRows + i] = wb + mod_pos(p, rs);
      hg[kCbase1 * kRoundMaxRows + i] = cb1;
      hg[kCtarget1 * kRoundMaxRows + i] = cb1 + p;
      hg[kGpos1 * kRoundMaxRows + i] = p;
      hg[kVis1 * kRoundMaxRows + i] = p + 1;
      const int64_t groups = div_floor(p, 2);
      const int64_t scratch2 =
          cb2 + (full_ctx_slot0 ? (div_floor(end_ext, 2) - 1) : static_cast<int64_t>(slot_cap / 2));
      hg[kCbase2 * kRoundMaxRows + i] = cb2;
      hg[kCtarget2 * kRoundMaxRows + i] = (mod_pos(p + 1, 2) == 0) ? (cb2 + groups) : scratch2;
      hg[kGpos2 * kRoundMaxRows + i] = groups * 2;
      hg[kVis2 * kRoundMaxRows + i] = div_floor(p + 1, 2);
      hg[kRslot * kRoundMaxRows + i] = rb + mod_pos(p, raw);
      hg[kGi * kRoundMaxRows + 2 * i] = rb + mod_pos(groups * 2, raw);
      hg[kGi * kRoundMaxRows + 2 * i + 1] = rb + mod_pos(groups * 2 + 1, raw);
      if (tree_k_alt > 0 && i >= tree_alt_row0) {
        const int64_t base_p = row_pos[0];
        const int64_t alt_ring_base = base_p + 10;
        const int64_t a = static_cast<int64_t>(i - tree_alt_row0);
        const int64_t cscratch1 = static_cast<int64_t>(slot_cap + 4);
        const int64_t cscratch2 = static_cast<int64_t>(slot_cap / 2 + 4);
        hg[kWslot * kRoundMaxRows + i] = wb + mod_pos(alt_ring_base + a, rs);
        hg[kCtarget1 * kRoundMaxRows + i] = cb1 + cscratch1 + a;
        hg[kCtarget2 * kRoundMaxRows + i] =
            (mod_pos(p + 1, 2) == 0) ? (cb2 + cscratch2 + a) : scratch2;
        hg[kRslot * kRoundMaxRows + i] = rb + mod_pos(alt_ring_base + a, raw);
        if (a == 0 && (base_p & 1) == 0) {
          hg[kGi * kRoundMaxRows + 2 * i] = rb + mod_pos(base_p, raw);
          hg[kGi * kRoundMaxRows + 2 * i + 1] = rb + mod_pos(alt_ring_base, raw);
        } else if (a == 1 && (base_p & 1) == 1) {
          hg[kGi * kRoundMaxRows + 2 * i] = rb + mod_pos(alt_ring_base, raw);
          hg[kGi * kRoundMaxRows + 2 * i + 1] = rb + mod_pos(alt_ring_base + 1, raw);
        } else {
          hg[kGi * kRoundMaxRows + 2 * i] = rb + mod_pos(alt_ring_base + a, raw);
          hg[kGi * kRoundMaxRows + 2 * i + 1] = rb + mod_pos(alt_ring_base + a, raw);
        }
      }
    }
    if (tree_k_alt > 0) {
      const int s0 = row_slots ? row_slots[0] : 0;
      pin_tree_meta[0] = row_pos[0];
      pin_tree_meta[1] = row_pos[0] + 10;
      pin_tree_meta[2] = static_cast<int64_t>(slot_wbase(s0));
      pin_tree_meta[3] = static_cast<int64_t>(slot_cbase(s0, 1));
      pin_tree_meta[4] = static_cast<int64_t>(slot_cbase(s0, 2));
      pin_tree_meta[5] = static_cast<int64_t>(slot_cap + 4);
      pin_tree_meta[6] = static_cast<int64_t>(slot_cap / 2 + 4);
      pin_tree_meta[7] = 0;
      if (!upload(rd.tree_meta, pin_tree_meta, 8 * sizeof(int64_t), err)) return false;
    }
    struct VrEngGuard {
      Impl* self;
      bool& inflight;
      ~VrEngGuard() {
        if (inflight) {
          std::string ign;
          self->wait_engram_job(ign);
          inflight = false;
        }
      }
    } vr_guard{this, job_in_flight};

    if (!upload(rd.glue, hg, kGlueCount * kRoundMaxRows * sizeof(int64_t), err)) return false;

    int64_t* in = pin_inputs;
    for (size_t i = 0; i < R; ++i) {
      in[i] = row_ids[i];
      in[R + i] = row_pos[i];
      in[2 * R + i] = 0;
      in[3 * R + i] = 0;
      in[4 * R + i] = end_ext;
    }
    if (!upload(rd.inputs, in, 5 * R * 8, err)) return false;
    rd.ids = rd.inputs;
    rd.pos = rd.inputs + R * 8;

    RoundCarry cy{rd.h, rd.h_alt, rd.pre, rd.pre_f, 0, {}, 0, false, false};

    int li = 0;
    uint32_t sn = 0;
    while (li < cfg.layers) {
      int end = li + 1;
      while (end < cfg.layers && !w.layers[end].engram_wkv.present()) ++end;

      if (w.layers[li].engram_wkv.present()) {
        const int eslot = cfg.engram_slot(li);
        if (eslot >= 0 && eslot < 2) {
          if (job_in_flight) {
            if (!wait_engram_job(err)) return false;
            job_in_flight = false;
          } else {
            if (eng_dec_upload_armed[eslot]) {
              cudaEventSynchronize(eng_dec_upload_ev[eslot]);
              eng_dec_upload_armed[eslot] = false;
            }
            const size_t need_elems = R * split.engram_rows(cfg);
            if (pin_engram_dec[eslot] && need_elems <= pin_engram_dec_elems) {
              size_t out_elems = 0;
              const bool ok =
                  use_batch_eng
                      ? engram.fetch_batch_rows_into(li, batch_tails, row_pos, R,
                                                     pin_engram_dec[eslot], pin_engram_dec_elems,
                                                     out_elems, err)
                      : engram.fetch_rows_into(li, seq, seq_len, start_pos, R,
                                               pin_engram_dec[eslot], pin_engram_dec_elems,
                                               out_elems, err);
              if (!ok) return false;
              eng_dec_out_elems[eslot] = out_elems;
              eng_dec_in_pin[eslot] = true;
            } else {
              const bool ok =
                  use_batch_eng
                      ? engram.fetch_batch_rows(li, batch_tails, row_pos, R, engram_dec_buf[eslot],
                                                err)
                      : engram.fetch_rows(li, seq, seq_len, start_pos, R, engram_dec_buf[eslot],
                                          err);
              if (!ok) return false;
              eng_dec_out_elems[eslot] = engram_dec_buf[eslot].size();
              eng_dec_in_pin[eslot] = false;
            }
          }
          const void* src_host = eng_dec_in_pin[eslot]
                                     ? static_cast<const void*>(pin_engram_dec[eslot])
                                     : static_cast<const void*>(engram_dec_buf[eslot].data());
          if (!upload(rd.e_in, src_host, eng_dec_out_elems[eslot] * 2, err)) return false;
          if (eng_dec_upload_ev[eslot]) {
            cudaEventRecord(eng_dec_upload_ev[eslot], stream);
            eng_dec_upload_armed[eslot] = true;
          }
        }
      }

      RoundGraphKey gkey{static_cast<uint32_t>(R), static_cast<uint64_t>(rd.bucket), sn,
                         greedy_argmax && (end == cfg.layers), rd.tree_k_alt, rd.tree_alt_row0,
                         rd.is_batched, rd.decode_mode};
      if (!run_round_stretch_graphed(gkey, cy, li, end, err)) return false;

      // Kick off the NEXT Engram layer's NVMe read while the GPU runs this stretch!
      if (end < cfg.layers && w.layers[end].engram_wkv.present()) {
        const int next_slot = cfg.engram_slot(end);
        if (next_slot >= 0 && next_slot < 2) {
          if (eng_dec_upload_armed[next_slot]) {
            cudaEventSynchronize(eng_dec_upload_ev[next_slot]);
            eng_dec_upload_armed[next_slot] = false;
          }
          if (use_batch_eng) {
            kick_engram_batch_job(end, next_slot, batch_tails, row_pos, R, true);
          } else {
            kick_engram_job(end, next_slot, seq, seq_len, start_pos, R, true);
          }
          job_in_flight = true;
        }
      }
      li = end;
      ++sn;
    }

    if (job_in_flight) {
      if (!wait_engram_job(err)) return false;
      job_in_flight = false;
    }

    // Eager absorb of verify rows into each row's per-slot DSpark draft pool
    // (for B=1 tree rounds, absorb only main branch rows 0..tree_alt_row0-1;
    // winning alt rows are absorbed by commit_alt_kv_local!)
    if (absorb_dpool && opts.use_dspark && w.dspark.present()) {
      const size_t absorb_rows =
          (rd.tree_k_alt > 0) ? static_cast<size_t>(rd.tree_alt_row0) : R;
      if (!drafter_absorb_batch(rd.taps, row_slots, row_pos, absorb_rows, err)) return false;
    } else if (!absorb_dpool) {
      for (size_t i = 0; i < R; ++i) {
        const int s = row_slots ? row_slots[i] : 0;
        invalidate_slot_dpool(s);
      }
    }
    return true;
  }

  bool verify_round(const int32_t* seq, size_t seq_len, const int64_t* row_ids,
                    const int64_t* row_pos, size_t R, std::string& err, size_t seq_base_off = 0,
                    int slot_id = 0, bool full_ctx_slot0 = true, bool absorb_dpool = true,
                    bool greedy_argmax = false, uint8_t decode_mode = 2u,
                    uint64_t relax_mask = 0ull) {
    int rslots[kRoundMaxRows];
    for (size_t i = 0; i < R && i < kRoundMaxRows; ++i) rslots[i] = slot_id;
    return verify_round_core(seq, seq_len, nullptr, rslots, row_ids, row_pos, R, full_ctx_slot0,
                             absorb_dpool, err, seq_base_off, greedy_argmax, 0, 0, decode_mode,
                             relax_mask);
  }

  // ==================== DSPARK DRAFTER PATH ====================

  bool drafter_main_keys(uint64_t taps, size_t n, std::string& err) {
    const size_t d = cfg.hidden, hd = cfg.head_dim;
    {
      uint64_t x = taps, out = dr.ay;
      size_t ldx = dr.taps_w, ldo = d;
      Exl3DType dt = Exl3DType::BF16;
      if (!grouped(n, &w.dspark.main_proj, &x, &ldx, &out, &ldo, &dt, 1, err)) return false;
    }
    if (!tri::rmsnorm(tctx(), dr.ay, d, w.dspark.main_norm, dr.ax, d, cfg.eps, n, d, err))
      return false;
    const size_t S = w.dspark.blocks.size();
    Dsv41Linear ls[kMaxDraftStages];
    uint64_t xs[kMaxDraftStages];
    size_t ldxs[kMaxDraftStages], ldos[kMaxDraftStages];
    Exl3DType dts[kMaxDraftStages];
    for (size_t j = 0; j < S; ++j) {
      ls[j] = w.dspark.blocks[j].wkv;
      xs[j] = dr.ax;
      ldxs[j] = d;
      ldos[j] = hd;
      dts[j] = Exl3DType::BF16;
    }
    return grouped(n, ls, xs, ldxs, dr.ak, ldos, dts, S, err);
  }

  bool drafter_absorb_slot(int slot_id, uint64_t taps, size_t n, size_t start, std::string& err) {
    if (n == 0) return true;
    const size_t keep = std::min(n, dpool.ring);
    const size_t first = start + n - keep;
    const size_t base = slot_dpool_wbase(slot_id);
    std::vector<int64_t> pos(keep), rows(keep);
    for (size_t r = 0; r < keep; ++r) {
      pos[r] = static_cast<int64_t>(first + r);
      rows[r] = static_cast<int64_t>(base + ((first + r) % dpool.ring));
    }
    if (!upload(dr.apos, pos.data(), keep * 8, err)) return false;
    if (!upload(dr.arows, rows.data(), keep * 8, err)) return false;
    if (!drafter_main_keys(taps + (n - keep) * dr.taps_w * 2, keep, err)) return false;
    const size_t total_rows = dpool.ring * static_cast<size_t>(max_slots);
    for (size_t j = 0; j < w.dspark.blocks.size(); ++j) {
      if (!tri::kv_norm_rope(tctx(), dr.ak[j], w.dspark.blocks[j].kv_norm, plain_rope.cos,
                             plain_rope.sin, dr.apos, dpool.rings[j], total_rows, dr.arows,
                             cfg.eps, true, cfg.rope_dim, dr.ao, keep, cfg.head_dim, err))
        return false;
    }
    if (slot_id >= 0 && static_cast<size_t>(slot_id) < slots.size()) {
      slots[slot_id].dpool.record_slot_absorb(first, start + n, static_cast<size_t>(cfg.window));
    }
    if (slot_id == 0) {
      dpool.absorbed = (!slots.empty() && slots[0].dpool.valid) ? slots[0].dpool.absorbed : 0;
    }
    return true;
  }

  bool drafter_absorb_batch(uint64_t taps, const int* row_slots, const int64_t* row_pos, size_t R,
                            std::string& err) {
    if (R == 0) return true;
    int64_t* pos = pin_dr_apos;
    int64_t* rows = pin_dr_arows;
    const int64_t dr_ring = static_cast<int64_t>(dpool.ring);
    for (size_t i = 0; i < R; ++i) {
      const int s = row_slots ? row_slots[i] : 0;
      const int64_t p = row_pos[i];
      pos[i] = p;
      rows[i] = static_cast<int64_t>(slot_dpool_wbase(s)) + mod_pos(p, dr_ring);
      if (s >= 0 && static_cast<size_t>(s) < slots.size() && p >= 0) {
        slots[s].dpool.record_batch_pos(static_cast<size_t>(p), static_cast<size_t>(cfg.window));
      }
      if (s == 0) {
        dpool.absorbed = (!slots.empty() && slots[0].dpool.valid) ? slots[0].dpool.absorbed : 0;
      }
    }
    if (!upload(dr.apos, pos, R * 8, err)) return false;
    if (!upload(dr.arows, rows, R * 8, err)) return false;
    auto run_body = [&]() -> bool {
      if (!drafter_main_keys(taps, R, err)) return false;
      const size_t total_rows = dpool.ring * static_cast<size_t>(max_slots);
      for (size_t j = 0; j < w.dspark.blocks.size(); ++j) {
        if (!tri::kv_norm_rope(tctx(), dr.ak[j], w.dspark.blocks[j].kv_norm, plain_rope.cos,
                               plain_rope.sin, dr.apos, dpool.rings[j], total_rows, dr.arows,
                               cfg.eps, true, cfg.rope_dim, dr.ao, R, cfg.head_dim, err))
          return false;
      }
      return true;
    };
    if (opts.use_graphs) {
      const auto key = std::make_pair(taps, static_cast<uint32_t>(R));
      auto it = absorb_graphs.find(key);
      if (it != absorb_graphs.end()) {
        if (cudaGraphLaunch(it->second, stream) != cudaSuccess) {
          err = "cudaGraphLaunch(absorb) failed";
          return false;
        }
        return true;
      }
      if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "cudaStreamBeginCapture(absorb) failed";
        return false;
      }
      if (!run_body()) {
        cudaGraph_t tmp = nullptr;
        cudaStreamEndCapture(stream, &tmp);
        if (tmp) cudaGraphDestroy(tmp);
        return false;
      }
      cudaGraph_t graph = nullptr;
      if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) {
        err = "cudaStreamEndCapture(absorb) failed";
        return false;
      }
      cudaGraphExec_t exec = nullptr;
      if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        err = "cudaGraphInstantiate(absorb) failed";
        return false;
      }
      cudaGraphDestroy(graph);
      absorb_graphs.emplace(key, exec);
      if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
        err = "cudaGraphLaunch(absorb first) failed";
        return false;
      }
      return true;
    }
    return run_body();
  }

  bool drafter_body(size_t N, size_t steps, std::string& err) {
    const size_t n = steps, R = N * n, d = cfg.hidden, hd = cfg.head_dim, rd_dim = cfg.rope_dim;
    const tri::Ctx t = tctx();
    if (!tri::embed_init(t, w.embed, dr.row(0), dr.h, dr.pre, R, d, cfg.hc, err)) return false;

    uint64_t h = dr.h, spare = dr.h_alt, pre = dr.pre, pre_f = dr.pre_f, pending = 0;
    const tri::Sink no_sink{};
    for (size_t j = 0; j < w.dspark.blocks.size(); ++j) {
      const auto& lay = w.dspark.blocks[j];
      {
        tri::Posted ps{pending, posted_world(), spare, pending != 0};
        uint64_t out_h = 0;
        if (!tri::hc_pre2(t, h, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], pre, lay.attn_norm,
                          cfg.eps, cfg.hc_eps, cfg.hc_iters, dr.x, dr.pre_a, dr.post, dr.comb,
                          dr.part, ps, no_sink, R, d, out_h, err))
          return false;
        if (pending != 0) {
          pending = 0;
          spare = h;
          h = out_h;
        }
      }
      // Drafter stage attention
      {
        const size_t hl = lay.wq_b.n / hd;
        const size_t hl_stride = std::max<size_t>(hl, 32);
        const uint64_t pos = dr.row(1);
        Dsv41Linear ls[2] = {lay.wq_a, lay.wkv};
        uint64_t outs[2] = {dr.qa, dr.ykv};
        size_t ldos[2] = {lay.wq_a.n, hd};
        Exl3DType dts[2] = {Exl3DType::BF16, Exl3DType::BF16};
        if (!w.is_native ||
            !native.linear_attn_in_batched(cu_stream(), ls, outs, ldos, dts, 2, dr.x, d, R)) {
          uint64_t xs[2] = {dr.x, dr.x};
          size_t ldxs[2] = {d, d};
          if (!grouped(R, ls, xs, ldxs, outs, ldos, dts, 2, err)) return false;
        }

        if (w.is_native) {
          if (hd <= 1024 && rd_dim <= 512) {
            if (launch_q_kv_norm_rope(dr.qa, lay.q_norm, dr.qr, lay.wq_a.n, dr.ykv, lay.kv_norm,
                                      plain_rope.cos, plain_rope.sin, pos, dpool.rings[j],
                                      dpool.ring * static_cast<size_t>(max_slots), dr.row(5),
                                      dr.kvb, hd, rd_dim, R, cfg.eps, cu_stream()) != 0) {
              err = "launch_q_kv_norm_rope(drafter) failed";
              return false;
            }
          } else {
            if (!tri::rmsnorm(t, dr.qa, lay.wq_a.n, lay.q_norm, dr.qr, lay.wq_a.n, cfg.eps, R,
                              lay.wq_a.n, err))
              return false;
            if (!tri::kv_norm_rope(t, dr.ykv, lay.kv_norm, plain_rope.cos, plain_rope.sin, pos,
                                   dpool.rings[j], dpool.ring * static_cast<size_t>(max_slots),
                                   dr.row(5), cfg.eps, true, rd_dim, dr.kvb, R, hd, err))
              return false;
          }
          Exl3RopeOut qrope{plain_rope.cos, plain_rope.sin, pos, static_cast<uint32_t>(hd),
                            static_cast<uint32_t>(rd_dim), true};
          if (!native.linear(cu_stream(), lay.wq_b, dr.qr, lay.wq_a.n, dr.q, hl_stride * hd,
                             Exl3DType::BF16, R, ch.ws_w, &qrope, err))
            return false;
        } else {
          tri::NormRot nrot = {lay.wq_b.suh, dr.xhq};
          if (!tri::rmsnorm_rot(t, dr.qa, lay.wq_a.n, lay.q_norm, cfg.eps, &nrot, 1, dr.qr,
                                lay.wq_a.n, R, lay.wq_a.n, err))
            return false;
          Exl3Call qc{};
          qc.layer = lay.wq_b;
          qc.x_dtype = Exl3DType::BF16;
          qc.xh = dr.xhq;
          qc.y = dr.q;
          qc.ldy = static_cast<int64_t>(lay.wq_b.n);
          qc.y_dtype = Exl3DType::BF16;
          qc.rope = {plain_rope.cos, plain_rope.sin, pos, static_cast<uint32_t>(hd),
                     static_cast<uint32_t>(rd_dim), true};
          if (!grouped_rotated(R, &qc, 1, err)) return false;
          if (!tri::kv_norm_rope(t, dr.ykv, lay.kv_norm, plain_rope.cos, plain_rope.sin, pos,
                                 dpool.rings[j], dpool.ring * static_cast<size_t>(max_slots),
                                 dr.row(5), cfg.eps, true, rd_dim, dr.kvb, R, hd, err))
            return false;
        }

        tri::AttnParams ap{};
        ap.q = dr.q;
        ap.out = dr.o;
        ap.rows = R;
        ap.h = hl;
        ap.h_stride = hl_stride;
        ap.hd = hd;
        ap.sink = lay.sink;
        ap.wsrc = dpool.rings[j];
        ap.wsrc_rows = dpool.ring;
        ap.wlo = dr.wlo;
        ap.ring = true;
        ap.comp.kind = tri::AttnComp::Kind::Bf16;
        ap.comp.codes = dr.kvb;
        ap.idx = dr.bidx;
        ap.n_idx = n;
        ap.pos = dr.row(2);
        ap.scale = attn_scale(hd);
        ap.window = cfg.window;
        ap.wbase = dr.row(3);
        ap.cbase = dr.row(4);
        ap.has_base = true;
        ap.ring_rows = dpool.ring;
        ap.pm = dr.pm_;
        ap.pl = dr.pl_;
        ap.po = dr.po_;
        if (!tri::sparse_attn(tctx(dr.max_rows), ap, err)) return false;
        if (w.is_native && rd_dim <= 512) {
          if (launch_rope_heads_bf16(dr.o, hl_stride, plain_rope.cos, plain_rope.sin, pos, R, hl,
                                     hd, rd_dim, true, cu_stream()) != 0) {
            err = "launch_rope_heads_bf16(dr.o) failed";
            return false;
          }
        } else if (!tri::rope_heads(t, dr.o, plain_rope.cos, plain_rope.sin, pos, rd_dim, true, R,
                                    hl, hd, err, hl_stride)) {
          return false;
        }

        const size_t uw = lay.groups * lay.wo_a[0].n;
        const size_t gw = hl * hd / lay.groups;
        if (w.is_native) {
          if (!native.linear_wo_a_batched(cu_stream(), lay.wo_a, lay.groups, dr.o, hl_stride * hd,
                                          gw, dr.u, uw, R)) {
            size_t col = 0;
            for (uint32_t g = 0; g < lay.groups; ++g) {
              if (!native.linear(cu_stream(), lay.wo_a[g], dr.o + g * gw * 2, hl_stride * hd,
                                 dr.u + col * 2, uw, Exl3DType::BF16, R, ch.ws_w, nullptr, err))
                return false;
              col += lay.wo_a[g].n;
            }
          }
          if (!native.linear(cu_stream(), lay.wo_b, dr.u, uw, dr.pa, lay.wo_b.n, Exl3DType::F32, R,
                             ch.ws_w, nullptr, err))
            return false;
        } else {
          Exl3Call wcalls[4]{};
          size_t col = 0, off = 0;
          for (uint32_t g = 0; g < lay.groups; ++g) {
            uint64_t cnt = 0;
            if (!counter_of(lay.wo_a[g], cnt, err)) return false;
            wcalls[g].layer = lay.wo_a[g];
            wcalls[g].x = dr.o + g * gw * 2;
            wcalls[g].ldx = static_cast<int64_t>(hl * hd);
            wcalls[g].x_dtype = Exl3DType::BF16;
            wcalls[g].xh = ch.gxh + off * 2;
            wcalls[g].y = dr.u + col * 2;
            wcalls[g].ldy = static_cast<int64_t>(uw);
            wcalls[g].y_dtype = Exl3DType::BF16;
            wcalls[g].counters = cnt;
            wcalls[g].rot = {lay.wo_b.suh, dr.xb, static_cast<int64_t>(lay.wo_b.k),
                             static_cast<uint32_t>(col), true};
            col += lay.wo_a[g].n;
            off += R * lay.wo_a[g].k;
          }
          if (!exl3.rot_many(cu_stream(), wcalls, lay.groups, R, true, err)) return false;
          if (!exl3.glinear(cu_stream(), wcalls, lay.groups, R, ch.gz, true, true, err)) return false;
          Exl3Call bcall{};
          bcall.layer = lay.wo_b;
          bcall.x_dtype = Exl3DType::BF16;
          bcall.xh = dr.xb;
          bcall.y = dr.pa;
          bcall.ldy = static_cast<int64_t>(lay.wo_b.n);
          bcall.y_dtype = Exl3DType::F32;
          if (!grouped_rotated(R, &bcall, 1, err)) return false;
        }
      }
      if (!reduce_sum_f32(dr.pa, dr.ga, R * d, err, true)) return false;
      pending = dr.ga;

      {
        tri::Posted ps{pending, posted_world(), spare, true};
        uint64_t out_h = 0;
        if (!tri::hc_pre2(t, h, lay.hc_ffn[0], lay.hc_ffn[1], lay.hc_ffn[2], dr.pre_a, lay.ffn_norm,
                          cfg.eps, cfg.hc_eps, cfg.hc_iters, dr.x, pre_f, dr.post, dr.comb, dr.part,
                          ps, no_sink, R, d, out_h, err))
          return false;
        pending = 0;
        spare = h;
        h = out_h;
      }
      // Drafter stage MoE (100% lossless w.r.t. target model; all drafts verified by exact target)
      {
        const size_t ne = lay.experts.count - 1;
        size_t kc = 0;
        static const float dr_oea_thresh = [] {
          float v = 0.48f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_DRAFT_OEA_THRESH")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const float dr_oea_rel = [] {
          float v = 0.18f;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_DRAFT_OEA_REL")) {
            char* end = nullptr;
            float parsed = std::strtof(e, &end);
            if (end && end != e && std::isfinite(parsed)) v = parsed;
          }
          return v;
        }();
        static const int dr_oea_min_k_raw = [] {
          int v = 2;
          if (const char* e = std::getenv("BLACKFOLD_DSV41_DRAFT_OEA_MIN_K")) {
            char* end = nullptr;
            long parsed = std::strtol(e, &end, 10);
            if (end && end != e) v = static_cast<int>(parsed);
          }
          return v;
        }();
        const int dr_oea_min_k =
            std::clamp(dr_oea_min_k_raw, 1, std::max(1, static_cast<int>(dr.topk)));
        static const bool dr_b1_oea_on = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_DRAFT_B1_OEA");
          return !e || e[0] != '0';
        }();
        static const bool dr_batch_oea_on = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_DRAFT_BATCH_OEA");
          return !e || e[0] != '0';
        }();
        const bool do_dr_oea = (((N == 1) && dr_b1_oea_on) || ((N > 1) && dr_batch_oea_on)) &&
                               lay.experts.is_native &&
                               ((dr_oea_thresh > 0.0f && dr_oea_thresh < 1.0f) ||
                                (dr_oea_rel > 0.0f && dr_oea_rel < 1.0f)) &&
                               dr_oea_min_k < static_cast<int>(dr.topk);
        if (!do_dr_oea && (R == 5 || R == 10)) {
          if (!tri::rowmm_gate(t, dr.x, d, lay.gate_w, dr.gl, R, d, ne, kc, err)) return false;
          if (!tri::route(t, dr.gl, kc, lay.gate_b, dr.topk, cfg.routed_scaling, ne, dr.pick, dr.mw,
                          R, ne, dr.slots_moe, err))
            return false;
        } else if (w.is_native && R <= 48 &&
                   native.bf16_tc_gemm_f32(cu_stream(), dr.x, d, dr.gate_f[j], dr.gl, R, ne, d)) {
          if (launch_dsv41_route_topk_oea(
                  dr.gl, lay.gate_b, dr.pick, dr.mw, R, ne, dr.topk, dr.slots_moe,
                  static_cast<int32_t>(ne), cfg.routed_scaling,
                  do_dr_oea ? dr_oea_min_k : static_cast<int>(dr.topk),
                  do_dr_oea ? dr_oea_thresh : 0.0f, do_dr_oea, cu_stream(), 0ull, 0ull,
                  do_dr_oea ? dr_oea_rel : 0.0f) != 0) {
            err = "launch_dsv41_route_topk_oea(drafter-tc) failed";
            return false;
          }
        } else {
          if (!blas_bf16_xwT_f32(dr.x, dr.gate_f[j], dr.gl, R, d, ne, ne, err)) return false;
          if (ne <= 512 && dr.topk <= 16) {
            if (launch_dsv41_route_topk_oea(
                    dr.gl, lay.gate_b, dr.pick, dr.mw, R, ne, dr.topk, dr.slots_moe,
                    static_cast<int32_t>(ne), cfg.routed_scaling,
                    do_dr_oea ? dr_oea_min_k : static_cast<int>(dr.topk),
                    do_dr_oea ? dr_oea_thresh : 0.0f, do_dr_oea, cu_stream(), 0ull, 0ull,
                    do_dr_oea ? dr_oea_rel : 0.0f) != 0) {
              err = "launch_dsv41_route_topk_oea(drafter) failed";
              return false;
            }
          } else if (!tri::route(t, dr.gl, 0, lay.gate_b, dr.topk, cfg.routed_scaling, ne, dr.pick,
                                 dr.mw, R, ne, dr.slots_moe, err)) {
            return false;
          }
        }
        if (lay.experts.is_native) {
          static const float dr_singleton_rel = [] {
            float v = 0.50f;  // Lossless w.r.t. target model; speeds up batched DSpark drafter MoE
            if (const char* e = std::getenv("BLACKFOLD_DSV41_DRAFT_SINGLETON_REL")) {
              char* end = nullptr;
              float p = std::strtof(e, &end);
              if (end && end != e && std::isfinite(p)) v = p;
            }
            return v;
          }();
          if (N >= 2 && dr_singleton_rel > 0.0f && R >= 2 && ne <= 512 && dr.topk <= 16) {
            if (launch_dsv41_prune_singleton_experts(
                    dr.pick, dr.mw, R, dr.slots_moe, dr.topk, ne, dr_singleton_rel, true,
                    cu_stream()) != 0) {
              err = "launch_dsv41_prune_singleton_experts(drafter) failed";
              return false;
            }
          }
          if (!native.experts(cu_stream(), lay.experts, dr.x, d, dr.pick, dr.mw, dr.pm,
                              native_dr_moe_scratch, R, dr.slots_moe, cfg.swiglu_limit, err,
                              ch.ws_w))
            return false;
        } else {
          if (!exl3.experts_decode(cu_stream(), lay.experts, dr.xsd, dr.x, d, dr.pick, dr.mw, dr.pm,
                                   R, cfg.swiglu_limit, err))
            return false;
        }
      }
      if (!reduce_sum_f32(dr.pm, dr.gm, R * d, err, true)) return false;
      pending = dr.gm;
      std::swap(pre, pre_f);
    }

    if (!tri::hc_post(t, dr.gm, h, dr.post, dr.comb, h, posted_world(), R, d, err)) return false;
    if (!tri::collapse(t, h, pre, dr.xc, R, d, err)) return false;
    if (!tri::rmsnorm(t, dr.xc, d, w.dspark.norm, dr.xn, d, cfg.eps, R, d, err)) return false;
    const size_t head_block = (steps < n) ? steps : n;
    const size_t head_rows = N * head_block;
    uint64_t head_x = dr.xn;
    if (steps < n && N > 1) {
      // Compact active [s, 0..steps) rows into dr.ay so lm_head runs on N*steps (<=40 FP8)
      // instead of N*dr.n (120 BF16), cutting C4/C8 draft lm_head latency by >2x!
      for (size_t s = 0; s < N; ++s) {
        launch_copy_rows(dr.xn + s * n * d * 2, d * 2, dr.ay + s * steps * d * 2, d * 2, d * 2,
                         steps, cu_stream());
      }
      head_x = dr.ay;
    }
    {
      // 4.5-bpw MXFP4 head_draft (93 MB vs 170 MB FP8 w.head) for 100%-lossless DSpark drafting.
      static const bool draft_head_fp4_b1 = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_DRAFT_HEAD_FP4_B1");
        return !e || e[0] != '0';
      }();
      const bool use_head_draft =
          head_draft.present() && ((N > 1) || (N == 1 && draft_head_fp4_b1));
      const Dsv41Linear& head_lin =
          (head_rows > 64 && head_bf16.present()) ? head_bf16
                                                  : (use_head_draft ? head_draft : w.head);
      uint64_t x = head_x, out = dr.local;
      size_t ldx = d, ldo = head_lin.n;
      Exl3DType dt = Exl3DType::F32;
      if (!grouped(head_rows, &head_lin, &x, &ldx, &out, &ldo, &dt, 1, err)) return false;
    }

    static const bool dr_spec_tree_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_TREE");
      return e && e[0] == '1';
    }();
    const size_t ts = steps + 1;
    for (size_t i = 0; i < steps; ++i) {
      if (!dr.mk.local_best(t, dr.local, dr.out, ts, N, head_block, i, dr.msc, err)) return false;
      if (dr.mk.split) {
        if (!gather_f32(dr.msc.send, dr.mg, N * 4, err)) return false;
        if (dr_spec_tree_on && N == 1 && i == 0 && dr.tree_s1) {
          cudaMemcpyAsync(reinterpret_cast<void*>(dr.tree_s1),
                          reinterpret_cast<const void*>(dr.mg), split.world * 4 * 4,
                          cudaMemcpyDeviceToDevice, stream);
        }
        if (!dr.mk.pick(t, dr.mg, dr.out, ts, N, i, err)) return false;
      } else if (dr_spec_tree_on && N == 1 && i == 0 && dr.tree_s1) {
        cudaMemcpyAsync(reinterpret_cast<void*>(dr.tree_s1),
                        reinterpret_cast<const void*>(dr.msc.send), 4 * 4,
                        cudaMemcpyDeviceToDevice, stream);
      }
    }
    // Wave AL: Fused CUDA-graphed 2nd-best alt_1 + (s1, s2) extraction for B=1 speculative tree!
    // Skip completely when BLACKFOLD_DSV41_SPEC_TREE=0 to save ~0.25 ms/round on B=1 draft_pass.
    if (dr_spec_tree_on && N == 1 && steps >= 1 && dr.tree_s1 && dr.tree_alt_out) {
      cudaMemcpyAsync(reinterpret_cast<void*>(dr.tree_alt_out),
                      reinterpret_cast<const void*>(dr.out), 8, cudaMemcpyDeviceToDevice, stream);
      if (launch_mask_logit_dev_f32(dr.local, dr.mk.n_cols, split.rank, dr.out + 8,
                                    dr.tree_saved_logit, 0, cu_stream()) != 0) {
        err = "launch_mask_logit_dev_f32(mask) failed";
        return false;
      }
      if (!dr.mk.local_best(t, dr.local, dr.tree_alt_out, 2, 1, head_block, 0, dr.msc, err))
        return false;
      if (dr.mk.split) {
        if (!gather_f32(dr.msc.send, dr.tree_s2, 4, err)) return false;
        if (!dr.mk.pick(t, dr.tree_s2, dr.tree_alt_out, 2, 1, 0, err)) return false;
      } else {
        cudaMemcpyAsync(reinterpret_cast<void*>(dr.tree_s2),
                        reinterpret_cast<const void*>(dr.msc.send), 4 * 4,
                        cudaMemcpyDeviceToDevice, stream);
      }
      if (launch_mask_logit_dev_f32(dr.local, dr.mk.n_cols, split.rank, dr.out + 8,
                                    dr.tree_saved_logit, 1, cu_stream()) != 0) {
        err = "launch_mask_logit_dev_f32(restore) failed";
        return false;
      }
    }

    const size_t mrank = cfg.markov_rank;
    if (launch_dsv41_draft_conf_dot_bf16(dr.xc, w.dspark.markov_embed, dr.out, dr.confw, dr.conf,
                                         N, steps, n, ts, d, mrank, cu_stream()) != 0) {
      err = "launch_dsv41_draft_conf_dot_bf16 failed";
      return false;
    }
    return true;
  }

  bool draft_pass(int slot_id, int64_t token, int64_t q0, size_t steps,
                  int64_t out_drafts[kMaxDraftBlock], float out_confs[kMaxDraftBlock],
                  bool readback_host, std::string& err, int64_t* out_alt1 = nullptr,
                  float* out_s1 = nullptr, float* out_s2 = nullptr) {
    if (steps == 0 || steps > dr.n || steps > kMaxDraftBlock || steps > dr.max_rows) {
      err = "invalid draft_pass steps";
      return false;
    }
    const size_t N = 1, n = steps, R = n;
    int64_t* hv = pin_dr_hv;
    int64_t* hb = pin_dr_hb;
    std::memset(hv, 0, 6 * dr.max_rows * sizeof(int64_t));
    for (size_t i = 0; i < R * n; ++i) hb[i] = -1;
    const int64_t wbase = static_cast<int64_t>(slot_dpool_wbase(slot_id));
    for (size_t j = 0; j < n; ++j) {
      hv[0 * dr.max_rows + j] = (j == 0) ? token : dr.noise;
      hv[1 * dr.max_rows + j] = q0 + static_cast<int64_t>(j);
      hv[2 * dr.max_rows + j] = q0 - 1;
      hv[3 * dr.max_rows + j] = wbase;
      hv[4 * dr.max_rows + j] = 0;
      hv[5 * dr.max_rows + j] = -1;
      for (size_t k = 0; k < n; ++k) hb[j * n + k] = static_cast<int64_t>(k);
    }
    if (!upload(dr.rows, hv, 6 * dr.max_rows * 8, err)) return false;
    if (!upload(dr.bidx, hb, R * n * 8, err)) return false;
    const size_t ts = steps + 1;
    int64_t* ho = pin_dr_ho;
    std::memset(ho, 0, ts * sizeof(int64_t));
    ho[0] = token;
    if (!upload(dr.out, ho, ts * 8, err)) return false;

    if (opts.use_graphs) {
      DraftGraphKey key{static_cast<uint32_t>(N), static_cast<uint32_t>(steps)};
      auto it = draft_graphs.find(key);
      if (it != draft_graphs.end()) {
        if (cudaGraphLaunch(it->second, stream) != cudaSuccess) {
          err = "cudaGraphLaunch(draft) failed";
          return false;
        }
      } else {
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
          err = "cudaStreamBeginCapture(draft) failed";
          return false;
        }
        if (!drafter_body(N, steps, err)) {
          cudaGraph_t tmp = nullptr;
          cudaStreamEndCapture(stream, &tmp);
          if (tmp) cudaGraphDestroy(tmp);
          return false;
        }
        cudaGraph_t graph = nullptr;
        if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) {
          err = "cudaStreamEndCapture(draft) failed";
          return false;
        }
        cudaGraphExec_t exec = nullptr;
        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
          cudaGraphDestroy(graph);
          err = "cudaGraphInstantiate(draft) failed";
          return false;
        }
        cudaGraphDestroy(graph);
        draft_graphs.emplace(key, exec);
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
          err = "cudaGraphLaunch(draft first) failed";
          return false;
        }
      }
    } else {
      if (!drafter_body(N, steps, err)) return false;
    }

    if (!readback_host) return true;
    cudaError_t ce1 = cudaMemcpyAsync(ho, reinterpret_cast<const void*>(dr.out), ts * 8,
                                      cudaMemcpyDeviceToHost, stream);
    cudaError_t ce2 = cudaMemcpyAsync(pin_dr_conf, reinterpret_cast<const void*>(dr.conf), steps * 4,
                                      cudaMemcpyDeviceToHost, stream);
    const bool want_alt = (out_alt1 != nullptr && out_s1 != nullptr && out_s2 != nullptr &&
                           dr.tree_s1 != 0 && dr.tree_alt_out != 0);
    const size_t sc_floats = split.world * 4;
    cudaError_t ce_a = cudaSuccess, ce_s1 = cudaSuccess, ce_s2 = cudaSuccess;
    if (want_alt) {
      ce_a = cudaMemcpyAsync(ho + ts, reinterpret_cast<const void*>(dr.tree_alt_out + 8), 8,
                             cudaMemcpyDeviceToHost, stream);
      ce_s1 = cudaMemcpyAsync(pin_dr_scores, reinterpret_cast<const void*>(dr.tree_s1),
                              sc_floats * 4, cudaMemcpyDeviceToHost, stream);
      ce_s2 = cudaMemcpyAsync(pin_dr_scores + sc_floats, reinterpret_cast<const void*>(dr.tree_s2),
                              sc_floats * 4, cudaMemcpyDeviceToHost, stream);
    }
    cudaError_t ce3 = cudaStreamSynchronize(stream);
    if (ce1 != cudaSuccess || ce2 != cudaSuccess || ce3 != cudaSuccess || ce_a != cudaSuccess ||
        ce_s1 != cudaSuccess || ce_s2 != cudaSuccess) {
      err = std::string("cudaMemcpyAsync(draft out) failed: ce1=") + cudaGetErrorString(ce1) +
            " ce2=" + cudaGetErrorString(ce2) + " ce3=" + cudaGetErrorString(ce3);
      return false;
    }
    for (size_t j = 0; j < steps; ++j) {
      out_drafts[j] = ho[1 + j];
      out_confs[j] = pin_dr_conf[j];
    }
    if (want_alt) {
      *out_alt1 = ho[ts];
      float best1 = -1e38f, best2 = -1e38f;
      for (size_t w_i = 0; w_i < split.world; ++w_i) {
        if (w_i == 0 || pin_dr_scores[w_i * 4] > best1) best1 = pin_dr_scores[w_i * 4];
        if (w_i == 0 || pin_dr_scores[sc_floats + w_i * 4] > best2)
          best2 = pin_dr_scores[sc_floats + w_i * 4];
      }
      *out_s1 = best1;
      *out_s2 = best2;
    }
    return true;
  }

  bool commit_alt_kv_local(int slot_id, int64_t base_pos, size_t accepted_alt, size_t alt_row0,
                           bool absorb_dpool, std::string& err) {
    if (accepted_alt == 0 || accepted_alt > 2) return true;
    if (launch_dsv41_commit_alt_kv(
            rd.alt_commit_layers, static_cast<size_t>(cfg.layers), accepted_alt, base_pos,
            base_pos + 10, static_cast<int64_t>(slot_wbase(slot_id)),
            static_cast<int64_t>(ring_rows_per_slot()),
            static_cast<int64_t>(slot_cbase(slot_id, 1)),
            static_cast<int64_t>(slot_cbase(slot_id, 2)), static_cast<int64_t>(slot_cap + 4),
            static_cast<int64_t>(slot_cap / 2 + 4), static_cast<int64_t>(slot_raw_base(slot_id)),
            static_cast<int64_t>(kRawRows), static_cast<size_t>(cfg.head_dim),
            static_cast<size_t>(cfg.index_head_dim), cu_stream()) != 0) {
      err = "launch_dsv41_commit_alt_kv failed";
      return false;
    }
    if (absorb_dpool && opts.use_dspark && w.dspark.present()) {
      int rslots[2] = {slot_id, slot_id};
      int64_t rpos[2] = {base_pos + 1, base_pos + 2};
      const uint64_t alt_taps = rd.taps + alt_row0 * dr.taps_w * 2;
      if (!drafter_absorb_batch(alt_taps, rslots, rpos, accepted_alt, err)) return false;
    }
    return true;
  }

  bool draft_pass_batch(const int* slot_ids, const int64_t* tokens, const int64_t* q0s, size_t N,
                        size_t steps, int64_t* out_drafts, float* out_confs, bool readback_host,
                        std::string& err) {
    if (N == 0 || N > kMaxDraftBatch || steps == 0 || steps > dr.n || steps > kMaxDraftBlock ||
        N * steps > dr.max_rows) {
      err = "invalid draft_pass_batch arguments";
      return false;
    }
    if (N == 1 || dspark_batch_disabled) {
      for (size_t s = 0; s < N; ++s) {
        int64_t td[kMaxDraftBlock]{};
        float tc[kMaxDraftBlock]{};
        if (!draft_pass(slot_ids[s], tokens[s], q0s[s], steps, td, tc, readback_host, err))
          return false;
        if (readback_host) {
          for (size_t j = 0; j < steps; ++j) {
            out_drafts[s * kMaxDraftBlock + j] = td[j];
            out_confs[s * kMaxDraftBlock + j] = tc[j];
          }
        }
      }
      return true;
    }

    const size_t n = steps, R = N * n;
    int64_t* hv = pin_dr_hv;
    int64_t* hb = pin_dr_hb;
    std::memset(hv, 0, 6 * dr.max_rows * sizeof(int64_t));
    for (size_t i = 0; i < R * n; ++i) hb[i] = -1;
    for (size_t s = 0; s < N; ++s) {
      const int64_t wbase = static_cast<int64_t>(slot_dpool_wbase(slot_ids[s]));
      for (size_t j = 0; j < n; ++j) {
        const size_t r = s * n + j;
        hv[0 * dr.max_rows + r] = (j == 0) ? tokens[s] : dr.noise;
        hv[1 * dr.max_rows + r] = q0s[s] + static_cast<int64_t>(j);
        hv[2 * dr.max_rows + r] = q0s[s] - 1;
        hv[3 * dr.max_rows + r] = wbase;
        hv[4 * dr.max_rows + r] = 0;
        hv[5 * dr.max_rows + r] = -1;
        for (size_t k = 0; k < n; ++k) hb[r * n + k] = static_cast<int64_t>(s * n + k);
      }
    }
    if (!upload(dr.rows, hv, 6 * dr.max_rows * 8, err)) return false;
    if (!upload(dr.bidx, hb, R * n * 8, err)) return false;
    const size_t ts = steps + 1;
    int64_t* ho = pin_dr_ho;
    std::memset(ho, 0, N * ts * sizeof(int64_t));
    for (size_t s = 0; s < N; ++s) ho[s * ts] = tokens[s];
    if (!upload(dr.out, ho, N * ts * 8, err)) return false;

    bool batch_ran = false;
    if (opts.use_graphs) {
      DraftGraphKey key{static_cast<uint32_t>(N), static_cast<uint32_t>(steps)};
      auto it = draft_graphs.find(key);
      if (it != draft_graphs.end()) {
        if (cudaGraphLaunch(it->second, stream) != cudaSuccess) {
          err = "cudaGraphLaunch(draft_batch) failed";
          return false;
        }
        batch_ran = true;
      } else {
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
          err = "cudaStreamBeginCapture(draft_batch) failed";
          return false;
        }
        std::string cap_err;
        if (!drafter_body(N, steps, cap_err)) {
          cudaGraph_t tmp = nullptr;
          cudaStreamEndCapture(stream, &tmp);
          if (tmp) cudaGraphDestroy(tmp);
          dspark_batch_disabled = true;
          if (split.rank == 0) {
            std::fprintf(stderr,
                         "blackfold-dsv41: batched DSpark N=%zu unavailable (%s); falling back to "
                         "per-slot graphed DSpark\n",
                         N, cap_err.c_str());
          }
          return draft_pass_batch(slot_ids, tokens, q0s, N, steps, out_drafts, out_confs,
                                  readback_host, err);
        }
        cudaGraph_t graph = nullptr;
        if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) {
          err = "cudaStreamEndCapture(draft_batch) failed";
          return false;
        }
        cudaGraphExec_t exec = nullptr;
        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
          cudaGraphDestroy(graph);
          err = "cudaGraphInstantiate(draft_batch) failed";
          return false;
        }
        cudaGraphDestroy(graph);
        draft_graphs.emplace(key, exec);
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
          err = "cudaGraphLaunch(draft_batch first) failed";
          return false;
        }
        batch_ran = true;
      }
    } else {
      std::string cap_err;
      if (!drafter_body(N, steps, cap_err)) {
        dspark_batch_disabled = true;
        return draft_pass_batch(slot_ids, tokens, q0s, N, steps, out_drafts, out_confs,
                                readback_host, err);
      }
      batch_ran = true;
    }

    if (!batch_ran || !readback_host) return true;
    cudaError_t ce1 = cudaMemcpyAsync(ho, reinterpret_cast<const void*>(dr.out), N * ts * 8,
                                      cudaMemcpyDeviceToHost, stream);
    cudaError_t ce2 = cudaMemcpyAsync(pin_dr_conf, reinterpret_cast<const void*>(dr.conf),
                                      N * steps * 4, cudaMemcpyDeviceToHost, stream);
    cudaError_t ce3 = cudaStreamSynchronize(stream);
    if (ce1 != cudaSuccess || ce2 != cudaSuccess || ce3 != cudaSuccess) {
      err = std::string("cudaMemcpyAsync(draft_batch out) failed: ce1=") +
            cudaGetErrorString(ce1) + " ce2=" + cudaGetErrorString(ce2) +
            " ce3=" + cudaGetErrorString(ce3);
      return false;
    }
    for (size_t s = 0; s < N; ++s) {
      for (size_t j = 0; j < steps; ++j) {
        out_drafts[s * kMaxDraftBlock + j] = ho[s * ts + 1 + j];
        out_confs[s * kMaxDraftBlock + j] = pin_dr_conf[s * steps + j];
      }
    }
    return true;
  }

  // ==================== SAMPLING & GENERATION ====================

  int32_t sample_logits_host(const float* logits, const Dsv41GenerateParams& p,
                             std::mt19937_64& rng) const {
    const int V = cfg.vocab;
    if (p.temperature <= 1e-5f) {
      int best = 0;
      float best_v = logits[0];
      for (int i = 1; i < V; ++i) {
        if (logits[i] > best_v) {
          best_v = logits[i];
          best = i;
        }
      }
      return best;
    }
    const float inv_t = 1.0f / p.temperature;
    float max_v = logits[0];
    for (int i = 1; i < V; ++i)
      if (logits[i] > max_v) max_v = logits[i];

    std::vector<std::pair<float, int>> cand;
    cand.reserve(256);
    float sum = 0.0f;
    for (int i = 0; i < V; ++i) {
      float z = (logits[i] - max_v) * inv_t;
      if (z > -20.0f) {
        float w_val = std::exp(z);
        sum += w_val;
        cand.emplace_back(w_val, i);
      }
    }
    if (cand.empty()) return 0;
    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    if (p.top_k > 0 && static_cast<size_t>(p.top_k) < cand.size()) cand.resize(p.top_k);
    float keep_sum = 0.0f;
    size_t keep_n = 0;
    const float cutoff = p.top_p * sum;
    for (; keep_n < cand.size(); ++keep_n) {
      keep_sum += cand[keep_n].first;
      if (keep_sum >= cutoff) {
        ++keep_n;
        break;
      }
    }
    cand.resize(std::max<size_t>(1, keep_n));
    std::uniform_real_distribution<float> dist(0.0f, keep_sum);
    float r = dist(rng);
    float acc = 0.0f;
    for (const auto& [prob, idx] : cand) {
      acc += prob;
      if (acc >= r) return idx;
    }
    return cand.back().second;
  }

  bool is_stop_token(int32_t tok, const Dsv41GenerateParams& p) const {
    if (p.ignore_eos) return false;
    if (tok == static_cast<int32_t>(cfg.eos)) return true;
    for (int32_t s : p.stop_token_ids)
      if (tok == s) return true;
    return false;
  }

  bool send_fill_mm_cmd(const std::vector<int32_t>& seq,
                        const std::vector<Dsv41ImageSpan>& spans, const FillPlan& plan,
                        std::string& err) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdFillPromptMm);
    buf.put<uint32_t>(plan.mode);
    buf.put<uint32_t>(plan.resume_pos);
    buf.put<uint32_t>(plan.ckpt_slot);
    buf.put<uint32_t>(plan.split_pos);
    buf.put<uint32_t>(plan.split_slot);
    buf.put<uint32_t>(plan.end_pos);
    buf.put<uint32_t>(plan.end_slot);
    buf.put<uint32_t>(static_cast<uint32_t>(seq.size()));
    buf.put_bytes(seq.data(), seq.size() * sizeof(int32_t));
    buf.put<uint32_t>(static_cast<uint32_t>(spans.size()));
    for (const auto& sp : spans) {
      buf.put<uint32_t>(sp.start);
      buf.put<uint32_t>(sp.num_tokens);
      const size_t need = static_cast<size_t>(sp.num_tokens) * static_cast<size_t>(cfg.hidden);
      if (sp.embeds_bf16.size() != need) {
        err = "dsv41 multimodal span embedding size mismatch";
        return false;
      }
      buf.put_bytes(sp.embeds_bf16.data(), need * sizeof(uint16_t));
    }
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_fill_cmd(const std::vector<int32_t>& seq, const FillPlan& plan, std::string& err) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdFillPrompt);
    buf.put<uint32_t>(plan.mode);
    buf.put<uint32_t>(plan.resume_pos);
    buf.put<uint32_t>(plan.ckpt_slot);
    buf.put<uint32_t>(plan.split_pos);
    buf.put<uint32_t>(plan.split_slot);
    buf.put<uint32_t>(plan.end_pos);
    buf.put<uint32_t>(plan.end_slot);
    buf.put<uint32_t>(static_cast<uint32_t>(seq.size()));
    buf.put_bytes(seq.data(), seq.size() * sizeof(int32_t));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_verify_cmd(const std::vector<int32_t>& seq, const int64_t* rids, const int64_t* rpos,
                       size_t R, std::string& err) {
    // Only send the tiny Engram lookback window [win_off .. seq.size()) (~80 bytes instead of
    // sending the entire 32K..1M token history over TCP on every decode round!).
    const size_t base_pos = static_cast<size_t>(rpos[0]);
    const size_t lookback = static_cast<size_t>(std::max(1, cfg.engram_ngram));
    const size_t win_off = (base_pos > lookback) ? (base_pos - lookback) : 0;
    const size_t win_len = seq.size() - win_off;
    ByteBuf buf;
    buf.put<uint32_t>(kCmdVerifyRound);
    buf.put<uint32_t>(static_cast<uint32_t>(win_len));
    buf.put<uint32_t>(static_cast<uint32_t>(R));
    buf.put<uint64_t>(static_cast<uint64_t>(win_off));
    buf.put_bytes(seq.data() + win_off, win_len * sizeof(int32_t));
    buf.put_bytes(rids, R * sizeof(int64_t));
    buf.put_bytes(rpos, R * sizeof(int64_t));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_draft_cmd(int slot_id, int64_t token, int64_t q0, size_t steps, std::string& err) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdDraftPass);
    buf.put<int32_t>(slot_id);
    buf.put<int64_t>(token);
    buf.put<int64_t>(q0);
    buf.put<uint32_t>(static_cast<uint32_t>(steps));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_draft_batch_cmd(const int* slot_ids, const int64_t* tokens, const int64_t* q0s,
                            size_t N, size_t steps, std::string& err) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdDraftBatch);
    buf.put<uint32_t>(static_cast<uint32_t>(N));
    buf.put<uint32_t>(static_cast<uint32_t>(steps));
    buf.put_bytes(slot_ids, N * sizeof(int));
    buf.put_bytes(tokens, N * sizeof(int64_t));
    buf.put_bytes(q0s, N * sizeof(int64_t));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_batch_spec_verify_cmd(const int* rslots, const int64_t* rids, const int64_t* rpos,
                                  const int32_t* tails, size_t R, bool absorb_dpool,
                                  bool greedy_argmax, std::string& err, uint8_t decode_mode = 2u,
                                  uint64_t relax_mask = 0ull) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdBatchSpecVerify);
    buf.put<uint32_t>(static_cast<uint32_t>(R));
    buf.put<uint32_t>((absorb_dpool ? 1u : 0u) | (greedy_argmax ? 2u : 0u) |
                      (static_cast<uint32_t>(decode_mode & 3u) << 2));
    buf.put<uint64_t>(relax_mask);
    buf.put_bytes(rslots, R * sizeof(int));
    buf.put_bytes(rids, R * sizeof(int64_t));
    buf.put_bytes(rpos, R * sizeof(int64_t));
    buf.put_bytes(tails, R * static_cast<size_t>(cfg.engram_ngram) * sizeof(int32_t));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_eval_prompt_logprobs_cmd(const std::vector<int32_t>& tokens, std::string& err) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdEvalPromptLogprobs);
    buf.put<uint32_t>(static_cast<uint32_t>(tokens.size()));
    buf.put_bytes(tokens.data(), tokens.size() * sizeof(int32_t));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_dump_hiddens_cmd(const std::vector<int32_t>& seq, std::string& err) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdDumpHiddens);
    buf.put<uint32_t>(static_cast<uint32_t>(seq.size()));
    buf.put_bytes(seq.data(), seq.size() * sizeof(int32_t));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_begin_prefill_slot_cmd(int slot_id, const FillPlan& plan, bool clear_dpool,
                                   uint32_t first_n, const std::vector<int32_t>& seq,
                                   std::string& err) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdBeginPrefillSlot);
    buf.put<int32_t>(slot_id);
    buf.put<uint32_t>(plan.mode);
    buf.put<uint32_t>(plan.resume_pos);
    buf.put<uint32_t>(plan.ckpt_slot);
    buf.put<uint32_t>(plan.split_pos);
    buf.put<uint32_t>(plan.split_slot);
    buf.put<uint32_t>(plan.end_pos);
    buf.put<uint32_t>(plan.end_slot);
    buf.put<uint32_t>(clear_dpool ? 1u : 0u);
    buf.put<uint32_t>(first_n);
    buf.put<uint32_t>(static_cast<uint32_t>(seq.size()));
    buf.put_bytes(seq.data(), seq.size() * sizeof(int32_t));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_step_prefill_slot_cmd(int slot_id, size_t start, size_t n, size_t replay,
                                  bool save_split, uint32_t split_slot, bool save_end,
                                  uint32_t end_slot, bool absorb_dpool, bool use_fast_tail,
                                  size_t next_start, size_t next_n, std::string& err) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdStepPrefillSlot);
    buf.put<int32_t>(slot_id);
    buf.put<uint32_t>(static_cast<uint32_t>(start));
    buf.put<uint32_t>(static_cast<uint32_t>(n));
    buf.put<uint32_t>(static_cast<uint32_t>(replay));
    uint32_t flags = (save_split ? 1u : 0u) | (save_end ? 2u : 0u) | (absorb_dpool ? 4u : 0u) |
                     (use_fast_tail ? 8u : 0u);
    buf.put<uint32_t>(flags);
    buf.put<uint32_t>(split_slot);
    buf.put<uint32_t>(end_slot);
    buf.put<uint32_t>(static_cast<uint32_t>(next_start));
    buf.put<uint32_t>(static_cast<uint32_t>(next_n));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_prefill_short_batch_cmd(const std::vector<int>& slot_ids,
                                    const std::vector<std::vector<int32_t>>& prompts,
                                    bool absorb_dpool, std::string& err) {
    ByteBuf buf;
    const uint32_t B = static_cast<uint32_t>(slot_ids.size());
    buf.put<uint32_t>(kCmdPrefillShortBatch);
    buf.put<uint32_t>(B);
    buf.put<uint32_t>(absorb_dpool ? 1u : 0u);
    for (uint32_t i = 0; i < B; ++i) buf.put<int32_t>(slot_ids[i]);
    for (uint32_t i = 0; i < B; ++i) buf.put<uint32_t>(static_cast<uint32_t>(prompts[i].size()));
    for (uint32_t i = 0; i < B; ++i) {
      if (!prompts[i].empty()) buf.put_bytes(prompts[i].data(), prompts[i].size() * sizeof(int32_t));
    }
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool apply_prefill_short_batch_local(const std::vector<int>& slot_ids,
                                       const std::vector<std::vector<int32_t>>& prompts,
                                       bool absorb_dpool, std::string& err) {
    using Clock = std::chrono::steady_clock;
    static const bool prof_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_PROFILE");
      return e && e[0] == '1';
    }();
    const auto t0 = Clock::now();
    const size_t B = slot_ids.size();
    if (B < 2 || B > slots.size() || prompts.size() != B) {
      err = "invalid prefill_short_batch size";
      return false;
    }
    drain_persistent_engram();

    std::vector<size_t> offs(B, 0), lens(B, 0);
    size_t N = 0;
    size_t max_m = 0;
    const size_t max_prompt = std::min<size_t>(512, static_cast<size_t>(cfg.index_topk));
    const size_t max_total = std::min<size_t>(4096, ch.cap / 2);
    for (size_t b = 0; b < B; ++b) {
      const int s = slot_ids[b];
      if (s < 0 || static_cast<size_t>(s) >= slots.size()) {
        err = "invalid slot_id in prefill_short_batch";
        return false;
      }
      const size_t m = prompts[b].size();
      if (m == 0 || m > max_prompt || N + m > max_total) {
        err = "prompt length out of range for prefill_short_batch";
        return false;
      }
      offs[b] = N;
      lens[b] = m;
      N += m;
      if (m > max_m) max_m = m;
      auto& st = slots[s];
      st.active = false;
      st.prefilling = true;
      st.exact_head_hit = false;
      st.seq = prompts[b];
      st.prompt_len = m;
      st.dirty_pos = m;
      st.prefill_replay = 0;
      st.prefill_plan = {};
      st.sam_cooldown = 0;
      st.dspark_hot = false;
      st.answer_full_streak = 0;
      st.sam_indexed = false;
      st.rng_seeded = false;
      reset_slot_think(st);
      gen_sam.clear(s);
      invalidate_slot_dpool(s);
      if (s == 0) {
        dirty_pos = m;
        exact_head.invalidate();
      } else {
        exact_head.on_other_slot_prefill(slot_cap);
      }
    }

    const int ng = cfg.engram_ngram;
    std::vector<int64_t> ids64(N), pos64(N), vis_both(2 * N);
    std::vector<int32_t> tails(N * static_cast<size_t>(ng), -1);
    std::vector<int64_t> last_rows(B);
    for (size_t b = 0; b < B; ++b) {
      const size_t off = offs[b], m = lens[b];
      const auto& p = prompts[b];
      for (size_t i = 0; i < m; ++i) {
        ids64[off + i] = p[i];
        pos64[off + i] = static_cast<int64_t>(i);
        vis_both[off + i] = static_cast<int64_t>(i + 1);          // ratio=1
        vis_both[N + off + i] = static_cast<int64_t>((i + 1) / 2); // ratio=2
        for (int sh = 0; sh < ng; ++sh) {
          tails[(off + i) * static_cast<size_t>(ng) + static_cast<size_t>(sh)] =
              (i >= static_cast<size_t>(sh)) ? p[i - static_cast<size_t>(sh)] : -1;
        }
      }
      last_rows[b] = static_cast<int64_t>(off + m - 1);
    }

    ch.n = N;
    ch.start = 0;
    ch.pending = false;
    ch.pending_bf16 = false;
    ch.gm_ov_pending = false;
    ch.gm_ov_bands = 0;
    ch.pos = ch.pos0;
    if (!upload(ch.ids, ids64.data(), N * 8, err)) return false;
    if (!upload(ch.pos, pos64.data(), N * 8, err)) return false;
    if (!upload(ch.vis, vis_both.data(), 2 * N * 8, err)) return false;
    launch_fill_iota_step_i64(ch.wlo, 0, 0, 1, cu_stream());
    // 256B-aligned [0..max_m-1] position vector shared across all slots for AOT Triton kernels
    // (which require 16B pointer alignment, whereas ch.pos + off * 8 is 8B-aligned when off is odd).
    launch_fill_iota_step_i64(ch.vis_blk, 0, 1, max_m, cu_stream());
    if (!tri::embed_init(tctx(), w.embed, ch.ids, ch.h, ch.pre, N, cfg.hidden, cfg.hc, err))
      return false;

    const size_t d = cfg.hidden, hd = cfg.head_dim, rd_dim = cfg.rope_dim;
    const size_t hl = split.heads(cfg);
    const size_t hl_stride = std::max<size_t>(hl, 32);
    const size_t ring_rows = cfg.window + kRingExtra;
    const uint64_t vis1_dev = ch.vis;
    const uint64_t vis2_dev = ch.vis + N * 8;
    PromptShared sh{};

    for (int li = 0; li < cfg.layers; ++li) {
      const auto& lay = w.layers[li];

      // 1. Batched Engram (layers 1 & 14)
      if (lay.engram_wkv.present()) {
        if (!flush_pending_hc_post(err)) return false;
        const int eslot = std::max(0, std::min(1, cfg.engram_slot(li)));
        if (eng_upload_armed[eslot]) {
          cudaEventSynchronize(eng_upload_ev[eslot]);
          eng_upload_armed[eslot] = false;
        }
        const size_t need_elems = N * split.engram_rows(cfg);
        const void* src_host = nullptr;
        size_t out_elems = 0;
        if (pin_engram[eslot] && need_elems <= pin_engram_elems) {
          if (!engram.fetch_batch_rows_into(li, tails.data(), pos64.data(), N, pin_engram[eslot],
                                            pin_engram_elems, out_elems, err))
            return false;
          src_host = pin_engram[eslot];
        } else {
          if (!engram.fetch_batch_rows(li, tails.data(), pos64.data(), N, engram_buf[eslot], err))
            return false;
          out_elems = engram_buf[eslot].size();
          src_host = engram_buf[eslot].data();
        }
        if (!upload(ch.eb, src_host, out_elems * 2, err)) return false;
        if (eng_upload_ev[eslot]) {
          cudaEventRecord(eng_upload_ev[eslot], stream);
          eng_upload_armed[eslot] = true;
        }
        const size_t en = lay.engram_wkv.n;
        const bool eng_bf16 = can_use_prefill_bf16_ar(N * en);
        if (eng_bf16) {
          if (!mm_chunk(lay.engram_wkv, ch.eb, lay.engram_wkv.k, ch.ek, false, en, err))
            return false;
          if (!rdma.all_reduce_sum_bf16(ch.ek, ch.kv, N * en, cu_stream(), err)) return false;
        } else {
          if (!mm_chunk(lay.engram_wkv, ch.eb, lay.engram_wkv.k, ch.ek, true, en, err))
            return false;
          if (!reduce_sum_f32(ch.ek, ch.ekg, N * en, err, true)) return false;
          if (use_rdma_sum()) {
            launch_f32_to_bf16(ch.ekg, ch.kv, N * en, cu_stream());
          } else if (split.world == 2) {
            launch_add2_bf16(ch.ekg, ch.ekg + N * en * 4, ch.kv, N * en, cu_stream());
          } else {
            launch_sum_world_bf16(ch.ekg, ch.kv, N * en, split.world, cu_stream());
          }
        }
        if (!tri::engram_gate(tctx(), ch.h, ch.kv, lay.engram_qk, ch.h_alt, cfg.eps, N, d, err))
          return false;
        std::swap(ch.h, ch.h_alt);
      }

      // 2. DSpark taps (for B <= batch_spec_max_b())
      if (absorb_dpool && opts.use_dspark && w.dspark.present()) {
        for (size_t j = 0; j < cfg.dspark_taps.size(); ++j) {
          if (cfg.dspark_taps[j] == li) {
            if (!flush_pending_hc_post(err)) return false;
            launch_exact_hc_mean4(ch.h, ch.taps + j * ch.cap * d * 2, d, N, d, cu_stream());
          }
        }
      }

      // 3. Batched attention mix
      bool hc_amix_h32 = false;
      if (!prompt_attn_mixes(li, err, &hc_amix_h32)) return false;

      // 4. Batched attention projections + per-slot KV store & sparse attention
      const RopePair rope = (lay.ratio != 0) ? comp_rope : plain_rope;
      if (N > 128) {
        if (!mm_chunk(lay.wq_a, ch.x, d, ch.qa, false, lay.wq_a.n, err, hc_amix_h32)) return false;
        const bool reuse_x = (lay.wq_a.fmt == 1 && lay.wkv.fmt == 1);
        if (!mm_chunk(lay.wkv, ch.x, d, ch.y, false, hd, err, reuse_x)) return false;
      } else {
        Dsv41Linear ls[2] = {lay.wq_a, lay.wkv};
        uint64_t xs[2] = {ch.x, ch.x};
        size_t ldxs[2] = {d, d};
        uint64_t outs[2] = {ch.qa, ch.y};
        size_t ldos[2] = {lay.wq_a.n, hd};
        Exl3DType dts[2] = {Exl3DType::BF16, Exl3DType::BF16};
        if (!grouped(N, ls, xs, ldxs, outs, ldos, dts, 2, err)) return false;
      }
      if (!tri::rmsnorm(tctx(), ch.qa, lay.wq_a.n, lay.q_norm, ch.qr, lay.wq_a.n, cfg.eps, N,
                        lay.wq_a.n, err))
        return false;
      if (!mm_chunk(lay.wq_b, ch.qr, lay.wq_a.n, ch.q, false, hl_stride * hd, err)) return false;
      if (!tri::rope_heads(tctx(), ch.q, rope.cos, rope.sin, ch.pos, rd_dim, false, N, hl, hd, err,
                           hl_stride))
        return false;
      if (!tri::kv_norm_rope(tctx(), ch.y, lay.kv_norm, rope.cos, rope.sin, ch.pos,
                             slot_ring_ptr(li, slot_ids[0]), ring_rows, ch.neg, cfg.eps, true,
                             rd_dim, ch.wsrc, N, hd, err))
        return false;

      // Batched compressed KV source update (when this layer is a kv_source)
      if (lay.ratio != 0 && lay.comp_wkv.present()) {
        const size_t r = lay.ratio;
        if (r == 1) {
          if (!mm_chunk(lay.comp_wkv, ch.x, d, ch.lat2, false, hd, err)) return false;
          launch_exact_rms_norm(ch.lat2, hd, lay.comp_norm, ch.lat, hd, N, hd, cfg.eps,
                                cu_stream());
          if (lay.idx_wk.present()) {
            const size_t id = cfg.index_head_dim;
            if (!mm_rows(N, lay.idx_wk, ch.lat, hd, ch.lat2, false, id, err)) return false;
            launch_exact_rms_norm(ch.lat2, id, lay.idx_k_norm, ch.ik, id, N, id, cfg.eps,
                                  cu_stream());
            launch_exact_rope(ch.ik, id, id - rd_dim, comp_rope.cos, comp_rope.sin, ch.pos, N,
                              rd_dim / 2, false, cu_stream());
          }
          launch_copy_rows(ch.lat, hd * 2, ch.lat2, hd * 2, hd * 2, N, cu_stream());
          launch_exact_rope(ch.lat2, hd, hd - rd_dim, comp_rope.cos, comp_rope.sin, ch.pos, N,
                            rd_dim / 2, false, cu_stream());
          for (size_t b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            const size_t off = offs[b], m = lens[b];
            if (lay.idx_wk.present()) {
              const size_t id = cfg.index_head_dim;
              if (!tri::fp4_store(tctx(), ch.ik + off * id * 2, id, slot_idx_codes_ptr(li, s),
                                  slot_idx_scales_ptr(li, s), ch.vis_blk, m, id, 32, false, err))
                return false;
            }
            if (!tri::fp4_store(tctx(), ch.lat2 + off * hd * 2, hd, slot_comp_codes_ptr(li, s),
                                slot_comp_scales_ptr(li, s), ch.vis_blk, m, hd, 16, true, err))
              return false;
          }
        } else {
          if (!mm_chunk(lay.comp_wkv, ch.x, d, ch.kvc, true, hd, err)) return false;
          const bool reuse_x = (lay.comp_wkv.fmt == 1 && lay.comp_wgate.fmt == 1);
          if (!mm_chunk(lay.comp_wgate, ch.x, d, ch.scc, true, hd, err, reuse_x)) return false;
          for (size_t b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            const size_t off = offs[b], m = lens[b], full = m / r;
            const size_t keep = std::min(m, kRawRows);
            launch_fill_ring_idx_i64(ch.raw_idx, static_cast<int64_t>(m - keep),
                                     static_cast<int64_t>(kRawRows), keep, cu_stream());
            launch_scatter_rows(ch.kvc + (off + m - keep) * hd * 4, hd * 4, ch.raw_idx,
                                slot_raw_kv_ptr(li, s), hd * 4, hd * 4, keep, cu_stream());
            launch_scatter_rows(ch.scc + (off + m - keep) * hd * 4, hd * 4, ch.raw_idx,
                                slot_raw_score_ptr(li, s), hd * 4, hd * 4, keep, cu_stream());
            if (full == 0) continue;
            launch_exact_compress2(ch.kvc + off * hd * 4, ch.scc + off * hd * 4, ch.lat2, full, hd,
                                   cu_stream());
            launch_exact_rms_norm(ch.lat2, hd, lay.comp_norm, ch.lat, hd, full, hd, cfg.eps,
                                  cu_stream());
            launch_fill_iota_step_i64(ch.groups, 0, 1, full, cu_stream());
            launch_fill_iota_step_i64(ch.gpos, 0, static_cast<int64_t>(r), full, cu_stream());
            if (lay.idx_wk.present()) {
              const size_t id = cfg.index_head_dim;
              if (!mm_rows(full, lay.idx_wk, ch.lat, hd, ch.lat2, false, id, err)) return false;
              launch_exact_rms_norm(ch.lat2, id, lay.idx_k_norm, ch.ik, id, full, id, cfg.eps,
                                    cu_stream());
              launch_exact_rope(ch.ik, id, id - rd_dim, comp_rope.cos, comp_rope.sin, ch.gpos, full,
                                rd_dim / 2, false, cu_stream());
              if (!tri::fp4_store(tctx(), ch.ik, id, slot_idx_codes_ptr(li, s),
                                  slot_idx_scales_ptr(li, s), ch.groups, full, id, 32, false, err))
                return false;
            }
            launch_copy_rows(ch.lat, hd * 2, ch.lat2, hd * 2, hd * 2, full, cu_stream());
            launch_exact_rope(ch.lat2, hd, hd - rd_dim, comp_rope.cos, comp_rope.sin, ch.gpos, full,
                              rd_dim / 2, false, cu_stream());
            if (!tri::fp4_store(tctx(), ch.lat2, hd, slot_comp_codes_ptr(li, s),
                                slot_comp_scales_ptr(li, s), ch.groups, full, hd, 16, true, err))
              return false;
          }
        }
        sh.kv_layer = li;
      }

      // Per-slot causal sparse attention + ring populate (each slot has m <= 128 <= index_topk)
      const int src = sh.kv_layer;
      const uint64_t vis_dev = (lay.ratio == 1) ? vis1_dev : vis2_dev;
      for (size_t b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        const size_t off = offs[b], m = lens[b];
        const size_t comp_end = (lay.ratio != 0) ? (m / lay.ratio) : 0;
        const uint64_t q_b = ch.q + off * hl_stride * hd * 2;
        const uint64_t kv_b = ch.wsrc + off * hd * 2;
        const uint64_t o_b = ch.o + off * hl_stride * hd * 2;
        const uint64_t pos_b = ch.vis_blk;

        tri::AttnComp comp{};
        bool padded = false;
        if (comp_end > 0) {
          launch_iota_vis(vis_dev + off * 8, ch.cidx, comp_end, m, cu_stream());
          comp.kind = tri::AttnComp::Kind::Fp4;
          comp.codes = slot_comp_codes_ptr(src, s);
          comp.scales = slot_comp_scales_ptr(src, s);
        }

        const bool use_native_sa =
            native_prefill_sa_enabled() && !Dsv41NativeKernels::force_exact_moe() &&
            dsv41_ops_device_is_sm120() && (m > tri::kDecodeRowsDefault) &&
            hl == 16 && hd == 512 && rd_dim == 64 && cfg.window == 128 &&
            (comp_end == 0 || comp.kind == tri::AttnComp::Kind::Fp4);
        if (comp_end > 0 && comp_end % 16 != 0 && !use_native_sa) {
          const size_t kp = ((comp_end + 15) / 16) * 16;
          if (!memset8(ch.cidxp, 0xff, m * kp * 8, err)) return false;
          launch_copy_rows(ch.cidx, comp_end * 8, ch.cidxp, kp * 8, comp_end * 8, m, cu_stream());
          padded = true;
        }
        if (use_native_sa) {
          if (launch_dsv41_sparse_attn_prefill_sm120(
                  q_b, kv_b, ch.wlo, (comp_end > 0) ? comp.codes : 0,
                  (comp_end > 0) ? comp.scales : 0, (comp_end > 0) ? ch.cidx : 0, pos_b, lay.sink,
                  rope.cos, rope.sin, o_b, attn_scale(hd), m, hl_stride, m, comp_end,
                  cu_stream()) != 0) {
            err = "launch_dsv41_sparse_attn_prefill_sm120 (short batch) failed";
            return false;
          }
        } else {
          tri::AttnParams ap{};
          ap.q = q_b;
          ap.out = o_b;
          ap.rows = m;
          ap.h = hl;
          ap.h_stride = hl_stride;
          ap.hd = hd;
          ap.sink = lay.sink;
          ap.wsrc = kv_b;
          ap.wsrc_rows = m;
          ap.wlo = ch.wlo;
          ap.ring = false;
          ap.pm = ch.pm_;
          ap.pl = ch.pl_;
          ap.po = ch.po_;
          ap.comp = comp;
          ap.idx = (comp_end > 0) ? (padded ? ch.cidxp : ch.cidx) : 0;
          ap.n_idx = comp_end;
          ap.pos = pos_b;
          ap.scale = attn_scale(hd);
          ap.window = cfg.window;
          ap.one_split = (m <= tri::kDecodeRowsDefault);
          if (!tri::sparse_attn(tctx(), ap, err)) return false;
          if (!tri::rope_heads(tctx(), o_b, rope.cos, rope.sin, pos_b, rd_dim, true, m, hl, hd,
                               err, hl_stride))
            return false;
        }
        // Populate slot ring rows with last min(m, ring_rows) KV entries (wrapping if m > ring_rows)
        if (m <= ring_rows) {
          launch_copy_rows(kv_b, hd * 2, slot_ring_ptr(li, s), hd * 2, hd * 2, m, cu_stream());
        } else {
          launch_fill_ring_idx_i64(ch.ring_idx, static_cast<int64_t>(m - ring_rows),
                                   static_cast<int64_t>(ring_rows), ring_rows, cu_stream());
          launch_scatter_rows(kv_b + (m - ring_rows) * hd * 2, hd * 2, ch.ring_idx,
                              slot_ring_ptr(li, s), hd * 2, hd * 2, ring_rows, cu_stream());
        }
      }

      // Batched wo_a -> wo_b across ALL N rows
      const bool attn_bf16 = (N >= 64) && can_use_prefill_bf16_ar(N * d);
      {
        const size_t groups = lay.groups;
        const size_t gk = hl * hd / groups;
        const size_t uw = groups * lay.wo_a[0].n;
        if (N > 128) {
          size_t col = 0;
          for (size_t g = 0; g < groups; ++g) {
            if (!mm_chunk(lay.wo_a[g], ch.o + g * gk * 2, hl_stride * hd, ch.u + col * 2, false,
                          uw, err))
              return false;
            col += lay.wo_a[g].n;
          }
        } else {
          uint64_t xs[4], outs[4];
          size_t lds[4] = {hl_stride * hd, hl_stride * hd, hl_stride * hd, hl_stride * hd};
          size_t oss[4] = {uw, uw, uw, uw};
          Exl3DType dts[4] = {Exl3DType::BF16, Exl3DType::BF16, Exl3DType::BF16, Exl3DType::BF16};
          size_t col = 0;
          for (size_t g = 0; g < groups; ++g) {
            xs[g] = ch.o + g * gk * 2;
            outs[g] = ch.u + col * 2;
            col += lay.wo_a[g].n;
          }
          if (!grouped(N, lay.wo_a, xs, lds, outs, oss, dts, groups, err)) return false;
        }
        if (!mm_chunk(lay.wo_b, ch.u, uw, ch.pa, !attn_bf16, d, err)) return false;
      }

      // 5. Batched ga RDMA + fmix
      if (attn_bf16) {
        if (!rdma.all_reduce_sum_bf16(ch.pa, ch.ga, N * d, cu_stream(), err)) return false;
      } else {
        if (!reduce_sum_f32(ch.pa, ch.ga, N * d, err, true)) return false;
      }
      if (use_rdma_sum() && N >= 64) {
        const bool want_ffn_dual =
            (N >= 128) && lay.experts.is_native && lay.experts.sh_w1.present() &&
            (lay.experts.sh_w1.pf4_words != 0) && (lay.experts.sh_w1.pf4_scales != 0) &&
            (lay.experts.sh_w3.pf4_words != 0) && (lay.experts.sh_w3.pf4_scales != 0) &&
            (lay.experts.sh_w2.pf4_words != 0) && (lay.experts.sh_w2.pf4_scales != 0) &&
            can_use_prefill_bf16_ar(N * d) &&
            Dsv41NativeKernels::supports_bf16_experts_out(lay.experts, N);
        if (!prompt_hc_pre_tc(ch.h, ch.h_alt, true, ch.ga, lay.hc_ffn, hc_ffn_bf16[li], ch.pre_a,
                              lay.ffn_norm, ch.pre_f, err, attn_bf16, want_ffn_dual, want_ffn_dual))
          return false;
      } else {
        native.invalidate_quant_cache();
        uint64_t src_h = 0;
        tri::Posted ps{ch.ga, posted_world(), ch.h_alt, true};
        if (!tri::hc_pre_pf(tctx(), ch.h, lay.hc_ffn[0], lay.hc_ffn[1], lay.hc_ffn[2], ch.pre_a,
                            lay.ffn_norm, cfg.eps, cfg.hc_eps, cfg.hc_iters, ch.x, ch.pre_f,
                            ch.post, ch.comb, ch.part, ps, N, d, src_h, err))
          return false;
        std::swap(ch.h, ch.h_alt);
      }

      // 6. Batched route + lossless experts (ONE pass across all N rows!) + gm RDMA
      const size_t sl = cfg.top_k + 1;
      const size_t shared_id = lay.experts.count - 1;
      {
        uint64_t gw_bf16 = gate_w_bf16[li];
        if (!gw_bf16) {
          launch_f16_to_bf16(lay.gate_w, ch.ws_w, cfg.experts * d, cu_stream());
          gw_bf16 = ch.ws_w;
        }
        if (!blas_bf16_xwT_f32(ch.x, gw_bf16, ch.logits, N, d, cfg.experts, cfg.experts, err))
          return false;
        if (cfg.experts <= 512 && cfg.top_k <= 16) {
          static const float pf_oea_thresh = [] {
            float v = 0.72f;
            if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_OEA_THRESH")) {
              char* end = nullptr;
              float parsed = std::strtof(e, &end);
              if (end && end != e && std::isfinite(parsed)) v = parsed;
            }
            return v;
          }();
          static const int pf_oea_min_k_raw = [] {
            int v = 3;
            if (const char* e = std::getenv("BLACKFOLD_DSV41_PREFILL_OEA_MIN_K")) {
              char* end = nullptr;
              long parsed = std::strtol(e, &end, 10);
              if (end && end != e) v = static_cast<int>(parsed);
            }
            return v;
          }();
          const int pf_oea_min_k = std::clamp(pf_oea_min_k_raw, 1, std::max(1, cfg.top_k));
          const bool do_pf_oea = !Dsv41NativeKernels::force_exact_moe() && lay.experts.is_native &&
                                 li >= 2 && li <= cfg.layers - 2 && pf_oea_thresh > 0.0f &&
                                 pf_oea_thresh < 1.0f && pf_oea_min_k < cfg.top_k;
          if (launch_dsv41_route_topk_oea(ch.logits, lay.gate_b, ch.pick, ch.wts, N,
                                          static_cast<size_t>(cfg.experts),
                                          static_cast<size_t>(cfg.top_k), sl,
                                          static_cast<int32_t>(shared_id), cfg.routed_scaling,
                                          do_pf_oea ? pf_oea_min_k : cfg.top_k,
                                          do_pf_oea ? pf_oea_thresh : 0.0f, do_pf_oea,
                                          cu_stream()) != 0) {
            err = "launch_dsv41_route_topk_oea(short_batch) failed";
            return false;
          }
        } else if (!tri::route(tctx(), ch.logits, 0, lay.gate_b, cfg.top_k, cfg.routed_scaling,
                               shared_id, ch.pick, ch.wts, N, cfg.experts, sl, err)) {
          return false;
        }
      }
      const bool moe_bf16 = (N >= 128) && can_use_prefill_bf16_ar(N * d) &&
                            Dsv41NativeKernels::supports_bf16_experts_out(lay.experts, N);
      if (lay.experts.is_native) {
        if (!native.experts(cu_stream(), lay.experts, ch.x, d, ch.pick, ch.wts, ch.pm,
                            native_moe_scratch, N, sl, cfg.swiglu_limit, err, ch.ws_w, moe_bf16))
          return false;
      } else if (N < kExactRows) {
        if (!exl3.experts_decode(cu_stream(), lay.experts, ch.xsd, ch.x, d, ch.pick, ch.wts, ch.pm,
                                 N, cfg.swiglu_limit, err))
          return false;
      } else {
        if (!exl3.experts_prompt(cu_stream(), lay.experts, ch.xs, ch.x, d, ch.pick, ch.wts, ch.pm,
                                 N, cfg.swiglu_limit, err))
          return false;
      }
      if (moe_bf16) {
        if (!rdma.all_reduce_sum_bf16(ch.pm, ch.gm, N * d, cu_stream(), err)) return false;
      } else {
        if (!reduce_sum_f32(ch.pm, ch.gm, N * d, err, true)) return false;
      }
      std::swap(ch.pre, ch.pre_f);
      ch.pending = true;
      ch.pending_bf16 = moe_bf16;
    }

    // 7. Final head on ONLY the B final rows (last_rows[0..B-1])!
    if (!flush_pending_hc_post(err)) return false;
    if (!upload(ch.ring_idx, last_rows.data(), B * 8, err)) return false;
    launch_gather_rows(ch.h, cfg.hc * d * 2, ch.ring_idx, rd.h, cfg.hc * d * 2, cfg.hc * d * 2, B,
                       cu_stream());
    launch_gather_rows(ch.pre, cfg.hc * 4, ch.ring_idx, rd.pre, cfg.hc * 4, cfg.hc * 4, B,
                       cu_stream());
    if (!tri::collapse_norm(tctx(), rd.h, rd.pre, w.norm, rd.xc, cfg.eps, B, d, err)) return false;
    {
      const Dsv41Linear& head_lin = (B > 32 && head_bf16.present()) ? head_bf16 : w.head;
      uint64_t x = rd.xc, out = rd.hl;
      size_t ldx = d, ldo = head_lin.n;
      Exl3DType dt = Exl3DType::F32;
      if (!grouped(B, &head_lin, &x, &ldx, &out, &ldo, &dt, 1, err)) return false;
    }
    if (!gather_f32(rd.hl, rd.hg, B * w.head.n, err)) return false;
    const size_t hh = w.head.n;
    for (uint32_t k = 0; k < split.world; ++k) {
      launch_copy_rows(rd.hg + k * B * hh * 4, hh * 4, rd.logits + k * hh * 4,
                       split.world * hh * 4, hh * 4, B, cu_stream());
    }

    // 8. Optional DSpark draft pool absorb for each slot (B <= batch_spec_max_b())
    if (absorb_dpool && opts.use_dspark && w.dspark.present()) {
      for (size_t b = 0; b < B; ++b) {
        const size_t keep = std::min(lens[b], dpool.ring);
        const size_t skip = offs[b] + lens[b] - keep;
        for (size_t j = 0; j < cfg.dspark_taps.size(); ++j) {
          launch_copy_rows(ch.taps + (j * ch.cap + skip) * d * 2, d * 2, dr.at + j * d * 2,
                           dr.taps_w * 2, d * 2, keep, cu_stream());
        }
        if (!drafter_absorb_slot(slot_ids[b], dr.at, keep, lens[b] - keep, err)) return false;
        dpool_owner_slot = slot_ids[b];
      }
    }

    for (size_t b = 0; b < B; ++b) {
      auto& st = slots[slot_ids[b]];
      st.prefilling = false;
      st.active = true;
    }
    if (prof_on && split.rank == 0) {
      cudaStreamSynchronize(stream);
      const double ms =
          std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      std::fprintf(stderr, "DSV41_PREFILL_SHORT_BATCH(B=%zu N=%zu): total=%.1fms (%.0f tok/s)\n",
                   B, N, ms, N * 1000.0 / std::max(ms, 0.001));
    }
    return true;
  }

  bool prefill_short_batch(const std::vector<int>& slot_ids,
                           const std::vector<std::vector<int32_t>>& prompts,
                           const std::vector<Dsv41GenerateParams>& params,
                           std::vector<int32_t>& first_tokens, std::string& err) {
    first_tokens.clear();
    if (split.rank != 0) {
      err = "prefill_short_batch must be called on rank 0";
      return false;
    }
    static const bool enabled = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_SHORT_PREFILL");
      return !e || e[0] != '0';
    }();
    const size_t B = slot_ids.size();
    if (!enabled || B < 2 || B > slots.size() || prompts.size() != B || params.size() != B) {
      return true;  // clean fallback to per-slot prefill
    }
    size_t total_n = 0;
    const size_t max_prompt = std::min<size_t>(512, static_cast<size_t>(cfg.index_topk));
    const size_t max_total = std::min<size_t>(4096, ch.cap / 2);
    for (size_t b = 0; b < B; ++b) {
      const int s = slot_ids[b];
      if (s < 0 || static_cast<size_t>(s) >= slots.size()) return true;
      const size_t m = prompts[b].size();
      if (m == 0 || m > max_prompt || total_n + m > max_total) return true;
      // If slot 0 would get an exact-head cache hit, fall back to the 2ms exact-head fast path!
      if (s == 0 && opts.prefix_cache &&
          exact_head.match_mode(prompts[b].data(), prompts[b].size()) != 0) {
        return true;
      }
      total_n += m;
    }
    const bool absorb_dpool = opts.use_dspark && w.dspark.present() && (B <= batch_spec_max_b());
    if (!send_prefill_short_batch_cmd(slot_ids, prompts, absorb_dpool, err)) return false;
    if (!apply_prefill_short_batch_local(slot_ids, prompts, absorb_dpool, err)) return false;

    bool all_greedy = true;
    for (size_t b = 0; b < B; ++b) {
      auto& st = slots[slot_ids[b]];
      st.rng_seed = params[b].seed;
      st.rng.seed(params[b].seed);
      st.rng_seeded = true;
      if (params[b].temperature > 1e-5f) all_greedy = false;
    }
    first_tokens.resize(B);
    if (all_greedy) {
      launch_argmax_rows_f32(rd.logits, cfg.vocab, cfg.vocab, B, amax_dev, cu_stream());
      if (cudaMemcpyAsync(pin_amax, reinterpret_cast<const void*>(amax_dev), B * 4,
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after prefill_short_batch failed";
        return false;
      }
      for (size_t b = 0; b < B; ++b) first_tokens[b] = static_cast<int32_t>(pin_amax[b]);
    } else {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after prefill_short_batch failed";
        return false;
      }
      cudaMemcpy(host_logits.data(), reinterpret_cast<const void*>(rd.logits),
                 B * cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost);
      for (size_t b = 0; b < B; ++b) {
        auto& st = slots[slot_ids[b]];
        first_tokens[b] = sample_logits_host(host_logits.data() + b * cfg.vocab, params[b], st.rng);
      }
    }
    return true;
  }

  bool send_batch_decode_cmd(const int* rslots, const int64_t* rids, const int64_t* rpos,
                             const int32_t* tails, size_t B, bool absorb_dpool, bool greedy_argmax,
                             std::string& err, uint8_t decode_mode = 2u) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdBatchDecode);
    buf.put<uint32_t>(static_cast<uint32_t>(B));
    buf.put<uint32_t>((absorb_dpool ? 1u : 0u) | (greedy_argmax ? 2u : 0u) |
                      (static_cast<uint32_t>(decode_mode & 3u) << 2));
    buf.put_bytes(rslots, B * sizeof(int));
    buf.put_bytes(rids, B * sizeof(int64_t));
    buf.put_bytes(rpos, B * sizeof(int64_t));
    buf.put_bytes(tails, B * static_cast<size_t>(cfg.engram_ngram) * sizeof(int32_t));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_verify_slot_cmd(int slot_id, bool absorb_dpool, bool greedy_argmax,
                            const std::vector<int32_t>& seq, const int64_t* rids,
                            const int64_t* rpos, size_t R, std::string& err,
                            uint8_t decode_mode = 2u, uint64_t relax_mask = 0ull) {
    const size_t base_pos = static_cast<size_t>(rpos[0]);
    const size_t lookback = static_cast<size_t>(std::max(1, cfg.engram_ngram));
    const size_t win_off = (base_pos > lookback) ? (base_pos - lookback) : 0;
    const size_t win_len = seq.size() - win_off;
    ByteBuf buf;
    buf.put<uint32_t>(kCmdVerifySlot);
    buf.put<int32_t>(slot_id);
    buf.put<uint32_t>((absorb_dpool ? 1u : 0u) | (greedy_argmax ? 2u : 0u) |
                      (static_cast<uint32_t>(decode_mode & 3u) << 2));
    buf.put<uint32_t>(static_cast<uint32_t>(win_len));
    buf.put<uint32_t>(static_cast<uint32_t>(R));
    buf.put<uint64_t>(static_cast<uint64_t>(win_off));
    buf.put<uint64_t>(relax_mask);
    buf.put_bytes(seq.data() + win_off, win_len * sizeof(int32_t));
    buf.put_bytes(rids, R * sizeof(int64_t));
    buf.put_bytes(rpos, R * sizeof(int64_t));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_verify_tree_slot_cmd(int slot_id, bool absorb_dpool, bool greedy_argmax,
                                 size_t tree_k_alt, size_t tree_alt_row0, const int64_t* rids,
                                 const int64_t* rpos, const int32_t* tails, size_t R,
                                 std::string& err, uint8_t decode_mode = 2u,
                                 uint64_t relax_mask = 0ull) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdVerifyTreeSlot);
    buf.put<int32_t>(slot_id);
    buf.put<uint32_t>((absorb_dpool ? 1u : 0u) | (greedy_argmax ? 2u : 0u) |
                      (static_cast<uint32_t>(decode_mode & 3u) << 2));
    buf.put<uint32_t>(static_cast<uint32_t>(R));
    buf.put<uint32_t>(static_cast<uint32_t>(tree_k_alt));
    buf.put<uint32_t>(static_cast<uint32_t>(tree_alt_row0));
    buf.put<uint64_t>(relax_mask);
    buf.put_bytes(rids, R * sizeof(int64_t));
    buf.put_bytes(rpos, R * sizeof(int64_t));
    buf.put_bytes(tails, R * static_cast<size_t>(cfg.engram_ngram) * sizeof(int32_t));
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool send_commit_alt_kv_cmd(int slot_id, int64_t base_pos, size_t accepted_alt, size_t alt_row0,
                              bool absorb_dpool, std::string& err) {
    ByteBuf buf;
    buf.put<uint32_t>(kCmdCommitAltKv);
    buf.put<int32_t>(slot_id);
    buf.put<int64_t>(base_pos);
    buf.put<uint32_t>(static_cast<uint32_t>(accepted_alt));
    buf.put<uint32_t>(static_cast<uint32_t>(alt_row0));
    buf.put<uint32_t>(absorb_dpool ? 1u : 0u);
    return send_ctrl_msg(buf.data.data(), buf.data.size(), err);
  }

  bool apply_begin_prefill_slot_local(int slot_id, const FillPlan& plan, bool clear_dpool,
                                      uint32_t first_n, const std::vector<int32_t>& prompt_ids,
                                      std::string& err) {
    drain_persistent_engram();
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots.size()) {
      err = "invalid dsv41 slot_id";
      return false;
    }
    const size_t seq_len = prompt_ids.size();
    if (seq_len == 0 || seq_len > slot_cap) {
      err = "prompt length exceeds dsv41 slot_cap";
      return false;
    }
    auto& st = slots[slot_id];
    st.exact_head_hit = false;
    const size_t start_off = plan.resume_pos;
    if (slot_id == 0 && plan.mode == ExactHeadState::kModeLiveHit) {
      if (!exact_head.live_clean || exact_head.len != seq_len) {
        err = "dsv41 exact live terminal-logit cache mismatch";
        clear_prefix_caches();
        return false;
      }
      if (clear_dpool && exact_head.dpool_valid) {
        dpool_owner_slot = 0;
        st.dpool.set_valid_prefix(seq_len, static_cast<size_t>(cfg.window));
        dpool.absorbed = st.dpool.valid ? st.dpool.absorbed : 0;
      } else {
        invalidate_slot_dpool(0);
      }
      st.active = false;
      st.prefilling = true;
      st.exact_head_hit = true;
      st.seq = prompt_ids;
      st.prompt_len = seq_len;
      st.dirty_pos = std::max(st.dirty_pos, seq_len);
      dirty_pos = std::max(dirty_pos, seq_len);
      st.prefill_plan = plan;
      st.prefill_replay = 0;
      st.sam_cooldown = 0;
      st.dspark_hot = false;
      st.answer_full_streak = 0;
      st.sam_indexed = false;
      st.rng_seeded = false;
      reset_slot_think(st);
      gen_sam.clear(slot_id);
      return true;
    }
    if (slot_id == 0 && plan.mode == ExactHeadState::kModeCkptHit) {
      if (!exact_head.ckpt_valid || exact_head.len != seq_len) {
        err = "dsv41 exact ckpt terminal-logit cache mismatch";
        clear_prefix_caches();
        return false;
      }
      if (!restore_slot0_payload(exact_head_ckpt, err)) {
        clear_prefix_caches();
        return false;
      }
      if (!clear_state_tail(seq_len, err)) {
        clear_prefix_caches();
        return false;
      }
      prefix_cache.prepare_write_from(seq_len, 0);
      exact_head.on_ckpt_restored();
      if (clear_dpool && st.dpool.valid) {
        dpool_owner_slot = 0;
      } else if (!clear_dpool) {
        invalidate_slot_dpool(0);
      }
      st.active = false;
      st.prefilling = true;
      st.exact_head_hit = true;
      st.seq = prompt_ids;
      st.prompt_len = seq_len;
      st.dirty_pos = seq_len;
      dirty_pos = seq_len;
      st.prefill_plan = plan;
      st.prefill_replay = 0;
      st.sam_cooldown = 0;
      st.dspark_hot = false;
      st.answer_full_streak = 0;
      st.sam_indexed = false;
      st.rng_seeded = false;
      reset_slot_think(st);
      gen_sam.clear(slot_id);
      return true;
    }

    if (slot_id == 0) {
      exact_head.invalidate();
    } else {
      exact_head.on_other_slot_prefill(slot_cap);
    }

    if (slot_id == 0 && plan.mode == 2u) {
      if (!restore_prefix_checkpoint(plan.ckpt_slot, err)) {
        clear_prefix_caches();
        return false;
      }
      if (!clear_state_tail(start_off, err)) {
        clear_prefix_caches();
        return false;
      }
      prefix_cache.prepare_write_from(start_off, 0);
      if (clear_dpool && st.dpool.valid) {
        dpool_owner_slot = 0;
        if (st.dpool.absorbed < start_off) {
          st.dpool.set_valid_prefix(start_off, static_cast<size_t>(cfg.window));
        }
        dpool.absorbed = st.dpool.valid ? st.dpool.absorbed : 0;
      }
    } else if (slot_id == 0 && plan.mode == 1u && start_off > 0) {
      if (!clear_state_tail(start_off, err)) {
        clear_prefix_caches();
        return false;
      }
      prefix_cache.prepare_write_from(start_off, 0);
      if (clear_dpool) {
        dpool_owner_slot = 0;
        st.dpool.set_valid_prefix(start_off, static_cast<size_t>(cfg.window));
        dpool.absorbed = st.dpool.valid ? st.dpool.absorbed : 0;
      }
    } else {
      if (!clear_state_caches_slot(slot_id, false, clear_dpool, err)) {
        if (slot_id == 0) clear_prefix_caches();
        return false;
      }
      if (slot_id == 0) prefix_cache.prepare_write_from(0, 0);
    }

    st.active = false;
    st.prefilling = true;
    st.seq = prompt_ids;
    st.prompt_len = seq_len;
    st.dirty_pos = seq_len;
    if (slot_id == 0) dirty_pos = seq_len;
    st.prefill_plan = plan;
    const size_t replay_anchor =
        (plan.split_pos > 0 && plan.split_pos < seq_len) ? size_t(plan.split_pos) : seq_len;
    st.prefill_replay = (replay_anchor > size_t(cfg.window)) ? (replay_anchor - cfg.window) : 0;
    st.sam_cooldown = 0;
    st.dspark_hot = false;
    st.answer_full_streak = 0;
    st.sam_indexed = false;
    st.rng_seeded = false;
    reset_slot_think(st);
    gen_sam.clear(slot_id);

    // Pre-kick Chunk 0 Layer 1 Engram fetch into persistent plan so NVMe I/O overlaps with
    // clear_state_caches_slot GPU memset & rank-0 -> follower RPC round-trip!
    if (!st.exact_head_hit && start_off < seq_len && !cfg.engram_layers.empty() && first_n > 0 &&
        start_off + static_cast<size_t>(first_n) <= seq_len) {
      if (eng_upload_armed[0]) {
        cudaEventSynchronize(eng_upload_ev[0]);
        eng_upload_armed[0] = false;
      }
      kick_engram_job(cfg.engram_layers[0], 0, st.seq.data(), seq_len, start_off, first_n);
      pf_eng_persist.in_flight = true;
      pf_eng_persist.ready = false;
      pf_eng_persist.in_flight_seq_slot = slot_id;
      pf_eng_persist.in_flight_layer = cfg.engram_layers[0];
      pf_eng_persist.in_flight_buf_slot = 0;
      pf_eng_persist.in_flight_start = start_off;
      pf_eng_persist.in_flight_n = first_n;
      pf_eng_persist.next_seq_slot = -1;
      pf_eng_persist.next_start = 0;
      pf_eng_persist.next_n = 0;
    }
    return true;
  }

  bool apply_step_prefill_slot_local(int slot_id, size_t start, size_t n, size_t replay,
                                     bool save_split, uint32_t split_slot, bool save_end,
                                     uint32_t end_slot, bool absorb_dpool, bool use_fast_tail,
                                     size_t next_start, size_t next_n, std::string& err) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots.size()) {
      err = "invalid dsv41 slot_id in step_prefill";
      return false;
    }
    auto& st = slots[slot_id];
    const size_t seq_len = st.seq.size();
    if (start + n > seq_len || n == 0 || n > ch.cap) {
      err = "invalid step_prefill_slot chunk range";
      return false;
    }
    if (!absorb_dpool) {
      invalidate_slot_dpool(slot_id);
    }
    if (use_fast_tail && n <= kRingExtra && n <= kRoundMaxRows) {
      drain_persistent_engram();
      int64_t rids[kRoundMaxRows]{};
      int64_t rpos[kRoundMaxRows]{};
      for (size_t j = 0; j < n; ++j) {
        rids[j] = st.seq[start + j];
        rpos[j] = static_cast<int64_t>(start + j);
      }
      if (!verify_round(st.seq.data(), seq_len, rids, rpos, n, err, 0, slot_id, false,
                        absorb_dpool, /*greedy_argmax=*/false, /*decode_mode=*/0u)) {
        if (slot_id == 0) clear_prefix_caches();
        return false;
      }
      if (start + n == seq_len) {
        if (cudaMemcpyAsync(reinterpret_cast<void*>(ch.head_g),
                            reinterpret_cast<const void*>(rd.logits +
                                                          (n - 1) * static_cast<size_t>(cfg.vocab) *
                                                              sizeof(float)),
                            static_cast<size_t>(cfg.vocab) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
          err = "cudaMemcpyAsync(step_prefill fast tail head_g) failed";
          if (slot_id == 0) clear_prefix_caches();
          return false;
        }
      }
    } else {
      const bool valid_next = (next_n > 0 && next_start + next_n <= seq_len);
      pf_eng_persist.next_seq_slot = valid_next ? slot_id : -1;
      pf_eng_persist.next_start = valid_next ? next_start : 0;
      pf_eng_persist.next_n = valid_next ? next_n : 0;
      if (!cfg.engram_layers.empty()) {
        const bool reuse_persist =
            (pf_eng_persist.in_flight || pf_eng_persist.ready) &&
            pf_eng_persist.in_flight_seq_slot == slot_id &&
            pf_eng_persist.in_flight_layer == cfg.engram_layers[0] &&
            pf_eng_persist.in_flight_buf_slot == 0 && pf_eng_persist.in_flight_start == start &&
            pf_eng_persist.in_flight_n == n;
        if (!reuse_persist) {
          if (pf_eng_persist.in_flight) {
            std::string ign;
            wait_engram_job(ign);
            pf_eng_persist.in_flight = false;
          }
          pf_eng_persist.ready = false;
          if (eng_upload_armed[0]) {
            cudaEventSynchronize(eng_upload_ev[0]);
            eng_upload_armed[0] = false;
          }
          kick_engram_job(cfg.engram_layers[0], 0, st.seq.data(), seq_len, start, n);
          pf_eng_persist.in_flight = true;
          pf_eng_persist.ready = false;
          pf_eng_persist.in_flight_seq_slot = slot_id;
          pf_eng_persist.in_flight_layer = cfg.engram_layers[0];
          pf_eng_persist.in_flight_buf_slot = 0;
          pf_eng_persist.in_flight_start = start;
          pf_eng_persist.in_flight_n = n;
        }
      }
      bool reached = false;
      if (!prompt_fill_chunk(st.seq.data(), seq_len, start, n, replay, reached, err, false,
                             &pf_eng_persist, slot_id, absorb_dpool)) {
        drain_persistent_engram();
        if (slot_id == 0) clear_prefix_caches();
        return false;
      }
    }
    if (slot_id == 0 && save_split) {
      if (!save_prefix_checkpoint(split_slot, start + n, err)) {
        drain_persistent_engram();
        clear_prefix_caches();
        return false;
      }
    }
    if (slot_id == 0 && save_end && start + n == seq_len) {
      if (!save_prefix_checkpoint(end_slot, seq_len, err)) {
        drain_persistent_engram();
        clear_prefix_caches();
        return false;
      }
    }
    if (slot_id == 0 && start + n == seq_len && opts.prefix_cache) {
      if (split.rank == 0) {
        if (cudaMemcpyAsync(reinterpret_cast<void*>(exact_head_g),
                            reinterpret_cast<const void*>(ch.head_g),
                            static_cast<size_t>(cfg.vocab) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
          err = "cudaMemcpyAsync(ch.head_g -> exact_head_g in step_prefill) failed";
          drain_persistent_engram();
          clear_prefix_caches();
          return false;
        }
      }
      const bool dp_ok = opts.use_dspark && w.dspark.present() && st.dpool.valid;
      exact_head.record_prefill_complete(st.seq.data(), seq_len, split.rank == 0, dp_ok);
    }
    return true;
  }

  bool begin_prefill_slot(int slot_id, const std::vector<int32_t>& prompt_ids, int& start_offset,
                          std::string& err) {
    if (split.rank != 0) {
      err = "begin_prefill_slot must be called on rank 0";
      return false;
    }
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots.size()) {
      err = "invalid dsv41 slot_id";
      return false;
    }
    if (prompt_ids.empty() || prompt_ids.size() + 2 > slot_cap) {
      err = "prompt length out of bounds for slot_cap";
      return false;
    }
    const bool want_dpool = opts.use_dspark && w.dspark.present();
    FillPlan plan{};
    if (slot_id == 0 && opts.prefix_cache) {
      const uint32_t exact_mode = exact_head.match_mode(prompt_ids.data(), prompt_ids.size());
      if (exact_mode != 0u) {
        plan.mode = exact_mode;
        plan.resume_pos = static_cast<uint32_t>(prompt_ids.size());
      } else {
        const size_t align = prefix_align();
        const bf::KvPrefixMatch m =
            prefix_cache.match(prompt_ids.data(), prompt_ids.size(), align, want_dpool, 0);
        if (m.kind == bf::KvPrefixMatch::Kind::LiveInPlace) {
          plan.mode = 1u;
          plan.resume_pos = static_cast<uint32_t>(m.resume_pos);
        } else if (m.kind == bf::KvPrefixMatch::Kind::Checkpoint) {
          plan.mode = 2u;
          plan.resume_pos = static_cast<uint32_t>(m.resume_pos);
          plan.ckpt_slot = m.checkpoint_slot;
        }
        // Preserve 128-row alignment on >=512-token aligned prompts (8K/32K/64K/128K/262K)
        // AND avoid redundant 2-token split pass (~26ms) on short <4096 prompts (multi-turn chat
        // hits LiveInPlace directly without a separate pre-tail checkpoint).
        const bool keep_aligned_end =
            (prompt_ids.size() < 4096) ||
            (prompt_ids.size() >= 512 && (prompt_ids.size() & 127u) == 0);
        const size_t sp = keep_aligned_end
                              ? 0
                              : bf::KvPrefixTracker<PrefixPayload>::pre_tail_pos(prompt_ids.size(),
                                                                                 align, 16);
        if (sp > plan.resume_pos) {
          plan.split_pos = static_cast<uint32_t>(sp);
          plan.split_slot = prefix_cache.choose_checkpoint_slot(sp);
        }
        const bool warm_tail_hit =
            (plan.mode != 0u) && (plan.resume_pos + 16u >= prompt_ids.size());
        const bool split_covers_end =
            (plan.split_pos > 0u) && (plan.split_pos + align >= prompt_ids.size());
        if (!warm_tail_hit && !split_covers_end && prompt_ids.size() >= 16 &&
            (prompt_ids.size() % align) == 0) {
          plan.end_pos = static_cast<uint32_t>(prompt_ids.size());
          const uint32_t max_ckpts = static_cast<uint32_t>(prefix_cache.max_checkpoints());
          uint32_t s = prefix_cache.choose_checkpoint_slot(prompt_ids.size());
          if (plan.split_pos > 0 && s == plan.split_slot && max_ckpts > 1u) {
            s = (plan.split_slot + 1u) % max_ckpts;
          }
          if (plan.mode == 2u && s == plan.ckpt_slot && max_ckpts > 1u) {
            s = (plan.ckpt_slot + 1u) % max_ckpts;
          }
          plan.end_slot = s;
        }
      }
    }
    uint32_t first_n = 0;
    const bool exact_hit =
        (slot_id == 0 && (plan.mode == ExactHeadState::kModeLiveHit ||
                          plan.mode == ExactHeadState::kModeCkptHit));
    if (!exact_hit && plan.resume_pos < prompt_ids.size()) {
      size_t other_active = 0;
      for (size_t i = 0; i < slots.size(); ++i) {
        if (static_cast<int>(i) != slot_id && slots[i].active) ++other_active;
      }
      const size_t max_chunk =
          (other_active > 0) ? interleave_chunk_rows(ch.cap) : ch.cap;
      size_t lim = prompt_ids.size();
      if (slot_id == 0 && plan.split_pos > plan.resume_pos && plan.split_pos < prompt_ids.size()) {
        lim = plan.split_pos;
      }
      const size_t fn = std::min(max_chunk, lim - static_cast<size_t>(plan.resume_pos));
      const bool first_fast_tail =
          (plan.resume_pos > 0) && (fn <= kRingExtra) && (fn <= kRoundMaxRows) &&
          ((static_cast<size_t>(plan.resume_pos) % prefix_align()) == 0);
      if (!first_fast_tail) first_n = static_cast<uint32_t>(fn);
    }

    static const bool prof_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_PROFILE");
      return e && e[0] == '1';
    }();
    std::chrono::steady_clock::time_point t_begin0{};
    if (prof_on) t_begin0 = std::chrono::steady_clock::now();
    if (!send_begin_prefill_slot_cmd(slot_id, plan, want_dpool, first_n, prompt_ids, err))
      return false;
    if (!apply_begin_prefill_slot_local(slot_id, plan, want_dpool, first_n, prompt_ids, err))
      return false;
    if (prof_on) {
      cudaStreamSynchronize(stream);
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_begin0)
              .count();
      std::fprintf(stderr,
                   "DSV41_BEGIN_PREFILL_SLOT(slot=%d seq=%zu mode=%u resume_pos=%u split_pos=%u "
                   "end_pos=%u): restore_clear=%.2fms\n",
                   slot_id, prompt_ids.size(), plan.mode, plan.resume_pos, plan.split_pos,
                   plan.end_pos, ms);
    }
    start_offset = static_cast<int>(plan.resume_pos);
    return true;
  }

  bool step_prefill_slot(int slot_id, const std::vector<int32_t>& prompt_ids,
                         const Dsv41GenerateParams& params, int& offset, bool& done,
                         int32_t& first_token, std::string& err) {
    if (split.rank != 0) {
      err = "step_prefill_slot must be called on rank 0";
      return false;
    }
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots.size()) {
      err = "invalid dsv41 slot_id";
      return false;
    }
    auto& st = slots[slot_id];
    const size_t seq_len = prompt_ids.size();
    const size_t start = static_cast<size_t>(std::max(0, offset));
    static const bool prof_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_PROFILE");
      return e && e[0] == '1';
    }();
    if (slot_id == 0 && st.exact_head_hit && start == seq_len) {
      std::chrono::steady_clock::time_point t_step0{};
      if (prof_on) t_step0 = std::chrono::steady_clock::now();
      st.rng_seed = params.seed;
      st.rng.seed(params.seed);
      st.rng_seeded = true;
      const bool greedy = (params.temperature <= 1e-5f);
      if (greedy) {
        launch_argmax_rows_f32(exact_head_g, cfg.vocab, cfg.vocab, 1, amax_dev, cu_stream());
        if (cudaMemcpyAsync(pin_amax, reinterpret_cast<const void*>(amax_dev), 4,
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
          err = "sync after step_prefill_slot exact_head hit failed";
          return false;
        }
        first_token = static_cast<int32_t>(pin_amax[0]);
      } else {
        if (cudaMemcpyAsync(host_logits.data(), reinterpret_cast<const void*>(exact_head_g),
                            static_cast<size_t>(cfg.vocab) * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
          err = "sync after step_prefill_slot exact_head sampled hit failed";
          return false;
        }
        first_token = sample_logits_host(host_logits.data(), params, st.rng);
      }
      if (prof_on) {
        const double step_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0)
                .count();
        std::fprintf(stderr,
                     "DSV41_STEP_PREFILL_SLOT(slot=0 EXACT_HEAD_HIT mode=%u seq=%zu): step=%.2fms\n",
                     st.prefill_plan.mode, seq_len, step_ms);
      }
      st.exact_head_hit = false;
      st.prefilling = false;
      st.active = true;
      offset = static_cast<int>(seq_len);
      done = true;
      return true;
    }
    if (start >= seq_len) {
      err = "step_prefill_slot called past end of prompt";
      return false;
    }
    const size_t eff_chunk_rows = ch.cap;
    const size_t interleave_chunk = interleave_chunk_rows(eff_chunk_rows);
    size_t other_active = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
      if (static_cast<int>(i) != slot_id && slots[i].active) ++other_active;
    }
    const size_t max_chunk = (other_active > 0) ? interleave_chunk : eff_chunk_rows;
    size_t lim = seq_len;
    if (slot_id == 0 && st.prefill_plan.split_pos > start && st.prefill_plan.split_pos < seq_len) {
      lim = st.prefill_plan.split_pos;
    }
    const size_t n = std::min(max_chunk, lim - start);
    const bool hit_split =
        (slot_id == 0 && st.prefill_plan.split_pos > st.prefill_plan.resume_pos &&
         start + n == st.prefill_plan.split_pos);
    const bool hit_end =
        (slot_id == 0 && st.prefill_plan.end_pos == seq_len && start + n == seq_len);
    const bool in_dpool_tail = (start + n + static_cast<size_t>(cfg.window) > seq_len);
    const bool absorb_dpool =
        opts.use_dspark && w.dspark.present() &&
        (other_active == 0 || (in_dpool_tail && static_cast<size_t>(slot_id) < batch_spec_max_b()));
    const bool rings_ready =
        (start > 0) &&
        (start == static_cast<size_t>(st.prefill_plan.resume_pos) || st.prefill_replay == 0 ||
         start >= st.prefill_replay + static_cast<size_t>(cfg.window));
    const bool use_fast_tail =
        rings_ready && (n <= kRingExtra) && (n <= kRoundMaxRows) &&
        ((start % prefix_align()) == 0);

    size_t next_start = 0, next_n = 0;
    if (start + n < seq_len) {
      const size_t ns = start + n;
      size_t nlim = seq_len;
      if (slot_id == 0 && st.prefill_plan.split_pos > ns && st.prefill_plan.split_pos < seq_len) {
        nlim = st.prefill_plan.split_pos;
      }
      const size_t nn = std::min(max_chunk, nlim - ns);
      const bool next_rings_ready =
          (ns > 0) &&
          (ns == static_cast<size_t>(st.prefill_plan.resume_pos) || st.prefill_replay == 0 ||
           ns >= st.prefill_replay + static_cast<size_t>(cfg.window));
      const bool next_fast_tail =
          next_rings_ready && (nn <= kRingExtra) && (nn <= kRoundMaxRows) &&
          ((ns % prefix_align()) == 0);
      if (!next_fast_tail && nn > 0) {
        next_start = ns;
        next_n = nn;
      }
    }

    std::chrono::steady_clock::time_point t_step0{};
    if (prof_on) t_step0 = std::chrono::steady_clock::now();
    if (!send_step_prefill_slot_cmd(slot_id, start, n, st.prefill_replay, hit_split,
                                    st.prefill_plan.split_slot, hit_end, st.prefill_plan.end_slot,
                                    absorb_dpool, use_fast_tail, next_start, next_n, err)) {
      return false;
    }
    if (!apply_step_prefill_slot_local(slot_id, start, n, st.prefill_replay, hit_split,
                                       st.prefill_plan.split_slot, hit_end,
                                       st.prefill_plan.end_slot, absorb_dpool, use_fast_tail,
                                       next_start, next_n, err)) {
      return false;
    }
    if (prof_on) {
      cudaStreamSynchronize(stream);
      const double step_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0)
              .count();
      std::fprintf(stderr,
                   "DSV41_STEP_PREFILL_SLOT(slot=%d resume_pos=%u start=%zu n=%zu seq=%zu "
                   "other_active=%zu absorb_dpool=%d use_fast_tail=%d split=%d end=%d): "
                   "step=%.2fms\n",
                   slot_id, st.prefill_plan.resume_pos, start, n, seq_len, other_active,
                   absorb_dpool ? 1 : 0, use_fast_tail ? 1 : 0, hit_split ? 1 : 0,
                   hit_end ? 1 : 0, step_ms);
    }

    offset = static_cast<int>(start + n);
    if (start + n < seq_len) {
      done = false;
      first_token = 0;
      return true;
    }

    // Final chunk done: sample first_token on Rank 0
    st.rng_seed = params.seed;
    st.rng.seed(params.seed);
    st.rng_seeded = true;
    const bool greedy = (params.temperature <= 1e-5f);
    if (greedy) {
      launch_argmax_rows_f32(ch.head_g, cfg.vocab, cfg.vocab, 1, amax_dev, cu_stream());
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after step_prefill_slot failed";
        return false;
      }
      uint32_t tok_u32 = 0;
      cudaMemcpy(&tok_u32, reinterpret_cast<const void*>(amax_dev), 4, cudaMemcpyDeviceToHost);
      first_token = static_cast<int32_t>(tok_u32);
    } else {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after step_prefill_slot failed";
        return false;
      }
      cudaMemcpy(host_logits.data(), reinterpret_cast<const void*>(ch.head_g),
                 cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost);
      first_token = sample_logits_host(host_logits.data(), params, st.rng);
    }

    st.prefilling = false;
    st.active = true;
    done = true;
    return true;
  }

  bool decode_batch_slots(const std::vector<int>& slot_ids,
                          const std::vector<int32_t>& input_tokens,
                          const std::vector<Dsv41GenerateParams>& params,
                          std::vector<int32_t>& out_tokens, std::string& err) {
    if (split.rank != 0) {
      err = "decode_batch_slots must be called on rank 0";
      return false;
    }
    const size_t B = slot_ids.size();
    if (B == 0 || B > kRoundMaxRows || input_tokens.size() != B || params.size() != B) {
      err = "invalid decode_batch_slots arguments";
      return false;
    }
    sync_persistent_engram_for_slots(slot_ids.data(), B);
    int rslots[kRoundMaxRows]{};
    int64_t rids[kRoundMaxRows]{};
    int64_t rpos[kRoundMaxRows]{};
    const int ng = cfg.engram_ngram;
    std::vector<int32_t> tails(B * static_cast<size_t>(ng), -1);
    bool all_greedy = true;

    for (size_t i = 0; i < B; ++i) {
      const int s = slot_ids[i];
      if (s < 0 || static_cast<size_t>(s) >= slots.size() || !slots[s].active) {
        err = "decode_batch_slots inactive or invalid slot_id";
        return false;
      }
      auto& st = slots[s];
      if (st.seq.size() + 1 > slot_cap) {
        err = "slot_cap exceeded during decode_batch_slots";
        return false;
      }
      const size_t p = st.seq.size();
      st.seq.push_back(input_tokens[i]);
      rslots[i] = s;
      rids[i] = input_tokens[i];
      rpos[i] = static_cast<int64_t>(p);
      for (int sh = 0; sh < ng; ++sh) {
        tails[i * static_cast<size_t>(ng) + static_cast<size_t>(sh)] =
            (p >= static_cast<size_t>(sh)) ? st.seq[p - static_cast<size_t>(sh)] : -1;
      }
      if (params[i].temperature > 1e-5f) all_greedy = false;
    }

    uint8_t batch_mode = 2u;
    for (size_t i = 0; i < B; ++i) {
      const auto& st = slots[slot_ids[i]];
      batch_mode = std::min(batch_mode, slot_decode_mode(st));
    }
    const bool absorb_dpool = opts.use_dspark && w.dspark.present() && (B <= batch_spec_max_b());
    if (!send_batch_decode_cmd(rslots, rids, rpos, tails.data(), B, absorb_dpool, all_greedy, err,
                               batch_mode))
      return false;
    if (!verify_round_core(nullptr, 0, tails.data(), rslots, rids, rpos, B, false, absorb_dpool,
                           err, 0, all_greedy, 0, 0, batch_mode, 0ull)) {
      return false;
    }

    out_tokens.resize(B);
    if (all_greedy) {
      if (cudaMemcpyAsync(pin_amax, reinterpret_cast<const void*>(amax_dev), B * 4,
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after decode_batch_slots failed";
        return false;
      }
      for (size_t i = 0; i < B; ++i) out_tokens[i] = static_cast<int32_t>(pin_amax[i]);
    } else {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after decode_batch_slots failed";
        return false;
      }
      cudaMemcpy(host_logits.data(), reinterpret_cast<const void*>(rd.logits),
                 B * cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < B; ++i) {
        auto& st = slots[slot_ids[i]];
        if (!st.rng_seeded) {
          st.rng.seed(params[i].seed);
          st.rng_seeded = true;
        }
        out_tokens[i] = sample_logits_host(host_logits.data() + i * cfg.vocab, params[i], st.rng);
      }
    }
    for (size_t i = 0; i < B; ++i) {
      auto& st = slots[slot_ids[i]];
      if (input_tokens[i] == kThinkCloseId) st.in_think = false;
      else if (input_tokens[i] == kThinkOpenId) st.in_think = true;
      if (is_dsml_token(input_tokens[i])) st.dsml_exact_rem = 24;
      if (out_tokens[i] == kThinkCloseId) st.in_think = false;
      else if (out_tokens[i] == kThinkOpenId) st.in_think = true;
      if (is_dsml_token(out_tokens[i])) st.dsml_exact_rem = 24;
      else if (st.dsml_exact_rem > 0) --st.dsml_exact_rem;
    }
    return true;
  }

  bool decode_single_slot_spec(int slot_id, int32_t input_token, const Dsv41GenerateParams& params,
                               int max_steps, std::vector<int32_t>& out_tokens, std::string& err) {
    out_tokens.clear();
    if (split.rank != 0) {
      err = "decode_single_slot_spec must be called on rank 0";
      return false;
    }
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots.size() || !slots[slot_id].active) {
      err = "decode_single_slot_spec inactive or invalid slot_id";
      return false;
    }
    const bool greedy = (params.temperature <= 1e-5f);
    if (!greedy || max_steps < 2) {
      return true;  // clean fallback to decode_batch_slots
    }
    const bool mode_none = (opts.spec_mode == "none");
    const bool mode_copy = (opts.spec_mode == "copy");
    const bool mode_dspark = (opts.spec_mode == "dspark");
    const bool use_dspark_spec = !mode_none && !mode_copy && opts.use_dspark &&
                                 w.dspark.present() && slots[slot_id].dpool.valid;
    const bool use_sam_spec = !mode_none && !mode_dspark && opts.dual_sam;
    if (!use_dspark_spec && !use_sam_spec) {
      return true;  // clean fallback
    }

    auto& st = slots[slot_id];
    sync_persistent_engram_for_slots(&slot_id, 1);
    const size_t base_pos = st.seq.size();
    if (base_pos + 2 > slot_cap) return true;
    const size_t remaining = std::min<size_t>(static_cast<size_t>(max_steps), slot_cap - base_pos);
    if (remaining < 2) return true;

    size_t k_draft = 0;
    size_t k_alt = 0;
    bool used_sam = false;
    int64_t drafts[kMaxDraftBlock]{};
    int64_t alt_drafts[2]{-1, -1};
    float confs[kMaxDraftBlock]{};

    if (use_sam_spec && remaining >= 8) {
      if (!st.sam_indexed &&
          st.prompt_len < static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        dual_sam.index_prompt(slot_id, st.seq.data(), static_cast<int32_t>(st.prompt_len));
        st.sam_indexed = true;
      }
      if (st.sam_cooldown > 0) {
        --st.sam_cooldown;
      } else {
        const int32_t req_k = static_cast<int32_t>(
            std::min<size_t>({kMaxDraftBlock, kRoundMaxRows - 1, remaining - 1}));
        if (req_k >= 2 && st.seq.size() + 1 >= 4) {
          st.seq.push_back(input_token);
          int32_t sam_draft[kMaxDraftBlock]{};
          const int32_t raw_k = dual_sam.query_from_tail(
              slot_id, st.seq.data(), static_cast<int32_t>(st.seq.size()),
              static_cast<int32_t>(std::max(4, opts.dual_sam_min_match)), 64, req_k,
              static_cast<int32_t>(st.prompt_len), sam_draft, nullptr);
          int32_t valid_k = 0;
          while (valid_k < raw_k && !is_stop_token(sam_draft[valid_k], params)) ++valid_k;
          if (valid_k >= 2) {
            k_draft = static_cast<size_t>(valid_k);
            for (int32_t j = 0; j < valid_k; ++j) drafts[j] = static_cast<int64_t>(sam_draft[j]);
            used_sam = true;
          } else {
            static const bool gen_sam_on = [] {
              const char* e = std::getenv("BLACKFOLD_DSV41_GEN_SAM");
              return !e || e[0] != '0';
            }();
            if (gen_sam_on && st.seq.size() > st.prompt_len + 32 &&
                st.seq.size() < static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
              bf::DualSamQueryResult gres{};
              const int32_t g_req = std::min<int32_t>(req_k, 15);
              const int32_t g_raw = gen_sam.query_and_update(
                  slot_id, st.seq.data(), static_cast<int32_t>(st.seq.size()),
                  /*min_match=*/16, /*max_match=*/64, g_req, /*prompt_bound=*/0, sam_draft, &gres);
              int32_t g_valid = 0;
              while (g_valid < g_raw && !is_stop_token(sam_draft[g_valid], params)) ++g_valid;
              if (gres.match_len >= 16 && g_valid >= 15) {
                // Fire gen_sam ONLY on >=16-token verbatim copy spans so short boilerplate
                // (JSON keys / code idioms) stays on fast DSpark + relaxed verify.
                const int32_t snap_k = 15;
                k_draft = static_cast<size_t>(snap_k);
                for (int32_t j = 0; j < snap_k; ++j) {
                  drafts[j] = static_cast<int64_t>(sam_draft[j]);
                }
                used_sam = true;
              }
            }
          }
          st.seq.pop_back();
        }
      }
    }

    if (input_token == kThinkCloseId) {
      st.in_think = false;
      st.answer_start_pos = base_pos + 1;
    } else if (input_token == kThinkOpenId) {
      st.in_think = true;
    }
    if (is_dsml_token(input_token)) st.dsml_exact_rem = 24;
    const size_t bkt_s = bucket_for(base_pos + 16, slot_cap);
    const bool is_long_s = (bkt_s >= 32768);
    const bool is_opening_s = (base_pos < st.prompt_len + 8u);
    const uint8_t dec_mode =
        (st.exact_lock || is_long_s || is_opening_s) ? 0u : slot_decode_mode(st);
    const bool is_long_think_s = (bkt_s >= 16384 && dec_mode == 1u);
    const bool relax_active =
        !is_long_s && !is_long_think_s &&
        (effective_relax_margin(dec_mode, /*is_batched=*/false) > 0.0f);
    const double conf_pow =
        relax_active ? ((dec_mode == 1u) ? think_relax_conf_pow_cfg() : relax_conf_pow_cfg())
                     : 1.0;

    using SpecClock = std::chrono::steady_clock;
    static const bool spec_log = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_LOG");
      return e && e[0] == '1';
    }();
    double sl_draft_ms = 0.0;
    if (!used_sam && use_dspark_spec) {
      static const size_t relax_base_blk =
          parse_env_size_clamped("BLACKFOLD_DSV41_RELAX_BASE_BLK", 7, kMaxDraftBlock);
      static const size_t think_base_blk =
          parse_env_size_clamped("BLACKFOLD_DSV41_THINK_BASE_BLK", 5, kMaxDraftBlock);
      static const size_t relax_hot_blk =
          parse_env_size_clamped("BLACKFOLD_DSV41_RELAX_HOT_BLK", 7, kMaxDraftBlock);
      static const size_t answer_hot_blk =
          parse_env_size_clamped("BLACKFOLD_DSV41_ANSWER_HOT_BLK", 7, kMaxDraftBlock);
      static const size_t answer_super_hot_blk = std::max(
          answer_hot_blk,
          parse_env_size_clamped("BLACKFOLD_DSV41_ANSWER_SUPER_HOT_BLK", 11, kMaxDraftBlock));
      static const size_t answer_super_hot_streak = std::max<size_t>(
          1, parse_env_size_clamped("BLACKFOLD_DSV41_ANSWER_SUPER_HOT_STREAK", 2, 64));
      const size_t base_blk = (dec_mode == 1u) ? think_base_blk : relax_base_blk;
      const size_t hot_blk =
          (dec_mode == 2u)
              ? ((st.dspark_hot && st.answer_full_streak >= answer_super_hot_streak)
                     ? answer_super_hot_blk
                     : answer_hot_blk)
              : relax_hot_blk;
      const size_t target_blk =
          relax_active ? (st.dspark_hot ? hot_blk : base_blk)
                       : (st.dspark_hot ? dspark_hot_block(cfg.dspark_block)
                                        : dspark_base_block(cfg.dspark_block));
      const size_t steps = std::min<size_t>({target_blk, dr.n, kMaxDraftBlock, remaining - 1});
      if (steps >= 1) {
        const auto td0 = spec_log ? SpecClock::now() : SpecClock::time_point{};
        const int64_t q0 = static_cast<int64_t>(base_pos);
        float s1 = 0.0f, s2 = 0.0f;
        static const bool spec_tree_enabled_b1 = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_TREE");
          return e && e[0] == '1';
        }();
        if (!send_draft_cmd(slot_id, input_token, q0, steps, err)) return false;
        if (!draft_pass(slot_id, input_token, q0, steps, drafts, confs, true, err,
                        spec_tree_enabled_b1 ? &alt_drafts[0] : nullptr,
                        spec_tree_enabled_b1 ? &s1 : nullptr,
                        spec_tree_enabled_b1 ? &s2 : nullptr))
          return false;
        if (spec_log) {
          sl_draft_ms = std::chrono::duration<double, std::milli>(SpecClock::now() - td0).count();
        }
        k_draft = choose_k_single(confs, steps, conf_pow);
        if (k_draft >= remaining) k_draft = remaining - 1;
        // Snap k_draft in {8, 10} -> {7, 9, 11} and {12..14} -> {11, 15} to minimize graph captures.
        if (k_draft == 8 || (k_draft >= 9 && k_draft <= 10 && steps > 9)) {
          double surv = 1.0, exp7 = 1.0, exp9 = 1.0, exp11 = 1.0;
          for (size_t kk = 1; kk <= steps && kk <= 11; ++kk) {
            double p = 1.0 / (1.0 + std::exp(-static_cast<double>(confs[kk - 1])));
            if (conf_pow != 1.0) p = std::pow(p, conf_pow);
            surv *= p;
            if (kk <= 7) exp7 += surv;
            if (kk <= 9) exp9 += surv;
            exp11 += surv;
          }
          const bool can9 = (steps >= 9 && remaining > 9);
          const bool can11 = (steps >= 11 && remaining > 11);
          const double r7 = exp7 / (kRoundMs[7] + kDraftMs);
          const double r9 = can9 ? (exp9 / (kRoundMs[9] + kDraftMs + 0.44)) : -1.0;
          const double r11 = can11 ? (exp11 / (kRoundMs[11] + kDraftMs + 0.88)) : -1.0;
          k_draft = (r11 > r9 && r11 > r7) ? 11 : ((r9 > r7) ? 9 : 7);
        } else if (k_draft >= 12 && k_draft <= 14) {
          double surv = 1.0, exp11 = 1.0, exp15 = 1.0;
          for (size_t kk = 1; kk <= steps && kk <= 15; ++kk) {
            double p = 1.0 / (1.0 + std::exp(-static_cast<double>(confs[kk - 1])));
            if (conf_pow != 1.0) p = std::pow(p, conf_pow);
            surv *= p;
            if (kk <= 11) exp11 += surv;
            exp15 += surv;
          }
          const bool can15 = (steps >= 15 && remaining > 15);
          const double r11 = exp11 / (kRoundMs[11] + kDraftMs);
          const double r15 = can15 ? (exp15 / (kRoundMs[15] + kDraftMs)) : -1.0;
          k_draft = (r15 > r11) ? 15 : 11;
        }
        // Wave AL: Lossless 2-branch speculative tree (k_alt = 1) using alt_1 + (s1, s2)
        // already extracted inside draft_pass CUDA graph (zero extra RPC/sync!).
        static const bool spec_tree_on = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_TREE");
          return e && e[0] == '1';
        }();
        static const double spec_tree_p1_max = [] {
          if (const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_TREE_P1MAX"); e && e[0]) {
            const double v = std::strtod(e, nullptr);
            if (v > 0.0 && v < 1.0) return v;
          }
          return 0.88;
        }();
        static const bool spec_tree_relax_on = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_TREE_RELAX");
          return !e || e[0] != '0';
        }();
        const double p1_raw = 1.0 / (1.0 + std::exp(-static_cast<double>(confs[0])));
        const double p1 = (conf_pow != 1.0) ? std::pow(p1_raw, conf_pow) : p1_raw;
        if (spec_tree_on && (!relax_active || spec_tree_relax_on) && w.is_native && steps >= 2 &&
            remaining >= 6 && k_draft >= 1 && k_draft <= 5 &&
            p1 < (relax_active ? 0.72 : spec_tree_p1_max) && alt_drafts[0] >= 0 &&
            alt_drafts[0] != drafts[0]) {
          const double ratio_21 =
              std::exp(std::max(-20.0, std::min(0.0, static_cast<double>(s2 - s1))));
          const double p_alt1 = std::min(1.0 - p1, p1 * ratio_21);
          double surv_m[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          double exp_m[6]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          for (size_t km = 1; km <= 5 && km <= steps; ++km) {
            double pm = 1.0 / (1.0 + std::exp(-static_cast<double>(confs[km - 1])));
            if (conf_pow != 1.0) pm = std::pow(pm, conf_pow);
            surv_m[km] = surv_m[km - 1] * pm;
            exp_m[km] = exp_m[km - 1] + surv_m[km];
          }
          size_t best_km = k_draft;
          size_t best_ka = 0;
          double best_rate = (1.0 + exp_m[k_draft]) / (kRoundMs[k_draft] + kDraftMs);
          static const double spec_tree_ov_ms = [] {
            if (const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_TREE_OV_MS"); e && e[0]) {
              const double v = std::strtod(e, nullptr);
              if (v >= 0.0 && v <= 5.0) return v;
            }
            return 0.05;
          }();
          // Evaluate k_alt = 1 across km in {1..5} (only 5 tree graph keys total!)
          for (size_t km = 1; km <= std::min<size_t>(5, steps); ++km) {
            if (1 + km + 1 > 7) continue;
            // Honest overhead: 4-split alt attn (~0.20ms) + amortized commit (~0.05ms)
            const double rate = (1.0 + exp_m[km] + p_alt1) /
                                (kRoundMs[km + 1] + kDraftMs + spec_tree_ov_ms);
            if (rate > best_rate) {
              best_rate = rate;
              best_km = km;
              best_ka = 1;
            }
          }
          if (best_ka > 0) {
            k_draft = best_km;
            k_alt = 1;
          }
        }
      }
    }

    if (k_draft == 0 && !use_dspark_spec) {
      return true;  // let decode_batch_slots run 1-token step cleanly
    }

    // If any drafted token enters DSML tool-call markup, force exact top-6 MoE & zero relaxation
    // for this round so tool-call headers (<｜DSML｜ calls> / invoke / parameter) stay exact.
    uint8_t eff_dec_mode = dec_mode;
    bool eff_relax_active = relax_active;
    if (eff_dec_mode != 0u) {
      for (size_t j = 0; j < k_draft; ++j) {
        if (is_dsml_token(static_cast<int32_t>(drafts[j]))) {
          eff_dec_mode = 0u;
          eff_relax_active = false;
          break;
        }
      }
    }

    const size_t alt_row0 = 1 + k_draft;
    const size_t R = alt_row0 + k_alt;
    int64_t rids[kRoundMaxRows]{};
    int64_t rpos[kRoundMaxRows]{};
    rids[0] = input_token;
    rpos[0] = static_cast<int64_t>(base_pos);
    for (size_t j = 0; j < k_draft; ++j) {
      rids[1 + j] = drafts[j];
      rpos[1 + j] = static_cast<int64_t>(base_pos + 1 + j);
    }
    for (size_t a = 0; a < k_alt; ++a) {
      rids[alt_row0 + a] = alt_drafts[a];
      rpos[alt_row0 + a] = static_cast<int64_t>(base_pos + 1 + a);
    }

    uint64_t relax_mask = 0ull;
    if (eff_relax_active && !used_sam && k_draft > 0) {
      // Build virtual sequence to guard against 4-gram repetition loops on relaxed draft accepts.
      std::vector<int32_t> tmp_seq;
      const size_t tail_keep = std::min<size_t>(st.seq.size(), 2052);
      const size_t tail_base = st.seq.size() - tail_keep;
      const size_t tmp_min_pos = (st.prompt_len > tail_base) ? (st.prompt_len - tail_base) : 0u;
      tmp_seq.reserve(tail_keep + 1 + k_draft);
      tmp_seq.insert(tmp_seq.end(), st.seq.end() - tail_keep, st.seq.end());
      tmp_seq.push_back(input_token);
      for (size_t j = 0; j < k_draft; ++j) {
        const int32_t dtok = static_cast<int32_t>(drafts[j]);
        const size_t tok_pos = base_pos + j;
        const bool in_exact_opening = (tok_pos < st.prompt_len + 8u) ||
                                      (!st.in_think && tok_pos < st.answer_start_pos + 16u);
        const bool ok_relax = (!in_exact_opening && dtok >= 3 && dtok < 128800 &&
                               !is_stop_token(dtok, params) &&
                               !is_dsml_token(dtok) && dtok != kThinkOpenId &&
                               dtok != kThinkCloseId &&
                               !has_recent_repeat_4gram(tmp_seq, tmp_seq.size(), dtok, 2048,
                                                        tmp_min_pos));
        if (ok_relax) relax_mask |= (1ull << j);
        tmp_seq.push_back(dtok);
      }
    }

    const auto tv0 = spec_log ? SpecClock::now() : SpecClock::time_point{};
    const bool absorb_dpool = opts.use_dspark && w.dspark.present();
    if (k_alt > 0) {
      // Build exact per-row Engram n-gram tails for root + main branch + alt branch!
      const int ng = cfg.engram_ngram;
      std::vector<int32_t> tails(R * static_cast<size_t>(ng), -1);
      auto fill_tail = [&](size_t row, const int64_t* branch_toks, size_t branch_len) {
        // Virtual sequence ends with st.seq[0..base_pos-1], input_token, branch_toks[0..branch_len-1]
        for (int sh = 0; sh < ng; ++sh) {
          int32_t val = -1;
          if (static_cast<size_t>(sh) < branch_len) {
            val = static_cast<int32_t>(branch_toks[branch_len - 1 - static_cast<size_t>(sh)]);
          } else {
            const size_t rem_sh = static_cast<size_t>(sh) - branch_len;
            if (rem_sh == 0) {
              val = input_token;
            } else if (base_pos >= rem_sh) {
              val = st.seq[base_pos - rem_sh];
            }
          }
          tails[row * static_cast<size_t>(ng) + static_cast<size_t>(sh)] = val;
        }
      };
      fill_tail(0, nullptr, 0);
      for (size_t j = 0; j < k_draft; ++j) fill_tail(1 + j, drafts, j + 1);
      for (size_t a = 0; a < k_alt; ++a) fill_tail(alt_row0 + a, alt_drafts, a + 1);
      int rslots[kRoundMaxRows]{};
      for (size_t i = 0; i < R; ++i) rslots[i] = slot_id;
      if (!send_verify_tree_slot_cmd(slot_id, absorb_dpool, true, k_alt, alt_row0, rids, rpos,
                                     tails.data(), R, err, eff_dec_mode, relax_mask)) {
        return false;
      }
      if (!verify_round_core(nullptr, 0, tails.data(), rslots, rids, rpos, R, false, absorb_dpool,
                             err, 0, true, k_alt, alt_row0, eff_dec_mode, relax_mask)) {
        return false;
      }
    } else {
      for (size_t j = 0; j < R; ++j) st.seq.push_back(static_cast<int32_t>(rids[j]));
      if (!send_verify_slot_cmd(slot_id, absorb_dpool, true, st.seq, rids, rpos, R, err,
                                eff_dec_mode, relax_mask))
        return false;
      if (!verify_round(st.seq.data(), st.seq.size(), rids, rpos, R, err, 0, slot_id, false,
                        absorb_dpool, true, eff_dec_mode, relax_mask)) {
        return false;
      }
    }

    if (cudaMemcpyAsync(pin_amax, reinterpret_cast<const void*>(amax_dev), R * 4,
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "sync after decode_single_slot_spec failed";
      return false;
    }
    const double sl_verify_ms =
        spec_log ? std::chrono::duration<double, std::milli>(SpecClock::now() - tv0).count() : 0.0;

    size_t accepted = 0;
    bool alt_won = false;
    bool stop_now = false;
    int32_t next_pending = static_cast<int32_t>(pin_amax[0]);
    if (k_alt > 0 && next_pending != static_cast<int32_t>(drafts[0]) &&
        next_pending == static_cast<int32_t>(alt_drafts[0])) {
      // ALT BRANCH WON!! Exact lossless commit of 1..2 alt KV + dpool rows!
      alt_won = true;
      st.seq.push_back(input_token);
      for (size_t a = 0; a < k_alt; ++a) {
        const int32_t tok = (a == 0) ? next_pending : static_cast<int32_t>(pin_amax[alt_row0 + a - 1]);
        if (tok == static_cast<int32_t>(alt_drafts[a])) {
          ++accepted;
          st.seq.push_back(tok);
          out_tokens.push_back(tok);
          if (is_stop_token(tok, params) || static_cast<int>(out_tokens.size()) >= max_steps) {
            stop_now = true;
            break;
          }
          next_pending = static_cast<int32_t>(pin_amax[alt_row0 + a]);
        } else {
          next_pending = tok;
          break;
        }
      }
      if (!send_commit_alt_kv_cmd(slot_id, static_cast<int64_t>(base_pos), accepted, alt_row0,
                                  absorb_dpool, err)) {
        return false;
      }
      if (!commit_alt_kv_local(slot_id, static_cast<int64_t>(base_pos), accepted, alt_row0,
                               absorb_dpool, err)) {
        return false;
      }
      st.dspark_hot = false;
      st.answer_full_streak = 0;
    } else {
      if (k_alt > 0) {
        st.seq.push_back(input_token);
        for (size_t j = 0; j < k_draft; ++j) st.seq.push_back(static_cast<int32_t>(drafts[j]));
      }
      for (size_t j = 0; j < k_draft; ++j) {
        const int32_t tok = static_cast<int32_t>(pin_amax[j]);
        if (tok == static_cast<int32_t>(drafts[j])) {
          ++accepted;
          out_tokens.push_back(tok);
          if (is_stop_token(tok, params) || static_cast<int>(out_tokens.size()) >= max_steps) {
            stop_now = true;
            break;
          }
          next_pending = static_cast<int32_t>(pin_amax[j + 1]);
        } else {
          next_pending = tok;
          break;
        }
      }
      if (used_sam && accepted + 1 < 3) {
        st.sam_cooldown = 1;
      }
      if (!used_sam) {
        const bool near_full_ans =
            (dec_mode == 2u && k_draft >= 7 && accepted + 1 >= k_draft);
        st.dspark_hot = (k_draft >= 5 && accepted == k_draft) ||
                        (near_full_ans && st.answer_full_streak >= 1);
        if (dec_mode == 2u && k_draft >= 7 && accepted == k_draft) {
          ++st.answer_full_streak;
        } else if (!near_full_ans) {
          st.answer_full_streak = 0;
        }
      } else if (dec_mode != 2u || accepted < k_draft) {
        st.answer_full_streak = 0;
      }
      st.seq.resize(base_pos + 1 + accepted);
    }
    if (!stop_now && static_cast<int>(out_tokens.size()) < max_steps) {
      out_tokens.push_back(next_pending);
    }
    apply_think_guard(st, input_token, max_steps, params, out_tokens);
    note_slot_tokens(st, out_tokens);
    if (spec_log) {
      std::fprintf(stderr,
                   "DSV41_SPEC_ROUND(B=1 R=%zu sam=%d tree=%zu/%zu alt=%d): draft=%.2fms "
                   "verify=%.2fms acc=%zu/%zu emit=%zu\n",
                   R, used_sam ? 1 : 0, k_draft, k_alt, alt_won ? 1 : 0, sl_draft_ms, sl_verify_ms,
                   accepted, alt_won ? k_alt : k_draft, out_tokens.size());
    }
    return true;
  }

  bool decode_batch_slots_spec(const std::vector<int>& slot_ids,
                               const std::vector<int32_t>& input_tokens,
                               const std::vector<Dsv41GenerateParams>& params,
                               const std::vector<int>& max_steps,
                               std::vector<std::vector<int32_t>>& out_tokens, std::string& err) {
    out_tokens.clear();
    if (split.rank != 0) {
      err = "decode_batch_slots_spec must be called on rank 0";
      return false;
    }
    const size_t B = slot_ids.size();
    if (B == 0 || B > kRoundMaxRows || input_tokens.size() != B || params.size() != B ||
        max_steps.size() != B) {
      err = "invalid decode_batch_slots_spec arguments";
      return false;
    }
    if (B == 1) {
      std::vector<int32_t> single_out;
      if (!decode_single_slot_spec(slot_ids[0], input_tokens[0], params[0], max_steps[0],
                                   single_out, err)) {
        return false;
      }
      if (!single_out.empty()) {
        out_tokens.resize(1);
        out_tokens[0] = std::move(single_out);
      }
      return true;
    }
    const size_t tier_k_cap = batch_spec_k_cap(B);
    if (B > batch_spec_max_b() || tier_k_cap == 0) {
      return true;  // clean fallback to fixed-shape CUDA-graphed decode_batch_slots
    }

    const bool mode_none = (opts.spec_mode == "none");
    const bool mode_copy = (opts.spec_mode == "copy");
    const bool mode_dspark = (opts.spec_mode == "dspark");
    const bool use_dspark_spec = !mode_none && !mode_copy && opts.use_dspark && w.dspark.present();
    const bool use_sam_spec = !mode_none && !mode_dspark && opts.dual_sam;
    if (!use_dspark_spec && !use_sam_spec) {
      return true;  // clean fallback to decode_batch_slots
    }

    std::vector<size_t> base_pos(B, 0);
    std::vector<size_t> remaining(B, 0);
    std::vector<bool> greedy(B, false);
    std::vector<bool> spec_eligible(B, false);
    bool all_greedy = true;
    size_t n_spec = 0;

    for (size_t b = 0; b < B; ++b) {
      const int s = slot_ids[b];
      if (s < 0 || static_cast<size_t>(s) >= slots.size() || !slots[s].active) {
        err = "decode_batch_slots_spec inactive or invalid slot_id";
        return false;
      }
      const auto& st = slots[s];
      if (st.seq.size() + 1 > slot_cap) {
        err = "slot_cap exceeded during decode_batch_slots_spec";
        return false;
      }
      base_pos[b] = st.seq.size();
      const size_t ctx_rem = slot_cap - base_pos[b];
      remaining[b] = std::min<size_t>(static_cast<size_t>(std::max(1, max_steps[b])), ctx_rem);
      greedy[b] = (params[b].temperature <= 1e-5f);
      if (!greedy[b]) all_greedy = false;
      const bool can_slot_spec =
          greedy[b] && remaining[b] >= 2 && (use_sam_spec || (use_dspark_spec && st.dpool.valid));
      spec_eligible[b] = can_slot_spec;
      if (can_slot_spec) ++n_spec;
    }
    if (n_spec == 0 || kRoundMaxRows <= B) {
      return true;  // clean fallback to decode_batch_slots
    }
    sync_persistent_engram_for_slots(slot_ids.data(), B);

    const size_t extra_budget = kRoundMaxRows - B;
    const size_t base_share = extra_budget / n_spec;
    size_t rem_share = extra_budget % n_spec;
    std::vector<size_t> k_cap(B, 0);
    for (size_t b = 0; b < B; ++b) {
      if (!spec_eligible[b]) continue;
      size_t share = base_share + (rem_share > 0 ? 1u : 0u);
      if (rem_share > 0) --rem_share;
      k_cap[b] =
          std::min<size_t>({kMaxDraftBlock, kRingExtra - 1, remaining[b] - 1, share, tier_k_cap});
    }

    std::vector<size_t> k_draft(B, 0);
    std::vector<bool> used_sam(B, false);
    std::vector<std::array<int64_t, kMaxDraftBlock>> drafts(B);
    std::vector<std::array<float, kMaxDraftBlock>> draft_surv(B);
    std::vector<size_t> cand_kmax(B, 0);

    // 1. Prompt-bounded Dual-SAM v2 per-slot suffix check (0.04 us/slot on Rank 0)
    if (use_sam_spec) {
      for (size_t b = 0; b < B; ++b) {
        if (!spec_eligible[b] || k_cap[b] < 2 || remaining[b] < 8) continue;
        const int s = slot_ids[b];
        auto& st = slots[s];
        if (!st.sam_indexed &&
            st.prompt_len < static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
          dual_sam.index_prompt(s, st.seq.data(), static_cast<int32_t>(st.prompt_len));
          st.sam_indexed = true;
        }
        if (st.sam_cooldown > 0) {
          --st.sam_cooldown;
          continue;
        }
        if (st.seq.size() + 1 < 4) continue;
        st.seq.push_back(input_tokens[b]);
        int32_t sam_draft[kMaxDraftBlock]{};
        const int32_t raw_k = dual_sam.query_from_tail(
            s, st.seq.data(), static_cast<int32_t>(st.seq.size()),
            static_cast<int32_t>(std::max(4, opts.dual_sam_min_match)), 64,
            static_cast<int32_t>(k_cap[b]), static_cast<int32_t>(st.prompt_len), sam_draft,
            nullptr);
        st.seq.pop_back();
        int32_t valid_k = 0;
        while (valid_k < raw_k && !is_stop_token(sam_draft[valid_k], params[b])) ++valid_k;
        if (valid_k >= 2) {
          k_draft[b] = static_cast<size_t>(valid_k);
          cand_kmax[b] = static_cast<size_t>(valid_k);
          float s_acc = 1.0f;
          for (int32_t j = 0; j < valid_k; ++j) {
            drafts[b][j] = static_cast<int64_t>(sam_draft[j]);
            s_acc *= 0.92f;
            draft_surv[b][j] = s_acc;
          }
          used_sam[b] = true;
        }
      }
    }

    // 2. Batched DSpark drafting (up to 8 streams per CUDA graph call) for remaining greedy slots
    using SpecClock = std::chrono::steady_clock;
    static const bool spec_log = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_LOG");
      return e && e[0] == '1';
    }();
    double sl_draft_ms = 0.0;
    static const bool bucketed_spec_on = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_BUCKETED_SPEC");
      return !e || e[0] != '0';
    }();
    if (use_dspark_spec) {
      std::vector<size_t> ds_idx;
      ds_idx.reserve(B);
      size_t max_possible_drafts = 0;
      for (size_t b = 0; b < B; ++b) {
        max_possible_drafts += k_draft[b];
        if (!spec_eligible[b] || used_sam[b] || k_cap[b] == 0) continue;
        if (!slots[slot_ids[b]].dpool.valid) continue;
        ds_idx.push_back(b);
        max_possible_drafts += std::min<size_t>({dr.n, kMaxDraftBlock, k_cap[b]});
      }
      if (B >= 3 && max_possible_drafts < B) {
        return true;  // clean fallback to fast 1-token CUDA-graphed decode_batch_slots
      }
      for (size_t off = 0; off < ds_idx.size(); off += kMaxDraftBatch) {
        const size_t N = std::min<size_t>(kMaxDraftBatch, ds_idx.size() - off);
        int g_slots[kMaxDraftBatch]{};
        int64_t g_toks[kMaxDraftBatch]{};
        int64_t g_q0[kMaxDraftBatch]{};
        size_t g_steps = 1;
        for (size_t j = 0; j < N; ++j) {
          const size_t b = ds_idx[off + j];
          g_slots[j] = slot_ids[b];
          g_toks[j] = input_tokens[b];
          g_q0[j] = static_cast<int64_t>(base_pos[b]);
          g_steps = std::max(g_steps, std::min<size_t>({dr.n, kMaxDraftBlock, k_cap[b]}));
        }
        g_steps = std::min<size_t>(g_steps, std::max<size_t>(1, dr.max_rows / N));
        static const size_t batch_draft_max_steps_cfg = [] {
          if (const char* e = std::getenv("BLACKFOLD_DSV41_BATCH_DRAFT_MAX_STEPS"); e && e[0]) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 1 && v <= 16) return static_cast<size_t>(v);
          }
          return size_t(0);
        }();
        const size_t batch_step_cap =
            (batch_draft_max_steps_cfg > 0) ? batch_draft_max_steps_cfg
                                            : ((B >= 4) ? size_t(5) : ((B == 3) ? size_t(6) : kMaxDraftBlock));
        g_steps = std::min<size_t>(g_steps, batch_step_cap);
        int64_t g_drafts[kMaxDraftBatch * kMaxDraftBlock]{};
        float g_confs[kMaxDraftBatch * kMaxDraftBlock]{};
        const auto td0 = spec_log ? SpecClock::now() : SpecClock::time_point{};
        if (!send_draft_batch_cmd(g_slots, g_toks, g_q0, N, g_steps, err)) return false;
        if (!draft_pass_batch(g_slots, g_toks, g_q0, N, g_steps, g_drafts, g_confs, true, err))
          return false;
        if (spec_log) {
          sl_draft_ms += std::chrono::duration<double, std::milli>(SpecClock::now() - td0).count();
        }
        for (size_t j = 0; j < N; ++j) {
          const size_t b = ds_idx[off + j];
          const size_t kmax = std::min<size_t>({g_steps, k_cap[b], remaining[b] - 1});
          cand_kmax[b] = kmax;
          const auto& stb = slots[slot_ids[b]];
          const uint8_t sb_mode = slot_decode_mode(stb);
          const bool b_relax =
              all_greedy && ((sb_mode == 2u && relax_margin_cfg() > 0.0f) ||
                             (sb_mode == 1u && think_relax_margin_cfg() > 0.0f));
          const double b_pow = b_relax ? batch_relax_conf_pow_cfg() : 1.0;
          float surv = 1.0f;
          for (size_t t = 0; t < kmax; ++t) {
            drafts[b][t] = g_drafts[j * kMaxDraftBlock + t];
            double p = 1.0 / (1.0 + std::exp(-static_cast<double>(g_confs[j * kMaxDraftBlock + t])));
            if (b_pow != 1.0) p = std::pow(p, b_pow);
            surv *= static_cast<float>(p);
            draft_surv[b][t] = surv;
          }
          if (!bucketed_spec_on || B < 2) {
            k_draft[b] = choose_k_batched(g_confs + j * kMaxDraftBlock, kmax, B);
          }
        }
      }
    }

    // Joint tail-aware greedy bucketed R selection for B >= 2:
    // Allocates verify rows to the highest-priority draft tokens across all B streams (giving a
    // bounded priority boost to lagging streams with more remaining tokens so all B streams finish
    // together and minimize straggler tail), while snapping total R to a compact set of multiples
    // of 2 (B==2) or 4 (B>=3) using the measured sublinear GB10 verify + draft latency model.
    if (bucketed_spec_on && B >= 2) {
      static const float lag_boost_cfg = [] {
        if (const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_LAG_BOOST"); e && e[0]) {
          const float v = std::strtof(e, nullptr);
          if (v >= 0.0f && v <= 10.0f) return v;
        }
        return -1.0f;
      }();
      const float lag_boost = (lag_boost_cfg >= 0.0f) ? lag_boost_cfg : ((B >= 6) ? 0.0f : 2.0f);
      static const size_t lead_cap_mid = [] {
        if (const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_LEAD_MID"); e && e[0]) {
          const long v = std::strtol(e, nullptr, 10);
          if (v >= 0 && v <= 1024) return static_cast<size_t>(v);
        }
        return size_t(0);
      }();
      static const size_t lead_cap_far = [] {
        if (const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_LEAD_FAR"); e && e[0]) {
          const long v = std::strtol(e, nullptr, 10);
          if (v >= 0 && v <= 1024) return static_cast<size_t>(v);
        }
        return size_t(0);
      }();
      static const bool eta_lag_on = [] {
        const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_ETA_LAG");
        return !e || e[0] != '0';
      }();
      size_t min_rem = remaining[0], max_rem = remaining[0];
      std::vector<float> eta(B, 0.0f);
      float min_eta = 1e30f, max_eta = -1e30f;
      for (size_t b = 0; b < B; ++b) {
        if (remaining[b] < min_rem) min_rem = remaining[b];
        if (remaining[b] > max_rem) max_rem = remaining[b];
        const float rate_b = std::max(1.5f, slots[slot_ids[b]].ema_emit);
        eta[b] = static_cast<float>(remaining[b]) / rate_b;
        if (eta[b] < min_eta) min_eta = eta[b];
        if (eta[b] > max_eta) max_eta = eta[b];
      }
      struct CandDraft {
        float prio;
        float surv;
        uint16_t b;
        uint16_t j;
      };
      std::vector<CandDraft> cands;
      cands.reserve(kRoundMaxRows);
      for (size_t b = 0; b < B; ++b) {
        const float lag =
            eta_lag_on
                ? ((max_eta > min_eta + 1e-4f) ? (eta[b] - min_eta) / (max_eta - min_eta) : 0.0f)
                : ((max_rem > min_rem)
                       ? static_cast<float>(remaining[b] - min_rem) /
                             static_cast<float>(max_rem - min_rem)
                       : 0.0f);
        const size_t ahead = (max_rem > remaining[b]) ? (max_rem - remaining[b]) : 0u;
        size_t eff_kmax = cand_kmax[b];
        if (lead_cap_far > 0 && ahead >= lead_cap_far) {
          eff_kmax = std::min<size_t>(eff_kmax, 1u);
        } else if (lead_cap_mid > 0 && ahead >= lead_cap_mid) {
          eff_kmax = std::min<size_t>(eff_kmax, 3u);
        }
        static const bool eta_lead_cap_on = [] {
          const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_ETA_LEAD_CAP");
          return !e || e[0] != '0';
        }();
        if (eta_lead_cap_on && B >= 2 && B <= 4 && max_eta > 15.0f) {
          if (eta[b] < 0.60f * max_eta) {
            eff_kmax = std::min<size_t>(eff_kmax, 2u);
          } else if (eta[b] < 0.75f * max_eta) {
            eff_kmax = std::min<size_t>(eff_kmax, 3u);
          }
        }
        const float mult = 1.0f + lag_boost * lag;
        for (size_t j = 0; j < eff_kmax; ++j) {
          const float s = draft_surv[b][j];
          cands.push_back({s * mult, s, static_cast<uint16_t>(b), static_cast<uint16_t>(j)});
        }
      }
      std::sort(cands.begin(), cands.end(), [](const CandDraft& a, const CandDraft& c) {
        if (a.prio != c.prio) return a.prio > c.prio;
        if (a.surv != c.surv) return a.surv > c.surv;
        if (a.j != c.j) return a.j < c.j;
        return a.b < c.b;
      });
      const size_t max_t = std::min<size_t>(cands.size(), kRoundMaxRows - B);
      std::vector<double> pref_surv(max_t + 1, 0.0);
      for (size_t i = 0; i < max_t; ++i) pref_surv[i + 1] = pref_surv[i] + cands[i].surv;

      static const double custom_base_ms = [] {
        if (const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_BASE_MS"); e && e[0]) {
          const double v = std::strtod(e, nullptr);
          if (v > 5.0 && v < 100.0) return v;
        }
        return -1.0;
      }();
      static const double custom_row_ms = [] {
        if (const char* e = std::getenv("BLACKFOLD_DSV41_SPEC_ROW_MS"); e && e[0]) {
          const double v = std::strtod(e, nullptr);
          if (v > 0.2 && v < 20.0) return v;
        }
        return -1.0;
      }();
      const double est_draft_ms = 1.90 + 0.38 * static_cast<double>(B);
      auto round_ms = [&](size_t r_tot) -> double {
        if (custom_base_ms > 0.0 && custom_row_ms > 0.0) {
          return custom_base_ms + custom_row_ms * static_cast<double>(r_tot);
        }
        return est_draft_ms + est_batch_verify_ms(r_tot);
      };

      const size_t step = (B >= 6) ? 8u : ((B >= 3) ? 4u : 2u);
      size_t best_t = 0;
      double best_rate = static_cast<double>(B) / round_ms(B);
      auto try_t = [&](size_t t) {
        if (t == 0 || t > max_t) return;
        const size_t r_tot = B + t;
        const double rate = (static_cast<double>(B) + pref_surv[t]) / round_ms(r_tot);
        if (rate > best_rate) {
          best_rate = rate;
          best_t = t;
        }
      };
      for (size_t r_cand = ((B / step) + 1) * step; r_cand <= B + max_t;) {
        try_t(r_cand - B);
        const size_t inc = (B == 2 && r_cand >= 8) ? 4u : step;
        r_cand += inc;
      }
      if (max_t > 0 && (B + max_t) < ((B / step) + 1) * step) {
        try_t(max_t);
      }
      std::fill(k_draft.begin(), k_draft.end(), 0);
      for (size_t i = 0; i < best_t; ++i) {
        ++k_draft[cands[i].b];
      }
    }

    size_t total_drafts = 0;
    for (size_t b = 0; b < B; ++b) total_drafts += k_draft[b];
    if (total_drafts == 0) {
      return true;  // clean fallback to 1-token CUDA-graphed decode_batch_slots
    }

    // 3. Pack all R = sum(1 + k_draft[b]) <= kRoundMaxRows rows into ONE verify_round_core call
    const size_t R = B + total_drafts;
    int rslots[kRoundMaxRows]{};
    int64_t rids[kRoundMaxRows]{};
    int64_t rpos[kRoundMaxRows]{};
    const int ng = cfg.engram_ngram;
    std::vector<int32_t> tails(R * static_cast<size_t>(ng), -1);
    std::vector<size_t> row_off(B, 0);

    size_t cursor = 0;
    for (size_t b = 0; b < B; ++b) {
      row_off[b] = cursor;
      const int s = slot_ids[b];
      auto& st = slots[s];
      const size_t cnt = 1 + k_draft[b];
      for (size_t j = 0; j < cnt; ++j) {
        const int64_t tok = (j == 0) ? static_cast<int64_t>(input_tokens[b]) : drafts[b][j - 1];
        const size_t p = base_pos[b] + j;
        st.seq.push_back(static_cast<int32_t>(tok));
        rslots[cursor] = s;
        rids[cursor] = tok;
        rpos[cursor] = static_cast<int64_t>(p);
        for (int sh = 0; sh < ng; ++sh) {
          tails[cursor * static_cast<size_t>(ng) + static_cast<size_t>(sh)] =
              (p >= static_cast<size_t>(sh)) ? st.seq[p - static_cast<size_t>(sh)] : -1;
        }
        ++cursor;
      }
    }

    uint8_t batch_mode = 2u;
    uint64_t relax_mask = 0ull;
    const bool allow_relax_batch =
        all_greedy && (relax_margin_cfg() > 0.0f || think_relax_margin_cfg() > 0.0f);
    for (size_t b = 0; b < B; ++b) {
      auto& st = slots[slot_ids[b]];
      if (input_tokens[b] == kThinkCloseId) {
        st.in_think = false;
        st.answer_start_pos = base_pos[b] + 1;
      } else if (input_tokens[b] == kThinkOpenId) {
        st.in_think = true;
      }
      if (is_dsml_token(input_tokens[b])) st.dsml_exact_rem = 24;
      batch_mode = std::min(batch_mode, slot_decode_mode(st));
    }
    if (allow_relax_batch && batch_mode != 0u) {
      for (size_t b = 0; b < B; ++b) {
        if (used_sam[b] || slots[slot_ids[b]].exact_lock) continue;
        const auto& st = slots[slot_ids[b]];
        const uint8_t sb_mode = slot_decode_mode(st);
        const bool slot_relax = (sb_mode == 2u && relax_margin_cfg() > 0.0f) ||
                                (sb_mode == 1u && think_relax_margin_cfg() > 0.0f);
        if (!slot_relax) continue;
        const size_t ro = row_off[b];
        const size_t kd = k_draft[b];
        for (size_t j = 0; j < kd; ++j) {
          const int32_t dtok = static_cast<int32_t>(drafts[b][j]);
          const size_t end_p = base_pos[b] + 1 + j;
          const size_t tok_pos = base_pos[b] + j;
          const bool in_exact_opening = (tok_pos < st.prompt_len + 8u) ||
                                        (!st.in_think && tok_pos < st.answer_start_pos + 8u);
          const bool ok_r = (!in_exact_opening && dtok >= 3 && dtok < 128800 &&
                             !is_stop_token(dtok, params[b]) &&
                             !is_dsml_token(dtok) && dtok != kThinkOpenId &&
                             dtok != kThinkCloseId &&
                             !has_recent_repeat_4gram(st.seq, end_p, dtok, 2048, st.prompt_len));
          if (ok_r) relax_mask |= (1ull << (ro + j));
        }
      }
    }

    const auto tv0 = spec_log ? SpecClock::now() : SpecClock::time_point{};
    const bool absorb_dpool = opts.use_dspark && w.dspark.present();
    if (!send_batch_spec_verify_cmd(rslots, rids, rpos, tails.data(), R, absorb_dpool, all_greedy,
                                    err, batch_mode, relax_mask))
      return false;
    if (!verify_round_core(nullptr, 0, tails.data(), rslots, rids, rpos, R, false, absorb_dpool,
                           err, 0, all_greedy, 0, 0, batch_mode, relax_mask)) {
      return false;
    }

    // 4. GPU argmax (zero logit copies & 256B sharded gather when all_greedy) or mixed host sampling
    int32_t picked[kRoundMaxRows]{};
    if (all_greedy) {
      if (cudaMemcpyAsync(pin_amax, reinterpret_cast<const void*>(amax_dev), R * 4,
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after decode_batch_slots_spec failed";
        return false;
      }
      for (size_t i = 0; i < R; ++i) picked[i] = static_cast<int32_t>(pin_amax[i]);
    } else {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after decode_batch_slots_spec failed";
        return false;
      }
      cudaMemcpy(host_logits.data(), reinterpret_cast<const void*>(rd.logits),
                 R * cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost);
      for (size_t b = 0; b < B; ++b) {
        auto& st = slots[slot_ids[b]];
        const size_t cnt = 1 + k_draft[b];
        if (!greedy[b] && !st.rng_seeded) {
          st.rng.seed(params[b].seed);
          st.rng_seeded = true;
        }
        for (size_t j = 0; j < cnt; ++j) {
          const size_t idx = row_off[b] + j;
          picked[idx] =
              sample_logits_host(host_logits.data() + idx * cfg.vocab, params[b], st.rng);
        }
      }
    }

    // 5. Per-slot draft verification & sequence trim
    out_tokens.resize(B);
    const double sl_verify_ms =
        spec_log ? std::chrono::duration<double, std::milli>(SpecClock::now() - tv0).count() : 0.0;
    size_t sl_tot_acc = 0, sl_tot_emit = 0;
    for (size_t b = 0; b < B; ++b) {
      const int s = slot_ids[b];
      auto& st = slots[s];
      auto& out_b = out_tokens[b];
      const size_t ro = row_off[b];
      const size_t kd = k_draft[b];
      size_t accepted = 0;
      bool stop_now = false;
      int32_t next_pending = picked[ro];
      for (size_t j = 0; j < kd; ++j) {
        const int32_t tok = picked[ro + j];
        if (tok == static_cast<int32_t>(drafts[b][j])) {
          ++accepted;
          out_b.push_back(tok);
          if (is_stop_token(tok, params[b]) ||
              static_cast<int>(out_b.size()) >= max_steps[b]) {
            stop_now = true;
            break;
          }
          next_pending = picked[ro + j + 1];
        } else {
          next_pending = tok;
          break;
        }
      }
      if (used_sam[b] && accepted + 1 < 2) {
        st.sam_cooldown = 4;
      }
      st.seq.resize(base_pos[b] + 1 + accepted);
      if (!stop_now && static_cast<int>(out_b.size()) < max_steps[b]) {
        out_b.push_back(next_pending);
      }
      apply_think_guard(st, input_tokens[b], max_steps[b], params[b], out_b);
      note_slot_tokens(st, out_b);
      st.ema_emit = 0.75f * st.ema_emit + 0.25f * static_cast<float>(out_b.size());
      sl_tot_acc += accepted;
      sl_tot_emit += out_b.size();
    }
    if (spec_log) {
      std::fprintf(stderr,
                   "DSV41_SPEC_ROUND(B=%zu R=%zu): draft=%.2fms verify=%.2fms acc=%zu/%zu emit=%zu\n",
                   B, R, sl_draft_ms, sl_verify_ms, sl_tot_acc, total_drafts, sl_tot_emit);
    }
    return true;
  }

  void release_slot(int slot_id) {
    drain_persistent_engram();
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots.size()) return;
    auto& st = slots[slot_id];
    if (slot_id == 0 && opts.prefix_cache && st.active && !st.seq.empty()) {
      const size_t align = prefix_align();
      const size_t committed_aligned = (st.seq.size() / align) * align;
      const bool dp_ok = st.dpool.valid && opts.use_dspark && w.dspark.present();
      prefix_cache.set_live(st.seq.data(), committed_aligned, dp_ok, 0);
    }
    st.active = false;
    st.prefilling = false;
    st.exact_head_hit = false;
    st.seq.clear();
    st.prompt_len = 0;
    st.in_think = false;
    st.think_tokens = 0;
    st.think_budget = 0;
    st.think_budget_init = false;
    st.dpool.reset();
    gen_sam.clear(slot_id);
    if (dpool_owner_slot == slot_id && slot_id != 0) {
      dpool_owner_slot = -1;
    }
  }

  bool run_eval_prompt_logprobs_local(const int32_t* seq, size_t seq_len,
                                      std::vector<float>* out_logprobs, std::string& err,
                                      const TickCallback& on_tick = nullptr) {
    drain_persistent_engram();
    if (seq_len < 2 || seq_len + 8 > opts.pool_cap) {
      err = "eval_prompt_logprobs length out of bounds";
      return false;
    }
    struct ExactMoeGuard {
      ExactMoeGuard() { Dsv41NativeKernels::set_force_exact_moe(true); }
      ~ExactMoeGuard() { Dsv41NativeKernels::set_force_exact_moe(false); }
    } exact_moe_guard;
    clear_prefix_caches();
    if (!clear_state_caches(false, err)) return false;
    dirty_pos = seq_len;
    if (!slots.empty()) slots[0].dirty_pos = seq_len;

    if (out_logprobs) {
      out_logprobs->assign(seq_len, std::numeric_limits<float>::quiet_NaN());
    }

    const size_t p_align = std::max<size_t>(1, prefix_align());
    const size_t raw_eval_chunk = [&] {
      size_t v = 2048;
      if (const char* e = std::getenv("BLACKFOLD_DSV41_EVAL_CHUNK")) {
        long parsed = std::strtol(e, nullptr, 10);
        if (parsed >= 64 && parsed <= static_cast<long>(ch.cap)) {
          v = static_cast<size_t>(parsed);
        }
      }
      return v;
    }();
    const size_t eval_chunk =
        std::max<size_t>(p_align, (std::min(raw_eval_chunk, ch.cap) / p_align) * p_align);

    PrefillEngramPlan pf_eng{};
    struct EvalEngGuard {
      Impl* self;
      PrefillEngramPlan& plan;
      ~EvalEngGuard() {
        if (plan.in_flight) {
          std::string ign;
          self->wait_engram_job(ign);
          plan.in_flight = false;
        }
      }
    } eng_guard{this, pf_eng};

    if (!cfg.engram_layers.empty()) {
      const size_t n0 = std::min(eval_chunk, seq_len);
      if (eng_upload_armed[0]) {
        cudaEventSynchronize(eng_upload_ev[0]);
        eng_upload_armed[0] = false;
      }
      kick_engram_job(cfg.engram_layers[0], 0, seq, seq_len, 0, n0);
      pf_eng.in_flight = true;
      pf_eng.in_flight_seq_slot = 0;
      pf_eng.in_flight_layer = cfg.engram_layers[0];
      pf_eng.in_flight_buf_slot = 0;
      pf_eng.in_flight_start = 0;
      pf_eng.in_flight_n = n0;
    }

    const Dsv41Linear& eval_head = head_bf16.present() ? head_bf16 : w.head;
    const size_t hh = eval_head.n;
    const size_t row_h_bytes = static_cast<size_t>(cfg.hc) * static_cast<size_t>(cfg.hidden) * 2ull;
    const size_t row_p_bytes = static_cast<size_t>(cfg.hc) * 4ull;

    for (size_t start = 0; start < seq_len;) {
      const size_t n = std::min(eval_chunk, seq_len - start);
      pf_eng.next_seq_slot = 0;
      pf_eng.next_start = start + n;
      pf_eng.next_n = (start + n < seq_len) ? std::min(eval_chunk, seq_len - (start + n)) : 0;
      bool reached = false;
      // replay=0 runs ALL 40 layers (encoder + decoder) causally on ALL n rows of every chunk;
      // skip_final_head=true stops right after final hc_post so ch.h/ch.pre hold all n rows.
      if (!prompt_fill_chunk(seq, seq_len, start, n, /*replay=*/0, reached, err,
                             /*capture_hiddens=*/false, &pf_eng, /*slot_id=*/0,
                             /*absorb_dpool=*/false, /*skip_final_head=*/true)) {
        clear_prefix_caches();
        return false;
      }

      const size_t end_eval = std::min(start + n, seq_len - 1);
      const size_t n_eval = (end_eval > start) ? (end_eval - start) : 0;
      if (n_eval > 0) {
        if (out_logprobs) {
          if (!upload(eval_targets_dev, seq + start + 1, n_eval * sizeof(int32_t), err)) {
            clear_prefix_caches();
            return false;
          }
        }
        for (size_t r0 = 0; r0 < n_eval; r0 += kRoundMaxRows) {
          const size_t m = std::min<size_t>(kRoundMaxRows, n_eval - r0);
          if (!tri::collapse_norm(tctx(), ch.h + r0 * row_h_bytes, ch.pre + r0 * row_p_bytes,
                                  w.norm, rd.xc, cfg.eps, m, cfg.hidden, err)) {
            clear_prefix_caches();
            return false;
          }
          if (!mm_rows(m, eval_head, rd.xc, cfg.hidden, rd.hl, true, hh, err)) {
            clear_prefix_caches();
            return false;
          }
          if (!gather_f32(rd.hl, rd.hg, m * hh, err)) {
            clear_prefix_caches();
            return false;
          }
          if (out_logprobs) {
            for (uint32_t k = 0; k < split.world; ++k) {
              launch_copy_rows(rd.hg + k * m * hh * 4, hh * 4, rd.logits + k * hh * 4,
                               split.world * hh * 4, hh * 4, m, cu_stream());
            }
            if (launch_row_target_logprob_f32(
                    rd.logits, cfg.vocab, cfg.vocab,
                    eval_targets_dev + r0 * sizeof(int32_t),
                    eval_lp_dev + r0 * sizeof(float), m, cu_stream()) != 0) {
              err = "launch_row_target_logprob_f32 failed";
              clear_prefix_caches();
              return false;
            }
          }
        }
        if (out_logprobs) {
          if (cudaMemcpyAsync(out_logprobs->data() + start + 1,
                              reinterpret_cast<const void*>(eval_lp_dev),
                              n_eval * sizeof(float), cudaMemcpyDeviceToHost, stream) !=
                  cudaSuccess ||
              cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "D2H copy / sync failed in eval_prompt_logprobs";
            clear_prefix_caches();
            return false;
          }
        }
      }
      start += n;
      if (on_tick && split.rank == 0) {
        (void)on_tick();
      }
    }

    clear_prefix_caches();
    return true;
  }

  bool eval_prompt_logprobs(const std::vector<int32_t>& tokens,
                            std::vector<float>& out_logprobs, std::string& err,
                            const TickCallback& on_tick = nullptr) {
    if (split.rank != 0) {
      err = "eval_prompt_logprobs must be called on rank 0";
      return false;
    }
    if (tokens.empty()) {
      out_logprobs.clear();
      return true;
    }
    if (tokens.size() == 1) {
      out_logprobs.assign(1, std::numeric_limits<float>::quiet_NaN());
      return true;
    }
    if (tokens.size() + 8 > opts.pool_cap) {
      err = "eval_prompt_logprobs length exceeds pool_cap";
      return false;
    }
    if (!send_eval_prompt_logprobs_cmd(tokens, err)) return false;
    return run_eval_prompt_logprobs_local(tokens.data(), tokens.size(), &out_logprobs, err,
                                          on_tick);
  }

  bool run_dump_hiddens_local(const int32_t* seq, size_t seq_len,
                              std::vector<float>* out_layers, std::vector<float>* out_final,
                              std::string& err) {
    drain_persistent_engram();
    if (seq_len == 0 || seq_len > opts.pool_cap) {
      err = "dump_prompt_hiddens length out of bounds";
      return false;
    }
    clear_prefix_caches();
    if (!clear_state_caches(false, err)) return false;
    dirty_pos = seq_len;
    for (size_t start = 0; start < seq_len;) {
      const size_t n = std::min(ch.cap, seq_len - start);
      const bool last_chunk = (start + n == seq_len);
      bool reached = false;
      if (!prompt_fill_chunk(seq, seq_len, start, n, 0, reached, err, last_chunk)) return false;
      start += n;
    }
    if (out_layers && out_final) {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after dump_prompt_hiddens failed";
        return false;
      }
      out_layers->resize(static_cast<size_t>(cfg.layers) * cfg.hidden);
      out_final->resize(cfg.hidden);
      if (cudaMemcpy(out_layers->data(), reinterpret_cast<const void*>(hid_layers_f32),
                     out_layers->size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(out_final->data(), reinterpret_cast<const void*>(hid_final_f32),
                     out_final->size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "D2H copy failed in dump_prompt_hiddens";
        return false;
      }
    }
    return true;
  }

  bool dump_prompt_hiddens(const std::vector<int32_t>& prompt_ids,
                           std::vector<float>& out_layer_hiddens,
                           std::vector<float>& out_final_hidden, std::string& err) {
    if (split.rank != 0) {
      err = "dump_prompt_hiddens must be called on rank 0";
      return false;
    }
    if (!send_dump_hiddens_cmd(prompt_ids, err)) return false;
    return run_dump_hiddens_local(prompt_ids.data(), prompt_ids.size(), &out_layer_hiddens,
                                  &out_final_hidden, err);
  }

  bool eval_teacher_forced_logits(const std::vector<int32_t>& tokens, size_t prompt_len,
                                  uint32_t topk, std::vector<int32_t>& out_ids,
                                  std::vector<float>& out_vals, std::vector<float>& out_logsumexp,
                                  std::vector<float>& out_target_logprob, std::string& err) {
    if (split.rank != 0) {
      err = "eval_teacher_forced_logits must be called on rank 0";
      return false;
    }
    if (prompt_len == 0 || prompt_len >= tokens.size() || tokens.size() + 8 > opts.pool_cap) {
      err = "eval_teacher_forced_logits invalid prompt_len / length";
      return false;
    }
    const size_t n_eval = tokens.size() - prompt_len;
    const size_t K = std::min<size_t>(topk, static_cast<size_t>(cfg.vocab));
    out_ids.assign(n_eval * K, 0);
    out_vals.assign(n_eval * K, 0.0f);
    out_logsumexp.assign(n_eval, 0.0f);
    out_target_logprob.assign(n_eval, 0.0f);

    auto record_row = [&](size_t eval_idx, const float* row_logits, int32_t target_tok) {
      const int V = cfg.vocab;
      float max_v = row_logits[0];
      for (int i = 1; i < V; ++i)
        if (row_logits[i] > max_v) max_v = row_logits[i];
      double sum_exp = 0.0;
      for (int i = 0; i < V; ++i) sum_exp += std::exp(static_cast<double>(row_logits[i] - max_v));
      const float lse = static_cast<float>(max_v + std::log(sum_exp));
      out_logsumexp[eval_idx] = lse;
      out_target_logprob[eval_idx] =
          (target_tok >= 0 && target_tok < V) ? (row_logits[target_tok] - lse) : -100.0f;

      std::vector<std::pair<float, int32_t>> top;
      top.reserve(V);
      for (int i = 0; i < V; ++i) top.emplace_back(row_logits[i], i);
      std::partial_sort(top.begin(), top.begin() + K, top.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
      for (size_t k = 0; k < K; ++k) {
        out_ids[eval_idx * K + k] = top[k].second;
        out_vals[eval_idx * K + k] = top[k].first;
      }
    };

    // 1. Cold prefill on tokens[0 .. prompt_len) -> logits for position 0 (target tokens[prompt_len])
    std::vector<int32_t> seq(tokens.begin(), tokens.begin() + prompt_len);
    FillPlan plan{};
    if (!send_fill_cmd(seq, plan, err)) return false;
    if (!fill_prompt(seq.data(), seq.size(), plan, err)) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "sync after eval prefill failed";
      return false;
    }
    cudaMemcpy(host_logits.data(), reinterpret_cast<const void*>(ch.head_g),
               cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost);
    record_row(0, host_logits.data(), tokens[prompt_len]);

    // 2. Teacher-forced verify rounds in chunks of up to kRingExtra (single-slot window safety)
    size_t pos = prompt_len;
    while (pos + 1 < tokens.size()) {
      const size_t R = std::min<size_t>({kRingExtra, kRoundMaxRows, (tokens.size() - 1) - pos});
      int64_t rids[kRoundMaxRows]{};
      int64_t rpos[kRoundMaxRows]{};
      for (size_t j = 0; j < R; ++j) {
        rids[j] = tokens[pos + j];
        rpos[j] = static_cast<int64_t>(pos + j);
        seq.push_back(tokens[pos + j]);
      }
      if (!send_verify_cmd(seq, rids, rpos, R, err)) return false;
      if (!verify_round(seq.data(), seq.size(), rids, rpos, R, err)) return false;
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after eval verify_round failed";
        return false;
      }
      cudaMemcpy(host_logits.data(), reinterpret_cast<const void*>(rd.logits),
                 R * cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost);
      for (size_t j = 0; j < R; ++j) {
        const size_t eval_idx = (pos - prompt_len) + 1 + j;
        record_row(eval_idx, host_logits.data() + j * cfg.vocab, tokens[pos + j + 1]);
      }
      pos += R;
    }
    clear_prefix_caches();
    return true;
  }

  bool generate(const std::vector<int32_t>& prompt_ids, const Dsv41GenerateParams& params,
                std::vector<int32_t>& out_tokens, Dsv41GenerateStats& stats,
                const TokenCallback& on_token, std::string& err,
                const TickCallback& on_tick = nullptr,
                const std::vector<Dsv41ImageSpan>* mm_spans = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    out_tokens.clear();
    stats = {};
    stats.prompt_tokens = prompt_ids.size();

    if (split.rank != 0) {
      err = "generate() must be called on rank 0";
      return false;
    }
    if (prompt_ids.empty()) {
      err = "empty prompt";
      return false;
    }
    if (prompt_ids.size() >= opts.pool_cap) {
      err = "prompt exceeds pool_cap";
      return false;
    }
    const int avail_tokens = static_cast<int>(opts.pool_cap - prompt_ids.size());
    const int eff_max_tokens = std::max(1, std::min(params.max_tokens, avail_tokens));

    std::mt19937_64 rng(params.seed);
    std::vector<int32_t> seq = prompt_ids;

    const bool has_mm = (mm_spans != nullptr && !mm_spans->empty());
    // Build deterministic TP-lockstep KV prefix plan on rank 0
    const size_t align = prefix_align();
    const bool want_dpool = opts.use_dspark && w.dspark.present();
    FillPlan plan{};
    if (opts.prefix_cache && !has_mm) {
      const uint32_t exact_mode = exact_head.match_mode(seq.data(), seq.size());
      if (exact_mode != 0u) {
        plan.mode = exact_mode;
        plan.resume_pos = static_cast<uint32_t>(seq.size());
      } else {
        const bf::KvPrefixMatch m =
            prefix_cache.match(seq.data(), seq.size(), align, want_dpool, 0);
        if (m.kind == bf::KvPrefixMatch::Kind::LiveInPlace) {
          plan.mode = 1u;
          plan.resume_pos = static_cast<uint32_t>(m.resume_pos);
        } else if (m.kind == bf::KvPrefixMatch::Kind::Checkpoint) {
          plan.mode = 2u;
          plan.resume_pos = static_cast<uint32_t>(m.resume_pos);
          plan.ckpt_slot = m.checkpoint_slot;
        }
        const size_t sp = bf::KvPrefixTracker<PrefixPayload>::pre_tail_pos(seq.size(), align, 16);
        if (sp > plan.resume_pos) {
          plan.split_pos = static_cast<uint32_t>(sp);
          plan.split_slot = prefix_cache.choose_checkpoint_slot(sp);
        }
        if (seq.size() >= 16 && (seq.size() % align) == 0) {
          plan.end_pos = static_cast<uint32_t>(seq.size());
          // Avoid colliding with `split_slot` when both split_pos and end_pos are saved in one prefill
          if (plan.split_pos > 0) {
            uint32_t s = prefix_cache.choose_checkpoint_slot(seq.size());
            const uint32_t max_ckpts = static_cast<uint32_t>(prefix_cache.max_checkpoints());
            if (s == plan.split_slot && max_ckpts > 1u) s = (plan.split_slot + 1u) % max_ckpts;
            plan.end_slot = s;
          } else {
            plan.end_slot = prefix_cache.choose_checkpoint_slot(seq.size());
          }
        }
      }
    }
    stats.prefix_cache_hit_tokens = plan.resume_pos;

    // 1. Prefill prompt on all ranks in lockstep
    if (has_mm) {
      if (!send_fill_mm_cmd(seq, *mm_spans, plan, err)) return false;
    } else {
      if (!send_fill_cmd(seq, plan, err)) return false;
    }
    bool prefill_cancelled = false;
    if (!fill_prompt(seq.data(), seq.size(), plan, err, on_tick, &prefill_cancelled, mm_spans))
      return false;
    if (prefill_cancelled) {
      stats.prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
      stats.total_ms = stats.prefill_ms;
      return true;
    }

    const bool greedy = (params.temperature <= 1e-5f);
    int32_t next_tok = 0;
    if (greedy) {
      launch_argmax_rows_f32(ch.head_g, cfg.vocab, cfg.vocab, 1, amax_dev, cu_stream());
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after prefill failed";
        return false;
      }
      uint32_t tok_u32 = 0;
      cudaMemcpy(&tok_u32, reinterpret_cast<const void*>(amax_dev), 4, cudaMemcpyDeviceToHost);
      next_tok = static_cast<int32_t>(tok_u32);
    } else {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "sync after prefill failed";
        return false;
      }
      cudaMemcpy(host_logits.data(), reinterpret_cast<const void*>(ch.head_g),
                 cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost);
      next_tok = sample_logits_host(host_logits.data(), params, rng);
    }

    const auto t_prefill_done = Clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_done - t_start).count();

    auto emit = [&](int32_t tok) -> bool {
      if (is_stop_token(tok, params)) {
        stats.hit_eos = true;
        return false;
      }
      out_tokens.push_back(tok);
      stats.generated_tokens = out_tokens.size();
      if (on_token && !on_token(tok)) return false;
      return static_cast<int>(out_tokens.size()) < eff_max_tokens;
    };

    if (!emit(next_tok)) {
      if (opts.prefix_cache && !has_mm) {
        const size_t committed_aligned = (seq.size() / align) * align;
        const bool dp_ok = want_dpool && (slots.empty() || slots[0].dpool.valid);
        prefix_cache.set_live(seq.data(), committed_aligned, dp_ok, 0);
      } else if (has_mm) {
        clear_prefix_caches();
      }
      stats.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
      return true;
    }

    // 2. Decode loop (Dual-SAM prompt-copy + DSpark speculation OR serial 1-token decode)
    const bool mode_none = (opts.spec_mode == "none");
    const bool mode_copy = (opts.spec_mode == "copy");
    const bool mode_dspark = (opts.spec_mode == "dspark");
    const bool use_dspark_spec =
        !mode_none && !mode_copy && opts.use_dspark && w.dspark.present() && greedy;
    const bool use_sam_spec = !mode_none && !mode_dspark && opts.dual_sam && greedy;

    seq.reserve(prompt_ids.size() + static_cast<size_t>(eff_max_tokens) + kRoundMaxRows);
    const int32_t prompt_bound = static_cast<int32_t>(prompt_ids.size());
    if (use_sam_spec && eff_max_tokens >= 16 &&
        prompt_ids.size() < static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      dual_sam.index_prompt(0, prompt_ids.data(), prompt_bound);
    }

    int sam_cooldown = 0;
    int64_t pending_tok = next_tok;
    double prof_draft_ms = 0.0, prof_verify_ms = 0.0;
    size_t prof_draft_calls = 0;
    static const bool prof_gen = [] {
      const char* e = std::getenv("BLACKFOLD_DSV41_PROFILE");
      return e && e[0] == '1';
    }();

    while (static_cast<int>(out_tokens.size()) < eff_max_tokens) {
      size_t k_draft = 0;
      bool used_sam = false;
      int64_t drafts[kMaxDraftBlock]{};
      float confs[kMaxDraftBlock]{};
      const size_t remaining = static_cast<size_t>(eff_max_tokens) - out_tokens.size();

      // 2a. Prompt-bounded Dual-SAM v2 suffix bypass (0.04 us on Rank 0; skips DSpark draft pass)
      if (use_sam_spec && remaining > 1) {
        if (sam_cooldown > 0) {
          --sam_cooldown;
        } else {
          const int32_t req_k = static_cast<int32_t>(
              std::min<size_t>({kMaxDraftBlock, kRoundMaxRows - 1, remaining - 1}));
          if (req_k >= 2 && seq.size() + 1 >= 4) {
            seq.push_back(static_cast<int32_t>(pending_tok));
            int32_t sam_draft[kMaxDraftBlock]{};
            const int32_t raw_k = dual_sam.query_from_tail(
                0, seq.data(), static_cast<int32_t>(seq.size()),
                static_cast<int32_t>(std::max(4, opts.dual_sam_min_match)), /*max_match=*/64,
                req_k, prompt_bound, sam_draft, nullptr);
            seq.pop_back();
            int32_t valid_k = 0;
            while (valid_k < raw_k && !is_stop_token(sam_draft[valid_k], params)) {
              ++valid_k;
            }
            if (valid_k >= 2) {
              k_draft = static_cast<size_t>(valid_k);
              for (int32_t j = 0; j < valid_k; ++j) drafts[j] = static_cast<int64_t>(sam_draft[j]);
              used_sam = true;
            }
          }
        }
      }

      // 2b. DSpark neural drafter fallback when Dual-SAM did not match (or is on cooldown)
      if (!used_sam && use_dspark_spec && remaining > 1) {
        const auto td0 = prof_gen ? Clock::now() : Clock::time_point{};
        const size_t steps =
            std::min<size_t>({dspark_base_block(cfg.dspark_block), dr.n, kMaxDraftBlock,
                              remaining - 1});
        const int64_t q0 = static_cast<int64_t>(seq.size());
        if (!send_draft_cmd(0, pending_tok, q0, steps, err)) return false;
        if (!draft_pass(0, pending_tok, q0, steps, drafts, confs, true, err)) return false;
        k_draft = choose_k_single(confs, steps);
        if (k_draft >= remaining) k_draft = remaining - 1;
        // Snap hot-streak k_draft in {8, 9, 10} to cached graph shapes k=7 (R=8) or k=11 (R=12)
        // to avoid cold graph-capture stalls on intermediate R=9..11 shapes.
        if (k_draft >= 8 && k_draft <= 10) {
          double surv = 1.0, exp7 = 1.0, exp11 = 1.0;
          for (size_t kk = 1; kk <= steps && kk <= 11; ++kk) {
            surv *= 1.0 / (1.0 + std::exp(-static_cast<double>(confs[kk - 1])));
            if (kk <= 7) exp7 += surv;
            exp11 += surv;
          }
          const bool can11 = (steps >= 11 && remaining > 11);
          const double r7 = exp7 / (kRoundMs[7] + kDraftMs);
          const double r11 = can11 ? (exp11 / (kRoundMs[11] + kDraftMs)) : -1.0;
          k_draft = (r11 > r7) ? 11 : 7;
        }
        if (prof_gen) {
          prof_draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
          ++prof_draft_calls;
        }
      }

      const size_t R = 1 + k_draft;
      int64_t rids[kRoundMaxRows]{};
      int64_t rpos[kRoundMaxRows]{};
      const size_t base_pos = seq.size();
      rids[0] = pending_tok;
      rpos[0] = static_cast<int64_t>(base_pos);
      for (size_t j = 0; j < k_draft; ++j) {
        rids[1 + j] = drafts[j];
        rpos[1 + j] = static_cast<int64_t>(base_pos + 1 + j);
      }

      // Append candidate rows to seq so Engram hashes see the exact speculative window tokens
      for (size_t j = 0; j < R; ++j) seq.push_back(static_cast<int32_t>(rids[j]));

      const auto tv0 = prof_gen ? Clock::now() : Clock::time_point{};
      if (!send_verify_cmd(seq, rids, rpos, R, err)) return false;
      if (!verify_round(seq.data(), seq.size(), rids, rpos, R, err)) return false;
      ++stats.verify_rounds;
      stats.draft_proposed += k_draft;

      int32_t picked[kRoundMaxRows]{};
      if (greedy) {
        launch_argmax_rows_f32(rd.logits, cfg.vocab, cfg.vocab, R, amax_dev, cu_stream());
        if (cudaMemcpyAsync(pin_amax, reinterpret_cast<const void*>(amax_dev), R * 4,
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
          err = "sync after verify_round failed";
          return false;
        }
        for (size_t j = 0; j < R; ++j) picked[j] = static_cast<int32_t>(pin_amax[j]);
      } else {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
          err = "sync after verify_round failed";
          return false;
        }
        cudaMemcpy(host_logits.data(), reinterpret_cast<const void*>(rd.logits),
                   R * cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t j = 0; j < R; ++j) {
          picked[j] = sample_logits_host(host_logits.data() + j * cfg.vocab, params, rng);
        }
      }
      if (prof_gen) {
        prof_verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
      }

      // Verify drafts against target greedy picks
      size_t accepted = 0;
      bool stop_now = false;
      int32_t next_pending = picked[0];
      for (size_t j = 0; j < k_draft; ++j) {
        if (picked[j] == static_cast<int32_t>(drafts[j])) {
          ++accepted;
          ++stats.draft_accepted;
          if (!emit(picked[j])) {
            stop_now = true;
            break;
          }
          next_pending = picked[j + 1];
        } else {
          next_pending = picked[j];
          break;
        }
      }
      if (used_sam) {
        ++stats.dual_sam_rounds;
        stats.dual_sam_accepted += accepted;
        if (accepted + 1 < 2) {
          sam_cooldown = 4;
        }
      }
      // Trim rejected speculative tokens from seq (keep base_pos + 1 + accepted tokens)
      seq.resize(base_pos + 1 + accepted);

      if (stop_now) break;
      if (!emit(next_pending)) break;
      pending_tok = next_pending;
    }

    if (opts.prefix_cache && !has_mm) {
      // Truncate live state to an `align`-multiple (`<= seq.size()`) so any rejected speculative
      // tail rows (`<= kMaxDraftBlock < kRingExtra`) are guaranteed disjoint from the active window.
      const size_t committed_aligned = (seq.size() / align) * align;
      prefix_cache.set_live(seq.data(), committed_aligned, want_dpool, 0);
    } else if (has_mm) {
      clear_prefix_caches();
    }

    const auto t_end = Clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill_done).count();
    stats.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    if (prof_gen && split.rank == 0) {
      const double tps = out_tokens.size() * 1000.0 / std::max(stats.decode_ms, 0.001);
      const double ms_rnd =
          stats.verify_rounds ? (stats.decode_ms / static_cast<double>(stats.verify_rounds)) : 0.0;
      const double avg_tok =
          stats.verify_rounds
              ? (static_cast<double>(out_tokens.size()) / static_cast<double>(stats.verify_rounds))
              : 0.0;
      const double avg_dr =
          prof_draft_calls ? (prof_draft_ms / static_cast<double>(prof_draft_calls)) : 0.0;
      const double avg_vr =
          stats.verify_rounds ? (prof_verify_ms / static_cast<double>(stats.verify_rounds)) : 0.0;
      std::fprintf(stderr,
                   "DSV41_GEN: prompt=%zu cached=%zu out=%zu prefill=%.1fms decode=%.1fms (%.1f tok/s) | "
                   "rounds=%zu ms/rnd=%.2f (draft=%.2f verify=%.2f) tok/rnd=%.2f accepted=%zu/%zu sam_rnd=%zu sam_acc=%zu\n",
                   prompt_ids.size(), stats.prefix_cache_hit_tokens, out_tokens.size(),
                   stats.prefill_ms, stats.decode_ms, tps, stats.verify_rounds, ms_rnd, avg_dr,
                   avg_vr, avg_tok, stats.draft_accepted, stats.draft_proposed,
                   stats.dual_sam_rounds, stats.dual_sam_accepted);
    }
    return true;
  }

  bool run_follower_loop(std::string& err) {
    std::vector<uint8_t> msg;
    while (true) {
      if (!recv_ctrl_msg(msg, err)) return false;
      ByteReader r{msg.data(), msg.size(), 0};
      uint32_t cmd = 0;
      if (!r.get(cmd)) {
        err = "truncated follower cmd";
        return false;
      }
      if (cmd == kCmdShutdown) return true;
      if (cmd == kCmdFillPrompt) {
        FillPlan plan{};
        uint32_t n = 0;
        if (!r.get(plan.mode) || !r.get(plan.resume_pos) || !r.get(plan.ckpt_slot) ||
            !r.get(plan.split_pos) || !r.get(plan.split_slot) || !r.get(plan.end_pos) ||
            !r.get(plan.end_slot) || !r.get(n))
          return false;
        std::vector<int32_t> seq(n);
        if (!r.get_bytes(seq.data(), n * sizeof(int32_t))) return false;
        if (!fill_prompt(seq.data(), seq.size(), plan, err)) return false;
      } else if (cmd == kCmdFillPromptMm) {
        FillPlan plan{};
        uint32_t n = 0;
        if (!r.get(plan.mode) || !r.get(plan.resume_pos) || !r.get(plan.ckpt_slot) ||
            !r.get(plan.split_pos) || !r.get(plan.split_slot) || !r.get(plan.end_pos) ||
            !r.get(plan.end_slot) || !r.get(n))
          return false;
        std::vector<int32_t> seq(n);
        if (!r.get_bytes(seq.data(), n * sizeof(int32_t))) return false;
        uint32_t n_spans = 0;
        if (!r.get(n_spans)) return false;
        std::vector<Dsv41ImageSpan> spans(n_spans);
        for (uint32_t i = 0; i < n_spans; ++i) {
          if (!r.get(spans[i].start) || !r.get(spans[i].num_tokens)) return false;
          const size_t need =
              static_cast<size_t>(spans[i].num_tokens) * static_cast<size_t>(cfg.hidden);
          spans[i].embeds_bf16.resize(need);
          if (!r.get_bytes(spans[i].embeds_bf16.data(), need * sizeof(uint16_t))) return false;
        }
        if (!fill_prompt(seq.data(), seq.size(), plan, err, nullptr, nullptr, &spans)) return false;
        clear_prefix_caches();
      } else if (cmd == kCmdVerifyRound) {
        uint32_t seq_n = 0, R = 0;
        uint64_t win_off = 0;
        if (!r.get(seq_n) || !r.get(R) || !r.get(win_off)) return false;
        std::vector<int32_t> seq(seq_n);
        std::vector<int64_t> rids(R), rpos(R);
        if (!r.get_bytes(seq.data(), seq_n * sizeof(int32_t)) ||
            !r.get_bytes(rids.data(), R * sizeof(int64_t)) ||
            !r.get_bytes(rpos.data(), R * sizeof(int64_t)))
          return false;
        if (!verify_round(seq.data(), seq.size(), rids.data(), rpos.data(), R, err,
                          static_cast<size_t>(win_off)))
          return false;
      } else if (cmd == kCmdDraftPass) {
        int32_t slot_id = 0;
        int64_t tok = 0, q0 = 0;
        uint32_t steps = 0;
        if (!r.get(slot_id) || !r.get(tok) || !r.get(q0) || !r.get(steps) || steps == 0 ||
            steps > kMaxDraftBlock)
          return false;
        int64_t drafts[kMaxDraftBlock]{};
        float confs[kMaxDraftBlock]{};
        if (!draft_pass(slot_id, tok, q0, steps, drafts, confs, false, err)) return false;
      } else if (cmd == kCmdDraftBatch) {
        uint32_t N = 0, steps = 0;
        if (!r.get(N) || !r.get(steps) || N == 0 || N > kMaxDraftBatch || steps == 0 ||
            steps > kMaxDraftBlock)
          return false;
        int g_slots[kMaxDraftBatch]{};
        int64_t g_toks[kMaxDraftBatch]{};
        int64_t g_q0[kMaxDraftBatch]{};
        if (!r.get_bytes(g_slots, N * sizeof(int)) ||
            !r.get_bytes(g_toks, N * sizeof(int64_t)) ||
            !r.get_bytes(g_q0, N * sizeof(int64_t)))
          return false;
        int64_t g_drafts[kMaxDraftBatch * kMaxDraftBlock]{};
        float g_confs[kMaxDraftBatch * kMaxDraftBlock]{};
        if (!draft_pass_batch(g_slots, g_toks, g_q0, N, steps, g_drafts, g_confs, false, err))
          return false;
      } else if (cmd == kCmdDumpHiddens) {
        uint32_t n = 0;
        if (!r.get(n)) return false;
        std::vector<int32_t> seq(n);
        if (!r.get_bytes(seq.data(), n * sizeof(int32_t))) return false;
        if (!run_dump_hiddens_local(seq.data(), seq.size(), nullptr, nullptr, err)) return false;
      } else if (cmd == kCmdEvalPromptLogprobs) {
        uint32_t n = 0;
        if (!r.get(n)) return false;
        std::vector<int32_t> seq(n);
        if (!r.get_bytes(seq.data(), n * sizeof(int32_t))) return false;
        if (!run_eval_prompt_logprobs_local(seq.data(), seq.size(), nullptr, err)) return false;
      } else if (cmd == kCmdBeginPrefillSlot) {
        int32_t slot_id = 0;
        FillPlan plan{};
        uint32_t clear_dpool_u = 0, first_n = 0, n = 0;
        if (!r.get(slot_id) || !r.get(plan.mode) || !r.get(plan.resume_pos) ||
            !r.get(plan.ckpt_slot) || !r.get(plan.split_pos) || !r.get(plan.split_slot) ||
            !r.get(plan.end_pos) || !r.get(plan.end_slot) || !r.get(clear_dpool_u) ||
            !r.get(first_n) || !r.get(n))
          return false;
        std::vector<int32_t> seq(n);
        if (!r.get_bytes(seq.data(), n * sizeof(int32_t))) return false;
        if (!apply_begin_prefill_slot_local(slot_id, plan, clear_dpool_u != 0u, first_n, seq, err))
          return false;
      } else if (cmd == kCmdStepPrefillSlot) {
        int32_t slot_id = 0;
        uint32_t start = 0, n = 0, replay = 0, flags = 0, split_slot = 0, end_slot = 0;
        uint32_t next_start = 0, next_n = 0;
        if (!r.get(slot_id) || !r.get(start) || !r.get(n) || !r.get(replay) || !r.get(flags) ||
            !r.get(split_slot) || !r.get(end_slot) || !r.get(next_start) || !r.get(next_n))
          return false;
        if (!apply_step_prefill_slot_local(slot_id, start, n, replay, (flags & 1u) != 0u,
                                           split_slot, (flags & 2u) != 0u, end_slot,
                                           (flags & 4u) != 0u, (flags & 8u) != 0u, next_start,
                                           next_n, err))
          return false;
      } else if (cmd == kCmdBatchDecode) {
        uint32_t B = 0, absorb_u = 0;
        if (!r.get(B) || !r.get(absorb_u) || B == 0 || B > kRoundMaxRows) return false;
        int rslots[kRoundMaxRows]{};
        int64_t rids[kRoundMaxRows]{};
        int64_t rpos[kRoundMaxRows]{};
        std::vector<int32_t> tails(static_cast<size_t>(B) * static_cast<size_t>(cfg.engram_ngram));
        if (!r.get_bytes(rslots, B * sizeof(int)) ||
            !r.get_bytes(rids, B * sizeof(int64_t)) ||
            !r.get_bytes(rpos, B * sizeof(int64_t)) ||
            !r.get_bytes(tails.data(), tails.size() * sizeof(int32_t)))
          return false;
        if (!verify_round_core(nullptr, 0, tails.data(), rslots, rids, rpos, B, false,
                               (absorb_u & 1u) != 0u, err, 0, (absorb_u & 2u) != 0u, 0, 0,
                               static_cast<uint8_t>((absorb_u >> 2) & 3u), 0ull))
          return false;
      } else if (cmd == kCmdBatchSpecVerify) {
        uint32_t R = 0, absorb_u = 0;
        uint64_t relax_mask = 0ull;
        if (!r.get(R) || !r.get(absorb_u) || !r.get(relax_mask) || R == 0 || R > kRoundMaxRows)
          return false;
        int rslots[kRoundMaxRows]{};
        int64_t rids[kRoundMaxRows]{};
        int64_t rpos[kRoundMaxRows]{};
        std::vector<int32_t> tails(static_cast<size_t>(R) * static_cast<size_t>(cfg.engram_ngram));
        if (!r.get_bytes(rslots, R * sizeof(int)) ||
            !r.get_bytes(rids, R * sizeof(int64_t)) ||
            !r.get_bytes(rpos, R * sizeof(int64_t)) ||
            !r.get_bytes(tails.data(), tails.size() * sizeof(int32_t)))
          return false;
        if (!verify_round_core(nullptr, 0, tails.data(), rslots, rids, rpos, R, false,
                               (absorb_u & 1u) != 0u, err, 0, (absorb_u & 2u) != 0u, 0, 0,
                               static_cast<uint8_t>((absorb_u >> 2) & 3u), relax_mask))
          return false;
      } else if (cmd == kCmdPrefillShortBatch) {
        uint32_t B = 0, absorb_u = 0;
        if (!r.get(B) || !r.get(absorb_u) || B < 2 || B > slots.size()) return false;
        std::vector<int> slot_ids(B);
        std::vector<uint32_t> lens(B);
        for (uint32_t i = 0; i < B; ++i) {
          int32_t sid = 0;
          if (!r.get(sid)) return false;
          slot_ids[i] = sid;
        }
        for (uint32_t i = 0; i < B; ++i) {
          if (!r.get(lens[i])) return false;
        }
        std::vector<std::vector<int32_t>> prompts(B);
        for (uint32_t i = 0; i < B; ++i) {
          prompts[i].resize(lens[i]);
          if (lens[i] > 0 && !r.get_bytes(prompts[i].data(), lens[i] * sizeof(int32_t)))
            return false;
        }
        if (!apply_prefill_short_batch_local(slot_ids, prompts, absorb_u != 0u, err)) return false;
      } else if (cmd == kCmdVerifySlot) {
        int32_t slot_id = 0;
        uint32_t absorb_u = 0, seq_n = 0, R = 0;
        uint64_t win_off = 0, relax_mask = 0ull;
        if (!r.get(slot_id) || !r.get(absorb_u) || !r.get(seq_n) || !r.get(R) || !r.get(win_off) ||
            !r.get(relax_mask))
          return false;
        std::vector<int32_t> seq(seq_n);
        std::vector<int64_t> rids(R), rpos(R);
        if (!r.get_bytes(seq.data(), seq_n * sizeof(int32_t)) ||
            !r.get_bytes(rids.data(), R * sizeof(int64_t)) ||
            !r.get_bytes(rpos.data(), R * sizeof(int64_t)))
          return false;
        if (!verify_round(seq.data(), seq.size(), rids.data(), rpos.data(), R, err,
                          static_cast<size_t>(win_off), slot_id, false, (absorb_u & 1u) != 0u,
                          (absorb_u & 2u) != 0u, static_cast<uint8_t>((absorb_u >> 2) & 3u),
                          relax_mask))
          return false;
      } else if (cmd == kCmdVerifyTreeSlot) {
        int32_t slot_id = 0;
        uint32_t absorb_u = 0, R = 0, k_alt_u = 0, alt_r0_u = 0;
        uint64_t relax_mask = 0ull;
        if (!r.get(slot_id) || !r.get(absorb_u) || !r.get(R) || !r.get(k_alt_u) ||
            !r.get(alt_r0_u) || !r.get(relax_mask) || R == 0 || R > kRoundMaxRows)
          return false;
        int rslots[kRoundMaxRows]{};
        for (uint32_t i = 0; i < R; ++i) rslots[i] = slot_id;
        int64_t rids[kRoundMaxRows]{};
        int64_t rpos[kRoundMaxRows]{};
        std::vector<int32_t> tails(static_cast<size_t>(R) * static_cast<size_t>(cfg.engram_ngram));
        if (!r.get_bytes(rids, R * sizeof(int64_t)) ||
            !r.get_bytes(rpos, R * sizeof(int64_t)) ||
            !r.get_bytes(tails.data(), tails.size() * sizeof(int32_t)))
          return false;
        if (!verify_round_core(nullptr, 0, tails.data(), rslots, rids, rpos, R, false,
                               (absorb_u & 1u) != 0u, err, 0, (absorb_u & 2u) != 0u,
                               static_cast<size_t>(k_alt_u), static_cast<size_t>(alt_r0_u),
                               static_cast<uint8_t>((absorb_u >> 2) & 3u), relax_mask))
          return false;
      } else if (cmd == kCmdCommitAltKv) {
        int32_t slot_id = 0;
        int64_t base_pos = 0;
        uint32_t acc_alt = 0, alt_r0 = 0, absorb_u = 0;
        if (!r.get(slot_id) || !r.get(base_pos) || !r.get(acc_alt) || !r.get(alt_r0) ||
            !r.get(absorb_u))
          return false;
        if (!commit_alt_kv_local(slot_id, base_pos, static_cast<size_t>(acc_alt),
                                 static_cast<size_t>(alt_r0), absorb_u != 0u, err))
          return false;
      } else {
        err = "unknown follower cmd: " + std::to_string(cmd);
        return false;
      }
    }
  }

  void send_shutdown() {
    if (split.rank == 0 && (use_mesh() ? mesh_link.is_open() : link.is_open())) {
      ByteBuf buf;
      buf.put<uint32_t>(kCmdShutdown);
      std::string ignored;
      send_ctrl_msg(buf.data.data(), buf.data.size(), ignored);
    }
  }
};

#else

struct DeepSeekV41Engine::Impl {
  Dsv41Config cfg;
  Dsv41Split split;
  bool loaded = false;
  uint32_t max_slots = 1;
  size_t slot_cap = 0;
  Dsv41RdmaRing rdma;
  bool load(const Dsv41EngineOptions&, std::string& err) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  void unload() {}
  bool generate(const std::vector<int32_t>&, const Dsv41GenerateParams&, std::vector<int32_t>&,
                Dsv41GenerateStats&, const TokenCallback&, std::string& err,
                const TickCallback& = nullptr,
                const std::vector<Dsv41ImageSpan>* = nullptr) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  bool begin_prefill_slot(int, const std::vector<int32_t>&, int&, std::string& err) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  bool step_prefill_slot(int, const std::vector<int32_t>&, const Dsv41GenerateParams&, int&, bool&,
                         int32_t&, std::string& err) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  bool prefill_short_batch(const std::vector<int>&, const std::vector<std::vector<int32_t>>&,
                           const std::vector<Dsv41GenerateParams>&, std::vector<int32_t>&,
                           std::string& err) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  bool decode_batch_slots(const std::vector<int>&, const std::vector<int32_t>&,
                          const std::vector<Dsv41GenerateParams>&, std::vector<int32_t>&,
                          std::string& err) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  bool decode_single_slot_spec(int, int32_t, const Dsv41GenerateParams&, int,
                               std::vector<int32_t>&, std::string& err) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  bool decode_batch_slots_spec(const std::vector<int>&, const std::vector<int32_t>&,
                               const std::vector<Dsv41GenerateParams>&, const std::vector<int>&,
                               std::vector<std::vector<int32_t>>&, std::string& err) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  void release_slot(int) {}
  bool eval_prompt_logprobs(const std::vector<int32_t>&, std::vector<float>&, std::string& err,
                            const TickCallback& = nullptr) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  bool dump_prompt_hiddens(const std::vector<int32_t>&, std::vector<float>&, std::vector<float>&,
                           std::string& err) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  bool eval_teacher_forced_logits(const std::vector<int32_t>&, size_t, uint32_t,
                                  std::vector<int32_t>&, std::vector<float>&, std::vector<float>&,
                                  std::vector<float>&, std::string& err) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  bool run_follower_loop(std::string& err) {
    err = "DeepSeekV41Engine requires CUDA build";
    return false;
  }
  void send_shutdown() {}
};

#endif

DeepSeekV41Engine::DeepSeekV41Engine() : impl_(std::make_unique<Impl>()) {}
DeepSeekV41Engine::~DeepSeekV41Engine() { unload(); }
bool DeepSeekV41Engine::load(const Dsv41EngineOptions& opts, std::string& err) {
  return impl_->load(opts, err);
}
void DeepSeekV41Engine::unload() { impl_->unload(); }
const Dsv41Config& DeepSeekV41Engine::config() const { return impl_->cfg; }
uint32_t DeepSeekV41Engine::rank() const { return impl_->split.rank; }
uint32_t DeepSeekV41Engine::world() const { return impl_->split.world; }
uint32_t DeepSeekV41Engine::num_rdma_rails() const { return impl_->rdma.num_rails(); }
bool DeepSeekV41Engine::is_loaded() const { return impl_->loaded; }
int DeepSeekV41Engine::max_batch_slots() const { return static_cast<int>(impl_->max_slots); }
size_t DeepSeekV41Engine::slot_max_ctx() const { return impl_->slot_cap; }
bool DeepSeekV41Engine::supports_single_slot_spec() const {
#ifdef BLACKFOLD_HAS_CUDA
  if (!impl_->loaded) return false;
  if (impl_->opts.spec_mode == "none") return false;
  return (impl_->opts.use_dspark && impl_->w.dspark.present()) || impl_->opts.dual_sam;
#else
  return false;
#endif
}
bool DeepSeekV41Engine::supports_multi_slot_spec() const {
#ifdef BLACKFOLD_HAS_CUDA
  if (!impl_->loaded) return false;
  if (impl_->opts.spec_mode == "none") return false;
  return (impl_->opts.use_dspark && impl_->w.dspark.present()) || impl_->opts.dual_sam;
#else
  return false;
#endif
}
bool DeepSeekV41Engine::supports_batched_short_prefill() const {
#ifdef BLACKFOLD_HAS_CUDA
  return impl_->loaded && impl_->max_slots >= 2;
#else
  return false;
#endif
}
bool DeepSeekV41Engine::has_vision() const {
#ifdef BLACKFOLD_HAS_CUDA
  return impl_->loaded && impl_->vision.is_loaded();
#else
  return false;
#endif
}
bool DeepSeekV41Engine::encode_image(const uint8_t* data, size_t len, EncodedDsv41Image& out,
                                     std::string& err) {
#ifdef BLACKFOLD_HAS_CUDA
  return impl_->vision.encode_image_bytes(data, len, out, err);
#else
  (void)data;
  (void)len;
  (void)out;
  err = "DeepSeekV41Engine vision requires CUDA build";
  return false;
#endif
}
bool DeepSeekV41Engine::generate(const std::vector<int32_t>& prompt_ids,
                                 const Dsv41GenerateParams& params,
                                 std::vector<int32_t>& out_tokens, Dsv41GenerateStats& stats,
                                 const TokenCallback& on_token, std::string& err,
                                 const TickCallback& on_tick) {
  return impl_->generate(prompt_ids, params, out_tokens, stats, on_token, err, on_tick, nullptr);
}
bool DeepSeekV41Engine::generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                            const std::vector<Dsv41ImageSpan>& image_spans,
                                            const Dsv41GenerateParams& params,
                                            std::vector<int32_t>& out_tokens,
                                            Dsv41GenerateStats& stats,
                                            const TokenCallback& on_token, std::string& err,
                                            const TickCallback& on_tick) {
  return impl_->generate(prompt_ids, params, out_tokens, stats, on_token, err, on_tick,
                         &image_spans);
}
bool DeepSeekV41Engine::begin_prefill_slot(int slot_id, const std::vector<int32_t>& prompt_ids,
                                           int& start_offset, std::string& err) {
  return impl_->begin_prefill_slot(slot_id, prompt_ids, start_offset, err);
}
bool DeepSeekV41Engine::step_prefill_slot(int slot_id, const std::vector<int32_t>& prompt_ids,
                                          const Dsv41GenerateParams& params, int& offset,
                                          bool& done, int32_t& first_token, std::string& err) {
  return impl_->step_prefill_slot(slot_id, prompt_ids, params, offset, done, first_token, err);
}
bool DeepSeekV41Engine::prefill_short_batch(const std::vector<int>& slot_ids,
                                            const std::vector<std::vector<int32_t>>& prompts,
                                            const std::vector<Dsv41GenerateParams>& params,
                                            std::vector<int32_t>& first_tokens, std::string& err) {
  return impl_->prefill_short_batch(slot_ids, prompts, params, first_tokens, err);
}
bool DeepSeekV41Engine::decode_batch_slots(const std::vector<int>& slot_ids,
                                           const std::vector<int32_t>& input_tokens,
                                           const std::vector<Dsv41GenerateParams>& params,
                                           std::vector<int32_t>& out_tokens, std::string& err) {
  return impl_->decode_batch_slots(slot_ids, input_tokens, params, out_tokens, err);
}
bool DeepSeekV41Engine::decode_single_slot_spec(int slot_id, int32_t input_token,
                                                const Dsv41GenerateParams& params, int max_steps,
                                                std::vector<int32_t>& out_tokens,
                                                std::string& err) {
  return impl_->decode_single_slot_spec(slot_id, input_token, params, max_steps, out_tokens, err);
}
bool DeepSeekV41Engine::decode_batch_slots_spec(const std::vector<int>& slot_ids,
                                                const std::vector<int32_t>& input_tokens,
                                                const std::vector<Dsv41GenerateParams>& params,
                                                const std::vector<int>& max_steps,
                                                std::vector<std::vector<int32_t>>& out_tokens,
                                                std::string& err) {
  return impl_->decode_batch_slots_spec(slot_ids, input_tokens, params, max_steps, out_tokens, err);
}
void DeepSeekV41Engine::release_slot(int slot_id) { impl_->release_slot(slot_id); }
bool DeepSeekV41Engine::eval_prompt_logprobs(const std::vector<int32_t>& tokens,
                                             std::vector<float>& out_logprobs, std::string& err,
                                             const TickCallback& on_tick) {
  return impl_->eval_prompt_logprobs(tokens, out_logprobs, err, on_tick);
}
bool DeepSeekV41Engine::dump_prompt_hiddens(const std::vector<int32_t>& prompt_ids,
                                            std::vector<float>& out_layer_hiddens,
                                            std::vector<float>& out_final_hidden,
                                            std::string& err) {
  return impl_->dump_prompt_hiddens(prompt_ids, out_layer_hiddens, out_final_hidden, err);
}
bool DeepSeekV41Engine::eval_teacher_forced_logits(const std::vector<int32_t>& tokens,
                                                   size_t prompt_len, uint32_t topk,
                                                   std::vector<int32_t>& out_ids,
                                                   std::vector<float>& out_vals,
                                                   std::vector<float>& out_logsumexp,
                                                   std::vector<float>& out_target_logprob,
                                                   std::string& err) {
  return impl_->eval_teacher_forced_logits(tokens, prompt_len, topk, out_ids, out_vals,
                                           out_logsumexp, out_target_logprob, err);
}
bool DeepSeekV41Engine::run_follower_loop(std::string& err) {
  return impl_->run_follower_loop(err);
}
void DeepSeekV41Engine::send_shutdown() { impl_->send_shutdown(); }

}  // namespace bf::dsv41
