#include "blackfold/inkling2_engine.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#ifdef __linux__
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

#include "blackfold/dsv41_rdma.hpp"
#include "blackfold/dual_sam.hpp"
#include "blackfold/inkling2_kernels.hpp"
#include "blackfold/kv_prefix_cache.hpp"
#include "blackfold/kv_quant_hadamard.hpp"
#include "blackfold/safetensors.hpp"

namespace bf::inkling2 {
static_assert(sizeof(bf::kv::Inkling2SegPod) == sizeof(SegPod),
              "Inkling2SegPod ABI mismatch with SegPod");
namespace {

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;

  bool alloc(size_t n, std::string& err) {
    free();
    n = std::max<size_t>(n, 256u);
    const cudaError_t e = cudaMalloc(&ptr, n);
    if (e != cudaSuccess) {
      ptr = nullptr;
      bytes = 0;
      err = std::string("cudaMalloc(") + std::to_string(n) + ") failed: " + cudaGetErrorString(e);
      return false;
    }
    bytes = n;
    return true;
  }

  void free() {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      bytes = 0;
    }
  }

  uint64_t addr() const { return reinterpret_cast<uint64_t>(ptr); }

  ~DevBuf() { free(); }
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      free();
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
};

struct ControllerW {
  uint64_t down = 0;
  uint64_t forget = 0;
  uint64_t gain = 0;
};

struct AttnW {
  uint64_t wq = 0;
  uint64_t wq_sc = 0;
  uint64_t wk = 0;
  uint64_t wv = 0;
  uint64_t wr = 0;
  uint64_t wo = 0;
  uint64_t wo_sc = 0;
  uint64_t gate = 0;
  uint64_t gate_sc = 0;
  uint64_t sink = 0;
  uint64_t q_scale = 0;
  uint64_t rel_scale = 0;
  uint64_t rel_proj = 0;
  uint64_t k_conv = 0;
  uint64_t v_conv = 0;
  uint64_t k_dynamic = 0;
  uint64_t v_dynamic = 0;
  uint64_t norms[3]{};
};

struct LayerW {
  AttnW attn{};
  uint64_t attn_conv = 0;
  uint64_t mlp_norm = 0;
  uint64_t mlp_conv = 0;
  uint64_t router = 0;
  uint64_t router_bias = 0;
  ModeloptWeightPod w13{};
  ModeloptWeightPod w2{};
  ControllerW controllers[4]{};
};

struct UploadJob {
  const uint8_t* src = nullptr;
  std::vector<uint8_t> owned;
  size_t offset = 0;
  size_t nbytes = 0;
};

enum class MeshCmdType : uint32_t {
  Reset = 1,
  ForwardChunk = 2,
  Shutdown = 3,
  SetVisionEmbeds = 4,
  SavePrefixCheckpoint = 5,
  RestorePrefixCheckpoint = 6,
};

struct MeshCmdHeader {
  uint32_t type = 0;
  uint32_t rows = 0;
  uint32_t p0 = 0;
  uint32_t compute_logits = 0;
};

struct VisSplice {
  uint32_t local_row = 0;
  uint32_t vis_row = 0;
  uint32_t len = 0;
};

// Dynamic NCCL 2.x wrapper loaded via dlopen("libnccl.so.2") for single-host PCIe P2P EP.
struct DynamicNccl {
  struct UniqueId {
    char internal[128];
  };
  using Comm = void*;
  using FnGetUniqueId = int (*)(UniqueId*);
  using FnCommInitRank = int (*)(Comm*, int, UniqueId, int);
  using FnCommDestroy = int (*)(Comm);
  using FnAllReduce = int (*)(const void*, void*, size_t, int, int, Comm, cudaStream_t);
  using FnGetErrorString = const char* (*)(int);

  void* handle = nullptr;
  Comm comm = nullptr;
  FnGetUniqueId get_uid = nullptr;
  FnCommInitRank init_rank = nullptr;
  FnCommDestroy destroy = nullptr;
  FnAllReduce all_reduce = nullptr;
  FnGetErrorString err_str = nullptr;

  bool active() const { return comm != nullptr; }

  bool init(bf::dsv41::Dsv41MeshLink& mesh, uint32_t rank, uint32_t world, std::string& err) {
    shutdown();
#ifdef __linux__
    const char* env_path = std::getenv("BF_NCCL_LIB");
    const char* candidates[4] = {env_path, "libnccl.so.2", "/data/opt/libnccl.so.2",
                                 "/usr/lib/x86_64-linux-gnu/libnccl.so.2"};
    for (const char* p : candidates) {
      if (!p || !*p) continue;
      handle = ::dlopen(p, RTLD_NOW | RTLD_LOCAL);
      if (handle) break;
    }
    if (!handle) {
      err = std::string("dlopen(libnccl.so.2) failed: ") + (::dlerror() ? ::dlerror() : "unknown");
      return false;
    }
    get_uid = reinterpret_cast<FnGetUniqueId>(::dlsym(handle, "ncclGetUniqueId"));
    init_rank = reinterpret_cast<FnCommInitRank>(::dlsym(handle, "ncclCommInitRank"));
    destroy = reinterpret_cast<FnCommDestroy>(::dlsym(handle, "ncclCommDestroy"));
    all_reduce = reinterpret_cast<FnAllReduce>(::dlsym(handle, "ncclAllReduce"));
    err_str = reinterpret_cast<FnGetErrorString>(::dlsym(handle, "ncclGetErrorString"));
    if (!get_uid || !init_rank || !destroy || !all_reduce || !err_str) {
      err = "libnccl.so.2 missing required NCCL symbols";
      shutdown();
      return false;
    }
    UniqueId uid{};
    if (rank == 0u) {
      const int rc = get_uid(&uid);
      if (rc != 0) {
        err = std::string("ncclGetUniqueId failed: ") + err_str(rc);
        shutdown();
        return false;
      }
    }
    if (!mesh.broadcast(&uid, sizeof(uid), err)) {
      shutdown();
      return false;
    }
    const int rc = init_rank(&comm, static_cast<int>(world), uid, static_cast<int>(rank));
    if (rc != 0) {
      err = std::string("ncclCommInitRank failed: ") + err_str(rc);
      shutdown();
      return false;
    }
    return true;
#else
    (void)mesh;
    (void)rank;
    (void)world;
    err = "NCCL transport requires Linux/Linuxulator";
    return false;
#endif
  }

  bool allreduce_bf16_inplace(uint64_t buf, size_t count, cudaStream_t s, std::string& err) const {
    if (!comm) {
      err = "NCCL comm not initialized";
      return false;
    }
    // ncclBfloat16 = 9, ncclSum = 0 (NCCL 2.10+ public C ABI)
    const int rc = all_reduce(reinterpret_cast<const void*>(buf), reinterpret_cast<void*>(buf),
                              count, /*ncclBfloat16=*/9, /*ncclSum=*/0, comm, s);
    if (rc != 0) {
      err = std::string("ncclAllReduce failed: ") + (err_str ? err_str(rc) : std::to_string(rc));
      return false;
    }
    return true;
  }

  void shutdown() {
#ifdef __linux__
    if (comm && destroy) {
      destroy(comm);
      comm = nullptr;
    }
    if (handle) {
      ::dlclose(handle);
      handle = nullptr;
    }
#endif
    get_uid = nullptr;
    init_rank = nullptr;
    destroy = nullptr;
    all_reduce = nullptr;
    err_str = nullptr;
  }
};

// Host-side symmetric per-row INT8 quantization of a BF16 [rows, cols] matrix.
void quantize_bf16_to_q8_row_host(const uint8_t* src_bf16, size_t rows, size_t cols,
                                  std::vector<uint8_t>& out_q8, std::vector<uint8_t>& out_sc) {
  out_q8.resize(rows * cols);
  out_sc.resize(rows * sizeof(float));
  const auto* src = reinterpret_cast<const uint16_t*>(src_bf16);
  auto* dst_q = reinterpret_cast<int8_t*>(out_q8.data());
  auto* dst_s = reinterpret_cast<float*>(out_sc.data());
  auto bf_to_f = [](uint16_t u) -> float {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  for (size_t r = 0; r < rows; ++r) {
    const uint16_t* sr = src + r * cols;
    float amax = 0.0f;
    for (size_t c = 0; c < cols; ++c) {
      const float v = std::fabs(bf_to_f(sr[c]));
      if (v > amax) amax = v;
    }
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    dst_s[r] = sc;
    int8_t* dr = dst_q + r * cols;
    for (size_t c = 0; c < cols; ++c) {
      const int q = static_cast<int>(std::lrintf(bf_to_f(sr[c]) * inv));
      dr[c] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }
  }
}

uint32_t attn_slots_for(bool is_global, uint32_t window, uint32_t max_ctx) {
  if (!is_global) return (window - 1u) / kAttnSlidingChunk + 2u;
  return (max_ctx - 1u) / kAttnGlobalChunk + 1u;
}

uint32_t build_tiles(const SegPod* segs, uint32_t n_segs, uint32_t group, TilePod* out,
                     uint32_t max_tiles) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < n_segs; ++i) {
    const uint32_t total_pairs = static_cast<uint32_t>(segs[i].n) * group;
    for (uint32_t m = 0; m < total_pairs; m += kAttnTilePairs) {
      if (n >= max_tiles) return n;
      out[n].seg = static_cast<int32_t>(i);
      out[n].m0 = static_cast<int32_t>(m);
      ++n;
    }
  }
  return n;
}

}  // namespace

struct Inkling2Engine::Impl {
  Inkling2EngineOptions opts{};
  Inkling2Config cfg{};
  Plan plan{};
  CacheLayout cache_layout{};
  bool loaded = false;

  bool tp_attn = false;
  uint32_t q_heads_local = 0;
  uint32_t kv_heads_local = 0;
  uint32_t q_head_start = 0;
  uint32_t kv_head_start = 0;
  uint32_t experts_local = 0;
  uint32_t expert_start = 0;
  int resident_moe_blocks = 1;

  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  DevBuf cublas_ws;

  void gemm_bf16(uint64_t x, uint64_t w, uint64_t out, uint32_t rows, uint32_t n, uint32_t k,
                 bool out_bf16) const {
    if (rows <= 1u || !cublas) {
      launch_rowdot(x, w, out, rows, n, k, out_bf16, false, stream);
      return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(rows),
                 static_cast<int>(k), &alpha, reinterpret_cast<const void*>(w), CUDA_R_16BF,
                 static_cast<int>(k), reinterpret_cast<const void*>(x), CUDA_R_16BF,
                 static_cast<int>(k), &beta, reinterpret_cast<void*>(out),
                 out_bf16 ? CUDA_R_16BF : CUDA_R_32F, static_cast<int>(n), CUBLAS_COMPUTE_32F,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  }

  // Multi-node RoCEv2 mesh or single-host NCCL P2P (world > 1).
  bf::dsv41::Dsv41MeshLink mesh_link;
  bf::dsv41::Dsv41RdmaRing rdma_ring;
  DynamicNccl nccl;
  bool use_nccl_active = false;
  DevBuf rdma_src_f32_buf;
  DevBuf rdma_dst_f32_buf;

  // Optional online Q8_ROW attention staging buffer (54 MiB, reused across layers during prefill).
  DevBuf attn_dequant_buf;

  // Optional Inkling-2 BF16 vision tower (loaded on rank 0 only) + active request vision embeds.
  Inkling2VisionEncoder vision_enc;
  DevBuf vis_embeds_buf;
  uint32_t vis_embeds_count = 0;
  uint32_t vis_cursor = 0;

  void proj_attn_q8(uint64_t x, uint64_t w_q8, uint64_t w_sc, uint64_t out,
                    uint32_t rows, uint32_t n, uint32_t k) const {
    if (rows <= 8u || !cublas) {
      launch_rowdot_q8_row(x, w_q8, w_sc, out, rows, n, k, /*out_bf16=*/true, stream);
      return;
    }
    launch_dequant_q8_row_to_bf16(w_q8, w_sc, attn_dequant_buf.addr(), n, k, stream);
    gemm_bf16(x, attn_dequant_buf.addr(), out, rows, n, k, true);
  }

  bool use_q8_unembed() const {
    return opts.q8_unembed && (opts.rank == 0u);
  }
  bool spec_none() const { return opts.spec_mode == "none"; }
  bool spec_allow_dspark() const {
    return has_dspark && opts.use_dspark && opts.world == 1u &&
           (opts.spec_mode == "auto" || opts.spec_mode == "dspark" || opts.spec_mode.empty());
  }
  bool spec_allow_dual_sam() const {
    return opts.dual_sam && opts.world == 1u &&
           (opts.spec_mode == "auto" || opts.spec_mode == "copy" || opts.spec_mode.empty());
  }

  // Single contiguous GPU weight arena uploaded in parallel across CPU threads.
  DevBuf weight_arena;
  size_t total_weight_bytes = 0;
  DevBuf unembed_q8_buf;
  DevBuf unembed_sc_buf;
  DevBuf tmp_unembed_bf16;

  uint64_t embed = 0;
  uint64_t embed_norm = 0;
  uint64_t norm = 0;
  uint64_t unembed = 0;
  uint64_t unembed_sc = 0;
  uint64_t output_query = 0;
  uint64_t cross_qm = 0;
  uint64_t cross_kv = 0;
  std::vector<uint64_t> attn_queries;
  std::vector<uint64_t> mlp_queries;
  std::vector<LayerW> layers;

  // Single-stream KV + conv cache.
  DevBuf cache_buf;
  struct Q4VisitSlot {
    uint64_t k_packed_off = 0;
    uint64_t k_scales_off = 0;
    uint64_t v_packed_off = 0;
    uint64_t v_scales_off = 0;
  };
  bool q4_kv = false;
  std::vector<Q4VisitSlot> q4_slots;

  // Multi-slot continuous-batching auxiliary buffers (world == 1):
  // Global KV rings reuse `cache_buf` zero-copy partitioned into `active_batch_slots` slices of
  // `slot_ctx` tokens; only the small sliding-window KV rings and 4-tap conv states are replicated.
  uint32_t active_batch_slots = 1;
  uint32_t slot_ctx = 0;
  size_t sliding_slot_stride_bytes = 0;
  size_t conv_slot_stride_bytes = 0;
  std::vector<size_t> sliding_visit_offsets;
  std::vector<size_t> conv_visit_offsets;
  DevBuf sliding_batch_buf;
  DevBuf conv_batch_buf;
  DevBuf segs_sliding_buf;
  DevBuf conv_segs_buf;
  std::vector<uint32_t> slot_positions;
  std::vector<std::mt19937_64> slot_rngs;
  std::vector<std::vector<int32_t>> slot_histories;
  std::vector<int32_t> slot_prompt_lens;
  std::vector<int> slot_sam_cooldowns;
  std::vector<uint32_t> slot_cur_depths;
  std::vector<double> slot_ewma_accs;
  int dspark_owner_slot = -1;
  uint32_t dspark_synced_pos = 0u;
  bf::DualSamDrafter dual_sam;

  // Separate lightweight prefix tracker for batched slot 0 (saves sliding_batch_buf[0] + conv_batch_buf[0]).
  struct BatchPrefixPayload {
    std::vector<uint8_t> conv;
    std::vector<uint8_t> sliding_kv;
    std::vector<uint8_t> global_q4_kv;
    uint32_t global_q4_tokens = 0;
    std::vector<uint8_t> dsp_k0;
    std::vector<uint8_t> dsp_v0;
    std::vector<uint8_t> dsp_k2;
    std::vector<uint8_t> dsp_v2;
    std::vector<uint8_t> dsp_newest;
    uint32_t dsp_end = 0;
  };
  bf::KvPrefixTracker<BatchPrefixPayload> batch_prefix_cache{4};

  // Scratch buffers.
  DevBuf ids_buf;
  DevBuf pos_buf;
  DevBuf seg_of_buf;
  DevBuf segs_buf;
  DevBuf tiles_buf;
  DevBuf blocks_buf[kMaxBlocks];
  DevBuf partial_a_buf;
  DevBuf partial_b_buf;
  DevBuf prelude_buf;
  DevBuf bank0_buf;
  DevBuf bank1_buf;
  DevBuf raw_buf;
  DevBuf zeta_buf;
  DevBuf messages_buf;
  DevBuf normalized_buf;
  DevBuf t_buf;
  DevBuf q_raw_buf;
  DevBuf rel_raw_buf;
  DevBuf sink_buf;
  DevBuf gate_buf;
  DevBuf k_raw_buf;
  DevBuf v_raw_buf;
  DevBuf k_conv_buf;
  DevBuf v_conv_buf;
  DevBuf k_dyn_buf;
  DevBuf v_dyn_buf;
  DevBuf q_prep_buf;
  DevBuf rel_prep_buf;
  DevBuf rel_table_buf;
  DevBuf part_o_buf;
  DevBuf part_ml_buf;
  DevBuf attn_heads_buf;
  DevBuf attn_out_buf;
  DevBuf route_scores_buf;
  DevBuf route_pick_buf;
  DevBuf route_weights_buf;
  DevBuf moe_out_buf;
  DevBuf moe_scratch_buf;
  DevBuf hidden_buf;
  DevBuf logits_buf;
  DevBuf top1_val_buf;
  DevBuf top1_id_buf;
  size_t part_slots = 0;

  // Cached decode/verify CUDA Graphs keyed by (global_stride, rows, flags).
  std::map<uint64_t, cudaGraphExec_t> decode_graphs;
  // Cached DSpark draft graphs keyed by (grid_chunks << 8) | depth.
  std::map<uint64_t, cudaGraphExec_t> dsp_draft_graphs;
  // Cached DSpark absorb graphs indexed by n in [1..kDspRows].
  cudaGraphExec_t dsp_absorb_graphs[9]{};

  struct PinnedHostScratch {
    int32_t dsp_tok = 0;
    int32_t dsp_pos = 0;
    int32_t dsp_absorb_pos = 0;
    int32_t walk[8]{};
    int32_t target_ids[16]{};
    int32_t ids[16]{};
    int32_t pos[16]{};
    int32_t seg_of[16]{};
    SegPod segs[16]{};
    SegPod segs_sl[16]{};
    int4 conv_segs[16]{};
    TilePod tiles[256]{};
  };
  PinnedHostScratch* h_pinned = nullptr;

  struct PrefixPayload {
    std::vector<uint8_t> conv;         // all conv states in cache_buf[conv_base_offset .. total_bytes)
    std::vector<uint8_t> sliding_kv;   // concatenated KV rings for non-global visits (!lp.is_global)
    std::vector<uint8_t> global_q4_kv; // concatenated [0, global_q4_tokens) per-head Q4 KV for global visits
    uint32_t global_q4_tokens = 0;
    std::vector<uint8_t> dsp_k0;
    std::vector<uint8_t> dsp_v0;
    std::vector<uint8_t> dsp_k2;
    std::vector<uint8_t> dsp_v2;
    std::vector<uint8_t> dsp_newest;
    uint32_t dsp_end = 0;
  };
  bf::KvPrefixTracker<PrefixPayload> prefix_cache{4};

  // Optional Inkling-2-Mini DSpark MTP drafter (mtp.safetensors, single-rank world=1).
  static constexpr uint32_t kDspLayers = 3;
  static constexpr uint32_t kDspH = 2304;
  static constexpr uint32_t kDspQ = 3072;
  static constexpr uint32_t kDspKV = 1024;
  static constexpr uint32_t kDspInter = 9216;
  static constexpr uint32_t kDspRank = 256;
  static constexpr uint32_t kDspRows = 8;
  static constexpr uint32_t kDspAbsorbRows = 64;
  static constexpr uint32_t kDspTaps[4] = {5u, 23u, 41u, 48u};

  struct DspLayerW {
    uint64_t qkv = 0;      // [5120, 2304] BF16
    uint64_t ctx_kv = 0;   // [2048, 2304] BF16
    uint64_t o = 0;        // [2304, 3072] BF16
    uint64_t gu = 0;       // [18432, 2304] BF16
    uint64_t down = 0;     // [2304, 9216] BF16
    uint64_t input_norm = 0;
    uint64_t post_norm = 0;
    uint64_t q_norm = 0;
    uint64_t k_norm = 0;
    uint64_t k_norm_ctx = 0;
  };

  bool has_dspark = false;
  DevBuf dsp_weight_arena;
  size_t dsp_weight_bytes = 0;
  DspLayerW dsp_layers[kDspLayers]{};
  uint64_t dsp_alpha = 0;      // [4, 4] FP32 softmax(fuse_weight)
  uint64_t dsp_dflare = 0;     // [4, 2304] BF16
  uint64_t dsp_mask = 0;       // [2304] BF16
  uint64_t dsp_final_norm = 0; // [2304] BF16
  uint64_t dsp_hidden_w = 0;   // [2304, 256] BF16
  uint64_t dsp_hidden_b = 0;   // [2304] BF16
  uint64_t dsp_markov_w1 = 0;  // [201024, 256] BF16
  uint64_t dsp_rnn_w = 0;      // [768, 5120] BF16
  uint64_t dsp_rnn_b = 0;      // [768] BF16

  uint32_t dsp_rings[kDspLayers]{};
  uint32_t dsp_end = 0;
  uint32_t dsp_maxc = 0;
  DevBuf dsp_pos_dev;
  DevBuf dsp_absorb_pos_dev;
  DevBuf dsp_k[kDspLayers];
  DevBuf dsp_v[kDspLayers];
  DevBuf dsp_newest;
  DevBuf dsp_fused;
  DevBuf dsp_ctx_kv;
  DevBuf dsp_resid;
  DevBuf dsp_x;
  DevBuf dsp_qkv;
  DevBuf dsp_q;
  DevBuf dsp_att;
  DevBuf dsp_y_f32;
  DevBuf dsp_gu;
  DevBuf dsp_act;
  DevBuf dsp_po;
  DevBuf dsp_pml;
  DevBuf dsp_ctx_f32;
  DevBuf dsp_state;
  DevBuf dsp_latent;
  DevBuf dsp_hidden;
  DevBuf dsp_walk;
  DevBuf dsp_unembed_q4;
  DevBuf dsp_unembed_sc;

  // Target tap + conv rewind buffers for speculative verification.
  DevBuf taps_buf;
  DevBuf conv_sites_buf;
  DevBuf batch_conv_sites_buf;
  DevBuf conv_backup_buf;
  DevBuf conv_hist_buf;
  std::vector<int64_t> conv_hist_offsets;  // [visit_slot * 4 + site] byte offset into conv_hist_buf
  uint32_t conv_n_sites = 0;

  // Optional host BF16 capture targets for dump_prompt_hiddens (null during normal inference).
  uint16_t* capture_pre_mlp_bf16 = nullptr;
  uint16_t* capture_post_layer_bf16 = nullptr;
  uint16_t* capture_final_bf16 = nullptr;
  uint32_t conv_max_c = 0;

  void clear_graphs() {
    for (auto& kv : decode_graphs) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    decode_graphs.clear();
    for (auto& kv : dsp_draft_graphs) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    dsp_draft_graphs.clear();
    for (uint32_t i = 0; i <= kDspRows; ++i) {
      if (dsp_absorb_graphs[i]) {
        cudaGraphExecDestroy(dsp_absorb_graphs[i]);
        dsp_absorb_graphs[i] = nullptr;
      }
    }
  }

  void update_adaptive_depth(uint32_t& cur_depth, double& ewma_acc, uint32_t k,
                             uint32_t matched) const {
    if (!opts.adaptive_draft || k != cur_depth) return;
    const uint32_t base_d = std::clamp<uint32_t>(opts.draft_depth, 1u, kDspRows - 1u);
    if (base_d <= 1u) return;
    const uint32_t high_d = (base_d >= 4u)
                                ? std::clamp<uint32_t>(std::max<uint32_t>(base_d, 6u), 4u, kDspRows - 1u)
                                : base_d;
    ewma_acc = 0.5 * static_cast<double>(matched) + 0.5 * ewma_acc;
    if (cur_depth > 2u && ewma_acc < 1.35) {
      cur_depth = 2u;
    } else if (cur_depth == 2u && matched == 2u && ewma_acc >= 1.5) {
      cur_depth = std::min<uint32_t>(4u, high_d);
    } else if (cur_depth == 4u && matched == 4u && ewma_acc >= 3.2 && high_d > 4u) {
      cur_depth = high_d;
    } else if (cur_depth > 4u && cur_depth < high_d && matched == cur_depth && ewma_acc >= 4.0) {
      cur_depth = high_d;
    } else if (cur_depth > 4u && ewma_acc < 2.6) {
      cur_depth = 4u;
    }
  }

  uint64_t conv_addr(uint32_t visit_slot, uint32_t site) const {
    const uint64_t kv_w = static_cast<uint64_t>(kv_heads_local) * kHeadDim;
    const uint64_t h = cfg.hidden_size;
    const uint64_t widths[4] = {kv_w, kv_w, h, h};
    uint64_t at = cache_buf.addr() + cache_layout.slots[visit_slot].conv_offset;
    for (uint32_t i = 0; i < site; ++i) at += 3ull * widths[i] * sizeof(float);
    return at;
  }

  uint64_t batch_conv_addr(uint32_t visit_slot, uint32_t site) const {
    const uint64_t kv_w = static_cast<uint64_t>(kv_heads_local) * kHeadDim;
    const uint64_t h = cfg.hidden_size;
    const uint64_t widths[4] = {kv_w, kv_w, h, h};
    uint64_t at = conv_batch_buf.addr() + conv_visit_offsets[visit_slot];
    for (uint32_t i = 0; i < site; ++i) at += 3ull * widths[i] * sizeof(float);
    return at;
  }

  bool load_weights(const SafetensorsStore& st, std::string& err) {
    std::vector<ExpertPrecision> precs(cfg.num_hidden_layers, ExpertPrecision::Nvfp4);
    for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
      const std::string wn = "model.llm.layers." + std::to_string(i) + ".mlp.experts.w13_weight";
      const TensorView* tv = st.find(wn);
      if (!tv) {
        err = "missing " + wn;
        return false;
      }
      if (tv->dtype == DType::U8) {
        const int64_t k_nf3_cols = static_cast<int64_t>((cfg.hidden_size * 3u) / 8u);
        if (tv->shape.size() == 3 && tv->shape[2] == k_nf3_cols) {
          precs[i] = ExpertPrecision::Nf3G32;
        } else {
          precs[i] = ExpertPrecision::Nvfp4;
        }
      } else if (tv->dtype == DType::F8_E4M3) {
        precs[i] = ExpertPrecision::Mxfp8;
      } else {
        err = "unsupported expert dtype in " + wn;
        return false;
      }
    }
    plan = build_plan(cfg, precs);

    // Stage all upload jobs first so we know exact arena size, allocate ONE contiguous GPU buffer,
    // and execute all H2D transfers in parallel across 8 CPU threads.
    std::vector<UploadJob> jobs;
    jobs.reserve(1024);
    size_t arena_used = 0;
    std::vector<uint64_t*> patch_targets;
    patch_targets.reserve(1024);

    auto queue_raw = [&](const uint8_t* src, size_t nbytes, uint64_t& dst_addr) {
      const size_t off = align256(arena_used);
      arena_used = off + nbytes;
      dst_addr = off;  // patched to arena.addr() + off after allocation
      patch_targets.push_back(&dst_addr);
      UploadJob j{};
      j.src = src;
      j.offset = off;
      j.nbytes = nbytes;
      jobs.push_back(std::move(j));
    };

    auto queue_owned = [&](std::vector<uint8_t>&& buf, uint64_t& dst_addr) {
      const size_t nbytes = buf.size();
      const size_t off = align256(arena_used);
      arena_used = off + nbytes;
      dst_addr = off;
      patch_targets.push_back(&dst_addr);
      UploadJob j{};
      j.owned = std::move(buf);
      j.src = j.owned.data();
      j.offset = off;
      j.nbytes = nbytes;
      jobs.push_back(std::move(j));
    };

    auto q_tensor = [&](const std::string& name, DType expected_dtype, uint64_t& out) -> bool {
      const TensorView* tv = st.find(name);
      if (!tv) {
        err = "missing tensor: " + name;
        return false;
      }
      if (expected_dtype != DType::Unknown && tv->dtype != expected_dtype) {
        err = "unexpected dtype for tensor: " + name;
        return false;
      }
      queue_raw(tv->data, tv->nbytes, out);
      return true;
    };

    auto q_slice0 = [&](const std::string& name, DType expected_dtype, size_t start_row,
                        size_t count_rows, uint64_t& out) -> bool {
      const TensorView* tv = st.find(name);
      if (!tv) {
        err = "missing tensor: " + name;
        return false;
      }
      if (expected_dtype != DType::Unknown && tv->dtype != expected_dtype) {
        err = "unexpected dtype for tensor: " + name;
        return false;
      }
      if (tv->shape.empty() || start_row + count_rows > static_cast<size_t>(tv->shape[0])) {
        err = "slice0 out of range: " + name;
        return false;
      }
      const size_t row_bytes = tv->nbytes / static_cast<size_t>(tv->shape[0]);
      queue_raw(tv->data + start_row * row_bytes, count_rows * row_bytes, out);
      return true;
    };

    auto q_slice1_bf16 = [&](const std::string& name, size_t start_col, size_t count_cols,
                             uint64_t& out) -> bool {
      const TensorView* tv = st.find(name);
      if (!tv) {
        err = "missing tensor: " + name;
        return false;
      }
      if (tv->dtype != DType::BF16 || tv->shape.size() != 2) {
        err = "expected 2D BF16 for slice1: " + name;
        return false;
      }
      const size_t rows = static_cast<size_t>(tv->shape[0]);
      const size_t cols = static_cast<size_t>(tv->shape[1]);
      if (start_col + count_cols > cols) {
        err = "slice1 out of range: " + name;
        return false;
      }
      std::vector<uint8_t> tmp(rows * count_cols * sizeof(uint16_t));
      const auto* src = reinterpret_cast<const uint16_t*>(tv->data);
      auto* dst = reinterpret_cast<uint16_t*>(tmp.data());
      for (size_t r = 0; r < rows; ++r) {
        std::memcpy(dst + r * count_cols, src + r * cols + start_col, count_cols * sizeof(uint16_t));
      }
      queue_owned(std::move(tmp), out);
      return true;
    };

    auto q_q8_tensor = [&](const std::string& name, uint64_t& out_q, uint64_t& out_sc) -> bool {
      const TensorView* tv = st.find(name);
      if (!tv || tv->dtype != DType::BF16 || tv->shape.size() != 2) {
        err = "expected 2D BF16 for q8_attn: " + name;
        return false;
      }
      std::vector<uint8_t> q8, sc;
      quantize_bf16_to_q8_row_host(tv->data, static_cast<size_t>(tv->shape[0]),
                                   static_cast<size_t>(tv->shape[1]), q8, sc);
      queue_owned(std::move(q8), out_q);
      queue_owned(std::move(sc), out_sc);
      return true;
    };

    if (!q_tensor("model.llm.embed.weight", DType::BF16, embed)) return false;
    if (!q_tensor("model.llm.embed_norm.weight", DType::BF16, embed_norm)) return false;
    if (!q_tensor("model.llm.norm.weight", DType::BF16, norm)) return false;
    unembed = 0;
    unembed_sc = 0;
    const TensorView* unembed_tv = nullptr;
    if (opts.rank == 0u) {
      if (use_q8_unembed()) {
        unembed_tv = st.find("model.llm.unembed.weight");
        if (!unembed_tv || unembed_tv->dtype != DType::BF16 || unembed_tv->shape.size() != 2 ||
            static_cast<uint32_t>(unembed_tv->shape[0]) < cfg.unpadded_vocab_size ||
            static_cast<uint32_t>(unembed_tv->shape[1]) != cfg.hidden_size) {
          err = "missing/invalid BF16 model.llm.unembed.weight for q8_unembed";
          return false;
        }
      } else {
        if (!q_tensor("model.llm.unembed.weight", DType::BF16, unembed)) return false;
      }
    }
    if (!q_tensor("model.llm.attn_res.output_query", DType::F32, output_query)) return false;

    if (cfg.is_loop()) {
      if (!q_tensor("model.llm.middle_cycle_cross_pass_queries", DType::F32, cross_qm)) return false;
      if (!q_tensor("model.llm.middle_cycle_cross_pass_kv_queries", DType::F32, cross_kv)) return false;
    }

    attn_queries.assign(cfg.num_hidden_layers, 0);
    mlp_queries.assign(cfg.num_hidden_layers, 0);
    layers.resize(cfg.num_hidden_layers);

    const uint32_t q_row0 = q_head_start * kHeadDim;
    const uint32_t q_rows = q_heads_local * kHeadDim;
    const uint32_t kv_row0 = kv_head_start * kHeadDim;
    const uint32_t kv_rows = kv_heads_local * kHeadDim;

    for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
      const std::string li = std::to_string(i);
      const std::string lpfx = "model.llm.layers." + li + ".";
      const auto& lp = plan.layers[i];
      auto& lw = layers[i];

      if (!q_tensor("model.llm.attn_res.mlp_queries." + li, DType::F32, mlp_queries[i])) return false;
      if (i > 0) {
        if (!q_tensor("model.llm.attn_res.attn_queries." + std::to_string(i - 1),
                      DType::F32, attn_queries[i])) return false;
      }

      if (tp_attn) {
        if (!q_slice0(lpfx + "attn.wq_du.weight", DType::BF16, q_row0, q_rows, lw.attn.wq)) return false;
        if (!q_slice0(lpfx + "attn.wk_dv.weight", DType::BF16, kv_row0, kv_rows, lw.attn.wk)) return false;
        if (!q_slice0(lpfx + "attn.wv_dv.weight", DType::BF16, kv_row0, kv_rows, lw.attn.wv)) return false;
        if (!q_slice0(lpfx + "attn.wr_du.weight", DType::BF16, q_head_start * cfg.d_rel, q_heads_local * cfg.d_rel, lw.attn.wr)) return false;
        if (!q_slice1_bf16(lpfx + "attn.wo_ud.weight", q_row0, q_rows, lw.attn.wo)) return false;
        if (!q_slice0(lpfx + "attn.gate_attn.weight", DType::BF16, q_row0, q_rows, lw.attn.gate)) return false;
        if (!q_slice0(lpfx + "attn.attn_sink_proj.weight", DType::BF16, q_head_start, q_heads_local, lw.attn.sink)) return false;
        if (!q_slice0(lpfx + "attn.q_l2_clip.scale", DType::BF16, q_head_start, q_heads_local, lw.attn.q_scale)) return false;
        if (!q_slice0(lpfx + "attn.rel_l2_clip.scale", DType::BF16, q_head_start, q_heads_local, lw.attn.rel_scale)) return false;
      } else {
        if (opts.q8_attn) {
          if (!q_q8_tensor(lpfx + "attn.wq_du.weight", lw.attn.wq, lw.attn.wq_sc)) return false;
          if (!q_q8_tensor(lpfx + "attn.wo_ud.weight", lw.attn.wo, lw.attn.wo_sc)) return false;
          if (!q_q8_tensor(lpfx + "attn.gate_attn.weight", lw.attn.gate, lw.attn.gate_sc)) return false;
        } else {
          if (!q_tensor(lpfx + "attn.wq_du.weight", DType::BF16, lw.attn.wq)) return false;
          if (!q_tensor(lpfx + "attn.wo_ud.weight", DType::BF16, lw.attn.wo)) return false;
          if (!q_tensor(lpfx + "attn.gate_attn.weight", DType::BF16, lw.attn.gate)) return false;
        }
        if (!q_tensor(lpfx + "attn.wk_dv.weight", DType::BF16, lw.attn.wk)) return false;
        if (!q_tensor(lpfx + "attn.wv_dv.weight", DType::BF16, lw.attn.wv)) return false;
        if (!q_tensor(lpfx + "attn.wr_du.weight", DType::BF16, lw.attn.wr)) return false;
        if (!q_tensor(lpfx + "attn.attn_sink_proj.weight", DType::BF16, lw.attn.sink)) return false;
        if (!q_tensor(lpfx + "attn.q_l2_clip.scale", DType::BF16, lw.attn.q_scale)) return false;
        if (!q_tensor(lpfx + "attn.rel_l2_clip.scale", DType::BF16, lw.attn.rel_scale)) return false;
      }
      if (!q_tensor(lpfx + "attn.rel_logits_proj.proj", DType::BF16, lw.attn.rel_proj)) return false;

      if (lp.is_global) {
        if (tp_attn) {
          if (!q_slice1_bf16(lpfx + "attn.k_sconv.static_w", kv_row0, kv_rows, lw.attn.k_conv)) return false;
          if (!q_slice1_bf16(lpfx + "attn.v_sconv.static_w", kv_row0, kv_rows, lw.attn.v_conv)) return false;
          if (!q_slice0(lpfx + "attn.k_sconv.weight_proj", DType::BF16, kv_head_start * kConvTaps, kv_heads_local * kConvTaps, lw.attn.k_dynamic)) return false;
          if (!q_slice0(lpfx + "attn.v_sconv.weight_proj", DType::BF16, kv_head_start * kConvTaps, kv_heads_local * kConvTaps, lw.attn.v_dynamic)) return false;
        } else {
          if (!q_tensor(lpfx + "attn.k_sconv.static_w", DType::BF16, lw.attn.k_conv)) return false;
          if (!q_tensor(lpfx + "attn.v_sconv.static_w", DType::BF16, lw.attn.v_conv)) return false;
          if (!q_tensor(lpfx + "attn.k_sconv.weight_proj", DType::BF16, lw.attn.k_dynamic)) return false;
          if (!q_tensor(lpfx + "attn.v_sconv.weight_proj", DType::BF16, lw.attn.v_dynamic)) return false;
        }
        if (!q_tensor(lpfx + "q_input_norm.weight", DType::BF16, lw.attn.norms[0])) return false;
        if (!q_tensor(lpfx + "k_input_norm.weight", DType::BF16, lw.attn.norms[1])) return false;
        if (!q_tensor(lpfx + "v_input_norm.weight", DType::BF16, lw.attn.norms[2])) return false;
      } else {
        if (tp_attn) {
          if (!q_slice0(lpfx + "attn.k_sconv.weight", DType::BF16, kv_row0, kv_rows, lw.attn.k_conv)) return false;
          if (!q_slice0(lpfx + "attn.v_sconv.weight", DType::BF16, kv_row0, kv_rows, lw.attn.v_conv)) return false;
        } else {
          if (!q_tensor(lpfx + "attn.k_sconv.weight", DType::BF16, lw.attn.k_conv)) return false;
          if (!q_tensor(lpfx + "attn.v_sconv.weight", DType::BF16, lw.attn.v_conv)) return false;
        }
        if (!q_tensor(lpfx + "attn_norm.weight", DType::BF16, lw.attn.norms[0])) return false;
      }

      if (!q_tensor(lpfx + "attn_sconv.weight", DType::BF16, lw.attn_conv)) return false;
      if (!q_tensor(lpfx + "mlp_norm.weight", DType::BF16, lw.mlp_norm)) return false;
      if (!q_tensor(lpfx + "mlp_sconv.weight", DType::BF16, lw.mlp_conv)) return false;
      if (!q_tensor(lpfx + "mlp.gate.weight", DType::BF16, lw.router)) return false;
      if (!q_tensor(lpfx + "mlp.gate.bias", DType::F32, lw.router_bias)) return false;

      const std::string epfx = lpfx + "mlp.experts.";
      const bool is_mxfp8 = (lp.precision == ExpertPrecision::Mxfp8);
      const bool is_nf3 = (lp.precision == ExpertPrecision::Nf3G32);
      const DType w_dt = is_mxfp8 ? DType::F8_E4M3 : DType::U8;
      const DType s_dt = is_mxfp8 ? DType::U8 : DType::F8_E4M3;

      auto load_exp = [&](const char* pname, uint32_t n_dim, uint32_t k_dim, ModeloptWeightPod& out) -> bool {
        out = ModeloptWeightPod{};
        out.experts = static_cast<int64_t>(experts_local);
        out.n = static_cast<int64_t>(n_dim);
        out.k = static_cast<int64_t>(k_dim);
        out.group = (is_mxfp8 || is_nf3) ? 32 : 16;
        out.format = is_mxfp8 ? 1 : (is_nf3 ? 2 : 0);
        out.row0 = 0;
        out.row_step = 1;
        const std::string base = epfx + pname;
        if (!q_slice0(base + "_weight", w_dt, expert_start, experts_local, out.codes)) return false;
        if (!q_slice0(base + "_weight_scale", s_dt, expert_start, experts_local, out.scales)) return false;
        if (!is_mxfp8) {
          if (!q_slice0(base + "_weight_amax", DType::F32, expert_start, experts_local, out.amax)) return false;
          if (!q_tensor(base + "_weight_outer_scale_denominator", DType::F32, out.den)) return false;
        }
        return true;
      };
      if (!load_exp("w13", 2u * cfg.intermediate_size, cfg.hidden_size, lw.w13)) return false;
      if (!load_exp("w2", cfg.hidden_size, cfg.intermediate_size, lw.w2)) return false;

      if (cfg.is_loop() && i >= cfg.loop.core_start && i < cfg.loop.core_end) {
        const char* roles[4] = {"attn", "k", "v", "mlp"};
        for (int r = 0; r < 4; ++r) {
          const std::string cpfx = lpfx + "controllers." + roles[r] + ".";
          if (!q_tensor(cpfx + "down_weight", DType::BF16, lw.controllers[r].down)) return false;
          if (!q_tensor(cpfx + "forget_weight", DType::BF16, lw.controllers[r].forget)) return false;
          if (!q_tensor(cpfx + "gain_weight", DType::BF16, lw.controllers[r].gain)) return false;
        }
      }
    }

    if (!weight_arena.alloc(arena_used, err)) return false;
    total_weight_bytes = arena_used;
    const uint64_t base_addr = weight_arena.addr();
    for (uint64_t* p : patch_targets) *p += base_addr;
    // Patch aliased sliding norms[1], norms[2] after norms[0] is resolved.
    for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
      if (!plan.layers[i].is_global) {
        layers[i].attn.norms[1] = layers[i].attn.norms[0];
        layers[i].attn.norms[2] = layers[i].attn.norms[0];
      }
    }

    // Sort upload jobs by source mmap address so multi-shard / NFS loads stream
    // sequentially through safetensors files in lockstep across ranks (eliminating
    // random seek thrash on NAS ZFS pools), and drop clean page-cache pages via
    // madvise(MADV_DONTNEED) after each chunk to avoid UMA reclaim pressure.
    std::vector<size_t> order(jobs.size());
    for (size_t i = 0; i < jobs.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return reinterpret_cast<uintptr_t>(jobs[a].src) < reinterpret_cast<uintptr_t>(jobs[b].src);
    });

    int dev = 0;
    cudaGetDevice(&dev);
    const bool large_or_dist = (opts.world > 1u) || (arena_used > (32ull << 30));
    const unsigned n_threads =
        large_or_dist ? 1u : std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    std::atomic<size_t> next_job{0};
    std::atomic<size_t> bytes_done{0};
    std::atomic<bool> copy_failed{false};
    std::mutex err_mu;
    std::string copy_err;
    const auto t_upload0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next_log_bytes{8ull << 30};
#ifdef __linux__
    const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
#endif

    auto worker_fn = [&]() {
      cudaSetDevice(dev);
      cudaStream_t st_copy = nullptr;
      if (cudaStreamCreate(&st_copy) != cudaSuccess) {
        copy_failed.store(true, std::memory_order_relaxed);
        return;
      }
      constexpr size_t kChunk = 16ull * 1024ull * 1024ull;
      void* h_stage[2] = {nullptr, nullptr};
      cudaEvent_t ev[2] = {nullptr, nullptr};
      bool use_stage = false;
      if (large_or_dist &&
          cudaHostAlloc(&h_stage[0], kChunk, cudaHostAllocDefault) == cudaSuccess &&
          cudaHostAlloc(&h_stage[1], kChunk, cudaHostAllocDefault) == cudaSuccess &&
          cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess &&
          cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess) {
        use_stage = true;
      }
      int cur_buf = 0;
      auto* dst_base = static_cast<uint8_t*>(weight_arena.ptr);
      while (!copy_failed.load(std::memory_order_relaxed)) {
        const size_t pos = next_job.fetch_add(1, std::memory_order_relaxed);
        if (pos >= order.size()) break;
        const UploadJob& j = jobs[order[pos]];
#ifdef __linux__
        if (j.owned.empty() && j.nbytes >= page_sz) {
          uintptr_t p0 = reinterpret_cast<uintptr_t>(j.src) & ~(page_sz - 1u);
          uintptr_t p1 = (reinterpret_cast<uintptr_t>(j.src) + j.nbytes + page_sz - 1u) & ~(page_sz - 1u);
          ::madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_SEQUENTIAL);
        }
#endif
        for (size_t off = 0; off < j.nbytes; off += kChunk) {
          const size_t len = std::min(kChunk, j.nbytes - off);
          cudaError_t ce = cudaSuccess;
          if (use_stage) {
            cudaEventSynchronize(ev[cur_buf]);
            std::memcpy(h_stage[cur_buf], j.src + off, len);
            ce = cudaMemcpyAsync(dst_base + j.offset + off, h_stage[cur_buf], len,
                                 cudaMemcpyHostToDevice, st_copy);
            if (ce == cudaSuccess) cudaEventRecord(ev[cur_buf], st_copy);
            cur_buf ^= 1;
#ifdef __linux__
            if (j.owned.empty() && len >= page_sz) {
              uintptr_t p0 = (reinterpret_cast<uintptr_t>(j.src + off) + page_sz - 1u) & ~(page_sz - 1u);
              uintptr_t p1 = reinterpret_cast<uintptr_t>(j.src + off + len) & ~(page_sz - 1u);
              if (p1 > p0) ::madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_DONTNEED);
            }
#endif
          } else {
            ce = cudaMemcpyAsync(dst_base + j.offset + off, j.src + off, len,
                                 cudaMemcpyHostToDevice, st_copy);
          }
          if (ce != cudaSuccess) {
            std::lock_guard<std::mutex> lk(err_mu);
            copy_err = std::string("parallel H2D failed: ") + cudaGetErrorString(ce);
            copy_failed.store(true, std::memory_order_relaxed);
            break;
          }
          const size_t done_now = bytes_done.fetch_add(len, std::memory_order_relaxed) + len;
          size_t thresh = next_log_bytes.load(std::memory_order_relaxed);
          if (large_or_dist && done_now >= thresh &&
              next_log_bytes.compare_exchange_strong(thresh, thresh + (8ull << 30))) {
            const double sec = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - t_upload0)
                                   .count();
            const double gib = static_cast<double>(done_now) / (1024.0 * 1024.0 * 1024.0);
            const double tot_gib = static_cast<double>(arena_used) / (1024.0 * 1024.0 * 1024.0);
            const double mbps = (static_cast<double>(done_now) / (1024.0 * 1024.0)) / std::max(1e-3, sec);
            std::fprintf(stderr,
                         "blackfold-inkling2: rank=%u/%u uploaded %.1f / %.1f GiB (%.0f MB/s)\n",
                         opts.rank, opts.world, gib, tot_gib, mbps);
          }
        }
      }
      cudaStreamSynchronize(st_copy);
      for (int b = 0; b < 2; ++b) {
        if (ev[b]) cudaEventDestroy(ev[b]);
        if (h_stage[b]) cudaFreeHost(h_stage[b]);
      }
      cudaStreamDestroy(st_copy);
    };

    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) threads.emplace_back(worker_fn);
    for (auto& th : threads) th.join();
    if (copy_failed.load(std::memory_order_relaxed)) {
      err = copy_err.empty() ? "parallel H2D upload failed" : copy_err;
      return false;
    }

    // Online Q8_ROW quantization of model.llm.unembed.weight on GPU (~3 ms; saves ~512 MiB UMA
    // and halves target unembed bandwidth on every decode/verify round). Keeps tmp_unembed_bf16
    // until try_load_dspark() quantizes dsp_unembed_q4 from BF16, then frees it in load().
    if (unembed_tv != nullptr) {
      const size_t v_rows = cfg.unpadded_vocab_size;
      const size_t h_cols = cfg.hidden_size;
      const size_t bf16_bytes = v_rows * h_cols * sizeof(uint16_t);
      if (!tmp_unembed_bf16.alloc(bf16_bytes, err)) return false;
      if (!unembed_q8_buf.alloc(v_rows * h_cols, err)) return false;
      if (!unembed_sc_buf.alloc(v_rows * sizeof(float), err)) return false;
      const cudaError_t ce =
          cudaMemcpyAsync(tmp_unembed_bf16.ptr, unembed_tv->data, bf16_bytes,
                          cudaMemcpyHostToDevice, stream);
      if (ce != cudaSuccess) {
        err = std::string("unembed BF16 H2D failed: ") + cudaGetErrorString(ce);
        return false;
      }
      launch_quantize_q8_row(tmp_unembed_bf16.addr(), unembed_q8_buf.addr(),
                             unembed_sc_buf.addr(), cfg.unpadded_vocab_size, cfg.hidden_size,
                             stream);
      unembed = unembed_q8_buf.addr();
      unembed_sc = unembed_sc_buf.addr();
      total_weight_bytes += unembed_q8_buf.bytes + unembed_sc_buf.bytes;
      const bool will_load_dspark =
          opts.use_dspark && opts.spec_mode != "none" && opts.spec_mode != "copy" &&
          opts.world == 1u && cfg.is_loop() && cfg.hidden_size == kDspH;
      if (!will_load_dspark) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
          err = "cudaStreamSynchronize after q8_unembed quantization failed";
          return false;
        }
        tmp_unembed_bf16.free();
      }
    }
    return true;
  }

  bool alloc_runtime_buffers(std::string& err) {
    if (opts.max_prompt_rows < 16u) opts.max_prompt_rows = 16u;
    const uint32_t rows = opts.max_prompt_rows;
    const size_t h = cfg.hidden_size;
    const size_t q_w = static_cast<size_t>(q_heads_local) * kHeadDim;
    const size_t kv_w = static_cast<size_t>(kv_heads_local) * kHeadDim;
    const size_t rel_w = static_cast<size_t>(q_heads_local) * cfg.d_rel;
    const size_t taps_w = static_cast<size_t>(kv_heads_local) * kConvTaps;

    cache_layout = build_cache_layout(cfg, plan, opts.max_ctx, rows, kv_heads_local);
    q4_slots.assign(plan.visits.size(), Q4VisitSlot{});
    if (q4_kv) {
      // Compress global KV rings (which dominate memory at long context) with 4-bit Hadamard
      // quantization (3.56x smaller than BF16), while keeping short sliding-window KV rings in
      // lossless BF16; prefix checkpoints persist both sliding BF16 KV and active [0, pos) global
      // Q4 KV spans so resumed turns attend over exact cached keys/values.
      uint64_t off = 0;
      for (size_t i = 0; i < plan.visits.size(); ++i) {
        const auto& lp = plan.layers[plan.visits[i].layer];
        auto& slot = cache_layout.slots[i];
        off = align256(off);
        slot.kv_offset = off;
        if (lp.is_global) {
          const size_t num_rows = static_cast<size_t>(kv_heads_local) * slot.ring;
          const size_t pack_bytes = align256(bf::kv::q4_had_data_bytes(num_rows, kHeadDim));
          const size_t scale_bytes = align256(bf::kv::q4_had_scale_bytes(num_rows, kHeadDim));
          q4_slots[i].k_packed_off = off;
          off += pack_bytes;
          q4_slots[i].k_scales_off = off;
          off += scale_bytes;
          q4_slots[i].v_packed_off = off;
          off += pack_bytes;
          q4_slots[i].v_scales_off = off;
          off += scale_bytes;
          slot.kv_bytes = off - slot.kv_offset;
        } else {
          off += slot.kv_bytes;
        }
      }
      off = align256(off);
      cache_layout.conv_base_offset = off;
      for (auto& s : cache_layout.slots) {
        off = align256(off);
        s.conv_offset = off;
        off += align256(s.conv_bytes);
      }
      cache_layout.total_bytes = off;
    }
    if (!cache_buf.alloc(cache_layout.total_bytes, err)) return false;

    // Configure multi-slot batched continuous decode on single-rank workers (zero extra global KV RAM).
    active_batch_slots = 1u;
    slot_ctx = opts.max_ctx;
    sliding_visit_offsets.assign(plan.visits.size(), 0u);
    conv_visit_offsets.assign(plan.visits.size(), 0u);
    if (opts.world == 1u && opts.max_batch_slots > 1u && opts.max_ctx >= 4096u) {
      uint32_t global_ring = 0u;
      size_t sl_off = 0u;
      size_t cv_off = 0u;
      for (size_t i = 0; i < plan.visits.size(); ++i) {
        const auto& lp = plan.layers[plan.visits[i].layer];
        if (lp.is_global) {
          if (global_ring == 0u || cache_layout.slots[i].ring < global_ring) {
            global_ring = cache_layout.slots[i].ring;
          }
        } else {
          sliding_visit_offsets[i] = sl_off;
          sl_off += align256(static_cast<size_t>(cache_layout.slots[i].kv_bytes));
        }
        conv_visit_offsets[i] = cv_off;
        cv_off += align256(static_cast<size_t>(cache_layout.slots[i].conv_bytes));
      }
      const uint32_t req_slots = std::clamp<uint32_t>(opts.max_batch_slots, 1u, 16u);
      const uint32_t cand_ctx = (global_ring / req_slots) & ~63u;
      if (req_slots > 1u && cand_ctx >= 2048u && sl_off > 0u && cv_off > 0u) {
        sliding_slot_stride_bytes = align256(sl_off);
        conv_slot_stride_bytes = align256(cv_off);
        std::string b_err;
        if (sliding_batch_buf.alloc(static_cast<size_t>(req_slots) * sliding_slot_stride_bytes, b_err) &&
            conv_batch_buf.alloc(static_cast<size_t>(req_slots) * conv_slot_stride_bytes, b_err) &&
            segs_sliding_buf.alloc(16 * sizeof(SegPod), b_err) &&
            conv_segs_buf.alloc(16 * sizeof(int4), b_err)) {
          cudaMemsetAsync(conv_batch_buf.ptr, 0, conv_batch_buf.bytes, stream);
          active_batch_slots = req_slots;
          slot_ctx = cand_ctx;
          std::fprintf(stderr,
                       "blackfold-inkling2: continuous batching enabled (slots=%u, slot_ctx=%u, "
                       "extra_aux=%.2f GiB, 0.00 GiB extra global KV)\n",
                       active_batch_slots, slot_ctx,
                       static_cast<double>(sliding_batch_buf.bytes + conv_batch_buf.bytes) /
                           (1024.0 * 1024.0 * 1024.0));
        } else {
          sliding_batch_buf.free();
          conv_batch_buf.free();
          segs_sliding_buf.free();
          conv_segs_buf.free();
          std::fprintf(stderr,
                       "blackfold-inkling2: batching aux alloc skipped (%s); falling back to slots=1\n",
                       b_err.c_str());
        }
      }
    }
    slot_positions.assign(active_batch_slots, 0u);
    slot_rngs.resize(active_batch_slots);
    slot_histories.assign(active_batch_slots, {});
    slot_prompt_lens.assign(active_batch_slots, 0);
    slot_sam_cooldowns.assign(active_batch_slots, 0);
    const uint32_t init_depth = std::clamp<uint32_t>(opts.draft_depth, 1u, kDspRows - 1u);
    slot_cur_depths.assign(active_batch_slots, init_depth);
    slot_ewma_accs.assign(active_batch_slots, static_cast<double>(init_depth) * 0.5);
    dspark_owner_slot = -1;
    dspark_synced_pos = 0u;
    for (uint32_t s = 0; s < active_batch_slots; ++s) slot_rngs[s].seed(42ull + s);

    if (h_pinned) {
      cudaFreeHost(h_pinned);
      h_pinned = nullptr;
    }
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_pinned), sizeof(PinnedHostScratch),
                      cudaHostAllocDefault) != cudaSuccess ||
        !h_pinned) {
      h_pinned = nullptr;
      err = "cudaHostAlloc(PinnedHostScratch) failed";
      return false;
    }
    std::memset(h_pinned, 0, sizeof(PinnedHostScratch));

    const uint32_t local_slots = attn_slots_for(false, cfg.sliding_window_size, opts.max_ctx);
    const uint32_t global_slots = attn_slots_for(true, cfg.sliding_window_size, opts.max_ctx);
    const size_t split_global_slots =
        static_cast<size_t>(std::min<uint32_t>(rows, kAttnSplitRows)) * q_heads_local * global_slots * kAttnSubs;
    const size_t prompt_global_slots =
        static_cast<size_t>(rows) * q_heads_local * std::max(local_slots, global_slots);
    part_slots = std::max(split_global_slots, prompt_global_slots);

    if (!ids_buf.alloc(rows * sizeof(int32_t), err)) return false;
    if (!pos_buf.alloc(rows * sizeof(int32_t), err)) return false;
    if (!seg_of_buf.alloc(rows * sizeof(int32_t), err)) return false;
    if (!segs_buf.alloc(16 * sizeof(SegPod), err)) return false;
    if (!tiles_buf.alloc(2 * 256 * sizeof(TilePod), err)) return false;
    for (uint32_t i = 0; i < kMaxBlocks; ++i) {
      if (!blocks_buf[i].alloc(rows * h * 2u, err)) return false;
    }
    if (!partial_a_buf.alloc(rows * h * 2u, err)) return false;
    if (!partial_b_buf.alloc(rows * h * 2u, err)) return false;
    if (cfg.is_loop()) {
      if (!prelude_buf.alloc(rows * h * 2u, err)) return false;
      if (!bank0_buf.alloc(rows * h * 2u, err)) return false;
      if (!bank1_buf.alloc(rows * h * 2u, err)) return false;
      if (!raw_buf.alloc(3u * rows * h * 4u, err)) return false;
      if (!zeta_buf.alloc(3u * rows * kLoopRank * 2u, err)) return false;
      if (!messages_buf.alloc(4u * rows * h * 4u, err)) return false;
    }
    if (!normalized_buf.alloc(3u * rows * h * 2u, err)) return false;
    if (!t_buf.alloc(rows * h * 4u, err)) return false;
    if (!q_raw_buf.alloc(rows * q_w * 2u, err)) return false;
    if (!rel_raw_buf.alloc(rows * rel_w * 2u, err)) return false;
    if (!sink_buf.alloc(rows * q_heads_local * 2u, err)) return false;
    if (!gate_buf.alloc(rows * q_w * 2u, err)) return false;
    if (!k_raw_buf.alloc(rows * kv_w * 2u, err)) return false;
    if (!v_raw_buf.alloc(rows * kv_w * 2u, err)) return false;
    if (!k_conv_buf.alloc(rows * kv_w * 2u, err)) return false;
    if (!v_conv_buf.alloc(rows * kv_w * 2u, err)) return false;
    if (!k_dyn_buf.alloc(rows * taps_w * 4u, err)) return false;
    if (!v_dyn_buf.alloc(rows * taps_w * 4u, err)) return false;
    if (!q_prep_buf.alloc(rows * q_w * 2u, err)) return false;
    if (!rel_prep_buf.alloc(rows * rel_w * 2u, err)) return false;
    if (!rel_table_buf.alloc(rows * q_heads_local * kRelExtent * 2u, err)) return false;
    if (!part_o_buf.alloc(part_slots * kHeadDim * 4u, err)) return false;
    if (!part_ml_buf.alloc(part_slots * 8u, err)) return false;
    if (!attn_heads_buf.alloc(rows * q_w * 2u, err)) return false;
    if (!attn_out_buf.alloc(rows * h * 2u, err)) return false;
    if (!route_scores_buf.alloc(rows * cfg.n_routed_experts * 4u, err)) return false;
    if (!route_pick_buf.alloc(rows * cfg.n_routed_experts * 4u, err)) return false;
    if (!route_weights_buf.alloc(rows * cfg.n_routed_experts * 4u, err)) return false;
    if (!moe_out_buf.alloc(rows * h * 2u, err)) return false;
    if (!moe_scratch_buf.alloc(
            modelopt_scratch_bytes(rows, cfg.num_experts_per_tok, cfg.hidden_size, cfg.intermediate_size),
            err)) return false;
    if (!hidden_buf.alloc(rows * h * 2u, err)) return false;
    if (!logits_buf.alloc(16u * cfg.unpadded_vocab_size * 4u, err)) return false;
    if (!top1_val_buf.alloc(16u * 4u, err)) return false;
    if (!top1_id_buf.alloc(16u * 4u, err)) return false;

    if (opts.world > 1u && !use_nccl_active) {
      if (!rdma_src_f32_buf.alloc(rows * h * sizeof(float), err)) return false;
      if (!rdma_dst_f32_buf.alloc(static_cast<size_t>(opts.world) * rows * h * sizeof(float), err)) return false;
    }
    if (opts.q8_attn) {
      if (!attn_dequant_buf.alloc(static_cast<size_t>(q_w) * h * 2u, err)) return false;
    }

    // Conv backup/rewind tables for single-rank speculative verification (DSpark & Dual-SAM).
    if (opts.world == 1u) {
      const uint32_t kv_w32 = kv_heads_local * kHeadDim;
      const uint32_t h32 = cfg.hidden_size;
      const uint32_t widths[4] = {kv_w32, kv_w32, h32, h32};
      const uint32_t n_visits = static_cast<uint32_t>(plan.visits.size());
      conv_n_sites = n_visits * 4u;
      conv_max_c = std::max(kv_w32, h32);
      conv_hist_offsets.assign(conv_n_sites, 0);

      std::vector<RewindSitePod> sites(conv_n_sites);
      int64_t backup_off = 0;
      int64_t hist_off = 0;
      for (uint32_t v = 0; v < n_visits; ++v) {
        for (uint32_t s = 0; s < 4u; ++s) {
          const uint32_t idx = v * 4u + s;
          const uint32_t c = widths[s];
          sites[idx].state = conv_addr(v, s);
          sites[idx].backup = backup_off;
          sites[idx].hist = hist_off;
          sites[idx].c = static_cast<int32_t>(c);
          sites[idx].pad = 0;
          conv_hist_offsets[idx] = hist_off;
          backup_off += static_cast<int64_t>(3u * c * sizeof(float));
          hist_off += static_cast<int64_t>(kDspRows * c * sizeof(float));
        }
      }
      if (!conv_sites_buf.alloc(sites.size() * sizeof(RewindSitePod), err)) return false;
      if (!conv_backup_buf.alloc(static_cast<size_t>(backup_off), err)) return false;
      if (!conv_hist_buf.alloc(static_cast<size_t>(hist_off), err)) return false;
      cudaMemcpyAsync(conv_sites_buf.ptr, sites.data(), sites.size() * sizeof(RewindSitePod),
                      cudaMemcpyHostToDevice, stream);

      if (active_batch_slots > 1u) {
        std::vector<RewindSitePod> bsites = sites;
        for (uint32_t v = 0; v < n_visits; ++v) {
          for (uint32_t s = 0; s < 4u; ++s) {
            bsites[v * 4u + s].state = batch_conv_addr(v, s);
          }
        }
        if (!batch_conv_sites_buf.alloc(bsites.size() * sizeof(RewindSitePod), err)) return false;
        cudaMemcpyAsync(batch_conv_sites_buf.ptr, bsites.data(),
                        bsites.size() * sizeof(RewindSitePod), cudaMemcpyHostToDevice, stream);
      }
    }
    return true;
  }

  bool try_load_dspark(std::string& err) {
    has_dspark = false;
    if (!opts.use_dspark || opts.spec_mode == "none" || opts.spec_mode == "copy" ||
        opts.world != 1u || !cfg.is_loop() || cfg.hidden_size != kDspH) {
      return true;
    }
    const std::string mtp_path = opts.model_dir + "/mtp.safetensors";
    FILE* probe = std::fopen(mtp_path.c_str(), "rb");
    if (!probe) return true;
    std::fclose(probe);

    SafetensorsStore mtp;
    if (!mtp.open(mtp_path, err)) return false;

    std::vector<UploadJob> jobs;
    std::vector<uint64_t*> patch_targets;
    size_t arena_used = 0;

    auto q_raw = [&](const uint8_t* src, size_t nbytes, uint64_t& out) {
      const size_t off = align256(arena_used);
      arena_used = off + nbytes;
      out = off;
      patch_targets.push_back(&out);
      UploadJob j{};
      j.src = src;
      j.offset = off;
      j.nbytes = nbytes;
      jobs.push_back(std::move(j));
    };
    auto q_owned = [&](std::vector<uint8_t>&& buf, uint64_t& out) {
      const size_t nbytes = buf.size();
      const size_t off = align256(arena_used);
      arena_used = off + nbytes;
      out = off;
      patch_targets.push_back(&out);
      UploadJob j{};
      j.owned = std::move(buf);
      j.src = j.owned.data();
      j.offset = off;
      j.nbytes = nbytes;
      jobs.push_back(std::move(j));
    };
    auto q_t = [&](const std::string& name, uint64_t& out) -> bool {
      const TensorView* tv = mtp.find(name);
      if (!tv || tv->dtype != DType::BF16) {
        err = "mtp.safetensors missing BF16 tensor: " + name;
        return false;
      }
      q_raw(tv->data, tv->nbytes, out);
      return true;
    };
    auto q_concat = [&](const std::vector<std::string>& names, uint64_t& out) -> bool {
      size_t total = 0;
      std::vector<const TensorView*> tvs;
      for (const auto& nm : names) {
        const TensorView* tv = mtp.find(nm);
        if (!tv || tv->dtype != DType::BF16) {
          err = "mtp.safetensors missing BF16 tensor: " + nm;
          return false;
        }
        total += tv->nbytes;
        tvs.push_back(tv);
      }
      std::vector<uint8_t> buf(total);
      size_t off = 0;
      for (const TensorView* tv : tvs) {
        std::memcpy(buf.data() + off, tv->data, tv->nbytes);
        off += tv->nbytes;
      }
      q_owned(std::move(buf), out);
      return true;
    };

    for (uint32_t i = 0; i < kDspLayers; ++i) {
      const std::string lp = "layers." + std::to_string(i) + ".";
      auto& dl = dsp_layers[i];
      if (!q_concat({lp + "self_attn.q_proj.weight", lp + "self_attn.k_proj.weight",
                     lp + "self_attn.v_proj.weight"}, dl.qkv)) return false;
      if (!q_concat({lp + "self_attn.k_proj_ctx.weight", lp + "self_attn.v_proj_ctx.weight"},
                    dl.ctx_kv)) return false;
      if (!q_t(lp + "self_attn.o_proj.weight", dl.o)) return false;
      if (!q_concat({lp + "mlp.gate_proj.weight", lp + "mlp.up_proj.weight"}, dl.gu)) return false;
      if (!q_t(lp + "mlp.down_proj.weight", dl.down)) return false;
      if (!q_t(lp + "input_layernorm.weight", dl.input_norm)) return false;
      if (!q_t(lp + "post_attention_layernorm.weight", dl.post_norm)) return false;
      if (!q_t(lp + "self_attn.q_norm.weight", dl.q_norm)) return false;
      if (!q_t(lp + "self_attn.k_norm.weight", dl.k_norm)) return false;
      if (!q_t(lp + "self_attn.k_norm_ctx.weight", dl.k_norm_ctx)) return false;
    }

    if (!q_concat({"layers.0.dflare_norm.weight", "layers.1.dflare_norm.weight",
                   "layers.2.dflare_norm.weight", "markov_head.dflare_norm.weight"},
                  dsp_dflare)) return false;

    // Row-wise FP32 softmax of BF16 fuse_weight [4, 4]
    const TensorView* fuse_tv = mtp.find("fuse_weight");
    if (!fuse_tv || fuse_tv->dtype != DType::BF16 || fuse_tv->nbytes != 16u * 2u) {
      err = "mtp.safetensors missing/invalid fuse_weight";
      return false;
    }
    std::vector<uint8_t> alpha_bytes(16u * sizeof(float));
    auto* alpha_f = reinterpret_cast<float*>(alpha_bytes.data());
    for (int f = 0; f < 4; ++f) {
      float peak = -1e30f;
      for (int j = 0; j < 4; ++j) {
        uint16_t raw = 0;
        std::memcpy(&raw, fuse_tv->data + (f * 4 + j) * 2, 2);
        uint32_t bits = static_cast<uint32_t>(raw) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        alpha_f[f * 4 + j] = v;
        peak = std::max(peak, v);
      }
      float sum = 0.0f;
      for (int j = 0; j < 4; ++j) {
        alpha_f[f * 4 + j] = std::exp(alpha_f[f * 4 + j] - peak);
        sum += alpha_f[f * 4 + j];
      }
      for (int j = 0; j < 4; ++j) alpha_f[f * 4 + j] /= sum;
    }
    q_owned(std::move(alpha_bytes), dsp_alpha);

    if (!q_t("mask_embed", dsp_mask)) return false;
    if (!q_t("norm.weight", dsp_final_norm)) return false;
    if (!q_t("markov_head.hidden_out.weight", dsp_hidden_w)) return false;
    if (!q_t("markov_head.hidden_out.bias", dsp_hidden_b)) return false;
    if (!q_t("markov_head.markov_w1.weight", dsp_markov_w1)) return false;
    if (!q_t("markov_head.rnn_proj.weight", dsp_rnn_w)) return false;
    if (!q_t("markov_head.rnn_proj.bias", dsp_rnn_b)) return false;

    if (!dsp_weight_arena.alloc(arena_used, err)) return false;
    dsp_weight_bytes = arena_used;
    const uint64_t base = dsp_weight_arena.addr();
    for (uint64_t* p : patch_targets) *p += base;
    auto* dst_base = static_cast<uint8_t*>(dsp_weight_arena.ptr);
    for (const auto& j : jobs) {
      const cudaError_t ce =
          cudaMemcpyAsync(dst_base + j.offset, j.src, j.nbytes, cudaMemcpyHostToDevice, stream);
      if (ce != cudaSuccess) {
        err = std::string("dspark H2D failed: ") + cudaGetErrorString(ce);
        return false;
      }
    }

    // DSpark KV rings + scratch.
    dsp_rings[0] = 1024u + kDspRows;
    dsp_rings[1] = opts.max_ctx + kDspRows;
    dsp_rings[2] = 1024u + kDspRows;
    for (uint32_t i = 0; i < kDspLayers; ++i) {
      const size_t kv_bytes = static_cast<size_t>(dsp_rings[i]) * kDspKV * 2u;
      if (!dsp_k[i].alloc(kv_bytes, err)) return false;
      if (!dsp_v[i].alloc(kv_bytes, err)) return false;
    }
    const size_t maxc = (opts.max_ctx + kDspRows) / 1024u + 2u;
    dsp_maxc = static_cast<uint32_t>(maxc);
    if (!dsp_pos_dev.alloc(256u, err)) return false;
    if (!dsp_absorb_pos_dev.alloc(256u, err)) return false;
    if (!dsp_newest.alloc(kDspH * 2u, err)) return false;
    if (!dsp_fused.alloc(4u * kDspAbsorbRows * kDspH * 2u, err)) return false;
    if (!dsp_ctx_kv.alloc(kDspAbsorbRows * 2u * kDspKV * 2u, err)) return false;
    if (!dsp_resid.alloc(kDspRows * kDspH * 2u, err)) return false;
    if (!dsp_x.alloc(kDspRows * kDspH * 2u, err)) return false;
    if (!dsp_qkv.alloc(kDspRows * (kDspQ + 2u * kDspKV) * 2u, err)) return false;
    if (!dsp_q.alloc(kDspRows * kDspQ * 2u, err)) return false;
    if (!dsp_att.alloc(kDspRows * kDspQ * 2u, err)) return false;
    if (!dsp_y_f32.alloc(kDspRows * kDspH * 4u, err)) return false;
    if (!dsp_gu.alloc(kDspRows * 2u * kDspInter * 2u, err)) return false;
    if (!dsp_act.alloc(kDspRows * kDspInter * 2u, err)) return false;
    if (!dsp_po.alloc(maxc * kDspRows * 24u * 128u * 4u, err)) return false;
    if (!dsp_pml.alloc(maxc * kDspRows * 24u * 2u * 4u, err)) return false;
    if (!dsp_ctx_f32.alloc((kDspRows - 1u) * 3u * kDspRank * 4u, err)) return false;
    if (!dsp_state.alloc(kDspRank * 2u, err)) return false;
    if (!dsp_latent.alloc(kDspRank * 2u, err)) return false;
    if (!dsp_hidden.alloc(kDspH * 2u, err)) return false;
    if (!dsp_walk.alloc(kDspRows * 4u, err)) return false;
    if (!dsp_unembed_q4.alloc(static_cast<size_t>(cfg.unpadded_vocab_size) * (kDspH / 2u), err)) return false;
    if (!dsp_unembed_sc.alloc(static_cast<size_t>(cfg.unpadded_vocab_size) * (kDspH / 32u) * 2u, err)) return false;
    const uint64_t bf16_unembed_addr = (unembed_sc != 0) ? tmp_unembed_bf16.addr() : unembed;
    if (bf16_unembed_addr == 0) {
      err = "dspark missing BF16 unembed source for Q4 quantization";
      return false;
    }
    launch_quantize_q4_g32(bf16_unembed_addr, dsp_unembed_q4.addr(), dsp_unembed_sc.addr(),
                           cfg.unpadded_vocab_size, kDspH, stream);

    // Target tap capture buffer for speculative verification.
    if (!taps_buf.alloc(static_cast<size_t>(opts.max_prompt_rows) * 4u * kDspH * 2u, err)) return false;

    has_dspark = true;
    return true;
  }

  void launch_dspark_absorb_kernels(uint64_t in_ptr, uint32_t start, uint32_t cnt, bool dev_pos) {
    for (uint32_t f = 0; f < 4u; ++f) {
      launch_dsp_mix(in_ptr, dsp_alpha + f * 4u * 4u, dsp_dflare + f * kDspH * 2u,
                     dsp_fused.addr() + static_cast<uint64_t>(f) * cnt * kDspH * 2u,
                     cnt, 4u, kDspH, 1e-6f, stream);
    }
    cudaMemcpyAsync(dsp_newest.ptr,
                    reinterpret_cast<const void*>(dsp_fused.addr() +
                                                  static_cast<uint64_t>(3u * cnt + cnt - 1u) * kDspH * 2u),
                    kDspH * 2u, cudaMemcpyDeviceToDevice, stream);
    for (uint32_t l = 0; l < kDspLayers; ++l) {
      gemm_bf16(dsp_fused.addr() + static_cast<uint64_t>(l) * cnt * kDspH * 2u,
                dsp_layers[l].ctx_kv, dsp_ctx_kv.addr(), cnt, 2u * kDspKV, kDspH, true);
      if (dev_pos) {
        launch_dsp_qk_dev(dsp_ctx_kv.addr(), 0, dsp_layers[l].k_norm_ctx, 0,
                          dsp_k[l].addr(), dsp_v[l].addr(), 2u * kDspKV, cnt,
                          0, 8, static_cast<int32_t>(dsp_rings[l]),
                          dsp_absorb_pos_dev.addr(), 1e-6f, 1e6f, stream);
      } else {
        launch_dsp_qk(dsp_ctx_kv.addr(), 0, dsp_layers[l].k_norm_ctx, 0,
                      dsp_k[l].addr(), dsp_v[l].addr(), 2u * kDspKV, cnt,
                      0, 8, static_cast<int32_t>(dsp_rings[l]),
                      static_cast<int32_t>(start), 1e-6f, 1e6f, stream);
      }
    }
  }

  void dspark_absorb(uint64_t taps_dev, uint32_t start, uint32_t n, bool use_graph = false) {
    if (!has_dspark || n == 0) return;
    if (use_graph && opts.use_graphs && taps_dev == taps_buf.addr() && n <= kDspRows) {
      h_pinned->dsp_absorb_pos = static_cast<int32_t>(start);
      cudaMemcpyAsync(dsp_absorb_pos_dev.ptr, &h_pinned->dsp_absorb_pos, sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream);
      cudaGraphExec_t& exec = dsp_absorb_graphs[n];
      if (!exec) {
        cudaStreamSynchronize(stream);
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
          launch_dspark_absorb_kernels(taps_buf.addr(), 0u, n, /*dev_pos=*/true);
          if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph) {
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
              exec = nullptr;
              (void)cudaGetLastError();
            }
            cudaGraphDestroy(graph);
          } else {
            if (graph) cudaGraphDestroy(graph);
            (void)cudaGetLastError();
          }
        } else {
          (void)cudaGetLastError();
        }
      }
      if (exec) {
        cudaGraphLaunch(exec, stream);
        dsp_end = start + n;
        return;
      }
    }
    for (uint32_t at = 0; at < n; at += kDspAbsorbRows) {
      const uint32_t cnt = std::min(kDspAbsorbRows, n - at);
      const uint64_t in_ptr = taps_dev + static_cast<uint64_t>(at) * 4u * kDspH * 2u;
      launch_dspark_absorb_kernels(in_ptr, start + at, cnt, /*dev_pos=*/false);
    }
    dsp_end = start + n;
  }

  void launch_dspark_draft_kernels(uint32_t depth, uint32_t global_grid_chunks) {
    const uint32_t T = kDspRows;
    launch_embed(dsp_walk.addr(), embed, embed_norm, dsp_resid.addr(), 1u, kDspH, cfg.rms_norm_eps, stream);
    launch_dsp_fill_mask(dsp_mask, dsp_resid.addr() + static_cast<uint64_t>(kDspH) * 2u, T - 1u, kDspH, stream);
    launch_dsp_addnorm(dsp_resid.addr(), 0, 0, static_cast<int64_t>(T * kDspH),
                       dsp_layers[0].input_norm, dsp_x.addr(), T, kDspH, 1e-6f, stream);

    const float attn_scale = 1.0f / std::sqrt(128.0f);
    for (uint32_t l = 0; l < kDspLayers; ++l) {
      const auto& dl = dsp_layers[l];
      gemm_bf16(dsp_x.addr(), dl.qkv, dsp_qkv.addr(), T, kDspQ + 2u * kDspKV, kDspH, true);
      launch_dsp_qk_dev(dsp_qkv.addr(), dl.q_norm, dl.k_norm, dsp_q.addr(),
                        dsp_k[l].addr(), dsp_v[l].addr(), kDspQ + 2u * kDspKV, T,
                        24, 8, static_cast<int32_t>(dsp_rings[l]), dsp_pos_dev.addr(),
                        1e-6f, 1e6f, stream);
      const int32_t win = static_cast<int32_t>((l == 1u) ? dsp_rings[1] : 1024u);
      const int32_t gchunks = (l == 1u) ? static_cast<int32_t>(global_grid_chunks) : 2;
      launch_dsp_attend_dev(dsp_q.addr(), dsp_k[l].addr(), dsp_v[l].addr(),
                            dsp_po.addr(), dsp_pml.addr(), dsp_att.addr(),
                            static_cast<int32_t>(T), 24, 8, static_cast<int32_t>(dsp_rings[l]),
                            dsp_pos_dev.addr(), win, gchunks, attn_scale, stream);
      gemm_bf16(dsp_att.addr(), dl.o, dsp_y_f32.addr(), T, kDspH, kDspQ, false);
      launch_dsp_addnorm(dsp_resid.addr(), dsp_y_f32.addr(), 1, static_cast<int64_t>(T * kDspH),
                         dl.post_norm, dsp_x.addr(), T, kDspH, 1e-6f, stream);
      gemm_bf16(dsp_x.addr(), dl.gu, dsp_gu.addr(), T, 2u * kDspInter, kDspH, true);
      launch_dsp_silu(dsp_gu.addr(), dsp_act.addr(), T, kDspInter, stream);
      gemm_bf16(dsp_act.addr(), dl.down, dsp_y_f32.addr(), T, kDspH, kDspInter, false);
      const uint64_t next_norm = (l + 1u < kDspLayers) ? dsp_layers[l + 1u].input_norm : dsp_final_norm;
      launch_dsp_addnorm(dsp_resid.addr(), dsp_y_f32.addr(), 1, static_cast<int64_t>(T * kDspH),
                         next_norm, dsp_x.addr(), T, kDspH, 1e-6f, stream);
    }

    launch_dsp_ctx(dsp_x.addr() + kDspH * 2u, dsp_newest.addr(), dsp_rnn_w, dsp_rnn_b,
                   dsp_ctx_f32.addr(), T - 1u, kDspH, kDspRank, stream);
    cudaMemsetAsync(dsp_state.ptr, 0, kDspRank * 2u, stream);
    for (uint32_t step = 0; step < depth; ++step) {
      launch_dsp_rnn(dsp_ctx_f32.addr() + static_cast<uint64_t>(step) * 3u * kDspRank * 4u,
                     dsp_rnn_w, dsp_markov_w1, dsp_walk.addr(), static_cast<int32_t>(step),
                     dsp_state.addr(), dsp_latent.addr(), kDspRank, kDspH, stream);
      launch_mini_hidden(dsp_x.addr() + static_cast<uint64_t>(step + 1u) * kDspH * 2u,
                         static_cast<int64_t>(T * kDspH), dsp_latent.addr(),
                         dsp_hidden_w, dsp_hidden_b, dsp_hidden.addr(), kDspH, kDspRank, stream);
      launch_dsp_unembed_q4(dsp_hidden.addr(), dsp_unembed_q4.addr(), dsp_unembed_sc.addr(),
                            logits_buf.addr(), cfg.unpadded_vocab_size, kDspH, stream);
      // Omit redundant launch_softcap: tanh(x / cap) * cap is strictly increasing for cap > 0,
      // so greedy argmax is identical while saving `depth` full 200K-vocab FP32 read+write passes.
      launch_top1(logits_buf.addr(), 1u, cfg.unpadded_vocab_size, cfg.unpadded_vocab_size, 0u,
                  top1_val_buf.addr(), dsp_walk.addr() + static_cast<uint64_t>(step + 1u) * 4u, stream);
    }
  }

  bool dspark_draft_async(int32_t pending_tok, uint32_t depth, std::string& err) {
    const uint32_t T = kDspRows;
    const uint32_t p = dsp_end;
    const uint32_t actual_chunks = (p + T - 1u) / 1024u + 1u;
    uint32_t grid_chunks = 1u;
    while (grid_chunks < actual_chunks && grid_chunks < dsp_maxc) {
      grid_chunks <<= 1u;
    }
    if (grid_chunks > dsp_maxc) grid_chunks = dsp_maxc;

    h_pinned->dsp_tok = pending_tok;
    h_pinned->dsp_pos = static_cast<int32_t>(p);
    cudaMemcpyAsync(dsp_walk.ptr, &h_pinned->dsp_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dsp_pos_dev.ptr, &h_pinned->dsp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    if (opts.use_graphs) {
      const uint64_t gkey = (static_cast<uint64_t>(grid_chunks) << 8u) | static_cast<uint64_t>(depth);
      auto it = dsp_draft_graphs.find(gkey);
      if (it == dsp_draft_graphs.end()) {
        cudaStreamSynchronize(stream);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce0 = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
        if (ce0 != cudaSuccess) {
          err = std::string("dspark cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce0);
          return false;
        }
        launch_dspark_draft_kernels(depth, grid_chunks);
        const cudaError_t ce1 = cudaStreamEndCapture(stream, &graph);
        if (ce1 != cudaSuccess || !graph) {
          if (graph) cudaGraphDestroy(graph);
          err = std::string("dspark cudaStreamEndCapture failed: ") + cudaGetErrorString(ce1);
          return false;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t ce2 = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (ce2 != cudaSuccess || !exec) {
          err = std::string("dspark cudaGraphInstantiate failed: ") + cudaGetErrorString(ce2);
          return false;
        }
        it = dsp_draft_graphs.emplace(gkey, exec).first;
      }
      const cudaError_t lerr = cudaGraphLaunch(it->second, stream);
      if (lerr != cudaSuccess) {
        err = std::string("dspark cudaGraphLaunch failed: ") + cudaGetErrorString(lerr);
        return false;
      }
      return true;
    }

    launch_dspark_draft_kernels(depth, grid_chunks);
    return true;
  }

  void reset_state() {
    const uint64_t conv_bytes = cache_layout.total_bytes - cache_layout.conv_base_offset;
    cudaMemsetAsync(reinterpret_cast<void*>(cache_buf.addr() + cache_layout.conv_base_offset),
                    0, conv_bytes, stream);
    dsp_end = 0;
    vis_embeds_count = 0;
    vis_cursor = 0;
  }

  // Persist active [0, prefix_tokens) global Q4_HAD KV prefix (single-stream / slot 0, tok_off == 0)
  // across all global visits: 4 compact 2D slices per visit (k_packed, k_scales, v_packed, v_scales).
  size_t global_q4_prefix_bytes(uint32_t prefix_tokens) const {
    if (!q4_kv || prefix_tokens == 0u) return 0u;
    size_t n_global = 0u;
    for (size_t i = 0; i < plan.visits.size(); ++i) {
      if (plan.layers[plan.visits[i].layer].is_global) ++n_global;
    }
    const size_t pack_w = static_cast<size_t>(prefix_tokens) * (kHeadDim / 2u);
    const size_t scale_w = static_cast<size_t>(prefix_tokens) * (kHeadDim / 32u) * sizeof(uint16_t);
    return n_global * static_cast<size_t>(kv_heads_local) * 2u * (pack_w + scale_w);
  }

  bool copy_global_q4_prefix_d2h(uint32_t prefix_tokens, std::vector<uint8_t>& out,
                                 std::string& err) {
    if (!q4_kv || prefix_tokens == 0u) {
      out.clear();
      return true;
    }
    const size_t total = global_q4_prefix_bytes(prefix_tokens);
    out.resize(total);
    const uint64_t base = cache_buf.addr();
    const size_t pack_row = kHeadDim / 2u;
    const size_t scale_row = (kHeadDim / 32u) * sizeof(uint16_t);
    const size_t pack_w = static_cast<size_t>(prefix_tokens) * pack_row;
    const size_t scale_w = static_cast<size_t>(prefix_tokens) * scale_row;
    const size_t pack_h = static_cast<size_t>(kv_heads_local);
    size_t off = 0u;
    for (size_t i = 0; i < plan.visits.size(); ++i) {
      if (!plan.layers[plan.visits[i].layer].is_global) continue;
      const uint32_t ring = cache_layout.slots[i].ring;
      if (prefix_tokens > ring) {
        err = "inkling2 save_prefix_checkpoint global Q4 prefix_tokens exceeds ring";
        return false;
      }
      const auto& q4s = q4_slots[i];
      const size_t ring_pack_pitch = static_cast<size_t>(ring) * pack_row;
      const size_t ring_scale_pitch = static_cast<size_t>(ring) * scale_row;
      if (cudaMemcpy2DAsync(out.data() + off, pack_w,
                            reinterpret_cast<const void*>(base + q4s.k_packed_off),
                            ring_pack_pitch, pack_w, pack_h, cudaMemcpyDeviceToHost,
                            stream) != cudaSuccess) {
        err = "inkling2 save_prefix_checkpoint global Q4 k_packed D2H failed";
        return false;
      }
      off += pack_w * pack_h;
      if (cudaMemcpy2DAsync(out.data() + off, scale_w,
                            reinterpret_cast<const void*>(base + q4s.k_scales_off),
                            ring_scale_pitch, scale_w, pack_h, cudaMemcpyDeviceToHost,
                            stream) != cudaSuccess) {
        err = "inkling2 save_prefix_checkpoint global Q4 k_scales D2H failed";
        return false;
      }
      off += scale_w * pack_h;
      if (cudaMemcpy2DAsync(out.data() + off, pack_w,
                            reinterpret_cast<const void*>(base + q4s.v_packed_off),
                            ring_pack_pitch, pack_w, pack_h, cudaMemcpyDeviceToHost,
                            stream) != cudaSuccess) {
        err = "inkling2 save_prefix_checkpoint global Q4 v_packed D2H failed";
        return false;
      }
      off += pack_w * pack_h;
      if (cudaMemcpy2DAsync(out.data() + off, scale_w,
                            reinterpret_cast<const void*>(base + q4s.v_scales_off),
                            ring_scale_pitch, scale_w, pack_h, cudaMemcpyDeviceToHost,
                            stream) != cudaSuccess) {
        err = "inkling2 save_prefix_checkpoint global Q4 v_scales D2H failed";
        return false;
      }
      off += scale_w * pack_h;
    }
    return true;
  }

  bool copy_global_q4_prefix_h2d(uint32_t prefix_tokens, const std::vector<uint8_t>& in,
                                 std::string& err) {
    if (!q4_kv || prefix_tokens == 0u) return true;
    const size_t expected = global_q4_prefix_bytes(prefix_tokens);
    if (in.size() != expected) {
      err = "inkling2 restore_prefix_checkpoint global Q4 size mismatch";
      return false;
    }
    const uint64_t base = cache_buf.addr();
    const size_t pack_row = kHeadDim / 2u;
    const size_t scale_row = (kHeadDim / 32u) * sizeof(uint16_t);
    const size_t pack_w = static_cast<size_t>(prefix_tokens) * pack_row;
    const size_t scale_w = static_cast<size_t>(prefix_tokens) * scale_row;
    const size_t pack_h = static_cast<size_t>(kv_heads_local);
    size_t off = 0u;
    for (size_t i = 0; i < plan.visits.size(); ++i) {
      if (!plan.layers[plan.visits[i].layer].is_global) continue;
      const uint32_t ring = cache_layout.slots[i].ring;
      if (prefix_tokens > ring) {
        err = "inkling2 restore_prefix_checkpoint global Q4 prefix_tokens exceeds ring";
        return false;
      }
      const auto& q4s = q4_slots[i];
      const size_t ring_pack_pitch = static_cast<size_t>(ring) * pack_row;
      const size_t ring_scale_pitch = static_cast<size_t>(ring) * scale_row;
      if (cudaMemcpy2DAsync(reinterpret_cast<void*>(base + q4s.k_packed_off), ring_pack_pitch,
                            in.data() + off, pack_w, pack_w, pack_h, cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
        err = "inkling2 restore_prefix_checkpoint global Q4 k_packed H2D failed";
        return false;
      }
      off += pack_w * pack_h;
      if (cudaMemcpy2DAsync(reinterpret_cast<void*>(base + q4s.k_scales_off), ring_scale_pitch,
                            in.data() + off, scale_w, scale_w, pack_h, cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
        err = "inkling2 restore_prefix_checkpoint global Q4 k_scales H2D failed";
        return false;
      }
      off += scale_w * pack_h;
      if (cudaMemcpy2DAsync(reinterpret_cast<void*>(base + q4s.v_packed_off), ring_pack_pitch,
                            in.data() + off, pack_w, pack_w, pack_h, cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
        err = "inkling2 restore_prefix_checkpoint global Q4 v_packed H2D failed";
        return false;
      }
      off += pack_w * pack_h;
      if (cudaMemcpy2DAsync(reinterpret_cast<void*>(base + q4s.v_scales_off), ring_scale_pitch,
                            in.data() + off, scale_w, scale_w, pack_h, cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
        err = "inkling2 restore_prefix_checkpoint global Q4 v_scales H2D failed";
        return false;
      }
      off += scale_w * pack_h;
    }
    return true;
  }

  bool save_prefix_checkpoint(uint32_t slot, uint32_t pos, bool save_dsp, uint64_t aux_digest,
                              std::string& err) {
    auto& ckpt = prefix_cache.upsert_checkpoint(slot, pos, save_dsp && has_dspark, aux_digest);
    auto& p = ckpt.payload;

    const size_t conv_bytes =
        static_cast<size_t>(cache_layout.total_bytes - cache_layout.conv_base_offset);
    p.conv.resize(conv_bytes);
    if (conv_bytes > 0 &&
        cudaMemcpyAsync(p.conv.data(),
                        reinterpret_cast<const void*>(cache_buf.addr() + cache_layout.conv_base_offset),
                        conv_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
      err = "inkling2 save_prefix_checkpoint conv D2H failed";
      return false;
    }

    size_t sliding_total = 0;
    for (size_t i = 0; i < plan.visits.size(); ++i) {
      if (!plan.layers[plan.visits[i].layer].is_global) {
        sliding_total += static_cast<size_t>(cache_layout.slots[i].kv_bytes);
      }
    }
    p.sliding_kv.resize(sliding_total);
    size_t soff = 0;
    for (size_t i = 0; i < plan.visits.size(); ++i) {
      if (plan.layers[plan.visits[i].layer].is_global) continue;
      const size_t bytes = static_cast<size_t>(cache_layout.slots[i].kv_bytes);
      if (bytes > 0 &&
          cudaMemcpyAsync(p.sliding_kv.data() + soff,
                          reinterpret_cast<const void*>(cache_buf.addr() + cache_layout.slots[i].kv_offset),
                          bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "inkling2 save_prefix_checkpoint sliding_kv D2H failed";
        return false;
      }
      soff += bytes;
    }

    if (q4_kv) {
      if (!copy_global_q4_prefix_d2h(pos, p.global_q4_kv, err)) return false;
      p.global_q4_tokens = pos;
    } else {
      p.global_q4_kv.clear();
      p.global_q4_tokens = 0u;
    }

    if (save_dsp && has_dspark) {
      p.dsp_k0.resize(dsp_k[0].bytes);
      p.dsp_v0.resize(dsp_v[0].bytes);
      p.dsp_k2.resize(dsp_k[2].bytes);
      p.dsp_v2.resize(dsp_v[2].bytes);
      p.dsp_newest.resize(dsp_newest.bytes);
      p.dsp_end = dsp_end;
      if (cudaMemcpyAsync(p.dsp_k0.data(), dsp_k[0].ptr, dsp_k[0].bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaMemcpyAsync(p.dsp_v0.data(), dsp_v[0].ptr, dsp_v[0].bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaMemcpyAsync(p.dsp_k2.data(), dsp_k[2].ptr, dsp_k[2].bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaMemcpyAsync(p.dsp_v2.data(), dsp_v[2].ptr, dsp_v[2].bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaMemcpyAsync(p.dsp_newest.data(), dsp_newest.ptr, dsp_newest.bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "inkling2 save_prefix_checkpoint dspark D2H failed";
        return false;
      }
    } else {
      p.dsp_k0.clear();
      p.dsp_v0.clear();
      p.dsp_k2.clear();
      p.dsp_v2.clear();
      p.dsp_newest.clear();
      p.dsp_end = 0;
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "inkling2 save_prefix_checkpoint sync failed";
      return false;
    }
    return true;
  }

  bool restore_prefix_checkpoint(uint32_t slot, bool restore_dsp, std::string& err) {
    const auto* ckpt = prefix_cache.find_slot(slot);
    if (!ckpt) {
      err = "inkling2 missing prefix checkpoint slot";
      return false;
    }
    const auto& p = ckpt->payload;
    if (!p.conv.empty() &&
        cudaMemcpyAsync(reinterpret_cast<void*>(cache_buf.addr() + cache_layout.conv_base_offset),
                        p.conv.data(), p.conv.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      err = "inkling2 restore_prefix_checkpoint conv H2D failed";
      return false;
    }

    size_t soff = 0;
    for (size_t i = 0; i < plan.visits.size(); ++i) {
      if (plan.layers[plan.visits[i].layer].is_global) continue;
      const size_t bytes = static_cast<size_t>(cache_layout.slots[i].kv_bytes);
      if (soff + bytes > p.sliding_kv.size()) {
        err = "inkling2 restore_prefix_checkpoint sliding_kv size mismatch";
        return false;
      }
      if (bytes > 0 &&
          cudaMemcpyAsync(reinterpret_cast<void*>(cache_buf.addr() + cache_layout.slots[i].kv_offset),
                          p.sliding_kv.data() + soff, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "inkling2 restore_prefix_checkpoint sliding_kv H2D failed";
        return false;
      }
      soff += bytes;
    }

    if (q4_kv) {
      if (p.global_q4_tokens != ckpt->pos) {
        err = "inkling2 restore_prefix_checkpoint global Q4 token count mismatch";
        return false;
      }
      if (!copy_global_q4_prefix_h2d(p.global_q4_tokens, p.global_q4_kv, err)) return false;
    }

    if (restore_dsp && ckpt->drafter_valid && has_dspark &&
        p.dsp_k0.size() == dsp_k[0].bytes && p.dsp_v0.size() == dsp_v[0].bytes &&
        p.dsp_k2.size() == dsp_k[2].bytes && p.dsp_v2.size() == dsp_v[2].bytes &&
        p.dsp_newest.size() == dsp_newest.bytes) {
      if (cudaMemcpyAsync(dsp_k[0].ptr, p.dsp_k0.data(), p.dsp_k0.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(dsp_v[0].ptr, p.dsp_v0.data(), p.dsp_v0.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(dsp_k[2].ptr, p.dsp_k2.data(), p.dsp_k2.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(dsp_v[2].ptr, p.dsp_v2.data(), p.dsp_v2.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(dsp_newest.ptr, p.dsp_newest.data(), p.dsp_newest.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "inkling2 restore_prefix_checkpoint dspark H2D failed";
        return false;
      }
      dsp_end = p.dsp_end;
    } else {
      dsp_end = 0;
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "inkling2 restore_prefix_checkpoint sync failed";
      return false;
    }
    return true;
  }

  bool set_vision_embeds(const uint16_t* data, uint32_t n_tokens, std::string& err) {
    vis_embeds_count = n_tokens;
    vis_cursor = 0;
    if (n_tokens == 0) return true;
    const size_t bytes = static_cast<size_t>(n_tokens) * cfg.hidden_size * sizeof(uint16_t);
    if (vis_embeds_buf.bytes < bytes) {
      if (!vis_embeds_buf.alloc(bytes, err)) return false;
    }
    const cudaError_t ce =
        cudaMemcpyAsync(vis_embeds_buf.ptr, data, bytes, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) {
      err = std::string("vis_embeds H2D failed: ") + cudaGetErrorString(ce);
      return false;
    }
    return true;
  }

  bool allreduce_bf16(uint64_t buf_bf16, size_t count, std::string& err) {
    if (opts.world <= 1u) return true;
    if (use_nccl_active) {
      return nccl.allreduce_bf16_inplace(buf_bf16, count, stream, err);
    }
    launch_bf16_to_f32(buf_bf16, rdma_src_f32_buf.addr(), count, stream);
    if (!rdma_ring.all_gather_f32(rdma_src_f32_buf.addr(), rdma_dst_f32_buf.addr(), count, stream, err)) {
      return false;
    }
    launch_reduce_ranks_f32_to_bf16(rdma_dst_f32_buf.addr(), buf_bf16, count, opts.world, stream);
    return true;
  }

  // Enqueue pure device kernels for `rows` tokens using already-staged device metadata
  // (ids_buf, pos_buf, seg_of_buf, segs_buf, tiles_buf). 100% CUDA-Graph capturable!
  bool launch_forward_kernels(uint32_t rows, uint32_t n_tiles, uint32_t global_stride,
                              bool compute_last_logits, bool compute_all_logits,
                              bool capture_taps, bool record_hist,
                              const std::vector<VisSplice>* vis_splices, std::string& err,
                              uint32_t n_streams = 1u, bool use_batch_slots = false,
                              uint32_t max_kv_len = 0u) {
    const uint32_t h = cfg.hidden_size;
    const uint32_t q_w = q_heads_local * kHeadDim;
    const uint32_t kv_w = kv_heads_local * kHeadDim;
    const uint32_t rel_w = q_heads_local * cfg.d_rel;
    const uint32_t taps_w = kv_heads_local * kConvTaps;
    const uint32_t sliding_stride = attn_slots_for(false, cfg.sliding_window_size, opts.max_ctx);

    launch_embed(ids_buf.addr(), embed, embed_norm, partial_a_buf.addr(), rows, h, cfg.rms_norm_eps, stream);
    if (vis_splices && !vis_splices->empty()) {
      const size_t row_bytes = static_cast<size_t>(h) * 2u;
      for (const auto& sp : *vis_splices) {
        cudaMemcpyAsync(reinterpret_cast<void*>(partial_a_buf.addr() + sp.local_row * row_bytes),
                        reinterpret_cast<const void*>(vis_embeds_buf.addr() + sp.vis_row * row_bytes),
                        sp.len * row_bytes, cudaMemcpyDeviceToDevice, stream);
      }
    }

    uint64_t partial = partial_a_buf.addr();
    uint64_t next = partial_b_buf.addr();
    uint32_t n_blocks = 0;

    auto make_mix = [&](uint64_t part_ptr, uint64_t query_ptr, const uint64_t norms[3],
                        uint64_t out_ptr, uint32_t nq, bool part_bf16, uint32_t nb) {
      MixArgsPod m{};
      for (uint32_t b = 0; b < nb; ++b) m.blocks[b] = blocks_buf[b].addr();
      m.partial = part_ptr;
      m.query = query_ptr;
      m.norm[0] = norms[0];
      m.norm[1] = norms[1];
      m.norm[2] = norms[2];
      m.out = out_ptr;
      m.n_blocks = static_cast<int32_t>(nb);
      m.partial_bf16 = part_bf16 ? 1 : 0;
      m.nq = static_cast<int32_t>(nq);
      m.rows = static_cast<int32_t>(rows);
      m.c = static_cast<int32_t>(h);
      m.eps = cfg.rms_norm_eps;
      return m;
    };

    auto make_ar = [&](uint64_t part_ptr, uint64_t query_ptr, uint64_t out_ptr,
                       uint32_t nq, bool part_bf16, uint32_t nb) {
      ArArgsPod a{};
      for (uint32_t b = 0; b < nb; ++b) a.blocks[b] = blocks_buf[b].addr();
      a.partial = part_ptr;
      a.query = query_ptr;
      a.out = out_ptr;
      a.n_blocks = static_cast<int32_t>(nb);
      a.partial_bf16 = part_bf16 ? 1 : 0;
      a.nq = static_cast<int32_t>(nq);
      a.rows = static_cast<int32_t>(rows);
      a.c = static_cast<int32_t>(h);
      a.eps = cfg.rms_norm_eps;
      return a;
    };

    const size_t raw_stride = static_cast<size_t>(rows) * h * 4u;
    const size_t norm_stride = static_cast<size_t>(rows) * h * 2u;

    for (uint32_t vi = 0; vi < plan.visits.size(); ++vi) {
      const auto& visit = plan.visits[vi];
      const auto& lp = plan.layers[visit.layer];
      const auto& lw = layers[visit.layer];

      if (capture_taps) {
        for (uint32_t ch = 0; ch < 3u; ++ch) {
          if (vi == kDspTaps[ch]) {
            launch_mini_tap(partial, taps_buf.addr(), rows, ch, h, stream);
          }
        }
      }

      if (cfg.is_loop() && visit.pass >= 2u && visit.layer == cfg.loop.core_start) {
        cudaMemcpyAsync(reinterpret_cast<void*>(partial), prelude_buf.ptr,
                        static_cast<size_t>(rows) * h * 2u, cudaMemcpyDeviceToDevice, stream);
        n_blocks = 1u;
      }

      const bool messages = visit.has_messages;
      if (messages) {
        const uint32_t core_j = visit.layer - cfg.loop.core_start;
        launch_loop_messages(bank0_buf.addr(), bank1_buf.addr(),
                             cross_qm + 2ull * core_j * h * 4u,
                             cross_kv + 2ull * core_j * h * 4u,
                             messages_buf.addr(), rows, 1u, h, cfg.rms_norm_eps, stream);
      }

      const uint32_t nq = lp.is_global ? 3u : 1u;
      const uint64_t query = attn_queries[visit.layer];
      if (messages) {
        const bool once = (nq == 1u);
        launch_loop_ar(make_ar(partial, query,
                               once ? normalized_buf.addr() : raw_buf.addr(),
                               nq, true, n_blocks), stream);
        GateRolesPod gr{};
        MixArgsPod mr[3]{};
        for (uint32_t r = 0; r < 3u; ++r) {
          const auto& ctl = lw.controllers[r];
          const uint64_t st_ptr = raw_buf.addr() + r * raw_stride;
          const uint64_t z_ptr = zeta_buf.addr() + r * static_cast<size_t>(rows) * kLoopRank * 2u;
          gr.h[r] = once ? normalized_buf.addr() : st_ptr;
          gr.m[r] = messages_buf.addr() + r * raw_stride;
          gr.down[r] = ctl.down;
          gr.zeta[r] = z_ptr;
          gr.forget[r] = ctl.forget;
          gr.gain[r] = ctl.gain;
          gr.out[r] = st_ptr;
          const uint64_t n3[3] = {lw.attn.norms[r], lw.attn.norms[r], lw.attn.norms[r]};
          mr[r] = make_mix(st_ptr, 0, n3, normalized_buf.addr() + r * norm_stride, 1u, false, 0u);
        }
        gr.c = static_cast<int32_t>(h);
        gr.eps = cfg.rms_norm_eps;
        launch_loop_gate_roles(gr, 3u, rows, stream);
        launch_mix_roles(mr, 3u, stream);
      } else {
        launch_mix(make_mix(partial, query, lw.attn.norms, normalized_buf.addr(),
                            nq, true, n_blocks), stream);
      }

      const uint64_t u_q = normalized_buf.addr();
      const uint64_t u_k = (lp.is_global || messages) ? (normalized_buf.addr() + norm_stride) : u_q;
      const uint64_t u_v = (lp.is_global || messages) ? (normalized_buf.addr() + 2u * norm_stride) : u_q;

      if (lw.attn.wq_sc != 0) {
        proj_attn_q8(u_q, lw.attn.wq, lw.attn.wq_sc, q_raw_buf.addr(), rows, q_w, h);
        gemm_bf16(u_k, lw.attn.wk, k_raw_buf.addr(), rows, kv_w, h, true);
        gemm_bf16(u_v, lw.attn.wv, v_raw_buf.addr(), rows, kv_w, h, true);
      } else if (rows >= 2u && cublas) {
        gemm_bf16(u_q, lw.attn.wq, q_raw_buf.addr(), rows, q_w, h, true);
        gemm_bf16(u_k, lw.attn.wk, k_raw_buf.addr(), rows, kv_w, h, true);
        gemm_bf16(u_v, lw.attn.wv, v_raw_buf.addr(), rows, kv_w, h, true);
      } else {
        launch_loop_project_qkv(u_q, u_k, u_v, lw.attn.wq, lw.attn.wk, lw.attn.wv,
                                q_raw_buf.addr(), k_raw_buf.addr(), v_raw_buf.addr(),
                                rows, h, q_w, kv_w, stream);
      }
      gemm_bf16(u_q, lw.attn.wr, rel_raw_buf.addr(), rows, rel_w, h, true);
      if (lw.attn.gate_sc != 0) {
        proj_attn_q8(u_q, lw.attn.gate, lw.attn.gate_sc, gate_buf.addr(), rows, q_w, h);
      } else {
        gemm_bf16(u_q, lw.attn.gate, gate_buf.addr(), rows, q_w, h, true);
      }
      gemm_bf16(u_q, lw.attn.sink, sink_buf.addr(), rows, q_heads_local, h, true);

      if (lp.is_global) {
        launch_rowdot(u_k, lw.attn.k_dynamic, k_dyn_buf.addr(), rows, taps_w, h, false, false, stream);
        launch_loop_round_bf16(k_dyn_buf.addr(), k_dyn_buf.addr(), static_cast<size_t>(rows) * taps_w, stream);
        launch_rowdot(u_v, lw.attn.v_dynamic, v_dyn_buf.addr(), rows, taps_w, h, false, false, stream);
        launch_loop_round_bf16(v_dyn_buf.addr(), v_dyn_buf.addr(), static_cast<size_t>(rows) * taps_w, stream);
      }

      for (uint32_t kind = 0; kind < 2u; ++kind) {
        ConvArgsPod ca{};
        ca.x = (kind == 0u) ? k_raw_buf.addr() : v_raw_buf.addr();
        ca.state = use_batch_slots ? batch_conv_addr(visit.cache_slot, kind)
                                   : conv_addr(visit.cache_slot, kind);
        ca.w = (kind == 0u) ? lw.attn.k_conv : lw.attn.v_conv;
        ca.dyn = lp.is_global ? ((kind == 0u) ? k_dyn_buf.addr() : v_dyn_buf.addr()) : 0;
        ca.out = (kind == 0u) ? k_conv_buf.addr() : v_conv_buf.addr();
        ca.segs = use_batch_slots ? conv_segs_buf.addr() : 0;
        ca.state_stride = use_batch_slots
                              ? static_cast<int64_t>(conv_slot_stride_bytes / sizeof(float))
                              : 0;
        ca.hist = record_hist ? (conv_hist_buf.addr() + conv_hist_offsets[visit.cache_slot * 4u + kind]) : 0;
        ca.x_bf16 = 1;
        ca.heads = static_cast<int32_t>(kv_heads_local);
        ca.c = static_cast<int32_t>(kv_w);
        ca.rows = static_cast<int32_t>(rows);
        ca.mode = 0;
        launch_conv(ca, n_streams, stream);
      }

      const auto& cslot = cache_layout.slots[visit.cache_slot];
      const uint64_t active_segs =
          (use_batch_slots && !lp.is_global) ? segs_sliding_buf.addr() : segs_buf.addr();
      const uint32_t window = lp.is_global ? 0u : cfg.sliding_window_size;
      const uint32_t chunk = lp.is_global ? kAttnGlobalChunk : kAttnSlidingChunk;
      const uint32_t stride = lp.is_global ? global_stride : sliding_stride;

      if (lp.is_global && q4_kv) {
        const auto& q4s = q4_slots[visit.cache_slot];
        const uint64_t base = cache_buf.addr();
        const int prep_rc = bf::kv::launch_kv_q4_had_inkling2_prep_pack_bf16(
            reinterpret_cast<const uint16_t*>(q_raw_buf.addr()),
            reinterpret_cast<const uint16_t*>(k_conv_buf.addr()),
            reinterpret_cast<const uint16_t*>(v_conv_buf.addr()),
            reinterpret_cast<const uint16_t*>(rel_raw_buf.addr()),
            reinterpret_cast<const uint16_t*>(lw.attn.q_scale),
            reinterpret_cast<const uint16_t*>(lw.attn.rel_scale),
            reinterpret_cast<const int32_t*>(pos_buf.addr()),
            reinterpret_cast<const int32_t*>(seg_of_buf.addr()),
            reinterpret_cast<const bf::kv::Inkling2SegPod*>(active_segs),
            reinterpret_cast<uint16_t*>(q_prep_buf.addr()),
            reinterpret_cast<uint16_t*>(rel_prep_buf.addr()),
            reinterpret_cast<uint8_t*>(base + q4s.k_packed_off),
            reinterpret_cast<uint16_t*>(base + q4s.k_scales_off),
            reinterpret_cast<uint8_t*>(base + q4s.v_packed_off),
            reinterpret_cast<uint16_t*>(base + q4s.v_scales_off),
            static_cast<int>(rows), static_cast<int>(q_heads_local),
            static_cast<int>(kv_heads_local), static_cast<int>(cslot.ring), true,
            cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
            static_cast<float>(cfg.log_scaling_n_floor), cfg.log_scaling_alpha,
            cfg.rms_norm_eps, stream);
        if (prep_rc != 0) {
          err = "inkling2 Q4_HAD prep_pack launch failed: cudaError=" + std::to_string(prep_rc);
          return false;
        }
        launch_rel_table(rel_prep_buf.addr(), lw.attn.rel_proj, rel_table_buf.addr(),
                         rows, q_heads_local, stream);
        const uint32_t eff_max_kv =
            (max_kv_len > 0u) ? max_kv_len : (global_stride * kAttnGlobalChunk);
        const int req_splits =
            (rows <= static_cast<uint32_t>(bf::kv::kInkling2SplitRows) || n_streams > 1u)
                ? static_cast<int>(
                      std::min<uint32_t>(64u, 16u * std::min<uint32_t>(global_stride, 4u)))
                : static_cast<int>(
                      std::min<uint32_t>(16u, std::max<uint32_t>(1u, (eff_max_kv + 1023u) / 1024u)));
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const int attn_rc = bf::kv::launch_kv_q4_had_inkling2_attend_bf16(
            reinterpret_cast<const uint16_t*>(q_prep_buf.addr()),
            reinterpret_cast<const uint8_t*>(base + q4s.k_packed_off),
            reinterpret_cast<const uint16_t*>(base + q4s.k_scales_off),
            reinterpret_cast<const uint8_t*>(base + q4s.v_packed_off),
            reinterpret_cast<const uint16_t*>(base + q4s.v_scales_off),
            reinterpret_cast<const uint16_t*>(rel_table_buf.addr()),
            reinterpret_cast<const uint16_t*>(sink_buf.addr()),
            reinterpret_cast<const uint16_t*>(gate_buf.addr()),
            reinterpret_cast<const int32_t*>(pos_buf.addr()),
            reinterpret_cast<const int32_t*>(seg_of_buf.addr()),
            reinterpret_cast<const bf::kv::Inkling2SegPod*>(active_segs),
            reinterpret_cast<float*>(part_o_buf.addr()),
            part_ml_buf.ptr,
            reinterpret_cast<uint16_t*>(attn_heads_buf.addr()),
            static_cast<int>(rows), static_cast<int>(q_heads_local),
            static_cast<int>(kv_heads_local), static_cast<int>(cslot.ring),
            static_cast<int>(n_streams), static_cast<int>(eff_max_kv), req_splits, part_slots,
            attn_scale, stream);
        if (attn_rc != 0) {
          err = "inkling2 Q4_HAD attend launch failed: cudaError=" + std::to_string(attn_rc);
          return false;
        }
      } else {
        const uint64_t kc = (use_batch_slots && !lp.is_global)
                                ? (sliding_batch_buf.addr() + sliding_visit_offsets[visit.cache_slot])
                                : (cache_buf.addr() + cslot.kv_offset);
        const uint64_t vc = kc + cslot.kv_bytes / 2u;

        launch_attn_prep(q_raw_buf.addr(), k_conv_buf.addr(), v_conv_buf.addr(), rel_raw_buf.addr(),
                         lw.attn.q_scale, lw.attn.rel_scale, pos_buf.addr(), seg_of_buf.addr(),
                         active_segs, q_prep_buf.addr(), rel_prep_buf.addr(), kc, vc,
                         rows, q_heads_local, kv_heads_local, cslot.ring, lp.is_global,
                         cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                         static_cast<float>(cfg.log_scaling_n_floor), cfg.log_scaling_alpha,
                         cfg.rms_norm_eps, stream);
        launch_rel_table(rel_prep_buf.addr(), lw.attn.rel_proj, rel_table_buf.addr(),
                         rows, q_heads_local, stream);
        launch_attend(q_prep_buf.addr(), kc, vc, rel_table_buf.addr(), active_segs,
                      tiles_buf.addr(), part_o_buf.addr(), part_ml_buf.addr(), sink_buf.addr(),
                      gate_buf.addr(), pos_buf.addr(), attn_heads_buf.addr(), rows, q_heads_local,
                      kv_heads_local, cslot.ring, window, chunk, stride, part_slots, n_tiles,
                      n_streams, stream);
      }

      if (lw.attn.wo_sc != 0) {
        proj_attn_q8(attn_heads_buf.addr(), lw.attn.wo, lw.attn.wo_sc, attn_out_buf.addr(), rows, h, q_w);
      } else {
        gemm_bf16(attn_heads_buf.addr(), lw.attn.wo, attn_out_buf.addr(), rows, h, q_w, true);
      }

      if (tp_attn && opts.world > 1u) {
        if (!allreduce_bf16(attn_out_buf.addr(), static_cast<size_t>(rows) * h, err)) return false;
      }

      if (lp.boundary) {
        cudaMemcpyAsync(blocks_buf[n_blocks].ptr, reinterpret_cast<const void*>(partial),
                        static_cast<size_t>(rows) * h * 2u, cudaMemcpyDeviceToDevice, stream);
        ++n_blocks;
      }

      {
        ConvArgsPod ca{};
        ca.x = attn_out_buf.addr();
        ca.state = use_batch_slots ? batch_conv_addr(visit.cache_slot, 2u)
                                   : conv_addr(visit.cache_slot, 2u);
        ca.w = lw.attn_conv;
        ca.base = lp.boundary ? 0 : partial;
        ca.resid = t_buf.addr();
        ca.segs = use_batch_slots ? conv_segs_buf.addr() : 0;
        ca.state_stride = use_batch_slots
                              ? static_cast<int64_t>(conv_slot_stride_bytes / sizeof(float))
                              : 0;
        ca.hist = record_hist ? (conv_hist_buf.addr() + conv_hist_offsets[visit.cache_slot * 4u + 2u]) : 0;
        ca.x_bf16 = 1;
        ca.heads = 1;
        ca.c = static_cast<int32_t>(h);
        ca.rows = static_cast<int32_t>(rows);
        ca.mode = 1;
        launch_conv(ca, n_streams, stream);
      }

      const uint64_t mlp_n3[3] = {lw.mlp_norm, lw.mlp_norm, lw.mlp_norm};
      if (messages) {
        launch_loop_ar(make_ar(t_buf.addr(), mlp_queries[visit.layer], raw_buf.addr(),
                               1u, false, n_blocks), stream);
        const auto& ctl = lw.controllers[3];
        launch_loop_gate(raw_buf.addr(), messages_buf.addr() + 3u * raw_stride,
                         ctl.down, ctl.forget, ctl.gain, zeta_buf.addr(), raw_buf.addr(),
                         rows, h, cfg.rms_norm_eps, stream);
        launch_mix(make_mix(raw_buf.addr(), 0, mlp_n3, normalized_buf.addr(),
                            1u, false, 0u), stream);
      } else {
        launch_mix(make_mix(t_buf.addr(), mlp_queries[visit.layer], mlp_n3,
                            normalized_buf.addr(), 1u, false, n_blocks), stream);
      }

      if (capture_pre_mlp_bf16 != nullptr && visit.layer < cfg.num_hidden_layers) {
        const uint64_t last_row = normalized_buf.addr() + static_cast<size_t>(rows - 1u) * h * 2u;
        cudaMemcpyAsync(capture_pre_mlp_bf16 + static_cast<size_t>(visit.layer) * h,
                        reinterpret_cast<const void*>(last_row),
                        static_cast<size_t>(h) * 2u, cudaMemcpyDeviceToHost, stream);
      }

      launch_rowdot(normalized_buf.addr(), lw.router, route_scores_buf.addr(),
                    rows, cfg.n_routed_experts, h, false, true, stream);
      launch_topk(route_scores_buf.addr(), lw.router_bias, route_pick_buf.addr(),
                  route_weights_buf.addr(), rows, cfg.n_routed_experts,
                  cfg.num_experts_per_tok, cfg.route_scale, stream);

      if (opts.world > 1u) {
        launch_filter_local_picks(route_pick_buf.addr(),
                                  static_cast<size_t>(rows) * cfg.num_experts_per_tok,
                                  static_cast<int32_t>(expert_start),
                                  static_cast<int32_t>(experts_local), stream);
      }

      launch_modelopt_moe(lw.w13, lw.w2, normalized_buf.addr(), h, route_pick_buf.addr(),
                          route_weights_buf.addr(), moe_out_buf.addr(), moe_scratch_buf.addr(),
                          rows, cfg.num_experts_per_tok, experts_local, h, cfg.intermediate_size,
                          cfg.mlp_gate_softcap, cfg.mlp_up_softcap, resident_moe_blocks, stream);

      if (opts.world > 1u) {
        if (!allreduce_bf16(moe_out_buf.addr(), static_cast<size_t>(rows) * h, err)) return false;
      }

      {
        ConvArgsPod ca{};
        ca.x = moe_out_buf.addr();
        ca.state = use_batch_slots ? batch_conv_addr(visit.cache_slot, 3u)
                                   : conv_addr(visit.cache_slot, 3u);
        ca.w = lw.mlp_conv;
        ca.resid = t_buf.addr();
        ca.out = next;
        ca.segs = use_batch_slots ? conv_segs_buf.addr() : 0;
        ca.state_stride = use_batch_slots
                              ? static_cast<int64_t>(conv_slot_stride_bytes / sizeof(float))
                              : 0;
        ca.hist = record_hist ? (conv_hist_buf.addr() + conv_hist_offsets[visit.cache_slot * 4u + 3u]) : 0;
        ca.x_bf16 = 1;
        ca.heads = 1;
        ca.c = static_cast<int32_t>(h);
        ca.rows = static_cast<int32_t>(rows);
        ca.mode = 2;
        launch_conv(ca, n_streams, stream);
      }
      std::swap(partial, next);

      if (capture_post_layer_bf16 != nullptr && visit.layer < cfg.num_hidden_layers) {
        const uint64_t last_row = partial + static_cast<size_t>(rows - 1u) * h * 2u;
        cudaMemcpyAsync(capture_post_layer_bf16 + static_cast<size_t>(visit.layer) * h,
                        reinterpret_cast<const void*>(last_row),
                        static_cast<size_t>(h) * 2u, cudaMemcpyDeviceToHost, stream);
      }

      if (cfg.is_loop()) {
        if (visit.layer + 1u == cfg.loop.core_start) {
          cudaMemcpyAsync(prelude_buf.ptr, reinterpret_cast<const void*>(partial),
                          static_cast<size_t>(rows) * h * 2u, cudaMemcpyDeviceToDevice, stream);
        }
        if (visit.pass > 0u && visit.pass < cfg.loop.passes && visit.layer + 1u == cfg.loop.core_end) {
          cudaMemcpyAsync(bank0_buf.ptr, blocks_buf[n_blocks - 1u].ptr,
                          static_cast<size_t>(rows) * h * 2u, cudaMemcpyDeviceToDevice, stream);
          cudaMemcpyAsync(bank1_buf.ptr, reinterpret_cast<const void*>(partial),
                          static_cast<size_t>(rows) * h * 2u, cudaMemcpyDeviceToDevice, stream);
        }
      }
    }

    if (!compute_last_logits && !compute_all_logits && !capture_taps &&
        capture_final_bf16 == nullptr) {
      return true;
    }

    const uint64_t final_n3[3] = {norm, norm, norm};
    launch_mix(make_mix(partial, output_query, final_n3, hidden_buf.addr(), 1u, true, n_blocks), stream);
    if (capture_final_bf16 != nullptr) {
      const uint64_t last_row = hidden_buf.addr() + static_cast<size_t>(rows - 1u) * h * 2u;
      cudaMemcpyAsync(capture_final_bf16, reinterpret_cast<const void*>(last_row),
                      static_cast<size_t>(h) * 2u, cudaMemcpyDeviceToHost, stream);
    }
    if (capture_taps) {
      launch_mini_tap(hidden_buf.addr(), taps_buf.addr(), rows, 3u, h, stream);
    }
    if (!compute_last_logits && !compute_all_logits) return true;

    if (compute_all_logits) {
      if (unembed_sc != 0) {
        launch_rowdot_q8_row(hidden_buf.addr(), unembed, unembed_sc, logits_buf.addr(),
                             rows, cfg.unpadded_vocab_size, h, /*out_bf16=*/false, stream);
      } else {
        gemm_bf16(hidden_buf.addr(), unembed, logits_buf.addr(), rows, cfg.unpadded_vocab_size, h, false);
      }
      launch_loop_round_bf16(logits_buf.addr(), logits_buf.addr(),
                             static_cast<size_t>(rows) * cfg.unpadded_vocab_size, stream);
      launch_softcap(logits_buf.addr(), static_cast<size_t>(rows) * cfg.unpadded_vocab_size,
                     cfg.final_logit_softcapping, stream);
    } else {
      const uint64_t last_h = hidden_buf.addr() + static_cast<size_t>(rows - 1u) * h * 2u;
      if (unembed_sc != 0) {
        launch_rowdot_q8_row(last_h, unembed, unembed_sc, logits_buf.addr(),
                             1u, cfg.unpadded_vocab_size, h, /*out_bf16=*/false, stream);
      } else {
        launch_rowdot(last_h, unembed, logits_buf.addr(), 1u, cfg.unpadded_vocab_size, h, false, false, stream);
      }
      launch_loop_round_bf16(logits_buf.addr(), logits_buf.addr(), cfg.unpadded_vocab_size, stream);
      launch_softcap(logits_buf.addr(), cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream);
    }
    return true;
  }

  bool forward_chunk_impl(const int32_t* tokens, uint64_t dev_tokens_addr, uint32_t rows, uint32_t p0,
                          bool compute_last_logits, std::string& err,
                          bool compute_all_logits = false, bool capture_taps = false,
                          bool record_hist = false) {
    if (rows == 0 || rows > opts.max_prompt_rows || p0 + rows > opts.max_ctx) {
      err = "invalid chunk range";
      return false;
    }

    const uint32_t group = q_heads_local / kv_heads_local;
    const bool use_pinned = (h_pinned != nullptr) && (rows <= 16u) &&
                            (dev_tokens_addr != 0 || compute_last_logits || compute_all_logits);

    uint32_t n_tiles = 0;
    if (use_pinned) {
      for (uint32_t i = 0; i < rows; ++i) {
        h_pinned->pos[i] = static_cast<int32_t>(p0 + i);
        h_pinned->seg_of[i] = 0;
      }
      SegPod& seg = h_pinned->segs[0];
      seg = SegPod{};
      seg.row0 = 0;
      seg.n = static_cast<int32_t>(rows);
      seg.p0 = static_cast<int32_t>(p0);
      seg.off = 0;
      n_tiles = build_tiles(&seg, 1, group, h_pinned->tiles, 256);

      if (dev_tokens_addr != 0) {
        cudaMemcpyAsync(ids_buf.ptr, reinterpret_cast<const void*>(dev_tokens_addr),
                        rows * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
      } else {
        std::memcpy(h_pinned->ids, tokens, rows * sizeof(int32_t));
        cudaMemcpyAsync(ids_buf.ptr, h_pinned->ids, rows * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream);
      }
      cudaMemcpyAsync(pos_buf.ptr, h_pinned->pos, rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(seg_of_buf.ptr, h_pinned->seg_of, rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(segs_buf.ptr, &seg, sizeof(SegPod), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(tiles_buf.ptr, h_pinned->tiles, n_tiles * sizeof(TilePod), cudaMemcpyHostToDevice, stream);
    } else {
      std::vector<int32_t> pos(rows);
      std::vector<int32_t> seg_of(rows, 0);
      for (uint32_t i = 0; i < rows; ++i) pos[i] = static_cast<int32_t>(p0 + i);
      SegPod seg{};
      seg.row0 = 0;
      seg.n = static_cast<int32_t>(rows);
      seg.p0 = static_cast<int32_t>(p0);
      seg.off = 0;

      TilePod tiles[2 * 256]{};
      n_tiles = build_tiles(&seg, 1, group, tiles, 256);

      if (dev_tokens_addr != 0) {
        cudaMemcpyAsync(ids_buf.ptr, reinterpret_cast<const void*>(dev_tokens_addr),
                        rows * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
      } else {
        cudaMemcpyAsync(ids_buf.ptr, tokens, rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
      }
      cudaMemcpyAsync(pos_buf.ptr, pos.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(seg_of_buf.ptr, seg_of.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(segs_buf.ptr, &seg, sizeof(SegPod), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(tiles_buf.ptr, tiles, n_tiles * sizeof(TilePod), cudaMemcpyHostToDevice, stream);
    }

    // Collect any image placeholder runs in this chunk for BF16 vision embedding splice.
    std::vector<VisSplice> vis_splices;
    if (tokens != nullptr && vis_embeds_count > 0 && vis_cursor < vis_embeds_count) {
      uint32_t i = 0;
      while (i < rows) {
        if (tokens[i] != kImageTokenId) {
          ++i;
          continue;
        }
        const uint32_t start = i;
        while (i < rows && tokens[i] == kImageTokenId) ++i;
        const uint32_t len = i - start;
        if (vis_cursor + len > vis_embeds_count) {
          err = "image placeholder count exceeds encoded vision embeddings";
          return false;
        }
        vis_splices.push_back(VisSplice{start, vis_cursor, len});
        vis_cursor += len;
      }
    }

    const uint32_t last_pos = p0 + rows - 1u;
    const uint32_t global_stride = attn_slots_for(true, cfg.sliding_window_size, last_pos + 1u);

    // CUDA Graph path for 1-token decode AND small speculative verify blocks (rows <= 8)!
    if (opts.use_graphs && (rows == 1u || (!use_nccl_active && rows <= kDspRows)) && vis_splices.empty()) {
      const uint64_t flags = (compute_last_logits ? 1ull : 0ull) |
                             (compute_all_logits ? 2ull : 0ull) |
                             (capture_taps ? 4ull : 0ull) |
                             (record_hist ? 8ull : 0ull);
      const uint64_t gkey = (static_cast<uint64_t>(global_stride) << 16u) |
                            (static_cast<uint64_t>(rows) << 4u) | flags;
      auto it = decode_graphs.find(gkey);
      if (it == decode_graphs.end()) {
        cudaStreamSynchronize(stream);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce0 = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
        if (ce0 != cudaSuccess) {
          err = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce0);
          return false;
        }
        const bool ok = launch_forward_kernels(rows, n_tiles, global_stride, compute_last_logits,
                                               compute_all_logits, capture_taps, record_hist,
                                               nullptr, err);
        const cudaError_t ce1 = cudaStreamEndCapture(stream, &graph);
        if (!ok || ce1 != cudaSuccess || !graph) {
          if (graph) cudaGraphDestroy(graph);
          if (err.empty()) err = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(ce1);
          return false;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t ce2 = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (ce2 != cudaSuccess || !exec) {
          err = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(ce2);
          return false;
        }
        it = decode_graphs.emplace(gkey, exec).first;
      }
      const cudaError_t lerr = cudaGraphLaunch(it->second, stream);
      if (lerr != cudaSuccess) {
        err = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(lerr);
        return false;
      }
      return true;
    }

    return launch_forward_kernels(rows, n_tiles, global_stride, compute_last_logits,
                                  compute_all_logits, capture_taps, record_hist,
                                  vis_splices.empty() ? nullptr : &vis_splices, err,
                                  /*n_streams=*/1u, /*use_batch_slots=*/false,
                                  /*max_kv_len=*/last_pos + 1u);
  }

  bool forward_chunk(const int32_t* tokens, uint32_t rows, uint32_t p0,
                     bool compute_last_logits, std::string& err,
                     bool compute_all_logits = false, bool capture_taps = false,
                     bool record_hist = false) {
    return forward_chunk_impl(tokens, 0ull, rows, p0, compute_last_logits, err,
                              compute_all_logits, capture_taps, record_hist);
  }

  bool forward_chunk_dev_ids(uint64_t dev_tokens_addr, uint32_t rows, uint32_t p0,
                             bool compute_last_logits, std::string& err,
                             bool compute_all_logits = false, bool capture_taps = false,
                             bool record_hist = false) {
    return forward_chunk_impl(nullptr, dev_tokens_addr, rows, p0, compute_last_logits, err,
                              compute_all_logits, capture_taps, record_hist);
  }

  // CUDA-Graphed speculative verify forward pass for batched slot 0 (rows in 2..kDspRows).
  bool forward_batch_slot0_verify(const int32_t* host_tokens, uint64_t dev_tokens_addr,
                                  uint32_t rows, uint32_t p0, bool capture_taps,
                                  std::string& err) {
    if (rows == 0 || rows > kDspRows || p0 + rows > slot_ctx) {
      err = "invalid slot-0 verify chunk range";
      return false;
    }
    const uint32_t group = q_heads_local / kv_heads_local;
    for (uint32_t i = 0; i < rows; ++i) {
      h_pinned->pos[i] = static_cast<int32_t>(p0 + i);
      h_pinned->seg_of[i] = 0;
    }
    SegPod& seg_g = h_pinned->segs[0];
    seg_g = SegPod{};
    seg_g.row0 = 0;
    seg_g.n = static_cast<int32_t>(rows);
    seg_g.p0 = static_cast<int32_t>(p0);
    seg_g.off = 0;

    SegPod& seg_sl = h_pinned->segs_sl[0];
    seg_sl = seg_g;
    seg_sl.off = 0;

    h_pinned->conv_segs[0] = make_int4(0, static_cast<int>(rows), 0, 0);
    const uint32_t n_tiles = build_tiles(&seg_g, 1u, group, h_pinned->tiles, 256u);

    if (dev_tokens_addr != 0) {
      cudaMemcpyAsync(ids_buf.ptr, reinterpret_cast<const void*>(dev_tokens_addr),
                      rows * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
    } else {
      std::memcpy(h_pinned->ids, host_tokens, rows * sizeof(int32_t));
      cudaMemcpyAsync(ids_buf.ptr, h_pinned->ids, rows * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream);
    }
    cudaMemcpyAsync(pos_buf.ptr, h_pinned->pos, rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(seg_of_buf.ptr, h_pinned->seg_of, rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(segs_buf.ptr, &seg_g, sizeof(SegPod), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(segs_sliding_buf.ptr, &seg_sl, sizeof(SegPod), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(conv_segs_buf.ptr, &h_pinned->conv_segs[0], sizeof(int4), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(tiles_buf.ptr, h_pinned->tiles, n_tiles * sizeof(TilePod), cudaMemcpyHostToDevice, stream);

    const uint32_t last_pos = p0 + rows - 1u;
    const uint32_t global_stride = attn_slots_for(true, cfg.sliding_window_size, last_pos + 1u);

    if (opts.use_graphs) {
      const uint64_t gkey = (1ull << 62) |
                            (static_cast<uint64_t>(global_stride) << 16u) |
                            (static_cast<uint64_t>(rows) << 4u) |
                            (capture_taps ? 4ull : 0ull);
      auto it = decode_graphs.find(gkey);
      if (it == decode_graphs.end()) {
        cudaStreamSynchronize(stream);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce0 = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
        if (ce0 != cudaSuccess) {
          err = std::string("slot0 verify cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce0);
          return false;
        }
        const bool ok = launch_forward_kernels(rows, n_tiles, global_stride,
                                               /*compute_last_logits=*/false,
                                               /*compute_all_logits=*/true,
                                               capture_taps, /*record_hist=*/true,
                                               nullptr, err, /*n_streams=*/1u,
                                               /*use_batch_slots=*/true);
        const cudaError_t ce1 = cudaStreamEndCapture(stream, &graph);
        if (!ok || ce1 != cudaSuccess || !graph) {
          if (graph) cudaGraphDestroy(graph);
          if (err.empty()) err = std::string("slot0 verify cudaStreamEndCapture failed: ") + cudaGetErrorString(ce1);
          return false;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t ce2 = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (ce2 != cudaSuccess || !exec) {
          err = std::string("slot0 verify cudaGraphInstantiate failed: ") + cudaGetErrorString(ce2);
          return false;
        }
        it = decode_graphs.emplace(gkey, exec).first;
      }
      const cudaError_t lerr = cudaGraphLaunch(it->second, stream);
      if (lerr != cudaSuccess) {
        err = std::string("slot0 verify cudaGraphLaunch failed: ") + cudaGetErrorString(lerr);
        return false;
      }
      return true;
    }

    return launch_forward_kernels(rows, n_tiles, global_stride,
                                  /*compute_last_logits=*/false, /*compute_all_logits=*/true,
                                  capture_taps, /*record_hist=*/true, nullptr, err,
                                  /*n_streams=*/1u, /*use_batch_slots=*/true,
                                  /*max_kv_len=*/last_pos + 1u);
  }

  int32_t sample_next_token(const Inkling2GenerateParams& params, std::mt19937_64& rng) {
    if (params.temperature <= 0.0f) {
      launch_top1(logits_buf.addr(), 1u, cfg.unpadded_vocab_size, cfg.unpadded_vocab_size, 0u,
                  top1_val_buf.addr(), top1_id_buf.addr(), stream);
      if (h_pinned) {
        cudaMemcpyAsync(&h_pinned->target_ids[0], top1_id_buf.ptr, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        return h_pinned->target_ids[0];
      }
      int32_t tok = 0;
      cudaMemcpyAsync(&tok, top1_id_buf.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);
      return tok;
    }
    std::vector<float> logits(cfg.unpadded_vocab_size);
    cudaMemcpyAsync(logits.data(), logits_buf.ptr, logits.size() * sizeof(float),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    const float inv_t = 1.0f / params.temperature;
    float mx = -1e30f;
    for (float v : logits) mx = std::max(mx, v);
    std::vector<std::pair<float, int32_t>> items;
    items.reserve(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
      const float p = std::exp((logits[i] - mx) * inv_t);
      sum += p;
      items.emplace_back(p, static_cast<int32_t>(i));
    }
    if (params.top_k > 0 && static_cast<size_t>(params.top_k) < items.size()) {
      std::nth_element(items.begin(), items.begin() + params.top_k, items.end(),
                       [](const auto& a, const auto& b) { return a.first > b.first; });
      items.resize(static_cast<size_t>(params.top_k));
    }
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    double keep_sum = 0.0;
    size_t keep = 0;
    const double cutoff = std::clamp<double>(params.top_p, 1e-4, 1.0) * sum;
    for (; keep < items.size(); ++keep) {
      keep_sum += items[keep].first;
      if (keep_sum >= cutoff && keep > 0) {
        ++keep;
        break;
      }
    }
    if (keep == 0) keep = 1;
    std::uniform_real_distribution<double> dist(0.0, keep_sum);
    double r = dist(rng);
    for (size_t i = 0; i < keep; ++i) {
      r -= items[i].first;
      if (r <= 0.0) return items[i].second;
    }
    return items[0].second;
  }

  bool bcast_cmd(MeshCmdType type, uint32_t rows, uint32_t p0, bool compute_logits,
                 const int32_t* tokens, std::string& err) {
    if (opts.world <= 1u) return true;
    MeshCmdHeader hdr{};
    hdr.type = static_cast<uint32_t>(type);
    hdr.rows = rows;
    hdr.p0 = p0;
    hdr.compute_logits = compute_logits ? 1u : 0u;
    if (!mesh_link.broadcast(&hdr, sizeof(hdr), err)) return false;
    if (type == MeshCmdType::ForwardChunk && rows > 0) {
      if (!mesh_link.broadcast(const_cast<int32_t*>(tokens), rows * sizeof(int32_t), err)) {
        return false;
      }
    }
    return true;
  }
};

Inkling2Engine::Inkling2Engine() : impl_(std::make_unique<Impl>()) {}
Inkling2Engine::~Inkling2Engine() { unload(); }

std::string Inkling2Engine::format_chat_prompt(const std::string& system_prompt,
                                               const std::string& user_prompt,
                                               double reasoning_effort) {
  std::ostringstream oss;
  if (!system_prompt.empty()) {
    oss << "<|message_system|><|content_text|>" << system_prompt << "<|end_message|>";
  }
  oss << "<|message_system|><|content_text|>Thinking effort level: ";
  if (reasoning_effort <= 0.0) {
    oss << "0";
  } else {
    oss << reasoning_effort;
  }
  oss << "<|end_message|>";
  oss << "<|message_user|><|content_text|>" << user_prompt << "<|end_message|>";
  return oss.str();
}

bool Inkling2Engine::load(const Inkling2EngineOptions& opts, std::string& err) {
  unload();
  impl_->opts = opts;
  if (impl_->opts.spec_mode.empty()) impl_->opts.spec_mode = "auto";
  if (impl_->opts.spec_mode != "auto" && impl_->opts.spec_mode != "dspark" &&
      impl_->opts.spec_mode != "copy" && impl_->opts.spec_mode != "none") {
    err = "invalid spec_mode: " + impl_->opts.spec_mode + " (expected auto|dspark|copy|none)";
    return false;
  }
  if (opts.world == 0 || opts.world > 8 || opts.rank >= opts.world) {
    err = "invalid rank/world (expected 1..8)";
    return false;
  }
  if (!load_inkling2_config(opts.model_dir, impl_->cfg, err)) return false;

  const auto& cfg = impl_->cfg;
  if (cfg.n_routed_experts % opts.world != 0) {
    err = "n_routed_experts not divisible by world";
    return false;
  }
  impl_->experts_local = cfg.n_routed_experts / opts.world;
  impl_->expert_start = opts.rank * impl_->experts_local;

  impl_->tp_attn = (opts.world > 1u) && (cfg.global_heads.q % opts.world == 0u) &&
                   (cfg.global_heads.kv % opts.world == 0u);
  if (impl_->tp_attn) {
    impl_->q_heads_local = cfg.global_heads.q / opts.world;
    impl_->kv_heads_local = cfg.global_heads.kv / opts.world;
    impl_->q_head_start = opts.rank * impl_->q_heads_local;
    impl_->kv_head_start = opts.rank * impl_->kv_heads_local;
  } else {
    impl_->q_heads_local = cfg.global_heads.q;
    impl_->kv_heads_local = cfg.global_heads.kv;
    impl_->q_head_start = 0;
    impl_->kv_head_start = 0;
  }

  if (opts.kv_quant == bf::kv::KvQuantMode::Fp8) {
    err = "Inkling-2 does not support FP8 KV cache (supported: bf16, q4)";
    return false;
  }
  impl_->q4_kv = (opts.kv_quant == bf::kv::KvQuantMode::Q4Hadamard);
  if (impl_->q4_kv) {
    if (cfg.global_heads.dim != kHeadDim || impl_->kv_heads_local == 0u ||
        (impl_->q_heads_local % impl_->kv_heads_local) != 0u) {
      err = "Inkling-2 Q4 Hadamard KV requires head_dim==128 and q_heads_local divisible by kv_heads_local";
      return false;
    }
  }

  if (opts.device_id >= 0) {
    const cudaError_t se = cudaSetDevice(opts.device_id);
    if (se != cudaSuccess) {
      err = std::string("cudaSetDevice(") + std::to_string(opts.device_id) +
            ") failed: " + cudaGetErrorString(se);
      return false;
    }
  }
  int dev = 0;
  cudaGetDevice(&dev);
  int sms = 1;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  impl_->resident_moe_blocks = query_modelopt_resident_blocks(sms);

  if (cudaStreamCreate(&impl_->stream) != cudaSuccess) {
    err = "cudaStreamCreate failed";
    return false;
  }
  if (cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS) {
    err = "cublasCreate failed";
    unload();
    return false;
  }
  cublasSetStream(impl_->cublas, impl_->stream);
  if (!impl_->cublas_ws.alloc(32ull << 20, err)) {
    unload();
    return false;
  }
  cublasSetWorkspace(impl_->cublas, impl_->cublas_ws.ptr, impl_->cublas_ws.bytes);

  // Open mesh TCP + NCCL (single-host PCIe P2P) or RoCEv2 RDMA ring so all ranks sync cleanly.
  bool want_nccl = opts.use_nccl;
  if (!want_nccl && !opts.rdma_devices.empty()) {
    for (const auto& d : opts.rdma_devices) {
      if (d == "nccl" || d == "local" || d == "p2p") want_nccl = true;
    }
  }
  impl_->use_nccl_active = false;
  if (opts.world > 1u) {
    if (!impl_->mesh_link.open(opts.tp_master, opts.tp_port, opts.rank, opts.world, err)) {
      unload();
      return false;
    }
    if (want_nccl) {
      if (!impl_->nccl.init(impl_->mesh_link, opts.rank, opts.world, err)) {
        unload();
        return false;
      }
      impl_->use_nccl_active = true;
    } else {
      bf::dsv41::RdmaSettings rcfg{};
      rcfg.devices = opts.rdma_devices.empty() ? std::vector<std::string>{"rocep1s0f1"} : opts.rdma_devices;
      if (!impl_->rdma_ring.init_and_connect_mesh(impl_->mesh_link, opts.rank, opts.world, rcfg, err)) {
        unload();
        return false;
      }
    }
  }

  SafetensorsStore st;
  if (!st.open(opts.model_dir, err)) {
    unload();
    return false;
  }
  if (!impl_->load_weights(st, err)) {
    unload();
    return false;
  }
  if (!impl_->alloc_runtime_buffers(err)) {
    unload();
    return false;
  }
  if (opts.use_vision && opts.rank == 0u) {
    if (!impl_->vision_enc.load(st, cfg, opts.vision_max_tokens, err)) {
      unload();
      return false;
    }
  }
  if (!impl_->try_load_dspark(err)) {
    unload();
    return false;
  }

  const cudaError_t sync_err = cudaDeviceSynchronize();
  if (sync_err != cudaSuccess) {
    err = std::string("cudaDeviceSynchronize after load failed: ") + cudaGetErrorString(sync_err);
    unload();
    return false;
  }
  // Free temporary BF16 unembed staging buffer once both Q8_ROW unembed and DSpark Q4 unembed are synced.
  impl_->tmp_unembed_bf16.free();

  if (opts.world > 1u) {
    if (!impl_->mesh_link.barrier(err)) {
      unload();
      return false;
    }
  }

  impl_->loaded = true;
  std::cerr << "blackfold-inkling2: loaded " << cfg.model_type
            << " (layers=" << cfg.num_hidden_layers << ", visits=" << impl_->plan.visits.size()
            << ", rank=" << opts.rank << "/" << opts.world
            << ", transport=" << (opts.world <= 1u ? "single" : (impl_->use_nccl_active ? "nccl" : "rdma"))
            << ", tp_attn=" << (impl_->tp_attn ? 1 : 0)
            << ", q8_attn=" << (opts.q8_attn ? 1 : 0)
            << ", q8_unembed=" << (impl_->unembed_sc != 0 ? 1 : 0)
            << ", kv_quant="
            << bf::kv::kv_quant_mode_name(impl_->q4_kv ? bf::kv::KvQuantMode::Q4Hadamard
                                                       : bf::kv::KvQuantMode::Bf16)
            << ", vision=" << (impl_->vision_enc.is_loaded() ? 1 : 0)
            << ", graphs=" << (opts.use_graphs ? 1 : 0)
            << ", dspark=" << (impl_->has_dspark ? 1 : 0)
            << ", spec=" << impl_->opts.spec_mode
            << ", adaptive_draft=" << (opts.adaptive_draft ? 1 : 0)
            << ", weights=" << (impl_->total_weight_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB"
            << ", cache=" << (impl_->cache_layout.total_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB"
            << ", max_ctx=" << opts.max_ctx << ")\n";
  return true;
}

void Inkling2Engine::unload() {
  if (!impl_) return;
  impl_->prefix_cache.clear();
  impl_->dual_sam.clear_all();
  impl_->clear_graphs();
  impl_->vision_enc.unload();
  impl_->vis_embeds_buf.free();
  impl_->vis_embeds_count = 0;
  impl_->vis_cursor = 0;
  impl_->attn_dequant_buf.free();
  impl_->nccl.shutdown();
  impl_->use_nccl_active = false;
  impl_->rdma_ring.shutdown();
  impl_->mesh_link.close();
  if (impl_->cublas) {
    cublasDestroy(impl_->cublas);
    impl_->cublas = nullptr;
  }
  impl_->cublas_ws.free();
  if (impl_->stream) {
    cudaStreamSynchronize(impl_->stream);
    cudaStreamDestroy(impl_->stream);
    impl_->stream = nullptr;
  }
  if (impl_->h_pinned) {
    cudaFreeHost(impl_->h_pinned);
    impl_->h_pinned = nullptr;
  }
  impl_->dsp_pos_dev.free();
  impl_->dsp_absorb_pos_dev.free();
  impl_->dsp_unembed_q4.free();
  impl_->dsp_unembed_sc.free();
  impl_->dsp_weight_arena.free();
  for (uint32_t i = 0; i < Impl::kDspLayers; ++i) {
    impl_->dsp_k[i].free();
    impl_->dsp_v[i].free();
  }
  impl_->taps_buf.free();
  impl_->conv_sites_buf.free();
  impl_->batch_conv_sites_buf.free();
  impl_->conv_backup_buf.free();
  impl_->conv_hist_buf.free();
  impl_->has_dspark = false;
  impl_->dspark_owner_slot = -1;
  impl_->dspark_synced_pos = 0u;
  impl_->tmp_unembed_bf16.free();
  impl_->unembed_q8_buf.free();
  impl_->unembed_sc_buf.free();
  impl_->unembed = 0;
  impl_->unembed_sc = 0;
  impl_->weight_arena.free();
  impl_->cache_buf.free();
  impl_->q4_kv = false;
  impl_->q4_slots.clear();
  impl_->sliding_batch_buf.free();
  impl_->conv_batch_buf.free();
  impl_->segs_sliding_buf.free();
  impl_->conv_segs_buf.free();
  impl_->active_batch_slots = 1u;
  impl_->slot_ctx = 0u;
  impl_->slot_positions.clear();
  impl_->slot_histories.clear();
  impl_->slot_prompt_lens.clear();
  impl_->slot_sam_cooldowns.clear();
  impl_->slot_cur_depths.clear();
  impl_->slot_ewma_accs.clear();
  impl_->batch_prefix_cache.clear();
  impl_->loaded = false;
}

const Inkling2Config& Inkling2Engine::config() const { return impl_->cfg; }
uint32_t Inkling2Engine::rank() const { return impl_->opts.rank; }
uint32_t Inkling2Engine::world() const { return impl_->opts.world; }
bool Inkling2Engine::is_loaded() const { return impl_->loaded; }
bool Inkling2Engine::has_vision() const { return impl_ && impl_->vision_enc.is_loaded(); }

bool Inkling2Engine::encode_image(const uint8_t* data, size_t len, EncodedInkling2Image& out,
                                  std::string& err) {
  if (!impl_ || !impl_->loaded) {
    err = "engine not loaded";
    return false;
  }
  return impl_->vision_enc.encode_image_bytes(data, len, out, err);
}

bool Inkling2Engine::generate(const std::vector<int32_t>& prompt_ids,
                              const Inkling2GenerateParams& params,
                              std::vector<int32_t>& out_tokens,
                              Inkling2GenerateStats& stats,
                              const TokenCallback& on_token,
                              std::string& err,
                              const TickCallback& on_tick) {
  static const std::vector<uint16_t> kEmptyVis;
  return generate_multimodal(prompt_ids, kEmptyVis, params, out_tokens, stats, on_token, err,
                             on_tick);
}

bool Inkling2Engine::generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                         const std::vector<uint16_t>& vis_embeds_bf16,
                                         const Inkling2GenerateParams& params,
                                         std::vector<int32_t>& out_tokens,
                                         Inkling2GenerateStats& stats,
                                         const TokenCallback& on_token,
                                         std::string& err,
                                         const TickCallback& on_tick) {
  out_tokens.clear();
  stats = Inkling2GenerateStats{};
  if (!impl_->loaded) {
    err = "engine not loaded";
    return false;
  }
  if (impl_->opts.rank != 0u) {
    err = "generate() must be called on rank 0";
    return false;
  }
  if (prompt_ids.empty()) {
    err = "empty prompt";
    return false;
  }
  if (prompt_ids.size() >= impl_->opts.max_ctx) {
    err = "prompt exceeds max_ctx";
    return false;
  }
  // Invalidate batched prefix cache & slot-0 DSpark ownership since exclusive single-stream path writes into global ring.
  impl_->batch_prefix_cache.clear();
  impl_->dspark_owner_slot = -1;
  impl_->dspark_synced_pos = 0u;

  const uint32_t h = impl_->cfg.hidden_size;
  uint32_t n_vis_toks = 0;
  if (!vis_embeds_bf16.empty()) {
    if (vis_embeds_bf16.size() % h != 0) {
      err = "vis_embeds_bf16 size is not a multiple of hidden_size";
      return false;
    }
    n_vis_toks = static_cast<uint32_t>(vis_embeds_bf16.size() / h);
    uint32_t placeholders = 0;
    for (int32_t id : prompt_ids) {
      if (id == kImageTokenId) ++placeholders;
    }
    if (placeholders != n_vis_toks) {
      err = "image placeholder count (" + std::to_string(placeholders) +
            ") != encoded vision tokens (" + std::to_string(n_vis_toks) + ")";
      return false;
    }
  }

  const auto t_start = std::chrono::steady_clock::now();
  const bool use_dspark_spec = impl_->spec_allow_dspark() && params.temperature <= 0.0f &&
                               params.max_tokens > 1;
  const bool use_sam_spec = impl_->spec_allow_dual_sam() && params.temperature <= 0.0f &&
                            params.max_tokens > 1;
  const bool use_any_spec = use_dspark_spec || use_sam_spec;

  const uint64_t vis_digest =
      vis_embeds_bf16.empty()
          ? 0ull
          : ((bf::fnv1a_bytes(vis_embeds_bf16.data(), vis_embeds_bf16.size() * sizeof(uint16_t)) ^
              (static_cast<uint64_t>(n_vis_toks) << 32u)) |
             1ull);

  const uint32_t n_prompt = static_cast<uint32_t>(prompt_ids.size());
  uint32_t pos = 0;
  if (impl_->opts.prefix_cache) {
    const bf::KvPrefixMatch m = impl_->prefix_cache.match(
        prompt_ids.data(), prompt_ids.size(), /*align=*/1,
        /*require_drafter=*/use_dspark_spec, vis_digest);
    if (m.kind == bf::KvPrefixMatch::Kind::LiveInPlace) {
      pos = static_cast<uint32_t>(m.resume_pos);
      impl_->prefix_cache.prepare_write_from(pos, vis_digest);
    } else if (m.kind == bf::KvPrefixMatch::Kind::Checkpoint) {
      if (!impl_->bcast_cmd(MeshCmdType::RestorePrefixCheckpoint, m.checkpoint_slot,
                            static_cast<uint32_t>(m.resume_pos), false, nullptr, err)) {
        impl_->prefix_cache.clear();
        return false;
      }
      if (!impl_->restore_prefix_checkpoint(m.checkpoint_slot, use_dspark_spec, err)) {
        impl_->prefix_cache.clear();
        return false;
      }
      pos = static_cast<uint32_t>(m.resume_pos);
      impl_->prefix_cache.prepare_write_from(pos, vis_digest);
    } else {
      if (!impl_->bcast_cmd(MeshCmdType::Reset, 0, 0, false, nullptr, err)) return false;
      impl_->reset_state();
      impl_->prefix_cache.prepare_write_from(0, vis_digest);
    }
  } else {
    if (!impl_->bcast_cmd(MeshCmdType::Reset, 0, 0, false, nullptr, err)) return false;
    impl_->reset_state();
    impl_->prefix_cache.clear();
  }
  stats.prefix_cache_hit_tokens = pos;

  if (n_vis_toks > 0) {
    uint32_t skipped_vis = 0;
    for (uint32_t i = 0; i < pos; ++i) {
      if (prompt_ids[i] == kImageTokenId) ++skipped_vis;
    }
    if (impl_->opts.world > 1u) {
      MeshCmdHeader hdr{};
      hdr.type = static_cast<uint32_t>(MeshCmdType::SetVisionEmbeds);
      hdr.rows = n_vis_toks;
      hdr.p0 = skipped_vis;
      if (!impl_->mesh_link.broadcast(&hdr, sizeof(hdr), err)) return false;
      if (!impl_->mesh_link.broadcast(const_cast<uint16_t*>(vis_embeds_bf16.data()),
                                      vis_embeds_bf16.size() * sizeof(uint16_t), err)) {
        return false;
      }
    }
    if (!impl_->set_vision_embeds(vis_embeds_bf16.data(), n_vis_toks, err)) return false;
    impl_->vis_cursor = skipped_vis;
  } else {
    impl_->vis_embeds_count = 0;
    impl_->vis_cursor = 0;
  }

  const uint32_t start_pos = pos;
  const uint32_t split_pos =
      impl_->opts.prefix_cache
          ? static_cast<uint32_t>(
                bf::KvPrefixTracker<Impl::PrefixPayload>::pre_tail_pos(n_prompt, 1, 16))
          : 0u;

  while (pos < n_prompt) {
    uint32_t limit = n_prompt;
    if (split_pos > pos && split_pos < n_prompt) limit = split_pos;
    const uint32_t chunk = std::min(impl_->opts.max_prompt_rows, limit - pos);
    const bool last_chunk = (pos + chunk == n_prompt);
    const bool hit_split = (split_pos > start_pos && pos + chunk == split_pos);
    if (!impl_->bcast_cmd(MeshCmdType::ForwardChunk, chunk, pos, last_chunk,
                          prompt_ids.data() + pos, err)) {
      impl_->prefix_cache.clear();
      return false;
    }
    if (!impl_->forward_chunk(prompt_ids.data() + pos, chunk, pos, last_chunk, err,
                              false, use_dspark_spec, false)) {
      impl_->prefix_cache.clear();
      return false;
    }
    if (use_dspark_spec) {
      impl_->dspark_absorb(impl_->taps_buf.addr(), pos, chunk, /*use_graph=*/false);
    }
    pos += chunk;
    if (hit_split && impl_->opts.prefix_cache) {
      const uint32_t slot = impl_->prefix_cache.choose_checkpoint_slot(pos);
      if (!impl_->bcast_cmd(MeshCmdType::SavePrefixCheckpoint, slot, pos, false, nullptr, err) ||
          !impl_->save_prefix_checkpoint(slot, pos, use_dspark_spec, vis_digest, err)) {
        impl_->prefix_cache.clear();
        return false;
      }
    }
    if (on_tick && !last_chunk && !on_tick()) {
      impl_->prefix_cache.clear();
      stats.prompt_tokens = n_prompt;
      stats.prefill_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
              .count();
      return true;
    }
  }

  std::mt19937_64 rng(params.seed);
  int32_t next_tok = impl_->sample_next_token(params, rng);
  const auto t_prefill_end = std::chrono::steady_clock::now();

  if (impl_->opts.prefix_cache && n_prompt >= 16u) {
    const uint32_t slot = impl_->prefix_cache.choose_checkpoint_slot(n_prompt);
    if (!impl_->bcast_cmd(MeshCmdType::SavePrefixCheckpoint, slot, n_prompt, false, nullptr, err) ||
        !impl_->save_prefix_checkpoint(slot, n_prompt, use_dspark_spec, vis_digest, err)) {
      impl_->prefix_cache.clear();
      return false;
    }
  }

  stats.prompt_tokens = n_prompt;
  stats.prefill_ms =
      std::chrono::duration<double, std::milli>(t_prefill_end - t_start).count();

  auto is_stop = [&](int32_t tok) {
    if (static_cast<uint32_t>(tok) == impl_->cfg.eos_token_id) return true;
    for (int32_t s : params.stop_token_ids) {
      if (tok == s) return true;
    }
    return false;
  };

  auto emit_tok = [&](int32_t tok) -> bool {
    out_tokens.push_back(tok);
    stats.generated_tokens = out_tokens.size();
    if (is_stop(tok)) {
      stats.hit_eos = true;
      return false;
    }
    if (on_token && !on_token(tok)) return false;
    return static_cast<int>(out_tokens.size()) < params.max_tokens;
  };

  std::vector<int32_t> live_seq = prompt_ids;
  bool live_dsp_valid = use_dspark_spec;

  if (!emit_tok(next_tok)) {
    // Stopped on first token (EOS or max_tokens==1 or cancelled).
  } else if (use_any_spec) {
    std::vector<int32_t> sam_hist;
    if (use_sam_spec) {
      impl_->dual_sam.index_prompt(0, prompt_ids.data(), static_cast<int32_t>(n_prompt));
      sam_hist.reserve(prompt_ids.size() + static_cast<size_t>(params.max_tokens));
      sam_hist.assign(prompt_ids.begin(), prompt_ids.end());
      sam_hist.push_back(next_tok);
    }
    uint32_t cur_depth = std::clamp<uint32_t>(impl_->opts.draft_depth, 1u, Impl::kDspRows - 1u);
    double ewma_acc = static_cast<double>(cur_depth) * 0.5;
    int sam_cooldown = 0;

    while (static_cast<int>(out_tokens.size()) < params.max_tokens && pos < impl_->opts.max_ctx) {
      const uint32_t rem_ctx = impl_->opts.max_ctx - pos;
      const uint32_t rem_tok = static_cast<uint32_t>(params.max_tokens - static_cast<int>(out_tokens.size()));
      if (rem_ctx <= 2u || rem_tok <= 1u) {
        if (!impl_->forward_chunk(&next_tok, 1u, pos, true, err)) {
          impl_->prefix_cache.clear();
          return false;
        }
        live_seq.push_back(next_tok);
        live_dsp_valid = false;
        ++pos;
        next_tok = impl_->sample_next_token(params, rng);
        if (use_sam_spec) sam_hist.push_back(next_tok);
        if (!emit_tok(next_tok)) break;
        continue;
      }

      // 1. Prompt-bounded Dual-SAM v2 suffix continuation drafter (0.04 us vs ~5 ms DSpark).
      bool ran_sam = false;
      if (sam_cooldown > 0) {
        --sam_cooldown;
      } else if (use_sam_spec && sam_hist.size() >= 4u) {
        const uint32_t req_k =
            std::min<uint32_t>(Impl::kDspRows - 1u, std::min<uint32_t>(rem_ctx - 1u, rem_tok - 1u));
        if (req_k >= 2u) {
          int32_t sam_draft[Impl::kDspRows]{};
          const int32_t raw_k = impl_->dual_sam.query_from_tail(
              0, sam_hist.data(), static_cast<int32_t>(sam_hist.size()),
              /*min_match=*/8, /*max_match=*/64, static_cast<int32_t>(req_k),
              static_cast<int32_t>(n_prompt), sam_draft);
          int32_t sam_k = 0;
          while (sam_k < raw_k && !is_stop(sam_draft[sam_k])) {
            ++sam_k;
          }
          if (sam_k >= 2) {
            ran_sam = true;
            int32_t walk[Impl::kDspRows]{};
            walk[0] = next_tok;
            for (int32_t i = 0; i < sam_k; ++i) walk[i + 1] = sam_draft[i];
            const uint32_t verify_rows = static_cast<uint32_t>(sam_k) + 1u;

            launch_conv_backup(impl_->conv_sites_buf.addr(), impl_->conv_backup_buf.addr(),
                               impl_->conv_n_sites, impl_->conv_max_c, impl_->stream);
            if (!impl_->forward_chunk(walk, verify_rows, pos, false, err,
                                      /*compute_all_logits=*/true,
                                      /*capture_taps=*/use_dspark_spec,
                                      /*record_hist=*/true)) {
              impl_->prefix_cache.clear();
              return false;
            }
            launch_top1(impl_->logits_buf.addr(), verify_rows, impl_->cfg.unpadded_vocab_size,
                        impl_->cfg.unpadded_vocab_size, 0u,
                        impl_->top1_val_buf.addr(), impl_->top1_id_buf.addr(), impl_->stream);
            cudaMemcpyAsync(impl_->h_pinned->target_ids, impl_->top1_id_buf.ptr,
                            verify_rows * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream);
            cudaStreamSynchronize(impl_->stream);

            uint32_t matched = 0;
            while (matched < static_cast<uint32_t>(sam_k) &&
                   impl_->h_pinned->target_ids[matched] == walk[matched + 1u]) {
              ++matched;
            }
            const uint32_t keep_rows = matched + 1u;
            const int32_t bonus_tok = impl_->h_pinned->target_ids[matched];
            stats.dual_sam_rounds += 1;
            stats.dual_sam_accepted += matched;
            stats.draft_rounds += 1;
            stats.draft_accepted += matched;

            if (keep_rows < verify_rows) {
              launch_conv_rewind(impl_->conv_sites_buf.addr(), impl_->conv_backup_buf.addr(),
                                 impl_->conv_hist_buf.addr(), impl_->conv_n_sites, impl_->conv_max_c,
                                 0, 0, static_cast<int32_t>(keep_rows), impl_->stream);
            }
            if (use_dspark_spec) {
              impl_->dspark_absorb(impl_->taps_buf.addr(), pos, keep_rows, /*use_graph=*/true);
            }
            for (uint32_t i = 0; i < keep_rows; ++i) live_seq.push_back(walk[i]);
            pos += keep_rows;
            if (keep_rows < 2u) {
              sam_cooldown = 4;
            }

            bool keep_going = true;
            for (uint32_t i = 0; i < matched; ++i) {
              sam_hist.push_back(walk[i + 1u]);
              if (!emit_tok(walk[i + 1u])) {
                keep_going = false;
                break;
              }
            }
            if (!keep_going) break;
            next_tok = bonus_tok;
            sam_hist.push_back(next_tok);
            if (!emit_tok(next_tok)) break;
            continue;
          }
        }
      }

      // 2. DSpark CUDA-Graphed draft + verify with zero mid-round sync and zero walk roundtrip.
      if (!ran_sam && use_dspark_spec) {
        const uint32_t k =
            std::min<uint32_t>(cur_depth, std::min<uint32_t>(rem_ctx - 1u, rem_tok - 1u));
        if (!impl_->dspark_draft_async(next_tok, k, err)) {
          impl_->prefix_cache.clear();
          return false;
        }

        const uint32_t verify_rows = k + 1u;
        launch_conv_backup(impl_->conv_sites_buf.addr(), impl_->conv_backup_buf.addr(),
                           impl_->conv_n_sites, impl_->conv_max_c, impl_->stream);
        if (!impl_->forward_chunk_dev_ids(impl_->dsp_walk.addr(), verify_rows, pos, false, err,
                                          /*compute_all_logits=*/true, /*capture_taps=*/true,
                                          /*record_hist=*/true)) {
          impl_->prefix_cache.clear();
          return false;
        }
        launch_top1(impl_->logits_buf.addr(), verify_rows, impl_->cfg.unpadded_vocab_size,
                    impl_->cfg.unpadded_vocab_size, 0u,
                    impl_->top1_val_buf.addr(), impl_->top1_id_buf.addr(), impl_->stream);
        cudaMemcpyAsync(impl_->h_pinned->walk, impl_->dsp_walk.ptr,
                        verify_rows * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream);
        cudaMemcpyAsync(impl_->h_pinned->target_ids, impl_->top1_id_buf.ptr,
                        verify_rows * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream);
        cudaStreamSynchronize(impl_->stream);

        const int32_t* walk = impl_->h_pinned->walk;
        const int32_t* target_ids = impl_->h_pinned->target_ids;
        uint32_t matched = 0;
        while (matched < k && target_ids[matched] == walk[matched + 1u]) {
          ++matched;
        }
        const uint32_t keep_rows = matched + 1u;
        const int32_t bonus_tok = target_ids[matched];
        stats.draft_rounds += 1;
        stats.draft_accepted += matched;
        impl_->update_adaptive_depth(cur_depth, ewma_acc, k, matched);

        if (keep_rows < verify_rows) {
          launch_conv_rewind(impl_->conv_sites_buf.addr(), impl_->conv_backup_buf.addr(),
                             impl_->conv_hist_buf.addr(), impl_->conv_n_sites, impl_->conv_max_c,
                             0, 0, static_cast<int32_t>(keep_rows), impl_->stream);
        }
        impl_->dspark_absorb(impl_->taps_buf.addr(), pos, keep_rows, /*use_graph=*/true);
        for (uint32_t i = 0; i < keep_rows; ++i) live_seq.push_back(walk[i]);
        pos += keep_rows;

        bool keep_going = true;
        for (uint32_t i = 0; i < matched; ++i) {
          if (use_sam_spec) sam_hist.push_back(walk[i + 1u]);
          if (!emit_tok(walk[i + 1u])) {
            keep_going = false;
            break;
          }
        }
        if (!keep_going) break;
        next_tok = bonus_tok;
        if (use_sam_spec) sam_hist.push_back(next_tok);
        if (!emit_tok(next_tok)) break;
        continue;
      }

      // 3. Serial fallback when spec_mode=="copy" (or no DSpark) and Dual-SAM had no match.
      if (!impl_->forward_chunk(&next_tok, 1u, pos, true, err)) {
        impl_->prefix_cache.clear();
        return false;
      }
      live_seq.push_back(next_tok);
      live_dsp_valid = false;
      ++pos;
      next_tok = impl_->sample_next_token(params, rng);
      if (use_sam_spec) sam_hist.push_back(next_tok);
      if (!emit_tok(next_tok)) break;
    }
  } else {
    live_dsp_valid = false;
    while (static_cast<int>(out_tokens.size()) < params.max_tokens && pos < impl_->opts.max_ctx) {
      if (!impl_->bcast_cmd(MeshCmdType::ForwardChunk, 1u, pos, true, &next_tok, err)) {
        impl_->prefix_cache.clear();
        return false;
      }
      if (!impl_->forward_chunk(&next_tok, 1u, pos, true, err)) {
        impl_->prefix_cache.clear();
        return false;
      }
      live_seq.push_back(next_tok);
      ++pos;
      next_tok = impl_->sample_next_token(params, rng);
      if (!emit_tok(next_tok)) break;
    }
  }

  if (impl_->opts.prefix_cache) {
    if (live_seq.size() == static_cast<size_t>(pos)) {
      impl_->prefix_cache.set_live(live_seq.data(), live_seq.size(), live_dsp_valid, vis_digest);
    } else {
      impl_->prefix_cache.invalidate_live_only();
    }
  }

  if (use_any_spec) {
    const cudaError_t se = cudaStreamSynchronize(impl_->stream);
    if (se != cudaSuccess) {
      err = std::string("CUDA stream sync error at end of speculative generate: ") +
            cudaGetErrorString(se);
      return false;
    }
  }

  const auto t_end = std::chrono::steady_clock::now();
  stats.decode_ms =
      std::chrono::duration<double, std::milli>(t_end - t_prefill_end).count();
  stats.total_ms =
      std::chrono::duration<double, std::milli>(t_end - t_start).count();

  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    err = std::string("CUDA error during generate: ") + cudaGetErrorString(e);
    return false;
  }
  return true;
}

bool Inkling2Engine::run_follower_loop(std::string& err) {
  if (!impl_->loaded || impl_->opts.world <= 1u || impl_->opts.rank == 0u) {
    err = "run_follower_loop requires loaded follower rank > 0";
    return false;
  }
  std::vector<int32_t> tok_buf(impl_->opts.max_prompt_rows);
  while (true) {
    MeshCmdHeader hdr{};
    if (!impl_->mesh_link.broadcast(&hdr, sizeof(hdr), err)) return false;
    const auto cmd = static_cast<MeshCmdType>(hdr.type);
    if (cmd == MeshCmdType::Shutdown) return true;
    if (cmd == MeshCmdType::Reset) {
      impl_->reset_state();
      impl_->prefix_cache.prepare_write_from(0, 0);
      continue;
    }
    if (cmd == MeshCmdType::SavePrefixCheckpoint) {
      if (!impl_->save_prefix_checkpoint(hdr.rows, hdr.p0, false, 0, err)) return false;
      continue;
    }
    if (cmd == MeshCmdType::RestorePrefixCheckpoint) {
      if (!impl_->restore_prefix_checkpoint(hdr.rows, false, err)) return false;
      impl_->prefix_cache.prepare_write_from(hdr.p0, 0);
      continue;
    }
    if (cmd == MeshCmdType::SetVisionEmbeds) {
      std::vector<uint16_t> vis_host(static_cast<size_t>(hdr.rows) * impl_->cfg.hidden_size);
      if (!vis_host.empty() &&
          !impl_->mesh_link.broadcast(vis_host.data(), vis_host.size() * sizeof(uint16_t), err)) {
        return false;
      }
      if (!impl_->set_vision_embeds(vis_host.data(), hdr.rows, err)) return false;
      impl_->vis_cursor = hdr.p0;
      continue;
    }
    if (cmd == MeshCmdType::ForwardChunk) {
      if (hdr.rows > tok_buf.size()) tok_buf.resize(hdr.rows);
      if (hdr.rows > 0 &&
          !impl_->mesh_link.broadcast(tok_buf.data(), hdr.rows * sizeof(int32_t), err)) {
        return false;
      }
      // Followers skip final unembed/logits (rank 0 computes logits from replicated norm/unembed).
      if (!impl_->forward_chunk(tok_buf.data(), hdr.rows, hdr.p0, false, err)) return false;
      continue;
    }
    err = "unknown mesh command: " + std::to_string(hdr.type);
    return false;
  }
}

void Inkling2Engine::send_shutdown() {
  if (impl_->loaded && impl_->opts.world > 1u && impl_->opts.rank == 0u) {
    std::string ignored;
    impl_->bcast_cmd(MeshCmdType::Shutdown, 0, 0, false, nullptr, ignored);
  }
}

bool Inkling2Engine::dump_prompt_hiddens(const std::vector<int32_t>& prompt_ids,
                                         std::vector<float>& out_pre_mlp,
                                         std::vector<float>& out_post_layer,
                                         std::vector<float>& out_final,
                                         std::string& err) {
  if (!impl_->loaded || impl_->opts.rank != 0u) {
    err = "dump_prompt_hiddens requires loaded rank 0";
    return false;
  }
  if (prompt_ids.empty() || prompt_ids.size() > impl_->opts.max_ctx) {
    err = "invalid prompt_ids length for dump_prompt_hiddens";
    return false;
  }
  if (!impl_->bcast_cmd(MeshCmdType::Reset, 0, 0, false, nullptr, err)) return false;
  impl_->reset_state();
  impl_->prefix_cache.clear();
  impl_->batch_prefix_cache.clear();
  impl_->dspark_owner_slot = -1;
  impl_->dspark_synced_pos = 0u;
  impl_->vis_embeds_count = 0;
  impl_->vis_cursor = 0;

  const uint32_t L = impl_->cfg.num_hidden_layers;
  const uint32_t h = impl_->cfg.hidden_size;
  std::vector<uint16_t> pre_bf16(static_cast<size_t>(L) * h, 0);
  std::vector<uint16_t> post_bf16(static_cast<size_t>(L) * h, 0);
  std::vector<uint16_t> fin_bf16(h, 0);

  const uint32_t n_prompt = static_cast<uint32_t>(prompt_ids.size());
  uint32_t pos = 0;
  while (pos < n_prompt) {
    const uint32_t chunk = std::min<uint32_t>(impl_->opts.max_prompt_rows, n_prompt - pos);
    const bool is_last = (pos + chunk == n_prompt);
    if (!impl_->bcast_cmd(MeshCmdType::ForwardChunk, chunk, pos, false,
                          prompt_ids.data() + pos, err)) {
      return false;
    }
    if (is_last) {
      impl_->capture_pre_mlp_bf16 = pre_bf16.data();
      impl_->capture_post_layer_bf16 = post_bf16.data();
      impl_->capture_final_bf16 = fin_bf16.data();
    }
    const bool ok = impl_->forward_chunk(prompt_ids.data() + pos, chunk, pos, false, err);
    impl_->capture_pre_mlp_bf16 = nullptr;
    impl_->capture_post_layer_bf16 = nullptr;
    impl_->capture_final_bf16 = nullptr;
    if (!ok) return false;
    pos += chunk;
  }
  cudaError_t ce = cudaStreamSynchronize(impl_->stream);
  if (ce != cudaSuccess) {
    err = std::string("cudaStreamSynchronize failed in dump_prompt_hiddens: ") +
          cudaGetErrorString(ce);
    return false;
  }

  auto bf16_to_f32 = [](uint16_t b) -> float {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
  };
  out_pre_mlp.resize(pre_bf16.size());
  out_post_layer.resize(post_bf16.size());
  out_final.resize(fin_bf16.size());
  for (size_t i = 0; i < pre_bf16.size(); ++i) out_pre_mlp[i] = bf16_to_f32(pre_bf16[i]);
  for (size_t i = 0; i < post_bf16.size(); ++i) out_post_layer[i] = bf16_to_f32(post_bf16[i]);
  for (size_t i = 0; i < fin_bf16.size(); ++i) out_final[i] = bf16_to_f32(fin_bf16[i]);
  return true;
}

bool Inkling2Engine::eval_teacher_forced_logits(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& target_ids,
    const std::vector<std::vector<int32_t>>& query_ids,
    std::vector<float>& out_target_logp,
    std::vector<float>& out_entropy,
    std::vector<std::vector<int32_t>>& out_top_ids,
    std::vector<std::vector<float>>& out_top_logp,
    std::vector<std::vector<float>>& out_query_logp,
    int top_k,
    std::string& err) {
  if (!impl_->loaded || impl_->opts.rank != 0u) {
    err = "eval_teacher_forced_logits requires loaded rank 0";
    return false;
  }
  if (prompt_ids.empty() || target_ids.empty() ||
      prompt_ids.size() + target_ids.size() > impl_->opts.max_ctx) {
    err = "invalid prompt/target length for eval_teacher_forced_logits";
    return false;
  }
  if (!impl_->bcast_cmd(MeshCmdType::Reset, 0, 0, false, nullptr, err)) return false;
  impl_->reset_state();
  impl_->prefix_cache.clear();
  impl_->batch_prefix_cache.clear();
  impl_->dspark_owner_slot = -1;
  impl_->dspark_synced_pos = 0u;
  impl_->vis_embeds_count = 0;
  impl_->vis_cursor = 0;

  const uint32_t V = impl_->cfg.unpadded_vocab_size;
  const size_t M = target_ids.size();
  out_target_logp.assign(M, 0.0f);
  out_entropy.assign(M, 0.0f);
  out_top_ids.assign(M, {});
  out_top_logp.assign(M, {});
  out_query_logp.assign(M, {});

  const bool has_queries = (query_ids.size() == M);
  std::vector<float> host_logits(static_cast<size_t>(16u) * V);
  std::vector<int32_t> idx_buf(V);
  for (uint32_t i = 0; i < V; ++i) idx_buf[i] = static_cast<int32_t>(i);

  auto process_row = [&](size_t t, const float* row_logits) {
    double max_l = -1e300;
    for (uint32_t v = 0; v < V; ++v) {
      if (row_logits[v] > max_l) max_l = row_logits[v];
    }
    double sum_exp = 0.0;
    for (uint32_t v = 0; v < V; ++v) {
      sum_exp += std::exp(static_cast<double>(row_logits[v]) - max_l);
    }
    const double lse = max_l + std::log(sum_exp);
    double ent = 0.0;
    for (uint32_t v = 0; v < V; ++v) {
      const double lp = static_cast<double>(row_logits[v]) - lse;
      const double p = std::exp(lp);
      if (p > 0.0) ent -= p * lp;
    }
    const int32_t tid = target_ids[t];
    out_target_logp[t] = (tid >= 0 && static_cast<uint32_t>(tid) < V)
                             ? static_cast<float>(static_cast<double>(row_logits[tid]) - lse)
                             : -100.0f;
    out_entropy[t] = static_cast<float>(ent);

    if (top_k > 0) {
      const uint32_t K = std::min<uint32_t>(static_cast<uint32_t>(top_k), V);
      std::partial_sort(idx_buf.begin(), idx_buf.begin() + K, idx_buf.end(),
                        [&](int32_t a, int32_t b) { return row_logits[a] > row_logits[b]; });
      out_top_ids[t].resize(K);
      out_top_logp[t].resize(K);
      for (uint32_t k = 0; k < K; ++k) {
        const int32_t id = idx_buf[k];
        out_top_ids[t][k] = id;
        out_top_logp[t][k] = static_cast<float>(static_cast<double>(row_logits[id]) - lse);
      }
    }
    if (has_queries) {
      out_query_logp[t].resize(query_ids[t].size());
      for (size_t j = 0; j < query_ids[t].size(); ++j) {
        const int32_t qid = query_ids[t][j];
        out_query_logp[t][j] = (qid >= 0 && static_cast<uint32_t>(qid) < V)
                                   ? static_cast<float>(static_cast<double>(row_logits[qid]) - lse)
                                   : -100.0f;
      }
    }
  };

  // 1. Prefill prompt -> last row predicts target_ids[0].
  const uint32_t n_prompt = static_cast<uint32_t>(prompt_ids.size());
  uint32_t pos = 0;
  while (pos < n_prompt) {
    const uint32_t chunk = std::min<uint32_t>(impl_->opts.max_prompt_rows, n_prompt - pos);
    const bool is_last = (pos + chunk == n_prompt);
    if (!impl_->bcast_cmd(MeshCmdType::ForwardChunk, chunk, pos, false,
                          prompt_ids.data() + pos, err)) {
      return false;
    }
    if (!impl_->forward_chunk(prompt_ids.data() + pos, chunk, pos, is_last, err)) return false;
    pos += chunk;
  }
  cudaMemcpyAsync(host_logits.data(), impl_->logits_buf.ptr,
                  static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream);
  cudaError_t ce = cudaStreamSynchronize(impl_->stream);
  if (ce != cudaSuccess) {
    err = std::string("CUDA sync failed in eval_teacher_forced_logits (prompt): ") +
          cudaGetErrorString(ce);
    return false;
  }
  process_row(0, host_logits.data());

  // 2. Feed target_ids[0..M-2] in chunks of <= 16 (logits_buf capacity is 16 rows).
  size_t done = 0;
  while (done + 1 < M) {
    const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(16u, (M - 1) - done));
    if (!impl_->bcast_cmd(MeshCmdType::ForwardChunk, chunk, pos, false,
                          target_ids.data() + done, err)) {
      return false;
    }
    if (!impl_->forward_chunk(target_ids.data() + done, chunk, pos, false, err,
                              /*compute_all_logits=*/true)) {
      return false;
    }
    cudaMemcpyAsync(host_logits.data(), impl_->logits_buf.ptr,
                    static_cast<size_t>(chunk) * V * sizeof(float),
                    cudaMemcpyDeviceToHost, impl_->stream);
    ce = cudaStreamSynchronize(impl_->stream);
    if (ce != cudaSuccess) {
      err = std::string("CUDA sync failed in eval_teacher_forced_logits (target): ") +
            cudaGetErrorString(ce);
      return false;
    }
    for (uint32_t r = 0; r < chunk; ++r) {
      process_row(done + 1 + r, host_logits.data() + static_cast<size_t>(r) * V);
    }
    done += chunk;
    pos += chunk;
  }
  return true;
}

int Inkling2Engine::max_batch_slots() const noexcept {
  return (impl_ && impl_->loaded) ? static_cast<int>(impl_->active_batch_slots) : 0;
}

uint32_t Inkling2Engine::slot_max_ctx() const noexcept {
  return (impl_ && impl_->loaded) ? impl_->slot_ctx : 0u;
}

bool Inkling2Engine::begin_prefill_slot(int slot_id, const std::vector<int32_t>& prompt_ids,
                                        int& start_offset, std::string& err) {
  start_offset = 0;
  if (!impl_ || !impl_->loaded || impl_->active_batch_slots <= 1u) {
    err = "inkling2 batched slots not enabled";
    return false;
  }
  if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= impl_->active_batch_slots) {
    err = "invalid inkling2 slot_id";
    return false;
  }
  if (prompt_ids.empty() || prompt_ids.size() >= impl_->slot_ctx) {
    err = "prompt length exceeds inkling2 batched slot_max_ctx";
    return false;
  }

  // Invalidate single-stream prefix tracker since global ring slices are shared with slot 0.
  impl_->prefix_cache.clear();

  const uint32_t s = static_cast<uint32_t>(slot_id);
  const size_t n_prompt = prompt_ids.size();

  // Prepare per-slot speculative state (Dual-SAM prompt index + adaptive DSpark depth).
  impl_->slot_histories[s].assign(prompt_ids.begin(), prompt_ids.end());
  impl_->slot_prompt_lens[s] = static_cast<int32_t>(n_prompt);
  impl_->slot_sam_cooldowns[s] = 0;
  const uint32_t init_depth = std::clamp<uint32_t>(impl_->opts.draft_depth, 1u, Impl::kDspRows - 1u);
  impl_->slot_cur_depths[s] = init_depth;
  impl_->slot_ewma_accs[s] = static_cast<double>(init_depth) * 0.5;
  if (impl_->spec_allow_dual_sam() && slot_id < bf::DualSamDrafter::kMaxSlots) {
    impl_->dual_sam.index_prompt(slot_id, prompt_ids.data(), static_cast<int32_t>(n_prompt));
  }

  // Slot 0 supports host-side KV prefix caching (sliding KV + conv + active Q4 global prefix + optional DSpark) for instant TTFT.
  if (s == 0u && impl_->opts.prefix_cache && n_prompt >= 32u) {
    const bf::KvPrefixMatch m = impl_->batch_prefix_cache.match(prompt_ids.data(), n_prompt, 1u, false, 0ull);
    if (m.kind == bf::KvPrefixMatch::Kind::Checkpoint && m.resume_pos > 0 &&
        m.resume_pos < n_prompt) {
      if (const auto* ckpt = impl_->batch_prefix_cache.find_slot(m.checkpoint_slot)) {
        const auto& p = ckpt->payload;
        std::string q4_err;
        const bool q4_ok =
            !impl_->q4_kv ||
            (p.global_q4_tokens == static_cast<uint32_t>(m.resume_pos) &&
             impl_->copy_global_q4_prefix_h2d(p.global_q4_tokens, p.global_q4_kv, q4_err));
        const bool want_dsp_restore =
            ckpt->drafter_valid && impl_->spec_allow_dspark() &&
            p.dsp_end == static_cast<uint32_t>(m.resume_pos) &&
            p.dsp_k0.size() == impl_->dsp_k[0].bytes && p.dsp_v0.size() == impl_->dsp_v[0].bytes &&
            p.dsp_k2.size() == impl_->dsp_k[2].bytes && p.dsp_v2.size() == impl_->dsp_v[2].bytes &&
            p.dsp_newest.size() == impl_->dsp_newest.bytes;
        bool dsp_ok = true;
        if (want_dsp_restore) {
          dsp_ok =
              (cudaMemcpyAsync(impl_->dsp_k[0].ptr, p.dsp_k0.data(), p.dsp_k0.size(),
                               cudaMemcpyHostToDevice, impl_->stream) == cudaSuccess) &&
              (cudaMemcpyAsync(impl_->dsp_v[0].ptr, p.dsp_v0.data(), p.dsp_v0.size(),
                               cudaMemcpyHostToDevice, impl_->stream) == cudaSuccess) &&
              (cudaMemcpyAsync(impl_->dsp_k[2].ptr, p.dsp_k2.data(), p.dsp_k2.size(),
                               cudaMemcpyHostToDevice, impl_->stream) == cudaSuccess) &&
              (cudaMemcpyAsync(impl_->dsp_v[2].ptr, p.dsp_v2.data(), p.dsp_v2.size(),
                               cudaMemcpyHostToDevice, impl_->stream) == cudaSuccess) &&
              (cudaMemcpyAsync(impl_->dsp_newest.ptr, p.dsp_newest.data(), p.dsp_newest.size(),
                               cudaMemcpyHostToDevice, impl_->stream) == cudaSuccess);
        }
        if (q4_ok && dsp_ok &&
            p.conv.size() == impl_->conv_slot_stride_bytes &&
            p.sliding_kv.size() == impl_->sliding_slot_stride_bytes &&
            cudaMemcpyAsync(impl_->conv_batch_buf.ptr, p.conv.data(), p.conv.size(),
                            cudaMemcpyHostToDevice, impl_->stream) == cudaSuccess &&
            cudaMemcpyAsync(impl_->sliding_batch_buf.ptr, p.sliding_kv.data(), p.sliding_kv.size(),
                            cudaMemcpyHostToDevice, impl_->stream) == cudaSuccess &&
            cudaStreamSynchronize(impl_->stream) == cudaSuccess) {
          impl_->slot_positions[s] = static_cast<uint32_t>(m.resume_pos);
          impl_->batch_prefix_cache.prepare_write_from(m.resume_pos, 0ull);
          if (want_dsp_restore) {
            impl_->dsp_end = p.dsp_end;
            impl_->dspark_owner_slot = 0;
            impl_->dspark_synced_pos = static_cast<uint32_t>(m.resume_pos);
          } else {
            impl_->dspark_owner_slot = -1;
            impl_->dspark_synced_pos = 0u;
          }
          start_offset = static_cast<int>(m.resume_pos);
          return true;
        }
      }
      impl_->batch_prefix_cache.clear();
    } else if (m.kind == bf::KvPrefixMatch::Kind::LiveInPlace && m.resume_pos > 0 &&
               m.resume_pos < n_prompt) {
      impl_->slot_positions[s] = static_cast<uint32_t>(m.resume_pos);
      impl_->batch_prefix_cache.prepare_write_from(m.resume_pos, 0ull);
      if (!(impl_->spec_allow_dspark() && impl_->dspark_owner_slot == 0 &&
            impl_->dspark_synced_pos == static_cast<uint32_t>(m.resume_pos) &&
            impl_->dsp_end == static_cast<uint32_t>(m.resume_pos))) {
        impl_->dspark_owner_slot = -1;
        impl_->dspark_synced_pos = 0u;
      }
      start_offset = static_cast<int>(m.resume_pos);
      return true;
    } else {
      impl_->batch_prefix_cache.prepare_write_from(0u, 0ull);
    }
  }

  // Cold reset: zero ONLY this slot's conv state (~5 MiB) and invalidate slot-0 prefix checkpoints
  // since cold prefill will overwrite slot 0's global ring from pos 0.
  if (s == 0u) {
    impl_->batch_prefix_cache.prepare_write_from(0u, 0ull);
    impl_->dsp_end = 0u;
    impl_->dspark_owner_slot = impl_->spec_allow_dspark() ? 0 : -1;
    impl_->dspark_synced_pos = 0u;
  }
  const uint64_t dst_conv =
      impl_->conv_batch_buf.addr() + static_cast<uint64_t>(s) * impl_->conv_slot_stride_bytes;
  if (cudaMemsetAsync(reinterpret_cast<void*>(dst_conv), 0, impl_->conv_slot_stride_bytes,
                      impl_->stream) != cudaSuccess) {
    err = "inkling2 reset slot conv failed";
    return false;
  }
  impl_->slot_positions[s] = 0u;
  return true;
}

bool Inkling2Engine::step_prefill_slot(int slot_id, const std::vector<int32_t>& prompt_ids,
                                       const Inkling2GenerateParams& params, int& offset, bool& done,
                                       int32_t& first_token, std::string& err) {
  done = false;
  first_token = 0;
  if (!impl_ || !impl_->loaded || impl_->active_batch_slots <= 1u) {
    err = "inkling2 batched slots not enabled";
    return false;
  }
  if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= impl_->active_batch_slots) {
    err = "invalid inkling2 slot_id";
    return false;
  }
  const uint32_t s = static_cast<uint32_t>(slot_id);
  const size_t n_prompt = prompt_ids.size();
  if (offset < 0 || static_cast<size_t>(offset) >= n_prompt || n_prompt >= impl_->slot_ctx) {
    err = "invalid inkling2 prefill offset or exceeds slot_max_ctx";
    return false;
  }

  const uint32_t p0 = static_cast<uint32_t>(offset);
  const uint32_t chunk =
      static_cast<uint32_t>(std::min<size_t>(impl_->opts.max_prompt_rows, n_prompt - p0));
  const bool is_last = (p0 + chunk == n_prompt);

  std::vector<int32_t> pos(chunk);
  std::vector<int32_t> seg_of(chunk, 0);
  for (uint32_t i = 0; i < chunk; ++i) pos[i] = static_cast<int32_t>(p0 + i);

  SegPod seg_g{};
  seg_g.row0 = 0;
  seg_g.n = static_cast<int32_t>(chunk);
  seg_g.p0 = static_cast<int32_t>(p0);
  seg_g.off = static_cast<int64_t>(s) * static_cast<int64_t>(impl_->slot_ctx) *
              static_cast<int64_t>(kHeadDim);

  SegPod seg_sl = seg_g;
  seg_sl.off = static_cast<int64_t>(s) * static_cast<int64_t>(impl_->sliding_slot_stride_bytes / 2u);

  int4 conv_seg = make_int4(0, static_cast<int>(chunk), static_cast<int>(s), 0);

  TilePod tiles[2 * 256]{};
  const uint32_t group = impl_->q_heads_local / impl_->kv_heads_local;
  const uint32_t n_tiles = build_tiles(&seg_g, 1u, group, tiles, 256u);

  cudaMemcpyAsync(impl_->ids_buf.ptr, prompt_ids.data() + p0, chunk * sizeof(int32_t),
                  cudaMemcpyHostToDevice, impl_->stream);
  cudaMemcpyAsync(impl_->pos_buf.ptr, pos.data(), chunk * sizeof(int32_t),
                  cudaMemcpyHostToDevice, impl_->stream);
  cudaMemcpyAsync(impl_->seg_of_buf.ptr, seg_of.data(), chunk * sizeof(int32_t),
                  cudaMemcpyHostToDevice, impl_->stream);
  cudaMemcpyAsync(impl_->segs_buf.ptr, &seg_g, sizeof(SegPod), cudaMemcpyHostToDevice, impl_->stream);
  cudaMemcpyAsync(impl_->segs_sliding_buf.ptr, &seg_sl, sizeof(SegPod), cudaMemcpyHostToDevice,
                  impl_->stream);
  cudaMemcpyAsync(impl_->conv_segs_buf.ptr, &conv_seg, sizeof(int4), cudaMemcpyHostToDevice,
                  impl_->stream);
  cudaMemcpyAsync(impl_->tiles_buf.ptr, tiles, n_tiles * sizeof(TilePod), cudaMemcpyHostToDevice,
                  impl_->stream);

  const bool sync_dsp = (s == 0u && impl_->spec_allow_dspark() && impl_->dspark_owner_slot == 0 &&
                         impl_->dspark_synced_pos == p0 && impl_->dsp_end == p0);
  const uint32_t global_stride =
      attn_slots_for(true, impl_->cfg.sliding_window_size, p0 + chunk);
  if (!impl_->launch_forward_kernels(chunk, n_tiles, global_stride, is_last, false, sync_dsp, false,
                                     nullptr, err, /*n_streams=*/1u, /*use_batch_slots=*/true,
                                     /*max_kv_len=*/p0 + chunk)) {
    if (s == 0u) {
      impl_->batch_prefix_cache.clear();
      impl_->dspark_owner_slot = -1;
      impl_->dspark_synced_pos = 0u;
    }
    return false;
  }
  if (sync_dsp) {
    impl_->dspark_absorb(impl_->taps_buf.addr(), p0, chunk, /*use_graph=*/false);
    impl_->dspark_synced_pos = p0 + chunk;
  } else if (s == 0u) {
    impl_->dspark_owner_slot = -1;
    impl_->dspark_synced_pos = 0u;
  }

  offset = static_cast<int>(p0 + chunk);
  impl_->slot_positions[s] = p0 + chunk;

  if (is_last) {
    if (s == 0u && impl_->opts.prefix_cache && n_prompt >= 64u) {
      const uint32_t ckpt_slot = impl_->batch_prefix_cache.choose_checkpoint_slot(n_prompt);
      auto& ckpt = impl_->batch_prefix_cache.upsert_checkpoint(ckpt_slot, n_prompt, sync_dsp, 0ull);
      ckpt.payload.conv.resize(impl_->conv_slot_stride_bytes);
      ckpt.payload.sliding_kv.resize(impl_->sliding_slot_stride_bytes);
      std::string q4_err;
      const bool q4_ok =
          !impl_->q4_kv ||
          impl_->copy_global_q4_prefix_d2h(static_cast<uint32_t>(n_prompt),
                                           ckpt.payload.global_q4_kv, q4_err);
      ckpt.payload.global_q4_tokens = impl_->q4_kv ? static_cast<uint32_t>(n_prompt) : 0u;
      bool dsp_ok = true;
      if (sync_dsp) {
        ckpt.payload.dsp_k0.resize(impl_->dsp_k[0].bytes);
        ckpt.payload.dsp_v0.resize(impl_->dsp_v[0].bytes);
        ckpt.payload.dsp_k2.resize(impl_->dsp_k[2].bytes);
        ckpt.payload.dsp_v2.resize(impl_->dsp_v[2].bytes);
        ckpt.payload.dsp_newest.resize(impl_->dsp_newest.bytes);
        ckpt.payload.dsp_end = impl_->dsp_end;
        dsp_ok =
            (cudaMemcpyAsync(ckpt.payload.dsp_k0.data(), impl_->dsp_k[0].ptr,
                             impl_->dsp_k[0].bytes, cudaMemcpyDeviceToHost, impl_->stream) ==
             cudaSuccess) &&
            (cudaMemcpyAsync(ckpt.payload.dsp_v0.data(), impl_->dsp_v[0].ptr,
                             impl_->dsp_v[0].bytes, cudaMemcpyDeviceToHost, impl_->stream) ==
             cudaSuccess) &&
            (cudaMemcpyAsync(ckpt.payload.dsp_k2.data(), impl_->dsp_k[2].ptr,
                             impl_->dsp_k[2].bytes, cudaMemcpyDeviceToHost, impl_->stream) ==
             cudaSuccess) &&
            (cudaMemcpyAsync(ckpt.payload.dsp_v2.data(), impl_->dsp_v[2].ptr,
                             impl_->dsp_v[2].bytes, cudaMemcpyDeviceToHost, impl_->stream) ==
             cudaSuccess) &&
            (cudaMemcpyAsync(ckpt.payload.dsp_newest.data(), impl_->dsp_newest.ptr,
                             impl_->dsp_newest.bytes, cudaMemcpyDeviceToHost, impl_->stream) ==
             cudaSuccess);
      } else {
        ckpt.payload.dsp_k0.clear();
        ckpt.payload.dsp_v0.clear();
        ckpt.payload.dsp_k2.clear();
        ckpt.payload.dsp_v2.clear();
        ckpt.payload.dsp_newest.clear();
        ckpt.payload.dsp_end = 0u;
      }
      if (q4_ok && dsp_ok &&
          cudaMemcpyAsync(ckpt.payload.conv.data(), impl_->conv_batch_buf.ptr,
                          impl_->conv_slot_stride_bytes, cudaMemcpyDeviceToHost, impl_->stream) ==
              cudaSuccess &&
          cudaMemcpyAsync(ckpt.payload.sliding_kv.data(), impl_->sliding_batch_buf.ptr,
                          impl_->sliding_slot_stride_bytes, cudaMemcpyDeviceToHost, impl_->stream) ==
              cudaSuccess &&
          cudaStreamSynchronize(impl_->stream) == cudaSuccess) {
        impl_->batch_prefix_cache.set_live(prompt_ids.data(), n_prompt, sync_dsp, 0ull);
      } else {
        impl_->batch_prefix_cache.clear();
      }
    }
    impl_->slot_rngs[s].seed(params.seed != 0 ? params.seed : (42ull + s));
    first_token = impl_->sample_next_token(params, impl_->slot_rngs[s]);
    impl_->slot_histories[s].push_back(first_token);
    done = true;
  }
  return true;
}

bool Inkling2Engine::decode_batch_slots(const std::vector<int>& slot_ids,
                                        const std::vector<int32_t>& input_tokens,
                                        const std::vector<Inkling2GenerateParams>& params,
                                        std::vector<int32_t>& out_tokens,
                                        std::string& err) {
  out_tokens.clear();
  if (!impl_ || !impl_->loaded || impl_->active_batch_slots <= 1u) {
    err = "inkling2 batched slots not enabled";
    return false;
  }
  const uint32_t B = static_cast<uint32_t>(slot_ids.size());
  if (B == 0u || B > impl_->active_batch_slots || B > 16u || B > impl_->opts.max_prompt_rows ||
      input_tokens.size() != B || params.size() != B) {
    err = "invalid inkling2 decode_batch_slots arguments";
    return false;
  }

  uint32_t seen_slot_mask = 0u;
  auto* hp = impl_->h_pinned;
  uint32_t max_pos = 0u;
  for (uint32_t i = 0; i < B; ++i) {
    const int sid = slot_ids[i];
    if (sid < 0 || static_cast<uint32_t>(sid) >= impl_->active_batch_slots) {
      err = "invalid slot_id in decode_batch_slots";
      return false;
    }
    const uint32_t sbit = 1u << static_cast<uint32_t>(sid);
    if ((seen_slot_mask & sbit) != 0u) {
      err = "duplicate slot_id in decode_batch_slots";
      return false;
    }
    seen_slot_mask |= sbit;
    const uint32_t p = impl_->slot_positions[static_cast<size_t>(sid)];
    if (p >= impl_->slot_ctx) {
      err = "inkling2 batched slot exceeded slot_max_ctx";
      return false;
    }
    if (sid == 0) {
      impl_->batch_prefix_cache.invalidate_live_only();
      impl_->dspark_owner_slot = -1;
      impl_->dspark_synced_pos = 0u;
    }
    hp->ids[i] = input_tokens[i];
    hp->pos[i] = static_cast<int32_t>(p);
    hp->seg_of[i] = static_cast<int32_t>(i);
    max_pos = std::max(max_pos, p);

    hp->segs[i] = SegPod{};
    hp->segs[i].row0 = static_cast<int32_t>(i);
    hp->segs[i].n = 1;
    hp->segs[i].p0 = static_cast<int32_t>(p);
    hp->segs[i].off = static_cast<int64_t>(sid) * static_cast<int64_t>(impl_->slot_ctx) *
                      static_cast<int64_t>(kHeadDim);

    hp->segs_sl[i] = hp->segs[i];
    hp->segs_sl[i].off =
        static_cast<int64_t>(sid) * static_cast<int64_t>(impl_->sliding_slot_stride_bytes / 2u);

    hp->conv_segs[i] = make_int4(static_cast<int>(i), 1, sid, 0);
  }

  const uint32_t group = impl_->q_heads_local / impl_->kv_heads_local;
  const uint32_t n_tiles = build_tiles(hp->segs, B, group, hp->tiles, 256u);

  cudaMemcpyAsync(impl_->ids_buf.ptr, hp->ids, B * sizeof(int32_t),
                  cudaMemcpyHostToDevice, impl_->stream);
  cudaMemcpyAsync(impl_->pos_buf.ptr, hp->pos, B * sizeof(int32_t),
                  cudaMemcpyHostToDevice, impl_->stream);
  cudaMemcpyAsync(impl_->seg_of_buf.ptr, hp->seg_of, B * sizeof(int32_t),
                  cudaMemcpyHostToDevice, impl_->stream);
  cudaMemcpyAsync(impl_->segs_buf.ptr, hp->segs, B * sizeof(SegPod),
                  cudaMemcpyHostToDevice, impl_->stream);
  cudaMemcpyAsync(impl_->segs_sliding_buf.ptr, hp->segs_sl, B * sizeof(SegPod),
                  cudaMemcpyHostToDevice, impl_->stream);
  cudaMemcpyAsync(impl_->conv_segs_buf.ptr, hp->conv_segs, B * sizeof(int4),
                  cudaMemcpyHostToDevice, impl_->stream);
  cudaMemcpyAsync(impl_->tiles_buf.ptr, hp->tiles, n_tiles * sizeof(TilePod),
                  cudaMemcpyHostToDevice, impl_->stream);

  const uint32_t global_stride =
      attn_slots_for(true, impl_->cfg.sliding_window_size, max_pos + 1u);

  bool ok = false;
  if (impl_->opts.use_graphs && B <= 16u) {
    const uint64_t gkey = (1ull << 63) |
                          (static_cast<uint64_t>(B) << 48) |
                          (static_cast<uint64_t>(n_tiles) << 36) |
                          (static_cast<uint64_t>(global_stride) << 16) | 2ull;
    auto it = impl_->decode_graphs.find(gkey);
    if (it == impl_->decode_graphs.end()) {
      cudaStreamSynchronize(impl_->stream);
      cudaGraph_t graph = nullptr;
      const cudaError_t ce0 = cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeRelaxed);
      if (ce0 == cudaSuccess) {
        const bool cap_ok = impl_->launch_forward_kernels(
            B, n_tiles, global_stride, /*compute_last_logits=*/false, /*compute_all_logits=*/true,
            false, false, nullptr, err, /*n_streams=*/B, /*use_batch_slots=*/true);
        const cudaError_t ce1 = cudaStreamEndCapture(impl_->stream, &graph);
        if (cap_ok && ce1 == cudaSuccess && graph) {
          cudaGraphExec_t exec = nullptr;
          if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec) {
            it = impl_->decode_graphs.emplace(gkey, exec).first;
          }
        }
        if (graph) cudaGraphDestroy(graph);
      }
    }
    if (it != impl_->decode_graphs.end()) {
      const cudaError_t lerr = cudaGraphLaunch(it->second, impl_->stream);
      if (lerr != cudaSuccess) {
        err = std::string("inkling2 batched cudaGraphLaunch failed: ") + cudaGetErrorString(lerr);
        return false;
      }
      ok = true;
    }
  }
  if (!ok) {
    if (!impl_->launch_forward_kernels(B, n_tiles, global_stride, /*compute_last_logits=*/false,
                                       /*compute_all_logits=*/true, false, false, nullptr, err,
                                       /*n_streams=*/B, /*use_batch_slots=*/true)) {
      return false;
    }
  }

  for (uint32_t i = 0; i < B; ++i) {
    impl_->slot_positions[static_cast<size_t>(slot_ids[i])] += 1u;
  }

  const uint32_t V = impl_->cfg.unpadded_vocab_size;
  launch_top1(impl_->logits_buf.addr(), B, V, V, 0u, impl_->top1_val_buf.addr(),
              impl_->top1_id_buf.addr(), impl_->stream);
  cudaMemcpyAsync(hp->target_ids, impl_->top1_id_buf.ptr, B * sizeof(int32_t),
                  cudaMemcpyDeviceToHost, impl_->stream);
  const cudaError_t sync_err = cudaStreamSynchronize(impl_->stream);
  if (sync_err != cudaSuccess) {
    err = std::string("inkling2 decode_batch_slots sync failed: ") + cudaGetErrorString(sync_err);
    return false;
  }
  out_tokens.assign(hp->target_ids, hp->target_ids + B);

  std::vector<float> row_logits;
  for (uint32_t i = 0; i < B; ++i) {
    if (params[i].temperature <= 0.0f) continue;
    row_logits.resize(V);
    const uint64_t row_addr = impl_->logits_buf.addr() + static_cast<uint64_t>(i) * V * sizeof(float);
    cudaMemcpyAsync(row_logits.data(), reinterpret_cast<const void*>(row_addr), V * sizeof(float),
                    cudaMemcpyDeviceToHost, impl_->stream);
    cudaStreamSynchronize(impl_->stream);

    const float inv_t = 1.0f / params[i].temperature;
    float mx = -1e30f;
    for (float v : row_logits) mx = std::max(mx, v);
    std::vector<std::pair<float, int32_t>> items;
    items.reserve(V);
    double sum = 0.0;
    for (uint32_t v = 0; v < V; ++v) {
      const float p = std::exp((row_logits[v] - mx) * inv_t);
      sum += p;
      items.emplace_back(p, static_cast<int32_t>(v));
    }
    if (params[i].top_k > 0 && static_cast<size_t>(params[i].top_k) < items.size()) {
      std::nth_element(items.begin(), items.begin() + params[i].top_k, items.end(),
                       [](const auto& a, const auto& b) { return a.first > b.first; });
      items.resize(static_cast<size_t>(params[i].top_k));
    }
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    double keep_sum = 0.0;
    size_t keep = 0;
    const double cutoff = std::clamp<double>(params[i].top_p, 1e-4, 1.0) * sum;
    for (; keep < items.size(); ++keep) {
      keep_sum += items[keep].first;
      if (keep_sum >= cutoff && keep > 0) {
        ++keep;
        break;
      }
    }
    if (keep == 0) keep = 1;
    auto& rng = impl_->slot_rngs[static_cast<size_t>(slot_ids[i])];
    std::uniform_real_distribution<double> dist(0.0, keep_sum);
    double r = dist(rng);
    int32_t picked = items[0].second;
    for (size_t k = 0; k < keep; ++k) {
      r -= items[k].first;
      if (r <= 0.0) {
        picked = items[k].second;
        break;
      }
    }
    out_tokens[i] = picked;
  }

  for (uint32_t i = 0; i < B; ++i) {
    const size_t sid = static_cast<size_t>(slot_ids[i]);
    if (!impl_->slot_histories[sid].empty() && impl_->slot_histories[sid].back() == input_tokens[i]) {
      impl_->slot_histories[sid].push_back(out_tokens[i]);
    } else {
      impl_->slot_histories[sid].clear();
    }
    if (impl_->slot_sam_cooldowns[sid] > 0) {
      --impl_->slot_sam_cooldowns[sid];
    }
  }
  return true;
}

bool Inkling2Engine::supports_single_slot_spec() const noexcept {
  if (!impl_ || !impl_->loaded || impl_->opts.world != 1u || impl_->active_batch_slots <= 1u) {
    return false;
  }
  return impl_->spec_allow_dspark() || impl_->spec_allow_dual_sam();
}

bool Inkling2Engine::decode_single_slot_spec(int slot_id, int32_t input_token,
                                             const Inkling2GenerateParams& params, int max_steps,
                                             int32_t eos_id, int32_t im_end_id,
                                             std::vector<int32_t>& out_tokens,
                                             std::string& err) {
  out_tokens.clear();
  if (!impl_ || !impl_->loaded || impl_->active_batch_slots <= 1u) {
    err = "inkling2 batched slots not enabled";
    return false;
  }
  if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= impl_->active_batch_slots) {
    err = "invalid slot_id for decode_single_slot_spec";
    return false;
  }
  if (slot_id != 0 || impl_->opts.world != 1u || params.temperature > 0.0f || max_steps < 2) {
    return true;  // clean fallback to decode_batch_slots
  }

  const uint32_t pos = impl_->slot_positions[0];
  if (pos + 2u >= impl_->slot_ctx) {
    return true;  // near slot_max_ctx: clean fallback to decode_batch_slots
  }
  const uint32_t rem_ctx = impl_->slot_ctx - pos;

  const bool dsp_synced = impl_->spec_allow_dspark() && impl_->dspark_owner_slot == 0 &&
                          impl_->dspark_synced_pos == pos && impl_->dsp_end == pos;
  auto& hist = impl_->slot_histories[0];
  const bool hist_synced = !hist.empty() && hist.back() == input_token;
  const bool sam_candidate = impl_->spec_allow_dual_sam() && hist_synced && hist.size() >= 4u;
  if (!dsp_synced && !sam_candidate) {
    return true;  // clean fallback to decode_batch_slots
  }

  auto is_stop = [&](int32_t tok) {
    return (eos_id >= 0 && tok == eos_id) || (im_end_id >= 0 && tok == im_end_id);
  };

  // 1. Prompt-bounded Dual-SAM v2 bypass (do NOT burn cooldown on empty fallback).
  if (impl_->slot_sam_cooldowns[0] == 0 && sam_candidate) {
    const uint32_t req_k = std::min<uint32_t>(
        Impl::kDspRows - 1u,
        std::min<uint32_t>(rem_ctx - 1u, static_cast<uint32_t>(max_steps - 1)));
    if (req_k >= 2u) {
      int32_t sam_draft[Impl::kDspRows]{};
      const int32_t raw_k = impl_->dual_sam.query_from_tail(
          0, hist.data(), static_cast<int32_t>(hist.size()), /*min_match=*/8, /*max_match=*/64,
          static_cast<int32_t>(req_k), impl_->slot_prompt_lens[0], sam_draft);
      int32_t sam_k = 0;
      while (sam_k < raw_k && !is_stop(sam_draft[sam_k])) {
        ++sam_k;
      }
      if (sam_k >= 2) {
        impl_->batch_prefix_cache.invalidate_live_only();
        int32_t walk[Impl::kDspRows]{};
        walk[0] = input_token;
        for (int32_t i = 0; i < sam_k; ++i) walk[i + 1] = sam_draft[i];
        const uint32_t verify_rows = static_cast<uint32_t>(sam_k) + 1u;

        launch_conv_backup(impl_->batch_conv_sites_buf.addr(), impl_->conv_backup_buf.addr(),
                           impl_->conv_n_sites, impl_->conv_max_c, impl_->stream);
        if (!impl_->forward_batch_slot0_verify(walk, 0ull, verify_rows, pos,
                                               /*capture_taps=*/dsp_synced, err)) {
          impl_->dspark_owner_slot = -1;
          impl_->dspark_synced_pos = 0u;
          return false;
        }
        launch_top1(impl_->logits_buf.addr(), verify_rows, impl_->cfg.unpadded_vocab_size,
                    impl_->cfg.unpadded_vocab_size, 0u,
                    impl_->top1_val_buf.addr(), impl_->top1_id_buf.addr(), impl_->stream);
        cudaMemcpyAsync(impl_->h_pinned->target_ids, impl_->top1_id_buf.ptr,
                        verify_rows * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream);
        const cudaError_t se = cudaStreamSynchronize(impl_->stream);
        if (se != cudaSuccess) {
          impl_->dspark_owner_slot = -1;
          impl_->dspark_synced_pos = 0u;
          err = std::string("inkling2 slot0 SAM verify sync failed: ") + cudaGetErrorString(se);
          return false;
        }

        uint32_t matched = 0;
        while (matched < static_cast<uint32_t>(sam_k) &&
               impl_->h_pinned->target_ids[matched] == walk[matched + 1u]) {
          ++matched;
        }
        const uint32_t keep_rows = matched + 1u;
        const int32_t bonus_tok = impl_->h_pinned->target_ids[matched];

        bool hit_stop_in_window = false;
        const uint32_t max_emit = std::min<uint32_t>(keep_rows, static_cast<uint32_t>(max_steps));
        out_tokens.reserve(max_emit);
        for (uint32_t i = 0; i < matched && out_tokens.size() < max_emit; ++i) {
          const int32_t t = walk[i + 1u];
          out_tokens.push_back(t);
          if (is_stop(t)) {
            hit_stop_in_window = true;
            break;
          }
        }
        if (!hit_stop_in_window && out_tokens.size() < max_emit) {
          out_tokens.push_back(bonus_tok);
          if (is_stop(bonus_tok)) hit_stop_in_window = true;
        }
        const uint32_t emit_rows = static_cast<uint32_t>(out_tokens.size());

        if (emit_rows < verify_rows) {
          launch_conv_rewind(impl_->batch_conv_sites_buf.addr(), impl_->conv_backup_buf.addr(),
                             impl_->conv_hist_buf.addr(), impl_->conv_n_sites, impl_->conv_max_c,
                             0, 0, static_cast<int32_t>(emit_rows), impl_->stream);
        }
        impl_->slot_positions[0] = pos + emit_rows;

        if (hist_synced) {
          for (int32_t t : out_tokens) hist.push_back(t);
        } else {
          hist.clear();
        }

        if (dsp_synced) {
          if (hit_stop_in_window || emit_rows < keep_rows) {
            impl_->dspark_owner_slot = -1;
            impl_->dspark_synced_pos = 0u;
          } else {
            impl_->dspark_absorb(impl_->taps_buf.addr(), pos, emit_rows, /*use_graph=*/true);
            impl_->dspark_synced_pos = pos + emit_rows;
          }
        }
        if (emit_rows < 2u) {
          impl_->slot_sam_cooldowns[0] = 4;
        }
        return true;
      }
    }
  }

  // 2. DSpark CUDA-Graphed single-slot speculative round (slot 0 only).
  if (!dsp_synced) {
    return true;  // clean fallback to decode_batch_slots
  }

  const uint32_t cur_d = impl_->slot_cur_depths[0];
  const uint32_t k = std::min<uint32_t>(
      cur_d, std::min<uint32_t>(rem_ctx - 1u, static_cast<uint32_t>(max_steps - 1)));
  if (k < 1u) {
    return true;  // clean fallback to decode_batch_slots
  }

  impl_->batch_prefix_cache.invalidate_live_only();
  if (!impl_->dspark_draft_async(input_token, k, err)) {
    impl_->dspark_owner_slot = -1;
    impl_->dspark_synced_pos = 0u;
    return false;
  }

  const uint32_t verify_rows = k + 1u;
  launch_conv_backup(impl_->batch_conv_sites_buf.addr(), impl_->conv_backup_buf.addr(),
                     impl_->conv_n_sites, impl_->conv_max_c, impl_->stream);
  if (!impl_->forward_batch_slot0_verify(nullptr, impl_->dsp_walk.addr(), verify_rows, pos,
                                         /*capture_taps=*/true, err)) {
    impl_->dspark_owner_slot = -1;
    impl_->dspark_synced_pos = 0u;
    return false;
  }
  launch_top1(impl_->logits_buf.addr(), verify_rows, impl_->cfg.unpadded_vocab_size,
              impl_->cfg.unpadded_vocab_size, 0u,
              impl_->top1_val_buf.addr(), impl_->top1_id_buf.addr(), impl_->stream);
  cudaMemcpyAsync(impl_->h_pinned->walk, impl_->dsp_walk.ptr,
                  verify_rows * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream);
  cudaMemcpyAsync(impl_->h_pinned->target_ids, impl_->top1_id_buf.ptr,
                  verify_rows * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream);
  const cudaError_t se = cudaStreamSynchronize(impl_->stream);
  if (se != cudaSuccess) {
    impl_->dspark_owner_slot = -1;
    impl_->dspark_synced_pos = 0u;
    err = std::string("inkling2 slot0 DSpark verify sync failed: ") + cudaGetErrorString(se);
    return false;
  }

  const int32_t* walk = impl_->h_pinned->walk;
  const int32_t* target_ids = impl_->h_pinned->target_ids;
  uint32_t matched = 0;
  while (matched < k && target_ids[matched] == walk[matched + 1u]) {
    ++matched;
  }
  const uint32_t keep_rows = matched + 1u;
  const int32_t bonus_tok = target_ids[matched];

  bool hit_stop_in_window = false;
  const uint32_t max_emit = std::min<uint32_t>(keep_rows, static_cast<uint32_t>(max_steps));
  out_tokens.reserve(max_emit);
  for (uint32_t i = 0; i < matched && out_tokens.size() < max_emit; ++i) {
    const int32_t t = walk[i + 1u];
    out_tokens.push_back(t);
    if (is_stop(t)) {
      hit_stop_in_window = true;
      break;
    }
  }
  if (!hit_stop_in_window && out_tokens.size() < max_emit) {
    out_tokens.push_back(bonus_tok);
    if (is_stop(bonus_tok)) hit_stop_in_window = true;
  }
  const uint32_t emit_rows = static_cast<uint32_t>(out_tokens.size());

  if (emit_rows < verify_rows) {
    launch_conv_rewind(impl_->batch_conv_sites_buf.addr(), impl_->conv_backup_buf.addr(),
                       impl_->conv_hist_buf.addr(), impl_->conv_n_sites, impl_->conv_max_c,
                       0, 0, static_cast<int32_t>(emit_rows), impl_->stream);
  }
  impl_->slot_positions[0] = pos + emit_rows;
  impl_->update_adaptive_depth(impl_->slot_cur_depths[0], impl_->slot_ewma_accs[0], k, matched);
  if (impl_->slot_sam_cooldowns[0] > 0) {
    --impl_->slot_sam_cooldowns[0];
  }

  if (hist_synced) {
    for (int32_t t : out_tokens) hist.push_back(t);
  } else {
    hist.clear();
  }

  if (hit_stop_in_window || emit_rows < keep_rows) {
    impl_->dspark_owner_slot = -1;
    impl_->dspark_synced_pos = 0u;
  } else {
    impl_->dspark_absorb(impl_->taps_buf.addr(), pos, emit_rows, /*use_graph=*/true);
    impl_->dspark_synced_pos = pos + emit_rows;
  }
  return true;
}

void Inkling2Engine::release_slot(int slot_id) {
  if (!impl_ || !impl_->loaded) return;
  if (slot_id >= 0 && static_cast<uint32_t>(slot_id) < impl_->active_batch_slots) {
    const size_t s = static_cast<size_t>(slot_id);
    impl_->slot_positions[s] = 0u;
    impl_->slot_histories[s].clear();
    impl_->slot_prompt_lens[s] = 0;
    impl_->slot_sam_cooldowns[s] = 0;
    if (slot_id < bf::DualSamDrafter::kMaxSlots) {
      impl_->dual_sam.clear(slot_id);
    }
    if (slot_id == 0 || impl_->dspark_owner_slot == slot_id) {
      impl_->batch_prefix_cache.invalidate_live_only();
      impl_->dspark_owner_slot = -1;
      impl_->dspark_synced_pos = 0u;
      impl_->dsp_end = 0u;
    }
  }
}

}  // namespace bf::inkling2
