#include "blackfold/glm5_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#ifdef __linux__
#include <dlfcn.h>
#endif

#include "blackfold/dsv41_rdma.hpp"
#include "blackfold/dual_sam.hpp"
#include "blackfold/glm5_kernels.hpp"
#include "blackfold/host_resources.hpp"
#include "blackfold/kv_prefix_cache.hpp"
#include "blackfold/safetensors.hpp"

#ifdef BLACKFOLD_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

namespace bf::glm5 {

namespace {

constexpr uint32_t kWindowRows = 8;        // DFlash2 block_size = 8 (and max decode verify rows)
constexpr uint32_t kIndexRingRows = 4096;  // matches & 4095LL mask in glm_glue_index.cuh
constexpr uint32_t kDenseReach = 2560;
constexpr uint32_t kDfLayers = 5;
constexpr uint32_t kDfWin = 2048;
constexpr uint32_t kDfBlock = 8;
constexpr uint32_t kDfMaskTok = 154856;
constexpr uint32_t kDfRank = 256;
constexpr uint32_t kDfTopk = 16;
constexpr uint32_t kDfCw = 32;  // 16 ids + 16 floats
constexpr uint32_t kDfKvw = 1024;
constexpr uint32_t kDfQkv = 4096 + 2 * kDfKvw;  // 6144
constexpr uint32_t kDfFf = 12288;
constexpr uint32_t kDfCh = 16;
constexpr float kDfEps = 1e-5f;
constexpr float kDfTheta = 10000.0f;
constexpr float kDfScale = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr uint32_t kTapLayers[5] = {5, 14, 24, 33, 42};
constexpr size_t kBlasWorkspaceBytes = 32ull << 20;

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }
inline uint32_t cdiv_u32(size_t a, size_t b) { return static_cast<uint32_t>((a + b - 1u) / b); }

inline float bf16_to_f32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

int32_t tap_slot_for(uint32_t layer_idx) {
  for (int32_t i = 0; i < 5; ++i) {
    if (kTapLayers[i] == layer_idx) return i;
  }
  return -1;
}

// Control plane command opcodes sent from rank 0 to followers over Dsv41MeshLink.
enum class TpCmd : uint32_t {
  Shutdown = 0,
  Generate = 1,
  DumpHiddens = 2,
  EvalLogprobs = 3,
};

struct TpGenHeader {
  uint32_t cmd = 1;
  uint32_t prompt_len = 0;
  int32_t max_tokens = 256;
  float temperature = 0.0f;
  float top_p = 0.95f;
  int32_t top_k = 0;
  uint32_t use_dflash = 0;
  uint32_t use_dual_sam = 0;
  uint32_t stop_count = 0;
  uint32_t reserved = 0;
  uint64_t seed = 42;
};

#ifdef BLACKFOLD_HAS_CUDA

struct Glm5DynamicNccl {
  struct UniqueId { char internal[128]; };
  using Comm = void*;
  using FnGetUniqueId = int (*)(UniqueId*);
  using FnCommInitRank = int (*)(Comm*, int, UniqueId, int);
  using FnCommDestroy = int (*)(Comm);
  using FnAllGather = int (*)(const void*, void*, size_t, int, Comm, cudaStream_t);
  using FnGetErrorString = const char* (*)(int);

  void* handle = nullptr;
  Comm comm = nullptr;
  FnGetUniqueId get_uid = nullptr;
  FnCommInitRank init_rank = nullptr;
  FnCommDestroy destroy = nullptr;
  FnAllGather all_gather_fn = nullptr;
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
    all_gather_fn = reinterpret_cast<FnAllGather>(::dlsym(handle, "ncclAllGather"));
    err_str = reinterpret_cast<FnGetErrorString>(::dlsym(handle, "ncclGetErrorString"));
    if (!get_uid || !init_rank || !destroy || !all_gather_fn || !err_str) {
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
    if (!mesh.broadcast(&uid, sizeof(uid), err)) { shutdown(); return false; }
    const int rc = init_rank(&comm, static_cast<int>(world), uid, static_cast<int>(rank));
    if (rc != 0) {
      err = std::string("ncclCommInitRank failed: ") + err_str(rc);
      shutdown();
      return false;
    }
    return true;
#else
    (void)mesh; (void)rank; (void)world;
    err = "NCCL transport requires Linux/Linuxulator";
    return false;
#endif
  }

  bool all_gather_f32(uint64_t src_dev, uint64_t dst_dev, size_t count_f32, cudaStream_t s,
                      std::string& err) const {
    if (!comm) { err = "NCCL comm not initialized"; return false; }
    // ncclFloat32 = 7 in NCCL 2.x public C ABI
    const int rc = all_gather_fn(reinterpret_cast<const void*>(src_dev),
                                 reinterpret_cast<void*>(dst_dev),
                                 count_f32, /*ncclFloat32=*/7, comm, s);
    if (rc != 0) {
      err = std::string("ncclAllGather failed: ") + (err_str ? err_str(rc) : std::to_string(rc));
      return false;
    }
    return true;
  }

  void shutdown() {
#ifdef __linux__
    if (comm && destroy) { destroy(comm); comm = nullptr; }
    if (handle) { ::dlclose(handle); handle = nullptr; }
#endif
    get_uid = nullptr; init_rank = nullptr; destroy = nullptr;
    all_gather_fn = nullptr; err_str = nullptr;
  }
};

struct DevBuf {
  uint64_t ptr = 0;
  size_t bytes = 0;
  bool alloc(size_t n, std::string& err) {
    free();
    bytes = std::max<size_t>(n, 256u);
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
      err = std::string("cudaMalloc(") + std::to_string(bytes) + "): " + cudaGetErrorString(e);
      bytes = 0;
      return false;
    }
    ptr = reinterpret_cast<uint64_t>(p);
    return true;
  }
  bool zero(cudaStream_t s, std::string& err) {
    if (!ptr) return true;
    const cudaError_t e = s ? cudaMemsetAsync(reinterpret_cast<void*>(ptr), 0, bytes, s)
                            : cudaMemset(reinterpret_cast<void*>(ptr), 0, bytes);
    if (e != cudaSuccess) {
      err = std::string("cudaMemset: ") + cudaGetErrorString(e);
      return false;
    }
    return true;
  }
  void free() {
    if (ptr) {
      cudaFree(reinterpret_cast<void*>(ptr));
      ptr = 0;
      bytes = 0;
    }
  }
  ~DevBuf() { free(); }
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = 0;
    o.bytes = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      free();
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = 0;
      o.bytes = 0;
    }
    return *this;
  }
};

struct Q4Mat {
  uint64_t wq = 0;
  uint64_t ws = 0;
  uint64_t wb = 0;
  uint32_t n = 0;
  uint32_t k = 0;
};

struct DenseWeight {
  uint64_t bf16 = 0;   // [N, K] BF16 when !w8a16
  uint64_t q = 0;      // [N, K] INT8 when w8a16
  uint64_t scale = 0;  // [N] FP32 per-row scale when w8a16
  uint32_t n = 0;
  uint32_t k = 0;
  bool is_w8a16() const { return q != 0; }
  bool valid() const { return bf16 != 0 || q != 0; }
};

struct CapturedGraph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  void destroy() {
    if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
    if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
  }
};

struct HcWeights {
  uint64_t fn_w = 0;
  uint64_t base = 0;
  uint64_t scale = 0;
};

struct KdaWeights {
  DenseWeight proj{};   // [p_stride, D]
  DenseWeight fb{};     // [hl*128, 128]
  DenseWeight gb{};     // [hl*128, 128]
  uint64_t conv_w = 0;  // FP32 [3*hl*128, 4]
  uint64_t a_log = 0;   // FP32 [hl]
  uint64_t dt_bias = 0; // FP32 [hl*128]
  uint64_t norm_w = 0;  // BF16 [128]
  DenseWeight o_proj{}; // [D, hl*128]
};

struct MlaWeights {
  DenseWeight proj{};     // [q_lora + kv_lora, D]
  uint64_t q_norm = 0;    // BF16 [q_lora]
  uint64_t kv_norm = 0;   // BF16 [kv_lora]
  DenseWeight q_b{};      // [hl*256, q_lora]
  uint64_t wk = 0;        // BF16 [hl, 256, 512]
  uint64_t wv = 0;        // BF16 [hl, 256, 512]
  DenseWeight o_proj{};   // [D, hl*256]
  uint64_t idx_kw = 0;    // BF16 [160, D]
  uint64_t idx_qb = 0;    // BF16 [4096, 1536]
  uint64_t idx_gate = 0;  // BF16 [128, D]
  uint64_t idx_ape = 0;   // BF16 [4, 128]
  uint64_t idx_ln_w = 0;  // BF16 [128]
  uint64_t idx_ln_b = 0;  // BF16 [128]
};

struct LayerWeights {
  bool is_mla = false;
  bool is_moe = false;
  uint32_t kda_idx = 0;
  uint32_t mla_idx = 0;
  uint64_t in_norm = 0;
  uint64_t post_norm = 0;
  HcWeights attn_hc{};
  HcWeights ffn_hc{};
  KdaWeights kda{};
  MlaWeights mla{};
  // Dense FFN (layers 0..2)
  DenseWeight dense_gu{};
  DenseWeight dense_down{};
  // MoE FFN (layers 3..44)
  uint64_t router = 0;
  uint64_t bias = 0;
  Exl3LayerPod exl3{};
  DenseWeight shared_gu{};
  DenseWeight shared_down{};
};

struct MlaCache {
  uint64_t lc = 0;  // FP8 u8 [max_ctx, 512] or BF16 [max_ctx, 512]
  uint64_t ls = 0;  // FP32 [max_ctx] (0 if BF16 KV)
  uint64_t ik = 0;  // BF16 [4096, 128] ring
  uint64_t ig = 0;  // BF16 [4096, 128] ring
  uint64_t pk = 0;  // BF16 [max_ctx/4 + 2, 128]
  uint32_t pk_rows = 0;
};

struct DFlashLayerW {
  uint64_t in_norm = 0;
  uint64_t post_norm = 0;
  uint64_t qn = 0;
  uint64_t kn = 0;
  uint64_t a_base = 0;
  uint64_t m_base = 0;
  uint64_t kv_bf16 = 0;  // [2048, 4096] BF16 for fast Tensor Core ingest
  Q4Mat qkv{};           // [6144, 4096] Q4
  Q4Mat o{};             // [4096, 4096] Q4
  Q4Mat a_proj{};        // [1024, 4096] Q4
  Q4Mat m_proj{};        // [1024, 4096] Q4
  Q4Mat gu{};            // [2*ff_local, 4096] Q4
  Q4Mat down{};          // [4096, ff_local] Q4
};

struct DFlashRuntime {
  bool loaded = false;
  uint32_t ff_local = kDfFf;
  bool split_mlp = false;
  std::vector<DevBuf> bufs;

  uint64_t fc_bf16 = 0;     // [4096, 20480] BF16
  uint64_t hnorm = 0;       // [4096] BF16
  uint64_t norm = 0;        // [4096] BF16
  uint64_t hproj_bf16 = 0;  // [256, 4096] BF16
  Q4Mat draft_head{};       // [vl, 4096] Q4 (quantized from target lm_head)
  DFlashLayerW layers[kDfLayers]{};

  // Host codebooks for Rank 0 candidate selector (BF16 [154880, 256])
  std::vector<uint16_t> pred_book;
  std::vector<uint16_t> succ_book;

  // Device context ring & scratch
  DevBuf ring_buf;  // 5 * 2 * 2048 * 1024 * 2 = 40 MiB
  DevBuf scratch;
  uint64_t taps_prefill = 0;  // [max_prompt_rows, 5 * 4096] BF16
  uint64_t taps_step = 0;     // [8, 5 * 4096] BF16
  uint64_t cin = 0;           // [max_ingest, 5 * 4096] BF16
  uint64_t c1 = 0;            // [max_ingest, 4096] BF16
  uint64_t ctx = 0;           // [max_ingest, 4096] BF16
  uint64_t ckv = 0;           // [max_ingest, 2048] BF16
  uint64_t cpos = 0;          // [max_ingest] int64
  uint64_t crings = 0;        // [max_ingest] uint64
  // Block pass scratch (M = 8, S = 1)
  uint64_t ids = 0;
  uint64_t bpos = 0;
  uint64_t rings = 0;
  uint64_t starts = 0;
  uint64_t froms = 0;
  uint64_t x = 0;
  uint64_t y = 0;
  uint64_t y2 = 0;
  uint64_t dyn = 0;
  uint64_t qkv = 0;
  uint64_t q = 0;
  uint64_t kb = 0;
  uint64_t vb = 0;
  uint64_t att = 0;
  uint64_t a = 0;
  uint64_t gu = 0;
  uint64_t act = 0;
  uint64_t hn = 0;
  uint64_t g_f32 = 0;       // [8, 256] FP32
  uint64_t sums = 0;        // [world, 8, 4096] FP32
  uint64_t down_own = 0;    // [8, 4096] FP32
  uint64_t logits = 0;      // [8, vl] BF16
  uint64_t pv = 0;          // [8, chunks, 16] FP32
  uint64_t pi = 0;          // [8, chunks, 16] int32
  uint64_t gtk_own = 0;     // [8, 32] int32
  uint64_t gtk_all = 0;     // [world, 8, 32] int32
  uint64_t pm = 0;          // [8, 32, 16] FP32
  uint64_t pl = 0;          // [8, 32, 16] FP32
  uint64_t pacc = 0;        // [8, 32, 16, 128] FP32

  int64_t ring_from = 0;

  // Pinned host staging for zero-stall async DFlash2 H2D/D2H transfers
  struct HostStage {
    int32_t ids[kDfBlock];
    int32_t bpos[kDfBlock];
    int64_t start_pos;
    int64_t from_pos;
    float gh[kDfBlock * kDfRank];
    int32_t cand[8 * kDfBlock * kDfCw];  // supports up to world = 8
  };
  HostStage* h_stage = nullptr;
  int64_t* h_cpos = nullptr;
  size_t h_cpos_cap = 0;

  // CUDA Graph cache for DFlash2 draft forward (single reusable graph!) and decode ingest (1..8 rows)
  CapturedGraph draft_graph;
  bool draft_graph_warmed = false;
  bool draft_graph_failed = false;

  CapturedGraph ingest_graphs[kDfBlock + 1]{};
  bool ingest_graph_warmed[kDfBlock + 1]{};
  bool ingest_graph_failed[kDfBlock + 1]{};
};

struct GraphKey {
  uint32_t rows = 1;
  uint32_t parity = 0;
  uint32_t mode = 0;    // 0 = pure dense, 1 = pure sparse
  uint32_t bucket = 0;  // dense: nch; sparse: (np_log2 << 16) | sc_bucket_idx
  uint32_t with_taps = 0;
  bool operator<(const GraphKey& o) const {
    return std::tie(rows, parity, mode, bucket, with_taps) <
           std::tie(o.rows, o.parity, o.mode, o.bucket, o.with_taps);
  }
};

#endif  // BLACKFOLD_HAS_CUDA

}  // namespace

struct Glm5Engine::Impl {
  Glm5Config cfg{};
  Glm5EngineOptions opts{};
  bool loaded = false;

  uint32_t kda_h0 = 0, kda_hl = 0;
  uint32_t mla_h0 = 0, mla_hl = 0;
  uint32_t dense_i0 = 0, dense_il = 0;
  uint32_t moe_i0 = 0, moe_il = 0;
  uint32_t sh_i0 = 0, sh_il = 0;
  uint32_t v0 = 0, v1 = 0, vl = 0;
  uint32_t p_stride = 0;
  uint32_t num_kda = 0;
  uint32_t num_mla = 0;

#ifdef BLACKFOLD_HAS_CUDA
  static constexpr uint32_t kMaxOverlapPieces = 4;

  cudaStream_t stream = nullptr;
  cudaStream_t comm_stream = nullptr;
  cudaEvent_t ev_comp[kMaxOverlapPieces]{};
  cudaEvent_t ev_comm_done = nullptr;
  cublasHandle_t cublas = nullptr;
  DevBuf cublas_ws;

  bf::dsv41::Dsv41MeshLink link;
  bf::dsv41::Dsv41RdmaRing rdma;
  Glm5DynamicNccl nccl;

  std::vector<DevBuf> weight_bufs;
  DevBuf quant_stage_buf;
  size_t w8a16_bf16_bytes = 0;
  size_t w8a16_quant_bytes = 0;
  uint64_t embed = 0;
  uint64_t final_norm = 0;
  DenseWeight lm_head{};
  std::vector<LayerWeights> layers;

  // Persistent sequence state
  DevBuf state_arena;
  uint64_t pos_dev = 0;          // int32[1]
  uint64_t st_conv = 0;          // BF16 [num_kda, 3, 3*kda_hl*128]
  uint64_t st_rec[2] = {0, 0};   // FP32 [num_kda, kda_hl, 128, 128]
  size_t rec_layer_bytes = 0;
  uint64_t st_proj = 0;          // BF16 [num_kda, kWindowRows, p_stride]
  uint64_t st_save_k = 0;        // FP32 [num_kda, kWindowRows, kda_hl*128]
  uint64_t st_save_v = 0;        // BF16 [num_kda, kWindowRows, kda_hl*128]
  uint64_t st_save_g = 0;        // FP32 [num_kda, kWindowRows, kda_hl*128]
  uint64_t st_save_b = 0;        // FP32 [num_kda, kWindowRows, kda_hl]
  std::vector<MlaCache> caches;
  uint32_t cur_pos = 0;
  uint32_t cur_parity = 0;

  // Scratch arena (sized for max_rows = max(opts.max_prompt_rows, kWindowRows))
  DevBuf scratch_arena;
  uint32_t max_rows = 256;
  uint32_t nch_max = 6;
  uint64_t b_ids = 0;
  uint64_t b_x = 0;
  uint64_t b_normed = 0;
  uint64_t b_xs = 0;
  uint64_t b_post = 0;
  uint64_t b_comb = 0;
  uint64_t b_hcpart = 0;
  uint64_t b_own = 0;       // FP32 [max_rows, D]
  uint64_t b_gathered = 0;  // FP32 [world, max_rows, D]
  uint64_t b_kproj = 0;
  uint64_t b_ka = 0;
  uint64_t b_kg = 0;
  uint64_t b_kda_out = 0;
  uint64_t b_kda_k = 0;
  uint64_t b_kda_v = 0;
  uint64_t b_kda_g = 0;
  uint64_t b_kda_b = 0;
  uint64_t b_kda_qtmp = 0;
  uint64_t b_kda_ytmp = 0;
  uint64_t b_dp = 0;
  uint64_t b_qr = 0;
  uint64_t b_lat = 0;
  uint64_t b_q = 0;
  uint64_t b_ikr = 0;
  uint64_t b_igr = 0;
  uint64_t b_router_part = 0;
  uint64_t b_qa = 0;
  uint64_t b_ol = 0;
  uint64_t b_vn = 0;
  uint64_t b_qi = 0;
  uint64_t b_po = 0;
  uint64_t b_pm = 0;
  uint64_t b_pl = 0;
  uint64_t b_dummy = 0;
  uint64_t b_sel_scores = 0;
  uint64_t b_sel_bits = 0;
  uint64_t b_sel_pools = 0;
  uint64_t b_sel_at = 0;
  uint64_t b_tokens = 0;
  uint64_t b_counts = 0;
  uint64_t b_dense_gu = 0;
  uint64_t b_dense_act = 0;
  uint64_t b_mlog = 0;
  uint64_t b_pick = 0;
  uint64_t b_flat_pick = 0;
  uint64_t b_wts = 0;
  uint64_t b_exl3_scratch = 0;
  uint64_t b_ey = 0;
  uint64_t b_sgu = 0;
  uint64_t b_sact = 0;
  uint64_t b_sy = 0;
  uint64_t b_hidden = 0;
  uint64_t b_fnormed = 0;
  uint64_t b_logits = 0;
  uint64_t b_top1 = 0;  // uint32 [max_rows, 2]
  uint64_t b_dequant = 0;
  size_t dequant_max_elems = 0;

  // Pinned host staging for zero-overhead small copies
  int32_t* h_ids = nullptr;
  int32_t* h_pos = nullptr;
  uint32_t* h_top1 = nullptr;
  std::vector<uint16_t> h_logits_tmp;

  DFlashRuntime df;
  bf::DualSamDrafter dual_sam;  // Rank 0 only; followers receive verified block via TP broadcast
  std::map<GraphKey, CapturedGraph> graphs;

  struct PrefixPayload {
    std::vector<uint8_t> st_conv;
    std::vector<uint8_t> st_rec;
    std::vector<uint8_t> idx_tail;  // [num_mla][2 (ik,ig)][idx_tail_rows * index_head_dim * 2]
    uint32_t idx_tail_rows = 0;
    uint32_t idx_tail_start = 0;
    std::vector<uint8_t> df_ring;
    int64_t df_ring_from = 0;
  };
  bf::KvPrefixTracker<PrefixPayload> prefix_cache{4};

  ~Impl() { unload(); }

  void clear_graphs() {
    for (auto& kv : graphs) kv.second.destroy();
    graphs.clear();
    df.draft_graph.destroy();
    df.draft_graph_warmed = false;
    df.draft_graph_failed = false;
    for (uint32_t i = 0; i <= kDfBlock; ++i) {
      df.ingest_graphs[i].destroy();
      df.ingest_graph_warmed[i] = false;
      df.ingest_graph_failed[i] = false;
    }
  }

  void unload() {
    if (stream) cudaStreamSynchronize(stream);
    if (comm_stream) cudaStreamSynchronize(comm_stream);
    prefix_cache.clear();
    dual_sam.clear_all();
    clear_graphs();
    if (df.h_stage) { cudaFreeHost(df.h_stage); df.h_stage = nullptr; }
    if (df.h_cpos) { cudaFreeHost(df.h_cpos); df.h_cpos = nullptr; df.h_cpos_cap = 0; }
    df.ring_buf.free();
    df.scratch.free();
    df.bufs.clear();
    df.pred_book.clear();
    df.succ_book.clear();
    df.loaded = false;
    scratch_arena.free();
    b_dequant = 0;
    dequant_max_elems = 0;
    state_arena.free();
    quant_stage_buf.free();
    weight_bufs.clear();
    w8a16_bf16_bytes = 0;
    w8a16_quant_bytes = 0;
    lm_head = {};
    layers.clear();
    caches.clear();
    cublas_ws.free();
    if (h_ids) { cudaFreeHost(h_ids); h_ids = nullptr; }
    if (h_pos) { cudaFreeHost(h_pos); h_pos = nullptr; }
    if (h_top1) { cudaFreeHost(h_top1); h_top1 = nullptr; }
    if (ev_comm_done) { cudaEventDestroy(ev_comm_done); ev_comm_done = nullptr; }
    for (uint32_t i = 0; i < kMaxOverlapPieces; ++i) {
      if (ev_comp[i]) { cudaEventDestroy(ev_comp[i]); ev_comp[i] = nullptr; }
    }
    nccl.shutdown();
    if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
    if (comm_stream) { cudaStreamDestroy(comm_stream); comm_stream = nullptr; }
    if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    rdma.shutdown();
    link.close();
    loaded = false;
  }

  uint64_t upload_vec(const void* data, size_t bytes, std::vector<DevBuf>& pool, std::string& err) {
    DevBuf b;
    if (!b.alloc(bytes, err)) return 0;
    const cudaError_t e = cudaMemcpy(reinterpret_cast<void*>(b.ptr), data, bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
      err = std::string("cudaMemcpy H2D: ") + cudaGetErrorString(e);
      return 0;
    }
    const uint64_t p = b.ptr;
    pool.push_back(std::move(b));
    return p;
  }

  bool upload_dense_weight(const void* host_bf16, uint32_t n, uint32_t k,
                           DenseWeight& dst, std::string& err) {
    dst = {};
    dst.n = n;
    dst.k = k;
    const size_t bf16_bytes = static_cast<size_t>(n) * k * 2u;
    if (!opts.w8a16_dense) {
      dst.bf16 = upload_vec(host_bf16, bf16_bytes, weight_bufs, err);
      return dst.bf16 != 0;
    }
    // Use a scoped temporary staging buffer for huge matrices (e.g. lm_head) so quant_stage_buf
    // stays small (~103 MiB) during layer loading and frees immediately after quantization.
    DevBuf scoped_stage;
    uint64_t stage_ptr = 0;
    if (bf16_bytes > (128ull << 20)) {
      if (!scoped_stage.alloc(bf16_bytes, err)) return false;
      stage_ptr = scoped_stage.ptr;
    } else {
      if (quant_stage_buf.bytes < bf16_bytes) {
        if (!quant_stage_buf.alloc(bf16_bytes, err)) return false;
      }
      stage_ptr = quant_stage_buf.ptr;
    }
    const cudaError_t e = cudaMemcpyAsync(reinterpret_cast<void*>(stage_ptr), host_bf16, bf16_bytes,
                                          cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
      err = std::string("cudaMemcpyAsync H2D (w8a16 stage): ") + cudaGetErrorString(e);
      return false;
    }
    DevBuf bq, bs;
    const size_t q_bytes = static_cast<size_t>(n) * k;
    const size_t s_bytes = static_cast<size_t>(n) * sizeof(float);
    if (!bq.alloc(q_bytes, err) || !bs.alloc(s_bytes, err)) return false;
    launch_quantize_bf16_to_w8a16_rowwise(stage_ptr, bq.ptr, bs.ptr, n, k, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "launch_quantize_bf16_to_w8a16_rowwise failed";
      return false;
    }
    dst.q = bq.ptr;
    dst.scale = bs.ptr;
    weight_bufs.push_back(std::move(bq));
    weight_bufs.push_back(std::move(bs));
    w8a16_bf16_bytes += bf16_bytes;
    w8a16_quant_bytes += q_bytes + s_bytes;
    return true;
  }

  bool dense_mm(uint64_t x, uint32_t ldx, const DenseWeight& w, uint64_t y,
                uint32_t m, bool out_f32, std::string& err) {
    if (!w.is_w8a16()) {
      return gemm_bf16(x, ldx, w.bf16, y, m, w.n, w.k, out_f32, err);
    }
    if (m <= 8u) {
      launch_gemv_w8a16_bf16(x, ldx, w.q, w.scale, y, m, w.n, w.k, out_f32, stream);
      const cudaError_t ce = cudaGetLastError();
      if (ce != cudaSuccess) {
        err = std::string("launch_gemv_w8a16_bf16 failed: ") + cudaGetErrorString(ce);
        return false;
      }
      return true;
    }
    if (b_dequant != 0 && static_cast<size_t>(w.n) * w.k <= dequant_max_elems) {
      launch_dequant_w8a16_to_bf16(w.q, w.scale, b_dequant, w.n, w.k, stream);
      const cudaError_t ce = cudaGetLastError();
      if (ce != cudaSuccess) {
        err = std::string("launch_dequant_w8a16_to_bf16 failed: ") + cudaGetErrorString(ce);
        return false;
      }
      return gemm_bf16(x, ldx, b_dequant, y, m, w.n, w.k, out_f32, err);
    }
    launch_gemv_w8a16_bf16(x, ldx, w.q, w.scale, y, m, w.n, w.k, out_f32, stream);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
      err = std::string("launch_gemv_w8a16_bf16 (fallback) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    return true;
  }

  bool gemm_bf16(uint64_t x, uint32_t ldx, uint64_t w, uint64_t y,
                 uint32_t m, uint32_t n, uint32_t k, bool out_f32, std::string& err) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(n), static_cast<int>(m), static_cast<int>(k),
        &alpha,
        reinterpret_cast<const void*>(w), CUDA_R_16BF, static_cast<int>(k),
        reinterpret_cast<const void*>(x), CUDA_R_16BF, static_cast<int>(ldx),
        &beta,
        reinterpret_cast<void*>(y), out_f32 ? CUDA_R_32F : CUDA_R_16BF, static_cast<int>(n),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
      const cudaError_t ce = cudaGetLastError();
      err = "cublasGemmEx failed status=" + std::to_string(static_cast<int>(st)) +
            " (m=" + std::to_string(m) + " n=" + std::to_string(n) + " k=" + std::to_string(k) +
            " ldx=" + std::to_string(ldx) + " f32=" + std::to_string(out_f32 ? 1 : 0) +
            " cuda=" + cudaGetErrorString(ce) + ")";
      return false;
    }
    return true;
  }

  bool all_gather_f32_on(uint64_t src_dev, uint64_t dst_dev, size_t count_f32,
                         cudaStream_t target_stream, std::string& err) {
    if (opts.world <= 1u) {
      if (src_dev != dst_dev) {
        const cudaError_t e = cudaMemcpyAsync(reinterpret_cast<void*>(dst_dev),
                                              reinterpret_cast<const void*>(src_dev),
                                              count_f32 * 4u, cudaMemcpyDeviceToDevice, target_stream);
        if (e != cudaSuccess) {
          err = std::string("cudaMemcpyAsync D2D: ") + cudaGetErrorString(e);
          return false;
        }
      }
      return true;
    }
    if (nccl.active()) {
      return nccl.all_gather_f32(src_dev, dst_dev, count_f32, target_stream, err);
    }
    return rdma.all_gather_f32(src_dev, dst_dev, count_f32, target_stream, err);
  }

  bool all_gather_f32(uint64_t src_dev, uint64_t dst_dev, size_t count_f32, std::string& err) {
    return all_gather_f32_on(src_dev, dst_dev, count_f32, stream, err);
  }

  // Prefill pieced projection + overlapped AllGather + HC post on comm_stream.
  // Dequantizes W8A16 weight ONCE into b_dequant, then splits `rows` into P pieces so
  // piece p's RoCEv2/NCCL AllGather + HC post runs on comm_stream concurrently with
  // piece p+1's GEMM on compute `stream`.
  bool prefill_proj_gather_hc(uint64_t x, uint32_t ldx, const DenseWeight& w,
                              uint32_t rows, std::string& err) {
    const uint32_t D = cfg.hidden_size;
    uint64_t w_bf16 = w.bf16;
    if (w.is_w8a16()) {
      if (b_dequant != 0 && static_cast<size_t>(w.n) * w.k <= dequant_max_elems) {
        launch_dequant_w8a16_to_bf16(w.q, w.scale, b_dequant, w.n, w.k, stream);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
          err = std::string("launch_dequant_w8a16_to_bf16 failed: ") + cudaGetErrorString(ce);
          return false;
        }
        w_bf16 = b_dequant;
      } else {
        if (!dense_mm(x, ldx, w, b_own, rows, true, err)) return false;
        if (!all_gather_f32(b_own, b_gathered, static_cast<size_t>(rows) * D, err)) return false;
        launch_hc_post(b_x, b_x, b_gathered, b_post, b_comb, rows, D, opts.world, stream);
        return true;
      }
    }

    const uint32_t n_pieces = (rows >= 256u) ? kMaxOverlapPieces : 2u;
    const uint32_t piece_rows = ((rows + n_pieces - 1u) / n_pieces + 3u) & ~3u;
    uint32_t p_idx = 0;
    for (uint32_t r0 = 0; r0 < rows; r0 += piece_rows, ++p_idx) {
      const uint32_t pr = std::min<uint32_t>(piece_rows, rows - r0);
      const uint64_t x_p = x + static_cast<uint64_t>(r0) * ldx * 2u;
      const uint64_t own_p = b_own + static_cast<uint64_t>(r0) * D * 4u;
      const uint64_t g_p = b_gathered + static_cast<uint64_t>(r0) * opts.world * D * 4u;
      if (!gemm_bf16(x_p, ldx, w_bf16, own_p, pr, D, w.k, true, err)) return false;
      if (cudaEventRecord(ev_comp[p_idx], stream) != cudaSuccess ||
          cudaStreamWaitEvent(comm_stream, ev_comp[p_idx], 0) != cudaSuccess) {
        err = "prefill overlap event sync (comp->comm) failed";
        return false;
      }
      if (!all_gather_f32_on(own_p, g_p, static_cast<size_t>(pr) * D, comm_stream, err)) return false;
      launch_hc_post(b_x + static_cast<uint64_t>(r0) * cfg.hc_mult * D * 2u,
                     b_x + static_cast<uint64_t>(r0) * cfg.hc_mult * D * 2u,
                     g_p,
                     b_post + static_cast<uint64_t>(r0) * cfg.hc_mult * 4u,
                     b_comb + static_cast<uint64_t>(r0) * cfg.hc_mult * cfg.hc_mult * 4u,
                     pr, D, opts.world, comm_stream);
    }
    if (cudaEventRecord(ev_comm_done, comm_stream) != cudaSuccess ||
        cudaStreamWaitEvent(stream, ev_comm_done, 0) != cudaSuccess) {
      err = "prefill overlap event sync (comm->comp) failed";
      return false;
    }
    return true;
  }

  // Prefill pieced MoE tail (shared_down + combine_tail) + overlapped AllGather + HC post.
  bool prefill_moe_tail_gather_hc(const DenseWeight& shared_down, uint32_t rows, std::string& err) {
    const uint32_t D = cfg.hidden_size;
    const uint32_t slots = cfg.num_experts_per_tok + 1u;
    uint64_t w_bf16 = shared_down.bf16;
    if (shared_down.is_w8a16()) {
      if (b_dequant != 0 && static_cast<size_t>(shared_down.n) * shared_down.k <= dequant_max_elems) {
        launch_dequant_w8a16_to_bf16(shared_down.q, shared_down.scale, b_dequant,
                                     shared_down.n, shared_down.k, stream);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
          err = std::string("launch_dequant_w8a16_to_bf16 (moe) failed: ") + cudaGetErrorString(ce);
          return false;
        }
        w_bf16 = b_dequant;
      } else {
        if (!dense_mm(b_sact, sh_il, shared_down, b_sy, rows, true, err)) return false;
        launch_combine_tail(b_ey, b_sy, b_wts, b_own, rows, D, slots, stream);
        if (!all_gather_f32(b_own, b_gathered, static_cast<size_t>(rows) * D, err)) return false;
        launch_hc_post(b_x, b_x, b_gathered, b_post, b_comb, rows, D, opts.world, stream);
        return true;
      }
    }

    const uint32_t n_pieces = (rows >= 256u) ? kMaxOverlapPieces : 2u;
    const uint32_t piece_rows = ((rows + n_pieces - 1u) / n_pieces + 3u) & ~3u;
    uint32_t p_idx = 0;
    for (uint32_t r0 = 0; r0 < rows; r0 += piece_rows, ++p_idx) {
      const uint32_t pr = std::min<uint32_t>(piece_rows, rows - r0);
      const uint64_t sact_p = b_sact + static_cast<uint64_t>(r0) * sh_il * 2u;
      const uint64_t sy_p = b_sy + static_cast<uint64_t>(r0) * D * 4u;
      const uint64_t ey_p = b_ey + static_cast<uint64_t>(r0) * cfg.num_experts_per_tok * D * 4u;
      const uint64_t wts_p = b_wts + static_cast<uint64_t>(r0) * slots * 4u;
      const uint64_t own_p = b_own + static_cast<uint64_t>(r0) * D * 4u;
      const uint64_t g_p = b_gathered + static_cast<uint64_t>(r0) * opts.world * D * 4u;
      if (!gemm_bf16(sact_p, sh_il, w_bf16, sy_p, pr, D, sh_il, true, err)) return false;
      launch_combine_tail(ey_p, sy_p, wts_p, own_p, pr, D, slots, stream);
      if (cudaEventRecord(ev_comp[p_idx], stream) != cudaSuccess ||
          cudaStreamWaitEvent(comm_stream, ev_comp[p_idx], 0) != cudaSuccess) {
        err = "prefill moe overlap event sync (comp->comm) failed";
        return false;
      }
      if (!all_gather_f32_on(own_p, g_p, static_cast<size_t>(pr) * D, comm_stream, err)) return false;
      launch_hc_post(b_x + static_cast<uint64_t>(r0) * cfg.hc_mult * D * 2u,
                     b_x + static_cast<uint64_t>(r0) * cfg.hc_mult * D * 2u,
                     g_p,
                     b_post + static_cast<uint64_t>(r0) * cfg.hc_mult * 4u,
                     b_comb + static_cast<uint64_t>(r0) * cfg.hc_mult * cfg.hc_mult * 4u,
                     pr, D, opts.world, comm_stream);
    }
    if (cudaEventRecord(ev_comm_done, comm_stream) != cudaSuccess ||
        cudaStreamWaitEvent(stream, ev_comm_done, 0) != cudaSuccess) {
      err = "prefill moe overlap event sync (comm->comp) failed";
      return false;
    }
    return true;
  }

  // Helper: read tensor from SafetensorsStore into host buffer as BF16 or FP32 (with row/col slicing).
  static bool append_cast(const bf::TensorView& tv, size_t elem_lo, size_t elem_hi,
                          bool to_f32, std::vector<uint8_t>& dst, std::string& err) {
    const size_t n = elem_hi - elem_lo;
    if (to_f32) {
      const size_t off = dst.size();
      dst.resize(off + n * 4u);
      float* out = reinterpret_cast<float*>(dst.data() + off);
      if (tv.dtype == bf::DType::F32) {
        std::memcpy(out, tv.data + elem_lo * 4u, n * 4u);
      } else if (tv.dtype == bf::DType::BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data) + elem_lo;
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
      } else {
        err = "unexpected dtype for f32 cast on " + tv.name;
        return false;
      }
      return true;
    } else {
      const size_t off = dst.size();
      dst.resize(off + n * 2u);
      uint16_t* out = reinterpret_cast<uint16_t*>(dst.data() + off);
      if (tv.dtype == bf::DType::BF16) {
        std::memcpy(out, tv.data + elem_lo * 2u, n * 2u);
      } else if (tv.dtype == bf::DType::F32) {
        const float* src = reinterpret_cast<const float*>(tv.data) + elem_lo;
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(src[i]);
      } else {
        err = "unexpected dtype for bf16 cast on " + tv.name;
        return false;
      }
      return true;
    }
  }

  static bool append_rows(const bf::TensorView& tv, size_t lo, size_t hi, size_t total,
                          bool to_f32, std::vector<uint8_t>& dst, std::string& err) {
    size_t numel = 1;
    for (int64_t d : tv.shape) numel *= static_cast<size_t>(d);
    if (total == 0 || numel % total != 0) {
      err = "bad row slice shape on " + tv.name;
      return false;
    }
    const size_t per = numel / total;
    return append_cast(tv, lo * per, hi * per, to_f32, dst, err);
  }

  static bool append_cols(const bf::TensorView& tv, size_t lo, size_t hi,
                          bool to_f32, std::vector<uint8_t>& dst, std::string& err) {
    if (tv.shape.size() != 2) {
      err = "expected 2D matrix for col slice on " + tv.name;
      return false;
    }
    const size_t rows = static_cast<size_t>(tv.shape[0]);
    const size_t k = static_cast<size_t>(tv.shape[1]);
    for (size_t r = 0; r < rows; ++r) {
      if (!append_cast(tv, r * k + lo, r * k + hi, to_f32, dst, err)) return false;
    }
    return true;
  }

  static const bf::TensorView* req_tensor(const bf::SafetensorsStore& st,
                                          const std::string& name, std::string& err) {
    const bf::TensorView* tv = st.find(name);
    if (!tv) err = "missing tensor: " + name;
    return tv;
  }

  bool load_q4_mat(const std::vector<uint8_t>& host_bf16, uint32_t n, uint32_t k,
                   std::vector<DevBuf>& pool, Q4Mat& out, std::string& err) {
    DevBuf tmp;
    if (!tmp.alloc(host_bf16.size(), err)) return false;
    if (cudaMemcpy(reinterpret_cast<void*>(tmp.ptr), host_bf16.data(), host_bf16.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      err = "cudaMemcpy H2D for q4 quant failed";
      return false;
    }
    DevBuf bq, bs, bb;
    if (!bq.alloc(static_cast<size_t>(n) * (k / 2u), err)) return false;
    if (!bs.alloc(static_cast<size_t>(n) * (k / 32u) * 2u, err)) return false;
    if (!bb.alloc(static_cast<size_t>(n) * (k / 32u) * 2u, err)) return false;
    launch_df_quantize_q4(tmp.ptr, bq.ptr, bs.ptr, bb.ptr, n, k, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "launch_df_quantize_q4 failed";
      return false;
    }
    out.wq = bq.ptr;
    out.ws = bs.ptr;
    out.wb = bb.ptr;
    out.n = n;
    out.k = k;
    pool.push_back(std::move(bq));
    pool.push_back(std::move(bs));
    pool.push_back(std::move(bb));
    return true;
  }

  bool load_dflash(const std::string& dir, std::string& err) {
    bf::SafetensorsStore st;
    struct stat sb {};
    const std::string single = dir + "/model.safetensors";
    const std::string open_path = (::stat(single.c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) ? single : dir;
    if (!st.open(open_path, err)) {
      err = "dflash open: " + err;
      return false;
    }
    const uint32_t D = cfg.hidden_size;
    df.split_mlp = (opts.world >= 2u && (kDfFf % opts.world == 0) && ((kDfFf / opts.world) % 256u == 0));
    df.ff_local = df.split_mlp ? (kDfFf / opts.world) : kDfFf;
    const uint32_t ff0 = df.split_mlp ? (opts.rank * df.ff_local) : 0u;

    std::vector<uint8_t> tmp;
    auto upload_raw_bf16 = [&](const std::string& name, uint64_t& dst) -> bool {
      const auto* tv = req_tensor(st, name, err);
      if (!tv) return false;
      tmp.clear();
      if (!append_cast(*tv, 0, tv->nbytes / (tv->dtype == bf::DType::F32 ? 4u : 2u), false, tmp, err)) return false;
      dst = upload_vec(tmp.data(), tmp.size(), df.bufs, err);
      return dst != 0;
    };

    if (!upload_raw_bf16("fc.weight", df.fc_bf16)) return false;
    if (!upload_raw_bf16("hidden_norm.weight", df.hnorm)) return false;
    if (!upload_raw_bf16("norm.weight", df.norm)) return false;
    if (!upload_raw_bf16("candidate_selector.hidden_projection.weight", df.hproj_bf16)) return false;

    // Load selector codebooks onto host (only Rank 0 needs them, ~158 MB total)
    if (opts.rank == 0u) {
      const auto* pred_tv = req_tensor(st, "candidate_selector.predecessor_codebook", err);
      const auto* succ_tv = req_tensor(st, "candidate_selector.successor_codebook", err);
      if (!pred_tv || !succ_tv) return false;
      const size_t elems = static_cast<size_t>(cfg.vocab_size) * kDfRank;
      if (pred_tv->nbytes != elems * 2u || succ_tv->nbytes != elems * 2u) {
        err = "dflash codebook size mismatch";
        return false;
      }
      df.pred_book.resize(elems);
      df.succ_book.resize(elems);
      std::memcpy(df.pred_book.data(), pred_tv->data, elems * 2u);
      std::memcpy(df.succ_book.data(), succ_tv->data, elems * 2u);
    }

    for (uint32_t li = 0; li < kDfLayers; ++li) {
      auto& lw = df.layers[li];
      const std::string lp = "layers." + std::to_string(li) + ".";
      if (!upload_raw_bf16(lp + "input_layernorm.weight", lw.in_norm)) return false;
      if (!upload_raw_bf16(lp + "post_attention_layernorm.weight", lw.post_norm)) return false;
      if (!upload_raw_bf16(lp + "self_attn.q_norm.weight", lw.qn)) return false;
      if (!upload_raw_bf16(lp + "self_attn.k_norm.weight", lw.kn)) return false;
      if (!upload_raw_bf16(lp + "attention_conv.base_kernel", lw.a_base)) return false;
      if (!upload_raw_bf16(lp + "mlp_conv.base_kernel", lw.m_base)) return false;

      const auto* tq = req_tensor(st, lp + "self_attn.q_proj.weight", err);
      const auto* tk = req_tensor(st, lp + "self_attn.k_proj.weight", err);
      const auto* tv = req_tensor(st, lp + "self_attn.v_proj.weight", err);
      const auto* to = req_tensor(st, lp + "self_attn.o_proj.weight", err);
      const auto* tap = req_tensor(st, lp + "attention_conv.kernel_projection.weight", err);
      const auto* tmp_p = req_tensor(st, lp + "mlp_conv.kernel_projection.weight", err);
      const auto* tg = req_tensor(st, lp + "mlp.gate_proj.weight", err);
      const auto* tu = req_tensor(st, lp + "mlp.up_proj.weight", err);
      const auto* td = req_tensor(st, lp + "mlp.down_proj.weight", err);
      if (!tq || !tk || !tv || !to || !tap || !tmp_p || !tg || !tu || !td) return false;

      // kv_bf16 for Tensor Core ingest
      tmp.clear();
      if (!append_rows(*tk, 0, kDfKvw, kDfKvw, false, tmp, err)) return false;
      if (!append_rows(*tv, 0, kDfKvw, kDfKvw, false, tmp, err)) return false;
      lw.kv_bf16 = upload_vec(tmp.data(), tmp.size(), df.bufs, err);
      if (!lw.kv_bf16) return false;

      // qkv Q4
      tmp.clear();
      if (!append_rows(*tq, 0, D, D, false, tmp, err)) return false;
      if (!append_rows(*tk, 0, kDfKvw, kDfKvw, false, tmp, err)) return false;
      if (!append_rows(*tv, 0, kDfKvw, kDfKvw, false, tmp, err)) return false;
      if (!load_q4_mat(tmp, kDfQkv, D, df.bufs, lw.qkv, err)) return false;

      // o, a_proj, m_proj Q4
      tmp.clear();
      if (!append_rows(*to, 0, D, D, false, tmp, err)) return false;
      if (!load_q4_mat(tmp, D, D, df.bufs, lw.o, err)) return false;

      tmp.clear();
      if (!append_rows(*tap, 0, kDfKvw, kDfKvw, false, tmp, err)) return false;
      if (!load_q4_mat(tmp, kDfKvw, D, df.bufs, lw.a_proj, err)) return false;

      tmp.clear();
      if (!append_rows(*tmp_p, 0, kDfKvw, kDfKvw, false, tmp, err)) return false;
      if (!load_q4_mat(tmp, kDfKvw, D, df.bufs, lw.m_proj, err)) return false;

      // gu Q4 (row-sharded) & down Q4 (col-sharded)
      tmp.clear();
      if (!append_rows(*tg, ff0, ff0 + df.ff_local, kDfFf, false, tmp, err)) return false;
      if (!append_rows(*tu, ff0, ff0 + df.ff_local, kDfFf, false, tmp, err)) return false;
      if (!load_q4_mat(tmp, 2u * df.ff_local, D, df.bufs, lw.gu, err)) return false;

      tmp.clear();
      if (!append_cols(*td, ff0, ff0 + df.ff_local, false, tmp, err)) return false;
      if (!load_q4_mat(tmp, D, df.ff_local, df.bufs, lw.down, err)) return false;
    }

    // Quantize this rank's target lm_head -> Q4 group-32 on GPU (directly if BF16, or via row-strip dequant if W8A16)
    {
      DevBuf bq, bs, bb;
      if (!bq.alloc(static_cast<size_t>(vl) * (D / 2u), err)) return false;
      if (!bs.alloc(static_cast<size_t>(vl) * (D / 32u) * 2u, err)) return false;
      if (!bb.alloc(static_cast<size_t>(vl) * (D / 32u) * 2u, err)) return false;
      if (!lm_head.is_w8a16()) {
        launch_df_quantize_q4(lm_head.bf16, bq.ptr, bs.ptr, bb.ptr, vl, D, stream);
      } else {
        const uint32_t strip_cap = std::max<uint32_t>(1u, static_cast<uint32_t>(dequant_max_elems / D));
        for (uint32_t r0 = 0; r0 < vl; r0 += strip_cap) {
          const uint32_t nr = std::min<uint32_t>(strip_cap, vl - r0);
          launch_dequant_w8a16_to_bf16(lm_head.q + static_cast<uint64_t>(r0) * D,
                                       lm_head.scale + static_cast<uint64_t>(r0) * sizeof(float),
                                       b_dequant, nr, D, stream);
          launch_df_quantize_q4(b_dequant,
                                bq.ptr + static_cast<uint64_t>(r0) * (D / 2u),
                                bs.ptr + static_cast<uint64_t>(r0) * (D / 32u) * 2u,
                                bb.ptr + static_cast<uint64_t>(r0) * (D / 32u) * 2u,
                                nr, D, stream);
          if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "cudaStreamSynchronize failed during dflash head strip quant";
            return false;
          }
        }
      }
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "draft head q4 quant failed";
        return false;
      }
      df.draft_head = {bq.ptr, bs.ptr, bb.ptr, vl, D};
      df.bufs.push_back(std::move(bq));
      df.bufs.push_back(std::move(bs));
      df.bufs.push_back(std::move(bb));
    }

    // Allocate DFlash2 context ring (40 MiB) and scratch arena
    const size_t ring_bytes = static_cast<size_t>(kDfLayers) * 2u * kDfWin * kDfKvw * 2u;
    if (!df.ring_buf.alloc(ring_bytes, err) || !df.ring_buf.zero(stream, err)) return false;

    const size_t max_ing = std::max<size_t>(max_rows, kDfWin);
    const size_t tap_row = 5u * D * 2u;
    const size_t chunks = cdiv_u32(vl, 4096u);
    std::vector<size_t> sz = {
        static_cast<size_t>(max_rows) * tap_row,           // taps_prefill
        static_cast<size_t>(kDfBlock) * tap_row,           // taps_step
        max_ing * tap_row,                                 // cin
        max_ing * D * 2u,                                  // c1
        max_ing * D * 2u,                                  // ctx
        max_ing * 2u * kDfKvw * 2u,                        // ckv
        max_ing * 8u,                                      // cpos
        max_ing * 8u,                                      // crings
        kDfBlock * 4u,                                     // ids
        kDfBlock * 4u,                                     // bpos
        8u,                                                // rings
        8u,                                                // starts
        8u,                                                // froms
        kDfBlock * D * 2u,                                 // x
        kDfBlock * D * 2u,                                 // y
        kDfBlock * D * 2u,                                 // y2
        kDfBlock * kDfKvw * 2u,                            // dyn
        kDfBlock * kDfQkv * 2u,                            // qkv
        kDfBlock * D * 2u,                                 // q
        kDfBlock * kDfKvw * 2u,                            // kb
        kDfBlock * kDfKvw * 2u,                            // vb
        kDfBlock * D * 2u,                                 // att
        kDfBlock * D * 2u,                                 // a
        kDfBlock * 2u * df.ff_local * 2u,                  // gu
        kDfBlock * df.ff_local * 2u,                       // act
        kDfBlock * D * 2u,                                 // hn
        kDfBlock * kDfRank * 4u,                           // g_f32
        static_cast<size_t>(opts.world) * kDfBlock * D * 4u, // sums
        kDfBlock * D * 4u,                                 // down_own
        static_cast<size_t>(kDfBlock) * vl * 2u,           // logits
        kDfBlock * chunks * kDfTopk * 4u,                  // pv
        kDfBlock * chunks * kDfTopk * 4u,                  // pi
        kDfBlock * kDfCw * 4u,                             // gtk_own
        static_cast<size_t>(opts.world) * kDfBlock * kDfCw * 4u, // gtk_all
        kDfBlock * 32u * kDfCh * 4u,                       // pm
        kDfBlock * 32u * kDfCh * 4u,                       // pl
        kDfBlock * 32u * kDfCh * 128u * 4u,                // pacc
    };
    size_t total = 0;
    for (size_t s : sz) total += align256(s);
    if (!df.scratch.alloc(total, err) || !df.scratch.zero(stream, err)) return false;
    size_t at = 0;
    auto take = [&](size_t idx) -> uint64_t {
      const uint64_t p = df.scratch.ptr + at;
      at += align256(sz[idx]);
      return p;
    };
    size_t k = 0;
    df.taps_prefill = take(k++);
    df.taps_step = take(k++);
    df.cin = take(k++);
    df.c1 = take(k++);
    df.ctx = take(k++);
    df.ckv = take(k++);
    df.cpos = take(k++);
    df.crings = take(k++);
    df.ids = take(k++);
    df.bpos = take(k++);
    df.rings = take(k++);
    df.starts = take(k++);
    df.froms = take(k++);
    df.x = take(k++);
    df.y = take(k++);
    df.y2 = take(k++);
    df.dyn = take(k++);
    df.qkv = take(k++);
    df.q = take(k++);
    df.kb = take(k++);
    df.vb = take(k++);
    df.att = take(k++);
    df.a = take(k++);
    df.gu = take(k++);
    df.act = take(k++);
    df.hn = take(k++);
    df.g_f32 = take(k++);
    df.sums = take(k++);
    df.down_own = take(k++);
    df.logits = take(k++);
    df.pv = take(k++);
    df.pi = take(k++);
    df.gtk_own = take(k++);
    df.gtk_all = take(k++);
    df.pm = take(k++);
    df.pl = take(k++);
    df.pacc = take(k++);

    if (cudaHostAlloc(&df.h_stage, sizeof(DFlashRuntime::HostStage), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&df.h_cpos, max_ing * sizeof(int64_t), cudaHostAllocDefault) != cudaSuccess) {
      err = "dflash cudaHostAlloc failed";
      return false;
    }
    df.h_cpos_cap = max_ing;

    // Initialize constant ring-pointer tables once on GPU (avoids per-round H2D uploads)
    {
      const uint64_t ring_ptr = df.ring_buf.ptr;
      std::vector<uint64_t> h_crings(max_ing, ring_ptr);
      if (cudaMemcpyAsync(reinterpret_cast<void*>(df.rings), &ring_ptr, sizeof(ring_ptr),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(reinterpret_cast<void*>(df.crings), h_crings.data(),
                          max_ing * sizeof(uint64_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "dflash ring table init failed";
        return false;
      }
    }

    df.loaded = true;
    std::cerr << "[glm5] DFlash2 Q4 drafter loaded from " << dir
              << " (split_mlp=" << (df.split_mlp ? 1 : 0) << ", ff_local=" << df.ff_local << ")\n";
    return true;
  }

  bool load(const Glm5EngineOptions& o, std::string& err) {
    unload();
    opts = o;
    if (opts.world == 0) opts.world = 1;
    if (!load_glm5_config(opts.model_dir, cfg, err)) return false;

    if (cfg.kda_num_heads % opts.world != 0 || cfg.mla_num_heads % opts.world != 0 ||
        cfg.intermediate_size % opts.world != 0 || cfg.moe_intermediate_size % opts.world != 0) {
      err = "TP world does not divide GLM-5.3 dimensions";
      return false;
    }

    kda_hl = cfg.kda_num_heads / opts.world;
    kda_h0 = opts.rank * kda_hl;
    mla_hl = cfg.mla_num_heads / opts.world;
    mla_h0 = opts.rank * mla_hl;
    dense_il = cfg.intermediate_size / opts.world;
    dense_i0 = opts.rank * dense_il;
    moe_il = cfg.moe_intermediate_size / opts.world;
    moe_i0 = opts.rank * moe_il;
    const uint32_t sh_total = cfg.moe_intermediate_size * cfg.n_shared_experts;
    sh_il = sh_total / opts.world;
    sh_i0 = opts.rank * sh_il;
    v0 = (cfg.vocab_size * opts.rank) / opts.world;
    v1 = (cfg.vocab_size * (opts.rank + 1u)) / opts.world;
    vl = v1 - v0;
    p_stride = 3u * kda_hl * cfg.kda_head_dim + 2u * cfg.kda_head_dim + kda_hl;
    num_kda = cfg.num_kda_layers();
    num_mla = cfg.num_mla_layers();
    max_rows = std::max<uint32_t>(opts.max_prompt_rows, kWindowRows);

    if (opts.device_id > 0) {
      if (cudaSetDevice(opts.device_id) != cudaSuccess) {
        err = "cudaSetDevice(" + std::to_string(opts.device_id) + ") failed";
        return false;
      }
    }
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
      err = "cudaStreamCreateWithFlags failed";
      return false;
    }
    {
      int low_prio = 0, high_prio = 0;
      if (cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio) == cudaSuccess && high_prio < low_prio) {
        if (cudaStreamCreateWithPriority(&comm_stream, cudaStreamNonBlocking, high_prio) != cudaSuccess) {
          err = "cudaStreamCreateWithPriority(comm_stream) failed";
          return false;
        }
      } else if (cudaStreamCreateWithFlags(&comm_stream, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cudaStreamCreateWithFlags(comm_stream) failed";
        return false;
      }
      for (uint32_t i = 0; i < kMaxOverlapPieces; ++i) {
        if (cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming) != cudaSuccess) {
          err = "cudaEventCreateWithFlags(ev_comp) failed";
          return false;
        }
      }
      if (cudaEventCreateWithFlags(&ev_comm_done, cudaEventDisableTiming) != cudaSuccess) {
        err = "cudaEventCreateWithFlags(ev_comm_done) failed";
        return false;
      }
    }
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
      err = "cublasCreate failed";
      return false;
    }
    cublasSetStream(cublas, stream);
    cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH);
    if (!cublas_ws.alloc(kBlasWorkspaceBytes, err)) return false;
    cublasSetWorkspace(cublas, reinterpret_cast<void*>(cublas_ws.ptr), kBlasWorkspaceBytes);
    init_glm5_kernel_attrs();

    if (cudaHostAlloc(&h_ids, static_cast<size_t>(max_rows) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_pos, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_top1, static_cast<size_t>(max_rows) * 2u * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
      err = "cudaHostAlloc failed";
      return false;
    }

    // Connect TP mesh + NCCL or RDMA ring before loading weights (so failures surface fast)
    if (opts.world > 1u) {
      if (!link.open(opts.tp_master, opts.tp_port, opts.rank, opts.world, err)) {
        err = "tp mesh link: " + err;
        return false;
      }
      if (opts.use_nccl || opts.rdma_devices.empty()) {
        if (!nccl.init(link, opts.rank, opts.world, err)) {
          err = "tp nccl: " + err;
          return false;
        }
      } else {
        bf::dsv41::RdmaSettings rcfg{};
        rcfg.devices = opts.rdma_devices;
        // Size each RDMA ring slot to hold a full prefill chunk of FP32 hidden states
        // (16 MiB @ chunk=1024) so prefill all_gather_f32 stays zero-malloc & single-slot.
        const size_t need_bytes =
            static_cast<size_t>(max_rows) * static_cast<size_t>(cfg.hidden_size) * sizeof(float);
        rcfg.max_bytes = std::max<size_t>(rcfg.max_bytes, (need_bytes + 63u) & ~size_t(63u));
        if (!rdma.init_and_connect_mesh(link, opts.rank, opts.world, rcfg, err)) {
          err = "tp rdma ring: " + err;
          return false;
        }
      }
    }

    bf::SafetensorsStore store;
    if (!store.open(opts.model_dir, err)) return false;

    const std::string pfx = "model.language_model.";
    const uint32_t D = cfg.hidden_size;
    std::vector<uint8_t> host;
    host.reserve(64ull << 20);

    auto load_whole = [&](const std::string& full_name, bool to_f32, uint64_t& dst) -> bool {
      const auto* tv = req_tensor(store, full_name, err);
      if (!tv) return false;
      size_t numel = 1;
      for (int64_t d : tv->shape) numel *= static_cast<size_t>(d);
      host.clear();
      if (!append_cast(*tv, 0, numel, to_f32, host, err)) return false;
      dst = upload_vec(host.data(), host.size(), weight_bufs, err);
      return dst != 0;
    };

    if (!load_whole(pfx + "embed_tokens.weight", false, embed)) return false;
    if (!load_whole(pfx + "norm.weight", false, final_norm)) return false;
    {
      const auto* tv = store.find("lm_head.weight");
      if (!tv) tv = req_tensor(store, pfx + "lm_head.weight", err);
      if (!tv) return false;
      host.clear();
      if (!append_rows(*tv, v0, v1, cfg.vocab_size, false, host, err)) return false;
      if (!upload_dense_weight(host.data(), vl, D, lm_head, err)) return false;
    }

    layers.resize(cfg.num_hidden_layers);
    uint32_t kda_i = 0, mla_i = 0;
    for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
      auto& lw = layers[i];
      const std::string lp = pfx + "layers." + std::to_string(i) + ".";
      lw.is_mla = cfg.is_mla[i];
      lw.is_moe = (i >= cfg.first_k_dense_replace);

      if (!load_whole(lp + "input_layernorm.weight", false, lw.in_norm)) return false;
      if (!load_whole(lp + "post_attention_layernorm.weight", false, lw.post_norm)) return false;
      if (!load_whole(lp + "hc_attn_fn", false, lw.attn_hc.fn_w)) return false;
      if (!load_whole(lp + "hc_attn_base", true, lw.attn_hc.base)) return false;
      if (!load_whole(lp + "hc_attn_scale", true, lw.attn_hc.scale)) return false;
      if (!load_whole(lp + "hc_ffn_fn", false, lw.ffn_hc.fn_w)) return false;
      if (!load_whole(lp + "hc_ffn_base", true, lw.ffn_hc.base)) return false;
      if (!load_whole(lp + "hc_ffn_scale", true, lw.ffn_hc.scale)) return false;

      if (!lw.is_mla) {
        lw.kda_idx = kda_i++;
        const uint32_t dk = cfg.kda_head_dim;
        const uint32_t all_n = cfg.kda_num_heads * dk;
        const uint32_t hr0 = kda_h0 * dk;
        const uint32_t hr1 = (kda_h0 + kda_hl) * dk;
        host.clear();
        for (const char* p : {"q_proj", "k_proj", "v_proj"}) {
          const auto* tv = req_tensor(store, lp + "self_attn." + p + ".weight", err);
          if (!tv || !append_rows(*tv, hr0, hr1, all_n, false, host, err)) return false;
        }
        for (const char* p : {"f_a_proj", "g_a_proj"}) {
          const auto* tv = req_tensor(store, lp + "self_attn." + p + ".weight", err);
          if (!tv || !append_rows(*tv, 0, dk, dk, false, host, err)) return false;
        }
        {
          const auto* tv = req_tensor(store, lp + "self_attn.b_proj.weight", err);
          if (!tv || !append_rows(*tv, kda_h0, kda_h0 + kda_hl, cfg.kda_num_heads, false, host, err)) return false;
        }
        if (!upload_dense_weight(host.data(), p_stride, D, lw.kda.proj, err)) return false;

        for (int idx = 0; idx < 2; ++idx) {
          const char* nm = idx == 0 ? "self_attn.f_b_proj.weight" : "self_attn.g_b_proj.weight";
          const auto* tv = req_tensor(store, lp + nm, err);
          if (!tv) return false;
          host.clear();
          if (!append_rows(*tv, hr0, hr1, all_n, false, host, err)) return false;
          DenseWeight& dst = (idx == 0) ? lw.kda.fb : lw.kda.gb;
          if (!upload_dense_weight(host.data(), kda_hl * dk, dk, dst, err)) return false;
        }

        host.clear();
        for (const char* p : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
          const auto* tv = req_tensor(store, lp + "self_attn." + p + ".weight", err);
          if (!tv || !append_rows(*tv, hr0, hr1, all_n, true, host, err)) return false;
        }
        lw.kda.conv_w = upload_vec(host.data(), host.size(), weight_bufs, err);
        if (!lw.kda.conv_w) return false;

        {
          const auto* tv = req_tensor(store, lp + "self_attn.A_log", err);
          if (!tv) return false;
          host.clear();
          if (!append_rows(*tv, kda_h0, kda_h0 + kda_hl, cfg.kda_num_heads, true, host, err)) return false;
          lw.kda.a_log = upload_vec(host.data(), host.size(), weight_bufs, err);
          if (!lw.kda.a_log) return false;
        }
        {
          const auto* tv = req_tensor(store, lp + "self_attn.dt_bias", err);
          if (!tv) return false;
          host.clear();
          if (!append_rows(*tv, hr0, hr1, all_n, true, host, err)) return false;
          lw.kda.dt_bias = upload_vec(host.data(), host.size(), weight_bufs, err);
          if (!lw.kda.dt_bias) return false;
        }
        if (!load_whole(lp + "self_attn.o_norm.weight", false, lw.kda.norm_w)) return false;
        {
          const auto* tv = req_tensor(store, lp + "self_attn.o_proj.weight", err);
          if (!tv) return false;
          host.clear();
          if (!append_cols(*tv, hr0, hr1, false, host, err)) return false;
          if (!upload_dense_weight(host.data(), D, kda_hl * dk, lw.kda.o_proj, err)) return false;
        }
      } else {
        lw.mla_idx = mla_i++;
        const uint32_t qk = cfg.qk_nope_head_dim;
        const uint32_t dv = cfg.v_head_dim;
        host.clear();
        {
          const auto* qa = req_tensor(store, lp + "self_attn.q_a_proj.weight", err);
          const auto* kva = req_tensor(store, lp + "self_attn.kv_a_proj_with_mqa.weight", err);
          if (!qa || !kva) return false;
          if (!append_rows(*qa, 0, cfg.q_lora_rank, cfg.q_lora_rank, false, host, err)) return false;
          if (!append_rows(*kva, 0, cfg.kv_lora_rank, cfg.kv_lora_rank, false, host, err)) return false;
          if (!upload_dense_weight(host.data(), cfg.q_lora_rank + cfg.kv_lora_rank, D, lw.mla.proj, err)) return false;
        }
        if (!load_whole(lp + "self_attn.q_a_layernorm.weight", false, lw.mla.q_norm)) return false;
        if (!load_whole(lp + "self_attn.kv_a_layernorm.weight", false, lw.mla.kv_norm)) return false;
        {
          const auto* qb = req_tensor(store, lp + "self_attn.q_b_proj.weight", err);
          if (!qb) return false;
          host.clear();
          if (!append_rows(*qb, mla_h0 * qk, (mla_h0 + mla_hl) * qk, cfg.mla_num_heads * qk, false, host, err)) return false;
          if (!upload_dense_weight(host.data(), mla_hl * qk, cfg.q_lora_rank, lw.mla.q_b, err)) return false;
        }
        {
          const auto* kvb = req_tensor(store, lp + "self_attn.kv_b_proj.weight", err);
          if (!kvb) return false;
          const uint32_t per = qk + dv;
          const uint32_t total_r = cfg.mla_num_heads * per;
          host.clear();
          for (uint32_t h = mla_h0; h < mla_h0 + mla_hl; ++h) {
            if (!append_rows(*kvb, h * per, h * per + qk, total_r, false, host, err)) return false;
          }
          lw.mla.wk = upload_vec(host.data(), host.size(), weight_bufs, err);
          if (!lw.mla.wk) return false;
          host.clear();
          for (uint32_t h = mla_h0; h < mla_h0 + mla_hl; ++h) {
            if (!append_rows(*kvb, h * per + qk, (h + 1u) * per, total_r, false, host, err)) return false;
          }
          lw.mla.wv = upload_vec(host.data(), host.size(), weight_bufs, err);
          if (!lw.mla.wv) return false;
        }
        {
          const auto* op = req_tensor(store, lp + "self_attn.o_proj.weight", err);
          if (!op) return false;
          host.clear();
          if (!append_cols(*op, mla_h0 * dv, (mla_h0 + mla_hl) * dv, false, host, err)) return false;
          if (!upload_dense_weight(host.data(), D, mla_hl * dv, lw.mla.o_proj, err)) return false;
        }
        // Indexer
        {
          const auto* iwk = req_tensor(store, lp + "self_attn.indexer.wk.weight", err);
          const auto* iwp = req_tensor(store, lp + "self_attn.indexer.weights_proj.weight", err);
          if (!iwk || !iwp) return false;
          host.clear();
          if (!append_rows(*iwk, 0, cfg.index_head_dim, cfg.index_head_dim, false, host, err)) return false;
          if (!append_rows(*iwp, 0, cfg.index_n_heads, cfg.index_n_heads, false, host, err)) return false;
          lw.mla.idx_kw = upload_vec(host.data(), host.size(), weight_bufs, err);
          if (!lw.mla.idx_kw) return false;
        }
        if (!load_whole(lp + "self_attn.indexer.wq_b.weight", false, lw.mla.idx_qb)) return false;
        if (!load_whole(lp + "self_attn.indexer.k_norm.weight", false, lw.mla.idx_ln_w)) return false;
        if (!load_whole(lp + "self_attn.indexer.k_norm.bias", false, lw.mla.idx_ln_b)) return false;
        if (!load_whole(lp + "self_attn.indexer.index_kpool_compress_gate", false, lw.mla.idx_gate)) return false;
        if (!load_whole(lp + "self_attn.indexer.index_kpool_compress_ape", false, lw.mla.idx_ape)) return false;
      }

      if (!lw.is_moe) {
        host.clear();
        const auto* tg = req_tensor(store, lp + "mlp.gate_proj.weight", err);
        const auto* tu = req_tensor(store, lp + "mlp.up_proj.weight", err);
        const auto* td = req_tensor(store, lp + "mlp.down_proj.weight", err);
        if (!tg || !tu || !td) return false;
        if (!append_rows(*tg, dense_i0, dense_i0 + dense_il, cfg.intermediate_size, false, host, err)) return false;
        if (!append_rows(*tu, dense_i0, dense_i0 + dense_il, cfg.intermediate_size, false, host, err)) return false;
        if (!upload_dense_weight(host.data(), 2u * dense_il, D, lw.dense_gu, err)) return false;
        host.clear();
        if (!append_cols(*td, dense_i0, dense_i0 + dense_il, false, host, err)) return false;
        if (!upload_dense_weight(host.data(), D, dense_il, lw.dense_down, err)) return false;
      } else {
        if (!load_whole(lp + "mlp.gate.weight", false, lw.router)) return false;
        if (!load_whole(lp + "mlp.gate.e_score_correction_bias", true, lw.bias)) return false;

        // Shared expert
        {
          host.clear();
          const auto* sg = req_tensor(store, lp + "mlp.shared_experts.gate_proj.weight", err);
          const auto* su = req_tensor(store, lp + "mlp.shared_experts.up_proj.weight", err);
          const auto* sd = req_tensor(store, lp + "mlp.shared_experts.down_proj.weight", err);
          if (!sg || !su || !sd) return false;
          if (!append_rows(*sg, sh_i0, sh_i0 + sh_il, sh_total, false, host, err)) return false;
          if (!append_rows(*su, sh_i0, sh_i0 + sh_il, sh_total, false, host, err)) return false;
          if (!upload_dense_weight(host.data(), 2u * sh_il, D, lw.shared_gu, err)) return false;
          host.clear();
          if (!append_cols(*sd, sh_i0, sh_i0 + sh_il, false, host, err)) return false;
          if (!upload_dense_weight(host.data(), D, sh_il, lw.shared_down, err)) return false;
        }

        // EXL3 routed experts (288 experts, mcg codebook)
        const uint32_t E = cfg.n_routed_experts;
        const uint32_t inter = cfg.moe_intermediate_size;
        lw.exl3.experts = E;
        lw.exl3.dims = D;
        lw.exl3.width = moe_il;
        lw.exl3.limit = cfg.swiglu_limit;
        lw.exl3.gu_k2_mask = 0;
        lw.exl3.down_k2_mask = 0;
        lw.exl3.shared_input = true;

        struct MatSpec {
          const char* name;
          uint32_t k, n;
          bool by_cols;
          uint64_t* ptrs_out;
          uint64_t* k2_out;
          uint64_t* suh_out;
          uint64_t* svh_out;
        };
        MatSpec specs[3] = {
            {"gate_proj", D, inter, true, &lw.exl3.gate_ptrs, &lw.exl3.gate_k2, &lw.exl3.suh_g, &lw.exl3.svh_g},
            {"up_proj", D, inter, true, &lw.exl3.up_ptrs, &lw.exl3.up_k2, &lw.exl3.suh_u, &lw.exl3.svh_u},
            {"down_proj", inter, D, false, &lw.exl3.down_ptrs, &lw.exl3.down_k2, &lw.exl3.suh_d, &lw.exl3.svh_d},
        };
        std::vector<int32_t> gate_k2_vec;
        std::vector<uint8_t> first_suh;
        for (int si = 0; si < 3; ++si) {
          const auto& sp = specs[si];
          const size_t kt = (sp.by_cols ? sp.k : moe_il) / 16u;
          const size_t nt = (sp.by_cols ? moe_il : sp.n) / 16u;
          std::vector<int32_t> k2s(E);
          std::vector<const bf::TensorView*> trs(E, nullptr);
          std::vector<size_t> expert_off(E + 1u, 0u);
          uint32_t mask = 0;
          for (uint32_t e = 0; e < E; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + "." + sp.name + ".";
            const auto* tr = req_tensor(store, ep + "trellis", err);
            if (!tr || tr->shape.size() != 3) {
              err = "bad trellis on " + ep + "trellis";
              return false;
            }
            const uint32_t h = static_cast<uint32_t>(tr->shape[2] / 8);
            k2s[e] = static_cast<int32_t>(h);
            if (h < 32u) mask |= (1u << h);
            trs[e] = tr;
            expert_off[e + 1u] = expert_off[e] + kt * nt * static_cast<size_t>(h) * 16u;
          }
          if (si == 0) {
            gate_k2_vec = k2s;
            lw.exl3.gu_k2_mask = mask;
          } else if (si == 1) {
            if (k2s != gate_k2_vec) lw.exl3.gu_k2_mask = 0;  // gate/up mismatch: fall back to grouped path
          } else {
            lw.exl3.down_k2_mask = mask;
          }
          host.resize(expert_off[E]);
          uint32_t n_thr = 8u;
          if (const char* lt = std::getenv("BF_GLM5_LOAD_THREADS")) {
            const int v = std::atoi(lt);
            if (v >= 1 && v <= 32) n_thr = static_cast<uint32_t>(v);
          }
          std::vector<std::thread> workers;
          workers.reserve(n_thr);
          for (uint32_t ti = 0; ti < n_thr; ++ti) {
            const uint32_t e0 = (E * ti) / n_thr;
            const uint32_t e1 = (E * (ti + 1u)) / n_thr;
            workers.emplace_back([&, e0, e1]() {
              for (uint32_t e = e0; e < e1; ++e) {
                const size_t tile = static_cast<size_t>(k2s[e]) * 16u;
                uint8_t* dst = host.data() + expert_off[e];
                if (sp.by_cols) {
                  const size_t row_bytes = (sp.n / 16u) * tile;
                  const size_t col_off = (moe_i0 / 16u) * tile;
                  const size_t copy_bytes = nt * tile;
                  for (size_t r = 0; r < kt; ++r) {
                    std::memcpy(dst + r * copy_bytes, trs[e]->data + r * row_bytes + col_off, copy_bytes);
                  }
                } else {
                  const size_t off = (moe_i0 / 16u) * nt * tile;
                  std::memcpy(dst, trs[e]->data + off, kt * nt * tile);
                }
              }
            });
          }
          for (auto& w : workers) w.join();
          const uint64_t base = upload_vec(host.data(), host.size(), weight_bufs, err);
          if (!base) return false;
          std::vector<uint64_t> ptrs(E);
          for (uint32_t e = 0; e < E; ++e) ptrs[e] = base + expert_off[e];
          *sp.ptrs_out = upload_vec(ptrs.data(), ptrs.size() * 8u, weight_bufs, err);
          *sp.k2_out = upload_vec(k2s.data(), k2s.size() * 4u, weight_bufs, err);
          if (!*sp.ptrs_out || !*sp.k2_out) return false;

          // suh (FP16)
          host.clear();
          const size_t suh_bytes = (sp.by_cols ? sp.k : moe_il) * 2u;
          host.resize(static_cast<size_t>(E) * suh_bytes);
          for (uint32_t e = 0; e < E; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + "." + sp.name + ".suh";
            const auto* t = req_tensor(store, ep, err);
            if (!t) return false;
            const size_t off = sp.by_cols ? 0u : (moe_i0 * 2u);
            if (sp.by_cols) {
              if (first_suh.empty()) {
                first_suh.assign(t->data + off, t->data + off + suh_bytes);
              } else if (lw.exl3.shared_input &&
                         std::memcmp(first_suh.data(), t->data + off, suh_bytes) != 0) {
                lw.exl3.shared_input = false;
              }
            }
            std::memcpy(host.data() + e * suh_bytes, t->data + off, suh_bytes);
          }
          *sp.suh_out = upload_vec(host.data(), host.size(), weight_bufs, err);
          if (!*sp.suh_out) return false;

          // svh (FP16)
          host.clear();
          const size_t svh_bytes = (sp.by_cols ? moe_il : sp.n) * 2u;
          host.resize(static_cast<size_t>(E) * svh_bytes);
          for (uint32_t e = 0; e < E; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + "." + sp.name + ".svh";
            const auto* t = req_tensor(store, ep, err);
            if (!t) return false;
            const size_t off = sp.by_cols ? (moe_i0 * 2u) : 0u;
            std::memcpy(host.data() + e * svh_bytes, t->data + off, svh_bytes);
          }
          *sp.svh_out = upload_vec(host.data(), host.size(), weight_bufs, err);
          if (!*sp.svh_out) return false;
        }
      }
      const bool drop_every_layer = (std::getenv("BF_GLM5_LOAD_THREADS") != nullptr);
      if (drop_every_layer || (i + 1u) % 9u == 0u || i + 1u == cfg.num_hidden_layers) {
        for (const auto& sh : store.mapped_shards()) {
          if (sh.base && sh.len) ::madvise(const_cast<void*>(sh.base), sh.len, MADV_DONTNEED);
        }
      }
      if ((i + 1u) % 9u == 0u || i + 1u == cfg.num_hidden_layers) {
        std::cerr << "[glm5 rank " << opts.rank << "] loaded layer " << (i + 1u) << "/" << cfg.num_hidden_layers << "\n";
      }
    }

    quant_stage_buf.free();
    if (opts.w8a16_dense && w8a16_bf16_bytes > w8a16_quant_bytes) {
      const double bf_gib = static_cast<double>(w8a16_bf16_bytes) / (1024.0 * 1024.0 * 1024.0);
      const double q_gib = static_cast<double>(w8a16_quant_bytes) / (1024.0 * 1024.0 * 1024.0);
      const double saved_gib = bf_gib - q_gib;
      std::cerr << "[glm5 rank " << opts.rank << "] W8A16 dense weights: "
                << bf_gib << " GiB BF16 -> " << q_gib << " GiB INT8 (saved "
                << saved_gib << " GiB UMA)\n";
    }

    // Allocate persistent KV + KDA state arena
    {
      const uint32_t kn = kda_hl * cfg.kda_head_dim;
      rec_layer_bytes = static_cast<size_t>(kda_hl) * cfg.kda_head_dim * cfg.kda_head_dim * 4u;
      const uint32_t pk_rows = opts.max_ctx / cfg.index_kpool + 2u;
      std::vector<size_t> sz = {
          4u,                                                              // pos_dev
          static_cast<size_t>(num_kda) * 3u * 3u * kn * 2u,                // st_conv
          static_cast<size_t>(num_kda) * rec_layer_bytes,                  // st_rec[0]
          static_cast<size_t>(num_kda) * rec_layer_bytes,                  // st_rec[1]
          static_cast<size_t>(num_kda) * kWindowRows * p_stride * 2u,      // st_proj
          static_cast<size_t>(num_kda) * kWindowRows * kn * 4u,            // st_save_k
          static_cast<size_t>(num_kda) * kWindowRows * kn * 2u,            // st_save_v
          static_cast<size_t>(num_kda) * kWindowRows * kn * 4u,            // st_save_g
          static_cast<size_t>(num_kda) * kWindowRows * kda_hl * 4u,        // st_save_b
      };
      const size_t lc_bytes = opts.fp8_kv ? (static_cast<size_t>(opts.max_ctx) * cfg.kv_lora_rank)
                                          : (static_cast<size_t>(opts.max_ctx) * cfg.kv_lora_rank * 2u);
      const size_t ls_bytes = opts.fp8_kv ? (static_cast<size_t>(opts.max_ctx) * 4u) : 0u;
      const size_t ik_bytes = static_cast<size_t>(kIndexRingRows) * cfg.index_head_dim * 2u;
      const size_t pk_bytes = static_cast<size_t>(pk_rows) * cfg.index_head_dim * 2u;
      for (uint32_t j = 0; j < num_mla; ++j) {
        sz.push_back(lc_bytes);
        sz.push_back(ls_bytes);
        sz.push_back(ik_bytes);
        sz.push_back(ik_bytes);
        sz.push_back(pk_bytes);
      }
      size_t total = 0;
      for (size_t s : sz) total += align256(s);
      if (!state_arena.alloc(total, err) || !state_arena.zero(stream, err)) return false;
      size_t at = 0;
      auto take = [&](size_t idx) -> uint64_t {
        if (sz[idx] == 0) return 0;
        const uint64_t p = state_arena.ptr + at;
        at += align256(sz[idx]);
        return p;
      };
      size_t k = 0;
      pos_dev = take(k++);
      st_conv = take(k++);
      st_rec[0] = take(k++);
      st_rec[1] = take(k++);
      st_proj = take(k++);
      st_save_k = take(k++);
      st_save_v = take(k++);
      st_save_g = take(k++);
      st_save_b = take(k++);
      caches.resize(num_mla);
      for (uint32_t j = 0; j < num_mla; ++j) {
        caches[j].lc = take(k++);
        caches[j].ls = take(k++);
        caches[j].ik = take(k++);
        caches[j].ig = take(k++);
        caches[j].pk = take(k++);
        caches[j].pk_rows = pk_rows;
      }
      std::cerr << "[glm5 rank " << opts.rank << "] state arena = "
                << (static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0))
                << " GiB (max_ctx=" << opts.max_ctx << ", fp8_kv=" << (opts.fp8_kv ? 1 : 0) << ")\n";
    }

    // Allocate scratch arena
    {
      const uint32_t kn = kda_hl * cfg.kda_head_dim;
      const uint32_t slots = cfg.num_experts_per_tok + 1u;
      const uint32_t kw = cfg.key_width();
      const uint32_t part_rows = std::min<uint32_t>(max_rows, 256u);
      nch_max = cdiv_u32(std::min<uint32_t>(opts.max_ctx, kDenseReach) + part_rows, 512u);
      const uint32_t partial_rows = std::max<uint32_t>(nch_max * part_rows, cdiv_u32(kw, 512u) * max_rows);
      const uint32_t np_max = opts.max_ctx / cfg.index_kpool;
      const size_t exl3_sb = exl3_moe_scratch_bytes(max_rows, cfg.num_experts_per_tok,
                                                    cfg.n_routed_experts, D, moe_il);
      const size_t bits_bytes = static_cast<size_t>(std::min<uint32_t>(max_rows, 48u)) * 2u * cdiv_u32(np_max, 32u) * 4u;
      size_t dq_elems = 0;
      if (opts.w8a16_dense) {
        dq_elems = std::max<size_t>(dq_elems, static_cast<size_t>(p_stride) * D);
        dq_elems = std::max<size_t>(dq_elems, static_cast<size_t>(D) * kn);
        dq_elems = std::max<size_t>(dq_elems, static_cast<size_t>(cfg.q_lora_rank + cfg.kv_lora_rank) * D);
        dq_elems = std::max<size_t>(dq_elems, static_cast<size_t>(mla_hl) * cfg.qk_nope_head_dim * cfg.q_lora_rank);
        dq_elems = std::max<size_t>(dq_elems, static_cast<size_t>(D) * mla_hl * cfg.v_head_dim);
        dq_elems = std::max<size_t>(dq_elems, static_cast<size_t>(2u) * dense_il * D);
        dq_elems = std::max<size_t>(dq_elems, static_cast<size_t>(D) * dense_il);
        dq_elems = std::max<size_t>(dq_elems, static_cast<size_t>(2u) * sh_il * D);
        dq_elems = std::max<size_t>(dq_elems, static_cast<size_t>(D) * sh_il);
      }
      dequant_max_elems = dq_elems;
      std::vector<size_t> sz = {
          static_cast<size_t>(max_rows) * 4u,                                            // b_ids
          static_cast<size_t>(max_rows) * cfg.hc_mult * D * 2u,                          // b_x
          static_cast<size_t>(max_rows) * D * 2u,                                        // b_normed
          static_cast<size_t>(max_rows) * (std::max(D, dense_il) / 64u) * 4u,            // b_xs
          static_cast<size_t>(max_rows) * cfg.hc_mult * 4u,                              // b_post
          static_cast<size_t>(max_rows) * cfg.hc_mult * cfg.hc_mult * 4u,                // b_comb
          static_cast<size_t>(max_rows) * 16u * 32u * 4u,                                // b_hcpart
          static_cast<size_t>(max_rows) * D * 4u,                                        // b_own
          static_cast<size_t>(opts.world) * max_rows * D * 4u,                           // b_gathered
          static_cast<size_t>(max_rows) * p_stride * 2u,                                 // b_kproj
          static_cast<size_t>(max_rows) * kn * 2u,                                       // b_ka
          static_cast<size_t>(max_rows) * kn * 2u,                                       // b_kg
          static_cast<size_t>(max_rows) * kn * 2u,                                       // b_kda_out
          static_cast<size_t>(max_rows) * kn * 4u,                                       // b_kda_k
          static_cast<size_t>(max_rows) * kn * 2u,                                       // b_kda_v
          static_cast<size_t>(max_rows) * kn * 4u,                                       // b_kda_g
          static_cast<size_t>(max_rows) * kda_hl * 4u,                                   // b_kda_b
          static_cast<size_t>(max_rows) * kn * 4u,                                       // b_kda_qtmp
          static_cast<size_t>(max_rows) * kn * 2u,                                       // b_kda_ytmp
          static_cast<size_t>(max_rows) * (cfg.q_lora_rank + cfg.kv_lora_rank) * 2u,     // b_dp
          static_cast<size_t>(max_rows) * cfg.q_lora_rank * 2u,                          // b_qr
          static_cast<size_t>(max_rows) * cfg.kv_lora_rank * 2u,                         // b_lat
          static_cast<size_t>(max_rows) * mla_hl * cfg.qk_nope_head_dim * 2u,            // b_q
          static_cast<size_t>(max_rows) * (cfg.index_head_dim + cfg.index_n_heads) * 2u, // b_ikr
          static_cast<size_t>(max_rows) * cfg.index_head_dim * 4u,                       // b_igr
          8ull * max_rows * std::max<uint32_t>(cfg.n_routed_experts, cfg.index_head_dim) * 4u, // b_router_part
          static_cast<size_t>(max_rows) * mla_hl * cfg.kv_lora_rank * 2u,                // b_qa
          static_cast<size_t>(max_rows) * mla_hl * cfg.kv_lora_rank * 2u,                // b_ol
          static_cast<size_t>(max_rows) * mla_hl * cfg.v_head_dim * 2u,                  // b_vn
          static_cast<size_t>(max_rows) * cfg.index_n_heads * cfg.index_head_dim * 2u,   // b_qi
          static_cast<size_t>(partial_rows) * mla_hl * cfg.kv_lora_rank * 4u,            // b_po
          static_cast<size_t>(partial_rows) * mla_hl * 4u,                               // b_pm
          static_cast<size_t>(partial_rows) * mla_hl * 4u,                               // b_pl
          4u,                                                                            // b_dummy
          static_cast<size_t>(std::min<uint32_t>(max_rows, 256u)) * np_max * 4u,         // b_sel_scores
          bits_bytes,                                                                    // b_sel_bits
          static_cast<size_t>(max_rows) * cfg.topk_pools() * 8u,                         // b_sel_pools
          4u,                                                                            // b_sel_at
          static_cast<size_t>(max_rows) * kw * 4u,                                       // b_tokens
          static_cast<size_t>(max_rows) * 4u,                                            // b_counts
          static_cast<size_t>(max_rows) * 2u * dense_il * 2u,                            // b_dense_gu
          static_cast<size_t>(max_rows) * dense_il * 2u,                                 // b_dense_act
          static_cast<size_t>(max_rows) * cfg.n_routed_experts * 4u,                     // b_mlog
          static_cast<size_t>(max_rows) * slots * 4u,                                    // b_pick
          static_cast<size_t>(max_rows) * cfg.num_experts_per_tok * 4u,                  // b_flat_pick
          static_cast<size_t>(max_rows) * slots * 4u,                                    // b_wts
          exl3_sb,                                                                       // b_exl3_scratch
          static_cast<size_t>(max_rows) * cfg.num_experts_per_tok * D * 4u,              // b_ey
          static_cast<size_t>(max_rows) * 2u * sh_il * 2u,                               // b_sgu
          static_cast<size_t>(max_rows) * sh_il * 2u,                                    // b_sact
          static_cast<size_t>(max_rows) * D * 4u,                                        // b_sy
          static_cast<size_t>(max_rows) * D * 2u,                                        // b_hidden
          static_cast<size_t>(max_rows) * D * 2u,                                        // b_fnormed
          static_cast<size_t>(kWindowRows) * vl * 2u,                                    // b_logits
          static_cast<size_t>(max_rows) * 2u * 4u,                                       // b_top1
          dq_elems * 2u,                                                                 // b_dequant (prefill W8A16 unpack)
      };
      size_t total = 0;
      for (size_t s : sz) total += align256(s);
      if (!scratch_arena.alloc(total, err) || !scratch_arena.zero(stream, err)) return false;
      size_t at = 0;
      auto take = [&](size_t idx) -> uint64_t {
        if (sz[idx] == 0) return 0;
        const uint64_t p = scratch_arena.ptr + at;
        at += align256(sz[idx]);
        return p;
      };
      size_t k = 0;
      b_ids = take(k++);
      b_x = take(k++);
      b_normed = take(k++);
      b_xs = take(k++);
      b_post = take(k++);
      b_comb = take(k++);
      b_hcpart = take(k++);
      b_own = take(k++);
      b_gathered = take(k++);
      b_kproj = take(k++);
      b_ka = take(k++);
      b_kg = take(k++);
      b_kda_out = take(k++);
      b_kda_k = take(k++);
      b_kda_v = take(k++);
      b_kda_g = take(k++);
      b_kda_b = take(k++);
      b_kda_qtmp = take(k++);
      b_kda_ytmp = take(k++);
      b_dp = take(k++);
      b_qr = take(k++);
      b_lat = take(k++);
      b_q = take(k++);
      b_ikr = take(k++);
      b_igr = take(k++);
      b_router_part = take(k++);
      b_qa = take(k++);
      b_ol = take(k++);
      b_vn = take(k++);
      b_qi = take(k++);
      b_po = take(k++);
      b_pm = take(k++);
      b_pl = take(k++);
      b_dummy = take(k++);
      b_sel_scores = take(k++);
      b_sel_bits = take(k++);
      b_sel_pools = take(k++);
      b_sel_at = take(k++);
      b_tokens = take(k++);
      b_counts = take(k++);
      b_dense_gu = take(k++);
      b_dense_act = take(k++);
      b_mlog = take(k++);
      b_pick = take(k++);
      b_flat_pick = take(k++);
      b_wts = take(k++);
      b_exl3_scratch = take(k++);
      b_ey = take(k++);
      b_sgu = take(k++);
      b_sact = take(k++);
      b_sy = take(k++);
      b_hidden = take(k++);
      b_fnormed = take(k++);
      b_logits = take(k++);
      b_top1 = take(k++);
      b_dequant = take(k++);
      std::cerr << "[glm5 rank " << opts.rank << "] scratch arena = "
                << (static_cast<double>(total) / (1024.0 * 1024.0)) << " MiB\n";
    }

    if (!opts.drafter_dir.empty() && opts.spec_mode != "none" && opts.spec_mode != "copy") {
      if (!load_dflash(opts.drafter_dir, err)) return false;
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "cudaStreamSynchronize after load failed";
      return false;
    }
    if (opts.world > 1u && !link.barrier(err)) return false;
    prefix_cache.set_max_checkpoints(bf::auto_kv_checkpoint_slots(bf::detect_host_ram_bytes()));
    loaded = true;
    return true;
  }

  bool reset_state(std::string& err) {
    const uint32_t kn = kda_hl * cfg.kda_head_dim;
    const size_t kda_bytes = static_cast<size_t>(num_kda) * 3u * 3u * kn * 2u;
    if (cudaMemsetAsync(reinterpret_cast<void*>(st_conv), 0, kda_bytes, stream) != cudaSuccess ||
        cudaMemsetAsync(reinterpret_cast<void*>(st_rec[0]), 0, num_kda * rec_layer_bytes, stream) != cudaSuccess ||
        cudaMemsetAsync(reinterpret_cast<void*>(st_rec[1]), 0, num_kda * rec_layer_bytes, stream) != cudaSuccess) {
      err = "reset_state memset failed";
      return false;
    }
    cur_pos = 0;
    cur_parity = 0;
    *h_pos = 0;
    if (cudaMemcpyAsync(reinterpret_cast<void*>(pos_dev), h_pos, 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      err = "reset_state pos upload failed";
      return false;
    }
    df.ring_from = 0;
    return true;
  }

  bool save_prefix_checkpoint(uint32_t slot, uint32_t pos, bool save_df, std::string& err) {
    auto& ckpt = prefix_cache.upsert_checkpoint(slot, pos, save_df && df.loaded, 0);
    auto& p = ckpt.payload;
    const uint32_t kn = kda_hl * cfg.kda_head_dim;
    const size_t conv_bytes = static_cast<size_t>(num_kda) * 3u * 3u * kn * 2u;
    const size_t rec_bytes = static_cast<size_t>(num_kda) * rec_layer_bytes;
    p.st_conv.resize(conv_bytes);
    p.st_rec.resize(rec_bytes);
    if (conv_bytes > 0 &&
        cudaMemcpyAsync(p.st_conv.data(), reinterpret_cast<const void*>(st_conv), conv_bytes,
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
      err = "glm5 save_prefix_checkpoint st_conv D2H failed";
      return false;
    }
    if (rec_bytes > 0 &&
        cudaMemcpyAsync(p.st_rec.data(), reinterpret_cast<const void*>(st_rec[cur_parity]), rec_bytes,
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
      err = "glm5 save_prefix_checkpoint st_rec D2H failed";
      return false;
    }

    // Save partial-pool rows of (ik, ig) so tf_glm_pool_keys stays bit-exact at non-aligned positions.
    const uint32_t kpool = std::max<uint32_t>(1u, cfg.index_kpool);
    p.idx_tail_rows = pos % kpool;
    p.idx_tail_start = pos - p.idx_tail_rows;
    const size_t row_bytes = static_cast<size_t>(cfg.index_head_dim) * 2u;
    const size_t slice_bytes = static_cast<size_t>(p.idx_tail_rows) * row_bytes;
    p.idx_tail.resize(static_cast<size_t>(num_mla) * 2u * slice_bytes);
    if (slice_bytes > 0) {
      const size_t ring_off = static_cast<size_t>(p.idx_tail_start & (kIndexRingRows - 1u)) * row_bytes;
      for (uint32_t j = 0; j < num_mla; ++j) {
        uint8_t* dst_ik = p.idx_tail.data() + (static_cast<size_t>(j) * 2u + 0u) * slice_bytes;
        uint8_t* dst_ig = p.idx_tail.data() + (static_cast<size_t>(j) * 2u + 1u) * slice_bytes;
        if (cudaMemcpyAsync(dst_ik, reinterpret_cast<const void*>(caches[j].ik + ring_off), slice_bytes,
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(dst_ig, reinterpret_cast<const void*>(caches[j].ig + ring_off), slice_bytes,
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          err = "glm5 save_prefix_checkpoint ik/ig D2H failed";
          return false;
        }
      }
    }

    if (save_df && df.loaded && df.ring_buf.ptr && df.ring_buf.bytes > 0) {
      p.df_ring.resize(df.ring_buf.bytes);
      p.df_ring_from = df.ring_from;
      if (cudaMemcpyAsync(p.df_ring.data(), reinterpret_cast<const void*>(df.ring_buf.ptr),
                          df.ring_buf.bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "glm5 save_prefix_checkpoint df.ring_buf D2H failed";
        return false;
      }
    } else {
      p.df_ring.clear();
      p.df_ring_from = 0;
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "glm5 save_prefix_checkpoint sync failed";
      return false;
    }
    return true;
  }

  bool restore_prefix_checkpoint(uint32_t slot, bool restore_df, std::string& err) {
    const auto* ckpt = prefix_cache.find_slot(slot);
    if (!ckpt) {
      err = "glm5 missing prefix checkpoint slot";
      return false;
    }
    const auto& p = ckpt->payload;
    if (!p.st_conv.empty() &&
        cudaMemcpyAsync(reinterpret_cast<void*>(st_conv), p.st_conv.data(), p.st_conv.size(),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      err = "glm5 restore_prefix_checkpoint st_conv H2D failed";
      return false;
    }
    if (!p.st_rec.empty() &&
        cudaMemcpyAsync(reinterpret_cast<void*>(st_rec[0]), p.st_rec.data(), p.st_rec.size(),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      err = "glm5 restore_prefix_checkpoint st_rec H2D failed";
      return false;
    }
    const size_t row_bytes = static_cast<size_t>(cfg.index_head_dim) * 2u;
    const size_t slice_bytes = static_cast<size_t>(p.idx_tail_rows) * row_bytes;
    if (slice_bytes > 0) {
      const size_t ring_off = static_cast<size_t>(p.idx_tail_start & (kIndexRingRows - 1u)) * row_bytes;
      for (uint32_t j = 0; j < num_mla; ++j) {
        const uint8_t* src_ik = p.idx_tail.data() + (static_cast<size_t>(j) * 2u + 0u) * slice_bytes;
        const uint8_t* src_ig = p.idx_tail.data() + (static_cast<size_t>(j) * 2u + 1u) * slice_bytes;
        if (cudaMemcpyAsync(reinterpret_cast<void*>(caches[j].ik + ring_off), src_ik, slice_bytes,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(reinterpret_cast<void*>(caches[j].ig + ring_off), src_ig, slice_bytes,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
          err = "glm5 restore_prefix_checkpoint ik/ig H2D failed";
          return false;
        }
      }
    }
    if (restore_df && ckpt->drafter_valid && df.loaded && df.ring_buf.ptr &&
        p.df_ring.size() == df.ring_buf.bytes) {
      if (cudaMemcpyAsync(reinterpret_cast<void*>(df.ring_buf.ptr), p.df_ring.data(),
                          p.df_ring.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "glm5 restore_prefix_checkpoint df.ring_buf H2D failed";
        return false;
      }
      df.ring_from = p.df_ring_from;
    } else {
      df.ring_from = static_cast<int64_t>(ckpt->pos);
    }

    cur_pos = static_cast<uint32_t>(ckpt->pos);
    cur_parity = 0;
    *h_pos = static_cast<int32_t>(cur_pos);
    if (cudaMemcpyAsync(reinterpret_cast<void*>(pos_dev), h_pos, 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "glm5 restore_prefix_checkpoint pos/sync failed";
      return false;
    }
    return true;
  }

  // Enqueue full target forward pass for `rows` tokens already in `b_ids` at `pos_dev` (`host_pos`).
  // If `head_rows > 0`, computes `lm_head` + `top1` for the last `head_rows` rows (1 for prefill, `rows` for decode).
  // If `taps_out != 0`, taps layers {5, 14, 24, 33, 42} into `taps_out` ([rows, 5*D] BF16).
  bool enqueue_target_forward(uint32_t rows, uint32_t host_pos, bool is_prefill,
                              uint32_t head_rows, uint64_t taps_out, std::string& err,
                              uint16_t* dump_layer_bf16 = nullptr) {
    const uint32_t D = cfg.hidden_size;
    const uint32_t kn = kda_hl * cfg.kda_head_dim;
    const uint32_t fa = 3u * kn;
    const uint32_t kw_width = cfg.key_width();
    const uint32_t slots = cfg.num_experts_per_tok + 1u;
    const float mla_scale = 1.0f / std::sqrt(static_cast<float>(cfg.qk_nope_head_dim));
    const uint32_t nch = std::min<uint32_t>(cdiv_u32(host_pos + rows, 512u), nch_max);
    const bool has_dense = (host_pos < kw_width);
    const bool has_sparse = (host_pos + rows - 1u >= kw_width);
    const uint32_t dense_rows = has_dense ? std::min<uint32_t>(rows, kw_width - host_pos) : 0u;
    const uint32_t np_max = opts.max_ctx / cfg.index_kpool;
    const bool overlap_comm = is_prefill && (opts.world > 1u) && (rows >= 128u) && (comm_stream != nullptr);

    launch_embed_b16(b_ids, embed, b_x, rows, D, cfg.hc_mult, stream);

    for (uint32_t j = 0; j < cfg.num_hidden_layers; ++j) {
      const auto& l = layers[j];
      // 1. Pre-mixer HC + RMSNorm
      launch_hc_pre(b_x, l.attn_hc.fn_w, l.attn_hc.base, l.attn_hc.scale, l.in_norm,
                    b_normed, b_xs, b_post, b_comb, b_hcpart,
                    cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, rows, D, cfg.hc_mult, stream);

      // 2. Mixer (KDA or MLA/DSA) -> b_own FP32 [rows, D] + All-gather + HC post
      bool mixer_hc_done = false;
      if (!l.is_mla) {
        const uint32_t li = l.kda_idx;
        const uint64_t p_buf = is_prefill ? b_kproj : (st_proj + static_cast<uint64_t>(li) * kWindowRows * p_stride * 2u);
        if (!dense_mm(b_normed, D, l.kda.proj, p_buf, rows, false, err)) return false;
        if (!dense_mm(p_buf + static_cast<uint64_t>(fa) * 2u, p_stride, l.kda.fb, b_ka, rows, false, err)) return false;
        if (!dense_mm(p_buf + static_cast<uint64_t>(fa + cfg.kda_head_dim) * 2u, p_stride, l.kda.gb, b_kg, rows, false, err)) return false;

        const uint64_t conv_li = st_conv + static_cast<uint64_t>(li) * 3u * 3u * kn * 2u;
        const uint64_t rec_in = st_rec[cur_parity] + static_cast<uint64_t>(li) * rec_layer_bytes;
        const uint64_t rec_out = st_rec[1u - cur_parity] + static_cast<uint64_t>(li) * rec_layer_bytes;
        const uint64_t kv_off = static_cast<uint64_t>(li) * kWindowRows * kn;
        const uint64_t ks = is_prefill ? b_kda_k : (st_save_k + kv_off * 4u);
        const uint64_t vs = is_prefill ? b_kda_v : (st_save_v + kv_off * 2u);
        const uint64_t gs = is_prefill ? b_kda_g : (st_save_g + kv_off * 4u);
        const uint64_t bs = is_prefill ? b_kda_b : (st_save_b + static_cast<uint64_t>(li) * kWindowRows * kda_hl * 4u);
        const bool wide = !is_prefill || (rows >= 16u);
        launch_kda_chain(kda_hl, p_buf, p_stride, fa + 2u * cfg.kda_head_dim,
                         b_ka, kn, b_kg, kn, conv_li, l.kda.conv_w, rec_in,
                         l.kda.a_log, l.kda.dt_bias, l.kda.norm_w,
                         cfg.rms_norm_eps, cfg.kda_gate_lower_bound, rows,
                         b_kda_out, rec_out, ks, vs, gs, bs, wide, b_kda_qtmp, b_kda_ytmp, stream);
        if (is_prefill) {
          launch_conv_shift(conv_li, p_buf, rows, rows * p_stride, p_stride, 1u, 3u * kn, stream);
        }
        if (overlap_comm) {
          if (!prefill_proj_gather_hc(b_kda_out, kn, l.kda.o_proj, rows, err)) return false;
          mixer_hc_done = true;
        } else {
          if (!dense_mm(b_kda_out, kn, l.kda.o_proj, b_own, rows, true, err)) return false;
        }
      } else {
        const uint32_t di = l.mla_idx;
        const auto& c = caches[di];
        const uint32_t proj_w = cfg.q_lora_rank + cfg.kv_lora_rank;
        const uint32_t kw_rows = cfg.index_head_dim + cfg.index_n_heads;
        if (!dense_mm(b_normed, D, l.mla.proj, b_dp, rows, false, err)) return false;
        launch_rmsnorm(b_dp, proj_w, l.mla.q_norm, b_qr, cfg.q_lora_rank, 0, cfg.rms_norm_eps, rows, cfg.q_lora_rank, stream);
        launch_rmsnorm(b_dp + static_cast<uint64_t>(cfg.q_lora_rank) * 2u, proj_w, l.mla.kv_norm,
                       b_lat, cfg.kv_lora_rank, 0, cfg.rms_norm_eps, rows, cfg.kv_lora_rank, stream);
        if (!dense_mm(b_qr, cfg.q_lora_rank, l.mla.q_b, b_q, rows, false, err)) return false;
        if (!gemm_bf16(b_normed, D, l.mla.idx_kw, b_ikr, rows, kw_rows, D, false, err)) return false;
        launch_router(b_normed, D, l.mla.idx_gate, b_igr, b_router_part, rows, D, cfg.index_head_dim, stream);
        launch_absorb_q(b_q, l.mla.wk, b_qa, rows, mla_hl, stream);
        if (has_sparse) {
          if (!gemm_bf16(b_qr, cfg.q_lora_rank, l.mla.idx_qb, b_qi, rows, cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank, false, err)) return false;
        }
        launch_lat_write(b_lat, cfg.kv_lora_rank, c.lc, c.ls, pos_dev, rows, cfg.kv_lora_rank, stream);
        launch_index_update(b_ikr, kw_rows, b_igr, l.mla.idx_ln_w, l.mla.idx_ln_b, l.mla.idx_ape,
                            c.ik, c.ig, c.pk, pos_dev, rows, cfg.index_kpool, stream);
        if (has_dense) {
          for (uint32_t r0 = 0; r0 < dense_rows; r0 += 256u) {
            const uint32_t dn = std::min<uint32_t>(256u, dense_rows - r0);
            uint64_t at = pos_dev;
            if (r0 > 0u) {
              launch_add_i32(pos_dev, static_cast<int32_t>(r0), b_sel_at, stream);
              at = b_sel_at;
            }
            const uint32_t dnch = std::min<uint32_t>(cdiv_u32(host_pos + r0 + dn, 512u), nch_max);
            const uint64_t qa_off = static_cast<uint64_t>(r0) * mla_hl * cfg.kv_lora_rank * 2u;
            launch_dense_attn(b_qa + qa_off, c.lc, c.ls, at, b_po, b_pm, b_pl,
                              b_ol + qa_off, b_dummy, dn, mla_hl, dnch, mla_scale, stream);
          }
        }
        if (has_sparse) {
          launch_select_tokens(b_qi, b_ikr + static_cast<uint64_t>(cfg.index_head_dim) * 2u, kw_rows,
                               c.pk, pos_dev, host_pos, rows, cfg.index_n_heads, cfg.index_head_dim,
                               cfg.index_kpool, cfg.topk_pools(), np_max,
                               b_sel_scores, is_prefill ? 0u : b_sel_bits, b_sel_pools,
                               b_sel_at, b_tokens, b_counts, stream);
          launch_sparse_attn(b_qa, c.lc, c.ls, b_tokens, b_counts, kw_width,
                             b_po, b_pm, b_pl, b_ol, rows, mla_hl, mla_scale, stream);
        }
        launch_expand_v(b_ol, l.mla.wv, b_vn, rows, mla_hl, stream);
        if (overlap_comm) {
          if (!prefill_proj_gather_hc(b_vn, mla_hl * cfg.v_head_dim, l.mla.o_proj, rows, err)) return false;
          mixer_hc_done = true;
        } else {
          if (!dense_mm(b_vn, mla_hl * cfg.v_head_dim, l.mla.o_proj, b_own, rows, true, err)) return false;
        }
      }

      // 3. All-gather mixer partial + HC post (skipped if already completed via prefill overlap)
      if (!mixer_hc_done) {
        if (!all_gather_f32(b_own, b_gathered, static_cast<size_t>(rows) * D, err)) return false;
        launch_hc_post(b_x, b_x, b_gathered, b_post, b_comb, rows, D, opts.world, stream);
      }

      // 4. Pre-FFN HC + RMSNorm
      launch_hc_pre(b_x, l.ffn_hc.fn_w, l.ffn_hc.base, l.ffn_hc.scale, l.post_norm,
                    b_normed, b_xs, b_post, b_comb, b_hcpart,
                    cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, rows, D, cfg.hc_mult, stream);

      // 5. FFN (dense or EXL3 MoE + shared) -> b_own FP32 [rows, D] + All-gather + HC post
      bool ffn_hc_done = false;
      if (!l.is_moe) {
        if (!dense_mm(b_normed, D, l.dense_gu, b_dense_gu, rows, false, err)) return false;
        launch_swiglu(b_dense_gu, b_dense_act, b_xs, cfg.swiglu_limit, rows, dense_il, stream);
        if (overlap_comm) {
          if (!prefill_proj_gather_hc(b_dense_act, dense_il, l.dense_down, rows, err)) return false;
          ffn_hc_done = true;
        } else {
          if (!dense_mm(b_dense_act, dense_il, l.dense_down, b_own, rows, true, err)) return false;
        }
      } else {
        launch_router(b_normed, D, l.router, b_mlog, b_router_part, rows, D, cfg.n_routed_experts, stream);
        launch_topk(b_mlog, l.bias, b_pick, b_wts, cfg.routed_scaling_factor,
                    rows, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.norm_topk_prob,
                    b_flat_pick, stream);
        launch_exl3_moe_slots(l.exl3, b_normed, D, b_flat_pick, rows, cfg.num_experts_per_tok,
                              b_exl3_scratch, b_ey, stream);
        if (!dense_mm(b_normed, D, l.shared_gu, b_sgu, rows, false, err)) return false;
        launch_swiglu(b_sgu, b_sact, b_xs, cfg.swiglu_limit, rows, sh_il, stream);
        if (overlap_comm) {
          if (!prefill_moe_tail_gather_hc(l.shared_down, rows, err)) return false;
          ffn_hc_done = true;
        } else {
          if (!dense_mm(b_sact, sh_il, l.shared_down, b_sy, rows, true, err)) return false;
          launch_combine_tail(b_ey, b_sy, b_wts, b_own, rows, D, slots, stream);
        }
      }

      // 6. All-gather FFN partial + HC post
      if (!ffn_hc_done) {
        if (!all_gather_f32(b_own, b_gathered, static_cast<size_t>(rows) * D, err)) return false;
        launch_hc_post(b_x, b_x, b_gathered, b_post, b_comb, rows, D, opts.world, stream);
      }

      if (dump_layer_bf16 != nullptr && head_rows > 0u) {
        launch_stream_mean(b_x, b_hidden, rows, D, cfg.hc_mult, stream);
        const uint64_t last_off = static_cast<uint64_t>(rows - 1u) * D * 2u;
        if (cudaMemcpyAsync(dump_layer_bf16 + static_cast<size_t>(j) * D,
                            reinterpret_cast<const void*>(b_hidden + last_off),
                            static_cast<size_t>(D) * 2u, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          err = "dump_layer_bf16 D2H failed";
          return false;
        }
      }

      // 7. DFlash2 tap capture
      if (taps_out != 0) {
        const int32_t slot = tap_slot_for(j);
        if (slot >= 0) {
          launch_df_tap(b_x, taps_out, slot, rows, stream);
        }
      }
    }

    // 8. Final stream mean + norm + head + local top-1
    launch_stream_mean(b_x, b_hidden, rows, D, cfg.hc_mult, stream);
    launch_rmsnorm(b_hidden, D, final_norm, b_fnormed, D, 0, cfg.rms_norm_eps, rows, D, stream);
    if (head_rows > 0) {
      const uint32_t first = rows - head_rows;
      if (!dense_mm(b_fnormed + static_cast<uint64_t>(first) * D * 2u, D, lm_head, b_logits,
                    head_rows, false, err)) return false;
      launch_top1_bf16(b_logits, head_rows, vl, v0, b_top1, stream);
    }
    return true;
  }

  // Run target decode/verify step (rows <= 8) with CUDA Graph caching when eligible.
  bool run_target_step(const int32_t* tok_ids, uint32_t rows, bool with_taps, std::string& err) {
    for (uint32_t i = 0; i < rows; ++i) h_ids[i] = tok_ids[i];
    *h_pos = static_cast<int32_t>(cur_pos);
    if (cudaMemcpyAsync(reinterpret_cast<void*>(b_ids), h_ids, rows * 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(reinterpret_cast<void*>(pos_dev), h_pos, 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      err = "upload ids/pos failed";
      return false;
    }

    const uint32_t kw = cfg.key_width();
    const bool pure_dense = (cur_pos + rows - 1u < kw);
    const bool pure_sparse = (cur_pos >= kw);
    const uint64_t taps_out = (with_taps && df.loaded) ? df.taps_step : 0u;

    const bool can_graph = opts.use_graphs && (pure_dense || pure_sparse) && (rows <= kWindowRows);
    if (!can_graph) {
      return enqueue_target_forward(rows, cur_pos, false, rows, taps_out, err);
    }

    GraphKey key{};
    key.rows = rows;
    key.parity = cur_parity;
    key.mode = pure_sparse ? 1u : 0u;
    key.with_taps = (taps_out != 0) ? 1u : 0u;
    if (pure_dense) {
      key.bucket = std::min<uint32_t>(cdiv_u32(cur_pos + rows, 512u), nch_max);
    } else {
      const uint32_t np_max = opts.max_ctx / cfg.index_kpool;
      const size_t vis = (static_cast<size_t>(cur_pos) + rows) / cfg.index_kpool + 1u;
      size_t np = 1024u;
      uint32_t log2_np = 10u;
      while (np < vis && np < np_max) { np <<= 1u; ++log2_np; }
      np = std::min<size_t>(np, np_max);
      const size_t raw_cols = std::max<size_t>(cfg.topk_pools(), (static_cast<size_t>(cur_pos) + rows) / cfg.index_kpool);
      const uint32_t sc_bucket = static_cast<uint32_t>((raw_cols + 4095u) / 4096u);
      key.bucket = (log2_np << 16u) | sc_bucket;
    }

    auto it = graphs.find(key);
    if (it != graphs.end()) {
      const cudaError_t e = cudaGraphLaunch(it->second.exec, stream);
      if (e != cudaSuccess) {
        err = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(e);
        return false;
      }
      return true;
    }

    // Evict old graphs if map grows large (keep enough slots for rows=1..8 x parity=0..1)
    if (graphs.size() >= 32u) clear_graphs();

    // Warm up once before capture if first time, or capture directly (all attrs already initialized)
    cudaGraph_t g = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
      (void)cudaGetLastError();
      return enqueue_target_forward(rows, cur_pos, false, rows, taps_out, err);
    }
    std::string cap_err;
    const bool ok = enqueue_target_forward(rows, cur_pos, false, rows, taps_out, cap_err);
    const cudaError_t end_e = cudaStreamEndCapture(stream, &g);
    if (!ok || end_e != cudaSuccess || !g) {
      if (g) cudaGraphDestroy(g);
      (void)cudaGetLastError();
      return enqueue_target_forward(rows, cur_pos, false, rows, taps_out, err);
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst_e = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
    if (inst_e != cudaSuccess || !exec) {
      if (exec) cudaGraphExecDestroy(exec);
      cudaGraphDestroy(g);
      (void)cudaGetLastError();
      return enqueue_target_forward(rows, cur_pos, false, rows, taps_out, err);
    }
    graphs[key] = CapturedGraph{g, exec};
    if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
      err = "cudaGraphLaunch (fresh) failed";
      return false;
    }
    return true;
  }

  // Commit `keep` rows of a decode/verify pass of `pending` rows (`1 <= keep <= pending`).
  bool commit_decode_rows(uint32_t keep, uint32_t pending, std::string& err) {
    if (num_kda > 0u) {
      if (keep < pending) {
        const uint32_t kn = kda_hl * cfg.kda_head_dim;
        launch_kda_replay_layers(num_kda, kda_hl, st_rec[cur_parity], rec_layer_bytes / 4u,
                                 st_save_k, st_save_v, st_save_g, st_save_b,
                                 static_cast<size_t>(kWindowRows) * kn,
                                 static_cast<size_t>(kWindowRows) * kda_hl,
                                 keep, st_rec[1u - cur_parity], stream);
      }
      cur_parity = 1u - cur_parity;
      launch_conv_shift(st_conv, st_proj, keep, kWindowRows * p_stride, p_stride,
                        num_kda, 3u * kda_hl * cfg.kda_head_dim, stream);
    }
    cur_pos += keep;
    *h_pos = static_cast<int32_t>(cur_pos);
    if (cudaMemcpyAsync(reinterpret_cast<void*>(pos_dev), h_pos, 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      err = "commit pos update failed";
      return false;
    }
    return true;
  }

  // Resolve top-1 tokens across TP ranks for `n_rows` rows in `b_top1`.
  bool resolve_top1(uint32_t n_rows, std::vector<int32_t>& out_ids, std::string& err) {
    if (cudaMemcpyAsync(h_top1, reinterpret_cast<const void*>(b_top1),
                        n_rows * 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "resolve_top1 D2H sync failed";
      return false;
    }
    if (opts.world > 1u && rdma.failed()) {
      err = "RDMA failed: " + rdma.failure_reason();
      return false;
    }
    out_ids.resize(n_rows);
    if (opts.world <= 1u) {
      for (uint32_t r = 0; r < n_rows; ++r) out_ids[r] = static_cast<int32_t>(h_top1[r * 2u + 1u]);
      return true;
    }
    std::vector<uint32_t> all(opts.world * n_rows * 2u);
    if (!link.all_gather(h_top1, all.data(), n_rows * 2u * sizeof(uint32_t), err)) return false;
    for (uint32_t r = 0; r < n_rows; ++r) {
      float best_v = -std::numeric_limits<float>::infinity();
      uint32_t best_id = 0;
      bool has_best = false;
      for (uint32_t rk = 0; rk < opts.world; ++rk) {
        const uint32_t bits = all[(rk * n_rows + r) * 2u + 0u];
        const uint32_t id = all[(rk * n_rows + r) * 2u + 1u];
        float v = -std::numeric_limits<float>::infinity();
        std::memcpy(&v, &bits, sizeof(v));
        if (!has_best || v > best_v || (v == best_v && id < best_id)) {
          best_v = v;
          best_id = id;
          has_best = true;
        }
      }
      out_ids[r] = static_cast<int32_t>(best_id);
    }
    return true;
  }

  // Exact temperature / top-p / top-k sampling on row 0 of `b_logits` (only when temp > 0).
  bool sample_row0(const Glm5GenerateParams& params, std::mt19937_64& rng,
                   int32_t& out_tok, std::string& err) {
    if (params.temperature <= 0.0f) {
      std::vector<int32_t> ids;
      if (!resolve_top1(1u, ids, err)) return false;
      out_tok = ids[0];
      return true;
    }
    h_logits_tmp.resize(vl);
    if (cudaMemcpyAsync(h_logits_tmp.data(), reinterpret_cast<const void*>(b_logits),
                        static_cast<size_t>(vl) * 2u, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      err = "sample_row0 D2H failed";
      return false;
    }
    std::vector<uint16_t> full_logits;
    if (opts.world <= 1u) {
      full_logits = h_logits_tmp;
    } else {
      full_logits.resize(cfg.vocab_size);
      // Fixed-size all_gather works when vocab_size % world == 0 (154880 % 2 == 0).
      if (!link.all_gather(h_logits_tmp.data(), full_logits.data(), static_cast<size_t>(vl) * 2u, err)) {
        return false;
      }
    }
    int32_t chosen = 0;
    if (opts.rank == 0u) {
      const float inv_t = 1.0f / params.temperature;
      float max_v = -std::numeric_limits<float>::infinity();
      for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
        const float v = bf16_to_f32(full_logits[i]) * inv_t;
        if (v > max_v) max_v = v;
      }
      struct Cand { float p; int32_t id; };
      std::vector<Cand> cands;
      cands.reserve(cfg.vocab_size);
      double sum = 0.0;
      for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
        const float p = std::exp(bf16_to_f32(full_logits[i]) * inv_t - max_v);
        if (p > 1e-12f) {
          cands.push_back({p, static_cast<int32_t>(i)});
          sum += p;
        }
      }
      std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });
      if (params.top_k > 0 && static_cast<size_t>(params.top_k) < cands.size()) {
        cands.resize(static_cast<size_t>(params.top_k));
      }
      double kept = 0.0;
      size_t cut = cands.size();
      if (params.top_p > 0.0f && params.top_p < 1.0f) {
        const double thresh = static_cast<double>(params.top_p) * sum;
        for (size_t i = 0; i < cands.size(); ++i) {
          kept += cands[i].p;
          if (kept >= thresh) { cut = i + 1u; break; }
        }
      } else {
        for (const auto& c : cands) kept += c.p;
      }
      std::uniform_real_distribution<double> dist(0.0, kept);
      double r = dist(rng);
      chosen = cands.empty() ? 0 : cands.front().id;
      for (size_t i = 0; i < cut; ++i) {
        r -= cands[i].p;
        if (r <= 0.0) { chosen = cands[i].id; break; }
      }
    }
    if (opts.world > 1u && !link.broadcast(&chosen, sizeof(chosen), err)) return false;
    out_tok = chosen;
    return true;
  }

  // DFlash2: enqueue context ingest compute directly from `taps_src` (no redundant cin D2D copy).
  bool enqueue_df_ingest(uint64_t taps_src, uint32_t n, std::string& err) {
    const uint32_t D = cfg.hidden_size;
    if (!gemm_bf16(taps_src, 5u * D, df.fc_bf16, df.c1, n, D, 5u * D, false, err)) return false;
    launch_rmsnorm(df.c1, D, df.hnorm, df.ctx, D, 0, kDfEps, n, D, stream);
    for (uint32_t li = 0; li < kDfLayers; ++li) {
      if (!gemm_bf16(df.ctx, D, df.layers[li].kv_bf16, df.ckv, n, 2u * kDfKvw, D, false, err)) return false;
      launch_df_ctx_kv(df.ckv, df.layers[li].kn, df.cpos, df.crings, static_cast<int32_t>(li),
                       n, kDfEps, kDfTheta, stream);
    }
    return true;
  }

  // DFlash2: ingest `n` consecutive tap rows from `taps_src` starting at sequence position `pos0`.
  bool df_ingest(uint64_t taps_src, uint32_t n, int64_t pos0, std::string& err) {
    if (!df.loaded || n == 0) return true;
    if (n <= df.h_cpos_cap && df.h_cpos != nullptr) {
      for (uint32_t j = 0; j < n; ++j) df.h_cpos[j] = pos0 + static_cast<int64_t>(j);
      if (cudaMemcpyAsync(reinterpret_cast<void*>(df.cpos), df.h_cpos,
                          static_cast<size_t>(n) * sizeof(int64_t),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "df_ingest cpos upload failed";
        return false;
      }
    } else {
      std::vector<int64_t> h_cpos_tmp(n);
      for (uint32_t j = 0; j < n; ++j) h_cpos_tmp[j] = pos0 + static_cast<int64_t>(j);
      if (cudaStreamSynchronize(stream) != cudaSuccess ||
          cudaMemcpy(reinterpret_cast<void*>(df.cpos), h_cpos_tmp.data(),
                     static_cast<size_t>(n) * sizeof(int64_t),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "df_ingest cpos upload failed";
        return false;
      }
    }

    // CUDA-graph decode ingest for fixed df.taps_step and n in [1..kDfBlock]
    if (opts.use_graphs && taps_src == df.taps_step && n <= kDfBlock && !df.ingest_graph_failed[n]) {
      auto& cg = df.ingest_graphs[n];
      if (cg.exec) {
        const cudaError_t e = cudaGraphLaunch(cg.exec, stream);
        if (e != cudaSuccess) {
          err = std::string("df_ingest cudaGraphLaunch failed: ") + cudaGetErrorString(e);
          return false;
        }
        return true;
      }
      if (!df.ingest_graph_warmed[n]) {
        df.ingest_graph_warmed[n] = true;
        return enqueue_df_ingest(taps_src, n, err);
      }
      cudaGraph_t g = nullptr;
      if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        std::string cap_err;
        const bool ok = enqueue_df_ingest(taps_src, n, cap_err);
        const cudaError_t end_e = cudaStreamEndCapture(stream, &g);
        if (ok && end_e == cudaSuccess && g) {
          cudaGraphExec_t exec = nullptr;
          if (cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) == cudaSuccess && exec) {
            cg = CapturedGraph{g, exec};
            if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
              err = "df_ingest cudaGraphLaunch (fresh) failed";
              return false;
            }
            return true;
          }
          if (exec) cudaGraphExecDestroy(exec);
        }
        if (g) cudaGraphDestroy(g);
      }
      (void)cudaGetLastError();
      df.ingest_graph_failed[n] = true;
    }

    return enqueue_df_ingest(taps_src, n, err);
  }

  // DFlash2: enqueue full 5-layer Q4 draft forward pass (100% device-side pos/ring pointers -> single reusable CUDA Graph).
  bool enqueue_df_draft(std::string& err) {
    const uint32_t D = cfg.hidden_size;
    launch_embed_b16(df.ids, embed, df.x, kDfBlock, D, 1u, stream);
    for (uint32_t li = 0; li < kDfLayers; ++li) {
      const auto& l = df.layers[li];
      launch_rmsnorm(df.x, D, l.in_norm, df.y, D, 0, kDfEps, kDfBlock, D, stream);
      launch_df_q4_gemm(df.y, l.a_proj.wq, l.a_proj.ws, l.a_proj.wb, df.dyn, kDfBlock, kDfKvw, D, false, stream);
      launch_df_conv(df.y, df.dyn, 0, l.a_base, df.y2, false, kDfBlock, stream);
      launch_df_q4_gemm(df.y2, l.qkv.wq, l.qkv.ws, l.qkv.wb, df.qkv, kDfBlock, kDfQkv, D, false, stream);
      launch_df_block_qkv(df.qkv, static_cast<int32_t>(kDfQkv), l.qn, l.kn, df.bpos,
                          kDfEps, kDfTheta, df.q, df.kb, df.vb, kDfBlock, stream);
      launch_df_attn(df.q, df.kb, df.vb, df.rings, df.starts, df.froms,
                     static_cast<int32_t>(li), kDfScale, df.pm, df.pl, df.pacc, df.att, 1u, stream);
      launch_df_q4_gemm(df.att, l.o.wq, l.o.ws, l.o.wb, df.a, kDfBlock, D, D, false, stream);
      launch_df_conv(df.a, df.dyn, 1, l.a_base + 2u * D * 2u, df.x, true, kDfBlock, stream);

      launch_rmsnorm(df.x, D, l.post_norm, df.y, D, 0, kDfEps, kDfBlock, D, stream);
      launch_df_q4_gemm(df.y, l.m_proj.wq, l.m_proj.ws, l.m_proj.wb, df.dyn, kDfBlock, kDfKvw, D, false, stream);
      launch_df_conv(df.y, df.dyn, 0, l.m_base, df.y2, false, kDfBlock, stream);
      launch_df_q4_gemm(df.y2, l.gu.wq, l.gu.ws, l.gu.wb, df.gu, kDfBlock, 2u * df.ff_local, D, false, stream);
      launch_df_swiglu(df.gu, df.act, kDfBlock, df.ff_local, stream);
      if (df.split_mlp) {
        launch_df_q4_gemm(df.act, l.down.wq, l.down.ws, l.down.wb, df.down_own, kDfBlock, D, df.ff_local, true, stream);
        if (!all_gather_f32(df.down_own, df.sums, static_cast<size_t>(kDfBlock) * D, err)) return false;
        launch_df_sumn(df.sums, df.a, kDfBlock, opts.world, stream);
      } else {
        launch_df_q4_gemm(df.act, l.down.wq, l.down.ws, l.down.wb, df.a, kDfBlock, D, df.ff_local, false, stream);
      }
      launch_df_conv(df.a, df.dyn, 1, l.m_base + 2u * D * 2u, df.x, true, kDfBlock, stream);
    }

    launch_rmsnorm(df.x, D, df.norm, df.hn, D, 0, kDfEps, kDfBlock, D, stream);
    launch_df_q4_gemm(df.hn, df.draft_head.wq, df.draft_head.ws, df.draft_head.wb,
                      df.logits, kDfBlock, vl, D, false, stream);
    launch_df_top16(df.logits, kDfBlock, vl, v0, df.pv, df.pi, df.gtk_own, stream);
    if (!all_gather_f32(df.gtk_own, df.gtk_all, static_cast<size_t>(kDfBlock) * kDfCw, err)) return false;
    if (opts.rank == 0u) {
      if (!gemm_bf16(df.hn, D, df.hproj_bf16, df.g_f32, kDfBlock, kDfRank, D, true, err)) return false;
    }
    return true;
  }

  // DFlash2: draft 1..7 tokens following `anchor` at `anchor_pos` (confidence-gated cum_prob >= 0.7).
  bool df_draft_adaptive(int32_t anchor, uint32_t anchor_pos, std::array<int32_t, 7>& drafts_out,
                         uint32_t& out_k, std::string& err) {
    auto* hs = df.h_stage;
    for (uint32_t t = 0; t < kDfBlock; ++t) {
      hs->ids[t] = (t == 0u) ? anchor : static_cast<int32_t>(kDfMaskTok);
      hs->bpos[t] = static_cast<int32_t>(anchor_pos + t);
    }
    hs->start_pos = static_cast<int64_t>(anchor_pos);
    hs->from_pos = df.ring_from;
    if (cudaMemcpyAsync(reinterpret_cast<void*>(df.ids), hs->ids, sizeof(hs->ids), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(reinterpret_cast<void*>(df.bpos), hs->bpos, sizeof(hs->bpos), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(reinterpret_cast<void*>(df.starts), &hs->start_pos, 8u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(reinterpret_cast<void*>(df.froms), &hs->from_pos, 8u, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      err = "df_draft tables upload failed";
      return false;
    }

    bool ran_graph = false;
    const bool allow_df_graph = opts.use_graphs && !df.draft_graph_failed && !(nccl.active() && opts.world > 1u);
    if (allow_df_graph) {
      if (df.draft_graph.exec) {
        const cudaError_t e = cudaGraphLaunch(df.draft_graph.exec, stream);
        if (e != cudaSuccess) {
          err = std::string("df_draft cudaGraphLaunch failed: ") + cudaGetErrorString(e);
          return false;
        }
        ran_graph = true;
      } else if (!df.draft_graph_warmed) {
        df.draft_graph_warmed = true;
      } else {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
          std::string cap_err;
          const bool ok = enqueue_df_draft(cap_err);
          const cudaError_t end_e = cudaStreamEndCapture(stream, &g);
          if (ok && end_e == cudaSuccess && g) {
            if (cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) != cudaSuccess) {
              if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
            }
          }
        }
        if (!exec) {
          if (g) { cudaGraphDestroy(g); g = nullptr; }
          (void)cudaGetLastError();
        }
        // Lockstep consensus across TP ranks: only install & launch if ALL ranks captured cleanly.
        bool all_ok = (exec != nullptr);
        if (opts.world > 1u) {
          uint8_t local_ok = all_ok ? 1u : 0u;
          std::vector<uint8_t> rank_ok(opts.world, 0u);
          if (!link.all_gather(&local_ok, rank_ok.data(), 1u, err)) {
            if (exec) cudaGraphExecDestroy(exec);
            if (g) cudaGraphDestroy(g);
            return false;
          }
          for (uint32_t rk = 0; rk < opts.world; ++rk) {
            if (rank_ok[rk] == 0u) all_ok = false;
          }
        }
        if (all_ok) {
          df.draft_graph = CapturedGraph{g, exec};
          if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
            err = "df_draft cudaGraphLaunch (fresh) failed";
            return false;
          }
          ran_graph = true;
        } else {
          if (exec) cudaGraphExecDestroy(exec);
          if (g) cudaGraphDestroy(g);
          (void)cudaGetLastError();
          df.draft_graph_failed = true;
        }
      }
    }
    if (!ran_graph) {
      if (!enqueue_df_draft(err)) return false;
    }

    struct DraftPacket {
      uint32_t k = 1;
      int32_t ids[7] = {};
    } pkt{};

    if (opts.rank == 0u) {
      const size_t cand_elems = static_cast<size_t>(opts.world) * kDfBlock * kDfCw;
      std::vector<int32_t> cand_fallback;
      int32_t* cand_ptr = hs->cand;
      if (opts.world > 8u) {
        cand_fallback.resize(cand_elems);
        cand_ptr = cand_fallback.data();
      }
      if (cudaMemcpyAsync(cand_ptr, reinterpret_cast<const void*>(df.gtk_all),
                          cand_elems * 4u, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaMemcpyAsync(hs->gh, reinterpret_cast<const void*>(df.g_f32),
                          static_cast<size_t>(kDfBlock) * kDfRank * 4u, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "df_draft D2H sync failed";
        return false;
      }
      uint32_t prev = (anchor >= 0 && static_cast<uint32_t>(anchor) < cfg.vocab_size) ? static_cast<uint32_t>(anchor) : 0u;
      struct Cand { float v; uint32_t id; };
      double probs[7] = {};
      for (uint32_t t = 1; t < kDfBlock; ++t) {
        Cand c[kDfTopk];
        uint32_t n = 0;
        for (uint32_t rk = 0; rk < opts.world; ++rk) {
          const int32_t* blk = cand_ptr + (rk * kDfBlock + t) * kDfCw;
          for (uint32_t j = 0; j < kDfTopk; ++j) {
            if (blk[j] < 0 || static_cast<uint32_t>(blk[j]) >= cfg.vocab_size) continue;
            float val = 0.0f;
            std::memcpy(&val, &blk[kDfTopk + j], 4u);
            Cand item{val, static_cast<uint32_t>(blk[j])};
            if (n < kDfTopk) {
              c[n++] = item;
            } else {
              uint32_t lo = 0;
              for (uint32_t m = 1; m < kDfTopk; ++m) if (c[m].v < c[lo].v) lo = m;
              if (item.v > c[lo].v) c[lo] = item;
            }
          }
        }
        if (n == 0) {
          for (uint32_t k = t - 1u; k < 7u; ++k) { pkt.ids[k] = static_cast<int32_t>(prev); probs[k] = 0.0; }
          break;
        }
        const float* gr = hs->gh + t * kDfRank;
        const uint16_t* P = df.pred_book.data() + static_cast<size_t>(prev) * kDfRank;
        float pg[kDfRank];
        for (uint32_t d = 0; d < kDfRank; ++d) pg[d] = bf16_to_f32(P[d]) * gr[d];
        uint32_t best = 0;
        float sc[kDfTopk];
        for (uint32_t m = 0; m < n; ++m) {
          const uint16_t* S = df.succ_book.data() + static_cast<size_t>(c[m].id) * kDfRank;
          float dot = 0.0f;
          for (uint32_t d = 0; d < kDfRank; ++d) dot += pg[d] * bf16_to_f32(S[d]);
          sc[m] = c[m].v + dot;
          if (m == 0 || sc[m] > sc[best]) best = m;
        }
        double z = 0.0;
        for (uint32_t m = 0; m < n; ++m) z += std::exp(static_cast<double>(sc[m] - sc[best]));
        probs[t - 1u] = (z > 0.0) ? (1.0 / z) : 0.0;
        pkt.ids[t - 1u] = static_cast<int32_t>(c[best].id);
        prev = c[best].id;
      }
      // Adaptive chain cut matching TF_GLM_DRAFT_CONFIDENCE = 0.7 (always keep at least 1 draft)
      double surv = 1.0;
      uint32_t chosen_k = 0;
      for (uint32_t j = 0; j < 7u; ++j) {
        surv *= probs[j];
        if (j == 0u || surv >= 0.7) {
          chosen_k = j + 1u;
        } else {
          break;
        }
      }
      pkt.k = std::max<uint32_t>(1u, chosen_k);
    } else {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "df_draft follower sync failed";
        return false;
      }
    }
    if (opts.world > 1u) {
      if (!link.broadcast(&pkt, sizeof(pkt), err)) return false;
    }
    out_k = pkt.k;
    for (uint32_t j = 0; j < 7u; ++j) drafts_out[j] = pkt.ids[j];
    return true;
  }

  bool is_stop_token(int32_t tok, const std::vector<int32_t>& extra_stops) const {
    for (int32_t e : cfg.eos_token_ids) if (tok == e) return true;
    for (int32_t e : extra_stops) if (tok == e) return true;
    return false;
  }

  bool run_generation_core(const std::vector<int32_t>& prompt_ids, const Glm5GenerateParams& params,
                           bool use_dflash, bool use_dual_sam, std::vector<int32_t>& out_tokens,
                           Glm5GenerateStats& stats, const TokenCallback& on_token,
                           const TickCallback& on_tick, std::string& err) {
    out_tokens.clear();
    stats = {};
    stats.prompt_tokens = prompt_ids.size();
    if (prompt_ids.empty()) {
      err = "empty prompt";
      return false;
    }
    if (prompt_ids.size() + static_cast<size_t>(std::max(params.max_tokens, 1)) + 16u > opts.max_ctx) {
      err = "prompt + max_tokens exceeds max_ctx";
      return false;
    }

    const auto t_start = std::chrono::steady_clock::now();
    const size_t total_p = prompt_ids.size();
    const bool want_df = use_dflash && df.loaded;
    const bool want_sam = use_dual_sam && (params.temperature <= 0.0f);

    size_t start_off = 0;
    if (opts.prefix_cache) {
      const bf::KvPrefixMatch m =
          prefix_cache.match(prompt_ids.data(), total_p, /*align=*/1,
                             /*require_drafter=*/want_df, /*aux_digest=*/0);
      if (m.kind == bf::KvPrefixMatch::Kind::LiveInPlace &&
          static_cast<size_t>(cur_pos) == m.resume_pos) {
        start_off = m.resume_pos;
        prefix_cache.prepare_write_from(start_off, 0);
      } else if (m.kind == bf::KvPrefixMatch::Kind::Checkpoint) {
        if (!restore_prefix_checkpoint(m.checkpoint_slot, want_df, err)) return false;
        start_off = m.resume_pos;
        prefix_cache.prepare_write_from(start_off, 0);
      } else {
        if (!reset_state(err)) return false;
        prefix_cache.prepare_write_from(0, 0);
      }
    } else {
      if (!reset_state(err)) return false;
      prefix_cache.clear();
    }
    stats.prefix_cache_hit_tokens = start_off;

    const size_t keep_from = (total_p > kDfWin) ? (total_p - kDfWin) : 0u;
    if (start_off == 0) {
      df.ring_from = static_cast<int64_t>(keep_from);
    } else {
      df.ring_from = std::max<int64_t>(df.ring_from, static_cast<int64_t>(keep_from));
    }

    // Split off the final prompt token when caching so an exact repeat of this prompt
    // hits the pre-tail checkpoint and only recomputes 1 token for final logits.
    const size_t split_pos =
        opts.prefix_cache ? bf::KvPrefixTracker<PrefixPayload>::pre_tail_pos(total_p, 1, 16) : 0;

    // 1. Chunked Prefill (resuming from `start_off`)
    for (size_t off = start_off; off < total_p; ) {
      size_t limit = total_p;
      if (split_pos > off && split_pos < total_p) limit = split_pos;
      const uint32_t n = static_cast<uint32_t>(std::min<size_t>(max_rows, limit - off));
      const bool last_chunk = (off + n == total_p);
      const bool hit_split = (split_pos > start_off && off + n == split_pos);
      const bool want_taps = want_df && (off + n > keep_from);
      for (uint32_t i = 0; i < n; ++i) h_ids[i] = prompt_ids[off + i];
      *h_pos = static_cast<int32_t>(cur_pos);
      if (cudaMemcpyAsync(reinterpret_cast<void*>(b_ids), h_ids, n * 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(reinterpret_cast<void*>(pos_dev), h_pos, 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        prefix_cache.clear();
        err = "prefill upload failed";
        return false;
      }
      if (!enqueue_target_forward(n, cur_pos, true, last_chunk ? 1u : 0u,
                                  want_taps ? df.taps_prefill : 0u, err)) {
        prefix_cache.clear();
        return false;
      }
      {
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
          prefix_cache.clear();
          err = std::string("prefill kernel launch error (n=") + std::to_string(n) +
                ", pos=" + std::to_string(cur_pos) + "): " + cudaGetErrorString(le);
          return false;
        }
      }
      if (num_kda > 0u) cur_parity = 1u - cur_parity;
      if (want_taps) {
        const size_t lo = (keep_from > off) ? (keep_from - off) : 0u;
        const uint32_t ing_n = n - static_cast<uint32_t>(lo);
        const uint64_t src = df.taps_prefill + static_cast<uint64_t>(lo) * 5u * cfg.hidden_size * 2u;
        if (!df_ingest(src, ing_n, static_cast<int64_t>(off + lo), err)) {
          prefix_cache.clear();
          return false;
        }
      }
      if (!last_chunk) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
          prefix_cache.clear();
          err = "prefill chunk sync failed";
          return false;
        }
        if (opts.world > 1u && rdma.failed()) {
          prefix_cache.clear();
          err = "RDMA failed during prefill: " + rdma.failure_reason();
          return false;
        }
      }
      cur_pos += n;
      off += n;
      if (hit_split && opts.prefix_cache) {
        const uint32_t slot = prefix_cache.choose_checkpoint_slot(cur_pos);
        if (!save_prefix_checkpoint(slot, cur_pos, want_df, err)) {
          prefix_cache.clear();
          return false;
        }
      }
      if (!last_chunk) {
        bool cancelled = false;
        if (on_tick && opts.rank == 0u && !on_tick()) cancelled = true;
        if (opts.world > 1u) {
          uint32_t flag = cancelled ? 1u : 0u;
          if (!link.broadcast(&flag, sizeof(flag), err)) {
            prefix_cache.clear();
            return false;
          }
          cancelled = (flag != 0u);
        }
        if (cancelled) {
          prefix_cache.clear();
          stats.prefill_ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t_start).count();
          stats.total_ms = stats.prefill_ms;
          return true;
        }
      }
    }

    std::mt19937_64 rng(params.seed);
    int32_t first_tok = 0;
    if (!sample_row0(params, rng, first_tok, err)) {
      prefix_cache.clear();
      return false;
    }

    // Save end-of-prefill checkpoint so multi-turn calls that strip <think> resume at `total_p`.
    if (opts.prefix_cache && total_p >= 16) {
      const uint32_t slot = prefix_cache.choose_checkpoint_slot(total_p);
      if (!save_prefix_checkpoint(slot, static_cast<uint32_t>(total_p), want_df, err)) {
        prefix_cache.clear();
        return false;
      }
    }

    const auto t_prefill_end = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_start).count();

    bool stop_now = false;
    if (is_stop_token(first_tok, params.stop_token_ids)) {
      stats.hit_eos = true;
      stop_now = true;
    } else {
      out_tokens.push_back(first_tok);
      stats.generated_tokens = 1;
      if (on_token && opts.rank == 0u && !on_token(first_tok)) stop_now = true;
    }

    if (opts.world > 1u) {
      uint32_t flag = stop_now ? 1u : 0u;
      if (!link.broadcast(&flag, sizeof(flag), err)) return false;
      stop_now = (flag != 0u);
    }

    // 2. Decode loop (Dual-SAM prompt-copy + DFlash2 speculative greedy OR serial 1-token decode)
    const auto t_dec_start = std::chrono::steady_clock::now();
    std::vector<int32_t> live_seq;
    live_seq.reserve(prompt_ids.size() + static_cast<size_t>(std::max(params.max_tokens, 1)) + 8u);
    live_seq.assign(prompt_ids.begin(), prompt_ids.end());
    const int32_t prompt_bound = static_cast<int32_t>(prompt_ids.size());
    if (!stop_now && want_sam && opts.rank == 0u &&
        prompt_ids.size() < static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      dual_sam.index_prompt(0, prompt_ids.data(), prompt_bound);
    }

    bool live_df_valid = want_df;
    int32_t anchor = first_tok;
    uint32_t prev_keep = 0;
    int64_t prev_pos0 = 0;
    uint32_t df_rounds = 0;
    uint32_t df_kept_sum = 0;
    uint32_t sam_rounds = 0;
    uint32_t sam_kept_sum = 0;
    uint32_t sam_acc_sum = 0;
    int sam_cooldown = 0;

    while (!stop_now && static_cast<int>(stats.generated_tokens) < params.max_tokens) {
      const int rem = params.max_tokens - static_cast<int>(stats.generated_tokens);
      const bool can_spec_window =
          (params.temperature <= 0.0f) && (rem >= 2) && (cur_pos + kWindowRows < opts.max_ctx);

      bool do_verify_block = false;
      bool used_sam = false;
      uint32_t dk = 0;
      int32_t drafts_buf[kWindowRows - 1]{};

      // 2a. Prompt-bounded Dual-SAM v2 suffix bypass (0.04 us on Rank 0; broadcast to followers).
      if (want_sam && can_spec_window) {
        struct SamPacket {
          uint32_t k = 0;
          int32_t ids[kWindowRows - 1] = {};
        } sam_pkt{};
        if (opts.rank == 0u) {
          if (sam_cooldown > 0) {
            --sam_cooldown;
          } else {
            const int32_t req_k = std::min<int32_t>(
                static_cast<int32_t>(kWindowRows - 1u), static_cast<int32_t>(rem - 1));
            if (req_k >= 2 && live_seq.size() + 1u >= 4u) {
              live_seq.push_back(anchor);
              int32_t sam_draft[kWindowRows - 1]{};
              const int32_t raw_k = dual_sam.query_from_tail(
                  0, live_seq.data(), static_cast<int32_t>(live_seq.size()),
                  static_cast<int32_t>(std::max(4, opts.dual_sam_min_match)), /*max_match=*/64,
                  req_k, prompt_bound, sam_draft, nullptr);
              live_seq.pop_back();
              int32_t valid_k = 0;
              while (valid_k < raw_k && !is_stop_token(sam_draft[valid_k], params.stop_token_ids)) {
                ++valid_k;
              }
              if (valid_k >= 2) {
                sam_pkt.k = static_cast<uint32_t>(valid_k);
                for (int32_t j = 0; j < valid_k; ++j) sam_pkt.ids[j] = sam_draft[j];
              }
            }
          }
        }
        if (opts.world > 1u) {
          if (!link.broadcast(&sam_pkt, sizeof(sam_pkt), err)) {
            prefix_cache.clear();
            return false;
          }
        }
        if (sam_pkt.k >= 2u && sam_pkt.k < kWindowRows) {
          used_sam = true;
          do_verify_block = true;
          dk = sam_pkt.k;
          for (uint32_t j = 0; j < dk; ++j) drafts_buf[j] = sam_pkt.ids[j];
        }
      }

      // 2b. Verify Dual-SAM block (skipping 5-layer Q4 DFlash2) OR run DFlash2 speculative round.
      if (do_verify_block || (want_df && can_spec_window)) {
        if (want_df && prev_keep > 0) {
          if (!df_ingest(df.taps_step, prev_keep, prev_pos0, err)) {
            prefix_cache.clear();
            return false;
          }
        }
        if (!used_sam) {
          std::array<int32_t, 7> df_drafts{};
          uint32_t df_k = 7u;
          if (!df_draft_adaptive(anchor, cur_pos, df_drafts, df_k, err)) {
            prefix_cache.clear();
            return false;
          }
          dk = std::min<uint32_t>(df_k, static_cast<uint32_t>(rem - 1));
          if (dk == 0u) dk = 1u;
          for (uint32_t j = 0; j < dk; ++j) drafts_buf[j] = df_drafts[j];
        }
        const uint32_t v_rows = dk + 1u;  // 2..kWindowRows
        int32_t v_in[kWindowRows];
        v_in[0] = anchor;
        for (uint32_t k = 0; k < dk; ++k) v_in[k + 1u] = drafts_buf[k];

        const int64_t step_pos0 = static_cast<int64_t>(cur_pos);
        if (!run_target_step(v_in, v_rows, want_df, err)) {
          prefix_cache.clear();
          return false;
        }
        std::vector<int32_t> verified;
        if (!resolve_top1(v_rows, verified, err)) {
          prefix_cache.clear();
          return false;
        }

        // Lossless greedy acceptance: compare drafts_buf[k] against verified[k]
        uint32_t acc = 0;
        while (acc < dk && verified[acc] == drafts_buf[acc]) ++acc;
        const uint32_t keep = acc + 1u;  // 1..v_rows
        if (used_sam) {
          ++sam_rounds;
          sam_kept_sum += keep;
          sam_acc_sum += acc;
          stats.dual_sam_rounds = sam_rounds;
          stats.dual_sam_accepted = sam_acc_sum;
          if (opts.rank == 0u && keep < 2u) {
            sam_cooldown = 4;
          }
        } else {
          ++df_rounds;
          df_kept_sum += keep;
        }
        if (!commit_decode_rows(keep, v_rows, err)) {
          prefix_cache.clear();
          return false;
        }
        for (uint32_t k = 0; k < keep; ++k) live_seq.push_back(v_in[k]);

        // Emit accepted tokens + bonus token
        for (uint32_t k = 0; k < keep; ++k) {
          const int32_t tok = verified[k];
          if (is_stop_token(tok, params.stop_token_ids)) {
            stats.hit_eos = true;
            stop_now = true;
            break;
          }
          out_tokens.push_back(tok);
          ++stats.generated_tokens;
          if (on_token && opts.rank == 0u && !on_token(tok)) {
            stop_now = true;
            break;
          }
          if (static_cast<int>(stats.generated_tokens) >= params.max_tokens) {
            stop_now = true;
            break;
          }
        }
        anchor = verified[acc];
        prev_keep = want_df ? keep : 0u;
        prev_pos0 = step_pos0;
      } else {
        if (!run_target_step(&anchor, 1u, false, err)) {
          prefix_cache.clear();
          return false;
        }
        int32_t next_tok = 0;
        if (!sample_row0(params, rng, next_tok, err)) {
          prefix_cache.clear();
          return false;
        }
        if (!commit_decode_rows(1u, 1u, err)) {
          prefix_cache.clear();
          return false;
        }
        live_seq.push_back(anchor);
        live_df_valid = false;
        if (is_stop_token(next_tok, params.stop_token_ids)) {
          stats.hit_eos = true;
          stop_now = true;
        } else {
          out_tokens.push_back(next_tok);
          ++stats.generated_tokens;
          if (on_token && opts.rank == 0u && !on_token(next_tok)) stop_now = true;
        }
        anchor = next_tok;
        prev_keep = 0;
      }

      if (!stop_now && on_tick && opts.rank == 0u && !on_tick()) stop_now = true;
      if (opts.world > 1u) {
        uint32_t flag = stop_now ? 1u : 0u;
        if (!link.broadcast(&flag, sizeof(flag), err)) {
          prefix_cache.clear();
          return false;
        }
        stop_now = (flag != 0u);
      }
    }

    if (opts.prefix_cache) {
      if (live_df_valid && prev_keep > 0 && df.loaded) {
        if (!df_ingest(df.taps_step, prev_keep, prev_pos0, err)) {
          live_df_valid = false;
        }
      }
      if (live_seq.size() == static_cast<size_t>(cur_pos)) {
        prefix_cache.set_live(live_seq.data(), live_seq.size(), live_df_valid, 0);
      } else {
        prefix_cache.invalidate_live_only();
      }
    }

    const auto t_end = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_dec_start).count();
    stats.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const uint32_t spec_rounds = df_rounds + sam_rounds;
    if (df_rounds > 0 && opts.rank == 0u) {
      std::cerr << "[glm5 dflash] rounds=" << df_rounds
                << " sam_rounds=" << sam_rounds
                << " mean_tok_per_round=" << (static_cast<double>(df_kept_sum) / df_rounds)
                << " ms_per_round=" << (stats.decode_ms / spec_rounds) << "\n";
    }
    if (sam_rounds > 0 && opts.rank == 0u) {
      std::cerr << "[glm5 dual_sam] rounds=" << sam_rounds
                << " accepted=" << sam_acc_sum
                << " mean_tok_per_round=" << (static_cast<double>(sam_kept_sum) / sam_rounds)
                << " ms_per_round=" << (stats.decode_ms / spec_rounds) << "\n";
    }
    return true;
  }

  bool generate(const std::vector<int32_t>& prompt_ids, const Glm5GenerateParams& params,
                std::vector<int32_t>& out_tokens, Glm5GenerateStats& stats,
                const TokenCallback& on_token, const TickCallback& on_tick, std::string& err) {
    if (!loaded) {
      err = "glm5 engine not loaded";
      return false;
    }
    const bool greedy = (params.temperature <= 0.0f);
    const bool mode_none = (opts.spec_mode == "none");
    const bool mode_copy = (opts.spec_mode == "copy");
    const bool mode_dflash = (opts.spec_mode == "dflash");
    const bool use_df = !mode_none && !mode_copy && df.loaded && greedy;
    const bool use_sam = !mode_none && !mode_dflash && opts.dual_sam && greedy;
    if (opts.world > 1u && opts.rank == 0u) {
      TpGenHeader hdr{};
      hdr.cmd = static_cast<uint32_t>(TpCmd::Generate);
      hdr.prompt_len = static_cast<uint32_t>(prompt_ids.size());
      hdr.max_tokens = params.max_tokens;
      hdr.temperature = params.temperature;
      hdr.top_p = params.top_p;
      hdr.top_k = params.top_k;
      hdr.use_dflash = use_df ? 1u : 0u;
      hdr.use_dual_sam = use_sam ? 1u : 0u;
      hdr.stop_count = static_cast<uint32_t>(params.stop_token_ids.size());
      hdr.seed = params.seed;
      if (!link.broadcast(&hdr, sizeof(hdr), err)) return false;
      if (hdr.prompt_len > 0) {
        std::vector<int32_t> tmp = prompt_ids;
        if (!link.broadcast(tmp.data(), tmp.size() * sizeof(int32_t), err)) return false;
      }
      if (hdr.stop_count > 0) {
        std::vector<int32_t> st = params.stop_token_ids;
        if (!link.broadcast(st.data(), st.size() * sizeof(int32_t), err)) return false;
      }
    }
    return run_generation_core(prompt_ids, params, use_df, use_sam, out_tokens, stats, on_token,
                               on_tick, err);
  }

  bool dump_prompt_hiddens_core(const std::vector<int32_t>& prompt_ids,
                                std::vector<float>& layer_hiddens,
                                std::vector<float>& final_hidden,
                                std::string& err) {
    if (prompt_ids.empty()) { err = "empty prompt"; return false; }
    if (!reset_state(err)) return false;
    prefix_cache.clear();

    const uint32_t D = cfg.hidden_size;
    const uint32_t L = cfg.num_hidden_layers;
    std::vector<uint16_t> h_layers(static_cast<size_t>(L) * D);
    std::vector<uint16_t> h_final(D);

    const size_t total_p = prompt_ids.size();
    for (size_t off = 0; off < total_p; ) {
      const uint32_t n = static_cast<uint32_t>(std::min<size_t>(max_rows, total_p - off));
      const bool last_chunk = (off + n == total_p);
      for (uint32_t i = 0; i < n; ++i) h_ids[i] = prompt_ids[off + i];
      *h_pos = static_cast<int32_t>(cur_pos);
      if (cudaMemcpyAsync(reinterpret_cast<void*>(b_ids), h_ids, n * 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(reinterpret_cast<void*>(pos_dev), h_pos, 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "dump prefill upload failed";
        return false;
      }
      if (!enqueue_target_forward(n, static_cast<uint32_t>(cur_pos), true, last_chunk ? 1u : 0u, 0u, err,
                                  (last_chunk && opts.rank == 0u) ? h_layers.data() : nullptr)) {
        return false;
      }
      if (last_chunk && opts.rank == 0u) {
        const uint64_t last_off = static_cast<uint64_t>(n - 1u) * D * 2u;
        if (cudaMemcpyAsync(h_final.data(), reinterpret_cast<const void*>(b_fnormed + last_off),
                            static_cast<size_t>(D) * 2u, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          err = "dump final D2H failed";
          return false;
        }
      }
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "dump sync failed";
        return false;
      }
      if (num_kda > 0u) cur_parity = 1u - cur_parity;
      cur_pos += n;
      off += n;
    }

    if (opts.rank == 0u) {
      layer_hiddens.resize(static_cast<size_t>(L) * D);
      for (size_t i = 0; i < h_layers.size(); ++i) layer_hiddens[i] = bf16_to_f32(h_layers[i]);
      final_hidden.resize(D);
      for (size_t i = 0; i < D; ++i) final_hidden[i] = bf16_to_f32(h_final[i]);
    }
    return true;
  }

  bool dump_prompt_hiddens(const std::vector<int32_t>& prompt_ids,
                           std::vector<float>& layer_hiddens,
                           std::vector<float>& final_hidden,
                           std::string& err) {
    if (!loaded) { err = "glm5 engine not loaded"; return false; }
    if (opts.world > 1u && opts.rank == 0u) {
      TpGenHeader hdr{};
      hdr.cmd = static_cast<uint32_t>(TpCmd::DumpHiddens);
      hdr.prompt_len = static_cast<uint32_t>(prompt_ids.size());
      if (!link.broadcast(&hdr, sizeof(hdr), err)) return false;
      if (hdr.prompt_len > 0) {
        std::vector<int32_t> tmp = prompt_ids;
        if (!link.broadcast(tmp.data(), tmp.size() * sizeof(int32_t), err)) return false;
      }
    }
    return dump_prompt_hiddens_core(prompt_ids, layer_hiddens, final_hidden, err);
  }

  bool eval_teacher_forced_logits_core(const std::vector<int32_t>& tokens, uint32_t prompt_len,
                                       uint32_t topk, std::vector<int32_t>& out_ids,
                                       std::vector<float>& out_vals, std::vector<float>& out_lse,
                                       std::vector<float>& out_target_lp, std::string& err) {
    if (prompt_len < 1u || tokens.size() <= prompt_len) {
      err = "eval_teacher_forced_logits requires tokens.size() > prompt_len >= 1";
      return false;
    }
    if (!reset_state(err)) return false;
    prefix_cache.clear();

    const size_t pf_len = prompt_len - 1u;
    for (size_t off = 0; off < pf_len; ) {
      const uint32_t n = static_cast<uint32_t>(std::min<size_t>(max_rows, pf_len - off));
      for (uint32_t i = 0; i < n; ++i) h_ids[i] = tokens[off + i];
      *h_pos = static_cast<int32_t>(cur_pos);
      if (cudaMemcpyAsync(reinterpret_cast<void*>(b_ids), h_ids, n * 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(reinterpret_cast<void*>(pos_dev), h_pos, 4u, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "eval prefill upload failed";
        return false;
      }
      if (!enqueue_target_forward(n, static_cast<uint32_t>(cur_pos), true, 0u, 0u, err)) return false;
      if (cudaStreamSynchronize(stream) != cudaSuccess) { err = "eval prefill sync failed"; return false; }
      if (num_kda > 0u) cur_parity = 1u - cur_parity;
      cur_pos += n;
      off += n;
    }

    const size_t n_eval = tokens.size() - prompt_len;
    if (opts.rank == 0u) {
      out_ids.resize(n_eval * topk);
      out_vals.resize(n_eval * topk);
      out_lse.resize(n_eval);
      out_target_lp.resize(n_eval);
    }
    h_logits_tmp.resize(vl);
    std::vector<uint16_t> full_logits(opts.world > 1u ? cfg.vocab_size : 0u);
    std::vector<std::pair<float, int32_t>> cand;
    if (opts.rank == 0u) cand.resize(cfg.vocab_size);

    for (size_t s = 0; s < n_eval; ++s) {
      const int32_t tok_in = tokens[prompt_len - 1u + s];
      const int32_t target = tokens[prompt_len + s];
      if (!run_target_step(&tok_in, 1u, false, err)) return false;
      if (cudaMemcpyAsync(h_logits_tmp.data(), reinterpret_cast<const void*>(b_logits),
                          static_cast<size_t>(vl) * 2u, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "eval logits D2H failed";
        return false;
      }
      if (!commit_decode_rows(1u, 1u, err)) return false;
      const uint16_t* fl = h_logits_tmp.data();
      if (opts.world > 1u) {
        if (!link.all_gather(h_logits_tmp.data(), full_logits.data(), static_cast<size_t>(vl) * 2u, err)) {
          return false;
        }
        fl = full_logits.data();
      }
      if (opts.rank == 0u) {
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0; v < cfg.vocab_size; ++v) {
          const float lv = bf16_to_f32(fl[v]);
          cand[v] = {lv, static_cast<int32_t>(v)};
          if (lv > mx) mx = lv;
        }
        double sum_exp = 0.0;
        for (uint32_t v = 0; v < cfg.vocab_size; ++v) {
          sum_exp += std::exp(static_cast<double>(cand[v].first - mx));
        }
        const float lse = mx + static_cast<float>(std::log(sum_exp));
        out_lse[s] = lse;
        const float tlogit = (target >= 0 && static_cast<uint32_t>(target) < cfg.vocab_size)
                                 ? cand[static_cast<uint32_t>(target)].first
                                 : -100.0f;
        out_target_lp[s] = tlogit - lse;
        std::nth_element(cand.begin(), cand.begin() + topk, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        std::sort(cand.begin(), cand.begin() + topk,
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (uint32_t k = 0; k < topk; ++k) {
          out_ids[s * topk + k] = cand[k].second;
          out_vals[s * topk + k] = cand[k].first;
        }
      }
    }
    return true;
  }

  bool eval_teacher_forced_logits(const std::vector<int32_t>& tokens, uint32_t prompt_len,
                                  uint32_t topk, std::vector<int32_t>& out_ids,
                                  std::vector<float>& out_vals, std::vector<float>& out_lse,
                                  std::vector<float>& out_target_lp, std::string& err) {
    if (!loaded) { err = "glm5 engine not loaded"; return false; }
    if (opts.world > 1u && opts.rank == 0u) {
      TpGenHeader hdr{};
      hdr.cmd = static_cast<uint32_t>(TpCmd::EvalLogprobs);
      hdr.prompt_len = static_cast<uint32_t>(tokens.size());
      hdr.max_tokens = static_cast<int32_t>(prompt_len);
      hdr.top_k = static_cast<int32_t>(topk);
      if (!link.broadcast(&hdr, sizeof(hdr), err)) return false;
      if (hdr.prompt_len > 0) {
        std::vector<int32_t> tmp = tokens;
        if (!link.broadcast(tmp.data(), tmp.size() * sizeof(int32_t), err)) return false;
      }
    }
    return eval_teacher_forced_logits_core(tokens, prompt_len, topk, out_ids, out_vals, out_lse,
                                           out_target_lp, err);
  }

  bool run_follower_loop(std::string& err) {
    if (!loaded || opts.world <= 1u || opts.rank == 0u) return true;
    while (true) {
      TpGenHeader hdr{};
      if (!link.broadcast(&hdr, sizeof(hdr), err)) return false;
      if (hdr.cmd == static_cast<uint32_t>(TpCmd::Shutdown)) return true;
      std::vector<int32_t> prompt_ids(hdr.prompt_len);
      if (hdr.prompt_len > 0) {
        if (!link.broadcast(prompt_ids.data(), prompt_ids.size() * sizeof(int32_t), err)) return false;
      }
      if (hdr.cmd == static_cast<uint32_t>(TpCmd::DumpHiddens)) {
        std::vector<float> dl, dfh;
        if (!dump_prompt_hiddens_core(prompt_ids, dl, dfh, err)) return false;
        continue;
      }
      if (hdr.cmd == static_cast<uint32_t>(TpCmd::EvalLogprobs)) {
        std::vector<int32_t> di;
        std::vector<float> dv, dl, dt;
        if (!eval_teacher_forced_logits_core(prompt_ids, static_cast<uint32_t>(hdr.max_tokens),
                                             static_cast<uint32_t>(hdr.top_k), di, dv, dl, dt, err)) {
          return false;
        }
        continue;
      }
      Glm5GenerateParams params{};
      params.max_tokens = hdr.max_tokens;
      params.temperature = hdr.temperature;
      params.top_p = hdr.top_p;
      params.top_k = hdr.top_k;
      params.seed = hdr.seed;
      params.stop_token_ids.resize(hdr.stop_count);
      if (hdr.stop_count > 0) {
        if (!link.broadcast(params.stop_token_ids.data(), hdr.stop_count * sizeof(int32_t), err)) return false;
      }
      std::vector<int32_t> dummy_out;
      Glm5GenerateStats dummy_stats{};
      if (!run_generation_core(prompt_ids, params, hdr.use_dflash != 0u, hdr.use_dual_sam != 0u,
                               dummy_out, dummy_stats, nullptr, nullptr, err)) {
        return false;
      }
    }
  }

  void send_shutdown() {
    if (opts.world > 1u && opts.rank == 0u && link.is_open()) {
      TpGenHeader hdr{};
      hdr.cmd = static_cast<uint32_t>(TpCmd::Shutdown);
      std::string ignored;
      link.broadcast(&hdr, sizeof(hdr), ignored);
    }
  }
#else
  void unload() { loaded = false; }
  bool load(const Glm5EngineOptions&, std::string& err) {
    err = "GLM-5.3 engine requires BLACKFOLD_ENABLE_CUDA=ON";
    return false;
  }
  bool generate(const std::vector<int32_t>&, const Glm5GenerateParams&,
                std::vector<int32_t>&, Glm5GenerateStats&, const TokenCallback&,
                const TickCallback&, std::string& err) {
    err = "GLM-5.3 engine requires BLACKFOLD_ENABLE_CUDA=ON";
    return false;
  }
  bool dump_prompt_hiddens(const std::vector<int32_t>&, std::vector<float>&, std::vector<float>&,
                           std::string& err) {
    err = "GLM-5.3 engine requires BLACKFOLD_ENABLE_CUDA=ON";
    return false;
  }
  bool eval_teacher_forced_logits(const std::vector<int32_t>&, uint32_t, uint32_t,
                                  std::vector<int32_t>&, std::vector<float>&, std::vector<float>&,
                                  std::vector<float>&, std::string& err) {
    err = "GLM-5.3 engine requires BLACKFOLD_ENABLE_CUDA=ON";
    return false;
  }
  bool run_follower_loop(std::string& err) {
    err = "GLM-5.3 engine requires BLACKFOLD_ENABLE_CUDA=ON";
    return false;
  }
  void send_shutdown() {}
#endif
};

Glm5Engine::Glm5Engine() : impl_(std::make_unique<Impl>()) {}
Glm5Engine::~Glm5Engine() = default;

bool Glm5Engine::load(const Glm5EngineOptions& opts, std::string& err) { return impl_->load(opts, err); }
void Glm5Engine::unload() { impl_->unload(); }
const Glm5Config& Glm5Engine::config() const { return impl_->cfg; }
uint32_t Glm5Engine::rank() const { return impl_->opts.rank; }
uint32_t Glm5Engine::world() const { return impl_->opts.world; }
bool Glm5Engine::is_loaded() const { return impl_->loaded; }

std::string Glm5Engine::format_chat_prompt(const std::string& system_prompt,
                                           const std::string& user_prompt,
                                           bool enable_thinking) {
  std::string s = "[gMASK]<sop><|system|>Reasoning Effort: Max";
  if (!system_prompt.empty()) {
    s += "<|system|>" + system_prompt;
  }
  s += "<|user|>" + user_prompt + "<|assistant|><think>";
  if (!enable_thinking) {
    s += "</think>";
  }
  return s;
}

bool Glm5Engine::generate(const std::vector<int32_t>& prompt_ids, const Glm5GenerateParams& params,
                          std::vector<int32_t>& out_tokens, Glm5GenerateStats& stats,
                          const TokenCallback& on_token, std::string& err,
                          const TickCallback& on_tick) {
  return impl_->generate(prompt_ids, params, out_tokens, stats, on_token, on_tick, err);
}

bool Glm5Engine::dump_prompt_hiddens(const std::vector<int32_t>& prompt_ids,
                                     std::vector<float>& layer_hiddens,
                                     std::vector<float>& final_hidden,
                                     std::string& err) {
  return impl_->dump_prompt_hiddens(prompt_ids, layer_hiddens, final_hidden, err);
}

bool Glm5Engine::eval_teacher_forced_logits(const std::vector<int32_t>& tokens, uint32_t prompt_len,
                                            uint32_t topk, std::vector<int32_t>& out_ids,
                                            std::vector<float>& out_vals,
                                            std::vector<float>& out_lse,
                                            std::vector<float>& out_target_lp, std::string& err) {
  return impl_->eval_teacher_forced_logits(tokens, prompt_len, topk, out_ids, out_vals, out_lse,
                                           out_target_lp, err);
}

bool Glm5Engine::run_follower_loop(std::string& err) { return impl_->run_follower_loop(err); }
void Glm5Engine::send_shutdown() { impl_->send_shutdown(); }

}  // namespace bf::glm5
