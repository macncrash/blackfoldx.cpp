#include "blackfold/inkling2_engine.hpp"

#include <cuda_runtime.h>
#ifdef __linux__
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
#include "blackfold/inkling2_kernels.hpp"
#include "blackfold/safetensors.hpp"

namespace bf::inkling2 {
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
  uint64_t wk = 0;
  uint64_t wv = 0;
  uint64_t wr = 0;
  uint64_t wo = 0;
  uint64_t gate = 0;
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
};

struct MeshCmdHeader {
  uint32_t type = 0;
  uint32_t rows = 0;
  uint32_t p0 = 0;
  uint32_t compute_logits = 0;
};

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

  // Multi-node RoCEv2 mesh (world > 1).
  bf::dsv41::Dsv41MeshLink mesh_link;
  bf::dsv41::Dsv41RdmaRing rdma_ring;
  DevBuf rdma_src_f32_buf;
  DevBuf rdma_dst_f32_buf;

  // Single contiguous GPU weight arena uploaded in parallel across CPU threads.
  DevBuf weight_arena;
  size_t total_weight_bytes = 0;

  uint64_t embed = 0;
  uint64_t embed_norm = 0;
  uint64_t norm = 0;
  uint64_t unembed = 0;
  uint64_t output_query = 0;
  uint64_t cross_qm = 0;
  uint64_t cross_kv = 0;
  std::vector<uint64_t> attn_queries;
  std::vector<uint64_t> mlp_queries;
  std::vector<LayerW> layers;

  // Single-stream KV + conv cache.
  DevBuf cache_buf;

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

  // Cached 1-token decode CUDA Graphs keyed by global attention chunk stride.
  // Key bit 0 = compute_logits, bits 1..31 = global_stride.
  std::map<uint32_t, cudaGraphExec_t> decode_graphs;

  void clear_graphs() {
    for (auto& kv : decode_graphs) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    decode_graphs.clear();
  }

  uint64_t conv_addr(uint32_t visit_slot, uint32_t site) const {
    const uint64_t kv_w = static_cast<uint64_t>(kv_heads_local) * kHeadDim;
    const uint64_t h = cfg.hidden_size;
    const uint64_t widths[4] = {kv_w, kv_w, h, h};
    uint64_t at = cache_buf.addr() + cache_layout.slots[visit_slot].conv_offset;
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
        precs[i] = ExpertPrecision::Nvfp4;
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

    if (!q_tensor("model.llm.embed.weight", DType::BF16, embed)) return false;
    if (!q_tensor("model.llm.embed_norm.weight", DType::BF16, embed_norm)) return false;
    if (!q_tensor("model.llm.norm.weight", DType::BF16, norm)) return false;
    if (!q_tensor("model.llm.unembed.weight", DType::BF16, unembed)) return false;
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
        if (!q_tensor(lpfx + "attn.wq_du.weight", DType::BF16, lw.attn.wq)) return false;
        if (!q_tensor(lpfx + "attn.wk_dv.weight", DType::BF16, lw.attn.wk)) return false;
        if (!q_tensor(lpfx + "attn.wv_dv.weight", DType::BF16, lw.attn.wv)) return false;
        if (!q_tensor(lpfx + "attn.wr_du.weight", DType::BF16, lw.attn.wr)) return false;
        if (!q_tensor(lpfx + "attn.wo_ud.weight", DType::BF16, lw.attn.wo)) return false;
        if (!q_tensor(lpfx + "attn.gate_attn.weight", DType::BF16, lw.attn.gate)) return false;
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
      const DType w_dt = is_mxfp8 ? DType::F8_E4M3 : DType::U8;
      const DType s_dt = is_mxfp8 ? DType::U8 : DType::F8_E4M3;

      auto load_exp = [&](const char* pname, uint32_t n_dim, uint32_t k_dim, ModeloptWeightPod& out) -> bool {
        out = ModeloptWeightPod{};
        out.experts = static_cast<int64_t>(experts_local);
        out.n = static_cast<int64_t>(n_dim);
        out.k = static_cast<int64_t>(k_dim);
        out.group = is_mxfp8 ? 32 : 16;
        out.format = is_mxfp8 ? 1 : 0;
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
    return true;
  }

  bool alloc_runtime_buffers(std::string& err) {
    const uint32_t rows = opts.max_prompt_rows;
    const size_t h = cfg.hidden_size;
    const size_t q_w = static_cast<size_t>(q_heads_local) * kHeadDim;
    const size_t kv_w = static_cast<size_t>(kv_heads_local) * kHeadDim;
    const size_t rel_w = static_cast<size_t>(q_heads_local) * cfg.d_rel;
    const size_t taps_w = static_cast<size_t>(kv_heads_local) * kConvTaps;

    cache_layout = build_cache_layout(cfg, plan, opts.max_ctx, rows, kv_heads_local);
    if (!cache_buf.alloc(cache_layout.total_bytes, err)) return false;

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

    if (opts.world > 1u) {
      if (!rdma_src_f32_buf.alloc(rows * h * sizeof(float), err)) return false;
      if (!rdma_dst_f32_buf.alloc(static_cast<size_t>(opts.world) * rows * h * sizeof(float), err)) return false;
    }
    return true;
  }

  void reset_state() {
    const uint64_t conv_bytes = cache_layout.total_bytes - cache_layout.conv_base_offset;
    cudaMemsetAsync(reinterpret_cast<void*>(cache_buf.addr() + cache_layout.conv_base_offset),
                    0, conv_bytes, stream);
  }

  bool allreduce_bf16(uint64_t buf_bf16, size_t count, std::string& err) {
    if (opts.world <= 1u) return true;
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
                              bool compute_last_logits, std::string& err) {
    const uint32_t h = cfg.hidden_size;
    const uint32_t q_w = q_heads_local * kHeadDim;
    const uint32_t kv_w = kv_heads_local * kHeadDim;
    const uint32_t rel_w = q_heads_local * cfg.d_rel;
    const uint32_t taps_w = kv_heads_local * kConvTaps;
    const uint32_t sliding_stride = attn_slots_for(false, cfg.sliding_window_size, opts.max_ctx);

    launch_embed(ids_buf.addr(), embed, embed_norm, partial_a_buf.addr(), rows, h, cfg.rms_norm_eps, stream);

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

    for (const auto& visit : plan.visits) {
      const auto& lp = plan.layers[visit.layer];
      const auto& lw = layers[visit.layer];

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

      launch_loop_project_qkv(u_q, u_k, u_v, lw.attn.wq, lw.attn.wk, lw.attn.wv,
                              q_raw_buf.addr(), k_raw_buf.addr(), v_raw_buf.addr(),
                              rows, h, q_w, kv_w, stream);
      launch_rowdot(u_q, lw.attn.wr, rel_raw_buf.addr(), rows, rel_w, h, true, false, stream);
      launch_rowdot(u_q, lw.attn.gate, gate_buf.addr(), rows, q_w, h, true, false, stream);
      launch_rowdot(u_q, lw.attn.sink, sink_buf.addr(), rows, q_heads_local, h, true, false, stream);

      if (lp.is_global) {
        launch_rowdot(u_k, lw.attn.k_dynamic, k_dyn_buf.addr(), rows, taps_w, h, false, false, stream);
        launch_loop_round_bf16(k_dyn_buf.addr(), k_dyn_buf.addr(), static_cast<size_t>(rows) * taps_w, stream);
        launch_rowdot(u_v, lw.attn.v_dynamic, v_dyn_buf.addr(), rows, taps_w, h, false, false, stream);
        launch_loop_round_bf16(v_dyn_buf.addr(), v_dyn_buf.addr(), static_cast<size_t>(rows) * taps_w, stream);
      }

      for (uint32_t kind = 0; kind < 2u; ++kind) {
        ConvArgsPod ca{};
        ca.x = (kind == 0u) ? k_raw_buf.addr() : v_raw_buf.addr();
        ca.state = conv_addr(visit.cache_slot, kind);
        ca.w = (kind == 0u) ? lw.attn.k_conv : lw.attn.v_conv;
        ca.dyn = lp.is_global ? ((kind == 0u) ? k_dyn_buf.addr() : v_dyn_buf.addr()) : 0;
        ca.out = (kind == 0u) ? k_conv_buf.addr() : v_conv_buf.addr();
        ca.x_bf16 = 1;
        ca.heads = static_cast<int32_t>(kv_heads_local);
        ca.c = static_cast<int32_t>(kv_w);
        ca.rows = static_cast<int32_t>(rows);
        ca.mode = 0;
        launch_conv(ca, 1u, stream);
      }

      const auto& cslot = cache_layout.slots[visit.cache_slot];
      const uint64_t kc = cache_buf.addr() + cslot.kv_offset;
      const uint64_t vc = kc + cslot.kv_bytes / 2u;
      const uint32_t window = lp.is_global ? 0u : cfg.sliding_window_size;
      const uint32_t chunk = lp.is_global ? kAttnGlobalChunk : kAttnSlidingChunk;
      const uint32_t stride = lp.is_global ? global_stride : sliding_stride;

      launch_attn_prep(q_raw_buf.addr(), k_conv_buf.addr(), v_conv_buf.addr(), rel_raw_buf.addr(),
                       lw.attn.q_scale, lw.attn.rel_scale, pos_buf.addr(), seg_of_buf.addr(),
                       segs_buf.addr(), q_prep_buf.addr(), rel_prep_buf.addr(), kc, vc,
                       rows, q_heads_local, kv_heads_local, cslot.ring, lp.is_global,
                       cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                       static_cast<float>(cfg.log_scaling_n_floor), cfg.log_scaling_alpha,
                       cfg.rms_norm_eps, stream);
      launch_rel_table(rel_prep_buf.addr(), lw.attn.rel_proj, rel_table_buf.addr(),
                       rows, q_heads_local, stream);
      launch_attend(q_prep_buf.addr(), kc, vc, rel_table_buf.addr(), segs_buf.addr(),
                    tiles_buf.addr(), part_o_buf.addr(), part_ml_buf.addr(), sink_buf.addr(),
                    gate_buf.addr(), pos_buf.addr(), attn_heads_buf.addr(), rows, q_heads_local,
                    kv_heads_local, cslot.ring, window, chunk, stride, part_slots, n_tiles, 1u, stream);

      launch_rowdot(attn_heads_buf.addr(), lw.attn.wo, attn_out_buf.addr(), rows, h, q_w, true, false, stream);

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
        ca.state = conv_addr(visit.cache_slot, 2u);
        ca.w = lw.attn_conv;
        ca.base = lp.boundary ? 0 : partial;
        ca.resid = t_buf.addr();
        ca.x_bf16 = 1;
        ca.heads = 1;
        ca.c = static_cast<int32_t>(h);
        ca.rows = static_cast<int32_t>(rows);
        ca.mode = 1;
        launch_conv(ca, 1u, stream);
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
        ca.state = conv_addr(visit.cache_slot, 3u);
        ca.w = lw.mlp_conv;
        ca.resid = t_buf.addr();
        ca.out = next;
        ca.x_bf16 = 1;
        ca.heads = 1;
        ca.c = static_cast<int32_t>(h);
        ca.rows = static_cast<int32_t>(rows);
        ca.mode = 2;
        launch_conv(ca, 1u, stream);
      }
      std::swap(partial, next);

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

    if (!compute_last_logits) return true;

    const uint64_t final_n3[3] = {norm, norm, norm};
    launch_mix(make_mix(partial, output_query, final_n3, hidden_buf.addr(), 1u, true, n_blocks), stream);
    const uint64_t last_h = hidden_buf.addr() + static_cast<size_t>(rows - 1u) * h * 2u;
    launch_rowdot(last_h, unembed, logits_buf.addr(), 1u, cfg.unpadded_vocab_size, h, false, false, stream);
    launch_loop_round_bf16(logits_buf.addr(), logits_buf.addr(), cfg.unpadded_vocab_size, stream);
    launch_softcap(logits_buf.addr(), cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream);
    return true;
  }

  bool forward_chunk(const int32_t* tokens, uint32_t rows, uint32_t p0,
                     bool compute_last_logits, std::string& err) {
    if (rows == 0 || rows > opts.max_prompt_rows || p0 + rows > opts.max_ctx) {
      err = "invalid chunk range";
      return false;
    }

    std::vector<int32_t> pos(rows);
    std::vector<int32_t> seg_of(rows, 0);
    for (uint32_t i = 0; i < rows; ++i) pos[i] = static_cast<int32_t>(p0 + i);
    SegPod seg{};
    seg.row0 = 0;
    seg.n = static_cast<int32_t>(rows);
    seg.p0 = static_cast<int32_t>(p0);
    seg.off = 0;

    TilePod tiles[2 * 256]{};
    const uint32_t group = q_heads_local / kv_heads_local;
    const uint32_t n_tiles = build_tiles(&seg, 1, group, tiles, 256);

    cudaMemcpyAsync(ids_buf.ptr, tokens, rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(pos_buf.ptr, pos.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(seg_of_buf.ptr, seg_of.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(segs_buf.ptr, &seg, sizeof(SegPod), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(tiles_buf.ptr, tiles, n_tiles * sizeof(TilePod), cudaMemcpyHostToDevice, stream);

    const uint32_t last_pos = p0 + rows - 1u;
    const uint32_t global_stride = attn_slots_for(true, cfg.sliding_window_size, last_pos + 1u);

    // 1-token decode CUDA Graph path (captured once per 16K context stride!).
    if (opts.use_graphs && rows == 1u) {
      const uint32_t gkey = (global_stride << 1u) | (compute_last_logits ? 1u : 0u);
      auto it = decode_graphs.find(gkey);
      if (it == decode_graphs.end()) {
        cudaStreamSynchronize(stream);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce0 = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
        if (ce0 != cudaSuccess) {
          err = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce0);
          return false;
        }
        const bool ok = launch_forward_kernels(1u, n_tiles, global_stride, compute_last_logits, err);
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

    return launch_forward_kernels(rows, n_tiles, global_stride, compute_last_logits, err);
  }

  int32_t sample_next_token(const Inkling2GenerateParams& params, std::mt19937_64& rng) {
    if (params.temperature <= 0.0f) {
      launch_top1(logits_buf.addr(), 1u, cfg.unpadded_vocab_size, cfg.unpadded_vocab_size, 0u,
                  top1_val_buf.addr(), top1_id_buf.addr(), stream);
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

  int dev = 0;
  cudaGetDevice(&dev);
  int sms = 1;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  impl_->resident_moe_blocks = query_modelopt_resident_blocks(sms);

  if (cudaStreamCreate(&impl_->stream) != cudaSuccess) {
    err = "cudaStreamCreate failed";
    return false;
  }

  // Open mesh TCP + RoCEv2 RDMA ring before/after weight load so all ranks sync cleanly.
  if (opts.world > 1u) {
    if (!impl_->mesh_link.open(opts.tp_master, opts.tp_port, opts.rank, opts.world, err)) {
      unload();
      return false;
    }
    bf::dsv41::RdmaSettings rcfg{};
    rcfg.devices = opts.rdma_devices.empty() ? std::vector<std::string>{"rocep1s0f1"} : opts.rdma_devices;
    if (!impl_->rdma_ring.init_and_connect_mesh(impl_->mesh_link, opts.rank, opts.world, rcfg, err)) {
      unload();
      return false;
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

  const cudaError_t sync_err = cudaDeviceSynchronize();
  if (sync_err != cudaSuccess) {
    err = std::string("cudaDeviceSynchronize after load failed: ") + cudaGetErrorString(sync_err);
    unload();
    return false;
  }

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
            << ", tp_attn=" << (impl_->tp_attn ? 1 : 0)
            << ", graphs=" << (opts.use_graphs ? 1 : 0)
            << ", weights=" << (impl_->total_weight_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB"
            << ", cache=" << (impl_->cache_layout.total_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB"
            << ", max_ctx=" << opts.max_ctx << ")\n";
  return true;
}

void Inkling2Engine::unload() {
  if (!impl_) return;
  impl_->clear_graphs();
  impl_->rdma_ring.shutdown();
  impl_->mesh_link.close();
  if (impl_->stream) {
    cudaStreamSynchronize(impl_->stream);
    cudaStreamDestroy(impl_->stream);
    impl_->stream = nullptr;
  }
  impl_->weight_arena.free();
  impl_->cache_buf.free();
  impl_->loaded = false;
}

const Inkling2Config& Inkling2Engine::config() const { return impl_->cfg; }
uint32_t Inkling2Engine::rank() const { return impl_->opts.rank; }
uint32_t Inkling2Engine::world() const { return impl_->opts.world; }
bool Inkling2Engine::is_loaded() const { return impl_->loaded; }

bool Inkling2Engine::generate(const std::vector<int32_t>& prompt_ids,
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

  const auto t_start = std::chrono::steady_clock::now();
  if (!impl_->bcast_cmd(MeshCmdType::Reset, 0, 0, false, nullptr, err)) return false;
  impl_->reset_state();

  uint32_t pos = 0;
  const uint32_t n_prompt = static_cast<uint32_t>(prompt_ids.size());
  while (pos < n_prompt) {
    const uint32_t chunk = std::min(impl_->opts.max_prompt_rows, n_prompt - pos);
    const bool last_chunk = (pos + chunk == n_prompt);
    if (!impl_->bcast_cmd(MeshCmdType::ForwardChunk, chunk, pos, last_chunk,
                          prompt_ids.data() + pos, err)) return false;
    if (!impl_->forward_chunk(prompt_ids.data() + pos, chunk, pos, last_chunk, err)) return false;
    pos += chunk;
    if (on_tick && !last_chunk) on_tick();
  }

  std::mt19937_64 rng(params.seed);
  int32_t next_tok = impl_->sample_next_token(params, rng);
  const auto t_prefill_end = std::chrono::steady_clock::now();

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

  for (int step = 0; step < params.max_tokens; ++step) {
    out_tokens.push_back(next_tok);
    stats.generated_tokens = out_tokens.size();
    if (is_stop(next_tok)) {
      stats.hit_eos = true;
      break;
    }
    if (on_token && !on_token(next_tok)) break;
    if (step + 1 >= params.max_tokens || pos >= impl_->opts.max_ctx) break;
    if (!impl_->bcast_cmd(MeshCmdType::ForwardChunk, 1u, pos, true, &next_tok, err)) return false;
    if (!impl_->forward_chunk(&next_tok, 1u, pos, true, err)) return false;
    ++pos;
    next_tok = impl_->sample_next_token(params, rng);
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

}  // namespace bf::inkling2
