// M2 40-layer Qwen4-35B-A3B Blackwell CUDA engine:
//  - Online GPU W8A16 compression of BF16 lm_head, 80 HC mixers, shared experts, routers, PLE proj
//  - Zero-copy cudaHostRegister(ReadOnly) PLE shards on GB10 unified memory (fallback to VRAM)
//  - Multi-threaded P-core parallel staging & upload for <15s cold load
//  - Full 40-layer static CUDA Graph capture for W=1 decode (d_pos + d_ple_hist2 + PDL)
#include "blackfold/qwen4_engine.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "blackfold/pcore_pin.hpp"
#include "blackfold/qwen4_kernels.hpp"
#include "blackfold/safetensors.hpp"

namespace bf {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

float bf16_bits_to_f32(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

struct DevAlloc {
  void* ptr = nullptr;
  size_t bytes = 0;

  DevAlloc() = default;
  ~DevAlloc() { reset(); }
  DevAlloc(const DevAlloc&) = delete;
  DevAlloc& operator=(const DevAlloc&) = delete;
  DevAlloc(DevAlloc&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  DevAlloc& operator=(DevAlloc&&) = delete;

  void reset() {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      bytes = 0;
    }
  }

  bool alloc(size_t n, std::string& err) {
    reset();
    if (n == 0) return true;
    cudaError_t ce = cudaMalloc(&ptr, n);
    if (ce != cudaSuccess) {
      err = std::string("cudaMalloc(") + std::to_string(n) + ") failed: " + cudaGetErrorString(ce);
      return false;
    }
    bytes = n;
    return true;
  }

  bool upload(const void* src, size_t n, cudaStream_t stream, std::string& err) {
    if (!alloc(n, err)) return false;
    if (n == 0) return true;
    cudaError_t ce = cudaMemcpyAsync(ptr, src, n, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) {
      err = std::string("cudaMemcpyAsync H2D failed: ") + cudaGetErrorString(ce);
      return false;
    }
    return true;
  }
};

struct HcWeights {
  const uint16_t* norm_w = nullptr;
  qwen4::Weight down;
  qwen4::Weight up;
  qwen4::Weight inject;
  bool has_inject = false;
};

struct GdnWeights {
  qwen4::Weight in_qkv;
  qwen4::Weight in_z;
  qwen4::Weight in_a;
  qwen4::Weight in_b;
  qwen4::Weight out_proj;
  const void* conv_w = nullptr;
  const float* a_log = nullptr;
  const float* dt_bias = nullptr;
  const void* norm_w = nullptr;
  int flags = 0;
};

struct QsaWeights {
  qwen4::Weight q_proj;
  qwen4::Weight k_proj;
  qwen4::Weight v_proj;
  qwen4::Weight o_proj;
  qwen4::Weight index_qk;
  const uint16_t* q_norm = nullptr;
  const uint16_t* k_norm = nullptr;
  const uint16_t* idx_q_norm = nullptr;
  const uint16_t* idx_k_norm = nullptr;
};

struct PleWeights {
  bool present = false;
  qwen4::Weight key_proj;
  qwen4::Weight value_proj;
  const float* norm_key = nullptr;
  const float* norm_query = nullptr;
  const float* norm_conv = nullptr;
  const float* conv_w = nullptr;
  qwen4::PleTable table;
};

struct LayerWeights {
  bool is_qsa = false;
  HcWeights attn_hc;
  HcWeights mlp_hc;
  GdnWeights gdn;
  QsaWeights qsa;
  PleWeights ple;
  qwen4::Weight router;
  qwen4::Weight shared_gate;
  qwen4::Weight shared_up;
  qwen4::Weight shared_down;
  qwen4::Weight shared_expert_gate;
  qwen4::ExpertTable experts;
};

struct GdnState {
  DevAlloc conv_tail;  // [3, C] BF16
  DevAlloc state;      // [NV, 128, 128] FP32
};

struct QsaState {
  DevAlloc k_cache;      // [kv_heads, max_ctx, head_dim] BF16
  DevAlloc v_cache;      // [kv_heads, max_ctx, head_dim] BF16
  DevAlloc idx_k_cache;  // [max_ctx, idx_dim] BF16
};

struct PleState {
  DevAlloc conv_tail;  // [(taps-1)*dilation, streams*hidden] BF16
  int32_t hist[2] = {0, 0};
};

}  // namespace

struct Qwen4Engine::Impl {
  SafetensorsStore store;
  RuntimeModelConfig cfg;
  Qwen4EngineOptions opts;
  Qwen4Stats stats;

  cudaStream_t stream = nullptr;
  std::vector<DevAlloc> pool;
  std::vector<void*> registered_host_ptrs;  // Unregistered in ~Impl()

  // Reusable BF16 staging buffer on device for online W8A16 quantization (freed after load)
  DevAlloc quant_stage;

  // Pinned host scalars for low-latency decode I/O
  int32_t* h_tok_in = nullptr;
  int32_t* h_tok_out = nullptr;

  // Static CUDA Graph for W=1 decode_step
  cudaGraph_t decode_graph = nullptr;
  cudaGraphExec_t decode_graph_exec = nullptr;

  const uint16_t* embed_w = nullptr;
  qwen4::Weight lm_head;
  HcWeights readout_hc;
  std::vector<LayerWeights> layers;

  std::vector<GdnState> gdn_states;
  std::vector<QsaState> qsa_states;
  PleState ple_state;
  int ple_layer = -1;
  int top_k = 8;
  int pos = 0;

  // Device-resident decode state (for static CUDA Graph replay)
  DevAlloc d_pos;         // [1] int32
  DevAlloc d_ple_hist2;   // [2] int32
  DevAlloc d_tokens;      // [R] int32
  DevAlloc d_ngram_toks;  // [R * 3] int32
  DevAlloc d_h;           // [R, S*D] BF16
  DevAlloc d_normed;      // [R, S*D] BF16
  DevAlloc d_hc_down;     // [R, lowrank] BF16
  DevAlloc d_hc_low;      // [R, lowrank] BF16
  DevAlloc d_hc_up;       // [R, S*D] BF16
  DevAlloc d_hc_inj_raw;  // [R, S] BF16
  DevAlloc d_hc_inj;      // [R, S] BF16
  DevAlloc d_mixed;       // [R, D] BF16
  DevAlloc d_branch;      // [R, D] BF16
  DevAlloc d_qkv;         // [R, max(C_gdn, 2*H*D)] BF16
  DevAlloc d_z;           // [R, max(NV*128, H*D)] BF16
  DevAlloc d_a;           // [R, NV] BF16
  DevAlloc d_b;           // [R, NV] BF16
  DevAlloc d_k_new;       // [R, kv_heads*head_dim] BF16
  DevAlloc d_v_new;       // [R, kv_heads*head_dim] BF16
  DevAlloc d_idx_qk;      // [R, (idx_h+1)*idx_dim] BF16
  DevAlloc d_router_log;  // [R, E] BF16
  DevAlloc d_picks;       // [R, top_k] int32
  DevAlloc d_weights;     // [R, top_k] BF16
  DevAlloc d_logits;      // [1, vocab] BF16
  DevAlloc d_argmax_id;   // [1] int32
  DevAlloc d_qsa_ws;
  DevAlloc d_ple_ws;
  DevAlloc d_moe_ws;

  qwen4::QsaConfig qsa_cfg;

  ~Impl() {
    if (decode_graph_exec) cudaGraphExecDestroy(decode_graph_exec);
    if (decode_graph) cudaGraphDestroy(decode_graph);
    if (stream) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    if (h_tok_in) cudaFreeHost(h_tok_in);
    if (h_tok_out) cudaFreeHost(h_tok_out);
    for (void* p : registered_host_ptrs) {
      cudaHostUnregister(p);
    }
  }

  template <typename T>
  const T* upload_raw(const void* src, size_t bytes, std::string& err) {
    DevAlloc a;
    if (!a.upload(src, bytes, stream, err)) return nullptr;
    const T* p = static_cast<const T*>(a.ptr);
    stats.device_weight_bytes += bytes;
    pool.push_back(std::move(a));
    return p;
  }

  const uint16_t* upload_bf16_tensor(const std::string& key, std::string& err) {
    const TensorView* tv = store.find(key);
    if (!tv) {
      err = "missing tensor: " + key;
      return nullptr;
    }
    if (tv->dtype != DType::BF16) {
      err = "expected BF16 for " + key;
      return nullptr;
    }
    return upload_raw<uint16_t>(tv->data, tv->nbytes, err);
  }

  const float* upload_as_f32(const std::string& key, bool add_one, std::string& err) {
    const TensorView* tv = store.find(key);
    if (!tv) {
      err = "missing tensor: " + key;
      return nullptr;
    }
    size_t count = 1;
    for (int64_t d : tv->shape) count *= static_cast<size_t>(d);
    std::vector<float> tmp(count);
    if (tv->dtype == DType::F32) {
      std::memcpy(tmp.data(), tv->data, count * sizeof(float));
      if (add_one) {
        for (float& v : tmp) v += 1.0f;
      }
    } else if (tv->dtype == DType::BF16) {
      const auto* src = reinterpret_cast<const uint16_t*>(tv->data);
      for (size_t i = 0; i < count; ++i) {
        tmp[i] = bf16_bits_to_f32(src[i]) + (add_one ? 1.0f : 0.0f);
      }
    } else {
      err = "unsupported dtype for f32 conversion: " + key;
      return nullptr;
    }
    // Synchronize before tmp goes out of scope (tiny vectors < 64 KB)
    DevAlloc a;
    if (!a.alloc(count * sizeof(float), err)) return nullptr;
    if (cudaMemcpy(a.ptr, tmp.data(), count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
      err = "cudaMemcpy f32 vector failed: " + key;
      return nullptr;
    }
    const float* p = static_cast<const float*>(a.ptr);
    stats.device_weight_bytes += count * sizeof(float);
    pool.push_back(std::move(a));
    return p;
  }

  bool load_linear(const std::string& prefix, qwen4::Weight& out, bool allow_w8a16, std::string& err) {
    const TensorView* w = store.find(prefix + ".weight");
    if (!w) {
      err = "missing weight: " + prefix + ".weight";
      return false;
    }
    if (w->dtype == DType::BF16) {
      // Online GPU BF16 -> W8A16 INT8 compression for large matrices (saves 50% bytes & bandwidth!)
      if (allow_w8a16 && opts.quantize_w8a16 && w->shape.size() == 2 &&
          w->shape[0] >= 64 && w->shape[1] >= 256) {
        const int n = static_cast<int>(w->shape[0]);
        const int k = static_cast<int>(w->shape[1]);
        if (quant_stage.bytes < w->nbytes) {
          if (!quant_stage.alloc(w->nbytes, err)) return false;
        }
        if (cudaMemcpyAsync(quant_stage.ptr, w->data, w->nbytes, cudaMemcpyHostToDevice, stream) !=
            cudaSuccess) {
          err = "H2D staging failed for W8A16 " + prefix;
          return false;
        }
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(n) * k, err) ||
            !asc.alloc(static_cast<size_t>(n) * sizeof(float), err))
          return false;
        int rc = qwen4::launch_quantize_w8a16(static_cast<const uint16_t*>(quant_stage.ptr),
                                              static_cast<int8_t*>(aq.ptr),
                                              static_cast<float*>(asc.ptr), n, k, stream);
        if (rc != 0) {
          err = "launch_quantize_w8a16 failed for " + prefix + ": " +
                cudaGetErrorString(static_cast<cudaError_t>(rc));
          return false;
        }
        out.format = qwen4::WeightFormat::W8A16;
        out.weight = aq.ptr;
        out.scale = nullptr;
        out.global_scale = 1.0f;
        out.row_scale = static_cast<const float*>(asc.ptr);
        stats.device_weight_bytes += aq.bytes + asc.bytes;
        pool.push_back(std::move(aq));
        pool.push_back(std::move(asc));
        return true;
      }

      out.format = qwen4::WeightFormat::BF16;
      out.weight = upload_raw<uint16_t>(w->data, w->nbytes, err);
      out.scale = nullptr;
      out.global_scale = 1.0f;
      out.row_scale = nullptr;
      return out.weight != nullptr;
    }
    if (w->dtype == DType::F8_E4M3) {
      const TensorView* s = store.find(prefix + ".weight_scale");
      if (!s || s->dtype != DType::U8) {
        err = "missing MXFP8 U8 weight_scale for " + prefix;
        return false;
      }
      out.format = qwen4::WeightFormat::MXFP8;
      out.weight = upload_raw<uint8_t>(w->data, w->nbytes, err);
      if (!out.weight) return false;
      out.scale = upload_raw<uint8_t>(s->data, s->nbytes, err);
      out.global_scale = 1.0f;
      out.row_scale = nullptr;
      return out.scale != nullptr;
    }
    if (w->dtype == DType::U8) {
      const TensorView* s = store.find(prefix + ".weight_scale");
      const TensorView* s2 = store.find(prefix + ".weight_scale_2");
      if (!s || s->dtype != DType::F8_E4M3 || !s2 || s2->dtype != DType::F32) {
        err = "missing NVFP4 weight_scale / weight_scale_2 for " + prefix;
        return false;
      }
      out.format = qwen4::WeightFormat::NVFP4;
      out.weight = upload_raw<uint8_t>(w->data, w->nbytes, err);
      if (!out.weight) return false;
      out.scale = upload_raw<uint8_t>(s->data, s->nbytes, err);
      if (!out.scale) return false;
      std::memcpy(&out.global_scale, s2->data, sizeof(float));
      out.row_scale = nullptr;
      return true;
    }
    err = "unsupported weight dtype for " + prefix;
    return false;
  }

  bool load_hc(const std::string& prefix, bool has_inject, HcWeights& hc, std::string& err) {
    hc.norm_w = upload_bf16_tensor(prefix + ".hc_norm.weight", err);
    if (!hc.norm_w) return false;
    if (!load_linear(prefix + ".input_mix_weight_down", hc.down, /*allow_w8a16=*/true, err)) return false;
    if (!load_linear(prefix + ".input_mix_weight_up", hc.up, /*allow_w8a16=*/true, err)) return false;
    hc.has_inject = has_inject;
    if (has_inject) {
      // block_inject_weight is tiny [4, 8192] (64 KB) — keep exact BF16
      if (!load_linear(prefix + ".block_inject_weight", hc.inject, /*allow_w8a16=*/false, err)) return false;
    }
    return true;
  }

  // Parallel multi-threaded staging + async H2D upload across all 40 layers of NVFP4 experts!
  bool load_all_experts_parallel(const std::string& pre, int L, std::string& err) {
    const int E = static_cast<int>(cfg.num_experts);
    const char* projs[3] = {"gate_proj", "up_proj", "down_proj"};

    struct LayerExpertPlan {
      DevAlloc w_dev[3];
      DevAlloc s_dev[3];
      std::vector<const uint8_t*> w_ptrs[3];
      std::vector<const uint8_t*> s_ptrs[3];
      std::vector<float> gs[3];
      std::vector<const TensorView*> wtv[3];
      std::vector<const TensorView*> stv[3];
      size_t total_w[3] = {0, 0, 0};
      size_t total_s[3] = {0, 0, 0};
    };

    std::vector<LayerExpertPlan> plans(L);
    for (int i = 0; i < L; ++i) {
      std::string lpre = pre + "layers." + std::to_string(i);
      auto& pl = plans[i];
      for (int p = 0; p < 3; ++p) {
        pl.w_ptrs[p].resize(E);
        pl.s_ptrs[p].resize(E);
        pl.gs[p].resize(E);
        pl.wtv[p].resize(E);
        pl.stv[p].resize(E);
        for (int e = 0; e < E; ++e) {
          std::string key = lpre + ".mlp.experts." + std::to_string(e) + "." + projs[p];
          pl.wtv[p][e] = store.find(key + ".weight");
          pl.stv[p][e] = store.find(key + ".weight_scale");
          const TensorView* s2 = store.find(key + ".weight_scale_2");
          if (!pl.wtv[p][e] || !pl.stv[p][e] || !s2) {
            err = "missing expert NVFP4 tensor: " + key;
            return false;
          }
          std::memcpy(&pl.gs[p][e], s2->data, sizeof(float));
          pl.total_w[p] += pl.wtv[p][e]->nbytes;
          pl.total_s[p] += pl.stv[p][e]->nbytes;
        }
        if (!pl.w_dev[p].alloc(pl.total_w[p], err) || !pl.s_dev[p].alloc(pl.total_s[p], err)) {
          return false;
        }
        stats.device_weight_bytes += pl.total_w[p] + pl.total_s[p];
      }
    }

    // Parallel host-pack & direct H2D copy across 8 worker threads (saturates NVMe + LPDDR5X).
    const int nthreads = std::min(8, L);
    std::atomic<int> next_layer{0};
    std::atomic<bool> failed{false};

    auto worker_fn = [&]() {
      if (opts.pin_pcores) pin_to_gb10_pcores(false);
      cudaSetDevice(0);
      cudaStream_t local_stream = nullptr;
      if (cudaStreamCreateWithFlags(&local_stream, cudaStreamNonBlocking) != cudaSuccess) {
        failed.store(true);
        return;
      }
      // Reuse thread-local pinned staging buffers (zero per-layer page-fault overhead!)
      uint8_t* stage_w = nullptr;
      uint8_t* stage_s = nullptr;
      size_t stage_w_cap = 0, stage_s_cap = 0;

      while (!failed.load()) {
        int i = next_layer.fetch_add(1);
        if (i >= L) break;
        auto& pl = plans[i];
        for (int p = 0; p < 3; ++p) {
          if (pl.total_w[p] > stage_w_cap) {
            if (stage_w) cudaFreeHost(stage_w);
            if (cudaMallocHost(&stage_w, pl.total_w[p]) != cudaSuccess) {
              failed.store(true);
              break;
            }
            stage_w_cap = pl.total_w[p];
          }
          if (pl.total_s[p] > stage_s_cap) {
            if (stage_s) cudaFreeHost(stage_s);
            if (cudaMallocHost(&stage_s, pl.total_s[p]) != cudaSuccess) {
              failed.store(true);
              break;
            }
            stage_s_cap = pl.total_s[p];
          }
          auto* wbase = static_cast<uint8_t*>(pl.w_dev[p].ptr);
          auto* sbase = static_cast<uint8_t*>(pl.s_dev[p].ptr);
          size_t wo = 0, so = 0;
          for (int e = 0; e < E; ++e) {
            std::memcpy(stage_w + wo, pl.wtv[p][e]->data, pl.wtv[p][e]->nbytes);
            std::memcpy(stage_s + so, pl.stv[p][e]->data, pl.stv[p][e]->nbytes);
            pl.w_ptrs[p][e] = wbase + wo;
            pl.s_ptrs[p][e] = sbase + so;
            wo += pl.wtv[p][e]->nbytes;
            so += pl.stv[p][e]->nbytes;
          }
          if (cudaMemcpyAsync(wbase, stage_w, pl.total_w[p], cudaMemcpyHostToDevice, local_stream) != cudaSuccess ||
              cudaMemcpyAsync(sbase, stage_s, pl.total_s[p], cudaMemcpyHostToDevice, local_stream) != cudaSuccess ||
              cudaStreamSynchronize(local_stream) != cudaSuccess) {
            failed.store(true);
            break;
          }
        }
      }
      if (stage_w) cudaFreeHost(stage_w);
      if (stage_s) cudaFreeHost(stage_s);
      cudaStreamDestroy(local_stream);
    };

    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) threads.emplace_back(worker_fn);
    for (auto& th : threads) th.join();
    if (failed.load()) {
      err = "parallel NVFP4 expert upload failed";
      return false;
    }

    for (int i = 0; i < L; ++i) {
      auto& pl = plans[i];
      auto& tbl = layers[i].experts;
      tbl.num_experts = E;
      for (int p = 0; p < 3; ++p) {
        pool.push_back(std::move(pl.w_dev[p]));
        pool.push_back(std::move(pl.s_dev[p]));
      }
      tbl.gate_w = upload_raw<const uint8_t*>(pl.w_ptrs[0].data(), E * sizeof(const uint8_t*), err);
      tbl.gate_s = upload_raw<const uint8_t*>(pl.s_ptrs[0].data(), E * sizeof(const uint8_t*), err);
      tbl.gate_gs = upload_raw<float>(pl.gs[0].data(), E * sizeof(float), err);
      tbl.up_w = upload_raw<const uint8_t*>(pl.w_ptrs[1].data(), E * sizeof(const uint8_t*), err);
      tbl.up_s = upload_raw<const uint8_t*>(pl.s_ptrs[1].data(), E * sizeof(const uint8_t*), err);
      tbl.up_gs = upload_raw<float>(pl.gs[1].data(), E * sizeof(float), err);
      tbl.down_w = upload_raw<const uint8_t*>(pl.w_ptrs[2].data(), E * sizeof(const uint8_t*), err);
      tbl.down_s = upload_raw<const uint8_t*>(pl.s_ptrs[2].data(), E * sizeof(const uint8_t*), err);
      tbl.down_gs = upload_raw<float>(pl.gs[2].data(), E * sizeof(float), err);
      if (!tbl.gate_w || !tbl.down_gs) return false;
    }
    return true;
  }

  bool load_ple(const std::string& lpre, PleWeights& ple, std::string& err) {
    const std::string ppre = lpre + ".ple";
    if (!load_linear(ppre + ".key_proj", ple.key_proj, /*allow_w8a16=*/true, err)) return false;
    if (!load_linear(ppre + ".value_proj", ple.value_proj, /*allow_w8a16=*/true, err)) return false;
    ple.norm_key = upload_as_f32(ppre + ".norm_key.weight", /*add_one=*/true, err);
    ple.norm_query = upload_as_f32(ppre + ".norm_query.weight", /*add_one=*/true, err);
    ple.norm_conv = upload_as_f32(ppre + ".norm_conv.weight", /*add_one=*/true, err);
    ple.conv_w = upload_as_f32(ppre + ".conv1d.weight", /*add_one=*/false, err);
    if (!ple.norm_key || !ple.norm_query || !ple.norm_conv || !ple.conv_w) return false;

    const std::string epre = ppre + ".ple_embedding";
    const TensorView* mult = store.find(epre + ".layer_multipliers");
    const TensorView* offs = store.find(epre + ".ngram_heads_offsets");
    const TensorView* vszs = store.find(epre + ".ngram_heads_vocab_sizes");
    const TensorView* gs2 = store.find(epre + ".ngram_embedding.weight_scale_2");
    if (!mult || !offs || !vszs || !gs2) {
      err = "missing PLE metadata tensors under " + epre;
      return false;
    }

    const int n_shards = static_cast<int>(cfg.split_ngram_parts > 0 ? cfg.split_ngram_parts : 128);
    const int heads = static_cast<int>(offs->shape[0]);
    const int max_n = static_cast<int>(mult->shape[0]);
    const int hpn = static_cast<int>(cfg.heads_per_ngram > 0 ? cfg.heads_per_ngram : 8);

    float global_scale = 1.0f;
    std::memcpy(&global_scale, gs2->data, sizeof(float));
    std::vector<float> shard_gs(n_shards, global_scale);
    std::vector<int32_t> head_order(heads);
    for (int h = 0; h < heads; ++h) head_order[h] = 2 + (h / hpn);

    // Attempt zero-copy cudaHostRegister(ReadOnly | Mapped) on shards holding PLE tensors!
    auto shards = store.mapped_shards();
    std::vector<std::pair<const uint8_t*, const uint8_t*>> reg_map;  // (host_base, dev_base)
    std::vector<size_t> reg_lens;
    bool zero_copy_ok = false;

    if (opts.zero_copy_ple && !shards.empty()) {
      // Find which mmap'd shards actually contain PLE tensors
      const TensorView* s0 = store.find(epre + ".ngram_embedding.shard_0.weight");
      if (s0) {
        bool all_ok = true;
        for (const auto& sh : shards) {
          const auto* base = static_cast<const uint8_t*>(sh.base);
          const auto* end = base + sh.len;
          // Check if any PLE shard pointer falls inside [base, end)
          bool has_ple_tensor = false;
          for (int s = 0; s < n_shards; ++s) {
            const TensorView* tw = store.find(epre + ".ngram_embedding.shard_" + std::to_string(s) + ".weight");
            if (tw && tw->data >= base && tw->data < end) {
              has_ple_tensor = true;
              break;
            }
          }
          if (!has_ple_tensor) continue;
          cudaError_t ce = cudaHostRegister(const_cast<void*>(sh.base), sh.len,
                                            cudaHostRegisterReadOnly | cudaHostRegisterMapped);
          if (ce != cudaSuccess) {
            (void)cudaGetLastError();  // Clear sticky CUDA error before fallback!
            std::fprintf(stderr, "blackfold: PLE cudaHostRegister(%s, %zu) fallback: %s\n",
                         sh.filename.c_str(), sh.len, cudaGetErrorString(ce));
            all_ok = false;
            break;
          }
          void* dptr = nullptr;
          cudaError_t dce = cudaHostGetDevicePointer(&dptr, const_cast<void*>(sh.base), 0);
          if (dce != cudaSuccess || !dptr) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "blackfold: PLE cudaHostGetDevicePointer fallback: %s\n",
                         cudaGetErrorString(dce));
            cudaHostUnregister(const_cast<void*>(sh.base));
            all_ok = false;
            break;
          }
          registered_host_ptrs.push_back(const_cast<void*>(sh.base));
          reg_map.push_back({base, static_cast<const uint8_t*>(dptr)});
          reg_lens.push_back(sh.len);
        }
        if (all_ok && !reg_map.empty()) {
          zero_copy_ok = true;
        } else {
          for (void* p : registered_host_ptrs) cudaHostUnregister(p);
          registered_host_ptrs.clear();
          reg_map.clear();
          reg_lens.clear();
        }
      }
    }

    auto host_to_dev = [&](const uint8_t* hptr) -> const uint8_t* {
      for (size_t k = 0; k < reg_map.size(); ++k) {
        if (hptr >= reg_map[k].first && hptr < reg_map[k].first + reg_lens[k]) {
          return reg_map[k].second + (hptr - reg_map[k].first);
        }
      }
      return nullptr;
    };

    std::vector<const uint8_t*> sw(n_shards), ss(n_shards);
    long long rows_per_shard = 0;
    for (int s = 0; s < n_shards; ++s) {
      std::string sp = epre + ".ngram_embedding.shard_" + std::to_string(s);
      const TensorView* tw = store.find(sp + ".weight");
      const TensorView* ts = store.find(sp + ".weight_scale");
      if (!tw || !ts) {
        err = "missing PLE shard " + sp;
        return false;
      }
      if (s == 0) rows_per_shard = tw->shape[0];
      if (zero_copy_ok) {
        sw[s] = host_to_dev(tw->data);
        ss[s] = host_to_dev(ts->data);
        if (!sw[s] || !ss[s]) {
          zero_copy_ok = false;
        }
      }
      if (!zero_copy_ok) {
        sw[s] = upload_raw<uint8_t>(tw->data, tw->nbytes, err);
        if (!sw[s]) return false;
        ss[s] = upload_raw<uint8_t>(ts->data, ts->nbytes, err);
        if (!ss[s]) return false;
      }
    }
    stats.ple_zero_copy_active = zero_copy_ok;

    ple.table.shard_weight = upload_raw<const uint8_t*>(sw.data(), n_shards * sizeof(const uint8_t*), err);
    ple.table.shard_scale = upload_raw<const uint8_t*>(ss.data(), n_shards * sizeof(const uint8_t*), err);
    ple.table.shard_global_scale = upload_raw<float>(shard_gs.data(), n_shards * sizeof(float), err);
    ple.table.multipliers = upload_raw<int64_t>(mult->data, mult->nbytes, err);
    ple.table.offsets = upload_raw<int64_t>(offs->data, offs->nbytes, err);
    ple.table.vocab_sizes = upload_raw<int64_t>(vszs->data, vszs->nbytes, err);
    ple.table.head_order = upload_raw<int32_t>(head_order.data(), heads * sizeof(int32_t), err);
    ple.table.heads = heads;
    ple.table.head_dim = 128;
    ple.table.max_n = max_n;
    ple.table.n_shards = n_shards;
    ple.table.rows_per_shard = rows_per_shard;
    ple.present = true;
    return ple.table.shard_weight && ple.table.head_order;
  }

  bool load(const std::string& model_dir, const Qwen4EngineOptions& options, std::string& err) {
    auto t0 = Clock::now();
    opts = options;
    if (opts.pin_pcores) pin_to_gb10_pcores(true);

    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
      err = "cudaStreamCreateWithFlags failed";
      return false;
    }
    if (cudaMallocHost(&h_tok_in, sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_tok_out, sizeof(int32_t)) != cudaSuccess) {
      err = "cudaMallocHost failed for decode scalars";
      return false;
    }
    if (!store.open(model_dir, err)) return false;
    cfg = store.config();
    if (cfg.hidden_size <= 0 || cfg.num_hidden_layers <= 0) {
      err = "invalid config.json dimensions";
      return false;
    }

    top_k = opts.override_top_k > 0 ? opts.override_top_k
                                    : static_cast<int>(cfg.num_experts_per_tok > 0 ? cfg.num_experts_per_tok : 8);

    const std::string pre = "model.language_model.";
    embed_w = upload_bf16_tensor(pre + "embed_tokens.weight", err);
    if (!embed_w) return false;
    if (!load_linear("lm_head", lm_head, /*allow_w8a16=*/true, err)) return false;
    if (!load_hc(pre + "hyper_connection_mixer", /*has_inject=*/false, readout_hc, err)) return false;

    const int L = static_cast<int>(cfg.num_hidden_layers);
    layers.resize(L);
    gdn_states.resize(L);
    qsa_states.resize(L);

    const int NK = static_cast<int>(cfg.linear_num_key_heads);
    const int NV = static_cast<int>(cfg.linear_num_value_heads);
    const int C_gdn = 2 * NK * 128 + NV * 128;

    qsa_cfg.heads = static_cast<int>(cfg.num_attention_heads);
    qsa_cfg.kv_heads = static_cast<int>(cfg.num_key_value_heads);
    qsa_cfg.head_dim = static_cast<int>(cfg.head_dim);
    qsa_cfg.rotary_dim = static_cast<int>(std::llround(cfg.head_dim * cfg.partial_rotary_factor));
    qsa_cfg.rope_theta = static_cast<float>(cfg.rope_theta > 0 ? cfg.rope_theta : 10000000.0);
    qsa_cfg.index_heads = static_cast<int>(cfg.indexer_n_heads);
    qsa_cfg.index_head_dim = static_cast<int>(cfg.indexer_head_dim);
    qsa_cfg.budget = static_cast<int>(cfg.indexer_budget);
    qsa_cfg.compress_ratio = static_cast<int>(cfg.indexer_compress_ratio);
    qsa_cfg.eps = static_cast<float>(cfg.rms_norm_eps);
    qsa_cfg.centered_norm = 1;

    // 1. Load non-expert layer weights & allocate KV/GDN states
    for (int i = 0; i < L; ++i) {
      std::string lpre = pre + "layers." + std::to_string(i);
      LayerWeights& lw = layers[i];
      lw.is_qsa = (i < static_cast<int>(cfg.layer_types.size()) && cfg.layer_types[i] == "full_attention");

      if (!load_hc(lpre + ".attn_hyper_connection", true, lw.attn_hc, err)) return false;
      if (!load_hc(lpre + ".mlp_hyper_connection", true, lw.mlp_hc, err)) return false;

      if (lw.is_qsa) {
        std::string sp = lpre + ".self_attn";
        if (!load_linear(sp + ".q_proj", lw.qsa.q_proj, true, err)) return false;
        if (!load_linear(sp + ".k_proj", lw.qsa.k_proj, true, err)) return false;
        if (!load_linear(sp + ".v_proj", lw.qsa.v_proj, true, err)) return false;
        if (!load_linear(sp + ".o_proj", lw.qsa.o_proj, true, err)) return false;
        if (!load_linear(sp + ".indexer.index_qk_proj", lw.qsa.index_qk, true, err)) return false;
        lw.qsa.q_norm = upload_bf16_tensor(sp + ".q_norm.weight", err);
        lw.qsa.k_norm = upload_bf16_tensor(sp + ".k_norm.weight", err);
        lw.qsa.idx_q_norm = upload_bf16_tensor(sp + ".indexer.q_layernorm.weight", err);
        lw.qsa.idx_k_norm = upload_bf16_tensor(sp + ".indexer.k_layernorm.weight", err);
        if (!lw.qsa.q_norm || !lw.qsa.k_norm || !lw.qsa.idx_q_norm || !lw.qsa.idx_k_norm) return false;

        size_t kv_bytes = static_cast<size_t>(qsa_cfg.kv_heads) * opts.max_ctx * qsa_cfg.head_dim * sizeof(uint16_t);
        size_t ik_bytes = static_cast<size_t>(opts.max_ctx) * qsa_cfg.index_head_dim * sizeof(uint16_t);
        if (!qsa_states[i].k_cache.alloc(kv_bytes, err) ||
            !qsa_states[i].v_cache.alloc(kv_bytes, err) ||
            !qsa_states[i].idx_k_cache.alloc(ik_bytes, err))
          return false;
        stats.device_kv_bytes += 2 * kv_bytes + ik_bytes;
      } else {
        std::string lp = lpre + ".linear_attn";
        if (!load_linear(lp + ".in_proj_qkv", lw.gdn.in_qkv, true, err)) return false;
        if (!load_linear(lp + ".in_proj_z", lw.gdn.in_z, true, err)) return false;
        if (!load_linear(lp + ".in_proj_a", lw.gdn.in_a, false, err)) return false;
        if (!load_linear(lp + ".in_proj_b", lw.gdn.in_b, false, err)) return false;
        if (!load_linear(lp + ".out_proj", lw.gdn.out_proj, true, err)) return false;
        const TensorView* cw = store.find(lp + ".conv1d.weight");
        const TensorView* nw = store.find(lp + ".norm.weight");
        if (!cw || !nw) {
          err = "missing GDN conv/norm at layer " + std::to_string(i);
          return false;
        }
        lw.gdn.conv_w = upload_raw<uint8_t>(cw->data, cw->nbytes, err);
        lw.gdn.norm_w = upload_raw<uint8_t>(nw->data, nw->nbytes, err);
        lw.gdn.a_log = upload_as_f32(lp + ".A_log", false, err);
        lw.gdn.dt_bias = upload_as_f32(lp + ".dt_bias", false, err);
        if (!lw.gdn.conv_w || !lw.gdn.norm_w || !lw.gdn.a_log || !lw.gdn.dt_bias) return false;
        lw.gdn.flags = (cw->dtype == DType::F32 ? 1 : 8) | (nw->dtype == DType::F32 ? 2 : 0);

        size_t ct_bytes = static_cast<size_t>(3) * C_gdn * sizeof(uint16_t);
        size_t st_bytes = static_cast<size_t>(NV) * 128 * 128 * sizeof(float);
        if (!gdn_states[i].conv_tail.alloc(ct_bytes, err) ||
            !gdn_states[i].state.alloc(st_bytes, err))
          return false;
        stats.device_kv_bytes += ct_bytes + st_bytes;
      }

      if (store.find(lpre + ".ple.key_proj.weight") != nullptr) {
        if (!load_ple(lpre, lw.ple, err)) return false;
        ple_layer = i;
        int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
        int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
        size_t pt_bytes = static_cast<size_t>((taps - 1) * dil) * cfg.hc_count * cfg.hidden_size * sizeof(uint16_t);
        if (!ple_state.conv_tail.alloc(pt_bytes, err)) return false;
        stats.device_kv_bytes += pt_bytes;
      }

      if (!load_linear(lpre + ".mlp.gate", lw.router, /*allow_w8a16=*/true, err)) return false;
      if (!load_linear(lpre + ".mlp.shared_expert.gate_proj", lw.shared_gate, true, err)) return false;
      if (!load_linear(lpre + ".mlp.shared_expert.up_proj", lw.shared_up, true, err)) return false;
      if (!load_linear(lpre + ".mlp.shared_expert.down_proj", lw.shared_down, true, err)) return false;
      if (!load_linear(lpre + ".mlp.shared_expert_gate", lw.shared_expert_gate, false, err)) return false;
    }

    // Free W8A16 quantization staging buffer before uploading experts
    cudaStreamSynchronize(stream);
    quant_stage.reset();

    // 2. Parallel multi-threaded upload of all 40 layers of NVFP4 experts
    if (!load_all_experts_parallel(pre, L, err)) return false;

    // 3. Allocate reusable activation & workspace buffers
    const int R = opts.max_batch_rows;
    const int D = static_cast<int>(cfg.hidden_size);
    const int S = static_cast<int>(cfg.hc_count);
    const int W = D * S;
    const int LR = static_cast<int>(cfg.hc_lowrank);
    const int E = static_cast<int>(cfg.num_experts);
    const int MI = static_cast<int>(cfg.moe_intermediate_size);
    const int SI = static_cast<int>(cfg.shared_expert_intermediate_size);

    if (!d_pos.alloc(sizeof(int32_t), err) ||
        !d_ple_hist2.alloc(2 * sizeof(int32_t), err) ||
        !d_tokens.alloc(R * sizeof(int32_t), err) ||
        !d_ngram_toks.alloc(R * 3 * sizeof(int32_t), err) ||
        !d_h.alloc(static_cast<size_t>(R) * W * 2, err) ||
        !d_normed.alloc(static_cast<size_t>(R) * W * 2, err) ||
        !d_hc_down.alloc(static_cast<size_t>(R) * LR * 2, err) ||
        !d_hc_low.alloc(static_cast<size_t>(R) * LR * 2, err) ||
        !d_hc_up.alloc(static_cast<size_t>(R) * W * 2, err) ||
        !d_hc_inj_raw.alloc(static_cast<size_t>(R) * S * 2, err) ||
        !d_hc_inj.alloc(static_cast<size_t>(R) * S * 2, err) ||
        !d_mixed.alloc(static_cast<size_t>(R) * D * 2, err) ||
        !d_branch.alloc(static_cast<size_t>(R) * D * 2, err) ||
        !d_qkv.alloc(static_cast<size_t>(R) * std::max(C_gdn, 2 * qsa_cfg.heads * qsa_cfg.head_dim) * 2, err) ||
        !d_z.alloc(static_cast<size_t>(R) * std::max(NV * 128, qsa_cfg.heads * qsa_cfg.head_dim) * 2, err) ||
        !d_a.alloc(static_cast<size_t>(R) * NV * 2, err) ||
        !d_b.alloc(static_cast<size_t>(R) * NV * 2, err) ||
        !d_k_new.alloc(static_cast<size_t>(R) * qsa_cfg.kv_heads * qsa_cfg.head_dim * 2, err) ||
        !d_v_new.alloc(static_cast<size_t>(R) * qsa_cfg.kv_heads * qsa_cfg.head_dim * 2, err) ||
        !d_idx_qk.alloc(static_cast<size_t>(R) * (qsa_cfg.index_heads + 1) * qsa_cfg.index_head_dim * 2, err) ||
        !d_router_log.alloc(static_cast<size_t>(R) * E * 2, err) ||
        !d_picks.alloc(static_cast<size_t>(R) * top_k * sizeof(int32_t), err) ||
        !d_weights.alloc(static_cast<size_t>(R) * top_k * 2, err) ||
        !d_logits.alloc(static_cast<size_t>(cfg.vocab_size) * 2, err) ||
        !d_argmax_id.alloc(sizeof(int32_t), err) ||
        !d_qsa_ws.alloc(qwen4::qsa_workspace_bytes(R, opts.max_ctx, qsa_cfg), err) ||
        !d_ple_ws.alloc(qwen4::ple_step_workspace_bytes(R, S, D, 2048), err) ||
        !d_moe_ws.alloc(qwen4::moe_workspace_bytes(R, D, MI, SI, top_k), err)) {
      return false;
    }

    reset();
    cudaDeviceSynchronize();
    stats.load_ms = elapsed_ms(t0);

    // 4. Pre-capture static 40-layer W=1 CUDA Graph!
    if (opts.use_cuda_graph) {
      auto tg0 = Clock::now();
      if (!capture_decode_graph(err)) {
        // Non-fatal fallback to eager decode if capture ever fails
        std::fprintf(stderr, "blackfold: CUDA Graph capture fallback (%s)\n", err.c_str());
        err.clear();
        stats.cuda_graph_active = false;
      } else {
        stats.cuda_graph_active = true;
        stats.graph_capture_ms = elapsed_ms(tg0);
      }
      reset();
    }

    return true;
  }

  void sync_dev_state_from_host() {
    int32_t p32 = static_cast<int32_t>(pos);
    cudaMemcpyAsync(d_pos.ptr, &p32, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_ple_hist2.ptr, ple_state.hist, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
  }

  void reset() {
    pos = 0;
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
    ple_state.hist[0] = eos;
    ple_state.hist[1] = eos;
    if (ple_state.conv_tail.ptr) {
      cudaMemsetAsync(ple_state.conv_tail.ptr, 0, ple_state.conv_tail.bytes, stream);
    }
    for (auto& g : gdn_states) {
      if (g.conv_tail.ptr) cudaMemsetAsync(g.conv_tail.ptr, 0, g.conv_tail.bytes, stream);
      if (g.state.ptr) cudaMemsetAsync(g.state.ptr, 0, g.state.bytes, stream);
    }
    sync_dev_state_from_host();
    cudaStreamSynchronize(stream);
  }

  bool run_hc(const HcWeights& hc, int rows, std::string& err) {
    const int D = static_cast<int>(cfg.hidden_size);
    const int S = static_cast<int>(cfg.hc_count);
    const int W = D * S;
    const int LR = static_cast<int>(cfg.hc_lowrank);
    const float eps = static_cast<float>(cfg.rms_norm_eps);

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };

    if (!check(qwen4::launch_hc_norm_streams(static_cast<const uint16_t*>(d_h.ptr), hc.norm_w,
                                             static_cast<uint16_t*>(d_normed.ptr), rows, D, S, eps,
                                             1, stream),
               "hc_norm_streams"))
      return false;
    if (!check(qwen4::launch_gemv(hc.down, static_cast<const uint16_t*>(d_normed.ptr),
                                  static_cast<uint16_t*>(d_hc_down.ptr), nullptr, rows, LR, W, stream),
               "hc_down"))
      return false;
    if (!check(qwen4::launch_hc_act(static_cast<const uint16_t*>(d_hc_down.ptr),
                                    static_cast<uint16_t*>(d_hc_low.ptr),
                                    static_cast<long long>(rows) * LR, S, 0, stream),
               "hc_act_low"))
      return false;
    if (!check(qwen4::launch_gemv(hc.up, static_cast<const uint16_t*>(d_hc_low.ptr),
                                  static_cast<uint16_t*>(d_hc_up.ptr), nullptr, rows, W, LR, stream),
               "hc_up"))
      return false;
    if (!check(qwen4::launch_hc_mix_gated(static_cast<const uint16_t*>(d_normed.ptr),
                                          static_cast<const uint16_t*>(d_hc_up.ptr),
                                          static_cast<uint16_t*>(d_mixed.ptr), rows, D, S, stream),
               "hc_mix_gated"))
      return false;
    if (hc.has_inject) {
      if (!check(qwen4::launch_gemv(hc.inject, static_cast<const uint16_t*>(d_normed.ptr),
                                    static_cast<uint16_t*>(d_hc_inj_raw.ptr), nullptr, rows, S, W, stream),
                 "hc_inject"))
        return false;
      if (!check(qwen4::launch_hc_act(static_cast<const uint16_t*>(d_hc_inj_raw.ptr),
                                      static_cast<uint16_t*>(d_hc_inj.ptr),
                                      static_cast<long long>(rows) * S, S, 1, stream),
                 "hc_act_inj"))
        return false;
    }
    return true;
  }

  // Enqueues the full 40-layer forward pass for `rows` (if devpos_decode==true, rows MUST be 1
  // and reads d_tokens[0], d_pos[0], d_ple_hist2[0..1] strictly on device — CUDA Graph safe!).
  bool enqueue_forward(int rows, bool devpos_decode, bool compute_next, std::string& err) {
    const int D = static_cast<int>(cfg.hidden_size);
    const int S = static_cast<int>(cfg.hc_count);
    const int V = static_cast<int>(cfg.vocab_size);
    const int L = static_cast<int>(cfg.num_hidden_layers);
    const int NK = static_cast<int>(cfg.linear_num_key_heads);
    const int NV = static_cast<int>(cfg.linear_num_value_heads);
    const int C_gdn = 2 * NK * 128 + NV * 128;
    const int E = static_cast<int>(cfg.num_experts);
    const int MI = static_cast<int>(cfg.moe_intermediate_size);
    const int SI = static_cast<int>(cfg.shared_expert_intermediate_size);
    const float eps = static_cast<float>(cfg.rms_norm_eps);
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };

    if (devpos_decode && ple_layer >= 0) {
      if (!check(qwen4::launch_ple_decode_prep(static_cast<const int32_t*>(d_tokens.ptr),
                                               static_cast<int32_t*>(d_ple_hist2.ptr),
                                               static_cast<int32_t*>(d_ngram_toks.ptr), eos, stream),
                 "ple_decode_prep"))
        return false;
    }

    if (!check(qwen4::launch_embed_lookup(static_cast<const int32_t*>(d_tokens.ptr), embed_w,
                                          static_cast<uint16_t*>(d_h.ptr), rows, D, S, V, stream),
               "embed"))
      return false;

    for (int i = 0; i < L; ++i) {
      const LayerWeights& lw = layers[i];
      if (lw.ple.present) {
        int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
        int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
        if (!check(qwen4::launch_ple_step(static_cast<const int32_t*>(d_ngram_toks.ptr),
                                          lw.ple.table, lw.ple.key_proj, lw.ple.value_proj,
                                          static_cast<const uint16_t*>(d_h.ptr), lw.ple.norm_key,
                                          lw.ple.norm_query, lw.ple.norm_conv, lw.ple.conv_w,
                                          static_cast<uint16_t*>(ple_state.conv_tail.ptr),
                                          static_cast<uint16_t*>(d_h.ptr), d_ple_ws.ptr, eps, rows,
                                          S, D, taps, dil, stream),
                   "ple_step"))
          return false;
      }

      if (!run_hc(lw.attn_hc, rows, err)) return false;

      if (lw.is_qsa) {
        const auto& q = lw.qsa;
        auto& qs = qsa_states[i];
        if (!check(qwen4::launch_gemv(q.q_proj, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_qkv.ptr), nullptr, rows,
                                      2 * qsa_cfg.heads * qsa_cfg.head_dim, D, stream),
                   "qsa_q"))
          return false;
        if (!check(qwen4::launch_gemv(q.k_proj, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_k_new.ptr), nullptr, rows,
                                      qsa_cfg.kv_heads * qsa_cfg.head_dim, D, stream),
                   "qsa_k"))
          return false;
        if (!check(qwen4::launch_gemv(q.v_proj, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_v_new.ptr), nullptr, rows,
                                      qsa_cfg.kv_heads * qsa_cfg.head_dim, D, stream),
                   "qsa_v"))
          return false;
        if (!check(qwen4::launch_gemv(q.index_qk, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_idx_qk.ptr), nullptr, rows,
                                      (qsa_cfg.index_heads + 1) * qsa_cfg.index_head_dim, D, stream),
                   "qsa_idx"))
          return false;
        if (devpos_decode) {
          if (!check(qwen4::launch_qsa_decode_devpos(
                         static_cast<const uint16_t*>(d_qkv.ptr),
                         static_cast<const uint16_t*>(d_k_new.ptr),
                         static_cast<const uint16_t*>(d_v_new.ptr),
                         static_cast<const uint16_t*>(d_idx_qk.ptr), q.q_norm, q.k_norm,
                         q.idx_q_norm, q.idx_k_norm, static_cast<uint16_t*>(qs.k_cache.ptr),
                         static_cast<uint16_t*>(qs.v_cache.ptr),
                         static_cast<uint16_t*>(qs.idx_k_cache.ptr),
                         static_cast<uint16_t*>(d_z.ptr), d_qsa_ws.ptr,
                         static_cast<const int32_t*>(d_pos.ptr), opts.max_ctx, qsa_cfg, stream),
                     "qsa_decode_devpos"))
            return false;
        } else {
          if (!check(qwen4::launch_qsa_step(
                         static_cast<const uint16_t*>(d_qkv.ptr),
                         static_cast<const uint16_t*>(d_k_new.ptr),
                         static_cast<const uint16_t*>(d_v_new.ptr),
                         static_cast<const uint16_t*>(d_idx_qk.ptr), q.q_norm, q.k_norm,
                         q.idx_q_norm, q.idx_k_norm, static_cast<uint16_t*>(qs.k_cache.ptr),
                         static_cast<uint16_t*>(qs.v_cache.ptr),
                         static_cast<uint16_t*>(qs.idx_k_cache.ptr),
                         static_cast<uint16_t*>(d_z.ptr), nullptr, nullptr, d_qsa_ws.ptr, rows, pos,
                         opts.max_ctx, qsa_cfg, stream),
                     "qsa_step"))
            return false;
        }
        if (!check(qwen4::launch_gemv(q.o_proj, static_cast<const uint16_t*>(d_z.ptr),
                                      static_cast<uint16_t*>(d_branch.ptr), nullptr, rows, D,
                                      qsa_cfg.heads * qsa_cfg.head_dim, stream),
                   "qsa_o"))
          return false;
      } else {
        const auto& g = lw.gdn;
        auto& gs = gdn_states[i];
        if (!check(qwen4::launch_gemv(g.in_qkv, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_qkv.ptr), nullptr, rows, C_gdn, D, stream),
                   "gdn_qkv"))
          return false;
        if (!check(qwen4::launch_gemv(g.in_z, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_z.ptr), nullptr, rows, NV * 128, D, stream),
                   "gdn_z"))
          return false;
        if (!check(qwen4::launch_gemv(g.in_a, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_a.ptr), nullptr, rows, NV, D, stream),
                   "gdn_a"))
          return false;
        if (!check(qwen4::launch_gemv(g.in_b, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_b.ptr), nullptr, rows, NV, D, stream),
                   "gdn_b"))
          return false;
        if (!check(qwen4::launch_gdn_step(
                       static_cast<const uint16_t*>(d_qkv.ptr),
                       static_cast<const uint16_t*>(d_z.ptr),
                       static_cast<const uint16_t*>(d_b.ptr),
                       static_cast<const uint16_t*>(d_a.ptr),
                       static_cast<uint16_t*>(gs.conv_tail.ptr), g.conv_w, g.a_log, g.dt_bias,
                       g.norm_w, eps, static_cast<float*>(gs.state.ptr), nullptr,
                       static_cast<uint16_t*>(d_z.ptr), rows, NK, NV, /*gate_sigmoid=*/1, g.flags,
                       stream),
                   "gdn_step"))
          return false;
        if (!check(qwen4::launch_gemv(g.out_proj, static_cast<const uint16_t*>(d_z.ptr),
                                      static_cast<uint16_t*>(d_branch.ptr), nullptr, rows, D,
                                      NV * 128, stream),
                   "gdn_out"))
          return false;
      }

      if (!check(qwen4::launch_hc_writeback(
                     static_cast<const uint16_t*>(d_h.ptr),
                     static_cast<const uint16_t*>(d_branch.ptr),
                     static_cast<const uint16_t*>(d_hc_inj.ptr), static_cast<uint16_t*>(d_h.ptr),
                     rows, D, S, /*round_mid=*/0, stream),
                 "attn_writeback"))
        return false;

      if (!run_hc(lw.mlp_hc, rows, err)) return false;

      if (!check(qwen4::launch_gemv(lw.router, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_router_log.ptr), nullptr, rows, E, D, stream),
                 "moe_router"))
        return false;
      if (!check(qwen4::launch_moe_route(static_cast<const uint16_t*>(d_router_log.ptr),
                                         static_cast<int32_t*>(d_picks.ptr),
                                         static_cast<uint16_t*>(d_weights.ptr), rows, E, top_k,
                                         stream),
                 "moe_route"))
        return false;
      if (!check(qwen4::launch_moe_nvfp4_forward(
                     static_cast<const uint16_t*>(d_mixed.ptr),
                     static_cast<const int32_t*>(d_picks.ptr),
                     static_cast<const uint16_t*>(d_weights.ptr), lw.experts, lw.shared_gate,
                     lw.shared_up, lw.shared_down, lw.shared_expert_gate,
                     static_cast<uint16_t*>(d_branch.ptr), d_moe_ws.ptr, rows, D, MI, SI, top_k,
                     stream),
                 "moe_forward"))
        return false;
      if (!check(qwen4::launch_hc_writeback(
                     static_cast<const uint16_t*>(d_h.ptr),
                     static_cast<const uint16_t*>(d_branch.ptr),
                     static_cast<const uint16_t*>(d_hc_inj.ptr), static_cast<uint16_t*>(d_h.ptr),
                     rows, D, S, /*round_mid=*/0, stream),
                 "mlp_writeback"))
        return false;
    }

    if (devpos_decode) {
      if (!check(qwen4::launch_advance_pos(static_cast<int32_t*>(d_pos.ptr), 1, stream),
                 "advance_pos"))
        return false;
    }

    if (!compute_next) return true;

    if (rows > 1) {
      const uint16_t* last_h = static_cast<const uint16_t*>(d_h.ptr) +
                               static_cast<size_t>(rows - 1) * S * D;
      cudaMemcpyAsync(d_h.ptr, last_h, static_cast<size_t>(S) * D * 2, cudaMemcpyDeviceToDevice, stream);
    }
    if (!run_hc(readout_hc, 1, err)) return false;
    if (!check(qwen4::launch_gemv(lm_head, static_cast<const uint16_t*>(d_mixed.ptr),
                                  static_cast<uint16_t*>(d_logits.ptr), nullptr, 1, V, D, stream),
               "lm_head"))
      return false;
    if (!check(qwen4::launch_argmax_bf16(static_cast<const uint16_t*>(d_logits.ptr),
                                         static_cast<int32_t*>(d_argmax_id.ptr), 1, V, stream),
               "argmax"))
      return false;
    return true;
  }

  bool capture_decode_graph(std::string& err) {
    cudaStreamSynchronize(stream);
    // Warm up once eagerly before capture so all CUDA module/lazy loads are resolved
    *h_tok_in = 0;
    cudaMemcpyAsync(d_tokens.ptr, h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (!enqueue_forward(1, /*devpos_decode=*/true, /*compute_next=*/true, err)) return false;
    cudaStreamSynchronize(stream);
    reset();

    cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (ce != cudaSuccess) {
      err = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce);
      return false;
    }
    bool ok = enqueue_forward(1, /*devpos_decode=*/true, /*compute_next=*/true, err);
    ce = cudaStreamEndCapture(stream, &decode_graph);
    if (!ok || ce != cudaSuccess || !decode_graph) {
      if (err.empty()) err = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(ce);
      return false;
    }
    ce = cudaGraphInstantiate(&decode_graph_exec, decode_graph, 0);
    if (ce != cudaSuccess) {
      err = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(ce);
      cudaGraphDestroy(decode_graph);
      decode_graph = nullptr;
      return false;
    }
    return true;
  }

  bool prefill_chunk(const uint32_t* tokens, int rows, bool compute_next, uint32_t& next_token,
                     std::string& err) {
    if (rows <= 0 || rows > opts.max_batch_rows || pos + rows > opts.max_ctx) {
      err = "invalid chunk rows or max_ctx exceeded";
      return false;
    }
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
    std::vector<int32_t> h_toks(rows);
    std::vector<int32_t> h_ngrams(static_cast<size_t>(rows) * 3);
    for (int r = 0; r < rows; ++r) {
      int32_t tok = static_cast<int32_t>(tokens[r]);
      h_toks[r] = tok;
      h_ngrams[r * 3 + 0] = tok;
      bool cut = false;
      for (int j = 1; j < 3; ++j) {
        int32_t old = ple_state.hist[2 - j];
        h_ngrams[r * 3 + j] = cut ? eos : old;
        cut = cut || (old == eos);
      }
      ple_state.hist[0] = ple_state.hist[1];
      ple_state.hist[1] = tok;
    }

    cudaMemcpyAsync(d_tokens.ptr, h_toks.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (ple_layer >= 0) {
      cudaMemcpyAsync(d_ngram_toks.ptr, h_ngrams.data(), rows * 3 * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream);
    }
    if (!enqueue_forward(rows, /*devpos_decode=*/false, compute_next, err)) return false;
    pos += rows;

    if (!compute_next) return true;

    // Sync updated pos & ple_hist2 to device so subsequent CUDA Graph decode steps start seamlessly!
    sync_dev_state_from_host();
    cudaMemcpyAsync(h_tok_out, d_argmax_id.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      err = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(ce);
      return false;
    }
    next_token = static_cast<uint32_t>(*h_tok_out);
    return true;
  }

  bool decode_one(uint32_t token_id, uint32_t& next_token, std::string& err) {
    if (pos + 1 > opts.max_ctx) {
      err = "max_ctx exceeded";
      return false;
    }
    *h_tok_in = static_cast<int32_t>(token_id);
    cudaMemcpyAsync(d_tokens.ptr, h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    if (decode_graph_exec) {
      cudaError_t ce = cudaGraphLaunch(decode_graph_exec, stream);
      if (ce != cudaSuccess) {
        err = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(ce);
        return false;
      }
    } else {
      if (!enqueue_forward(1, /*devpos_decode=*/true, /*compute_next=*/true, err)) return false;
    }

    cudaMemcpyAsync(h_tok_out, d_argmax_id.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      err = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(ce);
      return false;
    }
    ++pos;
    next_token = static_cast<uint32_t>(*h_tok_out);
    return true;
  }
};

Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) {}
Qwen4Engine::~Qwen4Engine() = default;

bool Qwen4Engine::load(const std::string& model_dir, const Qwen4EngineOptions& opts, std::string& err) {
  return impl_->load(model_dir, opts, err);
}

void Qwen4Engine::reset() { impl_->reset(); }

bool Qwen4Engine::prefill(const std::vector<uint32_t>& tokens, uint32_t& next_token, std::string& err) {
  if (tokens.empty()) {
    err = "empty prompt";
    return false;
  }
  auto t0 = Clock::now();
  const int n = static_cast<int>(tokens.size());
  const int chunk = impl_->opts.max_batch_rows;
  for (int off = 0; off < n; off += chunk) {
    int rows = std::min(chunk, n - off);
    bool last = (off + rows == n);
    if (!impl_->prefill_chunk(tokens.data() + off, rows, last, next_token, err)) return false;
  }
  impl_->stats.prefill_ms = elapsed_ms(t0);
  impl_->stats.prompt_tokens = n;
  return true;
}

bool Qwen4Engine::decode_step(uint32_t token_id, uint32_t& next_token, std::string& err) {
  return impl_->decode_one(token_id, next_token, err);
}

bool Qwen4Engine::generate_greedy(const std::vector<uint32_t>& prompt_tokens, int max_new_tokens,
                                  const std::function<bool(uint32_t)>& on_token,
                                  std::vector<uint32_t>& generated, std::string& err) {
  generated.clear();
  uint32_t tok = 0;
  if (!prefill(prompt_tokens, tok, err)) return false;

  auto t0 = Clock::now();
  const uint32_t eos = static_cast<uint32_t>(eos_token_id());
  for (int step = 0; step < max_new_tokens; ++step) {
    generated.push_back(tok);
    if (on_token && !on_token(tok)) break;
    if (tok == eos || tok == 248046u /* <|im_end|> */) break;
    if (step + 1 >= max_new_tokens) break;
    uint32_t next = 0;
    if (!decode_step(tok, next, err)) return false;
    tok = next;
  }
  impl_->stats.decode_ms = elapsed_ms(t0);
  impl_->stats.generated_tokens = static_cast<int>(generated.size());
  return true;
}

const Qwen4Stats& Qwen4Engine::stats() const { return impl_->stats; }
int Qwen4Engine::vocab_size() const { return static_cast<int>(impl_->cfg.vocab_size); }
int Qwen4Engine::eos_token_id() const {
  return static_cast<int>(impl_->cfg.eos_token_id >= 0 ? impl_->cfg.eos_token_id : 248044);
}
int Qwen4Engine::top_k() const { return impl_->top_k; }

}  // namespace bf
